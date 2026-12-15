"""Locate or build llama.cpp (rpc-server + llama-server) and query its devices."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .common import HOME, IS_ANDROID, IS_WINDOWS, config, save_config

# Every device must run the same llama.cpp build: the RPC protocol is version-checked.
LLAMA_TAG = "b13267"  # b13000+ knows Qwen4 (its "qwen4" tokenizer)
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
RELEASES = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
PREBUILT = HOME / "llama" / LLAMA_TAG
SOURCE = HOME / "llama.cpp"
BUILD = HOME / "llama-build"

NAMES = {
    "rpc": ["ggml-rpc-server", "rpc-server"],
    "server": ["llama-server"],
}


def bin_dirs() -> list[Path]:
    dirs = []
    if env := os.environ.get("MULTILLM_BIN_DIR"):
        dirs.append(Path(env))
    if conf := config().get("bin_dir"):
        dirs.append(Path(conf))
    dirs += [BUILD / "bin" / "Release", BUILD / "bin"]
    return [d.expanduser() for d in dirs]


def find(kind: str) -> str | None:
    for name in NAMES[kind]:
        filename = name + (".exe" if IS_WINDOWS else "")
        for folder in bin_dirs():
            if (folder / filename).is_file():
                return str((folder / filename).resolve())
        if found := shutil.which(filename):
            return found
    return None


def require(kind: str) -> str:
    binary = find(kind)
    if not binary:
        raise RuntimeError(
            f"llama.cpp {NAMES[kind][0]} not found. Run `python3 -m multillm install` on this device first.")
    return binary


version_cached = ""


def version() -> str:
    binary = find("server")
    if not binary:
        return ""
    out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
    text = out.stdout + out.stderr
    m = re.search(r"version:\s*(\S+)", text)
    return m.group(1) if m else ""


DEVICE_LINE = re.compile(r"^\s*([A-Za-z0-9_]+):\s*(.*?)\s*\((\d+) MiB, (\d+) MiB free\)", re.M)


def list_devices(rpc: list[str] | None = None) -> list[dict]:
    """Devices llama.cpp can offload to, in llama.cpp's own order (RPC devices included)."""
    binary = find("server")
    if not binary:
        return []
    command = [binary]
    if rpc:
        command += ["--rpc", ",".join(rpc)]  # must precede --list-devices, which exits on parse
    command.append("--list-devices")
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return []
    return [
        {"id": m.group(1), "name": m.group(2), "total_mib": int(m.group(3)), "free_mib": int(m.group(4))}
        for m in DEVICE_LINE.finditer(out.stdout + out.stderr)
        if int(m.group(3)) > 0  # skip BLAS & friends, which hold no weights
    ]


def nvidia_smi() -> str | None:
    candidates = [shutil.which("nvidia-smi")]
    if IS_WINDOWS:
        candidates += [r"C:\Windows\System32\nvidia-smi.exe",
                       r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"]
    return next((c for c in candidates if c and Path(c).exists()), None)


def nvidia_cuda_version() -> tuple[int, int] | None:
    """Highest CUDA version the installed NVIDIA driver supports, or None if there's no NVIDIA GPU."""
    candidates = [shutil.which("nvidia-smi")]
    if IS_WINDOWS:
        candidates += [r"C:\Windows\System32\nvidia-smi.exe",
                       r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"]
        candidates += [str(p) for p in Path(r"C:\Windows\System32\DriverStore\FileRepository").glob("nv*/nvidia-smi.exe")]
    smi = next((c for c in candidates if c and Path(c).exists()), None)
    if not smi:
        return None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def has_nvidia_gpu() -> bool:
    """True when an NVIDIA graphics card is present, even if nvidia-smi can't be found or run."""
    if nvidia_cuda_version():
        return True
    if IS_WINDOWS:
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_VideoController).Name"],
                                 capture_output=True, text=True, timeout=20).stdout
            return "nvidia" in out.lower()
        except (OSError, subprocess.SubprocessError):
            return False
    return Path("/proc/driver/nvidia/version").exists()


def resolve_backend(backend: str | None) -> str | None:
    """What `install` with no --backend means here: CUDA on NVIDIA machines (Windows/Linux), else CPU.
    None on macOS and Android, which have a single build each."""
    if backend or sys.platform == "darwin" or IS_ANDROID:
        return backend
    # A CUDA build installed earlier (for example with --backend cuda) is never swapped for the CPU one.
    if any((PREBUILT / "cuda").rglob("ggml-rpc-server*")) or has_nvidia_gpu():
        return "cuda"
    return "cpu"


def prebuilt_assets(backend: str | None) -> tuple[list[str], str]:
    """Release files for this machine, plus a description of what was picked."""
    import platform
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    t = LLAMA_TAG
    if sys.platform == "darwin":
        return [f"llama-{t}-bin-macos-{'arm64' if arm else 'x64'}.tar.gz"], \
            "macOS " + ("Apple Silicon (Metal)" if arm else "Intel")
    if IS_ANDROID:
        return [f"llama-{t}-bin-android-arm64.tar.gz"], "Android arm64 (CPU)"
    cuda = nvidia_cuda_version()
    backend = backend or ("cuda" if cuda else "cpu")
    if backend == "cuda":
        major = cuda or (12, 4)  # driver version unknown: pick the build older drivers can run too
        flavor = ("13.5" if major >= (13, 5) else "12.4") if IS_WINDOWS else ("13.5" if major >= (13, 5) else "12.8")
        if IS_WINDOWS:
            return [f"llama-{t}-bin-win-cuda-{flavor}-{'arm64' if arm else 'x64'}.zip",
                    f"cudart-llama-bin-win-cuda-{flavor}-{'arm64' if arm else 'x64'}.zip"], f"Windows + NVIDIA CUDA {flavor}"
        return [f"llama-{t}-bin-ubuntu-cuda-{flavor}-{'arm64' if arm else 'x64'}.tar.gz",
                f"cudart-llama-{t}-bin-ubuntu-cuda-{flavor}-{'arm64' if arm else 'x64'}.tar.gz"], f"Linux + NVIDIA CUDA {flavor}"
    if backend == "vulkan":
        if IS_WINDOWS:
            return [f"llama-{t}-bin-win-vulkan-{'arm64' if arm else 'x64'}.zip"], "Windows + Vulkan"
        return [f"llama-{t}-bin-ubuntu-vulkan-{'arm64' if arm else 'x64'}.tar.gz"], "Linux + Vulkan"
    if IS_WINDOWS:
        return [f"llama-{t}-bin-win-cpu-{'arm64' if arm else 'x64'}.zip"], "Windows (CPU)"
    return [f"llama-{t}-bin-ubuntu-{'arm64' if arm else 'x64'}.tar.gz"], "Linux (CPU)"


def fetch_release(url: str, dest: Path) -> None:
    """Download over HTTPS. Python checks certificates against its own list, which on some Windows
    PCs lacks a root certificate Windows only fetches on demand ("unable to get issuer certificate").
    In that case use the system's own downloader (curl.exe on Windows 10+), which uses Windows' store."""
    import ssl
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=60) as response, dest.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done * 100 // total:3d}% of {total // 2**20} MB", end="", flush=True)
        print()
        return
    except (ssl.SSLError, urllib.error.URLError) as error:
        if "CERTIFICATE" not in str(error).upper():
            raise
        curl = shutil.which("curl.exe" if IS_WINDOWS else "curl") or shutil.which("curl")
        if not curl:
            raise
        print("  Python's certificate check failed on this computer; downloading with the system's curl instead",
              flush=True)
    result = subprocess.run([curl, "-fL", "--retry", "3", "-o", str(dest), url])
    if result.returncode != 0:
        raise RuntimeError(f"download failed: {url}")


def outdated_prebuilt() -> str | None:
    """When this device runs a prebuilt llama.cpp that isn't the one the cluster now expects, the backend
    it was installed for ("cuda", "cpu", "auto"...), so it can be upgraded the same way. Else None
    (up to date, nothing installed, or a self-built/custom llama.cpp we must not replace)."""
    binary = find("rpc")
    if not binary:
        return None
    parts = Path(binary).resolve().parts
    root = (HOME / "llama").resolve().parts
    if parts[:len(root)] != root or len(parts) < len(root) + 2 or parts[len(root)] == LLAMA_TAG:
        return None
    return parts[len(root) + 1]


def install(backend: str | None) -> None:
    """Download the official prebuilt llama.cpp for this machine. No compilers needed."""
    import tarfile
    import urllib.request
    import zipfile
    backend = resolve_backend(backend)
    assets, label = prebuilt_assets(backend)
    target = PREBUILT / (backend or "auto")
    target.mkdir(parents=True, exist_ok=True)
    rpc_file = "ggml-rpc-server" + (".exe" if IS_WINDOWS else "")
    existing = next(target.rglob(rpc_file), None)
    if existing and all((target / a).exists() for a in assets):
        # Already installed (maybe running right now): don't touch the files, just make sure we use them.
        save_config(bin_dir=str(existing.parent))
        fix_missing_libraries(existing.parent)
        print(f"llama.cpp {LLAMA_TAG} is already installed for {label}.")
        return
    print(f"Installing llama.cpp {LLAMA_TAG} for {label}")
    for name in assets:
        archive = target / name
        if not archive.exists():
            print(f"  downloading {name} …", flush=True)
            part = archive.with_suffix(archive.suffix + ".part")
            fetch_release(f"{RELEASES}/{name}", part)
            part.replace(archive)
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(target)
        else:
            with tarfile.open(archive) as t:
                try:
                    t.extractall(target, filter="data")
                except TypeError:  # Python < 3.12
                    t.extractall(target)
    rpc_name = "ggml-rpc-server" + (".exe" if IS_WINDOWS else "")
    found = next((p for p in target.rglob(rpc_name)), None) or next(
        (p for p in target.rglob("rpc-server" + (".exe" if IS_WINDOWS else ""))), None)
    if not found:
        raise RuntimeError(f"The download didn't contain {rpc_name}. Try `multillm build` instead.")
    if IS_WINDOWS:  # CUDA runtime DLLs ship in a separate zip; put them beside the programs
        for dll in target.glob("*.dll"):
            if not (found.parent / dll.name).exists():
                shutil.copy2(dll, found.parent / dll.name)
    else:
        for p in found.parent.iterdir():
            if p.is_file() and not p.suffix:
                p.chmod(p.stat().st_mode | 0o111)
    save_config(bin_dir=str(found.parent))
    print(f"Installed into {found.parent}")
    fix_missing_libraries(found.parent)
    if sys.platform == "darwin":
        # Give unsigned programs an ad-hoc signature now, before they ever run, so the macOS firewall
        # can remember them. Signing a program that's already running makes macOS kill it.
        for name in ("ggml-rpc-server", "llama-server"):
            program = found.parent / name
            if program.exists() and subprocess.run(["codesign", "-v", str(program)], capture_output=True).returncode != 0:
                subprocess.run(["codesign", "--force", "--sign", "-", str(program)], capture_output=True)
    print(f"llama.cpp version: {version() or 'unknown'}")
    devices = list_devices()
    for d in devices:
        print(f"  can use {d['id']}: {d['name']} ({d['free_mib'] // 1024} GB free)")
    if not devices:
        print("  will use the CPU and system RAM")
    if warning := gpu_problem(devices):
        print(f"\n  WARNING: {warning}\n")


MIN_NVIDIA_DRIVER = "551.61" if IS_WINDOWS else "550.54"  # first drivers with CUDA 12.4


def gpu_problem(devices: list[dict]) -> str:
    """Why an NVIDIA card in this machine isn't being used, or "" if there's nothing wrong."""
    if any(not d["id"].startswith("CPU") for d in devices) or not has_nvidia_gpu():
        return ""
    if nvidia_cuda_version() is None:
        return ("This PC has an NVIDIA graphics card, but its NVIDIA driver is missing or not working, so "
                f"llama.cpp can only use the CPU. It needs driver {MIN_NVIDIA_DRIVER} or newer (the latest is best): "
                f"install the latest Studio or Game Ready driver from "
                "nvidia.com/drivers (or Lenovo Vantage), restart, and paste the install command again.")
    major, minor = nvidia_cuda_version()
    return (f"This PC has an NVIDIA graphics card, but its driver is too old for llama.cpp (it supports CUDA "
            f"{major}.{minor}; 12.4 or newer is needed, which means driver {MIN_NVIDIA_DRIVER} or newer). Install "
            "the latest driver from nvidia.com/drivers and restart; the GPU is picked up automatically.")


# Shared libraries the prebuilt Linux binaries need that minimal systems (containers) often lack.
LIB_PACKAGES = {"libgomp.so.1": {"apt-get": "libgomp1", "dnf": "libgomp", "pkg": "libgomp"}}


def fix_missing_libraries(folder: Path) -> None:
    if IS_WINDOWS or sys.platform == "darwin" or not shutil.which("ldd"):
        return
    missing = set()
    for name in ("llama-server", "ggml-rpc-server"):
        if (folder / name).exists():
            out = subprocess.run(["ldd", str(folder / name)], capture_output=True, text=True).stdout
            missing |= {line.split()[0] for line in out.splitlines() if "not found" in line}
    if not missing:
        return
    manager = next((m for m in ("apt-get", "dnf", "pkg") if shutil.which(m)), None)
    packages = sorted({LIB_PACKAGES.get(lib, {}).get(manager, lib) for lib in missing})
    command = [manager, "install", "-y", *packages] if manager else None
    if command and os.geteuid() == 0:
        print(f"  installing missing system libraries: {', '.join(packages)}")
        env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
        if subprocess.run(command, env=env, capture_output=True).returncode == 0:
            return
    hint = ("sudo " + " ".join(command)) if command else ", ".join(sorted(missing))
    raise RuntimeError(f"llama.cpp needs system libraries this device doesn't have. Run: {hint}\n"
                       "then run `python3 -m multillm install` again.")


def default_backend() -> str:
    import platform
    if sys.platform == "darwin":
        return "metal" if platform.machine() == "arm64" else "cpu"
    if shutil.which("nvcc") or Path("/usr/local/cuda/bin/nvcc").exists():
        return "cuda"
    return "cpu"


def build(backend: str | None, jobs: int, bin_dir: str | None) -> None:
    if bin_dir:
        path = Path(bin_dir).expanduser().resolve()
        save_config(bin_dir=str(path))
        if not find("rpc"):
            raise RuntimeError(f"No ggml-rpc-server / rpc-server in {path}.")
        print(f"Using llama.cpp binaries in {path} ({version() or 'unknown version'}).")
        return
    for tool in ("git", "cmake"):
        if not shutil.which(tool):
            hint = "pkg install git cmake clang" if IS_ANDROID else f"install {tool}"
            raise RuntimeError(f"{tool} is required to build llama.cpp ({hint}).")
    HOME.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG, LLAMA_REPO, str(SOURCE)],
                       check=True)
    backend = backend or default_backend()
    configure = ["cmake", "-S", str(SOURCE), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
                 "-DGGML_RPC=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_CURL=OFF"]
    for option in ("metal", "cuda", "vulkan"):
        configure.append(f"-DGGML_{option.upper()}={'ON' if backend == option else 'OFF'}")
    if IS_ANDROID:
        configure.append("-DGGML_OPENMP=OFF")
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", str(BUILD), "--config", "Release", "--parallel", str(jobs),
                    "--target", "ggml-rpc-server", "llama-server"], check=True)
    save_config(bin_dir=None)
    print(f"Built llama.cpp {LLAMA_TAG} with {backend.upper()} + RPC into {BUILD}.")
