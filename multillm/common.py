"""Shared constants, config, networking and HTTP helpers. Standard library only."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path


def _hide_helper_windows() -> None:
    """On Windows, a background agent (pythonw, no console) gets a new Command Prompt window popping up
    for every console program it runs: nvidia-smi, powershell, taskkill, llama.cpp itself. Start them
    all without a window. In a visible terminal (the installer), keep their output there as usual."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        if ctypes.windll.kernel32.GetConsoleWindow():
            return  # running in a console: children share it, nothing pops up
    except Exception:
        pass
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    original = subprocess.Popen.__init__

    def init(self, *args, **kwargs):
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | no_window
        original(self, *args, **kwargs)
    subprocess.Popen.__init__ = init


_hide_helper_windows()

VERSION = "0.2.2"
PROTO = "multillm/1"

HOME = Path(os.environ.get("MULTILLM_HOME", Path.home() / ".multillm")).expanduser()
MODELS = HOME / "models"
LOGS = HOME / "logs"

COORD_PORT = 8700          # coordinator dashboard + OpenAI API
DISCOVERY_PORT = 48552     # UDP beacons from agents
AGENT_PORT = 48601         # agent control API
RPC_PORT = 50052           # llama.cpp rpc-server
SERVE_PORT = 48602         # agent's own llama-server (route mode)
SPLIT_PORT = 48603         # coordinator's split llama-server (localhost only)

IS_WINDOWS = os.name == "nt"
IS_ANDROID = "ANDROID_ROOT" in os.environ or os.path.exists("/system/build.prop")


def ensure_dirs() -> None:
    for path in (HOME, MODELS, LOGS):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- config

def config() -> dict:
    try:
        return json.loads((HOME / "config.json").read_text())
    except (OSError, ValueError):
        return {}


def save_config(**values) -> None:
    ensure_dirs()
    data = config()
    data.update(values)
    (HOME / "config.json").write_text(json.dumps(data, indent=2))


def load_token(explicit: str | None = None, create: bool = False) -> str:
    """The cluster secret. Every agent must share the coordinator's token."""
    token = explicit or os.environ.get("MULTILLM_TOKEN")
    path = HOME / "token"
    if token:
        if create or not path.exists():
            ensure_dirs()
            path.write_text(token)
        return token.strip()
    if path.exists():
        return path.read_text().strip()
    if not create:
        raise RuntimeError("No cluster token. Pass --token (shown on the coordinator dashboard).")
    ensure_dirs()
    token = secrets.token_urlsafe(18)
    path.write_text(token)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return token


def cluster_id(token: str) -> str:
    return hashlib.sha256(("multillm:" + token).encode()).hexdigest()[:12]


def node_id() -> str:
    path = HOME / "node-id"
    if path.exists():
        return path.read_text().strip()
    ensure_dirs()
    value = secrets.token_hex(6)
    path.write_text(value)
    return value


# ---------------------------------------------------------------- network

def lan_ip(toward: str = "10.255.255.255") -> str:
    """The local address the OS would use to reach `toward`. Sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect((toward, 9))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def _run(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


# Link kinds, best first. Wired links get priority for split layers and routed requests.
LINK_RANK = {"local": -1, "ethernet": 0, "wifi": 1, "unknown": 1, "other": 2}


def _bcast(address: str, mask: str) -> str:
    if mask.startswith("0x"):
        mask = str(ipaddress.IPv4Address(int(mask, 16)))
    return str(ipaddress.IPv4Network(f"{address}/{mask}", strict=False).broadcast_address)


def _mac_ports() -> dict[str, str]:
    """macOS: device -> ethernet/wifi from the system's hardware port list."""
    kinds, port = {}, ""
    for line in _run(["networksetup", "-listallhardwareports"]).splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1]
        elif line.startswith("Device:"):
            device = line.split(":", 1)[1].strip()
            if re.search(r"Wi-?Fi|AirPort", port, re.I):
                kinds[device] = "wifi"
            elif re.search(r"Ethernet|LAN|Thunderbolt", port, re.I):
                kinds[device] = "ethernet"
    return kinds


def _linux_kind(name: str) -> str:
    sys_net = f"/sys/class/net/{name}"
    if name.startswith(("wl", "wlan", "ath", "ra")) or os.path.exists(f"{sys_net}/wireless") \
            or os.path.exists(f"{sys_net}/phy80211"):
        return "wifi"
    if name.startswith(("eth", "en", "br", "vmbr", "bond", "lan")) and not name.startswith("enx_"):
        return "ethernet"
    if os.path.exists(f"{sys_net}/device"):
        return "ethernet"  # a physical NIC that isn't wireless
    return "other"         # docker, tailscale, wireguard, cellular, ...


_iface_cache: tuple[float, list[dict]] = (0.0, [])


def interface_details() -> list[dict]:
    """[{address, broadcast, name, kind}] for every usable IPv4 interface (cached 10 s)."""
    global _iface_cache
    if time.time() - _iface_cache[0] < 10:
        return _iface_cache[1]
    found: dict[str, dict] = {}
    if IS_WINDOWS:
        address, kind, name = None, "other", ""
        for line in _run(["ipconfig"]).splitlines():
            if m := re.match(r"^(\S.*?) adapter (.+):\s*$", line):
                label = m.group(1) + " " + m.group(2)
                name = m.group(2)
                kind = "wifi" if re.search(r"Wireless|Wi-?Fi|WLAN", label, re.I) else \
                       "ethernet" if re.search(r"Ethernet", label, re.I) and \
                       not re.search(r"vEthernet|VirtualBox|VMware|Hyper-V|Tailscale|ZeroTier", label, re.I) \
                       else "other"
            elif m := re.search(r"IPv4[^:]*:\s*([\d.]+)", line):
                address = m.group(1)
            elif address and (m := re.search(r"Subnet Mask[^:]*:\s*([\d.]+)", line)):
                found[address] = {"address": address, "broadcast": _bcast(address, m.group(1)),
                                  "name": name, "kind": kind}
                address = None
    else:
        ip_out = "" if sys.platform == "darwin" else _run(["ip", "-4", "-o", "addr"])
        for m in re.finditer(r"^\d+:\s+(\S+?)(?:@\S+)?\s+inet ([\d.]+)/(\d+)", ip_out, re.M):
            name, address, prefix = m.groups()
            kind = "wifi" if IS_ANDROID and name.startswith("wlan") else _linux_kind(name)
            found[address] = {"address": address, "broadcast": _bcast(address, str(
                ipaddress.IPv4Network(f"0.0.0.0/{prefix}").netmask)), "name": name, "kind": kind}
        if not found:
            mac_kinds = _mac_ports() if sys.platform == "darwin" else {}
            name = ""
            for line in _run(["ifconfig"]).splitlines():
                if m := re.match(r"^([A-Za-z0-9_.-]+):? ", line):
                    name = m.group(1)
                elif m := re.search(r"inet (?:addr:)?([\d.]+)\s+netmask (0x[0-9a-f]+|[\d.]+)", line):
                    kind = mac_kinds.get(name) or (_linux_kind(name) if sys.platform != "darwin" else "other")
                    found[m.group(1)] = {"address": m.group(1), "broadcast": _bcast(*m.groups()),
                                         "name": name, "kind": kind}
    primary = lan_ip()
    if primary not in found and primary != "127.0.0.1":
        found[primary] = {"address": primary, "broadcast": _bcast(primary, "255.255.255.0"), "name": "",
                          "kind": "wifi" if IS_ANDROID else "unknown"}
    result = [i for i in found.values() if not i["address"].startswith(("127.", "169.254."))]
    result.sort(key=lambda i: LINK_RANK.get(i["kind"], 1))
    _iface_cache = (time.time(), result)
    return result


_ts_cache: tuple[float, dict | None] = (0.0, None)


def tailscale_info() -> dict | None:
    """This machine's Tailscale address and MagicDNS name, or None if Tailscale isn't up (cached 30 s).

    {"ip", "name", "tun"}: "tun" is False when tailscaled runs in userspace-networking mode, where
    incoming tailnet connections reach local services from 127.0.0.1 and look like localhost."""
    global _ts_cache
    if time.time() - _ts_cache[0] < 30:
        return _ts_cache[1]
    info = None
    import shutil
    app = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"  # the Mac app's binary doubles as the CLI
    binary = shutil.which("tailscale") or (app if os.path.exists(app) else None)
    if not binary:
        _ts_cache = (time.time(), None)
        return None
    try:
        status = json.loads(_run([binary, "status", "--json"]) or "{}")
    except ValueError:
        status = {}
    me = status.get("Self") or {}
    ips = [a for a in me.get("TailscaleIPs") or [] if "." in a]
    if status.get("BackendState") == "Running" and ips:
        info = {"ip": ips[0], "name": str(me.get("DNSName") or "").rstrip(".") or None,
                "tun": bool(status.get("TUN", True))}
    _ts_cache = (time.time(), info)
    return info


def reset_tailscale_cache() -> None:
    global _ts_cache
    _ts_cache = (0.0, None)


def interfaces() -> list[tuple[str, str]]:
    """(address, broadcast) pairs, wired first."""
    return [(i["address"], i["broadcast"]) for i in interface_details()]


def link_rank(kind: str | None) -> int:
    return LINK_RANK.get(kind or "unknown", 1)


def broadcast_targets() -> list[str]:
    return sorted({b for _, b in interfaces()} | {"255.255.255.255"})


def tcp_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_local_address(host: str) -> bool:
    return host.startswith("127.") or host == "::1" or host in {a for a, _ in interfaces()}


# ---------------------------------------------------------------- http

def http_json(method: str, url: str, body: dict | None = None, token: str | None = None,
              timeout: float = 5.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except (ValueError, AttributeError):
            pass
        raise RuntimeError(f"{error.code}: {detail}") from None
    return json.loads(raw) if raw else {}


def download(url: str, dest: Path, progress: dict, token: str | None = None) -> None:
    """Stream a file to dest (via .part), updating progress = {done, total}."""
    if "huggingface.co" in url and "/blob/" in url:
        url = url.replace("/blob/", "/resolve/")
    request = urllib.request.Request(url, headers={"User-Agent": f"multillm/{VERSION}"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have:
        request.add_header("Range", f"bytes={have}-")  # resume an interrupted download
    try:
        response = urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416 = we already have the whole file
            raise
        part.replace(dest)
        return
    with response:
        resumed = have and response.status == 206
        mode = "ab" if resumed else "wb"
        offset = have if resumed else 0
        progress["total"] = int(response.headers.get("Content-Length") or 0) + offset
        progress["done"] = offset
        with part.open(mode) as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                progress["done"] += len(chunk)
                if progress.get("cancelled"):
                    raise RuntimeError("download cancelled")
    # A dropped connection can end the stream early without an error. Only a complete file
    # becomes the real one; anything short stays as .part and resumes next time.
    if progress["total"] and part.stat().st_size < progress["total"]:
        raise RuntimeError(f"download interrupted at {part.stat().st_size * 100 // progress['total']}%; "
                           "start it again to resume")
    part.replace(dest)


class JSONHandler(BaseHTTPRequestHandler):
    """BaseHTTPRequestHandler with JSON helpers and bearer-token checks."""

    token: str = ""
    server_version = f"multillm/{VERSION}"

    def log_message(self, fmt, *args):  # keep consoles quiet
        if os.environ.get("MULTILLM_DEBUG"):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # Headers a reverse proxy (tailscale serve, nginx, Caddy, ...) adds. A proxied request comes from
    # 127.0.0.1 but started somewhere else, so it never counts as localhost.
    PROXY_HEADERS = ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Tailscale-User-Login")

    def from_localhost(self) -> bool:
        if any(self.headers.get(h) for h in self.PROXY_HEADERS):
            return False
        return self.client_address[0].startswith("127.") or self.client_address[0] == "::1"

    def authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        return secrets.compare_digest(header, f"Bearer {self.token}")

    def body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            data = json.loads(self.rfile.read(length))
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def send_json(self, data, status: int = 200) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, message: str, status: int = 400) -> None:
        self.send_json({"error": message}, status)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


def every(seconds: float, fn, stop: threading.Event) -> threading.Thread:
    def loop():
        while not stop.is_set():
            try:
                fn()
            except Exception as error:  # keep background loops alive
                if os.environ.get("MULTILLM_DEBUG"):
                    print(f"[multillm] {fn.__name__}: {error}", file=sys.stderr)
            stop.wait(seconds)
    thread = threading.Thread(target=loop, daemon=True, name=fn.__name__)
    thread.start()
    return thread


def now() -> float:
    return time.time()
