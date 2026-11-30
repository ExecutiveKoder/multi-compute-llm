"""Hardware detection that works on macOS, Linux, Android (Termux) and Windows."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

from .common import HOME, IS_ANDROID, IS_WINDOWS


def _sh(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def memory() -> tuple[int, int]:
    """(total, available) bytes of system RAM."""
    if sys.platform == "darwin":
        total = int(_sh(["sysctl", "-n", "hw.memsize"]) or 0)
        stat = _sh(["vm_stat"])
        page = int(m.group(1)) if (m := re.search(r"page size of (\d+)", stat)) else 16384
        pages = sum(int(m.group(1)) for key in ("free", "inactive", "speculative")
                    if (m := re.search(rf"Pages {key}:\s+(\d+)", stat)))
        return total, pages * page
    if IS_WINDOWS:
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                        ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong),
                        ("aext", ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
        return status.total, status.avail
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, value = line.partition(":")
                info[key] = int(value.split()[0]) * 1024
    except OSError:
        return 0, 0
    total, avail = info.get("MemTotal", 0), info.get("MemAvailable", info.get("MemFree", 0))
    limit = _cgroup_memory()
    if limit:  # inside a container with a memory cap (Docker, TrueNAS apps): report the cap
        cap, used = limit
        total, avail = min(total, cap), max(0, min(avail, cap - used))
    return total, avail


def _cgroup_memory() -> tuple[int, int] | None:
    """(limit, used-not-reclaimable) for this process's memory cgroup, or None if uncapped."""
    def read(path):
        try:
            return open(path).read().strip()
        except OSError:
            return None
    for limit_file, usage_file, stat_file, inactive_key in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "inactive_file"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
             "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file")):
        limit = read(limit_file)
        if not limit or limit == "max" or not limit.isdigit() or int(limit) > 1 << 60:
            continue
        used = int(read(usage_file) or 0)
        stat = read(stat_file) or ""
        m = re.search(rf"^{inactive_key} (\d+)", stat, re.M)
        if m:
            used -= int(m.group(1))  # page cache the kernel can drop at will
        return int(limit), max(0, used)
    return None


def cpu_name() -> str:
    if sys.platform == "darwin":
        return _sh(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or platform.processor()
    if IS_WINDOWS:
        return platform.processor()
    try:
        text = open("/proc/cpuinfo").read()
        for key in ("model name", "Hardware", "Processor"):
            if m := re.search(rf"^{key}\s*:\s*(.+)$", text, re.M):
                return m.group(1).strip()
    except OSError:
        pass
    if IS_ANDROID:
        return _sh(["getprop", "ro.soc.model"]).strip() or platform.machine()
    return platform.machine()


def os_name() -> str:
    if IS_ANDROID:
        release = _sh(["getprop", "ro.build.version.release"]).strip()
        model = _sh(["getprop", "ro.product.model"]).strip()
        return f"Android {release} ({model})".strip()
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}"
    if IS_WINDOWS:
        return f"Windows {platform.release()}"
    try:
        text = open("/etc/os-release").read()
        if m := re.search(r'^PRETTY_NAME="?([^"\n]+)', text, re.M):
            return m.group(1)
    except OSError:
        pass
    return platform.system()


def system_info() -> dict:
    total, avail = memory()
    try:
        disk = shutil.disk_usage(HOME if HOME.exists() else os.path.expanduser("~")).free
    except OSError:
        disk = 0
    return {
        "hostname": socket.gethostname().split(".")[0],
        "os": os_name(),
        "platform": "android" if IS_ANDROID else sys.platform,
        "arch": platform.machine(),
        "cpu": cpu_name(),
        "cores": os.cpu_count() or 1,
        "ram_total": total,
        "ram_free": avail,
        "disk_free": disk,
    }
