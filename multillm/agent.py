"""The node agent. Runs on every device you add to the cluster.

It does three jobs:
  * announces itself (UDP broadcast on every interface + optional unicast heartbeat to a
    coordinator, so it is found on wired LAN, Wi-Fi, or networks that block broadcast),
  * runs llama.cpp's rpc-server so the coordinator can put model layers on it (split mode),
  * runs its own llama-server with a model it downloads from the coordinator (route mode).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from . import gguf, hw, runtime
from .common import (config, save_config, AGENT_PORT, DISCOVERY_PORT, LOGS, MODELS, PROTO, RPC_PORT, SERVE_PORT,
                     VERSION, JSONHandler, broadcast_targets, cluster_id, download, ensure_dirs,
                     every, http_json, interface_details, interfaces, lan_ip, node_id, tcp_open)


def pid_alive(pid: int) -> bool:
    """A process with this pid exists and isn't a zombie."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return open(f"/proc/{pid}/stat").read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True  # no /proc (macOS): kill(0) succeeding is enough


class Proc:
    """A supervised child process with a log file."""

    def __init__(self, name: str):
        self.name = name
        self.process: subprocess.Popen | None = None
        self.adopted: int | None = None  # pid of a process started by an earlier coordinator, taken over
        self.log = LOGS / f"{name}.log"

    @property
    def running(self) -> bool:
        if self.process is not None:
            return self.process.poll() is None
        return self.adopted is not None and pid_alive(self.adopted)

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process is not None else self.adopted

    def adopt(self, pid: int) -> None:
        self.process, self.adopted = None, pid

    def start(self, command: list[str]) -> None:
        self.stop()
        ensure_dirs()
        try:  # keep the last run's log (e.g. why a worker crashed) before starting a fresh one
            if self.log.exists() and self.log.stat().st_size:
                self.log.replace(self.log.with_suffix(".prev.log"))
        except OSError:
            pass
        out = self.log.open("w")
        self.process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL)

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        elif self.adopted is not None and pid_alive(self.adopted):
            import signal
            try:
                os.kill(self.adopted, signal.SIGTERM)
                for _ in range(50):
                    if not pid_alive(self.adopted):
                        break
                    time.sleep(0.1)
                else:
                    os.kill(self.adopted, signal.SIGKILL)
            except OSError:
                pass
        self.process, self.adopted = None, None

    def prev_tail(self, lines: int = 25) -> str:
        try:
            return "\n".join(self.log.with_suffix(".prev.log").read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return ""

    def tail(self, lines: int = 12) -> str:
        try:
            return "\n".join(self.log.read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return ""


class Agent:
    def __init__(self, token: str, name: str | None = None, api_port: int = AGENT_PORT,
                 rpc_port: int = RPC_PORT, serve_port: int = SERVE_PORT, rpc_host: str | None = None,
                 join: list[str] | None = None, rpc_autostart: bool = True, device: str | None = None,
                 threads: int | None = None, cache: bool = True, local: bool = False,
                 link: str | None = None):
        self.link = link  # override Ethernet/Wi-Fi detection
        self.token = token
        self.cluster = cluster_id(token)
        self.id = node_id() + (f"-{api_port}" if api_port != AGENT_PORT else "")
        self.info = hw.system_info()
        self.name = name or self.info["hostname"]
        self.api_port, self.rpc_port, self.serve_port = api_port, rpc_port, serve_port
        self.rpc_host = rpc_host
        self.join = join or []
        self.rpc_autostart = rpc_autostart
        self.device, self.threads, self.cache = device, threads, cache
        self.local = local  # embedded in the coordinator process
        self.rpc = Proc(f"rpc-{api_port}")
        self.serve = Proc(f"serve-{api_port}")
        self.serve_model: str | None = None
        self.serve_state = "stopped"
        self.serve_error = ""
        self.download: dict = {}
        self.devices: list[dict] = []
        self.gpu_warning = ""
        self.llama_version = ""
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.paused = bool(config().get("paused"))

    # ------------------------------------------------------------ state

    def models(self) -> list[dict]:
        ensure_dirs()
        return [{"name": p.name, "size": p.stat().st_size} for p in sorted(MODELS.glob("*.gguf"))]

    def live_gpu_free(self) -> int | None:
        """Free video memory right now (MiB, lowest across NVIDIA GPUs), refreshed every 10 s in the
        background. The GPU list from startup is a snapshot; a game or app grabbing video memory later
        only shows up here. None when there's no NVIDIA GPU."""
        if not any(d["id"].startswith("CUDA") for d in self.devices):
            return None
        if time.time() - getattr(self, "_gpu_checked", 0) > 10 and not getattr(self, "_gpu_busy", False):
            self._gpu_busy, self._gpu_checked = True, time.time()

            def query():
                try:
                    smi = runtime.nvidia_smi()
                    out = subprocess.run([smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=10).stdout if smi else ""
                    values = [int(x) for x in out.split() if x.strip().isdigit()]
                    self._gpu_free = min(values) if values else None
                except Exception:
                    self._gpu_free = None
                finally:
                    self._gpu_busy = False
            threading.Thread(target=query, daemon=True).start()
        return getattr(self, "_gpu_free", None)

    def status(self) -> dict:
        total, free = hw.memory()
        self.info.update(ram_total=total, ram_free=free, gpu_free_mib=self.live_gpu_free())
        return {
            "proto": PROTO, "version": VERSION, "id": self.id, "name": self.name,
            "cluster": self.cluster, "local": self.local, "api_port": self.api_port,
            "system": self.info, "devices": self.devices, "gpu_warning": self.gpu_warning, "llama_version": self.llama_version,
            "llama_upgrade": getattr(self, "llama_upgrade", ""),
            "addresses": [a for a, _ in interfaces()],  # wired first
            "interfaces": [dict(i, kind=self.link) if self.link and i["kind"] != "other" else i
                           for i in interface_details()],
            "rpc": {"running": self.rpc.running, "host": self.rpc_bind(), "port": self.rpc_port,
                    "available": bool(runtime.find("rpc")),
                    "log": "" if self.rpc.running else self.rpc.tail(4),
                    "last_crash": self.rpc.prev_tail(25)},
            "serve": {"running": self.serve.running, "state": self.serve_state if self.serve.running
                      or self.serve_state == "downloading" else ("error" if self.serve_error else "stopped"),
                      "model": self.serve_model, "port": self.serve_port, "error": self.serve_error,
                      "available": bool(runtime.find("server"))},
            "download": self.download,
            "paused": self.paused,
            "models": self.models(),
        }

    # ------------------------------------------------------------ rpc (split mode)

    def rpc_bind(self) -> str:
        return self.rpc_host or "0.0.0.0"

    def _windows_stay_awake(self) -> None:
        """Windows twin of macOS "caffeinate -s": while on mains power, ask Windows not to sleep (no
        settings are changed); on battery, let it sleep normally. Re-checked every minute."""
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

        class PowerStatus(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        while not self.stop_event.is_set():
            status = PowerStatus()
            on_power = kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status.ACLineStatus == 1
            kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on_power else 0))
            self.stop_event.wait(60)
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)

    def pause(self) -> None:
        """Stop all work and free memory, but stay reachable so the dashboard can resume it."""
        self.paused = True
        save_config(paused=True)
        self.rpc.stop()
        self.stop_serve()

    def resume(self) -> None:
        self.paused = False
        save_config(paused=False)
        if self.rpc_autostart and runtime.find("rpc") and not self.paused:
            self.start_rpc()

    def self_update(self, url: str, handler) -> None:
        """Replace this device's Multi-Compute LLM code with the coordinator's copy, then restart in place."""
        import io
        import os
        import sys
        import urllib.request
        import zipfile
        code_dir = Path(__file__).resolve().parent.parent
        if (code_dir / ".git").exists():
            return handler.error("This device runs a development copy (a git checkout); update it with git.", 409)
        if not url.startswith("http://"):
            return handler.error("bad update URL", 400)
        with urllib.request.urlopen(url, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for member in archive.namelist():
            if not member.startswith("MultiLLM/") or ".." in member or member.endswith("/"):
                continue
            target = code_dir / member[len("MultiLLM/"):]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
        handler.send_json({"ok": True, "restarting": True})

        def restart():
            time.sleep(0.5)
            self.rpc.stop()
            self.serve.stop()
            # orig_argv is the real command line ("python3 -m multillm agent ..." or the service launcher)
            os.execv(sys.executable, [sys.executable] + list(getattr(sys, "orig_argv", sys.argv))[1:])
        threading.Thread(target=restart, daemon=True).start()

    def _kill_stale_rpc(self) -> None:
        """A worker left behind by an agent that died still holds the RPC port, so a fresh one could not
        start. Nothing else uses this port, so an old llama.cpp worker on it is ours to stop."""
        if not tcp_open("127.0.0.1", self.rpc_port, 0.25):
            return
        name = "ggml-rpc-server.exe" if sys.platform == "win32" else "ggml-rpc-server"
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/IM", name], capture_output=True, timeout=15)
            else:
                subprocess.run(["pkill", "-f", str(runtime.require("rpc"))], capture_output=True, timeout=15)
        except Exception:
            return
        for _ in range(20):
            if not tcp_open("127.0.0.1", self.rpc_port, 0.25):
                return
            time.sleep(0.25)

    def start_rpc(self) -> None:
        if self.paused:
            raise RuntimeError(f"{self.name} is paused. Resume it first.")
        with self.lock:
            if self.rpc.running:
                return
            self._kill_stale_rpc()
            command = [runtime.require("rpc"), "--host", self.rpc_bind(), "--port", str(self.rpc_port)]
            if self.device:
                command += ["--device", self.device]
            if self.threads:
                command += ["--threads", str(self.threads)]
            if self.cache:
                command.append("--cache")
            self.rpc.start(command)
        probe = "127.0.0.1" if self.rpc_bind() == "0.0.0.0" else self.rpc_bind()
        for _ in range(60):
            if tcp_open(probe, self.rpc_port, 0.25):
                return
            if not self.rpc.running:
                raise RuntimeError(f"rpc-server exited: {self.rpc.tail(6)}")
            time.sleep(0.25)
        raise RuntimeError("rpc-server did not start listening")

    # ------------------------------------------------------------ serve (route mode)

    def start_serve(self, model: str, url: str | None, ctx: int, gpu_layers: str) -> None:
        if self.paused:
            raise RuntimeError(f"{self.name} is paused. Resume it first.")
        if "/" in model or "\\" in model or not model.endswith(".gguf"):
            raise RuntimeError("model must be a .gguf file name")
        path = MODELS / model
        binary = runtime.require("server")
        if self.serve_state == "downloading":
            raise RuntimeError("a download is already in progress")
        self.stop_serve()
        self.serve_model, self.serve_error = model, ""

        def run():
            try:
                if not path.exists():
                    if not url:
                        raise RuntimeError(f"{model} is not on this device and no source was given")
                    self.serve_state = "downloading"
                    self.download = {"model": model, "done": 0, "total": 0}
                    download(url, path, self.download, token=self.token)
                    self.download = {}
                self.serve_state = "loading"
                command = [binary, "--model", str(path), "--host", "0.0.0.0",
                           "--port", str(self.serve_port), "--ctx-size", str(ctx),
                           "--gpu-layers", gpu_layers, "--api-key", self.token,
                           "--alias", model.removesuffix(".gguf")]
                command += gguf.chat_template_args(path)  # a stripped template shows <think> as text
                if self.threads:
                    command += ["--threads", str(self.threads)]
                self.serve.start(command)
                while self.serve.running:
                    try:
                        http_json("GET", f"http://127.0.0.1:{self.serve_port}/health", timeout=1)
                        self.serve_state = "ready"
                        return
                    except Exception:
                        time.sleep(0.5)
                raise RuntimeError(self.serve.tail(6) or "llama-server exited")
            except Exception as error:
                self.serve_error = str(error)
                self.serve_state = "error"
                self.download = {}

        threading.Thread(target=run, daemon=True).start()

    def stop_serve(self) -> None:
        self.serve.stop()
        self.serve_state = "stopped"
        self.serve_error = ""

    # ------------------------------------------------------------ discovery

    def beacon(self) -> None:
        message = json.dumps({"proto": PROTO, "cluster": self.cluster, "id": self.id,
                              "name": self.name, "api_port": self.api_port}).encode()
        for target in broadcast_targets():
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                try:
                    sock.sendto(message, (target, DISCOVERY_PORT))
                except OSError:
                    pass  # interface down, Wi-Fi asleep, etc.

    def heartbeat(self) -> None:
        for coordinator in self.join:
            host = coordinator if ":" in coordinator else f"{coordinator}:8700"
            try:
                http_json("POST", f"http://{host}/api/heartbeat", self.status(), self.token, timeout=3)
            except Exception:
                pass

    # ------------------------------------------------------------ run

    def handler(self):
        agent = self

        class Handler(JSONHandler):
            token = agent.token

            def do_GET(self):
                if not self.authorized():
                    return self.error("unauthorized", 401)
                if self.path == "/status":
                    return self.send_json(agent.status())
                self.error("not found", 404)

            def do_POST(self):
                if not self.authorized():
                    return self.error("unauthorized", 401)
                body = self.body()
                try:
                    if self.path == "/rpc/start":
                        agent.start_rpc()
                    elif self.path == "/rpc/stop":
                        agent.rpc.stop()
                    elif self.path == "/serve/start":
                        agent.start_serve(str(body.get("model", "")), body.get("url"),
                                          int(body.get("ctx") or 4096), str(body.get("gpu_layers") or "all"))
                    elif self.path == "/update":
                        return agent.self_update(str(body.get("url", "")), self)
                    elif self.path == "/pause":
                        agent.pause()
                    elif self.path == "/resume":
                        agent.resume()
                    elif self.path == "/serve/stop":
                        agent.stop_serve()
                    else:
                        return self.error("not found", 404)
                except Exception as error:
                    return self.error(str(error), 500)
                self.send_json(agent.status())

        return Handler

    def start(self) -> None:
        ensure_dirs()
        if not self.local and tcp_open("127.0.0.1", self.api_port, 0.5):
            # Another copy of this agent is already running here (e.g. Windows Task Scheduler's
            # 5-minute restart fired after an update replaced the first copy). Leave it alone: a second
            # copy would clear "stale" workers and kill the running one mid-load.
            raise SystemExit(f"[agent] already running on port {self.api_port}; this copy exits")
        import os
        import sys
        if sys.platform == "darwin" and not self.local:
            # A sleeping Mac drops out of the cluster. "caffeinate -s" blocks system sleep only while
            # on AC power (on battery the Mac sleeps normally) and exits when this agent exits.
            try:
                self.caffeinate = subprocess.Popen(["caffeinate", "-s", "-w", str(os.getpid())],
                                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                pass
        if sys.platform == "win32" and not self.local:
            threading.Thread(target=self._windows_stay_awake, daemon=True).start()
        self.llama_version = runtime.version()
        def detect_once():
            devices = runtime.list_devices()
            if self.device:  # rpc-server restricted to e.g. CPU: only advertise what it will use
                devices = [d for d in devices if d["id"] in self.device.split(",")]
            self.devices = devices
            try:
                self.gpu_warning = runtime.gpu_problem(devices)
            except Exception:
                self.gpu_warning = ""

        self.detect_once = detect_once
        self._started_at = time.time()
        threading.Thread(target=detect_once, daemon=True).start()
        if self.rpc_autostart and runtime.find("rpc"):
            try:
                self.start_rpc()
            except RuntimeError as error:
                print(f"[agent] {error}")
        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.api_port), self.handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        if not self.local:
            every(3, self.beacon, self.stop_event)
            if self.join:
                every(5, self.heartbeat, self.stop_event)
        self.supervise = every(5, self.restart_rpc_if_dead, self.stop_event)
        # An NVIDIA driver installed or updated while this agent runs (or one that loads after it at
        # boot) is picked up without a restart or reinstall.
        every(120, self.watch_gpu, self.stop_event)
        # After an Update brings code that expects a newer llama.cpp, fetch it in the background (the old
        # one keeps working meanwhile), then switch the worker over once no model is using it.
        threading.Thread(target=self.upgrade_llama, daemon=True).start()

    def upgrade_llama(self) -> None:
        backend = runtime.outdated_prebuilt()
        if not backend:
            return
        self.llama_upgrade = f"downloading llama.cpp {runtime.LLAMA_TAG}"
        for attempt in range(1, 6):
            try:
                runtime.install(None if backend == "auto" else backend)
                break
            except Exception as error:
                print(f"[agent] llama.cpp upgrade failed (attempt {attempt}): {error}", flush=True)
                self.llama_upgrade = f"llama.cpp {runtime.LLAMA_TAG} download failed, retrying: {error}"
                if self.stop_event.wait(60 * attempt):
                    return
        else:
            return
        self.llama_version = runtime.version_cached = runtime.version()
        self.detect_once()
        self.llama_upgrade = ""
        print(f"[agent] llama.cpp is now {self.llama_version}", flush=True)
        while self.rpc.running and not self.stop_event.is_set():
            if self.rpc_idle():
                print("[agent] restarting the llama.cpp worker on the new version", flush=True)
                with self.lock:
                    self.rpc.stop()
                if self.rpc_autostart:
                    self.start_rpc()
                return
            self.stop_event.wait(10)

    @staticmethod
    def has_gpu(devices: list[dict]) -> bool:
        return any(not d["id"].startswith("CPU") for d in devices)

    def rpc_idle(self) -> bool:
        """No model is using this device's worker right now (every connection it accepted has closed)."""
        try:
            text = self.rpc.log.read_text(errors="replace")
        except OSError:
            return True
        return text.count("Accepted client connection") <= text.count("Client connection closed")

    def watch_gpu(self) -> None:
        if time.time() - getattr(self, "_started_at", 0) < 60:
            return  # startup detection is still running
        if self.device and not any(not d.startswith("CPU") for d in self.device.split(",")):
            return  # this worker was deliberately limited to the CPU
        if not self.has_gpu(self.devices):
            if getattr(self, "_nvidia", None) is None:
                self._nvidia = runtime.has_nvidia_gpu()  # the card itself doesn't come and go
            if not self._nvidia:
                return
            self.detect_once()
            if not self.has_gpu(self.devices):
                return
            print(f"[agent] GPU now usable: {', '.join(d['name'] for d in self.devices)}", flush=True)
            self._gpu_restart_pending = True
        # The running worker started without the GPU; restart it so it uses it, but never mid-model.
        if getattr(self, "_gpu_restart_pending", False) and self.rpc.running and self.rpc_idle():
            print("[agent] restarting the llama.cpp worker so it uses the GPU", flush=True)
            self._gpu_restart_pending = False
            with self.lock:
                self.rpc.stop()
            self.start_rpc()
        elif not self.rpc.running:
            self._gpu_restart_pending = False

    def restart_rpc_if_dead(self) -> None:
        """Keep this device's llama.cpp worker up. It can exit when a client disconnects badly, crash
        during a load, or fail to start (port still held, driver still loading). Before, only a worker
        that had been running and then exited was restarted; one that failed to start stayed down."""
        if self.paused or self.rpc.running or not runtime.find("rpc"):
            return
        if self.rpc.process is None and not self.rpc_autostart:
            return  # the coordinator's own worker is started only when a model needs it
        if tcp_open("127.0.0.1", self.rpc_port, 0.5):
            return  # a worker is serving this port (e.g. one started before an update): never kill it
        self.rpc.process = None
        now_ = time.time()
        if now_ - getattr(self, "_rpc_retry_at", 0) < 30:
            return  # don't hammer a worker that keeps failing
        self._rpc_retry_at = now_
        try:
            self.start_rpc()
            print("[agent] llama.cpp worker was down; restarted it", flush=True)
        except Exception as error:
            print(f"[agent] llama.cpp worker won't start: {error}", flush=True)

    def shutdown(self, keep_rpc: bool = False) -> None:
        self.stop_event.set()
        if not keep_rpc:  # kept when the coordinator hands a running model to its next start
            self.rpc.stop()
        self.serve.stop()
        if hasattr(self, "httpd"):
            self.httpd.shutdown()


def describe(agent: Agent) -> str:
    s = agent.info
    gb = s["ram_total"] / 2**30
    lines = [f"Multi-Compute LLM agent '{agent.name}' ({s['os']}, {s['cpu']}, {gb:.1f} GB RAM)",
             f"  control API  : 0.0.0.0:{agent.api_port}",
             f"  rpc-server   : {agent.rpc_bind()}:{agent.rpc_port} "
             f"({'running' if agent.rpc.running else 'not running'})",
             f"  addresses    : {', '.join(a for a, _ in interfaces()) or lan_ip()}",
             f"  discovery    : UDP broadcast on {', '.join(broadcast_targets())}"]
    if agent.join:
        lines.append(f"  heartbeat to : {', '.join(agent.join)}")
    if not runtime.find("rpc"):
        lines.append("  WARNING: llama.cpp not found here. Run `python3 -m multillm install` first.")
    return "\n".join(lines)
