"""Command line: `python3 -m multillm <command>`."""

from __future__ import annotations

import argparse
import signal
import sys
import threading

from . import runtime
from .common import AGENT_PORT, COORD_PORT, RPC_PORT, SERVE_PORT, VERSION, interfaces, lan_ip, load_token, tailscale_info


def wait_forever(stop) -> int:
    import faulthandler
    import time as _time
    faulthandler.enable()  # a hard crash still leaves a trace in the log
    done = threading.Event()
    reason = {"why": "unknown"}
    def stop_on(sig, _frame=None):
        reason["why"] = signal.Signals(sig).name
        done.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop_on)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # closing the terminal must not kill it
    print(f"[{_time.strftime('%Y-%m-%d %H:%M:%S')}] started (pid {__import__('os').getpid()})", flush=True)
    try:
        while not done.wait(1):
            pass
    finally:
        print(f"\n[{_time.strftime('%Y-%m-%d %H:%M:%S')}] stopping ({reason['why']})", flush=True)
        stop()
    return 0


def cmd_up(args) -> int:
    from .coordinator import Coordinator
    token = load_token(args.token, create=True)
    coord = Coordinator(token, port=args.port, models_dirs=args.models_dir, with_agent=not args.no_agent)
    coord.start()
    addresses = [a for a, _ in interfaces()] or [lan_ip()]
    print(f"Multi-Compute LLM {VERSION} coordinator running.\n")
    print(f"  Dashboard : http://{addresses[0]}:{args.port}   (cluster token: {token})")
    print(f"  OpenAI API: http://{addresses[0]}:{args.port}/v1  (for Open WebUI etc.; API key = the token)")
    if ts := tailscale_info():
        print(f"  Tailscale : http://{ts['ip']}:{args.port}/v1  (from any device on your tailnet)")
    print(f"  Models    : {coord.models_dirs[0]}\n")
    print("To add a device, open the dashboard and use the command in 'Add a device'.\n")
    return wait_forever(coord.shutdown)


def strip_token(argv: list[str]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "--token":
            skip = True
        elif not a.startswith("--token="):
            out.append(a)
    return out


def cmd_agent(args) -> int:
    from .agent import Agent, describe
    from .common import save_config
    token = load_token(args.token, create=False)
    save_config(agent_args=strip_token(sys.argv[2:]))  # remembered for `service install`
    agent = Agent(token, name=args.name, api_port=args.api_port, rpc_port=args.rpc_port,
                  serve_port=args.serve_port, rpc_host=args.rpc_host, join=args.join,
                  rpc_autostart=not args.no_rpc, device=args.device, threads=args.threads,
                  cache=not args.no_cache, link=args.link)
    if args.paused:
        agent.paused = True
        save_config(paused=True)
    agent.start()
    print(describe(agent))
    print("\nUse a trusted network: llama.cpp's rpc-server has no authentication. Ctrl-C to stop.")
    return wait_forever(agent.shutdown)


def cmd_service(args, agent_parser) -> int:
    from . import service
    extra = list(args.extra or [])
    role = "agent"
    if "--coordinator" in extra:
        extra.remove("--coordinator")
        role = "coordinator"
    if args.action == "install" and extra:
        if role == "agent":
            options = agent_parser.parse_args(extra)  # validate now, not at next boot
            if options.token:
                load_token(options.token, create=True)
        extra = strip_token(extra)
        if role == "agent":
            from .common import save_config
            save_config(agent_args=extra)
    service.run(args.action, role, extra)
    return 0


BENCH_PROMPTS = [
    "Write a 200-word story about a robot gardener.",
    "Explain how a CPU cache works, in about 150 words.",
    "List 12 creative uses for an old laptop, one line each.",
]


def cmd_bench(args) -> int:
    """Measure what you feel when chatting: wait for the first word, reading speed, writing speed."""
    import json
    import time
    import urllib.request
    from .common import http_json
    token = args.token or load_token(None, create=False)
    base = args.url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    models = http_json("GET", f"{base}/v1/models", token=token).get("data", [])
    if not models:
        print("No model is running. Start one from the dashboard first.")
        return 1
    model = args.model or models[0]["id"]
    print(f"Speed test: {model} via {base}  ({args.runs} prompts, up to {args.tokens} tokens each)\n")
    rows = []
    for prompt in (BENCH_PROMPTS * 3)[:args.runs]:
        body = json.dumps({"model": model, "stream": True, "max_tokens": args.tokens,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        request = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers=headers)
        start, first, timings, backend = time.time(), None, {}, ""
        with urllib.request.urlopen(request, timeout=900) as response:
            backend = response.headers.get("X-MultiLLM-Backend", "")
            for line in response:
                line = line.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                timings = chunk.get("timings") or timings
                delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.time()
        row = (first - start if first else 0, timings.get("prompt_per_second", 0),
               timings.get("predicted_per_second", 0), timings.get("predicted_n", 0))
        rows.append(row)
        print(f"  {prompt[:44]:46} first word {row[0]:5.1f}s | reading {row[1]:6.0f} tok/s | "
              f"writing {row[2]:5.1f} tok/s ({row[3]} tokens)")
    avg = lambda i: sum(r[i] for r in rows) / len(rows)
    print(f"\n  Average: first word {avg(0):.1f}s | reading {avg(1):.0f} tok/s | writing {avg(2):.1f} tok/s"
          f"   [{backend.replace(':', ' on ')}]")
    print("  Writing speed is what you feel while it types. Reading speed is how fast it takes in your prompt.")
    return 0


def cmd_install(args) -> int:
    runtime.install(args.backend)
    return 0


def cmd_build(args) -> int:
    runtime.build(args.backend, args.jobs, args.bin_dir)
    return 0


def cmd_doctor(args) -> int:
    from . import hw
    info = hw.system_info()
    print(f"Multi-Compute LLM {VERSION}")
    print(f"  system   : {info['os']} / {info['arch']} / {info['cpu']} ({info['cores']} cores)")
    print(f"  memory   : {info['ram_total'] / 2**30:.1f} GB total, {info['ram_free'] / 2**30:.1f} GB free")
    from .common import interface_details
    print(f"  network  : " + ", ".join(f"{i['address']} {i['name']} [{i['kind']}]" for i in interface_details()))
    print(f"  rpc      : {runtime.find('rpc') or 'MISSING'}")
    print(f"  server   : {runtime.find('server') or 'missing (fine for split-only workers)'}")
    print(f"  llama.cpp: {runtime.version() or 'unknown'} (cluster expects {runtime.LLAMA_TAG})")
    for d in runtime.list_devices():
        print(f"  device   : {d['id']} {d['name']} — {d['free_mib']} MiB free of {d['total_mib']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="multillm", description="Cluster spare devices into one local LLM.")
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("up", help="Run the coordinator (dashboard, API) on your main computer")
    up.add_argument("--port", type=int, default=COORD_PORT)
    up.add_argument("--token", help="Use a specific cluster token instead of the saved/generated one")
    up.add_argument("--models-dir", action="append", help="Extra folder of .gguf files (repeatable)")
    up.add_argument("--no-agent", action="store_true", help="Don't use this computer's own CPU/GPU")
    up.set_defaults(run=cmd_up)

    agent = sub.add_parser("agent", help="Join this device to the cluster as a worker")
    agent.add_argument("--token", help="Cluster token from the coordinator (saved after first use)")
    agent.add_argument("--join", action="append", metavar="HOST[:PORT]",
                       help="Coordinator address. Needed when Wi-Fi/LAN blocks broadcast. Repeatable.")
    agent.add_argument("--name", help="Display name (default: hostname)")
    agent.add_argument("--api-port", type=int, default=AGENT_PORT)
    agent.add_argument("--rpc-port", type=int, default=RPC_PORT)
    agent.add_argument("--serve-port", type=int, default=SERVE_PORT)
    agent.add_argument("--rpc-host", help="Bind rpc-server to one address (default: all interfaces)")
    agent.add_argument("--device", help="llama.cpp device for rpc-server, e.g. CPU, CUDA0, Vulkan0")
    agent.add_argument("--threads", type=int, help="CPU threads (phones: try big-core count)")
    agent.add_argument("--no-rpc", action="store_true", help="Don't start rpc-server until asked")
    agent.add_argument("--no-cache", action="store_true", help="Don't cache received weights on disk")
    agent.add_argument("--paused", action="store_true",
                       help="Start paused (takes no work until you click Resume). For risky hardware.")
    agent.add_argument("--link", choices=("ethernet", "wifi"),
                       help="Override wired/Wi-Fi detection (wired devices get priority)")
    agent.set_defaults(run=cmd_agent)

    install = sub.add_parser("install", help="Download the matching prebuilt llama.cpp (recommended)")
    install.add_argument("--backend", choices=("cpu", "cuda", "vulkan"),
                         help="Default: CUDA if an NVIDIA GPU is found, else CPU (Metal on Apple Silicon)")
    install.set_defaults(run=cmd_install)

    build = sub.add_parser("build", help="Compile llama.cpp from source (only if install doesn't work)")
    build.add_argument("--backend", choices=("cpu", "metal", "cuda", "vulkan"))
    build.add_argument("--jobs", type=int, default=4)
    build.add_argument("--bin-dir", help="Use an existing RPC-enabled llama.cpp build instead")
    build.set_defaults(run=cmd_build)

    svc = sub.add_parser("service", help="Run at startup in the background; start/stop/uninstall it",
                         description="install: run at startup (agent by default; add --coordinator on the "
                                     "main computer). Extra agent options (e.g. --join IP) can follow.")
    svc.add_argument("action", choices=("install", "start", "stop", "uninstall", "status"))
    svc.add_argument("extra", nargs=argparse.REMAINDER, help="--coordinator, or agent options")
    svc.set_defaults(run=lambda a: cmd_service(a, agent))

    bench = sub.add_parser("bench", help="Measure the running model's speed (tokens per second)")
    bench.add_argument("--url", default="http://127.0.0.1:8700", help="Coordinator address")
    bench.add_argument("--token", help="Cluster token (default: the one saved on this device)")
    bench.add_argument("--model", help="Model name (default: the first running one)")
    bench.add_argument("--runs", type=int, default=3)
    bench.add_argument("--tokens", type=int, default=200, help="Max tokens to write per prompt")
    bench.set_defaults(run=cmd_bench)

    doctor = sub.add_parser("doctor", help="Show what this device can contribute")
    doctor.set_defaults(run=cmd_doctor)

    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    try:
        return args.run(args)
    except (RuntimeError, OSError) as error:
        print(f"multillm: {error}", file=sys.stderr)
        return 1
