"""The coordinator: finds nodes, runs split and routed models, serves the dashboard + OpenAI API."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import socket
import threading
import time
import urllib.error
import sys
import subprocess
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from . import common, gguf, hw, runtime
from .agent import Agent, Proc
from .common import (LOGS, AGENT_PORT, COORD_PORT, DISCOVERY_PORT, HOME, MODELS, PROTO, SPLIT_PORT,
                     VERSION, JSONHandler, cluster_id, download, ensure_dirs, every, http_json,
                     config, interfaces, lan_ip, link_rank, now, save_config, tailscale_info, tcp_open)

WEB = Path(__file__).resolve().parent / "web"
OFFLINE_AFTER = 15  # seconds without contact


class Node:
    def __init__(self, node_id: str, host: str, api_port: int):
        self.id, self.host, self.api_port = node_id, host, api_port
        self.status: dict = {}
        self.last_seen = 0.0
        self.via: set[str] = set()
        self.error = ""
        self.host_ok: dict[str, float] = {}  # address -> last successful contact
        self.direct_ok = 0.0
        self.drops: list[dict] = []  # recent times it went offline, why, and when it came back
        self.heard_at = 0.0  # last announcement we heard but couldn't connect back to
        self.was_online = False

    @property
    def online(self) -> bool:
        return now() - self.last_seen < OFFLINE_AFTER

    @property
    def local(self) -> bool:
        return bool(self.status.get("local"))

    def kind_of(self, host: str) -> str:
        if self.local:
            return "local"
        for i in self.status.get("interfaces", []):
            if i.get("address") == host:
                return i.get("kind", "unknown")
        return "unknown"

    @property
    def link(self) -> str:
        return self.kind_of(self.host)

    @property
    def rank(self) -> int:
        return link_rank(self.link)

    def choose_host(self) -> None:
        """Talk to the node over its best working link: Ethernet beats Wi-Fi beats VPN."""
        fresh = [h for h, t in self.host_ok.items() if now() - t < OFFLINE_AFTER]
        if fresh:
            self.host = min(fresh, key=lambda h: (link_rank(self.kind_of(h)), -self.host_ok[h]))

    def api(self, path: str) -> str:
        return f"http://{self.host}:{self.api_port}{path}"

    def view(self) -> dict:
        return {"id": self.id, "host": self.host, "link": self.link, "rank": self.rank,
                "api_port": self.api_port, "online": self.online,
                "reachable": self.local or now() - self.direct_ok < OFFLINE_AFTER,
                "heard_blocked": not self.online and now() - self.heard_at < OFFLINE_AFTER,
                "drops": self.drops[-5:], "drops_24h": sum(1 for d in self.drops if now() - d["at"] < 86400),
                "last_seen": self.last_seen, "via": sorted(self.via), "error": self.error, **self.status}


class Usage:
    """Tokens in and out: each recent request (live while it runs) and totals kept on disk."""

    def __init__(self):
        self.path = HOME / "usage.json"
        self.lock = threading.Lock()
        self.recent: list[dict] = []
        try:
            saved = json.loads(self.path.read_text())
            self.total, self.hours = saved["total"], saved["hours"]
        except (OSError, ValueError, KeyError):
            self.total, self.hours = {"in": 0, "out": 0, "requests": 0}, {}

    def begin(self, raw: bytes, agent: str, model: str) -> dict:
        try:
            messages = json.loads(raw).get("messages") or []
            first = next((m.get("content") for m in messages if m.get("role") == "user"), "")
        except (ValueError, AttributeError):
            first = ""
        background = isinstance(first, str) and first.lstrip().startswith("### Task:")
        entry = {"at": now(), "model": model, "state": "reading", "in": None, "cached": 0, "out": 0,
                 "source": "Background job" if background else "Dashboard chat" if "Mozilla" in agent else "App"}
        with self.lock:
            self.recent = (self.recent + [entry])[-30:]
        return entry

    @staticmethod
    def feed(entry: dict, chunk: bytes, tail: bytes) -> bytes:
        """Follow a reply as it passes through. Returns the end of it, where llama.cpp puts its counts."""
        words = chunk.count(b'"delta":{"content":') + chunk.count(b'"delta":{"reasoning_content":') \
            + chunk.count(b'"delta":{"tool_calls":')
        if words:
            if not entry["out"]:
                entry.update(state="writing", first_at=now())
            entry["out"] += words
            spent = now() - entry["first_at"]
            if spent > 1:
                entry["out_speed"] = round(entry["out"] / spent, 1)
        return (tail + chunk)[-65536:]

    def finish(self, entry: dict, tail: bytes, ok: bool) -> None:
        entry["seconds"] = round(now() - entry["at"], 1)
        found = re.findall(rb'"timings"\s*:\s*(\{[^{}]*\})', tail)
        try:
            t = json.loads(found[-1]) if found else {}
        except ValueError:
            t = {}
        if t:
            entry["cached"] = int(t.get("cache_n") or 0)
            entry["in"] = int(t.get("prompt_n") or 0) + entry["cached"]
            entry["out"] = int(t.get("predicted_n") or 0)
            entry["in_speed"] = round(t.get("prompt_per_second") or 0, 1)
            entry["out_speed"] = round(t.get("predicted_per_second") or 0, 1)
        entry["state"] = "done" if ok and t else "stopped" if not ok else "done"
        if not entry["out"] and not entry["in"]:
            return
        with self.lock:
            this = int(now() // 3600)
            self.hours = {h: v for h, v in self.hours.items() if int(h) > this - 24}
            for sums in (self.total, self.hours.setdefault(str(this), {"in": 0, "out": 0, "requests": 0})):
                sums["in"] += entry["in"] or 0
                sums["out"] += entry["out"]
                sums["requests"] += 1
            try:
                self.path.write_text(json.dumps({"total": self.total, "hours": self.hours}))
            except OSError:
                pass

    def view(self) -> dict:
        with self.lock:
            recent_hours = [v for h, v in self.hours.items() if int(h) > int(now() // 3600) - 24]
            return {"recent": [dict(e) for e in reversed(self.recent)], "total": dict(self.total),
                    "day": {k: sum(v[k] for v in recent_hours) for k in ("in", "out", "requests")}}


class Coordinator:
    def __init__(self, token: str, port: int = COORD_PORT, models_dirs: list[str] | None = None,
                 with_agent: bool = True, bind: str = "0.0.0.0"):
        self.token, self.port, self.bind = token, port, bind
        self.ts_job: dict = {}
        self.cluster = cluster_id(token)
        self.models_dirs = [MODELS] + [Path(d).expanduser() for d in (models_dirs or [])]
        self.nodes: dict[str, Node] = {}
        self.lock = threading.RLock()
        self.manual_path = HOME / "nodes.json"
        self.names_path = HOME / "names.json"  # display names you gave devices, by device id
        try:
            self.names: dict[str, str] = json.loads(self.names_path.read_text())
        except (OSError, ValueError):
            self.names = {}
        self.stop_event = threading.Event()
        self.agent = (Agent(token, api_port=AGENT_PORT, rpc_autostart=False, local=True, rpc_host="127.0.0.1")
                      if with_agent else None)
        self.split = Proc("split")
        self.split_info: dict = {"state": "stopped"}
        self.pulls: dict[str, dict] = {}
        self.inflight: dict[str, int] = {}
        self.last_used: dict[str, float] = {}
        self.pressure: dict[str, int] = {}
        self.last_recover = 0.0
        self.load_events()
        # What "Start" last asked for. mode "single" = one device serves the whole model (Auto picked it);
        # mode "split" = shared across devices (see split_info).
        self.run_info: dict = {"mode": None}
        self.last_rebalance = 0.0
        self.split_ran_at = 0.0  # when a split model last held memory on the devices
        self.requests_served = 0
        self.usage = Usage()

    # ------------------------------------------------------------ nodes

    def manual(self) -> list[str]:
        try:
            return json.loads(self.manual_path.read_text())
        except (OSError, ValueError):
            return []

    def apply_name(self, status: dict) -> dict:
        """Show the name you gave a device everywhere (cards, layers, events); keep its own as `own_name`."""
        own = status.get("own_name") or status.get("name")
        name = self.names.get(status.get("id", ""))
        return {**status, "own_name": own, "name": name or own}

    def rename(self, node_id: str, name: str) -> None:
        name = " ".join(str(name or "").split())[:40]
        with self.lock:
            node = self.nodes.get(node_id)
            if not node:
                raise RuntimeError(f"unknown device {node_id}")
            old = node.status.get("name", node_id)
            if name and name != node.status.get("own_name"):
                self.names[node_id] = name
            else:
                self.names.pop(node_id, None)  # empty (or its own name): back to the device's hostname
            ensure_dirs()
            self.names_path.write_text(json.dumps(self.names, indent=2))
            node.status = self.apply_name(node.status)
            new = node.status.get("name", node_id)
        if new != old:
            self.event(f"Renamed {old} to {new}")

    def save_manual(self, entries: list[str]) -> None:
        ensure_dirs()
        self.manual_path.write_text(json.dumps(sorted(set(entries)), indent=2))

    def upsert(self, status: dict, host: str, via: str) -> Node | None:
        if status.get("cluster") != self.cluster or status.get("proto") != PROTO:
            return None
        with self.lock:
            node = self.nodes.get(status["id"])
            if node is None:
                node = self.nodes[status["id"]] = Node(status["id"], host, int(status["api_port"]))
            node.api_port = int(status["api_port"])
            status = self.apply_name(status)
            node.status, node.last_seen, node.error = status, now(), ""
            node.host_ok[host] = now()
            node.choose_host()
            node.via.add(via)
            return node

    def fetch(self, host: str, port: int, via: str) -> Node | None:
        status = http_json("GET", f"http://{host}:{port}/status", token=self.token, timeout=3)
        node = self.upsert(status, host, via)
        if node:
            node.direct_ok = now()  # we can open connections to it (not just hear its check-ins)
        return node

    def poll(self) -> None:
        """Refresh every node; on failure try its other addresses (Ethernet <-> Wi-Fi failover)."""
        with self.lock:
            nodes = list(self.nodes.values())
        def refresh(node: Node):
            # Try addresses best link first, so a node that gets plugged in moves to Ethernet,
            # and one whose cable is pulled falls back to Wi-Fi.
            hosts = sorted({node.host, *node.status.get("addresses", [])},
                           key=lambda h: (link_rank(node.kind_of(h)), h != node.host))
            for host in hosts:
                if host != node.host and not tcp_open(host, node.api_port, 0.5):
                    continue
                try:
                    self.fetch(host, node.api_port, next(iter(node.via), "manual"))
                    return
                except Exception as error:
                    node.error = str(error)
                    node.host_ok.pop(host, None)
        threads = [threading.Thread(target=refresh, args=(n,), daemon=True) for n in nodes]
        for entry in self.manual():
            host, _, port = entry.partition(":")
            if not any(n.host == host and n.api_port == int(port or AGENT_PORT) and n.online for n in nodes):
                threads.append(threading.Thread(
                    target=lambda h=host, p=int(port or AGENT_PORT): self._try_fetch(h, p, "manual"), daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=4)
        self.track_drops(nodes)
        self.check_split()
        self.check_single()

    @staticmethod
    def drop_reason(error: str) -> str:
        e = error.lower()
        if "refused" in e:
            return ("The machine is on the network but Multi-Compute LLM isn't answering: it stopped, crashed, or its "
                    "firewall is blocking it.")
        if "timed out" in e or "no route" in e or "unreachable" in e or "host is down" in e:
            return "The machine stopped answering on the network: asleep, turned off, or its Wi-Fi/cable dropped."
        if "401" in e or "different cluster" in e:
            return "It answers, but with a different cluster token."
        return error[:160] or "It stopped checking in."

    UNSTABLE_FOR = 600      # a device that dropped in the last 10 min sits out of new loads
    GONE_AFTER = 45         # only tear a running model down after a device is gone this long

    def event(self, text: str) -> None:
        """Append to a small on-disk log (survives restarts) shown on the dashboard."""
        line = json.dumps({"at": now(), "text": text})
        self.events = (getattr(self, "events", []) + [json.loads(line)])[-50:]
        try:
            ensure_dirs()
            with (HOME / "logs" / "events.jsonl").open("a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def load_events(self) -> None:
        try:
            lines = (HOME / "logs" / "events.jsonl").read_text().splitlines()[-50:]
            self.events = [json.loads(l) for l in lines if l.strip()]
        except (OSError, ValueError):
            self.events = []

    def unstable(self, node: Node) -> bool:
        return any(now() - d["at"] < self.UNSTABLE_FOR for d in node.drops)

    def stable_ids(self, node_ids: list[str]) -> tuple[list[str], list[str]]:
        """Split requested devices into (usable, left out because they dropped recently)."""
        keep, out = [], []
        with self.lock:
            for nid in node_ids:
                node = self.nodes.get(nid)
                (out if node and self.unstable(node) else keep).append(nid)
        return keep, out

    @staticmethod
    def partial_plan(plan: list, devices: list, gone: set) -> list | None:
        """Hand each gone device's block of layers to the nearest surviving devices that have room,
        closest first. Every survivor keeps its own count, so a device next to the gap keeps all its
        layers and one further away only shifts by the few layers that flowed past it; nearly everything
        reloads from each device's own disk cache. None if the survivors can't hold the gone layers."""
        spare = {d["node"]: d.get("spare_layers", 0) for d in devices}
        counts = [[nid, k] for nid, k in plan]
        for i, (nid, k) in enumerate(list(counts)):
            if nid not in gone:
                continue
            left = k
            nearest = sorted((x for x in range(len(counts)) if counts[x][0] not in gone), key=lambda x: (abs(x - i), x > i))
            for j in nearest:
                take = min(left, spare.get(counts[j][0], 0))
                counts[j][1] += take
                spare[counts[j][0]] = spare.get(counts[j][0], 0) - take
                left -= take
                if not left:
                    break
            if left > 0:
                return None
        return [(nid, k) for nid, k in counts if nid not in gone]

    @staticmethod
    def gpu_free_now(node: Node, reported: float) -> float:
        """A discrete GPU's free memory, capped by the live nvidia-smi figure its agent sends."""
        live = node.status.get("system", {}).get("gpu_free_mib")
        return reported if live is None else min(reported, live)

    def spare_capacity_mib(self, node: Node) -> float:
        """What an idle device could hold right now (same headroom rules as a normal load)."""
        st, system = node.status, node.status.get("system", {})
        gpus = st.get("devices") or []
        ram_free = system.get("ram_free", 0) / 2**20
        if gpus and system.get("platform") != "darwin":   # NVIDIA etc.: its own video memory
            return self.gpu_free_now(node, max(g.get("free_mib", 0) for g in gpus)) * 0.92 - 384
        return ram_free * 0.92 - 384 - (self.reserve_mib(system) if system.get("platform") == "darwin" else 0)

    def spare_plan(self, plan: list, gone: set, spares: list[str], per_layer: float) -> list | None:
        """Put an unused ticked device exactly where the gone one was, with its exact layers, so every
        other device keeps its block. None if no spare can hold the gone block(s)."""
        out, free = [], list(spares)
        for nid, k in plan:
            if nid not in gone:
                out.append((nid, k))
                continue
            pick = next((s_ for s_ in free if self.spare_capacity_mib(self.nodes[s_]) >= k * per_layer), None)
            if not pick:
                return None
            free.remove(pick)
            out.append((pick, k))
        return out

    def track_drops(self, nodes: list) -> None:
        for node in nodes:
            online = node.online
            if node.was_online and not online:
                reason = self.drop_reason(node.error)
                node.drops.append({"at": now(), "reason": reason, "back_at": None})
                node.drops = node.drops[-20:]
                self.event(f"{node.status.get('name', node.id)} dropped: {reason}")
            elif online and not node.was_online and node.drops and node.drops[-1]["back_at"] is None:
                node.drops[-1]["back_at"] = now()
                self.event(f"{node.status.get('name', node.id)} is back after "
                           f"{max(1, round((now() - node.drops[-1]['at']) / 60))} min")
            node.was_online = online

    def check_split(self) -> None:
        """A split model can't survive losing a device: its layers are gone. If a device in it goes
        offline or is paused, reload the model on the devices that are left."""
        info = self.split_info
        if info.get("state") not in ("loading", "ready"):
            return
        # The model server itself died (an RPC device vanished mid-word, out of memory...): reload
        # without the devices that dropped recently, at most once per cooldown.
        if info.get("state") == "ready" and not self.split.running:
            if now() - self.last_recover > 180:
                self.last_recover = now()
                self.event(f"The model server for {info.get('model')} stopped unexpectedly; reloading it "
                           "without any devices that dropped recently.")
                keep, out = self.stable_ids(info.get("requested", info.get("nodes", [])))
                try:
                    self.split_info = {"state": "stopped"}
                    self.start_split(info["model"], keep, info["ctx"], info["use_local"], {},
                                     info.get("prefer_wired", False))
                    self.split_info["notice"] = ("The model server stopped unexpectedly, so it reloaded"
                                                 + (f" without {', '.join(self.nodes[n].status.get('name', n) for n in out)}" if out else "") + ".")
                except Exception as error:
                    self.split_info = {**info, "state": "error", "error": f"reload after a crash failed: {error}"}
            return
        with self.lock:
            # A device counts as gone only after GONE_AFTER seconds: one missed check-in (Wi-Fi blip,
            # busy machine) shouldn't throw away a loaded model.
            gone = {i: self.nodes[i] for i in info.get("nodes", []) if i in self.nodes
                    and ((now() - self.nodes[i].last_seen > self.GONE_AFTER) or self.nodes[i].status.get("paused"))}
            if (self.agent and self.agent.paused and self.agent.id in self.nodes
                    and any(d.get("link") == "local" for d in info.get("devices", []))):
                gone[self.agent.id] = self.nodes[self.agent.id]
        if not gone:
            self.check_memory_pressure()
            return
        names = ", ".join(n.status.get("name", i) for i, n in gone.items())
        self.event(f"{names} left the running model, so it's reloading on the remaining devices.")
        why = "was paused" if all(n.online for n in gone.values()) else "went offline"
        self.split.stop()
        with self.lock:
            remaining = [i for i in info.get("requested", info.get("nodes", []))
                         if i in self.nodes and self.nodes[i].online and not self.nodes[i].status.get("paused")
                         and i not in gone and not self.unstable(self.nodes[i])]
        if not remaining and not info.get("use_local"):
            info.update(state="error", error=f"{names} {why}, and no other devices are left for the split model.")
            return
        plan, spare_used = None, []
        if info.get("layer_plan"):
            plan = self.partial_plan(info["layer_plan"], info.get("devices", []), set(gone))
            if plan is None and info.get("n_layers"):
                # The others can't absorb it: slot in a ticked-but-unused device, if one is healthy.
                in_split = {nid for nid, _ in info["layer_plan"]}
                with self.lock:
                    spares = [n for n in info.get("requested", []) if n not in in_split and n in self.nodes
                              and self.nodes[n].online and self.nodes[n].status.get("reachable", True)
                              and not self.nodes[n].status.get("paused") and not self.unstable(self.nodes[n])
                              and now() - self.nodes[n].direct_ok < OFFLINE_AFTER]
                per_layer = self.need_mib(self.model_path(info["model"]), info["ctx"]) / info["n_layers"]
                plan = self.spare_plan(info["layer_plan"], set(gone), spares, per_layer)
                if plan:
                    spare_used = [nid for nid, _ in plan if nid not in in_split]
        try:
            self.split_info = {"state": "stopped"}
            if plan:
                moved = sum(k for nid, k in info["layer_plan"] if nid in gone)
                order = [nid for nid, _ in plan]
                self.start_split(info["model"], order, info["ctx"], info["use_local"], {},
                                 info.get("prefer_wired", False), layer_plan=plan)
                if spare_used:
                    spare_names = ", ".join(self.nodes[n].status.get("name", n) for n in spare_used)
                    self.split_info["notice"] = (f"{names} {why}. {spare_names} stepped in and took exactly its "
                                                 f"{moved} layers; every other device kept its layers.")
                    self.event(f"Spare {spare_names} replaced {names} ({moved} layers); other devices unchanged.")
                else:
                    self.split_info["notice"] = (f"{names} {why}. Only its {moved} layers moved to the neighbouring "
                                                 "devices; the others kept their layers and reload them from their own disk.")
                    self.event(f"Partial rebalance: moved {moved} layers from {names}; other devices unchanged.")
            else:
                self.start_split(info["model"], remaining, info["ctx"], info["use_local"], {},
                                 info.get("prefer_wired", False))
                self.split_info["notice"] = f"{names} {why}, so the model is reloading on the remaining devices."
        except Exception as error:
            self.split_info = {**info, "state": "error",
                               "error": f"{names} {why}; reloading without it failed: {error}"}

    # A machine is "squeezed" when its free RAM stays under this for PRESSURE_POLLS checks in a row
    # (~30 s). Rebalancing reloads the model, so it's rate-limited and waits for a quiet moment.
    PRESSURE_POLLS = 8
    REBALANCE_COOLDOWN = 600

    @staticmethod
    def reserve_mib(system: dict) -> float:
        """RAM a machine should keep for its owner: 10% of total, at least 3 GB."""
        return max(3 * 1024, (system.get("ram_total", 0) / 2**20) * 0.10)

    SLOTS = 4          # conversations + one slot kept for background jobs (see start_split, proxy)
    UBATCH = 1024      # prompt tokens per trip through the chain (llama.cpp's default is 512)
    GPU_RESERVE_MIB = 1536       # kept free on a discrete GPU at load time (see place())
    GPU_LOW_MIB = 512            # less than this free on a GPU holding layers = someone else needs it
    IDLE_BEFORE_REBALANCE = 30   # seconds without requests before a non-urgent rebalance

    def node_pressure(self, node: Node) -> tuple[bool, bool, float]:
        """(low, critical, what it could hold now in MiB on top of nothing) for a device in the split.
        Macs and CPU boxes hold their layers in system RAM; a discrete GPU (NVIDIA) holds them in video
        memory, so for those only video memory counts."""
        system = node.status.get("system", {})
        share = sum(d.get("share_mib", 0) for d in self.split_info.get("devices", []) if d.get("node") == node.id)
        gpu_free = system.get("gpu_free_mib")
        discrete = bool(node.status.get("devices")) and system.get("platform") != "darwin"
        if discrete:
            if gpu_free is None:
                return False, False, 0
            # The model's own buffers (KV cache, compute) fill a GPU's spare memory as it loads, so little
            # free is normal. Only memory taken since it loaded means another program wants the GPU.
            base = self.split_info.setdefault("gpu_base", {}).setdefault(node.id, gpu_free)
            taken = max(0, base - gpu_free)
            if taken < 256:
                return False, False, share
            return gpu_free < self.GPU_LOW_MIB, gpu_free < self.GPU_LOW_MIB / 2, share - taken - 256
        if not system.get("ram_total"):
            return False, False, 0
        free, reserve = system.get("ram_free", 0) / 2**20, self.reserve_mib(system)
        return free < reserve, free < reserve * 0.5, free + share - reserve

    @staticmethod
    def shrink_plan(plan: list, devices: list, give: dict) -> list | None:
        """Move only `give[node]` layers off each squeezed device to its nearest neighbours with spare
        room; everyone else keeps their block, so nearly everything reloads from each device's own disk.
        Devices left with 0 layers drop out. None if the neighbours can't take them."""
        spare = {d["node"]: d.get("spare_layers", 0) for d in devices}
        counts = [[nid, k] for nid, k in plan]
        for i, (nid, k) in enumerate(list(counts)):
            left = min(give.get(nid, 0), k)
            if not left:
                continue
            counts[i][1] -= left
            nearest = sorted((x for x in range(len(counts)) if counts[x][0] not in give),
                             key=lambda x: (abs(x - i), x > i))
            for j in nearest:
                take = min(left, spare.get(counts[j][0], 0))
                counts[j][1] += take
                spare[counts[j][0]] -= take
                left -= take
                if not left:
                    break
            if left:
                return None
        return [(nid, k) for nid, k in counts if k > 0]

    def check_memory_pressure(self) -> None:
        info = self.split_info
        if info.get("state") != "ready":
            return
        squeezed, critical, room = [], False, {}
        with self.lock:
            for nid in info.get("nodes", []):
                node = self.nodes.get(nid)
                if not node:
                    continue
                low, crit, room[nid] = self.node_pressure(node)
                self.pressure[nid] = self.pressure.get(nid, 0) + 1 if low else 0
                if self.pressure[nid] >= self.PRESSURE_POLLS:
                    squeezed.append(nid)
                    critical = critical or crit
        if not squeezed:
            return
        if now() - self.last_rebalance < self.REBALANCE_COOLDOWN or self.inflight.get("split", 0):
            return  # not yet: recently rebalanced, or someone is mid-answer
        if not critical and now() - getattr(self, "last_request", 0) < self.IDLE_BEFORE_REBALANCE:
            return  # not urgent: wait for a quiet moment so nobody waits on the reload
        self.last_rebalance = now()
        names = ", ".join(self.nodes[n].status.get("name", n) for n in squeezed)
        for n in squeezed:
            self.pressure[n] = 0
        # Shift only the layers each squeezed device can no longer hold; everyone else keeps theirs.
        plan = info.get("layer_plan") or []
        per = (sum(d.get("share_mib", 0) for d in info.get("devices", [])) / max(1, info.get("n_layers") or 1))
        give = {}
        for nid in squeezed:
            have = dict(plan).get(nid, 0)
            can = max(0, int(room.get(nid, 0) / per)) if per else 0
            if can < have:
                give[nid] = have - can
        new_plan = self.shrink_plan(plan, info.get("devices", []), give) if plan and give else None
        try:
            self.split_ran_at = now()
            self.split.stop()
            self.split_info = {"state": "stopped"}
            if new_plan:
                moved = sum(give.values())
                self.event(f"{names} needed memory back: moving {moved} layer{'s' if moved != 1 else ''} to the "
                           "neighbouring devices; the others keep theirs")
                self.start_split(info["model"], [nid for nid, _ in new_plan], info["ctx"], info["use_local"], {},
                                 info.get("prefer_wired", False), layer_plan=new_plan, _sliver_pass=True,
                                 _notice=f"{names} needed memory back, so {sum(give.values())} of its layers moved to "
                                         "its neighbours.")
            else:
                hints = {nid: r for nid, r in room.items()}
                remaining = [n for n in info.get("requested", info.get("nodes", []))
                             if n in self.nodes and self.nodes[n].online and not self.nodes[n].status.get("paused")
                             and not (n in squeezed and room.get(n, 0) < 1024)]
                self.event(f"{names} needed memory back: reloading with a smaller share there")
                self.start_split(info["model"], remaining, info["ctx"], info["use_local"], {},
                                 info.get("prefer_wired", False), hints=hints,
                                 _notice=f"{names} needed its memory back, so the model reloaded with a smaller "
                                         "share there and more on the other devices.")
        except Exception as error:
            self.split_info = {**info, "state": "error",
                               "error": f"{names} ran low on memory; rebalancing failed: {error}"}

    def _try_fetch(self, host, port, via):
        try:
            self.fetch(host, port, via)
        except Exception:
            pass

    def listen(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind(("", DISCOVERY_PORT))
        sock.settimeout(1)
        while not self.stop_event.is_set():
            try:
                data, (host, _) = sock.recvfrom(2048)
                beacon = json.loads(data)
            except (TimeoutError, socket.timeout, ValueError):
                continue
            except OSError:
                time.sleep(1)
                continue
            if not isinstance(beacon, dict) or beacon.get("cluster") != self.cluster:
                continue
            with self.lock:
                node = self.nodes.get(str(beacon.get("id")))
            if node is not None and node.online and host in node.host_ok:
                node.last_seen = node.host_ok[host] = now()
                node.via.add("broadcast")
            else:
                threading.Thread(target=self._heard, daemon=True, args=(host, beacon)).start()

    def _heard(self, host: str, beacon: dict) -> None:
        """A device announced itself. Try to connect; if we can't, remember that we heard it, so the
        dashboard can say "running, but its firewall blocks us" instead of a misleading "offline"."""
        port = int(beacon.get("api_port") or AGENT_PORT)
        try:
            self.fetch(host, port, "broadcast")
        except Exception as error:
            node_id = str(beacon.get("id"))
            with self.lock:
                node = self.nodes.get(node_id)
                if node is None:  # never reached it: keep a placeholder so it shows up at all
                    node = self.nodes[node_id] = Node(node_id, host, port)
                    node.status = {"name": str(beacon.get("name") or host), "proto": PROTO}
                node.heard_at, node.heard_host = now(), host
                node.error = str(error)

    def node(self, node_id: str) -> Node:
        with self.lock:
            node = self.nodes.get(node_id)
        if not node:
            raise RuntimeError(f"unknown node {node_id}")
        if not node.online:
            raise RuntimeError(f"{node.status.get('name', node_id)} is offline")
        return node

    def call(self, node: Node, path: str, body: dict | None = None, timeout: float = 30) -> dict:
        status = http_json("POST", node.api(path), body or {}, self.token, timeout=timeout)
        self.upsert(status, node.host, next(iter(node.via), "manual"))
        return status

    # ------------------------------------------------------------ models

    def models(self) -> list[dict]:
        seen, out = set(), []
        for folder in self.models_dirs:
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.gguf")):
                if path.name not in seen and not re.search(r"-0000[2-9]-of-|-000[1-9]\d-of-", path.name):
                    seen.add(path.name)
                    out.append({"name": path.name, "size": path.stat().st_size, "path": str(path)})
        return out

    def model_path(self, name: str) -> Path:
        for m in self.models():
            if m["name"] == name:
                return Path(m["path"])
        raise RuntimeError(f"model {name} not found in {', '.join(map(str, self.models_dirs))}")

    @staticmethod
    def model_set(name: str) -> re.Pattern:
        """Matches `name` and, for a model split into parts (-00001-of-00002), all of its parts."""
        m = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", name)
        return re.compile(re.escape(m[1]) + r"-\d{5}-of-" + m[2] + r"\.gguf" if m else re.escape(name))

    def model_in_use(self, name: str) -> str:
        """Why `name` can't be deleted right now, or "" if nothing needs the file."""
        running = self.running_request() or {}
        split = self.split_info
        if running.get("model") == name or (split.get("model") == name
                                            and split.get("state") in ("preparing", "loading", "ready")):
            return "it's running. Stop it on the Run a model page first."
        with self.lock:
            nodes = list(self.nodes.values())
        for node in nodes:
            serve = node.status.get("serve", {})
            busy = ("downloading", "loading", "ready") if node.local else ("downloading",)
            if node.online and serve.get("model") == name and serve.get("state") in busy:
                doing = "copying" if serve["state"] == "downloading" else "running"
                return f"{node.status.get('name', node.id)} is {doing} it. Stop it there first."
        return ""

    def delete_model(self, name: str) -> None:
        """Delete a model from this computer (every part of a split one), or cancel its download and
        delete what arrived so far. Copies that devices keep for running it alone are left there."""
        parts = self.model_set(name)
        with self.lock:
            pulls = [n for n in self.pulls if parts.fullmatch(n) and self.pulls[n].get("state") != "done"]
            files = [f for folder in self.models_dirs if folder.is_dir() for f in folder.iterdir()
                     if parts.fullmatch(f.name.removesuffix(".part"))]
            if not pulls and not files:
                raise RuntimeError(f"{name} isn't on this computer")
            why = self.model_in_use(name)
            if why:
                raise RuntimeError(f"Can't delete {name}: {why}")
            if (config().get("last_run") or {}).get("model") == name:
                save_config(last_run=None)  # nothing left to bring back after a restart
            for n in pulls:
                self.pulls[n]["cancelled"] = True  # its download thread stops at the next chunk
                self.remember_pull(n, None)
            try:
                for f in files:
                    f.unlink(missing_ok=True)
            except OSError as error:
                raise RuntimeError(f"Couldn't delete {f.name}: {error}") from None
            for n in [n for n in self.pulls if parts.fullmatch(n)]:
                if self.pulls[n].get("state") != "downloading":
                    self.pulls.pop(n)
        self.event(f"Cancelled the download of {name}" if pulls else f"Deleted {name}")

    @staticmethod
    def resolve_model_url(text: str) -> list[str]:
        """Turn what people paste into direct .gguf download links. Accepts a direct link, a Hugging Face
        file page (/blob/), or a repository with a quantization the way Ollama names them:
        `ollama run hf.co/owner/repo:Q4_K_M`, `hf.co/owner/repo:Q4_K_M`, `huggingface.co/owner/repo`
        (Q4_K_M when none is given). A model split into several files returns all its parts."""
        text = text.strip()
        for prefix in ("ollama run ", "ollama pull "):
            if text.lower().startswith(prefix):
                text = text[len(prefix):].strip()
        if text.startswith(("hf.co/", "huggingface.co/")):
            text = "https://" + text
        text = text.replace("://hf.co/", "://huggingface.co/")
        if text.split("?")[0].endswith(".gguf"):
            return [text.replace("/blob/", "/resolve/")]
        m = re.match(r"https?://huggingface\.co/([^/\s]+)/([^/:\s]+)(?:/tree/[^:\s]*)?(?::(\S+))?/?$", text)
        if not m:
            raise RuntimeError("Paste a link to a .gguf file, or a Hugging Face model like "
                               "hf.co/owner/repo:Q4_K_M (the same name Ollama uses).")
        owner, repo, quant = m.group(1), m.group(2), (m.group(3) or "Q4_K_M")
        try:
            files = http_json("GET", f"https://huggingface.co/api/models/{owner}/{repo}/tree/main?recursive=true", timeout=30)
        except Exception as error:
            raise RuntimeError(f"Couldn't list {owner}/{repo} on Hugging Face: {error}") from None
        token = re.compile(r"(?<![A-Za-z0-9])" + re.escape(quant) + r"(?![A-Za-z0-9_])", re.I)
        ggufs = sorted(f["path"] for f in files if f.get("type") == "file" and ".gguf" in f["path"]
                       and token.search(f["path"].rsplit("/", 1)[-1]) and "mmproj" not in f["path"].lower())
        if not any(".gguf" in f.get("path", "") for f in files):
            # An MLX / safetensors repo (e.g. mlx-community/…): llama.cpp can't load it. Point at a GGUF build.
            base = re.sub(r"(?i)[-_](mlx|\d+bit|4bit|8bit|gguf)$", "", re.sub(r"(?i)[-_](mlx|\d+bit)", "", repo))
            try:
                found = http_json("GET", f"https://huggingface.co/api/models?search={base}&limit=30", timeout=20)
                found = sorted((m for m in found if "gguf" in m.get("id", "").lower()),
                               key=lambda m: -(m.get("downloads") or 0))
            except Exception:
                found = []
            hint = (f" Try the GGUF version: hf.co/{found[0]['id']}:{quant}" if found
                    else " Search Hugging Face for a -GGUF version of it.")
            raise RuntimeError(f"{owner}/{repo} has no GGUF files (it's MLX or safetensors, which llama.cpp can't "
                               f"load).{hint}")
        # Some repos also keep the same quantization in a subfolder (as one file, or an older build).
        # Download one complete copy: the folder nearest the top, and there only the first model.
        if ggufs:
            first = min(ggufs, key=lambda g: (g.count("/"), g))
            folder, _, name = first.rpartition("/")
            same = Coordinator.model_set(name)
            ggufs = [g for g in ggufs if g.rpartition("/")[0] == folder and same.fullmatch(g.rpartition("/")[2])]
        if not ggufs:
            options = sorted({q.upper() for f in files for q in re.findall(r"(I?Q\d_[A-Z0-9_]+|Q\d_\d|F16|BF16)",
                                                                             f.get("path", ""), re.I)})
            raise RuntimeError(f"No {quant} file in {owner}/{repo}. Available: {', '.join(options) or 'none'}")
        if any(re.search(r"\.part\dof\d$", g) for g in ggufs):
            raise RuntimeError(f"{owner}/{repo} splits {quant} into .partXofY pieces, which have to be joined "
                               "by hand. Pick a smaller quantization that comes as one file.")
        return [f"https://huggingface.co/{owner}/{repo}/resolve/main/{g}" for g in ggufs]

    def pull_any(self, text: str, name: str | None = None) -> list[str]:
        """Start downloading everything `text` refers to (one file, or every part of a split model)."""
        urls = self.resolve_model_url(text)
        return [self.pull(u, name if len(urls) == 1 else None) for u in urls]

    def pull(self, url: str, name: str | None) -> str:
        name = name or unquote(urlparse(url).path.rsplit("/", 1)[-1]).split("?")[0]
        if not name.endswith(".gguf") or "/" in name:
            raise RuntimeError("URL must point at a .gguf file")
        if name in self.pulls and self.pulls[name].get("state") == "downloading":
            raise RuntimeError("already downloading")
        progress = self.pulls[name] = {"state": "downloading", "done": 0, "total": 0, "error": ""}
        self.remember_pull(name, url)

        def run():
            # Big downloads from Hugging Face drop now and then. Each retry resumes from where the
            # last one stopped, with a growing pause; give up only after many failures in a row.
            ensure_dirs()
            for attempt in range(1, 31):
                try:
                    if not progress.get("cancelled"):
                        download(url, MODELS / name, progress)
                        progress.update(state="done", error="")
                        self.remember_pull(name, None)
                        return
                except Exception as err:
                    error = err
                if progress.get("cancelled"):
                    (MODELS / f"{name}.part").unlink(missing_ok=True)
                    with self.lock:
                        if self.pulls.get(name) is progress:
                            self.pulls.pop(name)
                    return
                else:
                    if "404" in str(error) or "401" in str(error):
                        break  # wrong link: retrying won't help
                    progress["error"] = f"connection dropped, resuming (attempt {attempt + 1})"
                    for _ in range(min(60, 5 * attempt)):
                        if not progress.get("cancelled"):
                            time.sleep(1)
            progress.update(state="error", error=f"download failed: {error}")
        threading.Thread(target=run, daemon=True).start()
        return name

    def remember_pull(self, name: str, url: str | None) -> None:
        """Keep unfinished downloads on disk so a restart picks them back up."""
        path = HOME / "downloads.json"
        with self.lock:
            try:
                pending = json.loads(path.read_text())
            except (OSError, ValueError):
                pending = {}
            if url:
                pending[name] = url
            else:
                pending.pop(name, None)
            ensure_dirs()
            path.write_text(json.dumps(pending, indent=2))

    def resume_pulls(self) -> None:
        try:
            pending = json.loads((HOME / "downloads.json").read_text())
        except (OSError, ValueError):
            return
        for name, url in pending.items():
            if (MODELS / name).exists():
                self.remember_pull(name, None)
            else:
                try:
                    self.pull(url, name)
                except Exception:
                    pass

    # ------------------------------------------------------------ split mode

    def start_split(self, model: str, node_ids: list[str], ctx: int, use_local: bool,
                    weights: dict[str, float], prefer_wired: bool = False,
                    hints: dict[str, float] | None = None, layer_plan: list | None = None,
                    _sliver_pass: bool = False, _notice: str = "", _retry: int = 0) -> None:
        """layer_plan: [(node_id, n_layers), ...] in device order, from a partial rebalance. Each device
        then gets exactly that block, so devices whose block didn't change load it from their own
        on-disk cache and only the moved layers cross the network."""
        hints = hints or {}
        if self.split_info.get("state") in ("preparing", "loading"):
            raise RuntimeError("a split model is already starting")
        if self.agent and self.agent.paused:
            use_local = False  # this computer is paused: it sits out like any other device
        path = self.model_path(model)
        server = runtime.require("server")
        # A ticked machine that's asleep or off sits out instead of failing the whole load.
        offline = [self.nodes[n].status.get("name", n) if n in self.nodes else "a device not seen since the restart"
                   for n in node_ids if n not in self.nodes or not self.nodes[n].online]
        if offline:
            node_ids = [n for n in node_ids if n in self.nodes and self.nodes[n].online]
            _notice = ((_notice + " ") if _notice else "") + "Left out because they're offline: " + ", ".join(offline) + "."
        self.stop_split()
        self.split_info = {"state": "preparing", "model": model, "nodes": node_ids, "requested": node_ids,
                           "ctx": ctx, "use_local": use_local, "prefer_wired": prefer_wired, "error": "",
                           "warning": "", "devices": [], "started": now(),
                           "sliver_pass": _sliver_pass, **({"notice": _notice} if _notice else {})}

        def run():
            info = self.split_info
            try:
                # The live GPU figure is up to 15 s old, so right after a model stops it still counts that
                # model's own memory as taken. Let it catch up before placing layers by it.
                if any(n in self.nodes and self.nodes[n].status.get("system", {}).get("gpu_free_mib") is not None
                       for n in node_ids):
                    while (wait := self.split_ran_at + 18 - now()) > 0 and self.split_info is info:
                        time.sleep(min(1, wait))
                endpoints: dict[str, str] = {}  # endpoint -> node id
                for node_id in node_ids:
                    node = self.node(node_id)
                    if node.local:
                        continue  # the coordinator's own devices are used directly
                    if node.status.get("paused"):
                        continue  # paused devices sit out
                    try:
                        status = self.call(node, "/rpc/start")
                    except OSError as error:
                        raise RuntimeError(
                            f"Can't connect to {node.status.get('name', node_id)} at {node.host}. It checks in, but "
                            "its firewall blocks incoming connections. The fix is shown on its card.") from error
                    rpc = status["rpc"]
                    host = node.host if rpc["host"] in ("0.0.0.0", "") else rpc["host"]
                    endpoint = f"{host}:{rpc['port']}"
                    if not tcp_open(host, rpc["port"], 3):
                        raise RuntimeError(f"cannot reach rpc-server on {status['name']} at {endpoint}")
                    endpoints[endpoint] = node_id
                endpoints = self.healthy_workers(endpoints, info)
                if not endpoints and not use_local:
                    raise RuntimeError("pick at least one node, or include this computer")

                # The coordinator's own CPU only shows up as a device through its local rpc-server.
                # Offer it (as the slowest tier) when this machine has no GPU, e.g. the Proxmox LXC.
                if use_local and self.agent and not self.agent.devices and runtime.find("rpc"):
                    self.agent.start_rpc()
                    endpoints[f"127.0.0.1:{self.agent.rpc_port}"] = self.agent.id

                def place(eps: dict[str, str]) -> list[dict]:
                    devices = runtime.list_devices(list(eps))
                    for d in devices:
                        match = next((ep for ep in eps if ep in d["name"]), None)
                        d["node"] = eps.get(match) if match else (self.agent.id if self.agent else "local")
                        d["remote"] = bool(match)
                        node = self.nodes.get(d["node"])
                        d["link"] = "local" if (not match or match.startswith("127.")) else (node.link if node else "unknown")
                        # Speed tier: 0 = GPU (Metal/CUDA/ROCm/Vulkan), 2 = CPU. A remote rpc-server
                        # is a GPU if its agent reported GPU devices (it hides them when run with --device CPU).
                        if not match:
                            d["tier"] = 0
                        else:
                            d["tier"] = 0 if (node and node.status.get("devices")) else 2
                        d["kind"] = "GPU" if d["tier"] == 0 else "CPU"
                        # A CPU device's "free memory" comes from llama.cpp, which in a container sees the
                        # whole host (e.g. 62 GB on a 24 GB-capped LXC). Trust what the agent measured.
                        # Size shares from memory the machine really has free. llama.cpp over-reports
                        # CPU devices in containers (host RAM), and on Apple Silicon the GPU shares the
                        # Mac's RAM, so the GPU's "free" is a theoretical max, not what's free now.
                        unified = (node.status.get("system", {}).get("platform") == "darwin") if node else False
                        if d["tier"] == 0 and match and not unified:
                            # A discrete GPU (CUDA/Vulkan) also needs room for llama.cpp's compute buffers
                            # and the desktop. Filling it to the brim crashes its worker mid-load.
                            d["reserve_mib"] = d.get("reserve_mib", 0) + 1536
                            # On Windows llama.cpp reports nearly the whole card as free even while other
                            # programs fill it; overfilling it spills into RAM and crawls. nvidia-smi knows.
                            d["free_mib"] = self.gpu_free_now(node, d["free_mib"])
                        if d["tier"] == 2 or unified:
                            agent_free = (node.status.get("system", {}).get("ram_free") if node else None)
                            if d["link"] == "local" and self.agent:
                                agent_free = hw.memory()[1]
                            if agent_free:
                                d["free_mib"] = min(d["free_mib"], int(agent_free / 2**20))
                            if unified and node:  # a Mac someone uses: leave its owner headroom
                                d["reserve_mib"] = self.reserve_mib(node.status.get("system", {}))
                        if d["link"] == "local":
                            # The coordinator also runs the model server itself (embeddings, the head,
                            # file reads): keep 5 GB free on it so the two don't hit its memory cap together.
                            d["reserve_mib"] = d.get("reserve_mib", 0) + 5 * 1024
                        if d["node"] in hints:  # set by a rebalance: what this machine can spare now
                            d["free_mib"] = max(0, min(d["free_mib"], int(hints[d["node"]])))
                    return [d for d in devices if use_local or (d["remote"] and d["link"] != "local")]

                size = path.stat().st_size
                need_mib = self.need_mib(path, ctx)
                chosen = place(endpoints)
                if not chosen:
                    raise RuntimeError("llama.cpp found no usable devices (check that every node runs "
                                       f"llama.cpp {runtime.version()})")
                alloc: dict[str, float] = {}
                if prefer_wired:
                    # Fastest first: a split runs its devices one after another for every token, so
                    # the slowest device holding layers sets the pace. Fill GPUs before CPUs (wired
                    # before Wi-Fi within a tier, bigger first), and only use what's needed to fit.
                    remaining = need_mib
                    for d in sorted(chosen, key=lambda d: (d["tier"], link_rank(d["link"]), -d["free_mib"])):
                        usable = max(0.0, d["free_mib"] * 0.92 - 384 - d.get("reserve_mib", 0))
                        take = min(usable, remaining)
                        if take >= 256:
                            alloc[d["id"]] = take
                            remaining -= take
                        if remaining <= 0:
                            break
                    used_nodes = {d["node"] for d in chosen if d["id"] in alloc}
                    skipped = [n for n in set(endpoints.values()) if n not in used_nodes]
                    if skipped:
                        info["skipped"] = sorted(self.nodes[n].status.get("name", n) if n in self.nodes else n
                                                 for n in skipped)
                        for nid in skipped:
                            try:
                                if self.agent and nid == self.agent.id:
                                    self.agent.rpc.stop()
                                else:
                                    self.call(self.nodes[nid], "/rpc/stop")
                            except Exception:
                                pass
                        info["nodes"] = [n for n in node_ids if n in used_nodes]
                        endpoints = {ep: nid for ep, nid in endpoints.items() if nid in used_nodes}
                        # device ids (RPC0, RPC1, ...) are renumbered when the server list changes
                        by_name = {d["name"]: alloc[d["id"]] for d in chosen if d["id"] in alloc}
                        chosen = [d for d in place(endpoints) if d["name"] in by_name]
                        alloc = {d["id"]: by_name[d["name"]] for d in chosen}
                    else:
                        chosen = [d for d in chosen if d["id"] in alloc]
                    for d in chosen:
                        d["share_mib"] = round(alloc[d["id"]])
                info["devices"] = chosen
                free = sum(d["free_mib"] for d in chosen) * 2**20
                if size > free * 0.92:
                    info["warning"] = (f"Model is {size / 2**30:.1f} GB but the chosen devices report "
                                       f"{free / 2**30:.1f} GB free. Loading may fail or swap.")
                elif any(d["tier"] == 2 for d in chosen) and any(d["tier"] == 0 for d in chosen):
                    info["warning"] = ("This model doesn't fit on the GPUs alone, so some layers are on CPU "
                                       "devices. Those set the speed." if prefer_wired else
                                       "Shared across every ticked device. The CPU devices set the speed; choose "
                                       "\"Fastest\" for speed instead.")

                command = [server, "--model", str(path), "--host", "127.0.0.1", "--port", str(SPLIT_PORT),
                           # Two slots sharing one context pool (no extra memory): chat apps like Open WebUI send
                           # background jobs (titles, tags, follow-ups) between messages; with one slot those
                           # evict the conversation, and the next message re-reads the whole chat from scratch.
                           "--ctx-size", str(ctx), "--gpu-layers", "all", "--split-mode", "layer",
                           "--parallel", str(self.SLOTS), "--kv-unified", "--alias", path.stem,
                           # Read prompts in bigger chunks: each chunk is a full trip through every machine.
                           "--batch-size", "2048", "--ubatch-size", str(self.UBATCH)]
                command += gguf.chat_template_args(path)  # a stripped template shows <think> as text
                if endpoints:
                    command += ["--rpc", ",".join(endpoints)]
                    # By default llama.cpp ships host-resident weights (e.g. the token embeddings) to a
                    # device for every prompt batch. Over the network that's hundreds of MB per prompt.
                    command.append("--no-op-offload")
                    # The server's RAM prompt cache copies the whole KV cache off the devices after
                    # every prompt (~0.5 GB over the network): off. Context checkpoints stay on: hybrid
                    # models (Qwen3-Next) need them to reuse a conversation at all; without them every
                    # message re-reads the whole chat.
                    # Snapshot every 1024 tokens (llama.cpp's default is every 8192), so the part every
                    # request shares, e.g. the ~7,000 tokens of tool descriptions Open WebUI sends with each
                    # message, is reused instead of re-read for every new message or chat.
                    command += ["--cache-ram", "0", "--ctx-checkpoints", "16", "--checkpoint-min-step", "1024"]
                if alloc:
                    command += ["--device", ",".join(d["id"] for d in chosen)]
                    command += ["--tensor-split", ",".join(str(alloc[d["id"]]) for d in chosen)]
                else:
                    # Share: spread the model across the GPUs in proportion to their free memory, so no
                    # single machine carries it all. CPU devices only join when the GPUs can't hold it
                    # (each CPU in the chain slows every word by roughly 10x its share).
                    # One definition of "room", used both to decide whether CPUs can sit out and for the
                    # final check below (they used to differ, so CPUs were dropped and the load then failed).
                    usable = lambda d: max(0.0, d["free_mib"] * 0.92 - 384 - d.get("reserve_mib", 0))
                    gpus = [d for d in chosen if d["tier"] == 0]
                    if not layer_plan and gpus and sum(usable(d) for d in gpus) >= need_mib and len(gpus) < len(chosen):
                        keep_nodes = {d["node"] for d in gpus}
                        cpu_nodes = [n for n in set(endpoints.values()) if n not in keep_nodes]
                        info["skipped"] = sorted(self.nodes[n].status.get("name", n) if n in self.nodes else n
                                                 for n in cpu_nodes)
                        info["skip_reason"] = "CPU devices left out: the GPUs have room for this model."
                        for nid in cpu_nodes:
                            try:
                                if self.agent and nid == self.agent.id:
                                    self.agent.rpc.stop()
                                else:
                                    self.call(self.nodes[nid], "/rpc/stop")
                            except Exception:
                                pass
                        info["nodes"] = [n for n in node_ids if n in keep_nodes]
                        endpoints = {ep: nid for ep, nid in endpoints.items() if nid in keep_nodes}
                        chosen = [d for d in place(endpoints) if d["tier"] == 0]
                        info["devices"] = chosen
                        info["warning"] = ""
                    # Size shares from corrected free memory (llama.cpp over-reports CPU devices in
                    # containers). If the GPUs can hold it, spread across them in proportion to free
                    # memory. If not, fill the GPUs first and give the CPUs only the remainder, in
                    # proportion to theirs, since every GB on a CPU slows every word.
                    gpu_devs = [d for d in chosen if d["tier"] == 0]
                    cpu_devs = [d for d in chosen if d["tier"] != 0]
                    gpu_room = sum(usable(d) for d in gpu_devs)
                    room = sum(usable(d) for d in chosen)
                    planned = dict(layer_plan or [])
                    if planned and all(d["node"] in planned for d in chosen):
                        # A partial rebalance was sized against what each device could hold when the
                        # model was loaded; right now they still report the old share as "in use".
                        room = max(room, need_mib)
                    if room < need_mib:
                        # Never hand a device more than it can hold: an over-full device gets its worker
                        # killed mid-load (e.g. a container's memory cap) and takes the model down with it.
                        raise RuntimeError(
                            f"Not enough memory on the ticked devices: this model needs {need_mib / 1024:.1f} GB, "
                            f"they can hold {room / 1024:.1f} GB. Tick more devices (or include this computer) "
                            "and Start again.")
                    if gpu_devs and cpu_devs and gpu_room < need_mib:
                        for d in gpu_devs:
                            d["share_mib"] = round(usable(d))
                        rest = need_mib - gpu_room
                        cpu_room = sum(usable(d) for d in cpu_devs) or 1
                        for d in cpu_devs:  # each CPU device gets the same fraction of what it can hold
                            d["share_mib"] = round(rest * usable(d) / cpu_room)
                    else:
                        for d in chosen:     # same fraction of each device's usable memory
                            d["share_mib"] = round(need_mib * usable(d) / room)
                    # Turn shares into whole blocks of layers per device (or use the rebalance plan),
                    # and remember them so a later drop only moves the dropped device's block.
                    n_layers = gguf.block_count(path) or 0
                    plan = dict(layer_plan or [])
                    # Reuse the last layout for this model when the same machines are in it and each still
                    # has room for its block. Every worker then finds its layers already cached on its own
                    # disk and nothing is sent over the network; a shifted layout re-sends every moved layer.
                    saved = (config().get("layouts") or {}).get(model) or []
                    saved_plan = {nid: k for nid, k in saved}
                    per = need_mib / n_layers if n_layers else 0
                    if plan and all(d["node"] in plan for d in chosen):
                        order = [nid for nid, _ in (layer_plan or [])]
                        chosen.sort(key=lambda d: order.index(d["node"]) if d["node"] in order else len(order))
                        info["devices"] = chosen
                    if not plan and n_layers and saved_plan and set(saved_plan) == {d["node"] for d in chosen} \
                            and len(chosen) == len(saved_plan) and sum(saved_plan.values()) == n_layers \
                            and all(usable(d) >= saved_plan[d["node"]] * per * 0.97 for d in chosen):
                        order = [nid for nid, _ in saved]
                        chosen.sort(key=lambda d: order.index(d["node"]))
                        info["devices"] = chosen
                        plan = saved_plan
                        info["reused_layout"] = True
                    if n_layers and plan and sum(plan.get(d["node"], 0) for d in chosen) == n_layers \
                            and all(d["node"] in plan for d in chosen):
                        counts = [plan[d["node"]] for d in chosen]
                    elif n_layers:
                        exact = [n_layers * d["share_mib"] / max(1, sum(x["share_mib"] for x in chosen)) for d in chosen]
                        counts = [int(x) for x in exact]
                        for i in sorted(range(len(chosen)), key=lambda i: exact[i] - counts[i], reverse=True)[:n_layers - sum(counts)]:
                            counts[i] += 1
                    else:
                        counts = [max(1, d["share_mib"]) for d in chosen]
                    per_layer = need_mib / n_layers if n_layers else 0
                    # Every machine in the chain costs a network round trip per token, however few layers
                    # it holds. A machine that would get under 2 layers sits out when the others can take
                    # them; then the split is worked out again without it.
                    if n_layers and not layer_plan and not info.get("sliver_pass"):
                        tiny = [d["node"] for d, k in zip(chosen, counts) if k < 2]
                        others = sum(usable(d) for d, k in zip(chosen, counts) if k >= 2)
                        if tiny and others >= need_mib and len(set(d["node"] for d in chosen)) - len(set(tiny)) >= 1:
                            names = sorted({self.nodes[n].status.get("name", n) if n in self.nodes else n for n in tiny})
                            self.event("Left out " + ", ".join(names) + ": each would hold under 2 layers, and every "
                                       "machine adds a network round trip to every word")
                            for nid in set(tiny):
                                try:
                                    if self.agent and nid == self.agent.id:
                                        self.agent.rpc.stop()
                                    elif nid in self.nodes:
                                        self.call(self.nodes[nid], "/rpc/stop")
                                except Exception:
                                    pass
                            keep_ids = [n for n in node_ids if n not in tiny]
                            keep_local = use_local and not (self.agent and self.agent.id in tiny)
                            self.split_info = {**info, "state": "stopped"}
                            return self.start_split(model, keep_ids, ctx, keep_local, hints, prefer_wired,
                                                    _sliver_pass=True,
                                                    _notice=f"Left out because they'd hold under 2 layers (each machine "
                                                            f"adds a round trip to every word): {', '.join(names)}.")
                    first = 0
                    for d, k in zip(chosen, counts):
                        d["layers"] = [first, first + k - 1] if n_layers else None
                        if n_layers:
                            d["share_mib"] = round(k * per_layer)
                            d["spare_layers"] = max(0, int((usable(d) - k * per_layer) / per_layer)) if per_layer else 0
                        first += k
                    info["layer_plan"] = [(d["node"], k) for d, k in zip(chosen, counts)]
                    info["n_layers"] = n_layers
                    command += ["--device", ",".join(d["id"] for d in chosen)]
                    command += ["--tensor-split", ",".join(str(max(1, k)) for k in counts)]
                info["command"] = " ".join(command)
                info["state"] = "loading"
                self.split.start(command)
                while self.split.running:
                    try:
                        http_json("GET", f"http://127.0.0.1:{SPLIT_PORT}/health", timeout=1)
                        info["state"] = "ready"
                        info["ready_at"] = now()
                        if info.get("layer_plan"):  # remembered so the next Start reuses it (see above)
                            layouts = config().get("layouts") or {}
                            layouts[model] = info["layer_plan"]
                            save_config(layouts=layouts)
                        took = info["ready_at"] - info.get("started", info["ready_at"])
                        self.event(f"{model} ready in {took:.0f} s" + (" (same layout as last time, layers "
                                   "loaded from each device's own disk)" if info.get("reused_layout") else ""))
                        return
                    except Exception:
                        time.sleep(0.5)
                raise RuntimeError(self.split.tail(8) or "llama-server exited")
            except Exception as error:
                text = str(error)
                worker_died = any(x in text for x in ("send failed", "recv failed", "RPC server crashed",
                                                      "malformed response"))
                if worker_died and _retry < 2 and info.get("layer_plan") and self.split_info is info:
                    # A worker died mid-load (seen on Windows GPU workers taking in a new layout over the
                    # network). Workers restart themselves within seconds, and what they already received
                    # is cached on their disk, so the same layout usually loads on the next try.
                    self.event(f"A device's worker crashed while loading {model}; retrying with the same "
                               f"layout (attempt {_retry + 2} of 3)")
                    self.split.stop()
                    time.sleep(15)
                    self.split_info = {**info, "state": "stopped"}
                    return self.start_split(model, info.get("nodes") or node_ids, ctx, use_local, weights,
                                            prefer_wired, hints, info["layer_plan"], _sliver_pass=True,
                                            _notice=info.get("notice", ""), _retry=_retry + 1)
                info.update(state="error", error=text)

        threading.Thread(target=run, daemon=True).start()

    @staticmethod
    def add_date(raw: bytes) -> bytes:
        """Tell the model today's date. Its training data is a year or more old, so without this it treats
        old search results ("iPhone 16, 2024") as current. Added to the start of the system message; it
        changes once a day, so it doesn't break the reuse of the conversation between messages."""
        try:
            body = json.loads(raw)
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                return raw
            note = (f"Today's date is {time.strftime('%A, %B %-d, %Y')}. Your training data is older than this: "
                    "for anything recent (products, prices, news, versions), prefer the newest information from "
                    "search results or tools over your own memory.")
            first = messages[0]
            if first.get("role") == "system" and isinstance(first.get("content"), str):
                if "Today's date is" not in first["content"]:
                    first["content"] = note + "\n\n" + first["content"]
            else:
                messages.insert(0, {"role": "system", "content": note})
            return json.dumps(body).encode()
        except (ValueError, AttributeError, TypeError):
            return raw

    @classmethod
    def route_slot(cls, raw: bytes) -> bytes:
        """Send chat apps' background jobs (Open WebUI's title, tags, follow-up and autocomplete prompts,
        which start with "### Task:" and carry no tools) to the last slot. Otherwise one can land in the
        slot holding a conversation's snapshot and overwrite it, and the next message re-reads the whole
        chat, including the ~7,000 tokens of tool descriptions Open WebUI sends."""
        try:
            body = json.loads(raw)
            messages = body.get("messages") or []
            first = next((m.get("content") for m in messages if m.get("role") == "user"), "")
            if not body.get("tools") and isinstance(first, str) and first.lstrip().startswith("### Task:"):
                body["id_slot"] = cls.SLOTS - 1
                # A chat title doesn't need hundreds of words of thinking, written while your answer
                # shares the same devices and slows to half speed.
                body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "enable_thinking": False}
                return json.dumps(body).encode()
        except (ValueError, AttributeError):
            pass
        return raw

    def test_searxng(self, url: str) -> None:
        """Check a SearXNG server works for Open WebUI (it needs JSON results) and remember its address
        for the dashboard's setup steps. The result is shown on the dashboard, never raised."""
        url = url.strip().rstrip("/")
        if url and "://" not in url:
            url = "http://" + url
        url = url.removesuffix("/search")
        result = {"url": url, "checked": now()}
        if not url:
            self.searxng = None
            save_config(searxng_url=None)
            return
        try:
            import urllib.parse
            import urllib.request
            with urllib.request.urlopen(f"{url}/search?q=open+webui&format=json", timeout=15) as response:
                data = json.loads(response.read())
            result.update(ok=True, results=len(data.get("results") or []),
                          failed_engines=[e[0] if isinstance(e, list) else e for e in data.get("unresponsive_engines") or []])
        except urllib.error.HTTPError as error:
            result.update(ok=False, error=("SearXNG answered, but JSON results are switched off (403). Add json "
                                           "to search → formats in its settings.yml and restart it." if error.code == 403
                                           else f"SearXNG answered with an error: {error.code} {error.reason}"))
        except ValueError:
            result.update(ok=False, error="That address answered, but not with SearXNG's JSON results. Check the "
                                          "address and that json is in search → formats in settings.yml.")
        except Exception as error:
            result.update(ok=False, error=f"Can't reach SearXNG at {url}: {error}")
        self.searxng = result
        save_config(searxng_url=url)

    # ------------------------------------------------------------ tailscale

    LXC_TUN_LINES = "lxc.cgroup2.devices.allow: c 10:200 rwm\nlxc.mount.entry: /dev/net/tun dev/net/tun none bind,create=file"

    def tailscale_connect(self) -> None:
        """Dashboard's "Connect to Tailscale": install it if needed, start it, and surface the sign-in link.
        Progress goes to self.ts_job, which the dashboard shows."""
        if self.ts_job.get("state") in ("installing", "starting", "login"):
            return
        self.ts_job = {"state": "starting"}

        def fail(text: str, **extra) -> None:
            self.ts_job = {"state": "error", "error": text, **extra}

        def run():
            import shutil
            try:
                if not sys.platform.startswith("linux"):
                    return fail("Install the Tailscale app on this computer (tailscale.com/download) and sign in "
                                "there. This page picks it up within 30 seconds.")
                if os.geteuid() != 0:
                    return fail("The coordinator isn't running as root, so it can't set up Tailscale. Run "
                                "\"curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up\" on it.")
                if not os.path.exists("/dev/net/tun"):
                    # Without it tailscaled can only run in userspace mode, which would make this machine's
                    # localhost-only ports (llama.cpp's, no password) reachable from the whole tailnet.
                    return fail("This machine has no /dev/net/tun (usual in a Proxmox LXC container). On the "
                                "Proxmox host, add these two lines to /etc/pve/lxc/<container-id>.conf, restart "
                                "the container, then click Connect again:", need_tun=True, lines=self.LXC_TUN_LINES)
                if not shutil.which("tailscale"):
                    self.ts_job = {"state": "installing"}
                    self.event("Installing Tailscale")
                    done = subprocess.run(["sh", "-c", "curl -fsSL https://tailscale.com/install.sh | sh"],
                                          capture_output=True, text=True, timeout=900)
                    if done.returncode or not shutil.which("tailscale"):
                        return fail("Installing Tailscale failed:\n" + (done.stdout + done.stderr)[-600:])
                subprocess.run(["systemctl", "enable", "--now", "tailscaled"], capture_output=True, timeout=60)
                self.ts_job = {"state": "starting"}
                # Waits until someone signs in through the printed link (or returns at once if already signed in).
                proc = subprocess.Popen(["tailscale", "up"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True)
                self.ts_proc = proc
                output = []
                for line in proc.stdout:
                    output.append(line)
                    if m := re.search(r"https://login\.tailscale\.com/\S+", line):
                        self.ts_job = {"state": "login", "url": m.group(0)}
                proc.wait()
                if proc.returncode:
                    return fail("tailscale up failed:\n" + "".join(output)[-600:])
                common.reset_tailscale_cache()
                info = tailscale_info()
                self.ts_job = {"state": "connected"}
                self.event(f"On the tailnet as {info['name'] if info else 'this machine'}")
            except Exception as error:
                fail(f"Couldn't set up Tailscale: {error}")
            finally:
                self.ts_proc = None

        threading.Thread(target=run, daemon=True).start()

    def tailscale_disconnect(self) -> None:
        if getattr(self, "ts_proc", None):
            self.ts_proc.kill()
        subprocess.run(["tailscale", "down"], capture_output=True, timeout=30)
        common.reset_tailscale_cache()
        self.ts_job = {}
        self.event("Left the tailnet (tailscale down)")

    def log_request(self, path: str, raw: bytes, agent: str) -> None:
        """What each API request contained (sizes and shape, not the full text): logs/requests.jsonl,
        last 200. It shows why a chat app is slow, e.g. a huge system prompt or tool list it adds."""
        try:
            body = json.loads(raw)
            messages = body.get("messages") or []
            entry = {"at": time.strftime("%H:%M:%S"), "path": path, "client": agent[:60],
                     "chars": len(raw), "stream": body.get("stream"), "max_tokens": body.get("max_tokens"),
                     "tools": len(body.get("tools") or []),
                     "messages": [{"role": m.get("role"), "chars": len(json.dumps(m.get("content", ""))),
                                   "start": (m.get("content") if isinstance(m.get("content"), str)
                                             else json.dumps(m.get("content")))[:160]} for m in messages]}
            log = LOGS / "requests.jsonl"
            lines = log.read_text().splitlines()[-199:] if log.exists() else []
            log.write_text("\n".join(lines + [json.dumps(entry)]) + "\n")
        except Exception:
            pass

    def healthy_workers(self, endpoints: dict[str, str], info: dict) -> dict[str, str]:
        """An open port isn't enough: a worker can accept the connection and then hang up, which kills
        the whole load in its first second. Do the real llama.cpp handshake with each worker (all at
        once), restart any that fail, and leave out any that still won't answer."""
        def answers(endpoint: str) -> bool:
            try:
                return bool(runtime.list_devices(rpc=[endpoint]))
            except Exception:
                return False

        def check(item):
            endpoint, node_id = item
            if answers(endpoint):
                return endpoint, node_id, True
            node = self.nodes.get(node_id)
            try:  # restart that device's worker and try once more
                self.call(node, "/rpc/stop")
                self.call(node, "/rpc/start")
                time.sleep(2)
            except Exception:
                pass
            return endpoint, node_id, answers(endpoint)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, len(endpoints))) as pool:
            results = list(pool.map(check, endpoints.items()))
        bad = [n for _, n, ok in results if not ok]
        for node_id in bad:
            name = self.nodes[node_id].status.get("name", node_id) if node_id in self.nodes else node_id
            self.event(f"{name}'s llama.cpp worker didn't answer (even after a restart), so it sits out this load")
        if bad:
            names = ", ".join(self.nodes[n].status.get("name", n) if n in self.nodes else n for n in bad)
            info["notice"] = (info.get("notice", "") + " " if info.get("notice") else "") + \
                f"Left out because their worker didn't answer: {names}."
            info["nodes"] = [n for n in info.get("nodes", []) if n not in bad]
        return {ep: nid for ep, nid, ok in results if ok}

    def stop_split(self) -> None:
        if self.split.running:
            self.split_ran_at = now()
        self.split.stop()
        if self.agent:
            self.agent.rpc.stop()  # the coordinator's own CPU worker, if it was used
        nodes = self.split_info.get("nodes") or []
        self.split_info = {"state": "stopped"}
        for node_id in nodes:  # free the memory rpc-servers were holding
            try:
                node = self.node(node_id)
                if not node.local:
                    self.call(node, "/rpc/stop")
            except Exception:
                pass

    # ------------------------------------------------------------ auto placement

    @staticmethod
    def need_mib(path: Path, ctx: int) -> float:
        """Memory to run a model: weights + KV cache for the context (read from the model's own header)
        + ~1 GB of working buffers."""
        return path.stat().st_size * 1.05 / 2**20 + gguf.kv_bytes_per_token(path) * ctx / 2**20 + 1024

    def fits_alone(self, node: Node, model: str, need_mib: float, size: int) -> float:
        """MiB this GPU machine can give the whole model, or 0 if it can't host it by itself."""
        st = node.status
        gpus = st.get("devices") or []
        if not gpus or not st.get("serve", {}).get("available") or st.get("paused") or not node.online:
            return 0
        serve = st.get("serve", {})
        if serve.get("model") == model and serve.get("state") in ("ready", "loading", "downloading"):
            return need_mib  # already hosting it
        system = st.get("system", {})
        if system.get("platform") == "darwin":  # unified memory: what the Mac really has free
            usable = min(max(g["free_mib"] for g in gpus), system.get("ram_free", 0) / 2**20) - self.reserve_mib(system)
        else:
            usable = self.gpu_free_now(node, max(g["free_mib"] for g in gpus)) * 0.92 - 384
        has_copy = any(m.get("name") == model for m in st.get("models", []))
        if not has_copy and system.get("disk_free", 0) < size * 1.05 + 2 * 2**30:
            return 0
        return usable if usable >= need_mib else 0

    def run_model(self, model: str, node_ids: list[str], ctx: int, use_local: bool, mode: str = "auto",
                  exclude: tuple = (), why: str = "") -> None:
        """Start a model. auto: one machine if it fits (fastest), otherwise split across GPUs.
        share / fastest: always split (the two placement styles)."""
        asked = {"model": model, "nodes": sorted(node_ids), "ctx": ctx, "use_local": use_local, "mode": mode}
        if not exclude and self.running_request() == asked:
            # Same model, same devices, same settings, already up: reloading would only throw away minutes.
            self.event(f"Start pressed again for {model}: it is already running with these settings, nothing reloaded")
            return
        save_config(last_run=asked)  # brought back automatically if the coordinator restarts
        node_ids, left_out = self.stable_ids(node_ids)
        unstable_note = (f"Left out because they dropped in the last {self.UNSTABLE_FOR // 60} min: "
                         + ", ".join(self.nodes[n].status.get("name", n) for n in left_out)) if left_out else ""
        self.event(f"Starting {model} ({mode})" + (f"; {unstable_note.lower()}" if left_out else ""))
        if mode != "auto":
            self.stop_single()
            self.run_info = {"mode": "split", "model": model, "requested": node_ids, "ctx": ctx,
                             "use_local": use_local, "choice": mode, "asked": asked}
            self.start_split(model, node_ids, ctx, use_local, {}, prefer_wired=(mode == "fastest"))
            if unstable_note:
                self.split_info["notice"] = unstable_note
            return
        path = self.model_path(model)
        size = path.stat().st_size
        need = self.need_mib(path, ctx)
        self.run_info = {"mode": "deciding", "model": model, "requested": node_ids, "ctx": ctx,
                         "use_local": use_local, "choice": "auto",
                         "notice": " ".join(x for x in (why, unstable_note) if x), "started": now(), "asked": asked}

        def decide():
            info = self.run_info
            # Free what a running split holds, so every machine reports its real free memory.
            if self.split_info.get("state") != "stopped":
                self.stop_split()
                time.sleep(4)
            with self.lock:
                nodes = [self.nodes[n] for n in node_ids if n in self.nodes and n not in exclude]
            for node in nodes:
                try:
                    self.fetch(node.host, node.api_port, next(iter(node.via), "manual"))
                except Exception:
                    pass
            best = None
            for node in nodes:
                usable = self.fits_alone(node, model, need, size)
                if usable:
                    speed = max(g.get("total_mib", 0) for g in node.status.get("devices", []))
                    if not best or (speed, usable) > best[0]:
                        best = ((speed, usable), node)
            if best:
                node = best[1]
                old = info.get("node")
                if old and old != node.id:
                    self.stop_single()
                serve = node.status.get("serve", {})
                name = node.status.get("name", node.id)
                if serve.get("model") == model and serve.get("state") in ("ready", "loading", "downloading"):
                    reason = f"Already running on {name} by itself: the fastest way."
                else:
                    self.start_route(node.id, model, ctx)
                    reason = (f"Fits on {name} by itself ({need / 1024:.1f} GB needed, {best[0][1] / 1024:.1f} GB "
                              "available), so it runs there alone: the fastest way.")
                self.run_info = {**info, "mode": "single", "node": node.id, "reason": reason}
            else:
                self.stop_single()
                self.run_info = {**info, "mode": "split",
                                 "reason": f"Too big for any single machine ({need / 1024:.1f} GB needed), "
                                           "so it's shared across the GPUs."}
                remaining = [n for n in node_ids if n not in exclude]
                self.start_split(model, remaining, ctx, use_local, {}, prefer_wired=False)
        threading.Thread(target=decide, daemon=True).start()

    def running_request(self) -> dict | None:
        """The Start request behind the model that is up (or loading) right now, else None."""
        info = self.run_info
        if not info.get("asked"):
            return None
        if info.get("mode") == "deciding":
            return info["asked"]
        if info.get("mode") == "split" and self.split_info.get("state") in ("preparing", "loading", "ready"):
            return info["asked"]
        if info.get("mode") == "single" and info.get("node") in self.nodes:
            serve = self.nodes[info["node"]].status.get("serve", {})
            if serve.get("model") == info.get("model") and serve.get("state") in ("ready", "loading", "downloading"):
                return info["asked"]
        return None

    def resume_last_run(self) -> None:
        """After the coordinator restarts (update, crash, reboot), start what was running before, once the
        devices have checked back in. Stop clears this, so a model you stopped stays stopped."""
        last = config().get("last_run")
        if not last or self.run_info.get("mode"):
            return
        try:
            self.model_path(last["model"])
        except Exception:
            return
        known = [n for n in last.get("nodes", []) if n in self.nodes and self.nodes[n].online]
        if not known and last.get("nodes"):
            return
        self.event(f"Bringing back {last['model']} after the coordinator restarted")
        try:
            self.run_model(last["model"], last.get("nodes", []), int(last.get("ctx", 32768)),
                           bool(last.get("use_local", True)), last.get("mode", "auto"),
                           why="Brought back automatically after the coordinator restarted.")
        except Exception as error:
            self.event(f"Could not bring back {last['model']}: {error}")

    def stop_single(self) -> None:
        node_id = self.run_info.get("node")
        if self.run_info.get("mode") == "single" and node_id in self.nodes:
            try:
                self.call(self.nodes[node_id], "/serve/stop")
            except Exception:
                pass
        self.run_info = {**self.run_info, "node": None} if self.run_info.get("mode") else self.run_info

    def stop_run(self) -> None:
        save_config(last_run=None)
        self.stop_single()
        self.stop_split()
        self.run_info = {"mode": None}

    def check_single(self) -> None:
        """Auto put a model on one machine. If that machine goes offline, is paused, or stays short on
        memory, decide again without it."""
        info = self.run_info
        if info.get("mode") != "single" or not info.get("node"):
            return
        node = self.nodes.get(info["node"])
        why = ""
        if node is None or now() - node.last_seen > self.GONE_AFTER:
            why = "went offline"
        elif node.status.get("paused"):
            why = "was paused"
        else:
            system = node.status.get("system", {})
            serve = node.status.get("serve", {})
            low = system.get("ram_total") and system.get("ram_free", 0) / 2**20 < self.reserve_mib(system) * 0.5
            self.pressure[node.id] = self.pressure.get(node.id, 0) + 1 if low and serve.get("state") == "ready" else 0
            if self.pressure[node.id] >= self.PRESSURE_POLLS and now() - self.last_rebalance > self.REBALANCE_COOLDOWN \
                    and not self.inflight.get(node.id):
                why = "needed its memory back"
        if not why:
            return
        self.last_rebalance = now()
        self.pressure[info["node"]] = 0
        name = node.status.get("name", info["node"]) if node else info["node"]
        self.stop_single()
        self.event(f"{name} {why}, so Auto is moving {info['model']}.")
        self.run_model(info["model"], info.get("requested", []), info["ctx"], info.get("use_local", True), "auto",
                       exclude=(info["node"],), why=f"{name} {why}, so Auto moved the model.")

    # ------------------------------------------------------------ route mode

    def start_route(self, node_id: str, model: str, ctx: int) -> None:
        node = self.node(node_id)
        path = self.model_path(model)
        if node.local and path.parent != MODELS and not (MODELS / model).exists():
            try:
                (MODELS / model).symlink_to(path)
            except OSError:
                pass
        me = lan_ip(node.host) if not node.local else "127.0.0.1"
        url = f"http://{me}:{self.port}/files/{quote(model)}"
        self.call(node, "/serve/start", {"model": model, "url": url, "ctx": ctx})

    # ------------------------------------------------------------ OpenAI-compatible proxy

    def backends(self) -> list[dict]:
        out = []
        if self.split_info.get("state") == "ready" and self.split.running:
            out.append({"key": "split", "model": Path(self.split_info["model"]).stem, "kind": "split",
                        "host": "127.0.0.1", "port": SPLIT_PORT, "auth": None, "name": "cluster",
                        "link": "local", "rank": 0,
                        # a split is as fast as its slowest device
                        "tier": max([d.get("tier", 0) for d in self.split_info.get("devices", [])] or [0])})
        with self.lock:
            nodes = list(self.nodes.values())
        for node in nodes:
            serve = node.status.get("serve", {})
            if node.online and serve.get("state") == "ready" and serve.get("model"):
                host = "127.0.0.1" if node.local else node.host
                out.append({"key": node.id, "model": Path(serve["model"]).stem, "kind": "route",
                            "host": host, "port": serve["port"], "auth": self.token,
                            "name": node.status.get("name", node.id), "link": node.link, "rank": node.rank,
                            "tier": 0 if node.status.get("devices") else 2})  # GPU vs CPU-only device
        return out

    def pick(self, model: str | None) -> list[dict]:
        backends = self.backends()
        wanted = (model or "").removesuffix(".gguf").removeprefix("multillm/")
        matching = [b for b in backends if b["model"] == wanted] or backends
        # Least busy first. Among equally busy backends: GPUs before CPUs (a CPU running a big model is
        # many times slower), then wired before Wi-Fi, then round-robin. Slow devices take overflow only.
        ordered = sorted(matching, key=lambda b: (self.inflight.get(b["key"], 0), b.get("tier", 0), b["rank"],
                                                  self.last_used.get(b["key"], 0)))
        if ordered:
            self.last_used[ordered[0]["key"]] = time.monotonic()
        return ordered

    def run_view(self) -> dict:
        info = dict(self.run_info)
        node = self.nodes.get(info.get("node") or "")
        if info.get("mode") == "single" and node:
            serve = node.status.get("serve", {})
            dl = node.status.get("download") or {}
            info.update(node_name=node.status.get("name", node.id), serve_state=serve.get("state"),
                        serve_error=serve.get("error", ""),
                        download_pct=(dl["done"] * 100 // dl["total"]) if dl.get("total") else None)
        return info

    def state(self, reveal: bool) -> dict:
        if self.split_info.get("state") == "ready" and not self.split.running and now() - self.last_recover < 180:
            self.split_info.update(state="error", error="The split model stopped again soon after recovering. "
                                   "Check the devices in it, then Start it again.\n" + self.split.tail(4))
        with self.lock:
            nodes = [n.view() for n in self.nodes.values()]
        addresses = [a for a, _ in interfaces()] or [lan_ip()]
        data = {
            "version": VERSION, "cluster": self.cluster, "llama_version": runtime.version_cached,
            "port": self.port, "addresses": addresses, "tailscale": tailscale_info(), "tailscale_job": self.ts_job,
            "nodes": sorted(nodes, key=lambda n: (not n.get("local"), not n["online"], n["rank"], n.get("name", ""))),
            "manual": self.manual(), "models": self.models(),
            "pulls": {n: p for n, p in list(self.pulls.items()) if not p.get("cancelled")},
            "models_free": shutil.disk_usage(MODELS).free if MODELS.is_dir() else None,
            "split": {**self.split_info, "log": self.split.tail(6) if self.split_info.get("state") in
                      ("loading", "error") else ""},
            "run": self.run_view(),
            "events": self.events[-15:],
            "backends": [{k: v for k, v in b.items() if k != "auth"} | {"inflight": self.inflight.get(b["key"], 0)}
                         for b in self.backends()],
            "requests_served": self.requests_served, "usage": self.usage.view(),
            "searxng": getattr(self, "searxng", None) or ({"url": config().get("searxng_url")} if config().get("searxng_url") else None),
        }
        if reveal:
            data["token"] = self.token
        return data

    def code_zip(self) -> bytes:
        """Multi-Compute LLM's own source as MultiLLM/multillm/... (no state, no token)."""
        import io
        import zipfile
        package = Path(__file__).resolve().parent
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(package.rglob("*")):
                if file.is_file() and "__pycache__" not in file.parts and file.suffix in (".py", ".html", ".sh", ".ps1", ".jinja"):
                    z.write(file, f"MultiLLM/multillm/{file.relative_to(package).as_posix()}")
            readme = package.parent / "README.md"
            if readme.exists():
                z.write(readme, "MultiLLM/README.md")
        return buffer.getvalue()

    # ------------------------------------------------------------ http

    def handler(self):
        coord = self

        class Handler(JSONHandler):
            token = coord.token
            protocol_version = "HTTP/1.0"

            def allowed(self) -> bool:
                return self.from_localhost() or self.authorized()

            def from_localhost(self) -> bool:
                # Tailscale in userspace mode hands tailnet connections to us from 127.0.0.1, so
                # "localhost" can't be trusted there: everyone needs the token.
                ts = tailscale_info()
                return super().from_localhost() and not (ts and not ts["tun"])

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.end_headers()

            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/install.sh", "/install.ps1"):  # one-paste installers (public; token is passed in)
                    host = self.headers.get("Host", "")
                    if not re.fullmatch(r"[A-Za-z0-9.-]+(:\d+)?", host):
                        return self.error("bad Host header", 400)
                    if ":" not in host:
                        host += f":{coord.port}"
                    text = (WEB / path[1:]).read_text().replace("__COORD__", host)
                    if path.endswith(".ps1"):
                        text = text.replace("\r\n", "\n").replace("\n", "\r\n")
                    raw = text.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    return self.wfile.write(raw)
                if path == "/multillm.zip":  # the code itself, so new devices can fetch it in one step
                    raw = coord.code_zip()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    return self.wfile.write(raw)
                if path in ("/", "/index.html"):
                    raw = (WEB / "index.html").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    return self.wfile.write(raw)
                if path.startswith("/files/"):
                    if not self.authorized():
                        return self.error("unauthorized", 401)
                    return self.send_file(unquote(path[len("/files/"):]))
                if not self.allowed():
                    return self.error("unauthorized", 401)
                if path == "/api/state":
                    return self.send_json(coord.state(reveal=True))
                if path == "/v1/models":
                    seen = {}
                    for b in coord.backends():
                        seen.setdefault(b["model"], []).append(b["name"])
                    return self.send_json({"object": "list", "data": [
                        {"id": m, "object": "model", "owned_by": "multillm", "nodes": names}
                        for m, names in seen.items()]})
                if path == "/health":
                    return self.send_json({"status": "ok"})
                self.error("not found", 404)

            def send_file(self, name: str):
                try:
                    file = coord.model_path(name)
                except RuntimeError as error:
                    return self.error(str(error), 404)
                size = file.stat().st_size
                start = 0
                if m := re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range", "")):
                    start = int(m.group(1))
                    if start >= size:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                self.send_response(206 if start else 200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size - start))
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
                self.end_headers()
                with file.open("rb") as f:
                    f.seek(start)
                    while chunk := f.read(1 << 20):
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            return

            def do_POST(self):
                path = urlparse(self.path).path
                if path == "/api/heartbeat":
                    if not self.authorized():
                        return self.error("unauthorized", 401)
                    node = coord.upsert(self.body(), self.client_address[0], "join")
                    return self.send_json({"ok": bool(node)})
                if not self.allowed():
                    return self.error("unauthorized", 401)
                if path.startswith("/v1/"):
                    return self.proxy()
                body = self.body()
                try:
                    if path == "/api/nodes/add":
                        host = str(body.get("host", "")).strip()
                        if not re.fullmatch(r"[A-Za-z0-9_.-]+(:\d+)?", host):
                            raise RuntimeError("enter an address like 192.168.1.21 or laptop.local")
                        if ":" not in host:
                            host += f":{AGENT_PORT}"
                        h, _, p = host.partition(":")
                        node = coord.fetch(h, int(p), "manual")
                        if not node:
                            raise RuntimeError("that agent belongs to a different cluster (token mismatch)")
                        coord.save_manual(coord.manual() + [host])
                    elif path == "/api/nodes/forget":
                        node_id = str(body.get("id"))
                        with coord.lock:
                            node = coord.nodes.pop(node_id, None)
                        if node:
                            coord.save_manual([m for m in coord.manual()
                                               if m != f"{node.host}:{node.api_port}"])
                    elif path == "/api/split/start":
                        coord.start_split(str(body.get("model")), list(body.get("nodes") or []),
                                          int(body.get("ctx") or 32768), bool(body.get("use_local", True)),
                                          dict(body.get("weights") or {}),
                                          bool(body.get("prefer_wired", False)))  # default: share across devices
                    elif path == "/api/split/stop":
                        coord.stop_split()
                    elif path == "/api/run/start":
                        coord.run_model(str(body.get("model")), list(body.get("nodes") or []),
                                        int(body.get("ctx") or 32768), bool(body.get("use_local", True)),
                                        str(body.get("mode") or "auto"))
                    elif path == "/api/run/stop":
                        coord.stop_run()
                    elif path == "/api/route/start":
                        coord.start_route(str(body.get("node")), str(body.get("model")),
                                          int(body.get("ctx") or 4096))
                    elif path == "/api/route/stop":
                        coord.call(coord.node(str(body.get("node"))), "/serve/stop")
                    elif path == "/api/node/update":
                        node = coord.node(str(body.get("node")))
                        me = "127.0.0.1" if node.local else lan_ip(node.host)
                        try:
                            http_json("POST", node.api("/update"), {"url": f"http://{me}:{coord.port}/multillm.zip"},
                                      coord.token, timeout=90)
                        except RuntimeError as error:
                            if str(error).startswith("404"):
                                raise RuntimeError("This device's Multi-Compute LLM is too old to update itself. Run the "
                                                   "join command from 'Add a device' on it once.") from None
                            raise
                    elif path == "/api/tailscale/connect":
                        coord.tailscale_connect()
                    elif path == "/api/tailscale/disconnect":
                        coord.tailscale_disconnect()
                    elif path == "/api/searxng":
                        coord.test_searxng(str(body.get("url") or ""))
                    elif path == "/api/node/rename":
                        coord.rename(str(body.get("node")), str(body.get("name") or ""))
                    elif path in ("/api/node/pause", "/api/node/resume"):
                        coord.call(coord.node(str(body.get("node"))), "/" + path.rsplit("/", 1)[1])
                    elif path == "/api/rpc/stop":
                        coord.call(coord.node(str(body.get("node"))), "/rpc/stop")
                    elif path == "/api/models/pull":
                        coord.pull_any(str(body.get("url", "")), body.get("name"))
                    elif path == "/api/models/delete":
                        coord.delete_model(str(body.get("name") or ""))
                    else:
                        return self.error("not found", 404)
                except Exception as error:
                    return self.error(str(error), 400)
                self.send_json(coord.state(reveal=True))

            def proxy(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    model = json.loads(raw).get("model")
                except (ValueError, AttributeError):
                    model = None
                coord.log_request(self.path, raw, self.headers.get("User-Agent", ""))
                coord.last_request = now()
                candidates = coord.pick(model)
                # A model that's loading or reloading (a rebalance, a recovery): wait for it instead of
                # failing, so a chat app just sees a slower first word.
                def loading() -> bool:
                    if coord.split_info.get("state") in ("preparing", "loading") or coord.run_info.get("mode") == "deciding":
                        return True
                    node = coord.nodes.get(coord.run_info.get("node") or "")  # one machine loading it alone
                    return bool(node and coord.run_info.get("mode") == "single"
                                and node.status.get("serve", {}).get("state") in ("loading", "downloading"))
                deadline = time.time() + 900  # a first-time download to the machine can take minutes
                while not candidates and time.time() < deadline and loading():
                    time.sleep(1)
                    candidates = coord.pick(model)
                if not candidates:
                    return self.error("No model is running. Start one from the Multi-Compute LLM dashboard.", 503)
                last_error = ""
                entry = coord.usage.begin(raw, self.headers.get("User-Agent", ""), candidates[0]["model"])
                for backend in candidates:
                    key = backend["key"]
                    coord.inflight[key] = coord.inflight.get(key, 0) + 1
                    try:
                        conn = http.client.HTTPConnection(backend["host"], backend["port"], timeout=600)
                        headers = {"Content-Type": "application/json"}
                        if backend["auth"]:
                            headers["Authorization"] = f"Bearer {backend['auth']}"
                        body = coord.add_date(coord.route_slot(raw) if backend["kind"] == "split" else raw)
                        conn.request("POST", self.path, body=body, headers=headers)
                        response = conn.getresponse()
                    except OSError as error:
                        last_error = f"{backend['name']}: {error}"
                        coord.inflight[key] -= 1
                        continue
                    tail, ok = b"", False
                    try:
                        self.send_response(response.status)
                        self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
                        self.send_header("X-MultiLLM-Backend", f"{backend['kind']}:{backend['name']}")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        while chunk := response.read1(65536):
                            tail = coord.usage.feed(entry, chunk, tail)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        coord.requests_served += 1
                        ok = True
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        coord.inflight[key] -= 1
                        coord.usage.finish(entry, tail, ok)
                        conn.close()
                    return
                entry["state"] = "failed"
                self.error(f"all backends failed ({last_error})", 502)

        return Handler

    # ------------------------------------------------------------ run

    def start(self) -> None:
        ensure_dirs()
        runtime.version_cached = runtime.version()
        if not self.take_over():
            # A model server left by a coordinator that crashed (no handoff note) would hold the port and
            # block the reload; nobody knows its layout, so end it and let the normal restart bring it back.
            if sys.platform.startswith("linux") and tcp_open("127.0.0.1", SPLIT_PORT, 0.5):
                subprocess.run(["pkill", "-f", r"\.multillm/llama/.*/llama-server"], capture_output=True)
                subprocess.run(["pkill", "-f", r"\.multillm/llama/.*/ggml-rpc-server --host 127\.0\.0\.1"],
                               capture_output=True)
        self.resume_pulls()
        if self.agent:
            self.agent.start()
            try:
                self.fetch("127.0.0.1", self.agent.api_port, "local")
            except Exception as error:
                print(f"[multillm] local agent not reachable: {error}")
        self.httpd = ThreadingHTTPServer((self.bind, self.port), self.handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self.listen, daemon=True).start()
        # Give the devices a minute to check back in, then restart whatever was running before.
        threading.Timer(60, self.resume_last_run).start()
        every(4, self.poll, self.stop_event)

    HANDOFF = HOME / "running.json"

    def shutdown(self) -> None:
        """On a restart (update, crash recovery, `systemctl restart`), leave a ready model server running
        and note what it is, so the next start takes it over instead of reloading for minutes.
        `service stop` stops the model server itself (see service.py)."""
        self.stop_event.set()
        info = self.split_info
        keep = info.get("state") == "ready" and self.split.running
        if keep:
            local_rpc = self.agent.rpc.pid if (self.agent and self.agent.rpc.running) else None
            try:
                self.HANDOFF.write_text(json.dumps({
                    "split_pid": self.split.pid, "local_rpc_pid": local_rpc, "at": now(),
                    "split_info": {k: v for k, v in info.items() if k != "log"}, "run_info": self.run_info}))
            except OSError:
                keep = False
        if not keep:
            self.split.stop()
        if self.agent:
            self.agent.shutdown(keep_rpc=keep)
        self.httpd.shutdown()

    def take_over(self) -> bool:
        """Adopt the model server an earlier coordinator left running, if it's still alive and healthy."""
        from .agent import pid_alive
        try:
            saved = json.loads(self.HANDOFF.read_text())
        except (OSError, ValueError):
            return False
        self.HANDOFF.unlink(missing_ok=True)  # one chance only: never adopt something stale later
        pid = saved.get("split_pid")
        try:
            alive = bool(pid) and pid_alive(pid) and "llama-server" in open(f"/proc/{pid}/cmdline").read()
        except OSError:
            alive = bool(pid) and pid_alive(pid)
        if not alive:
            return False
        try:
            http_json("GET", f"http://127.0.0.1:{SPLIT_PORT}/health", timeout=3)
        except Exception:
            return False
        self.split.adopt(pid)
        if self.agent and saved.get("local_rpc_pid") and pid_alive(saved["local_rpc_pid"]):
            self.agent.rpc.adopt(saved["local_rpc_pid"])
        self.split_info = {**saved.get("split_info", {}), "state": "ready"}
        self.run_info = saved.get("run_info") or {"mode": "split"}
        self.event(f"Took over the running {self.split_info.get('model', 'model')} after the coordinator "
                   "restarted: no reload needed")
        return True
