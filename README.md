# Multi-Compute LLM

**Run language models too big for any one of your computers by splitting them across all of them.**

Multi-Compute LLM turns the machines you already own (old laptops, gaming PCs, Macs, Linux boxes, a
NAS, even Android phones) into one local AI server. It splits a model's layers across their GPUs and
memory, and serves it through an **OpenAI-compatible API**, so you can chat with it from
[Open WebUI](https://github.com/open-webui/open-webui) or any app that speaks the OpenAI API.

- **One paste per device.** A single command installs everything, including Python if it's missing,
  the right llama.cpp build (CUDA on NVIDIA, Metal on Apple Silicon), firewall rules, and a background
  service that starts at boot.
- **A dashboard** to see every device, pick a model, choose which machines may use it, and chat.
- **Smart placement.** It runs a model on one machine when it fits (fastest), and splits it across GPUs
  only when it has to. Slow CPU-only machines and machines that would hold a tiny sliver are left out
  when they aren't needed.
- **Self-healing.** If a device drops off, only its share of the model moves. Workers restart
  themselves. The coordinator brings the last model back after a restart.
- **Plain Python, no dependencies**, on top of [llama.cpp](https://github.com/ggml-org/llama.cpp)'s RPC backend.

> Everything runs on your own network. Nothing is sent to the cloud.

### ▶ Watch the walkthrough

[![I Turned My Old Laptops Into One Giant AI Server — watch on YouTube](https://img.youtube.com/vi/hYo-rAxuGM0/maxresdefault.jpg)](https://www.youtube.com/watch?v=hYo-rAxuGM0)

How it works, the install, Open WebUI with free web search, and real benchmarks (an 80B model across
six machines): [watch on YouTube](https://www.youtube.com/watch?v=hYo-rAxuGM0).

---

## Contents

- [How it works](#how-it-works)
- [What you need](#what-you-need)
- [1. Set up the coordinator](#1-set-up-the-coordinator)
- [2. Add your devices](#2-add-your-devices)
- [3. Download a model](#3-download-a-model)
- [4. Run it](#4-run-it)
- [5. Use it from Open WebUI](#5-use-it-from-open-webui)
- [How fast is it?](#how-fast-is-it)
- [Day to day](#day-to-day)
- [Troubleshooting](#troubleshooting)
- [Ports and security](#ports-and-security)
- [Command reference](#command-reference)

---

## How it works

```
                        ┌───────────────────────────────┐
  Open WebUI / apps ──▶ │  Coordinator (always on)       │
  (OpenAI API)          │  dashboard · API · model files │
                        └───────────────┬───────────────┘
                                        │ llama.cpp RPC
          ┌─────────────────┬───────────┼───────────────┬─────────────────┐
          ▼                 ▼           ▼               ▼                 ▼
     Gaming PC         Gaming PC      MacBook        Linux box          NAS
     RTX 3080          RTX 3080       Apple GPU      CPU only           CPU only
     layers 0–12       layers 13–25   layers 26–37   layers 38–43       (sits out
                                                                         unless needed)
```

- **Coordinator:** one always-on machine, such as a mini PC, a Proxmox container or a home server. It
  hosts the dashboard and the API and stores the model files. Workers fetch their share from it once
  and cache it on their own disk.
- **Workers:** every other device. Each runs a small background agent that lends its GPU or CPU and its
  memory, checks in with the coordinator, and restarts itself if anything goes wrong.
- **A model** is split into blocks of layers, one block per device. Each word the model writes passes
  through every device in turn.

---

## What you need

| | |
|---|---|
| **Coordinator** | Any always-on Linux machine with Python 3.10+, about 2 GB of free RAM for itself, and disk space for your models. Give it a fixed IP address (a DHCP reservation in your router). |
| **Workers** | macOS (Intel or Apple Silicon), Windows 10/11, Linux (x86-64 or ARM64), Docker/TrueNAS, Android via Termux. iPhone and iPad aren't supported. |
| **NVIDIA GPUs** | Driver **551.61+ on Windows** or **550.54+ on Linux** (CUDA 12.4+). Check with `nvidia-smi`: "CUDA Version" must say 12.4 or higher. An older driver means only the CPU gets used. The latest driver is best. |
| **Network** | All devices on your local network. Use **Ethernet** for anything that holds model layers: Wi-Fi works, but it's slower and drops more often. Other VLANs and subnets work if your router allows the [ports](#ports-and-security). |

Python is **not** needed on workers. The installer downloads a private copy if the device doesn't
have one.

---

## 1. Set up the coordinator

On your always-on Linux machine:

```bash
sudo git clone https://github.com/ExecutiveKoder/multi-compute-llm.git /opt/MultiLLM
cd /opt/MultiLLM
sudo python3 -m multillm install                     # downloads the matching llama.cpp build
sudo python3 -m multillm service install --coordinator
```

It prints the **dashboard address** (`http://<its-ip>:8700`) and the **cluster token**. Open the
dashboard in a browser.

> **On Proxmox:** run the coordinator in its own LXC container (Debian) with a memory limit, rather than
> on the host. Put the models on fast storage (NVMe).

---

## 2. Add your devices

In the dashboard's sidebar, open **Add a device**, pick the device's system, click **Copy command**, and paste
it on that device. The device appears on the dashboard within a few seconds and starts on its own at
every boot or sign-in from then on.

### Mac / Linux

Open Terminal and paste:

```bash
curl -fsSL http://<coordinator-ip>:8700/install.sh | sh -s -- <TOKEN>
```

- **Mac:** if macOS asks to allow incoming connections, click **Allow**, and enter your password if
  asked (that's for the firewall).
- **Linux:** it may ask for your sudo password to open the firewall ports.

### Windows

Open **PowerShell** or **Command Prompt** as your **normal user**. Don't use "Run as administrator":
the installer asks for admin rights itself when it needs them. Then paste:

```bat
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ([scriptblock]::Create((irm http://<coordinator-ip>:8700/install.ps1))) <TOKEN>"
```

Click **Yes** when Windows asks for permission: once for the firewall, and sometimes once more for
the background task. **NVIDIA GPU?** Update the driver first (see [What you need](#what-you-need)).
The GPU build download is several hundred MB.

### TrueNAS / Docker

**TrueNAS:** Apps → Discover Apps → the **⋮** menu → **Install via YAML**, and name it `multillm`.
Then paste the YAML from the dashboard's **TrueNAS / Docker** tab. Any other Docker host works with
`docker compose up -d`. It runs on the CPU only and is capped at 10 GB RAM and 6 threads, so the
NAS's own apps keep running. Change `memory` / `cpus` in the YAML to adjust.

### Android

Install **Termux** from F-Droid (not the Play Store version), paste the Linux command into it, and
keep Termux open and the phone plugged in.

> **Corporate laptops:** security agents such as SentinelOne, CrowdStrike or Defender for Endpoint
> usually block or delete MultiLLM's programs. The Mac and Linux installer warns you if it finds one. Leave work
> machines out of the cluster.

---

## 3. Download a model

Models are GGUF files from [Hugging Face](https://huggingface.co/models?library=gguf). In the
dashboard's **Models** box, paste any of these and click **Download**:
- a Hugging Face model with a quantization, the way Ollama names them:
  `hf.co/owner/model-GGUF:Q4_K_M` (an `ollama run hf.co/…` command works too; Q4_K_M if none is given);
- a link to a `.gguf` file (`/resolve/` or `/blob/`).

Models split into several files download all their parts.
- Models are stored on the coordinator only. Each worker receives and caches just its own share.
- Interrupted downloads resume where they stopped.
- **Delete** next to a model removes it (and all its parts) from the coordinator; **Cancel** next to a
  download stops it and deletes what arrived so far. A running model has to be stopped first.

**Choosing a model:** a model needs roughly its file size plus 10–20% in total free memory across the
machines you use. Mixture-of-experts models ("A3B", "A22B"…) run much faster than dense models of the
same size.

---

## 4. Run it

In **Run a model**:
1. pick the model;
2. tick the devices it may use;
3. choose how to place it;
4. click **Start**.

| How to place it | What it does |
|---|---|
| **Auto** (default) | If the model fits on one machine, it runs there alone, on the strongest one that fits. That's by far the fastest. If it's too big for any single machine, it's split across the GPUs. CPU-only machines join only when even that isn't enough. |
| **Always share** | Spreads the model across the ticked GPUs, so no single machine carries it all. |
| **Always split, fastest** | Splits it across the fewest, fastest devices: GPUs first, wired before Wi-Fi. |

While it loads, the dashboard shows each device's layers and why any device was left out. When it
says **ready**, chat in the dashboard or connect Open WebUI.

Good to know:
- The first load of a new layout sends each device its layers over the network, which takes a few
  minutes for large models. Later loads read them from each device's own disk.
- Pressing **Start** again with the same settings does nothing. It won't reload a model that's
  already running.
- If the coordinator restarts (an update, a crash, `systemctl restart`), the model keeps running and
  the coordinator takes it over again within about a second: no reload. After a full reboot of the
  coordinator, it reloads the last model by itself. **Stop** clears that, and
  `service stop --coordinator` stops the model too.

---

## 5. Use it from Open WebUI

**Admin Settings → Connections → OpenAI API → +**:

| Field | Value |
|---|---|
| URL | `http://<coordinator-ip>:8700/v1`, or `http://host.docker.internal:8700/v1` if Open WebUI runs in Docker on the coordinator itself |
| API key | your cluster token |

Running models appear in Open WebUI's model list. Any OpenAI-compatible client works the same way:

```bash
curl http://<coordinator-ip>:8700/v1/chat/completions \
  -H "Authorization: Bearer <TOKEN>" -H "Content-Type: application/json" \
  -d '{"model": "<model-name>", "messages": [{"role": "user", "content": "Hello!"}]}'
```

> **Ollama:** Ollama can't run a split model, but you don't need it. Point your app at the URL above
> as an "OpenAI-compatible" connection.

---

### Free web search (SearXNG)

Open WebUI can search the web through [SearXNG](https://github.com/searxng/searxng), a free, private
search engine you run yourself (no API key, no limits). The dashboard's **Use with Open WebUI → Add free
web search** section walks through it and has a **Test** button that checks your SearXNG works and fills
in the exact Query URL. In short:

1. Run SearXNG: on Proxmox, the community-scripts.org SearXNG LXC; or
   `docker run -d --name searxng --restart unless-stopped -p 8080:8080 -v searxng:/etc/searxng searxng/searxng`.
2. Add `- json` under `search:` → `formats:` in its `settings.yml` and restart it.
3. Open WebUI → Admin Panel → Settings → Web Search: engine `searxng`, Query URL
   `http://<searxng-ip>:8080/search?q=<query>`, result count `3`.

---

## How fast is it?

Speed depends on **how many machines are in the chain** and **how slow the slowest one is**. A split
model hands every word from machine to machine over the network, so it is always much slower than the
same model on a single machine. Split a model when it's too big for any one machine, not for speed.

Measured on a home cluster (gigabit Ethernet, one Mac on Wi-Fi):

| Setup | Writing speed |
|---|---|
| Qwen3.6-35B-A3B (MoE, 21 GB) on one M5 Max MacBook | **~84 words/s** |
| Same model split across 3 GPUs (2 Macs + RTX 3080 laptop) | ~9–10 words/s |
| Qwen3-Next-80B-A3B (46 GB) across 6 machines: 2× RTX 3080 laptops, 2 Macs, 2 CPU-only boxes | **~8 words/s** |
| Same 80B with too many layers on a 4-core CPU box | ~3 words/s |

**To make a split model faster:**
1. **Use fewer machines.** Each one adds a network round trip to every word, however few layers it
   holds.
2. **Use GPUs, not CPUs.** A CPU-only machine holding layers sets the pace for the whole model. Keep
   CPU-only machines unticked unless the model doesn't fit without them.
3. **Wire everything.** Wi-Fi adds delay to every word and drops out, especially on laptops that sleep.
4. **Try a smaller quantization** (for example Q3 instead of Q4), so the model fits on fewer, faster
   machines.

---

## Day to day

| To… | Do this |
|---|---|
| Take a device out of the cluster for a while | **Pause** on its card. It frees its memory and takes no work, even after a reboot, until you **Resume** it. |
| Keep a device out of one model | Untick its checkbox before **Start**. |
| See tokens in and out | The **Activity** page: live and recent requests, reading and writing speed, totals. |
| Update a device | **Update** on its card. It downloads the coordinator's version and restarts in a few seconds. |
| Stop or remove a device's service | On the device: `python3 -m multillm service stop` / `start` / `status` / `uninstall`. |
| Rename a device | **✎** next to its name. The name shows everywhere on the dashboard; leave it empty to go back to the device's own name. |
| Remove a device from the list | **✕** on its card. |
| Find the token again | It's in the dashboard's join commands, or `cat ~/.multillm/token` on the coordinator. |
| See what happened | **Recent events** on the dashboard lists every drop, reload and placement decision. |

**When a device drops off a running model:**
- if it was gone for more than ~45 seconds, only its block of layers moves to its neighbours (or to a
  ticked spare device);
- every other device keeps its layers;
- a device that keeps dropping sits out new loads for 10 minutes.

**When you need a device's memory back** (you open a big app or a game on it):
- each machine keeps a cushion when the model loads: 10% of RAM (at least 3 GB) on Macs and
  CPU-only machines, 1.5 GB of video memory on NVIDIA GPUs, and 5 GB on the coordinator. Small swings
  are absorbed without anything happening;
- every agent reports its free memory live, including **video memory** on NVIDIA GPUs. If a device
  stays below its cushion for about 30 seconds, **only the layers it can no longer hold** move to its
  neighbours; every other device keeps its own;
- that move waits for a quiet moment (30 seconds without requests) unless memory is critically low,
  and never interrupts an answer;
- a message sent during any reload **waits and is answered** when the model is back, instead of
  failing. In a chat app it just looks like a slower first word.

> llama.cpp can't move layers inside a running model, so any change of layout means a reload (about
> 2 minutes for a 46 GB model, mostly from each device's own disk cache).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| A device never appears | Check that it can reach `http://<coordinator-ip>:8700` in a browser. If it's on another VLAN, allow the [ports](#ports-and-security) between the networks. |
| Red "can't connect back to it" on a device | Its firewall blocks incoming connections. Rerun the install command on it (Windows: click **Yes** when asked), or use the exact command shown on its card. |
| An NVIDIA PC shows no GPU, or a "GPU not used" warning | Update the NVIDIA driver (551.61+ Windows, 550.54+ Linux), then restart. The agent picks up the GPU within 2 minutes. No reinstall is needed. |
| "Not enough memory on the ticked devices" | Tick more devices, close apps on the Macs (they share RAM with their GPU), or pick a smaller model. |
| A device keeps dropping | Usually Wi-Fi or sleep. Plug it in and use Ethernet. Windows laptops stay awake on AC power automatically. |
| `& was unexpected at this time` on Windows | You pasted an old PowerShell-only command into Command Prompt. Use the command from the dashboard, which works in both. |
| A chat app shows the model's `<think>` reasoning as text, or tool calls don't work | The model file has no proper chat template. Qwen3 files without one get Qwen's official template automatically (restart the model after updating). For other models, use a GGUF from the model's official repo. |
| `CERTIFICATE_VERIFY_FAILED` on Windows | Handled automatically (it falls back to Windows' own `curl.exe`). Update to the latest version if you still see it. |
| macOS: the device disappears minutes after install | A security agent (EDR) is removing it. See the note under [Add your devices](#2-add-your-devices). |

Logs live in `~/.multillm/logs` on every device (`agent.out`, `rpc.log`, and `rpc.prev.log` from the
previous run).

---

## Ports and security

| Port | Direction | Purpose |
|---|---|---|
| TCP 8700 | devices → coordinator | dashboard, API, check-ins, downloads |
| TCP 48601 | coordinator → device | device control (status, pause, update) |
| TCP 50052 | coordinator → device | the device's share of a split model (llama.cpp RPC) |
| TCP 48602 | coordinator → device | a model served by that device alone |
| UDP 48552 | devices → coordinator | automatic discovery on the same network |

**Use Multi-Compute LLM only on a network you trust.**
- The dashboard (from other machines), the API, device control and downloads all require the cluster
  token.
- **llama.cpp's RPC port (50052) has no authentication.** Never expose these ports to the internet.
- If you need remote access, use a VPN such as Tailscale or WireGuard (see below).

### Reach it from anywhere with Tailscale

Open the dashboard's **Tailscale** page and click **Connect to Tailscale**. It installs Tailscale on
the coordinator if needed and shows a **Sign in** button; approve the machine on Tailscale's page and
you're done. (Or do it by hand: `curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up`.)
The **Open WebUI** page then shows a second URL,
`http://<tailscale-ip>:8700/v1` (the coordinator's 100.x address), that works from any device on your tailnet: a laptop
away from home, your phone, a cloud server running Open WebUI. Use the same API key (the cluster token).
Nothing else changes: the coordinator already listens on every address, and the token is still required.

**Coordinator in a Proxmox LXC:** an unprivileged container has no `/dev/net/tun`, so give it one first.
The Connect button tells you when that's the case. On the Proxmox host, add these two lines to
`/etc/pve/lxc/<id>.conf`, restart the container, then click Connect again:

```
lxc.cgroup2.devices.allow: c 10:200 rwm
lxc.mount.entry: /dev/net/tun dev/net/tun none bind,create=file
```

- **Other devices time out** (and `journalctl -u tailscaled` on the coordinator shows `Drop: TCP{...:8700}
  no rules matched`)? Your tailnet's access controls don't allow port 8700 to the coordinator. In the
  admin console (Access controls), add a rule such as
  `{"action": "accept", "src": ["autogroup:member"], "dst": ["<coordinator-100.x-ip>:8700"]}`.
- Don't use Tailscale **Funnel** for this: it puts the API on the public internet.
- Avoid **userspace mode** (`tailscaled --tun=userspace-networking`): tailnet connections then arrive
  from `127.0.0.1` and can reach ports that only listen on localhost. If it's in use anyway, the
  coordinator asks for the token from localhost too, and the dashboard shows a warning.
- Behind a reverse proxy (`tailscale serve`, nginx, Caddy), requests carrying `X-Forwarded-For` or
  `Tailscale-User-Login` always need the token, even though they reach the coordinator from localhost.

---

## Command reference

```bash
python3 -m multillm up        # run the coordinator in the foreground
python3 -m multillm agent --join HOST[:8700] [--token T] [--name N] [--device CPU|CUDA0|Vulkan0] [--threads N] [--link ethernet|wifi] [--paused]
python3 -m multillm service install|start|stop|status|uninstall [--coordinator] [agent options]
python3 -m multillm install  [--backend cpu|cuda|vulkan]   # get the matching prebuilt llama.cpp
python3 -m multillm bench    [--url http://HOST:8700]      # measure the running model's speed
python3 -m multillm doctor    # what this device can contribute
python3 -m multillm build     # compile llama.cpp from source (only if install doesn't work)
```

State, the token and logs live in `~/.multillm`. Every device must run the same llama.cpp build
(pinned in `multillm/runtime.py`); the installer takes care of that.

---

## License

No license has been chosen yet. Until one is added, all rights are reserved by the author.
