# Multi-Compute LLM

Run big language models on the computers you already own. Multi-Compute LLM joins your Macs, PCs, Linux boxes
and Android phones into one cluster, splits a model across them, and serves it through an
OpenAI-compatible API you can use from Open WebUI.

It's plain Python (no dependencies) on top of llama.cpp's RPC backend.

## How it fits together

- **Coordinator**: one always-on machine (for example a Proxmox container). It hosts the dashboard,
  the model files, and the API. Everything else points at it.
- **Workers**: every other device. Each one runs a small background service that lends its GPU or CPU
  and memory to the cluster, and starts automatically at boot.
- **You** open the dashboard, pick a model, tick the devices it may use, and click **Start split**.
  Then chat in the dashboard or in Open WebUI.

## 1. Set up the coordinator (once)

On the always-on machine (Linux, as root or a user with sudo), with Multi-Compute LLM copied to `/opt/MultiLLM`:

```bash
cd /opt/MultiLLM
python3 -m multillm install                    # downloads the matching llama.cpp build
python3 -m multillm service install --coordinator
```

It prints the dashboard address (`http://<its-ip>:8700`) and the **cluster token**. Give the machine a
fixed address (a DHCP reservation in your router) so devices and Open WebUI can always find it.

On a Proxmox host, run it in its own LXC container with a memory limit rather than on the host itself.

## 2. Add devices

Open the dashboard → **Add a device** → pick **Mac / Linux** or **Windows** → **Copy command**, and
paste it into a terminal on the device. That one command:

1. downloads Multi-Compute LLM from the coordinator,
2. installs the right llama.cpp build (CUDA automatically on NVIDIA machines, Metal on Apple Silicon). NVIDIA
   cards need driver 551.61+ on Windows or 550.54+ on Linux (CUDA 12.4+; check with `nvidia-smi`), otherwise
   only the CPU is used,
3. opens the firewall ports (Linux asks for your sudo password),
4. installs a background service that starts at boot and joins the cluster.

The device appears on the dashboard within a few seconds. The terminal can be closed afterwards.

Before pasting, per device type:

| Device | Do this first |
|---|---|
| Mac | Nothing. If macOS asks to allow incoming connections, click **Allow**. |
| Linux (Fedora, Ubuntu, Debian…) | Make sure `python3`, `curl` and `unzip` are installed. |
| Windows | Install Python 3.10+ from python.org (tick **Add to PATH**). Open **PowerShell as Administrator** so it can open the firewall. |
| Android | Install Termux from F-Droid, run `pkg install python curl unzip` and `termux-wake-lock`. Keep the phone plugged in. |
| iPhone / iPad | Not supported (iOS doesn't allow background compute servers). |

Devices on another VLAN or subnet work too. The command's `--join` address lets them check in
directly, as long as your router allows the ports below between the networks.

### If a device shows a firewall warning

The dashboard shows a red **"can't connect back to it"** message on a device whose firewall blocks
Multi-Compute LLM, with the exact command for that device's OS. Run it once on the device. For reference:

```bash
# Fedora / RHEL
sudo firewall-cmd --permanent --add-port=48601-48602/tcp --add-port=50052/tcp --add-port=48552/udp && sudo firewall-cmd --reload
# Ubuntu / Debian
sudo ufw allow 48601:48602/tcp && sudo ufw allow 50052/tcp && sudo ufw allow 48552/udp
```

Windows (PowerShell as Administrator):

```powershell
New-NetFirewallRule -DisplayName MultiLLM -Direction Inbound -Protocol TCP -LocalPort 48601,48602,50052 -Action Allow -Profile Private,Domain
```

## 3. Get a model

In the dashboard's **Models** box, paste a Hugging Face link to a `.gguf` file and click
**Download**. Use the `/resolve/main/` form of the link. Models are stored on the coordinator only,
so workers don't keep copies. Interrupted downloads resume where they stopped.

## 4. Run it

**Run a model**: pick the model, tick the devices it may use, click **Start**. "How to place it":

- **Auto** (default): if the model fits on one GPU machine (with room left for its owner), it runs
  there alone, on the strongest one that fits. That's by far the fastest. If it's too big for any
  single machine, it's shared across the GPUs (CPU-only devices join only when even that isn't
  enough). If the chosen machine goes offline, is paused, or runs short on memory, Auto decides again.
- **Always share**: spread across the ticked GPUs, so no machine carries it all.
- **Always split, fastest**: split on the fewest, fastest devices.

Memory needs are read from each model file (weights + its real per-token context cost), so the
fit decision is accurate for both dense and hybrid/MoE models.

How speed works: a shared model passes every word through each machine in turn, with a network
handoff each time, which caps it at roughly 10 words/s whatever the model. One machine has no
handoffs. Measured on this cluster with Qwen3.6-35B-A3B (MoE, 20.6 GB), 32k context:

| Setup | Writing | Open WebUI-sized prompt (6,300 tokens) |
|---|---|---|
| M5 Max alone (what Auto picks) | **84 words/s** | **3.5 s** total |
| Shared across 3 GPUs (M5 Max, M4 Pro, RTX 3080) | 9-10 words/s | 52 s total |

Sharing is for models too big for one machine, or for spreading load. CPU-only devices (a Proxmox
box, an old desktop) add room, not speed.

For the best results, use Ethernet for anything that holds layers.

**Serve** (button on a device) runs a model on that one device by itself. Requests are spread across
every device serving the same model, wired devices first.

## 5. Use it from Open WebUI

Admin Settings → Connections → OpenAI API → add a connection:

- **URL**: `http://<coordinator-ip>:8700/v1` (or `http://host.docker.internal:8700/v1` if Open
  WebUI runs in Docker on the coordinator itself)
- **Key**: the cluster token

Running models appear in Open WebUI's model list. Any other OpenAI-compatible client works the same way.

## Day to day

| To… | Do this |
|---|---|
| Switch a device off/on | **Pause** / **Resume** on its card. A paused device frees its memory and takes no work, even after a reboot, until you resume it. |
| Keep a device out of one split | Untick its checkbox. |
| Update a device to the coordinator's version | **Update** button on its card (shown when it's behind). |
| Stop or remove a device's service | On the device: `python3 -m multillm service stop` / `start` / `status` / `uninstall` (add `--coordinator` on the coordinator). |
| Remove a device from the list | **✕** on its card. |
| Find the token again | It's in the dashboard's join command, or `cat ~/.multillm/token` on the coordinator. |

If a device in a running split is paused or goes offline, the split reloads on the remaining
devices by itself.

## Ports

| Port | Direction | Purpose |
|---|---|---|
| TCP 8700 | devices → coordinator | dashboard, API, check-ins, downloads |
| TCP 48601 | coordinator → device | device control (status, pause, update) |
| TCP 50052 | coordinator → device | the device's share of a split model |
| TCP 48602 | coordinator → device | the device's own model (Serve) |
| UDP 48552 | devices → coordinator | automatic discovery on the same network |

## Security

Use Multi-Compute LLM on a network you trust. The dashboard (from other machines), the API, device control
and model downloads all require the cluster token. llama.cpp's RPC port (50052) has **no
authentication**, so never expose these ports to the internet.

## Commands

```bash
python3 -m multillm install  [--backend cpu|cuda|vulkan]   # get llama.cpp for this device
python3 -m multillm service  install|start|stop|status|uninstall [--coordinator] [agent options]
python3 -m multillm up       # run the coordinator in the foreground
python3 -m multillm agent    --join HOST[:8700] [--token T] [--name N] [--device CPU] [--threads N] [--link ethernet|wifi]
python3 -m multillm doctor   # what this device can contribute
python3 -m multillm build    # compile llama.cpp from source (only if install doesn't work)
```

State and logs live in `~/.multillm`. Every device must use the same llama.cpp build for split
mode (pinned in `multillm/runtime.py`); `install` handles that.
