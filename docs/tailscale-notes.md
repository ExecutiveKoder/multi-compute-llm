# Tailscale support: build notes (for video #2)

Running log of what was built and measured. Video #1 (published 2026-12-01) ended before this.

## 2026-12-01: what was built
- **Goal:** the Open WebUI URL (`http://<lan-ip>:8700/v1`) should also work from anywhere on the tailnet.
- **Detection:** `tailscale status --json` gives the tailnet IP, the MagicDNS name and whether kernel TUN is in
  use (`multillm/common.py`, `tailscale_info()`, cached 30 s). The coordinator already binds 0.0.0.0, so no
  new listener was needed.
- **One-click connect:** dashboard page **Tailscale** → **Connect to Tailscale**. The coordinator installs
  Tailscale if missing (official install script), runs `tailscale up`, grabs the
  `https://login.tailscale.com/a/...` link from its output and shows it as a **Sign in** button. After
  approval the page flips to "On your tailnet as …" with the dashboard and API URLs. **Disconnect** runs
  `tailscale down`. If the machine has no `/dev/net/tun` (Proxmox LXC), it shows the two `lxc.*` lines to add
  instead of falling back to userspace mode.
- **Sidebar:** the dashboard got too long for one page, so it's now a sidebar with one page per panel:
  Devices, Run a model, Models, Chat | Add a device, Open WebUI, Web search, Tailscale. Badges show online
  devices, run state, model count and Tailscale on/off. Pages are URL hashes (`/#tailscale`), so they can
  be bookmarked. Collapses to a scrolling tab row on phones.
- **Dashboard:** the "Use with Open WebUI" panel shows a second **Tailscale** URL with a Copy button. Without
  Tailscale it shows a one-line "Away from home?" hint. `multillm up` prints the URL too.
- **Security fix found along the way:** localhost gets in without a token, and `/api/state` hands localhost the
  token. Tailscale's userspace mode and `tailscale serve` both deliver tailnet traffic from 127.0.0.1, which
  would have let the whole tailnet in and leaked the token. Now:
  - requests with proxy headers (`X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `Tailscale-User-Login`) never
    count as localhost;
  - if tailscaled runs in userspace mode, localhost trust is switched off entirely (the CLI already sends the
    token), and the dashboard warns. Userspace mode is avoided anyway: it can make localhost-only ports
    (llama-server, the coordinator's own RPC server, no password) reachable from the tailnet.
- **Proxmox LXC:** unprivileged containers lack `/dev/net/tun`; two `lxc.*` lines in the container config fix
  it (kernel TUN mode, so tailnet clients show up with their real 100.x address).
- **Not built (yet):** `tailscale serve` HTTPS button, workers joining over the tailnet (RPC 50052 has no auth,
  and every word would cross the WAN; LAN-first ranking would be needed).

## 2026-12-01: deployed to the real coordinator (a Proxmox LXC)
- Added the two `/dev/net/tun` lines to `/etc/pve/lxc/<id>.conf`, restarted the container (model auto-resumed).
- **Connect button, for real:** Tailscale installed and the dashboard showed the sign-in link within about a
  minute. After sign-in: a 100.x tailnet address, kernel TUN mode, plus a MagicDNS name.
- **URL uses the 100.x IP, not the MagicDNS name:** the `.ts.net` name doesn't resolve everywhere (e.g. inside
  Docker containers such as Open WebUI), so the dashboard shows `http://<tailnet-ip>:8700/v1`.
- **Gotcha worth a video beat:** the first test from the Mac timed out even though `tailscale ping` worked
  (direct, 4 ms). tailscaled's log on the coordinator said `Drop: TCP{... > <tailnet-ip>:8700} no rules
  matched`: the tailnet's existing access controls only let one other machine reach port 8700. Fix is in the
  admin console's Access controls, not in Multi-Compute LLM. The dashboard and README now point to it.
- **UI redesign (same session):** full-height left sidebar with a hamburger toggle, icons, Cluster/Connect
  groups, overview tiles on Devices (devices online, free memory, GPUs, serving), device cards in a two-column
  grid with OS icons and memory meters, labelled form fields on Run a model, numbered steps, new colour system
  for light and dark.

## 2026-12-01: side quest, `<think>` showing up in chat apps
- A chat app on the cluster showed the model's reasoning as text (`<think> Okay, the user is frustrated...`).
- Cause: `Josiefied-Qwen3-30B-A3B-abliterated` GGUF has **no chat template** in the file, so llama.cpp fell back
  to bare ChatML (`/props`: 208-char template, `supports_tools: False`). It couldn't split reasoning out or parse
  tool calls.
- Fix: `gguf.chat_template_args()` reads the file's architecture and template; for `qwen3`/`qwen3moe` models
  whose template lacks `<think>` + `tool_call`, the coordinator (split) and agents (single-device serve) start
  llama-server with `--jinja --chat-template-file multillm/templates/qwen3.jinja` (Qwen's official template,
  from llama.cpp's `models/templates`). Only the Josiefied file matched; the other three models kept their own.
- After a 70 s reload: `content` = "Hi, how are you?", reasoning in `reasoning_content`, tool calls arrive as
  real `tool_calls`.

## Measurements (2026-12-01, from the M5 Max MacBook at home)
Access-control fix first: the tailnet policy's rule for port 8700 listed a single machine as its source; adding
`autogroup:member` (every device signed in to the owner's account) to `src` fixed it. The coordinator picked it up within seconds, no restart.

**Security checks over the tailnet (`http://<tailnet-ip>:8700`):**
| Request | Result |
|---|---|
| `/v1/models` without the key | 401 |
| `/api/state` without the key | 401 |
| `/api/state` with a forged `X-Forwarded-For` | 401 |
| wrong key | 401 |
| right key | 200, lists the running model |
| ports 50052 / 48601 / 48602 / 48603 | closed (tailnet rule only opens 8700) |

**Speed:** Josiefied-Qwen3-30B-A3B split over 4 machines, `multillm bench --runs 3 --tokens 200`. A chat app
was using the model at the same time, so per-run numbers are noisy.
| Path | Ping (avg) | First word | Writing speed |
|---|---|---|---|
| LAN `<lan-ip>:8700` | 4.5 ms | 1.9 s | 6.3 tok/s |
| Tailnet `<tailnet-ip>:8700` (same house, direct WireGuard) | 5.7 ms | 0.9 s | 5.3 tok/s |

Takeaway: from inside the house, the tailnet costs about 1 ms per request and no measurable writing speed (the
gap is within run-to-run noise). The split model's speed is set by the machines in the chain, not by how you
reach the coordinator. Still to measure: from outside the house (phone hotspot / DERP relay).
