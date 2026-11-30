"""Run Multi-Compute LLM in the background at startup, and start/stop/remove it on demand.

macOS   -> a LaunchAgent (starts when you log in, restarts if it crashes)
Linux   -> a systemd service (starts at boot, before anyone logs in; restarts if it crashes)
Windows -> a Task Scheduler task (starts when you log in)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import sys
from pathlib import Path

from .common import AGENT_PORT, COORD_PORT, HOME, IS_ANDROID, IS_WINDOWS, LOGS, config, ensure_dirs, tcp_open

CODE_DIR = Path(__file__).resolve().parent.parent  # the folder that contains the multillm package
ROLES = {"agent": "agent", "coordinator": "up"}


def _sh(command: list[str], check: bool = True) -> subprocess.CompletedProcess:
    try:
        if command[:1] == ["sudo"] and sys.stdin.isatty():  # keep the password prompt visible
            result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
            result.stderr = result.stderr or ""
        else:
            result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:  # tool not installed (e.g. no firewall-cmd): treat as a failed command
        if check:
            raise RuntimeError(f"{command[0]} is not installed") from None
        return subprocess.CompletedProcess(command, 127, "", f"{command[0]} not installed")
    if check and result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed: {(result.stderr or result.stdout).strip()}")
    return result


def _launcher(role: str, args: list[str]) -> Path:
    """A small script the service runs. It pins the code location so the service works from any directory."""
    ensure_dirs()
    path = HOME / f"run-{role}.py"
    log = LOGS / f"{role}.out"
    path.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(CODE_DIR)!r})\n"
        f"os.chdir({str(CODE_DIR)!r})\n"
        "os.environ.setdefault('PYTHONUNBUFFERED', '1')\n"
        + (f"sys.stdout = sys.stderr = open({str(log)!r}, 'a', buffering=1)\n" if IS_WINDOWS else "")
        + "from multillm.cli import main\n"
        f"sys.argv = ['multillm', {ROLES[role]!r}, *{args!r}]\n"
        "raise SystemExit(main())\n")
    return path


def _python() -> str:
    exe = Path(sys.executable)
    if IS_WINDOWS and (exe.parent / "pythonw.exe").exists():
        return str(exe.parent / "pythonw.exe")  # no console window
    return str(exe)


# ---------------------------------------------------------------- macOS (launchd)

def _plist(role: str) -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"com.multillm.{role}.plist"


def _daemon_plist(role: str) -> Path:
    return Path("/Library/LaunchDaemons") / f"com.multillm.{role}.plist"


def _has_gui_session() -> bool:
    """True only if THIS user is the one at the Mac's screen. A per-user service lives inside that
    user's login session and is killed when it ends, so for an extra session (Screen Sharing, SSH,
    fast user switching on someone else's Mac) it would vanish minutes later: use a system service."""
    import getpass
    console = _sh(["stat", "-f", "%Su", "/dev/console"], check=False).stdout.strip()
    return (console == getpass.getuser()
            and _sh(["launchctl", "print", f"gui/{os.getuid()}"], check=False).returncode == 0)


def _mac_daemon(action: str, role: str, launcher: Path | None) -> str:
    """System service: starts at boot and runs as this user, whether or not anyone is logged in at the
    screen. Used when this user has no desktop session on the Mac (e.g. installed over SSH, or another
    person uses the Mac day to day). Needs the admin password once."""
    import getpass
    plist, label = _daemon_plist(role), f"com.multillm.{role}"
    sudo = ["sudo"] if sys.stdin.isatty() else ["sudo", "-n"]
    if action == "install":
        content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>{label}</string>
  <key>UserName</key><string>{getpass.getuser()}</string>
  <key>ProgramArguments</key><array><string>{_python()}</string><string>{launcher}</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>WorkingDirectory</key><string>{CODE_DIR}</string>
  <key>EnvironmentVariables</key><dict><key>HOME</key><string>{Path.home()}</string></dict>
  <key>StandardOutPath</key><string>{LOGS / f'{role}.out'}</string>
  <key>StandardErrorPath</key><string>{LOGS / f'{role}.out'}</string>
</dict></plist>
"""
        print("Installing Multi-Compute LLM as a system service (enter this Mac's admin password if asked)…", flush=True)
        tmp = HOME / f"{label}.plist"
        tmp.write_text(content)
        _sh(sudo + ["launchctl", "bootout", "system", str(plist)], check=False)
        _sh(sudo + ["cp", str(tmp), str(plist)])
        _sh(sudo + ["chown", "root:wheel", str(plist)])
        _sh(sudo + ["chmod", "644", str(plist)])
        _sh(sudo + ["launchctl", "bootstrap", "system", str(plist)])
        tmp.unlink(missing_ok=True)
        return "Installed as a system service: starts at boot, even when nobody is logged in."
    if action == "start":
        _sh(sudo + ["launchctl", "bootstrap", "system", str(plist)], check=False)
        _sh(sudo + ["launchctl", "kickstart", f"system/{label}"], check=False)
    elif action == "stop":
        _sh(sudo + ["launchctl", "bootout", "system", str(plist)], check=False)
        return "Stopped. It starts again at next boot (use `service uninstall` to stop that)."
    elif action == "uninstall":
        _sh(sudo + ["launchctl", "bootout", "system", str(plist)], check=False)
        _sh(sudo + ["rm", "-f", str(plist)], check=False)
    elif action == "status":
        out = _sh(["launchctl", "print", f"system/{label}"], check=False)
        return ("running" if "state = running" in out.stdout else "not running") + " (system service)"
    return ""


def _mac(action: str, role: str, launcher: Path | None) -> str:
    if _daemon_plist(role).exists() or (action == "install" and not _has_gui_session()):
        return _mac_daemon(action, role, launcher)
    plist, domain = _plist(role), f"gui/{os.getuid()}"
    label = f"com.multillm.{role}"
    if action == "install":
        plist.parent.mkdir(parents=True, exist_ok=True)
        plist.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key><array><string>{_python()}</string><string>{launcher}</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>WorkingDirectory</key><string>{CODE_DIR}</string>
  <key>StandardOutPath</key><string>{LOGS / f'{role}.out'}</string>
  <key>StandardErrorPath</key><string>{LOGS / f'{role}.out'}</string>
</dict></plist>
""")
        _sh(["launchctl", "bootout", domain, str(plist)], check=False)
        result = _sh(["launchctl", "bootstrap", domain, str(plist)], check=False)
        _sh(["launchctl", "enable", f"{domain}/{label}"], check=False)
        import time
        time.sleep(2)
        state = _sh(["launchctl", "print", f"{domain}/{label}"], check=False).stdout
        if not plist.exists() or "state = running" not in state:
            raise RuntimeError(
                "macOS did not start Multi-Compute LLM as a background service "
                f"({(result.stderr or result.stdout or 'no details').strip()[:200]}). Usually this means: "
                "(1) this Terminal isn't in the logged-in desktop session (e.g. an SSH login): run the "
                "command in Terminal on the Mac's own screen; or (2) System Settings → General → Login Items "
                "→ \"Allow in the Background\" has python3 or Multi-Compute LLM switched off: switch it on and run the "
                "command again.")
        return "Starts automatically when you log in to this Mac (verified: macOS reports it running)."
    if action == "start":
        _sh(["launchctl", "bootstrap", domain, str(plist)], check=False)
        _sh(["launchctl", "kickstart", f"{domain}/{label}"], check=False)
    elif action == "stop":
        _sh(["launchctl", "bootout", domain, str(plist)], check=False)
        return "Stopped. It starts again next time you log in (use `service uninstall` to stop that)."
    elif action == "uninstall":
        _sh(["launchctl", "bootout", domain, str(plist)], check=False)
        plist.unlink(missing_ok=True)
    elif action == "status":
        out = _sh(["launchctl", "print", f"{domain}/{label}"], check=False)
        state = "running" if "state = running" in out.stdout else "not running"
        return f"{state} (installed: {plist.exists()})"
    return ""


# ---------------------------------------------------------------- Linux (systemd)

def _linux(action: str, role: str, launcher: Path | None) -> str:
    system = os.geteuid() == 0  # root (e.g. a Proxmox LXC): system service; otherwise a user service
    unit = f"multillm-{role}.service"
    ctl = ["systemctl"] if system else ["systemctl", "--user"]
    folder = Path("/etc/systemd/system") if system else Path.home() / ".config/systemd/user"
    if action == "install":
        folder.mkdir(parents=True, exist_ok=True)
        (folder / unit).write_text(f"""[Unit]
Description=Multi-Compute LLM {role}
After=network-online.target
Wants=network-online.target

[Service]
ExecStart={_python()} {launcher}
WorkingDirectory={CODE_DIR}
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=5
{'KillMode=process' if role == 'coordinator' else 'KillMode=control-group'}

[Install]
WantedBy={'multi-user.target' if system else 'default.target'}
""")
        _sh(ctl + ["daemon-reload"])
        _sh(ctl + ["enable", "--now", unit])
        if not system:
            # Without "linger", user services only run while you're logged in.
            user = os.environ.get("USER") or os.getlogin()
            if _sh(["loginctl", "enable-linger", user], check=False).returncode != 0:
                return (f"Running now. To start at boot without logging in, run once: "
                        f"sudo loginctl enable-linger {user}")
        return "Starts automatically at boot."
    if action == "start":
        _sh(ctl + ["start", unit])
    elif action == "stop":
        _sh(ctl + ["stop", unit])
        if role == "coordinator":
            _stop_left_running()
        return "Stopped. It starts again at next boot (use `service uninstall` to stop that)."
    elif action == "uninstall":
        _sh(ctl + ["disable", "--now", unit], check=False)
        if role == "coordinator":
            _stop_left_running()
        (folder / unit).unlink(missing_ok=True)
        _sh(ctl + ["daemon-reload"], check=False)
    elif action == "status":
        active = _sh(ctl + ["is-active", unit], check=False).stdout.strip()
        enabled = _sh(ctl + ["is-enabled", unit], check=False).stdout.strip()
        return f"{active} (start at boot: {enabled}). Logs: journalctl {'--user ' if not system else ''}-u {unit} -f"
    return ""


def _stop_left_running() -> None:
    """The coordinator's model server outlives a restart on purpose (KillMode=process), so a deliberate
    stop has to end it, and the coordinator's own CPU worker, explicitly."""
    (HOME / "running.json").unlink(missing_ok=True)
    _sh(["pkill", "-f", r"\.multillm/llama/.*/llama-server"], check=False)
    _sh(["pkill", "-f", r"\.multillm/llama/.*/ggml-rpc-server --host 127\.0\.0\.1"], check=False)


# ---------------------------------------------------------------- Windows (Task Scheduler)

def _windows_task_xml(launcher: Path) -> str:
    """Task Scheduler's defaults suit short jobs, not a service: they stop the task when a laptop goes
    on battery, kill it after 72 hours, never restart it, and run it at below-normal priority. This task
    has none of that, and a 5-minute repeat trigger relaunches the agent if it ever dies (a second copy
    is never started while one is running)."""
    from xml.sax.saxutils import escape
    user = escape(f"{os.environ.get('USERDOMAIN', '')}\\{os.environ.get('USERNAME', '')}".lstrip("\\"))
    start = time.strftime("%Y-%m-%dT%H:%M:%S")
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>Multi-Compute LLM: shares this computer with the Multi-Compute LLM cluster.</Description></RegistrationInfo>
  <Triggers>
    <LogonTrigger><Enabled>true</Enabled><UserId>{user}</UserId></LogonTrigger>
    <TimeTrigger><StartBoundary>{start}</StartBoundary><Enabled>true</Enabled>
      <Repetition><Interval>PT5M</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition>
    </TimeTrigger>
  </Triggers>
  <Principals><Principal id="Author"><UserId>{user}</UserId><LogonType>InteractiveToken</LogonType>
    <RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings><StopOnIdleEnd>false</StopOnIdleEnd><RestartOnIdle>false</RestartOnIdle></IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>4</Priority>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
  </Settings>
  <Actions Context="Author"><Exec><Command>{escape(_python())}</Command>
    <Arguments>{escape(f'"{launcher}"')}</Arguments></Exec></Actions>
</Task>
"""


def _windows(action: str, role: str, launcher: Path | None) -> str:
    task = f"MultiLLM {role}"
    if action == "install":
        xml = HOME / f"task-{role}.xml"
        xml.write_text(_windows_task_xml(launcher), encoding="utf-16")
        _sh(["schtasks", "/End", "/TN", task], check=False)
        create = ["schtasks", "/Create", "/F", "/TN", task, "/XML", str(xml)]
        if _sh(create, check=False).returncode != 0:
            # "Access is denied": usually an older Multi-Compute LLM task that an administrator created, which a
            # normal account may not replace. Do it once with admin rights (Windows asks: click Yes).
            print("Windows needs permission to set up the Multi-Compute LLM task. Click Yes.", flush=True)
            # Start-Process joins its arguments with spaces, so the quotes around the task name and
            # path must be inside the one argument string ('' is a literal ' in PowerShell).
            line = f'/Create /F /TN "{task}" /XML "{xml}"'.replace("'", "''")
            _sh(["powershell", "-NoProfile", "-Command",
                 f"Start-Process schtasks -ArgumentList '{line}' -Verb RunAs -Wait -WindowStyle Hidden"], check=False)
            if _sh(["schtasks", "/Query", "/TN", task], check=False).returncode != 0:
                raise RuntimeError("Could not create the Multi-Compute LLM task in Task Scheduler (permission was refused).")
        _sh(["schtasks", "/Run", "/TN", task])
        return ("Starts automatically when you sign in to Windows, keeps running on battery, and is "
                "restarted within 5 minutes if it ever stops.")
    if action == "start":
        _sh(["schtasks", "/Change", "/TN", task, "/ENABLE"], check=False)
        _sh(["schtasks", "/Run", "/TN", task])
    elif action == "stop":
        # Disable first, or the 5-minute restart trigger would bring it straight back.
        _sh(["schtasks", "/Change", "/TN", task, "/DISABLE"], check=False)
        _sh(["schtasks", "/End", "/TN", task], check=False)
        # pythonw children (rpc-server, llama-server) are killed with the agent's process tree
        _sh(["taskkill", "/F", "/IM", "ggml-rpc-server.exe"], check=False)
        _sh(["taskkill", "/F", "/IM", "llama-server.exe"], check=False)
        return "Stopped, and it stays stopped (also after a restart) until `service start`."
    elif action == "uninstall":
        _windows("stop", role, None)
        _sh(["schtasks", "/Delete", "/F", "/TN", task], check=False)
    elif action == "status":
        out = _sh(["schtasks", "/Query", "/TN", task, "/FO", "LIST"], check=False).stdout
        status = next((l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Status")), "not installed")
        return status
    return ""


# ---------------------------------------------------------------- entry

def run(action: str, role: str, args: list[str]) -> None:
    if IS_ANDROID:
        raise RuntimeError("On Android, install the Termux:Boot app and put the agent command in "
                           "~/.termux/boot/multillm.sh instead.")
    launcher = None
    if action == "install":
        if role == "agent" and not args:
            args = config().get("agent_args") or []
        if role == "agent" and not (HOME / "token").exists():
            raise RuntimeError("No cluster token saved yet. Run once with "
                               "`python3 -m multillm service install --token <TOKEN> --join <COORDINATOR-IP>`.")
        port = COORD_PORT if role == "coordinator" else AGENT_PORT
        if tcp_open("127.0.0.1", port, 0.5) and _status_text(role).startswith(("not", "inactive", "Ready")):
            raise RuntimeError("Multi-Compute LLM is already running in a terminal on this device. "
                               "Stop that one first (Ctrl-C), then run this again.")
        launcher = _launcher(role, args)
    handler = _mac if sys.platform == "darwin" else _windows if IS_WINDOWS else _linux
    if action == "install":
        _stop_existing(handler, role)
    # Firewall first: on macOS it may sign programs, and signing a program that's already running
    # makes macOS kill it. So nothing Multi-Compute LLM runs may be started before this.
    firewall_note = open_firewall() if action == "install" else ""
    message = handler(action, role, launcher)
    if action == "install":
        message = " ".join(x for x in (message, firewall_note) if x)
    done = {"install": "Installed and running", "start": "Started", "stop": "", "uninstall":
            "Removed. It won't start at boot any more.", "status": ""}[action]
    print(f"Multi-Compute LLM {role}: " + " ".join(x for x in (done, message) if x))
    if action == "install":
        print(f"Logs: {LOGS / (role + '.out') if sys.platform != 'linux' else 'journalctl'}"
              f"   Stop any time: python3 -m multillm service stop{' --coordinator' if role == 'coordinator' else ''}")


def _stop_existing(handler, role):
    try:
        handler("stop", role, None)
    except RuntimeError:
        pass


def _status_text(role: str) -> str:
    handler = _mac if sys.platform == "darwin" else _windows if IS_WINDOWS else _linux
    try:
        return handler("status", role, None) or "not installed"
    except Exception:
        return "not installed"


TCP_PORTS = ("48601-48602", "50052", "8700")


def open_firewall() -> str:
    """Let the coordinator connect in. Opens the ports when we can, otherwise says exactly how."""
    if os.environ.get("MULTILLM_FIREWALL_DONE"):  # the one-paste installer already did it
        return ""
    if IS_WINDOWS:
        from . import runtime
        exe = Path(sys.executable)
        programs = [str(exe), str(exe.parent / "pythonw.exe")] + [p for p in (runtime.find("rpc"), runtime.find("server")) if p]
        plist = ",".join(f"'{p}'" for p in programs if Path(p).exists())
        rule = ["powershell", "-NoProfile", "-Command",
                # A dismissed "allow this app?" pop-up leaves a Block rule (often for pythonw.exe, which
                # the background service runs) that beats any Allow rule: remove those, then allow each
                # Multi-Compute LLM program and its ports on every network profile.
                "Get-NetFirewallApplicationFilter | Where-Object { $_.Program -match 'python|ggml-rpc-server|llama-server' } | "
                "Get-NetFirewallRule | Where-Object { $_.Action -eq 'Block' -and $_.Direction -eq 'Inbound' } | Remove-NetFirewallRule; "
                "Get-NetFirewallRule -Direction Inbound -Action Block | Where-Object DisplayName -match "
                "'python|ggml|llama' | Remove-NetFirewallRule; "
                "Get-NetFirewallRule -DisplayName 'MultiLLM*' -ErrorAction SilentlyContinue | Remove-NetFirewallRule; "
                "New-NetFirewallRule -DisplayName MultiLLM -Direction Inbound -Protocol TCP "
                "-LocalPort 48601,48602,48611,48612,50052,50062,8700 -Action Allow -Profile Any | Out-Null; "
                "New-NetFirewallRule -DisplayName 'MultiLLM discovery' -Direction Inbound -Protocol UDP "
                "-LocalPort 48552 -Action Allow -Profile Any | Out-Null; "
                f"foreach ($p in @({plist})) {{ New-NetFirewallRule -DisplayName ('MultiLLM ' + (Split-Path $p -Leaf)) "
                "-Direction Inbound -Program $p -Action Allow -Profile Any | Out-Null }"]
        if _sh(rule, check=False).returncode == 0:
            return "Opened the Multi-Compute LLM ports in Windows Firewall."
        return ("Windows Firewall: run PowerShell as Administrator once and paste:\n  " + rule[-1])
    if sys.platform == "darwin":
        return _mac_firewall()
    # Interactive terminal: let sudo ask for the password. Otherwise never block on a prompt.
    sudo = [] if os.geteuid() == 0 else (["sudo"] if sys.stdin.isatty() else ["sudo", "-n"])
    if sudo == ["sudo"] and (shutil.which("firewall-cmd") or shutil.which("ufw")):
        print("Opening Multi-Compute LLM's ports in the firewall (sudo may ask for your password)…", flush=True)
    if _sh(["firewall-cmd", "--state"], check=False).stdout.strip() == "running":
        args = [f"--add-port={p}/tcp" for p in TCP_PORTS] + ["--add-port=48552/udp"]
        ok = _sh(sudo + ["firewall-cmd", "--permanent", *args], check=False).returncode == 0 and \
            _sh(sudo + ["firewall-cmd", "--reload"], check=False).returncode == 0
        if ok:
            return "Opened the Multi-Compute LLM ports in firewalld."
        return ("Your firewall (firewalld) blocks Multi-Compute LLM. Run once:\n  sudo firewall-cmd --permanent "
                + " ".join(args) + " && sudo firewall-cmd --reload")
    if "Status: active" in _sh(sudo + ["ufw", "status"], check=False).stdout:
        cmds = [["ufw", "allow", p.replace("-", ":") + "/tcp"] for p in TCP_PORTS] + [["ufw", "allow", "48552/udp"]]
        if all(_sh(sudo + c, check=False).returncode == 0 for c in cmds):
            return "Opened the Multi-Compute LLM ports in ufw."
        return "Your firewall (ufw) blocks Multi-Compute LLM. Run once:\n  " + " && ".join("sudo " + " ".join(c) for c in cmds)
    return ""


def _mac_firewall() -> str:
    """macOS's application firewall refuses connections to apps it hasn't been told to allow, which
    looks exactly like a device "dropping out". Allow-list Multi-Compute LLM's programs (asks for the Mac's
    password once). Unsigned programs get an ad-hoc signature so the decision sticks."""
    fw = "/usr/libexec/ApplicationFirewall/socketfilterfw"
    if "enabled" not in _sh([fw, "--getglobalstate"], check=False).stdout.lower():
        return ""  # firewall off: nothing to do
    from . import runtime
    programs = [os.path.realpath(sys.executable)]
    programs += [p for p in (runtime.find("rpc"), runtime.find("server")) if p]
    for program in programs:
        in_use = _sh(["pgrep", "-f", program], check=False).returncode == 0
        if not in_use and _sh(["codesign", "-v", program], check=False).returncode != 0:
            _sh(["codesign", "--force", "--sign", "-", program], check=False)
    sudo = ["sudo"] if sys.stdin.isatty() else ["sudo", "-n"]
    if sudo == ["sudo"]:
        print("Allowing Multi-Compute LLM through the macOS firewall (enter this Mac's password if asked)…", flush=True)
    ok = all(_sh(sudo + [fw, flag, program], check=False).returncode == 0
             for program in programs for flag in ("--add", "--unblockapp"))
    if ok:
        return "Allowed Multi-Compute LLM through the macOS firewall."
    lines = " && ".join(f"sudo {fw} --add '{p}' && sudo {fw} --unblockapp '{p}'" for p in programs)
    return "The macOS firewall may block Multi-Compute LLM. Run once:\n  " + lines
