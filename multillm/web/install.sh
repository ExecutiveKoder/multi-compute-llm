#!/bin/sh
# Multi-Compute LLM one-paste installer for macOS, Linux and Android (Termux).
#   curl -fsSL http://COORDINATOR:8700/install.sh | sh -s -- TOKEN
# Finds Python 3.10+ (or downloads a private copy, no admin needed), installs Multi-Compute LLM and the
# matching llama.cpp, opens the firewall, and sets it up to start at boot.
set -e

TOKEN="$1"
COORD="__COORD__"
PY_RELEASE="20261110"
PY_VERSION="3.12.16"

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }
fetch() { curl -fsSL "$1" -o "$2" 2>/dev/null || wget -qO "$2" "$1" || die "could not download $1"; }

[ -n "$TOKEN" ] || die "missing cluster token. Copy the full command from the Multi-Compute LLM dashboard."

HOME_DIR="$HOME"
DIR="$HOME_DIR/MultiLLM"
PYDIR="$HOME_DIR/.multillm/python"
TERMUX=""
if [ -n "$TERMUX_VERSION" ] || [ -d /data/data/com.termux/files ]; then TERMUX=1; fi

# ------------------------------------------------------------------ managed computers
# Corporate security agents (EDR) quarantine unsigned downloaded programs that open network ports,
# which is exactly what Multi-Compute LLM's private Python and llama.cpp look like. Say so up front.
EDR=""
for sig in sentineld falcond wdavdaemon SophosScanD cbagentd; do
  if pgrep -qx "$sig" 2>/dev/null; then EDR="$sig"; break; fi
done
if [ -z "$EDR" ]; then
  for app in "/Applications/SentinelOne" "/Library/Sentinel" "/Applications/Falcon.app" "/Library/CS" \
             "/Applications/Microsoft Defender.app" "/Applications/Sophos"; do
    if [ -e "$app" ]; then EDR="$(basename "$app" .app)"; break; fi
  done
fi
case "$EDR" in
  sentineld|Sentinel*) EDR="SentinelOne" ;;
  falcond|Falcon|CS)   EDR="CrowdStrike Falcon" ;;
  wdavdaemon)          EDR="Microsoft Defender" ;;
esac
if [ -n "$EDR" ]; then
  printf '\033[1;33mWarning:\033[0m this computer runs %s, a security agent usually managed by an employer.\n' "$EDR"
  printf '  It is likely to delete or block Multi-Compute LLM (it did on a Mac in testing). If this is a work machine,\n'
  printf '  leave it out of the cluster. If you manage that security tool yourself, add an exclusion for ~/.multillm.\n'
  printf '  Continuing in 10 seconds (Ctrl-C to stop)...\n'
  sleep 10
fi

# ------------------------------------------------------------------ Python
PY=""
if [ -n "$TERMUX" ]; then
  if ! command -v python >/dev/null 2>&1; then
    say "Installing Python (Termux)"
    pkg install -y python >/dev/null 2>&1 || die "pkg install python failed"
  fi
  PY="$(command -v python)"
else
  # Reuse the private copy from an earlier install if it works (never delete files a running copy uses).
  if [ -x "$PYDIR/bin/python3" ] && "$PYDIR/bin/python3" -c 'import sys' >/dev/null 2>&1; then PY="$PYDIR/bin/python3"; fi
  if [ -z "$PY" ]; then
    for c in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
      p="$(command -v "$c" 2>/dev/null)" || continue
      # On a Mac without the Command Line Tools, /usr/bin/python3 only pops up an install dialog.
      if [ "$p" = /usr/bin/python3 ] && [ "$(uname -s)" = Darwin ] && ! xcode-select -p >/dev/null 2>&1; then continue; fi
      if "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then PY="$p"; break; fi
    done
  fi
  if [ -z "$PY" ]; then
    case "$(uname -s)-$(uname -m)" in
      Darwin-arm64)              T=aarch64-apple-darwin ;;
      Darwin-x86_64)             T=x86_64-apple-darwin ;;
      Linux-x86_64)              T=x86_64-unknown-linux-gnu ;;
      Linux-aarch64|Linux-arm64) T=aarch64-unknown-linux-gnu ;;
      *) die "no Python 3.10+ found and no download available for $(uname -sm). Install Python 3.10+ and paste the command again." ;;
    esac
    say "Python 3.10+ not found, downloading a private copy for Multi-Compute LLM (no admin needed)"
    tmp="$(mktemp -d)"
    fetch "https://github.com/astral-sh/python-build-standalone/releases/download/$PY_RELEASE/cpython-$PY_VERSION+$PY_RELEASE-$T-install_only.tar.gz" "$tmp/python.tgz"
    rm -rf "$PYDIR" && mkdir -p "$PYDIR"
    tar -xzf "$tmp/python.tgz" -C "$PYDIR" --strip-components=1
    rm -rf "$tmp"
    PY="$PYDIR/bin/python3"
    if [ "$(uname -s)" = Darwin ]; then
      # Sign it now, before anything runs from it. macOS kills a running program whose file gets
      # re-signed later (that was why Macs without their own Python dropped out minutes after install).
      codesign --force --sign - "$(cd "$PYDIR/bin" && pwd -P)/$(readlink "$PYDIR/bin/python3" || echo python3)" >/dev/null 2>&1 || true
    fi
  fi
fi
say "Using Python: $PY"

# ------------------------------------------------------------------ Multi-Compute LLM
say "Downloading Multi-Compute LLM from $COORD"
tmp="$(mktemp -d)"
fetch "http://$COORD/multillm.zip" "$tmp/multillm.zip"
"$PY" -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$tmp/multillm.zip" "$HOME_DIR"
rm -rf "$tmp"
cd "$DIR"

# An older copy may still be running from an earlier install; stop it so files can be replaced.
pkill -f "multillm agent" >/dev/null 2>&1 || true
pkill -f "\.multillm/llama/" >/dev/null 2>&1 || true
sleep 1

say "Installing llama.cpp"
"$PY" -m multillm install

if [ -n "$TERMUX" ]; then
  command -v termux-wake-lock >/dev/null 2>&1 && termux-wake-lock || true
  say "Joining the cluster. Keep Termux open and the phone plugged in."
  exec "$PY" -m multillm agent --token "$TOKEN" --join "$COORD"
fi

say "Installing the background service (starts at boot)"
# Give sudo a real terminal for the firewall step even though this script arrived through a pipe.
if [ -r /dev/tty ] && (exec </dev/tty) 2>/dev/null; then
  "$PY" -m multillm service install --token "$TOKEN" --join "$COORD" </dev/tty
else
  "$PY" -m multillm service install --token "$TOKEN" --join "$COORD"
fi
say "Done. This device shows up on the dashboard (http://$COORD) within a few seconds."
