#!/bin/bash
# Install only the native binary. Never import personal CLI wrappers or accounts.
set -euo pipefail
[[ $EUID == 0 ]] || { echo "Run as administrator"; exit 1; }
src=${CLAUDE_BIN:-$HOME/.local/bin/claude}
[[ -x $src && $(head -c4 "$src") == $'\x7fELF' ]] || { echo "Set CLAUDE_BIN to the native Claude Code executable"; exit 1; }
bin=/opt/openrsi-agent/bin
if ! id openrsi-agent >/dev/null 2>&1; then
    useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin openrsi-agent
fi
install -d -m 755 "$bin"
install -m 755 "$src" "$bin/claude"
"$bin/claude" --version
