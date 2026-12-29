#!/usr/bin/env bash
# Only install the local, locked worker. Never change root's permissions or keys.
set -euo pipefail
[[ $EUID == 0 ]] || { echo "Run setup as administrator"; exit 1; }
bin=/opt/openrsi-agent/bin
rg=$(command -v rg)
codex_bin=${CODEX_BIN:-$(dirname "$rg")/../bin/codex}
[[ -x $codex_bin ]] || { echo "Set CODEX_BIN to the native Codex executable"; exit 1; }
if ! id openrsi-agent >/dev/null 2>&1; then
    useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin openrsi-agent
fi
[[ $(id -u openrsi-agent) != 0 && $(id -G openrsi-agent) == "$(id -g openrsi-agent)" ]]
[[ $(getent passwd openrsi-agent | cut -d: -f7) == /usr/sbin/nologin ]]
install -d -m 755 /opt/openrsi-agent "$bin"
install -m 755 "$codex_bin" "$bin/codex"
install -m 755 "$(dirname "$codex_bin")/codex-code-mode-host" "$bin/codex-code-mode-host"
install -m 755 "$rg" "$bin/rg"
ln -sfn /usr/bin/python3 "$bin/python"
id openrsi-agent
"$bin/codex" --version
