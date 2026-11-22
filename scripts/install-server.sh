#!/bin/bash
# install-server.sh: run as the user who will own the server (not root; it asks for sudo for the system parts).
#   - server/venv with the Python packages (aiohttp, jinja2), server/config.json from server/config.template.json
#   - the dsv41-server systemd service (starts at boot after b70-stable-boot, loads the model, restarts on failure)
#   - the `dsv41` command in ~/.local/bin (status | start | stop | restart | logs | test)
# Needs build/own_run_v41 (build-engine.sh) and server/bin/tokhelper (build-tokenizer.sh).
set -eu
. "$(dirname "$0")/common.sh"
[ "$(id -u)" != 0 ] || { echo "run as the server's user, not as root"; exit 2; }
U=${SERVE_USER:-$(id -un)}
G=$(id -gn "$U")
S=$KIT/server
[ -x "$KIT/build/own_run_v41" ] || { echo "no build/own_run_v41: run scripts/build-engine.sh"; exit 2; }
[ -x "$S/bin/tokhelper" ] || { echo "no server/bin/tokhelper: run scripts/build-tokenizer.sh"; exit 2; }
[ -f "$DSPARK" ] || { echo "missing $DSPARK (scripts/download-model.sh)"; exit 2; }
id -nG "$U" | grep -qwE 'render' || echo "warning: $U is not in the render group (needed for the cards): sudo usermod -aG render $U"
id -nG "$U" | grep -qwE 'adm|systemd-journal' || echo "warning: $U cannot read the kernel log (preflight needs it): sudo usermod -aG adm $U"
python3 -m venv "$S/venv"
"$S/venv/bin/pip" install -q -r "$S/requirements.txt"
mkdir -p "$S/logs" "$KIT/state"
if [ -f "$S/config.json" ]; then
  echo "keeping the existing server/config.json (delete it to make a new one from the template)"
else
  sed -e "s|@KIT@|$KIT|g" -e "s|@MODEL_DIR@|$MODEL_DIR|g" -e "s|@MAX_CTX@|$MAX_CTX|g" "$S/config.template.json" > "$S/config.json"
  "$S/venv/bin/python" -I -c "import json,sys; json.load(open(sys.argv[1]))" "$S/config.json"
  echo "wrote server/config.json"
fi
T=$(mktemp)
sed -e "s|@KIT@|$KIT|g" -e "s|@MODEL_DIR@|$MODEL_DIR|g" -e "s|@USER@|$U|g" -e "s|@GROUP@|$G|g" \
  "$S/systemd/dsv41-server.service.in" > "$T"
sudo install -m 0644 "$T" /etc/systemd/system/dsv41-server.service
rm -f "$T"
sudo systemctl daemon-reload
sudo systemctl enable dsv41-server.service
mkdir -p "$HOME/.local/bin"; ln -sfn "$S/dsv41" "$HOME/.local/bin/dsv41"
echo
echo "installed. Start it now with: sudo systemctl start dsv41-server   (or reboot; it starts at boot)"
echo "watch the load (about a minute): dsv41 status ; dsv41 logs"
echo "then test it:                    $S/venv/bin/python -I $S/tests/t_http.py"
