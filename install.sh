#!/usr/bin/env bash
# FunOS installer — idempotent. Safe to re-run.
set -e
cd "$(dirname "$0")"

echo "[FunOS] Installing..."

# 1) venv (skip if it already exists)
if [ ! -x venv/bin/python3 ]; then
    echo "[FunOS] Creating virtualenv (python3 -m venv venv)..."
    python3 -m venv venv
else
    echo "[FunOS] venv already exists — skipping creation."
fi

# 2) Python dependencies (each failure tolerated, e.g. offline install)
echo "[FunOS] Installing/upgrading Python deps..."
for pkg in faster-whisper kokoro-onnx numpy sounddevice requests mem0ai websockets uvicorn; do
    ./venv/bin/pip install -q -U "$pkg" || echo "[FunOS]   warn: could not install $pkg (offline?)"
done

# 3) CLI executable bit
chmod +x funos

# 4) systemd user unit
mkdir -p ~/.config/systemd/user
cp funos.service ~/.config/systemd/user/funos.service
systemctl --user daemon-reload || echo "[FunOS]   warn: systemctl daemon-reload failed"

cat <<'EOF'

════════════════════════════════════════════════════════════
  FunOS installed!

  Next steps:
    ./funos doctor          # health-check mic, ollama, models...
    ./funos chat            # push-to-talk voice assistant

  Optional:
    ./funos wake            # wake-word mode ("gemma")
    ./funos web             # dashboard on http://localhost:8081
                            # (8080 is taken by Open WebUI)
    systemctl --user enable --now funos   # start on login as daemon
════════════════════════════════════════════════════════════
EOF
