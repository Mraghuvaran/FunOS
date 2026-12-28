#!/bin/bash
echo "=== Installing System Dependencies ==="
sudo apt-get update
sudo apt-get install -y python3-pip python3-speechrecognition python3-pyttsx3 portaudio19-dev python3-pyaudio espeak

echo "=== Installing Python Libraries ==="
pip3 install --user SpeechRecognition pyttsx3 pyaudio requests

echo "=== Setting up Systemd Auto-Start Service ==="
mkdir -p ~/.config/systemd/user/
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "$SCRIPT_DIR/funos-agent.service" ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable funos-agent
systemctl --user restart funos-agent

echo "=== Status of Personal Assistant Service ==="
systemctl --user status funos-agent --no-pager
