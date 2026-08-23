# FunOS

Fully **offline** Python voice assistant for Ubuntu/GNOME. Everything runs on-device:
Whisper STT + VAD, 10+ instant local skills, an Ollama LLM with persistent mem0 memory,
and Kokoro streaming TTS with barge-in (interrupt it mid-sentence by talking).

- Wake word: say **"gemma"**
- Agentic terminal tasks: prefix a request with **"opencode ..."** to delegate to the OpenCode CLI
- Web dashboard: `http://localhost:8081` (`8080` is left free for Open WebUI)

## Quick Start

```bash
./install.sh          # creates venv, installs deps, registers systemd user unit
./funos doctor        # verify mic, ollama, model files, ydotool...
./funos chat          # push-to-talk voice assistant (press Enter, speak)
./funos indicator     # demo the on-screen listening pill + chimes
```

> **Voice Shortcuts:**
> - <kbd>Super</kbd> + <kbd>D</kbd>: **Dictation** — types transcribed speech directly into whatever app is focused.
> - <kbd>Super</kbd> + <kbd>G</kbd>: **Voice Assistant (Gemma)** — one-shot trigger to ask a question, execute skills, or chat aloud.
> 
> Both triggers show a small floating **listening pill** near your cursor with rising/falling chimes and live captions. Position follows the mouse; set `FUNOS_INDICATOR_POS` to `center` or `top` to change it.

> Port note: the web dashboard defaults to **8081** because Open WebUI occupies 8080.
> Override with `./funos web <port>` or the `FUNOS_PORT` env var.

## CLI

| Command | Description |
|---|---|
| `funos chat [model]` | Push-to-talk voice chat (models: `fast-1b`, `fast-3b`, `daily-8b`, `gemma4`, `moe-a2b`, `moe-a4b`) |
| `funos wake [model]` | Wake-word mode — say "gemma" anytime |
| `funos web [port]` | Web dashboard on `:8081` by default |
| `funos dictate` | Start dictation client |
| `funos tray` | Start tray icon |
| `funos doctor` | Health-check: venv, ollama, Kokoro files, ydotool, Pulse socket, mic |
| `funos indicator` | Flash the on-screen listening pill (demo) |
| `funos stop` | Kill all FunOS background processes |
| `funos update` | `git pull` + upgrade Python deps (offline-safe) |
| `funos help` | Usage text |

## Architecture

```
 ┌─────┐    ┌──────┐    ┌───────────────────┐    ┌──────────┐    ┌─────────┐
 │ Mic │───▶│ VAD  │───▶│ Skills (instant)  │───▶│  Reply   │───▶│ Speaker │
 └─────┘    │ auto │    ├───────────────────┤    │ router   │    └────▲────┘
            │ stop │    │ "opencode <task>" │    └────┬─────┘         │
            └──────┘    ├───────────────────┤         ▼               │
                        │ Ollama LLM + mem0 │    ┌──────────┐         │
                        └───────────────────┘    │  Kokoro  │─────────┘
                                                 │ streaming│  barge-in:
                                    Whisper STT  │   TTS    │  talk over it
                                    (faster-whs) └──────────┘  to interrupt
```

Mic → VAD → Skills → opencode | LLM → Kokoro → Speaker

## systemd

Run the web dashboard as a login daemon:

```bash
cp funos.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now funos     # start now + on every login
journalctl --user -u funos -f           # follow logs
```

## File map

| File | Purpose |
|---|---|
| `assistant.py` | Voice assistant core: STT/LLM/TTS pipeline, push-to-talk & wake modes |
| `voice_lib.py` | Kokoro streaming TTS + energy-VAD recording (barge-in capable) |
| `skills.py` | Instant local skills (timers, weather, volume, ...) |
| `server.py` | WebSocket web dashboard server (`FUNOS_PORT`, default 8080 → we use 8081) |
| `index.html` | Dashboard UI |
| `dictationd.py` / `dictate.py` | Dictation daemon + client |
| `tray.py` | GNOME tray icon |
| `indicator.py` / `indicator_ctl.py` | On-screen listening pill + chimes + its client |
| `moonshine_stt.py` | Alternative Moonshine STT backend |
| `kokoro-v1.0.onnx` / `voices-v1.0.bin` | Kokoro TTS model + voice bank |
| `funos` | CLI launcher (chat/wake/web/dictate/tray/doctor/stop/update) |
| `install.sh` | Idempotent installer |
| `funos.service` | systemd user unit for the dashboard daemon |
