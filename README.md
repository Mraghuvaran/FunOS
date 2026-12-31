# FunOS

Fully **local** Python voice assistant for Ubuntu/GNOME. All compute runs on-device:
Whisper STT + VAD, 10+ instant local skills, an Ollama LLM with persistent mem0 memory,
a multi-agent **research swarm**, and Kokoro streaming TTS with barge-in
(interrupt it mid-sentence by talking). Web evidence (Wikipedia) is optional —
every feature degrades gracefully when offline.

- Wake word: say **"gemma"**
- Research anything: say **"research ..."** or **"dig into ..."** — a planner + parallel agents + synthesizer swarm answers with cited sources (~25s)
- Agentic terminal tasks: prefix a request with **"opencode ..."** to delegate to the OpenCode CLI
- Web dashboard: `http://localhost:8081`

## Prerequisites

- Ubuntu 22.04+ (GNOME), working microphone & speakers
- [Ollama](https://ollama.com) installed and running (`ollama serve`) with at least one chat model pulled, e.g.:
  ```bash
  ollama pull fast-1b        # fastest brain (planner)
  ollama pull smart-moe-a2b  # research/knowledge brain
  ```
- AMD GPU with ROCm recommended (research runs ~10x faster than CPU); CPU-only works too

`./funos doctor` checks all of this and tells you what's missing.

## Quick Start

```bash
./install.sh          # creates venv, installs Python deps, registers systemd user unit
./funos doctor        # verify mic, ollama, model files...
./funos chat          # push-to-talk voice assistant (press Enter, speak)
./funos web           # or use the browser dashboard instead
```

> **Voice Shortcuts:** <kbd>Super</kbd>+<kbd>D</kbd> dictation and <kbd>Super</kbd>+<kbd>G</kbd> assistant are
> *not* auto-registered by the installer yet — see `indicator.py` docs to bind them manually
> (GNOME Settings → Keyboard → Custom Shortcuts).

## CLI

| Command | Description |
|---|---|
| `funos chat [model]` | Push-to-talk voice chat (models: `fast-1b`, `fast-3b`, `daily-8b`, `gemma4`, `moe-a2b`, `moe-a4b`) |
| `funos wake [model]` | Wake-word mode — say "gemma" anytime |
| `funos web [port]` | Web dashboard on `:8081` by default |
| `funos research [--deep] "question"` | Multi-agent research swarm (planner → parallel researchers → synthesizer) |
| `funos dictate` | Start dictation client |
| `funos tray` | Start tray icon |
| `funos doctor` | Health-check: venv, ollama, Kokoro files, ydotool, Pulse socket, mic |
| `funos indicator` | Flash the on-screen listening pill (demo) |
| `funos stop` | Kill all FunOS background processes |
| `funos update` | `git pull` + upgrade Python deps (offline-safe) |
| `funos help` | Usage text |

## Research Swarm (v5)

Ask the assistant to **research** anything and a multi-agent swarm takes over:

```
🧭 Planner (fast-1b)      splits the question into 3 research angles
🔍 Agents 1-3 (moe-a2b)   answer angles in parallel on the GPU, gathering
                          Wikipedia/DDG evidence when online
🧠 Synthesizer (moe-a2b)  merges findings into one cited report
🕵️ Critic (--deep)        extra rigor pass for "deeply / in depth" asks
```

- Voice: *"research quantum computing breakthroughs"* or *"deeply investigate black holes"*
- Web dashboard: **🔬 Swarm** tab — live agent pipeline, the report streams in
  as it is written, 🔊 read-aloud, cancel mid-run
- CLI: `./funos research "how do solar panels work" --deep`
- HTTP: `POST /api/research {"question": "...", "deep": false}` → NDJSON progress events
- Every finished report is archived as markdown (with linked sources) in `.research/`
- Follow-ups: after any report say **"tell me more"**, **"go deeper"** or
  **"expand on angle 2"** — the swarm expands its cached findings (~10s)
- Models are env-overridable: `FUNOS_RESEARCH_PLANNER/WORKER/SYNTH/SYNTH_DEEP`

## Architecture

```
 ┌─────┐    ┌──────┐    ┌───────────────────┐    ┌──────────┐    ┌─────────┐
 │ Mic │───▶│ VAD  │───▶│ Skills (instant)  │───▶│  Reply   │───▶│ Speaker │
 └─────┘    │ auto │    ├───────────────────┤    │ router   │    └────▲────┘
            │ stop │    │ Research swarm    │    └────┬─────┘         │
            └──────┘    ├───────────────────┤         ▼               │
                        │ "opencode <task>" │    ┌──────────┐         │
                        ├───────────────────┤    │  Kokoro  │         │
                        │ Ollama LLM + mem0 │    │ streaming│         │
                        └───────────────────┘    │   TTS    │  barge-in:
                                     Whisper STT └──────────┘  talk over it
                                     (faster-whs)                to interrupt
```

Mic → VAD → Skills → Research swarm | opencode | LLM → Kokoro → Speaker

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
| `research.py` | Multi-agent research swarm: planner → parallel researchers → synthesizer → critic |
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

## Support

FunOS is free and open-source. If it helps you, optional donations are welcome via UPI: `raghuvaranchowdary1@ybl`
