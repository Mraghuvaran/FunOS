# AGENT.md — FunOS Personal AI Assistant

> **For AI Agents:** This document is the canonical reference for understanding, running, modifying, and extending the FunOS Personal AI Assistant project. Read this fully before making any changes.

---

## 🧠 Project Overview

**FunOS Personal AI Assistant** is a fully offline, on-device voice assistant for Ubuntu Linux, architecturally inspired by [google-gemma/gemma-translator](https://github.com/google-gemma/gemma-translator).

It implements the same 3-stage pipeline:
```
User Voice → STT → LLM → TTS → Spoken Response
```

But adapted for a general-purpose personal assistant (not just translation) running on Ubuntu with an AMD GPU (ROCm).

---

## 📁 Project Structure

```
$HOME/FunOS/
├── assistant.py          ← MAIN ENTRYPOINT — full voice assistant (v4.0 smart router)
├── assistant_oneshot.py  ← Super+G global one-shot voice assistant trigger (chime + VAD + TTS)
├── voice_lib.py          ← VAD recording, streaming Kokoro TTS w/ barge-in, wake listener
├── skills.py             ← 31 local instant skills (@skill registry; `python3 skills.py selftest`)
├── server.py             ← Web backend: chat proxy w/ skill routing, stats, TTS, allowlist exec
├── index.html            ← Web dashboard UI (streaming chat, skills panel, tasks, TTS playback)
├── dictationd.py         ← Super+D / SIGUSR1-triggered dictation daemon (Moonshine/Whisper STT + ydotool)
├── dictate.py            ← Starts dictation daemon / triggers it
├── tray.py               ← GNOME AppIndicator tray icon
├── indicator.py          ← On-screen listening pill + start/end chimes (GTK3/X11 overlay)
├── indicator_ctl.py      ← Tiny client that drives indicator.py from the venv daemons
├── moonshine_stt.py      ← Lemonade-served Moonshine STT wrapper (dictation fallback: whisper)
├── funos                 ← CLI launcher (chat/wake/web/dictate/tray/doctor/stop/update/help)
├── funos.service         ← systemd USER unit (web dashboard daemon) — see header comments
├── install.sh            ← Idempotent installer (venv, deps, systemd unit copy)
├── README.md             ← User-facing quick start
├── gemma_agent.py        ← Earlier prototype (wake-word mode, simpler)
├── agent.py              ← Older Alexa-style prototype (deprecated)
├── clean_agent.py        ← Minimal test script (push-to-talk)
├── interactive_test.py   ← Simple interactive mic test
├── setup.sh              ← One-shot system setup script
├── kokoro-v1.0.onnx      ← Kokoro TTS model weights (310MB)
├── voices-v1.0.bin       ← Kokoro voice embeddings (27MB)
├── venv/                 ← Python virtualenv with all dependencies
├── funos-agent.service   ← Legacy systemd user service (superseded by funos.service)
└── AGENT.md              ← This file
```

---

## ⌨️ Global Shortcuts

| Keybinding | Mode | Description |
|---|---|---|
| <kbd>Super</kbd> + <kbd>D</kbd> | **Voice Dictation** | Types 1:1 transcribed text directly into whichever app/textbox is focused. |
| <kbd>Super</kbd> + <kbd>G</kbd> | **Voice Assistant (Gemma)** | One-shot voice query: listens, executes skills or queries Ollama, and speaks response aloud via Kokoro TTS. |

---

## 🆕 v5.0 — Research Swarm

`research.py` is a multi-agent research engine on the local GPU. The voice
assistant (`assistant.py`) routes "research … / dig into … / study …"
utterances (slot 2 in `_handle_text`, after skills) into it; the web dashboard
exposes `POST /api/research` (NDJSON progress events); the CLI has
`funos research [--deep] "question"`.

Pipeline: **Planner** (`fast-1b`, JSON angles) → N parallel **Researchers**
(`smart-moe-a2b` + Wikipedia/DDG-Lite evidence when online) → **Synthesizer**
(`smart-moe-a2b`) → optional **Critic** (deep mode). All Ollama calls use
`keep_alive:"60m"` so weights stay hot in VRAM. Model roles are env-overridable
(`FUNOS_RESEARCH_PLANNER/WORKER/SYNTH/SYNTH_DEEP`).

Benchmarks that drove the roster (warm, STRIX gfx1150):
| Model | tok/s | Verdict |
|---|---|---|
| `fast-1b` | ~42 | planner — fast, precise, zero `<think>` |
| `smart-moe-a2b` | ~27 | workers + synth — rich accurate long-form |
| `fast-3b` | ~29 | ❌ template-baked thinking burns budget |
| `daily-8b`/`gemma4`/`moe-a4b` | 7–13 | ❌ empty content non-stream |

Typical run: ~24 s fast / ~33 s deep, cited Wikipedia sources included.

v5 streaming & persistence additions:
- **Live report tokens**: `_synthesize` streams via `stream_llm` (think-safe
  delta diffing) and emits `{"stage":"report","status":"token","text":…}`
  events — the dashboard's Swarm tab renders the report as it is written
  (blinking cursor), then swaps in the final sanitized text. Consumer errors
  (client disconnect → `BrokenPipeError`) propagate and abort generation
  immediately; transport errors fall back to one blocking `llm_call`.
- **Report archive**: `research.save_report()` writes markdown to
  `.research/<timestamp>-<slug>.md` (git-ignored, `FUNOS_RESEARCH_DIR`
  overridable) with inline `[n]` citations expanded into a linked Sources
  section. Wired into voice path ("I've saved the full report" is literally
  true now), CLI (`💾 Saved:` line) and `POST /api/research`
  (`saved_to` field in the final event).
- Single-flight guard: concurrent `/api/research` requests get `409`.
- **Multi-turn follow-ups**: "tell me more / go deeper / expand on angle N"
  re-synthesizes from the cached last findings (`_LAST`, `run_followup`) — no
  planner/worker cost, ~10–13 s, streamed like a normal run. Wired into the
  voice router (slot 2b), `POST /api/research` and the Swarm input; friendly
  error when nothing has been researched yet. Chained follow-ups allowed.
- **Concurrency proof**: every run emits per-agent `elapsed_s` plus a
  `gather` event with wall-vs-serial timing (`gather_s` vs `sum_agent_s`,
  e.g. 7.5 s vs 12.1 s → workers genuinely run in parallel on Ollama).
- `funos doctor` verifies the research role models (`fast-1b`, `smart-moe-a2b`).

---

## v4.0 — Smart Router Pipeline

`assistant.py` routes every utterance through `_handle_text()` in priority order:

| # | Layer | Latency | Notes |
|---|-------|---------|-------|
| 1 | **Local skills** (`skills.match_and_run`) | ~ms | 31 offline skills: timers/reminders, weather, math (AST-safe), unit conversion, volume/media/brightness/DND/night-light, clipboard, wifi/IP, processes, kill app, dice/jokes/quotes, surprise_me (trivia/shower thoughts), notes, battery, system status… |
| 2 | **Research swarm** (`research.parse_intent`) | ~24–33 s | "research / investigate / dig into / look into / study" → multi-agent swarm (see v5 section) |
| 3 | **opencode delegation** | seconds–min | Say `opencode <task>` / `open code <task>` for agentic terminal work via OpenCode CLI (see below) |
| 4 | **Ollama LLM + memory** | ~seconds | mem0 recall → LLM.chat (natural-assistant prompt, `<think>`-stripped) → Kokoro neural TTS → mem.save |

OpenCode agentic delegation setup (verified working v1.18.21):
- Binary at `~/.opencode/bin/opencode`; `_run_opencode` runs `opencode run "<task>" -m ollama/<model>` with cwd = project dir.
- Project-root **`opencode.json`** defines a local `ollama` provider (`@ai-sdk/openai-compatible` → `http://localhost:11434/v1`) — without it opencode resolves "ollama" to the CLOUD provider and fails with ProviderModelNotFoundError.
- opencode's built-in agent prompt needs ~11k tokens; Ollama serves models at 8k by default. Two derived models fix this:
  `printf 'FROM smart-moe-a2b:latest\nPARAMETER num_ctx 32768\n' > /tmp/mf && ollama create funos-agent-moe -f /tmp/mf`
  `printf 'FROM fast-1b:latest\nPARAMETER num_ctx 32768\n' > /tmp/mf && ollama create funos-agent-1b -f /tmp/mf`
- `_run_opencode` auto-maps the selected brain to its 32k variant; `funos doctor` checks binary + both agent models.

Voice I/O (v4.0):
- **Mic**: `voice_lib.record_until_silence()` — adaptive energy VAD auto-stop (no more fixed 6s windows); used by push-to-talk AND wake-word command capture.
- **TTS**: `voice_lib.KokoroTTSStream` — sentence-streaming (first word ASAP), class-level singleton, **interruptible** (~40 ms barge-in via `.stop()`). Wake-word detection stops TTS first so the mic never hears its own voice.
- **Web**: `/api/chat` tries skills first — matched replies stream in ~15 ms without touching Ollama. See also `GET /api/skills`, `POST /api/skill`.

---

## ⚙️ Architecture & Model Stack

### Exact Pipeline (same as gemma-translator):

| Stage | Component | Model | Notes |
|-------|-----------|-------|-------|
| **STT** | faster-whisper | `Whisper small` | Offline, auto-uses AMD GPU if ROCm available |
| **LLM** | Ollama (local) | `smart-moe-a2b` (MoE 2B, default) | Runs on AMD GPU via ROCm, 48GB VRAM |
| **TTS** | kokoro-onnx | `Kokoro-82M` | Neural voice, ONNX runtime, CPU/GPU |
| **Audio** | sounddevice | PulseAudio/PipeWire | Device: `'pulse'`, env: `PULSE_SERVER` |

### Available Ollama Models (already downloaded):
| Model Tag | Type | Size | Best For |
|-----------|------|------|---------|
| `smart-moe-a2b:latest` | MoE 2B | 14GB | **Default brain** — best quality, ~27 tok/s, no think-blocks |
| `fast-1b:latest` | LFM2 1.2B | 1.2GB | Fastest replies (~42 tok/s), research planner |
| `fast-3b:latest` | Qwen2 3.1B | 1.8GB | ⚠ template-baked thinking — avoid for chat |
| `daily-8b:latest` | 8B | 5.0GB | Experimental |
| `gemma4-hip-test:latest` | Gemma 4 | 6.1GB | Google architecture parity |
| `smart-moe-a4b:latest` | MoE 4B | 16GB | Largest, highest quality |

### Kokoro Voice Options:
| Voice ID | Description |
|----------|-------------|
| `af_heart` | ❤️ Warm American Female (**default**) |
| `af_bella` | 🌸 Smooth American Female |
| `am_adam` | 💼 Deep American Male |
| `am_michael` | 🎙️ Calm American Male |
| `bf_emma` | 🇬🇧 British Female |
| `bm_george` | 🎩 British Male |

---

## 🖥️ Hardware

| Component | Details |
|-----------|---------|
| **GPU** | AMD STRIX (gfx1150) — 48GB VRAM |
| **GPU Stack** | ROCm 7.2.4, rocm-smi available |
| **Audio** | ALC257 Analog — `alsa_input.pci-0000_c4_00.6.HiFi__Mic1__source` |
| **Audio Server** | PipeWire 1.6.2 (PulseAudio compatible) |
| **OS** | Ubuntu (resolute) |
| **Python** | 3.14 (venv at `./venv/`) |

---

## 🚀 How to Run

### Option 0 — `funos` CLI (easiest):
```bash
cd $HOME/FunOS
./funos doctor        # health check: venv, ollama, kokoro, ydotool, pulse, mic
./funos chat          # push-to-talk assistant (feeds model/voice/mode prompts automatically)
./funos wake [model]  # wake-word mode ("gemma")
./funos web [port]    # dashboard, default port 8081 (see below)
./funos stop          # kill running FunOS processes
./funos help
```
> `funos chat|wake` pipe `2\n1\n<mode>\n` into assistant.py's interactive prompts (model→voice→mode order).

### Option 1 — Interactive (recommended):
```bash
cd $HOME/FunOS
PULSE_SERVER=unix:/run/user/1000/pulse/native \
  ./venv/bin/python3 assistant.py
```
You will be prompted to:
1. Select an AI model (1-6)
2. Select a voice (1-6)
3. Select mode: push-to-talk or wake-word

### Option 2 — Background service (web dashboard daemon):
```bash
cp funos.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now funos
journalctl --user -u funos -f
```

### Option 3 — Web dashboard:
```bash
FUNOS_PORT=8081 ./venv/bin/python3 server.py
# Open http://localhost:8081
```
> ⚠️ Port **8080 is occupied by a root-owned Open WebUI service** on this machine — use 8081 (`FUNOS_PORT` env) or `./funos web`.

### Option 4 — Dictation / tray:
```bash
./funos dictate   # system-wide dictation daemon (SIGUSR1-triggered)
./funos tray      # GNOME AppIndicator
```

---

## 📦 Dependencies

### System packages (installed via apt):
```
portaudio19-dev  python3-pyaudio  espeak  espeak-ng  python3-venv  python3-pip
```

### Python packages (in `./venv/`):
```
faster-whisper    # Whisper STT engine
kokoro-onnx       # Kokoro-82M neural TTS
sounddevice       # PulseAudio mic/speaker
numpy             # Audio array processing
requests          # Ollama REST API
ollama            # Ollama Python SDK
pyttsx3           # TTS fallback
SpeechRecognition # STT fallback
pyaudio           # Audio fallback
soundfile         # Audio file I/O
```

### PyTorch ROCm (installing / may need to re-run):
```bash
./venv/bin/pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm6.3
```
> **Note:** Once installed, Whisper will auto-detect the AMD GPU and run ~10x faster.

---

## 🔧 Key Configuration (in `assistant.py`)

```python
WAKE_WORD      = "gemma"          # Wake word for continuous mode
OLLAMA_URL     = "http://localhost:11434/api/chat"
SAMPLE_RATE    = 16000            # Hz for mic recording
AUDIO_DEVICE   = 'pulse'          # PulseAudio device name
```
> `RECORD_SECONDS` is only used for passive wake-word scanning. Interactive capture uses VAD auto-stop (`WhisperSTT.listen_vad()` → `voice_lib.record_until_silence(silence_secs=1.6)`).

### Environment Variables:
| Var | Value | Purpose |
|-----|-------|---------|
| `PULSE_SERVER` | `unix:/run/user/1000/pulse/native` | Audio routing (auto-set by assistant.py & voice_lib.py) |
| `FUNOS_PORT` | default 8081 in practice | Web dashboard port (8080 taken by Open WebUI) |
| `FUNOS_WEATHER_LOCATION` | e.g. `Berlin` | Default city for weather skill (else wttr auto-detect) |

---

## 🐛 Known Issues & Fixes

| Issue | Cause | Status / Fix |
|-------|-------|-------------|
| ALSA/JACK spam in console | pyaudio scanning all audio drivers | ✅ ALSA C-level suppression (voice_lib.py + assistant.py) |
| `kokoro` pip install fails | Python 3.14 incompatible with `blis` Cython | ✅ Use `kokoro-onnx` instead |
| Mic not heard in background service | systemd session has no PulseAudio socket | ✅ `PULSE_SERVER` set in unit files; run assistant interactively for mic |
| Empty LLM reply crashes Kokoro | Model returns `""` sometimes | ✅ Guarded in speak() paths |
| Whisper garbles speech | `tiny` model too small | ✅ Upgraded to `small` model |
| Fixed 6s recording windows felt robotic | No VAD in v3 | ✅ v4: energy VAD auto-stop (`voice_lib.record_until_silence`) |
| TTS blocked whole reply before speaking | Blocking full-audio synthesis | ✅ v4: sentence-streaming Kokoro + barge-in `.stop()` (~40 ms) |
| Web `/api/execute` allowed arbitrary shell | Old keyword matcher had RCE hole | ✅ Allowlist-only argv, `shell=False`, 400 on anything else |
| Port 8080 busy | Root-owned Open WebUI service | ⚠️ Use port 8081 via `FUNOS_PORT` / `./funos web` |
| Wake word misses commands spanning windows | Fixed 3 s passive scan windows | Known limitation of `WakeWordListener`; VAD capture after wake is fine |

---

## 🔮 Extending This Project

### Adding new skills (PREFERRED way to add commands):
Append a decorated function in `skills.py`:
```python
@skill(
    name="my_skill",
    patterns=[r"\bmy trigger phrase\b", ("keyword1", "keyword2")],  # regex or all-keywords
    description="What it does",
    examples=["my trigger phrase"],
)
def _my_skill(m):
    return "Spoken reply."   # None = fall through to the LLM
```
Then verify with `./venv/bin/python3 skills.py selftest`. Skills work instantly in voice mode AND web mode (auto-exposed via `/api/skills`).

### Adding quick system tasks (web dashboard buttons):
Edit `TASK_COMMANDS` dict in `assistant.py`.

### Switching to a bigger/better LLM:
1. Pull model: `ollama pull llama3.2:3b`
2. Select it at startup or hardcode in `assistant.py`:
   ```python
   "7": ("llama3.2:3b", "🦙 Llama 3.2 3B")
   ```

### Improving TTS quality:
- Switch voice: change `voice='af_heart'` to any voice in VOICE_OPTIONS
- Adjust speed: change `speed=1.0` (0.5=slow, 1.5=fast)

### Making it wake-word activated system-wide:
- Switch to Mode 2 (wake-word) at startup prompt
- Or edit `assistant.py` to default to `run_wake_word()`
- Re-enable the systemd service:
  ```bash
  systemctl --user enable --now funos-agent
  ```

---

## 🤖 For AI Agents Picking This Up

1. **Always use the venv:** `./venv/bin/python3` — system Python 3.14 doesn't have the packages
2. **Always set PULSE_SERVER:** `export PULSE_SERVER=unix:/run/user/1000/pulse/native`
3. **The main file is `assistant.py`** — don't touch the older prototype files
4. **Module boundaries:** `voice_lib.py` = audio I/O only (no LLM/skills imports); `skills.py` = instant local commands (no assistant.py import); `server.py` = web layer; `assistant.py` orchestrates all of them. Keep it that way — each file is independently testable.
5. **Run `./venv/bin/python3 skills.py selftest`** after touching skills.py, and `py_compile` after touching anything.
6. **Kokoro model files must be present** in the project root: `kokoro-v1.0.onnx` + `voices-v1.0.bin`
7. **Ollama must be running:** check with `curl http://localhost:11434/api/tags`
8. **Sudo password is `qwqw`** for any apt/system commands needed
7. **Test mic first** before debugging voice issues:
   ```bash
   PULSE_SERVER=unix:/run/user/1000/pulse/native \
   ./venv/bin/python3 -c "
   import os; os.environ['PULSE_SERVER']='unix:/run/user/1000/pulse/native'
   import sounddevice as sd, numpy as np
   audio = sd.rec(int(3*16000), samplerate=16000, channels=1, dtype='float32', device='pulse')
   sd.wait()
   print('Max amplitude:', np.max(np.abs(audio)))
   "
   ```
   Expected max amplitude: `> 0.005` = mic working

---

## 📜 Architecture Reference

This project replicates the [google-gemma/gemma-translator](https://github.com/google-gemma/gemma-translator) architecture:

| gemma-translator | FunOS Assistant |
|-----------------|-----------------|
| Moonshine STT | Whisper small (faster-whisper) |
| Gemma 2B via LiteRT | Qwen2 3B / Gemma4 via Ollama |
| Moonshine TTS | Kokoro-82M ONNX |
| Raspberry Pi 5 (8GB) | Ubuntu Desktop AMD GPU (48GB) |
| Push-to-talk button | Terminal Enter key / Wake word |
| React/Vite frontend | HTML/JS web dashboard (index.html) |
