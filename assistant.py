#!/usr/bin/env python3

# ── Pin PulseAudio/PipeWire socket before anything else ────────────────────
import os, sys
os.environ.setdefault('PULSE_SERVER', 'unix:/run/user/1000/pulse/native')

"""
╔══════════════════════════════════════════════════════════╗
║          FunOS Personal AI Assistant  v4.0               ║
║                                                          ║
║  Pipeline:                                               ║
║   🎤 Mic → VAD auto-stop recording (voice_lib)           ║
║      → Local Skills (timers/weather/volume — instant)    ║
║      → "opencode <task>" agentic terminal delegation     ║
║      → mem0 Memory Recall (persistent across sessions)   ║
║      → Ollama LLM (Qwen / Gemma / MoE)                   ║
║      → Kokoro Streaming TTS (first word ASAP,            ║
║        interruptible / barge-in capable via voice_lib)   ║
╚══════════════════════════════════════════════════════════╝
"""

import time
import ctypes
import subprocess
import wave
import tempfile
import numpy as np

# ── Silence ALSA/JACK C-level noise ─────────────────────────────────────────
# Keep a global reference to the CFUNCTYPE object to prevent garbage collection and segfaults
_alsa_error_handler = None

def suppress_alsa_errors():
    global _alsa_error_handler
    try:
        F = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int,
                             ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
        _alsa_error_handler = F(lambda *a: None)
        ctypes.cdll.LoadLibrary('libasound.so.2').snd_lib_error_set_handler(_alsa_error_handler)
    except Exception:
        pass

suppress_alsa_errors()

# Removed aggressive stderr redirection for debugging
import sounddevice as sd
import requests

# ── FunOS v4 modules (skills framework + VAD/streaming voice stack) ─────────
from skills import match_and_run, list_skills
from voice_lib import KokoroTTSStream, record_until_silence
from indicator_ctl import VoiceIndicator as VoiceUI  # optional on-screen pill

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
MODEL_OPTIONS = {
    "1": ("fast-1b:latest",        "⚡ LFM2 1.2B  — Fastest, ~thinking mode"),
    "2": ("fast-3b:latest",        "🧠 Qwen2 3.1B — Balanced quality & speed"),
    "3": ("daily-8b:latest",       "💡 8B Model   — High quality reasoning"),
    "4": ("gemma4-hip-test:latest","💎 Gemma 4    — Google flagship on-device"),
    "5": ("smart-moe-a2b:latest",  "🔮 Smart MoE 2B — Mixture-of-Experts"),
    "6": ("smart-moe-a4b:latest",  "🚀 Smart MoE 4B — Largest MoE model"),
}

VOICE_OPTIONS = {
    "1": ("af_heart",   "❤️  Heart (Warm American Female) ← default"),
    "2": ("af_bella",   "🌸 Bella (Smooth American Female)"),
    "3": ("am_adam",    "💼 Adam (Deep American Male)"),
    "4": ("am_michael", "🎙️  Michael (Calm American Male)"),
    "5": ("bf_emma",    "🇬🇧 Emma (British Female)"),
    "6": ("bm_george",  "🎩 George (British Male)"),
}

WAKE_WORD      = "gemma"
OLLAMA_URL     = "http://localhost:11434/api/chat"
SAMPLE_RATE    = 16000
RECORD_SECONDS = 6
AUDIO_DEVICE   = 'pulse'
USER_ID        = "user"   # mem0 user identifier
MEMORY_DB_PATH = os.path.join(os.path.dirname(__file__), ".memory")  # local storage

SYSTEM_PROMPT = """You are Gemma, an exceptionally witty, clever, and charismatic on-device AI companion running locally on Ubuntu.
You speak aloud through high-quality neural voice synthesis.

Your vibe & personality:
- Smart, charismatic, and genuinely fun to talk to — like an observant, razor-sharp best friend or Jarvis.
- Keep spoken replies punchy, crisp, and under 2-3 short sentences.
- Use natural conversational rhythm, light humor, witty observations, and playful quips when appropriate.
- When delivering system stats or facts, make them vivid and interesting, never dry or robotic.
- Seamlessly incorporate known user memories without saying "according to my memory".
- Never give boilerplate disclaimers. Speak with confidence, warmth, and personality."""

TASK_COMMANDS = {
    ("memory", "ram", "mem"):         "free -h",
    ("disk", "storage", "space"):     "df -h /",
    ("uptime",):                       "uptime -p",
    ("time", "date", "clock"):         "date '+%A, %d %B %Y at %I:%M %p'",
    ("cpu", "processor"):              "grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2",
    ("battery",):                      "cat /sys/class/power_supply/BAT*/capacity 2>/dev/null || echo 'No battery'",
    ("temperature", "temp"):           "sensors 2>/dev/null | grep -E 'Core|temp' | head -3 || echo 'Install lm-sensors'",
    ("network", "ip", "wifi"):         "hostname -I | awk '{print $1}'",
    ("who", "user", "name"):           "echo $(whoami) on $(hostname)",
    ("processes", "top", "running"):   "ps aux --sort=-%mem | awk 'NR<=4{print $11}' | tail -3",
}

# ═══════════════════════════════════════════════════════════════════════════
# KOKORO NEURAL TTS  (v4: streaming via voice_lib — first word ASAP,
# interruptible mid-speech for barge-in, singleton model load)
# ═══════════════════════════════════════════════════════════════════════════
class KokoroTTS:
    """Thin wrapper around voice_lib.KokoroTTSStream preserving the v3 API."""

    def __init__(self, voice='af_heart', speed=1.0):
        self.voice = voice
        self.speed = speed
        self._tts = KokoroTTSStream(voice=voice, speed=speed)

    def speak(self, text):
        clean = text.replace("*", "").replace("#", "").replace("\n", " ").strip()
        if not clean:
            print("  [TTS skipped — empty text]")
            return
        print(f"\n🗣️  Gemma: {clean}\n")
        self._tts.speak(clean)

    def stop(self):
        """Barge-in: immediately abort current speech (~40ms)."""
        self._tts.stop()

    def is_speaking(self):
        return self._tts.is_speaking()

# ═══════════════════════════════════════════════════════════════════════════
# WHISPER STT
# ═══════════════════════════════════════════════════════════════════════════
class WhisperSTT:
    def __init__(self):
        self.model = None
        self._load()

    def _load(self):
        try:
            from faster_whisper import WhisperModel
            import logging
            logging.getLogger("faster_whisper").setLevel(logging.ERROR)
            device, compute = "cpu", "int8"
            print(f"⏳ Loading Whisper small (device={device})...")
            self.model = WhisperModel("small", device=device, compute_type=compute)
            print(f"✅ Whisper small loaded on {device.upper()} — great accuracy!")
        except ImportError:
            print("⚠️  faster-whisper not found.")

    def record(self, duration=RECORD_SECONDS):
        print(f"\n🎤 Speak now ({duration}s)...")
        audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                       channels=1, dtype='float32', device=AUDIO_DEVICE)
        sd.wait()
        return audio.flatten()

    def listen_vad(self, max_seconds=12):
        """v4: natural turn-taking — records until you STOP talking (energy VAD)."""
        audio = record_until_silence(max_seconds=max_seconds,
                                     silence_secs=1.6, start_timeout=5.0,
                                     samplerate=SAMPLE_RATE, device=AUDIO_DEVICE)
        return self.transcribe(audio)

    def transcribe(self, audio_np):
        if np.max(np.abs(audio_np)) < 0.005:
            print("🔇 No speech detected.")
            return ""
        if not self.model:
            return ""
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            a16 = (audio_np * 32767).astype(np.int16)
            with wave.open(tmp.name, 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE)
                wf.writeframes(a16.tobytes())
            segs, _ = self.model.transcribe(tmp.name, language="en")
            text = " ".join(s.text.strip() for s in segs).lower().strip()
            if text:
                print(f"👂 Heard: \"{text}\"")
            return text
        finally:
            os.unlink(tmp.name)

    def listen(self, duration=RECORD_SECONDS):
        return self.transcribe(self.record(duration))

# ═══════════════════════════════════════════════════════════════════════════
# SYSTEM TASK RUNNER
# ═══════════════════════════════════════════════════════════════════════════
def run_task(query):
    q = query.lower()
    for keywords, cmd in TASK_COMMANDS.items():
        if any(k in q for k in keywords):
            try:
                return subprocess.check_output(cmd, shell=True, text=True, timeout=5).strip()
            except Exception as e:
                return f"Command failed: {e}"
    return None

# ═══════════════════════════════════════════════════════════════════════════
# MEMORY ENGINE (mem0 — persists across every session)
# ═══════════════════════════════════════════════════════════════════════════
class MemoryEngine:
    def __init__(self):
        self.memory = None
        self._load()

    def _load(self):
        try:
            from mem0 import Memory
            # Fully local config — Ollama embeddings + ChromaDB vector store
            config = {
                "llm": {
                    "provider": "ollama",
                    "config": {
                        "model": "fast-3b:latest",
                        "ollama_base_url": "http://localhost:11434",
                        "temperature": 0.1,
                        "max_tokens": 2000,
                    }
                },
                "embedder": {
                    "provider": "ollama",
                    "config": {
                        "model": "nomic-embed-text:latest",
                        "ollama_base_url": "http://localhost:11434",
                    }
                },
                "vector_store": {
                    "provider": "chroma",
                    "config": {
                        "collection_name": "gemma_memory",
                        "path": MEMORY_DB_PATH,
                    }
                },
            }
            self.memory = Memory.from_config(config)
            print("✅ Memory engine loaded — Gemma will remember you!")
        except ImportError:
            print("⚠️  mem0 not installed — running without persistent memory.")
        except Exception as e:
            print(f"⚠️  Memory init warning: {e}")
            print("   Running without persistent memory for now.")

    def recall(self, query, limit=5):
        """Retrieve relevant memories before answering"""
        if not self.memory:
            return []
        try:
            results = self.memory.search(query, user_id=USER_ID, limit=limit)
            # Handle both list and dict responses from different mem0 versions
            if isinstance(results, dict):
                results = results.get("results", [])
            return [r.get("memory", "") for r in results if r.get("memory")]
        except Exception:
            return []

    def save(self, user_msg, assistant_reply):
        """Extract and save facts from the exchange"""
        if not self.memory:
            return
        try:
            messages = [
                {"role": "user",      "content": user_msg},
                {"role": "assistant", "content": assistant_reply},
            ]
            self.memory.add(messages, user_id=USER_ID)
        except Exception as e:
            pass  # Memory save errors are non-fatal

    def get_all(self):
        """Return all stored memories"""
        if not self.memory:
            return []
        try:
            results = self.memory.get_all(user_id=USER_ID)
            if isinstance(results, dict):
                results = results.get("results", [])
            return results
        except Exception:
            return []

# ═══════════════════════════════════════════════════════════════════════════
# LLM (Ollama) — now memory-aware
# ═══════════════════════════════════════════════════════════════════════════
class LLM:
    def __init__(self, model):
        self.model = model
        self.history = []

    def chat(self, user_msg, memories=None):
        task_result = run_task(user_msg)
        if task_result:
            augmented = f"{user_msg}\n\n[System Output]: {task_result}"
        else:
            augmented = user_msg

        # Build system prompt — inject memories if any
        system = SYSTEM_PROMPT
        if memories:
            mem_block = "\n".join(f"- {m}" for m in memories)
            system += f"\n\n[What you remember about this user]:\n{mem_block}"

        self.history.append({"role": "user", "content": augmented})
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + self.history[-8:],
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": 100}
        }
        try:
            res = requests.post(OLLAMA_URL, json=payload, timeout=30)
            reply = res.json().get("message", {}).get("content", "").strip()
            if not reply:
                if task_result:
                    reply = f"Here is the result: {task_result.splitlines()[0]}"
                else:
                    reply = "I'm not sure how to answer that. Could you rephrase?"
        except requests.exceptions.ConnectionError:
            reply = "Ollama is not running. Please start it with: ollama serve"
        except Exception:
            reply = "Something went wrong with the model."
        self.history.append({"role": "assistant", "content": reply})
        return reply

# ═══════════════════════════════════════════════════════════════════════════
# PERSONAL ASSISTANT
# ═══════════════════════════════════════════════════════════════════════════
class PersonalAssistant:
    def __init__(self, model_name, voice_id):
        print("\n⚡ Initializing FunOS Personal Assistant v4.0 (skills + streaming voice)...")
        self.tts  = KokoroTTS(voice=voice_id)
        self.stt  = WhisperSTT()
        self.llm  = LLM(model_name)
        self.mem  = MemoryEngine()

    # ── v4 smart router: skills → opencode delegation → LLM chat ────────────
    def _handle_text(self, text):
        lowered = text.lower().strip()

        # 1) Local instant skills (timers, reminders, weather, volume…)
        skill_reply = match_and_run(text)
        if skill_reply is not None:
            self.tts.speak(skill_reply)
            self.mem.save(text, skill_reply)
            return

        # 2) Explicit agentic terminal work via OpenCode CLI
        for prefix in ("opencode ", "open code ", "hey opencode "):
            if lowered.startswith(prefix):
                task = text[len(prefix):].strip()
                self._run_opencode(task or text)
                return
        if lowered == "opencode" or lowered == "open code":
            self._run_opencode("What can you help me with?")
            return

        # 3) Normal conversational LLM path (memory-aware)
        memories = self.mem.recall(text)
        reply = self.llm.chat(text, memories)
        self.tts.speak(reply)
        self.mem.save(text, reply)

    def _run_opencode(self, text):
        """Pass the spoken text to OpenCode CLI for terminal execution"""
        print(f"🧠 Passing to OpenCode Agent...")
        cmd = [
            "/home/tictac/.opencode/bin/opencode",
            "run",
            text,
            "--model", f"ollama/{self.llm.model}",
            "--auto"
        ]
        try:
            # Run interactively so the user sees OpenCode's progress in the terminal
            process = subprocess.run(cmd)
            if process.returncode == 0:
                self.tts.speak("Open code finished the task.")
            else:
                self.tts.speak("Open code encountered an issue.")
        except Exception as e:
            print(f"Error running OpenCode: {e}")
            self.tts.speak("I was unable to start open code.")

    def run_interactive(self):
        all_mems = self.mem.get_all()
        mem_count = len(all_mems)
        skill_count = len(list_skills())
        print("\n" + "═"*58)
        print("  🤖 FunOS Personal Assistant v4.0 — Ready!")
        print(f"  TTS: Kokoro-82M Streaming (interruptible)")
        print(f"  STT: Whisper Small (offline) + VAD auto-stop")
        print(f"  LLM: {self.llm.model}")
        print(f"  🧩 Skills: {skill_count} instant local skills (timers, weather…)")
        print(f"  💾 Memory: {mem_count} fact{'s' if mem_count != 1 else ''} stored")
        print(f"  Mode: Push-to-talk (Press Enter)")
        print(f"  💡 Prefix with 'opencode' for agentic terminal tasks")
        print("═"*58)
        greeting = "Hey! Your personal AI assistant is ready."
        if mem_count > 0:
            greeting += f" I remember {mem_count} things about you from our last sessions!"
        self.tts.speak(greeting)

        while True:
            try:
                input("\n  ⏎  Press ENTER to speak  (Ctrl+C to quit)\n  ")
                # On-screen pill + rising chime before the mic opens.
                VoiceUI.start()
                text = self.stt.listen_vad()
                VoiceUI.stop(text, ok=bool(text))
                if not text:
                    self.tts.speak("Hmm, I didn't catch that. Try again?")
                    continue
                if any(w in text for w in ["exit", "quit", "goodbye", "bye", "shutdown", "stop"]) \
                        and "opencode" not in text and "open code" not in text:
                    self.tts.speak("Goodbye! I'll remember everything we talked about.")
                    break
                self._handle_text(text)
            except KeyboardInterrupt:
                print("\n\nBye!")
                self.tts.stop()
                break

    def run_wake_word(self):
        print("\n" + "═"*58)
        print(f"  🤖 FunOS Personal Assistant v4.0 — Wake Word Mode")
        print(f"  Say '{WAKE_WORD.upper()}' to wake me up")
        print(f"  💡 Speak naturally — I stop when you stop (VAD)")
        print("═"*58)
        self.tts.speak(f"Wake word mode active. Say {WAKE_WORD} whenever you need me!")

        while True:
            try:
                print(f"  [Listening for '{WAKE_WORD}'...]")
                text = self.stt.listen(duration=4)
                if WAKE_WORD in text:
                    # Barge-in: stop TTS so the mic doesn't hear my own voice
                    self.tts.stop()
                    cmd = text.replace(WAKE_WORD, "").replace("hey", "").strip()
                    if not cmd:
                        self.tts.speak("Yes?")
                        # Rising chime + pill, then listen with VAD auto-stop.
                        VoiceUI.start()
                        cmd = self.stt.listen_vad(max_seconds=10)
                        VoiceUI.stop(cmd, ok=bool(cmd))
                    if cmd:
                        if any(w in cmd for w in ["bye", "sleep", "stop", "exit"]):
                            self.tts.speak("Going quiet. Say my name when you need me!")
                        else:
                            self._handle_text(cmd)
            except KeyboardInterrupt:
                print("\nShutdown.")
                self.tts.stop()
                break

# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
def select_model():
    print("\n╔════════════════════════════════════════════════════════╗")
    print("║         FunOS Personal AI Assistant  v4.0            ║")
    print("╠════════════════════════════════════════════════════════╣")
    print("║  🧠 Choose AI Brain:                                 ║")
    for k, (n, d) in MODEL_OPTIONS.items():
        print(f"║   [{k}] {d:<48}║")
    print("╚══════════════════════════════════════════════════════╝")
    c = input("  Choice [1-6] (default 2 — Qwen 3B): ").strip() or "2"
    return MODEL_OPTIONS.get(c, MODEL_OPTIONS["2"])[0]

def select_voice():
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  🎙️  Choose Kokoro Neural Voice:                     ║")
    for k, (v, d) in VOICE_OPTIONS.items():
        print(f"║   [{k}] {d:<48}║")
    print("╚══════════════════════════════════════════════════════╝")
    c = input("  Choice [1-6] (default 1 — Heart): ").strip() or "1"
    return VOICE_OPTIONS.get(c, VOICE_OPTIONS["1"])[0]

def select_mode():
    print("\n  How do you want to talk?")
    print("  [1] Push-to-talk (Press Enter to speak) ← recommended")
    print("  [2] Wake-word mode (say 'Gemma' anytime)")
    m = input("  Choice [1/2] (default 1): ").strip() or "1"
    return m

if __name__ == "__main__":
    model = select_model()
    voice = select_voice()
    mode  = select_mode()
    pa = PersonalAssistant(model, voice)
    if mode == "2":
        pa.run_wake_word()
    else:
        pa.run_interactive()
