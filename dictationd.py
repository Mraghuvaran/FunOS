#!/usr/bin/env python3
"""
FunOS Dictation Daemon
-----------------------
Background engine for "speech-to-text anywhere".

- Transcribes your voice with the Moonshine streaming model served by Lemonade
  (low-latency, realtime, already running on this machine).
- Falls back to local faster-whisper (CPU) if the Moonshine server is down.
- Waits for a SIGUSR1 signal; on receipt, records your voice, transcribes it,
  and types the result into whatever app is focused (via ydotool).
- On-screen feedback: a small listening pill follows your cursor with a
  rising chime before the mic opens, live captions while you speak, and a
  falling chime + ✓ result card when you stop (indicator.py).

Trigger it from the top-bar icon or the global hotkey (both just send SIGUSR1).
"""

import os
import sys

# ── Pin PulseAudio/PipeWire socket before anything else ────────────────────
os.environ.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")
os.environ.setdefault("YDOTOOL_SOCKET", "/tmp/ydotool.sock")

import time
import signal
import ctypes
import threading
import tempfile
import wave
import subprocess
import numpy as np

RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
PID_FILE = os.path.join(RUNTIME_DIR, "funos-dictate.pid")
SAMPLE_RATE = 16000
AUDIO_DEVICE = "pulse"

# ── Silence ALSA/JACK C-level noise ─────────────────────────────────────────
_alsa_error_handler = None


def suppress_alsa_errors():
    global _alsa_error_handler
    try:
        F = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int,
                             ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
        _alsa_error_handler = F(lambda *a: None)
        ctypes.cdll.LoadLibrary("libasound.so.2").snd_lib_error_set_handler(_alsa_error_handler)
    except Exception:
        pass


suppress_alsa_errors()

import sounddevice as sd

from moonshine_stt import MoonshineStreamingSTT
from indicator_ctl import VoiceIndicator as VoiceUI

# ── Global state ────────────────────────────────────────────────────────────
moonshine = MoonshineStreamingSTT()
whisper_model = None
busy = False
_cancel_requested = threading.Event()


def notify(title, body=""):
    try:
        subprocess.run(["notify-send", "-a", "FunOS Dictation", title, body],
                       check=False, timeout=3)
    except Exception:
        pass


def load_whisper():
    global whisper_model
    if whisper_model is not None:
        return whisper_model
    from faster_whisper import WhisperModel
    import logging
    logging.getLogger("faster_whisper").setLevel(logging.ERROR)
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    return whisper_model


def record_with_vad(max_seconds=None, silence_secs=1.6, start_timeout=5.0,
                    on_level=None):
    """Record from the mic with adaptive energy-based voice activity detection.

    The noise floor is measured during the first ~0.6s, then speech is detected
    relative to that floor. Stops after `silence_secs` of quiet once speech has
    begun, or after `start_timeout` if the user never speaks. `max_seconds`
    defaults to 45s (FUNOS_MAX_RECORD_SECS) so long hands-free dictation works
    on the local path too.
    """
    if max_seconds is None:
        max_seconds = float(os.environ.get("FUNOS_MAX_RECORD_SECS", "45"))
    block_secs = 0.2
    block_len = int(block_secs * SAMPLE_RATE)
    noise_blocks = int(0.6 / block_secs)

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        device=AUDIO_DEVICE, blocksize=block_len) as stream:
        # Phase 1: sample the ambient noise floor.
        samples = []
        for _ in range(noise_blocks):
            b, _ = stream.read(block_len)
            samples.append(b.flatten())
        noise = np.concatenate(samples)
        noise_level = float(np.percentile(np.abs(noise), 95))
        threshold = max(noise_level * 1.5, 0.02)

        blocks = list(samples)
        speech_started = False
        silent_blocks = 0
        no_speech_blocks = 0
        remaining = int((max_seconds - 0.6) / block_secs)
        for _ in range(remaining):
            b, _ = stream.read(block_len)
            b = b.flatten()
            energy = float(np.max(np.abs(b)))
            blocks.append(b)
            if on_level:
                rms = float(np.sqrt(np.mean(b * b)))
                try:
                    on_level(min(1.0, rms * 9.0))
                except Exception:
                    pass
            if not speech_started:
                if energy > threshold:
                    speech_started = True
                else:
                    no_speech_blocks += 1
                    if no_speech_blocks * block_secs >= start_timeout:
                        break
            else:
                if energy < threshold * 0.7:
                    silent_blocks += 1
                    if silent_blocks * block_secs >= silence_secs:
                        break
                else:
                    silent_blocks = 0

    if not blocks:
        return np.zeros(0, dtype="float32")
    return np.concatenate(blocks)


def transcribe(audio):
    if np.max(np.abs(audio)) < 0.005:
        return ""
    m = load_whisper()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        a16 = (audio * 32767).astype(np.int16)
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(a16.tobytes())
        segs, _ = m.transcribe(tmp.name, language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segs).strip()
    finally:
        os.unlink(tmp.name)


def type_text(text):
    env = dict(os.environ)
    env["YDOTOOL_SOCKET"] = os.environ.get("YDOTOOL_SOCKET", "/tmp/ydotool.sock")
    r = subprocess.run(["ydotool", "type", text], env=env, check=False)
    return r.returncode == 0


def _reload_moonshine_model():
    """Ask Lemonade to (re)load the streaming STT model after eviction.

    The daemon sometimes drops its loaded model (e.g. after long uptime),
    which surfaces mid-session as 'No model loaded'. The lemonade CLI can
    restore it without root.
    """
    try:
        print("[dictation] asking Lemonade to reload Moonshine…", flush=True)
        subprocess.run(["lemonade", "run", "Moonshine-Medium-Streaming"],
                       timeout=120, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
        return True
    except Exception:
        return False


def dictate():
    global busy
    if busy:
        return
    busy = True
    _cancel_requested.clear()
    try:
        # On-screen listening pill + rising chime. VoiceUI.start() blocks until
        # the cue has finished playing, so our own chime is never captured by
        # the mic (which opens just after this).
        VoiceUI.start()

        text, audio_buf = "", None
        try:
            text, audio_buf = moonshine.transcribe_mic(
                device=AUDIO_DEVICE, on_state=_on_partial,
                collect_audio=True, on_level=_on_level)
        except Exception as e:
            msg = str(e)
            print(f"[dictation] Moonshine failed ({msg});", flush=True)
            audio_buf = getattr(e, "audio", None)

            if "No model loaded" in msg and _reload_moonshine_model():
                # One clean retry now that the model is back. Keep whichever
                # capture actually contains speech.
                try:
                    t2, a2 = moonshine.transcribe_mic(
                        device=AUDIO_DEVICE, on_state=_on_partial,
                        collect_audio=True, on_level=_on_level)
                    if t2:
                        text = t2
                    if audio_buf is None:
                        audio_buf = a2
                except Exception:
                    pass  # fall through with the first capture

        if not text and audio_buf is not None and \
                float(np.max(np.abs(audio_buf))) >= 0.01:
            # Transcribe captured audio with Whisper if Moonshine didn't produce text
            print("[dictation] transcribing captured audio with Whisper…",
                  flush=True)
            text = transcribe(audio_buf)
        elif not text and not _cancel_requested.is_set():
            # Backend died before capturing anything usable and user didn't cancel —
            # do one fresh VAD recording.
            audio = record_with_vad(on_level=_on_level)
            text = transcribe(audio)

        if text:
            # Check if user is asking a question/command or if no editor is focused
            try:
                from assistant_router import is_explicit_command_or_question, handle_conversational_response
                if is_explicit_command_or_question(text):
                    VoiceUI.stop(text)
                    handle_conversational_response(text)
                    return
            except Exception as e:
                print(f"[dictation] Router check error: {e}", flush=True)

            # Otherwise: Standard Polish & Dictate into focused app
            try:
                from smart_polish import smart_polish
                polished = smart_polish(text)
                if polished:
                    text = polished
            except Exception as e:
                print(f"[dictation] Polish pass skipped: {e}", flush=True)

            if type_text(text):
                # Falling chime + indicator finish
                VoiceUI.stop(text)
            else:
                notify("⚠️ Couldn't type", "ydotool daemon not reachable.")
                VoiceUI.stop("Typing failed — ydotool down", ok=False)
        else:
            # If user stopped without speaking, close cleanly; otherwise warn
            if _cancel_requested.is_set():
                VoiceUI.stop("")
            else:
                VoiceUI.stop("Couldn't hear you, try again", ok=False)
    except Exception as e:
        notify("❌ Dictation error", str(e))
        try:
            VoiceUI.stop("Something went wrong", ok=False)
        except Exception:
            pass
    finally:
        busy = False


# ── Live caption throttle state (see _on_partial) ───────────────────────────
_last_partial = ("", 0.0)
_last_level_t = 0.0


def _on_level(v):
    """Forward live mic level (0..1) to the pill's reactive bars (~12/sec)."""
    global _last_level_t
    now = time.time()
    if now - _last_level_t < 0.08:
        return
    _last_level_t = now
    try:
        VoiceUI.level(v)
    except Exception:
        pass


def _on_partial(text):
    """Forward Moonshine partial transcripts to the on-screen pill.

    Throttled to ~4 updates/sec so the socket chatter stays trivial.
    """
    global _last_partial
    if not text:
        return
    now = time.time()
    text = text.strip()
    if text == _last_partial[0] and now - _last_partial[1] < 0.25:
        _last_partial = (text, now)
        return
    _last_partial = (text, now)
    try:
        VoiceUI.partial(text)
    except Exception:
        pass


def on_signal(signum, frame):
    if busy:
        # Toggle off: cancel the active session.
        _cancel_requested.set()
        moonshine.cancel()
        return
    threading.Thread(target=dictate, daemon=True).start()


def main():
    # Write PID for the trigger / service to find us.
    try:
        with open(PID_FILE, "w") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))

    # Pre-warm the Whisper fallback in the background so the first dictation
    # never waits on a ~15s model load.
    threading.Thread(target=load_whisper, daemon=True).start()

    print("✅ FunOS Dictation ready (Moonshine streaming via Lemonade).", flush=True)
    print("   Waiting for trigger (SIGUSR1)…", flush=True)

    while True:
        signal.pause()


if __name__ == "__main__":
    main()
