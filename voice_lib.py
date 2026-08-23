#!/usr/bin/env python3
"""
FunOS Voice Library — reusable low-latency voice I/O building blocks.
=====================================================================

Provides the audio plumbing for the FunOS assistant so that assistant.py,
server.py or any future front-end can share one implementation:

  - record_until_silence()   adaptive energy-VAD mic capture (from dictationd.py)
  - InterruptiblePlayer      non-blocking playback with instant barge-in stop()
  - KokoroTTSStream          sentence-streaming neural TTS (kokoro-onnx, lazy
                             shared singleton) with pyttsx3 fallback and a
                             cancel-able synthesis queue
  - WakeWordListener         simple always-on poll loop; inject your own STT
                             transcriber (Whisper / Moonshine) at construction

Integration into assistant.py (drop-in replacement for KokoroTTS + mic loop):

    from voice_lib import record_until_silence, KokoroTTSStream

    tts = KokoroTTSStream(voice=voice_id)
    audio = record_until_silence(on_speech_start=lambda: ui("listening..."))
    text = stt.transcribe(audio)
    tts.speak(reply)          # blocks until spoken; call tts.stop() from any
                              # other thread to barge in mid-sentence

All audio goes through PulseAudio/PipeWire via the 'pulse' device. The
PULSE_SERVER socket is pinned before sounddevice/PortAudio loads, and ALSA's
C-level error spam is silenced with a no-op snd_lib_error_set_handler.

Run `python3 voice_lib.py` for an interactive hardware self-test menu.
"""

from __future__ import annotations

import os

os.environ.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")

import ctypes

_alsa_error_handler = None


def suppress_alsa_errors() -> None:
    """Silence ALSA C-library error spam (copied pattern from dictationd.py)."""
    global _alsa_error_handler
    try:
        F = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int,
                             ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
        _alsa_error_handler = F(lambda *a: None)
        ctypes.cdll.LoadLibrary("libasound.so.2").snd_lib_error_set_handler(
            _alsa_error_handler)
    except Exception:
        pass


suppress_alsa_errors()

import queue
import re
import threading
import time
from typing import Any, Callable, Optional

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
AUDIO_DEVICE = "pulse"

_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
KOKORO_MODEL_PATH = os.path.join(_MODEL_DIR, "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join(_MODEL_DIR, "voices-v1.0.bin")

__all__ = [
    "record_until_silence",
    "InterruptiblePlayer",
    "KokoroTTSStream",
    "WakeWordListener",
    "split_sentences",
    "clean_markdown",
]


# ═══════════════════════════════════════════════════════════════════════════
# TEXT HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def clean_markdown(text: str) -> str:
    """Strip markdown noise (*, #, backticks) and flatten newlines to spaces."""
    t = text.replace("*", "").replace("#", "").replace("`", "")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\s*\n+\s*", " ", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


_ABBREVIATIONS = (
    "Ph.D.", "D.C.", "U.S.", "U.K.", "e.g.", "i.e.",
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "Hon.",
    "St.", "Sr.", "Jr.", "vs.", "etc.", "cf.",
    "Fig.", "No.", "a.m.", "p.m.",
)
_SENT_BOUNDARY = re.compile(
    r"""(?<=[.!?])['")\]]*\s+(?=["'“‘(\[]?(?:\x00[0-9]+\x00|[A-Z0-9]))""")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on [.!?], keeping common abbreviations intact.

    Simple heuristic: known abbreviations ("Mr.", "e.g.", "a.m.", ...) are
    masked with placeholders before splitting and restored afterwards.
    """
    if not text or not text.strip():
        return []
    masked = text.strip()
    placeholders: dict[str, str] = {}
    for i, abbr in enumerate(_ABBREVIATIONS):
        token = f"\x00{i}\x00"
        placeholders[token] = abbr
        masked = masked.replace(abbr, token)
    parts = [p.strip() for p in _SENT_BOUNDARY.split(masked) if p and p.strip()]
    restored = []
    for part in parts:
        for token, abbr in placeholders.items():
            part = part.replace(token, abbr)
        restored.append(part)
    return restored


# ═══════════════════════════════════════════════════════════════════════════
# RECORDING (adaptive energy-based VAD)
# ═══════════════════════════════════════════════════════════════════════════
def record_until_silence(
    max_seconds: float = 12.0,
    silence_secs: float = 1.6,
    start_timeout: float = 5.0,
    samplerate: int = SAMPLE_RATE,
    device: str = AUDIO_DEVICE,
    on_speech_start: Optional[Callable[[], None]] = None,
) -> np.ndarray:
    """Record from the mic with adaptive energy-based VAD.

    Measures the ambient noise floor during the first ~0.6 s (95th percentile),
    then detects speech relative to that floor. Stops after `silence_secs` of
    quiet once speech has begun, after `start_timeout` if nobody speaks, or at
    `max_seconds` regardless. Returns a mono float32 numpy array.

    `on_speech_start` fires once when speech is first detected (UI feedback).
    """
    block_secs = 0.2
    block_len = int(block_secs * samplerate)
    noise_blocks = max(1, round(0.6 / block_secs))
    speech_start_fired = False

    def fire_speech_start() -> None:
        nonlocal speech_start_fired
        if not speech_start_fired and on_speech_start is not None:
            speech_start_fired = True
            try:
                on_speech_start()
            except Exception as e:
                print(f"[voice_lib] on_speech_start callback error: {e}")

    with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32",
                        device=device, blocksize=block_len) as stream:
        samples: list[np.ndarray] = []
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
        remaining = max(1, int((max_seconds - len(noise) / samplerate) / block_secs))
        for _ in range(remaining):
            b, _ = stream.read(block_len)
            b = b.flatten()
            energy = float(np.max(np.abs(b)))
            blocks.append(b)
            if not speech_started:
                if energy > threshold:
                    speech_started = True
                    fire_speech_start()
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


# ═══════════════════════════════════════════════════════════════════════════
# INTERRUPTIBLE PLAYBACK
# ═══════════════════════════════════════════════════════════════════════════
class InterruptiblePlayer:
    """Non-blocking audio playback with immediate abort (barge-in).

    Design choice — REPLACE semantics: calling play() while another clip is
    playing stops the current clip instantly and starts the new one. This
    matches how a voice assistant behaves (new reply always wins); queueing
    would add unbounded latency after several rapid replies. If you need
    sequential playback, call wait() between play() calls.

    All methods are thread-safe.
    """

    _CHUNK_SECS = 0.04

    def __init__(self, device: str = AUDIO_DEVICE):
        self._device = device
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def play(self, samples: np.ndarray, samplerate: int) -> None:
        """Start playback of `samples` in a background thread; returns ASAP."""
        data = np.asarray(samples)
        if data.dtype == np.int16:
            data = data.astype("float32") / 32767.0
        else:
            data = data.astype("float32")
        if data.ndim == 2:
            channels = data.shape[1]
        else:
            channels = 1
            data = data.reshape(-1, 1)

        with self._lock:
            self._stop_event.set()
            self._stop_event = threading.Event()
            self._thread = threading.Thread(
                target=self._run, daemon=True,
                args=(data, int(samplerate), channels, self._stop_event))
            self._thread.start()

    def _run(self, data: np.ndarray, samplerate: int, channels: int,
             stop_event: threading.Event) -> None:
        try:
            stream = sd.OutputStream(samplerate=samplerate, channels=channels,
                                     dtype="float32", device=self._device)
            stream.start()
        except Exception as e:
            print(f"[voice_lib] playback failed: {e}")
            return
        try:
            chunk = max(1, int(self._CHUNK_SECS * samplerate))
            total = data.shape[0]
            pos = 0
            while pos < total and not stop_event.is_set():
                block = data[pos:pos + chunk]
                stream.write(np.ascontiguousarray(block, dtype="float32"))
                pos += chunk
        except Exception:
            pass
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def stop(self) -> None:
        """Abort current playback immediately (~one 40 ms chunk worst case)."""
        self._stop_event.set()

    def wait(self) -> None:
        """Block until current playback finishes (or was stopped)."""
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join()

    def is_playing(self) -> bool:
        """True while audio is being written to the output stream."""
        thread = self._thread
        return thread is not None and thread.is_alive()


# ═══════════════════════════════════════════════════════════════════════════
# SENTENCE-STREAMING KOKORO TTS
# ═══════════════════════════════════════════════════════════════════════════
class KokoroTTSStream:
    """Sentence-streaming TTS with interruptible playback.

    The 310 MB kokoro-onnx model is lazy-loaded ONCE as a class-level
    singleton, so multiple instances share it without reloading.

    speak() splits cleaned text into sentences, synthesizes them in a producer
    thread and plays each sequentially through an internal InterruptiblePlayer
    (sentence N+1 is generated while N plays), so the first word leaves the
    speakers as fast as possible. speak() blocks until done; call stop() from
    any other thread to barge in — both playback and pending synthesis are
    cancelled. If kokoro-onnx is unavailable we warn once and fall back to
    pyttsx3 (played per-sentence; still cancellable between sentences).
    """

    _model: Any = None
    _model_lock = threading.Lock()
    _load_attempted = False
    _fallback_warned = False

    def __init__(self, voice: str = "af_heart", speed: float = 1.0,
                 device: str = AUDIO_DEVICE):
        self.voice = voice
        self.speed = speed
        self.device = device
        self.on_sentence: Optional[Callable[[str], None]] = None
        self.player = InterruptiblePlayer(device=device)
        self._cancel = threading.Event()

    @classmethod
    def _ensure_model(cls) -> Any:
        if cls._load_attempted:
            return cls._model
        with cls._model_lock:
            if cls._load_attempted:
                return cls._model
            cls._load_attempted = True
            try:
                from kokoro_onnx import Kokoro
                print("⏳ Loading Kokoro-82M ONNX neural TTS...")
                cls._model = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)
                print("✅ Kokoro ONNX neural voice ready.")
            except Exception as e:
                cls._model = None
                if not cls._fallback_warned:
                    cls._fallback_warned = True
                    print(f"⚠️  Kokoro unavailable ({e}) → pyttsx3 fallback.")
            return cls._model

    @staticmethod
    def _to_float32(samples: Any) -> Optional[np.ndarray]:
        arr = np.asarray(samples)
        if arr.dtype == np.int16:
            arr = arr.astype("float32") / 32767.0
        elif arr.dtype != np.float32:
            arr = arr.astype("float32")
        return arr if arr.size > 0 else None

    def speak(self, text: str, voice: Optional[str] = None,
              speed: Optional[float] = None) -> None:
        """Synthesize + speak `text` sentence by sentence. Blocks until done.

        Thread-safe: safe to call stop() concurrently from another thread.
        """
        clean = clean_markdown(text)
        sentences = split_sentences(clean)
        if not sentences:
            return
        v = voice or self.voice
        sp = speed if speed is not None else self.speed
        self._cancel.clear()

        model = self._ensure_model()
        if model is None:
            for sentence in sentences:
                if self._cancel.is_set():
                    return
                self._fire_on_sentence(sentence)
                self._pyttsx3_speak(sentence)
            return

        q: "queue.Queue[Optional[tuple[str, np.ndarray, int]]]" = queue.Queue()

        def produce() -> None:
            for sentence in sentences:
                if self._cancel.is_set():
                    break
                try:
                    raw, sr = model.create(sentence, voice=v, speed=sp,
                                           lang="en-us")
                    samples = self._to_float32(raw)
                    if samples is not None:
                        q.put((sentence, samples, int(sr)))
                except Exception as e:
                    print(f"[voice_lib] synthesis error ({e!r}): {sentence!r}")
            q.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while True:
            if self._cancel.is_set():
                break
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            sentence, samples, sr = item
            self._fire_on_sentence(sentence)
            self.player.play(samples, sr)
            self.player.wait()

    def _fire_on_sentence(self, sentence: str) -> None:
        if self.on_sentence is not None:
            try:
                self.on_sentence(sentence)
            except Exception as e:
                print(f"[voice_lib] on_sentence callback error: {e}")

    @staticmethod
    def _pyttsx3_speak(text: str) -> None:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[voice_lib] pyttsx3 fallback failed: {e}")

    def stop(self) -> None:
        """Barge-in: abort current playback AND cancel remaining synthesis."""
        self._cancel.set()
        self.player.stop()

    def is_speaking(self) -> bool:
        return self.player.is_playing() and not self._cancel.is_set()


# ═══════════════════════════════════════════════════════════════════════════
# WAKE WORD LISTENER
# ═══════════════════════════════════════════════════════════════════════════
class WakeWordListener:
    """Lightweight continuous wake-word listener (polling variant).

    NOTE: this class transcribes nothing itself — inject a transcriber at
    init, e.g. faster-whisper or Moonshine:

        def transcribe(audio: np.ndarray) -> str: ...

    Kept deliberately simple per spec: instead of a ring-buffer InputStream,
    a poll loop records fixed 3 s windows back-to-back. Trade-off: a command
    spoken across two window boundaries can be clipped; acceptable for a
    hands-free trigger where the user repeats themselves. Pause the listener
    while TTS plays, or the mic will hear its own voice.

    start(callback) launches a daemon poll thread. When the injected
    transcriber returns text containing the wake word (case-insensitive),
    callback(remainder) fires with everything AFTER the last occurrence of
    the wake word (leading "hey"/"ok" stripped). stop() sets a
    threading.Event checked by the loop and joins the thread.
    """

    def __init__(
        self,
        transcriber: Callable[[np.ndarray], str],
        wake_word: str = "gemma",
        window_secs: float = 3.0,
        samplerate: int = SAMPLE_RATE,
        device: str = AUDIO_DEVICE,
    ):
        self.transcriber = transcriber
        self.wake_word = wake_word.lower().strip()
        self.window_secs = window_secs
        self.samplerate = samplerate
        self.device = device
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, callback: Callable[[str], None]) -> None:
        """Begin listening; callback(remainder) fires on wake-word hits."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, args=(callback,),
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the poll loop to exit and wait for it."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.window_secs + 3.0)

    def is_listening(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def _loop(self, callback: Callable[[str], None]) -> None:
        n_frames = int(self.window_secs * self.samplerate)
        while not self._stop_event.is_set():
            try:
                audio = sd.rec(n_frames, samplerate=self.samplerate,
                               channels=1, dtype="float32",
                               device=self.device)
                sd.wait()
            except Exception as e:
                print(f"[voice_lib] wake-word mic error: {e}")
                if self._stop_event.wait(1.0):
                    break
                continue
            if self._stop_event.is_set():
                break
            try:
                text = (self.transcriber(audio.flatten()) or "").strip()
            except Exception as e:
                print(f"[voice_lib] wake-word transcriber error: {e}")
                continue
            low = text.lower()
            if self.wake_word and self.wake_word in low:
                idx = low.rfind(self.wake_word)
                remainder = text[idx + len(self.wake_word):].strip(" \t,.:;!?")
                remainder = re.sub(r"^(hey|ok|okay|hi|please)\s+", "",
                                   remainder, flags=re.IGNORECASE).strip()
                try:
                    callback(remainder)
                except Exception as e:
                    print(f"[voice_lib] wake-word callback error: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ═══════════════════════════════════════════════════════════════════════════
def _play_blocking(audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> None:
    player = InterruptiblePlayer()
    player.play(audio, samplerate)
    player.wait()


def _self_test() -> None:
    print("╔══════════════════════════════════════════════╗")
    print("║       FunOS voice_lib self-test              ║")
    print("╠══════════════════════════════════════════════╣")
    print("║  [1] Record 5 s & play back                  ║")
    print("║  [2] Record-until-silence & play back        ║")
    print("║  [3] Kokoro streaming + 1.5 s barge-in test  ║")
    print("║  [q] Quit                                    ║")
    print("╚══════════════════════════════════════════════╝")

    while True:
        choice = input("\nChoice: ").strip().lower()
        if choice == "q":
            break
        if choice == "1":
            print(f"🎤 Recording {5}s…")
            rec = sd.rec(int(5 * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                         channels=1, dtype="float32", device=AUDIO_DEVICE)
            sd.wait()
            audio = rec.flatten()
            print(f"   captured {len(audio) / SAMPLE_RATE:.1f}s "
                  f"(peak {float(np.max(np.abs(audio))):.3f}) → playing back…")
            _play_blocking(audio)
            print("✅ Done.")
        elif choice == "2":
            print("🎤 Speak after the beep-ish silence check (silence=1.6s ends it)…")
            t0 = time.time()
            audio = record_until_silence(
                on_speech_start=lambda: print("   🔊 speech detected!"))
            dur = len(audio) / SAMPLE_RATE
            print(f"   recorded {dur:.1f}s in {time.time() - t0:.1f}s wall "
                  f"(peak {float(np.max(np.abs(audio))) if audio.size else 0:.3f})"
                  " → playing back…")
            _play_blocking(audio)
            print("✅ Done.")
        elif choice == "3":
            tts = KokoroTTSStream()
            paragraph = ("Hello there! Mr. Smith, this is a barge-in test of "
                         "the FunOS voice library. I will keep talking about "
                         "nothing in particular. Sentence after sentence "
                         "streams out of the Kokoro neural voice. If you only "
                         "hear about one and a half seconds of this, barge-in "
                         "works perfectly!")
            print("🗣️  Speaking… auto-stop fires in 1.5 s.")
            killer = threading.Timer(1.5, lambda: (print("   ✂️  BARGE-IN!"),
                                                   tts.stop()))
            killer.start()
            t0 = time.time()
            tts.speak(paragraph)
            print(f"✅ speak() returned after {time.time() - t0:.2f}s "
                  f"(should be ≈1.5–2 s, proving cancellation).")
        elif choice:
            print("   Unknown option.")


if __name__ == "__main__":
    _self_test()
