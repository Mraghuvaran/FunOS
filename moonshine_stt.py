#!/usr/bin/env python3
"""
Moonshine streaming speech-to-text backend.

Talks to the Lemonade Moonshine server over its OpenAI-Realtime-compatible
WebSocket. Streams live mic audio and returns the final transcript, using
Moonshine's own voice-activity detection (speech_started / speech_stopped).

Requires `websockets` (sync client) and `sounddevice`.
"""

import os
import time
import json
import base64
import threading

import numpy as np

SAMPLE_RATE = 16000
BLOCK_SECS = 0.1
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_SECS)  # 1600 samples / 3200 bytes


class MoonshineStreamingSTT:
    def __init__(self, ws_url="ws://127.0.0.1:9000/realtime",
                 model="Moonshine-Medium-Streaming"):
        self.ws_url = ws_url
        self.model = model
        self._url = f"{ws_url}?model={model}"
        self._cancel_event = threading.Event()

    def cancel(self):
        """Signal the active transcribe_mic session to stop immediately."""
        self._cancel_event.set()

    def available(self):
        return True

    def _reader(self, ws, state, lock):
        try:
            while not state["done"]:
                try:
                    raw = ws.recv(timeout=0.2)
                except TimeoutError:
                    continue
                if raw is None:
                    continue
                m = json.loads(raw)
                t = m.get("type", "")
                with lock:
                    if t == "input_audio_buffer.speech_started":
                        state["speech_started"] = True
                        state["saw_activity"] = True
                        state["last_activity"] = time.time()
                    elif t == "input_audio_buffer.speech_stopped":
                        state["last_activity"] = time.time()
                    elif t == "conversation.item.input_audio_transcription.delta":
                        state["partial"] = m.get("delta", "")
                        state["saw_activity"] = True
                        state["last_activity"] = time.time()
                    elif t == "conversation.item.input_audio_transcription.completed":
                        txt = (m.get("transcript") or "").strip()
                        if txt:
                            state["transcripts"].append(txt)
                        state["saw_activity"] = True
                        state["last_activity"] = time.time()
                    elif t == "error":
                        err = m.get("error") or {}
                        msg = err.get("message") or str(m)
                        state["errors"].append(msg)
        except Exception:
            pass

    def transcribe_mic(self, device="pulse", max_seconds=None,
                       trailing_silence=2.2, on_state=None,
                       collect_audio=False, on_level=None):
        """Stream live mic audio to Moonshine and return the final transcript.

        Stops after `trailing_silence` seconds with no speech activity once
        speech has begun, or after `max_seconds` total.

        ``max_seconds`` defaults to 15s, but respects ``FUNOS_MAX_RECORD_SECS``
        (e.g. 45 for long hands-free dictation) when the caller leaves it unset.
        ``on_level(rms01)`` is called ~10x/sec with the normalized mic level
        (0..1) for audio-reactive UI. Returns a string, or — when
        ``collect_audio=True`` — a tuple of ``(text, audio)`` where ``audio``
        is everything captured from the mic (so callers can re-transcribe
        locally if the backend misbehaves, without asking the user to speak
        twice). Raises RuntimeError when the backend is wedged or errors out.
        """
        from websockets.sync.client import connect
        import sounddevice as sd
        self._cancel_event.clear()
        if max_seconds is None:
            max_seconds = float(
                os.environ.get("FUNOS_MAX_RECORD_SECS", "45"))

        state = {
            "transcripts": [],
            "partial": "",
            "speech_started": False,
            "last_activity": time.time(),
            "done": False,
            "errors": [],
            "saw_activity": False,   # any VAD/transcript event from server?
        }
        lock = threading.Lock()
        blocks = []      # raw mic capture, kept for local re-transcription
        peak = 0.0

        def _finish(text, errors, saw_activity):
            if collect_audio:
                audio = (np.concatenate(blocks).astype(np.float32)
                         if blocks else None)
                return text, audio
            if not text and errors:
                raise RuntimeError(f"Moonshine server error: {errors[-1]}")
            return text

        with connect(self._url, max_size=2 ** 26) as ws:
            ws.send(json.dumps({"type": "session.update",
                                "session": {"model": self.model}}))
            reader = threading.Thread(target=self._reader,
                                      args=(ws, state, lock), daemon=True)
            reader.start()

            start = time.time()
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                dtype="float32", device=device,
                                blocksize=BLOCK_SAMPLES) as stream:
                while True:
                    block, _ = stream.read(BLOCK_SAMPLES)
                    flat = block.flatten()
                    blocks.append(flat)
                    peak = max(peak, float(np.max(np.abs(flat))))
                    if on_level:
                        rms = float(np.sqrt(np.mean(flat * flat)))
                        try:
                            on_level(min(1.0, rms * 9.0))
                        except Exception:
                            pass
                    pcm = (flat * 32767).astype(np.int16).tobytes()
                    ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm).decode(),
                    }))

                    # ── user stopped listening early via hotkey toggle ──
                    if self._cancel_event.is_set():
                        break

                    with lock:
                        began = state["speech_started"]
                        idle = time.time() - state["last_activity"]
                        partial = state["partial"]
                        saw_activity = state["saw_activity"]
                    if on_state:
                        on_state(partial)

                    if began and idle >= trailing_silence:
                        break
                    if time.time() - start >= max_seconds:
                        break
                    # Wedged-backend bail-out: no VAD event at all AND true
                    # mic silence for 4s straight. Nobody is talking, so don't
                    # sit here for the full max_seconds window.
                    if (not saw_activity and not began
                            and time.time() - start >= 4.0 and peak < 0.02):
                        break

            ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

            # Give the server a moment to deliver the final transcript.
            deadline = time.time() + 2.5
            while time.time() < deadline:
                with lock:
                    if state["transcripts"]:
                        break
                time.sleep(0.1)

            with lock:
                state["done"] = True
                text = " ".join(state["transcripts"]).strip()
                if not text and state.get("partial"):
                    text = state["partial"].strip()
                errors = list(state["errors"])
                saw_activity = state["saw_activity"]

        result = _finish(text, errors, saw_activity)
        if isinstance(result, tuple):
            text, audio = result
        else:
            text, audio = result, None

        if not text and not saw_activity and not errors:
            # Server accepted the session but never emitted a single VAD or
            # transcript event — the backend is wedged. Raise so callers can
            # fall back to another STT engine; the captured audio rides along
            # on the exception so the user never has to repeat themselves.
            err = RuntimeError(
                "Moonshine server silent — no VAD/transcript events")
            if collect_audio:
                err.audio = audio
            raise err

        if not text and errors:
            err = RuntimeError(
                f"Moonshine server error: {errors[-1]}")
            if collect_audio:
                err.audio = audio
            raise err

        return result
