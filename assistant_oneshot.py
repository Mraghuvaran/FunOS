#!/usr/bin/env python3
"""
FunOS One-Shot Voice Assistant Trigger
--------------------------------------
Activated via Super+V.
1. Shows on-screen listening pill with rising chime.
2. Listens to user question/command with VAD auto-stop.
3. Shows recognized text in the indicator pill.
4. Executes skill or queries Ollama LLM and speaks response aloud via Kokoro neural TTS.
"""

import os
import sys
import subprocess
import requests

os.environ.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")

from indicator_ctl import VoiceIndicator as VoiceUI
from voice_lib import KokoroTTSStream, record_until_silence
from skills import match_and_run

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
ASSISTANT_MODEL = os.environ.get("FUNOS_MODEL", "fast-3b:latest")
VOICE_NAME = os.environ.get("FUNOS_VOICE", "af_heart")

whisper_model = None

def load_whisper():
    global whisper_model
    if whisper_model is not None:
        return whisper_model
    from faster_whisper import WhisperModel
    import logging
    logging.getLogger("faster_whisper").setLevel(logging.ERROR)
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    return whisper_model


def transcribe_audio(audio_buf):
    import tempfile, wave, numpy as np
    if audio_buf is None or len(audio_buf) == 0 or np.max(np.abs(audio_buf)) < 0.005:
        return ""
    m = load_whisper()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        a16 = (audio_buf * 32767).astype(np.int16)
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(a16.tobytes())
        segs, _ = m.transcribe(tmp.name, language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segs).strip()
    finally:
        os.unlink(tmp.name)


def main():
    # 1. Start on-screen listening pill + rising chime
    VoiceUI.start()
    
    # 2. Record voice until silence
    try:
        audio = record_until_silence(max_seconds=12, silence_secs=1.4)
    except Exception as e:
        VoiceUI.stop("Mic error", ok=False)
        return

    # 3. Transcribe
    text = transcribe_audio(audio)
    if not text:
        VoiceUI.stop("Couldn't hear you", ok=False)
        return

    # 4. Stop pill showing captured text
    VoiceUI.stop(text)

    # 5. Initialize TTS
    tts = KokoroTTSStream(voice=VOICE_NAME, speed=1.0)

    # 6. Check instant local skills first
    skill_reply = match_and_run(text)
    if skill_reply:
        tts.speak(skill_reply)
        return

    # 7. Fallback to conversational Ollama LLM
    system_prompt = (
        "You are Gemma, an exceptionally witty, clever, and charismatic on-device AI companion running locally on Ubuntu. "
        "Speak naturally in 1-3 short, crisp sentences suitable for spoken TTS audio. "
        "Never use markdown formatting or boilerplate disclaimers."
    )
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": ASSISTANT_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 128}
            },
            timeout=15.0
        )
        if resp.status_code == 200:
            reply = resp.json().get("message", {}).get("content", "").strip()
            import re
            reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL).strip()
            if reply:
                tts.speak(reply)
                return
    except Exception as e:
        print(f"[assistant] LLM error: {e}")

    tts.speak("I'm here! How can I help you today?")


if __name__ == "__main__":
    main()
