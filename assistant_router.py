#!/usr/bin/env python3
"""
FunOS Assistant Router
----------------------
Handles auto-routing between direct dictation typing and conversational voice AI.
"""

import os
import re
import subprocess
import requests
from skills import match_and_run
from voice_lib import KokoroTTSStream

VOICE_DEFAULT = os.environ.get("FUNOS_VOICE", "af_heart")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
ASSISTANT_MODEL = os.environ.get("FUNOS_MODEL", "fast-3b:latest")

_tts_instance = None

def get_tts():
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = KokoroTTSStream(voice=VOICE_DEFAULT, speed=1.0)
    return _tts_instance


def is_explicit_command_or_question(text: str) -> bool:
    """Check if the spoken text is explicitly asking a question, command, or invoking the AI."""
    t = text.strip().lower()
    
    # 1. Wake triggers / Assistant addressing
    if re.match(r'^(gemma|funos|hey gemma|hey funos|assistant|computer|siri|alexa)\b', t):
        return True

    # 2. Match registered local skills (timers, weather, volume, wifi, media, math, etc.)
    if match_and_run(text) is not None:
        return True

    # 3. Explicit agentic task prefix
    if t.startswith(("opencode", "open code", "hey opencode")):
        return True

    # 4. Common conversational questions
    question_starters = (
        "what", "why", "how", "when", "where", "who", "which",
        "can you", "could you", "tell me", "explain", "summarize",
        "calculate", "define", "translate", "help me"
    )
    if any(t.startswith(q + " ") for q in question_starters) or t.endswith("?"):
        return True

    return False


def is_text_editor_focused() -> bool:
    """
    Detect if the active focused window is an editable application (e.g. IDE, chat, text editor, terminal).
    """
    try:
        out_id = subprocess.check_output(["xdotool", "getactivewindow"], timeout=0.2, stderr=subprocess.DEVNULL).decode().strip()
        if not out_id:
            return False
        
        # Check WM_CLASS
        out_class = subprocess.check_output(["xprop", "-id", out_id, "WM_CLASS"], timeout=0.2, stderr=subprocess.DEVNULL).decode().lower()
        
        editor_classes = [
            "code", "cursor", "sublime", "gedit", "kate", "xed", "terminal", "kitty", "alacritty",
            "gnome-terminal", "wezterm", "konsole", "slack", "discord", "telegram", "whatsapp",
            "thunderbird", "mail", "notes", "obsidian", "notion", "browser", "firefox", "chrome", "chromium"
        ]
        if any(c in out_class for c in editor_classes):
            return True
    except Exception:
        pass
    
    # Default to True if we cannot determine, so standard dictation doesn't break
    return True


def handle_conversational_response(text: str) -> str:
    """Run local skill or Ollama LLM and speak the response aloud using neural TTS."""
    t = text.strip()
    
    # Strip wake prefix if present
    cleaned = re.sub(r'^(gemma|funos|hey gemma|hey funos|assistant)\s*,?\s*', '', t, flags=re.IGNORECASE).strip()
    target_query = cleaned or t

    # 1. Try local instant skills
    skill_reply = match_and_run(target_query)
    if skill_reply:
        tts = get_tts()
        tts.speak(skill_reply)
        return skill_reply

    # 2. Call local Ollama LLM
    system_prompt = (
        "You are Gemma, an intelligent, witty, and helpful on-device AI assistant for Ubuntu. "
        "Speak naturally in 1-3 short, crisp sentences suitable for spoken TTS audio."
    )
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": ASSISTANT_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": target_query}
                ],
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 128}
            },
            timeout=10.0
        )
        if resp.status_code == 200:
            reply = resp.json().get("message", {}).get("content", "").strip()
            # Clean think blocks if any
            reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL).strip()
            if reply:
                tts = get_tts()
                tts.speak(reply)
                return reply
    except Exception as e:
        print(f"[router] Ollama conversational error: {e}")

    fallback = "I'm right here. How can I help you?"
    tts = get_tts()
    tts.speak(fallback)
    return fallback
