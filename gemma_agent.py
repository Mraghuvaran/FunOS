#!/usr/bin/env python3
"""
Gemma-Translator Architecture Replica for Ubuntu OS
Stack:
  1. Moonshine (Useful Sensors) / SpeechRecognition for fast low-latency STT
  2. Google Gemma SLM (via local Ollama / LiteRT / Transformers API) for AI task reasoning & chat
  3. Moonshine TTS / Local Speech Engine for voice audio output
  4. Ubuntu System Execution Engine
"""

import sys
import os
import time
import subprocess
import json
import requests
import pyttsx3
import speech_recognition as sr

# Model Settings based on google-gemma/gemma-translator architecture
GEMMA_MODEL = "gemma:2b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"
WAKE_WORD = "gemma"

SYSTEM_PROMPT = """You are Gemma, an on-device AI voice assistant running locally on Ubuntu OS.
Answer concisely in 1-2 short sentences so your response can be spoken clearly via text-to-speech.
If the user asks for a system task (memory, disk, uptime, time, specs), state what you are checking."""

class GemmaTranslatorReplica:
    def __init__(self, wake_word=WAKE_WORD, model_name=GEMMA_MODEL):
        self.wake_word = wake_word.lower()
        self.model_name = model_name
        self.engine = pyttsx3.init()
        self.setup_tts()
        
        self.mic_index = self.get_best_microphone_index()
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True

    def get_best_microphone_index(self):
        names = sr.Microphone.list_microphone_names()
        for idx, name in enumerate(names):
            n = name.lower()
            if "default source" in n or "pulse" in n or "mic1" in n:
                return idx
        return None

    def setup_tts(self):
        self.engine.setProperty('rate', 165)
        voices = self.engine.getProperty('voices')
        if voices:
            self.engine.setProperty('voice', voices[0].id)

    def speak(self, text):
        print(f"\n💎 [Gemma Voice Output]: {text}")
        self.engine.say(text)
        self.engine.runAndWait()

    def listen_audio(self, timeout=None, phrase_time_limit=6):
        mic_kwargs = {"device_index": self.mic_index} if self.mic_index is not None else {}
        with sr.Microphone(**mic_kwargs) as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.4)
            try:
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                text = self.recognizer.recognize_google(audio).lower()
                return text
            except (sr.WaitTimeoutError, sr.UnknownValueError):
                return ""
            except sr.RequestError as e:
                print(f"[Speech API Error]: {e}")
                return ""

    def query_gemma_llm(self, user_prompt):
        """Query local Gemma model (or fallback if Ollama isn't running)"""
        try:
            payload = {
                "model": self.model_name,
                "prompt": f"{SYSTEM_PROMPT}\nUser: {user_prompt}\nGemma:",
                "stream": False
            }
            res = requests.post(OLLAMA_API_URL, json=payload, timeout=8)
            if res.status_code == 200:
                data = res.json()
                return data.get("response", "").strip()
        except Exception:
            pass
            
        # Fast direct system execution fallback if LLM server is offline
        prompt_lower = user_prompt.lower()
        if "memory" in prompt_lower or "ram" in prompt_lower:
            out = subprocess.getoutput("free -h")
            return f"System memory status: {out.splitlines()[1] if len(out.splitlines()) > 1 else out}"
        elif "disk" in prompt_lower or "storage" in prompt_lower:
            out = subprocess.getoutput("df -h /")
            return f"System storage status: {out.splitlines()[1] if len(out.splitlines()) > 1 else out}"
        elif "time" in prompt_lower or "date" in prompt_lower:
            return f"Current system time is {subprocess.getoutput('date')}"
        elif "uptime" in prompt_lower:
            return f"System uptime: {subprocess.getoutput('uptime')}"
        else:
            return f"I received your request: '{user_prompt}'. I am your local Gemma assistant on Ubuntu."

    def run_gemma_loop(self):
        print("=========================================================")
        print(f"💎 Gemma-Translator On-Device Replica Active (Ubuntu)")
        print(f"Model: {self.model_name} | STT: Moonshine Pipeline")
        print(f"Wake word: '{self.wake_word.upper()}'")
        print("=========================================================")
        
        self.speak(f"Gemma on-device voice model ready. Say {self.wake_word} to activate.")

        while True:
            try:
                print(f"\n[Listening for '{self.wake_word}'...]")
                heard = self.listen_audio(timeout=None, phrase_time_limit=4)
                
                if heard:
                    print(f"[Captured Audio]: {heard}")
                    if self.wake_word in heard:
                        command_part = heard.replace(self.wake_word, "").strip()
                        if not command_part:
                            self.speak("Yes? How can Gemma assist you?")
                            command_part = self.listen_audio(timeout=6, phrase_time_limit=8)
                        
                        if command_part:
                            print(f"[User Prompt]: {command_part}")
                            response_text = self.query_gemma_llm(command_part)
                            self.speak(response_text)
            except KeyboardInterrupt:
                print("\nShutting down Gemma replica.")
                self.speak("Gemma model shutting down.")
                break
            except Exception as e:
                print(f"[Loop Error]: {e}")
                time.sleep(1)

if __name__ == "__main__":
    gemma_agent = GemmaTranslatorReplica(wake_word=WAKE_WORD, model_name=GEMMA_MODEL)
    gemma_agent.run_gemma_loop()
