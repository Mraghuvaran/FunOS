#!/usr/bin/env python3
"""
Interactive Foreground Assistant Script
Run directly in your terminal to talk to Gemma!
"""

import os
import sys
import subprocess
import requests
import pyttsx3
import speech_recognition as sr

GEMMA_MODEL = "gemma:2b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"

class InteractiveGemma:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 165)
        self.recognizer = sr.Recognizer()

    def speak(self, text):
        print(f"\n💎 [Gemma]: {text}")
        self.engine.say(text)
        self.engine.runAndWait()

    def listen(self):
        with sr.Microphone() as source:
            print("\n🎙️ [Microphone Active]: Speak your command now...")
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self.recognizer.listen(source, timeout=8, phrase_time_limit=8)
                text = self.recognizer.recognize_google(audio).lower()
                print(f"👂 [Heard]: \"{text}\"")
                return text
            except sr.WaitTimeoutError:
                print("⏳ Silence timeout (no speech detected).")
                return ""
            except sr.UnknownValueError:
                print("❓ Could not understand audio.")
                return ""
            except Exception as e:
                print(f"⚠️ Mic Error: {e}")
                return ""

    def run(self):
        self.speak("Gemma Assistant ready. Press Enter in terminal to speak.")
        while True:
            try:
                input("\n👉 Press [ENTER] to record voice (or Ctrl+C to exit)...")
                user_text = self.listen()
                if user_text:
                    if "memory" in user_text or "ram" in user_text:
                        out = subprocess.getoutput("free -h")
                        reply = f"Memory usage: {out.splitlines()[1]}"
                    elif "disk" in user_text or "storage" in user_text:
                        out = subprocess.getoutput("df -h /")
                        reply = f"Storage status: {out.splitlines()[1]}"
                    elif "time" in user_text or "date" in user_text:
                        reply = f"Current time is {subprocess.getoutput('date')}"
                    else:
                        reply = f"I heard: {user_text}. Processing with Gemma model."
                    self.speak(reply)
            except KeyboardInterrupt:
                print("\nExiting.")
                break

if __name__ == "__main__":
    ig = InteractiveGemma()
    ig.run()
