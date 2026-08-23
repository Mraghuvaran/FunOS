#!/usr/bin/env python3
"""
Clean Assistant Script suppressing ALSA/Jack C library warnings
and using explicit PulseAudio / PipeWire default microphone capture.
"""

import os
import sys
import ctypes

# Suppress ALSA / JACK C-level stderr noise
def suppress_alsa_errors():
    try:
        ERROR_HANDLER_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
        def py_error_handler(filename, line, function, err, fmt):
            pass
        c_error_handler = ERROR_HANDLER_FUNC(py_error_handler)
        asound = ctypes.cdll.LoadLibrary('libasound.so.2')
        asound.snd_lib_error_set_handler(c_error_handler)
    except Exception:
        pass

suppress_alsa_errors()

import subprocess
import requests
import pyttsx3
import speech_recognition as sr

class CleanGemmaAssistant:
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
            print("\n🎙️ [Listening... Speak into your mic now]")
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self.recognizer.listen(source, timeout=8, phrase_time_limit=8)
                text = self.recognizer.recognize_google(audio).lower()
                print(f"👂 [Heard]: \"{text}\"")
                return text
            except sr.WaitTimeoutError:
                print("⏳ No speech detected (timeout).")
                return ""
            except sr.UnknownValueError:
                print("❓ Could not recognize audio.")
                return ""
            except Exception as e:
                print(f"⚠️ Mic Error: {e}")
                return ""

    def run(self):
        print("=========================================================")
        print("💎 Gemma On-Device Replica (Clean Console Output)")
        print("Press ENTER in terminal to speak to Gemma.")
        print("=========================================================")
        self.speak("Gemma Assistant ready.")
        
        while True:
            try:
                input("\n👉 Press [ENTER] to record voice (or Ctrl+C to exit)...")
                user_text = self.listen()
                if user_text:
                    if "memory" in user_text or "ram" in user_text:
                        out = subprocess.getoutput("free -h")
                        reply = f"System RAM status: {out.splitlines()[1]}"
                    elif "disk" in user_text or "storage" in user_text:
                        out = subprocess.getoutput("df -h /")
                        reply = f"System disk space: {out.splitlines()[1]}"
                    elif "time" in user_text or "date" in user_text:
                        reply = f"Current system date is {subprocess.getoutput('date')}"
                    else:
                        reply = f"I heard: '{user_text}'. How else can Gemma assist your Ubuntu system?"
                    self.speak(reply)
            except KeyboardInterrupt:
                print("\nExiting Gemma Assistant.")
                break

if __name__ == "__main__":
    assistant = CleanGemmaAssistant()
    assistant.run()
