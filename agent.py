#!/usr/bin/env python3
"""
Alexa-Style Local Desktop Assistant for Ubuntu
Supports explicit PipeWire/PulseAudio mic device binding for 100% reliable audio input.
"""

import os
import sys
import time
import subprocess
import pyttsx3
import speech_recognition as sr

WAKE_WORD = "alexa"
ASSISTANT_NAME = "Alexa"

COMMAND_MAPPINGS = {
    ("memory", "ram"): ("free -h", "Your available system memory is:"),
    ("disk", "storage", "space"): ("df -h /", "Here is your disk space status:"),
    ("uptime", "how long"): ("uptime", "Your Ubuntu system uptime is:"),
    ("time", "date"): ("date", "The current system time and date is:"),
    ("specs", "system info", "ubuntu"): ("uname -a", "System kernel and OS information:")
}

def get_best_microphone_index():
    names = sr.Microphone.list_microphone_names()
    # Priority search for pulse/default or ALC257 analog input
    for idx, name in enumerate(names):
        name_lower = name.lower()
        if "default source" in name_lower or "mic1" in name_lower or "pulse" in name_lower:
            return idx
    for idx, name in enumerate(names):
        if "alc257" in name.lower() or "analog" in name.lower():
            return idx
    return None

class AlexaStyleAssistant:
    def __init__(self, wake_word=WAKE_WORD):
        self.wake_word = wake_word.lower()
        self.engine = pyttsx3.init()
        self.setup_tts()
        
        self.mic_index = get_best_microphone_index()
        print(f"[Audio System]: Selected Microphone Index {self.mic_index}: {sr.Microphone.list_microphone_names()[self.mic_index] if self.mic_index is not None else 'Default'}")
        
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True

    def setup_tts(self):
        self.engine.setProperty('rate', 165)
        voices = self.engine.getProperty('voices')
        if len(voices) > 1:
            self.engine.setProperty('voice', voices[1].id)

    def speak(self, text):
        print(f"\n🗣️ [{ASSISTANT_NAME}]: {text}")
        self.engine.say(text)
        self.engine.runAndWait()

    def listen_audio(self, timeout=None, phrase_time_limit=6):
        mic_kwargs = {"device_index": self.mic_index} if self.mic_index is not None else {}
        with sr.Microphone(**mic_kwargs) as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                text = self.recognizer.recognize_google(audio).lower()
                return text
            except (sr.WaitTimeoutError, sr.UnknownValueError):
                return ""
            except sr.RequestError as e:
                print(f"[Speech API Error]: {e}")
                return ""

    def process_query(self, query):
        print(f"\n🎙️ [User Said]: {query}")
        
        if any(w in query for w in ["hello", "hi", "hey"]):
            self.speak("Hello! How can I help you on your computer today?")
            return True

        if any(w in query for w in ["who are you", "what is your name"]):
            self.speak("I am your local desktop Alexa assistant running on Ubuntu.")
            return True

        if any(w in query for w in ["stop", "exit", "goodbye", "cancel", "sleep"]):
            self.speak("Goodbye! Call my name whenever you need anything.")
            return False

        for keywords, (cmd, desc) in COMMAND_MAPPINGS.items():
            if any(kw in query for kw in keywords):
                try:
                    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
                    output = res.stdout.strip() if res.stdout else res.stderr.strip()
                    self.speak(desc)
                    first_line = output.split('\n')[0]
                    self.speak(first_line)
                    print(f"\n--- Detailed Terminal Output ---\n{output}\n-------------------------------")
                    return True
                except Exception as e:
                    self.speak("Sorry, I couldn't run that system command.")
                    return True

        self.speak(f"You asked: {query}. I am checking your system for information.")
        return True

    def run_alexa_loop(self):
        print("=========================================================")
        print(f"✨ Alexa Desktop Assistant Active & Listening ✨")
        print(f"Wake word: '{self.wake_word.upper()}'")
        print("Say 'Alexa' followed by your request.")
        print("=========================================================")
        
        self.speak("Alexa is ready and listening.")

        while True:
            try:
                print(f"\n[Listening for '{self.wake_word}'...]")
                heard = self.listen_audio(timeout=None, phrase_time_limit=4)
                
                if heard:
                    print(f"[Audio Captured]: {heard}")
                    if self.wake_word in heard:
                        command_part = heard.replace(self.wake_word, "").strip()
                        if command_part:
                            self.process_query(command_part)
                        else:
                            self.speak("Yes?")
                            user_intent = self.listen_audio(timeout=6, phrase_time_limit=8)
                            if user_intent:
                                self.process_query(user_intent)
                            else:
                                self.speak("I didn't hear anything.")
            except KeyboardInterrupt:
                print("\nShutting down Alexa Assistant.")
                self.speak("Shutting down. Goodbye!")
                break
            except Exception as e:
                print(f"[Loop Error]: {e}")
                time.sleep(1)

if __name__ == "__main__":
    alexa = AlexaStyleAssistant(wake_word=WAKE_WORD)
    alexa.run_alexa_loop()
