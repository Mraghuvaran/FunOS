#!/usr/bin/env python3
"""FunOS voice-skill framework.

A self-contained, extensible registry of local "skills" that FunOS can run
directly, without calling the LLM.  Every skill is a plain function registered
with the :func:`skill` decorator; each one matches a spoken phrase pattern and
returns a short, natural, spoken-aloud reply string.

Integration (assistant.py)
--------------------------
    from skills import match_and_run, list_skills

    def handle_user_text(text):
        reply = match_and_run(text)      # try local skills first
        if reply is None:                # no skill matched
            reply = call_llm(text)       # fall through to the LLM
        self.speak(reply)

``match_and_run(text)`` tries every registered skill's patterns against the
query (case-insensitive).  The first matching handler runs and its return
value is spoken.  Returning ``None`` means "no skill matched" and the caller
should fall through to the LLM.  Handlers are defensive: they catch their own
errors and subprocess calls use timeouts, so they always answer with a
graceful spoken-style message rather than raising.

CLI tester
----------
    echo "set a timer for 2 seconds" | ./venv/bin/python3 skills.py
    ./venv/bin/python3 skills.py "volume up"
    ./venv/bin/python3 skills.py list
    ./venv/bin/python3 skills.py selftest

Each matched line prints which skill fired and its reply; ``list`` prints a
table of all registered skills; ``selftest`` runs pattern-match assertions for
every skill (new and old) plus non-match guards, then prints the table.
"""

from __future__ import annotations

import ast
import glob
import math
import os
import random
import re
import secrets
import shutil
import signal
import string
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta
from urllib.parse import quote as _urlquote

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

try:
    import requests
except ImportError:  # weather degrades gracefully without it
    requests = None


# ---------------------------------------------------------------------------
# Registry / decorator / dispatch
# ---------------------------------------------------------------------------

_registry: list[dict] = []
_pending_timers: list[threading.Timer] = []
_last_skill_name: str | None = None


def skill(name: str, patterns: list, description: str = "", examples=None):
    """Register a skill handler.

    patterns: list whose items are either
      * a regex string            -> re.search(text, re.IGNORECASE),
                                     the Match object is passed to the handler
      * a tuple of keywords       -> all keywords must appear in the text
                                     (case-insensitive); handler gets match=None

    Handler signature: handler(query_text, match) -> str | None
    """
    if not patterns:
        raise ValueError(f"skill {name!r} needs at least one pattern")
    compiled = []
    for p in patterns:
        compiled.append((re.compile(p, re.IGNORECASE)) if isinstance(p, str) else tuple(p))

    def decorator(fn):
        _registry.append({
            "name": name,
            "description": description,
            "examples": list(examples or []),
            "patterns": compiled,
            "handler": fn,
        })
        return fn

    return decorator


def match_and_run(text: str) -> str | None:
    """Run the first skill whose pattern matches ``text``.

    Returns the handler's spoken reply, or None when nothing matches.
    """
    if not text or not text.strip():
        return None
    global _last_skill_name
    for entry in _registry:
        for pat in entry["patterns"]:
            try:
                m = pat.search(text)
                if m is not None:
                    _last_skill_name = entry["name"]
                    return entry["handler"](text, m)
            except Exception:
                traceback.print_exc()
                return f"Sorry, the {entry['name']} skill hit a snag."
    return None


def list_skills() -> list[dict]:
    """Return [{name, description, examples}] for every registered skill."""
    return [
        {"name": e["name"], "description": e["description"], "examples": list(e["examples"])}
        for e in _registry
    ]


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], timeout: float = 8.0) -> str | None:
    """Run a command safely (no shell), return stdout or None on any failure."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return proc.stdout if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _notify(title: str, body: str = "") -> None:
    """Best-effort desktop notification via notify-send."""
    if shutil.which("notify-send"):
        _run(["notify-send", "-a", "FunOS", title, body], timeout=5)


_WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "ninety": 90,
}

_UNIT_RE = r"(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)"
_AMOUNT_RE = r"(\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")"
_DURATION_RE = rf"{_AMOUNT_RE}\s*{_UNIT_RE}\b"
# Compound spans: "for 5 minutes", "in 1 hour 30 minutes", "after 2 hours and 15 minutes"
_DURATION_SPAN_RE = rf"(?:in|after|for)\s+((?:\s*(?:and\s+)?{_AMOUNT_RE}\s*{_UNIT_RE}\b)+)"


def _normalize_duration_text(text: str) -> str:
    """Expand common spoken phrases into numeric forms the parser understands."""
    text = re.sub(r"\bhalf\s+an?\s+hours?\b", "30 minutes", text, flags=re.IGNORECASE)
    text = re.sub(r"\bhalf\s+an?\s+minutes?\b", "30 seconds", text, flags=re.IGNORECASE)
    text = re.sub(r"\bhalf\s+an?\s+seconds?\b", "0.5 seconds", text, flags=re.IGNORECASE)
    return text


def _parse_duration_seconds(text: str) -> float | None:
    """Parse duration expressions like '10 minutes', 'an hour', '90s',
    including compound forms such as '1 hour 30 minutes'."""
    text = _normalize_duration_text(text)
    span_m = re.search(_DURATION_SPAN_RE, text, re.IGNORECASE)
    if not span_m:
        return None
    total = 0.0
    pairs = re.findall(_AMOUNT_RE + r"\s*" + _UNIT_RE + r"\b", span_m.group(1), re.IGNORECASE)
    for amount_s, unit_s in pairs:
        try:
            amount = float(amount_s) if amount_s[0].isdigit() else float(_WORD_NUMBERS[amount_s.lower()])
        except (ValueError, KeyError):
            continue
        total += amount * {"h": 3600.0, "m": 60.0}.get(unit_s[0].lower(), 1.0)
    return total if total > 0 else None


def _duration_display(text: str, total_seconds: float) -> str:
    """Speak the user's own wording when numeric ('90 seconds'), else humanize."""
    span_m = re.search(_DURATION_SPAN_RE, _normalize_duration_text(text), re.IGNORECASE)
    if span_m:
        span = re.sub(r"\s+", " ", span_m.group(1)).strip()
        span = re.sub(r"\s*and\s*$", "", span).strip()
        amounts = re.findall(_AMOUNT_RE, span, re.IGNORECASE)
        if amounts and all(a[0].isdigit() for a in amounts):
            return span
    return _humanize_duration(total_seconds)


def _humanize_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    parts = []
    for label, size in (("hour", 3600), ("minute", 60)):
        n, seconds = divmod(seconds, size)
        if n:
            parts.append(f"{n} {label}{'s' if n != 1 else ''}")
    if seconds:
        parts.append(f"{seconds} second{'s' if seconds != 1 else ''}")
    return " ".join(parts) if parts else "0 seconds"


def _schedule_fire(delay: float, on_fire) -> None:
    t = threading.Timer(delay, on_fire)
    t.daemon = True
    _pending_timers.append(t)
    t.start()


# ---------------------------------------------------------------------------
# Skill: timer & reminder
# ---------------------------------------------------------------------------

@skill(
    name="timer",
    patterns=[r"\b(?:set|start)\s+(?:a\s+)?timer\b"],
    description="Set a countdown timer that fires a desktop notification.",
    examples=["set a timer for 5 minutes", "start a timer for 30 seconds"],
)
def _skill_timer(query_text: str, match) -> str | None:
    delay = _parse_duration_seconds(query_text)
    if not delay or delay <= 0:
        return "Sure, but tell me how long, like set a timer for five minutes."

    def fire():
        print("\aTimer is up!", flush=True)
        _notify("FunOS timer", "Time's up!")

    _schedule_fire(delay, fire)
    return f"Timer set for {_duration_display(query_text, delay)}."


@skill(
    name="reminder",
    patterns=[r"\bremind\s+me\b"],
    description="Remind you of something after a delay.",
    examples=["remind me to stretch in 10 minutes", "remind me about tea in half an hour"],
)
def _skill_reminder(query_text: str, match) -> str | None:
    normalized = _normalize_duration_text(query_text)
    delay = _parse_duration_seconds(query_text)
    task_m = re.search(
        r"remind\s+me\s+(?:(to|about|that)\s+)?(.+?)\s+(?:in|after)\s+" + _DURATION_RE,
        normalized, re.IGNORECASE,
    )
    if not delay or delay <= 0:
        return "Okay, but tell me when, like remind me to stretch in ten minutes."
    conn = (task_m.group(1) if task_m and task_m.group(1) else "to").lower()
    task = (task_m.group(2) if task_m else "").strip(" .!?") or "your reminder"

    def fire():
        msg = f"Reminder: {task}"
        print("\a" + msg, flush=True)
        _notify("FunOS reminder", task)

    _schedule_fire(delay, fire)
    return f"Okay, I'll remind you {conn} {task} in {_duration_display(query_text, delay)}."


# ---------------------------------------------------------------------------
# Skill: weather
# ---------------------------------------------------------------------------

@skill(
    name="weather",
    patterns=[r"\bweather\b", r"\b(?:is it|raining|forecast outside)\b.*\boutside\b"],
    description="Current weather via wttr.in for a city, or your location.",
    examples=["what's the weather", "weather in Berlin"],
)
def _skill_weather(query_text: str, match) -> str | None:
    if requests is None:
        return "Sorry, I can't check the weather without the requests library."
    city_m = re.search(r"weather(?:\s+(?:in|at|for)\s+([^?!.,]+))?", query_text, re.IGNORECASE)
    raw_city = (city_m.group(1) if city_m and city_m.group(1) else "") or ""
    city = raw_city.strip().strip("'\" ") \
        or os.environ.get("FUNOS_WEATHER_LOCATION", "")
    url = f"https://wttr.in/{_urlquote(city)}?format=j1" if city else "https://wttr.in/?format=j1"
    place = city.title() if city else "your area"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "funos-skills"})
        resp.raise_for_status()
        cur = resp.json()["current_condition"][0]
        temp = int(cur.get("temp_C", 0))
        feels = int(cur.get("FeelsLikeC", temp))
        sky = cur["weatherDesc"][0]["value"].lower().strip(" .")
        humidity = cur.get("humidity")
        tail = f", humidity {humidity} percent" if humidity else ""
        return (
            f"In {place} it's {temp} degrees, feels like {feels}, "
            f"{sky}{tail}."
        )
    except requests.exceptions.Timeout:
        return "Sorry, the weather service took too long to answer."
    except Exception:
        return f"Sorry, I couldn't get the weather for {place} right now."


# ---------------------------------------------------------------------------
# Skill: screenshot
# ---------------------------------------------------------------------------

@skill(
    name="screenshot",
    patterns=[r"\bscreenshot\b"],
    description="Save a screenshot to ~/Pictures.",
    examples=["take a screenshot"],
)
def _skill_screenshot(query_text: str, match) -> str | None:
    pictures = os.path.expanduser("~/Pictures")
    try:
        os.makedirs(pictures, exist_ok=True)
    except OSError:
        pass
    path = os.path.join(pictures, f"funos_{datetime.now():%Y%m%d_%H%M%S}.png")
    for cmd in (
        ["gnome-screenshot", "-f", path],
        ["scrot", path],
        ["grim", path],
    ):
        if shutil.which(cmd[0]) is None:
            continue
        if _run(cmd, timeout=15) is not None and os.path.isfile(path):
            return f"Screenshot saved to Pictures as {os.path.basename(path)}."
    return "Sorry, no screenshot tool is available on this system."


# ---------------------------------------------------------------------------
# Skill: volume control
# ---------------------------------------------------------------------------

_SINK = "@DEFAULT_SINK@"


def _read_volume_percent() -> int | None:
    out = _run(["pactl", "get-sink-volume", _SINK], timeout=5)
    if not out:
        return None
    pcts = [int(p) for p in re.findall(r"(\d+)%", out)]
    return round(sum(pcts) / len(pcts)) if pcts else None


@skill(
    name="volume",
    patterns=[r"\bvolume\b", r"\bunmute\b", r"\bmute\b(?!\s+the\s+mike)"],
    description="Raise, lower, set, mute or unmute the default sink volume.",
    examples=["volume up", "set volume to 50 percent", "mute"],
)
def _skill_volume(query_text: str, match) -> str | None:
    q = query_text.lower()
    if shutil.which("pactl") is None:
        return "Sorry, I need pactl to control the volume."
    level = _read_volume_percent()

    if "unmute" in q:
        _run(["pactl", "set-sink-mute", _SINK, "0"], timeout=5)
        level = _read_volume_percent()
        return f"Unmuted, volume at {level} percent." if level is not None else "Unmuted."
    if re.search(r"\bmute\b(?!.*un)", q):
        _run(["pactl", "set-sink-mute", _SINK, "1"], timeout=5)
        return "Muted."
    num_m = re.search(r"(\d{1,3})\s*(?:%|percent)", q) or \
        (re.search(r"\bto\s+(\d{1,3})\s*$", q) if re.search(r"\bset\b", q) else None)
    if re.search(r"\b(?:up|raise|louder)\b", q):
        _run(["pactl", "set-sink-volume", _SINK, "+10%"], timeout=5)
    elif re.search(r"\b(?:down|lower|quieter)\b", q):
        _run(["pactl", "set-sink-volume", _SINK, "-10%"], timeout=5)
    elif re.search(r"\bmax\b", q):
        _run(["pactl", "set-sink-volume", _SINK, "100%"], timeout=5)
    elif num_m:
        target = min(max(int(num_m.group(1)), 0), 150)
        _run(["pactl", "set-sink-volume", _SINK, f"{target}%"], timeout=5)
    else:
        level = _read_volume_percent()
        return f"The volume is at {level} percent." if level is not None else "I couldn't read the volume."

    level = _read_volume_percent()
    return f"Volume now at {level} percent." if level is not None else "Done."


# ---------------------------------------------------------------------------
# Skill: media control
# ---------------------------------------------------------------------------

_MEDIA_CMDS = {
    "pause": ["play-pause"], "resume": ["play-pause"], "play-pause-toggle": ["play-pause"],
    "next": ["next"], "previous": ["previous"], "stop": ["stop"],
}


def _media(action: str) -> str:
    if shutil.which("playerctl") is None:
        return "Media control needs playerctl, which isn't installed."
    result = _run(["playerctl", *_MEDIA_CMDS[action]], timeout=5)
    verb = {"play-pause": "Toggled playback", "next": "Skipped to next track",
            "previous": "Went back a track", "stop": "Stopped"}[action]
    return verb + "." if result is not None else "Sorry, no media player responded."


@skill(
    name="media",
    patterns=[
        r"\bpause\b",
        r"\bresume\b",
        r"\b(?:next|skip)\s+(?:track|song|one)?\b|^next\b",
        r"\bprevious\b|\blast\s+track\b",
        r"^\s*play(?:\s+(?:it|music|something))?\s*(?:please)?[.!]?\s*$",
        r"\b(?:play|pause)\s+music\b",
    ],
    description="Play, pause, stop, skip tracks via playerctl.",
    examples=["play music", "pause", "next track"],
)
def _skill_media(query_text: str, match) -> str | None:
    q = query_text.lower()
    if "pause" in q:
        return _media("pause")
    if "resume" in q:
        return _media("play-pause-toggle")
    if re.search(r"\b(next|skip)\b", q):
        return _media("next")
    if "previous" in q or "last track" in q:
        return _media("previous")
    if "stop" in q:
        return _media("stop")
    return _media("play-pause-toggle")


# ---------------------------------------------------------------------------
# Skill: open app / website
# ---------------------------------------------------------------------------

_APP_ALIASES = {
    "browser": "firefox", "web browser": "firefox", "firefox": "firefox",
    "files": "nautilus", "file manager": "nautilus",
    "settings": "gnome-control-center", "calculator": "gnome-calculator",
    "terminal": "gnome-terminal", "editor": "gedit", "text editor": "gedit",
    "music": "rhythmbox",
}


@skill(
    name="open",
    patterns=[r"^\s*(?:open|launch|start)\s+(.+?)[.!]?\s*$"],
    description="Open an app by alias or a website URL via xdg-open.",
    examples=["open firefox", "open https://example.com", "launch calculator"],
)
def _skill_open(query_text: str, match) -> str | None:
    target = (match.group(1) if match else "").strip()
    if not target:
        return "What would you like me to open?"
    low = target.lower()

    looks_like_url = bool(re.match(r"^(https?://|www\.)", low)) or ("." in low and " " not in low)
    app = _APP_ALIASES.get(low)

    if app and shutil.which(app):
        try:
            subprocess.Popen([app], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return f"Opening {app.replace('-', ' ').title()}."
        except OSError:
            pass

    if looks_like_url:
        url = target if low.startswith("http") else f"https://{target}"
        try:
            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return f"Opening {target}."
        except OSError:
            return f"Sorry, I couldn't open {target}."

    if app:  # alias known but binary missing
        return f"Sorry, {low} isn't installed on this system."

    launched = subprocess.Popen(["xdg-open", target], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(0.6)
    if launched.poll() not in (0, None):
        if shutil.which("gtk-launch"):
            subprocess.Popen(["gtk-launch", low], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    nice = _APP_ALIASES.get(low, target).replace("-", " ").title()
    return f"Opening {nice}."


# ---------------------------------------------------------------------------
# Skill: battery
# ---------------------------------------------------------------------------

@skill(
    name="battery",
    patterns=[r"\bbattery\b", r"\bhow much (?:charge|battery|juice)\b"],
    description="Report battery percentage and charging state.",
    examples=["how's my battery", "battery status"],
)
def _skill_battery(query_text: str, match) -> str | None:
    bats = sorted(glob.glob("/sys/class/power_supply/BAT*/capacity"))
    if not bats:
        return "This machine doesn't seem to have a battery."
    try:
        with open(bats[0]) as fh:
            pct = int(fh.read().strip())
        status_file = os.path.join(os.path.dirname(bats[0]), "status")
        with open(status_file) as fh:
            status = fh.read().strip().lower()
    except (OSError, ValueError):
        return "Sorry, I couldn't read the battery status."
    state = {"charging": "charging", "discharging": "discharging",
             "full": "fully charged"}.get(status, status or "idle")
    return f"Battery is at {pct} percent and {state}."


# ---------------------------------------------------------------------------
# Skill: notes
# ---------------------------------------------------------------------------

_NOTES_FILE = os.path.expanduser("~/.funos_notes.md")


@skill(
    name="notes",
    patterns=[
        r"\b(?:make a note|note that|take a note|remember that)\b(.*)",
        r"\bread(?:\s+my)?\s+notes\b",
        r"^notes$",
    ],
    description="Save timestamped notes to ~/.funos_notes.md and read them back.",
    examples=["note that the meeting moved", "read my notes"],
)
def _skill_notes(query_text: str, match) -> str | None:
    q = query_text.strip().lower()
    if re.fullmatch(r"notes", q) or re.search(r"\bread\b", q):
        try:
            with open(_NOTES_FILE, encoding="utf-8") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
        except FileNotFoundError:
            return "You don't have any notes yet."
        notes = [re.sub(r"^- \[[^\]]+\]\s*", "", ln) for ln in lines][-5:]
        if not notes:
            return "Your notes are empty."
        joined = ". ".join(n.rstrip("." ) for n in notes)
        return f"Here are your last notes: {joined}."
    content = (match.group(1) if match else "").strip(" .!?")
    if not content:
        return "What should the note say?"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        with open(_NOTES_FILE, "a", encoding="utf-8") as fh:
            fh.write(f"- [{stamp}] {content}\n")
    except OSError:
        return "Sorry, I couldn't write to your notes file."
    return f"Noted: {content}."


# ---------------------------------------------------------------------------
# Skill: system status
# ---------------------------------------------------------------------------

@skill(
    name="system status",
    patterns=[r"\bsystem status\b", r"\bhow is my system\b", r"\bsystem health\b"],
    description="Compact memory, disk, load and uptime summary from /proc.",
    examples=["system status", "how is my system"],
)
def _skill_system_status(query_text: str, match) -> str | None:
    try:
        meminfo = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, val = line.split(":", 1)
                meminfo[key] = int(val.strip().split()[0])
        total = meminfo.get("MemTotal", 0)
        avail = meminfo.get("MemAvailable", total)
        mem_pct = round((total - avail) / total * 100) if total else 0
        disk_pct = round(shutil.disk_usage("/").used / shutil.disk_usage("/").total * 100)
        with open("/proc/loadavg") as fh:
            load = fh.read().split()[0]
        with open("/proc/uptime") as fh:
            up_secs = int(float(fh.read().split()[0]))
    except (OSError, ValueError, IndexError):
        return "Sorry, I couldn't read the system stats."
    days, rem = divmod(up_secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins = rem // 60
    up = (f"{days} days, " if days else "") + (f"{hours} hours, " if hours else "") \
        + f"{mins} minutes"
    return (
        f"Memory at {mem_pct} percent, root disk {disk_pct} percent full, "
        f"load average {load}, up {up}."
    )


# ---------------------------------------------------------------------------
# Skill: unit conversion
# ---------------------------------------------------------------------------

_LENGTH_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
                "in": 0.0254, "ft": 0.3048, "mi": 1609.344}
_MASS_TO_KG = {"g": 0.001, "oz": 0.028349523125, "lb": 0.45359237, "kg": 1.0}
_VOL_TO_L = {"ml": 0.001, "l": 1.0, "gal": 3.785411784}
_UNIT_CANON = {
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km",
    "kilometres": "km", "kms": "km",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "ft": "ft", "foot": "ft", "feet": "ft",
    "in": "in", "inch": "in", "inches": "in",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm",
    "centimetre": "cm", "centimetres": "cm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm",
    "kg": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg",
    "kilograms": "kg", "kgs": "kg",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "g": "g", "gram": "g", "grams": "g",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml",
    "gal": "gal", "gallon": "gal", "gallons": "gal",
    "c": "c", "celsius": "c", "centigrade": "c",
    "f": "f", "fahrenheit": "f",
}
_UNIT_DISPLAY = {
    "mm": "millimeters", "cm": "centimeters", "m": "meters", "km": "kilometers",
    "in": "inches", "ft": "feet", "mi": "miles",
    "g": "grams", "oz": "ounces", "lb": "pounds", "kg": "kilograms",
    "ml": "milliliters", "l": "liters", "gal": "gallons",
    "c": "degrees Celsius", "f": "degrees Fahrenheit",
}


def _convert_units(value: float, src: str, dst: str) -> float | None:
    s = _UNIT_CANON.get(src)
    d = _UNIT_CANON.get(dst)
    if not s or not d:
        return None
    if s in ("c", "f") or d in ("c", "f"):
        if s == d:
            return value
        if s == "c" and d == "f":
            return value * 9 / 5 + 32
        if s == "f" and d == "c":
            return (value - 32) * 5 / 9
        return None
    for table in (_LENGTH_TO_M, _MASS_TO_KG, _VOL_TO_L):
        if s in table and d in table:
            return value * table[s] / table[d]
    return None


@skill(
    name="unit_convert",
    patterns=[
        r"\bconvert\s+(-?\d+(?:\.\d+)?)\s*(?:degrees?\s+|°\s*)?([a-z]+)\s+(?:to|into|in)\s+(?:degrees?\s+|°\s*)?([a-z]+)",
        r"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s+|°\s*)?([a-z]+)\s+(?:to|into|in)\s+"
        r"(?:degrees?\s+|°\s*)?(c|f|celsius|centigrade|fahrenheit)\b",
        r"(-?\d+(?:\.\d+)?)\s*(km|mi|m|ft|cm|mm|in|kg|lb|lbs|g|oz|l|ml|gal)s?\s+(?:to|into|in)\s+(km|mi|m|ft|cm|mm|in|kg|lb|lbs|g|oz|l|ml|gal)s?\b",
    ],
    description="Convert between km/mi, m/ft, cm/in, kg/lb, Celsius/Fahrenheit, l/gal.",
    examples=["convert 10 km to miles", "30 c to f", "5 kg in lbs"],
)
def _skill_unit_convert(query_text: str, match) -> str | None:
    try:
        value = float(match.group(1))
        src_raw = match.group(2)
        dst_raw = match.group(3) or ""
    except (IndexError, ValueError):
        return "Tell me an amount to convert, like convert 10 kilometers to miles."
    src = src_raw.lower().rstrip(".")
    dst = dst_raw.lower().rstrip(".")
    result = _convert_units(value, src, dst)
    s_canon, d_canon = _UNIT_CANON.get(src), _UNIT_CANON.get(dst)
    if result is None or not s_canon or not d_canon:
        known = ", ".join(sorted(set(_UNIT_DISPLAY.values())))
        return f"Sorry, I can convert between these units only: {known}."
    if s_canon in ("c", "f"):
        shown = _fmt_number(round(result))
    else:
        shown = _fmt_number(round(result, 2))
    return (f"{_fmt_number(value)} {_UNIT_DISPLAY[s_canon]} "
            f"is about {shown} {_UNIT_DISPLAY[d_canon]}.")


# ---------------------------------------------------------------------------
# Skill: math
# ---------------------------------------------------------------------------

_MATH_NUM2 = r"(?:[\d.(]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|ninety|hundred|thousand)"
_MATH_OP_RE = r"(?:plus|minus|times|multiplied\s+by|divided\s+by|over|mod(?:ulo)?|to\s+the\s+power\s+of|x|\*|\*\*|\+|-|//|/|%|\^)"

_SAFE_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
                ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
                ast.Pow: lambda a, b: a ** b}
_SAFE_FUNCS = {"sqrt": math.sqrt, "pow": pow, "abs": abs}
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                  ast.Call, ast.Name, ast.Load, ast.Add, ast.Sub, ast.Mult,
                  ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd)


def _safe_math_eval(expr: str) -> float | None:
    """Evaluate an arithmetic expression via AST whitelist; never run code."""
    if len(expr) > 200:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS):
                return None
            if node.keywords or len(node.args) > 2:
                return None
        if isinstance(node, ast.Name) and node.id not in _SAFE_FUNCS:
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp = node.right.value if isinstance(node.right, ast.Constant) else None
            if exp is None or not isinstance(exp, (int, float)) or abs(exp) > 1000:
                return None
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
    try:
        result = eval(compile(tree, "<funos-math>", "eval"),
                      {"__builtins__": {}}, dict(_SAFE_FUNCS))  # noqa: S307 - whitelisted AST only
    except Exception:
        return None
    try:
        return float(result) if math.isfinite(float(result)) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _fmt_number(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    text = f"{v:.4f}".rstrip("0").rstrip(".")
    return text


@skill(
    name="math",
    patterns=[
        r"\b(?:calculate|compute|solve)\s+[\d(.]",
        r"\bwhat(?:'s| is)\s+[\d(.]",
        r"\bhow much is\s+[\d(.]",
        r"\b(?:square\s+root|sqrt)\s+of\s+\d",
        r"\bsqrt\b\s+\d",
        r"\b\d+\s*(?:percent|%)\s+of\s+\d",
        rf"\b\d+\s*{_MATH_OP_RE}\s*{_MATH_NUM2}",
    ],
    description="Offline arithmetic: word problems, percent-of, square roots.",
    examples=["what is 12 times 7", "calculate 15 percent of 240", "sqrt of 144"],
)
def _skill_math(query_text: str, match) -> str | None:
    q = query_text.strip().lower().rstrip("?!. ")

    pm = re.search(r"(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(\d+(?:\.\d+)?)", q)
    if pm:
        pct, whole = float(pm.group(1)), float(pm.group(2))
        res = whole * pct / 100
        return f"{pm.group(1)} percent of {pm.group(2)} is {_fmt_number(res)}."

    sm = re.search(r"(?:square\s+root|sqrt)\s*(?:of)?\s*(\d+(?:\.\d+)?)", q)
    if sm:
        res = _safe_math_eval(f"sqrt({sm.group(1)})")
        if res is None:
            return "Sorry, I couldn't take that square root."
        return f"The square root of {sm.group(1)} is {_fmt_number(res)}."

    expr = re.sub(r"^(?:hey\s+)?(?:funos[,\s]+)*(?:please\s+)?"
                  r"(?:calculate|compute|solve|what(?:'s| is)|whats|how much is)\s+",
                  "", q).strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
    for word, sym in (("multiplied by", "*"), ("divided by", "/"), ("to the power of", "**"),
                      ("modulo", "%"), ("mod", "%"), ("plus", "+"), ("minus", "-"),
                      ("times", "*"), ("over", "/")):
        expr = re.sub(rf"\b{re.escape(word)}\b", sym, expr)
    expr = expr.replace("^", "**")
    expr = re.sub(r"\s+", "", expr)
    res = _safe_math_eval(expr)
    if res is None:
        return "Sorry, that math stumped me. Try something like twelve times seven."
    spoken = re.sub(r"^(?:calculate|compute|solve|what(?:'s| is)|how much is)\s+", "",
                    query_text.strip(), flags=re.IGNORECASE).strip("?!. ")
    spoken = re.sub(r"\s+", " ", spoken).strip()
    return f"{spoken or expr} is {_fmt_number(res)}."


# ---------------------------------------------------------------------------
# Skill: define (online lookup with graceful fallback)
# ---------------------------------------------------------------------------

@skill(
    name="define",
    patterns=[r"\bdefine\s+([a-z][a-z'\-]*)", r"\bwhat\s+does\s+([a-z][a-z'\-]*)\s+mean\b"],
    description="Word definitions from dictionaryapi.dev (needs internet, 6s timeout).",
    examples=["define serendipity", "what does ephemeral mean"],
)
def _skill_define(query_text: str, match) -> str | None:
    word = next((g for g in match.groups() if g), "")
    word = re.sub(r"[^a-z'\-]", "", (word or "").lower())
    if not word:
        return "Which word should I look up?"
    if requests is None:
        return f"Sorry, I need the requests library to look up '{word}'."
    try:
        resp = requests.get(
            f"https://api.dictionaryapi.dev/api/v2/entries/en/{_urlquote(word)}",
            timeout=6, headers={"User-Agent": "funos-skills"})
        if resp.status_code == 404:
            return f"I couldn't find any definition for '{word}'."
        resp.raise_for_status()
        entry = resp.json()[0]
        pos = entry["meanings"][0].get("partOfSpeech", "")
        definition = entry["meanings"][0]["definitions"][0]["definition"].strip()
        if len(definition) > 220:
            definition = definition[:217].rsplit(" ", 1)[0] + "..."
        lead = f"{word}, {pos}: " if pos else f"{word}: "
        return lead + definition
    except requests.exceptions.Timeout:
        return f"The dictionary service timed out, so no definition for '{word}' right now."
    except Exception:
        return f"Sorry, I couldn't look up '{word}' — definitions need internet access."


# ---------------------------------------------------------------------------
# Skill: translate (via translate-shell `trans` CLI if installed)
# ---------------------------------------------------------------------------

@skill(
    name="translate",
    patterns=[r"\btranslate\s+(.+?)\s+(?:to|into)\s+([a-z ]{2,25}?)[.?!]?\s*$"],
    description="Translate text using translate-shell; needs the trans command.",
    examples=["translate hello to french",
              "(install: sudo apt install translate-shell)"],
)
def _skill_translate(query_text: str, match) -> str | None:
    text = (match.group(1) or "").strip().strip("'\"")
    lang = (match.group(2) or "").strip().lower()
    if not text or not lang:
        return "Tell me what to translate and into which language."
    trans = shutil.which("trans")
    if not trans:
        return ("Translation needs the translate-shell tool, which isn't installed. "
                "Install it with sudo apt install translate-shell, then ask again.")
    out = _run([trans, "-b", f":{lang}", text], timeout=8)
    line = next((ln.strip() for ln in (out or "").splitlines() if ln.strip()), "")
    if not line:
        return f"Sorry, translation to {lang} failed just now."
    return f"In {lang}, that's: {line}"


# ---------------------------------------------------------------------------
# Skill: clipboard (xclip -> xsel fallback)
# ---------------------------------------------------------------------------

_CLIPBOARD_COPY_CMDS = (
    ["xclip", "-selection", "clipboard"],
    ["xsel", "--clipboard", "--input"],
)
_CLIPBOARD_PASTE_CMDS = (
    ["xclip", "-selection", "clipboard", "-o"],
    ["xsel", "--clipboard", "--output"],
)


def _clipboard_copy(text: str) -> bool:
    for cmd in _CLIPBOARD_COPY_CMDS:
        if shutil.which(cmd[0]) is None:
            continue
        try:
            proc = subprocess.run(cmd, input=text, capture_output=True, text=True,
                                  timeout=5)
            if proc.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def _clipboard_paste() -> str | None:
    for cmd in _CLIPBOARD_PASTE_CMDS:
        out = _run(cmd, timeout=5)
        if out is not None:
            return out
    return None


@skill(
    name="clipboard",
    patterns=[
        r"^\s*copy\s+(?P<t1>.+?)\s+to\s+(?:the\s+)?clipboard\b[.!]?\s*$",
        r"\bcopy\s+to\s+(?:the\s+)?clipboard\b[.:]?\s*(?P<t2>.*)$",
        r"\bput\s+(?P<t3>.+?)\s+(?:on|in)\s+(?:my\s+|the\s+)?clipboard\b[.!]?\s*$",
        r"\b(?:read|paste|show|what'?s on)\s+(?:me\s+)?(?:my\s+|the\s+)?clipboard\b",
    ],
    description="Copy text to or read text from the X clipboard (xclip/xsel).",
    examples=["copy to clipboard hello world", "read my clipboard"],
)
def _skill_clipboard(query_text: str, match) -> str | None:
    groups = match.groupdict() if match else {}
    payload = groups.get("t1") or groups.get("t2") or groups.get("t3")
    if payload is not None:
        payload = payload.strip().strip("'\"")
        if not payload:
            return "What should I copy? Say: copy to clipboard, then your text."
        return ("Copied to your clipboard." if _clipboard_copy(payload)
                else "Sorry, no clipboard tool found — I need xclip or xsel.")
    content = _clipboard_paste()
    if content is None:
        return "Sorry, I couldn't read the clipboard — xclip or xsel must be installed."
    flat = re.sub(r"\s+", " ", content).strip()
    if not flat:
        return "Your clipboard is empty."
    if len(flat) > 220:
        flat = flat[:217].rsplit(" ", 1)[0] + "..."
    return f"The clipboard says: {flat}"


# ---------------------------------------------------------------------------
# Skill: wifi / public IP
# ---------------------------------------------------------------------------

@skill(
    name="wifi",
    patterns=[
        r"\bwhat'?s my (?:public )?ip\b|\bmy (?:public )?ip\b|\bpublic ip\b",
        r"\bw[- ]?ifi\b|\bwireless\b",
        r"\bam i (?:connected|online)\b",
        r"\bnetwork status\b",
    ],
    description="Wi-Fi status via nmcli plus public IP via curl ifconfig.me.",
    examples=["wifi status", "what's my ip"],
)
def _skill_wifi(query_text: str, match) -> str | None:
    q = query_text.lower()
    wants_ip = bool(re.search(r"\bip\b", q))
    wants_wifi = bool(re.search(r"\bw[- ]?ifi\b|\bwireless\b|connected|network status", q))

    parts = []
    if wants_ip:
        pub = _run(["curl", "-s", "--max-time", "4", "https://ifconfig.me"], timeout=6)
        ip = (pub or "").strip()
        if re.fullmatch(r"[\d.]{7,15}", ip):
            parts.append(f"your public IP is {ip}")
        else:
            parts.append("I couldn't fetch your public IP — you may be offline")

    if wants_wifi or not wants_ip:
        conn = _run(["nmcli", "networking", "connectivity"], timeout=6)
        online = (conn or "").strip() == "full"
        ssid = None
        wout = _run(["nmcli", "-t", "-f", "ACTIVE,SSID", "device", "wifi"], timeout=6)
        if wout:
            for line in wout.splitlines():
                if line.startswith("yes:"):
                    ssid = line.split(":", 1)[1].strip() or None
                    break
        if ssid:
            parts.append(f"wi-fi is connected to {ssid}"
                         + (" and online" if online else ""))
        elif conn is not None and not online:
            parts.append("wi-fi looks disconnected")
        else:
            parts.append("I couldn't read wi-fi status — NetworkManager may be unavailable")
    return ". ".join(parts) + "."


# ---------------------------------------------------------------------------
# Skill: processes (top CPU / memory consumers)
# ---------------------------------------------------------------------------

@skill(
    name="processes",
    patterns=[
        r"\btop\s+processes?\b",
        r"\bwhat'?s using my\s+(cpu|memory|ram)\b",
        r"\b(?:biggest|heaviest)\s+processes?\b",
    ],
    description="Summarize top 5 processes by CPU or memory from ps aux.",
    examples=["top processes", "what's using my memory"],
)
def _skill_processes(query_text: str, match) -> str | None:
    by_mem = bool(re.search(r"\bmemory\b|\bram\b", query_text.lower()))
    out = _run(["ps", "aux", "--sort=-%mem" if by_mem else "--sort=-%cpu"], timeout=6)
    if not out:
        return "Sorry, I couldn't list the running processes."
    procs = []
    for line in out.splitlines()[1:]:
        fields = line.split(None, 10)
        if len(fields) < 11:
            continue
        try:
            cpu = float(fields[2])
            mem = float(fields[3])
        except ValueError:
            continue
        name = os.path.basename(fields[10].split()[0]) if fields[10].strip() else "?"
        procs.append((name, cpu, mem))
    key = (lambda p: p[2]) if by_mem else (lambda p: p[1])
    top5 = sorted(procs, key=key, reverse=True)[:5]
    label = "memory" if by_mem else "CPU"
    listing = ", ".join(f"{name} at {(mem if by_mem else cpu):g} percent"
                        for name, cpu, mem in top5)
    return f"Top {label} users: {listing}."


# ---------------------------------------------------------------------------
# Skill: kill process (close apps by name)
# ---------------------------------------------------------------------------

_SYSTEM_PROC_NAMES = {
    "gnome-shell", "systemd", "pulseaudio", "pipewire", "pipewire-pulse",
    "pipewire-media-c", "wireplumber", "xorg", "x11", "wayland", "init",
    "dbus", "dbus-daemon", "gdm", "gdm3", "networkmanager", "snapd",
    "udevd", "systemd-journal", "systemd-logind", "polkitd", "rtkit-daemon",
    "cron", "sshd", "login", "getty", "kernel", "kthreadd",
}
_FUNOS_MARKERS = ("funos", "assistant.py", "skills.py", "voice_lib", "moonshine",
                  "kokoro", "clean_agent", "gemma_agent")
_PRONOUN_TARGETS = {"it", "that", "this", "them", "him", "her", "everything"}


def _iter_process_comms():
    for path in glob.glob("/proc/[0-9]*"):
        pid_str = os.path.basename(path)
        if not pid_str.isdigit():
            continue
        try:
            with open(os.path.join(path, "comm"), encoding="utf-8", errors="replace") as fh:
                yield int(pid_str), fh.read().strip().lower()
        except OSError:
            continue


def _proc_is_funos(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            cmdline = fh.read().decode("utf-8", errors="replace").lower()
    except OSError:
        return False
    return any(marker in cmdline for marker in _FUNOS_MARKERS)


@skill(
    name="kill_process",
    patterns=[
        r"^\s*(?:close|kill|quit|terminate|end)\s+(?:the\s+|all\s+|every\s+)*"
        r"(?:process\s+|app\s+|program\s+)?([a-z][a-z0-9 ._+-]*?)\s*[.!]?\s*$",
    ],
    description="Close a desktop app by process name; refuses system/FunOS processes.",
    examples=["close firefox", "kill chrome"],
)
def _skill_kill_process(query_text: str, match) -> str | None:
    raw = (match.group(1) if match else "").strip().lower()
    raw = re.sub(r"\b(?:please|now|thanks|thank you|processes?|apps?)\b", "", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return "Which app should I close?"
    if raw in _PRONOUN_TARGETS:
        return "Tell me the app's name, like close firefox."
    name = _APP_ALIASES.get(raw, raw).replace(" ", "-")
    display = name.replace("-", " ")
    if name in _SYSTEM_PROC_NAMES:
        return f"I won't kill {display} — that's a system process your desktop needs."

    own_pid = os.getpid()
    targets = []
    saw_funos_python = False
    for pid, comm in _iter_process_comms():
        matched = (comm == name or comm.startswith(name)
                   or (len(comm) >= 15 and name.startswith(comm[:-1])))
        if not matched:
            continue
        if comm.startswith("python"):
            if pid == own_pid or _proc_is_funos(pid):
                saw_funos_python = True
                continue
        if pid != own_pid:
            targets.append(pid)

    if not targets:
        if saw_funos_python:
            return "I won't shut myself down — that python process runs FunOS."
        return f"No running {display} process found."
    killed = 0
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
            killed += 1
        except OSError:
            continue
    if killed:
        plural = "" if killed == 1 else "es"
        return f"Closed {killed} {display} process{plural}."
    return f"Sorry, I couldn't terminate {display}."


# ---------------------------------------------------------------------------
# Skill: brightness control
# ---------------------------------------------------------------------------

_GDBUS_POWER = ["gdbus", "call", "--session", "--dest",
                "org.gnome.SettingsDaemon.Power", "--object-path",
                "/org/gnome/SettingsDaemon/Power", "--method",
                "org.gnome.SettingsDaemon.Power.Screen"]


def _brightness_current() -> int | None:
    out = _run(["brightnessctl", "info"], timeout=5)
    m = re.search(r"\((\d{1,3})%\)", out or "")
    if m:
        return int(m.group(1))
    out = _run(_GDBUS_POWER + [".GetPercentage"], timeout=5)
    m = re.search(r"(\d{1,3})", out or "")
    return int(m.group(1)) if m else None


def _brightness_set(arg: str) -> bool:
    if shutil.which("brightnessctl"):
        return _run(["brightnessctl", "-q", "set", arg], timeout=6) is not None
    if shutil.which("gdbus"):
        m = re.fullmatch(r"(\d{1,3})%", arg)
        method = ".SetPercentage " + m.group(1) if m else \
            (".StepUp" if "+" in arg else ".StepDown")
        return _run(_GDBUS_POWER + [method], timeout=6) is not None
    return False


@skill(
    name="brightness",
    patterns=[r"\bbrightness\b"],
    description="Screen brightness via brightnessctl or GNOME power daemon gdbus.",
    examples=["brightness up", "brightness down", "set brightness to 70 percent"],
)
def _skill_brightness(query_text: str, match) -> str | None:
    if shutil.which("brightnessctl") is None and shutil.which("gdbus") is None:
        return "Sorry, there's no supported brightness control on this system."
    q = query_text.lower()
    num_m = re.search(r"(\d{1,3})\s*(?:%|percent)", q)
    up = bool(re.search(r"\b(?:up|raise|brighter|max)\b", q))
    down = bool(re.search(r"\b(?:down|lower|dim)\b", q))
    if num_m and not up and not down:
        target = min(max(int(num_m.group(1)), 0), 100)
        ok = _brightness_set(f"{target}%")
    elif down:
        ok = _brightness_set("-10%")
    elif up:
        ok = _brightness_set("+10%")
    else:
        current = _brightness_current()
        return (f"Brightness is at {current} percent."
                if current is not None else "I couldn't read the current brightness.")
    if not ok:
        return "Sorry, adjusting the brightness failed."
    level = _brightness_current()
    return f"Brightness now at {level} percent." if level is not None else "Brightness adjusted."


# ---------------------------------------------------------------------------
# Skill: night light / reading mode
# ---------------------------------------------------------------------------

_NIGHTLIGHT_SCHEMA = "org.gnome.settings-daemon.plugins.color"


def _gsettings_get(schema: str, key: str) -> bool | None:
    out = _run(["gsettings", "get", schema, key], timeout=5)
    val = (out or "").strip().lower()
    if val in ("true", "false"):
        return val == "true"
    return None


def _gsettings_set(schema: str, key: str, value: bool) -> bool:
    return _run(["gsettings", "set", schema, key, "true" if value else "false"],
                timeout=5) is not None


@skill(
    name="flashlight_nightlight",
    patterns=[
        r"\bnight\s+(?:light|mode|shift)\b",
        r"\breading\s+(?:mode|light)\b",
        r"\bwarm\s+(?:screen|colors?|colours?)\b",
    ],
    description="Toggle GNOME night light (a.k.a. reading mode) via gsettings.",
    examples=["turn on night light", "disable reading mode"],
)
def _skill_nightlight(query_text: str, match) -> str | None:
    if shutil.which("gsettings") is None:
        return "Night light control needs gsettings, which isn't available here."
    q = query_text.lower()
    if re.search(r"\boff\b|\bdisable\b|\bdeactivate\b|\bstop\b", q):
        want = False
    elif re.search(r"\bon\b|\benable\b|\bactivate\b|\bstart\b", q):
        want = True
    else:
        current = _gsettings_get(_NIGHTLIGHT_SCHEMA, "night-light-enabled")
        want = not current if current is not None else True
    if _gsettings_set(_NIGHTLIGHT_SCHEMA, "night-light-enabled", want):
        state = "enabled" if want else "disabled"
        return f"Night light, also known as reading mode, is now {state}."
    return "Sorry, I couldn't change the night light setting."


# ---------------------------------------------------------------------------
# Skill: do not disturb (GNOME notification banners)
# ---------------------------------------------------------------------------

_DND_SCHEMA = "org.gnome.desktop.notifications"


@skill(
    name="do_not_disturb",
    patterns=[
        r"\bdo\s*not\s+disturb\b",
        r"\bdnd\b",
        r"\bsilence\s+(?:the\s+)?notifications?\b",
        r"\bnotifications?\s+(?:off|on|silent)\b",
    ],
    description="Toggle GNOME notification banners for do-not-disturb mode.",
    examples=["do not disturb on", "silence notifications", "do not disturb off"],
)
def _skill_do_not_disturb(query_text: str, match) -> str | None:
    if shutil.which("gsettings") is None:
        return "Do not disturb control needs gsettings, which isn't available here."
    q = query_text.lower()
    banners = bool(re.search(
        r"\boff\b|\bshow\b|\bunsilence\b|\bbanners?\s+on\b|\bnotifications?\s+(?:back\s+)?on\b", q))
    if _gsettings_set(_DND_SCHEMA, "show-banners", banners):
        return ("Do not disturb is on. Notifications are silenced." if not banners
                else "Do not disturb is off. Notifications will show again.")
    return "Sorry, I couldn't change the do-not-disturb setting."


# ---------------------------------------------------------------------------
# Skill: pretty uptime
# ---------------------------------------------------------------------------

@skill(
    name="uptime_pretty",
    patterns=[
        r"\bhow long have (?:i|i've|we)\s+been\s+up\b",
        r"\bhow long has (?:this|my|the)\s+(?:machine|computer|pc|laptop|box)?\s*been\s+(?:up|on|running)\b",
        r"\buptime\b",
    ],
    description="Human-friendly uptime with boot time (distinct from system status).",
    examples=["how long have I been up", "uptime"],
)
def _skill_uptime(query_text: str, match) -> str | None:
    try:
        with open("/proc/uptime") as fh:
            up_secs = float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return "Sorry, I couldn't read the uptime."
    human = _humanize_duration(up_secs)
    booted = datetime.now() - timedelta(seconds=int(up_secs))
    clock = booted.strftime("%I:%M %p").lstrip("0")
    day = "today" if datetime.now().date() == booted.date() else booted.strftime("%A")
    return f"You've been up {human} — booted {day} at {clock}."


# ---------------------------------------------------------------------------
# Skill: coin flip & dice rolls
# ---------------------------------------------------------------------------

@skill(
    name="coin_flip_dice",
    patterns=[
        r"\b(?:flip|toss)\s+(?:a\s+)?coins?\b",
        r"\bheads\s+or\s+tails\b",
        r"\broll\s+(?:a\s+|the\s+)?(?:dice|die)\b",
        r"\btoss\s+(?:a\s+)?(?:dice|die)\b",
        r"\broll\s+(?:a\s+)?(?:(\d{1,3})\s*)?d\s*(\d{1,4})\b",
    ],
    description="Flip a coin or roll NdM dice offline with the random module.",
    examples=["flip a coin", "roll a dice", "roll a d20", "roll 2d6"],
)
def _skill_coin_dice(query_text: str, match) -> str | None:
    q = query_text.lower()
    if re.search(r"coin|heads\s+or\s+tails", q):
        side = random.choice(("heads", "tails"))
        return f"It's {side}!"
    dm = re.search(r"roll\s+(?:a\s+)?(?:(\d{1,3})\s*)?d\s*(\d{1,4})\b", q)
    count = min(max(int(dm.group(1)), 1), 20) if dm and dm.group(1) else 1
    sides = min(max(int(dm.group(2)), 2), 1000) if dm else 6
    rolls = [random.randint(1, sides) for _ in range(count)]
    total = sum(rolls)
    die_word = f"d{sides}" if dm else "die"
    if count > 1:
        detail = " and ".join(str(r) for r in rolls[:5])
        more = f" ... plus {count - 5} more" if count > 5 else ""
        return f"Rolled {count}{die_word}: {detail}{more} — total {total}."
    return f"You rolled a {total} on a {die_word}."


# ---------------------------------------------------------------------------
# Skill: random pick
# ---------------------------------------------------------------------------

@skill(
    name="random_pick",
    patterns=[
        r"\bpick\s+(?:one\s+)?(?:from|of|between)\s+(.+)",
        r"\bchoose\s+(?:one\s+)?(?:from|between)\s+(.+)",
        r"\brandomly?\s+(?:pick|choose)\b(?:\s+(?:from|between)\s+(.+))?",
    ],
    description="Pick one option at random from a spoken list.",
    examples=["pick one from pizza, sushi, tacos", "choose between tea and coffee"],
)
def _skill_random_pick(query_text: str, match) -> str | None:
    payload = next((g for g in match.groups() if g), "") or ""
    options = [o.strip(" .!?") for o in re.split(r",|\band\b|\bor\b|/", payload)]
    options = [o for o in (re.sub(r"^(?:the\s+|either\s+|maybe\s+)", "", o).strip()
                           for o in options) if o]
    if not options:
        return "Give me some options to choose from."
    pick = random.choice(options)
    if len(options) == 1:
        return f"That's an easy one: {pick}."
    return f"Let's go with {pick}."


# ---------------------------------------------------------------------------
# Skill: password generator
# ---------------------------------------------------------------------------

_PASSWORD_ALPHABET = string.ascii_letters + string.digits + "!@#$%^&*-_=+"


@skill(
    name="password_generator",
    patterns=[
        r"\bgenerate\s+(?:me\s+)?(?:a\s+)?(?:strong\s+|secure\s+|new\s+|random\s+)*password\b",
        r"\b(?:make|create)\s+(?:me\s+)?(?:a\s+)?(?:strong\s+|secure\s+|new\s+|random\s+)*password\b",
        r"\bgive\s+me\s+a\s+(?:strong\s+|secure\s+|new\s+|random\s+)*password\b",
        r"\bpassword\s+generator\b",
    ],
    description="Generate a secure password with secrets; copies it, never speaks it.",
    examples=["generate a password", "make me a strong password 20 characters"],
)
def _skill_password(query_text: str, match) -> str | None:
    lm = re.search(r"(\d{1,3})\s*(?:chars?|characters?|long)\b", query_text.lower())
    length = min(max(int(lm.group(1)) if lm else 16, 8), 64)
    password = "".join(secrets.choice(_PASSWORD_ALPHABET) for _ in range(length))
    print(f"[FunOS] Generated password (not spoken aloud): {password}", flush=True)
    copied = _clipboard_copy(password)
    where = "and copied it to your clipboard" if copied else "printed it in the terminal"
    tail = (". I won't say it out loud — check the terminal."
            if copied else ". I won't say passwords aloud.")
    return f"I generated a {length}-character password {where}{tail}"


# ---------------------------------------------------------------------------
# Skill: internet speed estimate
# ---------------------------------------------------------------------------

@skill(
    name="speed_test",
    patterns=[
        r"\binternet\s+speed\b",
        r"\bspeed\s*test\b",
        r"\bhow fast is my internet\b",
    ],
    description="Rough download speed from a 1 MB Cloudflare fetch (needs internet).",
    examples=["internet speed", "run a speed test"],
)
def _skill_speed_test(query_text: str, match) -> str | None:
    if requests is None:
        return "Sorry, I need the requests library to run a speed test."
    start = time.monotonic()
    received = 0
    try:
        resp = requests.get(
            "https://speed.cloudflare.com/__down?bytes=1000000",
            timeout=10, stream=True, headers={"User-Agent": "funos-skills"})
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=65536):
            received += len(chunk)
    except Exception:
        return "The speed test failed — you're probably offline right now."
    elapsed = max(time.monotonic() - start, 0.05)
    mbps = received * 8 / 1e6 / elapsed
    return (f"Downloaded 1 megabyte in {elapsed:.1f} seconds, "
            f"roughly {mbps:.0f} megabits per second down.")


# ---------------------------------------------------------------------------
# Skill: news offline guard
# ---------------------------------------------------------------------------

@skill(
    name="news_offline_guard",
    patterns=[r"\bnews\b|\bheadlines\b"],
    description="Honest guard: live news needs internet; suggests opening Firefox.",
    examples=["latest news", "what's the news today"],
)
def _skill_news_guard(query_text: str, match) -> str | None:
    return ("Fetching live news requires an internet connection, and I'm built "
            "to work offline first. Say open firefox and I'll launch the browser "
            "so you can check your favorite news site.")


# ---------------------------------------------------------------------------
# Skill: time in city (zoneinfo)
# ---------------------------------------------------------------------------

_CITY_TIMEZONES = {
    "london": "Europe/London", "paris": "Europe/Paris", "berlin": "Europe/Berlin",
    "madrid": "Europe/Madrid", "rome": "Europe/Rome", "milan": "Europe/Rome",
    "amsterdam": "Europe/Amsterdam", "brussels": "Europe/Brussels",
    "vienna": "Europe/Vienna", "zurich": "Europe/Zurich", "geneva": "Europe/Zurich",
    "stockholm": "Europe/Stockholm", "oslo": "Europe/Oslo",
    "copenhagen": "Europe/Copenhagen", "helsinki": "Europe/Helsinki",
    "dublin": "Europe/Dublin", "lisbon": "Europe/Lisbon", "athens": "Europe/Athens",
    "moscow": "Europe/Moscow", "istanbul": "Europe/Istanbul",
    "kyiv": "Europe/Kyiv", "kiev": "Europe/Kyiv", "warsaw": "Europe/Warsaw",
    "prague": "Europe/Prague", "budapest": "Europe/Budapest",
    "bucharest": "Europe/Bucharest",
    "new york": "America/New_York", "nyc": "America/New_York",
    "boston": "America/New_York", "washington dc": "America/New_York",
    "toronto": "America/Toronto", "montreal": "America/Toronto",
    "chicago": "America/Chicago", "houston": "America/Chicago",
    "denver": "America/Denver", "phoenix": "America/Phoenix",
    "los angeles": "America/Los_Angeles", "san francisco": "America/Los_Angeles",
    "seattle": "America/Los_Angeles", "las vegas": "America/Los_Angeles",
    "vancouver": "America/Vancouver", "mexico city": "America/Mexico_City",
    "sao paulo": "America/Sao_Paulo", "rio de janeiro": "America/Sao_Paulo",
    "buenos aires": "America/Argentina/Buenos_Aires",
    "caracas": "America/Caracas", "bogota": "America/Bogota",
    "lima": "America/Lima", "santiago": "America/Santiago",
    "honolulu": "Pacific/Honolulu", "anchorage": "America/Anchorage",
    "cairo": "Africa/Cairo", "lagos": "Africa/Lagos", "nairobi": "Africa/Nairobi",
    "johannesburg": "Africa/Johannesburg", "cape town": "Africa/Johannesburg",
    "casablanca": "Africa/Casablanca", "tunis": "Africa/Tunis",
    "algiers": "Africa/Algiers", "accra": "Africa/Accra",
    "addis ababa": "Africa/Addis_Ababa",
    "dubai": "Asia/Dubai", "abu dhabi": "Asia/Dubai", "riyadh": "Asia/Riyadh",
    "doha": "Asia/Qatar", "tel aviv": "Asia/Jerusalem", "jerusalem": "Asia/Jerusalem",
    "tehran": "Asia/Tehran", "karachi": "Asia/Karachi", "lahore": "Asia/Karachi",
    "delhi": "Asia/Kolkata", "new delhi": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata", "bengaluru": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata", "chennai": "Asia/Kolkata",
    "dhaka": "Asia/Dhaka", "kathmandu": "Asia/Kathmandu",
    "bangkok": "Asia/Bangkok", "singapore": "Asia/Singapore",
    "hong kong": "Asia/Hong_Kong", "shanghai": "Asia/Shanghai",
    "beijing": "Asia/Shanghai", "seoul": "Asia/Seoul", "tokyo": "Asia/Tokyo",
    "taipei": "Asia/Taipei", "manila": "Asia/Manila", "jakarta": "Asia/Jakarta",
    "hanoi": "Asia/Ho_Chi_Minh", "ho chi minh city": "Asia/Ho_Chi_Minh",
    "kuala lumpur": "Asia/Kuala_Lumpur",
    "sydney": "Australia/Sydney", "melbourne": "Australia/Melbourne",
    "brisbane": "Australia/Brisbane", "perth": "Australia/Perth",
    "auckland": "Pacific/Auckland", "wellington": "Pacific/Auckland",
}

_CITY_FILLER_RE = re.compile(
    r"\s*\b(?:right now|now|please|currently|today|tonight|city|exactly|precisely)\b\s*$")


def _lookup_timezone(city_raw: str) -> str | None:
    city = _CITY_FILLER_RE.sub("", city_raw.strip().lower())
    city = re.sub(r"[^a-z ]", "", city)
    city = re.sub(r"\s+", " ", city).strip()
    if not city:
        return None
    tz_name = _CITY_TIMEZONES.get(city)
    if not tz_name and ZoneInfo is not None:
        candidate = city.replace(" ", "_").title()
        try:
            ZoneInfo(candidate)
            return candidate
        except Exception:
            return None
    return tz_name


@skill(
    name="time_in_city",
    patterns=[
        r"\btime\b[^.!?;]*?\bin\s+([a-z][a-z\s'.-]*?)\s*[!.?]?\s*$",
    ],
    description="Current time in a major city via zoneinfo; needs ' in <city>'.",
    examples=["what time is it in Tokyo", "time in Paris"],
)
def _skill_time_in_city(query_text: str, match) -> str | None:
    city_raw = next((g for g in match.groups() if g), "") or ""
    tz_name = _lookup_timezone(city_raw)
    if not tz_name:
        return (f"I don't know the timezone for '{city_raw.strip()}'. "
                "Try a major city like Tokyo, Paris or New York.")
    if ZoneInfo is None:
        return "Sorry, this Python has no zoneinfo support for world clocks."
    try:
        local_time = datetime.now(ZoneInfo(tz_name))
    except Exception:
        return f"Sorry, I couldn't resolve the timezone for {tz_name.replace('_', ' ')}."
    city_display = " ".join(w.capitalize() for w in tz_name.split("/")[-1].split("_"))
    clock = local_time.strftime("%I:%M %p").lstrip("0")
    weekday = local_time.strftime("%A")
    return f"It's {clock} in {city_display} — {weekday} there."


# ---------------------------------------------------------------------------
# Skill: local joke bank
# ---------------------------------------------------------------------------

_JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "There are only 10 kinds of people: those who understand binary and those who don't.",
    "Why did the programmer quit his job? Because he didn't get arrays.",
    "A SQL query walks into a bar, goes up to two tables and asks: may I join you?",
    "Why do Java developers wear glasses? Because they can't C sharp.",
    "How many programmers does it take to change a light bulb? None, that's a hardware problem.",
    "Exclamation mark false. It's funny because it's true.",
    "There's no place like 127.0.0.1.",
    "I'd tell you a UDP joke, but you might not get it.",
    "To understand recursion, you must first understand recursion.",
    "A byte walks into a bar and admits: parity error. The bartender nods, I thought you looked a bit off.",
    "Why did the developer go broke? He used up all his cache.",
    "Programming is like magic: spell one thing wrong and nothing works.",
    "My code doesn't have bugs. It develops random features.",
    "Ninety-nine little bugs in the code, patch one down, run it around: a hundred twenty-seven little bugs in the code.",
]
_last_joke_index = -1


@skill(
    name="joke_local",
    patterns=[
        r"\btell\s+(?:me\s+|us\s+)?(?:an?\s+|another\s+|one\s+more\s+)?joke\b",
        r"\banother\s+joke\b",
        r"\bmake\s+me\s+laugh\b",
        r"\bsay\s+something\s+funny\b",
    ],
    description="Instant offline humor from a bank of clean programmer jokes.",
    examples=["tell me a joke", "make me laugh"],
)
def _skill_joke(query_text: str, match) -> str | None:
    global _last_joke_index
    index = random.randrange(len(_JOKES))
    if len(_JOKES) > 1:
        while index == _last_joke_index:
            index = random.randrange(len(_JOKES))
    _last_joke_index = index
    return _JOKES[index]


# ---------------------------------------------------------------------------
# Skill: local quote bank
# ---------------------------------------------------------------------------

_QUOTES = [
    ("The best way to predict the future is to invent it.", "Alan Kay"),
    ("Simplicity is the ultimate sophistication.", "Leonardo da Vinci"),
    ("Whether you think you can, or you think you can't — you're right.", "Henry Ford"),
    ("The journey of a thousand miles begins with a single step.", "Lao Tzu"),
    ("Talk is cheap. Show me the code.", "Linus Torvalds"),
    ("Perfection is achieved when there is nothing left to take away.",
     "Antoine de Saint-Exupery"),
    ("Success is going from failure to failure without losing enthusiasm.",
     "Winston Churchill"),
    ("The only way to do great work is to love what you do.", "Steve Jobs"),
    ("It always seems impossible until it's done.", "Nelson Mandela"),
    ("Stay hungry, stay foolish.", "Stewart Brand"),
    ("What we know is a drop; what we don't know is an ocean.", "Isaac Newton"),
    ("An investment in knowledge pays the best interest.", "Benjamin Franklin"),
    ("First, solve the problem. Then, write the code.", "John Johnson"),
    ("Well begun is half done.", "Aristotle"),
    ("Act as if what you do makes a difference. It does.", "William James"),
]
_last_quote_index = -1


@skill(
    name="quote_local",
    patterns=[
        r"\binspire\s+me\b",
        r"\bmotivate\s+me\b",
        r"\b(?:give|tell)\s+me\s+(?:an?\s+)?(?:inspiring\s+)?quote\b",
        r"\b(?:share|say)\s+(?:an\s+)?(?:inspiring\s+|motivational\s+)?quote\b",
    ],
    description="Local bank of inspiring quotes, zero network needed.",
    examples=["inspire me", "give me a quote"],
)
def _skill_quote(query_text: str, match) -> str | None:
    global _last_quote_index
    index = random.randrange(len(_QUOTES))
    if len(_QUOTES) > 1:
        while index == _last_quote_index:
            index = random.randrange(len(_QUOTES))
    _last_quote_index = index
    text, author = _QUOTES[index]
    return f'"{text}" — {author}.'


# ---------------------------------------------------------------------------
# Skill: surprise me / shower thoughts & curious facts
# ---------------------------------------------------------------------------

_CURIOSITIES = [
    "Did you know honey never spoils? Archaeologists found 3,000-year-old honey in Egyptian tombs that is still completely edible.",
    "Fun fact: Octopuses have three hearts, nine brains, and blue blood.",
    "Shower thought: Your future self is watching you right now through memories.",
    "Cosmic perspective: There are more trees on Earth than stars in the Milky Way galaxy.",
    "Tech trivia: The first computer bug was an actual real moth found inside a Harvard Mark II computer in 1947.",
    "Mind bender: If you shuffle a deck of cards properly, the exact order has almost certainly never existed in human history.",
    "Did you know? Bananas are curved because they grow towards the sun against gravity.",
    "Fun fact: Nintendo was founded in 1889 as a handmade playing card company.",
]
_last_curiosity_idx = -1


@skill(
    name="surprise_me",
    patterns=[
        r"\bsurprise\s+me\b",
        r"\btell\s+me\s+(?:something\s+)?(?:cool|interesting|fun|curious)\b",
        r"\b(?:shower\s+thought|random\s+fact)\b",
    ],
    description="Fascinating facts, shower thoughts, and cool trivia.",
    examples=["surprise me", "tell me something interesting", "random fact"],
)
def _skill_surprise(query_text: str, match) -> str | None:
    global _last_curiosity_idx
    idx = random.randrange(len(_CURIOSITIES))
    if len(_CURIOSITIES) > 1:
        while idx == _last_curiosity_idx:
            idx = random.randrange(len(_CURIOSITIES))
    _last_curiosity_idx = idx
    return _CURIOSITIES[idx]


# ---------------------------------------------------------------------------
# CLI tester
# ---------------------------------------------------------------------------

def _print_skills_table() -> None:
    rows = list_skills()
    width = max((len(s["name"]) for s in rows), default=5) + 2
    print(f"{'SKILL':<{width}}DESCRIPTION")
    print("-" * 78)
    for s in rows:
        ex = s["examples"][0] if s["examples"] else ""
        print(f"{s['name']:<{width}}{s['description']}")
        print(f"{'':<{width}}e.g. {ex}")


_NEW_SKILL_SAMPLES = {
    "math": ["what is 12 times 7", "calculate 15 percent of 240",
             "sqrt of 144", "how much is 8 over 2"],
    "unit_convert": ["convert 10 km to miles", "30 c to f", "5 kg in lbs"],
    "define": ["define serendipity", "what does ephemeral mean"],
    "translate": ["translate hello to french", "translate good morning into german"],
    "clipboard": ["copy to clipboard remember the milk",
                  "copy remember the milk to clipboard",
                  "read my clipboard", "paste my clipboard"],
    "wifi": ["wifi status", "what's my ip", "am i connected"],
    "processes": ["top processes", "what's using my cpu", "what's using my memory"],
    "kill_process": ["close firefox", "kill chrome", "quit spotify"],
    "brightness": ["brightness up", "brightness down", "set brightness to 70 percent"],
    "flashlight_nightlight": ["turn on night light", "disable reading mode",
                              "night light off"],
    "do_not_disturb": ["do not disturb on", "silence notifications",
                       "do not disturb off"],
    "uptime_pretty": ["how long have i been up", "uptime",
                      "how long has this machine been running"],
    "coin_flip_dice": ["flip a coin", "roll a dice", "roll a d20", "roll 2d6"],
    "random_pick": ["pick one from pizza, sushi and tacos",
                    "choose between tea and coffee"],
    "password_generator": ["generate a password",
                           "make me a strong password 20 characters"],
    "speed_test": ["internet speed", "run a speed test", "how fast is my internet"],
    "news_offline_guard": ["latest news", "what's the news today", "show headlines"],
    "time_in_city": ["what time is it in Tokyo", "time in Paris",
                     "current time in new york"],
    "joke_local": ["tell me a joke", "another joke", "make me laugh"],
    "quote_local": ["inspire me", "give me a quote"],
}

_OLD_SKILL_SAMPLES = {
    "timer": ["set a timer for 5 minutes"],
    "reminder": ["remind me to stretch in 10 minutes"],
    "weather": ["weather in Berlin"],
    "screenshot": ["take a screenshot"],
    "volume": ["volume up", "set volume to 40 percent"],
    "media": ["pause", "next track"],
    "open": ["open calculator", "launch firefox"],
    "battery": ["how's my battery", "battery status"],
    "notes": ["note that milk is low", "read my notes"],
    "system status": ["system status", "how is my system"],
}

_NONMATCH_PHRASES = [
    "what time is it",
    "hello there",
    "tell me about penguins",
    "what is love",
    "how are you",
    "play some jazz",
]

_PURE_EXEC_CHECKS = [
    ("what is 12 times 7", "84"),
    ("calculate 15 percent of 240", "36"),
    ("sqrt of 144", "is 12"),
    ("what is 9 divided by 3", "is 3"),
    ("convert 10 km to miles", "6.21"),
    ("30 c to f", "86"),
    ("5 kg in lbs", "11.02"),
    ("flip a coin", None),
    ("roll 2d6", "total"),
    ("how long have i been up", "up"),
    ("tell me a joke", None),
    ("another joke", None),
    ("inspire me", None),
    ("give me a quote", None),
    ("latest news", "offline"),
    ("pick one from pizza, sushi and tacos", None),
    ("generate a strong password 20 characters", "20-character"),
    ("what time is it in tokyo", "tokyo"),
    ("time in paris", "paris"),
]


def _first_matching_skill(text: str) -> str | None:
    low = text.lower()
    for entry in _registry:
        for pat in entry["patterns"]:
            search = getattr(pat, "search", None)
            if search is not None:
                if search(text):
                    return entry["name"]
            elif all(kw in low for kw in pat):
                return entry["name"]
    return None


def _selftest() -> bool:
    failures = []
    names = {e["name"] for e in _registry}

    for name, phrases in _NEW_SKILL_SAMPLES.items():
        if name not in names:
            failures.append(f"new skill not registered: {name}")
            continue
        if len(phrases) < 2:
            failures.append(f"{name}: fewer than 2 sample phrases")
        for phrase in phrases:
            got = _first_matching_skill(phrase)
            if got != name:
                failures.append(f"{name}: {phrase!r} matched {got!r}")

    for name, phrases in _OLD_SKILL_SAMPLES.items():
        for phrase in phrases:
            got = _first_matching_skill(phrase)
            if got != name:
                failures.append(f"REGRESSION {name}: {phrase!r} matched {got!r}")

    for phrase in _NONMATCH_PHRASES:
        got = _first_matching_skill(phrase)
        if got is not None:
            failures.append(f"expected NO match: {phrase!r} hit {got!r}")
        elif match_and_run(phrase) is not None:
            failures.append(f"expected None reply: {phrase!r}")

    for phrase, needle in _PURE_EXEC_CHECKS:
        reply = match_and_run(phrase)
        if not isinstance(reply, str) or not reply.strip():
            failures.append(f"exec {phrase!r} returned {reply!r}")
        elif needle and needle not in reply.lower():
            failures.append(f"exec {phrase!r} -> {reply!r} (missing {needle!r})")

    plain_time = _first_matching_skill("what time is it")
    if plain_time is not None:
        failures.append(f"'what time is it' should fall through but hit {plain_time!r}")

    print()
    _print_skills_table()
    print()
    total = len(_registry)
    if failures:
        print(f"SELF-TEST FAILED — {len(failures)} problem(s), "
              f"{total} skills registered:")
        for item in failures:
            print("  -", item)
        return False
    print(f"SELF-TEST PASSED — {total} skills registered.")
    return True


def _handle_line(line: str) -> None:
    line = line.strip()
    if not line:
        return
    global _last_skill_name
    _last_skill_name = None
    reply = match_and_run(line)
    if reply is None:
        print("[none] no skill matched — caller would fall through to LLM")
    else:
        print(f"[{_last_skill_name}] {reply}")


def main(argv: list[str]) -> None:
    if argv[:1] in (["selftest"], ["--selftest"], ["-t"]):
        sys.exit(0 if _selftest() else 1)
    if argv[:1] == ["list"]:
        _print_skills_table()
        return
    if argv:
        _handle_line(" ".join(argv))
    else:
        print("FunOS skills tester. Type a query, 'list' for skills, Ctrl-D to quit.")
        for raw in sys.stdin:
            raw = raw.strip()
            if raw.lower() in {"quit", "exit"}:
                break
            if raw == "list":
                _print_skills_table()
                continue
            _handle_line(raw)
    for t in _pending_timers:
        if t.is_alive():
            t.join(timeout=max(0.0, t.interval))


if __name__ == "__main__":
    main(sys.argv[1:])
