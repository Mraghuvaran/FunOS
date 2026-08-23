#!/usr/bin/env python3
"""
FunOS Voice Indicator client — tiny, dependency-free handle for venv code.
=====================================================================

Lets the heavy venv processes (dictationd, assistant) drive the GTK overlay
daemon in indicator.py WITHOUT importing GTK themselves:

    from indicator_ctl import VoiceIndicator as V
    V.start()            # ... plays the rising start chime
    V.partial("text")    # optional live caption while speaking
    V.stop("captured")   # falling end chime + ✓ result card
    V.stop("...", ok=False)

Every call is a silent no-op if the overlay cannot be started (headless,
no system python, overlay crashed...) — voice features remain broken-safe.
"""

import json
import os
import socket
import subprocess
import sys
import time

RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
PID_FILE = os.path.join(RUNTIME_DIR, "funos-indicator.pid")
SOCKET_PATH = os.environ.get("FUNOS_INDICATOR_SOCKET",
                             os.path.join(RUNTIME_DIR, "funos-indicator.sock"))
BASE = os.path.dirname(os.path.abspath(__file__))
DAEMON = os.path.join(BASE, "indicator.py")
_SYSTEM_PY = None
_last_partial = ("", 0.0)
_last_level_t = 0.0
_last_spawn = 0.0


def _system_python():
    global _SYSTEM_PY
    if _SYSTEM_PY is not None:
        return _SYSTEM_PY
    import shutil
    _SYSTEM_PY = shutil.which("python3") or "/usr/bin/python3"
    if not os.path.exists(_SYSTEM_PY):
        _SYSTEM_PY = ""
    return _SYSTEM_PY or None


def _daemon_healthy():
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError,
            PermissionError):
        return False


def _socket_up():
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(0.4)
        s.connect(SOCKET_PATH)
        s.close()
        return True
    except OSError:
        return False


def _spawn():
    py = _system_python()
    if not py:
        return
    try:
        log = open(os.path.join(RUNTIME_DIR, "funos-indicator.log"), "a")
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        env["GDK_BACKEND"] = "x11"
        subprocess.Popen([py, DAEMON, "daemon"], stdout=log, stderr=log,
                         start_new_session=True, env=env)
    except Exception:
        pass


def _contact(msg, timeout=None):
    """Send one JSON message to the daemon; return True on an ok reply.

    Fails fast: if the overlay can't come up (headless SSH, no X server, GTK
    missing...) we do not stall the caller — voice features always proceed.
    """
    global _last_spawn
    if not _socket_up():
        now = time.time()
        if now - _last_spawn > 5.0:          # at most one spawn per 5 s
            _spawn()
            _last_spawn = now
        # Brief wait for the socket on a cold start, then give up quietly.
        deadline = time.time() + 1.5
        while time.time() < deadline and not _socket_up():
            time.sleep(0.05)
        if not _socket_up():
            return False
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout or (12 if msg.get("cmd") == "start" else 4))
        s.connect(SOCKET_PATH)
        s.sendall((json.dumps(msg) + "\n").encode())
        data = s.recv(4096)
        s.close()
        return json.loads(data).get("ok") is True
    except Exception:
        return False


class VoiceIndicator:
    @staticmethod
    def ping():
        return _contact({"cmd": "ping"})

    @staticmethod
    def start():
        """Start the listening pill + rising chime. Blocks until the chime has
        finished (so callers can open the mic without capturing it).
        Never raises."""
        try:
            return _contact({"cmd": "start"}) is not None
        except Exception:
            return False

    @staticmethod
    def partial(text):
        """Update the live caption shown inside the pill (throttled)."""
        global _last_partial
        try:
            text = (text or "").strip()
            if not text:
                return
            now = time.time()
            if text == _last_partial[0] and now - _last_partial[1] < 0.25:
                return
            _last_partial = (text, now)
            return _contact({"cmd": "partial", "text": text})
        except Exception:
            return False

    @staticmethod
    def level(v):
        """Push a live mic level (0..1) to the reactive bars (throttled)."""
        global _last_level_t
        try:
            now = time.time()
            if now - _last_level_t < 0.07:
                return
            _last_level_t = now
            _contact({"cmd": "level", "v": max(0.0, min(1.0, float(v)))},
                     timeout=1.5)
        except Exception:
            pass

    @staticmethod
    def stop(text=None, ok=True):
        """End listening — falling chime + a short ✓/⚠ result card."""
        try:
            msg = {"cmd": "stop", "ok": bool(ok)}
            if text:
                msg["text"] = text
            return _contact(msg)
        except Exception:
            return False


if __name__ == "__main__":
    # Minimal CLI mirror (useful for debugging the overlay in isolation).
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    rest = sys.argv[2:]
    if cmd == "start":
        VoiceIndicator.start()
    elif cmd == "stop":
        VoiceIndicator.stop(" ".join(rest) or None)
    elif cmd == "ping":
        print("available =", VoiceIndicator.ping())
    elif cmd == "partial":
        VoiceIndicator.partial(" ".join(rest))
    else:
        VoiceIndicator.start()
        VoiceIndicator.partial("voice indicator client test")
        time.sleep(1.0)
        VoiceIndicator.stop("Client works")