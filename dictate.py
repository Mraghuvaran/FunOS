#!/usr/bin/env python3
"""
FunOS Dictation — Trigger
-------------------------
Press-to-dictate entry point (used by both the global hotkey and the top-bar icon).

If the dictation daemon is not running it is started first, then a SIGUSR1 is
sent to tell it to listen + transcribe + type into the focused app.
"""

import os
import sys
import signal
import subprocess

RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
PID_FILE = os.path.join(RUNTIME_DIR, "funos-dictate.pid")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DAEMON = os.path.join(BASE_DIR, "dictationd.py")
PYTHON = os.path.join(BASE_DIR, "venv", "bin", "python3")


def daemon_running():
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        return pid
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return None


def start_daemon():
    env = dict(os.environ)
    env.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")
    log = open(os.path.join(RUNTIME_DIR, "funos-dictate.log"), "a")
    subprocess.Popen([PYTHON, DAEMON], env=env, stdout=log, stderr=log,
                     start_new_session=True)
    import time
    for _ in range(50):  # wait up to ~5s for the model to load
        pid = daemon_running()
        if pid:
            return pid
        time.sleep(0.1)
    return daemon_running()


def main():
    pid = daemon_running()
    if not pid:
        pid = start_daemon()
    if not pid:
        subprocess.run(["notify-send", "-a", "FunOS Dictation",
                        "❌ Dictation failed to start", ""])
        sys.exit(1)
    os.kill(pid, signal.SIGUSR1)


if __name__ == "__main__":
    main()
