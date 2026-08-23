#!/usr/bin/env python3
"""
FunOS Dictation — Top-bar icon
------------------------------
A GNOME top-bar (AppIndicator) icon that triggers speech-to-text dictation.

Run with the SYSTEM Python (it only needs GTK/AppIndicator and launches the
dictation engine as a subprocess). Click the icon (or its "Dictate now" menu
item) to start speaking; your words are typed into the focused app.
"""

import os
import sys
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRIGGER = os.path.join(BASE_DIR, "dictate.py")
PYTHON = os.path.join(BASE_DIR, "venv", "bin", "python3")


def trigger():
    try:
        subprocess.Popen([PYTHON, TRIGGER],
                         start_new_session=True,
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except Exception:
        pass


def main():
    import gi
    gi.require_version("Gtk", "3.0")
    try:
        gi.require_version("AyatanaAppIndicator3", "0.1")
        from gi.repository import AyatanaAppIndicator3 as AppIndicator
    except (ValueError, ImportError):
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator

    from gi.repository import Gtk

    indicator = AppIndicator.Indicator.new(
        "funos-dictation",
        "audio-input-microphone",
        AppIndicator.IndicatorCategory.APPLICATION_STATUS,
    )
    indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
    indicator.set_title("FunOS Dictation")

    menu = Gtk.Menu()
    item_dictate = Gtk.MenuItem(label="Dictate now")
    item_dictate.connect("activate", lambda *a: trigger())
    menu.append(item_dictate)

    item_quit = Gtk.MenuItem(label="Quit")
    item_quit.connect("activate", lambda *a: Gtk.main_quit())
    menu.append(item_quit)

    menu.show_all()
    indicator.set_menu(menu)

    # Left-click (activate) also starts dictation where the shell supports it.
    try:
        indicator.connect("activate", lambda *a: trigger())
    except Exception:
        pass

    Gtk.main()


if __name__ == "__main__":
    main()
