#!/usr/bin/env python3
"""
FunOS Voice Indicator — tiny on-screen listening pill with chimes.
=================================================================

A small, always-on-top, click-through GTK3/X11 overlay that lets you *see*
(and hear) the voice assistant while it is listening, right where you are
working:

    ╭──────────────────────────────╮
    │  (●)  Listening…             │     ← pulsing ring around the mic
    ╰──────────────────────────────╯     → live captions appear in-line

- A two-note rising chime plays the moment listening starts.
- A falling chime (plus a short ✓ result-card) plays when it ends.
- Live partial transcripts are shown in the pill while you speak.
- Follows the mouse, or sits bottom-center (env FUNOS_INDICATOR_POS).

It is a long-lived daemon so the GTK window only ever caches once; the
heavy venv processes talk to it over a tiny JSON-unix-socket:

    {"cmd":"start"}
    {"cmd":"partial","text":"..."}
    {"cmd":"stop","text":"..."}        (text empty → neutral)
    {"cmd":"stop","ok":false,"text":"..."}

Runs under the SYSTEM python (needs only Gtk3 + X11). The dictation daemon /
assistant auto-spawn it via indicator_ctl.ensure().

Manual usage:
    python3 indicator.py daemon            # start the overlay daemon
    python3 indicator.py start             # one-shot: start listening state
    python3 indicator.py stop "hello"      # one-shot: end + result card
    python3 indicator.py test              # 2.5s self-demo (pill + chimes)
"""

import glob
import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import wave

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ── Must be set before GTK introspection loads ──────────────────────────────
os.environ.setdefault("DISPLAY", ":0")          # XWayland display
os.environ["GDK_BACKEND"] = "x11"                # force X11 (stable overlay)

# The dictation daemon runs under systemd --user, which does NOT inherit the
# graphical session's XAUTHORITY. On Wayland, XWayland (:0) requires its
# per-session cookie, so GTK would otherwise fail with
# "Authorization required, but no authorization protocol specified".
if not os.environ.get("XAUTHORITY"):
    _candidates = [
        os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid()),
                     ".mutter-Xwaylandauth.*"),
        os.path.expanduser("~/.Xauthority"),
    ]
    for _pat in _candidates:
        _hits = sorted(glob.glob(_pat))
        if _hits:
            os.environ["XAUTHORITY"] = _hits[0]
            break

RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
PID_FILE = os.path.join(RUNTIME_DIR, "funos-indicator.pid")
SOCKET_PATH = os.environ.get("FUNOS_INDICATOR_SOCKET",
                             os.path.join(RUNTIME_DIR, "funos-indicator.sock"))

# FunOS palette (matches index.html)
COLOR_BG       = (0.04, 0.055, 0.09)   # #0a0e17
COLOR_BORDER   = (0.39, 0.40, 0.95)    # #6366f1-ish
COLOR_TEXT      = (0.906, 0.918, 0.965)
COLOR_MUTED     = (0.647, 0.706, 0.988)
COLOR_OK        = (0.204, 0.827, 0.600)
COLOR_WARN      = (0.984, 0.749, 0.141)
ACCENT2         = (0.659, 0.333, 0.969)   # #a855f7 violet

PILL_HEIGHT = 54
PILL_MARGIN_ICON = 60          # left icon area
BAR_COUNT = 5                  # live voice-level bars
BAR_ZONE = 60
RADIAL_N = 26                  # spokes in the orb's radial waveform crown
ORB_R = 11.5                   # voice-orb base radius
PILL_MIN_WIDTH  = 144
PILL_MAX_WIDTH  = 144
FONT_FAMILY = "sans"
FONT_SIZE = 15


def log(*a):
    try:
        print("[indicator]", *a, flush=True)
    except Exception:
        pass


try:
    import gi as _gi_mod
    _gi_mod.require_version("cairo", "1.0")
    from gi.repository import cairo as _gcairo  # noqa: E402
except Exception:
    _gcairo = None


def _linear_grad(x0, y0, x1, y1, c0, c1):
    """cairo linear RGBA gradient; None when cairo bindings unavailable."""
    if _gcairo is None:
        return None
    try:
        g = _gcairo.LinearGradient(x0, y0, x1, y1)
        g.add_color_stop_rgba(0, *c0)
        g.add_color_stop_rgba(1, *c1)
        return g
    except Exception:
        return None


def _radial_grad(cx0, cy0, r0, cx1, cy1, r1, c0, c1):
    """cairo radial RGBA gradient (0 stops at inner, 1 at outer); None when
    cairo bindings are unavailable. Hand-rolled so the reliable `<c0>`/`<c1>`
    breathing colours stay identical to `_linear_grad`."""
    if _gcairo is None:
        return None
    try:
        g = _gcairo.RadialGradient(cx0, cy0, r0, cx1, cy1, r1)
        g.add_color_stop_rgba(0, *c0)
        g.add_color_stop_rgba(1, *c1)
        return g
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════
# CHIME SYNTHES — "glass droplet" cues: pitch-sweep pluck + sparkle + echo
# ═══════════════════════════════════════════════════════════════════════════
def _render_chime(path, kind, sr=22050):
    """Compose an innovative listening cue.

    start : upward glass-droplet sweep -> two rising sparkles -> echo trail
    end   : mirrored downward droplet  -> warm resolving dyad   -> echo trail

    Everything is synthesized on the fly (no assets), soft levels, zero clip.
    """
    if kind == "start":
        events = [
            dict(t0=0.000, dur=0.095, f0=470, f1=1120, vol=0.46, decay=15),
            dict(t0=0.115, dur=0.24, f0=880.00,      vol=0.24, decay=10),
            dict(t0=0.210, dur=0.30, f0=1174.66,     vol=0.18, decay=8),
        ]
    else:
        events = [
            dict(t0=0.000, dur=0.105, f0=1120, f1=500, vol=0.46, decay=15),
            dict(t0=0.130, dur=0.28, f0=880.00,       vol=0.22, decay=10),
            dict(t0=0.225, dur=0.32, f0=587.33,       vol=0.18, decay=8),
        ]

    total = max(e["t0"] + e["dur"] for e in events) + 0.42  # echo tail room
    n = int(sr * total)
    mix = [0.0] * n

    for e in events:
        f0, f1 = e["f0"], e.get("f1", e["f0"])
        n_e = int(sr * e["dur"])
        start_i = int(e["t0"] * sr)
        phase = 0.0
        for i in range(n_e):
            t = i / sr
            env = min(1.0, t / 0.006) * math.exp(-t * e["decay"])
            f_cur = f0 + (f1 - f0) * (i / max(1, n_e - 1))
            phase += 2.0 * math.pi * f_cur / sr
            s = math.sin(phase) + 0.12 * math.sin(2.0 * phase)
            idx = start_i + i
            if idx < n:
                mix[idx] += e["vol"] * env * s

    # soft feedback echo — makes the cue feel spacious and premium
    d1, d2 = int(0.155 * sr), int(0.31 * sr)
    out = mix[:]
    for i in range(n):
        if i + d1 < n:
            out[i + d1] += mix[i] * 0.30
        if i + d2 < n:
            out[i + d2] += mix[i] * 0.12

    # gentle normalization (target peak ~0.5, never clips)
    peak = max(abs(x) for x in out) or 1.0
    gain = min(1.0, 0.5 / peak)
    buf = bytearray()
    for x in out:
        buf += struct.pack("<h", int(max(-1.0, min(1.0, x * gain)) * 32767))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


def _chime_path(kind):
    tmp = tempfile.gettempdir()
    path = os.path.join(tmp, f"funos_chime4_{kind}.wav")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        try:
            _render_chime(path, kind)
        except Exception as e:
            log("chime synth failed:", e)
    return path if os.path.exists(path) else None


def play_chime(kind):
    path = _chime_path(kind)
    if not path:
        return
    for cmd in (["paplay", path], ["aplay", "-q", path]):
        try:
            subprocess.run(cmd, timeout=4,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            return
        except Exception:
            continue


# ═══════════════════════════════════════════════════════════════════════════
# GTK OVERLAY
# ═══════════════════════════════════════════════════════════════════════════
def _import_gtk():
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("PangoCairo", "1.0")
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import Gtk, Gdk, GLib, Pango, PangoCairo, GdkPixbuf  # noqa: F401
    return gi, Gtk, Gdk, GLib, Pango, PangoCairo, GdkPixbuf


class IndicatorApp:
    def __init__(self):
        _, self.Gtk, self.Gdk, self.GLib, self.Pango, self.PangoCairo, \
            self.GdkPixbuf = _import_gtk()
        self.state = "idle"          # idle | listening | ok | warn
        self.caption = ""
        self._pulse_t0 = time.monotonic()
        self._hide_timer_id = None
        self._click_through = False
        self._shutdown = False
        self._chime_done = threading.Event()
        self._sock = None
        self._backdrop = None        # frosted-glass snapshot of what's behind
        self._level_target = 0.0     # live mic level (0..1), see on_level()
        self._level_smooth = 0.0
        self._bars = [0.0] * BAR_COUNT
        self._bar_tick = 0
        self._scroll_cur = 0.0    # eased caption scroll offset (long captions)
        self._scroll_tgt = 0.0

        win = self.Gtk.Window(type=self.Gtk.WindowType.TOPLEVEL)
        win.set_decorated(False)
        win.set_title("FunOS Voice Indicator")
        win.set_skip_taskbar_hint(True)
        win.set_skip_pager_hint(True)
        win.set_keep_above(True)
        win.set_accept_focus(False)
        try:
            win.set_focus_on_map(False)
        except Exception:
            pass
        # DOCK hint → treated as an overlay surface by Mutter; keeps it out
        # of the task list and above normal windows where possible.
        try:
            win.set_type_hint(self.Gdk.WindowTypeHint.DOCK)
        except Exception:
            pass
        screen = win.get_screen()
        visual = screen.get_rgba_visual() or screen.get_system_visual()
        win.set_visual(visual)
        win.set_app_paintable(True)
        win.set_default_size(PILL_MIN_WIDTH, PILL_HEIGHT)
        win.set_size_request(PILL_MIN_WIDTH, PILL_HEIGHT)
        win.set_position(self.Gtk.WindowPosition.NONE)
        win.connect("draw", self._draw)
        win.connect("map", self._on_map)
        win.connect("delete-event", lambda *a: (self._quit(), True))
        self.win = win

        # Pulse / redraw loop while visible.
        self.GLib.timeout_add(33, self._tick)

    # ── internal helpers ────────────────────────────────────────────────────
    def _tick(self):
        if self.win.get_visible() and self.state == "listening":
            # ease the smoothed level toward the latest mic sample, and push
            # a snapshot into the bar history a couple of times per second
            self._level_smooth += (self._level_target -
                                   self._level_smooth) * 0.45
            self._bar_tick += 1
            if self._bar_tick % 2 == 0:
                self._bars.insert(0, min(1.0, self._level_smooth *
                                         (0.85 + 0.3 * (self._bar_tick % 4 == 0))))
                self._bars = self._bars[:BAR_COUNT]
            self.win.queue_draw()
        return True

    def _on_map(self, *a):
        self.GLib.timeout_add(60, self._apply_click_through)
        return False

    def _set_caption(self, text, max_chars=None):
        text = (text or "").strip()
        # Live captions keep more text so they can auto-scroll; result cards
        # stay short and tidy.
        if max_chars is None:
            max_chars = 240 if self.state == "listening" else 78
        if len(text) > max_chars:
            text = text[: max_chars - 1].rstrip() + "…"
        self.caption = text
        self._scroll_cur = 0.0     # restart the flow from the newest beginning
        self._scroll_tgt = 0.0
        self._resize_window()
        self.win.queue_draw()

    def _measure(self, text):
        layout = self.win.create_pango_layout(text or "")
        fd = self.Pango.FontDescription(f"{FONT_FAMILY} {FONT_SIZE}")
        fd.set_weight(self.Pango.Weight.SEMIBOLD)
        layout.set_font_description(fd)
        return layout.get_pixel_size()

    def _resize_window(self):
        self.win.resize(PILL_MIN_WIDTH, PILL_HEIGHT)

    def _compute_position(self):
        screen = self.win.get_screen()
        mode = os.environ.get("FUNOS_INDICATOR_POS", "follow")
        width = self.win.get_size()[0] or PILL_MIN_WIDTH
        height = PILL_HEIGHT

        px = py = None
        try:
            _, px, py, _ = self.Gdk.Display.get_default().get_pointer()
        except Exception:
            pass

        if px is None:
            mon = screen.get_monitor_geometry(0)
            x = mon.x + (mon.width - width) // 2
            y = mon.y + int(mon.height * 0.82) - height
            return int(x), int(y)

        if mode == "top":
            mon = screen.get_monitor_at_point(px, py)
            mg = screen.get_monitor_geometry(mon)
            return int(mg.x + (mg.width - width) // 2), int(mg.y + 56)

        if mode == "center":
            mon = screen.get_monitor_at_point(px, py)
            mg = screen.get_monitor_geometry(mon)
            return int(mg.x + (mg.width - width) // 2), \
                int(mg.y + int(mg.height * 0.82) - height)

        # follow — snug under the pointer, flipped above if it would clip.
        mon = screen.get_monitor_at_point(px, py)
        mg = screen.get_monitor_geometry(mon)
        x = px - width // 2
        x = max(mg.x + 10, min(mg.x + mg.width - width - 10, x))
        y = py + 26
        if y + height > mg.y + mg.height - 14:
            y = py - height - 26
        y = max(mg.y + 10, y)
        return int(x), int(y)

    def _capture_backdrop(self, x, y, w, h):
        """Snapshot what is behind the pill (while we're still hidden) and
        pre-blur it — real frosted glass. Falls back silently to a tint."""
        self._backdrop = None
        try:
            root = self.Gdk.get_default_root_window()
            rw = root.get_width()
            rh = root.get_height()
            x = max(0, min(int(x), rw - 2))
            y = max(0, min(int(y), rh - 2))
            w = max(2, min(int(w), rw - x))
            h = max(2, min(int(h), rh - y))
            pb = self.Gdk.pixbuf_get_from_window(root, x, y, w, h)
            if pb is None:
                return
            # cheap gaussian-ish blur: shrink hard, then grow back
            sw = max(1, w // 16)
            sh = max(1, h // 16)
            small = pb.scale_simple(sw, sh,
                                    self.GdkPixbuf.InterpType.BILINEAR)
            blurred = small.scale_simple(w, h,
                                         self.GdkPixbuf.InterpType.BILINEAR)
            self._backdrop = self.Gdk.cairo_surface_create_from_pixbuf(
                blurred, 1, None)
        except Exception:
            self._backdrop = None

    def _show(self):
        x, y = self._compute_position()
        self.win.move(x, y)
        # Flush the move while still hidden so the snapshot excludes us,
        # then grab the frosted backdrop and finally map the window.
        try:
            self.Gdk.Display.get_default().flush()
        except Exception:
            pass
        self._capture_backdrop(x, y,
                               self.win.get_size()[0] or PILL_MIN_WIDTH,
                               PILL_HEIGHT)
        self.win.show()
        self.win.queue_draw()

    def _apply_click_through(self):
        """Empty the X input shape so clicks fall through to the app beneath
        (otherwise the pill would swallow mouse events over your workspace).

        Uses the raw X11 Display* from libX11 — independent of GDK, which
        hides the pointer behind a boxed gi type on this stack.
        """
        try:
            import ctypes
            from gi.repository import GdkX11
            x11 = ctypes.CDLL("libX11.so.6")
            xext = ctypes.CDLL("libXext.so.6")
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XOpenDisplay.restype = ctypes.c_void_p
            dpy = x11.XOpenDisplay(
                os.environ.get("DISPLAY", ":0").encode())
            if not dpy:
                raise RuntimeError("XOpenDisplay failed")
            xid = self.win.get_window().get_xid()
            xext.XShapeCombineRectangles.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            xext.XShapeCombineRectangles(
                dpy, xid,
                2,  # ShapeInput
                0, 0, None, 0, 0, 1)
            x11.XFlush.argtypes = [ctypes.c_void_p]
            x11.XFlush(dpy)
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            x11.XCloseDisplay(dpy)
            self._click_through = True
        except Exception as e:
            log("click-through unavailable:", e)

    def _schedule_hide(self, delay=2.2):
        if self._hide_timer_id is not None:
            self.GLib.source_remove(self._hide_timer_id)
        self._hide_timer_id = self.GLib.timeout_add(
            int(delay * 1000), lambda: (self._hide(), False) or False)

    def _hide(self):
        self._hide_timer_id = None
        try:
            self.win.hide()
        except Exception:
            pass
# ── message handlers (called on the GTK main thread) ───────────────────
    def on_start(self):
        self._chime_done.clear()
        self.state = "listening"
        self.caption = ""
        self._pulse_t0 = time.monotonic()
        self._resize_window()
        self._show()
        threading.Thread(target=self._play_chime_thread,
                         args=("start",), daemon=True).start()

    def _play_chime_thread(self, kind):
        try:
            play_chime(kind)
        finally:
            self._chime_done.set()

    def on_partial(self, text):
        if self.state != "listening":
            return
        self._set_caption(text)

    def on_level(self, v):
        """Live mic RMS level (0..1) — drives the reactive bars."""
        if self.state == "listening":
            self._level_target = max(0.0, min(1.0, v))

    def on_stop(self, text, ok=True):
        if self.state == "listening" and self._chime_done.is_set():
            self._chime_done.clear()
            threading.Thread(target=self._play_chime_thread,
                             args=("end",), daemon=True).start()
        self.state = "ok" if ok else "warn"
        self._set_caption(text or "")
        self._schedule_hide(0.4 if (not text or ok) else 0.8)

    # ── drawing ─────────────────────────────────────────────────────────────
    def _rrect(self, cr, x, y, w, h, r):
        cr.new_sub_path()
        cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        cr.arc(x + r, y + r, r, math.pi, math.pi * 1.5)
        cr.close_path()

    def _draw_icon(self, cr, cx, cy):
        if self.state == "listening":
            self._draw_living_orb(cr, cx, cy)
        elif self.state == "ok":
            cr.set_source_rgba(COLOR_OK[0], COLOR_OK[1], COLOR_OK[2], 0.95)
            cr.set_line_width(3.4)
            cr.set_line_cap(1)  # CAIRO_LINE_CAP_ROUND
            cr.move_to(cx - 7, cy - 1)
            cr.line_to(cx - 2.5, cy + 4.5)
            cr.line_to(cx + 8, cy - 6.5)
            cr.stroke()
        else:  # warn
            cr.set_source_rgba(COLOR_WARN[0], COLOR_WARN[1], COLOR_WARN[2], 0.95)
            cr.move_to(cx, cy - 8)
            cr.line_to(cx + 5.4, cy + 4.5)
            cr.line_to(cx - 5.4, cy + 4.5)
            cr.close_path()
            cr.fill()
            cr.set_source_rgba(COLOR_BG[0], COLOR_BG[1], COLOR_BG[2], 0.95)
            cr.set_line_width(1.6)
            cr.move_to(cx, cy - 2.6)
            cr.line_to(cx, cy + 1.6)
            cr.stroke()

    # ── living voice orb ────────────────────────────────────────────────────
    def _blob_path(self, cr, cx, cy, R, now, deform):
        """Trace an organic liquid-metal blob path with two moiré ripple
        harmonics on top of the base radius. Returns the point list so the
        caller can re-stroke/fill the identical shape (specular highlight)."""
        n = 48
        pts = []
        for i in range(n):
            a = i * 2.0 * math.pi / n
            r = R * (
                1.0
                + deform * 0.16 * math.sin(2.0 * a + now * 2.4)
                + deform * 0.09 * math.sin(3.0 * a - now * 2.1)
            )
            r = max(2.0, r)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        cr.new_path()
        for k, (px, py) in enumerate(pts):
            if k == 0:
                cr.move_to(px, py)
            else:
                cr.line_to(px, py)
        cr.close_path()
        return pts

    def _lerp(self, a, b, t):
        return (a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t)

    def _draw_living_orb(self, cr, cx, cy):
        now = time.monotonic() - self._pulse_t0
        # level captures voice; while idle the orb still gently breathes
        lvl = self._level_smooth if self.win.get_visible() else 0.0
        lvl = max(0.0, min(1.0, lvl))
        breath = 0.80 + 0.20 * math.sin(now * 2.1)
        # deformation swells with your voice (loud = less round)
        deform = 0.08 + 0.55 * lvl + 0.10 * (0.5 + 0.5 * math.sin(now * 1.3))
        R = ORB_R * breath * (1.0 + lvl * 0.16)

        # ── drifting aurora halo behind the orb ─────────────────────────────
        for col, rr, base in (
            (ACCENT2, ORB_R * 3.6, 0.10),
            (COLOR_BORDER, ORB_R * 2.3, 0.15),
        ):
            dr = (2.0 + lvl * 4.0 + 2.0 * math.sin(now * 0.7))
            grad = _radial_grad(
                cx, cy, 0.0,
                cx + dr, cy + dr * 0.4, rr * (0.85 + lvl * 0.4),
                (col[0], col[1], col[2], base + 0.35 * lvl),
                (col[0], col[1], col[2], 0.0))
            if grad is not None:
                cr.save()
                cr.set_source(grad)
                cr.paint()
                cr.restore()

        # ── rotating radial waveform crown (aurora spokes) ───────────────────
        rot = now * 1.4
        for i in range(RADIAL_N):
            a = i + rot + 2.0 * math.pi / RADIAL_N
            jitter = 2.2 * math.sin(a * 3.0 + now * 8.0)
            ext = 4.0 + 8.0 * lvl + jitter * (0.35 + 0.65 * lvl)
            x0 = cx + math.cos(a) * (R + 3.2)
            y0 = cy + math.sin(a) * (R + 3.2)
            # clamp the crown inside the pill so the spokes never get shorn
            tip = min(R + 3.2 + ext, 23.5)
            x1 = cx + math.cos(a) * tip
            y1 = cy + math.sin(a) * tip
            tint = self._lerp(COLOR_BORDER, ACCENT2,
                               0.5 + 0.5 * math.sin(a))
            cr.set_source_rgba(
                tint[0], tint[1], tint[2],
                0.30 + 0.55 * lvl + 0.05 * math.sin(now * 6.0 + i))
            cr.set_line_width(1.5)
            cr.move_to(x0, y0)
            cr.line_to(x1, y1)
            cr.stroke()

        # ── liquid-metal blob body ───────────────────────────────────────────
        pts = self._blob_path(cr, cx, cy, R, now, deform)
        # core glow: icy light centre falling to indigo → violet rim
        maxr = max(math.hypot(px - cx, py - cy) for px, py in pts) or 1.0
        g = _radial_grad(cx, cy, 0.0, cx, cy, maxr,
                         (0.86, 0.90, 1.0, 0.98),
                         (*ACCENT2, 0.98))
        if g is not None:
            cr.set_source(g)
        else:
            cr.set_source_rgba(*ACCENT2, 0.98)
        cr.fill_preserve()

        # specular highlight — soft white droplet caught on the upper-left,
        # clipped to the exact blob silhouette so it reads as convex liquid
        hl = _radial_grad(
            cx - maxr * 0.34, cy - maxr * 0.42, 0.0,
            cx - maxr * 0.34, cy - maxr * 0.42, maxr * 0.62,
            (0.95, 0.97, 1.0, 0.55), (0.80, 0.86, 1.0, 0.0))
        if hl is not None:
            cr.save()
            cr.set_source(hl)
            cr.fill()
            cr.restore()

    def _draw(self, win, cr):
        alloc = win.get_allocation()
        W, H = alloc.width, alloc.height
        breathe = 0.75 + 0.25 * math.sin(
            (time.monotonic() - self._pulse_t0) * 3.4)

        if self.state == "listening":
            accent = COLOR_BORDER
            glow_a = 0.16 + 0.10 * breathe
        elif self.state == "ok":
            accent, glow_a = COLOR_OK, 0.20
        else:
            accent, glow_a = COLOR_WARN, 0.20

        # ── outer glow: layered accent halo, breathes while listening ──────
        for g, a in ((14, 0.05), (8, 0.09), (4, 0.15)):
            cr.save()
            cr.set_source_rgba(accent[0], accent[1], accent[2],
                               min(1.0, a * glow_a / 0.2))
            cr.set_line_width(g * 2)
            self._rrect(cr, g / 2, g / 2, W - g, H - g, H / 2)
            cr.stroke()
            cr.restore()

        # ── soft drop shadow ────────────────────────────────────────────────
        for dy, a in ((5, 0.10), (3, 0.07)):
            cr.save()
            cr.set_source_rgba(0, 0, 0, a)
            self._rrect(cr, 1.0, dy, W - 2.0, H - 2.0, H / 2)
            cr.fill()
            cr.restore()

        # ── frosted-glass body ──────────────────────────────────────────────
        cr.save()
        self._rrect(cr, 0.75, 0.75, W - 1.5, H - 1.5, H / 2)
        cr.clip()
        if self._backdrop is not None:
            # real blurred snapshot of whatever is behind the pill
            cr.set_source_surface(self._backdrop, 0, 0)
            cr.paint()
        tint = _linear_grad(0, 0, 0, H,
                            COLOR_BG + (0.66,), COLOR_BG + (0.86,))
        if tint is not None:
            cr.set_source(tint)
        else:
            cr.set_source_rgba(COLOR_BG[0], COLOR_BG[1], COLOR_BG[2], 0.78)
        cr.paint()
        sheen = _linear_grad(0, 0, 0, H * 0.62,
                             (1, 1, 1, 0.13), (1, 1, 1, 0.0))
        if sheen is not None:
            cr.set_source(sheen)
            cr.paint()
        cr.restore()

        # ── futuristic motion (listening only) ──────────────────────────────
        if self.state == "listening":
            now = time.monotonic() - self._pulse_t0
            # shimmer: a diagonal band of light sweeping across the glass
            ph = (now % 2.8) / 2.8
            bx = -W * 0.35 + ph * W * 1.7
            cr.save()
            self._rrect(cr, 1, 1, W - 2, H - 2, H / 2)
            cr.clip()
            cr.set_source_rgba(1, 1, 1, 0.06)
            cr.move_to(bx, 0)
            cr.line_to(bx + 34, 0)
            cr.line_to(bx + 34 - H * 0.7, H)
            cr.line_to(bx - H * 0.7, H)
            cr.close_path()
            cr.fill()
            cr.restore()
            # orbiting "electron" light with a fading trail
            oph = (now % 2.2) / 2.2
            rxo, ryo = W / 2 - 8.0, H / 2 - 8.0
            for k, a in ((0.0, 0.95), (0.05, 0.45), (0.10, 0.20)):
                th = (oph - k) * 2 * math.pi
                x = W / 2 + rxo * math.cos(th)
                y = H / 2 + ryo * math.sin(th)
                cr.save()
                cr.set_source_rgba(ACCENT2[0], ACCENT2[1], ACCENT2[2], a)
                cr.arc(x, y, 2.6 - k * 4, 0, 2 * math.pi)
                cr.fill()
                cr.restore()

        # ── border: animated indigo→violet gradient edge ────────────────────
        ea = 0.85 if self.state == "listening" else 0.45
        edge = _linear_grad(0, 0, W, 0,
                            COLOR_BORDER + (ea,), ACCENT2 + (ea,))
        cr.save()
        if edge is not None:
            cr.set_source(edge)
        else:
            cr.set_source_rgba(accent[0], accent[1], accent[2], ea)
        cr.set_line_width(1.4)
        self._rrect(cr, 0.7, 0.7, W - 1.4, H - 1.4, H / 2)
        cr.stroke()
        cr.set_source_rgba(1, 1, 1, 0.10)
        cr.set_line_width(1.0)
        self._rrect(cr, 1.8, 1.8, W - 3.6, H - 3.6, H / 2 - 1.2)
        cr.stroke()
        cr.restore()

        # divider
        cr.set_source_rgba(1, 1, 1, 0.08)
        cr.set_line_width(1.0)
        cr.move_to(58, 12)
        cr.line_to(58, H - 12)
        cr.stroke()

        cx = 32
        cy = H / 2.0
        self._draw_icon(cr, cx, cy)

        # ── live voice-level bars (audio-reactive) ──────────────────────────
        bar_w = 4.0
        gap = 7.0
        bx0 = 70
        for i, bv in enumerate(self._bars):
            h = 5.0 + min(1.0, bv) * 22.0 if self.state == "listening" else 5.0
            x = bx0 + i * (bar_w + gap)
            y = H / 2.0 - h / 2.0
            # gradient indigo→violet left-to-right, brighter when louder
            mixr = i / max(1, BAR_COUNT - 1)
            cr.set_source_rgba(COLOR_BORDER[0] * (1 - mixr) +
                               ACCENT2[0] * mixr,
                               COLOR_BORDER[1] * (1 - mixr) +
                               ACCENT2[1] * mixr,
                               COLOR_BORDER[2] * (1 - mixr) +
                               ACCENT2[2] * mixr,
                               (0.45 + 0.5 * min(1.0, bv)) if self.state == "listening" else 0.25)
            self._rrect(cr, x, y, bar_w, h, bar_w / 2)
            cr.fill()
# ── socket server ───────────────────────────────────────────────────────
    def _server_loop(self):
        try:
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                os.unlink(SOCKET_PATH)
            except OSError:
                pass
            self._sock.bind(SOCKET_PATH)
            self._sock.listen(4)
            self._sock.settimeout(0.5)
            log("ready on", SOCKET_PATH)
        except Exception as e:
            log("socket bind failed:", e)
            return

        while not self._shutdown:
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            threading.Thread(target=self._handle_conn,
                              args=(conn,), daemon=True).start()

    def _handle_conn(self, conn):
        reply = {"ok": True}
        try:
            raw = conn.recv(65536).decode("utf-8", "replace").strip()
            if not raw:
                raise ValueError("empty message")
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "start":
                self.GLib.idle_add(self.on_start)
                wait = self._chime_done.wait(timeout=12)
                reply = {"ok": wait}
            elif cmd == "partial":
                self.GLib.idle_add(self.on_partial, msg.get("text", ""))
            elif cmd == "level":
                self.GLib.idle_add(self.on_level,
                                   float(msg.get("v", 0.0) or 0.0))
            elif cmd == "stop":
                self.GLib.idle_add(self.on_stop, msg.get("text"),
                                   bool(msg.get("ok", True)))
            elif cmd == "ping":
                pass
            else:
                reply = {"ok": False, "error": f"unknown cmd {cmd!r}"}
        except Exception as e:
            reply = {"ok": False, "error": str(e)}
        try:
            conn.sendall((json.dumps(reply) + "\n").encode())
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

    def _quit(self):
        self._shutdown = True
        self.Gtk.main_quit()

    def run(self):
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
        try:
            with open(PID_FILE, "w") as f:
                f.write(str(os.getpid()))
        except Exception:
            pass
        threading.Thread(target=self._server_loop, daemon=True).start()
        self.Gtk.main()


# ═══════════════════════════════════════════════════════════════════════════
# CLIENT HELPERS (used by `python3 indicator.py start|stop|test` and tests)
# ═══════════════════════════════════════════════════════════════════════════
def _send(msg):
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        timeout = 12 if msg.get("cmd") == "start" else 4
        s.settimeout(timeout)
        s.connect(SOCKET_PATH)
        s.sendall((json.dumps(msg) + "\n").encode())
        data = s.recv(4096)
        s.close()
        try:
            return json.loads(data).get("ok") is True
        except Exception:
            return b'"ok"' in data
    except Exception as e:
        log("send failed:", e)
        return False


def _ensure_daemon():
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
    except (FileNotFoundError, ValueError, ProcessLookupError,
            PermissionError):
        py = "/usr/bin/python3"
        if not os.path.exists(py):
            return
        log = open(os.path.join(RUNTIME_DIR, "funos-indicator.log"), "a")
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        env["GDK_BACKEND"] = "x11"
        subprocess.Popen([py, os.path.abspath(__file__), "daemon"],
                         stdout=log, stderr=log, start_new_session=True,
                         env=env)
    deadline = time.time() + 4.0
    while time.time() < deadline:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.4)
            s.connect(SOCKET_PATH)
            s.close()
            return
        except OSError:
            time.sleep(0.05)


def main():
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    args = sys.argv[1:]
    if not args or args[0] == "daemon":
        try:
            IndicatorApp().run()
        except Exception as e:
            log("cannot start GUI (no display / missing GTK?):", e)
            sys.exit(1)
        return

    _ensure_daemon()
    cmd = args[0]
    if cmd == "start":
        _send({"cmd": "start"})
    elif cmd == "partial":
        _send({"cmd": "partial", "text": " ".join(args[1:])})
    elif cmd == "stop":
        _send({"cmd": "stop", "text": " ".join(args[1:]) or None})
    elif cmd == "test":
        _send({"cmd": "start"})
        time.sleep(2.2)
        _send({"cmd": "partial", "text": "this is a funos self test"})
        time.sleep(0.8)
        _send({"cmd": "stop", "text": "Indicator works"})
    else:
        print(__doc__)


if __name__ == "__main__":
    main()