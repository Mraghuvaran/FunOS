"""FunOS dashboard backend — stdlib-only HTTP server on port 8080.

Endpoints:
  GET  /              -> index.html (+ static files from project dir)
  POST /api/chat      -> local skill first, else Ollama; chunked {"token": ...} lines
  POST /api/research  -> multi-agent research swarm; NDJSON progress events + report
  GET  /api/stats     -> system stats read straight from /proc (no subprocess)
  GET  /api/models    -> installed ollama model names ([] if ollama is down)
  GET  /api/skills    -> local skill registry {count, skills:[{name,description,examples}]}
  POST /api/skill     -> {text} -> run one local skill: {matched, reply?, skill?, error?}
  POST /api/tts       -> {text} -> audio/x-wav bytes via Kokoro ONNX (cached)
  POST /api/execute   -> {task: "<allowlist name>"} -> {output}
  GET  /api/tasks     -> allowlisted task names + online status
"""

import hashlib
import io
import json
import os
import re
import shutil
import skills
import research as research_engine
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from collections import OrderedDict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("FUNOS_PORT", "8080"))
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "smart-moe-a2b:latest"
MAX_BODY_BYTES = 10 * 1024 * 1024

SYSTEM_PROMPT = (
    "You are FunOS, a friendly, concise local assistant running offline on the "
    "user's Ubuntu machine. Keep replies under 3 sentences because they may be "
    "spoken aloud. Plain text only: no markdown formatting."
)

_THINK_OPEN = "<think>"

# Only one research swarm at a time — parallel swarms would thrash VRAM
# (2 planners + up to 10 workers competing with the chat model).
_RESEARCH_LOCK = threading.Semaphore()
_THINK_CLOSE = "</think>"
_TAG_HOLD_BACK = len(_THINK_CLOSE) - 1


class ThinkFilter:
    """Strip <think>...</think> reasoning blocks from a token stream,
    tolerant of tags split across chunk boundaries."""

    def __init__(self):
        self.inside = False
        self.buf = ""

    def feed(self, piece):
        self.buf += piece
        out = []
        while True:
            if self.inside:
                idx = self.buf.find(_THINK_CLOSE)
                if idx >= 0:
                    self.buf = self.buf[idx + len(_THINK_CLOSE):]
                    self.inside = False
                    continue
                self.buf = self.buf[-_TAG_HOLD_BACK:]
                break
            idx = self.buf.find(_THINK_OPEN)
            if idx < 0:
                stray = self.buf.find(_THINK_CLOSE)
                if stray >= 0:
                    self.buf = (
                        self.buf[:stray]
                        + self.buf[stray + len(_THINK_CLOSE):]
                    )
                    continue
            if idx >= 0:
                out.append(self.buf[:idx])
                self.buf = self.buf[idx + len(_THINK_OPEN):]
                self.inside = True
                continue
            if len(self.buf) > _TAG_HOLD_BACK:
                out.append(self.buf[:-_TAG_HOLD_BACK])
                self.buf = self.buf[-_TAG_HOLD_BACK:]
            break
        return "".join(out)

    def flush(self):
        rest = "" if self.inside else self.buf
        self.buf = ""
        return rest

ALLOWED_TASKS = {
    "uptime": ["uptime"],
    "memory": ["free", "-h"],
    "disk": ["df", "-h", "/"],
    "date": ["date"],
    "system_info": ["uname", "-a"],
}

KOKORO_MODEL_PATH = os.path.join(PROJECT_DIR, "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join(PROJECT_DIR, "voices-v1.0.bin")
TTS_VOICE = "af_heart"
TTS_SPEED = 1.0
TTS_CACHE_SIZE = 16


# --------------------------------------------------------------------------
# Kokoro TTS (lazy singleton + LRU cache of last N results)
# --------------------------------------------------------------------------

_tts_lock = threading.Lock()
_tts_engine = None
_tts_cache = OrderedDict()  # key -> wav bytes


def _clean_for_tts(text):
    text = re.sub(r"```.*?```", " ", str(text), flags=re.S)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"[#*_`~|>\[\]]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _get_tts_engine():
    global _tts_engine
    if _tts_engine is None:
        from kokoro_onnx import Kokoro

        _tts_engine = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)
    return _tts_engine


def _synthesize_wav(text):
    clean = _clean_for_tts(text)
    if not clean:
        raise ValueError("nothing speakable in text")
    key = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    with _tts_lock:
        cached = _tts_cache.get(key)
        if cached is not None:
            _tts_cache.move_to_end(key)
            return cached
        engine = _get_tts_engine()
        samples, sample_rate = engine.create(clean, voice=TTS_VOICE, speed=TTS_SPEED)
        pcm = (samples.clip(-1.0, 1.0) * 32767).astype("int16")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sample_rate))
            w.writeframes(pcm.tobytes())
        data = buf.getvalue()
        _tts_cache[key] = data
        while len(_tts_cache) > TTS_CACHE_SIZE:
            _tts_cache.popitem(last=False)
        return data


# --------------------------------------------------------------------------
# System stats (read directly from /proc — no subprocess)
# --------------------------------------------------------------------------


def _read_cpu_times():
    with open("/proc/stat", "r") as f:
        fields = f.readline().split()[1:]
    vals = [float(x) for x in fields]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)  # idle + iowait
    return idle, sum(vals)


def _cpu_percent(sample_s=0.2):
    idle1, total1 = _read_cpu_times()
    time.sleep(sample_s)
    idle2, total2 = _read_cpu_times()
    d_total = total2 - total1
    if d_total <= 0:
        return 0.0
    pct = 100.0 * (1.0 - (idle2 - idle1) / d_total)
    return round(max(0.0, min(100.0, pct)), 1)


def _read_memory_gib():
    info = {}
    with open("/proc/meminfo", "r") as f:
        for line in f:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                info[key] = float(parts[0])  # kB
    total_kb = info.get("MemTotal", 0.0)
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0.0))
    used_kb = max(total_kb - avail_kb, 0.0)
    pct = (used_kb / total_kb * 100.0) if total_kb else 0.0
    return used_kb / 1048576.0, total_kb / 1048576.0, round(pct, 1)


def collect_stats():
    try:
        cpu = _cpu_percent()
    except OSError:
        cpu = 0.0
    try:
        mem_used_gb, mem_total_gb, mem_pct = _read_memory_gib()
    except OSError:
        mem_used_gb = mem_total_gb = mem_pct = 0.0
    try:
        du = shutil.disk_usage("/")
        disk_pct = round(du.used / du.total * 100.0, 1) if du.total else 0.0
    except OSError:
        disk_pct = 0.0
    try:
        with open("/proc/uptime", "r") as f:
            uptime_hours = round(float(f.read().split()[0]) / 3600.0, 1)
    except (OSError, ValueError, IndexError):
        uptime_hours = 0.0
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = [0.0, 0.0, 0.0]
    return {
        "cpu_percent": cpu,
        "mem_used_gb": round(mem_used_gb, 2),
        "mem_total_gb": round(mem_total_gb, 2),
        "mem_percent": mem_pct,
        "disk_percent": disk_pct,
        "uptime_hours": uptime_hours,
        "load": load,
    }


# --------------------------------------------------------------------------
# Ollama helpers
# --------------------------------------------------------------------------


def list_models():
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def run_allowed_task(name):
    argv = ALLOWED_TASKS[name]
    result = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=15,
        shell=False,
        cwd=PROJECT_DIR,
    )
    output = (result.stdout or "").strip() or (result.stderr or "").strip()
    return output


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------


class AssistantHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FunOS/2.0"

    # ---- helpers -------------------------------------------------------

    def log_message(self, fmt, *args):  # keep console quiet (5s polling spam)
        pass

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data, content_type, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _start_chunked(self, content_type="text/plain; charset=utf-8"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _write_chunk(self, data: bytes):
        # NDJSON framing: every event gets a trailing newline so stream
        # consumers can split reliably regardless of TCP coalescing.
        framed = data + b"\n"
        self.wfile.write(f"{len(framed):X}\r\n".encode("ascii") + framed + b"\r\n")
        self.wfile.flush()

    def _end_chunked(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    # ---- API routes ----------------------------------------------------

    def do_GET(self):
        try:
            path = self.path.split("?", 1)[0]
            if path == "/api/stats":
                self._send_json(collect_stats())
            elif path == "/api/models":
                self._send_json(list_models())
            elif path == "/api/tasks":
                self._send_json(
                    {
                        "available_tasks": list(ALLOWED_TASKS.keys()),
                        "status": "online",
                    }
                )
            elif path == "/api/skills":
                entries = skills.list_skills()
                self._send_json({"count": len(entries), "skills": entries})
            elif path.startswith("/api/"):
                self._send_json({"error": f"unknown endpoint {path}"}, code=404)
            else:
                super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            self._safe_error(exc)

    def do_POST(self):
        try:
            path = self.path.split("?", 1)[0]
            if path == "/api/chat":
                self.handle_chat()
            elif path == "/api/research":
                self.handle_research()
            elif path == "/api/tts":
                self.handle_tts()
            elif path == "/api/execute":
                self.handle_execute()
            elif path == "/api/skill":
                self.handle_skill()
            elif path.startswith("/api/"):
                self._send_json({"error": f"unknown endpoint {path}"}, code=404)
            else:
                self._send_json({"error": "not found"}, code=404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            self._safe_error(exc)

    def _safe_error(self, exc):
        try:
            self._send_json({"error": str(exc)}, code=500)
        except Exception:
            self.close_connection = True

    # ---- route bodies --------------------------------------------------

    def handle_chat(self):
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, code=400)
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json({"error": "'messages' must be a non-empty list"}, code=400)
            return
        cleaned = []
        for msg in messages[:64]:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")
            if role in ("user", "assistant", "system") and isinstance(content, str):
                cleaned.append({"role": role, "content": content})
        if not cleaned:
            self._send_json({"error": "no valid messages"}, code=400)
            return

        # Local skills first: fixed registry dispatch, no LLM round-trip.
        last_user = next(
            (m["content"] for m in reversed(cleaned) if m["role"] == "user"), ""
        )
        try:
            skill_reply = skills.match_and_run(last_user)
        except Exception:
            skill_reply = None
        if skill_reply is not None:
            self._start_chunked()
            try:
                self._write_chunk(json.dumps({"token": skill_reply}).encode("utf-8"))
                skill_name = getattr(skills, "_last_skill_name", None)
                if skill_name:
                    self._write_chunk(json.dumps({"skill": skill_name}).encode("utf-8"))
                self._write_chunk(json.dumps({"done": True}).encode("utf-8"))
                self._end_chunked()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception:
                self.close_connection = True
            return

        model = body.get("model") or DEFAULT_MODEL
        if not isinstance(model, str) or "/" in model or "\\" in model:
            model = DEFAULT_MODEL

        payload = {
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + cleaned,
            "stream": True,
            "keep_alive": "60m",
        }
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            upstream = urllib.request.urlopen(request, timeout=600)
        except urllib.error.HTTPError as exc:
            detail = exc.read(512).decode("utf-8", errors="replace")
            self._send_json(
                {"error": f"ollama error {exc.code}: {detail}"}, code=502
            )
            return
        except urllib.error.URLError as exc:
            self._send_json(
                {"error": "Can't reach the AI brain. Is Ollama running? "
                          f"Start it with: ollama serve ({exc.reason})"},
                code=502,
            )
            return

        self._start_chunked()
        think = ThinkFilter()
        try:
            with upstream:
                for raw_line in upstream:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if obj.get("error"):
                        token = json.dumps({"token": "", "error": obj["error"]})
                        self._write_chunk(token.encode("utf-8"))
                        break
                    piece = obj.get("message", {}).get("content", "")
                    piece = think.feed(piece) if piece else ""
                    if piece:
                        self._write_chunk(
                            json.dumps({"token": piece}).encode("utf-8")
                        )
                    if obj.get("done"):
                        break
            tail = think.flush()
            if tail:
                self._write_chunk(json.dumps({"token": tail}).encode("utf-8"))
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            # Mid-stream failure: best effort error token, then kill connection.
            try:
                err = json.dumps({"token": "", "error": str(exc)})
                self._write_chunk(err.encode("utf-8"))
                self._end_chunked()
            except Exception:
                self.close_connection = True

    def handle_research(self):
        """Multi-agent research swarm. Body: {question, deep?, n_angles?}.
        Streams NDJSON: research events, then {"done": true, ...result}."""
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, code=400)
            return

        question = str(body.get("question", "")).strip()
        if not question:
            self._send_json({"error": "'question' is required"}, code=400)
            return
        deep = bool(body.get("deep", False))
        try:
            n_angles = max(1, min(5, int(body.get("n_angles", 3))))
        except (TypeError, ValueError):
            n_angles = 3
        # strip trigger verbs if the raw utterance was pasted in
        intent = research_engine.parse_intent(question)
        if intent:
            question, deep = intent[0], deep or intent[1]

        if not _RESEARCH_LOCK.acquire(blocking=False):
            self._send_json(
                {"error": "A research swarm is already running. "
                          "Wait for it to finish or cancel it first."},
                code=409,
            )
            return
        try:
            self._research_locked(deep, n_angles, question)
        finally:
            _RESEARCH_LOCK.release()

    def _research_locked(self, deep, n_angles, question):
        self._start_chunked()

        def _emit(evt):
            try:
                self._write_chunk(json.dumps(evt).encode("utf-8"))
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception:
                pass

        try:
            # "tell me more" / "go deeper" → expand the cached last result
            if research_engine.parse_followup(question) is not False:
                self._followup_locked(question, _emit)
                return
            result = research_engine.run_research(
                question, n_angles=n_angles, deep=deep, emit=_emit)
            result["saved_to"] = research_engine.save_report(result)
            result["done"] = True
            self._write_chunk(json.dumps(result).encode("utf-8"))
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            try:
                self._write_chunk(
                    json.dumps({"done": True, "error": str(exc)}).encode("utf-8"))
                self._end_chunked()
            except Exception:
                self.close_connection = True

    def _followup_locked(self, question, _emit):
        """Stream an expansion of the cached last research result."""
        if not research_engine._LAST:
            self._write_chunk(json.dumps({
                "error": "Nothing to expand yet — run a research question "
                         "first.", "done": True}).encode("utf-8"))
            self._end_chunked()
            return
        try:
            result = research_engine.run_followup(question, emit=_emit)
            result["saved_to"] = research_engine.save_report(result)
            result["done"] = True
            self._write_chunk(json.dumps(result).encode("utf-8"))
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            try:
                self._write_chunk(
                    json.dumps({"done": True, "error": str(exc)}).encode("utf-8"))
                self._end_chunked()
            except Exception:
                self.close_connection = True

    def handle_tts(self):
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, code=400)
            return
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            self._send_json({"error": "'text' must be a non-empty string"}, code=400)
            return
        try:
            wav = _synthesize_wav(text)
        except ImportError as exc:
            self._send_json({"error": f"TTS unavailable: {exc}"}, code=503)
            return
        except ValueError as exc:
            self._send_json({"error": str(exc)}, code=400)
            return
        except FileNotFoundError:
            self._send_json({"error": "kokoro model files missing"}, code=503)
            return
        except Exception as exc:
            self._send_json({"error": f"TTS failed: {exc}"}, code=500)
            return
        self._send_bytes(wav, "audio/x-wav")

    def handle_execute(self):
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, code=400)
            return
        task = body.get("task")
        if not isinstance(task, str) or task not in ALLOWED_TASKS:
            allowed = ", ".join(sorted(ALLOWED_TASKS))
            self._send_json(
                {"error": f"unknown task. allowed: {allowed}"}, code=400
            )
            return
        try:
            output = run_allowed_task(task)
        except subprocess.TimeoutExpired:
            output = "error: command timed out"
        except FileNotFoundError:
            output = f"error: binary not found for '{task}'"
        except Exception as exc:
            output = f"error: {exc}"
        self._send_json({"task": task, "output": output})

    def handle_skill(self):
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, code=400)
            return
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            self._send_json({"error": "'text' must be a non-empty string"}, code=400)
            return
        try:
            reply = skills.match_and_run(text)
            skill_name = getattr(skills, "_last_skill_name", None)
        except Exception as exc:
            self._send_json({"matched": False, "error": str(exc)})
            return
        if reply is None:
            self._send_json({"matched": False})
        else:
            self._send_json(
                {"matched": True, "reply": reply, "skill": skill_name or ""}
            )


def main():
    handler = partial(AssistantHandler, directory=PROJECT_DIR)
    server = ThreadingHTTPServer(("", PORT), handler)
    server.daemon_threads = True
    print(f"FunOS dashboard backend running at http://localhost:{PORT}")
    print(f"serving files from {PROJECT_DIR}")
    print(f"ollama: {OLLAMA_URL} | default model: {DEFAULT_MODEL}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
