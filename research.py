#!/usr/bin/env python3
"""FunOS v5 — Research Agents engine.

A fully local multi-agent research pipeline running on the AMD GPU via Ollama:

    Planner  →  N parallel Researchers  →  Synthesizer  →  (optional Critic)

Stages (all streaming progress via callback):
    1. PLAN    one fast LLM call decomposes the question into 2-4 sub-questions.
    2. GATHER  each sub-question gets web evidence when online (Wikipedia REST +
               DuckDuckGo Lite, no API keys) and is answered in parallel by its
               own researcher agent on the GPU.
    3. SYNTH   a stronger model merges verified findings into a final report.

Design goals: fast first token (small planner model), wall-clock speed
(parallel researchers + tight per-stage token budgets), and hot models
(`keep_alive` keeps weights resident in VRAM between runs).

Module boundaries (see AGENT.md): research.py depends only on stdlib +
requests; it never imports skills/voice_lib/server so every consumer
(assistant.py voice router, server.py dashboard, funos CLI) can use it
independently.

CLI:
    ./venv/bin/python3 research.py "question to investigate"
    ./venv/bin/python3 research.py --deep "question"     # adds critic pass + 8B synth
"""

from __future__ import annotations

import concurrent.futures as futures
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

try:
    import requests
except ImportError:  # degrade to urllib-only mode
    requests = None

OLLAMA_BASE = os.environ.get("FUNOS_OLLAMA_URL", "http://localhost:11434")
CHAT_URL = f"{OLLAMA_BASE}/api/chat"

# Model roles, benchmarked on STRIX gfx1150 (48GB) warm:
#   fast-1b       42 tok/s, precise, zero <think>      → planner
#   smart-moe-a2b 27 tok/s, rich accurate long-form    → workers + synthesis
# (fast-3b/daily-8b/gemma4/moe-a4b all rejected: think-block burn or empty content)
PLANNER_MODEL = os.environ.get("FUNOS_RESEARCH_PLANNER", "fast-1b:latest")
WORKER_MODEL = os.environ.get("FUNOS_RESEARCH_WORKER", "smart-moe-a2b:latest")
SYNTH_MODEL_FAST = os.environ.get("FUNOS_RESEARCH_SYNTH", "smart-moe-a2b:latest")
SYNTH_MODEL_DEEP = os.environ.get("FUNOS_RESEARCH_SYNTH_DEEP", "smart-moe-a2b:latest")

KEEP_ALIVE = "60m"          # keep weights in VRAM between calls
ONLINE_TIMEOUT = float(os.environ.get("FUNOS_RESEARCH_NET_TIMEOUT", "6"))
MAX_SOURCES_PER_ANGEL = 2
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) FunOS-Research/5.0")

PLANNER_PROMPT = """Decompose this research question into {n} distinct, self-contained research angles that together fully cover the question. Each angle must be independently answerable in 2-4 sentences with concrete facts.

Question: {q}

Respond with JSON only: {{"angles": ["...", "...", "..."]}}
Every angle must be a specific, information-rich sentence about the question itself. Never write placeholders."""

RESEARCHER_PROMPT = """You are RESEARCHER-{i} in an offline research swarm.
Your assignment: "{angle}"

{evidence_block}Answer the assignment directly in 2-4 crisp sentences.
State concrete facts, numbers, names, dates. If evidence conflicts with your
knowledge, prefer the evidence and note the conflict. Respond only in English.
Plain text only — no
preamble, no headers, no reasoning, never use <think> tags."""

SYNTH_PROMPT = """You are the SYNTHESIZER of an offline research swarm.
Merge the agent findings below into one authoritative answer to:

    "{q}"

Rules:
- Open with the single most important takeaway sentence.
- Weave in specifics (names, numbers, dates) from the findings.
- Each finding block below is tagged with its source numbers. Cite claims by
  appending those bracketed numbers directly after them, e.g. [1] or [2][3].
- If findings disagree, resolve it silently and state the better-supported
  view as fact — never mention researchers, agents or "findings" by name.
- Never write meta-commentary about the research process itself.
- End with one practical implication or recommendation.
- Respond only in English.
- Plain text, {words} words max, no markdown, no headers, no bullet symbols."""

CRITIC_PROMPT = """You are the CRITIC of an offline research swarm.
Draft answer:
{draft}

Agent findings:
{findings}

Fix any factual tension between the draft and the findings, tighten the wording,
keep the [number] citation markers intact, stay under {words} words,
respond only in English, plain text only. Return the improved answer only."""


# ---------------------------------------------------------------------------
# Progress events
# ---------------------------------------------------------------------------

def _event(stage, status, **kw):
    evt = {"stage": stage, "status": status, "ts": round(time.time(), 3)}
    evt.update(kw)
    return evt


# ---------------------------------------------------------------------------
# Ollama chat helper (GPU inference)
# ---------------------------------------------------------------------------

def llm_call(model, prompt, num_predict=220, temperature=0.4, timeout=120,
             fmt=None):
    """One blocking Ollama chat call. Returns plain text (think-blocks stripped).

    `fmt="json"` uses Ollama structured-output mode — the model physically
    cannot emit <think> tags or prose, which keeps the planner fast and clean.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    if fmt:
        payload["format"] = fmt
    if requests is not None:
        res = requests.post(CHAT_URL, json=payload, timeout=timeout)
        res.raise_for_status()
        text = res.json().get("message", {}).get("content", "")
    else:
        req = urllib.request.Request(
            CHAT_URL, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = json.loads(resp.read()).get("message", {}).get("content", "")
    return _strip_think(text).strip()


def stream_llm(model, prompt, num_predict=220, temperature=0.4, timeout=180,
               on_token=None):
    """Streaming Ollama chat call. Calls on_token(delta) with think-safe text
    deltas as they arrive and returns the full think-stripped text. Falls back
    to blocking llm_call on transport failure. Exceptions raised by the
    consumer callback (e.g. BrokenPipeError on client disconnect) propagate
    so callers can abort the pipeline."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    parts = []
    raw_so_far = []
    prev_clean = ""

    try:
        if requests is None:
            raise RuntimeError("requests unavailable")
        with requests.post(CHAT_URL, json=payload, timeout=timeout,
                           stream=True) as res:
            res.raise_for_status()
            for line in res.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                piece = obj.get("message", {}).get("content", "")
                if not piece:
                    continue
                parts.append(piece)
                if on_token:
                    # think-safe delta: only surface text that survives strip
                    raw_so_far.append(piece)
                    clean = _strip_think("".join(raw_so_far))
                    delta = clean[len(prev_clean):]
                    prev_clean = clean
                    if delta:
                        on_token(delta)
                if obj.get("done"):
                    break
    except (ValueError, RuntimeError) + ((requests.RequestException,)
                                         if requests is not None else ()):
        # transport died / bad payload / no requests lib: blocking fallback
        return llm_call(model, prompt, num_predict, temperature, timeout)
    return _strip_think("".join(parts)).strip()


def _strip_think(text):
    """Remove <think>...</think> pairs AND an unclosed trailing think block
    (models that hit the token budget mid-reasoning never emit the closer)."""
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    return re.sub(r"<think>.*$", "", text, flags=re.S).strip()


def prewarm(models=None):
    """Load models into VRAM in the background so first real call has ~0 TTFT."""
    models = models or [PLANNER_MODEL, WORKER_MODEL, SYNTH_MODEL_DEEP]
    def _warm():
        for m in dict.fromkeys(models):
            try:
                llm_call(m, "ping", num_predict=1, temperature=0.0, timeout=60)
            except Exception:
                pass
    import threading
    threading.Thread(target=_warm, daemon=True, name="funos-prewarm").start()


# ---------------------------------------------------------------------------
# Web evidence (optional, graceful offline degrade, no API keys)
# ---------------------------------------------------------------------------

def _http_get(url, timeout=ONLINE_TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def wiki_evidence(query):
    """Wikipedia search + extract via public REST API."""
    try:
        q = urllib.parse.quote(query)
        s = json.loads(_http_get(
            f"https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={q}&srlimit=1&format=json"))
        title = s["query"]["search"][0]["title"]
        t = urllib.parse.quote(title.replace(" ", "_"))
        ext = json.loads(_http_get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{t}"))
        return {"source": f"wikipedia:{title}", "text": ext.get("extract", "")[:1200]}
    except Exception:
        return None


def ddg_evidence(query):
    """DuckDuckGo Lite HTML scrape -> top result snippet."""
    try:
        html = _http_get(
            "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query),
            timeout=ONLINE_TIMEOUT)
        m = re.search(r'class="result-snippet"[^>]*>(.*?)</td>', html, re.S)
        if not m:
            return None
        snippet = re.sub(r"<[^>]+>", "", m.group(1))
        snippet = re.sub(r"\s+", " ", snippet).strip()
        link = re.search(r'<a[^>]+class="result-link"[^>]+href="([^"]+)"', html)
        src = "duckduckgo"
        if link:
            href = link.group(1)
            dm = re.search(r"uddg=([^&]+)", href)
            href = urllib.parse.unquote(dm.group(1)) if dm else href
            src = href[:120]
        return {"source": src, "text": snippet[:600]} if snippet else None
    except Exception:
        return None


def gather_evidence(angle):
    """Best-effort web evidence for one research angle. [] when offline/blocked."""
    out = []
    for fn in (wiki_evidence, ddg_evidence):
        try:
            r = fn(angle)
        except Exception:
            r = None
        if r and r.get("text"):
            out.append(r)
        if len(out) >= MAX_SOURCES_PER_ANGEL:
            break
    return out


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

_GENERIC_ANGLE = re.compile(
    r"^(angle|example|topic|question|sub[- ]?question|aspect|point)\b", re.IGNORECASE)


def _valid_angles(cands):
    out = []
    for a in cands:
        a = str(a).strip().strip('"')
        if len(a) > 12 and not _GENERIC_ANGLE.match(a) and "<think>" not in a:
            out.append(a)
    return out


def _plan(question, n_angles, emit):
    emit(_event("plan", "start"))
    angles = []
    for attempt, temp in enumerate((0.2, 0.7)):
        raw = llm_call(
            PLANNER_MODEL,
            PLANNER_PROMPT.format(n=n_angles, q=question),
            num_predict=160, temperature=temp)
        cands = []
        m = re.search(r"\{.*\}|\[.*\]", raw, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    parsed = parsed.get("angles", [])
                if isinstance(parsed, list):
                    cands = parsed
            except json.JSONDecodeError:
                pass
        angles = _valid_angles(cands)
        if len(angles) >= 2:
            break
    if not angles:  # last resort: the question itself as one focused angle
        angles = [question]
    emit(_event("plan", "done", angles=angles))
    return angles


def _research_one(i, angle, online, emit):
    t0 = time.time()
    emit(_event("research", "start", agent=i, angle=angle))
    evidence = gather_evidence(angle) if online else []
    ev_lines = []
    for e in evidence:
        ev_lines.append(f'[Evidence from {e["source"]}]: {e["text"]}\n')
    evidence_block = ("Web evidence gathered just now:\n" + "\n".join(ev_lines)
                      if ev_lines else
                      "(No live web access — rely on your own knowledge.)\n")
    try:
        answer = llm_call(
            WORKER_MODEL,
            RESEARCHER_PROMPT.format(i=i, angle=angle, evidence_block=evidence_block),
            num_predict=240, temperature=0.5)
    except Exception as exc:
        answer = ""
        emit(_event("research", "error", agent=i, error=str(exc)))
    if not answer:
        # Fall back to raw evidence so the synthesizer still has material.
        answer = (" ".join(e["text"] for e in evidence)[:500]
                  or f"No findings available for: {angle}")
    emit(_event("research", "done", agent=i, angle=angle,
                sources=[e["source"] for e in evidence],
                elapsed_s=round(time.time() - t0, 1)))
    return {"agent": i, "angle": angle, "answer": answer,
            "sources": [e["source"] for e in evidence],
            "elapsed_s": round(time.time() - t0, 1)}


def _synthesize(question, findings, deep, max_words, emit):
    model = SYNTH_MODEL_DEEP if deep else SYNTH_MODEL_FAST
    emit(_event("synthesize", "start", model=model, deep=deep))
    findings_txt = "\n\n".join(
        f"--- Finding [cite {' '.join(str(c) for c in f['cite_ids'])}] "
        f"on “{f['angle']}”:\n{f['answer']}"
        for f in findings)

    def on_token(delta):
        emit(_event("report", "token", text=delta))

    try:
        draft = stream_llm(
            model,
            SYNTH_PROMPT.format(q=question, words=max_words) +
            f"\n\nFindings:\n{findings_txt}",
            num_predict=max_words * 2 + 80, temperature=0.55,
            on_token=on_token)
    except (BrokenPipeError, ConnectionResetError):
        # client vanished mid-stream: stop generating immediately
        raise
    except Exception:
        draft = ""
    if not draft:
        # Deterministic fallback: digest the findings without the LLM.
        emit(_event("report", "fallback"))
        draft = " ".join(f["answer"].split(". ")[0] + "."
                         for f in findings)[:max_words * 6]
        emit(_event("report", "text", text=draft))
    emit(_event("synthesize", "done", model=model))
    return draft


def _critique(question, draft, findings, max_words, emit):
    emit(_event("critic", "start"))
    findings_txt = "\n".join(
        f"- [cite {' '.join(str(c) for c in f['cite_ids'])}] "
        f"{f['angle']}: {f['answer']}"
        for f in findings)
    try:
        out = llm_call(
            SYNTH_MODEL_DEEP,
            CRITIC_PROMPT.format(draft=draft, findings=findings_txt, words=max_words),
            num_predict=max_words * 2 + 60, temperature=0.35)
        draft = out if len(out.split()) > 20 else draft
    except Exception:
        pass
    emit(_event("critic", "done"))
    return draft


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Last completed research result — powers "tell me more / go deeper" follow-ups.
_LAST = {}


def run_research(question, n_angles=3, deep=False, max_words=180,
                 online=True, emit=None):
    """Run the full swarm. `emit(event_dict)` receives live progress events.

    Returns {"question", "report", "angles", "findings", "elapsed_s",
             "deep", "online"}.
    """
    emit = emit or (lambda e: None)
    t0 = time.time()
    emit(_event("start", "ok", question=question, deep=deep))

    angles = _plan(question, n_angles, emit)

    t_gather = time.time()
    with futures.ThreadPoolExecutor(max_workers=len(angles)) as pool:
        futs = [pool.submit(_research_one, i + 1, a, online, emit)
                for i, a in enumerate(angles)]
        findings = [f.result() for f in futs]
    gather_s = round(time.time() - t_gather, 1)
    sum_agent_s = round(sum(f.get("elapsed_s", 0) for f in findings), 1)
    # true parallelism check: wall time should be well under the serial sum
    emit(_event("gather", "done", wall_s=gather_s, sum_agent_s=sum_agent_s))

    # Global citation registry: source label -> stable [n] number.
    sources, seen = [], {}
    for f in findings:
        ids = []
        for s in f["sources"]:
            if s not in seen:
                seen[s] = len(sources) + 1
                sources.append(s)
            ids.append(seen[s])
        f["cite_ids"] = ids

    report = _synthesize(question, findings, deep, max_words, emit)
    if deep:
        report = _critique(question, report, findings, max_words, emit)

    report = _finalize_report(report, sources)

    elapsed = round(time.time() - t0, 1)
    emit(_event("complete", "ok", elapsed_s=elapsed))
    result = {
        "question": question,
        "report": report,
        "angles": angles,
        "findings": findings,
        "sources": sources,
        "elapsed_s": elapsed,
        "deep": deep,
        "online": online,
        "max_words": max_words,
        "gather_s": gather_s,
        "sum_agent_s": sum_agent_s,
    }
    _LAST.update(result)
    return result


def _finalize_report(report, sources):
    """CJK scrub + drop citation markers that point at non-existent sources."""

    def _keep_cite(m):
        return m.group(0) if int(m.group(1)) <= len(sources) else ""

    # safety net: the MoE model occasionally slips CJK tokens into English text
    report = re.sub(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+",
                    "", report).strip()
    return re.sub(r"\s*\[(\d{1,2})\]", _keep_cite, report).strip()
    result = {
        "question": question,
        "report": report,
        "angles": angles,
        "findings": findings,
        "sources": sources,
        "elapsed_s": elapsed,
        "deep": deep,
        "online": online,
        "gather_s": gather_s,
        "sum_agent_s": sum_agent_s,
    }
    _LAST.update(result)
    return result


# ---------------------------------------------------------------------------
# Report persistence ("I've saved the full report" = literally true)
# ---------------------------------------------------------------------------

REPORTS_DIR = os.environ.get(
    "FUNOS_RESEARCH_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".research"))


def save_report(result):
    """Write the finished report as markdown. Returns path, or None on error."""
    try:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^a-z0-9]+", "-",
                      result["question"].lower()).strip("-")[:40]
        path = os.path.join(REPORTS_DIR, f"{stamp}-{slug or 'report'}.md")
        srcs = result.get("sources") or sorted(
            {s for f in result["findings"] for s in f["sources"]})
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# {result['question']}\n\n")
            fh.write(f"> FunOS Research Swarm · {time.strftime('%Y-%m-%d %H:%M')}"
                     f" · {result['elapsed_s']}s · "
                     f"{'deep' if result['deep'] else 'fast'} mode · "
                     f"{'web evidence' if result['online'] else 'offline knowledge'}\n\n")
            fh.write(result["report"] + "\n")
            if srcs:
                fh.write("\n## Sources\n\n")
                for i, s in enumerate(srcs, 1):
                    if s.startswith("wikipedia:"):
                        title = s.split(":", 1)[1]
                        fh.write(f"{i}. [{title}]"
                                 f"(https://en.wikipedia.org/wiki/{title})\n")
                    else:
                        fh.write(f"{i}. {s}\n")
        return path
    except Exception:
        return None


RESEARCH_TRIGGER = re.compile(
    r"^(?:please\s+|could you\s+|can you\s+)?"
    r"(?:research|investigate|deep dive(?:\s+into)?|dig(?:\s+deeply)?\s+into"
    r"|look\s+into|study)\s+(.+)$",
    re.IGNORECASE)

# "tell me more" / "go deeper" — expand the LAST research result. Cheap: no
# planner or workers, one streaming synthesis pass over the cached findings.
FOLLOWUP_TRIGGER = re.compile(
    r"^(?:please\s+|could you\s+|can you\s+)?"
    r"(?:tell\s+me\s+more(?:\s+(?:about|on)\s+(?:that|it|this))?"
    r"|go\s+deeper|expand(?:\s+(?:on|upon))?(?:\s+(?:that|it|this)"
    r"|\s+angle\s+(\d+))?|more\s+detail|dig\s+further)\b"
    r"(?:\s+please)?[.?!]?\s*$",
    re.IGNORECASE)


def parse_followup(text):
    """Return (angle_n_or_None) if `text` expands the last research run."""
    m = FOLLOWUP_TRIGGER.match(text.strip())
    return (int(m.group(1)) if m and m.group(1) else None) if m else False


def run_followup(text, emit=None):
    """Expand the last research result ("tell me more", "expand on angle 2").

    Returns a fresh result dict, or None when `text` isn't a follow-up or
    nothing has been researched yet in this process.
    """
    emit = emit or (lambda e: None)
    angle_n = parse_followup(text)
    if angle_n is False or not _LAST:
        return None

    findings = list(_LAST["findings"])
    angles = [f["angle"] for f in findings]
    if isinstance(angle_n, int):
        findings = [f for f in findings if f.get("agent") == angle_n]
        if not findings:
            findings = list(_LAST["findings"])

    t0 = time.time()
    emit(_event("followup", "start", question=_LAST["question"],
                angles=[f["angle"] for f in findings]))
    deeper_q = (f"{_LAST['question']} — go deeper than before: add concrete "
                f"numbers, names, dates and examples not yet covered")
    report = _synthesize(deeper_q, findings, bool(_LAST.get("deep")),
                         int(_LAST.get("max_words", 180) * 1.6), emit)
    report = _finalize_report(report, _LAST["sources"])
    elapsed = round(time.time() - t0, 1)
    emit(_event("complete", "ok", elapsed_s=elapsed))
    res = {
        "question": _LAST["question"],
        "report": report,
        "angles": [f["angle"] for f in findings],
        "findings": findings,
        "sources": _LAST["sources"],
        "elapsed_s": elapsed,
        "deep": bool(_LAST.get("deep")),
        "online": bool(_LAST.get("online")),
        "max_words": _LAST.get("max_words"),
        "followup": True,
    }
    _LAST.update(res)
    return res


# "deeply" / "in depth" etc. may sit anywhere: prefix, after the verb, or tail
DEEP_MARKERS = re.compile(
    r"\b(deeply|in[\s-]?depth|thoroughly|exhaustively|comprehensively)\b",
    re.IGNORECASE)


def parse_intent(text):
    """Return (question, deep) if `text` asks for research, else None."""
    raw = text.strip()
    m = RESEARCH_TRIGGER.match(raw)
    if not m:
        return None
    q = m.group(1).strip()
    deep = bool(DEEP_MARKERS.search(raw))
    q = DEEP_MARKERS.sub("", q, count=1).strip(" ,.")
    return (q.strip().rstrip("? ").strip(), deep) if len(q) > 2 else None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli_print(evt):
    stage, status = evt.get("stage"), evt.get("status")
    if stage == "plan":
        if status == "done":
            print("\n🧭 Plan:")
            for i, a in enumerate(evt["angles"], 1):
                print(f"   {i}. {a}")
    elif stage == "research" and status == "start":
        print(f"🔍 Researcher-{evt['agent']}: {evt['angle']}")
    elif stage == "synthesize" and status == "start":
        print(f"\n🧠 Synthesizing on {evt['model']}…")
    elif stage == "critic" and status == "start":
        print("🕵️  Critic pass…")
    elif stage == "complete":
        print(f"✅ Done in {evt['elapsed_s']}s")


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    deep = "--deep" in argv
    if not args:
        print(__doc__)
        return 2
    question = " ".join(args)
    try:
        result = run_research(question, deep=deep, emit=_cli_print)
    except KeyboardInterrupt:
        print("\n🛑 Research cancelled.")
        return 130
    except Exception as exc:
        msg = str(exc)
        if "ConnectionError" in type(exc).__name__ or "Connection" in msg:
            print(f"\n⚠ Can't reach the AI brain. Is Ollama running? "
                  f"Start it with: ollama serve\n  ({msg})")
        else:
            print(f"\n⚠ Research failed: {msg}")
        return 1
    print("\n" + "═" * 62)
    print(f"  📋 REPORT — {result['question']}")
    print("═" * 62)
    print(result["report"])
    srcs = result.get("sources") or sorted(
        {s for f in result["findings"] for s in f["sources"]})
    if srcs:
        print("\n  Sources:")
        for i, s in enumerate(srcs, 1):
            print(f"    [{i}] {s}")
    path = save_report(result)
    if path:
        print(f"\n  💾 Saved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
