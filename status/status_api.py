"""
Tomdum status: one page that shows what is up and what is down in everything Pujan needs.

    uvicorn status_api:app --host 0.0.0.0 --port 8103

    GET  /          the status page (refreshes itself every 15 s)
    GET  /status    the same as JSON, for scripts and other services
    POST /report    Pujan's own processes (phone agent, website widget) report which brain,
                    ears and voice they are actually using right now
    GET  /health    is this status service itself alive

It runs on the home server and checks, every CHECK_EVERY seconds (default 30):

  brain    Gemini (key + model reachable; a tiny real reply every few minutes to time it)
           laptop Ollama over the LAN (reachable? model installed? already loaded in the GPU?)
  ears     ElevenLabs (reachable, key works, characters left this month)
  data     Postgres + pgvector, the server's own Ollama (search embeddings)
  services search API :8100, call brief API :8101, website widget :8102, the website itself
  server   disk and memory of this machine

Only free requests, except the Gemini timing check (about 10 tokens every 5 minutes, a
fraction of a cent per day). It keeps 24 hours of history in memory and writes every
change (up -> down, down -> up) to status_events.jsonl. With ALERT_WEBHOOK_URL set it also
sends each change to Slack, Discord or ntfy.sh, so you hear about it on your phone.

Nothing here changes anything: it only reads. Keep it on the LAN (don't publish it in nginx).
"""
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

HERE = Path(__file__).parent


def load_env(path: Path = HERE / ".env") -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
E = os.environ.get
CHECK_EVERY = float(E("CHECK_EVERY", "30"))
GEMINI_KEY = E("GEMINI_API_KEY", "")
GEMINI_URL = E("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
GEMINI_MODELS = [m.strip() for m in [E("GEMINI_MODEL", "gemini-3.5-flash-lite")] +
                 E("GEMINI_FALLBACK_MODELS", "gemini-flash-latest,gemini-3.8-flash,gemini-3.5-flash").split(",")
                 if m.strip()]
GEMINI_TIMING_EVERY = float(E("GEMINI_TIMING_MINUTES", "5")) * 60   # 0 = never send a real prompt
LAPTOP_URL = E("LAPTOP_OLLAMA_URL", "").rstrip("/")                # e.g. http://192.168.0.60:11434
LAPTOP_MODEL = E("LAPTOP_MODEL", "qwen3:4b")
SERVER_OLLAMA = E("SERVER_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = E("EMBED_MODEL", "bge-m3")
ELEVEN_KEY = E("ELEVENLABS_API_KEY", "")
DB_URL = E("TOMDUM_SEARCH_DB", "")
SITE_URL = E("SITE_URL", "https://tomdum.com")
SERVICES = {  # name -> health URL
    "search": E("SEARCH_HEALTH_URL", "http://127.0.0.1:8100/health"),
    "brief": E("BRIEF_HEALTH_URL", "http://127.0.0.1:8101/health"),
    "widget": E("WIDGET_HEALTH_URL", "http://127.0.0.1:8102/support/health"),
}
ALERT_URL = E("ALERT_WEBHOOK_URL", "")
SLOW_S = float(E("SLOW_SECONDS", "3"))
EVENTS = HERE / "status_events.jsonl"

# What each check is for, in plain words, and the group it belongs to on the page.
INFO = {
    "gemini": ("brain", "Google Gemini: Pujan's main brain"),
    "laptop": ("brain", "Laptop Ollama: backup brain over the LAN"),
    "elevenlabs": ("ears & voice", "ElevenLabs: hearing (Scribe) and Pujan's voice"),
    "postgres": ("data", "Postgres + pgvector: listings and search vectors"),
    "server_ollama": ("data", "Server Ollama: makes search embeddings"),
    "search": ("services", "Search API :8100"),
    "brief": ("services", "Call brief API :8101"),
    "widget": ("services", "Website chat & voice widget :8102"),
    "website": ("services", "tomdum.com"),
    "server": ("server", "Home server disk and memory"),
}

HISTORY: dict[str, list] = {k: [] for k in INFO}   # name -> [(time, state)], 24 h
LATEST: dict[str, dict] = {}
REPORTS: dict[str, dict] = {}                         # from /report
FAILS: dict[str, int] = {}
ALERTED: dict[str, str] = {}
_gemini_timed = {"at": 0.0, "result": None}
_lock = threading.Lock()


def result(state: str, detail: str = "", latency: float | None = None, **extra) -> dict:
    """state: up, degraded (works, but slow or a warning) or down."""
    return {"state": state, "detail": detail, "latency_ms": round(latency * 1000) if latency is not None else None,
            **extra}


def timed_get(url: str, timeout: float = 5, **kw):
    t0 = time.time()
    r = requests.get(url, timeout=timeout, **kw)
    return r, time.time() - t0


def short(e: Exception) -> str:
    if isinstance(e, requests.Timeout):
        return "no answer (timeout)"
    if isinstance(e, requests.ConnectionError):
        return "can't connect"
    return f"{e.__class__.__name__}: {str(e)[:150]}"


# ------------------------------------------------------------------ checks

def check_gemini() -> dict:
    if not GEMINI_KEY:
        return result("down", "GEMINI_API_KEY not set in status/.env")
    ok, bad, lat = [], [], None
    for m in GEMINI_MODELS:  # model info is free: proves the key and that the model exists
        try:
            r, t = timed_get(f"{GEMINI_URL}/models/{m}", params={"key": GEMINI_KEY}, timeout=6)
            lat = t if lat is None else lat
            (ok if r.ok else bad).append(m if r.ok else f"{m} ({r.status_code})")
        except requests.RequestException as e:
            return result("down", f"Google not reachable: {short(e)} (is the internet down?)")
    if not ok:
        return result("down", "no model works with this key: " + ", ".join(bad), lat)
    # Every few minutes, a real 1-word reply from the main model: catches "overloaded" (503) and slowness.
    now = time.time()
    if GEMINI_TIMING_EVERY and now - _gemini_timed["at"] > GEMINI_TIMING_EVERY:
        _gemini_timed["at"] = now
        try:
            t0 = time.time()
            r = requests.post(f"{GEMINI_URL}/models/{ok[0]}:generateContent", params={"key": GEMINI_KEY}, timeout=20,
                              json={"contents": [{"role": "user", "parts": [{"text": "Reply with: OK"}]}],
                                    "generationConfig": {"maxOutputTokens": 30}})
            _gemini_timed["result"] = (r.status_code, time.time() - t0, r.text[:150] if not r.ok else "")
        except requests.RequestException as e:
            _gemini_timed["result"] = (0, None, short(e))
    detail = f"{len(ok)}/{len(GEMINI_MODELS)} models available ({ok[0]} first)"
    if bad:
        detail += "; not available: " + ", ".join(bad)
    state, reply_s = "up", None
    if _gemini_timed["result"]:
        code, reply_s, err = _gemini_timed["result"]
        if code == 200:
            detail += f"; test reply in {reply_s:.1f}s"
            if reply_s > SLOW_S:
                state = "degraded"
        else:
            state = "degraded" if len(ok) > 1 else "down"
            detail += f"; test reply FAILED ({code or err}){', fallback models still listed' if len(ok) > 1 else ''}"
    return result(state, detail, lat, reply_s=reply_s)


def check_laptop() -> dict:
    if not LAPTOP_URL:
        return result("down", "LAPTOP_OLLAMA_URL not set in status/.env")
    try:
        r, lat = timed_get(f"{LAPTOP_URL}/api/tags", timeout=2)
        names = [m.get("name", "") for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError) as e:
        return result("down", f"{short(e)}: laptop off or asleep, Ollama not running, "
                              f"or not listening on the LAN (OLLAMA_HOST=0.0.0.0, firewall port 11434)")
    want = LAPTOP_MODEL if ":" in LAPTOP_MODEL else LAPTOP_MODEL + ":latest"
    if want not in names:
        return result("down", f"reachable, but {LAPTOP_MODEL} is not installed (ollama pull {LAPTOP_MODEL})", lat)
    loaded = ""
    try:
        for m in requests.get(f"{LAPTOP_URL}/api/ps", timeout=2).json().get("models", []):
            if m.get("name") == want:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                loaded = f"loaded, {100 * vram / size:.0f}% on the GPU" if size else "loaded"
    except (requests.RequestException, ValueError):
        pass
    return result("up", f"{LAPTOP_MODEL} ready, {loaded or 'not loaded yet (first reply takes a few seconds longer)'}",
                  lat, loaded=bool(loaded))


def check_elevenlabs() -> dict:
    if not ELEVEN_KEY:
        return result("down", "ELEVENLABS_API_KEY not set in status/.env")
    h = {"xi-api-key": ELEVEN_KEY}
    try:
        r, lat = timed_get("https://api.elevenlabs.io/v1/user/subscription", headers=h, timeout=6)
        if r.status_code in (401, 403) and "permission" in r.text.lower():
            # a key without the "user read" permission: fall back to a check that only needs the key
            r, lat = timed_get("https://api.elevenlabs.io/v1/models", headers=h, timeout=6)
            return result("up" if r.ok else "down", "key works" if r.ok else f"error {r.status_code}", lat)
        if not r.ok:
            return result("down", f"error {r.status_code}: {r.text[:120]}", lat)
        sub = r.json()
        used, limit = sub.get("character_count", 0), sub.get("character_limit", 0) or 1
        left = 1 - used / limit
        detail = f"{limit - used:,} of {limit:,} characters left this period ({sub.get('tier', '?')} plan)"
        state = "up" if left > 0.1 else ("degraded" if left > 0 else "down")
        if state != "up":
            detail += " - running out: Pujan will switch to the local voice"
        return result(state, detail, lat, chars_left=limit - used)
    except requests.RequestException as e:
        return result("down", f"not reachable: {short(e)}")


def check_postgres() -> dict:
    if not DB_URL:
        return result("down", "TOMDUM_SEARCH_DB not set in status/.env")
    try:
        import psycopg
        t0 = time.time()
        with psycopg.connect(DB_URL, connect_timeout=5) as conn:
            conn.execute("SELECT 1")
            lat = time.time() - t0
            ver = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
            n = conn.execute("SELECT count(*) FROM search.business_vectors").fetchone()[0]
        if not ver:
            return result("degraded", "connected, but the pgvector extension is missing", lat)
        return result("up", f"pgvector {ver[0]}, {n} listings indexed", lat, indexed=n)
    except Exception as e:  # noqa: BLE001
        return result("down", short(e))


def check_server_ollama() -> dict:
    try:
        r, lat = timed_get(f"{SERVER_OLLAMA}/api/tags", timeout=3)
        names = [m.get("name", "").split(":")[0] for m in r.json().get("models", [])]
        if EMBED_MODEL.split(":")[0] not in names:
            return result("down", f"running, but {EMBED_MODEL} is missing: search can't understand questions", lat)
        return result("up", f"{EMBED_MODEL} installed", lat)
    except (requests.RequestException, ValueError) as e:
        return result("down", f"{short(e)}: search will fail")


def check_http(name: str, url: str) -> dict:
    try:
        r, lat = timed_get(url, timeout=6)
        if not r.ok:
            return result("down", f"answered {r.status_code}", lat)
        detail = ""
        try:
            j = r.json()
            if name == "search":
                detail = f"{j.get('businesses_indexed', '?')} listings searchable"
            elif name == "widget":
                brains = j.get("brains") or []
                detail = "brains: " + (", ".join(f"{b['name']} {'up' if b.get('up') else 'DOWN'}" for b in brains)
                                       or "?")
                detail += f"; chat {'open' if j.get('chat_open') else 'closed'}, voice {'open' if j.get('voice_open') else 'closed'}"
            elif j.get("ok") is False:
                return result("down", json.dumps(j)[:150], lat)
        except ValueError:
            pass
        return result("degraded" if lat > SLOW_S else "up", detail or "ok", lat)
    except requests.RequestException as e:
        return result("down", short(e) + (" (service stopped? sudo systemctl status ...)" if "127.0.0.1" in url else ""))


def check_server() -> dict:
    disk = shutil.disk_usage("/")
    free_gb = disk.free / 1e9
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":")
            mem[k] = int(v.split()[0]) / 1e6  # GB
    except OSError:
        pass
    avail = mem.get("MemAvailable")
    detail = f"disk {free_gb:.0f} GB free of {disk.total / 1e9:.0f} GB"
    if avail is not None:
        detail += f"; memory {avail:.1f} GB free of {mem.get('MemTotal', 0):.1f} GB"
    state = "up"
    if free_gb < 5 or (avail is not None and avail < 0.3):
        state = "degraded"
    if free_gb < 1:
        state = "down"
    return result(state, detail)


CHECKS = {
    "gemini": check_gemini, "laptop": check_laptop, "elevenlabs": check_elevenlabs,
    "postgres": check_postgres, "server_ollama": check_server_ollama,
    **{name: (lambda n=name, u=url: check_http(n, u)) for name, url in SERVICES.items()},
    "website": lambda: check_http("website", SITE_URL),
    "server": check_server,
}


# ------------------------------------------------------------------ what Pujan would use now

def plan() -> dict:
    """Which brain / ears / voice Pujan ends up on, given what's up. Mirrors the router in llm.py."""
    s = {k: LATEST.get(k, {}).get("state", "unknown") for k in INFO}
    usable = lambda k: s[k] in ("up", "degraded")  # noqa: E731
    if usable("gemini"):
        brain = "Gemini" + (" (laptop ready as backup)" if usable("laptop") else " (NO backup: laptop down)")
    elif usable("laptop"):
        brain = "LAPTOP qwen (Gemini down): simpler answers, weaker Nepali"
    else:
        brain = "NONE: both brains down, calls will fail"
    if usable("elevenlabs"):
        speech = "ElevenLabs (local Whisper + Piper as backup on the laptop)"
    else:
        speech = "LOCAL on the laptop: Whisper ears + Piper voice (robotic, less accurate Nepali)"
    level = "ok" if usable("gemini") and usable("elevenlabs") else ("degraded" if brain[:4] != "NONE" else "down")
    return {"level": level, "brain": brain, "ears_and_voice": speech}


# ------------------------------------------------------------------ loop, history, alerts

def alert(name: str, new: dict, old_state: str):
    line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "check": name, "from": old_state,
            "to": new["state"], "detail": new["detail"]}
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    if not ALERT_URL:
        return
    icon = {"up": "✅", "degraded": "⚠️", "down": "🔴"}.get(new["state"], "")
    text = f"{icon} Tomdum {INFO[name][1]}: {old_state} -> {new['state']}. {new['detail']}"
    try:
        if "ntfy" in ALERT_URL:
            requests.post(ALERT_URL, data=text.encode("utf-8"), timeout=5)
        else:  # Slack uses "text", Discord uses "content"
            requests.post(ALERT_URL, json={"text": text, "content": text}, timeout=5)
    except requests.RequestException:
        pass


def run_once():
    with ThreadPoolExecutor(max_workers=len(CHECKS)) as pool:
        futures = {name: pool.submit(fn) for name, fn in CHECKS.items()}
        now = time.time()
        for name, fut in futures.items():
            try:
                res = fut.result(timeout=30)
            except Exception as e:  # noqa: BLE001  a broken check must never stop the others
                res = result("down", f"check crashed: {short(e)}")
            res["checked_at"] = now
            with _lock:
                LATEST[name] = res
                h = HISTORY[name]
                h.append((now, res["state"]))
                while h and h[0][0] < now - 86400:
                    h.pop(0)
            # Alert only when a new state holds for two checks in a row, so one blip doesn't wake you.
            if name not in ALERTED:
                ALERTED[name] = res["state"]
                if res["state"] != "up":
                    alert(name, res, "started")
            elif res["state"] == ALERTED[name]:
                FAILS[name] = 0
            else:
                FAILS[name] = FAILS.get(name, 0) + 1
                if FAILS[name] >= 2:
                    alert(name, res, ALERTED[name])
                    ALERTED[name], FAILS[name] = res["state"], 0


def loop():
    while True:
        t0 = time.time()
        run_once()
        time.sleep(max(1.0, CHECK_EVERY - (time.time() - t0)))


app = FastAPI(title="Tomdum status")


@app.on_event("startup")
def start():
    threading.Thread(target=loop, daemon=True).start()


def uptime(name: str) -> dict:
    """24 h uptime % and 48 half-hour cells, each showing the worst state seen in it."""
    h = HISTORY[name]
    if not h:
        return {"pct": None, "cells": []}
    up = sum(1 for _, s in h if s != "down")
    now, order = time.time(), {"down": 3, "degraded": 2, "up": 1}
    cells = []
    for i in range(48):
        lo, hi = now - (48 - i) * 1800, now - (47 - i) * 1800
        states = [s for t, s in h if lo <= t < hi]
        cells.append(max(states, key=lambda s: order.get(s, 0)) if states else None)
    return {"pct": round(100 * up / len(h), 1), "cells": cells}


@app.get("/health")
def health():
    return {"ok": True, "checks": len(LATEST)}


@app.get("/status")
def status():
    with _lock:
        checks = [{"name": k, "group": INFO[k][0], "what": INFO[k][1], **LATEST.get(k, {"state": "unknown"}),
                   "uptime_24h": uptime(k)} for k in INFO]
    now = time.time()
    reports = [{"source": src, "seconds_ago": round(now - r["received"]), **r} for src, r in REPORTS.items()]
    return {"time": now, "plan": plan(), "checks": checks, "reports": reports}


@app.post("/report")
async def report(req: Request):
    """Pujan's processes say what they really use, e.g. {"source": "phone-agent", "brain": "laptop", ...}."""
    body = await req.json()
    src = str(body.get("source", req.client.host))[:40]
    REPORTS[src] = {**{k: body[k] for k in list(body)[:12]}, "received": time.time()}
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def page():
    return (HERE / "status.html").read_text(encoding="utf-8")
