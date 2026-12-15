"""Pujan's switches, changed from the TomDum admin panel (/admin/support, "Pujan settings").

One small JSON file on the server, shared by the website brain (web-support) and the phone agent
(phone-bridge). The website brain owns it: the admin panel reads and writes it through
GET/PUT /internal/settings. Both read it again whenever it changes, so no restart is needed.

    website_chat   true/false   the chat in the website widget
    website_voice  true/false   voice calls from the website widget
    phone          true/false   the phone agent answers calls and places queued calls
    website_mode   free | demo  free: the laptop brain first (Ollama, no cost), Gemini only if it is down
    phone_mode     free | demo  demo: Gemini first and ElevenLabs voices (better, costs money)
    free_voice     off | local  website voice in free mode: switched off, or local voices
                                (Whisper to listen, piper to speak; slower and more robotic, no cost)
    piper_speaker  0..N         which of the Nepali piper model's voices Pujan uses (website and phone)
    english_voice  piper | same English calls in free mode: an English piper voice (Ryan, male), or the Nepali one
"""
import json
import os
import threading
from pathlib import Path

PATH = Path(os.environ.get("PUJA_SETTINGS", Path(__file__).resolve().parent.parent / "puja_settings.json"))
DEFAULTS = {"website_chat": True, "website_voice": True, "phone": True,
            "website_mode": "demo", "phone_mode": "demo", "free_voice": "off",
            "piper_speaker": 0, "english_voice": "piper"}
CHOICES = {"website_mode": ("free", "demo"), "phone_mode": ("free", "demo"), "free_voice": ("off", "local"),
           "english_voice": ("piper", "same")}
NUMBERS = {"piper_speaker": (0, 999)}
_lock = threading.Lock()
_cache = {"mtime": None, "data": dict(DEFAULTS)}


def load() -> dict:
    """Current settings (defaults for anything missing). Cheap: re-reads only when the file changed."""
    try:
        st = PATH.stat()
        mtime = (st.st_ino, st.st_mtime_ns)  # save() replaces the file, so the inode changes on every save
    except OSError:
        return dict(DEFAULTS)
    if mtime != _cache["mtime"]:
        try:
            data = json.loads(PATH.read_text(encoding="utf-8"))
            _cache["data"] = {**DEFAULTS, **{k: v for k, v in data.items() if k in DEFAULTS}}
            _cache["mtime"] = mtime
        except (OSError, ValueError) as e:
            print(f"  [puja_settings.json unreadable ({e}); using the last good settings]")
    return dict(_cache["data"])


def save(changes: dict) -> dict:
    """Validate and store some settings. Raises ValueError on a bad value."""
    with _lock:
        data = load()
        for k, v in changes.items():
            if k not in DEFAULTS:
                raise ValueError(f"unknown setting {k}")
            if k in CHOICES:
                if v not in CHOICES[k]:
                    raise ValueError(f"{k} must be one of {', '.join(CHOICES[k])}")
            elif k in NUMBERS:
                lo, hi = NUMBERS[k]
                if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                    raise ValueError(f"{k} must be a whole number from {lo} to {hi}")
            elif not isinstance(v, bool):
                raise ValueError(f"{k} must be true or false")
            data[k] = v
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, PATH)
        return load()


def brain_order(mode: str) -> list[str]:
    return ["laptop", "gemini"] if mode == "free" else ["gemini", "laptop"]


def website_voice_mode(s: dict | None = None) -> str:
    """What a website voice call uses right now: off | local | elevenlabs."""
    s = s or load()
    if not s["website_voice"]:
        return "off"
    if s["website_mode"] == "free":
        return "local" if s["free_voice"] == "local" else "off"
    return "elevenlabs"


def apply_brain_order(router, mode: str) -> None:
    """Reorder a RouterLLM's backends in place (unknown names keep their place at the end)."""
    order = brain_order(mode)
    if hasattr(router, "backends"):
        router.backends.sort(key=lambda b: order.index(b.name) if b.name in order else len(order))
