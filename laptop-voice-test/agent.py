"""Tomdum voice agent, laptop test (no phone yet).

Talk to the agent through the laptop's mic and speakers (a headset works best).
It runs the same loop the phone agent will use:

    mic -> speech-to-text (faster-whisper on the RTX 4060)
        -> LLM with Tomdum tools (Ollama)
        -> text-to-speech (Windows voice) -> speakers

Later the mic and speakers are swapped for the phone bridge; the rest stays.

    python agent.py                                   # simulated inbound support call
    python agent.py --text                            # same, typing instead of speaking
    python agent.py --outbound "Tibet Rug House"      # simulated marketing call; you play the owner
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import requests

RATE = 16000
HERE = Path(__file__).parent
BUSINESSES = json.loads((HERE / "businesses.json").read_text(encoding="utf-8"))

COMMON_RULES = """You are speaking on a phone call, so:
- Reply in one or two short spoken sentences. No lists, links, markdown or emoji.
- Never invent businesses, prices, phone numbers or facts. Only mention businesses a tool returns.
- When the call is finished, say a short goodbye and call end_call."""

INBOUND_PROMPT = """You are the phone assistant for Tomdum (tomdum.com), a Kathmandu business directory and blog.
Someone has called Tomdum's support number.
""" + COMMON_RULES + """
- In your first reply, say you are Tomdum's AI assistant and ask how you can help.
- Use search_businesses to answer questions about shops and services in Kathmandu.
- Business owners can add or claim a free listing on tomdum.com.
- If you can't help, offer a callback: ask for their name and number, then call create_callback."""

OUTBOUND_PROMPT = """You are calling on behalf of Tomdum (tomdum.com), a Kathmandu business directory and blog.
You are calling {name}, a {category} business in {area} that is listed on Tomdum.
Listing status: {status}.
Goal of this call: {goal}
""" + COMMON_RULES + """
- Your first reply: greet, say you are Tomdum's AI assistant calling about their free listing, and ask if now is a good time.
- If it is not a good time, offer a callback with create_callback and end the call.
- If they are not interested or ask not to be called, apologise, call mark_do_not_call, say goodbye and end the call. Do not push.
- Listing on Tomdum is free. Do not promise rankings, traffic or anything you were not told.
- If they are interested, use create_callback so the Tomdum team follows up, with what they want in the reason."""

GOAL_UNCLAIMED = ("their listing is not claimed yet. Invite the owner to claim it for free on tomdum.com "
                  "so they can add photos, opening hours and their phone number, and reply to reviews.")
GOAL_CLAIMED = ("they already claimed their listing. Thank them, and ask if their details (hours, phone, photos) "
                "are up to date and whether they would like help collecting customer reviews.")

TOOLS = [
    {"type": "function", "function": {
        "name": "search_businesses",
        "description": "Search Tomdum's listed Kathmandu businesses by words, area or category.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "words such as 'carpet' or 'paan'"},
            "area": {"type": "string", "description": "area such as 'Boudha'"},
        }}}},
    {"type": "function", "function": {
        "name": "create_callback",
        "description": "Save a request for a human to call the person back.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}, "phone": {"type": "string"}, "reason": {"type": "string"},
        }, "required": ["reason"]}}},
    {"type": "function", "function": {
        "name": "mark_do_not_call",
        "description": "Add this business to the do-not-call list because they asked not to be called.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "end_call",
        "description": "End the call after saying goodbye.",
        "parameters": {"type": "object", "properties": {}}}},
]


# ---------- tools ----------

def search_businesses(query: str = "", area: str = "", **_) -> list:
    words = [w for w in query.lower().split() if len(w) > 2]
    hits = []
    for b in BUSINESSES:
        text = f"{b['name']} {b['category']} {b['description']}".lower()
        if area and area.lower() not in b["area"].lower():
            continue
        score = sum(w.rstrip("s") in text for w in words) if words else 1
        if score:
            hits.append((score, b["reviews"], b))
    hits.sort(key=lambda h: (h[0], h[1]), reverse=True)
    return [{k: b[k] for k in ("name", "category", "area", "address", "reviews")} for _, _, b in hits[:5]]


def create_callback(reason: str, name: str = "", phone: str = "", **_) -> dict:
    with open(HERE / "callbacks.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "business": CURRENT_CALL.get("business"),
                            "name": name, "phone": phone, "reason": reason}, ensure_ascii=False) + "\n")
    return {"saved": True}


CURRENT_CALL = {}


def mark_do_not_call(reason: str = "", **_) -> dict:
    with open(HERE / "do_not_call.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "business": CURRENT_CALL.get("business"),
                            "reason": reason}, ensure_ascii=False) + "\n")
    return {"saved": True}


def run_tool(name: str, args: dict):
    if name == "mark_do_not_call":
        return mark_do_not_call(**args)
    if name == "search_businesses":
        return search_businesses(**args)
    if name == "create_callback":
        return create_callback(**args)
    if name == "end_call":
        return {"ok": True}
    return {"error": f"unknown tool {name}"}


# ---------- LLM (Ollama) ----------

def chat(messages: list, model: str, host: str) -> tuple[str, bool]:
    """Send the conversation to Ollama, running tools until it answers. Returns (reply, ended)."""
    ended = False
    for _ in range(4):
        r = requests.post(f"{host}/api/chat", json={
            "model": model, "messages": messages, "tools": TOOLS, "stream": False,
            "think": False, "options": {"temperature": 0.4},
        }, timeout=120)
        r.raise_for_status()
        msg = r.json()["message"]
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content", "").strip(), ended
        for call in calls:
            fn = call["function"]
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            result = run_tool(fn["name"], args)
            print(f"   [tool] {fn['name']}({args}) -> {json.dumps(result, ensure_ascii=False)[:200]}")
            ended = ended or fn["name"] == "end_call"
            messages.append({"role": "tool", "tool_name": fn["name"], "content": json.dumps(result, ensure_ascii=False)})
    return "Sorry, I had trouble with that. Could you say it again?", ended


# ---------- speech ----------

def load_stt(size: str):
    from faster_whisper import WhisperModel
    try:
        model = WhisperModel(size, device="cuda", compute_type="float16")
        print(f"Whisper '{size}' loaded on the GPU.")
    except Exception as e:  # missing CUDA libraries on Windows is common
        print(f"GPU Whisper failed ({e.__class__.__name__}); using CPU instead, which is slower.")
        model = WhisperModel(size, device="cpu", compute_type="int8")
    return model


def record_utterance(threshold: float, silence_s: float = 0.8, max_s: float = 15) -> np.ndarray:
    """Wait for speech, then record until a short silence."""
    import sounddevice as sd
    block = int(RATE * 0.03)
    chunks, started, quiet = [], False, 0.0
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=block) as stream:
        while True:
            data, _ = stream.read(block)
            level = float(np.sqrt(np.mean(data ** 2)))
            if not started:
                if level > threshold:
                    started = True
                    chunks.append(data.copy())
                continue
            chunks.append(data.copy())
            quiet = quiet + 0.03 if level < threshold else 0.0
            if quiet >= silence_s or len(chunks) * 0.03 >= max_s:
                return np.concatenate(chunks)[:, 0]


def transcribe(model, audio: np.ndarray, language: str | None) -> str:
    segments, _ = model.transcribe(audio, language=language, beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


class Voice:
    """Speaks with the built-in Windows voice (SAPI). Falls back to pyttsx3 elsewhere."""

    def __init__(self):
        try:
            import win32com.client
            self.sapi = win32com.client.Dispatch("SAPI.SpVoice")
            self.sapi.Rate = 1
        except ImportError:
            import pyttsx3
            self.sapi = None
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", 175)

    def say(self, text: str):
        if self.sapi:
            self.sapi.Speak(text)  # blocks until finished
        else:
            self.engine.say(text)
            self.engine.runAndWait()
        time.sleep(0.3)  # let the room echo die down before listening again


# ---------- main loop ----------

def find_business(name: str) -> dict:
    for b in BUSINESSES:
        if name.lower() in b["name"].lower():
            return b
    raise SystemExit(f"No business matching '{name}' in businesses.json")


def save_log(kind: str, messages: list, started: float):
    log_dir = HERE / "calls"
    log_dir.mkdir(exist_ok=True)
    turns = [{"role": m["role"], "text": m.get("content", "")} for m in messages
             if m["role"] in ("user", "assistant") and m.get("content")]
    path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}.json"
    path.write_text(json.dumps({"type": kind, "business": CURRENT_CALL.get("business"),
                                "seconds": round(time.time() - started), "transcript": turns},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Call log saved to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text", action="store_true", help="type instead of speaking")
    p.add_argument("--outbound", metavar="BUSINESS", help="simulate a marketing call to this listed business")
    p.add_argument("--model", default="qwen3:8b", help="Ollama model (default qwen3:8b)")
    p.add_argument("--host", default="http://localhost:11434", help="Ollama address")
    p.add_argument("--whisper", default="small", help="Whisper size: base, small, medium, large-v3")
    p.add_argument("--lang", default="en", help="speech language for Whisper, e.g. en or ne; 'auto' to detect")
    p.add_argument("--threshold", type=float, default=0.015, help="mic level that counts as speech")
    args = p.parse_args()

    stt = None if args.text else load_stt(args.whisper)
    voice = None if args.text else Voice()
    lang = None if args.lang == "auto" else args.lang

    if args.outbound:
        b = find_business(args.outbound)
        CURRENT_CALL["business"] = b["name"]
        kind = "outbound"
        prompt = OUTBOUND_PROMPT.format(name=b["name"], category=b["category"], area=b["area"],
                                        status="claimed" if b["claimed"] else "not claimed",
                                        goal=GOAL_CLAIMED if b["claimed"] else GOAL_UNCLAIMED)
        print(f"Simulated outbound call to {b['name']}. You are the owner: answer with 'Hello?'")
    else:
        kind = "inbound"
        prompt = INBOUND_PROMPT
        print("Simulated inbound call. Ring ring ... the agent answers.")
    messages = [{"role": "system", "content": prompt}]
    started = time.time()

    def speak(text):
        print(f"Agent: {text}")
        if voice:
            voice.say(text)

    if kind == "inbound":
        greeting, _ = chat(messages + [{"role": "user", "content": "(The call has just connected. Greet the caller.)"}],
                           args.model, args.host)
        messages.append({"role": "assistant", "content": greeting})
        speak(greeting)

    try:
        while True:
            if args.text:
                heard = input("You: ").strip()
            else:
                print("(your turn, speak now ...)")
                audio = record_utterance(args.threshold)
                t0 = time.time()
                heard = transcribe(stt, audio, lang)
                print(f"You: {heard}   [stt {time.time() - t0:.1f}s]")
            if not heard:
                continue
            messages.append({"role": "user", "content": heard})
            t0 = time.time()
            reply, ended = chat(messages, args.model, args.host)
            print(f"   [llm {time.time() - t0:.1f}s]")
            if reply:
                speak(reply)
            if ended:
                print("Call ended.")
                break
    except KeyboardInterrupt:
        print("\nCaller hung up.")
    finally:
        save_log(kind, messages, started)


if __name__ == "__main__":
    main()
