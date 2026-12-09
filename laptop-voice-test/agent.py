"""Tomdum voice agent, laptop test (no phone yet).

Talk to the agent through the laptop's mic and speakers (a headset works best).
It runs the same loop the phone agent will use:

    mic -> speech-to-text (faster-whisper on the laptop GPU)
        -> LLM with Tomdum tools (Ollama, streamed sentence by sentence)
        -> text-to-speech (Kokoro neural voice, local) -> speakers

Later the mic and speakers are swapped for the phone bridge; the rest stays.

    python agent.py                                   # simulated inbound support call
    python agent.py --text                            # same, typing instead of speaking
    python agent.py --outbound "Tibet Rug House"      # simulated marketing call; you play the owner
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

RATE = 16000
KEEP_ALIVE = "30m"  # keep the model in VRAM between calls
HERE = Path(__file__).parent
BUSINESSES = json.loads((HERE / "businesses.json").read_text(encoding="utf-8"))
# Vector search API on the home server (see ../vector-search). Empty = use businesses.json only.
SEARCH_URL = os.environ.get("TOMDUM_SEARCH_URL", "http://192.168.0.50:8100")
SEARCH_KEY = os.environ.get("TOMDUM_SEARCH_KEY", "")

TOMDUM_FACTS = """About Tomdum (only use these facts, never make up others):
- Tomdum (tomdum.com) is a free local business directory for Kathmandu Valley, plus a blog with local news and guides.
- It lists over 650 businesses in over 180 areas, with over 7,000 customer reviews. Popular categories: futsal grounds,
  computer and IT services, schools and colleges, photography studios, toy and baby stores, jewellery, furniture,
  salons, tailors, veterinary clinics, clinics and doctors, cafes.
- Listing a business is completely free: no fees, no paid plans. Owners fill in a short form at tomdum.com/business
  (business name, category and area are required; phone, WhatsApp, address, map pin, description and up to 8 photos are optional).
  No separate sign-up: an account is made from the email or phone they give. The Tomdum team checks and verifies
  new listings, usually within 1 to 2 business days, and verified listings get a blue check badge.
- An owner whose business is already listed can claim the page at tomdum.com/business/claim to update hours, photos and details.
- Customers can write a review at tomdum.com/review/new.
- Get Quotes (tomdum.com/quotes): a customer describes what they need, with category, area and budget, and local businesses reply with prices.
- The blog covers Kathmandu news such as power cut schedules, events this weekend, prices and practical guides."""

COMMON_RULES = """/no_think
You are speaking on a live phone call, so:
- Sound like a friendly, helpful person. Reply in one or two short spoken sentences, then stop.
- You have already greeted the caller. Never say hello, hi or introduce yourself again; answer directly.
- No lists, markdown, emoji or full web addresses; say "tomdum dot com slash business" style only if asked for a link,
  and prefer offering to text the link with send_link.
- Never invent businesses, prices, phone numbers or facts. Only mention businesses a tool returns.
- When the call is finished, say a short goodbye and call end_call."""

INBOUND_PROMPT = """You are the phone assistant for Tomdum. Someone has called Tomdum's support number.
""" + TOMDUM_FACTS + "\n\n" + COMMON_RULES + """
- Use search_businesses to answer questions about shops and services; mention the name, area and review count.
- If a caller wants their business listed, you can do it for them on this call: ask, one question at a time,
  for the business name, category, area, and a contact phone number, then call create_listing_lead and tell them
  the Tomdum team will set it up and verify it within 1 to 2 business days. Offer to text them the form link too.
- If a caller's business is already listed, offer to text them the claim link.
- If you can't help, offer a callback: ask for their name and number, then call create_callback."""

OUTBOUND_PROMPT = """You are calling on behalf of Tomdum, and you are an AI assistant.
You are calling {name}, a {category} business in {area} that is listed on Tomdum.
Listing status: {status}.
Goal of this call: {goal}
""" + TOMDUM_FACTS + "\n\n" + COMMON_RULES.replace(
    "- You have already greeted the caller. Never say hello, hi or introduce yourself again; answer directly.\n",
    "- Greet only in your first reply. After that never say hello, hi or introduce yourself again.\n") + """
- Your first reply: greet, say you are Tomdum's AI assistant calling about their free listing, and ask if now is a good time.
- If it is not a good time, offer a callback with create_callback and end the call.
- If they are not interested or ask not to be called, apologise, call mark_do_not_call, say goodbye and end the call. Do not push.
- Listing on Tomdum is free. Do not promise rankings, traffic or anything not in the facts above.
- If they are interested, offer to text the link with send_link, and use create_callback so the Tomdum team follows up."""

GOAL_UNCLAIMED = ("their listing is not claimed yet. Invite the owner to claim it for free "
                  "so they can add photos, opening hours and their phone number, and reply to reviews.")
GOAL_CLAIMED = ("they already claimed their listing. Thank them, and ask if their details (hours, phone, photos) "
                "are up to date and whether they would like help collecting customer reviews.")

INBOUND_GREETING = "Namaste, you've reached Tomdum. I'm Tomdum's AI assistant. How can I help you today?"

LINKS = {
    "add_listing": "https://tomdum.com/business",
    "claim_listing": "https://tomdum.com/business/claim",
    "write_review": "https://tomdum.com/review/new",
    "get_quotes": "https://tomdum.com/quotes",
}

TOOLS = [
    {"type": "function", "function": {
        "name": "search_businesses",
        "description": "Search Tomdum's listed Kathmandu businesses by meaning, e.g. what the caller wants to buy or get done.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what the caller needs, e.g. 'buy a handmade rug' or 'fix a cracked phone screen'"},
            "area": {"type": "string", "description": "area such as 'Boudha'"},
        }}}},
    {"type": "function", "function": {
        "name": "create_listing_lead",
        "description": "Save a new business the caller wants listed on Tomdum, so the team can add and verify it.",
        "parameters": {"type": "object", "properties": {
            "business_name": {"type": "string"},
            "category": {"type": "string", "description": "what the business does, e.g. 'salon' or 'mobile repair'"},
            "area": {"type": "string", "description": "neighbourhood, e.g. 'Baneshwor'"},
            "phone": {"type": "string"},
            "owner_name": {"type": "string"},
            "notes": {"type": "string", "description": "anything else they said: address, hours, services"},
        }, "required": ["business_name", "category", "area"]}}},
    {"type": "function", "function": {
        "name": "send_link",
        "description": "Text the caller a Tomdum link by SMS.",
        "parameters": {"type": "object", "properties": {
            "link": {"type": "string", "enum": list(LINKS)},
            "phone": {"type": "string", "description": "number to text; leave empty to use the caller's number"},
        }, "required": ["link"]}}},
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
    """Ask the server's vector search first; fall back to keywords over businesses.json if it is unreachable."""
    if SEARCH_URL and len(query.strip()) >= 2:
        try:
            r = requests.get(f"{SEARCH_URL.rstrip('/')}/search", params={"q": query, "area": area, "limit": 5},
                             headers={"X-API-Key": SEARCH_KEY} if SEARCH_KEY else {}, timeout=5)
            r.raise_for_status()
            return [{k: b.get(k) for k in ("name", "category", "area", "address", "reviews", "rating")}
                    for b in r.json()["results"]]
        except (requests.RequestException, KeyError, ValueError) as e:
            print(f"  [vector search unavailable ({e.__class__.__name__}), using businesses.json]")
    return keyword_search(query, area)


def keyword_search(query: str = "", area: str = "") -> list:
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


def append_jsonl(filename: str, record: dict) -> None:
    record = {"time": time.strftime("%Y-%m-%d %H:%M"), **record}
    with open(HERE / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_listing_lead(business_name: str, category: str, area: str, phone: str = "",
                        owner_name: str = "", notes: str = "", **_) -> dict:
    append_jsonl("listing_leads.jsonl", {"business_name": business_name, "category": category, "area": area,
                                         "phone": phone, "owner_name": owner_name, "notes": notes})
    return {"saved": True, "next_step": "The Tomdum team adds and verifies it, usually within 1 to 2 business days."}


def send_link(link: str, phone: str = "", **_) -> dict:
    url = LINKS.get(link)
    if not url:
        return {"error": f"unknown link {link}"}
    # Simulation: on the real phone this becomes an SMS sent through the Galaxy J2 over ADB.
    append_jsonl("sms_outbox.jsonl", {"to": phone or "(caller)", "text": f"Tomdum: {url}"})
    return {"sent": True}


def run_tool(name: str, args: dict):
    tools = {"search_businesses": search_businesses, "create_callback": create_callback,
             "mark_do_not_call": mark_do_not_call, "create_listing_lead": create_listing_lead,
             "send_link": send_link}
    if name == "end_call":
        return {"ok": True}
    if name not in tools:
        return {"error": f"unknown tool {name}"}
    try:
        return tools[name](**args)
    except TypeError as e:  # the model left out a required detail
        return {"error": f"missing details: {e}"}


# ---------- LLM (Ollama) ----------

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove qwen3 reasoning so only the spoken reply is left.

    "think": false should stop it, but older Ollama versions ignore that flag
    and put <think>...</think> straight into the reply.
    """
    text = THINK_BLOCK.sub("", text or "")
    if "</think>" in text.lower():  # opening tag missing: drop everything up to the close
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    if "<think>" in text.lower():   # reply cut off mid-thought: drop the unfinished part
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    return text.strip()


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class LLM:
    """Ollama chat with streaming, so the agent starts speaking after the first sentence."""

    def __init__(self, model: str, host: str, ctx: int):
        self.model, self.host = model, host
        self.options = {"temperature": 0.4, "num_ctx": ctx}

    def warm_up(self) -> None:
        """Load the model into VRAM now (not on the first reply) and report how much of it is on the GPU."""
        t0 = time.time()
        r = requests.post(f"{self.host}/api/generate", json={
            "model": self.model, "prompt": "", "keep_alive": KEEP_ALIVE, "options": self.options}, timeout=300)
        r.raise_for_status()
        print(f"Ollama loaded {self.model} in {time.time() - t0:.1f}s.")
        try:
            for m in requests.get(f"{self.host}/api/ps", timeout=10).json().get("models", []):
                if m.get("name", "").startswith(self.model.split(":")[0]):
                    size, vram = m.get("size", 0), m.get("size_vram", 0)
                    pct = 100 * vram / size if size else 0
                    print(f"  {m['name']}: {size / 1e9:.1f} GB, {pct:.0f}% on the GPU.")
                    if pct < 99:
                        print("  WARNING: part of the model is on the CPU, so replies will be slow. "
                              "Close other GPU apps, or try --ctx 2048, --whisper base or --model qwen3:1.7b.")
        except requests.RequestException:
            pass

    def _stream(self, messages: list):
        r = requests.post(f"{self.host}/api/chat", json={
            "model": self.model, "messages": messages, "tools": TOOLS, "stream": True,
            "think": False, "keep_alive": KEEP_ALIVE, "options": self.options,
        }, timeout=120, stream=True)
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                yield json.loads(line)

    def chat(self, messages: list, on_sentence=None) -> tuple[str, bool]:
        """Run the conversation until the model answers. Speaks each finished sentence through on_sentence.

        Returns (full reply, ended)."""
        ended = False
        for _ in range(4):
            content, calls, spoken = "", [], 0
            for chunk in self._stream(messages):
                msg = chunk.get("message", {})
                content += msg.get("content", "")
                calls += msg.get("tool_calls") or []
                if on_sentence:
                    visible = strip_thinking(content)
                    parts = SENTENCE_END.split(visible[spoken:])
                    for sentence in parts[:-1]:  # the last part may still be growing
                        if sentence.strip():
                            on_sentence(sentence.strip())
                    spoken = len(visible) - len(parts[-1])
            visible = strip_thinking(content)
            if on_sentence and visible[spoken:].strip():
                on_sentence(visible[spoken:].strip())
            messages.append({"role": "assistant", "content": visible,
                             **({"tool_calls": calls} if calls else {})})
            if not calls:
                return visible, ended
            for call in calls:
                fn = call["function"]
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                result = run_tool(fn["name"], args)
                print(f"   [tool] {fn['name']}({args}) -> {json.dumps(result, ensure_ascii=False)[:200]}")
                ended = ended or fn["name"] == "end_call"
                messages.append({"role": "tool", "tool_name": fn["name"],
                                 "content": json.dumps(result, ensure_ascii=False)})
            if ended:
                return visible, ended
        fallback = "Sorry, I had trouble with that. Could you say it again?"
        if on_sentence:
            on_sentence(fallback)
        return fallback, ended


# ---------- speech ----------

def add_cuda_dll_dirs() -> None:
    """On Windows, let faster-whisper find the CUDA DLLs from the pip nvidia-* packages.

    pip installs cublas64_12.dll and the cuDNN DLLs under site-packages/nvidia/*/bin,
    which is not on the DLL search path, so the first GPU transcription fails with
    "Library cublas64_12.dll is not found or cannot be loaded" unless we add them.
    """
    if sys.platform != "win32":
        return
    import site
    roots = site.getsitepackages() + [site.getusersitepackages()]
    found = []
    for root in roots:
        nvidia = Path(root) / "nvidia"
        if nvidia.is_dir():
            found += [d for d in nvidia.glob("*/bin") if d.is_dir()]
    for d in found:
        os.add_dll_directory(str(d))
    if found:
        os.environ["PATH"] = os.pathsep.join(str(d) for d in found) + os.pathsep + os.environ.get("PATH", "")


def is_cuda_error(e: Exception) -> bool:
    text = str(e).lower()
    return any(word in text for word in ("cublas", "cudnn", "cuda", ".dll", "libcu"))


class SpeechToText:
    """faster-whisper on the GPU, switching to the CPU if the CUDA libraries fail."""

    def __init__(self, size: str):
        add_cuda_dll_dirs()
        from faster_whisper import WhisperModel
        self.WhisperModel, self.size = WhisperModel, size
        try:
            self.model = WhisperModel(size, device="cuda", compute_type="int8_float16")  # leaves VRAM for the LLM
            self.device = "gpu"
            print(f"Whisper '{size}' loaded on the GPU.")
        except Exception as e:  # missing CUDA libraries on Windows is common
            print(f"GPU Whisper failed ({e.__class__.__name__}: {e}); using CPU instead, which is slower.")
            self.use_cpu()

    def use_cpu(self):
        self.model = self.WhisperModel(self.size, device="cpu", compute_type="int8")
        self.device = "cpu"

    def transcribe(self, audio: np.ndarray, language: str | None) -> str:
        try:
            segments, _ = self.model.transcribe(audio, language=language, beam_size=1, vad_filter=True)
            return " ".join(s.text.strip() for s in segments).strip()
        except RuntimeError as e:
            # The CUDA DLLs are only loaded on the first encode, so a broken GPU setup shows up here.
            if self.device != "gpu" or not is_cuda_error(e):
                raise
            print(f"GPU Whisper failed while transcribing ({e}); switching to CPU, which is slower.")
            self.use_cpu()
            return self.transcribe(audio, language)


def load_stt(size: str) -> SpeechToText:
    return SpeechToText(size)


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


def transcribe(stt: SpeechToText, audio: np.ndarray, language: str | None) -> str:
    return stt.transcribe(audio, language)


KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = {"int8": "kokoro-v1.0.int8.onnx", "full": "kokoro-v1.0.onnx"}


def download(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name} (one time) ...")
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    tmp.replace(dest)


class Voice:
    """Kokoro neural voice (local, runs on the CPU so the GPU stays free).

    Falls back to the built-in Windows voice with --voice sapi or if Kokoro can't load."""

    def __init__(self, name: str = "af_heart", speed: float = 1.0, quality: str = "int8"):
        self.kokoro, self.name, self.speed = None, name, speed
        if name != "sapi":
            try:
                from kokoro_onnx import Kokoro
                models = HERE / "models"
                model, voices = models / KOKORO_FILES[quality], models / "voices-v1.0.bin"
                for f in (model, voices):
                    if not f.exists():
                        download(KOKORO_URL + f.name, f)
                self.kokoro = Kokoro(str(model), str(voices))
                self.kokoro.create("Ready.", voice=name, speed=speed)  # warm up
                print(f"Kokoro voice '{name}' ready.")
                return
            except Exception as e:
                print(f"Kokoro voice failed ({e.__class__.__name__}: {e}); using the Windows voice instead.")
        self._init_sapi()

    def _init_sapi(self):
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
        if self.kokoro:
            import sounddevice as sd
            audio, rate = self.kokoro.create(text, voice=self.name, speed=self.speed)
            sd.play(audio, rate, blocking=True)
        elif self.sapi:
            self.sapi.Speak(text)  # blocks until finished
        else:
            self.engine.say(text)
            self.engine.runAndWait()

    def done(self):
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
    turns = [{"role": m["role"], "text": strip_thinking(m.get("content", ""))} for m in messages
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
    p.add_argument("--model", default="qwen3:4b", help="Ollama model (default qwen3:4b, fits a 6 GB GPU)")
    p.add_argument("--host", default="http://localhost:11434", help="Ollama address")
    p.add_argument("--search-url", default=SEARCH_URL,
                   help="Tomdum vector search API (default %(default)s); '' to use businesses.json only")
    p.add_argument("--ctx", type=int, default=4096, help="LLM context size; smaller uses less VRAM (default 4096)")
    p.add_argument("--whisper", default="small", help="Whisper size: base, small, medium, large-v3")
    p.add_argument("--lang", default="en", help="speech language for Whisper, e.g. en or ne; 'auto' to detect")
    p.add_argument("--threshold", type=float, default=0.015, help="mic level that counts as speech")
    p.add_argument("--voice", default="af_heart",
                   help="Kokoro voice, e.g. af_heart, af_bella, am_michael, bf_emma; 'sapi' for the Windows voice")
    p.add_argument("--voice-quality", choices=list(KOKORO_FILES), default="int8",
                   help="int8 (88 MB, fastest) or full (310 MB, slightly better)")
    p.add_argument("--speed", type=float, default=1.05, help="speaking speed (default 1.05)")
    args = p.parse_args()

    globals()["SEARCH_URL"] = args.search_url
    llm = LLM(args.model, args.host, args.ctx)
    llm.warm_up()
    stt = None if args.text else load_stt(args.whisper)
    voice = None if args.text else Voice(args.voice, args.speed, args.voice_quality)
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

    def speak(sentence):
        print(f"Agent: {sentence}")
        if voice:
            voice.say(sentence)

    if kind == "inbound":
        messages.append({"role": "assistant", "content": INBOUND_GREETING})
        speak(INBOUND_GREETING)
        if voice:
            voice.done()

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
            first = []

            def on_sentence(sentence):
                if not first:
                    first.append(time.time() - t0)
                    print(f"   [first words after {first[0]:.1f}s]")
                speak(sentence)

            _, ended = llm.chat(messages, on_sentence)
            if voice:
                voice.done()
            if ended:
                print("Call ended.")
                break
    except KeyboardInterrupt:
        print("\nCaller hung up.")
    finally:
        save_log(kind, messages, started)


if __name__ == "__main__":
    main()
