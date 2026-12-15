"""Pujan's brain for the tomdum.com support widget. Private: only the website's API (apps/api) talks to it.

The website (TomDum.com repo, apps/api) is the public door: it checks reCAPTCHA, per-IP limits,
the daily spend ceiling and blocked IPs, keeps the usage tables in Postgres (Prisma), and then
asks this service for Pujan's answers. This service only thinks and speaks:

    POST /internal/chat    {session, ip, lang, history, message} -> {reply, off_topic, cards, usage}
    WS   /internal/voice?session=&lang=&max_seconds=&idle_seconds=   browser voice call, spliced through by apps/api
    GET  /health           keys present + brain (Gemini / laptop) status
    GET/PUT /internal/settings   Pujan's switches from the admin panel (see ../laptop-voice-test/puja_settings.py)

Both /internal routes need the header X-Internal-Key = SUPPORT_INTERNAL_KEY (the same value as in
apps/api/.env). Listen on 127.0.0.1 only:   uvicorn support_api:app --host 127.0.0.1 --port 8102
During a call, usage is sent to apps/api after every turn (POST {SITE_API_URL}/support/internal/usage),
which answers whether the call may go on (spend ceiling, off-topic strikes).
"""
import asyncio
import json
import os
import secrets
import time
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")  # before importing modules that read settings at import time

import httpx  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import puja_web  # noqa: E402
from puja_web import puja_settings  # noqa: E402

app = FastAPI(title="Pujan brain (website)", docs_url=None, redoc_url=None, openapi_url=None)
INTERNAL_KEY = os.environ.get("SUPPORT_INTERNAL_KEY", "")
SITE_API = os.environ.get("SITE_API_URL", "http://127.0.0.1:4000").rstrip("/")
MAX_CHARS = int(os.environ.get("MAX_MESSAGE_CHARS", "500"))
ERROR = "Sorry, something went wrong on our side. Please try again in a moment."


def key_ok(key: str | None) -> bool:
    return bool(INTERNAL_KEY) and secrets.compare_digest(key or "", INTERNAL_KEY)


@app.get("/health")
def health():
    return {"ok": True, "internal_key": bool(INTERNAL_KEY), "gemini_key": bool(os.environ.get("GEMINI_API_KEY")),
            "elevenlabs": bool(os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID")),
            "search_url": puja_web.tomdum.SEARCH_URL, "brains": puja_web.brain_status(),
            "voice_mode": puja_settings.website_voice_mode(),
            "local_voices": "ready" if LocalVoices._inst else ("loading" if LocalVoices._loading else
                                                              (LocalVoices.error or "not loaded"))}


# ---------- settings (admin panel) ----------

def settings_view() -> dict:
    s = puja_settings.load()
    return {**s, "website_voice_mode": puja_settings.website_voice_mode(s),
            "elevenlabs_ready": bool(os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID")),
            "gemini_ready": bool(os.environ.get("GEMINI_API_KEY")),
            "local_voices": "ready" if LocalVoices._inst else ("loading" if LocalVoices._loading else
                                                              (LocalVoices.error or "not loaded")),
            "piper_speakers": getattr(getattr(LocalVoices._inst, "mouth", None), "speakers", None),
            "english_voice_ready": bool(LocalVoices._inst and LocalVoices._inst.english)}


SAMPLES = {"ne": "नमस्ते, म Tomdum बाट पूजन बोल्दैछु। म तपाईंलाई के सहयोग गर्न सक्छु?",
           "en": "Namaste, this is Pujan from Tomdum. How can I help you today?"}


@app.get("/internal/voice-sample")
def voice_sample(lang: str = "ne", speaker: int | None = None, x_internal_key: str | None = Header(None)):
    """A few seconds of the local voice as WAV, so the admin panel can pick a voice by ear."""
    from fastapi.responses import Response
    if not key_ok(x_internal_key):
        raise HTTPException(403, "forbidden")
    kit = LocalVoices.ready()
    if kit is None:
        raise HTTPException(503, LocalVoices.error or "local voices are still loading")
    text = puja_web.tomdum.for_voice(SAMPLES.get(lang, SAMPLES["ne"]), lang if lang in SAMPLES else "ne")
    return Response(kit.wav(text, lang, speaker), media_type="audio/wav")


@app.get("/internal/settings")
def get_settings(x_internal_key: str | None = Header(None)):
    if not key_ok(x_internal_key):
        raise HTTPException(403, "forbidden")
    return settings_view()


@app.put("/internal/settings")
def put_settings(body: dict, x_internal_key: str | None = Header(None)):
    if not key_ok(x_internal_key):
        raise HTTPException(403, "forbidden")
    try:
        puja_settings.save({k: v for k, v in body.items() if k in puja_settings.DEFAULTS})
    except ValueError as e:
        raise HTTPException(400, str(e))
    print(f"[settings] {puja_settings.load()}")
    if puja_settings.website_voice_mode() == "local":
        LocalVoices.start_loading()
    return settings_view()


# ---------- chat ----------

class Msg(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatBody(BaseModel):
    session: str = Field(max_length=64)
    ip: str = Field("", max_length=64)
    lang: str = Field("en", pattern="^(en|ne)$")
    history: list[Msg] = Field(default_factory=list, max_length=30)
    message: str = Field(min_length=1, max_length=4000)


@app.post("/internal/chat")
def chat(body: ChatBody, x_internal_key: str | None = Header(None)):
    if not key_ok(x_internal_key):
        raise HTTPException(403, "forbidden")
    if not puja_settings.load()["website_chat"]:
        raise HTTPException(503, "chat switched off")
    history = [{"role": "system", "content": puja_web.system_prompt("chat", body.lang)}]
    history += [{"role": m.role, "content": m.content} for m in body.history]
    history.append({"role": "user", "content": body.message[:MAX_CHARS]})
    turn = puja_web.Turn({"id": body.session, "ip": body.ip, "saves": 0}, "chat")
    try:
        text, off, used = turn.reply(history)
    except BaseException as e:  # noqa: BLE001  every brain down, key missing, ...
        print(f"[chat error] {e}")
        raise HTTPException(503, "brain unavailable")
    return {"reply": text, "off_topic": off, "cards": turn.cards, "usage": used}


# ---------- voice ----------

ELEVEN = "https://api.elevenlabs.io/v1"
IN_RATE, OUT_RATE = 16000, 24000
FRAME = 0.02  # seconds of audio per analysis frame
TTS_MODEL = {"model": os.environ.get("ELEVENLABS_TTS_MODEL", "eleven_v3_conversational")}
GREETING_AUDIO: dict[str, bytes] = {}  # the greeting is the same every call: make it once, play it free
GOODBYES = {
    "time_limit": "That's the time limit for a call. Thank you for calling Tomdum!",
    "idle": "The call ended because it went quiet. Thank you for calling Tomdum!",
    "turn_limit": "Thank you for calling Tomdum!", "goodbye": "Thank you for calling Tomdum!",
}


async def stt(client: httpx.AsyncClient, pcm: bytes, lang: str) -> str:
    r = await client.post(f"{ELEVEN}/speech-to-text", headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
                          data={"model_id": os.environ.get("ELEVENLABS_STT_MODEL", "scribe_v2"),
                                "file_format": "pcm_s16le_16", "language_code": lang},
                          files={"file": ("speech.pcm", pcm, "application/octet-stream")}, timeout=30)
    if r.status_code >= 400:
        raise RuntimeError(f"ElevenLabs STT error {r.status_code}: {r.text[:200]}")
    return r.json().get("text", "").strip()


async def tts(client: httpx.AsyncClient, text: str, lang: str):
    """Yield 16-bit 24 kHz PCM pieces as ElevenLabs makes them."""
    for attempt in range(2):
        req = client.build_request(
            "POST", f"{ELEVEN}/text-to-speech/{os.environ['ELEVENLABS_VOICE_ID']}/stream",
            params={"output_format": f"pcm_{OUT_RATE}"}, headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
            json={"text": text, "model_id": TTS_MODEL["model"], "language_code": lang},
            timeout=httpx.Timeout(20, connect=5))
        r = await client.send(req, stream=True)
        if r.status_code in (400, 422) and attempt == 0 and TTS_MODEL["model"] != "eleven_v3":
            await r.aclose()
            TTS_MODEL["model"] = "eleven_v3"  # chosen model refused: same fallback as the phone agent
            continue
        if r.status_code >= 400:
            body = await r.aread()
            raise RuntimeError(f"ElevenLabs TTS error {r.status_code}: {body[:200]!r}")
        leftover = b""
        async for chunk in r.aiter_bytes(4800):
            chunk = leftover + chunk
            cut = len(chunk) - len(chunk) % 2
            leftover = chunk[cut:]
            if cut:
                yield chunk[:cut]
        return


class LocalVoices:
    """Free mode with free_voice=local: Whisper (on this server's CPU) listens, piper speaks. Loaded on
    the first such call and kept. Slower and more robotic than ElevenLabs, but costs nothing."""
    _inst = None
    _loading = None   # the background load, started at start-up or when the admin panel picks local voices
    error = ""

    @classmethod
    def start_loading(cls):
        """Load in the background (the first time downloads Whisper and piper: a few minutes)."""
        if cls._inst is None and cls._loading is None:
            import threading

            def go():
                try:
                    print("[voice] loading local voices (Whisper + piper); the first time this downloads them ...")
                    cls._inst = cls()
                    cls.error = ""
                    print("[voice] local voices ready")
                except Exception as e:  # noqa: BLE001
                    cls.error = f"{e.__class__.__name__}: {e}"
                    print(f"[voice] local voices failed: {cls.error}")
                finally:
                    cls._loading = None
            cls._loading = threading.Thread(target=go, daemon=True)
            cls._loading.start()

    @classmethod
    def ready(cls) -> "LocalVoices | None":
        if cls._inst is None:
            cls.start_loading()
        return cls._inst

    def __init__(self):
        import speech  # ../laptop-voice-test/speech.py (puja_web put it on the path)
        self.speech = speech
        self.mouth = speech.make_local_tts()
        if self.mouth is None:
            raise RuntimeError("no local voice (install piper-tts in this venv, or set LOCAL_TTS)")
        try:  # English calls: an English piper voice (Ryan, male) instead of the Nepali voice reading English
            self.english = speech.english_piper()
        except Exception as e:  # noqa: BLE001
            print(f"[voice] English piper voice unavailable ({e}); English uses the Nepali voice")
            self.english = None
        # Whisper on the Nitro's GPU (LOCAL_STT_URL), or here only if a child process proves this CPU can run it
        self.ears = speech.make_local_ears(os.environ.get("WEB_LOCAL_STT_MODEL", "small"))

    async def stt(self, pcm: bytes, lang: str) -> str:
        audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        return await asyncio.to_thread(self.ears.transcribe, audio, lang)

    def pick(self, lang: str, speaker: int | None = None):
        """(engine, speaker) for this language, from the admin panel's voice settings."""
        s = puja_settings.load()
        if lang == "en" and s["english_voice"] == "piper" and self.english is not None:
            return self.english, None
        return self.mouth, (s["piper_speaker"] if speaker is None else speaker)

    def wav(self, text: str, lang: str, speaker: int | None = None) -> bytes:
        """A short sample as a WAV file, for "Listen" in the admin panel."""
        import io
        import wave
        engine, sp = self.pick(lang, speaker)
        audio, rate = engine.synth(text, sp) if sp is not None and hasattr(engine, "set_speaker") else engine.synth(text)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        return buf.getvalue()

    async def tts(self, text: str, lang: str = "ne"):
        engine, sp = self.pick(lang)
        if sp is not None and hasattr(engine, "set_speaker"):
            audio, rate = await asyncio.to_thread(engine.synth, text, sp)
        else:
            audio, rate = await asyncio.to_thread(engine.synth, text)
        pcm = (np.clip(self.speech.resample(audio, rate, OUT_RATE), -1, 1) * 32767).astype("<i2").tobytes()
        for i in range(0, len(pcm), 9600):
            yield pcm[i:i + 9600]


class Call:
    """One browser voice call. Half-duplex: Pujan listens, thinks, speaks; the widget mutes the mic while he
    speaks and sends {"type": "listening"} when his audio has finished playing."""

    def __init__(self, ws: WebSocket, sid: str, lang: str, max_seconds: int, idle_seconds: int):
        self.ws, self.sid, self.lang = ws, sid, lang
        self.max_seconds, self.idle_seconds = max_seconds, idle_seconds
        self.history = [{"role": "system", "content": puja_web.system_prompt("voice", lang)},
                        {"role": "assistant", "content": puja_web.GREETING["voice"][lang]}]
        self.session = {"id": sid, "ip": "", "saves": 0}
        self.start = time.time()
        self.last_speech = time.time()
        self.state = "speaking"
        self.turns = 0
        self.client = httpx.AsyncClient()
        self.pending = {}  # usage not yet reported to the website
        self.stop = None   # (reason, message) when the website says the call must end
        self.local = None  # LocalVoices in free mode with local voices, else ElevenLabs
        self.threshold = float(os.environ.get("VOICE_MIN_LEVEL", "0.02"))
        self.end_silence = float(os.environ.get("END_OF_TURN_SILENCE", "0.7"))

    def count(self, **kw):
        for k, v in kw.items():
            self.pending[k] = self.pending.get(k, 0) + v

    async def report(self, end: str | None = None):
        """Send usage to apps/api; it answers whether the call may continue."""
        body = {"session": self.sid, **self.pending}
        if end:
            body.update(end=end, call_seconds=round(time.time() - self.start, 1))
        self.pending = {}
        try:
            r = await self.client.post(f"{SITE_API}/support/internal/usage", json=body, timeout=5,
                                       headers={"X-Internal-Key": INTERNAL_KEY})
            data = r.json()
            if r.status_code >= 400 or not data.get("continue", False):
                self.stop = (data.get("reason") or "stopped", data.get("message") or "")
        except (httpx.HTTPError, ValueError) as e:
            print(f"[usage report failed] {e}")  # keep the call going; apps/api still cuts it at the time limit

    async def send(self, **msg):
        await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    async def set_state(self, state):
        self.state = state
        await self.send(type="state", state=state)

    async def say(self, sentences: "asyncio.Queue"):
        """Speak sentences from the queue as they arrive (None ends the turn)."""
        chars, first = 0, True
        while True:
            s = await sentences.get()
            if s is None:
                break
            await self.send(type="transcript", role="assistant", text=s, append=not first)  # captions
            first = False
            spoken = puja_web.tomdum.for_voice(s, self.lang)
            chars += len(spoken)
            async for pcm in self.speak(spoken):
                await self.ws.send_bytes(pcm)
        if not self.local:  # local voices cost nothing
            self.count(tts_chars=chars)
        await self.send(type="speech_end")

    def speak(self, text: str):
        return self.local.tts(text, self.lang) if self.local else tts(self.client, text, self.lang)

    async def greet(self):
        await self.set_state("speaking")
        text = puja_web.GREETING["voice"][self.lang]
        await self.send(type="transcript", role="assistant", text=text)
        st = puja_settings.load()
        key = (f"{self.lang}:local:{st['piper_speaker']}:{st['english_voice']}" if self.local
               else f"{self.lang}:{os.environ.get('ELEVENLABS_VOICE_ID')}")
        if key not in GREETING_AUDIO:
            spoken = puja_web.tomdum.for_voice(text, self.lang)
            GREETING_AUDIO[key] = b"".join([p async for p in self.speak(spoken)])
            if not self.local:
                self.count(tts_chars=len(spoken))
        audio = GREETING_AUDIO[key]
        for i in range(0, len(audio), 9600):
            await self.ws.send_bytes(audio[i:i + 9600])
        await self.send(type="speech_end")

    async def answer(self, pcm: bytes) -> bool:
        """One turn. Returns True when the call should end."""
        await self.set_state("thinking")
        if self.local:
            text = await self.local.stt(pcm, self.lang)
        else:
            text = await stt(self.client, pcm, self.lang)
            self.count(stt_seconds=round(len(pcm) / 2 / IN_RATE, 2))
        text = puja_web.tomdum.fix_heard(text)
        if len(text.strip()) < 2:
            await self.set_state("listening")
            return False
        await self.send(type="transcript", role="user", text=text)
        self.history.append({"role": "user", "content": text[:MAX_CHARS]})
        self.turns += 1

        loop = asyncio.get_running_loop()
        sentences: asyncio.Queue = asyncio.Queue()
        turn = puja_web.Turn(self.session, "voice")
        turn.on_cards = lambda cards: asyncio.run_coroutine_threadsafe(self.send(type="cards", cards=cards), loop)
        await self.set_state("speaking")
        speaker = asyncio.create_task(self.say(sentences))

        def think():
            try:
                return turn.reply(self.history, on_sentence=lambda s: loop.call_soon_threadsafe(sentences.put_nowait, s))
            finally:
                loop.call_soon_threadsafe(sentences.put_nowait, None)

        try:
            _, off, used = await asyncio.to_thread(think)
        except BaseException as e:  # noqa: BLE001  every brain failed: apologise instead of going silent
            print(f"[voice error] {e}")
            await speaker
            await self.send(type="error", message=ERROR)
            return True
        await speaker
        self.count(input_tokens=used["input_tokens"], output_tokens=used["output_tokens"],
                   requests=used["requests"], off_topic=int(off), messages=1)
        self.history = puja_web.trim(self.history)
        await self.report()
        return turn.ended or self.stop is not None

    async def run(self) -> str:
        await self.greet()
        await self.report()
        buf, voiced, quiet, noise = bytearray(), 0.0, 0.0, 0.005
        frame_bytes = int(IN_RATE * FRAME) * 2
        pending = b""
        while True:
            if self.stop:
                return self.stop[0]
            if time.time() - self.start > self.max_seconds:
                return "time_limit"
            if self.state == "listening" and time.time() - self.last_speech > self.idle_seconds:
                return "idle"
            if self.turns >= 25:
                return "turn_limit"
            try:
                msg = await asyncio.wait_for(self.ws.receive(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if msg["type"] == "websocket.disconnect":
                return "hangup"
            if msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "hangup":
                    return "hangup"
                if data.get("type") == "listening" and self.state == "speaking":
                    self.last_speech = time.time()
                    buf, voiced, quiet, pending = bytearray(), 0.0, 0.0, b""
                    await self.set_state("listening")
                continue
            if self.state != "listening" or not msg.get("bytes"):
                continue  # half-duplex: audio that arrives while Pujan is thinking or speaking is dropped
            pending += msg["bytes"]
            while len(pending) >= frame_bytes:
                frame, pending = pending[:frame_bytes], pending[frame_bytes:]
                level = float(np.sqrt(np.mean((np.frombuffer(frame, "<i2").astype(np.float32) / 32768) ** 2)))
                talking = level > max(self.threshold, noise * 3)
                if not voiced and not talking:
                    noise = 0.95 * noise + 0.05 * level  # learn the room's background noise
                    buf = (buf + frame)[-frame_bytes * 15:]  # keep 0.3 s before speech starts
                    continue
                buf += frame
                voiced += FRAME if talking else 0
                quiet = 0.0 if talking else quiet + FRAME
                too_long = len(buf) / 2 / IN_RATE > 15
                if (quiet >= self.end_silence or too_long) and voiced >= 0.25:
                    self.last_speech = time.time()
                    utterance, buf, voiced, quiet, pending = bytes(buf), bytearray(), 0.0, 0.0, b""
                    if await self.answer(utterance):
                        await asyncio.sleep(0.2)
                        return self.stop[0] if self.stop else "goodbye"
                    break
                if quiet >= self.end_silence:  # a click or a cough, not speech
                    buf, voiced, quiet = bytearray(), 0.0, 0.0


@app.websocket("/internal/voice")
async def voice(ws: WebSocket, session: str = "", lang: str = "en", max_seconds: int = 300, idle_seconds: int = 45):
    if not key_ok(ws.headers.get("x-internal-key")) or lang not in ("en", "ne") or not session:
        await ws.close(code=1008)
        return
    await ws.accept()

    async def refuse(message: str):
        await ws.send_text(json.dumps({"type": "end", "reason": "voice_off", "message": message}))
        await ws.close()

    mode = puja_settings.website_voice_mode()
    if mode == "off":
        return await refuse("Voice calls are switched off right now. Please use the chat.")
    if mode == "elevenlabs" and not (os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID")):
        return await refuse("Voice calls aren't set up yet.")
    call = Call(ws, session, lang, min(max_seconds, 900), min(idle_seconds, 300))
    if mode == "local":
        call.local = LocalVoices.ready()
        if call.local is not None and hasattr(call.local.ears, "up") and not await asyncio.to_thread(call.local.ears.up):
            print("[voice] the Nitro's speech-to-text server is not reachable")
            await call.client.aclose()
            return await refuse("Free voice calls need the office computer, which is off right now. Please use the chat.")
        if call.local is None:  # never leave the caller in silence while the models load
            await call.client.aclose()
            if LocalVoices.error:
                print(f"[voice] local voices unavailable: {LocalVoices.error}")
                return await refuse("Voice calls aren't available right now. Please use the chat.")
            return await refuse("Pujan's voice is still warming up. Please try again in a minute, or use the chat.")
    reason = "error"
    try:
        reason = await call.run()
        if reason != "hangup":
            message = call.stop[1] if call.stop else GOODBYES.get(reason, "")
            await call.send(type="end", reason=reason, message=message)
    except WebSocketDisconnect:
        reason = "hangup"
    except Exception as e:  # noqa: BLE001
        print(f"[voice call error] {e}")
        try:
            await call.send(type="end", reason="error", message=ERROR)
        except Exception:  # noqa: BLE001
            pass
    finally:
        await call.report(end=reason)
        await call.client.aclose()
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


@app.on_event("startup")
async def warn():
    if not INTERNAL_KEY:
        print("WARNING: no SUPPORT_INTERNAL_KEY in .env; the website can't reach Pujan until it's set.")
    if not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: no GEMINI_API_KEY in .env; only the laptop brain (if any) can answer.")
    if puja_settings.website_voice_mode() == "local":
        LocalVoices.start_loading()
