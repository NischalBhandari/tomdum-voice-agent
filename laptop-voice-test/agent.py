"""Tomdum phone agent "Pujan": receptionist for inbound calls, marketing officer for outbound calls.

For now the "phone" is the laptop's mic and speakers (a headset works best). Later the
phone bridge on the server replaces them; everything else stays the same.

    mic -> ears (speech-to-text) -> brain (LLM + Tomdum tools) -> mouth (text-to-speech) -> speakers

    python agent.py                                   # inbound: someone calls Tomdum, Pujan answers
    python agent.py --outbound "Glow Salon"           # outbound: Pujan calls a listed business, you play the owner
    python agent.py --targets --area Baneshwor        # who should we call? (unclaimed businesses with a phone)
    python agent.py --text                            # type instead of speaking, for quick tests

Files you edit without touching code:
    call_script.toml       persona (Pujan), language, opening lines, the call steps
    knowledge/tomdum.md    everything the agent knows about Tomdum
    .env                   API keys (never committed)

Which pieces run where is chosen with --llm / --stt / --tts. See README.md.
"""
import argparse
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).parent


ENV_SOURCE = {}  # which keys came from .env, for error messages


def load_env(path: Path = HERE / ".env") -> None:
    """Read KEY=value lines from .env (API keys) into the environment.

    .env wins over a variable already set in Windows (an old key set with setx would
    otherwise silently override the new one). Tolerates a BOM, quotes, spaces, and
    'export KEY=value' or 'KEY=value  # comment' lines."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v[:1] in "\"'" and v[:1] and v.count(v[0]) >= 2:
            v = v[1:v.index(v[0], 1)]
        else:
            v = v.split(" #")[0].strip()
        k = k.strip()
        if v:
            if os.environ.get(k) and os.environ[k] != v:
                print(f"Note: {k} is also set in Windows; using the one from .env.")
            os.environ[k] = v
            ENV_SOURCE[k] = ".env"


# The phone service (phone-bridge/phone_agent.py) points PUJA_ENV at its own .env.
load_env(Path(os.environ.get("PUJA_ENV") or HERE / ".env"))  # before importing modules that read settings

import numpy as np  # noqa: E402

import tomdum  # noqa: E402
from llm import make_llm, strip_thinking  # noqa: E402
from speech import make_stt, make_voice, record_utterance  # noqa: E402


def report_status(llm, stt, voice):
    """Tell the status page (STATUS_URL in .env) what this call is really using. Never blocks the call."""
    url = os.environ.get("STATUS_URL", "").rstrip("/")
    if not url:
        return
    import threading
    import requests

    def describe(part, name):
        br = getattr(part, "breaker", None)
        if br is None:
            return part.__class__.__name__ if part else "none"
        return f"{name} DOWN, using local backup" if not br.up() else name

    body = {"source": "phone-agent", "brain": getattr(getattr(llm, "current", None), "name", None) or args_llm(llm),
            "ears": describe(stt, "ElevenLabs"), "voice": describe(voice, "ElevenLabs")}
    if hasattr(llm, "status"):
        body["brains"] = ", ".join(f"{b['name']} {'up' if b['up'] else 'DOWN'}" for b in llm.status())
    threading.Thread(target=lambda: _post_quietly(requests, f"{url}/report", body), daemon=True).start()


def args_llm(llm) -> str:
    return getattr(llm, "model", llm.__class__.__name__)


def _post_quietly(requests, url, body):
    try:
        requests.post(url, json=body, timeout=3)
    except requests.RequestException:
        pass


def save_log(kind: str, messages: list, started: float, lang: str):
    log_dir = HERE / "calls"
    log_dir.mkdir(exist_ok=True)
    turns = [{"role": m["role"], "text": strip_thinking(m.get("content", ""))} for m in messages
             if m["role"] in ("user", "assistant") and m.get("content")]
    path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}.json"
    path.write_text(json.dumps({"type": kind, "language": lang, "business": tomdum.CURRENT_CALL.get("business"),
                                "business_id": tomdum.CURRENT_CALL.get("business_id"),
                                "number": tomdum.CURRENT_CALL.get("phone"),
                                "seconds": round(time.time() - started), "transcript": turns},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Call log saved to {path}")


def describe_key(name: str) -> str:
    v = os.environ.get(name, "")
    if not v:
        return f"{name}: not set"
    where = ENV_SOURCE.get(name, "Windows environment variable")
    odd = " (contains spaces or quotes!)" if any(c in v for c in " \"'") else ""
    return f"{name}: from {where}, {len(v)} characters, starts '{v[:4]}'{odd}"


def check_keys():
    """One request to each service with your keys, to prove they work before a call."""
    import requests
    print(describe_key("GEMINI_API_KEY"))
    if os.environ.get("GEMINI_API_KEY"):
        from llm import make_llm
        g = make_llm("gemini", [], None, "", "", 0)
        for model in g.models:  # the main model, then the fallbacks
            # a tiny real request: proves the key, the model and the speed in one go
            t0 = time.time()
            try:
                r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                  params={"key": g.key}, timeout=30, json={
                                      "contents": [{"role": "user", "parts": [{"text": "Say namaste."}]}],
                                      "generationConfig": {"maxOutputTokens": 50}})
                result = f"OK, answered in {time.time() - t0:.1f}s" if r.ok else \
                    f"FAILED {r.status_code}: {r.json().get('error', {}).get('message', r.text)[:150]}"
            except requests.RequestException as e:
                result = f"FAILED: {e.__class__.__name__}"
            print(f"  Gemini {model}: {result}")
    from llm import OllamaProbe
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    probe = OllamaProbe(url, os.environ.get("OLLAMA_MODEL", "qwen3:4b"))
    print(f"Laptop brain (backup) at {url}: {'OK, ' + probe.model + ' installed' if probe() else 'DOWN, ' + probe.reason}")
    print(describe_key("ELEVENLABS_API_KEY"))
    if os.environ.get("ELEVENLABS_API_KEY"):
        r = requests.get("https://api.elevenlabs.io/v1/voices", timeout=20,
                         headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]})
        if r.ok:
            vid = os.environ.get("ELEVENLABS_VOICE_ID", "")
            names = {v["voice_id"]: v["name"] for v in r.json().get("voices", [])}
            print(f"  ElevenLabs: OK. Voice {vid or '(ELEVENLABS_VOICE_ID not set)'}: "
                  f"{names.get(vid, 'not in your voice library') if vid else ''}")
        else:
            print(f"  ElevenLabs: FAILED {r.status_code}: {r.text[:200]}")


def show_targets(args):
    rows = tomdum.call_list(args.area, args.category, unclaimed=not args.include_claimed, limit=args.limit)
    blocked = {r.get("business_id") for r in tomdum.read_jsonl("do_not_call.jsonl")}
    for r in rows:
        flag = "  DO NOT CALL" if r["id"] in blocked else ""
        print(f"{r['id']}  {r['name']:<35} {r['category']:<25} {r['area']:<15} {r['phone']:<12} "
              f"{'claimed' if r['claimed'] else 'unclaimed'}, {r['reviews']} reviews{flag}")
    print(f"\nCall one with:  python agent.py --outbound <id or exact name>")


def try_names(args, lang):
    """Speak one sentence per spelling so you can hear which sounds like 'tum-dum'."""
    voice = make_voice(args.tts, lang, args.voice, args.speed, args.voice_quality)
    line = tomdum.lang_cfg(lang)["inbound_greeting"].split("।")[0].split(".")[0]
    variants = tomdum.PRON.get("try", []) or [tomdum.PRON.get(lang, tomdum.BRAND)]
    for i, spelling in enumerate(variants, 1):
        text = tomdum.for_voice(line, lang, spelling)
        print(f"{i}. {spelling:<12} {text}")
        voice.say(text)
        time.sleep(0.8)
    print(f"\nPut the best one in call_script.toml under [pronunciation] as  {lang} = \"...\"")


def check_voice(lang: str):
    """Say the same sentence with each ElevenLabs model and time it, so you can pick by speed and by ear."""
    from speech import ElevenLabsVoice
    import sounddevice as sd
    text = tomdum.for_voice(tomdum.lang_cfg(lang)["inbound_greeting"], lang)
    models = os.environ.get("ELEVENLABS_COMPARE_MODELS",
                            "eleven_v4_turbo,eleven_v3_conversational,eleven_v4,eleven_v3").split(",")
    print(f"Sentence: {text}\n")
    for m in [m.strip() for m in models if m.strip()]:
        v = ElevenLabsVoice(lang, model=m, quiet=True)
        t0, first, pcm = time.time(), None, b""
        try:
            r = v._request(text, m)
            if r.status_code >= 400:
                print(f"{m:<26} not available: {r.status_code} {r.text[:120]}")
                continue
            for chunk in r.iter_content(2400):
                first = first or time.time() - t0
                pcm += chunk
        except Exception as e:
            print(f"{m:<26} failed: {e}")
            continue
        print(f"{m:<26} first sound after {first:.2f}s, whole sentence {time.time() - t0:.2f}s  (playing...)")
        pcm = pcm[:len(pcm) - len(pcm) % 2]
        sd.play(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768, v.RATE, blocking=True)
        time.sleep(0.5)
    print("\nPut the one you like in .env as  ELEVENLABS_TTS_MODEL=...")


def pick_language(args) -> str:
    lang = args.lang or tomdum.SCRIPT["persona"].get("language", "en")
    if lang == "ne" and args.llm == "ollama":
        print("Note: small local models speak poor Nepali. For Nepali use --llm gemini (see README).")
    if lang == "ne" and args.tts not in ("elevenlabs", "piper", "mms") and not args.text:
        print("Note: Kokoro and the Windows voice can't speak Nepali (use elevenlabs, piper or mms); "
              "switching to English for this run.")
        lang = "en"
    return lang


class CallEnded(Exception):
    """The other side of a phone call hung up."""


def add_voice_args(p: argparse.ArgumentParser):
    """Options shared by the laptop test (this file) and the phone service (phone-bridge/phone_agent.py)."""
    p.add_argument("--lang", choices=["en", "ne"], help="language (default from call_script.toml)")
    p.add_argument("--llm", choices=["auto", "ollama", "gemini", "openai"], default=os.environ.get("LLM", "auto"),
                   help="the brain. auto (default) = Gemini, switching to the laptop's Ollama if Gemini fails "
                        "(order in LLM_ORDER). Or force one: gemini, ollama, openai")
    p.add_argument("--model", default="", help="model name (default qwen3:4b for Ollama, GEMINI_MODEL for Gemini)")
    p.add_argument("--llm-url", default=os.environ.get("OLLAMA_URL", ""),
                   help="Ollama address, e.g. http://192.168.0.X:11434 when Ollama runs on another machine")
    p.add_argument("--ctx", type=int, default=6144, help="Ollama context size (default 6144)")
    p.add_argument("--stt", choices=["auto", "whisper", "elevenlabs"], default=os.environ.get("STT", "auto"),
                   help="the ears. auto = ElevenLabs if ELEVENLABS_API_KEY is set, else Whisper on the GPU")
    p.add_argument("--whisper", default="small", help="Whisper size: base, small, medium, large-v3")
    p.add_argument("--tts", choices=["auto", "kokoro", "elevenlabs", "piper", "mms", "sapi"], default=os.environ.get("TTS", "auto"),
                   help="the voice. auto = ElevenLabs if ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID are set, else Kokoro")
    p.add_argument("--voice", default="am_michael", help="Kokoro voice, e.g. am_michael, am_adam, af_heart")
    p.add_argument("--voice-quality", choices=["int8", "full"], default="int8", help="Kokoro model size")
    p.add_argument("--speed", type=float, default=1.0, help="speaking speed")
    p.add_argument("--threshold", type=float, default=float(os.environ.get("SPEECH_THRESHOLD", "0.015")),
                   help="input level that counts as speech (default 0.015, or SPEECH_THRESHOLD in .env)")
    p.add_argument("--silence", type=float, default=float(os.environ.get("END_OF_TURN_SILENCE", "0.5")),
                   help="seconds of silence that mean you finished talking (default 0.5)")
    p.add_argument("--no-ack", action="store_true", help="don't say the short 'हजुर' right after you stop talking")


def resolve_auto(args):
    """Turn --stt/--tts/--llm 'auto' into a concrete choice from the keys in .env."""
    eleven = bool(os.environ.get("ELEVENLABS_API_KEY"))
    if args.stt == "auto":
        args.stt = "elevenlabs" if eleven else "whisper"
    if args.tts == "auto":
        args.tts = "elevenlabs" if eleven and os.environ.get("ELEVENLABS_VOICE_ID") else "kokoro"
    if args.llm == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        print("No GEMINI_API_KEY in .env yet, so using the local Ollama model for now.")
        args.llm = "ollama"


def make_parts(args, lang):
    """The brain, ears and voice. Made once; a phone service reuses them for every call."""
    llm = make_llm(args.llm, tomdum.TOOLS, tomdum.run_tool, args.model, args.llm_url, args.ctx)
    llm.warm_up()
    stt = None if args.text else make_stt(args.stt, args.whisper, lang)
    voice = None if args.text else make_voice(args.tts, lang, args.voice, args.speed, args.voice_quality)
    cfg = tomdum.lang_cfg(lang)
    if voice and hasattr(voice, "preload"):  # short phrases ready in advance, so they play instantly
        ack = "" if args.no_ack else cfg.get("ack", "")
        voice.preload(*[tomdum.for_voice(x, lang) for x in
                        (ack, cfg.get("wait_filler", ""), cfg.get("say_again", ""), cfg.get("are_you_there", ""))])
    return llm, stt, voice


def converse(args, kind: str, lang: str, brief, llm, stt, voice, line=None) -> list:
    """One whole conversation. Returns the messages.

    line is the phone line when Pujan is on a real call (phone-bridge/phone_agent.py), or None for the
    laptop's mic and speakers. A line has .active(): False once the other side has hung up."""
    messages = [{"role": "system", "content": tomdum.system_prompt(kind, lang, brief)}]
    opening = tomdum.opening_line(kind, lang, brief)
    started = time.time()
    cfg = tomdum.lang_cfg(lang)
    ack = "" if args.no_ack else cfg.get("ack", "")
    idle = float(getattr(args, "idle", 0) or 0) or None  # phone: seconds of silence before "are you there?"

    def speak(sentence):
        print(f"Pujan: {sentence}")
        if voice:
            voice.say(tomdum.for_voice(sentence, lang))

    def finish_speaking():
        if voice:
            voice.done()

    filler = cfg.get("wait_filler", "")
    if filler and hasattr(llm, "on_wait"):
        llm.on_wait = lambda: speak(filler)

    turn = {}  # timings of the current turn
    stop = (lambda: not line.active()) if line else None
    for part in (llm, stt, voice):  # open the connections to Gemini / ElevenLabs now, not on the first turn
        if hasattr(part, "prewarm"):
            part.prewarm()

    def record(max_wait=None):
        print("(your turn, speak now ...)" if not line else "(listening ...)")
        audio = record_utterance(args.threshold, args.silence, stop=stop, max_wait=max_wait)
        if line and not line.active():
            raise CallEnded()
        return audio

    def listen(max_wait=None):
        """What the other side said; "" if nothing understood; None if they said nothing for max_wait s."""
        if args.text:
            return tomdum.fix_heard(input("You: ").strip())
        return understand(record(max_wait))

    def understand(audio, say_ack=True):
        if not len(audio):
            return None
        t0 = time.time()
        if say_ack and ack and voice:
            voice.say(tomdum.for_voice(ack, lang))  # instant "हजुर" while we transcribe and think
        raw = stt.transcribe(audio, lang)
        heard = tomdum.fix_heard(raw)
        fixed = f"   (heard '{raw}')" if raw != heard else ""
        turn["stt"] = time.time() - t0
        print(f"{'Caller' if line else 'You'}: {heard}   [stt {turn['stt']:.1f}s]{fixed}")
        return heard

    silent = 0
    try:
        if kind == "outbound":
            if line:
                print(f"Waiting for {brief['name']} to say hello ...")
            else:
                print(f"Calling {brief['name']} ... you are the owner: answer with 'Hello?'")
            hello_wait = float(getattr(args, "hello_wait", 0) or 0) or None
            if args.text:
                first = listen(max_wait=hello_wait)
                if first:
                    messages.append({"role": "user", "content": first})
            else:
                # Speak the instant their "hello" ends: the opening was made while the phone rang
                # (phone_agent preloads it), and their hello is transcribed while Pujan is talking.
                hello = record(max_wait=hello_wait)
                messages.append({"role": "assistant", "content": opening})
                speak(opening)
                first = understand(hello, say_ack=False) if len(hello) else None
                turn.pop("stt", None)  # the hello isn't a turn: keep it out of the first timing line
                if first:
                    messages.insert(-1, {"role": "user", "content": first})
                finish_speaking()
        if kind != "outbound" or args.text:
            # The opening line is fixed (from call_script.toml): instant, and always includes the AI disclosure.
            messages.append({"role": "assistant", "content": opening})
            speak(opening)
            finish_speaking()

        while True:
            heard = listen(max_wait=idle)
            if heard is None:  # silence on the phone line
                silent += 1
                if silent >= 3:
                    print("Nobody has spoken for a while; ending the call.")
                    break
                speak(cfg.get("are_you_there") or cfg.get("say_again", "Hello?"))
                finish_speaking()
                continue
            if not heard:
                continue
            silent = 0
            messages.append({"role": "user", "content": heard})
            t0 = time.time()
            timing = []

            def on_sentence(sentence):
                if not timing:
                    timing.append(time.time() - t0)
                    if voice and hasattr(voice, "start_turn"):
                        voice.start_turn()
                speak(sentence)

            before = len(messages)
            try:
                _, ended = llm.chat(messages, on_sentence)
            except RuntimeError as e:
                if args.llm != "auto" and ("key" in str(e).lower() or "404" in str(e)):
                    raise  # a setup problem: stop the call and explain
                # A slow or failed reply: apologise and let the caller say it again, instead of hanging up.
                print(f"   [{e}]")
                del messages[before - 1:]  # forget the unanswered turn
                speak(cfg.get("say_again", "Sorry, could you say that again?"))
                finish_speaking()
                continue
            finish_speaking()
            report_status(llm, stt, voice)
            parts, wait = [], 0.0
            if "stt" in turn:
                stt_s = turn.pop("stt")
                parts += [f"end-of-turn wait {args.silence:.1f}s", f"speech-to-text {stt_s:.1f}s"]
                wait += args.silence + stt_s
            if timing:
                parts.append(f"brain first words {timing[0]:.1f}s")
                wait += timing[0]
            first_sound = getattr(voice, "first_audio", None)
            if first_sound is not None:
                parts.append(f"voice first sound {first_sound:.1f}s")
                wait += first_sound
            parts.append(f"=> about {wait:.1f}s from you stopping to Pujan answering")
            print("   [" + " | ".join(parts) + "]")
            if ended:
                print("Call ended.")
                break
    except CallEnded:
        print("The other side hung up.")
    except (KeyboardInterrupt, EOFError):
        print("\nCall hung up.")
        if line:
            raise  # Ctrl+C on the phone service stops the service (after the log is saved)
    except RuntimeError as e:  # e.g. a wrong API key: show the reason without a long traceback
        print(f"\nCall stopped: {e}")
        if "key" in str(e).lower():
            print(describe_key("GEMINI_API_KEY" if "Gemini" in str(e) else "ELEVENLABS_API_KEY"))
            print("Test your keys with:  python agent.py --check-keys")
    finally:
        save_log(kind, messages, started, lang)
    return messages


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outbound", metavar="BUSINESS", help="simulate a marketing call to this business (name or id)")
    p.add_argument("--targets", action="store_true", help="list businesses worth calling, then exit")
    p.add_argument("--check-keys", action="store_true", help="test the Gemini and ElevenLabs keys, then exit")
    p.add_argument("--try-names", action="store_true",
                   help="say the brand name in each spelling from call_script.toml, to pick the best one")
    p.add_argument("--area", default="", help="with --targets: only this area")
    p.add_argument("--category", default="", help="with --targets: only this category")
    p.add_argument("--include-claimed", action="store_true", help="with --targets: include claimed businesses")
    p.add_argument("--limit", type=int, default=20, help="with --targets: how many")
    p.add_argument("--text", action="store_true", help="type instead of speaking")
    add_voice_args(p)
    p.add_argument("--check-local-speech", action="store_true",
                   help="compare the laptop's own Nepali voices (Piper, MMS) and ears (Whisper) with ElevenLabs")
    p.add_argument("--record", action="store_true", help="with --check-local-speech: also test with your own voice")
    p.add_argument("--check-voice", action="store_true",
                   help="compare ElevenLabs voice models: delay before the first sound, and how they sound")
    args = p.parse_args()

    if args.targets:
        return show_targets(args)
    if args.check_keys:
        return check_keys()
    if args.check_local_speech:
        import check_local_speech
        return check_local_speech.main(args.record)

    resolve_auto(args)
    lang = pick_language(args)
    if args.try_names:
        return try_names(args, lang)
    if args.check_voice:
        return check_voice(lang)
    kind = "outbound" if args.outbound else "inbound"
    brief = None
    if args.outbound:
        brief = tomdum.get_brief(args.outbound)
        if tomdum.on_do_not_call(brief):
            raise SystemExit(f"{brief['name']} is on the do-not-call list. Not calling.")
        tomdum.CURRENT_CALL.update(business_id=brief.get("id"), business=brief["name"],
                                   phone=brief.get("phone"), url=brief.get("url"))
        print(f"Call brief from {brief.get('source')}:")
        for point in brief.get("talking_points", []):
            print(f"  - {point}")

    llm, stt, voice = make_parts(args, lang)
    converse(args, kind, lang, brief, llm, stt, voice)


if __name__ == "__main__":
    main()
