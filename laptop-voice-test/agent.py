"""Tomdum phone agent "Ravi": receptionist for inbound calls, marketing officer for outbound calls.

For now the "phone" is the laptop's mic and speakers (a headset works best). Later the
phone bridge on the server replaces them; everything else stays the same.

    mic -> ears (speech-to-text) -> brain (LLM + Tomdum tools) -> mouth (text-to-speech) -> speakers

    python agent.py                                   # inbound: someone calls Tomdum, Ravi answers
    python agent.py --outbound "Glow Salon"           # outbound: Ravi calls a listed business, you play the owner
    python agent.py --targets --area Baneshwor        # who should we call? (unclaimed businesses with a phone)
    python agent.py --text                            # type instead of speaking, for quick tests

Files you edit without touching code:
    call_script.toml       persona (Ravi), language, opening lines, the call steps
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


def load_env(path: Path = HERE / ".env") -> None:
    """Read KEY=value lines from .env (API keys) into the environment."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


load_env()  # before importing modules that read settings

import tomdum  # noqa: E402
from llm import make_llm, strip_thinking  # noqa: E402
from speech import make_stt, make_voice, record_utterance  # noqa: E402


def save_log(kind: str, messages: list, started: float, lang: str):
    log_dir = HERE / "calls"
    log_dir.mkdir(exist_ok=True)
    turns = [{"role": m["role"], "text": strip_thinking(m.get("content", ""))} for m in messages
             if m["role"] in ("user", "assistant") and m.get("content")]
    path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}.json"
    path.write_text(json.dumps({"type": kind, "language": lang, "business": tomdum.CURRENT_CALL.get("business"),
                                "business_id": tomdum.CURRENT_CALL.get("business_id"),
                                "seconds": round(time.time() - started), "transcript": turns},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Call log saved to {path}")


def show_targets(args):
    rows = tomdum.call_list(args.area, args.category, unclaimed=not args.include_claimed, limit=args.limit)
    blocked = {r.get("business_id") for r in tomdum.read_jsonl("do_not_call.jsonl")}
    for r in rows:
        flag = "  DO NOT CALL" if r["id"] in blocked else ""
        print(f"{r['id']}  {r['name']:<35} {r['category']:<25} {r['area']:<15} {r['phone']:<12} "
              f"{'claimed' if r['claimed'] else 'unclaimed'}, {r['reviews']} reviews{flag}")
    print(f"\nCall one with:  python agent.py --outbound <id or exact name>")


def pick_language(args) -> str:
    lang = args.lang or tomdum.SCRIPT["persona"].get("language", "en")
    if lang == "ne" and args.llm == "ollama":
        print("Note: small local models speak poor Nepali. For Nepali use --llm gemini (see README).")
    if lang == "ne" and args.tts != "elevenlabs" and not args.text:
        print("Note: only the ElevenLabs voice speaks Nepali; switching to English for this run.")
        lang = "en"
    return lang


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outbound", metavar="BUSINESS", help="simulate a marketing call to this business (name or id)")
    p.add_argument("--targets", action="store_true", help="list businesses worth calling, then exit")
    p.add_argument("--area", default="", help="with --targets: only this area")
    p.add_argument("--category", default="", help="with --targets: only this category")
    p.add_argument("--include-claimed", action="store_true", help="with --targets: include claimed businesses")
    p.add_argument("--limit", type=int, default=20, help="with --targets: how many")
    p.add_argument("--text", action="store_true", help="type instead of speaking")
    p.add_argument("--lang", choices=["en", "ne"], help="language (default from call_script.toml)")
    p.add_argument("--llm", choices=["ollama", "gemini", "openai"], default=os.environ.get("LLM", "gemini"),
                   help="the brain: Google Gemini (default), local Ollama, or another OpenAI-compatible API")
    p.add_argument("--model", default="", help="model name (default qwen3:4b for Ollama, GEMINI_MODEL for Gemini)")
    p.add_argument("--llm-url", default=os.environ.get("OLLAMA_URL", ""),
                   help="Ollama address, e.g. http://192.168.0.X:11434 when Ollama runs on another machine")
    p.add_argument("--ctx", type=int, default=6144, help="Ollama context size (default 6144)")
    p.add_argument("--stt", choices=["auto", "whisper", "elevenlabs"], default=os.environ.get("STT", "auto"),
                   help="the ears. auto = ElevenLabs if ELEVENLABS_API_KEY is set, else Whisper on the GPU")
    p.add_argument("--whisper", default="small", help="Whisper size: base, small, medium, large-v3")
    p.add_argument("--tts", choices=["auto", "kokoro", "elevenlabs", "sapi"], default=os.environ.get("TTS", "auto"),
                   help="the voice. auto = ElevenLabs if ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID are set, else Kokoro")
    p.add_argument("--voice", default="am_michael", help="Kokoro voice, e.g. am_michael, am_adam, af_heart")
    p.add_argument("--voice-quality", choices=["int8", "full"], default="int8", help="Kokoro model size")
    p.add_argument("--speed", type=float, default=1.0, help="speaking speed")
    p.add_argument("--threshold", type=float, default=0.015, help="mic level that counts as speech")
    args = p.parse_args()

    if args.targets:
        return show_targets(args)

    eleven = bool(os.environ.get("ELEVENLABS_API_KEY"))
    if args.stt == "auto":
        args.stt = "elevenlabs" if eleven else "whisper"
    if args.tts == "auto":
        args.tts = "elevenlabs" if eleven and os.environ.get("ELEVENLABS_VOICE_ID") else "kokoro"
    if args.llm == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        print("No GEMINI_API_KEY in .env yet, so using the local Ollama model for now.")
        args.llm = "ollama"

    lang = pick_language(args)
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

    llm = make_llm(args.llm, tomdum.TOOLS, tomdum.run_tool, args.model, args.llm_url, args.ctx)
    llm.warm_up()
    stt = None if args.text else make_stt(args.stt, args.whisper, lang)
    voice = None if args.text else make_voice(args.tts, lang, args.voice, args.speed, args.voice_quality)

    messages = [{"role": "system", "content": tomdum.system_prompt(kind, lang, brief)}]
    opening = tomdum.opening_line(kind, lang, brief)
    started = time.time()

    def speak(sentence):
        print(f"Ravi: {sentence}")
        if voice:
            voice.say(sentence)

    def listen() -> str:
        if args.text:
            return input("You: ").strip()
        print("(your turn, speak now ...)")
        audio = record_utterance(args.threshold)
        t0 = time.time()
        heard = stt.transcribe(audio, lang)
        print(f"You: {heard}   [stt {time.time() - t0:.1f}s]")
        return heard

    try:
        if kind == "outbound":
            print(f"Calling {brief['name']} ... you are the owner: answer with 'Hello?'")
            first = listen()
            if first:
                messages.append({"role": "user", "content": first})
        # The opening line is fixed (from call_script.toml): instant, and always includes the AI disclosure.
        messages.append({"role": "assistant", "content": opening})
        speak(opening)
        if voice:
            voice.done()

        while True:
            heard = listen()
            if not heard:
                continue
            messages.append({"role": "user", "content": heard})
            t0 = time.time()
            timing = []

            def on_sentence(sentence):
                if not timing:
                    timing.append(time.time() - t0)
                    print(f"   [first words after {timing[0]:.1f}s]")
                speak(sentence)

            _, ended = llm.chat(messages, on_sentence)
            if voice:
                voice.done()
            if ended:
                print("Call ended.")
                break
    except (KeyboardInterrupt, EOFError):
        print("\nCall hung up.")
    finally:
        save_log(kind, messages, started, lang)


if __name__ == "__main__":
    main()
