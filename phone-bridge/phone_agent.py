"""Pujan on real phone calls: the home server answers and places calls through the call phone (Galaxy J2 or Huawei P smart).

    caller's voice: phone headset out -> server mic-in (pink)  -> ears (speech-to-text)
    Pujan's voice:   voice (text-to-speech) -> server line-out (green) -> phone headset mic
    call control:   ADB over the USB cable (phone.py)

The conversation itself is the same code as the laptop test (../laptop-voice-test/agent.py), so
call_script.toml, knowledge/ and the tools work the same here.

    python phone_agent.py --check                    # phone, sound devices and keys, no call
    python phone_agent.py --watch                    # print the phone's call state; ring it to see detection
    python phone_agent.py --levels                   # input level on the line, to set SPEECH_THRESHOLD
    python phone_agent.py --line-test                # answer one call, tone + record + playback, no AI
    python phone_agent.py --serve --once             # answer ONE incoming call, then exit (first test)
    python phone_agent.py --serve                    # answer every call; what the systemd service runs
    python phone_agent.py --outbound "Glow Salon"    # call one listed business (queued if the service runs)

While --serve runs, a small private API on 127.0.0.1:8103 (PHONE_API_PORT) lets the TomDum admin panel
queue a call ("Call with Pujan"). It needs PHONE_INTERNAL_KEY in .env and runs the same checks as --outbound.

Outbound calls only go to businesses listed on Tomdum, never to anyone on the do-not-call list,
only inside CALL_HOURS, not twice within RECALL_DAYS, and Pujan always says he is an AI assistant.
"""
import argparse
import fcntl
import hmac
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent / "laptop-voice-test"
os.environ.setdefault("PUJA_ENV", str(HERE / ".env"))  # agent.py reads this .env (keys + phone settings)
sys.path.insert(0, str(AGENT_DIR))

import agent  # noqa: E402  (loads .env)
import speech  # noqa: E402
import puja_settings  # noqa: E402  (admin panel switches)
import tomdum  # noqa: E402
from phone import IDLE, IN_CALL, RINGING, Phone, PhoneError, clean_number  # noqa: E402

QUEUE = HERE / "queue"        # outbound calls waiting for the running service
LOCK = HERE / ".phone.lock"   # only one program drives the phone at a time
CALLS_LOG = "outbound_calls.jsonl"  # in laptop-voice-test/, next to the do-not-call list


def log(msg: str):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# ---------------------------------------------------------------- outbound rules

def in_call_hours() -> bool:
    start, end = (int(x) for x in os.environ.get("CALL_HOURS", "10-18").split("-"))
    return start <= time.localtime().tm_hour < end


def why_not_call(brief: dict, again: bool = False) -> str | None:
    """A reason not to call this business, or None if it's fine."""
    if tomdum.on_do_not_call(brief):
        return f"{brief['name']} is on the do-not-call list"
    if not brief.get("phone"):
        return f"{brief['name']} has no phone number on Tomdum"
    try:
        clean_number(brief["phone"])
    except PhoneError as e:
        return str(e)
    if not in_call_hours():
        return f"it's outside calling hours (CALL_HOURS={os.environ.get('CALL_HOURS', '10-18')})"
    days = float(os.environ.get("RECALL_DAYS", "7"))
    if not again:
        for row in tomdum.read_jsonl(CALLS_LOG):
            if row.get("business_id") == brief.get("id") and \
                    time.time() - row.get("ts", 0) < days * 86400:
                return f"{brief['name']} was already called on {row.get('time')} (use --again to call anyway)"
    return None


def record_attempt(brief: dict, result: str, seconds: float = 0):
    tomdum.append_jsonl(CALLS_LOG, {"ts": time.time(), "business_id": brief.get("id"), "business": brief["name"],
                                    "phone": brief.get("phone"), "result": result, "seconds": round(seconds)})


# ---------------------------------------------------------------- one call

def apply_mode(parts) -> str:
    """Free / demo from the admin panel, applied at the start of every call. Free: the laptop brain
    first (Gemini only if it is down), piper's voice and Whisper's ears instead of ElevenLabs."""
    mode = puja_settings.load()["phone_mode"]
    llm, stt, voice = parts
    puja_settings.apply_brain_order(llm, mode)
    free = mode == "free"
    if hasattr(voice, "force_backup"):
        voice.force_backup = free and getattr(voice, "backup", None) is not None
    if hasattr(stt, "force_local"):
        stt.force_local = free
    backup = getattr(voice, "backup", None)
    if backup is not None and hasattr(backup, "set_speaker"):  # the Nepali voice picked in the admin panel
        backup.set_speaker(puja_settings.load()["piper_speaker"])
    return mode


def handle_incoming(phone: Phone, parts, args, lang: str):
    number = phone.number
    log(f"Incoming call from {number or 'a hidden number'} ({apply_mode(parts)} mode)")
    time.sleep(args.ring_delay)  # let it ring a moment, like a person picking up
    if phone.read()["state"] != RINGING:
        log("It stopped ringing before we answered.")
        return
    if not phone.answer():
        log("Could not answer the call (try ANSWER_KEYS in .env, see README).")
        return
    log("Answered.")
    tomdum.CURRENT_CALL.clear()
    if number:
        tomdum.CURRENT_CALL["phone"] = number
    try:
        time.sleep(0.6)  # the audio path needs a moment after pickup
        agent.converse(args, "inbound", lang, None, *parts, line=phone)
    finally:
        phone.hang_up()
        log("Call finished. Waiting for the next one.")


def find_brief(target: str, info: dict | None = None) -> dict:
    """The call brief from the brief API (or businesses.json); if neither knows the business and the
    admin panel sent its details, a thin brief from those. Raises SystemExit if nothing works."""
    try:
        return tomdum.get_brief(target)
    except SystemExit:
        if info and info.get("name") and info.get("id") == target:
            return tomdum.brief_from_admin(info)
        raise


def place_call(phone: Phone, parts, args, lang: str, target: str, again: bool, info: dict | None = None):
    brief = find_brief(target, info)
    reason = why_not_call(brief, again)
    if reason:
        log(f"Not calling: {reason}.")
        return
    number = clean_number(brief["phone"])
    tomdum.CURRENT_CALL.clear()
    tomdum.CURRENT_CALL.update(business_id=brief.get("id"), business=brief["name"],
                               phone=brief["phone"], url=brief.get("url"))
    # Get everything ready while it rings: the opening line's audio (ElevenLabs, or piper if that
    # fails) and warm connections to Gemini, ElevenLabs and speech-to-text, so Pujan speaks the
    # moment they say hello instead of waiting for the voice to be made.
    log(f"{apply_mode(parts).capitalize()} mode for this call.")
    opening = tomdum.for_voice(tomdum.opening_line("outbound", lang, brief), lang)
    voice = parts[2]
    ready = threading.Thread(target=prepare_call, args=(parts, opening), daemon=True)
    ready.start()
    log(f"Dialing {brief['name']} at {number} ...")
    started = time.time()
    try:
        phone.dial(number)
        picked = phone.wait_answered(args.ring_timeout)
        if picked is False:
            log("No answer (or busy / rejected).")
            record_attempt(brief, "no answer")
            return
        if picked is None:
            log("This phone doesn't report when the other side picks up; listening for their 'hello'.")
            args.hello_wait = args.ring_timeout
        else:
            log("They picked up.")
            # most people say hello within a second or two; if they don't, Pujan speaks first
            args.hello_wait = float(os.environ.get("HELLO_WAIT", "2.5"))
        ready.join(timeout=5)  # normally finished long before they pick up
        messages = agent.converse(args, "outbound", lang, brief, *parts, line=phone)
        spoke = any(m["role"] == "user" for m in messages)
        record_attempt(brief, "talked" if spoke else "answered, silent", time.time() - started)
    finally:
        phone.hang_up()
        if voice is not None and hasattr(voice, "forget"):
            voice.forget(opening)
        log("Hung up.")


def prepare_call(parts, opening: str):
    t0 = time.time()
    for part in parts:
        if part is not None and hasattr(part, "prewarm"):
            try:
                part.prewarm()
            except Exception:  # noqa: BLE001  warming up is only an optimisation
                pass
    voice = parts[2]
    if voice is not None and hasattr(voice, "preload"):
        voice.preload(opening)
        log(f"Opening line ready ({time.time() - t0:.1f}s).")


# ---------------------------------------------------------------- the service

def take_lock(wait: bool):
    f = open(LOCK, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        f.close()
        return None
    return f


def next_queued():
    QUEUE.mkdir(exist_ok=True)
    files = sorted(QUEUE.glob("*.json"))
    if not files:
        return None
    job = json.loads(files[0].read_text(encoding="utf-8"))
    files[0].unlink()
    return job


def queued_jobs() -> list[dict]:
    QUEUE.mkdir(exist_ok=True)
    out = []
    for f in sorted(QUEUE.glob("*.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return out


def queue_call(brief: dict, again: bool, by: str, info: dict | None = None) -> int:
    """Hand a call to the running service. Returns its place in the queue (1 = next)."""
    QUEUE.mkdir(exist_ok=True)
    target = brief.get("id") or brief["name"]
    job = {"target": target, "again": again, "business": brief["name"], "by": by, "time": time.strftime("%Y-%m-%d %H:%M"),
           "info": info}  # the admin panel's details, used if the brief API is down when it dials
    tmp = QUEUE / f".{uuid.uuid4().hex}.tmp"  # write then rename, so the service never reads half a file
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    tmp.rename(QUEUE / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.json")
    tomdum.append_jsonl("outbound_requests.jsonl", {"business_id": brief.get("id"), "business": brief["name"],
                                                    "by": by, "again": again})
    return len(queued_jobs())


# ---------------------------------------------------------------- private API for the admin panel

MAX_QUEUE = 20


def call_api(phone: Phone):
    """127.0.0.1-only API so the TomDum admin panel can queue calls. Off without PHONE_INTERNAL_KEY.

    POST /call   {"business_id": "...", "again": false, "requested_by": "admin@..."}
                 202 queued | 409 refused, with the reason (do-not-call, hours, called recently ...)
    GET  /calls?business_id=...   recent attempts, do-not-call status, whether one is queued
    GET  /health
    """
    key = os.environ.get("PHONE_INTERNAL_KEY", "")
    port = int(os.environ.get("PHONE_API_PORT", "8103"))
    if not key:
        log("Call API off (no PHONE_INTERNAL_KEY in .env): the admin panel can't queue calls.")
        return None

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            if hmac.compare_digest(self.headers.get("X-Internal-Key", ""), key):
                return True
            self._send(401, {"error": "wrong internal key"})
            return False

        def log_message(self, *_):  # keep the call log readable
            pass

        def _brief(self, business_id: str, info: dict | None = None):
            try:
                return find_brief(business_id, info), None
            except SystemExit as e:
                return None, str(e)

        def do_GET(self):
            if not self._authorised():
                return
            url = urlparse(self.path)
            if url.path == "/health":
                return self._send(200, {"ok": True, "phone_state": phone.state, "in_call_hours": in_call_hours(),
                                        "call_hours": os.environ.get("CALL_HOURS", "10-18"),
                                        "queued": len(queued_jobs())})
            if url.path == "/calls":
                q = parse_qs(url.query)
                bid = (q.get("business_id") or [""])[0]
                if not bid:
                    return self._send(400, {"error": "business_id is required"})
                try:
                    info = json.loads((q.get("info") or ["null"])[0])
                except ValueError:
                    info = None
                brief, err = self._brief(bid, info if isinstance(info, dict) else None)
                attempts = [{k: r.get(k) for k in ("time", "result", "seconds")}
                            for r in tomdum.read_jsonl(CALLS_LOG) if r.get("business_id") == bid][-10:][::-1]
                return self._send(200, {
                    "attempts": attempts,
                    "queued": any(j.get("target") == bid for j in queued_jobs()),
                    "do_not_call": bool(brief and tomdum.on_do_not_call(brief)),
                    "would_refuse": why_not_call(brief) if brief else err,
                    "talking_points": (brief or {}).get("talking_points", []),
                    "in_call_hours": in_call_hours()})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorised():
                return
            if urlparse(self.path).path != "/call":
                return self._send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 4096)) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad JSON"})
            bid = str(body.get("business_id") or "").strip()
            if not bid:
                return self._send(400, {"error": "business_id is required"})
            info = body.get("business") if isinstance(body.get("business"), dict) else None
            brief, err = self._brief(bid, info)
            if not brief:
                return self._send(404, {"queued": False, "reason": err})
            again = body.get("again") is True
            reason = why_not_call(brief, again)  # the same checks as --outbound, and again when it dials
            if not reason and not puja_settings.load()["phone"]:
                reason = "the phone agent is switched off in Pujan settings"
            if not reason and any(j.get("target") == (brief.get("id") or brief["name"]) for j in queued_jobs()):
                reason = f"{brief['name']} is already waiting in the queue"
            if not reason and len(queued_jobs()) >= MAX_QUEUE:
                reason = f"the queue is full ({MAX_QUEUE} calls); try again later"
            if reason:
                return self._send(409, {"queued": False, "reason": reason})
            pos = queue_call(brief, again, str(body.get("requested_by") or "admin panel")[:100], info)
            log(f"Call to {brief['name']} queued from the admin panel (position {pos}).")
            self._send(202, {"queued": True, "position": pos, "business": brief["name"],
                             "busy": phone.state != IDLE})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="call-api").start()
    log(f"Call API on 127.0.0.1:{port} (admin panel 'Call with Pujan').")
    return server


def serve(args, lang: str):
    lock = take_lock(wait=False)
    if lock is None:
        raise SystemExit("Another copy is already using the phone (is the service running? "
                         "sudo systemctl stop tomdum-phone)")
    phone = Phone()
    log(f"Phone: {phone.check()}")
    phone.watch()
    parts = agent.make_parts(args, lang)
    if not args.once:
        call_api(phone)
    log("Pujan is ready. Waiting for calls." + (" (one call, then exit)" if args.once else ""))
    was_on = True
    while True:
        try:
            on = puja_settings.load()["phone"]
            if on != was_on:
                log("Switched " + ("on" if on else "off: calls ring through to a person, queued calls wait")
                    + " from the admin panel.")
                was_on = on
            if not on:
                time.sleep(0.5)
                continue
            if phone.state == RINGING:
                handle_incoming(phone, parts, args, lang)
                if args.once:
                    return
            elif phone.state == IDLE and not args.once:
                job = next_queued()
                if job:
                    place_call(phone, parts, args, lang, job["target"], job.get("again", False), job.get("info"))
            time.sleep(0.3)
        except KeyboardInterrupt:
            phone.hang_up()
            raise
        except PhoneError as e:
            log(f"Phone problem: {e}. Retrying in 5 s.")
            time.sleep(5)
        except SystemExit as e:  # e.g. business not found for a queued call
            log(str(e))
        except Exception:  # noqa: BLE001  one bad call must not stop the service
            traceback.print_exc()
            try:
                phone.hang_up()
            except PhoneError:
                pass
            time.sleep(2)


def outbound(args, lang: str):
    brief = tomdum.get_brief(args.outbound)
    reason = why_not_call(brief, args.again)
    if reason:
        raise SystemExit(f"Not calling: {reason}.")
    print(f"{brief['name']} ({brief.get('area', '')}), phone {brief['phone']}. Brief from {brief.get('source')}:")
    for point in brief.get("talking_points", []):
        print(f"  - {point}")
    if not args.yes and input("Call them now? Type yes: ").strip().lower() != "yes":
        raise SystemExit("Not calling.")
    lock = take_lock(wait=False)
    if lock is None:  # the service owns the phone: hand the call to it
        QUEUE.mkdir(exist_ok=True)
        queue_call(brief, args.again, "command line")
        print("The phone service is running, so the call is queued; it dials when the line is free.\n"
              "Follow it with:  journalctl -u tomdum-phone -f")
        return
    phone = Phone()
    log(f"Phone: {phone.check()}")
    phone.watch()
    parts = agent.make_parts(args, lang)
    place_call(phone, parts, args, lang, brief.get("id") or brief["name"], args.again)


# ---------------------------------------------------------------- checks

def watch(seconds: float):
    phone = Phone()
    print(f"Phone: {phone.check()}")
    print("Printing the call state when it changes. Call the phone from your mobile, answer and hang up,\n"
          "or dial out from it, to see what it reports. Ctrl+C to stop.\n")
    last, end = None, time.time() + seconds
    while time.time() < end:
        r = phone.read()
        precise = r["precise"]
        now = (r["state"], r["number"], precise, r["telecom"])
        if now != last:
            p = f"{precise} ({precise_name(precise)})" if precise is not None else "not reported"
            log(f"state={r['state']:<8} number={r['number'] or '-':<14} precise={p:<16} telecom={r['telecom'] or '-'}")
            last = now
        time.sleep(0.5)


def precise_name(precise):
    from phone import PRECISE
    return PRECISE.get(precise, "?")


def line_test(args):
    """Answer one incoming call and test the sound both ways, with no AI (like the bench test)."""
    import numpy as np
    phone = Phone()
    print(f"Phone: {phone.check()}\nCall the phone now ...")
    while phone.read()["state"] != RINGING:
        time.sleep(0.3)
    time.sleep(args.ring_delay)
    for k in os.environ.get("ANSWER_KEYS", "KEYCODE_CALL,KEYCODE_HEADSETHOOK").split(","):
        phone.key(k.strip())
        if phone._wait_for(IN_CALL, 3):
            log(f"Answered with {k.strip()}.")
            break
        log(f"{k.strip()} did not answer.")
    else:
        raise SystemExit("Could not answer.")
    try:
        r = phone.read()
        log(f"In call: precise={r['precise']} telecom={r['telecom']}")
        time.sleep(1)
        t = np.arange(2 * 24000) / 24000
        log("Playing a 2 second tone at 24 kHz (Pujan's voice path). Listen on your mobile.")
        speech.play((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 24000)
        if os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID"):
            lang = tomdum.SCRIPT["persona"].get("language", "en")
            log("Now Pujan's real voice (ElevenLabs) says his greeting. Listen on your mobile.")
            v = speech.ElevenLabsVoice(lang)
            v.say(tomdum.for_voice(tomdum.lang_cfg(lang)["inbound_greeting"], lang))
            v.done()
        log("Now talk on your mobile for 6 seconds ...")
        stream, rate, ch = speech.open_stream("input", speech.RATE)
        with stream:
            rec, _ = stream.read(int(rate * 6))
        mono = rec[:, 0]
        quiet = float(np.sqrt(np.mean(mono[: int(rate * 0.5)] ** 2)))
        level = float(np.sqrt(np.mean(mono ** 2)))
        log(f"Recorded at {rate} Hz: peak {float(np.abs(mono).max()):.3f}, average level {level:.4f} "
            f"(SPEECH_THRESHOLD is {args.threshold}). Peak under 0.02 = no sound came in.")
        log("Playing your recording back into the call.")
        speech.play(mono, rate)
    finally:
        phone.hang_up()
        log("Hung up.")


def check(args, lang: str):
    ok = True
    try:
        print(f"Phone: {Phone().check()}")
    except PhoneError as e:
        ok = False
        print(f"Phone: PROBLEM: {e}")
    for kind, rate in (("input", speech.RATE), ("output", 24000)):
        try:
            s, got, ch = speech.open_stream(kind, rate)
            s.close()
            print(f"Sound {kind}: OK ({got} Hz, {ch} channel(s))")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"Sound {kind}: PROBLEM: {e}")
    print(f"Language: {lang}. Calling hours now: {'yes' if in_call_hours() else 'no'} "
          f"(CALL_HOURS={os.environ.get('CALL_HOURS', '10-18')})")
    agent.check_keys()
    print("\nAll good." if ok else "\nFix the problems above first.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--serve", action="store_true", help="answer incoming calls (and place queued outbound calls)")
    p.add_argument("--once", action="store_true", help="with --serve: handle one incoming call, then exit")
    p.add_argument("--outbound", metavar="BUSINESS", help="call one business listed on Tomdum (name or id)")
    p.add_argument("--yes", action="store_true", help="with --outbound: don't ask before dialing")
    p.add_argument("--again", action="store_true", help="with --outbound: call even if called recently")
    p.add_argument("--check", action="store_true", help="check the phone, sound devices and API keys")
    p.add_argument("--watch", action="store_true", help="print the phone's call state as it changes")
    p.add_argument("--levels", action="store_true", help="print the line input level for 20 s")
    p.add_argument("--line-test", action="store_true",
                   help="answer one incoming call, play a tone, record you, play it back (no AI)")
    p.add_argument("--list-devices", action="store_true", help="list sound devices")
    p.add_argument("--ring-delay", type=float, default=float(os.environ.get("RING_DELAY", "2")),
                   help="seconds to let an incoming call ring before answering (default 2)")
    p.add_argument("--ring-timeout", type=float, default=float(os.environ.get("RING_TIMEOUT", "40")),
                   help="seconds to wait for an outbound call to be picked up (default 40)")
    p.add_argument("--idle", type=float, default=float(os.environ.get("IDLE_SECONDS", "12")),
                   help="seconds of silence before Pujan asks 'are you there?' (3 times = hang up)")
    agent.add_voice_args(p)
    p.set_defaults(text=False, hello_wait=float(os.environ.get("HELLO_WAIT", "2.5")))
    args = p.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if args.watch:
        return watch(3600)
    if args.line_test:
        return line_test(args)
    if args.levels:
        print("Stay quiet for a few seconds, then talk on the call. Set SPEECH_THRESHOLD in .env\n"
              "between the quiet level and the talking level (about 3x the quiet level).")
        return speech.line_levels(20)

    agent.resolve_auto(args)
    lang = agent.pick_language(args)
    if args.check:
        return check(args, lang)
    if args.outbound:
        return outbound(args, lang)
    if args.serve:
        return serve(args, lang)
    p.print_help()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
