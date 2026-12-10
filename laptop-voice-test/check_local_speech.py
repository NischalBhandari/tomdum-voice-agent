"""How good are the laptop's own Nepali ears and voice, next to ElevenLabs?

    python agent.py --check-local-speech            # voices + hearing, on the same sentences
    python agent.py --check-local-speech --record   # also read 3 sentences aloud into the mic

What it does
  1. Says the same Nepali sentences with every voice it can load: ElevenLabs (if the key is set),
     Piper ne_NP and Meta MMS (if installed). Saves them as WAV files in speech_samples/ so you
     can listen and compare, and times how fast each one is.
  2. Puts every one of those recordings through both "ears": ElevenLabs Scribe and Whisper on
     this laptop, and scores how many characters each got wrong (CER, lower is better).
       - Scribe on a voice's audio = how understandable that voice is.
       - Whisper vs Scribe on the ElevenLabs audio = how much worse the local ears are.
  3. With --record you read sentences into the mic, which is the honest test for the ears,
     because a phone caller is a real person, not a synthetic voice.
Writes everything to speech_samples/report.txt as well.
"""
import os
import re
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

import speech

HERE = Path(__file__).parent
OUT = HERE / "speech_samples"

SENTENCES = [
    "नमस्ते, म टमडमबाट पूजा बोल्दै छु।",
    "तपाईंको व्यवसायको नाम र ठेगाना भन्नुहोस् न।",
    "बानेश्वरमा राम्रो मम पसल खोज्दै हुनुहुन्छ भने म केही नाम पठाइदिन्छु।",
    "हामी तपाईंको व्यवसायलाई वेबसाइट बिना नै ग्राहकसँग जोड्न मद्दत गर्छौं।",
    "कृपया फेरि एक पटक भन्नुहोस्, मैले राम्ररी सुनिनँ।",
    "धन्यवाद, तपाईंको दिन शुभ रहोस्।",
]


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t or "")
    return re.sub(r"[\s।,.!?'\"-]+", "", t)


def cer(ref: str, hyp: str) -> float:
    a, b = norm(ref), norm(hyp)
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def save_wav(path: Path, audio: np.ndarray, rate: int):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


class ElevenSynth:
    def __init__(self):
        self.v = speech.ElevenLabsVoice("ne", quiet=True)

    def synth(self, text):
        return self.v.synth(text), self.v.RATE


def gpu_memory() -> str:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return f"GPU memory in use: {out}"
    except Exception:  # noqa: BLE001
        return ""


def main(record: bool = False):
    OUT.mkdir(exist_ok=True)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    # --- voices
    voices = {}
    if os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID"):
        voices["elevenlabs"] = ElevenSynth
    voices["piper"] = speech.PiperNepali
    voices["mms"] = speech.MMSNepali
    audio = {}  # (voice, i) -> (array, rate)
    log("== Voices: speed (seconds of audio made per second of work; above 1 = faster than real time)")
    for name, cls in voices.items():
        try:
            t0 = time.time()
            engine = cls()
            log(f"{name}: loaded in {time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            log(f"{name}: not available ({e.__class__.__name__}: {str(e)[:120]})")
            if name == "mms":
                log("   to try it:  pip install torch transformers")
            continue
        work = made = 0.0
        for i, s in enumerate(SENTENCES):
            t0 = time.time()
            a, rate = engine.synth(s)
            work += time.time() - t0
            made += len(a) / rate
            audio[(name, i)] = (a, rate)
            save_wav(OUT / f"{name}_{i + 1}.wav", a, rate)
        log(f"   {made:.1f}s of speech in {work:.1f}s  ->  {made / max(work, 1e-6):.1f}x real time"
            + ("  (includes internet round trips)" if name == "elevenlabs" else ""))
        if name == "piper" and getattr(engine, "speakers", 1) > 1:
            for sp in range(engine.speakers):
                a, rate = engine.synth(SENTENCES[0], speaker=sp)
                save_wav(OUT / f"piper_speaker{sp}.wav", a, rate)
            log(f"   Piper has {engine.speakers} speakers: listen to piper_speaker*.wav, "
                f"then set PIPER_SPEAKER=<number> in .env")

    # --- ears
    ears = {}
    if os.environ.get("ELEVENLABS_API_KEY"):
        ears["scribe"] = speech.ElevenLabsSTT("ne")
    try:
        size = os.environ.get("LOCAL_STT_MODEL", "large-v3-turbo")
        t0 = time.time()
        ears[f"whisper-{size}"] = speech.SpeechToText(size)
        log(f"\nWhisper {size} loaded in {time.time() - t0:.1f}s. {gpu_memory()}")
    except Exception as e:  # noqa: BLE001
        log(f"Whisper not available: {e}")

    def to16k(a, rate):
        return speech.resample(a, rate, speech.RATE)

    log("\n== Hearing: character error rate (0% perfect, 30%+ hard to use), and seconds per sentence")
    header = "voice \\ ears".ljust(14) + "".join(n.ljust(26) for n in ears)
    log(header)
    examples = []
    for name in voices:
        if (name, 0) not in audio:
            continue
        row = name.ljust(14)
        for ear_name, ear in ears.items():
            errs, secs = [], []
            for i, s in enumerate(SENTENCES):
                a, rate = audio[(name, i)]
                t0 = time.time()
                try:
                    heard = ear.transcribe(to16k(a, rate), "ne")
                except Exception as e:  # noqa: BLE001
                    heard = f"(error {e.__class__.__name__})"
                secs.append(time.time() - t0)
                errs.append(cer(s, heard))
                if i == 2:
                    examples.append(f"  {name} heard by {ear_name}: {heard}")
            row += f"{100 * np.mean(errs):5.0f}%  {np.mean(secs):4.1f}s".ljust(26)
        log(row)
    log(f"\nSentence 3 was: {SENTENCES[2]}")
    for e in examples:
        log(e)

    if record:
        import sounddevice as sd  # noqa: F401
        log("\n== Your own voice (the real test for the ears)")
        mine = {n: [] for n in ears}
        for i in (0, 2, 3):
            input(f"\nPress Enter, then read aloud:\n   {SENTENCES[i]}\n")
            a = speech.record_utterance(0.015, 1.0, 15)
            save_wav(OUT / f"you_{i + 1}.wav", a, speech.RATE)
            for ear_name, ear in ears.items():
                heard = ear.transcribe(a, "ne")
                mine[ear_name].append(cer(SENTENCES[i], heard))
                log(f"  {ear_name}: {heard}")
        for ear_name, errs in mine.items():
            log(f"  {ear_name}: {100 * np.mean(errs):.0f}% character errors on your voice")

    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved the WAV files and report.txt in {OUT}")
    if os.name == "nt":
        os.startfile(OUT)  # open the folder so you can click and listen


if __name__ == "__main__":
    import sys
    main("--record" in sys.argv)
