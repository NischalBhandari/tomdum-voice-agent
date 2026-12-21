"""Ears and mouth: speech-to-text and text-to-speech. Each has a local and a cloud option.

  Ears (--stt):   whisper      faster-whisper on the GPU, free and offline, good English, weak Nepali
                  elevenlabs   ElevenLabs Scribe, good Nepali, needs ELEVENLABS_API_KEY
  Mouth (--tts):  kokoro       local neural voice on the CPU, English only
                  piper        local Piper voice ne_NP-google (CPU), Nepali, robotic but clear
                  mms          local Meta MMS-TTS Nepali (facebook/mms-tts-npi), needs torch + transformers
                  elevenlabs   ElevenLabs, natural Nepali and English, needs ELEVENLABS_API_KEY + ELEVENLABS_VOICE_ID
                  sapi         the built-in Windows voice

Backups: when ElevenLabs is used and fails (internet down, quota used up, outage), each sentence
switches by itself to a local engine on this machine, then back to ElevenLabs a minute later:
  ears   -> Whisper (LOCAL_STT_MODEL, default large-v3-turbo), loaded on first need
  mouth  -> LOCAL_TTS (default piper; or mms, kokoro, none)
Compare how the local ones sound and how well they hear:  python agent.py --check-local-speech

Sound devices: by default the computer's own mic and speakers. On the server the phone line is
used instead: AUDIO_IN / AUDIO_OUT in .env pick the devices (a number from --list-devices, or part
of the name, e.g. sysdefault). If a device can't run at the rate we want (16 kHz for the ears,
24 kHz for ElevenLabs), it is opened at its own rate (44.1 or 48 kHz) and we resample.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

from nepali_numbers import spell_numbers

RATE = 16000
HERE = Path(__file__).parent
ELEVEN = "https://api.elevenlabs.io/v1"
MODELS = HERE / "models"


class Breaker:
    """After a failure, skip the cloud service for a while (60 s, doubling up to 10 min)."""

    def __init__(self, name: str, cooldown: float = 60):
        self.name, self.cooldown, self.fails, self.down_until = name, cooldown, 0, 0.0

    def up(self) -> bool:
        return time.time() >= self.down_until

    def failed(self, e: Exception):
        self.fails += 1
        wait = min(self.cooldown * 2 ** (self.fails - 1), 600)
        self.down_until = time.time() + wait
        print(f"  [{self.name} failed ({str(e)[:120]}); using the local backup for {wait:.0f}s]")

    def worked(self):
        if self.fails:
            print(f"  [{self.name} is back]")
        self.fails, self.down_until = 0, 0.0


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


class RemoteSTT:
    """Whisper on another machine (stt_server.py on the Nitro's GPU), for servers whose CPU can't run it.
    LOCAL_STT_URL=http://<nitro>:8105 and LOCAL_STT_KEY (the same key as the stt_server's STT_KEY)."""

    def __init__(self, url: str, key: str = ""):
        self.url, self.key = url.rstrip("/"), key
        self.session = requests.Session()

    def up(self, timeout: float = 1.5) -> bool:
        try:
            return self.session.get(f"{self.url}/health", timeout=timeout).ok
        except requests.RequestException:
            return False

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        r = self.session.post(f"{self.url}/transcribe", params={"lang": language or ""}, data=pcm, timeout=30,
                              headers={"X-STT-Key": self.key, "Content-Type": "application/octet-stream"})
        r.raise_for_status()
        return r.json().get("text", "").strip()


_WHISPER_OK: dict[str, bool] = {}


def whisper_runs_here(size: str) -> bool:
    """Load and run Whisper once in a child process first. On CPUs without the instructions the
    ctranslate2 wheel needs (AVX), it dies with SIGILL, which would otherwise kill the whole service."""
    if size not in _WHISPER_OK:
        import subprocess
        code = ("import numpy as np; from faster_whisper import WhisperModel; "
                f"m = WhisperModel({size!r}, device='cpu', compute_type='int8'); "
                "list(m.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)[0])")
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=1800)
            _WHISPER_OK[size] = r.returncode == 0
            if r.returncode != 0:
                print(f"  [local Whisper can't run on this machine (exit {r.returncode}): "
                      f"{r.stderr.decode(errors='replace')[-300:]}]")
        except subprocess.TimeoutExpired:
            _WHISPER_OK[size] = False
            print("  [local Whisper probe timed out]")
    return _WHISPER_OK[size]


def make_local_ears(size: str):
    """Whisper for free mode: on the Nitro if LOCAL_STT_URL is set, else here if this CPU can run it.
    Raises RuntimeError if neither works (never crashes the process)."""
    url = os.environ.get("LOCAL_STT_URL", "")
    if url:
        return RemoteSTT(url, os.environ.get("LOCAL_STT_KEY", ""))
    if sys.platform != "win32" and not whisper_runs_here(size):
        raise RuntimeError("local Whisper can't run on this CPU: set LOCAL_STT_URL to the Nitro's stt_server")
    return SpeechToText(size)


# ---------------------------------------------------------------- sound devices (mic/speakers or the phone line)

def _device_setting(name: str):
    """AUDIO_IN / AUDIO_OUT from .env: a device number, part of a device name, or empty for the default."""
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    return int(v) if v.isdigit() else v


_OPENED = {}  # (kind, wanted rate) -> (rate, channels) that worked, so we only try once


def open_stream(kind: str, want_rate: int):
    """Open the input or output device at want_rate if it accepts it, else at a rate it does accept.

    Returns (stream, rate, channels). The caller resamples when rate != want_rate."""
    import sounddevice as sd
    is_in = kind == "input"
    dev = _device_setting("AUDIO_IN" if is_in else "AUDIO_OUT")
    fixed = int(os.environ.get("AUDIO_IN_RATE" if is_in else "AUDIO_OUT_RATE", "0") or 0)
    tries = [_OPENED[(kind, want_rate)]] if (kind, want_rate) in _OPENED else []
    if not tries:
        native = int(sd.query_devices(dev, kind)["default_samplerate"])
        rates = [fixed] if fixed else list(dict.fromkeys([want_rate, native, 48000, 44100]))
        tries = [(r, ch) for r in rates for ch in (1, 2)]
    err = None
    for rate, ch in tries:
        try:
            if is_in:
                s = sd.InputStream(samplerate=rate, channels=ch, dtype="float32", device=dev,
                                   blocksize=int(rate * 0.03))
            else:
                s = sd.RawOutputStream(samplerate=rate, channels=ch, dtype="int16", device=dev)
        except sd.PortAudioError as e:
            err = e
            continue
        if (kind, want_rate) not in _OPENED:
            _OPENED[(kind, want_rate)] = (rate, ch)
            if dev is not None or rate != want_rate:
                name = sd.query_devices(dev, kind)["name"]
                note = f", resampling from {want_rate} Hz" if rate != want_rate else ""
                print(f"Sound {kind}: '{name}' at {rate} Hz, {ch} channel(s){note}.")
        return s, rate, ch
    raise RuntimeError(f"Could not open the sound {kind} device {dev!r}: {err}. "
                       f"Check AUDIO_IN / AUDIO_OUT in .env (list them with --list-devices).")


class Resampler:
    """Linear resampling that carries over between chunks, so streamed audio has no clicks.
    Phone audio has nothing above 4 kHz, so this simple method is enough."""

    def __init__(self, src: int, dst: int):
        self.step, self.t, self.prev = src / dst, 0.0, None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.step == 1:
            return x
        data = x if self.prev is None else np.concatenate(([self.prev], x))
        n = len(data)
        if n == 0 or self.t > n - 1:
            if n:
                self.t -= n - 1
                self.prev = data[-1]
            return np.zeros(0, dtype=np.float32)
        count = int((n - 1 - self.t) // self.step) + 1
        out = np.interp(self.t + self.step * np.arange(count), np.arange(n), data)
        self.t += self.step * count - (n - 1)
        self.prev = data[-1]
        return out.astype(np.float32)


class LineOut:
    """Plays mono audio made at src_rate on AUDIO_OUT (the speakers, or the phone line on the server),
    resampling and duplicating to stereo when the device needs it. AUDIO_OUT_GAIN scales the volume."""

    def __init__(self, src_rate: int):
        self.src = src_rate
        self.stream, self.rate, self.ch = open_stream("output", src_rate)
        self.gain = float(os.environ.get("AUDIO_OUT_GAIN", "1") or 1)
        self.rs = Resampler(src_rate, self.rate)
        self.stream.start()

    def write(self, pcm: bytes):
        """16-bit little-endian mono PCM at src_rate."""
        if self.rate == self.src and self.ch == 1 and self.gain == 1:
            self.stream.write(pcm)
        else:
            self.write_float(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)

    def write_float(self, audio: np.ndarray):
        y = self.rs(np.asarray(audio, dtype=np.float32)) * self.gain
        y = (np.clip(y, -1, 1) * 32767).astype("<i2")
        if self.ch == 2:
            y = np.repeat(y, 2)
        if len(y):
            self.stream.write(y.tobytes())

    def close(self):
        self.stream.stop()  # waits until everything written has been played
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def play(audio: np.ndarray, rate: int):
    """Play a whole clip and wait until it has finished."""
    with LineOut(rate) as out:
        out.write_float(audio)


def record_utterance(threshold: float, silence_s: float = 0.5, max_s: float = 15,
                     stop=None, max_wait: float | None = None) -> np.ndarray:
    """Wait for speech, then record until a short silence. Returns 16 kHz mono.

    stop:      optional function, checked about twice a second; True (e.g. the caller hung up) ends
               the wait and returns an empty array.
    max_wait:  give up after this many seconds of silence and return an empty array."""
    stream, rate, ch = open_stream("input", RATE)
    gain = float(os.environ.get("AUDIO_IN_GAIN", "1") or 1)
    channel = min(int(os.environ.get("AUDIO_IN_CHANNEL", "0") or 0), ch - 1)
    block = int(rate * 0.03)
    chunks, started, quiet, waited, n = [], False, 0.0, 0.0, 0
    with stream:
        while True:
            data, _ = stream.read(block)
            mono = data[:, channel] * gain
            level = float(np.sqrt(np.mean(mono ** 2)))
            n += 1
            if stop and n % 16 == 0 and stop():
                return np.zeros(0, dtype=np.float32)
            if not started:
                waited += 0.03
                if level > threshold:
                    started = True
                    chunks.append(mono.copy())
                elif max_wait and waited >= max_wait:
                    return np.zeros(0, dtype=np.float32)
                continue
            chunks.append(mono.copy())
            quiet = quiet + 0.03 if level < threshold else 0.0
            if quiet >= silence_s or len(chunks) * 0.03 >= max_s:
                return resample(np.concatenate(chunks), rate, RATE)


def line_levels(seconds: float = 10):
    """Print the input level twice a second, to pick a speech threshold for the line."""
    stream, rate, ch = open_stream("input", RATE)
    gain = float(os.environ.get("AUDIO_IN_GAIN", "1") or 1)
    channel = min(int(os.environ.get("AUDIO_IN_CHANNEL", "0") or 0), ch - 1)
    with stream:
        for _ in range(int(seconds * 2)):
            data, _ = stream.read(int(rate * 0.5))
            level = float(np.sqrt(np.mean((data[:, channel] * gain) ** 2)))
            print(f"level {level:.4f}  {'#' * min(60, int(level * 600))}")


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
            audio, rate = self.kokoro.create(text, voice=self.name, speed=self.speed)
            play(audio, rate)
        elif self.sapi:
            self.sapi.Speak(text)  # blocks until finished
        else:
            self.engine.say(text)
            self.engine.runAndWait()

    def done(self):
        time.sleep(0.3)  # let the room echo die down before listening again


def _prewarm(conn, key: str):
    """Open the connection to ElevenLabs in the background, so the first request is quick."""
    import threading

    def go():
        try:
            conn.session().get(f"{ELEVEN}/models", headers={"xi-api-key": key}, timeout=5)
        except requests.RequestException:
            pass
    threading.Thread(target=go, daemon=True).start()


class ElevenLabsSTT:
    """ElevenLabs Scribe: send the recorded utterance, get text back. Supports Nepali."""

    def __init__(self, language: str | None, model: str = "scribe_v2"):
        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.key:
            raise SystemExit("--stt elevenlabs needs ELEVENLABS_API_KEY in laptop-voice-test/.env")
        self.language, self.model = language, model
        from llm import KeptConnection
        self.conn = KeptConnection()
        # Words to listen out for (keyterm prompting), so "Tomdum" isn't heard as "TomTom".
        # Comma-separated in .env as STT_KEYTERMS; costs a little extra per minute. Empty = off.
        self.keyterms = [k.strip() for k in os.environ.get("STT_KEYTERMS", "Tomdum").split(",") if k.strip()]
        extra = f", listening for: {', '.join(self.keyterms)}" if self.keyterms else ""
        print(f"ElevenLabs speech-to-text ({model}, language {language or 'auto'}{extra}).")

    def prewarm(self):
        _prewarm(self.conn, self.key)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()  # 16-bit, 16 kHz, mono
        data = {"model_id": self.model, "file_format": "pcm_s16le_16"}
        if language or self.language:
            data["language_code"] = language or self.language
        if self.keyterms:
            data["keyterms"] = self.keyterms  # sent as repeated form fields
        r = self.conn.session().post(f"{ELEVEN}/speech-to-text", headers={"xi-api-key": self.key}, data=data,
                                     files={"file": ("speech.pcm", pcm, "application/octet-stream")}, timeout=30)
        if r.status_code in (400, 422) and self.keyterms and "keyterm" in r.text.lower():
            print(f"  [ElevenLabs refused the keyterms ({r.text[:120]}); turning them off]")
            self.keyterms = []
            return self.transcribe(audio, language)
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs STT error {r.status_code}: {r.text[:300]}")
        return r.json().get("text", "").strip()


class ElevenLabsVoice:
    """ElevenLabs text-to-speech, built for low delay:

    * streaming: audio starts playing as the first bytes arrive, not when the whole sentence is ready
    * a background speaker: say() only queues the sentence, so the brain keeps writing the next
      sentence while this one is being spoken
    * the model is chosen in .env (ELEVENLABS_TTS_MODEL). Faster models that speak Nepali:
      eleven_v4_turbo, eleven_v3_conversational. If the chosen model is refused, it falls back to eleven_v3.
      Compare them with:  python agent.py --check-voice
    """
    RATE = 24000

    def __init__(self, language: str, model: str = "", speed: float = 1.0, quiet: bool = False):
        import queue
        import threading
        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        self.voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "")
        if not self.key or not self.voice_id:
            raise SystemExit("--tts elevenlabs needs ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in laptop-voice-test/.env")
        self.language, self.speed = language, speed
        self.model = model or os.environ.get("ELEVENLABS_TTS_MODEL", "eleven_v3_conversational")
        self.first_audio = None   # seconds from say() to the first sound of the latest turn, for the timing line
        self._turn_start = None
        self._cache = {}          # text -> audio, for short phrases said again and again ("हजुर")
        self.backup = None        # a local synth (piper/mms) used when ElevenLabs fails; set by make_voice
        self.force_backup = False  # free mode (admin panel): speak with the local synth only
        self.breaker = Breaker("ElevenLabs voice")
        from llm import KeptConnection
        self.conn = KeptConnection()
        self._q = queue.Queue()
        self._idle = threading.Event()
        self._idle.set()
        threading.Thread(target=self._speaker, daemon=True).start()
        if not quiet:
            print(f"ElevenLabs voice {self.voice_id} ({self.model}).")

    # --- talking to ElevenLabs ---

    def prewarm(self):
        _prewarm(self.conn, self.key)

    def _request(self, text: str, model: str):
        return self.conn.session().post(f"{ELEVEN}/text-to-speech/{self.voice_id}/stream",
                             params={"output_format": f"pcm_{self.RATE}"},
                             headers={"xi-api-key": self.key}, timeout=(5, 20), stream=True,
                             json={"text": text, "model_id": model, "language_code": self.language,
                                   "voice_settings": {"speed": self.speed}})

    def stream_chunks(self, text: str):
        """Yield raw 16-bit PCM pieces as they arrive."""
        r = self._request(text, self.model)
        if r.status_code in (400, 422) and self.model != "eleven_v3":
            print(f"  [voice model {self.model} refused ({r.status_code}): using eleven_v3. "
                  f"Set ELEVENLABS_TTS_MODEL in .env to choose another]")
            self.model = "eleven_v3"
            r = self._request(text, self.model)
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs TTS error {r.status_code}: {r.text[:300]}")
        leftover = b""
        for chunk in r.iter_content(chunk_size=2400):  # 2400 bytes = 50 ms of audio
            chunk = leftover + chunk
            cut = len(chunk) - len(chunk) % 2        # keep whole 16-bit samples
            leftover = chunk[cut:]
            if cut:
                yield chunk[:cut]

    def synth(self, text: str) -> np.ndarray:
        return np.frombuffer(b"".join(self.stream_chunks(text)), dtype="<i2").astype(np.float32) / 32768

    def preload(self, *phrases: str):
        """Make phrases ahead of time so they play instantly: short frequent ones ("हजुर") at start-up,
        and an outbound call's opening line while the phone is still ringing. If ElevenLabs fails,
        the backup voice (piper) makes it instead, so the opening is still ready."""
        for p in phrases:
            if p and p not in self._cache:
                try:
                    if self.force_backup and self.backup:
                        raise RuntimeError("free mode: local voice")
                    self._cache[p] = self.synth(p)
                except Exception as e:
                    print(f"  [could not prepare '{p}': {e}]")
                    if self.backup:
                        try:
                            audio, rate = self.backup.synth(p)
                            self._cache[p] = np.clip(resample(audio, rate, self.RATE), -1, 1).astype(np.float32)
                        except Exception as e2:  # noqa: BLE001
                            print(f"  [backup voice could not prepare it either: {e2}]")

    def forget(self, *phrases: str):
        """Drop one-off preloaded phrases (a call's opening line) once they have been used."""
        for p in phrases:
            self._cache.pop(p, None)

    # --- the background speaker ---

    def _speaker(self):
        """Speaks queued sentences. The sound device is opened when there is something to say and
        closed (after the last sound has really played) when the queue is empty, so done() means
        the caller has heard everything, and a long quiet spell can't leave the stream stuck."""
        out = None
        while True:
            text = self._q.get()
            played = False
            try:
                if out is None:
                    out = LineOut(self.RATE)
                if text in self._cache:  # "हजुर" etc.: not counted as the answer's first sound
                    out.write((self._cache[text] * 32767).astype("<i2").tobytes())
                elif self.backup and (self.force_backup or not self.breaker.up()):
                    self._say_backup(out, text)
                else:
                    for pcm in self.stream_chunks(text):
                        self._mark_first_audio()
                        out.write(pcm)
                        played = True
                    self.breaker.worked()
            except Exception as e:
                if self.backup and not played and out is not None:  # nothing heard yet: say it locally
                    self.breaker.failed(e)
                    try:
                        self._say_backup(out, text)
                    except Exception as e2:  # noqa: BLE001
                        print(f"  [backup voice error: {e2}]")
                else:
                    print(f"  [voice error: {e}]")
            finally:
                self._q.task_done()
                if self._q.unfinished_tasks == 0:
                    if out is not None:
                        try:
                            out.close()  # waits until the last sound has played
                        except Exception as e:  # noqa: BLE001
                            print(f"  [sound device error: {e}]")
                        out = None
                    self._idle.set()

    def _say_backup(self, out, text: str):
        audio, rate = self.backup.synth(text)
        self._mark_first_audio()
        out.write((np.clip(resample(audio, rate, self.RATE), -1, 1) * 32767).astype("<i2").tobytes())

    def _mark_first_audio(self):
        if self.first_audio is None and self._turn_start is not None:
            self.first_audio = time.time() - self._turn_start

    def start_turn(self):
        """Call when the caller stops talking: the timing line measures from here."""
        self._turn_start, self.first_audio = time.time(), None

    def say(self, text: str):
        """Queue a sentence and return at once; it is spoken in the background."""
        self._idle.clear()
        self._q.put(text)

    def done(self):
        """Wait until everything queued has been spoken, then let the room go quiet."""
        self._idle.wait()
        time.sleep(0.2)


# ---------------------------------------------------------------- local Nepali voices

PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/ne/ne_NP/google/medium/"
# A custom voice (e.g. ne_NP-pujan-medium.onnx + .onnx.json, trained in the separate nepali-voice-finetune project) goes in
# laptop-voice-test/models/ and is picked with PIPER_NEPALI_MODEL in .env. Default: Google's voice.
PIPER_FILE = "ne_NP-google-medium.onnx"


class PiperNepali:
    """Piper (VITS) voice trained on Google's open Nepali recordings. Runs on the CPU, about
    10x faster than real time, ~60 MB. Clear but flat; several speakers (PIPER_SPEAKER)."""

    def __init__(self, speaker: int | None = None, url: str = "", file: str = ""):
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            from piper import PiperVoice, SynthesisConfig
        model = MODELS / (file or os.environ.get("PIPER_NEPALI_MODEL", "").strip() or PIPER_FILE)
        for f in (model, model.with_suffix(".onnx.json")):
            if not f.exists():
                if not url and f.name.split(".")[0] != "ne_NP-google-medium":
                    raise FileNotFoundError(f"custom Piper voice missing: {f} (copy it into {MODELS})")
                download((url or PIPER_URL) + f.name, f)
        self.voice = PiperVoice.load(str(model))
        self.nepali = model.name.startswith("ne_")  # spell out numbers for the Nepali voices, not English ones
        self.speakers = self.voice.config.num_speakers
        sp = speaker if speaker is not None else int(os.environ.get("PIPER_SPEAKER", "0"))
        self.cfg = SynthesisConfig(speaker_id=sp if self.speakers > 1 else None)
        self.Config = SynthesisConfig

    def set_speaker(self, speaker: int) -> None:
        """Pick one of the model's voices (the admin panel's "Nepali voice number")."""
        if self.speakers > 1:
            self.cfg = self.Config(speaker_id=max(0, min(int(speaker), self.speakers - 1)))

    def synth(self, text: str, speaker: int | None = None) -> tuple[np.ndarray, int]:
        if speaker is not None and self.speakers <= 1:
            speaker = None
        cfg = self.cfg if speaker is None else self.Config(speaker_id=speaker)
        if self.nepali:
            text = spell_numbers(text)  # Piper reads digits in English ("nine billion...")
        chunks = list(self.voice.synthesize(text, cfg))
        if not chunks:
            return np.zeros(1, dtype=np.float32), 22050
        return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32), chunks[0].sample_rate


ENGLISH_PIPER = os.environ.get("ENGLISH_PIPER", "en/en_US/ryan/medium/en_US-ryan-medium.onnx")


def english_piper() -> "PiperNepali":
    """A natural-sounding English piper voice (default: Ryan, US English, male) for English calls."""
    folder, file = ENGLISH_PIPER.rsplit("/", 1)
    return PiperNepali(url=f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{folder}/", file=file)


class MMSNepali:
    """Meta's MMS-TTS for Nepali (npi), from Hugging Face. Needs torch + transformers (large
    install). Often more natural rhythm than Piper but a single, plain voice; 16 kHz."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-npi")
        self.model = VitsModel.from_pretrained("facebook/mms-tts-npi").eval()
        if getattr(self.tok, "is_uroman", False):
            print("  [MMS npi wants romanised text (uroman); quality may suffer]")

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        with self.torch.no_grad():
            wav = self.model(**self.tok(spell_numbers(text), return_tensors="pt")).waveform[0].numpy()
        return wav.astype(np.float32), self.model.config.sampling_rate


class KokoroSynth:
    """Kokoro as a synth(): English only, used when LOCAL_TTS=kokoro."""

    def __init__(self, voice: str = "af_heart"):
        self.v = Voice(voice)
        self.name = voice

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        audio, rate = self.v.kokoro.create(text, voice=self.name, speed=1.0)
        return audio.astype(np.float32), rate


def make_local_tts(kind: str = ""):
    kind = (kind or os.environ.get("LOCAL_TTS", "piper")).lower()
    if kind in ("", "none", "off"):
        return None
    try:
        engine = {"piper": PiperNepali, "mms": MMSNepali, "kokoro": KokoroSynth}[kind]()
        print(f"Local backup voice ready: {kind}.")
        return engine
    except Exception as e:  # noqa: BLE001  a missing backup must never stop the call
        print(f"Local backup voice '{kind}' could not load ({e.__class__.__name__}: {e}). "
              f"Install it (see README) or set LOCAL_TTS=none.")
        return None


def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    if rate == to or len(audio) < 2:
        return audio
    n = int(len(audio) * to / rate)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


class LocalVoice:
    """Speak with a local synth (piper / mms) as the main voice, e.g. fully offline tests."""

    def __init__(self, engine):
        self.engine = engine

    def say(self, text: str):
        audio, rate = self.engine.synth(text)
        play(audio, rate)

    def done(self):
        time.sleep(0.2)


class FallbackSTT:
    """ElevenLabs Scribe first; Whisper on this machine if it fails. Whisper is loaded the first
    time it's needed (about 1 GB of VRAM for large-v3-turbo), or at start with LOCAL_STT_PRELOAD=1."""

    def __init__(self, primary, language: str | None):
        self.primary, self.language = primary, language
        self.size = os.environ.get("LOCAL_STT_MODEL", "large-v3-turbo")
        self.backup, self.breaker = None, Breaker("ElevenLabs speech-to-text")
        self.force_local = False  # free mode (admin panel): Whisper only
        if os.environ.get("LOCAL_STT_PRELOAD") == "1":
            import threading
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        if self.backup is None:
            print(f"  [loading local Whisper {self.size} as backup ears ...]")
            self.backup = make_local_ears(self.size)
        return self.backup

    def prewarm(self):
        if hasattr(self.primary, "prewarm"):
            self.primary.prewarm()

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        if not self.force_local and self.breaker.up():
            try:
                text = self.primary.transcribe(audio, language)
                self.breaker.worked()
                return text
            except Exception as e:  # noqa: BLE001
                self.breaker.failed(e)
        try:
            return self._load().transcribe(audio, language or self.language)
        except Exception as e:  # noqa: BLE001  local ears missing or the Nitro is off
            if not self.force_local:
                raise
            print(f"  [free mode: local ears unavailable ({e}); using ElevenLabs for this turn]")
            return self.primary.transcribe(audio, language)


def make_stt(kind: str, whisper_size: str, language: str | None):
    if kind == "elevenlabs":
        stt = ElevenLabsSTT(language)
        if os.environ.get("LOCAL_STT", "whisper").lower() in ("none", "off"):
            return stt
        return FallbackSTT(stt, language)
    return SpeechToText(whisper_size)


def make_voice(kind: str, language: str, kokoro_voice: str, speed: float, quality: str):
    if kind == "elevenlabs":
        v = ElevenLabsVoice(language, speed=speed)
        v.backup = make_local_tts()
        return v
    if kind in ("piper", "mms"):
        engine = make_local_tts(kind)
        if engine is None:
            raise SystemExit(f"--tts {kind} could not load (see the message above).")
        return LocalVoice(engine)
    return Voice("sapi" if kind == "sapi" else kokoro_voice, speed, quality)
