"""Ears and mouth: speech-to-text and text-to-speech. Each has a local and a cloud option.

  Ears (--stt):   whisper      faster-whisper on the GPU, free and offline, good English, weak Nepali
                  elevenlabs   ElevenLabs Scribe, good Nepali, needs ELEVENLABS_API_KEY
  Mouth (--tts):  kokoro       local neural voice on the CPU, English only
                  elevenlabs   ElevenLabs, natural Nepali and English, needs ELEVENLABS_API_KEY + ELEVENLABS_VOICE_ID
                  sapi         the built-in Windows voice
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

RATE = 16000
HERE = Path(__file__).parent
ELEVEN = "https://api.elevenlabs.io/v1"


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


class ElevenLabsSTT:
    """ElevenLabs Scribe: send the recorded utterance, get text back. Supports Nepali."""

    def __init__(self, language: str | None, model: str = "scribe_v2"):
        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.key:
            raise SystemExit("--stt elevenlabs needs ELEVENLABS_API_KEY in laptop-voice-test/.env")
        self.language, self.model = language, model
        print(f"ElevenLabs speech-to-text ({model}, language {language or 'auto'}).")

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()  # 16-bit, 16 kHz, mono
        data = {"model_id": self.model, "file_format": "pcm_s16le_16"}
        if language or self.language:
            data["language_code"] = language or self.language
        r = requests.post(f"{ELEVEN}/speech-to-text", headers={"xi-api-key": self.key}, data=data,
                          files={"file": ("speech.pcm", pcm, "application/octet-stream")}, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs STT error {r.status_code}: {r.text[:300]}")
        return r.json().get("text", "").strip()


class ElevenLabsVoice:
    """ElevenLabs text-to-speech. eleven_v3 speaks Nepali; eleven_flash_v2_5 is faster but has no Nepali."""

    def __init__(self, language: str, model: str = "", speed: float = 1.0):
        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        self.voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "")
        if not self.key or not self.voice_id:
            raise SystemExit("--tts elevenlabs needs ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in laptop-voice-test/.env")
        self.language, self.speed = language, speed
        self.model = model or os.environ.get("ELEVENLABS_TTS_MODEL", "eleven_v3")
        print(f"ElevenLabs voice {self.voice_id} ({self.model}).")

    def say(self, text: str):
        import sounddevice as sd
        r = requests.post(f"{ELEVEN}/text-to-speech/{self.voice_id}", params={"output_format": "pcm_24000"},
                          headers={"xi-api-key": self.key}, timeout=30,
                          json={"text": text, "model_id": self.model, "language_code": self.language,
                                "voice_settings": {"speed": self.speed}})
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs TTS error {r.status_code}: {r.text[:300]}")
        audio = np.frombuffer(r.content, dtype="<i2").astype(np.float32) / 32768
        sd.play(audio, 24000, blocking=True)

    def done(self):
        time.sleep(0.3)


def make_stt(kind: str, whisper_size: str, language: str | None):
    if kind == "elevenlabs":
        return ElevenLabsSTT(language)
    return SpeechToText(whisper_size)


def make_voice(kind: str, language: str, kokoro_voice: str, speed: float, quality: str):
    if kind == "elevenlabs":
        return ElevenLabsVoice(language, speed=speed)
    return Voice("sapi" if kind == "sapi" else kokoro_voice, speed, quality)
