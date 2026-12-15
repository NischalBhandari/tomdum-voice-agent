"""Speech-to-text for the home server, on the Nitro's GPU (faster-whisper).

The server (.50) can't run Whisper (its CPU lacks AVX, and it would be slow anyway), so in Free mode
Pujan's website voice and the phone agent send each utterance here instead of to ElevenLabs.

    python stt_server.py                      # listens on 0.0.0.0:8105 (STT_PORT), model LOCAL_STT_MODEL
    POST /transcribe?lang=ne   body: 16 kHz mono 16-bit PCM   header X-STT-Key   -> {"text": "..."}
    GET  /health

Set STT_KEY in laptop-voice-test/.env (and the same value as LOCAL_STT_KEY on the server). Allow the
port in Windows Firewall for your home network only (see README, "Free mode: listening on the Nitro").
"""
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).parent
env = HERE / ".env"
if env.exists():  # same KEY=value file the agent uses
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
sys.path.insert(0, str(HERE))
from speech import SpeechToText  # noqa: E402

KEY = os.environ.get("STT_KEY", "")
MAX_BYTES = 16000 * 2 * 30  # 30 s of audio
model = None
lock = threading.Lock()  # one transcription at a time on the GPU


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            return self._send(200, {"ok": model is not None, "device": getattr(model, "device", None)})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/transcribe":
            return self._send(404, {"error": "not found"})
        if KEY and not hmac.compare_digest(self.headers.get("X-STT-Key", ""), KEY):
            return self._send(401, {"error": "wrong key"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BYTES:
            return self._send(400, {"error": "send 16 kHz 16-bit mono PCM, at most 30 s"})
        pcm = self.rfile.read(n)
        lang = (parse_qs(url.query).get("lang") or [""])[0] or None
        audio = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768
        t0 = time.time()
        with lock:
            text = model.transcribe(audio, lang)
        print(f"{time.strftime('%H:%M:%S')} {len(audio) / 16000:.1f}s audio -> {time.time() - t0:.2f}s: {text[:60]}",
              flush=True)
        self._send(200, {"text": text})


def main():
    global model
    if not KEY:
        print("WARNING: no STT_KEY in .env: anyone on your network can use this.")
    size = os.environ.get("LOCAL_STT_MODEL", "large-v3-turbo")
    model = SpeechToText(size)
    model.transcribe(np.zeros(16000, dtype=np.float32), None)  # warm up the GPU
    port = int(os.environ.get("STT_PORT", "8105"))
    print(f"Whisper {size} on {model.device}; listening on 0.0.0.0:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
