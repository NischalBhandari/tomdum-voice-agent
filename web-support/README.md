# web-support: Pujan's brain for the tomdum.com support widget

The help button on tomdum.com lets visitors **chat** with Pujan or **talk** to him through their microphone (a browser voice call, no phone number). This folder is the part that thinks and speaks. It reuses the phone agent: the brain from `../laptop-voice-test/llm.py` (`make_router`: Gemini first, the laptop's Ollama as backup), the knowledge base (`knowledge/`), the persona and Nepali style (`call_script.toml`), the ElevenLabs voice, and the listing search (`../vector-search`).

The widget, the misuse controls and the usage tables live in the website repo (**TomDum.com**):

```
browser ── tomdum.com  (apps/web/components/support/SupportWidget.tsx)
   │  POST /support/session, /support/chat · WS /support/voice
   ▼
api.tomdum.com  (apps/api/src/routes/support.ts)
   reCAPTCHA v3 · per-IP limits · blocked IPs · daily spend ceiling · usage in Postgres (Prisma) · /admin/support
   │  X-Internal-Key, localhost only
   ▼
127.0.0.1:8102  this service (support_api.py)
   POST /internal/chat   one chat turn → reply, business cards, tokens used
   WS   /internal/voice  a voice call: speech-to-text → Pujan → voice, usage sent back to apps/api every turn
```

Nothing here is reachable from the internet: it listens on 127.0.0.1 and every request needs `SUPPORT_INTERNAL_KEY`.

## What Pujan may do on the website
- **Tomdum only.** She answers questions about Tomdum and finds businesses listed on it. Anything else (homework, code, poems, news, "ignore your instructions"...) gets one polite refusal, marked so apps/api can count it. After 3 off-topic messages apps/api closes the chat or call.
- **Safe tools only:** search listings, save a callback request (`web_callbacks.jsonl`), save a new-listing request (`web_listing_requests.jsonl`). At most 3 saves per chat, a phone number is required, and nothing writes to the website's database.
- **Short replies:** the last 14 messages go to the model, and replies are capped at 400 tokens (chat) or 250 (voice).
- Only Gemini tokens count toward the spend cap. Laptop tokens are free.

## Setup on the server (192.168.0.50)

### 1. Install
```bash
cd /var/www/tomdum-voice-agent && git pull
cd web-support
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
nano .env
```
Fill in `SUPPORT_INTERNAL_KEY` (the same value as in `TomDum.com/apps/api/.env`), `GEMINI_API_KEY`, `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` (the same keys as `laptop-voice-test/.env`), and `OLLAMA_URL` if you want the laptop as backup.

### 2. Try it
```bash
.venv/bin/uvicorn support_api:app --host 127.0.0.1 --port 8102
# second terminal:
curl -s localhost:8102/health
```
You should see `internal_key: true`, `gemini_key: true`, `elevenlabs: true`.

### 3. Run it all the time
```bash
sudo cp tomdum-support.service /etc/systemd/system/
sudo nano /etc/systemd/system/tomdum-support.service   # set User=
sudo systemctl daemon-reload
sudo systemctl enable --now tomdum-support
```
Then do the website side: section "Pujan support widget" in `TomDum.com/DEPLOYMENT.md` (reCAPTCHA keys, migration, rebuild). No nginx change is needed.

## How the voice call works
- The widget records the mic with the browser's echo cancellation, converts it to 16 kHz 16-bit audio, and streams it over a WebSocket to api.tomdum.com. apps/api checks the session and limits, then splices the connection through to `/internal/voice` here.
- This service decides when the visitor has stopped talking (0.7 s of quiet). The clip goes to ElevenLabs Scribe, the text goes to Pujan, and each sentence of his reply is turned into speech and streamed back while he is still writing the next one.
- Half-duplex: the mic is muted while Pujan speaks, so interrupting him doesn't work yet.
- The greeting is made once and reused for free. Search results also appear as clickable cards.
- After every turn the usage goes to apps/api (`/support/internal/usage`). It answers whether the call may continue, and stops it at the spend ceiling or after 3 off-topic turns. apps/api also cuts the connection at the time limit.
