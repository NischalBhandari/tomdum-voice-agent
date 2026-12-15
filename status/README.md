# Tomdum status page

One page on the home server that shows what's up and what's down in everything Pujan needs, so you can see at a glance whether a call or a website chat will work, and which backup he's on.

Open it from any device on your Wi-Fi: **http://192.168.0.50:8103**

| Group | What it checks | How |
| --- | --- | --- |
| Brain | Google Gemini | key + every model in your fallback list (free model-info request); every 5 min a tiny real reply to time it and catch "overloaded" |
| Brain | Laptop Ollama (backup brain) | reachable over the LAN, model installed, already loaded in the GPU |
| Ears & voice | ElevenLabs | key works, characters left this month (warns under 10%) |
| Data | Postgres + pgvector | connects as the read-only user, pgvector installed, listings indexed |
| Data | Server Ollama | bge-m3 installed (search needs it to understand questions) |
| Services | Search :8100, call brief :8101, website widget :8102, tomdum.com | their health URLs; the widget's also shows its brains |
| Server | disk and memory | warns under 5 GB disk or 300 MB free memory |

The box at the top says what Pujan will actually use right now ("Gemini, laptop ready as backup", or "LAPTOP qwen, Gemini down"). Below that, **What Pujan's programs report** shows what the running phone agent says it's really using after each turn, when `STATUS_URL` is set in its `.env`.

Each check is **up**, **degraded** (works, but slow or a warning) or **down**. The strip under each check shows the last 24 hours in half-hour blocks, and you can hover it to see the times. Every change is written to `status_events.jsonl`.

It only reads. Nothing here can change a listing, a key or a service. It costs nothing except the Gemini timing check, which is about 10 tokens every 5 minutes, a fraction of a cent a day. Set `GEMINI_TIMING_MINUTES=0` to turn it off.

## Setup on the server (about 10 minutes)

```bash
cd /var/www/tomdum-voice-agent && git pull
cd status
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
nano .env        # paste the Gemini + ElevenLabs keys, the laptop IP, the DB password (same as vector-search/.env)
```

Try it in the foreground first:

```bash
.venv/bin/uvicorn status_api:app --host 0.0.0.0 --port 8103
```

Open http://192.168.0.50:8103 from your laptop. Wait 30 seconds for the first checks. Then press Ctrl+C and make it permanent:

```bash
sudo cp tomdum-status.service /etc/systemd/system/
sudo nano /etc/systemd/system/tomdum-status.service    # set User= to your Linux user
sudo systemctl daemon-reload
sudo systemctl enable --now tomdum-status
```

If the server runs a firewall (`sudo ufw status` says active), allow the LAN only: `sudo ufw allow from 192.168.0.0/24 to any port 8103`. Don't add it to nginx, so it stays off the internet.

## Alerts on your phone (optional, 2 minutes)

1. Install the **ntfy** app (Android or iPhone) and subscribe to a topic with a hard-to-guess name, e.g. `tomdum-status-k7x2`.
2. In `.env`, set `ALERT_WEBHOOK_URL=https://ntfy.sh/tomdum-status-k7x2`, then run `sudo systemctl restart tomdum-status`.

You get one message when something goes down and another when it comes back. A state has to hold for two checks in a row (about a minute), so a single blip doesn't wake you. A Slack or Discord incoming-webhook URL works in the same setting.

## For other programs

`GET /status` returns everything as JSON. `POST /report` takes `{"source": "...", ...}` from any Pujan process, with up to 12 fields, and shows them on the page.
