# Puja, Tomdum's phone agent (laptop test)

Puja answers calls to Tomdum like a receptionist, and calls businesses listed on Tomdum like a marketing officer. For now you talk to her through the laptop's mic and speakers (a headset works best). Later the phone on the server replaces the mic and speakers, and nothing else changes.

## How it works, in plain words

A phone agent is a loop of three parts:

```
you speak ─► EARS (speech-to-text) ─► BRAIN (LLM + Tomdum tools) ─► MOUTH (text-to-speech) ─► you hear
```

Each part has a cloud option and a local option, chosen with a flag:

| Part | Cloud (best for Nepali) | Local (free, offline) |
| --- | --- | --- |
| Brain `--llm` | `gemini` | `ollama` with `qwen3:4b` on the laptop GPU |
| Ears `--stt` | `elevenlabs` (Scribe) | `whisper` on the GPU |
| Mouth `--tts` | `elevenlabs` | `piper` or `mms` (Nepali), `kokoro` (English), `sapi` |

With the keys in `.env`, the defaults use the cloud parts, **with the local parts as automatic backups** (next section). Without the keys, it uses the local parts.

**What makes Puja know things.** The LLM is given four things at the start of each call (this is called the *system prompt*):

1. **Rules**: talk briefly, one question at a time, never invent prices or features, say you're an AI if asked.
2. **The knowledge base** (`knowledge/tomdum.md`): what Tomdum is, what's free, how to list and claim, FAQs and objections. It's plain English. Edit it and the next call uses it.
3. **The call script** (`call_script.toml`): Puja's persona, language, opening lines and the steps of each kind of call.
4. **For outbound calls, a call brief**: what Tomdum's database knows about this business. That covers its listing, whether it's claimed, what its page is missing, its reviews, its page views, and how many similar businesses nearby are on Tomdum. It comes from the `call-brief` service on the server, so the pitch is personal ("your page has 3 reviews but no photos and nobody has claimed it").

**What makes Puja do things.** *Tools* are functions the LLM can ask the program to run:

| Tool | What it does |
| --- | --- |
| `save_business_details` | Saves everything the owner said (hours, WhatsApp, services, owner name...) to `onboarding_leads.jsonl` for your team |
| `kmc_rules` | Answers a KMC business-rule question (signboard size, registration, business tax...) from kmc_rag's `/ask` on 192.168.0.51:8766: key number, law name, warnings, "confirm at the ward office". `send_link law_source` texts the law's page |
| `send_link` | "Texts" the claim, add-listing, review or quotes link (saved to `sms_outbox.jsonl`; a real SMS once the phone is connected) |
| `lookup_business` | Inbound: finds the caller's own business and its call brief |
| `search_businesses` | Finds businesses for a customer (vector search on the server) |
| `create_callback` | Asks a human from Tomdum to call back |
| `mark_do_not_call` | Adds them to `do_not_call.jsonl`; Puja will refuse to call them again |
| `end_call` | Hangs up |

**Why the first sentence is fixed.** The opening line ("Namaste, this is Puja from Tomdum, Tomdum's AI assistant...") comes straight from `call_script.toml`, not from the LLM. It's instant, and it always includes the AI disclosure.

**Why it feels fast.** The reply is *streamed*: Puja starts speaking as soon as the first sentence is ready, while the rest is still being written.

## Why there's a pause, and what cuts it

After you stop talking, four things happen in a row. Puja prints each one after every turn:

```
[end-of-turn wait 0.5s | speech-to-text 1.8s | brain first words 1.1s | voice first sound 0.4s | => about 3.8s ...]
```

| Step | What it is | What we do about it |
| --- | --- | --- |
| End-of-turn wait | How long you must be silent before Puja decides you've finished | 0.5 s (was 0.8). `--silence 0.4` is faster but may cut you off mid-pause |
| Speech-to-text | ElevenLabs turns your words into text | Sent as raw audio (the fastest upload). The next big win is ElevenLabs *realtime* speech-to-text, which transcribes while you talk |
| Brain first words | Gemini starts its answer | Fastest model first (`gemini-3.5-flash-lite`), minimal thinking, short answers, and streaming, so the first sentence leaves before the rest is written |
| Voice first sound | ElevenLabs starts speaking | Streaming audio plays as it arrives, and the next sentence is made while the first one plays. The model matters most: compare them with `python agent.py --check-voice` and set `ELEVENLABS_TTS_MODEL` |

Puja also says a short "हजुर" the instant you stop (`ack` in `call_script.toml`, `--no-ack` to turn it off). Like a person on the phone, it tells you she heard you while the rest happens.



From `call_script.toml`, in order:

1. **Confirm who:** "Am I speaking with someone from Glow Salon?" If it isn't the owner, she asks when to call back.
2. **Learn about them first:** if the brief is missing details, she asks up to three questions (what they offer, hours, WhatsApp, how customers find them) and saves the answers.
3. **Ask permission:** "Do you have two minutes?"
4. **Pitch, short and personal:** a free way for customers to find, call or WhatsApp them and see their reviews, even without a website. It's tied to one or two points from their brief.
5. **Handle questions and objections** from the knowledge base.
6. **Close:** text the claim link, take details now, or book a callback.
7. **Confirm and say goodbye.** If they say no at any point, she apologises, marks them do-not-call and hangs up.

## Backups: what happens when Google or ElevenLabs fails

Puja uses the best part that's working right now and switches by herself, so a weaker answer replaces a dropped call.

| Part | Normally | If it fails | Switches back |
| --- | --- | --- | --- |
| Brain (`--llm auto`, the default) | Gemini, with its own list of fallback models | the laptop's Ollama (`OLLAMA_URL`), in the **same turn**: the caller hears "एक छिन है", then the laptop answers | tries Gemini again after 30 s, then 60 s, 120 s ... at most 5 min |
| Ears | ElevenLabs Scribe | Whisper `large-v3-turbo` on the laptop GPU (loaded the first time it's needed, ~1 GB VRAM) | after 60 s |
| Voice | ElevenLabs | Piper Nepali voice on the CPU (`LOCAL_TTS`), sentence by sentence | after 60 s |

How it decides, in plain words: before each reply it skips anything that failed recently, and it asks the laptop "are you there, do you have the model?" (a 1.5-second check, repeated at most every 15 seconds). It tries Gemini for at most 3.5 seconds (`GEMINI_BUDGET`; the website's typed chat uses `GEMINI_CHAT_BUDGET`, 8 seconds). If Gemini fails before saying anything, the laptop answers the same turn. If it fails halfway through a sentence, those words can't be taken back, so Puja asks the caller to repeat. While Gemini is being tried, the laptop model is already being loaded into the GPU, so it's ready if needed.

**Be honest with yourself about the backups.** They keep a call alive. They don't sound like Puja on a good day:

- **qwen3:4b** is a small model. Its Nepali is clearly weaker than Gemini's, with more English words, simpler sentences and occasional grammar slips, and it follows the call steps less reliably. It's fine for "sorry, please call back" and basic questions, not for a sales pitch. If the laptop is asleep or off, there is no backup brain, so set the laptop not to sleep while plugged in (see the setup below).
- **Whisper** hears Nepali far worse than Scribe. Expect wrong words on names and places. Use `python agent.py --check-local-speech --record` to measure it on your own voice.
- **Piper's Nepali voice** is clear but flat and robotic, and it isn't Puja's ElevenLabs voice, so callers hear the voice change. Meta MMS (`LOCAL_TTS=mms`) is the other free option. Compare both with `--check-local-speech`.
- If the **internet** is down, Gemini and ElevenLabs are both gone at once, and so are the callers' search results from the server if the agent runs elsewhere. The laptop can then carry a whole call: laptop brain, Whisper and Piper. It works, but it's clearly degraded.
- **VRAM:** qwen3:4b (~3.5 GB) plus Whisper large-v3-turbo (~1 GB) fit in the 6 GB RTX 4050 only just. If the laptop prints that part of the model is on the CPU, use `LOCAL_STT_MODEL=small` or `OLLAMA_MODEL=qwen3:1.7b`.

The status page on the server ([`../status`](../status/)) shows all of this live: which parts are up, and what Puja is actually using.

### Making the laptop a reachable backup (once)

The router reaches the laptop's Ollama over the Wi-Fi. That matters most once Puja runs on the server. In PowerShell **as administrator** on the laptop:

```
setx OLLAMA_HOST 0.0.0.0 /M          # let Ollama answer on the LAN, not only on this laptop
New-NetFirewallRule -DisplayName "Ollama LAN" -Direction Inbound -Protocol TCP -LocalPort 11434 -RemoteAddress 192.168.0.0/24 -Action Allow
powercfg /change standby-timeout-ac 0  # never sleep while plugged in
ollama pull qwen3:4b
```

Then quit Ollama from the tray and start it again. Give the laptop a fixed IP in your router (DHCP reservation), so `OLLAMA_URL` doesn't change. Test from the server with `curl http://<laptop-ip>:11434/api/tags`. The firewall rule only allows your home network.

Local voice and ears (backups):
```
pip install piper-tts                 # Nepali voice, ~60 MB model downloads on first use
pip install torch transformers        # only if you want to try LOCAL_TTS=mms (large download)
python agent.py --check-local-speech --record
```

## Setup (Windows PowerShell)

```
cd path\to\laptop-voice-test
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env          # paste your GEMINI_API_KEY, ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID
```

Only for the local GPU parts (Whisper, Ollama):
```
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
ollama pull qwen3:4b
```

## Run

```
python agent.py --targets --area Baneshwor        # who should we call? unclaimed businesses with a phone number
python agent.py --outbound "Glow Salon"           # Puja calls them; you play the owner and say "Hello?"
python agent.py                                   # inbound: you call Tomdum, Puja answers
python agent.py --lang en                         # English instead of Nepali
python agent.py --outbound "Glow Salon" --text    # type instead of speaking, for quick tests
```

Before an outbound call it prints the call brief, so you can see what Puja knows.

## What it saves

| File | What's in it |
| --- | --- |
| `calls\<date>-inbound.json` / `-outbound.json` | The transcript of each call |
| `onboarding_leads.jsonl` | Details owners gave (new businesses and updates to existing pages) |
| `sms_outbox.jsonl` | Links Puja "texted" |
| `callbacks.jsonl` | Callback requests |
| `do_not_call.jsonl` | Businesses that asked not to be called |

These hold people's details, so `.gitignore` keeps them, and `.env`, out of git.

## Changing Puja

| You want to... | Edit |
| --- | --- |
| Change what she knows, or add an FAQ | `knowledge/tomdum.md` |
| Change her name, language, opening line or the call steps | `call_script.toml` |
| Change her voice | `ELEVENLABS_VOICE_ID` in `.env` (or `--voice` for Kokoro) |
| Make her answer sooner | `python agent.py --check-voice`, then `ELEVENLABS_TTS_MODEL` in `.env`; `END_OF_TURN_SILENCE=0.4` in `.env` |
| Change how she says "Tomdum" | Run `python agent.py --try-names` to hear each spelling, then set `ne = "..."` (or `en`) under `[pronunciation]` in `call_script.toml` |
| Fix a mishearing of the name | Add it to `heard_as` under `[pronunciation]` |
| Use a different Gemini model | `GEMINI_MODEL` in `.env` (default `gemini-3.5-flash-lite`, the fastest) |

## If something is off

| Problem | Try |
| --- | --- |
| `brief API unavailable` | The `call-brief` service isn't running on the server (see `../call-brief`). It falls back to the 14 sample businesses |
| ElevenLabs error 401 | Check `ELEVENLABS_API_KEY` in `.env` |
| Gemini error 400 or 404 about the model | Set `GEMINI_MODEL` in `.env` to a model your key can use |
| Gemini busy, slow or model not available | Puja says "एक छिन है" and moves to the next model in `GEMINI_FALLBACK_MODELS` (it waits at most 12 seconds for a model). If nothing answers she asks the caller to repeat instead of hanging up. `python agent.py --check-keys` shows which models work for your key and how fast |
| Keys not working | `python agent.py --check-keys` (also checks the laptop backup) |
| `brain 'laptop': DOWN` | The laptop is asleep or off, Ollama isn't running, or it isn't listening on the LAN. See "Making the laptop a reachable backup" |
| `[brain switched: gemini -> laptop]` | Gemini failed; the laptop answered. It tries Gemini again by itself |
| `Local backup voice 'piper' could not load` | `pip install piper-tts`, or set `LOCAL_TTS=none` to have no voice backup |
| It never hears you | `--threshold 0.008` |
| Background noise keeps triggering it | `--threshold 0.03` |
| Local model slow | It prints how much is on the GPU; under 100% means close other GPU apps or use `--ctx 4096` |

## Free mode: listening on the Nitro (stt_server.py)

The home server's CPU can't run Whisper (no AVX: it crashed with SIGILL), so in Free mode the website voice
and the phone agent send each utterance to the Nitro's GPU instead of ElevenLabs. On the Nitro:

1. In `laptop-voice-test\.env`: `STT_KEY=<long random string>` (optional: `LOCAL_STT_MODEL=large-v3-turbo`, `STT_PORT=8105`).
2. Allow the port for the home network only (PowerShell as admin):
   `New-NetFirewallRule -DisplayName "Puja STT" -Direction Inbound -LocalPort 8105 -Protocol TCP -Action Allow -RemoteAddress 192.168.0.0/24`
3. Start it: `cd C:\Users\Acer\tomdum-voice-agent\laptop-voice-test; .venv\Scripts\python stt_server.py`
   (or the venv you use for the agent). To start it at logon: Task Scheduler, "At log on", program = that python, argument `stt_server.py`, start in = this folder.

On the server, in both `web-support/.env` and `phone-bridge/.env`: `LOCAL_STT_URL=http://<Nitro IP>:8105` and
`LOCAL_STT_KEY=<same string>`, then restart tomdum-support and tomdum-phone. When the Nitro is off, a free-mode
website call says the office computer is off; the phone uses ElevenLabs for that turn instead.
Without LOCAL_STT_URL, Whisper is only used where a test run in a child process proves it works, so a CPU
without AVX can never crash a service again.
