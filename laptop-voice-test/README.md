# Ravi, Tomdum's phone agent (laptop test)

Ravi answers calls to Tomdum like a receptionist, and calls businesses listed on Tomdum like a marketing officer. For now you talk to him through the laptop's mic and speakers (a headset works best). Later the phone on the server replaces the mic and speakers, and nothing else changes.

## How it works, in plain words

A phone agent is a loop of three parts:

```
you speak ─► EARS (speech-to-text) ─► BRAIN (LLM + Tomdum tools) ─► MOUTH (text-to-speech) ─► you hear
```

Each part has a cloud option and a local option, chosen with a flag:

| Part | Cloud (best for Nepali) | Local (free, offline, English) |
| --- | --- | --- |
| Brain `--llm` | `gemini` (default) | `ollama` with `qwen3:4b` on a GPU |
| Ears `--stt` | `elevenlabs` (Scribe) | `whisper` on the GPU |
| Mouth `--tts` | `elevenlabs` | `kokoro` (or `sapi`, the Windows voice) |

With the keys in `.env`, the defaults pick Gemini and ElevenLabs automatically. Without them, it falls back to the local parts.

**What makes Ravi know things.** The LLM is given four things at the start of each call (this is called the *system prompt*):

1. **Rules**: talk briefly, one question at a time, never invent prices or features, say you're an AI if asked.
2. **The knowledge base** (`knowledge/tomdum.md`): what Tomdum is, what's free, how to list and claim, FAQs and objections. It's plain English. Edit it and the next call uses it.
3. **The call script** (`call_script.toml`): Ravi's persona, language, opening lines and the steps of each kind of call.
4. **For outbound calls, a call brief**: what Tomdum's database knows about this business. That covers its listing, whether it's claimed, what its page is missing, its reviews, its page views, and how many similar businesses nearby are on Tomdum. It comes from the `call-brief` service on the server, so the pitch is personal ("your page has 3 reviews but no photos and nobody has claimed it").

**What makes Ravi do things.** *Tools* are functions the LLM can ask the program to run:

| Tool | What it does |
| --- | --- |
| `save_business_details` | Saves everything the owner said (hours, WhatsApp, services, owner name...) to `onboarding_leads.jsonl` for your team |
| `send_link` | "Texts" the claim, add-listing, review or quotes link (saved to `sms_outbox.jsonl`; a real SMS once the phone is connected) |
| `lookup_business` | Inbound: finds the caller's own business and its call brief |
| `search_businesses` | Finds businesses for a customer (vector search on the server) |
| `create_callback` | Asks a human from Tomdum to call back |
| `mark_do_not_call` | Adds them to `do_not_call.jsonl`; Ravi will refuse to call them again |
| `end_call` | Hangs up |

**Why the first sentence is fixed.** The opening line ("Namaste, this is Ravi from Tomdum, Tomdum's AI assistant...") comes straight from `call_script.toml`, not from the LLM. It's instant, and it always includes the AI disclosure.

**Why it feels fast.** The reply is *streamed*: Ravi starts speaking as soon as the first sentence is ready, while the rest is still being written.

## The outbound call script

From `call_script.toml`, in order:

1. **Confirm who:** "Am I speaking with someone from Glow Salon?" If it isn't the owner, he asks when to call back.
2. **Learn about them first:** if the brief is missing details, he asks up to three questions (what they offer, hours, WhatsApp, how customers find them) and saves the answers.
3. **Ask permission:** "Do you have two minutes?"
4. **Pitch, short and personal:** a free way for customers to find, call or WhatsApp them and see their reviews, even without a website. It's tied to one or two points from their brief.
5. **Handle questions and objections** from the knowledge base.
6. **Close:** text the claim link, take details now, or book a callback.
7. **Confirm and say goodbye.** If they say no at any point, he apologises, marks them do-not-call and hangs up.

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
python agent.py --outbound "Glow Salon"           # Ravi calls them; you play the owner and say "Hello?"
python agent.py                                   # inbound: you call Tomdum, Ravi answers
python agent.py --lang en                         # English instead of Nepali
python agent.py --outbound "Glow Salon" --text    # type instead of speaking, for quick tests
```

Before an outbound call it prints the call brief, so you can see what Ravi knows.

## What it saves

| File | What's in it |
| --- | --- |
| `calls\<date>-inbound.json` / `-outbound.json` | The transcript of each call |
| `onboarding_leads.jsonl` | Details owners gave (new businesses and updates to existing pages) |
| `sms_outbox.jsonl` | Links Ravi "texted" |
| `callbacks.jsonl` | Callback requests |
| `do_not_call.jsonl` | Businesses that asked not to be called |

These hold people's details, so `.gitignore` keeps them, and `.env`, out of git.

## Changing Ravi

| You want to... | Edit |
| --- | --- |
| Change what he knows, or add an FAQ | `knowledge/tomdum.md` |
| Change his name, language, opening line or the call steps | `call_script.toml` |
| Change his voice | `ELEVENLABS_VOICE_ID` in `.env` (or `--voice` for Kokoro) |
| Use a different Gemini model | `GEMINI_MODEL` in `.env` |

## If something is off

| Problem | Try |
| --- | --- |
| `brief API unavailable` | The `call-brief` service isn't running on the server (see `../call-brief`). It falls back to the 14 sample businesses |
| ElevenLabs error 401 | Check `ELEVENLABS_API_KEY` in `.env` |
| Gemini error 400 or 404 about the model | Set `GEMINI_MODEL` in `.env` to a model your key can use |
| It never hears you | `--threshold 0.008` |
| Background noise keeps triggering it | `--threshold 0.03` |
| Local model slow | It prints how much is on the GPU; under 100% means close other GPU apps or use `--ctx 4096` |
