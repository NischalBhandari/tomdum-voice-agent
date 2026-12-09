# Simulated calls on the laptop: talk to the Tomdum agent

Until the splitter arrives, you can have real spoken conversations with the agent on your Windows laptop. You talk into the mic, and it answers out loud. It is the same loop that will run on phone calls: speech recognition on the laptop's RTX 4050 (faster-whisper), the LLM in Ollama, and a local neural voice (Kokoro). Later the phone call replaces the mic and speakers.

There are two kinds of simulated call:

- **Inbound support:** you are a customer calling Tomdum. The agent knows what Tomdum offers (free listings, claiming a page, reviews, Get Quotes, the blog). It looks up listings (`businesses.json`, 14 sample Tomdum businesses), can **take down a new business listing on the call**, texts links, and takes callback requests.
- **Outbound marketing:** the agent calls a listed business and you play the owner. It introduces itself as Tomdum's AI assistant, asks if it's a good time, and then either invites them to claim their free listing (unclaimed) or asks if their details are up to date (claimed). If you say you're not interested, it apologises, adds you to the do-not-call list, and hangs up.

This version is **English only**. Nepali comes in phase 1 with Google speech-to-text and a Nepali voice.

## Setup (Windows PowerShell, not WSL)

```
cd path\to\laptop-voice-test
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
ollama pull qwen3:4b
```

The second `pip` line lets Whisper use the GPU. If the GPU still fails, the script says so and uses the CPU, which is slower but works.

If you set this up before, run `pip install -r requirements.txt` again to add the Kokoro voice. On the first run the script downloads the voice model (about 120 MB) into `models\`.

`qwen3:4b` (about 2.5 GB) and Whisper `small` fit together in the 4050's 6 GB of VRAM. The voice runs on the CPU, so it doesn't use VRAM. Close games and other GPU-heavy apps while testing.

Use a **headset** if you have one. With laptop speakers, the agent can hear its own voice.

## Run a call

```
python agent.py                                  # inbound: the agent answers, you are the caller
python agent.py --outbound "Tibet Rug House"     # outbound: say "Hello?" first, you are the owner
python agent.py --outbound "Hamro Jhola"         # a claimed listing, so a different pitch
```

At startup it prints how much of the LLM sits on the GPU. If that is under 100 percent, replies will be slow, so see the table below.

Wait for "your turn, speak now", talk, then pause. The agent starts speaking as soon as its first sentence is ready, and prints `[first words after N s]`. Say goodbye to end the call, or press Ctrl+C to "hang up".

Things to try on the inbound call:

- "What is Tomdum?"
- "Do you know any carpet shops in Boudha?"
- "I own a salon in Baneshwor, can you list it for me?"
- "Can you text me the link to write a review?"
- "Can someone call me back? My name is Ram."

On the outbound call, try "I'm busy, call later", then "Tell me more", then "Not interested, don't call again".

## Voices

`--voice` picks a Kokoro voice, for example `af_heart` (default), `af_bella`, `af_sarah`, `am_michael`, `am_adam`, `bf_emma` or `bm_george`. `--speed 1.1` talks faster. `--voice-quality full` uses the larger model, which sounds slightly better but is slower. `--voice sapi` goes back to the Windows voice.

## What it saves

| File | What's in it |
| --- | --- |
| `calls\<date>-inbound.json` / `-outbound.json` | The transcript of each call |
| `listing_leads.jsonl` | New businesses callers asked to list |
| `sms_outbox.jsonl` | Links the agent "texted" (on the real phone these go out as SMS) |
| `callbacks.jsonl` | Callback requests |
| `do_not_call.jsonl` | Businesses that asked not to be called |

These hold callers' details, so `.gitignore` keeps them out of git.

## If something is off

| Problem | Try |
| --- | --- |
| Model is not 100% on the GPU, or replies take more than a few seconds | Run `ollama ps` in another window during a call: the PROCESSOR column should say `100% GPU`. If not, close other GPU apps, then try `--ctx 2048`, `--whisper base`, or `--model qwen3:1.7b` |
| It still says it's thinking out loud | Update Ollama (`ollama --version`; the installer from ollama.com) |
| It never hears you | `--threshold 0.008` |
| Background noise keeps triggering it | `--threshold 0.03` |
| It mishears words | `--whisper medium` (slower but more accurate) |
| Answers are poor and you have VRAM to spare | `--model qwen3:8b` (may not fit in 6 GB with Whisper) |
| Voice fails to load | It falls back to the Windows voice and prints why; send me that line |
| You want to test without speaking | `--text` to type instead |

Send me the console output of one inbound and one outbound call, and tell me how fast and natural it felt.
