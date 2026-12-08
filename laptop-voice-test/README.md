# Simulated calls on the laptop: talk to the Tomdum agent

Until the splitter arrives, you can have real spoken conversations with the agent on your Windows laptop. You talk into the mic, it answers out loud. It is the same loop that will run on phone calls: speech recognition on the RTX 4060 (faster-whisper), the LLM in Ollama, and a Windows voice. Later the phone call replaces the mic and speakers.

There are two kinds of simulated call:

- **Inbound support:** you are a customer calling Tomdum. The agent answers, looks up real listings (`businesses.json`, 14 Tomdum businesses), and takes callback requests.
- **Outbound marketing:** the agent calls a listed business and you play the owner. It introduces itself as Tomdum's AI assistant, asks if it's a good time, and then either invites them to claim their free listing (unclaimed) or asks if their details are up to date (claimed). If you say you're not interested, it apologises, adds you to the do-not-call list, and hangs up.

This version is **English only**. Nepali comes in phase 1 with Google speech-to-text and a Nepali voice.

## Setup (Windows PowerShell, not WSL)

```
cd path\to\laptop-voice-test
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
ollama pull qwen3:8b
```

The second `pip` line lets Whisper use the GPU. If the GPU still fails, the script says so and uses the CPU, which is slower but works.

Use a **headset** if you have one. With laptop speakers, the agent can hear its own voice.

## Run a call

```
python agent.py                                  # inbound: the agent answers, you are the caller
python agent.py --outbound "Tibet Rug House"     # outbound: say "Hello?" first, you are the owner
python agent.py --outbound "Hamro Jhola"         # a claimed listing, so a different pitch
```

Wait for "your turn, speak now", talk, then pause. The agent replies after a short silence. Say goodbye to end the call, or press Ctrl+C to "hang up".

Things to try on the inbound call:

- "Do you know any carpet shops in Boudha?"
- "Where can I buy paan in Balkumari?"
- "I own a shop, how do I get listed?"
- "Can someone call me back? My name is Ram."

On the outbound call, try "I'm busy, call later", then "Tell me more", then "Not interested, don't call again".

## What it saves

| File | What's in it |
| --- | --- |
| `calls\<date>-inbound.json` / `-outbound.json` | The transcript of each call |
| `callbacks.jsonl` | Callback requests |
| `do_not_call.jsonl` | Businesses that asked not to be called |

## If something is off

| Problem | Try |
| --- | --- |
| It never hears you | `--threshold 0.008` |
| Background noise keeps triggering it | `--threshold 0.03` |
| It mishears words | `--whisper medium` (slower but more accurate) |
| Replies are slow or memory runs out | `--model qwen3:4b` |
| You want to test without speaking | `--text` to type instead |

Send me the console output of one inbound and one outbound call, and tell me how fast and natural it felt.
