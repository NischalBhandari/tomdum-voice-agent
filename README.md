# tomdum-voice-agent

An AI phone agent, "Pujan", for [Tomdum](https://tomdum.com), a Kathmandu business directory. Pujan is Tomdum's receptionist for incoming calls and its marketing officer for outgoing ones. He calls businesses listed on Tomdum in Nepali, learns about them, explains why a free Tomdum page helps them reach customers even without a website, and onboards them. Calls go through an ordinary Android phone and SIM instead of a paid telephony service.

## How it works

```
 Business owner ──(mobile network)──> Android phone (Samsung Galaxy J2)
                                          │ call audio + call control (TRRS splitter + ADB)
                                          ▼
 Ubuntu home server (192.168.0.50) ─────────────────────────────────────────────
   agent (call loop, tools)  ◄──►  call-brief API :8101 ─┐
                             ◄──►  vector-search API :8100 ├─► Postgres (site DB, read-only)
                                                         ┘
        │ ears + voice                 │ brain
        ▼                              ▼
   ElevenLabs (Nepali STT + TTS)   Google Gemini (LLM)          optional: Ollama on the GPU laptop
```

- **Phone bridge:** the Galaxy J2 stays plugged into the home server. The server dials, answers and hangs up, and moves call audio in and out of the phone.
- **Brain, ears and voice:** Gemini, plus ElevenLabs speech-to-text and voice, all reached over the internet, so the whole agent can run on the server. Local options (Ollama and Whisper on the laptop GPU, Kokoro voice) remain as fallbacks.
- **What Pujan knows:** a knowledge base about Tomdum, a call script, and a per-business "call brief" from the site's database (claimed or not, what the page is missing, reviews, nearby competition).
- **What Pujan does:** saves onboarding details, texts claim and listing links, books callbacks, finds businesses for customers, and keeps a do-not-call list.

Full architecture plan: https://claude.ai/artifact/1sFzFy7PC7kyLqQMCQRtHn

## Repository layout

| Folder | What it is | Runs on |
| --- | --- | --- |
| [`bench-test/wired/`](bench-test/wired/) | Phase 0 bench test with a TRRS splitter cable into the server's audio jacks, plus ADB call control | Ubuntu server |
| [`bench-test/bluetooth/`](bench-test/bluetooth/) | Phase 0 bench test with no cables: the server pairs with the phone as a Bluetooth hands-free kit (oFono + PulseAudio) | Ubuntu server |
| [`phone-bridge/`](phone-bridge/) | Pujan on real calls: the server answers and dials through the Galaxy J2 over ADB, with the call audio on the cable. Runs as the `tomdum-phone` service | Ubuntu server |
| [`laptop-voice-test/`](laptop-voice-test/) | The agent, Pujan: knowledge base, call script, tools, and the call loop. For now you talk to him through a mic and speakers | Laptop now, server later |
| [`call-brief/`](call-brief/) | Read-only API: everything the database knows about one business before Pujan calls it, plus a list of whom to call | Ubuntu server |
| [`web-support/`](web-support/) | Pujan's private brain for the tomdum.com chat and voice widget. The widget, reCAPTCHA, limits and usage tracking live in the TomDum.com repo (apps/web, apps/api) | Ubuntu server |
| [`vector-search/`](vector-search/) | Semantic search over Tomdum listings: pgvector + Ollama bge-m3 + a small LAN API the agent calls | Ubuntu server |

Each folder has its own README with setup and run steps.

## Roadmap

1. **Phase 0, phone bridge:** prove the server can place and answer calls through the phone with clear audio both ways. No AI yet.
2. **Simulated calls:** the full conversation with Pujan through a mic and speakers, in Nepali with Gemini and ElevenLabs.
3. **Phase 1, real calls (now):** the agent runs on the server and talks on the phone line (`phone-bridge/`).
4. **Phase 2, outbound campaigns:** call lists from the database, always with the AI disclosure and the do-not-call list.

## Privacy

Call recordings, transcripts, onboarding leads, callback requests and the do-not-call list contain people's details, so `.gitignore` keeps them out of the repository, along with `.env` files holding API keys.
