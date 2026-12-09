# tomdum-voice-agent

A self-hosted AI phone agent for [Tomdum](https://tomdum.com), a Kathmandu business listing, blog and news site. It answers customer support calls and makes outbound marketing calls to listed businesses, using an ordinary Android phone and SIM instead of a paid telephony service.

## How it works

```
 Caller  ──(mobile network)──>  Android phone (Samsung Galaxy J2)
                                   │  call audio + call control
                                   │  (wired TRRS splitter + ADB, or Bluetooth hands-free)
                                   ▼
                          Ubuntu 22.04 home server (192.168.0.50)
                                   │  call audio streamed over the LAN
                                   ▼
                       Windows laptop, RTX 4050 6 GB (AI brain)
                         speech-to-text  ->  LLM + Tomdum tools  ->  text-to-speech
                         local: faster-whisper, Ollama        cloud: Google Chirp STT, Gemini (Nepali)
```

- **Phone bridge:** the Galaxy J2 stays plugged into the home server. The server dials, answers and hangs up, and moves call audio in and out of the phone.
- **AI:** the laptop's GPU runs speech recognition and the language model. Google Cloud handles Nepali speech and language in phase 1.
- **Tools:** the agent looks up real Tomdum listings, takes callback requests, and keeps a do-not-call list.

Full architecture plan: https://claude.ai/artifact/1sFzFy7PC7kyLqQMCQRtHn

## Repository layout

| Folder | What it is | Runs on |
| --- | --- | --- |
| [`bench-test/wired/`](bench-test/wired/) | Phase 0 bench test with a TRRS splitter cable into the server's audio jacks, plus ADB call control | Ubuntu server |
| [`bench-test/bluetooth/`](bench-test/bluetooth/) | Phase 0 bench test with no cables: the server pairs with the phone as a Bluetooth hands-free kit (oFono + PulseAudio) | Ubuntu server |
| [`laptop-voice-test/`](laptop-voice-test/) | Simulated calls: talk to the agent through the laptop's mic and speakers (inbound support and outbound marketing, English) | Windows laptop |
| [`vector-search/`](vector-search/) | Semantic search over Tomdum listings: pgvector + Ollama bge-m3 + a small LAN API the agent calls | Ubuntu server |

Each folder has its own README with setup and run steps.

## Roadmap

1. **Phase 0, phone bridge:** prove the server can place and answer calls through the phone with clear audio both ways (wired or Bluetooth). No AI yet.
2. **Laptop simulation:** the full conversation loop (Whisper, Ollama, text-to-speech, Tomdum tools) tested with a mic and speakers.
3. **Phase 1, inbound support:** connect the phone bridge to the AI over the LAN; add Nepali with Google Chirp 3 speech-to-text and Gemini.
4. **Phase 2, outbound marketing:** calls to listed businesses only, with the agent saying it is an AI and honouring the do-not-call list.

## Privacy

Call recordings, transcripts, callback requests and the do-not-call list contain callers' personal details, so `.gitignore` keeps them out of the repository, along with cloud credentials.
