# Phone bridge: Pujan on real phone calls

The home server answers and places calls through an Android phone plugged into it (first the Samsung Galaxy J2, now the Huawei P smart), and Pujan talks on them. This is the same Pujan as in `laptop-voice-test/` (same call script, knowledge base and tools). Only the mic and speakers are swapped for the phone line, and ADB picks up, dials and hangs up.

```
Caller ──(mobile network)──> Call phone ── TRRS splitter ──┬─ headphone ──> server mic-in (pink)   caller's voice -> Pujan's ears
                                │                         └─ mic <──────── server line-out (green) Pujan's voice -> caller
                                └── micro-USB (ADB): ringing? who? answer, dial, hang up
```

| File | What it does |
| --- | --- |
| `phone.py` | ADB control: reads the call state and caller number, answers, dials, hangs up, and tells when an outgoing call is picked up |
| `phone_agent.py` | The service: waits for calls and runs Pujan's conversation over the cable audio. Also `--outbound`, `--check`, `--watch`, `--levels` |
| `tomdum-phone.service` | systemd unit, so Pujan answers calls around the clock and restarts by herself |
| `.env.example` | Keys and phone settings. Copy to `.env` |

Sound devices are set in `.env` (`AUDIO_IN`, `AUDIO_OUT`). If a device can't run at the rate Pujan uses (16 kHz ears, 24 kHz voice), it is opened at its own rate (44.1 or 48 kHz) and the audio is resampled. Stereo-only devices are handled too.

## Rules for outgoing calls

Pujan only calls businesses that are listed on Tomdum (looked up through the call-brief API), never one on the do-not-call list, only within `CALL_HOURS` (default 10 to 18), and not the same business twice within `RECALL_DAYS` (default 7). His opening line always says he is Tomdum's AI assistant. If someone asks not to be called, he adds them to the do-not-call list. Every attempt is logged to `laptop-voice-test/outbound_calls.jsonl`.

## Setup on the server, step by step

Run these on the server as `nischal`. The bench test already installed adb and the sound packages and set the mixer levels, so this is only the new part.

**1. Get the code.** On the laptop, commit and push as usual. Then on the server:

```
cd /var/www/tomdum-voice-agent
git pull
cd phone-bridge
```

**2. Make the Python environment** (its own `.venv`, like the other folders):

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**3. Add the keys and settings.**

```
cp .env.example .env
nano .env
```

Paste `GEMINI_API_KEY`, `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` from your laptop's `laptop-voice-test/.env`. The phone settings are already filled in for `sysdefault`. Save with Ctrl+O, Enter, then Ctrl+X.

**4. Check everything without a call.**

```
.venv/bin/python phone_agent.py --check
```

You want to see the phone model and serial, `Sound input: OK`, `Sound output: OK`, and OK for Gemini and ElevenLabs. If the sound devices fail, run `.venv/bin/python phone_agent.py --list-devices` and put the right number in `AUDIO_IN` / `AUDIO_OUT` (6 worked in the bench test).

**5. Check that the server sees a call coming in.**

```
.venv/bin/python phone_agent.py --watch
```

Call the J2 from your mobile. A line with `state=ringing` and your number should appear. Hang up on your mobile, and it goes back to `state=idle`. Press Ctrl+C to stop.

## First test: call the J2 and Pujan answers

```
.venv/bin/python phone_agent.py --serve --once
```

Wait for `Pujan is ready. Waiting for calls.`, then call the J2 from your mobile. After about 2 seconds of ringing, Pujan picks up and greets you in Nepali. Talk to him as a customer would, for example ask for a good momo place in Baneshwor, then say goodbye. He hangs up, the transcript is saved in `laptop-voice-test/calls/`, and the program exits.

The screen shows what Pujan heard (`Caller: ...`), what he said, and how long each turn took.

If something is off:

| What happens | Fix |
| --- | --- |
| It rings but Pujan never answers | Look for `Could not answer` in the output. Make sure the J2's screen is on (Developer options, Stay awake). Then try `ANSWER_KEYS=KEYCODE_HEADSETHOOK` in `.env` |
| Silent both ways, or music on the J2 plays from its speaker | The J2 isn't detecting the splitter. Unplug and replug it firmly (no case), or restart the J2 with `adb reboot`. Music must stop coming from the speaker |
| Pujan's ears get nothing (peak about 0.001 in `--line-test`) | The server is listening on the wrong jack. If the cable is in the front mic jack: `amixer -c 0 sset 'Capture Source' 'Front Mic'` (or `'Rear Mic'` for the back), then `sudo alsactl store` |
| Peak 1.0 in `--line-test` (distorted, Pujan mishears) | Too loud: `amixer -c 0 sset Capture 50%` and lower the mic boost in `alsamixer`, then `sudo alsactl store` |
| Pujan answers but doesn't react when you talk | His ears are not hearing you. Run `--levels` (below) and lower `SPEECH_THRESHOLD`, or set `AUDIO_IN_GAIN=2` |
| Pujan keeps saying "हजुर" or answers when nobody spoke | The line noise is above the threshold. Run `--levels` and raise `SPEECH_THRESHOLD` |
| You hear Pujan distorted or too loud | Lower the green jack's volume in `alsamixer`, or set `AUDIO_OUT_GAIN=0.5` |
| Pujan cuts you off mid-sentence | Set `END_OF_TURN_SILENCE=0.8` |
| You hear a hum | Use the ground loop isolator from the bench test list |

**Setting the speech threshold.** Run `.venv/bin/python phone_agent.py --levels` while you're on a call with the J2 (answer it by hand, or run it during a test call). Stay quiet for a few seconds, then talk. Set `SPEECH_THRESHOLD` in `.env` to about three times the quiet level, and below the talking level.

## Run it as a service

When the first test works, let Pujan answer all the time:

```
sudo cp tomdum-phone.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now tomdum-phone
systemctl status tomdum-phone          # should say active (running)
journalctl -u tomdum-phone -f          # live log of every call; Ctrl+C to stop watching
```

After a `git pull` with changes: `sudo systemctl restart tomdum-phone`. To use the phone for something else (a bench test, `--watch`), stop it first with `sudo systemctl stop tomdum-phone`.

## Outgoing calls

These need the call-brief API (`call-brief/`) running on the server, because that is where Pujan gets each business's phone number and details. Set it up from its README first.

```
cd /var/www/tomdum-voice-agent/laptop-voice-test && ../phone-bridge/.venv/bin/python agent.py --targets --area Baneshwor
cd ../phone-bridge
.venv/bin/python phone_agent.py --outbound "<exact name or id>"
```

`--targets` lists businesses worth calling. `--outbound` shows the call brief and asks you to type `yes` before dialing. If the service is running, the call is queued and the service dials as soon as the line is free (watch it with `journalctl -u tomdum-phone -f`). For a first outbound test, pick a business whose owner you know, or your own listing.

Android says "in a call" as soon as it starts dialing, so Pujan checks the phone's detailed call state to know when they really pick up. Run `--watch` and dial out from the J2 by hand once: if you see `precise=3 (dialing)` change to `precise=1 (active)` when the other side answers, this works. If it shows `precise=not reported` and `telecom=-`, Pujan instead waits for the other side to say hello, which a caller tune can confuse. Tell me what `--watch` shows and I'll adjust.

### From the TomDum admin panel ("Call with Pujan")

While the service runs, it also listens on `127.0.0.1:8103` (never on the network) so the admin panel can queue a call.
Set the same long random `PHONE_INTERNAL_KEY` in `phone-bridge/.env` and in `TomDum.com/apps/api/.env`, then restart both.
In `/admin`, each business with a phone number gets a **Call** button: it shows earlier attempts and anything that
would stop a call (do-not-call list, outside `CALL_HOURS`, called within `RECALL_DAYS`, already queued), and
**Call now** queues it. The same checks run again when Pujan dials. Who asked for each call is logged in
`laptop-voice-test/outbound_requests.jsonl`; results stay in `outbound_calls.jsonl`.

The marketing script Pujan follows is `[outbound]` in `laptop-voice-test/call_script.toml`: the steps, plus
example lines in Nepali (`lines_ne`) and English (`lines_en`) that set the tone. Edit them there; no code changes.

## ADB over Wi-Fi (no USB cable)

The USB cable between the phone and the server can cause a ground loop: a buzz on Pujan's voice that goes away when you unplug the USB. It can also drop out during calls. To avoid both, control the phone over Wi-Fi instead. The server can stay on its network cable, as long as the phone's Wi-Fi is on the same router.

1. On the phone: connect to your Wi-Fi. Then in Settings > Wi-Fi > (menu) Advanced, set **Keep Wi-Fi on during sleep** to **Always**. Find its IP address (Settings > About phone > Status), for example `192.168.0.60`. In your router, give the phone a fixed IP (DHCP reservation) so the address doesn't change.
2. With the USB cable still plugged in, run on the server:
```
adb tcpip 5555
adb connect 192.168.0.60:5555
adb devices          # shows 192.168.0.60:5555  device
```
3. Unplug the USB cable and charge the phone from a wall charger, not from the server.
4. In `.env`: `PHONE_ADB_ADDR=192.168.0.60:5555`. Pujan connects to that address at startup, and reconnects by herself if the link drops.

After the phone restarts, ADB over Wi-Fi is switched off again. Plug the USB cable in once, run `adb tcpip 5555`, and unplug it.

Mixer settings that worked with the J2 on the rear jacks: Master 80%, Front 50%, Capture 70%, Rear Mic Boost 0, Capture Source Rear Mic (save them with `sudo alsactl store`).

## Using a different phone (Huawei P smart)

Nothing in the code is tied to the J2. To switch phones:

1. On the Huawei: Settings > System > About phone, tap **Build number** 7 times. Then Settings > System > Developer options: turn on **USB debugging**, **Allow ADB debugging in charge only mode** and **Stay awake**.
2. Stop the service if it runs (`sudo systemctl stop tomdum-phone`), move the USB cable and the splitter to the Huawei, and accept the "Allow USB debugging?" prompt on its screen (tick "Always allow").
3. `adb devices` should list it as `device`. Empty `ADB_SERIAL` in `.env` (or put the new serial there).
4. Play a song on the Huawei: it must NOT come out of its speaker (that means the splitter is detected). Then run `--check`, `--watch` (call it from your mobile) and `--line-test`.
5. If it rings but isn't answered, try `ANSWER_KEYS=KEYCODE_HEADSETHOOK` in `.env`. If Pujan's hang-up doesn't end the call, try `HANGUP_KEYS=KEYCODE_HEADSETHOOK,KEYCODE_ENDCALL`.

The mixer settings on the server (front mic jack, levels) stay the same, but re-check the level with `--line-test`, because each phone's headset output is a bit louder or quieter.

## Notes

- One program drives the phone at a time. `--serve` holds a lock, and `--outbound` hands its call to the running service.
- Caller numbers are saved with each call log, so Pujan's "send link" tool knows whom to text. Texts are still simulated (`sms_outbox.jsonl`).
- The server has no local Whisper (too little RAM), so if ElevenLabs is down, Pujan can't hear. The backup voice (Piper) and the backup brain (laptop Ollama) still work.
