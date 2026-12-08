# Phase 0: phone bridge bench test

Goal: prove that the home server (192.168.0.50) can place a call through a phone that stays plugged into it, and send and receive clear audio, before any AI is added. The laptop stays free; in phase 1 the server streams call audio over the LAN to the laptop's GPU.

Phone: Samsung Galaxy J2 (3.5 mm jack, micro-USB) as the dedicated call phone. The Huawei P smart also works the same way if you prefer it.

## What to buy

| Item | What to ask for | Why |
| --- | --- | --- |
| TRRS splitter cable | 3.5 mm 4-pole male to two 3.5 mm female (one mic, one headphone), "CTIA" standard | Splits the phone's headset jack into earpiece audio and mic audio |
| Two 3.5 mm male-to-male aux cables | Stereo, about 0.5 to 1 m | Connect the splitter to the server's audio jacks |
| Micro-USB data cable | Must carry data, not charge-only | ADB control of the phone, and keeps it charged |
| Ground loop isolator (only if you hear a hum) | 3.5 mm ground loop noise isolator | Removes buzz when phone and server share USB ground |

Your server has separate pink (mic) and green (headphone) jacks, so no USB sound card is needed.

## Wiring

```
Phone headset jack ── TRRS splitter ──┬─ headphone plug ── aux ──> server MIC IN (pink)       caller's voice into the server
                                      └─ mic plug       ── aux <── server HEADPHONE OUT (green) AI voice into the call
Phone micro-USB ───────────────────────── server USB (ADB)
```

When the splitter is plugged in, the phone should show a headset icon and route calls through it.

## Phone setup

1. Settings > About phone > Software information > tap **Build number** 7 times to enable Developer options.
2. Settings > Developer options > turn on **USB debugging** and **Stay awake**.
3. Plug into the server and accept the "Allow USB debugging" prompt (tick "Always allow"). On a server with no screen, run `adb devices` once; the prompt appears on the phone.

## Server setup (Ubuntu 22.04)

```
sudo apt update
sudo apt install adb android-sdk-platform-tools-common python3-venv libportaudio2 alsa-utils
sudo usermod -aG plugdev,audio $USER     # then log out and back in
python3 -m venv ~/phone-agent && source ~/phone-agent/bin/activate
pip install sounddevice soundfile numpy
adb devices        # the phone should be listed as "device"
```

Set the levels with `alsamixer` (F6 picks the onboard sound card, F4 shows capture):

- **Capture / Mic** (pink jack): about 50 percent, and press Space so it shows CAPTURE.
- **Master / Headphone** (green jack): start at 20 to 30 percent. The phone's mic input is sensitive, so higher levels distort the AI's voice.
- Turn **Mic Boost** off or to its lowest step.

Copy the script to the server, for example from the laptop: `scp bench_test.py <user>@192.168.0.50:~/`

Quick check without a call: `arecord -l` and `aplay -l` should list the onboard card.

## Run

```
python3 bench_test.py --list-devices            # find the input and output device numbers
python3 bench_test.py                           # checks ADB and reads the call state
python3 bench_test.py --dial 98XXXXXXXX --in 3 --out 5
```

Call your own second phone. You should hear a tone, then your own voice played back. The script saves `bench_recording.wav`.

**Pass:** the tone and the playback are clear on the second phone, and the recording's peak level is above 0.02.

Send me the script's output (and say how it sounded) and I'll move on to phase 1, the AI agent.
