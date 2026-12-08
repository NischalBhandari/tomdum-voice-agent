# Phase 0 (Bluetooth): bench test with no cables

The Ubuntu 22.04 server pairs with the phone as a Bluetooth hands-free kit, the way a car stereo does. The phone sends call audio to the server, and the server can dial, answer and hang up. Use the Galaxy J2 (or the Huawei) as the dedicated call phone. While it is paired, all of that phone's calls go to the server.

Two pieces of software do the work:

- **oFono** handles call control (dial, answer, hang up) over Bluetooth.
- **PulseAudio** with its Bluetooth module carries the call audio.

This is a test setup. Bluetooth call audio is narrowband (8 kHz), so it sounds like a normal phone call, which is fine for the AI.

## 1. Check the server has Bluetooth

```
sudo apt update && sudo apt install bluez
bluetoothctl list
```

If that prints a `Controller` line, you have Bluetooth. If it prints nothing, buy a USB Bluetooth dongle (Bluetooth 4.0 or newer, any brand that says "Linux supported") and run the command again.

## 2. Install the software

```
sudo apt install ofono python3-dbus pulseaudio pulseaudio-module-bluetooth pulseaudio-utils
sudo usermod -aG bluetooth,audio $USER
```

Let your user talk to oFono (replace `YOURUSER` with your Linux user name):

```
sudo tee /etc/dbus-1/system.d/ofono-tomdum.conf >/dev/null <<'CONF'
<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-BUS Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <policy user="YOURUSER">
    <allow send_destination="org.ofono"/>
  </policy>
</busconfig>
CONF
```

Tell PulseAudio to use oFono for phone calls. Edit `/etc/pulse/default.pa`, find the line `load-module module-bluetooth-discover` and change it to:

```
load-module module-bluetooth-discover headset=ofono
```

On a server with no desktop, keep PulseAudio running for your user even when you are not logged in:

```
sudo loginctl enable-linger $USER
```

Then reboot so everything starts in the right order (oFono before PulseAudio).

## 3. Pair the phone

On the phone, turn on Bluetooth and keep the Bluetooth screen open. On the server:

```
bluetoothctl
  power on
  agent on
  default-agent
  scan on              # wait until the phone's name appears, note its address
  pair XX:XX:XX:XX:XX:XX
  trust XX:XX:XX:XX:XX:XX
  connect XX:XX:XX:XX:XX:XX
  quit
```

Accept the pairing code on the phone, and allow access to contacts and calls if it asks. On the phone, in the paired device's settings, make sure **Call audio** (or "Phone calls") is on.

## 4. Run the test

Copy the script to the server, for example from the laptop: `scp bt_bench_test.py <user>@192.168.0.50:~/`

```
python3 bt_bench_test.py status              # should print the phone's name
python3 bt_bench_test.py dial 98XXXXXXXX     # calls your second phone
python3 bt_bench_test.py answer              # then call the J2's number from your second phone
```

In both tests you should hear a tone on the second phone, then speak for 8 seconds and hear your own voice played back. The recording is saved as `bt_recording.wav`.

**Pass:** dial, answer and hang-up all work, and the tone and playback are clear on the second phone.

## Troubleshooting

| What you see | Try |
| --- | --- |
| `No Bluetooth phone found in oFono` | `systemctl status ofono` should be running. Disconnect and reconnect the phone in `bluetoothctl`. |
| `org.freedesktop.DBus.Error.AccessDenied` | The oFono policy file has the wrong user name, or you did not reboot after adding it. |
| Call works but `no Bluetooth audio appeared` | Check `/etc/pulse/default.pa` has `headset=ofono`, then `systemctl --user restart pulseaudio` and reconnect the phone. `pactl list cards` should show a `bluez_card` with a headset profile. |
| You hear the call on the server's speakers | The script turns this off during the test; for a permanent fix, comment out `load-module module-bluetooth-policy` in `/etc/pulse/default.pa`. |
| Audio is choppy or silent on a USB dongle | Some cheap dongles do not carry call audio (SCO) well on Linux. A different chipset (Intel or Realtek) usually fixes it. |

Send me the output of `status` and the two tests, and say how the audio sounded.
