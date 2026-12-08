#!/usr/bin/env python3
"""Bluetooth bench test for the Tomdum AI phone agent (no cables).

The Ubuntu server acts as a Bluetooth hands-free kit (HFP) for the phone,
like a car stereo. oFono controls calls; PulseAudio carries the call audio.

  python3 bt_bench_test.py status              # is the phone connected as a modem?
  python3 bt_bench_test.py dial 98XXXXXXXX     # call out, play a tone, record, play back
  python3 bt_bench_test.py answer              # wait for an incoming call and do the same

Needs: sudo apt install ofono python3-dbus pulseaudio-utils
"""

import math
import struct
import subprocess
import sys
import time
import wave

import dbus

RATE = 16000
RECORD_SECONDS = 8


# ---------- call control through oFono ----------

def bus():
    return dbus.SystemBus()


def find_hfp_modem():
    """Return the D-Bus path of the phone's HFP modem, powering it on if needed."""
    manager = dbus.Interface(bus().get_object("org.ofono", "/"), "org.ofono.Manager")
    for path, props in manager.GetModems():
        if props.get("Type") == "hfp":
            modem = dbus.Interface(bus().get_object("org.ofono", path), "org.ofono.Modem")
            if not props.get("Powered"):
                modem.SetProperty("Powered", dbus.Boolean(True), timeout=60)
            if not props.get("Online"):
                modem.SetProperty("Online", dbus.Boolean(True), timeout=60)
            return path, props.get("Name", path)
    sys.exit("No Bluetooth phone found in oFono. Pair and connect the phone first (see README).")


def calls_iface(modem_path):
    return dbus.Interface(bus().get_object("org.ofono", modem_path), "org.ofono.VoiceCallManager")


def call_states(modem_path):
    return {str(p): str(props["State"]) for p, props in calls_iface(modem_path).GetCalls()}


def wait_for(modem_path, wanted, timeout):
    end = time.time() + timeout
    while time.time() < end:
        for path, state in call_states(modem_path).items():
            if state in wanted:
                return path, state
        time.sleep(0.5)
    return None, None


# ---------- audio through PulseAudio ----------

def bluez_device(kind):
    """Find the phone's Bluetooth sink or source in PulseAudio."""
    out = subprocess.run(["pactl", "list", "short", kind], capture_output=True, text=True).stdout
    for line in out.splitlines():
        name = line.split("\t")[1]
        if name.startswith("bluez_") and not name.endswith(".monitor"):
            return name
    return None


def wait_for_audio(timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        sink, source = bluez_device("sinks"), bluez_device("sources")
        if sink and source:
            return sink, source
        time.sleep(0.5)
    sys.exit("Call is up but no Bluetooth audio appeared in PulseAudio. See Troubleshooting in the README.")


def stop_loopback():
    """PulseAudio's Bluetooth policy may loop call audio to the server's own speakers and mic; turn that off."""
    out = subprocess.run(["pactl", "list", "short", "modules"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        idx, name = line.split("\t")[:2]
        if name == "module-loopback":
            subprocess.run(["pactl", "unload-module", idx])


def write_tone(path, seconds=2.0, freq=440.0):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        frames = b"".join(
            struct.pack("<h", int(9000 * math.sin(2 * math.pi * freq * i / RATE)))
            for i in range(int(RATE * seconds))
        )
        w.writeframes(frames)


def run_audio_test(sink, source):
    write_tone("tone.wav")
    print("Playing a 2 second tone into the call. Listen on the other phone.")
    subprocess.run(["paplay", f"--device={sink}", "tone.wav"], check=True)

    print(f"Now speak into the other phone. Recording {RECORD_SECONDS} seconds ...")
    rec = subprocess.Popen(["parecord", f"--device={source}", "--file-format=wav",
                            f"--rate={RATE}", "--channels=1", "bt_recording.wav"])
    time.sleep(RECORD_SECONDS)
    rec.terminate()
    rec.wait()
    print("Saved bt_recording.wav. Playing it back into the call.")
    subprocess.run(["paplay", f"--device={sink}", "bt_recording.wav"], check=True)


# ---------- main ----------

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("status", "dial", "answer"):
        sys.exit(__doc__)
    modem, name = find_hfp_modem()
    print(f"Phone connected over Bluetooth: {name} ({modem})")
    mode = sys.argv[1]
    if mode == "status":
        print(f"Current calls: {call_states(modem) or 'none'}")
        return

    if mode == "dial":
        if len(sys.argv) < 3:
            sys.exit("Usage: bt_bench_test.py dial NUMBER")
        print(f"Dialing {sys.argv[2]} ...")
        calls_iface(modem).Dial(sys.argv[2], "")
        print("Answer on the other phone.")
    else:
        print("Waiting up to 2 minutes for an incoming call. Call the SIM in the phone now.")
        path, _ = wait_for(modem, {"incoming"}, 120)
        if not path:
            sys.exit("No incoming call.")
        print("Ringing. Answering ...")
        dbus.Interface(bus().get_object("org.ofono", path), "org.ofono.VoiceCall").Answer()

    path, _ = wait_for(modem, {"active"}, 60)
    if not path:
        calls_iface(modem).HangupAll()
        sys.exit("Call was not answered within 60 seconds.")
    print("Call is active.")

    stop_loopback()
    sink, source = wait_for_audio()
    print(f"Audio devices: sink={sink} source={source}")
    try:
        run_audio_test(sink, source)
    finally:
        calls_iface(modem).HangupAll()
        print("Hung up.")


if __name__ == "__main__":
    main()
