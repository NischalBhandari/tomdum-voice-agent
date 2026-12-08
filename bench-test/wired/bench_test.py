"""Phase 0 bench test for the Tomdum AI phone agent.

Checks the whole phone bridge before any AI is involved:
  1. ADB can see the phone and read its call state.
  2. The server can dial a number through the phone.
  3. Audio played on the server is heard on the other end of the call.
  4. Audio from the other end is recorded on the server.

Run on the home server the phone is plugged into (Linux or Windows):
    pip install sounddevice soundfile numpy
    python bench_test.py --list-devices
    python bench_test.py --dial 98XXXXXXXX --in 3 --out 5

Call your own second phone, answer it, and listen for the tone, then speak
for a few seconds. The recording is saved to bench_recording.wav.
"""

import argparse
import shutil
import subprocess
import sys
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000  # phone audio is narrowband; 16 kHz is plenty
CALL_STATES = {"0": "idle", "1": "ringing", "2": "in call"}


def adb(*args: str) -> str:
    """Run an adb command and return its output."""
    result = subprocess.run(["adb", *args], capture_output=True, text=True, timeout=20)
    if result.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def check_adb() -> None:
    if shutil.which("adb") is None:
        sys.exit("adb not found. Install Android platform-tools and add it to PATH.")
    devices = [l for l in adb("devices").splitlines()[1:] if l.strip().endswith("device")]
    if not devices:
        sys.exit(
            "No phone found. Enable USB debugging on the phone "
            "(Settings > System > Developer options) and accept the prompt."
        )
    print(f"Phone connected: {devices[0].split()[0]}")


def call_state() -> str:
    """0 = idle, 1 = ringing, 2 = off-hook (in a call)."""
    out = adb("shell", "dumpsys", "telephony.registry")
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("mCallState="):
            return line.split("=", 1)[1].strip()
    return "?"


def dial(number: str) -> None:
    adb("shell", "am", "start", "-a", "android.intent.action.CALL", "-d", f"tel:{number}")


def hang_up() -> None:
    adb("shell", "input", "keyevent", "KEYCODE_ENDCALL")


def tone(seconds: float = 2.0, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list-devices", action="store_true", help="show audio devices and exit")
    p.add_argument("--dial", help="number to call, e.g. your second phone")
    p.add_argument("--in", dest="in_dev", type=int, help="input device index (USB sound card mic/line-in)")
    p.add_argument("--out", dest="out_dev", type=int, help="output device index (USB sound card headphones)")
    p.add_argument("--seconds", type=float, default=10, help="how long to record after the tone")
    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    check_adb()
    print(f"Call state: {CALL_STATES.get(call_state(), 'unknown')}")
    if not args.dial:
        print("ADB works. Add --dial NUMBER --in N --out N to test a real call.")
        return

    print(f"Dialing {args.dial} ...")
    dial(args.dial)

    # Android reports off-hook as soon as it dials, so give the other side time to answer.
    input("Answer the call on the other phone, then press Enter here ... ")

    print("Playing a 2 second tone into the call. Listen on the other phone.")
    sd.play(tone(), SAMPLE_RATE, device=args.out_dev, blocking=True)

    print(f"Now speak into the other phone. Recording {args.seconds:.0f} seconds ...")
    rec = sd.rec(int(args.seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1,
                 device=args.in_dev, dtype="float32", blocking=True)
    sf.write("bench_recording.wav", rec, SAMPLE_RATE)
    peak = float(np.abs(rec).max())
    print(f"Saved bench_recording.wav (peak level {peak:.2f}; under 0.02 means no audio came through).")

    print("Playing the recording back into the call so the other side hears itself.")
    sd.play(rec, SAMPLE_RATE, device=args.out_dev, blocking=True)

    hang_up()
    time.sleep(1)
    print(f"Hung up. Call state: {CALL_STATES.get(call_state(), 'unknown')}")


if __name__ == "__main__":
    main()
