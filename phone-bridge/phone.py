"""Control the call phone over ADB (tested on a Samsung Galaxy J2 / Android 7; written for any
Android 5 to 10 phone, including the Huawei P smart / EMUI 9): see who is calling, answer, dial, hang up.

No root and no app on the phone: everything uses `adb shell` commands that any phone with
USB debugging accepts.

    call state    dumpsys telephony.registry   mCallState 0 idle, 1 ringing, 2 in a call
    caller id     dumpsys telephony.registry   mCallIncomingNumber
    answered?     dumpsys telephony.registry   precise "foreground call state" (1 active, 3 dialing, 4 alerting)
                  or dumpsys telecom           the call's state (DIALING / ACTIVE)
    answer        input keyevent KEYCODE_CALL, then KEYCODE_HEADSETHOOK
    hang up       input keyevent KEYCODE_ENDCALL, then KEYCODE_HEADSETHOOK
    dial          am start -a android.intent.action.CALL -d tel:NUMBER

Android reports "in a call" as soon as it starts dialing, so for outgoing calls we read the
precise state to know when the other side really picks up. Check what your phone reports with:
    python phone_agent.py --watch
"""
import os
import re
import shutil
import subprocess
import threading
import time

IDLE, RINGING, IN_CALL = "idle", "ringing", "in call"
CALL_STATES = {"0": IDLE, "1": RINGING, "2": IN_CALL}
# android.telephony.PreciseCallState
PRECISE = {0: "idle", 1: "active", 2: "holding", 3: "dialing", 4: "alerting", 5: "incoming",
           6: "waiting", 7: "disconnected", 8: "disconnecting"}


class PhoneError(RuntimeError):
    pass


class Phone:
    def __init__(self, serial: str = ""):
        # A USB serial (76bacc69) or, for ADB over Wi-Fi, the phone's address (192.168.0.60:5555).
        self.serial = serial or os.environ.get("PHONE_ADB_ADDR") or os.environ.get("ADB_SERIAL", "")
        self.wifi = ":" in self.serial
        self.state, self.number, self.precise, self.telecom = IDLE, "", None, None
        self.last_ok = 0.0
        self._watching = False

    # ------------------------------------------------------------ adb

    def adb(self, *args: str, timeout: float = 10, retry: bool = True) -> str:
        cmd = ["adb"] + (["-s", self.serial] if self.serial and args[0] != "devices" else []) + list(args)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            r = None
        if r is not None and r.returncode == 0:
            return r.stdout
        err = "timed out" if r is None else (r.stderr or r.stdout).strip()
        if retry and self.wifi and args[0] != "devices":  # Wi-Fi link dropped: reconnect once and retry
            self.connect(quiet=True)
            return self.adb(*args, timeout=timeout, retry=False)
        raise PhoneError(f"adb {' '.join(args)} failed: {err}")

    def connect(self, quiet: bool = False) -> bool:
        """ADB over Wi-Fi: (re)connect to PHONE_ADB_ADDR. True if adb now sees the phone."""
        if not self.wifi:
            return True
        try:
            r = subprocess.run(["adb", "connect", self.serial], capture_output=True, text=True, timeout=8)
            out = (r.stdout + r.stderr).strip()
        except subprocess.TimeoutExpired:
            out = "timed out"
        ok = "connected" in out and "cannot" not in out and "failed" not in out
        if not quiet or not ok:
            print(f"  [adb connect {self.serial}: {out}]")
        return ok

    def check(self) -> str:
        """Make sure adb sees the phone. Returns a short description."""
        if shutil.which("adb") is None:
            raise PhoneError("adb not found. Install it with: sudo apt install adb")
        if self.wifi and not self.connect():
            raise PhoneError(f"Can't reach the phone at {self.serial} over Wi-Fi. Is it on the same network, "
                             f"and was 'adb tcpip 5555' run since it last restarted? (see README)")
        rows = [l.split() for l in self.adb("devices").splitlines()[1:] if l.strip()]
        ready = [r[0] for r in rows if len(r) > 1 and r[1] == "device"]
        if self.serial and self.serial not in ready:
            if len(ready) == 1 and not self.wifi:  # a different phone is plugged in (e.g. swapped the J2 for the Huawei)
                print(f"Note: ADB_SERIAL is {self.serial}, but the only phone plugged in is {ready[0]}; "
                      f"using that. Put ADB_SERIAL={ready[0]} in .env (or leave it empty).")
                self.serial = ready[0]
            else:
                seen = ", ".join(" ".join(r) for r in rows) or "nothing"
                raise PhoneError(f"Phone {self.serial} not ready (adb sees: {seen}). Check the USB cable "
                                 f"and accept the USB debugging prompt on the phone.")
        if not ready:
            raise PhoneError("No phone found by adb. Plug it in, enable USB debugging and accept the prompt.")
        if not self.serial:
            self.serial = ready[0]
        model = self.adb("shell", "getprop", "ro.product.model").strip()
        android = self.adb("shell", "getprop", "ro.build.version.release").strip()
        return f"{model} (Android {android}, serial {self.serial})"

    # ------------------------------------------------------------ reading the call state

    def read(self) -> dict:
        """One look at the phone. Returns state, number, precise (int or None), telecom (str or None)."""
        out = self.adb("shell", "dumpsys", "telephony.registry")
        states = re.findall(r"mCallState=(\d)", out)
        state = CALL_STATES.get(max(states), "?") if states else "?"  # dual SIM: one line per SIM
        numbers = [n.strip() for n in re.findall(r"mCallIncomingNumber=(.*)", out) if n.strip()]
        precise = None
        m = re.search(r"[Ff]oreground call state[:=]\s*(-?\d+)", out) or re.search(r"mForegroundCallState=(-?\d+)", out)
        if m:
            precise = int(m.group(1))
        telecom = None
        if state == IN_CALL:
            telecom = self._telecom_state()
        self.state, self.number, self.precise, self.telecom = state, numbers[0] if numbers else "", precise, telecom
        self.last_ok = time.time()
        return {"state": state, "number": self.number, "precise": precise, "telecom": telecom}

    def _telecom_state(self) -> str | None:
        """State of the current call as Telecom sees it (DIALING, ACTIVE ...), or None if not found."""
        try:
            out = self.adb("shell", "dumpsys", "telecom")
        except PhoneError:
            return None
        # Only the live calls (the "mCalls:" list), not the history further down.
        m = re.search(r"mCalls:\n((?:[ \t]+.*\n?)*)", out)
        block = m.group(1) if m else ""
        states = re.findall(r"\[TC@\d+[^,]*,\s*([A-Z_]+)", block) or \
            re.findall(r"\b(?:state|mState)[=:]\s*([A-Z_]+)", block)
        return states[0] if states else None

    def answered(self) -> bool | None:
        """For an outgoing call: True once the other side picked up, False while it rings,
        None if this phone doesn't tell us."""
        if self.precise in (3, 4):
            return False
        if self.precise == 1:
            return True
        if self.telecom in ("DIALING", "CONNECTING", "SELECT_PHONE_ACCOUNT", "PRE_DIAL_WAIT", "NEW"):
            return False
        if self.telecom == "ACTIVE":
            return True
        return None

    def watch(self, every: float = 0.7):
        """Keep reading the call state in the background, so checks during a call are instant."""
        if self._watching:
            return
        self._watching = True

        def loop():
            while True:
                try:
                    self.read()
                except PhoneError as e:
                    print(f"  [phone: {e}]")
                    time.sleep(3)
                time.sleep(every)

        threading.Thread(target=loop, daemon=True).start()
        self.read()

    def active(self) -> bool:
        """Still in a call? (For the conversation loop: False means the other side hung up.)"""
        if not self._watching:
            self.read()
        return self.state == IN_CALL or (time.time() - self.last_ok > 10)  # adb hiccup: assume still on

    # ------------------------------------------------------------ actions

    def key(self, name: str):
        self.adb("shell", "input", "keyevent", name)

    def _wait_for(self, want: str, seconds: float) -> bool:
        end = time.time() + seconds
        while time.time() < end:
            if self.read()["state"] == want:
                return True
            time.sleep(0.3)
        return False

    def answer(self) -> bool:
        """Pick up a ringing call. True if the phone is now in the call."""
        for k in os.environ.get("ANSWER_KEYS", "KEYCODE_CALL,KEYCODE_HEADSETHOOK").split(","):
            self.key(k.strip())
            if self._wait_for(IN_CALL, 3):
                return True
        return False

    def hang_up(self) -> bool:
        if self.read()["state"] == IDLE:
            return True
        for k in os.environ.get("HANGUP_KEYS", "KEYCODE_ENDCALL,KEYCODE_HEADSETHOOK").split(","):
            self.key(k.strip())
            if self._wait_for(IDLE, 3):
                return True
        return False

    def dial(self, number: str):
        number = clean_number(number)
        self.adb("shell", "am", "start", "-a", "android.intent.action.CALL", "-d", f"tel:{number}")
        if not self._wait_for(IN_CALL, 8):
            raise PhoneError("The phone did not start the call (screen locked, no SIM signal, or no credit?)")

    def wait_answered(self, timeout: float) -> bool | None:
        """After dial(): True when picked up, False if it rang out or was rejected, None if the phone
        doesn't report it (then we listen for 'hello' instead)."""
        end = time.time() + timeout
        seen_ringing = False
        while time.time() < end:
            if self.read()["state"] == IDLE:
                return False  # rejected, busy or unreachable
            a = self.answered()
            if a:
                return True
            if a is False:
                seen_ringing = True
            elif not seen_ringing:
                return None  # no precise state on this phone
            time.sleep(0.5)
        return False


def clean_number(number: str) -> str:
    """Digits (and a leading +) only. Raises PhoneError for something that isn't a phone number."""
    n = re.sub(r"[^\d+]", "", number or "")
    n = n[0] + n[1:].replace("+", "") if n else n
    if len(n.lstrip("+")) < 6:
        raise PhoneError(f"'{number}' doesn't look like a phone number")
    return n
