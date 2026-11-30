"""Robotic hand + arm control — persistent serial link to the ESP32 firmware.

Opens the serial port ONCE and holds it, so the ESP32 keeps its pose between
commands (no reset-per-command). The single connect at startup resets the ESP32;
its servos stay limp (or keep holding, after an ESP32-only reset) until commanded.
Stella sends short gesture names ("hello", "middle", "thumbs", ...) and the ESP32
performs the smooth motion.

Arm routines (the 5-servo arm on the same board, PCA9685 ch5-9): a routine is a
list of firmware commands; after each one the firmware prints a "done" line
(pose done / home reached / "(chN) at" / the gesture's name), so the routine
flows step to step without fixed pauses. Routines run on a background thread,
one at a time; `hand.arm_gestures: false` turns them off (fingers only).
"""

from __future__ import annotations

import logging
import threading
import time

try:
    import serial  # pyserial
    SERIAL_OK = True
except Exception:  # pragma: no cover
    serial = None
    SERIAL_OK = False

logger = logging.getLogger("Hand")

# friendly name -> firmware command
GESTURES = {
    "wave": "hello", "hello": "hello", "hi": "hello",
    "fist": "fist", "home": "fist", "close": "fist",
    "open": "open", "openhand": "open",
    "thumbs_up": "thumbs", "thumbsup": "thumbs", "thumbs": "thumbs",
    "point": "point", "peace": "peace", "victory": "peace",
    "middle_finger": "middle", "middle": "middle",
    "middle_finger_hold": "middlehold", "raise_middle": "middlehold",
    "lower": "fist", "rest": "fist", "lower_hand": "fist",
    "handshake": "handshake", "shake_hands": "handshake", "shake_hand": "handshake",
    "shake": "handshake", "hand_shake": "handshake",
}

# --- arm routines (values are the firmware's COMMANDED microseconds) ---
ARM_CH = (5, 6, 7, 8, 9)                          # wrist roll, wrist pitch, elbow, shoulder, base
DEFAULT_ARM_HOME = (1660, 2119, 2650, 2200, 1516)  # must match the firmware's built-in home
WRIST_UP = 750                                    # wrist pitch all the way up (toward the camera) from home
# roll pitch elbow shoulder base: upper arm vertical, forearm out, palm on its side (roll at its end)
HANDSHAKE_POSE = "pose 2560 1429 1660 1108 1426"
OFFER_SPEED = 9                                   # the reach to the handshake point is quicker than other moves
OFFER_BLEND = 45                                  # % of a joint's move the next one overlaps while reaching
NO_WAVE_AFTER_SHAKE = 20.0                        # s: a wave right after a handshake is skipped (double gesture)
WRIST_SHAKE = "osc 6 100 700 4"                   # the shake is done by the wrist (the elbow overloads)
STEP_TIMEOUT = 30.0                               # s without a step's done line -> stop the routine
ARM_SPEED = 6                                     # firmware `spd` (us per 20 ms tick; wrist x1.8, shoulder x0.8)
# fingers ch0-4 = pinky ring middle index thumb; must match OPEN_US / CLOSE_US in servos.cpp
FINGER_OPEN_US = (1500, 1500, 1500, 1500, 2000)
FINGER_CLOSE_US = (2600, 2600, 2600, 2600, 500)
FINGER_GAP_S = 0.03                               # the firmware starts one finger move per 20 ms tick


def _done_test(cmd: str):
    """How the firmware reports that `cmd` has finished, or None for an instant command."""
    w = cmd.split()
    if w[0] == "pose":
        return lambda line: line == "pose done"
    if w[0] == "home":
        return lambda line: line == "home reached"
    if w[0] in ("j", "osc") and len(w) > 1 and w[1].isdigit() and int(w[1]) >= 5:
        tag = f"(ch{w[1]}) at"
        return lambda line: tag in line
    if w[0] in ("hello", "open", "fist", "middle", "middlehold"):
        return lambda line: line == w[0]
    return None


class Hand:
    def __init__(self, port="/dev/ttyUSB0", baud=115200, enabled=True, link=None,
                 arm_gestures=True, arm_home=None):
        # link: an object with send_line(str)->bool and an `available` property
        # (the EyeController). When given, the hand shares that ONE serial link
        # because the hand and eyes are the same ESP32-S3 on one USB cable; the
        # hand opens no port of its own.
        self.port = port
        self.baud = baud
        self._link = link
        self.enabled = bool(enabled) and (SERIAL_OK or link is not None)
        self._ser = None
        self._lock = threading.Lock()
        # arm routines need the hand's own serial port (they read the done lines)
        self.arm_gestures = bool(arm_gestures)
        self.arm_home = tuple(arm_home) if arm_home and len(arm_home) == 5 else DEFAULT_ARM_HOME
        self._busy = False
        self._abort = False
        self._last_handshake = 0.0
        self._mirroring = False      # "copy my hand": wrist held up, other arm moves wait
        self._mirror_lifted = False
        self._finger_up = False      # middle finger held up with the wrist lifted, until "rest"
        if self._link is None and self.enabled:
            self._connect()

    def _resolve_port(self) -> str:
        """Allow a /dev/serial/by-id glob (e.g. 'usb-1a86_*-if00') so the hand
        never grabs another board's /dev/ttyACMn (the eyes' ESP32-C3 took
        ttyACM0 the day it was plugged in). Returns the first match, or the
        configured string unchanged when it has no wildcard."""
        if "*" not in self.port and "?" not in self.port:
            return self.port
        import glob
        matches = sorted(glob.glob(self.port))
        if not matches:
            raise FileNotFoundError(f"no serial device matches {self.port}")
        return matches[0]

    def _connect(self):
        try:
            self._ser = serial.Serial(self._resolve_port(), self.baud, timeout=1, write_timeout=2)
            time.sleep(2.5)   # the ESP32 resets on connect; let it boot (servos stay limp until commanded)
            logger.info("Hand connected on %s (ESP32 restarted, servos limp until commanded)", self.port)
        except Exception as exc:
            logger.warning("Hand serial connect failed (%s): %s", self.port, exc)
            self._ser = None

    @property
    def available(self) -> bool:
        if self._link is not None:
            return bool(getattr(self._link, "available", False))
        return self.enabled and self._ser is not None

    def reconnect(self, port: str = None) -> bool:
        """Re-open the serial link (e.g. after the ESP32 got a new /dev port)."""
        if self._link is not None:
            return self.available   # the shared link (eyes) owns reconnection
        if not self.enabled:
            return False
        with self._lock:
            if self._ser:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
        if port:
            self.port = port
        self._connect()
        return self.available

    def send(self, cmd: str) -> bool:
        if self._link is not None:
            return self._link.send_line(cmd.strip())
        if not self.available:
            return False
        with self._lock:
            try:
                self._ser.write((cmd.strip() + "\n").encode())
                return True
            except Exception as exc:
                logger.warning("hand send failed: %s", exc)
                return False

    def gesture(self, name: str) -> bool:
        cmd = GESTURES.get(str(name).lower().strip().replace(" ", "_"))
        if not cmd:
            logger.info("unknown gesture: %s", name)
            return False
        logger.info("gesture: %s", cmd)
        if cmd == "hello":
            return self.wave()
        if cmd == "handshake":
            return self.handshake()
        if cmd in ("middle", "middlehold"):
            return self.middle_finger(hold=(cmd == "middlehold"))
        if cmd == "fist" and self._finger_up:     # "rest" after a held middle finger: arm home
            return self.lower_finger()
        if self._busy:
            logger.info("arm routine running - gesture %s skipped", cmd)
            return False
        return self.send(cmd)

    # ---------------------------------------------------------------- arm routines
    @property
    def arm_busy(self) -> bool:
        return self._busy

    def _arm_ready(self):
        """Switch on any limp arm joint at its home value (a limp arm rests at home).
        A joint that is already on just answers 'already ON'. Also sets the arm speed
        (an ESP32 reset puts it back to the firmware default)."""
        return [f"spd {ARM_SPEED}"] + [f"en {c} {v}" for c, v in zip(ARM_CH, self.arm_home)]

    def _run_steps(self, name, steps):
        ser = self._ser
        try:
            with self._lock:
                ser.reset_input_buffer()
            for cmd in steps:
                no_wait = cmd.startswith("~")               # "~cmd": send and go on (runs alongside)
                cmd = cmd.lstrip("~")
                test = None if no_wait else _done_test(cmd)
                with self._lock:
                    ser.write((cmd + "\n").encode())
                if test is None:
                    continue
                end = time.time() + STEP_TIMEOUT
                while True:
                    if self._abort:
                        logger.info("arm routine %s stopped", name)
                        return
                    if time.time() > end:
                        logger.warning("arm routine %s: '%s' never finished - stopped", name, cmd)
                        return
                    line = ser.readline().decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    if "ALL LIMP" in line or "PCA9685 reset" in line:
                        logger.warning("arm routine %s stopped: %s", name, line)
                        return
                    if test(line):
                        break
            logger.info("arm routine %s done", name)
        except Exception as exc:
            logger.warning("arm routine %s failed: %s", name, exc)
        finally:
            self._busy = False

    def _start_routine(self, name, steps, mirror=False) -> bool:
        if not (self.arm_gestures and self.available and self._link is None):
            return False
        if self._mirroring and not mirror:
            logger.info("copying a hand - %s skipped", name)
            return False
        if self._busy:
            logger.info("arm busy - %s skipped", name)
            return False
        self._busy, self._abort = True, False
        logger.info("arm routine: %s", name)
        threading.Thread(target=self._run_steps, args=(name, steps),
                         daemon=True, name=f"arm-{name}").start()
        return True

    def wave(self):
        """Greeting: wrist all the way up (toward the camera), finger wave, home.
        Fingers-only wave when the arm routines are off or busy."""
        if time.time() - self._last_handshake < NO_WAVE_AFTER_SHAKE:
            logger.info("wave skipped: just shook hands")
            return True                                    # nothing wrong - the handshake was the greeting
        if self._start_routine("wave", self._arm_ready() + [f"j 6 {WRIST_UP}", "hello", "home"]):
            return True
        return False if (self._busy or self._mirroring) else self.send("hello")

    def middle_finger(self, hold: bool = False) -> bool:
        """Insult reply: wrist all the way up toward the person (as in the wave) so
        they actually see it, middle finger up 3 s, then home. hold=True keeps it
        up (wrist lifted) until rest/lower. Fingers only when the arm can't move."""
        steps = self._arm_ready() + [f"j 6 {WRIST_UP}"] + (["middlehold"] if hold else ["middle", "home"])
        if self._start_routine("middle finger" + (" hold" if hold else ""), steps):
            self._finger_up = hold
            return True
        return False if (self._busy or self._mirroring) else self.send("middlehold" if hold else "middle")

    def lower_finger(self) -> bool:
        """Put a held middle finger down: the arm goes home (home grip)."""
        if self._start_routine("lower finger", ["home"]):
            self._finger_up = False
            return True
        return False if self._busy else self.send("fist")

    def mirror_pose(self, on: bool) -> None:
        """'Copy my hand': lift the wrist all the way up (as in the wave) so her hand
        faces the person, and hold it there while she copies; on=False sends the arm
        home. Runs on its own thread and waits for a running routine first (a lift
        still on its way is stopped so the arm can go home)."""
        self._mirroring = bool(on)

        def _go():
            stopped = not on and self._busy
            if stopped:
                self._abort = True                         # whatever moves now ends mid-way
            t0 = time.time()
            while self._busy and time.time() - t0 < 30.0:
                time.sleep(0.2)
            if self._mirroring != on:
                return                                     # switched again meanwhile
            if on:
                self._mirror_lifted = self._start_routine(
                    "copy-hand lift", self._arm_ready() + [f"j 6 {WRIST_UP}"], mirror=True)
            elif self._mirror_lifted or stopped:
                self._mirror_lifted = False
                self._start_routine("copy-hand home", ["home"], mirror=True)
        threading.Thread(target=_go, daemon=True, name="arm-mirror").start()

    def offer_handshake(self) -> bool:
        """Reach to the handshake point (palm sideways, hand opening on the way) and
        hold it. Quicker and more overlapped than other moves; blend back to 30 after."""
        ok = self._start_routine("offer handshake", self._arm_ready() + [
            f"spd {OFFER_SPEED}", f"blend {OFFER_BLEND}", "~open", HANDSHAKE_POSE, "blend 30"])
        if ok:
            self._last_handshake = time.time()
        return ok

    def shake_and_home(self, wait_for_offer=30.0) -> None:
        """Shake with the wrist, then go home. Runs on its own thread; first waits
        (up to `wait_for_offer` s) for a running offer to finish."""
        def _go():
            t0 = time.time()
            while self._busy and time.time() - t0 < wait_for_offer:
                time.sleep(0.2)
            self._last_handshake = time.time()
            self._start_routine("shake", [WRIST_SHAKE, "home"])
        threading.Thread(target=_go, daemon=True, name="arm-shake-wait").start()

    def handshake(self, hold=4.0) -> bool:
        """Shake hands on request: hold the open hand out, wait `hold` s for the
        person to take it, shake, go home. (Later: wait until the camera sees their hand.)"""
        if not self.offer_handshake():
            return False

        def _later():
            t0 = time.time()
            while self._busy and time.time() - t0 < 30.0:   # the offer pose moves first
                time.sleep(0.2)
            time.sleep(hold)
            self.shake_and_home()
        threading.Thread(target=_later, daemon=True, name="arm-handshake").start()
        return True

    def stop_arm(self):
        """Stop a running routine after its current step (the arm keeps holding)."""
        self._abort = True

    def fingers_to(self, closed: dict) -> None:
        """Move single fingers part-way: {channel: 0.0 open .. 1.0 closed}. One `m`
        per finger, FINGER_GAP_S apart: the firmware reads every waiting line at once
        but starts a finger move only on its 20 ms tick, so a newer `m` sent before
        that tick replaced the older one. (The firmware still keeps the thumb open
        while the arm rests at home.)"""
        for i, ch in enumerate(sorted(closed)):
            if i:
                time.sleep(FINGER_GAP_S)
            c = min(1.0, max(0.0, float(closed[ch])))
            us = round(FINGER_OPEN_US[ch] + (FINGER_CLOSE_US[ch] - FINGER_OPEN_US[ch]) * c)
            self.send(f"m {ch} {us}")

    # convenience wrappers
    def fist(self): return self.send("fist")
    def open_hand(self): return self.send("open")
    def thumbs_up(self): return self.send("thumbs")
    def count(self, n: int): return self.send(f"count {int(n)}")

    def stop(self):
        with self._lock:
            if self._ser:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
