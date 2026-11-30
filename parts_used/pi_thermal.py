"""
Heat watchdog for the Pi 5: CPU temperature, fan and throttling.
=================================================================

Every few seconds it reads (all from sysfs, no root needed):
  - the CPU temperature (thermal_zone0)
  - the fan: the kernel's cooling state 0-4 and the tachometer (rpm)
  - the firmware's throttle flags (it slows the CPU down from 80 C)

and calls back:
  - on_fan_fault(temp, state): the kernel has switched the fan on but the
    tachometer reads 0 rpm for fan_fault_after_s (once per fault)
  - on_rest(temp): at or above rest_c for rest_after_s. The fan is at full
    speed from 65 C, so this means the fan alone can't cool her
  - on_resume(temp): while resting, at or below resume_c for resume_after_s

Above log_c it writes one line a minute: on 2026-11-25 she ran hot enough for
the user to switch her off, and nothing recorded how hot.

The callbacks run on the watchdog thread and must not block for long.
"""

import glob
import logging
import threading
import time
from typing import Callable, Optional

TEMP_FILE = "/sys/class/thermal/thermal_zone0/temp"
FAN_STATE_FILE = "/sys/class/thermal/cooling_device0/cur_state"
FAN_MAX_FILE = "/sys/class/thermal/cooling_device0/max_state"
THROTTLED_FILE = "/sys/devices/platform/soc/soc:firmware/get_throttled"

# get_throttled bits that are true NOW (the 0x10000+ bits mean "since boot")
_THROTTLE_NOW = {0x1: "under-voltage", 0x2: "CPU speed capped", 0x4: "throttled",
                 0x8: "soft temperature limit"}


def _read(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return None


def cpu_temp() -> Optional[float]:
    v = _read(TEMP_FILE)
    return int(v) / 1000.0 if v else None


def fan_state() -> Optional[int]:
    v = _read(FAN_STATE_FILE)
    return int(v) if v else None


def fan_rpm() -> Optional[int]:
    v = _read(next(iter(glob.glob("/sys/devices/platform/cooling_fan/hwmon/hwmon*/fan1_input")), None))
    return int(v) if v else None


def throttled_now() -> list:
    """What the firmware is doing to the CPU right now (empty = nothing)."""
    v = _read(THROTTLED_FILE)
    if not v:
        return []
    bits = int(v, 16)
    return [name for bit, name in _THROTTLE_NOW.items() if bits & bit]


class ThermalWatchdog:
    def __init__(self, on_rest: Callable[[float], None], on_resume: Callable[[float], None],
                 on_fan_fault: Optional[Callable[[float, int], None]] = None,
                 log_c: float = 60.0, rest_c: float = 80.0, rest_after_s: float = 60.0,
                 resume_c: float = 65.0, resume_after_s: float = 120.0,
                 fan_fault_after_s: float = 30.0, interval: float = 5.0,
                 logger: Optional[logging.Logger] = None):
        self.on_rest, self.on_resume, self.on_fan_fault = on_rest, on_resume, on_fan_fault
        self.log_c, self.rest_c, self.rest_after_s = float(log_c), float(rest_c), float(rest_after_s)
        self.resume_c, self.resume_after_s = float(resume_c), float(resume_after_s)
        self.fan_fault_after_s, self.interval = float(fan_fault_after_s), float(interval)
        self.logger = logger or logging.getLogger("Heat")
        self.fan_max = int(_read(FAN_MAX_FILE) or 4)
        self.resting = False
        self.running = False
        self.temp: Optional[float] = None
        self._hot_since = None          # at/above rest_c since (not resting)
        self._cool_since = None         # at/below resume_c since (resting)
        self._fan_dead_since = None     # fan on but 0 rpm since
        self._fan_fault_sent = False
        self._last_log = 0.0

    def start(self) -> bool:
        if cpu_temp() is None:
            self.logger.warning("No CPU temperature sensor — heat watchdog off")
            return False
        self.running = True
        threading.Thread(target=self._loop, name="heat_watchdog", daemon=True).start()
        self.logger.info("Heat watchdog on: rest at %.0f °C for %.0f s, back to work at %.0f °C "
                         "for %.0f s (now %.1f °C, fan %s rpm)", self.rest_c, self.rest_after_s,
                         self.resume_c, self.resume_after_s, cpu_temp(), fan_rpm())
        return True

    def stop(self):
        self.running = False

    def status(self) -> dict:
        return {"temp": self.temp, "fan_state": fan_state(), "fan_rpm": fan_rpm(),
                "throttled": throttled_now(), "resting": self.resting}

    def _loop(self):
        while self.running:
            try:
                self._check(time.time())
            except Exception as exc:
                self.logger.warning("heat check failed: %s", exc)
            time.sleep(self.interval)

    def _check(self, now: float):
        temp = cpu_temp()
        if temp is None:
            return
        self.temp = temp
        state, rpm = fan_state(), fan_rpm()

        if temp >= self.log_c and now - self._last_log >= 60.0:
            self._last_log = now
            self.logger.info("CPU %.1f °C, fan %s/%d at %s rpm, throttling: %s%s",
                             temp, state, self.fan_max, rpm, ", ".join(throttled_now()) or "no",
                             " (resting)" if self.resting else "")

        # fan switched on by the kernel, but not turning
        if state and rpm == 0:
            self._fan_dead_since = self._fan_dead_since or now
            if now - self._fan_dead_since >= self.fan_fault_after_s and not self._fan_fault_sent:
                self._fan_fault_sent = True
                self.logger.warning("FAN FAULT: fan state %d but 0 rpm for %.0f s at %.1f °C",
                                    state, now - self._fan_dead_since, temp)
                if self.on_fan_fault:
                    self.on_fan_fault(temp, state)
        elif rpm:
            if self._fan_fault_sent:
                self.logger.info("Fan turning again (%d rpm)", rpm)
            self._fan_dead_since, self._fan_fault_sent = None, False

        if not self.resting:
            self._hot_since = (self._hot_since or now) if temp >= self.rest_c else None
            if self._hot_since and now - self._hot_since >= self.rest_after_s:
                self.resting, self._hot_since, self._cool_since = True, None, None
                self.logger.warning("Too hot: %.1f °C for %.0f s (fan %s/%d at %s rpm) — resting",
                                    temp, self.rest_after_s, state, self.fan_max, rpm)
                self.on_rest(temp)
        else:
            self._cool_since = (self._cool_since or now) if temp <= self.resume_c else None
            if self._cool_since and now - self._cool_since >= self.resume_after_s:
                self.resting, self._cool_since = False, None
                self.logger.info("Cooled down: %.1f °C for %.0f s — back to work",
                                 temp, self.resume_after_s)
                self.on_resume(temp)
