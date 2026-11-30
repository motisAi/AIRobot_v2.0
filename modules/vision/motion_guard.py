"""Motion / presence guard for Stella.

When guard mode is ARMED, this watches the shared camera and alerts the
master's phone when a PERSON moves in view — WITHOUT needing to recognise a
face. A face only needs to be close/frontal/well-lit to be *recognised*, which
is useless for catching an intruder walking through a room.

Two steps (2026-11-25, after alerts whose photos showed an empty room):
1. Movement: a MOG2 background subtractor on a downscaled grey frame, a few
   milliseconds per frame. On its own it cannot tell a person from sunlight,
   a moving shadow or the camera re-adjusting its exposure.
2. Person: only when something moved, YOLOv8s on the NPU
   (modules/vision/hailo_people.py, ~21 ms) looks for a person overlapping the
   moving area. No person -> no alert; the frame is kept in ``snapshot_dir``
   for review. Without the NPU every movement alerts, as before, so the guard
   never goes blind.

Face recognition is used only to SUPPRESS alerts: if Stella saw her master in
the last few seconds (``brain.last_master_time``), movement is treated as "you",
not an intruder.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False

logger = logging.getLogger("MotionGuard")

# sensitivity name -> minimum moving-blob area (in the 320x240 analysis frame)
_SENSITIVITY_AREA = {"low": 6000, "medium": 3000, "high": 1200}
_KEEP_SNAPSHOTS = 200   # newest guard frames kept in snapshot_dir


def _overlaps(a, b) -> bool:
    """Do two (x, y, w, h) boxes overlap?"""
    return (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
            and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])


class MotionGuard:
    """Camera subscriber that alerts on a moving person while guard mode is armed."""

    def __init__(self, camera_manager, brain, alert_cb, *, enabled=True,
                 sensitivity="medium", cooldown=30.0, person_detector=None,
                 snapshot_dir=None, master_grace=20.0):
        self.cm = camera_manager
        self.brain = brain
        self.alert_cb = alert_cb            # alert_cb(reason: str, frame_image)
        self.enabled = bool(enabled) and CV2_AVAILABLE
        self.min_area = _SENSITIVITY_AREA.get(str(sensitivity).lower(), 3000)
        self.cooldown = float(cooldown)
        self.person_detector = person_detector   # None -> alert on any movement
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.master_grace = float(master_grace)

        self._last_alert = 0.0
        self._last_no_person = 0.0
        self._bg = None
        self._warmup = 0
        self._was_armed = False

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        if not self.enabled:
            logger.info("Motion guard disabled (cv2=%s, enabled flag)", CV2_AVAILABLE)
            return
        self.cm.subscribe("motion_guard", self._on_frame)
        logger.info("Motion guard armed-when-guarding (min_area=%d, person check=%s, cooldown=%ss)",
                    self.min_area, "NPU" if self.person_detector else "off", self.cooldown)

    def stop(self):
        try:
            self.cm.unsubscribe("motion_guard")
        except Exception:
            pass

    # -- per-frame ---------------------------------------------------------
    def _on_frame(self, frame):
        armed = bool(getattr(self.brain, "guard_mode", False))
        if not armed:
            if self._was_armed:
                self._was_armed = False
                self._bg = None            # forget the scene; rebuild on re-arm
            return

        if not self._was_armed:
            # Just armed: build a fresh background model and warm up so the
            # first frames (empty model = everything looks like motion) don't
            # fire a false alert.
            self._was_armed = True
            self._bg = cv2.createBackgroundSubtractorMOG2(
                history=200, varThreshold=25, detectShadows=False)
            self._warmup = 0

        img = getattr(frame, "image", None)
        if img is None or self._bg is None:
            return

        try:
            small = cv2.resize(img, (320, 240))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            mask = self._bg.apply(gray)
        except Exception as exc:
            logger.debug("motion process error: %s", exc)
            return

        self._warmup += 1
        if self._warmup < 12:
            return  # let the background settle after arming

        # Step 1: biggest moving blob.
        _, th = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, None, iterations=2)
        found = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = found[0] if len(found) == 2 else found[1]  # cv2 v4 vs v3
        area = max((cv2.contourArea(c) for c in cnts), default=0)
        if area < self.min_area:
            return

        now = time.time()
        # You're home / just seen -> not an intruder.
        if now - float(getattr(self.brain, "last_master_time", 0) or 0) < self.master_grace:
            return
        # A conversation is in progress (someone is present, talking to Stella) —
        # don't fire motion alerts about the person she's chatting with.
        if getattr(self.brain, "_suppress_greetings", False):
            return
        if now - self._last_alert < self.cooldown:
            return

        # Step 2: is there a person where the movement is?
        reason, shown = "movement", img
        if self.person_detector is not None:
            if self.person_detector.busy:
                return  # the offline brain holds the chip; the next frame retries
            sx, sy = img.shape[1] / 320.0, img.shape[0] / 240.0
            moving = [(int(x * sx), int(y * sy), int(w * sx), int(h * sy))
                      for x, y, w, h in (cv2.boundingRect(c) for c in cnts
                                         if cv2.contourArea(c) >= self.min_area / 4)]
            try:
                people = [p for p in self.person_detector.detect(img)
                          if any(_overlaps(p["box"], m) for m in moving)]
            except Exception as exc:
                logger.warning("Person check failed (%s) — alerting on the movement", exc)
                people = None
            if people is not None:
                if not people:
                    if now - self._last_no_person >= self.cooldown:
                        self._last_no_person = now
                        logger.info("Guard: movement without a person (area=%d) — no alert",
                                    int(area))
                        self._save(self._draw(img, moving, []), "no-person")
                    return
                reason = "a person"
                shown = self._draw(img, moving, people)

        self._last_alert = now
        logger.warning("GUARD motion trigger (%s, area=%d)", reason, int(area))
        self._save(shown, "alert")
        try:
            self.alert_cb(reason, shown)
        except Exception as exc:
            logger.error("alert callback failed: %s", exc)

    # -- snapshots ---------------------------------------------------------
    @staticmethod
    def _draw(img, moving, people):
        """Copy of the frame with what moved (yellow) and the person (red) boxed."""
        shown = img.copy()
        for x, y, w, h in moving:
            cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 255, 255), 2)
        for p in people:
            x, y, w, h = p["box"]
            cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 0, 255), 3)
            cv2.putText(shown, f"person {p['score']:.2f}", (x, max(y - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return shown

    def _save(self, img, kind):
        """Keep the frame in snapshot_dir (only the newest _KEEP_SNAPSHOTS)."""
        if self.snapshot_dir is None:
            return
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d-%H%M%S')}_{kind}.jpg"
            cv2.imwrite(str(self.snapshot_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            for old in sorted(self.snapshot_dir.glob("*.jpg"))[:-_KEEP_SNAPSHOTS]:
                old.unlink()
        except Exception as exc:
            logger.debug("guard snapshot not saved: %s", exc)
