"""Hand-offer watcher — Stella shakes a hand that is held out to her.

Runs MediaPipe Hands (lite model, downscaled frame, a few FPS) in its OWN thread,
and only while she sees a person. A hand counts as "held out to shake" when it is
OPEN (at least 3 fingers extended), CLOSE (big in the frame) and STILL for about a
second — a wave moves, a fist isn't open, a hand far away is small. Then it calls
`on_offer()` (main.py: the arm's handshake) and rests for `cooldown` seconds.

Config (hand.*): handshake_on_reach (off until tuned on the real robot),
reach_min_width (hand width as a share of the frame width), reach_hold_s.
"""

from __future__ import annotations

import logging
import math
import threading
import time

try:
    import cv2
    import mediapipe as mp
    DEPS_OK = True
except Exception:  # pragma: no cover
    cv2 = None
    mp = None
    DEPS_OK = False

logger = logging.getLogger("HandOffer")

WRIST = 0
TIPS = (8, 12, 16, 20)      # index, middle, ring, pinky
PIPS = (6, 10, 14, 18)


class HandOfferWatcher:
    def __init__(self, camera_manager, on_offer, presence=None, busy=None, fps: float = 4.0,
                 min_width: float = 0.14, hold_s: float = 0.9, still: float = 0.05,
                 cooldown: float = 30.0):
        self.cm = camera_manager
        self.on_offer = on_offer            # called once per offered hand
        self.presence = presence or (lambda: True)   # is a person in view?
        self.busy = busy or (lambda: False)          # arm moving / mirror mode on?
        self._interval = 1.0 / max(1.0, fps)
        self.min_width = min_width          # hand bbox width / frame width
        self.hold_s = hold_s                # how long the open hand must stay put
        self.still = still                  # max drift of the hand centre (share of frame width)
        self.cooldown = cooldown
        self._hands = None
        self._since = None                  # when the current still, open, close hand appeared
        self._anchor = None                 # its centre then
        self._rest_until = 0.0
        self._running = False

    @property
    def available(self) -> bool:
        return DEPS_OK

    def start(self):
        if not DEPS_OK:
            logger.info("HandOffer disabled (mediapipe/cv2 not available)")
            return
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1, model_complexity=0,
            min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="hand_offer").start()
        logger.info("HandOffer watching (open hand held out %.1fs, >=%.0f%% of the frame width)",
                    self.hold_s, self.min_width * 100)

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            t0 = time.time()
            if t0 < self._rest_until or self.busy() or not self.presence():
                self._since = None
                time.sleep(0.5)
                continue
            try:
                self._check(t0)
            except Exception as exc:
                logger.debug("hand offer error: %s", exc)
            time.sleep(max(0.0, self._interval - (time.time() - t0)))

    def _check(self, now: float):
        f = self.cm.get_latest_frame() if self.cm else None
        img = getattr(f, "image", None)
        if img is None:
            return
        h, w = img.shape[:2]
        small = cv2.resize(img, (320, int(320 * h / w)))
        res = self._hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            self._since = None
            return
        lm = res.multi_hand_landmarks[0].landmark
        xs, ys = [p.x for p in lm], [p.y for p in lm]
        width = max(xs) - min(xs)                       # share of the frame width
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)

        def dist(a, b):
            return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)
        fingers = sum(1 for t, p in zip(TIPS, PIPS) if dist(t, WRIST) > dist(p, WRIST))

        if fingers < 3 or width < self.min_width:
            self._since = None
            return
        if self._since is None or math.hypot(cx - self._anchor[0], cy - self._anchor[1]) > self.still:
            self._since, self._anchor = now, (cx, cy)    # (re)start the hold timer here
            return
        if now - self._since >= self.hold_s:
            logger.info("hand held out (width %.0f%%, %d fingers, %.1fs) -> handshake",
                        width * 100, fingers, now - self._since)
            self._since = None
            self._rest_until = now + self.cooldown
            try:
                self.on_offer()
            except Exception as exc:
                logger.warning("on_offer failed: %s", exc)
