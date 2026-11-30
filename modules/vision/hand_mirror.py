"""Hand mirror — Stella copies your hand in real time.

Runs MediaPipe Hands in its OWN worker thread (NOT the camera callback thread) so
it never blocks face‑recognition, the guard, or the wake word. Uses the LITE
model on a small crop at a few FPS to keep CPU sane, and AUTO‑STOPS when it
stops seeing a hand (so a forgotten "copy my hand" can't peg the CPU and starve
the microphone). While copying, the arm holds the wrist up (as in the wave) so the
hand faces you; it goes home when copying stops, however it stops.

Where it looks (2026-11-30): the whole 1280x720 wide-angle frame shrunk to 320x240
left a hand at ~1 m only ~11 px wide (fingers misread), and her own robot hand is
in the camera's view (bottom left; nearer still with the wrist lifted), so she
copied herself. Now the hand is searched in a square around the person's face, cut
from the sharp camera stream, and a hand far bigger than that face (= right in
front of the lens) is hers and ignored.

How a finger reads: how closed it is (0 % .. 100 %) from how much its three
joints bend, in 3-D so it works at any hand angle; the thumb from how far its tip
is from the pinky knuckle. She copies part-way bends too (user's wish, 2026-11-30:
open/closed only looked crude). Against flicker: she sticks to the one hand she is
copying, each finger is the middle of its last 5 readings (one wrong frame can't
move it), smoothed, and re-sent only when it moved a real step.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

try:
    import cv2
    import mediapipe as mp
    DEPS_OK = True
except Exception:  # pragma: no cover
    cv2 = None
    mp = None
    DEPS_OK = False

logger = logging.getLogger("HandMirror")

# landmark ids: MCP, PIP, DIP, TIP of each finger (MediaPipe Hands)
FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
FINGER_ORDER = ("pinky", "ring", "middle", "index", "thumb")  # = the hand's channels 0-4
# Measured on Moti 2026-11-30: a straight finger bends 15-40 deg over its 3 joints, a
# fist 150-270; the thumb tip sits 1.8-2.3 palm widths from the pinky knuckle when
# out, 0.8-1.45 tucked.
BEND_OPEN, BEND_CLOSED = 30.0, 170.0    # finger bend (deg) = 0 % .. 100 % closed (folded: 141-280)
THUMB_OUT, THUMB_IN = 1.8, 1.25         # thumb distance (palm widths) = 0 % .. 100 % closed
MEDIAN_OF = 5                           # each finger = the middle of its last 5 readings: one
                                        # wrong frame (the thumb flipped 1.2 <-> 2.1) can't move it
SMOOTH = 0.7                            # weight of the newest (median) value vs the smoothed one
STEP = 0.12                             # re-send a finger only when it moved this much of its travel
SNAP = 0.08                             # this near an end = fully open / closed
REGION_FACES = 5.0                      # search square = this many face widths
FACE_KEEP_S = 3.0                       # the hand may hide the face: use its last box this long
SELF_HAND_FACES = 3.0                   # a hand bigger than this x the face width is her own
TRACK_FACES = 1.0                       # keep following the hand whose wrist is within this many
TRACK_KEEP_S = 1.0                      # face widths of the last one, seen in the last second
CROP_PX = 320                           # the search square is resized to this (long side)


def _bend(a, b, c) -> float:
    """How far the joint at b bends (0 = straight), from 3-D points a-b-c."""
    v1, v2 = a - b, c - b
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return 180.0 - float(np.degrees(np.arccos(max(-1.0, min(1.0, cos)))))


def finger_readings(pts: np.ndarray) -> dict:
    """Per finger: total bend in degrees over its 3 joints; thumb: tip-to-pinky-
    knuckle distance in palm widths. pts = 21 x 3 landmarks in pixel units."""
    out = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        out[name] = (_bend(pts[0], pts[mcp], pts[pip]) + _bend(pts[mcp], pts[pip], pts[dip])
                     + _bend(pts[pip], pts[dip], pts[tip]))
    palm = float(np.linalg.norm(pts[5] - pts[17])) + 1e-9
    out["thumb"] = float(np.linalg.norm(pts[4] - pts[17])) / palm
    return out


def closed_fractions(read: dict) -> dict:
    """How closed each finger is, 0.0 open .. 1.0 closed, by the hand's channel
    (0 pinky, 1 ring, 2 middle, 3 index, 4 thumb)."""
    out = {}
    for ch, name in enumerate(FINGER_ORDER):
        v = read[name]
        c = ((THUMB_OUT - v) / (THUMB_OUT - THUMB_IN) if name == "thumb"
             else (v - BEND_OPEN) / (BEND_CLOSED - BEND_OPEN))
        out[ch] = min(1.0, max(0.0, c))
    return out


class HandMirror:
    def __init__(self, camera_manager, hand, fps: float = 8.0,
                 idle_stop: float = 15.0, max_duration: float = 180.0, faces=None):
        self.cm = camera_manager
        self.hand = hand
        self.faces = faces                  # callable -> face boxes (x, y, w, h) in frame px
        self._interval = 1.0 / max(1.0, fps)
        self.idle_stop = idle_stop          # stop after this long with no hand seen
        self.max_duration = max_duration    # hard cap, seconds
        self._active = threading.Event()
        self._thread = None
        self._hands = None
        self._last_hand = 0.0
        self._started = 0.0
        self._face = None                   # (time, box) of the last face seen
        self._smooth = {}                   # channel -> smoothed "how closed" 0..1
        self._sent = {}                     # channel -> the value last sent to the hand
        self._hist = {}                     # channel -> its last MEDIAN_OF raw readings
        self._track = None                  # (time, wrist x, y in frame px) of the hand being copied
        self._last_log = 0.0

    @property
    def available(self) -> bool:
        return DEPS_OK and self.hand is not None

    @property
    def active(self) -> bool:
        return self._active.is_set()

    def start(self):
        if not DEPS_OK:
            logger.info("HandMirror disabled (mediapipe/cv2 not available)")
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="hand_mirror")
        self._thread.start()
        logger.info("HandMirror ready (say 'copy my hand' to start)")

    def set_active(self, on: bool) -> bool:
        if not self.available:
            return False
        was = self.active
        if on:
            if self._hands is None:
                self._hands = mp.solutions.hands.Hands(
                    static_image_mode=False, max_num_hands=2,
                    model_complexity=0,               # lite model = far less CPU
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self._smooth, self._sent, self._hist, self._track = {}, {}, {}, None
            self._last_hand = time.time()
            self._started = time.time()
            self._active.set()
        else:
            self._active.clear()
        logger.info("mirror mode %s", "ON" if on else "OFF")
        if on != was:
            self._pose_arm(on)
        return True

    def _pose_arm(self, on: bool):
        """Wrist up while copying, home after (the hand's own thread does the moving)."""
        fn = getattr(self.hand, "mirror_pose", None)
        if fn is not None:
            try:
                fn(on)
            except Exception as exc:
                logger.debug("arm pose failed: %s", exc)

    # -- worker thread ----------------------------------------------------
    def _loop(self):
        while True:
            if not self._active.is_set():
                time.sleep(0.2)
                continue
            t0 = time.time()
            if (t0 - self._last_hand > self.idle_stop) or (t0 - self._started > self.max_duration):
                self._active.clear()
                logger.info("mirror auto-stopped (no hand / max time)")
                self._pose_arm(False)
                continue
            self._process_once()
            time.sleep(max(0.0, self._interval - (time.time() - t0)))

    def _region(self, w_img: int, h_img: int):
        """Where to look, in frame px: (x0, y0, x1, y1, face_width) — a square around
        the biggest face, reaching down to the chest; the whole frame (face width
        None) without a face source; None when nobody's face was seen lately."""
        if self.faces is None:
            return 0, 0, w_img, h_img, None
        now = time.time()
        try:
            boxes = list(self.faces() or [])
        except Exception:
            boxes = []
        if boxes:
            self._face = (now, max(boxes, key=lambda b: b[2] * b[3]))
        elif self._face is None or now - self._face[0] > FACE_KEEP_S:
            return None
        x, y, w, h = self._face[1]
        side = REGION_FACES * w
        cx, cy = x + w / 2.0, y + h * 0.9          # hands are held at chin/chest height
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w_img, cx + side / 2)), int(min(h_img, cy + side / 2))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        return x0, y0, x1, y1, float(w)

    def _process_once(self):
        if not getattr(self.hand, "available", False):
            return
        f = self.cm.get_latest_frame() if self.cm else None
        img = getattr(f, "image", None)
        if img is None:
            return
        reg = self._region(img.shape[1], img.shape[0])
        if reg is None:
            return
        x0, y0, x1, y1, face_w = reg
        src = getattr(f, "hires", None)
        if src is None:
            src = img
        s = src.shape[1] / float(img.shape[1])     # frame px -> sharp-stream px
        crop = src[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)]
        k = CROP_PX / float(max(crop.shape[:2]))
        try:
            small = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
            res = self._hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        except Exception as exc:
            logger.debug("mediapipe error: %s", exc)
            return
        if not res.multi_hand_landmarks:
            return
        ch, cw = small.shape[:2]
        hands = []                                 # (landmarks, size px, wrist x, y) in frame px
        for hl in res.multi_hand_landmarks:
            pts = np.array([(p.x * cw, p.y * ch, p.z * cw) for p in hl.landmark])
            size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))) / (k * s)
            if face_w and size > SELF_HAND_FACES * face_w:
                continue                           # right in front of the lens: her own hand
            hands.append((pts, size, x0 + pts[0, 0] / (k * s), y0 + pts[0, 1] / (k * s)))
        if not hands:
            return
        best = self._pick(hands, face_w or 100.0)
        if best is None:
            return
        self._last_hand = time.time()
        read = finger_readings(best[0])
        moves = self._moves(closed_fractions(read))
        if not moves:
            return
        now = time.time()
        if now - self._last_log >= 1.0:              # one line a second is plenty for tuning
            self._last_log = now
            logger.info("copy %s (bend index %.0f middle %.0f ring %.0f pinky %.0f, thumb %.2f; "
                        "hand %.0f px at %.0f,%.0f, %d in view)",
                        " ".join("%s %d%%" % (FINGER_ORDER[c], round(v * 100)) for c, v in sorted(self._sent.items())),
                        read["index"], read["middle"], read["ring"], read["pinky"], read["thumb"],
                        best[1], best[2], best[3], len(hands))
        try:
            self.hand.fingers_to(moves)
        except Exception as exc:
            logger.debug("send failed: %s", exc)

    def _pick(self, hands: list, face_w: float):
        """The hand to copy: the one being copied already (its wrist within a face
        width of where it was); None while it was seen in the last second but not
        in this frame (wait for it, don't jump); else the biggest. On 2026-11-30
        two hands in view (a big pointing one, a small fist) took turns and her
        index finger went up and down."""
        now = time.time()
        if self._track and now - self._track[0] < TRACK_KEEP_S:
            near = min(hands, key=lambda h: (h[2] - self._track[1]) ** 2 + (h[3] - self._track[2]) ** 2)
            if ((near[2] - self._track[1]) ** 2 + (near[3] - self._track[2]) ** 2) ** 0.5 <= TRACK_FACES * face_w:
                self._track = (now, near[2], near[3])
                return near
            return None
        best = max(hands, key=lambda h: h[1])
        if self._track is not None:
            self._hist = {}                        # a different hand: its readings start fresh
        self._track = (now, best[2], best[3])
        return best

    def _moves(self, closed: dict) -> dict:
        """Median of each finger's last readings, smoothed; return the fingers that
        moved a real step since they were last sent ({channel: how closed}); near
        an end = that end."""
        moves = {}
        for ch, raw in closed.items():
            h = self._hist.setdefault(ch, [])
            h.append(raw)
            del h[:-MEDIAN_OF]
            c = float(np.median(h))
            prev = self._smooth.get(ch)
            v = c if prev is None else SMOOTH * c + (1.0 - SMOOTH) * prev
            self._smooth[ch] = v
            v = 0.0 if v < SNAP else 1.0 if v > 1.0 - SNAP else v
            if ch not in self._sent or abs(v - self._sent[ch]) >= STEP or \
                    (v in (0.0, 1.0) and v != self._sent[ch]):
                moves[ch] = self._sent[ch] = v
        return moves

    def stop(self):
        self._active.clear()
