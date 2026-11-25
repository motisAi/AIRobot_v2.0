"""Liveness (anti-photo) and lip-movement monitor for the faces in view.

A printed photo, or a phone held up to the camera, is *recognised* by the face
pipeline exactly like the real person — the face model only compares
appearance. This module follows up to `max_faces` faces at ~15 fps with
MediaPipe FaceMesh (478 landmarks, eyelids and lips included), one FaceMesh per
face, and keeps for each face:
- BLINKS through the Eye Aspect Ratio: real people blink every few seconds, a
  photo never does. One blink (`blinks_needed`) proves a real person, and the
  face stays confirmed for as long as it stays in view.
- how far the MOUTH is open, frame by frame, so the conversation can ask which
  face was talking while a sentence was spoken (`speaker()`).

Design notes (measured on Stella's Pi 5, 2026-10-31)
- FaceMesh runs on a padded CROP of the face, never the full 1280x720 frame:
  on the wide lens it finds nothing in the full frame (face ~250 px of 1280)
  but returns 478 landmarks on the crop in ~12-20 ms.
- Each face's crop is re-seeded from the face module's detections every time
  that module processes a frame (every Nth frame) and self-tracked from the
  previous landmarks in between, so blinks are not missed between detections.
- Blink = a "V-dip" in ratio = EAR / local baseline (median of the EAR
  0.35-1.5 s earlier): a local minimum below `close_ratio`, with at least
  `min_low_frames` frames below 0.90 within +-0.2 s, and the ratio back above
  `open_ratio` both 0.15-0.5 s BEFORE and AFTER it. A blink is a 100-300 ms
  symmetric dip; single-frame landmark jitter has no width, and head pitch /
  glasses / looking down move the EAR slowly and one-sidedly (so the sliding
  baseline follows them). Decisions lag 0.5 s (the "after" context).
  Designed on recordings from Stella's own camera (2026-10-31, master at his
  usual 0.4 m, camera looking up): cued blinks dip to 0.40-0.60 (one shallow
  0.84), noise stays >= 0.85.
- Verdict per face: None (undecided: watched < decide_after_s, or not in
  view), True (blinked since it came into view), False (watched >=
  decide_after_s with no blink => photo).
- FaceMesh runs are budgeted (`max_mesh_per_s`): with two faces each one is
  followed at ~half the rate, which still catches blinks and speech.
- Known limitation: a VIDEO playing on a phone blinks and moves its lips.
  Catching that needs a texture/moire model (MiniFASNet) or real depth (LiDAR).

Consumers: FaceRecognitionModule puts `live` on every face event / log line,
refuses `learn_face()` without a blink and answers `who_spoke()`; RobotBrain /
main.py do not grant master privileges, disarm the guard or greet on a face
that is not live; the conversation ignores speech when no face moved its lips.
"""
import itertools
import logging
import threading
import time
from collections import deque
from typing import List, Optional, Tuple

import numpy as np
import cv2

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the venv
    mp = None
    MP_AVAILABLE = False

# FaceMesh landmark ids (p1..p6 per eye, EAR = (|p2p6| + |p3p5|) / (2 |p1p4|))
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
NOSE_TIP = 1
LIP_INNER = (13, 14)          # inner upper / lower lip, centre
MOUTH_CORNERS = (61, 291)

Box = Tuple[int, int, int, int]


def eye_aspect_ratio(pts: np.ndarray) -> float:
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3])
    return float((a + b) / (2.0 * c)) if c > 1e-6 else 0.0


def mouth_open_ratio(pts: np.ndarray) -> float:
    """Lip gap / mouth width: ~0 closed, rises and falls fast while talking."""
    w = np.linalg.norm(pts[MOUTH_CORNERS[0]] - pts[MOUTH_CORNERS[1]])
    return float(np.linalg.norm(pts[LIP_INNER[0]] - pts[LIP_INNER[1]]) / w) if w > 1e-6 else 0.0


def same_face(a: Box, b: Box) -> bool:
    """Two boxes of the same face: centres closer than 0.75 x the face width."""
    cx, cy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    tx, ty = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    tol = 0.75 * max(a[2], b[2], 1)
    return abs(cx - tx) <= tol and abs(cy - ty) <= tol


class _Track:
    """One face, followed by its own FaceMesh (tracking mode keeps state)."""

    _ids = itertools.count(1)

    def __init__(self, mesh, box: Box, now: float):
        self.id = next(self._ids)
        self.mesh = mesh
        self.seed_box: Optional[Box] = box        # from the face module's detector
        self.seed_time = now
        self.track_box: Optional[Box] = None      # from our own last landmarks
        self.track_time = 0.0
        self.start: Optional[float] = None        # first landmarks
        self.last_seen = now
        self.miss = 0
        self.blink_times: deque = deque(maxlen=64)
        self.ear = 0.0
        self.baseline = 0.0                            # local (sliding) baseline
        self.ear_hist: deque = deque(maxlen=90)        # (t, ear), ~3-6 s
        self.ratio_hist: deque = deque(maxlen=900)     # (t, ear/baseline), ~60 s
        self.last_eval = 0.0                           # newest frame already judged for a V-dip
        self.nose: deque = deque(maxlen=45)
        self.mouth: deque = deque(maxlen=600)          # (t, mouth-open ratio), ~40 s
        self.verdict_logged: Optional[bool] = None

    def box(self, now: float) -> Optional[Box]:
        """Our own landmark box while fresh, else the detector's seed."""
        track, track_t = self.track_box, self.track_time
        seed, seed_t = self.seed_box, self.seed_time
        if track is not None and now - track_t < 1.0 and (seed is None or track_t >= seed_t):
            return track
        if seed is not None and now - seed_t < 2.5:
            return seed
        if track is not None and now - track_t < 1.0:
            return track
        return None

    def verdict(self, now: float, blinks_needed: int, decide_after_s: float) -> Optional[bool]:
        if self.start is None or now - self.last_seen > 2.0:
            return None
        if len(self.blink_times) >= blinks_needed:
            return True                 # proven a real person while in view
        if now - self.start >= decide_after_s:
            return False
        return None

    def lip_activity(self, t0: float, t1: float) -> Tuple[Optional[float], int]:
        """Spread of the mouth opening (90th - 10th percentile) during [t0, t1]:
        ~0.0-0.05 with a still mouth, clearly higher while talking."""
        m = [r for t, r in tuple(self.mouth) if t0 <= t <= t1]
        if len(m) < 4:
            return None, len(m)
        return float(np.percentile(m, 90) - np.percentile(m, 10)), len(m)


class LivenessMonitor:
    """Blink-based liveness + lip movement for the faces in view (see module doc)."""

    def __init__(self, camera_manager, fps: int = 15, blink_window_s: float = 30.0,
                 decide_after_s: float = 15.0, close_ratio: float = 0.82,
                 open_ratio: float = 0.92, min_low_frames: int = 2,
                 max_faces: int = 3, blinks_needed: int = 1, max_mesh_per_s: float = 24.0,
                 logger: Optional[logging.Logger] = None):
        self.camera_manager = camera_manager
        self.fps = max(5, int(fps))
        self.blink_window_s = float(blink_window_s)   # kept for config compatibility
        self.decide_after_s = float(decide_after_s)
        self.close_ratio = float(close_ratio)
        self.open_ratio = float(open_ratio)
        self.min_low_frames = int(min_low_frames)
        self.max_faces = max(1, int(max_faces))
        self.blinks_needed = max(1, int(blinks_needed))
        self.max_mesh_per_s = max(float(self.fps), float(max_mesh_per_s))
        self.logger = logger or logging.getLogger("Liveness")
        self.available = MP_AVAILABLE
        self.running = False

        self._lock = threading.Lock()
        self._tracks: List[_Track] = []
        self._gone: deque = deque(maxlen=8)      # (t_gone, track): speech is judged after it ends
        self._meshes: list = []                  # idle FaceMesh instances for new tracks
        self._thread: Optional[threading.Thread] = None
        self._new_frame = threading.Event()
        self._frame = None
        self._hires = None
        self._frame_time = 0.0
        self.frames_processed = 0
        self.frames_offered = 0          # camera frames taken (before rate limiting)
        self.proc_ms = 0.0               # last FaceMesh crop+process time
        self.mesh_hits = 0
        self._last_summary = time.time() - 45.0   # first summary ~15 s after start

    # ------------------------------------------------------------ lifecycle
    def _new_mesh(self):
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def start(self) -> bool:
        if not MP_AVAILABLE:
            self.logger.warning("mediapipe not available — liveness monitor disabled")
            return False
        if self.camera_manager is None:
            self.logger.warning("no camera manager — liveness monitor disabled")
            return False
        try:
            self._meshes.append(self._new_mesh())
        except Exception as exc:
            self.logger.warning("FaceMesh init failed (%s) — liveness monitor disabled", exc)
            return False
        self.running = True
        self._thread = threading.Thread(target=self._loop, name="liveness", daemon=True)
        self._thread.start()
        self.logger.info("Liveness monitor started (FaceMesh blinks + lips, up to %d faces, %d fps, "
                         "%d blink(s) = live, decide after %.0fs)",
                         self.max_faces, self.fps, self.blinks_needed, self.decide_after_s)
        return True

    def stop(self):
        self.running = False
        self._new_frame.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            meshes = self._meshes + [t.mesh for t in self._tracks]
            self._tracks, self._meshes = [], []
        for m in meshes:
            try:
                m.close()
            except Exception:
                pass

    # ------------------------------------------------------------ inputs
    def _on_frame(self, frame):
        """Feed a frame from outside (tests / tools). The service loop polls the
        CameraManager's latest frame itself: subscribers only receive every
        frame_skip-th frame (~2-4 fps), far too slow to catch a 150 ms blink."""
        if not self.running:
            return
        self.frames_offered += 1
        now = time.time()
        if now - self._frame_time < 1.0 / self.fps:
            return
        self._frame = frame.image
        self._hires = getattr(frame, "hires", None)
        self._frame_time = now
        self._new_frame.set()

    def set_face_boxes(self, boxes: List[Box], when: Optional[float] = None):
        """Seed/re-seed the faces from the face module's detector, (x, y, w, h)
        in frame pixels. New faces get a track while there is room (biggest
        first)."""
        when = when or time.time()
        boxes = sorted((tuple(int(v) for v in b) for b in boxes), key=lambda b: -b[2] * b[3])
        with self._lock:
            for box in boxes:
                for tr in self._tracks:
                    cur = tr.box(when) or tr.seed_box
                    if cur is not None and same_face(box, cur):
                        tr.seed_box, tr.seed_time = box, when
                        break
                else:
                    if len(self._tracks) < self.max_faces:
                        mesh = self._meshes.pop() if self._meshes else None
                        self._tracks.append(_Track(mesh, box, when))

    def set_face_box(self, box: Box, when: Optional[float] = None):
        """One face (tests / tools): same as set_face_boxes([box])."""
        self.set_face_boxes([box], when)

    # ------------------------------------------------------------ outputs
    def _track_for(self, box: Optional[Box]) -> Optional[_Track]:
        now = time.time()
        with self._lock:
            tracks = list(self._tracks)
        if box is None:   # the biggest face in view
            live = [t for t in tracks if t.box(now) is not None]
            return max(live, key=lambda t: t.box(now)[2] * t.box(now)[3], default=None)
        for t in tracks:
            cur = t.box(now)
            if cur is not None and same_face(box, cur):
                return t
        return None

    def is_live(self, box: Optional[Box] = None) -> Optional[bool]:
        """True = blinked since this face came into view; False = watched long
        enough, never blinked (photo); None = undecided / not followed. Without
        a box: the biggest face."""
        if not self.running:
            return None
        tr = self._track_for(box)
        if tr is None:
            return None
        return tr.verdict(time.time(), self.blinks_needed, self.decide_after_s)

    def wait_for_blink(self, timeout: float) -> bool:
        """Block up to `timeout` s until the biggest face is confirmed (enrolment gate)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.is_live() is True:
                return True
            time.sleep(0.1)
        return self.is_live() is True

    def lip_report(self, t0: float, t1: float) -> List[dict]:
        """Every face seen during [t0, t1] (still in view, or left < 15 s ago)
        with its lip activity in that window, most active first."""
        now = time.time()
        with self._lock:
            tracks = list(self._tracks) + [t for g, t in self._gone if now - g < 15.0]
        out = []
        for t in tracks:
            act, n = t.lip_activity(t0 - 0.3, t1 + 0.3)   # audio/video clock slack
            if act is None:
                continue
            out.append({"track": t.id, "activity": act, "frames": n,
                        "box": t.track_box or t.seed_box,
                        "live": t.verdict(now, self.blinks_needed, self.decide_after_s)})
        return sorted(out, key=lambda r: -r["activity"])

    def speaker(self, t0: float, t1: float, min_activity: float) -> Optional[dict]:
        """The face whose lips moved most during [t0, t1], if they moved at all."""
        rep = self.lip_report(t0, t1)
        return rep[0] if rep and rep[0]["activity"] >= min_activity else None

    def ratio_stats(self, tr: Optional[_Track] = None) -> dict:
        """Distribution of ear/baseline over the last ~60 s (blink tuning)."""
        tr = tr or self._track_for(None)
        if tr is None or len(tr.ratio_hist) < 10:
            return {}
        r = np.asarray([x for _, x in tuple(tr.ratio_hist)])
        return {"n": int(r.size), "min": round(float(r.min()), 2),
                "p1": round(float(np.percentile(r, 1)), 2), "p5": round(float(np.percentile(r, 5)), 2),
                "lt_075": int((r < 0.75).sum()), "lt_085": int((r < 0.85).sum())}

    def status(self) -> dict:
        """The biggest face's state (dashboard) + how many faces are followed."""
        now = time.time()
        tr = self._track_for(None)
        with self._lock:
            n = len(self._tracks)
        base = {"active": self.running, "faces": n, "frames": self.frames_processed,
                "frames_offered": self.frames_offered, "proc_ms": round(self.proc_ms, 1),
                "mesh_hits": self.mesh_hits}
        if tr is None:
            return dict(base, tracking=False, verdict=None, blinks=0)
        blinks = tuple(tr.blink_times)                 # snapshot: the liveness thread appends
        last_blink = max(blinks) if blinks else None
        motion = 0.0
        if len(tr.nose) >= 10:
            motion = float(np.asarray(tuple(tr.nose)).std(axis=0).mean())
        return dict(base, **{
            "ratio_60s": self.ratio_stats(tr),
            "tracking": True,
            "tracked_s": round(now - tr.start, 1) if tr.start else 0.0,
            "blinks": len(tr.blink_times),
            "last_blink_age_s": round(now - last_blink, 1) if last_blink else None,
            "ear": round(tr.ear, 3),
            "ear_baseline": round(tr.baseline, 3),
            "head_motion": round(motion, 4),
            "verdict": tr.verdict(now, self.blinks_needed, self.decide_after_s),
        })

    # ------------------------------------------------------------ internals
    def _retire(self, tr: _Track, now: float):
        with self._lock:
            if tr in self._tracks:
                self._tracks.remove(tr)
                self._gone.append((now, tr))
                if tr.mesh is not None:
                    self._meshes.append(tr.mesh)   # reused by the next new face
                    tr.mesh = None

    def _drop_duplicates(self, now: float):
        """Two tracks that drifted onto the same face: keep the older one (it
        holds the blink history)."""
        with self._lock:
            tracks = list(self._tracks)
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                ba, bb = a.box(now), b.box(now)
                if ba is not None and bb is not None and same_face(ba, bb):
                    self._retire(b if (b.start or now) >= (a.start or now) else a, now)
                    return

    def _next_frame(self, period: float):
        """Newest camera frame at up to `fps`: poll CameraManager.get_latest_frame()
        (updated every captured frame) or, without a camera manager, whatever
        _on_frame() delivered. Returns None when nothing new arrived in time."""
        if self.camera_manager is not None:
            deadline = time.time() + max(period, 0.2)
            while self.running and time.time() < deadline:
                try:
                    f = self.camera_manager.get_latest_frame()
                except Exception:
                    f = None
                img = getattr(f, "image", None)
                if img is not None and img is not self._frame:
                    self._frame = img
                    self._hires = getattr(f, "hires", None)   # same frame, sharper copy (or None)
                    self.frames_offered += 1
                    return img
                time.sleep(period / 4.0)
            return None
        if self._new_frame.wait(0.5):
            self._new_frame.clear()
            return self._frame
        return None

    def _loop(self):
        while self.running:
            t0 = time.time()
            with self._lock:
                tracks = list(self._tracks)
            # With several faces each is followed less often, so FaceMesh never
            # eats more than its budget of the CPU.
            period = max(1.0 / self.fps, len(tracks) / self.max_mesh_per_s)
            frame = self._next_frame(period)
            now = time.time()
            for tr in tracks:
                box = tr.box(now)
                if box is None:
                    if now - tr.last_seen > 2.0:
                        self._retire(tr, now)
                    continue
                if frame is None:
                    continue
                try:
                    if tr.mesh is None:
                        tr.mesh = self._new_mesh()
                    tp = time.time()
                    self._process(frame, tr, box)
                    self.proc_ms = (time.time() - tp) * 1000.0
                except Exception as exc:
                    self.logger.debug("liveness frame error: %s", exc)
            self._drop_duplicates(time.time())
            self._maybe_summary(time.time())
            # pace so FaceMesh never eats a whole core
            rest = period - (time.time() - t0)
            if rest > 0:
                time.sleep(rest)

    def _process(self, frame: np.ndarray, tr: _Track, box: Box):
        # Cut the crop from the camera's sharper copy of this frame when there is
        # one (hardware.camera_hires): same field of view, s x the pixels, so the
        # eyes stay measurable further away. Boxes stay in `frame` pixels.
        src, s = frame, 1.0
        hires = self._hires
        if hires is not None and hires.shape[1] > frame.shape[1]:
            src, s = hires, hires.shape[1] / float(frame.shape[1])
        x, y, w, h = (int(v * s) for v in box)
        H, W = src.shape[:2]
        pad = int(0.5 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop = src[y0:y1, x0:x1]
        if crop.size == 0:
            return
        scale = 1.0
        if w < 160:  # FaceMesh wants a reasonably large face
            scale = min(3.0, 160.0 / max(w, 1))
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = tr.mesh.process(rgb)
        self.frames_processed += 1
        now = time.time()
        if not res.multi_face_landmarks:
            tr.miss += 1
            if tr.miss > self.fps:  # ~1 s without a mesh: drop the self-track
                tr.track_box = None
            return
        tr.miss = 0
        self.mesh_hits += 1
        lm = res.multi_face_landmarks[0].landmark
        ch, cw = rgb.shape[:2]
        pts = np.array([(p.x * cw, p.y * ch) for p in lm], dtype=np.float32)
        xs = (pts[:, 0] / scale + x0) / s          # back to `frame` pixels for the track box
        ys = (pts[:, 1] / scale + y0) / s
        bx0, by0, bx1, by1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        tr.track_box = (int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0))
        tr.track_time = now
        if tr.start is None:
            tr.start = now
        tr.last_seen = now
        ear = 0.5 * (eye_aspect_ratio(pts[list(LEFT_EYE)]) + eye_aspect_ratio(pts[list(RIGHT_EYE)]))
        self._update_blink(tr, ear, now)
        tr.mouth.append((now, mouth_open_ratio(pts)))
        fw = max(1.0, bx1 - bx0)
        tr.nose.append(((xs[NOSE_TIP] - bx0) / fw, (ys[NOSE_TIP] - by0) / fw))
        self._log_verdict(tr, now)

    def _maybe_summary(self, now: float):
        """One INFO line per minute while following faces (first after ~15 s) —
        enough to judge thresholds from the journal without DEBUG logging."""
        if now - self._last_summary < 60.0:
            return
        with self._lock:
            tracks = list(self._tracks)
        if not tracks:
            return
        self._last_summary = now
        parts = ["#%d %.0fs blinks=%d ear=%.3f live=%s" % (
            t.id, now - (t.start or now), len(t.blink_times), t.ear,
            t.verdict(now, self.blinks_needed, self.decide_after_s)) for t in tracks]
        self.logger.info("Liveness: %d face(s): %s | mesh=%d/%d (offered %d, %.0f ms/frame) ratio60s=%s",
                         len(tracks), "; ".join(parts), self.mesh_hits, self.frames_processed,
                         self.frames_offered, self.proc_ms, self.ratio_stats())

    def _update_blink(self, tr: _Track, ear: float, now: float):
        tr.ear = ear
        tr.ear_hist.append((now, ear))
        # Local baseline: what the eyes looked like 0.35-1.5 s ago (the most
        # recent frames are excluded so a blink's own dip can't lower it).
        ref = [e for t, e in tr.ear_hist if 0.35 <= now - t <= 1.5]
        if len(ref) < 3:
            return
        base = float(np.median(ref))
        tr.baseline = base
        if base <= 1e-6:
            return
        tr.ratio_hist.append((now, ear / base))
        self._detect_vdip(tr, now)

    def _detect_vdip(self, tr: _Track, now: float):
        """Judge every frame that is now >= 0.5 s old (so its 'after' context
        exists) exactly once: is it the bottom of a short, symmetric dip?"""
        pts = [(t, r) for t, r in tr.ratio_hist if now - t <= 1.2]
        cands = [(t, r) for t, r in pts if tr.last_eval < t <= now - 0.5]
        if not cands:
            return
        tr.last_eval = cands[-1][0]
        for tc, rc in cands:
            if rc >= self.close_ratio:
                continue
            around = [r for t, r in pts if abs(t - tc) <= 0.35]
            if rc > min(around):
                continue                                   # not the local minimum
            near = [r for t, r in pts if abs(t - tc) <= 0.2]
            need = self.min_low_frames if len(near) >= 4 else 1  # low fps: 1 frame
            if sum(1 for r in near if r < 0.90) < need:
                continue
            before = [r for t, r in pts if 0.15 <= tc - t <= 0.5]
            after = [r for t, r in pts if 0.15 <= t - tc <= 0.5]
            if len(before) < 2 or len(after) < 2:
                continue
            if float(np.median(before)) < self.open_ratio or float(np.median(after)) < self.open_ratio:
                continue                                   # one-sided: pose change, not a blink
            last = tr.blink_times[-1] if tr.blink_times else 0.0
            if tc - last < 0.3:
                continue                                   # refractory: no double count
            tr.blink_times.append(tc)
            self.logger.debug("face #%d blink %.2fs ago (ratio %.2f, base %.3f)",
                              tr.id, now - tc, rc, tr.baseline)

    def _log_verdict(self, tr: _Track, now: float):
        v = tr.verdict(now, self.blinks_needed, self.decide_after_s)
        if v is None or v == tr.verdict_logged:
            return
        tr.verdict_logged = v
        if v:
            self.logger.info("Liveness: face #%d blink confirmed after %.1fs (blinks=%d)",
                             tr.id, now - tr.start, len(tr.blink_times))
        else:
            self.logger.info("Liveness: face #%d NO blink in %.0fs — treating it as not live (photo?)",
                             tr.id, now - tr.start)
