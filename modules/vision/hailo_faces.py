"""
Face finder (SCRFD) and face fingerprints (ArcFace) on the Hailo-10H NPU.
=========================================================================

SCRFD finds every face with a score, a box and 5 landmarks (eyes, nose tip,
mouth corners). ArcFace turns one face, aligned on those landmarks to its
standard 112x112 pose, into a 512-d fingerprint compared by cosine similarity.

Why (2026-11-23, Moti vs Orr on stored photos): dlib's fingerprints of the two
OVERLAPPED (same-person distance up to 0.71, Moti-vs-Orr down to 0.65), which
is why she sometimes called Moti "Orr". ArcFace-R50 kept them far apart (same
person >= 0.72 similarity, Moti-vs-Orr <= 0.23). Chip time: SCRFD-10G 7.4 ms
per pass, ArcFace-R50 4.8 ms per face.
"""

import math
from typing import Dict, List

import cv2
import numpy as np

# Where ArcFace expects the 5 landmarks in its 112x112 input (image-left eye first).
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class ScrfdDetector:
    """SCRFD on the NPU. detect() returns faces in the coordinates of the
    frame it was given: {'box': (x, y, w, h), 'score', 'landmarks': (5, 2)}.

    The model sees 640x640. One pass over the whole frame shrinks a 1280x720
    frame to half size, so far faces become ~13 px - too small. With tiles=True
    the frame is also scaled to 640 px high and cut into overlapping 640x640
    tiles (2 for 16:9), so small faces keep ~90 % of their pixels; the
    whole-frame pass still catches faces too big for a tile. Detections that
    touch an inner tile edge are dropped (they are cut faces) and all passes
    are merged with NMS.
    """

    STRIDES = (8, 16, 32)
    EDGE_PX = 4   # a box this close to an inner tile edge is a cut face

    def __init__(self, npu, hef_path, min_score: float = 0.5, nms: float = 0.4,
                 tiles: bool = True):
        self.model = npu.load_model(hef_path)
        self.ih, self.iw = self.model.input_shape[:2]
        self.min_score = float(min_score)
        self.nms = float(nms)
        self.tiles = bool(tiles)
        # Output heads by shape: channels 2 = scores, 8 = boxes, 20 = landmarks
        # (2 anchors per cell each); grid height tells the stride.
        self._heads: Dict[int, Dict[str, str]] = {}
        for name, shape in self.model.output_shapes.items():
            stride = self.ih // shape[0]
            kind = {2: "score", 8: "box", 20: "kps"}[shape[-1]]
            self._heads.setdefault(stride, {})[kind] = name
        # Anchor centres per stride, two anchors per cell (SCRFD layout).
        self._centers = {}
        for stride in self.STRIDES:
            gh, gw = self.ih // stride, self.iw // stride
            ys, xs = np.mgrid[:gh, :gw]
            c = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self._centers[stride] = np.repeat(c, 2, axis=0)

    def detect(self, frame_bgr: np.ndarray, timeout_ms: int = 30000) -> List[dict]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        boxes, scores, points = [], [], []

        def run_pass(img, scale, x0, inner_left, inner_right):
            canvas = np.zeros((self.ih, self.iw, 3), np.uint8)
            canvas[:img.shape[0], :img.shape[1]] = img
            b, s, p = self._decode(self.model.run(canvas, timeout_ms))
            for i in range(len(s)):
                x1, y1, x2, y2 = b[i]
                if (inner_left and x1 < self.EDGE_PX) or \
                        (inner_right and x2 > self.iw - self.EDGE_PX):
                    continue
                boxes.append([(x1 + x0) / scale, y1 / scale, (x2 - x1) / scale, (y2 - y1) / scale])
                scores.append(float(s[i]))
                points.append((p[i] + [x0, 0]) / scale)

        # 1) whole frame, letterboxed
        scale = min(self.iw / w, self.ih / h)
        run_pass(cv2.resize(rgb, (int(w * scale), int(h * scale))), scale, 0, False, False)
        # 2) overlapping tiles at 640 px high (only when the frame is wider than a tile)
        if self.tiles and h > self.ih * 0.75:
            scale = self.ih / h
            big = cv2.resize(rgb, (int(round(w * scale)), self.ih))
            bw = big.shape[1]
            if bw > self.iw:
                n = math.ceil(bw / self.iw)
                for x0 in np.linspace(0, bw - self.iw, n).astype(int):
                    run_pass(big[:, x0:x0 + self.iw], scale, int(x0),
                             x0 > 0, x0 + self.iw < bw)

        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.min_score, self.nms)
        faces = []
        for i in np.array(keep).reshape(-1):
            x, y, bw_, bh_ = boxes[i]
            faces.append({'box': (int(x), int(y), int(bw_), int(bh_)),
                          'score': scores[i],
                          'landmarks': points[i].astype(np.float32)})
        return faces

    def _decode(self, outs):
        """Raw heads -> (boxes x1y1x2y2, scores, landmarks) in model-input pixels."""
        all_b, all_s, all_p = [], [], []
        for stride in self.STRIDES:
            head = self._heads[stride]
            s = outs[head["score"]].reshape(-1)
            keep = np.nonzero(s >= self.min_score)[0]
            if keep.size == 0:
                continue
            c = self._centers[stride][keep]
            d = outs[head["box"]].reshape(-1, 4)[keep] * stride
            k = outs[head["kps"]].reshape(-1, 5, 2)[keep] * stride
            all_b.append(np.hstack([c - d[:, :2], c + d[:, 2:]]))
            all_s.append(s[keep])
            all_p.append(c[:, None, :] + k)
        if not all_s:
            return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 5, 2))
        return np.vstack(all_b), np.concatenate(all_s), np.vstack(all_p)


class ArcFaceEmbedder:
    """ArcFace on the NPU: aligned face -> unit-length 512-d fingerprint."""

    def __init__(self, npu, hef_path):
        self.model = npu.load_model(hef_path)

    @staticmethod
    def align(image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Rotate/scale the face so its 5 landmarks sit where ArcFace expects
        them; returns the 112x112 RGB crop."""
        matrix, _ = cv2.estimateAffinePartial2D(
            np.asarray(landmarks, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
        crop = cv2.warpAffine(image_bgr, matrix, (112, 112), borderValue=0)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    def embed(self, image_bgr: np.ndarray, landmarks: np.ndarray,
              timeout_ms: int = 30000) -> np.ndarray:
        out = next(iter(self.model.run(self.align(image_bgr, landmarks), timeout_ms).values()))
        vec = out.reshape(-1).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-9)
