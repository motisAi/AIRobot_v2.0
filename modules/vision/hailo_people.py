"""
People finder for the home guard: YOLOv8s on the Hailo-10H NPU.
================================================================

The motion guard only knows that pixels changed: sunlight, a moving shadow or
the camera re-adjusting its exposure look the same as somebody walking. Before
an alert it asks this detector whether a person is actually in the picture.

The HEF does its own NMS on the chip. Its single output (HAILO NMS BY CLASS,
float32) holds, for each of the 80 COCO classes in order, a box count followed
by that many (y_min, x_min, y_max, x_max, score) normalised to the 640x640
input. Measured 2026-11-25 on the shared chip (LLM + SCRFD + ArcFace loaded):
21 ms per frame; Moti in his enrolment frames 0.93-0.94; the empty living room
scored 'person' 0.36-0.40 on a jacket reflected in the hall mirror, hence the
0.55 default.
"""

from typing import List, Optional, Sequence

import cv2
import numpy as np

COCO_NAMES = {0: "person", 15: "cat", 16: "dog"}


class PersonDetector:
    """YOLOv8s on the NPU. detect() returns {'label', 'class_id', 'score',
    'box': (x, y, w, h)} in the coordinates of the frame it was given. The
    object detection module borrows it for all 80 classes (parts_used/hailo_10h.py)."""

    def __init__(self, npu, hef_path, min_score: float = 0.55):
        self.npu = npu
        self.model = npu.load_model(hef_path)
        self.ih, self.iw = self.model.input_shape[:2]
        self.min_score = float(min_score)

    @property
    def busy(self) -> bool:
        """True while the offline brain is answering (it holds the chip)."""
        return self.npu.busy

    def detect(self, frame_bgr: np.ndarray, classes: Sequence[int] = (0,),
               timeout_ms: int = 5000, min_score: Optional[float] = None) -> List[dict]:
        min_score = self.min_score if min_score is None else float(min_score)
        h, w = frame_bgr.shape[:2]
        scale = min(self.iw / w, self.ih / h)
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        # Letterbox: picture top-left, YOLO's usual grey padding below it.
        canvas = np.full((self.ih, self.iw, 3), 114, np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        flat = next(iter(self.model.run(canvas, timeout_ms).values())).reshape(-1)

        found, i = [], 0
        for cls in range(max(classes) + 1):
            n = int(flat[i])
            i += 1
            if cls in classes:
                for y1, x1, y2, x2, score in flat[i:i + n * 5].reshape(n, 5):
                    if score < min_score:
                        continue
                    x, y = max(0.0, x1 * self.iw / scale), max(0.0, y1 * self.ih / scale)
                    found.append({'label': COCO_NAMES.get(cls, str(cls)), 'class_id': cls,
                                  'score': float(score),
                                  'box': (int(x), int(y),
                                          int(min(w, x2 * self.iw / scale) - x),
                                          int(min(h, y2 * self.ih / scale) - y))})
            i += n * 5
        return found
