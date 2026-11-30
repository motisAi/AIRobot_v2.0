"""
Hailo-10H NPU shared by the whole process: vision models + offline brain.
=========================================================================

Only ONE process can hold the chip (a second one gets
HAILO_OUT_OF_PHYSICAL_DEVICES), so Stella keeps a single VDevice for the face
models AND the Qwen3 LLM. This replaces the hailo-ollama service, which locked
the chip for itself whenever its model was loaded.

Measured 2026-11-23:
- The genai binding keeps Python's GIL inside its calls: loading the LLM froze
  every other thread for its whole 29 s, generate_all() for the whole answer.
  So the LLM is loaded ONCE at start-up, before the camera/audio/web threads
  exist (ai_engine.start()), and answers are streamed token by token (other
  threads then run between tokens; the longest freeze is reading the prompt,
  ~7 ms per prompt token, hence the short offline prompt in ai_engine).
- While the LLM answers, vision barely gets the chip (3 frames in 5 s), so
  vision callers check ``busy`` and skip frames instead of queueing.
- Load the LLM before configuring vision models: configuring waits while the
  LLM loads, the other way round costs 0.4 s.
- The LLM adds ~23 MB of Pi RAM; its weights live in the chip's own 7 GB.
"""

import logging
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from hailo_platform import FormatType, VDevice
    HAILO_AVAILABLE = True
except Exception:  # not installed / no driver
    FormatType = VDevice = None
    HAILO_AVAILABLE = False

try:
    from hailo_platform.genai import LLM
except Exception:
    LLM = None

_THINK = re.compile(r"<think>.*?</think>", re.S)
_SPECIAL = re.compile(r"<\|[^|>]*\|>")      # stop tokens left in the text (<|im_end|>)


class NPUModel:
    """One configured HEF with reusable buffers. run() is serialised per model
    (the bindings are shared); outputs come back dequantised as float32."""

    def __init__(self, vdevice, hef_path: Path):
        self.name = Path(hef_path).stem
        self._model = vdevice.create_infer_model(str(hef_path))
        self._model.set_batch_size(1)
        for out in self._model.outputs:
            out.set_format_type(FormatType.FLOAT32)
        self.input_shape = tuple(self._model.input().shape)   # (h, w, c)
        self.output_shapes = {o.name: tuple(o.shape) for o in self._model.outputs}
        self._ctx = self._model.configure()
        self._configured = self._ctx.__enter__()
        self._bindings = self._configured.create_bindings()
        self._outputs = {o.name: np.empty(o.shape, np.float32) for o in self._model.outputs}
        for name, buf in self._outputs.items():
            self._bindings.output(name).set_buffer(buf)
        self._lock = threading.Lock()

    def run(self, image: np.ndarray, timeout_ms: int = 1000) -> Dict[str, np.ndarray]:
        """image: uint8 array of input_shape (RGB). Returns {output name: array}."""
        with self._lock:
            self._bindings.input().set_buffer(np.ascontiguousarray(image, dtype=np.uint8))
            self._configured.run([self._bindings], timeout_ms)
            return {k: v.copy() for k, v in self._outputs.items()}


class HailoNPU:
    """Process-wide owner of the chip. Use get_npu()."""

    def __init__(self):
        self.logger = logging.getLogger("HailoNPU")
        self._vdevice = None
        self._dev_lock = threading.Lock()
        self._llm = None
        self._llm_lock = threading.Lock()
        self._llm_state = "off"        # off | loading | ready | failed
        self._busy_since = 0.0         # >0 while the LLM owns the chip

    # -- device ---------------------------------------------------------------
    def _device(self):
        with self._dev_lock:
            if self._vdevice is None:
                if not HAILO_AVAILABLE:
                    raise RuntimeError("hailo_platform is not installed")
                params = VDevice.create_params()
                params.group_id = "SHARED"   # all models of this process share the chip
                self._vdevice = VDevice(params)
                self.logger.info("Hailo-10H NPU opened (shared by vision + offline brain)")
            return self._vdevice

    def load_model(self, hef_path) -> NPUModel:
        """Configure a vision HEF on the chip. Raises if the chip is unavailable
        (e.g. another process holds it)."""
        model = NPUModel(self._device(), Path(hef_path))
        self.logger.info("NPU model ready: %s input %s", model.name, model.input_shape)
        return model

    @property
    def busy(self) -> bool:
        """True while the LLM is loading or answering — vision should skip frames."""
        return self._busy_since > 0

    # -- offline brain (LLM) --------------------------------------------------
    @property
    def llm_state(self) -> str:
        return self._llm_state

    def load_llm(self, hef_path) -> bool:
        """Load the LLM now (BLOCKS ~30 s and freezes every Python thread — call
        it at start-up before other threads run). Only tried once."""
        if self._llm_state != "off":
            return self._llm_state == "ready"
        hef_path = Path(hef_path)
        if LLM is None or not hef_path.exists():
            self.logger.warning("Offline brain unavailable (genai=%s, %s exists=%s)",
                                LLM is not None, hef_path, hef_path.exists())
            self._llm_state = "failed"
            return False
        self._llm_state = "loading"
        t0 = time.monotonic()
        with self._llm_lock:
            self._busy_since = time.monotonic()
            try:
                self._llm = LLM(self._device(), str(hef_path))
                self._llm_state = "ready"
                self.logger.info("Offline brain loaded on the NPU: %s (%.0f s, context %d tokens)",
                                 hef_path.name, time.monotonic() - t0,
                                 self._llm.max_context_capacity())
            except Exception as exc:
                self._llm_state = "failed"
                self.logger.error("Offline brain failed to load: %s", exc)
            finally:
                self._busy_since = 0.0
        return self._llm_state == "ready"

    def count_tokens(self, text: str) -> int:
        try:
            return len(self._llm.tokenize(text))
        except Exception:
            return len(text) // 3 + 1      # rough fallback

    def context_capacity(self) -> int:
        try:
            return int(self._llm.max_context_capacity())
        except Exception:
            return 2048

    def chat(self, messages: List[dict], max_tokens: int = 400,
             temperature: float = 0.7, timeout_s: float = 90.0) -> str:
        """One stateless answer: the context is cleared first, so the caller
        sends the whole conversation each time (like a REST chat API).
        Streamed token by token so other threads run between tokens."""
        if self._llm_state != "ready":
            raise RuntimeError(f"offline brain not ready ({self._llm_state})")
        tokens = []
        with self._llm_lock:
            self._busy_since = time.monotonic()
            try:
                self._llm.clear_context()
                deadline = time.monotonic() + timeout_s
                with self._llm.generate(prompt=messages, temperature=temperature,
                                        max_generated_tokens=int(max_tokens)) as gen:
                    for token in gen:
                        tokens.append(token)
                        if time.monotonic() > deadline:
                            self.logger.warning("Offline answer cut at %.0f s", timeout_s)
                            break
            finally:
                self._busy_since = 0.0
        return _SPECIAL.sub("", _THINK.sub("", "".join(tokens))).strip()


_npu: Optional[HailoNPU] = None
_npu_lock = threading.Lock()


def get_npu() -> HailoNPU:
    global _npu
    with _npu_lock:
        # No release at exit: releasing while a daemon thread is inside a run
        # aborts the process (seen 2026-11-23); the OS frees the chip anyway.
        if _npu is None:
            _npu = HailoNPU()
        return _npu
