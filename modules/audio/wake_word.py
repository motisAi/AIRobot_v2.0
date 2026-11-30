"""Wake word detection module tailored for the "Gonzo" keyword.

Engine preference (config: model.wake_word_engine = auto):
  1. **Vosk** — free, offline, small-model speech recognition that detects the
     actual spoken word "gonzo". Recommended; no signup, no cost.
  2. **Porcupine** — Picovoice keyword spotting (requires a registered key).
  3. **Energy** — a lightweight RMS/VAD loudness gate that reacts to any loud
     sound. Zero setup, but not word-specific. Used only as a last resort.

All detection stays on-device per the privacy requirements.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional
from collections import deque

import numpy as np

try:
    import pyaudio
except ImportError:  # pragma: no cover - optional dependency
    pyaudio = None

try:
    import pvporcupine
    import pvrecorder
    PORCUPINE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    PORCUPINE_AVAILABLE = False

try:
    import json as _json
    from vosk import Model as VoskModel, KaldiRecognizer, SetLogLevel as _VoskSetLogLevel
    _VoskSetLogLevel(-1)  # silence vosk's verbose logging
    VOSK_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    VOSK_AVAILABLE = False

try:
    import webrtcvad
    VAD_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    VAD_AVAILABLE = False

from config.settings import model_config, hardware_config
from core.robot_brain import RobotEvent


class WakeWordModule:
    """Continuously listens for the configured wake word ("gonzo")."""

    def __init__(self, brain=None):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.brain = brain

        self.keyword = model_config.wake_word.lower().strip() or "gonzo"
        self.sensitivity = float(model_config.wake_word_sensitivity)
        self.access_key = model_config.picovoice_access_key
        self.model_path = Path(model_config.wake_word_model_path)

        self.device_index = self._resolve_microphone_index(
            name_hint=hardware_config.wake_word_microphone_name,
            explicit_index=hardware_config.wake_word_device_index,
        )

        self.listen_event = threading.Event()
        self.listen_event.set()
        self.shutdown_event = threading.Event()
        self._stream_closed_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.running = False

        # Wake-word engine selection (auto|vosk|porcupine|energy).
        self.engine_pref = getattr(model_config, "wake_word_engine", "auto").lower()
        self.vosk_model_path = Path(getattr(model_config, "vosk_model_path", ""))
        self.wake_phrases = [p.lower() for p in
                             getattr(model_config, "wake_word_phrases", [self.keyword])]
        # Fuzzy prefix for near-miss transcriptions, DERIVED from the wake word
        # so it follows config changes (e.g. "gonzo"->"gonz", "robby"->"robb").
        kw = self.keyword.split()[-1] if self.keyword else "gonzo"
        # 5-char prefix ("stell"), not 4 ("stel"): a 4-char prefix + loose fuzzy
        # matched common TV speech like "ella" and woke her to no one.
        self._wake_prefix = kw[:5] if len(kw) >= 5 else kw
        # Grammar mode: Vosk may only answer with a wake phrase or "[unk]", so a
        # "hey stella" that free transcription garbles ("hey taylor", "they still
        # look") is still caught, while ordinary speech maps to "[unk]".
        self.use_grammar = bool(getattr(model_config, "wake_word_grammar", True))
        self.min_conf = float(getattr(model_config, "wake_word_min_conf", 0.6))
        # A real "hey" lasts ~0.25 s. On 2026-11-25 the grammar stretched one
        # "hey" over 5.4 s of noise before "stella" and woke her to no one.
        self.max_word_s = float(getattr(model_config, "wake_word_max_word_s", 0.9))
        self.detector_mode = self._select_mode()
        self.porcupine = None
        self._vosk_model = None
        self.energy_threshold = 300.0
        self.energy_window = deque(maxlen=50)
        self.vad = webrtcvad.Vad(2) if VAD_AVAILABLE else None

    def _select_mode(self) -> str:
        """Pick the wake-word engine based on config and availability."""
        pref = self.engine_pref
        if pref == "energy":
            return "energy"
        if pref == "porcupine":
            return "porcupine" if self._porcupine_ready() else "energy"
        if pref == "vosk":
            return "vosk" if self._vosk_ready() else "energy"
        # auto: prefer real-word offline (vosk) -> porcupine -> energy
        if self._vosk_ready():
            return "vosk"
        if self._porcupine_ready():
            return "porcupine"
        return "energy"

    def _vosk_ready(self) -> bool:
        return VOSK_AVAILABLE and self.vosk_model_path.exists()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Launch the listener thread."""

        if self.running:
            return

        if pyaudio is None and not PORCUPINE_AVAILABLE:
            self.logger.error("Neither PyAudio nor Porcupine are available; wake-word detection disabled")
            return

        if self.detector_mode == "porcupine":
            try:
                self.porcupine = self._build_porcupine_instance()
            except Exception as exc:  # pragma: no cover - external dependency
                self.logger.warning("Falling back to energy detector: %s", exc)
                self.detector_mode = "energy"

        if self.detector_mode == "vosk":
            try:
                self.logger.info("Loading Vosk wake-word model from %s", self.vosk_model_path)
                self._vosk_model = VoskModel(str(self.vosk_model_path))
            except Exception as exc:
                self.logger.warning("Vosk load failed, falling back to energy: %s", exc)
                self.detector_mode = "energy"

        self.shutdown_event.clear()
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()
        self.running = True
        self.logger.info("Wake-word detector running in %s mode", self.detector_mode)

    def stop(self) -> None:
        """Gracefully stop the listener thread."""

        self.shutdown_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.running = False

        if self.porcupine:
            try:
                self.porcupine.delete()
            except Exception:
                pass
            self.porcupine = None

    def pause_listening(self, reason: str = "dialogue") -> bool:
        """Temporarily pause detection and release the microphone.

        Returns False if the wake stream did not close in time: that device is
        WEDGED for this process. The caller must NOT open the command mic and
        should end the session; the watchdog escalates (architecture §4.3).
        """
        self.logger.info("Pausing wake-word listener (%s) — releasing mic", reason)
        self.listen_event.clear()
        if not self._stream_closed_event.wait(timeout=2.0):
            self.stream_wedged = True
            self.logger.error("Wake-word stream did not close within 2s — device wedged; "
                              "not proceeding (bug_055)")
            return False
        self.stream_wedged = False
        return True

    def resume_listening(self) -> None:
        """Resume passive listening (stream will reopen in the loop)."""

        self.stream_wedged = False
        self._stream_closed_event.clear()
        self.listen_event.set()
        self.logger.info("Wake-word listener resumed")

    # ------------------------------------------------------------------
    # Detection loops
    # ------------------------------------------------------------------
    def _listen_loop(self) -> None:
        """Dispatch to the active detection strategy."""

        if self.detector_mode == "porcupine":
            self._porcupine_loop()
        elif self.detector_mode == "vosk":
            self._vosk_loop()
        else:
            self._energy_loop()

    def _vosk_loop(self) -> None:
        """Free, offline, word-specific wake detection using Vosk.

        Streams the wake microphone through a small Vosk model and fires when a
        configured wake phrase (or a fuzzy 'gonz*' token) is recognised.
        """
        if pyaudio is None or self._vosk_model is None:
            self.logger.error("Vosk detector not ready; aborting")
            return

        TARGET_RATE = 16000
        audio = None
        stream = None
        actual_rate = TARGET_RATE

        def _open():
            nonlocal audio, stream, actual_rate
            from parts_used.audio_portaudio import get_pa
            audio = get_pa()          # shared instance — do NOT terminate it
            if audio is None:
                return False
            # Re-resolve the mic index by NAME on every attempt: PortAudio indices
            # shift when USB devices reshuffle (reboot/replug), and retrying a stale
            # index fails forever. This lets the retry loop self-heal without a restart.
            idx = self._resolve_microphone_index(
                name_hint=hardware_config.wake_word_microphone_name,
                explicit_index=hardware_config.wake_word_device_index)
            if idx is not None:
                self.device_index = idx
            if self.device_index is None:
                # Never open index None (= ALSA 'default' = PulseAudio's pick).
                audio = None
                return False
            # Native rate first (config), then the others; the camera mic has no 16k.
            # The stream is opened, read and closed by THIS thread only (bug_028/054).
            from parts_used.audio_portaudio import open_input
            rates = list(dict.fromkeys([int(getattr(hardware_config, "microphone_rate", 48000) or 48000),
                                        48000, 44100, 16000]))
            for rate in rates:
                try:
                    stream = open_input(self.device_index, rate, 4096, label="wake")
                    actual_rate = rate
                    self.logger.info("Vosk wake mic open at %d Hz (device %s)",
                                     rate, self.device_index)
                    return True
                except Exception:
                    continue
            audio = None  # shared instance — do not terminate
            self.logger.debug("Could not open wake mic for Vosk")  # loop logs once at ERROR
            return False

        def _close():
            nonlocal audio, stream
            if stream:
                try:
                    stream.stop_stream(); stream.close()
                except Exception:
                    pass
                stream = None
            # Do NOT terminate the shared PyAudio instance — just drop our ref.
            audio = None
            self._stream_closed_event.set()

        # If the mic isn't ready yet (e.g. USB still settling after a reboot), don't
        # give up — the loop below re-tries _open() every second until it succeeds.
        _open()
        self._last_audio = time.time()                  # the frozen-stream timer starts at open

        rec = self._new_recognizer(TARGET_RATE)
        self.logger.info("Vosk wake-word detector active for phrases: %s (%s)", self.wake_phrases,
                         "grammar, min conf %.2f" % self.min_conf if self.use_grammar else "free text")

        try:
            while not self.shutdown_event.is_set():
                if not self.listen_event.is_set():
                    if stream is not None:
                        _close()
                    else:
                        self._stream_closed_event.set()  # nothing to close — don't stall pause_listening()
                    time.sleep(0.05)
                    continue
                if stream is None:
                    if not _open():
                        # No mic: log ONCE, then retry with exponential backoff
                        # (1s -> 60s) instead of hammering PortAudio every second.
                        if not getattr(self, "_mic_missing_logged", False):
                            self.logger.error("Wake mic not available — retrying with backoff (up to 60s)")
                            self._mic_missing_logged = True
                        delay = getattr(self, "_retry_delay", 1.0)
                        self.shutdown_event.wait(delay)
                        self._retry_delay = min(delay * 2, 60.0)
                        continue
                    self._retry_delay = 1.0
                    self._stream_closed_event.clear()   # open again: a later pause must wait for the close
                    self._last_audio = time.time()
                    if getattr(self, "_mic_missing_logged", False):
                        self.logger.info("Wake mic recovered")
                        self._mic_missing_logged = False
                    rec = self._new_recognizer(TARGET_RATE)

                # Frozen-stream detector: a USB mic can stop delivering data while
                # its stream stays 'open' (2026-11-23: driver pointer stuck, no
                # error) and then read() blocks forever. Only read what has arrived;
                # nothing for 3 s while LISTENING -> reopen. (While paused for a
                # conversation the stream is closed above and this never runs.)
                try:
                    waiting = stream.read_available()
                except Exception:
                    waiting = 4096                      # can't tell: plain (blocking) read
                if waiting < 4096:
                    if time.time() - getattr(self, "_last_audio", time.time()) > 3.0:
                        self.logger.warning("Wake mic stalled (no audio for 3 s) — reopening")
                        _close(); stream = None
                        continue
                    self.shutdown_event.wait(0.02)
                    continue

                try:
                    frame = stream.read(4096, exception_on_overflow=False)
                    self._last_audio = time.time()
                    self._read_errs = 0
                except Exception:
                    # Repeated read failures = the stream is wedged; reopen it.
                    self._read_errs = getattr(self, "_read_errs", 0) + 1
                    if self._read_errs >= 30:
                        self.logger.warning("Wake mic reads failing — reopening the stream")
                        _close(); stream = None; self._read_errs = 0
                    self.shutdown_event.wait(0.05)
                    continue

                # Dead-stream detector: a live mic never returns perfectly digital
                # silence. Long runs of exact-zero frames mean the USB audio stream
                # died while still 'open' (no error) — reopen so wake keeps working.
                try:
                    _pk = int(np.abs(np.frombuffer(frame, dtype=np.int16)).max()) if frame else 0
                except Exception:
                    _pk = 1
                if _pk == 0:
                    self._silent_reads = getattr(self, "_silent_reads", 0) + 1
                    if self._silent_reads >= 250:   # ~20 s of pure zeros = dead stream
                        self.logger.warning("Wake mic went silent (dead stream) — reopening")
                        _close(); stream = None; self._silent_reads = 0
                        continue
                else:
                    self._silent_reads = 0

                if actual_rate != TARGET_RATE:
                    frame = self._resample_to_16k(frame, actual_rate)

                # Match ONLY on FINAL results, never partials: partials are
                # unstable and fired constant false wakes on TV/ambient speech.
                if rec.AcceptWaveform(frame):
                    kind = self._result_wakes(_json.loads(rec.Result()))
                    if kind:
                        self._emit_detection(confidence=0.9, method="vosk", long_word=(kind == "long"))
                        rec = self._new_recognizer(TARGET_RATE)  # reset
                        time.sleep(1.2)
                else:
                    # drain partials so the recognizer streams, but do not match them
                    rec.PartialResult()
        finally:
            _close()

    # Other words the grammar may pick for whatever comes before "stella". With
    # only "hey" on offer, "hi stella", "okay stella" and a breath + "stella" all
    # came out as "hey stella" and woke her (measured).
    _GRAMMAR_FILLERS = ["stella", "hi", "hello", "okay", "oh", "uh", "um", "a", "the"]

    def _new_recognizer(self, rate: int = 16000):
        """A fresh Vosk recogniser: grammar-limited to the wake phrases, or free text."""
        if not self.use_grammar:
            return KaldiRecognizer(self._vosk_model, rate)
        rec = KaldiRecognizer(self._vosk_model, rate,
                              _json.dumps(self.wake_phrases + self._GRAMMAR_FILLERS + ["[unk]"]))
        rec.SetWords(True)                       # per-word confidence + timing
        return rec

    def _result_wakes(self, res: dict) -> Optional[str]:
        """Log what the wake mic heard. Returns "wake" for a wake phrase, "long"
        for one whose first word is stretched (see below), else None."""
        if not self.use_grammar:
            text = res.get("text", "")
            if text:
                # visibility: what the wake mic actually hears
                self.logger.info("wake heard: %r", text[:80])
            return "wake" if text and self._matches_wake(text) else None
        words = [w for w in res.get("result", []) if w.get("word") != "[unk]"]
        wake_words = {x for p in self.wake_phrases for x in p.split()}
        if not any(w["word"] in wake_words for w in words):
            return None                          # ordinary speech -> "[unk]" / fillers
        heard = ["%s %.2f-%.2fs" % (w["word"], w.get("start", 0.0), w.get("end", 0.0)) for w in words]
        for phrase in self.wake_phrases:
            target = phrase.split()
            for i in range(len(words) - len(target) + 1):
                seg = words[i:i + len(target)]
                # the phrase's words, in order, each sure enough, said together
                # (no other speech between "hey" and "stella")
                if ([w["word"] for w in seg] == target
                        and min(float(w.get("conf", 0.0)) for w in seg) >= self.min_conf
                        and all(b["start"] - a["end"] <= 0.6 for a, b in zip(seg, seg[1:]))):
                    # Each word before the last should be a real word's length (the
                    # last may be drawn out: "Stellaaa"). A longer one = Vosk glued
                    # other sound to it: noise on 2026-11-25 (a phantom wake), but
                    # also the room sound before a real "hey" (2026-11-30, 7-17 s
                    # "hey"s) -> "long": main.py then wakes only for a known face
                    # whose lips moved.
                    if all(w["end"] - w["start"] <= self.max_word_s for w in seg[:-1]):
                        self.logger.info("wake heard: %s -> wake", heard)
                        return "wake"
                    self.logger.info("wake heard: %s -> wake only for a known face (long '%s')",
                                     heard, seg[0]["word"])
                    return "long"
        self.logger.info("wake heard: %s -> no wake", heard)
        return None

    # Vosk's small EN model mis-renders "stella" wildly. These are the tokens it
    # actually produces for it (measured), plus near-spellings. Kept off the most
    # common English words to limit false wakes.
    # Only very close mis-renders of "stella". Dropped common English words
    # (taylor, sailor, settler, settlers, sella, stallion) that the TV said and
    # falsely woke her.
    _WAKE_ALIASES = {
        "stella", "stellar", "steller", "estella", "stellah", "stela",
        "stellaa", "stellas",
    }

    @staticmethod
    def _lev(a: str, b: str) -> int:
        """Small Levenshtein distance (for close spellings of the keyword)."""
        if a == b:
            return 0
        m, n = len(a), len(b)
        if not m:
            return n
        if not n:
            return m
        prev = list(range(n + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[n]

    def _matches_wake(self, text: str) -> bool:
        """True if recognised text looks like the wake word. Tolerant of Vosk
        mishearing "stella" (settler/taylor/stellar/...)."""
        t = text.lower().strip()
        if not t:
            return False
        if any(p in t for p in self.wake_phrases):
            return True
        toks = t.split()
        if any(tok in self._WAKE_ALIASES for tok in toks):
            return True
        if any(tok.startswith(self._wake_prefix) for tok in toks):
            return True
        # close spelling to the keyword, but TIGHT: distance <=1 and length >=5,
        # so common short words ("ella", "sell", "tell") no longer match "stella".
        kw = self.keyword.split()[-1] if self.keyword else self.keyword
        return any(len(tok) >= 5 and self._lev(tok, kw) <= 1 for tok in toks)

    @staticmethod
    def _resample_to_16k(frame: bytes, src_rate: int) -> bytes:
        """Downsample an int16 mono frame to 16 kHz for Vosk."""
        samples = np.frombuffer(frame, dtype=np.int16)
        if samples.size == 0 or src_rate == 16000:
            return frame
        n_out = int(round(samples.size * 16000 / src_rate))
        if n_out <= 0:
            return frame
        x_old = np.linspace(0, 1, samples.size, endpoint=False)
        x_new = np.linspace(0, 1, n_out, endpoint=False)
        resampled = np.interp(x_new, x_old, samples).astype(np.int16)
        return resampled.tobytes()

    def _porcupine_loop(self) -> None:
        """Run Porcupine on the configured microphone."""

        if not PORCUPINE_AVAILABLE:
            self.logger.error("Porcupine requested but not installed")
            return

        recorder = pvrecorder.PvRecorder(
            device_index=self.device_index if self.device_index is not None else -1,
            frame_length=self.porcupine.frame_length,
        )

        try:
            recorder.start()
            while not self.shutdown_event.is_set():
                if not self.listen_event.is_set():
                    time.sleep(0.05)
                    continue

                pcm = recorder.read()
                result = self.porcupine.process(pcm)
                if result >= 0:
                    self._emit_detection(confidence=0.99, method="porcupine")
        except Exception as exc:
            self.logger.error(f"Porcupine loop crashed: {exc}")
        finally:
            recorder.stop()
            recorder.delete()

    def _energy_loop(self) -> None:
        """Fallback RMS/VAD detector used when Porcupine is unavailable."""
        if self.device_index is None:
            self.logger.error("Wake mic unresolved — energy detector will not open 'default'")
            return

        if pyaudio is None:
            self.logger.error("PyAudio not installed; cannot run fallback detector")
            return

        mic_rate = hardware_config.microphone_rate
        self.logger.warning("Energy-based wake-word detector active (higher false positives)")

        debug_counter = 0
        audio = None
        stream = None

        def _open_stream():
            nonlocal audio, stream, mic_rate
            from parts_used.audio_portaudio import get_pa
            audio = get_pa()          # shared instance — do NOT terminate it
            if audio is None:
                return False
            for try_rate in [mic_rate, 48000, 44100, 22050, 16000]:
                try:
                    stream = audio.open(
                        format=pyaudio.paInt16,
                        channels=1,
                        rate=try_rate,
                        input=True,
                        frames_per_buffer=512,
                        input_device_index=self.device_index,
                    )
                    mic_rate = try_rate
                    self.logger.info(f"Opened wake-word mic at {try_rate} Hz (device {self.device_index})")
                    return True
                except Exception:
                    continue
            self.logger.error("Unable to open microphone for wake-word detection at any sample rate")
            audio = None
            return False

        def _close_stream():
            nonlocal audio, stream
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
                stream = None
            audio = None  # shared instance — do not terminate
            self.logger.info("Wake-word mic released")
            self._stream_closed_event.set()

        # Initial open
        if not _open_stream():
            return

        try:
            while not self.shutdown_event.is_set():
                # --- paused: close the stream and wait ---
                if not self.listen_event.is_set():
                    if stream is not None:
                        _close_stream()
                    time.sleep(0.05)
                    continue

                # --- resumed: reopen the stream if needed ---
                if stream is None:
                    if not _open_stream():
                        time.sleep(1.0)
                        continue

                try:
                    frame = stream.read(512, exception_on_overflow=False)
                except Exception:
                    continue

                rms = self._calculate_rms(frame)
                self.energy_window.append(rms)
                dynamic_threshold = max(np.mean(self.energy_window) * 2.5, self.energy_threshold)

                debug_counter += 1
                if debug_counter % 500 == 0:
                    self.logger.info(f"Energy: rms={rms:.0f}, threshold={dynamic_threshold:.0f}, window_mean={np.mean(self.energy_window):.0f}")

                if rms > dynamic_threshold:
                    if self.vad and not self._contains_voice(frame):
                        continue
                    self._emit_detection(confidence=min(rms / dynamic_threshold, 1.0), method="energy")
                    time.sleep(1.0)
        finally:
            _close_stream()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _emit_detection(self, confidence: float, method: str, long_word: bool = False) -> None:
        """Notify the robot brain that the wake word was heard. long_word: its
        first word came out stretched (main.py then wants a known face's lips)."""

        if not self.brain:
            return

        self.logger.info(f"Wake word detected (method={method}, confidence={confidence:.2f})")
        event = RobotEvent(
            type='wake_word_detected',
            source='wake_word',
            data={'confidence': confidence, 'method': method, 'keyword': self.keyword,
                  'long_word': long_word},
            priority=2,
        )
        try:
            self.brain.emit_event(event)
        except Exception as exc:
            self.logger.error(f"Failed to emit wake-word event: {exc}")

    def _porcupine_ready(self) -> bool:
        """Return True if Porcupine should be used."""

        if not PORCUPINE_AVAILABLE or not self.access_key:
            return False
        if self.model_path.is_file():
            return True
        # Allow Porcupine to leverage its bundled keyword list when no custom
        # .ppn file is available (it contains a "hey {keyword}" fallback).
        return True

    def _build_porcupine_instance(self):
        """Create a configured Porcupine instance."""

        if self.model_path.is_file():
            return pvporcupine.create(
                access_key=self.access_key,
                keyword_paths=[str(self.model_path)],
                sensitivities=[self.sensitivity],
            )
        return pvporcupine.create(
            access_key=self.access_key,
            keywords=[self.keyword],
            sensitivities=[self.sensitivity],
        )

    def _resolve_microphone_index(self, name_hint: Optional[str], explicit_index: Optional[int]) -> Optional[int]:
        """Resolve the wake mic by stable identity (by-id -> hw:N), then name (architecture §4)."""
        if explicit_index is not None:
            return explicit_index
        from parts_used.audio_devices import find_input_index
        return find_input_index(getattr(hardware_config, "wake_mic_id", None), name_hint)

    @staticmethod
    def _calculate_rms(frame: bytes) -> float:
        """Compute the root-mean-square energy for an audio frame."""

        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float64)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(samples))))

    def _contains_voice(self, frame: bytes) -> bool:
        """Use WebRTC VAD to determine if the frame contains speech."""

        if not self.vad:
            return True

        try:
            # WebRTC VAD only supports 8000, 16000, 32000, 48000 Hz
            # If our rate doesn't match, skip VAD and rely on RMS only
            rate = hardware_config.microphone_rate
            if rate not in (8000, 16000, 32000, 48000):
                return True
            return self.vad.is_speech(frame, rate)
        except Exception:
            return True
