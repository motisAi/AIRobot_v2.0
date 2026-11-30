"""
AI Robot Main Entry Point
=========================
Main application that initializes all modules and runs the robot system.
Handles module coordination, error recovery, and graceful shutdown.

Target platform: Raspberry Pi 5 + Hailo AI Accelerator + Ubuntu Server 24.04
"""

import sys
import signal
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import json
import os
import psutil
import random
import threading

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

# Cap OpenCV DNN threads (YOLO + YuNet) so vision cannot grab all 4 cores on the
# fanless Pi5 (audit fix 3: top thermal win). Must run before any cv2 model loads.
try:
    import cv2 as _cv2
    _cv2.setNumThreads(2)
except Exception:
    pass


def _silence_alsa_warnings():
    """Silence the harmless 'ALSA lib ...' C-library chatter on the Pi.

    ALSA prints warnings to stderr for every PCM it can't open while PyAudio
    enumerates devices. They're noise, not errors. We install a no-op error
    handler at the C level. Kept in a module global so it isn't garbage
    collected."""
    global _ALSA_ERR_HANDLER
    try:
        from ctypes import CDLL, CFUNCTYPE, c_char_p, c_int
        proto = CFUNCTYPE(None, c_char_p, c_int, c_char_p, c_int, c_char_p)
        _ALSA_ERR_HANDLER = proto(lambda *a: None)
        CDLL("libasound.so.2").snd_lib_error_set_handler(_ALSA_ERR_HANDLER)
    except Exception:
        pass


_ALSA_ERR_HANDLER = None
_silence_alsa_warnings()

# Load .env file if present (API keys, etc.)
_env_file = PROJECT_ROOT / '.env'
if _env_file.exists():
    with open(_env_file) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith('#') and '=' in _line:
                _key, _, _val = _line.partition('=')
                os.environ.setdefault(_key.strip(), _val.strip())

# Import configuration — platform detection and Hailo availability are
# handled inside config.settings automatically.
from config.settings import (
    config,
    system_config,
    hardware_config,
    security_config,
    behavior_config,
    ai_config,
    web_search_config,
    music_config,
    hand_config,
    microcontroller_config,
    rc_toy_config,
    navigation_config,
)

# Import core modules
from core.robot_brain import RobotBrain, RobotEvent

# Shared hardware managers
from parts_used.camera_usb import CameraManager

# Vision modules
from modules.vision.face_recognition import FaceRecognitionModule
from modules.vision.object_detection import ObjectDetectionModule
from modules.vision.vlm import VLM  # cloud vision: "what am I holding?"

# Audio modules
from modules.audio.wake_word import WakeWordModule
from modules.audio.speech_recognition import SpeechRecognitionModule
from modules.audio.text_to_speech import TextToSpeechModule

# AI modules
from modules.ai.ai_engine import AIEngine
from modules.ai.learning_db import LearningDB
from modules.ai.reminders import ReminderManager

# Hardware controllers
from parts_used.microcontroller_bridge import MicrocontrollerController

# Navigation / environment learning (future wheels + sensors)
from modules.navigation.navigator import Navigator

# Conversation session manager (wake -> multi-turn dialogue -> farewell)
from modules.conversation.manager import ConversationManager

# Web dashboard
from modules.web.dashboard import WebDashboard


class AIRobot:
    """
    Main AI Robot application class.
    Manages all modules and coordinates the robot system.
    """
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize the AI Robot
        
        Args:
            config_file: Optional path to configuration file
        """
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info("=" * 60)
        self.logger.info(f"   {behavior_config.robot_name} AI ROBOT SYSTEM")
        self.logger.info("=" * 60)
        
        # Load custom configuration if provided, else config/config.yaml (the ONE
        # editable control panel). No JSON fallback: a missing yaml fails loudly.
        yaml_config = PROJECT_ROOT / "config" / "config.yaml"
        if config_file:
            config.load_from_file(config_file)
            self.logger.info(f"Loaded settings from {config_file}")
        elif yaml_config.exists():
            config.load_from_file(str(yaml_config))
            self.logger.info("Loaded settings from config/config.yaml")
        else:
            self.logger.error("config/config.yaml not found — refusing to start on defaults")
            raise SystemExit(2)
        
        # Validate configuration
        if not config.validate():
            self.logger.error("Configuration validation failed!")
            sys.exit(1)
        
        # System state
        self.running = False
        self.modules: Dict[str, Any] = {}
        self.threads: Dict[str, threading.Thread] = {}
        
        # Shared hardware managers
        self.camera_manager = CameraManager()
        
        # AI subsystems
        self.ai_engine = AIEngine()
        self.learning_db = LearningDB()
        
        # Initialize robot brain
        self.brain = RobotBrain()
        
        # Performance monitoring
        self.start_time = time.time()
        self.performance_monitor = None
        
        # Error handling
        self.error_count = 0
        self.max_errors = 10
        
        # Shutdown event
        self.shutdown_event = threading.Event()
        self.keyword_listener_paused = False
        
    def _setup_logging(self):
        """Setup logging configuration"""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        # Console handler with color
        try:
            import colorlog
            console_handler = colorlog.StreamHandler()
            console_handler.setFormatter(
                colorlog.ColoredFormatter(
                    '%(log_color)s' + log_format,
                    log_colors={
                        'DEBUG': 'cyan',
                        'INFO': 'green',
                        'WARNING': 'yellow',
                        'ERROR': 'red',
                        'CRITICAL': 'bold_red'
                    }
                )
            )
        except ImportError:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(logging.Formatter(log_format))
        
        # File handler — FIXED filename so it's always easy to find/tail.
        # Rotates so it never grows unbounded (keeps a few old runs).
        from logging.handlers import RotatingFileHandler
        log_dir = PROJECT_ROOT / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_dir / "stella.log", maxBytes=2_000_000, backupCount=3,
        )
        file_handler.setFormatter(logging.Formatter(log_format))

        # Configure root logger (force=True needed because imports may have
        # already called logging.warning(), which auto-adds a default handler
        # and makes basicConfig() a no-op without force)
        root = logging.getLogger()
        root.setLevel(getattr(logging, system_config.log_level))
        # Remove any auto-added handlers
        root.handlers.clear()
        root.addHandler(console_handler)
        root.addHandler(file_handler)

        # Silence noisy third-party loggers that flood the log with request
        # spam (Flask access logs, HTTP client, DuckDuckGo search internals).
        for noisy in ('werkzeug', 'httpx', 'httpcore', 'ddgs', 'primp',
                      'urllib3', 'PIL', 'transitions.core'):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        # Mark a clear start-of-run boundary in the log.
        logging.getLogger('AIRobot').info(
            "===== NEW RUN %s =====", time.strftime('%Y-%m-%d %H:%M:%S'))
    
    def initialize_modules(self):
        """Initialize all robot modules with shared hardware managers."""
        self.logger.info("Initializing modules...")
        
        # --- Wire AI subsystems to brain ---
        self.brain.ai_engine = self.ai_engine
        self.brain.learning_db = self.learning_db
        
        # Give AI engine access to the learning DB for memory recall
        self.ai_engine.learning_db = self.learning_db
        
        # Start persistent systems first
        self.learning_db.start()
        self.ai_engine.start()
        # Warm up the NPU model in the background so the first question is fast.
        threading.Thread(target=self.ai_engine.warmup, daemon=True).start()
        
        # --- Start shared Camera Manager ---
        try:
            self.logger.info("Starting shared Camera Manager...")
            self.camera_manager.start()
            self.logger.info("✓ Camera Manager started")
        except Exception as e:
            self.logger.error(f"✗ Camera Manager failed: {e}")
        
        # --- Vision: Face Recognition (subscribes to shared camera) ---
        try:
            self.logger.info("Initializing Face Recognition...")
            self.modules['face_recognition'] = FaceRecognitionModule(
                brain=self.brain,
                camera_manager=self.camera_manager,
            )
            self.brain.modules['vision'] = self.modules['face_recognition']
            self.logger.info("✓ Face Recognition initialized")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize Face Recognition: {e}")
        
        # --- Vision: Object Detection (subscribes to shared camera) ---
        try:
            self.logger.info("Initializing Object Detection (Hailo / OpenCV fallback)...")
            self.modules['object_detection'] = ObjectDetectionModule(
                camera_manager=self.camera_manager,
                brain=self.brain,
            )
            self.brain.modules['object_detection'] = self.modules['object_detection']
            self.logger.info("✓ Object Detection initialized")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize Object Detection: {e}")
        
        # --- Audio Modules ---
        try:
            self.logger.info("Initializing Wake Word Detection...")
            self.modules['wake_word'] = WakeWordModule(self.brain)
            self.logger.info("✓ Wake Word Detection initialized")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize Wake Word: {e}")
        
        try:
            self.logger.info("Initializing Speech Recognition...")
            self.modules['speech_recognition'] = SpeechRecognitionModule(self.brain)
            self.brain.modules['speech'] = self.modules['speech_recognition']
            self.logger.info("✓ Speech Recognition initialized")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize Speech Recognition: {e}")
        
        try:
            self.logger.info("Initializing Text-to-Speech...")
            self.modules['tts'] = TextToSpeechModule(self.brain)
            self.brain.modules['audio'] = self.modules['tts']
            self.brain.modules['tts'] = self.modules['tts']
            self.logger.info("✓ Text-to-Speech initialized")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize TTS: {e}")
        
        # --- Microcontroller bridge (ESP32 / Pi Zero / Arduino) ---
        # Always present as brain.modules['hardware'] so real-world commands
        # ("turn on the light") always have a sink. When
        # microcontroller.connected is false it runs in log-only mode.
        try:
            self.logger.info("Initializing Microcontroller bridge...")
            self.modules['microcontroller'] = MicrocontrollerController(microcontroller_config)
            self.modules['microcontroller'].connect()
            self.brain.modules['hardware'] = self.modules['microcontroller']
            if microcontroller_config.connected:
                self.logger.info(
                    "✓ Microcontroller bridge live (%s transport)",
                    microcontroller_config.transport,
                )
            else:
                self.logger.info("✓ Microcontroller bridge in log-only mode (not connected)")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize Microcontroller bridge: {e}")

        # --- Navigation / environment learning (future wheels + sensors) ---
        try:
            self.modules['navigation'] = Navigator(
                microcontroller=self.modules.get('microcontroller'),
                cfg=navigation_config,
                brain=self.brain,
            )
            self.modules['navigation'].start()
            self.brain.modules['navigation'] = self.modules['navigation']
            if navigation_config.enabled:
                self.logger.info("✓ Navigation enabled")
            else:
                self.logger.info("✓ Navigation hooks ready (disabled in config)")
        except Exception as e:
            self.logger.error(f"✗ Failed to initialize Navigation: {e}")

        # --- Phone notifications (Telegram) ---
        from modules.comms.notify import Notifier
        self.notifier = Notifier()
        self._last_guard_alert = 0.0
        self._unknown_streak = 0
        self._guard_pending = None   # interactive guard: 'recognize' | 'alarm' | None
        self.logger.info("Notifier: %s",
                         "ready (Telegram)" if self.notifier.available
                         else "off (set TELEGRAM_TOKEN + TELEGRAM_CHAT_ID in .env)")

        # --- Motion / presence guard (alerts on a moving person, NO face
        #     needed). Face recognition only suppresses alerts when it sees you.
        #     The person check runs on the NPU, loaded after the offline brain
        #     (ai_engine.start) like the face models.
        person_detector = None
        if getattr(security_config, 'guard_detect_person', True):
            try:
                from parts_used.hailo_npu import get_npu
                from modules.vision.hailo_people import PersonDetector
                person_detector = PersonDetector(
                    get_npu(), PROJECT_ROOT / "data" / "models" / "hailo" / "yolov8s.hef",
                    min_score=getattr(security_config, 'guard_person_min_score', 0.55))
            except Exception as e:
                self.logger.error("✗ Guard person check unavailable (%s) — "
                                  "any movement will alert", e)
        # Object detection borrows the same model on the shared NPU instead of
        # running YOLOv8n on the CPU (heat).
        od = self.modules.get('object_detection')
        if person_detector is not None and od is not None:
            od.detector.use_shared(person_detector)
        self.motion_guard = None
        try:
            from modules.vision.motion_guard import MotionGuard
            self.motion_guard = MotionGuard(
                self.camera_manager, self.brain, self._on_guard_motion,
                enabled=getattr(security_config, 'guard_motion_detection', True),
                sensitivity=getattr(security_config, 'guard_sensitivity', 'medium'),
                cooldown=getattr(security_config, 'guard_alert_cooldown', 30.0),
                person_detector=person_detector,
                snapshot_dir=PROJECT_ROOT / "data" / "guard",
            )
            self.motion_guard.start()
            self.logger.info("✓ Motion guard ready (sensitivity=%s, person check=%s)",
                             getattr(security_config, 'guard_sensitivity', 'medium'),
                             "NPU" if person_detector else "off")
        except Exception as e:
            self.logger.error("✗ Motion guard init failed: %s", e)
        # Guard mode survives restarts (robot_brain keeps it in data/guard_state.json):
        # tell the master she came back up still guarding.
        if getattr(self.brain, 'guard_mode', False):
            self.logger.warning("Guard mode restored after restart — still guarding")
            if self.notifier.available:
                threading.Thread(
                    target=self.notifier.send_message,
                    args=("🔄 I restarted and I'm still guarding the house.",),
                    daemon=True).start()

        # --- Reminders / timers ---
        self.reminders = ReminderManager(
            speak_cb=self._announce,
            store_path=str(PROJECT_ROOT / "data" / "reminders.json"))

        # --- Vision-language model (cloud, optional) ---
        self.vlm = VLM(camera_manager=self.camera_manager)
        if self.vlm.available:
            self.logger.info("✓ Vision ready (Moondream) — ask 'what am I holding?'")
        else:
            self.logger.info("Vision off (set MOONDREAM_API_KEY in .env to enable)")

        # --- On-demand screen face (additive, isolated: never crashes Stella) ---
        self.face = None
        try:
            from face_bridge import FaceBridge
            self.face = FaceBridge(host="0.0.0.0", port=8080)
            self.face.start()
            self.logger.info("✓ Face bridge ready on :8080 (say 'show your face')")
            self._start_gaze_feed()
        except Exception as exc:
            self.logger.warning("Face bridge not started: %s", exc)

        # --- Music player (YouTube via mpv + yt-dlp), routed to Stella's speaker ---
        self.music = None
        try:
            from modules.media.music import MusicPlayer
            tts_mod = self.modules.get('tts')
            self.music = MusicPlayer(
                alsa_device=getattr(tts_mod, 'alsa_device', None),
                ytdlp_path=str(PROJECT_ROOT / 'venv' / 'bin' / 'yt-dlp'),
                default_volume=getattr(music_config, 'default_volume', 70),
                duck_volume=getattr(music_config, 'duck_volume', 25),
                volume_step=getattr(music_config, 'volume_step', 20))
            self.logger.info("✓ Music player ready" if self.music.available
                             else "Music off (needs ffmpeg + aplay + yt-dlp)")
            # Let the TTS free the speaker from the music while Stella speaks.
            if tts_mod is not None:
                tts_mod.music = self.music
        except Exception as e:
            self.logger.error("✗ Music player init failed: %s", e)

        # --- Audio arbiter: one owner of the speaker at a time (speech preempts
        #     music, and future alert chimes go through the same coordinator). ---
        try:
            from parts_used.audio_arbiter import AudioArbiter
            self.audio_arbiter = AudioArbiter()
            if self.music is not None:
                self.audio_arbiter.add_duckable(self.music)
            if tts_mod is not None:
                tts_mod.arbiter = self.audio_arbiter
            self.logger.info("✓ Audio arbiter ready")
        except Exception as e:
            self.logger.error("✗ Audio arbiter init failed: %s", e)
            self.audio_arbiter = None

        # --- LCD eyes (ESP32-C3 + dual GC9D01 over native USB serial) ---
        self.eyes = None
        try:
            from config.settings import hardware_config as _hw
            if getattr(_hw, 'eyes_enabled', False):
                from modules.vision.eye_tracker import EyeController
                self.eyes = EyeController(
                    port=getattr(_hw, 'eyes_serial', ''),
                    baud=getattr(_hw, 'eyes_baud', 115200),
                    invert_x=getattr(_hw, 'eyes_invert_x', False),
                    invert_y=getattr(_hw, 'eyes_invert_y', False))
                self.logger.info("✓ LCD eyes ready (%s)" % self.eyes.status().get('port')
                                 if self.eyes.available else
                                 "LCD eyes enabled but board not connected (will retry)")
                self._start_gaze_feed()
        except Exception as e:
            self.logger.warning("LCD eyes init failed: %s", e)
            self.eyes = None

        # --- Robotic hand (ESP32 + PCA9685 gestures over serial) ---
        self.hand = None
        try:
            if getattr(hand_config, 'enabled', False):
                from parts_used.esp32_hand import Hand
                # The hand and eyes are the SAME ESP32-S3 on ONE USB cable, so the
                # hand shares the eyes' serial link (self.eyes) instead of opening
                # its own port. If the eyes are disabled (separate-board setup),
                # fall back to the hand's own by-id port.
                _port = getattr(hand_config, 'serial_port', '/dev/ttyACM0')
                self.hand = Hand(
                    port=_port,
                    baud=getattr(hand_config, 'baud', 115200),
                    enabled=True,
                    link=self.eyes,
                    arm_gestures=getattr(hand_config, 'arm_gestures', True),
                    arm_home=getattr(hand_config, 'arm_home', None))
                self.logger.info("✓ Robotic hand ready (%s)" %
                                 ("shared eyes link" if self.eyes is not None else _port)
                                 if self.hand.available
                                 else "Hand enabled but serial not connected")
            else:
                self.logger.info("Robotic hand disabled (set hand.enabled: true)")
        except Exception as e:
            self.logger.error("✗ Hand init failed: %s", e)

        # --- Hand mirror (MediaPipe): Stella copies your hand when asked ---
        self.hand_mirror = None
        try:
            if self.hand is not None:   # watchdog keeps the serial healthy
                from modules.vision.hand_mirror import HandMirror
                _fm = self.modules.get('face_recognition')
                self.hand_mirror = HandMirror(   # looks for your hand around your face
                    self.camera_manager, self.hand,
                    faces=(lambda: getattr(_fm, 'face_locations', None)) if _fm is not None else None)
                self.hand_mirror.start()
                self.logger.info("✓ Hand mirror ready" if self.hand_mirror.available
                                 else "Hand mirror off (mediapipe not available)")
        except Exception as e:
            self.logger.error("✗ Hand mirror init failed: %s", e)

        # --- Hand offer (MediaPipe): an open hand held out to her -> handshake ---
        self.hand_offer = None
        try:
            if (self.hand is not None and getattr(hand_config, 'handshake_on_reach', False)
                    and getattr(self.hand, 'handshake', None)):
                from modules.vision.hand_offer import HandOfferWatcher
                fm = self.modules.get('face_recognition')
                self.hand_offer = HandOfferWatcher(
                    self.camera_manager, on_offer=self.hand.handshake,
                    presence=lambda: bool(getattr(fm, 'face_locations', None)),
                    busy=lambda: (getattr(self.hand, 'arm_busy', False)
                                  or getattr(self.hand_mirror, 'active', False)),
                    min_width=float(getattr(hand_config, 'reach_min_width', 0.14)),
                    hold_s=float(getattr(hand_config, 'reach_hold_s', 0.9)))
                self.hand_offer.start()
                self.logger.info("✓ Hand offer watcher ready (hold an open hand out to shake)")
        except Exception as e:
            self.logger.error("✗ Hand offer init failed: %s", e)

        # --- 360° LiDAR (COIN-D6 on its own USB-serial module): newest turn on demand ---
        self.lidar = None
        try:
            from config.settings import hardware_config as _hw
            if getattr(_hw, 'lidar_enabled', False):
                from parts_used.coin_d6 import CoinD6
                self.lidar = CoinD6(_hw.lidar_serial, baud=_hw.lidar_baud,
                                    front_deg=_hw.lidar_front_deg)
                if self.lidar.start():
                    self.logger.info("✓ LiDAR reader started (%s)", _hw.lidar_serial)
        except Exception as e:
            self.logger.error("✗ LiDAR init failed: %s", e)
            self.lidar = None

        # --- RC toy chassis (parts_used/rc_toy.py) — no-op until rc_toy.connected ---
        self.rc_toy = None
        try:
            from parts_used.rc_toy import RCToy
            self.rc_toy = RCToy(rc_toy_config)
            self.rc_toy.start()
        except Exception as e:
            self.logger.error("✗ RC toy init failed: %s", e)

        # --- MQTT device hub (control switches/lights on RobotNet) ---
        self.mqtt = None
        try:
            import yaml as _yaml
            _mcfg = ((_yaml.safe_load(open(PROJECT_ROOT / "config" / "config.yaml"))
                      or {}).get("mqtt") or {})
            if _mcfg.get("enabled", True):
                from modules.smart_home.mqtt_devices import MqttDevices
                self.mqtt = MqttDevices(_mcfg.get("broker", "localhost"),
                                        _mcfg.get("port", 1883),
                                        _mcfg.get("devices", {}))
                self.logger.info("\u2713 MQTT device hub ready (%d device(s))",
                                 len(self.mqtt.devices))
        except Exception as _e:
            self.logger.warning("MQTT hub not started: %s", _e)

        # --- Tuya devices (LSPA8 plug etc.) via tinytuya local control ---
        self.tuya = None
        try:
            from modules.smart_home.tuya_devices import TuyaDevices
            self.tuya = TuyaDevices(str(PROJECT_ROOT / "devices.json"))
            if self.tuya.devices:
                self.logger.info("\u2713 Tuya devices ready (%d): %s",
                                 len(self.tuya.devices), self.tuya.list_devices())
        except Exception as _e:
            self.logger.warning("Tuya init failed: %s", _e)

        # --- Sensibo AC control (cloud API; needs SENSIBO_API_KEY in .env) ---
        self.sensibo = None
        try:
            from modules.smart_home.sensibo import Sensibo
            self.sensibo = Sensibo()
            if self.sensibo.enabled and self.sensibo.pods:
                self.logger.info("\u2713 Sensibo AC ready (%d unit(s)): %s",
                                 len(self.sensibo.pods), self.sensibo.list_units())
        except Exception as _e:
            self.logger.warning("Sensibo init failed: %s", _e)

        # --- Conversation session manager ---
        self.conversation = ConversationManager(self)
        self.logger.info("✓ Conversation manager ready")

        # --- Two-way Telegram chat (text Stella from your phone) ---
        self._remote_master = False
        try:
            from modules.comms.telegram_bridge import TelegramBridge
            self.telegram = TelegramBridge(self)
            if self.telegram.available:
                self.logger.info("✓ Telegram two-way chat ready")
            else:
                self.telegram = None
        except Exception as e:
            self.logger.error(f"Telegram bridge init failed: {e}")
            self.telegram = None
        
        # --- Web Dashboard (only when remote access is explicitly enabled) ---
        self.dashboard = None
        if security_config.remote_access_enabled:
            try:
                self.logger.info("Starting Web Dashboard...")
                self.dashboard = WebDashboard(
                    camera_manager=self.camera_manager,
                    brain=self.brain,
                    learning_db=self.learning_db,
                    robot_name=behavior_config.robot_name,
                    ai_engine=self.ai_engine,
                    lidar=lambda: getattr(self, 'lidar', None),   # the /lidar live view
                )
                self.dashboard.start()
                self.logger.info("✓ Web Dashboard at http://0.0.0.0:5000")
            except Exception as e:
                self.logger.error(f"✗ Failed to start Web Dashboard: {e}")
                self.dashboard = None
        else:
            self.logger.info(
                "Web Dashboard disabled (set security.remote_access_enabled: true to enable)"
            )
        
        self.logger.info(f"Initialized {len(self.modules)} modules")

        # --- Hardware watchdog: background self-healing for shifted device
        #     indices/ports (mics, ESP32 hand serial, HDMI audio card). ---
        self.watchdog = None
        try:
            from core.watchdog import HardwareWatchdog
            self.watchdog = HardwareWatchdog(self, interval=20.0)
            self.watchdog.start()
            self.logger.info("✓ Hardware watchdog started")
        except Exception as e:
            self.logger.error("✗ Hardware watchdog failed: %s", e)

        # Register event handlers
        self._register_event_handlers()
    
    def _register_event_handlers(self):
        """Register event handlers for inter-module communication"""
        
        # Face detection events
        self.brain.register_event_handler(
            'face_detected',
            self._handle_face_detected
        )
        
        # Object detection events
        self.brain.register_event_handler(
            'object_detected',
            self._handle_object_detected
        )
        
        # Wake word events
        self.brain.register_event_handler(
            'wake_word_detected',
            self._handle_wake_word
        )
        
        # Speech events
        self.brain.register_event_handler(
            'speech_recognized',
            self._handle_speech
        )
        
        self.brain.register_event_handler(
            'dialogue_idle',
            self._handle_dialogue_idle
        )
        
        self.brain.register_event_handler(
            'speech_complete',
            self._handle_speech_complete
        )
        
        self.brain.register_event_handler(
            'speech_listen_failed',
            self._handle_speech_listen_failed
        )
        
        # System events
        self.brain.register_event_handler(
            'battery_low',
            self._handle_battery_low
        )
        
        self.brain.register_event_handler(
            'emergency_stop',
            self._handle_emergency_stop
        )
        
        # Speak events — route to TTS
        self.brain.register_event_handler(
            'speak',
            self._handle_speak
        )
    
    def _note_unknown(self, now: float) -> int:
        """Windowed streak of unrecognised-face detections, shared by the guard and
        greet paths. The face module emits at most ONE 'unknown' event per 10 s,
        so the streak must survive that spacing: it resets only if the previous
        unknown was >35 s ago (three events ~10 s apart = a stranger who has
        really been standing there ~30 s; a one-frame phantom never gets there).
        A 4 s reset here could never reach 3 and silently disabled this path."""
        if now - getattr(self, '_unknown_last_time', 0.0) > 35.0:
            self._unknown_streak = 0
        self._unknown_last_time = now
        self._unknown_streak = getattr(self, '_unknown_streak', 0) + 1
        return self._unknown_streak

    def _not_live(self, face_data) -> bool:
        """True when the liveness monitor is active, liveness is required and
        this face has not proven live (no blink yet, or never — a photo).
        A photo of the master must not welcome him, disarm the guard or
        authenticate; a photo of a stranger must not start an enrolment."""
        if not face_data.get('liveness_active'):
            return False
        if not getattr(security_config, 'liveness_required', True):
            return False
        live = face_data.get('live')
        if live is True:
            return False
        now = time.time()
        if now - getattr(self, '_live_gate_logged', 0.0) > 30:
            self._live_gate_logged = now
            self.logger.info("%s seen but not confirmed live (%s) — holding welcome/guard/auth",
                             face_data.get('name', '?'),
                             'no blink yet' if live is None else 'never blinks: photo?')
        return True

    KNOWN_NEARBY_S = 30.0   # an "Unknown" this soon after a known face is that person turned away

    def _handle_face_detected(self, event: RobotEvent):
        """Handle face detection event"""
        face_data = event.data
        face_id = face_data.get('face_id')
        self.logger.debug(f"Face detected: {face_data.get('name', 'Unknown')}")

        # Any recognised face, blink-proven or not, resets the phantom-face streak
        # and marks someone known as present. On 2026-11-30 Moti's blink was slow
        # to confirm, this was skipped, and three "Unknown" sightings of him turned
        # sideways got him a stranger's handshake.
        if face_id and face_id != 'unknown':
            self._unknown_streak = 0
            self._last_known_face = time.time()

        # Authenticate if master
        if face_data.get('is_master'):
            if self._not_live(face_data):
                return
            now = time.time()
            gap = now - getattr(self, '_last_master_seen', 0.0)
            self._last_master_seen = now
            conv = getattr(self, 'conversation', None)
            busy = (conv is not None and conv.active) or \
                getattr(self.brain, '_suppress_greetings', False)
            # Auto-disarm ("welcome home") only when the master RETURNS after
            # being away (gap since last seen). Arming while standing in front of
            # the camera (gap small) must NOT instantly disarm.
            was_armed = getattr(self.brain, 'guard_mode', False)
            returning = gap > 60
            if was_armed and returning:
                self.brain.guard_mode = False
                who = face_data.get('name') or 'a master'
                self.logger.info("%s returned (gap=%.0fs) while armed — auto-disarming guard", who, gap)
                if getattr(self, 'notifier', None) and self.notifier.available:
                    threading.Thread(
                        target=self.notifier.send_message,
                        args=("✅ Welcome home — I recognised %s, guard disarmed." % who,),
                        daemon=True).start()
            # Wave + welcome only when you RE-appear (gap since last seen), never
            # every frame and never mid-conversation. Threaded: it may do a (slow)
            # cloud emotion read before deciding what to say.
            since_welcome = now - getattr(self, '_last_welcome', 0.0)
            if (gap > 90 and since_welcome > 240 and not busy
                    and not getattr(self.brain, 'sleeping', False)
                    and not getattr(self, '_greeting_inflight', False)):
                self._greeting_inflight = True
                self._last_welcome = now
                nm = face_data.get('name') or 'Moti'
                self.logger.info("on-sight welcome for %s (gap=%.0fs)", nm, gap)
                threading.Thread(target=self._welcome_master,
                                 kwargs={'name': nm, 'was_armed': was_armed and returning},
                                 daemon=True).start()
            elif was_armed and returning:
                self._announce("Welcome home. Guard mode is now off.")
            self.brain.emit_event(RobotEvent(
                type='user_authenticated',
                source='main',
                data={'user_id': face_data['face_id'], 'method': 'face'},
                priority=2
            ))
            return

        # GUARD MODE: an unrecognized face triggers a silent snapshot + phone
        # alert. Filter flicker/phantoms (e.g. a face in a painting): require the
        # unknown to persist a few detections, and skip if the master was just seen.
        if face_id == 'unknown' and getattr(self.brain, 'guard_mode', False):
            now = time.time()
            if now - getattr(self.brain, 'last_master_time', 0) < 20:
                return  # master is around — not an intruder
            if self._note_unknown(now) >= 3 and now - self._last_guard_alert > 30:
                threading.Thread(target=self._guard_alert,
                                 kwargs={"reason": "an unrecognized face"},
                                 daemon=True).start()
            return

        # Unknown person -> proactively start a conversation so we actually
        # LISTEN (command mic) to their name and enroll them. A passive spoken
        # prompt alone has no listener in this architecture.
        if face_id == 'unknown' and behavior_config.learn_new_faces:
            # A face that never blinks (photo, painting, screen saver) is not a
            # visitor to greet and enrol.
            if face_data.get('liveness_active') and face_data.get('live') is False:
                return
            conv = getattr(self, 'conversation', None)
            if conv is not None and not conv.active:
                now = time.time()
                if now - getattr(self, '_last_known_face', 0.0) < self.KNOWN_NEARBY_S:
                    return      # most likely the known person who was just here
                # Require the unknown to persist a few detections before waving +
                # greeting, so a phantom face (wall/painting) can't start a
                # "we haven't met" session with nobody there.
                if self._note_unknown(now) < 3:
                    return
                if now - getattr(self, '_last_unknown_session', 0) > 60:
                    self._last_unknown_session = now
                    # Offer the new person a handshake (arm) while she asks their name,
                    # then greet/enroll them; the shake itself follows once they have
                    # answered (~12 s). Without the arm: a plain finger wave.
                    if self.hand is not None and getattr(self.hand, 'available', False):
                        try:
                            if getattr(self.hand, 'offer_handshake', None) and self.hand.offer_handshake():
                                threading.Thread(target=self._finish_handshake, args=(conv,),
                                                 daemon=True, name="handshake").start()
                            else:
                                self.hand.wave()
                        except Exception:
                            pass
                    self.logger.info("Unknown face — offering a handshake + starting greet/enroll conversation")
                    conv.start_session()

    def _finish_handshake(self, conv, max_wait=12.0):
        """Shake the offered hand once the visitor has answered (their session ended)
        or after max_wait s, whichever comes first; the arm then goes home.
        Later (ArUco markers): wait until the camera sees their hand in hers."""
        t0 = time.time()
        time.sleep(4.0)                       # the pose + her question come first
        while time.time() - t0 < max_wait and getattr(conv, 'active', False):
            time.sleep(0.5)
        self.hand.shake_and_home()

    def _welcome_master(self, name="Moti", was_armed=False):
        """Wave + a spoken welcome when the master re-appears. If a cloud emotion
        read spots a strong mood (happy/sad/crying/tired/...), open a short
        proactive conversation tailored to it instead of the plain welcome."""
        try:
            if self.hand is not None and getattr(self.hand, 'available', False):
                try:
                    self.hand.wave()
                except Exception:
                    pass
            opener = self._emotion_opener(name)
            conv = getattr(self, 'conversation', None)
            self.brain._last_onsight_greet = time.time()
            if conv is not None and not conv.active:
                if not opener:
                    hello = (("Welcome home, %s — guard is off." % name)
                             if was_armed else ("Welcome back, %s." % name))
                    opener = "%s %s" % (hello, random.choice(conv.cfg.greet_offers))
                # She speaks the opener, then listens a few seconds for a command
                # without the wake word (silence ends it quietly).
                conv.start_session(opener=opener, on_sight=True)
            else:
                self._announce(("Welcome home, %s — guard is off." % name)
                               if was_armed else ("Welcome back, %s." % name))
        finally:
            self._greeting_inflight = False

    def _emotion_opener(self, name="Moti"):
        """One quick cloud VLM read of the person's facial expression, mapped to a
        mood-appropriate conversation opener. Returns None for a neutral face (or
        if the VLM is unavailable / was read recently) so she just gives the plain
        welcome. Rate-limited to protect the free VLM tier."""
        vlm = getattr(self, 'vlm', None)
        if not (vlm and getattr(vlm, 'available', False)):
            return None
        now = time.time()
        if now - getattr(self, '_last_emotion_read', 0.0) < 600:
            return None
        self._last_emotion_read = now
        try:
            ans = vlm.look("Look only at the person's face and describe their emotion "
                           "in ONE word: happy, sad, crying, angry, surprised, tired, "
                           "or neutral.")
        except Exception:
            ans = None
        if not ans:
            return None
        e = ans.strip().lower()
        self.logger.info("emotion read for %s: %r", name, ans)
        # (keywords, face emotion, spoken opener)
        table = [
            (("cry", "tears", "sob"), 'sad',
             "Hey %s, are you okay? It looks like you've been crying. "
             "I'm right here if you want to talk about it."),
            (("sad", "down", "unhapp", "upset"), 'sad',
             "You seem a little down, %s. Want to tell me what's going on?"),
            (("angr", "mad", "frustrat", "annoy"), 'alert',
             "You look a bit worked up, %s. What happened? Talk to me."),
            (("tired", "exhaust", "sleep"), 'thinking',
             "You look tired, %s. Long day? I can play something relaxing if you like."),
            (("happy", "smil", "joy", "excit", "glad"), 'happy',
             "You look happy today, %s! What's the good news?"),
            (("surpris", "shock"), 'curious',
             "You look surprised, %s! What's up?"),
        ]
        for keys, emo, line in table:
            if any(k in e for k in keys):
                self.face_emotion(emo)
                return line % name
        return None  # neutral / unrecognised -> plain welcome

    def _on_guard_motion(self, reason: str, frame=None):
        """Motion guard callback — alert about movement/a body (no face needed)."""
        threading.Thread(target=self._guard_alert,
                          kwargs={"reason": reason, "frame": frame},
                          daemon=True).start()

    def _guard_alert(self, reason: str = "an unrecognized person", frame=None):
        """Capture a snapshot and push a guard alert to the master's phone.

        Shared by the motion guard and the face path; one cooldown throttles
        both so a person moving in front of the camera can't spam alerts.
        """
        import time as _t
        now = _t.time()
        if now - self._last_guard_alert < 30:
            return
        self._last_guard_alert = now
        stamp = _t.strftime("%H:%M:%S")
        self.logger.warning("GUARD: %s detected at %s", reason, stamp)
        self.face_emotion('alert')
        if frame is None:
            cm = getattr(self, 'camera_manager', None)
            if cm is not None:
                try:
                    f = cm.get_latest_frame()
                    frame = getattr(f, 'image', f)
                except Exception:
                    frame = None
        caption = (f"⚠️ Guard: {reason} detected at {stamp}.\n"
                   f"Do you recognise this person? Reply YES or NO.")
        sent = False
        if getattr(self, 'notifier', None) and self.notifier.available:
            if frame is not None:
                sent = self.notifier.send_photo(frame, caption)
            if not sent:
                sent = self.notifier.send_message(caption)
        if sent:
            self._guard_pending = 'recognize'   # await the master's YES/NO on Telegram
            self._guard_pending_time = now
        else:
            self.logger.warning("GUARD alert not sent (Telegram not configured?)")

    def _guard_scream(self):
        """Sound a LOUD, aggressive alarm (master authorised it from the phone).

        Uses espeak-ng as a harsh shouting voice (not Stella's calm voice),
        amplified/distorted via sox and maxed on the output, repeated — meant to
        scare an intruder, not to sound polite.
        """
        import subprocess, tempfile, os
        self.logger.warning("GUARD: alarm authorised — SCREAMING")
        # stop music and push output volume to max where a control exists
        try:
            if getattr(self, 'music', None):
                self.music.stop()
        except Exception:
            pass
        for ctrl in ('Master', 'PCM', 'Speaker'):
            try:
                subprocess.run(['amixer', 'sset', ctrl, '100%'], capture_output=True, timeout=3)
            except Exception:
                pass
        tts = self.modules.get('tts')
        dev = getattr(tts, 'alsa_device', None) if tts else None
        phrases = ["THIEF! GET OUT NOW!",
                   "INTRUDER! LEAVE IMMEDIATELY!",
                   "GET AWAY, OR I AM CALLING THE POLICE!",
                   "GET OUT! GET OUT NOW!"]
        for i in range(5):
            text = phrases[i % len(phrases)]
            wav = loud = None
            try:
                wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
                # -a 200 max amplitude, fast, low/angry pitch
                subprocess.run(['espeak-ng', '-a', '200', '-s', '175', '-p', '15',
                                '-w', wav, text], capture_output=True, timeout=10)
                loud = wav + '.loud.wav'
                r = subprocess.run(['sox', wav, loud, 'gain', '-n', '-0.1', 'vol', '4.0'],
                                   capture_output=True, timeout=10)  # normalize + overdrive
                play = loud if (r.returncode == 0 and os.path.exists(loud)) else wav
                # Try the pinned device, then ALSA default, then plain — HDMI can
                # report a spurious "busy", so fall through until one plays.
                for d in (dev, 'default', None):
                    c = ['aplay', '-q'] + (['-D', d] if d else []) + [play]
                    if subprocess.run(c, capture_output=True, timeout=12).returncode == 0:
                        break
            except Exception as exc:
                self.logger.warning("scream failed: %s", exc)
                break
            finally:
                for f in (wav, loud):
                    if f:
                        try:
                            os.unlink(f)
                        except Exception:
                            pass
    
    def _handle_speak(self, event: RobotEvent):
        """Route speak events to the TTS module."""
        text = event.data.get('text', '') if event.data else ''
        if not text:
            return
        # Print the conversation to the console so it's visible even without a
        # speaker (e.g. on the monitor's text console or over SSH).
        print(f"\n{behavior_config.robot_name}: {text}\n", flush=True)
        tts = self.modules.get('tts')
        if tts and tts.running:
            tts.speak(text)
        else:
            self.logger.info(f"[SPEAK] {text}")
    
    def _handle_object_detected(self, event: RobotEvent):
        """Handle object detection event — log to learning DB."""
        data = event.data or {}
        objs = data.get('objects') or []
        if objs:
            self.logger.debug("Objects seen: %s",
                              data.get('summary') or [o.get('label') for o in objs])
        
        # No per-event DB writes (detection runs continuously); deliberate
        # object learning happens via the brain's explicit learning path.
    
    def _lips_moved_recently(self, seconds: float = 4.0, known_only: bool = False) -> bool:
        """True if a face in view moved its lips in the last few seconds, i.e.
        the wake word came from a person in front of her, not the TV. True when
        the check can't run (no camera / FaceMesh) or is switched off. While
        she rests from heat the lip tracking is paused: a face in view will do.
        known_only (a wake phrase with a stretched "hey"): only a recognised face
        that is not a 'photo' counts, and never without the check."""
        self._wake_speaker = None
        if not getattr(behavior_config, 'speech_needs_lips', True):
            return True
        face = self.modules.get('face_recognition')
        if face is not None and getattr(self, 'resting', False):
            return not known_only and face.faces_seen_within(seconds)
        if face is None or not face.lips_available():
            return not known_only
        now = time.time()
        who = face.who_spoke(now - seconds, now, behavior_config.lip_activity_min)
        self._wake_speaker = who                 # the session opens as this person
        if who is not None and known_only and (who['id'] == 'unknown' or who['live'] is False):
            self.logger.info("Lips moved on %s (live=%s): a stretched 'hey' needs a known, "
                             "not-photo face", who['name'], who['live'])
            return False
        if who is not None:
            self.logger.info("Wake word from %s (lips %.3f)", who['name'], who['activity'])
        return who is not None

    def _handle_wake_word(self, event: RobotEvent):
        """Handle wake word detection — start a multi-turn conversation session."""
        if getattr(self, 'conversation', None) and self.conversation.active:
            return  # already conversing
        long_word = bool(event.data.get('long_word'))
        if not self._lips_moved_recently(known_only=long_word):
            if getattr(self, 'resting', False):
                why = "resting from heat and nobody in view"
            elif long_word:
                why = "a stretched 'hey' needs a known face moving its lips"
            else:
                why = "no face in view moved its lips"
            self.logger.info("Wake word ignored — %s", why)
            return
        brain = getattr(self, 'brain', None)
        if brain is not None and getattr(brain, 'sleeping', False):
            import random
            wake_lines = [
                "Woww, that was a good sleep! I'm back.",
                "Mmm, I'm awake! What did I miss?",
                "Oh! You called me. Feeling refreshed and ready.",
                "Yawn... okay, I'm wide awake now. How can I help?",
                "That nap was lovely. I'm all yours.",
                "Rise and shine for me! I'm up and listening.",
            ]
            brain.sleeping = False
            self.logger.info("Wake word — waking from sleep")
            self.conversation.start_session(opener=random.choice(wake_lines),
                                            speaker=getattr(self, '_wake_speaker', None))
            return
        self.logger.info("Wake word detected — starting conversation session")
        # The ConversationManager pauses the wake mic, greets, and runs the
        # command-mic dialogue loop until the conversation ends.
        self.conversation.start_session(speaker=getattr(self, '_wake_speaker', None))
    
    def _handle_speech(self, event: RobotEvent):
        """Handle recognized speech"""
        text = event.data.get('text', '')
        self.logger.info(f"Speech recognized: {text}")
        print(f"\nYou: {text}", flush=True)

        # Process in brain
        self.brain.speech_received(text)
        
    def _handle_dialogue_idle(self, event: RobotEvent):
        """Resume wake-word listening once the brain returns to IDLE."""
        self.logger.debug("Dialogue cycle finished; resuming wake-word listener")
        self._resume_wake_word_listener()

    def _handle_speech_complete(self, event: RobotEvent):
        """Log text-to-speech completions for easier debugging."""
        utterance = event.data.get('text') if event.data else None
        self.logger.debug(f"Text-to-speech finished: {utterance}")
        self._resume_wake_word_listener()

    def _handle_speech_listen_failed(self, event: RobotEvent):
        """Recover keyword listening when a speech capture session fails."""
        reason = event.data.get('reason', 'unknown') if event.data else 'unknown'
        self.logger.warning(f"Speech capture failed ({reason}); resuming wake-word listener")
        self._resume_wake_word_listener()

    def _handle_battery_low(self, event: RobotEvent):
        """Handle low battery warning"""
        self.logger.warning("Low battery warning received")
        
        # Could trigger charging behavior
    
    def _handle_emergency_stop(self, event: RobotEvent):
        """Handle emergency stop"""
        self.logger.critical("EMERGENCY STOP TRIGGERED!")
        
        # Stop all modules immediately
        self.emergency_shutdown()

    def _pause_wake_word_listener(self, reason: str = "manual"):
        """Pause the wake-word listener to avoid crosstalk with active dialogue."""
        if self.keyword_listener_paused:
            return
        wake_module = self.modules.get('wake_word')
        if not wake_module:
            return
        try:
            ok = wake_module.pause_listening(reason=reason)
            self.keyword_listener_paused = True
            if ok is False:
                # Wake stream wedged: do NOT open the command mic; let the watchdog escalate.
                self._audio_wedged_at = time.monotonic()
                return False
            self._audio_wedged_at = 0.0
            return True
        except Exception as exc:
            self.logger.error(f"Failed to pause wake-word listener: {exc}")
        return True
    
    def _resume_wake_word_listener(self):
        """Resume passive wake-word listening once dialogue concludes."""
        # While a conversation is active, ONLY the ConversationManager may
        # resume the wake mic (at the very end). Stray resumes from TTS
        # 'speech_complete' events during the session would reopen the wake mic
        # and fight the command mic.
        if getattr(self, 'conversation', None) and self.conversation.active:
            return
        if not self.keyword_listener_paused:
            return
        wake_module = self.modules.get('wake_word')
        if not wake_module:
            self.keyword_listener_paused = False
            return
        try:
            wake_module.resume_listening()
            self.keyword_listener_paused = False
        except Exception as exc:
            self.logger.error(f"Failed to resume wake-word listener: {exc}")
    
    def _check_two_mic_invariant(self):
        """Wake and command mics must resolve to DIFFERENT physical devices."""
        from parts_used.audio_devices import same_device, hw_card_of
        wk = self.modules.get('wake_word')
        sp = self.modules.get('speech_recognition')
        w = getattr(wk, 'device_index', None) if wk else None
        c = getattr(sp, 'device_index', None) if sp else None
        self.logger.info("Mic map: wake -> device %s (hw:%s), command -> device %s (hw:%s)",
                         w, hw_card_of(w), c, hw_card_of(c))
        if w is None or c is None:
            self.logger.error("A configured mic is UNRESOLVED (wake=%s, command=%s) — it will not open "
                              "'default'; check the by-id names in config.yaml", w, c)
            return
        if same_device(w, c):
            self.logger.error("wake and command mics resolve to the SAME device (%s) — single-mic "
                              "handoff is unsupported (bug_055). Refusing to start.", w)
            raise SystemExit(3)

    def _boost_input_gains(self):
        """Raise USB microphone capture gain to a usable level.

        USB mics often power up at 0% capture, which makes speech recognition
        return empty transcripts. We set the capture controls to max on the USB
        input cards (best-effort — ignored if the control doesn't exist). Runs
        every startup so it survives reboots without needing 'alsactl store'.
        """
        import glob, subprocess
        from pathlib import Path as _P
        done = []
        for cdir in sorted(glob.glob("/proc/asound/card[0-9]*")):
            n = cdir.rsplit("card", 1)[-1]
            if not glob.glob(f"/dev/snd/pcmC{n}D*c"):
                continue                      # playback-only card (HDMI)
            try:
                cid = _P(cdir, "id").read_text().strip()
            except OSError:
                continue
            ok = False
            for ctrl in ("Mic", "Capture"):
                try:
                    r = subprocess.run(["amixer", "-D", f"hw:CARD={cid}", "sset", ctrl, "100%", "cap"],
                                       capture_output=True, timeout=5)
                    ok = ok or r.returncode == 0
                except Exception:
                    pass
            done.append(f"{cid}:{'ok' if ok else 'no-control'}")
        self.logger.info("Microphone capture gains set to max by card id: %s", ", ".join(done) or "none")

    def start_modules(self):
        """Start all initialized modules"""
        self.logger.info("Starting modules...")

        # Ensure USB mics are at usable capture gain (fixes empty transcripts).
        self._boost_input_gains()
        # Two mics, two devices (architecture §4, bug_055): refuse a single-mic layout.
        self._check_two_mic_invariant()

        # Start vision modules (they subscribe to shared camera)
        if 'face_recognition' in self.modules:
            try:
                self.modules['face_recognition'].start()
                self.logger.info("✓ Face Recognition started")
            except Exception as e:
                self.logger.error(f"✗ Failed to start Face Recognition: {e}")
        
        if 'object_detection' in self.modules:
            try:
                self.modules['object_detection'].start()
                self.logger.info("✓ Object Detection started")
            except Exception as e:
                self.logger.error(f"✗ Failed to start Object Detection: {e}")
        
        if 'wake_word' in self.modules:
            try:
                self.modules['wake_word'].start()
                self.logger.info("✓ Wake Word Detection started")
            except Exception as e:
                self.logger.error(f"✗ Failed to start Wake Word Detection: {e}")
        
        if 'speech_recognition' in self.modules:
            try:
                self.modules['speech_recognition'].start()
                self.logger.info("✓ Speech Recognition service started")
            except Exception as e:
                self.logger.error(f"✗ Failed to start Speech Recognition: {e}")
        
        if 'tts' in self.modules:
            try:
                self.modules['tts'].start()
                self.logger.info("✓ Text-to-Speech engine started")
            except Exception as e:
                self.logger.error(f"✗ Failed to start Text-to-Speech: {e}")
        
        # Microcontroller bridge is already connected in initialize_modules().

        # Start robot brain
        self.brain.start()
        self.logger.info("✓ Robot Brain started")

        # Reminders announcer + internet watchdog + Telegram chat.
        try:
            self.reminders.start()
        except Exception as e:
            self.logger.error(f"reminders start failed: {e}")
        if getattr(self, 'telegram', None):
            try:
                self.telegram.start()
            except Exception as e:
                self.logger.error(f"telegram start failed: {e}")
        threading.Thread(target=self._network_monitor_loop, daemon=True).start()
        self._start_heat_watchdog()

        self.logger.info("All modules started")

    # ---- heat watchdog (parts_used/pi_thermal.py) ---------------------------
    def _start_heat_watchdog(self):
        """Too hot even with the fan at full speed -> she rests: Telegram + a
        spoken notice, and the camera work that heats the CPU pauses until she
        has cooled down. Hearing, talking, faces and the guard keep running."""
        self.resting = False
        self._rest_paused = []          # (what, how to restart it)
        self.thermal = None
        if not getattr(system_config, 'heat_watchdog', True):
            return
        try:
            from parts_used.pi_thermal import ThermalWatchdog
            self.thermal = ThermalWatchdog(
                on_rest=self._heat_rest, on_resume=self._heat_resume, on_fan_fault=self._fan_fault,
                log_c=system_config.heat_log_c, rest_c=system_config.heat_rest_c,
                rest_after_s=system_config.heat_rest_after_s, resume_c=system_config.heat_resume_c,
                resume_after_s=system_config.heat_resume_after_s,
                fan_fault_after_s=system_config.fan_fault_after_s,
                logger=logging.getLogger("Heat"))
            if not self.thermal.start():
                self.thermal = None
        except Exception as e:
            self.logger.error("✗ Heat watchdog failed to start: %s", e)
            self.thermal = None

    def _notify(self, text: str):
        """Telegram message to the master, without blocking the caller."""
        if getattr(self, 'notifier', None) and self.notifier.available:
            threading.Thread(target=self.notifier.send_message, args=(text,), daemon=True).start()

    def _heat_rest(self, temp: float):
        paused = []
        face = self.modules.get('face_recognition')
        if face is not None and face.lips_available():
            face.liveness.stop()
            paused.append(("lip and blink tracking", face.liveness.start))
        od = self.modules.get('object_detection')
        if od is not None and getattr(od, '_running', False):
            od.stop()
            paused.append(("object detection", od.start))
        ho = getattr(self, 'hand_offer', None)
        if ho is not None and getattr(ho, '_running', False):
            ho.stop()
            paused.append(("handshake watching", ho.start))
        hm = getattr(self, 'hand_mirror', None)
        if hm is not None and getattr(hm, 'active', False):
            hm.set_active(False)        # a one-off "copy my hand": not restarted
            paused.append(("copying your hand", None))
        self._rest_paused = paused
        self.resting = True
        what = ", ".join(w for w, _ in paused) or "nothing was running"
        self.logger.warning("HEAT REST at %.1f °C — paused: %s", temp, what)
        self._notify("🔥 My circuits are overheating (%.0f °C) even with my fan at full speed. "
                     "I need to rest for a while, so I've paused my camera work (%s) until I cool "
                     "down. I can still hear you, talk, see faces and guard the house." % (temp, what))
        self._announce("My circuits are overheating. I need to rest for a while.")

    def _heat_resume(self, temp: float):
        self.resting = False
        for what, restart in self._rest_paused:
            if restart is None:
                continue
            try:
                restart()
            except Exception as e:
                self.logger.error("could not restart %s after the heat rest: %s", what, e)
        self._rest_paused = []
        self.logger.info("HEAT REST over at %.1f °C — camera work restarted", temp)
        self._notify("✅ I've cooled down (%.0f °C). Back to work." % temp)
        self._announce("I've cooled down. Back to work.")

    def _fan_fault(self, temp: float, state: int):
        self._notify("⚠️ My cooling fan has stopped: I'm at %.0f °C and it should be running, "
                     "but it reads 0 rpm. Please check it." % temp)
        self._announce("My cooling fan has stopped. Please check it.")

    # ---- screen-face helpers (safe no-ops if no face is connected) --------
    def face_emotion(self, value, intensity=1.0):
        f = getattr(self, 'face', None)
        if f:
            try:
                f.set_emotion(value, intensity)
            except Exception:
                pass

    def face_speak(self, on):
        eyes = getattr(self, 'eyes', None)
        if on and eyes is not None:
            try:
                eyes.blink()   # the LCD eyes blink as she starts to speak
            except Exception:
                pass
        f = getattr(self, 'face', None)
        if f:
            try:
                f.speak_start() if on else f.speak_end()
            except Exception:
                pass

    def _announce(self, msg: str):
        """Speak a proactive message (reminders, alerts) out loud + to console."""
        print(f"\n{behavior_config.robot_name}: {msg}\n", flush=True)
        tts = self.modules.get('tts')
        if tts and getattr(tts, 'running', False):
            try:
                # move the mouth for ~the spoken duration (tts.speak is async, so
                # estimate from word count and close the mouth on a timer).
                self.face_speak(True)
                dur = max(1.0, len(str(msg).split()) * 0.38)
                threading.Timer(dur, lambda: self.face_speak(False)).start()
                tts.speak(msg)
            except Exception:
                self.face_speak(False)

    def _start_gaze_feed(self):
        """Stream the primary detected face's centre to the screen face (while it
        is shown) AND to the LCD eyes (whenever the board is connected) so her
        eyes follow you. Reads the face module's locations (frame pixels) ~7x/sec.
        Fully guarded — never fatal. Idempotent."""
        if getattr(self, '_gaze_feed_started', False):
            return
        self._gaze_feed_started = True
        import threading as _th
        import time as _t
        MIRROR_X = True  # camera faces the person: a face on the image's left is on her right

        def loop():
            fm = self.modules.get('face_recognition')
            missing = 0
            while getattr(self, 'running', True):
                try:
                    f = getattr(self, 'face', None)
                    f_on = f is not None and getattr(f, 'showing', False)
                    eyes = getattr(self, 'eyes', None)
                    if fm is not None and (f_on or eyes is not None):
                        locs = list(getattr(fm, 'face_locations', []) or [])
                        if locs:
                            missing = 0
                            x, y, w, h = max(locs, key=lambda b: b[2] * b[3])
                            fr = self.camera_manager.get_latest_frame()
                            img = getattr(fr, 'image', fr)
                            fh, fw = img.shape[:2]
                            nx = (x + w / 2.0) / max(1, fw)
                            ny = (y + h / 2.0) / max(1, fh)
                            gx = ((1.0 - nx) if MIRROR_X else nx) * 2.0 - 1.0
                            gy = (ny * 2.0 - 1.0) * 0.7
                            gx, gy = max(-1, min(1, gx)), max(-1, min(1, gy))
                            if f_on:
                                f.look_at(gx, gy)
                            if eyes is not None:
                                eyes.look_at_norm(gx, gy)
                        else:
                            missing += 1
                            if missing == 3:        # no one there -> idle drift
                                if f_on:
                                    f.gaze_mode('idle')
                                if eyes is not None:
                                    eyes.idle()
                except Exception:
                    pass
                _t.sleep(0.15)

        _th.Thread(target=loop, name="gaze_feed", daemon=True).start()
        self.logger.info("✓ Gaze feed started (screen face + LCD eyes follow the primary face)")

    OFFLINE_ANNOUNCE_S = 30.0   # say "I've lost my internet" only after this long offline

    def _network_monitor_loop(self):
        """Announce (once) when the internet connection is lost, and tell the
        user how to connect her to another network (WiFi QR code)."""
        try:
            from parts_used import wifi_adapter as wifi
        except Exception:
            return
        # Start from REALITY: booting offline is a state, not a 'loss' to announce.
        was_online = wifi.is_online()
        # The "booted offline" notice is for a boot without internet only; a later
        # loss gets its own message (both used to fire, seconds apart).
        announced_offline_boot = was_online
        if not was_online:
            self.logger.info("Network monitor: starting OFFLINE — will announce offline mode once")
        last_said = 0.0
        misses = 0
        first_miss = None       # when the current outage started
        said_offline = False    # an offline message was spoken for this outage
        while self.running:
            online = wifi.is_online()
            if online:
                first_miss = None
            elif first_miss is None:
                first_miss = time.time()
            # Tell the AI engine so it skips cloud providers while offline.
            eng = getattr(self, 'ai_engine', None)
            if eng is not None:
                try:
                    eng.online = bool(online)
                except Exception:
                    pass
            misses = 0 if online else (misses + 1)
            conv = getattr(self, 'conversation', None)
            busy = bool(conv and conv.active)
            # Booted with NO internet: tell Moti once (spoken — Telegram can't reach
            # him offline), so silence is never mistaken for "all fine".
            if (not announced_offline_boot) and (not was_online) and (not online) and misses >= 2:
                announced_offline_boot = True
                last_said = time.time()
                if not busy:
                    said_offline = True
                    self._announce("Heads up — I do not have an internet connection right now, "
                                   "so I am running in offline mode. I can still talk, listen and "
                                   "recognise you. To connect me, wake me up, ask me to connect "
                                   "to the network, and show me its Wi-Fi QR code.")
            # Debounce: ~2 consecutive misses => really offline (avoids a blip).
            if was_online and misses >= 2:
                was_online = False
                self.logger.warning("Internet connection LOST")
            # Speak only when it lasts: on 2026-11-28 an 8 s blip got the whole
            # message. (Cloud services are skipped from the first miss above.)
            if (not was_online and not said_offline and first_miss is not None
                    and time.time() - first_miss >= self.OFFLINE_ANNOUNCE_S
                    and not busy and time.time() - last_said > 1800):
                last_said = time.time()
                said_offline = True
                # (never say the wake phrase here: her own voice would wake her)
                self._announce("I've lost my internet connection. To connect me to "
                               "another network, wake me up, ask me to connect to the "
                               "network, and show me its Wi-Fi QR code.")
            elif (not was_online) and online:
                was_online = True
                self.logger.info("Internet connection RESTORED")
                if said_offline and not busy:
                    last_said = time.time()
                    self._announce("My internet connection is back.")
                said_offline = False
            time.sleep(8)
    
    def start_performance_monitor(self):
        """Start performance monitoring thread"""
        def monitor():
            while self.running:
                try:
                    # Get system stats
                    cpu_percent = psutil.cpu_percent(interval=1)
                    memory_percent = psutil.virtual_memory().percent
                    
                    # Get process stats
                    process = psutil.Process()
                    process_cpu = process.cpu_percent()
                    process_memory = process.memory_info().rss / 1024 / 1024  # MB
                    
                    # Update brain health status
                    self.brain.health_status.update({
                        'cpu_usage': cpu_percent,
                        'memory_usage': memory_percent,
                        'process_cpu': process_cpu,
                        'process_memory_mb': process_memory
                    })
                    
                    # Log if high usage
                    if cpu_percent > 80:
                        self.logger.warning(f"High CPU usage: {cpu_percent}%")
                    if memory_percent > 80:
                        self.logger.warning(f"High memory usage: {memory_percent}%")
                    
                    # Check temperature (Raspberry Pi specific)
                    try:
                        temp_file = Path("/sys/class/thermal/thermal_zone0/temp")
                        if temp_file.exists():
                            temp = int(temp_file.read_text()) / 1000
                            self.brain.health_status['temperature'] = temp
                            
                            if temp > 85:
                                self.logger.warning(f"High temperature: {temp}°C")
                    except:
                        pass
                    
                    # Sleep before next check
                    time.sleep(system_config.health_check_interval)
                    
                except Exception as e:
                    self.logger.error(f"Performance monitor error: {e}")
                    time.sleep(5)
        
        self.performance_monitor = threading.Thread(target=monitor, daemon=True)
        self.performance_monitor.start()
        self.logger.info("Performance monitor started")
    
    def run(self):
        """Main run loop"""
        self.running = True
        
        self.logger.info("=" * 60)
        self.logger.info(f"   {behavior_config.robot_name} is now ONLINE!")
        self.logger.info("=" * 60)
        
        # Start performance monitoring
        self.start_performance_monitor()
        
        # Main loop
        try:
            while self.running:
                # Check for shutdown signal
                if self.shutdown_event.is_set():
                    break
                
                # Get robot status
                status = self.brain.get_status()
                
                # Log status periodically
                if int(time.time()) % 30 == 0:  # Every 30 seconds
                    self.logger.debug(f"Status: {status['state']}, "
                                    f"User: {status.get('current_user', 'None')}, "
                                    f"Uptime: {status['uptime']:.1f}s")
                
                # Check error threshold
                if self.error_count > self.max_errors:
                    self.logger.error("Maximum error count exceeded, shutting down")
                    break
                
                # Small delay to prevent CPU spinning
                time.sleep(0.1)
        
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received")
        except Exception as e:
            self.logger.critical(f"Critical error in main loop: {e}")
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Graceful shutdown"""
        self.logger.info("Initiating shutdown sequence...")
        
        self.running = False
        
        # Stop brain
        self.brain.stop()
        
        # Stop all modules
        for name, module in self.modules.items():
            try:
                if hasattr(module, 'stop'):
                    module.stop()
                    self.logger.info(f"✓ {name} stopped")
            except Exception as e:
                self.logger.error(f"✗ Error stopping {name}: {e}")
        
        # Stop web dashboard
        if getattr(self, 'dashboard', None):
            try:
                self.dashboard.stop()
                self.logger.info("✓ Web Dashboard stopped")
            except Exception as e:
                self.logger.error(f"✗ Error stopping Dashboard: {e}")
        
        if getattr(self, 'lidar', None):
            try:
                self.lidar.stop()
                self.logger.info("✓ LiDAR stopped")
            except Exception as e:
                self.logger.error("✗ Error stopping LiDAR: %s", e)

        # Stop shared hardware managers
        try:
            self.camera_manager.stop()
            self.logger.info("✓ Camera Manager stopped")
        except Exception as e:
            self.logger.error(f"✗ Error stopping Camera Manager: {e}")
        
        try:
            self.logger.info("✓ Audio Manager released")
        except Exception as e:
            self.logger.error(f"✗ Error releasing Audio Manager: {e}")
        
        # Close learning DB
        try:
            self.learning_db.close()
            self.logger.info("✓ Learning DB closed")
        except Exception as e:
            self.logger.error(f"✗ Error closing Learning DB: {e}")
        
        # Save final state
        self._save_state()
        
        # Calculate runtime
        runtime = time.time() - self.start_time
        hours = int(runtime // 3600)
        minutes = int((runtime % 3600) // 60)
        seconds = int(runtime % 60)
        
        self.logger.info("=" * 60)
        self.logger.info(f"   {behavior_config.robot_name} SHUTDOWN COMPLETE")
        self.logger.info(f"   Runtime: {hours:02d}:{minutes:02d}:{seconds:02d}")
        self.logger.info("=" * 60)
    
    def emergency_shutdown(self):
        """Emergency shutdown - stop everything immediately"""
        self.logger.critical("EMERGENCY SHUTDOWN INITIATED")
        
        self.running = False
        self.shutdown_event.set()
        
        # Force stop all modules
        for name, module in self.modules.items():
            try:
                if hasattr(module, 'emergency_stop'):
                    module.emergency_stop()
                elif hasattr(module, 'stop'):
                    module.stop()
            except:
                pass  # Ignore errors during emergency shutdown
    
    def _save_state(self):
        """Save current state to file"""
        state = {
            'shutdown_time': time.time(),
            'runtime': time.time() - self.start_time,
            'brain_status': self.brain.get_status(),
            'error_count': self.error_count,
            'modules': list(self.modules.keys())
        }
        
        try:
            state_file = PROJECT_ROOT / "data" / "last_state.json"
            with open(state_file, 'w') as f:
                json.dump(state, f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save state: {e}")


def signal_handler(signum, frame):
    """Handle system signals"""
    print("\nShutdown signal received")
    sys.exit(0)


def main():
    """Main entry point"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='AI Robot System')
    parser.add_argument(
        '--config',
        help='Path to configuration file',
        type=str,
        default=None
    )
    parser.add_argument(
        '--debug',
        help='Enable debug mode',
        action='store_true'
    )
    
    args = parser.parse_args()
    
    # Set debug mode
    if args.debug:
        system_config.debug_mode = True
        system_config.log_level = 'DEBUG'
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Create and run robot
    robot = None
    
    try:
        # Initialize robot
        robot = AIRobot(config_file=args.config)
        
        # Initialize, start, run
        robot.initialize_modules()
        robot.start_modules()
        robot.run()
    
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    finally:
        if robot:
            robot.shutdown()


if __name__ == "__main__":
    main()