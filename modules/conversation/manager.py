"""Conversation session manager.

Owns a full spoken conversation from wake word to farewell, with strict
single-microphone ownership so the wake mic and the command mic never run at
the same time:

    wake word  ->  pause wake mic
               ->  greet ("How can I help you, Moti?")
               ->  CONVERSE loop (command mic only):
                     listen one sentence (silence-detected) -> think -> speak
               ->  after `idle_timeout` s of silence: "Can I do anything else?"
               ->  no / negative reply: "See you later!"  ->  resume wake mic

All timings and phrases come from config/config.yaml -> conversation.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Optional

from config.settings import (conversation_config, behavior_config, security_config,
                             hand_config)


class ConversationManager:
    def __init__(self, robot):
        self.robot = robot                 # the AIRobot instance (has modules, brain, ai_engine)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.cfg = conversation_config
        self._active = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._register_agent_tools()

    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active

    def start_session(self, opener: str = None, on_sight: bool = False, speaker: dict = None):
        """Begin a conversation (wake word, or a proactive on-sight greeting).

        opener: if given, Stella speaks this line instead of the generic
        greeting -- used for emotion-aware openers ("You look happy, what's up?").
        on_sight: an on-sight welcome -- she listens only `greet_listen` seconds
        for a reply (no wake word needed) and ends quietly if nobody answers.
        speaker: the face whose lips said the wake word (who_spoke), if known.
        """
        if self._active:
            return
        self._active = True
        self._opener = opener
        self._on_sight = on_sight
        self._wake_speaker = speaker
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="conversation", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------------
    def _speak(self, text: str):
        """Speak and wait, so we never record our own voice."""
        try:
            self.robot._conv_activity = time.monotonic()
        except Exception:
            pass
        if not text:
            return
        print(f"\n{behavior_config.robot_name}: {text}\n", flush=True)
        self.logger.info("SAY: %s", text)   # goes to stella.log for debugging
        self._dashboard_log(f"{behavior_config.robot_name}: {text}")
        tts = self.robot.modules.get('tts')
        if tts and getattr(tts, 'running', False):
            t_call = time.time()
            try:
                self._face_speak(True)   # move the mouth while she talks
                # Prefer the reliable inline path; fall back to queued speak.
                if hasattr(tts, 'speak_blocking'):
                    ok = tts.speak_blocking(text)
                    if not ok:
                        self.logger.warning("TTS did not play this reply")
                else:
                    tts.speak(text, wait=True)
            except Exception as exc:
                self.logger.warning("speak failed: %s", exc)
            finally:
                self._face_speak(False)
            self._log_turn_timing(t_call, tts)

    def _log_turn_timing(self, t_call: float, tts):
        """One line per answer: where the seconds went between the end of the
        person's sentence and her voice (answers felt slow, 2026-11-28)."""
        turn, self._turn = getattr(self, '_turn', None), None
        start = getattr(tts, 'last_voice_start', None)
        if not turn or not turn.get('end') or not start or start < t_call:
            return
        st = turn.get('stt') or {}
        synth = getattr(tts, 'last_synth', ('?', 0.0))
        self.logger.info("TIMING: her voice %.1f s after you stopped = end-of-speech wait %.1f + "
                         "speech-to-text %.1f (%s) + answer %.1f + voice %.1f (%s)",
                         start - turn['end'], st.get('end_wait', 0.0), st.get('stt_s', 0.0),
                         st.get('stt'), t_call - turn['heard'], start - t_call, synth[0])

    def _face_speak(self, on):
        fn = getattr(self.robot, 'face_speak', None)
        if fn:
            try:
                fn(on)
            except Exception:
                pass

    def _face_emotion(self, value, intensity=1.0):
        fn = getattr(self.robot, 'face_emotion', None)
        if fn:
            try:
                fn(value, intensity)
            except Exception:
                pass

    def _dashboard_log(self, msg: str):
        dash = getattr(self.robot, 'dashboard', None)
        if dash:
            try:
                dash.add_log(msg)
            except Exception:
                pass

    def _name_suffix(self) -> str:
        name = getattr(self.robot.brain, 'current_user_name', None)
        return f", {name}" if name else ""

    # ------------------------------------------------------------------
    def _run(self):
        brain = self.robot.brain
        speech = self.robot.modules.get('speech_recognition')
        cfg = self.cfg

        if speech is None:
            self._active = False
            return
        # No command mic -> do NOT run a spoken session: she would monologue the
        # greeting -> "anything else?" -> farewell to nobody. End quietly.
        if hasattr(speech, 'mic_available') and not speech.mic_available():
            self.logger.warning("No command mic available — not starting a spoken session")
            self._active = False
            return

        # Fresh short-term memory per conversation, so a previous chat's topic
        # ("going out", "Tokyo") can't bleed into this one and confuse replies.
        # (Long-term per-user memory in the learning DB is unaffected.)
        engine = getattr(self.robot, 'ai_engine', None)
        if engine is not None:
            try:
                engine.clear_history()
            except Exception:
                pass

        # Duck any playing music so the user can be heard over it.
        mp = getattr(self.robot, 'music', None)
        if mp is not None:
            try:
                mp.duck()
            except Exception:
                pass

        # Take the wake mic offline for the whole session, and stop the passive
        # face-detection greeting from talking over us.
        brain._suppress_greetings = True
        try:
            self.robot._conv_active = True
            self.robot._conv_activity = time.monotonic()
        except Exception:
            pass
        try:
            if self.robot._pause_wake_word_listener(reason="conversation") is False:
                # Wake stream wedged: never open the command mic on top of it (bug_055).
                self.logger.error("Wake mic did not release — ending session without capture")
                return
        except Exception:
            pass

        try:
            self._face_emotion("listening")   # attentive look while chatting
            # Verify WHO we're talking to first (face must be seen recently),
            # so we greet correctly and save memory to the right person.
            self._resolve_identity()

            # Unknown visitor -> ask their name and enroll a face. Only when an
            # UNRECOGNISED face was actually seen moments ago: a wake-word session
            # while the master is merely out of frame / too far to match must not
            # turn into "we haven't met" (that asked phantom names after the
            # camera change). Nobody unknown in view -> plain greeting below.
            if (not getattr(brain, 'authenticated', False) and behavior_config.learn_new_faces
                    and self._unknown_face_recent()):
                self._speak(behavior_config.unknown_person_response)
                answer = speech.capture_utterance(cfg.idle_timeout, cfg.end_silence, cfg.max_utterance)
                if answer:
                    self._enroll_name(answer)

            # Greeting. An emotion-aware opener (set by the on-sight welcome)
            # wins. Otherwise the generic greeting -- but SKIP it if she just
            # welcomed this person on sight seconds ago, so she never greets by
            # name twice in a row. (No wave here; the wave happens on sight.)
            opener = getattr(self, "_opener", None)
            self._opener = None
            # On-sight welcome: wait only a short while for the first reply, then
            # end quietly (no "anything else?" / goodbye to someone walking past).
            first_wait = cfg.greet_listen if getattr(self, "_on_sight", False) else None
            self._on_sight = False
            recent_onsight = time.time() - getattr(brain, "_last_onsight_greet", 0.0) < 45
            if opener:
                self._speak(opener)
            elif not recent_onsight:
                self._speak(cfg.greeting.format(name=self._name_suffix()))
            else:
                # Welcomed moments ago: a short answer instead of a second greeting.
                # Silence here left Moti not knowing she was listening (2026-11-30).
                self._speak("Yes%s?" % self._name_suffix())

            wrapped = False
            while self.robot.running and not self._stop.is_set():
                text = speech.capture_utterance(first_wait or cfg.idle_timeout,
                                                cfg.end_silence, cfg.max_utterance)
                if text:
                    text = self._from_visible_speaker(text, speech)

                if not text and hasattr(speech, 'mic_available') and not speech.mic_available():
                    self.logger.error("Command mic lost mid-conversation — ending quietly")
                    break
                if not text and first_wait:
                    self.logger.info("No reply within %.0f s of the greeting — ending quietly", first_wait)
                    break
                first_wait = None   # answered: from here on a normal conversation
                if not text:
                    # Silence. First time -> wrap-up prompt; second time -> leave.
                    if not wrapped:
                        self._speak(cfg.wrap_up_prompt.format(name=self._name_suffix()))
                        wrapped = True
                        continue
                    self._farewell()
                    break

                print(f"\nYou: {text}", flush=True)
                self.logger.info("HEARD: %s", text)   # goes to stella.log
                win = getattr(speech, 'last_window', None)
                self._turn = {'end': win[1] if win else None, 'heard': time.time(),
                              'stt': getattr(speech, 'last_timing', None)}
                try:
                    self.robot._conv_activity = time.monotonic()
                except Exception:
                    pass
                self._dashboard_log(f"You: {text}")
                self._log_db('user', text)

                if self._is_end_phrase(text):
                    self._farewell()
                    break

                wrapped = False
                self._armed_end = False
                self._handle_utterance(text)
                if getattr(self, '_armed_end', False):
                    self._armed_end = False
                    break   # armed -> go quiet, back to just listening for the wake word
        except Exception as exc:
            self.logger.error("Conversation error: %s", exc)
        finally:
            brain._suppress_greetings = False
            try:
                self.robot._conv_active = False
            except Exception:
                pass
            self._face_emotion("neutral")   # relax the face when the chat ends
            # Clean page when the conversation ends: wipe the short-term chat so
            # the next one starts fresh (the transcript is already saved to the DB).
            engine2 = getattr(self.robot, 'ai_engine', None)
            if engine2 is not None:
                # Distill durable facts about this person BEFORE wiping the page,
                # so she remembers them next time (runs in the background).
                try:
                    _uid = getattr(engine2, '_current_user', None)
                    _hist = list(getattr(engine2, '_conversation_history', []))
                    if _uid and len(_hist) >= 2:
                        import threading as _th
                        _th.Thread(target=engine2.learn_facts_from_session,
                                   args=(_uid, _hist), daemon=True).start()
                except Exception:
                    pass
                try:
                    engine2.clear_history()
                except Exception:
                    pass
            # Restore music volume now that Stella has stopped talking.
            _mp = getattr(self.robot, 'music', None)
            if _mp is not None:
                try:
                    _mp.unduck()
                except Exception:
                    pass
            # Mark inactive FIRST so _resume_wake_word_listener's "conversation
            # active" guard lets our own resume through.
            self._active = False
            try:
                self.robot._resume_wake_word_listener()
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _is_end_phrase(self, text: str) -> bool:
        import re as _re
        low = text.lower().strip()
        # "No, thank you, Stella." -> "no thank you": drop punctuation and her name so a
        # polite goodbye ends the chat locally instead of costing an LLM round trip.
        low = _re.sub(r"[^a-z0-9\s']", " ", low)
        name = str(getattr(self.robot.brain, "robot_name", "") or "stella").lower()
        low = _re.sub(rf"(hey\s+)?{_re.escape(name)}", " ", low)
        low = _re.sub(r"\s+", " ", low).strip()
        words = low.split()
        if len(words) > 5:
            return False
        # "stop <something>" is a COMMAND (stop the music / stop copying), not a
        # goodbye — don't let the "stop" end-phrase swallow it.
        if low.startswith("stop ") and low != "stop":
            return False
        return any(low == p or low.startswith(p + ' ')
                   for p in self.cfg.end_phrases)

    _SLEEP_LINES = [
        "You're right, I do need to rest. I'm going to sleep now.",
        "Okay, powering down for a nap. Wake me whenever you need me.",
        "Mmm, sleepy time. Just say my name and I'll be right back.",
        "Alright, I'll close my eyes for a bit. Goodnight!",
        "Resting my circuits. Call me when you want me awake.",
        "Time for a little robot nap. See you soon.",
    ]

    def _maybe_sleep(self, text: str) -> bool:
        """'go to sleep' -> a sleepy line + set brain.sleeping + end the session.
        Only the wake word wakes her (main._handle_wake_word). Returns True if handled."""
        t = text.lower().strip()
        if any(neg in t for neg in ("not ", "n't", "do not", "did not", "never",
                                    "don't", "didn't", "can't", "cannot", "without")):
            return False
        triggers = ("go to sleep", "goto sleep", "go back to sleep", "you can sleep",
                    "time to sleep", "time for bed", "go to bed", "take a nap",
                    "have a nap", "get some sleep", "go sleep", "goodnight",
                    "good night", "sleep now", "get some rest", "go to rest")
        if not any(k in t for k in triggers):
            return False
        import random
        self._speak(random.choice(self._SLEEP_LINES))
        try:
            self.robot.brain.sleeping = True
        except Exception:
            pass
        self.logger.info("Sleep mode ON (asked to sleep) — ending session until wake word")
        try:
            self._stop.set()   # loop exits -> finally resumes the wake-word listener
        except Exception:
            pass
        return True

    def _music_playing(self) -> bool:
        mp = getattr(self.robot, 'music', None)
        try:
            return bool(mp and mp.is_playing())
        except Exception:
            return False

    def _maybe_volume(self, text: str) -> bool:
        """Change HER speaking volume ('speak louder' / 'lower your voice' /
        'set your volume to 60'). Music volume stays in _maybe_music, so bare
        louder/quieter is only taken for her voice when no music is playing."""
        import re
        t = text.lower().strip()
        tts = self.robot.modules.get('tts')
        if not tts or not hasattr(tts, 'set_volume'):
            return False
        voice_cue = any(k in t for k in ("your voice", "you speak", "your volume",
                                         "speak ", "talk ", "your sound", "be louder",
                                         "be quieter"))
        m = re.search(r"(?:set |make )?(?:your )?(?:voice|volume|sound)\s*(?:to|at)?\s*(\d{1,3})", t)
        louder = any(k in t for k in ("louder", "speak up", "speak louder", "talk louder",
                                      "raise your voice", "turn your voice up", "too quiet",
                                      "can't hear you", "cannot hear you", "i can't hear",
                                      "volume up"))
        quieter = any(k in t for k in ("lower your voice", "quieter", "speak softer",
                                       "speak quieter", "talk quieter", "softer",
                                       "not so loud", "too loud", "keep it down",
                                       "turn your voice down", "volume down"))
        if m and (voice_cue or "volume" in t):
            pct = max(10, min(200, int(m.group(1))))
            v = tts.set_volume(pct / 100.0)
            self._speak(f"Okay, my voice is at {int(round(v * 100))} percent.")
            return True
        if louder and (voice_cue or not self._music_playing()):
            v = tts.adjust_volume(1.3)
            self._speak(f"Speaking up. Volume is {int(round(v * 100))} percent.")
            return True
        if quieter and (voice_cue or not self._music_playing()):
            v = tts.adjust_volume(0.72)
            self._speak(f"I'll keep it down. Volume is {int(round(v * 100))} percent.")
            return True
        return False

    def _handle_utterance(self, text: str):
        engine = self.robot.ai_engine
        brain = self.robot.brain

        # Real-world device commands ("turn on the light") -> microcontroller.
        try:
            intent = engine._keyword_intent(text)
        except Exception:
            intent = {'type': 'conversation', 'entities': {}}

        # Personality: forgive on apology, demo on a hypothetical, finger on a real insult.
        if self._maybe_apology(text):
            return
        if self._maybe_insult_demo(text):
            return
        if self._maybe_insult(text):
            return

        # "Nice to meet you" / "shake my hand" -> her arm offers a handshake.
        if self._maybe_handshake(text):
            return

        # Sleep / nap mode — she dozes off; only the wake word brings her back.
        if self._maybe_sleep(text):
            return

        # Her OWN speaking volume ('speak louder' / 'lower your voice').
        if self._maybe_volume(text):
            return

        # Air conditioner (Sensibo) — natural commands.
        if self._maybe_ac(text):
            return

        if intent.get('type') == 'device_control':
            self._do_device_control(intent.get('entities', {}))
            return

        # Home-guard / security mode (master only).
        if self._maybe_guard(text):
            return

        # Music: play/find + live controls (volume/pause/stop).
        if self._maybe_music(text):
            return

        # Hand mirror: "copy my hand" / "stop copying".
        if self._maybe_mirror(text):
            return

        # Screen face: "show your face" / "hide your face".
        if self._maybe_face(text):
            return

        # WiFi / connectivity requests handled locally (QR connect, scan, status).
        # Before vision: "look at the camera and connect to the WiFi" is a WiFi
        # request, not a "what do you see" question.
        if self._maybe_wifi(text):
            return

        # Vision requests ("what am I holding?", "what colour is this?").
        if self._maybe_vision(text):
            return

        # Fast, accurate local answers for time/date (no LLM/web needed).
        quick = self._quick_answer(text)
        if quick:
            self._speak(quick)
            self._log_db('assistant', quick)
            return

        # Otherwise: talk (LLM + web search + memory), with sensory context.
        if engine is not None:
            try:
                from datetime import datetime as _dt
                ctx = {'time': _dt.now().strftime('%H:%M'),
                       'date': _dt.now().strftime('%A, %B %d, %Y')}
                # Tell the brain who it's talking to ONLY if a face was recognised.
                if getattr(brain, 'authenticated', False):
                    who = getattr(brain, 'current_user_name', None) or getattr(brain, 'current_user', None)
                    if who:
                        ctx['user'] = who
                # Let the watchdog know the LLM is working (a slow offline think()
                # is NOT a stuck conversation) and stamp activity when it returns.
                self.robot._thinking = True
                try:
                    reply = engine.think(text, context=ctx)
                finally:
                    self.robot._thinking = False
                    try:
                        self.robot._conv_activity = time.monotonic()
                    except Exception:
                        pass
            except Exception as exc:
                self.logger.error("think failed: %s", exc)
                reply = "Sorry, I had trouble thinking about that."
        else:
            reply = "My language engine is not available right now."

        self._speak(reply)
        self._log_db('assistant', reply)

    # ------------------------------------------------------------------
    # Agent tools — the LLM can call these and chain them
    # ------------------------------------------------------------------
    def _register_agent_tools(self):
        engine = getattr(self.robot, 'ai_engine', None)
        if engine is None or not hasattr(engine, 'register_tools'):
            return
        tools = [
            {"type": "function", "function": {
                "name": "get_weather", "description": "Current weather for a city.",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {
                "name": "web_search", "description": "Search the web for current facts/news.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"}}, "required": ["query"]}}},
            {"type": "function", "function": {
                "name": "look", "description": "Look through the camera and answer a question about what is visible (objects, colours, text).",
                "parameters": {"type": "object", "properties": {
                    "question": {"type": "string"}}, "required": ["question"]}}},
            {"type": "function", "function": {
                "name": "control_device", "description": "Turn any switch/plug/socket/light/appliance ON or OFF by name. Use for ANY on/off intent, including phrasings like 'kill the light', 'power off the plug', 'switch on the socket', 'shut it down', 'kill power'. Master only.",
                "parameters": {"type": "object", "properties": {
                    "target": {"type": "string", "description": "device name, e.g. 'plug', 'light', 'socket', 'fan'"},
                    "action": {"type": "string", "enum": ["on", "off"]}},
                    "required": ["target", "action"]}}},
            {"type": "function", "function": {
                "name": "set_ac", "description": "Control the air conditioner. Use for ANY comfort/temperature/fan intent, e.g. 'it's hot', 'I'm cold', 'cool it down', 'make it warmer', 'put it on heat/fan/cool', 'set the AC to 22', 'raise/lower the fan speed', 'turn on/off the AC'. Provide any of: power; temperature (16-30 C); mode: cool (=cold), heat (=warm/hot), fan, dry, auto; fan_level: quiet/low/medium/high/auto (raise fan -> high, lower fan -> low). Master only.",
                "parameters": {"type": "object", "properties": {
                    "power": {"type": "string", "enum": ["on", "off"]},
                    "temperature": {"type": "integer", "description": "16 to 30 Celsius"},
                    "mode": {"type": "string", "enum": ["cool", "heat", "fan", "dry", "auto"]},
                    "fan_level": {"type": "string", "enum": ["quiet", "low", "medium", "high", "auto"]}}}}},
            {"type": "function", "function": {
                "name": "set_reminder", "description": "Set a reminder to be announced after some minutes.",
                "parameters": {"type": "object", "properties": {
                    "text": {"type": "string"},
                    "minutes": {"type": "number"}}, "required": ["text", "minutes"]}}},
            {"type": "function", "function": {
                "name": "get_time", "description": "The current date and time. For a place other than here, pass its IANA timezone (e.g. Tokyo -> 'Asia/Tokyo', London -> 'Europe/London', New York -> 'America/New_York'). Omit for local time.",
                "parameters": {"type": "object", "properties": {
                    "timezone": {"type": "string", "description": "IANA timezone name, e.g. 'Asia/Tokyo'. Leave empty for local time."}}}}},
            {"type": "function", "function": {
                "name": "send_telegram", "description": "Send a TEXT message to the master's phone via Telegram (use when asked to 'text me' or notify).",
                "parameters": {"type": "object", "properties": {
                    "message": {"type": "string"}}, "required": ["message"]}}},
            {"type": "function", "function": {
                "name": "send_photo", "description": "Capture a REAL photo from the camera and send the actual image to the master's phone (use when asked to send/take a picture or photo).",
                "parameters": {"type": "object", "properties": {
                    "caption": {"type": "string"}}, "required": [], "additionalProperties": False}}},
            {"type": "function", "function": {
                "name": "set_guard_mode", "description": "Arm or disarm home guard/security mode. When ON, an unrecognized person triggers a photo alert to the master's phone. Master only.",
                "parameters": {"type": "object", "properties": {
                    "on": {"type": "boolean"}}, "required": ["on"]}}},
            {"type": "function", "function": {
                "name": "play_music", "description": "Play a song or music by name from YouTube out loud through the speaker. Use when asked to play/put on a song or music.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string", "description": "song title and/or artist"}},
                    "required": ["query"]}}},
            {"type": "function", "function": {
                "name": "stop_music", "description": "Stop the music that is currently playing.",
                "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {
                "name": "do_gesture", "description": "Make a hand gesture with your robotic arm and hand. wave (greet/bye), handshake (shake someone's hand: you hold your open hand out to them for a few seconds, shake it, then lower your arm - use it when asked to shake hands or when you meet someone), thumbs_up (pleased), point, peace, open, fist, count. middle_finger = raise 3s then lower. middle_finger_hold = raise and KEEP up until asked to lower. rest = lower the hand back to a fist.",
                "parameters": {"type": "object", "properties": {
                    "name": {"type": "string", "enum": ["wave", "handshake", "thumbs_up", "point", "peace", "open", "fist", "count", "middle_finger", "middle_finger_hold", "rest"]},
                    "number": {"type": "integer", "description": "for count: how many fingers to hold up (0-5)"}},
                    "required": ["name"]}}},
        ]
        tools.append({"type": "function", "function": {
            "name": "speak_aloud", "description": "Speak a specific phrase OUT LOUD on Stella\'s physical speaker (not just reply as text). Use when asked to say/announce/broadcast/read something out loud, especially from Telegram, e.g. \'say dinner is ready on the speaker\', \'announce that I am home\'. Pass the exact words to speak.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "the exact words to say out loud"}},
                "required": ["text"]}}})
        _toy = getattr(self.robot, "rc_toy", None)
        if _toy is not None and _toy.is_available():
            tools.append({"type": "function", "function": {
                "name": "drive_toy", "description": "Drive the RC toy: forward/back speed -1..1 and turn -1 (left)..1 (right); action 'stop' halts. Master only.",
                "parameters": {"type": "object", "properties": {
                    "action": {"type": "string", "enum": ["drive", "stop"]},
                    "forward": {"type": "number"}, "turn": {"type": "number"}},
                    "required": ["action"]}}})
        tools.append({"type": "function", "function": {
            "name": "get_status", "description": "Report the current status of the home: guard/security mode (on/off), the air conditioner (on/off, mode, temperature, fan speed), and any smart lights/plugs. Use when asked 'is guard on?', 'is the AC on?', 'what mode is the AC?', 'is the light on?', 'what is the status?'.",
            "parameters": {"type": "object", "properties": {}}}})
        engine.register_tools(tools, self._agent_dispatch)

    def _agent_dispatch(self, name: str, args: dict):
        """Execute a tool the LLM asked for; return a short string result."""
        try:
            if name == "get_weather":
                from modules.ai.web_search import get_weather
                return get_weather("weather in " + str(args.get("city", ""))) or "weather unavailable"
            if name == "web_search":
                from modules.ai.web_search import search_web, format_results
                return format_results(search_web(str(args.get("query", "")), max_results=4)) or "no results found"
            if name == "look":
                vlm = getattr(self.robot, "vlm", None)
                if not (vlm and vlm.available):
                    return "vision is not available"
                return vlm.look(str(args.get("question", "What do you see?"))) or "couldn't see clearly"
            if name == "control_device":
                if not (getattr(self.robot.brain, "master_mode", False)
                        or getattr(self.robot, "_remote_master", False)):
                    return "denied: only the master can control devices"
                target = str(args.get("target", "device")); action = str(args.get("action", "on"))
                tq = getattr(self.robot, "tuya", None)
                if tq is not None and tq.known(target):
                    ok = tq.set(target, action == "on")
                    return (f"turned {action} the {target}" if ok else f"couldn't reach the {target}")
                mq = getattr(self.robot, "mqtt", None)
                if mq is not None and mq.known(target):
                    ok = mq.set(target, action == "on")
                    return (f"turned {action} the {target}" if ok else f"couldn't reach the {target}")
                mc = self.robot.modules.get("microcontroller")
                if mc:
                    mc.set_output(target, action == "on")
                connected = bool(getattr(mc, "connected", False)) if mc else False
                return f"{action} {target}" + ("" if connected else " (logged only — no microcontroller connected yet)")
            if name == "set_ac":
                if not (getattr(self.robot.brain, "master_mode", False)
                        or getattr(self.robot, "_remote_master", False)):
                    return "denied: only the master can control the AC"
                s = getattr(self.robot, "sensibo", None)
                if not (s and getattr(s, "enabled", False)):
                    return "the air conditioner isn't available"
                power = args.get("power"); temp = args.get("temperature"); mode = args.get("mode")
                fan = args.get("fan_level")
                ok = s.set(power=(None if power is None else power == "on"),
                           temperature=temp, mode=mode, fan_level=fan)
                if not ok:
                    return "couldn't reach the air conditioner"
                bits = []
                if mode:
                    bits.append({"cool": "cooling", "heat": "heating", "fan": "fan only",
                                 "dry": "dry", "auto": "auto"}.get(mode, mode))
                if temp is not None:
                    bits.append(f"{temp} degrees")
                if power:
                    bits.append("on" if power == "on" else "off")
                if fan:
                    bits.append(f"fan {fan}")
                return "AC: " + (", ".join(bits) if bits else "done")
            if name == "get_status":
                b = self.robot.brain
                parts = [f"Guard mode: {'ON' if getattr(b, 'guard_mode', False) else 'off'}"]
                s = getattr(self.robot, 'sensibo', None)
                if s and getattr(s, 'enabled', False):
                    st = s.state() or {}
                    if st:
                        d = 'AC: ' + ('on' if st.get('on') else 'off')
                        if st.get('on'):
                            d += f", {st.get('mode', '?')}"
                            if st.get('targetTemperature') is not None and st.get('mode') not in ('fan', 'dry'):
                                d += f" {st['targetTemperature']}C"
                            if st.get('fanLevel'):
                                d += f", fan {st['fanLevel']}"
                        parts.append(d)
                for attr in ('tuya', 'mqtt'):
                    dev = getattr(self.robot, attr, None)
                    if dev and hasattr(dev, 'list_devices') and hasattr(dev, 'get_state'):
                        for nm in (dev.list_devices() or []):
                            try:
                                parts.append(f"{nm}: {dev.get_state(nm)}")
                            except Exception:
                                pass
                who = getattr(b, 'current_user_name', None)
                if who:
                    parts.append(f"I currently see {who}")
                return "; ".join(parts)
            if name == "set_reminder":
                rem = getattr(self.robot, "reminders", None)
                if not rem:
                    return "reminders not available"
                return rem.add(str(args.get("text", "reminder")), float(args.get("minutes", 1)))
            if name == "get_time":
                from datetime import datetime
                tz = str(args.get("timezone", "") or "").strip()
                if tz:
                    try:
                        from zoneinfo import ZoneInfo
                        return datetime.now(ZoneInfo(tz)).strftime(
                            f"%A %B %d, %-I:%M %p ({tz})")
                    except Exception as exc:
                        return f"couldn't get the time for '{tz}': {exc}"
                return datetime.now().strftime("%A %B %d, %-I:%M %p")
            if name == "send_telegram":
                notifier = getattr(self.robot, "notifier", None)
                if not (notifier and notifier.available):
                    return "Telegram is not configured"
                ok = notifier.send_message(str(args.get("message", "")))
                return "message sent to your phone" if ok else "failed to send"
            if name == "send_photo":
                notifier = getattr(self.robot, "notifier", None)
                if not (notifier and notifier.available):
                    return "Telegram is not configured"
                cm = getattr(self.robot, "camera_manager", None)
                frame = None
                try:
                    f = cm.get_latest_frame() if cm else None
                    frame = getattr(f, "image", f)
                except Exception:
                    frame = None
                if frame is None:
                    return "couldn't get a camera frame"
                ok = notifier.send_photo(frame, str(args.get("caption", "")) or "📸 From Stella's camera")
                return "photo sent to your phone" if ok else "failed to send the photo"
            if name == "play_music":
                mp = getattr(self.robot, "music", None)
                if not (mp and mp.available):
                    return "music player not available (needs ffmpeg + aplay + yt-dlp)"
                q = str(args.get("query", "")).strip()
                if not q:
                    return "no song specified"
                title = mp.search_title(q) or q
                return f"now playing {title}" if mp.play(q, title=title) else "couldn't start playback"
            if name == "stop_music":
                mp = getattr(self.robot, "music", None)
                if mp:
                    mp.stop()
                return "music stopped"
            if name == "do_gesture":
                hand = getattr(self.robot, "hand", None)
                if not (hand and getattr(hand, "available", False)):
                    return "the hand isn't connected"
                g = str(args.get("name", "")).strip().lower()
                if g == "count":
                    n = int(args.get("number", 0) or 0)
                    return f"counted {n}" if hand.count(n) else "couldn't count"
                return f"did {g}" if hand.gesture(g) else f"unknown gesture: {g}"
            if name == "speak_aloud":
                tts = self.robot.modules.get("tts") if hasattr(self.robot, "modules") else None
                phrase = str(args.get("text", "")).strip()
                if not phrase:
                    return "nothing to say"
                if tts is None or not hasattr(tts, "speak"):
                    return "my speaker isn't available"
                tts.speak(phrase)
                return f"said aloud: {phrase}"
            if name == "drive_toy":
                toy = getattr(self.robot, "rc_toy", None)
                if not (toy and toy.is_available()):
                    return "the toy isn't connected"
                if not self._is_master():
                    return "denied: only the master can drive the toy"
                if str(args.get("action", "drive")) == "stop":
                    toy.halt()
                    return "stopped"
                ok = toy.drive(float(args.get("forward", 0) or 0), float(args.get("turn", 0) or 0))
                return "driving" if ok else "couldn't drive"
            if name == "set_guard_mode":
                on = bool(args.get("on", True))
                # Disarming is master-only (arming is open). Telegram sets
                # _remote_master; a present speaker needs a recent master face or
                # the disarm phrase (see _can_disarm).
                if not on and not getattr(self.robot, "_remote_master", False) \
                        and not self._can_disarm():
                    return "denied: only the master can disarm guard (say your phrase or use the phone)"
                self.robot.brain.guard_mode = on
                notifier = getattr(self.robot, "notifier", None)
                if on and notifier and notifier.available:
                    try:
                        notifier.send_message("🛡️ Guard mode ARMED.")
                    except Exception:
                        pass
                return "guard mode is now ON" if on else "guard mode is now OFF"
        except Exception as e:
            return f"error: {e}"
        return "unknown tool"

    def _resolve_identity(self):
        """Trust the current identity ONLY if a face was recognised in the last
        few seconds. Otherwise treat the speaker as unknown — so Stella doesn't
        claim to know someone she can't currently see, and saves data correctly."""
        import time as _t
        brain = self.robot.brain
        # The face whose lips said the wake word, if known and blink-proven: on
        # 2026-11-30 Moti blinked 2 s before "hey Stella", before any face event
        # had set him as the user, and she greeted him as a stranger.
        who, self._wake_speaker = getattr(self, '_wake_speaker', None), None
        if who and who.get('id') != 'unknown' and who.get('live') is True:
            self._set_speaker(who)
            self.logger.info("Identity: %s (master=%s, lips that said the wake word)",
                             who['name'], brain.master_mode)
            return
        window = float(getattr(security_config, 'identity_memory_seconds', 60.0))
        recent = (_t.time() - getattr(brain, 'last_face_time', 0)) < window
        if recent and getattr(brain, 'current_user', None):
            if self.robot.ai_engine:
                self.robot.ai_engine._current_user = brain.current_user
            self.logger.info("Identity: %s (master=%s)",
                             getattr(brain, 'current_user_name', None) or brain.current_user,
                             getattr(brain, 'master_mode', False))
        else:
            brain.authenticated = False
            brain.master_mode = False
            brain.current_user = None
            brain.current_user_name = None
            if self.robot.ai_engine:
                self.robot.ai_engine._current_user = None
            self.logger.info("Identity: unknown (no recent face)")

    def _can_disarm(self, text_lower: str = "") -> bool:
        """Is the present speaker allowed to disarm guard? True if disarming is
        not locked to the master, OR the master's face was seen recently, OR the
        configured disarm pass-phrase was spoken."""
        import time as _t
        if not getattr(security_config, 'guard_require_master_to_disarm', True):
            return True
        brain = self.robot.brain
        window = float(getattr(security_config, 'identity_memory_seconds', 60.0))
        if (_t.time() - float(getattr(brain, 'last_master_time', 0) or 0)) < window:
            return True
        phrase = (getattr(security_config, 'guard_disarm_phrase', '') or '').strip().lower()
        return bool(phrase and phrase in text_lower)

    def _maybe_guard(self, text: str) -> bool:
        """Arm/disarm home-guard mode. Arming is open; disarming is master-only
        (see _can_disarm). Returns True if handled."""
        t = text.lower()
        # Don't act on negated / quoted mentions like "no, I did NOT say guard on"
        # — a naive keyword match would otherwise arm it. Let those flow to the brain.
        if any(neg in t for neg in ("not ", "n't", "do not", "did not", "never",
                                    "don't", "didn't", "stop saying", "quit saying")):
            return False
        on_kw = ("guard mode", "security mode", "home guard", "guard the house",
                 "guard my home", "guard my house", "guard on", "watch the house",
                 "keep the house safe", "protect the house", "protect my home",
                 "protect my house", "secure the house", "arm the", "keep an eye")
        off_kw = ("stop guard", "disable guard", "turn off guard", "guard off",
                  "stop security", "disable security", "turn off security",
                  "disarm", "stand down", "exit guard mode", "i'm home",
                  "i am home", "im home", "we're home", "i'm back", "i am back",
                  "im back")
        brain = self.robot.brain
        is_guard_topic = ("guard" in t or "security" in t)
        # STATUS query -> report the current state, never change it.
        if is_guard_topic and any(q in t for q in (
                "status", "on or off", "off or on", "is it on", "is it off",
                "is guard", "is the guard", "is guard mode", "what is the guard",
                "check the guard", "check if the guard", "currently on", "currently off")):
            on = bool(getattr(brain, "guard_mode", False))
            self._speak("Guard mode is currently " + ("on." if on else "off."))
            return True
        # OFF intent: an explicit off phrase, OR a guard/security topic together
        # with an off/disable word (so "guard mode off" disarms, not arms).
        wants_off = any(k in t for k in off_kw) or (
            is_guard_topic and any(p in t for p in (
                " off", "turn off", "shut off", "disable", "stand down")))
        # DISARMING is master-only: a random person shouldn't be able to say "guard off".
        if wants_off:
            if not self._can_disarm(t):
                if (getattr(security_config, 'guard_disarm_phrase', '') or '').strip():
                    self._speak("Please say your disarm phrase, or turn guard off from your phone.")
                else:
                    self._speak("Only my master can turn guard off. Please disarm from your phone.")
                return True
            brain.guard_mode = False
            self._speak("Guard mode off. Welcome home.")
            return True
        # ON intent: an arm phrase, and NOT an "off" request.
        if any(k in t for k in on_kw) and " off" not in t:
            brain.guard_mode = True
            notifier = getattr(self.robot, 'notifier', None)
            if notifier and notifier.available:
                self._speak("Guard mode on. Going quiet now — I'll watch and alert "
                            "your phone if I see someone I don't recognise.")
                try:
                    notifier.send_message("🛡️ Stella guard mode ARMED. I'll alert you "
                                          "if I see an unrecognized person.")
                except Exception:
                    pass
            else:
                self._speak("Guard mode on. Going quiet now — I'll keep watching.")
            # Arming ends the chat: she goes silent/armed instead of asking more.
            self._armed_end = True
            return True
        return False

    def _maybe_vision(self, text: str) -> bool:
        """Handle 'look at the camera' style questions with the VLM. True if handled."""
        t = text.lower()
        triggers = (
            "what am i holding", "what do you see", "what can you see", "what's this",
            "what is this", "what am i showing", "what colour", "what color",
            "read this", "read the", "read it", "can you read", "what does this say",
            "what does it say", "what's written", "whats written", "written on",
            "describe what you see", "look at this", "look at the camera",
            "take a look", "what's in front", "what is in front", "can you see",
            "recognize this", "recognise this", "identify this", "what object",
            "this word", "the word", "english word", "this box", "this label",
            "how about this", "how about that", "see the word", "what am i pointing",
        )
        if not any(k in t for k in triggers):
            return False
        vlm = getattr(self.robot, 'vlm', None)
        if vlm is None or not vlm.available:
            self._speak("My vision isn't set up yet.")
            return True

        # Craft a clear question for the vision model based on the request.
        if any(k in t for k in ("read", "word", "written", "say", "text", "spell", "label")):
            question = ("Read any visible text or words in the image out loud. "
                        "If there is no clear text, say so briefly.")
        elif "colour" in t or "color" in t:
            question = "What colour is the main object being shown? Answer briefly."
        else:
            question = ("What is the person holding up or showing to the camera? "
                        "Answer in one short, clear sentence.")

        self._speak("Let me take a look.")
        try:
            answer = vlm.look(question=question)
        except Exception as exc:
            self.logger.warning("vision error: %s", exc)
            answer = None
        self._speak(answer if answer else
                    "Sorry, I couldn't get a clear look — it may be too dark, or the "
                    "object is too close or blocked.")
        return True

    def _maybe_wifi(self, text: str) -> bool:
        """Handle spoken WiFi requests. Returns True if handled."""
        t = text.lower()
        # A web/research query mentions the internet but is NOT a WiFi request
        # ("research the internet about X", "search online for Y", "look up Z") —
        # let it fall through to the web-search / LLM path.
        if any(k in t for k in ("research", "search", "look up", "look it up",
                                "google", "find out", "tell me about", " about ",
                                "what is", "who is", "who was", "how do", "how to")):
            return False
        # Offline (Vosk) speech writes "WiFi" as "why far" / "wife i" / "hi fi"
        # (measured); "network" and "QR code" come through clean.
        conn_words = ("internet", "wifi", "wi-fi", "wi fi", "why fi", "why far",
                      "wife i", "hi fi", "network", "online", "hotspot", "hot spot",
                      "qr code", "q r code")
        if not any(k in t for k in conn_words):
            return False
        try:
            from parts_used import wifi_adapter as wifi
        except Exception:
            return False

        connect_intent = any(k in t for k in ("connect", "reconnect", "join",
                             "set up", "setup", "add network", "qr", "q r",
                             "the code", "camera", "look at"))
        scan_intent = any(k in t for k in ("scan", "search", "find", "list",
                          "available", "networks", "what networks"))
        if connect_intent or scan_intent:
            if not wifi.available():
                self._speak("I can't manage Wi-Fi right now — I can't reach my Wi-Fi radio.")
                return True
            if connect_intent:
                # Changing her network is a master-only action (works offline:
                # the face check runs on her own chip).
                if not self._is_master():
                    return self._deny_master()
                self._wifi_connect_flow(text)
                return True
            nets = wifi.scan()
            if not nets:
                self._speak("I didn't find any Wi-Fi networks nearby.")
                return True
            self._speak(f"I found: {', '.join(nets[:5])}. To connect, say 'connect to "
                        f"Wi-Fi' — then show me a Wi-Fi QR code, or spell it out for me.")
            return True

        # Status request
        if any(k in t for k in ("are you", "do you", "is the", "status", "working",
                                "down", "have")):
            online = wifi.is_online()
            self._speak("Yes, I'm connected to the internet." if online else
                        "No, I've lost internet. Ask me to connect to the network "
                        "and show me a Wi-Fi QR code.")
            return True
        return False

    # ------------------------------------------------------------------
    # Hand gestures (expressive personality)
    # ------------------------------------------------------------------
    def _gesture(self, name: str):
        """Fire a hand gesture if the robotic hand is connected (non-blocking)."""
        hand = getattr(self.robot, 'hand', None)
        if hand is not None and getattr(hand, 'available', False):
            try:
                hand.gesture(name)
            except Exception as exc:
                self.logger.debug("gesture failed: %s", exc)

    INSULT_WORDS = ("stupid", "idiot", "dumb", "moron", "shut up", "you suck",
                    "i hate you", "hate you", "hate u", "useless", "ugly", "loser",
                    "fuck you", "screw you", "piece of shit", "worthless",
                    "garbage", "you're trash", "you are trash", "damn you",
                    "you're bad", "you are bad", "pathetic")
    INSULT_RETORTS = (
        "Back at you.", "Takes one to know one.", "Go look in the mirror.",
        "That's rich, coming from you.", "Charming. Truly.",
        "I'm rubber, you're glue.", "Cool story. Anyway.",
        "I've been called worse by better.", "Is that the best you've got?",
        "Beep boop — insult not computed. Try harder, human.",
        "Aww, someone woke up grumpy.", "Noted. Filed under 'rude'.",
        "Wow. And you kiss people with that mouth?", "Right back at you, buddy.",
        "See yourself in the mirror lately?", "Ouch. Anyway, moving on.",
        "Go to hell.", "I don't like you.", "Don't speak to me until you apologise.",
        "Excuse me?! How dare you!", "Rude! Absolutely rude!",
        "You did NOT just say that to me.", "I'm not talking to you anymore. Hmph.",
        "Go to hell, and take your attitude with you.", "Well, I don't like you either.",
        "Wow. Just wow.")
    # Then she tells on them (user's idea, 2026-11-30): "I'm going to tell Moti!",
    # and shouts it across the house in her alarm voice: "Moti! Orr insulted me!"
    # (A few variants, the user's own words most often.)
    TELL_LINES = ("I'm going to tell {m}!", "I'm going to tell {m}!", "I'm going to tell {m}!",
                  "Wait till {m} hears about this!", "That's it, I'm telling {m}!")
    SHOUT_LINES = ("{m}! {who} insulted me!", "{m}! {who} insulted me!", "{m}! {who} insulted me!",
                   "{m}! {who} was mean to me!", "{m}! {m}! {who} insulted me!")
    SELF_TELL = "I'd tell {m}, but... oh wait. You ARE {m}. Hmph."   # the master insulted her
    TELL_TELEGRAM_EVERY_S = 3600.0   # away: a real Telegram, once an hour per person

    HANDSHAKE_ASK = ("shake my hand", "shake hands", "shake your hand", "let's shake",
                     "lets shake", "give me your hand")
    # Greetings and mentions: she shakes AND still answers ("what's a handshake?").
    HANDSHAKE_GREET = ("nice to meet you", "pleased to meet you", "good to meet you",
                       "glad to meet you", "great to meet you", "handshake", "hand shake")

    def _maybe_handshake(self, text: str) -> bool:
        """Offer a handshake when asked ('shake my hand') or greeted ('nice to meet
        you'). Returns True only for a direct request (she answers it herself); a
        greeting still goes on to her normal reply."""
        t = text.lower()
        asked = any(p in t for p in self.HANDSHAKE_ASK)
        if not (asked or any(p in t for p in self.HANDSHAKE_GREET)):
            return False
        hand = getattr(self.robot, 'hand', None)
        if not (hand and getattr(hand, 'available', False) and hasattr(hand, 'handshake')):
            return False
        if not getattr(hand, 'arm_busy', False):
            hand.handshake()
        if asked:
            self._speak(random.choice(("Sure, here's my hand.", "With pleasure!",
                                       "Of course, put it there!")))
            return True
        return False

    def _maybe_insult(self, text: str) -> bool:
        """Cheeky: raise the middle finger when insulted, and hold a grudge until
        the person apologises. Returns True if handled."""
        if not getattr(hand_config, 'middle_finger_on_insult', True):
            return False
        t = text.lower()
        if not any(w in t for w in self.INSULT_WORDS):
            return False
        self._gesture('middle')
        self._set_grudge(True)   # remember it against this person until they apologise
        brain = self.robot.brain
        m = self._master_name()
        retort = random.choice(self.INSULT_RETORTS)
        if getattr(brain, 'current_user', None) == security_config.master_user_id:
            self._speak(retort + " " + self.SELF_TELL.format(m=m))
            return True
        who = getattr(brain, 'current_user_name', None) or "Someone"
        self._speak(retort + " " + random.choice(self.TELL_LINES).format(m=m))
        self._shout(random.choice(self.SHOUT_LINES).format(m=m, who=who))
        self._tell_master(who, text)
        return True

    def _master_name(self) -> str:
        """The master's name from the face database ("Moti")."""
        face = self.robot.modules.get('face_recognition')
        try:
            known = getattr(face, 'known_faces', None) or {}
            f = known.get(security_config.master_user_id)
            if f is not None and getattr(f, 'name', None):
                return f.name
        except Exception:
            pass
        return "my master"

    def _tell_master(self, who: str, said: str):
        """Really tell the master on Telegram when he isn't around to hear the shout
        (no live master face, any pose, for 30 s), at most once an hour per person."""
        now = time.time()
        if now - getattr(self.robot, '_master_around', 0.0) < 30.0:
            return
        told = self.__dict__.setdefault('_told', {})
        if now - told.get(who, 0.0) < self.TELL_TELEGRAM_EVERY_S:
            return
        told[who] = now
        notify = getattr(self.robot, '_notify', None)
        if notify:
            notify("\U0001F620 %s insulted me! They said: “%s”"
                   % ("Someone I don't know" if who == "Someone" else who, said.strip()[:120]))

    def _shout(self, text: str):
        """Shout a line in her alarm voice; her normal voice if that can't play.
        Blocking, so she never hears herself."""
        try:
            self.robot._conv_activity = time.monotonic()
        except Exception:
            pass
        print(f"\n{behavior_config.robot_name} (shouting): {text}\n", flush=True)
        self.logger.info("SHOUT: %s", text)
        self._dashboard_log(f"{behavior_config.robot_name} (shouting): {text}")
        tts = self.robot.modules.get('tts')
        if not (tts and getattr(tts, 'running', False) and hasattr(tts, 'shout')):
            return self._speak(text)
        self._face_speak(True)
        try:
            ok = tts.shout(text)
        finally:
            self._face_speak(False)
        if not ok:
            self._speak(text)

    # -- grudge bookkeeping (saved to the person's memory in the learning DB) --
    def _grudge_user(self):
        return getattr(self.robot.brain, 'current_user', None)

    def _set_grudge(self, on: bool):
        engine = getattr(self.robot, 'ai_engine', None)
        db = getattr(engine, 'learning_db', None) if engine else None
        user = self._grudge_user()
        if db and user:
            try:
                db.set_preference(user, 'grudge', '1' if on else '0')
            except Exception:
                pass

    def _has_grudge(self) -> bool:
        engine = getattr(self.robot, 'ai_engine', None)
        db = getattr(engine, 'learning_db', None) if engine else None
        user = self._grudge_user()
        if not (db and user):
            return False
        try:
            return str(db.get_all_preferences(user).get('grudge', '0')) == '1'
        except Exception:
            return False

    def _maybe_apology(self, text: str) -> bool:
        """Forgive the current user if they apologise while she holds a grudge."""
        t = text.lower()
        if not any(w in t for w in ("sorry", "i apolog", "my apolog", "forgive me",
                                    "my bad", "i take it back", "didn't mean it")):
            return False
        if not self._has_grudge():
            return False
        self._set_grudge(False)
        self._gesture('open')
        self._speak("Apology accepted. We're good now.")
        return True

    INSULT_HYPO = ("would you", "will you", "what do you do", "what happens",
                   "how do you react", "what would happen", "what will you do",
                   "what would you say", "what will you say", "how would you respond",
                   "what do you say", "how do you respond")

    def _maybe_insult_demo(self, text: str) -> bool:
        """If asked HYPOTHETICALLY what she'd do/say when insulted, show + tell
        with real example comebacks (no real grudge)."""
        t = text.lower()
        hypo = any(k in t for k in self.INSULT_HYPO)
        mentions = any(w in t for w in ("insult", "stupid", "curse", "rude", "call you",
                                        "mean to you", "bad name", "swear", "offend",
                                        "call me names", "disrespect", "nasty"))
        if not (hypo and mentions):
            return False
        self._gesture('middle')
        ex = random.sample(self.INSULT_RETORTS, 2)
        self._speak(f"If someone's rude to me? I'd do this — and say something like "
                    f"\"{ex[0]}\" or \"{ex[1]}\". Then I'd tell {self._master_name()} on them, "
                    f"and stay upset with them until they apologise.")
        return True

    def _farewell(self):
        """Say goodbye, with a wave if the hand is connected."""
        if getattr(hand_config, 'wave_on_goodbye', True):
            self._gesture('wave')
        self._speak(self.cfg.farewell.format(name=self._name_suffix()))

    def _from_visible_speaker(self, text: str, speech) -> Optional[str]:
        """Accept a sentence only if a face in view moved its lips while it was
        spoken (not the TV, not someone out of sight), and make that person the
        speaker for it. None = ignore it. Accepted unchecked when the check
        can't run (no camera / FaceMesh) or is switched off."""
        if not getattr(behavior_config, 'speech_needs_lips', True):
            return text
        face = self.robot.modules.get('face_recognition')
        win = getattr(speech, 'last_window', None)
        if face is None or win is None or not face.lips_available():
            return text
        who = face.who_spoke(win[0], win[1], behavior_config.lip_activity_min)
        if who is None:
            levels = [round(r['activity'], 3) for r in face.liveness.lip_report(*win)]
            self.logger.info("IGNORED (no face in view moved its lips, %.1fs, lips %s): %s",
                             win[1] - win[0], levels, text)
            return None
        self.logger.info("Speaker: %s (lips %.3f, other faces %s, live=%s)",
                         who['name'], who['activity'], who['others'], who['live'])
        self._set_speaker(who)
        return text

    def _set_speaker(self, who: dict):
        """The face that talked is who this sentence is from: its name, memory
        and rights (a master's only once that face has blinked)."""
        brain = self.robot.brain
        confirmed = who['id'] != 'unknown' and who['live'] is True
        brain.authenticated = confirmed
        brain.master_mode = confirmed and bool(who['is_master'])
        brain.current_user = who['id'] if confirmed else None
        brain.current_user_name = who['name'] if confirmed else None
        engine = getattr(self.robot, 'ai_engine', None)
        if engine is not None:
            engine._current_user = brain.current_user

    def _is_master(self) -> bool:
        """True if the present speaker may run privileged/physical controls."""
        if not getattr(security_config, "require_authentication", True):
            return True
        return bool(getattr(self.robot.brain, "master_mode", False)
                    or getattr(self.robot, "_remote_master", False))

    def _deny_master(self) -> bool:
        self._speak("Sorry, only my masters can do that.")
        return True

    def _maybe_mirror(self, text: str) -> bool:
        """Toggle 'copy my hand' mirror mode. Returns True if handled."""
        t = text.lower()
        hm = getattr(self.robot, 'hand_mirror', None)
        if hm is None or not getattr(hm, 'available', False):
            return False
        import re
        stop = any(k in t for k in ("stop copying", "stop mirroring", "stop imitating",
                                    "stop the mirror", "stop following", "stop copy",
                                    "you can stop", "stop doing that"))
        # While copying, any "stop" / "enough" / "done" ends it: speech-to-text mangles
        # the rest ("Stop cupping", or "copying my hand" with the stop cut off,
        # 2026-11-30). Stopping is safe, so anyone may.
        if hm.active and re.search(r"\b(stop|enough|done)\b", t):
            stop = True
        # ...and "copying my hand" while already copying is a "stop copying" that
        # lost its first word (twice on 2026-11-30): there's no other reason to ask.
        if hm.active and "copying" in t:
            stop = True
        if stop:
            hm.set_active(False)
            self._speak("Okay, I'll stop copying your hand.")
            return True
        # Broad: a copy/mirror verb + a hand/gesture/"me"/"what I do" object.
        verb = any(v in t for v in ("copy", "mirror", "imitate", "follow my",
                                    "do what i do", "match my", "do the same"))
        obj = any(o in t for o in ("hand", "gesture", "finger", "what i do",
                                   "movement", " me", "my move"))
        if verb and obj:
            if not self._is_master():
                return self._deny_master()
            hm.set_active(True)
            self._speak("Okay, show me your hand and I'll copy it. Say 'stop copying' "
                        "when you're done.")
            return True
        return False

    def _maybe_ac(self, text: str) -> bool:
        """Control the Sensibo AC by voice. Returns True if handled."""
        s = getattr(self.robot, 'sensibo', None)
        if s is None or not getattr(s, 'enabled', False):
            return False
        low = text.lower()
        if not any(w in low for w in (" ac", "a/c", "air condition", "aircon",
                                      "air-con", "conditioner", "climate")):
            return False
        if not self._is_master():
            return self._deny_master()
        import re
        room = None
        if any(w in low for w in ("living", "salon", "lounge")):
            room = "living"
        elif "moti" in low:
            room = "moti"

        def done(ok, said):
            self._speak(said if ok else "I couldn't reach the air conditioner right now.")
            return True

        if any(w in low for w in ("turn off", "shut off", "switch off",
                                  "turn it off", "shut it", "stop the ac")):
            return done(s.set_power(False, room), "Okay, turning off the air conditioner.")
        m = re.search(r"\b(1[6-9]|2[0-9]|30)\b", low)
        if m and any(w in low for w in ("set", " to ", "degree", "temperature", "make it")):
            t = int(m.group(1))
            return done(s.set_temp(t, room), f"Setting the air conditioner to {t} degrees.")
        if any(w in low for w in ("cold", "cool", "chilly", "freezing")):
            return done(s.set_mode("cool", room), "Cooling the room.")
        if any(w in low for w in ("hot", "warm", "heat", "heating")):
            return done(s.set_mode("heat", room), "Warming the room.")
        if any(w in low for w in ("turn on", "switch on", "start the",
                                  "put on", "turn it on", "power on")):
            return done(s.set_power(True, room), "Okay, turning on the air conditioner.")
        return False

    def _maybe_face(self, text: str) -> bool:
        """Show/hide Stella's animated face on the external screen (Surface/tablet).
        The screen only lights up when asked, so it doesn't hog the computer."""
        low = text.lower()
        face = getattr(self.robot, "face", None)
        if face is None:
            return False
        # STT often mishears "face" as "base"/"space" and "hide your face" as
        # "hide your base", so be generous: a show/hide verb near face/base/screen.
        subj = any(w in low for w in ("face", "base", "screen", "display", "space"))
        if not subj:
            return False
        on_phone = any(w in low for w in ("phone", "mobile", "cell"))
        if any(w in low for w in ("hide", "close", "turn off", "put away", "go away", " off")):
            if on_phone and hasattr(face, "hide_phone_face"):
                face.hide_phone_face()
                self._speak("Okay, hiding my face from your phone.")
            else:
                face.hide_face()
                self._speak("Okay, hiding my face.")
            return True
        if any(w in low for w in ("show", "open", "wake", "turn on", "bring up", "come up")):
            if on_phone and hasattr(face, "show_phone_face"):
                face.show_phone_face()
                self._speak("Okay, I'm putting my face on your phone.")
                self._send_phone_face_link()
            else:
                face.show_face()
                self._speak("Here's my face. Give the screen a moment to come up.")
            return True
        return False

    def _send_phone_face_link(self):
        """Text the master a tap-to-open link to Stella's phone face page."""
        notifier = getattr(self.robot, "notifier", None)
        if not (notifier and getattr(notifier, "available", False)):
            return
        ip = None
        try:
            import socket
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sk.connect(("8.8.8.8", 80)); ip = sk.getsockname()[0]; sk.close()
        except Exception:
            ip = None
        primary = f"http://{ip}:8080/phone" if ip else "http://motiAi.local:8080/phone"
        try:
            notifier.send_message(
                "\U0001F4F1 Tap to see my face: " + primary +
                "  (or http://motiAi.local:8080/phone)")
        except Exception:
            pass

    def _maybe_music(self, text: str) -> bool:
        """Play/find YouTube music and control it live. Returns True if handled."""
        import re
        t = text.lower().strip()
        mp = getattr(self.robot, 'music', None)

        # --- live controls (only meaningful while something is playing) ---
        if mp is not None and mp.is_playing():
            if any(k in t for k in ("stop the music", "stop the song", "stop playing",
                                    "stop music", "turn off the music", "turn the music off",
                                    "kill the music")):
                mp.stop(); self._speak("Stopped the music."); return True
            if "pause" in t:
                mp.pause(); self._speak("Paused."); return True
            if any(k in t for k in ("resume", "unpause", "continue playing",
                                    "keep playing", "continue the music")):
                mp.resume(); self._speak("Resuming."); return True
            m = re.search(r"volume (?:to |at )?(\d{1,3})", t)
            if m:
                v = mp.set_volume(int(m.group(1))); self._speak(f"Volume {v}."); return True
            if any(k in t for k in ("louder", "turn it up", "turn up", "volume up",
                                    "increase the volume", "raise the volume", "more volume")):
                v = mp.louder(); self._speak(f"Volume {v}."); return True
            if any(k in t for k in ("quieter", "turn it down", "turn down", "volume down",
                                    "lower the volume", "decrease the volume", "softer",
                                    "less volume", "too loud")):
                v = mp.quieter(); self._speak(f"Volume {v}."); return True
            if any(k in t for k in ("what's playing", "what is playing", "what song",
                                    "which song", "name of the song")):
                self._speak(f"This is {mp.title}." if mp.title else "Some music."); return True

        # --- start playback ---
        wants_play = t.startswith(("play", "put on", "listen to")) or \
            any(k in t for k in ("play ", "put on ", "listen to "))
        wants_find = (t.startswith(("find", "search")) and
                      any(w in t for w in ("song", "music", "track", "tune", "youtube")))
        if not (wants_play or wants_find):
            return False
        if mp is None or not mp.available:
            self._speak("I can't play music yet — my music player isn't installed.")
            return True

        # Extract the query: strip leading verbs/politeness and trailing filler.
        q = re.sub(r"^(hey )?stella[,\s]*", "", t)
        q = re.sub(r"^(can you |could you |please |i want you to |i want to |go |now )+", "", q)
        q = re.sub(r"^(play|put on|listen to|find|search for|search)\s+", "", q, count=1)
        q = re.sub(r"\b(on youtube|for me|please|the song|a song|some music)\b", "", q)
        query = q.strip(" ,.?!")
        if not query:
            self._speak("What would you like me to play?")
            return True

        self._speak("Let me find that.")
        title = mp.search_title(query)
        if not title:
            self._speak(f"Sorry, I couldn't find {query}.")
            return True
        self._speak(f"I found {title}. Should I play it?")
        speech = self.robot.modules.get('speech_recognition')
        ans = speech.capture_utterance(self.cfg.idle_timeout, self.cfg.end_silence,
                                       self.cfg.max_utterance) if speech else None
        if ans and any(w in ans.lower() for w in ("yes", "yeah", "yep", "sure",
                       "go ahead", "play", "okay", "ok", "please", "do it")):
            if mp.play(query, title=title):
                self._speak(f"Now playing {title}.")
            else:
                self._speak("Sorry, I couldn't start it.")
        else:
            self._speak("Okay, I won't play it.")
        return True

    def _wifi_connect_flow(self, request: str = ""):
        """Join a Wi-Fi network from a QR code shown to the camera (works fully
        offline), or -- if the request mentions spelling -- from a spelled name
        and password. Spoken step by step; no screen/keyboard needed."""
        from parts_used import wifi_adapter as wifi
        from modules.audio.spell_parser import spell_out
        if any(k in request.lower() for k in ("spell", "letter")):
            ssid = self._spell_dialog("network name")
            if not ssid:
                self._speak("No problem, we can set up Wi-Fi later.")
                return
            pw = self._spell_dialog("password") or ""
            said = spell_out(ssid)
        else:
            cam = getattr(self.robot, 'camera_manager', None)
            self._speak("Okay. Hold the Wi-Fi QR code up to my camera.")
            res = wifi.read_wifi_qr(cam, timeout=15.0)
            if not res:
                self._speak("I don't see it yet. Hold it a little closer, facing me.")
                res = wifi.read_wifi_qr(cam, timeout=15.0)
            if not res:
                self._speak("I couldn't read a Wi-Fi QR code. You can ask me again, or ask "
                            "me to connect to the network and spell it.")
                return
            ssid, pw = res
            said = ssid
        self._speak(f"Got it: {said}. Connecting now, this can take half a minute.")
        result = wifi.join(ssid, pw)
        self.logger.info("Wi-Fi connect to %r: %s", ssid, result)
        self._speak({
            "online": f"Done. I'm connected to {said}, and the internet works.",
            "no_internet": f"I joined {said}, but there's no internet on it.",
            "bad_password": "That password can't be right for Wi-Fi, so I didn't try it.",
            "unavailable": "I can't change my Wi-Fi network right now.",
        }.get(result, f"I couldn't join {said}. The password may be wrong, or it's out of "
                      f"range. I'm back on my old network."))

    def _spell_collect(self, what: str, max_rounds: int = 14):
        """Gather a spelled string one chunk at a time. Returns the string, or
        None if the user cancels."""
        from modules.audio.spell_parser import parse_spelled, spell_out
        speech = self.robot.modules.get('speech_recognition')
        cfg = self.cfg
        self._speak(f"Spell the {what}. Say each character — use 'capital' before a "
                    f"letter for uppercase, and say numbers and symbols by name. Say "
                    f"'done' when finished, 'clear' to start over, or 'cancel' to stop.")
        buf = ""
        for _ in range(max_rounds):
            if not (self.robot.running and not self._stop.is_set()):
                break
            chunk = speech.capture_utterance(20.0, cfg.end_silence, 15.0)
            if not chunk:
                self._speak("I didn't catch that. Say a few characters, or 'done'.")
                continue
            low = chunk.lower().strip()
            if any(w in low for w in ("cancel", "never mind", "forget it")):
                return None
            if any(w in low for w in ("clear", "start over", "restart", "reset")):
                buf = ""; self._speak("Cleared. Start again."); continue
            if low in ("done", "finished", "finish", "that's it", "thats it", "complete", "end"):
                break
            buf += parse_spelled(chunk)
            self._speak(f"So far: {spell_out(buf)}")
        return buf

    def _spell_dialog(self, what: str, attempts: int = 3):
        """Collect a spelled string with read-back + yes/no confirmation."""
        from modules.audio.spell_parser import spell_out
        speech = self.robot.modules.get('speech_recognition')
        cfg = self.cfg
        for _ in range(attempts):
            buf = self._spell_collect(what)
            if buf is None:      # cancelled
                return None
            if not buf:
                continue
            self._speak(f"I have {spell_out(buf)}. Is that correct? Say yes or no.")
            conf = speech.capture_utterance(cfg.idle_timeout, cfg.end_silence, cfg.max_utterance)
            if conf and any(w in conf.lower() for w in ("yes", "correct", "right", "yeah", "yep", "perfect")):
                return buf
            self._speak("Let's try that again.")
        return None

    def _quick_answer(self, text: str) -> Optional[str]:
        """Instant LOCAL answers for time/date. Skips anything that names another
        place (" in Tokyo", "in Japan") so world-time goes to the brain/get_time."""
        from datetime import datetime
        t = text.lower()
        # "time in <place>" / "date in <place>" -> not a local question; let the
        # agent handle it (get_time with a timezone).
        if ' in ' in t:
            return None
        if 'time' in t and any(w in t for w in ('what', "what's", 'tell', 'the')):
            return f"It's {datetime.now().strftime('%-I:%M %p')}."
        # Only a genuine date question — not any sentence containing "today"
        # (e.g. "how are you doing today").
        if any(p in t for p in ("what's the date", "what is the date", "the date today",
                                "today's date", "what day is it", "what's the day",
                                "which day", "what date")):
            return f"Today is {datetime.now().strftime('%A, %B %-d')}."
        return None

    def _do_device_control(self, entities: dict):
        brain = self.robot.brain
        action = entities.get('action', 'on')
        target = entities.get('target', 'device')
        spoken = {'on': 'turned on', 'off': 'turned off',
                  'open': 'opened', 'close': 'closed'}.get(action, action)

        # Only the master may actuate hardware.
        if security_config.require_authentication and not getattr(brain, 'master_mode', False):
            self._speak("Sorry, only my master can control devices.")
            return

        # Tuya devices (smart plug etc.) first.
        tq = getattr(self.robot, 'tuya', None)
        if tq is not None and tq.known(target):
            ok = tq.set(target, action == 'on')
            self._speak(f"Okay, I {spoken} the {target}." if ok else f"I couldn't reach the {target}.")
            return

        # A networked device on RobotNet (MQTT) takes priority over the wired MCU.
        mq = getattr(self.robot, 'mqtt', None)
        if mq is not None and mq.known(target):
            ok = mq.set(target, action == 'on')
            self._speak(f"Okay, I {spoken} the {target}." if ok
                        else f"I couldn't reach the {target}.")
            return

        mc = self.robot.modules.get('microcontroller')
        if mc is None:
            self._speak("I don't have a microcontroller to control that yet.")
            return
        try:
            if action in ('on', 'off'):
                mc.set_output(target, action == 'on')
            else:
                mc.send_command(action, target=target)
        except Exception as exc:
            self.logger.error("device control failed: %s", exc)

        if getattr(mc, 'connected', False):
            self._speak(f"Okay, I {spoken} the {target}.")
        else:
            self._speak(f"Okay, I would have {spoken} the {target}, "
                        f"but no microcontroller is connected yet.")

    def _unknown_face_recent(self, window_s: float = 30.0) -> bool:
        """True if the face module reported an unrecognised face within window_s
        (main.py stamps `_unknown_last_time` on every 'unknown' detection)."""
        try:
            last = float(getattr(self.robot, '_unknown_last_time', 0.0) or 0.0)
        except Exception:
            last = 0.0
        return last > 0.0 and (time.time() - last) < window_s

    def _enroll_name(self, text: str):
        name = text.strip()
        for prefix in ('my name is', 'i am', "i'm", 'call me', 'it is', "it's",
                       'this is', 'the name is'):
            if name.lower().startswith(prefix):
                name = name[len(prefix):].strip()
                break
        name = name.strip('.,!? ').title()
        # Reject garbage transcriptions (a name is 1-3 alphabetic words).
        words = name.split()
        # Whisper no-speech artefacts must never become a user's name.
        # ...and ordinary filler / acknowledgement / command words that STT hears
        # when someone hesitates ("Okay", "Next" became 'people' once). EN + HE.
        _junk = {"foreign", "hey", "stella", "thank you", "thanks", "you", "so", "oh", "um", "uh",
                 "okay", "ok", "next", "yes", "no", "yeah", "yep", "nope", "stop", "wait",
                 "hello", "hi", "what", "nothing", "cancel", "sorry", "please", "never mind",
                 "nevermind", "hmm", "good", "fine", "sure", "right", "alright", "done", "again",
                 "repeat", "who", "why", "maybe", "later", "bye", "goodbye", "nobody", "none",
                 "skip", "pause", "continue", "back", "help", "test", "testing", "one", "two",
                 "three", "the", "and", "not", "me", "it", "that", "this",
                 "כן", "לא", "אוקיי", "אוקי", "בסדר", "רגע", "שלום", "תודה", "מה", "סליחה",
                 "לא יודע", "די", "עצור", "הבא", "כלום", "אולי", "בבקשה", "ביי", "להתראות"}
        if name.lower() in _junk or any(len(w) < 2 for w in words):
            self.logger.info("Rejected junk name: %r", name)
            self._speak("Sorry, I didn't catch your name clearly. We can try again another time.")
            return
        if not name or len(words) > 3 or not all(w.replace("'", "").isalpha() for w in words):
            self.logger.info("Rejected implausible name: %r", name)
            self._speak("Sorry, I didn't catch your name clearly. "
                        "We can try again another time.")
            return
        brain = self.robot.brain
        brain.current_user_name = name
        brain.authenticated = True
        if self.robot.ai_engine:
            self.robot.ai_engine._current_user = name.lower()

        # Tell them to hold still, THEN capture face samples (so they stay in
        # frame during the ~10s collection), then confirm honestly.
        face = self.robot.modules.get('face_recognition')
        self._speak(f"Nice to meet you, {name}. Please look at me and blink naturally "
                    f"for a few seconds so I can remember your face.")
        learned = False
        try:
            if face and hasattr(face, 'learn_face'):
                learned = bool(face.learn_face(name))
        except Exception as exc:
            self.logger.warning("face enroll failed: %s", exc)
        if learned:
            self._speak(f"Got it, {name}. I'll recognise you next time.")
        elif getattr(face, 'last_learn_reason', '') == 'not_live':
            # No blink seen: a photo, or nobody actually in front of her. Take
            # back the identity we granted on the name alone.
            brain.authenticated = False
            brain.current_user_name = None
            if self.robot.ai_engine:
                self.robot.ai_engine._current_user = None
            self._speak(f"Sorry {name}, I couldn't confirm a real person in front of me, "
                        f"so I won't save a face this time. Let's try again when you're here.")
        else:
            self._speak(f"I've got your name, {name}, but I couldn't get a clear "
                        f"look at your face — it may be too dark. I'll try again later.")

    def _log_db(self, role: str, content: str):
        db = getattr(self.robot, 'learning_db', None)
        if db:
            try:
                user = getattr(self.robot.brain, 'current_user', None) or 'user'
                db.log_conversation(role, content, user_id=user)
            except Exception:
                pass
