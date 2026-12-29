"""Runs the bridge (task polling, heartbeat, camera loop, slot state machine) on its own thread and event loop.

The Reachy Mini app runtime owns the robot connection and calls run() on a thread; the bridge is asyncio, so
it gets a private loop here. Saving new settings restarts it.
"""

import asyncio
import concurrent.futures
import functools
import logging
import secrets
import threading
import time
from pathlib import Path

from medcare_reachy import models
from medcare_reachy.settings_store import DEFAULT_SPEAKER_LEAD, MAX_SPEAKER_LEAD, SettingsStore

log = logging.getLogger("medcare_reachy")


class ServiceBusy(RuntimeError):
    """A request the bridge cannot take now (the body-language test while a session runs)."""


class MicrophoneUnavailable(RuntimeError):
    """The card's microphone button could not be applied: `detail` is "bridge_not_running" or "daemon_unavailable"."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


# set_microphone(): how long the card's button waits for the bridge's loop (each daemon call takes 2 s at most,
# bridge/microphone.py DAEMON_TIMEOUT; the server gives up after 3 s and the heartbeat applies the switch then).
PRESS_WAIT_SECONDS = 10.0
CLIPS_DIR = Path(__file__).resolve().parent / "bridge" / "clips"
# Reachy's own lines in the server's live voice (bridge/lines.py), kept under the robot user's home like the deploy's
# clips (~/.medcare_reachy/clips), so a reinstall of the app keeps them.
LINES_DIR = Path.home() / ".medcare_reachy" / "lines"
# Matcha off (0.18.0; the user, 15 Nov 2026: "remove matcha voice from everything"): Reachy speaks only in the live
# voice, so the Matcha model is never loaded and the deploy's Matcha WAVs never play.
MATCHA_VOICE = False
# status(): "running" with no reminder in progress says why once the server has not answered for this long (a
# heartbeat every 10 s, a task poll every ~30 s: one missed answer of either is not an outage).
SERVER_LOST_SECONDS = 30.0
NO_SERVER = {"url": None, "state": None, "reachable": None, "last_ok_seconds_ago": None,
             "unreachable_for_seconds": None, "last_error": None}   # status()["server"] while no runner is up
STEP_TEXT = {
    "WAKE": "Waking up for a medication reminder.",
    "ANNOUNCE": "Announcing the medication reminder.",
    "SEARCHING": "Looking for the patient.",
    "MEAL_ANSWER": "Listening for the answer to the meal question.",
    "MED_PROMPT": "Asking the patient to take a medicine.",
    "WATCHING": "Watching the patient take a medicine.",
    "DOSE_ANSWER": "Listening for whether the medicine was swallowed.",
    "AWAIT_FAMILY": "Waiting for family's answer on LINE.",
    "CHECKIN": "Chatting with the patient.",
    "WIND_DOWN": "Finishing the reminder.",
}


def face_follower(robot, settings: dict):
    """Keep the face in the upper third so the chest and hands stay visible during a dose, or None
    when the settings page's "Follow the patient's face" is off. Smooth gaze from the measured pose, never a goto.
    Medicine follows independently of checkin_gestures: sharing the stream does not enable chat body language."""
    if not settings.get("follow_face", True):
        return None
    from medcare_reachy.bridge.follow import ChatFollower, MEDICINE_FACE_Y, MEDICINE_GAZE_LIMITS, MEDICINE_GAZE_SPEED

    return ChatFollower(robot.gaze_angles, robot.set_gaze, robot.release_gaze, moving=robot.gaze_moving,
                        face_y=MEDICINE_FACE_Y, limits=MEDICINE_GAZE_LIMITS, context="dose",
                        start_from=lambda: robot.start_gaze(max_speed=MEDICINE_GAZE_SPEED,
                                                           limits=MEDICINE_GAZE_LIMITS))


def chat_follower(robot, settings: dict):
    """The gaze that follows the verified patient's face in a chat (0.18.5, bridge/follow.py ChatFollower: the gesture
    stream's gaze, never a goto), or None when the settings page's "Follow the patient's face in a chat"
    (follow_face_chat) is off, or the robot has no gaze calls. Independent of checkin_gestures: with body language
    off, take over the measured pose as medicine does, at the chat's limits and pace, without a centring goto."""
    if not settings.get("follow_face_chat", True):
        return None
    if not all(callable(getattr(robot, name, None)) for name in ("gaze_angles", "set_gaze", "release_gaze")):
        return None
    from medcare_reachy.bridge.follow import CHAT_GAZE_LIMITS, ChatFollower
    from medcare_reachy.bridge.gestures import GAZE_MAX_SPEED_DEG

    start_from = None
    if not settings.get("checkin_gestures", True):
        if not callable(getattr(robot, "start_gaze", None)):
            return None
        start_from = lambda: robot.start_gaze(max_speed=GAZE_MAX_SPEED_DEG, limits=CHAT_GAZE_LIMITS)
    return ChatFollower(robot.gaze_angles, robot.set_gaze, robot.release_gaze,
                        moving=getattr(robot, "gaze_moving", lambda: False), limits=CHAT_GAZE_LIMITS,
                        start_from=start_from)


def preload_moves(robot) -> threading.Thread:
    """Pollen's emotion moves (media.MOVE_LIBRARIES "emotion": 85 recorded moves) read at the bridge's start on a thread
    of their own (robot app 0.18.8), never on the bridge's loop: the first emotion move of a chat read them on the
    motion worker inside the first reply (2.8 s on the robot's Pi). Nothing else changes: the moves, the cache they are
    read from and the warning when they cannot be read are the library's own (media.ReachyRobot.move_names), and a
    chat's first move that comes meanwhile waits for this one read instead of reading them twice."""
    thread = threading.Thread(target=robot.move_names, args=("emotion",), name="medcare-moves-preload", daemon=True)
    thread.start()
    return thread


async def wake_ear(voice, load=None, kws_dir: Path | None = None):
    """The wake call's ear (bridge/wake.py WakeEar, 0.18.6), fed by the speech listener `voice` and started on its own
    thread, or None (one [STARTUP] line says why): the listener is off (it is the microphone's one reader), or the
    spotter does not load (sherpa-onnx missing or older than 1.12, a model file missing or not the pinned one). The
    app runs on either way. Its gate is the listener's own silero voice detector (voice.make_vad)."""
    from medcare_reachy.bridge import wake as wake_call
    from medcare_reachy.bridge.voice import make_vad

    if not getattr(voice, "available", False):
        log.info("[STARTUP] wake call: off (the speech listener is off, and it is the microphone's one reader)")
        return None
    folder = kws_dir or wake_call.KWS_DIR
    spotter, why = await asyncio.to_thread(load or wake_call.load_spotter, folder)
    if spotter is None:
        log.warning("[STARTUP] wake call: off (%s)", why)
        return None
    models_dir = Path(voice.models_dir)
    ear = wake_call.WakeEar(spotter, vad_factory=lambda: make_vad(models_dir))
    voice.idle_ear = ear
    ear.start()
    log.info("[STARTUP] wake call: spotter loaded (sherpa-onnx %s, %s); it listens for 小慈 / 日希 / Reachy while "
             "idle, only while the server's heartbeat says wake_call", spotter.version, folder)
    return ear


async def default_bridge(reachy_mini, settings: dict, models_dir: Path, on_runner,
                         store: SettingsStore | None = None, control_key: str | None = None, attach=None) -> None:
    """`store`: the settings file the microphone switch keeps its volume to restore in (in memory only without).
    `control_key`: the key POST /api/microphone takes (BridgeService.control_key), sent with every heartbeat.
    `attach`: makes the robot (media.Robot) from `reachy_mini`; None: ReachyRobot.attach. Another body runs this same
    flow through it (the Kebbi host, D:/medcare-kebbi)."""
    # Deferred so the settings page works even if a dependency is still installing or broken.
    from medcare_reachy.bridge import dns_cache
    from medcare_reachy.bridge.app_client import AppClient
    from medcare_reachy.bridge.clips import ClipPlayer
    from medcare_reachy.bridge.lines import LINE_IDS, LineCache
    from medcare_reachy.bridge.media import ReachyRobot
    from medcare_reachy.bridge.microphone import DaemonMicrophone, MicrophoneSwitch
    from medcare_reachy.bridge.runner import MonitorStream, Runner
    from medcare_reachy.bridge.speech import Speaker
    from medcare_reachy.bridge.voice import DoneListener, server_stt

    from medcare_reachy.bridge.multimodal import ComputeGovernor, load_multimodal

    dns_cache.install()
    dns_cache.warm(settings["app_url"])   # resolve while the robot and its models start, off the bridge loop

    engine = emotion = governor = None
    if not settings.get("vision_on_server", True):
        # On-robot landmarks (~3 fps on a Pi 4): sessions stay below the server's recording rate.
        from medcare_reachy.bridge.vision import VisionEngine   # ONNX Runtime; no MediaPipe, no AES needed

        await asyncio.to_thread(models.verify_models, models_dir)
        engine = await asyncio.to_thread(VisionEngine, models_dir)
        log.info("[STARTUP] vision: landmarks on the robot (ONNX models in %s verified)", models_dir)
    else:
        log.info("[STARTUP] vision: landmarks on the server (the camera's frames are streamed to it)")
    if settings.get("multimodal_emotion", True):
        # Face from the bundled model, voice and words from the Hub (the machine's Hugging Face login), fused on
        # the robot while the governor keeps it there; otherwise the laptop scores the streamed frames.
        try:
            emotion = await asyncio.to_thread(load_multimodal, models_dir, settings["language"])
            log.info("[STARTUP] emotion: multimodal on, computed %s (face%s%s)", settings.get("emotion_compute", "auto"),
                     ", voice" if emotion.speech is not None else "", ", words" if emotion.text is not None else "")
        except Exception as exc:   # the dose flow doesn't depend on it
            log.exception("multimodal emotion is off: its models could not be loaded")
            log.warning("[STARTUP] emotion: multimodal off (%s: %s)", type(exc).__name__, exc)
        governor = ComputeGovernor(settings.get("emotion_compute", "auto"))
    elif engine is not None:
        from medcare_reachy.bridge.emotion import EmotionEngine   # face only, as 0.3.0 did

        emotion = await asyncio.to_thread(EmotionEngine, models_dir / models.EMOTION_MODEL)
        governor = ComputeGovernor("robot")
        log.info("[STARTUP] emotion: face only, on the robot (the Sense emotion setting is off)")
    else:
        log.info("[STARTUP] emotion: off (the Sense emotion setting is off); the server scores the streamed frames")
    robot = (attach or ReachyRobot.attach)(reachy_mini)
    log.info("[STARTUP] robot: connection handed over by the app runtime; media %s",
             "released by the SDK: camera, speaker and microphone are off until the daemon gives them back"
             if robot.media_released() else "held: camera, speaker and microphone")
    preload_moves(robot)   # off the chat: "[MOVES] library emotion ..." once read
    # The settings page saves 0 to MAX_SPEAKER_LEAD; a settings file edited by hand never puts more than that into the
    # SDK's playback queues (1 s each)
    speaker_lead = min(max(float(settings.get("speaker_lead_seconds", DEFAULT_SPEAKER_LEAD)), 0.0), MAX_SPEAKER_LEAD)
    log.info("[STARTUP] live voice: speaker lead %d ms%s", round(speaker_lead * 1000),
             " (just in time, as before 0.18.8)" if not speaker_lead else "")
    # 小慈 speaks only in the live voice (0.18.0, the user's request of 15 Nov 2026): no Matcha synthesis and no
    # Matcha WAVs; a line with no copy in the live voice is not said.
    clips = ClipPlayer(robot, CLIPS_DIR, settings["language"], wavs=MATCHA_VOICE)
    clips.audit()
    # A check-in turn Reachy answered with its 「嗯」 is followed, once handed over, by a thinking phrase.
    hear = getattr(emotion, "hear", None)
    voice = DoneListener(robot, settings["language"], think_aloud=clips.think_aloud, on_segment=hear)
    voice.start()
    speaker = Speaker(robot, matcha=MATCHA_VOICE)
    speaker.preload()
    log.info("[STARTUP] voice: %s; 'I finished' listener (its recogniser gets a line of its own, stt.py) %s",
             "Matcha removed: Reachy speaks only in the live voice (the server's copies and sentence clips)"
             if not MATCHA_VOICE else "check-in voice (Matcha-TTS) "
             + ("on" if speaker.available else "off (model files missing; see the warning above)"),
             "on" if voice.available else "off (model files missing; see the warning above)")
    ear = await wake_ear(voice)
    try:
        async with (AppClient(settings["app_url"], settings["device_token"]) as app,
                    DaemonMicrophone(robot.daemon_url) as daemon):
            # The Reachy card's microphone switch (quick fix 8): the daemon's microphone volume, 0 while it is off.
            microphone = MicrophoneSwitch(daemon, remembered=settings.get("mic_restore_volume"),
                                          remember=None if store is None else store.remember_mic_volume)
            lines = LineCache(LINES_DIR, app, settings["language"])
            clips.lines = lines   # every clip plays its kept copy in the live voice first, else the manifest WAV
            lines.refresh(LINE_IDS)   # the live voice's copies of Reachy's lines, brought up to date in the background
            log.info("[STARTUP] lines: the live voice's copies of Reachy's lines are kept in %s", lines.dir)
            # 「我吃完了」: each segment goes to the server's speech-to-text first, the robot's recogniser when that fails
            voice.cloud_stt = server_stt(app, asyncio.get_running_loop())
            follow, chat_follow = face_follower(robot, settings), chat_follower(robot, settings)
            log.info("[STARTUP] face following (independent of checkin_gestures): while a dose is watched %s; in a chat %s",
                     "on" if follow is not None else "off",
                     "on (the gaze, within ±25° yaw, 10° up to 12° down, at most 15°/s)" if chat_follow is not None
                     else "off")
            # The wake call (0.18.6, bridge/wake.py): armed only as the server's heartbeat answers allow
            wake = None
            if ear is not None:
                from medcare_reachy.bridge.wake import WakeCall

                wake = WakeCall(ear, app, language=settings["language"], listener=voice)
            try:
                runner = Runner(app=app, robot=robot, clips=clips, voice=voice, speaker=speaker,
                                language=settings["language"],
                                stream=MonitorStream(app, robot, engine, fps=float(settings["capture_fps"]),
                                                     emotion=emotion, governor=governor),
                                ack=settings.get("checkin_ack", True),
                                gestures=settings.get("checkin_gestures", True),
                                idle_moves=settings.get("idle_moves", True), speaker_lead=speaker_lead,
                                speech_wobble=settings.get("speech_wobble", True),
                                mood=emotion if hear is not None else None, follow=follow, chat_follow=chat_follow,
                                server_url=settings["app_url"], lines=lines, microphone=microphone,
                                control_key=control_key, wake=wake)
                on_runner(runner)
                from medcare_reachy.bridge.petting import PettingReaction

                petting = PettingReaction(robot, lambda: (
                    settings.get("checkin_gestures", True) and runner.slot is None and runner._wake_busy() is None
                    and wake is not None and wake.armed and ear.wants_audio()))
                runner.petting = petting
                voice.idle_touch = petting
                log.info("[PET] idle rubbing detector enabled; happy antennas while awake and microphone allowed")
                try:
                    await runner.run()
                finally:
                    voice.idle_touch = None
                    await petting.close()
            finally:
                voice.cloud_stt = None   # the listener's thread never asks a closed client (it decodes locally again)
                if wake is not None:
                    await wake.close()
                await lines.close()   # a refresh still waiting for the server ends here, not on the closed loop
    finally:
        voice.idle_ear = None
        if ear is not None:
            ear.stop()
        voice.stop()
        robot.close()   # stops any gesture; the app runtime keeps the connection
        if engine is not None:
            engine.close()


class BridgeService:
    def __init__(self, reachy_mini, store: SettingsStore, models_dir: Path = models.DEFAULT_DIR, bridge=None):
        self.reachy_mini = reachy_mini
        self.store = store
        self.models_dir = models_dir
        # The key of the card's microphone button (web.py POST /api/microphone, quick fix 9): made at the app's start,
        # kept in memory only and never logged; every heartbeat sends it with the address the server calls.
        self.control_key = secrets.token_urlsafe(32)
        # The real bridge keeps the microphone's volume to restore in this service's settings file.
        self.bridge = bridge if bridge is not None else functools.partial(default_bridge, store=store,
                                                                          control_key=self.control_key)
        self._lock = threading.Lock()
        # The settings page's requests run on a thread pool, so two restarts can overlap (a double click, or Save
        # right after Restart). Interleaved, they once left two bridges driving the same robot.
        self._restart_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_requested = False   # stop() was called for the tracked thread, maybe before it had a runner
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner = None
        self._state = "connecting_robot" if reachy_mini is None else "stopped"
        self._detail = "Connecting to the robot…" if reachy_mini is None else ""
        self._since = time.time()

    # ── lifecycle ──
    def attach(self, reachy_mini) -> None:
        """The runtime hands over the robot connection after the settings page is already up."""
        with self._lock:
            self.reachy_mini = reachy_mini
            if self._state == "connecting_robot":
                self._set("stopped", "")

    def start(self) -> None:
        with self._lock:
            if self.reachy_mini is None:
                return   # settings are saved; run() starts the bridge once the robot is attached
            if self._thread and self._thread.is_alive():
                # Never two bridges on one robot: the tracked one is still running, or still stopping.
                log.warning("a bridge thread is still running; not starting a second one")
                return
            settings = self.store.load()
            log.info("[STARTUP] settings: %s (server %s, robot key %s)", self.store.path, settings["app_url"] or "-",
                     "yes" if settings["device_token"] else "no")
            if not SettingsStore.configured(settings):
                self._set("not_configured", "Enter the server address and robot key on this page.")
                return
            self._set("starting", "Connecting to the server…")
            self._stop_requested = False
            self._thread = threading.Thread(target=self._thread_main, args=(settings,),
                                            name="medcare-bridge", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 15.0) -> None:
        with self._lock:
            thread, loop, runner = self._thread, self._loop, self._runner
            self._stop_requested = True   # a bridge still starting has no runner to signal yet: _on_runner stops it
        if loop and runner:
            loop.call_soon_threadsafe(runner.request_shutdown)
        if thread:
            thread.join(timeout)
        with self._lock:
            if thread is not None and thread.is_alive():
                # Keep tracking it: a forgotten live bridge once kept running beside its replacement. start()
                # refuses until it has ended, and its own exit then sets the state.
                log.warning("bridge thread did not stop within %.0f s; a new one starts only after it ends", timeout)
                self._set("stopping", "The previous connection is still closing. Press Restart in a moment.")
                return
            if self._thread is not thread:
                return   # start() ran meanwhile (the app starting up): the new bridge is the tracked one
            self._thread = None
            if self._state not in ("error", "not_configured", "connecting_robot"):
                self._set("stopped", "")

    def restart(self) -> None:
        with self._restart_lock:   # one restart at a time (see __init__)
            self.stop()
            self.start()

    def _current(self) -> bool:
        """Whether the calling bridge thread is the service's one. stop() keeps tracking a bridge thread until it
        has ended, so this guards against a thread the service no longer tracks."""
        return self._thread is threading.current_thread()

    def _thread_main(self, settings: dict) -> None:
        loop = asyncio.new_event_loop()
        with self._lock:
            self._loop = loop
        try:
            loop.run_until_complete(self.bridge(self.reachy_mini, settings, self.models_dir, self._on_runner))
            with self._lock:
                if self._current():
                    self._set("stopped", "")
        except models.ModelError as exc:
            log.error("%s", exc)
            with self._lock:
                if self._current():
                    self._set("error", str(exc))
        except Exception as exc:   # surfaced on the settings page; the app itself keeps running
            log.exception("bridge stopped with an error")
            with self._lock:
                if self._current():
                    self._set("error", f"{type(exc).__name__}: {exc}")
        finally:
            loop.close()
            with self._lock:
                if self._current():
                    self._loop = None
                    self._runner = None

    def _on_runner(self, runner) -> None:
        with self._lock:
            if not self._current():
                return
            self._runner = runner
            stop_now = self._stop_requested
            if not stop_now:
                self._set("running", "Waiting for a medication reminder from the server.")
        if stop_now:
            runner.request_shutdown()   # stop() came while this bridge was still starting: it had no runner then

    def _set(self, state: str, detail: str) -> None:
        self._state, self._detail, self._since = state, detail, time.time()

    # ── a test of the body language on the real robot (web.py POST /api/express) ──
    def express(self, affect: str | None, move: str | None, seconds: float = 6.0) -> dict:
        """Show a posture and one recorded emotion move on the idle robot, the way the live chat's `express` does
        (bridge/live.py), on a thread of its own: wake, the neutral pose, the posture with the speaking gesture, the
        move, `seconds` of the posture, then back to neutral and to sleep. ServiceBusy while a session runs."""
        with self._lock:
            runner = self._runner
        if runner is None or runner.robot is None:
            raise ServiceBusy("the bridge is not running")
        from medcare_reachy.bridge.gestures import AFFECTS

        if affect not in (None, "", *AFFECTS):
            raise ServiceBusy(f"unknown affect {affect!r}: " + ", ".join(AFFECTS) + " or null")
        hold = max(1.0, min(20.0, float(seconds)))
        robot = runner.robot
        if not runner.hold_motion("express"):
            raise ServiceBusy("robot motion or task polling is busy; try again when the robot is idle")

        def show() -> None:
            log.info("[EXPRESS] test: affect=%s move=%s for %.0f s", affect or "-", move or "-", hold)
            try:
                robot.wake()
                robot.hold_head()
                robot.express(affect or None)
                robot.gesture("speak")
                if move:
                    time.sleep(1.5)
                    outcome = robot.play_move("emotion", move, lambda: False)
                    log.info("[EXPRESS] test: move %s %s", move, outcome)
                    robot.gesture("speak")
                time.sleep(hold)
                robot.gesture(None)
                robot.express(None)
                time.sleep(2.5)
                robot.sleep()
            except Exception:
                log.exception("[EXPRESS] test failed")
            finally:
                runner.release_motion()

        try:
            threading.Thread(target=show, name="medcare-express-test", daemon=True).start()
        except BaseException:
            runner.release_motion()
            raise
        return {"status": "started", "affect": affect or None, "move": move, "seconds": hold}

    # ── the Reachy card's microphone button (web.py POST /api/microphone, quick fix 9) ──
    def petting_test(self) -> dict:
        """Run the guarded antenna reaction once on the bridge loop for calibration."""
        with self._lock:
            runner, loop = self._runner, self._loop
        petting = getattr(runner, "petting", None)
        if petting is None or loop is None or not petting.allowed():
            raise ServiceBusy("petting test requires an idle robot and microphone permission")
        loop.call_soon_threadsafe(petting._start)
        return {"status": "started"}

    def control_allowed(self, authorization: str | None) -> bool:
        """Whether an Authorization header is "Bearer <this app's control key>" (compared in constant time)."""
        scheme, _, key = (authorization or "").partition(" ")
        return scheme.lower() == "bearer" and secrets.compare_digest(key.strip().encode(), self.control_key.encode())

    def set_microphone(self, muted: bool) -> dict:
        """The switch applied at once on the bridge's loop (bridge/microphone.py MicrophoneSwitch.press, under the lock
        the heartbeat takes), also while a reminder or a chat runs. {"muted", "volume"}: the daemon's volume after the
        change, None when it could not be read. MicrophoneUnavailable "bridge_not_running" (no bridge running, or one
        without a switch) or "daemon_unavailable" (the daemon could not take it, or no answer in PRESS_WAIT_SECONDS:
        the press still ends on the loop)."""
        with self._lock:
            runner, loop = self._runner, self._loop
        microphone = getattr(runner, "microphone", None)
        if loop is None or microphone is None:
            raise MicrophoneUnavailable("bridge_not_running")
        from medcare_reachy.bridge.microphone import DaemonUnavailable

        press = microphone.press(muted)
        try:
            future = asyncio.run_coroutine_threadsafe(press, loop)
        except RuntimeError:   # the loop closed meanwhile (a restart)
            press.close()
            raise MicrophoneUnavailable("bridge_not_running") from None
        try:
            volume = future.result(PRESS_WAIT_SECONDS)
        except concurrent.futures.CancelledError:   # the bridge stopped meanwhile
            raise MicrophoneUnavailable("bridge_not_running") from None
        except (DaemonUnavailable, concurrent.futures.TimeoutError):
            raise MicrophoneUnavailable("daemon_unavailable") from None
        return {"muted": muted, "volume": volume}

    # ── status for the settings page ──
    def status(self) -> dict:
        with self._lock:
            runner = self._runner
            status = {"state": self._state, "detail": self._detail, "since": self._since}
        if runner is not None:
            slot = runner.slot
            server = runner.server_status()
            status.update({
                "robot_reachable": runner.robot_reachable,
                "camera_fps": round(runner.stream.camera_fps(), 1),
                "landmark_fps": round(runner.stream.landmark_fps(), 1),
                "vision_fps": round(runner.stream.vision_fps(), 1),
                "emotion": getattr(runner.stream, "emotion_status", lambda: None)(),
                "missing_clips": runner.clips.missing_count,
                # which model turns speech into text on the robot (stt.py), and why it is not SenseVoice
                "speech_to_text": getattr(getattr(runner, "voice", None), "stt_status", lambda: None)(),
                "slot_state": getattr(slot, "state", None) if slot else None,
                "task_id": slot.task.get("task_id") if slot else None,
                "server": server,   # robot_reachable is the robot daemon; this is the MedAiCarePlus server
                # the wake call (0.18.6), read only: whether 小慈 listens for its name now, and why (not)
                "wake": runner.wake.status() if getattr(runner, "wake", None) is not None else None,
            })
            lost = server["unreachable_for_seconds"]
            if slot is not None:
                status["detail"] = STEP_TEXT.get(getattr(slot, "state", ""), "Working on a medication reminder.")
            elif status["state"] == "running" and lost is not None and lost >= SERVER_LOST_SECONDS:
                # Computed here, never stored: the waiting line is back as soon as the server answers again.
                status["detail"] = (f"Cannot reach the server at {server['url']} ({server['last_error']}) for "
                                    f"{lost:.0f} s.")
            elif status["state"] == "running" and server.get("state") == "not_authorised":
                # It answers, but never leases this robot a task (another computer's server, a revoked key).
                status["detail"] = (f"The server at {server['url']} refuses this robot's key ({server['last_error']}): "
                                    "pair the robot again with this server.")
        else:
            status["server"] = dict(NO_SERVER)
        return status
