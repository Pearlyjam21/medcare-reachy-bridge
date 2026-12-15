"""Robot facade: camera frames, prerecorded audio, head motion, check-in gestures.

`reachy_mini` (and its GStreamer/WebRTC stack) is imported lazily so tests and the
video backend never need it.
"""

import logging
import math
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from medcare_reachy.bridge import audio_format, moves
from medcare_reachy.bridge.gestures import RECENTER_SECONDS, Gestures, Pose

log = logging.getLogger(__name__)

FRAME_WIDTH, FRAME_HEIGHT = 640, 480
SCAN_YAWS_DEG = (0, 25, 40, 25, 0, -25, -40, -25)   # gentle sweep while searching
# A stepped sweep for the whole medicine search, starting at the seat (0.18.26). Its pace follows the search time set
# on the dashboard (14 Dec 2026): medicine_sweep is the only place that decides it. After each 20° step the head stays
# still MEDICINE_SCAN_HOLD_SECONDS, whatever the pace, so that a face can be recognised: the server checks faces every
# 0.5 s and 90 % of its answers came within 0.73 s (robot log, 14 Dec 2026).
MEDICINE_SCAN_YAWS_DEG = (0, 20, 40, 20, 0, -20, -40, -20)
MEDICINE_SCAN_NARROW_YAWS_DEG = (0, 20, 0, -20)   # a search too short for the whole sweep still sees both sides
MEDICINE_SCAN_HOLD_SECONDS = 1.2
MEDICINE_SCAN_MOVE_SECONDS = (0.8, 2.0)   # a 20° step: the fastest (25°/s on average) and the gentlest
MEDICINE_SCAN_STEPS = 12                  # the steps to fit in one search: one and a half whole sweeps


def medicine_sweep(search_seconds: float) -> tuple[tuple[int, ...], float]:
    """The medicine search's sweep for this much search time: (yaws, seconds one step moves)."""
    fastest, gentlest = MEDICINE_SCAN_MOVE_SECONDS
    move = min(gentlest, max(fastest, search_seconds / MEDICINE_SCAN_STEPS - MEDICINE_SCAN_HOLD_SECONDS))
    whole = len(MEDICINE_SCAN_YAWS_DEG) * (move + MEDICINE_SCAN_HOLD_SECONDS) <= search_seconds
    return (MEDICINE_SCAN_YAWS_DEG if whole else MEDICINE_SCAN_NARROW_YAWS_DEG), move


NEUTRAL_ANTENNAS = (-0.1745, 0.1745)   # rad, [right, left]: reachy_mini's INIT_ANTENNAS_JOINT_POSITIONS (~10° off)
# Where a gesture starts from, by how far the measured pose is from the neutral pose (`_start_pose`, which logs
# each measurement as "gesture from the pose measured ... off neutral"):
# - within NEUTRAL_TOLERANCE, from the neutral pose itself. Idle near it on 3 Oct 2026 (motors on), the robot
#   measured its head 3.6° and 4.4 mm off, its body 0.2° and its antennas 0.6°.
# - within RECENTER_LIMIT and with the motors on, from the pose measured, easing back to the neutral pose over
#   gestures.RECENTER_SECONDS. At the check-in of 3 Oct 14:53 the head measured 8.6° (3.8 mm) off, and the single
#   8° limit of 0.5.2 kept Reachy still for the whole conversation.
# - further, or with the motors off or in an unknown state: none until the next goto to the neutral pose. A head
#   that fell with the motors off is up to ~24° and ~44 mm off (the sleep pose); so is a head someone holds.
# Provisional (the robot's journal could not be read): re-derive both from those log lines.
NEUTRAL_TOLERANCE = {"head_deg": 4.5, "head_mm": 6.0, "body_deg": 1.5, "antenna_deg": 3.0}
RECENTER_LIMIT = {"head_deg": 15.0, "head_mm": 20.0, "body_deg": 8.0, "antenna_deg": 30.0}
DAEMON_PORT = 8000
MEDIA_STATUS_TIMEOUT = 2.0   # seconds: the camera watchdog logs the daemon's media status with every stall
RESTORE_RETRY_SECONDS = 60.0   # restore_media(): while the daemon refuses, ask again at most this often
RECORDING_RETRY_SECONDS = 5.0  # get_audio(): after the microphone failed to start, try again this often
LIVE_RATE = 16000   # the live chat's audio (bridge/live.py): the robot's own rate, so the SDK needs no resampling
# stop_live_audio(): the SDK still plays what the live chat pushed last, about 0.17 s through its pipeline plus its
# 50 ms sink buffer (audio_gstreamer.py PLAYBACK_SINK_BUFFER_TIME_US); the next clip waits that out, and from 0.18.8
# also what the chat pushed ahead of its last block (live.SPEAKER_LEAD_SECONDS) that is not played yet.
LIVE_TAIL_SECONDS = 0.3
# The SDK keeps its playback timestamps continuous from one push to the next, unless a push comes more than this
# long after the end of the previous block (reachy_mini 1.8.3 audio_base.AudioBase.GAP_RESET_NS): then it starts the
# timeline afresh at the pipeline's running time. Blocks that fall behind by less than this stay behind for good,
# and the speaker drops every one of them once the lag passes its ~100 ms of latency. Measured on 13 Oct 2026
# through the ALSA loopback: after a 105-150 ms stall of the live chat's loop the rest of the chat was silent (the
# chats of 19:56 and 22:43 that day); after a 300 ms stall the SDK re-anchored and the sound came back.
# fill_live_audio() covers such a gap with silence, so the next block is on time again.
LIVE_PTS_RESYNC_SECONDS = 0.2
# The SDK's recorded moves (reachy_mini.motion.recorded_move.RecordedMoves): Hugging Face datasets the daemon keeps
# in its cache on the robot. "dance": 19 moves of 1.8-5 s (chicken_peck, jackson_square, side_to_side_sway...);
# "emotion": Pollen's 85 emotion moves of 2-20 s with their own sounds (downcast1, calming1, cheerful1...), played
# here without the sounds. The emotion cache held empty files on 13 Oct 2026 until it was downloaded again.
MOVE_LIBRARIES = {"dance": "pollen-robotics/reachy-mini-dances-library",
                  "emotion": "pollen-robotics/reachy-mini-emotions-library"}
DANCE_LIBRARY = MOVE_LIBRARIES["dance"]
DANCE_RATE_HZ = 100.0        # how often a move's trajectory is sent (the SDK's play_move plays at 100 Hz)
DANCE_START_SECONDS = 0.5    # the goto to a move's first pose before its trajectory starts
# A goto (set_head and hold_head, an emote's goto, a recorded move's first goto) turns the head at this mean speed at
# most (°/s; the SDK's minimum-jerk goto peaks at 1.875 times it, ~75°/s), measured from where the head is: from
# 0.18.5 a goto may start from the chat's turned gaze (up to ~28° away), and the emotes' fixed durations were made for
# a start at the front (applaud_cheer's 0.28 s from yaw 25°, pitch 12° peaked near 200°/s). 40, not lower: every
# emote goto from the front keeps its designed duration even with the robot's steady ~4.8° offset at rest (the
# fastest, alert_attention's first, ~37°/s with it); only a goto from a turned head is slowed.
GOTO_MAX_DEG_PER_S = 40.0
# Small idle movements (idle_move, 0.18.2): none while Reachy's speaker makes sound or within IDLE_AFTER_SOUND_SECONDS
# of it (a clip's end; a block of the live chat louder than LIVE_SOUND_LEVEL, live.ONSET_LEVEL), nor within
# IDLE_AFTER_MOVE_SECONDS of any other move (a goto: wake, hold_head, an emote, a recorded move's end; a face-follow
# turn; a family call's look), and none at all after a motor fault until the robot wakes again.
IDLE_AFTER_SOUND_SECONDS = 3.0
IDLE_AFTER_MOVE_SECONDS = 5.0
ONSET_LEVEL = 120   # PCM16 peak above this makes sound (TCU session.py:561); needed locally for each block
LIVE_SOUND_LEVEL = ONSET_LEVEL / 32768
# Whether a motor error stops 小慈's motion until her next wake (_note_fault, _daemon_fault). The user turned it off on
# 8 Dec 2026 ("you turn off the motor fault checker its okay"): on 7 Dec it stopped her at her own movements and then
# refused the sleep move, so she stayed standing after goodbye, and at the 9 Dec demo people may pull her antennas.
# False: a motor error is logged (one WARNING per kind until the next wake) and nothing is refused; a motion call that
# fails still raises to its caller, and the gesture stream still ends on a failed target. True brings the check back.
MOTOR_FAULT_CHECK = False


class Robot(Protocol):
    def get_frame(self) -> np.ndarray | None: ...        # BGR 640x480, or None when no new frame
    def get_camera_frame(self) -> np.ndarray | None: ...   # the camera's own BGR frame (any size), or None
    def get_audio(self) -> tuple[np.ndarray, int] | None: ...   # microphone samples since the last call, rate
    def play_clip(self, path: Path, wait: bool = True, should_stop=None) -> bool: ...
    def stop_clip(self) -> None: ...
    def set_head(self, pose: np.ndarray) -> None: ...
    def hold_head(self) -> None: ...
    def look_around(self, step: int, search_seconds: float | None = None) -> None: ...
    def wake(self) -> None: ...
    def sleep(self) -> None: ...
    def is_reachable(self) -> bool: ...
    def restore_media(self) -> bool: ...   # ask for released media back (speaker, microphone, camera); never raises
    def gesture(self, mode: str | None) -> None: ...   # check-in body language: "think", "speak", None (still)
    # The live chat (bridge/live.py) owns the speaker from start_live_audio() to stop_live_audio(); no clip plays then.
    def start_live_audio(self) -> bool: ...   # False: no speaker now
    def push_audio(self, samples: np.ndarray) -> bool: ...   # one block, float32 mono at LIVE_RATE, not waited for
    def fill_live_audio(self) -> float: ...   # the chat's loop fell behind: silence for the gap; the seconds pushed
    def clear_live_audio(self) -> None: ...   # drop what the speaker still has queued
    def stop_live_audio(self) -> None: ...
    def enable_speech_wobble(self, chat_id=None) -> bool: ...
    def disable_speech_wobble(self, why="chat ended") -> bool: ...
    # The GPT-Live agent's dances and emotion moves (bridge/reachy_hardware.py): the SDK's recorded moves.
    def move_names(self, library: str) -> dict[str, str]: ...   # {name: description} the library has here; {}
    def play_move(self, library: str, name: str, should_stop) -> str: ...   # blocking: "completed" / "cancelled"
    def express(self, affect: str | None) -> None: ...   # a sustained posture under the gestures (gestures.AFFECTS)
    def react(self, variant: str) -> None: ...   # a little reaction to side talk (gestures.PULSES), 0.15.1
    def footing(self, side: int | None) -> None: ...   # the bystander posture (-1, 0, 1) or None, 0.15.1
    def look(self, yaw_deg: float, pitch_deg: float, antennas_deg: tuple[float, float]) -> None: ...   # a call, 0.15.2
    def idle_move(self, variant: str, side: int = 1) -> bool: ...   # a small idle movement (gestures.IDLES), 0.18.2
    def calm_idle(self) -> None: ...   # an idle movement under way fades out
    # The chat's face following (0.18.5, bridge/follow.py ChatFollower): the gesture stream's gaze, never a goto.
    def gaze_angles(self, u: float, v: float) -> tuple[float, float] | None: ...   # (yaw, pitch) that looks at it
    def start_gaze(self, *, max_speed: float, limits) -> tuple[float, float] | None: ...
    def set_gaze(self, yaw_deg: float, pitch_deg: float) -> bool: ...   # False: refused, nothing moves
    def release_gaze(self) -> bool: ...   # back to the front at the gaze's pace; False: refused (never a goto)
    def gaze_moving(self) -> bool: ...   # the gaze is still on its way


def camera_crop_box(width: int, height: int) -> tuple[int, int]:
    """Left offset and width of the camera's 4:3 centre (full width for narrow frames).

    Needed locally so frame encoding and face-following use the same camera pixels.
    """
    crop_width = min(width, int(height * 4 / 3))
    return (width - crop_width) // 2, crop_width


def crop_4_3(frame: np.ndarray) -> np.ndarray:
    """Centre-crop a wide frame to 4:3 and resize to 640x480 (spec 00 §6 M2)."""
    height, width = frame.shape[:2]
    x, crop_width = camera_crop_box(width, height)
    if width > crop_width:
        frame = frame[:, x:x + crop_width]
    if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
        from PIL import Image   # Pillow, not OpenCV: nothing on the robot needs OpenCV

        resized = Image.fromarray(np.ascontiguousarray(frame)).resize(
            (FRAME_WIDTH, FRAME_HEIGHT), Image.Resampling.BOX)
        frame = np.asarray(resized)
    return frame


def head_pose(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """4x4 head pose, same convention as reachy_mini.utils.create_head_pose (extrinsic xyz, degrees).

    Positive pitch looks down, positive roll tilts the head to the robot's left.
    """
    yaw, pitch, roll = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    pose = np.eye(4)
    pose[:3, :3] = rz @ ry @ rx
    return pose


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV -> mono float32 in [-1, 1], sample rate."""
    with open(str(path), "rb") as source:
        return audio_format.decode_wav(source, error_message=f"{path}: only 16-bit PCM clips are supported")


def thinking_move():
    """Pollen's "inquiring3", which Reachy's thinking starts with (gestures.py); None (the sway alone) when it can't
    be loaded."""
    try:
        return moves.load(moves.THINKING_MOVE)
    except Exception as exc:   # a missing or altered file costs the move, never the gestures
        log.warning("thinking move unavailable, Reachy only sways while thinking: %r", exc)
        return None


def _beyond(off: dict, limits: dict) -> dict:
    """The measured offsets over their limit, rounded for the log."""
    return {name: round(value, 1) for name, value in off.items() if value > limits[name]}


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target or len(samples) == 0:
        return samples
    count = max(1, round(len(samples) * target / rate))
    positions = np.linspace(0, len(samples) - 1, count)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)


class ReachyRobot:
    """Reachy Mini Wireless over the SDK's WebRTC media backend."""

    CHUNK = 1024

    def __init__(self, host: str):
        self.host = host
        self._mini = None
        self._daemon_status_failed = False  # media_status(): one log per outage and recovery
        self._owned = True              # False when a Reachy Mini app runtime owns the connection
        daemon_host = "127.0.0.1" if host == "localhost" else host
        self.daemon_url = f"http://{daemon_host}:{DAEMON_PORT}"   # the robot's own daemon (also bridge/microphone.py)
        self._media_status_url = f"{self.daemon_url}/api/media/status"
        self._lock = threading.Lock()   # audio: the SDK is driven from worker threads
        self._quiet_at = 0.0            # when the last clip handed to the speaker has finished playing
        self._restore_failing = False   # restore_media(): the daemon refused, already logged for this streak
        self._restore_retry_at = 0.0    # restore_media(): when a refused streak may ask the daemon again
        self._now = time.monotonic      # clock for restore_media()'s retry pace (tests replace it)
        self._recording_media = None    # get_audio(): the media manager whose microphone this app has started
        self._recording_retry_at = 0.0  # get_audio(): after a failed start, when to try again
        self._recording_failed = False  # get_audio(): a failed start is already logged
        # push_audio(): when the SDK's playback timeline (its continuous timestamps) expects the next block, on
        # self._now; None once start_playing() or clear_player() made the next push anchor it afresh
        self._live_next_at: float | None = None
        self._live_block = 0.0          # push_audio(): the length of the last block pushed (seconds)
        self._libraries: dict = {}      # the SDK's RecordedMoves by MOVE_LIBRARIES key, loaded on first use
        # ... one load at a time: the bridge's preload at its start (service.preload_moves, 0.18.8) and a chat's first
        # move never both read a library
        self._library_lock = threading.Lock()
        self._awake = False             # only a successful app wake, invalidated before every sleep
        self._dancing = False           # play_move() runs: gaze and gestures leave the servos to it
        # idle_move(): a motor fault (an SDK motion call that raised, or the daemon reporting a backend error) stops
        # every idle move until the next successful wake(); when Reachy's speaker last made sound in a live chat, and
        # when the last other move ended (time.monotonic)
        self._motion_fault: str | None = None
        self._fault_lock = threading.Lock()
        self._wobble_lock = threading.RLock()   # enabling and a motor fault may arrive on different workers
        self._speech_wobble = False
        # From 0.18.5 the fault also stops every goto (set_head, hold_head, goto, look_around), the dose's face
        # following, the chat's gaze and a recorded move, until the next successful wake(): one WARNING per
        # fault for those refusals (the fault's own WARNING comes first)
        self._refusal_logged: str | None = None
        self._ignored_logged: set[str] = set()   # without MOTOR_FAULT_CHECK: the kinds of motor error logged since wake
        # _daemon_fault(): the daemon's count of motor communication errors in its last stats period
        # (backend_status.control_loop_stats["nb_error"], reachy_mini 1.8.3 daemon/backend/robot/backend.py), as last
        # read; None until read (the first read after attach() or wake() sets it)
        self._loop_errors_seen: int | None = None
        self._sound_at: float | None = None
        self._moved_at: float | None = None
        # Gestures start only after hold_head() and stop for every other move (wake, sleep, look_around, close).
        # A head that sagged while the face was followed is a motor fault for every motion (0.18.5).
        self._gestures = Gestures(self._send_gesture, ready=self._motors_on, start_from=self._start_pose,
                                  move=thinking_move(), fault=self._idle_fault, motors_enabled=self._motors_enabled,
                                  measure=self._measured_gaze,
                                  on_sag=lambda reason: self._note_fault("the head sagged while the face was followed",
                                                                         reason))

    @classmethod
    def attach(cls, mini) -> "ReachyRobot":
        """Use a connection the Reachy Mini app runtime already opened (and will close)."""
        robot = cls(host="localhost")
        robot._mini = mini
        robot._owned = False
        return robot

    def connect(self) -> None:
        from reachy_mini import ReachyMini   # lazy: pulls in GStreamer

        mini = ReachyMini(host=self.host, media_backend="webrtc")
        mini.__enter__()
        self._mini = mini
        log.info("connected to Reachy Mini at %s", self.host)

    def close(self) -> None:
        self.disable_speech_wobble("shutdown")
        self._gestures.halt()   # a bridge that stops must not leave a gesture streaming
        if self._mini is not None and self._owned:
            try:
                self._mini.__exit__(None, None, None)
            finally:
                self._mini = None

    def is_reachable(self) -> bool:
        if self._mini is None:
            try:
                self.connect()
            except Exception as exc:   # SDK raises assorted connection errors
                log.warning("robot unreachable: %r", exc)
                return False
        return self._mini is not None and self.media_status() is not None

    def get_frame(self) -> np.ndarray | None:
        frame = self.get_camera_frame()
        return None if frame is None else crop_4_3(frame)

    def _media(self):
        """The SDK's media manager now, or None: no connection, or this app's media is released (during a camera
        recovery, or after one whose acquire failed; the SDK would log a warning on every call then).

        acquire_media() replaces the manager, so it is looked up on every call, never kept.
        """
        if self._mini is None or getattr(self._mini, "media_released", False):
            return None
        return self._mini.media

    def get_camera_frame(self) -> np.ndarray | None:
        """The camera's 1280x720 BGR frame, or None when no new one came within ~20 ms.

        The daemon shares the camera with apps at its own rate: 10 fps on reachy_mini 1.11 (IPC_FPS), whatever
        this app asks for; every frame of its 30 fps camera on 1.8.3, what the robot runs since its reset of
        12 Oct 2026 (runner.INTAKE_FPS).
        """
        media = self._media()
        return None if media is None else media.get_frame()

    def get_audio(self) -> tuple[np.ndarray, int] | None:
        """The microphone samples received since the last call (float32) and their rate, or None."""
        media = self._media()
        if media is None:
            return None
        self._ensure_recording(media)
        samples = media.get_audio_sample()
        if samples is None or len(samples) == 0:
            return None
        return np.asarray(samples, dtype=np.float32), int(media.get_input_audio_samplerate())

    def _ensure_recording(self, media) -> None:
        """Start the SDK's microphone pipeline once per media manager (acquire_media() builds a new one).

        Reachy Mini SDK 1.8.3, which the robot came back with after its reset on 12 Oct 2026, keeps the microphone
        in a pipeline of its own that runs only after start_recording(), and nothing else calls it: every read was
        empty, so neither 「我吃完了」 nor a check-in was ever heard. Starting it again is harmless (it only sets the
        pipeline playing). A failed start is logged once and tried again after RECORDING_RETRY_SECONDS."""
        if self._recording_media is media:
            return
        now = self._now()
        if now < self._recording_retry_at:
            return
        try:
            media.start_recording()
        except Exception:
            if not self._recording_failed:
                log.exception("the microphone did not start; trying again every %.0f s", RECORDING_RETRY_SECONDS)
            self._recording_failed = True
            self._recording_retry_at = now + RECORDING_RETRY_SECONDS
            return
        if self._recording_failed:
            log.info("the microphone started")
        self._recording_media, self._recording_failed, self._recording_retry_at = media, False, 0.0

    def play_clip(self, path: Path, wait: bool = True, should_stop=None) -> bool:
        """Play a WAV, blocking for its length; `wait=False` returns as soon as it is handed to the speaker.

        A clip never starts while the previous one is still playing: the SDK's start_playing() restarts the
        stream's timestamps, so overlapping clips would clip or mix.
        """
        media = self._media()
        if media is None:
            return False
        self._gestures.calm()   # an idle move under way fades out: never one while Reachy speaks
        samples, rate = read_wav(Path(path))
        out_rate = int(media.get_output_audio_samplerate())
        samples = resample(samples, rate, out_rate)
        seconds = len(samples) / out_rate
        with self._lock:
            time.sleep(max(0.0, self._quiet_at - time.monotonic()))
            if should_stop is not None and should_stop():
                return False
            media = self._media()   # a camera recovery may have replaced the manager while this waited
            if media is None:
                return False
            media.start_playing()
            self._live_next_at = None   # start_playing() anchors the SDK's timeline afresh at the next push
            for start in range(0, len(samples), self.CHUNK):
                media.push_audio_sample(samples[start:start + self.CHUNK])
            self._quiet_at = time.monotonic() + seconds
        if wait:
            # Playback is asynchronous in the SDK; keep the robot quiet for the clip's length.
            time.sleep(seconds)
        return True

    # ── the live chat's speaker (bridge/live.py) ─────────────────────────
    def start_live_audio(self) -> bool:
        """Start the speaker for a live chat, which owns it until stop_live_audio(): the SDK's start_playing() once,
        after any clip still playing, then push_audio() blocks paced by the chat. False when this app has no media."""
        with self._lock:
            time.sleep(max(0.0, self._quiet_at - time.monotonic()))   # never cut a clip short
            media = self._media()
            if media is None:
                return False
            media.start_playing()
            self._live_next_at = None
        return True

    def _follow_timeline(self, seconds: float) -> None:
        """Keep step with the SDK's playback timeline across a push of `seconds` of audio: it continues from the
        previous block unless the push comes LIVE_PTS_RESYNC_SECONDS after that block's end (then it starts afresh,
        at now)."""
        now = self._now()
        if self._live_next_at is None or now - self._live_next_at > LIVE_PTS_RESYNC_SECONDS:
            self._live_next_at = now
        self._live_next_at += seconds
        self._live_block = seconds

    def push_audio(self, samples: np.ndarray) -> bool:
        """One block of the live chat's audio (float32 mono at LIVE_RATE), handed to the speaker without waiting: the
        SDK plays pushed blocks back to back, so the caller paces them. False when this app has no media. A block
        with sound (above LIVE_SOUND_LEVEL) fades out an idle move under way and holds the next one back
        (IDLE_AFTER_SOUND_SECONDS), counted from when it is heard: its place on the SDK's timeline, which the chat's
        speaker lead (0.18.8) puts up to live.SPEAKER_LEAD_MAX_SECONDS after the push."""
        samples = np.asarray(samples, dtype=np.float32)
        sound = bool(samples.size) and float(np.abs(samples).max()) > LIVE_SOUND_LEVEL
        if sound:
            self._sound_at = time.monotonic()
            self._gestures.calm()
        with self._lock:
            media = self._media()
            if media is None:
                return False
            out_rate = int(media.get_output_audio_samplerate())
            self._follow_timeline(len(samples) / LIVE_RATE)
            if sound:
                self._sound_at += max(0.0, self._live_next_at - self._live_block - self._now())
            media.push_audio_sample(resample(samples, LIVE_RATE, out_rate))   # 16 kHz on the robot: no change
        return True

    def fill_live_audio(self) -> float:
        """The live chat's loop fell behind its clock (live.py LATE_RESET_SECONDS): push silence for the time the
        SDK's timeline is behind now, so the next block is on time again, and return those seconds. 0.0 when the
        timeline is not behind, or behind by more than LIVE_PTS_RESYNC_SECONDS (the SDK starts it afresh by itself at
        the next push), or without media."""
        with self._lock:
            media = self._media()
            if media is None or self._live_next_at is None:
                return 0.0
            lag = self._now() - self._live_next_at
            if lag <= 0.0 or lag > LIVE_PTS_RESYNC_SECONDS:
                return 0.0
            count = int(lag * LIVE_RATE)
            out_rate = int(media.get_output_audio_samplerate())
            media.push_audio_sample(resample(np.zeros(count, np.float32), LIVE_RATE, out_rate))
            self._live_next_at += count / LIVE_RATE
            return count / LIVE_RATE

    def clear_live_audio(self) -> None:
        """Drop what the speaker still has queued (the live chat's flush), with the SDK's clear_player(). In reachy_mini
        1.11.0 that call is on the media manager's audio object (the manager has none): GStreamerAudio pauses its one
        pipeline, flushes the player and plays again (and anchors its timeline afresh). Does nothing without media."""
        with self._lock:
            media = self._media()
            clear = getattr(getattr(media, "audio", None), "clear_player", None)
            if clear is not None:
                clear()
                self._live_next_at = None

    def stop_live_audio(self) -> None:
        """The live chat is over. Never the SDK's stop_playing(): GStreamerAudio keeps the microphone and the speaker in
        one pipeline, which stop_playing() sets to NULL, and the speech listener would then hear nothing. The next clip
        starts the playback itself (play_clip) and waits LIVE_TAIL_SECONDS for the audio the chat pushed last, and
        longer by what the SDK's timeline still holds beyond that block (the chat's speaker lead, 0.18.8): its
        start_playing() would put the clip's timestamps before them. A chat that pushed just in time waits as before."""
        with self._lock:
            ahead = 0.0
            if self._live_next_at is not None:
                ahead = max(0.0, self._live_next_at - self._now() - self._live_block)
            self._quiet_at = max(self._quiet_at, time.monotonic() + LIVE_TAIL_SECONDS + ahead)

    def media_status(self) -> dict | None:
        """The daemon's GET /api/media/status ({"available", "released", "no_media"}), or None on any error."""
        try:
            response = httpx.get(self._media_status_url, timeout=MEDIA_STATUS_TIMEOUT)
            response.raise_for_status()
            status = response.json()
            if not isinstance(status, dict):
                raise ValueError("daemon media status is not an object")
        except Exception as exc:   # the daemon busy or gone, or not a usable status
            if not self._daemon_status_failed:
                log.warning("daemon media status unavailable: %r", exc)
            self._daemon_status_failed = True
            return None
        if self._daemon_status_failed:
            log.info("daemon media status available again")
        self._daemon_status_failed = False
        return status

    def reopen_camera(self) -> str:
        """Get the camera feed back after it stalled (the camera watchdog's recovery, spec 2026-10-11 A2).

        Uses the SDK's public media calls (reachy_mini 1.11.0, reachy_mini.py:203-240):
        - release_media() closes this app's media manager and marks it released; it also asks the daemon to release
          its media, which the daemon ignores when it already has (daemon.py:145-146), e.g. after the TCU companion
          released it;
        - acquire_media() asks the daemon for its media back (daemon.py:155-169 restarts its pipeline) and builds a
          fresh media manager. On its own it does nothing unless this app's media is marked released, hence the
          release first.
        Returns "acquired" (the daemon had released its media, or lost it), "reopened" (the daemon had it: the cycle
        renewed this app's reader) or "failed: <reason>". Never raises.

        The media manager holds the speaker and the microphone too, so this waits for a clip still playing, holds the
        playback lock throughout, and starts the fresh manager's audio pipeline, which every clip used to leave
        running (play_clip and get_audio look the manager up on every call).
        """
        mini = self._mini
        if mini is None:
            return "failed: no robot connection"
        try:
            with self._lock:
                time.sleep(max(0.0, self._quiet_at - time.monotonic()))   # never cut a clip short
                return self._renew_media(mini)
        except Exception as exc:   # a failed attempt: the watchdog tries again later
            log.exception("camera recovery failed")
            return f"failed: {exc!r}"

    def _renew_media(self, mini) -> str:
        """reopen_camera's release/acquire cycle, with the playback lock held."""
        status = None
        if getattr(mini, "media_released", False):
            outcome = "acquired"   # an earlier attempt released this app's media and the daemon kept it: ask again
        else:
            status = self.media_status()
            if status is not None and status.get("no_media"):
                return "failed: the daemon runs without media"
            daemon_has_it = status is None or (status.get("available") and not status.get("released"))
            outcome = "reopened" if daemon_has_it else "acquired"
            mini.release_media()
        mini.acquire_media()
        if getattr(mini, "media_released", False):
            return "failed: the daemon did not give the media back"
        try:
            mini.media.start_recording()
        except Exception:   # the camera is back; the microphone restarts with the next clip anyway
            log.exception("the microphone did not restart after the camera recovery")
        # The fresh manager is LOCAL when the daemon's camera socket is there; a "webrtc" here means it wasn't yet.
        log.info("camera recovery: %s with the SDK's release_media() and acquire_media() (daemon media status %s, "
                 "media backend %s)", outcome, status, getattr(mini.media, "backend", None))
        return outcome

    def media_released(self) -> bool:
        """Whether the SDK has this app's media released: camera, speaker and microphone all off (a camera recovery
        whose acquire the daemon refused). The camera watchdog reads it when it gives up."""
        return self._mini is not None and bool(getattr(self._mini, "media_released", False))

    def restore_media(self) -> bool:
        """Ask for this app's media back when the SDK says it is released; returns whether this app has it now.

        A camera recovery releases the whole media manager, the speaker and the microphone with the camera. When the
        daemon refused to give it back, only an attached, stalled session's watchdog used to ask again, so after a
        give-up Reachy stayed mute and deaf (final review of 11 Oct). The runner calls this at every heartbeat and
        before a task wakes the robot. It only ever calls the SDK's acquire_media(), never release_media(), so media
        this app has is never touched; it holds the playback lock, as the recovery does, and starts the fresh
        manager's microphone. Never raises: a refusal or an SDK error logs one WARNING per streak of failures.
        While the daemon keeps refusing it asks again at most once every RESTORE_RETRY_SECONDS: the SDK logs a WARNING
        and an ERROR for each refused acquire and its request can take 10 s, so asking at every heartbeat filled the
        robot's log and delayed the heartbeat.
        """
        mini = self._mini
        if mini is None:
            return False
        if not getattr(mini, "media_released", False):
            self._restore_failing = False
            return True
        if self._restore_failing and self._now() < self._restore_retry_at:
            return False   # refused a moment ago: wait before asking the daemon again
        failure, restored = None, False
        try:
            with self._lock:
                if getattr(mini, "media_released", False):   # a camera recovery may have got it back meanwhile
                    mini.acquire_media()
                    if getattr(mini, "media_released", False):
                        failure = "the daemon did not give the media back"
                    else:
                        restored = True
                        try:
                            mini.media.start_recording()
                        except Exception:   # the speaker works again; only the microphone is missing
                            log.exception("the microphone did not restart after the media came back")
        except Exception as exc:   # asked again at the next heartbeat
            failure = repr(exc)
        if failure is not None:
            if not self._restore_failing:
                log.warning("this app's media is still released (%s): the speaker and microphone stay off; asking "
                            "again about once a minute", failure)
            self._restore_failing = True
            self._restore_retry_at = self._now() + RESTORE_RETRY_SECONDS
            return False
        self._restore_failing = False
        if restored:
            log.info("this app's media is back with the SDK's acquire_media(): camera, speaker and microphone")
        return True

    def gesture(self, mode: str | None) -> None:
        """Check-in body language (gestures.py): "think", "speak", or None to come back to the neutral pose.

        Never blocks. Ignored until hold_head() has put the robot in the neutral pose; any other move (set_head,
        look_around, wake, sleep, close) stops it first and ignores it again until the next hold_head(). Ignored
        while a recorded move plays (play_move ends with hold_head).
        """
        if self._mini is not None and not self._dancing:
            self._gestures.set(mode)

    def express(self, affect: str | None) -> None:
        """A sustained posture under the gestures (gestures.set_affect: "concern", "joy", or None for none), from
        the live chat's `express` message. Never blocks; it fades in once the robot is placed in the neutral pose,
        and stays through gestures and recorded moves until lifted."""
        if self._mini is not None:
            self._gestures.set_affect(affect)

    def react(self, variant: str) -> None:
        """A little reaction to side talk (gestures.pulse), from the live chat's `react` message: about a second, no
        sound. Never blocks; ignored until the robot is placed in the neutral pose, and while a recorded move plays."""
        if self._mini is not None and not self._dancing:
            self._gestures.pulse(variant)

    def footing(self, side: int | None) -> None:
        """The bystander posture while people talk to each other (gestures.set_footing), from the live chat's
        `footing` message; None lifts it. Never blocks."""
        if self._mini is not None:
            self._gestures.set_footing(side)

    def look(self, yaw_deg: float, pitch_deg: float, antennas_deg: tuple[float, float] = (0.0, 0.0)) -> None:
        """A family call's look-around (bridge/call.py): one target, the head turned `yaw_deg` (left +) and
        `pitch_deg` (down +) from the front, the antennas at offsets [right, left] from neutral, sent straight to the
        servos as the gesture stream's targets are. call.Steering moves it in small steps within its soft limits.
        Ignored while a recorded move plays, and after a motor fault until the next successful wake() (0.18.5)."""
        if self._mini is None or self._dancing or self._refused_after_fault("a family call's look"):
            return
        with self._motion("look"):
            self._mini.set_target(head=head_pose(float(yaw_deg), float(pitch_deg), 0.0),
                                  antennas=[NEUTRAL_ANTENNAS[0] + math.radians(antennas_deg[0]),
                                            NEUTRAL_ANTENNAS[1] + math.radians(antennas_deg[1])],
                                  body_yaw=0.0)
        self._moved_at = time.monotonic()

    def idle_move(self, variant: str, side: int = 1) -> bool:
        """One small idle movement (gestures.IDLES, toward `side`: 1 the robot's left, -1 its right) over the gesture
        stream, from bridge/idle.py; True when it started. Never blocks, and never wakes or places the robot: refused
        (nothing moves) without a connection, while a recorded move plays, after a motor fault until the next
        successful wake(), unless the daemon's status has the motors on ("enabled"; unknown counts as off here) and no
        backend error, while the speaker makes sound or within IDLE_AFTER_SOUND_SECONDS of it, within
        IDLE_AFTER_MOVE_SECONDS of another move, and whenever the gesture stream is not at rest in the neutral pose
        (Gestures.idle_move: asleep, a goto, a gesture, a posture, a reaction, the chat's gaze turned or turning)."""
        if self._mini is None or self._dancing or self._motion_fault is not None:
            return False
        now = time.monotonic()
        if now < self._quiet_at + IDLE_AFTER_SOUND_SECONDS:   # a clip plays, or ended a moment ago
            return False
        if self._sound_at is not None and now - self._sound_at < IDLE_AFTER_SOUND_SECONDS:   # the live chat's sound
            return False
        if self._moved_at is not None and now - self._moved_at < IDLE_AFTER_MOVE_SECONDS:
            return False
        if self._daemon_fault() or self._motor_mode() != "enabled":
            return False
        return self._gestures.idle_move(variant, side)

    def calm_idle(self) -> None:
        """An idle movement under way fades out (gestures.IDLE_FADE_SECONDS). Never blocks."""
        self._gestures.calm()

    @contextmanager
    def _motion(self, what: str):
        """Around an SDK motion call: one that raises is a motor fault (_note_fault), and the error goes on to the
        caller as before."""
        try:
            yield
        except Exception as exc:
            self._note_fault(f"the robot's {what} failed", exc)
            raise

    def _goto(self, **target) -> None:
        """One app-issued goto, timed at the SDK boundary with its actual (possibly gentled) duration. The daemon
        reads its clock twice at the end of interpolation and can overrun [0,1] on the last tick. Only that exact
        error after 90% of this goto is completion; an early error or any motor error still reaches _motion and
        latches the fault. Keep this inside _motion, so a recorded move continues its trajectory after the race.
        The SDK's opaque wake/sleep choreographies have no per-goto duration here and retain their fault handling.
        """
        started = time.monotonic()
        try:
            self._mini.goto_target(**target)
        except Exception as error:
            if (str(error) in ("time value is out of range [0,1]",
                               "Task failed with error: time value is out of range [0,1]")
                    and time.monotonic() - started >= 0.9 * target["duration"]):
                log.warning("goto ended on the daemon end-of-move timing race; treated as completed")
                return
            raise

    def _note_fault(self, what: str, error) -> None:
        """A motor fault: no idle move until the next successful wake(), with one WARNING per fault, and from 0.18.5 no
        goto, sleep move, face following or recorded move either (_refused_after_fault, _gaze_refusal), so nothing
        here moves the head back to the front after it. The gesture stream ends at once where it is, unplaced (only
        hold_head places it, and that is refused until wake()), and the gaze asked for is dropped: no speaking,
        thinking, posture or reaction target follows the fault either. Nothing retries a motion because of it. May be
        called from the gesture stream's own thread (a failed target, its fault or sag check): halt() then does not
        wait for itself. Without MOTOR_FAULT_CHECK only logged (once per kind until the next wake), nothing latched."""
        if not MOTOR_FAULT_CHECK:
            if what not in self._ignored_logged:
                self._ignored_logged.add(what)
                log.warning("motor error (the motor fault check is off, nothing is stopped): %s (%r)", what, error)
            return
        with self._fault_lock:
            if self._motion_fault is not None:
                return
            self._motion_fault = what
        self.disable_speech_wobble("motor fault")
        log.warning("idle moves off until the robot wakes again: %s (%r); no goto, gesture, face following or "
                    "recorded move either until then", what, error)
        self._gestures.halt()
        self._gestures.clear_gaze()

    def _refused_after_fault(self, what: str) -> bool:
        """Whether a motion must not run because a motor fault is noted (until the next successful wake(), which is
        never refused); the first refusal per fault is logged. The motion moves nothing then (0.18.5: the 16 Nov
        00:43 retry from a sagged pose drove the head into unreachable poses). A head that sagged while the face was
        followed is such a fault (the gesture stream's on_sag); motors not known to be on only end the following."""
        fault = self._motion_fault
        if fault is None:
            return False
        if self._refusal_logged != fault:
            self._refusal_logged = fault
            log.warning("%s refused: no motion until the robot wakes again (after: %s)", what, fault)
        return True

    @staticmethod
    def _loop_errors(status) -> int | None:
        """The daemon's count of motor communication errors in its last stats period, or None: reachy_mini 1.8.3's
        daemon adds one for every control-loop step whose motor read raised (a transient 'Motor communication error',
        robot/backend.py) and publishes the count per period in backend_status.control_loop_stats["nb_error"];
        backend_status.error is set only after a whole second without the motors. Not checked on the robot itself:
        a status without the field is no fault."""
        stats = getattr(status, "control_loop_stats", None)
        value = stats.get("nb_error") if isinstance(stats, dict) else getattr(stats, "nb_error", None)
        try:
            return None if value is None else int(value)
        except (TypeError, ValueError):
            return None

    def _daemon_fault(self) -> bool:
        """Whether the daemon's last status reports a backend error (its motor controller: no motor answer for a
        second), or, from 0.18.5, more motor communication errors than when it was last read (_loop_errors: the count
        rising since the last wake; a new stats period's lower count becomes the new reference); either is a motor
        fault (_note_fault). No status, or no such field, is no fault here: idle_move and the gaze ask for the motors
        known to be on anyway. Without MOTOR_FAULT_CHECK both are only logged (_note_fault) and never a fault."""
        try:
            status = self._mini.client.get_status(wait=False).backend_status
        except Exception:
            return False
        error = getattr(status, "error", None)
        if error:
            self._note_fault("the daemon reports a backend error", error)
            return MOTOR_FAULT_CHECK
        errors, seen = self._loop_errors(status), self._loop_errors_seen
        if errors is None:
            return False
        if seen is not None and errors > seen:
            self._note_fault("the daemon counts motor communication errors",
                             f"control_loop_stats nb_error {seen} -> {errors}")
            if MOTOR_FAULT_CHECK:
                return True
        self._loop_errors_seen = errors
        return False

    def _idle_fault(self) -> bool:
        """For the gesture stream (it asks every second, whatever it shows, from 0.18.5): a motor fault noted, or
        reported now."""
        return self._motion_fault is not None or self._daemon_fault()

    def _send_gesture(self, pose: Pose) -> None:
        head = head_pose(pose.yaw, pose.pitch, pose.roll)
        head[:3, 3] = (pose.x / 1000, pose.y / 1000, pose.z / 1000)
        with self._motion("gesture target"):
            self._mini.set_target(head=head,
                                  antennas=[NEUTRAL_ANTENNAS[0] + math.radians(pose.right),
                                            NEUTRAL_ANTENNAS[1] + math.radians(pose.left)],
                                  body_yaw=math.radians(pose.body_yaw))

    def _motor_mode(self) -> str | None:
        """The motors' mode in the daemon's last status (pushed every second): "enabled", "disabled",
        "gravity_compensation"; None when unknown."""
        try:
            mode = self._mini.client.get_status(wait=False).backend_status.motor_control_mode
        except Exception:
            return None
        return str(getattr(mode, "value", mode))

    def _motors_on(self) -> bool:
        """Whether the daemon's last status has the motors on; unknown counts as on."""
        mode = self._motor_mode()
        return mode is None or mode == "enabled"

    def _motors_enabled(self) -> bool:
        """Whether the daemon's last status has the motors on; unknown counts as off (the gaze, idle moves)."""
        return self._motor_mode() == "enabled"

    def _measured_gaze(self) -> tuple[float, float]:
        """The head's measured yaw and pitch (degrees; the daemon pushes the pose every control tick), for the gesture
        stream's sag check while the gaze is on. Raises when there is no measurement."""
        yaw, pitch, _ = moves.head_angles(np.asarray(self._mini.get_current_head_pose(), dtype=float))
        return yaw, pitch

    def _start_pose(self, base: Pose | None = None, *, exact: bool = False) -> Pose | None:
        """Where a gesture's first target must be, from the robot's measured pose (the daemon pushes it every control
        tick), relative to `base`, the gaze the stream shows (0.18.5; None: the neutral pose itself): `base` when the
        robot is near it; the pose measured (offsets from `base`), which the stream eases back from, when it is a
        little further and the motors are on; None when it is further still or the motors are not known to be on.

        A target is sent straight to the servos: a first target away from where the robot is would make it jump.
        exact=True retains even small measured offsets for medicine's takeover; the same safety limits apply.
        """
        base_yaw, base_pitch = (0.0, 0.0) if base is None else (base.yaw, base.pitch)
        head = np.asarray(self._mini.get_current_head_pose(), dtype=float)
        joints, antennas = self._mini.get_current_joint_positions()
        antenna_offsets = [math.degrees(a - n) for a, n in zip(antennas, NEUTRAL_ANTENNAS)]
        turn = head_pose(base_yaw, base_pitch)[:3, :3].T @ head[:3, :3]   # the head's rotation from the gaze shown
        off = {"head_deg": math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(turn) - 1) / 2)))),
               "head_mm": float(np.linalg.norm(head[:3, 3])) * 1000,
               "body_deg": abs(math.degrees(joints[0])),   # the head's first joint is the body's rotation
               "antenna_deg": max(abs(offset) for offset in antenna_offsets)}
        if not exact and not _beyond(off, NEUTRAL_TOLERANCE):
            start, note = Pose(), ""
        elif away := _beyond(off, RECENTER_LIMIT):
            start, note = None, f"; too far: {away}"
        elif (motors := self._motor_mode()) != "enabled":
            start, note = None, f"; motors {motors or 'unknown'}: not easing back"
        else:
            yaw, pitch, roll = moves.head_angles(head)
            x, y, z = (float(value) * 1000 for value in head[:3, 3])
            start = Pose(roll, pitch - base_pitch, yaw - base_yaw, math.degrees(joints[0]), *antenna_offsets, x, y, z)
            note = f"; easing back from there over {RECENTER_SECONDS} s"
        where = ("neutral" if base_yaw == base_pitch == 0.0
                 else f"the gaze (yaw {base_yaw:.1f}°, pitch {base_pitch:.1f}°)")
        log.info("gesture from the pose measured %s off %s%s", {k: round(v, 1) for k, v in off.items()}, where, note)
        return start

    def _gentle(self, pose, duration: float) -> float:
        """`duration`, made longer when needed so the head turns from where it is measured now (the daemon's goto
        starts there) to `pose` at GOTO_MAX_DEG_PER_S on average at most (0.18.5). From the front nothing changes;
        when the head cannot be measured, the given duration is kept."""
        try:
            head = np.asarray(self._mini.get_current_head_pose(), dtype=float)
            turn = head[:3, :3].T @ np.asarray(pose, dtype=float)[:3, :3]
            angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(turn) - 1) / 2))))
        except Exception:
            return duration
        gentle = angle / GOTO_MAX_DEG_PER_S
        if gentle <= duration:
            return duration
        log.info("goto slowed from %.2f s to %.2f s: the head starts %.1f° from its target", duration, gentle, angle)
        return gentle

    def set_head(self, pose: np.ndarray, duration: float = 1.0) -> bool:
        """A goto of the head (the antennas and the body back to neutral), over `duration` or longer from a head
        turned far from `pose` (_gentle). False, and nothing moves (the gesture stream stops all the same), after a
        motor fault until the next successful wake() (0.18.5)."""
        if self._mini is None:
            return False
        # While a goto runs the daemon ignores targets, so the gesture stream stops first; the goto then
        # also brings the antennas and the body back to neutral.
        self._gestures.halt()
        if self._refused_after_fault("a goto"):
            return False
        with self._motion("goto"):
            self._goto(head=pose, antennas=list(NEUTRAL_ANTENNAS), duration=self._gentle(pose, duration),
                                   body_yaw=0.0)
        self._moved_at = time.monotonic()
        return True

    def goto(self, pose: np.ndarray, antennas_deg: tuple[float, float] = (0.0, 0.0), duration: float = 0.5) -> None:
        """One move of the head to `pose` (head_pose; its [:3, 3] is the position in metres) and of the antennas to
        offsets from the neutral antennas in degrees ([right, left], as the gesture stream's Pose), over `duration`
        seconds (longer from a head turned far from `pose`, as the chat's gaze may leave it: _gentle). Blocks until the
        move has ended (the SDK's goto_target), so call it from a worker thread (reachy_hardware.py's motion worker).
        Stops the gesture stream like set_head; hold_head() lets it start again from the neutral pose. Nothing moves
        after a motor fault until the next successful wake() (0.18.5)."""
        if self._mini is not None:
            self._gestures.halt()
            if self._refused_after_fault("an emote's goto"):
                return
            antennas = [NEUTRAL_ANTENNAS[0] + math.radians(antennas_deg[0]),
                        NEUTRAL_ANTENNAS[1] + math.radians(antennas_deg[1])]
            with self._motion("goto"):
                self._goto(head=pose, antennas=antennas,
                                       duration=self._gentle(pose, max(0.2, float(duration))), body_yaw=0.0)
            self._moved_at = time.monotonic()

    def handoff_ready(self) -> bool:
        """A chat may lend its pose only while known awake, with enabled motors and no fault. Unknown state
        takes the ordinary wake path. Read the daemon's cached status; never enable motors or move for this check.
        """
        return (self._mini is not None and self._awake and not self._dancing
                and not self._idle_fault() and self._motors_enabled())

    def hold_for_handoff(self) -> bool:
        """29 Nov 2026, chat 190a2552: hold the final chat pose instead of sleeping then waking for medicine.
        The session has already drained SDK moves. Halt gesture targets without a centring goto; enabled motors
        retain their last target, including the head angle. A fault never gets a new target here.
        """
        self._gestures.halt()
        return self.handoff_ready()

    def hold_head(self) -> None:
        """The head back to the front (a goto) and the gesture stream placed there. Refused after a motor fault until
        the next successful wake() (set_head): the stream then stays stopped (0.18.5)."""
        if self.set_head(head_pose(), duration=0.8):
            self._gestures.placed()   # the goto has ended in the neutral pose: gestures may start from it

    def look_around(self, step: int, search_seconds: float | None = None) -> None:
        """One step of the search: a medicine visit's, paced by its `search_seconds`, else a check-in's."""
        medicine = search_seconds is not None
        yaws, move = medicine_sweep(search_seconds) if medicine else (SCAN_YAWS_DEG, 1.5)
        target = yaws[step % len(yaws)]
        moved = self.set_head(head_pose(target, pitch_deg=-5), duration=move)
        if medicine:
            if not moved:
                log.warning("medicine head scan %d: target %.1f degrees refused", step, target)
            elif getattr(self, "_mini", None) is not None:
                try:
                    pose = np.asarray(self._mini.get_current_head_pose(), dtype=float)
                    measured = math.degrees(math.atan2(pose[1, 0], pose[0, 0]))
                    log.info("medicine head scan %d: target %.1f degrees, measured %.1f degrees",
                             step, target, measured)
                    if abs(measured - target) > 12:
                        log.warning("medicine head scan %d: the head did not reach the requested side", step)
                except Exception:
                    log.warning("medicine head scan %d: the head position could not be read", step, exc_info=True)

    @staticmethod
    def _stream_pixel(media, u: float, v: float) -> tuple[int, int]:
        """A point of the streamed frame (normalised 0-1, see runner.encode_stream_jpeg: the 4:3 centre crop of the
        camera's image) as a pixel of the camera's own image, which the SDK's look_at_image wants (strictly inside
        it: it asserts 0 < u < width)."""
        camera = getattr(media, "camera", None)
        width, height = (getattr(camera, "resolution", None) or (1280, 720))[:2]
        x0, crop_width = camera_crop_box(width, height)
        px = int(round(x0 + min(1.0, max(0.0, u)) * crop_width))
        py = int(round(min(1.0, max(0.0, v)) * height))
        return min(width - 1, max(1, px)), min(height - 1, max(1, py))

    # ── the chat's face following (0.18.5, bridge/follow.py ChatFollower): the gesture stream's gaze ─────────
    @property
    def dancing(self) -> bool:
        """A recorded move plays (play_move): it has the servos until it ends."""
        return self._dancing

    def gaze_angles(self, u: float, v: float) -> tuple[float, float] | None:
        """The head's yaw and pitch (degrees; left +, down +, as head_pose) that would look at a point of the streamed
        frame (normalised 0-1), or None without a connection or media. Nothing moves: the SDK's
        look_at_image(px, py, perform_movement=False) (reachy_mini 1.8.3) projects the pixel through the camera's
        own calibration (its K and D) from the head pose measured now, and returns the head pose that looks at it as
        a pure rotation; its yaw and pitch are those of the direction it points (moves.head_angles, the inverse of
        head_pose; its roll is dropped). Call it on a box from a frame taken while the head stood still: the pose
        measured now is the one the frame was taken from. Raises when the SDK cannot (no camera calibration)."""
        media = self._media()
        if self._mini is None or media is None:
            return None
        px, py = self._stream_pixel(media, u, v)
        pose = self._mini.look_at_image(px, py, perform_movement=False)
        yaw, pitch, _ = moves.head_angles(np.asarray(pose, dtype=float))
        return float(yaw), float(pitch)

    def _motion_refusal(self) -> tuple[str | None, bool]:
        """The motor safety refusals shared by the gaze and the SDK's speech offsets."""
        if self._mini is None:
            return "no robot connection", False
        if self._motion_fault is not None:
            return f"a motor fault ({self._motion_fault})", True
        if self._daemon_fault():
            return "the daemon reports a motor fault", True
        mode = self._motor_mode()
        if mode != "enabled":
            return f"the robot's motors are {mode or 'in an unknown state'}", True
        if (off := self._gestures.gaze_off) is not None:
            return f"following is off until the robot wakes again ({off})", True
        return None, False

    def _gaze_refusal(self, *, placing: bool = False) -> tuple[str | None, bool]:
        """Why the gaze may not change now, and whether that is a fault (the gaze is then dropped and refused until the
        next successful wake(): Gestures.stop_gaze), or (None, False). Beyond the motor safety refusals the gaze also
        needs the gesture stream to own the head (unless `placing`: start_gaze takes over); speech offsets compose
        with gotos."""
        refusal, fault = self._motion_refusal()
        if refusal is not None:
            return refusal, fault
        if self._dancing:
            return "a recorded move plays", False
        if not placing and not self._gestures.placed_now:
            return "a goto has the head (an emote, a recorded move, or no hold_head yet)", False
        return None, False

    def start_gaze(self, *, max_speed: float, limits) -> tuple[float, float] | None:
        """Medicine, or a chat with gestures off, takes over the measured pose, never hold_head (a centring goto).
        The startup/search/prompt move has finished. halt() drains targets; start_from validates the full pose relative to
        its measured yaw/pitch, retaining even small offsets for the first target. Faults stay latched and
        unknown motors refuse; a failed measurement never starts a stream."""
        self._gestures.halt()
        refusal, fault = self._gaze_refusal(placing=True)
        if refusal is not None:
            if fault:
                self._gestures.stop_gaze(refusal)
            return None
        try:
            yaw, pitch = self._measured_gaze()
            if not all(math.isfinite(v) for v in (yaw, pitch)):
                return None
            origin = self._start_pose(Pose(yaw=yaw, pitch=pitch), exact=True)
            if origin is None:
                return None
            # The daemon may have published a newer pose between the two reads. Its yaw and pitch become
            # the base too, so they move only at the gaze's pace, not through the offsets' recenter fade.
            yaw, pitch = yaw + origin.yaw, pitch + origin.pitch
            origin = origin._replace(yaw=0.0, pitch=0.0)
            if not self._gestures.place_gaze(yaw, pitch, origin, max_speed=max_speed, limits=limits):
                return None
            return yaw, pitch
        except Exception:
            log.exception("[FOLLOW] the measured gaze could not be placed")
            return None

    def enable_speech_wobble(self, chat_id=None) -> bool:
        """Let the SDK time head offsets to its speaker's audio. Older SDKs have no wobbling; never raises."""
        with self._wobble_lock:
            try:
                refusal, _ = self._motion_refusal()
                if refusal is not None:
                    log.info("[WOBBLE] refused: %s", refusal)
                    return False
                if self._speech_wobble:
                    return True
                enable = getattr(self._mini, "enable_wobbling", None)
                if not callable(enable) or not callable(getattr(self._mini, "disable_wobbling", None)):
                    return False
                enable()
                self._speech_wobble = True
                log.info("[WOBBLE] on (chat %s)", chat_id)
                return True
            except Exception as exc:
                log.warning("[WOBBLE] enable failed: %r", exc)
                return False

    def disable_speech_wobble(self, why="chat ended") -> bool:
        """Reset the SDK's offsets before later moves and sounds. Idempotent, even after a motor fault."""
        with self._wobble_lock:
            if not self._speech_wobble:
                return False
            self._speech_wobble = False
            try:
                disable = getattr(self._mini, "disable_wobbling", None)
                if not callable(disable):
                    return False
                disable()
                log.info("[WOBBLE] off (%s)", why)
                return True
            except Exception as exc:
                log.warning("[WOBBLE] disable failed: %r", exc)
                return False

    def set_gaze(self, yaw_deg: float, pitch_deg: float) -> bool:
        """The chat's face following: the gesture stream turns the head's base gaze toward (yaw, pitch) degrees at its
        own gentle pace (gestures.GAZE_MAX_SPEED_DEG, GAZE_LIMITS; set_target only, never a goto, never a halt), with
        the speaking gesture, the postures, reactions and footing riding on it. Never blocks. False, and nothing moves,
        without a connection, after a motor fault (until the next successful wake()), with a fault in the daemon's
        status, unless the motors are known to be on ("enabled"), while a recorded move plays, or while a goto has the
        head (an emote's: every goto halts the stream first, until hold_head places it again)."""
        refusal, fault = self._gaze_refusal()
        if refusal is not None:
            log.info("[FOLLOW] gaze refused: %s", refusal)
            if fault:
                self._gestures.stop_gaze(refusal)
            return False
        return self._gestures.set_gaze(yaw_deg, pitch_deg)

    def release_gaze(self) -> bool:
        """The chat's following ends: the gaze asked for is dropped, and the stream eases the head back to the front at
        the gaze's pace (never a goto). True when that easing may run; False when it may not (refused as set_gaze is):
        after a fault the stream is stopped where it is, without a target more, and while a goto has the head nothing
        moves (the next hold_head leaves it at the front)."""
        if self._mini is None:
            return False
        refusal, fault = self._gaze_refusal()
        if fault:
            self._gestures.stop_gaze(refusal)
            return False
        self._gestures.clear_gaze()
        return refusal is None

    def gaze_moving(self) -> bool:
        """Whether the gaze is still on its way (a frame taken now may show the head turning)."""
        return self._gestures.gaze_moving

    # ── the GPT-Live agent's dances and emotion moves (bridge/reachy_hardware.py) ──────────
    def _library(self, library: str):
        """The SDK's recorded moves of one MOVE_LIBRARIES entry, loaded once from the Hugging Face cache the daemon
        keeps on the robot (RecordedMoves asks the network only when the cache lacks it)."""
        if library not in MOVE_LIBRARIES:
            raise ValueError(f"unknown move library {library}")
        with self._library_lock:
            if library not in self._libraries:
                from reachy_mini.motion.recorded_move import RecordedMoves   # lazy: the SDK and huggingface_hub

                moves = RecordedMoves(MOVE_LIBRARIES[library])
                valid = []
                for name in moves.list_moves():   # a half-downloaded cache holds empty files: those are left out
                    try:
                        moves.get(name)
                        valid.append(name)
                    except Exception:
                        log.warning("[MOVES] %s: %s is unreadable in the cache", library, name)
                moves.moves = {name: moves.moves[name] for name in valid}
                self._libraries[library] = moves
                log.info("[MOVES] library %s (%s): %d moves", library, MOVE_LIBRARIES[library], len(valid))
            return self._libraries[library]

    def move_names(self, library: str) -> dict[str, str]:
        """The recorded moves this robot has in `library` ("dance" or "emotion"), name -> the library's one-line
        description; {} when it cannot be loaded (logged). Blocks on the first call (read from disk)."""
        try:
            moves = self._library(library)
        except Exception as exc:
            log.warning("[MOVES] the %s library is not available: %r", library, exc)
            return {}
        return {name: str((moves.moves.get(name) or {}).get("description") or "") for name in moves.list_moves()}

    def dance_names(self) -> dict[str, str]:
        return self.move_names("dance")

    def play_dance(self, name: str, should_stop) -> str:
        return self.play_move("dance", name, should_stop)

    def play_move(self, library: str, name: str, should_stop) -> str:
        """Play one recorded move, blocking for its length (call it from reachy_hardware's motion worker): the
        gesture stream stops, the head goes to the move's first pose (DANCE_START_SECONDS), then its trajectory is
        sent at DANCE_RATE_HZ with the SDK's set_target, as the SDK's own play_move does (without the move's sound:
        GPT-Live's voice is the sound), until it ends or `should_stop()` says so. Face following and gestures leave
        the servos alone meanwhile; it ends with hold_head(), the neutral pose, so they may start again (a posture
        set with express() fades in again then). Returns "completed" or "cancelled". ValueError for a name the
        library lacks, RuntimeError without a connection or, from 0.18.5, after a motor fault until the next
        successful wake() ("motor_fault": nothing moves). A move that fails (a motor error) ends without the
        hold_head: the head is never moved back from where the fault left it."""
        if self._mini is None:
            raise RuntimeError("no_robot")
        move = self._library(library).get(name)   # ValueError when unknown
        if self._refused_after_fault(f"the {library} move {name}"):
            raise RuntimeError("motor_fault")
        self._gestures.halt()
        self._dancing = True
        outcome = "cancelled"
        try:
            with self._motion(f"{library} move"):
                head, antennas, body_yaw = move.evaluate(0.0)
                self._goto(head=head, antennas=list(antennas),
                                       duration=self._gentle(head, DANCE_START_SECONDS), body_yaw=float(body_yaw))
                period = 1.0 / DANCE_RATE_HZ
                started = time.monotonic()
                while not should_stop():
                    elapsed = time.monotonic() - started
                    if elapsed >= move.duration:
                        outcome = "completed"
                        break
                    head, antennas, body_yaw = move.evaluate(min(elapsed, move.duration - 1e-2))
                    self._mini.set_target(head=head, antennas=list(antennas), body_yaw=float(body_yaw))
                    time.sleep(max(0.001, period - (time.monotonic() - started - elapsed)))
        finally:
            self._dancing = False
            if self._motion_fault is None:
                self.hold_head()
            else:   # the move failed (_motion noted the fault): no goto from where it left the head
                log.warning("the %s move %s ended on a motor fault: the head stays where it is (no hold_head)",
                            library, name)
        return outcome

    def petting_chat(self, allowed, *, finished=None):
        """Chat reaction through the gesture mixer, retaining gaze, motor and motion guards."""
        if self._mini is None or self._motion_fault is not None or self._dancing:
            return False
        return self._gestures.petting(allowed, finished=finished)

    def petting_antennas(self, target=None):
        """Idle antenna targets only: no head/body target, no motor enabling or recovery."""
        if (self._mini is None or self._motion_fault is not None or self._dancing
                or self._gestures.moving or self._daemon_fault() or not self._motors_enabled()):
            return None if target is None else False
        if target is None:
            _, antennas = self._mini.get_current_joint_positions()
            if len(antennas) != 2 or not all(math.isfinite(float(a)) for a in antennas):
                return None
            return tuple(float(a) for a in antennas)
        with self._motion("happy antennas"):
            self._mini.set_target(antennas=[max(-math.pi, min(math.pi, float(a))) for a in target])
        return True

    def stop_clip(self) -> None:
        """Cancel a search announcement without stopping the shared microphone pipeline."""
        with self._lock:
            media = self._media()
            clear = getattr(getattr(media, "audio", None), "clear_player", None)
            if clear is not None:
                clear()
            self._quiet_at = time.monotonic()
            self._live_next_at = None

    def wake(self) -> None:
        """Motors on and the SDK's wake-up move. A wake that raises is a motor fault (no idle move); one that succeeds
        lets the idle moves start again after a fault, and the gotos, face following and recorded moves (0.18.5)."""
        if self._mini is None:
            return
        self._awake = False
        self._gestures.halt()
        with self._motion("wake"):
            if hasattr(self._mini, "enable_motors"):
                self._mini.enable_motors()
            self._mini.wake_up()
        self._moved_at = time.monotonic()
        with self._fault_lock:
            fault, self._motion_fault = self._motion_fault, None
        self._refusal_logged = None
        self._ignored_logged.clear()
        try:   # the daemon's error count now is the reference: only a count rising from here is a fault
            self._loop_errors_seen = self._loop_errors(self._mini.client.get_status(wait=False).backend_status)
        except Exception:
            self._loop_errors_seen = None   # the next status read is the reference then
        self._gestures.allow_gaze()
        self._awake = True
        if fault is not None:
            log.info("idle moves allowed again: the robot woke up (after: %s)", fault)

    def sleep(self) -> None:
        """The SDK's sleep move (goto_sleep: a 1 s goto to the front when the joints are more than 0.2 rad from it,
        then 2 s to the sleep pose). Refused after a motor fault until the next successful wake() (0.18.5): the head
        and the motors stay as they are, and the next wake's wake_up is the one move back to the front."""
        self._awake = False
        if self._mini is not None:
            self._gestures.halt()   # also from another thread, no gesture starts until the next hold_head()
            if self._refused_after_fault("the sleep move"):
                return
            with self._motion("sleep"):
                self._mini.goto_sleep()


class VideoFileRobot:
    """Replays a video file as the camera (hardware-free testing); motion and audio are logged only."""

    def __init__(self, path: str, fps: float = 15.0, loop: bool = True):
        import cv2

        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        self._loop = loop
        self._interval = 1.0 / fps
        self._next_at = 0.0
        self.actions: list[tuple] = []

    def get_frame(self) -> np.ndarray | None:
        frame = self.get_camera_frame()
        return None if frame is None else crop_4_3(frame)

    def get_camera_frame(self) -> np.ndarray | None:
        now = time.monotonic()
        if now < self._next_at:
            return None
        self._next_at = now + self._interval
        ok, frame = self._capture.read()
        if not ok and self._loop:
            import cv2

            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
        return frame if ok else None

    def get_audio(self) -> None:
        return None   # no microphone when replaying a file

    def restore_media(self) -> bool:
        return True   # a video file has no media to give back

    def play_clip(self, path: Path, wait: bool = True, should_stop=None) -> bool:
        if should_stop is not None and should_stop():
            return False
        self.actions.append(("play_clip", Path(path).name))
        log.info("[video robot] play %s", path)
        return True

    def start_live_audio(self) -> bool:
        return False   # no microphone to stream: a live chat falls back to the text chat

    def push_audio(self, samples: np.ndarray) -> bool:
        return False

    def fill_live_audio(self) -> float:
        return 0.0

    def clear_live_audio(self) -> None:
        pass

    def stop_clip(self) -> None:
        self.actions.append(("stop_clip",))

    def stop_live_audio(self) -> None:
        pass

    def move_names(self, library: str) -> dict[str, str]:
        return {}   # no move library without the SDK

    def play_move(self, library: str, name: str, should_stop) -> str:
        self.actions.append(("play_move", library, name))
        return "completed"

    def express(self, affect: str | None) -> None:
        self.actions.append(("express", affect))

    def react(self, variant: str) -> None:
        self.actions.append(("react", variant))

    def footing(self, side: int | None) -> None:
        self.actions.append(("footing", side))

    def look(self, yaw_deg: float, pitch_deg: float, antennas_deg=(0.0, 0.0)) -> None:
        self.actions.append(("look", round(yaw_deg, 1), round(pitch_deg, 1)))

    def idle_move(self, variant: str, side: int = 1) -> bool:
        self.actions.append(("idle_move", variant, side))
        return True

    def calm_idle(self) -> None:
        self.actions.append(("calm_idle",))

    def gesture(self, mode: str | None) -> None:
        self.actions.append(("gesture", mode))

    def set_head(self, pose, duration: float = 1.0) -> None:
        self.actions.append(("set_head",))

    def goto(self, pose, antennas_deg=(0.0, 0.0), duration: float = 0.5) -> None:
        self.actions.append(("goto", tuple(antennas_deg), duration))

    def hold_head(self) -> None:
        self.actions.append(("hold_head",))

    def look_around(self, step: int, search_seconds: float | None = None) -> None:
        self.actions.append(("look_around", step))

    # The chat's face following (0.18.5): a video file has no calibrated camera, so gaze_angles maps the streamed frame
    # linearly over a nominal field of view (`gaze_fov`, degrees: not this robot's). `gaze_refused` makes set_gaze and
    # release_gaze refuse (False) and `gaze_busy` is what gaze_moving answers, for hardware-free runs.
    gaze_fov = (60.0, 45.0)
    gaze_refused = False
    gaze_busy = False

    def gaze_angles(self, u: float, v: float) -> tuple[float, float] | None:
        return (0.5 - float(u)) * self.gaze_fov[0], (float(v) - 0.5) * self.gaze_fov[1]

    def start_gaze(self, *, max_speed: float, limits) -> tuple[float, float] | None:
        self.actions.append(("start_gaze", max_speed))
        return None if self.gaze_refused else (0.0, 0.0)

    def set_gaze(self, yaw_deg: float, pitch_deg: float) -> bool:
        self.actions.append(("gaze", round(float(yaw_deg), 1), round(float(pitch_deg), 1)))
        return not self.gaze_refused

    def release_gaze(self) -> bool:
        self.actions.append(("release_gaze",))
        return not self.gaze_refused

    def gaze_moving(self) -> bool:
        return self.gaze_busy

    def wake(self) -> None:
        self.actions.append(("wake",))

    def sleep(self) -> None:
        self.actions.append(("sleep",))

    def is_reachable(self) -> bool:
        return self._capture.isOpened()
