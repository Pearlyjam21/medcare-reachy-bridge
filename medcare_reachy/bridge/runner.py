"""Long-running loops: task polling, heartbeat, and the camera -> landmarks/JPEG pipeline."""

import asyncio
import logging
import math
import statistics
import time
import threading
from contextlib import asynccontextmanager
from collections import deque

from medcare_reachy.bridge import __version__
from medcare_reachy.bridge.background_tasks import track_task
from medcare_reachy.bridge.app_client import BridgeError, NotAuthorised
from medcare_reachy.bridge.camera_watch import NOT_WORKING, CameraWatchdog
from medcare_reachy.bridge.config import SERVER_FPS_MIN
from medcare_reachy.bridge.media import camera_crop_box
from medcare_reachy.bridge.microphone import control_url
from medcare_reachy.bridge.multimodal.governor import LAPTOP, ComputeGovernor
from medcare_reachy.bridge.session import (SlotSession, REST_AFTER_SECONDS, MEDICINE_SEARCH_TIMEOUT,
                                           timing_seconds)
from medcare_reachy.bridge import call as family_call
from medcare_reachy.bridge.live import FEATURES as LIVE_FEATURES

log = logging.getLogger(__name__)

CAPTURE_FPS = 15.0
# Pill intake (focus "intake": the dose's own camera session, MED_PROMPT and WATCHING, robot app 0.18.3): frames go out
# at up to this rate, the camera's own. Reachy Mini 1.8.3's daemon (what the robot runs since its reset of 12 Oct 2026)
# runs the Wireless camera at 1280x720 and 30 fps (media_server._build_libcamera_source, the default resolution of
# camera_constants.ReachyMiniWirelessCamSpecs) and hands apps every frame (its unixfdsink IPC branch has no rate cap;
# IPC_FPS = 10 was daemon 1.11's). The server takes what it can: with MAX_FRAMES_IN_FLIGHT unanswered, a frame that
# finds no free slot is dropped, so a slower server sets the rate.
INTAKE_FPS = 30.0
FOCUS_MODES = (None, "search", "intake")
FRAME_WAIT_STEPS = 100         # up to ~0.5 s (5 ms polls) for a free slot before dropping a frame
# On a phone hotspot one 45 KB frame took ~0.2 s to reach the laptop and come back, so with one frame in flight the
# stream topped out near 5 fps. Smaller frames and a few in flight keep it near the 15 fps the server needs.
MAX_FRAMES_IN_FLIGHT = 3
STREAM_SIZE = (480, 360)
STREAM_JPEG_QUALITY = 70
# Server vision follows the camera: a frame may go out this share of the frame interval before it is due. The
# camera's own timing jitters by a few ms, and a strict 1/15 s gate would drop every frame that came early.
PACE_EARLY = 0.2
FRAME_POLL_SECONDS = 0.005     # between reads that found no new frame (the SDK itself waits ~20 ms for one)
STALL_SECONDS = 0.25           # a longer gap between streamed frames makes the server call the stream degraded
STALL_LOG_SECONDS = 1.0        # at most one stall line per this long (a broken camera would log every frame)
STREAM_HEALTH_SECONDS = 30.0  # one summary per window, and the remaining window when the session ends
VISION_INTERVAL = 0.5          # identity-only snapshots, 2 fps (the server re-checks identity every 0.5 s)
EMOTION_INTERVAL = 0.5         # emotion is scored on the robot, at most 2 fps, only for the verified face
# When the governor hands emotion to the laptop the stream switches to sending frames (even with on-robot
# landmarks): the server then scores identity and emotion on them itself, as it does for a browser.
JPEG_QUALITY = 75
FPS_WINDOW = 10.0
HEARTBEAT_SECONDS = 10.0
CONTROL_URL_TIMEOUT = 1.0      # finding the control address (microphone.control_url; a host name needs a DNS lookup)
TICK_SECONDS = 0.2
TASK_WAIT = 25
HANDOFF_SECONDS = 10.0   # only the immediately following lease may reuse a chat's awake pose
RESUMABLE = frozenset({"app_unreachable"})   # slot results that leave the task leased to us


def _cannot_reopen() -> str:
    """The camera watchdog's recovery for a robot without reopen_camera() (VideoFileRobot, test cameras)."""
    return "failed: this robot can't reopen its camera"


def _no_media_status() -> None:
    return None


def _failure(exc: BridgeError, request: str) -> str:
    """A failed server request as one short line for the status page: the transport error's name (ConnectTimeout,
    ConnectError) or the HTTP status, then the request, e.g. "ConnectTimeout: POST /api/device/heartbeat"."""
    cause = exc.__cause__
    what = f"HTTP {exc.status}" if exc.status else type(cause if cause is not None else exc).__name__
    return f"{what}: {request}"


def encode_stream_jpeg(frame) -> bytes:
    """BGR camera frame -> its 4:3 centre at STREAM_SIZE as a JPEG, for the server-side landmark stream.

    One pass from the camera's own frame: the Wireless's 1280x720 has a 960x720 centre that halves exactly to
    480x360. On the Pi CM4 that takes ~12 ms, against ~38 ms for crop_4_3 to 640x480 and then a second resize.
    """
    import io

    import numpy as np
    from PIL import Image

    height, width = frame.shape[:2]
    x, crop_width = camera_crop_box(width, height)
    crop = np.ascontiguousarray(frame[:, x:x + crop_width])
    image = Image.frombuffer("RGB", (crop_width, height), crop, "raw", "BGR", 0, 1)
    factor = crop_width // STREAM_SIZE[0]
    if factor >= 2 and image.size == (STREAM_SIZE[0] * factor, STREAM_SIZE[1] * factor):
        image = image.reduce(factor)
    if image.size != STREAM_SIZE:
        image = image.resize(STREAM_SIZE, Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=STREAM_JPEG_QUALITY)
    return buffer.getvalue()


def encode_jpeg(frame) -> bytes:
    """BGR frame -> JPEG bytes."""
    import io

    import numpy as np
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1])).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


class MonitorStream:
    """Streams frames to the attached monitor session and keeps its latest public() state.

    With no `engine`, the server computes the landmarks: each frame goes out as a JPEG to
    /monitor/frame, with up to MAX_FRAMES_IN_FLIGHT requests outstanding (the server keeps them in
    order and ignores a frame older than one it already has). The loop follows the camera rather
    than a fixed timer, taking every frame up to `fps`: a timer only slightly slower than the camera
    loses frames, and the server records nothing below 12 fps.
    With an `engine`, the robot computes landmarks itself and posts them plus a 2 fps JPEG; then at
    most one landmark request and one vision request are in flight.
    A frame that finds no free slot is dropped rather than queued. frame_seq restarts at 1 for every
    session; timestamps are capture times.
    A gap over STALL_SECONDS between streamed frames is logged with what held it up (see _note_stall).
    `camera` (camera_watch.CameraWatchdog) follows every read of an attached session: frame() for a new frame,
    tick() (off the event loop: a recovery blocks) for none. By default it recovers with the robot's
    reopen_camera() and logs its media_status(); the heartbeat sends its snapshot().
    `emotion` (multimodal.MultimodalEmotion, or anything with its score()) runs on the robot while `governor`
    says so: with on-robot landmarks it rides on the landmark packet; with streamed frames it runs in the
    background between frames and the latest report goes out with the next frame. Once the governor falls
    back to the laptop the stream only sends frames and the server scores them.
    `focus` (the slot session's, for a dose task's camera) turns the robot's own emotion scoring off outside the
    dose's watch and, for the intake, raises the rate to `intake_fps` (focus()).
    """

    def __init__(self, app, robot, engine, *, clock=time.monotonic, run_blocking=asyncio.to_thread,
                 encode=encode_jpeg, stream_encode=encode_stream_jpeg, fps=CAPTURE_FPS,
                 vision_interval=VISION_INTERVAL, emotion=None, emotion_interval=EMOTION_INTERVAL,
                 max_in_flight=MAX_FRAMES_IN_FLIGHT, camera=None, governor=None, intake_fps=INTAKE_FPS):
        self.app, self.robot, self.engine = app, robot, engine
        self.camera = camera if camera is not None else CameraWatchdog(
            getattr(robot, "reopen_camera", _cannot_reopen), getattr(robot, "media_status", _no_media_status),
            clock=clock, media_released=getattr(robot, "media_released", None))
        self.emotion, self.emotion_interval = emotion, emotion_interval
        self.governor = governor or ComputeGovernor("auto" if emotion is not None else "robot", clock=clock)
        self._last_emotion = float("-inf")
        self._emotion_busy = False
        self._emotion_report: dict | None = None   # scored on a streamed frame, not yet sent
        self._emotion_times: deque = deque()
        self.clock, self.run_blocking, self.encode, self.stream_encode = clock, run_blocking, encode, stream_encode
        self.max_in_flight = max_in_flight
        self._frames_in_flight = 0
        self.fps = fps
        self.intake_fps = intake_fps
        self.interval = 1.0 / fps
        self._max_fps: float | None = None   # set_max_fps's cap, None without one
        self._focus: str | None = None       # focus(): None, "search" or "intake"
        self.vision_interval = vision_interval
        self.session: dict | None = None
        self.latest: dict | None = None
        self.latest_at: float | None = None   # when `latest` came from the server (clock); None for attach's answer
        self.frame_seq = 0
        self._latest_seq = 0
        self._error: Exception | None = None
        self._landmark_busy = False
        self._vision_busy = False
        self._last_vision = float("-inf")
        self._landmark_times: deque = deque()
        self._vision_times: deque = deque()
        self._camera_times: deque = deque()
        self._next_due = float("-inf")   # when the server stream's next frame is due
        self._streaming_since: float | None = None
        self._slow_camera_logged = False
        self._tasks: set = set()
        self._health_since: float | None = None
        self._health_round_trips: list[float] = []
        self._health_bytes = 0
        self._health_dropped = 0
        # What held the server stream up, for _note_stall.
        self._sent_at: dict = {}         # one key per unanswered request -> when it went out
        self._last_streamed: float | None = None
        self._last_stall_log = float("-inf")
        self._stalls = 0
        self._camera_asked: float | None = None   # since when the stream has waited for a new camera frame
        self._clear_stall_notes()

    # ── the SlotSession-facing interface ─────────────────────────────────
    def attach(self, monitor: dict) -> None:
        self._note_stream_health(final=True)
        self.session = {"session_id": monitor["session_id"], "generation": monitor["generation"]}
        self.latest = dict(monitor)
        self.latest_at = None
        self.frame_seq = 0
        self._latest_seq = 0
        self._error = None
        self._streaming_since = None
        self._last_streamed = None
        self._stalls = 0
        self._camera_asked = None
        self._clear_stall_notes()
        self.camera.attach()

    def detach(self) -> None:
        self._note_stream_health(final=True)
        self.session = None
        self.latest = None
        self.latest_at = None
        self.camera.detach()

    def take_error(self) -> Exception | None:
        error, self._error = self._error, None
        return error

    def set_max_fps(self, fps: float | None) -> None:
        """At most `fps` frames a second from the next frame on (a companion session's COMPANION_CAPTURE_FPS: its
        camera only tells who is there, at less CPU for the robot and the server), or None: back to the rate this
        stream was made with. Below SERVER_FPS_MIN the slow-camera warning is off: slow on purpose."""
        self._max_fps = fps
        self._set_interval()

    def focus(self, mode: str | None) -> None:
        """What a dose task's camera is for, from the next frame on (robot app 0.18.3; asked in the 16 Nov 2026 task:
        "during pill intake run nothing on the robot so it can focus on getting 30 fps, and process it on the laptop"):
        - "intake" (the dose's own session: the medicine prompt and the watch): frames at up to `intake_fps`, the
          camera's own rate;
        - "search" (finding the patient for a dose, the meal question): at the rate this stream was made with;
        - None: as the stream was made (its rate; emotion on the robot while the governor says so).
        Under a focus the robot scores no emotion (_robot_rests) except while the dose's emotion window is open (the
        watch: the slot session's mood.begin() .. end()). The server scores the verified face on the streamed frames
        itself, but its /monitor/frame never reads the robot's score and nothing feeds the server's own scores back
        into the dose's evidence: the robot's samples in the watch are the only reading in the dose's summary, which
        the server turns into family's mood line (dose_report.emotion_note). set_max_fps's cap still applies."""
        if mode not in FOCUS_MODES:
            raise ValueError(f"focus must be one of {FOCUS_MODES}")
        self._focus = mode
        self._set_interval()

    def _robot_rests(self) -> bool:
        """A dose task's focus with the dose's emotion window closed (the search, the meal question, the medicine
        prompt): the robot scores no emotion and the laptop scores the streamed frames. In the watch (the emotion
        engine's `active`, its begin() .. end()) the robot scores the face as without a focus, governor and all,
        at most every emotion_interval: those samples are the dose summary's reading."""
        return self._focus is not None and not getattr(self.emotion, "active", False)

    def _set_interval(self) -> None:
        rate = self.intake_fps if self._focus == "intake" else self.fps
        self.interval = 1.0 / (rate if self._max_fps is None else min(rate, self._max_fps))

    # ── rates for the heartbeat ──────────────────────────────────────────
    def _rate(self, times: deque) -> float:
        cutoff = self.clock() - FPS_WINDOW
        while times and times[0] < cutoff:
            times.popleft()
        return round(len(times) / FPS_WINDOW, 1)

    def landmark_fps(self) -> float:
        return self._rate(self._landmark_times)

    def vision_fps(self) -> float:
        return self._rate(self._vision_times)

    def camera_fps(self) -> float:
        """New frames the camera handed the server stream: the ceiling for landmark_fps."""
        return self._rate(self._camera_times)

    def emotion_fps(self) -> float:
        """Emotion scores the robot itself completed (0 while the laptop scores)."""
        return self._rate(self._emotion_times)

    def emotion_compute(self) -> str | None:
        """"robot" or "laptop" (multimodal.governor; "laptop" while a focus rests the robot), None when emotion is
        off."""
        if self.emotion is None:
            return None
        return LAPTOP if self._robot_rests() else self.governor.compute

    def emotion_status(self) -> dict | None:
        if self.emotion is None:
            return None
        status = {**self.governor.status(), "fps": self.emotion_fps(), "share": self.governor.share(self.clock())}
        if self._robot_rests():
            status.update(compute=LAPTOP, reason=f"dose {self._focus}: the laptop scores the streamed frames")
        branches = getattr(self.emotion, "branches", None)
        if branches is not None:
            status["branches"] = branches
        last = getattr(self.emotion, "last", None)
        if last:
            status["last"] = {"top": last.get("top"), "used": last.get("used")}
        return status

    def _server_vision(self) -> bool:
        """Frames go to the server (it computes landmarks, identity and emotion) rather than landmarks: always under a
        focus (the server scores emotion only on frames it computed the landmarks of)."""
        return self.engine is None or self._focus is not None or not self.governor.on_robot(self.clock())

    # ── pipeline ─────────────────────────────────────────────────────────
    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            started = self.clock()
            try:
                await self.step()
            except Exception:
                log.exception("capture step failed")
                await asyncio.sleep(0.5)
            pause = self._pause(started)
            asleep = self.clock()
            await asyncio.sleep(pause)
            # Waking late means something else held this process's event loop, or the CPU, meanwhile.
            self._loop_late = max(self._loop_late, self.clock() - asleep - pause)

    def _pause(self, started: float) -> float:
        if self.session is not None and self._server_vision():
            # Sleep until the next frame may go out, then take the first one the camera hands over.
            return max(FRAME_POLL_SECONDS, self._next_due - self.interval * PACE_EARLY - self.clock())
        return max(0.0, self.interval - (self.clock() - started))

    async def step(self) -> None:
        session = self.session
        if session is not None and self._server_vision():
            if self._health_since is None:
                self._health_since = self.clock()
            self._note_stream_health()
            await self._stream_frame(session)
            return
        if session is None or self._landmark_busy:
            return
        frame = await self.run_blocking(self.robot.get_frame)
        captured = self.clock()
        if self.session is not session:
            return
        if frame is None:
            await self.run_blocking(self.camera.tick)   # a recovery blocks for a while: never on the event loop
            return
        self._camera_seen()
        self.frame_seq += 1
        seq = self.frame_seq
        packet = await self.run_blocking(self.engine.process, frame, seq, captured * 1000.0)
        if self.session is not session:
            return   # session changed while the landmark models ran: this frame is stale
        packet = await self._with_emotion(frame, packet, captured)
        jpeg = None
        if not self._vision_busy and captured - self._last_vision >= self.vision_interval:
            self._last_vision = captured
            jpeg = await self.run_blocking(self.encode, frame)
        self._landmark_busy = True
        self._spawn(self._send_landmarks(session, {**session, **packet}, seq, jpeg))

    async def _stream_frame(self, session) -> None:
        # The camera's own frame: encode_stream_jpeg crops and scales it in one pass.
        asked = self.clock()
        frame = await self.run_blocking(self.robot.get_camera_frame)
        captured = self.clock()
        if self.session is not session:
            return
        if frame is None:
            if self._camera_asked is None:
                self._camera_asked = asked
            await self.run_blocking(self.camera.tick)   # a recovery blocks for a while: never on the event loop
            return
        self._camera_wait = max(self._camera_wait, captured - (asked if self._camera_asked is None
                                                               else self._camera_asked))
        self._camera_asked = None
        self._camera_seen()
        self._note_camera_frame(captured)
        self._maybe_score(frame, captured)
        if captured < self._next_due - self.interval * PACE_EARLY:
            return   # the camera runs faster than the stream: skip this one
        jpeg = await self.run_blocking(self.stream_encode, frame)
        for _ in range(FRAME_WAIT_STEPS):
            if self._frames_in_flight < self.max_in_flight or self.session is not session:
                break
            await asyncio.sleep(0.005)
        if self.session is not session:
            return
        if self._frames_in_flight >= self.max_in_flight:
            self._no_slot += 1
            self._health_dropped += 1
            if self._sent_at:
                self._oldest_request = max(self._oldest_request, self.clock() - min(self._sent_at.values()))
            return
        self.frame_seq += 1
        self._frames_in_flight += 1
        self._note_stall(captured)
        # Keep to the schedule (a 15 fps camera streamed at 10 fps sends 2 frames in 3), unless the camera fell
        # more than a frame behind it: then start again from this frame.
        on_time = captured - self._next_due <= self.interval
        self._next_due = (self._next_due if on_time else captured) + self.interval
        request = object()
        self._sent_at[request] = self.clock()
        self._spawn(self._send_frame(session, self.frame_seq, captured, jpeg, request))

    def _note_stream_health(self, *, final: bool = False) -> None:
        """Successful frame answers and JPEG bytes sent in this session's current window (kB = 1000 bytes).

        Round trips belong to the window in which they answer; failed requests still count towards upload.
        A detached session's late answers cannot enter the next session's counts. p90 is the nearest rank.
        """
        if self._health_since is None:
            return
        now = self.clock()
        elapsed = max(0.0, now - self._health_since)
        if not final and elapsed < STREAM_HEALTH_SECONDS:
            return
        if final and (not self._health_round_trips or elapsed < 0.5):
            self._health_since = None
            self._health_round_trips.clear()
            self._health_bytes = self._health_dropped = 0
            return
        trips = sorted(self._health_round_trips)
        count = len(trips)
        log.info("server stream health: %d frames in %.1f s (%.2f fps answered), round trip median %.3f s / "
                 "p90 %.3f s / max %.3f s, upload %.2f kB/s, %d dropped for want of a free request slot",
                 count, elapsed, count / elapsed if elapsed else 0.0,
                 statistics.median(trips) if trips else 0.0,
                 trips[math.ceil(count * 0.9) - 1] if trips else 0.0, trips[-1] if trips else 0.0,
                 self._health_bytes / 1000 / elapsed if elapsed else 0.0, self._health_dropped)
        self._health_since = None if final else now
        self._health_round_trips.clear()
        self._health_bytes = self._health_dropped = 0

    def _clear_stall_notes(self) -> None:
        """Start the notes on what holds up the next streamed frame."""
        self._camera_wait = 0.0       # longest wait for a new camera frame
        self._loop_late = 0.0         # latest the event loop woke up
        self._no_slot = 0             # frames dropped while every request was unanswered
        self._oldest_request = 0.0    # the oldest unanswered request at such a drop

    def _note_stall(self, captured: float) -> None:
        """Log a gap the server will see before this frame (it trusts no gap over 0.25 s), with what held it up.

        On 2 Oct 2026 the stream stopped for ~1 s at a time in every slot state, then 4-6 answers came within
        0.2 s, and nothing said where it had waited. Frames dropped behind old unanswered requests point at Wi-Fi
        or the server (whose log names its slow frames), a late event loop at this process, and a long camera
        wait at the camera feed (or a starved CPU).
        """
        gap = 0.0 if self._last_streamed is None else captured - self._last_streamed
        self._last_streamed = captured
        limit = max(STALL_SECONDS, 2 * self.interval)   # a slowed stream (set_max_fps) has long gaps by design
        if gap > limit:
            self._stalls += 1
            if captured - self._last_stall_log >= STALL_LOG_SECONDS:
                self._last_stall_log = captured
                log.warning("server stream: %.2f s between frames before frame %d (%d gap(s) over %.2f s since the "
                            "last report); longest wait for a camera frame %.2f s, event loop up to %.2f s late, "
                            "frames dropped for want of a free request slot: %d (oldest unanswered request %.2f s)",
                            gap, self.frame_seq, self._stalls, limit, self._camera_wait, self._loop_late,
                            self._no_slot, self._oldest_request)
                self._stalls = 0
        self._clear_stall_notes()

    def _camera_seen(self) -> None:
        """A new camera frame for the watchdog. After a stall the slow-camera warning may fire again, measured from
        the recovery."""
        recovered = self.camera.state in NOT_WORKING
        self.camera.frame()
        if recovered:
            self._slow_camera_logged = False
            self._streaming_since = None

    def _note_camera_frame(self, captured: float) -> None:
        """Count camera frames, and say once in the log when the camera alone keeps the server from recording; not
        while this stream's own cap (set_max_fps, a companion session) reads the camera that slowly on purpose."""
        self._camera_times.append(captured)
        fps = self.camera_fps()   # also forgets frames older than the window
        if self._streaming_since is None:
            self._streaming_since = captured
        capped = self._max_fps is not None and self._max_fps < SERVER_FPS_MIN
        if (not self._slow_camera_logged and not capped and captured - self._streaming_since >= FPS_WINDOW
                and fps < SERVER_FPS_MIN):
            self._slow_camera_logged = True
            # Reachy Mini daemon 1.11 caps the camera feed it shares with apps at 10 fps (IPC_FPS in
            # reachy_mini/media/media_server.py); tools/deploy_to_robot.py --camera-ipc-fps 15 lifts it. Daemon 1.8.3
            # has no such cap (INTAKE_FPS): there a slow camera is the camera itself or a starved CPU.
            log.warning("the camera hands this app only %.1f fps; the server records doses only at >= %.0f fps, "
                        "so every dose goes to family confirmation. Check the daemon's IPC_FPS.",
                        fps, SERVER_FPS_MIN)

    async def _send_frame(self, session, seq: int, captured: float, jpeg: bytes, request: object) -> None:
        report, self._emotion_report = self._emotion_report, None
        extra = {} if report is None else {"emotion": report}
        sent = self.clock()
        if self.session is session:
            self._health_bytes += len(jpeg)
        try:
            response = await self.app.monitor_frame(session["session_id"], session["generation"], seq, captured, jpeg,
                                                    **extra)
            if self.session is session:
                self._health_round_trips.append(self.clock() - sent)
            self._landmark_times.append(self.clock())
            self._accept(session, response)
        except BridgeError as exc:
            self._fail(session, exc)
        finally:
            self._sent_at.pop(request, None)
            self._frames_in_flight -= 1

    def _emotion_due(self, captured: float):
        """The verified face to score now on the robot, or None (nothing verified, not due yet, or the laptop's turn:
        the governor's, or a dose task's focus outside the watch (_robot_rests), which the governor never counts as a
        missed score)."""
        target = (self.latest or {}).get("target_box")
        if (self.emotion is None or self._robot_rests() or not target
                or captured - self._last_emotion < self.emotion_interval):
            return None
        if not self.governor.on_robot(captured):
            return None
        self._last_emotion = captured
        self.governor.due(captured)
        return target

    async def _with_emotion(self, frame, packet: dict, captured: float) -> dict:
        """Attach the robot-scored emotion of the server-verified face (the server re-checks it)."""
        target = self._emotion_due(captured)
        if target is None:
            return packet
        started = self.clock()
        try:
            report = await self.run_blocking(self.emotion.score, frame, packet, target)
        except Exception as exc:   # emotion is optional; never lose the landmark frame over it
            log.exception("emotion scoring failed")
            self.governor.failed(exc, self.clock())
            return packet
        self._note_scored(started)
        return packet if report is None else {**packet, "emotion": report}

    def _maybe_score(self, frame, captured: float) -> None:
        """Streamed frames: score the verified face in the background; a scorer still busy counts as too slow."""
        target = self._emotion_due(captured)
        if target is None or self._emotion_busy:
            return
        self._emotion_busy = True
        self._spawn(self._score_frame(frame, target, captured))

    async def _score_frame(self, frame, target, captured: float) -> None:
        started = self.clock()
        try:
            report = await self.run_blocking(self.emotion.score, frame, None, target)
        except Exception as exc:
            log.exception("emotion scoring failed")
            self.governor.failed(exc, self.clock())
            return
        finally:
            self._emotion_busy = False
        self._note_scored(started)
        if report is not None:
            # No landmarks on the robot here: the server matches the box to the face it verified.
            self._emotion_report = {"probabilities": report["probabilities"], "target_box": list(target),
                                    "timestamp": captured}

    def _note_scored(self, started: float) -> None:
        now = self.clock()
        self._emotion_times.append(now)
        self.governor.scored(now - started, now)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*tuple(self._tasks))

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        track_task(task, self._tasks)

    async def _send_landmarks(self, session, packet, seq, jpeg) -> None:
        try:
            response = await self.app.monitor_landmarks(packet)
            self._landmark_times.append(self.clock())
            self._accept(session, response)
            # Like the browser: the JPEG follows its landmark packet, so the server can pair them.
            if jpeg is not None and self.session is session and not self._vision_busy:
                self._vision_busy = True
                self._spawn(self._send_vision(session, seq, jpeg))
        except BridgeError as exc:
            self._fail(session, exc)
        finally:
            self._landmark_busy = False

    async def _send_vision(self, session, seq, jpeg) -> None:
        try:
            response = await self.app.monitor_vision(session["session_id"], session["generation"], seq, jpeg)
            self._vision_times.append(self.clock())
            self._accept(session, response)
        except BridgeError as exc:
            self._fail(session, exc)
        finally:
            self._vision_busy = False

    def _accept(self, session, response) -> None:
        # Mirrors Intake.tsx acceptStatus: never move back to an older frame's state,
        # and never let a same-frame response without `recorded` hide one with it.
        if self.session is not session or not response:
            return
        seq = int(response.get("frame_seq") or 0)
        if seq < self._latest_seq:
            return
        if seq == self._latest_seq and self.latest and self.latest.get("recorded") and not response.get("recorded"):
            return
        self._latest_seq = seq
        self.latest = response
        self.latest_at = self.clock()

    def _fail(self, session, exc: Exception) -> None:
        if self.session is session:
            self._error = exc


class Runner:
    def __init__(self, *, app, robot, clips, stream, voice=None, speaker=None, language="zh-TW",
                 heartbeat_seconds=HEARTBEAT_SECONDS, tick_seconds=TICK_SECONDS, run_blocking=asyncio.to_thread,
                 ack=True, gestures=True, mood=None, follow=None, clock=time.monotonic, server_url=None, lines=None,
                 microphone=None, control_key=None, idle_moves=True, chat_follow=None, wake=None, speaker_lead=0.0,
                 speech_wobble=True):
        self.app, self.robot, self.clips, self.stream, self.voice = app, robot, clips, stream, voice
        # bridge/wake.py WakeCall (robot app 0.18.6): 小慈 listens for its name while idle, as every heartbeat allows,
        # and never while a slot, a live chat or a family call runs; None without the spotter
        self.wake = wake
        self.speaker, self.language, self.mood, self.follow = speaker, language, mood, follow
        self.speech_wobble = speech_wobble
        self.chat_follow = chat_follow   # follow.ChatFollower: the gaze follows the face in a chat (0.18.5), or None
        self.lines = lines   # bridge/lines.py LineCache: Reachy's lines in the live voice, for every slot
        # bridge/microphone.py MicrophoneSwitch: the Reachy card's microphone switch, at every heartbeat (quick fix 8)
        self.microphone = microphone
        # The key POST /api/microphone takes (web.py, quick fix 9), sent with the control address at every heartbeat
        self.control_key = control_key
        self.ack, self.gestures = ack, gestures   # check-in 「嗯」 and body language (SlotSession)
        self.idle_moves = idle_moves              # 小慈's small idle movements (SlotSession, bridge/idle.py)
        # The live chat's speaker lead in seconds (SlotSession -> live.LiveChat, 0.18.8): the settings page's value
        # from the service; 0 here is the just-in-time speaker of 0.18.7
        self.speaker_lead = speaker_lead
        self.heartbeat_seconds = heartbeat_seconds
        self.tick_seconds = tick_seconds
        self.run_blocking = run_blocking
        self.clock = clock
        from medcare_reachy.bridge.wake import PreWake
        self.prewake = PreWake(robot, run_blocking, clock, listener=voice)
        if self.wake is not None:
            self.wake.on_woke = self._prewake
        self.handoff_at: float | None = None
        self.handoff_sleep: asyncio.Task | None = None
        self.slot: SlotSession | None = None
        self._motion_lock = threading.RLock()
        self._motion_holder = None
        self._motion_users = 0
        self.timing_settings = {"medicine_search_seconds": MEDICINE_SEARCH_TIMEOUT,
                                "medicine_retry_seconds": 10, "chat_rest_seconds": REST_AFTER_SECONDS}
        self.timings_applied_version = None
        self.stopping = asyncio.Event()
        self.robot_reachable: bool | None = None
        # The server as the heartbeat and the task poll last saw it (server_status(), the settings page). When the
        # laptop's address changed, both loops only logged a timeout every 10-15 s while the page said "running".
        self.server_url = server_url               # the settings page's server address, for the log and the status
        self.server_ok_at: float | None = None     # when the server last answered a heartbeat or a task poll (clock)
        self.server_error: str | None = None       # the last failure, e.g. "ConnectTimeout: POST /api/device/heartbeat"
        self.server_fail_since: float | None = None   # when the current streak of failures began; None while reachable
        self.server_state: str | None = None       # "reachable", "unreachable" or "not_authorised"; None: no answer yet

    def motion_busy(self) -> str | None:
        """The single reader of the external motion hold, shared by leases and wake calls."""
        with self._motion_lock:
            return self._motion_holder

    def hold_motion(self, name: str) -> bool:
        """Reserve motion from the settings thread before it starts any worker.

        Refused while a visit, a family call or a wake call already moves the robot. A task leased meanwhile is
        not refused: its session waits in run_slot / run_call (_session_motion) until the hold is released.
        This is a local motor exclusion rule; the server still owns task eligibility.
        """
        with self._motion_lock:
            if (self.motion_busy() is not None or self._motion_users or self.slot is not None
                    or self._wake_busy() is not None or self.prewake.current is not None
                    or (self.prewake.expiry is not None and not self.prewake.expiry.done())):
                return False
            self._motion_holder = name
            return True

    def release_motion(self) -> None:
        with self._motion_lock:
            self._motion_holder = None

    @asynccontextmanager
    async def _session_motion(self):
        """One admission gate for polling and both session types; nested runner calls share it."""
        while True:
            with self._motion_lock:
                if self.motion_busy() is None:
                    self._motion_users += 1
                    break
            await asyncio.sleep(TICK_SECONDS)
        try:
            yield
        finally:
            with self._motion_lock:
                self._motion_users -= 1

    def request_shutdown(self) -> None:
        """Process exit: leave the task leased so it is resumed (tasks/current) or re-queued on lease expiry."""
        self.stopping.set()
        self._sync_wake()
        if self.slot:
            self.slot.stop("bridge_shutdown", abort=False)

    # ── the wake call (bridge/wake.py) ───────────────────────────────────
    def _wake_busy(self) -> str | None:
        """Why the robot is not idle for the wake call now, or None: the bridge stopping, a task (a slot, its live
        chat included) or a family call running, or the listener suspended (the microphone is someone else's).
        A slot's terminal rest is the sole exception: its final status succeeded and only sleep remains."""
        if self.motion_busy() is not None:
            return "external motion is running"
        if self.stopping.is_set():
            return "the bridge is stopping"
        if self.handoff_at is not None or self.handoff_sleep is not None:
            return "the chat is handing the patient to medicine"
        if self.slot is not None:
            if isinstance(self.slot, family_call.CallSession):
                return "a family call runs"
            if not getattr(self.slot, "wake_listening", False):
                return "a task runs"
        if self.voice is not None and getattr(self.voice, "suspended", False):
            return "the listener is suspended"
        return None

    def _prewake(self) -> None:
        """Only a final woke answer lends one shared motion. During terminal rest it waits for the slot's
        sleep; a late answer during unfinished work still cannot move the robot."""
        with self._motion_lock:
            if self._wake_busy() is None:
                self.prewake.start(after=self.slot.sleep_move if self.slot is not None else None)
            else:
                # No pre-wake means no expiry task owns this buffer. A late answer during a visit cannot retain it.
                discard = getattr(self.voice, "take_wake_audio", None)
                if callable(discard):
                    discard()

    def _sync_wake(self) -> None:
        """Arm or disarm the wake call's ear for the state now (WakeCall.sync); never raises."""
        if self.wake is None:
            return
        try:
            armed = self.wake.armed
            self.wake.sync(self._wake_busy())
            if not armed and self.wake.armed and self.slot is not None:
                log.info("[WAKE] armed during the wind-down (task %s, sleep move running)", self.slot.status)
        except Exception:
            log.exception("[WAKE] arming failed; the wake call stays as it was")

    async def _rest_handoff(self) -> None:
        """30 Nov 2026 review: a failed/empty lease must not strand the chat's awake pose. Take ownership
        before yielding, and share one sleep with expiry, stop_all and shutdown. Like SlotSession._sleep_after_task,
        shield the SDK worker and drain it on cancellation; a new lease waits for this same task before moving.
        robot.sleep retains its motor-fault refusal. Keep the ear off until rest ends, so no pre-wake can race it.
        """
        if self.handoff_sleep is None and self.handoff_at is not None:
            self.handoff_at = None
            log.info("handoff expired without a medicine slot; 小慈 lies down now")
            self.handoff_sleep = asyncio.create_task(self.run_blocking(self.robot.sleep), name="handoff-sleep")
        move = self.handoff_sleep
        if move is None:
            return
        try:
            await asyncio.shield(move)
        except asyncio.CancelledError:
            await asyncio.shield(move)
            raise
        except Exception:
            log.exception("handoff sleep failed")
        finally:
            if move.done() and self.handoff_sleep is move:
                self.handoff_sleep = None
                self._sync_wake()

    async def _handoff_loop(self) -> None:
        """Own the ten-second deadline even while tasks/next long-polls, returns 204, or retries a dead server.
        A leased slot takes motion ownership atomically; its ordinary wake/sleep needs no extra rest beforehand.
        """
        while not self.stopping.is_set():
            if (self.slot is None and self.handoff_at is not None
                    and self.clock() - self.handoff_at >= HANDOFF_SECONDS):
                await self._rest_handoff()
            await self._pause(TICK_SECONDS)

    async def run(self) -> None:
        loops = [asyncio.create_task(self.stream.run(self.stopping)),
                 asyncio.create_task(self._heartbeat_loop()),
                 asyncio.create_task(self._handoff_loop())]
        tasks = asyncio.create_task(self._task_loop())
        stopping = asyncio.create_task(self.stopping.wait())
        try:
            await asyncio.wait({tasks, stopping}, return_when=asyncio.FIRST_COMPLETED)
            if not tasks.done():
                # Don't sit out a 25 s long poll on shutdown; a running slot ends itself on cancellation
                # (session ended, robot asleep, task left leased for recovery).
                tasks.cancel()
                await asyncio.gather(tasks, return_exceptions=True)
            elif not tasks.cancelled():
                tasks.result()
        finally:
            stopping.cancel()
            self.stopping.set()
            if not tasks.done():
                tasks.cancel()
                await asyncio.gather(tasks, return_exceptions=True)
            for loop in loops:
                loop.cancel()
            await asyncio.gather(*loops, return_exceptions=True)
            await self._rest_handoff()
            if self.wake is not None:
                await self.wake.close()   # no listening for the name, and a wake request still under way given up
            await self.prewake.close()

    async def _task_loop(self) -> None:
        # Restart recovery: a task this device already holds comes first. The same applies after
        # failing closed on app loss: the lease is still ours, so tasks/next would never return it. And after a
        # failed poll (7 Dec 2026): the server may have leased a task whose answer was lost (Wi-Fi moving to
        # another access point mid-reply left a wake call's task leased and 小慈 asleep, every new call busy).
        # tasks/current hands it back, as after a restart; the server keeps a wake call's words for 60 s.
        check_current = True
        while not self.stopping.is_set():
            request = "GET /api/device/tasks/current" if check_current else "GET /api/device/tasks/next"
            try:
                if check_current:
                    task = await self.app.tasks_current()
                    check_current = False
                else:
                    task = await self.app.tasks_next(TASK_WAIT)
            except NotAuthorised as exc:
                self._server_refused(_failure(exc, request))   # the server answered, but not to this robot's key
                log.error("device token rejected (%s); pair the robot again or restore consent", exc.detail)
                await self._pause(60)
                continue
            except BridgeError as exc:
                self._server_failed(exc, request)
                log.warning("task poll failed: %s", exc)
                check_current = True   # its answer may have carried a lease: tasks/current hands it back
                await self._pause(5)
                continue
            self._server_ok()
            if task:
                slot = await self.run_slot(task)
                check_current = slot.result in RESUMABLE

    async def _pause(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self.stopping.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    # ── the server as this runner sees it ────────────────────────────────
    def _server_ok(self) -> None:
        """A heartbeat or a task poll the server answered: one INFO line at the first, and after every streak of
        failures."""
        if self.server_ok_at is None or self.server_state != "reachable":
            log.info("[STARTUP] server: reachable at %s", self.server_url)
        self.server_ok_at, self.server_fail_since, self.server_state = self.clock(), None, "reachable"

    def _server_failed(self, exc: BridgeError, request: str) -> None:
        """A heartbeat or a task poll that failed: one WARNING when a streak begins, not every 10 s (the loops' own
        lines say each failure)."""
        self.server_error = _failure(exc, request)
        if self.server_fail_since is None:
            self.server_fail_since = self.clock()
            log.warning("[STARTUP] server: cannot reach %s (%s)", self.server_url, self.server_error)
        self.server_state = "unreachable"

    def _server_refused(self, error: str) -> None:
        """A heartbeat or a task poll the server answered 401/403 (NotAuthorised), or a heartbeat answered stop_all:
        it answers, but not to this robot's key (another computer's server, a revoked key, withdrawn consent), so it
        never leases this robot a task. Not reachable (issue 6 of the resilience audit, 19 Oct 2026: another computer's
        server answered 401 for 24 min while the status page said reachable). One WARNING when it begins."""
        self.server_error = error
        if self.server_state != "not_authorised":
            log.warning("[STARTUP] server: %s refuses this robot's key (%s)", self.server_url, self.server_error)
        self.server_fail_since, self.server_state = None, "not_authorised"

    def server_status(self) -> dict:
        """For the settings page (service.status()): whether the server answers this robot (`state`, `reachable`),
        and since or for how long."""
        now = self.clock()
        return {"url": self.server_url,
                "state": self.server_state,
                "reachable": self.server_state == "reachable",
                "last_ok_seconds_ago": None if self.server_ok_at is None else round(now - self.server_ok_at, 1),
                "unreachable_for_seconds": (None if self.server_fail_since is None
                                            else round(now - self.server_fail_since, 1)),
                "last_error": self.server_error}

    async def run_slot(self, task: dict) -> SlotSession:
        async with self._session_motion():
            return await self._run_slot(task)

    async def _run_slot(self, task: dict) -> SlotSession:
        log.info("task %s (%s): %d dose(s)", task.get("task_id"), task.get("reason"), len(task.get("doses", [])))
        if not (task.get("wake") is True and task.get("reason") == "checkin"):
            discard = getattr(self.voice, "take_wake_audio", None)
            if callable(discard):
                discard()
        prewake = None if task.get("reason") == "family_call" else await self.prewake.take()
        if self.handoff_sleep is not None:
            await self._rest_handoff()   # expiry already owns the SDK; never wake against its sleeping worker
        # Consume once, even for an unrelated task. The payload alone never proves the robot stayed awake.
        # 29 Nov 2026: preserve the pose across task polling without letting the wind-down ear start a pre-wake.
        handoff = self.handoff_at is not None and 0 <= self.clock() - self.handoff_at <= HANDOFF_SECONDS
        inherited = self.handoff_at
        if task.get("reason") == "family_call":
            return await self.run_call(task)
        slot = SlotSession(task, app=self.app, robot=self.robot, clips=self.clips, stream=self.stream,
                           voice=self.voice, speaker=self.speaker, language=self.language,
                           run_blocking=self.run_blocking, ack=self.ack, gestures=self.gestures, mood=self.mood,
                           follow=self.follow, lines=self.lines, idle_moves=self.idle_moves,
                           chat_follow=self.chat_follow, speaker_lead=self.speaker_lead,
                           speech_wobble=self.speech_wobble,
                           prewake=prewake, handoff=handoff)
        slot.chat_rest_seconds = self.timing_settings["chat_rest_seconds"]
        self.slot = slot
        self.handoff_at = None   # no await between transferring the pose and making the new owner visible
        slot.on_wind_down = self._sync_wake
        self._sync_wake()   # a task runs: no listening for the name (a wake task's own chat included)
        if self.stopping.is_set():
            slot.stop("bridge_shutdown", abort=False)
        try:
            while not slot.done:
                await slot.tick()
                if not slot.done:
                    await asyncio.sleep(self.tick_seconds)
        except asyncio.CancelledError:
            slot.stop("bridge_shutdown", abort=False)   # end the session and sleep the robot, keep the lease
            await slot.tick()
            raise
        finally:
            if slot.done and slot.result == "completed" and getattr(slot, "ended_awake", False):
                self.handoff_at = self.clock()
            elif inherited is not None and not getattr(slot, "pose_owned", False):
                # A stale wake lease, for example, deliberately never moves. It cannot discard an inherited pose.
                self.handoff_at = inherited
                await self._rest_handoff()
            if self.stopping.is_set():
                await self._rest_handoff()
            self.slot = None
            self._sync_wake()   # idle again: the name is listened for again while the last heartbeat allows it
        return slot

    async def run_call(self, task: dict) -> "family_call.CallSession":
        async with self._session_motion():
            return await self._run_call(task)

    async def _run_call(self, task: dict) -> "family_call.CallSession":
        """A family call (bridge/call.py) in place of a dose session: it holds the robot until the call ends. The
        heartbeat's stop_all and microphone reach it as they reach a slot (self.slot). From 0.18.6 the speech listener
        is suspended for the call, as for a live chat: the call's microphone loop is the one reader (two would each get
        part of the sound), and the wake call never spots a name in the call's audio."""
        prewake = await self.prewake.take()
        if self.handoff_sleep is not None:
            await self._rest_handoff()
        session = family_call.CallSession(task, app=self.app, robot=self.robot, language=self.language,
                                          run_blocking=self.run_blocking, prewake=prewake)
        self.slot = session
        self._sync_wake()
        if self.stopping.is_set():
            session.stop("bridge_shutdown")
        ran = False
        try:
            if self.voice is not None:
                await self.run_blocking(self.voice.suspend)
            ran = True
            self.handoff_at = None   # CallSession.run always owns wake and its finally always sleeps
            await session.run()
        except asyncio.CancelledError:
            session.stop("bridge_shutdown")
            raise
        finally:
            if not ran:
                await self._rest_handoff()
            if self.voice is not None:
                self.voice.resume()
            self.slot = None
            self._sync_wake()
        return session

    async def heartbeat_once(self) -> dict | None:
        first = self.robot_reachable is None
        try:
            self.robot_reachable = bool(await self.run_blocking(self.robot.is_reachable))
        except Exception:
            self.robot_reachable = False
        if first:
            log.info("[STARTUP] robot: %s", "reachable (the SDK has its connection to the daemon)" if self.robot_reachable
                     else "unreachable (the SDK could not connect to the daemon; see the warning above)")
        if self.robot_reachable:
            # A camera recovery the daemon refused leaves this app's media released, the speaker and the microphone
            # with it, and outside a stalled session nothing else asks for it back (restore_media never raises).
            await self.run_blocking(self.robot.restore_media)
        microphone = self.microphone
        # The daemon's microphone volume, null when it could not be read within microphone.DAEMON_TIMEOUT (2 s).
        volume = None if microphone is None else await microphone.read()
        payload = {"robot_reachable": self.robot_reachable, "landmark_fps": self.stream.landmark_fps(),
                   "vision_fps": self.stream.vision_fps(), "bridge_version": __version__,
                   "missing_clips": self.clips.missing_count,
                   # What this app can do beyond its version line: the server queues family calls only for a robot
                   # that says it takes them, and answers wake_call only to one that announces it (0.18.6: only
                   # while the spotter is usable, WakeCall.features)
                   "features": [*LIVE_FEATURES, family_call.FEATURE,
                                *(self.wake.features() if self.wake is not None else ())],
                   "companion": bool(self.slot is not None and getattr(self.slot, "companion_since", None) is not None),
                   "microphone_volume": volume}
        if self.timings_applied_version is not None:
            payload["timings_applied_version"] = self.timings_applied_version
        compute = getattr(self.stream, "emotion_compute", lambda: None)()
        if compute is not None:   # the server ignores fields it doesn't know yet
            payload.update({"emotion_compute": compute, "emotion_fps": self.stream.emotion_fps()})
        control = await self._control()
        if control is not None:   # where the server calls POST /api/microphone (the card's button), and the key
            payload["control"] = control
        try:
            response = await self.app.heartbeat(payload, camera=self.stream.camera.snapshot())
        except NotAuthorised as exc:
            self._server_refused(_failure(exc, "POST /api/device/heartbeat"))
            response = {"stop_all": True, "microphone": False}   # revoked device or withdrawn consent
        except BridgeError as exc:
            self._server_failed(exc, "POST /api/device/heartbeat")
            log.warning("heartbeat failed: %s", exc)
            self._sync_wake()   # no new answer: the last one ages (WAKE_FRESH_SECONDS), and then nothing listens
            return None
        else:
            if response.get("stop_all"):
                # The server answers the heartbeat 200 with stop_all only for a revoked device or withdrawn consent,
                # where tasks/next answers 401/403: not authorised too, or each heartbeat would undo the task poll's.
                self._server_refused("stop_all: POST /api/device/heartbeat")
            else:
                self._server_ok()
        if not response.get("stop_all"):
            self._apply_timings(response.get("timing_settings"))
        if response.get("stop_all") and self.slot:
            log.warning("stop_all from app: stopping the current slot")
            self.slot.stop("stop_all")
        if self.slot and "microphone" in response:
            # Withdrawn microphone consent takes effect within one heartbeat, not only at the next task.
            self.slot.task["microphone"] = bool(response["microphone"])
        if "task_due" in response and self.slot:
            # Medicine first (spec 2026-10-12 companion 4.5): a companion session ends for a medicine task now due.
            self.slot.medicine_due(handoff=bool(response.get("task_due_handoff")),
                                   due=bool(response["task_due"]))
        if self.wake is not None:
            # The wake call (0.18.6): wake_call from every answer, idle or not (missing, false or stop_all: no
            # listening), applied within this beat
            self.wake.heartbeat(response)
            self._sync_wake()
            if self.slot is not None and response.get("wake_call") is False:
                ended = getattr(self.slot, "wake_call_off", None)   # a wake chat's waiver ends with the switch
                if callable(ended):
                    ended()
        if response.get("stop_all") and self.slot is None:
            await self._rest_handoff()
        muted = response.get("mic_muted")
        if microphone is not None and isinstance(muted, bool):
            # The Reachy card's microphone switch: volume 0 while it is off (an older server sends no mic_muted).
            await microphone.apply(muted, volume)
        return response

    def _apply_timings(self, settings) -> None:
        # 30 Nov 2026: heartbeat delivers settings, never code. A running medicine visit keeps its own clock.
        settings = settings if isinstance(settings, dict) else {}
        limits = {"medicine_search_seconds": (MEDICINE_SEARCH_TIMEOUT, 10, 300),
                  "medicine_retry_seconds": (10, 5, 600), "chat_rest_seconds": (REST_AFTER_SECONDS, 30, 3600)}
        values = {key: timing_seconds(settings.get(key), *bounds) for key, bounds in limits.items()}
        version = settings.get("version")
        valid = all(type(settings.get(key)) is int and low <= settings[key] <= high
                    for key, (_, low, high) in limits.items())
        version = version if valid and isinstance(version, str) and 0 < len(version) <= 80 else None
        if values != self.timing_settings or version != self.timings_applied_version:
            log.info("timings applied: %s -> %s (version %s)", self.timing_settings, values, version)
        self.timing_settings, self.timings_applied_version = values, version
        if isinstance(self.slot, SlotSession):
            self.slot.chat_rest_seconds = values["chat_rest_seconds"]

    async def _control(self) -> dict | None:
        """The heartbeat's `control`: {"url", "key"}, found again at every heartbeat (the robot's address can change
        with the network), or None without a key or an address found within CONTROL_URL_TIMEOUT."""
        if not self.control_key:
            return None
        try:
            url = await asyncio.wait_for(self.run_blocking(control_url, self.server_url), CONTROL_URL_TIMEOUT)
        except Exception:   # asyncio.TimeoutError; control_url itself never raises
            url = None
        return None if url is None else {"url": url, "key": self.control_key}

    async def _heartbeat_loop(self) -> None:
        while not self.stopping.is_set():
            await self.heartbeat_once()
            await self._pause(self.heartbeat_seconds)
