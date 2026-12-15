"""A family member looking in through 小慈's camera, the pet cam (robot app 0.15.2; MedAiCarePlus services/family_call.py).

A family member opened the link the server sent them on LINE after a dose went untaken; the server queued a
family_call task, and the runner runs this session for it instead of a dose session (runner.run_slot). It is the pet
cam (listen, talk, look around) through the server instead of the home Wi-Fi:

- the robot wakes and opens a WebSocket to the server's /api/device/call (its robot key; device port), names its task,
  and says the server's `announce` line (「您的家人小美透過我的鏡頭來看看您喔。」); once the line has played it sends
  `said`. The server sends `connect` at once (a pet cam: no question), and `end` with a line when it is over. Since
  0.18.0 the lines play only from the server's sentence clip in the live voice (`clip`), never Matcha;
- the microphone goes to the server from the start, MIC frames of FRAME_SAMPLES PCM16 at 16 kHz (the server hears the
  answer and, once connected, passes them on), silence while 小慈's speaker plays and ECHO_TAIL_SECONDS after it, so
  the family member never hears their own voice come back;
- connected, the camera goes too: VIDEO messages, one JPEG at CALL_FPS (runner.encode_stream_jpeg, 480x360); the
  family member's voice comes as binary PCM16 and plays through the live chat's Player; `look` messages ({yaw, pitch}
  each -1..1, repeated while held) turn the head at LOOK_SPEED_DEG a second within YAW_LIMIT_DEG and PITCH_LIMIT_DEG,
  stopping when none came for LOOK_STALE_SECONDS (a dead-man switch for internet lag). The antennas perk up a little
  while the call is connected: 小慈 is on a call;
- it ends with the server's `end` (its line said first), the runner's stop (stop_all, shutdown), the microphone consent
  withdrawn (the heartbeat's microphone), a closed socket, or MAX_SECONDS. The head comes back to the front, the robot
  sleeps, and the task is reported completed with the outcome.
"""

import asyncio
import io
import json
import logging
import time

import numpy as np

from medcare_reachy.bridge import audio_format
from medcare_reachy.bridge.live import (BLOCK_SAMPLES, BLOCK_SECONDS, FRAME_SAMPLES, LATE_RESET_SECONDS, ONSET_LEVEL,
                                        RATE, SAY, Player, connect_websocket, mic_pcm, to_pcm)
from medcare_reachy.bridge.media import resample
from medcare_reachy.bridge.speech_clip import SPEECH_CLIP_SECONDS, fetch_speech, is_speech_clip

log = logging.getLogger(__name__)


def wav_pcm(data: bytes) -> np.ndarray:
    """A 16-bit PCM WAV (the server's sentence clip) as PCM16 mono at RATE; ValueError for anything else."""
    samples, rate = audio_format.decode_wav(io.BytesIO(data))
    return to_pcm(resample(samples, int(rate), RATE))

FEATURE = "family_call"          # announced in the heartbeat: the server queues calls only for such a robot
MIC, VIDEO = 1, 3                # the binary messages' type bytes (MedAiCarePlus family_call.MIC / VIDEO)
CALL_FPS = 8.0
ECHO_TAIL_SECONDS = 0.6          # the microphone stays silent this long after 小慈's speaker last made sound
LOOK_SPEED_DEG = 25.0            # degrees a second, held at full stick
LOOK_STALE_SECONDS = 0.6         # no look message this long: the head stops
LOOK_HZ = 25.0
YAW_LIMIT_DEG, PITCH_LIMIT_DEG = 40.0, 20.0   # soft limits from the front (the pet cam's: 55 and 30)
ON_CALL_ANTENNAS = (-12.0, 12.0)              # [right, left] offsets: perked a little (right -, left +)
ANTENNA_RAMP_SECONDS = 0.6
MAX_SECONDS = 25 * 60.0          # the server ends a call well before (FAMILY_CALL_MAX_MINUTES); this only guards it
LAST_LINE_SECONDS = 12.0         # the last line plays out for at most this long
MIC_IDLE_SECONDS = 0.005
CALL_PATH = "/api/device/call"


def clamp(value, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return 0.0
    return max(low, min(high, float(value)))


class Steering:
    """The head's look-around: integrates the family member's held direction into a yaw and pitch (degrees from the
    front), within the soft limits, and stops when the direction is stale."""

    def __init__(self, clock):
        self.clock = clock
        self.yaw = self.pitch = 0.0
        self._want = (0.0, 0.0)
        self._want_at = float("-inf")
        self._last: float | None = None

    def want(self, yaw, pitch) -> None:
        self._want = (clamp(yaw, -1.0, 1.0), clamp(pitch, -1.0, 1.0))
        self._want_at = self.clock()

    def step(self) -> bool:
        """Move on to now; True when the head moved."""
        now = self.clock()
        dt = 0.0 if self._last is None else min(0.2, now - self._last)
        self._last = now
        yaw_dir, pitch_dir = self._want if now - self._want_at <= LOOK_STALE_SECONDS else (0.0, 0.0)
        if not (yaw_dir or pitch_dir) or dt <= 0:
            return False
        yaw = clamp(self.yaw + yaw_dir * LOOK_SPEED_DEG * dt, -YAW_LIMIT_DEG, YAW_LIMIT_DEG)
        pitch = clamp(self.pitch + pitch_dir * LOOK_SPEED_DEG * dt, -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG)
        moved = (yaw, pitch) != (self.yaw, self.pitch)
        self.yaw, self.pitch = yaw, pitch
        return moved


class CallSession:
    """One family call (module docstring). The runner gives it the leased task and calls run(); stop() ends it from
    another coroutine of the same loop; medicine_due() does nothing (the medicine task runs right after the call)."""

    def __init__(self, task: dict, *, app, robot, language: str = "zh-TW", run_blocking=None, clock=time.monotonic,
                 sleep=asyncio.sleep, connect=connect_websocket, prewake=None):
        self.task, self.app, self.robot, self.language = task, app, robot, language
        self.task_id = str(task.get("task_id"))
        self.prewake = prewake
        self.clock, self._sleep, self._connect = clock, sleep, connect
        self._run_blocking = run_blocking or (lambda fn, *args: asyncio.to_thread(fn, *args))
        self.player = Player()
        self.steering = Steering(clock)
        self.done = False
        self.outcome: str | None = None
        self.connected_at: float | None = None
        self.frames_sent = self.video_sent = 0
        self._socket = None
        self._stop_reason: str | None = None
        self._stopping = asyncio.Event()
        self._saying = 0
        self._announcement: asyncio.Task | None = None
        self._sound_at: float | None = None
        self._end_line = False
        self._status = task.get("status") or "leased"

    # ── the runner's side ───────────────────────────────────────────────────────────────────────────────────────
    @property
    def result(self) -> str | None:
        """The runner consumes task status; the call-specific reason stays in outcome."""
        return self._status if self.done else None

    def stop(self, reason: str, abort: bool = False) -> None:
        if self._stop_reason is None:
            self._stop_reason = reason
            self._stopping.set()

    def medicine_due(self, handoff: bool = False, *, due: bool = True) -> None:
        pass   # a dose falling due waits for the call: the family member is probably asking for it

    async def run(self) -> str:
        """The whole call; never raises. Returns the outcome."""
        try:
            self.outcome = await self._call()
        except Exception:
            log.exception("family call %s failed", self.task_id)
            self.outcome = "robot_error"
        finally:
            await self._wind_down()
            self.done = True
        log.info("family call %s: %s (%d microphone frames, %d video frames)", self.task_id, self.outcome,
                 self.frames_sent, self.video_sent)
        return self.outcome

    async def _advance(self, status: str, detail: dict | None = None) -> None:
        order = ("leased", "searching", "in_progress", "completed")
        start = order.index(self._status) + 1 if self._status in order else 1
        targets = order[start:order.index(status) + 1] if status in order else (status,)
        for target in targets:
            try:
                await self.app.task_status(self.task_id, target, detail if target == status else None)
            except Exception as exc:
                log.warning("family call %s: status %s not reported (%r)", self.task_id, target, exc)
            self._status = target

    async def _call(self) -> str:
        await self._advance("in_progress")
        if self.prewake is not None:
            await self.prewake.wait()
        else:
            await self._run_blocking(self.robot.wake)
        await self._run_blocking(self.robot.hold_head)
        if not await self._run_blocking(self.robot.start_live_audio):
            return "no_audio"
        try:
            self._socket = await self._connect(self.app.call_url(), self.app.auth_header())
        except Exception as exc:
            log.warning("family call %s: no connection to the server (%r)", self.task_id, exc)
            return "connect_failed"
        await self._send({"type": "start", "task_id": self.task_id})
        inbox: asyncio.Queue = asyncio.Queue()
        workers = [asyncio.create_task(self._read(inbox)), asyncio.create_task(self._mic_loop()),
                   asyncio.create_task(self._play_loop()), asyncio.create_task(self._video_loop()),
                   asyncio.create_task(self._look_loop())]
        started = self.clock()
        try:
            while True:
                if self._stop_reason is not None:
                    await self._send({"type": "end", "reason": self._stop_reason})
                    return self._stop_reason
                if not self.task.get("microphone", True):
                    await self._send({"type": "end", "reason": "microphone_withdrawn"})
                    return "microphone_withdrawn"
                if self.clock() - started >= MAX_SECONDS:
                    await self._send({"type": "end", "reason": "max_length"})
                    return "max_length"
                failed = next((w for w in workers if w.done() and not w.cancelled() and w.exception()), None)
                if failed is not None:   # the microphone, the speaker, the camera or the head stopped working
                    log.error("family call %s: a loop failed", self.task_id, exc_info=failed.exception())
                    await self._send({"type": "end", "reason": "robot_error"})
                    return "robot_error"
                try:
                    message = await asyncio.wait_for(inbox.get(), 0.1)
                except asyncio.TimeoutError:
                    continue
                if message is None:
                    return "disconnected"
                if isinstance(message, (bytes, bytearray)):
                    if self.connected_at is not None and not self._end_line:
                        self.player.add_live(bytes(message), self.clock())
                    continue
                outcome = await self._control(message)
                if outcome is not None:
                    return outcome
        finally:
            await self._stop_announcement()
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if self._socket is not None:
                await self._socket.close()

    async def _control(self, text) -> str | None:
        try:
            message = json.loads(text)
        except (TypeError, ValueError):
            return None
        kind = message.get("type") if isinstance(message, dict) else None
        if kind == "announce":
            await self._stop_announcement()
            self._announcement = asyncio.create_task(self._ask(message.get("clip")))
        elif kind == "connect":
            self.connected_at = self.clock()
            log.info("family call %s: connected", self.task_id)
        elif kind == "look":
            if self.connected_at is not None:
                self.steering.want(message.get("yaw"), message.get("pitch"))
        elif kind == "end":
            self._end_line = True
            await self._stop_announcement()
            self.player.flush()
            self.connected_at = None
            line = message.get("speech_text")
            if isinstance(line, str) and line.strip():
                await self._say(message.get("clip"))
                await self._played(LAST_LINE_SECONDS)
            reason = str(message.get("reason") or "ended")
            return reason if reason == "no_call" else "ended"
        return None

    async def _stop_announcement(self) -> None:
        """A delayed opening belongs to this call and cannot queue audio after its end."""
        task = self._announcement
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._announcement = None

    async def _ask(self, clip) -> None:
        await self._say(clip)
        await self._played(LAST_LINE_SECONDS)
        await self._send({"type": "said"})

    async def _played(self, limit: float) -> None:
        """Wait until Reachy's own lines have played (at most `limit` seconds)."""
        ends = self.clock() + limit
        while (self._saying or self.player.has(SAY)) and self.clock() < ends:
            await self._sleep(0.05)

    async def _wind_down(self) -> None:
        if self.prewake is not None:
            await asyncio.gather(asyncio.shield(self.prewake.task), return_exceptions=True)
        try:
            await self._run_blocking(self.robot.stop_live_audio)
        except Exception:
            log.exception("family call %s: the speaker did not stop cleanly", self.task_id)
        for step in ("hold_head", "sleep"):
            try:
                await self._run_blocking(getattr(self.robot, step))
            except Exception:
                log.exception("family call %s: %s failed", self.task_id, step)
        await self._advance("completed", {"reason": "family_call", "outcome": self.outcome or "ended"})

    # ── the socket ──────────────────────────────────────────────────────────────────────────────────────────────
    async def _read(self, inbox: asyncio.Queue) -> None:
        while True:
            message = await self._socket.receive()
            await inbox.put(message)
            if message is None:
                return

    async def _send(self, message) -> bool:
        if self._socket is None:
            return False
        return await self._socket.send(message if isinstance(message, (bytes, bytearray)) else json.dumps(message))

    # ── 小慈's own lines ───────────────────────────────────────────────────────────────────────────────────────
    async def _say(self, clip) -> None:
        """One of the server's lines, from its sentence clip in the live voice (`clip` {"id": "speech", "key"},
        AppClient.speech_clip, at most SPEECH_CLIP_SECONDS). Without one the line is not said (no Matcha since 0.18.0;
        logged, never the words)."""
        self._saying += 1
        try:
            data = None
            if is_speech_clip(clip, self.app):
                try:
                    data = await fetch_speech(self.app, clip, self.language, SPEECH_CLIP_SECONDS)
                except Exception as error:   # asyncio.TimeoutError included; AppClient itself never raises
                    log.warning("family call %s: a line's clip did not come (%s)", self.task_id,
                                type(error).__name__)
            if data is None:
                log.warning("family call %s: a line had no clip in the live voice, so it was not said", self.task_id)
                return
            self.player.add_say(await self._run_blocking(wav_pcm, data), still=False)
        except Exception:
            log.exception("family call %s: a line could not be played", self.task_id)
        finally:
            self._saying -= 1

    def _quiet(self) -> bool:
        """The microphone may carry the room: 小慈 says nothing and its speaker has been silent ECHO_TAIL_SECONDS."""
        if self._saying or self.player.has(SAY):
            return False
        return self._sound_at is None or self.clock() - self._sound_at >= ECHO_TAIL_SECONDS

    # ── microphone, speaker, camera, head ───────────────────────────────────────────────────────────────────────
    async def _mic_loop(self) -> None:
        pending = np.zeros(0, dtype="<i2")
        while True:
            chunk = await self._run_blocking(self.robot.get_audio)
            if chunk is None:
                await self._sleep(MIC_IDLE_SECONDS)
                continue
            pending = np.concatenate([pending, mic_pcm(*chunk)])
            while len(pending) >= FRAME_SAMPLES:
                frame, pending = pending[:FRAME_SAMPLES], pending[FRAME_SAMPLES:]
                if not self._quiet():
                    frame = np.zeros(FRAME_SAMPLES, dtype="<i2")   # 小慈's own sound: never sent back as the room
                if not await self._send(bytes([MIC]) + frame.tobytes()):
                    return
                self.frames_sent += 1
            await self._sleep(0)

    async def _play_loop(self) -> None:
        next_tick = self.clock()
        while True:
            block, kind = self.player.block(self.clock())
            await self._run_blocking(self.robot.push_audio, block.astype(np.float32) / 32768)
            if kind is not None and int(np.abs(block.astype(np.int32)).max()) > ONSET_LEVEL:
                self._sound_at = self.clock()
            next_tick += BLOCK_SECONDS
            now = self.clock()
            if now - next_tick > LATE_RESET_SECONDS:
                try:
                    await self._run_blocking(self.robot.fill_live_audio)
                except Exception:
                    log.exception("family call %s: the speaker's gap could not be filled", self.task_id)
                next_tick = self.clock()
            else:
                await self._sleep(max(0.0, next_tick - now))

    async def _video_loop(self) -> None:
        from medcare_reachy.bridge.runner import encode_stream_jpeg   # runner imports this module

        while True:
            await self._sleep(1.0 / CALL_FPS)
            if self.connected_at is None:
                continue
            frame = await self._run_blocking(self.robot.get_camera_frame)
            if frame is None:
                continue
            jpeg = await self._run_blocking(encode_stream_jpeg, frame)
            if not await self._send(bytes([VIDEO]) + jpeg):
                return
            self.video_sent += 1

    async def _look_loop(self) -> None:
        sent_antennas = None
        while True:
            await self._sleep(1.0 / LOOK_HZ)
            if self.connected_at is None:
                continue
            share = min(1.0, (self.clock() - self.connected_at) / ANTENNA_RAMP_SECONDS)
            antennas = (ON_CALL_ANTENNAS[0] * share, ON_CALL_ANTENNAS[1] * share)
            moved = self.steering.step()
            if moved or antennas != sent_antennas:
                await self._run_blocking(self.robot.look, self.steering.yaw, self.steering.pitch, antennas)
                sent_antennas = antennas
