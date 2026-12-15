"""The pet cam through the robot (bridge/call.py): the session wakes the robot, names its task, says the server's
line from its clip in the live voice (never Matcha, 0.18.0) and tells it once it has played, sends the microphone from
the start (silence while 小慈's speaker plays and just after) and the camera only once connected, plays the family
member's voice, turns the head within its soft limits and stops it when the look messages stop, says the last line,
puts the robot to sleep and reports the task completed with the outcome. The runner runs it for a family_call task and
announces the feature in its heartbeat."""

import asyncio
import io
import json
import wave

import numpy as np
import pytest

from medcare_reachy.bridge import call
from medcare_reachy.bridge.call import MIC, VIDEO, CallSession, Steering
from medcare_reachy.bridge.tests.fakes import FakeClock, FakeRobot, FakeSocket
from medcare_reachy.bridge.tests.test_live import inline, no_wait, run, until


def clip_wav(seconds=0.5, level=9000, rate=24000):
    """A 16-bit PCM WAV with sound in it, as the server's sentence clips are."""
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.full(int(seconds * rate), level, "<i2").tobytes())
    return out.getvalue()


class App:
    def __init__(self):
        self.statuses = []
        self.clips = {}       # key -> WAV the server has
        self.fetched = []     # (key, language) the robot asked for

    async def speech_clip(self, key, language):
        self.fetched.append((key, language))
        return self.clips.get(key)

    async def task_status(self, task_id, status, detail=None):
        self.statuses.append((task_id, status, detail))

    def call_url(self):
        return "ws://app:8001/api/device/call"

    def auth_header(self):
        return {"Authorization": "Bearer rdv1.token"}


class World:
    def __init__(self, live_audio=True, connect_error=None):
        self.clock = FakeClock()
        self.app = App()
        self.robot = FakeRobot()
        self.robot.live_audio = live_audio
        self.socket = FakeSocket()
        self.connect_error = connect_error
        self.connected = []
        self.task = {"task_id": "t1", "reason": "family_call", "status": "leased", "microphone": True}
        self.session = CallSession(self.task, app=self.app, robot=self.robot, run_blocking=inline,
                                   clock=self.clock.monotonic, sleep=no_wait, connect=self._connect)

    async def _connect(self, url, headers):
        self.connected.append((url, headers))
        if self.connect_error is not None:
            raise self.connect_error
        return self.socket

    def json_sent(self):
        return [json.loads(m) for m in self.socket.sent if isinstance(m, str)]

    def binary(self, kind):
        return [m for m in self.socket.sent if isinstance(m, (bytes, bytearray)) and m[0] == kind]

    def mic(self, level, chunks=4):
        for _ in range(chunks):
            self.robot.mic.append((np.full(640, level / 32768, np.float32), 16000))


def test_a_call_from_start_to_the_last_line():
    async def scenario():
        w = World()
        running = asyncio.create_task(w.session.run())
        await until(lambda: w.json_sent())
        assert w.json_sent()[0] == {"type": "start", "task_id": "t1"}
        assert w.connected == [("ws://app:8001/api/device/call", {"Authorization": "Bearer rdv1.token"})]
        assert {"wake", "hold_head", "start_live_audio"} <= set(w.robot.calls)
        w.app.clips["k1"] = clip_wav()
        pushed_before_line = len(w.robot.pushed)
        w.socket.serve({"type": "announce", "speech_text": "您的家人小美透过我的镜头来看看您喔。",
                        "clip": {"id": "speech", "key": "k1"}})
        await until(lambda: {"type": "said"} in w.json_sent())
        assert w.app.fetched == [("k1", "zh-TW")]                  # the line in the live voice, never synthesised
        await until(lambda: len(w.robot.pushed) > pushed_before_line)
        w.socket.serve(np.full(320, 9000, "<i2").tobytes())       # before the call connects: never played
        w.robot.camera_frame = np.zeros((720, 1280, 3), np.uint8)
        w.mic(3000)
        await until(lambda: w.binary(MIC))
        assert w.binary(VIDEO) == []                               # no camera before it connects
        pushed_before = len(w.robot.pushed)
        w.socket.serve({"type": "connect"})
        await until(lambda: w.binary(VIDEO))
        assert w.binary(VIDEO)[0][1:3] == b"\xff\xd8"               # a JPEG
        w.socket.serve(np.full(8000, 9000, "<i2").tobytes())       # the family member's voice
        await until(lambda: len(w.robot.pushed) > pushed_before)
        w.socket.serve({"type": "look", "yaw": 1, "pitch": 0})
        await until(lambda: w.session.steering._want == (1.0, 0.0))   # the message has been handled
        w.clock.t += 0.2
        await until(lambda: w.session.steering.yaw > 0)
        assert 0 < w.session.steering.yaw <= call.YAW_LIMIT_DEG
        w.app.clips["k2"] = clip_wav()
        w.socket.serve({"type": "end", "speech_text": "镜头关掉啰。", "clip": {"id": "speech", "key": "k2"}})
        outcome = await asyncio.wait_for(running, 5)
        assert outcome == "ended" and ("k2", "zh-TW") in w.app.fetched
        assert w.robot.calls[-3:] == ["stop_live_audio", "hold_head", "sleep"]
        assert [s for _, s, _ in w.app.statuses] == ["searching", "in_progress", "completed"]
        assert w.app.statuses[-1][2] == {"reason": "family_call", "outcome": "ended"}
        assert w.session.done
    run(scenario)


def test_the_microphone_sends_silence_while_and_just_after_xiaoci_plays_the_family_voice():
    async def scenario():
        w = World()
        running = asyncio.create_task(w.session.run())
        await until(lambda: w.json_sent())
        w.socket.serve({"type": "connect"})
        await until(lambda: w.session.connected_at is not None)
        w.socket.serve(np.full(8000, 9000, "<i2").tobytes())
        await until(lambda: w.session._sound_at is not None)
        sent = len(w.binary(MIC))
        w.mic(5000, chunks=2)
        await until(lambda: len(w.binary(MIC)) >= sent + 2)
        assert all(not any(frame[1:]) for frame in w.binary(MIC)[sent:])   # the room is not sent back
        await until(lambda: not w.session.player.queued)
        w.clock.t += call.ECHO_TAIL_SECONDS + 0.1
        sent = len(w.binary(MIC))
        w.mic(5000, chunks=2)
        await until(lambda: len(w.binary(MIC)) >= sent + 2)
        assert any(any(frame[1:]) for frame in w.binary(MIC)[sent:])
        w.socket.serve({"type": "end"})
        await asyncio.wait_for(running, 5)
    run(scenario)


@pytest.mark.parametrize("how, outcome", [("stop", "stop_all"), ("microphone", "microphone_withdrawn"),
                                          ("drop", "disconnected")])
def test_the_call_ends_on_a_stop_a_withdrawn_microphone_or_a_dropped_socket(how, outcome):
    async def scenario():
        w = World()
        running = asyncio.create_task(w.session.run())
        await until(lambda: w.json_sent())
        if how == "stop":
            w.session.stop("stop_all")
        elif how == "microphone":
            w.task["microphone"] = False
        else:
            w.socket.drop()
        assert await asyncio.wait_for(running, 5) == outcome
        if how != "drop":
            assert w.json_sent()[-1] == {"type": "end", "reason": outcome}
        assert w.robot.calls[-2:] == ["hold_head", "sleep"]
        assert w.app.statuses[-1][1] == "completed" and w.app.statuses[-1][2]["outcome"] == outcome
    run(scenario)


def test_no_speaker_or_no_server_ends_it_at_once():
    async def scenario():
        w = World(live_audio=False)
        assert await w.session.run() == "no_audio" and w.connected == []
        w = World(connect_error=OSError("refused"))
        assert await w.session.run() == "connect_failed"
        assert w.app.statuses[-1][2]["outcome"] == "connect_failed"
    run(scenario)


def test_a_server_without_this_call_ends_it_as_no_call():
    async def scenario():
        w = World()
        running = asyncio.create_task(w.session.run())
        await until(lambda: w.json_sent())
        w.socket.serve({"type": "end", "reason": "no_call"})
        assert await asyncio.wait_for(running, 5) == "no_call"
    run(scenario)


def test_steering_moves_at_its_speed_stays_within_the_soft_limits_and_stops_when_the_messages_stop():
    clock = FakeClock()
    steer = Steering(clock.monotonic)
    steer.step()
    steer.want(1, 0.5)
    clock.t += 0.1
    assert steer.step() and steer.yaw == pytest.approx(2.5) and steer.pitch == pytest.approx(1.25)
    for _ in range(100):
        steer.want(1, 1)
        clock.t += 0.1
        steer.step()
    assert (steer.yaw, steer.pitch) == (call.YAW_LIMIT_DEG, call.PITCH_LIMIT_DEG)
    steer.want(-1, -1)
    clock.t += call.LOOK_STALE_SECONDS + 0.1                     # no message since: the head stays where it is
    yaw = steer.yaw
    assert not steer.step() and steer.yaw == yaw
    steer.want("left", float("nan"))                             # nonsense never moves it
    clock.t += 0.1
    assert not steer.step()


def test_the_runner_runs_a_call_for_a_family_call_task_and_announces_it():
    from medcare_reachy.bridge import runner

    assert call.FEATURE == "family_call"
    assert "_session_motion" in runner.Runner.run_slot.__code__.co_names
    source = runner.Runner._run_slot.__code__.co_names
    assert "run_call" in source


def test_a_loop_that_fails_ends_the_call_instead_of_going_on_without_it():
    async def scenario():
        w = World()

        def broken():
            raise RuntimeError("microphone gone")

        w.robot.get_audio = broken
        assert await asyncio.wait_for(w.session.run(), 5) == "robot_error"
        assert w.json_sent()[-1] == {"type": "end", "reason": "robot_error"}
        assert w.robot.calls[-2:] == ["hold_head", "sleep"]
    run(scenario)


def test_a_line_without_its_clip_in_the_live_voice_is_not_said_and_the_session_goes_on():
    async def scenario():
        w = World()
        running = asyncio.create_task(w.session.run())
        await until(lambda: w.json_sent())
        pushed = len(w.robot.pushed)
        w.socket.serve({"type": "announce", "speech_text": "您的家人小美透过我的镜头来看看您喔。",
                        "clip": {"id": "speech", "key": "gone"}})
        await until(lambda: {"type": "said"} in w.json_sent())   # still told: the camera goes on
        assert w.app.fetched == [("gone", "zh-TW")] and not w.session.player.has(call.SAY)
        assert not any(np.any(block) for block in w.robot.pushed[pushed:])
        w.socket.serve({"type": "end"})
        assert await asyncio.wait_for(running, 5) == "ended"
    run(scenario)


def test_a_clip_is_read_as_pcm16_mono_at_the_players_rate():
    pcm = call.wav_pcm(clip_wav(seconds=1.0, rate=24000))
    assert pcm.dtype == np.dtype("<i2") and abs(len(pcm) - call.RATE) <= 1 and pcm.max() > 0
    with pytest.raises(ValueError):
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(1)
            wav.setframerate(8000)
            wav.writeframes(b"\x80" * 800)
        call.wav_pcm(out.getvalue())
