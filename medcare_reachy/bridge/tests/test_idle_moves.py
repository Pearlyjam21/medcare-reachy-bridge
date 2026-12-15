"""小慈's small idle movements (0.18.2): their bounds, the gesture stream's overlay, the robot facade's guards (sound,
other moves, motor faults), the rhythm, the session states they may play in, and the settings switch."""

import asyncio
import logging
import random
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import gestures, media, moves
from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.gestures import (
    IDLE_FADE_SECONDS, IDLE_LIMITS, IDLE_SECONDS, IDLES, LIMITS, SPEAK_ANTENNA, Gestures, Pose, idle_pattern)
from medcare_reachy.bridge.idle import GAP_SECONDS, RETRY_SECONDS, IdleMoves
from medcare_reachy.bridge.live import LiveChat
from medcare_reachy.bridge.media import NEUTRAL_ANTENNAS, ReachyRobot
from medcare_reachy.bridge.session import IDLE_AFTER_VOICE_SECONDS, SlotSession
from medcare_reachy.bridge.tests.fakes import (
    FakeApp, FakeClips, FakeClock, FakeRobot, FakeStream, Harness, dose, make_task)
from medcare_reachy.bridge.tests.test_gestures import Mini, awake, wait_for
from medcare_reachy.bridge.tests.test_session_checkin import chatting
from medcare_reachy.bridge.tests.test_session_intake import waiting
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat, live_task

MOTOR_ERROR = "Motor communication error! Check connections and power supply"


# ── the movements ────────────────────────────────────────────────────────

def test_every_idle_movement_is_tiny_calm_and_starts_and_ends_at_rest():
    """Within IDLE_LIMITS (antennas 5°, head 3°, no body turn, no shift), far below the speaking gesture's 8° of
    antenna, under 9°/s, and exactly the neutral pose at both ends."""
    assert set(IDLE_SECONDS) == set(IDLES) and len(IDLES) >= 4
    assert max(IDLE_LIMITS["right"], IDLE_LIMITS["left"]) < SPEAK_ANTENNA
    assert all(IDLE_LIMITS[name] <= LIMITS[name] for name in LIMITS)
    for variant in IDLES:
        for side in (-1, 1):
            duration = IDLE_SECONDS[variant]
            assert idle_pattern(variant, 0.0, side) == Pose() and idle_pattern(variant, duration, side) == Pose()
            assert idle_pattern(variant, -0.1, side) == Pose()
            times = np.arange(0.0, duration, 0.01)
            poses = [idle_pattern(variant, t, side) for t in times]
            assert any(any(pose) for pose in poses)                              # it moves at all
            for pose in poses:
                for name, value in pose._asdict().items():
                    assert abs(value) <= IDLE_LIMITS[name] + 1e-9, (variant, side, name, value)
                assert pose.body_yaw == pose.x == pose.y == pose.z == 0.0
                assert max(abs(pose.roll), abs(pose.pitch), abs(pose.yaw)) <= 3.0
            for a, b in zip(poses, poses[1:]):
                assert max(abs(y - x) for x, y in zip(a, b)) / 0.01 <= 9.0, variant   # degrees per second
    with pytest.raises(ValueError):
        idle_pattern("dance", 0.5)
    with pytest.raises(ValueError):
        idle_pattern("tilt", 0.5, side=0)


def test_the_movements_differ_and_turn_toward_the_side_asked_for():
    shapes = {variant: tuple(np.sign(np.round(idle_pattern(variant, IDLE_SECONDS[variant] / 2, 1), 6)))
              for variant in IDLES}
    assert len(set(shapes.values())) == len(IDLES)                               # four different movements
    assert idle_pattern("tilt", 2.0, 1).roll > 0 > idle_pattern("tilt", 2.0, -1).roll
    assert idle_pattern("glance", 1.75, 1).yaw > 0 > idle_pattern("glance", 1.75, -1).yaw
    assert idle_pattern("twitch", 0.9, 1).left > 0 and idle_pattern("twitch", 0.9, -1).right < 0


# ── the gesture stream's overlay ─────────────────────────────────────────

class Clocked:
    """A gesture stream on a fake clock: every pause between targets moves it on, and cues run at their time."""

    def __init__(self, cues=(), **kwargs):
        self.t, self.cues, self.sent, self.idle_at = 0.0, list(cues), [], []
        self.stream = Gestures(self.send, clock=lambda: self.t, sleep=self.sleep, **kwargs)
        self.stream.placed()

    def send(self, pose):
        self.sent.append((self.t, pose))
        if self.stream._idle_move is not None:   # the targets an idle move is part of
            self.idle_at.append(self.t)

    def sleep(self, seconds):
        self.t += seconds
        while self.cues and self.cues[0][0] <= self.t:
            self.cues.pop(0)[1](self.stream)


def test_an_idle_movement_streams_from_the_neutral_pose_and_back_within_its_limits():
    script = Clocked()
    assert script.stream.idle_move("tilt", 1) is True
    assert wait_for(lambda: not script.stream.moving)
    sent = script.sent
    assert sent[0][1] == Pose() and sent[-1][1] == Pose()
    assert IDLE_SECONDS["tilt"] <= sent[-1][0] <= IDLE_SECONDS["tilt"] + 0.1     # then the stream stops by itself
    assert max(pose.roll for _, pose in sent) > 2.0
    for _, pose in sent:
        for name, value in pose._asdict().items():
            assert abs(value) <= IDLE_LIMITS[name] + 1e-9
    for (t0, a), (t1, b) in zip(sent, sent[1:]):
        assert max(abs(y - x) for x, y in zip(a, b)) / (t1 - t0) <= 9.0


def test_an_idle_movement_starts_only_from_rest():
    sent = []
    stream = Gestures(sent.append, sleep=lambda seconds: time.sleep(0.005))
    assert stream.idle_move("breath") is False and sent == []                    # not placed: asleep, or a goto
    stream.placed()
    stream.set("speak")
    assert wait_for(lambda: sent)
    assert stream.idle_move("breath") is False                                    # Reachy speaks
    stream.set(None)
    assert wait_for(lambda: not stream.moving)
    for ask, lift in ((lambda: stream.set_affect("concern"), lambda: stream.set_affect(None)),
                      (lambda: stream.set_footing(1), lambda: stream.set_footing(None)),
                      (lambda: stream.pulse("perk"), lambda: None)):
        ask()
        assert stream.idle_move("breath") is False                                # a posture or a reaction
        lift()
        assert wait_for(lambda: not stream.moving, timeout=5.0)
    stream.halt()
    assert stream.idle_move("breath") is False                                    # halted until placed again
    stream.placed()
    count = len(sent)
    assert stream.idle_move("twitch", -1) is True
    assert stream.idle_move("tilt") is False                                       # one at a time
    assert wait_for(lambda: len(sent) > count)
    stream.halt()


def test_speaking_or_any_other_motion_fades_an_idle_movement_out():
    script = Clocked([(1.0, lambda stream: stream.set("speak")), (3.0, lambda stream: stream.set(None))])
    assert script.stream.idle_move("tilt", 1)
    assert wait_for(lambda: not script.stream.moving)
    fading = [pose for t, pose in script.sent if 1.0 <= t <= 1.0 + IDLE_FADE_SECONDS]
    after = [pose for t, pose in script.sent if t > 1.0 + IDLE_FADE_SECONDS + 0.05]
    assert fading and fading[0].roll > 0 and after                                 # speaking moves no head roll
    assert all(pose.roll == 0.0 for pose in after)
    for (t0, a), (t1, b) in zip(script.sent, script.sent[1:]):
        assert abs(b.roll - a.roll) / (t1 - t0) <= 12.0                           # a gentle fade, no jump
    for cue in (lambda stream: stream.calm(), lambda stream: stream.set_affect("joy"),
                lambda stream: stream.set_footing(-1), lambda stream: stream.pulse("bob")):
        script = Clocked([(1.0, cue)])
        assert script.stream.idle_move("breath", 1)
        assert wait_for(lambda: script.stream._idle_move is None)
        assert 1.0 <= max(script.idle_at) <= 1.0 + IDLE_FADE_SECONDS + 0.05      # gone 0.5 s later, of 5 s
        script.stream.halt()


def test_an_idle_movement_never_eases_the_robot_back_from_a_pose_a_little_off_neutral(caplog):
    where = [Pose(pitch=6.0)]   # the head sank a little: the stream would ease back from there
    script = Clocked(start_from=lambda: where[0])
    assert script.stream.idle_move("glance", 1) is True
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent == [] and "idle moves off until the robot is put back in its neutral pose" in caplog.text
    assert script.stream.idle_move("glance", 1) is False                         # held back until placed again
    script.cues = [(2.0, lambda stream: stream.set(None))]
    script.stream.set("speak")                                                    # a reply still eases back, as before
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent[0][1] == Pose(pitch=6.0)
    where[0] = Pose()
    script.stream.placed()
    sent = len(script.sent)
    assert script.stream.idle_move("glance", 1) is True
    assert wait_for(lambda: not script.stream.moving) and len(script.sent) > sent


@pytest.mark.parametrize("fault", ["reported", "unknown"])
def test_a_motor_fault_stops_an_idle_movement_at_once(fault, caplog):
    faulty = [False]

    def check():
        if faulty[0] and fault == "unknown":
            raise ConnectionError("no status")
        return faulty[0]

    script = Clocked([(1.5, lambda stream: faulty.__setitem__(0, True))], fault=check)
    assert script.stream.idle_move("breath")
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent[-1][0] <= 2.1 < IDLE_SECONDS["breath"]                      # the check every second
    assert "idle move stopped: the robot reports a motor fault" in caplog.text
    count = len(script.sent)
    script.stream.set("speak")                                                    # no motion until placed again
    script.stream.idle_move("tilt")
    time.sleep(0.05)
    assert len(script.sent) == count


def test_a_fault_stops_every_gesture_before_its_first_target(caplog):
    """0.18.5: not only an idle move; until then speaking, thinking and the postures went on after a motor fault."""
    script = Clocked([(2.5, lambda stream: stream.set(None))], fault=lambda: True)
    script.stream.set("speak")
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent == [] and not script.stream.placed_now
    assert "gestures stopped: the robot reports a motor fault" in caplog.text
    script.stream.set("think")                                                    # nothing until placed again
    time.sleep(0.05)
    assert script.sent == []


# ── the robot facade ─────────────────────────────────────────────────────

class StatusMini(Mini):
    """Mini whose daemon status can report a backend error, and whose motion calls can fail, and which fails the test
    on any SDK call that plays a move or a sound."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.backend_error = None
        self.fail = set()   # "goto_target", "wake_up", "set_target" raise while named here
        self.client = types.SimpleNamespace(get_status=lambda wait=True: types.SimpleNamespace(
            backend_status=types.SimpleNamespace(
                motor_control_mode=types.SimpleNamespace(value=self.motors), error=self.backend_error)))
        self.media = types.SimpleNamespace(get_output_audio_samplerate=lambda: 16000, start_playing=lambda: None,
                                           push_audio_sample=lambda samples: None)

    def _maybe_fail(self, name):
        if name in self.fail:
            raise RuntimeError(MOTOR_ERROR)

    def set_target(self, **kwargs):
        self._maybe_fail("set_target")
        super().set_target(**kwargs)

    def goto_target(self, **kwargs):
        self._maybe_fail("goto_target")
        super().goto_target(**kwargs)

    def wake_up(self):
        self._maybe_fail("wake_up")
        super().wake_up()

    def __getattr__(self, name):
        if name in ("play_move", "async_play_move", "cancel_move", "play_sound"):
            raise AssertionError(f"{name} called")
        raise AttributeError(name)


@pytest.fixture
def quick(monkeypatch):
    """Short movements and no settling time after other moves or sound, so the robot tests run in real time."""
    for variant in IDLES:
        monkeypatch.setitem(gestures.IDLE_SECONDS, variant, 0.3)
    monkeypatch.setattr(media, "IDLE_AFTER_MOVE_SECONDS", 0.0)
    monkeypatch.setattr(media, "IDLE_AFTER_SOUND_SECONDS", 0.0)


def head_offsets(target):
    yaw, pitch, roll = moves.head_angles(target["head"])
    right, left = np.degrees(np.array(target["antennas"]) - NEUTRAL_ANTENNAS)
    return {"roll": roll, "pitch": pitch, "yaw": yaw, "body_yaw": np.degrees(target["body_yaw"]), "right": right,
            "left": left, "shift_mm": float(np.linalg.norm(target["head"][:3, 3])) * 1000}


def test_the_robot_plays_an_idle_movement_through_targets_only_and_within_its_limits(quick, monkeypatch):
    monkeypatch.setitem(gestures.IDLE_SECONDS, "twitch", 0.6)
    mini = StatusMini()
    robot = awake(mini)
    before = len(mini.log)
    assert robot.idle_move("twitch", 1) is True
    assert wait_for(lambda: not robot._gestures.moving)
    calls = mini.log[before:]
    assert calls and {name for name, _ in calls} == {"set_target"}                 # an overlay: never a goto
    offsets = [head_offsets(kwargs) for _, kwargs in calls]
    assert max(offset["left"] for offset in offsets) > 3.0
    for offset in offsets:
        assert abs(offset["roll"]) <= 3.0 + 1e-6 and abs(offset["pitch"]) <= 3.0 + 1e-6
        assert abs(offset["yaw"]) <= 3.0 + 1e-6 and abs(offset["body_yaw"]) < 1e-9
        assert abs(offset["right"]) <= 5.0 + 1e-6 and abs(offset["left"]) <= 5.0 + 1e-6
        assert offset["shift_mm"] < 1e-6
    for offset in (offsets[0], offsets[-1]):                                       # from and back to neutral
        assert all(abs(value) < 1e-6 for value in offset.values())


def test_no_idle_movement_asleep_dancing_with_the_motors_off_or_an_unknown_status(quick):
    mini = StatusMini()
    robot = ReachyRobot.attach(mini)
    assert robot.idle_move("tilt") is False                                        # never placed: asleep
    robot.wake()
    assert robot.idle_move("tilt") is False                                        # woken, not yet held at neutral
    robot.hold_head()
    for motors in ("disabled", "gravity_compensation"):
        mini.motors = motors
        assert robot.idle_move("tilt") is False                                    # the motors not on
    mini.motors = "enabled"
    status = mini.client
    mini.client = types.SimpleNamespace(get_status=lambda wait=True: None)
    assert robot.idle_move("tilt") is False                                        # no status: unknown is off here
    mini.client = status
    robot._dancing = True
    assert robot.idle_move("tilt") is False                                        # a recorded move has the servos
    robot._dancing = False
    robot.sleep()
    assert robot.idle_move("tilt") is False                                        # asleep again
    assert mini.targets() == [] and not robot._gestures.moving                     # nothing ever moved
    assert ReachyRobot("localhost").idle_move("tilt") is False                     # no connection


def test_no_idle_movement_right_after_another_move(monkeypatch):
    monkeypatch.setitem(gestures.IDLE_SECONDS, "tilt", 0.3)
    monkeypatch.setattr(media, "IDLE_AFTER_SOUND_SECONDS", 0.0)
    mini = StatusMini()
    robot = awake(mini)
    assert media.IDLE_AFTER_MOVE_SECONDS >= 5.0
    assert robot.idle_move("tilt") is False                                        # hold_head just ended
    robot._moved_at -= media.IDLE_AFTER_MOVE_SECONDS
    assert robot.idle_move("tilt") is True
    assert wait_for(lambda: not robot._gestures.moving)
    robot.look(10.0, 0.0)                                                          # a family call's look
    assert robot.idle_move("tilt") is False


def write_clip(path: Path, seconds: float, rate=16000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((np.ones(int(seconds * rate)) * 3000).astype("<i2").tobytes())


def test_no_idle_movement_while_reachy_speaks_or_just_after(quick, monkeypatch, tmp_path):
    monkeypatch.setattr(media, "IDLE_AFTER_SOUND_SECONDS", 0.2)
    write_clip(tmp_path / "line.wav", 0.3)
    mini = StatusMini()
    robot = awake(mini)
    assert robot.play_clip(tmp_path / "line.wav", wait=False)
    assert robot.idle_move("tilt") is False                                        # the line plays
    time.sleep(0.6)
    assert robot.idle_move("tilt") is True                                         # 0.3 s + 0.2 s later
    assert wait_for(lambda: not robot._gestures.moving)
    robot.push_audio(np.full(320, 0.2, np.float32))                                # the live chat's voice
    assert robot.idle_move("tilt") is False
    time.sleep(0.25)
    robot.push_audio(np.zeros(320, np.float32))                                    # silence is no sound
    assert robot.idle_move("tilt") is True
    assert wait_for(lambda: not robot._gestures.moving)


def test_reachy_starting_to_speak_fades_an_idle_movement_under_way(quick, monkeypatch, tmp_path):
    monkeypatch.setitem(gestures.IDLE_SECONDS, "breath", 4.0)
    write_clip(tmp_path / "line.wav", 0.1)
    for speak in (lambda robot: robot.play_clip(tmp_path / "line.wav", wait=False),
                  lambda robot: robot.push_audio(np.full(320, 0.2, np.float32)),
                  lambda robot: robot.gesture("speak"), lambda robot: robot.calm_idle()):
        mini = StatusMini()
        robot = awake(mini)
        assert robot.idle_move("breath") is True
        assert wait_for(lambda: len(mini.targets()) >= 5)
        began = time.monotonic()
        speak(robot)
        assert wait_for(lambda: robot._gestures._idle_move is None, timeout=2.0)
        assert time.monotonic() - began <= IDLE_FADE_SECONDS + 0.3                # faded, well before its 4 s
        robot._gestures.halt()


@pytest.mark.usefixtures("motor_fault_check_on")
def test_after_a_motor_error_idle_movements_stop_until_the_next_successful_wake(quick, caplog):
    caplog.set_level(logging.INFO)
    mini = StatusMini()
    robot = awake(mini)
    mini.fail.add("goto_target")
    with pytest.raises(RuntimeError):
        robot.hold_head()                                                          # a failed goto
    robot.hold_head()                                                              # 0.18.5: refused, no goto tried
    assert caplog.text.count("idle moves off until the robot wakes again") == 1   # one WARNING
    assert caplog.text.count("a goto refused: no motion until the robot wakes again") == 1
    assert MOTOR_ERROR in caplog.text
    mini.fail.discard("goto_target")
    gotos = mini.names().count("goto_target")
    robot.hold_head()
    assert mini.names().count("goto_target") == gotos                              # still refused: no wake yet
    assert robot.idle_move("tilt") is False                                        # still off: no wake yet
    mini.fail.add("wake_up")
    with pytest.raises(RuntimeError):
        robot.wake()                                                               # a failed wake changes nothing
    robot.hold_head()
    assert robot.idle_move("tilt") is False
    mini.fail.discard("wake_up")
    robot.wake()
    robot.hold_head()
    assert "idle moves allowed again: the robot woke up" in caplog.text
    assert robot.idle_move("tilt") is True
    assert wait_for(lambda: not robot._gestures.moving)


@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_failing_target_during_an_idle_movement_ends_it_and_nothing_retries(quick, monkeypatch, caplog):
    monkeypatch.setitem(gestures.IDLE_SECONDS, "breath", 3.0)
    mini = StatusMini()
    robot = awake(mini)
    assert robot.idle_move("breath")
    assert wait_for(lambda: len(mini.targets()) >= 3)
    mini.fail.add("set_target")
    assert wait_for(lambda: not robot._gestures.moving)
    assert "idle moves off until the robot wakes again: the robot's gesture target failed" in caplog.text
    mini.fail.discard("set_target")
    calls = len(mini.log)
    scheduler = IdleMoves(robot, rng=random.Random(1))
    for step in range(400):                                                        # 400 quiet seconds of ticks
        scheduler.tick(1000.0 + step, True)
    time.sleep(0.05)
    assert len(mini.log) == calls and scheduler.played == []                       # no motion by itself


@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_backend_error_in_the_daemons_status_stops_idle_movements(quick, monkeypatch, caplog):
    monkeypatch.setattr(gestures, "READY_CHECK_SECONDS", 0.02)
    monkeypatch.setitem(gestures.IDLE_SECONDS, "breath", 3.0)
    mini = StatusMini()
    robot = awake(mini)
    mini.backend_error = MOTOR_ERROR
    assert robot.idle_move("breath") is False
    assert caplog.text.count("idle moves off until the robot wakes again") == 1
    mini.backend_error = None
    assert robot.idle_move("breath") is False                                      # latched until the next wake
    robot.wake()
    robot.hold_head()
    assert robot.idle_move("breath") is True
    assert wait_for(lambda: len(mini.targets()) >= 3)
    mini.backend_error = MOTOR_ERROR                                               # mid-movement
    assert wait_for(lambda: not robot._gestures.moving, timeout=1.0)
    count = len(mini.targets())
    time.sleep(0.1)
    assert len(mini.targets()) == count and robot.idle_move("breath") is False


def test_without_the_motor_fault_check_a_backend_error_never_stops_idle_movements(quick, monkeypatch, caplog):
    """8 Dec 2026 (media.MOTOR_FAULT_CHECK off; the test above keeps the check itself): the daemon's backend error is
    logged once and idle movements start and go on."""
    monkeypatch.setattr(gestures, "READY_CHECK_SECONDS", 0.02)
    monkeypatch.setitem(gestures.IDLE_SECONDS, "breath", 3.0)
    mini = StatusMini()
    robot = awake(mini)
    mini.backend_error = MOTOR_ERROR
    assert robot.idle_move("breath") is True
    assert wait_for(lambda: len(mini.targets()) >= 3)
    count = len(mini.targets())
    time.sleep(0.1)                                                                # several of the stream's checks
    assert robot._gestures.moving and len(mini.targets()) > count
    assert caplog.text.count("the motor fault check is off") == 1
    robot._gestures.halt()


def test_the_video_file_robot_logs_idle_movements():
    video = media.VideoFileRobot.__new__(media.VideoFileRobot)
    video.actions = []
    assert video.idle_move("tilt", -1) is True
    video.calm_idle()
    assert video.actions == [("idle_move", "tilt", -1), ("calm_idle",)]


# ── the rhythm (bridge/idle.py) ──────────────────────────────────────────

class Recorder:
    """The robot facade's idle calls: idle_move answers `answer` (a list is consumed in order, then True)."""

    def __init__(self, answer=True):
        self.answer, self.moves, self.calms = answer, [], 0

    def idle_move(self, variant, side=1):
        self.moves.append((variant, side))
        if isinstance(self.answer, list):
            return self.answer.pop(0) if self.answer else True
        return self.answer

    def calm_idle(self):
        self.calms += 1


def quiet_for(scheduler, seconds, start=1000.0, step=0.2):
    for tick in range(int(seconds / step)):
        scheduler.tick(start + tick * step, True)


def test_the_rhythm_is_calm_irregular_and_never_the_same_twice_in_a_row():
    robot = Recorder()
    scheduler = IdleMoves(robot, rng=random.Random(7))
    quiet_for(scheduler, 1800)
    played = scheduler.played
    assert 1800 / (40 + 5) <= len(played) <= 1800 / 15
    assert GAP_SECONDS[0] <= played[0][0] - 1000.0 <= GAP_SECONDS[1] + 0.2
    gaps = []
    for (t0, v0, _), (t1, v1, _) in zip(played, played[1:]):
        assert v1 != v0                                                            # never twice in a row
        gaps.append(t1 - (t0 + IDLE_SECONDS[v0]))
    assert all(GAP_SECONDS[0] <= gap <= GAP_SECONDS[1] + 0.2 for gap in gaps)
    assert len({round(gap) for gap in gaps}) >= 10                                 # irregular
    assert {variant for _, variant, _ in played} == set(IDLES) and {side for *_, side in played} == {-1, 1}
    again = IdleMoves(Recorder(), rng=random.Random(7))
    quiet_for(again, 1800)
    assert again.played == played                                                  # deterministic with its rng


def test_a_refused_movement_is_asked_for_again_a_few_seconds_later():
    robot = Recorder(answer=[False, False])
    scheduler = IdleMoves(robot, rng=random.Random(2))
    quiet_for(scheduler, 120)
    asked = [(variant, side) for variant, side in robot.moves]
    assert len(asked) >= 3 and scheduler.played and scheduler.played[0][1] == asked[2][0]
    first = scheduler.played[0][0]
    assert first - 1000.0 >= GAP_SECONDS[0] + 2 * RETRY_SECONDS - 0.2


def test_the_end_of_the_quiet_fades_a_movement_and_starts_the_count_afresh():
    robot = Recorder()
    scheduler = IdleMoves(robot, rng=random.Random(5))
    now = 1000.0
    while not scheduler.played:
        now += 0.2
        scheduler.tick(now, True)
    scheduler.tick(now + 0.4, False)                                               # the patient speaks
    assert robot.calms == 1
    scheduler.tick(now + 30.0, False)
    assert robot.calms == 1                                                        # nothing under way any more
    count = len(scheduler.played)
    quiet_for(scheduler, GAP_SECONDS[0] - 0.2, start=now + 31.0)
    assert len(scheduler.played) == count                                          # a full gap first


def test_switched_off_or_without_the_robots_idle_calls_nothing_is_asked():
    robot = Recorder()
    quiet_for(IdleMoves(robot, enabled=False, rng=random.Random(1)), 300)
    assert robot.moves == []
    plain = IdleMoves(FakeRobot(), rng=random.Random(1))
    assert plain.enabled is False and plain.tick(1000.0, True) is None


def test_a_failing_robot_call_is_logged_once_and_counts_as_a_refusal(caplog):
    class Broken(Recorder):
        def idle_move(self, variant, side=1):
            raise ConnectionError("daemon gone")

    scheduler = IdleMoves(Broken(), rng=random.Random(1))
    quiet_for(scheduler, 300)
    assert scheduler.played == [] and caplog.text.count("idle moves: the robot's idle_move failed") == 1


# ── the session: only awake, at rest, in a chat or the wait for family ───

class IdleRobot(FakeRobot):
    """FakeRobot with the facade's idle calls, recorded in `calls` too."""

    def __init__(self):
        super().__init__()
        self.idles = []

    def idle_move(self, variant, side=1):
        self.idles.append(variant)
        self.calls.append(f"idle:{variant}")
        return True

    def calm_idle(self):
        self.calls.append("calm_idle")


def run(h, seconds, step=0.5):
    for _ in range(int(seconds / step)):
        h.tick(step)


def test_a_quiet_companion_chat_gets_idle_movements_and_talk_stops_them():
    h = chatting(robot=IdleRobot(), idle_rng=random.Random(3))
    assert h.slot.state == "CHECKIN" and h.slot.chat_id
    spoke = h.clock.t
    run(h, IDLE_AFTER_VOICE_SECONDS + GAP_SECONDS[0] - 1)
    assert h.robot.idles == []                                                     # never right after Reachy spoke
    run(h, h.slot.chat_rest_seconds / 2)
    assert len(h.robot.idles) >= 2 and h.clock.t - spoke > h.slot.chat_rest_seconds / 2
    count = len(h.robot.idles)
    while len(h.robot.idles) == count:                                             # a movement has just begun
        h.tick(0.5)
        assert h.slot.state == "CHECKIN" and h.clock.t - spoke < h.slot.chat_rest_seconds
    h.see(identity_status="verified")                                             # this is the patient speaking
    h.voice.speaking = True                                                        # the patient begins to speak
    h.tick(0.2)
    assert h.robot.calls[-1] == "calm_idle"
    count = len(h.robot.idles)
    run(h, 60)
    assert len(h.robot.idles) == count                                             # none while they speak
    h.voice.speaking = False
    h.voice.speak("我早上去散步了")
    h.tick(0.5)                                                                    # Reachy answers
    answered = h.clock.t
    run(h, IDLE_AFTER_VOICE_SECONDS + GAP_SECONDS[0] - 1)
    assert len(h.robot.idles) == count and h.clock.t - answered < IDLE_AFTER_VOICE_SECONDS + GAP_SECONDS[0]
    run(h, 60)
    assert len(h.robot.idles) > count


def test_the_text_chat_is_not_at_rest_while_the_listener_hears_the_patient_or_holds_their_words():
    h = chatting(robot=IdleRobot(), idle_rng=random.Random(3))
    run(h, 30)
    assert h.slot._chat_at_rest(None, None) is True
    h.voice.speaking = True                                                        # heard right now (no tick yet)
    assert h.slot._chat_at_rest(None, None) is False
    h.voice.speaking = False
    h.voice.pause = h.clock.t - 60                                                 # words held, still decoding
    assert h.slot._chat_at_rest(None, None) is False
    h.voice.pause = None
    h.slot.gesture_mode = "think"
    assert h.slot._chat_at_rest(None, None) is False
    h.slot.gesture_mode = None
    assert h.slot._chat_at_rest(None, None) is True


@pytest.mark.parametrize("switches", [{"gestures": False}, {"idle_moves": False}])
def test_the_switches_turn_idle_movements_off(switches):
    h = chatting(robot=IdleRobot(), idle_rng=random.Random(3), **switches)
    assert h.slot.idle.enabled is False
    run(h, h.slot.chat_rest_seconds / 2)
    assert h.robot.idles == [] and h.slot.state == "CHECKIN"


def test_none_while_waking_searching_prompting_or_watching_a_dose():
    h = Harness(make_task([dose(1)], microphone=True, checkin=False), robot=IdleRobot(), voice=True,
                idle_rng=random.Random(4))
    h.to_state("SEARCHING")
    run(h, 3, step=1.0)                                                            # within the fifteen-second search
    assert h.slot.state == "SEARCHING"
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.verify_and_prompt()
    run(h, 80, step=1.0)                                                           # watched, nothing happens
    assert h.slot.state == "WATCHING"
    assert h.robot.idles == [] and "calm_idle" not in h.robot.calls


def test_idle_movements_while_waiting_for_familys_answer_and_none_after_it():
    h = waiting(robot=IdleRobot(), idle_rng=random.Random(6))
    assert h.slot.state == "AWAIT_FAMILY"
    run(h, 110, step=1.0)
    assert h.slot.state == "AWAIT_FAMILY" and len(h.robot.idles) >= 2
    run(h, 30, step=1.0)                                                           # no answer: the line, then rest
    assert h.slot.done and "sleep" in h.robot.calls
    count = len(h.robot.idles)
    run(h, 60, step=1.0)
    assert len(h.robot.idles) == count


class RestingChat(FakeLiveChat):
    """FakeLiveChat whose at_rest() is `rest`, moving the fake clock on a second per look (the session's loop)."""

    def __init__(self, harness_clock, rest=True, **kwargs):
        super().__init__(block=True, **kwargs)
        self.clock, self.rest, self.settles = harness_clock, rest, []
        self.robot = None

    def at_rest(self, settle):
        self.settles.append(settle)
        self.clock.t += 1.0
        if self.robot is not None and len(self.robot.idles) >= 2 or len(self.settles) >= 200:
            self.stop("goodbye")
        return self.rest


@pytest.mark.parametrize("rest", [True, False])
def test_a_live_chat_gets_idle_movements_only_when_it_says_it_is_at_rest(rest, monkeypatch):
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: Path("stt"))
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.001)
    robot = IdleRobot()
    holder = {}

    def factory(app, robot_, speaker, models_dir):
        holder["chat"].robot = robot
        return holder["chat"]

    h = Harness(live_task(reason="checkin"), robot=robot, voice=True, speaker=True, live_chat=factory,
                idle_rng=random.Random(8))
    holder["chat"] = RestingChat(h.clock, rest=rest)
    h.find_patient()
    h.tick()
    chat = holder["chat"]
    assert chat.runs and set(chat.settles) == {IDLE_AFTER_VOICE_SECONDS}
    assert (len(robot.idles) >= 2) is rest


def test_a_live_chat_asked_to_end_gets_no_idle_movement(monkeypatch):
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: Path("stt"))
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.001)
    robot = IdleRobot()
    chat = RestingChat(None)
    h = Harness(live_task(reason="checkin"), robot=robot, voice=True, speaker=True,
                live_chat=lambda *args: chat, idle_rng=random.Random(8))
    chat.clock = h.clock
    h.find_patient()
    h.slot.medicine_due()                                                         # the medicine ending is asked for
    h.tick()
    assert ("medicine" in [reason for reason, _ in chat.stops]) and robot.idles == []


# ── the live chat's own judgement ────────────────────────────────────────

def resting_live_chat():
    now = [100.0]
    chat = LiveChat(None, FakeRobot(), None, clock=lambda: now[0],
                    speech_start=types.SimpleNamespace(speaking=False))
    chat._ready = True
    return chat, now


def test_the_live_chat_is_at_rest_only_when_nobody_speaks_and_nothing_moves():
    chat, now = resting_live_chat()
    assert chat.at_rest(5.0) is True
    changes = [
        lambda c: setattr(c, "gestures", False), lambda c: setattr(c, "_ready", False),
        lambda c: setattr(c, "closing", True), lambda c: setattr(c, "_stop_reason", "goodbye"),
        lambda c: setattr(c, "_playing", True), lambda c: setattr(c, "_saying", 1),
        lambda c: setattr(c, "_say_tail", 3), lambda c: c.player.add_live(b"\x10\x00" * 320, now[0]),
        lambda c: setattr(c, "_footed", True), lambda c: setattr(c, "speech_start", None),
        lambda c: setattr(c, "speech_start", types.SimpleNamespace(speaking=True)),
        lambda c: setattr(c, "_sound_at", now[0] - 1.0), lambda c: setattr(c, "last_voice_at", now[0] - 4.9),
        lambda c: setattr(c, "last_speech_at", now[0] - 2.0),
        lambda c: setattr(c, "hardware", types.SimpleNamespace(pending_motion_jobs=1)),
    ]
    for change in changes:
        chat, now = resting_live_chat()
        change(chat)
        assert chat.at_rest(5.0) is False, change
    chat, now = resting_live_chat()
    chat._sound_at, chat.last_voice_at, chat.last_speech_at = 90.0, 94.0, 93.0
    chat.hardware = types.SimpleNamespace(pending_motion_jobs=0)
    assert chat.at_rest(5.0) is True                                               # all of it 5 s ago or more


# ── the settings switch ──────────────────────────────────────────────────

def test_the_idle_moves_switch_is_on_until_switched_off_and_is_kept(tmp_path):
    from medcare_reachy.settings_store import SettingsError, SettingsStore, public_view

    store = SettingsStore(tmp_path / "settings.json")
    assert store.load()["idle_moves"] is True
    good = {"app_url": "http://192.168.1.20:8001", "device_token": "rdv1.secret"}
    assert store.save(good)["idle_moves"] is True
    assert store.save({"idle_moves": False})["idle_moves"] is False
    assert SettingsStore(tmp_path / "settings.json").load()["idle_moves"] is False   # kept in the file
    assert public_view(store.load())["idle_moves"] is False
    assert store.save({"checkin_gestures": False})["idle_moves"] is False          # other saves keep it
    with pytest.raises(SettingsError):
        store.save({"idle_moves": "no"})


def test_the_settings_page_shows_and_sends_the_switch():
    static = Path(__file__).resolve().parents[2] / "static"
    assert '<input name="idle_moves" type="checkbox" checked>' in (static / "index.html").read_text("utf-8")
    script = (static / "main.js").read_text("utf-8")
    assert "form.idle_moves.checked = config.idle_moves !== false;" in script
    assert "idle_moves: form.idle_moves.checked," in script
    from medcare_reachy.web import ConfigUpdate

    assert ConfigUpdate(idle_moves=False).model_dump()["idle_moves"] is False


def test_the_runner_hands_the_switch_to_every_slot(monkeypatch):
    from medcare_reachy.bridge import runner as runner_module

    made = []

    class Spy:
        def __init__(self, task, **kwargs):
            made.append(kwargs)
            self.done, self.result = True, "completed"

    monkeypatch.setattr(runner_module, "SlotSession", Spy)
    for value in (True, False):
        runner = runner_module.Runner(app=None, robot=None, clips=None, stream=None, idle_moves=value)
        asyncio.run(runner.run_slot(make_task([dose(1)])))
    assert [kwargs["idle_moves"] for kwargs in made] == [True, False]
    clock = FakeClock()
    slot = SlotSession(make_task([dose(1)]), app=FakeApp(make_task([dose(1)]), clock), robot=IdleRobot(),
                       clips=FakeClips(), stream=FakeStream(), clock=clock)
    assert slot.idle.enabled is True
