"""Face following in a chat (0.18.5): the gesture stream's gaze (its limits, pace, composition, faults), the robot
facade's gaze calls and refusals, ChatFollower's rules, the session's wiring (CHECKIN only, its holds and its ends),
the settings switch, and the sibling fixes that stop motion after a motor error."""

import ast
import asyncio
import logging
import math
import time
import types
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import gestures, media, moves
from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.follow import (
    CHAT_DEADBAND_DEG, CHAT_GAZE_LIMITS, CHAT_LOST_HOLD_SECONDS, CHAT_SETTLE_SECONDS, ChatFollower)
from medcare_reachy.bridge.gestures import (
    AFFECT_FADE_SECONDS, CONCERN_ROLL, GAZE_LIMITS, GAZE_MAX_ACCEL_DEG, GAZE_MAX_SPEED_DEG, LIMITS, MOVE_LIMITS,
    NO_GAZE, Gestures, Pose, gaze_step, with_gaze)
from medcare_reachy.bridge.live import LiveChat, LiveOutcome
from medcare_reachy.bridge.media import NEUTRAL_ANTENNAS, ReachyRobot, head_pose
from medcare_reachy.bridge.reachy_hardware import run_emote
from medcare_reachy.bridge.tests.fakes import FakeRobot, Harness, dose, make_task
from medcare_reachy.bridge.tests.test_gestures import Mini, awake, wait_for
from medcare_reachy.bridge.tests.test_session_checkin import chatting
from medcare_reachy.bridge.tests.test_session_intake import waiting
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat, live_task

MOTOR_ERROR = "Motor communication error! Check connections and power supply"
BOX = [0.6, 0.3, 0.2, 0.25]   # a face right of the image's centre, a little high: centre (0.7, 0.425)
GUEST = [0.1, 0.25, 0.2, 0.3]  # a visitor's face at the left (the server's look_box)
EPS = 1e-6


# ── the gaze layer of the gesture stream (fake clock) ────────────────────

class Clocked:
    """A gesture stream on a fake clock: every pause between targets moves it on, and cues run at their time."""

    def __init__(self, cues=(), **kwargs):
        self.t, self.cues, self.sent = 0.0, list(cues), []
        self.stream = Gestures(self.send, clock=lambda: self.t, sleep=self.sleep, **kwargs)
        self.stream.placed()

    def send(self, pose):
        self.sent.append((self.t, pose))

    def sleep(self, seconds):
        self.t += seconds
        while self.cues and self.cues[0][0] <= self.t:
            self.cues.pop(0)[1](self.stream)

    def last(self):
        return self.sent[-1][1] if self.sent else None


def turn_rates(sent):
    """The head's angular speed (yaw and pitch together, °/s) between targets, and its change per second."""
    speeds = [(t1, math.hypot(b.yaw - a.yaw, b.pitch - a.pitch) / (t1 - t0),
               ((b.yaw - a.yaw) / (t1 - t0), (b.pitch - a.pitch) / (t1 - t0)))
              for (t0, a), (t1, b) in zip(sent, sent[1:]) if t1 > t0]
    accels = [math.hypot(v1[0] - v0[0], v1[1] - v0[1]) / (t1 - t0)
              for (t0, _, v0), (t1, _, v1) in zip(speeds, speeds[1:])]
    return [speed for _, speed, _ in speeds], accels


def test_a_gaze_step_keeps_to_the_speed_and_acceleration_caps_and_stops_on_the_aim():
    for goal, dt in (((20.0, 0.0), 0.04), ((25.0, 12.0), 0.02), ((0.3, 0.0), 0.04), ((-25.0, -10.0), 0.1)):
        shown, speed, track = NO_GAZE, NO_GAZE, [NO_GAZE]
        for _ in range(400):
            shown, speed = gaze_step(shown, speed, goal, dt)
            track.append(shown)
        assert track[-1] == goal and speed == NO_GAZE                                   # there, and still
        speeds = [((b[0] - a[0]) / dt, (b[1] - a[1]) / dt) for a, b in zip(track, track[1:])]
        assert max(math.hypot(*v) for v in speeds) <= GAZE_MAX_SPEED_DEG + EPS
        assert max(math.hypot(v1[0] - v0[0], v1[1] - v0[1]) / dt
                   for v0, v1 in zip(speeds, speeds[1:])) <= GAZE_MAX_ACCEL_DEG + EPS
        assert all(abs(y) <= abs(goal[0]) + EPS and abs(p) <= abs(goal[1]) + EPS for y, p in track)   # never past it
    assert gaze_step((5.0, 1.0), NO_GAZE, (9.0, 1.0), 0.0) == ((5.0, 1.0), NO_GAZE)     # no time: no move
    shown, speed = gaze_step((5.0, 0.0), NO_GAZE, (9.0, 0.0), 5.0)                      # a target very late
    assert shown[0] - 5.0 <= GAZE_MAX_ACCEL_DEG * 0.1 * 0.1 + EPS                       # moves 0.1 s's worth


def test_the_gaze_turns_gently_from_the_front_and_the_stream_ends_back_there():
    script = Clocked([(3.0, lambda stream: stream.clear_gaze())])
    assert script.stream.set_gaze(20.0, 8.0) is True
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    sent = script.sent
    assert sent[0] == (0.0, Pose())                                                     # from the gaze shown: the front
    there = [t for t, pose in sent if (pose.yaw, pose.pitch) == (20.0, 8.0)]
    assert there and there[0] < 3.0
    assert sent[-1][1] == Pose()                                                        # back at the front, then ends
    speeds, accels = turn_rates(sent)
    assert max(speeds) <= GAZE_MAX_SPEED_DEG + EPS and max(speeds) > GAZE_MAX_SPEED_DEG - 0.5
    assert max(accels) <= GAZE_MAX_ACCEL_DEG + EPS
    for _, pose in sent:                                                                # the head's yaw and pitch only
        assert pose.body_yaw == pose.roll == pose.x == pose.y == pose.z == 0.0
        assert pose.right == pose.left == 0.0


def test_the_gaze_asked_for_is_clamped_to_its_limits():
    script = Clocked([(4.0, lambda stream: stream.clear_gaze())])
    script.stream.set_gaze(60.0, -40.0)
    assert script.stream.gaze_goal == (GAZE_LIMITS["yaw"][1], GAZE_LIMITS["pitch"][0])
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert max(pose.yaw for _, pose in script.sent) == 25.0 and min(pose.pitch for _, pose in script.sent) == -10.0
    script = Clocked([(4.0, lambda stream: stream.clear_gaze())])
    script.stream.set_gaze(-60.0, 40.0)                                                 # right, and down
    assert script.stream.gaze_goal == (-25.0, 12.0)


def test_a_new_aim_while_turning_slows_first_and_never_jerks():
    script = Clocked([(0.8, lambda stream: stream.set_gaze(-15.0, -6.0)), (4.0, lambda stream: stream.clear_gaze())])
    script.stream.set_gaze(20.0, 5.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    speeds, accels = turn_rates(script.sent)
    assert max(speeds) <= GAZE_MAX_SPEED_DEG + EPS and max(accels) <= GAZE_MAX_ACCEL_DEG + EPS
    assert any((pose.yaw, pose.pitch) == (-15.0, -6.0) for _, pose in script.sent)


def test_speaking_postures_and_reactions_ride_on_the_gaze_within_the_absolute_limits():
    script = Clocked([(4.0, lambda stream: (stream.set(None), stream.set_affect(None))),
                      (6.0, lambda stream: stream.clear_gaze())])
    script.stream.set_gaze(18.0, 9.0)
    script.stream.set_affect("concern")                                                 # pitch +6 (down), roll +5
    script.stream.set("speak")
    assert wait_for(lambda: not script.stream.moving, timeout=8.0)
    held = [pose for t, pose in script.sent if 0.5 + AFFECT_FADE_SECONDS <= t < 4.0]   # gaze there, posture in
    assert held
    for pose in held:
        assert pose.yaw == pytest.approx(18.0)                                          # the gaze, unchanged
        assert pose.pitch == 12.0                                                       # 9 + ~6 clamped to 12 down
        assert pose.roll == pytest.approx(CONCERN_ROLL)                                 # the posture's tilt rides on it
    assert len({round(pose.right, 3) for pose in held}) > 5                             # the antennas speak
    for _, pose in script.sent:
        assert GAZE_LIMITS["yaw"][0] <= pose.yaw <= GAZE_LIMITS["yaw"][1]
        assert GAZE_LIMITS["pitch"][0] <= pose.pitch <= GAZE_LIMITS["pitch"][1]
    # thinking's sway turns the head 4° each way: at the yaw limit it is clamped, never past it
    script = Clocked([(8.0, lambda stream: (stream.set(None), stream.clear_gaze()))])
    script.stream.set_gaze(25.0, 0.0)
    script.stream.set("think")
    assert wait_for(lambda: not script.stream.moving, timeout=8.0)
    assert max(pose.yaw for _, pose in script.sent) == 25.0
    assert max(abs(pose.body_yaw) for _, pose in script.sent) <= LIMITS["body_yaw"]    # the body: as before


def test_without_a_gaze_nothing_changes():
    for limits in (LIMITS, MOVE_LIMITS):
        corner = Pose(*(limits[name] * sign for name, sign in zip(Pose._fields, (1, -1, 1, -1, 1, -1, 1, -1, 1))))
        assert with_gaze(corner, NO_GAZE) == corner


def test_no_idle_movement_while_the_face_is_followed():
    script = Clocked([(3.0, lambda stream: stream.clear_gaze())])
    script.stream.set_gaze(10.0, 0.0)
    assert script.stream.idle_move("tilt") is False
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert script.stream.idle_move("tilt") is True                                      # back at the front: allowed
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)


def test_halt_keeps_the_gaze_asked_for_and_placed_turns_back_to_it_from_the_front():
    script = Clocked([(2.0, lambda stream: stream.halt())])
    script.stream.set_gaze(10.0, 4.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert script.last() == Pose(pitch=4.0, yaw=10.0) and script.stream.gaze_goal == (10.0, 4.0)
    count = len(script.sent)
    assert script.stream.set_gaze(10.0, 4.0) is True                                    # while a goto has the head:
    time.sleep(0.05)
    assert len(script.sent) == count                                                    # nothing moves
    script.cues = [(script.t + 3.0, lambda stream: stream.clear_gaze())]
    script.stream.placed()                                                              # a goto put it at the front
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    after = script.sent[count:]
    assert after[0][1] == Pose()                                                        # from the front, no jump
    assert any(pose == Pose(pitch=4.0, yaw=10.0) for _, pose in after)                  # and back to the face
    speeds, accels = turn_rates(after)
    assert max(speeds) <= GAZE_MAX_SPEED_DEG + EPS and max(accels) <= GAZE_MAX_ACCEL_DEG + EPS


def test_where_a_stream_starts_is_measured_against_the_gaze_shown():
    asked = []
    stream = Gestures(lambda pose: None, start_from=lambda *base: asked.append(base) or Pose())
    assert stream._origin(Pose()) == Pose() and asked == [()]                           # at the front: as before
    assert stream._origin(Pose(pitch=-3.0, yaw=20.0)) == Pose() and asked[-1] == (Pose(pitch=-3.0, yaw=20.0),)


@pytest.mark.parametrize("measured,base,start", [
    ((20.0, 0.0), (20.0, 0.0), "base"),            # where the gaze put it: from the gaze itself
    ((23.0, 1.0), (20.0, 0.0), "base"),            # within NEUTRAL_TOLERANCE of it
    ((28.0, 0.0), (20.0, 0.0), "measured"),        # a little further: eased back to the gaze, never to the front
    ((20.0, 0.0), None, None),                     # 20° off the front without a gaze: no stream, as before
    ((0.0, 0.0), (20.0, 0.0), None),               # 20° from the gaze: no stream
])
def test_the_robots_start_pose_relative_to_the_gaze(measured, base, start, caplog):
    caplog.set_level("INFO")
    mini = Mini()
    mini.head = head_pose(*measured)
    robot = ReachyRobot.attach(mini)
    pose = robot._start_pose(None if base is None else Pose(pitch=base[1], yaw=base[0]))
    assert "gesture from the pose measured" in caplog.text
    if start == "base":
        assert pose == Pose()
    elif start is None:
        assert pose is None
    else:   # the first target (the gaze plus these offsets) is the pose measured
        assert pose.yaw == pytest.approx(measured[0] - base[0]) and pose.pitch == pytest.approx(measured[1] - base[1])
        first = Pose(*(a + b for a, b in zip(with_gaze(Pose(), base), pose)))   # the gaze, then the easing back
        robot._send_gesture(first)
        assert np.allclose(mini.targets()[-1]["head"], mini.head, atol=1e-9)


@pytest.mark.parametrize("fault", ["reported", "unknown"])
def test_a_motor_fault_while_following_ends_the_stream_and_nothing_retries(fault, caplog):
    faulty = [False]

    def check():
        if faulty[0] and fault == "unknown":
            raise ConnectionError("no status")
        return faulty[0]

    script = Clocked([(1.5, lambda stream: faulty.__setitem__(0, True))], fault=check)
    script.stream.set_gaze(15.0, 0.0)
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent[-1][0] <= 2.0 + EPS                                              # the check every second
    assert caplog.text.count("[FOLLOW] off until the robot wakes again: the robot reports a motor fault") == 1
    assert script.stream.gaze_off and script.stream.gaze_goal == NO_GAZE
    count = len(script.sent)
    assert script.stream.set_gaze(5.0, 0.0) is False                                    # refused until a wake
    script.stream.placed()                                                              # nothing turns back by itself
    time.sleep(0.05)
    assert len(script.sent) == count and not script.stream.moving
    script.stream.allow_gaze()                                                          # the robot woke up
    faulty[0] = False
    script.cues = [(script.t + 2.0, lambda stream: stream.clear_gaze())]
    assert script.stream.set_gaze(5.0, 0.0) is True
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)


@pytest.mark.parametrize("motors", ["off", "unknown"])
def test_motors_not_known_to_be_on_end_following(motors, caplog):
    on = [True]

    def enabled():
        if not on[0] and motors == "unknown":
            raise ConnectionError("no status")
        return on[0]

    script = Clocked([(1.2, lambda stream: on.__setitem__(0, False))], motors_enabled=enabled)
    script.stream.set_gaze(12.0, 0.0)
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent[-1][0] <= 2.0 + EPS
    assert "the robot's motors are not known to be on" in caplog.text and script.stream.gaze_off


def test_the_sag_check_is_off_and_a_head_off_its_target_never_ends_following(caplog):
    """7 Dec 2026, the user removed the sag check: with check-in gestures on it tripped on 小慈's own moves in every chat
    (9.1-13.4° from the target) and then refused every motion, the sleep move included. A head measured far from its
    target goes on being followed and is never reported; a motor fault still ends following (the tests above)."""
    assert gestures.GAZE_SAG_CHECK is False
    sags = []
    script = Clocked([(4.0, lambda stream: stream.clear_gaze())], measure=lambda: (0.0, 0.0), on_sag=sags.append)
    script.stream.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert script.stream.gaze_off is None and script.sent[-1][1] == Pose() and sags == []
    assert "limp, blocked or held" not in caplog.text


# The sag check itself, as it was until 7 Dec 2026 (GAZE_SAG_CHECK True brings it back)
def test_a_sagging_head_ends_following_after_two_checks_and_a_steady_offset_does_not(caplog, monkeypatch):
    monkeypatch.setattr(gestures, "GAZE_SAG_CHECK", True)
    script = Clocked(measure=lambda: (0.0, 0.0))                                        # the head stays at the front
    script.stream.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert 1.9 <= script.sent[-1][0] <= 2.0 + EPS                                       # checks at 1 s and 2 s
    assert "at 2 checks in a row (limp, blocked or held)" in caplog.text and script.stream.gaze_off
    # The robot's steady ~4.8° below the target, and one check that found it off: following goes on
    holder = {}
    offs = iter([0.0, 9.0] + [4.8] * 100)

    def measured():
        pose = holder["script"].last()
        off = next(offs)
        return pose.yaw - off, pose.pitch + off
    holder["script"] = script = Clocked([(5.0, lambda stream: stream.clear_gaze())], measure=measured)
    script.stream.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert script.stream.gaze_off is None and script.sent[-1][1] == Pose()               # it went on, then home


def test_only_sagged_checks_in_a_row_end_following_and_only_a_sag_is_reported_as_a_fault(caplog, monkeypatch):
    monkeypatch.setattr(gestures, "GAZE_SAG_CHECK", True)
    holder, sags = {}, []
    offs = iter([9.0, 0.0] * 4 + [0.0] * 100)                                           # over the limit, every other check

    def measured():
        pose = holder["script"].last()
        return pose.yaw - next(offs), pose.pitch
    holder["script"] = script = Clocked([(7.0, lambda stream: stream.clear_gaze())], measure=measured,
                                        on_sag=sags.append)
    script.stream.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert script.stream.gaze_off is None and script.sent[-1][1] == Pose() and sags == []
    script = Clocked(measure=lambda: (0.0, 0.0), on_sag=sags.append)                    # a sag: reported once
    script.stream.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert len(sags) == 1 and "(limp, blocked or held)" in sags[0]
    on = [True]
    script = Clocked([(1.2, lambda stream: on.__setitem__(0, False))], motors_enabled=lambda: on[0],
                     measure=lambda: (0.0, 0.0), on_sag=sags.append)                    # motors off: not reported
    script.stream.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not script.stream.moving, timeout=5.0)
    assert script.stream.gaze_off and len(sags) == 1


def test_the_users_numbers_for_the_following():
    """The user's limits of 16 Nov 2026, as literals: a later tuning edit must change this test too. 10° up again
    from 0.18.8: 0.18.7's 25° up made the head lag 8.4° at 20° up and trip the sag latch (17 Nov 2026 00:02:37)."""
    from medcare_reachy.bridge import follow
    assert gestures.GAZE_MAX_SPEED_DEG == 15.0 and gestures.GAZE_MAX_ACCEL_DEG == 45.0
    assert gestures.GAZE_LIMITS == {"yaw": (-25.0, 25.0), "pitch": (-10.0, 12.0)}
    # 0.18.38 (5 Dec 2026): the chat's own gaze looks up at most 5°, as the medicine visit's: at 10° up the head sagged
    # in two chats and the latch refused the sleep move, so the robot stayed standing after them
    assert follow.CHAT_GAZE_LIMITS == {"yaw": (-25.0, 25.0), "pitch": (-5.0, 12.0)} == follow.MEDICINE_GAZE_LIMITS
    assert follow.CHAT_DEADBAND_DEG == 4.0 and follow.CHAT_CONFIRM_BOXES == 2
    assert follow.CHAT_SETTLE_SECONDS == 0.8 and follow.CHAT_LOST_HOLD_SECONDS == 5.0
    assert 0.1 <= session_module.CHAT_FOLLOW_POLL_SECONDS <= 0.2
    assert gestures.GAZE_SAG_DEG == 8.0 and gestures.GAZE_SAG_CHECKS == 2
    assert gestures.GAZE_SAG_CHECK is False                                             # the user's choice, 7 Dec 2026


def test_a_gaze_that_is_not_a_number_is_refused(caplog):
    script = Clocked()
    assert script.stream.set_gaze(math.nan, 0.0) is False and script.stream.set_gaze(0.0, -math.inf) is False
    assert script.stream.gaze_goal == NO_GAZE and not script.stream.moving and script.sent == []
    assert "is not a direction" in caplog.text


def test_a_failing_target_while_following_latches_the_gaze_off(caplog):
    def send(pose):
        if pose.yaw > 3.0:
            raise ConnectionError("Lost connection with the server.")
    stream = Gestures(send, sleep=lambda seconds: time.sleep(0.005))
    stream.placed()
    stream.set_gaze(10.0, 0.0)
    assert wait_for(lambda: not stream.moving)
    assert stream.gaze_off and "[FOLLOW] off until the robot wakes again: a target failed" in caplog.text


def test_stop_gaze_ends_the_stream_at_once_without_a_target_more(caplog):
    script = Clocked([(1.0, lambda stream: stream.stop_gaze("a motor fault (test)"))])
    script.stream.set_gaze(15.0, 0.0)
    assert wait_for(lambda: not script.stream.moving)
    assert script.sent[-1][0] <= 1.0 + EPS and script.sent[-1][1].yaw > 0                # left where it was
    assert caplog.text.count("[FOLLOW] off until the robot wakes again: a motor fault (test)") == 1
    assert script.stream.set_gaze(5.0, 0.0) is False


# ── the robot facade ─────────────────────────────────────────────────────

class GazeMini(Mini):
    """Mini whose head follows the targets and gotos sent (as the servos do; `follow` False: it stays put), with a
    calibrated camera (look_at_image answers `answer`) and a daemon status with a backend error and the control
    loop's error count."""

    def __init__(self, motors="enabled", follow=True):
        super().__init__(motors=motors)
        self.follow, self.error, self.loop_errors, self.status_ok = follow, None, 0, True
        self.looked = []
        self.answer = head_pose(12.0, -5.0)
        self.media = types.SimpleNamespace(camera=types.SimpleNamespace(resolution=(1280, 720)))
        self.fail = set()
        self.client = types.SimpleNamespace(get_status=self._status)

    def _status(self, wait=True):
        if not self.status_ok:
            return None
        return types.SimpleNamespace(backend_status=types.SimpleNamespace(
            motor_control_mode=types.SimpleNamespace(value=self.motors), error=self.error,
            control_loop_stats={"nb_error": self.loop_errors, "mean_control_loop_frequency": 50.0}))

    def set_target(self, **kwargs):
        if "set_target" in self.fail:
            raise RuntimeError(MOTOR_ERROR)
        super().set_target(**kwargs)
        if self.follow and kwargs.get("head") is not None:
            self.head = np.array(kwargs["head"])

    def goto_target(self, **kwargs):
        if "goto_target" in self.fail:
            raise RuntimeError(MOTOR_ERROR)
        super().goto_target(**kwargs)
        if self.follow and kwargs.get("head") is not None:
            self.head = np.array(kwargs["head"])

    def look_at_image(self, u, v, duration=1.0, perform_movement=True):
        self.looked.append((u, v, perform_movement))
        if perform_movement:
            self.log.append(("look_at_image", {"u": u, "v": v, "duration": duration}))
        return self.answer


def gaze_of(target):
    yaw, pitch, roll = moves.head_angles(target["head"])
    return yaw, pitch, roll


@pytest.fixture
def quick_checks(monkeypatch):
    monkeypatch.setattr(gestures, "READY_CHECK_SECONDS", 0.02)


def test_the_robot_follows_with_targets_only_and_speaks_on_top(quick_checks):
    mini = GazeMini()
    robot = awake(mini)
    before = len(mini.log)
    assert robot.set_gaze(6.0, 3.0) is True
    assert wait_for(lambda: np.allclose(mini.head, head_pose(6.0, 3.0), atol=1e-6), timeout=3.0)
    robot.gesture("speak")                                                              # Reachy speaks: eye contact
    assert wait_for(lambda: len(mini.targets()) >= len(mini.log[:before]) + 60, timeout=3.0)
    robot.gesture(None)
    assert robot.release_gaze() is True                                                 # back to the front, gently
    assert wait_for(lambda: not robot._gestures.moving, timeout=3.0)
    calls = mini.log[before:]
    assert {name for name, _ in calls} == {"set_target"}                                # never a goto, never a halt
    for _, kwargs in calls:
        yaw, pitch, roll = gaze_of(kwargs)
        assert -25.0 - EPS <= yaw <= 6.0 + EPS and -EPS <= pitch <= 3.0 + EPS and abs(roll) < EPS
        assert kwargs["body_yaw"] == 0.0 and np.allclose(kwargs["head"][:3, 3], 0.0)   # no body turn, no shift
    speaking = [kwargs for _, kwargs in calls if np.allclose(gaze_of(kwargs)[:2], (6.0, 3.0), atol=1e-6)]
    antennas = {tuple(np.round(kwargs["antennas"], 4)) for kwargs in speaking}
    assert len(antennas) > 5                                                            # the antennas moved meanwhile
    last = calls[-1][1]
    assert np.allclose(last["head"], np.eye(4)) and last["antennas"] == pytest.approx(list(NEUTRAL_ANTENNAS))


def test_the_gaze_is_refused_asleep_before_hold_head_and_while_a_move_has_the_head():
    mini = GazeMini()
    robot = ReachyRobot.attach(mini)
    assert robot.set_gaze(5.0, 0.0) is False                                            # asleep
    robot.wake()
    assert robot.set_gaze(5.0, 0.0) is False                                            # woken, not yet held
    robot.hold_head()
    robot._dancing = True
    assert robot.set_gaze(5.0, 0.0) is False                                            # a recorded move plays
    robot._dancing = False
    robot._gestures.halt()                                                              # an emote's goto
    assert robot.set_gaze(5.0, 0.0) is False
    assert robot._gestures.gaze_off is None                                             # none of these latches it
    assert mini.targets() == []
    assert ReachyRobot("localhost").set_gaze(5.0, 0.0) is False                         # no connection
    assert ReachyRobot("localhost").release_gaze() is False


@pytest.mark.parametrize("trouble", ["disabled", "gravity_compensation", "unknown", "fault", "backend", "count"])
@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_fault_or_motors_not_on_refuse_the_gaze_until_the_next_wake(trouble, caplog):
    caplog.set_level(logging.INFO)
    mini = GazeMini()
    robot = awake(mini)
    if trouble in ("disabled", "gravity_compensation"):
        mini.motors = trouble
    elif trouble == "unknown":
        mini.status_ok = False
    elif trouble == "fault":
        robot._note_fault("the robot's goto failed", RuntimeError(MOTOR_ERROR))
    elif trouble == "backend":
        mini.error = MOTOR_ERROR
    else:
        mini.loop_errors = 3                                                            # transient comm errors
    assert robot.set_gaze(5.0, 0.0) is False
    assert robot._gestures.gaze_off is not None and "[FOLLOW] gaze refused" in caplog.text
    mini.motors, mini.status_ok, mini.error = "enabled", True, None
    assert robot.set_gaze(5.0, 0.0) is False                                            # latched: no retry
    assert mini.targets() == []
    mini.loop_errors = 0                                                                # a new stats period
    robot.wake()
    robot.hold_head()
    assert robot.set_gaze(5.0, 0.0) is True                                             # the wake allows it again
    robot._gestures.halt()


@pytest.mark.usefixtures("motor_fault_check_on")
def test_the_daemons_error_count_is_a_fault_only_when_it_rises_since_the_wake():
    mini = GazeMini()
    mini.loop_errors = 2                                                                # a period before the wake
    robot = awake(mini)
    assert robot._daemon_fault() is False
    mini.loop_errors = 0                                                                # a new period: new reference
    assert robot._daemon_fault() is False
    mini.loop_errors = 1
    assert robot._daemon_fault() is True and "motor communication errors" in robot._motion_fault
    plain = ReachyRobot.attach(Mini())                                                  # no such field: no fault
    assert plain._daemon_fault() is False


def test_motors_turned_off_mid_follow_end_the_stream_without_a_goto(quick_checks, caplog):
    mini = GazeMini()
    robot = awake(mini)
    robot.set_gaze(10.0, 0.0)
    assert wait_for(lambda: gaze_of(mini.targets()[-1])[0] > 3.0 if mini.targets() else False, timeout=3.0)
    mini.status_ok = False                                                              # unknown: off for the gaze
    assert wait_for(lambda: not robot._gestures.moving, timeout=2.0)
    names = mini.names()
    count = len(names)
    time.sleep(0.1)
    assert mini.names() == names and len(names) == count and "goto_target" not in names[-5:]
    assert "[FOLLOW] off until the robot wakes again: the robot's motors are not known to be on" in caplog.text
    mini.status_ok = True
    assert robot.set_gaze(10.0, 0.0) is False


def test_a_head_that_does_not_follow_its_targets_ends_following(quick_checks, caplog, monkeypatch):
    monkeypatch.setattr(gestures, "GAZE_SAG_CHECK", True)                               # as until 7 Dec 2026
    mini = GazeMini(follow=False)                                                       # limp, or held at the front
    robot = awake(mini)
    robot.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not robot._gestures.moving, timeout=4.0)
    sent = gaze_of(mini.targets()[-1])[0]
    assert 8.0 < sent < 20.0                                                            # stopped on the way
    assert "measured" in caplog.text and "(limp, blocked or held)" in caplog.text
    assert "goto_target" not in mini.names()[-3:]


def test_gaze_angles_asks_the_sdk_without_moving_and_reads_the_direction():
    mini = GazeMini()
    robot = awake(mini)
    before = len(mini.log)
    mini.answer = head_pose(12.0, -5.0)
    assert robot.gaze_angles(0.25, 0.75) == pytest.approx((12.0, -5.0))
    assert mini.looked[-1] == (160 + 240, 540, False)                                   # the 4:3 crop's pixel; no move
    robot.gaze_angles(1.0, 1.0)
    assert mini.looked[-1] == (1120, 719, False)                                        # strictly inside the image
    assert mini.log[before:] == []                                                      # nothing moved
    mini.media = None
    assert robot.gaze_angles(0.5, 0.5) is None                                          # no media
    assert ReachyRobot("localhost").gaze_angles(0.5, 0.5) is None


def _rotvec(axis, angle):
    """Rodrigues: what scipy's Rotation.from_rotvec(angle * axis).as_matrix() gives (look_at_world's rotation)."""
    k = np.array(axis, dtype=float) / np.linalg.norm(axis)
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew


def test_the_yaw_and_pitch_read_are_those_of_the_direction_the_sdk_pose_points():
    """reachy_mini 1.8.3 look_at_world turns [1, 0, 0] onto the target's direction about the axis perpendicular to
    both: a pose with a little roll for a diagonal target. Its yaw and pitch (moves.head_angles) are the direction's."""
    t_head_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)   # the SDK's camera axes in the head
    for x_n, y_n in ((0.3, 0.0), (-0.2, 0.15), (0.25, -0.2), (0.0, 0.3)):
        ray = t_head_cam @ np.array([x_n, y_n, 1.0])                              # the head at the front
        target = ray / np.linalg.norm(ray)
        axis = np.cross([1.0, 0.0, 0.0], target)
        pose = np.eye(4)
        pose[:3, :3] = _rotvec(axis, math.acos(target[0]))
        yaw, pitch, _ = moves.head_angles(pose)
        assert yaw == pytest.approx(math.degrees(math.atan2(target[1], target[0])))
        assert pitch == pytest.approx(math.degrees(-math.asin(target[2])))
        assert (yaw < 0) == (x_n > 0) and (pitch > 0) == (y_n > 0)                # right in the image: turn right (-)


def test_the_video_file_robot_logs_the_gaze():
    video = media.VideoFileRobot.__new__(media.VideoFileRobot)
    video.actions = []
    assert video.gaze_angles(0.75, 0.5) == (-15.0, 0.0)
    assert video.set_gaze(-15.0, 0.0) is True and video.release_gaze() is True and video.gaze_moving() is False
    assert video.actions == [("gaze", -15.0, 0.0), ("release_gaze",)]


# ── the sibling fixes: nothing moves the head again after a motor error ──

@pytest.mark.usefixtures("motor_fault_check_on")
def test_every_goto_is_refused_after_a_motor_fault_until_the_next_wake(caplog):
    mini = GazeMini()
    robot = awake(mini)
    robot._note_fault("the robot's goto failed", RuntimeError(MOTOR_ERROR))
    count = len(mini.log)
    robot.hold_head()
    robot.set_head(head_pose(10.0))
    robot.goto(head_pose(5.0), (10.0, -10.0), 0.4)
    robot.look_around(1)
    robot.look(10.0, 0.0)
    assert len(mini.log) == count                                                       # nothing moved
    assert caplog.text.count("no motion until the robot wakes again") == 1              # one WARNING per fault
    robot.gesture("speak")                                                              # never placed again
    time.sleep(0.05)
    assert len(mini.log) == count
    robot.wake()                                                                        # the recovery: allowed
    robot.hold_head()
    assert mini.names()[-1] == "goto_target" and robot._motion_fault is None


class OneMove:
    """A recorded move of 0.3 s that holds the head 10° to the left."""
    duration = 0.3

    def evaluate(self, t):
        return head_pose(10.0), [NEUTRAL_ANTENNAS[0], NEUTRAL_ANTENNAS[1]], 0.0


def with_library(robot):
    robot._libraries["emotion"] = types.SimpleNamespace(get=lambda name: OneMove())
    return robot


@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_recorded_move_that_fails_never_ends_with_hold_head_and_none_starts_after_a_fault(caplog):
    mini = GazeMini()
    robot = with_library(awake(mini))
    assert robot.play_move("emotion", "cheerful1", lambda: False) == "completed"
    assert mini.names()[-1] == "goto_target"                                            # healthy: back to the front
    gotos = mini.names().count("goto_target")
    mini.fail.add("set_target")
    with pytest.raises(RuntimeError):
        robot.play_move("emotion", "cheerful1", lambda: False)
    assert mini.names().count("goto_target") == gotos + 1                               # the move's start only:
    assert np.allclose(mini.head, head_pose(10.0))                                      # no hold_head after the error
    assert "ended on a motor fault: the head stays where it is" in caplog.text
    mini.fail.discard("set_target")
    count = len(mini.log)
    with pytest.raises(RuntimeError, match="motor_fault"):
        robot.play_move("emotion", "cheerful1", lambda: False)                          # the 00:43 retry: refused
    assert len(mini.log) == count


def test_an_emote_whose_goto_fails_never_ends_with_hold_head(caplog):
    class Failing(FakeRobot):
        def goto(self, pose, antennas_deg=(0.0, 0.0), duration=0.5):
            super().goto(pose, antennas_deg, duration)
            raise RuntimeError(MOTOR_ERROR)

    robot = Failing()
    with pytest.raises(RuntimeError):
        run_emote(robot, "applaud_cheer")
    assert robot.calls == ["goto:-32,32"] and "hold_head" not in robot.calls
    assert "no hold_head after a motor error" in caplog.text
    fine = FakeRobot()
    run_emote(fine, "curious_tilt")
    assert fine.calls[-1] == "hold_head"                                                # as before when it went well


def test_a_body_with_choreographies_of_its_own_plays_its_own():
    class Kebbi(FakeRobot):
        def emote(self, preset):
            self.calls.append(f"emote:{preset}")

    robot = Kebbi()
    run_emote(robot, "applaud_cheer")
    assert robot.calls == ["emote:applaud_cheer"]


# ── review fixes: a fault stops the gesture stream, a sag is a fault, gentle gotos, no sleep move after a fault ──

@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_fault_noted_while_a_gesture_streams_ends_it_at_once_and_none_starts_until_a_wake(caplog):
    """The fault comes from a daemon status read (the follower's set_gaze, an idle move's guard) while the
    gaze is at the front: the stream had no reason of its own to stop for up to a second (READY_CHECK_SECONDS)."""
    mini = GazeMini()
    robot = awake(mini)
    robot.gesture("speak")
    assert wait_for(lambda: len(mini.targets()) >= 3)
    mini.loop_errors = 1                                                                # the daemon's count rises
    assert robot.set_gaze(10.0, 0.0) is False and robot._motion_fault is not None
    assert not robot._gestures.placed_now and not robot._gestures.moving               # ended now, unplaced
    count = len(mini.log)
    robot.gesture("think")                                                              # the next reply's thinking
    robot.express("concern")
    robot.react("bob")
    time.sleep(0.3)
    assert len(mini.log) == count                                                       # not a target more
    mini.loop_errors = 0
    robot.wake()                                                                        # the recovery
    robot.hold_head()
    robot.gesture("think")
    assert wait_for(lambda: len(mini.targets()) > 0 and mini.names()[-1] == "set_target")
    robot._gestures.halt()


@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_fault_the_daemon_reports_stops_a_gesture_before_its_first_target():
    mini = GazeMini()
    robot = awake(mini)
    mini.error = MOTOR_ERROR                                                            # reported, not noted yet
    count = len(mini.log)
    robot.gesture("think")
    assert wait_for(lambda: not robot._gestures.moving)
    time.sleep(0.05)
    assert len(mini.log) == count and robot._motion_fault == "the daemon reports a backend error"


def test_with_the_sag_check_off_a_head_that_lags_is_no_fault_and_the_sleep_move_runs(quick_checks):
    """7 Dec 2026: after a chat whose head lagged its target, 小慈 lies down again at goodbye."""
    mini = GazeMini(follow=False)                                                       # the head stays at the front
    robot = with_library(awake(mini))
    robot.set_gaze(20.0, 0.0)
    time.sleep(0.3)                                                                     # well over 2 checks of 0.02 s
    assert robot._motion_fault is None and robot._gestures.gaze_off is None
    robot.release_gaze()
    robot.sleep()
    assert mini.names()[-1] == "goto_sleep"


@pytest.mark.usefixtures("motor_fault_check_on")
def test_a_sagged_head_is_a_motor_fault_for_every_motion_until_the_next_wake(quick_checks, caplog, monkeypatch):
    monkeypatch.setattr(gestures, "GAZE_SAG_CHECK", True)
    mini = GazeMini(follow=False)                                                       # limp, or held at the front
    robot = with_library(awake(mini))
    robot.set_gaze(20.0, 0.0)
    assert wait_for(lambda: not robot._gestures.moving, timeout=4.0)
    assert robot._motion_fault == "the head sagged while the face was followed"
    count = len(mini.log)
    run_emote(robot, "sympathy_droop_warm")                                             # GPT-Live's next emote
    robot.hold_head()
    robot.set_head(head_pose(5.0))
    robot.look_around(1)
    with pytest.raises(RuntimeError, match="motor_fault"):
        robot.play_move("emotion", "cheerful1", lambda: False)
    robot.sleep()
    assert len(mini.log) == count                                                       # nothing moved from the sag
    mini.follow = True
    robot.wake()
    robot.hold_head()
    assert mini.names()[-1] == "goto_target" and robot._motion_fault is None
    assert robot.set_gaze(5.0, 0.0) is True
    robot._gestures.halt()


def test_motors_not_on_end_only_the_following_not_every_motion(quick_checks):
    mini = GazeMini()
    robot = awake(mini)
    robot.set_gaze(10.0, 0.0)
    assert wait_for(lambda: gaze_of(mini.targets()[-1])[0] > 3.0 if mini.targets() else False, timeout=3.0)
    mini.status_ok = False                                                              # one status read missing
    assert wait_for(lambda: not robot._gestures.moving, timeout=2.0)
    assert robot._gestures.gaze_off is not None and robot._motion_fault is None
    mini.status_ok = True
    robot.hold_head()
    assert mini.names()[-1] == "goto_target"


def test_a_goto_from_the_turned_gaze_is_slowed_and_one_from_the_front_keeps_its_timing(caplog):
    caplog.set_level(logging.INFO)

    def emote_durations(start):
        mini = GazeMini()
        robot = awake(mini)
        mini.head = start                                                               # where the gaze left it
        count = len(mini.log)
        run_emote(robot, "applaud_cheer")
        return [kwargs["duration"] for name, kwargs in mini.log[count:] if name == "goto_target"]

    designed = [0.28, 0.28, 0.28, 0.28, 0.38, 0.8]                                      # the emote, then hold_head
    assert emote_durations(np.eye(4)) == designed
    assert emote_durations(head_pose(0.0, 4.8)) == designed                             # the robot's offset at rest
    turned = emote_durations(head_pose(25.0, 12.0))
    angle = 30.2                                                                        # (25, 12) to (0, -5)
    assert turned[0] == pytest.approx(angle / media.GOTO_MAX_DEG_PER_S, abs=0.01) and turned[0] > 0.7
    assert turned[1:] == designed[1:]                                                   # only the first is slowed
    assert "goto slowed from 0.28 s" in caplog.text
    mini = GazeMini()
    robot = with_library(awake(mini))
    mini.head = head_pose(-25.0, 12.0)                                                  # a recorded move's first goto
    robot.play_move("emotion", "cheerful1", lambda: False)
    start = [kwargs for name, kwargs in mini.log if name == "goto_target"][-2]
    assert start["duration"] > media.DANCE_START_SECONDS + 0.3
    mini.head = np.eye(4)
    robot.hold_head()
    assert mini.log[-1][1]["duration"] == 0.8                                           # from the front: as before
    no_pose = ReachyRobot.attach(Mini())                                                # unmeasured: as asked
    no_pose._mini.get_current_head_pose = lambda: (_ for _ in ()).throw(RuntimeError("no pose"))
    assert no_pose._gentle(head_pose(), 0.5) == 0.5


@pytest.mark.usefixtures("motor_fault_check_on")
def test_no_sleep_move_after_a_motor_fault_until_the_next_wake():
    mini = GazeMini()
    robot = awake(mini)
    robot._note_fault("the robot's goto failed", RuntimeError(MOTOR_ERROR))
    count = len(mini.log)
    robot.sleep()
    assert len(mini.log) == count                                                       # no goto_sleep, no target
    robot.wake()
    robot.sleep()
    assert mini.names()[-1] == "goto_sleep"


def test_the_motor_fault_check_is_off_and_a_motor_error_refuses_no_motion(caplog):
    """8 Dec 2026, the user turned the motor fault check off (media.MOTOR_FAULT_CHECK; the tests marked
    motor_fault_check_on keep the check itself): a motor error is logged once per kind until the next wake and refuses
    nothing, so the sleep move after a goodbye runs and 小慈 never stays standing."""
    assert media.MOTOR_FAULT_CHECK is False
    mini = GazeMini()
    robot = awake(mini)
    for _ in range(2):
        robot._note_fault("the robot's goto failed", RuntimeError(MOTOR_ERROR))
    assert caplog.text.count("the motor fault check is off") == 1
    robot.sleep()
    assert mini.names()[-1] == "goto_sleep"
    robot.wake()
    robot._note_fault("the robot's goto failed", RuntimeError(MOTOR_ERROR))
    assert caplog.text.count("the motor fault check is off") == 2                      # logged again after the wake


@pytest.mark.parametrize("trouble", ["fault", "backend", "count"])
def test_without_the_motor_fault_check_a_motor_error_never_stops_following(trouble, monkeypatch):
    monkeypatch.setattr(gestures, "READY_CHECK_SECONDS", 0.02)
    mini = GazeMini()
    robot = awake(mini)
    assert robot.set_gaze(5.0, 0.0) is True
    assert wait_for(lambda: len(mini.targets()) >= 5, timeout=3.0)
    if trouble == "fault":
        robot._note_fault("the robot's goto failed", RuntimeError(MOTOR_ERROR))
    elif trouble == "backend":
        mini.error = MOTOR_ERROR
    else:
        mini.loop_errors = 3                                                            # transient comm errors
    count = len(mini.targets())
    time.sleep(0.2)                                                                     # several of the stream's checks
    assert robot._daemon_fault() is False and robot._gestures.gaze_off is None
    assert robot._gestures.moving and len(mini.targets()) > count                       # following goes on
    robot._gestures.halt()


@pytest.mark.usefixtures("motor_fault_check_on")
def test_release_gaze_on_a_fault_stops_the_stream_at_once_without_easing_back():
    """At the stream's normal 1 s check: the fault the release finds stops it, not the next check."""
    mini = GazeMini()
    robot = awake(mini)
    robot.set_gaze(15.0, 0.0)
    assert wait_for(lambda: len(mini.targets()) >= 5, timeout=3.0)
    mini.error = MOTOR_ERROR                                                            # before the stream's check
    assert robot.release_gaze() is False                                                # ChatFollower.stop's call
    count = len(mini.log)
    assert robot._gestures.gaze_off is not None and not robot._gestures.moving
    time.sleep(0.3)
    assert len(mini.log) == count                                                       # no target more, no goto


def test_motors_off_mid_follow_latch_the_gaze_and_the_next_hold_head_does_not_re_aim(quick_checks, caplog):
    mini = GazeMini()
    robot = awake(mini)
    robot.set_gaze(10.0, 0.0)
    assert wait_for(lambda: gaze_of(mini.targets()[-1])[0] > 3.0 if mini.targets() else False, timeout=3.0)
    mini.motors = "disabled"                                                            # known off: ready()
    assert wait_for(lambda: not robot._gestures.moving, timeout=2.0)
    assert robot._gestures.gaze_off is not None and robot._gestures.gaze_goal == NO_GAZE
    assert "[FOLLOW] off until the robot wakes again: the robot's motors are off" in caplog.text
    mini.motors = "enabled"                                                             # back on without a wake
    count = len(mini.log)
    robot.hold_head()
    time.sleep(0.3)
    assert mini.names()[count:] == ["goto_target"]                                      # no re-aim at the old gaze


# ── ChatFollower ─────────────────────────────────────────────────────────

class Head:
    """The robot's gaze calls for ChatFollower, on a fake clock."""

    def __init__(self, face=(10.0, 2.0)):
        self.face, self.calls, self.busy = face, [], False
        self.gaze_answer, self.release_answer, self.error = True, True, None

    def angles(self, u, v):
        self.calls.append(("angles", round(u, 3), round(v, 3)))
        if self.error is not None:
            raise self.error
        return self.face

    def gaze(self, yaw, pitch):
        self.calls.append(("gaze", round(yaw, 1), round(pitch, 1)))
        return self.gaze_answer

    def release(self):
        self.calls.append(("release",))
        return self.release_answer

    def moving(self):
        return self.busy

    def asked(self):
        return [call for call in self.calls if call[0] != "angles"]


def chat_follower(head=None):
    t = {"now": 100.0}
    head = head or Head()
    follower = ChatFollower(head.angles, head.gaze, head.release, moving=head.moving, clock=lambda: t["now"])
    return follower, head, t


def box(n=0):
    """A face box; each n is a different box (a new identity check), a hair apart."""
    return [0.6 + n * 0.001, 0.3, 0.2, 0.25]


def feed(follower, t, boxes, step=0.5):
    """Boxes `step` seconds apart; what update() answered."""
    answers = []
    for b in boxes:
        t["now"] += step
        answers.append(follower.update(b))
    return answers


def test_it_turns_only_once_settled_on_two_fresh_boxes_beyond_the_deadband():
    follower, head, t = chat_follower()
    assert follower.update(box(1)) is False and head.calls == []                        # not started
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS - 0.1
    assert follower.update(box(1)) is False and head.calls == []                        # a frame from the hold_head
    t["now"] += 0.2
    assert follower.update(box(1)) is False and head.calls == []                        # the same box: not fresh
    assert follower.update(box(2)) is False and head.calls == [("angles", 0.702, 0.425)]   # one beyond: wait
    assert follower.update(box(2)) is False                                             # the same box again
    assert follower.update(box(3)) is True and head.asked() == [("gaze", 10.0, 2.0)]    # two in a row: turn
    assert follower.goal == (10.0, 2.0) and follower.moves == 1


def test_a_box_inside_the_deadband_resets_the_count_and_a_turning_head_is_waited_for():
    follower, head, t = chat_follower()
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    head.face = (CHAT_DEADBAND_DEG - 0.5, 0.0)
    assert feed(follower, t, [box(1), box(2), box(3)]) == [False] * 3 and head.asked() == []   # within: still
    head.face = (12.0, 0.0)
    feed(follower, t, [box(4)])
    head.face = (1.0, 0.0)
    feed(follower, t, [box(5)])                                                         # back inside: count reset
    head.face = (12.0, 0.0)
    assert feed(follower, t, [box(6)]) == [False] and head.asked() == []
    assert feed(follower, t, [box(7)]) == [True]
    head.busy = True                                                                    # the gaze turns there
    assert feed(follower, t, [box(8), box(9), box(10)]) == [False] * 3
    head.busy = False
    head.face = (-8.0, 0.0)
    t["now"] += 0.1
    follower.update(box(11))                                                            # just stopped: not settled
    assert head.asked() == [("gaze", 12.0, 0.0)]
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    assert follower.update(box(12)) is False and follower.update(box(13)) is True
    assert head.asked()[-1] == ("gaze", -8.0, 0.0)


def test_the_turn_is_clamped_to_the_gaze_limits():
    follower, head, t = chat_follower(Head(face=(41.0, 30.0)))
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2)])
    assert head.asked() == [("gaze", 25.0, 12.0)]
    feed(follower, t, [box(3), box(4), box(5)])                                         # still beyond: no more turns
    assert head.asked() == [("gaze", 25.0, 12.0)]


def test_a_lost_face_is_held_then_released_to_the_front_once():
    follower, head, t = chat_follower()
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2)])
    lost = t["now"]
    while t["now"] - lost < CHAT_LOST_HOLD_SECONDS - 0.2:
        t["now"] += 0.2
        assert follower.update(None) is False
    t["now"] = lost + CHAT_LOST_HOLD_SECONDS
    assert follower.update(None) is True and head.asked()[-1] == ("release",)
    assert follower.goal is None
    t["now"] += 10.0
    assert follower.update(None) is False and head.asked().count(("release",)) == 1     # once
    assert follower.update(box(1)) is False                                             # back: settles again first


def test_pause_holds_the_gaze_and_resume_waits_for_a_still_head():
    follower, head, t = chat_follower()
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    follower.pause("the bystander posture is shown")
    assert feed(follower, t, [box(1), box(2), box(3)]) == [False] * 3 and head.calls == []
    t["now"] += CHAT_LOST_HOLD_SECONDS * 3
    follower.update(None)
    assert head.calls == []                                                             # no release while held
    follower.resume()
    assert follower.update(box(4)) is False and head.calls == []                        # settling from the resume
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    assert follower.update(box(5)) is False and follower.update(box(6)) is True


@pytest.mark.parametrize("failure", ["refused", "error", "angles_error", "angles_none"])
def test_any_refusal_or_error_latches_it_off_until_start(failure, caplog):
    head = Head()
    if failure == "refused":
        head.gaze_answer = False
    elif failure == "error":
        head.gaze = lambda yaw, pitch: (_ for _ in ()).throw(RuntimeError(MOTOR_ERROR))
    elif failure == "angles_error":
        head.error = RuntimeError("Camera specs not set.")
    else:
        head.face = None
    follower, head, t = chat_follower(head)
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2)])
    assert follower.latched and "[FOLLOW] off for this chat" in caplog.text
    count = len(head.calls)
    feed(follower, t, [box(3), box(4), None])
    t["now"] += CHAT_LOST_HOLD_SECONDS * 2
    follower.update(None)
    assert len(head.calls) == count                                                     # nothing more asked
    follower.start()
    assert follower.latched is None


def test_a_refused_release_of_a_lost_face_latches_it_too():
    follower, head, t = chat_follower()
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2)])
    head.release_answer = False
    t["now"] += CHAT_LOST_HOLD_SECONDS
    assert follower.update(None) is False and follower.latched
    assert head.asked().count(("release",)) == 1                                        # not asked again by the latch


def test_a_refusal_after_a_turn_lets_that_gaze_go_once():
    """A refusal that is no fault (a goto had the head for a moment) must not leave the old aim for the next
    hold_head to turn back to, for the rest of the chat."""
    follower, head, t = chat_follower()
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2)])
    assert follower.goal == (10.0, 2.0)
    head.gaze_answer = False
    head.face = (-12.0, 0.0)
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(3), box(4)])
    assert follower.latched and follower.goal is None
    assert head.asked() == [("gaze", 10.0, 2.0), ("gaze", -12.0, 0.0), ("release",)]
    follower.stop("the chat is over")
    assert head.asked().count(("release",)) == 2                                        # stop's own, as always


@pytest.mark.parametrize("face", [(math.nan, 0.0), (5.0, math.inf)])
def test_a_face_direction_that_is_not_a_number_latches_it_off(face, caplog):
    follower, head, t = chat_follower(Head(face=face))
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2), box(3)])
    assert follower.latched and "is not a number" in caplog.text
    assert head.asked() == []                                                           # never the limits' corner


def test_stop_releases_the_gaze_once_and_nothing_is_asked_after_it(caplog):
    caplog.set_level(logging.INFO)
    follower, head, t = chat_follower()
    follower.stop()
    assert head.calls == []                                                             # never started: nothing
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    feed(follower, t, [box(1), box(2)])
    follower.stop("the chat is over")
    follower.stop("again")
    assert head.asked() == [("gaze", 10.0, 2.0), ("release",)]
    feed(follower, t, [box(3), box(4)])
    assert head.asked() == [("gaze", 10.0, 2.0), ("release",)]
    assert "[FOLLOW] chat face following on" in caplog.text
    assert "[FOLLOW] chat face following off (the chat is over; 1 turns); the gaze eases back" in caplog.text
    assert "[FOLLOW] turn 1: the face at yaw 10.0° pitch 2.0°, the gaze sent to yaw 10.0° pitch 2.0°" in caplog.text


@pytest.mark.parametrize("wait", ["waits", "gives_up"])
def test_stop_during_an_update_on_another_thread_leaves_the_gaze_released(wait, monkeypatch):
    """The session's loop stops the follower while its update runs on a worker thread (asyncio.to_thread)."""
    import threading

    from medcare_reachy.bridge import follow as follow_module

    if wait == "gives_up":
        monkeypatch.setattr(follow_module, "CHAT_STOP_WAIT_SECONDS", 0.05)
    head = Head()
    computing = threading.Event()

    def slow_angles(u, v):
        computing.set()
        time.sleep(0.3)                                                                 # the SDK's pose, slowly
        return head.face
    follower = ChatFollower(slow_angles, head.gaze, head.release, settle=0.0, confirm=1)
    follower.start()
    worker = threading.Thread(target=follower.update, args=(box(1),))
    worker.start()
    assert computing.wait(2.0)
    follower.stop("the chat is over")
    worker.join(2.0)
    asked = head.asked()
    assert asked[-1] == ("release",) and not follower.active                            # released last, either way
    if wait == "waits":
        assert asked == [("gaze", 10.0, 2.0), ("release",)]
    else:
        assert asked == [("release",), ("gaze", 10.0, 2.0), ("release",)]


# ── the session: CHECKIN only, its holds and its ends ────────────────────

class SpyFollower:
    """A ChatFollower stand-in recording what the session asks, and what the robot did last when started or
    stopped."""

    def __init__(self, robot):
        self.robot, self.active, self.events = robot, False, []

    def start(self):
        self.active = True
        self.events.append(("start", self.robot.calls[-1] if self.robot.calls else None))

    def stop(self, why=""):
        if self.active:
            self.active = False
            self.events.append(("stop", why))
            self.stopped_after = list(self.robot.calls)   # what the robot had done by then

    def pause(self, why):
        self.events.append(("pause", why))

    def resume(self):
        self.events.append(("resume",))

    def update(self, box, now=None):
        self.events.append(("update", box))
        return False

    def kinds(self):
        return [event[0] for event in self.events]


def spied(**kwargs):
    robot = FakeRobot()
    spy = SpyFollower(robot)
    return robot, spy


def step(h):
    asyncio.run(h.slot._chat_follow_step())


def test_todays_chat_follows_from_its_hold_head_with_the_verified_box_only():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    assert h.slot.state == "CHECKIN" and spy.events[0] == ("start", "hold_head")       # after the chat's hold_head
    h.see(identity_status="verified", target_box=BOX)
    step(h)
    assert spy.events[-2:] == [("resume",), ("update", BOX)]
    h.see(identity_status="verifying", target_box=BOX)                                  # not verified: no box
    step(h)
    assert spy.events[-1] == ("update", None)
    h.stream.latest = {"session_id": "another", "identity_status": "verified", "target_box": BOX}
    step(h)
    assert spy.events[-1] == ("update", None)                                           # another session's answer
    h.app.replies = [{"reply": "再見", "speech_text": "再见", "end": True}]
    h.voice.speak("好，拜拜")
    h.tick(1)
    assert h.slot.state == "WIND_DOWN" and spy.events[-1] == ("stop", "the chat is over")
    count = len(spy.events)
    step(h)
    assert len(spy.events) == count                                                     # nothing after the chat


@pytest.mark.parametrize("identity", ["verified", "unknown"])
def test_the_chat_looks_at_the_guest_the_server_names_and_else_at_the_patient(identity):
    """21 Dec 2026: 小慈 looks at the visitor it greets or asks (look_box), then at the patient again."""
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    patient = BOX if identity == "verified" else None
    h.see(identity_status=identity, target_box=patient, look_box=GUEST)
    step(h)
    assert spy.events[-2:] == [("resume",), ("update", GUEST)]
    h.see(identity_status=identity, target_box=patient, look_box=None)                  # nobody to look at ...
    step(h)
    assert spy.events[-1] == ("update", patient)
    h.see(identity_status=identity, target_box=patient)                                 # ... or an older server
    step(h)
    assert spy.events[-1] == ("update", patient)


def test_a_guest_changes_no_other_rule_of_the_following():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    h.see(identity_status="verified", target_box=BOX, look_box=GUEST, candidate={"kind": "hand_to_mouth"})
    step(h)
    assert spy.events[-1] == ("pause", "a hand-to-mouth check needs a still camera")
    h.see(identity_status="verified", target_box=BOX, look_box=GUEST)
    h.clock.t += session_module.CHAT_FOLLOW_STALE_SECONDS + 0.5                         # the camera stalled
    step(h)
    assert spy.events[-1] == ("update", None)
    h.see(session_id="another", identity_status="verified", target_box=BOX, look_box=GUEST)
    step(h)
    assert spy.events[-1] == ("update", None)


def test_the_head_goes_to_the_guest_and_back_to_the_patient_settled_and_on_two_boxes():
    head = Head()
    head.angles = lambda u, v: (40.0, 2.0) if u < 0.5 else (-10.0, 2.0)
    follower, head, t = chat_follower(head)
    follower.start()
    t["now"] += CHAT_SETTLE_SECONDS + 0.01
    guest = [[0.1 + n * 0.001, *GUEST[1:]] for n in range(2)]
    assert feed(follower, t, [box(1), box(2)]) == [False, True]
    assert feed(follower, t, [guest[0]]) == [False]                                     # settling from the turn
    assert feed(follower, t, [guest[1], guest[0]]) == [False, True]
    assert feed(follower, t, [box(3), box(4), box(5)]) == [False, False, True]
    assert head.asked() == [("gaze", -10.0, 2.0), ("gaze", 25.0, 2.0), ("gaze", -10.0, 2.0)]   # 25° at most


def test_a_guest_never_counts_as_the_patient_in_view():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    before = h.slot.seen_at
    h.clock.t += 5.0
    h.see(identity_status="unknown", target_box=None, look_box=GUEST)
    step(h)
    h.slot._latest()
    assert spy.events[-1] == ("update", GUEST) and h.slot.seen_at == before


def test_the_guest_s_box_is_read_in_exactly_one_place_in_the_robot_app():
    """Only follow.chat_box: identity, the emotion, seen_at and a dose watch never look at a visitor's box."""
    root = Path(session_module.__file__).resolve().parents[1]
    readers = [path.relative_to(root).as_posix() for path in root.rglob("*.py")
               if "tests" not in path.relative_to(root).parts
               for node in ast.walk(ast.parse(path.read_bytes())) if getattr(node, "value", None) == "look_box"]
    assert readers == ["bridge/follow.py"]


def test_the_following_holds_for_a_hand_to_mouth_check_a_dance_and_a_closing_or_help_line():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    h.see(identity_status="verified", target_box=BOX, candidate={"kind": "hand_to_mouth"})
    step(h)
    assert spy.events[-1] == ("pause", "a hand-to-mouth check needs a still camera")
    h.see(identity_status="verified", target_box=BOX)
    robot.dancing = True
    step(h)
    assert spy.events[-1] == ("pause", "a recorded move plays")
    robot.dancing = False
    for hold in ("the help line is said", "the closing line is said"):
        h.slot.follow_hold = hold
        step(h)
        assert spy.events[-1] == ("pause", hold)
    h.slot.follow_hold = None
    step(h)
    assert spy.events[-2:] == [("resume",), ("update", BOX)]


def test_a_reply_that_ends_the_chat_or_carries_a_risk_holds_the_gaze_while_it_is_said():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    held = []
    say = h.speaker.say

    def saying(text, stats=None, on_audio=None):
        held.append(h.slot.follow_hold)
        return say(text, stats, on_audio)
    h.speaker.say = saying
    h.app.replies = [{"reply": "請打電話", "speech_text": "请打电话", "end": True, "risk": True}]
    h.voice.speak("我不想活了")
    h.tick(1)
    assert held == ["the help line is said"] and h.slot.follow_hold is None
    assert spy.events[-1] == ("stop", "the chat is over")


def test_todays_chat_follows_from_its_own_task_while_a_plain_reply_is_said(monkeypatch):
    monkeypatch.setattr(session_module, "CHAT_FOLLOW_POLL_SECONDS", 0.005)
    robot, spy = spied()
    said = {}

    async def saying_takes_time(fn, *args):   # the speaker plays for real time once its first sound came (on_audio:
        result = fn(*args)                     # "speak"): the following's task runs meanwhile
        if getattr(fn, "__name__", "") == "say":
            first = len(spy.events)
            await asyncio.sleep(0.1)
            said[args[0]] = spy.events[first:]
        return result
    h = chatting(robot=robot, chat_follow=spy, run_blocking=saying_takes_time)
    h.see(identity_status="verified", target_box=BOX)
    h.app.replies = [{"reply": "真好", "speech_text": "真好"}]
    h.voice.speak("我早上去散步了")
    h.tick(1)
    assert h.slot.state == "CHECKIN" and spy.active
    assert ("update", BOX) in said["真好"]                                              # it follows while Reachy speaks
    assert all(event[0] != "pause" for event in said["真好"])


def test_todays_chat_holds_the_gaze_while_it_thinks():
    """The thinking motion (the recorded move, the sway) turns the head under a still gaze: a box from a frame taken a
    moment earlier would be aimed through the wrong head pose."""
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    h.see(identity_status="verified", target_box=BOX)
    h.slot._gesture("think")
    step(h)
    assert spy.events[-1] == ("pause", "the thinking motion turns the head")
    assert ("update", BOX) not in spy.events
    h.slot._gesture("speak")                                                            # Reachy answers: eye contact
    step(h)
    assert spy.events[-2:] == [("resume",), ("update", BOX)]


def test_a_stale_camera_answer_counts_as_no_face():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    h.see(identity_status="verified", target_box=BOX)
    h.clock.t += session_module.CHAT_FOLLOW_STALE_SECONDS - 0.5
    step(h)
    assert spy.events[-1] == ("update", BOX)
    h.clock.t += 1.0                                                                    # the camera stalled
    step(h)
    assert spy.events[-1] == ("update", None)


def test_the_rest_ending_stops_the_following_before_its_line():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    h.clock.t += session_module.REST_AFTER_SECONDS + 1
    h.tick()
    assert spy.events[-1] == ("stop", "the companion session ends (patient_left)")
    rest = f"say:{session_module.REST_LINE['zh-TW']}"
    assert rest not in spy.stopped_after and rest in robot.calls                         # before the rest line


def test_a_stop_or_a_finish_stops_the_following():
    robot, spy = spied()
    h = chatting(robot=robot, chat_follow=spy)
    h.slot.stop("stopped")
    h.tick()
    assert spy.events[-1] == ("stop", "the slot stops (stopped)") and h.slot.done
    assert "sleep" not in spy.stopped_after and robot.calls[-1] == "sleep"              # before the sleep's goto


def test_never_while_searching_prompting_watching_or_waiting_for_family():
    robot, spy = spied()
    h = Harness(make_task([dose(1)], microphone=True, checkin=True), robot=robot, voice=True, speaker=True,
                chat_follow=spy)
    h.find_patient()
    assert h.slot.state == "MED_PROMPT" and spy.events == []
    h.verify_and_prompt()
    h.see(identity_status="verified", target_box=BOX)
    h.tick()
    assert h.slot.state == "WATCHING" and spy.events == []
    h.see(identity_status="verified", target_box=BOX, look_box=GUEST)
    step(h)                                                                             # the task too: nothing
    assert spy.events == [] and h.slot.chat_face() is None
    assert h.slot.eyes_face() == BOX                    # Kebbi's eyes: the patient, never somebody else in view
    h.see(identity_status="mismatch", target_box=None, look_box=GUEST)
    assert h.slot.eyes_face() is None
    robot2, spy2 = spied()
    h2 = waiting(robot=robot2, chat_follow=spy2)
    for _ in range(5):
        h2.tick(1.0)
    assert h2.slot.state == "AWAIT_FAMILY" and spy2.events == []


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("live", [False, True])
def test_chat_following_with_gestures_off_uses_only_its_own_switch_and_releases_before_sleep(enabled, live, quick_follow):
    from medcare_reachy.service import chat_follower

    robot = FakeRobot()
    robot.measured_gaze, robot.gaze_answer = (6.0, -2.0), (18.0, 4.0)
    follower = chat_follower(robot, {"checkin_gestures": False, "follow_face_chat": enabled})
    if follower is not None:
        follower.settle, follower.confirm = 0.0, 1
    chat = FollowedLiveChat(seconds=0.15)
    task = live_task(reason="checkin") if live else make_task([], reason="checkin", checkin=True, microphone=True)
    h = Harness(task, robot=robot, voice=True, speaker=True, gestures=False, chat_follow=follower,
                live_chat=chat.factory, idle_moves=True)
    h.find_patient()
    assert h.slot.state == "CHECKIN"
    assert not h.slot.idle.enabled
    if live:
        chat.during = lambda: h.see(identity_status="verified", target_box=BOX)
        h.tick()
        assert chat.gestures is False
    else:
        h.tick()  # open today's chat
        h.see(identity_status="verified", target_box=BOX)
        step(h)
        h.slot._gesture("think")
        h.slot._gesture("speak")
        h.slot._idle_tick()
        for second in range(200):
            h.slot.idle.tick(h.clock.monotonic() + second, quiet=True)
        h.app.replies = [{"reply": "Goodbye", "speech_text": "Goodbye", "end": True}]
        h.voice.speak("Goodbye")
        h.tick(1)
    assert h.slot.state == "WIND_DOWN"
    assert not any(call.startswith(("gesture:", "idle:")) for call in robot.calls)
    assert h.slot.idle.played == []
    if enabled:
        assert not any(call.startswith(("hold_head", "goto:")) for call in robot.calls)
        assert robot.calls.count("start_gaze") == 1
        assert robot.gaze_settings == (15.0, CHAT_GAZE_LIMITS)
        assert robot.gazes == [("gaze", 18.0, 4.0), ("release_gaze",)]
        assert not follower.active
    else:
        assert follower is None and not robot.gazes and "start_gaze" not in robot.calls
    h.run_until(lambda: h.slot.done)
    if enabled:
        assert robot.calls.index("release_gaze") < robot.calls.index("sleep")


@pytest.mark.parametrize("failure", ["refused", "error"])
def test_chat_measured_takeover_refusal_latches_without_retry(failure):
    from medcare_reachy.service import chat_follower

    robot = FakeRobot()
    robot.gaze_refused = failure == "refused"
    robot.gaze_error = RuntimeError(MOTOR_ERROR) if failure == "error" else None
    follower = chat_follower(robot, {"checkin_gestures": False})
    h = chatting(robot=robot, chat_follow=follower, gestures=False)
    assert follower.latched and robot.calls.count("start_gaze") == 1
    robot.gaze_refused, robot.gaze_error = False, None
    h.see(identity_status="verified", target_box=BOX)
    step(h)
    h.see(identity_status="verified", target_box=[0.61, *BOX[1:]])
    step(h)
    assert robot.calls.count("start_gaze") == 1 and not robot.gazes
    h.slot.stop("stopped")
    h.tick()


def test_chat_measured_takeover_places_the_real_stream_without_a_centring_goto():
    from medcare_reachy.service import chat_follower

    mini = GazeMini()
    robot = awake(mini)
    mini.head = head_pose(6, -2, roll_deg=2)
    initial = mini.head.copy()
    follower = chat_follower(robot, {"checkin_gestures": False})
    follower.settle, follower.confirm = 0.0, 1
    mini.log.clear()
    try:
        follower.start()
        assert wait_for(lambda: len(mini.targets()) > 0)
        assert np.allclose(mini.targets()[0]["head"], initial)
        assert follower.goal == pytest.approx((6, -2))
        assert robot._gestures._gaze_max_speed == 15.0
        assert robot._gestures._gaze_limit == CHAT_GAZE_LIMITS
        assert wait_for(lambda: not robot.gaze_moving())
        assert follower.update(BOX)
        assert wait_for(lambda: not robot.gaze_moving())
        assert moves.head_angles(mini.head)[:2] == pytest.approx((12, -5))
        assert set(mini.names()) == {"set_target"}
    finally:
        follower.stop()
        robot._gestures.halt()


class FollowedLiveChat(FakeLiveChat):
    """A live chat that runs `seconds` of real time (the session's loop and the following's task run meanwhile), with
    the LiveChat properties the session reads."""

    def __init__(self, seconds=0.3, **kwargs):
        super().__init__(block=seconds, **kwargs)
        self.footed, self.help_line, self.hardware = False, False, None
        self.footing_side = None


@pytest.fixture
def quick_follow(monkeypatch):
    """Quick polls, and the listener's voice detector on this robot (a live companion chat needs it)."""
    monkeypatch.setattr(session_module, "CHAT_FOLLOW_POLL_SECONDS", 0.005)
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: Path("stt"))


def live_followed(chat, chat_follow, robot):
    h = Harness(live_task(reason="checkin"), robot=robot, voice=True, speaker=True, live_chat=chat.factory,
                chat_follow=chat_follow)
    h.find_patient()
    assert h.slot.state == "CHECKIN"
    return h


def test_the_live_chat_follows_from_its_hold_head_and_releases_at_its_end(quick_follow):
    robot = FakeRobot()
    robot.gaze_answer = (10.0, 2.0)
    follower = ChatFollower(robot.gaze_angles, robot.set_gaze, robot.release_gaze, moving=robot.gaze_moving,
                            settle=0.0, confirm=1)
    chat = FollowedLiveChat()
    h = live_followed(chat, follower, robot)
    chat.during = lambda: h.see(identity_status="verified", target_box=BOX)
    h.tick()
    assert chat.runs and h.slot.state == "WIND_DOWN"
    assert robot.gazes == [("gaze", 10.0, 2.0), ("release_gaze",)]
    calls = robot.calls
    assert calls.index("hold_head") < calls.index("gaze:10.0,2.0") < calls.index("release_gaze")
    h.run_until(lambda: h.slot.done)
    assert calls.index("release_gaze") < calls.index("sleep")


@pytest.mark.parametrize("hold,why", [
    ("footing_left", "the bystander posture turns the head"), ("footing_right", "the bystander posture turns the head"),
    ("hardware", "a tool motion runs or waits"), ("help_line", "the help line is said"),
    ("dancing", "a recorded move plays")])
def test_the_live_chat_holds_the_gaze_for_footing_tool_motions_the_help_line_and_a_dance(hold, why, quick_follow):
    robot = FakeRobot()
    spy = SpyFollower(robot)
    chat = FollowedLiveChat(seconds=0.15)
    h = live_followed(chat, spy, robot)

    def during():
        h.see(identity_status="verified", target_box=BOX)
        if hold == "hardware":
            chat.hardware = types.SimpleNamespace(pending_motion_jobs=1)
        elif hold == "dancing":
            robot.dancing = True
        elif hold.startswith("footing"):
            chat.footed, chat.footing_side = True, 1 if hold == "footing_left" else -1   # turned toward the talkers
        else:
            setattr(chat, hold, True)
    chat.during = during
    h.tick()
    assert spy.events[0] == ("start", "hold_head")
    assert ("pause", why) in spy.events and ("update", BOX) not in spy.events
    assert spy.events[-1][0] == "stop"


def test_the_live_chat_follows_while_nothing_holds_it(quick_follow):
    robot = FakeRobot()
    spy = SpyFollower(robot)
    chat = FollowedLiveChat(seconds=0.15)
    h = live_followed(chat, spy, robot)
    chat.during = lambda: h.see(identity_status="verified", target_box=BOX)
    h.tick()
    assert ("update", BOX) in spy.events and "pause" not in spy.kinds()


def test_the_bystander_posture_that_turns_nothing_never_holds_the_following(quick_follow):
    """0.18.8, the user's decision of 17 Nov 2026: the server shows the bystander posture with side 0 when the lone
    patient looks away (|yaw| >= 0.35) or is out of view. That posture turns nothing, so the head goes on following the
    face; up to 0.18.7 it held the gaze, and the patient turning their head away stopped the following."""
    robot = FakeRobot()
    spy = SpyFollower(robot)
    chat = FollowedLiveChat(seconds=0.15)
    h = live_followed(chat, spy, robot)

    def during():
        h.see(identity_status="verified", target_box=BOX)
        chat.footed, chat.footing_side = True, 0
    chat.during = during
    h.tick()
    assert ("update", BOX) in spy.events and "pause" not in spy.kinds()


def test_a_decided_live_ending_stops_the_following(quick_follow):
    robot = FakeRobot()
    spy = SpyFollower(robot)
    chat = FollowedLiveChat(seconds=0.3)
    h = live_followed(chat, spy, robot)
    chat.during = lambda: setattr(chat, "closing", True)
    h.tick()
    assert ("stop", "the live chat's ending is decided") in spy.events and ("update", BOX) not in spy.events
    robot2 = FakeRobot()
    spy2 = SpyFollower(robot2)
    chat2 = FollowedLiveChat(seconds=1.0)
    h2 = live_followed(chat2, spy2, robot2)
    h2.slot.medicine_due()                                                              # Reachy's own ending
    h2.tick()
    assert ("medicine" in [reason for reason, _ in chat2.stops])
    assert ("stop", "the companion session ends (medicine)") in spy2.events


@pytest.mark.parametrize("exit", ["microphone_withdrawn", "error"])
def test_every_live_chat_exit_lets_the_gaze_go_before_the_chat_closes(exit, quick_follow):
    """A cut or a failed chat decides no ending the following sees: it stops when _run_live returns, before the chat's
    own closing (which waits for a running emote and its hold_head)."""
    robot = FakeRobot()
    spy = SpyFollower(robot)
    chat = FollowedLiveChat(seconds=0.3)
    h = live_followed(chat, spy, robot)
    if exit == "microphone_withdrawn":
        chat.during = lambda: h.slot.task.update(microphone=False)
    else:
        chat.outcome = RuntimeError("the relay broke")
        chat.block = False
    h.tick()
    stops = [event for event in spy.events if event[0] == "stop"]
    assert stops[0] == ("stop", "the live chat ended")


def test_after_a_fallback_todays_chat_follows_again(quick_follow, one_live_chat_only):
    robot = FakeRobot()
    spy = SpyFollower(robot)
    chat = FollowedLiveChat(seconds=0.05, outcome=LiveOutcome("fallback", "relay_failed", "c7"))
    chat.during = lambda: setattr(chat, "closing", True)                               # the server's fallback
    h = live_followed(chat, spy, robot)
    h.tick()
    assert h.slot.state == "CHECKIN" and h.slot.chat_id == "c7"
    starts = [event for event in spy.events if event[0] == "start"]
    assert len(starts) == 2 and spy.active                                              # the text chat follows on
    robot2 = FakeRobot()
    spy2 = SpyFollower(robot2)
    chat2 = FollowedLiveChat(seconds=0.05, outcome=LiveOutcome("fallback", "no_answer", None))
    h2 = live_followed(chat2, spy2, robot2)
    h2.tick()
    assert h2.slot.chat_id == "c1" and spy2.active                                      # new chat, after its hold_head
    assert [event for event in spy2.events if event[0] in ("start", "stop")] == [
        ("start", "hold_head"), ("stop", "the live chat ended"), ("start", "hold_head")]


def test_the_live_chat_exposes_its_bystander_posture_and_help_line():
    robot = FakeRobot()
    chat = LiveChat(None, robot, None, clock=lambda: 100.0, gestures=True)
    assert chat.footed is False and chat.footing_side is None and chat.help_line is False
    for message, footed, side in (({"state": "side", "side": 1}, True, 1), ({"state": "side", "side": 0}, True, 0),
                                  ({"state": "side", "side": 7}, True, 0),      # an unknown side turns nothing
                                  ({"state": "side", "side": -1}, True, -1), ({"state": "addressed"}, False, None)):
        chat._set_footing({"type": "footing", **message})
        assert (chat.footed, chat.footing_side) == (footed, side)
    assert robot.calls == ["footing:1", "footing:0", "footing:0", "footing:-1", "footing:None"]
    chat.player.add_say(np.full(320, 1000, "<i2"), still=True)
    assert chat.help_line is True


def test_the_help_line_holds_the_gaze_while_it_is_still_being_made():
    """After a risk the help line is synthesised before anything is queued: the gaze holds from the moment it is asked
    for, not only once it plays."""
    async def scenario():
        making = asyncio.Event()

        async def say(pieces, still):   # Matcha still synthesises: nothing queued yet
            await making.wait()
        chat = LiveChat(None, FakeRobot(), types.SimpleNamespace(available=True), clock=lambda: 100.0, gestures=True)
        chat._say = say
        chat._start_say("請打電話給家人", "risk")
        await asyncio.sleep(0)
        assert not chat.player.queued and chat.help_line is True
        making.set()
        await asyncio.sleep(0)
    asyncio.run(scenario())


# ── the switch and the wiring ────────────────────────────────────────────

def test_the_service_builds_the_chat_follower_independently_of_the_gestures_switch():
    from medcare_reachy.service import chat_follower as build

    robot = FakeRobot()
    assert isinstance(build(robot, {}), ChatFollower)                                   # on by default
    assert build(robot, {"follow_face_chat": False}) is None
    assert isinstance(build(robot, {"checkin_gestures": False}), ChatFollower)
    assert build(types.SimpleNamespace(), {}) is None                                   # a robot without the gaze
    follower = build(robot, {})
    follower.start()
    follower.stop()
    assert robot.gazes == [("release_gaze",)]


def test_the_chat_follower_looks_up_at_most_5_degrees():
    """0.18.38: a face 15° above the head is followed to 5° up, never the 10° at which the head sagged (5 Dec 2026)."""
    from medcare_reachy.service import chat_follower as build

    for settings in ({}, {"checkin_gestures": False}):
        follower = build(FakeRobot(), settings)
        assert follower.limits == CHAT_GAZE_LIMITS
        assert gestures.clamp_gaze(3.0, -15.0, limits=follower.limits) == (3.0, -5.0)


def test_the_runner_hands_the_chat_follower_to_every_slot(monkeypatch):
    from medcare_reachy.bridge import runner as runner_module

    made = []

    class Spy:
        def __init__(self, task, **kwargs):
            made.append(kwargs)
            self.done, self.result = True, "completed"

    monkeypatch.setattr(runner_module, "SlotSession", Spy)
    follower = object()
    runner = runner_module.Runner(app=None, robot=None, clips=None, stream=None, chat_follow=follower)
    asyncio.run(runner.run_slot(make_task([dose(1)])))
    assert made[0]["chat_follow"] is follower


def test_the_chat_switch_is_on_until_switched_off_and_is_kept(tmp_path):
    from medcare_reachy.settings_store import SWITCHES, SettingsError, SettingsStore, public_view

    assert "follow_face_chat" in SWITCHES
    store = SettingsStore(tmp_path / "settings.json")
    assert store.load()["follow_face_chat"] is True
    assert store.save({"app_url": "http://192.168.1.20:8001", "device_token": "rdv1.secret"})["follow_face_chat"]
    assert store.save({"follow_face_chat": False})["follow_face_chat"] is False
    assert SettingsStore(tmp_path / "settings.json").load()["follow_face_chat"] is False
    assert public_view(store.load())["follow_face_chat"] is False
    assert store.save({"follow_face": False})["follow_face_chat"] is False              # the dose switch is separate
    with pytest.raises(SettingsError):
        store.save({"follow_face_chat": "no"})


def test_the_settings_page_shows_and_sends_the_chat_switch():
    static = Path(__file__).resolve().parents[2] / "static"
    assert '<input name="follow_face_chat" type="checkbox" checked>' in (static / "index.html").read_text("utf-8")
    script = (static / "main.js").read_text("utf-8")
    assert "form.follow_face_chat.checked = config.follow_face_chat !== false;" in script
    assert "follow_face_chat: form.follow_face_chat.checked," in script
    from medcare_reachy.web import ConfigUpdate

    assert ConfigUpdate(follow_face_chat=False).model_dump()["follow_face_chat"] is False
