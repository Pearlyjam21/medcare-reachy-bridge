"""Medicine's smooth gaze (0.18.30): framing, measured takeover, pace, watch lifecycle and fault guards."""

import asyncio
import logging
import math
import types

import numpy as np
import pytest

from medcare_reachy.bridge import gestures, moves
from medcare_reachy.bridge.follow import MEDICINE_GAZE_LIMITS, MEDICINE_GAZE_SPEED
from medcare_reachy.bridge.gestures import GAZE_MAX_ACCEL_DEG, GAZE_MAX_SPEED_DEG, Pose
from medcare_reachy.bridge.media import head_pose
from medcare_reachy.bridge.tests.fakes import FakeRobot, Harness, dose, make_task
from medcare_reachy.bridge.tests.test_chat_follow import Clocked, GazeMini, MOTOR_ERROR, turn_rates
from medcare_reachy.bridge.tests.test_gestures import awake, wait_for
from medcare_reachy.bridge.tests.test_session_intake import waiting
from medcare_reachy.service import chat_follower, face_follower


def following(robot=None):
    robot = robot or FakeRobot()
    t = [0.0]
    follower = face_follower(robot, {})
    follower.clock = lambda: t[0]
    follower.start()
    return follower, robot, t


def box(x=0.1):
    return [x, 0.1, 0.4, 0.4]


def turn(follower, t, at=1.0):
    t[0] = at
    assert not follower.update(box())
    t[0] += 0.5
    return follower.update(box(0.11))


@pytest.mark.parametrize('direction, expected', [((12, -40), (12, -5)), ((-60, 45), (-25, 12)),
                                                ((60, 4), (25, 4)), ((8, 10), (8, 10))])
def test_medicine_uses_calibrated_gaze_with_chest_framing_and_intersected_limits(direction, expected):
    f, robot, t = following()
    points = []
    robot.gaze_answer = lambda u, v: (points.append((u, v)) or direction)
    assert turn(f, t)
    assert np.asarray(points) == pytest.approx(np.array([(0.3, 0.5), (0.31, 0.5)]))
    assert robot.gazes == [('gaze', *expected)]
    assert robot.gaze_settings == (10.0, {'yaw': (-25.0, 25.0), 'pitch': (-5.0, 12.0)})
    assert robot.calls[0] == 'start_gaze'
    assert not any(name.startswith(('look_at', 'goto', 'hold_head')) for name in robot.calls)
    assert face_follower(robot, {'follow_face': False}) is None


def test_watch_settles_confirms_fresh_boxes_and_uses_degrees_from_the_measured_start(caplog):
    robot = FakeRobot()
    robot.measured_gaze = (15.0, 5.0)
    f, robot, t = following(robot)
    robot.gaze_answer = (17.0, 5.0)
    assert not turn(f, t)  # 2 degrees from where it started, not 17 degrees from the front
    robot.gaze_answer = (-10.0, 4.0)
    robot.gaze_busy = True
    t[0] = 2.0
    assert not f.update(box(0.2))
    robot.gaze_busy = False
    t[0] = 2.7
    assert not f.update(box(0.21))
    t[0] = 3.0
    assert not f.update(box(0.21))  # stale identity frame
    assert not f.update(box(0.22))  # first fresh frame
    with caplog.at_level(logging.INFO):
        assert f.update(box(0.23))
    assert len(robot.gazes) == 1
    assert sum('[FOLLOW] turn' in r.message for r in caplog.records) == 1
    assert not f.update(box(0.24))  # just turned: settle again
    t[0] = 4.0
    robot.gaze_answer = (-9.0, 4.0)
    assert not f.update(box(0.25))  # degree deadband


@pytest.mark.parametrize('failure', ['refused', 'error', 'nonfinite', 'no_camera'])
def test_the_first_failed_turn_latches_until_the_next_start(failure):
    f, robot, t = following()
    robot.gaze_answer = (15.0, 5.0)
    if failure == 'refused':
        robot.gaze_refused = True
    elif failure == 'error':
        robot.gaze_error = RuntimeError('motor error')
    elif failure == 'nonfinite':
        robot.gaze_answer = (math.nan, 0)
    else:
        robot.gaze_none = True
    assert not turn(f, t)
    assert f.latched
    calls = list(robot.calls)
    robot.gaze_refused, robot.gaze_error, robot.gaze_none = False, None, False
    robot.gaze_answer = (15, 5)
    assert not turn(f, t, 10)
    assert robot.calls == calls
    f.start()
    assert turn(f, t, 12)


def test_failed_placement_is_not_retried_and_lost_face_releases_once():
    robot = FakeRobot()
    robot.gaze_refused = True
    f, robot, t = following(robot)
    assert f.latched
    robot.gaze_refused = False
    assert not turn(f, t)
    assert robot.calls == ['start_gaze']
    f.start()
    assert turn(f, t, 3)
    t[0] = 9
    assert f.update(None)
    assert not f.update(None)
    assert robot.gazes[-1] == ('release_gaze',)


@pytest.mark.parametrize('initial', [(18.0, -4.0), (-22.0, 10.0), (40.0, -5.0), (0.0, 0.0)])
def test_stream_takes_over_measured_pose_without_centring_and_caps_turn_and_release(initial):
    script = Clocked([(1.0, lambda stream: stream.set_gaze(-80, -40)),
                      (8.0, lambda stream: stream.clear_gaze())])
    stream = script.stream
    stream.halt()
    assert stream.place_gaze(*initial, Pose(), max_speed=10.0, limits=MEDICINE_GAZE_LIMITS)
    assert wait_for(lambda: not stream.moving, timeout=5)
    # A centred stream can end immediately; cue the turn explicitly in that case.
    if initial == (0.0, 0.0):
        stream.set_gaze(-80, -40)
        assert wait_for(lambda: not stream.moving, timeout=5)
    assert script.sent[0][1] == Pose(yaw=initial[0], pitch=initial[1])
    assert any(p.yaw == -25 and p.pitch == -5 for _, p in script.sent)
    assert script.sent[-1][1] == Pose()
    speeds, accels = turn_rates(script.sent)
    assert max(speeds) <= 10.0 + 1e-6
    assert max(speeds) > 9.9
    assert max(accels) <= GAZE_MAX_ACCEL_DEG + 1e-6
    for _, p in script.sent:
        assert -25 <= p.yaw <= max(25, initial[0])
        assert -5 <= p.pitch <= 12
    stream.placed()  # an ensuing chat gets the original defaults
    assert stream._gaze_max_speed == GAZE_MAX_SPEED_DEG == 15
    assert stream._gaze_limit == gestures.GAZE_LIMITS


@pytest.mark.parametrize('initial', [(18, -4), (40, -5)])
def test_facade_handoff_preserves_full_measured_first_pose_and_the_next_goto_runs(initial):
    mini = GazeMini()
    robot = awake(mini)
    mini.head = head_pose(*initial, roll_deg=2)
    mini.head[:3, 3] = [0.001, -0.002, 0.003]
    before = mini.head.copy()
    count = len(mini.log)
    try:
        assert robot.start_gaze(max_speed=10, limits=MEDICINE_GAZE_LIMITS) == pytest.approx(initial)
        assert wait_for(lambda: len(mini.targets()) > 0)
        assert np.allclose(mini.targets()[0]['head'], before)
        assert not any(name == 'goto_target' for name, _ in mini.log[count:])
        assert robot.release_gaze()
        robot.goto(head_pose(3, 2), duration=0.4)
        assert mini.names()[-1] == 'goto_target'
        assert not robot._gestures.moving
        assert moves.head_angles(mini.head)[:2] == pytest.approx((3, 2))
        robot.sleep()
        assert mini.names()[-1] == 'goto_sleep'
    finally:
        robot._gestures.halt()


@pytest.mark.parametrize('trouble', ['fault', 'disabled', 'unknown', 'backend', 'sag_latch', 'dancing', 'far', 'measure'])
@pytest.mark.usefixtures("motor_fault_check_on")
def test_measured_takeover_refuses_unsafe_pose_without_any_target(trouble):
    mini = GazeMini()
    robot = awake(mini)
    if trouble == 'fault':
        robot._motion_fault = MOTOR_ERROR
    elif trouble == 'disabled':
        mini.motors = 'disabled'
    elif trouble == 'unknown':
        mini.status_ok = False
    elif trouble == 'backend':
        mini.error = MOTOR_ERROR
    elif trouble == 'sag_latch':
        robot._gestures.stop_gaze('sagged')
    elif trouble == 'dancing':
        robot._dancing = True
    elif trouble == 'far':
        mini.head[:3, 3] = [0, 0, -0.05]
    else:
        mini.get_current_head_pose = lambda: (_ for _ in ()).throw(RuntimeError('no measurement'))
    count = len(mini.log)
    assert robot.start_gaze(max_speed=10, limits=MEDICINE_GAZE_LIMITS) is None
    assert not robot._gestures.moving
    assert len(mini.log) == count


@pytest.mark.parametrize('exit_state', ['MED_PROMPT', 'SEARCHING', 'AWAIT_FAMILY', 'WIND_DOWN', 'CHECKIN', 'SLEEP'])
def test_every_watch_exit_releases_the_gaze(exit_state):
    h = waiting()
    f = face_follower(h.robot, {})
    f.clock = h.clock.monotonic
    h.slot.follow = f
    h.slot.state = 'MED_PROMPT'
    h.robot.measured_gaze = (16, 5)
    before = list(h.robot.calls)
    h.slot._go('WATCHING')
    assert h.robot.calls[len(before):] == ['start_gaze']
    h.slot._go(exit_state)
    assert not f.active
    assert h.robot.gazes == [('release_gaze',)]


@pytest.mark.parametrize('ending', ['cheer', 'sleep', 'finish'])
def test_watch_releases_before_cheer_sleep_or_stop(ending):
    h = waiting()
    h.slot.state = 'WATCHING'
    h.slot.follow = face_follower(h.robot, {})
    h.slot.follow.clock = h.clock.monotonic
    h.slot.follow.start()
    h.robot.calls.clear()
    if ending == 'cheer':
        asyncio.run(h.slot._cheer())
        assert h.robot.calls.index('release_gaze') < next(i for i, c in enumerate(h.robot.calls) if c.startswith('goto:'))
    elif ending == 'sleep':
        asyncio.run(h.slot._robot('sleep'))
        assert h.robot.calls.index('release_gaze') < h.robot.calls.index('sleep')
    else:
        h.slot._finish('stopped')
        assert h.robot.calls.count('release_gaze') == 1
    assert not h.slot.follow.active


def test_a_dose_watch_never_looks_at_a_visitor():
    h = waiting()
    seen = []
    h.slot.follow = types.SimpleNamespace(resume=lambda: None, update=lambda b, now: seen.append(b))
    for latest in ({'identity_status': 'verified', 'target_box': box()}, {'identity_status': 'unknown'}):
        asyncio.run(h.slot._follow_face({**latest, 'look_box': [0.1, 0.25, 0.2, 0.3]}, 1.0))
    assert seen == [box(), None]


def test_watch_only_uses_verified_boxes_and_resettles_after_candidate():
    h = waiting()
    f = h.slot.follow = face_follower(h.robot, {})
    f.clock = h.clock.monotonic
    f.start()
    h.robot.gaze_answer = (20, 5)
    now = h.clock.monotonic()
    async def update(at, x, **kw):
        h.clock.t = now + at
        await h.slot._follow_face({'identity_status': 'verified', 'target_box': box(x), **kw}, now + at)
    asyncio.run(update(1, 0.1, identity_status='unknown'))
    assert not h.robot.gazes
    asyncio.run(update(2, 0.2, candidate=True))
    assert f.paused
    asyncio.run(update(3, 0.3))
    assert not f.paused and not h.robot.gazes
    asyncio.run(update(4, 0.31))
    asyncio.run(update(4.5, 0.32))
    assert h.robot.gazes == [('gaze', 20, 5)]


def test_takeover_exception_does_not_widen_ordinary_gaze_limits():
    # A target can overshoot briefly when it is reversed while moving; only a measured entry may be outside.
    assert gestures.with_gaze(Pose(), (26, -11)) == Pose(yaw=25, pitch=-10)
    assert gestures.with_gaze(Pose(), (26, -6), limits=MEDICINE_GAZE_LIMITS) == Pose(yaw=25, pitch=-5)
    assert gestures.with_gaze(Pose(), (40, -5), limits=MEDICINE_GAZE_LIMITS, entering=True) == Pose(yaw=40, pitch=-5)


def test_medicine_framing_retains_the_chest_without_upward_creep():
    class Camera(FakeRobot):
        pitch, focal = 0.0, 0.8

        def gaze_angles(self, u, v):
            return 0.0, math.degrees(self.pitch + math.atan((v - 0.5) / self.focal))

        def set_gaze(self, yaw, pitch):
            self.pitch = math.radians(pitch)
            return super().set_gaze(yaw, pitch)

        def image_y(self, angle):
            return 0.5 + self.focal * math.tan(angle - self.pitch)

    camera = Camera()
    f, _, t = following(camera)
    face_angle = math.atan((0.21 - 0.5) / camera.focal)
    chest_angle = math.atan((0.85 - 0.5) / camera.focal)
    for second in range(1, 9):
        t[0] = second
        f.update([0.4 + second * 0.001, camera.image_y(face_angle) - 0.1, 0.2, 0.2])
        assert 0.2 < camera.image_y(face_angle) < 0.4
        assert 0.5 < camera.image_y(chest_angle) < 0.95
    assert f.moves == 1


def test_watch_streams_smooth_gaze_with_checkin_gestures_off(monkeypatch):
    """The robot's actual settings: medicine gaze stays on, chat gaze waits for a chat, and other body language stays off.
    Exercise the real facade and gesture stream against the fake SDK, with target timing on a fake clock."""
    settings = {'follow_face': True, 'checkin_gestures': False, 'follow_face_chat': True, 'idle_moves': True}
    mini = GazeMini()
    robot = awake(mini)
    follower = face_follower(robot, settings)
    assert follower is not None
    assert face_follower(robot, {**settings, 'follow_face': False}) is None
    assert chat_follower(robot, settings) is not None
    h = Harness(make_task([dose(1)]), robot=robot, follow=follower,
                chat_follow=chat_follower(robot, settings), gestures=settings['checkin_gestures'],
                idle_moves=settings['idle_moves'])
    follower.clock = h.clock.monotonic
    stream = robot._gestures
    monkeypatch.setattr(stream, 'clock', h.clock.monotonic)
    sent, other_motion = [], []
    send = stream._send
    release_at = [None]

    def record(pose):
        sent.append((h.clock.monotonic(), pose))
        send(pose)  # ReachyRobot._send_gesture -> the SDK's set_target, with its normal fault checks

    def advance(seconds):
        h.clock.t += seconds
        if release_at[0] is not None and h.clock.monotonic() >= release_at[0]:
            release_at[0] = None
            robot.release_gaze()  # end the fake-clock stream after it has reached and held the patient's gaze

    monkeypatch.setattr(stream, '_send', record)
    monkeypatch.setattr(stream, '_sleep', advance)
    monkeypatch.setattr(robot, 'gesture', lambda mode: other_motion.append(('gesture', mode)))
    monkeypatch.setattr(robot, 'idle_move', lambda *args: other_motion.append(('idle', args)))
    mini.log.clear()
    try:
        h.slot._go('WATCHING')
        assert wait_for(lambda: not stream.moving)  # measured neutral pose: one still target, then rest
        assert sent[0][1] == Pose()
        assert not h.slot.gestures and not h.slot.idle.enabled and not h.slot.chat_follow.active
        h.slot._gesture('think')
        h.slot._gesture('speak')
        h.slot._idle_tick()
        for second in range(200):
            h.slot.idle.tick(h.clock.monotonic() + second, quiet=True)
        assert other_motion == [] and h.slot.idle.played == []

        mini.answer = head_pose(20, 8)
        h.clock.t += 1.0
        asyncio.run(h.slot._follow_face({'identity_status': 'verified', 'target_box': box()}, h.clock.t))
        assert follower.moves == 0  # first fresh box only
        h.clock.t += 0.5
        release_at[0] = h.clock.monotonic() + 4.0
        asyncio.run(h.slot._follow_face({'identity_status': 'verified', 'target_box': box(0.11)}, h.clock.t))
        assert wait_for(lambda: not stream.moving, timeout=5)
        assert follower.moves == 1 and follower.latched is None
        assert any((p.yaw, p.pitch) == pytest.approx((20, 8)) for _, p in sent)
        assert len(mini.targets()) > 50 and set(mini.names()) == {'set_target'}  # never a goto or enable_motors
        speeds, accels = turn_rates(sent)
        assert 9.9 < max(speeds) <= MEDICINE_GAZE_SPEED + 1e-6
        assert max(accels) <= GAZE_MAX_ACCEL_DEG + 1e-6
        for _, pose in sent:
            assert -25 <= pose.yaw <= 25 and -5 <= pose.pitch <= 12
            assert pose._replace(yaw=0, pitch=0) == Pose()  # no speaking antennas, thinking sway or idle overlay
        assert other_motion == [] and not h.slot.chat_follow.active and h.slot.follow_task is None
    finally:
        follower.stop()
        stream.halt()
