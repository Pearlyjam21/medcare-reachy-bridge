"""Reachy's body language in a check-in conversation: it visibly thinks while a reply is being prepared, and its
antennas stay lively while it speaks.

One thread streams targets: small offsets from the neutral pose, at GESTURE_HZ (MOVE_HZ while a recorded move plays).
Every motion fades in and out over FADE_SECONDS, so one motion flows into the next and the robot comes back to the
neutral pose without a jump (the servos have no speed limit of their own: the daemon sends each target straight to
them). Each offset is clamped to LIMITS whatever the mix, or to MOVE_LIMITS while the recorded move plays.

Thinking starts with Pollen's recorded "inquiring3" move (moves.py: played as offsets from its first frame, without
its sound), then flows from its last frame into a slow sway until Reachy speaks. It plays at most once every
MOVE_AGAIN_SECONDS. Cut short (Reachy starts speaking, or the patient goes on talking), it fades out over
MOVE_FADE_SECONDS and slows down as it does (it plays at the square of its fade level's speed), so a cut at any
moment moves no part faster than the recording itself does. (A plain 0.5 s fade, cut while the move lowers its
antenna at the recording's 280°/s, made 430°/s.) Speaking moves the antennas only.

A stream's first target is where the robot is, so a stream only starts from where it knows the robot is: after a
goto put it in the neutral pose (`placed()`), and only if it is measured there or close to it (`start_from()`).
Measured near the neutral pose, the first target is that pose itself; a little further (the head sank a few degrees),
the first target is the pose measured, and the stream eases back to the neutral pose over RECENTER_SECONDS, under the
motion. A goto elsewhere (`halt()` must come first: while a goto runs, the daemon ignores every target), a stream
that ended early (motors off, the daemon gone) and a robot measured far from that pose (the motors switched off and
on while it was still, a hand holding the head) all stop motion until the next `placed()`.

Small idle movements (`idle_move()`, 0.18.2) ride on the same stream as an overlay, like a little reaction: never a
goto or a recorded move of the SDK. They start only from rest at the neutral pose itself, and stop at once on a motor
fault (`fault()`).

The gaze (`set_gaze()`, 0.18.5: the chat's face following, bridge/follow.py ChatFollower) is a base turn of the head,
yaw and pitch only (no body turn, no shift), under everything else: the motions, postures, reactions, footing and idle
moves are clamped to their own limits as before and then added to it, and the sum is clamped to GAZE_LIMITS. The
gaze the stream shows moves toward the one asked for at GAZE_MAX_SPEED_DEG at most, speeding up and slowing down at
GAZE_MAX_ACCEL_DEG at most (`gaze_step`), so a new aim never jumps; the first target of a stream is the gaze it shows.
The stream runs while the gaze is away from the front or moving, and ends only once it is back there with nothing
else wanted; no idle move plays meanwhile. Where a stream starts from (`start_from()`) is measured against the gaze it
shows, not the neutral pose. `halt()` keeps the gaze asked for; `placed()` (the head truly at the front after a goto)
sets the gaze shown to the front and turns back to the one asked for, at the same pace. At every check
(READY_CHECK_SECONDS) while the gaze is away from the front or moving, a motor fault (`fault()`), motors not known to be
on (`motors_enabled()`: unknown counts as off here), or, only with GAZE_SAG_CHECK (off since 7 Dec 2026), the head
measured more than GAZE_SAG_DEG from where the stream
sent it at GAZE_SAG_CHECKS checks in a row (`measure()`: a limp or held head) ends the stream at once, without a target
more: the gaze is dropped and refused (`gaze_off`) until `allow_gaze()` (the robot's next successful wake). Nothing
here ever moves the head back to the front after such a fault. A sag is reported on (`on_sag`): the robot facade
counts it as a motor fault for every motion. Every other stream too ends at its check on a motor fault (`fault()`).

Medicine (0.18.30) uses place_gaze after the facade validates the measured pose: no centring goto. Its narrower
limits and 10 degrees/s cap last through release; placed() restores the chat defaults. A search pose outside
those limits eases inward, starting exactly where measured, rather than jumping to the boundary.
"""

import logging
import math
import threading
import time
from typing import NamedTuple

log = logging.getLogger(__name__)

GESTURE_HZ = 25.0          # targets per second; the daemon's control loop runs at 50 Hz
MOVE_HZ = 50.0             # while the recorded move plays: its own frame rate, so no step is larger than recorded
FADE_SECONDS = 0.5         # every motion fades in and out over this long
MOVE_FADE_SECONDS = 0.75   # ... except thinking while its recorded move plays, which fades out over this long
RECENTER_SECONDS = 0.9    # from a pose measured a little off neutral, the stream eases back to it over this long
MOVE_AGAIN_SECONDS = 10.0  # thinking again sooner than this after the move started goes straight to the sway
READY_CHECK_SECONDS = 1.0  # how often the stream checks that the motors are on
MODES = ("think", "speak")
# A sustained posture under the motions, for what the conversation carries (set_affect; live.py's `express` from the
# server): "concern" while the patient is sad or worried, "joy" at good news. It fades in and out over
# AFFECT_FADE_SECONDS, slower than a motion, and stays until the server lifts it, so Reachy keeps a caring tilt
# through its own reply and the patient's next words, instead of one short animation.
AFFECTS = ("concern", "joy")
AFFECT_FADE_SECONDS = 1.5
# Concern (degrees): the head sinks and tilts a little, looking down, the antennas droop (right +, left -: the
# emote presets' droop, reachy_hardware.py) and breathe slowly; the head settles 3 mm lower.
CONCERN_PITCH, CONCERN_ROLL, CONCERN_Z = 6.0, 5.0, -3.0
CONCERN_ANTENNA, CONCERN_BREATH, CONCERN_BREATH_HZ = 14.0, 1.5, 0.12
# Joy: the antennas perk up (right -, left +) and bounce for JOY_BOUNCE_SECONDS, the head lifts a little.
JOY_PITCH, JOY_Z, JOY_ANTENNA = -3.0, 3.0, -16.0
JOY_BOUNCE, JOY_BOUNCE_HZ, JOY_BOUNCE_SECONDS = 7.0, 1.4, 2.5

# Little reactions to side talk (pulse; live.py's `react` from the server's attention gate, 0.15.1): one short movement,
# about a second, that starts and ends at rest (a sin² envelope: no jump at either end), so it needs no fade. HRI:
# a peripheral robot reacting to the sound of a conversation (Kip1, Hoffman 2015), small and silent, never joining in.
PULSES = ("giggle", "bob", "perk", "sway", "soften")
PULSE_SECONDS = {"giggle": 1.2, "bob": 1.2, "perk": 1.4, "sway": 1.6, "soften": 2.5}
# The bystander posture (set_footing; live.py's `footing`): while people talk to each other, the head turns a little
# toward them (side -1 or 1; 0: no turn) and lowers a touch, the antennas relax. It fades like a posture and lifts at
# once when someone speaks to 小慈 (HRI: a robot's gaze shapes who takes part, Mutlu 2009).
FOOTING_YAW, FOOTING_PITCH, FOOTING_ANTENNA, FOOTING_FADE_SECONDS = 4.0, 1.5, 6.0, 1.5
# Small idle movements (idle_move, 0.18.2; bridge/idle.py decides when): while 小慈 is awake in a chat, or waits for
# family's answer, and nobody talks, one calm movement now and then, so it looks alive instead of frozen. Each starts
# and ends at rest (a sin² envelope: no jump and no speed at either end) and is far smaller and slower than the
# speaking gesture: within IDLE_LIMITS (antennas 5°, head 3°, no body, no shift), under 9°/s. One starts only from
# rest: nothing else in the stream, and the robot measured at the neutral pose itself (never easing back from a pose a
# little off it). Cut short (Reachy speaks, another motion is asked for, calm()), it fades out over IDLE_FADE_SECONDS.
IDLES = ("twitch", "tilt", "breath", "glance")
IDLE_SECONDS = {"twitch": 1.8, "tilt": 4.0, "breath": 5.0, "glance": 3.5}
IDLE_FADE_SECONDS = 0.5
IDLE_LIMITS = {"roll": 3.0, "pitch": 3.0, "yaw": 3.0, "body_yaw": 0.0, "right": 5.0, "left": 5.0,
               "x": 0.0, "y": 0.0, "z": 0.0}

# Thinking (degrees): the head tilts and looks a little up, the whole robot turns slowly to and fro, and the
# antennas swing in mirror (Pollen's "breathing" pattern, slower).
THINK_ROLL, THINK_PITCH = 7.0, -4.0
THINK_TURN, THINK_TURN_HZ = 4.0, 0.15
THINK_ANTENNA, THINK_ANTENNA_HZ = 12.0, 0.3
# Speaking: antennas only, a little quicker and out of step with each other.
SPEAK_ANTENNA, SPEAK_ANTENNA_HZ = 8.0, 0.7
# Hard limits on each offset from the neutral pose (degrees; the head's position in mm) for the sway and speaking.
LIMITS = {"roll": 10.0, "pitch": 10.0, "yaw": 8.0, "body_yaw": 5.0, "right": 20.0, "left": 20.0,
          "x": 0.0, "y": 0.0, "z": 4.0}
# The same while the recorded move plays. Its offsets from its first frame: head roll -6..17°, pitch -6..4°,
# yaw -7..1°, body 0, right antenna 0, left antenna 0..100°, head position within 5 mm.
MOVE_LIMITS = {"roll": 20.0, "pitch": 10.0, "yaw": 10.0, "body_yaw": 5.0, "right": 20.0, "left": 110.0,
               "x": 6.0, "y": 6.0, "z": 6.0}
# The gaze (0.18.5, the user's limits of 16 Nov 2026): the head's own yaw and pitch only, never the body (body_yaw 0)
# and never a shift. The sum of the gaze and every other offset stays within GAZE_LIMITS (degrees, (low, high); a
# positive pitch looks down, as in media.head_pose: up to 10° up, 12° down). 10° up again from 0.18.8: 0.18.7 allowed
# 25° up (for the user's "it cannot track up" of 16 Nov 2026 23:47, a face 17-24° above the head), and at 20° up the
# head lagged 8.4° behind the stream at 2 checks in a row, so the sag latch (GAZE_SAG_DEG) stopped all motion (17 Nov
# 2026 00:02:37). It turns at GAZE_MAX_SPEED_DEG at most
# and changes speed at GAZE_MAX_ACCEL_DEG at most; a target that comes late moves it by GAZE_MAX_STEP_SECONDS' worth at
# most.
GAZE_LIMITS = {"yaw": (-25.0, 25.0), "pitch": (-10.0, 12.0)}
GAZE_MAX_SPEED_DEG = 15.0    # °/s
GAZE_MAX_ACCEL_DEG = 45.0    # °/s²
GAZE_MAX_STEP_SECONDS = 0.1
GAZE_ARRIVED_DEG = 1e-6      # this close to the gaze asked for, it is there
# The sag check while the gaze is on: the head measured further than GAZE_SAG_DEG (yaw or pitch) from the last target
# sent, at GAZE_SAG_CHECKS checks in a row (READY_CHECK_SECONDS apart), ends the stream. The robot measured a steady
# ~4.8° off the neutral pose with its motors on (16 Nov 2026), well inside it.
GAZE_SAG_DEG = 8.0
GAZE_SAG_CHECKS = 2
# The user removed the sag check on 7 Dec 2026 ("is there anyway to turn off the safety it keeps tripping at its own
# movements"): with check-in gestures back on it tripped in every chat (13.4°, 9.1° and 9.5° from the target, during
# 小慈's own thinking move, talking bob and face following) and then refused every motion until the next wake, the
# sleep move included, so 小慈 stayed standing after goodbye. False: a head off its target never ends the stream; a
# motor fault the daemon reports and motors not known to be on still do (_gaze_trouble). True brings the check back.
GAZE_SAG_CHECK = False
NO_GAZE = (0.0, 0.0)


class Pose(NamedTuple):
    """Offsets from the neutral pose: head roll, pitch and yaw in degrees (world frame), body yaw, the antennas
    (degrees), and the head's position in mm (x forward, y left, z up)."""
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    body_yaw: float = 0.0
    right: float = 0.0
    left: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


def pattern(mode: str, t: float) -> Pose:
    """A motion at full strength, `t` seconds into the stream."""
    if mode == "think":
        turn = THINK_TURN * math.sin(2 * math.pi * THINK_TURN_HZ * t)
        swing = THINK_ANTENNA * math.sin(2 * math.pi * THINK_ANTENNA_HZ * t)
        # The head target is in the world frame: turning it with the body turns the whole robot.
        return Pose(THINK_ROLL, THINK_PITCH, turn, turn, swing, -swing)
    if mode == "speak":
        phase = 2 * math.pi * SPEAK_ANTENNA_HZ * t
        return Pose(right=SPEAK_ANTENNA * math.sin(phase), left=SPEAK_ANTENNA * math.sin(phase + math.pi / 2))
    raise ValueError(f"unknown gesture {mode}")


def affect_pattern(affect: str, t: float) -> Pose:
    """The posture at full strength, `t` seconds after it was asked for."""
    if affect == "concern":
        breath = CONCERN_BREATH * math.sin(2 * math.pi * CONCERN_BREATH_HZ * t)
        return Pose(roll=CONCERN_ROLL, pitch=CONCERN_PITCH + breath, right=CONCERN_ANTENNA, left=-CONCERN_ANTENNA,
                    z=CONCERN_Z)
    if affect == "joy":
        # The bounce dies away over JOY_BOUNCE_SECONDS, then the antennas simply stay up
        bounce = JOY_BOUNCE * max(0.0, 1 - t / JOY_BOUNCE_SECONDS) * math.sin(2 * math.pi * JOY_BOUNCE_HZ * t)
        return Pose(pitch=JOY_PITCH, right=JOY_ANTENNA - bounce, left=-JOY_ANTENNA + bounce, z=JOY_Z)
    raise ValueError(f"unknown affect {affect}")


def pulse_pattern(variant: str, t: float) -> Pose:
    """A little reaction, `t` seconds into it: zero before 0 and from PULSE_SECONDS[variant] on (antennas: right -,
    left + perk up; right +, left - droop; positive pitch looks down)."""
    if variant not in PULSES:
        raise ValueError(f"unknown reaction {variant}")
    duration = PULSE_SECONDS[variant]
    if not 0.0 <= t < duration:
        return Pose()
    envelope = math.sin(math.pi * t / duration) ** 2
    if variant == "giggle":     # the antennas quiver against each other, the head rocks a little
        wiggle = 6.0 * math.sin(2 * math.pi * 4.0 * t)
        return Pose(roll=2.0 * envelope * math.sin(2 * math.pi * 2.0 * t), right=envelope * wiggle,
                    left=envelope * wiggle)
    if variant == "bob":        # two small nods, the antennas up a little
        return Pose(pitch=2.5 * envelope * math.sin(2 * math.pi * 2.5 * t), right=-5.0 * envelope,
                    left=5.0 * envelope)
    if variant == "perk":       # the antennas perk up, the head lifts a touch
        return Pose(pitch=-2.0 * envelope, right=-10.0 * envelope, left=10.0 * envelope)
    if variant == "sway":       # a slow happy sway
        return Pose(roll=3.0 * envelope * math.sin(2 * math.pi * 1.2 * t),
                    body_yaw=1.5 * envelope * math.sin(2 * math.pi * 0.6 * t))
    if variant == "soften":     # sad talk nearby: the antennas droop and the head lowers, slowly, then back
        return Pose(pitch=2.5 * envelope, right=8.0 * envelope, left=-8.0 * envelope)
    raise ValueError(f"unknown reaction {variant}")


def footing_pattern(side: int) -> Pose:
    """The bystander posture at full strength."""
    return Pose(pitch=FOOTING_PITCH, yaw=FOOTING_YAW * side, right=FOOTING_ANTENNA, left=-FOOTING_ANTENNA)


def idle_pattern(variant: str, t: float, side: int = 1) -> Pose:
    """A small idle movement `t` seconds into it, toward `side` (1: the robot's left, -1: its right): zero before 0 and
    from IDLE_SECONDS[variant] on, always within IDLE_LIMITS (antennas: right -, left + perk up; positive roll tilts
    the head to the left, positive yaw turns it left, negative pitch lifts it)."""
    if variant not in IDLES:
        raise ValueError(f"unknown idle move {variant}")
    if side not in (-1, 1):
        raise ValueError(f"unknown side {side}")
    duration = IDLE_SECONDS[variant]
    if not 0.0 <= t < duration:
        return Pose()
    envelope = math.sin(math.pi * t / duration) ** 2
    if variant == "twitch":     # one antenna lifts a little and comes back
        pose = Pose(left=5.0 * envelope) if side > 0 else Pose(right=-5.0 * envelope)
    elif variant == "tilt":     # the head tilts a little to one side, the antennas lift a touch
        pose = Pose(roll=2.5 * side * envelope, right=-1.5 * envelope, left=1.5 * envelope)
    elif variant == "breath":   # a slow breath: the head lifts a touch and the antennas rise together
        pose = Pose(pitch=-1.5 * envelope, right=-3.0 * envelope, left=3.0 * envelope)
    else:                       # glance: a small look aside and back
        pose = Pose(roll=0.8 * side * envelope, yaw=3.0 * side * envelope)
    return Pose(*(max(-IDLE_LIMITS[name], min(IDLE_LIMITS[name], value)) for name, value in zip(Pose._fields, pose)))


def smooth(level: float) -> float:
    """0..1 -> 0..1, starting and ending with zero speed (smoothstep)."""
    return level * level * (3 - 2 * level)


def min_jerk(share: float) -> float:
    """0..1 -> 0..1, starting and ending with zero speed and acceleration (the SDK's goto profile)."""
    share = min(1.0, max(0.0, share))
    return share ** 3 * (10 - 15 * share + 6 * share * share)


def blend(a: Pose, b: Pose, weight: float) -> Pose:
    return Pose(*((1 - weight) * x + weight * y for x, y in zip(a, b)))


def thinking(move, since_move: float | None, t: float) -> Pose | None:
    """The thinking motion while its recorded move is involved, or None once only the sway is left (also when no
    move plays this time).

    `since_move`: how far into the move it is, in seconds of the recording (None: not playing); `t`: the stream's
    time, which the sway follows. The move from its first frame (exactly the neutral pose), then FADE_SECONDS from
    its last frame into the sway.
    """
    if move is None or since_move is None or since_move >= move.duration + FADE_SECONDS:
        return None
    if since_move < move.duration:
        return move.at(since_move)
    return blend(move.at(move.duration), pattern("think", t), smooth((since_move - move.duration) / FADE_SECONDS))


def easing_back(origin: Pose, t: float) -> Pose:
    """How much of the way back to the neutral pose is still to go `t` seconds into a stream that started at
    `origin` (offsets from that pose): all of it at first, none from RECENTER_SECONDS on."""
    left = 1.0 - min_jerk(t / RECENTER_SECONDS)
    return Pose(*(left * value for value in origin))


def mix(levels: dict, t: float, motions: dict | None = None, limits: dict = LIMITS,
        affect: tuple[str, float, float] | None = None, extras: tuple = ()) -> Pose:
    """The motions weighted by their fade levels; all levels at 0 is exactly the neutral pose. `motions` gives a
    mode's pose at this moment in place of its pattern (the thinking move). `affect`: (posture, its level, seconds
    since it was asked for), added under the motions. `extras`: poses added as they are (a little reaction, the
    bystander posture already weighted by its fade); the sum is still clamped to `limits`."""
    total = [0.0] * len(Pose._fields)
    for mode, level in levels.items():
        if level > 0:
            weight = smooth(level)
            motion = (motions or {}).get(mode)
            for i, value in enumerate(pattern(mode, t) if motion is None else motion):
                total[i] += weight * value
    if affect is not None and affect[1] > 0:
        weight = smooth(affect[1])
        for i, value in enumerate(affect_pattern(affect[0], affect[2])):
            total[i] += weight * value
    for extra in extras:
        for i, value in enumerate(extra):
            total[i] += value
    return Pose(*(max(-limits[name], min(limits[name], value)) for name, value in zip(Pose._fields, total)))


def clamp_gaze(yaw: float, pitch: float, *, limits=GAZE_LIMITS) -> tuple[float, float]:
    """A head yaw and pitch (degrees) within GAZE_LIMITS."""
    (yaw_low, yaw_high), (pitch_low, pitch_high) = limits["yaw"], limits["pitch"]
    return max(yaw_low, min(yaw_high, float(yaw))), max(pitch_low, min(pitch_high, float(pitch)))


def with_gaze(pose: Pose, gaze: tuple[float, float], *, limits=GAZE_LIMITS, entering: bool = False) -> Pose:
    """`pose` (offsets already clamped to their limits) turned by the gaze (yaw, pitch), the sum within GAZE_LIMITS.
    Without a gaze, nothing changes: LIMITS and MOVE_LIMITS lie within GAZE_LIMITS."""
    # A measured takeover may start outside the limits (the search swept to 40 degrees). Only the
    # already shown angle may lie outside: ease inward at the gaze's pace, never snap to the boundary.
    bounds = ({name: (min(limits[name][0], angle), max(limits[name][1], angle))
               for name, angle in zip(("yaw", "pitch"), gaze)} if entering else limits)
    yaw, pitch = clamp_gaze(pose.yaw + gaze[0], pose.pitch + gaze[1], limits=bounds)
    return pose._replace(yaw=yaw, pitch=pitch)


def _stop_speed(distance: float, dt: float) -> float:
    """The fastest speed (°/s) for this step from which slowing by GAZE_MAX_ACCEL_DEG every step of `dt` stops within
    `distance` degrees, this step included: the speeds s, s - a·dt, s - 2a·dt ... cover dt·(m+1)·s - a·dt²·m(m+1)/2,
    for m whole steps of slowing."""
    if distance <= 0.0 or dt <= 0.0:
        return 0.0
    q, u = distance / dt, GAZE_MAX_ACCEL_DEG * dt
    m = int(max(0.0, -0.5 + math.sqrt(0.25 + 2 * q / u)))
    for k in (m, m - 1, m + 1, m - 2, m + 2):
        if k >= 0:
            speed = (q + u * k * (k + 1) / 2) / (k + 1)
            if k * u - 1e-9 <= speed <= (k + 1) * u + 1e-9:
                return speed
    return min(q, u)


def gaze_step(shown: tuple[float, float], speed: tuple[float, float], goal: tuple[float, float],
              dt: float, max_speed: float = GAZE_MAX_SPEED_DEG) -> tuple[tuple[float, float], tuple[float, float]]:
    """One step of `dt` seconds of the gaze shown toward the gaze asked for: (gaze shown, its speed in °/s), both
    (yaw, pitch). The turn's speed stays within GAZE_MAX_SPEED_DEG and changes by at most GAZE_MAX_ACCEL_DEG·dt a step
    (a new aim while it turns slows it first), and it stops on the aim without passing it (with steps of uneven
    length its last step may slow it a little more sharply)."""
    dt = max(0.0, min(dt, GAZE_MAX_STEP_SECONDS))
    dx, dy = goal[0] - shown[0], goal[1] - shown[1]
    distance = math.hypot(dx, dy)
    if distance <= GAZE_ARRIVED_DEG and math.hypot(*speed) <= GAZE_MAX_ACCEL_DEG * dt + 1e-9:
        return goal, NO_GAZE
    if dt == 0.0:
        return shown, speed
    ux, uy = (dx / distance, dy / distance) if distance > 0 else (0.0, 0.0)
    wanted = min(GAZE_MAX_SPEED_DEG, max_speed, _stop_speed(distance, dt))
    change_x, change_y = ux * wanted - speed[0], uy * wanted - speed[1]
    change, most = math.hypot(change_x, change_y), GAZE_MAX_ACCEL_DEG * dt
    if change > most:
        change_x, change_y = change_x * most / change, change_y * most / change
    speed = (speed[0] + change_x, speed[1] + change_y)
    along = speed[0] * ux + speed[1] * uy
    if along * dt >= distance - GAZE_ARRIVED_DEG and along <= 2 * most:
        # This slow last step reaches the aim (or would pass it a little: steps of uneven length, the stream's real
        # clock): it stops there. With even steps the plan above lands exactly, at GAZE_MAX_ACCEL_DEG·dt at most. A
        # fast one (an aim moved close ahead of a turn under way) goes on, slows down and comes back.
        return goal, NO_GAZE
    return (shown[0] + speed[0] * dt, shown[1] + speed[1] * dt), speed


class Gestures:
    """Streams the current motion to `send(pose)` from one background thread, only while one is wanted.

    `set()`, `halt()` and `placed()` may be called from any thread and never wait for a motion. `ready()` says
    whether the motors are on. `start_from()`, asked before a stream's first target, says where that target must be:
    the robot's offsets from the neutral pose (`Pose()` when it is at that pose), or None when no motion may start
    from where it is. `move` is the recorded move thinking starts with (moves.RecordedMove), or None for the sway
    alone. A failing check or a failing `send` (the daemon gone) ends the stream with a warning. `fault()`, asked as
    often as `ready()` (0.18.5: by every stream; until then only while an idle move played), says whether the robot
    reports a motor fault: the stream then ends at once, before its first target when it has just started (an error
    counts as a fault).

    The gaze (0.18.5): `set_gaze()`, `clear_gaze()`, `stop_gaze()` and `allow_gaze()` never wait either. While it is
    away from the front, `start_from(base)` is asked with the gaze shown (a Pose of yaw and pitch) and answers relative
    to it; `motors_enabled()` (an error counts as off) and `measure()` (the head's measured (yaw, pitch); None: no sag
    check) are asked at every check while it is on. `on_sag(reason)` is called (from the stream's thread, after the
    stream has ended) when a sagged head ended the gaze: the robot facade notes it as a motor fault, so no goto,
    emote or recorded move runs from the sagged pose either (motors not on only end the gaze).
    """

    def __init__(self, send, *, ready=lambda: True, start_from=lambda: Pose(), move=None, clock=time.monotonic,
                 sleep=time.sleep, hz=GESTURE_HZ, move_hz=MOVE_HZ, fault=lambda: False, motors_enabled=lambda: True,
                 measure=None, on_sag=None):
        self._send, self._ready, self._start_from, self._move = send, ready, start_from, move
        self._fault, self._motors_enabled, self._measure, self._on_sag = fault, motors_enabled, measure, on_sag
        self.clock, self._sleep = clock, sleep
        self._period, self._move_period = 1.0 / hz, 1.0 / move_hz
        self._lock = threading.Lock()
        self._mode: str | None = None
        self._levels = dict.fromkeys(MODES, 0.0)
        self._affect: str | None = None          # the posture wanted (set_affect), kept across halts
        self._shown: str | None = None           # the posture the stream fades or holds now
        self._affect_level = 0.0
        self._affect_since: float | None = None  # when the shown posture was asked for (its pattern's t)
        self._thread: threading.Thread | None = None
        self._run_id = 0          # a stream sends only while its run is current: halt() starts a new one
        self._placed = False      # the robot is in the neutral pose, where every stream starts
        self._move_from: float | None = None   # when thinking last started the recorded move (clock time)
        self._move_time: float | None = None   # how far into it the stream is (it plays at the speed of its fade)
        self._pulse: tuple[str, float] | None = None   # a little reaction playing: (variant, when it started)
        self._petting = None   # (start time, permission callback); antennas in this same target stream
        self._footing: int | None = None         # the bystander posture wanted (its side), kept across halts
        self._footing_shown: int | None = None   # the one the stream fades or holds now
        self._footing_level = 0.0
        # an idle move playing: (variant, side, when it began: None until the stream's next target, its first)
        self._idle_move: tuple[str, int, float | None] | None = None
        self._idle_fade: float | None = None     # when it began to fade out (calm(), or another motion asked for)
        self._idle_held = False   # no idle move until the next placed(): the robot measured a little off neutral
        self._gaze_limit = GAZE_LIMITS
        self._gaze_entering = False   # only a measured takeover may ease inward from beyond the gaze limits
        self._gaze_settle_until = 0.0   # measured offsets still easing back after takeover
        self._gaze_max_speed = GAZE_MAX_SPEED_DEG
        self._gaze_origin: Pose | None = None   # exact measured offsets for a medicine takeover's first target
        self._gaze_goal = NO_GAZE     # the gaze asked for (yaw, pitch), kept across halts; NO_GAZE: the front
        self._gaze = NO_GAZE          # the gaze the stream shows (its last target's base); the front once placed
        self._gaze_speed = NO_GAZE    # how fast the gaze shown turns (°/s, yaw and pitch)
        self._gaze_off: str | None = None   # why the gaze is refused until allow_gaze() (a fault while it was on)

    @property
    def moving(self) -> bool:
        with self._lock:
            return self._thread is not None

    @property
    def placed_now(self) -> bool:
        """Whether motions may start: a goto put the robot in the neutral pose and nothing has taken it since."""
        with self._lock:
            return self._placed

    @property
    def gaze(self) -> tuple[float, float]:
        """The gaze the stream shows (yaw, pitch)."""
        with self._lock:
            return self._gaze

    @property
    def gaze_goal(self) -> tuple[float, float]:
        """The gaze asked for (yaw, pitch); NO_GAZE: the front."""
        with self._lock:
            return self._gaze_goal

    @property
    def gaze_moving(self) -> bool:
        """Whether the gaze shown is still on its way to the one asked for (also while a goto has the robot)."""
        with self._lock:
            return (self._gaze != self._gaze_goal or self._gaze_speed != NO_GAZE
                    or self.clock() < self._gaze_settle_until)

    @property
    def gaze_off(self) -> str | None:
        """Why the gaze is refused until the robot wakes again (allow_gaze), or None."""
        with self._lock:
            return self._gaze_off

    def set_gaze(self, yaw: float, pitch: float) -> bool:
        """Turn the head's base gaze toward (yaw, pitch) degrees (clamped to GAZE_LIMITS), at the gaze's own pace,
        under every other motion. Remembered across a halt: once placed, the stream turns there. False (nothing
        changes) while the gaze is refused (gaze_off), and for an angle that is not a finite number (clamp_gaze would
        make a NaN the limit's corner). Never waits."""
        if not (math.isfinite(yaw) and math.isfinite(pitch)):
            log.warning("[FOLLOW] gaze refused: yaw %r, pitch %r is not a direction", yaw, pitch)
            return False
        with self._lock:
            goal = clamp_gaze(yaw, pitch, limits=self._gaze_limit)
            if self._gaze_off is not None:
                return False
            self._gaze_goal = goal
            if goal != NO_GAZE:
                self._calm_locked()   # an idle move under way fades out
            if self._placed and self._thread is None and (goal != self._gaze or self._gaze_speed != NO_GAZE):
                self._start_locked()
            return True

    def clear_gaze(self) -> None:
        """Back to the front, at the gaze's own pace (a stream under way eases there); nothing moves while a goto has
        the robot. Never waits."""
        with self._lock:
            self._gaze_goal = NO_GAZE
            if self._placed and self._thread is None and (self._gaze != NO_GAZE or self._gaze_speed != NO_GAZE):
                self._start_locked()

    def stop_gaze(self, reason: str) -> None:
        """A fault while the gaze is on (the robot facade refused it): drop it, refuse it until allow_gaze(), and when
        the stream shows a gaze away from the front, end the stream now without a target more (nothing moves until the
        next placed()). Never moves the head back to the front. Never waits."""
        thread = None
        with self._lock:
            first = self._gaze_off is None
            if first:
                self._gaze_off = reason
            self._gaze_goal = NO_GAZE
            engaged = self._gaze != NO_GAZE or self._gaze_speed != NO_GAZE
            if engaged and self._thread is not None:
                self._run_id += 1
                thread, self._thread, self._mode, self._placed = self._thread, None, None, False
                self._clear_shown_locked()
        if first:
            log.warning("[FOLLOW] off until the robot wakes again: %s", reason)
        if thread is not None and thread is not threading.current_thread():
            thread.join(1.0)   # as halt(): no target after this returns

    def allow_gaze(self) -> None:
        """The robot woke up: the gaze may be asked for again."""
        with self._lock:
            reason, self._gaze_off = self._gaze_off, None
        if reason is not None:
            log.info("[FOLLOW] allowed again: the robot woke up (after: %s)", reason)

    def _gaze_engaged_locked(self) -> bool:
        return self._gaze_goal != NO_GAZE or self._gaze != NO_GAZE or self._gaze_speed != NO_GAZE

    def _clear_shown_locked(self) -> None:
        """What a stream that stopped showed: nothing of it is shown any more (the wanted posture and footing stay)."""
        self._levels = dict.fromkeys(MODES, 0.0)
        self._shown, self._affect_level, self._affect_since = None, 0.0, None
        self._pulse, self._footing_shown, self._footing_level = None, None, 0.0
        if self._petting is not None and self._petting[2] is not None:
            self._petting[2]()   # a halted/faulted stream also releases the reaction's cooldown owner
        self._petting = None
        self._idle_move, self._idle_fade = None, None
        self._gaze_speed = NO_GAZE

    def set(self, mode: str | None) -> None:
        """Fade into `mode` ("think" or "speak"), or back to the neutral pose (None). Ignored until `placed()`.

        Thinking starts with the recorded move, unless that started less than MOVE_AGAIN_SECONDS ago.
        """
        if mode is not None and mode not in MODES:
            raise ValueError(f"unknown gesture {mode}")
        with self._lock:
            if not self._placed:
                return
            if mode is not None:
                self._calm_locked()
            if mode == "think" and self._mode != "think" and self._move is not None:
                now = self.clock()
                if self._move_from is None or now - self._move_from >= MOVE_AGAIN_SECONDS:
                    self._move_from, self._move_time = now, 0.0
            self._mode = mode
            if mode is None or self._thread is not None:
                return
            self._start_locked()

    def set_affect(self, affect: str | None) -> None:
        """Fade into a sustained posture ("concern" or "joy") under the motions, or out of it (None). Remembered
        across a halt: it fades in again with the next motion once the robot is placed."""
        if affect is not None and affect not in AFFECTS:
            raise ValueError(f"unknown affect {affect}")
        with self._lock:
            self._affect = affect
            if affect is not None:
                self._calm_locked()
            if not self._placed or self._thread is not None:
                return
            if affect is not None or self._affect_level > 0:
                self._start_locked()

    def pulse(self, variant: str) -> None:
        """One little reaction (PULSES) over the motions. Ignored until `placed()`; a new one replaces one playing."""
        if variant not in PULSES:
            raise ValueError(f"unknown reaction {variant}")
        with self._lock:
            if not self._placed:
                return
            self._calm_locked()
            self._pulse = (variant, self.clock())
            if self._thread is None:
                self._start_locked()

    def set_footing(self, side: int | None) -> None:
        """Fade into the bystander posture turned to `side` (-1, 0 or 1), or out of it (None). Remembered across a
        halt, like the affect posture."""
        if side is not None and side not in (-1, 0, 1):
            raise ValueError(f"unknown side {side}")
        with self._lock:
            self._footing = side
            if side is not None:
                self._calm_locked()
            if not self._placed or self._thread is not None:
                return
            if side is not None or self._footing_level > 0:
                self._start_locked()

    def petting(self, allowed, *, finished=None) -> bool:
        """A bounded antenna-only overlay alongside chat gaze and gestures; never a second target writer."""
        with self._lock:
            if not self._placed or self._petting is not None or not self._check(allowed, unknown=False):
                return False
            self._calm_locked()
            self._petting = (self.clock(), allowed, finished)
            if self._thread is None:
                self._start_locked()
            return True

    def idle_move(self, variant: str, side: int = 1) -> bool:
        """One small idle movement (IDLES, toward `side`), only from rest: the robot placed, no idle move held back
        since (a pose measured a little off neutral), no stream running and nothing else wanted or shown. True when it
        started; never waits."""
        if variant not in IDLES:
            raise ValueError(f"unknown idle move {variant}")
        if side not in (-1, 1):
            raise ValueError(f"unknown side {side}")
        with self._lock:
            if not self._placed or self._idle_held or self._thread is not None or not self._at_rest_locked():
                return False
            self._idle_move, self._idle_fade = (variant, side, None), None
            self._start_locked()
            return True

    def calm(self) -> None:
        """Fade out an idle move under way (over IDLE_FADE_SECONDS); nothing else changes. Never waits."""
        with self._lock:
            self._calm_locked()

    def _calm_locked(self) -> None:
        if self._idle_move is not None and self._idle_fade is None:
            self._idle_fade = self.clock()

    def _at_rest_locked(self) -> bool:
        """Nothing but an idle move is wanted or shown: no motion, posture, bystander posture or little reaction, and
        the gaze at the front (no idle move while the face is followed)."""
        return (self._mode is None and not any(self._levels.values()) and self._affect is None
                and self._shown is None and self._footing is None and self._footing_shown is None
                and self._pulse is None and self._petting is None and not self._gaze_engaged_locked())

    def _start_locked(self) -> None:
        self._thread = threading.Thread(target=self._run, args=(self._run_id,), name="medcare-gesture",
                                        daemon=True)
        self._thread.start()

    def place_gaze(self, yaw: float, pitch: float, origin: Pose, *, max_speed: float, limits) -> bool:
        """Medicine (0.18.30): take over a measured, guarded pose after halt(), without a goto. The facade
        checks motors, faults and start_from against this base. The first target retains the exact pose;
        if a search left it outside the watch limits, ease inward at the capped pace. No new aim goes outside.
        The cap and limits last through release; placed() restores the chat's defaults after a goto."""
        if not all(math.isfinite(v) for v in (yaw, pitch, max_speed, *origin)) or max_speed <= 0:
            return False
        with self._lock:
            if self._gaze_off is not None or self._thread is not None:
                return False
            self._gaze_limit = {name: (max(GAZE_LIMITS[name][0], limits[name][0]),
                                      min(GAZE_LIMITS[name][1], limits[name][1])) for name in GAZE_LIMITS}
            self._gaze_max_speed = min(max_speed, GAZE_MAX_SPEED_DEG)
            self._gaze, self._gaze_speed = (yaw, pitch), NO_GAZE
            self._gaze_goal = clamp_gaze(yaw, pitch, limits=self._gaze_limit)
            self._gaze_entering = self._gaze != self._gaze_goal
            self._gaze_origin = origin
            self._gaze_settle_until = self.clock() + (RECENTER_SECONDS if origin != Pose() else 0.0)
            self._placed, self._idle_held = True, True
            self._start_locked()
            return True

    def placed(self) -> None:
        """A goto has just put the robot in the neutral pose: motions may start from there. The gaze shown is the
        front now; a gaze still asked for (kept across the goto) is turned to again at its own pace."""
        with self._lock:
            self._placed, self._idle_held, self._gaze_entering = True, False, False
            self._gaze_settle_until = 0.0
            self._gaze_limit, self._gaze_max_speed, self._gaze_origin = GAZE_LIMITS, GAZE_MAX_SPEED_DEG, None
            if self._thread is None:
                self._gaze, self._gaze_speed = NO_GAZE, NO_GAZE
                if self._gaze_goal != NO_GAZE and self._gaze_off is None:
                    self._start_locked()

    def halt(self) -> None:
        """Stop streaming now, without fading out, and wait until the thread has: a goto takes over the robot.

        No motion starts again until `placed()`, also when another thread asks for one meanwhile. The gaze asked for
        is kept (as the posture and the footing are).
        """
        with self._lock:
            self._run_id += 1
            self._mode, self._placed, thread, self._thread = None, False, self._thread, None
            self._clear_shown_locked()   # the posture, the footing and the gaze are wanted still
        if thread is not None and thread is not threading.current_thread():
            thread.join(1.0)

    @staticmethod
    def _check(check, unknown: bool) -> bool:
        try:
            return bool(check())
        except Exception:
            return unknown

    def _origin(self, base: Pose) -> Pose | None:
        """Where the first target must be, relative to the gaze shown (`base`); unknown counts as away."""
        try:
            return self._start_from() if base == Pose() else self._start_from(base)
        except Exception:
            return None

    def _end(self, run_id: int) -> None:
        """The stream stopped early, so the robot may be anywhere: no motion until the next `placed()`."""
        with self._lock:
            if run_id == self._run_id:
                self._thread, self._mode, self._placed = None, None, False
                self._clear_shown_locked()

    def _latch_gaze(self, reason: str) -> None:
        """A fault while the gaze is on: drop it and refuse it until allow_gaze(); one WARNING per latch. The caller
        ends the stream."""
        with self._lock:
            first = self._gaze_off is None
            if first:
                self._gaze_off = reason
            self._gaze_goal = NO_GAZE
        if first:
            log.warning("[FOLLOW] off until the robot wakes again: %s", reason)

    def _gaze_trouble(self, sent: Pose | None, sagged: int) -> tuple[str | None, int]:
        """The check while the gaze is on: why it must end now (or None), and how many checks in a row found the head
        sagged. A motor fault (an error counts as one), motors not known to be on (an error counts as off), or the head
        measured more than GAZE_SAG_DEG from the last target sent (yaw or pitch; a measurement that fails counts as
        away) at GAZE_SAG_CHECKS checks in a row; the last only with GAZE_SAG_CHECK."""
        if self._check(self._fault, unknown=True):
            return "the robot reports a motor fault", sagged
        if not self._check(self._motors_enabled, unknown=False):
            return "the robot's motors are not known to be on", sagged
        if not GAZE_SAG_CHECK or self._measure is None or sent is None:
            return None, 0
        try:
            yaw, pitch = self._measure()
            off = max(abs(float(yaw) - sent.yaw), abs(float(pitch) - sent.pitch))
        except Exception:
            off = None
        if off is not None and off <= GAZE_SAG_DEG:
            return None, 0
        sagged += 1
        if sagged < GAZE_SAG_CHECKS:
            return None, sagged
        where = "could not be measured" if off is None else f"measured {off:.1f}° from where it was sent"
        return f"the head {where} at {sagged} checks in a row (limp, blocked or held)", sagged

    def _idle_from_off_neutral(self, run_id: int) -> bool:
        """The stream's first target would ease back from a pose measured a little off neutral: an idle move never
        moves the robot back by itself, so it is dropped, and none plays until the next placed(). True when the stream
        must end without a target (nothing else is wanted, or it was halted meanwhile)."""
        with self._lock:
            if self._idle_move is None:
                return False
            self._idle_move, self._idle_fade, self._idle_held = None, None, True
            log.warning("idle moves off until the robot is put back in its neutral pose: it measured a little off it")
            if run_id != self._run_id:
                return True
            if not self._at_rest_locked():
                return False   # another motion was asked for meanwhile: it eases back as it always has
            self._thread = None
            return True

    def _run(self, run_id: int) -> None:
        started = last = origin = None
        checked = float("-inf")
        sent: Pose | None = None   # the last target sent (the gaze's sag check measures the head against it)
        sagged = 0                 # checks in a row that found the head sagged while the gaze was on
        while True:
            now = self.clock()
            if started is None:
                with self._lock:
                    base = Pose(pitch=self._gaze[1], yaw=self._gaze[0])
                    origin, self._gaze_origin = self._gaze_origin, None
                if origin is None:
                    origin = self._origin(base)
                if origin is None:
                    log.warning("gestures off until the robot is put back in its neutral pose: it is not there now")
                    self._end(run_id)
                    return
                if origin != Pose() and self._idle_from_off_neutral(run_id):
                    return
                started = last = now
            if now - checked >= READY_CHECK_SECONDS:
                checked = now
                with self._lock:
                    following = self._gaze_engaged_locked()
                # Unknown counts as on: the session only gestures after placing the robot.
                if not self._check(self._ready, unknown=True):
                    log.warning("gestures stopped: the robot's motors are off (none until it is placed again)")
                    if following:
                        self._latch_gaze("the robot's motors are off")
                    self._end(run_id)
                    return
                # Every stream (0.18.5; until then an idle move only) stops at once, without fading and before its
                # first target when it has just started, when the robot reports a motor fault (unknown: a fault); with
                # the gaze on, _gaze_trouble below checks it and latches the gaze too
                if not following and self._check(self._fault, unknown=True):
                    log.warning("%s stopped: the robot reports a motor fault (no motion until it is placed again)",
                                "idle move" if self._idle_move is not None else "gestures")
                    self._end(run_id)
                    return
                # So does the gaze, on a fault, motors not known to be on, or a sagged head: never a target more
                if following:
                    trouble, sagged = self._gaze_trouble(sent, sagged)
                    if trouble is not None:
                        log.warning("gestures stopped while the face was followed: %s (no motion until the robot is "
                                    "placed again)", trouble)
                        self._latch_gaze(trouble)
                        self._end(run_id)
                        # A sagged head (limp, blocked or held; _gaze_trouble's sag path is the only one that counts
                        # GAZE_SAG_CHECKS) is a motor fault for every motion, not only the gaze
                        if sagged >= GAZE_SAG_CHECKS and self._on_sag is not None:
                            try:
                                self._on_sag(trouble)
                            except Exception:
                                log.exception("the sagged head could not be reported as a motor fault")
                        return
                else:
                    sagged = 0
            with self._lock:
                if run_id != self._run_id:   # halted
                    return
                self._gaze, self._gaze_speed = gaze_step(self._gaze, self._gaze_speed, self._gaze_goal, now - last,
                                                        self._gaze_max_speed)
                gaze, gaze_at_rest = self._gaze, not self._gaze_engaged_locked()
                gaze_limits = self._gaze_limit
                if self._gaze_entering and clamp_gaze(*gaze, limits=gaze_limits) == gaze:
                    self._gaze_entering = False
                entering = self._gaze_entering
                playing = (self._move is not None and self._move_time is not None
                           and self._move_time < self._move.duration + FADE_SECONDS)
                for mode in MODES:
                    goal, level = (1.0 if mode == self._mode else 0.0), self._levels[mode]
                    fade = MOVE_FADE_SECONDS if mode == "think" and playing and goal < level else FADE_SECONDS
                    step = (now - last) / fade
                    self._levels[mode] = min(goal, level + step) if goal > level else max(goal, level - step)
                levels = dict(self._levels)
                if self._move_time is not None:   # the move plays at the speed of its fade, squared
                    self._move_time += (now - last) * smooth(levels["think"]) ** 2
                since_move = self._move_time
                # The posture: fade out whatever is shown when another (or none) is wanted, then fade the wanted
                # one in from the neutral pose
                step = (now - last) / AFFECT_FADE_SECONDS
                if self._shown is not None and self._shown != self._affect:
                    self._affect_level = max(0.0, self._affect_level - step)
                    if self._affect_level == 0.0:
                        self._shown, self._affect_since = None, None
                elif self._affect is not None:
                    if self._shown is None:
                        self._shown, self._affect_since = self._affect, now
                    self._affect_level = min(1.0, self._affect_level + step)
                affect = None if self._shown is None else (self._shown, self._affect_level,
                                                           now - (self._affect_since or now))
                # The bystander posture fades as a posture does; a little reaction plays out on its own envelope
                step = (now - last) / FOOTING_FADE_SECONDS
                if self._footing_shown is not None and self._footing_shown != self._footing:
                    self._footing_level = max(0.0, self._footing_level - step)
                    if self._footing_level == 0.0:
                        self._footing_shown = None
                elif self._footing is not None:
                    self._footing_shown = self._footing
                    self._footing_level = min(1.0, self._footing_level + step)
                extras = []
                petting_finished = None
                if self._petting is not None:
                    from medcare_reachy.bridge.petting import DURATION, antenna_offsets
                    began, allowed, finished = self._petting
                    if now - began >= DURATION or not self._check(allowed, unknown=False):
                        log.info("[PET] chat antenna overlay ended after %.3f s", now - began)
                        self._petting = None
                        petting_finished = finished
                    else:
                        right, left = antenna_offsets(now - began)
                        extras.append(Pose(right=math.degrees(right), left=math.degrees(left)))
                if self._footing_shown is not None and self._footing_level > 0:
                    extras.append(Pose(*(smooth(self._footing_level) * value
                                         for value in footing_pattern(self._footing_shown))))
                if self._pulse is not None:
                    variant, began = self._pulse
                    if now - began >= PULSE_SECONDS[variant]:
                        self._pulse = None
                    else:
                        extras.append(pulse_pattern(variant, now - began))
                if self._idle_move is not None:   # an idle move plays out on its own envelope, or fades out
                    variant, side, began = self._idle_move
                    if began is None:   # it begins with this target, exactly where the robot is
                        began = now
                        self._idle_move = (variant, side, began)
                    level = 1.0 if self._idle_fade is None else 1.0 - (now - self._idle_fade) / IDLE_FADE_SECONDS
                    if now - began >= IDLE_SECONDS[variant] or level <= 0.0:
                        self._idle_move, self._idle_fade = None, None
                    else:
                        extras.append(Pose(*(smooth(level) * value
                                             for value in idle_pattern(variant, now - began, side))))
                idle = (self._mode is None and not any(levels.values()) and affect is None and not extras
                        and self._footing is None and gaze_at_rest)
            last = now
            t = now - started
            think = thinking(self._move, since_move, t) if levels["think"] > 0 else None
            pose = mix(levels, t, {"think": think}, LIMITS if think is None else MOVE_LIMITS, affect, tuple(extras))
            pose = with_gaze(pose, gaze, limits=gaze_limits, entering=entering)   # the motions ride on the gaze; the sum within GAZE_LIMITS
            easing = origin != Pose() and t < RECENTER_SECONDS
            if easing:   # back to the gaze shown (the front, without one), from where the robot was measured
                pose = Pose(*(a + b for a, b in zip(pose, easing_back(origin, t))))
            try:
                self._send(pose)
            except Exception as exc:   # motion is never worth breaking the conversation over
                log.warning("gestures stopped: %r", exc)
                with self._lock:
                    following = self._gaze_engaged_locked()
                if following:
                    self._latch_gaze(f"a target failed ({exc!r})")
                self._end(run_id)
                return
            finally:
                if petting_finished is not None:
                    petting_finished()   # after the final target, not when the overlay was queued
            sent = pose
            if idle and not easing:   # that was exactly the neutral pose
                with self._lock:
                    if run_id != self._run_id:
                        return
                    if (self._mode is None and self._affect is None and self._pulse is None
                            and self._footing is None and self._idle_move is None and self._petting is None
                            and not self._gaze_engaged_locked()):   # nothing new asked for meanwhile
                        self._thread = None
                        return
            self._sleep(self._period if think is None else self._move_period)
