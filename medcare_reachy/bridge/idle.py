"""小慈's small idle movements (0.18.2): while it is awake in a session and nobody talks to it, one calm movement now
and then, so it looks alive instead of frozen (the user, 16 Nov 2026: "code small idle movements").

IdleMoves only decides when. The session (bridge/session.py) ticks it a few times a second and says whether this is
an idle moment: a companion chat while nobody speaks, Reachy says nothing and the patient last spoke at least
session.IDLE_AFTER_VOICE_SECONDS ago, or the wait for family's answer (AWAIT_FAMILY), with the check-in gestures and
idle moves switches on. Never asleep, never while a dose is searched for or watched (the camera must stay steady).
The robot facade decides whether the robot may move now and plays the movement as an overlay of its gesture stream
(media.ReachyRobot.idle_move, gestures.idle_pattern): never an SDK goto, play_move or cancel_move.

The rhythm is calm and irregular: the first movement GAP_SECONDS (drawn uniformly) after the quiet began, each next one
that long after the last one ended; never the same movement twice in a row, and its side drawn each time. A movement
the robot refuses (something else moves it, it just spoke, a motor fault) is asked for again RETRY_SECONDS later, if
the moment is still quiet. When the moment ends, a movement under way fades out (robot.calm_idle) and the count starts
afresh with the next quiet. `rng` (random.Random) and the times the session passes make it deterministic in tests.
"""

import logging
import random

from medcare_reachy.bridge.gestures import IDLE_SECONDS, IDLES

log = logging.getLogger(__name__)

GAP_SECONDS = (15.0, 40.0)   # the next idle movement this long after the quiet began, or after the last one ended
RETRY_SECONDS = 3.0          # a movement the robot refused is asked for again this much later


class IdleMoves:
    """When 小慈 makes its next small idle movement. `robot` has idle_move(variant, side) -> bool and calm_idle()
    (media.ReachyRobot); without them, or with `enabled` False, it never asks for one. A failing robot call is logged
    once and counts as a refusal."""

    def __init__(self, robot, *, enabled: bool = True, rng: random.Random | None = None):
        self.robot = robot
        self.enabled = bool(enabled) and callable(getattr(robot, "idle_move", None))
        self.rng = rng if rng is not None else random.Random()
        self.next_at: float | None = None   # when the next movement is due (the session's clock); None: not quiet
        self.last: str | None = None        # the movement played last (never twice in a row)
        self.until: float | None = None     # when the movement under way ends
        self.played: list[tuple[float, str, int]] = []   # (when, variant, side) of each movement the robot started
        self._failed = False                # a robot call failed (logged once)

    def tick(self, now: float, quiet: bool) -> str | None:
        """One look at the moment; `quiet`: the session's word that this is an idle moment. Returns the movement
        started now, if any."""
        if not self.enabled:
            return None
        if not quiet:
            self.next_at = None
            if self.until is not None and now < self.until:
                self._calm()   # the moment is over: a movement under way fades out
            self.until = None
            return None
        if self.next_at is None:
            self.next_at = now + self.rng.uniform(*GAP_SECONDS)
            return None
        if now < self.next_at:
            return None
        variant = self.rng.choice([name for name in IDLES if name != self.last])
        side = self.rng.choice((-1, 1))
        if not self._start(variant, side):
            self.next_at = now + RETRY_SECONDS
            return None
        self.last, self.until = variant, now + IDLE_SECONDS[variant]
        self.next_at = self.until + self.rng.uniform(*GAP_SECONDS)
        self.played.append((now, variant, side))
        log.info("[IDLE] %s toward the %s", variant, "left" if side > 0 else "right")
        return variant

    def _start(self, variant: str, side: int) -> bool:
        try:
            return bool(self.robot.idle_move(variant, side))
        except Exception as error:   # a small movement is never worth breaking the session over
            self._failure("idle_move", error)
            return False

    def _calm(self) -> None:
        calm = getattr(self.robot, "calm_idle", None)
        if not callable(calm):
            return
        try:
            calm()
        except Exception as error:
            self._failure("calm_idle", error)

    def _failure(self, name: str, error: Exception) -> None:
        if not self._failed:
            log.warning("idle moves: the robot's %s failed (%r)", name, error)
        self._failed = True
