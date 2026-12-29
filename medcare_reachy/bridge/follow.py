"""Face following: the head turns to keep the verified patient's face in view.

The server names the patient's face in every monitor reply (`target_box`, normalised to the streamed 4:3 frame).

While a dose is watched (0.18.30), the same smooth gaze as the chat aims below the face, keeping it at
MEDICINE_FACE_Y with chest and hands visible. The watch takes over the measured pose without a centring goto,
then turns at 10 degrees/s within yaw +/-25 and pitch -5..12 (positive down). The first refusal or fault ends
following until the next start; motors must be known on. The chat's settle, fresh boxes and degree deadband apply
to the watch too. A lost face releases the gaze gently; any exit or cheer releases it before the next goto.

In a chat (0.18.5, the user's decisions of 16 Nov 2026), `ChatFollower` aims the gesture stream's gaze instead
(gestures.py: set_target only, never a goto, never a halt, at GAZE_MAX_SPEED_DEG at most within GAZE_LIMITS), so the
speaking antennas, the postures, reactions and footing ride on it and 小慈 keeps looking at the patient while it speaks.
With checkin_gestures off, the gaze takes over the measured pose, as medicine does, at the chat's pace.
It takes chat_box() alone: the guest's box the server sends while 小慈 greets or asks a visitor (`look_box`, 0.18.46),
else the verified patient's. The server refreshes that box about twice a second, from a frame taken a little earlier,
so after the gaze last moved it ignores boxes until the gaze has stood still CHAT_SETTLE_SECONDS, and
then acts only on a box that changed (a new identity check, from a frame taken while the head stood still). The face's
direction comes from the robot's calibrated camera (`angles(u, v)`: the head pose measured now plus the face's place
in the image), so a posture's tilt is never chased away. It turns only when that direction is CHAT_DEADBAND_DEG or more
from the gaze it asked for, on CHAT_CONFIRM_BOXES such boxes in a row. With no verified box it holds the gaze, and
after CHAT_LOST_HOLD_SECONDS it lets the gaze ease back to the front (never a goto). pause() holds the gaze where it is
(the session's reasons: the bystander posture while it turns the head, a tool motion, a hand-to-mouth check, a closing
or help line, today's
chat's thinking motion, whose turns of the head the settle above cannot see); resume() waits for the head to stand
still again. The first refusal or error of the robot (or a face direction that is not a number) latches it off until
start(), and a gaze it had turned is let go then.

Pure logic: the clock and the robot calls are passed in, so the tests run on a fake clock.
"""

from __future__ import annotations

import logging
import math
import threading
import time

from medcare_reachy.bridge.gestures import GAZE_LIMITS, clamp_gaze

log = logging.getLogger(__name__)

MEDICINE_FACE_Y = 0.30    # face in the upper third, leaving the chest and hands below it
MEDICINE_GAZE_LIMITS = {"yaw": (-25.0, 25.0), "pitch": (-5.0, 12.0)}
MEDICINE_GAZE_SPEED = 10.0  # degrees/s; the chat keeps GAZE_MAX_SPEED_DEG

# The chat's following (ChatFollower, 0.18.5)
# At most 5° up, as the medicine visit (0.18.38, the user's choice of 5 Dec 2026): at GAZE_LIMITS' 10° up the head
# sagged 8.0-8.3° in two chats that day, and the motor latch then refused the sleep move, so the robot stayed standing
# after the chat. GAZE_LIMITS stays the cap on everything the gesture stream adds up.
CHAT_GAZE_LIMITS = {"yaw": (-25.0, 25.0), "pitch": (-5.0, 12.0)}
CHAT_SETTLE_SECONDS = 0.8    # boxes count only once the gaze has stood still this long
CHAT_DEADBAND_DEG = 4.0       # the face's direction this far (or more) from the gaze asked for ...
CHAT_CONFIRM_BOXES = 2        # ... on this many fresh boxes in a row: the gaze turns to it
CHAT_LOST_HOLD_SECONDS = 5.0  # no verified face this long: the gaze eases back to the front
CHAT_LOG_SECONDS = 5.0        # one [FOLLOW] line per turn at most this often (the others are counted in the next)
CHAT_STOP_WAIT_SECONDS = 1.0  # start() and stop() (the session's loop) wait at most this long for an update under way


def patient_box(latest: dict) -> list | None:
    """The verified patient's face (`target_box`), else None: the only one she looks at while medicine is given."""
    return latest.get("target_box") if latest.get("identity_status") == "verified" else None


def chat_box(latest: dict) -> list | None:
    """Whose face the chat looks at (0.18.46): the guest the server says 小慈 greets or asks (`look_box`), else the
    verified patient (`target_box`), else None. The one reader of `look_box`: a dose watch, identity, the emotion and
    seen_at know only the patient's box."""
    return latest.get("look_box") or patient_box(latest)


class ChatFollower:
    """The chat's face following (see the module's docstring). `angles(u, v)` gives the head's (yaw, pitch) that looks
    at a point of the streamed frame, or None (media.ReachyRobot.gaze_angles); `gaze(yaw, pitch)` asks for that gaze
    and `release()` for the front again, each True when done and False when the robot refused (set_gaze,
    release_gaze); `moving()` says whether the gaze is still on its way (gaze_moving). update() may run on a worker
    thread while start(), stop(), pause() and resume() come from the session's loop: one lock covers them, so the gaze
    is left released once stop() has returned (an update stop() did not wait for releases it itself)."""

    def __init__(self, angles, gaze, release, *, moving=lambda: False, clock=time.monotonic,
                 settle: float = CHAT_SETTLE_SECONDS, deadband: float = CHAT_DEADBAND_DEG,
                 confirm: int = CHAT_CONFIRM_BOXES, lost_hold: float = CHAT_LOST_HOLD_SECONDS,
                 face_y: float = 0.5, limits=None, start_from=None, context: str = "chat") -> None:
        self.angles, self.gaze, self.release, self.moving = angles, gaze, release, moving
        self.clock, self.settle, self.deadband = clock, settle, deadband
        self.confirm, self.lost_hold = confirm, lost_hold
        self.face_y, self.limits = face_y, GAZE_LIMITS if limits is None else limits
        self.start_from, self.context = start_from, context
        self._lock = threading.Lock()
        self.active = False
        self.latched: str | None = None   # why it is off until start(): the robot refused or failed
        self.paused: str | None = None    # why it holds the gaze now (the session's reasons)
        self.goal: tuple[float, float] | None = None   # the gaze it asked for; None: the front
        self.moves = 0                    # turns asked for since start()
        self._box: tuple[float, ...] | None = None     # the last box seen (a new one is a fresh identity check)
        self._beyond = 0                  # fresh boxes in a row whose face lay outside the deadband
        self._still_from = 0.0            # since when the gaze has stood still (boxes count CHAT_SETTLE_SECONDS on)
        self._seen = 0.0                  # when the verified face was last seen
        self._logged_at = float("-inf")   # the last turn's [FOLLOW] line
        self._unlogged = 0                # turns since that line

    def start(self) -> None:
        """Follow from the chat's placed front, or start_from()'s measured gaze (medicine or gestures off; None refuses).
        Boxes count only after the head has stood still CHAT_SETTLE_SECONDS. Never retry a refused placement."""
        locked = self._lock.acquire(timeout=CHAT_STOP_WAIT_SECONDS)
        try:
            now = self.clock()
            self.active, self.latched, self.paused, self.goal, self.moves = True, None, None, None, 0
            self._box, self._beyond, self._still_from, self._seen = None, 0, now, now
            self._logged_at, self._unlogged = float("-inf"), 0
            if self.start_from is not None:
                try:
                    initial = self.start_from()
                    if initial is None or not all(math.isfinite(a) for a in initial):
                        self._latch("the robot refused the measured gaze", release=False)
                    else:
                        self.goal = clamp_gaze(*initial, limits=self.limits)
                except Exception as error:
                    self._latch(f"the measured gaze could not start ({error!r})", release=False)
        finally:
            if locked:
                self._lock.release()
        if self.latched is None:
            log.info("[FOLLOW] %s face following on", self.context)

    def stop(self, why: str | None = None) -> None:
        """Stop following and let the gaze ease back to the front (release(): never a goto; refused after a fault, so
        nothing moves then). Waits for an update under way (CHAT_STOP_WAIT_SECONDS at most: one still running then
        releases the gaze itself once its turn is asked), so the gaze is left released."""
        locked = self._lock.acquire(timeout=CHAT_STOP_WAIT_SECONDS)
        try:
            if not self.active:
                return
            self.active, goal, self.goal = False, self.goal, None
        finally:
            if locked:
                self._lock.release()
        try:
            self.release()
        except Exception:
            log.exception("[FOLLOW] the gaze could not be released")
        log.info("[FOLLOW] %s face following off (%s; %d turns)%s", self.context,
                 why or f"the {self.context} ended", self.moves,
                 "" if goal is None else "; the gaze eases back to the front")

    def pause(self, why: str) -> None:
        """Hold the gaze where it is (asked for) while `why` lasts."""
        with self._lock:
            if not self.active or self.latched is not None or self.paused == why:
                return
            self.paused = why
        log.info("[FOLLOW] holding the gaze: %s", why)

    def resume(self) -> None:
        """Follow again once the head has stood still CHAT_SETTLE_SECONDS from now (a move may have turned it)."""
        with self._lock:
            if not self.active or self.latched is not None or self.paused is None:
                return
            now = self.clock()
            self.paused, self._beyond, self._still_from, self._seen = None, 0, now, now
        log.info("[FOLLOW] following again")

    def update(self, target_box, now: float | None = None) -> bool:
        """The latest monitor answer's verified box (None: no verified face). True when the gaze was asked to turn
        (to the face, or back to the front after CHAT_LOST_HOLD_SECONDS without it)."""
        with self._lock:
            if not self.active or self.latched is not None or self.paused is not None:
                return False
            now = self.clock() if now is None else now
            try:
                moving = bool(self.moving())
            except Exception:
                moving = True   # unknown: as if it still turned (the box waits)
            if moving:
                self._still_from, self._beyond = now, 0
            if not target_box:
                self._box = None   # the face's next box is a fresh one, wherever it is
                if self.goal is None or now - self._seen < self.lost_hold:
                    return False
                if not self._ask(self.release, "release the gaze", releasing=True):
                    return False
                log.info("[FOLLOW] no verified face for %.0f s: the gaze eases back to the front", now - self._seen)
                self.goal, self._still_from, self._beyond = None, now, 0
                return True
            self._seen = now
            box = tuple(float(value) for value in target_box[:4])
            fresh, self._box = box != self._box, box
            if not fresh:
                return False
            if moving or now - self._still_from < self.settle:
                self._beyond = 0   # a frame taken while the head turned, or just after
                return False
            x, y, w, h = box
            # Medicine aims below the face to retain the chest and hands in the frame.
            centre = (min(1.0, max(0.0, x + w / 2)),
                      min(1.0, max(0.0, y + h / 2 + 0.5 - self.face_y)))
            try:
                angles = self.angles(*centre)
            except Exception as error:
                self._latch(f"the face's direction could not be computed ({error!r})")
                return False
            if angles is None:
                self._latch("the face's direction could not be computed (no camera)")
                return False
            face = (float(angles[0]), float(angles[1]))
            if not all(math.isfinite(angle) for angle in face):   # clamp_gaze would make a NaN the limits' corner
                self._latch(f"the face's direction is not a number (yaw {face[0]}, pitch {face[1]})")
                return False
            target = clamp_gaze(*face, limits=self.limits)
            base = self.goal or (0.0, 0.0)
            if math.hypot(target[0] - base[0], target[1] - base[1]) < self.deadband:
                self._beyond = 0
                return False
            self._beyond += 1
            if self._beyond < self.confirm:
                return False
            if not self._ask(self.gaze, "turn the gaze", *target):
                return False
            if not self.active:   # stop() gave up waiting for this update: the turn asked for is let go at once
                self._ask(self.release, "release the gaze", releasing=True)
                return False
            self.goal, self._beyond, self._still_from = target, 0, now
            self.moves += 1
            self._log_turn(now, face, target)
            return True

    def _ask(self, call, what: str, *args, releasing: bool = False) -> bool:
        """A robot call under the lock; the first refusal or error latches following off until start()."""
        try:
            done = call(*args)
        except Exception as error:
            self._latch(f"the robot could not {what} ({error!r})", release=not releasing)
            return False
        if done is False:
            self._latch(f"the robot refused to {what}", release=not releasing)
            return False
        return True

    def _latch(self, reason: str, release: bool = True) -> None:
        """Off until start(). A gaze it turned is let go once (release(): the front at the gaze's pace, never a goto;
        after a fault the robot stops the stream where it is instead), so a refusal that is no fault (a goto had the
        head for a moment) leaves no stale aim for the next hold_head to turn back to; its answer is not waited on."""
        self.latched = reason
        log.warning("[FOLLOW] off for this %s: %s", self.context, reason)
        if release and self.goal is not None:
            self.goal = None
            try:
                self.release()
            except Exception:
                log.exception("[FOLLOW] the gaze could not be released")

    def _log_turn(self, now: float, face: tuple[float, float], target: tuple[float, float]) -> None:
        if now - self._logged_at < CHAT_LOG_SECONDS:
            self._unlogged += 1
            return
        more = f" (+{self._unlogged} more since the last line)" if self._unlogged else ""
        self._logged_at, self._unlogged = now, 0
        log.info("[FOLLOW] turn %d: the face at yaw %.1f° pitch %.1f°, the gaze sent to yaw %.1f° pitch %.1f°%s",
                 self.moves, face[0], face[1], target[0], target[1], more)
