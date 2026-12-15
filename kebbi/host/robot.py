"""Kebbi as a body for 小慈's robot app: everything medcare_reachy.bridge.media.Robot asks of a robot, over the link.

The medicine flow, the live chat and every rule stay in the robot app (host/robot_app.py finds it); this
file only turns its calls into messages for the APK and the APK's frames and sound into what the app reads.

What Kebbi does differently from Reachy:
- the head is a neck (yaw and pitch) and stays within NECK_YAW / NECK_PITCH, inside NUWA's own ±40° / ±20°;
- it has a face and arms: the app's gestures and recorded moves become 小慈's own emotions (design/moves.py), which the
  APK plays; it also answers a touch by itself and tells us about it (`on_touch`);
- the wheels are never used.
`motion` False keeps every motor still: the face, the voice, the camera and the microphone work as usual.
"""

import io
import json
import logging
import math
import threading
import time
from pathlib import Path

import numpy as np

import host.robot_app   # noqa: F401 (finds medcare_reachy)
from medcare_reachy.bridge import moves
from medcare_reachy.bridge.gestures import GAZE_LIMITS
from medcare_reachy.bridge.media import (LIVE_RATE, LIVE_TAIL_SECONDS, SCAN_YAWS_DEG, crop_4_3, medicine_sweep,
                                         read_wav, resample)

log = logging.getLogger("kebbi.robot")

NECK_YAW, NECK_PITCH = 25.0, 10.0       # degrees either way; the team's clearance from the neck's hard stops
NECK_SPEED = 30.0                       # °/s for a move that names no speed
CAMERA_HFOV_DEG = 85.1                  # measured on a Kebbi Air, 29 Oct 2026 (the team's on-robot probe)
TAN_H = math.tan(math.radians(CAMERA_HFOV_DEG / 2))
FRAME_WAIT_SECONDS = 0.02               # get_camera_frame(): as the Reachy SDK, None when no new frame came by then
MIC_KEEP_SECONDS = 2.0                  # microphone sound nobody read is dropped beyond this
PCM_BLOCK = 3200                        # bytes of speaker sound per message (0.1 s)
LINK_BACK_SECONDS = 10.0                # a live chat goes on this long without Kebbi: after a Wi-Fi freeze (6 s until
                                        # the link times out) she dialled in again a second later, 13 Dec 2026

EMOTIONS = {e["id"]: e for e in json.loads((Path(__file__).parents[1] / "design" / "emotions.json").read_text("utf-8"))}
# The server and the robot app ask for Reachy's emotion moves and emotes by name: what Kebbi shows for each.
MOVES = {
    "downcast1": "sad", "yes_sad1": "sad", "understanding1": "listen", "attentive1": "listen", "thoughtful1": "listen",
    "calming1": "hug", "serenity1": "hug", "loving1": "hug", "grateful1": "hug", "relief1": "hug", "proud2": "hug",
    "success2": "hug",       # the app plays it right after the applause, which is "yay" already
    "cheerful1": "laugh", "laughing2": "laugh", "enthusiastic2": "invite", "surprised1": "wow", "welcoming1": "call",
    "disgusted1": "bitter", "irritated1": "pout",
}
EMOTES = {"applaud_cheer": "yay", "sympathy_droop_warm": "sad", "curious_tilt": "listen", "alert_attention": "call",
          "listening_attentive": "listen", "calming_sway": "hug"}
REACTIONS = {"giggle": "smiling", "bob": "smiling", "perk": "surprised", "sway": "smiling", "soften": "sad"}
REACTION_SECONDS = 1.4
PLAY_GRACE_SECONDS = 2.0                # past an emotion's own length before it counts as over
TOUCHED = {1: "head", 2: "chest", 3: "right_hand", 4: "left_hand", 5: "left_cheek", 6: "right_cheek"}   # NUWA's numbers


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


class KebbiRobot:
    """`link` is host.link.KebbiLink (or a test's): send(kind, payload), send_json(**message), connected."""

    def __init__(self, link, daemon_url: str, *, motion: bool = False, clock=time.monotonic, sleep=time.sleep):
        self.link, self.daemon_url, self.motion = link, daemon_url, motion
        self._clock, self._sleep = clock, sleep
        self._frames = threading.Condition()
        self._jpeg: bytes | None = None         # the newest camera frame nobody has read yet
        self._mic_lock = threading.Lock()
        self._mic: list[np.ndarray] = []
        self._mic_count = 0
        self.mic_volume = 100                   # the Reachy card's microphone switch (0: Kebbi stops recording)
        self._speaker = threading.Lock()
        self._quiet_at = 0.0                    # when the last clip handed to the speaker has finished
        self._live_sound_at = float("-inf")     # when live sound last reached Kebbi
        self._neck_lock = threading.Lock()
        self._neck = (0.0, 0.0, 0.0, 0.0, 0.0)  # from yaw, from pitch, to yaw, to pitch, °/s
        self._neck_at = 0.0
        self._gaze_speed, self._gaze_limits = 15.0, GAZE_LIMITS
        self._played = threading.Event()
        self._playing: str | None = None        # the emotion started last
        self.cheered_at = float("-inf")          # the app's own applause (moments.py does not add a second one)
        self.on_touch = lambda where, kind: None
        self.on_robot_key = lambda key: None    # Kebbi's dashboard connects it to another account
        self._dancing = False
        self._look = {"eyes": "asleep", "mode": None, "mood": None, "caption": "", "medicine": False, "visit": False,
                      "still": not motion}
        self._base: str | None = None           # the emotion that goes on underneath

    # ── from Kebbi (the link's reader thread) ────────────────────────────
    def on_message(self, kind: bytes, payload: bytes) -> None:
        if kind == b"V":
            with self._frames:
                self._jpeg = payload
                self._frames.notify_all()
        elif kind == b"M":
            if self.mic_volume:
                with self._mic_lock:
                    self._mic.append(np.frombuffer(payload[:len(payload) & ~1], dtype="<i2"))
                    self._mic_count += len(self._mic[-1])
                    while self._mic_count > MIC_KEEP_SECONDS * LIVE_RATE:
                        self._mic_count -= len(self._mic.pop(0))
        elif kind == b"J":
            message = json.loads(payload)
            if message.get("type") == "play_end":
                if message.get("id") == self._playing:   # not the one it replaced
                    self._played.set()
            elif message.get("type") == "touch" and message.get("where") in TOUCHED:
                log.info("touched: %s, %s", TOUCHED[message["where"]], message.get("kind"))
                self.on_touch(TOUCHED[message["where"]], message.get("kind"))
            elif message.get("type") == "robot_key":
                self.on_robot_key(str(message.get("key")))
            elif message.get("type") == "log":
                log.info("[KEBBI] %s", message.get("text"))

    def on_connect(self, hello: dict) -> None:
        """Kebbi starts knowing nothing: what it should show, hear and hold now."""
        self.link.send_json(type="mic", on=bool(self.mic_volume))
        self.link.send_json(type="look", **self._look)
        self.link.send_json(type="base", id=self._base)
        with self._neck_lock:
            self._neck = (0.0, 0.0, 0.0, 0.0, 0.0)

    def on_disconnect(self) -> None:
        self._played.set()
        with self._frames:
            self._jpeg = None
        with self._mic_lock:
            self._mic, self._mic_count = [], 0

    # ── camera and microphone ────────────────────────────────────────────
    def get_camera_frame(self) -> np.ndarray | None:
        with self._frames:
            if self._jpeg is None:
                self._frames.wait(FRAME_WAIT_SECONDS)
            jpeg, self._jpeg = self._jpeg, None
        if jpeg is None:
            return None
        from PIL import Image

        try:
            rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        except OSError as exc:
            log.warning("a camera frame that is no JPEG: %r", exc)
            return None
        return np.ascontiguousarray(rgb[:, :, ::-1])   # BGR, as the SDK gives it

    def get_frame(self) -> np.ndarray | None:
        frame = self.get_camera_frame()
        return None if frame is None else crop_4_3(frame)

    def get_audio(self) -> tuple[np.ndarray, int] | None:
        with self._mic_lock:
            parts, self._mic, self._mic_count = self._mic, [], 0
        if not parts:
            return None
        return np.concatenate(parts).astype(np.float32) / 32768, LIVE_RATE

    def set_mic_volume(self, volume: int) -> None:
        self.mic_volume = int(volume)
        self.link.send_json(type="mic", on=bool(volume))
        if not volume:
            with self._mic_lock:
                self._mic, self._mic_count = [], 0

    def media_status(self) -> dict | None:
        return {"available": True, "released": False, "no_media": False} if self.link.connected else None

    def media_released(self) -> bool:
        return not self.link.connected

    def restore_media(self) -> bool:
        return self.link.connected   # Kebbi dials in by itself; there is nothing to ask for

    def reopen_camera(self) -> str:
        return "reopened" if self.link.send_json(type="camera_restart") else "failed: Kebbi is not connected"

    def is_reachable(self) -> bool:
        return self.link.connected

    # ── speaker ──────────────────────────────────────────────────────────
    def _push(self, samples: np.ndarray) -> bool:
        pcm = (np.clip(samples, -1.0, 32767 / 32768) * 32768).astype("<i2").tobytes()
        return all([self.link.send(b"A", pcm[at:at + PCM_BLOCK]) for at in range(0, len(pcm), PCM_BLOCK)])

    def play_clip(self, path: Path, wait: bool = True, should_stop=None) -> bool:
        samples, rate = read_wav(Path(path))
        samples = resample(samples, rate, LIVE_RATE)
        seconds = len(samples) / LIVE_RATE
        with self._speaker:
            self._sleep(max(0.0, self._quiet_at - self._clock()))   # never two clips at once
            if should_stop is not None and should_stop():
                return False
            if not self._push(samples):
                return False
            self._quiet_at = self._clock() + seconds
        if wait:
            self._sleep(seconds)
        return True

    def stop_clip(self) -> None:
        with self._speaker:
            self.link.send_json(type="clear")
            self._quiet_at = self._clock()

    def start_live_audio(self) -> bool:
        with self._speaker:
            self._sleep(max(0.0, self._quiet_at - self._clock()))
            self._live_sound_at = self._clock()
            return self.link.connected

    def push_audio(self, samples: np.ndarray) -> bool:
        """False ends the live chat: only once Kebbi has been gone for LINK_BACK_SECONDS. The sound of the gap is lost."""
        if self._push(np.asarray(samples, dtype=np.float32)):
            self._live_sound_at = self._clock()
        return self._clock() - self._live_sound_at < LINK_BACK_SECONDS

    def fill_live_audio(self) -> float:
        return 0.0   # Android's player has no timeline to fall behind: late sound plays late, never dropped

    def clear_live_audio(self) -> None:
        self.link.send_json(type="clear")

    def stop_live_audio(self) -> None:
        with self._speaker:
            self._quiet_at = max(self._quiet_at, self._clock() + LIVE_TAIL_SECONDS)

    # ── the face on the screen ───────────────────────────────────────────
    def show(self, **look) -> None:
        if any(self._look[name] != value for name, value in look.items()):
            self._look.update(look)
            self.link.send_json(type="look", **self._look)

    def caption(self, text: str, medicine: bool = False, visit: bool = False) -> None:
        """The line under the face; `medicine`: a dose is being given, so the dashboard closes over it; `visit`: a
        medicine visit is on, from the call to the family's answer, so Kebbi changes to no other account."""
        self.show(caption=text, medicine=medicine, visit=visit)

    def gesture(self, mode: str | None) -> None:
        self.show(mode=mode)
        self.base("talk" if mode == "speak" else None)

    def set_still(self, still: bool) -> None:
        """No motor moves until it is called again: the face, the voice, the camera and the microphone go on."""
        self.motion = not still
        self.show(still=still)

    # ── her emotions ─────────────────────────────────────────────────────
    def base(self, emotion: str | None) -> None:
        """What goes on underneath until the next call: talking, watching, or nothing."""
        if emotion != self._base:
            self._base = emotion
            self.link.send_json(type="base", id=emotion)

    def play(self, emotion: str, neck: bool = False, **more) -> bool:
        """Start one emotion, not waited for. `neck` False leaves the head to the app, which follows the patient."""
        self._playing = emotion
        self._played.clear()
        return self.link.send_json(type="play", id=emotion, neck=neck, **more)

    def perform(self, emotion: str, should_stop=lambda: False, **more) -> str:
        """One emotion, waited for: "completed", or "cancelled" when `should_stop()` ended it."""
        self._dancing = True
        try:
            if not self.play(emotion, neck=True, **more):
                return "cancelled"
            deadline = self._clock() + EMOTIONS[emotion]["seconds"] + PLAY_GRACE_SECONDS
            while not self._played.wait(0.05) and self._clock() < deadline:
                if should_stop():
                    self.link.send_json(type="stop")
                    return "cancelled"
            if not self._played.is_set():   # one that goes on until it is told (or an end that got lost)
                self.link.send_json(type="stop")
            return "completed"
        finally:
            self._dancing = False

    def emote(self, preset: str) -> None:
        """reachy_hardware.run_emote's choreographies, Kebbi's way."""
        if preset == "applaud_cheer":
            self.cheered_at = self._clock()
        self.perform(EMOTES[preset])

    def express(self, affect: str | None) -> None:
        self.show(mood=affect)

    def react(self, variant: str) -> None:
        if variant in REACTIONS:
            self.link.send_json(type="flash", face=REACTIONS[variant], seconds=REACTION_SECONDS)

    def footing(self, side: int | None) -> None:
        pass   # Reachy's bystander posture is in its antennas

    def idle_move(self, variant: str, side: int = 1) -> bool:
        return False   # the face blinks by itself

    def calm_idle(self) -> None:
        pass

    def petting_chat(self, allowed, *, finished=None) -> bool:
        return False

    def petting_antennas(self, target=None):
        return None if target is None else False

    def enable_speech_wobble(self, chat_id=None) -> bool:
        return False   # the SDK's: the head nods with Reachy's own speaker

    def disable_speech_wobble(self, why="chat ended") -> bool:
        return False

    # ── the neck ─────────────────────────────────────────────────────────
    def _neck_now(self) -> tuple[float, float]:
        """Where the neck is by the last command's pace (NUWA turns it at the speed given)."""
        yaw, pitch, to_yaw, to_pitch, speed = self._neck
        gone = speed * (self._clock() - self._neck_at)
        step = lambda a, b: b if abs(b - a) <= gone else a + math.copysign(gone, b - a)   # noqa: E731
        return step(yaw, to_yaw), step(pitch, to_pitch)

    def _turn(self, yaw: float, pitch: float, speed: float) -> float:
        """The neck toward yaw (left +) and pitch (down +), degrees; the seconds it takes. 0 when motion is off."""
        yaw, pitch = _clamp(yaw, NECK_YAW), _clamp(pitch, NECK_PITCH)
        if not self.motion:
            return 0.0
        with self._neck_lock:
            now = self._neck_now()
            if not self.link.send_json(type="neck", yaw=round(yaw, 1), pitch=round(pitch, 1), speed=round(speed, 1)):
                return 0.0
            self._neck, self._neck_at = (*now, yaw, pitch, speed), self._clock()
        return max(abs(yaw - now[0]), abs(pitch - now[1])) / speed

    def set_head(self, pose: np.ndarray, duration: float = 1.0) -> bool:
        yaw, pitch, _ = moves.head_angles(np.asarray(pose, dtype=float))
        with self._neck_lock:
            now = self._neck_now()
        far = max(abs(_clamp(yaw, NECK_YAW) - now[0]), abs(_clamp(pitch, NECK_PITCH) - now[1]))
        seconds = self._turn(yaw, pitch, min(NECK_SPEED, max(5.0, far / max(duration, 0.2))))
        self._sleep(max(seconds, duration if self.motion else 0.0))
        return True

    def goto(self, pose: np.ndarray, antennas_deg=(0.0, 0.0), duration: float = 0.5) -> None:
        self.set_head(pose, duration)

    def hold_head(self) -> None:
        self.set_head(np.eye(4), 0.8)

    def look_around(self, step: int, search_seconds: float | None = None) -> None:
        from medcare_reachy.bridge.media import head_pose

        yaws, move = (SCAN_YAWS_DEG, 1.5) if search_seconds is None else medicine_sweep(search_seconds)
        self.set_head(head_pose(yaws[step % len(yaws)], -5), move)

    def look(self, yaw_deg: float, pitch_deg: float, antennas_deg=(0.0, 0.0)) -> None:
        self._turn(yaw_deg, pitch_deg, NECK_SPEED)

    # ── face following (follow.py ChatFollower) ──────────────────────────
    @property
    def dancing(self) -> bool:
        return self._dancing

    def gaze_angles(self, u: float, v: float) -> tuple[float, float] | None:
        """The neck angles that look at a point of the 4:3 frame (0-1): the camera sits in the head."""
        if not self.link.connected:
            return None
        with self._neck_lock:
            yaw, pitch = self._neck_now()
        return (yaw + math.degrees(math.atan((1 - 2 * u) * TAN_H)),
                pitch + math.degrees(math.atan((2 * v - 1) * TAN_H * 3 / 4)))

    def start_gaze(self, *, max_speed: float, limits) -> tuple[float, float] | None:
        if not self.motion or not self.link.connected or self._dancing:
            return None
        self._gaze_speed, self._gaze_limits = float(max_speed), limits
        with self._neck_lock:
            return self._neck_now()

    def set_gaze(self, yaw_deg: float, pitch_deg: float) -> bool:
        if not self.motion or not self.link.connected or self._dancing:
            return False
        (low, high), (up, down) = self._gaze_limits["yaw"], self._gaze_limits["pitch"]
        self._turn(max(low, min(high, yaw_deg)), max(up, min(down, pitch_deg)), self._gaze_speed)
        return True

    def release_gaze(self) -> bool:
        if not self.motion or not self.link.connected or self._dancing:
            return False
        self._turn(0.0, 0.0, self._gaze_speed)
        return True

    def gaze_moving(self) -> bool:
        with self._neck_lock:
            return self._neck_now() != self._neck[2:4]

    # ── Reachy's recorded moves, by name ─────────────────────────────────
    def move_names(self, library: str) -> dict[str, str]:
        return {name: EMOTIONS[emotion]["does"] for name, emotion in MOVES.items()} if library == "emotion" else {}

    def play_move(self, library: str, name: str, should_stop) -> str:
        if library != "emotion" or name not in MOVES:
            raise ValueError(f"Kebbi has no {library} move {name}")
        if not self.link.connected:
            raise RuntimeError("no_robot")
        return self.perform(MOVES[name], should_stop)

    # ── waking and resting ───────────────────────────────────────────────
    def wake(self) -> None:
        self.show(eyes="awake")
        self._turn(0.0, 0.0, NECK_SPEED)

    def sleep(self) -> None:
        self.show(eyes="asleep", mode=None, mood=None)
        self.base(None)
        self._turn(0.0, 0.0, NECK_SPEED)

    def close(self) -> None:
        self.sleep()   # the bridge stops or restarts; the link stays for the next one
