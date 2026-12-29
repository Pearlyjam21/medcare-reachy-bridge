"""Kebbi as a body for 小慈's robot app: everything medcare_reachy.bridge.media.Robot asks of a robot, over the link.

The medicine flow, the live chat and every rule stay in the robot app (host/robot_app.py finds it); this
file only turns its calls into messages for the APK and the APK's frames and sound into what the app reads.

What Kebbi does differently from Reachy:
- the eyes on the screen look at the face the chat looks at (`look_at`), also while the motors stay still;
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
import re
import threading
import time
from pathlib import Path

import numpy as np
from zhconv import convert

import host.robot_app   # noqa: F401 (finds medcare_reachy)
from host import device
from medcare_reachy.bridge import moves
from medcare_reachy.bridge.gestures import GAZE_LIMITS
from medcare_reachy.bridge.media import (LIVE_RATE, LIVE_TAIL_SECONDS, SCAN_YAWS_DEG, crop_4_3, medicine_sweep,
                                         read_wav, resample)

log = logging.getLogger("kebbi.robot")

# The body's values are device/<name>.json's (host/device.py). Without the neck's, it stays still: a range of 0.
_NECK = device.value("neck.yaw"), device.value("neck.pitch"), device.value("speed.neck")
NECK_MEASURED = None not in _NECK
NECK_YAW, NECK_PITCH = (float(_NECK[0]), float(_NECK[1])) if NECK_MEASURED else (0.0, 0.0)   # degrees either way
NECK_SPEED = float(_NECK[2]) if NECK_MEASURED else 0.0   # °/s for a move that names no speed
CAMERA_HFOV_DEG = device.value("camera.hfov_deg")        # None: not measured, so no face is followed
TAN_H = None if CAMERA_HFOV_DEG is None else math.tan(math.radians(CAMERA_HFOV_DEG / 2))
FRAME_WAIT_SECONDS = 0.02               # get_camera_frame(): as the Reachy SDK, None when no new frame came by then
MIC_KEEP_SECONDS = 2.0                  # microphone sound nobody read is dropped beyond this
PCM_BLOCK = 3200                        # bytes of speaker sound per message (0.1 s)
LINK_BACK_SECONDS = 10.0                # a live chat goes on this long without Kebbi: after a Wi-Fi freeze (6 s until
                                        # the link times out) she dialled in again a second later, 13 Dec 2026

def read_emotions() -> dict[str, dict]:
    return {e["id"]: e for e in json.loads((Path(__file__).parents[1] / "design" / "emotions.json").read_text("utf-8"))}


EMOTIONS = read_emotions()
# The server and the robot app ask for Reachy's emotion moves and emotes by name: what Kebbi shows for each.
MOVES = {
    "downcast1": "sad", "yes_sad1": "sad", "understanding1": "listen", "attentive1": "listen", "thoughtful1": "listen",
    "calming1": "hug", "serenity1": "hug", "loving1": "hug", "grateful1": "hug", "relief1": "hug", "proud2": "hug",
    "success2": "hug",       # the app plays it right after the applause, which is "yay" already
    "cheerful1": "laugh", "laughing2": "laugh", "enthusiastic2": "invite", "surprised1": "wow", "welcoming1": "call",
    "disgusted1": "bitter", "irritated1": "pout",
}
# The dance tool names one of Reachy's recorded dances (the server's gpt_live_config.DANCES) or none: Kebbi has one dance.
DANCES = ("chicken_peck", "chin_lead", "dizzy_spin", "grid_snap", "groovy_sway_and_roll", "head_tilt_roll",
          "interwoven_spirals", "jackson_square", "neck_recoil", "pendulum_swing", "polyrhythm_combo", "sharp_side_tilt",
          "side_glance_flick", "side_peekaboo", "side_to_side_sway", "simple_nod", "stumble_and_recover", "uh_huh_tilt", "yeah_nod")
MOVE_LIBRARIES = {"emotion": MOVES, "dance": dict.fromkeys(DANCES, "dance")}
EMOTES = {"applaud_cheer": "yay", "sympathy_droop_warm": "sad", "curious_tilt": "listen", "alert_attention": "call",
          "listening_attentive": "listen", "calming_sway": "hug"}
REACTIONS = {"giggle": "smiling", "bob": "smiling", "perk": "surprised", "sway": "smiling", "soften": "sad"}
REACTION_SECONDS = 1.4
PLAY_GRACE_SECONDS = 2.0                # past an emotion's own length before it counts as over
TOUCHED = {1: "head", 2: "chest", 3: "right_hand", 4: "left_hand", 5: "left_cheek", 6: "right_cheek"}   # Body.Touch's
# numbers: the APK turns the robot's own sensor numbers into these with device/<name>.json's "touch"


def traditional(text: str) -> str:
    """Lines written for a voice and the speech recogniser use Simplified characters. Only a clause that Big5 cannot
    write is converted: zhconv would turn a Traditional name (范, 余, 于) into another character."""
    def clause(match) -> str:
        try:
            match[0].encode("big5")
            return match[0]
        except UnicodeEncodeError:
            return convert(match[0], "zh-tw")
    return re.sub(r"[^，。？！、：；\s]+", clause, text)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


class KebbiRobot:
    """`link` is host.link.KebbiLink (or a test's): send(kind, payload), send_json(**message), connected."""

    def __init__(self, link, daemon_url: str, *, motion: bool = False, clock=time.monotonic, sleep=time.sleep):
        self.link, self.daemon_url, self.motion = link, daemon_url, motion and NECK_MEASURED
        self._clock, self._sleep = clock, sleep
        self._frames = threading.Condition()
        self._jpeg: bytes | None = None         # the newest camera frame nobody has read yet
        self._picture = None, float("-inf")     # the newest one and when it came, for the greeter
        self.on_sound = None                    # the greeter's ear: a copy of the microphone's sound (int16, 16 kHz)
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
        self.known_faces = None                 # the greeter's: the names in a picture, for a chat (the robot app asks)
        self.on_robot_key = lambda key: None    # Kebbi's dashboard connects it to another account
        self._dancing = False
        self._look = {"eyes": "asleep", "mode": None, "mood": None, "caption": "", "medicine": False, "visit": False,
                      "arms_down": False, "still": not self.motion}
        self._base: str | None = None           # the emotion that goes on underneath
        self._eyes: list | None = None          # where her eyes look on the screen; None: about the middle
        self.page_open = False                  # one of MedCare's pages covers her face

    # ── from Kebbi (the link's reader thread) ────────────────────────────
    def on_message(self, kind: bytes, payload: bytes) -> None:
        if kind == b"V":
            with self._frames:
                self._jpeg = payload
                self._picture = payload, self._clock()
                self._frames.notify_all()
        elif kind == b"M":
            if self.mic_volume:
                sound, tap = np.frombuffer(payload[:len(payload) & ~1], dtype="<i2"), self.on_sound
                if tap is not None:
                    tap(sound)
                with self._mic_lock:
                    self._mic.append(sound)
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
            elif message.get("type") == "page":
                self.page_open = message.get("open") is True
            elif message.get("type") == "robot_key":
                self.on_robot_key(str(message.get("key")))
            elif message.get("type") == "log":
                log.info("[KEBBI] %s", message.get("text"))

    def on_connect(self, hello: dict) -> None:
        """Kebbi starts knowing nothing: what it should show, hear and hold now."""
        if hello.get("device", device.NAME) != device.NAME:   # the 0.5.0 APK says nothing about it
            log.error("Kebbi's app was built for %s, this program uses %s: start it again with MEDCARE_KEBBI_DEVICE=%s",
                      hello["device"], device.NAME, hello["device"])
        self.link.send_json(type="mic", on=bool(self.mic_volume))
        self.link.send_json(type="look", **self._look)
        self.link.send_json(type="base", id=self._base)
        self.link.send_json(type="eyes", at=self._eyes)
        with self._neck_lock:
            self._neck = (0.0, 0.0, 0.0, 0.0, 0.0)

    def on_disconnect(self) -> None:
        self._played.set()
        self.page_open = False
        with self._frames:
            self._jpeg, self._picture = None, (None, float("-inf"))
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

    def picture(self) -> tuple[bytes | None, float]:
        """The newest camera picture (JPEG) and when it came; the bridge still gets it too."""
        with self._frames:
            return self._picture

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
        return self.play_sound(*read_wav(Path(path)), wait, should_stop)

    def play_sound(self, samples: np.ndarray, rate: int, wait: bool = True, should_stop=None) -> bool:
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

    def show_words(self, hers: str, yours: str) -> None:
        """The subtitles: her words and the words she heard, over the line under the face until the app takes them away
        (MainActivity.java). Never logged."""
        yours = yours.lstrip("。，、.,!?！？ ")   # GPT-Live puts the end of their sentence before the next one
        self.link.send_json(type="words", hers=traditional(hers), yours=traditional(yours))

    def show_page(self, go: str, account: int) -> str | None:
        """One of MedCare's pages over her face, for this account's login only, or "down", "up" and "close" of the open
        one. Which page, and who may see it, is the server's rule. The reason when it cannot be; None: done."""
        if self._look["medicine"] or self._look["visit"]:
            return "medicine_first"   # the app keeps her face free for it
        if not go.startswith("/") and not self.page_open:
            return "no_page_open"
        return None if self.link.send_json(type="page", go=go, account=account) else "no_robot"

    def gesture(self, mode: str | None) -> None:
        self.show(mode=mode)
        self.base("talk" if mode == "speak" else None)

    def look_at(self, box) -> None:
        """Her eyes toward a face in the camera's picture ([x, y, w, h], 0-1), no motor; None: back to the middle.
        [right, down] on the screen, -1 to 1. The picture is not mirrored: a face at its left is on her left, which is
        the right of her screen for the person before her. The app moves the eyes there gently."""
        eyes = None
        if box:
            x, y, w, h = box[:4]
            eyes = [round(_clamp(1 - 2 * x - w, 1), 2), round(_clamp(2 * y + h - 1, 1), 2)]
        if eyes != self._eyes:
            self._eyes = eyes
            self.link.send_json(type="eyes", at=eyes)

    def set_still(self, still: bool) -> None:
        """No motor moves until it is called again: the face, the voice, the camera and the microphone go on."""
        self.motion = not still and NECK_MEASURED
        self.show(still=not self.motion)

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
            deadline = self._clock() + more.get("as", EMOTIONS[emotion])["seconds"] + PLAY_GRACE_SECONDS
            while not self._played.wait(0.05) and self._clock() < deadline:
                if self._playing != emotion:   # another took over: a stop from here would cut that one short
                    return "cancelled"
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
        if not self.link.connected or TAN_H is None:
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
        return {name: EMOTIONS[emotion]["does"] for name, emotion in MOVE_LIBRARIES.get(library, {}).items()}

    def play_move(self, library: str, name: str, should_stop) -> str:
        if name not in MOVE_LIBRARIES.get(library, {}):
            raise ValueError(f"Kebbi has no {library} move {name}")
        if not self.link.connected:
            raise RuntimeError("no_robot")
        return self.perform(MOVE_LIBRARIES[library][name], should_stop)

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
