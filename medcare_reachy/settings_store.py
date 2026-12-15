"""App settings entered on the robot's settings page, kept in a private JSON file on the robot."""

import json
import os
import threading
from pathlib import Path
from urllib.parse import urlparse

from medcare_reachy.bridge.config import LANGUAGES
from medcare_reachy.bridge.multimodal.governor import MODES as EMOTION_COMPUTE_MODES

# Local playback timing belongs to the robot: it feeds the SDK player through bridge stalls.
DEFAULT_SPEAKER_LEAD = 0.3

DEFAULT_PATH = Path.home() / ".medcare_reachy" / "settings.json"
DEFAULTS = {"app_url": "", "device_token": "", "language": "zh-TW", "capture_fps": 15.0, "vision_on_server": True,
            "checkin_ack": True, "checkin_gestures": True, "multimodal_emotion": True,
            "emotion_compute": "auto", "follow_face": True, "follow_face_chat": True, "idle_moves": True, "speech_wobble": True,
            "speaker_lead_seconds": DEFAULT_SPEAKER_LEAD, "mic_restore_volume": None}
# The server records doses automatically only at >= 12 fps. Computing landmarks on the robot reaches ~3 fps, so by
# default the robot only streams frames and the server computes them (vision_on_server).
MAX_FPS = 15.0
# Check-in conversations: Reachy says 「嗯」 the moment the patient pauses and a short thinking phrase (「我再想一下喔。」)
# once their words are in (checkin_ack), and moves its antennas, head and body while it prepares and speaks a reply
# (checkin_gestures).
# Either can be switched off here.
# Multimodal emotion while a dose is watched (face + voice + words, multimodal_emotion) and where it is computed:
# "auto" (the robot, falling back to the laptop when it can't keep up), "robot" or "laptop" (emotion_compute).
# follow_face: while a dose is watched the head keeps the verified patient's face centred (bridge/follow.py).
# follow_face_chat (0.18.5): in a chat the head's gaze follows the verified patient's face, also while Reachy speaks
# (bridge/follow.py ChatFollower: the gesture stream's gaze, never a goto); none with checkin_gestures off either.
# idle_moves: while awake in a chat, or waiting for family's answer, and nobody talks, a small idle movement now and
# then (bridge/idle.py, 0.18.2); none with checkin_gestures off either.
SWITCHES = ("vision_on_server", "checkin_ack", "checkin_gestures", "multimodal_emotion", "follow_face",
            "follow_face_chat", "idle_moves", "speech_wobble")
# speaker_lead_seconds (robot app 0.18.8): in a live chat, how far ahead of the moment it is heard Reachy's voice goes
# into the SDK's player, so a stall of the bridge never cuts it. bridge/live.py imports this default and limit.
# 0 is the just-in-time speaker of 0.18.7, for an A/B by ear.
MAX_SPEAKER_LEAD = 0.5
# mic_restore_volume: the microphone volume (1-100) to restore once the Reachy card's microphone switch is on again,
# kept while this app has the microphone muted (bridge/microphone.py, quick fix 8), else None. Never on the form.
# The settings page's saves and the bridge's writes of it run on different threads: each reads, changes and writes
# the file under this lock, so neither undoes the other.
_WRITE_LOCK = threading.Lock()


class SettingsError(ValueError):
    pass


class SettingsStore:
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)

    def load(self) -> dict:
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            stored = {}
        settings = {**DEFAULTS, **{k: v for k, v in stored.items() if k in DEFAULTS}}
        settings["mic_restore_volume"] = _restore_volume(settings["mic_restore_volume"])
        return settings

    def save(self, update: dict) -> dict:
        with _WRITE_LOCK:
            settings = self.load()
            for key in ("app_url", "language", "capture_fps", "emotion_compute", "speaker_lead_seconds", *SWITCHES):
                if key in update and update[key] is not None:
                    settings[key] = update[key]
            # The key is write-only: an empty field on the form means "keep the current key".
            token = (update.get("device_token") or "").strip()
            if token:
                settings["device_token"] = token
            settings = validate(settings)
            self._write(settings)
        return settings

    def remember_mic_volume(self, volume: int | None) -> None:
        """The microphone volume to restore (bridge/microphone.py), or None to forget it; the other settings stay."""
        with _WRITE_LOCK:
            settings = self.load()
            settings["mic_restore_volume"] = _restore_volume(volume)
            self._write(settings)

    def _write(self, settings: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)   # the device key acts as this robot; keep it private to the app user
        except OSError:
            pass
        tmp.replace(self.path)

    @staticmethod
    def configured(settings: dict) -> bool:
        return bool(settings["app_url"]) and settings["device_token"].startswith("rdv1.")


def _restore_volume(value) -> int | None:
    """A volume the microphone switch would restore (1-100), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 100 else None


def validate(settings: dict) -> dict:
    url = str(settings["app_url"]).strip().rstrip("/")
    if url:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.path not in ("", "/"):
            raise SettingsError("Server address must look like http://192.168.1.20:8001")
    token = str(settings["device_token"]).strip()
    if token and not token.startswith("rdv1."):
        raise SettingsError("The robot key starts with rdv1. (Settings → Reachy robot → Pair)")
    if settings["language"] not in LANGUAGES:
        raise SettingsError(f"Language must be one of {', '.join(LANGUAGES)}")
    try:
        fps = float(settings["capture_fps"])
    except (TypeError, ValueError) as exc:
        raise SettingsError("Camera rate must be a number") from exc
    if not 1.0 <= fps <= MAX_FPS:
        raise SettingsError(f"Camera rate must be between 1 and {MAX_FPS:g} fps")
    for key in SWITCHES:
        if not isinstance(settings[key], bool):
            raise SettingsError(f"{key} must be true or false")
    compute = str(settings.get("emotion_compute", DEFAULTS["emotion_compute"])).strip().lower()
    if compute not in EMOTION_COMPUTE_MODES:
        raise SettingsError(f"Emotion compute must be one of {', '.join(EMOTION_COMPUTE_MODES)}")
    lead = settings.get("speaker_lead_seconds", DEFAULTS["speaker_lead_seconds"])
    try:
        lead = float(lead) if not isinstance(lead, bool) else None
    except (TypeError, ValueError):
        lead = None
    if lead is None or not 0.0 <= lead <= MAX_SPEAKER_LEAD:   # NaN is never within it either
        raise SettingsError(f"Speaker lead must be a number of seconds from 0 to {MAX_SPEAKER_LEAD:g}")
    return {"app_url": url, "device_token": token, "language": settings["language"], "capture_fps": fps,
            "emotion_compute": compute, "speaker_lead_seconds": lead, **{key: settings[key] for key in SWITCHES},
            "mic_restore_volume": _restore_volume(settings.get("mic_restore_volume"))}


def public_view(settings: dict) -> dict:
    """Never send the key back to the browser; only whether one is set."""
    return {"app_url": settings["app_url"], "language": settings["language"],
            "capture_fps": settings["capture_fps"], **{key: settings.get(key, True) for key in SWITCHES},
            "emotion_compute": settings.get("emotion_compute", DEFAULTS["emotion_compute"]),
            "speaker_lead_seconds": settings.get("speaker_lead_seconds", DEFAULTS["speaker_lead_seconds"]),
            "device_token_set": bool(settings["device_token"])}
