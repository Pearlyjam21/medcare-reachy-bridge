"""The greeter (27 Dec 2026): while 小慈 rests, she says hello to the people the team's face service (Jetson2) knows.

The user's rules:
- somebody she knows: hello by name, then she listens a few seconds; an answer starts a chat without her name;
- whoever goes out of her view and comes in again is called by name again, also during a chat (29 Dec 2026; before that
  only after 30 minutes away): away is AWAY_SECONDS of looking without seeing them;
- a stranger: she asks their name, and after a yes saves name and face in the face service with the label `guest`;
- the patient's own chat (their memory and medicine) only when nobody else is in the picture from the hello to the
  answer: in a group nobody can tell who answered, so it is a visitor's chat;
- everybody she knows there gets a hello before an answer starts a chat; after a visit or a chat only the one who had it
  counts as greeted (27 Dec 2026);
- during a chat she goes on looking (29 Dec 2026): the server hears whom she knows there now, and says the hello itself
  between two turns (_in_chat). No picture during a medicine visit, a call or a page on her screen;
- pictures go to the face service only while a face is near her (this laptop looks first, FaceFinder).

The face service only says whose name she says. Logging in, the patient's identity and every dose stay with the MedCare
server's own face check. The words, the voice and the chat are the server's (its docs/notes/greeter.md); a medicine visit
or a chat always goes first (`busy`). Who was seen and when stays in memory only; names, words, pictures and keys are
never logged. home/.medcare_kebbi/greeter.json holds its settings: on, url, key, patient (Greeter.set_patient).
"""

import base64
import hashlib
import io
import json
import logging
import queue
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np

from host.robot_app import ROBOT_APP

log = logging.getLogger("kebbi.greeter")

AWAY_SECONDS = 5.0                # looked for and not seen this long: somebody has left, and their next hello is due.
                                  # Shorter, a head turned away for a moment would be greeted again
COUNTED_SECONDS = 1.0             # of that, one look counts this much at most: a time she did not look is no absence
NEAR = 0.12                       # a face this high in the picture (1 = all of it) stands in front of her: about 1.5 m
KNOWN_NEAR = 0.085                # somebody she knows gets a hello from about 2 m. No further: the face service does not
                                  # look at faces under 40 of the picture's 480 lines
FOUND_NEAR = 0.05                 # the same by this laptop's own detector, whose box is smaller
EMPTY_LOOK_SECONDS = 0.5          # between two looks with nobody near,
LOOK_SECONDS = 0.3                # with somebody she has not settled yet,
SETTLED_LOOK_SECONDS = 0.7        # and else, also while she speaks or listens. No longer: the face service gives a face
                                  # a new number after 1.2 s without a picture (measured 27 Dec 2026; 1.0 s is fine)
PICTURE_FRESH_SECONDS = 1.0
ACCEPT, STRANGER = 0.5, 0.3       # the face service's own limits: known from 0.5, a stranger below 0.3. In between she
KNOWN_LOOKS, STRANGER_LOOKS = 2, 5   # never guesses. Looks in a row that say the same before she speaks
UNSURE_SECONDS = 6.0              # neither known nor a stranger this long: she asks the name, and saves nothing
STRANGER_PAUSE_SECONDS = 120.0    # after a stranger who did not answer or said no, before she asks another
REFUSED_GAP_SECONDS = 30.0        # and after a no, only once no stranger was in view this long: it may be the same one
AFTER_VISIT_SECONDS = 15.0        # after a visit or a chat: the one who had it (_chatted) gets no hello
WHY_SECONDS = 300.0               # the log says why somebody gets no hello, each reason once in this time
SAME_PICTURE_LOOKS = 5            # one picture, sent until the face service has decided on every face: a known one at the
                                  # 3rd look, a stranger at the 5th (measured 27 Dec 2026, about 0.2 s a look)
LISTEN_SECONDS = 6.0              # for the first word of an answer
LINE_KEPT_SECONDS = 600.0          # a line's sound: whose voice she has can be changed on the server
AFTER_LINE_SECONDS = 0.4          # Kebbi's speaker ends a little after the laptop thinks it does
TASK_SECONDS = 10.0               # the chat the server started reaches the robot's program within about a second
TROUBLE_SECONDS = 15.0            # after a service did not answer
PICTURES, MIN_PICTURES = 5, 3     # of a guest, saved after their yes
FRONTAL_YAW, FRONTAL_PITCH, MIN_QUALITY = 25.0, 25.0, 0.5
LISTENING = {"zh-TW": "我在聽您說話", "en": "I am listening"}

RATE, WINDOW = 16000, 512         # the voice detector's
LEAD_SECONDS = 0.6                # kept from before the detector noticed the voice
END_PAUSE_SECONDS = 0.6           # quiet after the detector's own pause: the answer is over
MAX_ANSWER_SECONDS = 12.0


@dataclass
class Face:
    """One face as the face service answers it; `box` [x, y, width, height] in parts of the picture."""
    box: list
    track: int
    person: int | None = None
    name: str = ""
    score: float = 0.0
    status: str = ""
    yaw: float = 0.0
    pitch: float = 0.0
    quality: float = 0.0

    @property
    def verdict(self) -> str:
        """known, stranger or unsure. "checking" is known too: it only waits for a blink, which a hello does not need."""
        if self.person is not None and self.score >= ACCEPT:
            return "known"
        return "stranger" if self.status == "unknown" and self.score < STRANGER else "unsure"

    @property
    def near_from(self) -> float:
        return KNOWN_NEAR if self.verdict == "known" else NEAR


@dataclass
class Track:
    """What the looks at one face said so far."""
    verdict: str
    person: int | None
    since: float
    seen_at: float
    looks: int = 1
    settled: bool = False         # greeted, asked, or there since a visit
    who: int | None = None        # the last person it was known as


@dataclass
class Person:
    seen_at: float                # by Greeter._watched
    name: str
    greeted: bool = False


@dataclass
class Guest:
    """The stranger she is talking with: pictures of them, in memory until they answered."""
    track: int
    pictures: list = field(default_factory=list)   # (quality, JPEG)
    taken_at: float = float("-inf")


class Refused(Exception):
    """The MedCare server's answer was no; the code says why."""


class FaceFinder:
    """The faces in a picture, found on this laptop with the robot app's own small face detector."""

    def __init__(self, models: Path = ROBOT_APP / "medcare_reachy" / "vision_models"):
        from medcare_reachy.bridge import mp_geometry, vision

        self.geo, self.vision, self.spec = mp_geometry, vision, vision.FACE.detector
        self.model = vision.OnnxModel(models / "face_detector.onnx")
        self.anchors = mp_geometry.ssd_anchors(self.spec.size, self.spec.strides)
        self.boxes = self.model.output_named_by_size(len(self.anchors) * (4 + 2 * self.spec.keypoints))
        self.scores = self.model.output_named_by_size(len(self.anchors))

    def __call__(self, jpeg: bytes) -> list[float]:
        """How high each face is, in parts of the picture's height."""
        from PIL import Image

        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        width, height, part = image.width, image.height, image.width / 2
        # The detector is made for faces close by: six overlapping parts bring the others closer. A face 2 m away needs
        # smaller ones (measured with made-up faces, 27 Dec 2026: found in 27 of 30 pictures, without them in 2 of 30);
        # they cost about 0.14 s, so only when nobody is nearer.
        found = self._find(image, [(width / 2, height / 2, float(max(image.size)))] + [
            (x, y, part) for x in (part / 2, part, 1.5 * part) for y in (part / 2, height - part / 2)])
        if not any(high >= FOUND_NEAR for high in found):
            small = width / 4
            found += self._find(image, [(float(x), float(y), small) for x in np.linspace(small / 2, width - small / 2, 6)
                                        for y in np.linspace(small / 2, height - small / 2, 4)])
        return found

    def _find(self, image, views: list) -> list[float]:
        found = []
        for x, y, side in views:
            out = self.model.run(self.vision.crop(image, self.geo.Roi(x, y, side, side, 0.0), self.spec.size,
                                                  self.spec.value_range))
            boxes = self.geo.decode(out[self.boxes], out[self.scores], self.anchors, self.spec, self.vision.MIN_DETECTION)
            found += [float(box[3]) * side / image.height for _, box, _ in self.geo.weighted_nms(*boxes, limit=10)]
        return found


class FaceService:
    """The team's face service. Its key can do everything there; this class only asks and adds a guest."""

    def __init__(self, url: str, key: str, transport=None):
        self.http = httpx.Client(base_url=url, headers={"X-API-Key": key}, timeout=5.0, transport=transport)
        self.client = f"xiaoci-greeter-{uuid.uuid4().hex[:6]}"   # its log shows who asked; a new run, new tracks

    def look(self, jpeg: bytes) -> list[Face]:
        answer = self.http.post("/api/recognize", params={"client_id": self.client}, content=jpeg,
                                headers={"Content-Type": "image/jpeg"})
        answer.raise_for_status()
        answer = answer.json()
        width, height = answer["image_size"]
        return [Face([f["box"][0] / width, f["box"][1] / height, f["box"][2] / width, f["box"][3] / height],
                     f.get("track_id"), f.get("person_id"), f.get("name") or "", f.get("score") or 0.0,
                     f.get("status") or "", f.get("yaw") or 0.0, f.get("pitch") or 0.0, f.get("quality") or 0.0)
                for f in answer["faces"] if f.get("status") not in ("spoof", "too_small")]

    def people(self) -> list[dict]:
        answer = self.http.get("/api/persons")
        answer.raise_for_status()
        answer = answer.json()
        return [{"id": p["id"], "name": p["name"], "label": p.get("label")}
                for p in (answer if isinstance(answer, list) else answer["persons"])]

    def save_guest(self, name: str, pictures: list[bytes]) -> int | None:
        """The new person's number, or None: not saved (the service knows this face already, or could not use it)."""
        answer = self.http.post("/api/enroll/photos", data={"name": name, "label": "guest"}, timeout=20.0,
                                files=[("files", (f"{i}.jpg", p, "image/jpeg")) for i, p in enumerate(pictures)])
        answer.raise_for_status()
        answer = answer.json()
        if answer.get("ok"):
            return answer["person"]["id"]
        log.info("[GREETER] the face service did not save the guest: %s", answer.get("error"))
        return None


class MedCare:
    """The server's greeting routes. `settings()`: the robot app's settings now (Kebbi may change account)."""

    def __init__(self, settings, transport=None):
        self.settings, self.http, self.lines = settings, httpx.Client(timeout=25.0, transport=transport), {}

    def _post(self, what: str, **body) -> dict:
        settings = self.settings()
        answer = self.http.post(f"{settings['app_url'].rstrip('/')}/api/device/greeting/{what}",
                                json={**body, "language": settings["language"]},
                                headers={"Authorization": f"Bearer {settings['device_token']}"})
        if answer.status_code == 200:
            return answer.json()
        try:
            detail = answer.json().get("detail")
        except ValueError:
            detail = None
        raise Refused(detail if isinstance(detail, str) else f"HTTP {answer.status_code}")

    def line(self, kind: str, name: str | None) -> tuple[str, np.ndarray]:
        """The line's words and its sound (float, 16 kHz), kept in memory for a while: the second time she speaks at once."""
        which = kind, name, self.settings()["language"]
        kept = self.lines.get(which)
        if kept is None or time.monotonic() - kept[0] > LINE_KEPT_SECONDS:
            answer = self._post("line", kind=kind, name=name)
            with wave.open(io.BytesIO(base64.b64decode(answer["wav"]))) as wav:
                sound = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
            kept = self.lines[which] = time.monotonic(), answer["text"], sound
        return kept[1:]

    def answer(self, pcm: bytes, said: str | None) -> tuple[str, str | None]:
        got = self._post("answer", audio=base64.b64encode(pcm).decode(), said=said)
        return got["kind"], got["name"]

    def chat(self, kind: str, name: str | None, pcm: bytes, patient: bool, patient_greeted: bool) -> None:
        self._post("chat", kind=kind, name=name, audio=base64.b64encode(pcm).decode(), patient=patient,
                   patient_greeted=patient_greeted, request_id=str(uuid.uuid4()))

    def here(self, people: list[dict]) -> None:
        self._post("here", people=people)


class Ear:
    """One answer: from shortly before the first word until it is quiet. `put` is the link's thread."""

    def __init__(self, make_vad):
        self.vad, self.chunks = make_vad(), queue.SimpleQueue()
        self.put = self.chunks.put
        self.open()

    def open(self) -> None:
        self._waiting()
        self.vad.reset()
        self.left, self.sound = np.zeros(0, dtype=np.int16), []
        self.first = self.last = None   # the windows of the first and the latest speech

    def _waiting(self) -> list:
        return [self.chunks.get_nowait() for _ in range(self.chunks.qsize())]

    def hear(self) -> None:
        self.left = np.concatenate([self.left, *self._waiting()])
        while len(self.left) >= WINDOW:
            window, self.left = self.left[:WINDOW], self.left[WINDOW:]
            self.vad.accept_waveform(window.astype(np.float32) / 32768)
            if self.vad.is_speech_detected():
                self.first = len(self.sound) if self.first is None else self.first
                self.last = len(self.sound)
            self.sound.append(window)
        while not self.vad.empty():
            self.vad.pop()

    @property
    def done(self) -> bool:
        return self.first is not None and (
            (len(self.sound) - 1 - self.last) * WINDOW >= END_PAUSE_SECONDS * RATE
            or (len(self.sound) - self.first) * WINDOW >= MAX_ANSWER_SECONDS * RATE)

    def answer(self) -> bytes:
        start = max(0, self.first - int(LEAD_SECONDS * RATE / WINDOW))
        return np.concatenate(self.sound[start:]).astype("<i2").tobytes()


class Greeter:
    """`robot`: KebbiRobot; `runner()`: the bridge's runner now; `find`, `faces`, `server`, `ear`: the classes above."""

    def __init__(self, robot, runner, server, *, path: Path, faces=None, find=None, ear=None, clock=time.monotonic,
                 sleep=time.sleep):
        self.robot, self.runner, self.server, self.path = robot, runner, server, path
        self.faces, self.find, self.ear = faces, find, ear
        self.clock, self.sleep = clock, sleep
        self.settings = {"on": False, "url": "", "key": "", "patient": None, "patient_robot": None}
        if path.exists():
            self.settings.update(json.loads(path.read_text(encoding="utf-8")))
        self.text: str | None = None            # what Kebbi's screen says while she greets
        self.problem: str | None = None         # for the page: why she does not greet
        self.people: dict[int, Person] = {}
        self.tracks: dict[int, Track] = {}
        self.guest: Guest | None = None
        self._box = None                        # where her eyes look
        self._facing: int | None = None         # the face she speaks to
        self._around: set = set()               # (track, person) of every face since the look before a greeting
        self._strangers_from = self._quiet_until = self._visit_until = float("-inf")
        self._refused = self._was_busy = False
        self._chatted: int | None = None        # whose visit or chat has just ended (their face's track)
        self._own_chat = False                  # it began with her hello, or she looked during it: whom she knew has had one
        self._faces: list[Face] = []            # in front of her at the last look
        self._told: dict[tuple, float] = {}     # what the log said about whom, and when (_why_not)
        self._looked_at = float("-inf")
        self._watched = 0.0                     # how long she has looked, altogether
        self._reported: set | None = None       # whom the server knows to be there in this chat

    # ── settings ─────────────────────────────────────────────────────────
    def _save(self) -> None:
        self.path.write_text(json.dumps(self.settings, indent=2), encoding="utf-8")

    def switch(self, on: bool) -> None:
        self.settings["on"], self.problem = on, None
        self._save()
        log.info("[GREETER] switched %s", "on" if on else "off")

    def _robot_now(self) -> str:
        return hashlib.sha256(self.server.settings()["device_token"].encode()).hexdigest()[:16]

    def set_patient(self, person: int | None) -> None:
        """Which person of the face service is this account's patient; everybody else is a visitor. It counts only for
        the account Kebbi has now: with another one, nobody is taken for that patient."""
        self.settings["patient"] = person
        self.settings["patient_robot"] = None if person is None else self._robot_now()
        self._save()

    def status(self) -> dict:
        """For the page (this laptop only)."""
        runner = self.runner()
        waits = ("" if not self.settings["on"] else "Kebbi is not connected" if not self.robot.link.connected
                 else "the medicine program is starting" if runner is None else "a visit or a chat is on" if self.busy()
                 else "" if self.may_listen() else "She can say hello, but not listen: the microphone, the consent for "
                 "chats or the switch for calling her name is off, or the server does not answer")
        return {"on": self.settings["on"], "problem": self.problem or waits or None,
                "patient": self.settings["patient"] if self.is_patient(self.settings["patient"]) else None}

    def known(self) -> list[dict]:
        """Everybody in the face service, for choosing the patient on the page."""
        return self._service().people() if self.settings["key"] else []

    def is_patient(self, person: int | None) -> bool:
        return (person is not None and person == self.settings["patient"]
                and self.settings["patient_robot"] == self._robot_now())

    # ── the loop ─────────────────────────────────────────────────────────
    def run(self, stopping: threading.Event) -> None:
        pause = 1.0
        while not stopping.wait(pause):
            try:
                pause = self.step()
            except Refused as why:
                pause = self._trouble(f"the MedCare server said no: {why}")
            except httpx.HTTPError as error:
                pause = self._trouble(f"no answer from {error.request.url.host} ({type(error).__name__})")
            except Exception:   # never the program's end
                log.exception("[GREETER] failed")
                pause = self._trouble("something went wrong (see host.log)")

    def _trouble(self, what: str) -> float:
        if what != self.problem:
            log.warning("[GREETER] %s", what)
        self.problem = what
        return TROUBLE_SECONDS

    def busy(self) -> bool:
        """A visit, a chat or a call is on (or its end hands over to one), somebody uses a page on her screen, or Kebbi is
        away."""
        runner = self.runner()
        return (runner is None or runner.slot is not None or getattr(runner, "handoff_at", None) is not None
                or self.robot.page_open or not self.robot.link.connected)

    def chatting(self) -> bool:
        """A live chat is on, and not its medicine part, a call or a page."""
        slot = getattr(self.runner(), "slot", None)
        return (getattr(slot, "live", None) is not None and getattr(slot, "state", None) == "CHECKIN"
                and not self.robot.page_open and self.robot.link.connected)

    def may_listen(self) -> bool:
        """The microphone switch, the consent and the wake call's switch: the robot app's own answer for her name."""
        return bool(getattr(getattr(self.runner(), "wake", None), "armed", False)) and self.robot.mic_volume > 0

    def step(self) -> float:
        """One look and, if somebody is to be greeted, the greeting. The seconds until the next."""
        if not self.settings["on"]:
            return 1.0
        if not self._ready():
            return TROUBLE_SECONDS
        chat = self.chatting()
        if not chat:
            self._reported = None
        if self.busy() and not chat:
            if getattr(self.runner(), "slot", None) is not None:   # not: Kebbi was away
                self._was_busy = True
                self._tell("she greets nobody now", "a visit or a chat is on")
            self.tracks.clear()
            return 0.5
        if self._was_busy:
            self._was_busy, self._chatted = False, None
            # As a chat opens, too, whoever has it is there already; within AWAY_SECONDS nobody can have come in again
            self._visit_until = self.clock() + (AWAY_SECONDS if chat else AFTER_VISIT_SECONDS)
        if self.clock() >= self._visit_until:
            self._own_chat = chat   # during one, too, whom she knows there gets a hello
        if chat:
            return self._in_chat()
        self._around = set()
        faces = self._look()
        self.problem = None
        for face in faces:
            what = self._due(face, largest=face is faces[0])
            if what:
                self._greet(face, what)
                return LOOK_SECONDS
        if not faces:
            return EMPTY_LOOK_SECONDS
        return SETTLED_LOOK_SECONDS if all(self.tracks[face.track].settled for face in faces) else LOOK_SECONDS

    def _in_chat(self) -> float:
        """One look during a chat. Only the server speaks then: it hears whom she knows there whenever that changes, and who
        of them has just come in."""
        came = {face.person for face in self._look() if self._due(face, largest=False) == "hello"}
        self.problem = None
        here = {number for number, person in self.people.items()
                if (person.greeted or number in came) and self._watched - person.seen_at < AWAY_SECONDS}
        if came or here != self._reported:
            try:
                self.server.here([{"name": self.people[number].name, "patient": self.is_patient(number),
                                   "came": number in came} for number in here])
            except Refused as why:
                if str(why) != "no_chat":
                    raise
                return SETTLED_LOOK_SECONDS   # it is about to begin, or over: told at the next look
            self._reported = here
            for number in came:
                self.people[number].greeted = True
                log.info("[GREETER] person %s came into the chat", number)
        return SETTLED_LOOK_SECONDS

    def _ready(self) -> bool:
        if not self.settings["key"] or not self.settings["url"]:
            self._trouble("the face service's address and key are not in greeter.json")
            return False
        self._service()
        if self.find is None:
            self.find = FaceFinder()
        if self.ear is None:
            from medcare_reachy.bridge import voice

            self.ear = Ear(lambda: voice.make_vad(voice.STT_DIR))
        return True

    def _service(self) -> FaceService:
        if self.faces is None:
            self.faces = FaceService(self.settings["url"], self.settings["key"])
        return self.faces

    # ── who is there ─────────────────────────────────────────────────────
    def known_faces(self, jpeg: bytes) -> list[str]:
        """Whom she knows in this picture (any thread): somebody asked her in a chat. Not the patient, whom only the
        server's own check names. Switched off, no picture leaves this laptop."""
        if not self.settings["on"]:
            return []
        for _ in range(SAME_PICTURE_LOOKS):
            faces = self._service().look(jpeg)
            if not any(face.status == "pending" for face in faces):
                break
        names = [face.name for face in faces if face.verdict == "known" and not self.is_patient(face.person)]
        log.info("[GREETER] asked who is there: %d faces, %d known besides the patient", len(faces), len(names))
        return names

    def _look(self) -> list[Face]:
        """The faces in front of her now, the largest first. Without one near, the picture stays on this laptop."""
        now, last, self._faces = self.clock(), self._looked_at, []
        self._looked_at = now
        self.tracks = {k: t for k, t in self.tracks.items() if now - t.seen_at < AWAY_SECONDS}
        jpeg, at = self.robot.picture()
        fresh = jpeg is not None and now - at <= PICTURE_FRESH_SECONDS
        if not fresh:
            self._tell("she sees nobody", "no new picture from Kebbi's camera")
            self._box = None
            return []
        every = self.faces.look(jpeg) if any(high >= FOUND_NEAR for high in self.find(jpeg)) else []
        self._watched += min(now - last, COUNTED_SECONDS)
        self._around |= {(face.track, face.person) for face in every}
        faces = sorted((f for f in every if f.box[3] >= f.near_from), key=lambda f: -f.box[2] * f.box[3])
        self._box = next((face.box for face in faces if face.track == self._facing), None)
        if faces and self._chatted is None and now < self._visit_until:   # the patient, else whoever is nearest
            nearest = next((face.track for face in faces if not self._own_chat or face.verdict != "known"), None)
            self._chatted = next((face.track for face in faces if self.is_patient(face.person)), nearest)
        for face in faces:
            self._note(face, now)
            if self.guest is not None and face.track == self.guest.track:
                self._picture(jpeg, face, every, now)
        for face in every:
            track = self.tracks.get(face.track)
            if track is not None and track.who is not None:   # turned away or further off now, but still there
                track.seen_at, self.people[track.who].seen_at = now, self._watched
            self._why_not(face, face in faces, now)
        self._faces = faces
        return faces

    def _tell(self, who: str, why: str, more: str = "") -> None:
        now = self.clock()
        if now - self._told.get((who, why), float("-inf")) >= WHY_SECONDS:
            self._told[who, why] = now
            log.info("[GREETER] %s, %s%s", who, why, more)

    def _why_not(self, face: Face, near: bool, now: float) -> None:
        """For the log: why this face gets no hello. The face service's number of a person, never a name."""
        track, more = self.tracks.get(face.track), ""
        if not near:
            why, more = "too far away", f" ({face.box[3]:.2f}, from {face.near_from:g})"
        elif track.settled:
            why = "just had a visit or a chat" if now < self._visit_until else "greeted or asked already"
        elif face.verdict == "unsure":
            why, more = "not sure who it is", f" ({face.score:.2f})"
        elif face.verdict == "stranger" and now < self._strangers_from:
            why = "she asked a stranger a moment ago"
        elif face.verdict == "stranger" and not self.may_listen():
            why = "she may not listen"
        else:
            return
        who = (f"person {face.person}: no hello" if face.verdict == "known"
               else "a stranger: not asked" if face.verdict == "stranger" else "somebody: no hello")
        self._tell(who, why, more)

    def _note(self, face: Face, now: float) -> None:
        verdict, track = face.verdict, self.tracks.get(face.track)
        if track is None:
            track = self.tracks[face.track] = Track(verdict, face.person, now, now)
        elif (track.verdict, track.person) == (verdict, face.person) or verdict == track.verdict == "unsure":
            track.looks += 1
        else:   # a stranger she has just asked stays asked, whatever the service says next
            track.verdict, track.person, track.since, track.looks = verdict, face.person, now, 1
            track.settled = track.settled and verdict != "known"
        track.seen_at = now
        if now < self._visit_until and (face.track == self._chatted or self.is_patient(face.person)):
            track.settled = True
        if verdict == "known":
            person = self.people.setdefault(face.person, Person(self._watched, face.name))
            if self._watched - person.seen_at >= AWAY_SECONDS:
                person.greeted = False
            person.seen_at, person.name, track.who = self._watched, face.name, face.person
            person.greeted = track.settled = person.greeted or track.settled
        elif verdict == "stranger" and self._refused and now < self._strangers_from:
            self._strangers_from = max(self._strangers_from, now + REFUSED_GAP_SECONDS)

    def _due(self, face: Face, largest: bool) -> str | None:
        """What she does about this face now: "hello", "ask" (a stranger), "name" (unsure who: ask, save nothing)."""
        track = self.tracks[face.track]
        if track.settled:
            return None
        if track.verdict == "known":
            greeted = self.people[track.person].greeted   # perhaps a moment ago, when this face had another number
            return "hello" if track.looks >= KNOWN_LOOKS and not greeted else None
        if not largest or abs(face.yaw) > FRONTAL_YAW or self.clock() < self._strangers_from or not self.may_listen():
            return None
        if track.verdict == "stranger":
            return "ask" if track.looks >= STRANGER_LOOKS else None
        return "name" if self.clock() - track.since >= UNSURE_SECONDS else None

    def _next_known(self) -> Face | None:
        """Somebody she knows who waits for a hello, by the last look."""
        return next((face for face in self._faces if self._due(face, largest=False) == "hello"), None)

    def face(self) -> list | None:
        """Where her eyes look while she greets (any thread)."""
        return self._box

    def _picture(self, jpeg: bytes, face: Face, every: list[Face], now: float) -> None:
        """One more picture of the guest, cut out so that nobody else is in it."""
        if (face.verdict == "known" or abs(face.yaw) > FRONTAL_YAW or abs(face.pitch) > FRONTAL_PITCH
                or face.quality < MIN_QUALITY or now - self.guest.taken_at < SETTLED_LOOK_SECONDS / 2):
            return
        from PIL import Image

        x, y, w, h = face.box
        left, top, right, bottom = x - w / 2, y - h / 2, x + 1.5 * w, y + 1.5 * h
        if any(f is not face and f.box[0] < right and f.box[0] + f.box[2] > left
               and f.box[1] < bottom and f.box[1] + f.box[3] > top for f in every):
            return
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        cut = image.crop((max(0, int(left * image.width)), max(0, int(top * image.height)),
                          min(image.width, int(right * image.width)), min(image.height, int(bottom * image.height))))
        out = io.BytesIO()
        cut.save(out, "JPEG", quality=92)
        best = sorted([*self.guest.pictures, (face.quality, out.getvalue())], key=lambda p: -p[0])
        self.guest.pictures = best[:PICTURES]
        self.guest.taken_at = now

    # ── the greeting ─────────────────────────────────────────────────────
    def _greet(self, face: Face, what: str) -> None:
        wake = getattr(self.runner(), "wake", None)
        ear = getattr(wake, "ear", None)
        self._facing, self._box = face.track, face.box
        self.robot.show(eyes="awake")
        if ear is not None:
            ear.hits_allowed = lambda: False   # an answer that holds her name is the greeter's: never two chats
        try:
            if what == "hello":
                self._hello(face)
            else:
                self._ask(face, may_save=what == "ask")
        finally:
            self.robot.on_sound = None
            if ear is not None:
                ear.hits_allowed = wake.hits_allowed
            self.text = self.guest = self._facing = self._box = None
            self.robot.gesture(None)   # also under a visit that began: it does not know that she was talking
            if not self.busy():
                self.robot.show(eyes="asleep")

    def _hello(self, face: Face) -> None:
        """A hello to everybody she knows there, one after the other. Then an answer starts a chat."""
        to = answer = None
        while face is not None and not self.busy():
            self._facing, self._box = face.track, face.box
            if self._say_hello(face) and answer is None:
                to = face   # an answer is to her last hello
            face = self._next_known()
            if face is None and to is not None and answer is None and self.may_listen():
                answer = self._listen(self._next_known)
                face = self._next_known()   # also after an answer: during the chat she greets nobody
        if answer is not None:
            alone = all(to.track == track or to.person == person for track, person in self._around)
            self._chat("hello", to.name, answer, alone and self.is_patient(to.person))

    def _say_hello(self, face: Face) -> bool:
        try:
            said = self._say("hello", face.name)
        except Refused as why:
            if str(why) != "name_not_usable":
                raise
            log.warning("[GREETER] person %s has a name the server cannot say: no hello", face.person)
            said = False
        self.tracks[face.track].settled = self.people[face.person].greeted = True
        if said:
            log.info("[GREETER] said hello to person %s of the face service", face.person)
        return said

    def _ask(self, face: Face, may_save: bool) -> None:
        self.tracks[face.track].settled = True
        self._strangers_from, self._refused = self.clock() + STRANGER_PAUSE_SECONDS, False
        self.guest = Guest(face.track) if may_save else None
        kind, name, pcm = self._question("ask", None, None)
        if kind in ("again", "none", "yes"):
            kind, name, pcm = self._question("ask_again", None, None)
        log.info("[GREETER] asked somebody for their name: %s", kind)
        if kind == "other":
            return self._chat("ask", None, pcm)
        if kind == "no":
            return self._declined()
        if kind != "name":
            return None
        if not may_save:
            return self._then("hello", name)
        kind, other, pcm = self._question("remember", name, name)
        if kind == "name" and other != name:   # 「不是，我叫小華」
            name = other
            kind, other, pcm = self._question("remember", name, name)
        log.info("[GREETER] asked whether to remember them: %s", kind)
        if kind == "yes":
            return self._then("saved" if self._remember(name) else "hello", name)
        if kind == "other":
            return self._chat("remember", name, pcm)
        return None if kind is None else self._declined()   # without a yes nothing is saved

    def _remember(self, name: str) -> bool:
        pictures = [picture for _, picture in self.guest.pictures]
        if len(pictures) < MIN_PICTURES:
            log.info("[GREETER] too few good pictures of the guest (%d): not saved", len(pictures))
            return False
        try:
            person = self.faces.save_guest(name, pictures)
        except httpx.HTTPError as error:
            log.warning("[GREETER] the guest was not saved (%s)", type(error).__name__)
            person = None
        if person is None:
            return False
        self.people[person] = Person(self._watched, name, greeted=True)
        if self.guest.track in self.tracks:
            self.tracks[self.guest.track].who = person   # still there, until the service knows them
        self._strangers_from = float("-inf")   # the next stranger may be asked at once
        log.info("[GREETER] saved a guest: person %s of the face service", person)
        return True

    def _declined(self) -> None:
        self._refused = True
        self._then("not_saved", None)

    def _then(self, kind: str, name: str | None) -> None:
        """The dialogue's last line; an answer to it starts a chat."""
        if self._say(kind, name):
            self._chat(kind, name, self._listen())

    def _question(self, kind: str, name: str | None, said: str | None) -> tuple[str | None, str | None, bytes | None]:
        """She asks; (what the answer is, the name in it, its sound). (None, None, None): nobody answered."""
        pcm = self._listen() if self._say(kind, name) else None
        return (None, None, None) if pcm is None else (*self.server.answer(pcm, said), pcm)

    def _chat(self, kind: str, name: str | None, pcm: bytes | None, patient: bool = False) -> None:
        if pcm is None or self.busy():
            return
        try:
            self.server.chat(kind, name, pcm, patient, self._patient_greeted())
        except Refused as why:
            if str(why) != "no_words":   # a noise is no answer
                raise
            log.info("[GREETER] no words in the answer: no chat")
            return
        self._own_chat = True
        log.info("[GREETER] a chat with %s starts", "the patient" if patient else "a visitor")
        self.robot.gesture("think")
        self._until(self.clock() + TASK_SECONDS)

    def _patient_greeted(self) -> bool:
        """The patient has had their hello, so the server says none when they come into a visitor's chat."""
        person = self.settings["patient"]
        known = self.people.get(person) if self.is_patient(person) else None
        return known is not None and known.greeted and self._watched - known.seen_at < AWAY_SECONDS

    # ── her voice and her ears ───────────────────────────────────────────
    def _say(self, kind: str, name: str | None) -> bool:
        """Say a line to its end; False when a visit began or Kebbi went away."""
        text, sound = self.server.line(kind, name)
        if self.busy() or not self.robot.play_sound(sound, RATE, wait=False):
            return False
        self._screen(text, "speak")
        self._until(self.clock() + len(sound) / RATE + AFTER_LINE_SECONDS)   # what follows waits for its end by itself
        return not self.busy()

    def _listen(self, waits=lambda: None) -> bytes | None:
        """What somebody answers (PCM16), or None: nobody spoke within LISTEN_SECONDS, a visit began, or somebody else
        waits for a hello (`waits`) and nobody speaks yet."""
        self._screen(LISTENING[self.server.settings()["language"]], None)
        self.ear.open()
        self.robot.on_sound = self.ear.put
        try:
            started = self.clock()
            while not self.busy():
                self.ear.hear()
                if self.ear.done:
                    return self.ear.answer()
                if self.ear.first is None and waits() is not None:
                    return None
                waited = self.clock() - started
                if waited >= LISTEN_SECONDS and self.ear.first is None or waited >= LISTEN_SECONDS + MAX_ANSWER_SECONDS:
                    return None
                self._watch()
            return None
        finally:
            self.robot.on_sound = None

    def _screen(self, text: str, mode: str | None) -> None:
        self.text = text
        self.robot.caption(text)
        self.robot.gesture(mode)

    def _until(self, end: float) -> None:
        while self.clock() < end and not self.busy():
            self._watch()

    def _watch(self) -> None:
        """A moment of a greeting: her eyes and the pictures go on. A look that fails costs the greeting nothing."""
        if self.clock() - self._looked_at >= SETTLED_LOOK_SECONDS:
            try:
                self._look()
            except httpx.HTTPError as error:
                log.warning("[GREETER] a look failed while she talks (%s)", type(error).__name__)
        self.sleep(0.05)
