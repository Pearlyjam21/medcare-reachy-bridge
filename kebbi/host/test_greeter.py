"""The greeter with made-up people: whom she greets, when, what she asks, and what leaves this laptop."""

import base64
import io
import json
import types
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

import host.robot_app   # noqa: F401 (finds medcare_reachy)
from host import greeter as g
from host.__main__ import Visit
from host.greeter import Ear, Face, FaceService, Greeter, MedCare, Refused
from host.test_host import body, jpeg

PICTURE = jpeg(color=(90, 120, 150))
MADE_UP_FACE = Path("C:/medcareai/crowd-test/faces/face_01.jpg")
ANSWER = b"\x01\x00" * 8000
KEY = {"on": True, "url": "https://faces.test", "key": "secret-key"}


def known(person, name, track=None, x=0.4, high=0.3, **more):
    return Face([x, 0.3, high * 0.6, high], track or person, person, name, **{"score": 0.8, "status": "checking", **more})


def stranger(track, x=0.4, high=0.3, **more):
    return Face([x, 0.3, high * 0.6, high], track, None, "", **{"score": 0.1, "status": "unknown", "quality": 0.9, **more})


class Faces:
    """The face service: who stands there now is the test's `there`."""

    def __init__(self):
        self.there, self.looks, self.saved, self.new_person = [], 0, [], 50

    def look(self, picture):
        self.looks += 1
        return list(self.there)

    def save_guest(self, name, pictures):
        self.saved.append((name, pictures))
        return self.new_person


class Server:
    """The MedCare server: what she says is written down, what `understood` holds is what people answer."""

    def __init__(self):
        self.said, self.chats, self.understood, self.asked = [], [], [], []
        self.token, self.refuse, self.told = "robot-1", {}, []

    def settings(self):
        return {"app_url": "http://server.test", "device_token": self.token, "language": "zh-TW"}

    def line(self, kind, name):
        if "line" in self.refuse:
            raise Refused(self.refuse["line"])
        self.said.append((kind, name))
        return f"{kind}:{name}", np.zeros(16000, dtype=np.float32)

    def answer(self, pcm, said):
        self.asked.append(said)
        return self.understood.pop(0)

    def chat(self, kind, name, pcm, patient, patient_greeted):
        if "chat" in self.refuse:
            raise Refused(self.refuse["chat"])
        self.chats.append((kind, name, patient))
        self.patient_greeted = patient_greeted

    def here(self, people):
        if "here" in self.refuse:
            raise Refused(self.refuse["here"])
        self.told.append(sorted((one["name"], one["came"]) for one in people))
        self.patients = [one["name"] for one in people if one["patient"]]


class Voices:
    """The ear: `answers` says for each time she listens whether somebody speaks."""

    def __init__(self, clock):
        self.clock, self.answers, self.listened, self.put = clock, [], 0, lambda sound: None

    def open(self):
        self.listened += 1
        self.opened, self.speaks = self.clock(), bool(self.answers) and self.answers.pop(0)

    def hear(self):
        pass

    @property
    def first(self):
        return 0 if self.speaks else None

    @property
    def done(self):
        return bool(self.speaks) and self.clock() - self.opened > 2

    def answer(self):
        return ANSWER


@pytest.fixture
def world(tmp_path):
    robot, wire, clock = body()
    robot.picture = lambda: (PICTURE, clock())
    ear = types.SimpleNamespace(hits_allowed="hers")
    runner = types.SimpleNamespace(slot=None, handoff_at=None,
                                   wake=types.SimpleNamespace(armed=True, ear=ear, hits_allowed="hers"))
    path = tmp_path / "greeter.json"
    path.write_text(json.dumps(KEY), encoding="utf-8")
    faces, server, voices = Faces(), Server(), Voices(clock)
    made = Greeter(robot, lambda: runner, server, path=path, faces=faces, ear=voices, clock=clock, sleep=clock.sleep,
                   find=lambda picture: [face.box[3] for face in faces.there])

    def go(seconds, there=None):
        if there is not None:
            faces.there = there
        end = clock() + seconds
        while clock() < end:
            clock.sleep(made.step())

    return types.SimpleNamespace(robot=robot, wire=wire, clock=clock, runner=runner, faces=faces, server=server,
                                 voices=voices, greeter=made, go=go, path=path)


# ── whom she knows ───────────────────────────────────────────────────────
def test_whoever_goes_out_and_comes_in_again_is_called_by_name_every_time(world):
    world.go(60, [known(5, "小明")])
    assert world.server.said == [("hello", "小明")]
    world.go(3, [])                                           # behind somebody for a moment
    world.go(60, [known(5, "小明", track=9)])
    assert len(world.server.said) == 1
    for times in (2, 3, 4):
        world.go(g.AWAY_SECONDS + 1.5, [])
        world.go(30, [known(5, "小明", track=9)])             # also when the service gives them their old number
        assert world.server.said == [("hello", "小明")] * times


def test_a_turned_head_and_a_time_she_did_not_look_are_no_absence(world):
    world.go(20, [known(5, "小明")])
    world.go(60, [Face([0.4, 0.3, 0.2, 0.3], 5, None, "", 0.4, "pending")])   # the same face, not recognisable now
    world.go(20, [known(5, "小明")])
    world.go(60, [Face([0.4, 0.3, 0.03, 0.06], 5, None, "", 0.4, "pending")])   # or too far away
    world.go(20, [known(5, "小明")])
    world.wire.connected = False
    world.go(60)
    world.wire.connected = True
    world.go(20)
    assert world.server.said == [("hello", "小明")]


def test_somebody_who_stays_is_never_greeted_twice(world):
    world.go(2 * 3600, [known(5, "小明")])
    assert world.server.said == [("hello", "小明")]


def test_everybody_in_a_group_is_greeted_the_nearest_first(world):
    world.go(60, [known(5, "小明", high=0.2, x=0.1), known(6, "小華", high=0.4, x=0.5)])
    assert world.server.said == [("hello", "小華"), ("hello", "小明")]


def test_everybody_she_knows_gets_a_hello_before_an_answer_starts_a_chat(world):
    world.voices.answers = [True]
    world.go(30, [known(5, "小明", high=0.4), known(6, "小華", x=0.7, high=0.2)])
    assert world.server.said == [("hello", "小明"), ("hello", "小華")]
    assert world.voices.listened == 1 and world.server.chats == [("hello", "小華", False)]


def test_who_is_recognised_while_the_first_one_answers_gets_their_hello_before_the_chat(world):
    """27 Dec 2026, 18:47: somebody known stood next to the one who answered; the chat began and they got no hello."""
    beside, opened = [0.7, 0.3, 0.12, 0.2], world.voices.open
    world.voices.answers = [True]

    def recognised():
        opened()
        world.faces.there = [known(5, "小明", high=0.4), known(6, "小華", track=8, x=0.7, high=0.2)]

    world.voices.open = recognised
    world.go(30, [known(5, "小明", high=0.4), Face(beside, 8, None, "", 0.75, "pending")])
    assert world.server.said == [("hello", "小明"), ("hello", "小華")]
    assert world.voices.listened == 1 and world.server.chats == [("hello", "小明", False)]


def test_a_new_number_for_the_same_face_while_she_says_hello_is_no_second_hello(world):
    """27 Dec 2026, 18:51: two hellos to the same person, 4 s apart."""
    line = world.server.line

    def renumbered(kind, name):
        world.faces.there = [known(5, "小明", track=9)]
        return line(kind, name)[0], np.zeros(3 * 16000, dtype=np.float32)   # as long as a real hello: several looks

    world.server.line = renumbered
    world.go(60, [known(5, "小明")])
    assert world.server.said == [("hello", "小明")]


def test_who_joins_while_nobody_answers_gets_a_hello_at_once_and_she_listens_again(world):
    opened, joined = world.voices.open, []

    def open_ear():
        opened()
        joined.append(world.clock())
        world.faces.there = [known(5, "小明", high=0.4), known(6, "小華", x=0.7, high=0.2)]

    world.voices.open = open_ear
    world.go(30, [known(5, "小明", high=0.4)])
    assert world.server.said == [("hello", "小明"), ("hello", "小華")]
    assert len(joined) == 2 and joined[1] - joined[0] < g.LISTEN_SECONDS


def test_after_a_chat_that_her_hello_began_whoever_is_new_there_gets_a_hello(world):
    world.voices.answers, chat = [True], world.server.chat

    def begins(*what):
        chat(*what)
        world.runner.slot = object()

    world.server.chat = begins
    world.go(60, [known(5, "小明")])
    world.runner.slot = None
    world.go(30, [known(6, "小華")])                          # 小明 has gone
    assert world.server.said == [("hello", "小明"), ("hello", "小華")]


def test_an_answer_starts_a_chat_and_silence_does_not(world):
    world.go(30, [known(5, "小明")])
    assert world.voices.listened == 1 and world.server.chats == []
    world.voices.answers = [True]
    world.go(30, [known(6, "小華")])
    assert world.server.chats == [("hello", "小華", False)]


def test_only_the_chosen_patient_gets_the_patient_s_chat_and_only_on_that_account(world):
    world.greeter.set_patient(5)
    world.voices.answers = [True, True]
    world.go(30, [known(5, "奶奶")])
    world.server.token = "robot-2"                            # Kebbi is connected to another account
    world.go(31 * 60, [])
    world.go(30, [known(5, "奶奶")])
    assert world.server.chats == [("hello", "奶奶", True), ("hello", "奶奶", False)]
    assert "robot-1" not in world.path.read_text(encoding="utf-8")


def test_in_a_group_nobody_s_answer_opens_the_patient_s_own_chat(world):
    """Whoever stands beside the patient may be the one who answers, also somebody too far away to be greeted."""
    world.greeter.set_patient(5)
    world.voices.answers = [True]
    world.go(30, [known(5, "奶奶", high=0.4), stranger(8, x=0.8, high=0.1)])
    assert world.server.chats == [("hello", "奶奶", False)]


def test_the_server_hears_whether_the_patient_has_had_their_hello(world):
    def visitor_answers(person):
        world.voices.answers = [True]
        world.go(20, [known(person, "小明")])
        return world.server.patient_greeted

    world.greeter.set_patient(7)
    assert visitor_answers(5) is False                       # she has not seen the patient
    world.go(60, [known(7, "奶奶")])
    assert visitor_answers(8) is True
    world.go(31 * 60, [])
    assert visitor_answers(9) is False                       # long ago: the next hello is due
    world.go(60, [known(7, "奶奶")])
    world.server.token = "robot-2"                           # another account: this person is not its patient
    assert visitor_answers(10) is False


def test_somebody_who_joins_while_the_patient_is_greeted_makes_it_a_visitor_s_chat(world):
    world.greeter.set_patient(5)
    world.voices.answers = [True]
    line = world.server.line

    def joined(kind, name):
        world.faces.there = [known(5, "奶奶"), known(6, "小華", x=0.7, high=0.2)]
        return line(kind, name)

    world.server.line = joined
    world.faces.there = [known(5, "奶奶")]
    while not world.server.chats:
        world.clock.sleep(world.greeter.step())
    assert world.server.chats == [("hello", "奶奶", False)]


def test_somebody_she_knows_is_greeted_from_about_two_metres_and_a_stranger_only_close_by(world):
    world.go(30, [known(5, "小明", high=0.09)])
    world.go(60, [stranger(1, high=0.1)])
    world.go(60, [known(6, "小華", high=0.1, score=0.4)])      # not sure who it is: as a stranger
    assert world.server.said == [("hello", "小明")]


def test_the_log_says_once_why_somebody_gets_no_hello_and_never_who(world, caplog):
    caplog.set_level("INFO", logger="kebbi.greeter")
    world.runner.slot = object()
    world.go(30, [known(5, "小明")])
    world.runner.slot = None
    world.go(60)
    world.go(60, [known(6, "小華", high=0.07), known(5, "小明"), stranger(1, x=0.8, high=0.1)])
    world.go(60, [known(8, "小美", score=0.4, high=0.2)])
    lines = [r.getMessage() for r in caplog.records]
    for part in ("a visit or a chat is on", "person 5: no hello, just had a visit or a chat",
                 "person 6: no hello, too far away (0.07, from 0.085)", "a stranger: not asked, too far away (0.10, from 0.12)",
                 "not sure who it is"):
        assert sum(part in line for line in lines) == 1, (part, lines)
    assert not any(name in line for line in lines for name in ("小明", "小華", "小美"))


@pytest.mark.parametrize("face", [known(5, "小明", score=0.45), known(5, "小明", high=0.07),
                                  Face([0.4, 0.3, 0.2, 0.3], 1, None, "", 0.8, "pending")])
def test_she_never_says_a_name_she_is_not_sure_of_or_greets_somebody_far_away(world, face):
    world.go(5, [face])
    assert world.server.said == []


def test_a_name_the_server_cannot_say_does_not_stop_her_from_greeting_others(world):
    world.server.refuse["line"] = "name_not_usable"
    world.go(5, [known(5, "???")])
    world.server.refuse.clear()
    world.go(20, [known(5, "???"), known(6, "小華", x=0.7)])
    assert world.server.said == [("hello", "小華")]


# ── during a chat ────────────────────────────────────────────────────────
@pytest.fixture
def chat(world):
    """小明 has been greeted, and a live chat is on."""
    world.go(20, [known(5, "小明")])
    world.runner.slot = types.SimpleNamespace(state="CHECKIN", live=None)
    world.go(2)
    world.runner.slot.live = object()
    world.faces.looks = 0
    return world


def test_in_a_chat_she_goes_on_looking_and_the_server_hears_who_comes_in_and_who_left(chat):
    chat.go(20)
    assert 20 / 1.1 < chat.faces.looks < 20 / 0.6 and chat.server.told == [[("小明", False)]]
    chat.go(20, [known(5, "小明"), known(6, "小華", x=0.7)])
    assert chat.server.told[1:] == [[("小明", False), ("小華", True)]]
    chat.go(20, [known(6, "小華", x=0.7)])
    assert chat.server.told[2:] == [[("小華", False)]]
    chat.go(20, [known(6, "小華", x=0.7), known(5, "小明", track=9)])
    assert chat.server.told[3:] == [[("小明", True), ("小華", False)]]
    chat.go(20, [stranger(1)])                                # nobody is asked for their name meanwhile
    assert chat.server.told[4:] == [[]]
    assert chat.server.said == [("hello", "小明")] and chat.voices.listened == 1   # both before the chat
    chat.runner.slot = None
    chat.go(20, [known(6, "小華", x=0.7, high=0.4)])          # back once the chat is over
    assert chat.server.said[1:] == [("hello", "小華")]


def test_a_face_that_turns_out_to_be_somebody_else_is_told_too(chat):
    chat.go(10, [known(4, "小強", track=7)])                   # 29 Dec 2026: one blurred look, and the name stayed
    chat.go(20, [known(6, "小華", track=7)])
    assert chat.server.told[-1] == [("小華", False)] and [("小華", True)] in [
        [one for one in people if one[0] == "小華"] for people in chat.server.told]


def test_who_came_in_during_a_chat_gets_no_second_hello_after_it(chat):
    chat.go(30, [known(5, "小明"), known(6, "小華", x=0.7)])
    chat.runner.slot.live = None                              # her last words
    chat.go(2)
    chat.runner.slot = None
    chat.go(30, [known(5, "小明"), known(6, "小華", x=0.7), known(8, "小美", x=0.1, high=0.4)])
    assert chat.server.said == [("hello", "小明"), ("hello", "小美")]


def test_the_patient_in_a_chat_is_told_as_the_patient(chat):
    chat.greeter.set_patient(5)
    chat.go(10, [])
    chat.go(10, [known(5, "奶奶")])
    assert chat.server.told[-1] == [("奶奶", True)] and chat.server.patients == ["奶奶"]


def test_who_came_in_while_no_chat_was_open_yet_is_told_once_it_is(chat):
    chat.server.refuse["here"] = "no_chat"
    chat.go(10, [known(5, "小明"), known(6, "小華", x=0.7)])
    assert chat.greeter.status()["problem"] == "a visit or a chat is on" and chat.server.told == []
    chat.server.refuse.clear()
    chat.go(3)
    assert chat.server.told == [[("小明", False), ("小華", True)]]


@pytest.mark.parametrize("why", ["medicine", "page", "link", "switch"])
def test_no_picture_leaves_during_the_medicine_a_page_or_when_she_is_off(chat, why):
    if why == "medicine":
        chat.runner.slot.state = "WATCHING"
    elif why == "page":
        chat.robot.page_open = True
    elif why == "link":
        chat.wire.connected = False
    else:
        chat.greeter.switch(False)
    chat.go(30, [known(6, "小華")])
    assert chat.faces.looks == 0 and chat.server.told == []


# ── strangers ────────────────────────────────────────────────────────────
def test_a_stranger_who_says_yes_is_saved_as_a_guest_with_pictures_of_only_them(world):
    from PIL import Image

    world.voices.answers = [True, True, True]
    world.server.understood = [("name", "小美"), ("yes", None)]
    world.go(40, [stranger(1)])
    assert world.server.said == [("ask", None), ("remember", "小美"), ("saved", "小美")]
    (name, pictures), = world.faces.saved
    assert name == "小美" and g.MIN_PICTURES <= len(pictures) <= g.PICTURES
    assert all(Image.open(io.BytesIO(p)).width < 640 for p in pictures)   # cut out
    assert world.server.chats == [("saved", "小美", False)] and world.server.asked == [None, "小美"]
    world.go(60, [known(50, "小美", track=1)])
    assert len(world.server.said) == 3                        # no second hello right after


@pytest.mark.parametrize("answers", [[("name", "小美"), ("no", None)], [("name", "小美"), ("again", None)],
                                     [("name", "小美"), ("none", None)], [("no", None)]])
def test_nobody_is_saved_without_a_yes(world, answers):
    world.voices.answers = [True] * len(answers)
    world.server.understood = answers
    world.go(40, [stranger(1)])
    assert world.faces.saved == [] and world.server.said[-1] == ("not_saved", None)
    assert world.greeter.guest is None


def test_a_stranger_who_does_not_answer_is_left_alone(world):
    world.go(100, [stranger(1)])
    assert world.server.said == [("ask", None)] and world.faces.saved == []


def test_a_wrong_name_is_put_right(world):
    world.voices.answers = [True] * 3
    world.server.understood = [("name", "小梅"), ("name", "小美"), ("yes", None)]
    world.go(40, [stranger(1)])
    assert [name for name, _ in world.faces.saved] == ["小美"]


def test_she_asks_once_more_when_she_did_not_catch_the_name(world):
    world.voices.answers = [True, True, True]
    world.server.understood = [("again", None), ("again", None)]
    world.go(40, [stranger(1)])
    assert world.server.said == [("ask", None), ("ask_again", None)]


def test_a_call_for_help_instead_of_a_name_goes_to_the_chat_at_once(world):
    world.voices.answers = [True]
    world.server.understood = [("other", None)]
    world.go(20, [stranger(1)])
    assert world.server.chats == [("ask", None, False)] and world.faces.saved == []


def test_after_a_no_the_same_stranger_is_not_asked_again_and_the_next_one_is(world):
    world.voices.answers = [True]
    world.server.understood = [("no", None)]
    world.go(30, [stranger(1)])
    asked = world.server.said.count(("ask", None))
    for track in range(2, 40):                                # the service gives them a new number now and then
        world.go(10, [stranger(track)])
    assert world.server.said.count(("ask", None)) == asked == 1
    world.go(g.REFUSED_GAP_SECONDS + 5, [])
    world.go(20, [stranger(99)])
    assert world.server.said.count(("ask", None)) == 2


def test_somebody_she_is_unsure_about_is_asked_their_name_and_never_saved(world):
    world.voices.answers = [True]
    world.server.understood = [("name", "小明")]
    world.go(40, [known(5, "小明", score=0.4)])
    assert world.server.said == [("ask", None), ("hello", "小明")] and world.faces.saved == []


def test_a_guest_the_service_does_not_take_is_not_told_that_she_remembers_them(world):
    world.faces.new_person = None
    world.voices.answers = [True, True]
    world.server.understood = [("name", "小美"), ("yes", None)]
    world.go(40, [stranger(1)])
    assert world.server.said[-1] == ("hello", "小美")


def test_a_guest_s_pictures_hold_nobody_else(world):
    world.voices.answers = [True, True]
    world.server.understood = [("name", "小美"), ("yes", None)]
    world.go(40, [stranger(1), known(5, "小明", x=0.5, high=0.29)])   # right beside them, in every picture
    assert world.faces.saved == [] and ("saved", "小美") not in world.server.said


# ── what goes first, and what stays here ─────────────────────────────────
@pytest.mark.skipif(not MADE_UP_FACE.exists(), reason="the made-up faces are only on this laptop")
@pytest.mark.parametrize("high, found", [(200, True), (60, True), (22, False)])
def test_the_laptop_s_own_finder_sees_a_face_two_metres_away(high, found):
    from PIL import Image

    face = Image.open(MADE_UP_FACE).convert("RGB")
    picture = Image.new("RGB", (640, 480), (120, 120, 120))
    picture.paste(face.resize((round(face.width * high / face.height), high)), (420, 150))
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=85)
    assert any(size >= g.FOUND_NEAR for size in g.FaceFinder()(out.getvalue())) is found


def test_without_a_face_near_her_no_picture_leaves_the_laptop(world):
    world.go(30, [known(5, "小明", high=0.04)])
    world.go(30, [])
    assert world.faces.looks == 0


@pytest.mark.parametrize("off", ["switch", "visit", "link", "handoff", "page"])
def test_she_neither_looks_nor_speaks_when_off_or_busy(world, off):
    if off == "switch":
        world.greeter.switch(False)
    elif off == "visit":
        world.runner.slot = object()
    elif off == "handoff":
        world.runner.handoff_at = 1.0
    elif off == "page":
        world.robot.page_open = True   # somebody registers on her screen, and the page listens
    else:
        world.wire.connected = False
    world.go(30, [known(5, "小明")])
    assert world.faces.looks == 0 and world.server.said == []


def test_a_visit_that_begins_while_she_speaks_ends_the_greeting(world):
    line = world.server.line

    def interrupted(kind, name):
        world.clock.sleep(0.5)
        world.runner.slot = object()
        return line(kind, name)
    world.server.line = interrupted
    world.voices.answers = [True]
    world.go(20, [known(5, "小明")])
    assert world.wire.sound == b"" and world.voices.listened == 0 and world.server.chats == []
    assert world.robot._base is None and world.runner.wake.ear.hits_allowed == "hers"
    assert world.robot._look["eyes"] == "awake"               # the visit's face now


def test_after_a_chat_only_the_one_who_chatted_counts_as_greeted(world):
    """27 Dec 2026: a colleague stood behind the patient, was seen once right after the chat and never got a hello."""
    world.greeter.set_patient(5)
    world.runner.slot = object()
    world.go(60, [known(5, "奶奶"), known(6, "小華", x=0.8, high=0.13)])
    world.runner.slot = None
    world.go(60)
    assert world.server.said == [("hello", "小華")]


def test_the_patient_who_chatted_is_not_greeted_though_somebody_else_stands_nearer(world):
    world.greeter.set_patient(5)
    world.runner.slot = object()
    world.go(5, [known(5, "奶奶", high=0.2), known(6, "小華", x=0.7, high=0.3)])
    world.runner.slot = None
    world.go(60)
    assert world.server.said == [("hello", "小華")]


def test_a_visitor_who_chatted_is_not_greeted_when_the_service_recognises_them_a_moment_later(world):
    world.runner.slot = object()
    world.go(5)
    world.runner.slot = None
    world.go(3, [Face([0.4, 0.3, 0.2, 0.3], 7, None, "", 0.4, "pending"), known(6, "小華", x=0.8, high=0.2)])
    world.go(60, [known(5, "小明", track=7), known(6, "小華", x=0.8, high=0.2)])
    assert world.server.said == [("hello", "小華")]


def test_who_comes_right_after_a_chat_when_the_other_one_has_gone_gets_a_hello(world):
    world.runner.slot = object()
    world.go(5)
    world.runner.slot = None
    world.go(2, [known(5, "小明")])
    world.go(20, [known(6, "小華")])
    assert world.server.said == [("hello", "小華")]


def test_who_was_there_during_a_visit_gets_no_hello_after_it(world):
    world.runner.slot = object()
    world.go(40 * 60, [known(5, "小明"), stranger(1, x=0.7)])
    world.runner.slot = None
    world.go(60)
    assert world.server.said == []
    world.go(20, [known(6, "小華")])
    assert world.server.said == [("hello", "小華")]


def test_the_first_person_after_kebbi_is_plugged_in_gets_their_hello(world):
    world.wire.connected = False
    world.go(60, [known(5, "小明")])
    world.wire.connected = True
    world.go(10)
    assert world.server.said == [("hello", "小明")]


@pytest.mark.parametrize("deaf", ["switch", "volume"])
def test_when_she_may_not_listen_she_only_says_hello(world, deaf):
    world.voices.answers = [True]
    if deaf == "switch":
        world.runner.wake.armed = False
    else:
        world.robot.mic_volume = 0
    world.go(20, [known(5, "小明")])
    world.go(20, [stranger(1)])
    assert world.server.said == [("hello", "小明")] and world.voices.listened == 0
    assert "not listen" in world.greeter.status()["problem"]


def test_her_name_in_an_answer_starts_no_second_chat(world):
    heard = []
    world.voices.answers, listen = [True], world.greeter._listen
    world.greeter._listen = lambda *a: (heard.append(world.runner.wake.ear.hits_allowed()), listen(*a))[1]
    world.go(20, [known(5, "小明")])
    assert heard == [False] and world.runner.wake.ear.hits_allowed == "hers"


def test_a_noise_is_no_answer_and_a_refusal_is_shown(world):
    world.voices.answers, world.server.refuse["chat"] = [True], "no_words"
    world.go(20, [known(5, "小明")])
    assert world.greeter.status()["problem"] is None
    world.voices.answers, world.server.refuse["chat"] = [True], "greeting_rate_limited"
    faces, world.faces.there = [known(6, "小華")], []
    world.clock.sleep(10)
    world.faces.there = faces
    with pytest.raises(Refused, match="greeting_rate_limited"):   # run() shows it and waits
        world.go(20)
    assert world.robot._look["eyes"] == "asleep" and world.greeter.text is None


def test_her_eyes_look_at_the_one_she_greets_and_her_screen_says_the_words(world):
    visit = Visit(world.robot)
    visit.runner, visit.greeter = world.runner, world.greeter
    world.runner.stream = types.SimpleNamespace(latest=None)
    seen, watch = [], world.greeter._watch
    world.greeter._watch = lambda: (visit.look(world.clock()), seen.append(
        (world.robot._look["eyes"], world.robot._eyes, world.robot._look["caption"])), watch())
    world.go(20, [known(5, "小明", x=0.1), known(6, "小華", x=0.7, high=0.2)])
    awake, at, words = seen[0]
    assert awake == "awake" and at[0] > 0 and words == "hello:小明"   # at the left of the picture: her left
    assert any(words == "我在聽您說話" for _, _, words in seen)
    visit.look(world.clock())
    assert world.robot._eyes is None and world.robot._look["eyes"] == "asleep"


# ── the messages ─────────────────────────────────────────────────────────
def test_asked_in_a_chat_she_names_whom_she_knows_in_that_one_picture(world):
    pending = Face([0.4, 0.3, 0.2, 0.3], 1, status="pending")
    looks = [[pending], [pending], [known(1, "小美"), known(2, "小明"), known(3, "?", score=0.4), stranger(9)]]
    sent = []
    world.greeter.faces = types.SimpleNamespace(look=lambda jpeg: sent.append(jpeg) or looks[len(sent) - 1])
    world.greeter.set_patient(1)
    assert world.greeter.known_faces(b"one") == ["小明"]           # the patient is the server's to name
    assert sent == [b"one"] * 3
    world.greeter.switch(False)
    assert world.greeter.known_faces(b"two") == [] and len(sent) == 3   # no picture leaves the laptop


def test_the_face_service_is_asked_as_it_wants_and_a_guest_is_a_guest():
    sent = []

    def answer(request):
        sent.append(request)
        if request.url.path == "/api/recognize":
            face = {"box": [64, 48, 128, 96], "track_id": 3, "status": "checking", "person_id": 5, "name": "小明", "score": 0.7}
            return httpx.Response(200, json={"image_size": [640, 480], "faces": [
                face, {**face, "status": "spoof"}, {**face, "status": "too_small"}]})
        return httpx.Response(200, json={"ok": True, "person": {"id": 17}} if len(sent) == 2 else
                              {"ok": False, "error": "already_enrolled"})

    service = FaceService("https://faces.test", "secret-key", httpx.MockTransport(answer))
    face, = service.look(PICTURE)
    assert face.box == [0.1, 0.1, 0.2, 0.2] and face.verdict == "known" and sent[0].content == PICTURE
    assert service.save_guest("小美", [b"a", b"b"]) == 17 and service.save_guest("小美", [b"a"]) is None
    form = sent[1].content.decode()
    assert sent[1].headers["X-API-Key"] == "secret-key" and form.count('name="files"') == 2
    assert 'name="label"\r\n\r\nguest\r\n' in form and "開發者" not in form and "學生" not in form


def test_the_server_gets_names_and_voices_only_in_the_body_and_a_line_is_fetched_once(monkeypatch):
    sent, out = [], io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", None))
        wav.writeframes(b"\x00\x40" * 1600)

    def answer(request):
        sent.append(request)
        what = request.url.path.rsplit("/", 1)[1]
        return {"line": httpx.Response(200, json={"text": "小明，您好！", "wav": base64.b64encode(out.getvalue()).decode()}),
                "answer": httpx.Response(200, json={"kind": "name", "name": "小美"}),
                "chat": httpx.Response(409, json={"detail": "busy"})}[what]

    server = MedCare(Server().settings, httpx.MockTransport(answer))
    text, sound = server.line("hello", "小明")
    assert server.line("hello", "小明")[0] == text == "小明，您好！" and len(sound) == 1600 and sound[0] == 0.5
    assert server.answer(ANSWER, "小美") == ("name", "小美")
    with pytest.raises(Refused, match="busy"):
        server.chat("hello", "小明", ANSWER, False, True)
    assert [r.url.path for r in sent] == [f"/api/device/greeting/{what}" for what in ("line", "answer", "chat")]
    monkeypatch.setattr("host.greeter.LINE_KEPT_SECONDS", -1.0)   # later: her voice may have been changed
    assert server.line("hello", "小明")[0] == text and len(sent) == 4
    assert all(not r.url.query and r.headers["Authorization"] == "Bearer robot-1" for r in sent)
    chat = json.loads(sent[2].content)
    assert base64.b64decode(chat["audio"]) == ANSWER and chat["patient"] is False and chat["language"] == "zh-TW"
    assert chat["patient_greeted"] is True


def test_a_service_that_is_away_is_said_once_and_no_name_or_key_reaches_the_log(world, caplog):
    def away(picture):
        raise httpx.ConnectError("refused", request=httpx.Request("POST", "https://faces.test/api/recognize"))
    caplog.set_level("INFO", logger="kebbi.greeter")
    world.voices.answers = [True, True, True, True]
    world.server.understood = [("name", "小美"), ("yes", None)]
    world.go(40, [known(5, "小明")])
    world.go(40, [stranger(1)])
    look, world.faces.look = world.faces.look, away
    rounds = iter([False, False, True])
    world.greeter.run(types.SimpleNamespace(wait=lambda pause: next(rounds)))
    assert world.greeter.status()["problem"] == "no answer from faces.test (ConnectError)"
    assert caplog.text.count("no answer from") == 1 and "person 5" in caplog.text
    assert not any(secret in caplog.text for secret in ("小明", "小美", "secret-key", "robot-1"))


# ── one answer ───────────────────────────────────────────────────────────
class Loud:
    """A voice detector that calls loud sound speech."""

    speech = False

    def accept_waveform(self, samples):
        self.speech = bool(np.abs(samples).max() > 0.1)

    def is_speech_detected(self):
        return self.speech

    def empty(self):
        return True

    def reset(self):
        self.speech = False


def test_an_answer_is_kept_from_before_its_first_word_until_it_is_quiet():
    ear = Ear(Loud)
    quiet, loud = np.zeros(1600, dtype=np.int16), np.full(1600, 9000, dtype=np.int16)
    ear.put(loud)
    ear.open()                                                # her own last word is not the answer
    for sound in [quiet] * 20 + [loud] * 10 + [quiet] * 3 + [loud] * 10:
        ear.put(sound)
    ear.hear()
    assert ear.first is not None and not ear.done             # a short pause does not end it
    for _ in range(8):
        ear.put(quiet)
    ear.hear()
    heard = np.frombuffer(ear.answer(), dtype="<i2")
    assert ear.done and 2.8 < len(heard) / 16000 < 4.0 and not heard[:3200].any()


def test_an_answer_without_an_end_is_cut():
    ear = Ear(Loud)
    for _ in range(130):
        ear.put(np.full(1600, 9000, dtype=np.int16))
    ear.hear()
    assert ear.done and len(ear.answer()) <= 15 * 32000
