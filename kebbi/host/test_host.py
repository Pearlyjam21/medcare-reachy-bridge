"""The laptop's side of Kebbi, with a Kebbi played by the test over a real socket."""

import inspect
import io
import json
import os
import socket
import wave
from pathlib import Path

import numpy as np
import pytest

import host.robot_app   # noqa: E402, F401 (finds medcare_reachy)
from medcare_reachy.bridge import gestures, media   # noqa: E402
from medcare_reachy.settings_store import SettingsStore   # noqa: E402

from host.__main__ import use_account   # noqa: E402
from host.link import Channel, KebbiLink, LinkClosed, allowed, wait_until   # noqa: E402
from host.moments import Moments   # noqa: E402
from host.robot import (EMOTES, EMOTIONS, LINK_BACK_SECONDS, MOVES, NECK_PITCH, NECK_YAW,   # noqa: E402
                        KebbiRobot)

KEY = b"k" * 32


class Wire:
    """A link that only writes down what was sent."""

    def __init__(self):
        self.connected, self.json, self.sound = True, [], b""

    def send(self, kind, payload):
        self.sound += payload if kind == b"A" else b""
        return self.connected

    def send_json(self, **message):
        self.json.append(message)
        return self.connected

    def last(self, kind):
        return [m for m in self.json if m["type"] == kind][-1]


class Clock:
    now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def body(**options):
    wire, clock = Wire(), Clock()
    return KebbiRobot(wire, "http://x", clock=clock, sleep=clock.sleep, **options), wire, clock


def jpeg(width=640, height=480, color=(255, 0, 0)):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, "JPEG")
    return out.getvalue()


# ── the link ─────────────────────────────────────────────────────────────
@pytest.fixture
def link():
    got, events = [], []
    made = KebbiLink(KEY, lambda *m: got.append(m), lambda hello: events.append(hello), lambda: events.append("gone"),
                     host="127.0.0.1", port=0)
    made.start()
    yield made, got, events
    made.close()


def dial(link, key=KEY):
    sock = socket.create_connection(("127.0.0.1", link.port), timeout=5)
    channel = Channel(sock, key, host_side=False)
    channel.send(b"J", json.dumps({"type": "hello", "version": "test"}).encode())
    return channel


def test_messages_pass_both_ways_and_are_not_readable_on_the_wire(link):
    made, got, events = link
    kebbi = dial(made)
    assert wait_until(lambda: events, 3) and events[0]["version"] == "test"
    kebbi.send(b"V", b"picture")
    assert wait_until(lambda: got == [(b"V", b"picture")], 3)
    made.send_json(type="mic", on=True)
    assert kebbi.receive() == (b"J", b'{"type": "mic", "on": true}')
    made.send(b"A", b"a secret sentence")
    length = int.from_bytes(kebbi.sock.recv(4), "big")
    assert b"secret" not in kebbi.sock.recv(length)


def test_without_the_key_nobody_gets_in_or_disturbs_the_link_in_use(link):
    made, got, events = link
    kebbi = dial(made)
    assert wait_until(lambda: made.connected, 3)
    stranger = dial(made, b"x" * 32)
    with pytest.raises((LinkClosed, OSError)):
        stranger.receive()
    kebbi.send(b"M", b"still here")
    assert wait_until(lambda: (b"M", b"still here") in got, 3)
    assert events == [{"type": "hello", "version": "test"}]


def test_only_the_cable_and_tailscale_may_connect():
    assert allowed("127.0.0.1") and allowed("100.64.0.1") and allowed("100.127.255.254")
    assert not any(map(allowed, ("192.168.225.18", "10.0.0.2", "100.128.0.1", "8.8.8.8")))


def test_a_new_connection_replaces_the_old_one_and_the_end_is_reported_once(link):
    made, got, events = link
    first = dial(made)   # kept: a dropped socket closes itself
    assert wait_until(lambda: len(events) == 1, 3)
    second = dial(made)
    assert wait_until(lambda: len(events) == 2, 3) and made.connected
    second.close(), first.close()
    assert wait_until(lambda: events[-1] == "gone", 3)
    assert events.count("gone") == 1 and not made.connected and made.send(b"A", b"x") is False


# ── the body ─────────────────────────────────────────────────────────────
def test_kebbi_answers_every_call_the_robot_app_makes_of_a_robot():
    wanted = {name: member for name, member in vars(media.Robot).items() if inspect.isfunction(member)
              and not name.startswith("_")}
    extra = ("goto", "media_status", "media_released", "reopen_camera", "petting_chat", "petting_antennas", "close")
    assert not [name for name in (*wanted, *extra) if not callable(getattr(KebbiRobot, name, None))]
    for name, member in wanted.items():
        ours = inspect.signature(getattr(KebbiRobot, name)).parameters
        assert set(inspect.signature(member).parameters) <= set(ours), name


def test_a_camera_frame_is_read_once_in_bgr():
    robot, _, _ = body()
    robot.on_message(b"V", jpeg())
    frame = robot.get_camera_frame()
    assert frame.shape == (480, 640, 3) and frame[0, 0, 2] > 200 > frame[0, 0, 0]
    assert robot.get_camera_frame() is None
    robot.on_message(b"V", b"not a picture")
    assert robot.get_camera_frame() is None


def test_the_microphone_gives_what_came_since_the_last_read_and_nothing_once_switched_off():
    robot, wire, _ = body()
    sound = np.array([0, 16384, -16384], "<i2").tobytes()
    robot.on_message(b"M", sound)
    robot.on_message(b"M", sound)
    samples, rate = robot.get_audio()
    assert rate == 16000 and samples.tolist() == [0, .5, -.5] * 2 and robot.get_audio() is None
    robot.on_message(b"M", sound)
    robot.set_mic_volume(0)
    robot.on_message(b"M", sound)
    assert robot.get_audio() is None and wire.last("mic") == {"type": "mic", "on": False}


def test_a_clip_is_waited_for_and_never_overlaps_the_next(tmp_path):
    robot, wire, clock = body()
    with wave.open(str(tmp_path / "c.wav"), "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(8000)
        out.writeframes(b"\1\0" * 8000)
    assert robot.play_clip(tmp_path / "c.wav", wait=False) and clock.now == 100
    assert len(wire.sound) == 32000   # one second at 16 kHz
    assert robot.play_clip(tmp_path / "c.wav") and clock.now == 102
    wire.connected = False
    assert robot.play_clip(tmp_path / "c.wav") is False


def test_a_live_chat_outlives_a_wifi_freeze_and_ends_when_kebbi_stays_away():
    """13 Dec 2026: six seconds without Kebbi ended the live chat, and she was back one second later."""
    robot, wire, clock = body()
    sound = np.zeros(320)
    assert robot.start_live_audio() and robot.push_audio(sound)
    wire.connected = False
    clock.now += 7
    assert robot.push_audio(sound)
    wire.connected = True
    assert robot.push_audio(sound)
    wire.connected = False
    clock.now += LINK_BACK_SECONDS
    assert not robot.push_audio(sound)
    assert not robot.start_live_audio()   # no new live chat without her


def test_no_neck_moves_and_the_app_is_told_to_keep_still_when_motion_is_off():
    robot, wire, clock = body()
    robot.wake(), robot.hold_head(), robot.look_around(2, 30.0), robot.goto(media.head_pose(20, 5)), robot.look(9, 9)
    assert robot.start_gaze(max_speed=15, limits=gestures.GAZE_LIMITS) is None and robot.set_gaze(10, 0) is False
    robot.sleep()
    assert {m["type"] for m in wire.json} == {"look"} and wire.last("look")["still"] is True


def test_the_neck_stays_within_its_clearance():
    robot, wire, clock = body(motion=True)
    for step in range(8):
        robot.look_around(step, 30.0), robot.look_around(step)
    robot.look(90, 90), robot.look(-90, -90), robot.set_head(media.head_pose(80, -40))
    necks = [m for m in wire.json if m["type"] == "neck"]
    assert max(abs(m["yaw"]) for m in necks) == NECK_YAW and max(abs(m["pitch"]) for m in necks) == NECK_PITCH
    assert all(0 < m["speed"] <= 30 for m in necks)


def test_the_gaze_turns_toward_the_face_and_says_while_it_moves():
    robot, wire, clock = body(motion=True)
    assert robot.start_gaze(max_speed=15, limits=gestures.GAZE_LIMITS) == (0, 0)
    assert robot.gaze_angles(.5, .5) == (0, 0)
    yaw, pitch = robot.gaze_angles(.3, .6)   # a face left of the middle in the picture is on the robot's left
    assert yaw > 5 and pitch > 2
    assert robot.set_gaze(15, 0) and robot.gaze_moving()
    clock.now += 1.01
    assert not robot.gaze_moving() and robot.gaze_angles(.5, .5)[0] == 15


def ends(robot, wire):
    """A Kebbi that says so as soon as it has played what it was told to."""
    robot._played.wait = lambda seconds: robot.on_message(b"J", json.dumps(
        {"type": "play_end", "id": wire.last("play")["id"]}).encode()) or robot._played.is_set()


def test_every_name_the_app_and_the_server_use_is_an_emotion_kebbi_has():
    from medcare_reachy.bridge.reachy_hardware import EMOTE_PRESETS

    assert set(EMOTES) == set(EMOTE_PRESETS) and {*MOVES.values(), *EMOTES.values()} <= set(EMOTIONS)
    server = Path(os.environ.get("MEDCARE_SERVER", "C:/medcareai/MedAiCarePlus")) / "app/services/gpt_live_config.py"
    if not server.exists():
        pytest.skip("the server's code is not on this machine")
    source = server.read_text("utf-8")
    asked = source[source.index("EMOTION_MOVES = {"):source.index("POSTURES = ")]
    import re

    assert set(re.findall(r'^    "(\w+)":', asked, re.M)) <= set(MOVES)


def test_a_move_is_waited_for_and_one_replaced_before_does_not_count():
    robot, wire, clock = body(motion=True)
    ends(robot, wire)
    assert robot.play_move("emotion", "surprised1", lambda: False) == "completed"
    assert wire.last("play") == {"type": "play", "id": "wow", "neck": True} and not robot.dancing
    robot.play("yay")
    robot.on_message(b"J", b'{"type": "play_end", "id": "wow"}')
    assert not robot._played.is_set()
    with pytest.raises(ValueError):
        robot.play_move("dance", "wow", lambda: False)


def test_a_move_can_be_stopped_and_one_without_an_end_is_not_waited_for_for_ever():
    robot, wire, clock = body(motion=True)
    robot._played.wait = lambda seconds: clock.sleep(1)
    assert robot.play_move("emotion", "surprised1", lambda: True) == "cancelled" and wire.last("stop")
    assert robot.play_move("emotion", "surprised1", lambda: False) == "completed" and clock.now < 110


def test_the_app_s_applause_is_her_celebration():
    from medcare_reachy.bridge.reachy_hardware import run_emote

    robot, wire, clock = body(motion=True)
    ends(robot, wire)
    run_emote(robot, "applaud_cheer")
    assert wire.last("play")["id"] == "yay" and robot.cheered_at == 100
    assert not [m for m in wire.json if m["type"] == "neck"]


def test_she_talks_with_her_hands_only_while_she_speaks():
    robot, wire, _ = body(motion=True)
    robot.gesture("speak"), robot.gesture("speak"), robot.gesture(None)
    assert [m["id"] for m in wire.json if m["type"] == "base"] == ["talk", None]


def test_a_touch_is_told_by_name():
    robot, wire, _ = body()
    felt = []
    robot.on_touch = lambda *touch: felt.append(touch)
    robot.on_message(b"J", b'{"type": "touch", "where": 1, "kind": "tap"}')
    robot.on_message(b"J", b'{"type": "touch", "where": 9, "kind": "tap"}')
    assert felt == [("head", "tap")]


# ── when she shows what ──────────────────────────────────────────────────
class Service:
    """BridgeService as use_account needs it: its step now, its settings, and how often it started again."""

    def __init__(self, path, *steps, slow_stops=0):
        self.store, self.steps, self.restarts, self.slow_stops = SettingsStore(path), list(steps), 0, slow_stops
        self.store.save({"app_url": "http://127.0.0.1:8001", "device_token": "rdv1.aisha"})

    def status(self):
        state = "stopping" if self.restarts <= self.slow_stops else "starting"
        return {"state": state, "slot_state": self.steps.pop(0) if self.steps else None}

    def restart(self):
        self.restarts += 1


def test_the_dashboard_s_key_reaches_the_laptop():
    keys = []
    robot, *_ = body()
    robot.on_robot_key = keys.append
    robot.on_message(b"J", json.dumps({"type": "robot_key", "key": "rdv1.new"}).encode())
    assert keys == ["rdv1.new"]


@pytest.mark.parametrize("steps, waits", [([None], 0), (["CHECKIN"], 0), (["SEARCHING", "WATCHING", "AWAIT_FAMILY"], 3)])
def test_kebbi_changes_account_at_once_or_after_the_medicine_visit(tmp_path, caplog, steps, waits):
    service, slept = Service(tmp_path / "settings.json", *steps), []

    def sleep(seconds):
        assert service.store.load()["device_token"] == "rdv1.aisha" and not service.restarts   # the visit goes on
        slept.append(seconds)

    use_account(service, "rdv1.new", sleep)
    assert (service.store.load()["device_token"], service.restarts, len(slept)) == ("rdv1.new", 1, waits)
    assert "rdv1.new" not in caplog.text


def test_a_bridge_that_is_slow_to_stop_is_started_again_all_the_same(tmp_path):
    service = Service(tmp_path / "settings.json", slow_stops=2)
    use_account(service, "rdv1.new")
    assert service.restarts == 3


@pytest.mark.parametrize("key", ["None", "nonsense"])
def test_a_wrong_key_changes_nothing(tmp_path, key):
    service = Service(tmp_path / "settings.json")
    use_account(service, key)
    assert (service.store.load()["device_token"], service.restarts) == ("rdv1.aisha", 0)


class Play:
    """A visit seen by Moments, ten times a second."""

    def __init__(self):
        self.moments, self.now, self.cheered = Moments(), 0.0, float("-inf")

    def see(self, step, seconds=0.1, medicine=True, stage=None, **outcomes):
        seen = []
        for _ in range(round(seconds * 10)):
            self.now += 0.1
            seen += self.moments.see(self.now, step, medicine, {"detector": {"stage": stage}},
                                     {int(k[1:]): v for k, v in outcomes.items()}, self.cheered)
        return seen


def test_a_visit_from_the_call_to_the_wave():
    visit = Play()
    assert visit.see("SEARCHING", 10) == [("base", None), ("play", "call"), ("play", "call")]   # again after 9 s
    assert visit.see("MED_PROMPT", 3) == [("base", None), ("play", "invite")]
    assert visit.see("WATCHING", 3) == [("base", "watch")]
    assert visit.see("WATCHING", 2, stage="AT_MOUTH") == [("play", "hold")]   # one movement, one held breath
    assert visit.see("WATCHING", 5, stage="IDLE") == []
    assert visit.see("WATCHING", 1, stage="AT_MOUTH") == [("play", "hold")]
    assert visit.see("AWAIT_FAMILY", 3, d5="needs_confirm") == [("base", None), ("play", "hug")]
    assert visit.see("WIND_DOWN", 1, d5="needs_confirm") == [("base", None), ("play", "bye")]
    assert visit.see(None) == [("base", None)]


def test_a_dose_the_server_recorded_is_celebrated_once():
    visit = Play()
    visit.see("WATCHING")
    assert visit.see("WATCHING", 5, d5="recorded") == [("play", "yay")]
    cheering = Play()
    cheering.see("WATCHING")
    cheering.cheered = cheering.now + 0.2   # the app's own applause came
    assert cheering.see("WATCHING", 5, d5="needs_confirm") == []


@pytest.mark.parametrize("outcome, emotion", [("dose_too_soon", "stop"), ("daily_max_reached", "stop"), ("refused", "worry"),
                                              ("meal_not_eaten", "worry"), ("already_resolved", None)])
def test_a_dose_not_taken_is_never_celebrated(outcome, emotion):
    visit = Play()
    visit.see("WATCHING")
    assert visit.see("WATCHING", 5, d5=outcome) == ([("play", emotion)] if emotion else [])


def test_a_chat_begins_and_ends_with_a_wave_and_has_no_medicine_moments():
    chat = Play()
    assert chat.see("SEARCHING", 12, medicine=False) == [("base", None)]
    assert chat.see("CHECKIN", 2, medicine=False, stage="AT_MOUTH") == [("base", None), ("play", "call")]
    assert chat.see(None) == [("base", None), ("play", "bye")]


def test_kebbi_is_told_what_to_show_when_it_comes_back():
    robot, wire, _ = body()
    robot.wake(), robot.gesture("speak"), robot.express("joy"), robot.caption("您好")
    wire.json.clear()
    robot.on_connect({})
    assert wire.last("look") == {"type": "look", "eyes": "awake", "mode": "speak", "mood": "joy", "caption": "您好",
                                 "medicine": False, "visit": False, "still": True}
    assert wire.last("mic") == {"type": "mic", "on": True}
