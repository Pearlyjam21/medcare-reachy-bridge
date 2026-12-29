"""The wake call's chat (robot app 0.18.6): a task with wake: true wakes 小慈 as usual but skips the greeting and the
search, opens the companion chat at once, exempts its voices from 0.18.4's sighting gate until the server's own end
conditions (as far as the robot sees them), rests after a false wake, handles the text chat's wake openings and drops
a stale or lost wake task. And the live chat's side: the wake_ack line with GPT-Live's voice queued behind it, the
risk path right after ready, and the server's signals that the waiver is over."""

import asyncio
import copy
import logging
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import live
from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.app_client import RequestRejected
from medcare_reachy.bridge.live import LiveOutcome, RATE
from medcare_reachy.bridge.session import (
    CHECKIN_GREETING, REST_LINE, VOICE_SEEN_SECONDS, WAKE_QUIET_SECONDS, WAKE_WAIVER_SECONDS)
from medcare_reachy.bridge.tests.fakes import FakeLines, FakeRobot, Harness, lost, make_task
from medcare_reachy.bridge.tests.test_live import (
    Chat, FakeSpeechStart, HELP, faded_in, faded_out, hear, kept_wav, lead_chat, pcm, run, said, until)
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat

MODELS = Path("stt")
WAKE_ACK = "我在，有什么事吗？"   # the server's speech_text of wake_ack (the voice's Simplified characters)


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.01)


@pytest.fixture(autouse=True)
def voice_detector(monkeypatch):
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: MODELS)


def wake_task(live=True, status="leased", **fields):
    task = make_task([], reason="checkin", checkin=True, status=status, **fields)
    task["live"] = live
    task["wake"] = True
    return task


def woken(chat=None, live=True, **task):
    h = Harness(wake_task(live=live, **task), voice=True, speaker=True,
                **({"live_chat": chat.factory} if chat is not None else {}))
    h.lines.files["wake_ack"] = (Path("wake_ack.wav"), "kw")
    return h


# ── the wake: no greeting, no search, the chat at once ───────────────────
def test_a_wake_task_wakes_as_usual_then_goes_straight_to_the_chat():
    chat = FakeLiveChat()
    h = woken(chat)
    h.tick()   # WAKE
    assert h.robot.calls[:3] == ["is_reachable", "restore_media", "wake"]
    assert h.slot.state == "CHECKIN" and h.statuses() == ["searching", "in_progress"]
    assert h.lines.fetched == []  # a cached acknowledgement refreshes in the background
    assert any("wake_ack" in ids for ids in h.lines.refreshed)
    assert not any(call.startswith("look_around") for call in h.robot.calls)
    h.tick()   # CHECKIN: the companion camera session, then the live chat
    assert h.app.named("monitor_start") == [("monitor_start", "observe", None)] and h.app.monitor_companion == [True]
    assert chat.runs == [("task-1", "zh-TW")] and chat.wake is True
    assert h.speaker.said == [] and "checkin_greeting" not in [call for call in h.robot.calls]
    assert CHECKIN_GREETING["zh-TW"] not in h.voice.spoken
    h.run_until(lambda: h.slot.done)
    assert h.slot.result == "completed" and h.robot.calls[-1] == "sleep"


def test_an_ordinary_check_in_still_greets_and_searches():
    chat = FakeLiveChat()
    task = make_task([], reason="checkin", checkin=True)
    task["live"] = True
    h = Harness(task, voice=True, speaker=True, live_chat=chat.factory)
    h.tick()
    assert h.slot.state == "ANNOUNCE" and h.statuses() == [] and not h.slot.wake_call
    assert h.stream.attached is not None                 # the camera is already running during the grace
    h.tick(session_module.CHECKIN_SEEN_GRACE_SECONDS)
    assert h.speaker.synthesised == [CHECKIN_GREETING["zh-TW"]] and h.slot.state == "SEARCHING"
    assert h.statuses() == ["searching"]


def test_the_wake_flag_counts_only_on_a_check_in_task():
    task = make_task([], reason="upcoming")
    task["wake"] = True
    assert not Harness(task).slot.wake_call
    assert not Harness(make_task([], reason="checkin", checkin=True)).slot.wake_call


def test_a_wake_chat_needs_no_sighting_to_go_live():
    chat = FakeLiveChat()
    h = woken(chat)
    h.tick()
    h.tick()
    assert chat.runs and h.slot.seen_at is None


def test_without_live_voice_the_wake_chat_is_the_text_chat_and_listens_at_once():
    h = woken(live=False)
    h.tick()
    h.tick()
    assert h.app.named("conversation_start") and h.slot.chat_id == "c1" and h.voice.active and h.voice.mode == "chat"


@pytest.mark.parametrize("status", ["searching", "in_progress"])
def test_a_wake_task_that_comes_back_mid_call_is_dropped_and_nothing_moves(status, caplog):
    h = woken(FakeLiveChat(), status=status)
    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.session"):
        h.tick()
    assert h.slot.done and h.slot.result == "wake_stale" and h.robot.calls == []
    assert h.app.named("task_status") == [("task_status", "aborted",
                                           {"reason": "wake_stale", "outcomes": {"wake": "stale"}})]
    assert any("never answered late" in r.message for r in caplog.records)


def test_a_wake_task_with_the_robot_unreachable_aborts_but_never_as_robot_offline():
    """The server sends family its medicine-offline LINE notice for any task aborted as robot_offline: a wake call
    holds no doses, so it aborts under a reason of its own."""
    h = Harness(wake_task(), voice=True, speaker=True, robot=FakeRobot(reachable=False))
    h.tick()
    assert h.slot.done and h.slot.result == "wake_robot_offline"
    ((_, status, detail),) = h.app.named("task_status")
    assert status == "aborted" and detail["reason"] == "wake_robot_offline"
    assert "wake" not in h.robot.calls and h.app.named("monitor_start") == []


def test_a_stale_wake_task_the_server_already_dropped_ends_all_the_same():
    h = woken(FakeLiveChat(), status="in_progress")
    h.app.fail["task_status"] = [lost("Task is not leased by this device")]
    h.tick()
    assert h.slot.done and h.slot.result == "wake_stale" and h.robot.calls == []


def test_a_wake_task_aborted_as_wake_lease_lost_ends_and_is_never_retried():
    """The server aborts a wake task whose lease lapsed (wake_lease_lost); calls on it then get 'not leased' errors:
    409 for a status, 404 for the chat. The slot ends without the chat and its result is not one the runner
    resumes."""
    h = woken(live=False)
    h.tick()   # the wake, before the server dropped it
    h.app.fail = {"conversation_start": [RequestRejected("gone", 404, "Task not found")],
                  "task_status": [lost("Task is not leased by this device")] * 3}
    h.run_until(lambda: h.slot.done)
    assert h.slot.result == "completed" and h.slot.outcomes["checkin"] == "unavailable"
    assert len(h.app.named("conversation_start")) == 1
    from medcare_reachy.bridge.runner import RESUMABLE
    assert h.slot.result not in RESUMABLE


# ── the sighting gate's exemption (0.18.4) and its end ───────────────────
def text_wake(**task):
    """A wake chat's text chat, open, with its camera working and nobody seen."""
    h = woken(live=False, **task)
    h.tick()
    h.tick()
    assert h.slot.chat_id == "c1" and h.stream.camera.state == "ok" and h.slot.seen_at is None
    return h


def accepts(h, at=None):
    at = h.clock.t if at is None else at
    return h.slot._accept_segment(at - 1.0, at, "chat")


def test_a_wake_chat_takes_voices_without_a_sighting_where_any_other_chat_drops_them():
    h = text_wake()
    assert accepts(h)
    other = Harness(make_task([], reason="checkin", checkin=True), voice=True, speaker=True)
    other.find_patient()
    other.tick()
    other.clock.t += VOICE_SEEN_SECONDS + 1
    assert not accepts(other)


def test_the_waiver_ends_when_the_camera_first_sees_the_patient(caplog):
    h = text_wake()
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.session"):
        h.see(identity_status="verified")
        h.tick()
    assert h.slot.wake_waiver_ended == "the camera sees the patient"
    assert accepts(h)                                   # near the sighting: the patient's
    h.clock.t += VOICE_SEEN_SECONDS + 1
    assert not accepts(h)                               # the 0.18.4 rule again
    assert accepts(h, at=h.slot.wake_since + 5)         # a voice from while the waiver lasted is still the patient's
    assert any("waiver ends (the camera sees the patient)" in r.message for r in caplog.records)


def test_the_waiver_ends_120_s_after_the_wake_at_the_latest():
    h = text_wake()
    h.clock.t = h.slot.wake_since + WAKE_WAIVER_SECONDS - 0.1
    assert accepts(h)
    h.clock.t = h.slot.wake_since + WAKE_WAIVER_SECONDS
    assert not accepts(h)
    h.voice.speaking = True   # someone talks: no false-wake rest meanwhile
    h.tick()
    assert h.slot.wake_waiver_ended == "120 s after the wake"


def test_the_waiver_ends_when_the_heartbeat_says_wake_call_false():
    h = text_wake()
    h.slot.wake_call_off()
    assert not accepts(h) and "wake_call false" in h.slot.wake_waiver_ended
    other = Harness(make_task([], reason="checkin", checkin=True))
    other.slot.wake_call_off()   # an ordinary chat: nothing to end
    assert other.slot.wake_waiver_until is None


def test_the_waiver_ends_when_the_server_pauses_the_live_chat_or_answers_not_seen():
    chat = FakeLiveChat(block=0.3)
    h = woken(chat)
    seen = []

    def during():
        seen.append(h.slot._wake_waived(h.clock.t))
        chat.waiver_over = True   # live.py sets it on `paused` or `not_seen`

    chat.during = during
    h.tick()
    h.tick()
    assert seen == [True] and h.slot.wake_waiver_ended == "the server paused the chat or answered not_seen"
    assert not h.slot._wake_waived(h.clock.t)


# ── a visitor's chat (0.18.47) ───────────────────────────────────────────
def visitor(chat=None, live=True):
    h = Harness({**wake_task(live=live), "guest": True}, voice=True, speaker=True,
                **({"live_chat": chat.factory} if chat is not None else {}))
    h.lines.files["wake_ack"] = (Path("wake_ack.wav"), "kw")
    return h


def test_a_visitor_is_heard_for_the_whole_chat_whoever_the_camera_sees():
    h = visitor(live=False)
    h.tick()
    h.tick()
    h.see(identity_status="verified")                   # the patient walks by
    h.tick()
    h.slot.wake_call_off()
    h.clock.t += WAKE_WAIVER_SECONDS + VOICE_SEEN_SECONDS + 1
    assert h.slot.guest and accepts(h) and h.slot.wake_waiver_ended is None


def test_a_visitor_who_has_gone_ends_the_chat_also_with_the_patient_in_view():
    chat = QuietChat(lambda: h.clock.t - WAKE_QUIET_SECONDS)
    h = visitor(chat)
    h.tick()
    h.slot.state, h.slot.seen_at = session_module.CHECKIN, h.clock.t
    assert h.slot._companion_ending(h.clock.t, chat) == "patient_left"
    h.slot.guest = False                                # the patient's own wake chat goes on while they are in view
    h.slot.companion_since = h.clock.t
    assert h.slot._companion_ending(h.clock.t, chat) is None


def test_only_a_wake_task_can_be_a_visitor_s():
    assert not Harness({**make_task([], reason="checkin", checkin=True), "guest": True}).slot.guest
    assert not woken().slot.guest


# ── a false wake rests ───────────────────────────────────────────────────
class QuietChat(FakeLiveChat):
    """A live chat that reports when it last had sound or a voice (LiveChat.quiet_since)."""

    def __init__(self, since, **kwargs):
        super().__init__(block=True, **kwargs)
        self.since = since

    def quiet_since(self):
        return self.since()


def test_a_live_wake_chat_with_nobody_seen_or_heard_for_30_s_rests():
    h = woken()
    chat = QuietChat(lambda: h.clock.t - WAKE_QUIET_SECONDS)
    h.slot.live_chat = chat.factory
    h.tick()
    h.tick()
    assert chat.stops == [("patient_left", REST_LINE["zh-TW"])] and chat.clips == ["rest"]
    assert h.slot.outcomes["checkin"] == "patient_left"
    h.run_until(lambda: h.slot.done)
    assert "wind_down" not in h.clips.played


def test_a_live_wake_chat_with_a_voice_or_reachys_sound_in_the_last_30_s_goes_on():
    h = woken()
    chat = QuietChat(lambda: h.clock.t - WAKE_QUIET_SECONDS + 1)
    chat.block = 0.2
    h.slot.live_chat = chat.factory
    h.tick()
    h.tick()
    assert chat.stops == [] and h.slot.outcomes["live"] == "ended"


def test_once_the_patient_was_seen_a_wake_chat_rests_only_by_the_usual_rule():
    h = woken()
    chat = QuietChat(lambda: h.clock.t - WAKE_QUIET_SECONDS - 100)
    chat.block = 0.2
    h.slot.live_chat = chat.factory
    h.tick()
    h.slot.seen_at = h.clock.t   # the camera verified the patient
    h.tick()
    assert chat.stops == []


def test_a_text_wake_chat_with_nobody_seen_or_heard_for_30_s_says_the_rest_line_and_ends():
    h = text_wake()
    h.tick(WAKE_QUIET_SECONDS - 1)
    assert h.slot.chat_id == "c1"
    h.voice.speaking = True                      # a voice: the quiet starts again from it
    h.tick(0.5)
    h.voice.speaking = False
    h.tick(WAKE_QUIET_SECONDS - 1)
    assert h.slot.chat_id == "c1"
    h.tick(1.0)
    assert ("conversation_end", "c1", "patient_left") in h.app.calls
    assert h.slot.outcomes["checkin"] == "patient_left"


# ── the text chat's wake openings ────────────────────────────────────────
def test_a_text_wake_chat_that_opens_with_the_help_line_says_it_still_and_ends_as_risk():
    h = woken(live=False)
    h.app.opening = {"reply": "我很擔心您。", "speech_text": HELP, "end": True, "risk": True}
    h.tick()
    h.tick()
    assert h.speaker.said == [HELP]
    assert ("conversation_end", "c1", "risk") in h.app.calls and h.slot.outcomes["checkin"] == "risk"
    assert "gesture:speak" not in h.robot.calls   # the help line is said still


def test_a_text_wake_chat_that_opens_by_asking_again_listens_as_usual():
    h = woken(live=False)
    repeat = "不好意思，我刚刚没听清楚，可以再说一次吗？"
    h.app.opening = {"speech_text": repeat, "end": False}
    h.tick()
    h.tick()
    assert h.speaker.said == [repeat] and h.slot.chat_id == "c1" and not h.app.named("conversation_end")
    h.voice.speak("我跌倒了")
    h.tick()
    assert h.app.named("conversation_turn")[0][2] == "我跌倒了"


# ── the live chat: wake_ack first, GPT-Live's voice behind it ────────────
def test_gpt_lives_voice_waits_behind_the_wake_ack_line_never_dropped_or_over_it(tmp_path):
    lines = FakeLines()
    lines.files["wake_ack"] = (kept_wav(tmp_path / "wake_ack.wav", 1.0), "kw")

    async def scenario():
        chat = Chat(lines=lines)
        chat.live.wake = True
        task = chat.start()
        await chat.ready(speech_text=WAKE_ACK, clip={"id": "wake_ack", "key": "kw"})
        chat.socket.serve(pcm(0.6, level=3000))          # GPT-Live answers the words said with the name at once
        await until(lambda: len(chat.robot.heard()) >= RATE + 9600)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [16000] * RATE + [3000] * 9600   # the whole line, then GPT-Live, in order
    assert chat.live.dropped_audio == 0 and chat.speaker.synthesised == []


@pytest.mark.parametrize("lead", [0.0, live.SPEAKER_LEAD_SECONDS])
def test_gpt_live_audio_that_comes_while_the_line_is_still_being_made_is_held_then_played_after_it(lead):
    async def scenario():
        chat = lead_chat(lead=lead) if lead else Chat()   # no kept copy: Matcha makes the line, one piece at a time
        chat.live.wake = True
        task = chat.start()
        await chat.ready(speech_text=WAKE_ACK)
        chat.socket.serve(pcm(0.4, level=3000))
        await until(lambda: len(chat.robot.heard()) >= said(WAKE_ACK) + 6400)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    heard = chat.robot.heard()
    if not lead:                                         # lead 0: the samples of 0.18.7, unfaded
        assert list(heard[heard != 0]) == [8192] * said(WAKE_ACK) + [3000] * 6400
    else:                                                # with the lead GPT-Live's end runs it dry: a 4 ms fade
        sound = heard[heard != 0]
        assert list(sound[:-live.FADE_SAMPLES]) == [8192] * said(WAKE_ACK) + [3000] * (6400 - live.FADE_SAMPLES)
        assert list(sound[-live.FADE_SAMPLES:]) == faded_out(3000)
    assert chat.live.dropped_audio == 0


def test_once_wake_ack_has_played_a_later_line_of_reachys_own_drops_gpt_lives_voice_again(tmp_path):
    lines = FakeLines()
    lines.files["wake_ack"] = (kept_wav(tmp_path / "wake_ack.wav", 0.5), "kw")
    lines.files["repeat"] = (kept_wav(tmp_path / "repeat.wav", 1.0, level=12000), "kr")

    async def scenario():
        chat = Chat(lines=lines)
        chat.live.wake = True
        task = chat.start()
        await chat.ready(speech_text=WAKE_ACK, clip={"id": "wake_ack", "key": "kw"})
        await until(lambda: len(chat.robot.heard()) >= RATE // 2 and chat.live._wake_opening is None)
        chat.socket.serve({"type": "say", "speech_text": "再说一次", "reason": "repeat",
                           "clip": {"id": "repeat", "key": "kr"}})
        await until(lambda: chat.live.player.has(live.SAY))
        chat.socket.serve(pcm(0.6, level=3000))                       # GPT-Live over Reachy's own line: dropped
        await until(lambda: len(chat.robot.heard()) >= RATE // 2 + RATE)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, _ = run(scenario)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [16000] * (RATE // 2) + [12000] * RATE and chat.live.dropped_audio == 1


def test_an_ordinary_chats_opening_still_drops_gpt_lives_voice_over_it(tmp_path):
    lines = FakeLines()
    lines.files["opening"] = (kept_wav(tmp_path / "opening.wav", 1.0), "k1")

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready(speech_text="今天感觉怎么样？", clip={"id": "opening", "key": "k1"})
        chat.socket.serve(pcm(0.6, level=3000))
        await until(lambda: len(chat.robot.heard()) >= RATE)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, _ = run(scenario)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [16000] * RATE and chat.live.dropped_audio == 1


@pytest.mark.parametrize("lead", [0.0, live.SPEAKER_LEAD_SECONDS])
def test_the_risk_path_right_after_ready_says_the_help_line_and_no_piece_of_wake_ack_after_it(tmp_path, lead):
    lines = FakeLines()
    lines.files["wake_ack"] = (kept_wav(tmp_path / "wake_ack.wav", 3.0), "kw")   # three pieces of 1 s

    async def scenario():
        chat = lead_chat(lead=lead, lines=lines) if lead else Chat(lines=lines)
        chat.live.wake = True
        task = chat.start()
        await chat.ready(speech_text=WAKE_ACK, clip={"id": "wake_ack", "key": "kw"})
        chat.socket.serve({"type": "flush"})
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk"})
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    heard = chat.robot.heard()
    sound = heard[heard != 0]
    if not lead:                                                       # lead 0: the samples of 0.18.7, unfaded
        help_from = int(np.flatnonzero(sound == 8192)[0])
        assert list(sound[help_from:]) == [8192] * said(HELP)          # the whole help line, nothing after it
    else:
        help_line = sound[-said(HELP):]                                # the whole help line, nothing after it ...
        assert list(help_line[live.FADE_SAMPLES:]) == [8192] * (said(HELP) - live.FADE_SAMPLES)
        assert list(help_line[:live.FADE_SAMPLES]) == faded_in(8192)   # ... fading in after the flush's cut
    # the flush cut wake_ack where it was: no block of it reached the speaker after the flush's clear (without the
    # cut, its next 1 s piece played before the help line, and the one after it could follow it)
    wake_blocks = [at for block, at in zip(chat.robot.pushed, chat.robot.pushed_at) if np.any(block > 0.45)]
    assert wake_blocks and max(wake_blocks) <= chat.robot.cleared_at
    assert chat.live._saying == 0 and not chat.live._held_live


@pytest.mark.parametrize("kept", [True, False], ids=["kept copy", "Matcha"])
def test_the_risk_path_read_in_one_go_with_ready_still_ends_the_chat_at_once(tmp_path, kept):
    """ready, flush, say and end reach the inbox before the chat handles ready (one read of the socket; Python 3.12's
    wait_for does not yield between queued messages), so the flush cancels wake_ack before its first step. Its
    _saying window still ends: the help line plays whole and the chat ends as risk at once, never after the drain's
    DRAIN_LIMIT_SECONDS of a silent, still 小慈."""
    lines = FakeLines()
    ready = {"type": "ready", "conversation_id": "c9", "speech_text": WAKE_ACK}
    if kept:
        lines.files["wake_ack"] = (kept_wav(tmp_path / "wake_ack.wav", 3.0), "kw")
        ready["clip"] = {"id": "wake_ack", "key": "kw"}

    async def scenario():
        chat = Chat(lines=lines)
        chat.live.wake = True
        task = chat.start()
        await until(lambda: chat.socket.json_sent())
        for message in (ready, {"type": "flush"}, {"type": "say", "speech_text": HELP, "reason": "risk"},
                        {"type": "end", "reason": "risk", "risk": True}):
            chat.socket.serve(message)   # no await between them
        done, _ = await asyncio.wait({task}, timeout=5)   # real seconds: the fake clock never reaches the drain's limit
        if not done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise AssertionError(f"the chat still drains after the help line (_saying={chat.live._saying})")
        return chat, task.result()

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(HELP)   # the whole help line, and no piece of wake_ack
    assert chat.live._saying == 0 and not chat.live._held_live


@pytest.mark.parametrize("message", ["paused", "not_seen"])
def test_the_servers_pause_or_not_seen_tells_the_session_its_waiver_is_over(message):
    async def scenario():
        chat = Chat()
        chat.live.wake = True
        task = chat.start()
        await chat.ready()
        assert not chat.live.waiver_over
        chat.socket.serve({"type": message})
        await until(lambda: chat.live.waiver_over)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return await task

    assert run(scenario).kind == "ended"


def test_quiet_since_is_the_last_sound_or_voice_and_none_while_anything_plays_or_is_said():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        task = chat.start()
        assert chat.live.quiet_since() is None                    # not ready
        await chat.ready(speech_text=WAKE_ACK)
        marks = [chat.live.quiet_since()]                          # the line is being said: no quiet
        await until(lambda: len(chat.robot.heard()) >= said(WAKE_ACK) and not chat.live._say_tail
                    and not chat.live._playing)
        marks.append(chat.live.quiet_since())
        chat.clock.t += 5
        await hear(chat, 0.75)                                     # the patient begins to speak
        marks.append(chat.live.quiet_since())                      # speaking now: no quiet
        await hear(chat, 0.0)
        marks.append(chat.live.quiet_since())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat, marks

    chat, marks = run(scenario)
    assert marks[0] is None and marks[1] == chat.live._sound_at and marks[2] is None
    assert marks[3] == chat.live.last_voice_at == chat.live.last_speech_at
