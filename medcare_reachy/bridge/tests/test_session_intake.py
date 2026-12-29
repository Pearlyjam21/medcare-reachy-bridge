"""The intake flow of the quick fixes of 19 Oct 2026 (CONTRACT.md, robot app 0.17.0): the dose task's opening
「吃藥的時間到了，我來找{name}吃藥。」 in the live voice, and the wait for family's LINE answer (AWAIT_FAMILY)."""

import asyncio
import io
import sys
import tempfile
import time
import types
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.app_client import AppUnreachable, NotAuthorised, RequestRejected
from medcare_reachy.bridge.lines import LINE_IDS
from medcare_reachy.bridge.tests.fakes import BASE_WALL, Harness, dose, lost, make_task, refused

DOSE_SEARCH_MATCHA = "吃药的时间到了，我来找{name}吃药。"


def dose_task(reason="upcoming", call_name=None, **kw):
    task = make_task([dose(1)], reason=reason, **kw)
    task["call_name"] = call_name
    return task


def retry_intro(h):
    """Find and verify the patient in the dose session before saying family's line."""
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and h.slot.monitor_key[0] == "dose"


# ── (2) the dose task's opening ─────────────────────────────────────────
@pytest.mark.parametrize("reason", ["upcoming", "manual", "missed_retry"])
@pytest.mark.parametrize("answer", ["kept", "unchanged"])
def test_every_dose_task_opens_with_the_dose_search_line_fetched_now(tmp_path, reason, answer):
    h = Harness(dose_task(reason, call_name="王小明"), speaker=True)
    h.lines.files["dose_search"] = (tmp_path / "dose_search.wav", "k1")
    h.lines.answers["dose_search"] = answer
    h.to_state("SEARCHING")
    h.tick()
    assert h.lines.fetched == ["dose_search"]
    assert h.robot.calls.count("play_clip:dose_search") == 1
    assert h.clips.played == [] and h.speaker.said == []
    # the wake's background refresh leaves it to the opening's own fetch: never two fetches of one line at once (and
    # the meal question and meal_not_yet to their own, CONTRACT2 and CONTRACT3)
    assert h.lines.refreshed == [[line_id for line_id in LINE_IDS
                                  if line_id not in session_module.ON_DEMAND_LINES]]


@pytest.mark.parametrize("answer", ["failed", "dropped", RuntimeError("boom"), "slow"])
def test_without_a_fresh_copy_matcha_says_the_opening_with_a_chinese_call_name(tmp_path, monkeypatch, answer):
    monkeypatch.setattr(session_module, "DOSE_SEARCH_FETCH_SECONDS", 0.05)
    h = Harness(dose_task(call_name="王小明"), speaker=True)
    h.lines.files["dose_search"] = (tmp_path / "dose_search.wav", "k1")   # an older copy (it may carry an old name)
    if answer == "slow":
        h.lines.fetch_seconds = 1.0                    # longer than the fetch may take
    else:
        h.lines.answers["dose_search"] = answer
    async def opening():
        for _ in range(3):
            await h.slot.tick()
        assert "look_around:0" in h.robot.calls  # scan while the fetch is outstanding
        await asyncio.sleep(.06)
    asyncio.run(opening())
    assert h.speaker.synthesised == [DOSE_SEARCH_MATCHA.format(name="王小明")]
    assert "play_clip:dose_search" not in h.robot.calls and h.clips.played == []


def test_matcha_reads_the_call_name_in_simplified_characters(monkeypatch):
    converter = types.ModuleType("chinese_converter")
    converter.to_simplified = lambda text: text.replace("陳", "陈").replace("嬤", "嬷")
    monkeypatch.setitem(sys.modules, "chinese_converter", converter)
    h = Harness(dose_task(call_name="陳阿嬤"), speaker=True)
    h.to_state("SEARCHING")
    h.tick()
    assert h.speaker.synthesised == [DOSE_SEARCH_MATCHA.format(name="陈阿嬷")]


@pytest.mark.parametrize("reason, clip", [("upcoming", "wake_greeting"), ("manual", "wake_greeting"),
                                          ("missed_retry", "reminder")])
@pytest.mark.parametrize("call_name, speaker, language", [
    (None, True, "zh-TW"),          # no call name
    ("Amy", True, "zh-TW"),         # Matcha drops Latin letters
    ("王小明", False, "zh-TW"),      # no voice on this robot
    ("王小明", True, "en"),          # Matcha speaks Mandarin only
])
def test_otherwise_the_manifest_clip_opens_as_before(reason, clip, call_name, speaker, language):
    h = Harness(dose_task(reason, call_name=call_name), speaker=speaker, language=language)
    h.to_state("SEARCHING")
    h.tick()
    assert h.clips.played == [clip] and (h.speaker is None or h.speaker.said == [])
    assert h.lines.fetched == ["dose_search"]


def test_a_matcha_failure_in_the_opening_plays_the_manifest_clip_and_the_search_goes_on():
    h = Harness(dose_task(call_name="王小明"), speaker=True)
    h.speaker.error = RuntimeError("the voice did not load")   # Speaker.say raising (the engine, the WAV, the player)
    h.to_state("SEARCHING")
    h.tick()
    assert h.clips.played == ["wake_greeting"] and not h.slot.done and h.statuses() == ["searching"]
    h.tick()
    assert h.statuses() == ["searching"]


def test_a_check_in_task_keeps_its_greeting_and_refreshes_every_line():
    h = Harness(make_task([], reason="checkin", checkin=True), voice=True, speaker=True)
    h.to_state("SEARCHING")
    h.tick()
    assert h.lines.fetched == [] and h.lines.refreshed == [list(LINE_IDS)]


def test_without_a_line_cache_the_opening_is_matcha_or_the_clip():
    h = Harness(dose_task(call_name="王小明"), speaker=True)
    h.slot.lines = None
    h.to_state("SEARCHING")
    h.tick()
    assert h.speaker.synthesised == [DOSE_SEARCH_MATCHA.format(name="王小明")]
    h = Harness(dose_task(), speaker=True)
    h.slot.lines = None
    h.to_state("SEARCHING")
    h.tick()
    assert h.clips.played == ["wake_greeting"]


# ── (3) AWAIT_FAMILY: the wait for family's LINE answer ─────────────────
UNCERTAIN = {"event_id": "ev1", "decision": "uncertain", "confidence": 0.31, "frame_seq": 40, "ready": True}
RECORDED = {"event_id": "ev1", "status": "taken"}
FAMILY_TAKEN = "家人确认您已经吃药了，拍拍手！您越来越健康了！"
FAMILY_NOT_TAKEN = "家人说您这次的药还没有吃完哦，我们现在把它吃完吧。"
FAMILY_NO_ANSWER = "我在等待家人确认，请先不要再吃一次哦。"
RETRY_LIMIT = "我请家人来帮忙您吃药哦。"
INTAKE_LOW = "我没办法确认您有没有吃药，我请家人确认一下。"   # said once a dose went to family at 31% (CONTRACT2)


def file_for_family(h):
    """From MED_PROMPT: the patient is verified and prompted, and the camera's uncertain event files the dose for
    family (the robot's every dose at 10 fps)."""
    h.verify_and_prompt()
    h.see(identity_status="verified", candidate=UNCERTAIN)
    h.tick()
    without_intake_line(h)


def without_intake_line(h):
    """Matcha's line once the dose went to family (intake_low at UNCERTAIN's 31%, test_session_meal_intake.py) is
    taken out of what the speaker said: the tests here check the lines of the wait for family's answer."""
    if h.speaker is not None and h.speaker.said[-1:] == [INTAKE_LOW]:
        h.speaker.said.pop()


def waiting(doses=None, *, checkin=False, call_name=None, **kw):
    """A dose task whose doses all went to family: in AWAIT_FAMILY, its first poll done."""
    task = make_task(doses or [dose(1)], checkin=checkin)
    task["call_name"] = call_name
    h = Harness(task, **kw)
    h.find_patient()
    for _ in task["doses"]:
        file_for_family(h)
    assert h.slot.state == "AWAIT_FAMILY"
    h.tick()
    return h


def polls(h):
    return h.app.named("family_answer")


def test_a_dose_filed_for_family_waits_awake_in_an_observe_session_and_polls_every_3_s():
    h = waiting()
    assert h.app.named("confirmation")[0][:2] == ("confirmation", 1)
    assert h.app.named("monitor_start")[-1] == ("monitor_start", "observe", None)   # the dose session ended
    assert ("monitor_end", "s2") in h.app.calls and h.robot.calls[-1] == "hold_head"
    assert polls(h) == [("family_answer", "conf-1")]   # read by the id its POST answered
    for _ in range(10):
        h.tick(1.0)
    assert len(polls(h)) == 4 and h.slot.state == "AWAIT_FAMILY"   # at 0, 3, 6 and 9 s
    assert "sleep" not in h.robot.calls and h.slot.done is False
    assert h.app.named("task_status")[-1][1] == "in_progress"


def test_a_dose_the_camera_recorded_never_waits_for_family():
    h = Harness(make_task([dose(1)]))
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    assert h.slot.state != "AWAIT_FAMILY" and polls(h) == []


@pytest.mark.parametrize("success2", [True, False])
def test_confirmed_cheers_says_family_taken_and_rests_without_the_wind_down_line(tmp_path, success2):
    h = waiting(speaker=True)
    if success2:
        h.robot.emotions["success2"] = "Celebrates a success."
    h.lines.files["family_taken"] = (tmp_path / "family_taken.wav", "k1")
    h.app.answer(1, "confirmed")
    h.tick(3.0)
    calls = h.robot.calls
    assert "goto:-32,32" in calls and "goto:24,-24" in calls   # the applause: antennas and head
    assert h.robot.danced == (["success2"] if success2 else [])
    assert calls.index("goto:-32,32") < calls.index("play_clip:family_taken")
    h.run_until(lambda: h.slot.done)
    assert h.slot.result == "completed" and h.robot.calls[-1] == "sleep"
    assert "wind_down" not in h.clips.played and "play_clip:wind_down" not in h.robot.calls
    assert h.app.named("task_status")[-1][2] == {"outcomes": {"1": "family_confirmed", "family": "confirmed"}}


@pytest.mark.parametrize("call_name, said", [("王小明", "王小明，" + FAMILY_TAKEN), (None, FAMILY_TAKEN),
                                             ("Amy", FAMILY_TAKEN)])
def test_without_a_kept_copy_matcha_says_family_taken(call_name, said):
    h = waiting(call_name=call_name, speaker=True)
    h.app.answer(1, "confirmed")
    h.tick(3.0)
    assert h.speaker.said[-1] == said


def test_confirmed_goes_to_the_check_in_when_the_companion_chat_is_allowed():
    h = waiting(checkin=True, voice=True, speaker=True)
    h.app.answer(1, "confirmed")
    h.tick(3.0)
    assert h.slot.state == "CHECKIN" and h.speaker.said == [FAMILY_TAKEN]
    h.tick()
    assert h.app.named("conversation_start") and h.slot.companion_since is not None


@pytest.mark.parametrize("answer", ["confirmed", "expired"])
def test_the_check_in_after_the_wait_opens_a_companion_camera_session(answer):
    """The wait's observe session is no companion one; the check-in's must be (the server's identity rule for a
    companion session recognises the patient further away: GPT-Live and the rest rule need those sightings)."""
    h = waiting(checkin=True, voice=True, speaker=True)
    assert h.app.monitor_companion == [False, False, False]   # the search, the dose, the wait
    h.app.answer(1, answer)
    h.tick(3.0)
    assert h.slot.state == "CHECKIN"
    h.tick()
    assert h.app.named("monitor_start")[-1] == ("monitor_start", "observe", None)
    assert h.app.monitor_companion == [False, False, False, True] and ("monitor_end", "s3") in h.app.calls
    assert h.stream.attached["session_id"] == "s4" and h.app.named("conversation_start")


@pytest.mark.parametrize("checkin, after", [(False, "WIND_DOWN"), (True, "CHECKIN")])
def test_no_answer_within_120_s_says_family_no_answer_then_goes_on(checkin, after):
    h = waiting(checkin=checkin, voice=checkin, speaker=True)
    for _ in range(39):
        h.tick(3.0)
    assert h.slot.state == "AWAIT_FAMILY" and h.speaker.said == []     # 117 s
    h.tick(3.0)                                                          # 120 s
    assert h.slot.state == after and h.speaker.said == [FAMILY_NO_ANSWER]
    assert len(polls(h)) == 41 and h.slot.outcomes["family"] == "no_answer"
    assert h.slot.outcomes[1] == "needs_confirm"   # the request stays open on LINE
    if not checkin:
        h.run_until(lambda: h.slot.done)
        assert h.clips.played[-1] == "wind_down" and h.slot.result == "completed"


def test_a_patient_who_confirms_alone_never_hears_that_family_is_asked(monkeypatch):
    monkeypatch.setattr(session_module, "_simplified", lambda text: text.replace("請", "请"))
    task = make_task([dose(1)])
    task["lines"] = {"intake_low": {"zh-TW": "請您按確認", "en": "Please confirm"}, "family_no_answer": {"zh-TW": "我在等您"}}
    h = Harness(task, speaker=True)
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", candidate=UNCERTAIN)
    h.tick()
    assert h.speaker.said == ["请您按確認"]
    h.tick()
    h.app.answer(1, "expired")
    h.tick(3.0)
    assert h.speaker.said[1:] == ["我在等您"]


def test_expired_says_family_no_answer_at_once(tmp_path):
    h = waiting(speaker=True)
    h.lines.files["family_no_answer"] = (tmp_path / "family_no_answer.wav", "k1")
    h.app.answer(1, "expired")
    h.tick(3.0)
    assert h.slot.state == "WIND_DOWN" and "play_clip:family_no_answer" in h.robot.calls
    assert h.slot.outcomes[1] == "family_expired" and h.speaker.said == []


@pytest.mark.parametrize("answer, after", [("confirmed", "WIND_DOWN"), ("denied", "SEARCHING"),
                                           ("expired", "WIND_DOWN")])
def test_a_matcha_failure_in_a_line_of_the_wait_never_ends_the_slot(answer, after):
    h = waiting(speaker=True)
    h.speaker.error = RuntimeError("the voice did not load")
    h.app.answer(1, answer)
    h.tick(3.0)
    assert h.slot.state == after and not h.slot.done
    if after == "WIND_DOWN":
        h.run_until(lambda: h.slot.done)
        assert h.slot.result == "completed" and h.statuses()[-1] == "completed"


@pytest.mark.parametrize("answer", ["confirmed", "denied", "expired"])
def test_in_english_the_wait_s_lines_play_only_their_kept_copies(tmp_path, answer):
    """Matcha speaks Mandarin only (matcha-icefall-zh-baker): an English line through it is no English."""
    line = {"confirmed": "family_taken", "denied": "family_not_taken", "expired": "family_no_answer"}[answer]
    for kept in (False, True):
        h = waiting(speaker=True, language="en")
        if kept:
            h.lines.files[line] = (tmp_path / f"{line}.wav", "k1")
        h.app.answer(1, answer)
        h.tick(3.0)
        if answer == "denied":
            retry_intro(h)
        assert h.speaker.said == [] and (f"play_clip:{line}" in h.robot.calls) is kept


@pytest.mark.parametrize("failure", ["none", "raises"])
def test_a_failed_poll_never_ends_the_slot(failure):
    h = waiting(speaker=True)
    if failure == "none":
        h.app.polls_down = 5
    else:   # AppClient never raises; if it ever did, a 404 here must not read as the task gone
        h.app.fail["family_answer"] = [RequestRejected("gone", 404), AppUnreachable("down"), RuntimeError("boom")]
    for _ in range(4):
        h.tick(3.0)
    assert h.slot.state == "AWAIT_FAMILY" and not h.slot.done
    h.app.answer(1, "confirmed")
    h.run_until(lambda: h.slot.done, step=3.0)
    assert h.slot.result == "completed" and h.speaker.said == [FAMILY_TAKEN]


def test_denied_after_the_first_search_s_time_is_over_searches_again_and_says_not_taken():
    """4 Dec 2026, tasks 33ff5b58 and d316dad1: the second search kept the first one's clock, so the robot said it
    could not find the patient the moment family answered."""
    h = Harness({**make_task([dose(1)]), "search_seconds": 45, "search_elapsed_seconds": 0}, speaker=True)
    h.find_patient()
    file_for_family(h)
    for _ in range(20):
        h.tick(3.0)   # 60 s: longer than one search
    h.app.answer(1, "denied")
    h.tick(3.0)
    assert h.slot.state == "SEARCHING"
    retry_intro(h)
    assert h.speaker.said == [FAMILY_NOT_TAKEN] and "not_found" not in h.statuses()


def test_denied_searches_facing_forward_without_the_opening_then_says_family_s_line_once(tmp_path):
    """4 Dec 2026, task 89490e12: the second search opened with 「吃藥的時間到了」 and the head turned away first."""
    h = waiting(speaker=True)
    for line in ("dose_search", "family_not_taken"):
        h.lines.files[line] = (tmp_path / f"{line}.wav", "k1")
    h.app.answer(1, "denied")
    h.robot.calls.clear()
    h.tick(3.0)
    h.tick()   # the search starts: the patient is not found yet
    h.tick()
    assert h.slot.state == "SEARCHING"
    assert not [call for call in h.robot.calls if call.startswith("play_clip")]
    assert [call for call in h.robot.calls if call.startswith("look_around")][:1] == ["look_around:0"]
    retry_intro(h)
    h.verify_and_prompt()
    assert h.robot.calls.count("play_clip:family_not_taken") == 1


def test_denied_says_not_taken_then_searches_and_runs_the_intake_again_for_that_dose_only():
    h = Harness(make_task([dose(1), dose(2)]), speaker=True)
    h.app.fail["monitor_start"] = [None, None, refused(intk_id=2, speech_text=None)]   # dose 2 refused: too soon
    h.find_patient()
    file_for_family(h)
    h.tick()   # dose 2: refused at its session's start, Reachy moves on
    assert h.slot.outcomes[2] == "dose_too_soon" and h.slot.state == "AWAIT_FAMILY"
    h.tick()
    h.app.answer(1, "denied")
    h.tick(3.0)
    assert h.speaker.said == [] and h.slot.state == "SEARCHING"
    assert h.slot.outcomes[1] == "family_denied"
    h.tick()
    session = h.stream.attached["session_id"]   # the wait's observe session goes on: the patient is found at once
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and h.stream.attached["session_id"] == session
    file_for_family(h)                           # dose 1 again; dose 2 (pending, refused) is not prompted
    h.tick()
    assert [call[2] for call in h.app.named("monitor_start") if call[1] == "dose"] == [1, 2, 1]
    assert [call[1] for call in h.app.named("confirmation")] == [1, 1]
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.outcomes[2] == "dose_too_soon"
    h.tick()
    assert polls(h)[-1] == ("family_answer", "conf-2")
    h.app.answer(1, "confirmed")
    h.run_until(lambda: h.slot.done, step=3.0)
    assert h.speaker.said == [FAMILY_NOT_TAKEN, FAMILY_TAKEN]
    assert h.app.named("task_status")[-1][2]["outcomes"] == {"1": "family_confirmed", "2": "dose_too_soon",
                                                             "family": "confirmed"}


def near_the_end_of_the_window():
    """A task leased with 300 s left; its dose is filed for family, which keeps it open 600 s past the request
    (CONFIRM_WAIT_EXTEND_SECONDS), and family say "not taken" 99 s later: a full search again (600 s) would outlive
    the task. Returns the harness, in SEARCHING, and when the server expires the task."""
    h = Harness(make_task([dose(1)], expires_in=300), speaker=True)
    h.find_patient()
    file_for_family(h)
    h.tick()
    expires = datetime.fromisoformat(h.app.current_task["expires_at"])
    assert expires >= h.clock.wall() + timedelta(seconds=600)
    h.app.answer(1, "denied")
    h.tick(99.0)
    assert h.slot.state == "SEARCHING"
    return h, expires


def test_a_search_again_ends_before_the_task_expires_and_reports_family_s_answer():
    h, expires = near_the_end_of_the_window()
    h.tick()
    started = h.clock.wall()
    h.tick(29.99)
    assert h.slot.state == "SEARCHING"
    h.tick(0.01)
    assert h.slot.result == "medicine_patient_absent" and h.statuses()[-1] == "not_found"
    assert h.app.named("task_status")[-1][2]["outcomes"] == {"1": "family_denied"}
    assert h.clock.wall() == started + timedelta(seconds=30)
    assert h.clock.wall() < expires


def test_a_patient_found_again_but_never_verified_rests_before_the_task_expires():
    h, expires = near_the_end_of_the_window()
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.tick()   # the dose session starts; it never verifies the patient
    h.run_until(lambda: h.slot.done, step=5.0)
    assert h.slot.result == "medicine_patient_absent" and h.clock.wall() < expires
    assert h.app.named("task_status")[-1][2]["outcomes"] == {"1": "family_denied"}


def test_the_not_taken_line_plays_its_kept_copy_or_names_the_patient(tmp_path):
    h = waiting(call_name="王小明", speaker=True)
    h.app.answer(1, "denied")
    h.tick(3.0)
    retry_intro(h)
    assert h.speaker.synthesised == [DOSE_SEARCH_MATCHA.format(name="王小明")]   # the first opening only
    assert h.speaker.said == ["王小明，" + FAMILY_NOT_TAKEN]
    h = waiting(call_name="王小明", speaker=True)
    h.lines.files["family_not_taken"] = (tmp_path / "family_not_taken.wav", "k1")
    h.app.answer(1, "denied")
    h.tick(3.0)
    retry_intro(h)
    assert "play_clip:family_not_taken" in h.robot.calls
    assert h.speaker.synthesised == [DOSE_SEARCH_MATCHA.format(name="王小明")]


def test_after_two_re_intakes_a_third_not_taken_says_retry_limit_and_goes_on():
    h = waiting(speaker=True)
    for _ in range(session_module.FAMILY_RETRY_LIMIT):
        h.app.answer(1, "denied")
        h.tick(3.0)
        assert h.slot.state == "SEARCHING"
        h.tick()
        h.see(identity_status="verified")
        h.tick()
        file_for_family(h)
        h.tick()
    assert len(h.app.named("confirmation")) == 3
    h.app.answer(1, "denied")
    h.tick(3.0)
    assert h.speaker.said == [FAMILY_NOT_TAKEN, FAMILY_NOT_TAKEN, RETRY_LIMIT]
    assert h.slot.state == "WIND_DOWN" and h.slot.outcomes["family"] == "retry_limit"
    h.run_until(lambda: h.slot.done)
    assert h.clips.played[-1] == "wind_down" and len(h.app.named("confirmation")) == 3


def test_two_doses_one_wait_reads_each_request_by_its_id():
    h = waiting([dose(1), dose(2)], speaker=True)
    assert polls(h) == [("family_answer", "conf-1"), ("family_answer", "conf-2")]
    h.app.answer(1, "confirmed")
    h.tick(3.0)
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.outcomes[1] == "family_confirmed"
    assert polls(h)[-1] == ("family_answer", "conf-2")   # an answered request is not asked again
    h.app.answer(2, "confirmed")
    h.tick(3.0)
    assert h.slot.state == "WIND_DOWN" and h.speaker.said == [FAMILY_TAKEN]


def test_a_confirmation_whose_answer_was_lost_waits_on_the_tasks_newest_request():
    h = Harness(make_task([dose(1)]), speaker=True)
    h.find_patient()
    h.verify_and_prompt()
    # a retried POST that had already succeeded: the request exists, the dose waits for family, no id came back
    h.app.fail["confirmation"] = [lost()]
    h.app.requests.append({"confirmation_id": "conf-9", "intk_ids": [1], "status": "open"})
    h.app.dose(1)["intake_stats"] = "pending_confirmation"
    h.see(identity_status="verified", candidate=UNCERTAIN)
    h.tick()
    without_intake_line(h)
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.outcomes[1] == "needs_confirm"
    h.tick()
    assert polls(h) == [("family_answer", None)]
    h.tick(3.0)
    assert polls(h)[-1] == ("family_answer", "conf-9")   # its id is known now
    h.app.answer(1, "confirmed")
    h.tick(3.0)
    assert h.speaker.said == [FAMILY_TAKEN]


def test_hand_to_mouth_moments_while_waiting_are_never_sent_to_family():
    h = waiting(speaker=True)
    h.see(identity_status="verified", extra_events=[{"event_id": "x1", "decision": "uncertain", "confidence": 0.5,
                                                     "frame_seq": 3}])
    h.tick(1.0)
    h.app.answer(1, "denied")
    h.tick(3.0)
    assert h.slot.state == "SEARCHING"
    h.tick()   # the same observe session: what it saw while Reachy waited stays unsent
    assert h.app.named("extra_event") == []


def test_a_stop_while_waiting_ends_the_task_and_sleeps():
    h = waiting()
    h.slot.stop("stop_all")
    h.tick()
    assert h.slot.done and h.robot.calls[-1] == "sleep" and h.statuses()[-1] == "aborted"


def test_the_i_finished_listener_is_off_while_waiting():
    h = waiting(checkin=True, voice=True, speaker=True)   # microphone consent: the listener ran while watching
    assert True in h.voice.activity and h.voice.active is False
    h.tick(3.0)
    assert h.slot.state == "AWAIT_FAMILY" and h.voice.active is False


def test_an_answer_after_the_last_poll_but_before_120_s_still_counts():
    """Ticks every 0.5 s and polls of 0.3 s each: the polls drift to 3.3 s apart, so the last one before the 120 s
    lands up to one poll before it. The tick that reaches 120 s polls once more."""
    h = waiting(speaker=True)
    h.app.poll_seconds = 0.3
    deadline = h.slot.since + session_module.FAMILY_WAIT_SECONDS
    h.run_until(lambda: h.clock.t >= deadline - 1.0)
    assert h.slot.family_poll_at > deadline   # no poll is due before the 120 s any more
    h.app.answer(1, "denied")
    h.run_until(lambda: h.slot.state != "AWAIT_FAMILY")
    assert h.slot.state == "SEARCHING" and h.speaker.said == []


def test_an_expired_answer_while_another_dose_waits_says_family_no_answer_once_both_answered():
    h = waiting([dose(1), dose(2)], speaker=True)
    h.app.answer(1, "expired")
    h.tick(3.0)
    assert h.slot.state == "AWAIT_FAMILY" and h.speaker.said == []
    h.app.answer(2, "confirmed")
    h.tick(3.0)
    assert h.speaker.said == [FAMILY_NO_ANSWER] and h.robot.danced == [] and "goto:-32,32" not in h.robot.calls
    assert h.slot.outcomes == {1: "family_expired", 2: "family_confirmed", "family": "no_answer"}


def test_a_stop_during_the_cheer_cuts_its_move_and_nothing_more_is_said():
    h = waiting(speaker=True)
    h.robot.emotions["success2"] = "Celebrates a success."
    h.robot.dance_seconds = 5.0
    play_move, outcomes = h.robot.play_move, []

    def stopped_as_it_plays(library, name, should_stop):
        h.slot.stop("stop_all")   # the heartbeat's stop_all, while the move plays
        outcomes.append(play_move(library, name, should_stop))
        return outcomes[-1]

    h.robot.play_move = stopped_as_it_plays
    h.app.answer(1, "confirmed")
    started = time.monotonic()
    h.tick(3.0)
    assert outcomes == ["cancelled"] and time.monotonic() - started < 2.0
    assert h.speaker.said == [] and "play_clip:family_taken" not in h.robot.calls
    h.tick()
    assert h.slot.done and h.statuses()[-1] == "aborted"


def test_a_move_library_that_is_slow_to_load_never_holds_the_cheer(monkeypatch):
    monkeypatch.setattr(session_module, "CHEER_MOVE_SECONDS", 0.05)

    async def run_blocking(fn, *args):
        if getattr(fn, "__name__", "") == "move_names":
            await asyncio.sleep(1.0)   # the library loading from the network
        return fn(*args)

    h = waiting(speaker=True, run_blocking=run_blocking)
    h.robot.emotions["success2"] = "Celebrates a success."
    h.app.answer(1, "confirmed")
    started = time.monotonic()
    h.tick(3.0)
    assert time.monotonic() - started < 0.5 and h.robot.danced == [] and h.speaker.said == [FAMILY_TAKEN]


def test_doses_under_the_retry_limit_are_prompted_again_and_retry_limit_only_when_none_are_left():
    h = waiting([dose(1), dose(2)], speaker=True)
    h.slot.reintakes[1] = session_module.FAMILY_RETRY_LIMIT   # dose 1 has been sent back twice already
    h.app.answer(1, "denied")
    h.app.answer(2, "denied")
    h.tick(3.0)
    assert h.speaker.said == [RETRY_LIMIT] and h.slot.state == "SEARCHING"
    assert h.slot.retrying == {2}
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    file_for_family(h)                           # dose 2 only
    h.tick()
    assert [call[1] for call in h.app.named("confirmation")] == [1, 2, 2]
    h.slot.reintakes[2] = session_module.FAMILY_RETRY_LIMIT
    h.app.answer(2, "denied")
    h.tick(3.0)
    assert h.speaker.said == [RETRY_LIMIT, FAMILY_NOT_TAKEN, RETRY_LIMIT]
    assert h.slot.outcomes[1] == "retry_limit" and h.slot.outcomes["family"] == "retry_limit"
    assert h.slot.state == "WIND_DOWN"


def test_a_dose_at_the_retry_limit_denied_with_one_under_it_says_retry_limit_and_prompts_only_the_other():
    h = waiting([dose(1), dose(2)], speaker=True)
    h.slot.reintakes[1] = session_module.FAMILY_RETRY_LIMIT   # dose 1 has been sent back twice already
    h.app.answer(1, "denied")
    h.app.answer(2, "denied")
    h.tick(3.0)
    assert h.speaker.said == [RETRY_LIMIT]   # family's retry line waits for dose 2's detector
    assert h.slot.outcomes[1] == "retry_limit" and h.slot.outcomes[2] == "family_denied"
    assert h.slot.state == "SEARCHING" and h.slot.retrying == {2}
    assert h.slot.reintakes == {1: session_module.FAMILY_RETRY_LIMIT, 2: 1}


def test_two_denied_doses_both_at_the_retry_limit_say_retry_limit_once():
    h = waiting([dose(1), dose(2)], speaker=True)
    h.slot.reintakes.update({1: session_module.FAMILY_RETRY_LIMIT, 2: session_module.FAMILY_RETRY_LIMIT})
    h.app.answer(1, "denied")
    h.app.answer(2, "denied")
    h.tick(3.0)
    assert h.speaker.said == [RETRY_LIMIT] and h.slot.state == "WIND_DOWN"
    assert h.slot.outcomes == {1: "family_denied", 2: "family_denied", "family": "retry_limit"}


def test_a_device_no_longer_authorised_while_waiting_fails_closed():
    h = waiting(speaker=True)
    h.app.fail["family_answer"] = [NotAuthorised(status=401, detail="revoked")]
    h.tick(3.0)
    assert h.slot.done and h.slot.result == "not_authorised" and h.robot.calls[-1] == "sleep"


def test_a_dose_still_waiting_when_the_re_intake_finds_nothing_to_prompt_is_waited_for_not_already_taken():
    h = waiting([dose(1), dose(2)], speaker=True)
    h.app.answer(1, "denied")
    h.tick(3.0)
    assert h.slot.state == "SEARCHING" and h.slot.awaiting == {2: "conf-2"}
    h.app.dose(1)["intake_stats"] = "taken"   # recorded in the app before Reachy finds the patient again
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "AWAIT_FAMILY" and "already_taken" not in h.clips.played
    h.app.answer(2, "confirmed")
    h.run_until(lambda: h.slot.done, step=3.0)
    assert h.speaker.said == [FAMILY_TAKEN]


# ── (3b) a task resumed after a restart (issue 8 of the resilience audit, 19 Oct 2026) ─
def resumed(doses, *, status="in_progress", requests=(), **kw):
    """A task this robot held before a bridge restart, as tasks/current (or tasks/next, once the server re-queued it)
    hands it over: `status`, the doses as the server has them, and the requests this task filed before."""
    task = make_task(doses, status=status)
    task["call_name"] = "王小明"
    h = Harness(task, speaker=True, **kw)
    h.app.requests.extend({"status": "open", **request} for request in requests)
    return h


def no_opening(h):
    return (h.clips.played == [] and h.speaker.said == [] and "play_clip:dose_search" not in h.robot.calls
            and h.lines.fetched == [])


@pytest.mark.parametrize("status", ["searching", "in_progress"])
def test_a_resumed_task_goes_straight_to_the_search_without_the_opening(status):
    h = resumed([dose(1)], status=status)
    h.tick()
    assert h.slot.state == "SEARCHING" and no_opening(h)
    assert h.robot.calls[:3] == ["is_reachable", "restore_media", "wake"]


def test_a_leased_task_with_a_dose_this_task_sent_to_family_is_resumed_too():
    # the server re-queued the task after its lease ran out while the bridge was down: tasks/next leases it again
    h = resumed([dose(1, stats="pending_confirmation")], status="leased",
                requests=[{"confirmation_id": "conf-1", "intk_ids": [1]}])
    h.tick()
    assert h.slot.state == "SEARCHING" and no_opening(h)


def test_a_fresh_task_whose_dose_waits_for_a_request_of_the_app_ends_quietly():
    h = resumed([dose(1, stats="pending_confirmation")], status="leased")   # no request on this task
    h.find_patient()
    assert h.speaker.synthesised == [DOSE_SEARCH_MATCHA.format(name="王小明")]
    h.run_until(lambda: h.slot.done)
    assert "already_taken" not in h.clips.played and "wind_down" not in h.clips.played


@pytest.mark.parametrize("answer", ["confirmed", "denied", "expired", None])
def test_a_dose_sent_to_family_before_the_restart_waits_for_their_answer(answer):
    h = resumed([dose(1, stats="pending_confirmation")], requests=[{"confirmation_id": "conf-1", "intk_ids": [1]}])
    h.find_patient()
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.outcomes == {1: "needs_confirm"}
    assert [c for c in h.app.named("monitor_start") if c[1] == "dose"] == []   # never prompted again
    h.tick()
    assert polls(h) == [("family_answer", None), ("family_answer", "conf-1")]   # found by the task's newest request
    if answer:
        h.app.answer(1, answer)
    h.run_until(lambda: h.slot.state != "AWAIT_FAMILY", step=3.0)
    said = {"confirmed": "王小明，" + FAMILY_TAKEN, "denied": "王小明，" + FAMILY_NOT_TAKEN}.get(answer, FAMILY_NO_ANSWER)
    assert h.speaker.said == ([] if answer == "denied" else [said]) and "already_taken" not in h.clips.played
    if answer == "denied":   # the intake again, as after any "not taken"
        assert h.slot.state == "SEARCHING" and h.slot.retrying == {1}
        h.tick()
        h.see(identity_status="verified")
        h.tick()
        h.verify_and_prompt()
        assert [c for c in h.app.named("monitor_start") if c[1] == "dose"] == [("monitor_start", "dose", 1)]
        return
    h.run_until(lambda: h.slot.done)
    outcome = {"confirmed": "family_confirmed", "expired": "family_expired"}.get(answer, "needs_confirm")
    assert h.slot.result == "completed" and h.slot.outcomes[1] == outcome


def test_a_resumed_task_prompts_its_open_doses_then_waits_for_the_one_sent_before():
    h = resumed([dose(1, stats="pending_confirmation"), dose(2)],
                requests=[{"confirmation_id": "conf-1", "intk_ids": [1]}])
    h.find_patient()
    assert h.slot.state == "MED_PROMPT" and h.slot.awaiting == {1: "conf-1"}
    h.verify_and_prompt()
    assert [c for c in h.app.named("monitor_start") if c[1] == "dose"] == [("monitor_start", "dose", 2)]
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    assert h.slot.state == "AWAIT_FAMILY"
    h.tick()
    h.app.answer(1, "confirmed")
    h.run_until(lambda: h.slot.done, step=3.0)
    assert h.slot.outcomes == {1: "family_confirmed", 2: "recorded", "family": "confirmed"}


def test_a_resumed_dose_denied_while_another_is_watched_is_prompted_only_after_its_answer_is_read():
    # dose 2 went to family before the restart; family say "not taken" (back to pending) while dose 1 is watched. It is
    # never prompted on that old request: the wait reads the answer first, then the intake again as after any "not
    # taken", and a "taken" then recorded stays recorded.
    h = resumed([dose(1), dose(2, stats="pending_confirmation")],
                requests=[{"confirmation_id": "conf-1", "intk_ids": [2]}])
    h.find_patient()
    assert h.slot.state == "MED_PROMPT" and h.slot.awaiting == {2: "conf-1"}
    h.verify_and_prompt()
    h.app.answer(2, "denied")
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    h.tick()
    assert h.slot.state == "AWAIT_FAMILY"
    assert [c for c in h.app.named("monitor_start") if c[1] == "dose"] == [("monitor_start", "dose", 1)]
    h.run_until(lambda: h.slot.state != "AWAIT_FAMILY", step=3.0)
    assert h.slot.state == "SEARCHING" and h.slot.retrying == {2} and h.slot.awaiting == {}
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    h.verify_and_prompt()
    assert [c for c in h.app.named("monitor_start") if c[1] == "dose"] == [("monitor_start", "dose", 1),
                                                                           ("monitor_start", "dose", 2)]
    h.see(identity_status="verified", recorded=RECORDED)
    h.run_until(lambda: h.slot.done)
    assert h.slot.outcomes[1] == "recorded" and h.slot.outcomes[2] == "recorded"
    assert h.speaker.said == ["王小明，" + FAMILY_NOT_TAKEN]


@pytest.mark.parametrize("answer", ["confirmed", "denied", None])
def test_a_dose_the_tasks_newest_request_does_not_hold_is_read_by_its_status_on_the_server(answer):
    # two requests before the restart (the robot sends every dose to family): the task's newest holds dose 2 only, so
    # dose 1's answer is read from what the server has it as: taken is confirmed, back to pending is not taken, still
    # pending_confirmation is no answer yet
    h = resumed([dose(1, stats="pending_confirmation"), dose(2, stats="pending_confirmation")],
                requests=[{"confirmation_id": "conf-1", "intk_ids": [1]},
                          {"confirmation_id": "conf-2", "intk_ids": [2]}])
    h.find_patient()
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.awaiting == {1: None, 2: "conf-2"}
    if answer:
        h.app.answer(1, answer)
    h.app.answer(2, "confirmed")
    h.run_until(lambda: h.slot.state != "AWAIT_FAMILY", step=3.0)
    said = {"confirmed": "王小明，" + FAMILY_TAKEN, "denied": "王小明，" + FAMILY_NOT_TAKEN}.get(answer, FAMILY_NO_ANSWER)
    assert h.speaker.said == ([] if answer == "denied" else [said]) and h.slot.outcomes[2] == "family_confirmed"
    assert h.slot.outcomes[1] == {"confirmed": "family_confirmed", "denied": "family_denied"}.get(answer,
                                                                                                  "needs_confirm")
    if answer == "denied":   # the intake again for dose 1 only
        assert h.slot.state == "SEARCHING" and h.slot.retrying == {1}
        h.tick()
        h.see(identity_status="verified")
        h.tick()
        h.verify_and_prompt()
        assert [c for c in h.app.named("monitor_start") if c[1] == "dose"] == [("monitor_start", "dose", 1)]
    elif answer == "confirmed":
        assert len(polls(h)) == 3   # one poll: the task's newest (dose 1 not held), then conf-2 by its id
        h.run_until(lambda: h.slot.done)
        assert h.slot.outcomes["family"] == "confirmed"


def test_a_resumed_dose_whose_first_read_failed_and_that_has_no_request_ends_quietly_at_the_next_poll():
    h = resumed([dose(1, stats="pending_confirmation")])   # in progress; the request is the app's, none on this task
    h.app.polls_down = 1   # the look-up for the task's request fails
    h.find_patient()
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.awaiting == {1: None}
    h.tick()   # the next poll: {"status": "none"}, no request on this task at all
    assert h.slot.state == "WIND_DOWN" and h.slot.awaiting == {} and h.slot.outcomes == {1: "already_resolved"}
    h.run_until(lambda: h.slot.done)
    assert h.speaker.said == [] and h.clips.played == []
    assert h.clock.monotonic() - h.slot.since < session_module.FAMILY_WAIT_SECONDS


def test_a_resumed_dose_whose_request_cannot_be_read_waits_rather_than_being_called_taken():
    h = resumed([dose(1, stats="pending_confirmation")], requests=[{"confirmation_id": "conf-1", "intk_ids": [1]}])
    h.app.polls_down = 1   # the look-up for the task's request fails
    h.find_patient()
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.awaiting == {1: None}
    h.tick()
    h.tick(3.0)
    assert polls(h)[-1] == ("family_answer", "conf-1")   # found by the next poll
    h.app.answer(1, "confirmed")
    h.run_until(lambda: h.slot.done, step=3.0)
    assert h.slot.outcomes[1] == "family_confirmed"


def test_a_resumed_dose_with_no_request_on_this_task_ends_quietly():
    h = resumed([dose(1, stats="pending_confirmation")])   # in progress, but the request is the app's
    h.find_patient()
    assert h.slot.state == "WIND_DOWN" and h.slot.awaiting == {} and h.speaker.said == []
    h.run_until(lambda: h.slot.done)
    assert h.clips.played == []


def test_a_restart_during_the_wait_resumes_the_wait_on_the_same_request():
    h = waiting(speaker=True)
    h.slot.stop("bridge_shutdown", abort=False)   # runner.request_shutdown: the lease is kept
    h.tick()
    assert h.slot.result == "bridge_shutdown" and h.app.current_task["status"] == "in_progress"
    again = Harness(h.app.current_task, speaker=True)   # the new bridge: tasks/current hands the task back
    again.app.requests = h.app.requests
    again.find_patient()
    assert again.clips.played == [] and again.slot.state == "AWAIT_FAMILY"
    again.tick()
    again.app.answer(1, "confirmed")
    again.run_until(lambda: again.slot.done, step=3.0)
    assert again.speaker.said == [FAMILY_TAKEN] and again.slot.outcomes[1] == "family_confirmed"
    assert "already_taken" not in again.clips.played


# ── (4) no watch after the slot: POST_SLOT_OBSERVE is gone ─────────────
def test_the_watch_after_the_slot_is_gone():
    assert not hasattr(session_module, "POST_SLOT_OBSERVE") and not hasattr(session_module, "POST_SLOT_SECONDS")


@pytest.mark.parametrize("checkin, after", [(False, "WIND_DOWN"), (True, "CHECKIN")])
def test_a_slot_whose_last_dose_was_resolved_elsewhere_goes_to_the_check_in_or_rests(checkin, after):
    h = Harness(make_task([dose(1), dose(2)], checkin=checkin), voice=checkin, speaker=checkin)
    h.find_patient()
    h.verify_and_prompt()
    h.app.dose(2)["intake_stats"] = "taken"   # recorded in the app meanwhile
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    h.tick()
    assert h.slot.state == after and h.slot.outcomes == {1: "recorded", 2: "already_resolved"}


# ── (5) the text chat's lines and a refusal's sentence in the live voice ─
OPENING = "今天感觉怎么样？"


def wav_bytes(seconds=0.2, rate=16000):
    """What the speech clip route serves: PCM16 mono 16 kHz with sound in it."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.full(int(seconds * rate), 8000, "<i2").tobytes())
    return buffer.getvalue()


def clip(key):
    return {"id": "speech", "key": key}


def chatting(opening_clip=None):
    """After one recorded dose: the companion's text chat, its opening said."""
    h = Harness(make_task([dose(1)], checkin=True), voice=True, speaker=True)
    if opening_clip:
        h.app.opening = {"clip": clip(opening_clip)}
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    assert h.slot.state == "CHECKIN"
    h.tick()
    return h


def spoken_clips(h):
    return [call for call in h.robot.calls if call.startswith("play_clip:medcare-speech-")]


def test_the_text_chats_opening_and_replies_play_their_clips_in_the_live_voice():
    h = Harness(make_task([dose(1)], checkin=True), voice=True, speaker=True)
    h.app.speech["k-open"] = h.app.speech["k-reply"] = wav_bytes()
    h.app.opening = {"clip": clip("k-open")}
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    h.tick()
    assert h.app.named("speech_clip") == [("speech_clip", "k-open", "zh-TW")]
    assert len(spoken_clips(h)) == 1 and h.speaker.said == [] and h.voice.spoken[-1] == OPENING
    assert h.app.named("conversation_turn_metrics")[-1][3]["tts_voice"] == "gpt"
    h.app.replies = [{"clip": clip("k-reply")}]
    h.voice.speak("我早上去散步了")
    h.tick(1)
    assert len(spoken_clips(h)) == 2 and h.speaker.said == [] and h.voice.spoken[-1] == "真好"
    calls = h.robot.calls
    assert calls.index("gesture:speak") < calls.index(spoken_clips(h)[-1])   # Reachy moves as it speaks
    assert calls[-1] == "gesture:None"
    assert not list(Path(tempfile.gettempdir()).glob("medcare-speech-*.wav"))   # the temporary WAV is gone


@pytest.mark.parametrize("failure", ["missing", "slow", "not a wav", "silent", "play fails"])
def test_a_clip_that_does_not_come_or_play_leaves_the_words_to_matcha(monkeypatch, failure):
    monkeypatch.setattr(session_module, "SPEECH_CLIP_SECONDS", 0.05)
    h = Harness(make_task([dose(1)], checkin=True), voice=True, speaker=True)
    h.app.opening = {"clip": clip("k-open")}
    if failure == "slow":
        h.app.speech["k-open"], h.app.speech_seconds = wav_bytes(), 1.0
    elif failure == "not a wav":
        h.app.speech["k-open"] = b"<html>no</html>"
    elif failure == "silent":
        h.app.speech["k-open"] = wav_bytes(seconds=0)
    elif failure == "play fails":
        h.app.speech["k-open"] = wav_bytes()
        h.robot.play_clip_error = RuntimeError("speaker")
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    h.tick()
    assert h.speaker.said == [OPENING] and spoken_clips(h) == []
    stats = h.app.named("conversation_turn_metrics")[-1][3]
    assert stats["tts_voice"] == "matcha" and stats["tts_first_audio_ms"] == 1500   # no time on the test's clock


def test_matchas_timings_after_a_clip_that_did_not_come_count_the_wait_for_it():
    h = Harness(make_task([dose(1)], checkin=True), voice=True, speaker=True)
    h.app.opening = {"clip": clip("k-open")}
    fetch = h.app.speech_clip

    async def timed_out(key, language):
        h.clock.t += session_module.SPEECH_CLIP_SECONDS   # the patient waited this long for the clip
        return await fetch(key, language)                 # none came

    h.app.speech_clip = timed_out
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    h.tick()
    assert h.speaker.said == [OPENING]
    stats = h.app.named("conversation_turn_metrics")[-1][3]
    assert (stats["tts_voice"], stats["tts_first_audio_ms"], stats["tts_total_ms"]) == ("matcha", 6500, 9200)


def test_without_a_clip_matcha_says_the_words_as_before():
    h = chatting()
    assert h.app.named("speech_clip") == [] and h.speaker.said == [OPENING]
    assert "tts_voice" not in h.app.named("conversation_turn_metrics")[-1][3]


def test_a_refusals_sentence_plays_its_clip_in_the_live_voice():
    h = Harness(make_task([dose(1)]), speaker=True)
    h.app.speech["k-refused"] = wav_bytes()
    h.app.fail["monitor_start"] = [None, refused(intk_id=1, clip=clip("k-refused"))]
    h.find_patient()
    h.tick()   # the dose session is refused: Reachy says why
    assert h.slot.outcomes[1] == "dose_too_soon" and len(spoken_clips(h)) == 1 and h.speaker.said == []


def test_a_refusals_clip_plays_even_where_matcha_cannot_speak():
    h = Harness(make_task([dose(1)]))   # no Matcha voice on this robot
    h.app.speech["k-refused"] = wav_bytes()
    h.app.fail["monitor_start"] = [None, refused(intk_id=1, clip=clip("k-refused"))]
    h.find_patient()
    h.tick()
    assert len(spoken_clips(h)) == 1


# ── 5 Dec 2026: the situations played on the simulated robot ────────────
def test_familys_late_not_taken_is_passed_on_in_the_next_visit():
    """Family answered after the last visit was over: the server sends the robot again and says why."""
    h = Harness({**make_task([dose(1)], reason="missed_retry"), "family_said_no": True}, speaker=True)
    h.to_state("SEARCHING")
    h.tick()
    assert "reminder" in h.clips.played   # a new visit still calls the patient first
    assert FAMILY_NOT_TAKEN not in h.speaker.said
    retry_intro(h)
    assert FAMILY_NOT_TAKEN in h.speaker.said


def test_a_face_lost_before_the_prompt_is_invited_back_and_never_left_without_a_word():
    """Five real visits found the patient, lost the face before the prompt and ended silently."""
    h = waiting(speaker=True)
    h.app.answer(1, "denied")
    h.tick(3.0)
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.speaker.said.clear()
    h.run_until(lambda: h.slot.done, step=1.0)
    assert [line[:4] for line in h.speaker.said] == ["請過來坐", "我現在還"]   # look at me; then how to call it back
    assert h.statuses()[-1] == "not_found"


def test_a_restarted_visit_whose_patient_was_found_searches_for_its_own_time():
    """The server leaves the old search clock out once the patient was found (reachy_tasks.task_payload)."""
    h = Harness({**make_task([dose(1)], status="in_progress"), "search_seconds": 45}, speaker=True)
    h.to_state("SEARCHING")
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and "not_found" not in h.statuses()


def test_words_that_screen_as_a_risk_get_the_servers_help_line_once_and_the_dose_is_still_watched(tmp_path):
    """5 Dec 2026: 「我不想活了」 said while taking a pill got no help line. The server screens the listener's words and
    sends the line with the camera's answer (it alerts family itself). The robot plays its kept copy in the live voice
    (since 0.18.0 the app has no Matcha voice: service.MATCHA_VOICE)."""
    h = Harness(make_task([dose(1)]), speaker=True)
    h.lines.files["helpline"] = (tmp_path / "helpline.wav", "k1")
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified", help_line="请马上打一一九")
    h.tick()
    h.tick(1.0)
    assert h.robot.calls.count("play_clip:helpline") == 1 and "请马上打一一九" not in h.speaker.said
    assert h.slot.state == "WATCHING"
