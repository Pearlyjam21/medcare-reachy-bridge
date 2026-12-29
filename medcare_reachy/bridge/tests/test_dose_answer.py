"""A patient with no family linked confirms their own dose aloud (29 Dec 2026, robot app 0.18.53): 小慈 asks whether the
medicine went down, and the answer records the dose, brings the pill back, or is asked once more."""

import time

import pytest

from medcare_reachy.bridge.app_client import AppUnreachable
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_meal_answer import meal_listener
from medcare_reachy.bridge.tests.test_voice import wait_for
from medcare_reachy.bridge.tests.test_voice_cloud import speak
from medcare_reachy.bridge.session import DOSE_SEEN_SECONDS
from medcare_reachy.bridge.voice import CUT_YES_SECONDS, MUTE_TAIL_SECONDS, dose_answer

LINES = {"intake_low": "沒看清楚嗎", "intake_mid": "吞了嗎", "confirm_with_caregiver": "請說一聲", "family_no_answer": "不確定",
         "family_taken": "拍拍手", "family_not_taken": "現在吃", "retry_limit": "先休息"}


# ── the words ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("text", [
    "對", "對啊", "对对对", "有", "有喔", "有吞", "是的", "嗯嗯", "沒錯", "當然", "吞下去了", "我都吞下去了啦", "都吃完了", "有，吞下去了",
    "嗯，吞了", "吃掉了", "不好意思，我吞下去了", "沒問題，吃完了", "有，我用水吞下去了", "好，吞下去了", "有，謝謝你",
    "小慈，我吞下去了", "Yes.", "yes, I did", "yes I did", "yeah yeah", "I swallowed it", "yes, thank you"])
def test_a_clear_yes(text):
    assert dose_answer(text) == "taken"


@pytest.mark.parametrize("text", [
    "還沒", "还没有", "沒有啦", "還沒吞下去", "還沒吃完", "藥還沒", "對，還沒", "嗯，沒有", "吞不下去", "我吐出來了", "掉在地上了", "還有一顆", "我不想吃",
    "不吃了", "No.", "not yet", "I haven't", "yes, but I haven't taken it yet"])
def test_a_clear_no(text):
    assert dose_answer(text) == "not_taken"


@pytest.mark.parametrize("text", [
    None, "", "嗯", "好", "吃了沒", "有嗎", "是嗎？", "有沒有吞下去？", "昨天吃了", "我還沒吃飯", "沒喝水", "沒有，我吃完了", "吃了，又吐出來了", "他吃完了",
    "兒子吃過了", "等一下", "我不知道", "有點苦", "好像有吧", "I don't know", "您的藥都吞下去了嗎",
    "吞了一半", "有，吞了一半", "只吃了一顆", "有，在嘴裡", "吞了，卡住了", "應該吞了", "快吞下去了", "吞下去了吧", "有，要再吃一顆嗎？", "有，不知道",
    "yes, half of it", "yes half of it", "yes, some of it", "yes but it's stuck", "yes I think so", "yes never",
    "I took half of it", "yes, what time is it"])
def test_anything_else_is_asked_again(text):
    assert dose_answer(text) is None


@pytest.mark.parametrize("words, answer", [
    ("您的藥都吞下去了", None),        # the question heard back, its 嗎 lost: never a dose
    ("都吞下去了", "taken"),           # the same words without 您: the patient's
])
def test_the_question_heard_back_never_records_a_dose(tmp_path, words, answer):
    assert heard(tmp_path, words) == (answer and (answer, "local"))


@pytest.mark.parametrize("words, answer", [("有", None), ("吞下去了", None), ("還沒", "not_taken")])
def test_a_yes_that_lost_its_start_is_asked_again(tmp_path, words, answer):
    """「沒有」 said while her question still sounded is heard as 「有」."""
    assert heard(tmp_path, words, after=MUTE_TAIL_SECONDS) == (answer, "local")


def heard(tmp_path, words, after=MUTE_TAIL_SECONDS + CUT_YES_SECONDS + 0.2):
    voice, mic, vad, clock = meal_listener(tmp_path, [words, "還沒"], spoken="好，有看到了。您的藥都吞下去了嗎？", mode="dose")
    try:
        clock[0] += after
        speak(voice, mic)
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.1)
        return voice.answer_heard()
    finally:
        voice.stop()


def test_only_the_patient_a_working_camera_knew_a_moment_ago_answers_for_a_dose():
    h = asked()
    seen, gate = h.slot.seen_at, h.slot._accept_segment
    assert gate(seen, seen + DOSE_SEEN_SECONDS, "dose") and not gate(seen, seen + DOSE_SEEN_SECONDS + 0.1, "dose")
    h.stream.camera.state = "error"
    assert gate(seen, seen + 1, "done") and not gate(seen, seen + 1, "dose")


def test_a_failing_gate_drops_a_dose_answer(tmp_path):
    voice, *_ = meal_listener(tmp_path, [], mode="dose")
    try:
        voice.accept_segment = lambda *_: 1 / 0
        assert voice._accepts(0, 1, "chat", 1) and not voice._accepts(0, 1, "dose", 1)
    finally:
        voice.stop()


# ── the visit ───────────────────────────────────────────────────────────
def asked(*doses, confidence=0.56):
    """The camera is not sure about the first dose: the request is filed and 小慈 has asked the patient."""
    task = make_task(list(doses) or [dose(1)], microphone=True)
    task.update(patient_answers=True, lines={line_id: {"zh-TW": text} for line_id, text in LINES.items()})
    h = Harness(task, voice=True, speaker=True)
    h.find_patient()
    unsure(h, confidence)
    return h


def unsure(h, confidence=0.56):
    h.verify_and_prompt()
    h.speaker.said.clear()
    h.see(identity_status="verified", candidate={"event_id": "ev1", "decision": "uncertain", "confidence": confidence,
                                                 "frame_seq": 40, "ready": True})
    h.tick()


@pytest.mark.parametrize("confidence, line", [(0.2, "intake_low"), (0.56, "intake_mid"), (0.9, "intake_mid")])
def test_the_line_after_the_dose_asks_and_the_listener_hears_the_answer(confidence, line):
    h = asked(confidence=confidence)
    assert h.speaker.said == [LINES[line]] and h.slot.state == "DOSE_ANSWER"
    assert h.voice.active and h.voice.mode == "dose"
    h.tick()
    assert h.slot.monitor_key == ("observe", None)   # the dose's camera session is over


def test_a_yes_records_the_dose_and_she_cheers():
    h = asked()
    h.voice.answers("taken")
    h.tick()
    assert h.app.named("patient_answer") == [("patient_answer", "conf-1", "taken")]
    assert h.speaker.said[-1] == LINES["family_taken"] and h.slot.outcomes[1] == "patient_confirmed"
    assert h.slot.state == "WIND_DOWN" and h.slot.awaiting == {}


def test_a_yes_goes_on_with_the_next_medicine_and_cheers_after_the_last():
    h = asked(dose(1), dose(2))
    h.voice.answers("taken")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and h.slot.index == 1 and LINES["family_taken"] not in h.speaker.said
    unsure(h)
    assert h.slot.state == "DOSE_ANSWER" and h.voice.answer_heard() is None   # the first answer is not the second's
    h.voice.answers("taken")
    h.tick()
    assert h.speaker.said[-1] == LINES["family_taken"] and h.slot.outcomes[2] == "patient_confirmed"


def test_a_no_prompts_the_same_medicine_again_at_most_twice():
    h = asked()
    for _ in range(2):
        h.voice.answers("not_taken")
        h.tick()
        assert h.speaker.said[-1] == LINES["family_not_taken"]
        assert h.slot.state == "MED_PROMPT" and h.slot.index == 0 and 1 not in h.slot.outcomes
        unsure(h)
        assert h.slot.state == "DOSE_ANSWER"
    h.voice.answers("not_taken")
    h.tick()
    assert h.speaker.said[-1] == LINES["retry_limit"] and h.slot.outcomes[1] == "left_pending"
    assert h.slot.state == "WIND_DOWN"
    assert [call[1] for call in h.app.named("patient_answer")] == ["conf-1", "conf-2", "conf-3"]


@pytest.mark.parametrize("silent", [True, False])
def test_an_unclear_answer_is_asked_once_more_then_stays_open(silent):
    h = asked()
    for _ in range(2):
        assert h.slot.state == "DOSE_ANSWER" and h.voice.answer_heard() is None
        if silent:
            h.tick(8.5)
        else:
            h.voice.answers(None)
            h.tick()
    assert h.speaker.said == [LINES["intake_mid"], LINES["confirm_with_caregiver"]]
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.awaiting == {1: "conf-1"} and not h.app.named("patient_answer")


def test_an_answer_survives_a_lost_connection():
    h = asked()
    h.app.fail["patient_answer"] = [AppUnreachable("down")]
    h.voice.answers("taken")
    h.tick()
    assert h.slot.state == "DOSE_ANSWER"
    h.tick()
    assert h.slot.outcomes[1] == "patient_confirmed"


@pytest.mark.parametrize("told, state, outcome", [
    ({"status": "family_answers", "resolution": None}, "AWAIT_FAMILY", "needs_confirm"),
    ({"status": "resolved", "resolution": "expired"}, "WIND_DOWN", "family_expired")])
def test_a_yes_the_server_does_not_take_is_never_cheered(told, state, outcome):
    h = asked()
    h.app.refuse_answers = told
    h.voice.answers("taken")
    h.tick()
    assert h.slot.state == state and h.slot.outcomes[1] == outcome and LINES["family_taken"] not in h.speaker.said


def test_without_the_microphone_she_does_not_wait_for_an_answer():
    task = make_task([dose(1)])
    task.update(patient_answers=True, microphone=False, lines={"intake_mid": {"zh-TW": "吞了嗎"}})
    h = Harness(task, voice=True, speaker=True)
    h.find_patient()
    unsure(h)
    assert h.slot.state == "AWAIT_FAMILY"
