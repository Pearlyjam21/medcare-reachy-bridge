"""4 Dec 2026: a skipped dose earns no praise, and a watched patient's refusal leaves the dose open.

The camera and a later finished word keep their normal paths after encouragement. These tests use the visit's
fake server and listener; the real listener's transcript, echo and once-only handover are exercised below too.
"""

import asyncio
import logging

import pytest

from medcare_reachy.bridge.app_client import RequestRejected
from medcare_reachy.bridge.session import DONE_GRACE, REFUSE_ENCOURAGE, RETRY_LIMIT
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_voice import wait_for
from medcare_reachy.bridge.tests.test_voice_cloud import cloud_listener, done_lines, speak
from medcare_reachy.bridge.voice import _MEAL_FOLD, refusal_phrase


@pytest.mark.parametrize("stats", [
    ["skipped"], ["skipped", "skipped"], ["taken", "skipped"],
    ["pending_confirmation"], ["taken", "pending_confirmation"], ["taken", "taken"],
])
@pytest.mark.parametrize("path", ["search", "family"])
def test_resolved_visit_praises_only_when_every_dose_is_taken(stats, path):
    h = Harness(make_task([dose(i, stats=status) for i, status in enumerate(stats, 1)]), speaker=True)
    if path == "search":
        h.find_patient()
    else:
        h.slot.awaiting = dict.fromkeys(range(1, len(stats) + 1))
        asyncio.run(h.slot._family_answered(dict.fromkeys(h.slot.awaiting, "none")))
    taken = all(status == "taken" for status in stats)
    assert h.slot.state == ("ALREADY_TAKEN" if taken else "WIND_DOWN")
    h.run_until(lambda: h.slot.done)
    assert ("already_taken" in h.clips.played) is taken
    assert ("wind_down" in h.clips.played) is taken
    assert "thanks" not in h.clips.played and h.speaker.said == []
    assert h.app.named("confirmation") == []
    assert h.slot.result == "completed"


REFUSALS = ["不想吃", "不要吃", "我不吃", "不吃藥", "不吃药", "不吃了", "吃不下",
            "不要！", "我不要。", "不想", "I don't want to", "I don’t want to take it", "I won't take", "no, thanks"]
NOT_REFUSALS = ["不想吃飯", "不吃飯", "不想吃饭", "不吃饭", "我不吃早餐", "吃不下食物",
                "還沒吃", "还没吃", "等一下", "吃完了", "吃過了", "吃过了", "不要擔心", "我不要聊天",
                "不想睡覺", "not yet", "I don't want to eat food", "I won't take lunch", "I'm finished",
                REFUSE_ENCOURAGE["zh-TW"], REFUSE_ENCOURAGE["en"], "", None]


@pytest.mark.parametrize("text", REFUSALS)
def test_refusal_words(text):
    assert refusal_phrase(text)


@pytest.mark.parametrize("text", NOT_REFUSALS)
def test_other_words_are_not_refusals(text):
    assert not refusal_phrase(text)


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("text,refused", [
    ("我不要啦", True), ("不要啦", True), ("免了啦", True), ("免了", True), ("我今天不吃", True),
    ("這個我不要", True), ("太苦了我不要", True), ("我不要吃啦", True), ("不要不要", True),
    ("我不想吃啦", True), ("今天不想吃", True), ("算了，不吃了", True),
    ("我吃完了", False), ("我不要喝水", False), ("我不要冰的水", False), ("吃好了", False),
    ("我不要你走", False), ("不要急", False), ("不要緊", False), ("我不要等太久", False),
    ("等一下再吃", False), ("我還沒吃", False),
    ("這個藥我不要喔", True), ("藥不要啦", True), ("太苦了，不要喝水", False),
    ("這個我不要喝水", False), ("我不想吃飯啦", False), ("我不吃藥，吃過了", False),
])
def test_older_adults_watch_refusals_in_both_scripts(text, refused, folded):
    assert refusal_phrase(text.translate(_MEAL_FOLD) if folded else text) is refused


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("particle", ["", "啦", "喔", "哦", "啊", "呀", "吧", "耶", "囉"])
@pytest.mark.parametrize("text", ["不要", "我不要", "不想", "不要不要"])
def test_bare_refusals_allow_particles_but_not_another_object(text, particle, folded):
    words = text + particle
    if folded:
        words = words.translate(_MEAL_FOLD)
    assert refusal_phrase(words)
    assert not refusal_phrase(words + "喝水")


def watching(language="zh-TW"):
    h = Harness(make_task([dose(1), dose(2)], microphone=True), voice=True, speaker=True, language=language)
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified")
    return h


@pytest.mark.parametrize("older_server", [False, True])
def test_two_refusals_leave_dose_open_and_continue_even_if_event_is_rejected(older_server):
    h = watching()
    h.voice.refuse()
    h.tick()
    assert h.speaker.said == [REFUSE_ENCOURAGE["zh-TW"]]
    assert h.voice.spoken[-1] == REFUSE_ENCOURAGE["zh-TW"]
    assert h.slot.state == "WATCHING" and h.slot.monitor_key == ("dose", 1)
    assert h.voice.active and h.voice.holds == 0 and h.voice.max_holds == 1
    h.tick(1)
    h.tick(1)
    assert h.slot.refusals == {1: 1} and h.app.named("task_event") == []
    if older_server:
        h.app.fail["task_event"] = [RequestRejected("older server", status=422)]
    h.voice.refuse()
    h.tick()
    assert h.slot.outcomes[1] == "refused" and h.slot.state == "MED_PROMPT" and h.slot.index == 1
    assert h.speaker.said == [REFUSE_ENCOURAGE["zh-TW"], RETRY_LIMIT["zh-TW"]]
    [event] = h.app.named("task_event")
    assert event[1:3] == (1, "patient_refused") and event[3]["said_done"] is False
    assert h.app.dose(1)["intake_stats"] == "pending" and h.app.named("confirmation") == []
    assert "thanks" not in h.clips.played and "already_taken" not in h.clips.played
    h.verify_and_prompt()
    h.see(identity_status="verified")
    h.voice.refuse()
    h.tick()
    assert h.slot.refusals == {1: 2, 2: 1} and h.slot.state == "WATCHING"
    h.voice.refuse()
    h.tick()
    h.run_until(lambda: h.slot.done)
    assert h.slot.result == "completed" and h.slot.outcomes == {1: "refused", 2: "refused"}
    assert [event[1:3] for event in h.app.named("task_event")] == [(1, "patient_refused"), (2, "patient_refused")]
    assert all(dose["intake_stats"] == "pending" for dose in h.app.task["doses"])


@pytest.mark.parametrize("result", ["camera", "finished"])
def test_normal_intake_after_first_refusal(result):
    h = watching()
    h.voice.refuse()
    h.tick()
    if result == "camera":
        h.see(identity_status="verified", recorded={"status": "taken", "event_id": "pill"})
    else:
        h.voice.say("吃完")
    h.tick(1)
    if result == "finished":
        h.tick(DONE_GRACE)
        assert h.app.named("confirmation")[0][2] == "patient_claim"
    assert h.slot.outcomes[1] == ("recorded" if result == "camera" else "needs_confirm")
    assert h.app.named("task_event") == [] and h.clips.played.count("thanks") == 1


@pytest.mark.parametrize("language", ["zh-TW", "en"])
def test_encouragement_uses_kept_live_voice_and_registers_echo_words(language):
    h = watching(language)
    h.lines.files["refuse_encourage"] = ("refuse_encourage.wav", "key")
    h.voice.refuse()
    h.tick()
    assert "play_clip:refuse_encourage" in h.robot.calls
    assert h.voice.spoken[-1] == REFUSE_ENCOURAGE[language] and h.speaker.said == []
    assert "refuse_encourage" in h.lines.refreshed[0]


@pytest.mark.parametrize("cloud", [True, False])
@pytest.mark.parametrize("text", REFUSALS)
def test_listener_delivers_each_refusal_once_and_never_as_finished(tmp_path, caplog, cloud, text):
    voice, mic, _ = cloud_listener(tmp_path, (lambda segment, language: text) if cloud else None, local_text=text)
    caplog.set_level(logging.INFO, logger="medcare_reachy.bridge.voice")
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: len(done_lines(caplog)) == 1)
        assert voice.take_refusal(0) and not voice.take_refusal(0)
        assert voice.heard_since(0) is None
        speak(voice, mic)
        assert wait_for(lambda: len(done_lines(caplog)) == 2)
        voice.set_active(False)
        voice.set_active(True)
        assert not voice.take_refusal(0)
    finally:
        voice.stop()


def test_done_mode_refusal_echo_is_dropped_across_chinese_scripts(tmp_path, caplog):
    voice, mic, _ = cloud_listener(tmp_path, lambda segment, language: "不吃药")
    caplog.set_level(logging.INFO, logger="medcare_reachy.bridge.voice")
    voice.start()
    try:
        voice.set_active(True)
        voice.note_spoken("不吃藥")
        # Keep the fake segment inside the echo window without waiting for a real speaker.
        voice._released_at = voice.clock() + 2
        voice._listening = lambda: True
        speak(voice, mic)
        assert wait_for(lambda: done_lines(caplog))
        assert not voice.take_refusal(0) and voice.heard_since(0) is None
    finally:
        voice.stop()


@pytest.mark.parametrize("language, echo", [
    ("zh-TW", "没关系，我们慢慢来。这个药对您的身体很重要，我陪您一起吃，好吗？"),
    ("en", REFUSE_ENCOURAGE["en"]),
])
def test_encouragement_is_covered_by_done_mode_echo_guard(tmp_path, language, echo):
    voice, _, _ = cloud_listener(tmp_path, None)
    voice.note_spoken(REFUSE_ENCOURAGE[language])
    voice.release()
    assert voice._is_echo(echo, voice.clock())
