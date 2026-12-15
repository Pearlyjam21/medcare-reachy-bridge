"""The quick fixes 2 of 19 Oct 2026 (CONTRACT2.md, robot app 0.17.0): 「{name}，您有吃飯了嗎？」 before the prompt of an
after-meal dose at lunch or dinner (item 2), and the line after the camera's intake event by its confidence (item 3);
the quick fixes 3 of the same day (CONTRACT3.md): Reachy listens for the answer, and a "not eaten yet" postpones after-meal doses
with 「{name}，這個藥要吃完飯後再吃喔。等您吃過飯，我再來陪您吃藥。」 and rest when no other doses remain."""

import ast
import logging
from pathlib import Path

import pytest

from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.lines import LINE_IDS
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task

MEAL_CHECK = "您有吃饭了吗？"   # Matcha's words (Simplified), as the other dose-flow lines
MEAL_NOT_YET = "这个药要吃完饭后再吃哦。等您吃过饭，我再来陪您吃药。"
SESSION_LOGGER = "medcare_reachy.bridge.session"


def meal_task(*doses, call_name=None, **kw):
    task = make_task(list(doses) or [after_meal(1)], **kw)
    task["call_name"] = call_name
    return task


def after_meal(intk_id, stats="pending", flag=True):
    return {**dose(intk_id, stats=stats), "after_meal": flag}


def prompted(h):
    return [clip for clip in h.clips.played if clip.startswith("med_prompt")]


def found(h):
    """The search finds the patient: the meal question (if any) is said, then MED_PROMPT."""
    h.find_patient()
    assert h.slot.state == "MED_PROMPT"


# ── (2) the meal question ───────────────────────────────────────────────
@pytest.mark.parametrize("answer", ["kept", "unchanged"])
def test_an_after_meal_dose_is_preceded_by_the_meal_question_fetched_now_then_without_ears_a_3_s_pause(tmp_path,
                                                                                                      answer):
    h = Harness(meal_task(call_name="王小明"), speaker=True)
    h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")
    h.lines.answers["meal_check"] = answer
    found(h)
    assert h.lines.fetched == ["dose_search", "meal_check"]
    assert h.robot.calls.count("play_clip:meal_check") == 1 and MEAL_CHECK not in " ".join(h.speaker.said)
    h.tick()                                  # the dose session starts
    h.see(identity_status="verified")
    h.tick(2.9)
    assert prompted(h) == [] and h.slot.state == "MED_PROMPT"   # no answer is waited for, only the pause
    h.tick(0.1)
    assert prompted(h) == ["med_prompt:10"] and h.slot.state == "WATCHING"


@pytest.mark.parametrize("answer", ["failed", "dropped", RuntimeError("boom")])
@pytest.mark.parametrize("call_name, said", [("王小明", "王小明，" + MEAL_CHECK), (None, MEAL_CHECK),
                                             ("Amy", MEAL_CHECK)])
def test_without_a_fresh_copy_matcha_asks_with_the_chinese_call_name_else_without_a_name(tmp_path, answer,
                                                                                        call_name, said):
    h = Harness(meal_task(call_name=call_name), speaker=True)
    h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")   # an older copy (it may carry an old name)
    h.lines.answers["meal_check"] = answer
    found(h)
    assert h.speaker.said[-1] == said and "play_clip:meal_check" not in h.robot.calls


def test_a_slow_meal_copy_is_not_waited_for(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "MEAL_CHECK_FETCH_SECONDS", 0.05)
    h = Harness(meal_task(), speaker=True)
    h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")
    h.to_state("SEARCHING")
    h.tick()
    h.lines.fetch_seconds = 1.0   # longer than the fetch may take
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and h.speaker.said[-1] == MEAL_CHECK
    assert "play_clip:meal_check" not in h.robot.calls


@pytest.mark.parametrize("doses", [
    [dose(1)],                                         # no after_meal (an older server, or a morning dose)
    [after_meal(1, flag=False)],                       # not after a meal, or not at lunch or dinner
    [after_meal(1, stats="taken"), dose(2)],           # the after-meal dose is no longer to prompt
])
def test_no_after_meal_dose_to_prompt_no_question_and_no_pause(doses):
    h = Harness(meal_task(*doses, call_name="王小明"), speaker=True)
    found(h)
    assert "meal_check" not in h.lines.fetched and not any(MEAL_CHECK in text for text in h.speaker.said)
    h.verify_and_prompt()   # at once: no pause
    assert len(prompted(h)) == 1


def test_any_after_meal_dose_of_the_slot_still_to_prompt_asks_once_before_the_first_prompt():
    h = Harness(meal_task(dose(1), after_meal(2), call_name="王小明"), speaker=True)
    found(h)
    assert h.speaker.said[-1] == "王小明，" + MEAL_CHECK
    h.tick()
    h.see(identity_status="verified")
    h.tick(3.0)
    assert h.slot.state == "WATCHING" and prompted(h) == ["med_prompt:10"]
    h.see(identity_status="verified", recorded={"event_id": "ev1", "status": "taken"})
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.verify_and_prompt()   # the second dose: no question again, no pause
    assert prompted(h) == ["med_prompt:10", "med_prompt:20"]
    assert sum(MEAL_CHECK in text for text in h.speaker.said) == 1


def test_the_meal_question_is_asked_once_per_task_also_after_family_say_not_taken():
    h = Harness(meal_task(), speaker=True)
    found(h)
    h.tick()
    h.see(identity_status="verified")
    h.tick(3.0)
    h.see(identity_status="verified", candidate={"event_id": "ev1", "decision": "uncertain", "confidence": 0.56,
                                                 "frame_seq": 40, "ready": True})
    h.tick()
    assert h.slot.state == "AWAIT_FAMILY"
    h.tick()
    h.app.answer(1, "denied")
    h.tick(3.0)
    assert h.slot.state == "SEARCHING"
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.verify_and_prompt()   # prompted again at once
    assert sum(MEAL_CHECK in text for text in h.speaker.said) == 1 and h.lines.fetched.count("meal_check") == 1


@pytest.mark.parametrize("kept", [False, True])
def test_in_english_only_the_kept_copy_asks(tmp_path, kept):
    """Matcha speaks Mandarin only: in English without a copy nothing is said, and the prompt does not wait."""
    h = Harness(meal_task(call_name="王小明"), speaker=True, language="en")
    if kept:
        h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")
    found(h)
    assert h.speaker.said == [] and ("play_clip:meal_check" in h.robot.calls) == kept
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert (h.slot.state == "MED_PROMPT") == kept   # the pause only after a question was asked


def test_a_matcha_failure_in_the_meal_question_never_ends_the_slot():
    h = Harness(meal_task(call_name="王小明"), speaker=True)
    h.to_state("SEARCHING")
    h.tick()
    h.speaker.error = RuntimeError("the voice did not load")
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and not h.slot.done
    h.speaker.error = None
    h.verify_and_prompt()   # nothing was said: no pause
    assert len(prompted(h)) == 1


def test_without_a_line_cache_matcha_asks():
    h = Harness(meal_task(), speaker=True)
    h.slot.lines = None
    found(h)
    assert h.speaker.said[-1] == MEAL_CHECK


def test_the_wake_refresh_leaves_the_fresh_lines_to_their_own_fetch():
    h = Harness(meal_task(), speaker=True)
    h.to_state("SEARCHING")
    assert h.lines.refreshed == [[line_id for line_id in LINE_IDS
                                  if line_id not in session_module.ON_DEMAND_LINES]]
    h = Harness(make_task([], reason="checkin", checkin=True), voice=True, speaker=True)
    h.to_state("SEARCHING")
    assert h.lines.refreshed == [list(LINE_IDS)]


def test_the_pause_is_the_contracts_three_seconds():
    assert session_module.MEAL_CHECK_PAUSE_SECONDS == 3.0


def meal_watch(*doses):
    """A dose task with the microphone on, in the first WATCHING after the meal question (answered "eaten")."""
    h = asked(*doses)
    h.voice.answers("eaten")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.verify_and_prompt()
    return h


def test_a_late_answer_to_the_meal_question_is_never_the_claim():
    """「好，我吃過飯了」 holds 吃過, a finished word (done_phrase is unchanged): the first watch after the meal question
    turns the listener on only MEAL_CLAIM_HOLD_SECONDS after it began, so the answer is neither thanked nor filed for
    family, and never goes to the cloud speech-to-text. The camera watches meanwhile. The hold stays after the
    answer's window (CONTRACT3)."""
    h = meal_watch()
    assert not h.voice.active
    h.tick(session_module.MEAL_CLAIM_HOLD_SECONDS - 0.1)
    assert not h.voice.active and h.app.named("confirmation") == [] and "thanks" not in h.clips.played
    h.tick(0.1)
    assert h.voice.active   # from then on the claim is heard as before
    h.voice.say("吃完")
    h.tick(0.2)
    assert h.clips.played[-1] == "thanks"


def test_only_the_first_watch_after_the_meal_question_waits():
    h = meal_watch(after_meal(1), dose(2))
    assert not h.voice.active
    h.see(identity_status="verified", recorded={"event_id": "ev1", "status": "taken"})
    h.tick()
    h.verify_and_prompt()   # the second dose
    assert h.voice.active


def test_without_the_meal_question_the_watch_listens_at_once():
    h = Harness(meal_task(dose(1), microphone=True), voice=True, speaker=True)
    found(h)
    h.verify_and_prompt()
    assert h.voice.active


# ── (CONTRACT3) the answer to the meal question ─────────────────────────
def asked(*doses, call_name="王小明", language="zh-TW", **kw):
    """A dose task with the microphone on: the patient found, the meal question said, the answer's window open."""
    h = Harness(meal_task(*doses, call_name=call_name, microphone=True, **kw), voice=True, speaker=True,
                language=language)
    h.find_patient()
    assert h.slot.state == "MEAL_ANSWER" and h.voice.active and h.voice.mode == "meal"
    return h


def meal_lines(caplog):
    """The one line per answer, without the slot's prefix."""
    return [record.getMessage().split(": ", 1)[1] for record in caplog.records
            if record.name == SESSION_LOGGER and "meal answer:" in record.getMessage()]


def dose_sessions(h):
    return [call for call in h.app.named("monitor_start") if call[1] == "dose"]


def test_after_the_meal_question_reachy_listens_for_the_answer_instead_of_the_pause():
    h = asked()
    assert h.speaker.said[-1] == "王小明，" + MEAL_CHECK and h.voice.modes == ["meal"]
    h.tick(7.5)
    assert h.slot.state == "MEAL_ANSWER" and h.voice.active and prompted(h) == [] and dose_sessions(h) == []


ONSET = session_module.MEAL_ONSET_SECONDS   # the voice detector's and the microphone's delay before speech shows


def test_no_speech_within_8_s_goes_on_to_the_prompt_at_once(caplog):
    """Speech that begins within 8 s is reported up to MEAL_ONSET_SECONDS later: the window waits that long too."""
    caplog.set_level(logging.INFO, logger=SESSION_LOGGER)
    h = asked()
    h.tick(8.0)
    assert h.slot.state == "MEAL_ANSWER"
    h.tick(ONSET + 0.01)
    assert h.slot.state == "MED_PROMPT" and not h.voice.active
    assert meal_lines(caplog) == [f"meal answer: none, no speech, {round((8.01 + ONSET) * 1000)} ms"]
    h.verify_and_prompt()   # no 3 s pause after the window
    assert prompted(h) == ["med_prompt:10"] and "meal_not_yet" not in h.lines.fetched


def test_the_window_counts_from_when_the_listener_began_to_listen():
    """The listener listens again only after the question's tail (voice.listening_since): the 8 s count from then."""
    h = asked()
    h.voice.listen_from = h.clock.t + 0.35
    h.tick(8.01 + ONSET)
    assert h.slot.state == "MEAL_ANSWER"
    h.tick(0.35)
    assert h.slot.state == "MED_PROMPT"


@pytest.mark.parametrize("kept", [False, True])
def test_the_listener_is_told_the_questions_words_for_its_echo_guard(tmp_path, kept):
    h = Harness(meal_task(call_name="王小明", microphone=True), voice=True, speaker=True)
    if kept:
        h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")
    h.find_patient()
    assert h.slot.state == "MEAL_ANSWER" and ("play_clip:meal_check" in h.robot.calls) == kept
    assert h.voice.spoken[-1] == "王小明，" + MEAL_CHECK


@pytest.mark.parametrize("answer, source, line", [("eaten", "cloud", "eaten, cloud"),
                                                  ("eaten", "local", "eaten, local"),
                                                  (None, "cloud", "none, cloud"), (None, "local", "none, local")])
def test_eaten_or_no_answer_goes_on_to_the_prompt_at_once(caplog, answer, source, line):
    caplog.set_level(logging.INFO, logger=SESSION_LOGGER)
    h = asked()
    h.tick(2.0)
    h.voice.answers(answer, source)
    h.tick(0.5)
    assert h.slot.state == "MED_PROMPT" and not h.voice.active
    assert meal_lines(caplog) == [f"meal answer: {line}, 2500 ms"]
    h.verify_and_prompt()
    assert prompted(h) == ["med_prompt:10"] and h.app.named("confirmation") == []
    assert "meal_not_yet" not in h.lines.fetched and MEAL_NOT_YET not in " ".join(h.speaker.said)


def test_an_answer_begun_within_8_s_is_waited_for_until_it_is_decoded(caplog):
    caplog.set_level(logging.INFO, logger=SESSION_LOGGER)
    h = asked()
    h.tick(7.5)
    h.voice.begins()   # the patient starts to speak just in time
    h.tick(0.5)
    h.tick(4.0)
    assert h.slot.state == "MEAL_ANSWER"   # their words are being decoded
    h.voice.answers("not_eaten")
    h.tick(0.5)
    assert h.slot.state == "WIND_DOWN"
    assert meal_lines(caplog) == ["meal answer: not_eaten, cloud, 12500 ms"]


def test_an_answer_never_decoded_ends_the_window_at_its_limit(caplog):
    caplog.set_level(logging.INFO, logger=SESSION_LOGGER)
    h = asked()
    h.tick(1.0)
    h.voice.begins()
    h.tick(session_module.MEAL_ANSWER_LIMIT_SECONDS - 1.5)
    assert h.slot.state == "MEAL_ANSWER"
    h.tick(0.5)
    assert h.slot.state == "MED_PROMPT" and not h.voice.active
    limit_ms = round(session_module.MEAL_ANSWER_LIMIT_SECONDS * 1000)
    assert meal_lines(caplog) == [f"meal answer: none, no speech, {limit_ms} ms"]
    h.verify_and_prompt()
    assert prompted(h) == ["med_prompt:10"]


@pytest.mark.parametrize("answer", ["kept", "unchanged"])
def test_not_eaten_says_the_fresh_copy_files_nothing_and_rests_without_a_check_in(tmp_path, answer):
    h = asked(after_meal(1), after_meal(2), after_meal(3, stats="taken"), checkin=True)   # a check-in would be allowed
    h.lines.files["meal_not_yet"] = (tmp_path / "meal_not_yet.wav", "k1")
    h.lines.files["wind_down"] = (tmp_path / "wind_down.wav", "k1")
    h.lines.answers["meal_not_yet"] = answer
    h.voice.answers("not_eaten")
    h.tick()
    assert h.lines.fetched == ["dose_search", "meal_check", "meal_not_yet"]
    assert h.robot.calls.count("play_clip:meal_not_yet") == 1 and MEAL_NOT_YET not in " ".join(h.speaker.said)
    assert h.slot.state == "WIND_DOWN" and not h.voice.active
    h.tick()
    assert h.slot.done and h.slot.result == "completed" and h.robot.calls[-1] == "sleep"
    outcomes = {"1": "meal_not_eaten", "2": "meal_not_eaten", "3": "already_resolved"}
    assert h.app.named("task_status")[-1] == ("task_status", "completed", {"outcomes": outcomes})
    # nothing filed, nothing recorded: no dose session, no prompt, no request to family, no event, no check-in
    assert dose_sessions(h) == [] and prompted(h) == [] and "say_when_done" not in h.clips.played
    assert h.app.named("confirmation") == [] and h.app.named("task_event") == []
    assert h.app.named("conversation_start") == [] and "checkin" not in h.slot.outcomes
    assert [h.app.dose(intk_id)["intake_stats"] for intk_id in (1, 2, 3)] == ["pending", "pending", "taken"]
    # WIND_DOWN without its line: Reachy has just said why it stops
    assert "wind_down" not in h.clips.played and "play_clip:wind_down" not in h.robot.calls


@pytest.mark.parametrize("answer", ["failed", "dropped", RuntimeError("boom")])
@pytest.mark.parametrize("call_name, said", [("王小明", "王小明，" + MEAL_NOT_YET), (None, MEAL_NOT_YET),
                                             ("Amy", MEAL_NOT_YET)])
def test_without_a_fresh_copy_matcha_says_it_with_the_chinese_call_name_else_without(tmp_path, answer, call_name,
                                                                                   said):
    h = asked(call_name=call_name)
    h.lines.files["meal_not_yet"] = (tmp_path / "meal_not_yet.wav", "k1")   # an older copy (it may carry an old name)
    h.lines.answers["meal_not_yet"] = answer
    h.voice.answers("not_eaten")
    h.tick()
    assert h.speaker.said[-1] == said and "play_clip:meal_not_yet" not in h.robot.calls
    h.tick()
    assert h.slot.result == "completed" and h.slot.outcomes == {1: "meal_not_eaten"}


def test_a_slow_copy_of_meal_not_yet_is_not_waited_for(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "MEAL_CHECK_FETCH_SECONDS", 0.05)
    h = asked()
    h.lines.files["meal_not_yet"] = (tmp_path / "meal_not_yet.wav", "k1")
    h.lines.fetch_seconds = 1.0   # longer than the fetch may take
    h.voice.answers("not_eaten")
    h.tick()
    assert h.speaker.said[-1] == "王小明，" + MEAL_NOT_YET and "play_clip:meal_not_yet" not in h.robot.calls


@pytest.mark.parametrize("kept", [False, True])
def test_in_english_only_the_kept_copy_says_it(tmp_path, kept):
    """Matcha speaks Mandarin only: in English without a copy meal_not_yet is not said, and Reachy rests all the same,
    with the wind-down line (the review of 20 Oct 2026: it went to sleep silently after the patient's "not yet")."""
    h = Harness(meal_task(call_name="王小明", microphone=True), voice=True, speaker=True, language="en")
    h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")   # the question is asked in English
    if kept:
        h.lines.files["meal_not_yet"] = (tmp_path / "meal_not_yet.wav", "k1")
    h.find_patient()
    assert h.slot.state == "MEAL_ANSWER"
    h.voice.answers("not_eaten")
    h.tick()
    assert h.speaker.said == [] and ("play_clip:meal_not_yet" in h.robot.calls) == kept
    h.tick()
    assert h.slot.result == "completed" and h.slot.outcomes == {1: "meal_not_eaten"}
    assert ("wind_down" in h.clips.played) == (not kept)


@pytest.mark.parametrize("why", ["matcha failed", "no voice"])
def test_meal_not_yet_not_said_gives_the_wind_down_line_and_a_warning(tmp_path, caplog, why):
    caplog.set_level(logging.WARNING, logger=SESSION_LOGGER)
    h = Harness(meal_task(call_name="王小明", microphone=True), voice=True, speaker=why == "matcha failed")
    h.lines.files["meal_check"] = (tmp_path / "meal_check.wav", "k1")   # the question from its kept copy
    h.find_patient()
    assert h.slot.state == "MEAL_ANSWER"
    if why == "matcha failed":
        h.speaker.error = RuntimeError("the voice did not load")
    h.voice.answers("not_eaten")
    h.tick()
    h.tick()
    assert h.slot.result == "completed" and h.slot.outcomes == {1: "meal_not_eaten"}
    assert h.clips.played[-1] == "wind_down" and h.robot.calls[-1] == "sleep"
    assert any("meal_not_yet line was not said" in record.getMessage() for record in caplog.records
               if record.levelno == logging.WARNING)


def test_a_matcha_failure_in_meal_not_yet_never_keeps_reachy_awake():
    h = asked()
    h.speaker.error = RuntimeError("the voice did not load")
    h.voice.answers("not_eaten")
    h.tick()
    h.tick()
    assert h.slot.result == "completed" and h.slot.outcomes == {1: "meal_not_eaten"} and prompted(h) == []


@pytest.mark.parametrize("abort", [True, False])
def test_a_stop_during_the_window_ends_it_at_once(abort):
    h = asked()
    h.tick(1.0)
    h.voice.begins()
    h.slot.stop("stop_all", abort=abort)
    h.tick()   # no time passes
    assert h.slot.done and not h.voice.active and prompted(h) == [] and h.app.named("confirmation") == []
    assert (h.statuses()[-1] == "aborted") == abort and "meal_not_yet" not in h.lines.fetched


def test_microphone_consent_withdrawn_during_the_window_ends_it_without_an_answer(caplog):
    caplog.set_level(logging.INFO, logger=SESSION_LOGGER)
    h = asked()
    h.tick(1.0)
    h.voice.answers("not_eaten")
    h.slot.task["microphone"] = False   # the heartbeat: what was heard is no longer Reachy's to use
    h.tick()
    assert h.slot.state == "MED_PROMPT" and not h.voice.active
    assert meal_lines(caplog) == ["meal answer: none, no speech, 1000 ms"]


@pytest.mark.parametrize("why", ["no microphone consent", "no listener", "listener unavailable"])
def test_without_ears_there_is_no_window_and_the_3_s_pause_stays(why):
    h = Harness(meal_task(microphone=why != "no microphone consent"), voice=why != "no listener", speaker=True)
    if why == "listener unavailable":
        h.voice.available = False   # the speech models are missing on the robot
    found(h)
    assert h.voice is None or h.voice.modes == []
    h.tick()
    h.see(identity_status="verified")
    h.tick(2.5)
    assert prompted(h) == []
    h.tick(0.5)
    assert prompted(h) == ["med_prompt:10"]


@pytest.mark.parametrize("answer", ["not_eaten", "eaten"])
def test_hand_to_mouth_moments_while_the_patient_answers_are_no_news_for_family(answer):
    """The search's camera session stays on while the patient answers (MEAL_ANSWER) and while Reachy says
    meal_not_yet: a cough or a hand wiping the mouth then, or reported later for a frame of that time, is never
    sent on (the server would tell family about another hand-to-mouth movement, and on "not eaten yet" nothing was
    recorded at all)."""
    h = asked()
    say = h.speaker.say
    early = {"event_id": "e1", "decision": "uncertain", "confidence": 0.3, "frame_seq": 40}
    during = {"event_id": "e2", "decision": "uncertain", "confidence": 0.4, "frame_seq": 41}

    def during_the_line(text, stats=None, on_audio=None):
        h.stream.frame_seq = 42                                   # frames streamed while Reachy says meal_not_yet
        h.see(identity_status="verified", extra_events=[early, during])
        return say(text, stats, on_audio)

    h.speaker.say = during_the_line
    h.stream.frame_seq = 40
    h.see(identity_status="verified", extra_events=[early])     # while the patient answers
    h.tick(1.0)
    h.voice.answers(answer)
    h.tick()
    assert h.slot.state == ("WIND_DOWN" if answer == "not_eaten" else "MED_PROMPT")
    late = {"event_id": "e3", "decision": "uncertain", "confidence": 0.5, "frame_seq": h.stream.frame_seq}
    said = [during] if answer == "not_eaten" else []
    h.see(identity_status="verified", extra_events=[early, *said, late])   # reported later, for a frame of then
    h.tick()
    assert h.app.named("extra_event") == []
    if answer == "eaten":   # a moment after the window (the prompt) is news as before
        after = {"event_id": "e4", "decision": "uncertain", "confidence": 0.6, "frame_seq": 41}
        h.see(identity_status="verified", extra_events=[early, late, after])
        h.tick()
        assert h.app.named("extra_event") == [("extra_event", "e4", "uncertain", 0.6)]


def test_the_windows_values_are_the_contracts():
    assert session_module.MEAL_ANSWER_SECONDS == 8.0 and session_module.MEAL_CLAIM_HOLD_SECONDS == 10.0
    assert "meal_not_yet" in LINE_IDS


# ── (3) the line after the camera's intake event, by its confidence ─────
INTAKE_LOW = "我没办法确认您有没有吃药，我请家人确认一下。"
INTAKE_MID = "好，有看到了，我通知家人一下。"
INTAKE_HIGH = "太棒了！您把药吃了，身体会越来越好的！"
MATCHA = {"intake_low": INTAKE_LOW, "intake_mid": INTAKE_MID, "intake_high": INTAKE_HIGH}
MISSING = object()


def candidate(confidence):
    found = {"event_id": "ev1", "decision": "uncertain", "frame_seq": 40, "ready": True}
    return found if confidence is MISSING else {**found, "confidence": confidence}


def watched(**kw):
    """A dose task in WATCHING: the patient found, the dose prompted."""
    h = Harness(make_task([dose(1)], microphone=True), **kw)
    h.find_patient()
    h.verify_and_prompt()
    return h


def filed(h, confidence):
    h.see(identity_status="verified", candidate=candidate(confidence))
    h.tick()
    assert h.app.named("confirmation")[0][2] == "uncertain_detection"


@pytest.mark.parametrize("confidence, line", [
    (MISSING, "intake_low"), (None, "intake_low"), ("0.9", "intake_low"), (True, "intake_low"),
    (float("nan"), "intake_low"), (0.0, "intake_low"), (0.31, "intake_low"), (0.40, "intake_low"),
    (0.404, "intake_low"),                                        # 40%
    (0.406, "intake_mid"), (0.41, "intake_mid"), (0.48, "intake_mid"), (0.56, "intake_mid"), (0.69, "intake_mid"),
    (0.694, "intake_mid"),                                        # 69%
    (0.696, "intake_high"), (0.70, "intake_high"), (0.82, "intake_high"), (1.0, "intake_high"),
    (-0.2, "intake_low"), (1.7, "intake_high"),                   # outside 0..1: clipped, as family's percentage
])
def test_the_line_after_a_camera_candidate_follows_its_rounded_percentage(tmp_path, confidence, line):
    h = watched()
    for line_id in MATCHA:
        h.lines.files[line_id] = (tmp_path / f"{line_id}.wav", "k1")
    filed(h, confidence)
    said = [call for call in h.robot.calls if call.startswith("play_clip:intake_")]
    assert said == [f"play_clip:{line}"] and "confirm_with_caregiver" not in h.clips.played
    assert h.slot.outcomes[1] == "needs_confirm" and h.slot.state == "AWAIT_FAMILY"   # what follows is unchanged


@pytest.mark.parametrize("confidence, line", [(0.31, "intake_low"), (0.56, "intake_mid"), (0.82, "intake_high")])
def test_without_a_kept_copy_matcha_says_the_same_words(confidence, line):
    h = watched(speaker=True)
    filed(h, confidence)
    assert h.speaker.said == [MATCHA[line]] and "confirm_with_caregiver" not in h.clips.played


@pytest.mark.parametrize("success2", [True, False])
def test_a_high_confidence_cheers_first_as_for_familys_taken(tmp_path, success2):
    h = watched()
    if success2:
        h.robot.emotions["success2"] = "Celebrates a success."
    h.lines.files["intake_high"] = (tmp_path / "intake_high.wav", "k1")
    filed(h, 0.82)
    calls = h.robot.calls
    assert "goto:-32,32" in calls and "goto:24,-24" in calls       # the applause: antennas and head
    assert h.robot.danced == (["success2"] if success2 else [])
    assert calls.index("goto:-32,32") < calls.index("play_clip:intake_high")


@pytest.mark.parametrize("confidence", [0.31, 0.56])
def test_lower_confidences_never_cheer(tmp_path, confidence):
    h = watched()
    filed(h, confidence)
    assert "goto:-32,32" not in h.robot.calls and h.robot.danced == []


def test_a_patient_claim_with_no_camera_event_says_intake_low():
    h = watched(voice=True, speaker=True)
    h.tick(1)
    h.voice.say("吃完")
    h.tick(0.2)
    assert h.clips.played[-1] == "thanks"   # 「謝謝您！」 at once, as before
    h.tick(3.0)
    assert h.app.named("confirmation")[0][2] == "patient_claim"
    assert h.speaker.said == [INTAKE_LOW] and h.slot.state == "AWAIT_FAMILY"
    assert "goto:-32,32" not in h.robot.calls


def test_a_dose_the_camera_recorded_keeps_its_thanks(tmp_path):
    h = watched(speaker=True)
    for line_id in MATCHA:
        h.lines.files[line_id] = (tmp_path / f"{line_id}.wav", "k1")
    h.see(identity_status="verified", recorded={"event_id": "ev1", "status": "taken"})
    h.tick()
    assert h.clips.played[-2:] == ["med_prompt:10", "thanks"] and h.speaker.said == []
    assert not any(call.startswith("play_clip:intake_") for call in h.robot.calls)


@pytest.mark.parametrize("why", ["english", "no voice", "matcha fails"])
@pytest.mark.parametrize("confidence, last", [(0.31, "confirm_with_caregiver"), (0.56, "thanks"), (0.82, "thanks")])
def test_without_the_copy_or_matcha_only_intake_low_falls_back_to_the_caregiver_clip(why, confidence, last):
    """The last resort: for intake_low the manifest's confirm_with_caregiver (its own kept copy first), as before the
    change; for intake_mid and intake_high 「謝謝您！」, never "I can't be sure you took it" after a cheer. Matcha speaks
    Mandarin only."""
    h = watched(speaker=why != "no voice", language="en" if why == "english" else "zh-TW")
    if why == "matcha fails":
        h.speaker.error = RuntimeError("the voice did not load")
    filed(h, confidence)
    assert h.clips.played[-1] == last and not h.slot.done
    assert ("confirm_with_caregiver" in h.clips.played) == (confidence == 0.31)
    assert h.slot.state == "AWAIT_FAMILY" and h.slot.outcomes[1] == "needs_confirm"


def test_a_claim_already_thanked_is_not_thanked_again_after_the_cheer():
    h = watched(voice=True, language="en")
    h.tick(1)
    h.voice.say("done")
    h.tick(0.2)
    assert h.clips.played[-1] == "thanks"
    filed(h, 0.82)   # the camera's event came within the claim's grace
    assert h.clips.played.count("thanks") == 1 and "confirm_with_caregiver" not in h.clips.played


def test_the_cheer_holds_the_listener():
    """intake_high's cheer runs while the dose is still WATCHING: the listener is held for all of it (the applause
    and the move), so nothing said meanwhile goes to the cloud speech-to-text for a dose already filed."""
    h = watched(voice=True)
    h.robot.emotions["success2"] = "Celebrates a success."
    held = []
    goto, play_move = h.robot.goto, h.robot.play_move
    h.robot.goto = lambda *args, **kwargs: held.append(h.voice.holds) or goto(*args, **kwargs)
    h.robot.play_move = lambda *args, **kwargs: held.append(h.voice.holds) or play_move(*args, **kwargs)
    filed(h, 0.82)
    assert h.robot.danced == ["success2"] and len(held) > 1
    assert all(holds > 0 for holds in held) and h.voice.holds == 0


def test_a_stop_during_the_cheer_says_no_line():
    h = watched(speaker=True)
    real = h.robot.goto

    def goto(*args, **kwargs):
        h.slot.stop("stop_all")
        return real(*args, **kwargs)

    h.robot.goto = goto
    filed(h, 0.82)
    assert h.speaker.said == [] and "confirm_with_caregiver" not in h.clips.played


def test_the_intake_lines_are_kept_in_the_live_voice():
    assert {"intake_low", "intake_mid", "intake_high"} <= set(LINE_IDS)


@pytest.mark.parametrize("other", [dose(2), after_meal(2, flag=False)])
@pytest.mark.parametrize("meal_first", [True, False])
def test_not_eaten_postpones_only_after_meal_doses_and_finishes_the_other_dose(other, meal_first):
    doses = [after_meal(1), other] if meal_first else [other, after_meal(1)]
    h = asked(*doses)
    h.voice.answers("not_eaten")
    h.tick()
    assert h.slot.state == "MED_PROMPT" and not h.slot.meal_not_yet_said
    assert h.slot.meal_postponed == {1} and h.slot.outcomes == {1: "meal_not_eaten"}
    assert h.speaker.said[-1].endswith(MEAL_NOT_YET)
    h.verify_and_prompt()
    assert prompted(h) == ["med_prompt:20"] and h.slot.state == "WATCHING"
    h.see(identity_status="verified", recorded={"event_id": "ev1", "status": "taken"})
    h.tick()
    h.to_state("WIND_DOWN")
    h.tick()
    assert h.slot.done and not h.slot.meal_not_yet_said
    assert prompted(h) == ["med_prompt:20"] and len(dose_sessions(h)) == 1
    assert "wind_down" in h.clips.played
    assert h.app.named("task_status")[-1] == (
        "task_status", "completed", {"outcomes": {"1": "meal_not_eaten", "2": "recorded"}})
    assert h.app.dose(1)["intake_stats"] == "pending"


def test_after_meal_is_read_in_exactly_one_place_in_the_robot_app():
    root = Path(session_module.__file__).resolve().parents[1]
    reads = []
    for path in root.rglob("*.py"):
        if "tests" in path.relative_to(root).parts or path.name.startswith("test_"):
            continue
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            key = None
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                key = node.slice
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "get" and node.args):
                key = node.args[0]
            if isinstance(key, ast.Constant) and key.value == "after_meal":
                reads.append((str(path.relative_to(root)), node.lineno))
    assert len(reads) == 1, reads
