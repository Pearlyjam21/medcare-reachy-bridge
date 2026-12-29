"""A dose task's camera does little on the robot but capture and stream (robot app 0.18.3; asked in the 16 Nov 2026
task: "during pill intake run nothing on the robot so it can focus on getting 30 fps, and process it on the laptop"):
session.DOSE_FOCUS drives runner.MonitorStream.focus and LineCache.hold. The watch still scores the face on the robot
for the dose's emotion summary (test_runner_emotion)."""

from medcare_reachy.bridge.session import DOSE_FOCUS
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_session import RECORDED


def test_the_dose_states_and_their_focus():
    assert DOSE_FOCUS == {"SEARCHING": "search", "MEAL_ANSWER": "search", "DOSE_ANSWER": "search",
                          "MED_PROMPT": "intake", "WATCHING": "intake"}


def test_a_dose_task_searches_lean_takes_the_intake_at_the_cameras_rate_and_ends_unfocused():
    h = Harness(make_task([dose(1), dose(2)]))
    h.to_state("SEARCHING")
    assert h.stream.focused == "search" and h.lines.held is False      # the wake's refresh may run while searching
    h.find_patient()
    assert h.slot.state == "MED_PROMPT" and h.stream.focused == "intake" and h.lines.held is True
    h.verify_and_prompt()
    assert h.slot.state == "WATCHING" and h.stream.focused == "intake" and h.lines.held is True
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    assert h.slot.state == "MED_PROMPT" and h.stream.focused == "intake"   # the next dose
    h.verify_and_prompt()
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    assert h.slot.state == "WIND_DOWN" and h.stream.focused is None and h.lines.held is False
    h.tick()
    assert h.slot.done and h.stream.focused is None and h.lines.held is False
    assert h.lines.holds[-1] is False and h.stream.focuses[-1] is None


def test_a_slot_that_ends_mid_watch_leaves_no_focus_for_the_next_task():
    h = Harness(make_task([dose(1)]))
    h.find_patient()
    h.verify_and_prompt()
    assert h.stream.focused == "intake" and h.lines.held is True
    h.slot.stop("stop_all")
    h.tick()
    assert h.slot.done and h.stream.focused is None and h.lines.held is False


def test_a_check_in_task_is_never_focused():
    h = Harness(make_task([], reason="checkin", checkin=True), voice=True, speaker=True)
    h.to_state("SEARCHING")
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "CHECKIN"
    assert set(h.stream.focuses) == {None} and h.lines.held is False


def test_without_a_line_cache_the_focus_still_follows_the_dose():
    h = Harness(make_task([dose(1)]))
    h.slot.lines = None
    h.find_patient()
    assert h.slot.state == "MED_PROMPT" and h.stream.focused == "intake"
