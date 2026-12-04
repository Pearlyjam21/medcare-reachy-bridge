"""A family retry watches before either spoken instruction and throughout the gap."""

import pytest

from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_session_intake import waiting


def retry_ready():
    h = waiting(speaker=True)
    h.app.answer(1, "denied")
    h.tick(3)
    assert h.speaker.said == [], "the family line must wait for the dose detector"
    h.tick()
    h.see(identity_status="verified")
    h.tick()
    h.tick()  # attach the dose detector
    return h


def begin_intro(h):
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.monitor_key == ("dose", 1)
    assert len(h.speaker.said) == 1
    assert h.slot.state == "MED_PROMPT"


def test_detector_starts_before_intro_and_full_two_second_gap():
    h = retry_ready()
    before = len(h.clips.prompt_positions)
    begin_intro(h)
    h.tick(1.99)
    assert len(h.clips.prompt_positions) == before
    h.tick(0.01)
    assert len(h.clips.prompt_positions) == before + 1
    assert h.slot.state == "WATCHING"


@pytest.mark.parametrize("result", [
    {"recorded": {"status": "taken", "event_id": "retry"}},
    {"candidate": {"event_id": "retry", "ready": True, "confidence": 0.6,
                   "decision": "uncertain", "frame_seq": 40}},
])
def test_intake_in_gap_skips_prompt_and_handles_detector_result(result):
    h = retry_ready()
    begin_intro(h)
    before = len(h.clips.prompt_positions)
    h.see(identity_status="verified", **result)
    h.tick(1)
    assert len(h.clips.prompt_positions) == before
    assert h.slot.state != "MED_PROMPT"
    assert h.slot.outcomes[1] == ("recorded" if "recorded" in result else "needs_confirm")
    if "recorded" in result:
        assert len(h.speaker.said) == 2   # the existing "you took your medicine" acknowledgement
    else:
        assert len(h.app.named("confirmation")) == 2


def test_unfinished_detection_holds_prompt_past_gap_until_resolved():
    h = retry_ready()
    begin_intro(h)
    before = len(h.clips.prompt_positions)
    h.see(identity_status="verified", candidate={"event_id": "retry", "ready": False})
    h.tick(2.5)
    assert len(h.clips.prompt_positions) == before
    h.see(identity_status="verified", recorded={"status": "taken", "event_id": "retry"})
    h.tick()
    assert h.slot.outcomes[1] == "recorded"
    assert len(h.clips.prompt_positions) == before


def test_result_during_clip_fetch_also_suppresses_the_prompt():
    h = Harness(make_task([dose(1)]))
    h.find_patient()
    h.tick()
    h.see(identity_status="verified")

    async def fetched(*_):
        h.see(identity_status="verified", recorded={"status": "taken", "event_id": "early"})

    h.slot._fetch_med_clip = fetched
    h.tick()
    assert h.clips.prompt_positions == []
    assert h.slot.outcomes[1] == "recorded"


def test_intake_during_intro_is_acknowledged_without_waiting_for_gap():
    h = retry_ready()
    before = len(h.clips.prompt_positions)
    original = h.slot._family_line

    async def intro(*args):
        await original(*args)
        h.see(identity_status="verified", recorded={"status": "taken", "event_id": "intro"})

    h.slot._family_line = intro
    begin_intro(h)
    h.tick()   # no time passes: don't wait for the prompt's two-second deadline
    assert h.slot.outcomes[1] == "recorded"
    assert len(h.clips.prompt_positions) == before


def test_family_intro_is_silent_until_the_dose_session_verifies_the_patient():
    h = retry_ready()
    h.see(identity_status="unknown")
    h.tick(1)
    assert h.speaker.said == []
