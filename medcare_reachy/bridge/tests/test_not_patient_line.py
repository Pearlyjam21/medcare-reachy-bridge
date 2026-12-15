"""A conservative request to a recognised other person during a medicine search."""
import asyncio
import logging
from pathlib import Path

import pytest

from medcare_reachy.bridge.media import MEDICINE_SCAN_MOVE_SECONDS
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task


def searching(*, reason="manual", handoff=False, language="en", name="Aisha", speaker=False):
    task = make_task([dose(1)] if reason != "checkin" else [], reason=reason)
    task.update(call_name=name, patient_name=None)
    h = Harness(task, voice=True, speaker=speaker, language=language)
    h.to_state("SEARCHING", step=.5 if reason == "checkin" else 0)
    h.slot.handoff = handoff
    for line in ("dose_search", "medicine_invitation", "medicine_not_found", "not_patient"):
        h.lines.files[line] = (Path(line + ".wav"), "cached")
    h.tick()
    return h


def frame(h, seconds=0.5, *, stranger=True, identity="mismatch", **fields):
    h.clock.t += seconds
    h.stream.frame_seq += 1
    h.see(identity_status=identity, frame_seq=h.stream.frame_seq,
          stranger_frame_seq=h.stream.frame_seq if stranger else None, **fields)
    h.tick()


def steady(h, seconds=3, **fields):
    frame(h, 0, **fields)
    for _ in range(round(seconds * 2)):
        frame(h, **fields)


def spoken(h):
    return [text for text in h.voice.spoken if text.startswith(("You're not", "您不是"))]


def test_steady_stranger_says_named_live_line_once_and_logs_once(caplog):
    h = searching()
    with caplog.at_level(logging.INFO):
        steady(h, 6)
    assert spoken(h) == ["You're not Aisha. Please ask Aisha to come in front of me to take the medicine."]
    assert h.robot.calls.count("play_clip:not_patient") == 1
    assert h.lines.fetched.count("not_patient") == 1
    assert [r.message for r in caplog.records if "someone who is not the patient" in r.message] == [
        "slot task-1: someone who is not the patient is in view; 小慈 asks for the patient (1 of 2)"]


def test_flicker_under_three_seconds_says_nothing():
    h = searching()
    for _ in range(3):
        steady(h, 2)
        frame(h, stranger=False, identity="searching")
    assert not spoken(h)


@pytest.mark.parametrize("identity,box", [("verifying", None), ("ambiguous", [0.1, 0.1, 0.3, 0.3]),
                                         ("ambiguous", None), ("searching", None)])
def test_untrusted_identity_never_speaks_even_with_a_stranger_field(identity, box):
    h = searching()
    steady(h, 6, identity=identity, target_box=box)
    assert not spoken(h)


def test_patient_hint_requires_cooldown_then_a_whole_new_streak():
    h = searching()
    steady(h, 2)
    frame(h, stranger=False, identity="verifying")
    steady(h, 5)
    assert not spoken(h)
    frame(h)
    frame(h)
    assert len(spoken(h)) == 1


def test_verified_hint_is_remembered_if_search_still_waits():
    h = searching()
    h.see(identity_status="verified", frame_seq=1)
    asyncio.run(h.slot._check_search_stranger("verified", h.clock.t))
    steady(h, 5)
    assert not spoken(h)


def test_three_seconds_away_rearms_once_but_never_a_third_time():
    h = searching()
    for expected in (1, 2, 2):
        steady(h)
        assert len(spoken(h)) == expected
        steady(h, stranger=False, identity="searching")
    assert h.slot.stranger_count == 2


def test_brief_gap_does_not_rearm():
    h = searching()
    steady(h)
    steady(h, 2, stranger=False, identity="searching")
    steady(h, 4)
    assert len(spoken(h)) == 1


def test_old_server_without_field_never_speaks():
    h = searching()
    for _ in range(12):
        h.clock.t += .5
        h.see(identity_status="mismatch", frame_seq=_ + 1)
        h.tick()
    assert not spoken(h)


@pytest.mark.parametrize("refresh_response", [False, True])
def test_one_recognition_cannot_be_reused_for_three_seconds(refresh_response):
    h = searching()
    frame(h, 0)
    for i in range(8):
        h.clock.t += .5
        if refresh_response:
            h.see(identity_status="mismatch", frame_seq=i + 2, stranger_frame_seq=1)
        h.tick()
    assert not spoken(h)
    steady(h, 2)
    assert not spoken(h)


def test_stale_gap_resets_streak_and_does_not_rearm():
    h = searching()
    steady(h, 2)
    h.tick(2)
    steady(h, 2)
    assert not spoken(h)
    frame(h)
    frame(h)
    assert len(spoken(h)) == 1
    h.tick(4)
    steady(h, 4)
    assert len(spoken(h)) == 1


def test_unavailable_camera_does_not_speak():
    h = searching()
    h.stream.camera.state = "unavailable"
    steady(h, 4)
    assert not spoken(h)


def test_handoff_wait_includes_stranger_cue_without_starting_scan():
    h = searching(handoff=True)
    since = h.slot.since
    steady(h, 4)
    assert len(spoken(h)) == 1
    assert h.slot.handoff and h.slot.since == since
    assert not any(c.startswith("look_around") for c in h.robot.calls)


def test_checkin_retains_generic_twenty_second_wrong_person_behavior():
    h = searching(reason="checkin")
    frame(h, 0)
    frame(h, 21)
    assert not spoken(h)
    assert "waiting_for_patient" in h.clips.played


def test_family_call_never_uses_not_patient_even_if_it_contains_doses():
    h = searching(reason="family_call")
    steady(h, 5)
    assert not spoken(h)


def test_watch_wrong_person_behavior_is_unchanged():
    h = searching()
    async def check():
        await h.slot._check_wrong_person("mismatch")
        h.clock.t += 21
        await h.slot._check_wrong_person("mismatch")
    asyncio.run(check())
    assert "waiting_for_patient" in h.clips.played
    assert not spoken(h)


@pytest.mark.parametrize("language,name,expected", [
    ("zh-TW", "王奶奶", "您不是王奶奶喔。請幫我叫王奶奶到我面前來吃藥。"),
    ("zh-TW", None, "您不是這次要吃藥的人喔。請幫我叫要吃藥的人到我面前來。"),
    ("en", "Aisha", "You're not Aisha. Please ask Aisha to come in front of me to take the medicine."),
    ("en", None, "You're not the person I'm looking for. Please ask them to come in front of me to take their medicine."),
])
def test_search_text_and_synthesis_fallback(language, name, expected):
    h = searching(language=language, name=name, speaker=True)
    del h.lines.files["not_patient"]
    steady(h)
    assert spoken(h) == [expected]
    assert expected in h.speaker.synthesised
    assert h.slot._search_text("not_patient") == expected


def test_scan_and_thirty_second_deadline_match_search_without_strangers():
    searches = [searching(), searching()]
    for h, stranger in zip(searches, (False, True)):
        since = h.slot.since
        steady(h, 29.5, stranger=stranger, identity="mismatch" if stranger else "searching")
        assert h.slot.since == since and not h.slot.done
        assert "in_progress" not in h.statuses()
        frame(h, .5, stranger=stranger)
        assert h.slot.done and h.slot.result == "medicine_patient_absent"
    movements = lambda h: [c for c in h.robot.calls if c.startswith(("look_around", "hold_head"))]
    alone, stranger = movements(searches[0]), movements(searches[1])
    # The same sweep; the head only stood still while the stranger was checked (about 3 s, 0.18.27).
    assert stranger == alone[:len(stranger)] and len(alone) - len(stranger) <= 3
    assert searches[0].statuses() == searches[1].statuses()


def test_waits_for_search_speech_and_invitation_waits_for_stranger_speech():
    h = searching()
    async def scenario():
        dose_done, stranger_done = asyncio.Event(), asyncio.Event()
        started = []
        original = h.slot.run_blocking

        async def blocking(fn, *args):
            result = await original(fn, *args)
            if fn.__name__ == "play":
                line = h.robot.clips_played[-1].stem
                started.append(line)
                if line == "dose_search":
                    await dose_done.wait()
                elif line == "not_patient":
                    await stranger_done.wait()
            return result

        h.slot.run_blocking = blocking
        await h.slot._start_search_speech("dose_search")
        async def advance(seconds=.5):
            h.clock.t += seconds
            h.stream.frame_seq += 1
            h.see(identity_status="mismatch", frame_seq=h.stream.frame_seq,
                  stranger_frame_seq=h.stream.frame_seq)
            await h.slot.tick()
            for _ in range(8):
                await asyncio.sleep(0)
        for _ in range(9):
            await advance()
        assert started == ["dose_search"] and not spoken(h)
        dose_done.set()
        await asyncio.sleep(0)
        await advance()
        assert started == ["dose_search", "not_patient"] and len(spoken(h)) == 1
        stranger_speech = h.slot.search_speech
        # Hold actual not_patient playback across the invitation's 16-second mark.
        await advance(11)
        await advance()
        assert not h.slot.search_called and not stranger_speech.done()
        assert h.slot.search_speech is stranger_speech
        stranger_done.set()
        await asyncio.sleep(0)
        await advance(0)  # the first search tick after playback finishes
        assert h.slot.search_called
        assert started == ["dose_search", "not_patient", "medicine_invitation"]
        await advance()
        assert started.count("medicine_invitation") == 1
        await h.slot._stop_search_speech()
        assert h.slot.search_speech_line is None
    asyncio.run(scenario())


def test_late_fetch_discards_line_when_patient_starts_verifying():
    h = searching()
    async def scenario():
        fetched = asyncio.Event()
        async def fetch(line):
            await fetched.wait()
            return "unchanged"
        h.lines.fetch = fetch
        for i in range(7):
            h.clock.t += .5
            h.see(identity_status="mismatch", frame_seq=i + 1, stranger_frame_seq=i + 1)
            await h.slot.tick()
            await asyncio.sleep(0)
        h.see(identity_status="verifying", frame_seq=8)
        await h.slot.tick()
        fetched.set()
        for _ in range(10):
            await asyncio.sleep(0)
        assert not spoken(h)
        assert "play_clip:not_patient" not in h.robot.calls
        await h.slot._stop_search_speech()
    asyncio.run(scenario())


def test_a_copy_that_takes_longer_than_half_a_second_is_still_said():
    """0.18.26: ferdinan's test of 30 Nov 16:42:53 was silent because the copy's fetch had only 0.5 s."""
    h = searching()
    async def scenario():
        async def fetch(line):
            await asyncio.sleep(.8)
            return "unchanged"
        h.lines.fetch = fetch
        for i in range(8):
            h.clock.t += .5
            h.see(identity_status="mismatch", frame_seq=i + 1, stranger_frame_seq=i + 1)
            await h.slot.tick()
            await asyncio.sleep(0)
        await asyncio.sleep(1.2)
        for _ in range(10):
            await asyncio.sleep(0)
        assert spoken(h) == ["You're not Aisha. Please ask Aisha to come in front of me to take the medicine."]
        assert "play_clip:not_patient" in h.robot.calls
        await h.slot._stop_search_speech()
    asyncio.run(scenario())


def test_line_cache_accepts_new_line():
    from medcare_reachy.bridge.lines import LINE_IDS
    assert LINE_IDS.count("not_patient") == 1


@pytest.mark.parametrize("handoff", [False, True])
def test_slow_stranger_speech_never_holds_scan_or_deadline(handoff):
    h = searching(handoff=handoff)
    since = h.slot.since
    async def scenario():
        started, finished = asyncio.Event(), asyncio.Event()
        original = h.slot._search_say
        async def speech(line, stopped):
            if line != "not_patient":
                return await original(line, stopped)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()
        h.slot._search_say = speech
        for i in range(60):
            h.clock.t = since + i * .5
            h.see(identity_status="mismatch", frame_seq=i + 1, stranger_frame_seq=i + 1)
            await h.slot.tick()
            for _ in range(8):
                await asyncio.sleep(0)
            assert h.slot.since == since and not h.slot.done
            if handoff and i == 16:
                assert finished.is_set()
                assert h.robot.calls.count("play_clip:dose_search") == 1
        assert started.is_set()
        # The handoff fallback still interrupts current speech at eight seconds.
        assert finished.is_set() == handoff
        if handoff:
            assert h.robot.calls.count("play_clip:dose_search") == 1
            assert h.robot.calls.count("play_clip:medicine_invitation") == 1
        assert any(c.startswith("look_around") for c in h.robot.calls)
        # 0.18.26: the sweep goes on for the whole search (the old one stopped after 4 pans)
        assert sum(c.startswith("look_around") for c in h.robot.calls) > 4
        assert "in_progress" not in h.statuses()
        h.clock.t = since + 30
        await h.slot.tick()
        assert finished.is_set()
        assert h.slot.done and h.slot.result == "medicine_patient_absent"
    asyncio.run(scenario())


@pytest.mark.parametrize("line", ["dose_search", "not_patient"])
def test_periodic_searching_clip_keeps_its_original_medicine_behavior(line):
    h = searching()

    async def scenario():
        async def speech(line_id, stopped):
            await asyncio.Event().wait()
        h.slot._search_say = speech
        await h.slot._start_search_speech(line)
        active = h.slot.search_speech
        h.slot.next_search_clip_at = h.clock.monotonic()
        await h.slot.tick()
        assert h.clips.played == ["searching"]
        assert h.slot.search_speech is active and not active.done()
        await h.slot._stop_search_speech()

    asyncio.run(scenario())


def test_stranger_line_survives_the_blocking_medicine_sweep(monkeypatch):
    """30 Nov 2026 (0.18.27): on the robot each sweep step is a 2 s head move that holds up the search loop, so the
    3 s stranger count was reset at every step and the line never played (live tests 18:09 and 22:11). The sweep now
    holds still while a stranger is being checked; here every move costs 2 s of the clock, as on the robot."""
    h = searching()

    def blocking_move(step, search_seconds=None):
        h.robot.calls.append(f"look_around:{step}")
        h.clock.t += MEDICINE_SCAN_MOVE_SECONDS[1]   # the gentlest step: the loop waits for the move
    monkeypatch.setattr(h.robot, "look_around", blocking_move)
    for _ in range(3):   # the stranger steps in 1.5 s into the search (22:30: 2 s), so a move falls inside the 3 s
        frame(h, stranger=False, identity="searching")
    steady(h, 8)
    assert spoken(h) == ["You're not Aisha. Please ask Aisha to come in front of me to take the medicine."]


def test_sweep_resumes_once_the_stranger_line_was_said_or_the_stranger_left():
    h = searching()
    steady(h, 6)
    assert len(spoken(h)) == 1
    moves = sum(c.startswith("look_around") for c in h.robot.calls)
    steady(h, 8)   # the same stranger stays: the line was said, so the search sweeps again
    assert sum(c.startswith("look_around") for c in h.robot.calls) > moves
    h2 = searching()
    steady(h2, 1)
    moves = sum(c.startswith("look_around") for c in h2.robot.calls)
    for _ in range(16):   # the stranger left before 3 s: nothing said, the sweep goes on
        frame(h2, stranger=False, identity="searching")
    assert not spoken(h2)
    assert sum(c.startswith("look_around") for c in h2.robot.calls) > moves
