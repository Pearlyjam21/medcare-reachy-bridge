"""Too many people in view during a medicine search (19 Dec 2026): the server says so (crowd_frame_seq), 小慈 asks the
others to step back, under the very limits of the not-the-patient line, and goes on searching."""
import asyncio
import logging
from pathlib import Path

import pytest

from medcare_reachy.bridge import session
from medcare_reachy.bridge.lines import LINE_IDS
from medcare_reachy.bridge.tests import test_not_patient_line as one_stranger

ASKED = "Excuse me, there are too many people and I can't see Aisha clearly. Everyone else, please step back a little. " \
        "Aisha, please come in front of me to take your medicine."


def searching(**options):
    h = one_stranger.searching(**options)
    h.lines.files["too_many_people"] = (Path("too_many_people.wav"), "cached")
    return h


def frame(h, seconds=.5, *, crowd=True, stranger=False, identity="mismatch", **fields):
    seq = h.stream.frame_seq + 1
    one_stranger.frame(h, seconds, stranger=stranger, identity=identity,
                       crowd_frame_seq=seq if crowd else None, **fields)


def steady(h, seconds=3, **fields):
    frame(h, 0, **fields)
    for _ in range(round(seconds * 2)):
        frame(h, **fields)


def asked(h):
    return h.robot.calls.count("play_clip:too_many_people")


def test_a_crowd_is_asked_to_step_back_once_after_three_seconds_and_the_search_goes_on(caplog):
    h = searching()
    with caplog.at_level(logging.INFO):
        steady(h, 2.5)
        assert asked(h) == 0
        frame(h)
        assert asked(h) == 1
        moves = sum(c.startswith("look_around") for c in h.robot.calls)
        steady(h, 10)
    assert asked(h) == 1 and "play_clip:not_patient" not in h.robot.calls
    # The microphone knows the words as 小慈's own, so their echo is never taken for somebody's speech.
    assert h.voice.spoken.count(ASKED) == 1
    assert sum(c.startswith("look_around") for c in h.robot.calls) > moves and not h.slot.done
    assert [r.message for r in caplog.records if "step back" in r.message] == [
        "slot task-1: too many people in view; 小慈 asks the others to step back (1 of 2)"]


def test_the_crowd_line_and_the_not_patient_line_share_two_lines_a_search():
    h = searching()
    for expected, fields in (((1, 0), {}), ((1, 1), {"crowd": False, "stranger": True}), ((1, 1), {}),
                             ((1, 1), {"crowd": False, "stranger": True})):
        steady(h, **fields)
        assert (asked(h), h.robot.calls.count("play_clip:not_patient")) == expected
        steady(h, crowd=False, identity="searching")   # 3 s with nobody there: the next streak may speak
    assert h.slot.stranger_count == session.STRANGER_MAX_LINES == 2


def test_people_coming_and_going_still_count_and_the_last_look_picks_the_line():
    """A face at the edge of the size limit comes and goes: one streak, and the line of the moment it is said."""
    for last, line in (({}, "too_many_people"), ({"crowd": False, "stranger": True}, "not_patient")):
        h = searching()
        frame(h, 0)
        for i in range(5):
            frame(h, **({} if i % 2 else {"crowd": False, "stranger": True}))
        frame(h, **last)
        assert [c for c in h.robot.calls if c in ("play_clip:too_many_people", "play_clip:not_patient")] == [
            f"play_clip:{line}"]


@pytest.mark.parametrize("identity,box", [("verified", [.1, .1, .3, .3]), ("verifying", None), ("searching", None),
                                         ("ambiguous", None), ("mismatch", [.1, .1, .3, .3])])
def test_never_said_to_a_patient_who_is_found_or_being_checked(identity, box):
    h = searching()
    h.see(identity_status=identity, frame_seq=1, crowd_frame_seq=1, target_box=box)

    async def checks():
        for i in range(12):
            h.clock.t += .5
            h.see(identity_status=identity, frame_seq=i + 2, crowd_frame_seq=i + 2, target_box=box)
            await h.slot._check_search_stranger(identity, h.clock.t)
    asyncio.run(checks())
    assert asked(h) == 0 and h.slot.stranger_count == 0


def test_a_line_still_being_fetched_is_dropped_when_the_patient_is_seen():
    h = searching()

    async def scenario():
        fetched = asyncio.Event()

        async def fetch(line):
            await fetched.wait()
            return "unchanged"
        h.lines.fetch = fetch
        for i in range(7):
            h.clock.t += .5
            h.see(identity_status="mismatch", frame_seq=i + 1, crowd_frame_seq=i + 1)
            await h.slot.tick()
            await asyncio.sleep(0)
        assert h.slot.search_speech_line == "too_many_people"
        h.see(identity_status="verifying", frame_seq=8)
        await h.slot.tick()
        fetched.set()
        for _ in range(10):
            await asyncio.sleep(0)
        assert asked(h) == 0 and ASKED not in h.voice.spoken
        await h.slot._stop_search_speech()
    asyncio.run(scenario())


def in_medicine_step(state):
    """The patient was found; the crowd comes while 小慈 is about to prompt, or watches the pill."""
    h = searching()
    if state == "WATCHING":
        h.find_patient()
        h.verify_and_prompt()
    else:
        h.see(identity_status="verified", frame_seq=1)
        h.tick()
        h.tick()   # the dose's own camera session
    assert h.slot.state == state
    h.stream.frame_seq = 10
    h.clock.t += session.STRANGER_PATIENT_GRACE   # the patient was last seen this long ago
    return h


@pytest.mark.parametrize("state", ["MED_PROMPT", "WATCHING"])
def test_a_crowd_that_comes_after_the_patient_was_found_is_asked_to_step_back(state):
    """The review of 19 Dec: people who stepped in front of the patient during the prompt or the watch were never
    asked. The same 3 seconds and the same limit, and the step goes on."""
    h = in_medicine_step(state)
    steady(h, 2.5)
    assert asked(h) == 0
    frame(h)
    assert asked(h) == 1 and h.voice.spoken.count(ASKED) == 1
    steady(h, 4)
    assert asked(h) == 1 and h.slot.state == state and not h.slot.done
    steady(h, crowd=False, identity="searching")
    steady(h, 4)
    assert asked(h) == 2 == h.slot.stranger_count
    steady(h, crowd=False, identity="searching")
    steady(h, 4)
    assert asked(h) == 2
    frame(h, crowd=False, identity="verified", target_box=[.1, .1, .3, .3])
    frame(h, crowd=False, identity="verified", target_box=[.1, .1, .3, .3])
    assert h.slot.state == "WATCHING" and not h.slot.done   # the patient is seen again: the dose goes on


@pytest.mark.parametrize("state", ["MED_PROMPT", "WATCHING"])
def test_one_other_person_during_the_medicine_keeps_todays_lines(state):
    h = in_medicine_step(state)
    steady(h, 6, crowd=False, stranger=True)
    assert asked(h) == 0 and "play_clip:not_patient" not in h.robot.calls
    assert h.slot.stranger_count == 0


def test_the_crowd_line_never_talks_over_the_watch(monkeypatch):
    """The whole line is heard before the step says anything else, and it is cut the moment the patient is seen or
    the camera has something for the dose."""
    async def scenario(h, seen):
        playing, cut = asyncio.Event(), []

        async def say(line, stopped):
            playing.set()
            try:
                await asyncio.Event().wait()
            finally:
                cut.append(stopped.is_set())
        h.slot._search_say = say
        for i in range(7):
            h.clock.t += .5
            h.see(identity_status="mismatch", frame_seq=20 + i, crowd_frame_seq=20 + i)
            tick = asyncio.create_task(h.slot.tick())
            await asyncio.wait({tick}, timeout=.05)
        assert playing.is_set() and not tick.done()   # the step waits for its line
        h.see(frame_seq=40, **seen)
        await asyncio.wait_for(tick, 2)
        assert cut == [True] and h.slot.search_speech is None and h.slot.state == "WATCHING"
    monkeypatch.setattr(session, "LIVE_POLL_SECONDS", .01)
    for seen in ({"identity_status": "verified"}, {"identity_status": "mismatch", "candidate": {"event_id": "e"}},
                 {"identity_status": "mismatch", "help_line": "119"}):
        asyncio.run(scenario(in_medicine_step("WATCHING"), seen))


def test_the_crowd_line_waits_while_xiaoci_answers_the_patient_during_the_watch():
    h = in_medicine_step("WATCHING")
    h.slot.watch_chat.poll = lambda: None
    h.slot.watch_chat.task = object()   # a reply is on its way or being said
    steady(h, 5)
    assert asked(h) == 0
    h.slot.watch_chat.task = None
    steady(h, 3.5)
    assert asked(h) == 1


def test_an_older_server_a_check_in_and_a_family_call_never_say_it():
    h = searching()
    for i in range(12):
        h.clock.t += .5
        h.see(identity_status="mismatch", frame_seq=i + 1)
        h.tick()
    assert asked(h) == 0
    for reason in ("checkin", "family_call"):
        h = searching(reason=reason)
        steady(h, 5)
        assert asked(h) == 0


@pytest.mark.parametrize("language,name,expected", [
    ("zh-TW", "王奶奶", "不好意思，人太多了，我看不清楚王奶奶。請其他人往後站一點，請王奶奶到我面前來吃藥。"),
    ("zh-TW", None, "不好意思，人太多了，我看不清楚。請其他人往後站一點，請要吃藥的人到我面前來。"),
    ("en", "Aisha", ASKED),
    ("en", None, "Excuse me, there are too many people and I can't see clearly. Please step back a little, and let "
                 "the person who takes this medicine come in front of me."),
])
def test_the_words_and_the_robots_own_voice_without_a_copy(language, name, expected):
    h = searching(language=language, name=name, speaker=True)
    del h.lines.files["too_many_people"]
    steady(h)
    assert h.slot._search_text("too_many_people") == expected
    assert expected in h.speaker.synthesised and expected in h.voice.spoken


def test_its_copy_is_fetched_when_needed_like_the_not_patient_line():
    assert LINE_IDS.count("too_many_people") == 1
    assert set(session.STRANGER_LINES) == {"not_patient", "too_many_people"} <= set(session.ON_DEMAND_LINES)


def test_the_line_is_chosen_in_one_place():
    """The server decides between the two lines: only stranger_line reads its fields."""
    root = Path(session.__file__).resolve().parents[1]
    readers = {}
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for field in ("stranger_frame_seq", "crowd_frame_seq"):
            if field in text:
                readers.setdefault(path.name, []).append((field, text.count(f'"{field}"')))
    assert readers == {"session.py": [("stranger_frame_seq", 1), ("crowd_frame_seq", 1)]}
