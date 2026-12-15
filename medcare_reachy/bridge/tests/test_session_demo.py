"""The Wednesday absence timeline and the returning patient's medicine wake."""
from datetime import timedelta
import asyncio
import math
from pathlib import Path

import pytest

from medcare_reachy.bridge.tests.fakes import BASE_WALL, Harness, dose, make_task


@pytest.mark.parametrize("late", [0.0, 0.6])   # a move may take longer than asked (media._gentle, the daemon)
@pytest.mark.parametrize("seconds,move,yaws", [
    (10, 0.8, [0, 20, 0, -20, 0]),                          # too short for the whole sweep: both sides, narrower
    (16, 0.8, [0, 20, 40, 20, 0, -20, -40, -20]),
    (24, 0.8, [0, 20, 40, 20, 0, -20, -40, -20, 0, 20, 40, 20]),
    (30, 1.3, [0, 20, 40, 20, 0, -20, -40, -20, 0, 20, 40, 20]),
    (60, 2.0, [0, 20, 40, 20, 0, -20, -40, -20] * 2 + [0, 20, 40]),
])
def test_medicine_sweep_follows_the_search_time(seconds, move, yaws, late):
    """14 Dec 2026: the shorter the search time set on the dashboard, the faster each 20° step, until the search ends.
    The head stands still 1.2 s after every step, whatever the pace, so that a face can be recognised."""
    from medcare_reachy.bridge.media import ReachyRobot
    from medcare_reachy.bridge.tests.fakes import FakeRobot

    class HeadRecorder(FakeRobot):
        def __init__(self):
            super().__init__()
            self.yaws, self.durations = [], []

        def set_head(self, pose, duration):
            self.yaws.append(math.degrees(math.atan2(pose[1, 0], pose[0, 0])))
            self.durations.append(duration)
            h.clock.t += duration + late   # the loop waits for the move, as on the robot
            return True

        def hold_head(self):
            self.yaws.append(0)
            super().hold_head()

        def look_around(self, *args):
            ReachyRobot.look_around(self, *args)

    robot = HeadRecorder()
    h = Harness({**demo_task(), "search_seconds": seconds}, robot=robot)
    h.to_state("SEARCHING", step=0)
    h.tick()
    while h.slot.state == "SEARCHING" and len(robot.yaws) < len(yaws) and not h.slot.done:
        steps = len(robot.yaws)
        h.tick(1.19)
        assert len(robot.yaws) == steps   # still, for the whole hold after the move's real end
        h.tick(.02)
    if not late:   # late moves leave time for fewer steps
        assert len(robot.yaws) == len(yaws)
    assert robot.yaws == pytest.approx(yaws[:len(robot.yaws)]) and len(robot.yaws) > 3
    assert robot.durations == pytest.approx([move] * len(robot.yaws))
    assert max(abs(b - a) for a, b in zip(robot.yaws, robot.yaws[1:])) == pytest.approx(20)
    assert "hold_head" not in h.robot.calls


def test_a_resumed_search_sweeps_for_the_time_it_has_left():
    """60 s of which 50 are gone: both sides in the last 10 s, not the long search's slow whole sweep."""
    h = Harness({**demo_task(), "search_seconds": 60, "search_elapsed_seconds": 50})
    paces = []
    h.robot.look_around = lambda step, seconds=None: paces.append(seconds)
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(5)
    assert len(paces) == 2 and paces[0] == paces[1] == pytest.approx(10, abs=.5)


def test_the_medicine_sweep_pace_has_one_owner():
    bridge = Path(__file__).resolve().parents[1]
    for name in ("medicine_sweep", "MEDICINE_SCAN_STEPS", "MEDICINE_SCAN_YAWS_DEG", "MEDICINE_SCAN_MOVE_SECONDS"):
        assert [p.name for p in bridge.glob("*.py") if name in p.read_text(encoding="utf-8")] == ["media.py"], name


def test_search_holds_its_pose_while_the_patient_identity_is_being_verified():
    h = Harness(demo_task())
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.see(identity_status="verifying")
    h.tick(4)
    assert [c for c in h.robot.calls if c.startswith("look_around")] == ["look_around:0"]
    h.see(identity_status="verified")
    h.tick(.3)
    assert h.slot.state == "MED_PROMPT" and h.statuses()[-1] == "in_progress"
    assert not h.slot.done


def test_deadline_closes_the_camera_before_the_not_found_announcement():
    h = Harness(demo_task())
    h.lines.files["medicine_not_found"] = (Path("medicine_not_found.wav"), "cached")
    play = h.robot.play_clip
    observed = []

    def check_camera(path, *args):
        if Path(path).stem == "medicine_not_found":
            observed.append(h.stream.attached)
        return play(path, *args)

    h.robot.play_clip = check_camera
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(30)
    assert observed == [None]
    assert len(h.app.named("monitor_end")) == 1
    assert h.slot.done and h.slot.result == "medicine_patient_absent"


def test_saved_invitation_and_final_speech_play_when_fetch_is_blocked_and_synth_is_unavailable():
    """A cache refresh must not silence the 16-second invitation or the final explanation."""
    async def scenario():
        h = Harness(demo_task(), speaker=True)
        h.speaker.synth = lambda text: None  # Matcha is no longer installed on Reachy
        for line_id in ("medicine_invitation", "medicine_not_found"):
            h.lines.files[line_id] = (Path(line_id + ".wav"), "cached")

        async def blocked(line_id):
            if line_id in ("medicine_invitation", "medicine_not_found"):
                raise AssertionError("saved generic speech must not wait on the fetch lock")
            await asyncio.Event().wait()
        h.lines.fetch = blocked

        async def tick():
            await h.slot.tick()
            for _ in range(6):
                await asyncio.sleep(0)
        for _ in range(3):
            await tick()
        h.clock.t += 16
        await tick()
        assert h.robot.calls.count("play_clip:medicine_invitation") == 1
        assert not h.slot.done
        h.clock.t += 14
        await tick()
        assert h.robot.calls[-2:] == ["play_clip:medicine_not_found", "sleep"]
        assert h.slot.done
    asyncio.run(scenario())


def test_missing_invitation_cache_still_asks_patient_to_come_forward_without_synth():
    h = Harness(demo_task(), speaker=True)
    h.speaker.synth = lambda text: None
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(16)
    assert "searching" in h.clips.played
    assert not h.slot.done


@pytest.mark.parametrize("found", [False, True])
def test_speech_does_not_block_scanning_verification_or_deadline(found):
    async def scenario():
        from medcare_reachy.bridge.tests.fakes import FakeLines
        lines = FakeLines()
        for line_id in ("dose_search", "medicine_invitation", "medicine_not_found"):
            lines.files[line_id] = (Path(line_id + ".wav"), "cached")
        waiting = asyncio.Event()
        started = []

        async def blocking(fn, *args):
            if fn.__name__ == "play":
                result = fn(*args)
                started.append(h.robot.clips_played[-1].stem)
                await waiting.wait()
                return result
            if fn.__name__ == "play_clip":
                started.append(Path(args[0]).stem)
            return fn(*args)

        h = Harness(demo_task(), lines=lines, run_blocking=blocking)
        async def tick():
            await h.slot.tick()
            for _ in range(6):
                await asyncio.sleep(0)
        await tick()  # wake
        await tick()  # announce -> searching
        await tick()  # zero: speech and scan
        assert started == ["dose_search"]
        assert "look_around:0" in h.robot.calls
        h.clock.t += 15.99
        await tick()
        assert started == ["dose_search"]
        h.clock.t += .01
        await tick()
        assert started == ["dose_search", "medicine_invitation"]
        h.clock.t += 4
        await tick()
        assert "look_around:2" in h.robot.calls   # 0.18.26: the sweep goes on past 10 s
        h.clock.t += 9.99
        if found:
            h.see(identity_status="verified")
        await tick()
        if found:
            assert h.slot.state == "MED_PROMPT" and h.statuses()[-1] == "in_progress"
        else:
            assert not h.slot.done
            h.clock.t += .01
            await tick()
            assert h.slot.done and h.statuses()[-1] == "not_found"
            assert started[-1] == "medicine_not_found"
            assert h.robot.calls[-2:] == ["play_clip:medicine_not_found", "sleep"]
        waiting.set()
        await asyncio.sleep(0)
        assert started.count("dose_search") == started.count("medicine_invitation") == 1
        assert h.slot.search_speech is None
    asyncio.run(scenario())


def demo_task(age=0):
    task = make_task([dose(1)], reason="manual", checkin=True)
    task["demo_search"] = {"started_at": (BASE_WALL - timedelta(seconds=age)).isoformat()}
    return task


def test_absent_patient_announces_scans_calls_at_sixteen_and_explains_before_sleep():
    h = Harness(demo_task(), speaker=True)
    for line_id in ("dose_search", "medicine_invitation", "medicine_not_found"):
        h.lines.files[line_id] = (Path(line_id + ".wav"), "cached")
    h.to_state("SEARCHING", step=0)
    h.tick()
    for _ in range(4):
        h.tick(2.5)
    assert h.robot.calls.count("play_clip:dose_search") == 1
    h.tick(5.99)
    assert "play_clip:medicine_invitation" not in h.robot.calls and not h.slot.done
    h.tick(.01)
    assert h.robot.calls.count("play_clip:medicine_invitation") == 1
    h.tick(9)
    assert not h.slot.done
    h.tick(4.99)
    assert not h.slot.done and h.robot.calls.count("play_clip:medicine_invitation") == 1
    h.tick(.01)
    assert h.slot.done and h.slot.result == "medicine_patient_absent"
    assert h.robot.calls[-1] == "sleep"
    assert h.statuses() == ["searching", "not_found"]
    # scans at 0, 2.5, 5, 7.5, 10, 15.99, 25 and 29.99 s (the fake head moves at once: every tick 1.2 s later): the whole search
    assert len([c for c in h.robot.calls if c.startswith("look_around")]) == 8
    assert h.robot.calls[-2:] == ["play_clip:medicine_not_found", "sleep"]
    assert not h.app.named("conversation_start")


def test_patient_found_before_deadline_enters_pill_mode_without_later_sleep():
    h = Harness(demo_task(), speaker=True)
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.clock.t += 4
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    h.verify_and_prompt()
    h.tick(20)
    assert h.slot.state == "WATCHING" and not h.slot.done
    assert len(h.speaker.synthesised) == 0 and len(h.speaker.said) == 0


def test_queue_or_robot_start_delay_does_not_consume_the_search_window():
    h = Harness(demo_task(age=31), speaker=True)
    h.to_state("SEARCHING", step=0)
    h.tick()
    assert not h.slot.done and h.slot.state == "SEARCHING"
    assert h.app.named("monitor_start")
    h.tick(30)
    assert h.slot.done and h.slot.result == "medicine_patient_absent"


def test_medicine_name_wake_skips_greeting_and_conversation_but_requires_face():
    task = make_task([dose(1)], reason="manual", checkin=True)
    task["medicine_wake"] = True
    h = Harness(task, speaker=True)
    h.tick()
    assert h.slot.state == "SEARCHING"
    assert h.clips.played == []
    h.tick()
    h.see(identity_status="mismatch")
    h.tick()
    assert h.slot.state == "SEARCHING"
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"
    assert not h.app.named("conversation_start")


def test_checkin_keeps_its_existing_search_timing():
    h = Harness(make_task([], reason="checkin", checkin=True))
    h.to_state("SEARCHING")   # the fresh check-in's one-second grace precedes its ordinary search timeout
    h.tick(16)
    assert not h.slot.done


@pytest.mark.parametrize("reason", ["manual", "upcoming", "missed_retry"])
def test_all_medicine_searches_end_at_thirty_seconds_without_demo_metadata(reason):
    h = Harness(make_task([dose(1)], reason=reason))
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(29.99)
    assert not h.slot.done
    h.tick(0.01)
    assert h.slot.done and h.slot.result == "medicine_patient_absent"
    assert h.statuses()[-1] == "not_found"


def test_guardian_retry_gets_a_fresh_thirty_second_search_window():
    from medcare_reachy.bridge.tests.test_session_intake import waiting

    h = waiting(speaker=True)
    h.app.answer(1, "denied")
    h.tick(30)
    assert h.slot.state == "SEARCHING"
    h.tick()
    h.tick(29.99)
    assert not h.slot.done
    h.tick(0.01)
    assert h.slot.done and h.slot.result == "medicine_patient_absent"


def test_dose_verification_cannot_fall_back_to_a_minutes_long_wait():
    h = Harness(make_task([dose(1)], reason="upcoming"))
    h.find_patient()
    assert h.slot.state == "MED_PROMPT"
    h.tick(29.99)
    assert not h.slot.done
    h.tick(0.01)
    assert h.slot.done and h.slot.result == "medicine_patient_absent"
    assert not any(clip.startswith("med_prompt") for clip in h.clips.played)


def test_unavailable_camera_does_not_shorten_the_thirty_second_absence_flow():
    h = Harness(demo_task(), speaker=True)
    h.to_state("SEARCHING", step=0)
    h.stream.camera.state = "unavailable"
    h.tick()
    h.tick(16)
    assert not h.slot.done and len(h.speaker.synthesised) == 1
    h.tick(13.99)
    assert not h.slot.done
    h.tick(0.01)
    assert h.slot.done and h.robot.calls[-1] == "sleep"
