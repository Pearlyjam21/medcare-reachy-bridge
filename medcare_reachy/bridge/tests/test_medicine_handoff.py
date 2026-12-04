"""29 Nov 2026: chat 190a2552 queued medicine 094cf2e9, then wasted a sleep, wake and search.
The heartbeat and next lease must both opt in; fresh identity verification is still required.
"""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from medcare_reachy.bridge import runner as runner_module, session as session_module
from medcare_reachy.bridge.live import LiveOutcome
from medcare_reachy.bridge.app_client import AppUnreachable, SessionLost
from medcare_reachy.bridge.media import ReachyRobot
from medcare_reachy.bridge.runner import HANDOFF_SECONDS, Runner
from medcare_reachy.bridge.session import (
    HANDOFF_LINE, HANDOFF_REPLY_SECONDS, HANDOFF_SEE_SECONDS, MEDICINE_LINE, MEDICINE_WAIT_SECONDS, SlotSession)
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_gestures import Mini
from medcare_reachy.bridge.tests.test_live import Chat, chunks, pcm, said, until
from medcare_reachy.bridge.tests.test_runner import HeartbeatApp, heartbeat_runner
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat as BaseLiveChat, checkin_live
from medcare_reachy.bridge.tests.test_wake import ALLOWED, wake_call


@pytest.fixture(autouse=True)
def live_setup(monkeypatch):
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.001)
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: Path("stt"))


class FakeLiveChat(BaseLiveChat):
    """Existing handoff/motion scenarios start with a completed confirmation; audio races use real LiveChat below."""

    def factory(self, app, robot, speaker, models_dir):
        self.clock = app.clock
        return super().factory(app, robot, speaker, models_dir)

    @property
    def last_reply_at(self):
        return self.clock.monotonic()

    def reply_quiet(self, seconds):
        return True


@pytest.mark.parametrize("handoff", [True, False, None])
def test_heartbeat_ends_live_chat_and_only_handoff_stays_awake(monkeypatch, handoff, caplog):
    chat = FakeLiveChat(block=True)
    h = checkin_live(chat)
    response = {"task_due": True}
    if handoff is not None:
        response["task_due_handoff"] = handoff
    runner = heartbeat_runner(HeartbeatApp(response))
    runner.slot = h.slot
    chat.during = lambda: asyncio.create_task(runner.heartbeat_once())
    with caplog.at_level(logging.INFO):
        h.tick()
        h.run_until(lambda: h.slot.done)
    assert chat.stops == [("medicine", None if handoff else MEDICINE_LINE["zh-TW"])]
    assert chat.clips == [None if handoff else "medicine"]
    assert chat.finish_reply == bool(handoff)
    assert h.slot.ended_awake == bool(handoff)
    assert ("sleep" in h.robot.calls) == (not handoff)
    assert "wind_down" not in h.clips.played
    assert h.slot.result == "completed"
    assert caplog.text.count("the chat hands the patient to the medicine task") == int(bool(handoff))


def medicine_harness(**changes):
    task = {**make_task([dose(1)], reason="manual"), "handoff": "chat", **changes}
    h = Harness(task, handoff=True)
    h.robot.awake = True
    return h


def test_handoff_holds_without_announcement_or_scan_until_verified(caplog):
    h = medicine_harness()
    with caplog.at_level(logging.INFO):
        h.tick()
        h.tick()  # fresh observe session; no previous chat identity can satisfy it
        h.see(identity_status="verifying")
        h.tick(6.0)
        assert h.slot.state == "SEARCHING"
        assert not any(c.startswith("look_around") for c in h.robot.calls)
        assert "wake" not in h.robot.calls and "hold_head" not in h.robot.calls
        assert not h.clips.played and h.slot.search_speech is None
        h.see(identity_status="verified")
        h.tick()
    assert h.slot.state == "MED_PROMPT"
    assert h.statuses() == ["searching", "in_progress"]
    assert "no wake move, no announce; waiting 8.0 s" in caplog.text
    assert "no search scan" in caplog.text
    h.verify_and_prompt()
    assert h.slot.state == "WATCHING"


@pytest.mark.parametrize("identity", ["unknown", "wrong_person", "ambiguous"])
def test_handoff_fallback_keeps_original_search_deadline(identity, caplog):
    h = medicine_harness()
    h.tick()
    h.tick()
    since = h.slot.since
    h.see(identity_status=identity)
    with caplog.at_level(logging.INFO):
        h.tick(HANDOFF_SEE_SECONDS)
    assert not h.slot.handoff and h.slot.state == "SEARCHING"
    assert h.slot.since == since
    assert "falling back to SEARCHING" in caplog.text
    assert any(c.startswith("look_around") for c in h.robot.calls)
    assert "wake" not in h.robot.calls


@pytest.mark.parametrize("identity", ["verifying", "ambiguous"])
def test_visible_face_is_not_swept_away_after_eight_seconds(identity):
    h = medicine_harness()
    h.tick()
    h.tick()
    since = h.slot.since
    h.see(identity_status=identity, target_box=[0.3, 0.2, 0.2, 0.3])
    h.tick(HANDOFF_SEE_SECONDS + 1)
    assert h.slot.handoff and h.slot.since == since
    assert h.slot.search_speech is None and not h.clips.played
    assert not any(c.startswith("look_around") for c in h.robot.calls)
    h.see(identity_status="verified")
    h.tick()
    assert h.slot.state == "MED_PROMPT"


@pytest.mark.parametrize("fallback", [True, False])
def test_verification_at_31_seconds_takes_original_not_found_path(fallback):
    h = medicine_harness()
    h.lines.files["medicine_not_found"] = (Path("medicine_not_found.wav"), "cached")
    h.tick()
    h.tick()
    since = h.slot.since
    h.see(identity_status="unknown" if fallback else "verifying")
    h.tick(HANDOFF_SEE_SECONDS)
    assert h.slot.handoff == (not fallback)
    h.see(identity_status="verified")
    h.tick(31 - HANDOFF_SEE_SECONDS)
    assert h.clock.t - since == 31
    assert h.slot.result == "medicine_patient_absent"
    assert h.statuses()[-1] == "not_found"
    assert h.robot.calls[-2:] == ["play_clip:medicine_not_found", "sleep"]
    assert not h.app.named("tasks_current")  # no late attempt to refresh a now-gone dose task


@pytest.mark.parametrize("guard", ["asleep", "fault", "missing_payload", "checkin", "resumed", "no_previous"])
def test_handoff_mismatch_uses_normal_wake(guard):
    changes = {"handoff": None} if guard == "missing_payload" else {}
    if guard == "checkin":
        changes["reason"] = "checkin"
    if guard == "resumed":
        changes["status"] = "searching"
    h = medicine_harness(**changes)
    if guard == "asleep":
        h.robot.awake = False
    if guard == "fault":
        h.robot.motion_fault = True
    if guard == "no_previous":
        h.slot.handoff = False
    h.tick()
    assert "wake" in h.robot.calls and not h.slot.handoff
    assert h.slot.state == ("SEARCHING" if guard == "resumed" else "ANNOUNCE")


def test_runner_carries_awake_once_and_never_arms_ear_between_slots(monkeypatch):
    async def scenario():
        chat = FakeLiveChat(block=True)
        h = Harness({**make_task([], reason="checkin", checkin=True), "live": True},
                    voice=True, speaker=True, live_chat=chat.factory)
        h.robot.awake = True
        h.slot.state, h.slot.status = "CHECKIN", "in_progress"
        chat.during = lambda: h.slot.medicine_due(handoff=True)
        call, ear, _ = wake_call()
        call.heartbeat(ALLOWED)
        runner = Runner(app=h.app, robot=h.robot, clips=h.clips, stream=h.stream, voice=h.voice,
                        speaker=h.speaker, wake=call, clock=h.clock.monotonic, tick_seconds=0.001)
        monkeypatch.setattr(runner_module, "SlotSession", lambda *a, **kw: h.slot)
        first = await runner.run_slot(h.slot.task)
        assert first.ended_awake and runner.handoff_at == h.clock.t
        assert not call.armed and not ear.wants_audio() and not first.wake_listening
        runner._prewake()  # a late name result cannot start any SDK motion
        assert runner.prewake.current is None
        assert "sleep" not in h.robot.calls
        next_task = {**make_task([dose(1)], reason="manual"), "task_id": "medicine-2", "handoff": "chat"}
        h.app.current_task = next_task.copy()
        captured = []

        def make_slot(task, **kwargs):
            slot = SlotSession(task, clock=h.clock, **kwargs)
            captured.append(slot)
            return slot

        monkeypatch.setattr(runner_module, "SlotSession", make_slot)
        visit = asyncio.create_task(runner.run_slot(next_task))
        await until(lambda: captured and captured[0].monitor is not None)
        slot = captured[0]
        assert slot.handoff and runner.handoff_at is None
        assert "wake" not in h.robot.calls and not call.armed
        h.stream.latest = {"session_id": slot.monitor["session_id"], "identity_status": "verified"}
        h.stream.latest_at = h.clock.t
        await until(lambda: slot.state == "MED_PROMPT")
        assert not any(c.startswith("look_around") for c in h.robot.calls)
        slot.stop("test_done")
        await visit
        assert runner.handoff_at is None
    asyncio.run(scenario())


@pytest.mark.parametrize("age", [HANDOFF_SECONDS, HANDOFF_SECONDS + 0.01])
def test_runner_handoff_expires_and_is_consumed(monkeypatch, age):
    async def scenario():
        h = medicine_harness()
        runner = Runner(app=h.app, robot=h.robot, clips=h.clips, stream=h.stream,
                        clock=h.clock.monotonic, tick_seconds=0.001)
        runner.handoff_at = h.clock.t - age
        captured = []

        def make_slot(task, **kwargs):
            slot = SlotSession(task, clock=h.clock, **kwargs)
            captured.append(slot)
            slot.stop("test_done")
            return slot

        monkeypatch.setattr(runner_module, "SlotSession", make_slot)
        await runner.run_slot(h.slot.task)
        assert captured[0].handoff == (age <= HANDOFF_SECONDS)
        assert runner.handoff_at is None
    asyncio.run(scenario())


def test_handoff_keeps_patient_speech_wait_and_cap():
    chat = FakeLiveChat(block=True)
    h = checkin_live(chat)

    def during():
        chat.last_voice_at = h.clock.t
        h.slot.medicine_due(handoff=True)

        async def speaking():
            await asyncio.sleep(0.01)
            assert not chat.stops
            h.clock.t += MEDICINE_WAIT_SECONDS
            chat.last_voice_at = h.clock.t  # even continuing speech cannot exceed today's cap

        asyncio.create_task(speaking())

    chat.during = during
    h.tick()
    assert chat.stops == [("medicine", None)] and chat.finish_reply


def test_live_handoff_accepts_the_trailing_audio_without_a_closing_line():
    async def scenario():
        chat = Chat()
        run = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.live.stop("medicine", finish_reply=True)
        chat.socket.serve(pcm(0.4, level=3000))  # the rest of the sentence was still on the wire at stop
        await until(lambda: len(chat.robot.pushed) >= 40)
        chat.clock.t += 2
        assert await run == LiveOutcome("ended", "medicine", "c9")
        heard = chat.robot.heard()
        assert list(heard[heard != 0]) == [8000] * 6400 + [3000] * 6400
        assert not chat.speaker.synthesised
        assert "clear_live_audio" not in chat.robot.calls
    asyncio.run(scenario())


def test_handoff_waits_for_running_startup_motion_without_cancelling_it():
    async def scenario():
        h = Harness(make_task([], reason="checkin", checkin=True))
        h.robot.awake = True
        h.slot.state, h.slot.status = "WIND_DOWN", "in_progress"
        h.slot.medicine_handoff = True
        h.slot.outcomes["checkin"] = "medicine"
        moving, release = asyncio.Event(), asyncio.Event()

        async def move():
            moving.set()
            await release.wait()
            h.robot.calls.append("move_finished")

        h.slot.checkin_move = asyncio.create_task(move())
        await moving.wait()
        finish = asyncio.create_task(h.slot.tick())
        await asyncio.sleep(0)
        assert not finish.done() and not h.slot.ended_awake
        assert "hold_for_handoff" not in h.robot.calls and "sleep" not in h.robot.calls
        release.set()
        await finish
        assert h.slot.ended_awake and not h.slot.checkin_move.cancelled()
        assert h.robot.calls.index("move_finished") < h.robot.calls.index("hold_for_handoff")
    asyncio.run(scenario())


def test_rejected_final_status_does_not_lend_an_awake_pose():
    h = Harness(make_task([], reason="checkin", checkin=True))
    h.robot.awake = True
    h.slot.state, h.slot.status = "WIND_DOWN", "in_progress"
    h.slot.medicine_handoff = True
    h.slot.outcomes["checkin"] = "medicine"
    h.app.fail["task_status"] = [SessionLost(status=409)]
    h.tick()
    assert not h.slot.ended_awake and "sleep" in h.robot.calls


@pytest.mark.parametrize("guard", [None, "sleep", "fault", "disabled", "unknown", "dancing"])
def test_hardware_handoff_retains_pose_without_any_sdk_move(guard):
    mini = Mini()
    robot = ReachyRobot.attach(mini)
    robot.wake()
    if guard == "sleep":
        robot.sleep()
    elif guard == "fault":
        robot._motion_fault = "motor error"
    elif guard == "disabled":
        mini.motors = "disabled"
    elif guard == "unknown":
        mini.motors = None
    elif guard == "dancing":
        robot._dancing = True
    before = list(mini.log)
    assert robot.hold_for_handoff() == (guard is None)
    assert mini.log == before  # no wake_up, goto_target, set_target, enable_motors or goto_sleep


def pending_handoff():
    h = medicine_harness()
    call, ear, _ = wake_call()
    call.heartbeat(ALLOWED)
    runner = Runner(app=h.app, robot=h.robot, clips=h.clips, stream=h.stream,
                    wake=call, clock=h.clock.monotonic, tick_seconds=0.001)
    runner.handoff_at = h.clock.t
    runner._sync_wake()
    return h, runner, call, ear


@pytest.mark.parametrize("poll", ["blocked", "empty", "failed"])
def test_pending_handoff_rests_at_deadline_even_without_a_lease(poll, caplog):
    async def scenario():
        h, runner, call, ear = pending_handoff()
        polled, sleeping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def current():
            return None

        async def next_task(wait):
            polled.set()
            if poll == "blocked":
                await asyncio.Event().wait()  # lease not_before, missing task or an unanswered long poll
            await asyncio.sleep(0.001)
            if poll == "failed":
                raise AppUnreachable("server down")
            return None  # HTTP 204

        async def blocking(fn, *args):
            if fn == h.robot.sleep:
                sleeping.set()
                await release.wait()
            return fn(*args)

        h.app.tasks_current, h.app.tasks_next = current, next_task
        h.stream.run = lambda stop: stop.wait()
        runner._heartbeat_loop = runner.stopping.wait
        runner.run_blocking = blocking
        run = asyncio.create_task(runner.run())
        try:
            await polled.wait()
            assert not call.armed and not sleeping.is_set()
            h.clock.t += HANDOFF_SECONDS
            await asyncio.wait_for(sleeping.wait(), 2)
            move = runner.handoff_sleep
            runner._prewake()
            assert runner.prewake.current is None and not ear.wants_audio()
            assert runner.handoff_at is None and not move.done()
            release.set()
            await until(lambda: call.armed)
            assert h.robot.calls.count("sleep") == 1 and not move.cancelled()
        finally:
            release.set()
            runner.request_shutdown()
            await run
        assert h.robot.calls.count("sleep") == 1

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert caplog.text.count("handoff expired without a medicine slot; 小慈 lies down now") == 1


@pytest.mark.parametrize("ending", ["shutdown", "cancel", "stop_all"])
def test_stop_during_pending_handoff_drains_one_sleep(ending):
    async def scenario():
        h, runner, call, _ = pending_handoff()
        sleeping, release = asyncio.Event(), asyncio.Event()

        async def blocking(fn, *args):
            if fn == h.robot.sleep:
                sleeping.set()
                await release.wait()
            return fn(*args)

        runner.run_blocking = blocking
        if ending == "stop_all":
            # Use the real heartbeat adapter, but the same pending pose and guarded sleep.
            beat = heartbeat_runner(HeartbeatApp({"stop_all": True}))
            beat.robot, beat.run_blocking = h.robot, blocking
            beat.handoff_at = beat.clock()
            runner = beat
            run = asyncio.create_task(runner.heartbeat_once())
        else:
            h.stream.run = lambda stop: stop.wait()
            runner._heartbeat_loop = runner.stopping.wait
            runner._task_loop = runner.stopping.wait
            run = asyncio.create_task(runner.run())
            await asyncio.sleep(0)
            if ending == "shutdown":
                runner.request_shutdown()
            else:
                run.cancel()
        await asyncio.wait_for(sleeping.wait(), 2)
        move = runner.handoff_sleep
        assert not run.done() and not move.cancelled()
        # Another owner (for example shutdown after stop_all) waits for exactly the same SDK move.
        again = asyncio.create_task(runner._rest_handoff())
        await asyncio.sleep(0)
        assert not again.done()
        release.set()
        await asyncio.gather(run, again, return_exceptions=ending == "cancel")
        assert h.robot.calls.count("sleep") == 1
        assert runner.handoff_at is None and runner.handoff_sleep is None
        assert not move.cancelled()
    asyncio.run(scenario())


@pytest.mark.parametrize("eligible", [False, True])
def test_next_full_flow_owns_pose_without_an_extra_sleep(eligible):
    async def scenario():
        h, runner, _, _ = pending_handoff()
        # Missing payload or a failed readiness check both take today's full wake path.
        if not eligible:
            h.slot.task.pop("handoff")
        else:
            h.robot.awake = False
        visit = asyncio.create_task(runner.run_slot(h.slot.task))
        await until(lambda: "wake" in h.robot.calls)
        assert "sleep" not in h.robot.calls
        assert runner.slot.pose_owned
        runner.slot.stop("test_done")
        await visit
        assert h.robot.calls.count("wake") == 1 and h.robot.calls.count("sleep") == 1
        assert h.robot.calls.index("wake") < h.robot.calls.index("sleep")
        assert runner.handoff_at is None
    asyncio.run(scenario())


def test_stale_wake_lease_cannot_discard_pending_awake_pose():
    async def scenario():
        h, runner, call, _ = pending_handoff()
        task = {**make_task([], reason="checkin", status="searching"), "wake": True}
        slot = await runner.run_slot(task)
        assert slot.result == "wake_stale" and not slot.pose_owned
        assert h.robot.calls == ["sleep"]  # stale wake itself neither wakes nor sleeps
        assert runner.handoff_at is None and call.armed
    asyncio.run(scenario())


def test_new_lease_waits_for_expiry_sleep_even_when_watchdog_is_cancelled():
    async def scenario():
        h, runner, _, _ = pending_handoff()
        sleeping, release = asyncio.Event(), asyncio.Event()
        active = 0

        async def blocking(fn, *args):
            nonlocal active
            if fn in (h.robot.sleep, h.robot.wake):
                assert active == 0
                active += 1
                try:
                    if fn == h.robot.sleep and "sleep" not in h.robot.calls:
                        sleeping.set()
                        await release.wait()
                    return fn(*args)
                finally:
                    active -= 1
            return fn(*args)

        runner.run_blocking = blocking
        h.clock.t += HANDOFF_SECONDS
        watchdog = asyncio.create_task(runner._handoff_loop())
        await asyncio.wait_for(sleeping.wait(), 2)
        move = runner.handoff_sleep
        visit = asyncio.create_task(runner.run_slot(h.slot.task))
        watchdog.cancel()
        await asyncio.sleep(0.01)
        assert not visit.done() and not watchdog.done() and not move.cancelled()
        assert "wake" not in h.robot.calls
        release.set()
        await asyncio.gather(watchdog, return_exceptions=True)
        await until(lambda: "wake" in h.robot.calls)
        runner.slot.stop("test_done")
        await visit
        assert h.robot.calls.count("sleep") == 2  # expired handoff, then the new slot's own terminal rest
        assert h.robot.calls.index("sleep") < h.robot.calls.index("wake")
    asyncio.run(scenario())


def test_fault_latched_during_wait_refuses_expiry_motion():
    async def scenario():
        _, runner, call, _ = pending_handoff()
        mini = Mini()
        robot = runner.robot = ReachyRobot.attach(mini)
        robot.wake()
        robot._motion_fault = "motor fault during handoff wait"
        before = list(mini.log)
        await runner._rest_handoff()
        assert mini.log == before  # in particular, no forced wake, sleep or recovery goto
        assert runner.handoff_at is None and runner.handoff_sleep is None and call.armed
        assert robot._motion_fault is not None
    asyncio.run(scenario())


def test_shutdown_as_slot_finishes_awake_still_owns_its_rest(monkeypatch):
    async def scenario():
        h, runner, _, _ = pending_handoff()
        runner.handoff_at = None
        h.slot.state, h.slot.status = "WIND_DOWN", "in_progress"
        h.slot.medicine_handoff = True
        h.slot.outcomes["checkin"] = "medicine"

        async def blocking(fn, *args):
            answer = fn(*args)
            if fn == h.robot.hold_for_handoff:
                runner.request_shutdown()  # the healthy awake check just succeeded; final bookkeeping is next
            return answer

        h.slot.run_blocking = runner.run_blocking = blocking
        monkeypatch.setattr(runner_module, "SlotSession", lambda *a, **kw: h.slot)
        await runner.run_slot(h.slot.task)
        assert h.slot.ended_awake and h.robot.calls.count("sleep") == 1
        assert runner.handoff_at is None and runner.handoff_sleep is None
    asyncio.run(scenario())


async def live_confirmation(*, reply, language="zh-TW", trailing=False):
    """Real socket reader, playback and session ending; advance one shared clock without wall-time waits."""
    chat = Chat(speech_start=SimpleNamespace(speaking=False))
    h = Harness(make_task([], reason="checkin", checkin=True))
    h.slot.clock = chat.clock
    h.slot.language = language
    h.slot.state, h.slot.status = "CHECKIN", "in_progress"
    run = asyncio.create_task(h.slot._run_live(chat.live))
    try:
        await chat.ready()
        h.slot.medicine_due(handoff=True)
        start = chat.clock.t
        for step in range(1, 501):
            chat.clock.t = start + step * 0.02
            if reply and step in ((100, 120, 140, 160) if trailing else (100, 120, 140)):
                chat.socket.serve(pcm(0.3))  # confirmation starts 2 s after the heartbeat, arrives in three chunks
            await asyncio.sleep(0.002)
            if step < ((210 if trailing else 190) if reply else int(HANDOFF_REPLY_SECONDS / 0.02)):
                assert not run.done()
                assert not any(m.get("type") == "end" for m in chat.sent())
            if run.done():
                break
        assert run.done(), "handoff did not finish after the reply / missing-reply grace"
        assert await run == ("ended", "medicine", "c9")
        assert "clear_live_audio" not in chat.robot.calls
        return chat
    finally:
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)


def test_confirmation_arriving_two_seconds_after_heartbeat_plays_whole_before_end():
    chat = asyncio.run(live_confirmation(reply=True))
    assert not chat.speaker.synthesised
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8000] * 14400
    # The socket end itself also waits until the complete confirmation was pushed to the speaker.
    end_block = chat.socket.stamp_of({"type": "end", "reason": "medicine"})
    assert end_block >= chat.robot.pushed_at[-1]


def test_medicine_wait_cap_still_receives_the_confirmation_tail(monkeypatch):
    monkeypatch.setattr(session_module, "MEDICINE_WAIT_SECONDS", 3.0)
    chat = asyncio.run(live_confirmation(reply=True, trailing=True))
    assert not chat.speaker.synthesised
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8000] * 19200  # includes the chunk arriving at 3.2 s, after the cap


@pytest.mark.parametrize("language", ["zh-TW", "en"])
def test_missing_live_confirmation_says_short_acknowledgement_then_finishes(language):
    chat = asyncio.run(live_confirmation(reply=False, language=language))
    line = HANDOFF_LINE[language]
    assert chat.speaker.synthesised == chunks(line)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(line)


def test_handoff_reply_quiet_includes_queued_and_ahead_audio():
    chat = Chat()
    chat.live._audio(pcm(0.3))
    chat.clock.t += 2
    assert not chat.live.reply_quiet()  # silence at the socket is insufficient while playback is queued
    chat.live.player.flush()
    chat.live._audio_heard_at = chat.clock.t + 0.3
    assert not chat.live.reply_quiet()
    chat.clock.t += 0.4
    assert chat.live.reply_quiet()
