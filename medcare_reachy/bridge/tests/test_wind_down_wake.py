"""A finished task may lend the microphone, but keeps the motors and its lease loop until sleep ends."""
import asyncio
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from medcare_reachy.bridge import runner as runner_module
from medcare_reachy.bridge.app_client import AppUnreachable, SessionLost
from medcare_reachy.bridge.runner import Runner
from medcare_reachy.bridge.tests.fakes import Harness, make_task
from medcare_reachy.bridge.tests.test_live import Chat, until
from medcare_reachy.bridge.tests.test_wake import ALLOWED, UTTERANCE, idle_listener, wake_call


def resting_runner(monkeypatch, voice=None):
    h = Harness({**make_task([], reason="checkin", checkin=True), "wake": True})
    h.slot.state, h.slot.status = "WIND_DOWN", "in_progress"
    h.slot.outcomes.update(live="ended", checkin="goodbye")
    h.slot.voice = voice
    call, ear, clock = wake_call(listener=voice)
    call.heartbeat(ALLOWED)
    sleeping, rested = asyncio.Event(), asyncio.Event()

    async def blocking(fn, *args):
        if fn == h.robot.sleep:
            sleeping.set()
            await rested.wait()
        return fn(*args)

    h.slot.run_blocking = blocking
    runner = Runner(app=h.app, robot=h.robot, clips=h.clips, stream=h.stream, voice=voice,
                    wake=call, clock=clock, run_blocking=blocking, tick_seconds=0.001)
    monkeypatch.setattr(runner_module, "SlotSession", lambda *a, **kw: h.slot)
    return h, runner, call, ear, sleeping, rested


def test_ear_arms_only_after_final_status_and_feeds_during_sleep(monkeypatch, tmp_path, caplog):
    async def scenario():
        voice, mic, _ = idle_listener(tmp_path, None)
        h, runner, call, ear, sleeping, rested = resting_runner(monkeypatch, voice)
        voice.idle_ear = ear
        fed = []
        monkeypatch.setattr(ear, "feed", lambda samples: fed.append(samples.copy()))
        posting, posted = asyncio.Event(), asyncio.Event()
        status = h.app.task_status

        async def post(*args):
            posting.set()
            await posted.wait()
            await status(*args)

        h.app.task_status = post
        visit = asyncio.create_task(runner.run_slot(h.slot.task))
        await posting.wait()
        assert not call.armed and not sleeping.is_set()
        runner._sync_wake()
        assert not call.armed and not h.slot.final_status_posted
        posted.set()
        await sleeping.wait()
        assert call.armed and ear.wants_audio() and not visit.done()
        assert h.slot.final_status_posted and runner.slot is h.slot
        mic.chunks.append(np.full(512, 0.01, np.float32))
        voice._to_idle_ear(voice._read())
        assert len(fed) == 1
        runner._sync_wake()
        rested.set()
        await visit
        assert h.statuses() == ["completed"]

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert caplog.text.count("armed during the wind-down") == 1


def test_woke_during_sleep_waits_then_shares_one_wake_and_keeps_new_audio(monkeypatch, tmp_path):
    async def scenario():
        voice, mic, _ = idle_listener(tmp_path, None)
        h, runner, call, _, sleeping, rested = resting_runner(monkeypatch, voice)
        visit = asyncio.create_task(runner.run_slot(h.slot.task))
        await sleeping.wait()
        assert await call.post(UTTERANCE) == "woke"
        move = runner.prewake.current
        runner._prewake()   # a repeated notification cannot add another move
        await asyncio.sleep(0)
        assert move.started_at is None and "wake" not in h.robot.calls
        assert runner.slot is h.slot and not visit.done()
        mic.chunks.append(np.full(512, 0.02, np.float32))
        voice._read()
        rested.set()
        await visit
        await move.wait()
        assert h.robot.calls.count("wake") == 1
        assert h.robot.calls.index("sleep") < h.robot.calls.index("restore_media") < h.robot.calls.index("wake")
        assert await runner.prewake.take() is move
        assert len(voice.take_wake_audio()) == 1   # old wake slot's _finish must not discard the next caller
        await runner.prewake.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("status", ["aborted", "not_found"])
def test_other_final_statuses_listen_only_in_terminal_rest(monkeypatch, status):
    async def scenario():
        h, runner, call, _, sleeping, rested = resting_runner(monkeypatch)
        runner.slot = h.slot
        h.slot.on_wind_down = runner._sync_wake
        runner._sync_wake()
        await h.slot._advance(status)
        assert not call.armed   # a status alone cannot end dose work or a spoken closing line
        end = asyncio.create_task(h.slot._shutdown("test", status=None))
        await sleeping.wait()
        assert call.armed and not h.slot.done
        rested.set()
        await end
    asyncio.run(scenario())


@pytest.mark.parametrize("error", [SessionLost(status=409), AppUnreachable("offline")])
def test_failed_final_status_never_arms_early(monkeypatch, error):
    async def scenario():
        h, runner, call, _, sleeping, rested = resting_runner(monkeypatch)
        runner.slot = h.slot
        h.slot.on_wind_down = runner._sync_wake
        runner._sync_wake()

        async def failed(*args):
            raise error
        h.app.task_status = failed
        end = asyncio.create_task(h.slot._shutdown("test", status="aborted"))
        await sleeping.wait()
        assert not call.armed and not h.slot.final_status_posted
        rested.set()
        await end
    asyncio.run(scenario())


@pytest.mark.parametrize("guard", ["suspended", "wake_off", "quiet", "stopping", "family", "dose"])
def test_wind_down_keeps_existing_wake_guards(monkeypatch, guard):
    async def scenario():
        h, runner, call, ear, sleeping, rested = resting_runner(monkeypatch)
        visit = asyncio.create_task(runner.run_slot(h.slot.task))
        await sleeping.wait()
        if guard == "suspended":
            runner.voice = SimpleNamespace(suspended=True)
        elif guard == "wake_off":
            call.heartbeat({**ALLOWED, "wake_call": False})
        elif guard == "quiet":
            h.slot.wake_listening = False
            h.slot.state = "CHECKIN"   # false-wake quiet window is still an open visit
        elif guard == "stopping":
            runner.stopping.set()
        elif guard == "family":
            runner.slot = runner_module.family_call.CallSession.__new__(runner_module.family_call.CallSession)
        else:
            h.slot.wake_listening = False
        runner._sync_wake()
        assert not ear.wants_audio()
        rested.set()
        await visit
    asyncio.run(scenario())


def test_live_read_is_drained_before_listener_resumes(tmp_path):
    """Cancellation of to_thread(get_audio) must not create a second SDK reader at the handover."""
    async def scenario():
        h = Chat()
        voice, _, _ = idle_listener(tmp_path, None)
        entered, release = threading.Event(), threading.Event()
        counts = [0, 0]
        lock = threading.Lock()

        def read():
            with lock:
                counts[0] += 1
                counts[1] = max(counts)
            try:
                entered.set()
                assert release.wait(5)
                return np.zeros(640, np.float32), 16000
            finally:
                with lock:
                    counts[0] -= 1

        h.robot.get_audio = read
        voice.robot = h.robot
        voice.suspend()
        h.live._run_blocking = asyncio.to_thread
        worker = asyncio.create_task(h.live._mic_loop())
        await until(entered.is_set)

        async def handover():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            voice.resume()

        ending = asyncio.create_task(handover())
        try:
            await asyncio.sleep(0.02)
            assert not ending.done() and voice.suspended
            assert voice._read() is None and counts[0] == 1
        finally:
            release.set()
            await ending
        assert voice._read() is not None
        assert counts == [0, 1]
    asyncio.run(scenario())


def test_next_task_poll_waits_for_the_slot_even_after_woke(monkeypatch):
    async def scenario():
        h, runner, call, _, sleeping, rested = resting_runner(monkeypatch)
        polls = []
        async def next_task(wait):
            polls.append(h.slot.done)
            assert runner.slot is None and h.slot.done
            runner.stopping.set()
            return None
        h.app.tasks_next = next_task
        loop = asyncio.create_task(runner._task_loop())
        await sleeping.wait()
        await call.post(UTTERANCE)
        await asyncio.sleep(0)
        assert not polls and not h.slot.done
        rested.set()
        await loop
        assert polls == [True]
        move = await runner.prewake.take()
        await move.wait()
        assert h.robot.calls.count("wake") == 1
        await runner.prewake.close()
    asyncio.run(scenario())


def test_cancelling_wind_down_drains_sleep_and_never_restarts_it_against_prewake(monkeypatch):
    async def scenario():
        h, runner, call, _, sleeping, rested = resting_runner(monkeypatch)
        visit = asyncio.create_task(runner.run_slot(h.slot.task))
        await sleeping.wait()
        await call.post(UTTERANCE)
        move = runner.prewake.current
        runner.stopping.set()
        visit.cancel()
        await asyncio.sleep(0)
        assert not visit.done() and not h.slot.sleep_move.cancelled()
        assert "wake" not in h.robot.calls
        rested.set()
        await asyncio.gather(visit, return_exceptions=True)
        await move.wait()
        assert h.robot.calls.count("sleep") == 1
        assert h.robot.calls.count("wake") == 1
        assert h.robot.calls.index("sleep") < h.robot.calls.index("wake")
        # Process shutdown owns the unleased wake and rests only after that wake ends.
        await runner.prewake.close()
        assert h.robot.calls.count("sleep") == 2
        assert h.robot.calls[-1] == "sleep"
    asyncio.run(scenario())
