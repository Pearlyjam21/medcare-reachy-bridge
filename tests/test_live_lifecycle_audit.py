"""Regressions for the complete chat's pending endings and audio lifecycle."""

import asyncio
import ast
from pathlib import Path

import pytest

from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.tests.test_runner import HeartbeatApp, heartbeat_runner
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat, checkin_live
from medcare_reachy.bridge.tests.test_medicine_handoff import FakeLiveChat as HandoffChat
from medcare_reachy.bridge.tests.test_live import Chat, delta, until
from medcare_reachy.bridge.live import ROBOT_ERROR


@pytest.fixture(autouse=True)
def live_models(monkeypatch):
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: Path("stt"))


def test_explicit_false_heartbeat_retracts_a_pending_medicine_ending():
    h = checkin_live(FakeLiveChat())
    app = HeartbeatApp({"task_due": True, "task_due_handoff": True})
    runner = heartbeat_runner(app)
    runner.slot = h.slot

    async def scenario():
        await runner.heartbeat_once()
        assert h.slot.medicine_wanted and h.slot.medicine_handoff
        app.response = {"task_due": False}
        await runner.heartbeat_once()
        assert not h.slot.medicine_wanted
        assert h.slot.medicine_at is None and not h.slot.medicine_handoff
        assert h.slot._companion_ending(h.clock.monotonic()) is None

    asyncio.run(scenario())


def test_legacy_heartbeat_without_due_does_not_retract_and_new_due_gets_a_new_wait():
    h = checkin_live(FakeLiveChat())
    app = HeartbeatApp({"task_due": True})
    runner = heartbeat_runner(app)
    runner.slot = h.slot

    async def scenario():
        await runner.heartbeat_once()
        first = h.slot.medicine_at
        app.response = {}
        await runner.heartbeat_once()
        assert h.slot.medicine_wanted and h.slot.medicine_at == first
        app.response = {"task_due": False}
        await runner.heartbeat_once()
        h.clock.t += 5
        app.response = {"task_due": True, "task_due_handoff": True}
        await runner.heartbeat_once()
        assert h.slot.medicine_wanted and h.slot.medicine_handoff
        assert h.slot.medicine_at == h.clock.monotonic() > first

    asyncio.run(scenario())


def test_an_already_selected_medicine_ending_cannot_be_changed_by_a_later_heartbeat(monkeypatch):
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.001)
    chat = HandoffChat(block=True)
    h = checkin_live(chat)
    chat.during = lambda: h.slot.medicine_due(handoff=True)
    stop = chat.stop

    def stop_then_retract(*args, **kwargs):
        stop(*args, **kwargs)
        h.slot.medicine_due(due=False)

    chat.stop = stop_then_retract
    h.tick()
    assert h.slot.medicine_handoff
    assert h.slot.outcomes["checkin"] == "medicine"


def test_a_refused_audio_push_ends_live_instead_of_reporting_a_reply_as_heard():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        refused = asyncio.Event()

        def push(samples):
            refused.set()
            return False

        chat.robot.push_audio = push
        chat.socket.serve(delta(samples=16000))
        await asyncio.wait_for(refused.wait(), 2)
        await until(lambda: task.done(), seconds=1)
        outcome = await task
        assert outcome.kind == "fallback" and outcome.reason == ROBOT_ERROR
        assert {"type": "playing"} not in chat.sent()
        assert "stop_live_audio" in chat.robot.calls

    asyncio.run(scenario())


@pytest.mark.parametrize("finish", ["quiet", "cap"])
def test_an_ordinary_due_medicine_waits_for_the_streamed_reply_to_finish(monkeypatch, finish):
    monkeypatch.setattr(session_module, "LIVE_POLL_SECONDS", 0.001)
    chat = HandoffChat(block=True)
    h = checkin_live(chat)

    async def scenario():
        quiet = asyncio.Event()
        chat.reply_quiet = lambda seconds: quiet.is_set()
        chat.during = lambda: h.slot.medicine_due(handoff=False)
        running = asyncio.create_task(h.slot.tick())
        try:
            await until(lambda: chat.runs)
            await asyncio.sleep(0.01)
            assert not chat.stops, "the medicine ending cut the reply before its tail arrived"
            if finish == "quiet":
                quiet.set()
            else:
                h.clock.t += session_module.MEDICINE_WAIT_SECONDS
            await asyncio.wait_for(running, 2)
            assert chat.stops[0][0] == "medicine"
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    asyncio.run(scenario())


def _assert_medicine_reply_wait_owner(source):
    tree = ast.parse(source)
    for method in ast.walk(tree):
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(method):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "reply_quiet"):
                assert method.name == "_medicine_reply_waiting", "second medicine reply-wait owner"


def test_medicine_reply_wait_has_one_owner_and_guard_rejects_a_duplicate():
    source = Path(session_module.__file__).read_text(encoding="utf-8")
    _assert_medicine_reply_wait_owner(source)
    with pytest.raises(AssertionError, match="second medicine reply-wait owner"):
        _assert_medicine_reply_wait_owner(source + "\ndef copied_rule(chat):\n    return chat.reply_quiet(1)\n")
