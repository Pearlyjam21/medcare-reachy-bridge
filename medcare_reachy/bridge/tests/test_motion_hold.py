"""Settings motion and runner admission share one thread-safe owner."""
import ast
import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from medcare_reachy import service as service_module
from medcare_reachy.bridge.runner import Runner
from medcare_reachy.bridge.tests.fakes import FakeRobot


@pytest.fixture
def show(monkeypatch):
    robot = FakeRobot()
    runner = Runner(app=None, robot=robot, clips=None, stream=None)
    service = service_module.BridgeService.__new__(service_module.BridgeService)
    service._lock, service._runner = threading.Lock(), runner
    workers = []

    class Thread:
        def __init__(self, *, target, **kwargs):
            self.target = target
            workers.append(self)

        def start(self):
            pass  # The test controls when the worker finishes.

    monkeypatch.setattr(service_module.threading, "Thread", Thread)
    monkeypatch.setattr(service_module.time, "sleep", lambda seconds: None)
    return service, runner, robot, workers


def test_express_blocks_leasing_until_worker_finishes(show):
    service, runner, robot, workers = show
    calls = []
    task = {"task_id": "queued", "reason": "checkin", "wake": True}

    class App:
        async def tasks_current(self):
            calls.append("current")
            return None

        async def tasks_next(self, wait):
            calls.append("lease")
            return task

    async def visit(received):
        assert received is task
        assert robot.calls[-1] == "sleep"
        calls.append("visit")
        runner.stopping.set()
        return SimpleNamespace(result="completed")

    runner.app, runner._run_slot = App(), visit

    async def scenario():
        service.express("joy", None)
        loop = asyncio.create_task(runner._task_loop())
        for _ in range(20):   # polling goes on during the hold: the task is leased, its visit waits
            await asyncio.sleep(0.01)
        assert calls == ["current", "lease"]
        assert runner.motion_busy() == "express"
        workers[0].target()
        await asyncio.wait_for(loop, 2)
        assert calls == ["current", "lease", "visit"]

    asyncio.run(scenario())


def test_second_express_creates_no_second_thread(show):
    service, runner, robot, workers = show
    service.express(None, None)
    with pytest.raises(service_module.ServiceBusy):
        service.express("joy", None)
    assert len(workers) == 1
    workers[0].target()
    assert runner.motion_busy() is None
    service.express("joy", None)
    assert len(workers) == 2
    workers[1].target()


def test_worker_exception_releases_motion(show, monkeypatch):
    service, runner, robot, workers = show

    def fail():
        raise RuntimeError("simulated wake failure")

    monkeypatch.setattr(robot, "wake", fail)
    service.express(None, None)
    workers[0].target()
    assert runner.motion_busy() is None
    assert runner.hold_motion("next")
    runner.release_motion()


def test_thread_start_failure_releases_motion(show, monkeypatch):
    service, runner, robot, workers = show

    def fail(**kwargs):
        raise RuntimeError("cannot start thread")

    monkeypatch.setattr(service_module.threading, "Thread", fail)
    with pytest.raises(RuntimeError):
        service.express(None, None)
    assert runner.motion_busy() is None


@pytest.mark.parametrize("entry", ["run_slot", "run_call"])
def test_direct_session_entries_wait_for_motion(show, entry):
    service, runner, robot, workers = show
    started = []

    async def visit(task):
        started.append(task)
        return task

    setattr(runner, "_" + entry, visit)

    async def scenario():
        service.express(None, None)
        session = asyncio.create_task(getattr(runner, entry)({"task_id": "queued"}))
        await asyncio.sleep(0)
        assert started == []
        workers[0].target()
        await asyncio.wait_for(session, 2)
        assert len(started) == 1

    asyncio.run(scenario())


def test_an_inflight_poll_does_not_refuse_express(show):
    """The runner long-polls for tasks almost all the time (up to 25 s at a time): a poll must not make the body
    language test busy. A task the poll returns meanwhile waits for the hold (test_express_blocks_leasing_...)."""
    service, runner, robot, workers = show

    async def scenario():
        polling = asyncio.Event()

        async def current():
            polling.set()
            await asyncio.Event().wait()

        runner.app = SimpleNamespace(tasks_current=current)
        loop = asyncio.create_task(runner._task_loop())
        await polling.wait()
        assert service.express(None, None)["status"] == "started"
        assert runner.motion_busy() == "express" and len(workers) == 1
        workers[0].target()
        assert runner.motion_busy() is None
        loop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop

    asyncio.run(scenario())


def test_late_wake_answer_cannot_move_during_express(show):
    service, runner, robot, workers = show
    service.express(None, None)
    runner._prewake()
    assert runner.prewake.current is None
    assert robot.calls == []
    workers[0].target()


def test_existing_prewake_refuses_express(show):
    service, runner, robot, workers = show
    runner.prewake.current = object()
    with pytest.raises(service_module.ServiceBusy):
        service.express(None, None)
    assert workers == []


def test_external_motion_hold_has_one_reader():
    root = Path(__file__).resolve().parents[2]
    readers = []
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_bytes())
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(fn):
                    if (isinstance(node, ast.Attribute) and node.attr == "_motion_holder"
                            and isinstance(node.ctx, ast.Load)):
                        readers.append((path.name, fn.name))
    assert readers == [("runner.py", "motion_busy")]


def test_two_settings_threads_cannot_both_hold_motion():
    runner = Runner(app=None, robot=FakeRobot(), clips=None, stream=None)
    ready = threading.Barrier(3)
    results = []

    def acquire(name):
        ready.wait(timeout=2)
        results.append(runner.hold_motion(name))

    threads = [threading.Thread(target=acquire, args=(name,)) for name in ("one", "two")]
    for thread in threads:
        thread.start()
    ready.wait(timeout=2)
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert sorted(results) == [False, True]
    runner.release_motion()
