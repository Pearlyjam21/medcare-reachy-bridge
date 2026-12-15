import ast
import asyncio
import gc
from pathlib import Path

import pytest

from medcare_reachy.bridge import background_tasks
from medcare_reachy.bridge.background_tasks import track_task


def test_pending_task_is_retained_until_completion_before_later_callbacks():
    async def scenario():
        owned = set()
        release = asyncio.Event()

        async def work():
            await release.wait()
            return "finished"

        task = asyncio.create_task(work(), name="live-say")
        track_task(task, owned)
        seen = []
        task.add_done_callback(lambda completed: seen.append(completed not in owned))
        assert owned == {task}
        await asyncio.sleep(0)
        assert owned == {task} and not task.done()
        release.set()
        assert await task == "finished"
        assert task.get_name() == "live-say"
        assert not owned and seen == [True]

    asyncio.run(scenario())


def test_cancel_before_first_step_still_removes_task_and_runs_later_callback():
    async def scenario():
        owned = set()
        started = []

        async def work():
            started.append(True)

        task = asyncio.create_task(work())
        track_task(task, owned)
        seen = []
        task.add_done_callback(lambda completed: seen.append(completed.cancelled()))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not started and not owned and seen == [True]

    asyncio.run(scenario())


def test_failure_is_removed_but_not_silently_consumed():
    async def scenario():
        owned = set()
        failure = RuntimeError("speaker failed")
        errors = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _loop, context: errors.append(context))

        async def work():
            raise failure

        task = asyncio.create_task(work())
        track_task(task, owned)
        await asyncio.sleep(0)  # work fails
        await asyncio.sleep(0)  # registration's done callback runs
        assert not owned
        del task
        gc.collect()
        assert len(errors) == 1 and errors[0]["exception"] is failure

    asyncio.run(scenario())


def test_already_completed_future_keeps_ensure_future_semantics():
    async def scenario():
        owned = set()
        future = asyncio.get_running_loop().create_future()
        future.set_result("posted")
        task = asyncio.ensure_future(future)
        assert task is future
        track_task(task, owned)
        assert owned == {future}
        await asyncio.sleep(0)
        assert not owned and await future == "posted"

    asyncio.run(scenario())


def _assert_task_registration_owner(sources):
    owners = []
    for name, source in sources.items():
        for node in ast.walk(ast.parse(source)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_done_callback" and node.args
                    and isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "discard"):
                owners.append(name)
    assert owners == ["background_tasks.py"], f"second task registration owner: {owners}"


def test_background_task_registration_has_one_owner_and_guard_rejects_a_duplicate():
    root = Path(background_tasks.__file__).parent
    sources = {str(path.relative_to(root)): path.read_text(encoding="utf-8")
               for path in root.rglob("*.py") if "tests" not in path.parts}
    _assert_task_registration_owner(sources)
    sources["copied.py"] = "def copied(task, owned):\n    owned.add(task)\n    task.add_done_callback(owned.discard)\n"
    with pytest.raises(AssertionError, match="second task registration owner"):
        _assert_task_registration_owner(sources)
