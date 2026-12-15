"""Family calls release all their work and let the runner accept the next task."""

import asyncio

import pytest

from medcare_reachy.bridge.runner import Runner
from medcare_reachy.bridge.tests.fakes import FakeClips, FakeStream
from medcare_reachy.bridge.tests.test_family_call import World, clip_wav
from medcare_reachy.bridge.tests.test_live import inline, until


def test_task_polling_continues_after_a_real_family_call(monkeypatch):
    async def scenario():
        world = World(live_audio=False)
        requests = []

        async def current():
            requests.append("current")
            return world.task

        async def next_task(wait):
            requests.append("next")
            runner.stopping.set()

        world.app.tasks_current = current
        world.app.tasks_next = next_task
        runner = Runner(app=world.app, robot=world.robot, clips=FakeClips(), stream=FakeStream(),
                        run_blocking=inline)
        monkeypatch.setattr("medcare_reachy.bridge.runner.family_call.CallSession",
                            lambda *args, **kwargs: world.session)
        await runner._task_loop()
        assert world.session.done and world.session.outcome == "no_audio"
        assert requests == ["current", "next"]

    asyncio.run(scenario())


def test_closing_line_starts_only_after_the_delayed_announcement_is_cancelled():
    async def scenario():
        world = World()
        fetched, cancelled, closing = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def clip(key, language):
            if key == "opening":
                fetched.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            else:
                assert cancelled.is_set(), "the old opening can still overtake the closing line"
                closing.set()
                return clip_wav()

        world.app.speech_clip = clip
        running = asyncio.create_task(world.session.run())
        await until(lambda: world.json_sent())
        world.socket.serve({"type": "announce", "clip": {"id": "speech", "key": "opening"}})
        await asyncio.wait_for(fetched.wait(), 2)
        world.socket.serve({"type": "end", "speech_text": "Call ended.",
                            "clip": {"id": "speech", "key": "closing"}})
        assert await asyncio.wait_for(running, 2) == "ended"
        assert closing.is_set()
        assert {"type": "said"} not in world.json_sent()

    asyncio.run(scenario())


@pytest.mark.parametrize("ending", ["end", "disconnect", "stop", "cancel"])
def test_pending_announcement_is_cancelled_before_the_call_finishes(ending):
    async def scenario():
        world = World()
        fetched, finished = asyncio.Event(), asyncio.Event()

        async def delayed_clip(key, language):
            fetched.set()
            try:
                await asyncio.Event().wait()
                return clip_wav()
            finally:
                finished.set()

        world.app.speech_clip = delayed_clip
        running = asyncio.create_task(world.session.run())
        await until(lambda: world.json_sent())
        world.socket.serve({"type": "announce", "clip": {"id": "speech", "key": "late"}})
        await asyncio.wait_for(fetched.wait(), 2)
        if ending == "end":
            world.socket.serve({"type": "end"})
        elif ending == "disconnect":
            world.socket.drop()
        elif ending == "stop":
            world.session.stop("stop_all")
        else:
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        assert finished.is_set(), "the clip fetch outlived the family call"
        assert world.session._saying == 0
        assert {"type": "said"} not in world.json_sent()

    asyncio.run(scenario())
