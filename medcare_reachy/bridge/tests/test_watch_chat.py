"""Short replies share the dose watch, never its claim or camera responsibilities."""

import asyncio

import pytest

from medcare_reachy.bridge.app_client import NotAuthorised
from medcare_reachy.bridge.session import DONE_GRACE
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_session_intake import clip, spoken_clips, wav_bytes


def watching(**flags):
    h = Harness(make_task([dose(1)], microphone=True, **{"checkin": True, **flags}),
                voice=True, speaker=True)
    h.find_patient()
    h.verify_and_prompt()
    h.speaker.said.clear()
    return h


async def settle(h, *, blocked=False):
    # Immediate fake I/O only. All deliberately blocked operations use Events below.
    for _ in range(20):
        await asyncio.sleep(0)
    if not blocked:
        assert h.slot.watch_chat.task is None
        assert not h.slot.watch_chat.end_tasks


async def words(h, text, *, blocked=False):
    h.voice.watch_words = text
    await h.slot.tick()
    await settle(h, blocked=blocked)


def test_watch_starts_once_says_each_reply_and_ends_once_on_leaving():
    h = watching()
    h.app.replies = [{"speech_text": "First reply."}, {"speech_text": "Second reply."}]

    async def scenario():
        await words(h, "Hello there")
        await words(h, "How are you?")
        assert len(h.app.named("watch_start")) == 1
        assert h.app.companion_starts == [False]
        assert [call[2] for call in h.app.named("conversation_turn")] == ["Hello there", "How are you?"]
        assert h.speaker.said == ["First reply.", "Second reply."]
        assert h.voice.max_holds == 1 and h.voice.holds == 0
        assert h.slot.state == "WATCHING"
        assert not h.app.named("conversation_end")
        h.slot._go("WIND_DOWN")
        await h.slot.watch_chat.stop()
        await h.slot.watch_chat.stop()
        await settle(h)
        assert h.app.named("conversation_end") == [("conversation_end", "c1", "finished")]

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal", ["risk", "end"])
def test_terminal_reply_is_said_and_stops_replies_for_the_visit(terminal):
    h = watching()
    h.app.replies = [{"speech_text": "Please ask for help.", terminal: True}]

    async def scenario():
        await words(h, "I need help")
        await words(h, "More words")
        assert h.speaker.said == ["Please ask for help."]
        assert len(h.app.named("conversation_turn")) == 1
        assert h.slot.watch_chat.disabled
        if terminal == "risk":
            assert h.slot.outcomes["checkin"] == "risk"
            assert not h.slot._may_chat()
        else:
            assert h.slot._may_chat()
        h.slot._after_last_dose()
        assert h.slot.state == ("WIND_DOWN" if terminal == "risk" else "CHECKIN")
        await h.slot.watch_chat.stop()
        await settle(h)
        assert h.app.named("conversation_end") == [("conversation_end", "c1", "finished")]
        h.slot._go("WATCHING")   # a later dose must not restart watch replies
        await words(h, "Next dose")
        assert len(h.app.named("watch_start")) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("where", ["conversation_start", "conversation_turn"])
@pytest.mark.parametrize("error", [NotAuthorised(status=403, detail="checkin_consent_required"),
                                    RuntimeError("offline")])
def test_an_error_disables_watch_replies_without_failing_the_dose(where, error, caplog):
    h = watching()
    h.app.fail[where] = [error]

    async def scenario():
        await words(h, "Hello")
        await words(h, "Still here")
        assert h.slot.state == "WATCHING" and not h.slot.done
        assert h.speaker.said == []
        assert len(h.app.named("conversation_start")) == 1
        assert len([r for r in caplog.records if "watch replies stopped" in r.message]) == 1
        await h.slot.watch_chat.stop()
        await settle(h)
        assert len(h.app.named("conversation_end")) == (where == "conversation_turn")

    asyncio.run(scenario())


@pytest.mark.parametrize("flags", [{"checkin": False}, {"checkin": True}])
def test_no_consent_or_no_listening_means_no_turn(flags):
    h = watching(**flags)
    if flags["checkin"]:
        h.slot.task["microphone"] = False

    async def scenario():
        await words(h, "Hello")
        assert not h.app.named("conversation_start")
        assert not h.app.named("conversation_turn")

    asyncio.run(scenario())


def test_camera_ticks_while_reply_waits_and_only_newest_pending_words_are_sent():
    h = watching()

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        turn = h.app.conversation_turn

        async def blocked(*args):
            entered.set()
            await release.wait()
            return await turn(*args)

        h.app.conversation_turn = blocked
        await words(h, "First", blocked=True)
        await asyncio.wait_for(entered.wait(), 1)
        task = h.slot.watch_chat.task
        h.see(identity_status="verified", frame_seq=42)
        await words(h, "Older pending", blocked=True)
        await words(h, "Newest pending", blocked=True)
        assert h.slot._latest()["frame_seq"] == 42
        assert h.slot.watch_chat.task is task
        assert h.voice.watch_words == "Newest pending"
        release.set()
        await settle(h)
        await h.slot.tick()
        await settle(h)
        assert [call[2] for call in h.app.named("conversation_turn")] == ["First", "Newest pending"]
        await h.slot.watch_chat.stop()

    asyncio.run(scenario())


def test_claim_cancels_inflight_reply_and_keeps_family_confirmation():
    h = watching()

    async def scenario():
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def blocked(*args):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        h.app.conversation_turn = blocked
        await words(h, "Hello", blocked=True)
        await asyncio.wait_for(entered.wait(), 1)
        h.voice.say()
        await h.slot.tick()
        assert cancelled.is_set()
        assert h.slot.done_at is not None and h.clips.played[-1] == "thanks"
        assert not h.speaker.said
        h.clock.t += DONE_GRACE
        await h.slot.tick()
        assert h.slot.state == "AWAIT_FAMILY"
        assert h.slot.outcomes[1] == "needs_confirm"
        await settle(h)
        assert h.app.named("conversation_end") == [("conversation_end", "c1", "finished")]

    asyncio.run(scenario())


def test_claim_words_never_start_a_watch_chat():
    h = watching()

    async def scenario():
        h.voice.say()
        await h.slot.tick()
        h.clock.t += DONE_GRACE
        await h.slot.tick()
        assert h.slot.state == "AWAIT_FAMILY"
        assert not h.app.named("conversation_turn")
        assert not h.app.named("conversation_start")

    asyncio.run(scenario())


@pytest.mark.parametrize("ending", ["recorded", "stop", "state_change"])
def test_every_watch_exit_cancels_reply_and_closes_chat(ending):
    h = watching()

    async def scenario():
        entered = asyncio.Event()

        async def blocked(*args):
            entered.set()
            await asyncio.Future()

        h.app.conversation_turn = blocked
        await words(h, "Hello", blocked=True)
        await asyncio.wait_for(entered.wait(), 1)
        if ending == "recorded":
            h.see(recorded={"status": "taken"})
            await h.slot.tick()
        elif ending == "stop":
            h.slot.stop("stopped")
            await h.slot.tick()
        else:
            h.slot._go("MED_PROMPT")
            await h.slot.watch_chat.stop()
        assert h.slot.watch_chat.task is None
        await settle(h)
        assert h.app.named("conversation_end") == [("conversation_end", "c1", "finished")]

    asyncio.run(scenario())


@pytest.mark.parametrize("available", [True, False])
def test_watch_reply_uses_live_clip_or_text_fallback_with_listener_held(available):
    h = watching()
    h.app.replies = [{"speech_text": "Stay comfortable.", "clip": clip("watch-reply")}]
    if available:
        h.app.speech["watch-reply"] = wav_bytes()
    play, say = h.robot.play_clip, h.speaker.say

    def held_play(*args, **kwargs):
        assert h.voice.holds == 1
        return play(*args, **kwargs)

    def held_say(*args, **kwargs):
        assert h.voice.holds == 1
        return say(*args, **kwargs)

    h.robot.play_clip, h.speaker.say = held_play, held_say

    async def scenario():
        await words(h, "Please stay")
        assert h.app.named("speech_clip") == [("speech_clip", "watch-reply", "zh-TW")]
        assert bool(spoken_clips(h)) == available
        assert h.speaker.said == ([] if available else ["Stay comfortable."])
        assert h.voice.holds == 0
        await h.slot.watch_chat.stop()

    asyncio.run(scenario())


def test_slow_end_does_not_delay_claim_thanks():
    h = watching()

    async def scenario():
        ending, release = asyncio.Event(), asyncio.Event()
        end = h.app.conversation_end

        async def blocked(*args):
            ending.set()
            await release.wait()
            return await end(*args)

        h.app.conversation_end = blocked
        await words(h, "Hello")
        h.voice.say()
        await asyncio.wait_for(h.slot.tick(), 1)
        assert h.clips.played[-1] == "thanks"   # said at once, before the slow /end is even under way
        await asyncio.sleep(0)                   # the /end is its own task: it starts on the next loop turn
        assert ending.is_set()
        assert h.slot.watch_chat.task is None
        task, = h.slot.watch_chat.end_tasks
        assert not task.done()
        await h.slot.watch_chat.stop()   # repeated stop must not cancel or duplicate /end
        release.set()
        await asyncio.wait_for(task, 1)
        await h.slot.watch_chat.stop()
        await settle(h)
        assert h.app.named("conversation_end") == [("conversation_end", "c1", "finished")]

    asyncio.run(scenario())


@pytest.mark.parametrize("inflight", [False, True])
@pytest.mark.parametrize("end_fails", [False, True])
def test_cancel_alone_finishes_reply_and_ends_once(inflight, end_fails):
    h = watching()

    async def scenario():
        ends = []

        async def end(chat_id, reason):
            ends.append((chat_id, reason))
            if end_fails:
                raise RuntimeError("offline")

        async def blocked(*args):
            await asyncio.Future()

        h.app.conversation_end = end
        if inflight:
            h.app.conversation_turn = blocked
        await words(h, "Hello", blocked=inflight)
        h.slot.watch_chat.cancel()
        h.slot.watch_chat.cancel()
        await settle(h)   # cancel needs no later stop/poll to finish its work
        assert ends == [("c1", "finished")]
        assert h.slot.watch_chat.chat_id is None
        await h.slot.watch_chat.stop()
        await settle(h)
        assert ends == [("c1", "finished")]

    asyncio.run(scenario())


def test_watch_chat_start_has_one_owner():
    import ast
    from pathlib import Path
    from medcare_reachy.bridge import watch_chat

    owners = []
    for path in Path(watch_chat.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "conversation_start"
                    and any(kw.arg == "watch" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                            for kw in node.keywords)):
                owners.append(path.name)
    assert owners == ["watch_chat.py"]
