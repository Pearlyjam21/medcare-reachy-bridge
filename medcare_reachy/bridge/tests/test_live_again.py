"""A live chat that drops starts again; today's text chat is the last resort (the owner's decision, 13 Dec 2026)."""
import ast
from pathlib import Path

import pytest

from medcare_reachy.bridge import live_again
from medcare_reachy.bridge.live import LiveOutcome
from medcare_reachy.bridge.tests.test_session_live import (   # noqa: F401  (its autouse fixtures too)
    OPENING, FakeLiveChat, checkin_live, quick_polls, voice_detector)


class Chats:
    """One FakeLiveChat per outcome, in order; the last one again when there are no more."""

    def __init__(self, *outcomes):
        self.chats = [FakeLiveChat(outcome) for outcome in outcomes]
        self.made = []

    def factory(self, *args):
        self.made.append(self.chats[min(len(self.made), len(self.chats) - 1)])
        return self.made[-1]


DROPPED = LiveOutcome("fallback", "robot_error", None)
GOODBYE = LiveOutcome("ended", "goodbye", "c9")


@pytest.mark.parametrize("reason", ["robot_error", "disconnected", "connect_failed", "no_audio", "no_answer", "error",
                                    "detector_failed", "live_unavailable", "live_closed", "live_busy"])
def test_a_dropped_live_chat_goes_on_as_a_live_chat(reason):
    chats = Chats(LiveOutcome("fallback", reason, None), GOODBYE)
    h = checkin_live(chats)
    h.tick()
    assert [len(chat.runs) for chat in chats.chats] == [1, 1]
    assert not h.app.named("conversation_start")                 # never the text chat
    assert h.slot.outcomes == {"live": "ended", "checkin": "goodbye"} and h.slot.state == "WIND_DOWN"
    assert h.voice.handovers == ["suspend", "resume"]            # the microphone stays with the live chats


def test_the_conversation_the_server_kept_for_the_text_chat_is_ended_first():
    h = checkin_live(Chats(LiveOutcome("fallback", "live_closed", "c7"), GOODBYE))
    h.tick()
    assert h.app.named("conversation_end") == [("conversation_end", "c7", "stopped")]
    assert h.slot.chat_id is None and not h.app.named("conversation_start")


def test_a_gpt_live_that_stays_out_of_reach_leaves_the_text_chat():
    chats = Chats(LiveOutcome("fallback", "live_unavailable", None))
    h = checkin_live(chats)
    h.tick()
    assert len(chats.made) == 1 + len(live_again.PAUSES)
    assert len(h.app.named("conversation_start")) == 1 and h.speaker.said[-1] == OPENING
    assert h.slot.outcomes == {"live": "live_unavailable"}


@pytest.mark.parametrize("reason", sorted(live_again.TEXT_ONLY))
def test_what_a_new_live_chat_cannot_put_right_goes_to_the_text_chat_at_once(reason):
    chats = Chats(LiveOutcome("fallback", reason, None))
    h = checkin_live(chats)
    h.tick()
    assert len(chats.made) == 1 and len(h.app.named("conversation_start")) == 1


def test_a_stop_while_it_waits_starts_no_new_chat():
    chats = Chats(DROPPED, GOODBYE)
    h = checkin_live(chats)
    chats.chats[0].during = lambda: h.slot.stop("stop_all")
    h.tick()
    assert len(chats.made) == 1 and not h.app.named("conversation_start")
    assert h.slot.outcomes == {"live": "stopped", "checkin": "stopped"}


def test_a_chat_that_ran_steadily_starts_the_tries_over():
    again = live_again.LiveAgain()
    for _ in live_again.PAUSES:
        assert again.pause("disconnected", 1.0) is not None
    assert again.pause("disconnected", 1.0) is None
    assert again.pause("disconnected", live_again.STEADY_SECONDS) is not None


def test_starting_a_live_chat_again_has_one_owner():
    bridge = Path(live_again.__file__).parent
    readers = [path.name for path in sorted(bridge.glob("*.py")) if any(
        isinstance(node, (ast.Name, ast.Attribute)) and getattr(node, "attr", getattr(node, "id", "")) in
        {"TEXT_ONLY", "PAUSES", "STEADY_SECONDS"} for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))))]
    assert readers == ["live_again.py"]
