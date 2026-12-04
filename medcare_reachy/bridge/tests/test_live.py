"""Live voice check-ins on the robot (bridge/live.py, spec 2026-10-12 F1): the WebSocket to the server's GPT-Live
relay, the microphone frames, the playback queue and its jitter buffer, flush, Reachy's own lines through the same
queue, the playing/idle reports and how a chat ends; and the companion chat (spec 2026-10-12 companion session):
the voice detector and its speech signals, the spoken opening and a stop with a last line."""

import asyncio
import json
import logging
import sys
import time
import types
import wave

import numpy as np
import pytest

from medcare_reachy.bridge import __version__, live
from medcare_reachy.bridge.live import (
    BLOCK_SAMPLES, FRAME_SAMPLES, IDLE_QUIET_BLOCKS, JITTER_START_SECONDS, MAX_SECONDS, MIC_BACKLOG_FRAMES,
    POLL_SECONDS, READY_TIMEOUT, RATE, SAY_TAIL_BLOCKS, SPEECH_ECHO_GUARD_SECONDS, SPEECH_SIGNAL_GAP_SECONDS, LiveChat, LiveOutcome, Player,
    SpeechStart)
from medcare_reachy.bridge.speech import chunks
from medcare_reachy.bridge.lines import LineCache
from medcare_reachy.bridge.tests.fakes import (
    FakeApp, FakeClock, FakeLines, FakeRobot, FakeSocket, FakeSpeaker, make_task, refuse_stat)
from medcare_reachy.bridge.voice import MIN_SILENCE_SECONDS, MIN_SPEECH_SECONDS, VAD_WINDOW

HELP = "我很担心您。请马上拨打一一九。"   # a 'say' line, as the server sends it (Simplified, for Matcha)
OPENING = "王奶奶，今天感觉怎么样？想跟我聊聊吗？"   # the companion relay's opening, in the voice's characters
LAST_LINE = "该吃药啰，我们等一下再聊。"             # a last line for stop(say=...), like the medicine line
REST = "我先休息一下，有需要再叫我哦。"                 # the rest line for stop(say=...)
REPEAT = "不好意思，我刚刚没听清楚，可以再说一次吗？"   # a 'say' line with reason "repeat"


def pcm(seconds, level=8000):
    """GPT-Live's voice as the server forwards it: PCM16 mono at 16 kHz, at a steady level."""
    return np.full(int(round(seconds * RATE)), level, dtype="<i2").tobytes()


def mic_chunk(first=0.25, second=-0.5, count=256):
    """What the SDK's get_audio_sample() gives: (count, 2) float32 at 16 kHz."""
    return np.column_stack([np.full(count, first, np.float32), np.full(count, second, np.float32)]), 16000


async def inline(fn, *args):
    return fn(*args)


async def no_wait(seconds):
    await asyncio.sleep(0)   # the speaker's clock runs as fast as the test lets it


async def until(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0)


class Chat:
    """A LiveChat on fakes: the server's end of the socket, the robot and Reachy's voice."""

    def __init__(self, connect_error=None, live_audio=True, speaker=True, speech_start=None, lines=None):
        self.clock = FakeClock()
        self.app = FakeApp(make_task([], reason="checkin", checkin=True), self.clock)
        self.robot = FakeRobot()
        self.robot.live_audio = live_audio
        self.speaker = FakeSpeaker(available=speaker)
        self.socket = FakeSocket(stamp=lambda: self.robot.blocks)
        self.connected = []
        self.connect_error = connect_error
        self.detector = speech_start
        self.live = LiveChat(self.app, self.robot, self.speaker, connect=self._connect, clock=self.clock.monotonic,
                             sleep=no_wait, run_blocking=inline, speech_start=speech_start, lines=lines)

    async def _connect(self, url, headers):
        self.connected.append((url, headers))
        if self.connect_error is not None:
            raise self.connect_error
        return self.socket

    def start(self):
        return asyncio.create_task(self.live.run("task-1", "zh-TW"))

    async def ready(self, conversation_id="c9", **fields):
        await until(lambda: self.socket.json_sent())
        self.socket.serve({"type": "ready", "conversation_id": conversation_id, **fields})
        await until(lambda: self.live.conversation_id == conversation_id)

    def sent(self):
        return self.socket.json_sent()


def run(scenario):
    return asyncio.run(scenario())


def delta(level=8000, samples=1600):
    """One of GPT-Live's deltas as the server forwards it: 1600 samples (100 ms, 5 whole speaker blocks), as all 8,330
    measured in the A/B chats were."""
    return np.full(samples, level, dtype="<i2").tobytes()


def play_out(player, now, fades=False):
    """Every block the player gives until it has nothing more that may play at `now`."""
    blocks = []
    while True:
        block, kind = player.block(now, fades=fades)
        if kind is None:
            return blocks
        blocks.append((block, kind))


# ── the playback queue ───────────────────────────────────────────────────
def test_gpt_live_voice_waits_until_300_ms_are_queued():
    player = Player()
    player.add_live(pcm(0.28), now=0.0)
    assert player.block(0.0)[1] is None                  # 280 ms: still buffering
    player.add_live(pcm(0.02), now=0.01)
    block, kind = player.block(0.01)
    assert kind == "live" and len(block) == BLOCK_SAMPLES and np.all(block == 8000)
    assert player.target == JITTER_START_SECONDS and player.underruns == 0


def test_the_end_of_a_reply_plays_once_nothing_more_comes_for_300_ms():
    player = Player()
    player.add_live(pcm(0.1), now=0.0)
    assert player.block(0.29)[1] is None
    assert [kind for _, kind in play_out(player, 0.3)] == ["live"] * 5


def test_each_underrun_makes_the_buffer_200_ms_longer_up_to_1_s():
    player, now, targets = Player(), 0.0, []
    for _ in range(6):
        player.add_live(pcm(1.2), now)                   # more than any target: plays at once
        targets.append(round(player.target, 2))
        assert len(play_out(player, now)) == 60          # 1.2 s in 20 ms blocks, until it runs dry
        now += 0.4                                       # the next frame comes 0.4 s after it ran dry
    assert targets == [0.3, 0.5, 0.7, 0.9, 1.0, 1.0]
    assert player.underruns == 5


def test_a_new_reply_after_a_pause_is_no_underrun():
    player = Player()
    player.add_live(pcm(0.5), 0.0)
    play_out(player, 0.0)
    player.add_live(pcm(0.5), 2.0)                       # the patient spoke meanwhile
    assert player.target == JITTER_START_SECONDS and player.underruns == 0


def test_flush_drops_everything_and_the_voice_buffers_again():
    player = Player()
    player.add_live(pcm(0.5), 0.0)
    assert player.block(0.0)[1] == "live"
    player.flush()
    assert player.queued == 0 and player.block(0.0)[1] is None
    player.add_live(pcm(0.2), 0.0)
    assert player.block(0.0)[1] is None


def test_reachys_own_line_plays_at_once_and_after_what_came_before_it():
    player = Player()
    player.add_live(pcm(0.4), 0.0)
    player.add_say(np.full(800, 4000, np.int16), still=True)
    blocks = play_out(player, 0.0)
    assert [kind for _, kind in blocks] == ["live"] * 20 + ["still"] * 3
    assert np.all(blocks[-1][0][:160] == 4000) and np.all(blocks[-1][0][160:] == 0)
    alone = Player()
    alone.add_say(np.full(320, 4000, np.int16), still=False)
    assert alone.block(0.0)[1] == "say"                  # no buffering for Reachy's own voice


def test_finish_plays_what_is_left_without_waiting():
    player = Player()
    player.add_live(pcm(0.1), 0.0)
    assert player.block(0.0)[1] is None
    player.finish()
    assert len(play_out(player, 0.0)) == 5


def test_an_odd_byte_count_keeps_the_whole_samples():
    player = Player()
    player.add_live(b"\x10\x00\x20\x00\x30", 0.0)
    assert player.queued == 2


# ── a chat on a fake server ──────────────────────────────────────────────
def test_the_chat_connects_with_the_robot_key_and_says_start_first():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await until(lambda: chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", None, False)
    assert chat.connected == [("ws://app:8001/api/device/conversations/live", {"Authorization": "Bearer rdv1.token"})]
    assert chat.sent()[0] == {"type": "start", "task_id": "task-1", "language": "zh-TW", "rate": 16000,
                              "bridge_version": __version__, "features": ["react", "footing"]}
    assert chat.robot.calls[0] == "start_live_audio" and chat.robot.calls[-1] == "stop_live_audio"
    assert chat.socket.closed


def test_the_microphone_goes_out_in_40_ms_frames_of_its_first_channel_once_ready():
    async def scenario():
        chat = Chat()
        chat.robot.mic.extend([mic_chunk()] * 5)                  # heard before 'ready': nobody to send it to
        task = chat.start()
        await until(lambda: not chat.robot.mic)
        await chat.ready()
        chat.robot.mic.extend([mic_chunk()] * 10)                 # 2,560 samples: 4 frames
        await until(lambda: len(chat.socket.frames_sent()) == 4)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    frames = chat.socket.frames_sent()
    assert [len(frame) for frame in frames] == [FRAME_SAMPLES * 2] * 4
    assert all(np.all(np.frombuffer(frame, "<i2") == 8192) for frame in frames)   # 0.25 of the first channel
    assert chat.live.frames_sent == 4 and outcome.conversation_id == "c9"
    assert chat.live.frames_dropped == chat.live.mic_stalls == 0       # a steady link drops nothing


class StallingSocket(FakeSocket):
    """A link that stalls (Wi-Fi): while `stalled`, the next microphone frame's send waits until `released` is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stalled = self.blocked = False
        self.released = asyncio.Event()

    async def send(self, data):
        if self.stalled and isinstance(data, bytes):
            self.blocked = True
            await self.released.wait()
            self.stalled = False
        return await super().send(data)


def numbered(n):
    """One 40 ms microphone frame whose samples carry `n` (n * 128 as PCM16), to tell the frames apart."""
    return mic_chunk(first=n / 256, count=FRAME_SAMPLES)


def test_after_a_stalled_link_only_the_newest_second_of_the_microphone_goes_out(caplog):
    """0.18.4: the microphone is read on while a send stalls; at most MIC_BACKLOG_SECONDS waits, the oldest frames go
    (frames_dropped), so the server never gets the whole backlog in one burst."""
    async def scenario():
        chat = Chat()
        chat.socket = StallingSocket(stamp=lambda: chat.robot.blocks)
        task = chat.start()
        await chat.ready()
        chat.socket.stalled = True
        chat.robot.mic.append(numbered(1))                            # its send stalls
        await until(lambda: chat.socket.blocked)
        chat.robot.mic.extend(numbered(n) for n in range(2, 77))      # 3 s heard meanwhile
        # The last get_audio may have returned while its shielded read is still handing the chunk back.
        # Release the link after the microphone loop has processed all 75 frames, not merely read the last one.
        await until(lambda: not chat.robot.mic and chat.live.frames_dropped == 50)
        chat.clock.t += 3.0                                           # the send blocked that long
        chat.socket.released.set()
        await until(lambda: len(chat.socket.frames_sent()) == 1 + MIC_BACKLOG_FRAMES)
        chat.robot.mic.append(numbered(77))                           # the link is back: every frame goes
        await until(lambda: len(chat.socket.frames_sent()) == 2 + MIC_BACKLOG_FRAMES)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.live"):
        chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False) and MIC_BACKLOG_FRAMES == 25
    levels = [int(np.frombuffer(frame, "<i2")[0]) // 128 for frame in chat.socket.frames_sent()]
    assert levels == [1, *range(52, 78)]                              # the oldest 50 of the backlog never went
    assert (chat.live.frames_sent, chat.live.frames_dropped, chat.live.mic_stalls) == (27, 50, 1)
    assert any("27 microphone frames sent, 50 dropped (1 stalled sends)" in r.getMessage() for r in caplog.records)


def test_gpt_live_voice_plays_after_300_ms_in_20_ms_blocks():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.2))
        await until(lambda: chat.robot.blocks > 100)              # many speaker ticks later
        assert chat.robot.pushed == []                            # 200 ms: still buffering
        chat.socket.serve(pcm(0.1))
        await until(lambda: len(chat.robot.pushed) == 15)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert all(len(block) == BLOCK_SAMPLES for block in chat.robot.pushed)
    assert len(chat.robot.heard()) == 15 * BLOCK_SAMPLES and np.all(chat.robot.heard() == 8000)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)


def test_reachy_reports_playing_at_its_first_sound_and_idle_after_0_6_s_of_quiet():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    sent = chat.sent()
    assert sent.count({"type": "playing"}) == 1 and sent.count({"type": "idle"}) == 1
    assert chat.socket.stamp_of({"type": "playing"}) == chat.robot.pushed_at[0]       # the first block with sound
    assert chat.socket.stamp_of({"type": "idle"}) == chat.robot.pushed_at[-1] + IDLE_QUIET_BLOCKS
    assert len(chat.robot.pushed) == 20
    assert [call for call in chat.robot.calls if call.startswith("gesture")] == ["gesture:speak", "gesture:None"]


def test_flush_drops_the_queue_and_clears_the_speaker_at_once():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(2.0))
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.socket.serve({"type": "flush"})
        await until(lambda: {"type": "idle"} in chat.sent())
        blocks = chat.robot.blocks
        await until(lambda: chat.robot.blocks > blocks + 100)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert "clear_live_audio" in chat.robot.calls
    assert len(chat.robot.pushed) < 100                                    # far less than the 2 s queued
    assert max(chat.robot.pushed_at) <= chat.robot.cleared_at              # nothing played after the clear
    assert chat.sent().index({"type": "playing"}) < chat.sent().index({"type": "idle"})
    assert chat.live.player.queued == 0


def test_reachys_own_line_follows_the_voice_before_it_and_gpt_live_never_talks_over_it():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk"})
        chat.socket.serve(pcm(0.4, level=3000))                    # GPT-Live after the line: never played
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    assert chat.speaker.synthesised == chunks(HELP)                        # one chunk at a time
    heard = chat.robot.heard()
    heard = heard[heard != 0]
    line = len(HELP) * RATE // 100                                         # FakeSpeaker: 10 ms per character
    assert list(heard) == [8000] * 6400 + [8192] * line                    # all of it, before run() returned
    assert chat.live.dropped_audio == 1
    gestures = [call for call in chat.robot.calls if call.startswith("gesture")]
    assert gestures[:2] == ["gesture:speak", "gesture:None"]               # still for the help line
    assert "gesture:speak" not in gestures[1:]


def hearing_microphone(chat):
    """The robot's microphone as it is in production: every read gives a frame's worth of sound."""
    chat.robot.get_audio = lambda: mic_chunk(count=FRAME_SAMPLES)


def test_the_help_line_after_a_risk_end_plays_out_although_the_server_closes_the_socket_at_once():
    """0.18.4 review: the server sends `end` (risk) and closes the socket straight away; the microphone's sender ends
    then, and the final drain must still play the whole help line (it watched the sender instead of the play loop)."""
    async def scenario():
        chat = Chat()
        hearing_microphone(chat)
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk"})
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        chat.socket.drop(1000)
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    assert chat.live._mic_closed                                           # the sender did end on the closed socket
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(HELP)                  # the whole help line, before run() returned


def test_the_microphone_sends_silence_while_reachy_says_its_own_line_and_just_after():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": "好的。", "reason": "still_there"})
        await until(lambda: chat.robot.pushed)                     # the line is playing
        chat.robot.mic.extend([mic_chunk()] * 5)
        await until(lambda: len(chat.socket.frames_sent()) == 2)
        silent = list(chat.socket.frames_sent())
        last = chat.robot.pushed_at[-1]
        await until(lambda: chat.robot.blocks > last + SAY_TAIL_BLOCKS)
        chat.robot.mic.extend([mic_chunk()] * 5)
        await until(lambda: len(chat.socket.frames_sent()) == 4)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat, silent

    chat, silent = run(scenario)
    assert all(not np.any(np.frombuffer(frame, "<i2")) for frame in silent)
    assert all(np.all(np.frombuffer(frame, "<i2") == 8192) for frame in chat.socket.frames_sent()[2:])
    assert [call for call in chat.robot.calls if call.startswith("gesture")][:1] == ["gesture:speak"]


@pytest.mark.parametrize("message, expected", [
    ({"type": "fallback", "reason": "live_disabled", "conversation_id": None},
     LiveOutcome("fallback", "live_disabled", None)),
    ({"type": "end", "reason": "silence", "risk": False}, LiveOutcome("ended", "silence", None)),
])
def test_the_server_can_end_or_fall_back_before_ready(message, expected):
    async def scenario():
        chat = Chat()
        task = chat.start()
        await until(lambda: chat.sent())
        chat.socket.serve(message)
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == expected and chat.socket.frames_sent() == []


@pytest.mark.parametrize("conversation_id", ["c9", None])
def test_a_fallback_after_ready_continues_the_same_conversation(conversation_id):
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "fallback", "reason": "live_ended", "conversation_id": conversation_id})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "live_ended", "c9")
    assert chat.robot.calls[-1] == "stop_live_audio"


def test_a_dropped_connection_plays_what_is_queued_and_falls_back_to_a_new_chat():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.1))                                # less than the buffer: waits
        chat.socket.drop(1006)
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "disconnected", None)        # the server ends c9 on the drop (C2)
    assert len(chat.robot.heard()) == 5 * BLOCK_SAMPLES                    # played out: nothing more could come


@pytest.mark.parametrize("code, reason", [(4401, "not_authorised"), (4403, "consent_required"), (4409, "live_busy")])
def test_a_refused_chat_falls_back_with_the_servers_close_code(code, reason):
    async def scenario():
        chat = Chat()
        task = chat.start()
        await until(lambda: chat.sent())
        chat.socket.drop(code)
        return await task

    assert run(scenario) == LiveOutcome("fallback", reason, None)


def test_a_socket_that_does_not_open_falls_back_at_once():
    async def scenario():
        chat = Chat(connect_error=OSError("connection refused"))
        return chat, await chat.start()

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "connect_failed", None)
    assert chat.robot.calls == ["start_live_audio", "stop_live_audio"]


def test_without_a_speaker_the_chat_falls_back_without_connecting():
    async def scenario():
        chat = Chat(live_audio=False)
        return chat, await chat.start()

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "no_audio", None)
    assert chat.connected == [] and chat.robot.calls == ["start_live_audio"]


def test_no_answer_to_start_falls_back_and_tells_the_server():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await until(lambda: chat.sent())
        chat.clock.t += READY_TIMEOUT
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "no_answer", None)
    assert chat.sent()[-1] == {"type": "end", "reason": "no_answer"} and chat.socket.closed


def test_stop_ends_the_chat_at_once_and_drops_what_is_queued():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(2.0))
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.live.stop("stop_all")
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "stop_all", "c9")
    assert chat.sent()[-1] == {"type": "end", "reason": "stop_all"}
    assert {"type": "idle"} not in chat.sent()                             # the robot said why itself
    assert "clear_live_audio" in chat.robot.calls and len(chat.robot.pushed) < 100
    assert chat.robot.calls[-2:] == ["gesture:None", "stop_live_audio"]


def stop_in_the_drain(chat, reason):
    """Make stop() arrive once the chat has begun draining what is queued."""
    drain = chat.live._drain

    async def stopping():
        chat.live.stop(reason)
        await drain()

    chat.live._drain = stopping


@pytest.mark.parametrize("message, expected", [
    ({"type": "fallback", "reason": "live_ended", "conversation_id": "c9"},
     LiveOutcome("ended", "stop_all", "c9")),
    ({"type": "end", "reason": "goodbye", "risk": False}, LiveOutcome("ended", "stop_all", "c9")),
    ({"type": "end", "reason": "risk", "risk": True}, LiveOutcome("ended", "stop_all", "c9", True)),
])
def test_a_stop_during_the_final_drain_still_ends_the_chat(message, expected):
    async def scenario():
        chat = Chat()
        stop_in_the_drain(chat, "stop_all")
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.1))
        chat.socket.serve(message)
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == expected
    assert chat.robot.calls[-1] == "stop_live_audio" and chat.socket.closed


def test_a_speaker_that_cannot_be_cleared_never_breaks_a_flush():
    async def scenario():
        chat = Chat()
        chat.robot.clear_error = RuntimeError("clear_player failed")
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(2.0))
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.socket.serve({"type": "flush"})
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9")
    assert chat.live.player.queued == 0 and chat.robot.calls[-1] == "stop_live_audio"


def test_a_speaker_that_cannot_be_cleared_never_breaks_a_robot_ending():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.robot.push_error = RuntimeError("push_buffer failed")
        chat.robot.clear_error = RuntimeError("clear_player failed")
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "robot_error", None)
    assert chat.sent()[-1] == {"type": "end", "reason": "robot_error"}
    assert "clear_live_audio" in chat.robot.calls and chat.robot.calls[-1] == "stop_live_audio"


def test_a_chat_the_server_never_ends_stops_after_max_seconds():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.clock.t += MAX_SECONDS
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "max_length", "c9")
    assert chat.sent()[-1] == {"type": "end", "reason": "max_length"}


def test_a_broken_speaker_ends_the_live_chat_and_falls_back_to_a_new_one():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.robot.push_error = RuntimeError("push_buffer failed")
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("fallback", "robot_error", None)        # the server ends c9 on the robot's end
    assert chat.sent()[-1] == {"type": "end", "reason": "robot_error"}


def test_messages_it_does_not_know_are_ignored():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve("not json")
        chat.socket.serve({"type": "state", "reachy": "speaking"})
        chat.socket.serve({"type": "say", "speech_text": "", "reason": "risk"})   # nothing to say
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)
    assert chat.speaker.synthesised == []


def test_without_gestures_reachy_keeps_still():
    async def scenario():
        chat = Chat()
        chat.live.gestures = False
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert not [call for call in chat.robot.calls if call.startswith("gesture")]


# ── the companion chat: speech signals, the opening, a last line ─────────
class FakeSpeechStart:
    """SpeechStart stand-in: speech begins at a frame at least half full scale after a quieter one (the VAD's onset).
    `fed` keeps the level of every frame it was given, as the chat gave it."""

    def __init__(self):
        self.fed = []
        self._speech = False

    @property
    def speaking(self):
        return self._speech

    def accept(self, samples):
        assert samples.dtype == np.float32 and len(samples) == FRAME_SAMPLES
        level = round(float(np.max(np.abs(samples))), 2)
        self.fed.append(level)
        began = level >= 0.5 and not self._speech
        self._speech = level >= 0.5
        return began


async def hear(chat, level):
    """The microphone hears one 40 ms frame at `level` (its first channel), and the chat has taken it in."""
    count = len(chat.detector.fed)
    chat.robot.mic.append(mic_chunk(first=level, count=FRAME_SAMPLES))
    await until(lambda: len(chat.detector.fed) == count + 1)


def said(text):
    """How many samples FakeSpeaker makes of a line said through the chat's say path (10 ms per character)."""
    return sum(len(piece) for piece in chunks(text)) * RATE // 100


def faded_in(level):
    """The first live.FADE_SAMPLES of a sound at `level` that comes back after a forced cut (0.18.8), as heard."""
    return list(np.round(level * live.FADE_IN).astype(int))


def faded_out(level):
    """The last live.FADE_SAMPLES of GPT-Live's voice at `level` that runs dry inside a block (0.18.8), as heard."""
    return list(np.round(level * live.FADE_OUT).astype(int))


def kept_wav(path, seconds, level=16000, rate=RATE, channels=1):
    """A kept line in the live voice (bridge/lines.py): PCM16 at `rate`, `seconds` long, every sample at `level`
    (16000 at 16 kHz comes back as 16000 exactly through read_wav, to_pcm and the speaker)."""
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.full(int(round(seconds * rate)) * channels, level, "<i2").tobytes())
    return path


def fake_sherpa(monkeypatch):
    """sherpa_onnx as SpeechStart uses it (it is not installed here); returns the list of VoiceActivityDetectors built.
    `speech[i]` is what is_speech_detected() answers after window i; every fourth window ends a segment."""
    built = []

    class VadModelConfig:
        def __init__(self):
            self.silero_vad = types.SimpleNamespace()
            self.sample_rate = None

    class VoiceActivityDetector:
        def __init__(self, config, buffer_size_in_seconds):
            self.config, self.buffer = config, buffer_size_in_seconds
            self.windows, self.speech, self.segments, self.popped = [], [], [], 0
            built.append(self)

        def accept_waveform(self, samples):
            self.windows.append(np.array(samples))
            if len(self.windows) % 4 == 0:
                self.segments.append(types.SimpleNamespace(samples=np.zeros(VAD_WINDOW, np.float32)))

        def is_speech_detected(self):
            index = len(self.windows) - 1
            return index < len(self.speech) and self.speech[index]

        def empty(self):
            return not self.segments

        def pop(self):
            self.segments.pop(0)
            self.popped += 1

    module = types.ModuleType("sherpa_onnx")
    module.VadModelConfig, module.VoiceActivityDetector = VadModelConfig, VoiceActivityDetector
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    return built


def test_the_voice_detector_is_the_listeners_vad_and_says_where_speech_begins(tmp_path, monkeypatch):
    built = fake_sherpa(monkeypatch)
    (tmp_path / "silero_vad.onnx").write_bytes(b"x")
    detector = SpeechStart(tmp_path)
    vad, = built
    silero = vad.config.silero_vad
    assert silero.model == str(tmp_path / "silero_vad.onnx")
    assert (silero.min_silence_duration, silero.min_speech_duration, silero.max_speech_duration) == (
        MIN_SILENCE_SECONDS, MIN_SPEECH_SECONDS, 8.0)
    assert (vad.config.sample_rate, vad.buffer) == (16000, 30)
    vad.speech = [False, False, True, True, True, False, True]       # after each window: speech begins at 2 and 6
    frame = np.full(FRAME_SAMPLES, 0.1, np.float32)                   # 640 samples: 1.25 of the VAD's windows
    assert [detector.accept(frame) for _ in range(6)] == [False, False, True, False, False, True]
    assert len(vad.windows) == 7 and all(len(window) == VAD_WINDOW for window in vad.windows)
    assert np.all(np.concatenate(vad.windows) == np.float32(0.1))
    assert vad.popped == 1 and vad.segments == []                     # its finished segments never pile up


def test_the_opening_is_said_in_reachys_own_voice_before_anything_else():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        task = chat.start()
        await chat.ready(speech_text=OPENING)
        for _ in range(3):
            await hear(chat, 0.75)                                    # the patient talks over the greeting
        await until(lambda: len(chat.robot.heard()) >= said(OPENING))
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)
    assert chat.speaker.synthesised == chunks(OPENING)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(OPENING)          # the opening, and nothing else
    assert all(not np.any(np.frombuffer(frame, "<i2")) for frame in chat.socket.frames_sent())
    assert chat.detector.fed == [0.0] * 3                             # the detector hears what the server gets
    assert {"type": "speech"} not in chat.sent() and chat.live.last_speech_at is None
    assert [call for call in chat.robot.calls if call.startswith("gesture")][:1] == ["gesture:speak"]


def test_speech_goes_to_the_server_when_the_patient_begins_to_speak_never_on_reachys_own_sound():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        task = chat.start()
        await chat.ready()
        seen = []

        async def onset():
            await hear(chat, 0.75)
            seen.append((chat.sent().count({"type": "speech"}), chat.live.last_speech_at))
            await hear(chat, 0.25)

        await onset()                                                 # 1000.0: the patient begins to speak
        chat.clock.t += SPEECH_SIGNAL_GAP_SECONDS                     # (the gap never holds a signal back below)
        chat.socket.serve(pcm(0.4))                                   # GPT-Live answers: Reachy makes sound
        await until(lambda: chat.robot.pushed)
        await onset()                                                 # 1001.0: its own voice, heard back
        await until(lambda: len(chat.robot.pushed) == 20)
        chat.clock.t += SPEECH_ECHO_GUARD_SECONDS - 0.05
        await onset()                                                 # 1001.7: just under the guard: still its echo
        chat.clock.t += 0.05
        await onset()                                                 # 1001.75: at the guard: the patient again
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat, seen

    chat, seen = run(scenario)
    assert (SPEECH_ECHO_GUARD_SECONDS, SPEECH_SIGNAL_GAP_SECONDS) == (0.75, 1.0)
    assert seen[:3] == [(1, 1000.0)] * 3
    assert seen[3] == (2, pytest.approx(1001.0 + SPEECH_ECHO_GUARD_SECONDS))
    assert chat.detector.fed == [0.75, 0.25] * 4                      # it hears every frame: only the signal waits
    assert len(chat.socket.frames_sent()) == 8


def test_a_failing_voice_detector_is_logged_once_and_the_chat_goes_on(caplog):
    class Failing(FakeSpeechStart):
        def accept(self, samples):
            super().accept(samples)
            raise RuntimeError("detector broke")

    async def scenario():
        chat = Chat(speech_start=Failing())
        task = chat.start()
        await chat.ready()
        await hear(chat, 0.75)
        chat.robot.mic.append(mic_chunk(first=0.0, count=FRAME_SAMPLES))   # the chat still sends what the mic hears
        await until(lambda: len(chat.socket.frames_sent()) == 2)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    with caplog.at_level("WARNING"):
        chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)    # not a robot_error fallback
    assert chat.detector.fed == [0.75]                                # not called again after the failure
    assert {"type": "speech"} not in chat.sent() and len(chat.socket.frames_sent()) == 2
    assert [r.levelname for r in caplog.records if "voice detector" in r.getMessage()] == ["WARNING"]


def test_speech_goes_to_the_server_at_most_once_a_second():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        task = chat.start()
        await chat.ready()
        await hear(chat, 0.75)                                        # at 1000.0: signalled
        await hear(chat, 0.25)
        chat.clock.t += 0.5
        await hear(chat, 0.75)                                        # at 1000.5: heard, not signalled
        middle = (chat.sent().count({"type": "speech"}), chat.live.last_speech_at)
        await hear(chat, 0.25)
        chat.clock.t += 0.5
        await hear(chat, 0.75)                                        # at 1001.0: a second after the signal
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat, middle

    chat, middle = run(scenario)
    assert middle == (1, 1000.5)
    assert chat.sent().count({"type": "speech"}) == 2 and chat.live.last_speech_at == 1001.0


def test_a_companion_chat_has_no_length_limit_on_the_robot():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready(speech_text=OPENING)
        chat.clock.t += MAX_SECONDS
        await asyncio.sleep(3 * POLL_SECONDS)                         # the chat looks at its limits meanwhile
        going_on = not task.done()
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, going_on, await task

    chat, going_on, outcome = run(scenario)
    assert going_on and outcome == LiveOutcome("ended", "goodbye", "c9", False)
    assert {"type": "end", "reason": "max_length"} not in chat.sent()


def test_stop_with_a_last_line_lets_reachy_finish_its_sentence_then_says_the_line():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))                                   # GPT-Live's sentence
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.live.stop("medicine", say=LAST_LINE)
        chat.socket.serve(pcm(0.4, level=3000))                       # after the stop: never played
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "medicine", "c9")
    assert chat.speaker.synthesised == chunks(LAST_LINE)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8000] * 6400 + [8192] * said(LAST_LINE)   # all of both, in that order
    assert [message for message in chat.sent() if message["type"] == "end"] == [{"type": "end", "reason": "medicine"}]
    assert chat.socket.stamp_of({"type": "end", "reason": "medicine"}) < chat.robot.pushed_at[20]   # sent at once
    assert "clear_live_audio" not in chat.robot.calls
    assert chat.robot.calls[-2:] == ["gesture:None", "stop_live_audio"]


def test_a_last_line_plays_out_although_the_server_closes_the_socket_after_the_robots_end():
    """0.18.4 review: after stop(say=...) the server answers the robot's `end` by closing the socket; with the
    microphone hearing, the last line still plays whole."""
    async def scenario():
        chat = Chat()
        hearing_microphone(chat)
        task = chat.start()
        await chat.ready()
        chat.live.stop("medicine", say=LAST_LINE)
        await until(lambda: {"type": "end", "reason": "medicine"} in chat.sent())
        chat.socket.drop(1000)
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "medicine", "c9")
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(LAST_LINE)


# ── Reachy's lines from their kept copies in the live voice (bridge/lines.py) ───
def test_a_say_with_a_kept_clip_plays_the_live_voices_copy_in_pieces_under_the_say_rules(tmp_path):
    lines = FakeLines()
    lines.files["helpline"] = (kept_wav(tmp_path / "helpline.wav", 2.5), "k1")
    pieces = []

    async def scenario():
        chat = Chat(lines=lines)
        add_say = chat.live.player.add_say
        chat.live.player.add_say = lambda samples, still: pieces.append((len(samples), still)) or add_say(samples, still)
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))                                         # GPT-Live's sentence first
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk",
                           "clip": {"id": "helpline", "key": "k1"}})
        chat.socket.serve(pcm(0.4, level=3000))                             # GPT-Live after the line: never played
        await until(lambda: chat.live.dropped_audio == 1)                   # the line is being said
        chat.robot.mic.extend([mic_chunk()] * 5)                            # the microphone meanwhile
        await until(lambda: len(chat.socket.frames_sent()) == 2)
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    assert chat.speaker.synthesised == [] and lines.refreshed == []        # not Matcha, nothing to fetch
    assert pieces == [(16000, True), (16000, True), (8000, True)]          # about a second each, said still
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8000] * 6400 + [16000] * 40000      # after GPT-Live, whole, before run() returned
    assert all(not np.any(np.frombuffer(frame, "<i2")) for frame in chat.socket.frames_sent())   # the microphone muted
    gestures = [call for call in chat.robot.calls if call.startswith("gesture")]
    assert gestures[:2] == ["gesture:speak", "gesture:None"] and "gesture:speak" not in gestures[1:]   # still


def test_the_opening_comes_from_the_kept_copy_when_the_servers_key_matches(tmp_path):
    lines = FakeLines()
    lines.files["opening"] = (kept_wav(tmp_path / "opening.wav", 1.2), "k1")

    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart(), lines=lines)
        task = chat.start()
        await chat.ready(speech_text=OPENING, clip={"id": "opening", "key": "k1"})
        for _ in range(3):
            await hear(chat, 0.75)                                          # the patient talks over the greeting
        await until(lambda: len(chat.robot.heard()) >= 19200)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)
    assert chat.speaker.synthesised == [] and lines.refreshed == []
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [16000] * 19200                        # the copy, and nothing else
    assert all(not np.any(np.frombuffer(frame, "<i2")) for frame in chat.socket.frames_sent())
    assert chat.detector.fed == [0.0] * 3
    assert {"type": "speech"} not in chat.sent() and {"type": "playing"} in chat.sent()
    assert [call for call in chat.robot.calls if call.startswith("gesture")][:1] == ["gesture:speak"]


@pytest.mark.parametrize("kept_key", [None, "old"])
def test_a_missing_or_outdated_copy_means_matcha_now_and_a_fetch_for_next_time(tmp_path, kept_key):
    lines = FakeLines()
    if kept_key:
        lines.files["opening"] = (kept_wav(tmp_path / "opening.wav", 1.0), kept_key)

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready(speech_text=OPENING, clip={"id": "opening", "key": "new"})
        await until(lambda: len(chat.robot.heard()) >= said(OPENING))
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert chat.speaker.synthesised == chunks(OPENING) and lines.refreshed == [["opening"]]
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(OPENING)


def test_a_kept_copy_plays_even_when_matcha_is_off(tmp_path):
    lines = FakeLines()
    lines.files["repeat"] = (kept_wav(tmp_path / "repeat.wav", 0.5), "k1")

    async def scenario():
        chat = Chat(speaker=False, lines=lines)
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": REPEAT, "reason": "repeat",
                           "clip": {"id": "repeat", "key": "k1"}})
        await until(lambda: len(chat.robot.heard()) >= 8000)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [16000] * 8000 and chat.speaker.synthesised == []


@pytest.mark.parametrize("matcha", [True, False])
def test_a_kept_copy_that_cannot_be_read_is_logged_once_then_matcha_says_the_line_or_it_is_lost(tmp_path, caplog,
                                                                                                 matcha):
    lines = FakeLines()
    (tmp_path / "repeat.wav").write_bytes(b"not a wav")
    lines.files["repeat"] = (tmp_path / "repeat.wav", "k1")

    def warned():
        return any("could not be read" in r.getMessage() for r in caplog.records)

    async def scenario():
        chat = Chat(speaker=matcha, lines=lines)
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": REPEAT, "reason": "repeat",
                           "clip": {"id": "repeat", "key": "k1"}})
        await until(warned)
        if matcha:
            await until(lambda: len(chat.robot.heard()) >= said(REPEAT))
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.live"):
        chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)
    assert chat.speaker.synthesised == (chunks(REPEAT) if matcha else []) and lines.refreshed == []
    assert [r.levelname for r in caplog.records if "could not be read" in r.getMessage()] == ["WARNING"]
    assert not [r for r in caplog.records if r.levelname == "ERROR"]        # one warning, never a traceback
    assert chat.live._saying == 0                                            # the say window closed once


class BrokenLines(FakeLines):
    """A line cache whose kept() raises: whatever goes wrong in it, a line is never lost and nothing ends."""

    def kept(self, line_id, key=None):
        raise RuntimeError("broken")


@pytest.mark.parametrize("fault", ["folder refused", "cache broken"])
def test_a_help_line_whose_kept_copy_cannot_be_looked_at_is_said_by_matcha_whole_and_still(tmp_path, monkeypatch,
                                                                                          caplog, fault):
    """Spec goal 4 and its anti-goal: a help line is never lost because the marin copy failed to load. The robot
    cannot look into its lines folder (EACCES), or the cache fails some other way: Matcha says the help line, whole
    and still, and the chat ends as the server said, with a warning and never a traceback."""
    if fault == "folder refused":
        async def unchanged(line_id, language, etag=None):
            return "unchanged"

        lines = LineCache(tmp_path, types.SimpleNamespace(line_clip=unchanged), "zh-TW", run_blocking=inline)
        lines.dir.mkdir()
        kept_wav(lines.path("helpline"), 0.5)
        lines.path("helpline").with_suffix(".json").write_text('{"key": "k1"}', encoding="utf-8")
        assert lines.kept("helpline", "k1") is not None
        refuse_stat(monkeypatch, lines.dir)
    else:
        lines = BrokenLines()

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk",
                           "clip": {"id": "helpline", "key": "k1"}})
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        return chat, await task

    with caplog.at_level(logging.WARNING):
        chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    assert chat.speaker.synthesised == chunks(HELP)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(HELP)                    # the whole line, before run() returned
    assert "gesture:speak" not in chat.robot.calls                           # said still
    assert [r.levelname for r in caplog.records if "helpline" in r.getMessage()] == ["WARNING"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# "helpline" as a bare string: the server's field must be a dict; a bare id is stop()'s own form (Task 5), and the
# handlers never pass one on, so the kept copy must not play under just any key
@pytest.mark.parametrize("clip", ["", "helpline", 7, ["helpline"], {"key": "k1"}, {"id": "", "key": "k1"},
                                  {"id": "helpline", "key": 3}, {"id": "helpline"}])
def test_a_clip_field_of_another_shape_leaves_the_line_on_matcha(tmp_path, clip):
    lines = FakeLines()
    lines.files["helpline"] = (kept_wav(tmp_path / "helpline.wav", 0.5), "k1")

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk", "clip": clip})
        await until(lambda: len(chat.robot.heard()) >= said(HELP))
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    assert chat.speaker.synthesised == chunks(HELP) and lines.refreshed == []
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(HELP)


# The same for `ready`: its opening carries the patient's call name, so a copy kept under an old key (the old name)
# must never play because the field came as a bare id
@pytest.mark.parametrize("clip", ["opening", 7, ["opening"], {"key": "k1"}, {"id": "opening"}])
def test_a_ready_clip_field_of_another_shape_leaves_the_opening_on_matcha(tmp_path, clip):
    lines = FakeLines()
    lines.files["opening"] = (kept_wav(tmp_path / "opening.wav", 0.5), "old-name-key")

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready(speech_text=OPENING, clip=clip)
        await until(lambda: len(chat.robot.heard()) >= said(OPENING))
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)
    assert chat.speaker.synthesised == chunks(OPENING) and lines.refreshed == []
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(OPENING)                 # Matcha's, never the kept copy


@pytest.mark.parametrize("quiet", ["inside", "at the end"])
def test_a_quiet_stretch_in_reachys_own_line_is_no_idle_until_the_line_is_over(tmp_path, quiet):
    """`idle` tells the server the robot's speaker is done, and the server's speak() sends the reminder on it: never
    while Reachy's own line is still queued (a kept copy's pause, or quiet at its end, longer than 0.6 s), or that
    audio would be dropped. It comes once the line is over, and the server's audio then plays."""
    samples = {"inside": [16000] * 8000 + [0] * 12800 + [16000] * 8000, "at the end": [16000] * 8000 + [0] * 19200}
    path = tmp_path / "reminder_lead.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(np.array(samples[quiet], "<i2").tobytes())
    lines = FakeLines()
    lines.files["reminder_lead"] = (path, "k1")

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready(speech_text=OPENING, clip={"id": "reminder_lead", "key": "k1"})
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve(pcm(0.4, level=3000))                             # the reminder, sent on that idle
        await until(lambda: np.count_nonzero(chat.robot.heard() == 3000) >= 6400)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    last_block = chat.robot.pushed_at[0] + len(samples[quiet]) // BLOCK_SAMPLES - 1   # the line's last block
    reports = [message["type"] for message in chat.sent() if message["type"] in ("playing", "idle")]
    assert reports[:3] == ["playing", "idle", "playing"]                   # the line, then the reminder
    assert chat.socket.stamp_of({"type": "idle"}) >= last_block
    assert chat.live.dropped_audio == 0 and chat.speaker.synthesised == []
    heard = chat.robot.heard()
    said_by_reachy = 16000 if quiet == "inside" else 8000
    assert list(heard[heard != 0]) == [16000] * said_by_reachy + [3000] * 6400   # the line, then the reminder whole


def test_a_server_flush_during_a_kept_line_cuts_what_is_queued_and_the_rest_still_plays(tmp_path):
    lines = FakeLines()
    lines.files["opening"] = (kept_wav(tmp_path / "opening.wav", 3.0), "k1")

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready(speech_text=OPENING, clip={"id": "opening", "key": "k1"})
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.socket.serve({"type": "flush"})
        await until(lambda: "clear_live_audio" in chat.robot.calls)
        await until(lambda: chat.live._saying == 0 and not chat.live.player.has(live.SAY))   # the rest played
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    heard = chat.robot.heard()
    # Lead 0 (this Chat) is the speaker of 0.18.7: the rest of the line comes back after the cut unfaded
    assert 16000 <= len(heard) < 48000 and np.all(heard == 16000)          # a piece or two cut, the rest heard
    assert chat.robot.pushed_at[-1] > chat.robot.cleared_at               # ... after the flush
    assert chat.sent().index({"type": "playing"}) < chat.sent().index({"type": "idle"})


# ── the real WebSocket client (websockets) ───────────────────────────────
def test_the_websocket_sends_the_robot_key_and_reports_the_servers_close_code():
    from websockets.asyncio.server import serve

    async def scenario():
        seen = {}

        async def handler(connection):
            seen["auth"] = connection.request.headers["Authorization"]
            seen["first"] = await connection.recv()
            await connection.send(json.dumps({"type": "ready", "conversation_id": "c9"}))
            await connection.send(b"\x01\x00\x02\x00")
            await connection.close(4409, "busy")

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            socket = await live.connect_websocket(f"ws://127.0.0.1:{port}/api/device/conversations/live",
                                                  {"Authorization": "Bearer rdv1.token"})
            sent = await socket.send(json.dumps({"type": "start"}))
            received = [await socket.receive(), await socket.receive(), await socket.receive()]
            sent_after = await socket.send(b"\x00\x00")
            await socket.close()
        return seen, sent, received, sent_after, socket.close_code

    seen, sent, received, sent_after, code = asyncio.run(scenario())
    assert seen == {"auth": "Bearer rdv1.token", "first": '{"type": "start"}'}
    assert sent is True and sent_after is False
    assert received == ['{"type": "ready", "conversation_id": "c9"}', b"\x01\x00\x02\x00", None]
    assert code == 4409


def test_a_speaker_loop_that_fell_behind_fills_the_gap_with_silence_instead_of_bursting():
    """13 Oct 2026: a 105-150 ms stall of the loop left the whole chat silent (media.LIVE_PTS_RESYNC_SECONDS)."""
    async def scenario():
        chat = Chat()
        start = chat.clock.t   # the loop's first tick; the fake clock stands still, so its ticks run ahead of it
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(2.0))
        await until(lambda: len(chat.robot.pushed) >= 5)
        blocks = chat.robot.blocks
        # The clock jumps to 150 ms past the loop's next tick (one tick per block pushed so far)
        chat.clock.t = start + blocks * BLOCK_SAMPLES / RATE + 0.15
        await until(lambda: "fill_live_audio" in chat.robot.calls)
        await until(lambda: chat.robot.blocks >= blocks + 3)   # ... and it goes on at its pace, no burst
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert chat.robot.calls.count("fill_live_audio") == 1 and chat.live.late_fills == 1


def test_stop_with_a_last_line_says_it_from_the_kept_copy_at_the_chats_rate(tmp_path):
    lines = FakeLines()
    lines.files["rest"] = (kept_wav(tmp_path / "rest.wav", 0.5, rate=32000, channels=2), "k1")   # an older copy

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))                                         # GPT-Live's sentence
        await until(lambda: len(chat.robot.pushed) >= 5)
        chat.live.stop("patient_left", say=REST, clip="rest")
        chat.socket.serve(pcm(0.4, level=3000))                             # after the stop: never played
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "patient_left", "c9")
    assert chat.speaker.synthesised == [] and lines.refreshed == []
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8000] * 6400 + [16000] * 8000      # the sentence, then 0.5 s at 16 kHz mono
    assert [m for m in chat.sent() if m["type"] == "end"] == [{"type": "end", "reason": "patient_left"}]
    assert chat.socket.stamp_of({"type": "end", "reason": "patient_left"}) < chat.robot.pushed_at[20]   # sent at once
    assert "clear_live_audio" not in chat.robot.calls
    assert chat.robot.calls[-2:] == ["gesture:None", "stop_live_audio"]


def test_stop_with_a_last_line_and_no_kept_copy_says_it_with_matcha_and_fetches_the_copy():
    lines = FakeLines()

    async def scenario():
        chat = Chat(lines=lines)
        task = chat.start()
        await chat.ready()
        chat.live.stop("medicine", say=LAST_LINE, clip="medicine")
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "medicine", "c9")
    assert chat.speaker.synthesised == chunks(LAST_LINE) and lines.refreshed == [["medicine"]]
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(LAST_LINE)


# ── the speaker lead, the reports' outbox, the fades and the stalls (robot app 0.18.8) ──
def speaker_time(clock):
    """The chat's sleep for a test of the speaker lead: only the play loop's sleeps move the fake clock, so the chat's
    time is the speaker's own; every other loop's sleep only yields. It yields first, so what the loop queued for
    the other tasks (a report) goes out before its time moves on."""
    async def sleep(seconds):
        await asyncio.sleep(0)
        task = asyncio.current_task()
        if task is not None and task.get_name() == "live-speaker":
            clock.t += max(0.0, seconds)
    return sleep


class TimelineRobot(FakeRobot):
    """A FakeRobot whose speaker keeps the SDK's timeline as media.ReachyRobot follows it: each block continues the one
    before, afresh after a clear or after a push more than LIVE_PTS_RESYNC_SECONDS behind it. Each push is kept as (the
    clock then, the block's place on that timeline, its peak as PCM16), each clear and each gesture with the clock."""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.next_at, self.timeline, self.clears, self.gestures = clock, None, [], [], []

    def push_audio(self, samples):
        result = super().push_audio(samples)
        now = self.clock.t
        if self.next_at is None or now - self.next_at > live.LIVE_PTS_RESYNC_SECONDS:
            self.next_at = now
        self.timeline.append((now, self.next_at, int(round(float(np.max(np.abs(samples))) * 32768))))
        self.next_at += len(samples) / RATE
        return result

    def clear_live_audio(self):
        self.clears.append(self.clock.t)
        super().clear_live_audio()
        self.next_at = None

    def gesture(self, mode):
        self.gestures.append((self.clock.t, mode))
        super().gesture(mode)

    def sound(self):
        """(pushed at, heard at) of every block with sound (above live.ONSET_LEVEL), in order."""
        return [(at, place) for at, place, level in self.timeline if level > live.ONSET_LEVEL]


def contiguous(timeline):
    """Every block on the SDK's timeline continues the one before it."""
    places = [place for _, place, _ in timeline]
    return all(abs(after - before - live.BLOCK_SECONDS) < 1e-9 for before, after in zip(places, places[1:]))


def lead_chat(lead=live.SPEAKER_LEAD_SECONDS, lines=None):
    """A Chat whose LiveChat has the speaker lead, on a TimelineRobot, with the speaker's own time (speaker_time); the
    socket stamps every message it is sent with the clock."""
    chat = Chat(lines=lines)
    chat.robot = TimelineRobot(chat.clock)
    chat.socket = FakeSocket(stamp=lambda: chat.clock.t)
    chat.live = LiveChat(chat.app, chat.robot, chat.speaker, connect=chat._connect, clock=chat.clock.monotonic,
                         sleep=speaker_time(chat.clock), run_blocking=inline, lines=lines, speaker_lead=lead)
    return chat


def test_with_the_speaker_lead_queued_voice_goes_in_ahead_and_silence_just_in_time():
    """0.18.8: GPT-Live's voice goes into the SDK's player up to the lead ahead of the moment it is heard, so a stall of
    the bridge's loop no longer cuts it; silence only at its moment, so a reply starts as soon as before. The play
    loop's timeline is the SDK's: every block continues the one before."""
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(1.0))
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    chat, outcome = run(scenario)
    assert outcome == LiveOutcome("ended", "goodbye", "c9", False)
    timeline = chat.robot.timeline
    assert contiguous(timeline)
    ahead = [place - at for at, place, level in timeline if level]
    assert len(ahead) == 50 and min(ahead) >= -1e-9 and max(ahead) == pytest.approx(live.SPEAKER_LEAD_SECONDS)
    assert sum(lead > live.SPEAKER_LEAD_SECONDS - 0.01 for lead in ahead) >= 30   # most of it 0.3 s ahead
    assert max(place - at for at, place, level in timeline if not level) <= 1e-9  # silence never ahead
    heard = chat.robot.heard()
    # The whole reply; its last block ran the voice dry, so its end fades out (the speaker cannot tell a reply's end
    # from an underrun; a real reply ends quiet)
    assert len(heard) == 16000 and np.all(heard[:-live.FADE_SAMPLES] == 8000)
    assert list(heard[-live.FADE_SAMPLES:]) == faded_out(8000)


def test_a_speaker_lead_of_0_pushes_every_block_at_its_moment_as_before():
    """0 on the settings page is the speaker of 0.18.7, for an A/B by ear: every block goes in at its own moment."""
    async def scenario():
        chat = lead_chat(lead=0.0)
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.6))
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert contiguous(chat.robot.timeline)
    assert all(abs(place - at) < 1e-9 for at, place, _ in chat.robot.timeline)
    first, last = chat.robot.sound()[0][1], chat.robot.sound()[-1][1]
    assert first - 1e-9 <= chat.socket.stamp_of({"type": "playing"}) <= first + 1e-9
    idle = chat.socket.stamp_of({"type": "idle"})
    assert last + live.IDLE_QUIET_SECONDS - 1e-9 <= idle <= last + live.IDLE_QUIET_SECONDS + live.BLOCK_SECONDS + 1e-9


def test_with_the_speaker_lead_playing_and_idle_tell_what_the_patient_hears():
    """0.18.8: 'playing' and the speaking gesture come when the first block with sound is heard, not when it went in
    ahead; 'idle' IDLE_QUIET_SECONDS after the last one is heard, so the server's own audio sent on 'idle' never lands
    on Reachy's last words."""
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.2, level=60) + pcm(0.6))             # a quiet breath first, then the words
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    (first_at, first_heard), (last_at, last_heard) = chat.robot.sound()[0], chat.robot.sound()[-1]
    assert first_heard - first_at == pytest.approx(0.2)                # the words went in 0.2 s ahead
    playing = chat.socket.stamp_of({"type": "playing"})
    assert first_heard - 1e-9 <= playing <= first_heard + live.BLOCK_SECONDS + 1e-9
    assert [mode for _, mode in chat.robot.gestures] == ["speak", None]
    assert first_heard - 1e-9 <= chat.robot.gestures[0][0] <= first_heard + live.BLOCK_SECONDS + 1e-9
    assert last_heard - last_at == pytest.approx(live.SPEAKER_LEAD_SECONDS)
    idle = chat.socket.stamp_of({"type": "idle"})
    assert last_heard + live.IDLE_QUIET_SECONDS - 1e-9 <= idle
    assert idle <= last_heard + live.IDLE_QUIET_SECONDS + 2 * live.BLOCK_SECONDS
    assert chat.robot.gestures[1][0] == pytest.approx(idle)          # the gesture ends with the 'idle'


def test_with_the_speaker_lead_a_flush_drops_what_went_in_ahead_and_the_next_reply_starts_afresh_at_once():
    """0.18.8: the server's flush (the patient barges in) empties the SDK's player too, the sound pushed ahead included
    (clear_live_audio). The SDK's timeline starts afresh at the next push, which goes in at once, and so does the play
    loop's: the next reply is pushed ahead of a timeline that is the SDK's, and fades in after the cut."""
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(2.0))
        await until(lambda: len(chat.robot.sound()) >= 25)
        chat.socket.serve({"type": "flush"})
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve(pcm(1.0, level=3000))
        await until(lambda: chat.sent().count({"type": "idle"}) == 2)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert len(chat.robot.clears) == 1
    cleared = chat.robot.clears[0]
    before = [entry for entry in chat.robot.timeline if entry[0] <= cleared]
    after = chat.robot.timeline[len(before):]
    assert any(place > cleared and level for _, place, level in before)   # sound pushed ahead, dropped by the clear
    assert cleared <= after[0][0] <= cleared + live.BLOCK_SECONDS + 1e-9   # the next push at once ...
    assert after[0][1] == after[0][0]                                     # ... on a fresh timeline
    assert contiguous(after)
    assert all(-1e-9 <= place - at <= live.SPEAKER_LEAD_SECONDS + 1e-9 for at, place, _ in after)
    reply = [block for block in chat.robot.pushed if round(float(np.max(block)) * 32768) == 3000]
    assert len(reply) == 50
    assert list(np.round(reply[0][:live.FADE_SAMPLES] * 32768).astype(int)) == faded_in(3000)
    reports = [message["type"] for message in chat.sent() if message["type"] in ("playing", "idle")]
    assert reports == ["playing", "idle", "playing", "idle"]


@pytest.mark.parametrize("ending", ["end", "cancelled"])
def test_with_the_speaker_lead_the_chat_ends_once_the_last_sound_is_heard_and_a_cut_drops_the_rest(ending):
    """0.18.8: after the server's end the final drain also waits until the last block pushed ahead is heard, so
    nothing is cleared; a chat cut meanwhile (cancelled) drops what is still ahead in the SDK's player at once."""
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(1.0))
        if ending == "end":
            chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
            assert await task == LiveOutcome("ended", "goodbye", "c9", False)
        else:
            await until(lambda: len(chat.robot.sound()) >= 25)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        return chat, chat.clock.t

    chat, ended_at = run(scenario)
    if ending == "end":
        assert ended_at >= chat.robot.sound()[-1][1] - 1e-9 and len(chat.robot.sound()) == 50
        assert chat.robot.clears == []
    else:
        assert len(chat.robot.clears) == 1 and chat.robot.sound()[-1][1] > chat.robot.clears[0]
    assert chat.robot.calls[-1] == "stop_live_audio"


def test_with_the_speaker_lead_the_help_line_plays_whole_and_still_before_the_chat_ends():
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk"})
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        outcome = await task
        return chat, outcome, chat.clock.t

    chat, outcome, ended_at = run(scenario)
    assert outcome == LiveOutcome("ended", "risk", "c9", True)
    heard = chat.robot.heard()
    assert list(heard[heard != 0]) == [8192] * said(HELP)
    assert max(place - at for at, place in chat.robot.sound()) > 0.1           # it went in ahead
    assert ended_at >= chat.robot.sound()[-1][1] - 1e-9                          # and was heard before the end
    assert chat.robot.clears == [] and "gesture:speak" not in chat.robot.calls


def test_with_the_speaker_lead_a_kept_line_plays_whole_and_unbroken(tmp_path):
    lines = FakeLines()
    lines.files["opening"] = (kept_wav(tmp_path / "opening.wav", 3.0), "k1")

    async def scenario():
        chat = lead_chat(lines=lines)
        task = chat.start()
        await chat.ready(speech_text=OPENING, clip={"id": "opening", "key": "k1"})
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert len(chat.robot.heard()) == 48000 and np.all(chat.robot.heard() == 16000)   # its 1 s pieces, whole
    sound = [entry for entry in chat.robot.timeline if entry[2]]
    assert len(sound) == 150 and contiguous(sound)                                # never a gap between pieces
    assert max(place - at for at, place, _ in sound) == pytest.approx(live.SPEAKER_LEAD_SECONDS)


def test_with_the_speaker_lead_a_stall_the_lead_covers_needs_no_fill_and_a_longer_one_fills_once():
    """0.18.8: the late reset counts from the end of what the SDK holds. A stall of the loop shorter than the lead,
    or longer by less than the SDK's own latency (LATE_RESET_SECONDS), leaves the voice whole: no fill, no gap on the
    SDK's timeline. A longer one fills once, as before, and the voice that comes back fades in."""
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(4.0))
        marks = []
        for jump, sound in ((0.25, 25), (0.35, 60), (0.55, 95)):
            await until(lambda: len(chat.robot.sound()) >= sound)
            marks.append(len(chat.robot.timeline))
            chat.clock.t += jump                                          # the bridge's loop stalls that long
            await until(lambda: len(chat.robot.sound()) >= sound + 10)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat, marks

    chat, marks = run(scenario)
    assert contiguous(chat.robot.timeline[:marks[2]])                     # the first two stalls: no gap at all
    assert not contiguous(chat.robot.timeline[marks[2] - 1:marks[2] + 1])  # the third: the SDK starts afresh
    assert chat.robot.calls.count("fill_live_audio") == 1 and chat.live.late_fills == 1
    assert (chat.live.stalls, chat.live.speech_stalls) == (3, 3)
    assert chat.live.max_late_speaking == pytest.approx(0.55)
    faded = [block for block in chat.robot.pushed if round(float(block[0]) * 32768) != 8000]
    assert len(faded) == 1                                                # only after the gap
    assert list(np.round(faded[0][:live.FADE_SAMPLES] * 32768).astype(int)) == faded_in(8000)
    assert len(chat.robot.heard()) == 64000                               # the whole voice still went out


@pytest.mark.parametrize("lead", [live.SPEAKER_LEAD_SECONDS, 0.0])
def test_an_underrun_mid_word_fades_out_and_back_in_with_the_speaker_lead_and_lead_0_is_0_18_7(lead):
    """0.18.8 (review): GPT-Live's deltas are 5 whole blocks, so an underrun mid-word runs the voice dry at a block's
    end. With the speaker lead that block fades out and the voice that comes back fades in; at lead 0 every sample
    goes out as it came, as on 0.18.7 (the settings page's A/B by ear)."""
    async def scenario():
        chat = lead_chat(lead=lead)
        task = chat.start()
        await chat.ready()
        start = chat.clock.t
        for _ in range(5):
            chat.socket.serve(delta())                                    # the server's 0.5 s hold
        await until(lambda: chat.clock.t >= start + 0.7)                 # heard until about 0.5 s: it ran dry
        for _ in range(5):
            chat.socket.serve(delta())                                    # back within 1 s: an underrun
        await until(lambda: len(chat.robot.sound()) == 50)
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert chat.live.player.underruns == 1
    blocks = [np.round(block * 32768).astype(int) for block in chat.robot.pushed]
    assert len(blocks) == 50
    if lead:
        cut, back, end = blocks[24], blocks[25], blocks[49]
        assert list(cut[-live.FADE_SAMPLES:]) == faded_out(8000) and np.all(cut[:-live.FADE_SAMPLES] == 8000)
        assert list(back[:live.FADE_SAMPLES]) == faded_in(8000) and np.all(back[live.FADE_SAMPLES:] == 8000)
        assert list(end[-live.FADE_SAMPLES:]) == faded_out(8000)          # the reply's end ran it dry too
        blocks = blocks[:24] + blocks[26:49]
    assert all(np.all(block == 8000) for block in blocks)


@pytest.mark.parametrize("samples", [1600, 1440])
@pytest.mark.parametrize("lead", [live.SPEAKER_LEAD_SECONDS, live.SPEAKER_LEAD_MAX_SECONDS])
def test_with_the_speaker_lead_a_voice_streamed_in_real_time_is_heard_whole_without_a_gap_or_a_dip(lead, samples):
    """0.18.8 (review): GPT-Live's voice streamed in real time with 0.3 s to spare, in its 100 ms deltas or in frames
    that are not whole blocks (90 ms), at the default lead and the most the settings page allows. The queue often
    holds a block or less; only whole blocks go in ahead, so no zeros are pushed in mid-speech (a 12 ms gap each) and
    no block fades out where the voice goes on: the patient hears it whole, and only its very end fades out."""
    frames, seconds = 30, samples / RATE

    async def scenario():
        chat = lead_chat(lead=lead)
        task = chat.start()
        await chat.ready()
        start = chat.clock.t
        for k in range(frames):
            due = start + max(0.0, k * seconds - 0.3)
            await until(lambda: chat.clock.t >= due - 1e-9)
            chat.socket.serve(delta(samples=samples))
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    total, heard = frames * samples, chat.robot.heard()
    assert chat.live.player.underruns == 0 and chat.live.late_fills == 0
    assert contiguous([entry for entry in chat.robot.timeline if entry[2]])   # one unbroken run on the timeline
    assert np.all(heard[:total - live.FADE_SAMPLES] == 8000)
    assert list(heard[total - live.FADE_SAMPLES:total]) == faded_out(8000) and not np.any(heard[total:])
    assert max(place - at for at, place, level in chat.robot.timeline if level) > live.SPEAKER_LEAD_SECONDS - 0.05


class HeldReportsSocket(FakeSocket):
    """A socket whose sends of 'playing' and 'idle' wait until `released` is set (a link that stalls): up to 0.18.7 the
    play loop itself waited on that send, and the speaker stopped with it."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.released = asyncio.Event()
        self.held = 0

    async def send(self, data):
        if isinstance(data, str) and json.loads(data).get("type") in ("playing", "idle"):
            self.held += 1
            await self.released.wait()
        return await super().send(data)


def test_playing_and_idle_go_through_an_outbox_the_speaker_never_waits_for():
    async def scenario():
        chat = Chat()
        chat.socket = HeldReportsSocket(stamp=lambda: chat.robot.blocks)
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(0.4))
        await until(lambda: chat.socket.held == 1)                        # 'playing' waits for the socket ...
        blocks = chat.robot.blocks
        await until(lambda: chat.robot.blocks > blocks + 100)             # ... and the speaker goes on meanwhile
        chat.socket.released.set()
        await until(lambda: {"type": "idle"} in chat.sent())
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        await task
        return chat

    chat = run(scenario)
    assert len(chat.robot.pushed) == 20 and np.all(chat.robot.heard() == 8000)   # the whole reply, never held up
    assert [m["type"] for m in chat.sent() if m["type"] in ("playing", "idle")] == ["playing", "idle"]


def test_forced_cuts_fade_over_4_ms():
    """0.18.8, with the speaker lead (block's `fades`): the block that runs GPT-Live's voice dry fades out at its end,
    whether it ran dry at the block's end (GPT-Live's 100 ms deltas are 5 whole blocks, so an underrun mid-word always
    does) or inside it; sound that comes back after it, an underrun, a flush that cut sound or a gap of the speaker
    fades in. Whole blocks that go on, a line's end with nothing cut and a flush of nothing sounding are untouched."""
    assert live.FADE_SAMPLES == 64                                        # 4 ms at 16 kHz
    player = Player()
    for _ in range(5):
        player.add_live(delta(), 0.0)                                     # the server's 0.5 s hold: 25 whole blocks
    blocks = play_out(player, 0.0, fades=True)
    assert len(blocks) == 25 and all(np.all(block == 8000) for block, _ in blocks[:24])
    last = blocks[-1][0]                                                  # dry at the block's end: it fades out
    assert list(last[-live.FADE_SAMPLES:]) == faded_out(8000) and np.all(last[:-live.FADE_SAMPLES] == 8000)
    player.add_live(delta(), 0.6)                                         # back within 1 s: an underrun ...
    assert player.underruns == 1 and player.block(0.6, fades=True)[1] is None   # ... it waits for the longer buffer
    block, _ = player.block(0.6 + player.target, fades=True)              # nothing more came: it plays, fading in
    assert list(block[:live.FADE_SAMPLES]) == faded_in(8000) and np.all(block[live.FADE_SAMPLES:] == 8000)
    assert np.all(player.block(1.1, fades=True)[0] == 8000)               # only the first block after the cut
    inside = Player()
    inside.add_live(pcm(0.31), 0.0)                                       # 15 1/2 blocks: dry inside the last one
    last = play_out(inside, 0.0, fades=True)[-1][0]
    assert list(last[160 - live.FADE_SAMPLES:160]) == faded_out(8000)
    assert np.all(last[:160 - live.FADE_SAMPLES] == 8000) and not np.any(last[160:])
    player.flush()                                                        # it cut a block full of sound
    player.add_say(np.full(640, 4000, "<i2"), still=False)
    assert list(player.block(1.1, fades=True)[0][:live.FADE_SAMPLES]) == faded_in(4000)
    assert np.all(player.block(1.1, fades=True)[0] == 4000)               # the line's end, at a block's end
    assert player.block(1.1, fades=True)[1] is None                       # silence handed out after it
    player.flush()                                                        # nothing sounded: no fade
    player.add_say(np.full(320, 4000, "<i2"), still=False)
    assert np.all(player.block(1.1, fades=True)[0] == 4000)
    player.add_say(np.full(320, 4000, "<i2"), still=False)
    player.gap()                                                          # the speaker fell behind its timeline
    assert list(player.block(1.1, fades=True)[0][:live.FADE_SAMPLES]) == faded_in(4000)


def test_without_fades_the_player_hands_out_the_samples_of_0_18_7():
    """Lead 0 (the settings page's A/B by ear) and the family call (bridge/call.py) take blocks without `fades`: the
    same cuts as above leave every sample as it came, as up to 0.18.7."""
    player = Player()
    for _ in range(5):
        player.add_live(delta(), 0.0)
    assert all(np.all(block == 8000) for block, _ in play_out(player, 0.0))   # dry at a block's end
    player.add_live(delta(), 0.6)                                         # an underrun
    assert np.all(player.block(0.6 + player.target)[0] == 8000)
    player.flush()                                                        # a flush that cut sound
    player.add_say(np.full(320, 4000, "<i2"), still=False)
    assert np.all(player.block(1.1)[0] == 4000)
    player.add_say(np.full(320, 4000, "<i2"), still=False)
    player.gap()
    assert np.all(player.block(1.1)[0] == 4000)
    inside = Player()
    inside.add_live(pcm(0.31), 0.0)                                       # dry inside a block
    last = play_out(inside, 0.0)[-1][0]
    assert np.all(last[:160] == 8000) and not np.any(last[160:])


def test_with_the_speaker_lead_only_whole_blocks_of_the_voice_go_in_ahead_while_more_may_come():
    """0.18.8: the block that would run GPT-Live's voice dry (at most a block of it queued, nothing after it) goes in
    only at its moment while more of it may still come: pushed ahead it would be cut short (a frame that is not whole
    blocks: a gap in mid-speech) or fade out where the voice goes on (a dip). It goes ahead once nothing came for the
    buffer's time (the end of a reply) or the chat drains (finish()); Reachy's own lines always go ahead."""
    player = Player()
    for _ in range(3):
        player.add_live(delta(), 0.0)                                     # 0.3 s: it may play
    for _ in range(14):
        assert player.may_go_ahead(0.0)
        assert np.all(player.block(0.0, ahead=0.3, fades=True)[0] == 8000)
    assert player.queued == BLOCK_SAMPLES and not player.may_go_ahead(0.1)   # the last block waits for its moment
    player.add_live(delta(), 0.1)                                         # the next delta came before then
    assert player.may_go_ahead(0.1)
    assert np.all(player.block(0.1, ahead=0.3, fades=True)[0] == 8000)    # the voice goes on: no fade
    odd = Player()
    for _ in range(4):
        odd.add_live(delta(samples=1440), 0.0)                            # 90 ms frames: 18 whole blocks so far
    for _ in range(17):
        odd.block(0.0, ahead=0.3, fades=True)
    assert not odd.may_go_ahead(0.05)
    odd.add_live(delta(samples=1440), 0.09)                               # 4 1/2 blocks more
    for _ in range(5):
        assert odd.may_go_ahead(0.09)
        assert np.all(odd.block(0.09, ahead=0.3, fades=True)[0] == 8000)  # whole blocks only
    assert odd.queued == 160 and not odd.may_go_ahead(0.38)              # half a block: it waits ...
    assert odd.may_go_ahead(0.4)                                          # ... until nothing came for 0.3 s
    last = odd.block(0.4, ahead=0.2, fades=True)[0]
    assert list(last[160 - live.FADE_SAMPLES:160]) == faded_out(8000) and not np.any(last[160:])
    drained = Player()
    drained.add_live(pcm(0.31), 0.0)
    play_out(drained, 0.0)
    drained.add_live(delta(samples=100), 0.5)
    drained.finish()                                                      # the chat drains: nothing more will come
    assert drained.may_go_ahead(0.5)
    own = Player()
    own.add_say(np.full(100, 4000, "<i2"), still=False)
    assert own.may_go_ahead(0.0)                                          # a line's end is no voice running dry
    assert not Player().may_go_ahead(0.0)


def test_with_the_speaker_lead_voice_that_comes_before_the_speaker_ran_out_plays_on_without_a_wait():
    """0.18.8: blocks handed out `ahead` are heard that much later. GPT-Live's voice that comes before the speaker has
    played the last of it was never interrupted for the patient: no underrun, no wait for the buffer, no fade. Just in
    time the same voice had run dry: an underrun, and it waits for the longer buffer."""
    player = Player()
    player.add_live(pcm(0.3), 0.0)
    for _ in range(15):
        player.block(0.0, ahead=0.3)                                      # all of it ahead: heard until 0.3 s
    player.add_live(pcm(0.1), 0.2)                                        # more while the speaker still plays
    block, kind = player.block(0.2, ahead=0.1)
    assert kind == "live" and np.all(block == 8000)
    assert player.underruns == 0 and player.target == JITTER_START_SECONDS
    late = Player()
    late.add_live(pcm(0.3), 0.0)
    play_out(late, 0.0)
    late.add_live(pcm(0.1), 0.2)
    assert late.underruns == 1 and late.block(0.2)[1] is None


def test_with_the_speaker_lead_the_echo_guard_and_the_microphones_silence_count_from_when_sound_is_heard():
    """0.18.8: Reachy's own sound reaches the microphone when it is heard, not when it went in ahead: the speech
    signals' echo guard (SPEECH_ECHO_GUARD_SECONDS) and the microphone's silence after Reachy's own line
    (SAY_TAIL_SECONDS) count from that moment. Just in time (lead 0) they count from the push, as before."""
    clock = FakeClock()
    line, silence = np.full(BLOCK_SAMPLES, 4000, "<i2"), np.zeros(BLOCK_SAMPLES, "<i2")
    chat = LiveChat(None, FakeRobot(), None, clock=clock.monotonic, gestures=False, speaker_lead=0.3)
    start = clock.t
    chat._after_block(line, live.SAY, ahead=0.3)                          # the line's last block, heard in 0.3 s
    for _ in range(SAY_TAIL_BLOCKS):                                      # the blocks pushed after it
        chat._after_block(silence, None)
    assert chat._sound_at == start + 0.3 and chat._in_say_tail() and not chat._hearing()
    clock.t = start + 0.3 + live.SAY_TAIL_SECONDS - 0.01
    assert chat._in_say_tail()
    clock.t = start + 0.3 + live.SAY_TAIL_SECONDS + 1e-6
    assert not chat._in_say_tail() and not chat._hearing()                # the echo guard is longer
    clock.t = start + 0.3 + SPEECH_ECHO_GUARD_SECONDS - 0.01
    assert not chat._hearing()
    clock.t = start + 0.3 + SPEECH_ECHO_GUARD_SECONDS + 1e-6
    assert chat._hearing()
    chat = LiveChat(None, FakeRobot(), None, clock=clock.monotonic, gestures=False)
    start = clock.t
    chat._after_block(line, live.SAY)
    for _ in range(SAY_TAIL_BLOCKS):
        chat._after_block(silence, None)
    assert chat._sound_at == start and not chat._in_say_tail() and not chat._hearing()
    clock.t = start + SPEECH_ECHO_GUARD_SECONDS + 1e-6
    assert chat._hearing()


def test_speaker_stalls_are_counted_and_logged_at_most_once_per_two_seconds(caplog):
    clock = FakeClock()
    chat = LiveChat(None, FakeRobot(), None, clock=clock.monotonic, speaker_lead=0.3)
    chat.conversation_id, chat._speaker_started = "c9", clock.t
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.live"):
        chat._note_tick(0.05, -0.25, True)                                # 50 ms late: no stall
        chat._note_tick(0.15, -0.15, True)                                # the lead covered it
        clock.t += 0.5
        chat._note_tick(0.40, 0.12, True)                                 # within 2 s of the last line ...
        chat._note_tick(0.20, 0.05, False)                                # ... and one while Reachy was silent
        clock.t += live.STALL_LOG_SECONDS
        chat._note_tick(0.30, 0.25, True)                                 # past the SDK's resync: a gap
    lines = [record for record in caplog.records if record.getMessage().startswith("[SPEAKER]")]
    assert [record.levelno for record in lines] == [logging.INFO, logging.WARNING]
    assert ("came back 150 ms late (lead 300 ms); covered: the speaker still held 150 ms; sound playing"
            in lines[0].getMessage())
    message = lines[1].getMessage()
    assert "250 ms behind the speaker's timeline: a gap" in message and "re-anchors its timeline" in message
    assert message.endswith("(+2 stalls since the last line)")
    assert (chat.stalls, chat.speech_stalls) == (4, 3) and chat.max_late_speaking == pytest.approx(0.4)


def test_the_chats_last_line_gives_the_speakers_stalls_and_the_microphone_frames_expected(caplog):
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.clock.t += 2.0                                               # 2 s after 'ready': 50 frames due
        chat.socket.serve({"type": "end", "reason": "goodbye", "risk": False})
        return chat, await task

    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.live"):
        chat, outcome = run(scenario)
    lines = [r.getMessage() for r in caplog.records if "microphone frames sent" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("live chat c9: ended (goodbye); ")   # once
    line = lines[0]
    assert "0 microphone frames sent, 0 dropped (0 stalled sends) of 50 expected" in line
    assert chat.live.stalls >= 1
    assert (f"speaker lead 0 ms, {chat.live.stalls} stalls (0 while Reachy made sound, at most 0 ms late while it "
            "did)") in line


def test_a_chat_that_was_cut_still_logs_its_last_line_with_the_speakers_stalls(caplog):
    """0.18.8 (review): the session cuts a chat by cancelling run() (stop_all, the app shutting down, a withdrawn
    microphone, its own time limits). Its last line, with the microphone frames and the speaker's stalls, is still
    logged, once, so an A/B by ear has the numbers of every chat."""
    async def scenario():
        chat = lead_chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve(pcm(1.0))
        await until(lambda: len(chat.robot.sound()) >= 10)
        chat.clock.t += 0.4                                               # the loop stalls while Reachy speaks
        await until(lambda: chat.live.speech_stalls >= 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return chat

    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.live"):
        chat = run(scenario)
    lines = [r.getMessage() for r in caplog.records if "microphone frames sent" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("live chat c9: cut (cancelled); ")
    assert " expected, " in lines[0]
    assert (f"speaker lead 300 ms, {chat.live.stalls} stalls ({chat.live.speech_stalls} while Reachy made sound, at "
            f"most {round(chat.live.max_late_speaking * 1000)} ms late while it did)") in lines[0]
    assert chat.live.max_late_speaking == pytest.approx(0.4)
