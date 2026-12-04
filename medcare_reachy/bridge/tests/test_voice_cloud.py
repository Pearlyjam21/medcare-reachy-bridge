"""The 「我吃完了」 listener's speech-to-text on the server (CONTRACT2 of 19 Oct 2026, item 1): in "done" mode each
segment goes to the server's POST /api/device/stt first (AppClient.stt, through voice.server_stt), and only when that
fails to the local Whisper; chat mode is unchanged. One INFO line per segment, never the words."""

import asyncio
import logging
import re
import threading
import time

import numpy as np
import pytest

from medcare_reachy.bridge import voice as voice_module
from medcare_reachy.bridge.tests.test_voice import FakeVad, Mic, wait_for
from medcare_reachy.bridge.voice import STT_FILES, VAD_WINDOW, DoneListener, server_stt, to_pcm16

LOGGER = "medcare_reachy.bridge.voice"


def cloud_listener(tmp_path, cloud, local_text="我吃完了", local_seconds=0.0):
    """A done listener whose local Whisper answers `local_text` after `local_seconds` (each call recorded in `local`)
    and whose cloud_stt is `cloud` ((segment, language) -> text or None)."""
    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    mic, vad, local = Mic(), FakeVad(), []

    def transcribe(segment):
        local.append(len(segment))
        time.sleep(local_seconds)
        return local_text

    voice = DoneListener(mic, "zh-TW", tmp_path, load=lambda models_dir, language: (vad, transcribe))
    voice.cloud_stt = cloud
    return voice, mic, local


def speak(voice, mic):
    """One segment of speech (the fake VAD's: 2 windows, 64 ms) while listening."""
    mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]


def done_lines(caplog):
    return [record for record in caplog.records if record.name == LOGGER and record.getMessage().startswith(
        "done listener:")]


def line_says(caplog, source, decision):
    """The one decision line: `done listener: <seconds> s, <cloud|local>, <ms> ms, <decision>`."""
    [line] = done_lines(caplog)
    assert line.levelno == logging.INFO
    return re.fullmatch(rf"done listener: 0\.1 s, {source}, \d+ ms, {re.escape(decision)}", line.getMessage())


def test_done_mode_asks_the_server_first_and_its_text_decides(tmp_path, caplog):
    asked = []

    def cloud(segment, language):
        asked.append((len(segment), language))
        return "我吃完了"

    voice, mic, local = cloud_listener(tmp_path, cloud, local_text="")
    caplog.set_level(logging.INFO, logger=LOGGER)
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
        assert asked == [(VAD_WINDOW * 2, "zh-TW")] and local == []   # never the local Whisper as well
        assert wait_for(lambda: done_lines(caplog))
    finally:
        voice.stop()
    assert line_says(caplog, "cloud", "accepted 吃完")


@pytest.mark.parametrize("failure", ["none", "raises"])
def test_a_failed_cloud_transcription_falls_back_to_the_local_whisper(tmp_path, caplog, failure):
    """The line says the local Whisper decoded after the cloud failed, and how long the failed attempt took; the
    decision's ms stay the whole time, cloud and Whisper."""
    def cloud(segment, language):
        time.sleep(0.1)   # the time lost to the failed attempt
        if failure == "raises":
            raise RuntimeError("no server")
        return None   # server_stt's answer for a 404, a 5xx, a timeout or no network

    voice, mic, local = cloud_listener(tmp_path, cloud, local_seconds=0.3)
    caplog.set_level(logging.INFO, logger=LOGGER)
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
        assert local == [VAD_WINDOW * 2]
        assert wait_for(lambda: done_lines(caplog))
    finally:
        voice.stop()
    match = line_says(caplog, r"local after cloud \((\d+) ms\)", "accepted 吃完")
    cloud_ms, whole_ms = int(match.group(1)), int(re.search(r", (\d+) ms, accepted", match.group(0)).group(1))
    assert 80 <= cloud_ms < 250 and whole_ms >= cloud_ms + 250   # Windows' clock ticks every ~16 ms


def test_without_a_server_client_the_local_whisper_decodes_as_before(tmp_path, caplog):
    voice, mic, local = cloud_listener(tmp_path, None)
    caplog.set_level(logging.INFO, logger=LOGGER)
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: voice.heard_since(0) == "吃完") and local == [VAD_WINDOW * 2]
        assert wait_for(lambda: done_lines(caplog))
    finally:
        voice.stop()
    assert line_says(caplog, "local", "accepted 吃完")


def test_an_empty_cloud_transcript_is_an_answer_not_a_failure(tmp_path, caplog):
    voice, mic, local = cloud_listener(tmp_path, lambda segment, language: "")
    caplog.set_level(logging.INFO, logger=LOGGER)
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: done_lines(caplog))
    finally:
        voice.stop()
    assert local == [] and voice.heard_since(0) is None
    assert line_says(caplog, "cloud", "no finished word")


@pytest.mark.parametrize("words, decision", [("我還沒吃完", "negation"), ("今天天氣很好", "no finished word"),
                                             ("I haven't finished", "negation")])
def test_the_decision_line_never_carries_the_words(tmp_path, caplog, words, decision):
    voice, mic, local = cloud_listener(tmp_path, lambda segment, language: words)
    caplog.set_level(logging.DEBUG)
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: done_lines(caplog))
    finally:
        voice.stop()
    assert voice.heard_since(0) is None
    assert line_says(caplog, "cloud", decision)
    assert words not in caplog.text


def test_a_segment_decoded_while_reachy_began_speaking_is_dropped_and_logged_so(tmp_path, caplog):
    holder = {}

    def cloud(segment, language):
        holder["voice"].hold()   # Reachy starts a line while the server transcribes
        return "我吃完了"

    voice, mic, local = cloud_listener(tmp_path, cloud)
    holder["voice"] = voice
    caplog.set_level(logging.INFO, logger=LOGGER)
    voice.start()
    try:
        voice.set_active(True)
        speak(voice, mic)
        assert wait_for(lambda: done_lines(caplog))
    finally:
        voice.stop()
    assert voice.heard_since(0) is None
    assert line_says(caplog, "cloud", "dropped while muted")


def test_chat_mode_never_asks_the_server_and_logs_no_done_line(tmp_path, caplog):
    asked = []
    voice, mic, local = cloud_listener(tmp_path, lambda segment, language: asked.append(1) or "雲端",
                                       local_text="我早上去散步了")
    caplog.set_level(logging.INFO, logger=LOGGER)
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        speak(voice, mic)
        end = time.time() + 2
        heard = None
        while heard is None and time.time() < end:
            heard = voice.take_utterance()
            time.sleep(0.01)
    finally:
        voice.stop()
    assert heard == "我早上去散步了" and asked == [] and local == [VAD_WINDOW * 2]
    assert done_lines(caplog) == []


# ── the bridge's side: server_stt and to_pcm16 ──
def test_samples_go_to_the_server_as_little_endian_pcm16():
    data = to_pcm16(np.array([0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0], np.float32))
    assert np.frombuffer(data, "<i2").tolist() == [0, 16384, -16384, 32767, -32767, 32767, -32767]


class Loop:
    """The bridge's event loop, on a thread of its own (the listener's thread asks it, as on the robot)."""

    def __enter__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        return self.loop

    def __exit__(self, *exc):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(2)
        self.loop.close()


class FakeServer:
    def __init__(self, answer="我吃完了", seconds=0.0):
        self.answer, self.seconds, self.calls = answer, seconds, []

    async def stt(self, pcm16, language):
        self.calls.append((pcm16, language))
        await asyncio.sleep(self.seconds)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def test_server_stt_asks_the_bridges_client_on_its_loop_with_the_segment_as_pcm16():
    server = FakeServer()
    with Loop() as loop:
        transcribe = server_stt(server, loop)
        assert transcribe(np.array([0.5, -0.5], np.float32), "en") == "我吃完了"
    assert server.calls == [(to_pcm16(np.array([0.5, -0.5], np.float32)), "en")]


@pytest.mark.parametrize("answer", [None, RuntimeError("boom")])
def test_server_stt_answers_none_for_any_failure(answer):
    with Loop() as loop:
        assert server_stt(FakeServer(answer), loop)(np.zeros(4, np.float32), "zh-TW") is None


def test_server_stt_waits_no_longer_than_its_limit(monkeypatch):
    server = FakeServer(seconds=5.0)
    with Loop() as loop:
        transcribe = server_stt(server, loop, timeout=0.05)
        started = time.monotonic()
        assert transcribe(np.zeros(4, np.float32), "zh-TW") is None
        assert time.monotonic() - started < 2.0
        assert wait_for(lambda: not asyncio.all_tasks(loop))   # the request given up on is cancelled, not left running


def test_server_stt_on_a_closed_loop_answers_none():
    loop = asyncio.new_event_loop()
    loop.close()
    assert server_stt(FakeServer(), loop)(np.zeros(4, np.float32), "zh-TW") is None


def test_the_cloud_limit_is_the_contracts_eight_seconds():
    assert voice_module.CLOUD_STT_SECONDS == 8.0
