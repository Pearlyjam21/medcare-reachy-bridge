"""Chat petting shares the microphone and VAD; speech guards and speaker echo never change its audio."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from medcare_reachy.bridge.live import FRAME_SAMPLES, RATE, SAY
from medcare_reachy.bridge.petting import PettingReaction, SpeakerEchoFilter
from medcare_reachy.bridge.tests.test_live import Chat, until


def test_chat_passes_vad_speech_to_petting_even_under_its_own_line_and_echo_guard():
    chat = Chat(speech_start=SimpleNamespace(speaking=True)).live
    frames, speech = [], []
    chat.petting = SimpleNamespace(feed=lambda samples, **kw: (frames.append(samples.copy()), speech.append(kw["speech"])))
    chat._saying = 1
    chat._sound_at = chat.clock()
    assert not chat._hearing()
    pcm = np.full(FRAME_SAMPLES, 1000, dtype=np.int16)
    chat._petting_frame(pcm)
    assert len(frames) == 1 and speech == [True]
    np.testing.assert_allclose(frames[0], 1000 / 32768)
    assert np.all(pcm == 1000) and not chat._hearing()


def test_shared_microphone_keeps_own_line_silent_and_defers_touch_until_vad():
    async def scenario():
        h = Chat()
        frames = []
        h.live._ready = True
        h.live._saying = 1
        h.live.petting = SimpleNamespace(feed=lambda samples, **kw: frames.append(samples.copy()))
        h.robot.mic.append((np.full(FRAME_SAMPLES, 0.1, dtype=np.float32), RATE))
        worker = asyncio.create_task(h.live._mic_loop())
        try:
            await until(lambda: len(h.live._mic_frames) > 0)
        finally:
            h.live._mic_closed = True
            await worker
        assert not frames   # petting now follows the VAD in _mic_send, never the raw microphone
        assert not np.any(h.live._mic_frames[0])
    asyncio.run(scenario())


@pytest.mark.parametrize("lag", [0, 7, 321])
def test_playback_echo_is_removed_with_unknown_delay_and_volume(lag):
    rng = np.random.default_rng(17)
    source = rng.normal(0, 2500, RATE).astype(np.int16)
    echo = SpeakerEchoFilter()
    echo.add(source)
    start = 1400 + lag
    samples = source[start:start + FRAME_SAMPLES].astype(np.float32) / 32768 * 0.18
    cleaned = echo.clean(samples)
    assert np.sqrt(np.mean(cleaned ** 2)) < np.sqrt(np.mean(samples ** 2)) * 0.02


def test_rubbing_remains_after_speaker_echo_is_removed():
    rng = np.random.default_rng(19)
    source = rng.normal(0, 3000, RATE).astype(np.int16)
    echo = SpeakerEchoFilter()
    echo.add(source)
    voice = source[600:600 + FRAME_SAMPLES].astype(np.float32) / 32768 * 0.2
    rub = rng.normal(0, 0.006, FRAME_SAMPLES).astype(np.float32)
    cleaned = echo.clean(voice + rub)
    assert np.corrcoef(cleaned, rub)[0, 1] > 0.97
    assert np.sqrt(np.mean(cleaned ** 2)) > 0.005


def test_speaker_history_is_bounded_and_rubbing_without_echo_is_unchanged():
    rng = np.random.default_rng(23)
    echo = SpeakerEchoFilter()
    echo.add(rng.normal(0, 1000, RATE * 4).astype(np.int16))
    assert len(echo.reference) == RATE * 2
    rubbing = rng.normal(0, 0.01, FRAME_SAMPLES).astype(np.float32)
    np.testing.assert_array_equal(echo.clean(rubbing), rubbing)


def test_speaker_blocks_supply_local_reference_without_changing_playback_reports():
    h = Chat()
    blocks = []
    h.live._petting_echo = SimpleNamespace(add=lambda block: blocks.append(block.copy()))
    block = np.full(320, 3000, dtype=np.int16)
    h.live._after_block(block, SAY)
    np.testing.assert_array_equal(blocks[0], block)
    assert h.live._playing and not h.live._hearing()


def test_petting_still_obeys_microphone_permission_and_chat_end():
    async def scenario():
        now = [0.0]
        allowed = [True]
        reactions = []
        reaction = PettingReaction(None, lambda: allowed[0], clock=lambda: now[0],
                                   react=lambda permission, **kw: reactions.append(permission()) or False)
        now[0] = 3
        reaction._start()
        await asyncio.sleep(0)
        assert reactions == [True]
        allowed[0] = False
        reaction._start()
        await asyncio.sleep(0)
        assert reactions == [True]
        await reaction.close()
        allowed[0] = True
        reaction._start()
        await asyncio.sleep(0)
        assert reactions == [True]
    asyncio.run(scenario())


def test_petting_overlay_runs_alongside_speaking_without_moving_the_head():
    from medcare_reachy.bridge.tests.test_gestures import Script, wait_for

    script = Script([(2.0, None)])
    original_sleep = script.sleep
    accepted, finished = [], []

    def sleep(seconds):
        original_sleep(seconds)
        if script.t >= 0.25 and not accepted:
            accepted.append(script.stream.petting(lambda: True, finished=lambda: finished.append(script.t)))

    script.stream._sleep = sleep
    script.stream.set("speak")
    assert wait_for(lambda: not script.stream.moving)
    assert accepted == [True]
    assert len(finished) == 1 and finished[0] >= 1.75
    assert all(pose[:4] == (0, 0, 0, 0) for _, pose in script.sent)
    assert any(abs(pose.right) > 3 for _, pose in script.sent)
