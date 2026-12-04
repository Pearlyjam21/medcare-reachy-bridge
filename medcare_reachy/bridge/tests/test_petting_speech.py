"""Speech and motor noise must never count as a touch, in either microphone owner."""
import asyncio

import numpy as np
import pytest

from medcare_reachy.bridge.petting import COOLDOWN, PET_SPEECH_GUARD_SECONDS, PettingReaction
from medcare_reachy.bridge.tests.test_live import Chat, FRAME_SAMPLES
from medcare_reachy.bridge.tests.test_voice import listener
from medcare_reachy.bridge.tests.test_wake import Ear


@pytest.mark.parametrize("owner", ["idle", "chat"])
def test_speech_and_guard_are_ignored_but_quiet_rubbing_reacts(tmp_path, owner):
    async def scenario():
        now, reactions = [10.0], []
        reaction = PettingReaction(None, lambda: True, clock=lambda: now[0])
        async def wiggle():
            reactions.append(now[0])
        reaction._wiggle = wiggle
        rng = np.random.default_rng(24)
        if owner == "idle":
            voice, _, vad, transcripts = listener(tmp_path)
            ear = voice.idle_ear = Ear()
            voice.idle_touch = reaction
            size = 512
            async def feed(samples, speech):
                vad.speech = speech
                voice._to_idle_ear((samples, 16000), vad)
        else:
            class Detector:
                speaking = False
                def accept(self, samples):
                    return False
            vad = Detector()
            h = Chat(speech_start=vad)
            h.live.clock = lambda: now[0]
            h.live._saying = 1   # no speech notification; the VAD's petting guard must still run
            h.live.petting = reaction
            size = FRAME_SAMPLES
            async def feed(samples, speech):
                vad.speaking = speech
                await h.live._listen((samples * 32768).astype(np.int16))

        async def sound(level, speech, count=40):
            for _ in range(count):
                await feed(rng.normal(0, level, size).astype(np.float32), speech)
                await asyncio.sleep(0)

        now[0] = 13.0
        await sound(0.0001, False)   # calibrate the unchanged room floor
        await sound(0.008, True)    # fricative-like broadband energy; VAD says this is speech
        assert not reactions
        now[0] += PET_SPEECH_GUARD_SECONDS - 0.01
        await sound(0.008, False)
        assert not reactions
        now[0] += 0.02
        await sound(0.008, False)
        assert len(reactions) == 1
        if owner == "idle":
            assert vad.fed > 0 and not vad.segments and not transcripts
            assert ear.fed   # suppressing petting must never suppress the name's audio
        await reaction.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("queued", [False, True])
def test_cooldown_starts_only_after_actual_reaction_end(queued):
    async def scenario():
        now, starts, completions = [10.0], [], []
        ended = asyncio.Event()
        def overlay(allowed, *, finished):
            assert allowed()
            starts.append(now[0])
            completions.append(finished)
            return True
        reaction = PettingReaction(None, lambda: True, clock=lambda: now[0],
                                   react=overlay if queued else None)
        async def wiggle():
            starts.append(now[0])
            await ended.wait()
        reaction._wiggle = wiggle
        # Make any fed audio a candidate, isolating the cooldown from the FFT's separate calibration tests.
        reaction.detector.feed = lambda samples: True
        now[0] = 13
        reaction.feed(np.zeros(512))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert starts == [13]
        now[0] = 20   # a delayed target/overlay can last longer than its nominal duration
        reaction.feed(np.zeros(512))
        await asyncio.sleep(0)
        assert starts == [13]
        if queued:
            completions[0]()
        else:
            ended.set()
        await reaction.task
        assert reaction.ignore_until == 20 + COOLDOWN
        now[0] = 20 + COOLDOWN - 0.001
        reaction.feed(np.zeros(512))
        await asyncio.sleep(0)
        assert starts == [13]
        now[0] += 0.002
        reaction.feed(np.zeros(512))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(starts) == 2
        await reaction.close()
    asyncio.run(scenario())


def test_speech_arriving_before_queued_callback_prevents_reaction():
    async def scenario():
        now, starts = [0.0], []
        reaction = PettingReaction(None, lambda: True, clock=lambda: now[0])
        reaction.detector.feed = lambda samples: True
        async def wiggle():
            starts.append(True)
        reaction._wiggle = wiggle
        now[0] = 3
        reaction.feed(np.zeros(512))
        reaction.feed(np.zeros(512), speech=True)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not starts
        await reaction.close()
    asyncio.run(scenario())
