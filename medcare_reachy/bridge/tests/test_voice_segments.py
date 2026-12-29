"""DoneListener hands each decoded speech segment to the multimodal emotion engine."""

import types

import numpy as np
import pytest

from medcare_reachy.bridge.tests.fakes import FakeClock
from medcare_reachy.bridge.tests.test_voice import FakeVad
from medcare_reachy.bridge.voice import MEAL_SEGMENT_SECONDS, MIN_SPEECH_SECONDS, SAMPLE_RATE

from medcare_reachy.bridge.tests.test_voice import VAD_WINDOW, listener, wait_for


def test_each_decoded_segment_is_offered_to_the_segment_listener(tmp_path):
    voice, mic, vad, texts = listener(tmp_path)
    heard = []

    def on_segment(segment, began, ended, text):
        heard.append((len(segment), text, ended >= began))
        if len(heard) == 1:
            raise RuntimeError("the engine's problem, not the listener's")

    voice.on_segment = on_segment
    voice.start()
    try:
        voice.set_active(True)
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32), np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: len(heard) == 2)
        assert heard == [(VAD_WINDOW * 2, "我吃完了", True)] * 2
        assert voice.heard_since(0) == "吃完"           # the claim is still recognised after a failing listener
    finally:
        voice.stop()


def test_nothing_is_offered_while_inactive(tmp_path):
    voice, mic, vad, texts = listener(tmp_path)
    heard = []
    voice.on_segment = lambda *args: heard.append(args)
    voice.start()
    try:
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: not mic.chunks)
        assert heard == [] and texts == []
    finally:
        voice.stop()


class NoisyVad(FakeVad):
    """Continuous speech stays open until eight seconds or flush(), with sample indices like sherpa-onnx."""

    def __init__(self):
        super().__init__()
        self.ongoing = []
        self.start = 0

    def accept_waveform(self, samples):
        self.count += len(samples)
        if not np.any(samples) and not self.ongoing:
            self.start = self.count
            return
        self.ongoing.extend(samples)
        self.speech = len(self.ongoing) >= MIN_SPEECH_SECONDS * SAMPLE_RATE
        if len(self.ongoing) >= 8 * SAMPLE_RATE:
            self.flush()

    def flush(self):
        self.flushes += 1
        if self.ongoing:
            self.segments.append(types.SimpleNamespace(samples=np.array(self.ongoing), start=self.start))
        self.ongoing = []
        self.start, self.speech = self.count, False

    def reset(self):
        super().reset()
        self.ongoing, self.start, self.speech = [], 0, False


def noisy_segment(tmp_path, mode, text, *, batch=1, quiet=0, accept=True, clock=None, stop_after_decode=False):
    voice, mic, _, _ = listener(tmp_path)
    clock = clock or FakeClock()
    voice.clock = clock.monotonic
    vad, decoded, gates = NoisyVad(), [], []

    def transcribe(segment):
        decoded.append((len(segment) / SAMPLE_RATE, vad.count / SAMPLE_RATE))
        if stop_after_decode:
            voice._stop.set()
        return text

    voice._load = lambda *args: (vad, transcribe)
    if mode == "meal":
        voice.cloud_stt = lambda segment, language: transcribe(segment)
    voice.accept_segment = lambda began, ended, mode: (gates.append((began, ended, mode)) or accept)
    voice.set_active(True, mode=mode)
    audio = np.concatenate([np.zeros(quiet * VAD_WINDOW, np.float32), np.ones(8 * SAMPLE_RATE, np.float32)])
    mic.chunks = [audio[i:i + batch * VAD_WINDOW] for i in range(0, len(audio), batch * VAD_WINDOW)]

    def read():
        if not mic.chunks:
            voice._stop.set()
            return None
        samples = mic.chunks.pop(0)
        clock.t += len(samples) / SAMPLE_RATE
        return samples, SAMPLE_RATE

    mic.get_audio = read
    voice._run()   # synchronous worker, fake audio clock: no model, thread or real eight-second wait
    return voice, decoded, gates, vad


@pytest.mark.parametrize("text,answer", [("\u6709", "eaten"), ("\u6709\u5403\u4e86", "eaten"),
                                        ("\u9084\u6c92\u5403", "not_eaten"), ("\u6211\u5403\u98fd\u4e86", "eaten")])
@pytest.mark.parametrize("batch,quiet", [(1, 32), (250, 0)])
def test_meal_cuts_noisy_speech_at_three_seconds_and_decides_the_answer(tmp_path, text, answer, batch, quiet):
    voice, decoded, gates, vad = noisy_segment(tmp_path, "meal", text, batch=batch, quiet=quiet)
    duration, fed = decoded[0]
    assert MEAL_SEGMENT_SECONDS == 3.0
    assert 3.0 <= duration < 3.0 + VAD_WINDOW / SAMPLE_RATE
    assert fed == pytest.approx(quiet * VAD_WINDOW / SAMPLE_RATE + duration)
    assert gates[0][1] - gates[0][0] == pytest.approx(duration)
    assert gates[0][2] == "meal" and voice.answer_heard() == (answer, "cloud")


@pytest.mark.parametrize("mode", ["done", "chat"])
@pytest.mark.parametrize("batch", [1, 250])
def test_other_modes_keep_eight_second_segments(tmp_path, mode, batch):
    voice, decoded, gates, vad = noisy_segment(tmp_path, mode, "\u6211\u5403\u5b8c\u4e86", batch=batch)
    assert decoded == [(8.0, 8.0)]
    assert gates[0][2] == mode


def test_a_capped_meal_segment_still_needs_the_patient_face(tmp_path):
    voice, decoded, gates, vad = noisy_segment(tmp_path, "meal", "\u6709", accept=False)
    assert gates and all(3.0 <= end - start < 3.0 + VAD_WINDOW / SAMPLE_RATE for start, end, _ in gates)
    assert decoded == [] and voice.answer_heard() is None


@pytest.mark.parametrize("text,state", [("\u6709", "MED_PROMPT"), ("\u9084\u6c92\u5403", "WIND_DOWN")])
def test_meal_answer_state_uses_the_three_second_segment(tmp_path, text, state, caplog):
    from medcare_reachy.bridge.tests.test_session_meal_intake import asked, meal_lines

    h = asked()
    began = h.clock.t
    voice, decoded, gates, vad = noisy_segment(tmp_path, "meal", text, clock=h.clock, stop_after_decode=True)
    h.slot.voice = voice
    with caplog.at_level("INFO", logger="medcare_reachy.bridge.session"):
        h.tick()
    assert h.slot.state == state
    assert decoded[0][0] < 3.0 + VAD_WINDOW / SAMPLE_RATE
    assert h.clock.t - began < 4.0
    assert len(meal_lines(caplog)) == 1 and ", cloud," in meal_lines(caplog)[0]
