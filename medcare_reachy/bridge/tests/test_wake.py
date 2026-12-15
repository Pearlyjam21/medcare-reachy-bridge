from medcare_reachy.bridge.live import FEATURES
"""The wake call's robot half (robot app 0.18.6, bridge/wake.py): the spotter with the server's keywords and pinned
files, the idle ear (the voice detector's gate, the ring buffer, the utterance's bounds, the bounded queue), WakeCall
(the heartbeat's arming, the post and every answer), AppClient.wake, the listener's idle hook and the runner. No
sherpa-onnx here: fakes stand in for the spotter and the voice detector."""

import asyncio
import json
import logging
import re
import threading
import time
import types
from pathlib import Path

import httpx
import numpy as np
import pytest

from medcare_reachy.bridge import runner as runner_module
from medcare_reachy.bridge import voice as voice_module
from medcare_reachy.bridge import wake
from medcare_reachy.bridge.app_client import AppClient, AppUnreachable, NotAuthorised
from medcare_reachy.bridge.runner import Runner
from medcare_reachy.bridge.tests.fakes import FakeClips, FakeRobot, FakeVoice
from medcare_reachy.bridge.tests.test_runner import StubSlot, StubStream, inline
from medcare_reachy.bridge.wake import (
    MAX_UPLOAD_BYTES, MIN_UPLOAD_BYTES, MODEL_SHA256, POST_GAP_SECONDS, POST_HIT_SECONDS, PRE_HIT_MAX_SECONDS,
    PRE_HIT_SECONDS, QUEUE_SECONDS, RATE, RETRY_AFTER_DEFAULT, SPEECH_LEAD_SECONDS, WAKE_FRESH_SECONDS, WAKE_RETRIES,
    Ring, Spotter, Utterance, WakeAnswer, WakeCall, WakeEar, arming, bounded, classify, heartbeat_allows,
    load_spotter, model_problems, parse_version, version_ok)

SERVER_SIDE_TALK = Path(r"C:\medcareai\MedAiCarePlus\app\services\side_talk.py")
ALLOWED = {"stop_all": False, "microphone": True, "mic_muted": False, "wake_call": True}


# ── the spotter: the server's keywords, settings and pinned files ────────
def test_the_keywords_and_settings_are_the_servers():
    # 小慈 in all four tones of cí (0.18.8, the calibration of 17 Nov 2026 on the user's own calls), one label for all
    assert wake.KEYWORDS == ("x iǎo c í @小慈\nx iǎo c ì @小慈\nx iǎo c ǐ @小慈\nx iǎo c ī @小慈\n"
                             "x iǎo ch ī @小慈\nx iǎo s ì @小慈\nr ì x ī @日希\nR IY1 CH IY0 @Reachy\n")
    assert wake.LABELS == ("小慈", "日希", "Reachy")                     # each label once
    assert "x iǎo ch í" not in wake.KEYWORDS                           # only the requested chī variant was added
    assert (wake.KWS_THRESHOLD, wake.KWS_SCORE, wake.MAX_ACTIVE_PATHS, wake.NUM_TRAILING_BLANKS, wake.NUM_THREADS,
            wake.PROVIDER) == (0.15, 1.0, 4, 1, 1, "cpu")
    # never a "Reachy Mini" keyword (the shorter one fires first), never a label with a space (fails to load)
    assert all(" " not in label for label in wake.LABELS) and "Mini" not in wake.KEYWORDS


@pytest.mark.skipif(not SERVER_SIDE_TALK.is_file(), reason="the server's working copy is not on this machine")
def test_the_keywords_threshold_and_pins_equal_the_servers_side_talk():
    source = SERVER_SIDE_TALK.read_text(encoding="utf-8")
    assert re.search(r'^KEYWORDS\s*=\s*"(.*)"', source, re.M).group(1).encode().decode("unicode_escape") \
        .encode("latin-1").decode("utf-8") == wake.KEYWORDS
    assert float(re.search(r"^KWS_THRESHOLD\s*=\s*([\d.]+)", source, re.M).group(1)) == wake.KWS_THRESHOLD
    assert float(re.search(r"^KWS_SCORE\s*=\s*([\d.]+)", source, re.M).group(1)) == wake.KWS_SCORE
    for name, digest in MODEL_SHA256.items():
        assert f'"kws/{name}": "{digest}"' in source
    call = re.search(r"KeywordSpotter\((.*?)\)\n", source, re.S).group(1)
    assert "max_active_paths=4" in call and "num_trailing_blanks=1" in call and "num_threads=1" in call


def test_the_model_files_live_next_to_the_listeners_voice_detector():
    assert wake.KWS_DIR == voice_module.STT_DIR / "kws"
    assert set(MODEL_SHA256) == {"encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt"}
    assert wake.VAD_MIN_SPEECH_SECONDS == voice_module.MIN_SPEECH_SECONDS
    assert wake.VAD_WINDOW == voice_module.VAD_WINDOW
    samples = np.array([0.0, 0.5, -1.0, 1.0, 2.0, -0.25], np.float32)
    assert wake.to_pcm16(samples) == voice_module.to_pcm16(samples)


@pytest.mark.parametrize("text, version, ok", [
    ("1.12.0", (1, 12, 0), True), ("1.12", (1, 12), True), ("2.0.1", (2, 0, 1), True),
    ("1.12.1.dev20250101", (1, 12, 1), True), ("v1.13.0", (1, 13, 0), True), ("1.11.9", (1, 11, 9), False),
    ("1.9.30", (1, 9, 30), False), (None, None, False), ("", None, False), ("unknown", None, False),
])
def test_the_sherpa_onnx_version_must_be_1_12_or_newer(text, version, ok):
    assert parse_version(text) == version and version_ok(text) is ok


class FakeKwsStream:
    def __init__(self):
        self.fed, self.ready = 0, 0

    def accept_waveform(self, rate, samples):
        assert rate == RATE
        self.fed += len(samples)
        self.ready += 1


class FakeKws:
    """sherpa_onnx.KeywordSpotter as Spotter uses it: `words` are the results its decodes give, one per decode."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.keywords = Path(kwargs["keywords_file"]).read_text(encoding="utf-8")
        self.words, self.decodes, self.resets = [], 0, 0

    def create_stream(self):
        return FakeKwsStream()

    def is_ready(self, stream):
        return stream.ready > 0

    def decode_stream(self, stream):
        stream.ready -= 1
        self.decodes += 1

    def get_result(self, stream):
        return self.words.pop(0) if self.words else ""

    def reset_stream(self, stream):
        self.resets += 1


def model_folder(tmp_path):
    for name in MODEL_SHA256:
        (tmp_path / name).write_bytes(name.encode())
    return tmp_path


def pinned(path):
    return MODEL_SHA256[Path(path).name]


def sherpa(version="1.12.1", error=None):
    built = []

    def keyword_spotter(**kwargs):
        if error is not None:
            raise error
        built.append(FakeKws(**kwargs))
        return built[-1]

    return types.SimpleNamespace(__version__=version, KeywordSpotter=keyword_spotter), built


def test_the_spotter_loads_with_exactly_the_servers_settings(tmp_path):
    module, built = sherpa()
    spotter, why = load_spotter(model_folder(tmp_path), importer=lambda: module, digest=pinned, keywords_dir=tmp_path)
    assert why is None and isinstance(spotter, Spotter) and spotter.version == "1.12.1"
    (kws,) = built
    assert kws.keywords == wake.KEYWORDS
    assert {key: value for key, value in kws.kwargs.items() if key != "keywords_file"} == {
        "tokens": str(tmp_path / "tokens.txt"), "encoder": str(tmp_path / "encoder.int8.onnx"),
        "decoder": str(tmp_path / "decoder.onnx"), "joiner": str(tmp_path / "joiner.int8.onnx"), "num_threads": 1,
        "keywords_score": 1.0, "keywords_threshold": 0.15, "max_active_paths": 4, "num_trailing_blanks": 1,
        "provider": "cpu"}


def test_the_keywords_file_is_the_processs_own_and_gone_once_the_spotter_is_built(tmp_path):
    (tmp_path / "medcare_wake_keywords.txt").mkdir()   # the old fixed name, blocked (another account's file in /tmp)
    module, built = sherpa()
    spotter, why = load_spotter(model_folder(tmp_path), importer=lambda: module, digest=pinned, keywords_dir=tmp_path)
    assert why is None and built[0].keywords == wake.KEYWORDS   # read while it was built
    used = Path(built[0].kwargs["keywords_file"])
    assert used.parent == tmp_path and used.name != "medcare_wake_keywords.txt" and not used.exists()
    failing, _ = sherpa(error=RuntimeError("no"))
    assert load_spotter(tmp_path, importer=lambda: failing, digest=pinned, keywords_dir=tmp_path)[0] is None
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([*MODEL_SHA256, "medcare_wake_keywords.txt"])


def test_a_model_file_that_is_not_the_pinned_one_turns_the_wake_call_off(tmp_path):
    module, built = sherpa()
    folder = model_folder(tmp_path)   # files with other bytes: the real SHA-256 check refuses them
    spotter, why = load_spotter(folder, importer=lambda: module, keywords_dir=tmp_path)
    assert spotter is None and "not the pinned file" in why and built == []
    (folder / "joiner.int8.onnx").unlink()
    assert "no joiner.int8.onnx" in "; ".join(model_problems(folder, pinned))
    assert model_problems(model_folder(tmp_path), pinned) == []


@pytest.mark.parametrize("case, expected", [
    ("missing", "cannot be imported"), ("old", "older than 1.12"), ("no version", "older than 1.12"),
    ("load fails", "did not load"),
])
def test_without_a_usable_sherpa_onnx_the_wake_call_is_off_and_the_app_runs_on(tmp_path, case, expected):
    if case == "missing":
        def importer():
            raise ImportError("No module named 'sherpa_onnx'")
    else:
        version = {"old": "1.11.9", "no version": None}.get(case, "1.12.0")
        module, _ = sherpa(version, error=RuntimeError("Cannot find ID for token Mini") if case == "load fails"
                           else None)

        def importer():
            return module
    spotter, why = load_spotter(model_folder(tmp_path), importer=importer, digest=pinned, keywords_dir=tmp_path)
    assert spotter is None and expected in why


def test_the_spotter_decodes_what_is_ready_and_resets_its_stream_after_each_hit():
    kws = FakeKws(keywords_file=__file__)
    spotter = Spotter(kws)
    stream = spotter.stream()
    kws.words = ["", "小慈"]
    assert spotter.accept(stream, np.zeros(320, np.float32)) == []      # one decode ready: nothing heard
    assert spotter.accept(stream, np.zeros(320, np.float32)) == ["小慈"] and kws.resets == 1
    assert stream.fed == 640 and kws.decodes == 2


# ── the ring and the upload's bounds ─────────────────────────────────────
def test_the_ring_keeps_the_last_seconds_by_absolute_index_across_its_wrap():
    ring = Ring(seconds=0.01)   # 160 samples
    data = np.arange(500, dtype=np.float32)
    for start in range(0, 500, 70):
        ring.add(data[start:start + 70])
    assert ring.end == 500 and ring.start == 340
    assert np.array_equal(ring.slice(0, 500), data[340:500])
    assert np.array_equal(ring.slice(400, 450), data[400:450])
    ring.add(np.arange(1000, 1400, dtype=np.float32))   # more than it holds at once
    assert ring.end == 900 and np.array_equal(ring.slice(740, 900), np.arange(1240, 1400, dtype=np.float32))
    assert len(ring.slice(950, 990)) == 0


def test_the_upload_is_padded_to_0_3_s_cut_to_15_s_and_never_odd():
    assert len(bounded(b"\x01\x02" * 100)) == MIN_UPLOAD_BYTES == 9600
    long = bytes(range(256)) * 2000
    assert len(bounded(long)) == MAX_UPLOAD_BYTES == 480000 and bounded(long) == long[:MAX_UPLOAD_BYTES]
    assert len(bounded(b"\x00" * 10001)) == 10000


# ── the ear: the gate, the utterance, the queue ──────────────────────────
class MarkerSpotter:
    """Spotter stand-in: hears its name in a piece that holds a sample at or above 0.5 (the test's marker)."""

    version = "1.12.0"

    def __init__(self, label="小慈"):
        self.label, self.streams, self.fed = label, 0, 0

    def stream(self):
        self.streams += 1
        return object()

    def accept(self, stream, samples):
        self.fed += len(samples)
        return [self.label] if np.any(samples >= 0.5) else []


class EnergyVad:
    """silero stand-in with the listener's timing: speech after 8 loud windows (0.256 s), its end after 16 quiet ones
    (0.512 s)."""

    ONSET_WINDOWS = 8

    def __init__(self):
        self.reset()

    def reset(self):
        self.loud = self.quiet = 0
        self.speech = False

    def accept_waveform(self, window):
        assert len(window) == wake.VAD_WINDOW
        if np.max(np.abs(window)) > 0.05:
            self.loud, self.quiet = self.loud + 1, 0
        else:
            self.quiet += 1
            if not self.speech:
                self.loud = 0
        if not self.speech and self.loud >= self.ONSET_WINDOWS:
            self.speech = True
        elif self.speech and self.quiet >= 16:
            self.speech, self.loud = False, 0

    def is_speech_detected(self):
        return self.speech

    def empty(self):
        return True

    def pop(self):
        raise AssertionError("no segments")


def silence(seconds):
    return np.zeros(int(round(seconds * RATE)), np.float32)


def speech(seconds, marker_at=None):
    data = np.full(int(round(seconds * RATE)), 0.2, np.float32)
    if marker_at is not None:
        data[int(round(marker_at * RATE))] = 0.9
    return data


def make_ear(gated=True, allowed=lambda: True, spotter=None):
    heard = []
    ear = WakeEar(spotter or MarkerSpotter(), vad_factory=EnergyVad if gated else None, on_utterance=heard.append,
                  hits_allowed=allowed)
    ear.arm(float("inf"))
    return ear, heard


def feed(ear, audio, chunk=320):
    for start in range(0, len(audio), chunk):
        ear.feed(audio[start:start + chunk])
        ear.run_pending()


def test_a_name_at_the_start_of_speech_sends_from_before_the_speech_to_its_end():
    ear, heard = make_ear()
    feed(ear, np.concatenate([silence(1.0), speech(1.5, marker_at=0.6), silence(2.2)]))
    (utterance,) = heard
    assert utterance.label == "小慈" and len(utterance.pcm) % 2 == 0
    # the hit came ~1.6 s into the stream: 1 s before it reaches back past the speech's start (1.0 s)
    assert utterance.hit_ms == 1000
    samples = np.frombuffer(utterance.pcm, "<i2")
    start = 1.6 + 320 / RATE - 1.0   # the hit is known at the end of the chunk that held it
    assert start <= 1.0 and np.count_nonzero(samples[:int((1.0 - start) * RATE) - 10]) == 0
    # The detector includes its own quiet tail; the turn then waits END_PAUSE_SECONDS.
    assert start + utterance.seconds == pytest.approx(
        ear._speech_end / RATE + wake.END_PAUSE_SECONDS, abs=0.01)
    assert ear.hits == 1


def test_a_name_at_the_end_of_a_long_sentence_reaches_back_at_most_6_s():
    ear, heard = make_ear()
    feed(ear, np.concatenate([silence(1.0), speech(7.0, marker_at=6.8), silence(2.2)]))
    (utterance,) = heard
    assert utterance.hit_ms == int(PRE_HIT_MAX_SECONDS * 1000)


def test_a_name_a_short_while_into_speech_reaches_back_to_just_before_the_speech():
    ear, heard = make_ear()
    feed(ear, np.concatenate([silence(1.0), speech(2.5, marker_at=1.8), silence(2.2)]))
    (utterance,) = heard
    # the speech began at 1.0 s and the name ~1.8 s later: more than PRE_HIT_SECONDS back, to SPEECH_LEAD_SECONDS
    # before the voice detector's start of the speech (known to its 32 ms window)
    assert PRE_HIT_SECONDS * 1000 < utterance.hit_ms < PRE_HIT_MAX_SECONDS * 1000
    samples = np.frombuffer(utterance.pcm, "<i2")
    first_sound = np.flatnonzero(samples)[0] / RATE
    assert SPEECH_LEAD_SECONDS - 0.04 <= first_sound <= SPEECH_LEAD_SECONDS + 0.04


def test_talk_that_goes_on_after_the_name_waits_for_the_turn_to_end():
    ear, heard = make_ear()
    feed(ear, np.concatenate([silence(1.0), speech(6.0, marker_at=0.5), silence(2.2)]))
    (utterance,) = heard
    assert utterance.seconds > 6.0
    assert ear._capture is None


class CountVad:
    """Detector speech intervals in absolute samples; no model, wall clock or silence hangover."""

    def __init__(self, intervals):
        self.intervals = [(int(start * RATE), int(end * RATE)) for start, end in intervals]
        self.reset()

    def reset(self):
        self.fed = 0

    def accept_waveform(self, samples):
        self.fed += len(samples)

    def is_speech_detected(self):
        return any(start < self.fed <= end for start, end in self.intervals)

    def empty(self):
        return True


@pytest.mark.parametrize("intervals, hit, total, capped", [
    ([(1.0, 2.0), (2.6, 5.0), (5.6, 8.0)], 1.6, 10.0, False),  # name, long sentence, 0.6 s pauses
    ([(1.0, 4.0), (4.6, 5.5)], 5.0, 7.5, False),              # request, comma, name at the end
    ([(1.0, 2.0), (3.0, 5.0)], 1.6, 7.0, False),              # name, 1 s pause, request
    ([(1.0, 2.0), (4.0, 6.0)], 1.6, 8.0, False),              # 2 s pause ends the first turn
    ([(1.0, 22.0)], 1.6, 24.0, True),                         # keep the start of a turn over 15 s
])
def test_capture_keeps_the_hits_turn_and_caps_its_end(intervals, hit, total, capped, monkeypatch):
    vad = CountVad(intervals)
    heard, completed, bounded_lengths = [], [], []
    original_bounded = wake.bounded

    def record_bound(pcm):
        bounded_lengths.append(len(pcm))
        return original_bounded(pcm)

    monkeypatch.setattr(wake, "bounded", record_bound)
    spotter = MarkerSpotter()
    ear = WakeEar(spotter, vad_factory=lambda: vad,
                  on_utterance=lambda utterance: (heard.append(utterance), completed.append(ear._ring.end)))
    ear.arm(float("inf"))
    audio = silence(total)
    for start, end in intervals:
        audio[int(start * RATE):int(end * RATE)] = 0.2
    audio[int(hit * RATE)] = 0.9
    feed(ear, audio)
    (utterance,) = heard
    # feed() uses 320-sample chunks: the marker is reported at that chunk's end.
    hit_sample = (int(hit * RATE) // 320 + 1) * 320
    first_onset = (int(intervals[0][0] * RATE) // wake.VAD_WINDOW + 1) * wake.VAD_WINDOW
    turn_start = first_onset - int(wake.VAD_MIN_SPEECH_SECONDS * RATE)
    start = max(0, hit_sample - int(PRE_HIT_MAX_SECONDS * RATE),
                min(hit_sample - int(PRE_HIT_SECONDS * RATE), turn_start - int(SPEECH_LEAD_SECONDS * RATE)))
    assert utterance.hit_ms == round((hit_sample - start) * 1000 / RATE)
    # The 2 s pause ends this capture before the second interval; shorter pauses keep all intervals.
    last = intervals[0][1] if intervals == [(1.0, 2.0), (4.0, 6.0)] else intervals[-1][1]
    last_speech = int(last * RATE) // wake.VAD_WINDOW * wake.VAD_WINDOW
    end = start + int(wake.MAX_UPLOAD_SECONDS * RATE) if capped else (
        last_speech + int(wake.END_PAUSE_SECONDS * RATE))
    assert utterance.pcm == wake.to_pcm16(audio[start:end])
    assert bounded_lengths == [(end - start) * 2]
    assert bounded_lengths[0] <= MAX_UPLOAD_BYTES   # bounded() never needs to trim this capture
    assert end <= completed[0] < end + wake.VAD_WINDOW + 320
    if capped:
        assert utterance.seconds == wake.MAX_UPLOAD_SECONDS
        assert np.max(np.frombuffer(utterance.pcm, "<i2")) > 20000   # name marker still present


def test_the_owners_turn_limits_and_ring_history():
    assert (wake.END_PAUSE_SECONDS, PRE_HIT_MAX_SECONDS, wake.MAX_UPLOAD_SECONDS) == (1.5, 6.0, 15.0)
    assert wake.RING_SECONDS >= PRE_HIT_MAX_SECONDS + wake.MAX_UPLOAD_SECONDS + wake.SPOT_LEAD_SECONDS


def test_the_upload_limit_equals_the_servers_wake_limit():
    server = SERVER_SIDE_TALK.with_name("wake.py")
    if not server.is_file():
        pytest.skip("the server's working copy is not on this machine")
    source = server.read_text(encoding="utf-8")
    assert float(re.search(r"^MAX_SECONDS\s*=\s*([\d.]+)", source, re.M).group(1)) == wake.MAX_UPLOAD_SECONDS == 15.0


def test_the_gate_keeps_the_spotter_resting_in_silence_and_starts_it_before_the_speech():
    spotter = MarkerSpotter()
    ear, heard = make_ear(spotter=spotter)
    feed(ear, silence(5.0))
    assert spotter.streams == 0 and spotter.fed == 0 and ear.spotted_seconds == 0
    assert ear.audio_seconds == pytest.approx(5.0)
    # a name said right as the speech begins, before the voice detector can say so (0.25 s): the lead catches it
    feed(ear, np.concatenate([speech(1.0, marker_at=0.05), silence(2.2)]))
    assert spotter.streams == 1 and len(heard) == 1
    assert 1.0 < ear.spotted_seconds < 3.0   # from SPOT_LEAD_SECONDS before the speech to a tail after its end


class LateVad(EnergyVad):
    """A voice detector whose onset lags the speech, as silero's may: speech only after 18 loud windows (0.58 s), so
    the start the ear reckons back from it (VAD_MIN_SPEECH_SECONDS) falls 0.33 s inside the speech."""

    ONSET_WINDOWS = 18


class RecordingSpotter(MarkerSpotter):
    def __init__(self):
        super().__init__()
        self.pieces = []

    def accept(self, stream, samples):
        self.pieces.append(np.array(samples))
        return super().accept(stream, samples)


def test_the_spotter_starts_half_a_second_before_a_late_onset_so_a_name_said_first_is_caught():
    spotter = RecordingSpotter()
    heard = []
    ear = WakeEar(spotter, vad_factory=LateVad, on_utterance=heard.append, hits_allowed=lambda: True)
    ear.arm(float("inf"))
    start = 32 * wake.VAD_WINDOW   # the speech begins on a window's edge (1.024 s)
    feed(ear, np.concatenate([np.zeros(start, np.float32), speech(1.0, marker_at=0.1), silence(2.2)]))
    # the detector says speech at the end of its 18th loud window; the ear reckons the start 0.25 s back from there,
    # 0.33 s after the true start, and the spotter begins SPOT_LEAD_SECONDS before that: before the true start
    reckoned = (32 + LateVad.ONSET_WINDOWS) * wake.VAD_WINDOW - int(wake.VAD_MIN_SPEECH_SECONDS * RATE)
    fed = np.concatenate(spotter.pieces)
    leading = int(np.flatnonzero(fed)[0])   # the silence the spotter got before the speech
    assert leading == start - (reckoned - int(wake.SPOT_LEAD_SECONDS * RATE)) > 0
    # the name 0.1 s into the speech, before the reckoned start: only the lead catches it
    assert len(heard) == 1 and heard[0].label == "小慈"


def test_without_the_voice_detector_the_spotter_decodes_everything():
    spotter = MarkerSpotter()
    ear, heard = make_ear(gated=False, spotter=spotter)
    feed(ear, np.concatenate([silence(2.0), np.full(320, 0.9, np.float32), silence(3.0)]))
    (utterance,) = heard
    assert spotter.fed == pytest.approx(ear.audio_seconds * RATE) == 32000 + 320 + 48000
    assert utterance.hit_ms == 1000 and utterance.seconds == PRE_HIT_SECONDS + POST_HIT_SECONDS


def test_a_voice_detector_that_does_not_load_means_decoding_everything(caplog):
    def broken():
        raise RuntimeError("no silero")

    heard = []
    ear = WakeEar(MarkerSpotter(), vad_factory=broken, on_utterance=heard.append)
    ear.arm(float("inf"))
    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.wake"):
        feed(ear, np.concatenate([silence(1.0), np.full(320, 0.9, np.float32), silence(2.0)]))
    assert len(heard) == 1 and not ear.gated
    assert [r.message for r in caplog.records].count(
        "[WAKE] the voice detector did not load (RuntimeError): the spotter decodes all the audio") == 1


def test_a_hit_while_an_answer_is_awaited_starts_nothing():
    ear, heard = make_ear(allowed=lambda: False)
    feed(ear, np.concatenate([silence(1.0), speech(1.5, marker_at=0.6), silence(2.2)]))
    assert heard == [] and ear.ignored == 1 and ear.hits == 0


def test_disarming_forgets_the_utterance_being_taken_and_feeds_nothing():
    spotter = MarkerSpotter()
    ear, heard = make_ear(spotter=spotter)
    feed(ear, np.concatenate([silence(1.0), speech(1.0, marker_at=0.6)]))   # the hit; the utterance not done yet
    assert ear._capture is not None
    ear.disarm()
    assert not ear.wants_audio()
    ear.feed(speech(0.5, marker_at=0.2))
    assert ear.run_pending() == 0   # nothing was queued while disarmed
    ear.arm(float("inf"))
    feed(ear, silence(3.0))
    assert heard == [] and ear._capture is None


def test_chunks_fed_before_a_disarm_are_dropped_and_the_next_arming_starts_afresh():
    ear, heard = make_ear()
    for start in range(0, RATE, 320):
        ear.feed(speech(1.0)[start:start + 320])
    ear.disarm()
    ear.arm(float("inf"))
    assert ear.run_pending() == 0 and ear.audio_seconds == 0


def test_re_arming_after_a_lapsed_answer_starts_afresh_never_across_the_gap():
    now = [100.0]
    heard = []
    ear = WakeEar(MarkerSpotter(), vad_factory=EnergyVad, on_utterance=heard.append, hits_allowed=lambda: True,
                  clock=lambda: now[0])
    ear.arm(until=130.0)
    feed(ear, np.concatenate([silence(1.0), speech(1.0, marker_at=0.6)]))   # the hit; the utterance not done yet
    now[0] = 110.0
    ear.arm(until=140.0)   # the next beat, still fresh: the utterance goes on
    feed(ear, speech(0.2))
    assert ear._capture is not None
    now[0] = 141.0         # then no answer for 30 s and no disarm between (a stalled heartbeat): nothing is fed
    assert not ear.wants_audio()
    ear.arm(until=171.0)
    feed(ear, silence(3.0))
    assert heard == [] and ear._capture is None   # never audio from before the gap spliced to audio after it
    assert ear._ring.end == 3 * RATE                # the ring began at the new arming


def test_the_ear_wants_audio_only_while_armed_and_its_answer_is_fresh():
    now = [100.0]
    ear = WakeEar(MarkerSpotter(), clock=lambda: now[0])
    assert not ear.wants_audio()
    ear.arm(until=130.0)
    assert ear.wants_audio()
    now[0] = 130.0
    assert not ear.wants_audio()


def test_a_full_queue_pushes_the_oldest_chunk_out_and_counts_it():
    ear, _ = make_ear()
    for _ in range(int(3.0 * RATE / 320)):
        ear.feed(np.zeros(320, np.float32))
    assert ear._queued <= QUEUE_SECONDS * RATE and ear.dropped == int(3.0 * RATE / 320) - int(QUEUE_SECONDS * RATE / 320)


def test_the_ears_own_thread_takes_the_chunks_and_hands_over_the_utterance():
    done = threading.Event()
    heard = []

    def got(utterance):
        heard.append(utterance)
        done.set()

    ear = WakeEar(MarkerSpotter(), vad_factory=EnergyVad, on_utterance=got)
    ear.start()
    try:
        ear.arm(float("inf"))
        audio = np.concatenate([silence(0.5), speech(1.0, marker_at=0.5), silence(2.2)])
        for start in range(0, len(audio), 320):
            ear.feed(audio[start:start + 320])
            time.sleep(0.0005)
        assert done.wait(5.0)
    finally:
        ear.stop()
    assert heard[0].label == "小慈" and ear._thread is None


def test_a_spotter_that_keeps_failing_is_logged_once_and_the_ear_goes_on(caplog):
    class Broken(MarkerSpotter):
        def accept(self, stream, samples):
            raise RuntimeError("onnx")

    ear = WakeEar(Broken(), on_utterance=lambda utterance: None)   # ungated: every chunk reaches the spotter
    with caplog.at_level(logging.ERROR, logger="medcare_reachy.bridge.wake"):
        ear.start()
        try:
            ear.arm(float("inf"))
            for _ in range(40):
                ear.feed(np.zeros(320, np.float32))
                time.sleep(0.002)
            deadline = time.monotonic() + 3
            while ear.failures < 5 and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            ear.stop()
    assert ear.failures >= 5
    assert len([r for r in caplog.records if "the name spotter failed" in r.message]) == 1


# ── what the heartbeat allows, and the arming ────────────────────────────
@pytest.mark.parametrize("answer, allowed", [
    (None, False),
    ({}, False),                                                     # an older server: no wake_call
    ({"stop_all": False, "microphone": True, "mic_muted": False}, False),
    ({**ALLOWED, "wake_call": False}, False),
    ({**ALLOWED, "wake_call": "true"}, False),
    ({**ALLOWED, "stop_all": True}, False),
    ({"stop_all": True, "microphone": False, "wake_call": False}, False),   # the server's stop_all for this robot
    ({**ALLOWED, "microphone": False}, False),
    ({key: value for key, value in ALLOWED.items() if key != "microphone"}, False),
    ({**ALLOWED, "mic_muted": True}, False),
    ({key: value for key, value in ALLOWED.items() if key != "mic_muted"}, False),   # a failed read on the server
    (ALLOWED, True),
])
def test_only_a_heartbeat_that_says_wake_call_true_with_the_microphone_on_allows_listening(answer, allowed):
    assert heartbeat_allows(answer)[0] is allowed


@pytest.mark.parametrize("change, armed, reason", [
    ({}, True, "the server says wake_call true"),
    ({"usable": False}, False, "the spotter is not usable"),
    ({"busy": "a task runs"}, False, "a task runs"),
    ({"answer_at": None}, False, "no heartbeat answer yet"),
    ({"now": 100.0 + WAKE_FRESH_SECONDS}, False, "no heartbeat answer for 30 s"),
    ({"now": 100.0 + WAKE_FRESH_SECONDS - 0.1}, True, "the server says wake_call true"),
    ({"allowed": False, "why": "the server says wake_call false"}, False, "the server says wake_call false"),
    ({"blocked_until": 105.0}, False, "rate limited until the server's Retry-After has passed"),
    ({"blocked_until": 105.0, "now": 104.0}, False, "rate limited until the server's Retry-After has passed"),
])
def test_the_ear_is_armed_only_when_usable_allowed_fresh_idle_and_not_rate_limited(change, armed, reason):
    state = {"usable": True, "allowed": True, "why": "the server says wake_call true", "answer_at": 100.0,
             "now": 100.0, "busy": None, "blocked_until": float("-inf"), **change}
    assert arming(**state) == (armed, reason)


@pytest.mark.parametrize("answer, outcome, effect", [
    (WakeAnswer(200, None, None, "t-9"), "woke", "none"),
    (WakeAnswer(200), "unexpected", "none"),
    (WakeAnswer(404, "wake_unavailable"), "refused", "refused"),
    (WakeAnswer(403, "checkin_consent_required"), "refused", "refused"),
    (WakeAnswer(403, "Robot consent required"), "refused", "refused"),
    (WakeAnswer(401, "Invalid device token"), "refused", "refused"),
    (WakeAnswer(409, "wake_off"), "refused", "refused"),
    (WakeAnswer(409, "mic_muted"), "refused", "refused"),
    (WakeAnswer(409, "busy"), "busy", "none"),
    (WakeAnswer(429, "wake_rate_limited", 30.0), "rate_limited", "rate_limited"),
    (WakeAnswer(422, "not_confirmed"), "not_confirmed", "none"),
    (WakeAnswer(413, "audio_too_long"), "robot_bug", "bug"),
    (WakeAnswer(422, "audio_too_short"), "robot_bug", "bug"),
    (WakeAnswer(422, "audio_not_pcm16"), "robot_bug", "bug"),
    (WakeAnswer(422, None), "robot_bug", "bug"),                    # FastAPI's own validation error
    (WakeAnswer(503, "wake_check_failed"), "check_failed", "none"),
    (WakeAnswer(500, "Internal Server Error"), "server_error", "none"),
    (WakeAnswer(None, "ConnectTimeout"), "unreachable", "none"),
])
def test_every_answer_of_the_wake_route_has_its_outcome(answer, outcome, effect):
    assert classify(answer) == (outcome, effect)


# ── WakeCall: arming from the heartbeat, the post and its answers ────────
class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class WakeApp:
    """AppClient.wake stand-in: answers in turn (an exception is raised); each call recorded."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    async def wake(self, pcm, language, word, request_id):
        self.calls.append({"bytes": len(pcm), "language": language, "word": word, "request_id": request_id})
        answer = self.answers.pop(0) if self.answers else WakeAnswer(200, None, None, "t-1")
        if isinstance(answer, BaseException):
            raise answer
        return answer


class Listener:
    available = True


def wake_call(*answers, listener=None, clock=None, language="zh-TW"):
    clock = clock or Clock()
    ear = WakeEar(MarkerSpotter(), clock=clock)
    pauses = []

    async def sleep(seconds):
        pauses.append(seconds)

    ids = iter(f"req-{n}" for n in range(1, 100))
    call = WakeCall(ear, WakeApp(*answers), language=language, listener=listener or Listener(), clock=clock,
                    sleep=sleep, new_id=lambda: next(ids))
    call.pauses = pauses
    return call, ear, clock


UTTERANCE = Utterance(pcm=b"\x01\x00" * 32000, label="小慈", hit_ms=1000, seconds=2.0)


def test_wake_call_is_announced_only_while_the_spotter_and_the_listener_work():
    call, _, _ = wake_call()
    assert call.features() == ["wake_call"]
    off = Listener()
    off.available = False
    assert wake_call(listener=off)[0].features() == []
    assert WakeCall(None, WakeApp()).features() == []


def test_a_fresh_heartbeat_that_allows_it_arms_the_ear_until_the_answer_is_30_s_old(caplog):
    call, ear, clock = wake_call()
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        call.heartbeat(ALLOWED)
        assert call.sync(None) and ear.wants_audio()
        call.sync(None)   # no change: no second line
        clock.t += WAKE_FRESH_SECONDS - 1
        assert ear.wants_audio()   # the ear itself stops at the answer's age, between beats
        clock.t += 1.0
        assert not ear.wants_audio()
        assert not call.sync(None) and not ear.armed
    lines = [r.message for r in caplog.records if r.message.startswith("[WAKE]")]
    assert lines[0] == "[WAKE] armed: listening for 小慈 / 日希 / Reachy while idle (the server says wake_call true)"
    assert lines[1] == "[WAKE] disarmed: no heartbeat answer for 30 s"
    assert len([line for line in lines if "armed" in line]) == 2


@pytest.mark.parametrize("answer", [{**ALLOWED, "wake_call": False}, {"stop_all": True, "microphone": False},
                                    {**ALLOWED, "mic_muted": True}, {**ALLOWED, "microphone": False},
                                    {k: v for k, v in ALLOWED.items() if k != "wake_call"}])
def test_a_withdrawal_disarms_within_the_beat_that_says_it(answer):
    call, ear, _ = wake_call()
    call.heartbeat(ALLOWED)
    call.sync(None)
    call.heartbeat(answer)
    assert not call.sync(None) and not ear.wants_audio()


def test_a_post_sends_the_utterance_with_a_fresh_request_id_and_a_200_does_nothing_else(caplog):
    call, ear, clock = wake_call(WakeAnswer(200, None, None, "t-9"), language="en")
    call.heartbeat(ALLOWED)
    call.sync(None)
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        assert asyncio.run(call.post(UTTERANCE)) == "woke"
    assert call.app.calls == [{"bytes": 64000, "language": "en", "word": "小慈", "request_id": "req-1"}]
    assert ear.armed and call.answers == ["woke"]
    messages = [r.message for r in caplog.records]
    assert "[WAKE] heard 小慈 1000 ms into the utterance; uploading 2.0 s" in messages
    assert "[WAKE] answer: 200 -, woke, 0.0 s" in messages
    # hits are ignored for the gap after the answer, then taken again
    assert not call.hits_allowed()
    clock.t += POST_GAP_SECONDS
    assert call.hits_allowed()


@pytest.mark.parametrize("failures", [
    [WakeAnswer(None, "ConnectTimeout")], [WakeAnswer(503, "wake_check_failed")],
    [WakeAnswer(None, "ReadTimeout"), WakeAnswer(502, "Bad Gateway")], [RuntimeError("anything")]])
def test_a_timeout_no_connection_or_5xx_is_retried_with_the_same_request_id(failures):
    call, _, _ = wake_call(*failures, WakeAnswer(200, None, None, "t-2"))
    assert asyncio.run(call.post(UTTERANCE)) == "woke"
    assert [c["request_id"] for c in call.app.calls] == ["req-1"] * (len(failures) + 1)
    assert call.pauses == [wake.RETRY_PAUSE_SECONDS] * len(failures)


def test_after_two_retries_an_unreachable_server_is_one_log_line_and_nothing_else(caplog):
    call, ear, _ = wake_call(*[WakeAnswer(None, "ConnectError")] * 3)
    call.heartbeat(ALLOWED)
    call.sync(None)
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        assert asyncio.run(call.post(UTTERANCE)) == "unreachable"
    assert len(call.app.calls) == WAKE_RETRIES + 1 == 3
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["[WAKE] answer: no answer from the server (ConnectError) after 3 tries, 0.0 s; 小慈 stays "
                        "asleep"]
    assert ear.armed


def test_503_after_all_retries_is_check_failed_and_the_ear_stays_armed():
    call, ear, _ = wake_call(*[WakeAnswer(503, "wake_check_failed")] * 3)
    call.heartbeat(ALLOWED)
    call.sync(None)
    assert asyncio.run(call.post(UTTERANCE)) == "check_failed" and len(call.app.calls) == 3 and ear.armed


@pytest.mark.parametrize("answer", [WakeAnswer(404, "wake_unavailable"), WakeAnswer(403, "checkin_consent_required"),
                                    WakeAnswer(401, "Invalid device token"), WakeAnswer(409, "wake_off"),
                                    WakeAnswer(409, "mic_muted")])
def test_a_refusal_disarms_until_a_heartbeat_says_wake_call_true_again(answer):
    call, ear, _ = wake_call(answer)
    call.heartbeat(ALLOWED)
    call.sync(None)
    assert asyncio.run(call.post(UTTERANCE)) == "refused"
    assert not ear.armed and call.reason.startswith("the server refused the wake call")
    assert len(call.app.calls) == 1   # never retried
    call.heartbeat({**ALLOWED, "wake_call": False})
    assert not call.sync(None)
    call.heartbeat(ALLOWED)
    assert call.sync(None) and ear.armed


@pytest.mark.parametrize("answer, outcome", [(WakeAnswer(409, "busy"), "busy"),
                                             (WakeAnswer(422, "not_confirmed"), "not_confirmed")])
def test_busy_and_a_sound_alike_leave_it_asleep_and_listening(answer, outcome):
    call, ear, _ = wake_call(answer)
    call.heartbeat(ALLOWED)
    call.sync(None)
    assert asyncio.run(call.post(UTTERANCE)) == outcome and ear.armed and len(call.app.calls) == 1


@pytest.mark.parametrize("retry_after, wait", [(45.0, 45.0), (None, RETRY_AFTER_DEFAULT)])
def test_a_rate_limit_disarms_until_retry_after_has_passed(retry_after, wait):
    call, ear, clock = wake_call(WakeAnswer(429, "wake_rate_limited", retry_after))
    call.heartbeat(ALLOWED)
    call.sync(None)
    assert asyncio.run(call.post(UTTERANCE)) == "rate_limited" and not ear.armed
    clock.t += wait - 1
    call.heartbeat(ALLOWED)
    assert not call.sync(None)
    clock.t += 1
    call.heartbeat(ALLOWED)
    assert call.sync(None)


@pytest.mark.parametrize("answer", [WakeAnswer(413, "audio_too_long"), WakeAnswer(422, "audio_not_pcm16")])
def test_audio_the_server_refuses_is_logged_as_a_robot_bug(caplog, answer):
    call, ear, _ = wake_call(answer)
    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.wake"):
        assert asyncio.run(call.post(UTTERANCE)) == "robot_bug"
    assert "a robot bug" in caplog.records[-1].message


def test_a_hit_from_the_ears_thread_is_posted_from_the_loop_and_no_second_hit_is_taken_meanwhile():
    call, ear, _ = wake_call()

    async def scenario():
        call.heartbeat(ALLOWED)
        call.sync(None)   # on the bridge's loop
        thread = threading.Thread(target=call.utterance, args=(UTTERANCE,))
        thread.start()
        thread.join()
        assert call.posting and not call.hits_allowed()   # at once, on the ear's thread
        for _ in range(100):
            if call.answers:
                break
            await asyncio.sleep(0.001)
        return call.answers

    assert asyncio.run(scenario()) == ["woke"] and not call.posting
    assert len(call.app.calls) == 1


@pytest.mark.parametrize("stop", ["a beat mutes the microphone", "its answer lapses"])
def test_an_utterance_the_ear_finishes_as_listening_stops_is_never_sent(caplog, stop):
    call, ear, clock = wake_call()

    async def scenario():
        call.heartbeat(ALLOWED)
        call.sync(None)
        thread = threading.Thread(target=call.utterance, args=(UTTERANCE,))   # the ear finishes the utterance ...
        thread.start()
        thread.join()
        if stop == "a beat mutes the microphone":   # ... as the loop disarms it, before the post is started
            call.heartbeat({**ALLOWED, "mic_muted": True})
            call.sync(None)
        else:
            clock.t += WAKE_FRESH_SECONDS
        for _ in range(20):
            await asyncio.sleep(0)

    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        asyncio.run(scenario())
    assert call.app.calls == [] and call.answers == [] and not call.posting and call.hits_allowed()
    assert any("nothing sent" in r.message for r in caplog.records)


def test_a_rate_limit_is_logged_once_never_at_every_beat_while_it_lasts(caplog):
    call, ear, clock = wake_call(WakeAnswer(429, "wake_rate_limited", 3600.0))
    call.heartbeat(ALLOWED)
    call.sync(None)
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        assert asyncio.run(call.post(UTTERANCE)) == "rate_limited"
        for _ in range(30):
            clock.t += 10
            call.heartbeat(ALLOWED)
            assert not call.sync(None)
    assert [r.message for r in caplog.records if r.message.startswith("[WAKE] disarmed")] == [
        "[WAKE] disarmed: rate limited until the server's Retry-After has passed"]
    assert "[WAKE] rate limited: not listening for 3600 s (Retry-After)" in [r.message for r in caplog.records]


def test_a_hit_with_no_bridge_loop_sends_nothing(caplog):
    call, _, _ = wake_call()
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        call.utterance(UTTERANCE)
    assert call.app.calls == [] and not call.posting


def test_while_armed_the_spotters_cost_is_logged_every_10_minutes(caplog):
    call, ear, clock = wake_call()
    call.heartbeat(ALLOWED)
    call.sync(None)
    ear.audio_seconds, ear.spotted_seconds, ear.decode_cpu, ear.vad_cpu, ear.dropped = 600.0, 120.0, 18.0, 3.0, 2
    with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.wake"):
        clock.t += 599
        call.heartbeat(ALLOWED)
        call.sync(None)
        assert not [r for r in caplog.records if "spotter cost" in r.message]
        clock.t += 1
        call.heartbeat(ALLOWED)
        call.sync(None)
    (line,) = [r.message for r in caplog.records if "spotter cost" in r.message]
    assert line == ("[WAKE] spotter cost over 600 s armed: decode 18.0 s CPU (3.0 % of one core) on 120 s of 600 s "
                    "of audio decoded, voice detector 3.0 s CPU, 2 chunk(s) dropped, 0 hit(s), 0 ignored")


def test_closing_disarms_and_gives_up_a_post_under_way():
    gate = asyncio.Event()

    class SlowApp(WakeApp):
        async def wake(self, pcm, language, word, request_id):
            await gate.wait()

    async def scenario():
        call, ear, _ = wake_call()
        call.app = SlowApp()
        call.heartbeat(ALLOWED)
        call.sync(None)
        call.utterance(UTTERANCE)
        await asyncio.sleep(0.01)
        await call.close()
        return call, ear

    call, ear = asyncio.run(scenario())
    assert not ear.armed and not call.posting and call.answers == []


def test_a_pat_on_the_head_wakes_like_the_name_and_only_while_the_name_would():
    call, ear, clock = wake_call()

    async def pat():
        felt = call.touched()
        await asyncio.sleep(0)
        await asyncio.gather(*call._tasks)
        return felt

    call.heartbeat({**ALLOWED, "mic_muted": True})
    call.sync(None)
    assert asyncio.run(pat()) is False and call.app.calls == []      # she could not hear an answer

    async def allowed():
        call.heartbeat(ALLOWED)
        call.sync(None)
        return await pat(), await pat()                              # the second one within the gap

    assert asyncio.run(allowed()) == (True, False)
    assert call.app.calls == [{"bytes": 0, "language": "zh-TW", "word": "touch", "request_id": "req-1"}]
    assert call.answers == ["woke"]


# ── AppClient.wake ───────────────────────────────────────────────────────
def wake_client(handler):
    return AppClient("http://app:8001", "rdv1.token", transport=httpx.MockTransport(handler))


def test_the_wake_request_is_raw_pcm16_with_language_word_and_request_id():
    seen = {}

    def handler(request):
        seen.update(method=request.method, path=request.url.path, params=dict(request.url.params),
                    type=request.headers["content-type"], auth=request.headers["authorization"],
                    body=request.content)
        return httpx.Response(200, json={"task_id": "6f1c"})

    async def scenario():
        async with wake_client(handler) as client:
            return await client.wake(b"\x01\x00\x02\x00", "zh-TW", "小慈", "0b7c1a64-6d3f-4c55-9a4b-2a3e8e0f8b11")

    answer = asyncio.run(scenario())
    assert answer == WakeAnswer(200, None, None, "6f1c")
    assert seen == {"method": "POST", "path": "/api/device/wake", "type": "application/octet-stream",
                    "auth": "Bearer rdv1.token", "body": b"\x01\x00\x02\x00",
                    "params": {"language": "zh-TW", "word": "小慈",
                               "request_id": "0b7c1a64-6d3f-4c55-9a4b-2a3e8e0f8b11"}}


def test_a_wake_without_audio_says_it_was_a_touch():
    seen = []

    async def scenario():
        async with wake_client(lambda request: seen.append(request) or httpx.Response(200, json={"task_id": "t"})) as client:
            return await client.wake(b"", "zh-TW", "touch", "r")

    assert asyncio.run(scenario()).task_id == "t"
    assert seen[0].url.params["touch"] == "true" and seen[0].content == b""


@pytest.mark.parametrize("response, answer", [
    (httpx.Response(429, json={"detail": "wake_rate_limited"}, headers={"Retry-After": "27"}),
     WakeAnswer(429, "wake_rate_limited", 27.0)),
    (httpx.Response(429, json={"detail": "wake_rate_limited"}, headers={"Retry-After": "soon"}),
     WakeAnswer(429, "wake_rate_limited", None)),
    (httpx.Response(422, json={"detail": "not_confirmed"}), WakeAnswer(422, "not_confirmed")),
    (httpx.Response(422, json={"detail": [{"loc": ["query", "request_id"]}]}), WakeAnswer(422, None)),
    (httpx.Response(409, json={"detail": "busy"}), WakeAnswer(409, "busy")),
    (httpx.Response(503, json={"detail": "wake_check_failed"}), WakeAnswer(503, "wake_check_failed")),
    (httpx.Response(502, text="Bad Gateway"), WakeAnswer(502, "Bad Gateway")),
])
def test_the_wake_answer_carries_the_status_detail_and_retry_after(response, answer):
    async def scenario():
        async with wake_client(lambda request: response) as client:
            return await client.wake(b"\x00\x00", "en", "Reachy", "r")

    assert asyncio.run(scenario()) == answer


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("slow"), httpx.ConnectError("refused"),
                                   httpx.ReadTimeout("slow")])
def test_no_answer_is_status_none_never_an_exception_or_an_outage(error):
    def handler(request):
        raise error

    async def scenario():
        async with wake_client(handler) as client:
            answer = await client.wake(b"\x00\x00", "en", "Reachy", "r")
            return answer, client.unreachable_since

    answer, since = asyncio.run(scenario())
    assert answer == WakeAnswer(None, type(error).__name__) and since is None


# ── the listener's idle hook: the one microphone reader ──────────────────
class Ear:
    def __init__(self, wants=True, error=None):
        self.wants, self.error, self.fed = wants, error, []

    def wants_audio(self):
        return self.wants

    def feed(self, samples):
        if self.error is not None:
            raise self.error
        self.fed.append(np.array(samples))


def idle_listener(tmp_path, ear):
    from medcare_reachy.bridge.tests.test_voice import Mic, listener

    voice, mic, vad, _ = listener(tmp_path)
    voice.idle_ear = ear
    return voice, mic, vad


def run_listener(voice, mic, chunks, wait=0.3):
    from medcare_reachy.bridge.tests.test_voice import wait_for

    voice.start()
    try:
        assert wait_for(lambda: voice._thread is not None)
        mic.chunks.extend(chunks)
        wait_for(lambda: not mic.chunks, timeout=1.0)
        time.sleep(wait)
    finally:
        voice.stop()


def test_while_idle_the_listener_hands_its_chunks_to_the_ear_as_16_khz_mono(tmp_path):
    ear = Ear()
    voice, mic, vad = idle_listener(tmp_path, ear)
    stereo = np.column_stack([np.full(320, 0.2, np.float32), np.full(320, 0.4, np.float32)])
    run_listener(voice, mic, [stereo, stereo])
    assert len(ear.fed) == 2 and all(np.allclose(chunk, 0.3) and chunk.shape == (320,) for chunk in ear.fed)
    assert vad.fed == 0   # nobody's words: the listener's own voice detector heard nothing


@pytest.mark.parametrize("state", ["listening", "held", "suspended", "not wanted"])
def test_the_ear_gets_nothing_while_a_slot_listens_reachy_speaks_or_the_microphone_is_someone_elses(tmp_path, state):
    ear = Ear(wants=state != "not wanted")
    voice, mic, vad = idle_listener(tmp_path, ear)
    if state == "listening":
        voice.set_active(True, "done")
    elif state == "held":
        voice.set_active(True, "chat")
        voice.hold()
    elif state == "suspended":
        voice.suspend()
    run_listener(voice, mic, [np.zeros(320, np.float32)] * 4)
    assert ear.fed == []
    assert voice.suspended is (state == "suspended")


def test_a_failing_ear_is_logged_once_and_the_listener_goes_on(tmp_path, caplog):
    ear = Ear(error=RuntimeError("broken"))
    voice, mic, _ = idle_listener(tmp_path, ear)
    with caplog.at_level(logging.ERROR, logger="medcare_reachy.bridge.voice"):
        run_listener(voice, mic, [np.zeros(320, np.float32)] * 5)
    assert [r.message for r in caplog.records].count("the wake call's ear failed; its chunks are dropped") == 1


# ── the runner: features, arming at every heartbeat, slots and calls ─────
class BeatApp:
    def __init__(self, *responses):
        self.responses, self.payloads = list(responses), []
        self.unreachable_since = None

    async def heartbeat(self, payload, camera=None):
        self.payloads.append(payload)
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, BaseException):
            raise response
        return response


def wake_runner(*responses, voice=None, listener=None):
    call, ear, clock = wake_call(listener=listener)
    app = BeatApp(*responses)
    clips = FakeClips()
    clips.missing_count = 0
    runner = Runner(app=app, robot=FakeRobot(), clips=clips, stream=StubStream(), run_blocking=inline,
                    wake=call, voice=voice, clock=clock)
    return runner, call, ear, clock, app


def beat(runner):
    return asyncio.run(runner.heartbeat_once())


def test_the_heartbeat_announces_wake_call_only_while_it_is_usable():
    runner, call, _, _, app = wake_runner(ALLOWED)
    beat(runner)
    assert app.payloads[-1]["features"] == [*FEATURES, "family_call", "wake_call"]
    off = Listener()
    off.available = False
    runner, _, _, _, app = wake_runner(ALLOWED, listener=off)
    beat(runner)
    assert app.payloads[-1]["features"] == [*FEATURES, "family_call"]


def test_every_heartbeat_answer_arms_or_disarms_also_while_idle():
    runner, call, ear, clock, app = wake_runner(ALLOWED)
    beat(runner)
    assert ear.armed and call.reason == "the server says wake_call true"
    app.responses = [{**ALLOWED, "wake_call": False}]
    beat(runner)
    assert not ear.armed and call.reason == "the server says wake_call false"
    app.responses = [{"stop_all": False, "microphone": True, "mic_muted": False}]   # an older server
    beat(runner)
    assert not ear.armed and call.reason == "the server's answer has no wake_call"
    app.responses = [ALLOWED]
    beat(runner)
    assert ear.armed


def test_a_refused_key_disarms_at_once_and_a_lost_server_disarms_once_the_answer_is_30_s_old():
    runner, call, ear, clock, app = wake_runner(ALLOWED)
    beat(runner)
    app.responses = [NotAuthorised(status=401)]
    beat(runner)
    assert not ear.armed and call.reason == "the server answered stop_all"
    app.responses = [ALLOWED]
    beat(runner)
    assert ear.armed
    app.responses = [AppUnreachable("timeout")]
    clock.t += 20
    beat(runner)
    assert ear.armed            # the last answer is 20 s old
    clock.t += 11
    beat(runner)
    assert not ear.armed and call.reason == "no heartbeat answer for 30 s"


def test_a_slot_or_a_suspended_listener_disarms_and_its_end_arms_again():
    voice = FakeVoice(Clock())
    runner, call, ear, _, _ = wake_runner(ALLOWED, voice=voice)
    beat(runner)
    runner.slot = StubSlot()
    runner._sync_wake()
    assert not ear.armed and call.reason == "a task runs"
    runner.slot = None
    voice.suspended = True
    runner._sync_wake()
    assert not ear.armed and call.reason == "the listener is suspended"
    voice.suspended = False
    runner._sync_wake()
    assert ear.armed
    runner.request_shutdown()
    assert not ear.armed and call.reason == "the bridge is stopping"


def test_a_task_disarms_for_its_whole_slot_and_idle_arms_again(monkeypatch):
    seen = []

    class Slot:
        def __init__(self, task, **kwargs):
            self.task, self.done, self.result = task, False, "completed"

        async def tick(self):
            seen.append(ear.armed)
            self.done = True

        def stop(self, reason, abort=True):
            pass

    monkeypatch.setattr(runner_module, "SlotSession", Slot)
    runner, call, ear, _, _ = wake_runner(ALLOWED)
    beat(runner)
    assert ear.armed
    asyncio.run(runner.run_slot({"task_id": "t-1", "reason": "checkin", "doses": [], "wake": True}))
    assert seen == [False] and ear.armed


def test_a_family_call_disarms_and_has_the_microphone_to_itself(monkeypatch):
    seen = []

    class Call:
        def __init__(self, task, **kwargs):
            self.task = task

        async def run(self):
            seen.append((ear.armed, voice.suspended, call.reason))

        def stop(self, reason):
            pass

    voice = FakeVoice(Clock())
    monkeypatch.setattr(runner_module.family_call, "CallSession", Call)
    runner, call, ear, _, _ = wake_runner(ALLOWED, voice=voice)
    beat(runner)
    asyncio.run(runner.run_call({"task_id": "t-2", "reason": "family_call", "doses": []}))
    assert seen == [(False, True, "a family call runs")]
    assert voice.handovers == ["suspend", "resume"] and ear.armed


def test_wake_call_false_during_a_slot_ends_its_waiver():
    class Slot(StubSlot):
        def __init__(self):
            super().__init__()
            self.off = 0

        def wake_call_off(self):
            self.off += 1

    runner, _, _, _, app = wake_runner({**ALLOWED, "wake_call": False})
    runner.slot = Slot()
    beat(runner)
    assert runner.slot.off == 1
    app.responses = [ALLOWED]
    beat(runner)
    assert runner.slot.off == 1


def test_a_hit_moves_nothing_on_the_robot_before_the_server_confirms(monkeypatch):
    """The confirmed answer starts pre-wake; unconfirmed or busy answers never move the robot."""
    runner, call, ear, clock, _ = wake_runner(ALLOWED)
    beat(runner)
    before = list(runner.robot.calls)

    async def scenario():
        for answer in (WakeAnswer(422, "not_confirmed"), WakeAnswer(409, "busy")):
            call.app.answers = [answer]
            await call.post(UTTERANCE)
        assert runner.robot.calls == before == ["is_reachable", "restore_media"]
        call.app.answers = [WakeAnswer(200, None, None, "t-1")]
        await call.post(UTTERANCE)
        await runner.prewake.current.wait()
        assert runner.robot.calls == before + ["restore_media", "wake"]
        await runner.prewake.close()
    asyncio.run(scenario())


def test_the_bridge_starts_the_ear_only_with_the_listener_on_and_the_spotter_loaded(caplog, tmp_path):
    from medcare_reachy import service

    class Voice:
        available, models_dir, idle_ear = True, tmp_path, None

    with caplog.at_level(logging.INFO, logger="medcare_reachy"):
        off = Voice()
        off.available = False
        assert asyncio.run(service.wake_ear(off, load=lambda folder: (MarkerSpotter(), None))) is None
        failed = Voice()
        assert asyncio.run(service.wake_ear(failed, load=lambda folder: (None, "no tokens.txt"))) is None
        assert failed.idle_ear is None
        voice = Voice()
        ear = asyncio.run(service.wake_ear(voice, load=lambda folder: (MarkerSpotter(), None), kws_dir=tmp_path))
    try:
        assert isinstance(ear, WakeEar) and voice.idle_ear is ear and ear._thread is not None and ear.gated
    finally:
        ear.stop()
    messages = [r.message for r in caplog.records if "wake call" in r.message]
    assert messages[0].startswith("[STARTUP] wake call: off (the speech listener is off")
    assert messages[1] == "[STARTUP] wake call: off (no tokens.txt)"
    assert messages[2].startswith("[STARTUP] wake call: spotter loaded (sherpa-onnx 1.12.0")


def test_the_status_page_shows_whether_it_listens():
    call, _, _ = wake_call()
    call.heartbeat(ALLOWED)
    call.sync(None)
    assert call.status() == {"usable": True, "armed": True, "reason": "the server says wake_call true",
                             "last_answer": None}
    assert json.dumps(call.status())
