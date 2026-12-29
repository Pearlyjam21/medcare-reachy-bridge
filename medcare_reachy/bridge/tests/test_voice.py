"""DoneListener: phrase matching, audio conversion, and the listening thread with fake speech models."""

import logging
import threading
import time
import types

import numpy as np
import pytest

from medcare_reachy.bridge.voice import (
    DONE_MUTE_TAIL_SECONDS, ECHO_WINDOW, MAX_TURN_WAIT_SECONDS, MIN_SILENCE_SECONDS, MIN_SPEECH_SECONDS,
    MUTE_TAIL_SECONDS, SAMPLE_RATE, STT_FILES, VAD_WINDOW, DoneListener, done_phrase, to_mono_16k, without_ack)


@pytest.mark.parametrize("text,word", [
    ("我吃完了。", "吃完"), ("我吃完了", "吃完"), ("吃好了", "吃好"), ("藥吃了", "吃了"), ("已經吃過了", "吃過"),
    ("I'm finished.", "finished"), ("OK, I took it", "took it"),
    ("我還沒吃完", None), ("还没吃", None), ("I haven't finished", None), ("not yet", None),
    ("今天天氣很好", None), ("", None), (None, None),
])
def test_done_phrase(text, word):
    assert done_phrase(text) == word


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("text,word", [
    ("好了好了", "好了好了"), ("好了，我吃完了", "好了"),
    ("還沒好", None), ("好了嗎？", None), ("還沒好了好了", None), ("好了好了嗎？", None),
])
def test_repeated_done_and_questions_in_both_scripts(text, word, folded):
    from medcare_reachy.bridge.voice import _MEAL_FOLD

    assert done_phrase(text.translate(_MEAL_FOLD) if folded else text) == word


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("particle", ["啦", "喔", "哦", "啊", "呀", "吧", "耶", "囉"])
@pytest.mark.parametrize("template", ["好了好了{}", "好了{}好了{}"])
def test_repeated_done_with_particles_in_both_scripts(particle, template, folded):
    from medcare_reachy.bridge.voice import _MEAL_FOLD

    text = template.format(particle, particle)
    if folded:
        text = text.translate(_MEAL_FOLD)
    assert done_phrase(text) == text


@pytest.mark.parametrize("text", [
    "不好意思，我吃完了", "不好意思我吃完了", "沒問題，我吃完了", "我吃完了，不用擔心", "吃完了，沒事", "我不小心吃太快，吃完了",
    "吞下去了", "我喝完了", "藥吃掉了", "都吃光了", "剛吞掉", "可以了", "好了", "OK了", "吃囉", "我吃晚了", "我吃玩了",
    "I swallowed it", "yes I took them", "I already took my pill", "All gone"])
def test_ways_to_say_the_medicine_was_taken(text):
    """5 Dec 2026: any 不 or 沒 in the sentence hid the claim, and everyday ways to say it were not known."""
    assert done_phrase(text)


@pytest.mark.parametrize("text", [
    "太好了", "水好了", "我準備好了", "要吃了", "該吃藥了", "我快吃完了", "等我吃完", "吃了嗎", "吃了沒", "吃完了沒有", "誰吃了",
    "吃了一半", "昨天吃過了", "我吃完飯了", "我吃過飯了", "水喝完了", "這個吃完會想睡嗎", "我吃了，沒有", "吃不完", "almost done",
    "Are you done", "when I'm finished", "I have not taken it"])
def test_words_that_do_not_say_the_medicine_was_taken(text):
    assert done_phrase(text) is None


@pytest.mark.parametrize("text", [
    "我吃過藥了，昨天吃的", "我吃过药了，昨天吃的", "吃完了，昨天晚上", "我昨天吃了", "前天吃過了", "前天吃过了",
    "上次吃完了", "我吃完了，昨晚", "昨日，吃完了", "吃完了，大前天", "吃完了，上回", "之前，吃完了", "吃完了，以前",
    "那天，吃完了", "I took it yesterday", "Finished, last night", "Last time, I finished", "I finished, the other day",
    "I finished, LAST WEEK",
])
def test_another_time_voids_the_whole_claim(text):
    from medcare_reachy.bridge.voice import done_decision

    assert done_phrase(text) is None
    assert done_decision(text) == "another day"


@pytest.mark.parametrize("time_word", ["上個禮拜", "上个礼拜", "上個星期", "上个星期", "上個月", "上个月"])
@pytest.mark.parametrize("template", ["{}，我吃完了", "我{}吃完了", "我吃完了，{}"])
def test_another_time_in_either_script_and_any_clause(time_word, template):
    assert done_phrase(template.format(time_word)) is None


@pytest.mark.parametrize("text", [
    "我吃完了", "剛剛吃完了", "刚刚吃完了", "我剛才吃過藥了", "我刚才吃过药了", "吃完了，謝謝", "吃完了，谢谢",
    "早上吃完了", "I finished", "I finished just now", "Just now, I finished",
])
def test_current_dose_time_words_still_allow_a_claim(text):
    assert done_phrase(text)


@pytest.mark.parametrize("word", ["昨", "前天"])
def test_another_time_words_have_one_pattern_owner(word):
    import re
    from medcare_reachy.bridge import voice

    owners = [name for name, value in vars(voice).items()
              if isinstance(value, re.Pattern) and word in value.pattern]
    assert owners == ["_ANOTHER_TIME_ZH"]


@pytest.mark.parametrize("text,words", [
    ("嗯", ""), ("嗯。", ""), ("嗯嗯，", ""), ("恩", ""), ("呃，嗯", ""), ("Mm-hmm.", ""), ("Hmm", ""), ("mhm", ""),
    ("嗯，活了", "活了"), ("嗯活了", "活了"), ("嗯 我吃过了", "我吃过了"), ("呃，嗯，我去散步了", "我去散步了"),
    ("Mm, yes.", "yes."),
    ("我嗯不想", "我嗯不想"), ("活了嗯", "活了嗯"), ("恩人来了", "恩人来了"), ("额头疼", "额头疼"),
    ("哼歌", "哼歌"), ("mom", "mom"), ("hmmm, home", "home"),
])
def test_only_a_leading_mm_is_taken_off(text, words):
    assert without_ack(text) == words


def test_audio_is_mixed_to_mono_and_decimated_to_16k():
    stereo = np.ones((4800, 2), np.float32) * np.array([0.2, 0.4], np.float32)
    mono = to_mono_16k(stereo, 48000)
    assert mono.shape == (1600,) and np.allclose(mono, 0.3)
    assert to_mono_16k(np.zeros(160, np.float32), 16000).shape == (160,)
    assert len(to_mono_16k(np.zeros(441, np.float32), 44100)) == 160


class Mic:
    def __init__(self):
        self.chunks = []

    def get_audio(self):
        return (self.chunks.pop(0), 16000) if self.chunks else None


class FakeVad:
    """Emits one speech segment for every four windows it is fed: two of speech, then two of the silence that ended
    it (none while `emit` is False). `speech` is what is_speech_detected() answers; `audio` is what it was fed."""

    def __init__(self):
        self.fed, self.segments, self.resets, self.speech = 0, [], 0, False
        self.count = 0   # windows since the last reset: segments' start counts samples from there, like sherpa-onnx
        self.emit, self.audio = True, []
        self.flushes = 0

    def accept_waveform(self, samples):
        assert len(samples) == VAD_WINDOW
        self.audio.append(np.array(samples))
        self.fed += 1
        self.count += 1
        if self.emit and self.count % 4 == 0:
            self.segments.append(types.SimpleNamespace(samples=np.zeros(VAD_WINDOW * 2, np.float32),
                                                       start=(self.count - 4) * VAD_WINDOW))

    def is_speech_detected(self):
        return self.speech

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return self.segments[0]

    def pop(self):
        self.segments.pop(0)

    def reset(self):
        self.resets += 1
        self.count = 0

    def flush(self):
        """sherpa-onnx's: the speech still going on (the windows fed since the last segment) is cut where it stands."""
        self.flushes += 1
        partial = self.count % 4
        if self.emit and partial:
            self.segments.append(types.SimpleNamespace(samples=np.zeros(VAD_WINDOW * partial, np.float32),
                                                       start=(self.count - partial) * VAD_WINDOW))


def listener(tmp_path, text="我吃完了"):
    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    mic, vad = Mic(), FakeVad()
    heard_texts = []

    def transcribe(segment):
        heard_texts.append(len(segment))
        return text

    voice = DoneListener(mic, "zh-TW", tmp_path, load=lambda models_dir, language: (vad, transcribe))
    return voice, mic, vad, heard_texts


def wait_for(predicate, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_hears_finished_only_while_active(tmp_path):
    voice, mic, vad, texts = listener(tmp_path)
    voice.start()
    try:
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.05)
        assert texts == [] and voice.heard_since(0) is None   # inactive: audio is dropped unheard
        voice.set_active(True)
        start = time.monotonic()
        mic.chunks = [np.zeros(VAD_WINDOW * 2, np.float32), np.zeros(VAD_WINDOW * 2, np.float32)]
        assert wait_for(lambda: voice.heard_since(start) == "吃完")
        assert voice.heard_since(time.monotonic() + 10) is None
        voice.set_active(False)
        voice.set_active(True)
        assert voice.heard_since(start) is None   # a new listening period forgets the old claim
    finally:
        voice.stop()


def test_muted_while_the_robot_speaks(tmp_path):
    voice, mic, vad, texts = listener(tmp_path)
    voice.start()
    try:
        voice.set_active(True)
        voice.hold()
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.05)
        assert texts == [] and voice.heard_since(0) is None
        voice.release()
        assert voice.heard_since(0) is None
    finally:
        voice.stop()


def test_negated_speech_is_not_a_claim(tmp_path):
    voice, mic, vad, texts = listener(tmp_path, text="我還沒吃完")
    voice.start()
    try:
        voice.set_active(True)
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: texts)
        time.sleep(0.05)
        assert voice.heard_since(0) is None
    finally:
        voice.stop()


def chat_listener(tmp_path, words, decode_seconds=0.0, gates=()):
    """A chat listener on a fake clock (stopped at 100 s) whose SenseVoice takes `decode_seconds` of it per segment,
    and, for the n-th segment, first waits for gates[n] to be set."""
    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    clock, mic, vad = [100.0], Mic(), FakeVad()
    words, gates, decoded = iter(words), list(gates), []

    def transcribe(segment):
        if len(decoded) < len(gates):
            assert gates[len(decoded)].wait(2)
        decoded.append(len(segment))
        clock[0] += decode_seconds
        return next(words)

    voice = DoneListener(mic, "zh-TW", tmp_path, clock=lambda: clock[0],
                         load=lambda models_dir, language: (vad, transcribe))
    return voice, mic, vad, clock


def take_when_ready(voice, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        heard = voice.take_utterance_with_metrics()
        if heard is not None:
            return heard
        time.sleep(0.01)
    return None


def test_chat_hands_over_as_soon_as_the_last_segment_is_decoded_with_its_timings(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, ["我早上去散步了"], decode_seconds=0.3)
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        # No pause is waited for once it is decoded: the fake clock only moved by the 0.3 s of decoding.
        text, metrics = take_when_ready(voice)
        assert text == "我早上去散步了" and clock[0] == pytest.approx(100.3)
        # Speech ended 2 windows (64 ms) before the last sample fed; decoding took 300 ms after that.
        assert metrics == {"speech_ms": 64, "segments": 1, "vad_release_ms": 64, "stt_ms": 300, "stt_last_ms": 300,
                           "handover_ms": 364, "echo_dropped": 0, "unseen_dropped": 0, "listen_mode": "chat"}
        assert voice.take_utterance() is None
        assert voice.heard_since(0) is None               # chat words are never treated as "finished"
    finally:
        voice.stop()


def test_chat_waits_for_speech_that_resumed_while_decoding_and_joins_it(tmp_path):
    first, second = threading.Event(), threading.Event()
    voice, mic, vad, clock = chat_listener(tmp_path, ["我早上", "去散步了"], decode_seconds=0.2,
                                           gates=(first, second))
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: vad.fed == 4 and not vad.segments)    # the first segment is being decoded
        vad.speech = True                                              # ... while the patient goes on talking
        mic.chunks = [np.zeros(VAD_WINDOW * 2, np.float32)]
        first.set()
        end = time.time() + 0.15
        while time.time() < end:   # decoded, but the audio that came meanwhile has the patient speaking again
            assert voice.take_utterance() is None
            time.sleep(0.005)
        assert vad.fed == 6
        vad.speech = False
        mic.chunks = [np.zeros(VAD_WINDOW * 2, np.float32)]            # their pause ends the second segment
        assert wait_for(lambda: vad.fed == 8 and not vad.segments)
        time.sleep(0.05)
        assert voice.take_utterance() is None                          # the first is queued; the second decoding
        second.set()
        text, metrics = take_when_ready(voice)
        assert text == "我早上 去散步了"
        assert metrics["segments"] == 2 and metrics["speech_ms"] == 128
        assert metrics["stt_ms"] == 400 and metrics["stt_last_ms"] == 200
    finally:
        voice.stop()


def test_chat_drops_reachy_heard_back_as_its_own_voice(tmp_path):
    voice, mic, vad, clock = chat_listener(
        tmp_path, ["今天感觉怎么样。", "今天感觉怎么羊", "感觉", "我今天感觉怎么样呢"])
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        voice.hold()                                   # Reachy speaks ...
        voice.note_spoken("今天感觉怎么样？")
        voice.release()
        clock[0] += MUTE_TAIL_SECONDS                  # ... and listening resumes
        mic.chunks = [np.zeros(VAD_WINDOW * 12, np.float32)]
        # The same words, then a near miss, are its echo; "感觉" is too short to tell and is kept.
        text, metrics = take_when_ready(voice)
        assert text == "感觉" and metrics["echo_dropped"] == 2
        # The patient repeating Reachy's words well after listening resumed is not an echo.
        clock[0] += ECHO_WINDOW + 0.5
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        text, metrics = take_when_ready(voice)
        assert text == "我今天感觉怎么样呢" and metrics["echo_dropped"] == 0
    finally:
        voice.stop()


def heard_back(tmp_path, mode, words, windows):
    """A listener in `mode` that just heard Reachy say "...我吃完了" and resumed listening, fed `windows` of audio."""
    voice, mic, vad, clock = chat_listener(tmp_path, words)
    voice.start()
    voice.set_active(True, mode=mode)
    voice.hold()
    voice.note_spoken("吃完以后，请跟我说「我吃完了」。")
    voice.release()
    clock[0] += DONE_MUTE_TAIL_SECONDS            # both modes listen again, well inside the echo window
    mic.chunks = [np.zeros(VAD_WINDOW * windows, np.float32)]
    return voice


def test_echo_guard_only_applies_to_chat(tmp_path):
    # chat: "我吃完了" heard right after Reachy said it is its own voice ("好的" is too short to tell, and kept).
    voice = heard_back(tmp_path, "chat", ["我吃完了", "好的"], 8)
    try:
        text, metrics = take_when_ready(voice)
        assert text == "好的" and metrics["echo_dropped"] == 1
    finally:
        voice.stop()
    # done: the same words, at the same moment, are the patient's claim (it repeats the prompt by design).
    voice = heard_back(tmp_path, "done", ["我吃完了"], 4)
    try:
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
    finally:
        voice.stop()


def test_done_mode_stays_muted_longer_after_reachy_speaks(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, ["我吃完了"])
    voice.start()
    try:
        voice.set_active(True)                     # "done": watching a dose after "say when you're done"
        voice.hold()
        voice.release()
        clock[0] += MUTE_TAIL_SECONDS              # enough for chat, which has the echo guard ...
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.05)
        assert voice.heard_since(0) is None and vad.fed == 0   # ... but "done" still drops the prompt's echo
        clock[0] = 100.0 + DONE_MUTE_TAIL_SECONDS
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
    finally:
        voice.stop()


def test_done_tells_the_session_each_utterance_the_moment_the_vad_releases_it(tmp_path):
    """While a dose is watched Whisper Base takes ~12 s on the Pi (19 Oct 2026): the session answers the release
    with a 「嗯」, before the words are decoded."""
    decoding = threading.Event()
    voice, mic, vad, clock = chat_listener(tmp_path, ["我吃完了", "好的"], gates=(decoding,))
    voice.start()
    try:
        voice.set_active(True)                                       # "done"
        assert voice.heard_pause() is None
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice.heard_pause() is not None)
        assert voice.heard_pause() == pytest.approx(100.0 - 2 * VAD_WINDOW / SAMPLE_RATE)
        assert voice.heard_since(0) is None                          # Whisper is still on it
        decoding.set()
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
        assert voice.heard_pause() == pytest.approx(99.936)          # kept: nothing is handed over in "done"
        clock[0] = 102.0
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]          # the next utterance replaces it
        assert wait_for(lambda: voice.heard_pause() != pytest.approx(99.936))
        assert voice.heard_pause() > 101.5
        assert voice.take_utterance() is None                        # still never handed over as chat words
    finally:
        voice.stop()


def test_done_never_reports_reachys_own_mm_as_an_utterance(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, ["我吃完了", "嗯", "好的"])
    voice.start()
    try:
        voice.set_active(True)
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
        first = voice.heard_pause()
        voice.note_ack(0.4)                                          # Reachy says 「嗯」 at 100 s
        clock[0] = 100.5
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]          # speech from 100.372 s: its echo?
        assert wait_for(lambda: vad.fed == 8 and not vad.segments)
        time.sleep(0.05)
        assert voice.heard_pause() == first                          # no 「嗯」 for Reachy's own 「嗯」
        clock[0] = 101.5
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]          # speech from 101.372 s: after its echo
        assert wait_for(lambda: voice.heard_pause() != first)
    finally:
        voice.stop()


def test_done_hides_an_utterance_from_before_reachy_spoke(tmp_path):
    decoding = threading.Event()
    voice, mic, vad, clock = chat_listener(tmp_path, ["我吃完了"], gates=(decoding,))
    voice.start()
    try:
        voice.set_active(True)
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice.heard_pause() is not None)
        voice.hold()                                                 # Reachy speaks before the session answered
        assert voice.heard_pause() is None                           # never a 「嗯」 while it speaks ...
        clock[0] = 103.0
        voice.release()
        assert voice.heard_pause() is None                           # ... nor after it for words said before
        clock[0] = 103.0 + DONE_MUTE_TAIL_SECONDS                    # listening again when Whisper is done
        decoding.set()
        assert wait_for(lambda: voice.heard_since(0) == "吃完")       # the claim itself still counts
        assert voice.heard_pause() is None
    finally:
        voice.stop()


def test_chat_words_said_while_reachy_answered_are_timed_from_when_it_finished_speaking(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, ["然后吃了早餐"])
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]   # said while the server is still thinking
        assert wait_for(lambda: voice._segments)
        clock[0] += 5.0                                       # the reply arrives ...
        voice.note_spoken("真好，您早上做了什么？")
        voice.hold()
        clock[0] += 3.0                                       # ... and Reachy speaks it
        voice.release()
        clock[0] += 0.2                                       # the session takes what was said meanwhile
        text, metrics = take_when_ready(voice)
        assert text == "然后吃了早餐"
        assert metrics["handover_ms"] == 200 and metrics["vad_release_ms"] == 64   # not 8000+ ms of waiting
    finally:
        voice.stop()


def test_chat_times_audio_that_piled_up_during_a_decode_by_when_it_was_heard(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, ["我早上", "去散步了"], decode_seconds=2.0)
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        # The second part was already waiting while the first took 2 s to decode: it is read at 102 s, but the
        # patient stopped speaking at 100.064 s, and the release and hand-over are timed from then.
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32), np.zeros(VAD_WINDOW * 4, np.float32)]
        text, metrics = take_when_ready(voice)
        assert text == "我早上 去散步了" and metrics["segments"] == 2
        assert metrics["vad_release_ms"] == 1936 and metrics["handover_ms"] == 3936
    finally:
        voice.stop()


def test_chat_tells_the_session_the_patient_paused_before_their_words_are_decoded(tmp_path):
    decoding = threading.Event()
    voice, mic, vad, clock = chat_listener(tmp_path, ["我早上去散步了"], decode_seconds=0.3, gates=(decoding,))
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        assert voice.heard_pause() is None
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice.heard_pause() is not None)
        # Two windows of speech, then the two of silence that ended it: the patient stopped 64 ms before 100 s.
        assert voice.heard_pause() == pytest.approx(100.0 - 2 * VAD_WINDOW / SAMPLE_RATE)
        assert voice.take_utterance() is None                        # SenseVoice is still on it
        decoding.set()
        text, metrics = take_when_ready(voice)
        assert text == "我早上去散步了" and "ack_ms" not in metrics   # no 「嗯」, no 「嗯」 timings
        assert voice.heard_pause() is None
    finally:
        voice.stop()


def test_chat_forgets_a_pause_that_decoded_to_nothing(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, ["", "我早上去散步了"])
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]          # a cough
        assert wait_for(lambda: vad.fed == 4 and not vad.segments)
        time.sleep(0.05)
        assert voice.heard_pause() is None and voice.take_utterance() is None
        clock[0] = 101.0
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert take_when_ready(voice)[0] == "我早上去散步了"
    finally:
        voice.stop()


def acknowledged(tmp_path, words, decode_seconds=0.3):
    """A chat listener that heard the patient (from 99.872 s, pausing at 99.936 s) and is decoding that while Reachy
    says a 0.1 s 「嗯」 at 100 s. Speech starting from then until its echo can have ended (100.95 s) is checked."""
    decoding = threading.Event()
    voice, mic, vad, clock = chat_listener(tmp_path, words, decode_seconds=decode_seconds, gates=(decoding,))
    voice.start()
    voice.set_active(True, mode="chat")
    mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
    assert wait_for(lambda: voice.heard_pause() is not None)
    voice.note_ack(0.1)
    return voice, mic, vad, clock, decoding


def test_chat_keeps_the_words_being_decoded_and_everything_heard_under_the_acknowledgement(tmp_path):
    voice, mic, vad, clock, decoding = acknowledged(tmp_path, ["我早上去散步了"])
    try:
        vad.emit = False
        mic.chunks = [np.full(VAD_WINDOW * 8, 0.1, np.float32)]    # heard under the 「嗯」 (100-100.256 s)
        decoding.set()
        # Unlike hold(), the words being decoded are kept, and handed over as soon as they are decoded: the 「嗯」
        # adds no wait.
        text, metrics = take_when_ready(voice)
        assert text == "我早上去散步了" and clock[0] == pytest.approx(100.3)
        assert metrics["ack_ms"] == 64 and metrics["ack_resumed"] is False and metrics["echo_dropped"] == 0
        assert vad.fed == 12
        heard = np.concatenate(vad.audio)
        assert (heard[VAD_WINDOW * 4:] == np.float32(0.1)).all()   # the VAD heard all of it: nothing is silenced
    finally:
        voice.stop()


def test_chat_waits_for_a_patient_going_on_after_the_acknowledgement(tmp_path):
    voice, mic, vad, clock, decoding = acknowledged(tmp_path, ["我早上", "去公园散步了"])
    try:
        vad.emit, vad.speech = False, True
        mic.chunks = [np.full(VAD_WINDOW * 4, 0.1, np.float32)]    # the patient goes on under the 「嗯」 ...
        decoding.set()
        assert wait_for(lambda: vad.fed == 8)
        end = time.time() + 0.15
        while time.time() < end:                                    # ... and the VAD hears them
            assert voice.hears_speech() and voice.take_utterance() is None
            time.sleep(0.005)
        vad.emit, vad.speech = True, False
        mic.chunks = [np.full(VAD_WINDOW * 4, 0.1, np.float32)]    # their next pause ends what they said
        text, metrics = take_when_ready(voice)
        assert text == "我早上 去公园散步了" and metrics["segments"] == 2   # one turn, not two
        assert metrics["ack_ms"] == 64 and metrics["ack_resumed"] is True
    finally:
        voice.stop()


def test_chat_drops_reachys_own_mm_heard_back_but_keeps_the_patients(tmp_path):
    # The patient answers 「嗯」 (yes); Reachy says 「嗯」, which leaks back through the microphone on its own, then at
    # the start of what the patient says next.
    voice, mic, vad, clock, decoding = acknowledged(tmp_path, ["嗯", "嗯。", "嗯，我吃过了", "嗯"], decode_seconds=0.0)
    try:
        clock[0] = 100.384
        mic.chunks = [np.zeros(VAD_WINDOW * 8, np.float32)]    # speech starting at 100.0 and 100.128 s
        decoding.set()
        text, metrics = take_when_ready(voice)
        assert text == "嗯 我吃过了" and metrics["echo_dropped"] == 2
        assert metrics["ack_resumed"] is True
        # Long after Reachy's 「嗯」 a 嗯 is the patient's again.
        clock[0] = 101.5
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]    # speech from 101.372 s
        text, metrics = take_when_ready(voice)
        assert text == "嗯" and metrics["echo_dropped"] == 0
    finally:
        voice.stop()


def test_chat_never_reports_its_own_mm_as_a_pause_to_answer(tmp_path):
    """Speech that may be Reachy's 「嗯」 heard back is reported only once decoded: otherwise Reachy, hearing its own
    「嗯」 after a cough, would say 「嗯」 to it, hear that, and so on."""
    gates = [threading.Event() for _ in range(3)]
    voice, mic, vad, clock = chat_listener(tmp_path, ["", "嗯", "我早上去散步了"], gates=gates)
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]    # a cough
        assert wait_for(lambda: voice.heard_pause() is not None)
        voice.note_ack(0.4)                                    # Reachy says 「嗯」 at 100 s
        gates[0].set()
        assert wait_for(lambda: voice.heard_pause() is None)   # the cough said nothing
        clock[0] = 100.5
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]    # speech from 100.372 s: the 「嗯」 heard back?
        assert wait_for(lambda: vad.fed == 8 and not vad.segments)
        time.sleep(0.05)
        assert voice.heard_pause() is None                     # not while it is being decoded
        gates[1].set()
        time.sleep(0.05)
        assert voice.heard_pause() is None and voice.take_utterance() is None   # it was: dropped
        clock[0] = 100.7
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]    # the patient, from 100.572 s
        assert wait_for(lambda: vad.fed == 12 and not vad.segments)
        time.sleep(0.05)
        assert voice.heard_pause() is None
        gates[2].set()
        assert wait_for(lambda: voice.heard_pause() is not None)   # their words: a pause the session may answer
        text, metrics = take_when_ready(voice)
        assert text == "我早上去散步了" and metrics["echo_dropped"] == 1   # the 「嗯」 heard back meanwhile
    finally:
        voice.stop()


# ── a sentence resumed after Reachy's 「嗯」, through an energy VAD and a decoder that reads the audio itself ──

class EnergyVad:
    """Like silero with the app's settings: MIN_SPEECH_SECONDS of sound starts a segment, MIN_SILENCE_SECONDS of
    quiet ends it."""

    def __init__(self):
        self.windows, self.segments = [], []
        self.count = self.run = self.quiet = self.first = 0
        self.speaking = False

    def accept_waveform(self, samples):
        self.windows.append(np.asarray(samples, np.float32))
        loud = float(np.abs(samples).max()) > 0.01
        if not self.speaking:
            self.run = self.run + 1 if loud else 0
            if self.run == 1:
                self.first = self.count
            if self.run * VAD_WINDOW >= MIN_SPEECH_SECONDS * SAMPLE_RATE:
                self.speaking, self.quiet = True, 0
        else:
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet * VAD_WINDOW >= MIN_SILENCE_SECONDS * SAMPLE_RATE:
                end = self.count - self.quiet + 1
                self.segments.append(types.SimpleNamespace(samples=np.concatenate(self.windows[self.first:end]),
                                                           start=self.first * VAD_WINDOW))
                self.speaking, self.run = False, 0
        self.count += 1

    def is_speech_detected(self):
        return self.speaking

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return self.segments[0]

    def pop(self):
        self.segments.pop(0)

    def reset(self):
        self.__init__()


SYLLABLES = {0.11: "我", 0.22: "不", 0.33: "想", 0.44: "活", 0.55: "了"}   # each spoken 0.25 s at this level


def resumed_sentence(models_dir, pause: float, acknowledge: bool) -> str:
    """The patient says 「我不想」, pauses, then 「活了」: microphone audio arrives in 10 ms buffers in real time (and piles
    up while SenseVoice decodes, 0.6 s per s of speech), and the session says a 0.4 s 「嗯」 at its first 0.2 s tick
    after the VAD released 「我不想」. Returns everything heard."""
    levels = {word: level for level, word in SYLLABLES.items()}
    audio = np.concatenate([np.zeros(int(0.3 * SAMPLE_RATE), np.float32)]
                           + [np.full(SAMPLE_RATE // 4, levels[word], np.float32) for word in "我不想"]
                           + [np.zeros(int(pause * SAMPLE_RATE), np.float32)]
                           + [np.full(SAMPLE_RATE // 4, levels[word], np.float32) for word in "活了"]
                           + [np.zeros(int(1.5 * SAMPLE_RATE), np.float32)])
    clock, lock = [100.0], threading.Lock()
    state = {"read": 0, "tick": None, "acked": False, "done": False}
    voice = None

    def acknowledge_by(until: float):
        """The session's tick: 「嗯」 at the first tick after the pause was reported, if that comes by `until`."""
        if not acknowledge or state["acked"] or voice.heard_pause() is None:
            return
        state["tick"] = state["tick"] or (int(clock[0] / 0.2) + 1) * 0.2
        if state["tick"] <= until:
            clock[0] = max(clock[0], state["tick"])
            state["acked"] = True
            voice.note_ack(0.4)

    class Microphone:
        def get_audio(self):
            with lock:
                acknowledge_by(clock[0])
                if state["read"] >= len(audio):
                    state["done"] = True
                    return None
                buffer = audio[state["read"]:state["read"] + SAMPLE_RATE // 100]
                state["read"] += len(buffer)
                clock[0] = max(clock[0], 100.0 + state["read"] / SAMPLE_RATE)
                return buffer, SAMPLE_RATE

    def transcribe(segment):
        decoded = clock[0] + 0.6 * len(segment) / SAMPLE_RATE
        with lock:
            acknowledge_by(decoded)   # the session ticks on while SenseVoice decodes
        clock[0] = decoded
        heard = []
        for start in range(0, len(segment), SAMPLE_RATE // 20):
            peak = float(np.abs(segment[start:start + SAMPLE_RATE // 20]).max())
            word = SYLLABLES[min(SYLLABLES, key=lambda level: abs(level - peak))] if peak > 0.01 else ""
            if word and (not heard or heard[-1] != word):
                heard.append(word)
        return "".join(heard)

    for name in STT_FILES:
        (models_dir / name).write_bytes(b"x")
    voice = DoneListener(Microphone(), "zh-TW", models_dir, clock=lambda: clock[0],
                         load=lambda models_dir, language: (EnergyVad(), transcribe))
    voice.set_active(True, mode="chat")
    voice.start()
    try:
        assert wait_for(lambda: state["done"], timeout=10)
        heard = take_when_ready(voice)
    finally:
        voice.stop()
    assert state["acked"] == acknowledge
    return heard[0] if heard else ""


@pytest.mark.parametrize("pause", [0.6, 0.8, 1.0, 1.4])
def test_words_said_under_or_after_reachys_mm_always_reach_the_transcript(tmp_path, pause):
    """Silencing the microphone under the 「嗯」 once turned 「我不想…活了」 into 「我不想」, which no safety check flags."""
    assert resumed_sentence(tmp_path, pause, acknowledge=True) == "我不想 活了"
    assert resumed_sentence(tmp_path, pause, acknowledge=False) == "我不想 活了"


def test_switching_mode_forgets_what_was_heard(tmp_path):
    voice, mic, vad, texts = listener(tmp_path)
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: texts)
        time.sleep(0.05)
        voice.set_active(True, mode="done")
        assert voice.take_utterance() is None
    finally:
        voice.stop()


# ── 0.18.4: the session's gate (accept_segment) and the turn cap (MAX_TURN_WAIT_SECONDS) ──
def test_a_segment_from_nobody_in_view_gets_no_mm_and_no_decode_and_counts_in_the_next_turn(tmp_path, caplog):
    voice, mic, vad, texts = listener(tmp_path, text="我早上去散步了")
    asked, seen = [], [False]
    voice.accept_segment = lambda began, ended, mode: asked.append((began, ended, mode)) or seen[0]
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        with caplog.at_level(logging.INFO, logger="medcare_reachy.bridge.voice"):
            mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]          # a TV, the patient not in view
            assert wait_for(lambda: vad.fed == 4 and not vad.segments)
            time.sleep(0.05)
        assert texts == [] and voice.heard_pause() is None and voice.take_utterance() is None   # no 「嗯」, no decode
        assert [mode for _, _, mode in asked] == ["chat"]
        assert asked[0][1] - asked[0][0] == pytest.approx(2 * VAD_WINDOW / SAMPLE_RATE)        # began, ended
        assert [r.getMessage() for r in caplog.records if "dropped" in r.getMessage()] == [
            "listener: 0.1 s dropped in chat mode: the patient was not seen near it"]
        seen[0] = True                                                    # the patient steps into view
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        text, metrics = take_when_ready(voice)
        assert text == "我早上去散步了" and texts == [2 * VAD_WINDOW] and len(asked) == 2
        assert metrics["unseen_dropped"] == 1 and "capped" not in metrics
    finally:
        voice.stop()


@pytest.mark.parametrize("mode", ["done", "meal"])
def test_a_finished_word_or_meal_answer_from_nobody_in_view_is_never_heard(tmp_path, mode):
    """A TV's 好了 while a dose is watched (or after the meal question): no claim, no answer, no 「嗯」, neither the
    server's speech-to-text nor Whisper, and nothing for the emotion engine."""
    voice, mic, vad, texts = listener(tmp_path, text="好了，我吃過飯了")
    cloud, segments = [], []
    voice.cloud_stt = lambda segment, language: cloud.append(len(segment)) or "好了，我吃過飯了"
    voice.on_segment = lambda *heard: segments.append(heard)
    voice.accept_segment = lambda began, ended, mode: False
    voice.start()
    try:
        voice.set_active(True, mode=mode)
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: vad.fed == 4 and not vad.segments)
        assert wait_for(lambda: not voice.answer_begun())
        assert texts == [] and cloud == [] and segments == []
        assert voice.heard_since(0) is None and voice.heard_pause() is None and voice.answer_heard() is None
    finally:
        voice.stop()


def test_a_failing_gate_keeps_the_segment(tmp_path, caplog):
    voice, mic, vad, texts = listener(tmp_path)

    def broken(began, ended, mode):
        raise RuntimeError("gate broke")

    voice.accept_segment = broken
    voice.start()
    try:
        voice.set_active(True)
        start = time.monotonic()
        with caplog.at_level(logging.ERROR, logger="medcare_reachy.bridge.voice"):
            mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
            assert wait_for(lambda: voice.heard_since(start) == "吃完")   # heard as before the gate
        assert any("segment gate failed" in r.getMessage() for r in caplog.records)
    finally:
        voice.stop()


def test_chat_hands_over_what_is_decoded_once_the_turn_has_waited_its_longest(tmp_path):
    """Speech that never pauses (a TV with the patient in view) holds a turn back MAX_TURN_WAIT_SECONDS at most."""
    voice, mic, vad, clock = chat_listener(tmp_path, ["我早上去散步了", "然后吃了早餐"])
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        vad.speech = True                                                 # the VAD hears speech go on and on
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice._segments)                          # the first part is decoded
        ended = voice._segments[0].ended                                  # 100 s - 64 ms
        clock[0] = ended + MAX_TURN_WAIT_SECONDS - 0.01
        assert voice.take_utterance() is None                             # still waiting for the rest
        clock[0] = ended + MAX_TURN_WAIT_SECONDS
        text, metrics = voice.take_utterance_with_metrics()
        assert text == "我早上去散步了" and metrics["capped"] is True
        assert metrics["handover_ms"] == round(MAX_TURN_WAIT_SECONDS * 1000)
        vad.speech = False                                                # the rest is the next turn
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        text, metrics = take_when_ready(voice)
        assert text == "然后吃了早餐" and "capped" not in metrics
    finally:
        voice.stop()


def test_chat_never_caps_a_turn_while_words_already_cut_are_decoding(tmp_path):
    """0.18.4 review: a segment the voice detector has already cut is always waited for, however long Whisper takes
    (13-42 s a segment on the Pi): 「我不想」 and 「活了」, split by a pause, stay one turn for the server's keyword
    screen, which reads each turn on its own."""
    first, second = threading.Event(), threading.Event()
    first.set()
    voice, mic, vad, clock = chat_listener(tmp_path, ["我不想", "活了"], gates=(first, second))
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 8, np.float32)]               # two segments; the second decodes slowly
        assert wait_for(lambda: voice._segments and not vad.segments)
        clock[0] = voice._segments[0].ended + 3 * MAX_TURN_WAIT_SECONDS    # long past the cap
        assert voice.take_utterance() is None                             # the second is still decoding
        second.set()
        text, metrics = take_when_ready(voice)
        assert text == "我不想 活了" and metrics["segments"] == 2 and "capped" not in metrics
    finally:
        voice.stop()


def capped_turn(voice, mic, vad, clock):
    """Chat: the VAD hears speech go on and on (a TV, the patient in view); its first part is handed over by
    MAX_TURN_WAIT_SECONDS while the speech goes on (no segment decoding). Returns that first part's text."""
    voice.set_active(True, mode="chat")
    vad.speech = True
    mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
    assert wait_for(lambda: voice._segments and not voice._decoding)
    clock[0] = voice._segments[0].ended + MAX_TURN_WAIT_SECONDS
    text, metrics = voice.take_utterance_with_metrics()
    assert metrics["capped"] is True
    return text


def test_chat_carries_speech_cut_after_the_cap_and_decoded_while_reachy_answers(tmp_path):
    """0.18.4 review: the speech going on at the cap is cut 1 s later; its decode ends while Reachy answers the first
    part (hold()). It is the next turn, not dropped as said while Reachy spoke."""
    first, second = threading.Event(), threading.Event()
    first.set()
    voice, mic, vad, clock = chat_listener(tmp_path, ["電視的話", "我不想活了"], gates=(first, second))
    voice.start()
    try:
        assert capped_turn(voice, mic, vad, clock) == "電視的話"
        clock[0] += 1.0
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]               # the rest is cut 1 s after the cap
        assert wait_for(lambda: not mic.chunks and not vad.segments)      # ... and decodes slowly
        voice.hold()                                                      # Reachy answers the first part ...
        second.set()                                                      # ... while the rest is decoded
        assert wait_for(lambda: voice._segments and vad.resets == 1)      # kept; then the window is closed
        vad.speech = False
        voice.release()
        clock[0] += MUTE_TAIL_SECONDS
        text, metrics = take_when_ready(voice)
        assert text == "我不想活了" and "capped" not in metrics
    finally:
        voice.stop()


def test_chat_carries_speech_the_voice_detector_had_not_cut_when_reachy_began_to_answer(tmp_path):
    """0.18.4 review: half of the speech going on is in the VAD, not cut yet, when Reachy begins to answer the capped
    turn: it is cut there (flush) and is the next turn; what is heard after that (Reachy's own voice) is never fed."""
    voice, mic, vad, clock = chat_listener(tmp_path, ["電視的話", "我不想活了"])
    voice.start()
    try:
        assert capped_turn(voice, mic, vad, clock) == "電視的話"
        clock[0] += 1.0
        mic.chunks = [np.zeros(VAD_WINDOW * 2, np.float32)]               # half of the rest heard, not cut yet
        assert wait_for(lambda: vad.fed == 6 and not mic.chunks)
        voice.hold()                                                      # Reachy begins to answer
        clock[0] += 1.0
        mic.chunks = [np.full(VAD_WINDOW * 2, 0.5, np.float32)]           # heard after that: Reachy's own voice
        assert wait_for(lambda: vad.flushes == 1 and vad.resets == 1 and voice._segments)
        vad.speech = False
        voice.release()
        clock[0] += MUTE_TAIL_SECONDS
        text, metrics = take_when_ready(voice)
        assert text == "我不想活了" and "capped" not in metrics
        assert vad.fed == 6 and not any(np.any(window) for window in vad.audio)   # Reachy's voice never reached it
    finally:
        voice.stop()


def test_chat_carries_what_waited_unread_in_the_microphone_when_reachy_began_to_answer(tmp_path):
    """0.18.4 review: while the speech going on at the cap decodes, what the patient says next waits unread in the
    microphone, and Reachy begins to answer. Both are the next turn: the backlog heard before Reachy began is fed and
    cut there; the audio heard after that (Reachy's own voice) is not fed."""
    first, second = threading.Event(), threading.Event()
    first.set()
    voice, mic, vad, clock = chat_listener(tmp_path, ["電視的話", "我不想", "活了"], gates=(first, second))
    voice.start()
    try:
        assert capped_turn(voice, mic, vad, clock) == "電視的話"
        clock[0] += 1.0
        read_at = clock[0]
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]               # the rest is cut after the cap ...
        assert wait_for(lambda: not mic.chunks and not vad.segments)      # ... and decodes slowly
        window = VAD_WINDOW / SAMPLE_RATE
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]               # heard in the next 4 windows, unread
        clock[0] = read_at + 4 * window + 0.005                            # Reachy begins to answer just after
        voice.hold()
        mic.chunks.append(np.full(VAD_WINDOW * 4, 0.5, np.float32))       # heard after that: Reachy's own voice
        clock[0] = read_at + 8 * window + 0.05                             # by now all of it was heard
        second.set()                                                      # the rest's decode ends while held
        assert wait_for(lambda: vad.flushes == 1 and vad.resets == 1 and len(voice._segments) == 2)
        vad.speech = False
        voice.release()
        clock[0] += MUTE_TAIL_SECONDS
        text, metrics = take_when_ready(voice)
        assert text == "我不想 活了" and metrics["segments"] == 2 and "capped" not in metrics
        assert vad.fed == 12 and not any(np.any(window) for window in vad.audio)  # Reachy's voice never reached it
    finally:
        voice.stop()


def test_after_a_turn_that_was_not_capped_speech_while_reachy_answers_is_still_muted(tmp_path):
    """The carry window is only a capped turn's: words said while Reachy answers an ordinary turn stay muted, as
    before 0.18.4 (no flush, and what was half heard is forgotten)."""
    voice, mic, vad, clock = chat_listener(tmp_path, ["我早上去散步了", "电视的声音"])
    voice.start()
    try:
        voice.set_active(True, mode="chat")
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        text, metrics = take_when_ready(voice)
        assert text == "我早上去散步了" and "capped" not in metrics
        mic.chunks = [np.zeros(VAD_WINDOW * 2, np.float32)]               # half heard ...
        assert wait_for(lambda: vad.fed == 6 and not mic.chunks)
        voice.hold()                                                      # ... when Reachy begins to answer
        mic.chunks = [np.zeros(VAD_WINDOW * 2, np.float32)]
        assert wait_for(lambda: vad.resets == 1 and not mic.chunks)
        voice.release()
        clock[0] += MUTE_TAIL_SECONDS
        time.sleep(0.05)
        assert vad.flushes == 0 and voice.take_utterance() is None
    finally:
        voice.stop()


def test_missing_models_turn_listening_off(tmp_path):
    voice = DoneListener(Mic(), "zh-TW", tmp_path)
    assert voice.available is False
    voice.start()
    voice.set_active(True)
    assert voice._thread is None and voice._listening() is False


def test_the_listener_lowers_its_own_thread_priority_before_loading_the_models(tmp_path, monkeypatch):
    """Decoding speech on the Pi must not starve the camera stream; the decoder threads inherit this priority."""
    from medcare_reachy.bridge import voice as voice_module

    calls, loaded = [], []
    monkeypatch.setattr(voice_module.os, "PRIO_PROCESS", 0, raising=False)
    monkeypatch.setattr(voice_module.os, "setpriority", lambda which, who, nice: calls.append((who, nice)),
                        raising=False)

    def load(models_dir, language):
        loaded.append((threading.get_native_id(), list(calls)))
        return FakeVad(), lambda segment: ""

    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    voice = DoneListener(Mic(), "zh-TW", tmp_path, load=load)
    voice.start()
    try:
        assert wait_for(lambda: loaded)
    finally:
        voice.stop()
    thread_id, before_load = loaded[0]
    assert thread_id != threading.get_native_id()
    assert before_load == [(thread_id, voice_module.VOICE_NICE)]


def test_lowering_priority_is_best_effort(monkeypatch):
    from medcare_reachy.bridge import voice as voice_module

    def refuse(*args):
        raise PermissionError("not allowed")

    monkeypatch.setattr(voice_module.os, "PRIO_PROCESS", 0, raising=False)
    monkeypatch.setattr(voice_module.os, "setpriority", refuse, raising=False)
    assert voice_module.lower_thread_priority() is False


# ── a live chat reads the microphone (suspend / resume) ──

def test_a_suspended_listener_leaves_the_microphone_to_the_live_chat(tmp_path):
    """Two readers would each get part of the sound: while suspended, the listener never calls get_audio()."""
    voice, mic, vad, clock = chat_listener(tmp_path, ["我吃完了"])
    voice.start()
    try:
        voice.set_active(True)
        voice.suspend()
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        time.sleep(0.1)
        assert len(mic.chunks) == 1 and vad.fed == 0          # left for the live chat
        voice.resume()                                        # the chat's last sound may still echo ...
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.05)
        assert vad.fed == 0 and voice.heard_since(0) is None   # ... so the tail after Reachy speaks applies
        clock[0] = 100.0 + DONE_MUTE_TAIL_SECONDS
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
    finally:
        voice.stop()


class SlowMic(Mic):
    """A microphone whose read takes until `go` is set."""

    def __init__(self):
        super().__init__()
        self.reads, self.inside, self.go = 0, threading.Event(), threading.Event()

    def get_audio(self):
        self.reads += 1
        self.inside.set()
        self.go.wait(2)
        return super().get_audio()


def test_suspend_waits_for_a_microphone_read_in_progress(tmp_path):
    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    mic = SlowMic()
    voice = DoneListener(mic, "zh-TW", tmp_path, load=lambda models_dir, language: (FakeVad(), lambda segment: ""))
    voice.start()
    try:
        assert mic.inside.wait(2)                             # the listener is inside get_audio()
        suspending = threading.Thread(target=voice.suspend)
        suspending.start()
        time.sleep(0.05)
        assert suspending.is_alive()                          # suspend() waits for that read ...
        mic.go.set()
        suspending.join(2)
        assert not suspending.is_alive()
        reads = mic.reads
        time.sleep(0.1)
        assert mic.reads == reads                             # ... and no read follows it
        voice.resume()
        assert wait_for(lambda: mic.reads > reads)
    finally:
        voice.stop()


def test_a_listener_that_never_started_suspends_at_once(tmp_path):
    voice = DoneListener(Mic(), "zh-TW", tmp_path)            # no speech models: no thread
    started = time.monotonic()
    voice.suspend()
    voice.resume()
    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize("text, taken", [
    ("我兒子也吃過這個藥", False), ("醫生說吃完要多喝水", False), ("我朋友吃了這個藥頭暈", False), ("她說她吃完了", False),
    ("他吃完了", False), ("我媽媽吃了", False), ("狗吃掉了", False), ("my son took it", False), ("she's done", False),
    ("你看我吃完了", True), ("藥我吃完了", True), ("我們都吃完了", True), ("我吃完了", True), ("I took it", True),
    ("I'm done", True),
    # Codex review of 5 Dec 2026: 其他 has a 他; a person who only says what the medicine is; how elders say "I"
    ("我其他的藥吃完了", True), ("其他的都吃完了", True), ("醫生開的藥吃完了", True), ("護士說的藥吃了", True),
    ("阿嬤吃完了", True), ("阿公吃好了", True), ("奶奶吃完了喔", True), ("他們吃完了", False)])
def test_someone_elses_medicine_is_not_the_patients(text, taken):
    """5 Dec 2026: talk of someone else taking a medicine counted as the patient's claim. The last person named before
    the verb decides."""
    assert bool(done_phrase(text)) is taken


@pytest.mark.parametrize("mode,text", [("done", "我吃完了"), ("chat", "我早上去散步了"), ("meal", "我吃完了")])
def test_transcription_failure_is_no_text_and_worker_keeps_listening(tmp_path, caplog, mode, text):
    voice, mic, vad, _ = listener(tmp_path)
    calls, observed = [], []

    def transcribe(segment):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("private words and audio must not be logged")
        return text

    voice._load = lambda models_dir, language: (vad, transcribe)
    voice.cloud_stt = lambda segment, language: None
    voice.on_segment = lambda segment, began, ended, words: observed.append(words)
    caplog.set_level(logging.WARNING)
    voice.set_active(True, mode=mode)
    voice.start()
    try:
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: observed == [None] and not voice._decoding)
        assert voice.heard_since(0) is None
        assert voice.take_utterance_with_metrics() is None
        if mode == "chat":
            assert voice.heard_pause() is None
        if mode == "meal":
            assert voice.answer_heard() == (None, "local")
            voice.set_active(False)
            voice.set_active(True)   # the unanswered meal ends; done listening still works
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        if mode == "chat":
            heard = take_when_ready(voice)
            assert heard is not None and heard[0] == text
        else:
            assert wait_for(lambda: voice.heard_since(0) == "吃完")
        assert observed == [None, text] and len(calls) == 2
    finally:
        voice.stop()
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].getMessage() == f"transcription failed (mode={mode}, error=ValueError)"
    assert warnings[0].exc_info is None
    assert "private words" not in caplog.text and text not in caplog.text


def test_transcription_failure_has_one_owner():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(DoneListener))
    owners = [method.name for method in tree.body[0].body if isinstance(method, ast.FunctionDef)
              for node in ast.walk(method) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute) and node.func.attr == "_transcribe"]
    assert owners == ["_decode_cut"]


@pytest.mark.parametrize("text, expected, claim", [
    ("Could you stay here?", "Could you stay here?", False),
    ("Mm, could you stay?", "could you stay?", False),
    ("I finished", None, True),
    ("I took it yesterday", None, False),
    ("Yesterday was sunny", None, False),
    ("", None, False), ("...", None, False), ("123", None, False),
    ("Mm-hmm.", None, False),
])
def test_done_mode_hands_only_real_non_claim_words_to_watch(tmp_path, text, expected, claim):
    from medcare_reachy.bridge.voice import _MicClock

    voice, mic, vad, texts = listener(tmp_path)
    voice.set_active(True)
    vad.segments.append(types.SimpleNamespace(samples=np.zeros(SAMPLE_RATE, np.float32)))
    voice._decode_cut(vad, _MicClock(), voice.clock(), lambda segment: text)
    assert voice.take_watch_words() == expected
    assert voice.take_watch_words() is None
    assert bool(voice.heard_since(float("-inf"))) == claim
    assert voice.heard_pause() is not None   # the existing acknowledgement is unchanged


def test_watch_words_keep_only_newest_and_forget_claims_and_new_listening_periods(tmp_path):
    from medcare_reachy.bridge.voice import _MicClock, THINKING_FORMS

    voice, mic, vad, texts = listener(tmp_path)
    voice.set_active(True)

    def decode(text):
        vad.segments.append(types.SimpleNamespace(samples=np.zeros(SAMPLE_RATE, np.float32)))
        voice._decode_cut(vad, _MicClock(), voice.clock(), lambda segment: text)

    decode("First question")
    decode("Second question")
    assert voice.take_watch_words() == "Second question"
    for form in THINKING_FORMS:
        decode(form)
        assert voice.take_watch_words() is None
    decode("Another question")
    decode("I finished")
    assert voice.take_watch_words() is None
    decode("Next question")
    voice.set_active(False)
    voice.set_active(True)
    assert voice.take_watch_words() is None
