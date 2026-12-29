"""The subtitles (bridge/subtitles.py, 28 Dec 2026): what 小慈 says and hears, on a body with a screen, and on no other."""

import types
import wave

import numpy as np
import pytest

from medcare_reachy.bridge import live, subtitles
from medcare_reachy.bridge.clips import ClipPlayer
from medcare_reachy.bridge.tests.fakes import FakeRobot, Harness, dose, make_task
from medcare_reachy.bridge.tests.test_live import HELP, OPENING, Chat, run, until
from medcare_reachy.bridge.tests.test_voice import SAMPLE_RATE, listener
from medcare_reachy.bridge.voice import _MicClock


class Screen(FakeRobot):
    def __init__(self, error=None):
        super().__init__()
        self.words, self.error = [], error

    def show_words(self, hers, yours):
        if self.error:
            raise self.error
        self.words.append((hers, yours))


def test_a_live_chat_shows_the_servers_words_and_her_own_lines_as_they_are_written():
    async def scenario():
        chat = Chat()
        chat.robot = chat.live.robot = Screen()
        task = chat.start()
        await chat.ready(speech_text=OPENING, text="王奶奶，今天感覺怎麼樣？")
        assert chat.sent()[0]["features"] == [*live.FEATURES, "subtitles"]
        chat.socket.serve({"type": "words", "hers": "", "yours": "我很好"})
        chat.socket.serve({"type": "say", "speech_text": HELP, "reason": "risk", "text": "請打 1925"})
        chat.socket.serve({"type": "end", "reason": "risk", "risk": True})
        await task
        assert chat.robot.words == [("王奶奶，今天感覺怎麼樣？", ""), ("", "我很好"), ("請打 1925", "")]
    run(scenario)


def test_a_body_without_a_screen_does_not_ask_for_them_and_ignores_them():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        assert chat.sent()[0]["features"] == list(live.FEATURES)
        chat.socket.serve({"type": "words", "hers": "好", "yours": ""})
        chat.socket.serve({"type": "end", "reason": "finished"})
        assert (await task).reason == "finished"
    run(scenario)


def test_a_screen_that_fails_never_stops_her():
    subtitles.show(Screen(ConnectionError("gone")), "您好")   # does not raise


def test_a_visits_lines_and_the_medicines_name_are_shown():
    robot = Screen()
    task = make_task([{**dose(1), "prompt": {"zh-TW": "請現在吃第一種藥，Med1。", "en": "Please take your first medicine, Med1."}}])
    h = Harness(task, robot=robot, voice=True, speaker=True, language="zh-TW")
    h.find_patient()
    h.to_state("MED_PROMPT")
    h.verify_and_prompt()
    assert ("請現在吃第一種藥，Med1。", "") in robot.words
    h.slot._about_to_say("太好了")
    assert robot.words[-1] == ("太好了", "") and h.voice.spoken[-1] == "太好了"


def test_a_clip_shows_its_words_only_when_it_plays(tmp_path):
    robot, words = types.SimpleNamespace(play_clip=lambda path: True), []
    robot.show_words = lambda hers, yours: words.append((hers, yours))
    player = ClipPlayer(robot, tmp_path, "zh-TW")
    assert not player.play("thanks") and words == []
    (tmp_path / "zh-TW").mkdir()
    for name in ("thanks", "med_42"):
        with wave.open(str(tmp_path / "zh-TW" / f"{name}.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(320))
    assert player.play("thanks") and words == [("謝謝您！", "")]
    assert player.play("med_42") and len(words) == 1   # the session shows a medicine's words


@pytest.mark.parametrize("spoken, heard, shown", [
    ("", "我吃完了", [("", "我吃完了")]), ("", "", []),
    ("請把藥放進嘴裡，然後喝一口水。", "请把药放进嘴里，然后喝一口水。", []),   # her own voice, heard back
])
def test_the_patients_words_are_shown_but_not_her_own_voice_heard_back(tmp_path, spoken, heard, shown):
    voice, mic, vad, texts = listener(tmp_path)
    voice.robot = Screen()
    voice.set_active(True)
    voice.note_spoken(spoken)
    voice._released_at = voice.clock() - 1.6   # she stopped speaking just before
    vad.segments.append(types.SimpleNamespace(samples=np.zeros(SAMPLE_RATE, np.float32)))
    voice._decode_cut(vad, _MicClock(), voice.clock(), lambda segment: heard)
    assert voice.robot.words == shown
