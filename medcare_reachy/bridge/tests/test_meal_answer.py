"""The answer to the meal question (CONTRACT3 of 19 Oct 2026, robot item 2): the pure classifier `meal_answer` and the
listener's "meal" mode, which turns the patient's first utterance into text with the server's speech-to-text first
and the local Whisper as the fallback (the done listener's path) and keeps only what it says, never the words."""

import logging
import time

import numpy as np
import pytest

from medcare_reachy.bridge.tests.test_voice import FakeVad, Mic, chat_listener, wait_for
from medcare_reachy.bridge.tests.test_voice_cloud import cloud_listener, speak
from medcare_reachy.bridge.voice import (
    DONE_MUTE_TAIL_SECONDS, MUTE_TAIL_SECONDS, STT_FILES, VAD_WINDOW, DoneListener, meal_answer)


# ── the classifier ──────────────────────────────────────────────────────
@pytest.mark.parametrize("text", [
    "還沒吃", "还没吃", "没吃", "沒吃", "沒有吃", "没有吃", "還沒有吃", "还没有吃", "未吃", "還沒", "还没",
    "還沒吃飯", "还没吃饭", "我還沒吃飯喔", "沒吃東西", "没吃东西", "還沒吃餐", "還沒有吃飯", "我未吃飯", "還沒啊",
    "不餓，還沒", "我不饿，还没吃", "還 沒 吃", "嗯…還沒。",   # spaces and punctuation in what is written
    "還没吃", "还沒吃",                                     # Traditional and Simplified mixed
    "haven't eaten", "I haven't eaten yet.", "I have not eaten", "I didn't eat", "Not yet.", "not yet",
    "No, I haven't.", "no I haven't", "Not eaten", "Oh, I haven't eaten", "I haven’t eaten",   # a curly apostrophe
])
def test_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    "吃過", "吃过了", "吃了", "我吃飽了", "吃饱了", "吃完了", "有吃", "有啊", "有", "嗯", "對", "對啊", "是", "是的",
    "我吃過飯了", "早就吃过了", "Yes", "yes, I did", "I have.", "I ate", "I already ate", "already ate lunch",
])
def test_eaten(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", [
    "有，還沒吃", "吃了一點，還沒吃飽", "嗯，還沒", "對，我還沒吃", "是，还没", "Yes, not yet", "I ate... no I haven't",
    "I have not eaten", "我吃了…不對，還沒吃",
])
def test_a_not_eaten_form_wins_over_an_eaten_one(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    None, "", "   ", "。", "今天天氣很好", "等一下", "hello", "yesterday", "maybe later",
])
def test_anything_else_is_no_answer(text):
    assert meal_answer(text) is None


# ── the review of the quick fixes 3: what a "no" sounds like ────────────
@pytest.mark.parametrize("text", [
    "沒有", "没有", "沒有喔", "没有啦", "沒有耶", "我沒有", "嗯，沒有", "嗯沒有", "沒",   # 沒有 alone or with a particle
    "No.", "no", "Nope.", "Nah", "Oh no.", "No I didn't.", "No, I have not.", "I have not.", "I have not had lunch",
    "owh i haven't eat", "I haven't eat", "I haven't had lunch yet.", "I haven't yet.", "I haven't", "I havent",
    "I did not eat", "not yet, I'm going to eat soon",
    "要吃了", "快要吃了", "馬上就吃了", "我等等就吃了", "等一下吃", "等一下就吃", "待會吃", "我準備要吃了", "快吃了",
    "I'm about to eat", "I'll eat later",                                             # about to eat
    "猶未", "還未", "還未食", "我猶未食", "未食",                                     # Taiwanese and Cantonese
])
def test_a_no_and_an_about_to_eat_are_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    "吃飽了，藥還沒吃", "我吃過了，可是還沒吃藥", "飯吃了，藥沒吃", "有，可是我還沒吃藥", "吃過了，藥也還沒",
    "吃饱了药还没吃", "我吃過了，等一下要吃藥", "I ate, but I haven't taken my medicine yet",
])
def test_the_medicine_still_to_take_says_nothing_about_the_meal(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", [
    "還沒吃藥", "藥還沒吃", "沒吃藥", "我還沒有吃藥", "I haven't taken my pills",
    "吃了沒", "你吃了沒？", "您有吃飯了嗎？", "王小明，您有吃飯了嗎？", "吃飽未", "有沒有吃飯？", "Have you eaten yet?",
    "一位住在台灣的長輩正在跟照護機器人說話，聊的是吃藥的事。",   # the server's prompt, echoed for a quiet segment
    "An older adult in Taiwan is talking to a care robot about their medicine.",
    "沒有餓", "我有點累", "是這樣的", "不對", "呃", "I have no idea",
])
def test_the_medicine_a_question_back_or_a_word_inside_another_is_no_answer(text):
    assert meal_answer(text) is None


@pytest.mark.parametrize("text", [
    "吃飯了", "我吃飯了", "食飽矣", "食饱了", "有喔", "我有", "嗯嗯", "Yeah", "I've eaten",
    "沒有啦，我吃過了", "No, I already ate",   # a bare "no" gives way to what the patient says they ate
])
def test_more_eaten_forms(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", ["還沒，沒有", "沒有，還沒吃", "No, not yet", "沒有，等一下吃"])
def test_a_no_with_a_not_eaten_form_is_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


# ── the re-review of the quick fixes 3: which statement wins ────────────
EXPLICIT_EATEN_ZH = ("吃過", "吃过", "吃飽", "吃饱", "吃完飯", "吃完饭", "吃了飯", "吃了饭", "吃飯了", "吃饭了", "食飽", "食過")
EXPLICIT_EATEN_EN = ("I ate", "I've eaten", "I have eaten", "already ate", "I had lunch", "I had dinner",
                     "I had breakfast", "I had a meal")
ABOUT_TO_EAT_ZH = ("等一下吃", "待會吃", "要吃了", "快吃", "馬上就吃")
ABOUT_TO_EAT_EN = ("I'm going to eat", "I'll eat later")
EXPLICIT_NOT_EATEN_ZH = ("還沒吃飯", "沒吃飯", "還沒吃", "沒吃", "沒有吃", "還沒有吃", "未食", "猶未")
EXPLICIT_NOT_EATEN_EN = ("I haven't eaten", "I didn't eat", "not eaten", "not yet")


@pytest.mark.parametrize("text", EXPLICIT_EATEN_ZH + EXPLICIT_EATEN_EN)
def test_each_explicit_eaten_form_alone_is_eaten(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", ["吃過了，等一下吃", "我吃飽了，馬上吃", "I ate, I'll take it later"])
def test_an_explicit_eaten_statement_wins_over_eating_still_to_come(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", [f"{eaten}，{soon}" for eaten in EXPLICIT_EATEN_ZH for soon in ABOUT_TO_EAT_ZH]
                         + [f"{eaten}, {soon}" for eaten in EXPLICIT_EATEN_EN for soon in ABOUT_TO_EAT_EN])
def test_every_explicit_eaten_form_wins_over_every_about_to_eat_form(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", [
    "I ate, I haven't taken it yet", "I've eaten, I didn't take it", "I had lunch, I'm not hungry",
    "I have eaten, but I haven't taken it", "Already ate, didn't sleep well",
])
def test_an_explicit_eaten_statement_wins_over_a_bare_english_negation_about_something_else(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", ABOUT_TO_EAT_ZH + ABOUT_TO_EAT_EN + (
    "要吃飯了", "快吃飯了", "馬上就吃飯了", "等一下就吃飯了", "我待會吃飯了"))   # 吃飯了 inside eating still to come
def test_eating_still_to_come_alone_stays_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", EXPLICIT_NOT_EATEN_ZH + EXPLICIT_NOT_EATEN_EN)
def test_each_explicit_not_eaten_form_alone_is_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [f"{eaten}，{no}" for eaten in EXPLICIT_EATEN_ZH for no in EXPLICIT_NOT_EATEN_ZH]
                         + [f"{eaten}, {no}" for eaten in EXPLICIT_EATEN_EN for no in EXPLICIT_NOT_EATEN_EN])
def test_an_explicit_not_eaten_statement_still_wins_over_an_explicit_eaten_one(text):
    assert meal_answer(text) == "not_eaten"


# ── the re-review of the quick fixes 3: 什麼 asks nothing back ──────────
@pytest.mark.parametrize("text", ["我還沒吃什麼", "還沒吃什麼", "沒吃什麼", "沒有吃什麼", "我还没吃什么", "没吃什么"])
def test_a_not_eaten_ending_in_what_is_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", ["吃什麼？", "吃什么", "吃飯了嗎？", "吃飯了沒", "吃了没", "有沒有吃？"])
def test_what_alone_and_the_questions_back_are_no_answer(text):
    assert meal_answer(text) is None


# ── the third review of the quick fixes 3: 吃了 is said, a "yes" leads, a "？" asks back ──
@pytest.mark.parametrize("text", [
    "吃了，等一下吃", "我吃了，等下吃", "吃了，藥等一下吃", "吃完了，藥待會吃", "有吃，等一下吃", "吃了，那藥要吃幾顆？",
])
def test_chi_le_chi_wan_and_you_chi_are_explicit_eaten_statements(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", ["要吃了", "快吃了", "等一下就吃了", "我要吃了", "馬上吃了", "還沒，快要吃了"])
def test_chi_le_right_after_an_about_to_eat_word_stays_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    "Yes, but I haven't taken it yet.", "Yes I have, but I haven't taken it yet.", "有啊，藥等一下吃", "有，要吃幾顆？",
    "Yes, I'm going to eat",                                        # the accepted cost of a leading "yes"
    "Yeah, but I haven't taken it yet.", "Yep, but I haven't taken it yet.", "Yes I did, but I haven't taken it yet.",
    "I did, but I haven't taken it yet.", "Oh yes, I'll eat later", "有，等一下吃", "有喔，藥待會吃",
])
def test_a_clause_that_starts_with_a_yes_is_an_explicit_eaten_statement(text):
    assert meal_answer(text) == "eaten"


@pytest.mark.parametrize("text", ["I did not take it yet", "Yes, I haven't eaten", "有，還沒吃", "有點餓，等一下吃"])
def test_i_did_not_a_not_eaten_after_a_yes_and_you_dian_are_no_yes(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    "要吃什麼藥？", "今天要吃什麼藥？", "你要吃什麼？", "藥要吃幾顆？", "要吃什麼藥?",   # a half-width "?" as well
    "Are you going to eat?", "What medicine do I take?",
])
def test_a_clause_ending_in_a_question_mark_asks_back(text):
    assert meal_answer(text) is None


@pytest.mark.parametrize("text, answer", [
    ("我還沒吃什麼", "not_eaten"),            # no question mark: an answer
    ("我吃了，你要吃什麼？", "eaten"),
    ("還沒吃？", "not_eaten"), ("吃過了？", "eaten"), ("I haven't eaten yet?", "not_eaten"),   # an explicit statement
    ("I ate, what about you?", "eaten"),
])
def test_a_question_mark_drops_only_a_clause_without_an_explicit_statement(text, answer):
    assert meal_answer(text) == answer


# ── the fourth review of the quick fixes 3: 去/再/才 before 吃, more about-to-eat words, "yes I haven't" ──
@pytest.mark.parametrize("text", [
    "我要去吃了", "要去吃了啦", "要去吃飯了", "現在要去吃飯了", "準備去吃了", "等一下就去吃了", "沒有，我要去吃了",
    "我等一下吃，我要去吃了", "要吃了，我要去吃了",
])
def test_the_chi_after_an_about_to_eat_word_and_qu_jiu_or_zai_is_never_an_explicit_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    "等一下再吃", "待會再吃", "晚一點再吃", "我晚點再吃", "我等一下才吃", "等一下去吃", "我正要去吃", "現在要去吃",
    "我等一下就去吃飯", "我待會兒就去吃", "等我兒子回來再吃",
    "晚一些再吃", "等等再吃", "一會兒再吃", "待會兒吃", "等我回來再吃", "等我兒子回來之後再吃", "等一下先去吃",
])
def test_more_about_to_eat_words_and_the_middle_words_are_not_eaten(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", ["Yes I haven't", "Yeah I didn't", "Yep I haven't", "Yes I haven't eaten"])
def test_a_yes_followed_directly_by_a_negation_is_a_no(text):
    assert meal_answer(text) == "not_eaten"


@pytest.mark.parametrize("text", [
    "我剛才吃了", "我去吃了", "我先吃了", "吃過了，晚點再吃藥", "吃過了，等一下再吃", "我吃飽了，要去睡了",
])
def test_an_explicit_eaten_word_not_after_an_about_to_eat_word_still_wins(text):
    assert meal_answer(text) == "eaten"


# ── the fifth review of the quick fixes 3: a negated 要 is no about-to-eat word, "yes I haven't taken it" ──
@pytest.mark.parametrize("text", [
    "我吃很飽了，不要再吃了", "吃很飽了不要再吃了", "吃太飽了，不要再吃了", "飽了飽了，不要再吃了", "我已經飽了不要再吃了",
    "我吃很多了，不要再吃了", "我不要再吃了，吃太多了", "我不要再吃了", "不要再吃了，吃不下了", "我吃得很饱，不要再吃了",
    "不需要再吃了", "我不想要再吃了", "別再吃了", "我不想再吃了",
])
def test_a_negated_yao_before_a_middle_word_is_no_about_to_eat_word(text):
    assert meal_answer(text) == "eaten"


def test_bu_yao_right_before_chi_stays_not_eaten():
    assert meal_answer("不要吃了") == "not_eaten"


@pytest.mark.parametrize("text", ["Yes I haven't taken it yet", "Yes I didn't take it", "Yeah I didn't skip lunch"])
def test_a_yes_then_a_negation_with_more_words_after_it_is_still_a_yes(text):
    assert meal_answer(text) == "eaten"   # "Yes I haven't" alone is "not_eaten" (the fourth review's test above)


# ── the listener's "meal" mode ──────────────────────────────────────────
LOGGER = "medcare_reachy.bridge.voice"


def test_the_first_utterance_goes_to_the_server_first_and_only_what_it_says_is_kept(tmp_path, caplog):
    asked = []

    def cloud(segment, language):
        asked.append((len(segment), language))
        return "我還沒吃飯"

    voice, mic, local = cloud_listener(tmp_path, cloud, local_text="")
    caplog.set_level(logging.DEBUG)
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        assert voice.answer_heard() is None and not voice.answer_begun()
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == ("not_eaten", "cloud") and voice.answer_begun()
        assert asked == [(VAD_WINDOW * 2, "zh-TW")] and local == []   # never the local Whisper as well
    finally:
        voice.stop()
    assert "我還沒吃飯" not in caplog.text and "done listener:" not in caplog.text
    assert voice.heard_since(0) is None   # never a claim of "I finished"


@pytest.mark.parametrize("failure", ["none", "raises"])
def test_a_failed_cloud_transcription_falls_back_to_the_local_whisper(tmp_path, failure):
    def cloud(segment, language):
        if failure == "raises":
            raise RuntimeError("no server")
        return None   # server_stt's answer for a 404, a 5xx, a timeout or no network

    voice, mic, local = cloud_listener(tmp_path, cloud, local_text="吃過了")
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == ("eaten", "local") and local == [VAD_WINDOW * 2]
    finally:
        voice.stop()


def test_without_a_server_client_the_local_whisper_decodes(tmp_path):
    voice, mic, local = cloud_listener(tmp_path, None, local_text="not yet")
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == ("not_eaten", "local")
    finally:
        voice.stop()


def test_a_transcription_that_fails_altogether_is_no_answer_and_the_listener_goes_on(tmp_path):
    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    mic, vad, calls = Mic(), FakeVad(), []

    def transcribe(segment):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("whisper failed")
        return "我吃完了"

    voice = DoneListener(mic, "zh-TW", tmp_path, load=lambda models_dir, language: (vad, transcribe))
    voice.cloud_stt = lambda segment, language: None
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == (None, "local")
        voice.set_active(False)
        voice.set_active(True)   # the thread still listens: "done" hears the claim as before
        speak(voice, mic)
        assert wait_for(lambda: voice.heard_since(0) == "吃完")
    finally:
        voice.stop()


def test_only_the_first_utterance_is_the_answer(tmp_path):
    texts = iter(["今天天氣很好", "還沒吃"])
    voice, mic, local = cloud_listener(tmp_path, lambda segment, language: next(texts))
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        speak(voice, mic)
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.1)
        assert voice.answer_heard() == (None, "cloud")
    finally:
        voice.stop()


def test_the_answer_has_begun_once_the_voice_detector_hears_speech(tmp_path):
    for name in STT_FILES:
        (tmp_path / name).write_bytes(b"x")
    mic, vad = Mic(), FakeVad()
    vad.emit = False   # the patient is still speaking: no segment yet
    voice = DoneListener(mic, "zh-TW", tmp_path, load=lambda models_dir, language: (vad, lambda segment: ""))
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        vad.speech = True
        mic.chunks = [np.zeros(VAD_WINDOW, np.float32)]
        assert wait_for(voice.answer_begun)
        assert voice.answer_heard() is None
    finally:
        voice.stop()


def test_a_new_listening_period_or_another_mode_forgets_the_answer(tmp_path):
    voice, mic, local = cloud_listener(tmp_path, lambda segment, language: "還沒")
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        voice.set_active(False, mode="done")
        assert voice.answer_heard() is None and not voice.answer_begun()
        voice.set_active(True, mode="meal")
        assert voice.answer_heard() is None
    finally:
        voice.stop()


def test_an_answer_decoded_after_the_window_closed_is_dropped(tmp_path):
    holder = {}

    def cloud(segment, language):
        holder["voice"].set_active(False)   # the window ends while the server transcribes
        return "吃過了"

    voice, mic, local = cloud_listener(tmp_path, cloud)
    holder["voice"] = voice
    voice.start()
    try:
        voice.set_active(True, mode="meal")
        speak(voice, mic)
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.1)
        voice.set_active(True, mode="meal")
        assert voice.answer_heard() is None and voice.heard_since(0) is None
    finally:
        voice.stop()


# ── the review of the quick fixes 3: the window opens right after the question ──
QUESTION = "王小明，您有吃饭了吗？"   # what the session tells the listener Reachy asked (Matcha's words)


def meal_listener(tmp_path, words, spoken=QUESTION, mode="meal"):
    """A listener in `mode` (the local Whisper only, on a fake clock at 100 s) that has just heard Reachy ask
    the question: it listens again MUTE_TAIL_SECONDS later."""
    voice, mic, vad, clock = chat_listener(tmp_path, words)
    voice.start()
    voice.set_active(True, mode=mode)
    voice.hold()
    voice.note_spoken(spoken)
    voice.release()
    return voice, mic, vad, clock


def test_an_answer_right_after_the_question_is_heard_after_the_chats_short_tail(tmp_path):
    """Not the done mode's DONE_MUTE_TAIL_SECONDS: a patient answering at once was cut (「還沒有吃」 became 「有吃」)."""
    voice, mic, vad, clock = meal_listener(tmp_path, ["還沒有吃"])
    try:
        assert voice.listening_since() == 100.0 + MUTE_TAIL_SECONDS < 100.0 + DONE_MUTE_TAIL_SECONDS
        clock[0] += MUTE_TAIL_SECONDS
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == ("not_eaten", "local") and vad.fed == 4
    finally:
        voice.stop()


@pytest.mark.parametrize("echo", ["您有吃飯了嗎", "王小明您有吃饭了吗", "吃飯了嗎？"])
def test_the_question_heard_back_is_dropped_and_the_window_goes_on(tmp_path, echo):
    voice, mic, vad, clock = meal_listener(tmp_path, [echo, "還沒吃"])
    try:
        clock[0] += MUTE_TAIL_SECONDS
        speak(voice, mic)
        assert wait_for(lambda: not mic.chunks)
        time.sleep(0.1)
        assert voice.answer_heard() is None and not voice.answer_begun()   # still waiting for the patient
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == ("not_eaten", "local")
    finally:
        voice.stop()


@pytest.mark.parametrize("spoken, words, answer", [
    (QUESTION, "吃飯了", "eaten"),                    # inside the question, but an answer
    ("您有吃饭了吗？", "沒有吃飯", "not_eaten"),       # as similar as an echo without the name, but an answer
    (QUESTION, "有", "eaten"),
])
def test_an_answer_that_sounds_like_the_question_is_kept(tmp_path, spoken, words, answer):
    voice, mic, vad, clock = meal_listener(tmp_path, [words], spoken=spoken)
    try:
        clock[0] += MUTE_TAIL_SECONDS
        speak(voice, mic)
        assert wait_for(lambda: voice.answer_heard() is not None)
        assert voice.answer_heard() == (answer, "local")
    finally:
        voice.stop()


def test_listening_since_is_the_meal_windows_own(tmp_path):
    voice, mic, vad, clock = chat_listener(tmp_path, [])
    assert voice.listening_since() is None             # not listening
    voice.set_active(True, mode="done")
    assert voice.listening_since() is None             # another mode
    clock[0] = 105.0
    voice.set_active(True, mode="meal")
    assert voice.listening_since() == 105.0             # Reachy has not spoken: at once
    voice.hold()
    assert voice.listening_since() is None             # Reachy speaks
    voice.release()
    assert voice.listening_since() == 105.0 + MUTE_TAIL_SECONDS
    voice.set_active(False, mode="meal")
    assert voice.listening_since() is None
