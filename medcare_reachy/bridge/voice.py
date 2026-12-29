"""Speech-to-text on the robot: "I finished" while a dose is watched, and words in check-ins.

The slot session turns listening on only while a dose is watched (robot_microphone consent) or during a check-in
conversation (all check-in consents), and mutes it while the robot speaks. Audio stays in memory: silero VAD cuts
speech segments and the robot's recogniser (stt.py: SenseVoice, or Whisper Base when its files are not there) turns each
into text. In "done" mode only whether a "finished" phrase or refusal was heard
leaves this module, and when the patient stopped speaking (`heard_pause()`: Reachy says 「嗯」 while the recogniser
decodes); in "chat" mode the transcript is handed to the session, which sends that text (never audio) to
the server. Nothing is stored here, and nothing the patient said is logged.

In "done" mode (CONTRACT2 of 19 Oct 2026) each segment is first turned into text by the server's cloud speech-to-text
(`cloud_stt`: `server_stt`, POST /api/device/stt through the bridge's AppClient, at most CLOUD_STT_SECONDS), and by
the robot's recogniser only when that fails (no live voice on the server, no microphone consent there, a 5xx, a timeout,
no network): the user asked for it so that the patient's 「我吃完了」 is heard. The claim's rule (`done_phrase`, the
negations) is unchanged. One INFO line per segment says how it went, never the words:
`done listener: <seconds> s, <cloud|local>, <ms> ms, <accepted <word>|no finished word|negation|dropped while muted>`.
After a failed cloud attempt the source reads `local after cloud (<ms> ms)`, the time that attempt took; the other ms
are the whole decode, cloud and robot. "chat" mode (the check-in's text chat) still decodes on the robot only.

"meal" mode (CONTRACT3 of 19 Oct 2026) hears the answer to the meal question 「您有吃飯了嗎？」: the patient's first
utterance, turned into text the same way as in "done" (the cloud first, the robot's recogniser as the fallback). Only what
it says leaves this module (`answer_heard()`: `meal_answer`'s "not_eaten", "eaten" or None, and who wrote the text),
never the words, and nothing is logged here (the session logs the one line). From 0.18.29 ongoing speech is cut at
MEAL_SEGMENT_SECONDS (to the next VAD window), through the same segment gate and decoding. Since the review of
20 Oct 2026 it listens again after the chat's short tail (MUTE_TAIL_SECONDS, not the done mode's: a patient who answered at once lost
the start of 「還沒有吃」), drops a first utterance that is only the question heard back (the chat's echo guard,
`note_spoken`), and says when it began to listen (`listening_since()`), so the session's window counts from then.
"dose" mode is the same for 「您的藥都吞下去了嗎？」, read by `dose_answer` (ANSWERS holds each question's reader).

In "chat" mode what was said is handed over as soon as its last segment is decoded, unless the patient has started
speaking again, and comes with timings of each stage (no audio, no words) for the conversation history page.
The session learns that the patient paused as soon as the VAD releases their words (`heard_pause()`), before they
are decoded, so Reachy can answer at once with a 「嗯」 (`note_ack()`). Once the words it answered are handed over,
Reachy says it is thinking about them (「我再想一下喔。」, `think_aloud`, `note_filler()`): only then, so a patient
going on after their pause is never talked over within one turn (their words and Reachy's echo mixed in one segment
came out of SenseVoice garbled, losing 「活」 of 「我不想…活了」), and a cough that decodes to nothing gets no promise of
an answer. The microphone stays on meanwhile, and nothing it hears is ever silenced: should the 「嗯」 or the phrase
come back through it, it is recognised by its words and dropped.

From robot app 0.18.4 (the user's decision of 16 Nov 2026: the patient's face must be in view for sound to count as
the patient) the slot session is asked about every segment the moment the voice detector cuts it (`accept_segment`:
the patient seen verified near its end, session.VOICE_SEEN_SECONDS). A segment it refuses is dropped before anything
else, in every mode: no pause reported (so no 「嗯」), no speech-to-text, no emotion. One INFO line per drop, its length
and the mode, never words: `listener: <seconds> s dropped in <mode> mode: the patient was not seen near it`; a chat
turn counts them (unseen_dropped). A chat turn also waits at most MAX_TURN_WAIT_SECONDS for speech the voice detector
still hears (never for a segment already cut and decoding); the speech going on then is the next turn, also what is
heard of it before Reachy begins to answer (take_utterance_with_metrics).

From robot app 0.18.6 (the wake call, bridge/wake.py) the chunks read while no slot listens are no longer all thrown
away: while the wake call's ear wants audio (the runner armed it: the server's heartbeat allows it and the robot is
idle), each goes to it as 16 kHz mono (`idle_ear`, `_to_idle_ear`), on its own thread; never while a slot has
listening on, while Reachy speaks (held), or while a live chat or a family call has the microphone (suspended). This
thread stays the microphone's one reader, and nothing here decides anything about a name.
"""

import asyncio
import difflib
import logging
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from medcare_reachy.bridge import audio_format, subtitles
from medcare_reachy.bridge.media import resample

log = logging.getLogger(__name__)

STT_DIR = Path.home() / ".medcare_reachy" / "models" / "stt"
VAD_MODEL = "silero_vad.onnx"
STT_FILES = (VAD_MODEL,)
SAMPLE_RATE = 16000
WAKE_AUDIO_MAX_SECONDS = 12.0    # newest audio only, even if a confirmed wake never reaches a live chat
VAD_WINDOW = 512                 # silero VAD's window at 16 kHz
MEAL_SEGMENT_SECONDS = 3.0      # cut a noisy meal answer without waiting for silence (other modes keep 8 s)
MIN_SILENCE_SECONDS = 0.5        # VAD: a pause this long ends a speech segment
MIN_SPEECH_SECONDS = 0.25        # VAD: speech this long starts a segment (is_speech_detected() says so only then)
MUTE_TAIL_SECONDS = 0.35         # chat: the speaker's echo dies down after Reachy speaks (the echo guard catches the rest)
# chat: Reachy's acknowledgement (note_ack) comes back through the microphone, if at all, about MUTE_TAIL_SECONDS
# after it is handed over: the SDK's one audio pipeline delays both the speaker and the microphone by its ~0.17 s
# latency. Speech that starts from the acknowledgement until this long after its echo can have ended may be that echo.
ACK_ECHO_SECONDS = 0.5
# chat: the thinking phrase follows the hand-over this long after, unless by then the patient is speaking again (the
# VAD says so after MIN_SPEECH_SECONDS of speech, and the microphone reaches the app ~0.17 s late): Reachy doesn't
# start talking over a patient who went on, and its echo doesn't land in the middle of their words. Speech heard
# while Reachy's 「嗯」 may still be echoing, or being decoded, is waited for (its words decide) up to THINK_WAIT_SECONDS.
THINK_AFTER_SECONDS = 0.5
THINK_WAIT_SECONDS = 2.0
# How speech-to-text writes a 「嗯」 or a filler like it, at the start of a transcript. Characters that also begin
# words (恩人, 额头, 唔係, 哼歌) count only on their own.
ACK_LEAD = re.compile(r"^(?:[\W_]*(?:[嗯呃]+|[恩额唔哼]+(?![^\W_])|m+-?h?m+(?![a-z])|hm+(?![a-z])))+[\W_]*",
                      re.IGNORECASE)
# Reachy's thinking phrases (clips/manifest.json "variants" > "thinking": 「我再想一下喔。」「讓我想一想喔。」
# 「我想想看喔。」) in the Simplified words SenseVoice writes back. Rendered with the robot's voice and played through
# a simulated speaker and room, it wrote them word for word, or without the closing 哦; with the echo's start or end
# lost, the rest of the phrase (THINKING_FORMS); also 在 for 再 and 喔 for 哦, and with the patient talking at the
# same time 叫 for 让 and 享/响 for 想 (_SOUND_ALIKES).
THINKING_PHRASES = ("我再想一下哦", "让我想一想哦", "我想想看哦")
MIN_FORM_CHARS = 3   # shorter scraps ("一下", "想看") are never taken for the phrase
_SOUND_ALIKES = {"再": "[再在]", "哦": "[哦喔噢]", "让": "[让讓叫]", "想": "[想享响]"}


def _leftovers(phrase: str) -> set[str]:
    """The phrase, and what is left of it when the VAD missed its start or its end, at least MIN_FORM_CHARS long,
    each also without the closing 哦."""
    heads = {phrase[:end] for end in range(MIN_FORM_CHARS, len(phrase) + 1)}
    tails = {phrase[start:] for start in range(len(phrase) - MIN_FORM_CHARS + 1)}
    forms = heads | tails
    return {form for form in forms | {form.rstrip("哦") for form in forms} if len(form) >= MIN_FORM_CHARS}


THINKING_FORMS = tuple(sorted(set().union(*map(_leftovers, THINKING_PHRASES)), key=len, reverse=True))


def _thinking_form(words: str) -> str:
    return r"[\W_]*".join(_SOUND_ALIKES.get(ch, re.escape(ch)) for ch in words)


# A phrase counts only when punctuation, a space or the end follows it, so a word the patient said right after it
# stays whole: 「我想想看我想死…」 keeps its 想死.
THINKING_LEAD = re.compile(r"^(?:%s)(?=[\W_]|$)[\W_]*" % "|".join(map(_thinking_form, THINKING_FORMS)))
# "done" claims have no echo guard (the prompt ends with 「我吃完了」 itself), so the mode keeps
# the longer tail: Reachy's own "我吃完了" must never be heard as the patient saying it. "meal" has the chat's tail and
# echo guard: the answer to 「您有吃飯了嗎？」 often comes at once.
DONE_MUTE_TAIL_SECONDS = 0.8
MUTE_TAILS = {"done": DONE_MUTE_TAIL_SECONDS, "chat": MUTE_TAIL_SECONDS, "meal": MUTE_TAIL_SECONDS,
              "dose": MUTE_TAIL_SECONDS}
CLOUD_STT_SECONDS = 8.0          # done: the server's text of one segment (AppClient.stt); the robot's recogniser after this long
MAX_QUEUED_SEGMENTS = 8
# chat: a turn waits at most this long for speech the voice detector still hears (counted from when its first waiting
# segment ended, or Reachy stopped speaking if later): then what is decoded goes to the session ("capped" in its
# metrics) and what the patient says until Reachy begins to answer it is the next turn (the carry window). The decode
# of a segment already cut is always waited for, so 「我不想…活了」 split by a pause stays one turn for the server's
# keyword screen. Talk that never pauses (a TV, the patient in view) held turns back 34-73 s on 16 Nov 2026 (robot app
# 0.18.4).
MAX_TURN_WAIT_SECONDS = 15.0
ECHO_MIN_CHARS = 3               # chat: shorter transcripts ("嗯", "好") are never taken for Reachy's own voice
ECHO_RATIO = 0.6                 # chat: this similar to what Reachy just said -> its own voice
# chat: only speech starting this soon after listening resumed can be an echo, so the patient repeating Reachy's
# words later on ("吃早餐了" after "您今天吃早餐了吗？") is kept. echo_dropped counts the echoes inside this window.
ECHO_WINDOW = 1.5
# dose: a yes that was already sounding when listening began has lost its start, which may have been a "not"
# (「沒有」 heard as 「有」), or it is the end of Reachy's own question: it is asked again.
CUT_YES_SECONDS = 0.25
MODES = ("done", "chat", "meal", "dose")
IDLE_SLEEP = 0.02
SUSPEND_WAIT_SECONDS = 1.0       # suspend(): the longest it waits for a microphone read in progress to end
# Nice value of the listener thread and the decoder threads it starts: when the Pi is busy, speech yields to the
# camera stream. On 2 Oct 2026, while a dose was watched, decoding the patient's "I finished" coincided with the
# frame stream falling from 10 to 6-7 fps for about 3 s (the server needs 12). The ~1 s stream gaps seen that day
# came in every slot state, mostly with the listener off, so they have another cause (runner.py logs them).
VOICE_NICE = 5

# How a patient says they have taken it, as speech-to-text writes it (5 Dec 2026: of 58 ways to say it 23 were heard,
# and 「太好了」 or 「我要吃了」 counted). Judged clause by clause (done_phrase), Traditional folded to Simplified.
# 吃晚了, 吃玩了 and 吃碗了 are how 吃完了 is misheard.
_TAKEN_ZH = re.compile(
    r"(?:吃|喝|吞|服用|服|用|呷|食)药?(?:完|掉|光|下去|过)|吞下|(?:吃|喝|吞|服用|药)了(?!一半|一点|一些|吗|没)"
    r"|吃药?好(?=了|啦|啰|囉|咯|喔|哦|$)|吃(?:晚|玩|碗|万|萬|丸)(?=了|啦|囉|咯|喔)|[吃食]好矣|吃(?:囉|啰|咯)")
_DONE_ALONE = re.compile(
    r"(?:我|都|已经)*(?:(?:好|可以|ok|完成|结束|弄好)(?:了|啦|囉|啰|咯|喔|哦)+"
    r"|(?:好了[啦喔哦啊呀吧耶囉啰]*){2,})")
# Watch refusals: bare words need the whole utterance; a medicine clause may end in 不要.
_REFUSAL_PARTICLES = r"[啦喔哦啊呀吧耶囉啰]*"
_REFUSAL_ALONE = re.compile(r"(?:我?不要(?:不要)*|不想|免了)" + _REFUSAL_PARTICLES)
_REFUSAL_TODAY = re.compile(r"我?今天不吃" + _REFUSAL_PARTICLES)
_REFUSAL_MEDICINE_END = re.compile(r"(?:药|这个|太苦了).*?(?:我)?不要" + _REFUSAL_PARTICLES + r"$")
# before the verb: not taken, or not yet; anywhere: a question, or something other than the medicine
_NOT_YET_ZH = re.compile(r"没|不|未|别|要|该|該|等|快|想|准备|忘|如果|还在|待会|一下|再")
# Across the whole utterance: another occasion cannot confirm this dose.
_ANOTHER_TIME_ZH = re.compile(r"昨|大?前天|上次|上回|上个(?:礼拜|星期|月)|之前|以前|那天")
_ANOTHER_TIME_EN = re.compile(r"\b(?:yesterday|last\s+(?:night|time|week)|the\s+other\s+day)\b")
_ASKS_ZH = re.compile(r"吗|是不是|有没有|没有?$|多久|怎|谁|誰|什么|几")
_FOOD_ZH = re.compile(r"水都?喝|饭|餐|粥|面包|点心|水果|零食|(?:完|了|过|光)(?:水|茶|牛奶|咖啡|汤|东西)")
# polite words that hold a "not" of their own: 「不好意思我吃完了」
_POLITE_ZH = re.compile(r"不好意思|没问题|没错|没关系|对不起|不客气|不小心")
_TAKES_BACK_ZH = re.compile(r"(?:还)?(?:没|没有|不是|不对)[啦喔哦]?")
# Who took it: the last person named before the verb (_someone_else). 5 Dec 2026: 「我兒子也吃過這個藥」 and
# 「醫生說吃完要多喝水」 were heard as the patient's claim; 「你看我吃完了」 still is one. Not 阿嬤, 阿公, 奶奶 or
# 爺爺: an elderly patient often calls themself that (「阿嬤吃完了」); not the 他 of 其他.
_PERSON_ZH = re.compile(
    r"我|你|您|(?<!其)他|她|牠|大家|别人|別人|人家|儿子|女儿|孩子|小孩|孙|孫|老伴|先生|太太|老公|老婆|爸|妈|媽|哥|姐"
    r"|弟|妹|阿姨|叔|伯|朋友|邻居|鄰居|同学|同學|医生|醫生|医师|醫師|护士|護士|老师|老師|狗|猫|貓")
_PERSON_EN = re.compile(r"\b(?:i|we|he|she|they|you|everyone|someone|somebody|nurse|doctor|my (?:son|daughter|wife"
                        r"|husband|friend|mother|mom|father|dad|brother|sister|grandson|granddaughter|neighbou?r|dog|cat))\b")
_TAKEN_EN = re.compile(r"\b(?:finished|done|took it|took them|taken|swallowed(?: it)?|had it|all gone"
                       r"|took (?:my|the) (?:pills?|medicines?|meds|medication|tablets?))\b")
_NOT_YET_EN = re.compile(r"\bnot\b|n't\b|\bnever\b|\b(?:almost|nearly|when|if|until|once|going to|gonna|let me"
                         r"|are you|did you|have you|is it)\b")
# The words the listener's log line calls "finished" when a claim was refused (done_decision).
DONE_WORDS = ("吃完", "吃好", "吃了", "吃过", "吃過", "吞了", "吞下", "服用了", "好了", "完成",
              "finished", "done", "took it", "taken")

# The answer to the meal question (CONTRACT3 of 19 Oct 2026), as the speech-to-text writes it. Chinese forms are
# matched with Traditional folded to Simplified (_MEAL_FOLD) and spaces and punctuation dropped, with or without
# 飯/饭/餐/東西 after them (不餓…還沒 holds 還沒); English forms as whole words, in lower case, with a curly apostrophe
# read as a straight one. A "not eaten" form wins over an "eaten" one in the same answer.
# The review of the quick fixes 3 (20 Oct 2026) added:
# - the patient's "no": 沒有/没有 or 沒 as a clause of its own, with 我/還/都/也 before it and a particle after it, and an
#   English clause that begins with "no", "nope" or "nah". It counts only when nothing in the answer says they ate:
#   「沒有啦，我吃過了」 is "eaten". 有 right after 沒 is never the eaten 有, and "i have" never the eaten form when
#   "not" or n't follows (NOT_EATEN_PHRASES holds those).
# - "haven't", "have not", "didn't", "did not" alone, and eating still to come (要吃, 快吃, 等一下吃, "going to eat").
# - Taiwanese and Cantonese: 猶未, 還未, 未食 (not eaten), 食飽, 食過, 食咗 (eaten); 吃飯了 (eaten).
# - Words about the medicine are taken out first (_MEDICINE_ZH, _MEDICINE_EN): 「吃飽了，藥還沒吃」 says the patient ate.
# - The single words 有, 嗯, 對, 是 count only as a clause of their own (「有喔」, 「是的」), never inside other words
#   (沒有, 有點, 可是, 不對); and a clause that asks the question back (ending in 嗎, 吃…沒/沒有/未, or holding
#   有沒有, 「吃了沒」, 「您有吃飯了嗎」) is no answer.
# The re-review (20 Oct 2026) set the order: an explicit "not eaten" about the meal (NOT_EATEN_WORDS, _NOT_EATEN_EN,
# or an English clause that is only "(no,) I haven't" or "I didn't") wins over everything; then an explicit "eaten"
# (EXPLICIT_EATEN_WORDS, _EATEN_EN) wins over eating still to come and over a bare "haven't"/"didn't" about something
# else: 「吃過了，等一下吃」 and "I ate, I'll take it later" are "eaten". The 吃 of eating still to come is never an
# explicit "eaten" (「要吃飯了」 holds 吃飯了). 什麼 asks nothing back: 「我還沒吃什麼」 is "not_eaten".
# The third review (20 Oct 2026) added three things, in the same order:
# - 吃了, 吃完 and 有吃 are explicit "eaten" words: 「吃了，等一下吃」 is "eaten", while 「要吃了」 and 「馬上吃了」 stay
#   "not_eaten" (the 吃 of eating still to come is never one).
# - A clause that starts with yes, yeah, yep or "I did" (not "I did not"), or with 有 as a word of its own (有, 有啊,
#   有喔; not 有點, 有的), is an explicit "eaten": "Yes, but I haven't taken it yet." and 「有，要吃幾顆？」 are "eaten",
#   and so is "Yes, I'm going to eat" (the accepted cost).
# - A clause that ends in a question mark (？ or ?) asks back unless it holds an explicit "eaten" or "not eaten":
#   「要吃什麼藥？」 is no answer, 「我吃了，你要吃什麼？」 is "eaten", 「還沒吃？」 is "not_eaten".
# The fourth review (20 Oct 2026) added two things:
# - 就, 再, 才, 去 or 先 (or several, such as 就去) may stand between an about-to-eat word and its 吃, and the
#   about-to-eat words take in 晚點, 晚一點, 晚一些, 一會兒, 現在要 and 等我…回來(之後) (兒, 來, 後 and 現 join the fold, so
#   待會兒 counts too): 「我要去吃了」, 「等一下再吃」 and 「等我兒子回來再吃」 are "not_eaten". An explicit "eaten" with no
#   about-to-eat word before it still wins: 「我剛才吃了」 and 「我去吃了」 are "eaten".
# - A yes, yeah or yep followed directly by a negation is a "no": "Yes I haven't" is "not_eaten", like "No, I haven't".
# The fifth review (20 Oct 2026) narrowed both:
# - A negated 要 (不要, 不想要, 不需要) takes no middle word: 「我吃很飽了，不要再吃了」 and 「不需要再吃了」 are "eaten" (their
#   吃了), as before the fourth review, and 「不要吃了」 stays "not_eaten" (要吃). 別再 and 不想再 hold no 要: 「別再吃了」 is "eaten".
# - The yes followed by a negation is a "no" only as a whole clause ("Yes I haven't (yet)"): "Yes I haven't taken it
#   yet" and "Yeah I didn't skip lunch" still start with a yes and are "eaten".
_MEAL_FOLD = str.maketrans("還沒飯東餓過飽對藥嗎麼會準備馬猶點喫兒來後現個禮這錯問題關係當", "还没饭东饿过饱对药吗么会准备马犹点吃儿来后现个礼这错问题关系当")
NOT_EATEN_WORDS = ("還沒吃", "没吃", "沒吃", "沒有吃", "還沒有吃", "未吃", "還沒", "还没", "猶未", "還未", "未食")
NOT_EATEN_PHRASES = ("haven't", "havent", "have not", "didn't", "didnt", "did not",   # an explicit "eaten" wins
                     "going to eat", "gonna eat", "about to eat", "eat later")
EXPLICIT_EATEN_WORDS = ("吃過", "吃飽", "吃完飯", "吃了飯", "吃飯了", "食飽", "食過", "吃了", "吃完", "有吃")
EATEN_WORDS = ("吃過", "吃过", "吃了", "吃飽", "吃饱", "吃完", "有吃", "有啊", "吃飯了", "食飽", "食過", "食咗")
EATEN_ALONE = ("有", "嗯", "對", "是")
EATEN_PHRASES = ("yes", "yeah", "yep", "i have", "i ate", "already ate", "i've eaten")
NO_WORDS = ("no", "nope", "nah")
_MEAL_PARTICLES = "[啊啦喔哦噢耶呢吔欸诶呀吧嘛的了啰唷哟捏哈]*"
_MEAL_FILLERS = "[嗯呃喔哦噢啊欸诶唉]*"
_SOON_EATING = re.compile(r"(?:(?:(?<!不)(?<!不想)(?<!不需)要|快|马上|等一下|等下|等等|待会儿?|等会儿?|一会儿?|晚一?[点些]"
                          r"|准备|正要|现在要|等我[^吃]{0,8}?回来(?:之后|以后)?)[就再才去先]*|要就?)吃")   # negated 要: 要吃, 要就吃
_EATEN_CLAUSE = re.compile(r"%s我?(?:%s)+%s" % (_MEAL_FILLERS, "|".join(EATEN_ALONE).translate(_MEAL_FOLD),
                                              _MEAL_PARTICLES))
_ACK_CLAUSE = re.compile(r"%s嗯+%s" % (_MEAL_FILLERS, _MEAL_PARTICLES))   # 「嗯」 alone: before a "no", a filler
_NO_CLAUSE = re.compile(r"%s我?[还都也]?没有?%s" % (_MEAL_FILLERS, _MEAL_PARTICLES))
_MEAL_QUESTION = re.compile(r"吗$|有没有|吃[饭过饱完了东西餐]*(?:没有|没|未)$")
_MEALS_EN = r"(?:my |a )?(?:lunch|dinner|breakfast|supper|meal)"
_NOT_EATEN_EN = re.compile(r" (?:(?:haven't|havent|have not|didn't|didnt|did not) (?:yet )?"
                           r"(?:eaten|eat|ate|(?:had|have) (?:%s|any|anything|food))|not eaten|not yet) " % _MEALS_EN)
_EATEN_EN = re.compile(r" (?:i (?:already |just )?ate|i(?:'ve| have) (?:already |just )?eaten|already ate"
                       r"|i(?:'ve| have)? (?:already |just )?had %s) " % _MEALS_EN)
_MEDICINE_ZH = re.compile(r"(?:[还也都]*(?:没有|没|未)?(?:吃|服用|服)(?:了|过|完)?)?药[物品]?[也都还]*(?:没有|没|未)?"
                          r"(?:吃|服用|服)?(?:了|过|完)?")
_MEDICINE_EN = re.compile(r"\b(?:(?:i\s+)?(?:have\s+not|haven't|havent|did\s+not|didn't|didnt|not)\s+(?:yet\s+)?)?"
                          r"(?:taken|take|took|had|have|having|taking)?\s*(?:my|the|their|your|any)?\s*"
                          r"(?:medicines?|medications?|meds|pills?|tablets?)\b(?:\s+yet)?")
_CJK_CLAUSE = re.compile(r"([㐀-鿿豈-﫿]+)([^㐀-鿿豈-﫿]*)")   # a clause, and what ends it: anything else
_EN_CLAUSE = re.compile(r"([\w\s']*)([^\w\s']*)")   # an English clause, and the punctuation after it
_EN_LEAD = ("oh", "owh", "um", "uh", "ah", "well")
_YES_EN = ("yes", "yeah", "yep")
_EN_NEGATION = r"(?:haven't|havent|have not|didn't|didnt|did not)"
# An English clause that is only the answer's "(no,) I haven't" or "I didn't": the question's own verb, left out.
# "Yes I haven't" is one too: a yes followed directly by a negation is a "no".
_NOT_EATEN_EN_CLAUSE = re.compile(r"(?:(?:%s) )*(?:i )?%s(?: yet)?" % ("|".join(_EN_LEAD + NO_WORDS + _YES_EN),
                                                                        _EN_NEGATION))
# A clause that starts with a "yes" (matched at its start): yes, yeah, yep or "I did" in English, 有 as a word of its own.
# "Yes I haven't" alone is caught first by _NOT_EATEN_EN_CLAUSE; "yes I haven't taken it" stays a "yes".
_YES_EN_LEAD = re.compile(r"(?:(?:%s) )*(?:%s|i did(?! not\b))\b" % ("|".join(_EN_LEAD), "|".join(_YES_EN)))
_YES_ZH_LEAD = re.compile(r"%s有(?:$|[啊啦喔哦噢耶呢吔欸诶呀吧嘛啰唷哟捏哈])" % _MEAL_FILLERS)


def meal_answer(text: str | None) -> str | None:
    """What the patient's answer to 「您有吃飯了嗎？」 says: "not_eaten", "eaten", or None for anything else (an empty
    transcript, the question asked back, words only about the medicine). An explicit "not eaten" wins over everything
    (「有，還沒吃」), then an explicit "eaten" over eating still to come or a bare "haven't" (「吃過了，等一下吃」); a
    bare "no" (「沒有」, "Nope.") is "not_eaten" unless the answer also says the patient ate; a 「嗯」 alone is "eaten"
    unless the answer holds a "no" (「嗯，沒有」)."""
    plain = (text or "").lower().replace("’", "'").replace("‘", "'").translate(_MEAL_FOLD)
    # Chinese: no spaces, words about the medicine out, clauses split at anything else, questions asked back dropped
    # (a clause ending in a question mark only when it holds no explicit statement)
    chinese = _MEDICINE_ZH.sub("", re.sub(r"\s+", "", plain))
    clauses = [clause for clause, end in _CJK_CLAUSE.findall(chinese) if not _MEAL_QUESTION.search(clause)
               and not (_asks_back(end) and not _says_not_eaten_zh(clause) and not _says_eaten_zh(clause))]
    joined = "".join(clauses)
    # English: words about the medicine out, clauses that ask back dropped, then whole words ("i have no idea" is no
    # "i have"), and each clause's first word for a "no"
    english_clauses = [(" ".join(re.findall(r"[a-z']+", clause)), end)
                       for clause, end in _EN_CLAUSE.findall(_MEDICINE_EN.sub(" ", plain))]
    english_clauses = [words for words, end in english_clauses
                       if words and not (_asks_back(end) and not _explicit_en(words))]
    english = " %s " % " ".join(english_clauses)
    if _says_not_eaten_zh(joined) or _NOT_EATEN_EN.search(english) \
            or any(_NOT_EATEN_EN_CLAUSE.fullmatch(clause) for clause in english_clauses):
        return "not_eaten"
    if any(_says_eaten_zh(clause) for clause in clauses) or _EATEN_EN.search(english) \
            or any(_YES_EN_LEAD.match(clause) for clause in english_clauses):
        return "eaten"
    if _SOON_EATING.search(joined) or any(f" {phrase} " in english for phrase in NOT_EATEN_PHRASES):
        return "not_eaten"
    without_no = joined.replace("没有", "没")   # 有 right after 沒 is never the eaten 有
    if any(word.translate(_MEAL_FOLD) in without_no for word in EATEN_WORDS) \
            or any(_EATEN_CLAUSE.fullmatch(clause) and not _ACK_CLAUSE.fullmatch(clause) for clause in clauses) \
            or any(f" {phrase} " in english.replace(" i have no ", " ") for phrase in EATEN_PHRASES):
        return "eaten"
    if any(_NO_CLAUSE.fullmatch(clause) for clause in clauses) or any(
            _first_word(clause) in NO_WORDS for clause in english_clauses):
        return "not_eaten"
    return "eaten" if any(_ACK_CLAUSE.fullmatch(clause) for clause in clauses) else None


def _someone_else(before: str, people: re.Pattern) -> bool:
    """The last person named before the verb is not the patient (_PERSON_ZH, _PERSON_EN), and not one who only says
    what the medicine is: 「醫生開的藥吃完了」 is the patient's."""
    named = list(people.finditer(before))
    return bool(named) and named[-1].group() not in ("我", "i", "we") and "的" not in before[named[-1].end():]


def _asks_back(end: str) -> bool:
    """What ends a clause holds a question mark (？ or ?)."""
    return "?" in end or "？" in end


def _says_not_eaten_zh(text: str) -> bool:
    """Chinese text (folded) holds an explicit "not eaten" (NOT_EATEN_WORDS)."""
    return any(word.translate(_MEAL_FOLD) in text for word in NOT_EATEN_WORDS)


def _says_eaten_zh(clause: str) -> bool:
    """A Chinese clause (folded) holds an explicit "eaten" outside eating still to come, or starts with 有 alone."""
    return bool(_YES_ZH_LEAD.match(clause)) or any(
        word.translate(_MEAL_FOLD) in _SOON_EATING.sub("", clause) for word in EXPLICIT_EATEN_WORDS)


def _explicit_en(clause: str) -> bool:
    """An English clause (its words) holds an explicit "not eaten" or "eaten", or starts with a "yes"."""
    padded = f" {clause} "
    return bool(_NOT_EATEN_EN.search(padded) or _NOT_EATEN_EN_CLAUSE.fullmatch(clause) or _EATEN_EN.search(padded)
                or _YES_EN_LEAD.match(clause))


def _first_word(clause: str) -> str | None:
    """An English clause's first word after a filler (oh, um, well), or None."""
    words = re.findall(r"[a-z']+", clause)
    while words and words[0] in _EN_LEAD:
        words.pop(0)
    return words[0] if words else None


def _another_time(text: str | None) -> bool:
    """One whole-utterance check shared by claim detection and its log reason."""
    words = (text or "").lower().translate(_MEAL_FOLD)
    return bool(_ANOTHER_TIME_ZH.search(words) or _ANOTHER_TIME_EN.search(words))


def done_phrase(text: str | None) -> str | None:
    """The words in a transcript that say the medicine was taken, or None."""
    # Decide within the watch's few seconds, including offline with the robot's recogniser. The server's
    # app/services/tool_intents.py claims_intake judges chat turns at a different moment, not this watch.
    if _another_time(text):
        return None
    heard = None
    for clause, end in re.findall(r"([^，,。.!！?？;；、\n]+)([，,。.!！?？;；、\n]*)", (text or "").lower().replace("’", "'")):
        words = re.sub(r"\s+", "", clause)
        # one character for one, so a match is at the same place in `words`
        zh = _POLITE_ZH.sub(lambda polite: "_" * len(polite.group()), words.translate(_MEAL_FOLD))
        if heard and _TAKES_BACK_ZH.fullmatch(zh):
            return None   # 「吃了…沒有」
        if heard or _asks_back(end):
            continue
        taken = _TAKEN_ZH.search(zh)
        before = zh[:taken.start()] if taken else ""
        if _DONE_ALONE.fullmatch(zh):
            heard = words
        elif taken and not (_NOT_YET_ZH.search(before) or _someone_else(before, _PERSON_ZH)
                            or _ASKS_ZH.search(zh) or _FOOD_ZH.search(zh)):
            heard = words[slice(*taken.span())]
        elif ((english := _TAKEN_EN.search(clause)) and not _NOT_YET_EN.search(clause)
              and not _someone_else(clause[:english.start()], _PERSON_EN)):
            heard = english.group()
    return heard


# The patient's answer to 「您的藥都吞下去了嗎？」 (dose_answer), clause by clause: a whole short yes or no, or words that
# say it did not all go down. A single 「嗯」 or 「好」 is no answer: it would record a dose.
_ANSWER_END = "[啊啦喔哦噢耶欸呀嘛的了啰囉唷哟哈]*"
_DOSE_YES_ZH = re.compile(r"[嗯呃喔哦噢啊唉]*我?(?:都|已经)*(?:(?:有|对|是)+[吞吃]?|嗯{2,}|当然)" + _ANSWER_END)
_DOSE_NO_ZH = re.compile(r"[嗯呃喔哦噢啊唉]*我?药?(?:[还都也]?没有?)+" + _ANSWER_END)
_NOT_ALL_ZH = re.compile(r"(?:没|未|不)有?(?:全部|全|都|完全)?[吞吃喝服]|[吞吃喝]不|吐|掉[在到]|药掉|还剩|还有[一二两兩三半\d]")
_NOT_ALL_EN = re.compile(r"\b(?:not yet|haven't|havent|have not|didn't|didnt|did not|spat|spit|dropped)\b")
_DOSE_YES_EN = re.compile(r"(?:(?:%s) )*(?:(?:%s)\b ?)*(?:i (?:did|have)|it did|all of (?:it|them))?"
                          % ("|".join(_EN_LEAD), "|".join(_YES_EN)))
# Said beside an answer and changing nothing, spaces left out; and words that make a yes less than a yes.
_BESIDE = re.compile(r"(?:[嗯呃喔哦噢啊唉好啦您你]|[谢謝]{2}|感恩|小慈|oh|um|uh|ah|well|ok|okay|thanks|thankyou)*")
_NOT_QUITE = re.compile(r"一半|半[颗顆粒]|一[点點]|只|剩|卡|嘴|快|差不多|[应應][该該]|好像|可能|大概|吧"
                        r"|\b(?:half|some|most|part|partly|almost|nearly|only|left|still|stuck|maybe|probably|think|guess|"
                        r"not|never|\w+n't)\b")


def dose_answer(text: str | None) -> str | None:
    """What the patient answers when asked whether the medicine went down: "taken", "not_taken", or None when it is not
    clear, for the robot to ask again. Words that say both are not clear; a "not yet" wins over a bare yes (「對，還沒」).
    A yes records a dose, so it counts only when every clause is understood and none makes it less (_NOT_QUITE)."""
    if _another_time(text):
        return None
    done, no = bool(done_phrase(text)), refusal_phrase(text)
    yes, clear = done, not _NOT_QUITE.search((text or "").lower().replace("’", "'"))
    for clause, end in re.findall(r"([^，,。.!！?？;；、\n]+)([，,。.!！?？;；、\n]*)", (text or "").lower().replace("’", "'")):
        zh = _POLITE_ZH.sub("", re.sub(r"\s+", "", clause).translate(_MEAL_FOLD).replace("没错", "对"))
        plain_no = bool(_DOSE_NO_ZH.fullmatch(zh))
        said_done = bool(done_phrase(clause + end))
        if _asks_back(end) or (_ASKS_ZH.search(zh) and not plain_no) or _FOOD_ZH.search(zh) or "水" in zh:
            clear = clear and said_done
            continue
        words = " ".join(re.findall(r"[a-z']+", clause))
        said_yes = bool(_DOSE_YES_ZH.fullmatch(zh) or (words and _DOSE_YES_EN.fullmatch(words)))
        yes, clear = yes or said_yes, clear and (said_yes or said_done or bool(_BESIDE.fullmatch(zh)))
        no = no or bool(plain_no or _NOT_ALL_ZH.search(zh) or _NOT_ALL_EN.search(words)
                        or _first_word(words) in NO_WORDS)
    if no:
        return None if done else "not_taken"
    return "taken" if yes and clear else None


# The modes in which the robot has asked a question and wants one answer, and who reads it.
ANSWERS = {"meal": meal_answer, "dose": dose_answer}


def refusal_phrase(text: str | None) -> bool:
    """4 Dec 2026: a watched patient's refusal, in either Chinese script or English. Food is not medicine, and
    finished words and 'not yet' are not refusals. Bare refusals (including particles/repetition) need the whole
    utterance; medicine clauses can end in 不要. Decide locally during the watch, including offline.
    This decides only the words; the listener still checks consent, the patient's presence, muting and echo before
    handing a refusal to the visit. No transcript is kept or logged."""
    words = (text or "").lower().replace("’", "'").translate(_MEAL_FOLD)
    plain = _plain(words)
    if any(word in plain for word in ("饭", "食物", "早餐", "午餐", "晚餐", "点心", "零食", "吃完", "吃过", "吃好")) \
            or re.search(r"\b(?:food|meal|breakfast|lunch|dinner|snack|finished)\b|\btook it\b", words):
        return False
    return (bool(_REFUSAL_ALONE.fullmatch(plain) or _REFUSAL_TODAY.fullmatch(plain))
            or any(_REFUSAL_MEDICINE_END.search(clause)
                   for clause in re.split(r"[，,。.!！?？;；、\n]+", re.sub(r"\s+", "", words)))
            or any(word in plain for word in ("不想吃", "不要吃", "我不吃", "不吃药", "不吃了", "吃不下"))
            or bool(re.search(r"\bi\s+(?:don't\s+want\s+to|won't\s+take)\b|\bno\s*,?\s*thanks\b", words)))


def done_decision(text: str | None) -> str:
    """What `done_phrase` made of a transcript, for the listener's log line (never the words): "accepted <word>",
    "another day", "negation" (a finished word a negation voided), "refusal" or "no finished word"."""
    if refusal_phrase(text):
        return "refusal"
    word = done_phrase(text)
    if word is not None:
        return f"accepted {word}"
    if _another_time(text):
        return "another day"
    plain = (text or "").strip().lower()
    return "negation" if any(word in plain for word in DONE_WORDS) else "no finished word"


def to_pcm16(samples) -> bytes:
    """Float samples in [-1, 1] as PCM16 little-endian bytes, what the server's POST /api/device/stt takes."""
    return audio_format.to_pcm16(samples)


def server_stt(app, loop, timeout: float = CLOUD_STT_SECONDS):
    """DoneListener.cloud_stt for the bridge: the listener's thread hands the segment to `app` (AppClient.stt, which
    itself gives up after its STT_TIMEOUT, and after a timeout or no connection answers None at once for its
    STT_BACKOFF_SECONDS) on the bridge's event loop `loop`, and waits for it at most `timeout` and a
    second for the loop. None on any failure (the loop closed by a restart included; the request is then cancelled),
    so the robot's recogniser decodes the segment."""

    def transcribe(segment, language: str) -> str | None:
        request = app.stt(to_pcm16(segment), language)
        try:
            future = asyncio.run_coroutine_threadsafe(request, loop)
        except RuntimeError:   # the loop is closed: the bridge is restarting
            request.close()
            return None
        try:
            text = future.result(timeout + 1.0)
        except Exception:   # concurrent.futures.TimeoutError included
            future.cancel()
            return None
        return text if isinstance(text, str) else None

    return transcribe


def _plain(text: str | None) -> str:
    """Text without punctuation or spaces, for comparing what was heard with what Reachy said."""
    return re.sub(r"[\W_]+", "", (text or "").lower())


def without_ack(text: str) -> str:
    """A transcript without the 「嗯」 it starts with: Reachy's own, heard back, or the patient's filler."""
    return ACK_LEAD.sub("", text, count=1)


def without_filler(text: str) -> str:
    """A transcript without Reachy's own words heard back at its start: a 「嗯」, then one of its thinking phrases (or
    what is left of one), then a 「嗯」 again. Only at the start, and only a whole form followed by punctuation, a
    space or the end: every other word is the patient's and stays."""
    rest = without_ack(text)
    stripped = THINKING_LEAD.sub("", rest, count=1)
    return without_ack(stripped) if stripped != rest else rest


def _ms(seconds: float) -> int:
    return max(0, int(round(seconds * 1000)))


def _in_thread(task) -> None:
    threading.Thread(target=task, name="medcare-thinking", daemon=True).start()


class _Heard(NamedTuple):
    """One transcribed chat segment, with the monotonic times its hand-over metrics come from."""
    text: str
    speech: float      # seconds of voiced audio
    ended: float       # when the patient stopped speaking
    released: float    # when the VAD released the segment
    decode: float      # seconds the recogniser took


class _MicClock:
    """When each microphone sample was heard, also for audio that piled up while a segment was being decoded.

    Samples count from the VAD's last reset, like its segments' `start`. No sample is read before it was heard, so
    each read shows that sample 0 was heard at the latest `read time - samples so far / rate`; the earliest such
    bound, from reads that found audio just arrived, is the estimate. A backlog read late only gives a later bound.
    After a read found nothing, the next one starts afresh (audio the SDK dropped from a very long backlog); until then
    the samples already counted keep their times (a capped turn's speech flushed while Reachy answers, 0.18.4).
    """

    def __init__(self):
        self.count, self.zero, self._fresh = 0, None, False

    def reset(self) -> None:
        self.count, self.zero, self._fresh = 0, None, False

    def idle(self) -> None:
        self._fresh = True

    def add(self, count: int, read_at: float) -> None:
        """Count `count` new samples read at `read_at`."""
        self.count += count
        zero = read_at - self.count / SAMPLE_RATE
        self.zero = zero if self.zero is None or self._fresh else min(self.zero, zero)
        self._fresh = False

    def at(self, index: int) -> float:
        return self.zero + index / SAMPLE_RATE


def lower_thread_priority(nice: int = VOICE_NICE) -> bool:
    """Lower the calling thread's CPU priority; threads it starts afterwards inherit it.

    Linux keeps the nice value per thread, so this leaves the camera stream's threads alone. Elsewhere, or when
    the system refuses, it does nothing.
    """
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)
        return True
    except (AttributeError, OSError):
        return False


def to_mono_16k(samples, rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1) if samples.shape[1] <= 8 else samples.mean(axis=0)
    if rate == SAMPLE_RATE:
        return samples
    if rate % SAMPLE_RATE == 0:
        factor = rate // SAMPLE_RATE   # 48 kHz: average each 3 samples (low-pass, then decimate)
        usable = len(samples) // factor * factor
        return samples[:usable].reshape(-1, factor).mean(axis=1)
    return resample(samples, rate, SAMPLE_RATE)


def make_vad(models_dir: Path):
    """silero VAD (sherpa_onnx) with the listener's settings. The live chat's voice detector (live.SpeechStart) is
    built here too, so both hear speech begin and end alike."""
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(models_dir / VAD_MODEL)
    config.silero_vad.min_silence_duration = MIN_SILENCE_SECONDS
    config.silero_vad.min_speech_duration = MIN_SPEECH_SECONDS
    config.silero_vad.max_speech_duration = 8.0
    config.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)


def _speech_models(models_dir: Path, language: str):
    from medcare_reachy.bridge.stt import load_recognizer

    return make_vad(models_dir), load_recognizer(models_dir, language)


class DoneListener:
    """Background thread pulling the robot's microphone.

    "done" mode: `heard_since()` reports a "finished" phrase, `heard_pause()` when the patient last stopped speaking
    (for Reachy's 「嗯」, `note_ack()`). "chat" mode: `take_utterance()` returns what the
    patient said once its last segment is decoded and they haven't started speaking again; segments that only repeat
    what Reachy just said (`note_spoken()`) are dropped as its own voice, and so is its acknowledgement heard right
    after it said it (`note_ack()`, `note_filler()`). "meal" mode: `answer_heard()` says what the first utterance
    answered to the meal question once it is decoded (the question heard back, `note_spoken()`, is no utterance),
    `answer_begun()` whether the patient began to speak, `listening_since()` when listening began.

    `think_aloud()`, when given, says Reachy's thinking phrase without waiting for it and returns its length in
    seconds (None when none was said). It is called, in a thread of its own (`spawn`), THINK_AFTER_SECONDS after a
    turn that Reachy acknowledged with its 「嗯」 is handed over, unless the patient has started speaking again by then
    or Reachy is already answering.

    `accept_segment(began, ended, mode)`, when set, says whether a segment the voice detector has just cut is the
    patient's (times on `clock`); a False drops it before anything else (0.18.4). The slot session sets it (its own
    `_accept_segment`); without it every segment is kept, as before.
    """

    def __init__(self, robot, language: str = "zh-TW", models_dir: Path = STT_DIR, *, clock=time.monotonic,
                 load=_speech_models, think_aloud=None, spawn=_in_thread, on_segment=None, accept_segment=None):
        self.robot, self.language, self.models_dir = robot, language, Path(models_dir)
        self.clock, self._load = clock, load
        self.think_aloud, self._spawn = think_aloud, spawn
        # Each decoded speech segment, as (samples, began, ended, text), on this thread: the multimodal emotion
        # engine scores the voice and the words from it. It never raises into the listener.
        self.on_segment = on_segment
        # (began, ended, mode) -> whether that segment is the patient's, asked on this thread right after the voice
        # detector cut it: the slot session's gate (the patient seen near it); None keeps every segment.
        self.accept_segment = accept_segment
        # "done": (segment, language) -> its text from the server, or None (then the robot's recogniser): `server_stt`,
        # set by the bridge once its server client is up (service.default_bridge) and cleared before that closes.
        self.cloud_stt = None
        self.recognizer = None   # stt.Recognizer once the models are loaded
        # The wake call's idle ear (bridge/wake.py WakeEar, robot app 0.18.6), or None: while no slot has the listener
        # on, nothing holds it and no live chat or family call has the microphone, each chunk read goes to it (16 kHz
        # mono) when it wants audio, instead of being thrown away. This thread stays the microphone's one reader.
        self.idle_ear = None
        self.idle_touch = None  # local rubbing detector; shares this thread's microphone chunks
        self._idle_pending = np.zeros(0, dtype=np.float32)
        self._ear_failed = False      # the ear raised once (logged once)
        missing = [name for name in STT_FILES if not (self.models_dir / name).is_file()]
        self.available = not missing
        if missing:
            log.warning("listening for 'I finished' is off: missing %s in %s", ", ".join(missing), self.models_dir)
        self._lock = threading.Lock()
        self._read_done = threading.Condition(self._lock)   # notified when a microphone read ends (suspend)
        self._suspended = False       # a live chat (live.py) reads the microphone: this thread leaves it alone
        self._wake_audio = None       # short handover buffer, only while a wake request awaits its chat
        self._wake_audio_seconds = 0.0
        self._reading = False         # this thread is inside robot.get_audio()
        self._active = False
        self._active_since = float("-inf")   # when listening was last turned on, or its mode changed
        self._holds = 0
        self._released_at = float("-inf")   # when the robot last stopped speaking (listening resumes after a tail)
        self._heard: tuple[float, str] | None = None
        self._watch_words: str | None = None
        self._refusals: list[float] = []
        self._answer: tuple[str | None, str] | None = None   # (what ANSWERS makes of the first utterance, its source)
        self._mode = "done"
        self._segments: list[_Heard] = []
        self._decoding = False        # a segment is being decoded, or the audio that came meanwhile isn't checked yet
        self._speech = False          # the VAD hears speech that hasn't ended yet
        self._speech_began = float("-inf")   # about when it began
        self._spoken = ""             # what Reachy said last (chat echo guard)
        self._echo_dropped = 0
        self._unseen_dropped = 0      # segments accept_segment refused since the last hand-over
        # chat: the last turn was handed over by MAX_TURN_WAIT_SECONDS while the patient was still speaking, so what
        # they say until Reachy begins to answer it is the next turn's (the carry window): inf until that answer's
        # hold(), then when that hold began; None otherwise
        self._carry: float | None = None
        self._pause: float | None = None   # chat: when the patient stopped, for words not yet handed over
        self._ack: tuple[float, float] | None = None   # chat: (when Reachy said 「嗯」, the pause it answered)
        # chat: speech starting in here may be Reachy's 「嗯」 or thinking phrase heard back
        self._ack_echo = (float("-inf"), float("-inf"))
        self._think_at: float | None = None   # chat: when the thinking phrase is due (think_aloud)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def stt_status(self) -> dict | None:
        """The settings page: which model turns speech into text on the robot, and why it is not SenseVoice; None
        before one is loaded."""
        return None if self.recognizer is None else self.recognizer.status()

    # ── control (called from the slot session) ──
    def start(self) -> None:
        if self.available and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="medcare-voice", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)
            self._thread = None

    def set_active(self, active: bool, mode: str = "done") -> None:
        if mode not in MODES:
            raise ValueError(f"unknown listening mode {mode}")
        with self._lock:
            if (active and not self._active) or mode != self._mode:
                self._active_since = self.clock()
                self._heard = self._answer = None
                self._watch_words = None
                self._refusals = []
                self._segments = []
                self._echo_dropped = self._unseen_dropped = 0
                self._pause = self._ack = self._carry = None
            if not active or mode != self._mode:
                self._think_at = None
            self._mode = mode
            self._active = bool(active) and self.available

    def begin_wake_audio(self) -> None:
        """Keep the sole reader's chunks after the name upload, through confirmation and task leasing. The live
        reader takes them only after suspend has joined an in-flight read. Keep at most the newest twelve seconds:
        a delayed or abandoned wake must not retain microphone audio indefinitely."""
        with self._lock:
            self._wake_audio = []
            self._wake_audio_seconds = 0.0

    def take_wake_audio(self) -> list:
        """Transfer ownership once (or discard on refusal/expiry). Nothing is stored on disk."""
        with self._lock:
            audio, self._wake_audio = self._wake_audio, None
            self._wake_audio_seconds = 0.0
            return audio or []

    def suspend(self) -> None:
        """Stop reading the microphone until resume(): a live chat (live.py) is its one reader meanwhile (two readers
        would each get part of its sound). Returns once this thread is not inside get_audio() any more, after at most
        SUSPEND_WAIT_SECONDS. Speech half heard is forgotten, as when muted, and no thinking phrase is said."""
        with self._lock:
            self._suspended = True
            self._think_at = self._carry = None
            if not self._read_done.wait_for(lambda: not self._reading, SUSPEND_WAIT_SECONDS):
                log.warning("the listener's microphone read did not end within %.1f s", SUSPEND_WAIT_SECONDS)

    def resume(self) -> None:
        """The live chat is over: read the microphone again. Listening still follows set_active(), from the same tail
        as after Reachy speaks (the chat's last sound may still be echoing)."""
        with self._lock:
            self._suspended = False
            self._released_at = self.clock()

    @property
    def suspended(self) -> bool:
        """A live chat or a family call has the microphone (suspend() .. resume())."""
        with self._lock:
            return self._suspended

    def _idle(self) -> bool:
        """Worker: no slot has listening on, nothing holds it and the microphone is this thread's: a chunk read now is
        nobody's words (the wake call's ear may hear it)."""
        with self._lock:
            return not self._active and not self._suspended and self._holds == 0

    def hold(self) -> None:
        with self._lock:
            self._holds += 1
            if self._carry == float("inf"):
                self._carry = self.clock()   # Reachy begins to answer a capped turn: the carry window's audio ends

    def release(self) -> None:
        with self._lock:
            self._holds = max(0, self._holds - 1)
            self._released_at = self.clock()

    def heard_since(self, since: float) -> str | None:
        with self._lock:
            heard = self._heard
        return heard[1] if heard and heard[0] >= since else None

    def answer_heard(self) -> tuple[str | None, str] | None:
        """After a question (ANSWERS): the first utterance since listening began, once decoded: (what the mode's reader
        makes of its text, "cloud" or "local"); a transcription that failed altogether is (None, "local"). None before
        that, and in another mode."""
        with self._lock:
            return self._answer if self._mode in ANSWERS else None

    def take_watch_words(self) -> str | None:
        """The newest non-claim words heard during this watch, handed over once."""
        with self._lock:
            words, self._watch_words = self._watch_words, None
            return words

    def take_refusal(self, since: float) -> bool:
        """Consume one refusal from this watch, once only. Separate utterances still count when decoded between
        ticks; a new watch or listening mode forgets the old ones, so they cannot refuse the next dose."""
        with self._lock:
            self._refusals = [heard for heard in self._refusals if heard >= since]
            if not self._refusals:
                return False
            self._refusals.pop(0)
            return True

    def listening_since(self) -> float | None:
        """After a question: when listening for the answer began, or will begin: the later of set_active() and the end of the
        tail after Reachy last spoke (the question). None in another mode, and while not listening (inactive, Reachy
        speaking, a live chat's microphone)."""
        with self._lock:
            if self._mode not in ANSWERS or not self._active or self._suspended or self._holds:
                return None
            return max(self._active_since, self._released_at + MUTE_TAILS[self._mode])

    def answer_begun(self) -> bool:
        """After a question: the patient has begun to speak since listening began (the voice detector hears speech, or
        holds or decodes what they said, or it is decoded)."""
        with self._lock:
            return self._mode in ANSWERS and (self._speech or self._decoding or self._answer is not None)

    def note_spoken(self, text: str | None) -> None:
        """What Reachy is saying: chat, the answers to a question and (4 Dec 2026) done-mode refusals drop these words heard back through
        the microphone. Finished claims still use the longer mute tail, since their prompt invites those words."""
        with self._lock:
            self._spoken = _plain(text)

    def heard_pause(self) -> float | None:
        """Chat: when the patient stopped speaking, known as soon as the VAD releases their words (before they are
        decoded; only once decoded when they may be Reachy's 「嗯」 heard back) and until they are handed over. With
        several segments it stays the first one's: one utterance, one pause. None when nothing is waiting, also once
        all that was waiting decoded to nothing (a cough) or to Reachy's own voice.

        "done" (a dose is watched): when the patient last stopped speaking, from the moment the VAD releases their
        words, each utterance replacing the last; never for speech that began while Reachy's 「嗯」 could be echoing.
        None while Reachy speaks (held) and for words that ended before it last stopped speaking."""
        with self._lock:
            if self._mode == "done" and self._pause is not None and (self._holds or self._pause < self._released_at):
                return None
            return self._pause

    def hears_speech(self) -> bool:
        """Chat: the VAD hears someone speaking right now."""
        with self._lock:
            return self._speech

    def note_ack(self, seconds: float) -> None:
        """Chat, and "done" while a dose is watched: Reachy has just handed the speaker its 「嗯」, `seconds` long, the
        moment the patient paused. In "done" speech starting while its echo could come back gets no 「嗯」 of its own
        (heard_pause); its words still count for "I finished".

        Unlike hold(), this mutes nothing: the segment being decoded is kept, and so is every word the patient says
        under or after the 「嗯」 (silencing that audio by time once cut 「活了」 from 「我不想…活了」). Instead, speech
        that starts while its echo could still come back is checked by its words: the 「嗯」 it starts with is cut off,
        and speech that was nothing else is dropped (`_patients_words`, `without_filler`). Such speech is reported as
        a pause only once it is decoded, so Reachy never answers its own voice.
        """
        with self._lock:
            now = self.clock()
            self._ack_echo = (now, now + seconds + MUTE_TAIL_SECONDS + ACK_ECHO_SECONDS)
            if self._pause is not None and self._ack is None:
                self._ack = (now, self._pause)

    def note_filler(self, seconds: float) -> None:
        """Chat: Reachy has just handed the speaker its thinking phrase, `seconds` long, after the turn it answers was
        handed over. Like the 「嗯」's (note_ack), its echo is recognised by its words, never by muting: speech starting
        while it could come back loses the phrase it starts with, nothing else. The 「嗯」's window, when still open,
        is extended rather than replaced."""
        with self._lock:
            now = self.clock()
            start, end = self._ack_echo
            self._ack_echo = (start if end > now else now,
                              max(end, now + seconds + MUTE_TAIL_SECONDS + ACK_ECHO_SECONDS))

    def _maybe_think(self) -> None:
        """Worker: say the thinking phrase once it is due (`_think_at`), unless the patient is speaking again or has
        said more meanwhile: Reachy doesn't talk over them, and their words get their own 「嗯」. Speech that may be
        Reachy's own 「嗯」 heard back (begun inside its echo window, or still being decoded) is waited for."""
        with self._lock:
            now, due = self.clock(), self._think_at
            if due is None or now < due:
                return
            if self._decoding or (self._speech and self._in_ack_echo(self._speech_began)):
                if now < due + THINK_WAIT_SECONDS:
                    return   # its words decide: dropped as Reachy's echo, or the patient's (_segments)
            self._think_at = None
            if self._speech or self._decoding or self._segments:
                return
        self._spawn(self._think_aloud)   # play_clip may wait for the 「嗯」 to end: never hold up listening

    def _think_aloud(self) -> None:
        try:
            seconds = self.think_aloud()
        except Exception:   # a courtesy: never worth more than a log line
            log.exception("the check-in's thinking phrase failed")
            return
        if seconds:
            self.note_filler(seconds)

    def take_utterance(self) -> str | None:
        heard = self.take_utterance_with_metrics()
        return heard[0] if heard else None

    def take_utterance_with_metrics(self) -> tuple[str, dict] | None:
        """Chat mode: everything said since the last call, and how long each stage took (milliseconds).

        Handed over as soon as the last segment is decoded, unless the VAD hears the patient speaking again: then
        that segment is waited for and joined to the rest. A segment the VAD has already cut is always waited for,
        however long its decode takes (Whisper Base: 13-42 s a segment on the Pi), so words split by a pause stay one turn
        for the server's keyword screen (「我不想…活了」). Only speech the VAD still hears is waited for at most
        MAX_TURN_WAIT_SECONDS from when the first waiting segment ended (or Reachy stopped speaking, if later): then
        what is decoded goes, `capped` is true in its metrics, and what the patient says until Reachy begins to answer
        it is the next turn (the carry window, `_carry`): the speech going on at the cap, also when its decode ends
        while Reachy answers, when the VAD has not cut it yet as Reachy begins, or when it still waits unread in the
        microphone then (hold() would drop all of these otherwise). What is said while Reachy speaks stays muted.
        unseen_dropped counts the segments the session's gate (accept_segment) dropped since the last hand-over.

        handover_ms runs from the end of the patient's speech to this call. Words said while Reachy was still
        answering (the server thinking, then Reachy speaking) can't be taken before it has finished speaking, so
        for those it runs from then instead: waiting behind Reachy's reply is not hand-over time.
        When Reachy acknowledged the pause, ack_ms runs from the end of the patient's speech to the 「嗯」 being
        handed to the speaker, and ack_resumed says whether the patient went on speaking after it within this turn.
        Like every time here, the end of speech is when the app received it: the SDK delays the microphone by
        ~0.17 s and the speaker by as much again, so the patient hears the 「嗯」 about 0.35 s later than ack_ms.
        echo_dropped counts each segment Reachy's own voice was taken out of (a reply's tail, a 「嗯」 or a thinking
        phrase).

        A turn Reachy acknowledged with its 「嗯」 is followed by its thinking phrase (`think_aloud`,
        THINK_AFTER_SECONDS later): the patient's words are in, Reachy works on its reply.
        """
        with self._lock:
            if not self._segments or self._decoding:
                return None
            now, released_at = self.clock(), self._released_at
            capped = self._speech
            if capped and now - max(self._segments[0].ended, released_at) < MAX_TURN_WAIT_SECONDS:
                return None
            self._carry = float("inf") if capped else None
            segments, self._segments = self._segments, []
            echoes, self._echo_dropped = self._echo_dropped, 0
            unseen, self._unseen_dropped = self._unseen_dropped, 0
            ack, self._ack, self._pause = self._ack, None, None
            if ack is not None and self.think_aloud is not None:
                self._think_at = now + THINK_AFTER_SECONDS
        text = " ".join(segment.text for segment in segments).strip()
        if not text:
            return None
        last = segments[-1]
        metrics = {
            "speech_ms": _ms(sum(segment.speech for segment in segments)),
            "segments": len(segments),
            "vad_release_ms": _ms(last.released - last.ended),
            "stt_ms": _ms(sum(segment.decode for segment in segments)),
            "stt_last_ms": _ms(last.decode),
            "handover_ms": _ms(now - max(last.ended, released_at)),
            "echo_dropped": echoes,
            "unseen_dropped": unseen,
            "listen_mode": "chat",
        }
        if capped:
            metrics["capped"] = True
        if ack is not None:
            acked, pause = ack
            metrics["ack_ms"] = _ms(acked - pause)
            metrics["ack_resumed"] = any(segment.ended - segment.speech > acked for segment in segments)
        return text, metrics

    # ── worker ──
    def _listening(self) -> bool:
        with self._lock:
            # The tail follows the current mode: the "say when done" prompt is released before watching starts.
            tail = MUTE_TAILS[self._mode]
            return (self._active and not self._suspended and self._holds == 0
                    and self.clock() >= self._released_at + tail)

    def _carry_until(self) -> float | None:
        """Worker, while muted: when Reachy began to answer a turn MAX_TURN_WAIT_SECONDS handed over mid-speech, if
        that carry window's audio is not all in yet (Reachy speaking, or the tail after it; the chat still on and the
        microphone this thread's). None otherwise: what the VAD holds is forgotten, as before 0.18.4."""
        with self._lock:
            carry = self._carry
            if (carry is None or carry == float("inf") or self._mode != "chat" or not self._active
                    or self._suspended):
                return None
            return carry

    def _read(self) -> tuple[np.ndarray, int] | None:
        """Worker: the microphone's next chunk, or None while suspended, without touching the microphone."""
        with self._lock:
            if self._suspended:
                return None
            self._reading = True
        chunk = None
        try:
            chunk = self.robot.get_audio()
            return chunk
        finally:
            with self._lock:
                if chunk is not None and self._wake_audio is not None and len(chunk[0]):
                    self._wake_audio.append((chunk[0].copy(), chunk[1]))
                    self._wake_audio_seconds += len(chunk[0]) / chunk[1]
                    while self._wake_audio_seconds - WAKE_AUDIO_MAX_SECONDS > 1e-9:
                        samples, rate = self._wake_audio[0]
                        excess = self._wake_audio_seconds - WAKE_AUDIO_MAX_SECONDS
                        # Fractional chunk durations can accumulate roundoff; do not drop an extra sample for it.
                        dropped = min(len(samples), math.ceil(excess * rate - 1e-6))
                        if dropped == len(samples):
                            self._wake_audio.pop(0)
                        else:
                            # Copy the retained tail: a view would keep the discarded audio's allocation alive.
                            self._wake_audio[0] = (samples[dropped:].copy(), rate)
                        self._wake_audio_seconds -= dropped / rate
                self._reading = False
                self._read_done.notify_all()

    def _run(self) -> None:
        lower_thread_priority()   # before loading: model worker threads inherit the lower priority
        try:
            vad, transcribe = self._load(self.models_dir, self.language)
            self.recognizer = transcribe
        except Exception:
            log.exception("speech models failed to load; listening for 'I finished' is off")
            self.available = False
            return
        pending = np.zeros(0, dtype=np.float32)
        dirty = False
        idle_vad = False
        fed = 0   # samples fed to the VAD since its last reset: what its segments' start counts in
        mic = _MicClock()   # when each of those samples was heard
        meal_began = None   # sample index of meal speech onset; audio duration, never time spent decoding
        while not self._stop.is_set():
            chunk = self._read()
            if not self._listening():
                meal_began = None
                carry_until = self._carry_until() if dirty else None
                if carry_until is not None:
                    # Reachy answers a turn MAX_TURN_WAIT_SECONDS handed over mid-speech: what the patient said
                    # before it began (not cut by the VAD yet, or still waiting unread in the microphone) is the
                    # next turn's. Only audio heard before then is fed; the speech going on then ends there.
                    with self._lock:
                        self._decoding, self._speech, self._think_at = True, False, None   # no hand-over before it
                    if chunk is not None:
                        fed_at = self.clock()
                        samples = to_mono_16k(*chunk)
                        first = mic.count
                        mic.add(len(samples), fed_at)
                        before = int(np.clip(np.ceil((carry_until - mic.at(first)) * SAMPLE_RATE), 0, len(samples)))
                        pending = np.concatenate([pending, samples[:before]])
                        while len(pending) >= VAD_WINDOW:
                            vad.accept_waveform(pending[:VAD_WINDOW])
                            pending = pending[VAD_WINDOW:]
                            fed += VAD_WINDOW
                        if before == len(samples):
                            continue   # all of it heard before Reachy began to answer: read on
                    vad.flush()
                    self._decode_cut(vad, mic, self.clock(), transcribe)
                    with self._lock:
                        self._carry = None   # the window's words are in: Reachy's own voice is never fed
                if dirty:   # forget half-heard speech from before a pause or from our own prompt
                    vad.reset()
                    pending, dirty, fed = np.zeros(0, dtype=np.float32), False, 0
                    mic.reset()
                with self._lock:
                    self._decoding = self._speech = False
                    self._think_at = None   # Reachy is speaking: its answer is here, no phrase is due any more
                if chunk is None:
                    time.sleep(IDLE_SLEEP)
                else:
                    self._to_idle_ear(chunk, vad)
                    idle_vad = self.idle_touch is not None
                continue
            if idle_vad:
                vad.reset()
                self._idle_pending = np.zeros(0, dtype=np.float32)
                idle_vad = False
            if chunk is None:
                mic.idle()
                with self._lock:
                    self._decoding = False   # nothing came in while the last segment was decoded
                self._maybe_think()
                time.sleep(IDLE_SLEEP)
                continue
            fed_at = self.clock()   # the newest sample of this chunk was heard about now (earlier, if backlogged)
            samples = to_mono_16k(*chunk)
            mic.add(len(samples), fed_at)
            pending = np.concatenate([pending, samples])
            dirty = True
            while len(pending) >= VAD_WINDOW:
                vad.accept_waveform(pending[:VAD_WINDOW])
                pending = pending[VAD_WINDOW:]
                fed += VAD_WINDOW
                with self._lock:
                    question = self._mode in ANSWERS
                if question:
                    speech = bool(vad.is_speech_detected())
                    if speech and meal_began is None:
                        meal_began = fed - round(MIN_SPEECH_SECONDS * SAMPLE_RATE)
                    if not speech:
                        meal_began = None
                    elif fed - meal_began >= round(MEAL_SEGMENT_SECONDS * SAMPLE_RATE):
                        vad.flush()   # release the current segment, as for a capped chat turn's carry window
                        meal_began, speech = None, False
                    with self._lock:
                        self._speech, self._decoding = speech, not vad.empty()
                    # Decode at the cut even when this microphone chunk contains a long backlog.
                    self._decode_cut(vad, mic, fed_at, transcribe)
                else:
                    meal_began = None
            with self._lock:
                # Sampled after every chunk, including the audio that came in while the last segment was decoded:
                # chat hands over only once that is checked and the patient hasn't started speaking again.
                speech = bool(vad.is_speech_detected())
                if speech and not self._speech:   # the VAD needs MIN_SPEECH_SECONDS of it to say so
                    self._speech_began = mic.at(fed) - MIN_SPEECH_SECONDS
                self._speech = speech
                self._decoding = not vad.empty()
                if self._carry is not None and self._carry < self._released_at:
                    self._carry = None   # Reachy has answered the capped turn and the listener hears again
            self._decode_cut(vad, mic, fed_at, transcribe)
            self._maybe_think()

    def _to_idle_ear(self, chunk, vad=None) -> None:
        """Worker, not listening: the chunk to the wake call's ear (16 kHz mono, queued for its own thread, never
        waited for) while it wants audio and the robot is idle; otherwise it is dropped, as before 0.18.6. A failing
        ear never stops the listener."""
        ear = self.idle_ear
        if not self._idle():
            return
        try:
            samples = to_mono_16k(*chunk)
            touch = getattr(self, "idle_touch", None)
            if touch is not None:
                try:
                    # Reuse the already-loaded listener VAD while idle. Its segments are discarded locally:
                    # nobody asked for a transcription, but fricatives must not masquerade as petting.
                    speech = True   # without a working speech detector, fail quiet for touch only
                    if vad is not None:
                        self._idle_pending = np.concatenate((self._idle_pending, samples))
                        while len(self._idle_pending) >= VAD_WINDOW:
                            vad.accept_waveform(self._idle_pending[:VAD_WINDOW])
                            self._idle_pending = self._idle_pending[VAD_WINDOW:]
                        speech = bool(vad.is_speech_detected())
                        while not vad.empty():
                            vad.pop()
                        with self._lock:
                            self._speech = speech
                    touch.feed(samples, speech=speech)
                except Exception:
                    log.exception("[PET] rubbing detector failed; wake listening continues")
            if ear is not None and ear.wants_audio():
                ear.feed(samples)
        except Exception:
            if not self._ear_failed:   # once: a broken ear would otherwise log 50 lines a second
                self._ear_failed = True
                log.exception("the wake call's ear failed; its chunks are dropped")

    def _decode_cut(self, vad, mic: _MicClock, fed_at: float, transcribe) -> None:
        """Worker: every segment the VAD has cut, through the session's gate (_accepts), then decoded and kept for the
        current mode. `fed_at` is when the audio that released them was read. A segment whose decode ends while the
        listener is muted (Reachy speaking, or the tail after it) is dropped, unless it is in a capped turn's carry
        window (`_carry`): heard before Reachy began to answer that turn, it is the next turn's."""
        while not vad.empty():
            front = vad.front
            segment = np.asarray(front.samples, dtype=np.float32)
            start = getattr(front, "start", None)
            vad.pop()
            speech = len(segment) / SAMPLE_RATE
            ended = fed_at if start is None else mic.at(start + len(segment))
            began = ended - speech
            with self._lock:
                mode = self._mode
            if not self._accepts(began, ended, mode, speech):
                continue   # nobody the session takes for the patient: no 「嗯」, no speech-to-text, no emotion
            with self._lock:
                # The session can answer the pause while this is decoded; not when it may be Reachy's own
                # 「嗯」 or thinking phrase heard back, though, or Reachy would answer itself (its words decide,
                # below, in chat; in "done" such speech gets no 「嗯」 at all). In "done" each utterance replaces
                # the last: nothing is handed over there, and the session answers each one once.
                if (self._mode == "done" or self._pause is None) and not self._in_ack_echo(began):
                    self._pause = ended
                mode = self._mode
            decode_from = self.clock()
            try:
                text, source = self._transcribe(segment, transcribe, mode)
            except Exception as error:
                # Every mode heard a segment but has no text; keep listening after a decoder failure.
                log.warning("transcription failed (mode=%s, error=%s)", mode, type(error).__name__)
                text, source = None, "local"
            decode = self.clock() - decode_from
            if self.on_segment is not None and self._listening():
                try:
                    self.on_segment(segment, began, ended, text)
                except Exception:
                    log.exception("segment listener failed")
            if not self._listening():
                with self._lock:
                    # In a capped turn's carry window: heard before Reachy began to answer it (the audio was read
                    # while listening, or fed by the window's flush), so the next turn's, though Reachy answers now.
                    carried = (mode == "chat" == self._mode and self._carry is not None and self._active
                               and not self._suspended)
                    if not carried and not self._segments:
                        self._pause = self._ack = None   # muted meanwhile: these words are dropped
                if not carried:
                    if mode == "done":
                        self._log_done(speech, source, decode, "dropped while muted")
                    continue
            with self._lock:
                echo = self._is_echo((text or "").strip(), began)
            if text and not echo:
                subtitles.show(self.robot, yours=text.strip())
            with self._lock:
                if self._mode == "chat":
                    text = self._patients_words((text or "").strip(), began)
                    if text:
                        if self._pause is None:
                            self._pause = ended
                        heard = _Heard(text, speech, ended, fed_at, decode)
                        self._segments = (self._segments + [heard])[-MAX_QUEUED_SEGMENTS:]
                    elif not self._segments:   # nothing left to hand over: that pause led nowhere
                        self._pause = self._ack = None
                elif mode in ANSWERS or self._mode in ANSWERS:
                    # a question's answer: the first utterance heard in this mode, kept as what it says, unless it
                    # answers nothing, or speaks to "you", and only repeats the question (Reachy's voice heard back)
                    if mode == self._mode and self._answer is None:
                        answer = ANSWERS[mode](text)
                        if (answer is None or re.search(r"[您你]|\byou", text, re.I)) \
                                and self._is_echo((text or "").strip(), began):
                            self._echo_dropped += 1
                        else:
                            if answer == "taken" and began < self._released_at + MUTE_TAILS[mode] + CUT_YES_SECONDS:
                                answer = None
                            self._answer = (answer, "cloud" if source == "cloud" else "local")
                elif refusal_phrase(text):
                    # A refusal must be checked before done_phrase: 不吃了 contains the finished word 吃了.
                    # The new encouragement uses note_spoken for its kept clip and its fallback alike.
                    if self._is_echo((text or "").strip(), began):
                        self._echo_dropped += 1
                    else:
                        self._refusals = (self._refusals + [self.clock()])[-MAX_QUEUED_SEGMENTS:]
                elif (word := done_phrase(text)) is not None:
                    self._heard = (self.clock(), word)
                    self._watch_words = None
                elif mode == self._mode == "done" and not _another_time(text):
                    words = without_filler(self._patients_words((text or "").strip(), began)).strip()
                    if any(char.isalpha() for char in words):
                        self._watch_words = words
                done = self._mode == "done" and mode not in ANSWERS
            if done:
                self._log_done(speech, source, decode, done_decision(text))

    def _transcribe(self, segment: np.ndarray, transcribe, mode: str) -> tuple[str, str]:
        """Worker: a segment's text and who wrote it ("cloud", "local", or "local after cloud (<ms> ms)": the time the
        failed cloud attempt took, so the log shows how much of a slow decision it was). In every mode but "chat" the
        server's speech-to-text first (`cloud_stt`), and the robot's recogniser only when that is not set or failed;
        "chat" is always the robot's."""
        cloud = self.cloud_stt
        if mode != "chat" and cloud is not None:
            asked = self.clock()
            try:
                text = cloud(segment, self.language)
            except Exception as error:   # server_stt answers None for failures; anything else is one more of them
                log.debug("the server's speech-to-text failed (%s); the robot decodes", type(error).__name__)
                text = None
            if isinstance(text, str):
                return text, "cloud"
            source = f"local after cloud ({_ms(self.clock() - asked)} ms)"
            return transcribe(segment), source
        return transcribe(segment), "local"

    def _accepts(self, began: float, ended: float, mode: str, speech: float) -> bool:
        """Worker: whether the session takes the segment just cut for the patient's words (`accept_segment`; none set:
        every segment is). A refused one gets one INFO line, its length and the mode (never words), and counts in the
        next chat turn's unseen_dropped. A gate that fails keeps the segment, except a dose's answer, and logs why."""
        accept = self.accept_segment
        if accept is None:
            return True
        try:
            if accept(began, ended, mode):
                return True
        except Exception:
            log.exception("the listener's segment gate failed; the segment is %s", "dropped" if mode == "dose" else "kept")
            return mode != "dose"   # an answer that records a dose needs to be the patient's
        log.info("listener: %.1f s dropped in %s mode: the patient was not seen near it", speech, mode)
        with self._lock:
            self._unseen_dropped += 1
        return False

    @staticmethod
    def _log_done(speech: float, source: str, decode: float, decision: str) -> None:
        """The one line per "done" segment: its length, who wrote its text, how long that took, what it decided."""
        log.info("done listener: %.1f s, %s, %d ms, %s", speech, source, _ms(decode), decision)

    def _in_ack_echo(self, began: float) -> bool:
        """Chat (under the lock): speech starting at `began` may begin with Reachy's own 「嗯」 or thinking phrase
        heard back."""
        return self._ack_echo[0] <= began < self._ack_echo[1]

    def _patients_words(self, text: str, began: float) -> str:
        """Chat (under the lock): a transcript without Reachy's own voice heard back; echo_dropped counts each
        time some was taken out. Right after Reachy's 「嗯」 or thinking phrase, a 嗯 or thinking phrase the speech
        starts with is taken for its echo (a 嗯 of the patient's own says nothing either); outside that window
        nothing is."""
        if text and self._is_echo(text, began):
            words = ""
        elif text and self._in_ack_echo(began):
            words = without_filler(text)
        else:
            words = text
        if words != text:
            self._echo_dropped += 1
        return words

    def _is_echo(self, text: str, began: float) -> bool:
        """Chat, meal and done-mode refusals: words repeating Reachy's last line are its speaker heard back.

        An echo is the tail of Reachy's own speech, so it starts before listening resumes or right after (`began`:
        when the segment's speech started); the patient repeating Reachy's words later on is kept.
        """
        heard, spoken = _plain(text), self._spoken
        if self._mode != "chat":   # the server's copy is Traditional, STT may write Simplified
            heard, spoken = heard.translate(_MEAL_FOLD), spoken.translate(_MEAL_FOLD)
        if len(heard) < ECHO_MIN_CHARS or not spoken:
            return False
        if began >= self._released_at + MUTE_TAIL_SECONDS + ECHO_WINDOW:
            return False
        return heard in spoken or difflib.SequenceMatcher(None, heard, spoken).ratio() >= ECHO_RATIO
