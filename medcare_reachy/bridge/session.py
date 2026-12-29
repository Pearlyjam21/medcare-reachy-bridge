"""Pure slot state machine (spec 01 §7).

`SlotSession.tick()` is called a few times per second by the runner. It never blocks on
hardware directly: robot and clip calls go through `run_blocking` (inline in tests,
`asyncio.to_thread` in the runner). The frame pipeline (`stream`) posts frames to whatever
monitor session is attached and exposes the latest `public()` state it got back.

While a dose is watched, and only while the task says the patient's microphone consent is
current, `voice` listens for the patient saying they have finished. Saying so is a claim, not
evidence: if the camera does not resolve the dose within DONE_GRACE, it goes to caregiver
confirmation as `patient_claim`. Reachy says 「嗯」 the moment the listener's voice detector closes what the patient
said (`ack` clip, before it is decoded) and 「謝謝您！」 (`thanks`) as soon as the claim is heard, once per prompt.

While a dose is watched, `mood` (multimodal emotion, optional) is told when the watching starts and ends and
what it saw and heard goes into the dose's confirmation evidence ("emotion").

In a check-in conversation Reachy says 「嗯」 the moment the patient pauses (`ack`) and moves
while it prepares and speaks its reply (`gestures`); either can be turned off in the settings.
From 0.18.2 it also makes a small idle movement now and then while it is awake and nobody talks to it (`idle`,
bridge/idle.py: a companion chat at rest, or the wait for family's answer), unless the idle moves switch or the
gestures switch is off. From 0.18.5 its head follows the patient's face in a chat, or a visitor's (`chat_follow`,
follow.ChatFollower; CHECKIN only, both chats, from a task of its own that reads the camera stream; never while a dose
is prompted or watched, the meal answer, the search or the wait for family), unless follow_face_chat is off.
Chat gaze is independent of the gestures switch; with gestures off it takes over the measured pose without centring.

Every observed result is advisory: the server decides whether anything is recorded. When the
patient's overdose protection refuses a dose (not due yet, too soon after the last one, the
day's maximum reached, or missed too long ago), Reachy says the server's one-sentence reason
once and moves on to the next dose. It files nothing more: after "I finished" or a camera
event, the server itself alerts family to a possible double dose.

When the task says `live` (spec 2026-10-12 F2), the check-in is a live chat instead (`bridge/live.py`):
the robot streams its microphone to the server's GPT-Live relay and plays the voice that comes back.
The speech listener is suspended meanwhile (the microphone has one reader), and when the server
falls back, today's chat goes on.

From 0.9.0 a check-in is a companion session, whichever chat runs (spec 2026-10-12 companion, section 4): the
camera stays on (the observe session, at COMPANION_CAPTURE_FPS), there is no time limit, and it ends on a goodbye, a
risk, a stop (also a withdrawn microphone consent), a medicine task falling due (medicine_due: MEDICINE_LINE, once the
patient's words have gone to the server, MEDICINE_WAIT_SECONDS at most) or the rest rule (no patient voice and nobody
seen for REST_AFTER_SECONDS: REST_LINE). A live companion chat whose camera stops working for CAMERA_LOST_SECONDS goes
on as today's chat. From 0.18.4, while the camera works, a voice is the patient's only within VOICE_SEEN_SECONDS of
a verified sighting: for the rest rule, and for the listener, which drops what it heard otherwise before any 「嗯」 or
speech-to-text. With no working camera (that fallback to today's chat included) every voice counts, as before.

From 0.17.0 (the quick fixes of 19 Oct 2026) a slot whose doses went to family (`_confirm`) waits for their LINE
answer after its last dose (AWAIT_FAMILY): awake, the camera on in an observe session, the head held, the server asked
every FAMILY_POLL_SECONDS for at most FAMILY_WAIT_SECONDS. "Not taken": Reachy says so and runs the intake again for
those doses (at most FAMILY_RETRY_LIMIT times each); "taken": it cheers; no answer: it asks the patient not to take
the medicine again. Then the check-in when it is allowed, else it rests. From 0.18.51 it does not wait when a live chat
follows and the server says family's answer in it (the task's family_answer, _answer_comes_in_chat).
A task resumed after a bridge restart (it arrives searching or in progress, or leased with a dose its own
request sent to family) skips the opening, and its
doses sent to family before the restart wait for their answer the same way instead of being called already taken.

The quick fixes 2 of the same day (CONTRACT2): when the patient is found and a dose still to prompt is taken after a
meal at lunch or dinner (the payload's after_meal), Reachy asks 「{name}，您有吃飯了嗎？」 once per task and prompts
MEAL_CHECK_PAUSE_SECONDS later, without waiting for an answer. A dose filed for family says what the camera made of
it (`intake_line`, its confidence as the percentage family see): ≤ 40% 「我沒辦法確認您有沒有吃藥，我請家人確認一下。」,
41-69% 「好，有看到了，我通知家人一下。」, ≥ 70% the cheer and 「太棒了！您把藥吃了，身體會越來越好的！」; a patient claim
with no camera event the first of these. A dose the camera recorded by itself keeps 「謝謝您！」.

The wake call (robot app 0.18.6, bridge/wake.py): a task with wake: true (reason checkin, no doses) is the server's
answer to 小慈's name heard while it was idle, with nobody in the camera's view. Reachy wakes as usual (restore_media,
then robot.wake(): motors on and the wake_up move; the user's decision) but says no greeting and does not search:
the status goes searching and in_progress at once (the only legal path) and the chat opens straight away, with the
companion camera session, without a sighting. The live chat's `ready` carries the wake_ack line 「我在，有什麼事嗎？」
(its kept copy is fetched at the wake, WAKE_ACK_FETCH_SECONDS), and GPT-Live's voice waits behind it (live.py). Until
the camera first verifies the patient in this chat, the server's first pause or not_seen, the wake call switch going
off (the heartbeat's wake_call false) or WAKE_WAIVER_SECONDS after the wake, whichever comes first (the server's own
end conditions, as far as the robot sees them, never later), a voice counts as the patient's without a sighting
(_seen_near: the rest rule and the listener's gate of 0.18.4). With nobody ever verified, WAKE_QUIET_SECONDS without
a voice or a sound of Reachy's own after the line is a false wake: REST_LINE, and the chat ends (patient_left). A wake
task that comes back already searching or in progress (the bridge restarted, or failed closed, mid-call) is dropped,
never answered late: aborted (wake_stale), and nothing moves. A visitor's chat (0.18.47, the task's `guest`: the server's
greeter spoke to somebody who is not the patient) is a wake chat whose waiver never ends, and WAKE_QUIET_SECONDS of
quiet end it also when the patient comes into view.

The quick fixes 3 (CONTRACT3): after the meal question Reachy listens for the answer (MEAL_ANSWER, instead of the
pause, whenever it may listen): up to MEAL_ANSWER_SECONDS for the patient to begin, then that one utterance, turned
into text by the server first and the robot's recogniser as the fallback (voice.py "meal" mode, voice.meal_answer). "Not eaten yet":
「{name}，這個藥要吃完飯後再吃喔。等您吃過飯，我再來陪您吃藥。」, nothing filed, only after-meal doses still to prompt keep their status
with the outcome meal_not_eaten. Other doses go on to the prompt; with none left, Reachy rests (WIND_DOWN without its
line, no check-in). Anything else: the prompt.
"""

import asyncio
import logging
import math
import os
import re
import tempfile
import time
import threading
from datetime import datetime, timezone
from pathlib import Path

from medcare_reachy.bridge.app_client import (
    AppUnreachable, BridgeError, BusyOtherClient, DoseRefused, NotAuthorised, RequestRejected, ServiceUnavailable,
    SessionLost)
from medcare_reachy.bridge import subtitles
from medcare_reachy.bridge.follow import chat_box, patient_box
from medcare_reachy.bridge.idle import IdleMoves
from medcare_reachy.bridge.watch_chat import WatchChat
from medcare_reachy.bridge.lines import LINE_IDS
from medcare_reachy.bridge.live_again import LiveAgain
from medcare_reachy.bridge.media import MEDICINE_SCAN_HOLD_SECONDS, read_wav
from medcare_reachy.bridge.speech_clip import SPEECH_CLIP_SECONDS, fetch_speech, is_speech_clip
from medcare_reachy.bridge.voice import VAD_MODEL

log = logging.getLogger(__name__)

RESOLVED = frozenset({"taken", "pending_confirmation", "skipped"})
SEARCH_TIMEOUT = 600.0          # check-in search; medicine has its own thirty-second limit
# A fresh, button-started check-in already greets the patient by name in the chat's opening. Give the camera
# a short chance to recognise them after waking before adding the generic invitation; when needed that invitation
# runs beside the search, and verification waits for its natural end before the chat speaks.
CHECKIN_SEEN_GRACE_SECONDS = 1.0
CHECKIN_GREET_WHEN_SEEN = False
MEDICINE_SEARCH_TIMEOUT = 30.0  # every medicine visit, including scheduled and guardian-retry searches
HANDOFF_SEE_SECONDS = 8.0     # 29 Nov 2026: the chat already has the patient in front of the robot
MEDICINE_CALL_SECONDS = 16.0
WATCH_TIMEOUT = 180.0           # 3 min without an event -> help clip
HELP_TIMEOUT = 180.0            # 3 more min -> leave the dose pending
# After "I finished": time for the camera to resolve the dose first. 8 s until 19 Oct 2026: on top of Whisper's ~12 s
# decode on the Pi the patient heard nothing for ~20 s and thought Reachy had not heard (it now says 「嗯」 and thanks).
DONE_GRACE = 3.0
MED_CLIP_FETCH_SECONDS = 20.0   # the server renders a medicine's spoken prompt in a few seconds; never wait longer
AWAY_TIMEOUT = 90.0             # patient out of sight this long while watched -> leave the dose pending
CHECKIN_SILENCE: float | None = None   # check-in: off (0.7.1): a companion stays while the patient is quiet;
                                       # seconds here end the chat that long after Reachy last spoke, unanswered
REST_AFTER_SECONDS = 180.0      # companion: no patient voice and nobody seen this long -> REST_LINE, then sleep
# A voice is the patient's only this close to a verified sighting (seen_at, or the stream's newer verified answer;
# robot app 0.18.4, the user's decision of 16 Nov 2026: the patient's face must be in view for sound to count as the
# patient). Sound with nobody in view (a TV, people talking nearby) keeps no companion awake (the rest rule's heard_at)
# and is no words of the patient's for the listener (DoneListener.accept_segment: no 「嗯」, no speech-to-text, in every
# mode). This needs a working camera: with none (no camera session, the stream's camera not "ok", the CAMERA_FAILED
# fallback to today's chat) who spoke is unknown and every voice counts, as before 0.18.4 (_seen_near). Saying 小慈's
# name out of view is the server's exception, in the live chat only and only while a GPT-Live stretch runs: a paused
# relay still needs the camera first (a verified sighting within the server's SEEN_RECENT_SECONDS, 15 s), so a named
# call from out of view while paused starts nothing.
VOICE_SEEN_SECONDS = 15.0
DOSE_SEEN_SECONDS = 5.0   # the same for the answer that records a dose (_accept_segment)
# The wake call (0.18.6, see the module docstring): a voice counts without a sighting until the camera first verifies
# the patient, the server pauses the chat or answers not_seen, the switch goes off, or this long after the wake (the
# server's live_session.WAKE_WAIVER_SECONDS, counted here from the task's arrival, so never later than the server's)
WAKE_WAIVER_SECONDS = 120.0
# ... and with nobody ever verified, this long without a voice and without Reachy's own sound after its wake_ack (or
# its last line) is a false wake (a TV, a sound-alike the server confirmed, a caller who has gone): REST_LINE, then
# sleep. The server pauses GPT-Live after the same 30 s of quiet (QUIET_PAUSE_SECONDS); a caller answers 「我在，有什麼
# 事嗎？」 within seconds, and one who comes into view (verified) gets the usual REST_AFTER_SECONDS instead. Without
# this, nobody in view keeps the motors on for 10 minutes after a false wake.
WAKE_QUIET_SECONDS = 30.0
WAKE_ACK_FETCH_SECONDS = 3.0      # the wake_ack line's copy in the live voice, fetched at the wake (its key: ready's)
# companion: the camera stays on at this rate (once thought the camera's top rate; daemon 1.8.3 shares 30 fps, see
# runner.INTAKE_FPS), so the server scores the patient's face for the chat's mood on every frame (0.18.1; the user,
# 16 Nov 2026: "maintain 10 fps for accurate emotion recognition"; it was 2.0, which only told who was there)
COMPANION_CAPTURE_FPS = 10.0
CAMERA_RETRY_SECONDS = 5.0      # companion: a camera session that did not open is tried again this often
COMPANION_STOP_SECONDS = 45.0   # live companion: time for Reachy's closing line and the chat's end (its drain: 30 s)
COMPANION_ENDINGS = ("patient_left", "medicine")   # Reachy said why it stops: it sleeps at once, no wind_down clip
LIVE_POLL_SECONDS = 0.2         # live check-in: how often the session looks for a reason to stop it at once
LIVE_STOP_SECONDS = 5.0         # live check-in: how long a stopped live chat may take to close
DETECTOR_FAILED = "detector_failed"   # live companion chat: its voice detector stopped; today's chat goes on
CAMERA_FAILED = "camera_failed"       # live companion chat: its camera stopped working; today's chat goes on
CAMERA_LOST_SECONDS = 30.0      # live companion: no camera session, or its camera not "ok", this long -> CAMERA_FAILED
HANDOFF_REPLY_SECONDS = 4.0   # allow GPT-Live's tool confirmation to start after the heartbeat
HANDOFF_REPLY_QUIET_SECONDS = 1.0
MEDICINE_WAIT_SECONDS = 30.0    # companion: the medicine ending waits for the patient's words at most this long
MEDICINE_SPEECH_GAP_SECONDS = 2.0   # live companion: ... while the patient speaks or stopped less than this long ago
FAMILY_RETRY_PROMPT_GAP_SECONDS = 2.0
# 小慈's small idle movements (bridge/idle.py, 0.18.2): a companion chat is an idle moment only once neither the patient's
# voice nor Reachy's own line came within this long (the rhythm's first gap, idle.GAP_SECONDS, then counts from there)
IDLE_AFTER_VOICE_SECONDS = 5.0
# The chat's face following (0.18.5, follow.ChatFollower): its own task reads the camera stream's latest answer this
# often, in both chats (today's chat's tick waits through a whole reply, and the live chat holds the tick)
CHAT_FOLLOW_POLL_SECONDS = 0.15
# ... and takes it as no face once it is older than this (a stalled camera keeps its last answer: the follower then
# holds and lets the gaze ease back to the front, instead of looking at the last face for the rest of the chat)
CHAT_FOLLOW_STALE_SECONDS = 3.0
LIVE_AUDIO =("start_live_audio", "push_audio", "fill_live_audio", "clear_live_audio", "stop_live_audio")   # media.py
SPEECH_MODEL = VAD_MODEL   # the listener's voice detector (voice.py STT_FILES); live.SpeechStart uses it too
# Spoken (not prerecorded) lines, already in the voice's Simplified characters (喔 written 哦, as in the clips). Their
# kept copies in the live voice (bridge/lines.py, `lines`) play instead; these are the fallback.
CHECKIN_GREETING = {"zh-TW": "您好！我来找您聊聊天。", "en": "Hello! I came to have a chat with you."}
REST_LINE = {"zh-TW": "我先休息一下，有需要再叫我哦。", "en": "I'll rest for now. Call me when you need me."}
HANDOFF_LINE = {"zh-TW": "好，我們現在來吃藥。", "en": "Okay, let's take your medicine now."}
MEDICINE_LINE = {"zh-TW": "该吃药啰，我们等一下再聊。", "en": "It's time for your medicine. Let's talk again later."}
DOSE_SEARCH = "吃药的时间到了，我来找{name}吃药。"   # the dose task's opening (Matcha, with a Chinese call name only)
DOSE_SEARCH_FETCH_SECONDS = 3.0   # the opening's copy in the live voice is fetched at the wake: never longer than this
# 30 Nov 2026 (0.18.26): the not-the-patient line waited only 0.5 s for its copy; over the tunnel the first request
# after a quiet spell takes longer, so ferdinan's test at 16:42:53 stayed silent. The line waits up to 3 s now; it still
# checks that the stranger is in view before it plays (_search_say).
NOT_PATIENT_FETCH_SECONDS = 3.0
# The meal question before an after-meal dose at lunch or dinner (CONTRACT2): Matcha's words (the name in front when
# Matcha can say it, _named), its copy in the live voice fetched when the patient is found (and meal_not_yet's, at most
# as long), and the pause after it when Reachy cannot listen for the answer (no microphone consent, no listener).
MEAL_CHECK = {"zh-TW": "您有吃饭了吗？", "en": "Have you eaten yet?"}
MEAL_CHECK_FETCH_SECONDS = 3.0
MEAL_CHECK_PAUSE_SECONDS = 3.0
# The answer's window (CONTRACT3): this long for the patient to begin to speak, and never longer than the limit while
# their words are decoded (a segment lasts at most 8 s, the cloud at most 9 s, then the robot's recogniser).
MEAL_ANSWER_SECONDS = 8.0
MEAL_ANSWER_LIMIT_SECONDS = 40.0
# The 8 s count from when the listener began to listen (voice.listening_since: the question's tail after it), and
# speech that began within them shows only this much later (the voice detector's MIN_SPEECH_SECONDS, 0.25 s, and the
# microphone's ~0.17 s delay): the window waits for that too (the review of 20 Oct 2026).
MEAL_ONSET_SECONDS = 0.42
# "Not eaten yet": Matcha's words of meal_not_yet (the name in front when Matcha can say it, _named).
MEAL_NOT_YET = {"zh-TW": "这个药要吃完饭后再吃哦。等您吃过饭，我再来陪您吃药。",
                "en": "This medicine is taken after a meal. Once you've eaten, I'll come back to help you take it."}
# The first watch after the meal question listens for 「我吃完了」 only this long after it began: a late answer to the
# question (「好，我吃過飯了」: 吃過 is a finished word to done_phrase) is never taken for the claim.
MEAL_CLAIM_HOLD_SECONDS = 10.0
# The line after a dose went to family (CONTRACT2): Matcha's words of each (intake_line picks one).
INTAKE_LINES = {
    "intake_low": {"zh-TW": "我没办法确认您有没有吃药，我请家人确认一下。",
                   "en": "I can't be sure whether you took your medicine, so I'll ask your family to check."},
    "intake_mid": {"zh-TW": "好，有看到了，我通知家人一下。", "en": "Okay, I saw that. I'll let your family know."},
    "intake_high": {"zh-TW": "太棒了！您把药吃了，身体会越来越好的！",
                    "en": "Wonderful! You took your medicine. You'll keep getting better!"},
}
INTAKE_LOW_MAX, INTAKE_HIGH_MIN = 40, 70   # percent: <= 40 intake_low, 41-69 intake_mid, >= 70 intake_high
CHINESE_NAME = re.compile(r"[\u3400-\u9fff]+")   # a call name Matcha can say (it drops Latin letters)
# The wait for family's answer (AWAIT_FAMILY). family_not_taken and family_taken start with "{name}，" in Chinese when
# the patient has a Chinese call name (_named).
FAMILY_NOT_TAKEN = {"zh-TW": "家人说您这次的药还没有吃完哦，我们现在把它吃完吧。",
                    "en": "Your family says you haven't finished this medicine yet. Let's finish it now."}
FAMILY_TAKEN = {"zh-TW": "家人确认您已经吃药了，拍拍手！您越来越健康了！",
                "en": "Your family confirmed you've taken your medicine. Well done! "
                      "You're getting healthier every day!"}
FAMILY_NO_ANSWER = {"zh-TW": "我在等待家人确认，请先不要再吃一次哦。",
                    "en": "I'm waiting for your family to confirm. Please don't take it again for now."}
RETRY_LIMIT = {"zh-TW": "我请家人来帮忙您吃药哦。", "en": "I'll ask your family to help you with your medicine."}
REFUSE_ENCOURAGE = {
    "zh-TW": "沒關係，我們慢慢來。這個藥對您的身體很重要，我陪您一起吃，好嗎？",
    "en": "That's all right, let's take it slowly. This medicine matters for your health. Shall we take it together?",
}
FAMILY_POLL_SECONDS = 3.0       # AWAIT_FAMILY: how often Reachy asks the server for family's LINE answer ...
FAMILY_WAIT_SECONDS = 120.0     # ... for at most this long, then FAMILY_NO_ANSWER
FAMILY_RETRY_LIMIT = 2          # a dose family say is not taken is prompted and watched again at most this often
EXPIRY_MARGIN_SECONDS = 30.0    # the search again after "not taken" ends this long before its task expires
CHEER_MOVE = "success2"         # the cheer's emotion move (Pollen's library), when this robot has it ...
CHEER_MOVE_SECONDS = 8.0        # ... cut short after this long
ACK_CLIP = "ack"                # the prerecorded 「嗯」 said the moment the patient pauses (check-in, watched dose)
WRONG_PERSON_SECONDS = 20.0
STRANGER_SECONDS = 3.0
STRANGER_CLEAR_SECONDS = 3.0
STRANGER_PATIENT_GRACE = 3.0
STRANGER_FRESH_SECONDS = 1.5
STRANGER_MAX_LINES = 2
# What 小慈 says to the people in view who are not the patient, and how its log line names it: one line or the other,
# with the same timing and one shared limit (STRANGER_*). The server decides which (stranger_line). During the
# medicine itself (MED_PROMPT, WATCHING) only the second is said.
STRANGER_LINES = {"not_patient": "someone who is not the patient is in view; 小慈 asks for the patient",
                  "too_many_people": "too many people in view; 小慈 asks the others to step back"}
# These lines validate their current copy on demand instead of joining the wake refresh.
ON_DEMAND_LINES = (*STRANGER_LINES, "dose_search", "demo_patient_call", "meal_check", "meal_not_yet")
# Fail closed after the app has been unreachable this long. 10 s until 19 Oct 2026: a server rebuild (`docker compose
# up -d --build app`) measured 13.7 s down and put Reachy to sleep mid-slot (issue 8 of the resilience audit).
UNREACHABLE_LIMIT = 30.0
BUSY_RETRY_SECONDS = 30.0
SCAN_INTERVAL = 4.0
SEARCH_CLIP_INTERVAL = 120.0
MAX_RECOVERIES = 10
OPEN_ORDER = ("leased", "searching", "in_progress")

WAKE, ANNOUNCE, SEARCHING = "WAKE", "ANNOUNCE", "SEARCHING"
MED_PROMPT, WATCHING = "MED_PROMPT", "WATCHING"
ALREADY_TAKEN, WIND_DOWN, WAITING_OTHER_CLIENT, SLEEP = "ALREADY_TAKEN", "WIND_DOWN", "WAITING_OTHER_CLIENT", "SLEEP"
CHECKIN, AWAIT_FAMILY, MEAL_ANSWER, DOSE_ANSWER = "CHECKIN", "AWAIT_FAMILY", "MEAL_ANSWER", "DOSE_ANSWER"
QUESTIONS = {MEAL_ANSWER: "meal", DOSE_ANSWER: "dose"}   # listening for one answer: the listener's mode (voice.ANSWERS)
# A dose task's camera does little on the robot but capture and stream (runner.MonitorStream.focus, robot app 0.18.3):
# the laptop scores the patient's emotion on the streamed frames, and the intake (the dose's own session) streams at
# the camera's own rate. Only in WATCHING (the mood window, _sync_mood) the robot still scores the face, as before,
# because those samples are the only reading in the dose's emotion summary (_mood_evidence), which the server turns
# into family's mood line. The kept lines' background refresh waits while the intake runs (LineCache.hold).
DOSE_FOCUS = {SEARCHING: "search", MEAL_ANSWER: "search", DOSE_ANSWER: "search", MED_PROMPT: "intake", WATCHING: "intake"}


def fresh_sighting(at, since, now):
    """Whether this visit has a fresh stranger sighting."""
    return at is not None and at >= since and 0 <= now - at <= STRANGER_FRESH_SECONDS


def stranger_line(latest):
    """The line the server's last face check asks for, and that check's frame: one other person in view, or several
    (19 Dec 2026). It sends neither once the patient is found; an older server never sends the second."""
    seq = latest.get("stranger_frame_seq")
    return ("not_patient", seq) if seq is not None else ("too_many_people", latest.get("crowd_frame_seq"))


def stranger_seen(identity, latest, seq):
    """Use the caller's identity snapshot; only a positive integer recognition counts."""
    return (identity == "mismatch" and not latest.get("target_box")
            and type(seq) is int and seq > 0)


class TaskGone(Exception):
    """The leased task is no longer this device's current task (expired, aborted server-side)."""


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def wall(self) -> datetime:
        return datetime.now(timezone.utc)


def intake_line(confidence) -> str:
    """The line after a camera candidate went to family (CONTRACT2 of 19 Oct 2026), by its confidence as the
    percentage family read on LINE (the server's dose_report: clipped to 0..1, round(... * 100)): up to
    INTAKE_LOW_MAX intake_low, from INTAKE_HIGH_MIN intake_high, intake_mid between. A missing confidence (or one that
    is no number) counts as low."""
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or confidence != confidence:   # NaN
        return "intake_low"
    percent = round(max(0.0, min(1.0, float(confidence))) * 100)
    if percent <= INTAKE_LOW_MAX:
        return "intake_low"
    return "intake_high" if percent >= INTAKE_HIGH_MIN else "intake_mid"


async def _inline(fn, *args):
    return fn(*args)


def _ms(seconds: float) -> int:
    return max(0, int(round(seconds * 1000)))


def _parse_time(value) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _simplified(text: str) -> str:
    """Traditional characters in Simplified for the Matcha voice, which reads Simplified only, with chinese-converter
    (a dependency of the multimodal text model); the text as it is when the converter is missing."""
    try:
        import chinese_converter
    except ImportError:
        return text
    return chinese_converter.to_simplified(text)


def speech_models_dir(voice) -> Path | None:
    """The speech listener's models folder (voice.DoneListener.models_dir) when its voice detector, SPEECH_MODEL, is
    there, else None. A live companion chat hears the patient begin to speak with it (live.SpeechStart)."""
    models_dir = getattr(voice, "models_dir", None)
    if models_dir is None or not (Path(models_dir) / SPEECH_MODEL).is_file():
        return None
    return Path(models_dir)


def open_live_chat(app, robot, speaker, models_dir: Path | None):
    """A LiveChat (bridge/live.py) when this robot app can hold one, else None (today's chat runs instead): the robot
    has the live audio calls (media.py's ReachyRobot; not the video-file robot), the live module loads (it needs
    `websockets`, which the robot's apps_venv has), and the voice detector loads from `models_dir`
    (speech_models_dir): the server starts GPT-Live only when the robot tells it the patient began to speak."""
    if models_dir is None or not all(callable(getattr(robot, name, None)) for name in LIVE_AUDIO):
        return None
    try:
        from medcare_reachy.bridge.live import LiveChat, SpeechStart
    except ImportError as exc:
        log.warning("live voice is off in this robot app: %s", exc)
        return None
    try:
        speech_start = SpeechStart(Path(models_dir))
    except Exception:
        log.exception("live voice is off: the voice detector did not load from %s", models_dir)
        return None
    hardware = None
    if all(callable(getattr(robot, name, None)) for name in ("goto", "get_frame", "hold_head")):
        from medcare_reachy.bridge.reachy_hardware import ReachyMiniHardware
        hardware = ReachyMiniHardware(robot)   # the GPT-Live agent's camera and emote requests (live.py)
    return LiveChat(app, robot, speaker, speech_start=speech_start, hardware=hardware)


def same_session(monitor: dict, latest: dict) -> bool:
    """Compare camera session identity only; callers own presence and freshness checks."""
    return latest.get("session_id") == monitor.get("session_id")


def timing_seconds(value, default, low, high):
    return value if type(value) is int and low <= value <= high else default


class SlotSession:
    def __init__(self, task: dict, *, app, robot, clips, stream, voice=None, speaker=None, language="zh-TW",
                 clock=None, run_blocking=_inline, ack=True, gestures=True, mood=None, follow=None,
                 live_chat=open_live_chat, lines=None, idle_moves=True, idle_rng=None, chat_follow=None,
                 speaker_lead=0.0, prewake=None, handoff=False, speech_wobble=True):
        self.task = task
        self.chat_rest_seconds = REST_AFTER_SECONDS
        self.search_seconds = MEDICINE_SEARCH_TIMEOUT
        self.medicine_call_seconds = MEDICINE_CALL_SECONDS
        self.medicine_search_since = None
        self.handoff = bool(handoff and task.get("handoff") == "chat" and task.get("doses")
                            and task.get("reason") not in ("checkin", "family_call")
                            and (task.get("status") or "leased") == "leased" and prewake is None)
        self.handoff_see_until = None
        self.pose_owned = False       # runner: an early exit must not orphan the previous chat's awake pose
        self.ended_awake = False       # only a completed medicine handoff may lend its pose to the next slot
        self.medicine_handoff = False
        self.medicine_closing = False  # selected ending: later heartbeats cannot change its handoff
        self.wake_move = prewake
        self.final_status_posted = False
        self.wake_listening = False   # only the terminal rest, after all work and the final status post
        self.sleep_move = None
        self.on_wind_down = None      # runner: re-evaluate the existing wake permissions immediately
        self.wake_ack = None
        self.search_called = False
        self.search_speech = None
        self.search_speech_stop = None
        self.search_speech_line = None
        self._reset_stranger()
        self.speaker_lead = speaker_lead   # the live chat's speaker lead (settings page, 0.18.8; 0: just in time)
        self.lines = lines   # bridge/lines.py LineCache: Reachy's lines in the live voice; None: Matcha and the clips only
        self.mood = mood   # multimodal emotion for the dose being watched (begin/end/summary), or None
        self.follow = follow   # follow.ChatFollower with medicine framing, limits and pace; WATCHING only
        # follow.ChatFollower (0.18.5): in a chat (CHECKIN only) the head's gaze follows the verified face, or None
        # (the settings page's follow_face_chat off); independent of the gestures switch, like medicine following
        self.chat_follow = chat_follow
        self.follow_task: asyncio.Task | None = None   # its polling task (_chat_follow_loop) while it runs
        self.follow_hold: str | None = None   # today's chat: why the gaze holds now (a closing or help line is said)
        self.live: object | None = None       # the LiveChat while _run_live runs it
        self.live_ending: str | None = None   # ... and the companion ending _run_live asked it for
        self.task_id = task["task_id"]
        self.status = task.get("status") or "leased"
        self.doses = [dict(dose) for dose in task.get("doses", [])]
        self.app, self.robot, self.clips, self.stream, self.voice = app, robot, clips, stream, voice
        self.speaker, self.language = speaker, language
        self.ack, self.gestures = ack, gestures
        self.live_chat = live_chat   # (app, robot, speaker, models_dir) -> a LiveChat, or None (open_live_chat)
        self.speech_wobble = speech_wobble   # independent of checkin_gestures; SDK speaker-timed offsets
        self.wobble_start: asyncio.Task | None = None
        self.wobble_stopped = False
        self.wobble_stop: asyncio.Task | None = None
        self.chat_id: str | None = None
        self.watch_chat = WatchChat(self)
        self.last_spoke = 0.0
        self.acked: float | None = None          # the patient's pause Reachy last said 「嗯」 to
        self.gesture_mode: str | None = None     # what Reachy's body is doing (robot.gesture)
        self.clock = clock or SystemClock()
        self._search_timing(task)
        self.run_blocking = run_blocking
        # 小慈's small idle movements (bridge/idle.py): the settings page's idle moves switch, off with the check-in
        # gestures switch too; `idle_rng` (random.Random) makes their rhythm deterministic in tests
        self.idle = IdleMoves(robot, enabled=gestures and idle_moves, rng=idle_rng)
        self.idle_failed = False   # an idle moment could not be judged (logged once)

        self.state = WAKE
        self.since = self.clock.monotonic()
        self.entered = False
        self.done = False
        self.result: str | None = None
        self.outcomes: dict[int, str] = {}
        self.refusals: dict[int, int] = {}   # patient refusals, kept across retries of the same dose
        self.quiet_resolved = False
        self.index = 0
        self.monitor: dict | None = None
        self.monitor_key: tuple | None = None
        self.monitor_companion = False   # whether the open camera session was opened as a companion session
        self.sent_extra: set[str] = set()
        self.chat_end: tuple[str, int] | None = None   # at the chat's end: (camera session id, its last frame_seq)
        self.stop_reason: str | None = None
        self.stop_abort = True
        self.needs_recovery = False
        self.recoveries = 0
        self.resume_state: str | None = None
        self.busy_announced = False
        self.help_at: float | None = None
        self.wrong_since: float | None = None
        self.wrong_announced = False
        self.scan_step = 0
        self.next_scan_at = 0.0
        self.sweep_seconds = 0.0   # the search time left when this search began: it sets the sweep's pace
        self.next_search_clip_at = 0.0
        self.done_at: float | None = None
        self.done_word: str | None = None
        self.thanked = False   # Reachy has said "thanks" since this dose was prompted (the claim's, or the record's)
        self.help_said = False  # the server's help line (_help_line), once a visit
        self.away_since: float | None = None
        self.seen_at: float | None = None         # when the patient was last seen verified, in any session
        self.explained: set[int] = set()          # doses whose refusal Reachy has already (tried to) explain
        self.companion_since: float | None = None   # when the companion session (CHECKIN) began
        self.heard_at: float | None = None          # when the patient's voice was last heard in it, near a sighting
        self.voice_at: float | None = None          # today's chat: when a voice was last heard, seen or not (idle)
        self.medicine_wanted = False                # medicine_due(): it ends for a medicine task
        self.medicine_at: float | None = None       # ... since then (MEDICINE_WAIT_SECONDS)
        self.camera_lost_since: float | None = None   # the live chat's camera unusable since then (_camera_lost)
        self.camera_retry_at = 0.0                  # when its camera may be tried again (_watch)
        self.resumed = False                        # a task held before a bridge restart (_resumed, at the wake)
        self.awaiting: dict[int, str | None] = {}   # doses waiting for family's answer: their request's id, or None
        self.reintakes: dict[int, int] = {}         # how often family's "not taken" sent a dose back
        self.dose_asked = 0                         # how often the patient was asked whether this dose went down
        self.retrying: set[int] | None = None       # after a "not taken": the only doses to prompt again
        # say family's line only once the dose detector is attached; from the start when family answered "not taken"
        # after the last visit was over
        self.retry_intro_pending = bool(task.get("family_said_no"))
        self.family_round: dict[int, str] = {}      # the answers that came in this wait
        self.family_poll_at = 0.0                   # when family's answer is asked for next
        self.family_poll_failed = False             # the last poll got no answer (logged once per streak)
        self.speech_failed = False                  # the last sentence in the live voice did not come (logged once)
        self.meal_postponed: set[int] = set()        # doses waiting until the patient has eaten
        self.meal_checked = False                   # the meal question was asked in this task (once per task)
        self.prompt_at = 0.0                        # no medicine prompt before then (the meal question's pause)
        self.meal_answer = False                    # the meal question was said; the next watch waits for its answer
        self.listen_at = 0.0                        # the done listener stays off before then (MEAL_CLAIM_HOLD_SECONDS)
        self.meal_not_yet_said = False              # Reachy said why it rests (_meal_not_eaten): no wind-down line
        # The wake call (0.18.6): the server's flag alone makes a task one (reason checkin, no doses)
        self.wake_call = task.get("wake") is True and task.get("reason") == "checkin"
        self.guest = self.wake_call and task.get("guest") is True   # with a visitor: who is seen decides nothing
        self.fast_checkin = (self._is_checkin_task() and not self.doses and not self.wake_call
                             and not task.get("medicine_wake") and self.status == "leased")
        self.checkin_leased_at = self.since
        self.checkin_camera_at = None
        self.checkin_verified_at = None
        self.checkin_greeted = False
        self.checkin_camera = None
        self.checkin_move = None
        self.checkin_center = None
        self.checkin_grace_until = 0.0
        self.wake_since = self.clock.monotonic() if self.wake_call else None   # the task's arrival: "the wake"
        # a voice counts without a sighting until then (_wake_waived; _end_wake_waiver moves it earlier); None: none
        self.wake_waiver_until = (math.inf if self.guest else self.wake_since + WAKE_WAIVER_SECONDS if self.wake_call
                                  else None)
        self.wake_waiver_ended: str | None = None   # why the waiver ended (logged once)
        self.wake_quiet_logged = False              # the false-wake rest was logged
        self.handlers = {
            WAKE: self._wake, ANNOUNCE: self._announce, SEARCHING: self._searching,
            MED_PROMPT: self._med_prompt, WATCHING: self._watching,
            ALREADY_TAKEN: self._already_taken, WIND_DOWN: self._wind_down, CHECKIN: self._checkin,
            WAITING_OTHER_CLIENT: self._waiting_other_client, AWAIT_FAMILY: self._await_family,
            MEAL_ANSWER: self._meal_answer,
            DOSE_ANSWER: self._dose_answer,
        }
        if voice is not None:
            # The listener is the bridge's one (service.py), shared by every slot in turn: it asks this slot from now
            # on whether a segment it cut is the patient's (_accept_segment). It listens only while a slot says so.
            voice.accept_segment = self._accept_segment

    # ── driver ───────────────────────────────────────────────────────────
    def stop(self, reason: str, abort: bool = True) -> None:
        """Finish at the next tick. `abort=False` (process shutdown) leaves the task leased for recovery."""
        if not self.stop_reason:
            self.stop_reason, self.stop_abort = reason, abort

    def medicine_due(self, handoff: bool = False, *, due: bool = True) -> None:
        """A heartbeat says a medicine task is due (spec 2026-10-12 companion 4.5). A companion session (CHECKIN) ends
        for it: once Reachy's current line is over and the patient's words have gone to the server (at most
        MEDICINE_WAIT_SECONDS from now) it says MEDICINE_LINE and ends as "medicine", and the runner then leases the
        medicine task. In any other state nothing changes (a dose task finishes first; every heartbeat says it
        again). On 29 Nov 2026 chat 190a2552 already invited the patient to take the medicine; sleeping, waking
        and scanning again cost about 16 s. The heartbeat handoff keeps these same waits but omits the line and
        leaves the motors holding the final chat pose for the immediately following medicine lease.
        Explicit due=False withdraws a pending request; once its ending is selected, that decision is retained."""
        if self.state != CHECKIN or self.done or self.medicine_closing or self.live_ending is not None:
            return
        if not due:
            self.medicine_wanted, self.medicine_handoff, self.medicine_at = False, False, None
            return
        if not self.medicine_wanted:
            log.info("slot %s: a medicine task is due; the companion session ends for it", self.task_id)
            self.medicine_handoff = bool(handoff)
            self.medicine_wanted = True
            self.medicine_at = self.clock.monotonic()

    async def tick(self) -> None:
        if self.done:
            return
        if self.stop_reason:
            await self._shutdown(self.stop_reason, status="aborted" if self.stop_abort else None)
            return
        since = self.app.unreachable_since
        if since is not None and self.clock.monotonic() - since >= UNREACHABLE_LIMIT:
            await self._fail_closed("app_unreachable")
            return
        try:
            error = self.stream.take_error()
            if error is not None:
                raise error
            if self.needs_recovery:
                await self._recover()
            await self._forward_extra_events()
            await self._help_line()
            await self.handlers[self.state]()
        except AppUnreachable as exc:
            log.warning("app unreachable in %s: %s", self.state, exc)   # retried; fail closed after UNREACHABLE_LIMIT
        except NotAuthorised as exc:
            log.error("device no longer authorised (%s); stopping", exc.detail)
            await self._fail_closed("not_authorised")
        except BusyOtherClient:
            await self._stop_speech_wobble("another client took over")
            self._enter_waiting_other_client()
        except DoseRefused as exc:
            await self._stream_refused(exc)
        except SessionLost as exc:
            self.recoveries += 1
            log.warning("monitor session lost in %s (%s)", self.state, exc.detail)
            if self.recoveries > MAX_RECOVERIES:
                await self._shutdown("session_lost", status="aborted")
            else:
                self._drop_session()
                self.needs_recovery = True
        except ServiceUnavailable:
            await self._shutdown("model_not_ready", status="aborted")
        except TaskGone:
            await self._shutdown("task_gone", status=None)
        except RequestRejected as exc:
            if exc.status == 404:   # the task is no longer leased to this device
                await self._shutdown("task_gone", status=None)
            else:
                log.error("request rejected in %s: %s", self.state, exc)
                await self._shutdown("bridge_error", status="aborted")
        except Exception:
            log.exception("slot session failed in %s", self.state)
            await self._shutdown("bridge_error", status="aborted")
        if self.state != WATCHING:
            await self.watch_chat.stop()
        self._sync_voice()
        self._idle_tick()

    # ── states ───────────────────────────────────────────────────────────
    async def _wake(self):
        if self.wake_call and self.status in ("searching", "in_progress"):
            await self._drop_stale_wake()   # never answer a call late: nothing moves, nothing is said
            return
        if not await self._robot("is_reachable"):
            # A wake call holds no doses: never robot_offline, which sends family the server's medicine-offline notice
            await self._shutdown("wake_robot_offline" if self.wake_call else "robot_offline", status="aborted")
            return
        # A camera recovery the daemon refused may have left the speaker and the microphone off: the greeting needs
        # them (ReachyRobot.restore_media, which never raises).
        if self.wake_move is None and not self.wake_call:
            await self._robot("restore_media")
        if self.handoff:
            ready = getattr(self.robot, "handoff_ready", None)
            if callable(ready) and await self.run_blocking(ready):
                self.pose_owned = True
                self._refresh_lines()
                log.info("slot %s: handoff from the chat: no wake move, no announce; waiting %.1f s "
                         "for the patient in view", self.task_id, HANDOFF_SEE_SECONDS)
                self._go(SEARCHING)
                return
            self.handoff = False   # asleep, unknown motors or a fault: retain the ordinary wake/recovery path
        if self.fast_checkin and self.checkin_camera is None:
            self.checkin_camera = asyncio.create_task(self._ensure_session("observe"))
            await asyncio.sleep(0)   # attach the camera while the existing wake move brings the head up
        if self.wake_call:
            if self.wake_move is None:
                from medcare_reachy.bridge.wake import WakeMove
                self.wake_move = WakeMove(self.robot, self.run_blocking, self.clock.monotonic)
                self.wake_move.lease_at = self.wake_since
            await asyncio.sleep(0)   # start motion now; the socket may become ready before it finishes
            if self.wake_move.task.done():
                await self.wake_move.wait()   # an immediate failure retains the normal WAKE fault path
        elif self.wake_move is not None:
            await self.wake_move.wait()   # medicine and all other tasks reuse the same outcome, never wake twice
        else:
            await self._robot("wake")
        self.pose_owned = True   # includes the shared/asynchronous wake move, which this slot must drain
        if self.fast_checkin:
            self._refresh_lines()
            self.checkin_grace_until = self.clock.monotonic() + CHECKIN_SEEN_GRACE_SECONDS
            self._go(ANNOUNCE)
            await self._announce()
            return
        if self.task.get("medicine_wake") and self.doses:
            # A confirmed name call resumes a waiting medicine, never CHECKIN.
            # Observe starts immediately; dose prompts still require verification.
            self._refresh_lines()
            self._go(SEARCHING)
            return
        if self.wake_call:
            # 小慈 heard its name (bridge/wake.py) and the server confirmed it: no greeting and no search, the chat
            # opens at once (its ready says wake_ack). leased -> searching -> in_progress: the only legal path.
            self.wake_ack = asyncio.create_task(self._fetch_wake_ack())
            await asyncio.sleep(0)   # a cache miss must not hold the socket behind a clip download
            self._refresh_lines()
            await self._advance("in_progress")
            log.info("slot %s: a wake call: no greeting and no search; the chat opens now", self.task_id)
            self._go(CHECKIN)
            return
        self._refresh_lines()
        self.resumed = await self._resumed()
        if not self.doses:
            await self._advance("searching")
        self._go(SEARCHING if self.resumed else ANNOUNCE)   # a resumed task's opening was said before the restart

    async def _drop_stale_wake(self) -> None:
        """A wake call's task that comes back already searching or in progress (tasks/current after a bridge restart,
        or after failing closed on a lost server): the call it answered is over, so it is dropped, never answered late
        (the server aborts a wake task whose lease lapsed as wake_lease_lost and never hands it out again). Reported
        aborted (wake_stale) when the server still takes it; the robot never moves or speaks for it."""
        log.warning("slot %s: a wake call's task came back %s (the bridge restarted or lost the server mid-call); it is "
                    "dropped, never answered late", self.task_id, self.status)
        self.outcomes["wake"] = "stale"
        if self.wake_move is not None:
            await self._stop_checkin_startup()
            await self._robot("sleep")
        try:
            await self._advance("aborted", {"reason": "wake_stale", "outcomes": self._outcome_detail()})
        except BridgeError as exc:   # the server's lease expiry aborts it all the same (wake_lease_lost)
            log.warning("slot %s: the stale wake call could not be reported (%s)", self.task_id, exc)
        self._finish("wake_stale")

    async def _fetch_wake_ack(self) -> None:
        """Refresh a kept wake_ack in the background; wait briefly only for a missing copy.

        The live chat's ready still supplies the required key (live._kept_clip), so an
        older cached voice cannot play when the server's voice changed. A tunnel round
        trip or a busy background refresh must not hold up a call with a kept copy.
        """
        if self.lines is None:
            return
        try:
            if self.lines.kept("wake_ack") is not None:
                self.lines.refresh(["wake_ack"])
                log.info("slot %s: wake acknowledgement cached; refresh does not delay chat", self.task_id)
                return
            await asyncio.wait_for(self.lines.fetch("wake_ack"), WAKE_ACK_FETCH_SECONDS)
        except Exception as error:   # asyncio.TimeoutError included: the chat opens all the same
            log.warning("slot %s: the wake_ack line's copy was not fetched (%s)", self.task_id, type(error).__name__)

    def wake_call_off(self) -> None:
        """The heartbeat said wake_call false during this slot (the switch went off, consent, the microphone muted):
        a wake chat's waiver ends now, as the server's does when its switch goes off."""
        if self.wake_call:
            self._end_wake_waiver("the wake call is off now (the heartbeat's wake_call false)")

    def _wake_waived(self, mark: float) -> bool:
        """A wake chat's voice at `mark` counts without a sighting: the waiver had not ended then. Read only, so safe
        from the listener's thread (_accept_segment)."""
        until = self.wake_waiver_until
        return until is not None and mark < until

    def _end_wake_waiver(self, why: str) -> None:
        """The wake chat's waiver ends now (never later than WAKE_WAIVER_SECONDS after the wake): a voice is the
        patient's again only near a sighting (_seen_near). One INFO line. A visitor's chat keeps it."""
        until = self.wake_waiver_until
        if until is None or self.guest or self.wake_waiver_ended is not None:
            return
        self.wake_waiver_until = min(until, self.clock.monotonic())
        self.wake_waiver_ended = why
        log.info("slot %s: the wake call's waiver ends (%s): a voice counts again only near a sighting", self.task_id,
                 why)

    def _check_wake_waiver(self, now: float) -> None:
        """The waiver's own time ran out: said once (the voices after it are judged by _wake_waived already)."""
        until = self.wake_waiver_until
        if until is not None and self.wake_waiver_ended is None and now >= until:
            self._end_wake_waiver(f"{WAKE_WAIVER_SECONDS:.0f} s after the wake")

    async def _resumed(self) -> bool:
        """A task this robot already worked on before a bridge restart (the runner's tasks/current, or tasks/next
        again once the server re-queued it, issue 8 of the resilience audit of 19 Oct 2026): it arrives searching or
        in progress, or leased with a dose already sent to family by a request on this task (its newest,
        AppClient.family_answer)."""
        if self.status in ("searching", "in_progress"):
            return True
        if not any(dose.get("intake_stats") == "pending_confirmation" for dose in self.doses):
            return False
        found = await self._newest_request()
        return isinstance(found, dict) and bool(found.get("confirmation_id"))

    async def _newest_request(self) -> dict | None:
        """The task's newest confirmation request as the server answers it ({"status": "none"} without one), or
        None when it could not be read."""
        try:
            return await self.app.family_answer(self.task_id)
        except NotAuthorised:
            raise   # fails closed, as everywhere
        except Exception as exc:   # AppClient never raises; a 404 here must never read as the task gone
            log.debug("slot %s: the task's request not read (%r)", self.task_id, exc)
            return None

    async def _announce(self):
        if self.fast_checkin:
            # ANNOUNCE is only the grace period here: no audio and no blocking wait. The camera task's failure
            # is consumed in SEARCHING, where the ordinary error handler and subsequent ticks retry it.
            verified = self._latest().get("identity_status") == "verified"
            if verified or CHECKIN_GREET_WHEN_SEEN or self.clock.monotonic() >= self.checkin_grace_until:
                self._go(SEARCHING)
                await self._searching()
            return
        if self.doses and not self._is_checkin_task():
            # Speech and scanning start together in SEARCHING, on the same clock.
            self._go(SEARCHING)
            return
        if self._is_checkin_task():
            text = self._line(CHECKIN_GREETING)
            if not await self._play_line("checkin_greeting", text):   # the kept copy in the live voice, else Matcha
                await self._say(text)
        elif not await self._dose_search():
            await self._play("reminder" if self.task.get("reason") == "missed_retry" else "wake_greeting")
        self._go(SEARCHING)

    async def _dose_search(self) -> bool:
        """The dose task's opening, whatever its reason (the contract of 19 Oct 2026): 「吃藥的時間到了，我來找{name}吃藥。」
        with the patient's call name. The server's copy in the live voice, fetched now (at most
        DOSE_SEARCH_FETCH_SECONDS), plays only when the fetch answers kept or unchanged: an older copy may carry an
        old name. Else, with a Chinese call name (the task payload's call_name), Matcha says it. False when neither
        did (a failed synthesis included, logged): the caller plays the manifest clip."""
        if await self._fresh_line("dose_search", DOSE_SEARCH_FETCH_SECONDS):
            return True
        name = self._matcha_name()
        if not name:
            return False
        try:
            return await self._say(DOSE_SEARCH.format(name=name))
        except Exception:
            log.warning("slot %s: Matcha could not say the opening; the clip plays", self.task_id, exc_info=True)
            return False

    async def _fresh_line(self, line_id: str, seconds: float, text: str | None = None) -> bool:
        """A per-patient line (it carries the call name) from the server's copy in the live voice, fetched now (at most
        `seconds`) and played only when the fetch answers kept or unchanged: an older copy may carry an old name.
        `text`: its words for the listener (_play_line). False when it did not play (a failed fetch is logged): the
        caller says it another way."""
        if self.lines is None:
            return False
        try:
            fetched = await asyncio.wait_for(self.lines.fetch(line_id), seconds)
        except Exception as error:   # asyncio.TimeoutError included: Reachy goes on without the copy
            log.warning("slot %s: the %s line's copy in the live voice was not fetched (%s)", self.task_id, line_id,
                        type(error).__name__)
            fetched = "failed"
        return fetched in ("kept", "unchanged") and await self._play_line(line_id, text)

    async def _meal_check(self) -> bool:
        """The patient is found (SEARCHING, before MEAL_ANSWER or MED_PROMPT) and a dose still to prompt is taken
        after a meal (_waits_for_meal, CONTRACT2 of 19 Oct 2026): Reachy asks 「{name}，您有吃飯了嗎？」
        once per task: the server's copy in the live voice, fetched now (_fresh_line, at most
        MEAL_CHECK_FETCH_SECONDS); else, in a
        Chinese slot, Matcha with the Chinese call name (or without a name). True when Reachy may listen for the
        answer (CONTRACT3: MEAL_ANSWER, _meal_answer); without ears the prompt waits MEAL_CHECK_PAUSE_SECONDS
        (prompt_at, _med_prompt) as before. Either way the first watch after it listens only after
        MEAL_CLAIM_HOLD_SECONDS (listen_at), so a late answer is never the claim. Nothing said (an English slot
        without the copy, a failed synthesis, logged): no window, no pause, never the slot's end."""
        if self.meal_checked or not any(self._to_prompt(dose) and self._waits_for_meal(dose)
                                        for dose in self.doses):
            return False
        self.meal_checked = True
        # the listener is told the words (its echo guard drops the question heard back), from the kept copy too
        said = await self._fresh_line("meal_check", MEAL_CHECK_FETCH_SECONDS, self._named(MEAL_CHECK))
        if not said and self.language == "zh-TW":
            try:
                said = await self._say(self._named(MEAL_CHECK))
            except Exception:
                log.warning("slot %s: Matcha could not say the meal question", self.task_id, exc_info=True)
        if not said:
            return False
        log.info("slot %s: the meal question is asked before an after-meal dose", self.task_id)
        self.meal_answer = True
        if self._may_listen():
            return True
        self.prompt_at = self.clock.monotonic() + MEAL_CHECK_PAUSE_SECONDS
        return False

    async def _meal_answer(self):
        """The answer's window after the meal question (CONTRACT3 of 19 Oct 2026): the listener in "meal" mode
        (_sync_voice) hears the patient's first utterance, turned into text by the server's speech-to-text first and
        the robot's recogniser as the fallback, and says what it answered (voice.meal_answer), never the words. The window
        ends when that is decoded, when the patient has not begun to speak within MEAL_ANSWER_SECONDS of when the
        listener began to listen (plus MEAL_ONSET_SECONDS), at MEAL_ANSWER_LIMIT_SECONDS whatever happens (a WARNING
        when their words were never decoded), or when Reachy may no longer listen (the microphone consent withdrawn);
        a stop ends it at the next tick, as everywhere. One INFO line, never the words (its ms count from the
        question's end). "not_eaten": _meal_not_eaten. "eaten" or none: the prompt at once."""
        answer = self._question_answer()
        if answer == "not_eaten":
            await self._meal_not_eaten()
        elif answer is not None:
            self._meal_prompt()

    def _question_answer(self) -> str | None:
        """What the patient answered in a question's window (QUESTIONS; _meal_answer says how it ends): the reader's
        word, "none" for no answer or an unclear one, None while the window goes on."""
        now = self.clock.monotonic()
        waited = now - self.since
        listening = self._may_listen()
        heard = self.voice.answer_heard() if listening else None
        began = self.voice.listening_since() if listening else None
        listened = now - (self.since if began is None else began)
        question = QUESTIONS[self.state]
        if heard is not None:
            answer, source = heard
        elif not listening or waited >= MEAL_ANSWER_LIMIT_SECONDS or (
                listened >= MEAL_ANSWER_SECONDS + MEAL_ONSET_SECONDS and not self.voice.answer_begun()):
            if listening and self.voice.answer_begun():
                log.warning("slot %s: the %s answer was not decoded within %.0f s; the visit goes on", self.task_id,
                            question, MEAL_ANSWER_LIMIT_SECONDS)
            answer, source = None, "no speech"
        else:
            return None
        log.info("slot %s: %s answer: %s, %s, %d ms", self.task_id, question, answer or "none", source, _ms(waited))
        return answer or "none"

    def _meal_prompt(self) -> None:
        self._end_chat_events()   # the patient faced Reachy and talked: no hand-to-mouth news of that time
        self._go(MED_PROMPT)

    async def _meal_not_eaten(self) -> None:
        """The patient has not eaten yet (CONTRACT3): Reachy says 「{name}，這個藥要吃完飯後再吃喔。等您吃過飯，我再來陪您
        吃藥。」 (meal_not_yet: the server's copy in the live voice, fetched now as the opening's, else in a Chinese slot
        Matcha with the Chinese call name or without a name; a failure is logged, never the slot's end). Nothing is
        filed or recorded: after-meal doses still to prompt are postponed with the outcome meal_not_eaten. Other
        doses go on to the prompt and the normal ending. With none left, the slot rests (WIND_DOWN without its line
        once this one was said, no check-in); the task reports completed with those outcomes. Not said (an English
        slot without the copy, no voice, a failed synthesis): one WARNING, and the
        wind-down line plays, so Reachy never goes to sleep silently after the patient's "not yet"."""
        log.info("slot %s: the patient has not eaten yet; after-meal doses wait until after the meal", self.task_id)
        said = await self._fresh_line("meal_not_yet", MEAL_CHECK_FETCH_SECONDS)
        if not said and self.language == "zh-TW":
            try:
                said = await self._say(self._named(MEAL_NOT_YET))
            except Exception:
                log.warning("slot %s: Matcha could not say the meal_not_yet line", self.task_id, exc_info=True)
        if not said:
            log.warning("slot %s: the meal_not_yet line was not said; the wind-down line plays", self.task_id)
        for dose in self.doses:
            if self._to_prompt(dose) and self._waits_for_meal(dose):
                self.meal_postponed.add(dose["intk_id"])
                self.outcomes[dose["intk_id"]] = "meal_not_eaten"
        if any(self._to_prompt(dose) for dose in self.doses):
            self._meal_prompt()
            return
        self.meal_not_yet_said = bool(said)
        for dose in self.doses:
            self.outcomes.setdefault(dose["intk_id"], "already_resolved")
        self._end_chat_events()   # nothing was recorded: no hand-to-mouth news of the answer or of this line either
        self._go(WIND_DOWN)

    def _matcha_name(self) -> str | None:
        """The call name (the task payload's call_name) as Matcha says it: Chinese only (it drops Latin letters), in
        Simplified, in a Chinese slot; else None."""
        name = self.task.get("call_name")
        if self.language != "zh-TW" or not isinstance(name, str) or not CHINESE_NAME.fullmatch(name):
            return None
        return _simplified(name)

    def _named(self, lines: dict) -> str:
        """A dose-flow line for Matcha, with the patient's call name in front when Matcha can say it."""
        name = self._matcha_name()
        return f"{name}，{self._line(lines)}" if name else self._line(lines)

    def _search_timing(self, task):
        # 30 Nov 2026: a laptop constant did not change the server deadline. Use this visit's status payload.
        self.search_seconds = timing_seconds(task.get("search_seconds"), MEDICINE_SEARCH_TIMEOUT, 10, 300)
        self.medicine_call_seconds = max(1, min(self.search_seconds - 2,
            round(self.search_seconds * MEDICINE_CALL_SECONDS / MEDICINE_SEARCH_TIMEOUT)))
        elapsed = task.get("search_elapsed_seconds")
        if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
            self.medicine_search_since = self.clock.monotonic() - elapsed

    async def _searching(self):
        medicine = bool(self.doses) and not self._is_checkin_task()
        if self.fast_checkin and self.checkin_camera is not None:
            if not self.checkin_camera.done():
                return   # never open a second monitor while the wake's request is still in flight
            camera, self.checkin_camera = self.checkin_camera, None
            if not camera.cancelled():
                camera.result()   # the usual tick error handling; SEARCHING retries on the next tick
        await self._ensure_session("observe")
        # Arm the server deadline only when the camera is attached and ready. The handoff's quiet wait and
        # fallback share this one deadline (30 Nov 2026 review); even the status request's latency counts.
        if self.handoff and not self.entered:
            self.since = self.clock.monotonic()
        await self._advance("searching")
        now = self.clock.monotonic()
        starting = not self.entered
        if starting:
            self.entered = True
            if medicine and not self.handoff:
                self.since = now  # wake, greeting and monitor setup never shorten the wait
            self.next_scan_at = now
            self.next_search_clip_at = now + SEARCH_CLIP_INTERVAL
            if self.handoff:
                self.handoff_see_until = self.since + HANDOFF_SEE_SECONDS
            elif medicine and not self.resumed and self.retrying is None:   # then family's line, once seen
                await self._start_search_speech("dose_search")
            if self.fast_checkin and (CHECKIN_GREET_WHEN_SEEN or
                                     self._latest().get("identity_status") != "verified"):
                self.checkin_greeted = True
                await self._start_search_speech("checkin_greeting")
        timeout = self.search_seconds if medicine else SEARCH_TIMEOUT
        search_since = self.medicine_search_since if medicine and self.medicine_search_since is not None else self.since
        if starting:
            self.sweep_seconds = timeout - (now - search_since)
        if now - search_since >= timeout:
            if medicine:
                await self._patient_absent()
            else:
                await self._shutdown("not_found", status="not_found")
            return
        camera_unavailable = self.stream.camera.state == "unavailable"
        if camera_unavailable and not medicine:
            # The camera watchdog gave up (no new frame for 15 s after the camera stalled, recoveries included): end
            # the search now, as for any not_found, rather than look around blind for 10 minutes.
            log.warning("slot %s: the camera is unavailable; the search ends", self.task_id)
            await self._shutdown("camera_unavailable", status="not_found")
            return
        if await self._reintake_ending():
            await self._shutdown("not_found", status="not_found")
            return
        identity = None if camera_unavailable else self._latest().get("identity_status")
        if self.fast_checkin and (identity == "verified" or self.checkin_verified_at is not None):
            # Stop the absence deadline as soon as we see the face, even if the invitation is still playing.
            # Its playback has its own duration bound; polling here keeps stop and camera errors responsive.
            if self.checkin_verified_at is None:
                self.checkin_verified_at = now   # a stream adapter without frame timestamps
            await self._advance("in_progress")
            if self.search_speech is not None and not self.search_speech.done():
                return
            await self._stop_search_speech()
            self._go(CHECKIN)
            log.info("slot %s: check-in found the patient %.1f s after the lease "
                     "(camera started %.1f s, verified %.1f s, greeting %s)", self.task_id,
                     now - self.checkin_leased_at, self.checkin_camera_at - self.checkin_leased_at,
                     self.checkin_verified_at - self.checkin_leased_at,
                     "played" if self.checkin_greeted else "skipped")
            return
        if medicine and self.task.get("reason") != "family_call":
            await self._check_search_stranger(identity, now)
        if identity == "verified":
            if self.handoff:
                log.info("slot %s: handoff patient verified in view; no search scan", self.task_id)
                self.handoff = False
            await self._stop_search_speech()
            if medicine:
                await self._refresh_doses()
            # Stop the server's absence deadline before movement or further I/O.
            await self._advance("in_progress")
            self.medicine_search_since = None   # a later search (family said "not taken") has its own time
            await self._robot("hold_head")
            if self._is_checkin_task():
                self._go(CHECKIN)
                return
            # Restart recovery and "taken earlier in the app": re-read before any prompt.
            await self._await_earlier_requests()
            if not any(self._to_prompt(dose) for dose in self.doses):
                if self.awaiting:
                    self._after_last_dose()   # AWAIT_FAMILY: a dose waiting for family is no dose already taken
                else:
                    self._resolved_visit()
                return
            listen = await self._meal_check()
            self.index = 0
            self._go(MEAL_ANSWER if listen else MED_PROMPT)
            return
        if self.handoff:
            verifying = identity == "verifying" or (identity == "ambiguous" and self._latest().get("target_box"))
            if now < self.handoff_see_until or verifying:
                # OpenVINO may see the face before the landmark/identity rule completes, especially at 2 m.
                # Never sweep away from that face; the same 30 s not-found guard above still bounds this wait.
                return
            self.handoff = False   # keep since: the server's demo search clock has already been running
            log.info("slot %s: handoff patient not verified within %.1f s; falling back to SEARCHING",
                     self.task_id, HANDOFF_SEE_SECONDS)
            await self._start_search_speech("dose_search")
        if medicine:
            if (now - search_since >= self.medicine_call_seconds and not self.search_called
                    and (self.search_speech_line not in STRANGER_LINES
                         or self.search_speech is None or self.search_speech.done())):
                self.search_called = True
                await self._start_search_speech("medicine_invitation")
            if identity == "verifying":
                # Keep this pose for the second identity hit. Moving away from
                # the matching face would restart verification; the search time still ends the wait.
                self.next_scan_at = max(self.next_scan_at, now + 1.0)
            if (self.stranger_since is not None and not self.stranger_announced
                    and self.stranger_count < STRANGER_MAX_LINES):
                # 0.18.27: hold still while a face that is not the patient is being checked. Each sweep step is a
                # head move that holds up this loop, so the 3 s stranger count was reset at every step and the
                # not-the-patient line never played (live tests 30 Nov 18:09 and 22:11). The sweep goes on once the
                # line was said or the stranger left (_check_search_stranger clears stranger_since).
                self.next_scan_at = max(self.next_scan_at, now + 1.0)
        else:
            if not self.fast_checkin or self.search_speech is None or self.search_speech.done():
                await self._check_wrong_person(identity)
        if now >= self.next_scan_at:
            if medicine:
                log.info("slot %s: medicine scan %d at %.1f seconds", self.task_id,
                         self.scan_step, now - self.since)
                await self._robot("look_around", self.scan_step, self.sweep_seconds)
            else:
                if self.fast_checkin:
                    if self.checkin_move is not None:
                        if not self.checkin_move.done():
                            return
                        self.checkin_move.result()
                    self.checkin_move = asyncio.create_task(self._robot("look_around", self.scan_step))
                else:
                    await self._robot("look_around", self.scan_step)
            self.scan_step += 1
            # A medicine step has ended here (the loop waited for it): the head now stands still for the face checks.
            self.next_scan_at = (self.clock.monotonic() + MEDICINE_SCAN_HOLD_SECONDS if medicine
                                 else now + SCAN_INTERVAL)
        if now >= self.next_search_clip_at and (not self.fast_checkin or self.search_speech is None
                                               or self.search_speech.done()):
            self.next_search_clip_at = now + SEARCH_CLIP_INTERVAL
            await self._play("searching")

    async def _patient_absent(self):
        """A medicine visit whose patient is not seen: the server hears it, Reachy says how to call it back, and rests."""
        await self._stop_search_speech()
        await self._advance("not_found", {"reason": "medicine_patient_absent", "outcomes": self._outcome_detail()})
        # End observation at the cutoff, before speaking or sleeping.
        # Otherwise a late verification can make a skipped visit look found.
        await self._end_session()
        text = self._search_text("medicine_not_found")
        if not (await self._play_line("medicine_not_found", text)
                or await self._fresh_line("medicine_not_found", .5, text)):
            await self._say(text)
        await self._shutdown("medicine_patient_absent", status=None)

    def _reset_stranger(self):
        self.stranger_since = None
        self.stranger_clear_since = None
        self.stranger_last_seq = None
        self.stranger_last_at = None
        self.stranger_observation = None
        self.stranger_patient_at = float("-inf")
        self.stranger_announced = False
        self.stranger_count = 0

    def _stranger_in_view(self, now):
        latest, at = self._latest(), self.stream.latest_at
        line, seq = stranger_line(latest)
        return ((self.state == SEARCHING or line == "too_many_people" and self.state in (MED_PROMPT, WATCHING))
                and self.stream.camera.state == "ok"
                and at is not None and fresh_sighting(at, self.since, now)
                and stranger_seen(latest.get("identity_status"), latest, seq)
                and now - self.stranger_patient_at >= STRANGER_PATIENT_GRACE
                and self.stranger_last_at is not None
                and now - self.stranger_last_at <= STRANGER_FRESH_SECONDS)

    async def _check_search_stranger(self, identity, now):
        latest, at = self._latest(), self.stream.latest_at
        # A patient hint cancels the streak, even when its packet is no longer fresh.
        if identity in ("verifying", "verified") or latest.get("target_box"):
            self.stranger_patient_at = now
        fresh = (self.stream.camera.state == "ok" and at is not None
                 and fresh_sighting(at, self.since, now))
        if not fresh or (self.stranger_last_at is not None
                         and now - self.stranger_last_at > STRANGER_FRESH_SECONDS):
            self.stranger_since = self.stranger_clear_since = None
        if not fresh:
            return
        line, seq = stranger_line(latest)
        observation = (latest.get("frame_seq"), seq)
        if observation == self.stranger_observation:
            return   # polling/landmark replies cannot turn one recognition into three seconds of proof
        self.stranger_observation = observation
        positive = stranger_seen(identity, latest, seq)
        if positive:
            self.stranger_clear_since = None
            if self.stranger_last_seq is not None and seq <= self.stranger_last_seq:
                return
            self.stranger_last_seq, self.stranger_last_at = seq, at
            if not self._stranger_in_view(now):
                self.stranger_since = None
                return
            if self.stranger_since is None:
                self.stranger_since = at
            if (at - self.stranger_since < STRANGER_SECONDS or self.stranger_announced
                    or self.stranger_count >= STRANGER_MAX_LINES
                    or (self.search_speech is not None and not self.search_speech.done())):
                return
            self.stranger_announced = True
            self.stranger_count += 1
            log.info("slot %s: %s (%d of %d)", self.task_id, STRANGER_LINES[line], self.stranger_count,
                     STRANGER_MAX_LINES)
            await self._start_search_speech(line)
            if self.state != SEARCHING:
                await self._hear_out_search_speech()
        else:
            self.stranger_since = None
            self.stranger_last_at = at
            if self.stranger_clear_since is None:
                self.stranger_clear_since = at
            elif at - self.stranger_clear_since >= STRANGER_CLEAR_SECONDS:
                self.stranger_announced = False

    async def _hear_out_search_speech(self):
        """The steps of the medicine itself say one line at a time, inside their tick: so they wait for this one too,
        and it is cut once the patient is seen, or the camera or the server has something for the visit."""
        while self.search_speech is not None and not self.search_speech.done():
            await asyncio.wait({self.search_speech}, timeout=LIVE_POLL_SECONDS)
            latest = self._latest()
            if (self.stop_reason or latest.get("identity_status") == "verified" or latest.get("candidate")
                    or latest.get("recorded") or (latest.get("help_line") and not self.help_said)):
                await self._stop_search_speech()

    def _search_text(self, line_id):
        name = self.task.get("call_name") or self.task.get("patient_name")
        if self.language == "zh-TW":
            person = name or "您"
            return {"not_patient": (f"您不是{name}喔。請幫我叫{name}到我面前來吃藥。" if name else
                                    "您不是這次要吃藥的人喔。請幫我叫要吃藥的人到我面前來。"),
                    "too_many_people": (f"不好意思，人太多了，我看不清楚{name}。請其他人往後站一點，請{name}到我面前來吃藥。"
                                        if name else
                                        "不好意思，人太多了，我看不清楚。請其他人往後站一點，請要吃藥的人到我面前來。"),
                    "dose_search": f"吃藥的時間到了，我來找{person}吃藥。",
                    "demo_patient_call": f"{person}，請過來坐在鏡頭前面，我陪您吃藥。",
                    "medicine_invitation": "請過來坐在我面前，讓鏡頭看見您的臉，我陪您吃藥。",
                    "medicine_not_found": "我現在還找不到您。請過來坐在我面前，讓鏡頭看見您的臉，我陪您吃藥。"
                                          "我先休息一下，準備好了再叫小慈，我會起來繼續陪您吃藥。"}[line_id]
        person = name or "you"
        return {"not_patient": (f"You're not {name}. Please ask {name} to come in front of me to take the medicine."
                                if name else "You're not the person I'm looking for. Please ask them to come "
                                "in front of me to take their medicine."),
                "too_many_people": (f"Excuse me, there are too many people and I can't see {name} clearly. Everyone "
                                    f"else, please step back a little. {name}, please come in front of me to take "
                                    "your medicine." if name else
                                    "Excuse me, there are too many people and I can't see clearly. Please step back a "
                                    "little, and let the person who takes this medicine come in front of me."),
                "dose_search": f"It's time for your medicine. I've come to find {person}.",
                "demo_patient_call": f"{name + ', ' if name else ''}please come and sit in front of the camera.",
                "medicine_invitation": "Please come and sit in front of me so the camera can see your face. "
                                       "I'll help you take your medicine.",
                "medicine_not_found": "I still can't find you. Please come and sit in front of me so the camera "
                                      "can see your face, and I'll help you take your medicine. "
                                      "I'll rest for now. When you're ready, call Xiao Ci and I'll wake up "
                                      "to continue helping you with your medicine."}[line_id]

    async def _start_search_speech(self, line_id):
        """Search speech never blocks face checks, the deadline or head scanning."""
        await self._stop_search_speech()
        stopped = threading.Event()
        self.search_speech_stop = stopped
        self.search_speech_line = line_id
        self.search_speech = asyncio.create_task(self._search_say(line_id, stopped))
        await asyncio.sleep(0)

    async def _search_say(self, line_id, stopped):
        if line_id == "checkin_greeting":
            await self._checkin_search_say(stopped)
            return
        text = self._search_text(line_id)
        try:
            # The generic invitation has no patient name: play its saved copy
            # immediately even while a background refresh holds the fetch lock.
            # Per-patient audio still needs validation before it can be played.
            path = self.lines.kept(line_id) if self.lines and line_id == "medicine_invitation" else None
            fetched = "failed"
            if path is None and self.lines:
                try:
                    fetched = await asyncio.wait_for(self.lines.fetch(line_id),
                                                     NOT_PATIENT_FETCH_SECONDS if line_id in STRANGER_LINES
                                                     else min(.5, DOSE_SEARCH_FETCH_SECONDS))
                except Exception:
                    pass
            if path is None and self.lines and fetched in ("kept", "unchanged"):
                path = self.lines.kept(line_id)
            if path is None:
                # Cancellation discards late synthesis before it can play.
                name = self._matcha_name()
                if line_id == "dose_search" and (not name or self.language != "zh-TW"):
                    audio = None
                else:
                    text = {"not_patient": text, "too_many_people": text,
                            "dose_search": DOSE_SEARCH.format(name=name or "您"),
                            "demo_patient_call": f"{name + '，' if name else ''}请过来坐在镜头前面，我陪您吃药。",
                            "medicine_invitation": text,
                            "medicine_not_found": text}[line_id]
                    audio = await self.run_blocking(self.speaker.synth, text) if self.speaker else None
                if audio is None:
                    if line_id == "dose_search" and not stopped.is_set():
                        await self._play("reminder" if self.task.get("reason") == "missed_retry" else "wake_greeting")
                    elif line_id == "medicine_invitation" and not stopped.is_set():
                        await self._play("searching")
                    return
            else:
                audio = None
            if line_id in STRANGER_LINES and not self._stranger_in_view(self.clock.monotonic()):
                return   # the patient may have appeared while the line was being fetched/synthesized
            self._about_to_say(text)

            def play():
                if stopped.is_set():
                    return False
                if path is not None:
                    return self.robot.play_clip(path, True, stopped.is_set)
                from medcare_reachy.bridge.speech import write_wav
                handle, filename = tempfile.mkstemp(prefix="medcare-search-", suffix=".wav")
                os.close(handle)
                try:
                    write_wav(Path(filename), *audio)
                    return self.robot.play_clip(Path(filename), True, stopped.is_set)
                finally:
                    Path(filename).unlink(missing_ok=True)

            await self._speak(play)
        except Exception:
            log.exception("slot %s: search line %s unavailable", self.task_id, line_id)
            if line_id == "dose_search" and not stopped.is_set():
                await self._play("reminder" if self.task.get("reason") == "missed_retry" else "wake_greeting")
            elif line_id == "medicine_invitation" and not stopped.is_set():
                await self._play("searching")

    async def _checkin_search_say(self, stopped):
        """The generic greeting uses the same saved voice and listener hold as before, but owns its playback
        beside the search. Measure the actual audio before playing (including the Matcha fallback), so a hung
        player cannot hold verification forever. A healthy line always finishes; only shutdown or a playback
        fault stops it. Synthesis is bounded separately and a late worker result can never start playback."""
        text = self._line(CHECKIN_GREETING)

        async def play(path, seconds):
            if stopped.is_set():
                return False
            self._about_to_say(text)
            try:
                return await asyncio.wait_for(self._speak(self.robot.play_clip, path, True, stopped.is_set),
                                              seconds + 1.0)
            except asyncio.TimeoutError:
                stopped.set()
                await self._robot("stop_clip")
                self.stop("checkin_greeting_timeout")   # no chat may speak over a faulty player
                return False

        try:
            path = self.lines.kept("checkin_greeting") if self.lines else None
            if path is not None:
                samples, rate = await self.run_blocking(read_wav, path)
                if await play(path, len(samples) / rate):
                    return
        except Exception as error:
            log.warning("slot %s: the kept checkin_greeting line could not be played (%s); Reachy says it itself",
                        self.task_id, type(error).__name__)
        if stopped.is_set() or self.speaker is None:
            return
        try:
            audio = await asyncio.wait_for(self.run_blocking(self.speaker.synth, text), SPEECH_CLIP_SECONDS)
            if audio is None or stopped.is_set():
                return
            from medcare_reachy.bridge.speech import write_wav
            handle, filename = tempfile.mkstemp(prefix="medcare-search-", suffix=".wav")
            os.close(handle)
            try:
                write_wav(Path(filename), *audio)
                await play(Path(filename), len(audio[0]) / audio[1])
            finally:
                Path(filename).unlink(missing_ok=True)
        except Exception:
            log.warning("slot %s: check-in greeting unavailable", self.task_id, exc_info=True)

    async def _stop_search_speech(self):
        speech, self.search_speech = self.search_speech, None
        self.search_speech_line = None
        if self.search_speech_stop is not None:
            self.search_speech_stop.set()
            self.search_speech_stop = None
        if speech is not None and not speech.done():
            speech.cancel()
            try:
                await speech
            except asyncio.CancelledError:
                pass
            await self._robot("stop_clip")

    async def _await_earlier_requests(self) -> None:
        """A resumed task (`resumed`): its doses sent to family before the restart (pending_confirmation, with no
        outcome in this process yet) are not prompted again and not called already taken: they wait for family's
        answer after the slot's other doses (AWAIT_FAMILY), when the task has a request on the server. Each is read by
        the task's newest request when that holds it (its id), else (None, _poll_family) by the task's newest each poll
        when that holds it, and by its status on the server (_dose_answers). A request that cannot be read: they wait
        all the same, until a poll finds no request on this task. With no request on this task (the app's own, a tap
        in the app) they stay already resolved, as before."""
        filed = [dose["intk_id"] for dose in self.doses if dose.get("intake_stats") == "pending_confirmation"
                 and dose["intk_id"] not in self.outcomes and dose["intk_id"] not in self.awaiting]
        if not self.resumed or not filed:
            return
        found = await self._newest_request()
        if isinstance(found, dict) and not found.get("confirmation_id"):
            self.outcomes.update(dict.fromkeys(filed, "already_resolved"))   # {"status": "none"}: not this task's
            return
        held = (found.get("intk_ids") or []) if isinstance(found, dict) else []
        log.info("slot %s: dose(s) %s were sent to family before the restart; Reachy waits for their answer",
                 self.task_id, filed)
        for intk_id in filed:
            self.awaiting[intk_id] = str(found["confirmation_id"]) if intk_id in held else None
            self.outcomes[intk_id] = "needs_confirm"

    async def _med_prompt(self):
        if not self.entered:
            # Re-read right before prompting: never prompt a dose that became taken,
            # pending_confirmation or skipped (restart recovery, app or caregiver action), nor, after family's "not
            # taken", any other dose. An outcome the dose already has (family's answer) stays.
            await self._refresh_doses()
            while self.index < len(self.doses) and not self._to_prompt(self.doses[self.index]):
                self.outcomes.setdefault(self.doses[self.index]["intk_id"], "already_resolved")
                self.index += 1
            if self.index >= len(self.doses):
                self._after_last_dose()
                return
            self.entered = True
        dose = self.doses[self.index]
        try:
            await self._ensure_session("dose", dose["intk_id"])
        except BusyOtherClient:
            raise
        except DoseRefused as exc:
            await self._refused(dose, exc)   # said instead of the prompt
            return
        except SessionLost:
            # The server refused this dose (resolved elsewhere, no pills left, deactivated).
            await self._refresh_doses()
            self.outcomes[dose["intk_id"]] = "unavailable" if self._unresolved(dose) else "already_resolved"
            self._next_dose()
            return
        latest = self._latest()
        if await self._dose_result(dose, latest) or latest.get("candidate"):
            return
        identity = latest.get("identity_status")
        if identity != "verified":
            # Never prompt anyone the server has not verified in this session.
            await self._check_search_stranger(identity, self.clock.monotonic())
            await self._check_wrong_person(identity)
            waited = self.clock.monotonic() - self.since
            if waited >= self.search_seconds or await self._reintake_ending():
                for later in self.doses[self.index:]:
                    self.outcomes.setdefault(later["intk_id"], "not_verified")
                await self._patient_absent()
            elif waited >= self.medicine_call_seconds and not self.search_called:
                # 5 Dec 2026: five visits found the patient, lost the face here and ended without a word
                self.search_called = True
                await self._family_line("medicine_invitation", self._search_text("medicine_invitation"))
            return
        if self.retry_intro_pending:
            self.retry_intro_pending = False
            await self._family_line("family_not_taken", self._named(FAMILY_NOT_TAKEN))
            # Keep ticking the same dose session throughout the gap; a result takes
            # precedence over the medicine prompt, including an unfinished candidate.
            self.prompt_at = self.clock.monotonic() + FAMILY_RETRY_PROMPT_GAP_SECONDS
            return
        if self.clock.monotonic() < self.prompt_at:
            return   # keep detecting during the meal pause or the family-retry pause
        await self._robot("hold_head")
        position = self.index + 1
        await self._fetch_med_clip(dose, position)
        latest = self._latest()
        if (await self._dose_result(dose, latest) or latest.get("candidate")
                or latest.get("identity_status") != "verified" or self.stop_reason is not None):
            return
        subtitles.show(self.robot, (dose.get("prompt") or {}).get(self.language, ""))   # the clip that names it
        await self._speak(self.clips.play_med_prompt, dose.get("med_id"), position)
        if self._may_listen():
            await self._play("say_when_done")
        self._go(WATCHING)
        if self.meal_answer:   # the meal question's answer may come late: the listener waits for it (_sync_voice)
            self.meal_answer = False
            self.listen_at = self.since + MEAL_CLAIM_HOLD_SECONDS
            log.info("slot %s: the watch listens for the claim only after %.0f s (the meal question's answer)",
                     self.task_id, MEAL_CLAIM_HOLD_SECONDS)

    async def _fetch_med_clip(self, dose: dict, position: int) -> None:
        """Reachy names the medicine it asks for: the server's spoken prompt for this medicine and its position in
        the slot (「請現在吃第一種藥，Adapalene。」, services/med_clips.py), fetched once and kept beside the other
        clips; a kept clip is checked against the server's key, so a renamed medicine gets a new one. Best effort:
        without a clip (no server voice, a failure, an older server) the generic prompt plays, never a guessed
        name. At most MED_CLIP_FETCH_SECONDS, so the prompt is never long delayed."""
        med_id = dose.get("med_id")
        if med_id is None or not callable(getattr(self.app, "med_clip", None)):
            return
        try:
            key = self.clips.med_clip_key(med_id, position)
            found = await asyncio.wait_for(self.app.med_clip(med_id, position, self.language, key),
                                           MED_CLIP_FETCH_SECONDS)
        except Exception as exc:   # asyncio.TimeoutError included: the prompt goes on without the name
            log.warning("slot %s: no spoken prompt for medicine %s (%r)", self.task_id, med_id, exc)
            return
        if found is None or found == "unchanged":
            return
        data, new_key = found
        try:
            await self.run_blocking(self.clips.save_med_clip, med_id, position, data, new_key)
            log.info("slot %s: spoken prompt for medicine %s (position %d) kept", self.task_id, med_id, position)
        except Exception:
            log.exception("slot %s: the spoken prompt for medicine %s could not be kept", self.task_id, med_id)

    async def _file_event(self, dose: dict, outcome: str, latest: dict) -> None:
        """A watched dose ended without a result: family get the camera's clip of it and the AI's reading from the
        server (POST /tasks/{id}/event, services/dose_event.py). Best effort, never raises."""
        if not callable(getattr(self.app, "task_event", None)):
            return
        evidence = {"said_done": self.done_at is not None, "phrase": self.done_word,
                    "degraded": bool(latest.get("degraded")), "landmark_fps": latest.get("landmark_fps"),
                    "seconds_watched": round(self.clock.monotonic() - self.since, 1), **self._mood_evidence()}
        try:
            await self.app.task_event(self.task_id, dose["intk_id"], outcome, evidence)
            log.info("slot %s: dose %s %s: family get the clip", self.task_id, dose["intk_id"], outcome)
        except Exception as exc:
            log.warning("slot %s: the %s event of dose %s was not filed (%r)", self.task_id, outcome,
                        dose["intk_id"], exc)

    async def _watching(self):
        dose = self.doses[self.index]
        try:
            await self._ensure_session("dose", dose["intk_id"])   # re-created after a lost session
        except DoseRefused as exc:
            # e.g. the patient took this medicine in the app meanwhile; retrying would only be refused again.
            await self._refused(dose, exc)
            return
        latest = self._latest()
        now = self.clock.monotonic()
        self._note_done(now)
        if self.done_at is not None:
            await self.watch_chat.stop()
        await self._answer_utterance()
        await self._follow_face(latest, now)
        if await self._dose_result(dose, latest):
            return
        candidate = latest.get("candidate")
        if self.done_at is not None and not self.thanked:
            # The claim is heard: 「謝謝您！」 at once, then the camera's moment (DONE_GRACE) and the request.
            self.thanked = True
            try:
                await self._play("thanks")
            except Exception:   # a courtesy: a play error never ends the task or loses the request
                log.exception("slot %s: the claim's thanks failed", self.task_id)
        await self._check_wrong_person(latest.get("identity_status"))
        if candidate:
            return   # an event is still being verified; let the server finish it
        if self.done_at is not None:
            if now - self.done_at >= DONE_GRACE:
                await self._patient_claim(dose, latest)
            return   # the patient says they finished: give the camera a moment to resolve the dose first
        if self._may_listen() and self.voice.take_refusal(self.since):
            # 4 Dec 2026: one encouragement per dose, then ask family to help. Camera results and finished words
            # above still win; refusing never confirms intake or closes the dose on the server. _file_event is
            # best effort, including an older server's 422 for patient_refused, just as for a dose left pending.
            intk_id = dose["intk_id"]
            self.refusals[intk_id] = self.refusals.get(intk_id, 0) + 1
            if self.refusals[intk_id] == 1:
                await self._family_line("refuse_encourage", self._line(REFUSE_ENCOURAGE))
            else:
                self.outcomes[intk_id] = "refused"
                await self._file_event(dose, "patient_refused", latest)
                await self._family_line("retry_limit", self._line(RETRY_LIMIT))
                self._next_dose()
            return
        if self.watch_chat.task is None:   # never over 小慈's answer to the patient
            await self._check_search_stranger(latest.get("identity_status"), now)
        if self._walked_away(latest.get("identity_status"), now):
            self.outcomes[dose["intk_id"]] = "left_pending"
            await self._file_event(dose, "patient_left", latest)
            self._next_dose()
            return
        if self.help_at is None and now - self.since >= WATCH_TIMEOUT:
            self.help_at = now
            await self._play("help")
        elif self.help_at is not None and now - self.help_at >= HELP_TIMEOUT:
            self.outcomes[dose["intk_id"]] = "left_pending"
            await self._file_event(dose, "not_seen", latest)
            self._next_dose()

        if self.state == WATCHING:
            self.watch_chat.poll()

    async def _dose_result(self, dose: dict, latest: dict) -> bool:
        """Handle early intake exactly as intake after a prompt; hold any prompt
        while the detector is still deciding. Only the server records a dose."""
        recorded = latest.get("recorded")
        if recorded and recorded.get("status", "taken") == "taken":
            await self.watch_chat.stop()
            self.outcomes[dose["intk_id"]] = "recorded"
            if self.state == MED_PROMPT:
                await self._intake_said("intake_high")
            elif not self.thanked:   # once per prompt: a claim heard first has been thanked already
                await self._play("thanks")
            self._next_dose()
            return True
        candidate = latest.get("candidate")
        if candidate and candidate.get("ready"):
            await self.watch_chat.stop()
            await self._needs_confirm(dose, candidate, latest)
            return True
        return False

    async def _needs_confirm(self, dose: dict, candidate: dict, latest: dict):
        source = self._confirm_source(dose, latest)
        evidence = {"event_id": candidate.get("event_id"), "decision": candidate.get("decision"),
                    "confidence": candidate.get("confidence"), "frame_seq": candidate.get("frame_seq"),
                    "degraded": bool(latest.get("degraded")), "landmark_fps": latest.get("landmark_fps"),
                    "said_done": self.done_at is not None, **self._mood_evidence()}
        await self._confirm(dose, source, evidence, intake_line(candidate.get("confidence")))

    async def _patient_claim(self, dose: dict, latest: dict):
        """Heard "I finished" but the camera resolved nothing: a caregiver checks the pill box (intake_low)."""
        evidence = {"said_done": True, "phrase": self.done_word, "camera": "no_event",
                    "degraded": bool(latest.get("degraded")), "landmark_fps": latest.get("landmark_fps"),
                    **self._mood_evidence()}
        await self._confirm(dose, "patient_claim", evidence, "intake_low")

    async def _confirm(self, dose: dict, source: str, evidence: dict, line_id: str):
        request_id = None   # the request's id, which AWAIT_FAMILY reads family's answer by (None: the task's newest)
        try:
            filed = await self.app.confirmation(self.task_id, dose["intk_id"], source, evidence)
            if isinstance(filed, dict) and filed.get("confirmation_id"):
                request_id = str(filed["confirmation_id"])
        except DoseRefused as exc:
            # Family is never asked to confirm a refused dose. When the patient said they finished or the camera
            # saw a hand-to-mouth event (dose_too_soon, daily_max_reached), the server alerts family to a possible
            # double dose itself: nothing more to file.
            await self._refused(dose, exc)
            return
        except SessionLost:
            # A retried POST that already succeeded, or the dose was resolved elsewhere.
            await self._refresh_doses()
            if dose.get("intake_stats") != "pending_confirmation":
                self.outcomes[dose["intk_id"]] = ("already_resolved" if not self._unresolved(dose)
                                                  else "confirmation_rejected")
                self._next_dose()
                return
        self.outcomes[dose["intk_id"]] = "needs_confirm"
        self.awaiting[dose["intk_id"]] = request_id   # after the slot's last dose: AWAIT_FAMILY
        asks = bool(self.task.get("patient_answers") and request_id and self._may_listen())
        said = await self._intake_said("intake_mid" if asks and line_id == "intake_high" else line_id)
        if asks and said:
            self.dose_asked = 1
            self._go(DOSE_ANSWER)
        else:
            self._next_dose()

    async def _dose_answer(self):
        """A patient with no family linked confirms their own dose aloud (29 Dec 2026, the user: no touch needed). The
        request is filed and the line after the dose (task["lines"]) asked whether the medicine went down; the "dose"
        listener hears the answer as after the meal question, only from the patient in view (_accept_segment). Yes: the
        server records the dose and Reachy cheers. No: the same dose again, at most FAMILY_RETRY_LIMIT times. Unclear or
        silent: asked once more, then the request stays open (AWAIT_FAMILY), as when family do not answer."""
        await self._watch()   # the dose's session ends: its candidate has been asked about
        answer = self._question_answer()
        if answer is None:
            return
        if answer == "none":
            if self.dose_asked == 1 and self._may_listen():
                self.dose_asked = 2
                self.voice.set_active(False, mode="dose")   # a new question: the words heard before do not answer it
                await self._family_line("confirm_with_caregiver", "")
                self._go(DOSE_ANSWER)
            else:
                self._dose_answered()
            return
        dose = self.doses[self.index]
        intk_id = dose["intk_id"]
        told = await self.app.patient_answer(self.task_id, self.awaiting[intk_id], answer)
        resolution = (told or {}).get("resolution")
        log.info("slot %s: the patient answered %s for dose %s: %s", self.task_id, answer, intk_id, resolution)
        if resolution is None:   # family were linked meanwhile: theirs to answer
            self._dose_answered()
            return
        self.awaiting.pop(intk_id)
        if resolution == "denied":
            self.reintakes[intk_id] = self.reintakes.get(intk_id, 0) + 1
            if self.reintakes[intk_id] <= FAMILY_RETRY_LIMIT:
                del self.outcomes[intk_id]
                await self._family_line("family_not_taken", self._named(FAMILY_NOT_TAKEN))
                self._end_chat_events()
                self._go(MED_PROMPT)
                return
            self.outcomes[intk_id] = "left_pending"
            await self._family_line("retry_limit", self._line(RETRY_LIMIT))
        elif resolution == "confirmed":
            self.outcomes[intk_id] = "patient_confirmed"
            if not self.awaiting and not any(self._to_prompt(later) for later in self.doses[self.index + 1:]):
                await self._family_confirmed()
                return
            await self._play("thanks")
        else:   # overdose protection refused it: "please don't take it again for now"
            self.outcomes[intk_id] = "family_expired"
            await self._family_line("family_no_answer", self._line(FAMILY_NO_ANSWER))
        self._dose_answered()

    def _dose_answered(self) -> None:
        self._end_chat_events()   # the patient faced Reachy and talked: no hand-to-mouth news of that time
        self._next_dose()

    async def _intake_said(self, line_id: str) -> bool:
        """What Reachy says once a dose went to family (CONTRACT2 of 19 Oct 2026): `line_id` (intake_line, or
        intake_low for a patient claim), intake_high after the cheer of family's "taken" (_cheer). The line's kept
        copy in the live voice, else Matcha with the same words in a Chinese slot, else (an English slot without the
        copy, no voice, a failed synthesis: logged) for intake_low the manifest's confirm_with_caregiver as before,
        and for intake_mid and intake_high 「謝謝您！」 unless the claim's thanks was said: never "I can't be sure you
        took it" after a cheer. Never the slot's end; a stop during the cheer says nothing more. True when the line's
        own words were said."""
        log.info("slot %s: the dose went to family; Reachy says %s", self.task_id, line_id)
        if line_id == "intake_high":
            await self._cheer()
            if self.stop_reason is not None:
                return False
        text = self._line(self._own_words(line_id) or INTAKE_LINES[line_id])
        if await self._play_line(line_id, text):
            return True
        if self.language == "zh-TW":
            try:
                if await self._say(text):
                    return True
            except Exception:
                log.warning("slot %s: Matcha could not say the %s line", self.task_id, line_id, exc_info=True)
        if line_id == "intake_low":
            await self._play("confirm_with_caregiver")
        elif not self.thanked:
            await self._play("thanks")
        return False

    # ── overdose protection ──────────────────────────────────────────────
    async def _refused(self, dose: dict, exc: DoseRefused) -> None:
        """The server refused this dose: say why, then go on as after any dose. The dose stays as the server has it
        (pending, or missed for good); its outcome is the refusal code. Never retried in this task."""
        log.info("slot %s: dose %s refused: %s", self.task_id, dose["intk_id"], exc.detail)
        self.outcomes[dose["intk_id"]] = exc.detail
        await self._explain(dose["intk_id"], exc.speech_text, exc.clip)
        self._next_dose()

    async def _stream_refused(self, exc: DoseRefused) -> None:
        """A refusal from the frame stream: with on-robot vision the server commits a dose while handling an upload.
        It concerns the attached session's dose; one Reachy has already moved on from is left as it was."""
        intk_id = exc.intk_id if exc.intk_id is not None else (self.monitor_key or (None, None))[1]
        current = (self.doses[self.index] if self.state in (MED_PROMPT, WATCHING) and self.index < len(self.doses)
                   else None)
        if current is None or current["intk_id"] != intk_id:
            log.warning("slot %s: dose %s refused (%s) after Reachy moved on", self.task_id, intk_id, exc.detail)
            return
        await self._refused(current, exc)

    async def _explain(self, intk_id: int, text: str | None, clip: dict | None = None) -> None:
        """Say the server's sentence once per dose in a task, and only to a patient who is there: seen verified within
        AWAY_TIMEOUT, or who has just said they finished. In the live voice when the refusal carries its `clip`
        (_say), else with Matcha. Best effort: no voice, no sentence or a failed synthesis leaves Reachy silent, never
        stops the slot."""
        silent = self.speaker is None or not self.speaker.available
        if intk_id in self.explained or not text or (silent and clip is None):
            return
        self.explained.add(intk_id)
        now = self.clock.monotonic()
        if self.done_at is None and (self.seen_at is None or now - self.seen_at >= AWAY_TIMEOUT):
            log.info("slot %s: the patient isn't here to hear why dose %s was refused", self.task_id, intk_id)
            return
        try:
            await self._say(text, clip=clip)
        except Exception:
            log.exception("slot %s: could not say why dose %s was refused", self.task_id, intk_id)

    async def _checkin(self):
        """The companion session (spec 2026-10-12 companion 4.1), one controller for both chats. On entering it the
        camera stays on (`_watch`: the observe session, at COMPANION_CAPTURE_FPS), then the live chat runs
        (`_live_checkin`; Reachy says the server's opening line in its own voice) or today's chat: the patient's
        words become text on the robot; the server answers.

        Each turn carries how long hearing it took, and each of Reachy's lines is followed by how long it took to
        arrive and to speak (milliseconds, for the patient's conversation history).

        There is no time limit. Today's chat ends on a goodbye or a risk (the server's answer says so), a stop, the
        patient's microphone consent withdrawn (the heartbeat: at once, reason "stopped", outcome
        microphone_withdrawn), a medicine task falling due (medicine_due: Reachy says MEDICINE_LINE, reason
        "medicine") or the rest rule (`_resting`: REST_LINE, reason "patient_left"). A turn is always handled first:
        words the patient finished saying go to the server and Reachy says the answer (a risk or a goodbye then
        decides), and the medicine ending waits while the listener hears or holds the patient's words, at most
        MEDICINE_WAIT_SECONDS after medicine_due.
        """
        if not self.entered:
            self.entered = True
            self.companion_since = self.clock.monotonic()
            self.stream.set_max_fps(COMPANION_CAPTURE_FPS)
            if self.wake_call:
                self.checkin_camera = asyncio.create_task(self._watch())
                await asyncio.sleep(0)   # camera attachment and socket setup overlap the same wake move
            else:
                await self._watch()
            if not (self._may_go_live() and await self._live_checkin()):
                await self._open_chat()
            return
        if self.chat_id is None:
            self._after_checkin()
            return
        self._keep_chat_follow()   # the face following's task goes on (a new one on this loop when it ended)
        await self._watch()   # a camera session the server lost is opened again
        self._check_wake_waiver(self.clock.monotonic())
        if not self.task.get("microphone"):
            log.warning("slot %s: microphone consent withdrawn; today's chat stops", self.task_id)
            await self._close_chat("stopped", outcome="microphone_withdrawn")   # /end has no microphone reason
            return
        heard = None
        if self.voice is not None:
            await self._answer_pause()
            self._note_heard()
            heard = self.voice.take_utterance_with_metrics()
        if heard:
            text, metrics = heard
            sent = self.clock.monotonic()
            try:
                answer = await self._send_turn(text, metrics)
            except SessionLost:
                await self._close_chat("stopped")
                return
            stats = {"round_trip_ms": _ms(self.clock.monotonic() - sent)}
            if answer.get("risk") or answer.get("end"):   # the face following holds through the help or last line
                self.follow_hold = "the help line is said" if answer.get("risk") else "the closing line is said"
            try:
                await self._say(answer.get("speech_text"), stats, lively=not answer.get("risk"),
                                clip=answer.get("clip"))
            finally:
                self.follow_hold = None
            self.last_spoke = self.clock.monotonic()
            await self._send_playback(answer.get("reply_turn_id"), stats)
            if answer.get("end"):
                await self._close_chat("risk" if answer.get("risk") else "goodbye")
            return
        now = self.clock.monotonic()
        if self.medicine_wanted:
            if self._listener_idle() or now - self.medicine_at >= MEDICINE_WAIT_SECONDS:
                await self._end_companion("medicine", MEDICINE_LINE)
            return   # else the patient's words go to the server first, at a later tick
        if CHECKIN_SILENCE is not None and now - self.last_spoke >= CHECKIN_SILENCE:
            await self._close_chat("silence")
        elif self._resting(now):
            await self._end_companion("patient_left", REST_LINE)

    def _discard_wake_audio(self) -> None:
        """No live handover will follow: stop retaining the idle listener's audio. Taking an already transferred
        buffer is harmless, so every terminal path can also clean up a wake that ended before the chat opened."""
        if self.wake_call and not self.wake_listening:
            take = getattr(self.voice, "take_wake_audio", None)
            if callable(take):
                take()

    async def _start_speech_wobble(self, chat_id) -> None:
        """Once per chat, just before its voice plays; retain the worker so cancellation cannot enable it late."""
        if (not self.speech_wobble or self.wobble_start is not None or self.wobble_stopped
                or self.stop_reason or self.done or self.state != CHECKIN):
            return
        self.wobble_start = asyncio.create_task(self._robot("enable_speech_wobble", chat_id))
        await asyncio.shield(self.wobble_start)

    async def _stop_speech_wobble(self, why) -> None:
        """Every ending drains an in-flight enable before resetting offsets, before any cleanup goto."""
        self.wobble_stopped = True
        if self.wobble_start is not None:
            if self.wobble_stop is None:
                async def stop():
                    await asyncio.shield(self.wobble_start)
                    await self._robot("disable_speech_wobble", why)
                self.wobble_stop = asyncio.create_task(stop())
            await asyncio.shield(self.wobble_stop)

    async def _open_chat(self) -> None:
        """Today's chat: POST /conversations, then Reachy's opening line. A wake call's chat (0.18.6) may open with the
        help line with end and risk (the words said with the name screened as a risk): said still, then the chat ends
        as risk; or with the repeat line (end false: Reachy listens as usual), or wake_ack."""
        self._discard_wake_audio()
        try:
            opened = await self.app.conversation_start(self.task_id, self.language, companion=True)
        except (NotAuthorised, RequestRejected, SessionLost) as exc:
            log.warning("slot %s: check-in unavailable (%s)", self.task_id, exc)
            self.outcomes["checkin"] = "unavailable"
            self._after_checkin()
            return
        self.chat_id = opened["conversation_id"]
        self.wobble_start, self.wobble_stop, self.wobble_stopped = None, None, False   # new text conversation
        if self.wake_call and self.wake_move is not None:
            await self.wake_move.wait()   # the text fallback must not speak during the wake either
        await self._checkin_hold_head()
        self._start_chat_follow()   # placement is ready, or the follower takes over the measured pose
        stats: dict = {}
        risk, end = bool(opened.get("risk")), bool(opened.get("end"))
        if risk or end:   # the face following holds through the help or last line, as after a turn
            self.follow_hold = "the help line is said" if risk else "the closing line is said"
        try:
            await self._start_speech_wobble(self.chat_id)
            await self._say(opened.get("speech_text"), stats, lively=not risk, clip=opened.get("clip"))
        finally:
            self.follow_hold = None
        self.last_spoke = self.clock.monotonic()
        await self._send_playback(opened.get("reply_turn_id"), stats)
        if end:
            await self._close_chat("risk" if risk else "goodbye")

    async def _live_checkin(self) -> bool:
        """The live chat (spec F2). False when this robot app can't hold one: today's chat runs instead.

        One microphone reader: the speech listener is suspended for the whole chat and resumed after it, also when the
        chat fails or is stopped. The server stores the conversation and ends it. A live chat that falls back starts
        again as a new one (live_again.LiveAgain decides; _live_starts_again). When it may not, today's chat goes on:
        in the same conversation when the server already made one (Reachy says nothing new, it simply listens), else
        in a new one; the silence limit (CHECKIN_SILENCE) then counts from the fallback. A stop() wins over all of it.

        outcomes["live"] says how the live chat went: "ended" (it ended; outcomes["checkin"] has its reason), the
        fallback's reason, the robot's own reason to cut it short ("stopped", "microphone_withdrawn", or the
        companion's "patient_left" / "medicine" when the chat did not end after Reachy's closing line), or
        "unsupported".
        """
        chat = self._new_live_chat(self.wake_call)
        if chat is None:
            self.outcomes["live"] = "unsupported"
            return False
        await self._checkin_hold_head()
        if self.voice is not None:
            await self.run_blocking(self.voice.suspend)
            take = getattr(self.voice, "take_wake_audio", None)
            if callable(take):
                audio = take()
                if self.wake_call:
                    chat.wake_audio = audio
        again = LiveAgain()
        try:
            while True:
                if self.stop_reason:   # stop() landed while the microphone was handed over: no chat
                    kind, reason, conversation_id = "cut", "stopped", None
                    break
                self._start_chat_follow()   # placement is ready, or the follower takes over the measured pose
                began = self.clock.monotonic()
                kind, reason, conversation_id = await self._run_live(chat)
                if kind != "fallback" or not await self._live_starts_again(again, reason, conversation_id, began):
                    break
                chat = self._new_live_chat(wake=False)   # the call by name was answered: it opens as any chat
        finally:
            if self.voice is not None:
                self.voice.resume()
        if self.stop_reason:
            kind, reason = "cut", "stopped"
        if self.wake_call and self.wake_move is not None and self.wake_move.task.done():
            await self.wake_move.wait()
        if kind == "fallback":
            self._discard_wake_audio()
            log.info("slot %s: the live chat fell back (%s); today's chat goes on", self.task_id, reason)
            self.outcomes["live"] = reason
            self.since = self.last_spoke = self.clock.monotonic()
            if conversation_id:
                self.chat_id = conversation_id
                self._start_chat_follow()   # today's chat goes on where the live chat was: so does the following
            else:
                await self._open_chat()
            return True
        self.outcomes["live"] = "ended" if kind == "ended" else reason
        self.outcomes["checkin"] = reason
        self._after_checkin()
        return True

    async def _live_starts_again(self, again: LiveAgain, reason: str, conversation_id: str | None,
                                 began: float) -> bool:
        """After a live chat that began at `began` fell back: wait, and True when a new one can start now. The
        conversation the server kept open for today's chat is then ended."""
        pause = again.pause(reason, self.clock.monotonic() - began)
        while pause is not None and not self.stop_reason:
            log.warning("slot %s: the live chat dropped (%s); a new one starts in %s s", self.task_id, reason, pause)
            await asyncio.sleep(pause)
            await self._watch()   # the camera session may have gone with the connection
            if self._may_go_live() and not self.stop_reason:
                if conversation_id:
                    try:
                        await self.app.conversation_end(conversation_id, "stopped")
                    except BridgeError as exc:
                        log.warning("slot %s: could not close the dropped chat (%s)", self.task_id, exc)
                self.wobble_start, self.wobble_stop, self.wobble_stopped = None, None, False   # a new conversation
                return True
            pause = again.pause(reason, 0.0)
        return False

    def _new_live_chat(self, wake: bool):
        """A LiveChat with everything this session gives it; None when this robot app can't hold one."""
        chat = self.live_chat(self.app, self.robot, self.speaker, speech_models_dir(self.voice))
        if chat is None:
            return None
        chat.start_speech_wobble = self._start_speech_wobble
        chat.stop_speech_wobble = self._stop_speech_wobble
        chat.gestures = self.gestures   # the settings page's check-in gestures switch (LiveChat reads it per block)
        chat.petting_allowed = lambda: (
            self.task.get("microphone", False) and not self.stop_reason
            and self.live is chat and not self.live_ending)
        chat.mood = self.mood           # the multimodal emotion engine, for the server's emotion tool request
        chat.lines = self.lines         # the kept copies of Reachy's lines in the live voice (LiveChat._start_say)
        chat.wake_move = self.wake_move if self.wake_call else None
        chat.wake_ack = self.wake_ack if wake else None
        if self.wake_call:
            chat.motion_ready = lambda: (not self.stop_reason and self.checkin_center is not None
                                         and self.checkin_center.done())
        chat.wake = wake                # a wake call's chat: GPT-Live's voice waits behind the wake_ack line
        chat.speaker_lead = self.speaker_lead   # how far ahead its voice goes into the SDK's player (0.18.8)
        return chat

    async def _run_live(self, chat) -> tuple[str, str, str | None]:
        """Run the live chat to its end: (kind, reason, conversation_id), kind "ended" or "fallback" as its LiveOutcome
        says. Every LIVE_POLL_SECONDS the session looks for a reason to stop it at once: stop() (the heartbeat's
        stop_all, the app shutting down) or the patient's microphone consent withdrawn (heartbeat). It is then
        cancelled: ("cut", that reason). A chat that fails: ("fallback", "error").

        Meanwhile the companion session goes on around it (spec 2026-10-12 companion 4.2-4.5): its camera
        (`_keep_watching`), the patient's voice (LiveChat.last_speech_at, near a sighting) and the medicine and rest
        rules (`_companion_ending`). Those ask the chat to end with Reachy's line (LiveChat.stop with `say`); a chat that has
        not ended COMPANION_STOP_SECONDS later is cancelled: ("cut", that reason). What the camera reports until the
        chat has ended (Reachy's closing line included) is chat-time (`_forward_extra_events`). The medicine ending
        waits while the patient speaks or stopped less than MEDICINE_SPEECH_GAP_SECONDS ago (LiveChat.last_voice_at,
        the voice detector's state), so their words reach the server's checks, at most MEDICINE_WAIT_SECONDS after
        medicine_due. Once the server has decided the ending (LiveChat.closing: its end or fallback came, and what it
        queued, the help line above all, plays out), the session asks for no ending of its own: only stop() and a
        withdrawn microphone still cut that.

        A voice detector that stopped (LiveChat.speech_start None after a failure), or a camera unusable for
        CAMERA_LOST_SECONDS (no camera session, or its state not "ok"; never merely the patient out of view), would
        leave GPT-Live unable to start again (camera first): the chat is stopped without a line and today's chat goes
        on in a new conversation, as after a fallback the robot decides itself: ("fallback", DETECTOR_FAILED or
        CAMERA_FAILED)."""
        run = asyncio.ensure_future(chat.run(self.task_id, self.language))
        ending, asked = None, 0.0
        self.camera_lost_since = None
        self.live, self.live_ending = chat, None   # the face following reads the chat's state (_chat_follow_step)
        try:
            while True:
                done, _ = await asyncio.wait({run}, timeout=LIVE_POLL_SECONDS)
                if done:
                    break
                if self.stop_reason:
                    return "cut", "stopped", None
                if not self.task.get("microphone"):
                    log.warning("slot %s: microphone consent withdrawn; the live chat stops", self.task_id)
                    return "cut", "microphone_withdrawn", None
                now = self.clock.monotonic()
                self._idle_tick(chat, ending)   # this loop holds the session's tick while the live chat runs
                if ending is not None:
                    if now - asked >= COMPANION_STOP_SECONDS:
                        log.error("slot %s: the live chat did not end within %.0f s of the robot's stop (%s); the "
                                  "robot stops it", self.task_id, COMPANION_STOP_SECONDS, ending)
                        return ("fallback" if ending in (DETECTOR_FAILED, CAMERA_FAILED) else "cut"), ending, None
                    await self._forward_extra_events()   # still chat-time: never to family
                    continue
                await self._keep_watching()
                if self.wake_call:   # the server's camera-first waiver is over: so is the robot's (0.18.6)
                    if getattr(chat, "waiver_over", False):
                        self._end_wake_waiver("the server paused the chat or answered not_seen")
                    self._check_wake_waiver(now)
                spoke = chat.last_speech_at   # the patient's voice for the rest rule only near a sighting (0.18.4)
                if spoke is not None and (self.heard_at is None or spoke > self.heard_at) and self._seen_near(spoke):
                    self.heard_at = spoke
                if chat.closing:
                    self._stop_chat_follow("the live chat's ending is decided")
                    continue   # the server ended it: its help line (or what it queued) is never cut by the robot
                ending = self._companion_ending(now, chat)
                if ending == "medicine" and self._still_talking(chat.last_voice_at, now):
                    ending = None   # the patient's words first
                elif ending == "medicine" and self._medicine_reply_waiting(chat, now):
                    ending = None   # keep receiving the current reply before the medicine ending
                elif ending is not None:
                    asked = now
                    log.info("slot %s: the companion session ends (%s)", self.task_id, ending)
                    self.live_ending = ending
                    self.medicine_closing = ending == "medicine"
                    self._stop_chat_follow(f"the companion session ends ({ending})")
                    if ending == "medicine" and self.medicine_handoff:
                        reply_at = getattr(chat, "last_reply_at", None)
                        missing = reply_at is None or reply_at < self.medicine_at
                        chat.stop(ending, say=self._line(HANDOFF_LINE) if missing else None, finish_reply=True)
                    else:
                        chat.stop(ending, say=self._line(MEDICINE_LINE if ending == "medicine" else REST_LINE),
                                  clip="medicine" if ending == "medicine" else "rest")
                elif chat.speech_start is None:
                    log.warning("slot %s: the live chat's voice detector stopped, so GPT-Live could not start again; "
                                "today's chat goes on in a new conversation", self.task_id)
                    ending, asked = DETECTOR_FAILED, now
                    self.live_ending = ending
                    self._stop_chat_follow("the live chat stops (its voice detector)")
                    chat.stop(ending)
                elif self._camera_lost(now):
                    log.warning("slot %s: the companion's camera has not worked for %.0f s, so GPT-Live could not "
                                "start again; today's chat goes on in a new conversation", self.task_id,
                                CAMERA_LOST_SECONDS)
                    ending, asked = CAMERA_FAILED, now
                    self.live_ending = ending
                    self._stop_chat_follow("the live chat stops (its camera)")
                    chat.stop(ending)
        finally:
            # Every exit (a cut, an error, as well as an end) lets the gaze go before the chat's own closing waits for
            # a running emote, whose hold_head would otherwise turn the head back to the old aim; today's chat after a
            # fallback starts following again
            await self._stop_speech_wobble("live chat ended or handed over")
            self._stop_chat_follow("the live chat ended")
            self.live, self.live_ending = None, None
            if not run.done():
                run.cancel()
                if not (await asyncio.wait({run}, timeout=LIVE_STOP_SECONDS))[0]:
                    log.warning("slot %s: the live chat did not close within %.0f s", self.task_id,
                                LIVE_STOP_SECONDS)
                    # A cancelled get_audio worker can still own the microphone. Never resume the listener
                    # while chat cleanup is draining it (nor let a new sleep race a running emote).
                    await asyncio.gather(run, return_exceptions=True)
        try:
            outcome = run.result()
        except Exception:
            log.exception("slot %s: the live chat failed", self.task_id)
            return "fallback", "error", None
        if ending in (DETECTOR_FAILED, CAMERA_FAILED) and outcome.kind == "ended" and not outcome.risk:
            return "fallback", ending, None
        return outcome.kind, outcome.reason, outcome.conversation_id

    # ── the companion session around either chat ─────────────────────────
    async def _watch(self) -> None:
        """The companion's camera (spec 2026-10-12 companion 4.2): the observe session stays attached for the whole
        session (a check-in task's search session goes on; after a dose, a new one starts). One the server lost is
        opened again at once; one that did not open is tried again every CAMERA_RETRY_SECONDS. A camera that won't
        open never ends the chat; a device no longer authorised (NotAuthorised) fails closed, as everywhere. The wait
        for family's answer (AWAIT_FAMILY) keeps its camera on the same way, in an observe session that is no
        companion one: the check-in after it opens its own (the server's identity rule for a companion session)."""
        camera = self.checkin_camera if self.wake_call else None
        if camera is not None and asyncio.current_task() is not camera:
            if not camera.done():
                return
            self.checkin_camera = None
            camera.result()
        if self.monitor is not None and self.monitor_key == ("observe", None) and (
                self.monitor_companion == (self.companion_since is not None) or self._is_checkin_task()):
            return
        now = self.clock.monotonic()
        if now < self.camera_retry_at:
            return
        try:
            await self._ensure_session("observe")
        except NotAuthorised:
            raise
        except BridgeError as exc:
            self.camera_retry_at = now + CAMERA_RETRY_SECONDS
            log.warning("slot %s: the camera did not open in %s (%s); Reachy goes on", self.task_id, self.state, exc)

    async def _keep_watching(self) -> None:
        """While the live chat holds this session's tick: the frame stream's errors (tick() takes them otherwise; a
        lost session is opened again by `_watch`; NotAuthorised fails closed in tick()), and the latest answer, which
        updates seen_at (hand-to-mouth events are only marked as seen: `_forward_extra_events`)."""
        error = self.stream.take_error()
        if isinstance(error, NotAuthorised):
            raise error
        if isinstance(error, SessionLost):
            log.warning("slot %s: the companion's camera session was lost (%s)", self.task_id, error.detail)
            self._drop_session()
        elif error is not None:
            log.warning("slot %s: a companion camera frame failed (%s)", self.task_id, error)
        await self._watch()
        await self._forward_extra_events()

    def _note_heard(self) -> None:
        """Today's chat: a voice while the listener hears someone speak or holds words that are not handed over yet.
        It counts as the patient's for the rest rule (heard_at) only near a verified sighting, or with no working
        camera (_seen_near, 0.18.4): a TV with nobody in view never keeps the companion awake. The idle movements wait
        after any voice as before (voice_at)."""
        if self.voice.hears_speech() or self.voice.heard_pause() is not None:
            now = self.clock.monotonic()
            self.voice_at = now
            if self._seen_near(now):
                self.heard_at = now

    def _seen_near(self, mark: float, within: float = VOICE_SEEN_SECONDS) -> bool:
        """Whether a voice heard at `mark` (this session's clock, time.monotonic like the listener's and the camera
        stream's) is the patient's: they were seen verified at most `within` seconds before it, or since. A sighting
        after the voice counts too, since sightings only move forward: words that waited behind a slow decode while
        the patient stayed in view are still theirs.

        Only a working camera can tell that nobody is in view: with no camera session or a stream camera that is not
        "ok" (_camera_usable: the CAMERA_FAILED fallback to today's chat, a camera that never opens, the camera dying
        while a dose is watched) who spoke is unknown, never "nobody", and every voice counts, as before 0.18.4.

        A sighting is seen_at, or the stream's newest verified answer for the attached session when that is newer:
        today's chat refreshes seen_at only between ticks (_latest), and a tick waits for a slow turn, Reachy's reply
        and its playback report while the stream goes on answering. Everything here is read, never written, so it is
        safe from the listener's thread too (_accept_segment); the stream assigns its answer and then its time, so a
        torn read is one frame off at most.

        A wake call's chat (0.18.6) counts a voice without a sighting while its waiver lasts (_wake_waived)."""
        monitor, stream = self.monitor, self.stream
        if not self._camera_usable(monitor) or self._wake_waived(mark):
            return True
        seen = self.seen_at
        latest, at = stream.latest, stream.latest_at
        if (at is not None and latest and same_session(monitor, latest)
                and latest.get("identity_status") == "verified" and (seen is None or at > seen)):
            seen = at
        return seen is not None and seen >= mark - within

    def _camera_usable(self, monitor: dict | None) -> bool:
        """A camera session (`monitor`, read once by the caller) whose stream camera is "ok"."""
        return monitor is not None and self.stream.camera.state == "ok"

    def _accept_segment(self, began: float, ended: float, mode: str) -> bool:
        """The listener's gate (DoneListener.accept_segment), on its own thread, the moment its voice detector cuts a
        segment and before any 「嗯」, speech-to-text or emotion: the patient's words only when they were seen verified
        near the segment's end (_seen_near), in every mode ("chat", "meal" and "done"). With no working camera every
        segment is kept, as before 0.18.4: today's chat after CAMERA_FAILED hears the patient, and a 「我吃完了」 while
        the dose's camera is down still goes to the caregiver as the patient's claim. The answer to "did it go down?"
        records a dose with nobody else to confirm it: only from a patient a working camera knew a moment ago."""
        if mode == "dose":
            return self._camera_usable(self.monitor) and self._seen_near(ended, DOSE_SEEN_SECONDS)
        return self._seen_near(ended)

    def _listener_idle(self) -> bool:
        """Today's chat: the listener neither hears the patient speak nor holds words they said that are not handed
        over yet (being decoded, or decoded and waiting)."""
        return self.voice is None or (not self.voice.hears_speech() and self.voice.heard_pause() is None)

    def _medicine_reply_waiting(self, chat, now: float) -> bool:
        """Every medicine ending waits for the current reply, within the existing medicine cap.

        A task_due_handoff can also beat the tool's spoken confirmation by seconds.
        Leave the live socket open for its chunks, then require a quiet playback gap. A missing reply gets four
        seconds before our short acknowledgement; the existing medicine cap still bounds this additional wait.
        At the cap, a handoff's stop(finish_reply=True) still receives/drains within the live drain bound.
        """
        if now - self.medicine_at >= MEDICINE_WAIT_SECONDS:
            return False
        reply_at = getattr(chat, "last_reply_at", None)
        if (self.medicine_handoff and (reply_at is None or reply_at < self.medicine_at)
                and now - self.medicine_at < HANDOFF_REPLY_SECONDS):
            return True
        return not chat.reply_quiet(HANDOFF_REPLY_QUIET_SECONDS)

    def _still_talking(self, voice_at: float | None, now: float) -> bool:
        """The live chat: the patient speaks, or stopped less than MEDICINE_SPEECH_GAP_SECONDS ago (voice_at:
        LiveChat.last_voice_at), and medicine_due came less than MEDICINE_WAIT_SECONDS ago."""
        return (now - self.medicine_at < MEDICINE_WAIT_SECONDS and voice_at is not None
                and now - voice_at < MEDICINE_SPEECH_GAP_SECONDS)

    def _camera_lost(self, now: float) -> bool:
        """The live chat: the companion's camera has been unusable (no camera session, or the stream's camera not
        "ok") continuously for CAMERA_LOST_SECONDS. Whether the patient is in view plays no part."""
        if self._camera_usable(self.monitor):
            self.camera_lost_since = None
            return False
        if self.camera_lost_since is None:
            self.camera_lost_since = now
        return now - self.camera_lost_since >= CAMERA_LOST_SECONDS

    def _resting(self, now: float, chat=None) -> bool:
        """The rest rule (spec 2026-10-12 companion 4.4): neither the patient's voice nor a verified sighting for
        REST_AFTER_SECONDS, counted from the latest of the companion session's start, the patient's last speech (from
        0.18.4, while the camera works, only speech heard near a sighting, heard_at) and the last sighting (seen_at).
        A wake call's false wake (0.18.6, _wake_quiet) rests sooner. `chat`: the live chat, while it runs."""
        if self._wake_quiet(now, chat):
            return True
        marks = [mark for mark in (self.companion_since, self.heard_at, self.seen_at) if mark is not None]
        return bool(marks) and now - max(marks) >= self.chat_rest_seconds

    def _wake_quiet(self, now: float, chat=None) -> bool:
        """A wake call's chat with nobody ever verified in it (seen_at None) that has had neither a voice nor a sound
        of Reachy's own for WAKE_QUIET_SECONDS since its line (the live chat's quiet_since; today's chat: its last
        line and the last voice, while the listener neither hears nor holds anything and Reachy neither thinks nor
        speaks): a false wake, or a caller who has gone. One INFO line. In a visitor's chat a sighting changes nothing:
        it is the patient's."""
        if not self.wake_call or (self.seen_at is not None and not self.guest) or self.state != CHECKIN:
            return False
        if chat is not None:
            quiet = getattr(chat, "quiet_since", None)
            since = quiet() if callable(quiet) else None
        elif self.chat_id is None or self.gesture_mode is not None or not self._listener_idle():
            return False
        else:
            since = max(self.last_spoke, self.voice_at if self.voice_at is not None else float("-inf"))
        if since is None or now - since < WAKE_QUIET_SECONDS:
            return False
        if not self.wake_quiet_logged:
            self.wake_quiet_logged = True
            log.info("slot %s: nobody seen and nothing heard for %.0f s after the wake call: Reachy rests",
                     self.task_id, WAKE_QUIET_SECONDS)
        return True

    def _idle_tick(self, chat=None, ending: str | None = None) -> None:
        """小慈's small idle movements (bridge/idle.py), at every tick, and through a live chat from _run_live (`chat`,
        and the companion `ending` it was asked for). An idle moment needs the check-in gestures switch on and the slot
        going on, and either the companion chat (no medicine due) at rest (_chat_at_rest) or the wait for family's
        answer (AWAIT_FAMILY) once its head is held. Every other state is no idle moment: asleep, waking, searching,
        a dose prompted or watched, the meal answer, the wind-down. Never the session's end."""
        try:
            if not self.gestures or self.done or self.stop_reason:
                quiet = False
            elif self.state == AWAIT_FAMILY:
                quiet = self.entered
            else:
                quiet = self.state == CHECKIN and not self.medicine_wanted and self._chat_at_rest(chat, ending)
            self.idle.tick(self.clock.monotonic(), quiet)
        except Exception:   # a small movement is never worth the session
            if not self.idle_failed:
                log.exception("slot %s: idle moves failed", self.task_id)
            self.idle_failed = True

    def _chat_at_rest(self, chat, ending: str | None) -> bool:
        """The companion chat at rest: the live chat's own judgement (LiveChat.at_rest) while no ending was asked for;
        today's chat once open, while Reachy neither thinks nor speaks (gesture_mode), the listener neither hears the
        patient nor holds words of theirs, and neither a voice (voice_at: seen or not, as before 0.18.4) nor Reachy's
        last line (last_spoke) came within IDLE_AFTER_VOICE_SECONDS."""
        if chat is not None:
            at_rest = getattr(chat, "at_rest", None)
            return ending is None and callable(at_rest) and bool(at_rest(IDLE_AFTER_VOICE_SECONDS))
        if self.chat_id is None or self.gesture_mode is not None or self.voice is None:
            return False
        if self.voice.hears_speech() or self.voice.heard_pause() is not None:
            return False
        now = self.clock.monotonic()
        return all(mark is None or now - mark >= IDLE_AFTER_VOICE_SECONDS for mark in (self.last_spoke, self.voice_at))

    def _companion_ending(self, now: float, chat=None) -> str | None:
        """Why the robot ends the companion session now, if it does: a due medicine first, then the rest rule (a wake
        call's false wake included, with the live `chat`)."""
        if self.medicine_wanted:
            return "medicine"
        return "patient_left" if self._resting(now, chat) else None

    async def _end_companion(self, reason: str, lines: dict) -> None:
        """Today's chat: Reachy says why the companion session ends (REST_LINE, MEDICINE_LINE: the kept copy in the
        live voice, else Matcha), then the conversation ends with `reason` and Reachy goes to sleep (spec 2026-10-12
        companion 4.4, 4.5). The live chat does the same through LiveChat.stop (`_run_live`)."""
        self.medicine_closing = reason == "medicine"
        log.info("slot %s: the companion session ends (%s)", self.task_id, reason)
        self._stop_chat_follow(f"the companion session ends ({reason})")
        self._gesture(None)
        if not (reason == "medicine" and self.medicine_handoff):
            text = self._line(lines)
            if not await self._play_line("medicine" if reason == "medicine" else "rest", text):
                await self._say(text)
        await self._close_chat(reason)

    def _line(self, lines: dict) -> str:
        return lines.get(self.language, lines["zh-TW"])

    def _own_words(self, line_id: str) -> dict | None:
        """The server's words of a line that differs for this patient (task["lines"], 29 Dec 2026: no family linked, so
        the patient confirms their own dose), in the characters Matcha reads. The kept copy already says them."""
        words = (self.task.get("lines") or {}).get(line_id)
        return {language: _simplified(text) for language, text in words.items()} if words else None

    async def _answer_pause(self) -> None:
        """The moment the VAD hears the patient pause, while SenseVoice is still decoding their words, Reachy says
        「嗯」 and starts thinking. Once per pause, and only for words said since Reachy last spoke: words said while
        it was answering aren't acknowledged after the answer. Reachy keeps still while the patient speaks.

        The 「嗯」 is handed to the speaker without waiting for it, so the turn goes out as soon as it is decoded.
        """
        ended = self.voice.heard_pause()
        if ended is None or ended < self.last_spoke:
            self._gesture(None)
            return
        if self.ack and ended != self.acked:
            self.acked = ended
            try:
                await self.run_blocking(self._start_ack)
            except Exception:   # a courtesy: never worth losing what the patient said
                log.exception("slot %s: the check-in acknowledgement failed", self.task_id)
        self._gesture(None if self.voice.hears_speech() else "think")

    def _start_ack(self) -> None:
        seconds = self.clips.start(ACK_CLIP)   # None without the clip (no English clips yet)
        if seconds:
            self.voice.note_ack(seconds)       # the listener must not hear it as the patient

    def _gesture(self, mode: str | None) -> None:
        """Reachy's check-in body language (robot.gesture never blocks); a failure is logged, never fatal."""
        if not self.gestures or mode == self.gesture_mode:
            return
        self.gesture_mode = mode
        try:
            self.robot.gesture(mode)
        except Exception:
            log.exception("slot %s: gesture %s failed", self.task_id, mode)

    async def _send_turn(self, text: str, metrics: dict | None) -> dict:
        """The patient's words, with their timings. Timings the server refuses (422) are dropped and the words sent
        again on their own: losing timings must never lose what the patient said. A 422 then is about the words."""
        try:
            return await self.app.conversation_turn(self.chat_id, text, metrics)
        except RequestRejected as exc:
            if exc.status != 422 or metrics is None:
                raise
            log.warning("slot %s: check-in timings refused (%s); sending the words without them", self.task_id, exc)
        return await self.app.conversation_turn(self.chat_id, text, None)

    async def _send_playback(self, turn_id, stats: dict) -> None:
        """Best effort: timings never break the conversation (the server may also refuse them), and a failed post
        doesn't count towards an outage (`conversation_turn_metrics` doesn't track one)."""
        if self.chat_id is None or turn_id is None or not stats:
            return
        try:
            await self.app.conversation_turn_metrics(self.chat_id, turn_id, stats)
        except BridgeError as exc:
            log.warning("slot %s: check-in timings not stored (%s)", self.task_id, exc)

    async def _close_chat(self, reason: str, outcome: str | None = None) -> None:
        """End today's chat with `reason` (POST /end); outcomes["checkin"] says `outcome`, else the reason."""
        await self._stop_speech_wobble(outcome or reason)
        chat_id, self.chat_id = self.chat_id, None
        if chat_id:
            try:
                await self.app.conversation_end(chat_id, reason)
            except BridgeError as exc:
                log.warning("slot %s: could not close the check-in (%s)", self.task_id, exc)
        self.outcomes["checkin"] = outcome or reason
        self._after_checkin()

    def _after_checkin(self) -> None:
        """The check-in is over: Reachy rests (no watch after the slot since 0.17.0; the wind-down line as
        _wants_wind_down says)."""
        self._stop_chat_follow("the chat is over")
        self._end_chat_events()
        self.companion_since = None   # the companion session is over
        self._gesture(None)
        self.stream.set_max_fps(None)   # the camera's own rate again, for the next task
        self._go(WIND_DOWN)

    # ── the wait for family's answer (the quick fixes of 19 Oct 2026) ────
    async def _await_family(self):
        """After the slot's last dose, while one or more doses wait for family's answer on LINE (`awaiting`, filed by
        `_confirm`; the server sent them the video): Reachy stays awake with the head held and the camera on in an
        observe session (no dose is recorded; what it sees is never sent to family, `_forward_extra_events`), and
        reads each awaited request by its id every FAMILY_POLL_SECONDS (AppClient.family_answer). A failed poll is a
        poll without an answer, never the slot's end.

        Any dose denied: `_family_denied`. Every awaited dose confirmed: `_family_confirmed`. An answer that expired
        (overdose protection refused the "taken"; family were told), or no answer for FAMILY_WAIT_SECONDS:
        FAMILY_NO_ANSWER, the request stays open on LINE. Then the check-in when it is allowed, else WIND_DOWN."""
        if self._answer_comes_in_chat():   # 28 Dec 2026, the user: no silent minutes after the pill
            await self._family_line("family_no_answer", self._line(FAMILY_NO_ANSWER))
            self._after_family()
            return
        now = self.clock.monotonic()
        await self._watch()   # the dose session ends; a camera that will not open never ends the wait
        if not self.entered:
            self.entered = True
            self.family_round = {}
            self.family_poll_at = now
            await self._robot("hold_head")
        waited = now - self.since >= FAMILY_WAIT_SECONDS
        if now >= self.family_poll_at or waited:   # once more at the end: an answer since the last poll counts
            self.family_poll_at = now + FAMILY_POLL_SECONDS
            if await self._family_answered(await self._poll_family()):
                return
        if waited:
            log.info("slot %s: no answer from family within %.0f s", self.task_id, FAMILY_WAIT_SECONDS)
            await self._family_no_answer()

    def _answer_comes_in_chat(self) -> bool:
        """The server says "taken" in the live chat, and "not taken" ends that chat as any due medicine does.
        shortcut: a live chat that falls back to today's chat gets no "taken"; tell it there if that ever happens much."""
        return bool(self.task.get("family_answer")) and self._may_chat() and self._may_go_live()

    async def _poll_family(self) -> dict[int, str]:
        """One poll of every awaited request: {intk_id: status} of the answers that came. A dose whose request id
        is unknown (a lost POST answer, or a resumed dose the task's newest request does not hold) reads the task's
        newest request when it holds the dose, and keeps its id; else its status on the server (_dose_answers). A
        task with no request at all ({"status": "none"}) answers "none" for those: no request is family's to
        answer."""
        answers: dict[int, str] = {}
        failed = False
        for request_id in dict.fromkeys(self.awaiting.values()):
            try:
                found = await self.app.family_answer(self.task_id, request_id)
            except NotAuthorised:
                raise   # fails closed, as everywhere
            except Exception as exc:   # AppClient never raises; a 404 here must never read as the task gone
                log.debug("slot %s: family's answer not read (%r)", self.task_id, exc)
                found = None
            if not isinstance(found, dict):
                failed = True
                continue
            if request_id is None and not found.get("confirmation_id"):
                # no request on this task at all: pending_confirmation by the app's own (a resumed dose whose first
                # read failed), already resolved as before a restart, never a 120 s wait for nobody
                answers.update({intk_id: "none" for intk_id, awaited in self.awaiting.items() if awaited is None})
                continue
            if request_id is not None and found.get("confirmation_id") != request_id:
                continue   # {"status": "none"}: no such request (yet)
            for intk_id, awaited in list(self.awaiting.items()):
                if awaited != request_id or (request_id is None and intk_id not in (found.get("intk_ids") or [])):
                    continue
                if request_id is None and found.get("confirmation_id"):
                    self.awaiting[intk_id] = str(found["confirmation_id"])
                answers[intk_id] = found.get("status")
        unread = [intk_id for intk_id, awaited in self.awaiting.items() if awaited is None and intk_id not in answers]
        if unread:
            answers.update(await self._dose_answers(unread))
        if failed and not self.family_poll_failed:
            log.warning("slot %s: family's answer could not be read; Reachy asks again", self.task_id)
        self.family_poll_failed = failed
        return answers

    async def _dose_answers(self, intk_ids: list[int]) -> dict[int, str]:
        """Family's answer for doses no request read gives (a slot that sent two requests before a restart: the
        task's newest holds only the later dose), from what the server has each dose as now (tasks/current): only an
        answer moves a dose off pending_confirmation. Taken is "confirmed"; back to pending or missed is "denied"
        (the intake again; an answer overdose protection refused comes back too, and monitor_start then says why);
        still pending_confirmation is no answer yet. A failed read: no answer this poll."""
        try:
            await self._refresh_doses()
        except NotAuthorised:
            raise   # fails closed, as everywhere
        except Exception as exc:   # TaskGone and failures alike: the wait goes on to its end
            log.debug("slot %s: the doses' status not read (%r)", self.task_id, exc)
            return {}
        read = {"taken": "confirmed", "pending": "denied", "missed": "denied"}
        stats = {dose["intk_id"]: dose.get("intake_stats") for dose in self.doses}
        return {intk_id: read[stats[intk_id]] for intk_id in intk_ids if stats.get(intk_id) in read}

    async def _family_answered(self, answers: dict[int, str]) -> bool:
        """Act on a poll's answers; True when Reachy moved on."""
        denied = []
        for intk_id, status in answers.items():
            if status == "none":   # no request on this task: already resolved, as before a restart
                self.awaiting.pop(intk_id, None)
                self.outcomes[intk_id] = "already_resolved"
            elif status in ("confirmed", "denied", "expired"):
                log.info("slot %s: family answered %s for dose %s", self.task_id, status, intk_id)
                self.awaiting.pop(intk_id, None)
                self.outcomes[intk_id] = f"family_{status}"
                self.family_round[intk_id] = status
                if status == "denied":
                    denied.append(intk_id)
        if denied:
            await self._family_denied(denied)
        elif self.awaiting:
            return False   # still waiting for the others
        elif not self.family_round:   # none of them was family's to answer
            self._end_chat_events()
            if all(self.outcomes.get(dose["intk_id"]) == "already_resolved" for dose in self.doses):
                self._resolved_visit()   # as when the search finds nothing to prompt
            else:
                self._after_family()
        elif all(status == "confirmed" for status in self.family_round.values()) \
                and "family_expired" not in self.outcomes.values():
            await self._family_confirmed()
        else:
            await self._family_no_answer()
        return True

    async def _family_denied(self, denied: list[int]) -> None:
        """Family say a dose was not taken: find and verify the patient in a dose
        session, then FAMILY_NOT_TAKEN, a watched pause, and the prompt if still needed.
        A dose already sent back FAMILY_RETRY_LIMIT times is not
        prompted again: RETRY_LIMIT once; when none of the denied doses is left to prompt, then on as after no answer,
        else its outcome says retry_limit and FAMILY_NOT_TAKEN follows for the others."""
        again = [intk_id for intk_id in denied if self.reintakes.get(intk_id, 0) < FAMILY_RETRY_LIMIT]
        at_limit = [intk_id for intk_id in denied if intk_id not in again]
        if at_limit:
            log.info("slot %s: dose(s) %s not taken again; family are asked to help", self.task_id, at_limit)
            if again:
                self.outcomes.update(dict.fromkeys(at_limit, "retry_limit"))
            else:
                self.outcomes["family"] = "retry_limit"
            await self._family_line("retry_limit", self._line(RETRY_LIMIT))
        if not again:
            self._after_family()
            return
        for intk_id in again:
            self.reintakes[intk_id] = self.reintakes.get(intk_id, 0) + 1
        self.retrying = set(again)
        self.retry_intro_pending = True
        self.scan_step = 0        # facing forward first: the patient was just in front of Reachy
        self._end_chat_events()   # what the camera saw while Reachy waited is never sent to family
        self._go(SEARCHING)       # the observe session goes on: a patient in view is found at once

    async def _family_confirmed(self) -> None:
        """Family confirmed every dose: Reachy cheers and praises; then the check-in, or rest without the wind-down
        line (_wants_wind_down)."""
        self.outcomes["family"] = "confirmed"
        await self._cheer()
        if self.stop_reason is None:   # a stop during the cheer: nothing more is said, the next tick ends the slot
            await self._family_line("family_taken", self._named(FAMILY_TAKEN))
        self._after_family()

    async def _family_no_answer(self) -> None:
        self.outcomes["family"] = "no_answer"
        await self._family_line("family_no_answer", self._line(FAMILY_NO_ANSWER))
        self._after_family()

    async def _family_line(self, line_id: str, text: str) -> None:
        """One of the wait's lines: its kept copy in the live voice, else Matcha in a Chinese slot (it speaks
        Mandarin only; in English only the kept copy plays). A failed synthesis leaves Reachy silent (logged), never
        stops the slot."""
        own = self._own_words(line_id)
        text = self._line(own) if own else text
        if await self._play_line(line_id, text) or self.language != "zh-TW":
            return
        try:
            await self._say(text)
        except Exception:
            log.warning("slot %s: Matcha could not say the %s line", self.task_id, line_id, exc_info=True)

    async def _cheer(self) -> None:
        """The applause of the live chat's gestures (reachy_hardware.run_emote "applaud_cheer": antennas and head,
        back to the neutral pose), then CHEER_MOVE from Pollen's emotion library when this robot has it (looking it
        up and playing it at most CHEER_MOVE_SECONDS each, without its sound; cut short by a stop). The listener is held
        meanwhile, as for a clip: intake_high's cheer comes while the dose is still WATCHING. Best effort: never the
        slot's end."""
        if self.follow is not None:
            self.follow.stop()   # the cheer may still be WATCHING: do not restore an old gaze after its gotos
        if self.voice is not None:
            self.voice.hold()
        try:
            from medcare_reachy.bridge.reachy_hardware import run_emote   # it imports the runner, which imports us

            await self.run_blocking(run_emote, self.robot, "applaud_cheer")
            names = getattr(self.robot, "move_names", None)
            if not callable(names) or self.stop_reason is not None:
                return
            # The library's first look-up loads it (from the Hugging Face cache, or the network when it is not there).
            found = await asyncio.wait_for(self.run_blocking(names, "emotion"), CHEER_MOVE_SECONDS)
            if CHEER_MOVE in (found or {}):
                deadline = time.monotonic() + CHEER_MOVE_SECONDS
                await self._robot("play_move", "emotion", CHEER_MOVE,
                                  lambda: self.stop_reason is not None or time.monotonic() >= deadline)
        except Exception as error:
            log.warning("slot %s: the cheer failed (%s)", self.task_id, type(error).__name__)
        finally:
            if self.voice is not None:
                self.voice.release()

    async def _reintake_ending(self) -> bool:
        """The search and the prompt again after family's "not taken" end while the server still keeps the task
        open (each confirmation request keeps it open 600 s, less than a search and a watch), so that how it went
        reaches the server rather than ending as task_gone: True once the task expires within EXPIRY_MARGIN_SECONDS.
        That near, its expires_at is read again from the server first (_refresh_doses; TaskGone when it is gone
        already): a request filed since the last read has extended it. False outside a re-intake."""
        if self.retrying is None or not self._expires_soon():
            return False
        await self._refresh_doses()
        return self._expires_soon()

    def _expires_soon(self) -> bool:
        expires = _parse_time(self.task.get("expires_at"))
        return expires is not None and (expires - self.clock.wall()).total_seconds() <= EXPIRY_MARGIN_SECONDS

    def _after_family(self) -> None:
        self._end_chat_events()   # what the camera saw while Reachy waited is never sent to family
        self._go(CHECKIN if self._may_chat() else WIND_DOWN)

    def _resolved_visit(self) -> None:
        """4 Dec 2026: resolved is not necessarily taken (dose 1699 was skipped but got praised). Both the search
        and a family poll with no request use the same rule: every dose must really be taken before praising the
        visit. Otherwise rest quietly, without a check-in or a closing line; pending confirmation is not proof of
        intake either. An empty visit has nothing to praise."""
        self.quiet_resolved = not (self.doses and all(dose.get("intake_stats") == "taken" for dose in self.doses))
        self._go(WIND_DOWN if self.quiet_resolved else ALREADY_TAKEN)

    async def _already_taken(self):
        await self._play("already_taken")
        self._go(WIND_DOWN)

    async def _wind_down(self):
        await self._stop_speech_wobble("wind down")
        if not self.entered:
            await self._end_session()
            if self._wants_wind_down():
                if not await self._play_line("wind_down"):   # the kept copy in the live voice, else the manifest WAV
                    await self._play("wind_down")
            self.entered = True
        await self._advance("completed", {"outcomes": self._outcome_detail()})
        await self._stop_checkin_startup()
        # LiveChat has drained its speaker and motion workers; startup moves above also finished. Do not use
        # hold_head here: it is a centring goto, not a hold of the current pose (29 Nov 2026 demo handoff).
        hold = getattr(self.robot, "hold_for_handoff", None)
        if (self.medicine_handoff and self.outcomes.get("checkin") == "medicine" and not self.stop_reason
                and self.final_status_posted and callable(hold) and await self.run_blocking(hold)):
            self.ended_awake = True
            log.info("slot %s: the chat hands the patient to the medicine task; no medicine line, no sleep",
                     self.task_id)
        else:
            await self._sleep_after_task()
        self._finish("completed")

    async def _sleep_after_task(self):
        """The visit has no work left: listen during its existing sleep only after the server accepted its final
        status. The runner still owns this slot until it finishes. A confirmed name shares this sleep task as a
        barrier before pre-wake, so neither cancellation nor a fast server can overlap two SDK moves. Keeping the
        new wake's audio belongs to that next visit, not to this slot's final cleanup.
        """
        if self.sleep_move is None:
            self.sleep_move = asyncio.create_task(self._robot("sleep"), name="slot-sleep")
        # A stop while sleeping re-enters shutdown after this task drains. Reuse it: a second sleep would
        # race the confirmed caller's pre-wake, which is already waiting on the first one.
        if self.final_status_posted and self.live is None and self.chat_id is None:
            self.wake_listening = True
            if self.voice is not None:
                self.voice.set_active(False)
            if self.on_wind_down is not None:
                self.on_wind_down()
        try:
            await asyncio.shield(self.sleep_move)
        except asyncio.CancelledError:
            # Cancelling an asyncio waiter cannot stop the SDK's worker. Keep ownership until it returns.
            await asyncio.shield(self.sleep_move)
            raise

    def _wants_wind_down(self) -> bool:
        """No wind-down line after Reachy has just said why it rests (COMPANION_ENDINGS, and meal_not_yet once it was
        said: _meal_not_eaten), nor after a live chat the patient ended with their goodbye (GPT-Live answers it; a closing
        line on top would be one too many). After every other ending, a risk included, it plays."""
        ending = self.outcomes.get("checkin")
        if ending in COMPANION_ENDINGS or self.meal_not_yet_said or self.quiet_resolved:
            return False
        if self.outcomes.get("family") == "confirmed" and ending is None:
            return False   # Reachy has just cheered and praised (AWAIT_FAMILY), and no check-in followed
        return not (self.outcomes.get("live") == "ended" and ending == "goodbye")

    async def _waiting_other_client(self):
        if not self.entered:
            self.entered = True
            if not self.busy_announced:
                self.busy_announced = True
                await self._play("waiting_for_tablet")
        expires = _parse_time(self.task.get("expires_at"))
        if expires is not None and self.clock.wall() >= expires:
            await self._shutdown("busy_other_client", status="aborted")
            return
        if self.clock.monotonic() - self.since >= BUSY_RETRY_SECONDS:
            self._go(self.resume_state or SEARCHING)

    # ── helpers ──────────────────────────────────────────────────────────
    def _go(self, state: str) -> None:
        if self.state == WATCHING and state != WATCHING:
            self.watch_chat.cancel()
        log.info("slot %s: %s -> %s", self.task_id, self.state, state)
        self._sync_mood(state)
        self._sync_follow(state)
        if self.state == CHECKIN and state != CHECKIN:
            self._stop_chat_follow(f"the slot leaves the chat ({state})")
        self._sync_focus(state)
        self.state = state
        self.since = self.clock.monotonic()
        self.entered = False
        if state == SEARCHING:
            self._reset_stranger()
        if state in (SEARCHING, MED_PROMPT):
            self.search_called = False
        self.wrong_since = None
        self.wrong_announced = False
        self.done_at = None
        self.done_word = None
        self.thanked = False
        self.away_since = None
        self.listen_at = 0.0   # the claim's hold after the meal question is that one watch's (_med_prompt)

    def _next_dose(self) -> None:
        self.index += 1
        self.help_at = None
        if self.index < len(self.doses):
            self._go(MED_PROMPT)
        else:
            self._after_last_dose()

    def _after_last_dose(self) -> None:
        """The slot's doses are done: the wait for family's answer when any went to family, else the check-in when
        it is allowed, else rest (no watch after the slot since 0.17.0)."""
        if self.awaiting:
            self._go(AWAIT_FAMILY)
        else:
            self._go(CHECKIN if self._may_chat() else WIND_DOWN)

    def _finish(self, result: str) -> None:
        self.watch_chat.cancel()
        self._discard_wake_audio()
        if self.wake_call and self.wake_move is not None:
            self.wake_move.timeline()
        log.info("slot %s finished: %s %s", self.task_id, result, self.outcomes)
        self._stop_chat_follow(f"the slot finished ({result})")
        self._sync_mood(SLEEP)
        self._sync_follow(SLEEP)
        self._sync_focus(SLEEP)   # the next task starts with the stream as it was made and the refresh free
        self.result = result
        self.done = True
        self.state = SLEEP
        self.gesture_mode = None   # robot.sleep() stops any gesture before it moves
        self.stream.set_max_fps(None)   # a companion session cut short leaves no slow camera for the next task
        self._sync_voice()

    def _enter_waiting_other_client(self) -> None:
        self._drop_session()
        if self.state == WAITING_OTHER_CLIENT:
            self.since = self.clock.monotonic()
            return
        self.resume_state = self.state
        self._go(WAITING_OTHER_CLIENT)

    @staticmethod
    def _unresolved(dose: dict) -> bool:
        return dose.get("intake_stats") not in RESOLVED

    @staticmethod
    def _waits_for_meal(dose: dict) -> bool:
        return dose.get("after_meal") is True

    def _to_prompt(self, dose: dict) -> bool:
        """A dose to prompt: unresolved, not postponed for a meal or waiting for family, and, once family said not taken,
        one of those. A dose sent to family before a restart may come back pending while another is prompted (family
        said "not taken"): it is prompted again only once the wait has read that answer (_family_denied), never on
        the old request, whose "denied" would then undo a dose recorded meanwhile."""
        return (self._unresolved(dose) and dose["intk_id"] not in self.awaiting
                and dose["intk_id"] not in self.meal_postponed
                and (self.retrying is None or dose["intk_id"] in self.retrying))

    def _confirm_source(self, dose: dict, latest: dict) -> str:
        if not dose.get("supported", False):
            return "unsupported_dose"
        if not self.task.get("auto_record", False) or latest.get("auto_commit") is False:
            return "auto_record_off"
        if latest.get("degraded"):
            return "degraded"
        return "uncertain_detection"

    def _outcome_detail(self) -> dict:
        return {str(intk_id): outcome for intk_id, outcome in self.outcomes.items()}

    def _latest(self) -> dict:
        """The attached session's latest answer. A verified one is a sighting when that answer came
        (MonitorStream.latest_at), never later: after the camera stops, the last answer is not read as the patient
        still in view (the rest rule, and who a refused dose may be explained to, _explain)."""
        latest = self.stream.latest
        if not self.monitor or not latest or not same_session(self.monitor, latest):
            return {}
        if latest.get("identity_status") == "verified" and self.stream.latest_at is not None:
            self.seen_at = self.stream.latest_at
            if self.fast_checkin and self.checkin_verified_at is None:
                self.checkin_verified_at = self.seen_at
            if self.wake_call:
                self._end_wake_waiver("the camera sees the patient")
        return latest

    async def _robot(self, name: str, *args):
        if name == "sleep" and self.follow is not None:
            self.follow.stop()
        if name in ("wake", "sleep"):
            self.pose_owned = True   # attempted fault-guarded rest also fulfils the inherited pose obligation
        return await self.run_blocking(getattr(self.robot, name), *args)

    async def _checkin_hold_head(self):
        """A fresh check-in opens its chat while the head centres. Serialise this existing move behind any scan,
        without cancelling a worker thread (cancellation cannot stop its SDK call). Face following starts only
        once centring finishes, and shutdown drains both moves before sleeping, so no late move wakes the robot.
        Wake calls use the same placement contract, behind their wake move. Other visits retain their blocking hold.
        With gestures off and a follower, wait for those moves but skip centring: take over the measured pose."""
        if not (self.fast_checkin or self.wake_call):
            if self.gestures or self.chat_follow is None:
                await self._robot("hold_head")
        elif self.checkin_center is None:
            async def centre():
                try:
                    if self.wake_call and self.wake_move is not None:
                        await self.wake_move.wait()
                    if self.checkin_move is not None:
                        await self.checkin_move
                    if self.gestures or self.chat_follow is None:
                        await self._robot("hold_head")
                    self._start_chat_follow()
                except Exception:
                    log.exception("slot %s: check-in head centring failed", self.task_id)
                    self.stop("bridge_error")
            self.checkin_center = asyncio.create_task(centre())

    async def _stop_checkin_startup(self):
        """Own all early work until it ends: camera cancellation cannot attach a monitor after shutdown, and
        the SDK's blocking movements must finish before sleep. Fresh check-ins and wake calls own these tasks."""
        ack, self.wake_ack = self.wake_ack, None
        if ack is not None:
            if not ack.done():
                ack.cancel()
                await asyncio.gather(ack, return_exceptions=True)
            elif not ack.cancelled():
                ack.exception()
        if self.wake_move is not None:
            if self.wake_move.task.done():
                if not self.wake_move.task.cancelled():
                    self.wake_move.task.exception()
            else:
                await asyncio.gather(asyncio.shield(self.wake_move.task), return_exceptions=True)
        camera, self.checkin_camera = self.checkin_camera, None
        if camera is not None:
            if not camera.done():
                camera.cancel()
                await asyncio.gather(camera, return_exceptions=True)
            elif not camera.cancelled():
                camera.exception()   # retrieve an early failure even when stop arrived before SEARCHING
        for task in (self.checkin_move, self.checkin_center):
            if task is not None and task.done() and not task.cancelled():
                task.exception()
        moves = [task for task in (self.checkin_move, self.checkin_center) if task is not None and not task.done()]
        if moves:
            await asyncio.gather(*moves, return_exceptions=True)

    async def _play(self, clip_id: str) -> bool:
        return await self._speak(self.clips.play, clip_id)

    def _about_to_say(self, text: str) -> None:
        if self.voice is not None:
            self.voice.note_spoken(text)   # hearing it back through the microphone isn't the patient answering
        subtitles.show(self.robot, text)

    async def _speak(self, play, *args):
        """Play a clip with the listener muted, so the robot never hears its own prompts."""
        if self.voice is not None:
            self.voice.hold()
        try:
            return await self.run_blocking(play, *args)
        finally:
            if self.voice is not None:
                self.voice.release()

    def _refresh_lines(self) -> None:
        """Bring the kept copies of Reachy's lines in the live voice up to date, in the background: never a wait
        before the greeting, and a copy the server no longer serves is dropped (bridge/lines.py)."""
        if self.lines is not None:
            # Search and meal lines fetch their own current copies. Search I/O
            # runs in a cancellable task beside scanning and face verification.
            self.lines.refresh(LINE_IDS if self._is_checkin_task() else
                               [line_id for line_id in LINE_IDS if line_id not in ON_DEMAND_LINES])

    async def _play_line(self, line_id: str, text: str | None = None) -> bool:
        """Reachy's own line from its kept copy in the live voice (bridge/lines.py), through robot.play_clip with the
        listener held and told the words (`text`), as _say does. False without a kept copy, or when looking it up or
        playing it failed (logged; never the slot's end): the caller then says the line the usual way."""
        if self.lines is None:
            return False
        try:
            path = self.lines.kept(line_id)
            if path is None:
                return False
            if text:
                self._about_to_say(text)
            return bool(await self._speak(self.robot.play_clip, path))
        except Exception as error:
            log.warning("slot %s: the kept %s line could not be played (%s); Reachy says it itself", self.task_id,
                        line_id, type(error).__name__)
            return False

    # ── listening for "I finished" ───────────────────────────────────────
    def _may_listen(self) -> bool:
        return self.voice is not None and self.voice.available and bool(self.task.get("microphone"))

    def _is_checkin_task(self) -> bool:
        return self.task.get("reason") == "checkin"

    def _may_chat(self) -> bool:
        """A check-in needs every check-in consent (task["checkin"]), the patient's microphone consent as the
        heartbeat last said it (task["microphone"]), ears and a voice."""
        return (self.outcomes.get("checkin") != "risk"
                and self.voice is not None and self.voice.available and self.speaker is not None
                and self.speaker.available and bool(self.task.get("checkin")) and bool(self.task.get("microphone")))

    def _may_go_live(self) -> bool:
        """A live chat needs the server's go-ahead (task["live"]: its test switch, the robot's live voice switch,
        check-in consent and a usable live model), the patient's microphone consent, and Reachy's own voice: the
        server has Reachy say the help line itself, never GPT-Live. The server starts GPT-Live only when the robot
        hears the patient begin to speak while its camera recognises them (camera first), so it also needs the
        listener's voice detector (speech_models_dir) and the companion's camera session: without either the patient
        would talk to a Reachy that never answers, and today's chat runs instead. A confirmed wake already has the
        server's camera-first waiver: its camera may attach in the background while the socket opens."""
        return (bool(self.task.get("live")) and bool(self.task.get("microphone")) and self.speaker is not None
                and self.speaker.available and speech_models_dir(self.voice) is not None
                and (self.monitor is not None or self._wake_waived(self.clock.monotonic())))

    async def _say(self, text: str | None, stats: dict | None = None, lively: bool = True,
                   clip: dict | None = None) -> bool:
        """Speak a check-in line; `stats` receives the speaker's timings. In the conversation Reachy's antennas
        move from its first sound until it has finished (unless not `lively`: the help line after a risk is said
        still), then it is still again to listen.

        `clip`: the server's {"id": "speech", "key"} for these words (the text chat's opening and replies, a
        refusal's sentence; quick fixes of 19 Oct 2026). Their WAV in the live voice is fetched (at most
        SPEECH_CLIP_SECONDS), checked and played; a clip that does not come or does not play leaves the words to
        Matcha, as before. `stats` then says which voice spoke (tts_voice), and either voice's timings count from
        before the clip's fetch."""
        if not text:
            return False
        started = self.clock.monotonic()
        data = await self._fetch_speech(clip)
        if self.speaker is None and data is None:
            return False
        self._about_to_say(text)
        chatting = self.state == CHECKIN and self.chat_id is not None
        on_audio = (lambda: self._gesture("speak")) if chatting and lively else None
        if chatting and not lively:
            self._gesture(None)
        try:
            if data is not None:
                if await self._say_clip(data, stats, started, on_audio):
                    return True
                if self.speaker is None:
                    return False
            waited = self.clock.monotonic() - started   # the clip's fetch (and a failed play) before Matcha began
            if not chatting:
                said = bool(await self._speak(self.speaker.say, text, stats))
            else:
                said = bool(await self._speak(self.speaker.say, text, stats, on_audio))
            if stats is not None and clip is not None and said:   # without Matcha (0.18.0) nothing was said
                stats["tts_voice"] = "matcha"
                for key in ("tts_first_audio_ms", "tts_total_ms"):   # what the patient waited, as for the GPT clip
                    if isinstance(stats.get(key), int):
                        stats[key] += _ms(waited)
            return said
        finally:
            if chatting:
                self._gesture(None)

    async def _fetch_speech(self, clip) -> bytes | None:
        """The WAV of the words `clip` names (AppClient.speech_clip), at most SPEECH_CLIP_SECONDS; None without a
        clip, or when none came (logged once per streak: Matcha says the words)."""
        if not is_speech_clip(clip, self.app):
            return None
        try:
            data = await fetch_speech(self.app, clip, self.language, SPEECH_CLIP_SECONDS)
            why = "none on the server"
        except Exception as error:   # asyncio.TimeoutError included; AppClient itself never raises
            data, why = None, type(error).__name__
        if data is None and not self.speech_failed:
            log.warning("slot %s: a sentence in the live voice did not come (%s); Reachy says it itself",
                        self.task_id, why)
        self.speech_failed = data is None
        return data

    async def _say_clip(self, data: bytes, stats: dict | None, started: float, on_audio) -> bool:
        """Play the server's WAV of a sentence (`_play_speech`) with the listener held; False when it is no WAV the
        player reads or did not play (logged)."""
        first: list[float] = []

        def audio_starts() -> None:
            first.append(self.clock.monotonic())
            if on_audio is not None:
                on_audio()

        try:
            played = bool(await self._speak(self._play_speech, data, audio_starts))
        except Exception as error:
            log.warning("slot %s: a sentence in the live voice could not be played (%s); Reachy says it itself",
                        self.task_id, type(error).__name__)
            return False
        if played and stats is not None:
            stats.update({"tts_voice": "gpt", "tts_total_ms": _ms(self.clock.monotonic() - started)})
            if first:
                stats["tts_first_audio_ms"] = _ms(first[0] - started)
        return played

    def _play_speech(self, data: bytes, on_audio) -> bool:
        """Blocking: the WAV written to a temporary file, read back as the player reads it (16-bit PCM with sound in
        it; ValueError otherwise), played with robot.play_clip, deleted."""
        handle, name = tempfile.mkstemp(prefix="medcare-speech-", suffix=".wav")
        os.close(handle)
        path = Path(name)
        try:
            path.write_bytes(data)
            samples, rate = read_wav(path)
            if not len(samples) or rate <= 0:
                raise ValueError("no sound in it")
            on_audio()
            return bool(self.robot.play_clip(path))
        finally:
            path.unlink(missing_ok=True)

    def _sync_mood(self, state: str) -> None:
        """Emotion samples count towards the dose only from the prompt until it is resolved or left."""
        if self.mood is None:
            return
        try:
            if state == WATCHING and self.state != WATCHING:
                self.mood.begin(self.doses[self.index]["intk_id"] if self.index < len(self.doses) else None)
            elif state != WATCHING and self.state == WATCHING:
                self.mood.end()
        except Exception:   # a soft cue, never the dose's flow
            log.exception("mood tracking failed")

    def _sync_focus(self, state: str) -> None:
        """A dose task's camera (DOSE_FOCUS): no emotion scored on the robot outside the watch (the stream reads the
        mood window _sync_mood opens: service.py gives the stream and the slot the same engine), the intake at the
        camera's own rate, and no background refresh of the kept lines during the intake (a line the dose needs now is
        still fetched). A check-in task's search, the chat, the wait for family and the rest are as before."""
        focus = None if self._is_checkin_task() else DOSE_FOCUS.get(state)
        self.stream.focus(focus)
        if self.lines is not None:
            self.lines.hold(focus == "intake")

    def _sync_follow(self, state: str) -> None:
        if self.follow is None:
            return
        if state == WATCHING and self.state != WATCHING:
            self.follow.start()
        elif state != WATCHING and self.state == WATCHING:
            self.follow.stop()

    async def _follow_face(self, latest: dict, now: float) -> None:
        """Keep the head on the verified face (the server's target_box); nothing while a candidate event is being
        verified, so the hand-to-mouth detector works on a still camera."""
        if self.follow is None:
            return
        if latest.get("candidate"):
            self.follow.pause("a hand-to-mouth check")
            return
        self.follow.resume()   # fresh boxes settle again after the check
        await self.run_blocking(self.follow.update, patient_box(latest), now)

    # ── the chat's face following (0.18.5, follow.ChatFollower) ──────────
    def _start_chat_follow(self) -> None:
        """After startup motion, follow from hold_head's placement, or take over the measured pose with gestures off.
        Both chats (including a live fallback) use their own task (_chat_follow_loop), in CHECKIN only, with the
        follower built by follow_face_chat independently of checkin_gestures. Robot refusals still latch it off."""
        follower = self.chat_follow
        if (self.fast_checkin or self.wake_call) and self.checkin_center is not None and not self.checkin_center.done():
            if asyncio.current_task() is not self.checkin_center:
                return   # the existing hold is still moving; it starts following itself when placed
        if follower is None or self.done or self.state != CHECKIN or self.stop_reason:
            return
        try:
            if follower.active:   # release the previous gaze before the new placement or measured takeover
                follower.stop("started again")
            follower.start()
        except Exception:
            log.exception("slot %s: the chat's face following could not start", self.task_id)
            return
        self._keep_chat_follow()

    def _keep_chat_follow(self) -> None:
        """The following's task runs on the session's loop while the follower is on (a task whose loop ended, as each
        test tick's does, is made again here by the next tick of today's chat)."""
        follower = self.chat_follow
        if follower is None or not follower.active:
            return
        task = self.follow_task
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.follow_task = loop.create_task(self._chat_follow_loop(), name=f"chat-follow-{self.task_id}")

    def _stop_chat_follow(self, why: str) -> None:
        """Stop following and let the gaze ease back to the front (ChatFollower.stop: never a goto, nothing after a
        fault): on leaving CHECKIN, at the chat's end, the companion's own endings, the live chat's decided ending,
        the slot's end. Its task is cancelled. Never raises."""
        task, self.follow_task = self.follow_task, None
        if task is not None and not task.done():
            task.cancel()
        follower = self.chat_follow
        if follower is None or not follower.active:
            return
        try:
            follower.stop(why)
        except Exception:
            log.exception("slot %s: the chat's face following could not stop cleanly", self.task_id)

    async def _chat_follow_loop(self) -> None:
        """The chat's face following, every CHAT_FOLLOW_POLL_SECONDS while its follower is on; an error is logged once
        and ends it for this chat (it never retries a robot call)."""
        while self.chat_follow is not None and self.chat_follow.active:
            try:
                await self._chat_follow_step()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("slot %s: the chat's face following failed; it stops for this chat", self.task_id)
                self._stop_chat_follow("it failed")
                return
            await asyncio.sleep(CHAT_FOLLOW_POLL_SECONDS)

    def chat_face(self) -> list | None:
        """The face the chat's head turns to, or None: outside CHECKIN too."""
        return self.eyes_face() if self.state == CHECKIN else None

    def eyes_face(self) -> list | None:
        """The face the eyes on Kebbi's screen look at now, read by its host (any thread: it only reads). In a chat
        follow.chat_box; while medicine is given the patient alone, whoever else is in view (the user, 29 Dec 2026). None:
        nobody, or an answer of another session or older than CHAT_FOLLOW_STALE_SECONDS."""
        monitor, latest, at = self.monitor, self.stream.latest, self.stream.latest_at
        if (self.done or not monitor or not latest or not same_session(monitor, latest)
                or at is None or self.clock.monotonic() - at > CHAT_FOLLOW_STALE_SECONDS):
            return None
        return chat_box(latest) if self.state == CHECKIN else patient_box(latest)

    async def _chat_follow_step(self) -> None:
        """One look at the camera stream's latest answer for the chat's following: chat_face()'s box (without one the
        follower holds, then eases to the front), in CHECKIN only, while a chat runs. A decided live chat ending stops
        it; it holds the gaze (pause) while `_follow_hold_reason` says."""
        follower = self.chat_follow
        if follower is None or not follower.active:
            return
        if self.done or self.state != CHECKIN or self.stop_reason:
            self._stop_chat_follow("the chat is over")
            return
        chat = self.live
        if chat is not None and (getattr(chat, "closing", False) or self.live_ending is not None):
            self._stop_chat_follow("the live chat's ending is decided")
            return
        if chat is None and self.chat_id is None:
            return   # between the chats (a live chat's end, before today's chat goes on): nothing to follow
        latest = self.stream.latest
        if not self.monitor or not latest or not same_session(self.monitor, latest):
            latest = {}
        why = self._follow_hold_reason(chat, latest)
        if why is not None:
            follower.pause(why)
            return
        follower.resume()
        await self.run_blocking(follower.update, self.chat_face())   # timed on the follower's own clock

    def _follow_hold_reason(self, chat, latest: dict) -> str | None:
        """Why the chat's gaze holds where it is now, or None: a hand-to-mouth check (latest.candidate: the intake in
        a chat needs a still camera), a recorded move playing, the live chat's bystander posture while it turns the
        head to the people talking (side -1 or 1; from 0.18.8 never for side 0, which turns nothing: the server's
        posture for a lone patient who looks away or is out of view, the user's decision of 17 Nov 2026), a tool
        motion running or waiting (an emote, a dance, an emotion move: gotos that end at
        the front, where the gaze then turns back from), the live chat's help line, today's help or closing line, and
        today's chat's thinking motion (its recorded move and sway turn the head under a still gaze, so a box from a
        frame taken a moment earlier would be aimed through the wrong head pose: ChatFollower's settle sees only the
        gaze)."""
        if self.follow_hold is not None:
            return self.follow_hold
        if self.gesture_mode == "think":
            return "the thinking motion turns the head"
        if latest.get("candidate"):
            return "a hand-to-mouth check needs a still camera"
        if getattr(self.robot, "dancing", False):
            return "a recorded move plays"
        if chat is not None:
            if getattr(chat, "footing_side", None) in (-1, 1):
                return "the bystander posture turns the head"
            hardware = getattr(chat, "hardware", None)
            if hardware is not None and getattr(hardware, "pending_motion_jobs", 0):
                return "a tool motion runs or waits"
            if getattr(chat, "help_line", False):
                return "the help line is said"
        return None

    def _mood_evidence(self) -> dict:
        if self.mood is None:
            return {}
        try:
            summary = self.mood.summary()
        except Exception:
            log.exception("mood summary failed")
            return {}
        compute = getattr(self.stream, "emotion_compute", None)
        if callable(compute):
            summary = {**summary, "compute": compute()}
        return {"emotion": summary}

    def _sync_voice(self) -> None:
        if self.voice is None:
            return
        if not self.done and self.state == CHECKIN:
            self.voice.set_active(self.chat_id is not None and self._may_chat(), mode="chat")
        elif not self.done and self.state in QUESTIONS:
            self.voice.set_active(self._may_listen(), mode=QUESTIONS[self.state])
        else:
            self.voice.set_active(not self.done and self.state == WATCHING and self._may_listen()
                                  and self.clock.monotonic() >= self.listen_at, mode="done")

    def _note_done(self, now: float) -> None:
        if self.done_at is not None or not self._may_listen():
            return
        word = self.voice.heard_since(self.since)
        if word:
            log.info("slot %s: patient says the dose is finished", self.task_id)
            self.done_at, self.done_word = now, word

    async def _answer_utterance(self) -> None:
        """WATCHING: the moment the listener's voice detector closes what the patient said, before it is decoded
        (~12 s on the Pi), Reachy says 「嗯」 so they know it heard, as in the check-in (`_start_ack`: not waited for,
        the listener told for its echo guard). Once per utterance; none once the claim is heard (its thanks
        follows), none for speech that began while Reachy's 「嗯」 could be echoing, nothing without the clip."""
        if self.done_at is not None or not self._may_listen():
            return
        ended = self.voice.heard_pause()   # None while Reachy speaks, and for words from before it last spoke
        if ended is None or ended == self.acked:
            return
        self.acked = ended
        try:
            await self.run_blocking(self._start_ack)
        except Exception:   # a courtesy: never worth the dose's flow
            log.exception("slot %s: the 「嗯」 while watching failed", self.task_id)

    def _walked_away(self, identity, now: float) -> bool:
        if identity == "verified":
            self.away_since = None
            return False
        if self.away_since is None:
            self.away_since = now
        return now - self.away_since >= AWAY_TIMEOUT

    async def _check_wrong_person(self, identity) -> None:
        if identity not in ("mismatch", "ambiguous"):
            self.wrong_since = None
            self.wrong_announced = False
            return
        now = self.clock.monotonic()
        if self.wrong_since is None:
            self.wrong_since = now
        elif not self.wrong_announced and now - self.wrong_since > WRONG_PERSON_SECONDS:
            self.wrong_announced = True
            await self._play("waiting_for_patient")

    async def _refresh_doses(self) -> None:
        current = await self.app.tasks_current()
        if not current or current.get("task_id") != self.task_id:
            raise TaskGone(self.task_id)
        fresh = {dose["intk_id"]: dose for dose in current.get("doses", [])}
        for dose in self.doses:
            dose.update(fresh.get(dose["intk_id"], {}))
        for key in ("auto_record", "microphone", "checkin", "live"):
            if key in current:
                self.task[key] = current[key]
        if current.get("expires_at"):
            self.task["expires_at"] = current["expires_at"]

    async def _recover(self) -> None:
        """After a 409 on the monitor stream: re-read the doses, then the state handler restarts the session."""
        await self._refresh_doses()
        self.needs_recovery = False
        if self.state in (MED_PROMPT, WATCHING):
            dose = self.doses[self.index]
            if not self._unresolved(dose):
                self.outcomes[dose["intk_id"]] = {"taken": "recorded", "pending_confirmation": "needs_confirm"}.get(
                    dose.get("intake_stats"), "already_resolved")
                self._next_dose()

    async def _advance(self, target: str, detail: dict | None = None) -> None:
        if target == "completed":
            await self._advance("in_progress")
        if target in OPEN_ORDER:
            current = OPEN_ORDER.index(self.status) if self.status in OPEN_ORDER else 0
            steps = OPEN_ORDER[current + 1:OPEN_ORDER.index(target) + 1]
        else:
            steps = (target,)
        for status in steps:
            try:
                response = await self.app.task_status(self.task_id, status, detail if status == target else None)
                if status == "searching" and isinstance(response, dict) and "search_seconds" in response:
                    self._search_timing(response)
            except SessionLost as exc:
                log.warning("task %s: status %s refused (%s)", self.task_id, status, exc.detail)
            else:
                if status not in OPEN_ORDER:
                    self.final_status_posted = True
            self.status = status

    async def _ensure_session(self, mode: str, intk_id: int | None = None) -> None:
        companion = self.companion_since is not None and mode == "observe"
        if self.monitor is not None and self.monitor_key == (mode, intk_id) and self.monitor_companion == companion:
            return
        await self._end_session()
        self.monitor = await self.app.monitor_start(mode, intk_id, self.task_id, companion=companion)
        self.monitor_key = (mode, intk_id)
        self.monitor_companion = companion
        self.stream.attach(self.monitor)
        if self.fast_checkin and self.checkin_camera_at is None:
            self.checkin_camera_at = self.clock.monotonic()

    def _drop_session(self) -> None:
        self.stream.detach()
        self.monitor = None
        self.monitor_key = None

    async def _end_session(self) -> None:
        monitor = self.monitor
        self._drop_session()
        if monitor:
            try:
                await self.app.monitor_end(monitor["session_id"], monitor["generation"])
            except (SessionLost, AppUnreachable):
                pass   # already gone, or the server evicts it once landmarks stop

    def _end_chat_events(self) -> None:
        """The chat is over: every hand-to-mouth event its camera session has reported so far happened during it
        (Reachy's last line included), and so did one the server reports later for a frame already streamed (an
        answer still on its way). `_forward_extra_events` sends none of them to family. The same at the end of the
        meal answer's window (MEAL_ANSWER, and the meal_not_yet line after it): the patient faced Reachy and talked."""
        for event in self._latest().get("extra_events") or []:
            if event.get("event_id"):
                self.sent_extra.add(event["event_id"])
        if self.monitor is not None:
            self.chat_end = (self.monitor["session_id"], self.stream.frame_seq)

    async def _help_line(self) -> None:
        """The server heard words that screen as a risk from the 「我吃完了」 listener (5 Dec 2026: during a dose they
        were never checked) and alerted family: Reachy says the help line it sent, once a visit, and the visit goes on."""
        text = self._latest().get("help_line")
        if not text or self.help_said:
            return
        self.help_said = True
        log.warning("slot %s: the patient's words screen as a risk: Reachy says the help line", self.task_id)
        await self._family_line("helpline", text)

    async def _forward_extra_events(self) -> None:
        latest = self._latest()
        chat_end = self.chat_end if self.chat_end and self.chat_end[0] == latest.get("session_id") else None
        for event in latest.get("extra_events") or []:
            event_id = event.get("event_id")
            if not event_id or event_id in self.sent_extra:
                continue
            seq = event.get("frame_seq")
            if self.state in (CHECKIN, AWAIT_FAMILY, *QUESTIONS) or (
                    chat_end and seq is not None and int(seq) <= chat_end[1]):
                # The companion's camera only tells who is there: a hand at the mouth while chatting (a drink, a
                # snack) is no news for family, and at COMPANION_CAPTURE_FPS the detector isn't calibrated. While
                # Reachy waits for family's answer they are judging the dose's own video: no extra reports. While
                # the patient answers the meal question (a cough, wiping the mouth) nothing has been prompted yet.
                self.sent_extra.add(event_id)
                continue
            try:
                await self.app.extra_event(self.task_id, event_id, event.get("decision"),
                                           float(event.get("confidence") or 0))
            except (SessionLost, RequestRejected) as exc:
                log.warning("extra event %s not stored: %s", event_id, exc)   # never worth aborting the slot
            self.sent_extra.add(event_id)

    async def _fail_closed(self, reason: str) -> None:
        """App lost or authorisation withdrawn: stop streaming and put the robot to sleep, no app calls."""
        await self.watch_chat.stop()
        await self._stop_speech_wobble(reason)
        self._discard_wake_audio()
        await self._stop_search_speech()
        await self._stop_checkin_startup()
        self._stop_chat_follow(f"the slot stops ({reason})")
        self._drop_session()
        try:
            await self._robot("sleep")
        except Exception:
            log.exception("robot sleep failed")
        self._finish(reason)

    async def _shutdown(self, reason: str, status: str | None) -> None:
        """Best-effort: end the monitor session and any check-in, report the task status, sleep the robot."""
        await self.watch_chat.stop()
        await self._stop_speech_wobble(reason)
        self._discard_wake_audio()
        await self._stop_search_speech()
        await self._stop_checkin_startup()
        self._stop_chat_follow(f"the slot stops ({reason})")   # before the sleep's goto
        monitor = self.monitor
        self._drop_session()
        if self.chat_id:
            chat_id, self.chat_id = self.chat_id, None
            try:
                await self.app.conversation_end(chat_id, "stopped")
            except BridgeError:
                pass
        try:
            if monitor:
                await self.app.monitor_end(monitor["session_id"], monitor["generation"])
        except BridgeError:
            pass
        if status:
            try:
                await self._advance(status, {"reason": reason, "outcomes": self._outcome_detail()})
            except BridgeError as exc:
                log.warning("could not report %s: %s", status, exc)
        try:
            await self._sleep_after_task()
        except Exception:
            log.exception("robot sleep failed")
        self._finish(reason)
