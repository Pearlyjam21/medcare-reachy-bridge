---
title: MedCare Reachy
emoji: 💊
colorFrom: blue
colorTo: green
sdk: static
pinned: false
short_description: Medication-time companion that reminds and watches each dose
tags:
 - reachy_mini
 - reachy_mini_python_app
---

# MedCare Reachy

A Reachy Mini app that turns the robot into a medication-time companion for a MedAiCarePlus home server. At dose
time the server sends the robot a reminder task. The robot wakes, looks for the patient, asks them to take each
medicine with a short prerecorded prompt, and watches with its own camera. **Intake tracking and emotion run on the
robot**: it sends the server landmark points and emotion scores, plus two snapshots a second that the server uses only
to confirm it's the enrolled patient (the face data stays on the server). The server decides what is recorded.
Anything it can't verify goes to a family member to confirm on LINE.

**This app needs a MedAiCarePlus server on your home network.** On its own it does nothing.

## Setup

1. In the MedAiCarePlus web app: **Settings → Reachy robot** → read and accept the robot notice → **Pair**. Copy the
   robot key (`rdv1.…`); it is shown only once.
2. On the server, let the robot reach the device port: set `DEVICE_BIND` in `.env` to the server's home-network IP
   and restart (`docker compose up -d app`). Never expose this port to the internet.
3. Install **MedCare Reachy** from the robot's dashboard and open its settings page. Enter the server address
   (e.g. `http://192.168.1.20:8001`) and the robot key, then **Save and connect**.

The vision and emotion models ship inside the app (about 55 MB) and are checked against pinned SHA-256s at every start; nothing
is downloaded at run time.

## What it does and doesn't do

- Reminds, finds the patient, prompts each medicine, and watches for hand-to-mouth movement. **It cannot identify
  which pill was taken or how many.**
- Never decides on its own that a dose was taken; the server records under its own policy.
- Follows the server's overdose protection: when the server refuses a dose (not due yet, too soon after the last one,
  the day's maximum reached, or missed too long ago), the robot says the server's one-sentence reason once and moves
  on to the next medicine. It never retries that dose in the same reminder.
- Fails safe: stops and puts the robot to sleep if the server is unreachable or the robot key is revoked.
- Uses the microphone only while the patient's microphone consent is on: to hear 「我吃完了」 while a dose is
  watched, and to talk in check-ins.
- **Not a medical device.** Prototype software. Prompt wording is pending clinician review, and no voice clips are
  included yet, so the robot is silent until they're added.

## How vision runs on the robot

The Reachy Mini Wireless's Raspberry Pi 4 can't load the MediaPipe library (its ARM64 builds need AES instructions the
Pi lacks; 0.1.0 crashed with `SIGILL … compiled with aes enabled`). 0.2.0 runs the same MediaPipe Tasks models the web
app's browser uses (face, hand, pose-lite), converted to ONNX, on ONNX Runtime, which Reachy Mini's own software
already uses on the robot. The detection, cropping and tracking steps around the models are reimplemented in numpy.
No MediaPipe, OpenCV or AES instructions are needed.

Emotion uses the MedAiCarePlus server's own seven-emotion model, also on ONNX Runtime, at most twice a second, and
only on the face the server has confirmed is the patient, never while a hand covers the mouth. The server re-checks
both rules before it accepts a score. Its scores match the server's to within 0.02.

Checked against the real MediaPipe on its sample images: face points within 1–2 px, hand points within 1–6 px, pose
within 5–8 px. On a moving clip the error is under 1 px, with the same frame-to-frame jitter
(`tests/test_vision_accuracy.py`, `tools/MODELS.md`).

## Emotion while a dose is watched (0.9.0)

From the prompt until the dose is resolved or left, the robot senses the patient's emotion from three things, the
way the [Reachy Mini Multimodal Emotion](https://huggingface.co/spaces/pearlyjam21/reachy_mini_multimodal_emotion)
app does: the **face** (the bundled `emotion_seed43` model, which is that app's FER+ MobileNetV3, on the face the
server verified, never with a hand at the mouth), the **voice** (its acoustic model, on each sentence the
"I finished" listener cuts; needs the microphone consent) and the **words** (its Traditional Chinese text model, on
the listener's transcript; left out for English). The three are fused with the weights from
[`pearlyjam21/multimodal-emotion-zh`](https://huggingface.co/pearlyjam21/multimodal-emotion-zh) (text 0.9, face 0.5,
voice 0.3); a modality without fresh evidence is left out, never counted as "neutral". The engine is in
`medcare_reachy/bridge/multimodal/` (`labels`, `fusion`, `speech` and `text` are the Space's own modules).

- The voice and text models (about 110 MB) are fetched from the Hub on first start with the robot's existing Hugging
  Face login (`hf auth login`, or `HF_TOKEN`), then reused from the cache. If they can't be had, emotion runs on the
  face alone and the log says so. `MULTIMODAL_MODELS_DIR` points at a local copy instead.
- What the server receives keeps its contract: with on-robot landmarks the score rides on the landmark packet as
  before; with streamed frames it goes along as an `emotion` form field of `/monitor/frame` (servers before the
  multimodal update ignore it). A dose watched in silence is reported exactly as 0.3.0 did (the face model's own
  softmax); only when a second modality is present are the fused probabilities sent.
- The dose's summary (average fused emotion, how many face, voice and text samples, which branches were on, where it
  was computed) is filed with the dose's confirmation evidence under `emotion`.

**Where it is computed.** From 0.18.3 the face is not scored on the robot during a dose task's search, meal question
and medicine prompt: the server scores the streamed frames (see Status). In the watch, and everywhere else, by
default on the robot (`emotion_compute: auto`). The governor
(`multimodal/governor.py`) hands over to the laptop when the robot scored fewer than half the frames due in the last
10 s, took over 0.5 s three times in a row, or failed three times in a row; the robot then only streams its camera
(even when it computes landmarks itself) and the server scores the frames with its own copy of the face model. After
60 s the robot is tried again. The settings page shows where emotion runs, the branches in use, the rate and the
reason for a fallback; "robot" and "laptop" pin the choice. Voice and words have no laptop path: a branch that fails
three times in a row is switched off for the session.

### Is the robot fast enough?

To keep up on a Pi, the detectors run every 3rd frame and pose every 2nd frame, and the three models run on separate
cores. The server only records automatically from sessions that keep **12 landmark frames per second**; below that,
every dose goes to a family member to confirm on LINE (nothing is recorded wrongly, it just isn't automatic). Measure it
on your robot over SSH:

```bash
/venvs/apps_venv/bin/python -m medcare_reachy.bench
```

While a reminder runs, the settings page also shows the live **Camera landmarks** rate.

## When the camera stops

From 0.7.0 the app watches its camera while it looks for the patient or watches a dose:

- **No new frame for 2 seconds** is a stall. The app logs an error with the robot daemon's media status and tries to
  get the camera back, at most once every 5 seconds: when the daemon says the camera was released, the app asks for it
  back; otherwise it reopens its own camera feed. A slow camera is not a stall; only a 2-second gap is. The stall is
  over only after 5 seconds of steady frames, so a camera that gives one frame and stops again is still in the same
  stall.
- **Still no steady frames 15 seconds after the stall began:** the app ends the search with the reason
  `camera_unavailable` and puts the robot to sleep. The server then handles the reminder as for a patient it could not
  find; the camera alone never records or skips a dose.
- **The speaker and microphone share the camera's link.** When the daemon refuses to give the camera back, they are
  off too. The app then asks for them back with the heartbeat and before each reminder or check-in, at most once a
  minute while the daemon keeps refusing, and when it gives up on the camera while they are still off, it logs an
  error saying so.
- The heartbeat tells the server the camera state, and the web app's Reachy card shows "Robot camera not working".

**Don't run TCU's Reachy AI Companion at the same time.** It connects to the robot without media
(`media_backend="no_media"`), and Reachy Mini's SDK 1.11.0 then makes the daemon release the camera and audio. This
app's camera feed stops. From 0.7.0 the app asks for it back when it notices, during a search or a dose watch (see
above), but the companion can take it again at any time. Disable the companion at boot over SSH
(`sudo systemctl disable --now reachy-ai-companion`); it also uses this app's port, 8042. To check the camera over
SSH: `curl -s localhost:8000/api/media/status` shows `"released": true` when another program took it, and
`curl -s -X POST localhost:8000/api/media/acquire` gives it back.

## Live voice check-ins (0.8.0, test)

From 0.8.0 a check-in can be a live voice chat with OpenAI's GPT-Live, **for testing only**: no patient notice covers
it yet. It runs only when the server allows it (`LIVE_VOICE_TEST=1` in the server's `.env`), the robot's "Live
voice (test)" switch is on in the web app's Reachy card, and a live model on the web app's AI connections card has
passed its Check. Otherwise check-ins work as before.

- The robot sends what its microphone hears to the MedAiCarePlus server as it hears it, and plays the voice the server
  sends back. The server talks with GPT-Live; the OpenAI key stays on the server.
- Reachy no longer waits for its own speech-to-text (about 9 seconds a turn): GPT-Live answers by itself.
- The server holds the start of every reply for 1.2 seconds and can stop Reachy's voice at once. When the patient
  talks about harming themselves, Reachy says the help line in its own voice and family are alerted, as in the text
  chat.
- While the chat runs, the server checks every 10 seconds that the robot is still paired and that the patient's
  consents and live switch are still on. If not, the chat ends; when only the memory consent was switched off, the
  check-in goes on as the text chat, without the notes.
- When the server can't reach GPT-Live, or GPT-Live or the server fails during the chat, the check-in goes on as the
  text chat. When OpenAI ends the session itself (its moderation), the server first judges the patient's last words:
  the text chat takes over only when the safety check answers explicitly that there is no risk. Any other answer, or
  none, counts as a risk: Reachy says the help line, family are alerted and the chat ends. When the robot's own
  connection to the server drops, the server ends that chat and the robot starts a new text chat.
- One sound owner: the app's speech listener pauses during the live chat, and Reachy's own lines go through the same
  speaker queue as GPT-Live's voice.
- It uses the `websockets` package, which the robot's apps environment already has.

## The medicine search's head sweep (awaiting live validation)

The dashboard's search time sets the pace: `media.medicine_sweep` is its only owner. A 20° step takes 0.8 s (a search
of 24 s or less) to 2 s (38.4 s or more), 1.3 s at the default 30 s. After each step really ends the head stands still
`MEDICINE_SCAN_HOLD_SECONDS` (1.2 s), so that a face can be recognised. A search under 16 s turns 20° to each side
instead of 40°. A resumed search is paced by the time it has left.

## Listen while talking (0.18.44, awaiting live validation)

The robot announces `barge_in` and enables it only when the server acknowledges it in `ready`.
`bridge/live_listening.py` owns residual echo filtering and speech-state reports. It feeds the existing
`petting.SpeakerEchoFilter` the exact PCM blocks pushed to the speaker, including fades. The hardware XMOS
AEC remains the first echo canceller. The same cleaned microphone frame goes to the server and the VAD;
there is no second microphone reader. Filtering runs off the event loop.

Every VAD start is reported before its speech state, including restarts within a second. While speech continues,
state reports come at most every 0.25 seconds, followed by a false edge. The server alone decides whether the
speech belongs to the patient using its existing energy and attention gates. It preserves an unheard reply
through a 1.2-second quiet grace; accepted speech over a playing GPT-Live reply sends a barge-in flush that
clears both the local queue and the SDK queue. GPT-Live keeps receiving the cleaned patient audio.

Relay lines and the help line remain protected, including their playback tail; a delayed barge-in flush cannot
cut them. An old server retains the old echo/onset guards. If an interrupted reply is not replaced after the
server's recovery wait, it sends the cached repeat line and falls back to text chat. The repeat clip must be
present. Echo-only rejection, double talk, long pauses, CPU cost and the complete recovery path still need
measurement on the robot; passing synthetic tests does not establish real-room echo rejection.

## Speech-to-text on the robot (19 Dec 2026, not installed yet)

When the server's speech-to-text does not answer, and always in the text chat, the robot reads the patient's words
itself. `bridge/stt.py` is the one owner of how: SenseVoice-Small, or Whisper Base when SenseVoice's two files are not
there, are not the pinned ones, or fail, also in the middle of a visit (the same words are then read again). The log
says which (`[STARTUP] speech-to-text on the robot: ...`, an ERROR when it is not SenseVoice) and so does the settings
page ("Speech to text on the robot"). Never both in memory.

The files are 230 MB and `scripts/install.sh` does not bring them. Once, with the robot idle:

    python tools/deploy_to_robot.py --speech-model --speech-from C:/medcareai/MedAiCarePlus/models/attention/sensevoice

Back to Whisper: remove `~/.medcare_reachy/models/stt/sensevoice` on the robot and restart the app. What it gains and
where it is worse was measured on the laptop: `C:/medcareai/notes/2026-12-19-board/stt-accuracy/README.md`.

## No Matcha (0.18.0, test)

From 0.18.0 小慈 speaks only in the live voice (GPT-Live's): the user asked on 15 Nov 2026 to remove the Matcha voice
from everything. `service.MATCHA_VOICE` is False, so the app never loads the Matcha model and never plays the deploy's
Matcha WAVs (`ClipPlayer(wavs=False)`, `Speaker(matcha=False)`). Every line comes from the server: its kept copies of
Reachy's lines (`~/.medcare_reachy/lines`, the same voice of 0.16.0 and 0.17.0), its sentence clips for the text chat's
replies, a refusal's sentence and the pet cam's lines, the medicine-name clips, and GPT-Live itself.

- A line with no copy in the live voice is **not said** (one WARNING, then every 20th; never the words), where 0.17.2
  said it in Matcha. So the robot is silent without the server's live voice: no live voice target on the server (its
  `LIVE_VOICE_TEST` and a checked live model), or before the copies are fetched the first time (the app fetches them
  at its start). The help line is a kept copy too; a risk still alerts family on the server whether or not it plays.
- Reachy still counts as having a voice, so check-ins and the live chat start as before.
- The deploy tool still renders the manifest's clips with Matcha on the robot (`tools/deploy_to_robot.py`); they are
  no longer played.

## Same voice (0.16.0, test)

From 0.16.0 Reachy's own lines around a live chat are heard in the live voice (GPT-Live's), not in Matcha: the
check-in greeting, the opening with the patient's name, the reminder lead-in, the repeat line, the help line, the rest
and medicine lines, and the wind-down. Update the MedAiCarePlus server at the same time; an older server has no lines
to give, and everything then sounds as in 0.15.0.

- The server renders each line once in the live voice (`GET /api/device/clips/line/{id}`) and the robot keeps a copy
  under `~/.medcare_reachy/lines/<language>/` (`LINES_DIR` in `service.py`, beside the deploy's clips, so a reinstall
  keeps it) with the server's key beside it. The copies are brought up to date in the background when the app starts
  and at each task, one at a time, never while Reachy waits to speak.
- Matcha stays as the fallback. A line whose copy is missing, out of date (the server's `clip` key differs), or
  cannot be read is said as before; a missing or out-of-date copy is fetched for next time. The help line keeps
  every rule it has: it plays at once, whole and still, and a live chat still needs Matcha for it.
- The greeting plays from the kept copy only when the task is a live check-in, and the wind-down only after a live
  chat; a text-chat check-in and a medicine reminder without a chat sound as before. After a live chat that ended with
  the patient's goodbye, or with Reachy's rest or medicine line, there is no wind-down line at all; after any other
  ending (a risk included) it plays.
- When the server has no live voice any more, the copies are dropped (the route answers 404), so an old voice is
  never played.
- Not in this version: the medicine reminder's own clips, the text chat's replies and openings, 「嗯」 and the thinking
  phrases stay Matcha.

## Companion session (0.9.0)

From 0.9.0 a check-in is a companion session: Reachy stays with the patient until they say goodbye (拜拜, 再見 and
similar). The same rules hold for the live voice chat and for the text chat; only the "brain" differs. Update the
MedAiCarePlus server at the same time: a robot older than 0.9.0 keeps its old rules, and an older server does not know
the new ones.

- When Reachy finds the patient, it greets them in its own voice and listens. The camera stays on during the chat, at
  2 frames a second.
- Live voice: GPT-Live starts only when the patient speaks and the camera recognised them in the last 15 seconds.
  After 30 seconds without the patient speaking, the server pauses GPT-Live (no cost while paused) and Reachy keeps
  listening; the patient's next words start it again, with the conversation so far. The robot tells the server when
  the patient starts to speak, with the speech listener's voice detector model; it ignores Reachy's own sound until
  about 0.75 seconds after it. Without that model, or if the detector fails, check-ins use the text chat.
- Reachy rests after 10 minutes with no voice and nobody seen: it says 「我先休息一下，有需要再叫我喔。」 and goes to
  sleep. While the patient is in view, it stays awake. From 0.18.4, while the camera works, a voice counts only when
  the patient was seen in the 15 seconds before it (`VOICE_SEEN_SECONDS`): a TV or people talking with nobody in view
  no longer keep it awake. Without a working camera every voice counts, as before.
- When a medicine falls due, Reachy says 「該吃藥囉，我們等一下再聊。」, ends the chat and starts the medicine reminder.
  It first lets the patient finish: words they have just said go to the server and get their answer, for at most
  30 seconds (`MEDICINE_WAIT_SECONDS`; in the live chat, until they stopped speaking 2 seconds before,
  `MEDICINE_SPEECH_GAP_SECONDS`). A dose the patient left pending before the chat counts as such a medicine when the
  server's reminder retry for it comes during the chat.
- Only a fresh camera answer counts as the patient in view: if the camera stops, Reachy rests after 10 minutes as if
  nobody were there. A live chat whose camera has not worked for 30 seconds (`CAMERA_LOST_SECONDS`) goes on as the
  text chat, because GPT-Live starts only for a patient the camera recognises.
- When GPT-Live cannot start for words the patient just said, Reachy asks 「不好意思，我剛剛沒聽清楚，可以再說一次嗎？」 and the
  text chat listens.
- The chat also ends on a risk (Reachy says the help line and family are alerted), a stop from the web app, or a
  consent withdrawn (the text chat too, at once, when the microphone consent is withdrawn). Once the server has ended
  a live chat, the robot never cuts its last line short for a medicine or a rest. There is no time limit any more.

## Status

- **0.18.53** (29 Dec 2026): a patient with no family linked confirms the dose aloud: 小慈 asks 「您的藥都吞下去了嗎？」 and hears the answer (`voice.dose_answer`, `bridge/session.py` DOSE_ANSWER). Yes records the dose, no goes on with the pill, an unclear answer is asked once more and then stays open. While medicine is given, the eyes on Kebbi's screen look at the verified patient and at nobody else (`SlotSession.eyes_face`). Not tried on the robot yet.
- **0.18.52** (29 Dec 2026): for a patient with no family linked, who confirms their own doses on their own LINE, 小慈 shows (and without the kept copy says) the server's words of her lines about the confirmation (the task's `lines`) instead of 「我請家人確認」 (`bridge/session.py` `_own_words`). Not tried on the robot yet.
- **0.18.51** (28 Dec 2026): after the pill 小慈 no longer waits up to 2 minutes for family: when the server says family's answer in the live chat (the task's `family_answer`), she says 「我在等待家人確認，請先不要再吃一次喔。」 and the chat starts at once (`bridge/session.py` `_answer_comes_in_chat`). Without a live chat she waits as before.
- **0.18.50** (28 Dec 2026): subtitles for a body with a screen (`robot.show_words`, only Kebbi's program has one): in a live chat the server's `words`, else her own lines, the clips' texts and the patient's words as the listener heard them (`bridge/subtitles.py`). On Reachy nothing changes. Not tried on the robot yet.
- **0.18.49** (28 Dec 2026): a body with a screen (`robot.show_page`, only Kebbi's program has one) says `pages` in the chat's start message and shows the server's `page` messages; it answers `page_result`. On Reachy nothing changes. Not tried on the robot yet.
- **0.18.48** (27 Dec 2026): asked who is there, the answer to the server's camera request also names whom the robot's face service knows in that same picture (`known`; `robot.known_faces`, which only Kebbi's program sets). Without it, as on Reachy, nothing changes. Not tried on the robot yet.
- **0.18.47** (27 Dec 2026): a chat with a visitor. A wake task with `guest` (the server's greeter spoke to somebody who is not the patient) counts every voice for the whole chat, whoever the camera verifies, and still rests after 30 s of quiet. No other task has `guest`, and without it nothing changes. Not tried on the robot yet.
- **0.18.46** (21 Dec 2026): in a chat the head turns to the visitor 小慈 greets or asks for a name: the server sends that face as `look_box` in the camera's answer, and `follow.chat_box` (its one reader) takes it before the patient's `target_box`; limits, settle, deadband and latches as before, and without a `look_box` (an older server too) nothing changes. A dose watch, identity, the emotion and `seen_at` never read it. `SlotSession.chat_face()` says whose face the chat looks at now; Kebbi's host uses it for the eyes on its screen. Not tried on the robot yet.
- **0.18.42** (7 Dec 2026): after a failed task poll the runner asks tasks/current before tasks/next. 小慈's Wi-Fi moved to another access point while tasks/next answered with a wake call's lease: the reply was lost, the task stayed leased on the server (tasks/next never hands it out again), she went back to sleep and every new call was busy until the lease lapsed. tasks/current hands the lost lease back, as after a restart.
- **0.18.43** (8 Dec 2026): the motor fault check is off (`media.MOTOR_FAULT_CHECK`, the user's choice). A motor error (a failed motion call, the daemon's backend error or a rising count of motor communication errors) is logged once per kind until the next wake and stops nothing, so 小慈 is never left standing after goodbye and a pulled antenna does not freeze her; motors not known to be on still stop the gaze. True brings the check back.
- **0.18.41** (7 Dec 2026): the head-sag check is off (`gestures.GAZE_SAG_CHECK`, the user's choice): with check-in gestures on again it tripped on 小慈's own moves in every chat (9.1-13.4° from the target) and then refused every motion until the next wake, the sleep move included, so she stayed standing after goodbye. A motor fault the daemon reports and motors not known to be on still stop every motion.
- **0.18.40** (7 Dec 2026): while 小慈 watches a medicine being taken, what the patient says (other than "I'm done") gets a short reply in the live voice through a text chat started with watch=true (bridge/watch_chat.py); the wake call waits until an older adult has finished (a pause under 1.5 s does not end the call, it looks back up to 6 s for a name said at the end, up to 15 s); refusals such as 「我不要啦」, 「免了啦」, 「我今天不吃」 and a repeated 「好了好了」 are understood; about a dozen rules moved to one owner each, each with a guard test.
- **0.18.39** (5 Dec 2026): "not eaten yet" postpones only the medicines taken after a meal; the others are prompted at once in the same visit (before, it postponed every medicine, before-meal ones too). The meal flag is read in one place (`_waits_for_meal`, guarded by a test) and `_to_prompt` alone leaves postponed doses out. 「我吃過藥了，昨天吃的」 and other claims that name another day (昨天, 前天, 上次, last night...) are no longer today's dose: one pattern, `_ANOTHER_TIME_ZH`/`_EN`, checked across the whole sentence. A failed transcription no longer stops the listener: in every mode it is logged once (mode and error type, never the words) and counts as nothing heard. The heartbeat's robot_reachable now means the daemon answers (media_status), not only that the SDK once connected; an outage is logged once, and once when it ends. The body-language test (POST /api/express) holds the robot's motion: a visit or a family call leased meanwhile starts once the test is over, and a wake call or a second test is refused.
- **0.18.38** (5 Dec 2026): in a chat the head looks up at most 5° (was 10°) while it follows the face: at 10° up it sagged, and the motor latch then refused the sleep move, so 小慈 stayed standing after the chat.
- **0.18.37** (5 Dec 2026): hears many more ways to say the medicine was taken, and no longer takes "that's great" or "I'm about to" for it; a face lost before the prompt is invited back instead of ending the visit silently; family's late "not taken" is passed on in the next visit; words that are a risk said while taking medicine (「我不想活了」) get the help line, which the server sends with the camera's answer after alerting family; talk of someone else's medicine (「我兒子也吃過這個藥」) is no longer taken for the patient's "I finished".
- **0.18.36** (4 Dec 2026): skipped doses end quietly; a patient's first refusal gets encouragement, a second asks family to help and leaves the dose open.
- **0.18.35** (4 Dec 2026): that search looks straight ahead first and no longer opens with the medicine-time line.
- **0.18.34** (4 Dec 2026): after family says a dose was not taken, the search for the patient has its own time (it kept the
  first search's clock and gave up at once).
- **0.18.32** (1 Dec 2026): chat face following no longer needs checkin_gestures ("Move while thinking and speaking"): with it off, the chat's gaze takes over the measured head pose, as the medicine watch does, at the chat's limits and 15 degrees/s; thinking, speaking antennas, idle moves and petting stay under that switch.
- **0.18.31** (1 Dec 2026): the head moves with Reachy's voice in a chat (the Pollen SDK's speech wobbling, on from the chat's first sound until it ends, never during the sleep move; settings switch speech_wobble, on by default, independent of checkin_gestures).
- **0.18.30** (1 Dec 2026): smooth medicine face following at 10 degrees/s, with chest framing, measured-pose takeover and the chat gaze safety guards.
- **0.18.29** (1 Dec 2026): shorten the live chat close handshake; cut noisy meal answers at 3 s; skip empty or very short final server stream health lines.
- **0.18.28** (1 Dec 2026): cache tunnel DNS in the app across Wi-Fi hiccups; report frame round trips, upload rate and dropped frames every 30 s and at session end.
- **0.18.27** (30 Nov 2026): the medicine sweep holds still while a face that is not the patient is being checked, so
  the not-the-patient line plays again (each 2 s sweep step held up the search loop and reset the 3 s count, so the line
  never played in 0.18.26); the sweep goes on once the line was said or the stranger left.
- **0.18.26** (30 Nov 2026): the medicine search sweeps gently for the whole search (20° steps of 2 s every 3.5 s,
  0° → 40° → −40° and back) instead of four fast 80° pans and a stop facing the seat at 10 s; the not-the-patient
  line waits up to 3 s for its copy in the live voice (it had 0.5 s, so it stayed silent over the tunnel).
- **0.18.25** (29 Nov 2026; not deployed): when the heartbeat says `task_due_handoff`, finish the chat's
  current reply and hand the patient to medicine without the medicine closing line or sleep. Only the next
  medicine lease marked `handoff: "chat"`, within 10 seconds and with healthy enabled motors, skips waking and
  announcing. Wait for the live confirmation to finish (or acknowledge a missing reply), then hold the final
  chat pose for 8 seconds of fresh server identity verification. Keep still for a face being verified, within
  the same 30-second search deadline. Keep today's dose prompts and watching; fall back to the ordinary search if the patient is not verified. The wake
  ear stays off between these slots. Unmarked medicine visits keep their existing line, sleep and full opening.
- **0.18.24** (28 Nov 2026; not deployed): listen for the name during the final sleep, after the server accepts
  the task's final status and the chat releases its microphone. A confirmed name waits for that sleep to finish
  before the shared pre-wake; the next task still waits for the current slot. All wake permissions and the
  false-wake quiet rest remain in force. Idle/chat petting reuses the existing speech detector, ignores speech
  and the following second, and waits a full cooldown after the antenna reaction ends (including chat overlays).
  Live microphone shutdown drains an in-flight read before returning it to the listener.
- **0.18.23** (28 Nov 2026; not deployed): confirmed name calls start one shared wake move while the task is leased.
  The live chat connects during that move, retaining microphone audio through startup; its acknowledgement waits
  for the wake to finish. Head placement runs in the background, with gestures and face following waiting for it.
  An unclaimed pre-wake returns to sleep after eight seconds. App-issued gotos treat only the exact daemon
  interpolation timing error after 90% of their actual duration as completion; all other motion faults, including
  SDK wake/sleep failures, retain the safety latch. Fresh check-ins and medicine visits keep their existing paths.

- **0.18.22** (28 Nov 2026; not deployed): fresh check-ins start the observe camera during the wake move.
  A patient verified by the end of the one-second grace goes straight to the chat's named opening; otherwise the
  generic greeting plays during the search and finishes before the opening. Identity checks continue during head
  scans, and centring no longer delays the chat. Medicine visits, wake calls and resumed tasks keep their timing.
  `CHECKIN_GREET_WHEN_SEEN = True` keeps the generic greeting even when the patient is already visible.

- **0.18.12** (22 Nov 2026): petting detection also shares the live chat's microphone reader while Reachy listens.
  Its 1.5-second, 10-degree antenna wiggle rides on the existing gesture stream alongside gaze and chat motion.
  Recognition pauses during Reachy's voice and its echo tail. Microphone consent, chat ending, movement settings
  and motor guards still apply. Rubbing detection stays local and does not store audio; nearby rustling can trigger it.

- **0.18.10** (21 Nov 2026): experimental local rubbing detection from the idle microphone reader makes the
  antennas wiggle for 1.5 seconds, at most 10 degrees around their current positions. It works while idle and awake,
  with the microphone allowed and the movement switch on. Head/body targets are never sent; sleeping motors are
  never enabled by the detector. A task, another motion, motor fault or microphone withdrawal stops the reaction.
  Similar nearby rustling can also trigger it; the 118-second petting capture supplied its initial sound thresholds.

- **0.18.9** (21 Nov 2026): idle wake listening explicitly includes 小吃 (chī) and 小四 (sì), alongside all four
  ci tones of 小慈. Every hit still goes to the home server's SenseVoice check before a wake task opens a chat.
  小四 confirms only in call position after a 小慈 spotter hit; 小吃店, 小四方桌 and names inside ordinary sentences
  remain excluded. Existing microphone consent, mute, busy checks and wake rate limits still apply.

- **0.18.8** (test, 17 Nov 2026; built, not installed; the robot runs 0.18.7; **moves the robot: the first run must
  be watched**, with the robot idle, on mains power and a hand on the power switch): (1) **The speaker no longer
  cuts the voice when the robot is busy.** Up to 0.18.7 the live chat handed the speaker one 20 ms block just in time
  from the bridge's one asyncio loop, and the SDK gives a block only ~100 ms before it is due, so every longer stall of
  that loop (camera, microphone, voice detector, gestures, emotion moves) cut the voice (60 late fills in a 7-minute
  chat). Now queued sound (GPT-Live's voice once it may play, Reachy's own lines and kept clips) goes into the SDK's
  player up to *Speaker lead in a live chat* ahead of the moment it is heard (`speaker_lead_seconds` on the settings
  page, **0.3 s by default**, 0 to 0.5; 0 is the speaker of 0.18.7, for an A/B by ear), so GStreamer's own threads
  play it through such a stall; silence still goes in just in time, so a reply starts as soon as before. With the
  block being pushed that is at most 0.52 s, about half of the 1 s each queue of the SDK's playback tee holds.
  'playing' still means the patient hears Reachy now (it is sent when the first block with sound reaches its moment),
  and every timer that counts from Reachy's last sound counts from when it is heard: the echo guard of the speech
  signals, the microphone's silence after Reachy's own line, 'idle' 0.6 s after the last sound, the idle movements'
  wait, the false-wake rest, and the next clip's wait after the chat (`LIVE_TAIL_SECONDS` plus what is still ahead).
  A flush (barge-in), a stop without a last line and a cut chat drop what went in ahead at once through the SDK's
  `clear_player`; the final drain waits until the last sound pushed ahead is heard (the help line and a last line
  play whole). The late reset (silence for a gap) now counts from the end of what the SDK holds. 'playing' and 'idle'
  go to the server through an outbox of their own, never waited for by the speaker. With a speaker lead, forced cuts
  fade over 4 ms: the block that runs GPT-Live's voice dry (inside it or at its end, as an underrun mid-word does with
  GPT-Live's 100 ms deltas) fades out, and sound that comes back after it, an underrun, a flush that cut sound or a gap
  fades in (what the SDK already holds cannot be faded: a flush still cuts it at once). Only whole blocks of
  GPT-Live's voice go in ahead: the block that would run it dry waits for its moment while more may still come, so a
  frame that is not whole blocks never leaves a gap and a voice that goes on never fades out. Lead 0 is byte for byte
  the 0.18.7 speaker, without the fades. Each stall of the speaker's loop over 100 ms is counted and logged
  (`[SPEAKER] live chat ...: stall ...`, at most one line per 2 s, WARNING when it cut sound), and the chat's last
  line, also for a chat that was cut, adds the microphone frames expected against those sent, the speaker lead, the
  stalls, the stalls while Reachy spoke and the worst lateness while it did. Pollen's emotion moves
  are read at the app's start on a thread of their own (the first emotion move of a chat read them inside the first
  reply, 2.8 s on the Pi), and a chat's first move that comes meanwhile waits for that one read. (2) **Name spotting
  in all four tones:** `wake.KEYWORDS` is the server's new `side_talk.KEYWORDS` exactly: 小慈 as `x iǎo c í`, `c ì`,
  `c ǐ` and `c ī`, all with the one label 小慈, then 日希 and Reachy; threshold 0.15 and score 1.0 unchanged. On the
  user's own voice (17 Nov 2026, 10 real calls) the spotter caught 9 of 10 with them, 5 of 10 with cí alone; the
  added false hits were only on words made to sound like the name (小四, 小词典, 小磁铁...), none in 1.85 h of ordinary
  speech. The server confirms the name (its sound rule for 小慈 at the start of the utterance). Needs the server of
  17 Nov 2026 with the same keywords: a test reads the server's file and fails while they differ. (3) **The gaze looks
  up 10° at most again** (`GAZE_LIMITS` pitch -10 to 12): 0.18.7's 25° up made the head lag 8.4° behind the stream at
  20° up at 2 checks in a row, so the sag latch stopped all motion (17 Nov 2026 00:02:37). (4) **The patient turning
  their head away no longer stops the face following:** the server shows the bystander posture with side 0 when the
  lone patient looks away or is out of view, and that posture turns nothing, so the head goes on following; it still
  holds for a posture that turns the head toward people talking (side -1 or 1), recorded moves, tool motions, the help
  line and the closing line, as before (the user's decision of 17 Nov 2026).
- **0.18.6** (test, 16 Nov 2026; not deployed; holds 0.18.4 and 0.18.5 too; **a confirmed wake call wakes the robot
  with its motors and the wake_up move at any hour, with nobody asked first: the first run must be watched**, with the
  robot idle, on mains power, Reachy Mini Control closed and a hand on the power switch): the wake call's robot half.
  While the robot is idle (no task, chat or family call), someone saying 小慈, 日希, "Reachy" or "Reachy Mini" wakes
  it and it chats at once, even with nobody in the camera's view (the user's decisions of 16 Nov 2026: the spotter
  runs on the robot; full patient mode; the normal wake-up; no quiet hours). Needs the MedAiCarePlus server of 16 Nov
  2026 (`POST /api/device/wake`, the heartbeat's `wake_call`, wake tasks, the `wake_ack` line) running with
  `LIVE_VOICE_TEST=1`, a live voice target, check-in consent and the Reachy card's 「叫名字喚醒小慈」 switch on; with an
  older server the heartbeat carries no `wake_call` and nothing listens. (1) **Privacy:** the name is spotted on the
  robot (`bridge/wake.py`), and audio leaves the robot only after a local hit: that one utterance (from at least 1 s
  before the hit, back to 0.3 s before the voice detector's start of the speech and at most 3 s, until the speech
  ends or 1.5 s after the hit; 0.3-8 s, about 2-3.4 s measured), as raw PCM16 to the home server's
  `POST /api/device/wake` only, never to `/api/device/stt` (OpenAI). The server confirms the name with SenseVoice
  and queues the chat; nothing moves, sounds or perks up before that answer. No audio and no words are logged.
  (2) **When it listens:** the heartbeat announces the feature `wake_call` only while the spotter is usable
  (sherpa-onnx 1.12 or newer, the four model files with the server's SHA-256, the spotter loaded, the speech
  listener running), and reads `wake_call` from every answer, idle or not. The ear is armed only while the last
  answer said `wake_call` true (missing or `stop_all`: false) with microphone consent and `mic_muted` false, that
  answer is under 30 s old, and the robot is idle (`runner._wake_busy`: no slot, family call or suspended listener,
  the bridge not stopping); a withdrawal disarms within its own beat, and an utterance the ear finishes as it
  disarms (or as its answer lapses) is never sent. Arming again after a lapsed answer starts afresh (stream, voice
  detector, ring), never across the gap. `[WAKE]` lines say armed or disarmed with the reason (on change only; a 429
  is one line with its Retry-After seconds, not one per beat). (3) **The spotter:** sherpa-onnx's keyword spotter with exactly the server's keywords and
  settings (`side_talk.KEYWORDS`, threshold 0.15, score 1.0, 4 active paths, 1 trailing blank, 1 thread; a test reads
  the server's file when it is on the machine); a model file that is missing or not the pinned one turns the feature
  off with one `[STARTUP] wake call: off (...)` line, and the app runs on. Its keywords file is a temporary file of
  the app's own, removed once the spotter is built (never a fixed name in the shared /tmp). It is fed from the one microphone reader
  (`DoneListener`'s idle branch, which threw every chunk away until now) through a bounded queue (2 s, the oldest
  chunk dropped and counted) to a thread of its own at nice 5. Decoding is gated by the listener's own silero voice
  detector: from 0.5 s before the start of speech (a 6 s ring buffer) to 0.5 s after its end. (4) **CPU:** measured
  on the laptop (Ryzen 9 8940HX, the server image limited to 1 CPU, the SPOTTER CHECK): an idle room costs 1.3 % of
  one core (the voice detector 0.9 %, the spotter nothing); 333 s of clips with 3 s pauses 3.1 % (spotter 1.7 %,
  voice detector 1.0 %); decoding everything would cost 3.2 % in either. On the Pi 4 that is an estimate only
  (6-10 times slower): roughly 8-13 % of one core while the room is quiet, 18-30 % while people or a TV talk. Every
  10 minutes while armed, one `[WAKE] spotter cost ...` line gives the decode and voice-detector CPU seconds and the
  dropped chunks: read it on the first run. (5) **The answer:** posted from the bridge's loop, 5 s to connect and
  10 s for the answer, retried twice with the same request id after a timeout, no connection or a 5xx (503
  `wake_check_failed` included); hits are ignored while it is in flight and 3 s after. 200: nothing more (the task
  poll leases the wake task within ~1 s); 404, 401/403, 409 `wake_off` or `mic_muted`: disarmed until a heartbeat
  says `wake_call` true again; 409 `busy` and 422 `not_confirmed` (a sound-alike): stays asleep, no reaction; 429:
  disarmed until its Retry-After; 413/422 audio errors: a WARNING (a robot bug); no answer: one WARNING. (6) **The
  wake task** (`wake: true`, reason checkin): `restore_media` and `robot.wake()` as usual, then no greeting and no
  search: the status goes searching and in_progress at once, the companion camera session opens and the chat starts
  without a sighting. The `wake_ack` copy is fetched at the wake (`lines.LINE_IDS` now has `wake_ack`, after
  `intake_high`); the live chat's `ready` says 「我在，有什麼事嗎？」 and GPT-Live's voice, which may start at once from
  the words said with the name, waits behind it in the same player (never dropped, never over it); a `flush` right
  after `ready` (the server's risk path) cuts it, so the help line follows alone and the chat ends as risk at once,
  also when both come in one read (the line's speaking count ends with its task, even one cancelled before it began). The text
  chat says its opening and, when it is the help line with end and risk, ends as risk. Until the camera first
  verifies the patient, the server's first `paused` or `not_seen`, a heartbeat saying `wake_call` false, or 120 s
  after the wake (`session.WAKE_WAIVER_SECONDS`, the server's), whichever is first, a voice counts as the patient's
  without a sighting (0.18.4's gate: the rest rule and the listener). With nobody ever verified, 30 s without a
  voice and without Reachy's own sound (`WAKE_QUIET_SECONDS`) ends it with the rest line; once the patient was seen,
  the usual endings. A wake task that comes back searching or in progress (a restart or a lost server mid-call) is
  dropped as `wake_stale` without moving; one the server aborted (`wake_lease_lost`) ends at its first refused call
  and is never retried; one leased while the daemon is unreachable aborts as `wake_robot_offline`, never
  `robot_offline` (which sends family the server's medicine-offline LINE notice). After the chat the robot is idle again and listens only while `wake_call` is true.
  (7) **Family call:** the speech listener is suspended for the call, as for a live chat (one microphone reader, and
  no names spotted in call audio). (8) **Deploy** (`tools/deploy_to_robot.py`): it asks the apps venv for its
  sherpa-onnx version first and refuses before changing anything when it is older than 1.12 or missing
  (`--install-sherpa-onnx` installs or upgrades it with pip, `sherpa-onnx>=1.12,<2.1`: never past the 2.0 series
  the spotter was checked on); after the silero model it installs the spotter's four files in
  `~/.medcare_reachy/models/stt/kws` (the release tarball downloaded on the robot and only those four files unpacked
  by the apps venv's Python, so no bzip2 program is needed, or `--kws-from DIR` copied over SSH), renamed as the server's `models/attention/SOURCE.md` says, every SHA-256 checked, left alone when already
  right; a failure there is a WARNING and the app runs with the wake call off. (9) **SPOTTER CHECK** (the app's own
  spotter on real clips, the server image, no network): VAD-gated it fired on all 24 name clips (16 old ones, 6
  "Reachy Mini", 2 zh-TW calls; 0.74-2.72 s into the clip; uploads of 1.9-3.4 s), and SenseVoice with the server's
  `has_name` confirmed 21 of the uploads. The other 3 ("Hey Reachy, what time is it?" twice, 「日希跳舞給我看」 once)
  are SenseVoice's own wavering on these synthetic voices: it writes "Rci", "Richie" or 日西 for the whole clip, but
  "Rie", "Richci" or 日系 with 0.14-0.5 s more or less silence around it (measured). It fired on 7 of 34 other clips,
  all sound-alikes (小詞典, 消磁, 日系, 日期, "Richie"), of which SenseVoice confirmed only "Richie" (known). Gating lost
  no hit against decoding everything (24 of 24 both), and its uploads reach back to the start of the speech, while
  decoding everything starts them 1 s before the hit: SenseVoice then wrote only 「小辞」 for both 「我跟你說喔，小慈」
  clips (19 of 24 confirmed that way). Not measured: the Pi's CPU, the robot's sherpa-onnx version, real voices in a
  real room, and false wakes with a TV on.
- **0.18.5** (test, 16 Nov 2026; not deployed; holds 0.18.4 too; **moves the robot: the first run must be watched**,
  with the robot idle, on mains power, Reachy Mini Control closed, and a hand on the power switch): during a chat
  (CHECKIN: the live chat, today's text chat, and the text chat a live chat falls back to) the head follows the
  verified patient's face, also while 小慈 speaks (eye contact; speaking moves only the antennas). New switch *Follow
  the patient's face in a chat* (`follow_face_chat`), **on by default**, and only with *Move while thinking and
  speaking* (`checkin_gestures`) on too; the dose's *Follow the patient's face* (`follow_face`) stays separate.
  (1) How: a gaze layer in the 25 Hz gesture stream (`gestures.set_gaze`: `set_target` only, never a goto, never a
  halt). The head turns at most 15°/s (`GAZE_MAX_SPEED_DEG`), speeding up and slowing down at most 45°/s²
  (`GAZE_MAX_ACCEL_DEG`), within ±25° of yaw and from 10° up (25° in 0.18.7 only) to 12° down (`GAZE_LIMITS`), never the body (body_yaw 0)
  and never a shift; the speaking gesture, the concern/joy posture, the side-talk reactions and the bystander posture
  ride on top, the sum still within those limits. The stream runs while the gaze is turned or turning and ends at the
  front; no idle movement meanwhile. Where a stream starts is measured against the gaze it shows, so a turned head is
  never eased back or refused. After a goto (an emote, a recorded move, a `hold_head`) the gaze turns back from the
  front at the same pace. (2) Where it looks: `ChatFollower` (`bridge/follow.py`) takes only the verified patient's
  `target_box`; the face's direction comes from the SDK's `look_at_image(px, py, perform_movement=False)` (the
  camera's own calibration and the head pose measured now; nothing moves), read as yaw and pitch. After the gaze last
  moved it ignores boxes until the head has stood still 0.8 s and then acts only on a box that changed; it turns when
  the face is 4° or more from where it looks, on 2 such boxes in a row; with no verified face it holds, and after 5 s
  the gaze eases back to the front (never a goto); a camera answer older than 3 s counts as no face. Its own task reads
  the stream every 0.15 s, so it goes on while either chat waits for a reply. (3) It holds the gaze where it is during
  a hand-to-mouth check, the bystander posture (from 0.18.8 only while it turns the head), an emote, dance or emotion
  move running or queued, a recorded move, the
  help line, today's chat's closing line, and today's chat's thinking motion (its recorded move turns the head under
  the gaze, so a box from a frame taken a moment earlier would aim wrong); it stops and lets the gaze ease to the front
  at the chat's end, on the rest and medicine endings, once the live chat's ending is decided, whenever the live chat
  returns (also cut or failed, before its closing waits for an emote), and when the slot stops or finishes (before the
  sleep). (4) Safety latches: at the stream's check every second while the gaze is on, a motor fault (an SDK motion
  error, a backend error in the daemon's status, or, new, a higher `control_loop_stats["nb_error"]` than at the
  previous status read: the daemon's count of motor communication errors in its last 1 s stats period, reset every
  period, so one transient error after a clean period is enough; that field path is read from the SDK 1.8.3 source and
  has not been checked on the robot), motors not known to be on (unknown counts as off here), or the head measured
  more than 8° from where it was sent (or not measured) at 2 checks in a row (`GAZE_SAG_DEG`; the robot's steady ~4.8°
  at rest is inside it) ends the stream at once, without a target more; following is then refused until the next
  successful wake, with one `[FOLLOW] off until the robot wakes again: …` line, and the gaze never moves the head back
  to the front. A sag (limp, blocked or held) is also noted as a motor fault, so no goto, emote, recorded move, sleep
  move or `hold_head` runs from the sagged pose until the next wake (5); motors not known to be on only end the
  following. The first refusal of the robot also turns `ChatFollower` off for the rest of the chat, and lets a gaze it
  had turned go. Log lines: `[FOLLOW]` on/off, holds, each turn (the face's and the sent yaw/pitch, at most one line
  per 5 s, the others counted), every latch; never images or words. (5) Fixes to the motion after a motor error (the
  16 Nov 00:43 retry from a sagged pose): `hold_head`, `set_head` (and the search's `look_around`), the emotes'
  `goto`, a family call's `look`, a recorded move's start, and the sleep move at the task's end are refused while a
  motor fault is noted, until the next successful `wake()` (one WARNING per fault; the robot is then left awake where
  it is, and the next wake's `wake_up` is the move back to the front); the moment a fault is noted the gesture stream
  ends where it is, so no speaking, thinking, posture or reaction target follows it, and every gesture stream checks
  for a motor fault every second (before its first target, too); `play_move` and `run_emote` no longer end with
  `hold_head` after a motor error; the dose's `look_at` refuses after a fault, with a backend error, and unless the
  motors are known to be on, and the dose's `FaceFollower` stops for the rest of the dose after its first failed or
  refused move. Any such motor fault stops every head motion for the rest of the slot: on the first watched run,
  look in the log for `the daemon counts motor communication errors`, `the head sagged while the face was followed`
  and `no motion until the robot wakes again`. (6) A goto (`hold_head`, an emote's, a recorded move's first) now
  turns the head at 40°/s on average at most from where it is measured (`GOTO_MAX_DEG_PER_S`; a `goto slowed …` INFO
  line when it applies): an emote that starts from the turned gaze is slowed, while every emote from the front keeps
  its timing. Not measured on the robot yet: the follow direction and speed, how often a turn makes the server
  re-verify the patient (a face that jumps more than about two-thirds of its box between identity checks resets them),
  and whether the daemon's error count is where the code reads it.
- **0.18.4** (test, 16 Nov 2026; not deployed; no motion change): the patient's face must be in view for sound to
  count as the patient (the user's decision, 16 Nov 2026). Saying 小慈's name out of view is the server's exception, in
  the live chat only and only while a GPT-Live stretch runs: a paused relay still needs a verified sighting in the
  last 15 s first (the server's camera-first rule), so a named call from out of view while paused starts nothing. A
  voice counts only within `session.VOICE_SEEN_SECONDS` (15 s) of a verified sighting (the session's last one, or the
  camera stream's newer verified answer, which counts before the next tick), or when the patient is seen after it.
  This needs a working camera: with no camera session or a stream camera that is not "ok" (the fallback to the text
  chat after `CAMERA_LOST_SECONDS`, a camera that never opens, the camera dying during a dose) who spoke is unknown,
  and every voice counts, as before 0.18.4. (1) The rest rule: the live chat's speech onsets and the text chat's listener count as the
  patient's voice (`heard_at`) only then, so a TV with nobody in view no longer keeps the companion awake; the idle
  movements still wait 5 s after any voice, as before (`voice_at`). (2) The speech listener asks the session about every
  segment the moment its voice detector cuts it (`DoneListener.accept_segment`), in the text chat, the meal answer and
  「我吃完了」: a segment from nobody in view gets no 「嗯」, no cloud speech-to-text, no Whisper and no emotion; one INFO
  line per drop (`listener: <seconds> s dropped in <mode> mode: the patient was not seen near it`, never words) and
  `unseen_dropped` in the turn's metrics. Words said just before the patient comes into view are dropped. (3) A text
  chat turn waits at most `voice.MAX_TURN_WAIT_SECONDS` (15 s, from when its first segment ended or Reachy stopped
  speaking) for speech the voice detector still hears: what is decoded then goes out (`capped: true` in its metrics)
  and what the patient says until Reachy begins to answer it is the next turn: the speech going on at the cap, also
  when its decode ends while Reachy answers, when the voice detector has not cut it yet as Reachy begins (it is cut
  there), or when it still waits unread in the microphone then. What is said while Reachy speaks stays muted, as
  before. A segment already cut is never capped: its decode is always waited for, so 「我不想…活了」 split by a pause
  stays one turn for the server's keyword screen (16 Nov's handovers took 34-73 s; Whisper takes 13-42 s a segment on
  the Pi). (4) The live chat reads the microphone on while a send stalls (Wi-Fi): at most `live.MIC_BACKLOG_SECONDS`
  (1 s) of frames waits for the socket, the oldest go first, so after a stall the newest second goes out instead of
  the whole backlog (bursts made OpenAI refuse the audio, `input_audio_rate_limit_exceeded`); the end-of-chat line says
  `<n> dropped (<m> stalled sends)`, a stall being a send blocked over `MIC_STALL_SECONDS` (0.2 s). The chat's final
  drain watches the speaker's play loop by name, so the help line after a risk end, or Reachy's last line, plays out
  although the server closes the socket at once. (5) The dose's emotion summary (`evidence.emotion`)
  adds `voice` and `words`, each `{n, top, confidence, probabilities}` (the mean of what the 「我吃完了」 listener heard
  in the watch, in the server's seven label names; never the words), for the server to fuse with its own face reading;
  every older key is unchanged, so an older server reads it as before.
- **0.18.3** (test, 16 Nov 2026; not deployed; holds 0.18.2's idle movements too): during a dose the robot mostly just captures and streams its camera
  (asked in the 16 Nov task text, not confirmed in the user's own words: "during pill intake run nothing on the robot
  so it can focus on getting 30 fps, and process it on the laptop"). `session.DOSE_FOCUS` sets `MonitorStream.focus`:
  a dose task's search and meal question ("search") and its intake, the medicine prompt and the watch ("intake"). The
  search, the meal question and the medicine prompt score no emotion on the robot; the MedAiCarePlus server scores the
  verified face on the streamed frames, as it already did. In the watch (`WATCHING`, the dose's emotion window) the
  robot still scores the face as before (at most every `EMOTION_INTERVAL`, 0.5 s, governor and all): its
  `/monitor/frame` never reads the robot's score and nothing feeds the server's own scores back, so those samples are
  the only reading in the dose's emotion summary (`evidence.emotion`: top and confidence, fused with the voice and
  words heard in the last 10 s), which the server turns into family's 😟 mood line on LINE (`dose_report.emotion_note`,
  for confirmations and for robot watch events). On 15 Nov the summaries had 1, 1 and 0 face samples against the
  server's own 38-56 in its `dose_emotion` rows. The intake streams at up to `INTAKE_FPS` (30), the camera's own rate:
  Reachy Mini 1.8.3's daemon runs the camera at 1280x720 30 fps and shares every frame with apps (no `IPC_FPS` cap,
  which was daemon 1.11's), where `capture_fps` (15) held the 15 Nov doses at 14.9-15.1 fps. The server sets the real
  rate: a frame that finds all `MAX_FRAMES_IN_FLIGHT` requests unanswered is dropped. The kept lines' background
  refresh waits while the intake runs (`LineCache.hold`; a line needed now is still fetched). Kept as before: the
  「我吃完了」 listener (and its voice and words emotion, which have no laptop path and count only through the watch's
  face samples), face following, the heartbeat, the camera watchdog. A check-in task, the chat and the wait for family
  are unchanged. The camera's 30 fps to the app and the Pi's encode at 30 fps (~12 ms a frame) are not measured on the
  robot yet.
- **0.18.2** (test, 16 Nov 2026; not deployed): small idle movements, so 小慈 looks alive instead of frozen while it is
  awake and nobody talks to it. Only in a companion chat at rest (nobody speaks, Reachy is silent and has nothing
  queued, the patient's voice and Reachy's own sound at least 5 s ago, no thinking or speaking gesture, no bystander
  posture, no tool motion such as an emote, a dance or an emotion move, no medicine ending) and in the wait for family's
  answer; never asleep, never while it looks for the patient or watches a dose (the camera stays steady), never while a
  posture (`express`), a little reaction, a recorded move or a family call's look has the head. One of four calm
  movements (`bridge/idle.py`, `gestures.idle_pattern`: an antenna twitch, a slight head tilt, a slow breath, a small
  glance; at most 5° of antenna and 3° of head, no body turn, under 9°/s played whole, up to about 16°/s on the antenna when cut short by
  the 0.5 s fade) every 15-40 s, never the same twice in a row,
  as an overlay of the gesture stream (never an SDK goto, `play_move` or `cancel_move`). Each starts and ends at rest,
  starts only from the neutral pose as measured (never easing back from a pose a little off it), and fades out over
  0.5 s when Reachy starts to speak or another motion is asked for. After any motor error (an SDK motion call that
  raised, e.g. a failed wake or goto, or a backend error in the daemon's status) idle movements stop until the next
  successful wake, with one WARNING (`idle moves off until the robot wakes again: …`); nothing retries a motion because
  of it. New switch on the settings page: *Small idle movements when nobody is talking* (`idle_moves`, on by default;
  none either with *Move while thinking and speaking* off). The log has one `[IDLE] <movement> toward the <side>` line
  per movement.
- **0.18.1** (test, 16 Nov 2026): the chat keeps the camera at 10 fps (`COMPANION_CAPTURE_FPS`, was 2), the
  camera's own top rate, so the MedAiCarePlus server scores the recognised patient's face on every frame for the chat's
  mood (its `CHAT_VISION_INTERVAL`). The robot's own emotion scoring stays at most 2 a second (`EMOTION_INTERVAL`).
- **0.18.0** (test, 15 Nov 2026): 0.17.2 (GPT voice for every line, the family-answer intake flow, the quick fixes)
  merged with 0.15.2 (小慈's reactions to side talk and the pet cam), and no Matcha anywhere (see "No Matcha"). The pet
  cam says its lines from the server's sentence clips (`clip` on `announce` and `end`), never synthesised. The
  heartbeat carries both `features` and `microphone_volume`.
- **0.17.2** (test; the button needs the MedAiCarePlus server of quick fix 9, 21 Oct 2026): the Reachy card's
  microphone button applies on the robot at once, not only at the next heartbeat. At its start the app makes a
  random control key (in memory only, never logged), and every heartbeat sends `control`: `{"url":
  "http://<the robot's LAN IPv4 toward the server>:8042", "key": ...}` (the address found again each time, from the
  local address of a socket toward the server's host; left out when none is found). Right after the button's change
  the server calls `POST :8042/api/microphone` with `Authorization: Bearer <key>` and `{"muted": true|false}`; the
  app applies the switch with the same rules and code as the heartbeat, under one lock so the two never interleave,
  and answers `{"muted", "volume"}` (the daemon's volume after the change, null when it could not be read). A wrong
  or missing key is a 401 and changes nothing; `daemon_unavailable` (503) when the daemon could not take it, and then
  the next heartbeat applies the switch as before. It works while a reminder or a chat runs. The log has
  `microphone: off|on from the Reachy card's button (volume now N)`. The heartbeat's `mic_muted` stays the fallback
  and the enforcement; a heartbeat that read the volume before a button press applies nothing (its answer may be
  older than the press), and the next one does.
- **0.17.1** (test; the switch needs the MedAiCarePlus server of quick fix 8, 20 Oct 2026): the Reachy card's
  「機器人麥克風」 / "Robot microphone" switch. The robot's daemon has no mute, only a microphone volume, so each
  heartbeat reads it (`GET :8000/api/volume/microphone/current`, at most 2 s, sent as `microphone_volume`, null when it
  fails) and follows the answer's `mic_muted`: off sets the volume to 0 (again whenever another tool, such as Reachy
  Mini Control, raises it) and keeps the volume it had (100 when it could not be read) in the settings file as
  `mic_restore_volume`, so a restart keeps it; on sets that volume back and forgets it (a volume another tool raised
  above 0 meanwhile stays as it is). A volume the app did not mute is left alone, and an older server (no
  `mic_muted`) changes nothing. The log has `microphone: muted (was N)`, `microphone: restored to N`,
  `microphone: set back to 0 (another tool raised it to N)` and `microphone: switched on; the volume is N already, so
  nothing is restored`, and one WARNING per streak of daemon failures, which never stop the heartbeat. At volume 0
  Reachy hears nothing: not 「我吃完了」, the meal answer or a chat.
  **Turn the switch on before you unpair the robot, withdraw its consent, stop or uninstall this app, roll it back to
  0.17.0, or change its server address or key.** The volume is the daemon's setting for the whole robot, and only this app,
  while it follows the switch, ever raises it again: after any of these it stays at 0, so Reachy Mini Control and
  every other app on the robot hear nothing too. The card cannot help then (an older robot app reports no volume).
  The way back is to raise the microphone volume by hand in Reachy Mini Control.
- **0.17.0** (test, needs the MedAiCarePlus server of the 19 Oct 2026 quick fixes): every clip, the text chat's
  lines and a refusal's sentence play in the live voice when the server has a copy (Matcha remains the fallback). A
  dose task opens with 「吃藥的時間到了，我來找{name}吃藥。」. After the last dose, when doses went to family, Reachy stays
  awake for up to 120 s waiting for their LINE answer: "not taken" runs the intake again (at most twice per dose),
  "taken" gets applause and praise, no answer gets 「家人還沒有回覆，請先不要再吃一次喔。」; then the check-in when it
  is allowed, else rest. The two-minute watch after the last dose is gone. While a dose is watched Reachy says 「嗯」
  the moment the patient stops speaking (Whisper takes ~12 s on the robot to read what they said) and 「謝謝您！」 as
  soon as it hears 「我吃完了」; the camera then has 3 s (was 8 s) before the claim goes to family.
  Restarts (the resilience audit of 19 Oct 2026): a task resumed after a bridge restart (it comes back searching or
  in progress, or leased again with a dose its own request sent to family) skips the opening and goes straight to the
  search, and a dose sent to family before the restart is no longer called 「這次的藥您已經吃過了」: after the search
  Reachy waits for family's answer to it as above, reading the task's newest request, or the dose's status on the
  server when that request does not hold it (a dose with no request on this task, the app's own, is already taken as
  before); such a dose is never prompted while it waits. Reachy fails closed after 30 s without the server (was 10 s; a
  server rebuild measured 13.7 s). A server that answers 401/403 to the robot's key (another computer's, a revoked
  key), or answers the heartbeat with `stop_all` (a revoked key or withdrawn consent: its task polls answer 401/403),
  is no longer counted as reachable: the status's `server` block gains `state` (`reachable`, `unreachable` or
  `not_authorised`, with `reachable` false), and the waiting line says the server refuses this robot's key.
  Quick fixes 2 (19 Oct 2026, evening; the server's matching changes are needed for each): while a dose is watched,
  each thing the patient says goes to the server's speech-to-text first (`POST /api/device/stt`, OpenAI, at most 8 s)
  and to Whisper on the robot only when that fails (after a timeout or no connection, to Whisper alone for 60 s); the
  log has one line per thing said, `done listener: <seconds> s, <cloud|local>, <ms> ms, <decision>` (`local after
  cloud (<ms> ms)` after a failed cloud attempt), never the words. When the patient is found and a dose still to take
  is one taken after a meal at lunch or dinner (the task's `after_meal`), Reachy first asks 「{name}，您有吃飯了嗎？」
  once per task and prompts 3 s later; no answer is waited for, and the first watch after it listens for 「我吃完了」
  only from 10 s on, so a late 「我吃過飯了」 is not taken for it. A dose sent to family gets a line by the camera's
  confidence (the percentage family see on LINE): up to 40% 「我沒辦法確認您有沒有吃藥，我請家人確認一下。」, 41-69%
  「好，有看到了，我通知家人一下。」, 70% or more the applause and 「太棒了！您把藥吃了，身體會越來越好的！」; a 「我吃完了」
  the camera did not confirm gets the first. Without the line in the live voice Matcha says it; where Matcha cannot
  (English, no voice, a failed synthesis) the first plays the former `confirm_with_caregiver` clip and the other two
  「謝謝您！」. A dose the camera recorded itself still gets 「謝謝您！」.
  Quick fixes 3 (19 Oct 2026, night; needs the server's `meal_not_yet` line): after 「{name}，您有吃飯了嗎？」 Reachy
  listens for the answer instead of the 3 s pause (the pause stays when it may not listen): up to 8 s for the patient
  to begin, then that one utterance (at most 40 s in all), turned into text by the server's speech-to-text first and
  Whisper as the fallback. An answer that says the patient has not eaten yet (還沒, 還沒吃, 沒吃, 沒有吃, 未吃, "not
  yet", "haven't eaten", …; it wins over 吃過, 有, 嗯 or "yes" in the same answer) ends the intake: Reachy says
  「{name}，這個藥要吃完飯後再吃喔。等您吃過飯，我再來陪您吃藥。」, nothing is filed or recorded (the doses stay as they
  are, with the outcome `meal_not_eaten`), and it rests without the wind-down line or a check-in. Any other answer, or
  none, goes on to the prompt at once, and the first watch still listens for 「我吃完了」 only from 10 s on. The log
  has one line, never the words: `meal answer: <not_eaten|eaten|none>, <cloud|local|no speech>, <ms> ms`. A stop ends
  the wait at once.
  After the review (20 Oct 2026): the listener hears the answer from 0.35 s after the question (the chat's tail, not
  the 0.8 s of 「我吃完了」), drops the question heard back, and the 8 s count from when it began to listen (plus
  0.42 s for the voice detector and the microphone). A bare 「沒有」 or "No." is "not yet" too, unless the answer says
  the patient ate (「沒有啦，我吃過了」); so are "I haven't", "didn't", eating still to come (要吃了, 等一下吃, "going to
  eat") and 猶未, 還未, 未食. Words about the medicine say nothing about the meal (「吃飽了，藥還沒吃」 is "eaten"), and
  the question asked back (「吃了沒」) is no answer. Hand-to-mouth moments the camera sees while the patient answers,
  or while Reachy says the not-eaten line, are never sent on to family. When that line could not be said, the
  wind-down line plays (and a WARNING says so), so Reachy never rests in silence.
- **0.16.0** (test): Reachy's own lines around a live chat play in the live voice from copies the server rendered
  (above); Matcha remains the fallback.
- **0.15.2**: family calls, the pet cam's call through the MedAiCarePlus server. When a dose is still not taken after
  three of 小慈's visits, family get a LINE link; opening it queues a `family_call` task, and the robot runs
  `bridge/call.py` instead of a dose session: it wakes, says who is calling and asks (the server hears the answer and
  connects unless the patient says no), then sends its camera (8 fps) and microphone to the family member's page, plays
  their voice, and turns its head gently when they hold an arrow (within ±40° and ±20°, stopping when the messages
  stop). The microphone sends silence while 小慈's speaker plays and just after, so family never hear their own voice
  come back. The heartbeat announces `family_call` in `features`, so the server queues calls only for this app.
- **0.15.1**: 小慈's little reactions to side talk. The MedAiCarePlus server's attention gate (its
  `services/attention.py`) lets GPT-Live hear only speech meant for 小慈; while people talk to each other the robot
  takes a bystander posture (`footing`: the head turned a little toward them, lowered a touch, the antennas relaxed)
  and gives a short silent reaction to laughter or happy talk (`react`: giggle, bob, perk or sway; `soften` for sad
  talk), never while it speaks and never with the check-in gestures switch off. The robot announces both in its
  `start` (`features`), so the server sends them only to a robot that knows them.
- **0.15.0**: the settings page's status (`GET :8042/api/status`) says when the MedAiCarePlus server cannot be reached:
  a `server` block (`url`, `reachable`, `last_ok_seconds_ago`, `unreachable_for_seconds`, `last_error`), and after
  30 s without an answer `detail` reads `Cannot reach the server at … (…) for N s.` (`robot_reachable` is the robot
  daemon, not the server). The log has one `[STARTUP]` line per start-up step (settings, models, robot, voice, the
  first answer from the server) with the reason when one fails. `tools/robot-autostart/` starts the app after a
  reboot and after a daemon restart: daemon 1.8.3 has no startup-app setting.
- **0.10.0**: merges the Space's 0.9.0 companion session (GPT-Live check-ins that stay until goodbye) with 0.9.1
  (multimodal emotion while a dose is watched, face following, the microphone start for SDK 1.8.3).
- **0.9.0** (for testing; not on this space yet): the companion session (above). A check-in stays until a goodbye,
  rests after 10 minutes with no voice and nobody seen, and stops for a medicine that falls due.
- **0.9.1**: the robot app starts the microphone itself. Reachy Mini SDK 1.8.3 (the robot after a reset) never starts it, so every read was empty and neither 「我吃完了」 nor a check-in was heard.
- **0.9.0**: multimodal emotion (face + voice + words) while a dose is watched, computed on the robot with a laptop
  fallback (above); the head follows the patient's face while a dose is watched (*Follow the patient's face*,
  `bridge/follow.py`: at most every 0.4 s, only when the face moved, still while a hand-to-mouth event is checked).
  New settings: *Sense emotion…*, *Where emotion is computed*, *Follow the patient's face*. `sherpa-onnx` is now a
  declared dependency (a fresh robot image lacks it, and without it the robot never hears 「我吃完了」).
- **0.8.0** (for testing; not on this space yet): live voice check-ins (above). Without the server's live voice
  switch, check-ins are unchanged.
- **0.7.1**: today's check-in chat no longer ends when the patient is quiet (`CHECKIN_SILENCE = None`); it ends on a
  goodbye, a risk, a stop, or after 5 minutes. Runs on the robot since 12 Oct 2026; not on this space yet.
- **0.7.0**: a camera watchdog (above): a stalled camera is recovered, or the search ends with `camera_unavailable`
  about 17 seconds after the last frame instead of searching for 10 minutes. The heartbeat reports the camera state.
  Two quick restarts from the settings page no longer start two copies of the app's worker.
- 0.7.0 is the version on this space since 12 Oct 2026. The space's history also holds an ElevenLabs voice line
  (0.6.0, 4-5 Oct) that is not in 0.7.0; it is kept for a later version.
- **0.3.0**: emotion is scored on the robot too; snapshots to the server are identity-only, 2 a second (was 5).
- **0.2.0**: vision runs on the robot (above). Tested against MediaPipe and the Reachy Mini simulator; frame rate on
  a real robot is not measured yet; run the bench above.
- Upgrading from 0.1.0: the old MediaPipe package is no longer used, so it can't crash the app, but you can remove it
  over SSH with `/venvs/apps_venv/bin/pip uninstall -y mediapipe`.
- Runs end to end against the Reachy Mini simulator (`reachy-mini-daemon --mockup-sim`): it picks up a reminder,
  wakes, and searches for the patient. The simulator has no camera.
- Tests: `pip install -e ".[test]"` then `python -m pytest tests medcare_reachy/bridge/tests -q`.

Source of the robot-side logic: https://github.com/Pearlyjam21/medcare-reachy-bridge
