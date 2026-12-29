"""Live voice check-ins on the robot (spec 2026-10-12 F1): one WebSocket to the server's GPT-Live relay.

The robot streams its microphone to the server and plays what comes back; only the server talks to OpenAI. During
the chat this module is the robot's one audio owner: it reads the microphone (robot.get_audio) and feeds the speaker
(robot.start_live_audio once, then robot.push_audio in 20 ms blocks on an absolute-deadline clock; from robot app
0.18.8 queued sound goes in up to `speaker_lead` ahead of its moment, SPEAKER_LEAD_SECONDS, so GStreamer's own threads
keep the speaker fed while this loop stalls). The speech listener (voice.py) must be paused meanwhile, and no clip may
play: play_clip restarts the SDK's playback.

Messages (JSON text frames carry a "type"; binary frames are PCM16 mono at 16 kHz, both ways):
- robot -> server: start {task_id, language, rate, bridge_version}; then 40 ms microphone frames (silence while
  Reachy says a line of its own); playing / idle when Reachy's speaker starts and stops making sound as the patient
  hears it (with the speaker lead too: 'playing' goes when the first block with sound reaches its moment; both go
  through an outbox the speaker never waits for, 0.18.8); speech when the robot's own voice detector hears the patient
  begin to speak (a companion chat, below); end {reason} when the robot ends the chat itself.
- server -> robot: ready {conversation_id, speech_text, clip} (speech_text only from the companion relay: Reachy's
  opening, which it says itself); GPT-Live's voice; flush (drop what is queued, now); say {speech_text, reason, clip}
  (Reachy says it itself through the same queue: from its kept copy in the live voice when `clip` {id, key} names
  one the robot has under that key, bridge/lines.py, else with its own Matcha voice); paused (GPT-Live was closed
  until the patient speaks again); words {hers, yours} (the subtitles) and `text` beside speech_text, only for a body
  with a screen (subtitles.py);
  not_seen (a speech signal changed nothing: the camera has not recognised the patient lately); fallback {reason,
  conversation_id}; end {reason, risk}; and, from 0.11.0, the GPT-Live agent's tool requests (the server's
  agent_bridge): camera {request_id, who}, answered with frame {request_id, jpeg (base64), width, height, captured_at}
  or {request_id, error}, and with `who` from a robot that has a face service `known`, the names in that frame (0.18.48); emote {request_id, preset}, answered with emote_result {request_id, ok, result | error};
  emotion {request_id}, answered with emotion_result {request_id, available, fused, fer, ser, ter, branches ...}
  (multimodal/engine.py report(), the engine session.py hands the chat as `mood`). The camera and the emotes run on
  reachy_hardware.ReachyMiniHardware (the camera worker, the motion worker), never on the audio loops.

A companion chat (spec 2026-10-12 companion session, robot app 0.9.0): the server starts it paused and answers ready
with Reachy's opening; GPT-Live starts only after a speech signal. The signals come from SpeechStart (silero VAD with
the speech listener's settings) on the frames the server gets. With negotiated barge-in, residual echo is
removed before uplink and VAD, every VAD onset is reported, and speech_state tracks its continuation. Otherwise
the legacy SPEECH_ECHO_GUARD_SECONDS and SPEECH_SIGNAL_GAP_SECONDS apply. Own say lines stay protected. Such a chat has no length limit on the robot
(MAX_SECONDS): it lasts until the patient's goodbye or the robot's own ending (stop(), with a last line or without).

A wake call's chat (robot app 0.18.6, `wake`: 小慈 woke for its name, bridge/wake.py): `ready` carries the wake_ack line
「我在，有什麼事嗎？」 (clip {id: wake_ack, key}), and the server may start GPT-Live at once from the words said with the
name, without any `speech`. GPT-Live's voice then waits behind that line in the same player instead of being dropped
(held while the line is still being queued, then queued after it): never over it. A `flush` while the line is still
being made cuts it (the server's risk path: ready, flush, say with the help line, end with risk), so no piece of it
plays after the help line. `paused` and `not_seen` set `waiver_over` (the server's camera-first waiver of the wake call
is over), and `quiet_since()` tells the session's false-wake rest when the chat last had sound or a voice.

Ported from the TCU companion (reachy-mini-tcu, companion/audio/reachy_audio.py, base.py, protected_playback.py and
companion/session.py): the paced playback loop with absolute deadlines, the prebuffer that waits again after an
underrun, and the onset level 120. Not ported: its media release (it takes the daemon's camera away, CLAUDE.md) and
its 24 kHz resampling (the robot and the session both run at 16 kHz). Its fades came in 0.18.8 with the speaker lead,
for the cuts this app makes itself (FADE_SAMPLES); the SDK's pipeline has no volume element an app can reach, so a
flush still cuts what the SDK already holds at once.
"""

import asyncio
import base64
import json
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medcare_reachy.settings_store import (DEFAULT_SPEAKER_LEAD as SPEAKER_LEAD_SECONDS,
                                         MAX_SPEAKER_LEAD as SPEAKER_LEAD_MAX_SECONDS)
from medcare_reachy.bridge import __version__, gestures, subtitles
from medcare_reachy.bridge.background_tasks import track_task
from medcare_reachy.bridge.live_listening import FEATURE, LiveListening
from medcare_reachy.bridge.media import LIVE_PTS_RESYNC_SECONDS, ONSET_LEVEL, read_wav, resample
from medcare_reachy.bridge.speech import chunks
from medcare_reachy.bridge.voice import STT_FILES, VAD_WINDOW, make_vad

log = logging.getLogger(__name__)

RATE = 16000                   # the robot's audio and the GPT-Live session, both ways (spike: no resampling)
FRAME_SAMPLES = 640            # 40 ms microphone frames to the server (spec A2: 20-40 ms)
BLOCK_SAMPLES = 320            # 20 ms speaker blocks
BLOCK_SECONDS = BLOCK_SAMPLES / RATE
JITTER_START_SECONDS = 0.3     # GPT-Live's voice waits until this much is queued (its deltas came up to 0.37 s apart)
JITTER_STEP_SECONDS = 0.2      # ... and this much longer after each underrun,
JITTER_MAX_SECONDS = 1.0       # ... up to this
UNDERRUN_GAP_SECONDS = 1.0     # GPT-Live's voice coming back this soon after the queue ran dry: it ran dry mid-reply
IDLE_QUIET_SECONDS = 0.6       # 'idle' this long after the last block with sound (TCU session.py:608)
IDLE_QUIET_BLOCKS = round(IDLE_QUIET_SECONDS / BLOCK_SECONDS)
# The microphone stays silent this long after Reachy's own line was pushed: about 0.22 s until the SDK has played it
# (its pipeline and sink buffer), then voice.py's 0.35 s for the echo to die down. With the speaker lead (0.18.8)
# "pushed" is the moment the line's last block is due, not when it went in ahead (LiveChat._in_say_tail).
SAY_TAIL_SECONDS = 0.6
SAY_TAIL_BLOCKS = math.ceil(SAY_TAIL_SECONDS / BLOCK_SECONDS)
CONNECT_TIMEOUT = 5.0          # opening the WebSocket
CLOSE_TIMEOUT = 0.3            # the last line has played: do not hold up the session for the close handshake
READY_TIMEOUT = 15.0           # 'ready' or 'fallback' after 'start': the server's checks plus its 8 s GPT-Live start
POLL_SECONDS = 0.1             # how often the chat looks at its time limits and its loops
DRAIN_LIMIT_SECONDS = 30.0     # after the server's end or fallback the queue (the help line) plays, this long at most
MAX_SECONDS = 660.0            # the server ends a chat at 600 s (LIVE_MAX_SECONDS); this only guards against it not
MIC_IDLE_SECONDS = 0.005       # no microphone samples yet: look again after this (TCU reachy_audio.py:94)
# The microphone's frames wait for the socket in a queue of at most this much audio (robot app 0.18.4): while the link
# stalls (Wi-Fi), each frame heard beyond it pushes the oldest one out (frames_dropped), so a stall ends with at most
# this much going out at once, never all that piled up. Such bursts made OpenAI refuse GPT-Live's audio on the phone
# hotspot (input_audio_rate_limit_exceeded, 16 Nov 2026). A frame's send that blocks longer than MIC_STALL_SECONDS is a
# stalled link (mic_stalls); the microphone is read on meanwhile.
MIC_BACKLOG_SECONDS = 1.0
MIC_BACKLOG_FRAMES = round(MIC_BACKLOG_SECONDS * RATE / FRAME_SAMPLES)   # 25 frames of 40 ms
MIC_STALL_SECONDS = 0.2
KNOWN_FACES_SECONDS = 2.5      # the face service names who is in a frame within this; the server waits 5 s for the frame
HARDWARE_STOP_SECONDS = 6.0  # the chat's end waits this long for a running emote to finish (reachy_hardware.shutdown)
LATE_RESET_SECONDS = 0.1       # the speaker's clock this late: start afresh, never burst (TCU reachy_audio.py:125)
# The speaker lead (robot app 0.18.8, the settings page's speaker_lead_seconds): queued sound (GPT-Live's voice once it
# may play, Reachy's own lines) goes into the SDK's player up to this far ahead of the moment it is heard, so
# GStreamer's own threads keep the speaker fed through a stall of the bridge's one asyncio loop (the camera stream, the
# microphone, the voice detector, the gestures, the emotion moves, all under the GIL). Up to 0.18.7 every block went
# in just in time, and the SDK gives a block only ~100 ms before it is due: a longer stall cut the voice (22 late
# fills in a 289 s chat on 0.18.3, 60 in a 423 s chat on 0.18.6). Silence still goes in just in time, so a reply
# starts as soon as before; the lead fills once there is sound to push. At most SPEAKER_LEAD_MAX_SECONDS: with the
# block being pushed, 0.52 s, about half the 1 s each queue of the SDK's playback tee holds (the speaker's branch and
# the head wobbler's). 0 is the speaker of 0.18.7 (an A/B by ear); the bridge passes the settings page's value.
# Forced cuts fade (0.18.8, with a speaker lead; at lead 0 the speaker is 0.18.7's, unfaded) over FADE_SAMPLES (4 ms):
# the block that runs GPT-Live's voice dry with nothing queued after it fades out at its end (the voice ran dry inside
# it or at its end: GPT-Live's deltas are 1600 samples, 5 whole blocks, so an underrun mid-word ends at a block's end),
# and sound that comes back after a forced cut fades in (after that dry block, an underrun, a flush that cut sound, or
# a gap of the speaker's timeline). Such a block goes in only at its moment while more of the voice may still come
# (Player.may_go_ahead), so a block pushed ahead never fades out a voice that goes on. What the SDK already holds
# cannot be faded: its pipeline has no volume element an app can reach, so a flush's clear_player() still cuts that at
# once.
FADE_SAMPLES = 64
FADE_IN = np.arange(1, FADE_SAMPLES + 1, dtype=np.float32) / (FADE_SAMPLES + 1)
FADE_OUT = FADE_IN[::-1].copy()
# Speaker stalls (0.18.8): a sleep or a push of the play loop that comes back more than STALL_SECONDS later than asked
# is one. Each is counted for the chat's last line and logged ("[SPEAKER] stall ..."), at most one line per
# STALL_LOG_SECONDS (the stalls in between are counted in the next line).
STALL_SECONDS = 0.1
STALL_LOG_SECONDS = 2.0
# Legacy companion chat (spec 4.3): at most one speech signal this often. Negotiated barge-in reports every
# onset. Without it, none goes while Reachy makes sound, nor
# within SPEECH_ECHO_GUARD_SECONDS of the last block with sound pushed to its speaker.
SPEECH_SIGNAL_GAP_SECONDS = 1.0
# Reachy's own sound reaches the voice detector up to about the SDK's playback delay (~0.22 s after the push, see the
# latency notes above) + the echo's own tail (voice.MUTE_TAIL_SECONDS, 0.35 s) + the microphone delay (~0.17 s) after
# the push of its last block with sound (with the speaker lead, 0.18.8: after the moment that block was due,
# LiveChat._sound_at).
SPEECH_ECHO_GUARD_SECONDS = 0.75
# What this app does with the server's attention gate (0.15.1), announced in `start` so the server sends `react` and
# `footing` only to a robot that knows them (an older one would log every unknown message)
# family_answer: it goes to the chat without waiting for family, so the server says their answer there
FEATURES = ("react", "footing", FEATURE, "family_answer")
PAGES = "pages"   # ... and that this body has a screen for the server's pages (`page`): only Kebbi has a show_page
REACTIONS = gestures.PULSES

# A kept line in the live voice (bridge/lines.py) is queued in pieces this long, the next one once the last is
# playing, as Matcha's chunks come: a server flush cuts the pieces queued, and the rest of the line still plays.
CLIP_PIECE_SECONDS = 1.0

# What a queued sound is: GPT-Live's voice, Reachy's own line, Reachy's own line said without moving.
LIVE, SAY, STILL = "live", "say", "still"
_STOP = object()               # stop() wakes the chat with this in its inbox

# Why the robot left the live chat by itself (LiveOutcome.reason; the server's reasons are passed on as it sent them).
NO_AUDIO = "no_audio"               # this app has no speaker now (its media is released)
CONNECT_FAILED = "connect_failed"   # the WebSocket did not open
NO_ANSWER = "no_answer"             # neither 'ready' nor 'fallback' within READY_TIMEOUT
DISCONNECTED = "disconnected"       # the connection closed without 'end' or 'fallback'
ROBOT_ERROR = "robot_error"         # the robot's microphone, speaker or socket loop failed
MAX_LENGTH = "max_length"           # MAX_SECONDS passed
CLOSE_REASONS = {4401: "not_authorised", 4403: "consent_required", 4409: "live_busy"}   # the server's close codes


@dataclass
class LiveOutcome:
    """How a live chat ended. "ended": it is over (the server's end, or the robot's own end after stop()); "fallback":
    go on with today's text chat, on `conversation_id` when the server's fallback named one (POST
    /conversations/{id}/turn), else on a new one (POST /conversations): the server ends a conversation whose robot
    connection closed (spec C2), so a fallback the robot decides by itself never names one. `risk`: the server ended
    it for a risk, after Reachy said the help line."""
    kind: str
    reason: str
    conversation_id: str | None
    risk: bool = False


def to_pcm(samples) -> np.ndarray:
    """float32 samples in [-1, 1] -> PCM16."""
    return (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 32767 / 32768) * 32768).astype("<i2")


def mic_pcm(samples, rate: int) -> np.ndarray:
    """One channel of the SDK's microphone samples, as PCM16 at RATE. Both channels carry the XVF3800 chip's processed
    beam (spike robot-audio.md 1.4), so the first one is enough."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples[:, 0]
    if int(rate) != RATE:
        samples = resample(samples, int(rate), RATE)
    return to_pcm(samples)


def clip_pcm(path: Path) -> np.ndarray:
    """A kept line (bridge/lines.py: a 16-bit PCM WAV, any rate or channel count) as PCM16 mono at RATE."""
    samples, rate = read_wav(Path(path))
    return to_pcm(resample(np.asarray(samples, dtype=np.float32), int(rate), RATE))


class Player:
    """The chat's one playback queue: GPT-Live's voice and Reachy's own lines in the order they came, handed out in
    BLOCK_SAMPLES blocks.

    GPT-Live's voice starts once `target` seconds of it are queued, or once nothing more has come for `target` seconds
    (the end of a reply), or once finish() says nothing more will come. When it runs dry and more comes within
    UNDERRUN_GAP_SECONDS, that was an underrun: it waits for the buffer again, JITTER_STEP_SECONDS longer each time, up
    to JITTER_MAX_SECONDS. Reachy's own lines are queued whole and play as soon as everything before them has.

    With the speaker lead (0.18.8) a block is heard up to that long after it is handed out (block's `ahead`): GPT-Live's
    voice runs out when the speaker has played the last of it, and more of it that comes before then plays on at once,
    without waiting for the buffer (no gap was heard). Only whole blocks of the voice go in ahead (may_go_ahead): the
    block that would run it dry waits for its moment while more of it may still come. With `fades` (the speaker lead;
    none at lead 0, as up to 0.18.7) forced cuts fade over FADE_SAMPLES: the block that runs the voice dry fades out at
    its end, and sound that comes back after it, an underrun, a flush that cut sound or a gap of the speaker (gap())
    fades in.
    """

    def __init__(self):
        self.target = JITTER_START_SECONDS
        self.underruns = 0
        self.queued = 0                     # samples
        self._items: deque = deque()        # [samples (PCM16), samples played, kind]
        self._ready = False                 # GPT-Live's voice may play without waiting
        self._complete = False              # finish(): nothing more will come
        self._arrived: float | None = None  # when the last frame of GPT-Live's voice came
        self._dry_at: float | None = None   # when GPT-Live's voice last ran out while playing (heard, with the lead)
        self._fade_in = False               # the next sound fades in: it comes back after a forced cut
        self._sounding = False              # the last block handed out ended in sound

    def add_live(self, pcm: bytes, now: float) -> None:
        """A frame of GPT-Live's voice (PCM16 mono at RATE) that came at `now`; a stray last byte is dropped."""
        samples = np.frombuffer(pcm, dtype="<i2", count=len(pcm) // 2)
        if not len(samples):
            return
        if self._dry_at is not None:
            if now < self._dry_at:
                self._ready = True   # it came before the speaker ran out of the voice pushed ahead: no gap, no wait
            elif now - self._dry_at <= UNDERRUN_GAP_SECONDS:
                self.underruns += 1
                self.target = min(JITTER_MAX_SECONDS, self.target + JITTER_STEP_SECONDS)
                self._fade_in = True   # it comes back mid-word after the gap
        self._dry_at = None
        self._arrived = now
        self._append(samples, LIVE)

    def add_say(self, samples: np.ndarray, still: bool) -> None:
        """Reachy's own line (PCM16 at RATE); `still`: said without moving (the help line after a risk)."""
        self._append(np.asarray(samples, dtype="<i2"), STILL if still else SAY)

    def _append(self, samples: np.ndarray, kind: str) -> None:
        if len(samples):
            self._items.append([samples, 0, kind])
            self.queued += len(samples)

    def has(self, *kinds: str) -> bool:
        return any(item[2] in kinds for item in self._items)

    def queued_own(self) -> int:
        """Samples of Reachy's own lines (SAY, STILL) still queued."""
        return sum(len(samples) - played for samples, played, kind in self._items if kind != LIVE)

    def flush(self) -> None:
        """Drop everything queued; GPT-Live's voice waits for the buffer again. Sound that comes next fades in when the
        flush cut sound (the last block handed out ended in sound)."""
        self._items.clear()
        self.queued = 0
        self._ready = False
        self._dry_at = None
        self._fade_in = self._fade_in or self._sounding
        self._sounding = False

    def finish(self) -> None:
        """Nothing more will come: what is queued plays without waiting for the buffer."""
        self._complete = True

    def gap(self) -> None:
        """The speaker went silent where it should not have (the play loop fell behind the SDK's timeline): sound that
        comes back fades in when it was cut off there."""
        self._fade_in = self._fade_in or self._sounding

    def may_go_ahead(self, now: float) -> bool:
        """Whether the next block may go into the SDK's player ahead of its moment (the speaker lead) at `now`: it
        carries queued sound (Reachy's own line at once, GPT-Live's voice once it may play), and it would not run
        GPT-Live's voice dry while more of it may still come (at most a block of it queued, nothing after it, and
        neither finish() nor a pause of `target` since its last frame). Such a block goes in at its moment, when the
        next frame has usually come: pushed ahead it would be cut short (a frame that is not whole blocks) or fade
        out (block's `fades`) where the voice goes on."""
        if not self._items or (self._items[0][2] == LIVE and not self._may_play(now)):
            return False
        return not (self._items[-1][2] == LIVE and self.queued <= BLOCK_SAMPLES and not self._ended(now))

    def block(self, now: float, ahead: float = 0.0, fades: bool = False) -> tuple[np.ndarray, str | None]:
        """The next BLOCK_SAMPLES samples to play (silence where nothing may play yet), and the kind of sound it starts
        with: LIVE, SAY, STILL, or None for silence. `ahead`: the block is heard that long after `now` (the speaker
        lead; 0 just in time). `fades`: forced cuts fade (FADE_SAMPLES; the live chat's speaker lead, 0.18.8);
        without, the samples are those of 0.18.7 (the speaker at lead 0, the family call)."""
        out = np.zeros(BLOCK_SAMPLES, dtype="<i2")
        filled, kind, last = 0, None, None
        while self._items and filled < BLOCK_SAMPLES:
            item = self._items[0]
            samples, played, item_kind = item
            if item_kind == LIVE and not self._may_play(now):
                break
            count = min(BLOCK_SAMPLES - filled, len(samples) - played)
            out[filled:filled + count] = samples[played:played + count]
            filled += count
            kind, last = kind or item_kind, item_kind
            self.queued -= count
            item[1] += count
            if item[1] == len(samples):
                self._items.popleft()
                if item_kind == LIVE and not self.has(LIVE):
                    self._ready, self._dry_at = False, now + ahead   # GPT-Live's voice ran out (as it is heard)
        if filled:
            if self._fade_in:
                if fades:
                    fade = min(FADE_SAMPLES, filled)
                    out[:fade] = np.round(out[:fade] * FADE_IN[:fade])
                self._fade_in = False
            if last == LIVE and not self._items:
                # GPT-Live's voice ran dry with this block, inside it or at its end, and silence follows: its end fades
                # out, and whatever sounds next starts after that cut (also voice that comes before the speaker ran
                # out: it plays on, and fades in after the faded end)
                if fades:
                    fade = min(FADE_SAMPLES, filled)
                    out[filled - fade:filled] = np.round(out[filled - fade:filled] * FADE_OUT[-fade:])
                self._fade_in = True
        self._sounding = filled == BLOCK_SAMPLES
        return out, kind

    def _ended(self, now: float) -> bool:
        """Nothing more of GPT-Live's voice is expected: finish() said so, or nothing came for `target` seconds (the
        end of a reply)."""
        return self._complete or (self._arrived is not None and now - self._arrived >= self.target)

    def _may_play(self, now: float) -> bool:
        if not self._ready:
            live = sum(len(samples) - played for samples, played, kind in self._items if kind == LIVE)
            self._ready = self._ended(now) or live >= round(self.target * RATE)
        return self._ready


async def connect_websocket(url: str, headers: dict) -> "WebSocket":
    """Open the live chat's WebSocket with websockets' asyncio client (15.0.1 in the robot's apps_venv)."""
    from websockets.asyncio.client import connect   # lazy: the tests use a fake socket
    from websockets.exceptions import ConnectionClosed

    # No compression: PCM hardly compresses, and deflating 32 KB/s each way would cost the Pi's CPU for nothing.
    connection = await connect(url, additional_headers=headers, open_timeout=CONNECT_TIMEOUT, compression=None,
                               close_timeout=CLOSE_TIMEOUT)
    return WebSocket(connection, ConnectionClosed)


class WebSocket:
    """A websockets connection in the shape the chat uses (the tests' FakeSocket has it too): send() and receive()
    never raise for a closed connection; receive() gives None then, and close_code is the server's close code."""

    def __init__(self, connection, closed_error):
        self._connection, self._closed_error = connection, closed_error
        self.close_code: int | None = None

    async def send(self, data: str | bytes) -> bool:
        try:
            await self._connection.send(data)
            return True
        except self._closed_error:
            return False

    async def receive(self) -> str | bytes | None:
        try:
            return await self._connection.recv()
        except self._closed_error as exc:
            self.close_code = exc.rcvd.code if exc.rcvd is not None else None
            return None

    async def close(self, code: int = 1000) -> None:
        try:
            await self._connection.close(code)
        except Exception:   # already closed or broken: nothing left to close
            log.debug("live chat: closing the WebSocket failed", exc_info=True)


class SpeechStart:
    """A companion chat's own voice detector (spec 4.3): silero VAD with the speech listener's settings
    (voice.make_vad: its model file and timings), telling where the patient begins to speak.

    accept() takes float32 samples at 16 kHz, any number at a time, and is True for the call in which speech began
    (the VAD says so after voice.MIN_SPEECH_SECONDS of it, and speech ends after voice.MIN_SILENCE_SECONDS of quiet);
    `speaking` is the VAD's state after the last call: it hears speech now.
    sherpa_onnx (on the robot; not in this repo's test environment) is imported only when one is built: building one
    raises ImportError without it, and FileNotFoundError without the model file (voice.STT_FILES in `models_dir`)."""

    def __init__(self, models_dir: Path):
        models_dir = Path(models_dir)
        missing = [name for name in STT_FILES if not (models_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"the voice detector needs {', '.join(missing)} in {models_dir}")
        self._vad = make_vad(models_dir)
        self._pending = np.zeros(0, dtype=np.float32)
        self._speech = False

    def accept(self, samples: np.ndarray) -> bool:
        self._pending = np.concatenate([self._pending, np.asarray(samples, dtype=np.float32)])
        began = False
        while len(self._pending) >= VAD_WINDOW:
            self._vad.accept_waveform(self._pending[:VAD_WINDOW])
            self._pending = self._pending[VAD_WINDOW:]
            speech = bool(self._vad.is_speech_detected())
            began = began or (speech and not self._speech)
            self._speech = speech
        while not self._vad.empty():   # its finished segments aren't needed: dropped, or they would pile up
            self._vad.pop()
        return began

    @property
    def speaking(self) -> bool:
        return self._speech


class LiveChat:
    """One live check-in: run() opens the WebSocket, streams the microphone, plays what comes back, and returns how it
    ended. Use each LiveChat once. stop() ends it from outside (the task stopped, the bridge shuts down; with a last
    line: Reachy rests, or a medicine is due).

    `connect(url, headers)` opens the socket (default: connect_websocket); `clock` paces the speaker and times the
    limits; `sleep` and `run_blocking` (robot calls, Matcha, the voice detector) are replaced in the tests;
    `gestures`: the settings page's check-in gestures switch (Reachy's "speak" gesture while it makes sound, still
    during the help line); `speech_start`: a companion chat's voice detector (a SpeechStart; None: no 'speech' to the
    server). `last_speech_at` (on `clock`) is when that detector last heard the patient begin to speak while Reachy
    made no sound, and `last_voice_at` the last frame on which it heard the patient speaking (its speech state, not
    an onset) while Reachy made no sound; None until then. `closing` is True once the chat's ending is decided (the
    server's end or fallback, a dropped connection, the robot's own ending) and what is queued plays out. `lines` is
    the kept copies of Reachy's own lines in the live voice (bridge/lines.py), played instead of Matcha when the
    server's `clip` names one (_start_say); None: Matcha only. `speaker_lead`: how far ahead of the moment it is heard
    queued sound goes into the SDK's player (SPEAKER_LEAD_SECONDS; the session sets the settings page's value, as it
    sets `gestures`); 0, the default here, is the just-in-time speaker of 0.18.7.
    """

    def __init__(self, app, robot, speaker, *, connect=None, clock=time.monotonic, sleep=asyncio.sleep,
                 run_blocking=asyncio.to_thread, gestures=True, speech_start=None, hardware=None, lines=None,
                 speaker_lead=0.0):
        self.app, self.robot, self.speaker = app, robot, speaker
        self.speaker_lead = speaker_lead   # seconds (0 to SPEAKER_LEAD_MAX_SECONDS); read at every speaker tick
        self.lines = lines            # bridge/lines.py LineCache: Reachy's lines in the live voice (session.py sets
                                      # it too); None: Matcha only
        self.hardware = hardware      # reachy_hardware.ReachyMiniHardware for the server's tool requests; None: refused
        self.mood = None              # the multimodal emotion engine (session.py sets it), for the emotion request
        self._requests: set[asyncio.Task] = set()   # the tool requests being answered
        self._connect = connect or connect_websocket
        self.clock, self._sleep, self._run_blocking = clock, sleep, run_blocking
        self.gestures = gestures
        self.petting = None
        self._petting_echo = None
        self._listening = LiveListening()
        self.petting_allowed = lambda: False   # session supplies its current microphone/stop permissions
        self.speech_start = speech_start
        self.player = Player()
        self.conversation_id: str | None = None
        self.frames_sent = 0          # microphone frames sent
        self.frames_dropped = 0       # microphone frames never sent: pushed out of the full queue (MIC_BACKLOG_FRAMES)
        self.mic_stalls = 0           # microphone frame sends that blocked longer than MIC_STALL_SECONDS
        self._mic_frames: deque = deque()   # microphone frames heard (_mic_loop), waiting for the socket (_mic_send)
        self._mic_queued = asyncio.Event()  # set when frames were queued
        self._mic_closed = False      # _mic_send found the connection closed: nothing more is read for it
        self.dropped_audio = 0        # frames of GPT-Live's voice that came while Reachy said its own line
        self.last_reply_at: float | None = None   # incoming GPT-Live audio, not the patient's VAD
        self.last_speech_at: float | None = None
        self.last_voice_at: float | None = None
        self.closing = False
        self._socket = None
        self._inbox: asyncio.Queue = asyncio.Queue()   # the server's messages; None once the connection closed
        self._ready = False
        self._companion = False       # the server's 'ready' carried Reachy's opening: the companion relay
        self._stop_reason: str | None = None
        self._last_line: str | None = None   # stop(say=...): Reachy's last line
        self._last_clip: str | None = None   # stop(clip=...): the kept copy of that line, if the cache has one
        self._finish_reply_until = 0.0
        self._finish_reply = False    # chat-to-medicine handoff drains the reply without adding a closing line
        self._last_line_queued = False       # ... queued when the chat ended: the final drain plays it out
        self._workers: list[asyncio.Task] = []
        self._speaker_task: asyncio.Task | None = None   # the play loop (one of _workers): the final drain watches it
        self._says: set[asyncio.Task] = set()
        self._saying = 0              # Reachy's own lines still being synthesised
        self._say_tail = 0            # blocks the microphone still stays silent after Reachy's own line
        # ... and, when its last block went in ahead (the speaker lead), until SAY_TAIL_SECONDS after this (clock)
        self._say_heard_at: float | None = None
        # When the last block with sound is heard (clock): when it went to the speaker, plus the speaker lead it went in
        # with (0.18.8; at once when just in time); the echo guard, the idle moves and the false-wake rest count from it
        self._sound_at: float | None = None
        self._sound_ahead = False     # ... that block went in ahead of its moment: 'idle' also waits for its moment
        self._audio_heard_at: float | None = None   # when the last block of queued sound is heard (the final drain)
        self._signal_at: float | None = None   # when the last 'speech' went to the server
        self._playing = False         # Reachy makes sound: from its first block with sound until 'idle'
        # 'playing' goes when that first block is heard (0.18.8: it may go in ahead), with the speaking gesture; None
        # once reported. Its kind (SAY, STILL, LIVE) decides that gesture.
        self._playing_at: float | None = None
        self._playing_kind: str | None = None
        self._quiet = 0               # blocks without sound since the last one with sound
        self.late_fills = 0           # times the speaker's clock fell LATE_RESET_SECONDS behind and silence filled the gap
        # The play loop's 'playing' / 'idle' wait here for their own sender (_report_loop, 0.18.8): a send that waits for
        # the socket (websockets awaits its drain above 32 KB unsent) never holds the speaker up
        self._outbox: deque = deque()
        self._outbox_ready = asyncio.Event()
        self._cleared = False         # a flush emptied the SDK's player: its timeline starts afresh at the next push
        # Speaker stalls (0.18.8, _note_tick): how many, how many while Reachy made sound, the latest the loop came back
        # while it made sound (seconds), and the rate limit of their log lines
        self.stalls = 0
        self.speech_stalls = 0
        self.max_late_speaking = 0.0
        self._stall_logged_at: float | None = None
        self._stalls_unlogged = 0
        self._speaker_started: float | None = None   # when the play loop started (clock): the stall lines count from it
        self._expressed = False       # the server set a posture (`express`): lifted when the chat ends
        self._footed = False          # the server's bystander posture (`footing`) is on: lifted when the chat ends
        self._footing_side: int | None = None   # ... the side it turns the head to (-1, 1; 0 no turn), None when off
        self._help_asked = False      # the server asked for the help line (a risk): the chat ends after it
        self._gesture_mode: str | None = None
        self._speaker_lock = asyncio.Lock()   # a flush never lands between taking a block and pushing it
        # The wake call (0.18.6; session.py sets `wake` for a task with wake: true)
        self.wake = False
        self.wake_ack = None          # optional clip fetch; only the opening waits for a cache miss
        self.wake_move = None         # session-owned wake; only playback and motion wait, never microphone capture
        self._wake_backlog = False    # preserve the startup backlog until the socket has sent it all
        self.wake_audio = []          # sole listener handover, followed by chunks captured before ready
        self.motion_ready = lambda: True
        self.start_speech_wobble = None   # session callbacks, independent of the gestures switch
        self.stop_speech_wobble = None
        self._wake_ack_pending = False
        self.ready_at: float | None = None    # when 'ready' came (clock)
        self.waiver_over = False      # the server paused the chat or answered not_seen: its camera-first waiver is over
        self._wake_opening: asyncio.Task | None = None   # the wake_ack line being said: GPT-Live's voice waits behind it
        self._held_live: list = []    # (pcm, when it came): GPT-Live's voice while that line is still being queued

    def stop(self, reason: str, say: str | None = None, clip: str | None = None,
             finish_reply: bool = False) -> None:
        """End the chat now: run() tells the server `end {reason}` and returns an "ended" outcome. Call it on the
        chat's event loop (the bridge's stop paths run there); only the first call counts.

        Without `say`, what is queued is dropped at once, unless `finish_reply` is set (29 Nov 2026: the
        medicine handoff keeps the current reply, without adding MEDICINE_LINE). From the 30 Nov review it also
        receives trailing reply chunks until playback is quiet, bounded by DRAIN_LIMIT_SECONDS, before sending
        end. With `say` (Reachy's last line, in the voice's Simplified
        characters), what is queued still plays (Reachy finishes its sentence), then Reachy says the line through the
        same queue; `end` goes to the server at once, so GPT-Live says nothing more, and run() returns once the line
        has played (DRAIN_LIMIT_SECONDS at most). `clip` names the line's kept copy in the live voice ("rest",
        "medicine"; bridge/lines.py): it plays instead of Matcha when the cache has one. Once `closing` is set (the
        server ended the chat or fell back: its final drain plays its help line) the session asks for no companion
        ending (medicine, rest, a lost voice detector or camera); a stop that still comes then (stop_all, the app
        shutting down) cuts that drain, with or without a line, and its line is not said."""
        if self._stop_reason is None:
            self._finish_reply = finish_reply and not self.closing
            self._finish_reply_until = self.clock() + DRAIN_LIMIT_SECONDS
            self._stop_reason, self._last_line, self._last_clip = reason, say, clip
            self._inbox.put_nowait(_STOP)

    async def run(self, task_id: str, language: str) -> LiveOutcome:
        """The whole live chat. A failure of the server, the connection or the robot's audio never raises: it ends
        the chat with a "fallback" outcome. Cancelling it stops everything, without a word to the server."""
        try:
            started = bool(await self._run_blocking(self.robot.start_live_audio))
        except Exception:
            log.exception("live chat: the speaker did not start")
            started = False
        if not started:
            log.warning("live chat: no speaker now; Reachy uses the text chat")
            return LiveOutcome("fallback", NO_AUDIO, None)
        ended: LiveOutcome | None = None   # how the chat ended; None in the finally: it was cut (cancelled)
        try:
            if self.wake:
                self._workers.append(asyncio.create_task(self._mic_loop(), name="wake-microphone"))
            try:
                self._socket = await asyncio.wait_for(self._connect(self.app.live_url(), self.app.auth_header()),
                                                      CONNECT_TIMEOUT + 1)
            except Exception as exc:   # refused, timed out, an HTTP answer instead of a WebSocket (an older server)
                log.warning("live chat: no connection to the server (%r); Reachy uses the text chat", exc)
                return LiveOutcome("fallback", CONNECT_FAILED, None)
            await self._send({"type": "start", "task_id": task_id, "language": language, "rate": RATE,
                              "bridge_version": __version__,
                              "features": [*FEATURES, *([PAGES] if hasattr(self.robot, "show_page") else []),
                                           *([subtitles.FEATURE] if subtitles.has_screen(self.robot) else [])]})
            self._speaker_task = asyncio.create_task(self._play_loop(), name="live-speaker")
            reaction = getattr(self.robot, "petting_chat", None)
            if callable(reaction):
                from medcare_reachy.bridge.petting import PettingReaction, SpeakerEchoFilter
                self._petting_echo = SpeakerEchoFilter()
                self.petting = PettingReaction(self.robot, lambda: (
                    self._ready and self.gestures and not self.closing and self._stop_reason is None
                    and self.petting_allowed()), react=reaction)
                log.info("[PET] chat rubbing detector enabled; VAD speech guard, local speaker echo filter")
            microphone = [] if self.wake else [asyncio.create_task(self._mic_loop(), name="live-microphone")]
            self._workers += [asyncio.create_task(self._read(), name="live-read"), *microphone,
                             asyncio.create_task(self._mic_send(), name="live-microphone-send"),
                             asyncio.create_task(self._report_loop(), name="live-reports"),
                             self._speaker_task]
            outcome, drain = await self._converse()
            self.closing = True
            if drain:
                await self._drain()
            if self._stop_reason is not None and not (outcome.kind == "ended" and outcome.reason == self._stop_reason):
                # stop() came during the drain: the server's earlier fallback or end no longer decides; only a risk
                # end keeps its flag
                outcome = LiveOutcome("ended", self._stop_reason, self.conversation_id,
                                      outcome.kind == "ended" and outcome.risk)
            ended = outcome
            return outcome
        finally:
            if self.stop_speech_wobble is not None:
                await self.stop_speech_wobble(ended.reason if ended is not None else "live chat stopped")
            if self.petting is not None:
                await self.petting.close()
            if self._speaker_task is not None:   # the chat got as far as its loops: its last line, however it ended
                self._log_summary(ended)
            tasks = [*self._workers, *self._says, *self._requests]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._unheard_audio():
                # Cut (cancelled, or a stop() that cut the final drain) with sound still pushed ahead into the SDK's
                # player (the speaker lead): it is dropped at once, as a flush drops it. Never after a drain that played
                # out: that waited until the last sound was heard
                try:
                    await self._run_blocking(self.robot.clear_live_audio)
                except Exception:
                    log.exception("live chat %s: clearing the speaker failed", self.conversation_id)
            if self._socket is not None:
                await self._socket.close()
            if self.hardware is not None:
                # The chat's emotes end with it: an emote still running finishes its gotos (bounded), and the
                # adapter's workers are closed, so the session's own moves after the chat never race a gesture
                try:
                    await asyncio.wait_for(self.hardware.shutdown(), HARDWARE_STOP_SECONDS)
                except Exception:
                    log.exception("live chat: the hardware adapter did not stop cleanly")
            if self._expressed:
                try:
                    self.robot.express(None)   # the chat's posture ends with it
                except Exception:
                    log.exception("live chat: the posture could not be lifted")
            if self._footed:
                try:
                    self.robot.footing(None)   # and so does the bystander posture
                except Exception:
                    log.exception("live chat: the bystander posture could not be lifted")
            self._set_gesture(None)
            try:
                await self._run_blocking(self.robot.stop_live_audio)
            except Exception:
                log.exception("live chat: the speaker did not stop cleanly")

    def _log_summary(self, outcome: LiveOutcome | None) -> None:
        """The chat's last line: how it ended (None: cut, run() was cancelled: the session's stop_all, the app shutting
        down, a withdrawn microphone, its own time limits), the microphone frames sent, dropped and expected, the
        player's underruns and buffer, and the speaker's late fills and stalls (0.18.8), so an A/B by ear has numbers
        for every chat."""
        kind, reason = ("cut", "cancelled") if outcome is None else (outcome.kind, outcome.reason)
        # The microphone frames the clock expected from 'ready' on (one per FRAME_SAMPLES), against those sent: far
        # fewer means the microphone's loop starved too
        expected = 0 if self.ready_at is None else int((self.clock() - self.ready_at) * RATE / FRAME_SAMPLES)
        log.info("live chat %s: %s (%s); %d microphone frames sent, %d dropped (%d stalled sends) of %d expected, "
                 "%d underruns, buffer %.1f s, %d late fills; speaker lead %d ms, %d stalls (%d while Reachy made "
                 "sound, at most %d ms late while it did)", self.conversation_id, kind, reason, self.frames_sent,
                 self.frames_dropped, self.mic_stalls, expected, self.player.underruns, self.player.target,
                 self.late_fills, round(self.speaker_lead * 1000), self.stalls, self.speech_stalls,
                 round(self.max_late_speaking * 1000))

    # ── the server's messages ────────────────────────────────────────────
    async def _converse(self) -> tuple[LiveOutcome, bool]:
        """Handle what the server sends until the chat ends: (how it ended, whether what is queued still plays)."""
        started = self.clock()
        while True:
            ending = self._robot_ending(started)
            if ending is not None:
                if self._stop_reason is not None and self._last_line is not None:
                    self._start_say(self._last_line, self._stop_reason, self._last_clip)   # after what is queued
                    self._last_line_queued = True
                elif not self._finish_reply:
                    await self._flush(report=False)
                await self._send({"type": "end", "reason": ending.reason})
                return ending, self._last_line_queued or self._finish_reply
            try:
                message = await asyncio.wait_for(self._inbox.get(), POLL_SECONDS)
            except asyncio.TimeoutError:
                continue
            if message is _STOP:
                continue
            if message is None:
                code = self._socket.close_code
                log.warning("live chat %s: the connection closed (code %s)", self.conversation_id, code)
                return LiveOutcome("fallback", CLOSE_REASONS.get(code, DISCONNECTED), None), True
            if isinstance(message, (bytes, bytearray)):
                self._audio(bytes(message))
                continue
            outcome = await self._control(message)
            if outcome is not None:
                return outcome, True

    def _robot_ending(self, started: float) -> LiveOutcome | None:
        """Whether the robot ends the chat itself now: stop(), a failed audio or socket loop, no answer to 'start', or
        MAX_SECONDS (not in a companion chat: it lasts until the patient's goodbye or the robot's own ending)."""
        if self._stop_reason is not None:
            # The medicine wait cap asks for an end, but an in-flight confirmation may still have chunks on
            # the wire. Keep receiving its tail within the existing drain bound before sending end; sending
            # end first can stop the server halfway through that sentence (30 Nov 2026, finding 24).
            if (self._finish_reply and self._last_line is None and self.clock() < self._finish_reply_until
                    and not self.reply_quiet()):
                return None
            return LiveOutcome("ended", self._stop_reason, self.conversation_id)
        for task in self._workers:
            if task.done() and not task.cancelled() and task.exception() is not None:
                log.error("live chat %s: %s failed: %r", self.conversation_id, task.get_name(), task.exception())
                return LiveOutcome("fallback", ROBOT_ERROR, None)
        elapsed = self.clock() - started
        if not self._ready and elapsed >= READY_TIMEOUT:
            log.warning("live chat: no answer from the server within %.0f s; Reachy uses the text chat", READY_TIMEOUT)
            return LiveOutcome("fallback", NO_ANSWER, None)
        if elapsed >= MAX_SECONDS and not self._companion:
            return LiveOutcome("ended", MAX_LENGTH, self.conversation_id)
        return None

    async def _control(self, text: str) -> LiveOutcome | None:
        try:
            message = json.loads(text)
        except ValueError:
            message = None
        kind = message.get("type") if isinstance(message, dict) else None
        if kind == "ready":
            conversation_id = message.get("conversation_id")
            self.conversation_id = None if conversation_id is None else str(conversation_id)
            self._listening.enabled = message.get(FEATURE) is True
            self._ready = True
            self.ready_at = self.clock()
            if self.wake_move is not None:
                self.wake_move.ready_at = self.wake_move.clock()
            log.info("live chat %s: ready", self.conversation_id)
            opening = message.get("speech_text")
            if isinstance(opening, str) and opening.strip():
                # The companion relay: Reachy greets in its own voice first; GPT-Live starts when the patient answers
                self._companion = True
                clip = message.get("clip")
                self._wake_ack_pending = self.wake
                said = self._start_say(opening, "opening", clip if isinstance(clip, dict) else None,
                                       message.get("text"))
                if self.wake and said is not None:
                    # A wake call's wake_ack: GPT-Live may start at once from the words said with the name, and its
                    # voice waits behind this line (_audio)
                    self._wake_opening = said
                    said.add_done_callback(lambda _task: self._release_held())
        elif kind == "flush":
            if message.get("reason") == FEATURE and not self._listening.may_flush(
                    self._say_active() or self._in_say_tail() or self.closing):
                return None
            self._drop_wake_opening()   # the server's risk path right after ready: no wake_ack after the help line
            await self._flush()
        elif kind == "say":
            clip = message.get("clip")
            self._start_say(message.get("speech_text"), message.get("reason"),
                            clip if isinstance(clip, dict) else None, message.get("text"))
        elif kind == "words":
            subtitles.show(self.robot, str(message.get("hers") or ""), str(message.get("yours") or ""))
        elif kind == "paused":
            # GPT-Live was closed until the patient speaks again. What it said still plays out; Reachy's "speak"
            # gesture ends with its sound, as after every reply (_after_block), so it holds still and listens.
            log.info("live chat %s: paused until the patient speaks again", self.conversation_id)
            self.waiver_over = True   # a wake chat's first pause ends the server's camera-first waiver
        elif kind == "not_seen":
            log.info("live chat %s: the patient's voice did not restart GPT-Live: not seen by the camera lately",
                     self.conversation_id)
            self.waiver_over = True   # camera first applies again (the server sends none while it waives it)
        elif kind == "camera":
            self._start_request(self._camera_request(message))
        elif kind == "emote":
            self._start_request(self._emote_request(message), motion=True)
        elif kind == "emotion":
            self._start_request(self._emotion_request(message))
        elif kind == "dance":
            self._start_request(self._dance_request(message), motion=True)
        elif kind == "stop_dance":
            self._start_request(self._stop_dance_request(message))
        elif kind == "express":
            self._start_request(self._express_request(message), motion=True)
        elif kind == "page":
            self._start_request(self._page_request(message))
        elif kind == "react":
            self._react(message)
        elif kind == "footing":
            self._set_footing(message)
        elif kind == "fallback":
            conversation_id = message.get("conversation_id") or self.conversation_id   # never lose the stored turns
            return LiveOutcome("fallback", str(message.get("reason") or "fallback"),
                               None if conversation_id is None else str(conversation_id))
        elif kind == "end":
            return LiveOutcome("ended", str(message.get("reason") or "end"), self.conversation_id,
                               bool(message.get("risk")))
        else:
            log.warning("live chat: ignored a message it does not know (%s)", kind or "not a JSON object")
        return None

    # ── the GPT-Live agent's tool requests (reachy_hardware) ─────────────
    def _start_request(self, coroutine, motion=False) -> None:
        async def placed():
            try:
                if motion and self.wake_move is not None:
                    try:
                        await self.wake_move.wait()
                    except Exception:
                        return   # the session owns the failed wake; never try another motion
                    while not self.motion_ready():
                        await self._sleep(0.01)
                await coroutine
            finally:
                coroutine.close()
        task = asyncio.create_task(placed(), name="live-tool-request")
        track_task(task, self._requests)
        task.add_done_callback(lambda _task: coroutine.close())

    async def _camera_request(self, message: dict) -> None:
        """A fresh frame for the server's camera tool, as a JPEG in base64 (the camera worker, then encode)."""
        answer = {"type": "frame", "request_id": message.get("request_id")}
        if self.hardware is None:
            answer["error"] = "no_camera"
        else:
            try:
                jpeg, frame = await self.hardware.capture_jpeg()
                answer.update(jpeg=base64.b64encode(jpeg).decode("ascii"), width=frame.width, height=frame.height,
                              captured_at=frame.captured_at_monotonic)
            except Exception as error:
                log.warning("live chat %s: the camera tool request failed (%s)", self.conversation_id,
                            type(error).__name__)
                answer["error"] = (str(error) or type(error).__name__)[:80]
            known_faces = getattr(self.robot, "known_faces", None)   # Kebbi's greeter; Reachy has no face service
            if message.get("who") and known_faces is not None and "jpeg" in answer:
                try:
                    answer["known"] = await asyncio.wait_for(self._run_blocking(known_faces, jpeg), KNOWN_FACES_SECONDS)
                except Exception as error:   # the picture still answers
                    log.warning("live chat %s: nobody could be named (%s)", self.conversation_id, type(error).__name__)
        await self._send(answer)

    async def _page_request(self, message: dict) -> None:
        """A page of the web app on the robot's own screen, or down / up / close of the open one. The server decided who
        may see it; `account`: the only login it is for."""
        answer = {"type": "page_result", "request_id": message.get("request_id"), "ok": False}
        try:
            answer["error"] = self.robot.show_page(str(message.get("go") or ""), message.get("account"))
            answer["ok"] = answer["error"] is None
        except Exception as error:
            answer["error"] = type(error).__name__
        await self._send(answer)

    async def _emote_request(self, message: dict) -> None:
        """Queue an emote for the server's gesture tool and answer at once; refused when the settings page's
        check-in gestures switch is off (as Reachy's speaking gesture is), or without the hardware adapter."""
        answer = {"type": "emote_result", "request_id": message.get("request_id"), "ok": False}
        if self.hardware is None:
            answer["error"] = "no_motion"
        elif not self.gestures:
            answer["error"] = "gestures_off"
        else:
            try:
                result = await self.hardware.trigger_emote(str(message.get("preset") or ""))
                answer.update(ok=True, result=result)
            except Exception as error:
                answer["error"] = (str(error) or type(error).__name__)[:80]
        await self._send(answer)

    async def _dance_request(self, message: dict) -> None:
        """Start a recorded dance for the server's dance tool and answer at once (the dance runs on the motion
        worker); refused like an emote without the hardware adapter or with the check-in gestures switch off."""
        wanted = message.get("dance")
        log.info("[TOOL] dance called: dance=%s repeat=%s", wanted or "any", message.get("repeat") or 1)
        answer = {"type": "dance_result", "request_id": message.get("request_id"), "ok": False}
        if self.hardware is None:
            answer["error"] = "no_motion"
        elif not self.gestures:
            answer["error"] = "gestures_off"
        else:
            try:
                repeat = int(message.get("repeat") or 1)
            except (TypeError, ValueError):
                repeat = 1
            try:
                result = await self.hardware.start_dance(str(wanted) if wanted else None, repeat)
                answer.update(ok=True, result=result)
            except Exception as error:
                answer["error"] = (str(error) or type(error).__name__)[:120]
        await self._send(answer)

    async def _express_request(self, message: dict) -> None:
        """Reachy's body language for what the conversation carries (the server's affect reading of the patient's
        words, or its play_emotion tool): `affect` sets the sustained posture ("concern", "joy", or null to lift it;
        absent: unchanged), `move` plays one of the SDK's recorded emotion moves once, on the motion worker. Only
        a message with a request_id is answered (express_result). Nothing moves with the check-in gestures switch
        off, as for the emotes."""
        affect, move = message.get("affect", "unchanged"), message.get("move")
        log.info("[EXPRESS] affect=%s move=%s (%s)", affect, move or "-", message.get("reason") or "server")
        answer = {"type": "express_result", "request_id": message.get("request_id"), "ok": False}
        if not self.gestures:
            answer["error"] = "gestures_off"
        else:
            try:
                if affect != "unchanged":
                    posture = None if affect in (None, "neutral", "") else str(affect)
                    self.robot.express(posture)
                    self._expressed = self._expressed or posture is not None
                result = {"affect": affect}
                if move:
                    if self.hardware is None:
                        raise RuntimeError("no_motion")
                    result["move"] = await self.hardware.play_emotion(str(move))
                answer.update(ok=True, result=result)
            except Exception as error:
                log.warning("live chat %s: the expression failed (%s)", self.conversation_id,
                            (str(error) or type(error).__name__)[:120])
                answer["error"] = (str(error) or type(error).__name__)[:120]
        if message.get("request_id") is not None:
            await self._send(answer)

    def _react(self, message: dict) -> None:
        """The server's attention gate heard side talk worth a little reaction (laughter, happy talk; `soften` for sad
        talk): one short silent movement (gestures.pulse). Never while Reachy is speaking or just spoke, and nothing
        with the check-in gestures switch off."""
        variant = message.get("variant")
        if not self.gestures or variant not in REACTIONS or not self._hearing():
            return
        log.info("[REACT] %s (%s)", variant, message.get("kind") or "side talk")
        try:
            self.robot.react(variant)
        except Exception as error:   # a little reaction is never worth breaking the chat over
            log.warning("live chat %s: the reaction failed (%s)", self.conversation_id, type(error).__name__)

    def _set_footing(self, message: dict) -> None:
        """The server's attention gate: people talk to each other ("side": the bystander posture, the head turned a
        little toward `side`) or to 小慈 again (anything else lifts it). Nothing with the check-in gestures switch
        off."""
        if not self.gestures:
            return
        side = message.get("side") if message.get("state") == "side" else None
        if side is not None and side not in (-1, 0, 1):
            side = 0
        try:
            self.robot.footing(side)
            self._footed, self._footing_side = side is not None, side
        except Exception as error:
            log.warning("live chat %s: the bystander posture failed (%s)", self.conversation_id, type(error).__name__)

    async def _stop_dance_request(self, message: dict) -> None:
        """Stop the dance playing now (or queued) for the server's stop_dance tool."""
        log.info("[TOOL] stop_dance called")
        answer = {"type": "dance_result", "request_id": message.get("request_id"), "ok": False}
        if self.hardware is None:
            answer["error"] = "no_motion"
        else:
            try:
                answer.update(ok=True, result=await self.hardware.stop_dance())
            except Exception as error:
                answer["error"] = (str(error) or type(error).__name__)[:120]
        await self._send(answer)

    async def _emotion_request(self, message: dict) -> None:
        """The robot's multimodal emotion for the server's emotion tool: the engine's report (multimodal/engine.py:
        the last fused face, voice and text result and each branch's status), off the loop; `available` false
        without an engine."""
        answer = {"type": "emotion_result", "request_id": message.get("request_id"), "available": False}
        report = getattr(self.mood, "report", None)
        if callable(report):
            try:
                answer.update(await self._run_blocking(report))
            except Exception as error:
                log.warning("live chat %s: the emotion tool request failed (%s)", self.conversation_id,
                            type(error).__name__)
                answer["error"] = (str(error) or type(error).__name__)[:80]
        else:
            answer["error"] = "no_emotion_engine"
        await self._send(answer)

    def _audio(self, pcm: bytes) -> None:
        if pcm and not self._say_active():
            self.last_reply_at = self.clock()
        if self._wake_opening is not None:
            # A wake call's wake_ack: GPT-Live's voice waits behind it, never over it. Held while the line is still
            # being queued (its pieces come one by one), then queued after it; once it has played, as below.
            if not self._wake_opening.done():
                self._held_live.append((pcm, self.clock()))
                return
            if self._held_live or self._saying or self.player.has(SAY, STILL):
                self._release_held()
                self.player.add_live(pcm, self.clock())
                return
            self._wake_opening = None
        if self._say_active():
            self.dropped_audio += 1   # GPT-Live's voice never follows or interrupts Reachy's own line
            return
        self.player.add_live(pcm, self.clock())

    def _release_held(self) -> None:
        """The wake_ack line is queued whole (or failed): GPT-Live's voice that came meanwhile goes behind it, in the
        order it came."""
        held, self._held_live = self._held_live, []
        for pcm, at in held:
            self.player.add_live(pcm, at)

    def _drop_wake_opening(self) -> None:
        """A flush: the wake_ack line still being made is cut, and GPT-Live's voice held behind it is dropped."""
        said, self._wake_opening = self._wake_opening, None
        self._held_live = []
        self._wake_ack_pending = False
        if said is not None and not said.done():
            said.cancel()

    async def _read(self) -> None:
        while True:
            message = await self._socket.receive()
            await self._inbox.put(message)
            if message is None:
                return

    async def _send(self, message: dict) -> bool:
        return await self._socket.send(json.dumps(message))

    def _report(self, message: dict) -> None:
        """'playing' / 'idle' to the server through the outbox (0.18.8), in the order they happen, never waited for:
        the play loop and a flush only queue them."""
        self._outbox.append(message)
        self._outbox_ready.set()

    async def _report_loop(self) -> None:
        """The outbox's own sender: each report in turn, as soon as the socket takes it (a closed one drops it)."""
        while True:
            if not self._outbox:
                self._outbox_ready.clear()
                await self._outbox_ready.wait()
                continue
            await self._send(self._outbox.popleft())

    # ── Reachy's own lines ───────────────────────────────────────────────
    def _start_say(self, text, reason, clip=None, shown=None) -> asyncio.Task | None:
        """Reachy's own line: from its kept copy in the live voice when `clip` names one the cache has (the server's
        `clip` {id, key}: only under that key; a bare id: any key, and a bare id comes only from stop(), since the
        ready and say handlers pass the server's field on only as a dict), else synthesised by Matcha one chunk at a
        time. The copy plays even when Matcha is off; without a copy and without Matcha the line is lost. `shown`: the
        same line as it is written, for the screen (`text` is written for a voice)."""
        if self.wake_move is not None and (not self.wake_move.task.done() or (
                reason == "opening" and self.wake_ack is not None and not self.wake_ack.done())):
            async def after_wake():
                try:
                    await self.wake_move.wait()
                    if reason == "opening" and self.wake_ack is not None:
                        await asyncio.shield(self.wake_ack)
                except Exception:
                    return   # the speaker loop and session report this same failed wake; no line follows it
                said = self._start_say(text, reason, clip, shown)
                if said is not None:
                    await said
            task = asyncio.create_task(after_wake(), name="wake-say")
            track_task(task, self._says)
            return task   # not _saying: the patient is still heard while the head rises
        if self.wake_move is not None:
            self.wake_move.task.result()   # failed wake: no acknowledgement, no retry
        path = self._kept_clip(clip)
        pieces = chunks(text if isinstance(text, str) else None)
        if path is None and (not pieces or self.speaker is None or not self.speaker.available):
            log.warning("live chat %s: Reachy cannot say its %s line (no voice or no text)",
                        self.conversation_id, reason)
            return None
        subtitles.show(self.robot, shown or text or "")
        self._saying += 1
        still = reason == "risk"
        self._help_asked = self._help_asked or still
        say = self._say(pieces, still) if path is None else self._say_clip(path, pieces, still)
        task = asyncio.create_task(say, name="live-say")
        track_task(task, self._says)
        task.add_done_callback(self._said)   # also for a task cancelled before its first step (a flush right after ready)
        return task

    def _said(self, _task: asyncio.Task) -> None:
        """The line's _saying window ends with its task, however that ends: the coroutine's own finally never runs
        when a flush cancels the task before its first step (ready and flush handled in one go on Python 3.12)."""
        self._saying -= 1

    def _kept_clip(self, clip) -> Path | None:
        """The kept copy `clip` names, when the cache has it: the server's {"id", "key"} only under that key; a bare
        id under any key (a bare id comes only from stop(): the server's field must be a dict, and the ready and say
        handlers pass nothing else on). None otherwise, and the cache fetches the copy for next time."""
        if self.lines is None:
            return None
        if isinstance(clip, str):
            line_id, key = clip, None
        elif isinstance(clip, dict):
            line_id, key = clip.get("id"), clip.get("key")
            if not isinstance(key, str) or not key:
                return None
        else:
            return None
        if not isinstance(line_id, str) or not line_id:
            return None
        try:
            path = self.lines.kept(line_id, key)
        except Exception as error:   # the cache never raises (bridge/lines.py); if it ever does, the line is not lost
            log.warning("live chat %s: the kept %s line could not be looked up (%s); Reachy says it itself",
                        self.conversation_id, line_id, type(error).__name__)
            return None
        if path is None:
            self.lines.refresh([line_id])
        return path

    async def _say_clip(self, path: Path, pieces: list[str], still: bool) -> None:
        """The kept copy, read off the loop and queued in CLIP_PIECE_SECONDS pieces, the next one once the last is
        playing (as Matcha's chunks come, so a server flush behaves the same). A copy that cannot be read is logged
        once, and Matcha says the line instead (`pieces`) when it is on; when it is off the line is lost, as it is
        today without a voice (one WARNING, never _say's traceback). However it ends (cancelled too: a flush cuts a wake
        call's wake_ack, 0.18.6), the line's _saying window ends once, in the task's done-callback (_said)."""
        try:
            pcm = await self._run_blocking(clip_pcm, path)
        except Exception as error:
            matcha = self.speaker is not None and self.speaker.available
            log.warning("live chat %s: the kept %s line could not be read (%s); %s", self.conversation_id,
                        Path(path).stem, type(error).__name__,
                        "Reachy says it itself" if matcha else "Matcha is off, so the line is lost")
            if matcha:
                await self._say(pieces, still)
            return
        step = round(CLIP_PIECE_SECONDS * RATE)
        for start in range(0, len(pcm), step):
            while self.player.queued_own() >= step:
                await self._sleep(BLOCK_SECONDS)
            self.player.add_say(pcm[start:start + step], still)

    async def _say(self, pieces: list[str], still: bool) -> None:
        """Synthesise one chunk at a time and queue each as it is ready, so the first sound waits for one chunk. The
        line's _saying window ends in its task's done-callback (_said)."""
        try:
            for piece in pieces:
                voiced = await self._run_blocking(self.speaker.synth, piece)
                if voiced is not None:
                    samples, rate = voiced
                    self.player.add_say(to_pcm(resample(np.asarray(samples, dtype=np.float32), int(rate), RATE)),
                                        still)
        except Exception:
            log.exception("live chat %s: Reachy's own line could not be synthesised", self.conversation_id)

    def _say_active(self) -> bool:
        return self._saying > 0 or self.player.has(SAY, STILL)

    # ── microphone and speaker ───────────────────────────────────────────
    async def _mic_loop(self) -> None:
        """The microphone in FRAME_SAMPLES frames for the server, from 'ready' on (nothing would hear them before), and
        silence instead while Reachy says its own line. The microphone's own pace paces the stream, which GPT-Live
        needs: no input audio, no output (spike robot-audio.md section 4). The frames wait for _mic_send in a queue
        this loop never waits on (robot app 0.18.4): while the link stalls it goes on reading, at most
        MIC_BACKLOG_FRAMES wait, and each frame heard beyond them pushes the oldest one out (frames_dropped), so after
        a stall the newest second goes out, never the whole backlog at once. A wake is the exception during startup:
        preserve the listener handover and everything before ready, then drain it without the one-second trim. The
        wake acknowledgement has not played yet, so those earlier words are never its echo."""
        pending = np.zeros(0, dtype="<i2")
        startup = self.wake
        saved_samples = 0
        while not self._mic_closed:
            read = asyncio.create_task(self._run_blocking(self.robot.get_audio))
            try:
                chunk = await asyncio.shield(read)
            except asyncio.CancelledError:
                # The worker may still be inside the SDK. Drain it before DoneListener resumes its one reader.
                await asyncio.gather(read, return_exceptions=True)
                raise
            if startup:
                if chunk is not None:
                    self.wake_audio.append(chunk)
                if not self._ready:
                    await self._sleep(MIC_IDLE_SECONDS)
                    continue
                if self.wake_audio:
                    pending = np.concatenate([pending, *(mic_pcm(*part) for part in self.wake_audio)])
                self.wake_audio = []
                saved_samples = len(pending)
                self._wake_backlog = bool(saved_samples)
                startup = False
                chunk = None
                while len(pending) >= FRAME_SAMPLES:
                    frame, pending = pending[:FRAME_SAMPLES], pending[FRAME_SAMPLES:]
                    self._mic_frames.append(frame)   # captured before ready: never mute it as the opening's echo
                    saved_samples -= FRAME_SAMPLES
                self._mic_queued.set()
            if chunk is None:
                await self._sleep(MIC_IDLE_SECONDS)
                continue
            if self._ready:
                pending = np.concatenate([pending, mic_pcm(*chunk)])
                while len(pending) >= FRAME_SAMPLES:
                    frame, pending = pending[:FRAME_SAMPLES], pending[FRAME_SAMPLES:]
                    if saved_samples <= 0 and (self._say_active() or self._in_say_tail()):
                        frame = np.zeros(FRAME_SAMPLES, dtype="<i2")
                    saved_samples = max(0, saved_samples - FRAME_SAMPLES)
                    if not self._wake_backlog and len(self._mic_frames) >= MIC_BACKLOG_FRAMES:
                        self._mic_frames.popleft()
                        self.frames_dropped += 1
                    self._mic_frames.append(frame)
                self._mic_queued.set()
            await self._sleep(0)

    def _petting_frame(self, frame):
        """Use the just-updated chat VAD before the acoustic heuristic; no second model or microphone reader.
        A missing/failed VAD cannot distinguish speech from rubbing, so petting stays quiet in that case.
        """
        if self.petting is None:
            return
        try:
            samples = frame.astype(np.float32) / 32768
            if self._petting_echo is not None and not self._listening.enabled:
                samples = self._petting_echo.clean(samples)
            self.petting.feed(samples, speech=(self.speech_start is None or self.speech_start.speaking))
        except Exception:
            log.exception("[PET] chat detector failed; conversation continues")

    async def _mic_send(self) -> None:
        """The queued microphone frames to the server, oldest first, each also to the voice detector (_listen). A send
        that blocks longer than MIC_STALL_SECONDS is a stalled link (mic_stalls); _mic_loop reads on meanwhile. Ends
        when the connection closed (_converse ends the chat), and the microphone is no longer read for it."""
        while True:
            if not self._mic_frames:
                self._mic_queued.clear()
                await self._mic_queued.wait()
                continue
            frame = await self._run_blocking(self._listening.clean, self._mic_frames.popleft())
            asked = self.clock()
            if not await self._socket.send(frame.tobytes()):
                self._mic_closed = True
                return
            if self.clock() - asked > MIC_STALL_SECONDS:
                self.mic_stalls += 1
            self.frames_sent += 1
            if not self._mic_frames:
                self._wake_backlog = False
            await self._listen(frame)

    async def _listen(self, frame: np.ndarray) -> None:
        """A companion chat's voice detector on one frame the server got (spec 4.3): `speech` to the server when the
        patient begins to speak, unless Reachy may be hearing itself (_hearing), at most one per
        SPEECH_SIGNAL_GAP_SECONDS. The detector hears every frame, Reachy's own sound too: only the signal waits."""
        if self.speech_start is None:
            return
        try:
            onset = await self._run_blocking(self.speech_start.accept, frame.astype(np.float32) / 32768)
        except Exception as error:
            log.warning("live chat %s: the voice detector failed (%s); no more speech signals in this chat",
                        self.conversation_id, type(error).__name__)
            self.speech_start = None
            self._petting_frame(frame)
            return
        self._petting_frame(frame)
        if not self._hearing(allow_barge=True):
            return
        now = self.clock()
        if self.speech_start.speaking:
            self.last_voice_at = now   # the patient speaks (the medicine ending waits for their words)
        state = self._listening.state(self.speech_start.speaking, now)
        # Onset precedes its state update: only the server can accept the onset.
        if state is not None and not onset:
            await self._send(state)
        if not onset:
            return
        self.last_speech_at = now
        if not self._listening.onset_due(now, self._signal_at, SPEECH_SIGNAL_GAP_SECONDS):
            return
        self._signal_at = now
        await self._send({"type": "speech"})
        if state is not None:
            await self._send(state)

    def _hearing(self, *, allow_barge: bool = False) -> bool:
        """Whether a voice the microphone hears now is the patient's: Reachy says no line of its own (the microphone
        sends silence then, and SAY_TAIL_BLOCKS after it), and no block with sound was heard from its speaker within
        SPEECH_ECHO_GUARD_SECONDS (its echo; _sound_at moves with the speaker lead). Negotiated barge-in bypasses
        only the GPT-Live playback guard; petting and protected lines keep their existing guard."""
        if self._say_active() or self._in_say_tail():
            return False
        return ((allow_barge and self._listening.enabled) or self._sound_at is None
                or self.clock() - self._sound_at >= SPEECH_ECHO_GUARD_SECONDS)

    def _in_say_tail(self) -> bool:
        """The microphone still stays silent after Reachy's own line: SAY_TAIL_BLOCKS blocks to the speaker after its
        last block, and, when that block went in ahead (the speaker lead, 0.18.8), until SAY_TAIL_SECONDS after it is
        heard, since the blocks pushed ahead of it then no longer count that time."""
        if self._say_tail:
            return True
        return self._say_heard_at is not None and self.clock() < self._say_heard_at + SAY_TAIL_SECONDS

    def _unheard_audio(self) -> bool:
        """Queued sound went into the SDK's player ahead of its moment (the speaker lead) and is not heard yet; never
        just in time."""
        return self._audio_heard_at is not None and self.clock() < self._audio_heard_at

    @property
    def footed(self) -> bool:
        """The bystander posture is on (the server's `footing`: people talk to each other, the head turns a little
        toward them; or, side 0, the lone patient looks away or is out of view); no idle movement meanwhile."""
        return self._footed

    @property
    def footing_side(self) -> int | None:
        """The side the bystander posture turns the head to: -1 or 1, 0 for a posture that turns nothing, None while
        it is off. The chat's face following holds only while it turns the head (session.py; from robot app 0.18.8,
        the user's decision of 17 Nov 2026: up to 0.18.7 it held for side 0 too, so the lone patient turning their
        head away stopped the following)."""
        return self._footing_side

    @property
    def help_line(self) -> bool:
        """Reachy's help line (said still, after a risk) was asked for or is queued; the chat's face following holds
        meanwhile (session.py, 0.18.5), and the chat ends after it."""
        return self._help_asked or self.player.has(STILL)

    def quiet_since(self) -> float | None:
        """For a wake call's false-wake rest (session.py, 0.18.6): when the chat last had sound or a voice (the latest
        of 'ready', Reachy's last block with sound and the patient's voice), or None while there is no quiet to count:
        not ready, the ending decided, Reachy making, holding or having queued sound, or the patient speaking now."""
        if not self._ready or self.closing or self._stop_reason is not None:
            return None
        if self._playing or self._say_active() or self._in_say_tail() or self.player.queued or self._held_live:
            return None
        if self.speech_start is not None and self.speech_start.speaking:
            return None
        marks = [mark for mark in (self.ready_at, self._sound_at, self.last_voice_at, self.last_speech_at)
                 if mark is not None]
        return max(marks) if marks else None

    def reply_quiet(self, seconds: float = 1.0) -> bool:
        """30 Nov 2026 handoff review: an empty playback queue is not the end of a streamed sentence.
        Keep receiving until the last chunk has been quiet for a second and all held/queued/ahead audio has
        played. Unlike at_rest this does not depend on gestures, a working VAD or pending motion tools.
        """
        return (self._inbox.empty() and not self._playing and not self._say_active() and not self.player.queued
                and not self._held_live and not self._unheard_audio()
                and (self.last_reply_at is None or self.clock() - self.last_reply_at >= seconds))

    def at_rest(self, settle: float) -> bool:
        """Whether this is a moment for one of 小慈's small idle movements (session.py, bridge/idle.py): the check-in
        gestures switch is on; the chat is ready and its ending not decided; nothing of GPT-Live's voice or of Reachy's
        own lines plays, is queued or is being made; the voice detector works and hears nobody; neither Reachy's sound
        nor the patient's voice (its onset or its speaking) came within `settle` seconds; people are not talking to
        each other (the bystander posture); and no tool motion (an emote, a dance, an emotion move) runs or waits."""
        if not self.gestures or not self._ready or self.closing or self._stop_reason is not None:
            return False
        if self._playing or self._say_active() or self._in_say_tail() or self.player.queued or self._footed:
            return False
        if self.speech_start is None or self.speech_start.speaking:
            return False
        now = self.clock()
        if any(mark is not None and now - mark < settle
               for mark in (self._sound_at, self.last_voice_at, self.last_speech_at)):
            return False
        return self.hardware is None or not getattr(self.hardware, "pending_motion_jobs", 0)

    async def _play_loop(self) -> None:
        """One block every BLOCK_SECONDS on an absolute-deadline clock (silence when nothing may play), as TCU's
        reachy_audio.py:96-127: small sleep overshoots never add up to a slower-than-real-time speaker.

        `next_tick` is where the next block starts on the SDK's playback timeline (on `clock`): the SDK keeps its
        timestamps continuous from block to block (media.LIVE_PTS_RESYNC_SECONDS). With the speaker lead (0.18.8) a
        block goes in once its place is less than `speaker_lead` away while queued sound may go ahead
        (Player.may_go_ahead: not the block that would run GPT-Live's voice dry while more may come), so the SDK holds
        up to that much of it and GStreamer's threads play it through a stall of this loop; silence still goes in just
        in time (a reply starts as soon as at lead 0). With lead 0 every block goes in at its place, unfaded, as up to
        0.18.7. While the timeline is more than a block ahead the loop looks again every block (new sound, a flush, a
        'playing' due). Every sleep and push that comes back late is noted (_note_tick); nothing sent from here waits
        for the socket (_report)."""
        if self.wake_move is not None:
            await self.wake_move.wait()   # also gates live audio when ready carried no opening
        next_tick = self._speaker_started = self.clock()
        while True:
            asked = self.clock()
            playing = self._playing
            async with self._speaker_lock:
                now = self.clock()
                if self._cleared:   # a flush emptied the SDK's player: its timeline starts afresh at this push
                    self._cleared = False
                    next_tick = min(next_tick, now)
                position = next_tick
                ahead = min(self.speaker_lead, max(0.0, position - now))   # heard this long from now
                block, kind = self.player.block(now, ahead, fades=self.speaker_lead > 0)
                if self.start_speech_wobble is not None and np.any(block):
                    await self.start_speech_wobble(self.conversation_id)
                if await self._run_blocking(self.robot.push_audio, block.astype(np.float32) / 32768) is False:
                    raise RuntimeError("the live speaker is unavailable")
            now = self.clock()
            self._note_tick(now - asked, now - position, playing)
            self._after_block(block, kind, ahead)
            next_tick += BLOCK_SECONDS
            now = self.clock()
            if now - next_tick > LATE_RESET_SECONDS:
                # Start afresh, never burst the missed blocks. The SDK keeps its playback timestamps continuous, so
                # the next blocks would stay this late and the speaker would drop every one of them (the silent chats
                # of 13 Oct 2026, media.LIVE_PTS_RESYNC_SECONDS): the gap goes to the speaker as silence first. With
                # the speaker lead this comes only once a stall outlasted the sound pushed ahead (by
                # LATE_RESET_SECONDS: next_tick is the end of what the SDK holds), and sound that comes back fades in
                async with self._speaker_lock:
                    try:
                        filled = await self._run_blocking(self.robot.fill_live_audio)
                    except Exception:
                        log.exception("live chat %s: the speaker's gap could not be filled", self.conversation_id)
                        filled = 0.0
                if filled:
                    self.late_fills += 1
                self.player.gap()
                next_tick = self.clock()
                continue
            while True:
                lead = self.speaker_lead
                due = next_tick - (lead if lead and self.player.may_go_ahead(now) else 0.0)
                if lead and self._cleared:
                    due = now   # a flush emptied the SDK's player: the next block goes in at once
                if not lead or due - now <= BLOCK_SECONDS:
                    await self._speaker_sleep(max(0.0, due - now), next_tick)
                    break
                await self._speaker_sleep(BLOCK_SECONDS, next_tick)   # the SDK holds more than a block: look again
                now = self.clock()
                self._report_heard(now)

    async def _speaker_sleep(self, seconds: float, next_tick: float) -> None:
        """The play loop's sleep; one that comes back late is noted (_note_tick)."""
        asked = self.clock() + seconds
        playing = self._playing
        await self._sleep(seconds)
        now = self.clock()
        self._note_tick(now - asked, now - next_tick, playing)

    def _note_tick(self, late: float, behind: float, playing: bool) -> None:
        """A sleep or a push of the play loop came back `late` seconds later than asked; `behind`: how far the SDK's
        timeline (the end of what it holds, or the block just pushed) is behind now (negative: sound still ahead);
        `playing`: Reachy made sound meanwhile. More than STALL_SECONDS late is a stall: counted, and logged at most
        once per STALL_LOG_SECONDS. The SDK starts its timeline afresh (a gap) when a block comes more than
        LIVE_PTS_RESYNC_SECONDS behind it; within LATE_RESET_SECONDS its ~100 ms latency still plays it."""
        if playing and late > self.max_late_speaking:
            self.max_late_speaking = late
        if late <= STALL_SECONDS:
            return
        self.stalls += 1
        self.speech_stalls += playing
        now = self.clock()
        if self._stall_logged_at is not None and now - self._stall_logged_at < STALL_LOG_SECONDS:
            self._stalls_unlogged += 1
            return
        more, self._stalls_unlogged, self._stall_logged_at = self._stalls_unlogged, 0, now
        reanchor = behind > LIVE_PTS_RESYNC_SECONDS
        if behind <= 0:
            what = f"covered: the speaker still held {round(-behind * 1000)} ms"
        elif behind <= LATE_RESET_SECONDS:
            what = f"{round(behind * 1000)} ms behind the speaker's timeline, within its latency"
        else:
            what = f"{round(behind * 1000)} ms behind the speaker's timeline: a gap"
        log.log(logging.WARNING if playing and behind > LATE_RESET_SECONDS else logging.INFO,
                "[SPEAKER] live chat %s: stall at %.1f s, the speaker loop came back %d ms late (lead %d ms); %s; "
                "sound %s; the SDK %s%s", self.conversation_id, now - (self._speaker_started or now),
                round(late * 1000), round(self.speaker_lead * 1000), what, "playing" if playing else "silent",
                "re-anchors its timeline (over 200 ms behind)" if reanchor else "keeps its timeline",
                f" (+{more} stalls since the last line)" if more else "")

    def _after_block(self, block: np.ndarray, kind: str | None, ahead: float = 0.0) -> None:
        """'playing' at the first block with sound, 'idle' IDLE_QUIET_BLOCKS after the last one, but never while
        Reachy's own line is still queued or being made (a pause in a kept copy, or quiet at its end): the server
        sends its own audio on 'idle' (live_session.speak, the reminder), and _audio would drop it. The gestures
        follow. `ahead`: the block is heard that long from now (the speaker lead, 0.18.8): 'playing' and the speaking
        gesture wait for that moment (_report_heard), so 'playing' still means the patient hears Reachy, within the
        SDK's latency as at lead 0; the echo guard counts from it (_sound_at), and 'idle' and the microphone's silence
        after Reachy's own line also wait for IDLE_QUIET_SECONDS / SAY_TAIL_SECONDS after the block that went in ahead
        is heard. The reports go through the outbox, never waited for here."""
        self._listening.played(block)
        if self._petting_echo is not None:
            self._petting_echo.add(block)
        now = self.clock()
        heard = now + ahead
        if kind in (SAY, STILL):
            self._say_tail = SAY_TAIL_BLOCKS
            self._say_heard_at = heard if ahead > 0 else None
        elif self._say_tail:
            self._say_tail -= 1
        if kind is not None:
            self._audio_heard_at = heard
        if (self._wake_opening is not None and self._wake_opening.done() and not self._held_live
                and not self.player.has(SAY, STILL)):
            self._wake_opening = None   # wake_ack has played: a later line of Reachy's own drops GPT-Live's voice again
        if kind is not None and int(np.abs(block.astype(np.int32)).max()) > ONSET_LEVEL:
            if self._wake_ack_pending and kind in (SAY, STILL) and self.wake_move is not None:
                self._wake_ack_pending = False
                self.wake_move.ack_at = self.wake_move.clock() + ahead
                self.wake_move.timeline()
            self._quiet = 0
            self._sound_at, self._sound_ahead = heard, ahead > 0
            if not self._playing:
                self._playing = True
                self._playing_at, self._playing_kind = heard, kind
            elif self._playing_at is None:
                self._set_gesture(None if kind == STILL else "speak")
        elif self._playing:
            self._quiet += 1
            if (self._quiet >= IDLE_QUIET_BLOCKS and not self._say_active()
                    and not (self._sound_ahead and now < self._sound_at + IDLE_QUIET_SECONDS)):
                self._playing = False
                self._set_gesture(None)
                if self._playing_at is None:   # never 'idle' without 'playing': that sound was never heard
                    self._report({"type": "idle"})
                self._playing_at = None
        self._report_heard(now)

    def _report_heard(self, now: float) -> None:
        """'playing' and the speaking gesture (still for the help line) once the first block with sound is heard."""
        if self._playing_at is not None and now >= self._playing_at:
            self._playing_at = None
            self._set_gesture(None if self._playing_kind == STILL else "speak")
            self._report({"type": "playing"})

    async def _flush(self, report: bool = True) -> None:
        """Drop everything queued, here and in the SDK (also what went in ahead: the speaker lead), at once; `report`:
        tell the server Reachy is idle again (only after a 'playing': sound cut before it was heard is no sound)."""
        async with self._speaker_lock:
            self.player.flush()
            try:
                await self._run_blocking(self.robot.clear_live_audio)
                self._cleared, self._audio_heard_at = True, None
            except Exception:
                log.exception("live chat %s: clearing the speaker failed", self.conversation_id)
        if self._playing:
            heard = self._playing_at is None
            self._playing, self._quiet, self._playing_at = False, 0, None
            self._set_gesture(None)
            if report and heard:
                self._report({"type": "idle"})

    async def _drain(self) -> None:
        """After the server's end or fallback, a dropped connection, or a stop() with a last line, nothing more comes:
        what is queued (Reachy's help line or last line above all) plays now without waiting for the buffer, for
        DRAIN_LIMIT_SECONDS at most, until a stop() that comes meanwhile (a last line is never cut so). It watches the
        play loop by name, never by its place in _workers: the microphone's sender (robot app 0.18.4) ends as soon as
        the server closes the socket, and watching it cut the help line after a risk end. With the speaker lead
        (0.18.8) it also waits until the last block of sound that went in ahead is heard; what is left then is the
        SDK's own latency, as at lead 0 (media.LIVE_TAIL_SECONDS)."""
        self.player.finish()
        deadline = self.clock() + DRAIN_LIMIT_SECONDS
        speaker = self._speaker_task
        while ((self._says or self._saying or self.player.queued or self._unheard_audio()) and self.clock() < deadline
               and not speaker.done() and (self._stop_reason is None or self._last_line_queued or self._finish_reply)):
            await self._sleep(BLOCK_SECONDS)

    def _set_gesture(self, mode: str | None) -> None:
        if not self.gestures or not self.motion_ready() or mode == self._gesture_mode:
            return
        self._gesture_mode = mode
        try:
            self.robot.gesture(mode)   # never blocks
        except Exception:
            log.exception("live chat: gesture %s failed", mode)
