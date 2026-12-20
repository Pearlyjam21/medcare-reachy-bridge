"""The wake call's robot half (robot app 0.18.6; MedAiCarePlus services/wake.py, api_device.wake_call): 小慈 answers
its name while it is idle, with nobody in the camera's view.

While no task, chat or family call runs, the speech listener (voice.DoneListener) is the microphone's one reader and
until 0.18.6 threw every chunk away. Now, while the server's heartbeat answer allows it (WakeCall), it hands each
chunk (16 kHz mono) to the idle ear (WakeEar), which runs on a thread of its own, never on the listener's:

- the spotter: sherpa-onnx's keyword spotter with exactly the server's keywords and settings (side_talk.KEYWORDS,
  KWS_THRESHOLD; the same model files, checked against the same SHA-256 when they load: `load_spotter`). It hears
  小慈 (in all four tones of cí from 0.18.8, every one answered as 小慈), 日希 and Reachy; "Reachy Mini" is caught by
  its Reachy start, and no keyword label holds a space (a label with one fails to load and would turn every name off);
- the gate: silero VAD (voice.make_vad, the listener's own settings) decides when the spotter decodes: from
  SPOT_LEAD_SECONDS before the voice detector's start of the speech (from a ring buffer of the last RING_SECONDS) to
  SPOT_TAIL_SECONDS after its end, so it costs CPU only while someone speaks (a TV keeps it busy). Without the voice
  detector the spotter decodes everything;
- the utterance: on a hit, the audio from at least PRE_HIT_SECONDS before it (back to SPEECH_LEAD_SECONDS before the
  turn's start, at most PRE_HIT_MAX_SECONDS) until END_PAUSE_SECONDS without detected speech, capped at
  MAX_UPLOAD_SECONDS from the capture start, goes to WakeCall as PCM16. Ungated: POST_HIT_SECONDS after the hit.

Nothing leaves the robot before a hit: WakeCall posts that one utterance to the home server's POST /api/device/wake
(never /api/device/stt, which goes to OpenAI), with retries under the same request id; the server confirms the name
with SenseVoice and queues a check-in task flagged wake, which the task poll leases within about 1 s. Before that
answer nothing moves, sounds or perks up: the task arriving is the confirmation (bridge/session.py does the rest).

What arms it is WakeCall's alone (`arming`): the last heartbeat answer said wake_call true (missing means false, as
does stop_all), with microphone consent and the microphone switch not muted (heartbeat_allows), at most
WAKE_FRESH_SECONDS old; the robot idle (the runner's slot empty, the listener not suspended, the bridge not stopping);
and no refusal of the server in force (404, 403, 409 wake_off or mic_muted until a heartbeat says wake_call true
again; 429 until Retry-After). Disarming stops the feeding at once and the ear forgets its streams and buffers.

Logged ([WAKE], INFO): armed and disarmed with the reason, on change only; each hit (the label, where it fell in the
utterance, the seconds uploaded); each answer (status, outcome, seconds); and every COST_LOG_SECONDS while armed what
the spotter and its voice detector cost in CPU and how many chunks the full queue dropped. Never audio or words.
"""

import asyncio
import hashlib
import logging
import re
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medcare_reachy.bridge import audio_format
from medcare_reachy.bridge.background_tasks import track_task

log = logging.getLogger(__name__)

FEATURE = "wake_call"             # announced in the heartbeat only while the spotter is usable
RATE = 16000
# The server's spotter (MedAiCarePlus app/services/side_talk.py KEYWORDS, KWS_THRESHOLD, KWS_SCORE and its
# KeywordSpotter call): a test keeps them equal. Never a "Reachy Mini" keyword, never a label with a space. 小慈 in all
# four tones of cí from robot app 0.18.8 (the user's decision of 17 Nov 2026), each line with the one label 小慈: on the
# user's own voice the spotter caught 9 of 10 real calls with them, 5 of 10 with cí alone (her cí is heard as other
# tones); threshold and score unchanged (the server's calibration of 17 Nov 2026; never 'x iǎo ch í', which doubled the
# false hits on sound-alikes and gained nothing on her voice). The explicit chī / sì expansion below was requested
# on 21 Nov 2026 and is not covered by that earlier calibration.
# 0.18.9: explicitly spot the user's 小吃 (chī) and 小四 (sì) variants too;
# SenseVoice on the home server still confirms every hit before a wake task is queued.
KEYWORDS = "x iǎo c í @小慈\nx iǎo c ì @小慈\nx iǎo c ǐ @小慈\nx iǎo c ī @小慈\nx iǎo ch ī @小慈\nx iǎo s ì @小慈\nr ì x ī @日希\nR IY1 CH IY0 @Reachy\n"
# The labels a hit can carry, each once (the four 小慈 lines share theirs): what the spotter answers and the upload names
LABELS = tuple(dict.fromkeys(line.split("@", 1)[1] for line in KEYWORDS.splitlines() if "@" in line))
KWS_THRESHOLD = 0.15
KWS_SCORE = 1.0
MAX_ACTIVE_PATHS = 4
NUM_TRAILING_BLANKS = 1
NUM_THREADS = 1
PROVIDER = "cpu"
# The model files, next to the listener's silero_vad.onnx (voice.STT_DIR), as tools/deploy_to_robot.py installs them
# (the release's files renamed as the server's models/attention/SOURCE.md says), pinned as the server pins them
# (side_talk.MODEL_SHA256 "kws/..."): a file that does not match turns the wake call off.
KWS_DIR = Path.home() / ".medcare_reachy" / "models" / "stt" / "kws"
MODEL_SHA256 = {
    "encoder.int8.onnx": "408bbd740838c42d5bf6d1c5b80b3c88b616c7860b92d980328b5b068c76ae48",
    "decoder.onnx": "63a22dd60f40fff082ac3e09afa507f6787da36df76ded2fbe145fa233e22c21",
    "joiner.int8.onnx": "190d4067b4cc20b72a42a1916e69d92052000fb7051a427ebb1bc72a69207dc1",
    "tokens.txt": "2d3f32311f9b692b964da3c90e830258d3e78e013cb0c992dbfb15cd5a1a71b0",
}
MIN_SHERPA_ONNX = (1, 12)         # pyproject's floor: 0.18.4's listener needs the voice detector's flush()

# The utterance (MedAiCarePlus wake.MIN_SECONDS / MAX_SECONDS: 9,600 to 480,000 bytes of PCM16, an even count)
PRE_HIT_SECONDS = 1.0             # at least this much audio before the hit ...
SPEECH_LEAD_SECONDS = 0.3         # ... and back to this long before the voice detector's start of the speech,
PRE_HIT_MAX_SECONDS = 6.0         # ... but never more than this before the hit
POST_HIT_SECONDS = 1.5            # ungated only: no voice detector to tell when the turn ends
END_PAUSE_SECONDS = 1.5           # decided locally: the ear must keep the turn before contacting the server
MIN_UPLOAD_SECONDS = 0.3
MAX_UPLOAD_SECONDS = 15.0
MIN_UPLOAD_BYTES = int(MIN_UPLOAD_SECONDS * RATE) * 2
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_SECONDS * RATE) * 2
# The gate: the spotter decodes from SPOT_LEAD_SECONDS before the voice detector's start of the speech (it says so
# only after voice.MIN_SPEECH_SECONDS of it) to SPOT_TAIL_SECONDS after its end (itself voice.MIN_SILENCE_SECONDS after
# the last sound): the spotter reports a keyword only on the frames after it.
SPOT_LEAD_SECONDS = 0.5
# Keep the pre-hit history, a full capture and the spotter lead while decoding catches up.
RING_SECONDS = PRE_HIT_MAX_SECONDS + MAX_UPLOAD_SECONDS + SPOT_LEAD_SECONDS
SPOT_TAIL_SECONDS = 0.5
SPOT_PIECE_SAMPLES = 1600         # the spotter is fed at most 0.1 s at a time: a hit's place is known to 0.1 s
VAD_WINDOW = 512                  # silero's window at 16 kHz (voice.VAD_WINDOW)
VAD_MIN_SPEECH_SECONDS = 0.25     # the voice detector says speech only after this much of it (voice.MIN_SPEECH_SECONDS)
QUEUE_SECONDS = 2.0               # audio waiting for the ear's thread at most; more pushes the oldest chunk out

# WakeCall
WAKE_FRESH_SECONDS = 30.0         # a heartbeat answer older than this arms nothing (a beat every 10 s)
POST_GAP_SECONDS = 3.0            # after an answer (or a failure), hits are ignored this long
WAKE_RETRIES = 2                  # a timeout, no connection or a 5xx: tried again this often, same request id
RETRY_PAUSE_SECONDS = 1.0
RETRY_AFTER_DEFAULT = 30.0        # a 429 without a readable Retry-After (the server's WAKE_MIN_GAP_SECONDS)
COST_LOG_SECONDS = 600.0          # while armed, one line on the spotter's CPU this often,
COST_LOG_MIN_SECONDS = 60.0       # ... and at a disarm, for a window at least this long
LANGUAGES = ("zh-TW", "en")


def parse_version(text) -> tuple[int, ...] | None:
    """A version string's leading numbers ("1.12.0" -> (1, 12, 0), "2.0.1.dev3" -> (2, 0, 1)); None without any."""
    match = re.match(r"\s*v?(\d+(?:\.\d+)*)", str(text or ""))
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


def version_ok(text, minimum: tuple[int, ...] = MIN_SHERPA_ONNX) -> bool:
    version = parse_version(text)
    return version is not None and version[:len(minimum)] >= minimum


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_problems(folder: Path, digest=file_sha256, expected: dict[str, str] = MODEL_SHA256) -> list[str]:
    """What is wrong with the model files in `folder` (missing, or not the pinned file: `expected`, the spotter's or
    stt.py's); [] when nothing."""
    problems = []
    for name, pin in expected.items():
        path = Path(folder) / name
        try:
            if not path.is_file():
                problems.append(f"no {name}")
            elif digest(path) != pin:
                problems.append(f"{name} is not the pinned file (SHA-256)")
        except OSError as error:
            problems.append(f"{name} could not be read ({type(error).__name__})")
    return problems


def _import_sherpa():
    import sherpa_onnx   # lazy: not in the laptop's test environment; on the robot since the silero voice detector

    return sherpa_onnx


class Spotter:
    """sherpa-onnx's KeywordSpotter with the server's keywords. `stream()` starts a fresh stream; `accept()` feeds one
    and decodes what is ready, answering the labels heard (the stream is reset after each, as the server does)."""

    def __init__(self, kws, version: str | None = None):
        self.kws, self.version = kws, version

    def stream(self):
        return self.kws.create_stream()

    def accept(self, stream, samples: np.ndarray) -> list[str]:
        stream.accept_waveform(RATE, samples)
        words = []
        while self.kws.is_ready(stream):
            self.kws.decode_stream(stream)
            word = self.kws.get_result(stream)
            if word:
                self.kws.reset_stream(stream)
                words.append(str(word).strip())
        return words


def load_spotter(folder: Path = KWS_DIR, *, importer=_import_sherpa, digest=file_sha256,
                 keywords_dir: Path | None = None) -> tuple[Spotter | None, str | None]:
    """(the spotter, None), or (None, why the wake call is off): sherpa-onnx missing or older than MIN_SHERPA_ONNX, a
    model file missing or not the pinned one (checked before anything loads), or the spotter failing to load. Never
    raises: the app runs on without the wake call."""
    try:
        sherpa = importer()
    except Exception as error:
        return None, f"sherpa-onnx cannot be imported ({type(error).__name__})"
    version = getattr(sherpa, "__version__", None)
    if not version_ok(version):
        return None, (f"sherpa-onnx {version or '(unknown version)'} is older than "
                      f"{'.'.join(map(str, MIN_SHERPA_ONNX))}")
    problems = model_problems(folder, digest)
    if problems:
        return None, f"the spotter's model files in {folder}: {'; '.join(problems)}"
    try:
        # The spotter reads its keywords from a file, once, while it is built: a file of this process's own (never a
        # fixed name in the shared /tmp, which another account's file would block), removed right after
        handle, name = tempfile.mkstemp(prefix="medcare_wake_keywords_", suffix=".txt", dir=keywords_dir)
        keywords = Path(name)
        try:
            with open(handle, "w", encoding="utf-8", newline="\n") as out:
                out.write(KEYWORDS)
            kws = sherpa.KeywordSpotter(
                tokens=str(Path(folder) / "tokens.txt"), encoder=str(Path(folder) / "encoder.int8.onnx"),
                decoder=str(Path(folder) / "decoder.onnx"), joiner=str(Path(folder) / "joiner.int8.onnx"),
                num_threads=NUM_THREADS, keywords_file=str(keywords), keywords_score=KWS_SCORE,
                keywords_threshold=KWS_THRESHOLD, max_active_paths=MAX_ACTIVE_PATHS,
                num_trailing_blanks=NUM_TRAILING_BLANKS, provider=PROVIDER)
        finally:
            keywords.unlink(missing_ok=True)
    except Exception as error:
        return None, f"the spotter did not load ({type(error).__name__}: {str(error)[:120]})"
    return Spotter(kws, str(version)), None


def to_pcm16(samples) -> bytes:
    """Float samples in [-1, 1] as PCM16 little-endian bytes (audio_format.to_pcm16's rule)."""
    return audio_format.to_pcm16(samples)


def bounded(pcm: bytes) -> bytes:
    """The upload within the server's bounds: padded with silence at its end to MIN_UPLOAD_BYTES, cut to the first
    MAX_UPLOAD_BYTES, always an even number of bytes."""
    pcm = bytes(pcm[:len(pcm) - len(pcm) % 2])
    if len(pcm) < MIN_UPLOAD_BYTES:
        pcm += bytes(MIN_UPLOAD_BYTES - len(pcm))
    return pcm[:MAX_UPLOAD_BYTES]


@dataclass
class Utterance:
    """What a hit sends: the PCM16 audio, the spotter's label, where the hit fell in it (ms) and its length (s)."""
    pcm: bytes
    label: str
    hit_ms: int
    seconds: float


TOUCH = Utterance(b"", "touch", 0, 0.0)   # a pat on the head instead of the name: no audio (WakeCall.touched)


class Ring:
    """The last `seconds` of audio, addressed by absolute sample index (counted from the ear's last reset): a circular
    buffer, so a chunk costs a copy of itself, never of the whole ring (50 chunks a second on the Pi)."""

    def __init__(self, seconds: float = RING_SECONDS):
        self.capacity = int(seconds * RATE)
        self._data = np.zeros(self.capacity, dtype=np.float32)
        self.end = 0   # absolute index after the newest sample

    @property
    def start(self) -> int:
        return max(0, self.end - self.capacity)

    def add(self, samples: np.ndarray) -> None:
        count, capacity = len(samples), self.capacity
        if not count:
            return
        if count >= capacity:   # only its last `capacity` samples stay; the first of them lands at (end + count) % cap
            tail, self.end = samples[-capacity:], self.end + count
            at = self.end % capacity
            self._data[at:] = tail[:capacity - at]
            self._data[:at] = tail[capacity - at:]
            return
        at = self.end % capacity
        first = min(count, capacity - at)
        self._data[at:at + first] = samples[:first]
        self._data[:count - first] = samples[first:]
        self.end += count

    def slice(self, start: int, end: int) -> np.ndarray:
        """A copy of the samples [start, end) still held."""
        start, end = max(start, self.start), min(end, self.end)
        count = end - start
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        first = start % self.capacity
        if first + count <= self.capacity:
            return self._data[first:first + count].copy()
        return np.concatenate([self._data[first:], self._data[:count - (self.capacity - first)]])


class WakeEar:
    """The idle name spotter (module docstring), fed by the listener's thread (`feed`, only while `wants_audio`) and
    run on a thread of its own (`start`): a bounded queue in between, whose oldest chunk goes when more than
    QUEUE_SECONDS wait (`dropped`), so the listener never waits for the spotter. `arm(until)` / `disarm()` come from
    WakeCall on the bridge's loop: disarmed, nothing is fed, and the next chunk after arming starts afresh (streams,
    voice detector, ring and a half-taken utterance forgotten). `process` holds the logic, for tests to call directly.

    `vad_factory()` builds the gate's voice detector (voice.make_vad); None, or one that fails to build, decodes
    everything. `on_utterance(Utterance)` is called on this thread when an utterance is complete; `hits_allowed()`
    says whether a hit may start one (WakeCall: no post in flight, not within POST_GAP_SECONDS of the last answer)."""

    def __init__(self, spotter: Spotter, *, vad_factory=None, on_utterance=None, hits_allowed=None,
                 clock=time.monotonic, cpu_clock=time.thread_time):
        self.spotter = spotter
        self._vad_factory = vad_factory
        self.on_utterance = on_utterance
        self.hits_allowed = hits_allowed
        self.clock, self.cpu_clock = clock, cpu_clock
        self._lock = threading.Lock()
        self._wakeup = threading.Condition(self._lock)
        self._queue: deque = deque()
        self._queued = 0                 # samples waiting
        self._armed = False
        self._until = float("-inf")      # armed only until then (WakeCall: the heartbeat answer's freshness)
        self._generation = 0             # bumped by every disarm: chunks of an older one are dropped
        self._processed = -1             # the generation the worker's state belongs to
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._vad = None
        self._vad_failed = False
        self.gated = vad_factory is not None   # the spotter decodes only around speech (False: it decodes everything)
        # What it cost (read by WakeCall's cost line; written on the ear's thread only)
        self.dropped = 0                 # chunks the full queue pushed out
        self.audio_seconds = 0.0         # audio processed
        self.spotted_seconds = 0.0       # audio the spotter decoded
        self.decode_cpu = 0.0            # CPU seconds in the spotter (this thread's time)
        self.vad_cpu = 0.0               # CPU seconds in the voice detector
        self.hits = 0                    # hits that started an utterance
        self.ignored = 0                 # hits while an answer was awaited or its gap ran
        self.failures = 0                # chunks the spotter or its voice detector failed on (each starts afresh)
        self._reset()

    # ── the listener's thread ────────────────────────────────────────────
    def wants_audio(self) -> bool:
        with self._lock:
            return self._armed and self.clock() < self._until

    def feed(self, samples) -> None:
        """One microphone chunk (float32 mono at 16 kHz): queued for the ear's thread, never waited for."""
        samples = np.asarray(samples, dtype=np.float32)
        if not len(samples):
            return
        with self._lock:
            if not self._armed:
                return
            self._queue.append((samples, self._generation))
            self._queued += len(samples)
            while self._queued > QUEUE_SECONDS * RATE and len(self._queue) > 1:
                old, _ = self._queue.popleft()
                self._queued -= len(old)
                self.dropped += 1
            self._wakeup.notify()

    # ── WakeCall (the bridge's loop) ─────────────────────────────────────
    def arm(self, until: float) -> None:
        with self._lock:
            if not (self._armed and self.clock() < self._until):
                # Not listening until now (disarmed, or its answer lapsed with no disarm between): the next chunk
                # starts afresh, never continuing a stream, ring or half-taken utterance across the gap
                self._generation += 1
                self._queue.clear()
                self._queued = 0
            self._armed, self._until = True, until

    def disarm(self) -> None:
        with self._lock:
            if self._armed:
                self._generation += 1
            self._armed, self._until = False, float("-inf")
            self._queue.clear()
            self._queued = 0

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="medcare-wake", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.disarm()
        self._stop.set()
        with self._lock:
            self._wakeup.notify_all()
        if self._thread is not None:
            self._thread.join(5)
            self._thread = None

    # ── the ear's thread ─────────────────────────────────────────────────
    def _run(self) -> None:
        from medcare_reachy.bridge.voice import lower_thread_priority

        lower_thread_priority()   # as the listener: when the Pi is busy, the camera stream goes first
        logged = float("-inf")
        while not self._stop.is_set():
            with self._lock:
                self._wakeup.wait_for(lambda: self._queue or self._stop.is_set(), 0.5)
            try:
                self.run_pending()
            except Exception:   # never the listener's or the app's end: this utterance is lost, the next is heard
                self.failures += 1
                if self.clock() - logged >= COST_LOG_SECONDS:   # one traceback per 10 minutes, however often
                    logged = self.clock()
                    log.exception("[WAKE] the name spotter failed (%d time(s) so far); it starts afresh",
                                  self.failures)
                with self._lock:
                    self._processed = -1

    def run_pending(self) -> int:
        """Process every chunk waiting (the worker's loop; tests call it directly): how many."""
        count = 0
        while True:
            with self._lock:
                if not self._queue:
                    return count
                samples, generation = self._queue.popleft()
                self._queued -= len(samples)
                current = self._generation
            if generation != current:
                continue   # fed before a disarm
            if generation != self._processed:
                self._processed = generation
                self._reset()
            self.process(samples)
            count += 1

    def _reset(self) -> None:
        """A fresh start: no stream, no voice detector state, an empty ring, no utterance being taken."""
        self._ring = Ring()
        self._stream = None              # the spotter's stream while it decodes
        self._spot_until: float | None = None   # gated: the spotter stops once the ring passes this index (no speech)
        self._kws_end = 0                # index after the last sample the spotter got
        self._pending = np.zeros(0, dtype=np.float32)   # the voice detector's next window, not full yet
        self._vad_end = 0                # index after the last sample the voice detector got
        self._speech = False             # the voice detector hears speech
        self._speech_start: int | None = None   # where the current (or last) speech began
        self._turn_start: int | None = None     # short detector pauses do not start a new turn
        self._speech_end: int | None = None     # end of the last window with detected speech
        self._turn_end: int | None = None       # fixed once END_PAUSE_SECONDS has elapsed
        self._capture: dict | None = None       # the utterance being taken after a hit
        if self._vad is not None:
            try:
                self._vad.reset()
            except Exception:
                self._vad = None   # built again at the next chunk
        if not self.gated:
            self._stream = self.spotter.stream()

    def _voice_detector(self):
        if self._vad is None and self.gated and not self._vad_failed:
            try:
                self._vad = self._vad_factory()
            except Exception as error:
                self._vad_failed, self.gated = True, False
                log.warning("[WAKE] the voice detector did not load (%s): the spotter decodes all the audio",
                            type(error).__name__)
                self._stream = self.spotter.stream()
        return self._vad

    def process(self, samples) -> None:
        """One chunk: into the ring, through the voice detector (gated), into the spotter while it decodes, and the
        utterance after a hit finished when its end has come."""
        samples = np.asarray(samples, dtype=np.float32)
        if not len(samples):
            return
        self._ring.add(samples)
        self.audio_seconds += len(samples) / RATE
        vad = self._voice_detector() if self.gated else None
        if vad is not None:
            onset = self._gate(vad, samples)
            if self._stream is None and (onset or self._speech):
                self._stream = self.spotter.stream()   # decode from a little before the speech began
                start = (self._speech_start if self._speech_start is not None else self._ring.end)
                self._kws_end = max(self._ring.start, start - int(SPOT_LEAD_SECONDS * RATE))
            if self._speech:
                self._spot_until = None
            elif self._stream is not None and self._spot_until is None:
                self._spot_until = self._vad_end + int(SPOT_TAIL_SECONDS * RATE)
        if self._stream is not None:
            self._spot_to(self._ring.end)
            if vad is not None and self._spot_until is not None and self._ring.end >= self._spot_until:
                self._stream, self._spot_until = None, None   # the speech is over: the spotter rests
        self._finish_capture()

    def _gate(self, vad, samples: np.ndarray) -> bool:
        """The voice detector on this chunk; True when speech began in it."""
        began = False
        started = self.cpu_clock()
        data = np.concatenate([self._pending, samples])
        whole = len(data) // VAD_WINDOW * VAD_WINDOW
        for index in range(0, whole, VAD_WINDOW):
            vad.accept_waveform(data[index:index + VAD_WINDOW])
            self._vad_end += VAD_WINDOW
            speech = bool(vad.is_speech_detected())
            if self._speech_end is not None and self._turn_end is None and not self._speech:
                end = self._speech_end + int(END_PAUSE_SECONDS * RATE)
                if (self._vad_end - VAD_WINDOW if speech else self._vad_end) >= end:
                    self._turn_end = end
                    if self._capture is not None:
                        self._capture["end_by"] = min(self._capture["end_by"], end)
            if speech and not self._speech:
                began = True
                self._speech_start = self._vad_end - int(VAD_MIN_SPEECH_SECONDS * RATE)
                if self._turn_start is None or self._turn_end is not None:
                    self._turn_start = self._speech_start
                    self._turn_end = None
            if speech:
                self._speech_end = self._vad_end
            self._speech = speech
            while not vad.empty():   # its segments are not needed: dropped, or they would pile up
                vad.pop()
        self._pending = data[whole:]
        self.vad_cpu += self.cpu_clock() - started
        return began

    def _spot_to(self, end: int) -> None:
        """Feed the spotter the ring's audio it has not had, in SPOT_PIECE_SAMPLES pieces."""
        while self._kws_end < end and self._stream is not None:
            stop = min(end, self._kws_end + SPOT_PIECE_SAMPLES)
            piece = self._ring.slice(self._kws_end, stop)
            started = self.cpu_clock()
            words = self.spotter.accept(self._stream, piece) if len(piece) else []
            self.decode_cpu += self.cpu_clock() - started
            self.spotted_seconds += len(piece) / RATE
            self._kws_end = stop
            for word in words:
                self._hit(word, stop)

    def _hit(self, word: str, index: int) -> None:
        if self._capture is not None:
            return   # an utterance is being taken: its own hit counts
        allowed = self.hits_allowed
        if allowed is not None and not allowed():
            self.ignored += 1
            log.debug("[WAKE] a hit while an answer is awaited or just came: ignored")
            return
        first = index - int(PRE_HIT_SECONDS * RATE)
        if self._turn_start is not None:
            first = min(first, self._turn_start - int(SPEECH_LEAD_SECONDS * RATE))
        first = max(first, index - int(PRE_HIT_MAX_SECONDS * RATE), self._ring.start)
        self.hits += 1
        end = first + int(MAX_UPLOAD_SECONDS * RATE)
        if not self.gated:
            end = min(end, index + int(POST_HIT_SECONDS * RATE))
        elif self._turn_end is not None:
            end = min(end, self._turn_end)
        self._capture = {"label": word, "hit": index, "start": first, "end_by": end}

    def _finish_capture(self) -> None:
        capture = self._capture
        if capture is None:
            return
        end = self._ring.end
        if end < capture["end_by"]:
            return
        end = min(end, capture["end_by"])
        self._capture = None
        pcm = bounded(to_pcm16(self._ring.slice(capture["start"], end)))
        utterance = Utterance(pcm=pcm, label=capture["label"],
                              hit_ms=int(round((capture["hit"] - capture["start"]) * 1000 / RATE)),
                              seconds=round(len(pcm) / 2 / RATE, 2))
        if self.on_utterance is not None:
            self.on_utterance(utterance)

    def cost(self) -> dict:
        """What it cost so far (WakeCall's cost line)."""
        return {"audio_s": self.audio_seconds, "spotted_s": self.spotted_seconds, "decode_cpu_s": self.decode_cpu,
                "vad_cpu_s": self.vad_cpu, "dropped": self.dropped, "hits": self.hits, "ignored": self.ignored}


# ── the server's heartbeat answer and WakeCall's arming ──────────────────
def heartbeat_allows(answer) -> tuple[bool, str]:
    """Whether a heartbeat answer lets the robot listen for its name while idle, and why (for the log): wake_call true
    (missing means false: an older server, or a robot that did not announce the feature), not stop_all, the
    microphone consent current and the microphone switch not muted (mic_muted false, not merely missing)."""
    if not isinstance(answer, dict):
        return False, "no heartbeat answer"
    if answer.get("stop_all"):
        return False, "the server answered stop_all"
    if "wake_call" not in answer:
        return False, "the server's answer has no wake_call"
    if answer.get("wake_call") is not True:
        return False, "the server says wake_call false"
    if answer.get("microphone") is not True:
        return False, "no current microphone consent"
    if answer.get("mic_muted") is not False:
        return False, "the microphone switch is off (mic_muted)"
    return True, "the server says wake_call true"


def arming(*, usable: bool, allowed: bool, why: str, answer_at: float | None, now: float, busy: str | None,
           blocked_until: float) -> tuple[bool, str]:
    """Whether the ear listens now, and why not (WakeCall.sync): usable, allowed by a fresh heartbeat answer (less than
    WAKE_FRESH_SECONDS old, as the ear's own deadline), the robot idle (`busy` None) and no Retry-After in force."""
    if not usable:
        return False, "the spotter is not usable"
    if busy is not None:
        return False, busy
    if answer_at is None:
        return False, "no heartbeat answer yet"
    if now - answer_at >= WAKE_FRESH_SECONDS:
        return False, f"no heartbeat answer for {WAKE_FRESH_SECONDS:.0f} s"
    if not allowed:
        return False, why
    if now < blocked_until:
        return False, "rate limited until the server's Retry-After has passed"   # the same at every beat: logged once
    return True, why


@dataclass
class WakeAnswer:
    """The server's answer to POST /api/device/wake as AppClient.wake gives it (it never raises): `status` None when
    no answer came (`detail` then names the failure), the body's `detail` (the refusal code), `retry_after` (seconds,
    a 429's header) and `task_id` (a 200's)."""
    status: int | None
    detail: str | None = None
    retry_after: float | None = None
    task_id: str | None = None


def classify(answer: WakeAnswer) -> tuple[str, str]:
    """(outcome, effect) of a final answer: "woke" (200 with a task id: the task poll leases it), "refused" (404
    wake_unavailable, any 401/403, 409 wake_off or mic_muted: disarmed until a heartbeat says wake_call true), "busy"
    (409 busy: stay asleep), "rate_limited" (429: disarmed until Retry-After), "not_confirmed" (422: a sound-alike,
    no reaction), "robot_bug" (413, 422 audio_too_short / audio_not_pcm16), "check_failed" (503 wake_check_failed,
    after the retries), "server_error" (any other 5xx), "unreachable" (no answer at all), "unexpected"."""
    status, detail = answer.status, answer.detail
    if status is None:
        return "unreachable", "none"
    if status == 200:
        return ("woke", "none") if answer.task_id else ("unexpected", "none")
    if status in (401, 403, 404):
        return "refused", "refused"
    if status == 409:
        if detail in ("wake_off", "mic_muted"):
            return "refused", "refused"
        return "busy", "none"
    if status == 429:
        return "rate_limited", "rate_limited"
    if status == 422 and detail == "not_confirmed":
        return "not_confirmed", "none"
    if status == 413 or status == 422:
        return "robot_bug", "bug"
    if status == 503 and detail == "wake_check_failed":
        return "check_failed", "none"
    if status >= 500:
        return "server_error", "none"
    return "unexpected", "none"


def retryable(answer: WakeAnswer) -> bool:
    """A timeout, no connection or a 5xx (503 wake_check_failed included): the same request id again."""
    return answer.status is None or answer.status >= 500


WAKE_TASK_WAIT_SECONDS = 8.0


class WakeMove:
    """One restore/wake on the runner's blocking path, owned until its worker has finished. Sharing the task
    shares its failure too: a leased visit never retries a failed pre-wake and thereby clears a real motor fault.
    Times use the same monotonic clock as the answer and lease; cancellation of a waiter never cancels the move.
    `after` is the previous slot's sleep, when its ear heard the name while lying down: restore/wake wait for it.
    """

    def __init__(self, robot, run_blocking, clock=time.monotonic, *, answer_at=None, after=None):
        self.clock, self.answer_at = clock, answer_at
        self.started_at = self.finished_at = None
        self.lease_at = self.ready_at = self.ack_at = None
        self.logged = False

        async def move():
            try:
                if after is not None:
                    await asyncio.shield(after)   # the previous slot's sleep owns the motors until it returns
                await run_blocking(robot.restore_media)
                self.started_at = clock()
                await run_blocking(robot.wake)
            finally:
                self.finished_at = clock()
        self.task = asyncio.create_task(move(), name="wake-move")
        self.task.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)

    async def wait(self):
        await asyncio.shield(self.task)

    def timeline(self):
        """One line, including an unavailable stage on an aborted/fallback call; never invent an answer time."""
        if self.logged:
            return
        self.logged = True
        base = self.answer_at if self.answer_at is not None else self.lease_at
        def at(value):
            return "-" if value is None else f"{value - base:.1f}"
        log.info("[WAKE] timeline: answer %s s, wake move %s-%s s, lease %s s, ready %s s, wake_ack %s s",
                 "+0.0" if self.answer_at is not None else "-", at(self.started_at), at(self.finished_at),
                 at(self.lease_at), at(self.ready_at), at(self.ack_at))


class PreWake:
    """A confirmed answer lends one wake to the next task, of any kind. At eight seconds ownership passes to
    the expiry task, which drains the move then sleeps normally. A lease arriving during that sleep waits for it
    and wakes afresh; it must never race sleep or reuse a pose that is already being put to bed.
    """

    def __init__(self, robot, run_blocking, clock=time.monotonic, sleep=asyncio.sleep, listener=None):
        self.robot, self.run_blocking, self.clock, self.sleep = robot, run_blocking, clock, sleep
        self.listener = listener
        self.current = self.expiry = None

    def start(self, *, after=None):
        if self.current is not None or (self.expiry is not None and not self.expiry.done()):
            return
        move = self.current = WakeMove(self.robot, self.run_blocking, self.clock, answer_at=self.clock(), after=after)
        self.expiry = asyncio.create_task(self._expire(move), name="wake-task-wait")

    async def _expire(self, move):
        await self.sleep(WAKE_TASK_WAIT_SECONDS)
        if self.current is not move:
            return
        self.current = None
        await self._rest(move)

    async def _rest(self, move):
        try:
            await move.wait()
        except Exception:
            log.exception("[WAKE] pre-wake failed")
        discard = getattr(self.listener, "take_wake_audio", None)
        if callable(discard):
            discard()
        try:
            await self.run_blocking(self.robot.sleep)
        except Exception:
            log.exception("[WAKE] pre-wake sleep failed")
        log.info("[WAKE] no task within %.1f s after pre-wake; normal sleep requested", WAKE_TASK_WAIT_SECONDS)

    async def take(self):
        move = self.current
        if move is not None and self.clock() - move.answer_at < WAKE_TASK_WAIT_SECONDS:
            self.current = None
            self.expiry.cancel()
            self.expiry = None   # no await during ownership transfer: cancellation cannot orphan the move
            move.lease_at = self.clock()
            return move
        if self.expiry is not None:
            await asyncio.shield(self.expiry)
        return None

    async def close(self):
        move, self.current = self.current, None
        if move is not None:
            self.expiry.cancel()
            await asyncio.gather(self.expiry, return_exceptions=True)
            await self._rest(move)
        elif self.expiry is not None:
            await asyncio.shield(self.expiry)


class WakeCall:
    """The runner's side of the wake call (module docstring): what the heartbeat says (`heartbeat`), whether the ear
    listens (`sync`, at every heartbeat and whenever a task, chat or call starts or ends), and the post of a heard
    utterance (`utterance` from the ear's thread, `post` on the bridge's loop). `listener` is the speech listener
    (voice.DoneListener: the one microphone reader; the wake call is usable only while it runs). `new_id` makes a
    request id (uuid4)."""

    def __init__(self, ear: WakeEar | None, app, *, language: str = "zh-TW", listener=None, clock=time.monotonic,
                 sleep=asyncio.sleep, new_id=lambda: str(uuid.uuid4())):
        self.ear, self.app, self.listener = ear, app, listener
        self.on_woke = None   # runner: start one shared pre-wake on this event loop
        self.language = language if language in LANGUAGES else "zh-TW"
        self.clock, self._sleep, self._new_id = clock, sleep, new_id
        self._allowed, self._why = False, "no heartbeat answer yet"
        self._answer_at: float | None = None
        self._blocked_until = float("-inf")   # 429: nothing before then
        self._busy: str | None = None         # the runner's last word on whether the robot is idle
        self.posting = False                  # an utterance is being posted (set on the ear's thread at once)
        self._gap_until = float("-inf")       # hits ignored until then
        self.armed = False
        self.reason: str | None = None        # why it is (not) armed, as last logged
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: set = set()
        self._cost_from: float | None = None   # when the current cost window began (while armed)
        self._cost_base: dict | None = None
        self.answers: list[str] = []          # the outcome of each post, for the status page and tests
        if ear is not None:
            ear.on_utterance = self.utterance
            ear.hits_allowed = self.hits_allowed

    @property
    def usable(self) -> bool:
        return self.ear is not None and (self.listener is None or bool(getattr(self.listener, "available", False)))

    def features(self) -> list[str]:
        """The heartbeat's features this adds: "wake_call" only while the spotter is usable."""
        return [FEATURE] if self.usable else []

    def heartbeat(self, answer) -> None:
        """A heartbeat answer (the runner's stop_all stand-in for a refused key included): wake_call, read from every
        answer, idle or not."""
        self._allowed, self._why = heartbeat_allows(answer)
        self._answer_at = self.clock()

    def status(self) -> dict:
        return {"usable": self.usable, "armed": self.armed, "reason": self.reason,
                "last_answer": self.answers[-1] if self.answers else None}

    def sync(self, busy: str | None) -> bool:
        """Arm or disarm the ear for the robot's state now (`busy`: why it is not idle, or None); one [WAKE] line when
        that changes. True when armed."""
        self._busy = busy
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        now = self.clock()
        armed, reason = arming(usable=self.usable, allowed=self._allowed, why=self._why, answer_at=self._answer_at,
                               now=now, busy=busy, blocked_until=self._blocked_until)
        if self.ear is not None:
            if armed:
                self.ear.arm(self._answer_at + WAKE_FRESH_SECONDS)
            else:
                self.ear.disarm()
        if (armed, reason) != (self.armed, self.reason):
            if armed and not self.armed:
                log.info("[WAKE] armed: listening for 小慈 / 日希 / Reachy while idle (%s)", reason)
                self._cost_from, self._cost_base = now, self.ear.cost() if self.ear is not None else None
            elif not armed:
                log.info("[WAKE] disarmed: %s", reason)
                if self.armed and self._cost_from is not None and now - self._cost_from >= COST_LOG_MIN_SECONDS:
                    self._log_cost(now)   # the window's cost so far: armed windows may be shorter than 10 minutes
                self._cost_from = None
            self.armed, self.reason = armed, reason
        elif armed and self._cost_from is not None and now - self._cost_from >= COST_LOG_SECONDS:
            self._log_cost(now)
            self._cost_from, self._cost_base = now, self.ear.cost()
        return armed

    def _log_cost(self, now: float) -> None:
        """The spotter's cost since the window began: its decode and the voice detector's CPU, the audio decoded, the
        chunks the full queue dropped."""
        if self.ear is None or self._cost_from is None or self._cost_base is None:
            return
        cost, base = self.ear.cost(), self._cost_base
        span = max(now - self._cost_from, 1e-6)
        decode = cost["decode_cpu_s"] - base["decode_cpu_s"]
        log.info("[WAKE] spotter cost over %.0f s armed: decode %.1f s CPU (%.1f %% of one core) on %.0f s of %.0f s "
                 "of audio decoded, voice detector %.1f s CPU, %d chunk(s) dropped, %d hit(s), %d ignored",
                 span, decode, 100.0 * decode / span, cost["spotted_s"] - base["spotted_s"],
                 cost["audio_s"] - base["audio_s"], cost["vad_cpu_s"] - base["vad_cpu_s"],
                 cost["dropped"] - base["dropped"], cost["hits"] - base["hits"], cost["ignored"] - base["ignored"])

    def hits_allowed(self) -> bool:
        """The ear's question (its thread): no post in flight and not within POST_GAP_SECONDS of the last answer."""
        return not self.posting and self.clock() >= self._gap_until

    def utterance(self, utterance: Utterance) -> None:
        """The ear heard a name (its thread): the post goes from the bridge's loop, never this thread."""
        loop = self._loop
        if loop is None or loop.is_closed():
            log.info("[WAKE] heard %s, but the bridge is not running: nothing sent", utterance.label)
            return
        self.posting = True   # at once: no second hit is taken while the loop schedules the post
        try:
            loop.call_soon_threadsafe(self._start_post, utterance)
        except RuntimeError:   # the loop closed meanwhile (a restart)
            self.posting = False

    def touched(self) -> bool:
        """A pat on the head while idle, from a body with touch sensors (the Kebbi host, D:/medcare-kebbi): the same
        wake as the name, under the same consents, switches and limits, with no audio to check. From any thread.
        False, and nothing is sent, while the wake call is not armed or a post is under way."""
        if not self.armed or not self.hits_allowed():
            return False
        self.utterance(TOUCH)
        return True

    def _start_post(self, utterance: Utterance) -> None:
        if not self.armed or (self.ear is not None and not self.ear.wants_audio()):
            # Disarmed (or its answer lapsed) while the ear finished the utterance: on this loop, as every disarm,
            # so no audio leaves the robot after a mute, a task or a call began
            self.posting = False
            log.info("[WAKE] heard %s, but listening stopped meanwhile (%s): nothing sent", utterance.label,
                     self.reason if not self.armed else "its heartbeat answer lapsed")
            return
        task = asyncio.ensure_future(self.post(utterance))
        track_task(task, self._tasks)

    async def post(self, utterance: Utterance) -> str:
        """Post one utterance (retried with the same request id after a timeout, no connection or a 5xx, at most
        WAKE_RETRIES times) and act on the answer (classify). Returns the outcome. Never raises."""
        self.posting = True
        started = self.clock()
        buffer = getattr(self.listener, "begin_wake_audio", None)
        if callable(buffer):
            buffer()   # keep words after the uploaded utterance through the lease and socket setup
        request_id = self._new_id()
        log.info("[WAKE] heard %s %d ms into the utterance; uploading %.1f s", utterance.label, utterance.hit_ms,
                 utterance.seconds)
        answer = WakeAnswer(None, "not sent")
        outcome = "error"
        try:
            for attempt in range(WAKE_RETRIES + 1):
                try:
                    answer = await self.app.wake(utterance.pcm, self.language, utterance.label, request_id)
                except Exception as error:   # AppClient.wake never raises; anything else counts as no answer
                    answer = WakeAnswer(None, type(error).__name__)
                if not retryable(answer) or attempt == WAKE_RETRIES:
                    break
                await self._sleep(RETRY_PAUSE_SECONDS)
            outcome = self._apply(answer, started)
        except asyncio.CancelledError:
            raise
        except Exception:   # never the bridge's end
            log.exception("[WAKE] the wake request failed")
            outcome = "error"
        finally:
            self.posting = False
            self._gap_until = self.clock() + POST_GAP_SECONDS
            if outcome != "woke":
                discard = getattr(self.listener, "take_wake_audio", None)
                if callable(discard):
                    discard()
        self.answers = (self.answers + [outcome])[-20:]
        self.sync(self._busy)
        return outcome

    def _apply(self, answer: WakeAnswer, started: float) -> str:
        outcome, effect = classify(answer)
        seconds = self.clock() - started
        if outcome == "unreachable":
            log.warning("[WAKE] answer: no answer from the server (%s) after %d tries, %.1f s; 小慈 stays asleep",
                        answer.detail or "no connection", WAKE_RETRIES + 1, seconds)
        elif effect == "bug":
            log.warning("[WAKE] answer: %s %s, %.1f s: the robot sent audio the server refuses (a robot bug); 小慈 "
                        "stays asleep", answer.status, answer.detail, seconds)
        else:
            log.info("[WAKE] answer: %s %s, %s, %.1f s", answer.status, answer.detail or "-", outcome, seconds)
        if outcome == "woke" and self.on_woke is not None:
            self.on_woke()
        if effect == "refused":
            self._allowed, self._why = False, f"the server refused the wake call ({answer.status} {answer.detail})"
        elif effect == "rate_limited":
            wait = answer.retry_after if answer.retry_after is not None and answer.retry_after >= 0 \
                else RETRY_AFTER_DEFAULT
            self._blocked_until = self.clock() + wait
            log.info("[WAKE] rate limited: not listening for %.0f s (Retry-After)", wait)
        return outcome

    async def close(self) -> None:
        """The bridge stops: no listening, and a post still under way is given up."""
        if self.ear is not None:
            self.ear.disarm()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.posting = False
