"""Local idle petting experiment, calibrated from the 21 Nov rubbing recording.

Broadband rubbing above the current room floor triggers antennas only. This is
an acoustic heuristic, not a touch sensor. The normal listener owns the mic;
no audio is stored or uploaded here. Task/consent/motor guards are checked again
for every antenna target. Self-motion audio is ignored through a cooldown.
"""
import asyncio
from collections import deque
import logging
import math
import time

import numpy as np

log = logging.getLogger(__name__)
RATE, WINDOW, HOP = 16000, 1024, 512
DURATION, COOLDOWN = 1.5, 3.0
PET_SPEECH_GUARD_SECONDS = 1.0
ECHO_HISTORY_SECONDS = 2
ECHO_SEARCH_STEP = 4
ECHO_MATCH_POWER_MIN = 0.12
ECHO_TAPS = 5
AMPLITUDE = math.radians(10.0)


def antenna_offsets(t):
    if not 0.0 <= t < DURATION:
        return 0.0, 0.0
    envelope = math.sin(math.pi * t / DURATION) ** 2
    wiggle = AMPLITUDE * envelope * math.sin(2 * math.pi * 2.0 * t)
    return -wiggle, wiggle


class RubbingDetector:
    def __init__(self):
        self.pending = np.zeros(0, dtype=np.float32)
        self.window = np.hanning(WINDOW)
        frequencies = np.fft.rfftfreq(WINDOW, 1 / RATE)
        self.high = frequencies > 2000
        self.band = (frequencies > 300) & (frequencies < 7000)
        self.reset()

    def reset(self):
        self.pending = np.zeros(0, dtype=np.float32)
        self.noise = deque(maxlen=48)
        self.hits = deque(maxlen=6)

    def feed(self, samples):
        self.pending = np.concatenate((self.pending, np.asarray(samples, dtype=np.float32).reshape(-1)))
        detected = False
        while len(self.pending) >= WINDOW:
            frame = self.pending[:WINDOW]
            self.pending = self.pending[HOP:]
            rms = float(np.sqrt(np.mean(frame * frame)))
            if len(self.noise) < 24:
                self.noise.append(rms)
                continue
            floor = float(np.quantile(self.noise, 0.35))
            threshold = max(0.0008, floor * 3.0)
            power = np.abs(np.fft.rfft((frame - frame.mean()) * self.window)) ** 2 + 1e-15
            high = float(power[self.high].sum() / power.sum())
            band = power[self.band]
            flat = float(np.exp(np.log(band).mean()) / band.mean())
            contact = threshold < rms < 0.08 and high > 0.18 and flat > 0.12 and np.max(np.abs(frame)) < 0.98
            self.hits.append(bool(contact))
            if not contact:
                self.noise.append(rms)
            if len(self.hits) == 6 and sum(self.hits) >= 3:
                detected = True
                self.hits.clear()
        return detected


class SpeakerEchoFilter:
    """Remove correlated speaker audio from a microphone copy.

    A short, local playback history covers the speaker lead and acoustic delay.
    Shared by petting and negotiated live barge-in, on top of hardware AEC.
    The correlation threshold is provisional for double talk on the real robot.
    """
    def __init__(self):
        self.reference = np.zeros(0, dtype=np.float32)

    def add(self, pcm):
        samples = np.asarray(pcm, dtype=np.float32).reshape(-1) / 32768
        self.reference = np.concatenate((self.reference, samples))[-ECHO_HISTORY_SECONDS * RATE:]

    def clean(self, samples):
        reference = self.reference  # immutable snapshot while playback appends on the event loop
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        size = len(samples)
        if size < 16 or len(reference) < size or float(samples @ samples) < 1e-10:
            return samples
        # Average before downsampling: the lag search is cheap enough for the Pi,
        # and an acoustic delay between sample positions still correlates.
        step = ECHO_SEARCH_STEP
        mic = samples[:size // step * step].reshape(-1, step).mean(axis=1)
        ref = reference[:len(reference) // step * step].reshape(-1, step).mean(axis=1)
        if len(ref) < len(mic):
            return samples
        energy = np.concatenate(([0.0], np.cumsum(ref.astype(np.float64) ** 2)))
        power = energy[len(mic):] - energy[:-len(mic)]
        correlation = np.correlate(ref, mic, mode="valid")
        lag = int(np.argmax(correlation ** 2 / np.maximum(power, 1e-12))) * step
        # Refine at full rate before fitting a small acoustic response. Unrelated
        # rubbing/noise has low correlation and is left untouched.
        best, score = None, 0.0
        mic_energy = float(samples @ samples)
        for start in range(max(0, lag - step), min(lag + step, len(reference) - size) + 1):
            candidate = reference[start:start + size]
            level = float(candidate @ candidate)
            match = float(candidate @ samples) ** 2 / max(level * mic_energy, 1e-12)
            if match > score:
                best, score = candidate, match
        if best is None or score < ECHO_MATCH_POWER_MIN:  # absolute waveform correlation about 0.35
            return samples
        # Five taps account for the speaker/microphone's short colouration instead
        # of assuming that an echo is just a quieter, identical waveform.
        design = np.lib.stride_tricks.sliding_window_view(np.pad(best, (ECHO_TAPS // 2, ECHO_TAPS // 2)), ECHO_TAPS)
        coefficients = np.linalg.lstsq(design, samples, rcond=1e-4)[0]
        return samples - design @ coefficients


class PettingReaction:
    def __init__(self, robot, allowed, *, loop=None, clock=time.monotonic, react=None):
        self.robot, self.allowed, self.clock = robot, allowed, clock
        self.reaction = react
        self.loop = loop or asyncio.get_running_loop()
        self.detector = RubbingDetector()
        self.ignore_until = self.clock() + 2.0
        self.speech_until = float("-inf")
        self.task = None
        self.closed = False

    def feed(self, samples, *, speech=False):
        """The existing listener supplies its VAD result before this heuristic sees the same audio. Fricatives
        can look exactly like rubbing: discard their hit history through one second after speech, without
        changing the room-floor calibration. A queued or running reaction ignores its own motor noise too.
        """
        if speech:
            self.speech_until = self.clock() + PET_SPEECH_GUARD_SECONDS
        if speech or self.clock() < self.speech_until:
            self.detector.pending = np.zeros(0, dtype=np.float32)
            self.detector.hits.clear()
            return
        if self.closed or not self.allowed():
            self.detector.reset()
            return
        if self.clock() < self.ignore_until:
            return
        if self.detector.feed(samples):
            self.ignore_until = float("inf")   # the actual end, including a queued chat overlay, starts cooldown
            self.loop.call_soon_threadsafe(self._start)

    def _start(self):
        if self.clock() < self.speech_until:
            self.ignore_until = max(self.speech_until, self.clock() + COOLDOWN)
            return   # speech may have arrived between the reader's detection and this callback
        if not self.closed and self.allowed() and (self.task is None or self.task.done()):
            self.ignore_until = float("inf")
            self.task = self.loop.create_task(self._react())
        elif self.task is None or self.task.done():
            self.ignore_until = self.clock() + COOLDOWN

    async def _react(self):
        try:
            if self.reaction is None:
                await self._wiggle()
            else:
                ended = self.loop.create_future()
                def finished():
                    def release():
                        if not ended.done():
                            ended.set_result(None)
                    if not self.closed:
                        self.loop.call_soon_threadsafe(release)
                if self.reaction(lambda: not self.closed and self.allowed(), finished=finished):
                    log.info("[PET] chat rubbing detected: happy antennas queued in gesture stream")
                    await ended   # queue acceptance is not the end of the antenna motion
        except Exception:
            log.exception("[PET] antenna reaction stopped")
        finally:
            self.detector.pending = np.zeros(0, dtype=np.float32)
            self.detector.hits.clear()
            self.ignore_until = self.clock() + COOLDOWN

    async def _wiggle(self):
        baseline = self.robot.petting_antennas()
        if baseline is None:
            log.info("[PET] reaction refused before first target")
            return
        log.info("[PET] rubbing detected: happy antennas, head stays still")
        began = self.clock()
        sent, maximum, reason = 0, 0.0, "idle permission ended"
        measured = []
        try:
            while self.allowed() and not self.closed:
                elapsed = self.clock() - began
                right, left = antenna_offsets(elapsed)
                if not self.robot.petting_antennas((baseline[0] + right, baseline[1] + left)):
                    reason = "motor or other motion refused target"
                    return
                sent += 1
                maximum = max(maximum, abs(right))
                actual = self.robot.petting_antennas()
                if actual is not None:
                    measured.append(actual)
                if elapsed >= DURATION:
                    reason = "finished"
                    return
                await asyncio.sleep(1 / 30)
        finally:
            span = max((max(a[i] for a in measured) - min(a[i] for a in measured)
                        for i in range(2)), default=0.0) if measured else 0.0
            log.info("[PET] reaction %s: %d targets, %.3f s, command peak %.1f deg, measured span %.1f deg",
                     reason, sent, self.clock() - began, math.degrees(maximum), math.degrees(span))

    async def close(self):
        self.closed = True
        if self.task is not None and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
