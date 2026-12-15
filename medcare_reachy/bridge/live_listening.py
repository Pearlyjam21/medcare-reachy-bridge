"""Local residual-echo removal and VAD state for negotiated live barge-in.

This must run on the robot: only it has the exact PCM blocks pushed to the
speaker, including fades and the playback lead. XMOS provides the primary AEC.
The server remains the owner of whether speech is addressed to 小慈.
"""
import numpy as np

from medcare_reachy.bridge.petting import SpeakerEchoFilter

FEATURE = "barge_in"
STATE_INTERVAL_SECONDS = 0.25


class LiveListening:
    def __init__(self):
        self.enabled = False
        self.echo = SpeakerEchoFilter()
        self._speaking = False
        self._reported_at = float("-inf")

    def played(self, block):
        self.echo.add(block)

    def clean(self, frame):
        if not self.enabled:
            return frame
        samples = self.echo.clean(frame.astype(np.float32) / 32768)
        return np.clip(samples * 32768, -32768, 32767).astype("<i2")

    def state(self, speaking, now):
        """Transitions plus a heartbeat; server chooses the end-of-turn grace."""
        if not self.enabled:
            return None
        changed = speaking != self._speaking
        if not changed and (not speaking or now - self._reported_at < STATE_INTERVAL_SECONDS):
            return None
        self._speaking, self._reported_at = speaking, now
        return {"type": "speech_state", "speaking": bool(speaking)}

    def may_flush(self, protected):
        """A delayed barge-in acknowledgement cannot cut a relay/help line."""
        return self.enabled and not protected

    def onset_due(self, now, last_signal, legacy_gap):
        """Every negotiated VAD start needs acceptance before its state reports."""
        return self.enabled or last_signal is None or now - last_signal >= legacy_gap
