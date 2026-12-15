"""Shared transcription PCM encoding and clip WAV decoding (no playback or resampling)."""

import wave

import numpy as np


def to_pcm16(samples) -> bytes:
    """Round clipped float32 samples to little-endian PCM16 for transcription."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return np.round(clipped * 32767).astype("<i2").tobytes()


def decode_wav(source, *, error_message="only 16-bit PCM clips are supported") -> tuple[np.ndarray, int]:
    """Read a file-like WAV as mono float32 samples and its original sample rate."""
    with wave.open(source, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(error_message)
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate
