"""Pin the old audio bytes and keep their production rules in one owner."""

import ast
import io
from pathlib import Path
import wave

import numpy as np
import pytest

from medcare_reachy.bridge import audio_format, call, media, voice, wake


def old_pcm16(samples):
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return np.round(clipped * 32767).astype("<i2").tobytes()


def old_wav(data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM clips are supported")
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def wav_bytes(values, channels=1, width=2, rate=24000):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(np.asarray(values, dtype="<i2" if width == 2 else "u1").tobytes())
    return out.getvalue()


@pytest.mark.parametrize("samples", [
    [-1.5, -1, 0, 0.5 / 32767, 1.5 / 32767, 2.5 / 32767, 1, 1.5],
    [-0.9, -0.5, -2.5 / 32767, -1.5 / 32767, -0.5 / 32767],
    [],
])
def test_transcription_pcm_bytes_are_unchanged(samples):
    expected = old_pcm16(samples)
    for convert in (audio_format.to_pcm16, voice.to_pcm16, wake.to_pcm16):
        assert convert(samples) == expected


@pytest.mark.parametrize("channels,values", [
    (1, [-32768, -12345, -1, 0, 1, 32767]),
    (2, [-32768, 32767, -12345, -2, 0, 1, 32767, 32767]),
    (1, []), (2, []),
])
@pytest.mark.parametrize("rate", [16000, 24000])
def test_wav_samples_and_call_pcm_bytes_are_unchanged(tmp_path, channels, values, rate):
    data = wav_bytes(values, channels=channels, rate=rate)
    expected, expected_rate = old_wav(data)
    path = tmp_path / "clip.wav"
    path.write_bytes(data)
    for samples, actual_rate in (audio_format.decode_wav(io.BytesIO(data)), media.read_wav(path)):
        assert actual_rate == expected_rate
        assert samples.dtype == expected.dtype
        assert samples.shape == expected.shape
        assert samples.tobytes() == expected.tobytes()
    expected_pcm = call.to_pcm(media.resample(expected, int(expected_rate), call.RATE))
    assert call.wav_pcm(data).tobytes() == expected_pcm.tobytes()


def test_eight_bit_wav_keeps_each_callers_error(tmp_path):
    data = wav_bytes([0, 128, 255], width=1)
    path = tmp_path / "clip.wav"
    path.write_bytes(data)
    for read, message in (
        (lambda: audio_format.decode_wav(io.BytesIO(data)), "only 16-bit PCM clips are supported"),
        (lambda: call.wav_pcm(data), "only 16-bit PCM clips are supported"),
        (lambda: media.read_wav(path), f"{path}: only 16-bit PCM clips are supported"),
    ):
        with pytest.raises(ValueError) as error:
            read()
        assert type(error.value) is ValueError
        assert str(error.value) == message


def test_transcription_wrappers_call_the_owner(monkeypatch):
    samples = object()
    monkeypatch.setattr(audio_format, "to_pcm16", lambda value: b"owner" if value is samples else b"wrong")
    assert voice.to_pcm16(samples) == wake.to_pcm16(samples) == b"owner"


def test_audio_conversions_have_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "audio_format.py"
    duplicates = []
    for path in root.rglob("*.py"):
        if path == owner:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            # Detect the rounded 32767 conversion, not speech.write_wav's truncation
            # or live.to_pcm's separate 32768 conversion. AST ignores quote/spacing changes.
            rounded = (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "round"
                and any(isinstance(part, ast.BinOp) and isinstance(part.op, ast.Mult)
                        and any(isinstance(side, ast.Constant) and side.value == 32767
                                for side in (part.left, part.right))
                        for arg in node.args for part in ast.walk(arg))
            )
            width_check = (
                isinstance(node, ast.Compare) and len(node.ops) == 1
                and isinstance(node.ops[0], ast.NotEq)
                and isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Attribute)
                and node.left.func.attr == "getsampwidth"
                and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value == 2
            )
            if rounded or width_check:
                duplicates.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not duplicates, "Audio conversion outside audio_format.py: " + ", ".join(duplicates)
