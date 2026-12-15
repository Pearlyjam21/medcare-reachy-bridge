"""The voice detector's filename has one production owner."""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace

from medcare_reachy.bridge import session, voice


def test_vad_model_names_and_loader_are_unchanged(monkeypatch, tmp_path):
    assert voice.VAD_MODEL == "silero_vad.onnx"
    assert voice.STT_FILES == (voice.VAD_MODEL,)
    assert session.SPEECH_MODEL == voice.VAD_MODEL
    config = SimpleNamespace(silero_vad=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(
        VadModelConfig=lambda: config,
        VoiceActivityDetector=lambda settings, **kwargs: settings))
    assert voice.make_vad(tmp_path) is config
    assert config.silero_vad.model == str(tmp_path / voice.VAD_MODEL)
    monkeypatch.setattr(voice, "VAD_MODEL", "probe.onnx")
    voice.make_vad(tmp_path)
    assert config.silero_vad.model == str(tmp_path / voice.VAD_MODEL)


def test_vad_model_has_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "voice.py"
    duplicates = []
    for path in root.rglob("*.py"):
        if path == owner or "tests" in path.relative_to(root).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == "silero_vad.onnx":
                duplicates.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not duplicates, "VAD model outside voice.py: " + ", ".join(duplicates)
