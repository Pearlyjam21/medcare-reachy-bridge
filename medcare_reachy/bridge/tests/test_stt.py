"""Which model turns speech into text on the robot (bridge/stt.py): SenseVoice when its pinned files are there and it
works, else Whisper Base, loudly, so that 「我吃完了」 is heard either way. Never both in memory. sherpa_onnx and
faster_whisper are not in this test environment: fakes stand in for them."""

import ast
import logging
import re
import sys
import threading
import types
import weakref
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import stt, voice
from medcare_reachy.bridge.tests.test_voice import VAD_WINDOW, FakeVad, Mic, wait_for

ROOT = Path(__file__).resolve().parents[3]
SERVER_SIDE_TALK = Path(r"C:\medcareai\MedAiCarePlus\app\services\side_talk.py")


class Models:
    """The two libraries: what was built with which settings, what each writes, and what fails."""

    def __init__(self):
        self.built, self.sense_text, self.whisper_text = [], "我吃完了。", "我吃完了"
        self.load_error = self.decode_error = None
        self.decoding = lambda: None    # called inside every SenseVoice decode
        self.sense = lambda: None       # a weak reference to the SenseVoice model built last
        self.beside_whisper = None      # whether it was still in memory when Whisper was built

    def sherpa(self):
        models = self

        class OfflineRecognizer:
            @classmethod
            def from_sense_voice(cls, **settings):
                if models.load_error:
                    raise models.load_error
                models.built.append(("SenseVoice", settings))
                model = cls()
                models.sense = weakref.ref(model)
                return model

            def create_stream(self):
                return types.SimpleNamespace(accept_waveform=lambda rate, samples: None,
                                             result=types.SimpleNamespace(text=f" {models.sense_text}"))

            def decode_stream(self, stream):
                models.decoding()
                if models.decode_error:
                    raise RuntimeError(str(models.decode_error))   # a new one: the one kept here would hold the frames

        return types.SimpleNamespace(OfflineRecognizer=OfflineRecognizer)

    def whisper(self):
        models = self

        class WhisperModel:
            def __init__(self, size, **settings):
                models.built.append((f"Whisper {size}", settings))
                models.beside_whisper = models.sense() is not None

            def transcribe(self, segment, **settings):
                models.asked = settings
                return iter([types.SimpleNamespace(text=models.whisper_text)]), None

        return types.SimpleNamespace(WhisperModel=WhisperModel)


@pytest.fixture
def models(monkeypatch, tmp_path):
    """The libraries faked, nothing loaded yet, and SenseVoice's files in place with their pins."""
    fakes = Models()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fakes.sherpa())
    monkeypatch.setitem(sys.modules, "faster_whisper", fakes.whisper())
    monkeypatch.setattr(stt, "_loaded", {})
    import hashlib

    folder = tmp_path / stt.SENSEVOICE_DIR
    folder.mkdir()
    for name in stt.SENSEVOICE_SHA256:
        (folder / name).write_bytes(name.encode())
    monkeypatch.setattr(stt, "SENSEVOICE_SHA256", {name: hashlib.sha256(name.encode()).hexdigest()
                                                  for name in stt.SENSEVOICE_SHA256})
    return fakes


SOUND = np.zeros(1600, np.float32)


def test_sensevoice_does_the_work_when_its_files_are_the_pinned_ones(models, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    recognizer = stt.load_recognizer(tmp_path, "zh-TW")
    assert recognizer(SOUND) == "我吃完了。"
    assert recognizer.status() == {"model": "SenseVoice", "problem": None}
    [(name, settings)] = models.built                       # Whisper is never loaded beside it
    folder = tmp_path / "sensevoice"
    assert name == "SenseVoice" and settings == {
        "model": str(folder / "model.int8.onnx"), "tokens": str(folder / "tokens.txt"), "num_threads": 2,
        "language": "zh", "use_itn": True}
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert any("[STARTUP] speech-to-text on the robot: SenseVoice, loaded in" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("case, reason", [
    ("missing", "no model.int8.onnx"), ("wrong", "tokens.txt is not the pinned file"), ("load", "no such provider"),
    ("decode", "bad input shape")])
def test_whisper_takes_over_loudly_when_sensevoice_cannot_work(models, tmp_path, caplog, case, reason):
    """The file check comes before sherpa-onnx opens anything: it ends the whole app on a file it cannot read."""
    if case == "missing":
        (tmp_path / "sensevoice" / "model.int8.onnx").unlink()
    elif case == "wrong":
        (tmp_path / "sensevoice" / "tokens.txt").write_bytes(b"cut off by a full disk")
    elif case == "load":
        models.load_error = RuntimeError(reason)
    else:
        models.decode_error = RuntimeError(reason)
    caplog.set_level(logging.INFO)
    recognizer = stt.load_recognizer(tmp_path, "zh-TW")
    assert recognizer(SOUND) == "我吃完了"
    assert models.built[-1] == ("Whisper base", {"device": "cpu", "compute_type": "int8", "cpu_threads": 2,
                                                 "download_root": str(tmp_path / "whisper")})
    assert models.asked == {"language": "zh", "beam_size": 1, "condition_on_previous_text": False, "vad_filter": False}
    if case in ("missing", "wrong"):
        assert len(models.built) == 1
    status = recognizer.status()
    assert status["model"] == "Whisper Base" and reason in status["problem"]
    [error] = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert error.levelno == logging.ERROR and reason in error.getMessage()
    assert "SenseVoice is OFF" in error.getMessage() and "--speech-model" in error.getMessage()


@pytest.mark.parametrize("fails", ["at the start", "in use"])
def test_a_sensevoice_that_cannot_decode_is_out_of_memory_before_whisper_is_built(models, tmp_path, fails):
    """Codex, 19 Dec 2026: the exception's traceback kept the failed model alive, so the robot's Pi held both."""
    if fails == "at the start":
        models.decode_error = RuntimeError("bad input shape")
    recognizer = stt.load_recognizer(tmp_path, "zh-TW")
    models.decode_error = RuntimeError("bad input shape")
    assert recognizer(SOUND) == "我吃完了"
    assert models.built[-1][0] == "Whisper base" and models.beside_whisper is False


def test_a_failure_on_the_patients_words_is_read_again_by_whisper_and_said(models, tmp_path, caplog):
    """Codex, 19 Dec 2026: after a good start a failed decode lost the words, for good, and the page said all was well."""
    recognizer = stt.load_recognizer(tmp_path, "zh-TW")
    assert recognizer(SOUND) == "我吃完了。"
    caplog.clear()
    models.decode_error = RuntimeError("out of memory")
    assert recognizer(SOUND) == "我吃完了"                       # the same words, not the next ones
    assert recognizer.status()["model"] == "Whisper Base" and "out of memory" in recognizer.status()["problem"]
    [error] = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert error.levelno == logging.ERROR and "out of memory" in error.getMessage()
    models.decode_error = None
    assert recognizer(SOUND) == "我吃完了"                       # Whisper from now on, loaded once
    assert [name for name, _ in models.built] == ["SenseVoice", "Whisper base"]
    assert stt.load_recognizer(tmp_path, "zh-TW") is recognizer   # a bridge restart keeps it, and the reason


def test_a_restart_while_the_old_listener_still_decodes_never_loads_two_models(models, tmp_path, monkeypatch):
    """Codex, 19 Dec 2026: stop() waits 5 s for the old listener's decode, then the new listener shares its recogniser.
    Both decodes failing built Whisper twice, the first time beside the SenseVoice the old one was still in."""
    (tmp_path / voice.VAD_MODEL).write_bytes(b"x")
    monkeypatch.setattr(voice, "make_vad", lambda models_dir: FakeVad())
    inside, go_on, calls = threading.Event(), threading.Event(), []

    def decoding():
        if threading.current_thread() is not threading.main_thread():   # not the check at the start of the test
            calls.append(threading.get_ident())
            inside.set()
            assert go_on.wait(5)

    stt.load_recognizer(tmp_path, "zh-TW")
    models.decode_error, models.decoding = RuntimeError("out of memory"), decoding
    listeners = []
    for _ in range(2):
        mic = Mic()
        listeners.append((voice.DoneListener(mic, "zh-TW", tmp_path), mic))
    (old, old_mic), (new, new_mic) = listeners
    try:
        old.start()
        old.set_active(True)
        old_mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert inside.wait(2)
        old._stop.set()                     # stop(), given up on after its 5 s
        new.start()
        new.set_active(True)
        new_mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: new._decoding)
        assert not wait_for(lambda: len(calls) > 1, 0.3)   # the new one waits for the one model
        go_on.set()
        assert wait_for(lambda: new.heard_since(0) == "吃完")
    finally:
        go_on.set()
        old.stop(), new.stop()
    assert [name for name, _ in models.built] == ["SenseVoice", "Whisper base"] and models.beside_whisper is False


def test_when_whisper_does_not_load_either_the_next_words_try_it_again(models, tmp_path, monkeypatch):
    recognizer = stt.load_recognizer(tmp_path, "zh-TW")
    models.decode_error = RuntimeError("out of memory")
    working = sys.modules["faster_whisper"]
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace())
    with pytest.raises(ImportError):
        recognizer(SOUND)                                       # the listener logs it and goes on listening
    monkeypatch.setitem(sys.modules, "faster_whisper", working)
    assert recognizer(SOUND) == "我吃完了"


def test_one_model_stays_loaded_across_a_bridge_restart_and_another_language_replaces_it(models, tmp_path):
    first = stt.load_recognizer(tmp_path, "zh-TW")
    assert stt.load_recognizer(tmp_path, "zh-TW") is first and len(models.built) == 1
    english = stt.load_recognizer(tmp_path, "en")
    assert models.built[-1][1]["language"] == "en" and list(stt._loaded.values()) == [english]


@pytest.mark.parametrize("sensevoice", [True, False])
def test_i_finished_is_heard_with_sensevoice_and_without_its_files(models, tmp_path, monkeypatch, sensevoice):
    """The listener's own way of loading (voice._speech_models), end to end: only the two libraries are fakes."""
    if not sensevoice:
        for path in (tmp_path / "sensevoice").iterdir():
            path.unlink()
    (tmp_path / voice.VAD_MODEL).write_bytes(b"x")
    mic, vad = Mic(), FakeVad()
    monkeypatch.setattr(voice, "make_vad", lambda models_dir: vad)
    listener = voice.DoneListener(mic, "zh-TW", tmp_path)
    assert listener.stt_status() is None
    listener.start()
    try:
        listener.set_active(True)
        mic.chunks = [np.zeros(VAD_WINDOW * 4, np.float32)]
        assert wait_for(lambda: listener.heard_since(0) == "吃完")
        assert listener.stt_status()["model"] == ("SenseVoice" if sensevoice else "Whisper Base")
    finally:
        listener.stop()


# ── one owner ────────────────────────────────────────────────────────────
def users_of_a_recogniser(source: str) -> list[str]:
    names = {"WhisperModel", "from_sense_voice"}
    return sorted({node.attr if isinstance(node, ast.Attribute) else node.name for node in ast.walk(ast.parse(source))
                   if (isinstance(node, ast.Attribute) and node.attr in names)
                   or (isinstance(node, ast.alias) and node.name in names)})


def test_the_robots_recogniser_has_one_owner_and_the_guard_sees_a_second():
    owner = ROOT / "medcare_reachy" / "bridge" / "stt.py"
    assert users_of_a_recogniser(owner.read_text(encoding="utf-8")) == ["WhisperModel", "from_sense_voice"]
    others = {str(path.relative_to(ROOT)): users_of_a_recogniser(path.read_text(encoding="utf-8-sig"))
              for path in [*(ROOT / "medcare_reachy").rglob("*.py"), *(ROOT / "tools").glob("*.py")]
              if path != owner and "tests" not in path.parts}
    assert {name: used for name, used in others.items() if used} == {}
    assert users_of_a_recogniser("from faster_whisper import WhisperModel") == ["WhisperModel"]
    # the deploy's render script is a string of Python that runs on the robot
    from tests.test_deploy_tool import deploy
    assert users_of_a_recogniser(deploy.RENDER) == []


@pytest.mark.skipif(not SERVER_SIDE_TALK.is_file(), reason="the server's working copy is not on this machine")
def test_the_pins_are_the_servers():
    pins = dict(re.findall(r'"sensevoice/([\w.]+)": "([0-9a-f]{64})"', SERVER_SIDE_TALK.read_text(encoding="utf-8")))
    assert pins == stt.SENSEVOICE_SHA256
