"""Which model turns speech into text on the robot itself, chosen once when the listener loads it (`load_recognizer`).

The robot transcribes by itself when the server's speech-to-text does not answer (voice.py "done" and "meal": did the
patient say they took the medicine, or ate) and always in the check-in's text chat ("chat").

SenseVoice-Small (int8, sherpa-onnx; the server's own file, pinned by the same SHA-256) since 19 Dec 2026: Whisper Base
needed about 12 s on the robot's Pi for a 1.2 s 「我吃完了」. Measured on the laptop, both models on the same recordings
with these settings: C:/medcareai/notes/2026-12-19-board/stt-accuracy/README.md.

Its 230 MB are not in the package: tools/deploy_to_robot.py --speech-model puts them in SENSEVOICE_DIR. When a file is
missing, is not the pinned one, or does not load or decode (at the start, or later on the patient's words: those are
read again), Whisper Base does the work as before, and the log (one ERROR) and the settings page say why: hearing
「我吃完了」 never depends on that file. The pins are checked before sherpa-onnx opens the file, because it ends the
whole process on one it cannot read. Only one model is ever in memory.
"""

import logging
import threading
import time
from pathlib import Path

import numpy as np

from medcare_reachy.bridge.wake import model_problems

log = logging.getLogger(__name__)

RATE = 16000
SENSEVOICE_DIR = "sensevoice"   # under voice.STT_DIR
SENSEVOICE_SHA256 = {   # the server's side_talk.MODEL_SHA256 "sensevoice/..." (its models/attention/SOURCE.md)
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
}
THREADS = 2
LANGUAGE_CODES = {"zh-TW": "zh", "en": "en"}


def _sensevoice(models_dir: Path, language: str):
    folder = Path(models_dir) / SENSEVOICE_DIR
    problems = model_problems(folder, expected=SENSEVOICE_SHA256)
    if problems:
        raise FileNotFoundError(f"{'; '.join(problems)} in {folder}")
    import sherpa_onnx

    model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"), num_threads=THREADS,
        language=LANGUAGE_CODES.get(language, "zh"), use_itn=True)   # use_itn: punctuation, which the rules need

    def transcribe(segment: np.ndarray) -> str:
        stream = model.create_stream()
        stream.accept_waveform(RATE, segment)
        model.decode_stream(stream)
        return stream.result.text.strip()

    transcribe(np.zeros(RATE, dtype=np.float32))   # a model that loads but cannot decode must not be the one chosen
    return transcribe


def _whisper(models_dir: Path, language: str):
    from faster_whisper import WhisperModel

    model = WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=THREADS,
                         download_root=str(Path(models_dir) / "whisper"))

    def transcribe(segment: np.ndarray) -> str:
        chunks, _ = model.transcribe(segment, language=LANGUAGE_CODES.get(language, "zh"), beam_size=1,
                                     condition_on_previous_text=False, vad_filter=False)
        return "".join(chunk.text for chunk in chunks).strip()

    return transcribe


class Recognizer:
    """The one model loaded: call it with float32 samples at 16 kHz for their text. `problem`: why it is not SenseVoice
    (None while it is). Whisper is always built after an `except` block has ended: inside one, the exception's
    traceback still holds SenseVoice, and the robot's Pi would carry both. One decode at a time: after a restart the old
    listener may still be in one (DoneListener.stop waits only 5 s), and a failure there must not change the model under
    the new listener, or build Whisper twice."""

    def __init__(self, models_dir: Path, language: str):
        self._where = models_dir, language
        self.name, self.problem, self._transcribe = None, None, None
        self._busy = threading.Lock()
        self._load("SenseVoice", _sensevoice)
        if self._transcribe is None:
            self._load("Whisper Base", _whisper)

    def __call__(self, segment: np.ndarray) -> str:
        with self._busy:
            if self.problem is None:
                try:
                    return self._transcribe(segment)
                except Exception as error:
                    self._off(error)
            if self._transcribe is None:
                self._load("Whisper Base", _whisper)
            return self._transcribe(segment)

    def _load(self, name: str, build) -> None:
        began = time.monotonic()
        try:
            self._transcribe = build(*self._where)
        except Exception as error:
            if build is _whisper:
                raise
            self._off(error)
            return
        self.name = name
        log.info("[STARTUP] speech-to-text on the robot: %s, loaded in %.1f s", name, time.monotonic() - began)

    def _off(self, error: Exception) -> None:
        self.problem, self._transcribe = str(error) or type(error).__name__, None
        log.error("speech-to-text on the robot: SenseVoice is OFF (%s). Whisper Base is used instead: about 12 s a "
                  "sentence. tools/deploy_to_robot.py --speech-model installs the files", self.problem)

    def status(self) -> dict:
        return {"model": self.name, "problem": self.problem}


_loaded: dict = {}   # {(models_dir, language): Recognizer}, never more than one: a bridge restart reuses it
_loading = threading.Lock()


def load_recognizer(models_dir: Path, language: str) -> Recognizer:
    """SenseVoice, or Whisper with the reason why not. Raises only when neither loads."""
    key = (str(models_dir), language)
    with _loading:
        if key not in _loaded:
            _loaded.clear()
            _loaded[key] = Recognizer(models_dir, language)
        return _loaded[key]
