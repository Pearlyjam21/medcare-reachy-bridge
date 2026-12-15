"""Sentence fetch contracts and single ownership of descriptor checks and deadline."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from medcare_reachy.bridge import call, session, speech_clip


INVALID = [None, [], {}, {"id": "line", "key": "k"}, {"id": "speech"},
           {"id": "speech", "key": 1}, {"id": "speech", "key": ""}]
VALID = {"id": "speech", "key": "k"}


@pytest.mark.parametrize("kind", ["visit", "call"])
@pytest.mark.parametrize("case", [*range(len(INVALID)), "missing", "not_callable", "timeout", "none",
                                  "error", "success", "empty", "cancel"])
def test_sentence_fetch_preserves_each_callers_contract(kind, case, monkeypatch, caplog):
    requests = []
    cancelled = []
    entered = asyncio.Event()
    data = b"" if case == "empty" else b"wav"

    async def get_clip(key, language):
        requests.append((key, language))
        if case in ("timeout", "cancel"):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.append(True)
        if case == "error":
            raise RuntimeError("fetch failed")
        return None if case == "none" else data

    app = SimpleNamespace(speech_clip=get_clip)
    if case == "missing":
        app = SimpleNamespace()
    elif case == "not_callable":
        app.speech_clip = None
    clip = INVALID[case] if isinstance(case, int) else VALID
    skipped = isinstance(case, int) or case in ("missing", "not_callable")
    played = Mock()

    async def blocking(fn, value):
        assert fn is call.wav_pcm
        return value

    subject = SimpleNamespace(app=app, language="zh-TW", task_id="t1", speech_failed=False,
                              _saying=0, player=SimpleNamespace(add_say=played), _run_blocking=blocking)
    module = session if kind == "visit" else call
    monkeypatch.setattr(module, "SPEECH_CLIP_SECONDS", 0.001 if case == "timeout" else 1.0)

    async def invoke():
        if kind == "visit":
            return await session.SlotSession._fetch_speech(subject, clip)
        return await call.CallSession._say(subject, clip)

    async def scenario():
        if case == "cancel":
            task = asyncio.create_task(invoke())
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return
        result = await invoke()
        assert result == (data if kind == "visit" and case in ("success", "empty") else None)

    asyncio.run(scenario())
    assert requests == ([] if skipped else [("k", "zh-TW")])
    assert cancelled == ([True] if case in ("timeout", "cancel") else [])
    assert subject._saying == 0
    messages = [record.getMessage() for record in caplog.records if record.name == module.__name__]
    failed = case in ("timeout", "none", "error")
    if kind == "visit":
        assert subject.speech_failed is failed
        assert len(messages) == int(failed)
        if failed:
            reason = {"timeout": "TimeoutError", "none": "none on the server", "error": "RuntimeError"}[case]
            assert messages == [f"slot t1: a sentence in the live voice did not come ({reason}); Reachy says it itself"]
    else:
        assert len(messages) == (2 if case in ("timeout", "error") else int(skipped or case == "none"))
        if messages:
            assert messages[-1] == "family call t1: a line had no clip in the live voice, so it was not said"
        if case in ("success", "empty"):
            played.assert_called_once_with(data, still=False)
        else:
            played.assert_not_called()


def test_invalid_descriptor_leaves_visit_failure_streak_untouched(caplog):
    async def get_clip(key, language):
        return None

    subject = SimpleNamespace(app=SimpleNamespace(speech_clip=get_clip), language="zh-TW",
                              task_id="t1", speech_failed=False)

    async def scenario():
        await session.SlotSession._fetch_speech(subject, VALID)
        assert subject.speech_failed
        for clip in INVALID:
            await session.SlotSession._fetch_speech(subject, clip)
            assert subject.speech_failed
        await session.SlotSession._fetch_speech(subject, VALID)
        assert subject.speech_failed
        async def success(key, language):
            return b"wav"
        subject.app.speech_clip = success
        assert await session.SlotSession._fetch_speech(subject, VALID) == b"wav"
        assert not subject.speech_failed
        subject.app.speech_clip = get_clip
        await session.SlotSession._fetch_speech(subject, VALID)

    asyncio.run(scenario())
    assert len([r for r in caplog.records if r.name == session.__name__]) == 2


def test_speech_clip_descriptor_and_deadline_have_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "speech_clip.py"
    checks, deadlines = [], []

    def id_get(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == "id")

    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                if (any(id_get(item) for item in operands)
                        and any(isinstance(item, ast.Constant) and item.value == "speech" for item in operands)):
                    checks.append((path, node.lineno))
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if (any(isinstance(target, ast.Name) and target.id == "SPEECH_CLIP_SECONDS" for target in targets)
                        and isinstance(node.value, ast.Constant) and node.value.value == 5.0):
                    deadlines.append((path, node.lineno))
    assert len(checks) == 1 and checks[0][0] == owner, checks
    assert len(deadlines) == 1 and deadlines[0][0] == owner, deadlines
    assert session.SPEECH_CLIP_SECONDS == call.SPEECH_CLIP_SECONDS == speech_clip.SPEECH_CLIP_SECONDS == 5.0
