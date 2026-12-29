"""Camera session identity and caller-specific presence checks (no hardware)."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from medcare_reachy.bridge import session


VALUES = [None, {}, {"other": True}, {"session_id": None},
          {"session_id": "visit"}, {"session_id": "other"}]


@pytest.mark.parametrize("monitor", VALUES)
@pytest.mark.parametrize("latest", VALUES)
def test_same_session_compares_identity_only(monitor, latest):
    if monitor is None or latest is None:
        # Presence belongs to callers; the pure comparison requires mappings.
        with pytest.raises(AttributeError):
            session.same_session(monitor, latest)
    else:
        assert session.same_session(monitor, latest) is (
            latest.get("session_id") == monitor.get("session_id"))


def subject(monitor, latest, at=100.0):
    def forbidden(*args):
        raise AssertionError("read-only callers must not call _latest")

    return SimpleNamespace(
        monitor=monitor,
        stream=SimpleNamespace(latest=latest, latest_at=at, camera=SimpleNamespace(state="ok")),
        seen_at=None, fast_checkin=True, checkin_verified_at=None, wake_call=True,
        _wake_waived=lambda mark: False, _latest=forbidden,
        _end_wake_waiver=lambda reason: None)


@pytest.mark.parametrize("monitor", VALUES)
@pytest.mark.parametrize("latest", VALUES)
def test_latest_preserves_presence_and_sighting(monitor, latest):
    latest = {**latest, "identity_status": "verified"} if latest else latest
    s = subject(monitor, latest)
    ended = []
    s._end_wake_waiver = ended.append
    accepted = bool(monitor and latest and latest.get("session_id") == monitor.get("session_id"))
    result = session.SlotSession._latest(s)
    assert result == (latest if accepted else {})
    if accepted:
        assert result is latest
    assert s.seen_at == (100.0 if accepted else None)
    assert s.checkin_verified_at == s.seen_at
    assert ended == (["the camera sees the patient"] if accepted else [])


@pytest.mark.parametrize("monitor", VALUES)
@pytest.mark.parametrize("latest", VALUES)
@pytest.mark.parametrize("at,status", [(100.0, "verified"), (None, "verified"),
                                      (0.0, "verified"), (100.0, "not_seen")])
def test_seen_near_preserves_captured_answer_decision(monitor, latest, at, status):
    latest = {**latest, "identity_status": status} if latest else latest
    s = subject(monitor, latest, at)
    s._camera_usable = lambda captured: session.SlotSession._camera_usable(s, captured)
    expected = monitor is None or bool(
        at is not None and latest and latest.get("session_id") == monitor.get("session_id")
        and status == "verified" and at >= 100.0 - session.VOICE_SEEN_SECONDS)
    assert session.SlotSession._seen_near(s, 100.0) is expected
    assert s.seen_at is None
    assert s.checkin_verified_at is None


def test_seen_near_empty_monitor_is_usable_and_accepts_missing_id():
    s = subject({}, {"identity_status": "verified"})
    s._camera_usable = lambda captured: session.SlotSession._camera_usable(s, captured)
    assert s._camera_usable(s.monitor) is True
    assert session.SlotSession._seen_near(s, 100.0) is True
    s.stream.latest = {"session_id": "other", "identity_status": "verified"}
    assert session.SlotSession._seen_near(s, 100.0) is False
    s.stream.latest = {}
    assert session.SlotSession._seen_near(s, 100.0) is False


@pytest.mark.parametrize("monitor", VALUES)
@pytest.mark.parametrize("latest", VALUES)
@pytest.mark.parametrize("at,status", [(100.0, "verified"), (None, "verified"),
                                      (0.0, "verified"), (100.0, "not_seen")])
def test_chat_follow_preserves_answer_filter_and_freshness(monitor, latest, at, status):
    box = [0.1, 0.2, 0.3, 0.4]
    latest = {**latest, "identity_status": status, "target_box": box} if latest else latest
    s = subject(monitor, latest, at)
    updates, held_answers = [], []
    s.chat_follow = SimpleNamespace(active=True, resume=lambda: None, update=updates.append)
    s.done, s.state, s.stop_reason = False, session.CHECKIN, None
    s.live, s.chat_id = None, "chat"
    s.chat_face = lambda: session.SlotSession.chat_face(s)
    s.eyes_face = lambda: session.SlotSession.eyes_face(s)
    s.clock = SimpleNamespace(monotonic=lambda: 100.0)
    s._follow_hold_reason = lambda chat, answer: held_answers.append(answer)

    async def inline(fn, *args):
        return fn(*args)

    s.run_blocking = inline
    accepted = bool(monitor and latest and latest.get("session_id") == monitor.get("session_id"))
    fresh = at is not None and 100.0 - at <= session.CHAT_FOLLOW_STALE_SECONDS
    asyncio.run(session.SlotSession._chat_follow_step(s))
    assert held_answers == [latest if accepted else {}]
    assert updates == [box if accepted and fresh and status == "verified" else None]
    assert s.seen_at is None
    assert s.checkin_verified_at is None


def test_camera_session_identity_has_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "session.py"
    copies, owner_count = [], 0

    def session_id_get(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == "session_id")

    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        owner_nodes = set()
        if path == owner:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "same_session":
                    owner_nodes.update(ast.walk(node))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            operands = [node.left, *node.comparators]
            for left, op, right in zip(operands, node.ops, operands[1:]):
                if (isinstance(op, (ast.Eq, ast.NotEq))
                        and session_id_get(left) and session_id_get(right)):
                    if node in owner_nodes:
                        owner_count += 1
                    else:
                        copies.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not copies, copies
    assert owner_count == 1
