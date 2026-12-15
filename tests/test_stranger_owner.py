"""Stranger predicates, caller policy, and ownership (no hardware)."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from medcare_reachy.bridge import session


@pytest.mark.parametrize("at,since,now,expected", [
    (10, 10, 10 + session.STRANGER_FRESH_SECONDS, True),
    (10, 10, 9, False), (10, 10, 10, True), (9, 10, 10, False),
    (None, 10, 10, False), (8, 8, 10, False),
])
def test_stranger_freshness_and_both_callers(at, since, now, expected):
    assert session.fresh_sighting(at, since, now) is expected
    s = subject(at=at, since=since)
    assert s._stranger_in_view(now) is expected
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", now))
    assert s.stranger_since == (at if expected else None)
    assert s.stranger_observation == ((1, 1) if expected else None)
    assert s.spoken == []


@pytest.mark.parametrize("seq", [True, 1.0, 0, 1])
@pytest.mark.parametrize("identity", ["mismatch", "verified", "verifying", None])
@pytest.mark.parametrize("box", [None, [0, 0, 1, 1]])
def test_stranger_identity_and_both_callers(seq, identity, box):
    expected = identity == "mismatch" and not box and type(seq) is int and seq > 0
    s = subject(seq=seq, identity=identity, box=box)
    assert session.stranger_seen(identity, s._latest(), seq) is expected
    assert s._stranger_in_view(10) is expected
    asyncio.run(session.SlotSession._check_search_stranger(s, identity, 10))
    assert s.stranger_since == (10 if expected else None)
    assert s.stranger_clear_since == (None if expected else 10)
    assert s.stranger_patient_at == (10 if identity in ("verified", "verifying") or box
                                    else float("-inf"))
    assert s.spoken == []


def subject(at=10, since=10, seq=1, identity="mismatch", box=None):
    latest = {"identity_status": identity, "target_box": box,
              "stranger_frame_seq": seq, "frame_seq": 1}
    s = SimpleNamespace(state=session.SEARCHING, since=since,
                        stream=SimpleNamespace(latest_at=at, camera=SimpleNamespace(state="ok")),
                        _latest=lambda: latest, search_speech=None, task_id="test", spoken=[])
    session.SlotSession._reset_stranger(s)
    s.stranger_last_at = at
    s._stranger_in_view = lambda now: session.SlotSession._stranger_in_view(s, now)

    async def speak(line):
        s.spoken.append(line)

    s._start_search_speech = speak
    return s


def test_stranger_camera_and_missing_timestamp_short_circuit():
    s = subject()
    s.stream.camera.state = "unavailable"
    del s.since
    assert s._stranger_in_view(10) is False
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.stranger_observation is None
    s.stream.camera.state = "ok"
    s.stream.latest_at = None
    assert s._stranger_in_view(10) is False
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.stranger_observation is None
    # Camera policy is outside the pure timing function.
    assert session.fresh_sighting(10, 10, 10) is True


def test_stranger_identity_uses_supplied_snapshot_and_short_circuits():
    s = subject(identity="mismatch")
    asyncio.run(session.SlotSession._check_search_stranger(s, "unknown", 10))
    assert s.stranger_since is None
    assert s.stranger_clear_since == 10
    assert session.stranger_seen("unknown", None, 1) is False
    assert session.fresh_sighting(None, object(), object()) is False


@pytest.mark.parametrize("age,recent,expired", [
    (session.STRANGER_FRESH_SECONDS, True, False),
    (session.STRANGER_FRESH_SECONDS + .1, False, True),
    (-1, True, False), (float("nan"), False, False),
])
def test_stranger_history_keeps_asymmetric_comparisons(age, recent, expired):
    at = 10 - age
    s = subject()
    s.stranger_last_at = at
    assert s._stranger_in_view(10) is recent
    s.stranger_since = 5
    s.stranger_observation = (1, 1)  # Stop after the history reset decision.
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.stranger_since == (None if expired else 5)


def test_stranger_grace_history_counters_and_speech():
    s = subject(since=0)
    s.stranger_patient_at = 10
    assert s._stranger_in_view(10) is False
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.stranger_since is None
    s.stranger_patient_at = 10 - session.STRANGER_PATIENT_GRACE
    assert s._stranger_in_view(10) is True
    s.stranger_since = 10 - session.STRANGER_SECONDS
    # Repeated observations must not advance the streak.
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.spoken == []
    s._latest()["frame_seq"] = 2
    # A new frame with the same recognition sequence is also ignored.
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.spoken == []
    s._latest()["stranger_frame_seq"] = 2
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.spoken == ["not_patient"]
    assert s.stranger_count == 1 and s.stranger_announced
    s._latest()["stranger_frame_seq"] = 3
    asyncio.run(session.SlotSession._check_search_stranger(s, "mismatch", 10))
    assert s.spoken == ["not_patient"]


def test_stranger_rules_have_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "session.py"
    copies = []
    owners = {"fresh_sighting", "stranger_seen"}
    found = set()

    def named(node, name):
        return (isinstance(node, ast.Name) and node.id == name
                or isinstance(node, ast.Attribute) and node.attr == name)

    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        allowed = {}
        if path == owner:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in owners:
                    allowed.update((child, node.name) for child in ast.walk(node))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Compare, ast.BoolOp)):
                continue
            children = list(ast.walk(node))
            window = any(named(n, "STRANGER_FRESH_SECONDS") for n in children)
            chain = (isinstance(node, ast.Compare) and len(node.ops) == 2
                     and all(isinstance(op, ast.LtE) for op in node.ops)
                     and isinstance(node.left, ast.Constant) and node.left.value == 0
                     and named(node.comparators[-1], "STRANGER_FRESH_SECONDS"))
            since = any(isinstance(n, ast.Compare) and len(n.ops) == 1
                        and isinstance(n.ops[0], ast.GtE) and named(n.left, "at")
                        and named(n.comparators[0], "since") for n in children)
            timing = chain or (isinstance(node, ast.BoolOp) and since and window)
            mismatch = (isinstance(node, ast.BoolOp)
                        and any(isinstance(n, ast.Compare)
                                and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in n.ops)
                                and any(isinstance(value, ast.Constant) and value.value == "mismatch"
                                        for value in [n.left, *n.comparators])
                                for n in children)
                        and any(named(n, "target_box")
                                or isinstance(n, ast.Constant) and n.value == "target_box"
                                for n in children))
            for copied, expected in [(timing, "fresh_sighting"), (mismatch, "stranger_seen")]:
                if copied:
                    if allowed.get(node) == expected:
                        found.add(expected)
                    else:
                        copies.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not copies, copies
    assert found == owners
