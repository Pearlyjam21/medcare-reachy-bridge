"""Live daemon reachability and the single HTTP status owner (R5)."""
import ast
import asyncio
from pathlib import Path

import httpx
import pytest

from medcare_reachy.bridge import media
from medcare_reachy.bridge.media import MEDIA_STATUS_TIMEOUT, ReachyRobot
from medcare_reachy.bridge.tests.test_media_recovery import Response
from medcare_reachy.bridge.tests.test_runner import HeartbeatApp, heartbeat_runner


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout("timeout"), httpx.ConnectError("refused"), Response(500, {}),
])
def test_heartbeats_check_daemon_and_recover_without_reconnecting(monkeypatch, caplog, failure):
    mini = object()
    robot = ReachyRobot.attach(mini)
    app = HeartbeatApp({"stop_all": False})
    runner = heartbeat_runner(app)
    runner.robot = robot
    restores = []
    monkeypatch.setattr(robot, "restore_media", lambda: restores.append(True))
    monkeypatch.setattr(robot, "connect", lambda: pytest.fail("must retain the SDK connection"))
    # Even empty/no-media responses mean the daemon answered; media availability is separate.
    answers = iter([Response(200, {}), failure, failure, failure,
                    Response(200, {"no_media": True}), Response(200, {})])
    requests = []

    def get(url, timeout):
        requests.append((url, timeout))
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(media.httpx, "get", get)
    with caplog.at_level("INFO", logger=media.__name__):
        for _ in range(6):
            asyncio.run(runner.heartbeat_once())
            assert robot._mini is mini
    assert [p["robot_reachable"] for p in app.payloads] == [True, False, False, False, True, True]
    assert restores == [True] * 3
    assert requests == [(robot._media_status_url, MEDIA_STATUS_TIMEOUT)] * 6
    records = [r for r in caplog.records if r.name == media.__name__]
    assert [(r.levelname, r.getMessage().split(":")[0]) for r in records] == [
        ("WARNING", "daemon media status unavailable"),
        ("INFO", "daemon media status available again"),
    ]


def test_failed_sdk_connection_is_unreachable_without_http(monkeypatch):
    robot = ReachyRobot("localhost")

    def fail():
        raise ConnectionError("SDK unavailable")

    monkeypatch.setattr(robot, "connect", fail)
    monkeypatch.setattr(media.httpx, "get", lambda *a, **kw: pytest.fail("no SDK connection"))
    assert robot.is_reachable() is False
    assert robot._mini is None


def test_successful_sdk_connection_also_checks_daemon(monkeypatch):
    robot = ReachyRobot("localhost")
    mini = object()
    monkeypatch.setattr(robot, "connect", lambda: setattr(robot, "_mini", mini))
    monkeypatch.setattr(media.httpx, "get", lambda *a, **kw: Response(200, {}))
    assert robot.is_reachable() is True
    assert robot._mini is mini


def test_daemon_media_status_http_has_one_owner():
    owners = []
    root = Path(media.__file__).parent
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_bytes())
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(function):
                if not isinstance(call, ast.Call):
                    continue
                if any(isinstance(node, ast.Attribute) and node.attr == "_media_status_url"
                       or isinstance(node, ast.Constant) and isinstance(node.value, str)
                       and "/api/media/status" in node.value
                       for arg in [*call.args, *(kw.value for kw in call.keywords)]
                       for node in ast.walk(arg)):
                    owners.append((path.name, function.name))
    assert owners == [("media.py", "media_status")]
