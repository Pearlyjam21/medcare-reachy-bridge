"""30 Nov 2026: dashboard timings reach the installed app without changing a running visit."""
import asyncio
from pathlib import Path

import pytest

from medcare_reachy.bridge import session
from medcare_reachy.bridge.tests.fakes import Harness, dose, make_task
from medcare_reachy.bridge.tests.test_runner import HeartbeatApp, heartbeat_runner


def timings(**changes):
    return {"medicine_search_seconds": 60, "medicine_retry_seconds": 20,
            "chat_rest_seconds": 600, "version": "2026-11-30T04:00:00+00:00", **changes}


def test_heartbeat_updates_running_chat_reports_next_beat_and_logs_once(caplog):
    h = Harness(make_task([], reason="checkin", checkin=True))
    h.slot.companion_since = h.clock.t - 200
    app = HeartbeatApp({"timing_settings": timings()})
    runner = heartbeat_runner(app)
    runner.slot = h.slot
    assert h.slot._resting(h.clock.t)
    with caplog.at_level("INFO", logger="medcare_reachy.bridge.runner"):
        asyncio.run(runner.heartbeat_once())
        assert not h.slot._resting(h.clock.t)
        assert "timings_applied_version" not in app.payloads[0]
        asyncio.run(runner.heartbeat_once())
        assert app.payloads[1]["timings_applied_version"] == timings()["version"]
        assert sum("timings applied:" in r.message for r in caplog.records) == 1
        app.response = {"timing_settings": timings(chat_rest_seconds=180, version="next")}
        asyncio.run(runner.heartbeat_once())
        assert h.slot._resting(h.clock.t)
        assert sum("timings applied:" in r.message for r in caplog.records) == 2


def test_next_chat_inherits_latest_heartbeat(monkeypatch):
    app = HeartbeatApp({"timing_settings": timings(chat_rest_seconds=90)})
    runner = heartbeat_runner(app)
    observed = []

    async def finish(slot):
        observed.append(slot.chat_rest_seconds)
        slot.done, slot.result = True, "test"

    monkeypatch.setattr(session.SlotSession, "tick", finish)
    asyncio.run(runner.heartbeat_once())
    asyncio.run(runner.run_slot(make_task([], reason="checkin")))
    assert observed == [90]


@pytest.mark.parametrize("bad", [None, {}, [], "bad", {"version": "v"}])
def test_missing_timings_restore_constants_and_never_acknowledge(bad):
    app = HeartbeatApp({"timing_settings": timings(chat_rest_seconds=900)})
    runner = heartbeat_runner(app)
    h = Harness(make_task([], reason="checkin"))
    runner.slot = h.slot
    asyncio.run(runner.heartbeat_once())
    app.response = {"timing_settings": bad}
    asyncio.run(runner.heartbeat_once())
    asyncio.run(runner.heartbeat_once())
    assert runner.timing_settings == {"medicine_search_seconds": session.MEDICINE_SEARCH_TIMEOUT,
                                      "medicine_retry_seconds": 10, "chat_rest_seconds": 180.0}
    assert h.slot.chat_rest_seconds == session.REST_AFTER_SECONDS == 180.0
    assert "timings_applied_version" not in app.payloads[-1]


@pytest.mark.parametrize("key,bad,default", [
    ("medicine_search_seconds", 9, 30), ("medicine_search_seconds", 301, 30),
    ("medicine_retry_seconds", 4, 10), ("medicine_retry_seconds", 601, 10),
    ("chat_rest_seconds", 29, 180), ("chat_rest_seconds", 3601, 180),
    ("chat_rest_seconds", True, 180), ("chat_rest_seconds", "180", 180),
    ("chat_rest_seconds", 180.5, 180), ("chat_rest_seconds", float("nan"), 180),
    ("chat_rest_seconds", float("inf"), 180),
])
def test_invalid_field_falls_back_without_confirming_whole_version(key, bad, default):
    app = HeartbeatApp({"timing_settings": timings(**{key: bad})})
    runner = heartbeat_runner(app)
    asyncio.run(runner.heartbeat_once())
    assert runner.timing_settings[key] == default
    assert runner.timings_applied_version is None


@pytest.mark.parametrize("version", [None, "", 1, "x" * 81])
def test_invalid_version_is_not_reported(version):
    runner = heartbeat_runner(HeartbeatApp({"timing_settings": timings(version=version)}))
    asyncio.run(runner.heartbeat_once())
    assert runner.timings_applied_version is None


@pytest.mark.parametrize("seconds,invitation", [(10, 5), (30, 16), (31, 17), (60, 32), (300, 160)])
def test_visit_uses_payload_scaled_invitation_and_exact_cutoff(seconds, invitation):
    h = Harness({**make_task([dose(101)]), "search_seconds": seconds})
    for line in ("medicine_invitation", "medicine_not_found"):
        h.lines.files[line] = (Path(line + ".wav"), "cached")
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(invitation - .01)
    assert not h.slot.search_called
    h.tick(.01)
    assert h.slot.search_called
    assert "play_clip:medicine_invitation" in h.robot.calls
    h.tick(seconds - invitation - .01)
    assert not h.slot.done
    h.tick(.02)
    assert h.slot.done and h.slot.result == "medicine_patient_absent"
    assert "play_clip:medicine_not_found" in h.robot.calls


@pytest.mark.parametrize("bad", [None, 0, 9, 301, True, "60", 30.5, float("nan"), float("inf")])
def test_invalid_visit_duration_uses_constants(bad):
    h = Harness({**make_task([dose(101)]), "search_seconds": bad})
    assert h.slot.search_seconds == session.MEDICINE_SEARCH_TIMEOUT
    assert h.slot.medicine_call_seconds == session.MEDICINE_CALL_SECONDS


def test_search_status_response_wins_over_queued_payload_and_accounts_for_elapsed_time():
    h = Harness({**make_task([dose(101)]), "search_seconds": 60})
    original = h.app.task_status

    async def status(task_id, target, detail=None):
        await original(task_id, target, detail)
        return {"search_seconds": 10, "search_elapsed_seconds": 3} if target == "searching" else {}

    h.app.task_status = status
    h.to_state("SEARCHING", step=0)
    h.tick()
    assert h.slot.search_seconds == 10
    h.tick(2)
    assert h.slot.search_called
    h.tick(5)
    assert h.slot.done


def test_heartbeat_does_not_change_running_visit():
    h = Harness({**make_task([dose(101)]), "search_seconds": 60})
    h.to_state("SEARCHING", step=0)
    h.tick()
    runner = heartbeat_runner(HeartbeatApp({"timing_settings": timings(medicine_search_seconds=10)}))
    runner.slot = h.slot
    asyncio.run(runner.heartbeat_once())
    assert h.slot.search_seconds == 60
    h.tick(30)
    assert not h.slot.done
    h.tick(30)
    assert h.slot.done


def test_resumed_search_keeps_server_elapsed_clock():
    h = Harness({**make_task([dose(101)], status="searching"),
                 "search_seconds": 60, "search_elapsed_seconds": 58})
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(2)
    assert h.slot.done


@pytest.mark.parametrize("elapsed", [None, -1, True, "20", float("nan"), float("inf")])
def test_invalid_elapsed_does_not_poison_search_clock(elapsed):
    h = Harness({**make_task([dose(101)]), "search_seconds": 10, "search_elapsed_seconds": elapsed})
    h.to_state("SEARCHING", step=0)
    h.tick()
    h.tick(10)
    assert h.slot.done
