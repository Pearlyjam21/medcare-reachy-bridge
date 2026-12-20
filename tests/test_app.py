import asyncio
import hashlib
import json
import logging
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from medcare_reachy import models
from medcare_reachy.service import BridgeService
from medcare_reachy.settings_store import SettingsError, SettingsStore, public_view
from medcare_reachy.web import register_routes

GOOD = {"app_url": "http://192.168.1.20:8001", "device_token": "rdv1.secret", "language": "zh-TW", "capture_fps": 10}


@pytest.fixture(autouse=True)
def _daemon_answers(monkeypatch):
    """The real default bridge asks the robot's daemon at every heartbeat (media_status, R5 of 5 Dec 2026): it answers
    here, so no test in this file makes a network call or waits out its timeout."""
    from medcare_reachy.bridge import media

    monkeypatch.setattr(media.ReachyRobot, "media_status", lambda self: {"available": True, "released": False})


# ── settings ──
def test_settings_default_to_not_configured(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    assert not SettingsStore.configured(store.load())


def test_save_validates_and_persists(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    saved = store.save(GOOD)
    assert SettingsStore.configured(saved)
    assert json.loads((tmp_path / "settings.json").read_text())["device_token"] == "rdv1.secret"


def test_empty_key_on_the_form_keeps_the_saved_key(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    store.save(GOOD)
    saved = store.save({**GOOD, "device_token": "", "language": "en"})
    assert saved["device_token"] == "rdv1.secret" and saved["language"] == "en"


@pytest.mark.parametrize("change", [
    {"app_url": "ftp://x"}, {"app_url": "http://host:8001/api/device"}, {"device_token": "not-a-key"},
    {"language": "fr"}, {"capture_fps": 0}, {"capture_fps": 30}, {"capture_fps": "fast"},
])
def test_invalid_settings_are_rejected(tmp_path, change):
    with pytest.raises(SettingsError):
        SettingsStore(tmp_path / "s.json").save({**GOOD, **change})


def test_public_view_never_contains_the_key():
    view = public_view({**GOOD, "capture_fps": 10.0})
    assert "rdv1" not in json.dumps(view) and view["device_token_set"] is True


def test_the_check_in_mm_and_gestures_are_on_until_switched_off(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    saved = store.save(GOOD)
    assert saved["checkin_ack"] is True and saved["checkin_gestures"] is True
    saved = store.save({"checkin_gestures": False})               # e.g. the settings page's checkbox
    assert saved["checkin_ack"] is True and saved["checkin_gestures"] is False
    assert public_view(store.load())["checkin_gestures"] is False
    assert public_view(GOOD)["checkin_ack"] is True                 # settings saved before 0.5.2
    for bad in ({"checkin_ack": "no"}, {"checkin_gestures": 0}):
        with pytest.raises(SettingsError):
            store.save(bad)


def test_the_microphone_volume_to_restore_is_kept_in_the_settings_file(tmp_path):
    """Quick fix 8: the volume the app muted the robot's microphone from (bridge/microphone.py) survives a restart, and
    a Save on the settings page, whose form never carries it, keeps it."""
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    assert store.load()["mic_restore_volume"] is None
    store.remember_mic_volume(65)                          # before the robot was ever configured
    assert store.load()["mic_restore_volume"] == 65 and not SettingsStore.configured(store.load())
    saved = store.save(GOOD)
    assert saved["mic_restore_volume"] == 65 and json.loads(path.read_text())["mic_restore_volume"] == 65
    store.remember_mic_volume(40)
    saved = store.save({**GOOD, "device_token": "", "language": "en"})
    assert saved["mic_restore_volume"] == 40 and saved["device_token"] == "rdv1.secret"
    store.remember_mic_volume(None)
    assert store.load()["mic_restore_volume"] is None and store.load()["language"] == "en"
    assert "mic_restore_volume" not in public_view(store.load())
    for bad in ("65", 0, 101, -3, True, 12.5, [65]):       # never a volume the app would restore
        path.write_text(json.dumps({**GOOD, "mic_restore_volume": bad}), encoding="utf-8")
        assert store.load()["mic_restore_volume"] is None
        assert store.save({"language": "zh-TW"})["mic_restore_volume"] is None


def test_the_speaker_lead_is_0_3_s_until_changed_and_0_to_0_5_s(tmp_path):
    """0.18.8: the live chat's speaker lead (bridge/live.py SPEAKER_LEAD_SECONDS and its limit, kept equal here) is a
    number of seconds from 0 (the just-in-time speaker of 0.18.7, for an A/B by ear) to 0.5, 0.3 by default and for
    settings saved before 0.18.8; other saves keep it."""
    from medcare_reachy import settings_store
    from medcare_reachy.bridge import live

    assert settings_store.DEFAULTS["speaker_lead_seconds"] == live.SPEAKER_LEAD_SECONDS == 0.3
    assert settings_store.MAX_SPEAKER_LEAD == live.SPEAKER_LEAD_MAX_SECONDS == 0.5
    store = SettingsStore(tmp_path / "settings.json")
    saved = store.save(GOOD)
    assert saved["speaker_lead_seconds"] == 0.3 and public_view(saved)["speaker_lead_seconds"] == 0.3
    assert public_view(GOOD)["speaker_lead_seconds"] == 0.3                     # settings saved before 0.18.8
    assert store.save({"speaker_lead_seconds": 0})["speaker_lead_seconds"] == 0.0
    assert store.save({"speaker_lead_seconds": 0.5})["speaker_lead_seconds"] == 0.5
    assert store.save({"language": "en", "speaker_lead_seconds": None})["speaker_lead_seconds"] == 0.5
    assert SettingsStore(tmp_path / "settings.json").load()["speaker_lead_seconds"] == 0.5   # kept in the file
    for bad in (-0.1, 0.51, "soon", True, [0.3], float("nan")):
        with pytest.raises(SettingsError):
            store.save({"speaker_lead_seconds": bad})
    assert store.load()["speaker_lead_seconds"] == 0.5                          # a refused save changes nothing


def test_the_settings_page_shows_and_sends_the_speaker_lead():
    static = Path(__file__).resolve().parents[1] / "medcare_reachy" / "static"
    page = (static / "index.html").read_text("utf-8")
    assert '<input name="speaker_lead_seconds" type="number" min="0" max="0.5" step="0.05" value="0.3">' in page
    script = (static / "main.js").read_text("utf-8")
    assert "form.speaker_lead_seconds.value = config.speaker_lead_seconds ?? 0.3;" in script
    # An empty field sends null, never Number("") (0: the lead silently off); null keeps the saved lead
    assert ('speaker_lead_seconds: form.speaker_lead_seconds.value === "" ? null : '
            'Number(form.speaker_lead_seconds.value),') in script
    assert "speaker_lead_seconds: Number(form.speaker_lead_seconds.value)," not in script
    from medcare_reachy.web import ConfigUpdate

    assert ConfigUpdate(speaker_lead_seconds=0.2).model_dump()["speaker_lead_seconds"] == 0.2
    assert ConfigUpdate().model_dump()["speaker_lead_seconds"] is None          # a form without it keeps the value
    assert ConfigUpdate(speaker_lead_seconds=None).model_dump()["speaker_lead_seconds"] is None   # an empty field


# ── models ──
def test_bundled_models_match_their_pinned_hashes():
    assert models.verify_models() == models.DEFAULT_DIR
    landmark_models = __import__("medcare_reachy.bridge.vision", fromlist=["x"]).MODEL_FILES
    assert set(landmark_models) | {"emotion_seed43.onnx", "emotion_seed43_metadata.json"} == set(models.MODELS)


def test_bundled_emotion_model_loads_and_scores_seven_emotions():
    import numpy as np
    from medcare_reachy.bridge.emotion import LABELS, EmotionEngine

    engine = EmotionEngine(models.DEFAULT_DIR / models.EMOTION_MODEL)
    scores = engine.predict(np.full((480, 640, 3), 128, np.uint8), [0.3, 0.2, 0.3, 0.4])
    assert tuple(scores) == LABELS and abs(sum(scores.values()) - 1) < 1e-6


def test_missing_or_altered_model_is_refused(tmp_path):
    expected = {"m.onnx": hashlib.sha256(b"model").hexdigest()}
    with pytest.raises(models.ModelError, match="missing"):
        models.verify_models(tmp_path, expected)
    (tmp_path / "m.onnx").write_bytes(b"evil")
    with pytest.raises(models.ModelError, match="integrity"):
        models.verify_models(tmp_path, expected)
    (tmp_path / "m.onnx").write_bytes(b"model")
    assert models.verify_models(tmp_path, expected) == tmp_path


def test_nothing_imports_mediapipe_or_opencv():
    """The robot's Raspberry Pi 4 can't load MediaPipe (SIGILL), and OpenCV isn't installed there."""
    import re
    package = Path(models.__file__).parent
    for source in package.rglob("*.py"):
        if "tests" in source.parts:
            continue
        text = source.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+mediapipe\b", text, re.M), source
        if source.name != "media.py":   # VideoFileRobot (hardware-free testing) is the only OpenCV user
            assert not re.search(r"^\s*import cv2\b", text, re.M), source


# ── service ──
class FakeRunner:
    def __init__(self):
        self.stopping = asyncio.Event()
        self.slot = None
        self.robot_reachable = True
        self.clips = type("C", (), {"missing_count": 11})()
        self.stream = type("S", (), {"landmark_fps": lambda self: 9.84, "vision_fps": lambda self: 4.0,
                                     "camera_fps": lambda self: 10.04})()
        self.server = {"url": GOOD["app_url"], "state": "reachable", "reachable": True, "last_ok_seconds_ago": 2.0,
                       "unreachable_for_seconds": None, "last_error": None}   # what server_status() answers

    def request_shutdown(self):
        self.stopping.set()

    def server_status(self):
        return dict(self.server)


def fake_bridge(record):
    async def bridge(reachy_mini, settings, models_dir, on_runner):
        record.append(settings)
        runner = FakeRunner()
        on_runner(runner)
        await runner.stopping.wait()
    return bridge


def wait_for(predicate, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_service_waits_for_configuration(tmp_path):
    service = BridgeService(object(), SettingsStore(tmp_path / "s.json"), bridge=fake_bridge([]))
    service.start()
    assert service.status()["state"] == "not_configured"


def test_service_runs_reports_and_stops(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    runs = []
    service = BridgeService(object(), store, bridge=fake_bridge(runs))
    service.start()
    assert wait_for(lambda: service.status()["state"] == "running")
    status = service.status()
    assert status["landmark_fps"] == 9.8 and status["missing_clips"] == 11 and status["robot_reachable"] is True
    assert status["camera_fps"] == 10.0   # what the camera delivers: the ceiling for the landmark rate
    assert status["speech_to_text"] is None   # no listener, or none loaded yet
    why = {"model": "Whisper Base", "problem": "no model.int8.onnx in /models/sensevoice"}
    service._runner.voice = types.SimpleNamespace(stt_status=lambda: why)
    assert service.status()["speech_to_text"] == why   # the settings page says which model reads the patient's words
    service.stop()
    assert service.status()["state"] == "stopped" and runs[0]["capture_fps"] == 10.0


def test_bridge_failure_is_reported_not_raised(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)

    async def broken(*args):
        raise models.ModelError("Vision model hand_detector.onnx failed its integrity check")

    service = BridgeService(object(), store, bridge=broken)
    service.start()
    assert wait_for(lambda: service.status()["state"] == "error")
    assert "integrity" in service.status()["detail"]


# ── one bridge at a time ──
def tracked_bridge(alive, runs, start_seconds=0.1, stop_seconds=0.2):
    """Shaped like default_bridge: a moment to start before it has a runner (robot, clips, voice, server client),
    and a moment to shut down. `alive` holds the threads whose bridge is running right now."""
    async def bridge(reachy_mini, settings, models_dir, on_runner):
        me = threading.current_thread()
        alive.add(me)
        runs.append(settings)
        try:
            await asyncio.sleep(start_seconds)
            runner = FakeRunner()
            on_runner(runner)
            await runner.stopping.wait()
            await asyncio.sleep(stop_seconds)   # monitor_end, robot.sleep(), voice.stop()
        finally:
            alive.discard(me)
    return bridge


def test_two_restarts_at_once_leave_one_bridge_and_it_is_the_tracked_one(tmp_path):
    """A double click on Save or Restart sends two requests, and the settings server runs them at the same time
    (its endpoints are plain functions, run on a thread pool). Both bridges used to drive the same robot."""
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    alive, runs = set(), []
    service = BridgeService(object(), store, bridge=tracked_bridge(alive, runs))
    service.start()
    assert wait_for(lambda: service.status()["state"] == "running")
    began = time.monotonic()
    callers = [threading.Thread(target=service.restart) for _ in range(2)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(20)
    assert time.monotonic() - began < 5   # the second restart doesn't sit out stop()'s 15 s timeout
    assert wait_for(lambda: service.status()["state"] == "running")
    assert alive == {service._thread}     # exactly one bridge, and stop() can reach it
    assert len(runs) == 3                 # each restart started a fresh bridge with the saved settings
    service.stop()
    assert not alive and service.status()["state"] == "stopped"


def test_a_bridge_that_outlives_stop_stays_tracked_and_no_second_one_starts(tmp_path, caplog):
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    alive, runs = set(), []
    release = threading.Event()

    async def slow_to_stop(reachy_mini, settings, models_dir, on_runner):
        me = threading.current_thread()
        alive.add(me)
        runs.append(settings)
        try:
            runner = FakeRunner()
            on_runner(runner)
            await runner.stopping.wait()
            release.wait(5)   # shutdown work that takes longer than stop() waits (a blocking robot call)
        finally:
            alive.discard(me)

    service = BridgeService(object(), store, bridge=slow_to_stop)
    service.start()
    assert wait_for(lambda: service.status()["state"] == "running")
    first = service._thread
    with caplog.at_level(logging.WARNING, logger="medcare_reachy"):
        service.stop(timeout=0.2)
        assert service.status()["state"] == "stopping"
        service.start()
    assert service._thread is first and alive == {first} and len(runs) == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("did not stop" in m for m in messages) and any("not starting a second" in m for m in messages)
    release.set()
    first.join(2)
    assert service.status()["state"] == "stopped"   # its own exit reports it
    service.start()   # once it has ended, a new bridge may start
    assert wait_for(lambda: service.status()["state"] == "running") and service._thread is not first
    service.stop()
    assert not alive


def test_a_stop_while_the_bridge_is_still_starting_ends_it_once_it_has_a_runner(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    alive, runs = set(), []
    service = BridgeService(object(), store, bridge=tracked_bridge(alive, runs, start_seconds=0.3))
    service.start()
    began = time.monotonic()
    service.stop(timeout=5)
    assert time.monotonic() - began < 2   # stopped as soon as it had a runner, not after the timeout
    assert not alive and service.status()["state"] == "stopped"


# ── settings page API ──
def test_settings_api_saves_restarts_and_masks_key(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    runs = []
    service = BridgeService(object(), store, bridge=fake_bridge(runs))
    api = FastAPI()
    register_routes(api, service)
    client = TestClient(api)
    assert client.get("/api/config").json()["device_token_set"] is False
    response = client.post("/api/config", json=GOOD)
    assert response.status_code == 200 and "rdv1" not in response.text
    assert wait_for(lambda: service.status()["state"] == "running")
    assert client.post("/api/config", json={**GOOD, "device_token": "bad"}).status_code == 422
    service.stop()


def test_the_settings_api_saves_the_speaker_lead_and_refuses_one_out_of_range(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    service = BridgeService(object(), store, bridge=fake_bridge([]))
    api = FastAPI()
    register_routes(api, service)
    client = TestClient(api)
    assert client.get("/api/config").json()["speaker_lead_seconds"] == 0.3
    assert client.post("/api/config", json={**GOOD, "speaker_lead_seconds": 0.15}).status_code == 200
    assert client.get("/api/config").json()["speaker_lead_seconds"] == 0.15
    assert store.load()["speaker_lead_seconds"] == 0.15
    assert client.post("/api/config", json={**GOOD, "speaker_lead_seconds": 0.8}).status_code == 422
    assert store.load()["speaker_lead_seconds"] == 0.15
    # The settings page's empty field (main.js sends null): the save goes through and keeps the lead
    assert client.post("/api/config", json={**GOOD, "speaker_lead_seconds": None}).status_code == 200
    assert store.load()["speaker_lead_seconds"] == 0.15
    service.stop()


# ── found in the simulator smoke test ──
def test_status_is_available_before_the_robot_is_attached(tmp_path):
    """The settings page loads while the runtime is still connecting to the robot; its API must answer."""
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    service = BridgeService(None, store, bridge=fake_bridge([]))
    api = FastAPI()
    register_routes(api, service)
    client = TestClient(api)
    assert client.get("/api/status").json()["state"] == "connecting_robot"
    assert client.post("/api/config", json=GOOD).status_code == 200   # saving works; it starts once attached
    assert service.status()["state"] == "connecting_robot"
    service.attach(object())
    service.start()
    assert wait_for(lambda: service.status()["state"] == "running")
    service.stop()


def test_status_describes_the_current_step_during_a_task(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)

    def bridge_with_slot(record):
        async def bridge(reachy_mini, settings, models_dir, on_runner):
            runner = FakeRunner()
            runner.slot = type("Slot", (), {"state": "SEARCHING", "task": {"task_id": "t-1"}})()
            on_runner(runner)
            await runner.stopping.wait()
        return bridge

    service = BridgeService(object(), store, bridge=bridge_with_slot([]))
    service.start()
    assert wait_for(lambda: service.status().get("slot_state") == "SEARCHING")
    assert "Looking for the patient" in service.status()["detail"]
    service.stop()


def test_the_meal_answers_window_has_its_own_step_text():
    """CONTRACT3: while Reachy listens for the answer to the meal question the status page says so."""
    from medcare_reachy import service as service_module

    assert service_module.STEP_TEXT["MEAL_ANSWER"] == "Listening for the answer to the meal question."


def test_status_reports_the_server_and_says_when_it_cannot_be_reached(tmp_path):
    """When the laptop's address changed, the page kept saying running, "Waiting for a medication reminder", with
    robot_reachable true (that is the robot daemon), while the log only showed a timeout every 10 s (14 Oct 2026)."""
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    runners = []

    async def bridge(reachy_mini, settings, models_dir, on_runner):
        runner = FakeRunner()
        runners.append(runner)
        on_runner(runner)
        await runner.stopping.wait()

    service = BridgeService(object(), store, bridge=bridge)
    no_runner = {"url": None, "state": None, "reachable": None, "last_ok_seconds_ago": None,
                 "unreachable_for_seconds": None, "last_error": None}
    assert service.status()["server"] == no_runner
    service.start()
    assert wait_for(lambda: service.status()["state"] == "running")
    [runner] = runners
    status = service.status()
    assert status["server"] == runner.server and status["robot_reachable"] is True
    assert status["detail"] == "Waiting for a medication reminder from the server."
    runner.server.update(reachable=False, last_ok_seconds_ago=12.0, unreachable_for_seconds=12.0,
                         last_error="ConnectTimeout: POST /api/device/heartbeat")
    assert service.status()["detail"] == "Waiting for a medication reminder from the server."   # one missed answer
    runner.server.update(last_ok_seconds_ago=45.0, unreachable_for_seconds=45.0)
    status = service.status()
    assert status["detail"] == ("Cannot reach the server at http://192.168.1.20:8001 "
                                "(ConnectTimeout: POST /api/device/heartbeat) for 45 s.")
    assert status["state"] == "running" and status["server"]["reachable"] is False
    runner.slot = type("Slot", (), {"state": "SEARCHING", "task": {"task_id": "t-1"}})()
    assert "Looking for the patient" in service.status()["detail"]   # a reminder in progress names its step
    runner.slot = None
    runner.server.update(reachable=True, last_ok_seconds_ago=0.5, unreachable_for_seconds=None)
    assert service.status()["detail"] == "Waiting for a medication reminder from the server."   # nothing was stored
    # a server that answers 401 to this robot's key (another computer's, issue 6 of the resilience audit)
    runner.server.update(state="not_authorised", reachable=False, last_error="HTTP 401: POST /api/device/heartbeat")
    status = service.status()
    assert status["server"]["state"] == "not_authorised" and status["server"]["reachable"] is False
    assert status["detail"] == ("The server at http://192.168.1.20:8001 refuses this robot's key "
                                "(HTTP 401: POST /api/device/heartbeat): pair the robot again with this server.")
    service.stop()
    assert service.status()["server"] == no_runner


# ── the real default bridge ──
def test_damaged_install_stops_with_a_clear_status_instead_of_crashing(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    store.save({**GOOD, "vision_on_server": False})   # on-robot vision needs the bundled models
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    service.start()
    assert wait_for(lambda: service.status()["state"] == "error")
    assert "reinstall the app" in service.status()["detail"]


def test_server_vision_runs_without_the_vision_models(tmp_path, monkeypatch):
    from medcare_reachy import service as service_module

    # the real default_bridge refreshes the kept lines from GOOD's server: never in the tester's own home folder
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    assert store.load()["vision_on_server"] is True   # the default
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    service.start()
    try:
        assert wait_for(lambda: service.status()["state"] == "running")
    finally:
        service.stop()


def test_the_done_listener_asks_the_bridges_server_first_while_the_bridge_runs(tmp_path, monkeypatch):
    """CONTRACT2 of 19 Oct 2026: the 「我吃完了」 listener's segments go to the server's speech-to-text through the
    bridge's own AppClient (voice.server_stt), and the listener lets go of it before that client closes."""
    from medcare_reachy import service as service_module
    from medcare_reachy.bridge.app_client import AppClient

    asked = []

    async def stt(self, pcm16, language):
        asked.append((self, pcm16, language))
        return "我吃完了"

    monkeypatch.setattr(AppClient, "stt", stt)
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    service.start()
    try:
        assert wait_for(lambda: service.status()["state"] == "running")
        voice = service._runner.voice
        assert callable(voice.cloud_stt)
        assert voice.cloud_stt(np.zeros(4, np.float32), "zh-TW") == "我吃完了"
        assert asked and asked[0][0] is service._runner.app and asked[0][1:] == (b"\x00\x00" * 4, "zh-TW")
    finally:
        service.stop()
    assert voice.cloud_stt is None


def test_the_bridges_microphone_switch_uses_the_robots_daemon_and_the_services_settings_file(tmp_path, monkeypatch):
    """Quick fix 8: the real default_bridge gives the runner a microphone switch on the robot's own daemon (the address
    media_status uses), with the volume to restore read from, and written to, the service's settings file."""
    from medcare_reachy import service as service_module
    from medcare_reachy.bridge.microphone import DaemonMicrophone, MicrophoneSwitch

    set_to = []

    async def volume(self):
        return 0

    async def set_volume(self, level):
        set_to.append((self.base_url, level))

    monkeypatch.setattr(DaemonMicrophone, "volume", volume)
    monkeypatch.setattr(DaemonMicrophone, "set_volume", set_volume)
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    store.remember_mic_volume(55)                          # muted by the app before this start
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    service.start()
    try:
        assert wait_for(lambda: service.status()["state"] == "running")
        microphone = service._runner.microphone
        assert isinstance(microphone, MicrophoneSwitch) and microphone.restore_volume == 55
        asyncio.run_coroutine_threadsafe(microphone.apply(False, 0), service._loop).result(5)   # switched on
        assert set_to == [("http://127.0.0.1:8000", 55)] and store.load()["mic_restore_volume"] is None
    finally:
        service.stop()


@pytest.mark.parametrize("stored, lead", [(0.2, 0.2), (5.0, 0.5)])
def test_the_bridge_hands_the_speaker_lead_to_the_runner_and_preloads_the_emotion_moves(tmp_path, monkeypatch,
                                                                                         caplog, stored, lead):
    """0.18.8: the real default_bridge gives the runner the settings page's speaker lead (logged at the start; a file
    edited by hand never past MAX_SPEAKER_LEAD), and reads Pollen's emotion moves on a thread of their own at the
    start, never on the bridge's loop (a chat's first emotion move read them on the motion worker, 2.8 s on the Pi)."""
    from medcare_reachy import service as service_module
    from medcare_reachy.bridge.media import ReachyRobot

    asked = []

    def move_names(self, library):
        asked.append((library, threading.current_thread().name))
        return {}

    monkeypatch.setattr(ReachyRobot, "move_names", move_names)
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    store.path.write_text(json.dumps({**json.loads(store.path.read_text()), "speaker_lead_seconds": stored}))
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    with caplog.at_level(logging.INFO, logger="medcare_reachy"):
        service.start()
        try:
            assert wait_for(lambda: service.status()["state"] == "running")
            assert service._runner.speaker_lead == lead
            assert wait_for(lambda: asked)
        finally:
            service.stop()
    assert asked == [("emotion", "medcare-moves-preload")]
    assert f"[STARTUP] live voice: speaker lead {round(lead * 1000)} ms" in caplog.text


def test_the_emotion_moves_are_read_once_when_the_preload_and_a_chats_first_move_come_together(monkeypatch):
    """0.18.8: the bridge's preload (service.preload_moves) and a chat's first emotion move may ask for the library at
    the same time: it is read once, and both get it."""
    import sys
    import types

    from medcare_reachy.bridge.media import ReachyRobot
    from medcare_reachy.service import preload_moves

    reads, release = [], threading.Event()

    class RecordedMoves:
        def __init__(self, dataset):
            reads.append(dataset)
            release.wait(5)                                   # a slow read from the cache
            self.moves = {"cheerful1": {"description": "a happy little dance"}}

        def list_moves(self):
            return list(self.moves)

        def get(self, name):
            return self.moves[name]

    module = types.ModuleType("reachy_mini.motion.recorded_move")
    module.RecordedMoves = RecordedMoves
    monkeypatch.setitem(sys.modules, "reachy_mini", types.ModuleType("reachy_mini"))
    monkeypatch.setitem(sys.modules, "reachy_mini.motion", types.ModuleType("reachy_mini.motion"))
    monkeypatch.setitem(sys.modules, "reachy_mini.motion.recorded_move", module)
    robot = ReachyRobot.attach(type("Mini", (), {"media": None, "media_released": False})())
    thread = preload_moves(robot)
    assert thread.name == "medcare-moves-preload" and thread.daemon
    assert wait_for(lambda: reads)
    answers = []
    chat = threading.Thread(target=lambda: answers.append(robot.move_names("emotion")))
    chat.start()
    time.sleep(0.1)                                           # the chat's first move waits for the read under way
    release.set()
    thread.join(5)
    chat.join(5)
    assert reads == ["pollen-robotics/reachy-mini-emotions-library"]
    assert answers == [{"cheerful1": "a happy little dance"}]


# ── the Reachy card's microphone button (quick fix 9, CONTRACT9.md): POST /api/microphone ──
class FakeSwitch:
    """bridge/microphone.py MicrophoneSwitch as the button uses it: press(muted) -> the daemon's volume after."""

    def __init__(self, volume=0, error=None):
        self.presses, self.volume, self.error = [], volume, error

    async def press(self, muted):
        self.presses.append(muted)
        if self.error is not None:
            raise self.error
        return self.volume


def control_service(tmp_path, switch):
    """A running service whose runner has `switch`, and a client of its settings API."""
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)

    async def bridge(reachy_mini, settings, models_dir, on_runner):
        runner = FakeRunner()
        runner.microphone = switch
        on_runner(runner)
        await runner.stopping.wait()

    service = BridgeService(object(), store, bridge=bridge)
    api = FastAPI()
    register_routes(api, service)
    service.start()
    assert wait_for(lambda: service.status()["state"] == "running")
    return service, TestClient(api)


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def test_the_control_key_is_made_at_start_random_and_never_on_the_settings_page(tmp_path):
    import re

    one, two = (BridgeService(object(), SettingsStore(tmp_path / f"{name}.json")) for name in "ab")
    assert one.control_key != two.control_key
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", one.control_key)   # secrets.token_urlsafe(32)
    service, client = control_service(tmp_path, FakeSwitch())
    try:
        for path in ("/api/config", "/api/status"):
            assert service.control_key not in client.get(path).text
    finally:
        service.stop()


def test_the_microphone_button_needs_the_control_key_and_changes_nothing_without_it(tmp_path):
    switch = FakeSwitch()
    service, client = control_service(tmp_path, switch)
    key = service.control_key
    try:
        for headers in ({}, bearer("wrong"), bearer(key[:-1]), bearer(""), {"Authorization": key},
                        {"Authorization": f"Basic {key}"}):
            response = client.post("/api/microphone", json={"muted": True}, headers=headers)
            assert response.status_code == 401, headers
        # the key is checked before the body is read: a bad body with a wrong key is a 401 too
        assert client.post("/api/microphone", content=b"{not json", headers=bearer("wrong")).status_code == 401
        assert switch.presses == []
        for body in ({"muted": "true"}, {"muted": 1}, {"muted": None}, {}, [True]):
            assert client.post("/api/microphone", json=body, headers=bearer(key)).status_code == 422, body
        assert client.post("/api/microphone", content=b"{not json", headers=bearer(key)).status_code == 422
        assert switch.presses == []
    finally:
        service.stop()


def test_the_microphone_button_applies_the_switch_at_once_both_ways(tmp_path):
    switch = FakeSwitch(volume=0)
    service, client = control_service(tmp_path, switch)
    try:
        response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
        assert response.status_code == 200 and response.json() == {"muted": True, "volume": 0}
        switch.volume = 80
        response = client.post("/api/microphone", json={"muted": False},
                               headers={"Authorization": f"bearer {service.control_key}"})   # the scheme in any case
        assert response.status_code == 200 and response.json() == {"muted": False, "volume": 80}
        switch.volume = None                                 # the volume after the change could not be read
        response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
        assert response.status_code == 200 and response.json() == {"muted": True, "volume": None}
        assert switch.presses == [True, False, True]
    finally:
        service.stop()


def test_the_microphone_button_works_while_a_reminder_or_a_chat_runs(tmp_path):
    switch = FakeSwitch()
    service, client = control_service(tmp_path, switch)
    try:
        service._runner.slot = type("Slot", (), {"state": "WATCHING", "task": {"task_id": "t1"}})()
        response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
        assert response.status_code == 200 and switch.presses == [True]
    finally:
        service.stop()


def test_a_daemon_failure_is_503_daemon_unavailable(tmp_path):
    from medcare_reachy.bridge.microphone import DaemonUnavailable

    service, client = control_service(tmp_path, FakeSwitch(error=DaemonUnavailable("refused")))
    try:
        response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
        assert response.status_code == 503 and response.json() == {"detail": "daemon_unavailable"}
    finally:
        service.stop()


def test_a_press_without_an_answer_in_time_is_503_daemon_unavailable(tmp_path, monkeypatch):
    from medcare_reachy import service as service_module

    class Slow(FakeSwitch):
        done = False

        async def press(self, muted):
            self.presses.append(muted)
            await asyncio.sleep(0.5)
            self.done = True
            return 0

    monkeypatch.setattr(service_module, "PRESS_WAIT_SECONDS", 0.05)
    switch = Slow()
    service, client = control_service(tmp_path, switch)
    try:
        response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
        assert response.status_code == 503 and response.json() == {"detail": "daemon_unavailable"}
        assert wait_for(lambda: switch.done)                 # it still ends on the bridge's loop
    finally:
        service.stop()


def test_without_a_running_bridge_the_microphone_button_is_503(tmp_path):
    service = BridgeService(object(), SettingsStore(tmp_path / "s.json"), bridge=fake_bridge([]))
    service.start()                                          # not configured: no bridge runs
    api = FastAPI()
    register_routes(api, service)
    client = TestClient(api)
    response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
    assert response.status_code == 503 and response.json() == {"detail": "bridge_not_running"}
    assert client.post("/api/microphone", json={"muted": True}, headers=bearer("wrong")).status_code == 401


def test_the_real_bridge_sends_the_services_control_key_and_its_switch_answers_the_button(tmp_path, monkeypatch,
                                                                                           caplog):
    """The real default_bridge: its runner has the service's control key, POST /api/microphone reaches the runner's
    MicrophoneSwitch on the bridge's loop and through it the daemon (both daemon calls monkeypatched, so no request
    leaves the test), and the key is never logged."""
    from medcare_reachy import service as service_module
    from medcare_reachy.bridge.microphone import DaemonMicrophone

    level = {"volume": 70}

    async def volume(self):
        return level["volume"]

    async def set_volume(self, value):
        level["volume"] = value

    monkeypatch.setattr(DaemonMicrophone, "volume", volume)
    monkeypatch.setattr(DaemonMicrophone, "set_volume", set_volume)
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    caplog.set_level("DEBUG")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    api = FastAPI()
    register_routes(api, service)
    client = TestClient(api)
    service.start()
    try:
        assert wait_for(lambda: service.status()["state"] == "running")
        assert service._runner.control_key == service.control_key
        response = client.post("/api/microphone", json={"muted": True}, headers=bearer(service.control_key))
        assert response.status_code == 200 and response.json() == {"muted": True, "volume": 0}
        assert store.load()["mic_restore_volume"] == 70
        response = client.post("/api/microphone", json={"muted": False}, headers=bearer(service.control_key))
        assert response.status_code == 200 and response.json() == {"muted": False, "volume": 70}
        assert store.load()["mic_restore_volume"] is None
    finally:
        service.stop()
    assert service.control_key not in caplog.text


# ── version ──
def test_the_package_and_the_heartbeat_report_the_same_version():
    """The app store installs pyproject's version; heartbeats report bridge.__version__ (spec 2026-10-12 F3)."""
    import tomllib

    from medcare_reachy.bridge import __version__

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"] == __version__ == "0.18.45"


def test_the_kept_lines_live_under_the_robot_users_home():
    """Reachy's lines in the live voice (bridge/lines.py) sit beside the deploy's clips (~/.medcare_reachy/clips), not
    in the package, so a reinstall of the app keeps them."""
    from medcare_reachy.service import LINES_DIR

    assert LINES_DIR == Path.home() / ".medcare_reachy" / "lines"


def test_a_bridge_that_stops_ends_its_refresh_of_the_kept_lines(tmp_path, monkeypatch):
    """A Save on the settings page restarts the bridge on a new loop. The start-up refresh of the kept lines can still
    wait for the server then (up to 20 s a line when it does not answer): it ends with the bridge, and is never left
    pending on the closed loop (asyncio logs that as an ERROR: "Task was destroyed but it is pending!")."""
    from medcare_reachy import service as service_module
    from medcare_reachy.bridge import lines as lines_module
    from medcare_reachy.bridge.app_client import AppClient

    refreshes = []

    class Cache(lines_module.LineCache):
        def refresh(self, ids):
            task = super().refresh(ids)
            refreshes.append(task)
            return task

    async def no_answer(self, line_id, language, etag=None):
        await asyncio.sleep(60)

    monkeypatch.setattr(AppClient, "line_clip", no_answer)
    monkeypatch.setattr(lines_module, "LineCache", Cache)
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")   # real default_bridge
    service.start()
    try:
        assert wait_for(lambda: service.status()["state"] == "running")
        runner = service._runner
    finally:
        service.stop()
    [startup] = refreshes
    assert startup is not None and startup.cancelled()
    # The runner has the cache, so every slot and live chat plays the kept lines (without it all stay Matcha, silently)
    assert isinstance(runner.lines, Cache) and runner.lines.dir == tmp_path / "lines" / GOOD["language"]
    assert runner.clips.lines is runner.lines   # every clip plays its kept copy in the live voice first
    # No Matcha anywhere (0.18.0): no Matcha WAVs, no synthesis; Reachy still may speak (in the live voice)
    assert runner.clips.wavs is False and runner.speaker.matcha is False and runner.speaker.available is True


def test_bridge_installs_and_warms_dns_before_creating_the_server_client(tmp_path, monkeypatch):
    from medcare_reachy import service as service_module
    from medcare_reachy.bridge import dns_cache
    from medcare_reachy.bridge.app_client import AppClient

    calls = []
    original = AppClient.__init__

    def client(self, *args, **kwargs):
        calls.append("client")
        original(self, *args, **kwargs)

    monkeypatch.setattr(dns_cache, "install", lambda: calls.append("install"))
    monkeypatch.setattr(dns_cache, "warm", lambda url: calls.append(("warm", url)))
    monkeypatch.setattr(AppClient, "__init__", client)
    monkeypatch.setattr(service_module, "LINES_DIR", tmp_path / "lines")
    store = SettingsStore(tmp_path / "s.json")
    store.save(GOOD)
    service = BridgeService(object(), store, models_dir=tmp_path / "empty")
    service.start()
    try:
        assert wait_for(lambda: service.status()["state"] == "running")
        assert calls == ["install", ("warm", GOOD["app_url"]), "client"]
    finally:
        service.stop()
