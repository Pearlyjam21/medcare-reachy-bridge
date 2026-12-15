"""SDK speech offsets belong to one chat, independent of the gesture stream, and end before cleanup moves."""

import asyncio
import logging
import types
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import session as session_module
from medcare_reachy.bridge.media import ReachyRobot
from medcare_reachy.bridge.tests.fakes import Harness, make_task
from medcare_reachy.bridge.tests.test_gestures import Mini
from medcare_reachy.bridge.tests.test_live import Chat, pcm, until
from medcare_reachy.bridge.tests.test_session_checkin import chatting
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat, LiveOutcome, live_task


class WobbleMini(Mini):
    def enable_wobbling(self):
        self.log.append(("wobble_on", {}))

    def disable_wobbling(self):
        self.log.append(("wobble_off", {}))


@pytest.mark.usefixtures("motor_fault_check_on")
def test_sdk_offsets_compose_with_gotos_and_stop_once_on_a_latched_fault(caplog):
    mini = WobbleMini()
    robot = ReachyRobot.attach(mini)   # no gesture placement: the SDK composes offsets with the target pose
    with caplog.at_level(logging.INFO):
        assert robot.enable_speech_wobble("c9")
        assert robot.enable_speech_wobble("c9")
        robot._note_fault("motor communication error", RuntimeError("motor"))
        assert mini.names() == ["wobble_on", "wobble_off"]   # immediate, without waiting for another session tick
        assert not robot.enable_speech_wobble("c9")
        assert not robot.disable_speech_wobble("shutdown")
    changes = [r.message for r in caplog.records if r.message.startswith(("[WOBBLE] on", "[WOBBLE] off"))]
    assert changes == ["[WOBBLE] on (chat c9)", "[WOBBLE] off (motor fault)"]


@pytest.mark.parametrize("refusal", ["disabled", "unknown", "daemon", "gaze fault", "disconnected"])
def test_wobble_reuses_the_gazes_motor_refusals(refusal, caplog):
    mini = WobbleMini(motors=refusal if refusal in ("disabled", "unknown") else "enabled")
    robot = ReachyRobot.attach(mini)
    if refusal == "daemon":
        mini.client.get_status = lambda **kw: types.SimpleNamespace(
            backend_status=types.SimpleNamespace(error="motor communication error"))
    elif refusal == "gaze fault":
        robot._gestures.stop_gaze("sagged")
    elif refusal == "disconnected":
        robot._mini = None
    with caplog.at_level(logging.INFO):
        assert not robot.enable_speech_wobble("c9")
    assert not mini.names()
    assert len([r for r in caplog.records if "[WOBBLE] refused:" in r.message]) == 1


def test_an_older_sdk_without_wobbling_is_a_noop():
    robot = ReachyRobot.attach(Mini())
    assert not robot.enable_speech_wobble()
    assert not robot.disable_speech_wobble()


@pytest.mark.parametrize("method", ["enable_wobbling", "disable_wobbling"])
def test_sdk_failures_never_raise_and_log_one_warning(method, caplog):
    mini = WobbleMini()
    robot = ReachyRobot.attach(mini)
    if method == "disable_wobbling":
        assert robot.enable_speech_wobble("c9")

    def broken():
        raise RuntimeError("SDK failed")

    setattr(mini, method, broken)
    with caplog.at_level(logging.WARNING):
        assert not (robot.enable_speech_wobble("c9") if method == "enable_wobbling"
                    else robot.disable_speech_wobble("ended"))
    assert len(caplog.records) == 1 and "[WOBBLE]" in caplog.records[0].message


@pytest.mark.parametrize("ending", ["goodbye", "risk", "rest", "medicine", "handoff", "stop", "shutdown",
                                  "error", "unreachable", "microphone"])
def test_text_chat_wobbles_before_the_opening_and_stops_before_every_following_move(ending):
    h = chatting(gestures=False)
    assert h.robot.wobbles == [("on", "c1", h.robot.wobbles[0][2])]
    assert h.robot.wobbles[0][2] <= next(i for i, call in enumerate(h.robot.calls) if call.startswith("say:"))
    if ending in ("goodbye", "risk"):
        h.app.replies = [{"speech_text": "Goodbye", "end": True, "risk": ending == "risk"}]
        h.voice.speak("Goodbye")
    elif ending == "rest":
        h.see(identity_status="searching")
        h.clock.t += session_module.REST_AFTER_SECONDS + 1
    elif ending in ("medicine", "handoff"):
        h.slot.medicine_due(handoff=ending == "handoff")
    elif ending in ("stop", "shutdown"):
        h.slot.stop(ending, abort=ending != "shutdown")
    elif ending == "error":
        h.stream.errors.append(RuntimeError("camera failed"))
    elif ending == "unreachable":
        h.app.unreachable_since = h.clock.t - session_module.UNREACHABLE_LIMIT - 1
    else:
        h.slot.task["microphone"] = False
    h.tick()
    h.run_until(lambda: h.slot.done)
    assert [change for change, _, _ in h.robot.wobbles] == ["on", "off"]
    off = h.robot.wobbles[-1][2]
    move = "hold_for_handoff" if ending == "handoff" else "sleep"
    assert off <= h.robot.calls.index(move)
    assert not h.robot.wobbling


def test_switch_off_never_enables_even_with_gestures_on():
    h = chatting(speech_wobble=False)
    h.slot.stop("shutdown")
    h.tick()
    assert h.robot.wobbles == []


class SpeakingChat(FakeLiveChat):
    async def run(self, task_id, language):
        await self.start_speech_wobble("c9")
        return await super().run(task_id, language)


@pytest.mark.parametrize("ending", ["goodbye", "risk", "medicine", "patient_left", "stop", "error", "fallback"])
def test_live_endings_and_fallback_stop_once_before_following_moves(ending, monkeypatch, one_live_chat_only):
    monkeypatch.setattr(session_module, "speech_models_dir", lambda voice: "models")
    outcome = (RuntimeError("live failed") if ending == "error" else
               LiveOutcome("fallback" if ending == "fallback" else "ended", ending, "c9"))
    chat = SpeakingChat(outcome=outcome)
    h = Harness(live_task(reason="checkin"), voice=True, speaker=True, gestures=False, live_chat=chat.factory)
    if ending == "stop":
        chat.during = lambda: h.slot.stop("stop_all")
    h.find_patient()
    h.slot.fast_checkin = False   # exercise the centring goto on a fresh fallback chat too
    h.tick()
    changes = [change for change, _, _ in h.robot.wobbles]
    assert changes[:2] == ["on", "off"]
    if ending == "fallback":
        assert h.slot.chat_id == "c9" and changes == ["on", "off"]   # same conversation stays off after handover
    elif ending == "error":
        assert changes == ["on", "off", "on"]   # a new text conversation gets its own opening
        assert h.robot.wobbles[1][2] <= h.robot.calls.index("hold_head", h.robot.wobbles[0][2])
    h.slot.stop("shutdown")
    h.tick()
    assert not h.robot.wobbling
    assert h.robot.wobbles[-1][2] <= h.robot.calls.index("sleep")


@pytest.mark.parametrize("own_line", [False, True])
def test_real_live_player_enables_before_audio_and_disables_before_hardware_cleanup(own_line):
    async def scenario():
        c = Chat()
        c.robot.awake = True
        h = Harness(make_task([], reason="checkin", checkin=True), robot=c.robot, speech_wobble=True)
        h.slot.state = "CHECKIN"
        c.live.gestures = False
        c.live.start_speech_wobble = h.slot._start_speech_wobble
        c.live.stop_speech_wobble = h.slot._stop_speech_wobble
        push = c.robot.push_audio

        def checked_push(samples):
            if np.any(samples):
                assert c.robot.wobbling
            return push(samples)

        async def shutdown():
            assert not c.robot.wobbling
            c.robot.hold_head()

        c.robot.push_audio = checked_push
        c.live.hardware = types.SimpleNamespace(shutdown=shutdown)
        run = c.start()
        await c.ready(**({"speech_text": "Hello"} if own_line else {}))
        if not own_line:
            c.socket.serve(pcm(0.4))
        await until(lambda: c.robot.pushed)
        c.socket.serve({"type": "end", "reason": "goodbye"})
        await run
        assert [change for change, _, _ in c.robot.wobbles] == ["on", "off"]
        assert c.robot.wobbles[-1][2] <= c.robot.calls.index("hold_head")

    asyncio.run(scenario())


def test_cancelled_enable_is_drained_before_disable_and_sleep():
    async def scenario():
        h = Harness(make_task([], reason="checkin", checkin=True))
        h.robot.awake = True
        h.slot.state = "CHECKIN"
        entered, finish = asyncio.Event(), asyncio.Event()

        async def blocking(fn, *args):
            if fn.__name__ == "enable_speech_wobble":
                entered.set()
                await finish.wait()
            return fn(*args)

        h.slot.run_blocking = blocking
        start = asyncio.create_task(h.slot._start_speech_wobble("c9"))
        await entered.wait()
        start.cancel()
        await asyncio.gather(start, return_exceptions=True)
        stop = asyncio.create_task(h.slot._shutdown("shutdown", None))
        await asyncio.sleep(0)
        assert "sleep" not in h.robot.calls
        finish.set()
        await stop
        assert [change for change, _, _ in h.robot.wobbles] == ["on", "off"]
        assert h.robot.wobbles[-1][2] <= h.robot.calls.index("sleep")

    asyncio.run(scenario())


def test_settings_default_persistence_page_and_runner_wiring(tmp_path, monkeypatch):
    from medcare_reachy.settings_store import SettingsStore, SWITCHES, public_view
    from medcare_reachy.web import ConfigUpdate
    from medcare_reachy.bridge import runner as runner_module

    store = SettingsStore(tmp_path / "settings.json")
    assert "speech_wobble" in SWITCHES and store.load()["speech_wobble"] is True
    store.save({"app_url": "http://192.168.1.20:8001", "device_token": "rdv1.secret", "speech_wobble": False})
    assert public_view(SettingsStore(store.path).load())["speech_wobble"] is False
    assert ConfigUpdate(speech_wobble=False).model_dump()["speech_wobble"] is False
    with pytest.raises(ValueError):
        store.save({"speech_wobble": "no"})
    static = Path(__file__).resolve().parents[2] / "static"
    assert '<input name="speech_wobble" type="checkbox" checked>' in (static / "index.html").read_text("utf-8")
    script = (static / "main.js").read_text("utf-8")
    assert "form.speech_wobble.checked = config.speech_wobble !== false;" in script
    assert "speech_wobble: form.speech_wobble.checked," in script
    made = []

    class Spy:
        def __init__(self, task, **kwargs):
            made.append(kwargs)
            self.done, self.result = True, "completed"

    monkeypatch.setattr(runner_module, "SlotSession", Spy)
    for value in (True, False):
        runner = runner_module.Runner(app=None, robot=None, clips=None, stream=None, speech_wobble=value)
        asyncio.run(runner.run_slot(make_task([])))
    assert [kwargs["speech_wobble"] for kwargs in made] == [True, False]
