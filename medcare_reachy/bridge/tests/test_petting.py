import math
import asyncio
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from medcare_reachy.bridge.media import ReachyRobot
from medcare_reachy.bridge.petting import DURATION, PettingReaction, RubbingDetector, antenna_offsets
from medcare_reachy.service import BridgeService, ServiceBusy


def detected(samples):
    detector = RubbingDetector()
    return any(detector.feed(chunk) for chunk in np.array_split(samples, max(1, len(samples) // 320)))


def test_room_noise_alone_does_not_trigger():
    rng = np.random.default_rng(5)
    assert not detected(rng.normal(0, 0.002, 16000 * 4))


def test_silence_and_a_single_click_do_not_trigger():
    samples = np.zeros(16000 * 4)
    samples[32000] = 0.9
    assert not detected(samples)


def test_harmonic_sound_does_not_trigger():
    t = np.arange(16000 * 3) / 16000
    tone = 0.015 * np.sin(2 * math.pi * 220 * t) + 0.005 * np.sin(2 * math.pi * 440 * t)
    assert not detected(np.concatenate((np.zeros(16000), tone)))


def test_sustained_broadband_rubbing_above_room_floor_triggers():
    rng = np.random.default_rng(9)
    quiet = rng.normal(0, 0.0001, 16000 * 2)
    rubbing = rng.normal(0, 0.008, 8000)
    assert detected(np.concatenate((quiet, rubbing)))


def test_happy_motion_starts_and_ends_at_rest_with_bounded_antennas():
    assert antenna_offsets(0) == antenna_offsets(DURATION) == (0, 0)
    for t in np.linspace(0, DURATION, 300):
        right, left = antenna_offsets(t)
        assert abs(right) <= math.radians(10) and left == -right


def robot(**changes):
    result = ReachyRobot.__new__(ReachyRobot)
    result._motion_fault = None
    result._dancing = False
    result._gestures = SimpleNamespace(moving=False)
    result._daemon_fault = lambda: False
    result._motors_enabled = lambda: True
    result._mini = SimpleNamespace(get_current_joint_positions=lambda: ([], [0.1, -0.1]),
                                   set_target=lambda **kw: result.targets.append(kw))
    result.targets = []
    for name, value in changes.items():
        setattr(result, name, value)
    return result


def test_reaction_commands_only_antennas_without_head_or_body_targets():
    r = robot()
    assert r.petting_antennas() == (0.1, -0.1)
    assert r.petting_antennas((0.2, -0.2))
    assert r.targets == [{"antennas": [0.2, -0.2]}]


@pytest.mark.parametrize("changes", [
    {"_motion_fault": "fault"}, {"_dancing": True},
    {"_gestures": SimpleNamespace(moving=True)}, {"_motors_enabled": lambda: False},
    {"_daemon_fault": lambda: True},
])
def test_motion_fault_off_motors_and_other_motion_refuse_petting(changes):
    r = robot(**changes)
    assert r.petting_antennas() is None
    assert not r.petting_antennas((0.2, -0.2))
    assert r.targets == []


def test_full_reaction_sends_nonzero_targets_then_restores_and_reports_measured_motion(monkeypatch, caplog):
    now = [0.0]
    original_sleep = asyncio.sleep

    async def sleep(seconds):
        now[0] += seconds
        await original_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    r = robot()
    baseline = (0.1, -0.1)
    r._mini.get_current_joint_positions = lambda: ([], r.targets[-1]["antennas"] if r.targets else baseline)
    async def run_reaction():
        reaction = PettingReaction(r, lambda: True, clock=lambda: now[0])
        with caplog.at_level(logging.INFO):
            await reaction._wiggle()

    asyncio.run(run_reaction())
    assert len(r.targets) >= 40
    assert max(abs(t["antennas"][0] - baseline[0]) for t in r.targets) > math.radians(8)
    assert r.targets[-1] == {"antennas": list(baseline)}
    assert "reaction finished" in caplog.text and "measured span" in caplog.text


@pytest.mark.parametrize("allowed", [False, True])
def test_manual_calibration_respects_idle_permission_and_runs_on_bridge_loop(allowed):
    service = BridgeService.__new__(BridgeService)
    service._lock = threading.Lock()
    calls = []
    start = lambda: None
    service._runner = SimpleNamespace(petting=SimpleNamespace(allowed=lambda: allowed, _start=start))
    service._loop = SimpleNamespace(call_soon_threadsafe=calls.append)
    if allowed:
        assert service.petting_test() == {"status": "started"}
        assert calls == [start]
    else:
        with pytest.raises(ServiceBusy):
            service.petting_test()
        assert not calls
