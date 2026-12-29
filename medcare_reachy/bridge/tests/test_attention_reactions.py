"""小慈's little reactions to side talk and its bystander posture (0.15.1): the server's attention gate sends `react`
and `footing` (MedAiCarePlus services/attention.py) to a robot that announces them in `start`. The patterns
(bridge/gestures.py pulse_pattern, footing_pattern) start and end at rest and stay within LIMITS; the stream plays a
reaction on its own and holds or lifts the posture; the live chat obeys only with the check-in gestures switch on and
never while Reachy speaks, and lifts the posture when the chat ends."""

import ast
from pathlib import Path

import numpy as np
import pytest

from medcare_reachy.bridge import gestures, live
from medcare_reachy.bridge.gestures import LIMITS, MODES, PULSE_SECONDS, PULSES, Pose, footing_pattern, mix, pulse_pattern
from medcare_reachy.bridge.tests.test_expression import Script, wait_for
from medcare_reachy.bridge.tests.test_live import Chat, run, until


def test_each_reaction_starts_and_ends_at_rest_and_stays_within_the_limits():
    for variant in PULSES:
        duration = PULSE_SECONDS[variant]
        assert pulse_pattern(variant, 0.0) == pytest.approx(Pose())
        assert pulse_pattern(variant, duration) == Pose() and pulse_pattern(variant, -0.1) == Pose()
        assert max(max(abs(v) for v in pulse_pattern(variant, t))
                   for t in np.arange(0.0, duration, 0.02)) > 2.0                         # it does move
        for t in np.arange(0.0, duration, 0.02):
            pose = mix({"think": 0.0, "speak": 1.0}, t, extras=(pulse_pattern(variant, t),))
            for name, value in pose._asdict().items():
                assert abs(value) <= LIMITS[name], (variant, name, t)
    with pytest.raises(ValueError):
        pulse_pattern("dance", 0.1)


def test_the_bystander_posture_turns_toward_the_side_lowers_a_touch_and_relaxes_the_antennas():
    left, right, ahead = footing_pattern(-1), footing_pattern(1), footing_pattern(0)
    assert left.yaw < 0 < right.yaw and ahead.yaw == 0
    assert ahead.pitch > 0 and ahead.right > 0 > ahead.left                              # down a touch, relaxed
    assert all(abs(value) <= LIMITS[name] for name, value in mix(dict.fromkeys(MODES, 0.0), 0.0,
                                                                  extras=(right,))._asdict().items())


def test_gesture_vocabularies_have_one_owner():
    assert live.REACTIONS is gestures.PULSES and live.FEATURES == ("react", "footing", live.FEATURE, "family_answer")
    owner = Path(gestures.__file__).resolve()
    root = owner.parents[1]
    duplicates = []
    for path in sorted(root.rglob("*.py")):
        if path.resolve() == owner:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                elements = node.elts
            elif isinstance(node, ast.Dict):
                elements = node.keys
            else:
                continue
            words = {item.value for item in elements
                     if isinstance(item, ast.Constant) and isinstance(item.value, str)}
            for name in ("PULSES", "AFFECTS"):
                if set(getattr(gestures, name)) <= words:
                    duplicates.append(f"{path.relative_to(root)}:{node.lineno}: {name}")
    assert not duplicates, "Gesture vocabulary outside gestures.py: " + "; ".join(duplicates)


def test_a_reaction_plays_on_its_own_and_the_stream_comes_back_to_rest():
    script = Script([])
    script.stream.pulse("bob")
    assert wait_for(lambda: not script.stream.moving, 5.0)
    sent = script.sent
    assert sent[0][1] == pytest.approx(Pose()) and sent[-1][1] == Pose()
    assert any(abs(pose.pitch) > 1.0 for _, pose in sent)
    assert sent[-1][0] <= PULSE_SECONDS["bob"] + 0.2


def test_the_bystander_posture_holds_until_lifted_then_fades_out():
    script = Script([])
    script.stream.set_footing(1)
    assert wait_for(lambda: script.t >= 3.0, 5.0)
    held = [pose for t, pose in script.sent if 2.0 <= t < 3.0]
    assert held and all(pose.yaw > 3.0 and pose.right > 4.0 for pose in held)
    script.stream.set_footing(None)
    assert wait_for(lambda: not script.stream.moving, 5.0)
    assert script.sent[-1][1] == Pose()


def test_nothing_moves_before_the_robot_is_placed():
    sent = []
    stream = gestures.Gestures(sent.append, clock=lambda: 0.0, sleep=lambda s: None)
    stream.pulse("giggle")
    stream.set_footing(0)
    assert not stream.moving and sent == []
    with pytest.raises(ValueError):
        stream.pulse("dance")
    with pytest.raises(ValueError):
        stream.set_footing(2)


def test_the_robot_announces_react_and_footing_in_its_start():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        start = next(m for m in chat.sent() if m["type"] == "start")
        assert start["features"] == list(live.FEATURES) and start["bridge_version"] == live.__version__
        chat.socket.serve({"type": "end", "reason": "finished"})
        await task
    run(scenario)


def test_the_live_chat_reacts_and_takes_the_bystander_posture_then_lifts_it_at_the_end():
    async def scenario():
        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "footing", "state": "side", "side": -1})
        chat.socket.serve({"type": "react", "kind": "laugh", "variant": "giggle"})
        chat.socket.serve({"type": "react", "kind": "laugh", "variant": "fireworks"})   # unknown: nothing
        chat.socket.serve({"type": "footing", "state": "engaged"})
        chat.socket.serve({"type": "footing", "state": "side", "side": 7})               # a bad side: no turn
        await until(lambda: chat.robot.calls.count("footing:0") == 1)
        chat.socket.serve({"type": "end", "reason": "finished"})
        await task
        calls = [call for call in chat.robot.calls if call.startswith(("react", "footing"))]
        assert calls == ["footing:-1", "react:giggle", "footing:None", "footing:0", "footing:None"]
    run(scenario)


def test_no_reaction_with_the_gestures_switch_off_or_while_reachy_speaks():
    async def scenario():
        chat = Chat()
        chat.live.gestures = False
        task = chat.start()
        await chat.ready()
        chat.socket.serve({"type": "react", "variant": "bob"})
        chat.socket.serve({"type": "footing", "state": "side", "side": 0})
        chat.socket.serve({"type": "end", "reason": "finished"})
        await task
        assert not any(call.startswith(("react", "footing")) for call in chat.robot.calls)

        chat = Chat()
        task = chat.start()
        await chat.ready()
        chat.live._sound_at = chat.clock.monotonic()      # Reachy's voice just went to the speaker
        chat.socket.serve({"type": "react", "variant": "bob"})
        chat.socket.serve({"type": "end", "reason": "finished"})
        await task
        assert "react:bob" not in chat.robot.calls
    run(scenario)
