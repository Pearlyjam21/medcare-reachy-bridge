import ast
import asyncio
import json
from pathlib import Path

import numpy as np

from medcare_reachy.bridge.live import FRAME_SAMPLES, LIVE, SAY, STILL
from medcare_reachy.bridge.live_listening import LiveListening, STATE_INTERVAL_SECONDS
from medcare_reachy.bridge.tests.test_live import Chat, FakeSpeechStart, delta


def test_echo_only_is_removed_and_double_talk_survives():
    rng = np.random.default_rng(42)
    listening = LiveListening()
    listening.enabled = True
    reference = rng.integers(-20000, 20000, FRAME_SAMPLES * 6, dtype=np.int16)
    listening.played(reference)
    # An arbitrary acoustic delay and -18 dB residual, as measured on this robot.
    echo = reference[137:137 + FRAME_SAMPLES].astype(float) * 10 ** (-18 / 20)
    cleaned = listening.clean(echo.astype('<i2'))
    assert np.sqrt(np.mean(cleaned.astype(float) ** 2)) < 2
    voice = rng.normal(0, 1500, FRAME_SAMPLES)
    mixed = listening.clean((echo + voice).astype('<i2')).astype(float)
    assert np.corrcoef(mixed, voice)[0, 1] > 0.95
    assert np.sqrt(np.mean(mixed ** 2)) > 1000


def test_no_reference_and_unrelated_patient_are_preserved():
    rng = np.random.default_rng(4)
    listening = LiveListening()
    frame = rng.integers(-5000, 5000, FRAME_SAMPLES, dtype=np.int16)
    assert listening.clean(frame) is frame  # legacy server
    listening.enabled = True
    np.testing.assert_array_equal(listening.clean(frame), frame)
    listening.played(rng.integers(-10000, 10000, FRAME_SAMPLES * 4, dtype=np.int16))
    np.testing.assert_array_equal(listening.clean(frame), frame)


def test_state_transitions_heartbeat_and_protected_flush():
    listening = LiveListening()
    assert listening.state(True, 0) is None
    assert not listening.may_flush(False)
    listening.enabled = True
    assert listening.state(True, 0) == {'type': 'speech_state', 'speaking': True}
    assert listening.state(True, STATE_INTERVAL_SECONDS / 2) is None
    assert listening.state(True, STATE_INTERVAL_SECONDS)['speaking']
    assert listening.state(False, STATE_INTERVAL_SECONDS)['speaking'] is False
    assert listening.state(False, STATE_INTERVAL_SECONDS * 2) is None
    assert listening.may_flush(False) and not listening.may_flush(True)


def test_negotiated_patient_can_signal_over_live_playback_and_flush_clears_sdk():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        live = chat.live
        live._socket = chat.socket
        await live._control(json.dumps({'type': 'ready', 'conversation_id': 'test', 'barge_in': True}))
        live._after_block(np.zeros(FRAME_SAMPLES, dtype='<i2'), LIVE)
        live._sound_at = chat.clock.monotonic()
        live.player.add_live(delta(), live.clock())
        await live._listen(np.full(FRAME_SAMPLES, 20000, dtype='<i2'))
        assert {'type': 'speech'} in chat.sent()
        assert {'type': 'speech_state', 'speaking': True} in chat.sent()
        await live._control(json.dumps({'type': 'flush', 'reason': 'barge_in'}))
        assert not live.player.has(LIVE) and live._cleared
    asyncio.run(scenario())


def test_barge_in_ack_never_flushes_relay_or_help_line():
    async def scenario():
        for kind in (SAY, STILL):
            chat = Chat(speech_start=FakeSpeechStart())
            live = chat.live
            live._socket = chat.socket
            live._listening.enabled = True
            live._after_block(np.full(FRAME_SAMPLES, 1000, dtype='<i2'), kind)
            assert not live._hearing()
            await live._control(json.dumps({'type': 'flush', 'reason': 'barge_in'}))
            assert not live._cleared
    asyncio.run(scenario())


def test_fast_restart_sends_onset_before_state_and_legacy_keeps_its_gap():
    async def scenario():
        for enabled in (False, True):
            chat = Chat(speech_start=FakeSpeechStart())
            live = chat.live
            live._socket = chat.socket
            live._listening.enabled = enabled
            for level in (20000, 0, 20000):
                await live._listen(np.full(FRAME_SAMPLES, level, dtype='<i2'))
            events = [m for m in chat.sent() if m['type'] in ('speech', 'speech_state')]
            if enabled:
                assert events == [
                    {'type': 'speech'}, {'type': 'speech_state', 'speaking': True},
                    {'type': 'speech_state', 'speaking': False},
                    {'type': 'speech'}, {'type': 'speech_state', 'speaking': True}]
            else:
                assert events == [{'type': 'speech'}]
    asyncio.run(scenario())


def test_delayed_filtered_echo_with_simultaneous_voice():
    rng = np.random.default_rng(21)
    listening = LiveListening()
    listening.enabled = True
    reference = rng.integers(-16000, 16000, FRAME_SAMPLES * 8, dtype=np.int16)
    listening.played(reference)
    acoustic = np.convolve(reference.astype(float), [0.02, 0.10, -0.03], mode='same')
    echo = acoustic[513:513 + FRAME_SAMPLES]
    voice = rng.normal(0, 500, FRAME_SAMPLES)
    residual = listening.clean(echo.astype('<i2')).astype(float)
    mixed = listening.clean((echo + voice).astype('<i2')).astype(float)
    assert np.sqrt(np.mean(residual ** 2)) < 100
    assert np.corrcoef(mixed, voice)[0, 1] > .9
    assert np.sqrt(np.mean(mixed ** 2)) > 400


def test_cleaned_pcm_is_what_uplink_and_vad_receive():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        live = chat.live
        live._socket = chat.socket
        live._listening.enabled = True
        rng = np.random.default_rng(5)
        ref = rng.integers(-18000, 18000, FRAME_SAMPLES, dtype=np.int16)
        live._listening.played(ref)
        live._mic_frames.append((ref.astype(float) * 0.125).astype('<i2'))
        task = asyncio.create_task(live._mic_send())
        for _ in range(20):
            await asyncio.sleep(0)
            if live.frames_sent:
                break
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        sent = np.frombuffer(chat.socket.frames_sent()[0], dtype='<i2')
        assert np.max(np.abs(sent)) < 3
        assert {'type': 'speech'} not in chat.sent()
    asyncio.run(scenario())


def test_live_listening_has_one_owner():
    root = Path(__file__).resolve().parents[1]
    owner = 'medcare_reachy/bridge/live_listening.py'
    for path in (root / 'medcare_reachy').rglob('*.py'):
        if 'tests' in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'speech_state':
                assert path.relative_to(root).as_posix() == owner, f'second speech-state owner: {path}'
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'clean':
                receiver = ast.unparse(node.func.value)
                if 'echo' in receiver.lower() and path.name != 'petting.py':
                    assert path.relative_to(root).as_posix() in {owner, 'medcare_reachy/bridge/live.py'}
    tree = ast.parse((root / 'medcare_reachy/bridge/live.py').read_text(encoding='utf-8'))
    methods = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert '_listening.clean' in ast.unparse(methods['_mic_send'])
    assert '_listening.played' in ast.unparse(methods['_after_block'])
    assert '_listening.state' in ast.unparse(methods['_listen'])
    assert '_listening.onset_due' in ast.unparse(methods['_listen'])
