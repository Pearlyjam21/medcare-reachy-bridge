"""0.18.23: the confirmed wake owns one motion while the socket and microphone start independently.

Keep timing deterministic with gates instead of shortening real motor moves: a ready socket must be able to
carry the patient's words while both the wake and the subsequent head placement are still blocked.
"""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from medcare_reachy.bridge import media, session
from medcare_reachy.bridge.runner import Runner
from medcare_reachy.bridge.voice import WAKE_AUDIO_MAX_SECONDS
from medcare_reachy.bridge.wake import PreWake, WakeMove, WAKE_TASK_WAIT_SECONDS, WakeAnswer
from medcare_reachy.bridge.tests.fakes import FakeRobot, Harness, dose, make_task
from medcare_reachy.bridge.tests.test_chat_follow import GazeMini, with_library
from medcare_reachy.bridge.tests.test_gestures import awake
from medcare_reachy.bridge.tests.test_live import Chat, FakeSpeechStart, inline, pcm, until, speaker_time
from medcare_reachy.bridge.tests.test_session_wake import wake_task, WAKE_ACK
from medcare_reachy.bridge.tests.test_session_live import FakeLiveChat
from medcare_reachy.bridge.tests.test_wake import wake_call, UTTERANCE, idle_listener, Ear


@pytest.fixture(autouse=True)
def voice_detector(monkeypatch):
    monkeypatch.setattr(session, "speech_models_dir", lambda voice: Path("stt"))


def test_confirmed_answer_starts_motion_before_lease_and_wake_task_reuses_it():
    async def scenario():
        call, _, clock = wake_call()
        h = Harness(wake_task())
        moving, finish = asyncio.Event(), asyncio.Event()

        async def blocking(fn, *args):
            if fn == h.robot.wake:
                moving.set()
                await finish.wait()
            return fn(*args)

        runner = Runner(app=h.app, robot=h.robot, clips=h.clips, stream=h.stream,
                        run_blocking=blocking, clock=clock, wake=call, tick_seconds=0.001)
        assert await call.post(UTTERANCE) == "woke"
        await moving.wait()
        move = runner.prewake.current
        assert move.started_at == clock() and not move.task.done()
        clock.t += 0.9
        visit = asyncio.create_task(runner.run_slot(wake_task()))
        await until(lambda: runner.slot is not None and runner.slot.state == "CHECKIN")
        h.slot = runner.slot
        assert h.slot.state == "CHECKIN" and h.statuses() == ["searching", "in_progress"]
        assert not move.task.done()
        h.slot.stop("test")
        finish.set()
        await visit
        assert h.robot.calls.count("wake") == 1
        assert h.robot.calls.count("restore_media") == 1
        assert move.lease_at == clock()
        await runner.prewake.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("answer", [WakeAnswer(409, "busy"), WakeAnswer(422, "not_confirmed"),
                                     WakeAnswer(403, "refused"), WakeAnswer(429, "limited"),
                                     WakeAnswer(500, "error")])
def test_only_woke_starts_the_prewake(answer):
    async def scenario():
        call, _, _ = wake_call(*([answer] * 5))
        started = []
        call.on_woke = lambda: started.append(True)
        await call.post(UTTERANCE)
        assert started == []
    asyncio.run(scenario())


def test_unclaimed_wake_sleeps_once_and_a_late_lease_wakes_normally(caplog):
    async def scenario():
        h = Harness(wake_task())
        deadline = asyncio.Event()
        async def wait(seconds):
            assert seconds == WAKE_TASK_WAIT_SECONDS == 8.0
            await deadline.wait()
        prewake = PreWake(h.robot, inline, h.clock.monotonic, sleep=wait)
        prewake.start()
        move = prewake.current
        await move.wait()
        h.clock.t += 8.0
        deadline.set()
        await prewake.expiry
        assert h.robot.calls.count("sleep") == 1
        assert await prewake.take() is None
        await prewake.close()
        assert h.robot.calls.count("sleep") == 1
        await h.slot.tick()
        assert h.robot.calls.count("wake") == 2
    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert caplog.text.count("no task within 8.0 s after pre-wake") == 1


def test_lease_during_expiry_sleep_waits_for_sleep_before_waking():
    async def scenario():
        robot = FakeRobot()
        deadline, sleeping, rested = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def wait(seconds):
            await deadline.wait()
        async def blocking(fn, *args):
            if fn == robot.sleep:
                sleeping.set()
                await rested.wait()
            return fn(*args)
        prewake = PreWake(robot, blocking, sleep=wait)
        prewake.start()
        await prewake.current.wait()
        deadline.set()
        await sleeping.wait()
        lease = asyncio.create_task(prewake.take())
        await asyncio.sleep(0)
        assert not lease.done()
        rested.set()
        assert await lease is None
        assert robot.calls == ["restore_media", "wake", "sleep"]
    asyncio.run(scenario())


@pytest.mark.parametrize("task", [make_task([dose(1)], reason="upcoming"),
                                  {**make_task([dose(1)]), "medicine_wake": True},
                                  make_task([], reason="checkin", checkin=True)])
def test_every_slot_kind_reuses_a_completed_prewake(task):
    async def scenario():
        h = Harness(task)
        prewake = PreWake(h.robot, inline, h.clock.monotonic)
        prewake.start()
        await prewake.current.wait()
        h.slot.wake_move = await prewake.take()
        await h.slot.tick()
        assert h.robot.calls.count("wake") == 1
        if task.get("medicine_wake"):
            assert h.slot.state == "SEARCHING" and h.slot.doses
        elif task["reason"] == "checkin":
            assert h.slot.fast_checkin and h.slot.state == "ANNOUNCE"
            assert h.stream.attached is not None
        else:
            assert h.slot.state == "ANNOUNCE"
        await h.slot._stop_checkin_startup()
    asyncio.run(scenario())


def test_failed_prewake_is_not_retried_and_uses_the_session_error_path():
    async def scenario():
        h = Harness(wake_task())
        def failed():
            h.robot.calls.append("wake")
            raise RuntimeError("Motor communication error!")
        h.robot.wake = failed
        prewake = PreWake(h.robot, inline, h.clock.monotonic)
        prewake.start()
        await asyncio.gather(prewake.current.task, return_exceptions=True)
        h.slot.wake_move = await prewake.take()
        await h.slot.tick()
        assert h.slot.done and h.slot.result == "bridge_error"
        assert h.robot.calls.count("wake") == 1
        assert h.statuses()[-1] == "aborted"
    asyncio.run(scenario())


def test_ready_and_patient_audio_during_wake_ack_only_after_move_and_motion_after_placement(caplog):
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        chat.live._sleep = speaker_time(chat.clock)
        waking, wake_done, placing, placed = (asyncio.Event() for _ in range(4))
        async def blocking(fn, *args):
            if fn == chat.robot.wake:
                waking.set()
                await wake_done.wait()
            if fn == chat.robot.hold_head:
                placing.set()
                await placed.wait()
            return fn(*args)
        h = Harness(wake_task(), robot=chat.robot, voice=True, speaker=True,
                    live_chat=lambda *args: chat.live, run_blocking=blocking)
        started = []
        follower = SimpleNamespace(active=False, start=lambda: started.append("follow"))
        h.slot.chat_follow = follower
        h.slot._keep_chat_follow = lambda: None
        await h.slot.tick()
        await waking.wait()
        run = asyncio.create_task(h.slot.tick())
        await chat.ready(speech_text=WAKE_ACK)
        assert not h.slot.wake_move.task.done()
        assert chat.speaker.synthesised == [] and chat.robot.pushed == []
        assert not placing.is_set() and started == []
        chat.robot.mic.append((np.ones(1600, dtype=np.float32) * 0.25, 16000))
        await until(lambda: len(chat.socket.frames_sent()) >= 2)
        assert all(np.any(np.frombuffer(frame, dtype="<i2")) for frame in chat.socket.frames_sent())
        chat.socket.serve(pcm(0.2, 4000))
        await until(lambda: bool(chat.live._held_live))
        assert chat.robot.pushed == []
        wake_done.set()
        await placing.wait()
        await until(lambda: bool(chat.speaker.synthesised))
        assert not placed.is_set() and started == []
        chat.live._set_gesture("speak")
        assert "gesture:speak" not in chat.robot.calls
        placed.set()
        await h.slot.checkin_center
        assert started == ["follow"]
        chat.live._set_gesture("speak")
        assert "gesture:speak" in chat.robot.calls
        await until(lambda: h.slot.wake_move.ack_at is not None)
        chat.live.stop("goodbye")
        await run
        h.slot._finish("completed")
    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert caplog.text.count("[WAKE] timeline:") == 1


def test_wake_retains_all_audio_before_ready_including_listener_handover():
    async def scenario():
        chat = Chat()
        chat.live.wake = True
        first = np.ones(1600, dtype=np.float32) * 0.125
        second = np.ones(32000, dtype=np.float32) * 0.25
        chat.live.wake_audio = [(first, 16000)]
        chat.robot.mic.append((second, 16000))
        running = chat.start()
        await until(lambda: not chat.robot.mic)
        assert chat.socket.frames_sent() == []
        await chat.ready()
        await until(lambda: len(chat.socket.frames_sent()) == 52)
        samples = np.frombuffer(b"".join(chat.socket.frames_sent()), dtype="<i2")
        assert np.all(samples[:1600] == 4096) and np.all(samples[1600:] == 8192)
        assert chat.live.frames_dropped == 0
        chat.live.stop("test")
        await running
    asyncio.run(scenario())


def test_slow_ack_download_and_camera_do_not_delay_the_wake_socket():
    async def scenario():
        chat = Chat(speech_start=FakeSpeechStart())
        finish, camera, clip = asyncio.Event(), asyncio.Event(), asyncio.Event()
        h = Harness(wake_task(), robot=chat.robot, voice=True, speaker=True,
                    live_chat=lambda *args: chat.live)
        async def blocking(fn, *args):
            if fn == chat.robot.wake:
                await finish.wait()
            return fn(*args)
        async def fetch(*args):
            await clip.wait()
        original = h.app.monitor_start
        async def monitor(*args, **kwargs):
            await camera.wait()
            return await original(*args, **kwargs)
        h.slot.run_blocking, h.lines.fetch, h.app.monitor_start = blocking, fetch, monitor
        await h.slot.tick()
        running = asyncio.create_task(h.slot.tick())
        await chat.ready(speech_text=WAKE_ACK)
        assert not h.slot.wake_move.task.done() and not h.slot.wake_ack.done()
        assert h.stream.attached is None and not h.slot.checkin_camera.done()
        chat.live.stop("goodbye")
        await running
        finish.set()
        await h.slot._shutdown("test", status=None)
        assert h.robot.calls.count("wake") == 1 and h.robot.calls[-1] == "sleep"
        assert h.stream.attached is None   # cancellation cannot attach the early camera after shutdown
    asyncio.run(scenario())


def test_listener_hands_off_chunks_once_and_stops_buffering(tmp_path):
    voice, mic, _ = idle_listener(tmp_path, Ear())
    samples = np.ones(320, np.float32)
    voice.robot.get_audio = lambda: (samples, 16000)
    voice.begin_wake_audio()
    voice._read()
    voice.suspend()
    chunks = voice.take_wake_audio()
    assert len(chunks) == 1 and np.array_equal(chunks[0][0], samples)
    assert voice._read() is None and voice.take_wake_audio() == []
    voice.resume()
    voice._read()
    assert voice.take_wake_audio() == []


@pytest.mark.parametrize("lengths,rate,channels", [([16000] * 15, 16000, 1),
                                                   ([640] * 400, 16000, 1),
                                                   ([16000 * 20], 16000, 2),
                                                   ([24000 * 7, 24000 * 6], 24000, 2)])
def test_wake_audio_cap_keeps_only_the_newest_twelve_seconds(tmp_path, lengths, rate, channels):
    voice, _, _ = idle_listener(tmp_path, Ear())
    voice.begin_wake_audio()
    source = np.arange(sum(lengths), dtype=np.float32)
    if channels == 2:
        source = np.column_stack((source, -source))
    offset = 0
    for length in lengths:
        chunk = source[offset:offset + length]
        voice.robot.get_audio = lambda: (chunk, rate)
        voice._read()
        offset += length
        assert sum(len(samples) / hz for samples, hz in voice._wake_audio) <= WAKE_AUDIO_MAX_SECONDS + 1e-9
    retained = voice.take_wake_audio()
    assert WAKE_AUDIO_MAX_SECONDS == 12.0
    assert np.array_equal(np.concatenate([samples for samples, _ in retained]), source[-int(12 * rate):])
    assert voice._wake_audio is None and voice._wake_audio_seconds == 0
    assert all(samples.base is None for samples, _ in retained)   # discarded samples own no retained allocation


def test_wake_audio_cap_counts_duration_across_sample_rates_and_resets(tmp_path):
    voice, _, _ = idle_listener(tmp_path, Ear())
    voice.begin_wake_audio()
    for seconds, rate, value in ((8, 16000, 1), (7, 24000, 2)):
        voice.robot.get_audio = lambda: (np.full((seconds * rate, 2), value, np.float32), rate)
        voice._read()
    kept = voice.take_wake_audio()
    assert [(len(samples), rate) for samples, rate in kept] == [(5 * 16000, 16000), (7 * 24000, 24000)]
    voice.begin_wake_audio()
    voice.robot.get_audio = lambda: (np.ones(16000, np.float32), 16000)
    voice._read()
    voice.begin_wake_audio()   # a new upload replaces the old handover and its duration accounting
    voice._read()
    assert voice._wake_audio_seconds == 1.0 and len(voice.take_wake_audio()) == 1


@pytest.mark.parametrize("reason", ["live_off", "no_speech_model", "unsupported_live"])
def test_wake_text_chat_discards_the_listener_handover(tmp_path, monkeypatch, reason):
    async def scenario():
        voice, _, _ = idle_listener(tmp_path, Ear())
        h = Harness(wake_task(live=reason != "live_off"), speaker=True, live_chat=lambda *args: None)
        h.slot.voice = voice
        if reason == "no_speech_model":
            monkeypatch.setattr(session, "speech_models_dir", lambda voice: None)
        voice.begin_wake_audio()
        voice.robot.get_audio = lambda: (np.ones(320, np.float32), 16000)
        voice._read()
        await h.slot.tick()
        await h.slot.tick()
        assert h.app.named("conversation_start") and voice._wake_audio is None
        voice._read()
        assert voice._wake_audio is None
        await h.slot._shutdown("test", status=None)
    asyncio.run(scenario())


@pytest.mark.parametrize("ending", ["finish", "shutdown", "fail_closed"])
def test_wake_end_before_live_handover_discards_the_buffer(tmp_path, ending):
    async def scenario():
        voice, _, _ = idle_listener(tmp_path, Ear())
        h = Harness(wake_task())
        h.slot.voice = voice
        voice.begin_wake_audio()
        voice.robot.get_audio = lambda: (np.ones(320, np.float32), 16000)
        voice._read()
        def sleep():
            assert voice._wake_audio is None   # cleanup precedes even a slow sleep or network teardown
        h.robot.sleep = sleep
        if ending == "finish":
            h.slot._finish("test")
        elif ending == "shutdown":
            await h.slot._shutdown("test", status=None)
        else:
            await h.slot._fail_closed("test")
        assert voice._wake_audio is None
        voice._read()
        assert voice._wake_audio is None
    asyncio.run(scenario())


def test_woke_answer_while_runner_busy_discards_audio_without_prewake(tmp_path):
    async def scenario():
        voice, _, _ = idle_listener(tmp_path, Ear())
        call, _, clock = wake_call(listener=voice)
        h = Harness(wake_task())
        runner = Runner(app=h.app, robot=h.robot, clips=h.clips, stream=h.stream,
                        run_blocking=inline, voice=voice, wake=call, clock=clock)
        runner.slot = h.slot
        voice.robot.get_audio = lambda: (np.ones(320, np.float32), 16000)
        answer = call.app.wake
        async def confirmed(*args):
            voice._read()   # audio arrives while the HTTP confirmation is outstanding
            assert voice._wake_audio
            return await answer(*args)
        call.app.wake = confirmed
        assert await call.post(UTTERANCE) == "woke"
        assert voice._wake_audio is None and runner.prewake.current is None
        assert h.robot.calls == []
        voice._read()
        assert voice._wake_audio is None
    asyncio.run(scenario())


def test_wake_live_session_still_hands_buffered_audio_to_chat(tmp_path):
    async def scenario():
        voice, _, _ = idle_listener(tmp_path, Ear())
        chat = FakeLiveChat()
        h = Harness(wake_task(), speaker=True, live_chat=chat.factory)
        h.slot.voice = voice
        samples = np.arange(1600, dtype=np.float32)
        voice.begin_wake_audio()
        voice.robot.get_audio = lambda: (samples, 16000)
        voice._read()
        def during():
            assert voice._wake_audio is None and voice.suspended
            assert len(chat.wake_audio) == 1
            assert np.array_equal(chat.wake_audio[0][0], samples)
        chat.during = during
        await h.slot.tick()
        await h.slot.tick()
        assert chat.runs and voice._wake_audio is None
        await h.slot._shutdown("test", status=None)
    asyncio.run(scenario())


def test_stop_during_wake_waits_for_motion_before_sleep_and_says_nothing():
    async def scenario():
        h = Harness(wake_task())
        moving, finished = asyncio.Event(), asyncio.Event()
        async def blocking(fn, *args):
            if fn == h.robot.wake:
                moving.set()
                await finished.wait()
            return fn(*args)
        h.slot.run_blocking = blocking
        await h.slot.tick()
        await moving.wait()
        h.slot.stop("bridge_shutdown", abort=False)
        stop = asyncio.create_task(h.slot.tick())
        await asyncio.sleep(0)
        assert not stop.done() and "sleep" not in h.robot.calls
        assert not h.slot.wake_move.task.cancelled()
        finished.set()
        await stop
        assert h.robot.calls[-2:] == ["wake", "sleep"] and h.slot.done
    asyncio.run(scenario())


def test_expiry_during_wake_drains_the_worker_then_sleeps_once():
    async def scenario():
        robot = FakeRobot()
        moving, finished, expired = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def blocking(fn, *args):
            if fn == robot.wake:
                moving.set()
                await finished.wait()
            return fn(*args)
        prewake = PreWake(robot, blocking, sleep=lambda seconds: expired.wait())
        prewake.start()
        await moving.wait()
        expired.set()
        await until(lambda: prewake.current is None)
        assert "sleep" not in robot.calls
        finished.set()
        await prewake.expiry
        await prewake.close()
        assert robot.calls == ["restore_media", "wake", "sleep"]
    asyncio.run(scenario())


def test_server_motion_waits_for_placement_but_camera_requests_do_not():
    async def scenario():
        chat = Chat()
        finished = asyncio.Event()
        async def blocking(fn, *args):
            if fn == chat.robot.wake:
                await finished.wait()
            return fn(*args)
        chat.live.wake_move = WakeMove(chat.robot, blocking)
        placed, ran = [False], []
        chat.live.motion_ready = lambda: placed[0]
        async def request(name):
            ran.append(name)
        chat.live._start_request(request("goto"), motion=True)
        chat.live._start_request(request("camera"))
        await until(lambda: ran == ["camera"])
        finished.set()
        await chat.live.wake_move.wait()
        await asyncio.sleep(0)
        assert ran == ["camera"]
        placed[0] = True
        await until(lambda: ran == ["camera", "goto"])
    asyncio.run(scenario())


def test_flush_before_wake_finishes_cancels_ack_without_cancelling_motion():
    async def scenario():
        chat = Chat()
        finished = asyncio.Event()
        async def blocking(fn, *args):
            if fn == chat.robot.wake:
                await finished.wait()
            return fn(*args)
        chat.live.wake, chat.live.wake_move = True, WakeMove(chat.robot, blocking)
        running = chat.start()
        await chat.ready(speech_text=WAKE_ACK)
        chat.socket.serve({"type": "flush"})
        await until(lambda: chat.live._wake_opening is None)
        assert not chat.live.wake_move.task.cancelled()
        finished.set()
        await chat.live.wake_move.wait()
        chat.live.stop("test")
        await running
        assert chat.speaker.synthesised == [] and chat.robot.pushed == []
    asyncio.run(scenario())


def test_family_call_reuses_the_prewake_too():
    from medcare_reachy.bridge.tests.test_family_call import World

    async def scenario():
        world = World(live_audio=False)
        prewake = PreWake(world.robot, inline)
        prewake.start()
        await prewake.current.wait()
        world.session.prewake = await prewake.take()
        await world.session.run()
        assert world.robot.calls.count("wake") == 1
        assert world.robot.calls[-1] == "sleep"
    asyncio.run(scenario())


RACE = "Task failed with error: time value is out of range [0,1]"


@pytest.mark.parametrize("path", ["wake", "sleep"])
@pytest.mark.usefixtures("motor_fault_check_on")
def test_opaque_sdk_choreographies_keep_the_fault_latch_even_for_the_race(monkeypatch, path):
    mini = GazeMini()
    robot = awake(mini)
    now = [0.0]
    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: now[0]))
    def failed():
        now[0] += 100.0
        raise Exception(RACE)
    setattr(mini, "wake_up" if path == "wake" else "goto_sleep", failed)
    with pytest.raises(Exception, match="time value"):
        getattr(robot, path)()
    assert robot._motion_fault is not None


@pytest.mark.parametrize("path", ["set_head", "hold_head", "look_around", "emote", "play_move"])
@pytest.mark.parametrize("fraction,error,completed", [(0.9, RACE, True), (1.06, RACE, True),
                                                     (0.1, RACE, False),
                                                     (1.06, "Motor communication error!", False),
                                                     (1.06, RACE + " extra", False)])
@pytest.mark.usefixtures("motor_fault_check_on")
def test_goto_race_is_completion_only_at_the_end_of_its_actual_duration(monkeypatch, caplog, path,
                                                                      fraction, error, completed):
    mini = GazeMini()
    robot = with_library(awake(mini))
    now = [0.0]
    # Replace only this module's time object: the gesture thread and pytest retain their real clocks.
    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: now[0],
                                                     sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    original = mini.goto_target
    calls = []
    def goto(**target):
        calls.append(target)
        original(**target)
        if len(calls) == 1:
            now[0] += target["duration"] * fraction
            raise Exception(error)
    mini.goto_target = goto
    actions = {"set_head": lambda: robot.set_head(media.head_pose(45), duration=0.5),
               "hold_head": robot.hold_head, "look_around": lambda: robot.look_around(0),
               "emote": lambda: robot.goto(media.head_pose(45), duration=0.5),
               "play_move": lambda: robot.play_move("emotion", "downcast1", lambda: False)}
    if completed:
        answer = actions[path]()
        assert robot._motion_fault is None
        assert caplog.text.count("goto ended on the daemon end-of-move timing race; treated as completed") == 1
        if path == "play_move":
            assert answer == "completed" and mini.targets() and len(calls) == 2
        elif path == "set_head":
            assert answer is True and calls[0]["duration"] > 0.5   # the gentled duration, not the requested minimum
        elif path == "hold_head":
            assert robot._gestures._placed
    else:
        with pytest.raises(Exception, match="time value|Motor communication"):
            actions[path]()
        assert robot._motion_fault is not None
        assert len(calls) == 1
        assert "treated as completed" not in caplog.text
        assert robot.set_head(media.head_pose()) is False
