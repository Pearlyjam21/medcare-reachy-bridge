"""The Reachy card's microphone switch (quick fix 8 of 20 Oct 2026, CONTRACT8.md): the daemon's microphone volume
(reachy_mini 1.11 has no mute, only GET /api/volume/microphone/current and POST /api/volume/microphone/set), read at
every heartbeat and set to 0 while the heartbeat's answer says mic_muted. Since quick fix 9 (CONTRACT9.md) the card's
button also applies it at once (press), under the lock the heartbeat takes."""

import asyncio
import json
import socket
import time

import httpx
import pytest

from medcare_reachy.bridge import microphone as microphone_module
from medcare_reachy.bridge.media import ReachyRobot
from medcare_reachy.bridge.microphone import (CONTROL_PORT, DAEMON_TIMEOUT, DEFAULT_RESTORE_VOLUME,
                                              DaemonMicrophone, DaemonUnavailable, MicrophoneSwitch, control_url)
from medcare_reachy.settings_store import SettingsStore

LOGGER = microphone_module.__name__


async def inline(fn, *args):
    return fn(*args)


class Daemon:
    """The daemon's microphone volume; `fail` maps "volume" / "set_volume" to exceptions raised on successive calls."""

    def __init__(self, level=80):
        self.level = level
        self.calls = []
        self.fail = {"volume": [], "set_volume": []}
        self.hang = False   # volume() never answers

    async def volume(self):
        self.calls.append("volume")
        if self.hang:
            await asyncio.sleep(3600)
        if self.fail["volume"]:
            raise self.fail["volume"].pop(0)
        return self.level

    async def set_volume(self, volume):
        self.calls.append(("set", volume))
        if self.fail["set_volume"]:
            raise self.fail["set_volume"].pop(0)
        self.level = volume


class Memory:
    """The settings file's volume to restore, as SettingsStore.remember_mic_volume writes it."""

    def __init__(self):
        self.saved = []
        self.error = None

    def __call__(self, volume):
        if self.error is not None:
            raise self.error
        self.saved.append(volume)


def switch(daemon, remembered=None, memory=None, **kwargs):
    return MicrophoneSwitch(daemon, remembered=remembered, remember=memory, run_blocking=inline, **kwargs)


def beat(mic, muted):
    """One heartbeat: read the volume, then apply the answer's mic_muted (None: an older server sent none)."""
    async def run():
        volume = await mic.read()
        if muted is not None:
            await mic.apply(muted, volume)
        return volume
    return asyncio.run(run())


def lines(caplog, level):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelname == level]


# ── the daemon over HTTP ──
def test_the_daemon_is_the_robots_own_at_the_address_the_app_already_uses():
    assert ReachyRobot.attach(object()).daemon_url == "http://127.0.0.1:8000"
    assert ReachyRobot(host="reachy-mini.local").daemon_url == "http://reachy-mini.local:8000"
    assert DAEMON_TIMEOUT == 2.0


def test_the_daemon_microphone_reads_and_sets_the_volume():
    seen = []

    def handler(request):
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body, request.extensions["timeout"]["read"]))
        if request.method == "GET":
            return httpx.Response(200, json={"volume": 57, "platform": "Linux", "device": "Reachy Mini Audio"})
        return httpx.Response(200, json={"volume": body["volume"], "platform": "Linux", "device": "Reachy Mini Audio"})

    async def run():
        async with DaemonMicrophone("http://127.0.0.1:8000/", transport=httpx.MockTransport(handler)) as daemon:
            volume = await daemon.volume()
            await daemon.set_volume(0)
            return volume

    assert asyncio.run(run()) == 57
    assert seen == [("GET", "/api/volume/microphone/current", None, 2.0),
                    ("POST", "/api/volume/microphone/set", {"volume": 0}, 2.0)]


@pytest.mark.parametrize("answer", [
    httpx.Response(500, json={"detail": "Failed to get microphone volume"}),
    httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"}),
    httpx.Response(200, json=[57]),
    httpx.Response(200, json={"volume": "57"}),
    httpx.Response(200, json={"volume": True}),
    httpx.Response(200, json={"volume": 101}),
    httpx.Response(200, json={"volume": -1}),
    httpx.Response(200, json={}),
])
def test_an_answer_that_is_no_volume_from_0_to_100_is_a_failure(answer):
    async def run():
        async with DaemonMicrophone("http://d:8000", transport=httpx.MockTransport(lambda request: answer)) as daemon:
            await daemon.volume()

    with pytest.raises(Exception):
        asyncio.run(run())


def test_a_refused_set_is_a_failure():
    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(500, json={"detail": "Failed"}))
        async with DaemonMicrophone("http://d:8000", transport=transport) as daemon:
            await daemon.set_volume(0)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run())


# ── reading for the heartbeat ──
def test_the_heartbeats_volume_is_the_daemons_or_none_when_it_fails(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon = Daemon(level=64)
    mic = switch(daemon)
    assert beat(mic, None) == 64
    daemon.fail["volume"] = [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), ValueError("no volume")]
    assert [beat(mic, None) for _ in range(3)] == [None, None, None]
    assert beat(mic, None) == 64
    daemon.fail["volume"] = [httpx.ConnectError("refused")]
    assert beat(mic, None) is None
    # one WARNING per streak of failures, none for the reads that worked
    assert len(lines(caplog, "WARNING")) == 2 and lines(caplog, "INFO") == []
    assert "ConnectError" in lines(caplog, "WARNING")[0]


def test_the_volume_read_never_delays_the_heartbeat_beyond_its_timeout():
    daemon = Daemon()
    daemon.hang = True
    mic = switch(daemon, timeout=0.05)
    started = time.monotonic()
    assert beat(mic, None) is None
    assert time.monotonic() - started < 1.0


# ── the answer's mic_muted ──
def test_muted_remembers_the_volume_and_sets_0(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=80), Memory()
    mic = switch(daemon, memory=memory)
    beat(mic, True)
    assert daemon.calls == ["volume", ("set", 0)] and daemon.level == 0
    assert mic.restore_volume == 80 and memory.saved == [80]
    assert lines(caplog, "INFO") == ["microphone: muted (was 80)"]
    beat(mic, True)                                     # still muted, still 0: nothing to do
    assert daemon.calls == ["volume", ("set", 0), "volume"]
    assert memory.saved == [80] and len(lines(caplog, "INFO")) == 1


def test_while_muted_another_tool_raising_the_volume_is_set_back_to_0(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=80), Memory()
    mic = switch(daemon, memory=memory)
    beat(mic, True)
    daemon.level = 100                                  # e.g. Reachy Mini Control sets it
    beat(mic, True)
    assert daemon.calls[-2:] == ["volume", ("set", 0)] and daemon.level == 0
    # the volume to restore follows the latest volume above 0 seen while muted
    assert mic.restore_volume == 100 and memory.saved == [80, 100]
    assert lines(caplog, "INFO") == ["microphone: muted (was 80)",
                                     "microphone: set back to 0 (another tool raised it to 100)"]


def test_unmuted_restores_the_remembered_volume_and_forgets_it(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=45), Memory()
    mic = switch(daemon, memory=memory)
    beat(mic, True)
    beat(mic, False)
    assert daemon.calls == ["volume", ("set", 0), "volume", ("set", 45)] and daemon.level == 45
    assert mic.restore_volume is None and memory.saved == [45, None]
    assert lines(caplog, "INFO") == ["microphone: muted (was 45)", "microphone: restored to 45"]
    beat(mic, False)                                    # nothing remembered any more: left alone
    assert daemon.calls[-1] == "volume" and len(lines(caplog, "INFO")) == 2


def test_a_volume_the_app_did_not_mute_is_left_alone(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=30), Memory()
    mic = switch(daemon, memory=memory)
    beat(mic, False)                                    # on, and the app never muted it
    daemon.level = 0                                    # another tool set 0
    beat(mic, False)
    beat(mic, True)                                     # off while it is 0 already: the app did not mute it ...
    beat(mic, False)                                    # ... so it does not raise it either
    assert daemon.calls == ["volume"] * 4 and daemon.level == 0
    assert memory.saved == [] and lines(caplog, "INFO") == []


def test_an_older_server_without_mic_muted_changes_nothing():
    daemon, memory = Daemon(level=0), Memory()
    mic = switch(daemon, remembered=70, memory=memory)
    beat(mic, None)
    assert daemon.calls == ["volume"] and mic.restore_volume == 70 and memory.saved == []


def test_muted_while_the_volume_is_unknown_sets_0_and_restores_100_later(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=60), Memory()
    daemon.fail["volume"] = [httpx.ConnectError("refused")]
    mic = switch(daemon, memory=memory)
    beat(mic, True)
    assert daemon.calls == ["volume", ("set", 0)] and daemon.level == 0
    assert mic.restore_volume == DEFAULT_RESTORE_VOLUME == 100 and memory.saved == [100]
    assert lines(caplog, "INFO") == ["microphone: muted (was unknown; 100 is restored when it is switched on)"]
    beat(mic, False)
    assert daemon.level == 100 and memory.saved == [100, None]


def test_a_failed_set_is_tried_again_at_the_next_heartbeat_with_one_warning(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=80), Memory()
    daemon.fail["set_volume"] = [httpx.ReadTimeout("slow"), httpx.HTTPStatusError("500", request=None, response=None)]
    mic = switch(daemon, memory=memory)
    beat(mic, True)                                     # the set fails: the volume to restore is kept all the same
    beat(mic, True)                                     # fails again: no second WARNING
    assert daemon.level == 80 and mic.restore_volume == 80
    beat(mic, True)                                     # it works: the mute began now, not another tool
    assert daemon.level == 0 and memory.saved == [80]
    assert daemon.calls == ["volume", ("set", 0)] * 3
    assert len(lines(caplog, "WARNING")) == 1 and "ReadTimeout" in lines(caplog, "WARNING")[0]
    assert lines(caplog, "INFO") == ["microphone: muted (was 80)"]
    daemon.fail["set_volume"] = [httpx.ConnectError("refused")]
    beat(mic, False)                                    # the restore fails: kept, and asked again
    assert mic.restore_volume == 80 and daemon.level == 0
    beat(mic, False)
    assert daemon.level == 80 and mic.restore_volume is None and memory.saved == [80, None]
    assert len(lines(caplog, "WARNING")) == 2           # a new streak after the calls that worked
    assert lines(caplog, "INFO")[-1] == "microphone: restored to 80"


class LateDaemon(Daemon):
    """A daemon whose first `late` sets are taken but answered too late (the switch's timeout)."""

    def __init__(self, level=80, late=1):
        super().__init__(level)
        self.late = late

    async def set_volume(self, volume):
        self.calls.append(("set", volume))
        self.level = volume
        if self.late:
            self.late -= 1
            raise asyncio.TimeoutError()


def test_a_0_the_daemon_took_after_its_timeout_ends_the_failure_streak(caplog):
    """Review of quick fix 8: the next read shows the 0, so a later daemon outage gets a WARNING of its own."""
    caplog.set_level("INFO", logger=LOGGER)
    daemon = LateDaemon(level=80)
    mic = switch(daemon)
    beat(mic, True)                                     # taken, answered too late: one WARNING
    beat(mic, True)                                     # reads 0: muted, nothing to set
    assert daemon.calls == ["volume", ("set", 0), "volume"] and len(lines(caplog, "WARNING")) == 1
    daemon.fail["volume"] = [httpx.ConnectError("refused")] * 3
    for _ in range(3):
        beat(mic, True)                                 # the daemon is down: a new streak
    assert len(lines(caplog, "WARNING")) == 2 and "ConnectError" in lines(caplog, "WARNING")[1]


def test_a_restore_the_daemon_took_after_its_timeout_is_not_set_again_and_ends_the_streak(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = LateDaemon(level=0), Memory()
    mic = switch(daemon, remembered=80, memory=memory)
    beat(mic, False)                                    # 80 taken, answered too late: kept, one WARNING
    assert daemon.level == 80 and mic.restore_volume == 80
    beat(mic, False)                                    # reads 80: on already, forgotten without another set
    assert daemon.calls == ["volume", ("set", 80), "volume"] and mic.restore_volume is None and memory.saved == [None]
    daemon.fail["volume"] = [httpx.ConnectError("refused")]
    beat(mic, False)
    assert len(lines(caplog, "WARNING")) == 2


def test_switched_on_after_another_tool_raised_the_volume_keeps_that_volume(caplog):
    """Review of quick fix 8: muted from 50, another tool raised it to 90, and the card was switched on before a
    heartbeat set it back: the 90 stays (it was set back to 50 before), and the 50 is forgotten."""
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=50), Memory()
    mic = switch(daemon, memory=memory)
    beat(mic, True)
    daemon.level = 90
    beat(mic, False)
    assert daemon.calls == ["volume", ("set", 0), "volume"] and daemon.level == 90
    assert mic.restore_volume is None and memory.saved == [50, None]
    assert lines(caplog, "INFO") == ["microphone: muted (was 50)",
                                     "microphone: switched on; the volume is 90 already, so nothing is restored"]


def test_after_a_restart_a_0_that_never_took_is_logged_as_the_mute(caplog):
    """Review of quick fix 8: the 0 set before a restart failed, so the volume still reads the one remembered. That is
    this app's own mute, not another tool raising it."""
    caplog.set_level("INFO", logger=LOGGER)
    daemon = Daemon(level=50)
    mic = switch(daemon, remembered=50)
    beat(mic, True)
    assert daemon.level == 0 and mic.restore_volume == 50
    assert lines(caplog, "INFO") == ["microphone: muted (was 50)"]


def test_a_daemon_that_reads_but_refuses_every_set_warns_once(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon = Daemon(level=80)
    daemon.fail["set_volume"] = [httpx.HTTPStatusError("500", request=None, response=None)] * 5
    mic = switch(daemon)
    for _ in range(5):
        beat(mic, True)                                 # each read works, each set fails: still one streak
    assert len(lines(caplog, "WARNING")) == 1 and lines(caplog, "INFO") == []


def test_a_set_that_hangs_is_given_up_after_the_timeout():
    class Hanging(Daemon):
        async def set_volume(self, volume):
            self.calls.append(("set", volume))
            await asyncio.sleep(3600)

    daemon = Hanging(level=80)
    mic = switch(daemon, timeout=0.05)
    started = time.monotonic()
    beat(mic, True)
    assert time.monotonic() - started < 1.0 and daemon.calls == ["volume", ("set", 0)]


def test_a_settings_file_that_cannot_be_written_never_stops_the_mute(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=80), Memory()
    memory.error = OSError("read-only file system")
    mic = switch(daemon, memory=memory)
    beat(mic, True)
    assert daemon.level == 0 and mic.restore_volume == 80
    assert any("settings file" in line for line in lines(caplog, "WARNING"))
    beat(mic, False)
    assert daemon.level == 80 and mic.restore_volume is None


# ── a restart keeps the volume to restore ──
def test_after_a_restart_the_remembered_volume_is_restored(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    daemon = Daemon(level=72)
    beat(switch(daemon, remembered=store.load()["mic_restore_volume"], memory=store.remember_mic_volume), True)
    assert daemon.level == 0 and store.load()["mic_restore_volume"] == 72
    # the app restarts (a Save on the settings page, a reboot): a new switch from the settings file
    again = switch(daemon, remembered=store.load()["mic_restore_volume"], memory=store.remember_mic_volume)
    beat(again, True)                                   # still muted, still 0: nothing
    assert daemon.calls == ["volume", ("set", 0), "volume"]
    beat(again, False)
    assert daemon.level == 72 and store.load()["mic_restore_volume"] is None


# ── the Reachy card's button (quick fix 9, CONTRACT9.md): POST /api/microphone applies the switch at once ──
def press(mic, muted):
    return asyncio.run(mic.press(muted))


def test_the_buttons_press_applies_the_switch_at_once_both_ways(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=80), Memory()
    mic = switch(daemon, memory=memory)
    assert press(mic, True) == 0                        # the daemon's volume after the change
    assert daemon.calls == ["volume", ("set", 0), "volume"] and daemon.level == 0
    assert mic.restore_volume == 80 and memory.saved == [80]
    assert press(mic, False) == 80
    assert daemon.calls[3:] == ["volume", ("set", 80), "volume"] and daemon.level == 80
    assert mic.restore_volume is None and memory.saved == [80, None]
    assert lines(caplog, "INFO") == ["microphone: muted (was 80)",
                                     "microphone: off from the Reachy card's button (volume now 0)",
                                     "microphone: restored to 80",
                                     "microphone: on from the Reachy card's button (volume now 80)"]


def test_the_buttons_press_follows_the_heartbeats_rules():
    """The same code as the heartbeat: a 0 the app did not make is not its to raise, and a volume it did not mute is
    left alone."""
    daemon, memory = Daemon(level=0), Memory()
    mic = switch(daemon, memory=memory)
    assert press(mic, True) == 0 and press(mic, False) == 0
    assert daemon.calls == ["volume", "volume"] * 2 and memory.saved == []
    daemon.level = 35
    assert press(mic, False) == 35 and daemon.calls[-2:] == ["volume", "volume"]


def test_a_press_the_daemon_cannot_take_is_daemon_unavailable_and_the_next_heartbeat_applies_it(caplog):
    caplog.set_level("INFO", logger=LOGGER)
    daemon, memory = Daemon(level=80), Memory()
    mic = switch(daemon, memory=memory)
    daemon.fail["volume"] = [httpx.ConnectError("refused")]
    with pytest.raises(DaemonUnavailable):              # the volume can't be read: nothing is set
        press(mic, True)
    assert daemon.calls == ["volume"] and daemon.level == 80 and memory.saved == []
    daemon.fail["set_volume"] = [httpx.ReadTimeout("slow")]
    with pytest.raises(DaemonUnavailable):              # the 0 is refused: the volume to restore is kept for the retry
        press(mic, True)
    assert daemon.level == 80 and mic.restore_volume == 80 and memory.saved == [80]
    beat(mic, True)                                     # the next heartbeat applies the switch
    assert daemon.level == 0 and lines(caplog, "INFO") == ["microphone: muted (was 80)"]
    assert len(lines(caplog, "WARNING")) == 2           # the read's streak, then the set's


def test_a_press_whose_last_read_fails_answers_no_volume():
    class Flaky(Daemon):
        async def set_volume(self, volume):
            await super().set_volume(volume)
            self.fail["volume"] = [httpx.ReadTimeout("slow")]

    daemon = Flaky(level=80)
    mic = switch(daemon)
    assert press(mic, True) is None and daemon.level == 0 and mic.restore_volume == 80


def test_a_heartbeat_that_read_before_a_press_applies_nothing():
    """Its reading, and maybe its answer (read on the server before the press's PATCH committed), are older than the
    press. Applied, its "on" would forget the press's volume to restore while the daemon is at 0, and the microphone
    would then never be raised again."""
    daemon, memory = Daemon(level=80), Memory()
    mic = switch(daemon, memory=memory)

    async def run():
        volume = await mic.read()                       # the heartbeat reads 80 and sends it ...
        await mic.press(True)                           # ... the card's button meanwhile: off at once ...
        await mic.apply(False, volume)                  # ... and the heartbeat's answer is older than that press

    asyncio.run(run())
    assert daemon.calls == ["volume", "volume", ("set", 0), "volume"]
    assert daemon.level == 0 and mic.restore_volume == 80 and memory.saved == [80]
    beat(mic, True)                                     # the next heartbeat: off, as the server now says
    beat(mic, False)                                    # switched on later: the volume comes back
    assert daemon.level == 80 and mic.restore_volume is None


class GatedDaemon(Daemon):
    """A daemon whose calls wait for `gate`, noting when two of them run at once."""

    def __init__(self, level=80):
        super().__init__(level)
        self.gate = asyncio.Event()
        self.running = 0
        self.overlapped = False

    async def _gated(self, call):
        self.running += 1
        self.overlapped |= self.running > 1
        try:
            await self.gate.wait()
            return await call
        finally:
            self.running -= 1

    async def volume(self):
        return await self._gated(super().volume())

    async def set_volume(self, volume):
        return await self._gated(super().set_volume(volume))


async def settle():
    for _ in range(10):
        await asyncio.sleep(0)


def test_a_press_waits_for_the_heartbeats_daemon_call_in_progress():
    async def run():
        daemon = GatedDaemon(level=80)
        mic = switch(daemon, timeout=5)
        heartbeat = asyncio.create_task(mic.read())     # its GET waits for the daemon
        await settle()
        button = asyncio.create_task(mic.press(True))
        await settle()
        assert daemon.running == 1                      # the press waits for the lock, not beside the read
        daemon.gate.set()
        assert await heartbeat == 80 and await button == 0
        assert not daemon.overlapped and daemon.calls == ["volume", "volume", ("set", 0), "volume"]

    asyncio.run(run())


def test_a_heartbeat_waits_for_a_press_in_progress():
    async def run():
        daemon = GatedDaemon(level=80)
        mic = switch(daemon, timeout=5)
        button = asyncio.create_task(mic.press(True))
        await settle()
        heartbeat = asyncio.create_task(mic.read())
        await settle()
        assert daemon.running == 1
        daemon.gate.set()
        assert await button == 0 and await heartbeat == 0
        await mic.apply(True, 0)                        # read after the press: applied (muted already: nothing to do)
        assert not daemon.overlapped and daemon.calls == ["volume", ("set", 0), "volume", "volume"]
        assert mic.restore_volume == 80

    asyncio.run(run())


# ── the control address the heartbeat sends (quick fix 9) ──
class Probe:
    """The socket module for control_url: a UDP socket's connect sends no packet, and getsockname gives the local
    address the robot's routing chose toward that host."""

    AF_INET, SOCK_DGRAM = socket.AF_INET, socket.SOCK_DGRAM

    def __init__(self, local="192.168.137.104", error=None):
        self.local, self.error = local, error
        self.made, self.connected = [], []

    def socket(self, family, kind):
        self.made.append((family, kind))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def connect(self, address):
        self.connected.append(address)
        if self.error is not None:
            raise self.error

    def getsockname(self):
        return self.local, 50123


def test_the_control_address_is_this_robots_lan_ipv4_toward_the_server(monkeypatch):
    probe = Probe()
    monkeypatch.setattr(microphone_module, "socket", probe)
    assert CONTROL_PORT == 8042
    assert control_url("http://192.168.137.1:8001") == "http://192.168.137.104:8042"
    assert control_url("http://laptop.local") == "http://192.168.137.104:8042"
    assert probe.made == [(socket.AF_INET, socket.SOCK_DGRAM)] * 2
    assert probe.connected == [("192.168.137.1", 8001), ("laptop.local", 80)]


@pytest.mark.parametrize("server, local, error", [
    (None, "192.168.137.104", None),                           # no server address yet
    ("", "192.168.137.104", None),
    ("not a url", "192.168.137.104", None),
    ("http://192.168.137.1:99999", "192.168.137.104", None),   # no valid port
    ("http://nowhere.invalid:8001", "192.168.137.104", socket.gaierror("no such name")),
    ("http://192.168.137.1:8001", "192.168.137.104", OSError("Network is unreachable")),
    ("http://192.168.137.1:8001", "0.0.0.0", None),            # no route chosen
    ("http://127.0.0.1:8001", "127.0.0.1", None),              # a server on the robot itself: no LAN address
])
def test_no_control_address_when_it_cannot_be_found(monkeypatch, server, local, error):
    monkeypatch.setattr(microphone_module, "socket", Probe(local=local, error=error))
    assert control_url(server) is None


def test_a_loopback_server_gives_no_control_address_with_a_real_socket():
    assert control_url("http://127.0.0.1:8001") is None
