"""The Reachy card's microphone switch (quick fix 8 of 20 Oct 2026): 「機器人麥克風」, off = Reachy hears nothing.

Reachy Mini's daemon (reachy_mini 1.11) has no mute, only a microphone volume: GET /api/volume/microphone/current
answers {"volume": 0-100, "platform", "device"} and POST /api/volume/microphone/set takes {"volume": 0-100} (through
PipeWire, the card's 'Headset Capture Volume'). At 0 the ALSA source this app records from goes silent (measured on
the robot: RMS 1791 -> 1.1). Reachy Mini Control sets this volume too.

Each heartbeat reads the volume (`MicrophoneSwitch.read`, sent as `microphone_volume`) and hands the answer's
`mic_muted` to `MicrophoneSwitch.apply`:
- true: a volume above 0 is remembered as the volume to restore (in the settings file, so a restart keeps it) and set
  to 0, at every heartbeat while muted, so another tool raising it is set back; an unknown volume (the read failed)
  is set to 0 too and DEFAULT_RESTORE_VOLUME is remembered;
- false: only when the app itself muted it (a volume to restore is remembered) the volume goes back to it and is
  forgotten; a volume above 0 already (another tool raised it meanwhile) stays as it is and the remembered one is
  forgotten; a volume the app did not mute is left alone;
- missing (an older server): nothing changes.
A daemon call that fails never stops the heartbeat: it is tried again at the next one.

Quick fix 9 (21 Oct 2026): the card's button applies the switch at once. Every heartbeat also sends `control` (the
address from `control_url` and the key the app made at start), and the server calls POST /api/microphone there
(web.py) right after the button's PATCH: `MicrophoneSwitch.press`, the same rules under the one lock the heartbeat
takes. The heartbeat's mic_muted stays the fallback and the enforcement.
"""

import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)

DAEMON_TIMEOUT = 2.0           # seconds for each daemon call in all: the heartbeat waits at most this long for the volume
DEFAULT_RESTORE_VOLUME = 100   # restored after a mute that began while the volume could not be read
CURRENT_PATH = "/api/volume/microphone/current"
SET_PATH = "/api/volume/microphone/set"
CONTROL_PORT = 8042            # the app's settings server (main.py custom_app_url), which serves POST /api/microphone


def control_url(server_url: str | None) -> str | None:
    """Where the server reaches this app's POST /api/microphone: http://<this robot's LAN IPv4 toward the server>:8042,
    the local address of a UDP socket connected to the server's host (a UDP connect sends no packet). None when it
    can't be found: no server address, a host that does not resolve to IPv4 or has no route, or a loopback or
    unspecified address (a server on the robot itself). A host name may need a DNS lookup: the caller bounds it."""
    try:
        parts = urlsplit(server_url or "")
        host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
        if not host:
            return None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((host, port))
            address = ipaddress.ip_address(probe.getsockname()[0])
    except (OSError, ValueError):   # socket.gaierror is an OSError; a port out of range is a ValueError
        return None
    if address.is_loopback or address.is_unspecified:
        return None
    return f"http://{address}:{CONTROL_PORT}"


class DaemonUnavailable(RuntimeError):
    """The button's press could not be applied: the daemon's volume could not be read, or a set it needed failed."""


class DaemonMicrophone:
    """The daemon's microphone volume over HTTP. volume() and set_volume() raise on any failure, an answer that is no
    volume from 0 to 100 included."""

    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = DAEMON_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.base_url, transport=transport, timeout=timeout)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def volume(self) -> int:
        response = await self._http.get(CURRENT_PATH)
        response.raise_for_status()
        volume = response.json().get("volume")
        if not isinstance(volume, int) or isinstance(volume, bool) or not 0 <= volume <= 100:
            raise ValueError(f"the daemon answered no microphone volume: {volume!r}")
        return volume

    async def set_volume(self, volume: int) -> None:
        response = await self._http.post(SET_PATH, json={"volume": int(volume)})
        response.raise_for_status()


class MicrophoneSwitch:
    """What the heartbeat does with the microphone (see the module's docstring).

    `remembered`: the volume to restore kept in the settings file (SettingsStore's mic_restore_volume), None when the
    app has not muted the microphone; `remember(volume or None)` writes it there (blocking, run with `run_blocking`).
    Every daemon call is bounded by `timeout`. One INFO line per change, one WARNING per streak of daemon failures.
    The heartbeat (read, then apply) and the card's button (press) take turns under one lock (quick fix 9).
    """

    def __init__(self, daemon, *, remembered: int | None = None, remember=None, timeout: float = DAEMON_TIMEOUT,
                 run_blocking=asyncio.to_thread):
        self.daemon = daemon
        self.restore_volume = remembered
        self._remember = remember
        self.timeout = timeout
        self.run_blocking = run_blocking
        self._unconfirmed = False   # a mute was decided but the daemon has not taken the 0 yet
        self._failing: set = set()  # the kinds of daemon call ("read", "set") failing in the current streak; a read
                                    # that shows the volume a failed set asked for ends that set's part (the daemon
                                    # took it after the timeout)
        self._lock = asyncio.Lock()   # a heartbeat's read or apply and a button press never interleave
        self._presses = 0             # button presses so far ...
        self._read_after = 0          # ... and how many had come when the heartbeat last read

    async def read(self) -> int | None:
        """The heartbeat's reading: the daemon's microphone volume now, or None when it could not be read within
        `timeout`."""
        async with self._lock:
            self._read_after = self._presses
            return await self._read()

    async def apply(self, muted: bool, volume: int | None) -> None:
        """The heartbeat answer's mic_muted, with `volume` as this heartbeat read it (None: unknown). Never raises."""
        async with self._lock:
            if self._presses != self._read_after:
                # A button press came after this heartbeat's read: the reading, and maybe the answer (read on the
                # server before the press's PATCH committed), are older than the press, which applied the switch
                # already. The next heartbeat applies it again.
                return
            await self._apply(muted, volume)

    async def press(self, muted: bool) -> int | None:
        """The Reachy card's button (web.py POST /api/microphone): the switch applied at once, with the heartbeat's
        rules. The daemon's volume after the change, or None when that last read failed. DaemonUnavailable when the
        volume could not be read first (nothing is set then) or a set the change needed failed; the next heartbeat
        applies the switch either way."""
        async with self._lock:
            self._presses += 1
            volume = await self._read()
            if volume is None:
                raise DaemonUnavailable("the daemon's microphone volume could not be read")
            if not await self._apply(muted, volume):
                raise DaemonUnavailable("the daemon did not take the microphone volume")
            after = await self._read()
        log.info("microphone: %s from the Reachy card's button (volume now %s)", "off" if muted else "on",
                 "unknown" if after is None else after)
        return after

    async def _read(self) -> int | None:
        try:
            volume = await asyncio.wait_for(self.daemon.volume(), self.timeout)
        except Exception as exc:   # asyncio.TimeoutError, httpx errors, an answer that is no volume
            self._failed("read", "read the microphone volume", exc)
            return None
        self._failing.discard("read")
        return volume

    async def _apply(self, muted: bool, volume: int | None) -> bool:
        """False when a set it needed failed (asked again at the next heartbeat)."""
        if muted:
            return await self._mute(volume)
        if self.restore_volume is None:
            return True   # a volume the app did not mute is left alone
        if volume is not None and volume > 0:
            # On already: another tool raised it while muted, or the daemon took a restore after its timeout. That
            # volume stays (setting the remembered one would lower what the other tool chose).
            self._failing.discard("set")
            log.info("microphone: switched on; the volume is %d already, so nothing is restored", volume)
            self._unconfirmed = False
            await self._keep(None)
            return True
        if not await self._set(self.restore_volume):
            return False
        log.info("microphone: restored to %d", self.restore_volume)
        self._unconfirmed = False
        await self._keep(None)
        return True

    async def _mute(self, volume: int | None) -> bool:
        if volume == 0:
            self._failing.discard("set")    # the 0 is there, also when its set was answered too late
            if self.restore_volume is not None:
                self._unconfirmed = False   # muted, by this app: nothing to do
            return True   # a microphone at 0 that this app did not mute is not its to raise later
        began = self.restore_volume is None or self._unconfirmed
        # Read before the volume to restore changes. After a restart the app cannot know whether its last 0 was taken
        # (_unconfirmed is not kept), so a volume that still reads the one remembered is this app's mute, not a raise.
        raised = not began and volume != self.restore_volume
        if volume is None:
            if not began:
                return True   # muted earlier and the volume unknown now: nothing says another tool raised it
            if self.restore_volume is None:
                await self._keep(DEFAULT_RESTORE_VOLUME)
        elif volume != self.restore_volume:
            await self._keep(volume)   # the volume to restore follows the latest one above 0 seen while muted
        self._unconfirmed = True
        if not await self._set(0):
            return False   # asked again at the next heartbeat
        self._unconfirmed = False
        if raised:
            log.info("microphone: set back to 0 (another tool raised it to %d)", volume)
        elif volume is None:
            log.info("microphone: muted (was unknown; %d is restored when it is switched on)", self.restore_volume)
        else:
            log.info("microphone: muted (was %d)", volume)
        return True

    async def _set(self, volume: int) -> bool:
        try:
            await asyncio.wait_for(self.daemon.set_volume(volume), self.timeout)
        except Exception as exc:
            self._failed("set", f"set the microphone volume to {volume}", exc)
            return False
        self._failing.discard("set")
        return True

    def _failed(self, kind: str, what: str, exc: Exception) -> None:
        if not self._failing:
            log.warning("microphone: the daemon did not %s (%r); asking again at every heartbeat", what, exc)
        self._failing.add(kind)

    async def _keep(self, volume: int | None) -> None:
        """The volume to restore, here and in the settings file; a file that cannot be written keeps it here only."""
        self.restore_volume = volume
        if self._remember is None:
            return
        try:
            await self.run_blocking(self._remember, volume)
        except Exception as exc:
            log.warning("microphone: the volume to restore could not be saved in the settings file (%r); a restart "
                        "forgets it", exc)
