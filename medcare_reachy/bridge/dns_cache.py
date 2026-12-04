"""Keep good DNS answers across Wi-Fi DNS hiccups (robot app 0.18.28).

The tunnel's address is fresh for five minutes; older answers are served while one daemon thread refreshes
them. A failed refresh keeps the last good answer for at most a day, measured from its successful lookup.
install() runs at bridge startup, never on import: asyncio (also used by anyio/httpx and websockets) reads
socket.getaddrinfo when it submits a lookup to its executor.
"""

import ipaddress
import logging
import socket
import threading
import time
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

FRESH_SECONDS = 300
KEEP_SECONDS = 86400

_lock = threading.Lock()
_original = socket.getaddrinfo
_installed = False
_cache: dict = {}              # full getaddrinfo arguments -> (successful lookup time, answer)
_refreshing: set = set()       # at most one background lookup per key
_failed_hosts: set = set()     # one warning per host's streak, even across ports and socket types


def _passthrough(host) -> bool:
    if not host:
        return True
    name = host.decode("ascii", errors="replace") if isinstance(host, bytes) else host
    if isinstance(name, str) and name.lower().rstrip(".") == "localhost":
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def install() -> None:
    """Wrap the process resolver once, before either server client opens a connection."""
    global _original, _installed
    with _lock:
        if _installed:
            return
        _original = socket.getaddrinfo
        socket.getaddrinfo = _getaddrinfo
        _installed = True
        log.info("DNS cache installed: fresh for %d s, last good address kept for %d s",
                 FRESH_SECONDS, KEEP_SECONDS)


def _getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    key = (host, port, family, type, proto, flags)
    if _passthrough(host):
        return _original(*key)
    refresh = False
    with _lock:
        entry = _cache.get(key)
        if entry is not None:
            age = time.monotonic() - entry[0]
            if age < FRESH_SECONDS:
                return entry[1]
            if age <= KEEP_SECONDS:
                if key not in _refreshing:
                    _refreshing.add(key)
                    refresh = True
            else:
                entry = None
    if entry is not None:
        if refresh:
            try:
                threading.Thread(target=_refresh, args=(key,), name="medcare-dns-refresh", daemon=True).start()
            except RuntimeError:   # thread unavailable: a later lookup can try again
                with _lock:
                    _refreshing.discard(key)
        return entry[1]
    return _resolve(key)


def _addresses(answer) -> set:
    """Address sets ignore answer ordering, socket types and canonical-name spelling."""
    return {(row[0], row[4][0]) for row in answer}


def _resolve(key):
    host = key[0].decode("ascii", errors="replace") if isinstance(key[0], bytes) else key[0]
    host = host.lower().rstrip(".")
    try:
        answer = _original(*key)   # never hold the lock across the system resolver's wait
    except OSError:
        with _lock:
            entry = _cache.get(key)
            if entry is not None and time.monotonic() - entry[0] <= KEEP_SECONDS:
                if host not in _failed_hosts:
                    _failed_hosts.add(host)
                    log.warning("DNS refresh failed for %s; serving the last good address", host)
                return entry[1]
        raise
    with _lock:
        entry = _cache.get(key)
        _cache[key] = (time.monotonic(), answer)
        if entry is not None and _addresses(entry[1]) != _addresses(answer):
            log.info("DNS refresh changed addresses for %s: %s -> %s", host,
                     sorted(_addresses(entry[1])), sorted(_addresses(answer)))
        if host in _failed_hosts:
            _failed_hosts.remove(host)
            log.info("DNS lookup recovered for %s", host)
    return answer


def _refresh(key) -> None:
    try:
        _resolve(key)
    except OSError:   # an entry may pass KEEP_SECONDS while the resolver is waiting
        pass
    finally:
        with _lock:
            _refreshing.discard(key)


def warm(app_url: str) -> threading.Thread:
    """Resolve the server off the startup loop. Warm the exact keys used by both clients, too.

    asyncio's WebSocket connection uses a string and SOCK_STREAM; anyio encodes HTTP hostnames as bytes.
    Keep these keys separate, just as for ordinary lookups with differing family, protocol or flags.
    """
    url = urlsplit(app_url)
    host, port = url.hostname, url.port or (443 if url.scheme == "https" else 80)

    def lookup():
        if not host:
            return
        for name, kind in ((host.encode("idna"), socket.SOCK_STREAM), (host, socket.SOCK_STREAM), (host, 0)):
            try:
                socket.getaddrinfo(name, port, type=kind)
            except OSError:   # best effort; the first request retries if startup DNS is down
                pass

    thread = threading.Thread(target=lookup, name="medcare-dns-warm", daemon=True)
    thread.start()
    return thread
