"""The encrypted TCP link between this laptop and the Kebbi app (android/src/.../Link.java is the other end).

Kebbi dials in, over the USB cable (adb reverse) or Tailscale; anyone else on the Wi-Fi is refused. Both sides send a 16-byte random salt, then every message is
    length (4 bytes, big endian) | AES-256-GCM(kind byte + payload)
with a key of its own per direction and connection, HMAC-SHA256(shared key, direction + both salts), and the message's
number as the nonce. So only the Kebbi that holds the shared key is let in, not every device of a shared Tailscale
account, and a recorded connection cannot be played back.

Kinds. Kebbi -> laptop: V one JPEG camera frame, M microphone PCM16 mono 16 kHz, J JSON.
       laptop -> Kebbi: A speaker PCM16 mono 16 kHz, J JSON.
"""

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import socket
import struct
import threading
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger("kebbi.link")

PORT = 8765
CHECK_PORT = 8766   # probe and neck_check: adb reverse tcp:8765 tcp:8766 takes Kebbi from the running host for a while
TAILSCALE = ipaddress.ip_network("100.64.0.0/10")   # every Tailscale device's address is in it
SALT_BYTES = 16
MAX_MESSAGE = 2_000_000
MAX_HELLO = 4_096        # until the first message proves the key, nothing longer is read
HELLO_SECONDS = 5.0
PING, PONG = (b"J", b'{"type":"ping"}'), (b"J", b'{"type":"pong"}')
SILENCE_SECONDS = 6.0    # Kebbi sends a ping every 2 s: nothing for this long means the link is dead


class LinkClosed(ConnectionError):
    pass


class Channel:
    """One connection after the salts. `send` may be called from any thread; `receive` from one."""

    def __init__(self, sock: socket.socket, key: bytes, *, host_side: bool):
        self.sock = sock
        mine = os.urandom(SALT_BYTES)
        sock.sendall(mine)
        theirs = _read(sock, SALT_BYTES)
        salts = theirs + mine if host_side else mine + theirs   # always Kebbi's first
        to_host, to_kebbi = (AESGCM(hmac.new(key, way + salts, hashlib.sha256).digest()) for way in (b"k2h", b"h2k"))
        self._out, self._in = (to_kebbi, to_host) if host_side else (to_host, to_kebbi)
        self._sent = self._received = 0
        self._lock = threading.Lock()

    def send(self, kind: bytes, payload: bytes) -> None:
        with self._lock:
            sealed = self._out.encrypt(self._sent.to_bytes(12, "big"), kind + payload, None)
            self._sent += 1
            self.sock.sendall(struct.pack(">I", len(sealed)) + sealed)

    def receive(self, limit: int = MAX_MESSAGE) -> tuple[bytes, bytes]:
        (length,) = struct.unpack(">I", _read(self.sock, 4))
        if not 17 <= length <= limit:
            raise LinkClosed(f"a message of {length} bytes")
        try:
            plain = self._in.decrypt(self._received.to_bytes(12, "big"), _read(self.sock, length), None)
        except InvalidTag:
            raise LinkClosed("wrong key") from None
        self._received += 1
        return plain[:1], plain[1:]

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)   # wakes a thread blocked in recv
        except OSError:
            pass
        self.sock.close()


def allowed(address: str) -> bool:
    peer = ipaddress.ip_address(address)
    return peer.is_loopback or peer in TAILSCALE


def _read(sock: socket.socket, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise LinkClosed("closed by the other side")
        data += part
    return bytes(data)


class KebbiLink:
    """Waits for Kebbi and keeps the newest connection. `on_message(kind, payload)` runs on the connection's reader
    thread; `on_connect()` once Kebbi has proved its key; `on_disconnect()` when the link in use ends."""

    def __init__(self, key: bytes, on_message, on_connect=lambda hello: None, on_disconnect=lambda: None,
                 host: str = "0.0.0.0", port: int = PORT):
        self._key, self._on_message = key, on_message
        self._on_connect, self._on_disconnect = on_connect, on_disconnect
        self._channel: Channel | None = None
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._server = socket.create_server((host, port))
        self.port = self._server.getsockname()[1]

    def start(self) -> None:
        threading.Thread(target=self._accept, name="kebbi-accept", daemon=True).start()

    @property
    def connected(self) -> bool:
        return self._channel is not None

    def send(self, kind: bytes, payload: bytes) -> bool:
        """False when Kebbi is not connected (never raises: a robot that went away is no error of the caller's)."""
        channel = self._channel
        if channel is None:
            return False
        try:
            channel.send(kind, payload)
            return True
        except OSError:
            channel.close()   # its reader thread ends and reports it
            return False

    def send_json(self, **message) -> bool:
        return self.send(b"J", json.dumps(message, ensure_ascii=False).encode())

    def close(self) -> None:
        self._closing.set()
        self._server.close()
        channel = self._channel
        if channel is not None:
            channel.close()

    def _accept(self) -> None:
        while not self._closing.is_set():
            try:
                sock, address = self._server.accept()
            except OSError:
                return
            if not allowed(address[0]):
                log.warning("refused %s: not the USB cable and not Tailscale", address[0])
                sock.close()
                continue
            threading.Thread(target=self._serve, args=(sock, address), name="kebbi-reader", daemon=True).start()

    def _serve(self, sock: socket.socket, address) -> None:
        channel, adopted = None, False
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(HELLO_SECONDS)
            channel = Channel(sock, self._key, host_side=True)
            kind, payload = channel.receive(MAX_HELLO)   # raises unless the other side holds the key
            hello = json.loads(payload) if kind == b"J" else {}
            sock.settimeout(SILENCE_SECONDS)
            with self._lock:
                old, self._channel, adopted = self._channel, channel, True
            if old is not None:
                old.close()
            log.info("Kebbi connected from %s (app %s)", address[0], hello.get("version"))
            self._on_connect(hello)
            while True:
                kind, payload = channel.receive()
                if (kind, payload) == PING:
                    channel.send(*PONG)   # so Kebbi notices a dead link too (Link.java, SILENCE_MS)
                self._on_message(kind, payload)
        except (OSError, ValueError) as exc:   # LinkClosed, a timeout, a reset, a hello that is no JSON
            if not self._closing.is_set():
                log.info("Kebbi link from %s ended: %s", address[0], exc or type(exc).__name__)
        except Exception:
            log.exception("Kebbi link failed")
        finally:
            (channel.close if channel is not None else sock.close)()
            if adopted:
                with self._lock:
                    current = self._channel is channel
                    if current:
                        self._channel = None
                if current:
                    self._on_disconnect()


def wait_until(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())
