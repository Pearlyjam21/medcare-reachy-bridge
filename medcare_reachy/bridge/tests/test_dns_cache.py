import socket
from types import SimpleNamespace

import pytest

from medcare_reachy.bridge import dns_cache


def addresses(*ips):
    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 443)) for ip in ips]


@pytest.fixture
def cache(monkeypatch):
    clock = SimpleNamespace(t=50.0)
    resolver = SimpleNamespace(answer=addresses("192.0.2.1"), error=None, calls=[])
    threads = []

    def lookup(*args):
        assert dns_cache._lock.acquire(blocking=False), "the real resolver must run outside the lock"
        dns_cache._lock.release()
        resolver.calls.append(args)
        if resolver.error is not None:
            raise resolver.error
        return resolver.answer

    class Thread:
        def __init__(self, *, target, args=(), name, daemon):
            self.target, self.args = target, args
            assert daemon and name.startswith("medcare-dns-")

        def start(self):
            threads.append(self)

        def run(self):
            self.target(*self.args)

    monkeypatch.setattr(dns_cache, "_cache", {})
    monkeypatch.setattr(dns_cache, "_refreshing", set())
    monkeypatch.setattr(dns_cache, "_failed_hosts", set())
    monkeypatch.setattr(dns_cache, "_installed", False)
    monkeypatch.setattr(dns_cache, "_original", lookup)
    monkeypatch.setattr(dns_cache, "time", SimpleNamespace(monotonic=lambda: clock.t))
    monkeypatch.setattr(dns_cache, "threading", SimpleNamespace(Thread=Thread))
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    return clock, resolver, threads


def test_miss_caches_a_successful_answer_and_a_fresh_hit_needs_no_lookup(cache):
    clock, resolver, threads = cache
    result = dns_cache._getaddrinfo("tunnel.test", 443)
    clock.t += dns_cache.FRESH_SECONDS - 0.01
    assert dns_cache._getaddrinfo("tunnel.test", 443) is result
    assert result == resolver.answer
    assert resolver.calls == [("tunnel.test", 443, 0, 0, 0, 0)] and threads == []


def test_stale_answer_returns_at_once_and_only_one_refresh_is_started(cache):
    clock, resolver, threads = cache
    result = dns_cache._getaddrinfo("tunnel.test", 443)
    clock.t += dns_cache.FRESH_SECONDS
    resolver.answer = addresses("192.0.2.2")
    for _ in range(10):
        assert dns_cache._getaddrinfo("tunnel.test", 443) is result
    assert len(resolver.calls) == len(threads) == 1   # the queued thread has not resolved anything yet
    threads[0].run()
    assert dns_cache._getaddrinfo("tunnel.test", 443) == resolver.answer
    assert len(resolver.calls) == 2 and dns_cache._refreshing == set()


def test_failed_refresh_serves_cache_warns_once_per_host_and_logs_recovery(cache, caplog):
    clock, resolver, threads = cache
    result = dns_cache._getaddrinfo("tunnel.test", 443)
    dns_cache._getaddrinfo(b"tunnel.test", 80)
    clock.t += dns_cache.FRESH_SECONDS
    resolver.error = socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")
    with caplog.at_level("INFO", logger=dns_cache.__name__):
        for host, port in (("tunnel.test", 443), (b"tunnel.test", 80), ("tunnel.test", 443)):
            assert dns_cache._getaddrinfo(host, port) is result
            threads[-1].run()
        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "WARNING"
        assert "serving the last good address" in caplog.text
        resolver.error = None
        dns_cache._getaddrinfo("tunnel.test", 443)
        threads[-1].run()
        assert len(caplog.records) == 2 and "recovered" in caplog.records[-1].getMessage()
        clock.t += dns_cache.FRESH_SECONDS
        resolver.error = socket.gaierror("down again")
        dns_cache._getaddrinfo("tunnel.test", 443)
        threads[-1].run()
        assert len(caplog.records) == 3 and caplog.records[-1].levelname == "WARNING"


def test_failure_without_cache_raises_the_original_exception(cache):
    _, resolver, threads = cache
    resolver.error = socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")
    with pytest.raises(socket.gaierror) as caught:
        dns_cache._getaddrinfo("tunnel.test", 443)
    assert caught.value is resolver.error and not dns_cache._cache and not threads


def test_failed_lookup_uses_a_good_answer_supplied_by_another_lookup(cache, monkeypatch):
    clock, resolver, _ = cache
    key = ("tunnel.test", 443, 0, 0, 0, 0)

    def racing_lookup(*args):
        dns_cache._cache[args] = (clock.t, resolver.answer)
        raise socket.gaierror("this lookup failed while another one succeeded")

    monkeypatch.setattr(dns_cache, "_original", racing_lookup)
    assert dns_cache._getaddrinfo(*key) is resolver.answer


def test_failed_refresh_never_extends_the_day_of_retention(cache):
    clock, resolver, threads = cache
    result = dns_cache._getaddrinfo("tunnel.test", 443)
    clock.t += dns_cache.KEEP_SECONDS
    resolver.error = socket.gaierror("DNS down")
    assert dns_cache._getaddrinfo("tunnel.test", 443) is result
    threads[-1].run()
    clock.t += 0.01
    with pytest.raises(socket.gaierror) as caught:
        dns_cache._getaddrinfo("tunnel.test", 443)
    assert caught.value is resolver.error and len(threads) == 1


def test_refresh_that_outlives_retention_cleans_up_its_in_flight_marker(cache):
    clock, resolver, threads = cache
    dns_cache._getaddrinfo("tunnel.test", 443)
    clock.t += dns_cache.KEEP_SECONDS
    dns_cache._getaddrinfo("tunnel.test", 443)
    clock.t += 1
    resolver.error = socket.gaierror("DNS down")
    threads[0].run()
    assert dns_cache._refreshing == set()


@pytest.mark.parametrize("host", ["127.0.0.1", "192.0.2.1", "::1", "2001:db8::1", "fe80::1%eth0",
                                 "localhost", "LOCALHOST", None, "", b"127.0.0.1", b"::1", b"localhost", b""])
def test_numeric_localhost_and_empty_hosts_pass_straight_through(cache, host):
    _, resolver, threads = cache
    for _ in range(2):
        assert dns_cache._getaddrinfo(host, 443) is resolver.answer
    assert resolver.calls == [(host, 443, 0, 0, 0, 0)] * 2
    assert not dns_cache._cache and not threads


@pytest.mark.parametrize("changed", [(b"tunnel.test", 443, 0, 0, 0, 0), ("tunnel.test", 80, 0, 0, 0, 0),
                                     ("tunnel.test", 443, socket.AF_INET, 0, 0, 0),
                                     ("tunnel.test", 443, 0, socket.SOCK_STREAM, 0, 0),
                                     ("tunnel.test", 443, 0, 0, socket.IPPROTO_TCP, 0),
                                     ("tunnel.test", 443, 0, 0, 0, socket.AI_CANONNAME)])
def test_cache_key_keeps_every_resolver_argument(cache, changed):
    _, resolver, _ = cache
    dns_cache._getaddrinfo("tunnel.test", 443)
    dns_cache._getaddrinfo(*changed)
    dns_cache._getaddrinfo(*changed)
    assert len(resolver.calls) == 2 and resolver.calls[-1] == changed


def test_install_is_idempotent_and_logs_once(cache, caplog):
    _, resolver, _ = cache
    original = socket.getaddrinfo
    with caplog.at_level("INFO", logger=dns_cache.__name__):
        dns_cache.install()
        dns_cache.install()
        assert dns_cache._original is original and socket.getaddrinfo is dns_cache._getaddrinfo
        socket.getaddrinfo("tunnel.test", 443, type=socket.SOCK_STREAM)
    assert len(resolver.calls) == len(caplog.records) == 1
    assert "DNS cache installed" in caplog.text


def test_refresh_logs_address_changes_once_but_not_reordering(cache, caplog):
    clock, resolver, threads = cache
    resolver.answer = addresses("192.0.2.1", "192.0.2.2")
    dns_cache._getaddrinfo("tunnel.test", 443)
    with caplog.at_level("INFO", logger=dns_cache.__name__):
        for answer in (addresses("192.0.2.2", "192.0.2.1"), addresses("192.0.2.3"), addresses("192.0.2.3")):
            clock.t += dns_cache.FRESH_SECONDS
            resolver.answer = answer
            dns_cache._getaddrinfo("tunnel.test", 443)
            threads[-1].run()
    assert len(caplog.records) == 1 and "changed addresses" in caplog.text
    assert "192.0.2.1" in caplog.text and "192.0.2.3" in caplog.text


@pytest.mark.parametrize("url, port", [("https://tunnel.test", 443), ("http://tunnel.test", 80),
                                      ("https://tunnel.test:8443/path", 8443)])
def test_warm_runs_in_background_and_populates_actual_http_and_websocket_keys(cache, url, port):
    _, resolver, threads = cache
    dns_cache.install()
    thread = dns_cache.warm(url)
    assert threads == [thread] and resolver.calls == []
    thread.run()
    assert resolver.calls == [(b"tunnel.test", port, 0, socket.SOCK_STREAM, 0, 0),
                              ("tunnel.test", port, 0, socket.SOCK_STREAM, 0, 0),
                              ("tunnel.test", port, 0, 0, 0, 0)]
    for key in resolver.calls[:]:
        assert socket.getaddrinfo(*key) == resolver.answer
    assert len(resolver.calls) == 3


def test_startup_warm_failure_is_best_effort(cache):
    _, resolver, _ = cache
    dns_cache.install()
    resolver.error = socket.gaierror("DNS down at startup")
    dns_cache.warm("https://tunnel.test").run()
    assert not dns_cache._cache
