"""Reachy's own lines in the live voice (spec 2026-10-17 same voice): the copies the server rendered, kept beside the
app (bridge/lines.py LineCache): fetched by key, checked before they are kept, dropped when the server has none,
refreshed in the background one at a time, and never a reason for a failure."""

import asyncio
import errno
import io
import json
import logging
import wave

import numpy as np
import pytest

from medcare_reachy.bridge import lines as lines_module
from medcare_reachy.bridge.clips import load_manifest
from medcare_reachy.bridge.lines import LINE_IDS, LineCache
from medcare_reachy.bridge.media import read_wav
from medcare_reachy.bridge.tests.fakes import refuse_stat


def wav_bytes(seconds=0.5, rate=16000, level=16000, channels=1, width=2) -> bytes:
    """A PCM WAV at a steady level: what the server's line route answers (16 kHz mono 16-bit by design)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        frames = int(round(seconds * rate)) * channels
        out.writeframes(np.full(frames, level, "<i2").tobytes() if width == 2 else bytes([128]) * frames)
    return buffer.getvalue()


async def inline(fn, *args):
    return fn(*args)


def run(scenario):
    return asyncio.run(scenario())


class LineServer:
    """The server's line route as AppClient.line_clip answers it: `clips[line_id]` = (bytes, key), "unchanged" when
    the key matches, "missing" without one; `answers` (popped first) force an answer, or raise an exception; `delay`
    makes every answer take that long. `max_active` says how many fetches ever ran at once."""

    def __init__(self):
        self.clips = {}
        self.calls = []
        self.answers = []
        self.delay = 0.0
        self.active = self.max_active = 0

    async def line_clip(self, line_id, language, etag=None):
        self.calls.append((line_id, language, etag))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            if self.answers:
                answer = self.answers.pop(0)
                if isinstance(answer, BaseException):
                    raise answer
                return answer
            found = self.clips.get(line_id)
            if found is None:
                return "missing"
            return "unchanged" if etag and etag == found[1] else found
        finally:
            self.active -= 1


def test_the_line_ids_are_every_line_the_server_renders_in_the_live_voice():
    """The contract of 19 Oct 2026: the 8 lines of 0.16.0, every clip of the manifest (the thinking variants in
    order), the two lines of the wait for family's answer, and the dose flow's three per-patient lines; CONTRACT2 of
    the same day: the meal question and the three lines after a dose went to family; CONTRACT3: the line when the
    patient has not eaten yet; the wake call (0.18.6): wake_ack, right after intake_high; too_many_people (19 Dec)."""
    assert LINE_IDS == ("checkin_greeting", "opening", "reminder_lead", "repeat", "helpline", "rest", "medicine",
                        "wind_down",
                        "wake_greeting", "reminder", "searching", "waiting_for_patient", "waiting_for_tablet",
                        "say_when_done", "med_prompt_generic", "already_taken", "confirm_with_caregiver", "help",
                        "thanks", "ack", "thinking_1", "thinking_2", "thinking_3", "family_no_answer", "retry_limit",
                        "not_patient", "dose_search", "family_not_taken", "family_taken", "meal_check", "intake_low", "intake_mid",
                        "intake_high", "wake_ack", "meal_not_yet", "demo_patient_call", "medicine_not_found", "medicine_invitation", "refuse_encourage",
                        "too_many_people")
    clips = set(load_manifest()["clips"])
    assert clips <= set(LINE_IDS) and len(set(LINE_IDS)) == len(LINE_IDS)


def test_a_fetch_keeps_the_servers_copy_with_its_key_and_asks_with_that_key_next_time(tmp_path):
    server = LineServer()
    server.clips["rest"] = (wav_bytes(0.5), "k1")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        first = await cache.fetch("rest")
        second = await cache.fetch("rest")
        return cache, first, second

    cache, first, second = run(scenario)
    assert (first, second) == ("kept", "unchanged")
    assert server.calls == [("rest", "zh-TW", None), ("rest", "zh-TW", "k1")]
    path = tmp_path / "zh-TW" / "rest.wav"
    assert cache.dir == tmp_path / "zh-TW" and cache.path("rest") == path
    assert cache.kept("rest") == path and cache.kept("rest", "k1") == path and cache.kept("rest", "k2") is None
    assert path.read_bytes() == wav_bytes(0.5) and cache.key("rest") == "k1"
    assert json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) == {"key": "k1"}
    assert not path.with_suffix(".part").exists()
    samples, rate = read_wav(path)
    assert rate == 16000 and len(samples) == 8000


def test_kept_wants_the_file_the_key_when_given_and_a_known_id(tmp_path):
    server = LineServer()
    cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
    assert cache.kept("rest") is None and cache.key("rest") is None
    folder = tmp_path / "zh-TW"
    folder.mkdir()
    (folder / "rest.wav").write_bytes(wav_bytes())
    assert cache.kept("rest") == folder / "rest.wav" and cache.kept("rest", "k1") is None
    (folder / "rest.json").write_text("not json", encoding="utf-8")
    assert cache.key("rest") is None and cache.kept("rest", "k1") is None
    (folder / "rest.json").write_text('{"key": "k1"}', encoding="utf-8")
    assert cache.kept("rest", "k1") == folder / "rest.wav"
    # Only the ids the robot knows: the id comes from the server's message, and a path-shaped one names a real file
    (folder / "stray.wav").write_bytes(wav_bytes())
    assert cache.kept("stray") is None and cache.kept("../zh-TW/rest") is None and cache.kept("") is None
    # fetch() is public too: such an id is "failed" at once, nothing asked of the server (a 404 would unlink the file
    # the id names) and nothing on disk touched
    assert asyncio.run(cache.fetch("../zh-TW/rest")) == "failed" and asyncio.run(cache.fetch("stray")) == "failed"
    assert server.calls == [] and (folder / "stray.wav").is_file() and (folder / "rest.wav").is_file()


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO])
def test_a_lines_folder_the_robot_cannot_look_into_has_no_kept_copy_and_never_raises(tmp_path, monkeypatch, caplog,
                                                                                     code):
    """Spec goal 4: a bad copy never ends a task or a chat. A permission or disk fault on the folder (pathlib's is_file
    passes it on): kept() has no copy, so Matcha or the manifest WAV says the line, and it is logged once per line;
    a fetch that fails meanwhile still never raises. The copy is played again once the folder can be read."""
    server = LineServer()
    server.clips["helpline"] = (wav_bytes(), "k1")
    cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
    assert asyncio.run(cache.fetch("helpline")) == "kept"
    refuse_stat(monkeypatch, cache.dir, code)
    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.lines"):
        found = [cache.kept("helpline", "k1"), cache.kept("helpline"), cache.kept("rest"), cache.kept("helpline")]
        server.answers = [RuntimeError("down")]
        fetched = asyncio.run(cache.fetch("helpline"))      # its warning looks into the folder too
    assert found == [None] * 4 and fetched == "failed"
    looked = [r for r in caplog.records if "could not be looked at" in r.getMessage()]
    assert [(r.levelname, r.getMessage().split(" ")[1]) for r in looked] == [("WARNING", "helpline"),
                                                                              ("WARNING", "rest")]
    assert "k1" not in caplog.text                          # never the key
    monkeypatch.undo()
    assert cache.kept("helpline", "k1") == cache.path("helpline")


def test_a_404_drops_the_kept_copy_and_its_key(tmp_path):
    server = LineServer()
    server.clips["wind_down"] = (wav_bytes(), "k1")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        kept = await cache.fetch("wind_down")
        del server.clips["wind_down"]                     # the live voice was switched off
        dropped = await cache.fetch("wind_down")
        again = await cache.fetch("wind_down")            # nothing to drop: still no error
        return cache, kept, dropped, again

    cache, kept, dropped, again = run(scenario)
    assert (kept, dropped, again) == ("kept", "dropped", "dropped")
    assert server.calls[1] == ("wind_down", "zh-TW", "k1") and server.calls[2] == ("wind_down", "zh-TW", None)
    assert cache.kept("wind_down") is None and cache.key("wind_down") is None
    assert list((tmp_path / "zh-TW").iterdir()) == []


@pytest.mark.parametrize("body", [b"not a wav at all", wav_bytes(width=1), wav_bytes(0)])
def test_a_body_the_robot_cannot_play_is_refused_and_the_old_copy_stays(tmp_path, body, caplog):
    server = LineServer()
    server.clips["medicine"] = (wav_bytes(0.3), "k1")
    path = tmp_path / "zh-TW" / "medicine.wav"

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        outcomes = [await cache.fetch("medicine")]
        server.clips["medicine"] = (body, "k2")
        outcomes += [await cache.fetch("medicine"), await cache.fetch("medicine")]
        old = (path.read_bytes(), cache.key("medicine"), sorted(p.name for p in path.parent.iterdir()))
        server.clips["medicine"] = (wav_bytes(0.4), "k3")
        outcomes.append(await cache.fetch("medicine"))
        server.clips["medicine"] = (body, "k4")
        outcomes.append(await cache.fetch("medicine"))
        return cache, outcomes, old

    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.lines"):
        cache, outcomes, old = run(scenario)
    assert outcomes == ["kept", "failed", "failed", "kept", "failed"]
    assert old == (wav_bytes(0.3), "k1", ["medicine.json", "medicine.wav"])     # no .part left behind either
    assert cache.key("medicine") == "k3" and read_wav(path)[0].shape == (6400,)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2 and all("medicine" in w and "could not be fetched" in w for w in warnings)
    assert "k1" not in caplog.text and "k2" not in caplog.text and "k4" not in caplog.text   # never the key


def test_no_answer_an_error_or_a_timeout_keeps_what_is_there_and_never_raises(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(lines_module, "FETCH_SECONDS", 0.01)
    server = LineServer()
    server.clips["rest"] = (wav_bytes(), "k1")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        await cache.fetch("rest")
        server.answers = [None, RuntimeError("down")]
        outcomes = [await cache.fetch("rest"), await cache.fetch("rest")]
        server.delay = 0.05                                 # longer than FETCH_SECONDS
        outcomes.append(await cache.fetch("rest"))
        return cache, outcomes

    with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.lines"):
        cache, outcomes = run(scenario)
    assert outcomes == ["failed"] * 3
    assert cache.kept("rest", "k1") == tmp_path / "zh-TW" / "rest.wav"
    assert [r.levelname for r in caplog.records] == ["WARNING"]                 # logged once, not three times
    assert "the kept copy stays" in caplog.text


def test_refresh_fetches_in_the_background_one_at_a_time_and_queues_an_id_once(tmp_path):
    server = LineServer()
    for line_id in LINE_IDS:
        server.clips[line_id] = (wav_bytes(), f"key-{line_id}")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        first = cache.refresh(LINE_IDS)
        again = cache.refresh(["rest", "bogus", "../zh-TW/rest"])   # queued already, and not lines
        assert first is not None and again is None and server.calls == []   # nothing fetched yet: the background
        await first
        later = cache.refresh(["rest", "rest"])                       # a new refresh, the id once
        assert later is not None
        await later
        return cache

    cache = run(scenario)
    assert [call[0] for call in server.calls] == [*LINE_IDS, "rest"]
    assert server.max_active == 1
    assert all(cache.kept(line_id, f"key-{line_id}") is not None for line_id in LINE_IDS)


def test_a_held_refresh_waits_before_its_next_fetch_while_a_line_needed_now_is_fetched(tmp_path):
    """hold() (robot app 0.18.3, a dose's intake): the background refresh stops between fetches; fetch() is never
    held; released, the refresh goes on where it stopped; close() ends a held refresh."""
    server = LineServer()
    server.delay = 0.001
    for line_id in ("rest", "medicine", "wind_down", "thanks"):
        server.clips[line_id] = (wav_bytes(), "k")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        refresh = cache.refresh(["rest", "medicine", "wind_down"])
        await asyncio.sleep(0)            # the refresh is on its first line
        cache.hold(True)
        await asyncio.sleep(0.05)
        assert [call[0] for call in server.calls] == ["rest"]       # that fetch ended; no next one
        assert await cache.fetch("thanks") == "kept"                 # a line the dose needs now
        cache.hold(False)
        await refresh
        assert [call[0] for call in server.calls] == ["rest", "thanks", "medicine", "wind_down"]
        cache.hold(True)
        held = cache.refresh(["rest"])
        await asyncio.sleep(0.01)
        await cache.close()
        assert held.done() and [call[0] for call in server.calls][-1] == "wind_down"
        assert cache.refresh(["rest"]) is not None                   # the closed refresh left nothing queued
        cache.hold(False)
        await asyncio.gather(*cache._tasks)

    run(scenario)
    assert server.max_active == 1


def test_two_refreshes_still_fetch_one_at_a_time(tmp_path):
    server = LineServer()
    server.delay = 0.001
    for line_id in ("rest", "medicine", "wind_down"):
        server.clips[line_id] = (wav_bytes(), "k")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        await asyncio.gather(cache.refresh(["rest", "medicine"]), cache.refresh(["wind_down"]))
        return cache

    cache = run(scenario)
    assert server.max_active == 1 and sorted(call[0] for call in server.calls) == ["medicine", "rest", "wind_down"]
    assert cache.kept("wind_down", "k") is not None


def test_a_fetch_while_a_refresh_runs_waits_for_it_never_two_at_once(tmp_path):
    """The dose task's opening fetches dose_search itself (bridge/session.py _dose_search) while the bridge's start
    may still be refreshing every line: both writing dose_search.part would make one fail."""
    server = LineServer()
    server.delay = 0.01
    server.clips["dose_search"] = (wav_bytes(), "k")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        refresh = cache.refresh(["dose_search"])
        await asyncio.sleep(0)   # the refresh is on dose_search now
        fetched = await cache.fetch("dose_search")
        await refresh
        return cache, fetched

    cache, fetched = run(scenario)
    assert server.max_active == 1 and len(server.calls) == 2
    assert fetched in ("kept", "unchanged") and cache.kept("dose_search", "k") is not None


def test_a_fetch_that_fails_never_ends_the_refresh_and_the_others_are_kept(tmp_path):
    server = LineServer()
    for line_id in ("rest", "medicine"):
        server.clips[line_id] = (wav_bytes(), f"key-{line_id}")
    server.answers = [RuntimeError("down")]                 # the first fetch fails

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        await cache.refresh(["rest", "medicine"])
        return cache

    cache = run(scenario)
    assert cache.kept("rest") is None and cache.kept("medicine", "key-medicine") is not None


def test_a_404_whose_old_copy_cannot_be_deleted_is_failed_and_the_refresh_goes_on(tmp_path, monkeypatch, caplog):
    """The server has no copy now (404), but the folder cannot be written (a permission or disk fault): fetch() is
    "failed" (logged once per line, never raised), the next line of the batch is still fetched, and every line can be
    refreshed again, so a later 404 drops the copies once the fault is gone."""
    server = LineServer()
    for line_id in ("rest", "medicine"):
        server.clips[line_id] = (wav_bytes(), f"key-{line_id}")
    unlink = lines_module.Path.unlink

    def refused(self, *args, **kwargs):
        raise PermissionError(errno.EACCES, "refused by the test", str(self))

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        await cache.refresh(["rest", "medicine"])
        server.clips.clear()                                  # the live voice was switched off
        monkeypatch.setattr(lines_module.Path, "unlink", refused)
        with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.lines"):
            outcome = await cache.fetch("rest")
            server.calls.clear()
            await cache.refresh(["rest", "medicine"])
        asked = [call[0] for call in server.calls]
        monkeypatch.setattr(lines_module.Path, "unlink", unlink)   # the fault is gone
        later = cache.refresh(["rest", "medicine"])
        assert later is not None
        await later
        return cache, outcome, asked

    cache, outcome, asked = run(scenario)
    assert outcome == "failed" and asked == ["rest", "medicine"]
    assert cache.kept("rest") is None and cache.kept("medicine") is None       # dropped by the later refresh
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.getMessage().split(" ")[1] for r in warnings] == ["rest", "medicine"]
    assert all("could not be deleted" in r.getMessage() for r in warnings)
    assert "key-" not in caplog.text


def test_a_refresh_goes_on_whatever_one_fetch_does_and_its_lines_can_be_asked_for_again(tmp_path, monkeypatch, caplog):
    """fetch() never raises, but if it ever does, or the refresh is ended (close()), the batch never leaves its lines
    queued for good: the next refresh fetches them."""
    server = LineServer()
    for line_id in ("rest", "medicine"):
        server.clips[line_id] = (wav_bytes(), f"key-{line_id}")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        fetch = cache.fetch

        async def broken(line_id):
            if line_id == "rest":
                raise RuntimeError("broken")
            return await fetch(line_id)

        monkeypatch.setattr(cache, "fetch", broken)
        with caplog.at_level(logging.WARNING, logger="medcare_reachy.bridge.lines"):
            await cache.refresh(["rest", "medicine"])         # never raises
        monkeypatch.setattr(cache, "fetch", fetch)
        again = cache.refresh(["rest", "medicine"])
        assert again is not None
        await again
        server.delay = 60.0                                   # the server stops answering
        waiting = cache.refresh(["rest", "medicine"])
        await asyncio.sleep(0.05)
        await cache.close()                                   # ended during its first fetch
        server.delay = 0.0
        after = cache.refresh(["rest", "medicine"])
        assert waiting.cancelled() and after is not None
        await after
        return cache

    cache = run(scenario)
    assert [call[0] for call in server.calls] == ["medicine", "rest", "medicine", "rest", "rest", "medicine"]
    assert cache.kept("rest", "key-rest") is not None and cache.kept("medicine", "key-medicine") is not None
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and warned[0].startswith("line rest (zh-TW)")


def test_a_line_asked_for_again_while_its_refresh_still_runs_stays_queued_for_the_later_one(tmp_path):
    """A refresh that ends clears only the lines it had not reached: a line it already fetched, and that a later
    refresh queued again, stays queued for that later one, so a third refresh is nothing to do (no second fetch)."""
    server = LineServer()
    server.delay = 0.01
    for line_id in ("rest", "medicine"):
        server.clips[line_id] = (wav_bytes(), f"key-{line_id}")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        first = cache.refresh(["rest", "medicine"])
        while len(server.calls) < 2:                 # "rest" fetched, "medicine" being fetched
            await asyncio.sleep(0.001)
        second = cache.refresh(["rest"])             # asked for again: waits for the fetch lock
        await first
        third = cache.refresh(["rest"])              # the second refresh still has to fetch it
        await second
        return second, third

    second, third = run(scenario)
    assert second is not None and third is None
    assert [call[0] for call in server.calls] == ["rest", "medicine", "rest"]


def test_close_ends_a_refresh_still_waiting_for_the_server_and_what_is_kept_stays(tmp_path):
    """The bridge closes the cache before its loop ends (a Save on the settings page restarts the bridge on a new
    loop): a refresh still waiting for the server is ended then, never left pending on a closed loop."""
    server = LineServer()
    server.clips["rest"] = (wav_bytes(), "k1")

    async def scenario():
        cache = LineCache(tmp_path, server, "zh-TW", run_blocking=inline)
        await cache.refresh(["rest"])
        server.delay = 60.0                          # the server stops answering
        task = cache.refresh(LINE_IDS)
        await asyncio.sleep(0.05)
        assert server.active == 1                    # its first fetch waits for the server
        await cache.close()
        assert task.cancelled() and server.active == 0   # here: on its way out asyncio.run cancels what is left
        await cache.close()                          # nothing left to end: nothing happens
        return cache

    cache = run(scenario)
    assert cache.kept("rest", "k1") == tmp_path / "zh-TW" / "rest.wav"
