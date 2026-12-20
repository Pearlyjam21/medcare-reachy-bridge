"""Reachy's own lines in the live voice (spec 2026-10-17 same voice): the copies the server rendered with GPT-Live's
voice (GET /api/device/clips/line/{id}, the server's services/voice_lines.py), kept beside the app so a reinstall
keeps them.

Files: <lines_dir>/<language>/<line_id>.wav and <line_id>.json {"key": ...}, the server's key (its ETag), which the
next fetch sends as If-None-Match. A copy is read back (media.read_wav) before it is kept, so a body the player
cannot play is never on disk; one the server no longer serves (404: no live voice now, or a per-patient line without
check-in consent) is dropped, so an old voice is never played. Nothing here raises into the session or the chat, and
nothing here starts an outage: Matcha and the manifest WAV stay the fallback for every line (bridge/live.py
_start_say, bridge/session.py _play_line).
"""

import asyncio
import json
import logging
from pathlib import Path

from medcare_reachy.bridge.background_tasks import track_task
from medcare_reachy.bridge.media import read_wav

log = logging.getLogger(__name__)

FETCH_SECONDS = 20.0   # one fetch at most, as a medicine clip's (session.MED_CLIP_FETCH_SECONDS)
# The lines the server renders in the live voice. checkin_greeting, rest, medicine and wind_down are the robot's own:
# played by id. opening, reminder_lead, repeat and helpline come with the live chat's `ready` and `say`, whose `clip`
# field names the id and the key the copy must have. Since the quick fixes of 19 Oct 2026 every clip of the manifest
# has a copy too (bridge/clips.py ClipPlayer plays it before the manifest's Matcha WAV), and so do the wait for
# family's answer (family_no_answer, retry_limit) and the dose flow's lines that carry the call name (dose_search,
# family_not_taken, family_taken: bridge/session.py). The quick fixes 2 of 19 Oct 2026 add the meal question before
# an after-meal dose (meal_check, per patient) and the three lines after a dose went to family, by the camera's
# confidence (intake_low, intake_mid, intake_high). CONTRACT3 adds the line when the answer says the patient has not
# eaten yet (meal_not_yet, per patient). The wake call (robot app 0.18.6) adds wake_ack, 「我在，有什麼事嗎？」: the live
# chat's `ready` names it (clip {id: wake_ack, key}) when 小慈 woke for its name (bridge/session.py fetches it at the
# wake, so its key is the server's). On 4 Dec 2026 refuse_encourage joins these kept copies: one encouragement
# after the patient's first refusal, with the same fallback as family_not_taken. On 19 Dec 2026 too_many_people, per
# patient: several other people in view during a medicine search (bridge/session.py STRANGER_LINES).
LINE_IDS = ("checkin_greeting", "opening", "reminder_lead", "repeat", "helpline", "rest", "medicine", "wind_down",
            "wake_greeting", "reminder", "searching", "waiting_for_patient", "waiting_for_tablet", "say_when_done",
            "med_prompt_generic", "already_taken", "confirm_with_caregiver", "help", "thanks", "ack", "thinking_1",
            "thinking_2", "thinking_3", "family_no_answer", "retry_limit",
            "not_patient", "dose_search", "family_not_taken", "family_taken", "meal_check", "intake_low", "intake_mid", "intake_high",
            "wake_ack", "meal_not_yet", "demo_patient_call", "medicine_not_found", "medicine_invitation", "refuse_encourage",
            "too_many_people")


class LineCache:
    """The kept copies for one language. `app` is the AppClient (line_clip); `run_blocking` runs the disk work off
    the loop (asyncio.to_thread; inline in tests)."""

    def __init__(self, lines_dir, app, language: str, *, run_blocking=asyncio.to_thread):
        self.dir = Path(lines_dir) / language
        self.app, self.language = app, language
        self._run_blocking = run_blocking
        self._warned: set[str] = set()      # lines whose last fetch failed and was logged
        self._unseen: set[str] = set()      # lines whose kept copy could not be looked at, and was logged
        self._queued: set[str] = set()      # lines a refresh still has to fetch
        self._tasks: set[asyncio.Task] = set()
        self._lock = asyncio.Lock()         # one fetch at a time, whoever asked (fetch)
        self._free = asyncio.Event()        # cleared while hold() holds the refreshes
        self._free.set()

    def hold(self, held: bool) -> None:
        """While held, a background refresh waits before its next fetch (a dose's intake, robot app 0.18.3: the robot
        then only captures and streams its camera); a fetch already under way ends, and fetch() itself, which a line
        needed now uses, is never held. Released, the refreshes go on where they stopped."""
        if held:
            self._free.clear()
        else:
            self._free.set()

    def path(self, line_id: str) -> Path:
        return self.dir / f"{line_id}.wav"

    def key(self, line_id: str) -> str | None:
        """The server's key of the kept copy (its sidecar), or None."""
        try:
            return json.loads(self.path(line_id).with_suffix(".json").read_text(encoding="utf-8")).get("key") or None
        except (OSError, ValueError, AttributeError):
            return None

    def kept(self, line_id: str, key: str | None = None) -> Path | None:
        """The kept copy's path when there is one and, with `key`, its key is that one; else None. Only the ids in
        LINE_IDS: the id comes from the server's message, and must never name another file. A folder the robot
        cannot look into (a permission or disk fault: pathlib's is_file passes those on) has no copy either: logged
        once per line, never raised, so Matcha or the manifest WAV says the line."""
        if line_id not in LINE_IDS:
            return None
        path = self.path(line_id)
        try:
            found = path.is_file()
        except OSError as error:
            if line_id not in self._unseen:
                self._unseen.add(line_id)
                log.warning("line %s (%s): the kept copy could not be looked at (%s); Reachy says it itself",
                            line_id, self.language, type(error).__name__)
            return None
        self._unseen.discard(line_id)
        if not found or (key is not None and self.key(line_id) != key):
            return None
        return path

    async def fetch(self, line_id: str) -> str:
        """Bring the kept copy of one line up to date with the server: "kept" (a new copy, checked and written),
        "unchanged" (304: the key still matches), "dropped" (404: the server has none now; the copy and its key are
        deleted) or "failed" (no answer, a timeout, an error, a body the player cannot read, or a 404 whose old copy
        could not be deleted: logged once per line until a fetch succeeds, and what is there stays). An id outside
        LINE_IDS is "failed" at once, with no request and nothing on disk touched (a 404 would delete whatever file
        it names). Never raises. One fetch at a time, the refreshes' included: two fetches of one line would both
        write its `.part` (the dose task's opening fetches its line itself, bridge/session.py _dose_search)."""
        async with self._lock:
            return await self._fetch(line_id)

    async def _fetch(self, line_id: str) -> str:
        if line_id not in LINE_IDS:
            return "failed"
        key = self.key(line_id)
        try:
            found = await asyncio.wait_for(self.app.line_clip(line_id, self.language, key), FETCH_SECONDS)
        except Exception as error:   # asyncio.TimeoutError included
            return self._failed(line_id, type(error).__name__)
        if found is None:
            return self._failed(line_id, "no answer")
        if found == "unchanged":
            self._warned.discard(line_id)
            return "unchanged"
        if found == "missing":
            try:
                await self._run_blocking(self._delete, line_id)
            except Exception as error:   # the disk: the next refresh tries again
                return self._failed(line_id, f"none on the server now, and the old one could not be deleted: "
                                             f"{type(error).__name__}")
            self._warned.discard(line_id)
            if key is not None:
                log.info("line %s (%s): the server has no copy in the live voice now; the kept one is dropped",
                         line_id, self.language)
            return "dropped"
        data, new_key = found
        try:
            await self._run_blocking(self._keep, line_id, data, new_key)
        except Exception as error:   # a body that is not a WAV the player reads, or the disk
            return self._failed(line_id, type(error).__name__)
        self._warned.discard(line_id)
        log.info("line %s (%s): the live voice's copy kept (%d bytes)", line_id, self.language, len(data))
        return "kept"

    def refresh(self, ids) -> asyncio.Task | None:
        """Bring the copies of `ids` up to date in the background, one fetch at a time (never a wait before a
        line): the task (to await in tests), or None when nothing is to do (ids that are not lines, or that a
        refresh still has to fetch). Call it on the running loop (the bridge's)."""
        wanted = []
        for line_id in ids:
            if line_id in LINE_IDS and line_id not in self._queued:
                self._queued.add(line_id)
                wanted.append(line_id)
        if not wanted:
            return None
        task = asyncio.create_task(self._refresh(wanted), name="line-refresh")
        track_task(task, self._tasks)
        return task

    async def _refresh(self, ids: list[str]) -> None:
        left = list(ids)   # the lines it has not reached: only these are its own (a later refresh may queue the others)
        try:
            while left:
                await self._free.wait()   # hold(): not during a dose's intake
                line_id = left.pop(0)
                try:
                    await self.fetch(line_id)
                except Exception as error:   # fetch never raises; if it ever does, the next lines are still fetched
                    log.warning("line %s (%s): its refresh failed (%s)", line_id, self.language, type(error).__name__)
                finally:
                    self._queued.discard(line_id)
        finally:
            self._queued.difference_update(left)   # however it ends once begun (close() included), the next refresh
            # fetches them; a task cancelled before it began leaves its ids queued, but close() is the cache's last call

    async def close(self) -> None:
        """End the refreshes still running, before the bridge's loop ends (a Save on the settings page restarts the
        bridge on a new loop): a fetch still waiting for the server is given up, and what is kept stays."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _failed(self, line_id: str, why: str) -> str:
        if line_id not in self._warned:
            self._warned.add(line_id)
            try:
                stays = self.path(line_id).is_file()
            except OSError:   # the folder cannot be looked at: kept() has no copy either
                stays = False
            log.warning("line %s (%s): the live voice's copy could not be fetched (%s); %s", line_id, self.language,
                        why, "the kept copy stays" if stays else "Reachy says it itself")
        return "failed"

    def _keep(self, line_id: str, data: bytes, key: str) -> None:
        """Write the copy once it is checked: `.part`, read back as the player will read it (read_wav: 16-bit PCM
        with sound in it), then into place, then the key. A copy that fails the check is deleted and the error
        raised; the old copy, if any, stays."""
        path = self.path(line_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        try:
            samples, rate = read_wav(part)
            if not len(samples) or rate <= 0:
                raise ValueError(f"{part}: no sound in it")
        except Exception:
            part.unlink(missing_ok=True)
            raise
        part.replace(path)
        path.with_suffix(".json").write_text(json.dumps({"key": key}), encoding="utf-8")

    def _delete(self, line_id: str) -> None:
        for suffix in (".wav", ".json"):
            self.path(line_id).with_suffix(suffix).unlink(missing_ok=True)
