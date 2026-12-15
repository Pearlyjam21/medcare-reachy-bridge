"""Short text replies during a dose watch; the session still owns the camera and claim."""

import asyncio
import logging

from medcare_reachy.bridge.background_tasks import track_task

log = logging.getLogger(__name__)


class WatchChat:
    def __init__(self, session):
        self.session = session
        self.task = None
        self.chat_id = None
        self.disabled = False   # an error, risk or turn limit lasts for the whole visit
        self.closing = False
        self.end_tasks = set()
        self.stopped = asyncio.Event()

    def allowed(self):
        s = self.session
        return (not self.disabled and not s.done and s.state == "WATCHING" and s.done_at is None
                and bool(s.task.get("checkin")) and s._may_listen())

    def poll(self):
        """Only take words when free; the listener keeps the newest while a reply is in flight."""
        if self.disabled:
            return
        if not self.allowed():
            self.cancel()
            return
        if self.task is not None:
            return
        words = self.session.voice.take_watch_words()
        if not words:
            return
        self.stopped = asyncio.Event()
        self.task = asyncio.create_task(self._run(words))
        self.task.add_done_callback(self._reply_done)

    def _reply_done(self, task):
        self.task = None
        if self.closing:
            self._close_chat()
        self.closing = False
        self.stopped.set()

    def cancel(self):
        if self.task is not None:
            if not self.closing:
                self.closing = True
                self.task.cancel()
        else:
            self._close_chat()

    async def stop(self):
        self.cancel()
        if self.task is not None:
            # Finish cancelling speech before thanks; /end runs independently.
            await self.stopped.wait()

    def _close_chat(self):
        chat_id, self.chat_id = self.chat_id, None
        if chat_id is not None:
            task = asyncio.create_task(self._end(chat_id))
            track_task(task, self.end_tasks)

    async def _end(self, chat_id):
        try:
            await self.session.app.conversation_end(chat_id, "finished")
        except Exception:
            pass   # best effort, never interrupt the dose or family confirmation

    async def _run(self, words):
        s = self.session
        try:
            if not self.allowed():
                return
            if self.chat_id is None:
                opened = await s.app.conversation_start(s.task_id, s.language, watch=True)
                self.chat_id = opened["conversation_id"]
            if not self.allowed():
                return
            answer = await s.app.conversation_turn(self.chat_id, words)
            if answer.get("risk"):
                # The same visit outcome as CHECKIN's _close_chat("risk").
                s.outcomes["checkin"] = "risk"
            if answer.get("risk") or answer.get("end"):
                self.disabled = True
            if (s.state != "WATCHING" or s.done_at is not None or not s._may_listen()
                    or not s.task.get("checkin")):
                return
            if not await s._say(answer.get("speech_text"), lively=False, clip=answer.get("clip")):
                raise RuntimeError("watch reply could not be spoken")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.disabled = True
            log.warning("slot %s: watch replies stopped (%s)", s.task_id, type(exc).__name__)
