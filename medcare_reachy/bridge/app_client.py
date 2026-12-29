"""Async client for the app's private device API (/api/device/*, port 8001)."""

import asyncio
import json
import logging
import time
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10.0
METRICS_TIMEOUT = 3.0   # timings only: never keep a conversation waiting on them
FAMILY_ANSWER_TIMEOUT = 5.0   # one poll for family's answer: the robot asks again 3 s later
SPEECH_CLIP_TIMEOUT = 5.0     # a sentence in the live voice: Matcha says it after this long (the server waits 8 s)
STT_TIMEOUT = 8.0             # the 「我吃完了」 listener's segment as text from the server: the robot's own after this
STT_BACKOFF_SECONDS = 60.0    # ... and after a timeout or no connection, the robot's own at once for this long
WAKE_CONNECT_TIMEOUT = 5.0    # the wake call's utterance (bridge/wake.py): connecting to the server at most this long,
WAKE_READ_TIMEOUT = 10.0      # ... and its answer (SenseVoice on the server: ~0.3 s) at most this long, then a retry
LIVE_PATH = "/api/device/conversations/live"   # the live chat's WebSocket (bridge/live.py)
CALL_PATH = "/api/device/call"                 # a family call's WebSocket (bridge/call.py)


class BridgeError(Exception):
    """`detail` is the error body's "detail"; `body` the whole JSON body (a refusal carries more fields)."""

    def __init__(self, message: str = "", status: int | None = None, detail=None, body: dict | None = None):
        super().__init__(message or str(detail or status or ""))
        self.status = status
        self.detail = detail
        self.body = body


class AppUnreachable(BridgeError):
    """Network failure or a 5xx other than 503: the app is effectively gone."""


class NotAuthorised(BridgeError):
    """401/403: token revoked or robot consent withdrawn."""


class SessionLost(BridgeError):
    """409: the monitor session (or the dose/task it referred to) no longer exists server-side."""


class BusyOtherClient(SessionLost):
    """409 busy_other_client: a browser session holds this dose."""


# Overdose protection: why the server won't start or record a dose now.
DOSE_REFUSALS = frozenset({"dose_not_due_yet", "dose_too_soon", "daily_max_reached", "dose_expired"})


class DoseRefused(SessionLost):
    """409 from overdose protection: the dose isn't due yet, comes too soon after the last one, would pass the day's
    maximum, or was missed too long ago. `detail` is that code and `body` the server's fields, among them
    `speech_text`, one sentence for Reachy to say why (Simplified Chinese for its voice, or English)."""

    @property
    def intk_id(self) -> int | None:
        value = (self.body or {}).get("intk_id")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @property
    def speech_text(self) -> str | None:
        text = (self.body or {}).get("speech_text")
        return text.strip() if isinstance(text, str) and text.strip() else None

    @property
    def clip(self) -> dict | None:
        """The sentence in the live voice ({"id": "speech", "key"}: AppClient.speech_clip), when the server sent one."""
        clip = (self.body or {}).get("clip")
        return clip if isinstance(clip, dict) else None


class ServiceUnavailable(BridgeError):
    """503: identity/emotion models are not ready."""


class RequestRejected(BridgeError):
    """Any other 4xx."""


def _body(response: httpx.Response) -> tuple:
    """(detail, body) of an error response: FastAPI's {"detail": ...}, or a refusal's {"detail": code, ...fields}."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return response.text or None, None
    return body.get("detail"), body


def _refusal(detail, body) -> dict | None:
    """The fields of an overdose-protection refusal: flat, as main.py sends them, or nested in "detail" (an
    HTTPException with a dict detail). None for any other 409."""
    for fields in (body, detail):
        if not isinstance(fields, dict):
            continue
        code = fields.get("detail") if isinstance(fields.get("detail"), str) else fields.get("code")
        if code in DOSE_REFUSALS:
            return {**fields, "detail": code}
    return None


def _is_busy(detail) -> bool:
    if isinstance(detail, dict):
        return "busy_other_client" in (detail.get("code"), detail.get("error"), detail.get("detail"))
    return isinstance(detail, str) and "busy_other_client" in detail


class AppClient:
    def __init__(self, base_url: str, token: str, *, transport: httpx.AsyncBaseTransport | None = None,
                 clock=time.monotonic, timeout: float = DEFAULT_TIMEOUT):
        self._base_url, self._token = base_url.rstrip("/"), token   # the live chat's WebSocket (live_url, auth_header)
        self._http = httpx.AsyncClient(base_url=self._base_url, transport=transport, timeout=timeout,
                                       headers={"Authorization": f"Bearer {token}"})
        self._clock = clock
        # First failure time of the current outage; the slot session fails closed on it.
        self.unreachable_since: float | None = None
        self._stt_skip_until = float("-inf")   # stt(): no request before then (STT_BACKOFF_SECONDS)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, path: str, *, track_outage: bool = True, **kwargs):
        """`track_outage=False`: a failure of this best-effort request still raises AppUnreachable, but doesn't
        start an outage (`unreachable_since`, which makes the slot session fail closed)."""
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            if track_outage:
                self._unreachable()
            raise AppUnreachable(f"{method} {path}: {exc!r}") from exc
        status = response.status_code
        if status >= 500 and status != 503:
            if track_outage:
                self._unreachable()
            raise AppUnreachable(f"{method} {path}: HTTP {status}", status)
        self.unreachable_since = None
        if status == 204:
            return None
        if status < 300:
            return response.json() if response.content else None
        detail, body = _body(response)
        if status in (401, 403):
            raise NotAuthorised(status=status, detail=detail, body=body)
        if status == 409:
            refusal = _refusal(detail, body)
            if refusal is not None:
                raise DoseRefused(status=status, detail=refusal["detail"], body=refusal)
            raise (BusyOtherClient if _is_busy(detail) else SessionLost)(status=status, detail=detail, body=body)
        if status == 503:
            raise ServiceUnavailable(status=status, detail=detail, body=body)
        raise RequestRejected(f"{method} {path}: HTTP {status} {detail}", status, detail, body)

    def _unreachable(self) -> None:
        if self.unreachable_since is None:
            self.unreachable_since = self._clock()

    # ── tasks ────────────────────────────────────────────────────────────
    async def tasks_next(self, wait: float = 25) -> dict | None:
        wait = max(0, min(25, int(wait)))
        return await self._request("GET", "/api/device/tasks/next", params={"wait": wait},
                                   timeout=wait + DEFAULT_TIMEOUT)

    async def tasks_current(self) -> dict | None:
        return await self._request("GET", "/api/device/tasks/current")

    async def task_status(self, task_id: str, status: str, detail: dict | None = None) -> dict | None:
        return await self._request("POST", f"/api/device/tasks/{task_id}/status",
                                   json={"status": status, "detail": detail})

    async def confirmation(self, task_id: str, intk_id: int, source: str, evidence: dict | None) -> dict | None:
        return await self._request("POST", f"/api/device/tasks/{task_id}/confirmation",
                                   json={"intk_id": intk_id, "source": source, "evidence": evidence})

    async def patient_answer(self, task_id: str, confirmation_id: str, answer: str) -> dict | None:
        """The patient's own spoken answer to a request ("taken" or "not_taken"; the task's `patient_answers`). The
        server's {"status", "resolution"}: "confirmed", "denied", "expired" (overdose protection refused the dose), or
        None when it changed nothing."""
        return await self._request("POST", f"/api/device/tasks/{task_id}/confirmation/answer",
                                   json={"confirmation_id": confirmation_id, "answer": answer})

    async def extra_event(self, task_id: str, event_id: str, decision: str, confidence: float) -> dict | None:
        return await self._request("POST", f"/api/device/tasks/{task_id}/extra-event",
                                   json={"event_id": event_id, "decision": decision, "confidence": confidence})

    async def task_event(self, task_id: str, intk_id: int, outcome: str, evidence: dict | None) -> dict | None:
        """A watched dose that ended without a result (not_seen, patient_left): the server sends family the
        camera's clip of it. Best effort: a failure never starts an outage."""
        return await self._request("POST", f"/api/device/tasks/{task_id}/event", track_outage=False,
                                   json={"intk_id": intk_id, "outcome": outcome, "evidence": evidence})

    async def family_answer(self, task_id: str, confirmation_id: str | None = None) -> dict | None:
        """What family answered on LINE to the task's confirmation request (the quick fixes of 19 Oct 2026): the
        request `confirmation_id` names (the id its POST answered), else the task's newest. The server's answer
        ({"confirmation_id", "status": open|confirmed|denied|expired, "intk_ids", ...}, or {"status": "none"}), or
        None on any failure: the robot polls it while it waits (session.AWAIT_FAMILY), and a failed poll is only a
        poll without an answer. Never raises (tick() reads a 404 as the task gone) and never starts an outage, save
        NotAuthorised (401/403: the device revoked or its consent withdrawn), on which the robot fails closed."""
        params = {"id": confirmation_id} if confirmation_id else {}
        try:
            found = await self._request("GET", f"/api/device/tasks/{task_id}/confirmation", track_outage=False,
                                        params=params, timeout=FAMILY_ANSWER_TIMEOUT)
        except NotAuthorised:
            raise
        except Exception as exc:   # BridgeError, a body that is no JSON
            log.debug("family answer for task %s not read: %r", task_id, exc)
            return None
        return found if isinstance(found, dict) else None

    async def med_clip(self, med_id: int, position: int, language: str, etag: str | None = None):
        """The server's spoken prompt for a medicine (services/med_clips.py): (WAV bytes, key), "unchanged" when
        `etag` still names the server's clip, or None when the server has none or cannot be reached (the robot then
        says its generic prompt). Never raises and never starts an outage."""
        return await self._conditional_get(f"/api/device/clips/med/{int(med_id)}",
                                           {"position": int(position), "language": language}, etag, None)

    async def line_clip(self, line_id: str, language: str, etag: str | None = None):
        """One of Reachy's own lines in the server's live voice (services/voice_lines.py, bridge/lines.py): (WAV
        bytes, key), "unchanged" when `etag` still names the server's copy, "missing" when the server has none to
        serve now (404: no live voice, an unknown id, or a per-patient line without check-in consent; the robot drops
        its copy), or None when the server cannot be reached or fails (the robot keeps what it has). Never raises and
        never starts an outage."""
        return await self._conditional_get(f"/api/device/clips/line/{line_id}",
                                           {"language": language}, etag, "missing")

    async def _conditional_get(self, path: str, params: dict, etag: str | None, missing):
        """Shared clip cache response handling; each caller chooses its 404 result."""
        headers = {"If-None-Match": f'"{etag}"'} if etag else {}
        try:
            response = await self._http.get(path, headers=headers,
                                            params=params, timeout=40.0)
        except httpx.HTTPError:
            return None
        if response.status_code == 304:
            return "unchanged"
        if response.status_code == 404:
            return missing
        if response.status_code != 200 or not response.content:
            return None
        return response.content, response.headers.get("ETag", "").strip('"')

    async def speech_clip(self, key: str, language: str) -> bytes | None:
        """A sentence the server sent as text (the text chat's opening or reply, a refusal's sentence) in its live
        voice (services/speech_clips.py): the WAV of the key the answer's `clip` named, or None when the server has
        none (404: never issued, expired, failed or not ready in time), fails or cannot be reached; Reachy then says
        the words with Matcha. Never raises and never starts an outage."""
        try:
            response = await self._http.get(f"/api/device/clips/speech/{quote(str(key), safe='')}",
                                            params={"language": language}, timeout=SPEECH_CLIP_TIMEOUT)
        except httpx.HTTPError:
            return None
        if response.status_code != 200 or not response.content:
            return None
        return response.content

    async def stt(self, pcm16: bytes, language: str) -> str | None:
        """One speech segment of the 「我吃完了」 listener (raw PCM16 mono 16 kHz) as text, from the server's cloud
        speech-to-text (POST /api/device/stt, CONTRACT2 of 19 Oct 2026): the transcript ("" when nothing was said), or
        None on any failure (404 no_cloud_stt: no live voice target or no current microphone consent; 413 or 422: too
        long or too short; 502 stt_failed; no answer within STT_TIMEOUT in all; no network): the listener then decodes
        it on the robot (voice.DoneListener). After a timeout or no connection it answers None at once for
        STT_BACKOFF_SECONDS (one WARNING), so a slow cloud does not cost each segment STT_TIMEOUT first; a
        quick refusal (404, 502) is asked again at the next segment. Never raises and never starts an outage; the
        audio and the words are never logged."""
        if self._clock() < self._stt_skip_until:
            return None
        try:
            response = await asyncio.wait_for(
                self._http.post("/api/device/stt", content=bytes(pcm16), params={"language": language},
                                headers={"Content-Type": "application/octet-stream"}, timeout=STT_TIMEOUT),
                STT_TIMEOUT)
            body = response.json() if response.status_code == 200 else None
        except (httpx.TimeoutException, httpx.NetworkError, asyncio.TimeoutError) as error:
            self._stt_skip_until = self._clock() + STT_BACKOFF_SECONDS
            log.warning("the server's speech-to-text did not answer (%s); the robot decodes by itself for %.0f s",
                        type(error).__name__, STT_BACKOFF_SECONDS)
            return None
        except (httpx.HTTPError, ValueError):
            return None
        text = body.get("text") if isinstance(body, dict) else None
        return text.strip() if isinstance(text, str) else None

    async def wake(self, pcm16: bytes, language: str, word: str, request_id: str):
        """The wake call (robot app 0.18.6, bridge/wake.py): the utterance the robot's spotter heard its name in (raw
        PCM16 mono 16 kHz) to POST /api/device/wake, with `language`, the spotter's `word` and `request_id` (the same
        on a retry). A wake.WakeAnswer: the status, the body's detail, a 429's Retry-After (seconds) and a 200's
        task_id; status None when no answer came within WAKE_CONNECT_TIMEOUT / WAKE_READ_TIMEOUT (detail: the
        failure's name). Without audio it says `touch`: a pat on the head (wake.TOUCH). Never raises, never starts an
        outage, and never logs the audio."""
        from medcare_reachy.bridge.wake import WakeAnswer

        try:
            response = await asyncio.wait_for(self._http.post(
                "/api/device/wake", content=bytes(pcm16),
                params={"language": language, "word": word, "request_id": request_id,
                        **({} if pcm16 else {"touch": "true"})},
                headers={"Content-Type": "application/octet-stream"},
                timeout=httpx.Timeout(WAKE_READ_TIMEOUT, connect=WAKE_CONNECT_TIMEOUT)),
                WAKE_CONNECT_TIMEOUT + WAKE_READ_TIMEOUT + 1.0)
        except (httpx.HTTPError, asyncio.TimeoutError, OSError) as error:
            return WakeAnswer(None, type(error).__name__)
        detail, body = _body(response)
        task_id = body.get("task_id") if isinstance(body, dict) and response.status_code == 200 else None
        retry_after = None
        if response.status_code == 429:
            try:
                retry_after = float(response.headers.get("Retry-After", ""))
            except ValueError:
                retry_after = None
        return WakeAnswer(response.status_code, detail if isinstance(detail, str) else None, retry_after,
                          str(task_id) if task_id else None)

    async def heartbeat(self, payload: dict, camera: dict | None = None) -> dict:
        """`camera`: the camera watchdog's snapshot (state, fps, since, media), sent as "camera" when given. Servers
        before it ignore the key."""
        body = payload if camera is None else {**payload, "camera": camera}
        return await self._request("POST", "/api/device/heartbeat", json=body) or {}

    # ── monitor ──────────────────────────────────────────────────────────
    async def monitor_start(self, mode: str, intk_id: int | None, task_id: str, companion: bool = False) -> dict:
        body = {"mode": mode, **({} if intk_id is None else {"intk_id": intk_id}), "task_id": task_id,
                **({"companion": True} if companion else {})}
        return await self._request("POST", "/api/device/monitor/start", json=body)

    async def monitor_landmarks(self, packet: dict) -> dict:
        return await self._request("POST", "/api/device/monitor/landmarks", json=packet)

    async def monitor_vision(self, session_id: str, generation: str, frame_seq: int, jpeg: bytes) -> dict:
        return await self._request(
            "POST", "/api/device/monitor/vision",
            data={"session_id": session_id, "generation": generation, "frame_seq": str(frame_seq)},
            files={"file": ("frame.jpg", jpeg, "image/jpeg")})

    async def monitor_frame(self, session_id: str, generation: str, frame_seq: int, timestamp: float,
                            jpeg: bytes, emotion: dict | None = None) -> dict:
        """A camera frame for the server to compute the landmarks of (`timestamp`: capture time, seconds).

        `emotion`: the robot's own multimodal score of the verified face on a recent frame ({"probabilities",
        "target_box", "timestamp"}), as a JSON form field. Servers before the multimodal update ignore it.
        """
        data = {"session_id": session_id, "generation": generation, "frame_seq": str(frame_seq),
                "timestamp": repr(float(timestamp))}
        if emotion is not None:
            data["emotion"] = json.dumps(emotion)
        return await self._request(
            "POST", "/api/device/monitor/frame", data=data,
            files={"file": ("frame.jpg", jpeg, "image/jpeg")})

    # ── check-in conversation (text only: speech is turned into text on the robot) ──
    async def conversation_start(self, task_id: str, language: str, companion: bool = False, watch: bool = False) -> dict:
        """`companion`: a companion session (robot app 0.9.0), which the server ends only on a goodbye or a risk,
        never at its patient-turn limit. Sent only when true: an older server gets the same request as before."""
        body = {"task_id": task_id, "language": language, **({"companion": True} if companion else {})}
        if watch:
            body["watch"] = True
        return await self._request("POST", "/api/device/conversations", json=body)

    async def conversation_turn(self, conversation_id: str, text: str, metrics: dict | None = None) -> dict:
        """One thing the patient said, with how long hearing it took (`metrics`: milliseconds, no audio).

        The answer carries `reply_turn_id`, the server's id of Reachy's reply, for `conversation_turn_metrics`.
        """
        # The server gives the model LLM_DEADLINE_SECONDS (8 s by default); older servers waited up to 2 x 25 s.
        return await self._request("POST", f"/api/device/conversations/{conversation_id}/turn",
                                   json={"text": text, "metrics": metrics}, timeout=60)

    async def conversation_turn_metrics(self, conversation_id: str, turn_id: int, metrics: dict) -> dict | None:
        """How long one of Reachy's lines took to arrive and to speak (milliseconds); merged into that turn.

        Timings only: a slow or failing metrics endpoint must never make the slot session fail closed.
        """
        return await self._request("POST", f"/api/device/conversations/{conversation_id}/turns/{turn_id}/metrics",
                                   json={"metrics": metrics}, timeout=METRICS_TIMEOUT, track_outage=False)

    async def conversation_end(self, conversation_id: str, reason: str) -> dict | None:
        return await self._request("POST", f"/api/device/conversations/{conversation_id}/end",
                                   json={"reason": reason})

    async def monitor_end(self, session_id: str, generation: str) -> dict | None:
        return await self._request("POST", "/api/device/monitor/end",
                                   json={"session_id": session_id, "generation": generation})

    # ── live chat (a WebSocket of its own: bridge/live.py) ──────────────
    def live_url(self) -> str:
        """The live chat's WebSocket address on this client's server (the settings page takes only http:// and https://
        addresses): ws:// for http://, wss:// for https://."""
        return self._ws_url(LIVE_PATH)

    def call_url(self) -> str:
        """A family call's WebSocket address on this client's server (bridge/call.py)."""
        return self._ws_url(CALL_PATH)

    def _ws_url(self, path: str) -> str:
        scheme, _, rest = self._base_url.partition("://")
        return f"{'wss' if scheme.lower() == 'https' else 'ws'}://{rest}{path}"

    def auth_header(self) -> dict:
        """The robot key, as the live chat's WebSocket sends it (the HTTP calls carry it already)."""
        return {"Authorization": f"Bearer {self._token}"}
