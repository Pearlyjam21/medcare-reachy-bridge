"""Settings-page API, mounted on the app's settings server (port 8042 on the robot)."""

from pydantic import BaseModel

from medcare_reachy.service import MicrophoneUnavailable, ServiceBusy
from medcare_reachy.settings_store import SettingsError, public_view


class ExpressRequest(BaseModel):
    affect: str | None = None     # "concern", "joy" or null (no posture)
    move: str | None = None       # a recorded emotion move, e.g. "downcast1", or null
    seconds: float = 6.0          # how long the posture is held before it is lifted (1-20)


class ConfigUpdate(BaseModel):
    app_url: str | None = None
    device_token: str | None = None
    language: str | None = None
    capture_fps: float | None = None
    vision_on_server: bool | None = None
    checkin_ack: bool | None = None
    checkin_gestures: bool | None = None
    multimodal_emotion: bool | None = None
    follow_face: bool | None = None
    follow_face_chat: bool | None = None
    idle_moves: bool | None = None
    speech_wobble: bool | None = None
    emotion_compute: str | None = None
    speaker_lead_seconds: float | None = None


def register_routes(api, service) -> None:
    from fastapi import Request

    @api.get("/api/config")
    def get_config():
        return public_view(service.store.load())

    @api.post("/api/config")
    def save_config(update: ConfigUpdate):
        from fastapi.responses import JSONResponse

        try:
            settings = service.store.save(update.model_dump())
        except SettingsError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        service.restart()
        return {"config": public_view(settings), "status": service.status()}

    @api.get("/api/status")
    def get_status():
        return service.status()

    @api.post("/api/restart")
    def restart():
        service.restart()
        return service.status()

    @api.post("/api/express")
    def express(request: ExpressRequest):
        """A test of Reachy's body language on the real robot, from the laptop, without a chat: the posture
        (`affect`: concern, joy) and one recorded emotion move (`move`, media.MOVE_LIBRARIES "emotion"), as the live
        chat's `express` message would show them, for `seconds`. Refused (409) while a reminder or a chat runs."""
        from fastapi.responses import JSONResponse

        try:
            return service.express(request.affect, request.move, request.seconds)
        except ServiceBusy as exc:
            return JSONResponse({"detail": str(exc)}, status_code=409)

    @api.post("/api/petting/test")
    def petting_test():
        from fastapi.responses import JSONResponse

        try:
            return service.petting_test()
        except ServiceBusy as exc:
            return JSONResponse({"detail": str(exc)}, status_code=409)

    @api.post("/api/microphone")
    async def microphone(request: Request):
        """The Reachy card's microphone button (quick fix 9): the server calls this right after the button's PATCH,
        with the key every heartbeat sends in `control`. Body {"muted": true|false}; answers {"muted", "volume"} (the
        daemon's volume after the change, null when it could not be read). 401 for a wrong or missing key, checked
        before the body is read (nothing changes); 422 when "muted" is no JSON boolean; 503 "daemon_unavailable" when
        the daemon could not take it, "bridge_not_running" without a bridge. Allowed while a reminder or a chat runs."""
        from fastapi.concurrency import run_in_threadpool
        from fastapi.responses import JSONResponse

        if not service.control_allowed(request.headers.get("authorization")):
            return JSONResponse({"detail": "invalid_control_key"}, status_code=401)
        try:
            body = await request.json()
        except ValueError:   # no body, or one that is no JSON
            body = None
        muted = body.get("muted") if isinstance(body, dict) else None
        if not isinstance(muted, bool):
            return JSONResponse({"detail": "muted must be true or false"}, status_code=422)
        try:
            return await run_in_threadpool(service.set_microphone, muted)
        except MicrophoneUnavailable as exc:
            return JSONResponse({"detail": exc.detail}, status_code=503)
