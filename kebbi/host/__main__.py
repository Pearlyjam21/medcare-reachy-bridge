"""小慈 on Kebbi: runs the robot app's bridge on this laptop with Kebbi as its body.

    start-kebbi.cmd           (the neck and the confirmed NUWA motions move: the user's choice of 12 Dec 2026)
    start-kebbi.cmd --still   (no motor moves)

The settings page (server address, robot key) is http://127.0.0.1:8043, this laptop only. Everything this program
keeps is under home/ in this folder (start-kebbi.cmd points the home folder there): settings.json with the robot
key, link.key shared with the APK, the voice models and the live voice's lines.
"""

import argparse
import logging
import logging.handlers
import queue
import secrets
import shutil
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from host.robot_app import ROBOT_APP   # before medcare_reachy: it finds it
from medcare_reachy import service as robot_service
from medcare_reachy.bridge import microphone, reachy_hardware
from medcare_reachy.service import BridgeService, default_bridge
from medcare_reachy.settings_store import SettingsError, SettingsStore
from medcare_reachy.web import register_routes

from host import device
from host.greeter import Greeter, MedCare
from host.link import KebbiLink
from host.moments import MEDICINE_STEPS, Moments, arms_down
from host.robot import EMOTIONS, NECK_MEASURED, KebbiRobot, read_emotions

log = logging.getLogger("kebbi")
reachy_hardware.MAX_DANCE_REPEAT = 1   # the chat asks for two rounds: Reachy's dances are short, Kebbi's takes 15 s

WEB_PORT = 8043   # 8042 is 小慈's own settings page
DATA = Path.home() / ".medcare_kebbi"
SERVER = "http://127.0.0.1:8001"   # the MedCare server's device port on this laptop: no tunnel in between
# What Kebbi's screen says, by the bridge's step (session.py's states; service.STEP_TEXT is the English page's).
CAPTIONS = {"WAKE": "吃藥時間到了", "ANNOUNCE": "吃藥時間到了", "SEARCHING": "我在找您，請到我面前來",
            "MEAL_ANSWER": "您吃過飯了嗎？", "MED_PROMPT": "請準備吃藥", "WATCHING": "請吃藥，我在看著",
            "AWAIT_FAMILY": "我在等家人確認", "CHECKIN": "我在聽您說話", "WIND_DOWN": "辛苦了"}
WAITING, NOT_PAIRED, NO_SERVER = "我在這裡陪您", "還沒有跟 MedCare 配對", "連不到 MedCare 伺服器"


MOMENT_SECONDS = 0.1
NO_VISIT = (None, "SLEEP", "CHECKIN", "WIND_DOWN")   # the steps without a medicine visit: a chat may be ended
RESTARTS = 8   # tries of up to 15 s each (service.stop)


class Volume(BaseModel):
    volume: int = Field(ge=0, le=100)


class GreeterUpdate(BaseModel):
    on: bool | None = None
    patient: int | None = None


def link_key(path: Path) -> bytes:
    """The key this laptop and the APK share; made once, put on Kebbi by install-kebbi.ps1 over USB."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32), encoding="ascii")
    return bytes.fromhex(path.read_text(encoding="ascii").strip())


def own_clips(folder: Path) -> Path:
    """The robot app keeps the spoken medicine names beside its own clips. Here that would be 小慈's code folder, so
    Kebbi gets a copy of the list they belong to in its own."""
    folder.mkdir(parents=True, exist_ok=True)
    for source in robot_service.CLIPS_DIR.glob("*.json"):
        shutil.copy2(source, folder / source.name)
    return folder


def caption(status: dict) -> str:
    if status["state"] == "not_configured":
        return NOT_PAIRED
    step = status.get("slot_state")
    if step:
        return CAPTIONS.get(step, "")
    server = status["server"]
    if server.get("state") == "not_authorised":
        return NOT_PAIRED
    return NO_SERVER if status["state"] != "running" or server.get("unreachable_for_seconds") else WAITING


class Visit:
    """The bridge's runner now, for what the robot app itself has no word for: emotions and touch."""

    def __init__(self, robot: KebbiRobot):
        self.robot, self.runner, self.moments = robot, None, Moments()
        self.greeter = None   # who her eyes look at while no visit is on
        robot.on_touch = self.touched

    def bridge(self, *args, on_runner, **options):
        def seen(runner):
            self.runner = runner
            on_runner(runner)
        return default_bridge(*args, seen, attach=lambda body: body, **options)

    def look(self, now: float) -> None:
        runner, robot = self.runner, self.robot
        slot = getattr(runner, "slot", None)
        step = getattr(slot, "state", None)
        if step == "SLEEP":
            step = None
        latest = runner.stream.latest if slot is not None else None
        # Whom a chat looks at is the robot app's rule. One before 0.18.46 does not say it: her eyes stay in the middle.
        greeted = self.greeter.face() if slot is None and self.greeter is not None else None
        robot.look_at(slot.chat_face() if hasattr(slot, "chat_face") else greeted)
        doses, outcomes = getattr(slot, "doses", None) or [], dict(getattr(slot, "outcomes", {}))
        robot.show(arms_down=arms_down(step, doses, outcomes))   # before the emotion that comes with the step
        for what, emotion in self.moments.see(now, step, bool(doses), latest, outcomes, robot.cheered_at):
            log.info("[EMOTION] %s %s", what, emotion)
            (robot.play if what == "play" else robot.base)(emotion)

    def touched(self, where: str, kind: str) -> None:
        """A touch anywhere while she rests wakes her to listen, as her name does (the same consents, switches and limits)."""
        runner = self.runner
        if runner is not None and runner.slot is None and runner.wake is not None:
            runner.wake.touched()


def use_account(service: BridgeService, key: str, sleep=time.sleep) -> None:
    """The robot key of the account that Kebbi's dashboard just connected it to: as a key saved on the settings page.
    The page sees that it worked when that account's robot comes online. It asks first whether a visit is on (the look
    message's `visit`), so one found here began in that second: the key waits for its end and is never dropped."""
    while service.status().get("slot_state") not in NO_VISIT:
        sleep(1.0)
    try:
        service.store.save({"device_token": key})
    except SettingsError as exc:
        log.warning("[ACCOUNT] not changed: %s", exc)
        return
    log.info("[ACCOUNT] Kebbi uses the robot key its dashboard sent")
    for _ in range(RESTARTS):   # a bridge that needs longer to stop is not started again by restart() itself
        service.restart()
        if service.status()["state"] not in ("stopping", "stopped"):
            return
    log.error("[ACCOUNT] the bridge did not start again: restart start-kebbi.cmd")


def web_app(service: BridgeService, robot: KebbiRobot, visit: "Visit") -> FastAPI:
    """The robot app's own settings page and API, plus the two daemon calls its microphone switch makes."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    register_routes(app, service)
    static = ROBOT_APP / "medcare_reachy" / "static"

    @app.get("/")
    def page():
        return FileResponse(static / "index.html")

    @app.get(microphone.CURRENT_PATH)
    def volume():
        return {"volume": robot.mic_volume}

    @app.post(microphone.SET_PATH)
    def set_volume(update: Volume):
        robot.set_mic_volume(update.volume)
        return {"volume": robot.mic_volume}

    # Trying her emotions one at a time, with a person next to Kebbi (never during a visit or a chat)
    @app.post("/api/emotion/{emotion}")
    def try_emotion(emotion: str):
        if emotion not in EMOTIONS:
            raise HTTPException(404, f"one of {', '.join(EMOTIONS)}")
        if getattr(visit.runner, "slot", None) is not None:
            raise HTTPException(409, "Kebbi is busy")
        robot.caption(f"{EMOTIONS[emotion]['zh']}")
        # read again: one that design/moves.py just wrote is tried without a new APK
        return {"emotion": emotion, "outcome": robot.perform(emotion, trying=True, **{"as": read_emotions()[emotion]}),
                "still": not robot.motion}

    @app.post("/api/still/{still}")
    def set_still(still: bool):
        robot.set_still(still)
        return {"still": not robot.motion}

    # The greeter's page: on or off, and who of the face service is this account's patient
    @app.get("/greeter")
    def greeter_page():
        return FileResponse(Path(__file__).parent / "greeter.html")

    @app.get("/api/greeter")
    def greeter_status():
        return visit.greeter.status()

    @app.get("/api/greeter/people")
    def greeter_people():
        try:
            return visit.greeter.known()
        except httpx.HTTPError as error:
            raise HTTPException(502, "the face service does not answer") from error

    @app.put("/api/greeter")
    def set_greeter(update: GreeterUpdate):
        if update.on is not None:
            visit.greeter.switch(update.on)
        if "patient" in update.model_fields_set:
            visit.greeter.set_patient(update.patient)
        return visit.greeter.status()

    app.mount("/static", StaticFiles(directory=static))
    return app


def main() -> None:
    parser = argparse.ArgumentParser(prog="start-kebbi", description="小慈 on Kebbi")
    parser.add_argument("--still", action="store_true", help="no motor moves; face, voice, camera and microphone only")
    parser.add_argument("--make-key", action="store_true", help="only make the link key (install-kebbi.ps1)")
    options = parser.parse_args()
    key = link_key(DATA / "link.key")
    if options.make_key:
        return
    DATA.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=[
        logging.StreamHandler(),   # its window, and the last few days in home/.medcare_kebbi/host.log
        logging.handlers.RotatingFileHandler(DATA / "host.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")])
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    robot_service.CLIPS_DIR = own_clips(DATA / "clips")
    store = SettingsStore(DATA / "settings.json")
    if not store.path.exists():
        # The laptop's server scores the emotion from the frames it gets anyway.
        store.save({"app_url": SERVER, "multimodal_emotion": False, "speech_wobble": False})
    link = KebbiLink(key, lambda *message: robot.on_message(*message), lambda hello: robot.on_connect(hello),
                     lambda: robot.on_disconnect())
    robot = KebbiRobot(link, f"http://127.0.0.1:{WEB_PORT}", motion=not options.still)
    visit = Visit(robot)
    service = BridgeService(robot, store, bridge=lambda body, settings, models, on_runner: visit.bridge(
        body, settings, models, on_runner=on_runner, store=store))
    greeter = visit.greeter = Greeter(robot, lambda: visit.runner, MedCare(store.load), path=DATA / "greeter.json")
    robot.known_faces = greeter.known_faces
    keys = queue.Queue()   # one thread takes them in turn, so the last button press wins
    robot.on_robot_key = keys.put
    if not NECK_MEASURED:
        log.warning("%s: the neck is not measured yet (device/%s.json): every motor stays still", device.NAME, device.NAME)
    log.info("waiting for Kebbi on port %d; motors %s; settings page http://127.0.0.1:%d", link.port,
             "still" if not robot.motion else "on (never the wheels)", WEB_PORT)
    link.start()
    service.start()
    stopping = threading.Event()

    def captions() -> None:
        while not stopping.wait(1.0):
            status = service.status()
            step = status.get("slot_state")
            robot.caption(not step and greeter.text or caption(status), step in MEDICINE_STEPS, step not in NO_VISIT)

    def emotions() -> None:
        while not stopping.wait(MOMENT_SECONDS):
            try:
                visit.look(time.monotonic())
            except Exception:   # a missing emotion never costs the visit anything
                log.exception("[EMOTION] failed")
                stopping.wait(5.0)

    def accounts() -> None:
        while True:
            use_account(service, keys.get())

    threading.Thread(target=accounts, name="kebbi-accounts", daemon=True).start()
    threading.Thread(target=captions, name="kebbi-captions", daemon=True).start()
    threading.Thread(target=emotions, name="kebbi-emotions", daemon=True).start()
    threading.Thread(target=greeter.run, args=(stopping,), name="kebbi-greeter", daemon=True).start()
    try:
        uvicorn.run(web_app(service, robot, visit), host="127.0.0.1", port=WEB_PORT, log_level="warning")
    finally:
        stopping.set()
        service.stop()
        link.close()


if __name__ == "__main__":
    main()
