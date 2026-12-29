"""Which way Kebbi's neck really turns, measured with its own camera: python -m host.neck_check (the host stopped).

The camera sits in the head, so when the head turns left the picture's content moves right, and when it looks down the
content moves up. Moves the neck 20° to each side and 8° down and up (less where device/<name>.json allows less); a
person must be next to Kebbi. It also prints the camera's horizontal view that each sideways shift implies: the value
for camera.hfov_deg."""

import logging
import math
import time
from pathlib import Path

import numpy as np

from host.link import CHECK_PORT, KebbiLink, wait_until   # noqa: E402
from host import device   # noqa: E402
from host.robot import NECK_MEASURED, NECK_PITCH, NECK_YAW, TAN_H, KebbiRobot   # noqa: E402


def picture(robot) -> np.ndarray:
    for _ in range(3):   # the two frames before this moment may still show the move
        until = time.monotonic() + 2
        while (frame := robot.get_camera_frame()) is None and time.monotonic() < until:
            pass
    if frame is None:
        raise SystemExit("no camera frames")
    gray = frame.mean(axis=2)
    return (gray - gray.mean()) * np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))


def shift(before: np.ndarray, after: np.ndarray) -> tuple[int, int, float]:
    """How far the content moved (right +, down +), in pixels, and how sure the match is."""
    spectrum = np.fft.rfft2(after) * np.conj(np.fft.rfft2(before))
    match = np.fft.irfft2(spectrum / (np.abs(spectrum) + 1e-6), before.shape)
    y, x = np.unravel_index(np.argmax(match), match.shape)
    height, width = before.shape
    return int((x + width // 2) % width - width // 2), int((y + height // 2) % height - height // 2), float(match.max())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not NECK_MEASURED:
        raise SystemExit(f"device/{device.NAME}.json has no neck range yet: put a small one in first, with the user watching")
    key = bytes.fromhex((Path.home() / ".medcare_kebbi" / "link.key").read_text().strip())
    link = KebbiLink(key, lambda *m: robot.on_message(*m), lambda hello: robot.on_connect(hello),
                     lambda: robot.on_disconnect(), port=CHECK_PORT)
    robot = KebbiRobot(link, "", motion=True)
    link.start()
    if not wait_until(lambda: link.connected, 20):
        raise SystemExit("Kebbi did not connect")
    robot.wake()
    robot.caption("我要轉頭了，請等我 20 秒")
    time.sleep(3)
    turn, nod = min(20, NECK_YAW), min(8, NECK_PITCH)   # the Air: 20 and 8, as before
    for name, yaw, pitch in (("left", turn, 0), ("right", -turn, 0), ("down", 0, nod), ("up", 0, -nod)):
        robot.look(0, 0)
        time.sleep(1.8)
        front = picture(robot)
        robot.look(yaw, pitch)
        time.sleep(1.8)
        x, y, sure = shift(front, picture(robot))
        expected = "" if TAN_H is None else (f" (if the sign is right: {320 / TAN_H * math.tan(math.radians(yaw)):+.0f}, "
                                              f"{-320 / TAN_H * math.tan(math.radians(pitch)):+.0f})")
        view = (f", horizontal view {2 * math.degrees(math.atan(320 * math.tan(math.radians(abs(yaw))) / abs(x))):.1f}°"
                if yaw and x else "")
        print(f"asked {name:5} ({yaw:+.0f}°, {pitch:+.0f}°): content moved {x:+4d} px right, {y:+4d} px down{expected}, "
              f"match {sure:.3f}{view}")
    robot.look(0, 0)
    robot.caption("")
    robot.sleep()
    time.sleep(1.5)
    link.close()


if __name__ == "__main__":
    main()
