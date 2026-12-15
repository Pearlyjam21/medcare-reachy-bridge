"""Which way Kebbi's neck really turns, measured with its own camera: python -m host.neck_check (the host stopped).

The camera sits in the head, so when the head turns left the picture's content moves right, and when it looks down the
content moves up. Moves the neck 20° to each side and 8° down and up; a person must be next to Kebbi."""

import logging
import math
import time
from pathlib import Path

import numpy as np

from host.link import CHECK_PORT, KebbiLink, wait_until   # noqa: E402
from host.robot import TAN_H, KebbiRobot   # noqa: E402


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
    focal = 320 / TAN_H
    for name, yaw, pitch in (("left", 20, 0), ("right", -20, 0), ("down", 0, 8), ("up", 0, -8)):
        robot.look(0, 0)
        time.sleep(1.8)
        front = picture(robot)
        robot.look(yaw, pitch)
        time.sleep(1.8)
        x, y, sure = shift(front, picture(robot))
        print(f"asked {name:5}: content moved {x:+4d} px right, {y:+4d} px down (if the sign is right: "
              f"{focal * math.tan(math.radians(yaw)):+.0f}, {-focal * math.tan(math.radians(pitch)):+.0f}), match {sure:.3f}")
    robot.look(0, 0)
    robot.caption("")
    robot.sleep()
    time.sleep(1.5)
    link.close()


if __name__ == "__main__":
    main()
