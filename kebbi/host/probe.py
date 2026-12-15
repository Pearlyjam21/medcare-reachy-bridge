"""Checks Kebbi's link, camera, microphone and speaker without MedCare: python -m host.probe (motors still)."""

import logging
import sys
import time
from pathlib import Path

import numpy as np

from host.link import CHECK_PORT, KebbiLink, wait_until   # noqa: E402
from host.robot import KebbiRobot   # noqa: E402


def hear(robot, seconds: float) -> np.ndarray:
    parts, until = [], time.monotonic() + seconds
    while time.monotonic() < until:
        chunk = robot.get_audio()
        parts += [] if chunk is None else [chunk[0]]
        time.sleep(0.01)
    return np.concatenate(parts) if parts else np.zeros(1, np.float32)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    key = bytes.fromhex((Path.home() / ".medcare_kebbi" / "link.key").read_text().strip())
    link = KebbiLink(key, lambda *m: robot.on_message(*m), lambda hello: robot.on_connect(hello),
                     lambda: robot.on_disconnect(), port=CHECK_PORT)
    robot = KebbiRobot(link, "")
    link.start()
    if not wait_until(lambda: link.connected, 20):
        raise SystemExit("Kebbi did not connect")
    robot.wake()
    robot.caption("測試中")
    hear(robot, 2)
    times, frame, until = [], None, time.monotonic() + 8
    while time.monotonic() < until:
        new = robot.get_camera_frame()
        if new is not None:
            frame = new
            times.append(time.monotonic())
    if len(times) > 1:
        print(f"camera {(len(times) - 1) / (times[-1] - times[0]):.1f} fps, longest gap {max(np.diff(times)):.3f} s, "
              f"frame {frame.shape}, brightness {frame.mean():.0f}")
    else:
        print("camera: no frames")
    hear(robot, 0.1)
    quiet = hear(robot, 3)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) * 32768   # noqa: E731
    print(f"microphone {len(quiet) / 3:.0f} samples/s, room level {rms(quiet):.0f}")
    robot.caption("請對我說幾句話")
    levels = [round(rms(hear(robot, 0.5))) for _ in range(24)]
    print(f"while someone was asked to talk, level every 0.5 s: {levels}")
    robot.caption("測試中")
    t = np.arange(16000 * 2) / 16000
    robot.gesture("speak")
    robot.push_audio((0.15 * np.sin(2 * np.pi * 440 * t) * np.minimum(1, t * 10)).astype(np.float32))
    heard = hear(robot, 2)
    robot.gesture(None)
    spectrum = np.abs(np.fft.rfft(heard)) / len(heard) * 2 * 32768
    band = (np.fft.rfftfreq(len(heard), 1 / 16000) > 430) & (np.fft.rfftfreq(len(heard), 1 / 16000) < 450)
    print(f"while a 440 Hz tone plays: level {rms(heard):.0f}, the tone itself {spectrum[band].max():.0f} (played at 4915)")
    robot.express("joy")
    time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 1)
    robot.sleep()
    robot.caption("")
    time.sleep(0.5)
    link.close()


if __name__ == "__main__":
    main()
