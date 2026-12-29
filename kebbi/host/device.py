"""The robot's body: device/<name>.json, the one owner of every hardware value (PORT.md). The APK gets the same file from
build.ps1 -Device, and design/moves.py reads it through this module. MEDCARE_KEBBI_DEVICE names it (kebbi-air or
kebbi-3); without it, the Kebbi Air, the robot it was all measured on."""

import json
import os
from pathlib import Path

NAME = os.environ.get("MEDCARE_KEBBI_DEVICE") or "kebbi-air"
PATH = Path(__file__).resolve().parents[1] / "device" / f"{NAME}.json"
PROFILE = json.loads(PATH.read_text(encoding="utf-8"))


def value(path: str):
    """One value by its dotted name ("neck.yaw"); None while it is not measured."""
    node = PROFILE
    for part in path.split("."):
        node = node[part]
    return node
