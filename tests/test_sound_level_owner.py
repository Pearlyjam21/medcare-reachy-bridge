"""Pin the sound boundary at both consumers and guard its one PCM owner."""

import ast
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from medcare_reachy.bridge import live, media
from medcare_reachy.bridge.tests.test_live import Chat
from medcare_reachy.bridge.tests.test_live_media import Media, Mini


@pytest.mark.parametrize("peak,sound", [(119, False), (120, False), (121, True), (-121, True)])
def test_sound_boundary_is_unchanged_in_both_consumers(peak, sound):
    assert live.ONSET_LEVEL == media.ONSET_LEVEL == 120
    assert media.LIVE_SOUND_LEVEL == 120 / 32768
    block = np.zeros(live.BLOCK_SAMPLES, dtype=np.int16)
    block[-1] = peak
    chat = Chat()
    chat.live._after_block(block, live.LIVE)
    assert chat.live._playing is sound
    assert ({"type": "playing"} in chat.live._outbox) is sound

    robot = media.ReachyRobot.attach(Mini(Media()))
    robot._gestures = Mock()
    assert robot.push_audio(block.astype(np.float32) / 32768)
    assert (robot._sound_at is not None) is sound
    assert robot._gestures.calm.call_count == int(sound)


def test_sound_level_has_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "media.py"
    duplicates = []
    for path in root.rglob("*.py"):
        if path == owner or "tests" in path.relative_to(root).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Compare)):
                continue
            parts = list(ast.walk(node))
            if not any(isinstance(part, ast.Constant) and part.value == 120 for part in parts):
                continue
            names = [part.id.lower() for part in parts if isinstance(part, ast.Name)]
            names += [part.attr.lower() for part in parts if isinstance(part, ast.Attribute)]
            # Ignore unrelated durations and string slices. Catch named thresholds,
            # inline peak comparisons, and the float conversion even under an alias.
            sound_name = any(any(word in name for word in ("sound", "onset", "level", "peak"))
                             for name in names)
            float_scale = any(isinstance(part, ast.Constant) and part.value == 32768 for part in parts)
            peak_check = isinstance(node, ast.Compare) and "abs" in names
            if sound_name or float_scale or peak_check:
                duplicates.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not duplicates, "Sound level outside media.py: " + ", ".join(duplicates)
