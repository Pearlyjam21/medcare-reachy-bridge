"""The robot's local copy of the server recording rate has one light owner."""

import ast
from pathlib import Path

from medcare_reachy.bridge import config, runner, vision_bench


def test_server_fps_value_and_caller_names_are_preserved():
    assert config.SERVER_FPS_MIN == 12.0
    assert runner.SERVER_FPS_MIN is config.SERVER_FPS_MIN
    assert vision_bench.SERVER_FPS_MIN is config.SERVER_FPS_MIN
    assert f"{vision_bench.SERVER_FPS_MIN:.0f}" == "12"


def test_server_fps_min_has_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "config.py"
    copies = []
    owner_count = 0
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                continue
            if not isinstance(node.value, ast.Constant) or node.value.value != 12.0:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(target, ast.Name) and "FPS_MIN" in target.id
                       for assignment in targets for target in ast.walk(assignment)):
                continue
            if path == owner:
                owner_count += 1
            else:
                copies.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not copies, copies
    assert owner_count == 1
