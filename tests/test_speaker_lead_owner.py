"""Speaker lead values, form validation, startup clamp, and Python ownership."""

import ast
from pathlib import Path

import pytest

from medcare_reachy import service, settings_store
from medcare_reachy.bridge import live


ROOT = Path(__file__).resolve().parents[1] / "medcare_reachy"
CASES = [({}, 0.3, 0.3), ({"speaker_lead_seconds": 0}, 0.0, 0.0),
         ({"speaker_lead_seconds": 0.5}, 0.5, 0.5), ({"speaker_lead_seconds": 0.51}, None, 0.5),
         ({"speaker_lead_seconds": -0.1}, None, 0.0), ({"speaker_lead_seconds": "soon"}, None, None)]


def test_speaker_lead_values_and_compatibility_names():
    assert settings_store.DEFAULT_SPEAKER_LEAD == 0.3
    assert settings_store.MAX_SPEAKER_LEAD == 0.5
    assert settings_store.DEFAULTS["speaker_lead_seconds"] == settings_store.DEFAULT_SPEAKER_LEAD
    assert live.SPEAKER_LEAD_SECONDS == settings_store.DEFAULT_SPEAKER_LEAD
    assert live.SPEAKER_LEAD_MAX_SECONDS == settings_store.MAX_SPEAKER_LEAD
    assert service.DEFAULT_SPEAKER_LEAD == settings_store.DEFAULT_SPEAKER_LEAD
    assert service.MAX_SPEAKER_LEAD == settings_store.MAX_SPEAKER_LEAD


@pytest.mark.parametrize("update, validated, clamped", CASES)
def test_speaker_lead_form_validation(update, validated, clamped, tmp_path):
    store = settings_store.SettingsStore(tmp_path / "settings.json")
    if validated is None:
        with pytest.raises(settings_store.SettingsError) as error:
            store.save(update)
        assert str(error.value) == "Speaker lead must be a number of seconds from 0 to 0.5"
        assert not store.path.exists()
    else:
        assert store.save(update)["speaker_lead_seconds"] == validated
    # Also exercise validate's own fallback, without load() filling the missing setting.
    settings = {key: value for key, value in settings_store.DEFAULTS.items() if key != "speaker_lead_seconds"}
    if validated is not None:
        assert settings_store.validate({**settings, **update})["speaker_lead_seconds"] == validated


@pytest.mark.parametrize("update, validated, clamped", CASES)
def test_speaker_lead_startup_clamp(update, validated, clamped):
    # Execute the actual startup assignment in isolation: no daemon, models, threads or network.
    # Existing test_app coverage checks that default_bridge hands its result to the runner.
    path = ROOT / "service.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    bridge = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                  and node.name == "default_bridge")
    assignments = [node for node in bridge.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "speaker_lead"
                           for target in node.targets)]
    assert len(assignments) == 1
    statement = ast.Module(body=assignments, type_ignores=[])
    namespace = {**vars(service), "settings": update}
    if clamped is None:
        with pytest.raises(ValueError, match="could not convert string to float: 'soon'"):
            exec(compile(statement, str(path), "exec"), namespace)
    else:
        exec(compile(statement, str(path), "exec"), namespace)
        assert namespace["speaker_lead"] == clamped


def test_speaker_lead_numbers_have_one_owner():
    owner = ROOT / "settings_store.py"
    copies = []

    def lead_number(node):
        return any(isinstance(part, ast.Constant) and type(part.value) in (int, float)
                   and part.value in (0.3, 0.5) for part in ast.walk(node))

    for path in ROOT.rglob("*.py"):
        if path == owner:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            duplicate = False
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [part.id if isinstance(part, ast.Name) else part.attr
                         for target in targets for part in ast.walk(target)
                         if isinstance(part, (ast.Name, ast.Attribute))]
                duplicate = (any("SPEAKER_LEAD" in name.upper() for name in names)
                             and node.value is not None and lead_number(node.value))
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "get" and len(node.args) >= 2
                  and isinstance(node.args[0], ast.Constant) and node.args[0].value == "speaker_lead_seconds"):
                duplicate = lead_number(node.args[1])
            elif isinstance(node, ast.Dict):
                duplicate = any(isinstance(key, ast.Constant) and key.value == "speaker_lead_seconds"
                                and lead_number(value) for key, value in zip(node.keys, node.values))
            if duplicate:
                copies.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not copies, copies
