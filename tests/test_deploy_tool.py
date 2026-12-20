"""tools/deploy_to_robot.py: which voice clips a deploy renders again, and the words it gives the voice."""

import copy
import importlib.util
import io
import json
from pathlib import Path

import pytest

from medcare_reachy.bridge.clips import load_manifest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "deploy_to_robot.py"
spec = importlib.util.spec_from_file_location("deploy_to_robot", TOOL)
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def letters(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def test_every_clip_has_simplified_words_written_for_its_current_text():
    manifest = load_manifest()
    assert set(deploy.SPOKEN) == set(manifest["clips"])
    for clip_id, (written_for, spoken) in deploy.SPOKEN.items():
        assert written_for == manifest["clips"][clip_id]["zh-TW"], f"update SPOKEN[{clip_id!r}] in the deploy tool"
        assert len(letters(spoken)) == len(letters(written_for)), clip_id   # the same sentence, character by character
        assert deploy.spoken_text(clip_id, manifest) == spoken


def test_a_changed_clip_is_rendered_on_a_robot_set_up_before_the_render_record():
    manifest = load_manifest()
    installed = copy.deepcopy(manifest)   # the app on the robot before this deploy, with the old wording
    installed["clips"]["confirm_with_caregiver"]["zh-TW"] = "謝謝您。我會請家人確認這種藥。"
    on_robot = set(manifest["clips"])
    rendered, stale = deploy.plan_clips(manifest, None, installed, on_robot)
    assert stale == ["confirm_with_caregiver"]
    assert rendered["confirm_with_caregiver"] == "謝謝您。我會請家人確認這種藥。"
    assert rendered["say_when_done"] == manifest["clips"]["say_when_done"]["zh-TW"]   # not rendered again


def test_the_render_record_decides_once_it_exists():
    manifest = load_manifest()
    record = {clip_id: entry["zh-TW"] for clip_id, entry in manifest["clips"].items()}
    on_robot = set(manifest["clips"])
    assert deploy.plan_clips(manifest, record, None, on_robot)[1] == []
    changed = copy.deepcopy(manifest)
    changed["clips"]["help"]["zh-TW"] = "需要幫忙嗎？"
    assert deploy.plan_clips(changed, record, None, on_robot)[1] == ["help"]
    assert deploy.plan_clips(manifest, record, None, on_robot - {"thanks"})[1] == ["thanks"]   # WAV missing


def test_a_manifest_edit_without_new_simplified_words_stops_the_deploy():
    manifest = copy.deepcopy(load_manifest())
    manifest["clips"]["help"]["zh-TW"] = "需要幫忙嗎？"
    with pytest.raises(SystemExit, match="help"):
        deploy.spoken_text("help", manifest)


def test_render_script_on_the_robot_compiles():
    compile(deploy.RENDER, "render_clips.py", "exec")


class RobotFiles:
    """The SFTP calls the deploy makes, on files kept in a dict (paths as the deploy writes them)."""

    def __init__(self, files: dict):
        self.files = dict(files)

    def open(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return io.BytesIO(self.files[path].encode("utf-8"))

    def file(self, path, mode):
        robot = self

        class Handle(io.StringIO):
            def close(self):
                robot.files[path] = self.getvalue()
                super().close()
        return Handle()

    def posix_rename(self, old, new):
        self.files[new] = self.files.pop(old)

    def listdir(self, folder):
        return [path.rsplit("/", 1)[1] for path in self.files if path.startswith(folder + "/")]


def test_a_render_that_fails_after_the_upload_is_retried_by_the_next_deploy():
    """The robot had no render record; deploy 1 uploaded the new manifest, then its render failed."""
    manifest = load_manifest()
    installed = copy.deepcopy(manifest)
    installed["clips"]["confirm_with_caregiver"]["zh-TW"] = "謝謝您。我會請家人確認這種藥。"
    installed_path = f"{deploy.REMOTE_PKG}/bridge/clips/manifest.json"
    robot = RobotFiles({installed_path: json.dumps(installed, ensure_ascii=False),
                        **{f"{deploy.CLIPS_DIR}/{clip_id}.wav": "" for clip_id in manifest["clips"]}})

    first = deploy.prepare_clips(robot, manifest)
    assert [clip["id"] for clip in first["clips"]] == ["confirm_with_caregiver"]
    record = json.loads(robot.files[f"{deploy.CLIPS_DIR}/{deploy.RENDERED}"])
    assert record["confirm_with_caregiver"] == "謝謝您。我會請家人確認這種藥。"   # what the WAV still says

    robot.files[installed_path] = json.dumps(manifest, ensure_ascii=False)        # the upload; no render followed
    second = deploy.prepare_clips(robot, manifest)
    assert [clip["id"] for clip in second["clips"]] == ["confirm_with_caregiver"]


def test_a_deploy_fails_unless_every_planned_clip_was_written():
    job = {"clips": [{"id": "confirm_with_caregiver"}, {"id": "help"}]}
    good = "render help speed=0.85 heard='x' ok=True\nwrote confirm_with_caregiver heard-ok\nwrote help heard-ok\n"
    assert deploy.render_problems(good + "render-exit=0", job) == ([], [])
    # the second clip never written (the script died), or the script killed after writing both (exit 137)
    assert deploy.render_problems("wrote confirm_with_caregiver heard-ok\nKilled\nrender-exit=137", job)[0] == [
        "confirm_with_caregiver", "help"]
    assert deploy.render_problems(good + "render-exit=137", job)[0] == ["confirm_with_caregiver", "help"]
    assert deploy.render_problems("wrote help heard-ok\nrender-exit=0", job)[0] == ["confirm_with_caregiver"]
    misheard = "wrote confirm_with_caregiver not-heard-as-written\nwrote help heard-ok\nrender-exit=0"
    assert deploy.render_problems(misheard, job) == ([], ["confirm_with_caregiver"])


def test_the_render_script_reports_in_the_words_the_deploy_reads():
    assert '"wrote", clip["id"], "heard-ok"' in deploy.RENDER and '"not-heard-as-written"' in deploy.RENDER


# ── the deploy waits for an idle robot (C15 of the resilience audit, 19 Oct 2026) ──
@pytest.mark.parametrize("answer, busy", [
    ("", False),                                                                       # the app is not running
    ('{"state": "running", "task_id": null, "slot_state": null}', False),
    ('{"state": "running", "task_id": "t-1", "slot_state": "AWAIT_FAMILY"}', True),
    ('{"state": "running", "task_id": null, "slot_state": "SEARCHING"}', True),
    ('{"state": "running", "task_id": "t-1", "slot_state": null}', True),
    ("<html>not the app</html>", True),                                                # cannot tell: not idle
])
def test_a_slot_on_the_robot_stops_the_deploy(answer, busy):
    found = deploy.running_slot(answer)
    assert (found is not None) is busy
    if busy:
        assert "--force" in found


class Output(io.BytesIO):
    """An exec_command stream as paramiko gives it: read(), and channel.recv_exit_status()."""

    def __init__(self, text: str):
        super().__init__(text.encode("utf-8"))
        self.channel = type("Channel", (), {"recv_exit_status": lambda self: 0})()


class Uploading(Exception):
    """The deploy went past the idle check (it opened SFTP to read the clips, then would upload)."""


class RobotSSH:
    """The robot over SSH: its app's status, and its apps venv's sherpa-onnx version (0.18.6), which pip upgrades."""

    def __init__(self, status: str, sherpa: str = "1.12.1"):
        self.status, self.sherpa, self.commands = status, sherpa, []

    def set_missing_host_key_policy(self, policy):
        pass

    def connect(self, *args, **kwargs):
        pass

    def exec_command(self, command, timeout=None):
        self.commands.append(command)
        if "pip install" in command and "sherpa-onnx" in command:
            self.sherpa = "1.12.1"
        if "8042/api/status" in command:
            answer = self.status
        elif "import sherpa_onnx" in command:
            answer = self.sherpa + "\n" if self.sherpa else ""
        else:
            answer = ""
        return None, Output(answer), Output("")

    def open_sftp(self):
        raise Uploading()

    def close(self):
        pass


def run_deploy(monkeypatch, status: str, *flags, sherpa: str = "1.12.1"):
    import sys
    import types

    robot = RobotSSH(status, sherpa)
    monkeypatch.setitem(sys.modules, "paramiko", types.SimpleNamespace(SSHClient=lambda: robot,
                                                                       AutoAddPolicy=lambda: None))
    monkeypatch.setenv("REACHY_SSH_PASSWORD", "test")
    monkeypatch.setattr(sys, "argv", ["deploy_to_robot.py", "--host", "robot", *flags])
    return robot, deploy.main


def test_the_deploy_reads_the_robots_status_first_and_stops_while_a_slot_runs(monkeypatch, capsys):
    robot, main = run_deploy(monkeypatch, '{"state": "running", "task_id": "t-1", "slot_state": "WATCHING"}')
    assert main() == 1
    assert robot.commands == ["curl -s -m 10 localhost:8042/api/status || true"]   # nothing uploaded or backed up
    out = capsys.readouterr().out
    assert "t-1" in out and "WATCHING" in out and "--force" in out


@pytest.mark.parametrize("status, flags", [
    ('{"state": "running", "task_id": null, "slot_state": null}', ()),
    ("", ()),
    ('{"state": "running", "task_id": "t-1", "slot_state": "WATCHING"}', ("--force",)),
])
def test_an_idle_robot_or_force_goes_on_to_the_upload(monkeypatch, capsys, status, flags):
    robot, main = run_deploy(monkeypatch, status, *flags)
    with pytest.raises(Uploading):
        main()
    assert robot.commands == ["curl -s -m 10 localhost:8042/api/status || true", deploy.sherpa_version_command(),
                              deploy.sherpa_version_command()]
    assert ("WARNING" in capsys.readouterr().out) is bool(flags)


# ── 0.18.6: sherpa-onnx at least 1.12, and the wake call's spotter files ────
@pytest.mark.parametrize("sherpa", ["1.11.9", "1.9.30", ""])
def test_an_old_or_missing_sherpa_onnx_refuses_the_deploy_before_anything_changes(monkeypatch, capsys, sherpa):
    robot, main = run_deploy(monkeypatch, '{"state": "running", "task_id": null, "slot_state": null}', sherpa=sherpa)
    assert main() == 1
    assert robot.commands == ["curl -s -m 10 localhost:8042/api/status || true", deploy.sherpa_version_command()]
    out = capsys.readouterr().out
    assert out.startswith("not deployed:") and "1.12" in out and "--install-sherpa-onnx" in out


def test_install_sherpa_onnx_upgrades_it_and_goes_on(monkeypatch, capsys):
    robot, main = run_deploy(monkeypatch, "", "--install-sherpa-onnx", sherpa="1.10.0")
    with pytest.raises(Uploading):
        main()
    # never past the 2.0 series the spotter was checked on
    assert robot.commands[2] == f"{deploy.PYTHON} -m pip install --upgrade 'sherpa-onnx>=1.12,<2.1'"
    assert "sherpa-onnx: 1.12.1" in capsys.readouterr().out


@pytest.mark.parametrize("output, problem", [
    ("1.12.0\n", False), ("2.0.1\n", False), ("warning: something\n1.12.3\n", False), ("1.11.9\n", True),
    ("", True), ("Traceback ...\nModuleNotFoundError\n", True)])
def test_the_sherpa_onnx_version_is_read_from_the_last_line(output, problem):
    assert (deploy.sherpa_problem(output) is not None) is problem
    assert deploy.parse_version("1.12.1") == (1, 12, 1) and deploy.parse_version("x") is None


def test_the_spotter_files_and_pins_are_the_apps_and_the_servers():
    from medcare_reachy.bridge import wake

    assert deploy.KWS.sha256 == wake.MODEL_SHA256 and set(deploy.KWS.files) == set(wake.MODEL_SHA256)
    assert Path.home() / deploy.KWS.folder == wake.KWS_DIR
    assert deploy.KWS.url == ("https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
                              "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2")
    assert deploy.KWS.archive_dir == "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
    # the release's names, renamed as the server's models/attention/SOURCE.md says
    assert deploy.KWS.files == {"encoder.int8.onnx": "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
                                "decoder.onnx": "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
                                "joiner.int8.onnx": "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
                                "tokens.txt": "tokens.txt"}


def test_the_speech_models_files_and_pins_are_the_apps():
    from medcare_reachy.bridge import stt, voice

    assert deploy.SPEECH.sha256 == stt.SENSEVOICE_SHA256 and set(deploy.SPEECH.files) == set(stt.SENSEVOICE_SHA256)
    assert Path.home() / deploy.SPEECH.folder == voice.STT_DIR / stt.SENSEVOICE_DIR
    assert deploy.SPEECH.archive_dir == "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"


def sha256sum_lines(digests: dict) -> str:
    return "".join(f"{digest}  {name}\n" for name, digest in digests.items())


def test_the_robots_sha256sum_is_read_and_each_wrong_or_missing_file_named():
    right = dict(deploy.KWS.sha256)
    assert deploy.bad_files(deploy.KWS, deploy.parse_sha256sum(sha256sum_lines(right))) == []
    wrong = {**right, "joiner.int8.onnx": "0" * 64}
    del wrong["tokens.txt"]
    assert deploy.bad_files(deploy.KWS, deploy.parse_sha256sum(sha256sum_lines(wrong))) == ["joiner.int8.onnx",
                                                                                           "tokens.txt"]
    assert deploy.bad_files(deploy.KWS, deploy.parse_sha256sum("")) == list(deploy.KWS.sha256)


def test_the_download_command_unpacks_renames_through_part_files_and_cleans_up():
    command = deploy.download_command(deploy.KWS)
    assert deploy.KWS.url in command and "set -e" in command and "trap 'rm -rf \"$T\"' EXIT" in command
    assert "K=~/.medcare_reachy/models/stt/kws" in command
    # only the four files, unpacked by the apps venv's Python in one pass (no bzip2 program on the robot needed)
    assert "tar -" not in command and "bzip2" not in command
    assert (f"{deploy.PYTHON} -c \"import sys, tarfile; " in command
            and f"\"$T/model.tar.bz2\" \"$T\" {deploy.KWS.archive_dir} {' '.join(deploy.KWS.files.values())};" in command)
    for name, source in deploy.KWS.files.items():
        assert (f'cp "$T/{deploy.KWS.archive_dir}/{source}" "$K/{name}.part" && mv "$K/{name}.part" "$K/{name}"'
                in command)
    assert deploy.check_command(deploy.KWS) == ("cd ~/.medcare_reachy/models/stt/kws 2>/dev/null && sha256sum "
                                          "encoder.int8.onnx decoder.onnx joiner.int8.onnx tokens.txt 2>/dev/null "
                                          "|| true")


class ModelRobot:
    """The robot as install_model sees it: what sha256sum answers before and after the install, and the commands."""

    def __init__(self, before: dict, after: dict, fail: bool = False):
        self.answers, self.commands, self.fail, self.puts = [before, after], [], fail, []

    def exec_command(self, command, timeout=None):
        self.commands.append(command)
        if "sha256sum" in command:
            return None, Output(sha256sum_lines(self.answers.pop(0))), Output("")
        if self.fail and "curl" in command:
            out = Output("")
            out.channel = type("Channel", (), {"recv_exit_status": lambda self: 22})()
            return None, out, Output("curl: (22) 404")
        return None, Output(""), Output("")

    def open_sftp(self):
        robot = self

        class Sftp:
            def normalize(self, path):
                return "/home/pollen"

            def put(self, local, remote):
                robot.puts.append(remote)

            def posix_rename(self, old, new):
                robot.puts.append(f"{old} -> {new}")

            def close(self):
                pass

        return Sftp()


BOTH = pytest.mark.parametrize("model", [deploy.KWS, deploy.SPEECH], ids=["spotter", "speech"])


@BOTH
def test_model_files_already_right_are_left_alone(capsys, model):
    robot = ModelRobot(dict(model.sha256), {})
    assert deploy.install_model(robot, model) is True
    assert robot.commands == [deploy.check_command(model)]
    assert "already on the robot" in capsys.readouterr().out


@BOTH
def test_missing_model_files_are_downloaded_on_the_robot_and_checked_again(capsys, model):
    robot = ModelRobot({}, dict(model.sha256))
    assert deploy.install_model(robot, model) is True
    check = deploy.check_command(model)
    assert robot.commands == [check, deploy.download_command(model), check]
    assert "installed and SHA-256 checked" in capsys.readouterr().out


@BOTH
def test_a_failed_download_or_a_wrong_file_after_it_says_what_the_app_does_without(capsys, model):
    assert deploy.install_model(ModelRobot({}, {}, fail=True), model) is False
    out = capsys.readouterr().out
    assert f"WARNING {model.title}" in out and model.without in out
    assert deploy.install_model(ModelRobot({}, {**model.sha256, "tokens.txt": "1" * 64}), model) is False
    out = capsys.readouterr().out
    assert "tokens.txt" in out and model.without in out


def test_kws_from_checks_the_local_files_then_copies_them_over_ssh(tmp_path):
    import hashlib

    digests = {}
    for name in deploy.KWS.files:
        (tmp_path / name).write_bytes(name.encode())
        digests[name] = hashlib.sha256(name.encode()).hexdigest()
    model = deploy.KWS._replace(sha256=digests)
    robot = ModelRobot({}, dict(digests))
    assert deploy.install_model(robot, model, str(tmp_path)) is True
    remote = "/home/pollen/.medcare_reachy/models/stt/kws/"
    assert robot.puts[:2] == [remote + "encoder.int8.onnx.part",
                              f"{remote}encoder.int8.onnx.part -> {remote}encoder.int8.onnx"]
    assert not any("curl" in command for command in robot.commands)
    (tmp_path / "tokens.txt").write_bytes(b"other")
    with pytest.raises(SystemExit, match="--kws-from .*tokens.txt is not the pinned file"):
        deploy.local_files(model, tmp_path)


# ── main() wires the models in: the local folders' check first, both installs after the voice model ────
class Installed(Exception):
    """main() has installed both models."""


def test_main_installs_both_models_after_the_voice_model_and_before_the_clips(monkeypatch, tmp_path):
    robot, main = run_deploy(monkeypatch, "", "--kws-from", str(tmp_path / "kws"), "--speech-from", str(tmp_path / "sv"))
    robot.open_sftp = lambda: type("Sftp", (), {"close": lambda self: None})()
    monkeypatch.setattr(deploy, "local_files", lambda model, folder: {})
    monkeypatch.setattr(deploy, "prepare_clips", lambda sftp, manifest: {"clips": []})
    monkeypatch.setattr(deploy, "upload_package", lambda client: 0)
    calls = []

    def install_model(client, model, local=None):
        calls.append((client, model, local))
        if len(calls) == 2:
            raise Installed()

    monkeypatch.setattr(deploy, "install_model", install_model)
    with pytest.raises(Installed):
        main()
    assert calls == [(robot, deploy.KWS, str(tmp_path / "kws")), (robot, deploy.SPEECH, str(tmp_path / "sv"))]
    assert "silero_vad.onnx" in robot.commands[-1]   # the voice model's step ran just before


@pytest.mark.parametrize("option", ["--kws-from", "--speech-from"])
def test_a_wrong_local_folder_stops_the_deploy_before_it_connects(monkeypatch, tmp_path, option):
    robot, main = run_deploy(monkeypatch, "", option, str(tmp_path))
    with pytest.raises(SystemExit, match=option):
        main()
    assert robot.commands == []


@pytest.mark.parametrize("status, result", [
    ('{"state": "running", "task_id": null, "slot_state": null}', 0),
    ('{"state": "running", "task_id": "t-1", "slot_state": "WATCHING"}', 1)])
def test_speech_model_installs_those_files_and_nothing_else(monkeypatch, status, result):
    """scripts/install.sh does not bring them: this switch does, on an idle robot, without touching the app."""
    robot, main = run_deploy(monkeypatch, status, "--speech-model")
    calls = []
    monkeypatch.setattr(deploy, "install_model", lambda client, model, local=None: calls.append(model) or True)
    assert main() == result
    assert robot.commands == ["curl -s -m 10 localhost:8042/api/status || true"]
    assert calls == ([deploy.SPEECH] if result == 0 else [])


def test_a_sherpa_onnx_still_old_after_the_install_stops_the_deploy(monkeypatch, capsys):
    robot, main = run_deploy(monkeypatch, "", "--install-sherpa-onnx", sherpa="1.10.0")
    upgrade = robot.exec_command

    def exec_command(command, timeout=None):
        answer = upgrade(command, timeout)
        if "pip install" in command:
            robot.sherpa = "1.11.0"   # pip ran, but the venv still has an old sherpa-onnx
        return answer

    robot.exec_command = exec_command
    assert main() == 1   # never reaches open_sftp (which raises Uploading)
    assert "after the install" in capsys.readouterr().out
    assert robot.commands[-1] == deploy.sherpa_version_command()
