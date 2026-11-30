"""Setup downloads require explicit consent and never include project submissions."""
import importlib.util
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location("setup_linters", Path(__file__).resolve().parents[1] / "scripts/setup_linters.py")
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


@pytest.mark.parametrize("args", [[], ["--yes"]])
def test_no_download_flag_cannot_contact_docker(monkeypatch, args):
    monkeypatch.setattr(setup.autograde, "_base", lambda *_: pytest.fail("Unexpected Docker contact"))
    with pytest.raises(SystemExit) as error:
        setup.main(args)
    assert error.value.code == 2


def test_declined_download_never_contacts_docker(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    monkeypatch.setattr(setup.autograde, "_base", lambda *_: pytest.fail("Unexpected Docker contact"))
    assert setup.main(["--download"]) == 1


def test_explicit_setup_uses_only_bundled_contexts_and_local_endpoint(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.autograde, "_base", lambda directory: ["docker", "--config", directory, "--host", "unix:///local.sock"])
    monkeypatch.setattr(setup.autograde, "_engine", lambda *_: None)
    monkeypatch.setattr(setup.autograde, "_environment", lambda: {"DO_NOT_TRACK": "1"})
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    assert setup.main(["--download", "--yes"]) == 0
    assert len(calls) == 2
    for (runtime, (tag, context)), (command, kwargs) in zip(setup.IMAGES.items(), calls):
        assert command[-5:] == ["build", "--pull=false", "--tag", tag, str(context)]
        assert context.parent == setup.ROOT / "runtimes"
        assert command[3:5] == ["--host", "unix:///local.sock"]
        assert kwargs == {"env": {"DO_NOT_TRACK": "1"}, "check": True}
        assert not Path(command[2]).exists()


def test_setup_reports_failed_build_without_continuing(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.autograde, "_base", lambda *_: ["docker"])
    monkeypatch.setattr(setup.autograde, "_engine", lambda *_: None)
    def failed(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(setup.subprocess, "run", failed)
    assert setup.main(["--download", "--yes"]) == 1
    assert len(calls) == 1
