"""Clef launcher contexts are bounded and never silently microbatched."""
import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


def load_launcher(monkeypatch):
    directory = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("clef_launcher_test", directory / "run_clef.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("extra,expected", [([], "16384"), (["--ctx-size", "8192"], "8192"),
                                            (["--ctx-size", "16384"], "16384")])
def test_context_and_physical_batch_are_aligned_without_changing_privacy(monkeypatch, extra, expected):
    launcher = load_launcher(monkeypatch)
    monkeypatch.setattr(launcher, "verify_model", lambda *_: None)
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout="version: 1.1.0", stderr="", returncode=0)
    monkeypatch.setattr(launcher.subprocess, "run", run)
    launcher.main(["--llama-server", "/synthetic/llama-server", *extra])
    command, options = calls[-1]
    for flag in ("--ctx-size", "--batch-size", "--ubatch-size"):
        assert command[command.index(flag) + 1] == expected
    assert command[command.index("--parallel") + 1] == "1"
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert {"--offline", "--log-disable", "--no-context-shift", "--no-cache-idle-slots"} <= set(command)
    assert options["stdout"] == options["stderr"] == subprocess.DEVNULL
    assert options["env"]["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("size", ["255", "16385", "32768", "65536"])
def test_context_rejected_before_weight_or_binary_access(monkeypatch, size):
    launcher = load_launcher(monkeypatch)
    monkeypatch.setattr(launcher, "verify_model", lambda *_: pytest.fail("Invalid context must not inspect models"))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("Invalid context must not start a process"))
    with pytest.raises(SystemExit) as error:
        launcher.main(["--ctx-size", size])
    assert error.value.code == 2
