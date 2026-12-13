"""Exercise platform choices without downloading or loading a model."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts import run_d3


@pytest.mark.parametrize("platform,library", [("win32", "ucrtbase.dll"), ("linux", None), ("darwin", None)])
def test_native_output_flush_uses_python_platform_c_runtime(monkeypatch, platform, library):
    calls = []
    class Flush:
        def __call__(self, stream):
            assert stream is None
            return 0
    flush = Flush()
    def load(name):
        calls.append(name)
        return SimpleNamespace(fflush=flush)
    monkeypatch.setattr(run_d3.sys, "platform", platform)
    monkeypatch.setattr(run_d3.ctypes, "CDLL", load)
    run_d3.flush_native_output()
    assert calls == [library]
    assert flush.argtypes == [run_d3.ctypes.c_void_p]
    assert flush.restype is run_d3.ctypes.c_int


@pytest.mark.parametrize("platform,device", [("win32", "cpu"), ("linux", "cpu"), ("darwin", "mps")])
def test_cli_device_default_matches_available_platform_family(monkeypatch, platform, device):
    monkeypatch.setattr(run_d3.sys, "platform", platform)
    monkeypatch.setattr(run_d3, "configure_offline", lambda: None)
    monkeypatch.setattr(run_d3, "silence_process", nullcontext)
    calls = []
    def load(path, chosen_device, max_context):
        calls.append((chosen_device, max_context))
        raise KeyboardInterrupt
    monkeypatch.setattr(run_d3, "load_runtime", load)
    assert run_d3.main([]) == 0
    assert calls == [(device, 32768)]


@pytest.mark.parametrize("size", [256, 8192, 32768, 65536])
def test_context_budget_accepts_supported_local_sizes(size):
    run_d3.validate_context(size, 262144)


@pytest.mark.parametrize("size,capacity", [
    (255, 262144), (65537, 262144), (True, 262144), ("32768", 262144),
    (32768, 8192), (32768, None), (32768, True),
])
def test_context_budget_rejects_invalid_or_checkpoint_incompatible_sizes(size, capacity):
    with pytest.raises(ValueError, match="fit the local checkpoint"):
        run_d3.validate_context(size, capacity)


@pytest.mark.parametrize("size", ["255", "65537"])
def test_cli_rejects_context_outside_local_bounds_before_loading(monkeypatch, size):
    monkeypatch.setattr(run_d3, "load_runtime", lambda *_: pytest.fail("Invalid context must not load a model"))
    with pytest.raises(SystemExit) as error:
        run_d3.main(["--max-context", size])
    assert error.value.code == 2


def test_current_platform_native_flush_is_available():
    # Exercise the actual exported symbol on each native CI runner.
    run_d3.flush_native_output()
