"""No real model/service processes or network requests are used in these tests."""
import errno
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from grader import runtime_manager as runtime

HTTP_CLIENT = httpx.Client


def eventually(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.001)
    pytest.fail("The mocked lifecycle did not finish")


def snapshot(manager, runtime_id):
    with manager._lock:
        return manager._view(runtime_id)


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None
        self.waits = []
        self.wait_timeouts = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.waits.append(timeout)
        if self.wait_timeouts:
            self.wait_timeouts -= 1
            raise subprocess.TimeoutExpired("PRIVATE_COMMAND", timeout)
        self.returncode = 0
        return 0


@pytest.fixture
def harness(monkeypatch):
    class Harness:
        def __init__(self):
            self.states = {key: "absent" for key in runtime.SPECS}
            self.processes, self.calls, self.signals = [], [], []

        def popen(self, command, **options):
            key = next(key for key, spec in runtime.SPECS.items() if Path(command[1]).name == spec.script)
            self.calls.append((key, command, options))
            process = FakeProcess(100000 + len(self.processes))
            self.processes.append(process)
            self.states[key] = "ready"
            return process

        def killpg(self, pid, signum):
            self.signals.append((pid, signum))
            for (key, _, _), process in zip(self.calls, self.processes):
                if process.pid == pid:
                    self.states[key] = "absent"

    fake = Harness()
    monkeypatch.setattr(runtime, "IS_WINDOWS", False)
    # The POSIX path is fully mocked even on Windows, which lacks SIGKILL.
    monkeypatch.setattr(runtime.signal, "SIGKILL", getattr(runtime.signal, "SIGKILL", 9), raising=False)
    # A clean source checkout need not contain a project .venv. Process creation
    # remains fully mocked; use the test interpreter only for the file preflight.
    monkeypatch.setattr(runtime, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(runtime, "_probe", lambda key: fake.states[key])
    monkeypatch.setattr(runtime.subprocess, "Popen", fake.popen)
    monkeypatch.setattr(runtime.os, "killpg", fake.killpg, raising=False)
    monkeypatch.setattr(runtime, "POLL_SECONDS", .002)
    manager = runtime.RuntimeManager()
    yield manager, fake
    manager.shutdown()


@pytest.mark.parametrize("runtime_id", ["clef", "startlux", "d3", "vega", "ollama"])
def test_fixed_launcher_lifecycle_is_owned_and_quiet(runtime_id, harness):
    manager, fake = harness
    response = manager.start(runtime_id)
    assert response["state"] == "starting"
    eventually(lambda: snapshot(manager, runtime_id)["state"] == "running")
    view = snapshot(manager, runtime_id)
    assert view["owned"] and view["ready"] and view["can_stop"] and not view["can_start"]
    key, command, options = fake.calls[0]
    spec = runtime.SPECS[runtime_id]
    assert key == runtime_id
    assert command == [str(runtime.PYTHON), str(runtime.ROOT / "scripts" / spec.script), *spec.arguments]
    assert options["cwd"] == str(runtime.ROOT)
    assert options["start_new_session"] and options["close_fds"] and options["shell"] is False
    assert all(options[fd] == subprocess.DEVNULL for fd in ("stdin", "stdout", "stderr"))
    assert manager.stop(runtime_id)["state"] == "stopping"
    eventually(lambda: snapshot(manager, runtime_id)["state"] == "stopped")
    assert fake.signals == [(fake.processes[0].pid, signal.SIGINT)]
    assert fake.processes[0].waits == [runtime.STOP_SECONDS]
    assert not snapshot(manager, runtime_id)["owned"]


def test_environment_uses_allowlist_preserves_home_and_drops_secrets_tracing_and_proxies(monkeypatch):
    monkeypatch.setattr(runtime, "IS_WINDOWS", False)
    inherited = {"HOME": "/Users/test", "PATH": "/PRIVATE/bin", "LANG": "en_US.UTF-8",
                 "HTTPS_PROXY": "PRIVATE_PROXY", "http_proxy": "PRIVATE_PROXY", "HF_TOKEN": "PRIVATE_TOKEN",
                 "PYTHONPATH": "PRIVATE_IMPORT", "PYTHONHOME": "PRIVATE_IMPORT",
                 "DYLD_INSERT_LIBRARIES": "PRIVATE_TRACE", "LLAMA_RPC": "PRIVATE_REMOTE",
                 "OLLAMA_HOST": "PRIVATE_REMOTE", "OLLAMA_DEBUG_LOG_REQUESTS": "true",
                 "OTEL_EXPORTER_OTLP_ENDPOINT": "PRIVATE_REMOTE"}
    monkeypatch.setattr(runtime.os, "environ", inherited)
    environment = runtime.clean_environment()
    assert environment["HOME"] == inherited["HOME"]
    assert environment["PATH"].startswith(str(runtime.ROOT / ".venv/bin"))
    assert "PRIVATE" not in json.dumps(environment)
    assert environment["HF_HUB_OFFLINE"] == environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["OLLAMA_NO_CLOUD"] == "1"
    assert environment["OLLAMA_DEBUG_LOG_REQUESTS"] == "false"
    assert environment["OTEL_SDK_DISABLED"] == "true"


@pytest.mark.parametrize("value", ["", "laya", "clef; echo PRIVATE", "../scripts/run.py", "http://127.0.0.1:1235", None, [], {}])
def test_unknown_ids_cannot_select_commands_or_processes(value, harness):
    manager, fake = harness
    for method in (manager.start, manager.stop):
        with pytest.raises(ValueError, match="^Unknown bundled runtime.$"):
            method(value)
    assert fake.calls == fake.signals == []


@pytest.mark.parametrize("runtime_id", ["ollama", "vega"])
@pytest.mark.parametrize("probe", ["ready", "occupied", "unknown"])
def test_existing_or_unverifiable_services_are_never_started_adopted_or_stopped(runtime_id, probe, harness):
    manager, fake = harness
    fake.states[runtime_id] = probe
    manager.start(runtime_id)
    eventually(lambda: snapshot(manager, runtime_id)["state"] != "starting")
    result = manager.stop(runtime_id)
    assert result["state"] == ("error" if probe == "unknown" else "external")
    assert not result["owned"] and not result["can_start"] and not result["can_stop"]
    assert fake.calls == fake.signals == []


def test_simultaneous_start_is_idempotent_and_stop_during_preflight_prevents_spawn(harness, monkeypatch):
    manager, fake = harness
    entered, release = threading.Event(), threading.Event()
    def probe(_key):
        entered.set()
        release.wait(1)
        return "absent"
    monkeypatch.setattr(runtime, "_probe", probe)
    first = manager.start("clef")
    assert entered.wait(1)
    with runtime.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: manager.start("clef"), range(8)))
    assert all(result["state"] == first["state"] == "starting" for result in results)
    assert manager.stop("clef")["state"] == "stopping"
    release.set()
    eventually(lambda: snapshot(manager, "clef")["state"] == "stopped")
    assert fake.calls == fake.signals == []


def test_launch_exception_is_sanitized_and_retry_is_possible(harness, monkeypatch, capsys):
    manager, fake = harness
    def fail(*args, **kwargs):
        raise OSError("PRIVATE_SUBMISSION_OR_PATH")
    monkeypatch.setattr(runtime.subprocess, "Popen", fail)
    manager.start("d3")
    eventually(lambda: snapshot(manager, "d3")["state"] == "error")
    result = snapshot(manager, "d3")
    assert result["can_start"] and not result["owned"]
    assert "PRIVATE" not in json.dumps(result) + str(capsys.readouterr())
    monkeypatch.setattr(runtime.subprocess, "Popen", fake.popen)
    eventually(lambda: not manager._entries["d3"].worker.is_alive())
    manager.start("d3")
    eventually(lambda: snapshot(manager, "d3")["state"] == "running")


@pytest.mark.parametrize("missing", ["interpreter", "launcher"])
def test_missing_installation_files_reject_before_process_creation(harness, monkeypatch, tmp_path, missing):
    manager, fake = harness
    if missing == "interpreter":
        monkeypatch.setattr(runtime, "PYTHON", tmp_path / "missing-python")
    else:
        monkeypatch.setattr(runtime, "ROOT", tmp_path)
    manager.start("clef")
    eventually(lambda: snapshot(manager, "clef")["state"] == "error")
    assert fake.calls == fake.processes == fake.signals == []
    assert snapshot(manager, "clef")["message"] == runtime.MESSAGES["failed"]


def test_startup_timeout_cleans_only_owned_launcher_and_keeps_safe_error(harness, monkeypatch):
    manager, fake = harness
    monkeypatch.setattr(runtime, "STARTUP_SECONDS", .005)
    monkeypatch.setattr(runtime, "_probe", lambda _key: "absent")
    manager.start("startlux")
    eventually(lambda: snapshot(manager, "startlux")["state"] == "error")
    assert snapshot(manager, "startlux")["message"] == runtime.MESSAGES["timeout"]
    assert fake.signals == [(fake.processes[0].pid, signal.SIGINT)]


def test_force_kill_never_claims_nested_cleanup_or_signals_an_external_pid(harness):
    manager, fake = harness
    manager.start("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "running")
    process = fake.processes[0]
    process.wait_timeouts = 1
    manager.stop("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "error")
    assert fake.signals == [(process.pid, signal.SIGINT), (process.pid, signal.SIGKILL)]
    assert snapshot(manager, "ollama")["message"] == runtime.MESSAGES["cleanup"]
    assert not snapshot(manager, "ollama")["can_start"]
    manager.start("ollama")
    assert len(fake.calls) == 1


def test_exited_launcher_pid_is_never_signaled_and_surviving_listener_is_not_adopted(harness):
    manager, fake = harness
    manager.start("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "running")
    fake.processes[0].returncode = 1
    eventually(lambda: snapshot(manager, "ollama")["state"] == "error")
    assert fake.signals == []
    manager._refresh()
    result = snapshot(manager, "ollama")
    assert result["state"] == "error" and not result["owned"] and not result["can_stop"]
    assert not result["can_start"]


def test_failed_signal_keeps_live_handle_for_explicit_owned_stop_retry(harness, monkeypatch):
    manager, fake = harness
    manager.start("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "running")
    process = fake.processes[0]
    def denied(*_):
        raise PermissionError("PRIVATE_PROCESS_DETAIL")
    monkeypatch.setattr(runtime.os, "killpg", denied)
    manager.stop("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "error")
    eventually(lambda: not manager._entries["ollama"].worker.is_alive())
    result = snapshot(manager, "ollama")
    assert result["owned"] and result["can_stop"] and not result["can_start"]
    manager.start("ollama")
    assert len(fake.calls) == 1
    monkeypatch.setattr(runtime.os, "killpg", fake.killpg, raising=False)
    manager.stop("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "stopped")
    assert fake.signals == [(process.pid, signal.SIGINT)]


def test_cached_status_returns_immediately_while_probes_are_blocked(harness, monkeypatch):
    manager, _ = harness
    release = threading.Event()
    monkeypatch.setattr(runtime, "_probe", lambda _key: (release.wait(1), "absent")[1])
    started = time.monotonic()
    result = manager.statuses()
    elapsed = time.monotonic() - started
    release.set()
    assert elapsed < .1 and set(result) == set(runtime.SPECS)
    eventually(lambda: not manager._refreshing)


@pytest.mark.parametrize("state,expected", [("starting", True), ("stopping", True),
    ("running", False), ("stopped", False), ("error", False), ("external", False)])
def test_transition_check_reads_only_cached_known_runtime_state(state, expected, monkeypatch):
    manager = runtime.RuntimeManager()
    monkeypatch.setattr(runtime, "_probe", lambda *_: pytest.fail("Transition checks must not probe"))
    with manager._lock:
        manager._entries["clef"].state = state
    assert manager.is_transitioning("clef") is expected
    assert manager.is_transitioning("ollama") is False
    with pytest.raises(ValueError, match="^Unknown bundled runtime.$"):
        manager.is_transitioning("PRIVATE_UNKNOWN")


def test_shutdown_waits_for_all_owned_launchers_and_never_touches_external_service(harness):
    manager, fake = harness
    fake.states["clef"] = "ready"
    manager.start("clef")
    for key in ("startlux", "d3", "ollama"):
        manager.start(key)
    eventually(lambda: all(snapshot(manager, key)["state"] == "running" for key in ("startlux", "d3", "ollama")))
    manager.shutdown()
    assert len(fake.signals) == 3
    assert all(not entry.worker or not entry.worker.is_alive() for entry in manager._entries.values())
    with pytest.raises(RuntimeError, match="shut down"):
        manager.start("d3")
    assert fake.states["clef"] == "ready"


HEALTH = {
    (1235, "/health"): {"status": "ok"},
    (1235, "/v1/models"): {"data": [{"id": "clef-flash"}]},
    (1236, "/health"): {"status": "ok", "model": "startlux-decision-4b-q8"},
    (1237, "/health"): {"status": "ok"},
    (1237, "/v1/models"): {"data": [{"id": "startlux-decision-4b-q8"}]},
    (1238, "/health"): {"ok": True, "model": "d3-mini", "revision": runtime.D3_REVISION,
                         "device": runtime.D3_DEVICE, "text_only": True, "max_context": 32768},
    (1239, "/health"): {"ok": True, "model": "laya-vega", "revision": runtime.VEGA_REVISION,
                         "reader_revision": runtime.VEGA_READER_REVISION,
                         "device": runtime.D3_DEVICE, "text_only": True, "max_context": 32768},
    (11435, "/api/version"): {"version": "0.40.3"},
    (11435, "/api/status"): {"cloud": {"disabled": True, "source": "env"}},
}


def mock_health(monkeypatch, override=None):
    requests = []
    monkeypatch.setattr(runtime, "_port_state", lambda _port: "occupied")
    def handle(request):
        assert request.url.host == "127.0.0.1" and request.method == "GET" and not request.content
        key = (request.url.port, request.url.path)
        assert key in HEALTH
        requests.append(key)
        if override:
            return override(request)
        return httpx.Response(200, json=HEALTH[key])
    def factory(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        assert kwargs["timeout"].read <= .2
        return HTTP_CLIENT(transport=httpx.MockTransport(handle), **kwargs)
    monkeypatch.setattr(runtime.httpx, "Client", factory)
    return requests


@pytest.mark.parametrize("key", list(runtime.SPECS))
def test_health_verifies_fixed_service_identity_without_inference(key, monkeypatch):
    requests = mock_health(monkeypatch)
    assert runtime._probe(key) == "ready"
    assert requests and all(path not in {"/api/chat", "/v1/systemone"} for _, path in requests)


@pytest.mark.parametrize("response", [
    httpx.Response(302, headers={"Location": "https://example.com/PRIVATE"}),
    httpx.Response(200, json={"status": "ok", "data": [{"id": "PRIVATE_OTHER_MODEL"}]}),
    httpx.Response(200, content=b"x" * (runtime.MAX_METADATA + 1)),
    httpx.Response(200, content=b"PRIVATE_INVALID_JSON"),
    httpx.Response(500, content=b"PRIVATE_ERROR"),
])
def test_bad_or_redirected_health_is_occupied_never_available(response, monkeypatch, capsys):
    mock_health(monkeypatch, lambda _request: response)
    assert runtime._probe("clef") == "occupied"
    assert "PRIVATE" not in str(capsys.readouterr())


@pytest.mark.parametrize("key,address,changed", [
    ("d3", (1238, "/health"), {"revision": "PRIVATE_UNREVIEWED_REVISION"}),
    ("d3", (1238, "/health"), {"text_only": False}),
    ("startlux", (1237, "/v1/models"), {"data": [{"id": "clef-flash"}]}),
    ("ollama", (11435, "/api/version"), {"version": "0.40.2"}),
    ("ollama", (11435, "/api/status"), {"cloud": {"disabled": False, "source": "env"}}),
])
def test_metadata_must_match_reviewed_model_and_privacy_identity(key, address, changed, monkeypatch):
    def response(request):
        actual = (request.url.port, request.url.path)
        value = dict(HEALTH[actual])
        if actual == address:
            value.update(changed)
        return httpx.Response(200, json=value)
    mock_health(monkeypatch, response)
    assert runtime._probe(key) == "occupied"


def test_auto_startlux_can_start_and_stop_without_contacting_an_unrelated_backend(monkeypatch):
    assert "--auto-prefix-cache" in runtime.SPECS["startlux"].arguments
    monkeypatch.setattr(runtime, "_port_state", lambda port: "absent" if port == 1236 else pytest.fail("Optional port"))
    monkeypatch.setattr(runtime.httpx, "Client", lambda **_: pytest.fail("No wrapper to query"))
    assert runtime._probe("startlux") == "absent"


@pytest.mark.parametrize("secondary", ["absent", "unknown"])
def test_legacy_startlux_still_requires_the_backend(monkeypatch, secondary):
    requests = mock_health(monkeypatch)
    monkeypatch.setattr(runtime, "_port_state", lambda port: "occupied" if port == 1236 else secondary)
    assert runtime._probe("startlux") == "occupied"
    assert requests == [(1236, "/health")]


@pytest.mark.parametrize(("revision", "expected"), [
    ("c08b2c12095f8e743a2d90e02963485d65b379a5", "ready"), ("other", "occupied"),
])
def test_native_startlux_uses_only_verified_wrapper_on_single_port(monkeypatch, revision, expected):
    response = {"status": "ok", "model": "startlux-decision-4b-q8",
                "prefix_cache": "startlux-prefix-v1", "revision": revision}
    requests = mock_health(monkeypatch, lambda _request: httpx.Response(200, json=response))
    monkeypatch.setattr(runtime, "_port_state", lambda port: "occupied" if port == 1236 else pytest.fail("Optional port"))
    assert runtime._probe("startlux") == expected
    assert requests == [(1236, "/health")]


@pytest.mark.parametrize("number,expected", [(errno.ECONNREFUSED, "absent"), (errno.EACCES, "unknown"), (errno.ETIMEDOUT, "unknown")])
def test_only_confirmed_refusal_means_free_port(number, expected, monkeypatch):
    def fail(address, timeout):
        assert address == ("127.0.0.1", 1235) and timeout == .2
        raise OSError(number, "PRIVATE_OS_DETAIL")
    monkeypatch.setattr(runtime.socket, "create_connection", fail)
    assert runtime._port_state(1235) == expected


def test_windows_environment_uses_scripts_and_system_paths_without_inherited_proxies(monkeypatch):
    monkeypatch.setattr(runtime, "IS_WINDOWS", True)
    monkeypatch.setattr(runtime.os, "environ", {"SystemRoot": "C:/Windows", "USERPROFILE": "C:/Users/Test",
        "LOCALAPPDATA": "C:/Users/Test/AppData/Local", "TEMP": "C:/Temp", "PATH": "PRIVATE_BIN", "HTTPS_PROXY": "PRIVATE_PROXY"})
    environment = runtime.clean_environment()
    assert environment["SystemRoot"] == "C:/Windows" and environment["TEMP"] == "C:/Temp"
    assert str(runtime.ROOT / ".venv/Scripts") in environment["PATH"]
    assert str(Path("C:/Windows") / "System32") in environment["PATH"] and ";" in environment["PATH"]
    assert "PRIVATE" not in json.dumps(environment)


def test_windows_stop_targets_only_live_owned_process_tree(monkeypatch):
    monkeypatch.setattr(runtime, "IS_WINDOWS", True)
    monkeypatch.setenv("SystemRoot", "C:/Windows")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert command == [str(Path("C:/Windows") / "System32" / "taskkill.exe"), "/PID", "12345", "/T", "/F"]
        assert kwargs["shell"] is False and kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        return type("Result", (), {"returncode": 0})()
    monkeypatch.setattr(runtime.subprocess, "run", run)
    process = FakeProcess(12345)
    assert runtime.RuntimeManager._stop_owned(process)
    assert len(calls) == 1
    assert runtime.RuntimeManager._stop_owned(process)
    assert len(calls) == 1  # A reaped PID is never reused for cleanup.


def test_windows_start_uses_owned_process_group_without_posix_session(harness, monkeypatch):
    manager, fake = harness
    monkeypatch.setattr(runtime, "IS_WINDOWS", True)
    monkeypatch.setattr(runtime.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    monkeypatch.setenv("SystemRoot", "C:/Windows")
    def stop(command, **kwargs):
        fake.states["ollama"] = "absent"
        return type("Result", (), {"returncode": 0})()
    monkeypatch.setattr(runtime.subprocess, "run", stop)
    manager.start("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "running")
    options = fake.calls[0][2]
    assert options["creationflags"] == 512 and "start_new_session" not in options
    manager.stop("ollama")
    eventually(lambda: snapshot(manager, "ollama")["state"] == "stopped")


@pytest.mark.parametrize("version", ["0.40.3", "0.40.5", "0.40.19", "0.40.22"])
def test_health_accepts_reviewed_ollama_patch_version(monkeypatch, version):
    def response(request):
        key = (request.url.port, request.url.path)
        value = {"version": version} if key == (11435, "/api/version") else HEALTH[key]
        return httpx.Response(200, json=value)
    mock_health(monkeypatch, response)
    assert runtime._probe("ollama") == "ready"



def test_vega_launcher_selects_its_own_available_device():
    assert runtime.SPECS["vega"].arguments == ()


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("context", [256, 8192, 32768, 73728])
def test_vega_health_accepts_supported_manual_device_and_context(monkeypatch, device, context):
    def response(request):
        key = (request.url.port, request.url.path)
        value = dict(HEALTH[key])
        value.update(device=device, max_context=context)
        return httpx.Response(200, json=value)
    mock_health(monkeypatch, response)
    assert runtime._probe("vega") == "ready"


@pytest.mark.parametrize("changed", [
    {"model": "other"}, {"revision": "other"}, {"reader_revision": "other"},
    {"text_only": False}, {"ok": False}, {"device": "auto"}, {"device": None},
    {"device": ["cpu"]}, {"max_context": 255}, {"max_context": 73729},
    {"max_context": True}, {"max_context": 32768.0}, {"max_context": "32768"},
])
def test_vega_health_rejects_invalid_identity_or_configuration(monkeypatch, changed):
    def response(request):
        value = {**HEALTH[(1239, "/health")], **changed}
        return httpx.Response(200, json=value)
    mock_health(monkeypatch, response)
    assert runtime._probe("vega") == "occupied"
