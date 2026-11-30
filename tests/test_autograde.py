"""Synthetic local Docker isolation tests; Docker is mocked unless noted."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from grader import autograde as ag


@pytest.fixture
def fake_docker(monkeypatch):
    calls = []
    ag._PENDING_CLEANUP.clear()
    image_id = "sha256:" + "a" * 64
    monkeypatch.setattr(ag, "_base", lambda config: ["docker", "--config", str(config), "--host", "unix:///local.sock"])
    monkeypatch.setattr(ag, "_engine", lambda base: None)
    monkeypatch.setattr(ag, "_image", lambda base, runtime: image_id)

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return {"exit_code": 0, "stdout": b"checks passed\n", "stderr": b"", "timed_out": False, "truncated": False}

    monkeypatch.setattr(ag, "_capture", capture)
    return calls


def test_source_and_tests_are_streamed_not_in_command_or_host_files(fake_docker):
    source = "\n    # private synthetic source\n\tpass  \n"
    tests = "print('synthetic test')\n"
    result = ag.run_autograde("python", "example.py", source, tests)
    assert result["status"] == "passed"
    assert result["advisory_only"] is True
    assert "not a grade" in result["message"]
    command, arguments = fake_docker[0]
    assert source not in " ".join(command) and tests not in " ".join(command)
    assert "--volume" not in command and "-v" not in command and "--mount" not in command
    with tarfile.open(fileobj=io.BytesIO(arguments["data"])) as archive:
        assert archive.getnames() == ["example.py", "tests.py"]
        for member in archive:
            assert member.isfile() and member.mode == 0o400
            assert member.uid == member.gid == 65534
        assert archive.extractfile("example.py").read().decode() == source
        assert archive.extractfile("tests.py").read().decode() == tests
    assert not Path(command[2]).exists()  # Empty Docker config cleaned after run.
    assert fake_docker[-1][0][-4:-1] == ["rm", "--force", "--volumes"]


def test_run_uses_fixed_hardening_and_image_id(fake_docker):
    ag.run_autograde("python", "source.py", "print(1)", "print(1)", 5)
    command = fake_docker[0][0]
    for flag in ("--rm", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--user=65534:65534", "--pids-limit=64",
                 "--memory=512m", "--memory-swap=512m", "--cpus=1", "--log-driver=none",
                 "--no-healthcheck", "--restart=no", "--ipc=private"):
        assert flag in command
    assert "cpu=5:6" in command and "core=0:0" in command
    assert "sha256:" + "a" * 64 in command
    assert "python:3.12-slim" not in command
    assert "--privileged" not in command
    assert "/work:rw,exec,nosuid,nodev,size=64m,uid=65534,gid=65534,mode=0700" in command
    assert "/tmp:rw,noexec,nosuid,nodev,size=16m,uid=65534,gid=65534,mode=0700" in command


@pytest.mark.parametrize("filename", ["../x.py", "/tmp/x.py", "x\\y.py", "--foo.py", "x.py;touch", "tests.py", "x.txt", "a\nx.py"])
def test_filename_cannot_escape_or_replace_tests(fake_docker, filename):
    result = ag.run_autograde("python", filename, "x", "y")
    assert result["status"] == "error" and fake_docker == []


@pytest.mark.parametrize("timeout", [0, 31, True, 1.1, "5"])
def test_timeout_is_bounded_integer(fake_docker, timeout):
    assert ag.run_autograde("python", "x.py", "x", "y", timeout)["status"] == "error"
    assert fake_docker == []


@pytest.mark.parametrize("source", ["", " \n", "x\0y", "\ud800", "x" * 200001])
def test_source_is_bounded_nonblank_text(fake_docker, source):
    assert ag.run_autograde("python", "x.py", source, "y")["status"] == "error"
    assert fake_docker == []


def test_unknown_runtime_never_launches(fake_docker):
    assert ag.run_autograde("arbitrary-docker-image", "x.py", "x", "y")["status"] == "error"
    assert fake_docker == []


@pytest.mark.parametrize("runtime", ag.RUNTIMES)
def test_every_runtime_uses_own_compiler_and_preserves_tests(fake_docker, runtime):
    result = ag.run_autograde(runtime.id, runtime.source_filename, "source", runtime.test_template)
    assert result["status"] == "passed"
    command = fake_docker[0][0]
    assert command[-1].endswith(runtime.command)
    if runtime.id == "c":
        assert "gcc -std=c17" in command[-1] and "g++" not in command[-1]
    if runtime.id == "cpp":
        assert "g++ -std=c++17" in command[-1]


def test_missing_local_image_never_pulls(fake_docker, monkeypatch):
    monkeypatch.setattr(ag, "_image", lambda *_: None)
    result = ag.run_autograde("python", "x.py", "x", "y")
    assert result["status"] == "error" and "not installed" in result["message"]
    assert fake_docker == []


@pytest.mark.parametrize("flags,expected", [({"timed_out": True}, "timeout"),
                                            ({"truncated": True}, "error"),
                                            ({"exit_code": 1}, "failed"),
                                            ({"exit_code": 125}, "error")])
def test_result_and_cleanup_for_failures(fake_docker, monkeypatch, flags, expected):
    calls = []
    def capture(command, **kwargs):
        calls.append(command)
        output = {"exit_code": 0, "stdout": b"\xff\x1b[31mtext\x00", "stderr": b"diagnostic", "timed_out": False, "truncated": False}
        if "run" in command:
            output.update(flags)
        return output
    monkeypatch.setattr(ag, "_capture", capture)
    result = ag.run_autograde("python", "x.py", "x", "y")
    assert result["status"] == expected
    assert "\x00" not in result["stdout"] and "\x1b" not in result["stdout"]
    assert calls[-1][-4:-1] == ["rm", "--force", "--volumes"]


def test_cleanup_failure_is_not_success(fake_docker, monkeypatch):
    monkeypatch.setattr(ag, "_cleanup", lambda *_: False)
    result = ag.run_autograde("python", "x.py", "x", "y")
    assert result["status"] == "error"
    assert "removal could not be confirmed" in result["message"]


def test_cleanup_even_when_launch_raises(fake_docker, monkeypatch):
    removed = []
    monkeypatch.setattr(ag, "_capture", lambda *args, **kwargs: (_ for _ in ()).throw(ag.AutogradeError("Synthetic launch error")))
    monkeypatch.setattr(ag, "_cleanup", lambda *args: removed.append(args) or True)
    result = ag.run_autograde("python", "x.py", "x", "y")
    assert result["status"] == "error" and len(removed) == 1


@pytest.mark.parametrize("host", ["tcp://127.0.0.1:2375", "tcp://example.com:2376", "ssh://host", "npipe:////remote/pipe/docker_engine", "unix://relative"])
def test_rejects_remote_and_tcp_endpoints(monkeypatch, host):
    monkeypatch.setenv("DOCKER_HOST", host)
    with pytest.raises(ag.AutogradeError):
        ag._endpoint()


def test_local_endpoint_ignores_docker_context(monkeypatch):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("DOCKER_CONTEXT", "ssh-production")
    monkeypatch.setattr(Path, "is_socket", lambda _: True)
    endpoint = ag._endpoint()
    if os.name == "nt":
        assert endpoint == "npipe:////./pipe/docker_engine"
    else:
        assert endpoint.startswith("unix://")


def test_child_environment_has_no_credentials_proxies_or_exporters(monkeypatch):
    for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_AUTH_CONFIG", "HTTP_PROXY", "HTTPS_PROXY", "OTEL_EXPORTER_OTLP_ENDPOINT", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(key, "must-not-inherit")
    environment = ag._environment()
    assert "must-not-inherit" not in environment.values()
    assert environment["OTEL_SDK_DISABLED"] == "true"


def test_image_rejects_automatic_volumes(monkeypatch):
    monkeypatch.setattr(ag, "_metadata", lambda *_: {"exit_code": 0, "stdout": json.dumps({"id": "sha256:" + "a" * 64, "os": "linux", "config": {"Volumes": {"/data": {}}}}).encode()})
    with pytest.raises(ag.AutogradeError):
        ag._image([], ag.RUNTIMES[0])


def test_engine_rejects_missing_limits(monkeypatch):
    monkeypatch.setattr(ag, "_metadata", lambda *_: {"exit_code": 0, "stdout": b'{"os":"linux","memory":false,"pids":true,"cpu":true}'})
    with pytest.raises(ag.AutogradeError):
        ag._engine([])


def test_bounded_capture_handles_unlimited_binary_output():
    result = ag._capture([sys.executable, "-c", "import os\nwhile True: os.write(1,b'\\xff'*8192)"], timeout=3, limit=1000)
    assert result["truncated"] and len(result["stdout"]) + len(result["stderr"]) == 1000


def test_bounded_capture_times_out_and_does_not_hang():
    result = ag._capture([sys.executable, "-c", "import time;time.sleep(30)"], timeout=0.05)
    assert result["timed_out"]


def test_cli_does_not_execute_source_on_host(tmp_path):
    source, tests, marker = tmp_path / "x.py", tmp_path / "tests.py", tmp_path / "marker"
    source.write_text(f"open({str(marker)!r}, 'w').write('executed')")
    tests.write_text("pass")
    # Invalid timeout returns before Docker discovery or source execution.
    completed = subprocess.run([sys.executable, "scripts/autograde.py", "--runtime", "python", "--source", str(source), "--tests", str(tests), "--timeout", "0"], capture_output=True)
    assert completed.returncode == 1 and not marker.exists()
    assert json.loads(completed.stdout)["status"] == "error"


def test_internal_watchdog_and_clean_environment_are_part_of_container_command(fake_docker):
    ag.run_autograde("python", "x.py", "x", "y", 7)
    command, options = fake_docker[0]
    image_index = command.index("sha256:" + "a" * 64)
    assert command[image_index + 1] == "-i"  # /usr/bin/env -i clears image ENV.
    assert "/usr/bin/timeout" in command and "--kill-after=1s" in command and "7s" in command
    assert options["timeout"] == 10  # Host deadline bounds watchdog grace/startup.


def test_unconfirmed_cleanup_blocks_further_execution(fake_docker, monkeypatch):
    monkeypatch.setattr(ag, "_cleanup", lambda *_: False)
    first = ag.run_autograde("python", "x.py", "x", "y")
    assert first["status"] == "error" and ag._PENDING_CLEANUP
    launches = len(fake_docker)
    second = ag.run_autograde("python", "x.py", "x", "y")
    assert second["status"] == "error" and "previous test container" in second["message"]
    assert len(fake_docker) == launches
    monkeypatch.setattr(ag, "_cleanup", lambda *_: True)
    assert ag.run_autograde("python", "x.py", "x", "y")["status"] == "passed"
    assert not ag._PENDING_CLEANUP


def test_internal_timeout_exit_is_timeout(fake_docker, monkeypatch):
    def capture(command, **kwargs):
        return {"exit_code": 124 if "run" in command else 0, "stdout": b"", "stderr": b"", "timed_out": False, "truncated": False}
    monkeypatch.setattr(ag, "_capture", capture)
    result = ag.run_autograde("python", "x.py", "x", "y")
    assert result["status"] == "timeout" and result["timed_out"]


def test_engine_requires_active_seccomp_and_swap_limit(monkeypatch):
    good = {"os": "linux", "memory": True, "pids": True, "cpu": True, "swap": True, "security": ["name=seccomp,profile=builtin"]}
    monkeypatch.setattr(ag, "_metadata", lambda *_: {"exit_code": 0, "stdout": json.dumps(good).encode()})
    ag._engine([])
    good["security"] = ["name=seccomp,profile=unconfined"]
    with pytest.raises(ag.AutogradeError):
        ag._engine([])
    good["security"] = ["name=seccomp,profile=builtin"]
    good["swap"] = False
    with pytest.raises(ag.AutogradeError):
        ag._engine([])


def test_pending_cleanup_keeps_only_one_local_host_option(monkeypatch):
    ag._PENDING_CLEANUP.clear()
    ag._PENDING_CLEANUP.add(("unix:///original.sock", "margin-test-original"))
    commands = []
    monkeypatch.setattr(ag, "_cleanup", lambda base, name: commands.append((base, name)) or True)
    ag._retry_cleanup(["docker", "--config", "/tmp/empty", "--host", "unix:///current.sock"])
    assert commands == [(["docker", "--config", "/tmp/empty", "--host", "unix:///original.sock"], "margin-test-original")]
    assert not ag._PENDING_CLEANUP


def test_image_accepts_config_without_optional_volumes_key(monkeypatch):
    image_id = "sha256:" + "b" * 64
    calls = []
    def metadata(base, arguments):
        calls.append(arguments)
        return {"exit_code": 0, "stdout": json.dumps({"id": image_id, "os": "linux", "config": {"Env": ["PATH=/usr/bin"]}}).encode()}
    monkeypatch.setattr(ag, "_metadata", metadata)
    assert ag._image([], ag.RUNTIMES[0]) == image_id
    assert ".Config.Volumes" not in calls[0][-1]


def test_image_absence_is_distinct_from_inspection_failure(monkeypatch):
    monkeypatch.setattr(ag, "_metadata", lambda *_: {"exit_code": 1, "stdout": b"", "stderr": b"Error response from daemon: No such image: python:3.12-slim"})
    assert ag._image([], ag.RUNTIMES[0]) is None
    monkeypatch.setattr(ag, "_metadata", lambda *_: {"exit_code": 1, "stdout": b"", "stderr": b"template parsing error"})
    with pytest.raises(ag.AutogradeError, match="Could not inspect"):
        ag._image([], ag.RUNTIMES[0])


def test_slow_cleanup_does_not_reclassify_early_kill_as_timeout(fake_docker, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(ag.time, "monotonic", lambda: clock[0])
    def capture(*args, **kwargs):
        clock[0] = 1.0
        return {"exit_code": 137, "stdout": b"", "stderr": b"", "timed_out": False, "truncated": False}
    def cleanup(*args):
        clock[0] = 100.0
        return True
    monkeypatch.setattr(ag, "_capture", capture)
    monkeypatch.setattr(ag, "_cleanup", cleanup)
    result = ag.run_autograde("python", "x.py", "x", "y", 15)
    assert result["status"] == "failed" and not result["timed_out"]


def test_cleanup_accepts_auto_remove_race_confirmed_absent(monkeypatch):
    calls = []
    def capture(command, **kwargs):
        calls.append(command)
        if "rm" in command:
            error = b"Error: removal of container is already in progress"
        else:
            error = b"Error: No such object: margin-test-race"
        return {"exit_code": 1, "stdout": b"", "stderr": error, "timed_out": False, "truncated": False}
    monkeypatch.setattr(ag, "_capture", capture)
    assert ag._cleanup(["docker"], "margin-test-race")
    assert calls == [["docker", "rm", "--force", "--volumes", "margin-test-race"],
                     ["docker", "container", "inspect", "--format", "{{.Id}}", "margin-test-race"]]


def test_cleanup_retries_in_progress_then_absent(monkeypatch):
    responses = iter([
        {"exit_code": 1, "stdout": b"", "stderr": b"removal already in progress"},
        {"exit_code": 0, "stdout": b"container-id", "stderr": b""},
        {"exit_code": 1, "stdout": b"", "stderr": b"No such container: margin-test-race"},
    ])
    def capture(*args, **kwargs):
        return {**next(responses), "timed_out": False, "truncated": False}
    monkeypatch.setattr(ag, "_capture", capture)
    monkeypatch.setattr(ag.time, "sleep", lambda _: None)
    assert ag._cleanup(["docker"], "margin-test-race")


def test_cleanup_does_not_treat_daemon_failure_as_absence(monkeypatch):
    monkeypatch.setattr(ag, "_capture", lambda *a, **k: {"exit_code": 1, "stdout": b"", "stderr": b"Cannot connect to Docker daemon", "timed_out": False, "truncated": False})
    assert not ag._cleanup(["docker"], "margin-test-race")


def test_project_archive_keeps_student_files_separate_from_instructor_tests(fake_docker):
    files = [{"path": "src/main.py", "text": "from helper import add\n"}, {"path": "src/helper.py", "text": "def add(a,b): return a+b\n"}, {"path": "tests.py", "text": "student tests"}]
    result = ag.run_autograde("python", "src/main.py", files[0]["text"], "teacher tests", project_files=files)
    assert result["status"] == "passed"
    command, kwargs = fake_docker[0]
    assert "AUTOGRADE_SOURCE=project/src/main.py" in command
    assert "AUTOGRADE_PROJECT=/work/project" in command
    assert "sys.path[:0]" in command[-1]
    with tarfile.open(fileobj=io.BytesIO(kwargs["data"])) as archive:
        assert sorted(archive.getnames()) == ["project/src/helper.py", "project/src/main.py", "project/tests.py", "tests.py"]
        assert archive.extractfile("tests.py").read() == b"teacher tests"


def test_project_selected_source_must_match_reviewed_file(fake_docker):
    result = ag.run_autograde("python", "x.py", "changed", "tests", project_files=[{"path": "x.py", "text": "original"}])
    assert result["status"] == "error" and not fake_docker


def test_project_java_driver_quotes_paths_and_includes_all_source_files(fake_docker):
    files = [{"path": "source/Submission.java", "text": "class Submission {}"}, {"path": "source/odd' folder/Helper.java", "text": "class Helper {}"}]
    result = ag.run_autograde("java", "source/Submission.java", files[0]["text"], "class Tests {}", project_files=files)
    assert result["status"] == "passed"
    with tarfile.open(fileobj=io.BytesIO(fake_docker[0][1]["data"])) as archive:
        driver = archive.extractfile("project-driver.sh").read().decode()
    import shlex
    assert shlex.quote("/work/project/source/odd' folder/Helper.java") in driver
    assert "/work/project/source/Submission.java" in driver


@pytest.mark.parametrize("runtime_id", ["c", "cpp"])
def test_project_c_tests_control_build_while_single_file_still_autocompiles(fake_docker, runtime_id):
    runtime = ag._BY_ID[runtime_id]
    files = [{"path": "src/" + runtime.source_filename, "text": "int main(){}"}]
    ag.run_autograde(runtime_id, files[0]["path"], files[0]["text"], ag._project_template(runtime), project_files=files)
    assert fake_docker[0][0][-1] == "tar -xf - -C /work && exec /bin/sh /work/tests.sh"
    assert "Add the project's other source files" in ag._project_template(runtime)


def test_node_project_template_uses_file_url_encoding_for_literal_special_names(fake_docker):
    runtime = ag._BY_ID["node"]
    files = [{"path": "src/a#b?c%2e.js", "text": "exports.add=(a,b)=>a+b"}]
    result = ag.run_autograde("node", files[0]["path"], files[0]["text"], ag._project_template(runtime), project_files=files)
    assert result["status"] == "passed"
    assert 'pathToFileURL("/work/" + process.env.AUTOGRADE_SOURCE).href' in runtime.test_template
    assert "AUTOGRADE_SOURCE=project/src/a#b?c%2e.js" in fake_docker[0][0]


@pytest.mark.parametrize("extension", [".JAVA", ".Java", ".jAvA"])
@pytest.mark.parametrize("project", [False, True])
def test_java_rejects_mixed_case_entrypoint_before_docker(monkeypatch, extension, project):
    def forbidden(*args):
        pytest.fail("Invalid Java filenames must be rejected before querying Docker")
    monkeypatch.setattr(ag, "_base", forbidden)
    filename, source = "Submission" + extension, "class Submission {}"
    files = [{"path": "src/" + filename, "text": source}] if project else None
    result = ag.run_autograde("java", "src/" + filename if project else filename,
                              source, "class Tests {}", project_files=files)
    assert result["status"] == "error" and result["exit_code"] is None
    assert "lowercase .java" in result["message"]
    assert result["advisory_only"] is True


@pytest.mark.parametrize("extension", [".JAVA", ".Java", ".jAvA"])
def test_java_rejects_mixed_case_helper_instead_of_silently_omitting_it(monkeypatch, extension):
    def forbidden(*args):
        pytest.fail("Invalid Java helpers must be rejected before querying Docker")
    monkeypatch.setattr(ag, "_base", forbidden)
    files = [{"path": "src/Submission.java", "text": "class Submission {}"},
             {"path": "src/Helper" + extension, "text": "class Helper {}"}]
    result = ag.run_autograde("java", files[0]["path"], files[0]["text"],
                              "class Tests {}", project_files=files)
    assert result["status"] == "error" and result["exit_code"] is None
    assert "lowercase .java" in result["message"]


@pytest.mark.parametrize("exit_code", [0, 1, 124, 125, 126, 127, 137])
def test_program_exit_status_is_distinct_from_watchdog_and_docker(fake_docker, monkeypatch, exit_code):
    import re
    def capture(command, **kwargs):
        stderr = b"program diagnostic"
        if "run" in command:
            supervisor = command[command.index("margin-supervisor") - 1]
            marker = re.search(r"__MARGIN_EXIT_[a-f0-9]+__:", supervisor)[0]
            stderr += b"\n" + marker.encode() + str(exit_code).encode() + b"\n"
        return {"exit_code": 0, "stdout": b"program output", "stderr": stderr,
                "timed_out": False, "truncated": False}
    monkeypatch.setattr(ag, "_capture", capture)
    result = ag.run_autograde("python", "x.py", "source", "tests")
    assert result["exit_code"] == exit_code and not result["timed_out"]
    assert result["status"] == ("passed" if exit_code == 0 else "failed")
    assert result["stderr"] == "program diagnostic"
    assert result["stdout"] == "program output"


@pytest.mark.parametrize("exit_code", [125, 126, 127])
def test_docker_startup_failure_keeps_diagnostics(fake_docker, monkeypatch, exit_code):
    def capture(command, **kwargs):
        return {"exit_code": exit_code if "run" in command else 0,
                "stdout": b"", "stderr": b"runtime unavailable", "timed_out": False, "truncated": False}
    monkeypatch.setattr(ag, "_capture", capture)
    result = ag.run_autograde("python", "x.py", "source", "tests")
    assert result["status"] == "error" and not result["timed_out"]
    assert result["stderr"] == "runtime unavailable"


def test_output_sanitizer_handles_repeated_unterminated_osc_in_linear_time():
    import time
    started = time.monotonic()
    result = ag._text(b"\x1b]" * (ag.MAX_OUTPUT_BYTES // 2))
    assert time.monotonic() - started < 1
    assert result == "]" * (ag.MAX_OUTPUT_BYTES // 2)
    assert ag._text(b"before\x1b]title\x07after\x1b]title\x1b\\end") == "beforeafterend"
