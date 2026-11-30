"""Optional, local Docker test runs. Student programs never execute on the host.

Only source and instructor tests are streamed to an ephemeral container's tmpfs.
Results describe a process exit, not a grade or a guarantee of test integrity.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import io
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid

from .code_projects import ProjectError, normalize_path, validate_project_files

MAX_CODE_CHARS = 200_000
MAX_OUTPUT_BYTES = 65_536
METADATA_LIMIT = 65_536
_METADATA_TIMEOUT = 8
_CLEANUP_TIMEOUT = 10
_PENDING_CLEANUP: set[tuple[str, str]] = set()
_PENDING_LOCK = threading.Lock()


class AutogradeError(ValueError):
    """Fixed, safe messages only; never include submitted text or diagnostics."""


@dataclass(frozen=True)
class Runtime:
    id: str
    label: str
    image: str
    source_filename: str
    extensions: tuple[str, ...]
    test_filename: str
    command: str
    test_template: str


RUNTIMES = (
    Runtime("python", "Python 3.12", "python:3.12-slim", "submission.py", (".py",), "tests.py",
            'exec python3 -I /work/tests.py',
            'import importlib.util\nimport os\nimport sys\n\nspec = importlib.util.spec_from_file_location("submission", "/work/" + os.environ["AUTOGRADE_SOURCE"])\nsubmission = importlib.util.module_from_spec(spec)\nsys.modules[spec.name] = submission\nspec.loader.exec_module(submission)\n\n# Replace these assertions with tests for your assignment.\nassert submission.add(2, 3) == 5\nassert submission.add(-2, 2) == 0\nprint("2 checks passed")\n'),
    Runtime("node", "Node.js 24", "node:24-bookworm-slim", "submission.js", (".js", ".cjs", ".mjs"), "tests.cjs",
            'exec node /work/tests.cjs',
            'const assert = require("node:assert/strict");\nconst { pathToFileURL } = require("node:url");\n(async () => {\n  const submission = await import(pathToFileURL("/work/" + process.env.AUTOGRADE_SOURCE).href);\n  const add = typeof submission.add === "function" ? submission.add : submission.default?.add;\n  assert.equal(typeof add, "function", "Export an add function");\n  // Replace these assertions with tests for your assignment.\n  assert.equal(add(2, 3), 5);\n  assert.equal(add(-2, 2), 0);\n  console.log("2 checks passed");\n})().catch(error => { console.error(error); process.exitCode = 1; });\n'),
    Runtime("java", "Java 21", "eclipse-temurin:21-jdk-jammy", "Submission.java", (".java",), "Tests.java",
            'javac -J-Xmx256m -J-XX:ActiveProcessorCount=1 -d /work "/work/$AUTOGRADE_SOURCE" /work/Tests.java && exec java -Xmx256m -XX:ActiveProcessorCount=1 -cp /work Tests',
            'public class Tests {\n    public static void main(String[] args) {\n        // Match the class name and method to your assignment.\n        if (Submission.add(2, 3) != 5) throw new AssertionError("positive sum");\n        if (Submission.add(-2, 2) != 0) throw new AssertionError("zero sum");\n        System.out.println("2 checks passed");\n    }\n}\n'),
    Runtime("c", "C (GCC 14)", "gcc:14-bookworm", "submission.c", (".c",), "tests.sh",
            'gcc -std=c17 -x c -O0 -Wall -Wextra "/work/$AUTOGRADE_SOURCE" -o /work/program && exec /bin/sh /work/tests.sh',
            '#!/bin/sh\nset -eu\n# The source is compiled as /work/program before these tests run.\n# Replace inputs and expected outputs for your assignment.\nactual="$(printf "2 3\\n" | /work/program)"\ntest "$actual" = "5"\nactual="$(printf "%s\\n" "-2 2" | /work/program)"\ntest "$actual" = "0"\nprintf "2 checks passed\\n"\n'),
    Runtime("cpp", "C++ (GCC 14)", "gcc:14-bookworm", "submission.cpp", (".cpp", ".cc", ".cxx"), "tests.sh",
            'g++ -std=c++17 -x c++ -O0 -Wall -Wextra "/work/$AUTOGRADE_SOURCE" -o /work/program && exec /bin/sh /work/tests.sh',
            '#!/bin/sh\nset -eu\n# The source is compiled as /work/program before these tests run.\n# Replace inputs and expected outputs for your assignment.\nactual="$(printf "2 3\\n" | /work/program)"\ntest "$actual" = "5"\nactual="$(printf "%s\\n" "-2 2" | /work/program)"\ntest "$actual" = "0"\nprintf "2 checks passed\\n"\n'),
)
_BY_ID = {runtime.id: runtime for runtime in RUNTIMES}
_BUILD_IMAGES = {"maven": "margin-student-maven:1", "gradle": "margin-student-gradle:1"}
_LINT_IMAGES = {"python": "margin-lint-python:1", "node": "margin-lint-node:1"}
_LINT_LABELS = {"python": "Ruff", "node": "ESLint", "java": "Java compiler warnings",
                "c": "C compiler warnings", "cpp": "C++ compiler warnings"}


def _lint_runtime(runtime):
    return replace(runtime, image=_LINT_IMAGES.get(runtime.id, runtime.image))


def _lint_script(runtime, source_filename, project_files):
    files = ([source_filename] if project_files is None else
             ["project/" + file["path"] for file in project_files
              if Path(file["path"]).suffix.lower() in runtime.extensions])
    paths = [shlex.quote("/work/" + path) for path in files]
    arguments = " ".join(paths)
    if runtime.id == "python":
        command = "/usr/bin/env RAYON_NUM_THREADS=1 ruff check --isolated --no-cache --ignore-noqa --target-version py312 --select E4,E7,E9,F --output-format concise -- " + arguments
    elif runtime.id == "node":
        command = "/opt/margin/node_modules/.bin/eslint --no-config-lookup --no-inline-config --no-ignore --config /opt/margin/eslint.config.mjs -- " + arguments
    elif runtime.id == "java":
        command = "javac -J-Xmx256m -J-XX:ActiveProcessorCount=1 -Xlint:all -proc:none -d /tmp " + arguments
    else:
        compiler = "gcc -std=c17 -x c" if runtime.id == "c" else "g++ -std=c++17 -x c++"
        # Each translation unit is checked independently; no executable is linked or run.
        lines = ["status=0"]
        for path in paths:
            lines.append(compiler + " -fsyntax-only -Wall -Wextra -Wpedantic -I /work/project " + path + " || status=1")
        return "\n".join(lines + ['exit "$status"', ""])
    return "exec " + command + "\n"


def _project_template(runtime):
    if runtime.id in {"c", "cpp"}:
        compiler = "gcc -std=c17 -x c" if runtime.id == "c" else "g++ -std=c++17 -x c++"
        build = ("# Add the project's other source files to this compile command when needed.\n"
                 + compiler + ' -O0 -Wall -Wextra "/work/$AUTOGRADE_SOURCE" -I "$AUTOGRADE_PROJECT" -o /work/program\n')
        return runtime.test_template.replace("set -eu\n", "set -eu\n" + build).replace(
            "# The source is compiled as /work/program before these tests run.\n", "")
    return runtime.test_template


def _project_command(runtime):
    if runtime.id == "python":
        bootstrap = ('import os,runpy,sys; '
                     'sys.path[:0]=[os.path.dirname("/work/"+os.environ["AUTOGRADE_SOURCE"]),os.environ["AUTOGRADE_PROJECT"]]; '
                     'runpy.run_path("/work/tests.py",run_name="__main__")')
        return "exec python3 -I -c " + shlex.quote(bootstrap)
    if runtime.id == "java":
        return "exec /bin/sh /work/project-driver.sh"
    if runtime.id in {"c", "cpp"}:
        return "exec /bin/sh /work/tests.sh"
    return runtime.command


def _environment():
    # Never inherit Docker routing, registry credentials, proxies or exporters.
    allowed = ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "TEMP", "TMP")
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update(DOCKER_CLI_HINTS="false", OTEL_SDK_DISABLED="true", DO_NOT_TRACK="1",
               LANG="C.UTF-8", LC_ALL="C.UTF-8")
    return env


def _binary():
    executable = shutil.which("docker")
    if executable:
        return executable
    for candidate in ("/usr/local/bin/docker", "/opt/homebrew/bin/docker"):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise AutogradeError("Docker is not installed. Install and start a local Docker Engine or Docker Desktop with Linux containers.")


def _endpoint():
    host = os.environ.get("DOCKER_HOST", "")
    if host:
        if os.name == "nt" and host == "npipe:////./pipe/docker_engine":
            return host
        if host.startswith("unix://") and Path(host[7:]).is_absolute():
            try:
                if not Path(host[7:]).is_socket():
                    raise AutogradeError("The configured local Docker socket is unavailable.")
            except OSError:
                raise AutogradeError("The configured local Docker socket is unavailable.") from None
            return host
        raise AutogradeError("Autograding accepts only a local Unix socket or the local Windows Docker named pipe. Remote Docker hosts are not allowed.")
    # Deliberately do not load Docker contexts or ~/.docker/config.json. The
    # commands below always pass --host and an isolated, empty CLI config.
    if os.name == "nt":
        return "npipe:////./pipe/docker_engine"
    candidates = [Path.home() / ".docker/run/docker.sock", Path("/var/run/docker.sock")]
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg and Path(xdg).is_absolute():
        candidates.append(Path(xdg) / "docker.sock")
    for path in candidates:
        try:
            if path.is_socket():
                return "unix://" + str(path)
        except OSError:
            pass
    raise AutogradeError("The local Docker socket is unavailable. Start Docker Desktop or a local Docker Engine first.")


def _base(config):
    return [_binary(), "--config", str(config), "--host", _endpoint()]


def _capture(command, *, timeout, data=None, limit=MAX_OUTPUT_BYTES):
    """Bound memory across both pipes, including binary or unbounded output."""
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_environment(),
                                   shell=False, close_fds=True)
    except OSError:
        raise AutogradeError("Could not launch the local Docker command.") from None
    buffers = [bytearray(), bytearray()]
    lock = threading.Lock()
    exceeded = threading.Event()
    total = 0

    def read(stream, index):
        nonlocal total
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                with lock:
                    room = max(0, limit - total)
                    buffers[index].extend(chunk[:room])
                    total += min(room, len(chunk))
                    if len(chunk) > room:
                        exceeded.set()
                        break
        except (OSError, ValueError):
            pass
        finally:
            stream.close()

    readers = [threading.Thread(target=read, args=(process.stdout, 0), daemon=True),
               threading.Thread(target=read, args=(process.stderr, 1), daemon=True)]
    for reader in readers:
        reader.start()

    def write():
        try:
            process.stdin.write(data)
            process.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                process.stdin.close()
            except (OSError, ValueError):
                pass

    writer = threading.Thread(target=write, daemon=True) if data is not None else None
    if writer:
        writer.start()
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        while process.poll() is None:
            if exceeded.is_set() or time.monotonic() >= deadline:
                timed_out = not exceeded.is_set()
                process.kill()
                break
            time.sleep(0.02)
        process.wait(timeout=3)
    except BaseException:
        process.kill()
        process.wait(timeout=3)
        raise
    finally:
        for reader in readers:
            reader.join(timeout=1)
        if writer:
            writer.join(timeout=1)
    return {"exit_code": process.returncode, "stdout": bytes(buffers[0]), "stderr": bytes(buffers[1]),
            "timed_out": timed_out, "truncated": exceeded.is_set()}


def _metadata(base, arguments):
    result = _capture([*base, *arguments], timeout=_METADATA_TIMEOUT, limit=METADATA_LIMIT)
    if result["timed_out"] or result["truncated"]:
        raise AutogradeError("The local Docker metadata check did not complete within its limits.")
    return result


def _engine(base):
    fmt = '{"os":{{json .OSType}},"memory":{{json .MemoryLimit}},"pids":{{json .PidsLimit}},"cpu":{{json .CPUCfsQuota}},"swap":{{json .SwapLimit}},"security":{{json .SecurityOptions}}}'
    result = _metadata(base, ["info", "--format", fmt])
    if result["exit_code"] != 0:
        raise AutogradeError("Cannot reach the local Docker Engine. Start Docker and try again.")
    try:
        data = json.loads(result["stdout"])
        if data.get("os") != "linux":
            raise AutogradeError("Select Linux containers in Docker Desktop before running tests.")
        if any(data.get(key) is not True for key in ("memory", "pids", "cpu", "swap")):
            raise AutogradeError("This Docker Engine does not report all required memory, swap, process and CPU limits.")
        security = data.get("security", [])
        if not isinstance(security, list) or not any(isinstance(item, str) and item.startswith("name=seccomp,") and "unconfined" not in item for item in security):
            raise AutogradeError("This Docker Engine does not report an active default seccomp profile.")
    except (ValueError, TypeError, AttributeError):
        raise AutogradeError("Could not verify the local Docker Engine's isolation capabilities.") from None


def _image(base, runtime):
    fmt = '{"id":{{json .Id}},"os":{{json .Os}},"config":{{json .Config}}}'
    result = _metadata(base, ["image", "inspect", runtime.image, "--format", fmt])
    if result["exit_code"] != 0:
        if b"No such image:" in result.get("stderr", b""):
            return None
        raise AutogradeError("Could not inspect the selected local runtime image. Check the local Docker Engine and try again.")
    try:
        data = json.loads(result["stdout"])
        config = data.get("config")
        if (not isinstance(config, dict) or data.get("os") != "linux" or config.get("Volumes") or
                not re.fullmatch(r"sha256:[a-f0-9]{64}", data.get("id", ""))):
            raise AutogradeError("The selected image is not a Linux runtime without persistent image volumes.")
        return data["id"]
    except (ValueError, TypeError, AttributeError):
        raise AutogradeError("Could not verify the selected local runtime image.") from None


def get_runtimes():
    rows = [{"id": item.id, "label": item.label, "image": item.image,
             "source_filename": item.source_filename, "test_template": item.test_template,
             "project_test_template": _project_template(item), "extensions": list(item.extensions),
             "installed": False, "lint_image": _lint_runtime(item).image,
             "lint_installed": False, "lint_label": _LINT_LABELS[item.id],
             "student_tests_installed": False, "student_coverage_supported": item.id in {"python", "node", "java"}} for item in RUNTIMES]
    for row in rows:
        if row["id"] == "java":
            row["build_runners"] = [{"id": name, "label": name.title(), "image": image, "installed": False}
                                    for name, image in _BUILD_IMAGES.items()]
    result = {"available": False, "message": "", "runtimes": rows}
    try:
        with tempfile.TemporaryDirectory(prefix="margin-docker-client-") as config:
            base = _base(config)
            _engine(base)
            images = {}
            for runtime, row in zip(RUNTIMES, rows):
                if runtime.image not in images:
                    images[runtime.image] = _image(base, runtime)
                row["installed"] = images[runtime.image] is not None
                lint_runtime = _lint_runtime(runtime)
                if lint_runtime.image not in images:
                    images[lint_runtime.image] = _image(base, lint_runtime)
                row["lint_installed"] = images[lint_runtime.image] is not None
                student_runtime = replace(runtime, image="margin-student-java:1") if runtime.id == "java" else runtime
                if student_runtime.image not in images:
                    images[student_runtime.image] = _image(base, student_runtime)
                row["student_tests_installed"] = images[student_runtime.image] is not None
                for build in row.get("build_runners", []):
                    build["installed"] = _image(base, replace(runtime, image=build["image"])) is not None
            result["available"] = True
            result["message"] = "Local Docker is ready. Only installed images can run; Margin never pulls images automatically."
    except (AutogradeError, ProjectError) as exc:
        result["message"] = str(exc)
    return result


def _validate(runtime_id, source_filename, source_code, test_code, timeout_seconds, project_files=None, *, diagnostics=False, java_build=False):
    if not isinstance(runtime_id, str) or runtime_id not in _BY_ID:
        raise AutogradeError("Select one of the supported local runtimes.")
    runtime = _BY_ID[runtime_id]
    if project_files is not None:
        source_filename = normalize_path(source_filename)
        if (Path(source_filename).suffix.lower() not in runtime.extensions or
                not any(file["path"] == source_filename and file["text"] == source_code for file in project_files)):
            raise AutogradeError("Choose a matching source file from this project for the selected runtime.")
    elif (not isinstance(source_filename, str) or
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,110}\.[A-Za-z0-9]{1,8}", source_filename) or
            Path(source_filename).suffix.lower() not in runtime.extensions or
            not diagnostics and source_filename.lower() == runtime.test_filename.lower()):
        raise AutogradeError("Use a simple source filename with the selected language's extension, different from the test filename.")
    if runtime.id == "java":
        paths = [source_filename] if project_files is None else [file["path"] for file in project_files]
        if any(Path(path).suffix.lower() == ".java" and Path(path).suffix != ".java" for path in paths):
            raise AutogradeError("Java source filenames must use the lowercase .java extension. Rename those files before running tests.")
    for value in (source_code, test_code):
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_CODE_CHARS or "\x00" in value:
            raise AutogradeError("Provide nonblank source and instructor tests, each at most 200,000 characters and without NUL bytes.")
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeError:
            raise AutogradeError("Source and tests must contain valid UTF-8 text.") from None
    limit = 120 if java_build else 30
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= limit:
        raise AutogradeError(f"The test timeout must be a whole number from 1 to {limit} seconds.")
    return runtime


def _archive(runtime, source_filename, source_code, test_code, project_files=None, *, diagnostics=False):
    output = io.BytesIO()
    members = ([(source_filename, source_code)] if project_files is None else
               [("project/" + file["path"], file["text"]) for file in project_files])
    if diagnostics:
        members.append(("margin-lint.sh", _lint_script(runtime, source_filename, project_files)))
    else:
        members.append((runtime.test_filename, test_code))
    if not diagnostics and project_files is not None and runtime.id == "java" and runtime.test_filename == "Tests.java":
        sources = ["/work/project/" + file["path"] for file in project_files if file["path"].endswith(".java")]
        command = "javac -J-Xmx256m -J-XX:ActiveProcessorCount=1 -d /work " + " ".join(shlex.quote(path) for path in sources)
        command += " /work/Tests.java && exec java -Xmx256m -XX:ActiveProcessorCount=1 -cp /work Tests\n"
        members.append(("project-driver.sh", command))
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, content in members:
            payload = content.encode("utf-8")
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.uid, entry.gid = len(payload), 0o400, 65534, 65534
            archive.addfile(entry, io.BytesIO(payload))
    return output.getvalue()


def _command(base, runtime, image_id, name, source_filename, timeout_seconds, project_files=None, *, diagnostics=False, completion_marker=None, command_override=None, java_build=False):
    source_path = source_filename if project_files is None else "project/" + source_filename
    runtime_command = command_override or ("exec /bin/sh /work/margin-lint.sh" if diagnostics else (runtime.command if project_files is None else _project_command(runtime)))
    command = [*base, "run", "--rm", "--pull=never", "--name", name,
            "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user=65534:65534", "--pids-limit=128" if java_build else "--pids-limit=64",
            "--memory=1g" if java_build else "--memory=512m", "--memory-swap=1g" if java_build else "--memory-swap=512m", "--cpus=1",
            "--ulimit", f"cpu={timeout_seconds}:{timeout_seconds + 1}", "--ulimit", "fsize=67108864:67108864" if java_build else "fsize=16777216:16777216",
            "--ulimit", "nofile=1024:1024" if java_build else "nofile=128:128", "--ulimit", "core=0:0", "--ipc=private",
            "--tmpfs", f"/work:rw,exec,nosuid,nodev,size={'256m' if java_build else '64m'},uid=65534,gid=65534,mode=0700",
            "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={'64m' if java_build else '16m'},uid=65534,gid=65534,mode=0700",
            "--workdir=/work", "--log-driver=none", "--restart=no", "--no-healthcheck",
            "--entrypoint=/usr/bin/env", "-i", image_id,
            "-i", "PATH=/opt/java/openjdk/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME=/tmp", "PYTHONDONTWRITEBYTECODE=1", f"AUTOGRADE_SOURCE={source_path}", "AUTOGRADE_PROJECT=/work/project", "/usr/bin/timeout", "--signal=TERM", "--kill-after=1s",
            f"{timeout_seconds}s", "/bin/sh", "-c", "tar -xf - -C /work && " + runtime_command]
    if completion_marker is not None:
        # Capture the program's status separately from Docker/coreutils status codes.
        # The child still runs inside the same timeout process group and sandbox.
        supervisor = ('/bin/sh -c "$1"; result=$?; printf "\\n' + completion_marker
                      + '%s\\n" "$result" >&2; exit 0')
        command[-3:] = ["/bin/sh", "-c", supervisor, "margin-supervisor", command[-1]]
    return command


def _cleanup(base, name):
    # --rm can remove the container concurrently with this safety cleanup.
    # Treat confirmed absence as success, but never infer it from an arbitrary
    # Docker failure (for example a disconnected daemon).
    deadline = time.monotonic() + _CLEANUP_TIMEOUT

    def bounded(arguments):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        return _capture([*base, *arguments], timeout=min(remaining, 3), limit=METADATA_LIMIT)

    def complete(result):
        return result is not None and not result["timed_out"] and not result["truncated"]

    try:
        for _ in range(50):
            removed = bounded(["rm", "--force", "--volumes", name])
            if complete(removed) and (removed["exit_code"] == 0 or b"No such container" in removed["stderr"]):
                return True
            inspected = bounded(["container", "inspect", "--format", "{{.Id}}", name])
            if not complete(inspected):
                return False
            if inspected["exit_code"] != 0:
                return any(message in inspected["stderr"] for message in (b"No such container", b"No such object"))
            # It still exists, possibly marked "removal in progress". Retry
            # only this generated container name within the shared deadline.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.2, remaining))
        return False
    except AutogradeError:
        return False


def _retry_cleanup(base):
    with _PENDING_LOCK:
        pending = tuple(_PENDING_CLEANUP)
    for endpoint, name in pending:
        cleanup_base = [*base[:3], "--host", endpoint]
        if not _cleanup(cleanup_base, name):
            raise AutogradeError("A previous test container still needs cleanup. Restore local Docker and retry before starting another test.")
        with _PENDING_LOCK:
            _PENDING_CLEANUP.discard((endpoint, name))


def _text(value):
    # Preserve ordinary whitespace; remove terminal escape/control sequences.
    value = value.decode("utf-8", errors="replace")
    value = re.sub(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))", "", value)
    return "".join(ch for ch in value if ch in "\n\r\t" or ord(ch) >= 32 and ord(ch) != 127)


def _run(runtime_id, source_filename, source_code, test_code, timeout_seconds=15, project_files=None, *, diagnostics=False, student_script=None, student_image=None, java_build=False):
    result = {"runtime_id": runtime_id, "status": "error", "exit_code": None, "stdout": "", "stderr": "",
              "timed_out": False, "truncated": False, "advisory_only": True,
              "message": "Tests have not run. Model and instructor scores are unchanged."}
    try:
        if project_files is not None:
            project_files = validate_project_files(project_files)
            source_filename = normalize_path(source_filename)
        if java_build and (runtime_id != "java" or student_script is None or project_files is None
                           or student_image not in _BUILD_IMAGES.values() or diagnostics):
            raise AutogradeError("Invalid Java build runtime configuration.")
        runtime = _validate(runtime_id, source_filename, source_code, test_code, timeout_seconds, project_files,
                            diagnostics=diagnostics, java_build=java_build)
        if diagnostics:
            runtime = _lint_runtime(runtime)
        if student_script is not None:
            runtime = replace(runtime, test_filename="margin-student.sh", image=student_image or runtime.image)
            test_code = student_script
        payload = _archive(runtime, source_filename, source_code, test_code, project_files, diagnostics=diagnostics)
        with tempfile.TemporaryDirectory(prefix="margin-docker-client-") as config:
            base = _base(config)
            _retry_cleanup(base)
            _engine(base)
            image_id = _image(base, runtime)
            if image_id is None:
                raise AutogradeError("This runtime image is not installed. Install the displayed image yourself, then check runtimes again.")
            name = "margin-test-" + uuid.uuid4().hex
            completion_marker = "__MARGIN_EXIT_" + uuid.uuid4().hex + "__:"
            clean = False
            started = time.monotonic()
            try:
                output = _capture(_command(base, runtime, image_id, name, source_filename, timeout_seconds, project_files, diagnostics=diagnostics, completion_marker=completion_marker, command_override="exec /bin/sh /work/margin-student.sh" if student_script is not None else None, java_build=java_build),
                                  timeout=timeout_seconds + 3, data=payload)
                run_elapsed = time.monotonic() - started
            finally:
                clean = _cleanup(base, name)
                if not clean:
                    with _PENDING_LOCK:
                        _PENDING_CLEANUP.add((base[-1], name))
            completed = re.search(rb"\n" + re.escape(completion_marker.encode("ascii")) + rb"([0-9]{1,3})\n\Z", output["stderr"])
            program_completed = output["exit_code"] == 0 and completed is not None and int(completed[1]) <= 255
            if program_completed:
                output["exit_code"] = int(completed[1])
                output["stderr"] = output["stderr"][:completed.start()]
            elif output["exit_code"] == 124 or (output["exit_code"] == 137 and run_elapsed >= timeout_seconds):
                output["timed_out"] = True
            result.update(exit_code=output["exit_code"], stdout=_text(output["stdout"]), stderr=_text(output["stderr"]),
                          timed_out=output["timed_out"], truncated=output["truncated"])
            if not clean:
                result["message"] = "The test container's removal could not be confirmed. Check local Docker before running another test. Scores are unchanged."
            elif output["truncated"]:
                result["message"] = "The test exceeded the output limit and was stopped. Scores are unchanged."
            elif output["timed_out"]:
                result.update(status="timeout", message="The test exceeded its time limit and was stopped. Scores are unchanged.")
            elif not program_completed and output["exit_code"] in (125, 126, 127):
                result.update(message="Docker could not start or execute the selected runtime. Check the installed image. Scores are unchanged.")
            else:
                result.update(status="passed" if output["exit_code"] == 0 else "failed",
                              message="The instructor test process exited successfully." if output["exit_code"] == 0 else "The instructor test process returned a failing exit code.")
                result["message"] += " This is a test result, not a grade or proof of test integrity. Model and instructor scores are unchanged."
    except (AutogradeError, ProjectError) as exc:
        result["message"] = str(exc)
    return result


def run_autograde(runtime_id, source_filename, source_code, test_code, timeout_seconds=15, project_files=None):
    return _run(runtime_id, source_filename, source_code, test_code, timeout_seconds, project_files)


def run_lint(runtime_id, source_filename, source_code, timeout_seconds=15, project_files=None):
    result = _run(runtime_id, source_filename, source_code, "fixed local diagnostics", timeout_seconds,
                  project_files, diagnostics=True)
    result["diagnostic_label"] = _LINT_LABELS.get(runtime_id, "Code checks") if isinstance(runtime_id, str) else "Code checks"
    if result["status"] in {"passed", "failed"}:
        result["message"] = ("Code checks completed. Review all reported warnings and errors; a successful exit can still include warnings. "
                             "Submitted programs were not run. Model and instructor scores are unchanged.")
    else:
        result["message"] = result["message"].replace("Tests", "Code checks").replace("test container", "code-check container").replace("The test", "The code check")
    return result
