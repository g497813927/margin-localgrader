"""Offline diagnostics are separate evidence and never run submission entrypoints."""
import importlib
import io
import tarfile

from fastapi.testclient import TestClient
import pytest

from grader import autograde as ag

module = importlib.import_module("grader.app")
client = TestClient(module.app)


@pytest.fixture
def captured(monkeypatch):
    calls, images = [], []
    ag._PENDING_CLEANUP.clear()
    monkeypatch.setattr(ag, "_base", lambda config: ["docker", "--config", str(config), "--host", "unix:///local.sock"])
    monkeypatch.setattr(ag, "_engine", lambda base: None)
    def image(base, runtime):
        images.append(runtime.image)
        return "sha256:" + "b" * 64
    monkeypatch.setattr(ag, "_image", image)
    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return {"exit_code": 0, "stdout": b"", "stderr": b"", "timed_out": False, "truncated": False}
    monkeypatch.setattr(ag, "_capture", capture)
    return calls, images


def script(captured):
    with tarfile.open(fileobj=io.BytesIO(captured[0][0][1]["data"])) as archive:
        return archive.extractfile("margin-lint.sh").read().decode(), archive.getnames()


@pytest.mark.parametrize("runtime,filename,expected", [
    ("python", "tests.py", "ruff check --isolated --no-cache --ignore-noqa --target-version py312 --select E4,E7,E9,F"),
    ("node", "tests.cjs", "/opt/margin/node_modules/.bin/eslint --no-config-lookup --no-inline-config --no-ignore"),
    ("java", "Tests.java", "-Xlint:all -proc:none -d /tmp"),
    ("c", "program.c", "gcc -std=c17 -x c -fsyntax-only -Wall -Wextra -Wpedantic"),
    ("cpp", "program.cpp", "g++ -std=c++17 -x c++ -fsyntax-only -Wall -Wextra -Wpedantic"),
])
def test_fixed_diagnostics_commands_use_same_isolation(captured, runtime, filename, expected):
    result = ag.run_lint(runtime, filename, "synthetic source")
    assert result["status"] == "passed" and result["advisory_only"] is True
    assert "scores are unchanged" in result["message"]
    driver, members = script(captured)
    assert expected in driver and filename in driver
    assert members == [filename, "margin-lint.sh"]
    command = captured[0][0][0]
    for option in ("--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
                   "--security-opt=no-new-privileges", "--user=65534:65534", "--log-driver=none"):
        assert option in command
    assert command[-1] == "tar -xf - -C /work && exec /bin/sh /work/margin-lint.sh"
    assert "sha256:" + "b" * 64 in command
    assert "exec java " not in driver and "exec node " not in driver
    assert captured[0][-1][0][-4:-1] == ["rm", "--force", "--volumes"]


@pytest.mark.parametrize("runtime,image", [("python", "margin-lint-python:1"), ("node", "margin-lint-node:1")])
def test_lint_requires_separate_installed_image_without_fallback(captured, monkeypatch, runtime, image):
    monkeypatch.setattr(ag, "_image", lambda base, choice: captured[1].append(choice.image))
    choice = ag._BY_ID[runtime]
    result = ag.run_lint(runtime, choice.source_filename, "source")
    assert result["status"] == "error" and captured[1] == [image]
    assert captured[0] == []
    assert "not installed" in result["message"]


@pytest.mark.parametrize("runtime,suffix", [("python", ".py"), ("node", ".js"), ("java", ".java"), ("c", ".c"), ("cpp", ".cpp")])
def test_all_project_sources_are_checked_and_paths_are_quoted(captured, runtime, suffix):
    files = [{"path": "src/main" + suffix, "text": "source"},
             {"path": "src/odd' folder/helper" + suffix, "text": "helper"},
             {"path": "README.md", "text": "not code"}]
    result = ag.run_lint(runtime, files[0]["path"], files[0]["text"], project_files=files)
    assert result["status"] == "passed"
    driver, members = script(captured)
    import shlex
    assert shlex.quote("/work/project/" + files[1]["path"]) in driver
    assert "/work/project/README.md" not in driver
    assert "project/README.md" in members
    assert "project-driver.sh" not in members


def test_lint_warnings_remain_visible_without_assigning_scores(captured, monkeypatch):
    monkeypatch.setattr(ag, "_capture", lambda *a, **k: {
        "exit_code": 0, "stdout": b"", "stderr": b"source.c: warning: unused variable", "timed_out": False, "truncated": False})
    result = ag.run_lint("c", "source.c", "int main(){}")
    assert result["status"] == "passed" and "unused variable" in result["stderr"]
    assert "warnings" in result["message"] and "score" not in result


@pytest.mark.parametrize("case", ["entry", "helper"])
def test_lint_keeps_java_extension_validation(captured, case):
    files = [{"path": "Submission.java", "text": "class Submission {}"},
             {"path": "Helper.JAVA", "text": "class Helper {}"}]
    result = (ag.run_lint("java", "Submission.JAVA", "class Submission {}") if case == "entry" else
              ag.run_lint("java", files[0]["path"], files[0]["text"], project_files=files))
    assert result["status"] == "error" and captured[0] == [] and captured[1] == []
    assert "lowercase .java" in result["message"]


def test_catalog_distinguishes_installed_runtime_and_linter(captured, monkeypatch):
    def image(base, choice):
        captured[1].append(choice.image)
        return None if choice.image.startswith("margin-lint-") else "sha256:" + "a" * 64
    monkeypatch.setattr(ag, "_image", image)
    result = ag.get_runtimes()
    assert result["available"]
    for row in result["runtimes"]:
        assert row["installed"] is True
        assert row["lint_installed"] == (row["id"] not in {"python", "node"})
        assert row["lint_label"]
    assert len(captured[1]) == len(set(captured[1]))


def body():
    return {"runtime_id": "python", "source_filename": "code.py", "source_code": "print('synthetic')", "timeout_seconds": 5}


def test_lint_api_requires_no_test_script_and_never_grades(monkeypatch):
    seen = []
    def run(**kwargs):
        seen.append(kwargs)
        return {"status": "passed", "advisory_only": True}
    monkeypatch.setattr(ag, "run_lint", run)
    monkeypatch.setattr(ag, "run_autograde", lambda *a, **k: pytest.fail("Do not run instructor tests"))
    monkeypatch.setattr(module.providers, "predict", lambda *a, **k: pytest.fail("Do not grade"))
    response = client.post("/api/autograde/lint", json=body())
    assert response.status_code == 200 and response.json()["advisory_only"]
    assert seen == [{**body(), "project_files": None}]
    assert response.headers["cache-control"] == "no-store"


def test_lint_api_enforces_origin_shared_lock_and_no_arbitrary_commands(monkeypatch):
    monkeypatch.setattr(ag, "run_lint", lambda **k: pytest.fail("Must not run"))
    assert client.post("/api/autograde/lint", json=body(), headers={"Origin": "https://example.com"}).status_code == 403
    with module.AUTOGRADE_LOCK:
        assert client.post("/api/autograde/lint", json=body()).status_code == 409
    assert client.post("/api/autograde/lint", json={**body(), "test_code": "arbitrary"}).status_code == 422


def test_lint_api_sanitizes_failure_and_releases_lock(monkeypatch, caplog, capsys):
    def fail(**kwargs):
        raise RuntimeError("SYNTHETIC_PRIVATE_DIAGNOSTIC")
    monkeypatch.setattr(ag, "run_lint", fail)
    response = client.post("/api/autograde/lint", json=body())
    assert response.status_code == 503 and not module.AUTOGRADE_LOCK.locked()
    output = capsys.readouterr()
    assert "SYNTHETIC_PRIVATE_DIAGNOSTIC" not in response.text + caplog.text + output.out + output.err
