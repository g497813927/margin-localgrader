import io
import tarfile

import pytest
from grader import autograde, student_tests


def files():
    return [{"path": "add.py", "text": "def add(a,b): return a+b\n"},
            {"path": "test_add.py", "text": "import unittest\nclass Check(unittest.TestCase):\n def test_add(self): self.assertEqual(2+3,5)\n"}]


def test_student_tests_use_bounded_existing_runner(monkeypatch):
    seen = []
    def run(*args, **kwargs):
        seen.append((args, kwargs))
        return {"status": "passed", "message": "instructor test process", "advisory_only": True}
    monkeypatch.setattr(autograde, "_run", run)
    result = student_tests.run_student_tests("python", files(), ["test_add.py"], collect_coverage=True)
    assert result["test_origin"] == "student"
    assert result["advisory_only"] is True and "score" not in result
    assert "suite.countTestCases()" in seen[0][1]["student_script"]
    assert "trace.Trace" in seen[0][1]["student_script"]
    assert seen[0][0][5] == sorted(files(), key=lambda x: x["path"])


@pytest.mark.parametrize("paths", [["../bad.py"], ["absent.py"], ["test_add.py", "test_add.py"], []])
def test_invalid_selection_never_launches(monkeypatch, paths):
    monkeypatch.setattr(autograde, "_run", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError):
        student_tests.run_student_tests("python", files(), paths)


def test_java_script_disables_processors_and_requires_tests():
    project = [{"path": "src/example/AddTest.java", "text": "package example;\npublic class AddTest {}"}]
    script = student_tests._script("java", project, [project[0]["path"]], True)
    assert "-proc:none" in script
    assert "--select-class example.AddTest" in script
    assert "--fail-if-no-tests" in script
    assert "jacocoagent.jar" in script
    assert "selected test classes excluded" in script
    assert "example/AddTest.class" in script


def test_internal_command_override_retains_sandbox():
    command = autograde._command(["docker"], autograde._BY_ID["python"], "sha256:abc", "test", "add.py", 15,
                                files(), command_override="exec /bin/sh /work/margin-student.sh")
    for option in ["--network=none", "--read-only", "--pull=never", "--log-driver=none"]:
        assert option in command
    assert command[-1].endswith("exec /bin/sh /work/margin-student.sh")


def test_student_script_archived_outside_project():
    from dataclasses import replace
    runtime = replace(autograde._BY_ID["python"], test_filename="margin-student.sh")
    archive = autograde._archive(runtime, "add.py", files()[0]["text"], "echo ok\n", files())
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        assert set(tar.getnames()) == {"project/add.py", "project/test_add.py", "margin-student.sh"}


def test_student_endpoint_preserves_lock_and_no_grade(monkeypatch):
    from fastapi.testclient import TestClient
    import importlib
    app = importlib.import_module("grader.app")
    client = TestClient(app.app)
    monkeypatch.setattr(student_tests, "run_student_tests", lambda **k: {"advisory_only": True, "test_origin": "student"})
    payload = {"runtime_id": "python", "project_files": files(), "test_paths": ["test_add.py"]}
    assert client.post("/api/autograde/student-tests", json=payload).json()["advisory_only"] is True
    with app.AUTOGRADE_LOCK:
        assert client.post("/api/autograde/student-tests", json=payload).status_code == 409
    assert client.post("/api/autograde/student-tests", json=payload, headers={"Origin":"https://example.com"}).status_code == 403


def test_python_template_preserves_placeholder_words_in_selected_path():
    path = "test_COVERAGE_PATHS.py"
    script = student_tests._script("python", [{"path": path, "text": "pass"}], [path], True)
    assert "'/work/project/test_COVERAGE_PATHS.py'" in script
    assert "COVERAGE = True" in script
    assert "for index, path in enumerate(PATHS):" in script
