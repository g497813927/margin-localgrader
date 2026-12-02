import ast
import io
import subprocess
import sys
import tarfile
from types import SimpleNamespace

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


@pytest.mark.parametrize("runtime,path", [
    ("python", "test_value.PY"), ("python", "checks/test_value.PY"),
    ("node", "test_value.JS"), ("node", "test_value.MJS"), ("node", "test_value.CJS"),
    ("java", "ValueTest.JAVA"), ("c", "test_value.SH"), ("cpp", "test_value.SH"),
])
def test_noncanonical_test_extensions_rejected_before_launch(monkeypatch, runtime, path):
    monkeypatch.setattr(autograde, "_run", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(autograde.AutogradeError, match="lowercase filename extensions"):
        student_tests.run_student_tests(runtime, [{"path": path, "text": "synthetic"}], [path])


@pytest.mark.parametrize("runtime,source,test", [
    ("python", "A.PY", "test_value.py"), ("node", "A.JS", "test_value.js"),
    ("c", "A.C", "test_value.sh"), ("cpp", "A.CPP", "test_value.sh"),
])
def test_source_candidate_casing_matches_project_validation(monkeypatch, runtime, source, test):
    seen = []
    def run(*args, **kwargs):
        seen.append(args[1])
        return {"status": "passed", "message": "student test", "advisory_only": True}
    monkeypatch.setattr(autograde, "_run", run)
    result = student_tests.run_student_tests(runtime, [
        {"path": source, "text": "synthetic source"}, {"path": test, "text": "synthetic test"},
    ], [test])
    assert seen == [source]
    assert result["advisory_only"] is True and "score" not in result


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


def test_python_import_root_discovery_stops_at_project_boundary():
    project = [{"path": "__init__.py", "text": ""},
               {"path": "checks/__init__.py", "text": ""},
               {"path": "checks/test_one.py", "text": "pass"}]
    script = student_tests._script("python", project, ["checks/test_one.py"], False)
    assert "subprocess.run" not in script
    assert "'/work/project/checks/test_one.py'" in script


def _run_synthetic_python(tmp_path, project, paths, coverage=False):
    """Run only these authored fixtures, never an uploaded/student source file."""
    for file in project:
        path = tmp_path / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(file["text"], encoding="utf-8")
    shell = student_tests._script("python", project, paths, coverage)
    code = shell.split("<<'MARGIN_PYTHON'\n", 1)[1].rsplit("MARGIN_PYTHON\n", 1)[0]
    code = code.replace("/work/project", tmp_path.as_posix())
    return subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path,
                          capture_output=True, text=True, timeout=10)


def test_packaged_python_tests_initialize_parents_and_keep_relative_imports(tmp_path):
    project = [
        {"path": "src/checks/__init__.py", "text": "ROOT_VALUE = 7\n"},
        {"path": "src/checks/helpers.py", "text": "from . import ROOT_VALUE\nVALUE = ROOT_VALUE\n"},
        {"path": "src/checks/nested/__init__.py", "text": ""},
        {"path": "src/checks/nested/test_add.py", "text": "import unittest\nfrom ..helpers import VALUE\nclass Check(unittest.TestCase):\n def test_value(self): self.assertEqual(VALUE, 7)\n"},
        {"path": "loose/test-other.py", "text": "import unittest\nclass Loose(unittest.TestCase):\n def test_value(self): self.assertTrue(True)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project,
                                   ["src/checks/nested/test_add.py", "loose/test-other.py"])
    assert result.returncode == 0, result.stderr
    assert "checks.nested.test_add.Check" in result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    assert "Python test root: src" in result.stdout
    assert "Python test root: loose" in result.stdout


def test_python_duplicate_package_roots_isolate_deferred_imports_and_coverage(tmp_path):
    project, paths = [], []
    for root, value in (("one", 11), ("two", 22)):
        path = root + "/tests/test_value.py"
        paths.append(path)
        project.extend([
            {"path": root + "/tests/__init__.py", "text": f"VALUE = {value}\n"},
            {"path": root + "/tests/helpers.py", "text": "from . import VALUE\n"},
            {"path": root + "/calculation.py", "text": f"VALUE = sum([{value}, 1])\n"},
            {"path": path, "text": f'''import unittest
from .helpers import VALUE
class Check(unittest.TestCase):
    def test_value(self):
        from tests.helpers import VALUE as deferred
        import calculation
        self.assertEqual(VALUE, {value})
        self.assertEqual(deferred, {value})
        self.assertEqual(calculation.VALUE, {value + 1})
'''},
        ])
    result = _run_synthetic_python(tmp_path, project, paths, coverage=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    for root in ("one", "two"):
        assert "Python test root: " + root in result.stdout
        assert root + "/calculation.py executed lines: 1" in result.stdout
        assert root + "/tests/__init__.py executed lines: 1" in result.stdout
    assert "test_value.py executed lines:" not in result.stdout


@pytest.mark.parametrize("base", ["", "src/"])
def test_python_namespace_packages_support_relative_and_absolute_imports(tmp_path, base):
    project = [
        {"path": base + "acme/helpers.py", "text": "VALUE = sum([4, 5])\n"},
        {"path": base + "acme/tests/test_value.py", "text": '''import unittest
from ..helpers import VALUE
class Check(unittest.TestCase):
    def test_namespace(self):
        from acme.helpers import VALUE as deferred
        self.assertEqual((VALUE, deferred), (9, 9))
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, [base + "acme/tests/test_value.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "acme.tests.test_value.Check" in result.stderr
    assert base + "acme/helpers.py executed lines: 1" in result.stdout
    assert "test_value.py executed lines:" not in result.stdout


@pytest.mark.parametrize("location", ["sibling", "root", "qualified_sibling_package", "qualified_sibling_namespace", "stdlib"])
def test_python_matching_directory_import_can_remain_standalone(tmp_path, location):
    directory = "unittest" if location == "stdlib" else "calculator"
    path = directory + "/test_value.py"
    text = "import unittest\n"
    project = []
    if location in {"qualified_sibling_package", "qualified_sibling_namespace"}:
        project.extend([
            {"path": "calculator/calculator/core.py", "text": "VALUE = 9\n"},
            {"path": "calculator/calculator/test_value.py", "text": "raise AssertionError('UNSELECTED_TEST')\n"},
            {"path": "calculator/core.py", "text": "raise AssertionError('WRONG_NAMESPACE')\n"},
        ])
        if location == "qualified_sibling_package":
            project.append({"path": "calculator/calculator/__init__.py", "text": ""})
        text += "import calculator.core\n"
    elif location != "stdlib":
        source = "calculator/calculator.py" if location == "sibling" else "calculator.py"
        project.append({"path": source, "text": "VALUE = 9\n"})
        text += "import calculator\n"
    else:
        project.append({"path": "unittest/mock.py", "text": "raise AssertionError('WRONG_NAMESPACE')\n"})
        text += "from unittest.mock import Mock\n"
    expression = ("Mock is not None" if location == "stdlib" else
                  "calculator.core.VALUE == 9" if location.startswith("qualified_sibling_") else "calculator.VALUE == 9")
    text += "class Check(unittest.TestCase):\n def test_value(self): self.assertTrue(" + expression + ")\n"
    project.append({"path": path, "text": text})
    result = _run_synthetic_python(tmp_path, project, [path])
    assert result.returncode == 0, result.stderr
    assert "margin_student_test_0.Check" in result.stderr


def test_python_existing_src_package_does_not_gain_bare_helper_precedence(tmp_path):
    project = [
        {"path": "src/acme/__init__.py", "text": ""},
        {"path": "src/acme/core.py", "text": "from utils import VALUE\n"},
        {"path": "src/utils.py", "text": "VALUE = 9\n"},
        {"path": "src/acme/tests/utils.py", "text": "raise AssertionError('WRONG_TEST_HELPER')\n"},
        {"path": "src/acme/tests/test_core.py", "text": "import unittest\nfrom acme.core import VALUE\nclass Check(unittest.TestCase):\n def test_value(self): self.assertEqual(VALUE, 9)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, ["src/acme/tests/test_core.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "acme.tests.test_core.Check" in result.stderr
    assert "src/utils.py executed lines: 1" in result.stdout


@pytest.mark.parametrize("from_import", [False, True])
@pytest.mark.parametrize("eager", [False, True])
def test_python_nested_tests_keep_bare_regular_ancestor_imports(tmp_path, from_import, eager):
    initializer = "VALUE = 9\nprint('ANCESTOR_INITIALIZED')\n"
    if eager:
        initializer += "from .nested import test_value\n"
    imports = "from checks import VALUE" if from_import else "import checks\nVALUE = checks.VALUE"
    project = [
        {"path": "checks/__init__.py", "text": initializer},
        {"path": "checks/nested/helper.py", "text": "VALUE = 4\n"},
        {"path": "src/checks/__init__.py", "text": "raise AssertionError('WRONG_ANCESTOR')\n"},
        {"path": "src/helper.py", "text": "raise AssertionError('WRONG_BARE_HELPER')\n"},
        {"path": "checks/nested/test_value.py", "text": "import unittest\n" + imports + '''
from helper import VALUE as HELPER
print('SELECTED_TEST_INITIALIZED')
class Check(unittest.TestCase):
    def test_values(self):
        import checks
        self.assertEqual((VALUE, checks.VALUE, HELPER), (9, 9, 4))
        self.assertIs(checks.nested.test_value.Check, Check)
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, ["checks/nested/test_value.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "checks.nested.test_value.Check" in result.stderr
    assert result.stdout.count("ANCESTOR_INITIALIZED") == 1
    assert result.stdout.count("SELECTED_TEST_INITIALIZED") == 1


def test_python_promoted_namespace_helpers_apply_during_eager_initialization(tmp_path):
    project = [
        {"path": "checks/__init__.py", "text": "print('SELECTED_INIT')\nfrom .nested import test_value\n"},
        {"path": "checks/nested/helper.py", "text": "VALUE = 4\n"},
        {"path": "src/helper.py", "text": "raise AssertionError('WRONG_BARE_HELPER')\n"},
        {"path": "checks/nested/test_value.py", "text": '''import unittest
from checks.nested.helper import VALUE as QUALIFIED
from helper import VALUE as BARE
class Check(unittest.TestCase):
    def test_helpers(self):
        import checks
        self.assertIs(checks.nested.test_value.Check, Check)
        self.assertEqual((QUALIFIED, BARE), (4, 4))
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, ["checks/nested/test_value.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "checks.nested.test_value.Check" in result.stderr
    assert result.stdout.count("SELECTED_INIT") == 1


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("source_package", [False, True])
@pytest.mark.parametrize("from_package", [False, True])
def test_python_absolute_namespace_keeps_selected_and_bare_helpers(tmp_path, reverse, source_package, from_package):
    qualified = "from checks import helper\nQUALIFIED = helper.VALUE" if from_package else "from checks.helper import VALUE as QUALIFIED"
    imports = [qualified, "from helper import VALUE as BARE"]
    project = [
        {"path": "checks/helper.py", "text": "VALUE = 4\n"},
        {"path": "src/checks/helper.py", "text": "raise AssertionError('WRONG_HELPER')\n"},
        {"path": "checks/test_value.py", "text": "import unittest\n" + "\n".join(imports[::-1] if reverse else imports) + '''
class Check(unittest.TestCase):
    def test_helpers(self):
        from checks.helper import VALUE
        self.assertEqual((QUALIFIED, BARE, VALUE), (4, 4, 4))
'''},
    ]
    if source_package:
        project.append({"path": "src/checks/__init__.py", "text": "raise AssertionError('WRONG_PACKAGE')\n"})
    result = _run_synthetic_python(tmp_path, project, ["checks/test_value.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "checks.test_value.Check" in result.stderr


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("regular_decoy", [False, True])
@pytest.mark.parametrize("source_package", [False, True])
def test_python_selected_namespace_shares_source_without_losing_tests(tmp_path, reverse, regular_decoy, source_package):
    imports = ["from acme.core import VALUE as CORE", "from .helper import VALUE as HELPER"]
    project = [
        {"path": "src/acme/core.py", "text": "VALUE = 9\n"},
        {"path": "src/acme/tests/helper.py", "text": "raise AssertionError('WRONG_HELPER')\n"},
        {"path": "src/acme/tests/test_core.py", "text": "raise AssertionError('UNSELECTED_TEST')\n"},
        {"path": "acme/tests/helper.py", "text": "VALUE = 4\n"},
        {"path": "acme/tests/test_core.py", "text": "import unittest\n" + "\n".join(imports[::-1] if reverse else imports) + '''
class Check(unittest.TestCase):
    def test_shared_namespace(self):
        from acme.core import VALUE
        from acme.tests.helper import VALUE as DEFERRED_HELPER
        self.assertEqual((CORE, HELPER, VALUE, DEFERRED_HELPER), (9, 4, 9, 4))
'''},
    ]
    if source_package:
        project.append({"path": "src/acme/__init__.py", "text": "raise AssertionError('SHADOWED_SOURCE_INITIALIZER')\n"})
    if regular_decoy:
        project.append({"path": "src/acme/tests/__init__.py", "text": "raise AssertionError('WRONG_NESTED_PACKAGE')\n"})
    result = _run_synthetic_python(tmp_path, project, ["acme/tests/test_core.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "acme.tests.test_core.Check" in result.stderr
    assert "src/acme/core.py executed lines: 1" in result.stdout


def test_python_duplicate_namespace_roots_remain_isolated(tmp_path):
    project, paths = [], []
    for base, value in (("one/src/", 11), ("two/src/", 22)):
        path = base + "acme/tests/test_value.py"
        paths.append(path)
        project.extend([
            {"path": base + "acme/helpers.py", "text": f"VALUE = {value}\n"},
            {"path": path, "text": f'''import unittest
from ..helpers import VALUE
class Check(unittest.TestCase):
    def test_namespace(self):
        from acme.helpers import VALUE as deferred
        self.assertEqual((VALUE, deferred), ({value}, {value}))
'''},
        ])
    result = _run_synthetic_python(tmp_path, project, paths, coverage=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    for base in ("one/src/", "two/src/"):
        assert "Python test root: " + base.rstrip("/") in result.stdout
        assert base + "acme/helpers.py executed lines: 1" in result.stdout


def test_python_selected_src_initializer_shares_namespace_import_root(tmp_path):
    project = [
        {"path": "src/acme/__init__.py", "text": "import unittest\nprint('SYNTHETIC_PACKAGE_INIT')\nVALUE = 7\nclass InitCheck(unittest.TestCase):\n def test_init(self): self.assertEqual(VALUE, 7)\n"},
        {"path": "src/acme/tests/test_value.py", "text": "import unittest\nfrom .. import VALUE\nclass Check(unittest.TestCase):\n def test_child(self): self.assertEqual(VALUE, 7)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, ["src/acme/__init__.py", "src/acme/tests/test_value.py"])
    assert result.returncode == 0, result.stderr
    assert "Ran 2 tests" in result.stderr
    assert result.stdout.count("SYNTHETIC_PACKAGE_INIT") == 1
    assert "Python test root:" not in result.stdout


def test_python_nonidentifier_path_keeps_standalone_fallback(tmp_path):
    base = "not a package/tests-with-dash/"
    project = [
        {"path": base + "helper.py", "text": "VALUE = 7\n"},
        {"path": base + "test-value.py", "text": "import unittest\nfrom helper import VALUE\nclass Check(unittest.TestCase):\n def test_value(self): self.assertEqual(VALUE, 7)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, [base + "test-value.py"])
    assert result.returncode == 0, result.stderr
    assert "margin_student_test_0.Check" in result.stderr


@pytest.mark.parametrize("source_root", ["", "src/"])
def test_python_standalone_keeps_sibling_and_absolute_imports(tmp_path, source_root):
    base = source_root + "loose/"
    project = [
        {"path": base + "helper.py", "text": "VALUE = 7\n"},
        {"path": source_root + "acme/shared.py", "text": "ADDEND = 6\n"},
        {"path": base + "test_value.py", "text": "import unittest\nfrom helper import VALUE\nfrom acme.shared import ADDEND\nclass Check(unittest.TestCase):\n def test_value(self): self.assertEqual(VALUE + ADDEND, 13)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, [base + "test_value.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "margin_student_test_0.Check" in result.stderr
    assert base + "helper.py executed lines: 1" in result.stdout


def test_python_standalone_roots_isolate_same_named_helpers(tmp_path):
    project, paths = [], []
    for root, value in (("one", 11), ("two", 22)):
        path = root + "/test_value.py"
        paths.append(path)
        project.extend([
            {"path": root + "/helper.py", "text": f"VALUE = {value}\n"},
            {"path": path, "text": f"import unittest\nfrom helper import VALUE\nclass Check(unittest.TestCase):\n def test_value(self):\n  import helper\n  self.assertEqual((VALUE, helper.VALUE), ({value}, {value}))\n"},
        ])
    result = _run_synthetic_python(tmp_path, project, paths)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    assert "Python test root: one" in result.stdout and "Python test root: two" in result.stdout


@pytest.mark.parametrize("source_package", [False, True])
@pytest.mark.parametrize("test_package", [False, True])
def test_python_tests_import_sibling_src_with_coverage(tmp_path, source_package, test_package):
    project = [
        {"path": "src/story/engine.py", "text": "def route(choice):\n return choice.upper()\n"},
        {"path": "tests/test_engine.py", "text": '''import unittest
from story.engine import route
class Check(unittest.TestCase):
    def test_route(self):
        from story.engine import route as deferred
        self.assertEqual(route('forest'), 'FOREST')
        self.assertIs(route, deferred)
'''},
    ]
    if source_package:
        project.append({"path": "src/story/__init__.py", "text": ""})
    if test_package:
        project.append({"path": "tests/__init__.py", "text": ""})
    result = _run_synthetic_python(tmp_path, project, ["tests/test_engine.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "Ran 1 test" in result.stderr
    assert "src/story/engine.py executed lines: 1, 2" in result.stdout


@pytest.mark.parametrize("test_path", ["test_engine.py", "tests/nested/test_engine.py"])
def test_python_sibling_src_preserves_standalone_test_helpers(tmp_path, test_path):
    directory = test_path.rsplit("/", 1)[0] + "/" if "/" in test_path else ""
    project = [
        {"path": "src/engine.py", "text": "VALUE = 8\n"},
        {"path": "src/helper.py", "text": "VALUE = -1\n"},
        {"path": directory + "helper.py", "text": "VALUE = 4\n"},
        {"path": test_path, "text": "import unittest\nfrom engine import VALUE\nfrom helper import VALUE as OTHER\nclass Check(unittest.TestCase):\n def test_values(self): self.assertEqual((VALUE, OTHER), (8, 4))\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, [test_path])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("test_kind", ["standalone", "namespace", "package"])
@pytest.mark.parametrize("coverage", [False, True])
@pytest.mark.parametrize("source_package", [False, True])
def test_python_sibling_src_precedes_root_without_shadowing_selected_tests(tmp_path, test_kind, coverage, source_package):
    helper = "helper" if test_kind == "standalone" else ".helper"
    project = [
        {"path": "src/story/engine.py", "text": "VALUE = 9\n"},
        {"path": "story/__init__.py", "text": "raise AssertionError('WRONG_APPLICATION_ROOT')\n"},
        {"path": "story/engine.py", "text": "VALUE = -1\n"},
        {"path": "src/tests/__init__.py", "text": "raise AssertionError('WRONG_TEST_ROOT')\n"},
        {"path": "tests/helper.py", "text": "VALUE = 4\n"},
        {"path": "tests/test_engine.py", "text": f'''import unittest
from {helper} import VALUE as HELPER
from story.engine import VALUE
class Check(unittest.TestCase):
    def test_source(self):
        from story.engine import VALUE as deferred
        self.assertEqual((VALUE, deferred, HELPER), (9, 9, 4))
'''},
    ]
    if source_package:
        project.append({"path": "src/story/__init__.py", "text": ""})
    if test_kind == "package":
        # Initializers may import both application code and selected tests eagerly.
        project.append({"path": "tests/__init__.py", "text":
                        "print('SELECTED_INIT')\nfrom story.engine import VALUE\nassert VALUE == 9\nfrom . import test_engine\n"})
    result = _run_synthetic_python(tmp_path, project, ["tests/test_engine.py"], coverage=coverage)
    assert result.returncode == 0, result.stderr
    assert "Ran 1 test" in result.stderr
    expected_name = "margin_student_test_0.Check" if test_kind == "standalone" else "tests.test_engine.Check"
    assert expected_name in result.stderr
    if test_kind == "package":
        assert result.stdout.count("SELECTED_INIT") == 1
    if coverage:
        assert "src/story/engine.py executed lines: 1" in result.stdout


@pytest.mark.parametrize("coverage", [False, True])
def test_python_selected_namespace_stays_anchored_across_multiple_loads(tmp_path, coverage):
    project = [
        {"path": "src/tests/test_second.py", "text": "raise AssertionError('UNSELECTED_TEST')\n"},
        {"path": "tests/helper.py", "text": "VALUE = 4\n"},
    ]
    paths = ["tests/test_first.py", "tests/test_second.py"]
    for path in paths:
        project.append({"path": path, "text": '''import unittest
from .helper import VALUE
class Check(unittest.TestCase):
    def test_selected(self):
        from .helper import VALUE as deferred
        self.assertEqual((VALUE, deferred), (4, 4))
'''})
    result = _run_synthetic_python(tmp_path, project, paths, coverage=coverage)
    assert result.returncode == 0, result.stderr
    assert "Ran 2 tests" in result.stderr
    assert "tests.test_first.Check" in result.stderr
    assert "tests.test_second.Check" in result.stderr
    assert "UNSELECTED_TEST" not in result.stderr


@pytest.mark.parametrize("test_kind", ["standalone", "namespace", "package"])
def test_python_preferred_namespace_preserves_additional_portions(tmp_path, test_kind):
    helper = "helper" if test_kind == "standalone" else ".helper"
    project = [
        {"path": "src/acme/core.py", "text": "VALUE = 11\n"},
        {"path": "acme/plugin.py", "text": "VALUE = 3\n"},
        {"path": "src/acme/feature/engine.py", "text": "VALUE = 7\n"},
        {"path": "acme/feature/__init__.py", "text": "raise AssertionError('WRONG_NESTED_PACKAGE')\n"},
        {"path": "src/acme/shared/core.py", "text": "VALUE = 5\n"},
        {"path": "acme/shared/plugin.py", "text": "VALUE = 6\n"},
        {"path": "tests/helper.py", "text": "VALUE = 1\n"},
        {"path": "tests/test_split.py", "text": f'''import unittest
from {helper} import VALUE as HELPER
from acme.core import VALUE as CORE
class Check(unittest.TestCase):
    def test_split(self):
        from acme.plugin import VALUE as PLUGIN
        from acme.feature.engine import VALUE as ENGINE
        from acme.shared.core import VALUE as SHARED_CORE
        from acme.shared.plugin import VALUE as SHARED_PLUGIN
        self.assertEqual((CORE, PLUGIN, HELPER, ENGINE, SHARED_CORE, SHARED_PLUGIN), (11, 3, 1, 7, 5, 6))
'''},
    ]
    if test_kind == "package":
        project.append({"path": "tests/__init__.py", "text": ""})
    result = _run_synthetic_python(tmp_path, project, ["tests/test_split.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "Ran 1 test" in result.stderr
    assert "src/acme/core.py executed lines: 1" in result.stdout
    assert "acme/plugin.py executed lines: 1" in result.stdout


@pytest.mark.parametrize("coverage", [False, True])
@pytest.mark.parametrize("helper_package", [False, True])
def test_python_helper_namespace_does_not_replace_regular_source(tmp_path, coverage, helper_package):
    expected = 7 if helper_package else 11
    project = [
        {"path": "tests/story/fixtures.py", "text": "VALUE = 3\n"},
        {"path": "tests/story/engine.py", "text": "from . import VALUE\n"},
        {"path": "src/story/__init__.py", "text": "VALUE = 11\nprint('SOURCE_INITIALIZED')\n"},
        {"path": "src/story/engine.py", "text": "from . import VALUE\n"},
        {"path": "tests/test_story.py", "text": f'''import unittest
from story.engine import VALUE
class Check(unittest.TestCase):
    def test_source(self):
        import story
        from story.engine import VALUE as deferred
        self.assertEqual((VALUE, deferred, story.VALUE), ({expected}, {expected}, {expected}))
'''},
    ]
    if helper_package:
        project.append({"path": "tests/story/__init__.py", "text": "VALUE = 7\nprint('HELPER_INITIALIZED')\n"})
    result = _run_synthetic_python(tmp_path, project, ["tests/test_story.py"], coverage=coverage)
    assert result.returncode == 0, result.stderr
    assert "Ran 1 test" in result.stderr
    assert result.stdout.count("HELPER_INITIALIZED" if helper_package else "SOURCE_INITIALIZED") == 1
    assert ("SOURCE_INITIALIZED" if helper_package else "HELPER_INITIALIZED") not in result.stdout
    if coverage:
        location = "tests/story" if helper_package else "src/story"
        assert location + "/engine.py executed lines: 1" in result.stdout


@pytest.mark.parametrize("coverage", [False, True])
def test_python_preferred_namespace_does_not_hide_standard_library(tmp_path, coverage):
    project = [
        {"path": "src/csv/rows.py", "text": "VALUE = 1\n"},
        {"path": "tests/json/helper.py", "text": "VALUE = 2\n"},
        {"path": "tests/test_stdlib.py", "text": '''import unittest
class Check(unittest.TestCase):
    def test_standard_library(self):
        import csv, json
        self.assertEqual(list(csv.reader(['a,b'])), [['a', 'b']])
        self.assertEqual(json.loads('{"value": 3}'), {'value': 3})
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, ["tests/test_stdlib.py"], coverage=coverage)
    assert result.returncode == 0, result.stderr
    assert "Ran 1 test" in result.stderr


@pytest.mark.parametrize("regular_package", [False, True])
def test_python_real_source_modules_keep_standard_library_name_precedence(tmp_path, regular_package):
    location = "src/csv/__init__.py" if regular_package else "src/csv.py"
    project = [
        {"path": location, "text": "VALUE = 11\n"},
        {"path": "tests/test_stdlib_name.py", "text": '''import unittest
class Check(unittest.TestCase):
    def test_source_module(self):
        import csv
        self.assertEqual(csv.VALUE, 11)
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, ["tests/test_stdlib_name.py"])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("source_package", [False, True])
@pytest.mark.parametrize("depth", ["tests", "tests/nested"])
def test_python_selected_nested_namespaces_preserve_regular_source_children(tmp_path, source_package, depth):
    directory = "acme/" + depth
    project = [
        {"path": "src/" + directory + "/support.py", "text": "VALUE = 11\n"},
        {"path": "src/" + directory + "/__init__.py", "text": "raise AssertionError('SHADOWED_NESTED_INITIALIZER')\n"},
        {"path": "src/" + directory + "/helper.py", "text": "raise AssertionError('WRONG_HELPER')\n"},
        {"path": "src/" + directory + "/test_value.py", "text": "raise AssertionError('UNSELECTED_TEST')\n"},
        {"path": directory + "/helper.py", "text": "VALUE = 4\n"},
        {"path": directory + "/test_value.py", "text": '''import unittest
from .support import VALUE as SUPPORT
from .helper import VALUE as HELPER
class Check(unittest.TestCase):
    def test_shared_children(self):
        from .support import VALUE
        self.assertEqual((SUPPORT, HELPER, VALUE), (11, 4, 11))
'''},
    ]
    if source_package:
        project.append({"path": "src/acme/__init__.py", "text": "raise AssertionError('SHADOWED_TOP_INITIALIZER')\n"})
    result = _run_synthetic_python(tmp_path, project, [directory + "/test_value.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "src/" + directory + "/support.py executed lines: 1" in result.stdout
    assert "Ran 1 test" in result.stderr


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("test_package", [False, True])
def test_python_selected_packages_do_not_share_colliding_import_caches(tmp_path, reverse, test_package):
    project = [
        {"path": "src/tests/__init__.py", "text": ""},
        {"path": "src/tests/test_second.py", "text": "raise AssertionError('UNSELECTED_SECOND')\n"},
        {"path": "checks/helper.py", "text": "VALUE = 1\n"},
        {"path": "tests/helper.py", "text": "VALUE = 2\n"},
        {"path": "checks/test_first.py", "text": '''import unittest
from .helper import VALUE
import tests
class Check(unittest.TestCase):
    def test_first(self): self.assertEqual(VALUE, 1)
'''},
        {"path": "tests/test_second.py", "text": '''import unittest
from .helper import VALUE
class Check(unittest.TestCase):
    def test_second(self): self.assertEqual(VALUE, 2)
'''},
    ]
    if test_package:
        project.extend({"path": root + "/__init__.py", "text": ""} for root in ("checks", "tests"))
    paths = ["checks/test_first.py", "tests/test_second.py"]
    result = _run_synthetic_python(tmp_path, project, paths[::-1] if reverse else paths, coverage=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    assert "checks.test_first.Check" in result.stderr
    assert "tests.test_second.Check" in result.stderr
    assert "UNSELECTED_SECOND" not in result.stderr


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("test_package", [False, True])
def test_python_mixed_import_policies_isolate_deferred_imports(tmp_path, reverse, test_package):
    project = [
        {"path": "src/story/__init__.py", "text": "VALUE = 11\n"},
        {"path": "story/__init__.py", "text": "VALUE = 3\n"},
        {"path": "tests/helper.py", "text": "EXPECTED = 11\n"},
        {"path": "tests/test_named.py", "text": '''import unittest
from .helper import EXPECTED
class Check(unittest.TestCase):
    def test_source(self):
        from story import VALUE
        self.assertEqual(VALUE, EXPECTED)
'''},
        {"path": "test_standalone.py", "text": '''import unittest
class Check(unittest.TestCase):
    def test_local_helper(self):
        from story import VALUE
        self.assertEqual(VALUE, 3)
'''},
    ]
    if test_package:
        project.append({"path": "tests/__init__.py", "text": ""})
    paths = ["tests/test_named.py", "test_standalone.py"]
    result = _run_synthetic_python(tmp_path, project, paths[::-1] if reverse else paths, coverage=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    assert "src/story/__init__.py executed lines: 1" in result.stdout
    assert "\nstory/__init__.py executed lines: 1" in result.stdout


@pytest.mark.parametrize("test_package", [False, True])
@pytest.mark.parametrize("project_package", [False, True])
def test_python_nearest_sibling_src_roots_remain_isolated(tmp_path, test_package, project_package):
    project = [{"path": "src/story/engine.py", "text": "VALUE = -1\n"}]
    paths = []
    for root, value in (("one", 11), ("two", 22)):
        path = root + "/tests/test_engine.py"
        paths.append(path)
        project.extend([
            {"path": root + "/src/story/engine.py", "text": f"VALUE = {value}\n"},
            {"path": path, "text": f'''import unittest
from story.engine import VALUE
class Check(unittest.TestCase):
    def test_value(self):
        from story.engine import VALUE as deferred
        self.assertEqual((VALUE, deferred), ({value}, {value}))
'''},
        ])
        if test_package:
            project.append({"path": root + "/tests/__init__.py", "text": ""})
        if project_package:
            project.append({"path": root + "/__init__.py", "text": ""})
    result = _run_synthetic_python(tmp_path, project, paths, coverage=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ran 1 test") == 2
    for root in ("one", "two"):
        assert root + "/src/story/engine.py executed lines: 1" in result.stdout


def test_python_explicit_src_package_is_not_promoted_to_import_root(tmp_path):
    project = [
        {"path": "src/__init__.py", "text": ""},
        {"path": "src/engine.py", "text": "VALUE = 9\n"},
        {"path": "tests/test_engine.py", "text": '''import unittest
from src.engine import VALUE
class Check(unittest.TestCase):
    def test_package(self):
        self.assertEqual(VALUE, 9)
        with self.assertRaises(ModuleNotFoundError):
            import engine
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, ["tests/test_engine.py"])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path", ["tests/test_story.py", "tests/src/test_story.py"])
def test_python_explicit_src_helper_does_not_hide_outer_source(tmp_path, path):
    project = [
        {"path": "src/story.py", "text": "VALUE = 9\n"},
        {"path": "tests/src/__init__.py", "text": ""},
        {"path": "tests/src/helper.py", "text": "VALUE = 4\n"},
        {"path": path, "text": '''import unittest
from src.helper import VALUE as HELPER
from story import VALUE
class Check(unittest.TestCase):
    def test_both_imports(self): self.assertEqual((VALUE, HELPER), (9, 4))
'''},
    ]
    result = _run_synthetic_python(tmp_path, project, [path], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "Ran 1 test" in result.stderr
    assert "src/story.py executed lines: 1" in result.stdout
    assert "tests/src/helper.py executed lines: 1" in result.stdout


def test_python_namespace_import_error_is_not_retried(tmp_path):
    path = "src/acme/tests/test_value.py"
    project = [{"path": path, "text": "print('SYNTHETIC_IMPORT_ONCE', flush=True)\nfrom ..missing import VALUE\n"}]
    result = _run_synthetic_python(tmp_path, project, [path])
    assert result.returncode != 0
    assert result.stdout.count("SYNTHETIC_IMPORT_ONCE") == 1
    assert "ModuleNotFoundError" in result.stderr


@pytest.mark.parametrize("first_test", [
    "import unittest\nclass Check(unittest.TestCase):\n def test_fails(self): self.fail('synthetic failure')\n",
    "# No test cases in this selected file.\n",
])
def test_python_root_failure_does_not_skip_later_roots(tmp_path, first_test):
    project = [
        {"path": "one/tests/__init__.py", "text": ""},
        {"path": "one/tests/test_first.py", "text": first_test},
        {"path": "two/tests/__init__.py", "text": ""},
        {"path": "two/tests/test_second.py", "text": "import unittest\nclass Check(unittest.TestCase):\n def test_later(self): self.assertTrue(True)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project,
                                   ["one/tests/test_first.py", "two/tests/test_second.py"])
    assert result.returncode != 0
    assert "test_later (tests.test_second.Check.test_later) ... ok" in result.stderr
    assert "Python test root: two" in result.stdout


def test_python_coverage_includes_import_time_source_and_package_initialization(tmp_path):
    project = [
        {"path": "checks/__init__.py", "text": "INITIALIZED = True\n"},
        {"path": "constant.py", "text": "VALUE = sum([2, 3])\n"},
        {"path": "checks/test_constant.py", "text": "import unittest\nfrom constant import VALUE\nclass Check(unittest.TestCase):\n def test_value(self): self.assertEqual(VALUE, 5)\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, ["checks/test_constant.py"], coverage=True)
    assert result.returncode == 0, result.stderr
    assert "constant.py executed lines: 1" in result.stdout
    assert "checks/__init__.py executed lines: 1" in result.stdout
    assert "test_constant.py executed lines:" not in result.stdout


@pytest.mark.parametrize("coverage", [False, True])
def test_python_package_named_trace_does_not_collide_with_coverage_helper(tmp_path, coverage):
    project = [
        {"path": "trace/__init__.py", "text": "VALUE = sum([3, 4])\n"},
        {"path": "trace/test_value.py", "text": "import unittest\nfrom . import VALUE\nclass Check(unittest.TestCase):\n def test_value(self):\n  import trace\n  self.assertEqual((VALUE, trace.VALUE), (7, 7))\n"},
    ]
    result = _run_synthetic_python(tmp_path, project, ["trace/test_value.py"], coverage=coverage)
    assert result.returncode == 0, result.stderr
    assert "trace.test_value.Check" in result.stderr
    if coverage:
        assert "trace/__init__.py executed lines: 1" in result.stdout
        assert "trace/test_value.py executed lines:" not in result.stdout
    else:
        assert "Local Python coverage" not in result.stdout


@pytest.mark.parametrize("separator", ["/", "\\"])
def test_python_coverage_normalizes_native_trace_paths(separator, capsys):
    shell = student_tests._script("python", files(), ["test_add.py"], True)
    code = shell.split("<<'MARGIN_PYTHON'\n", 1)[1].rsplit("MARGIN_PYTHON\n", 1)[0]
    root = "C:/work/project" if separator == "\\" else "/work/project"
    tree = ast.parse(code.replace("/work/project", root))
    coverage = [node for node in tree.body if isinstance(node, ast.If)][-1]
    counts = {(path.replace("/", separator), line): 1 for path, line in [
        (root + "/add.py", 1), (root + "/add.py", 3),
        (root + "/test_add.py", 1), (root + "-outside/other.py", 5),
    ]}
    tracer = SimpleNamespace(runfunc=lambda run: run(), results=lambda: SimpleNamespace(counts=counts))
    namespace = {"os": SimpleNamespace(sep=separator), "EXCLUDED_PATHS": [root + "/test_add.py"],
                 "_coverage_trace": SimpleNamespace(Trace=lambda **kwargs: tracer), "run_selected_tests": lambda: None}
    exec(compile(ast.Module(body=coverage.body, type_ignores=[]), "<synthetic-coverage>", "exec"), namespace)
    output = capsys.readouterr().out
    assert "add.py executed lines: 1, 3" in output
    assert "test_add.py executed lines:" not in output
    assert "other.py" not in output


def test_java_unicode_names_and_project_relative_fixtures():
    import shlex
    project = [{"path": "src/école/ÉquationTest.java", "text": '''
/* package fake; */
@Deprecated
package école /* comment */ . essais;
public class ÉquationTest {}
'''}]
    script = student_tests._script("java", project, [project[0]["path"]], True)
    assert script.startswith("cd /work/project || exit $?\n")
    assert "LANG=C.UTF-8 LC_ALL=C.UTF-8" in script
    assert "-encoding UTF-8" in script
    assert "--select-class " + shlex.quote("école.essais.ÉquationTest") in script
    assert shlex.quote("/work/coverage-classes/école/essais/ÉquationTest.class") in script


@pytest.mark.parametrize("name", ["ÉquationTest", "変数Test", "\u2160Test", "$Check", "\u203fCheck", "A\u0301Test"])
def test_java_identifier_categories(name):
    assert student_tests._java_identifier(name)


@pytest.mark.parametrize("name", ["9Test", "a-b", "x/y", "x;exit", "\u0301Test"])
def test_java_invalid_identifiers(name):
    assert not student_tests._java_identifier(name)


def test_java_escaped_package_and_literal_comments_do_not_confuse_discovery():
    source = r'''/* package wrong; */ @Mark("package fake; \" quote")
    p\u0061ckage \u00e9cole.essais;
    class Test { String x = "package other;"; }
    '''
    assert student_tests._java_package(source) == "école.essais"
    assert student_tests._java_package('class Test { String x = "package other;"; }') == ""
    assert student_tests._java_unicode(r"\\u0061") == r"\\u0061"
    assert student_tests._java_unicode(r"\uD835\uDC9CTest") == "𝒜Test"
