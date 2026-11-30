"""Explicit student tests, executed only through the existing offline sandbox."""
from pathlib import PurePosixPath
import re
import shlex

from . import autograde
from .code_projects import normalize_path, validate_project_files


def _script(runtime_id, files, paths, coverage):
    quote = shlex.quote
    root = "/work/project/"
    selected = " ".join(quote(root + path) for path in paths)
    if runtime_id == "python":
        code = "PATHS = " + repr([root + path for path in paths]) + "\nCOVERAGE = " + repr(coverage) + "\n" + '''import importlib.util, os, sys, unittest, trace
sys.path.insert(0, "/work/project")
suite = unittest.TestSuite()
for index, path in enumerate(PATHS):
    sys.path.insert(0, os.path.dirname(path))
    name = "margin_student_test_" + str(index)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
if not suite.countTestCases():
    raise SystemExit("No unittest test cases found in the selected files.")
runner = unittest.TextTestRunner(verbosity=2)
if COVERAGE:
    tracer = trace.Trace(count=True, trace=False)
    result = tracer.runfunc(runner.run, suite)
    counts = tracer.results().counts
    tested = {path for path, line in counts if path.startswith("/work/project/") and path not in PATHS}
    print("Local Python coverage: executed source lines (not branch coverage)")
    for path in sorted(tested):
        lines = sorted(line for filename, line in counts if filename == path)
        print(path.removeprefix("/work/project/"), "executed lines:", ", ".join(map(str, lines)))
else:
    result = runner.run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
'''
        return "cd /work/project\nexec python3 -I - <<'MARGIN_PYTHON'\n" + code + "MARGIN_PYTHON\n"
    if runtime_id == "node":
        flags = (" --experimental-test-coverage " + " ".join("--test-coverage-exclude=" + quote(root + path) for path in paths)) if coverage else ""
        return "cd /work/project\nexec node --test" + flags + " " + selected + "\n"
    if runtime_id == "java":
        sources = " ".join(quote(root + file["path"]) for file in files if file["path"].endswith(".java"))
        classes = []
        for path in paths:
            text = next(file["text"] for file in files if file["path"] == path)
            package = re.search(r"(?m)^\s*package\s+([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*;", text)
            stem = PurePosixPath(path).stem
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", stem):
                raise autograde.AutogradeError("JUnit test filenames must match a valid Java class name.")
            classes.append((package[1] + "." if package else "") + stem)
        selectors = " ".join("--select-class " + quote(name) for name in classes)
        agent = " -javaagent:/opt/margin/jacocoagent.jar=destfile=/work/coverage.exec" if coverage else ""
        script = "mkdir -p /work/classes\njavac -J-Xmx256m -proc:none -g -cp /opt/margin/junit.jar -d /work/classes " + sources + " || exit $?\n"
        script += "java -Xmx256m -XX:ActiveProcessorCount=1" + agent + " -jar /opt/margin/junit.jar execute --disable-ansi-colors --fail-if-no-tests --class-path /work/classes " + selectors + "\nresult=$?\n"
        if coverage:
            script += "cp -R /work/classes /work/coverage-classes\n"
            for name in classes:
                compiled = "/work/coverage-classes/" + name.replace(".", "/")
                script += "rm -f " + quote(compiled + ".class") + " " + quote(compiled + "$") + "*.class\n"
            script += "java -Xmx128m -jar /opt/margin/jacococli.jar report /work/coverage.exec --classfiles /work/coverage-classes --csv /work/coverage.csv >/dev/null && { printf '\\nLocal JaCoCo coverage CSV (selected test classes excluded; other test helpers may remain):\\n'; cat /work/coverage.csv; }\n"

        return script + 'exit "$result"\n'
    # C/C++ harness scripts can compile precisely the translation units they need.
    return "cd /work/project\nset -e\n" + "\n".join("/bin/sh " + quote(root + path) for path in paths) + "\n"


def run_student_tests(runtime_id, project_files, test_paths, timeout_seconds=15, collect_coverage=False):
    files = validate_project_files(project_files)
    if runtime_id not in autograde._BY_ID:
        raise autograde.AutogradeError("Choose a supported student-test runtime.")
    if type(collect_coverage) is not bool:
        raise autograde.AutogradeError("Coverage must be enabled or disabled explicitly.")
    if not isinstance(test_paths, list) or not 1 <= len(test_paths) <= 100:
        raise autograde.AutogradeError("Select between one and 100 student test files.")
    paths = [normalize_path(path) for path in test_paths]
    allowed = {"python": (".py",), "node": (".js", ".mjs", ".cjs"), "java": (".java",), "c": (".sh",), "cpp": (".sh",)}[runtime_id]
    known = {file["path"] for file in files}
    if len(set(paths)) != len(paths) or any(path not in known or not path.endswith(allowed) for path in paths):
        raise autograde.AutogradeError("Select distinct test files included in this project for the chosen runtime.")
    if collect_coverage and runtime_id in {"c", "cpp"}:
        raise autograde.AutogradeError("For C/C++, generate coverage in your shell harness and import its LCOV report separately.")
    runtime = autograde._BY_ID[runtime_id]
    source = next((file for file in files if file["path"].endswith(runtime.extensions) and file["text"].strip()), None)
    if source is None:
        raise autograde.AutogradeError("The project needs a nonblank source file for this runtime.")
    script = _script(runtime_id, files, paths, collect_coverage)
    result = autograde._run(runtime_id, source["path"], source["text"], script, timeout_seconds, files,
                           student_script=script, student_image="margin-student-java:1" if runtime_id == "java" else None)
    result["test_origin"] = "student"
    result["message"] = result["message"].replace("instructor test", "student test")
    result["coverage_note"] = ("Coverage output is shown below. It describes execution, not test quality or correctness; student code can affect these results." if collect_coverage else "Coverage was not requested.")
    return result
