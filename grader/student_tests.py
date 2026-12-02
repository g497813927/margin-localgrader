"""Explicit student tests, executed only through the existing offline sandbox."""
import ast
from pathlib import PurePosixPath
import keyword
import re
import shlex
import sys
import unicodedata

from . import autograde
from .code_projects import normalize_path, validate_project_files


def _java_ignorable(char):
    code = ord(char)
    return code <= 8 or 14 <= code <= 27 or 127 <= code <= 159 or unicodedata.category(char) == "Cf"


def _java_start(char):
    return unicodedata.category(char) in {"Lu", "Ll", "Lt", "Lm", "Lo", "Nl", "Sc", "Pc"}


def _java_part(char):
    return _java_start(char) or unicodedata.category(char) in {"Nd", "Mc", "Mn"} or _java_ignorable(char)


def _java_identifier(value):
    return bool(value) and _java_start(value[0]) and all(_java_part(char) for char in value[1:])


def _java_name(value):
    # Java treats identifier-ignorable characters as absent when comparing names.
    return "".join(char for char in value if not _java_ignorable(char))


def _java_unicode(text):
    """Apply Java's eligible-backslash rule before scanning comments or tokens."""
    output, index, backslashes, escaped = [], 0, 0, False
    while index < len(text):
        char = text[index]
        translated = False
        if char == "\\" and (escaped or backslashes % 2 == 0) and text[index + 1:index + 2] == "u":
            end = index + 1
            while end < len(text) and text[end] == "u":
                end += 1
            digits = text[end:end + 4]
            if not re.fullmatch(r"[0-9a-fA-F]{4}", digits):
                raise autograde.AutogradeError("A Java source contains an invalid Unicode escape.")
            char, index, translated = chr(int(digits, 16)), end + 4, True
        else:
            index += 1
        output.append(char)
        backslashes = backslashes + 1 if char == "\\" else 0
        escaped = translated
    # Java escapes encode UTF-16 units, including paired supplementary characters.
    return "".join(output).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")


def _java_tokens(text):
    text, index = _java_unicode(text), 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif text.startswith("//", index):
            end = re.compile(r"[\r\n]").search(text, index + 2)
            index = end.start() if end else len(text)
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = end + 2 if end >= 0 else len(text)
        elif char in "\"'":
            delimiter = '"""' if text.startswith('"""', index) else char
            index += len(delimiter)
            while index < len(text):
                if text[index] == "\\":
                    index += 2
                elif text.startswith(delimiter, index):
                    index += len(delimiter)
                    break
                else:
                    index += 1
        elif _java_start(char):
            end = index + 1
            while end < len(text) and _java_part(text[end]):
                end += 1
            yield _java_name(text[index:end])
            index = end
        else:
            yield char
            index += 1


def _java_package(text):
    tokens = iter(_java_tokens(text))
    for token in tokens:
        if token != "package":
            continue
        parts = []
        while True:
            name = next(tokens, "")
            if not _java_identifier(name):
                raise autograde.AutogradeError("A Java source contains an invalid package declaration.")
            parts.append(name)
            separator = next(tokens, "")
            if separator == ";":
                return ".".join(parts)
            if separator != ".":
                raise autograde.AutogradeError("A Java source contains an invalid package declaration.")
    return ""


def _python_uses_own_namespace(text, module, known, base, directory):
    top = module.split(".", 1)[0]
    # A matching directory name alone is not evidence of a namespace import.
    # Preserve ordinary standalone imports of local modules and stdlib names.
    if top in sys.stdlib_module_names or any(str(path) in known for path in (
        base / (top + ".py"), directory / (top + ".py"), directory / top / "__init__.py",
    )):
        return False
    local_prefix = str(directory / top) + "/"
    if any(path.startswith(local_prefix) and path.endswith(".py") for path in known):
        return False  # A sibling namespace also belongs to standalone imports.
    try:
        for node in ast.walk(ast.parse(text)):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or "", *((node.module or "") + "." + alias.name for alias in node.names)]
                     if isinstance(node, ast.ImportFrom) and not node.level else [])
            for name in names:
                # Nested namespace tests can use exports of their regular
                # ancestor without naming a child module in the import.
                if name == top and str(base / top / "__init__.py") in known:
                    return True
                if not name.startswith(top + "."):
                    continue
                target = base.joinpath(*name.split("."))
                prefix = str(target) + "/"
                if str(target) + ".py" in known or any(path.startswith(prefix) and path.endswith(".py") for path in known):
                    return True
    except (SyntaxError, ValueError, RecursionError):
        pass
    return False


def _python_import_context(path, known, text, *, promote_absolute=True):
    """Infer conventional roots without executing or retrying submitted imports."""
    file = PurePosixPath(path)

    def namespace(base):
        parts = file.relative_to(base).with_suffix("").parts
        initializer = parts[-1] == "__init__"
        if initializer:
            parts = parts[:-1]
        if parts and (initializer or len(parts) > 1) and all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
            return str(base), str(base), ".".join(parts)
        return None

    # A src directory is an import base, unless it is itself an explicit package.
    source = next((parent for parent in file.parents
                   if parent.name == "src" and str(parent / "__init__.py") not in known), None)
    parent = file.parent
    while parent != PurePosixPath(".") and str(parent / "__init__.py") in known:
        parent = parent.parent
    if source is not None and any(str(ancestor / "__init__.py") in known for ancestor in file.parents):
        context = namespace(source)
        if context is not None:
            return context
    if parent != file.parent:
        return str(parent), None, None  # Preserve the traditional package loader.
    base = source or PurePosixPath(".")
    try:
        relative = any(isinstance(node, ast.ImportFrom) and node.level > 0 for node in ast.walk(ast.parse(text)))
    except (SyntaxError, ValueError, RecursionError):
        relative = False  # The real loader will report invalid Python normally.
    context = namespace(base)
    if context is not None and (relative or promote_absolute and _python_uses_own_namespace(text, context[2], known, base, file.parent)):
        return context
    # A plain standalone file keeps its directory first for sibling imports.
    return str(file.parent), str(base), None


def _python_sibling_source(path, known):
    """Find the nearest conventional src tree using only uploaded filenames."""
    file = PurePosixPath(path)
    for parent in file.parents:
        source = parent / "src"
        # An explicit package named src must retain qualified imports, but it
        # need not hide an outer conventional application source tree.
        if str(source / "__init__.py") in known:
            continue
        # Tests already inside src use the existing namespace/package context.
        if source in file.parents:
            return None
        prefix = str(source) + "/"
        if any(name.startswith(prefix) and name.endswith(".py") for name in known):
            return str(source)
    return None


def _script(runtime_id, files, paths, coverage):
    quote = shlex.quote
    root = "/work/project/"
    selected = " ".join(quote(root + path) for path in paths)
    if runtime_id == "python":
        # Distinct source roots may contain identically named packages. Keep
        # their module caches isolated, including imports deferred until a test.
        known = {file["path"]: file["text"] for file in files}
        groups, contexts, sources, helpers = {}, {}, {}, {}
        for path in paths:
            parent, base, module = _python_import_context(path, known, known[path])
            source = _python_sibling_source(path, known)
            # Keep both source trees and import policies isolated: a standalone
            # test's local helpers may intentionally override the source tree.
            local_helpers_first = source is not None and base is not None and module is None
            helper = None
            if module is not None:
                _old_parent, old_base, old_module = _python_import_context(path, known, known[path], promote_absolute=False)
                # Only newly promoted standalone tests retain bare helpers.
                # Existing named imports must keep their original source root.
                if old_base is not None and old_module is None:
                    helper = str(PurePosixPath(path).parent)
            anchor = None
            if source is not None and (module is not None or base is None):
                # One selected package must not cache a source-side namesake
                # of another selected package before its own anchor is loaded.
                anchor = module.split(".", 1)[0] if module is not None else PurePosixPath(path).relative_to(parent).parts[0]
            groups.setdefault((parent, source, local_helpers_first, anchor, helper), []).append(root + path)
            if helper is not None:
                helpers[root + path] = root + helper
            if base is not None:
                contexts[root + path] = (root.rstrip("/") if base == "." else root + base, module)
            if source is not None:
                sources[root + path] = root + source
        worker = '''import importlib, importlib.machinery, importlib.util, os, sys, unittest
if COVERAGE:
    import trace as _coverage_trace
    # Keep the helper privately without reserving a student's package name.
    sys.modules.pop("trace", None)
sys.path.insert(0, "/work/project")

class PriorityRoots:
    roots = ()

    def __init__(self):
        self.namespaces = set()
        self.selected_namespaces = set()

    def find_spec(self, fullname, path=None, target=None):
        selected = False
        if path is not None:
            # Continue the policy only inside namespaces this finder created.
            # Ordinary packages keep their own paths.
            parent = fullname.rpartition(".")[0]
            if parent not in self.namespaces:
                return None
            selected = parent in self.selected_namespaces
            roots = tuple(path)
            search = roots
            root_groups = ((root,) for root in roots)
        else:
            # Standard path resolution lets real modules/packages override the
            # stdlib, but does not let an incidental namespace directory do so.
            if fullname in sys.stdlib_module_names:
                return None
            roots = self.roots
            search = (*roots, *sys.path)
            # Resolve helper/source roots together so incidental helper
            # namespaces cannot hide a real source package. Later project-root
            # packages must still not replace a preferred source namespace.
            root_groups = (roots,)
        # Nested namespaces keep selected locations first, including when a
        # source-side regular package contributes additional children.
        for group in root_groups:
            spec = importlib.machinery.PathFinder.find_spec(fullname, group)
            if spec is not None:
                if spec.submodule_search_locations is not None:
                    locations = list(spec.submodule_search_locations)
                    if spec.loader is None:
                        self.namespaces.add(fullname)
                        if selected:
                            self.selected_namespaces.add(fullname)
                        # Keep split namespace portions, but never let a later
                        # regular package replace the preferred namespace. A
                        # selected test namespace also exposes source children
                        # without executing the shadowed package initializer.
                        for other in dict.fromkeys(search):
                            portion = importlib.machinery.PathFinder.find_spec(fullname, [other])
                            if (portion is not None and portion.submodule_search_locations is not None
                                    and (portion.loader is None or selected)):
                                for location in portion.submodule_search_locations or ():
                                    if location not in locations:
                                        locations.append(location)
                    spec.submodule_search_locations = locations
                return spec
        return None

priority_roots = PriorityRoots()
sys.meta_path.insert(sys.meta_path.index(importlib.machinery.PathFinder), priority_roots)

def import_selected(name, parent, source, helper=None):
    sys.path.insert(0, parent)
    if source is not None:
        sys.path.insert(0, source)
    if helper is not None:
        # Initializers can eagerly import the selected test; establish the
        # same helper policy before running any of that package's code.
        sys.path.insert(0, helper)
        if source is not None:
            priority_roots.roots = (helper, source)
    if source is not None:
        # Pin the selected test package to its own root, even if src contains
        # a package with the same name. Its initializer still imports from src.
        top = name.split(".", 1)[0]
        if top not in sys.modules:
            spec = importlib.machinery.PathFinder.find_spec(top, [parent])
            if spec is None:
                raise ModuleNotFoundError(top)
            if spec.submodule_search_locations is not None:
                locations = list(spec.submodule_search_locations)
                if spec.loader is None:
                    portion = importlib.machinery.PathFinder.find_spec(top, [source])
                    # The selected namespace owns its identity and helpers.
                    # Also expose source-only children of a regular package,
                    # without executing that shadowed package's initializer.
                    if portion is not None and portion.submodule_search_locations is not None:
                        locations.extend(location for location in portion.submodule_search_locations or () if location not in locations)
                    priority_roots.namespaces.add(top)
                    priority_roots.selected_namespaces.add(top)
                spec.submodule_search_locations = locations
            module = importlib.util.module_from_spec(spec)
            sys.modules[top] = module
            try:
                if spec.loader is not None:
                    spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(top, None)
                raise
    return importlib.import_module(name)

def load_selected(path, index):
    source = SOURCE_ROOTS.get(path)
    priority_roots.roots = (source,) if source is not None else ()
    context = IMPORT_CONTEXTS.get(path)
    if context is not None:
        sys.path.insert(0, context[0])
        if context[1] is not None:
            return import_selected(context[1], context[0], source, HELPER_ROOTS.get(path))
    directory = os.path.dirname(path)
    name = os.path.splitext(os.path.basename(path))[0]
    parts = [] if name == "__init__" else [name]
    parent = directory
    while os.path.isfile(os.path.join(parent, "__init__.py")):
        parts.insert(0, os.path.basename(parent))
        parent = os.path.dirname(parent)
    if parent != directory:
        # Normal import initializes parent packages and preserves identities if a
        # package initializer already imported this selected test module.
        return import_selected(".".join(parts), parent, source)
    if source is not None:
        sys.path.insert(0, source)
        priority_roots.roots = (directory, source)
    sys.path.insert(0, directory)
    name = "margin_student_test_" + str(index)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def run_selected_tests():
    suite = unittest.TestSuite()
    for index, path in enumerate(PATHS):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(load_selected(path, index)))
    if not suite.countTestCases():
        raise SystemExit("No unittest test cases found in the selected files.")
    return unittest.TextTestRunner(verbosity=2).run(suite)

if COVERAGE:
    tracer = _coverage_trace.Trace(count=True, trace=False)
    result = tracer.runfunc(run_selected_tests)
    counts = {(path.replace(os.sep, "/"), line) for path, line in tracer.results().counts}
    tested = {path for path, line in counts if path.startswith("/work/project/") and path not in EXCLUDED_PATHS}
    print("Local Python coverage: executed source lines (not branch coverage)")
    for path in sorted(tested):
        lines = sorted(line for filename, line in counts if filename == path)
        print(path.removeprefix("/work/project/"), "executed lines:", ", ".join(map(str, lines)))
else:
    result = run_selected_tests()
raise SystemExit(0 if result.wasSuccessful() else 1)
'''
        all_paths = [root + path for path in paths]
        header = ("COVERAGE = " + repr(coverage) + "\nIMPORT_CONTEXTS = " + repr(contexts)
                  + "\nSOURCE_ROOTS = " + repr(sources) + "\nHELPER_ROOTS = " + repr(helpers) + "\n")
        if len(groups) == 1:
            code = "PATHS = " + repr(all_paths) + "\nEXCLUDED_PATHS = PATHS\n" + header + worker
        else:
            child = "import json, sys\nPATHS = json.loads(sys.argv[1])\nEXCLUDED_PATHS = json.loads(sys.argv[2])\n" + header + worker
            labelled_groups = [(parent, paths) for (parent, _source, _local_helpers, _anchor, _helper), paths in groups.items()]
            code = "import json, subprocess, sys\nGROUPS = " + repr(labelled_groups) + "\n"
            code += "EXCLUDED_PATHS = " + repr(all_paths) + "\nWORKER = " + repr(child) + "\n"
            code += '''failed = False
for label, paths in GROUPS:
    print("Python test root:", label, flush=True)
    result = subprocess.run([sys.executable, "-I", "-c", WORKER, json.dumps(paths), json.dumps(EXCLUDED_PATHS)])
    if result.returncode != 0:
        failed = True
raise SystemExit(1 if failed else 0)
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
            package = _java_package(text)
            stem = PurePosixPath(path).stem
            if not _java_identifier(stem):
                raise autograde.AutogradeError("JUnit test filenames must match a valid Java class name.")
            classes.append((package + "." if package else "") + _java_name(stem))
        selectors = " ".join("--select-class " + quote(name) for name in classes)
        agent = " -javaagent:/opt/margin/jacocoagent.jar=destfile=/work/coverage.exec" if coverage else ""
        script = "cd /work/project || exit $?\nexport LANG=C.UTF-8 LC_ALL=C.UTF-8\nmkdir -p /work/classes\njavac -J-Xmx256m -proc:none -g -encoding UTF-8 -cp /opt/margin/junit.jar -d /work/classes " + sources + " || exit $?\n"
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


def run_student_tests(runtime_id, project_files, test_paths, timeout_seconds=15, collect_coverage=False,
                      java_runner="junit", build_root="."):
    if java_runner != "junit":
        from .java_builds import run_java_build
        return run_java_build(runtime_id, project_files, test_paths, timeout_seconds,
                              collect_coverage, java_runner, build_root)
    if build_root != ".":
        raise autograde.AutogradeError("Build roots apply only to Maven and Gradle.")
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
        raise autograde.AutogradeError("Select distinct test files included in this project for the chosen runtime, using lowercase filename extensions.")
    if collect_coverage and runtime_id in {"c", "cpp"}:
        raise autograde.AutogradeError("For C/C++, generate coverage in your shell harness and import its LCOV report separately.")
    runtime = autograde._BY_ID[runtime_id]
    source = next((file for file in files if (file["path"] if runtime_id == "java" else file["path"].lower()).endswith(runtime.extensions) and file["text"].strip()), None)
    if source is None:
        raise autograde.AutogradeError("The project needs a nonblank source file for this runtime.")
    script = _script(runtime_id, files, paths, collect_coverage)
    result = autograde._run(runtime_id, source["path"], source["text"], script, timeout_seconds, files,
                           student_script=script, student_image="margin-student-java:1" if runtime_id == "java" else None)
    result["test_origin"] = "student"
    result["message"] = result["message"].replace("instructor test", "student test")
    result["coverage_note"] = ("Coverage output is shown below. It describes execution, not test quality or correctness; student code can affect these results." if collect_coverage else "Coverage was not requested.")
    return result
