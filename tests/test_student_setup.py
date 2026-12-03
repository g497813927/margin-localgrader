"""Consent-gated tool setup and bounded build summaries use no student fixtures."""
import importlib.util
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("setup_student_tests", ROOT / "scripts/setup_student_tests.py")
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


@pytest.mark.parametrize("args", [[], ["--yes"], ["--runtime", "all", "--yes"]])
def test_no_download_flag_cannot_contact_docker(monkeypatch, args):
    monkeypatch.setattr(setup.autograde, "_base", lambda *_: pytest.fail("Unexpected Docker contact"))
    with pytest.raises(SystemExit) as error:
        setup.main(args)
    assert error.value.code == 2


def test_declined_setup_never_contacts_docker(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    monkeypatch.setattr(setup.autograde, "_base", lambda *_: pytest.fail("Unexpected Docker contact"))
    assert setup.main(["--download", "--runtime", "all"]) == 1


@pytest.mark.parametrize("runtime, expected", [(None, ["java"]), ("maven", ["maven"]),
                                               ("gradle", ["gradle"]), ("all", ["java", "maven", "gradle"])])
def test_setup_only_builds_selected_bundled_manifests(monkeypatch, runtime, expected):
    calls = []
    monkeypatch.setattr(setup.autograde, "_base", lambda directory: ["docker", "--config", directory, "--host", "unix:///local.sock"])
    monkeypatch.setattr(setup.autograde, "_engine", lambda *_: None)
    monkeypatch.setattr(setup.autograde, "_environment", lambda: {"DO_NOT_TRACK": "1"})
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    arguments = ["--download", "--yes"] + ([] if runtime is None else ["--runtime", runtime])
    assert setup.main(arguments) == 0
    assert len(calls) == len(expected)
    for key, (command, kwargs) in zip(expected, calls):
        tag, context, dockerfile = setup.IMAGES[key]
        assert command[3:5] == ["--host", "unix:///local.sock"]
        suffix = ["build", "--pull=false", "--tag", tag]
        if dockerfile:
            suffix += ["--file", str(dockerfile)]
            assert dockerfile.is_relative_to(ROOT / "runtimes")
        assert command[5:] == [*suffix, str(context)]
        assert context.is_relative_to(ROOT / "runtimes")
        assert kwargs == {"env": {"DO_NOT_TRACK": "1"}, "check": True}
        assert not Path(command[2]).exists()


def test_setup_stops_on_failed_build(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.autograde, "_base", lambda *_: ["docker"])
    monkeypatch.setattr(setup.autograde, "_engine", lambda *_: None)
    def failed(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(setup.subprocess, "run", failed)
    assert setup.main(["--download", "--yes", "--runtime", "all"]) == 1
    assert len(calls) == 1


@pytest.fixture(scope="module")
def report_program(tmp_path_factory):
    """Compile only the trusted reporting helper; tests below supply authored XML."""
    javac, java = shutil.which("javac"), shutil.which("java")
    if not javac or not java:
        pytest.skip("A local JDK is needed to verify the bundled Java report helper")
    output = tmp_path_factory.mktemp("build-report-classes")
    result = subprocess.run([javac, "--release", "17", "-encoding", "UTF-8", "-d", str(output),
                             str(ROOT / "runtimes/student-build-tools/BuildReport.java")],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return [java, "-Xmx128m", "-cp", str(output), "BuildReport"]


def write_report(root, runner="maven", xml=None, module=""):
    directory = "target/surefire-reports" if runner == "maven" else "build/test-results/test"
    report = root / module / directory / "TEST-Synthetic.xml"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(xml or '<testsuite tests="1" failures="0" errors="0" skipped="0"><testcase name="synthetic"/></testsuite>', encoding="utf-8")
    return report


def run_report(program, root, runner="maven", coverage=False):
    return subprocess.run([*program, runner, str(root), str(coverage).lower()],
                          capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("runner", ["maven", "gradle"])
def test_helper_reports_multimodule_suites_without_mutating_inputs(report_program, tmp_path, runner):
    first = write_report(tmp_path, runner, module="one")
    second = write_report(tmp_path, runner, module="two")
    before = [first.read_bytes(), second.read_bytes()]
    result = run_report(report_program, tmp_path, runner)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 total, 2 passed" in result.stdout
    assert "grading scores are unchanged" in result.stdout
    assert [first.read_bytes(), second.read_bytes()] == before


@pytest.mark.parametrize("xml, exit_code", [
    ('<testsuite tests="0"/>', 2),
    ('<testsuite tests="1" skipped="1"><testcase><skipped/></testcase></testsuite>', 2),
    ('<testsuite tests="1" failures="1"><testcase><failure/></testcase></testsuite>', 1),
    ('<testsuite tests="1" errors="1"><testcase><error/></testcase></testsuite>', 1),
    ('<testsuite tests="3"><testcase/></testsuite>', 2),
    ('<testsuite tests="-1"><testcase/></testsuite>', 2),
    ('<testsuite><testcase>', 2),
    ('<arbitrary><testcase/></arbitrary>', 2),
])
def test_helper_rejects_missing_invalid_and_failed_tests(report_program, tmp_path, xml, exit_code):
    write_report(tmp_path, xml=xml)
    result = run_report(report_program, tmp_path)
    assert result.returncode == exit_code
    assert result.stderr == ""


def test_helper_never_resolves_external_entities(report_program, tmp_path):
    secret = tmp_path / "not-a-report.txt"
    secret.write_text("PRIVATE_FIXTURE_CONTENT", encoding="utf-8")
    write_report(tmp_path, xml=f'<!DOCTYPE testsuite [<!ENTITY leak SYSTEM "{secret.as_uri()}">]><testsuite><testcase name="&leak;"/></testsuite>')
    result = run_report(report_program, tmp_path)
    assert result.returncode == 2
    assert "PRIVATE_FIXTURE_CONTENT" not in result.stdout + result.stderr
    assert str(secret) not in result.stdout + result.stderr


@pytest.mark.parametrize("runner, location", [
    ("maven", "target/site/jacoco/jacoco.xml"),
    ("gradle", "build/reports/jacoco/test/jacocoTestReport.xml"),
])
def test_helper_summarizes_only_jacoco_root_counters(report_program, tmp_path, runner, location):
    write_report(tmp_path, runner)
    report = tmp_path / location
    report.parent.mkdir(parents=True)
    report.write_text('<?xml version="1.0" encoding="UTF-8"?>'
                      '<!DOCTYPE report PUBLIC "-//JACOCO//DTD Report 1.1//EN" "report.dtd">'
                      '<report name="synthetic"><package name="x"><counter type="LINE" covered="99" missed="0"/></package>'
                      '<counter type="LINE" covered="3" missed="1"/><counter type="BRANCH" covered="1" missed="1"/></report>', encoding="utf-8")
    result = run_report(report_program, tmp_path, runner, coverage=True)
    assert result.returncode == 0, result.stdout
    assert "Line coverage: 3/4 (75.00%)" in result.stdout
    assert "Branch coverage: 1/2 (50.00%)" in result.stdout


@pytest.mark.parametrize("runner", ["maven", "gradle"])
@pytest.mark.parametrize("failed", [False, True])
def test_missing_coverage_preserves_test_counts_and_failures(report_program, tmp_path, runner, failed):
    cases = '<testcase name="working"/>' + ('<testcase name="broken"><failure/></testcase>' if failed else '')
    report = write_report(tmp_path, runner, xml=f'<testsuite>{cases}</testsuite>')
    before = report.read_bytes()
    result = run_report(report_program, tmp_path, runner, coverage=True)
    assert result.returncode == (1 if failed else 2)
    assert ("2 total, 1 passed, 1 failed" if failed else "1 total, 1 passed, 0 failed") in result.stdout
    assert "Coverage summary unavailable: Requested coverage report is unavailable" in result.stdout
    assert "Student-test summary unavailable" not in result.stdout
    assert "grading scores are unchanged" in result.stdout
    assert "0.00%" not in result.stdout
    assert report.read_bytes() == before


@pytest.mark.parametrize("xml", [
    '<report><counter type="LINE" covered="-1" missed="0"/></report>',
    '<report>PRIVATE_MALFORMED_CONTENT',
])
def test_malformed_coverage_preserves_failed_test_summary(report_program, tmp_path, xml):
    write_report(tmp_path, "gradle", xml='<testsuite><testcase><failure/></testcase></testsuite>')
    path = tmp_path / "build/reports/jacoco/test/jacocoTestReport.xml"
    path.parent.mkdir(parents=True)
    path.write_text(xml, encoding="utf-8")
    result = run_report(report_program, tmp_path, "gradle", coverage=True)
    assert result.returncode == 1
    assert "1 total, 0 passed, 1 failed" in result.stdout
    assert "Coverage summary unavailable:" in result.stdout
    assert "PRIVATE_MALFORMED_CONTENT" not in result.stdout + result.stderr
    assert result.stderr == ""


def test_partial_module_coverage_counters_are_not_summed_as_complete(report_program, tmp_path):
    for module, counters in [("one", '<counter type="LINE" covered="3" missed="1"/>'),
                             ("two", '<counter type="BRANCH" covered="1" missed="1"/>')]:
        write_report(tmp_path, module=module)
        path = tmp_path / module / "target/site/jacoco/jacoco.xml"
        path.parent.mkdir(parents=True)
        path.write_text(f'<report>{counters}</report>', encoding="utf-8")
    result = run_report(report_program, tmp_path, coverage=True)
    assert result.returncode == 2
    assert "Coverage counters are unavailable across all modules" in result.stdout


def test_helper_rejects_oversize_reports(report_program, tmp_path):
    write_report(tmp_path, xml='<testsuite>' + (' ' * (1024 * 1024)) + '</testsuite>')
    result = run_report(report_program, tmp_path)
    assert result.returncode == 2
    assert "size limit" in result.stdout


def test_helper_does_not_follow_report_symlinks(report_program, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    original = write_report(outside)
    target = tmp_path / "project"
    reports = target / "target/surefire-reports"
    reports.mkdir(parents=True)
    try:
        (reports / "TEST-Link.xml").symlink_to(original)
    except OSError:
        pytest.skip("Symlinks are unavailable on this platform")
    result = run_report(report_program, target)
    assert result.returncode == 2
    assert "No test cases" in result.stdout


def test_missing_module_coverage_is_not_presented_as_a_complete_total(report_program, tmp_path):
    write_report(tmp_path, module="one")
    write_report(tmp_path, module="two")
    path = tmp_path / "one/target/site/jacoco/jacoco.xml"
    path.parent.mkdir(parents=True)
    path.write_text('<report><counter type="LINE" covered="1" missed="0"/></report>', encoding="utf-8")
    result = run_report(report_program, tmp_path, coverage=True)
    assert result.returncode == 2
    assert "unavailable for one or more tested modules" in result.stdout
    assert "100.00%" not in result.stdout


@pytest.mark.parametrize("xml", [
    '<!DOCTYPE report SYSTEM "file:///should-never-be-read"><report/>',
    '<!DOCTYPE report PUBLIC "-//JACOCO//DTD Report 1.1//EN" "report.dtd" [<!ENTITY x "text">]><report/>',
    '<report><counter type="LINE" covered="-1" missed="0"/></report>',
    '<report><counter type="LINE" covered="1" missed="0"/><counter type="LINE" covered="2" missed="0"/></report>',
])
def test_helper_rejects_unsafe_or_ambiguous_coverage(report_program, tmp_path, xml):
    write_report(tmp_path)
    path = tmp_path / "target/site/jacoco/jacoco.xml"
    path.parent.mkdir(parents=True)
    path.write_text(xml, encoding="utf-8")
    result = run_report(report_program, tmp_path, coverage=True)
    assert result.returncode == 2
    assert result.stderr == ""
    assert "should-never-be-read" not in result.stdout


def test_shared_context_excludes_unrelated_runtime_files():
    # Exact-file exceptions keep personal settings and arbitrary added files out
    # of otherwise trusted runtime folders in the shared Docker build context.
    rules = [line.strip() for line in (ROOT / "runtimes/.dockerignore").read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    assert rules[0] == "**"
    allowed = set()
    for rule in rules[1:]:
        assert rule.startswith("!")
        relative = rule[1:]
        assert not any(char in relative for char in "*?[]\\")
        assert "/" in relative and not relative.startswith("/")
        assert ".." not in Path(relative).parts
        assert (ROOT / "runtimes" / relative).is_file()
        allowed.add(relative)
    for unrelated in ["student-maven/settings.xml", "student-maven/student-submission.java",
                      "student-gradle/gradle.properties.private", "student-gradle/kotlin-seed/student.zip",
                      "student-build-tools/seed-src/secret.txt", "lint-node/package.json",
                      "student-java/Dockerfile", "private.env"]:
        assert unrelated not in allowed
    assert {"student-build-tools/BuildReport.java", "student-maven/pom.xml",
            "student-maven/pom-defaults.xml", "student-gradle/build.gradle",
            "student-gradle/kotlin-seed/build.gradle.kts"}.issubset(allowed)


def test_jacoco_setup_versions_match_offline_runtime_commands():
    # A manifest-only dependency bump must not leave the offline command requesting
    # an old version that the freshly built image no longer contains.
    from grader import java_builds
    pom = ET.parse(ROOT / "runtimes/student-maven/pom.xml")
    namespace = {"m": "http://maven.apache.org/POM/4.0.0"}
    jacoco = [plugin.findtext("m:version", namespaces=namespace)
              for plugin in pom.findall(".//m:plugin", namespace)
              if plugin.findtext("m:artifactId", namespaces=namespace) == "jacoco-maven-plugin"]
    assert len(jacoco) == 1
    expected = {jacoco[0]}
    sources = {
        "Maven setup goals": (ROOT / "runtimes/student-maven/Dockerfile").read_text(),
        "Maven offline goals": java_builds._script("maven", ".", True),
    }
    for name, source in sources.items():
        assert set(re.findall(r"jacoco-maven-plugin:([0-9.]+):", source)) == expected, name
    sources = {
        "Gradle Groovy seed": (ROOT / "runtimes/student-gradle/build.gradle").read_text(),
        "Gradle Kotlin seed": (ROOT / "runtimes/student-gradle/kotlin-seed/build.gradle.kts").read_text(),
        "Gradle offline init": java_builds._script("gradle", ".", True),
    }
    for name, source in sources.items():
        assert set(re.findall(r"toolVersion\s*=\s*['\"]([0-9.]+)['\"]", source)) == expected, name


def test_maven_dependency_setup_goals_match_manifest_version():
    namespace = {"m": "http://maven.apache.org/POM/4.0.0"}
    pom = ET.parse(ROOT / "runtimes/student-maven/pom.xml")
    versions = [plugin.findtext("m:version", namespaces=namespace)
                for plugin in pom.findall(".//m:plugin", namespace)
                if plugin.findtext("m:artifactId", namespaces=namespace) == "maven-dependency-plugin"]
    assert len(versions) == 1
    source = (ROOT / "runtimes/student-maven/Dockerfile").read_text()
    goals = re.findall(r"maven-dependency-plugin:([0-9.]+):go-offline", source)
    # Both the explicit-version and default-version seed must use the new plugin.
    assert goals == versions * 2


def test_direct_java_downloads_are_pinned_and_verified_before_install():
    source = (ROOT / "runtimes/student-java/Dockerfile").read_text()
    downloads = re.findall(r"curl ([^\n]+) -o ([a-z]+\.jar);", source)
    pins = re.findall(r"'([a-f0-9]{128})  ([a-z]+\.jar)'", source)
    expected = {"junit.jar", "jacocoagent.jar", "jacococli.jar"}
    assert len(downloads) == len(pins) == 3
    assert {name for _, name in downloads} == {name for _, name in pins} == expected
    for command, _ in downloads:
        assert "--fail" in command and "--proto '=https'" in command
        assert "--proto-redir '=https'" in command
        assert re.search(r"https://repo\.maven\.apache\.org/maven2/[^ ]+\.jar$", command)
    assert "RUN set -eu;" in source
    assert "| sha512sum --check --strict;" in source
    assert source.index("sha512sum --check --strict") < source.index("install -m 444")
    # Immutable checked-in pins cannot be overridden by build arguments or by a
    # checksum fetched alongside a possibly changed artifact during the build.
    assert "ARG " not in source and "ENV " not in source
    assert not re.search(r"curl[^\n]+\.sha(?:1|256|512)", source)


def test_direct_java_jacoco_versions_match_build_runtime():
    source = (ROOT / "runtimes/student-java/Dockerfile").read_text()
    versions = re.findall(r"/org\.jacoco\.(?:agent|cli)/([0-9.]+)/", source)
    pom = ET.parse(ROOT / "runtimes/student-maven/pom.xml")
    namespace = {"m": "http://maven.apache.org/POM/4.0.0"}
    expected = next(plugin.findtext("m:version", namespaces=namespace)
                    for plugin in pom.findall(".//m:plugin", namespace)
                    if plugin.findtext("m:artifactId", namespaces=namespace) == "jacoco-maven-plugin")
    assert versions == [expected, expected]


@pytest.mark.parametrize("runtime, algorithm, archive, extraction", [
    ("maven", "sha512", "maven.tar.gz", "tar -xzf"),
    ("gradle", "sha256", "gradle.zip", "jar --extract"),
])
def test_build_tool_release_archives_require_fixed_digest_before_extraction(runtime, algorithm, archive, extraction, tmp_path):
    source = (ROOT / f"runtimes/student-{runtime}/Dockerfile").read_text()
    length = 128 if algorithm == "sha512" else 64
    pins = re.findall(r"'([a-f0-9]{" + str(length) + r"})  /tmp/" + re.escape(archive) + r"'", source)
    assert len(pins) == 1
    assert "RUN set -eu;" in source
    assert source.index(algorithm + "sum --check --strict") < source.index(extraction)
    assert not re.search(r"curl[^\n]+\.sha(?:1|256|512)", source)
    assert not re.search(r"(?:ARG|ENV)\s+\w*(?:SHA|HASH|DIGEST|CHECKSUM)", source, re.IGNORECASE)
    assert '--proto \'=https\'' in source and '--proto-redir \'=https\'' in source
    # Exercise the actual checksum checker with changed release bytes. Hash pins
    # must fail closed even when a download itself completed successfully.
    checker = shutil.which("g" + algorithm + "sum") or shutil.which(algorithm + "sum")
    if checker is None:
        pytest.skip("The platform lacks the GNU checksum executable used by the Linux image")
    help_result = subprocess.run([checker, "--help"], text=True, capture_output=True, timeout=10)
    if "--strict" not in help_result.stdout:
        pytest.skip("The platform checksum tool does not provide GNU --strict verification")
    changed = tmp_path / archive
    changed.write_bytes(b"Changed release archive for a synthetic negative check")
    result = subprocess.run([checker, "--check", "--strict"], input=f"{pins[0]}  {changed}\n",
                            text=True, capture_output=True, timeout=10)
    assert result.returncode != 0
    assert "FAILED" in result.stdout
