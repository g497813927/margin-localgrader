"""Boundary tests use synthetic source only; Docker smoke tests are separate."""
import io
import tarfile

import pytest
from fastapi.testclient import TestClient
from grader import autograde, java_builds, student_tests
from grader.schemas import StudentTestsRequest


def project(runner='maven', root=''):
    manifest = 'pom.xml' if runner == 'maven' else 'settings.gradle.kts'
    return [{'path': root + manifest, 'text': '<project />' if runner == 'maven' else 'rootProject.name = "test"'},
            {'path': root + 'src/test/java/CheckTest.java', 'text': 'public class CheckTest {}'}]


@pytest.mark.parametrize('runner', ['maven', 'gradle'])
def test_build_api_routes_whole_suite_in_fixed_image(monkeypatch, runner):
    seen = []
    def run(*args, **kwargs):
        seen.append((args, kwargs))
        return {'status': 'passed', 'message': 'instructor test process', 'advisory_only': True}
    monkeypatch.setattr(autograde, '_run', run)
    result = student_tests.run_student_tests('java', project(runner, 'unit one/'), [], 120, True, runner, 'unit one')
    assert result['test_origin'] == 'student' and result['java_runner'] == runner
    assert result['advisory_only'] is True and 'score' not in result
    assert 'Offline' in result['build_note']
    args, kwargs = seen[0]
    assert args[0] == 'java' and args[4] == 120
    assert kwargs['java_build'] is True
    assert kwargs['student_image'] == 'margin-student-' + runner + ':1'
    script = kwargs['student_script']
    assert "cd '/work/project/unit one'" in script
    assert 'LANG=C.UTF-8' in script
    assert '--offline' in script
    assert 'BuildReport.java ' + runner in script
    assert 'summary_status=$?' in script
    assert 'target/surefire-reports' in script and 'build/test-results/test' in script
    assert 'mvnw' not in script and 'gradlew' not in script
    if runner == 'maven':
        assert '-Dmaven.repo.local=/opt/margin/m2' in script
        assert '-Daether.syncContext.named.factory=rwlock-local' in script
        assert 'prepare-agent test' in script
        assert 'report_status=$?' in script
    else:
        assert 'GRADLE_RO_DEP_CACHE=/opt/margin/gradle-cache' in script
        assert '--no-scan' in script and '--no-daemon' in script
        assert '--no-build-cache --rerun-tasks' in script
        assert 'finalizedBy' in script


@pytest.mark.parametrize('changes', [
    {'runtime_id':'python'}, {'java_runner':'other'}, {'test_paths':['CheckTest.java']},
    {'build_root':'../outside'}, {'build_root':'/outside'}, {'build_root':'missing'},
    {'collect_coverage':'true'}, {'project_files':[{'path':'pom.xml','text':'<project/>'}]},
])
def test_invalid_build_request_never_launches(monkeypatch, changes):
    monkeypatch.setattr(autograde, '_run', lambda *a, **k: pytest.fail('must not launch'))
    request = dict(runtime_id='java', project_files=project(), test_paths=[],
                   java_runner='maven', build_root='.', collect_coverage=False)
    request.update(changes)
    with pytest.raises(ValueError):
        student_tests.run_student_tests(**request)


@pytest.mark.parametrize('changes', [
    {'timeout_seconds':121}, {'timeout_seconds':True}, {'timeout_seconds':0},
    {'runtime_id':'node'}, {'test_paths':['a.java']}, {'java_runner':'arbitrary'},
])
def test_schema_rejects_mismatched_build_options(changes):
    request = dict(runtime_id='java', project_files=project(), test_paths=[], java_runner='maven')
    request.update(changes)
    with pytest.raises(ValueError):
        StudentTestsRequest(**request)


def test_direct_runs_keep_original_limits_and_selection():
    base = dict(runtime_id='java', project_files=project(), test_paths=['src/test/java/CheckTest.java'])
    assert StudentTestsRequest(**base).java_runner == 'junit'
    for changes in ({'timeout_seconds':31}, {'test_paths':[]}, {'build_root':'other'}):
        with pytest.raises(ValueError):
            StudentTestsRequest(**(base | changes))


def test_build_profile_retains_network_and_persistence_boundaries():
    command = autograde._command(['docker'], autograde._BY_ID['java'], 'sha256:abc', 'test',
                                'CheckTest.java', 120, project(), java_build=True,
                                command_override='exec /bin/sh /work/margin-student.sh')
    for option in ('--network=none', '--read-only', '--pull=never', '--log-driver=none',
                   '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
                   '--memory=1g', '--pids-limit=128', 'nofile=1024:1024', '--rm', '120s'):
        assert option in command
    assert not any(flag == '-v' or flag.startswith('--mount') or flag.startswith('--volume') for flag in command)
    assert command.count('--tmpfs') == 2
    assert command[-1].endswith('exec /bin/sh /work/margin-student.sh')


def test_non_build_cannot_claim_extended_profile(monkeypatch):
    monkeypatch.setattr(autograde, '_base', lambda *a: pytest.fail('must not launch'))
    result = autograde._run('java', 'CheckTest.java', 'class CheckTest {}', 'echo test', 120, java_build=True)
    assert result['status'] == 'error'
    result = autograde._run('java', 'CheckTest.java', 'class CheckTest {}', 'echo test', 31)
    assert result['status'] == 'error' and '30 seconds' in result['message']


def test_build_script_cannot_be_overwritten_by_submitted_names():
    from dataclasses import replace
    runtime = replace(autograde._BY_ID['java'], test_filename='margin-student.sh')
    files = project() + [{'path':'margin-student.sh','text':'untrusted'}]
    payload = autograde._archive(runtime, 'src/test/java/CheckTest.java', 'class CheckTest {}', 'trusted', files)
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        assert archive.extractfile('margin-student.sh').read() == b'trusted'
        assert archive.extractfile('project/margin-student.sh').read() == b'untrusted'


def test_catalog_lists_build_images_independently(monkeypatch):
    monkeypatch.setattr(autograde, '_base', lambda *a: ['docker'])
    monkeypatch.setattr(autograde, '_engine', lambda *a: None)
    monkeypatch.setattr(autograde, '_image', lambda base, runtime: 'sha256:abc' if runtime.image == 'margin-student-gradle:1' else None)
    java = next(row for row in autograde.get_runtimes()['runtimes'] if row['id'] == 'java')
    assert java['student_tests_installed'] is False
    assert {row['id']:row['installed'] for row in java['build_runners']} == {'maven':False, 'gradle':True}


def test_build_endpoint_keeps_lock_origin_guard_and_forwards_options(monkeypatch):
    import importlib
    app = importlib.import_module('grader.app')
    seen = []
    monkeypatch.setattr(student_tests, 'run_student_tests', lambda **k: seen.append(k) or {'advisory_only':True})
    client = TestClient(app.app)
    request = dict(runtime_id='java', project_files=project(), test_paths=[], java_runner='maven',
                   build_root='.', timeout_seconds=120, collect_coverage=True)
    response = client.post('/api/autograde/student-tests', json=request)
    assert response.status_code == 200 and response.json() == {'advisory_only':True}
    assert seen[0]['java_runner'] == 'maven' and seen[0]['timeout_seconds'] == 120
    with app.AUTOGRADE_LOCK:
        assert client.post('/api/autograde/student-tests', json=request).status_code == 409
    assert client.post('/api/autograde/student-tests', json=request, headers={'Origin':'https://example.com'}).status_code == 403
    assert len(seen) == 1
