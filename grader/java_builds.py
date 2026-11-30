"""Java build-tool tests in the local, network-disabled student sandbox."""
import shlex

from . import autograde
from .code_projects import normalize_path, validate_project_files


# Trusted init code; no submission text is interpolated into it.
_GRADLE_INIT = '''
gradle.projectsEvaluated {
    allprojects { p ->
        p.tasks.withType(org.gradle.api.tasks.testing.Test).configureEach {
            maxParallelForks = 1
            maxHeapSize = '256m'
            jvmArgs '-XX:ActiveProcessorCount=1', '-Dfile.encoding=UTF-8'
        }
        if (p.plugins.hasPlugin('java') && System.getProperty('margin.coverage') == 'true') {
            p.pluginManager.apply('jacoco')
            p.jacoco.toolVersion = '0.8.16'
            p.tasks.withType(org.gradle.testing.jacoco.tasks.JacocoReport).configureEach {
                reports { xml.required = true; csv.required = false; html.required = false }
            }
            p.tasks.named('test') { finalizedBy(p.tasks.named('jacocoTestReport')) }
        }
    }
}
'''


def _script(runner, root, coverage):
    root_path = '/work/project' + ('' if root == '.' else '/' + root)
    quote = shlex.quote
    enabled = 'true' if coverage else 'false'
    script = 'cd ' + quote(root_path) + ' || exit $?\n'
    script += '''export LANG=C.UTF-8 LC_ALL=C.UTF-8 JAVA_HOME=/opt/java/openjdk
# Remove only conventional generated evidence in this disposable project copy.
# Reports supplied in the archive remain available separately in the UI.
find . -type d \\( -path '*/target/surefire-reports' -o -path '*/target/site/jacoco' -o -path '*/build/test-results/test' -o -path '*/build/reports/jacoco' \\) -prune -exec rm -rf -- {} +
find . -type f \\( -path '*/target/jacoco.exec' -o -path '*/build/jacoco/test.exec' \\) -delete
'''
    if runner == 'maven':
        script += "export MAVEN_OPTS='-Xmx384m -XX:ActiveProcessorCount=1 -Dfile.encoding=UTF-8 -Duser.home=/tmp'\n"
        # Each run reads an immutable cache; JVM locks avoid writes to its .locks directory.
        command = ('/opt/maven/bin/mvn --offline --batch-mode --no-transfer-progress '
                   '-Dmaven.repo.local=/opt/margin/m2 -Daether.syncContext.named.factory=rwlock-local '
                   '-DskipTests=false -Dmaven.test.skip=false '
                   '-Dstyle.color=never ')
        agent = 'org.jacoco:jacoco-maven-plugin:0.8.16:prepare-agent ' if coverage else ''
        script += command + agent + 'test\nresult=$?\n'
        if coverage:
            # Run even after failed assertions, preserving the original failure.
            script += command + 'org.jacoco:jacoco-maven-plugin:0.8.16:report\nreport_status=$?\n'
            script += 'if [ "$result" -eq 0 ] && [ "$report_status" -ne 0 ]; then result=$report_status; fi\n'
    else:
        script += "export GRADLE_USER_HOME=/work/.margin-gradle GRADLE_RO_DEP_CACHE=/opt/margin/gradle-cache\n"
        # Cache locks must remain writable; only the prepared jar files are shared.
        script += 'gradle_version="$(cat /opt/gradle/margin-version)" || exit $?\n'
        script += 'cache="/work/.margin-gradle/caches/$gradle_version/generated-gradle-jars"\nmkdir -p "$cache"\n'
        script += 'for jar in /opt/margin/gradle-generated/"$gradle_version"/generated-gradle-jars/*.jar; do [ -f "$jar" ] || continue; ln -s "$jar" "$cache/${jar##*/}"; done\n'
        script += "export JAVA_OPTS='-Xmx128m -XX:ActiveProcessorCount=1 -Dfile.encoding=UTF-8 -Duser.home=/tmp'\n"
        script += "cat > /work/margin-init.gradle <<'MARGIN_GRADLE_INIT'\n" + _GRADLE_INIT + 'MARGIN_GRADLE_INIT\n'
        script += ('/opt/gradle/bin/gradle --offline --no-daemon --no-scan --max-workers=1 --console=plain '
                   '--no-build-cache --rerun-tasks -I /work/margin-init.gradle '
                   "'-Dorg.gradle.jvmargs=-Xmx384m -XX:ActiveProcessorCount=1 -Dfile.encoding=UTF-8' "
                   '-Dorg.gradle.java.installations.auto-download=false '
                   '-Dmargin.coverage=' + enabled + ' test\nresult=$?\n')
    script += 'java -Xmx128m -XX:ActiveProcessorCount=1 /opt/margin/BuildReport.java ' + runner + ' ' + quote(root_path) + ' ' + enabled + '\nsummary_status=$?\n'
    script += 'if [ "$result" -eq 0 ] && [ "$summary_status" -ne 0 ]; then result=$summary_status; fi\nexit "$result"\n'
    return script


def run_java_build(runtime_id, project_files, test_paths, timeout_seconds, collect_coverage, runner, build_root):
    if runtime_id != 'java' or runner not in autograde._BUILD_IMAGES:
        raise autograde.AutogradeError('Choose Maven or Gradle with the Java runtime.')
    if test_paths != []:
        raise autograde.AutogradeError('Maven and Gradle run the standard test task; do not select individual files.')
    if type(collect_coverage) is not bool:
        raise autograde.AutogradeError('Coverage must be enabled or disabled explicitly.')
    files = validate_project_files(project_files)
    root = '.' if build_root == '.' else normalize_path(build_root)
    prefix = '' if root == '.' else root + '/'
    manifests = ('pom.xml',) if runner == 'maven' else ('build.gradle', 'build.gradle.kts', 'settings.gradle', 'settings.gradle.kts')
    if not any(file['path'] == prefix + name and file['text'].strip() for file in files for name in manifests):
        raise autograde.AutogradeError('The selected build root needs its Maven or Gradle build file in the uploaded project.')
    source = next((file for file in files if file['path'].startswith(prefix)
                   and file['path'].endswith('.java') and file['text'].strip()), None)
    if source is None:
        raise autograde.AutogradeError('The selected build root needs a nonblank Java source file.')
    script = _script(runner, root, collect_coverage)
    result = autograde._run('java', source['path'], source['text'], script, timeout_seconds, files,
                           student_script=script, student_image=autograde._BUILD_IMAGES[runner], java_build=True)
    result.update(test_origin='student', java_runner=runner, build_root=root)
    result['message'] = result['message'].replace('instructor test', 'student build/test')
    result['coverage_note'] = ('JaCoCo reports describe executed production code, not test quality. '
                               'Submitted build logic can influence these results; grades are unchanged.'
                               if collect_coverage else 'Coverage was not requested.')
    result['build_note'] = ('Offline build: only dependencies already prepared in the local runtime can resolve. '
                            'Margin invokes the installed tools instead of project wrappers. Missing dependencies require a separate, approved setup rebuild.')
    return result
