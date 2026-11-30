FROM eclipse-temurin:21-jdk-jammy
# SHA-512 pins were computed from Maven Central artifacts verified against its
# published .sha512 (JUnit) and .sha1 (JaCoCo) sidecars. Re-verify pins on updates.
RUN set -eu; \
    mkdir -p /tmp/margin-jars /opt/margin; \
    cd /tmp/margin-jars; \
    curl --fail --location --proto '=https' --proto-redir '=https' --max-time 240 https://repo.maven.apache.org/maven2/org/junit/platform/junit-platform-console-standalone/1.14.5/junit-platform-console-standalone-1.14.5.jar -o junit.jar; \
    curl --fail --location --proto '=https' --proto-redir '=https' --max-time 240 https://repo.maven.apache.org/maven2/org/jacoco/org.jacoco.agent/0.8.16/org.jacoco.agent-0.8.16-runtime.jar -o jacocoagent.jar; \
    curl --fail --location --proto '=https' --proto-redir '=https' --max-time 240 https://repo.maven.apache.org/maven2/org/jacoco/org.jacoco.cli/0.8.16/org.jacoco.cli-0.8.16-nodeps.jar -o jacococli.jar; \
    printf '%s\n' \
        '06adbcabe55987df38f27506ce7fa52501636ff90e12e08df804cd08579c995eef24cdab2f13e66a624dd30ac888e7157eea33251c680840d7e18ba1e3118211  junit.jar' \
        '210a21e9bfc0aa644659237e0f09645c9e81c6d965d009abc76d8da50c4f0d0c06da70c4828ba7139067650f34f2a3df4628c21bc7c27eb8ff3e68ff0c90c677  jacocoagent.jar' \
        '6a5e250a17f62a27f738010c50b6b2ca843d5358f051377368154700bcb746a6b615d3478766275ea537364eb8292aca9f9af431cfc00988a4671476fd83cb4b  jacococli.jar' \
        | sha512sum --check --strict; \
    install -m 444 junit.jar jacocoagent.jar jacococli.jar /opt/margin/; \
    rm -rf /tmp/margin-jars
