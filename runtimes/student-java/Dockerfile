FROM eclipse-temurin:21-jdk-jammy
RUN mkdir -p /opt/margin && \
    curl --fail --location --proto '=https' https://repo.maven.apache.org/maven2/org/junit/platform/junit-platform-console-standalone/1.14.5/junit-platform-console-standalone-1.14.5.jar -o /opt/margin/junit.jar && \
    curl --fail --location --proto '=https' https://repo.maven.apache.org/maven2/org/jacoco/org.jacoco.agent/0.8.16/org.jacoco.agent-0.8.16-runtime.jar -o /opt/margin/jacocoagent.jar && \
    curl --fail --location --proto '=https' https://repo.maven.apache.org/maven2/org/jacoco/org.jacoco.cli/0.8.16/org.jacoco.cli-0.8.16-nodeps.jar -o /opt/margin/jacococli.jar && \
    chmod 444 /opt/margin/*.jar
