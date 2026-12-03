FROM eclipse-temurin:21-jdk-jammy
ARG MAVEN_VERSION=3.10.2
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8
# Reviewed official release digest; update the version and this pin together.
RUN set -eu; \
    base="https://archive.apache.org/dist/maven/maven-3/${MAVEN_VERSION}/binaries/apache-maven-${MAVEN_VERSION}-bin.tar.gz"; \
    curl --fail --location --proto '=https' --proto-redir '=https' --max-time 240 "$base" -o /tmp/maven.tar.gz; \
    printf '%s\n' '57d2db6b37e7582119137ade544557bba741b29e62109ef81539a2bdfd6d0e641fdd5d8edb014af1816d0510deac6fac8f347433b3a1aa36316ba85aa77b8119  /tmp/maven.tar.gz' | sha512sum --check --strict; \
    tar -xzf /tmp/maven.tar.gz -C /opt; \
    mv "/opt/apache-maven-${MAVEN_VERSION}" /opt/maven; \
    rm /tmp/maven.tar.gz
COPY student-maven/pom.xml student-maven/pom-defaults.xml /opt/margin/seed/
COPY student-build-tools/seed-src /opt/margin/seed/src
COPY student-build-tools/BuildReport.java /opt/margin/BuildReport.java
RUN /opt/maven/bin/mvn --batch-mode --no-transfer-progress -f /opt/margin/seed/pom.xml \
    -Dmaven.repo.local=/opt/margin/m2 -Dfile.encoding=UTF-8 \
    org.apache.maven.plugins:maven-dependency-plugin:3.11.0:go-offline \
    org.jacoco:jacoco-maven-plugin:0.8.16:prepare-agent test \
    org.jacoco:jacoco-maven-plugin:0.8.16:report && \
    /opt/maven/bin/mvn --batch-mode --no-transfer-progress -f /opt/margin/seed/pom-defaults.xml \
    -Dmaven.repo.local=/opt/margin/m2 -Dfile.encoding=UTF-8 \
    org.apache.maven.plugins:maven-dependency-plugin:3.11.0:go-offline \
    org.jacoco:jacoco-maven-plugin:0.8.16:prepare-agent test \
    org.jacoco:jacoco-maven-plugin:0.8.16:report && \
    rm -rf /opt/margin/seed/target && chmod -R a+rX /opt/margin
