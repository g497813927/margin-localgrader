FROM eclipse-temurin:21-jdk-jammy
ARG GRADLE_VERSION=9.9.3
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8
RUN set -eu; \
    base="https://services.gradle.org/distributions/gradle-${GRADLE_VERSION}-bin.zip"; \
    curl --fail --location --proto '=https' --proto-redir '=https' --max-time 240 "$base" -o /tmp/gradle.zip; \
    curl --fail --location --proto '=https' --proto-redir '=https' --max-time 60 "$base.sha256" -o /tmp/gradle.sha256; \
    printf '%s  /tmp/gradle.zip\n' "$(awk '{print $1}' /tmp/gradle.sha256)" | sha256sum --check --strict; \
    cd /opt; jar --extract --file /tmp/gradle.zip; \
    mv "gradle-${GRADLE_VERSION}" gradle; chmod a+x /opt/gradle/bin/gradle; \
    printf '%s\n' "$GRADLE_VERSION" > /opt/gradle/margin-version; \
    chmod a+r /opt/gradle/margin-version; \
    rm /tmp/gradle.zip /tmp/gradle.sha256
COPY student-gradle/build.gradle student-gradle/settings.gradle student-gradle/gradle.properties /opt/margin/seed/
COPY student-build-tools/seed-src /opt/margin/seed/src
COPY student-build-tools/BuildReport.java /opt/margin/BuildReport.java
COPY student-gradle/kotlin-seed /opt/margin/kotlin-seed/
COPY student-gradle/gradle.properties /opt/margin/kotlin-seed/gradle.properties
COPY student-build-tools/seed-src /opt/margin/kotlin-seed/src
RUN /opt/gradle/bin/gradle --no-daemon --max-workers=1 --console=plain \
    --gradle-user-home /opt/margin/gradle-seed-home -p /opt/margin/seed \
    warmOfflineDependencies test jacocoTestReport && \
    /opt/gradle/bin/gradle --no-daemon --max-workers=1 --console=plain \
    --gradle-user-home /opt/margin/gradle-seed-home -p /opt/margin/kotlin-seed \
    test jacocoTestReport && \
    mkdir -p /opt/margin/gradle-cache /opt/margin/gradle-generated && \
    cp -R /opt/margin/gradle-seed-home/caches/${GRADLE_VERSION} /opt/margin/gradle-generated/${GRADLE_VERSION} && \
    cp -R /opt/margin/gradle-seed-home/caches/modules-2 /opt/margin/gradle-cache/modules-2 && \
    rm -rf /opt/margin/gradle-seed-home /opt/margin/seed/.gradle /opt/margin/seed/build /opt/margin/kotlin-seed/.gradle /opt/margin/kotlin-seed/build && \
    chmod -R a+rX /opt/margin
