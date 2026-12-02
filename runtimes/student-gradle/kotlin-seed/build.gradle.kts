plugins {
    java
    jacoco
}
repositories { mavenCentral() }
java { toolchain { languageVersion.set(JavaLanguageVersion.of(21)) } }
dependencies {
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.junit.jupiter:junit-jupiter:5.14.5")
    testRuntimeOnly("org.junit.vintage:junit-vintage-engine:5.14.5")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:1.14.5")
}
jacoco { toolVersion = "0.8.16" }
tasks.withType<JavaCompile>().configureEach { options.encoding = "UTF-8" }
tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    maxParallelForks = 1
    maxHeapSize = "192m"
}
tasks.jacocoTestReport {
    // Margin finalizes test with this report, including after failed assertions.
    mustRunAfter(tasks.test)
    reports { xml.required.set(true); html.required.set(false); csv.required.set(false) }
}
