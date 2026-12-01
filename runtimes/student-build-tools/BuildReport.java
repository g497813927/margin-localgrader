import java.io.ByteArrayInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.HashSet;
import java.util.Set;
import java.util.Locale;
import java.util.regex.Pattern;
import javax.xml.XMLConstants;
import javax.xml.parsers.DocumentBuilderFactory;
import org.w3c.dom.Element;
import org.w3c.dom.Node;
import org.xml.sax.ErrorHandler;
import org.xml.sax.SAXParseException;

/** Bounded, local-only summary of fresh build reports. Never determines a grade. */
public final class BuildReport {
    private static final int MAX_REPORT = 1024 * 1024;
    private static final int MAX_TOTAL = 8 * MAX_REPORT;
    private static final Pattern JACOCO_DOCTYPE = Pattern.compile(
        "<!DOCTYPE\\s+report\\s+PUBLIC\\s+\"-//JACOCO//DTD Report 1\\.1//EN\"\\s+\"report\\.dtd\"\\s*>");
    private int totalBytes;

    private static final class InvalidReport extends Exception {
        InvalidReport(String reason) { super(reason); }
    }

    private record Counts(long tests, long failures, long errors, long skipped) {
        Counts plus(Counts other) {
            return new Counts(tests + other.tests, failures + other.failures,
                              errors + other.errors, skipped + other.skipped);
        }
    }

    private record Coverage(long covered, long missed) {
        Coverage plus(Coverage other) {
            return new Coverage(covered + other.covered, missed + other.missed);
        }
    }

    private static long number(String value) throws InvalidReport {
        if (!value.matches("[0-9]{1,10}")) throw new InvalidReport("Invalid report counter.");
        long result = Long.parseLong(value);
        if (result > 1_000_000_000L) throw new InvalidReport("Report counter exceeds the limit.");
        return result;
    }

    private Element xml(Path path, boolean coverage) throws Exception {
        byte[] bytes;
        try (InputStream input = Files.newInputStream(path, LinkOption.NOFOLLOW_LINKS)) {
            bytes = input.readNBytes(MAX_REPORT + 1);
        }
        totalBytes += bytes.length;
        if (bytes.length > MAX_REPORT || totalBytes > MAX_TOTAL)
            throw new InvalidReport("Report size limit exceeded.");
        String text = StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT).onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(bytes)).toString();
        // JaCoCo emits this fixed external declaration. Drop it without resolving it.
        // Every other DTD, internal subset, and entity declaration remains forbidden.
        if (coverage) text = JACOCO_DOCTYPE.matcher(text).replaceFirst("");
        if (text.contains("<!DOCTYPE") || text.contains("<!ENTITY"))
            throw new InvalidReport("Unsafe XML declarations are not supported.");
        DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
        factory.setXIncludeAware(false);
        factory.setExpandEntityReferences(false);
        factory.setFeature(XMLConstants.FEATURE_SECURE_PROCESSING, true);
        factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        factory.setFeature("http://xml.org/sax/features/external-general-entities", false);
        factory.setFeature("http://xml.org/sax/features/external-parameter-entities", false);
        factory.setFeature("http://apache.org/xml/features/nonvalidating/load-external-dtd", false);
        factory.setAttribute(XMLConstants.ACCESS_EXTERNAL_DTD, "");
        factory.setAttribute(XMLConstants.ACCESS_EXTERNAL_SCHEMA, "");
        factory.setAttribute("http://www.oracle.com/xml/jaxp/properties/maxElementDepth", "64");
        var builder = factory.newDocumentBuilder();
        builder.setErrorHandler(new ErrorHandler() {
            public void warning(SAXParseException e) throws SAXParseException { throw e; }
            public void error(SAXParseException e) throws SAXParseException { throw e; }
            public void fatalError(SAXParseException e) throws SAXParseException { throw e; }
        });
        try (var input = new ByteArrayInputStream(text.getBytes(StandardCharsets.UTF_8))) {
            return builder.parse(input).getDocumentElement();
        }
    }

    private static Counts caseCounts(Element suite) {
        long tests = 0, failures = 0, errors = 0, skipped = 0;
        for (Node node = suite.getFirstChild(); node != null; node = node.getNextSibling()) {
            if (!(node instanceof Element item) || !item.getTagName().equals("testcase")) continue;
            tests++;
            if (item.getElementsByTagName("failure").getLength() > 0) failures++;
            else if (item.getElementsByTagName("error").getLength() > 0) errors++;
            else if (item.getElementsByTagName("skipped").getLength() > 0) skipped++;
        }
        return new Counts(tests, failures, errors, skipped);
    }

    private static void verifyCounter(Element suite, String field, long actual) throws InvalidReport {
        if (suite.hasAttribute(field) && number(suite.getAttribute(field)) != actual)
            throw new InvalidReport("Test report counters do not match its test cases.");
    }

    private Counts tests(Path path) throws Exception {
        Element root = xml(path, false);
        if (!root.getTagName().equals("testsuite") && !root.getTagName().equals("testsuites"))
            throw new InvalidReport("Unsupported test report root.");
        List<Element> suites = new ArrayList<>();
        if (root.getTagName().equals("testsuite")) suites.add(root);
        var nested = root.getElementsByTagName("testsuite");
        for (int i = 0; i < nested.getLength(); i++) suites.add((Element) nested.item(i));
        Counts result = new Counts(0, 0, 0, 0);
        for (Element suite : suites) {
            Counts found = caseCounts(suite);
            // A container suite may summarize child suites; leaf counters describe its cases.
            if (suite.getElementsByTagName("testsuite").getLength() == 0) {
                verifyCounter(suite, "tests", found.tests);
                verifyCounter(suite, "failures", found.failures);
                verifyCounter(suite, "errors", found.errors);
                verifyCounter(suite, "skipped", found.skipped);
            }
            result = result.plus(found);
        }
        return result;
    }

    private Coverage[] coverage(Path path) throws Exception {
        Element root = xml(path, true);
        if (!root.getTagName().equals("report")) throw new InvalidReport("Unsupported coverage report root.");
        Coverage[] result = new Coverage[2];
        for (Node node = root.getFirstChild(); node != null; node = node.getNextSibling()) {
            if (!(node instanceof Element item) || !item.getTagName().equals("counter")) continue;
            int index = switch (item.getAttribute("type")) { case "LINE" -> 0; case "BRANCH" -> 1; default -> -1; };
            if (index < 0) continue;
            if (result[index] != null) throw new InvalidReport("Duplicate coverage counters.");
            result[index] = new Coverage(number(item.getAttribute("covered")), number(item.getAttribute("missed")));
        }
        if (result[0] == null && result[1] == null) throw new InvalidReport("Coverage report has no line or branch counters.");
        return result;
    }

    private static boolean at(String relative, String suffix) {
        return relative.equals(suffix) || relative.endsWith("/" + suffix);
    }

    private int summarize(String runner, Path root, boolean withCoverage) throws Exception {
        if (!Files.isDirectory(root, LinkOption.NOFOLLOW_LINKS)) throw new InvalidReport("Build root is unavailable.");
        List<Path> testReports = new ArrayList<>(), coverageReports = new ArrayList<>();
        Set<Path> testModules = new HashSet<>(), coveredModules = new HashSet<>();
        try (var paths = Files.walk(root, 17)) {
            var iterator = paths.iterator();
            int visited = 0;
            while (iterator.hasNext()) {
                Path path = iterator.next();
                if (++visited > 4000) throw new InvalidReport("Report scan entry limit exceeded.");
                Path relative = root.relativize(path);
                if (Files.isDirectory(path, LinkOption.NOFOLLOW_LINKS) && relative.getNameCount() >= 16)
                    throw new InvalidReport("Report scan depth limit exceeded.");
                if (!Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) continue;
                String name = path.getFileName().toString();
                String parent = relative.getParent() == null ? "" : relative.getParent().toString().replace('\\', '/');
                String expected = runner.equals("maven") ? "target/surefire-reports" : "build/test-results/test";
                if (at(parent, expected) && name.startsWith("TEST") && name.endsWith(".xml")) {
                    testReports.add(path);
                    Path module = path.getParent();
                    for (int i = 0; i < (runner.equals("maven") ? 2 : 3); i++) module = module.getParent();
                    testModules.add(module);
                }
                if (withCoverage && (runner.equals("maven")
                        ? at(parent, "target/site/jacoco") && name.equals("jacoco.xml")
                        : at(parent, "build/reports/jacoco/test") && name.equals("jacocoTestReport.xml"))) {
                    coverageReports.add(path);
                    Path module = path.getParent();
                    for (int i = 0; i < (runner.equals("maven") ? 3 : 4); i++) module = module.getParent();
                    coveredModules.add(module);
                }
                if (testReports.size() + coverageReports.size() > 128)
                    throw new InvalidReport("Report count limit exceeded.");
            }
        }
        Counts counts = new Counts(0, 0, 0, 0);
        for (Path path : testReports) counts = counts.plus(tests(path));
        if (counts.tests == 0) throw new InvalidReport("No test cases were found in fresh build reports.");
        if (counts.tests == counts.skipped) throw new InvalidReport("All reported test cases were skipped; none executed.");
        System.out.printf(Locale.ROOT, "Student tests: %d total, %d passed, %d failed, %d errors, %d skipped.%n",
            counts.tests, counts.tests - counts.failures - counts.errors - counts.skipped,
            counts.failures, counts.errors, counts.skipped);
        boolean coverageAvailable = true;
        if (withCoverage) try {
            Coverage[] totals = {new Coverage(0, 0), new Coverage(0, 0)};
            if (coverageReports.isEmpty()) throw new InvalidReport("Requested coverage report is unavailable.");
            if (!coveredModules.containsAll(testModules))
                throw new InvalidReport("Requested coverage is unavailable for one or more tested modules.");
            for (Path path : coverageReports) {
                Coverage[] found = coverage(path);
                for (int i = 0; i < 2; i++) totals[i] = totals[i] == null || found[i] == null ? null : totals[i].plus(found[i]);
            }
            if (totals[0] == null && totals[1] == null)
                throw new InvalidReport("Coverage counters are unavailable across all modules.");
            for (int i = 0; i < 2; i++) {
                String label = i == 0 ? "Line" : "Branch";
                Coverage value = totals[i];
                if (value == null) System.out.println(label + " coverage: unavailable for one or more modules.");
                else {
                    long total = value.covered + value.missed;
                    String percentage = total == 0 ? "n/a" : String.format(Locale.ROOT, "%.2f%%", 100.0 * value.covered / total);
                    System.out.printf(Locale.ROOT, "%s coverage: %d/%d (%s).%n", label, value.covered, total, percentage);
                }
            }
        } catch (InvalidReport e) {
            System.out.println("Coverage summary unavailable: " + e.getMessage());
            coverageAvailable = false;
        } catch (Exception e) {
            // Coverage must not discard validated test counts or expose report contents.
            System.out.println("Coverage summary unavailable: malformed or unreadable local report.");
            coverageAvailable = false;
        }
        System.out.println("Student-produced evidence only; grading scores are unchanged.");
        return counts.failures > 0 || counts.errors > 0 ? 1 : (coverageAvailable ? 0 : 2);
    }

    public static void main(String[] args) {
        int status;
        try {
            if (args.length != 3 || !(args[0].equals("maven") || args[0].equals("gradle"))
                    || !(args[2].equals("true") || args[2].equals("false")))
                throw new InvalidReport("Expected runner, build root, and coverage flag.");
            status = new BuildReport().summarize(args[0], Path.of(args[1]).toAbsolutePath().normalize(), args[2].equals("true"));
        } catch (InvalidReport e) {
            System.out.println("Student-test summary unavailable: " + e.getMessage());
            status = 2;
        } catch (Exception e) {
            // Never echo source paths, XML payloads, external identifiers, or parser diagnostics.
            System.out.println("Student-test summary unavailable: malformed or unreadable local report.");
            status = 2;
        }
        System.exit(status);
    }
}
