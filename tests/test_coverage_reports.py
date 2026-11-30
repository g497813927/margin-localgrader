import pytest
from grader.coverage_reports import parse_project_coverage


def parse(text, path="coverage.xml"):
    return parse_project_coverage([{"path": path, "text": text}])


def test_jacoco_standard_doctype_and_root_counters_only():
    result = parse('<!DOCTYPE report PUBLIC "-//JACOCO//DTD Report 1.1//EN" "report.dtd"><report><package><counter type="LINE" missed="0" covered="999"/></package><counter type="LINE" missed="2" covered="8"/><counter type="BRANCH" missed="2" covered="2"/></report>', "target/jacoco.xml")
    report = result["reports"][0]
    assert report["line_percent"] == 80 and report["branch_percent"] == 50
    assert report["line_total"] == 10
    assert report["origin"] == "student-supplied" and not report["verified"]
    assert result["advisory_only"] and "score" not in report


def test_cobertura_deduplicates_class_lines_and_ignores_method_duplicates():
    text = '<coverage><packages><package><classes><class filename="a.py"><methods><method><lines><line number="1" hits="99"/></lines></method></methods><lines><line number="1" hits="1"/><line number="2" hits="0" branch="true" condition-coverage="50% (1/2)"/></lines></class><class filename="a.py"><lines><line number="1" hits="1"/></lines></class></classes></package></packages></coverage>'
    report = parse(text)["reports"][0]
    assert (report["line_covered"], report["line_total"], report["line_percent"]) == (1, 2, 50)
    assert report["branch_percent"] == 50


def test_lcov_merges_duplicate_file_records_without_double_count():
    report = parse('SF:src/a.js\nDA:1,1\nDA:2,0\nBRDA:2,0,0,1\nBRDA:2,0,1,-\nend_of_record\nSF:src/a.js\nDA:1,2\nend_of_record\n', 'lcov.info')["reports"][0]
    assert report["line_total"] == 2 and report["line_percent"] == 50
    assert report["branch_percent"] == 50


@pytest.mark.parametrize('text', [
    '<!DOCTYPE coverage [<!ENTITY bad SYSTEM "file:///etc/passwd">]><coverage>&bad;</coverage>',
    '<!DOCTYPE coverage [<!ENTITY a "ha"><!ENTITY b "&a;&a;">]><coverage>&b;</coverage>',
    '<coverage lines-valid="999999999999999999" lines-covered="0"/>',
    '<coverage lines-valid="1" lines-covered="2"/>',
    '<coverage lines-valid="1" lines-covered="-1"/>',
    '<coverage', '<report/>',
    '<report><counter type="LINE" covered="1" missed="0"/><counter type="LINE" covered="1" missed="0"/></report>'
])
def test_malformed_or_unsafe_reports_are_warnings(text):
    result = parse(text)
    assert result["reports"] == [] and result["warnings"]


def test_zero_and_missing_counts_are_not_perfect_coverage():
    report = parse('<coverage lines-valid="0" lines-covered="0"/>')["reports"][0]
    assert report["line_total"] == 0 and report["line_percent"] is None
    assert report["branch_total"] is None and report["branch_percent"] is None


def test_unrelated_xml_is_not_parsed_and_paths_are_checked():
    assert parse('<bad>', 'pom.xml') == {"reports": [], "warnings": [], "advisory_only": True}
    assert parse('<coverage/>', '../coverage.xml')["warnings"]


def test_incomplete_lcov_is_rejected():
    assert parse('SF:a.js\nDA:1,1\n', 'result.lcov')["warnings"]
