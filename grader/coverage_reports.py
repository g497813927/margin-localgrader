"""Read bounded student coverage evidence without executing or fetching anything."""
from pathlib import PurePosixPath
import re
import xml.etree.ElementTree as ET
from .code_projects import ProjectError, validate_project_files

LIMIT = 1_000_000_000


def _number(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,10}", value):
        raise ValueError
    result = int(value)
    if result > LIMIT:
        raise ValueError
    return result


def _pair(covered, total):
    if covered is None and total is None:
        return None, None, None
    if covered is None or total is None or not 0 <= covered <= total <= LIMIT:
        raise ValueError
    return covered, total, round(100 * covered / total, 2) if total else None


def _xml(text):
    # Standard external-only declarations are removed, never resolved. Internal
    # subsets and entities are refused before ElementTree sees any input.
    if re.search(r"<!ENTITY", text, re.I):
        raise ValueError
    text = re.sub(r"<!DOCTYPE\s+[^<>\[\]]*>", "", text, flags=re.I)
    if re.search(r"<!DOCTYPE", text, re.I):
        raise ValueError
    root = ET.fromstring(text)
    stack = [(root, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > 32:
            raise ValueError
        stack.extend((child, depth + 1) for child in item)
    return root


def _jacoco(root):
    counts = {}
    for item in root.findall("counter"):
        kind = item.get("type")
        if kind in {"LINE", "BRANCH"}:
            if kind in counts:
                raise ValueError
            missed, covered = _number(item.get("missed")), _number(item.get("covered"))
            counts[kind] = (covered, missed + covered)
    if not counts:
        raise ValueError
    return "JaCoCo XML", counts.get("LINE", (None, None)), counts.get("BRANCH", (None, None))


def _cobertura(root):
    lines, branches = {}, {}
    for klass in root.findall(".//class"):
        name = klass.get("filename") or klass.get("name")
        if not name:
            raise ValueError
        # Method-level lines duplicate class-level lines in Cobertura output.
        for line in klass.findall("./lines/line"):
            key = (name, _number(line.get("number")))
            if key[1] == 0:
                raise ValueError
            lines[key] = lines.get(key, False) or _number(line.get("hits")) > 0
            condition = line.get("condition-coverage")
            if condition is not None:
                match = re.fullmatch(r"\s*[0-9]+(?:\.[0-9]+)?%\s*\(([0-9]+)/([0-9]+)\)\s*", condition)
                if not match:
                    raise ValueError
                pair = (_number(match[1]), _number(match[2]))
                _pair(*pair)
                if key in branches and branches[key] != pair:
                    raise ValueError
                branches[key] = pair
    line_pair = (sum(lines.values()), len(lines)) if lines else (None, None)
    branch_pair = (sum(v[0] for v in branches.values()), sum(v[1] for v in branches.values())) if branches else (None, None)
    if not lines and root.get("lines-valid") is not None:
        line_pair = (_number(root.get("lines-covered")), _number(root.get("lines-valid")))
    if not branches and root.get("branches-valid") is not None:
        branch_pair = (_number(root.get("branches-covered")), _number(root.get("branches-valid")))
    if line_pair == branch_pair == (None, None):
        raise ValueError
    return "Cobertura XML", line_pair, branch_pair


def _lcov_record_pair(record, kind, covered_name, total_name):
    items, totals = record[kind], record["totals"]
    if items:
        pair = (sum(items.values()), len(items))
        # Summary counters belong to this SF section, not to all sections with
        # the same source filename. Check them before merging coverage hits.
        for name, expected in ((covered_name, pair[0]), (total_name, pair[1])):
            if name in totals and totals[name] != expected:
                raise ValueError
        return pair
    if covered_name in totals or total_name in totals:
        pair = (totals.get(covered_name), totals.get(total_name))
        _pair(*pair)
        return pair
    return None, None


def _lcov(text):
    files, current, pending_test_name = {}, None, False
    for raw in text.splitlines():
        if raw.startswith("TN:"):
            if current is not None or pending_test_name:
                raise ValueError
            pending_test_name = True
        elif raw.startswith("SF:"):
            if current is not None or not raw[3:]:
                raise ValueError
            current = {"lines": {}, "branches": {}, "totals": {}}
            files.setdefault(raw[3:], []).append(current)
            pending_test_name = False
        elif raw == "end_of_record":
            if current is None:
                raise ValueError
            current = None
        elif raw.startswith(("DA:", "BRDA:", "LF:", "LH:", "BRF:", "BRH:")):
            if current is None:
                raise ValueError
            field, value = raw.split(":", 1)
            values = value.split(",")
            if field == "DA":
                if len(values) not in (2, 3):
                    raise ValueError
                number, hits = _number(values[0]), _number(values[1])
                if number == 0:
                    raise ValueError
                current["lines"][number] = current["lines"].get(number, False) or hits > 0
            elif field == "BRDA":
                if len(values) != 4:
                    raise ValueError
                key = tuple(_number(v) for v in values[:3])
                if key[0] == 0:
                    raise ValueError
                hit = False if values[3] == "-" else _number(values[3]) > 0
                current["branches"][key] = current["branches"].get(key, False) or hit
            else:
                number = _number(value)
                old = current["totals"].get(field)
                if old is not None and old != number:
                    raise ValueError
                current["totals"][field] = number
    if current is not None or pending_test_name or not files:
        raise ValueError
    results = []
    for kind, covered_name, total_name in (("lines", "LH", "LF"), ("branches", "BRH", "BRF")):
        pairs = []
        for records in files.values():
            merged, summaries, known = {}, [], False
            for record in records:
                pair = _lcov_record_pair(record, kind, covered_name, total_name)
                known |= pair != (None, None)
                if record[kind]:
                    for key, hit in record[kind].items():
                        merged[key] = merged.get(key, False) or hit
                elif pair not in ((None, None), (0, 0)):
                    summaries.append(pair)
            # Without coverpoint identities, overlapping records cannot be
            # unioned safely. Reject ambiguous totals rather than adding them
            # or assuming that equal counts describe the same covered lines.
            if summaries:
                if merged or len(summaries) != 1:
                    raise ValueError
                pairs.append(summaries[0])
            else:
                pairs.append((sum(merged.values()), len(merged)) if known else (None, None))
        # A report-wide percentage must not silently omit source files that
        # provide no data for this metric (for example, branch coverage).
        results.append((None, None) if any(pair == (None, None) for pair in pairs) else
                       (sum(pair[0] for pair in pairs), sum(pair[1] for pair in pairs)))
    if results == [(None, None), (None, None)]:
        raise ValueError
    return "LCOV", *results


def _looks_like_lcov(text):
    return (re.search(r"(?m)^SF:.+", text) is not None and
            re.search(r"(?m)^(?:DA|BRDA|LF|LH|BRF|BRH):", text) is not None)


def parse_project_coverage(project_files):
    """Return unverified summaries; reported coverage never assigns grades."""
    result = {"reports": [], "warnings": [], "advisory_only": True}
    try:
        files = validate_project_files(project_files)
    except ProjectError:
        result["warnings"].append("Coverage reports could not be read because the project is invalid or exceeds its limits.")
        return result
    for file in files:
        name = PurePosixPath(file["path"]).name.lower()
        xml = bool(re.fullmatch(r"(?:jacoco|coverage|cobertura)[^/]*\.xml", name))
        if not (xml or name == "lcov.info" or name.endswith(".lcov") or
                name.endswith(".info") and _looks_like_lcov(file["text"])):
            continue
        try:
            if xml:
                root = _xml(file["text"])
                if root.tag == "report":
                    kind, line, branch = _jacoco(root)
                elif root.tag == "coverage":
                    kind, line, branch = _cobertura(root)
                else:
                    raise ValueError
            else:
                kind, line, branch = _lcov(file["text"])
            lc, lt, lp = _pair(*line)
            bc, bt, bp = _pair(*branch)
            result["reports"].append({"path": file["path"], "format": kind,
                "line_covered": lc, "line_total": lt, "line_percent": lp,
                "branch_covered": bc, "branch_total": bt, "branch_percent": bp,
                "origin": "student-supplied", "verified": False})
        except (ValueError, ET.ParseError, TypeError, OverflowError):
            result["warnings"].append("A candidate coverage report was malformed or unsupported and was not summarized.")
    return result
