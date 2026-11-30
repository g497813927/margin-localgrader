#!/usr/bin/env python3
"""Run instructor-authored tests against a source file or project in local Docker."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader.autograde import MAX_CODE_CHARS, RUNTIMES, get_runtimes, run_autograde
from grader.code_projects import MAX_ARCHIVE_BYTES, ProjectError, extract_project, normalize_path


def read_text(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_CODE_CHARS * 4 + 1)
    if len(data) > MAX_CODE_CHARS * 4:
        raise ValueError
    return data.decode("utf-8-sig", errors="strict")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List runtimes and installed-image readiness.")
    parser.add_argument("--runtime", choices=("python", "node", "java", "c", "cpp"))
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", type=Path, help="One student's source file; never executed on the host.")
    sources.add_argument("--project", type=Path, help="ZIP, TAR, TAR.GZ or TGZ source project, parsed only in memory.")
    parser.add_argument("--entrypoint", help="Relative source path inside a project; required when the choice is ambiguous.")
    parser.add_argument("--tests", type=Path, help="Instructor-authored tests for the selected runtime.")
    parser.add_argument("--timeout", type=int, default=15, help="Whole seconds, 1–30 (default 15).")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(get_runtimes(), indent=2))
        return
    if not args.runtime or not args.tests or not (args.source or args.project):
        parser.error("Choose --list or provide --runtime, --tests and either --source or --project.")
    if args.entrypoint and not args.project:
        parser.error("--entrypoint applies only to --project.")
    files, warnings = None, []
    try:
        tests = read_text(args.tests)
        if args.project:
            with args.project.open("rb") as stream:
                archive = stream.read(MAX_ARCHIVE_BYTES + 1)
            project = extract_project(args.project.name, archive)
            files, warnings = project["files"], project["warnings"]
            runtime = next(item for item in RUNTIMES if item.id == args.runtime)
            choices = [file for file in files if Path(file["path"]).suffix.lower() in runtime.extensions]
            chosen = (normalize_path(args.entrypoint) if args.entrypoint else
                      choices[0]["path"] if len(choices) == 1 else runtime.source_filename)
            file = next((file for file in choices if file["path"] == chosen), None)
            if file is None:
                parser.error("Select a matching relative source path with --entrypoint.")
            name, source = file["path"], file["text"]
        else:
            name, source = args.source.name, read_text(args.source)
    except ProjectError as exc:
        parser.exit(2, str(exc) + "\n")
    except (OSError, ValueError, UnicodeError):
        parser.exit(2, "Could not read bounded source and instructor test files.\n")
    result = run_autograde(args.runtime, name, source, tests, args.timeout, project_files=files)
    if warnings:
        result["project_warnings"] = warnings
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
