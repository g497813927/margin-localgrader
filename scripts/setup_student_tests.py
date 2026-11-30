#!/usr/bin/env python3
"""Explicit, consent-gated setup downloads for the optional local student-test images."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grader import autograde

IMAGES = {
    "java": ("margin-student-java:1", ROOT / "runtimes" / "student-java", None),
    "maven": ("margin-student-maven:1", ROOT / "runtimes", ROOT / "runtimes" / "student-maven" / "Dockerfile"),
    "gradle": ("margin-student-gradle:1", ROOT / "runtimes", ROOT / "runtimes" / "student-gradle" / "Dockerfile"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Allow setup to download selected build tools, JUnit/JaCoCo packages, and missing base images")
    parser.add_argument("--yes", action="store_true", help="Confirm download permission already obtained from the machine owner")
    parser.add_argument("--runtime", choices=["all", *IMAGES], default="java")
    args = parser.parse_args(argv)
    if not args.download:
        parser.error("No downloads started. Obtain permission, then rerun with --download.")
    if not args.yes:
        try:
            answer = input("Download packages and build the local student-test images? Type yes to allow: ")
        except (EOFError, KeyboardInterrupt):
            return 1
        if answer.strip().lower() != "yes":
            print("Cancelled; no downloads started.")
            return 1
    selected = IMAGES if args.runtime == "all" else {args.runtime: IMAGES[args.runtime]}
    try:
        with tempfile.TemporaryDirectory(prefix="margin-student-test-setup-") as directory:
            base = autograde._base(directory)  # Same local-only Docker endpoint guard.
            autograde._engine(base)
            for tag, context, dockerfile in selected.values():
                # Context contains only bundled tool manifests and trusted seed fixtures.
                # No submitted build file, user cache, or host settings enter setup.
                command = [*base, "build", "--pull=false", "--tag", tag]
                if dockerfile is not None:
                    command += ["--file", str(dockerfile)]
                subprocess.run([*command, str(context)],
                               env=autograde._environment(), check=True)
    except (autograde.AutogradeError, OSError, subprocess.CalledProcessError):
        print("Student-test runtime setup failed. Check local Docker and the setup download connection.", file=sys.stderr)
        return 1
    print("Local student-test images are ready. Refresh runtimes in Margin; student-test runs have no network access.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
