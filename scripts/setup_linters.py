#!/usr/bin/env python3
"""Explicit, consent-gated setup downloads for the optional local lint images."""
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
    "python": ("margin-lint-python:1", ROOT / "runtimes" / "lint-python"),
    "node": ("margin-lint-node:1", ROOT / "runtimes" / "lint-node"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Allow setup to download linter packages and missing base images")
    parser.add_argument("--yes", action="store_true", help="Confirm download permission already obtained from the machine owner")
    parser.add_argument("--runtime", choices=["all", *IMAGES], default="all")
    args = parser.parse_args(argv)
    if not args.download:
        parser.error("No downloads started. Obtain permission, then rerun with --download.")
    if not args.yes:
        try:
            answer = input("Download packages and build the local lint images? Type yes to allow: ")
        except (EOFError, KeyboardInterrupt):
            return 1
        if answer.strip().lower() != "yes":
            print("Cancelled; no downloads started.")
            return 1
    selected = IMAGES if args.runtime == "all" else {args.runtime: IMAGES[args.runtime]}
    try:
        with tempfile.TemporaryDirectory(prefix="margin-lint-setup-") as directory:
            base = autograde._base(directory)  # Same local-only Docker endpoint guard.
            autograde._engine(base)
            for tag, context in selected.values():
                # Context contains only bundled tool manifests, never submissions.
                subprocess.run([*base, "build", "--pull=false", "--tag", tag, str(context)],
                               env=autograde._environment(), check=True)
    except (autograde.AutogradeError, OSError, subprocess.CalledProcessError):
        print("Linter setup failed. Check local Docker and the setup download connection.", file=sys.stderr)
        return 1
    print("Local lint images are ready. Refresh runtimes in Margin; lint runs have no network access.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
