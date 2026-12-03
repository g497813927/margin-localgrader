#!/usr/bin/env python3
"""Explicit one-time pinned Vega/reader download; never reads grading data."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grader.vega_runtime import (ChecksumMismatch, DEFAULT_MODEL_DIR, DEFAULT_READER_DIR, MODEL_FILES,
                                 READER_FILES, READER_REPOSITORY, READER_REVISION,
                                 REPOSITORY, REVISION, setup_file_label, verify_file, verify_local_files)



def quarantine_partial(partial):
    """Retain a confirmed corrupt partial in a new private directory beside it."""
    quarantine = None
    try:
        # mkdtemp exclusively creates a fresh directory; the destination cannot
        # overwrite a previous quarantined file, even after repeated failures.
        quarantine = Path(tempfile.mkdtemp(prefix=".vega-corrupt-", dir=partial.parent))
        partial.rename(quarantine / partial.name)
    except OSError:
        if quarantine is not None:
            try:
                quarantine.rmdir()
            except OSError:
                pass
        raise ValueError(f"{setup_file_label(partial)} checksum mismatch. The corrupt partial could not be "
                         "quarantined; move it aside manually, then rerun python scripts/setup_vega.py. "
                         "No replacement was downloaded.") from None
    return quarantine.name


def install_files(directory, repository, revision, manifest, offline=False):
    """Only promote completely downloaded, hash-verified files into use."""
    for name, expected in manifest.items():
        path = directory / name
        if path.is_file():
            verify_file(path, expected)
            continue
        partial = directory / (name + ".part")
        size = expected[0]
        present = partial.stat().st_size if partial.exists() else 0
        if present > size:
            raise ValueError(f"{setup_file_label(partial)} is larger than the pinned release. Move the corrupt target or .part file aside, then rerun python scripts/setup_vega.py.")
        if present < size:
            if offline:
                raise ValueError("Vega setup is incomplete; offline verification cannot download missing files.")
            directory.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(directory).free < size - present + 100 * 1024 * 1024:
                raise ValueError("Insufficient disk space for the remaining Vega setup files.")
            curl = shutil.which("curl")
            if not curl:
                raise ValueError("Install curl before running the explicit setup download.")
            print(f"Downloading {repository}/{name} ({size:,} bytes).", flush=True)
            url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}?download=true"
            completed = subprocess.run([
                curl, "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
                "--connect-timeout", "30", "--max-time", "21600", "--retry", "2",
                "--retry-max-time", "21600", "--speed-time", "120", "--speed-limit", "1024",
                "--max-filesize", str(size), "--continue-at", "-", "--output", str(partial), url,
            ], check=False)
            if completed.returncode:
                raise ValueError("Download did not finish; run setup again to resume the retained .part file.")
        try:
            verify_file(partial, expected)
        except ChecksumMismatch:
            folder = quarantine_partial(partial)
            raise ValueError(f"{setup_file_label(partial)} checksum mismatch. The corrupt partial was retained "
                             f"in {folder} beside the model files. Rerun python scripts/setup_vega.py "
                             "and approve a fresh download; no replacement was downloaded automatically.") from None
        partial.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reader-dir", type=Path, default=DEFAULT_READER_DIR)
    parser.add_argument("--offline", action="store_true", help="Verify existing local files without network access.")
    parser.add_argument("--yes", action="store_true", help="Confirm setup downloads have already been approved; skip the interactive consent prompt.")
    args = parser.parse_args(argv)
    model_dir, reader_dir = args.model_dir.expanduser().resolve(), args.reader_dir.expanduser().resolve()
    if reader_dir.name != "Qwen3.5-0.8B":
        parser.error("The calibrated reader directory must be named Qwen3.5-0.8B.")
    needs_download = any(not (directory / name).is_file()
                         and (not (directory / (name + ".part")).is_file()
                              or (directory / (name + ".part")).stat().st_size < expected[0])
                         for directory, manifest in ((model_dir, MODEL_FILES), (reader_dir, READER_FILES))
                         for name, expected in manifest.items())
    if needs_download and not args.offline and not args.yes:
        try:
            answer = input("Download the pinned Vega and Qwen3.5-0.8B setup files from Hugging Face (about 1.84 GB total)? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            parser.exit(1, "\nNo download approved. Run interactively or use --yes after obtaining permission.\n")
        if answer.strip().lower() not in {"y", "yes"}:
            parser.exit(0, "No download approved; setup made no changes.\n")
    try:
        install_files(model_dir, REPOSITORY, REVISION, MODEL_FILES, args.offline)
        install_files(reader_dir, READER_REPOSITORY, READER_REVISION, READER_FILES, args.offline)
        verify_local_files(model_dir, reader_dir)
    except KeyboardInterrupt:
        parser.exit(130, "\nSetup stopped. Run it again to resume the retained .part files.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, str(exc) + "\n")
    print("Vega and its calibrated Qwen3.5-0.8B reader are complete and SHA-256 verified.")
    print("Start scripts/run_vega.py separately. Runtime never downloads files.")


if __name__ == "__main__":
    main()
