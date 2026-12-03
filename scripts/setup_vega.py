#!/usr/bin/env python3
"""Explicit one-time pinned Vega/reader download; never reads grading data."""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grader.vega_runtime import (ChecksumMismatch, DEFAULT_MODEL_DIR, DEFAULT_READER_DIR, MODEL_FILES,
                                 READER_FILES, READER_REPOSITORY, READER_REVISION,
                                 REPOSITORY, REVISION, setup_file_label, verify_local_files)

# Capture the platform capability before tests or callers wrap os.link.
LINK_SUPPORTS_NOFOLLOW = os.link in os.supports_follow_symlinks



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


def checked_file_stat(path, *, missing_ok=False, allowed_links=(1,)):
    """Do not follow file-level links; an explicitly selected root may be linked."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise ValueError(f"{setup_file_label(path)} is missing; rerun setup.") from None
    except OSError:
        raise ValueError(f"{setup_file_label(path)} could not be inspected; check local file access.") from None
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink not in allowed_links
            or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
        raise ValueError(f"{setup_file_label(path)} must be a regular file without symbolic or hard links. "
                         "Move the linked or special entry aside before rerunning setup.")
    return info


def assert_file_identity(path, info, *, allowed_links=(1,)):
    current = checked_file_stat(path, allowed_links=allowed_links)
    if not os.path.samestat(current, info):
        raise ValueError(f"{setup_file_label(path)} changed during setup; no replacement will be promoted. "
                         "Check the local entry before rerunning setup.")


@contextmanager
def open_setup_file(path, *, writable=False, allowed_links=(1,)):
    """Hold one verified regular-file descriptor throughout download and hashing."""
    initial = checked_file_stat(path, missing_ok=writable, allowed_links=allowed_links)
    flags = os.O_RDWR if writable else os.O_RDONLY
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if initial is None:
        flags |= os.O_CREAT | os.O_EXCL
    descriptor = None
    try:
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "r+b" if writable else "rb") as stream:
            descriptor = None  # The stream now owns the descriptor.
            opened = os.fstat(stream.fileno())
            if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink not in allowed_links
                    or getattr(opened, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
                raise ValueError(f"{setup_file_label(path)} must be an unlinked regular setup file.")
            if initial is not None and not os.path.samestat(initial, opened):
                raise ValueError(f"{setup_file_label(path)} changed while opening; rerun setup after checking the entry.")
            assert_file_identity(path, opened, allowed_links=allowed_links)
            yield stream
    except OSError:
        raise ValueError(f"{setup_file_label(path)} could not be safely opened or processed. "
                         "Check local file access and rerun setup.") from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


def verify_open_file(stream, path, expected, *, allowed_links=(1,)):
    size, digest = expected
    info = os.fstat(stream.fileno())
    assert_file_identity(path, info, allowed_links=allowed_links)
    if info.st_size != size:
        raise ValueError(f"{setup_file_label(path)} is incomplete; rerun setup to resume the retained partial.")
    stream.seek(0)
    hasher = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        hasher.update(chunk)
    assert_file_identity(path, info, allowed_links=allowed_links)
    if hasher.hexdigest() != digest:
        raise ChecksumMismatch(f"{setup_file_label(path)} checksum mismatch. "
                               "Move the corrupt file aside before rerunning setup.")
    return info



def remove_own_link(path, verified):
    """Best-effort rollback; never remove an entry replaced by another inode."""
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and os.path.samestat(info, verified):
            path.unlink()
    except OSError:
        pass



def link_no_clobber(source, target):
    # Windows can provide atomic hard links without the follow_symlinks keyword.
    # The staged inode and source entry are still checked before publication.
    if LINK_SUPPORTS_NOFOLLOW:
        os.link(source, target, follow_symlinks=False)
    else:
        os.link(source, target)


def promote_verified_partial(partial, target, verified, expected):
    """Pin the verified inode before atomic, no-clobber publication."""
    assert_file_identity(partial, verified)
    published = False
    source_removed = False
    try:
        # A same-filesystem hard link costs no second copy of the model. The
        # private staging name prevents a source-name swap from being published
        # before its identity can be checked. No link operation replaces a name.
        with tempfile.TemporaryDirectory(prefix=".vega-promote-", dir=partial.parent) as folder:
            staged = Path(folder) / "verified.part"
            link_no_clobber(partial, staged)
            assert_file_identity(staged, verified, allowed_links=(2,))
            # Recheck bytes through this pinned staged inode immediately before
            # publication. Only this private, owned pair permits two hard links.
            with open_setup_file(staged, allowed_links=(2,)) as stream:
                verify_open_file(stream, staged, expected, allowed_links=(2,))
            assert_file_identity(staged, verified, allowed_links=(2,))
            assert_file_identity(partial, verified, allowed_links=(2,))
            try:
                link_no_clobber(staged, target)
            except FileExistsError:
                raise ValueError(f"{setup_file_label(target)} appeared during setup; "
                                 "the existing destination and verified partial were retained.") from None
            published = True
            assert_file_identity(target, verified, allowed_links=(3,))
            assert_file_identity(partial, verified, allowed_links=(3,))
            partial.unlink()
            source_removed = True
        assert_file_identity(target, verified)
    except (OSError, NotImplementedError):
        if published and not source_removed:
            remove_own_link(target, verified)
        raise ValueError(f"{setup_file_label(partial)} could not be safely promoted without replacing an existing file. "
                         "Check local file access and hard-link support, then rerun setup. No weight copy was made.") from None
    except ValueError:
        if published and not source_removed:
            remove_own_link(target, verified)
        raise


def install_files(directory, repository, revision, manifest, offline=False):
    """Only promote completely downloaded, hash-verified files into use."""
    for name, expected in manifest.items():
        path = directory / name
        if checked_file_stat(path, missing_ok=True) is not None:
            with open_setup_file(path) as stream:
                verify_open_file(stream, path, expected)
            continue
        partial = directory / (name + ".part")
        initial = checked_file_stat(partial, missing_ok=True)
        if initial is None and offline:
            raise ValueError("Vega setup is incomplete; offline verification cannot download missing files.")
        if initial is None:
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError:
                raise ValueError("The local model directory could not be prepared; check local file access.") from None
        opened = None
        try:
            with open_setup_file(partial, writable=True) as stream:
                opened = os.fstat(stream.fileno())
                size, present = expected[0], opened.st_size
                if present > size:
                    raise ValueError(f"{setup_file_label(partial)} is larger than the pinned release. "
                                     "Move the corrupt partial aside, then rerun python scripts/setup_vega.py.")
                if present < size:
                    if offline:
                        raise ValueError("Vega setup is incomplete; offline verification cannot download missing files.")
                    if shutil.disk_usage(directory).free < size - present + 100 * 1024 * 1024:
                        raise ValueError("Insufficient disk space for the remaining Vega setup files.")
                    curl = shutil.which("curl")
                    if not curl:
                        raise ValueError("Install curl before running the explicit setup download.")
                    print(f"Downloading {repository}/{name} ({size:,} bytes).", flush=True)
                    url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}?download=true"
                    stream.seek(present)
                    assert_file_identity(partial, opened)
                    completed = subprocess.run([
                        curl, "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
                        "--connect-timeout", "30", "--max-time", "21600",
                        "--speed-time", "120", "--speed-limit", "1024",
                        "--max-filesize", str(size), "--continue-at", str(present), "--output", "-", url,
                    ], stdout=stream, check=False)
                    assert_file_identity(partial, opened)
                    if completed.returncode:
                        raise ValueError("Download did not finish; run setup again to resume the retained .part file.")
                verify_open_file(stream, partial, expected)
        except ChecksumMismatch:
            # Windows cannot rename an open file. Identity is checked again
            # after closing; never quarantine an entry swapped into its place.
            assert_file_identity(partial, opened)
            folder = quarantine_partial(partial)
            raise ValueError(f"{setup_file_label(partial)} checksum mismatch. The corrupt partial was retained "
                             f"in {folder} beside the model files. Rerun python scripts/setup_vega.py "
                             "and approve a fresh download; no replacement was downloaded automatically.") from None
        promote_verified_partial(partial, path, opened, expected)


def download_needed(directory, manifest):
    for name, expected in manifest.items():
        if checked_file_stat(directory / name, missing_ok=True) is not None:
            continue
        partial = checked_file_stat(directory / (name + ".part"), missing_ok=True)
        if partial is None or partial.st_size < expected[0]:
            return True
    return False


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
    try:
        needs_download = download_needed(model_dir, MODEL_FILES) or download_needed(reader_dir, READER_FILES)
    except ValueError as exc:
        parser.exit(1, str(exc) + "\n")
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
    except ValueError as exc:
        parser.exit(1, str(exc) + "\n")
    except OSError:
        parser.exit(1, "Local setup file access failed. Check the selected model directories and retry.\n")
    print("Vega and its calibrated Qwen3.5-0.8B reader are complete and SHA-256 verified.")
    print("Start scripts/run_vega.py separately. Runtime never downloads files.")


if __name__ == "__main__":
    main()
