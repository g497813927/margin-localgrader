"""Integrity and offline behavior of the explicit Vega setup command."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from grader import vega_runtime
from scripts import setup_vega


def manifest(content=b"synthetic weights"):
    return {"weights.bin": (len(content), hashlib.sha256(content).hexdigest())}


def test_offline_setup_never_downloads_missing_files(tmp_path, monkeypatch):
    download = Mock()
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError, match="offline verification"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    download.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_offline_verification_rejects_same_size_corruption(tmp_path):
    target = tmp_path / "weights.bin"
    target.write_bytes(b"synthetic weights")
    setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    target.write_bytes(b"corrupted weights")
    with pytest.raises(ValueError, match="checksum"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)


def test_download_uses_immutable_url_and_verifies_before_promotion(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(setup_vega.shutil, "which", lambda _: "/usr/bin/curl")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    def download(command, *, stdout, **_):
        calls.append(command)
        stdout.write(b"synthetic weights")
        stdout.flush()
        assert not (tmp_path / "weights.bin").exists()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    setup_vega.install_files(tmp_path, "org/repo", "immutable-sha", manifest())
    assert calls[0][-1] == "https://huggingface.co/org/repo/resolve/immutable-sha/weights.bin?download=true"
    assert calls[0][calls[0].index("--continue-at") + 1] == "0"
    assert calls[0][calls[0].index("--output") + 1] == "-"
    assert "--retry" not in calls[0]
    assert (tmp_path / "weights.bin").read_bytes() == b"synthetic weights"
    assert not (tmp_path / "weights.bin.part").exists()


def test_corrupt_completed_partial_never_becomes_active(tmp_path):
    (tmp_path / "weights.bin.part").write_bytes(b"corrupted weights")
    with pytest.raises(ValueError, match="checksum"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert not (tmp_path / "weights.bin").exists()
    assert not (tmp_path / "weights.bin.part").exists()
    retained = list(tmp_path.glob(".vega-corrupt-*/weights.bin.part"))
    assert len(retained) == 1 and retained[0].read_bytes() == b"corrupted weights"


def test_reader_name_must_match_calibrated_port(tmp_path):
    with pytest.raises(ValueError, match="Qwen3.5-0.8B"):
        vega_runtime.verify_local_files(tmp_path, tmp_path / "arbitrary-reader")


def test_refusing_setup_consent_performs_no_download_or_writes(tmp_path, monkeypatch):
    install = Mock()
    monkeypatch.setattr(setup_vega, "install_files", install)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(SystemExit) as stopped:
        setup_vega.main(["--model-dir", str(tmp_path / "vega"), "--reader-dir", str(tmp_path / "Qwen3.5-0.8B")])
    assert stopped.value.code == 0
    install.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_offline_main_does_not_prompt_or_download(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Offline setup must not prompt"))
    download = Mock()
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(SystemExit) as stopped:
        setup_vega.main(["--offline", "--model-dir", str(tmp_path / "vega"), "--reader-dir", str(tmp_path / "Qwen3.5-0.8B")])
    assert stopped.value.code == 1
    download.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("offline", [False, True])
def test_complete_partial_promotes_without_free_space_or_download(tmp_path, monkeypatch, offline):
    (tmp_path / "weights.bin.part").write_bytes(b"synthetic weights")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: pytest.fail("Completed file needs no space reserve"))
    monkeypatch.setattr(setup_vega.subprocess, "run", lambda *_a, **_k: pytest.fail("Completed file needs no download"))
    setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=offline)
    assert (tmp_path / "weights.bin").read_bytes() == b"synthetic weights"
    assert not (tmp_path / "weights.bin.part").exists()


def test_unfinished_partial_still_reserves_download_space(tmp_path, monkeypatch):
    (tmp_path / "weights.bin.part").write_bytes(b"syn")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    monkeypatch.setattr(setup_vega.subprocess, "run", lambda *_a, **_k: pytest.fail("Insufficient space must block download"))
    with pytest.raises(ValueError, match="Insufficient disk space"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())


@pytest.mark.parametrize("filename", ["engine.safetensors", "engine.safetensors.part"])
@pytest.mark.parametrize("content", [b"bad", b"corrupted weights"])
def test_corruption_identifies_public_filename_and_recovery_without_private_path(tmp_path, filename, content):
    private = tmp_path / "PRIVATE_LOCAL_DIRECTORY"
    private.mkdir()
    path = private / filename
    path.write_bytes(content)
    with pytest.raises(ValueError) as error:
        vega_runtime.verify_file(path, next(iter(manifest().values())))
    message = str(error.value)
    assert filename in message and "Move the corrupt target or .part file aside" in message
    assert "python scripts/setup_vega.py" in message
    assert "PRIVATE_LOCAL_DIRECTORY" not in message and str(tmp_path) not in message


def test_arbitrary_filename_and_read_error_are_not_exposed(tmp_path, monkeypatch):
    path = tmp_path / "PRIVATE_FILENAME"
    path.write_bytes(b"synthetic weights")
    def unreadable(*_a, **_k):
        raise OSError("PRIVATE_OS_ERROR")
    monkeypatch.setattr(vega_runtime.os, "open", unreadable)
    with pytest.raises(ValueError) as error:
        vega_runtime.verify_file(path, next(iter(manifest().values())))
    assert "PRIVATE" not in str(error.value)
    assert "could not be read" in str(error.value)


def test_complete_partials_do_not_prompt_for_download_permission(tmp_path, monkeypatch):
    model = tmp_path / "vega"
    reader = tmp_path / "Qwen3.5-0.8B"
    for directory in (model, reader):
        directory.mkdir()
        (directory / "weights.bin.part").write_bytes(b"synthetic weights")
    monkeypatch.setattr(setup_vega, "MODEL_FILES", manifest())
    monkeypatch.setattr(setup_vega, "READER_FILES", manifest())
    monkeypatch.setattr(setup_vega, "verify_local_files", Mock())
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("No download is needed"))
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: pytest.fail("No space reserve needed"))
    setup_vega.main(["--model-dir", str(model), "--reader-dir", str(reader)])
    assert all((directory / "weights.bin").is_file() for directory in (model, reader))


@pytest.mark.parametrize("content", [b"short", b"larger than the pinned file size"])
def test_incomplete_or_oversized_partials_are_never_quarantined(tmp_path, content):
    partial = tmp_path / "weights.bin.part"
    partial.write_bytes(content)
    with pytest.raises(ValueError):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    assert partial.read_bytes() == content
    assert not list(tmp_path.glob(".vega-corrupt-*"))


def test_corrupt_final_file_is_never_quarantined_or_overwritten(tmp_path):
    final = tmp_path / "weights.bin"
    final.write_bytes(b"corrupted weights")
    with pytest.raises(vega_runtime.ChecksumMismatch):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert final.read_bytes() == b"corrupted weights"
    assert not list(tmp_path.glob(".vega-corrupt-*"))


def test_repeated_corrupt_partials_use_distinct_quarantines(tmp_path):
    partial = tmp_path / "weights.bin.part"
    for content in (b"corrupted weights", b"different weights"):
        partial.write_bytes(content)
        with pytest.raises(ValueError, match="retained"):
            setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    retained = list(tmp_path.glob(".vega-corrupt-*/weights.bin.part"))
    assert len(retained) == 2
    assert {path.read_bytes() for path in retained} == {b"corrupted weights", b"different weights"}
    assert not partial.exists()


@pytest.mark.parametrize("failure", ["mkdir", "rename"])
def test_quarantine_failure_retains_original_and_sanitizes_error(tmp_path, monkeypatch, failure):
    partial = tmp_path / "engine.safetensors.part"
    partial.write_bytes(b"corrupted weights")
    def fail(*_a, **_k):
        raise OSError("PRIVATE_DIRECTORY_OR_OPERATING_SYSTEM_ERROR")
    if failure == "mkdir":
        monkeypatch.setattr(setup_vega.tempfile, "mkdtemp", fail)
    else:
        monkeypatch.setattr(type(partial), "rename", fail)
    with pytest.raises(ValueError) as error:
        setup_vega.install_files(tmp_path, "repo", "revision", {"engine.safetensors": next(iter(manifest().values()))})
    message = str(error.value)
    assert "engine.safetensors.part" in message and "move it aside manually" in message
    assert "PRIVATE" not in message and str(tmp_path) not in message
    assert partial.read_bytes() == b"corrupted weights"
    assert not list(tmp_path.glob(".vega-corrupt-*"))


def test_retry_after_quarantine_requires_consent_then_downloads_fresh(tmp_path, monkeypatch):
    model, reader = tmp_path / "vega", tmp_path / "Qwen3.5-0.8B"
    model.mkdir()
    reader.mkdir()
    (model / "weights.bin.part").write_bytes(b"corrupted weights")
    (reader / "weights.bin").write_bytes(b"synthetic weights")
    monkeypatch.setattr(setup_vega, "MODEL_FILES", manifest())
    monkeypatch.setattr(setup_vega, "READER_FILES", manifest())
    monkeypatch.setattr(setup_vega, "verify_local_files", Mock())
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("Complete partial verification needs no download consent"))
    download = Mock()
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    args = ["--model-dir", str(model), "--reader-dir", str(reader)]
    with pytest.raises(SystemExit) as stopped:
        setup_vega.main(args)
    assert stopped.value.code == 1
    download.assert_not_called()
    assert not (model / "weights.bin.part").exists()
    retained = next(model.glob(".vega-corrupt-*/weights.bin.part"))
    consent = Mock(return_value="no")
    monkeypatch.setattr("builtins.input", consent)
    with pytest.raises(SystemExit) as stopped:
        setup_vega.main(args)
    assert stopped.value.code == 0
    consent.assert_called_once()
    download.assert_not_called()
    assert retained.read_bytes() == b"corrupted weights"
    monkeypatch.setattr("builtins.input", lambda *_: "yes")
    monkeypatch.setattr(setup_vega.shutil, "which", lambda _: "/usr/bin/curl")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    def fresh_download(command, *, stdout, **_):
        assert stdout.tell() == 0
        assert command[command.index("--continue-at") + 1] == "0"
        stdout.write(b"synthetic weights")
        stdout.flush()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup_vega.subprocess, "run", fresh_download)
    setup_vega.main(args)
    assert (model / "weights.bin").read_bytes() == b"synthetic weights"
    assert retained.read_bytes() == b"corrupted weights"


def symlink_or_skip(link, target):
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks is unavailable on this test host")


@pytest.mark.parametrize("suffix", ["", ".part"])
@pytest.mark.parametrize("target_exists", [False, True])
def test_existing_and_dangling_file_symlinks_never_reach_download(tmp_path, monkeypatch, suffix, target_exists):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    outside = tmp_path / "outside"
    if target_exists:
        outside.write_bytes(b"KEEP")
    symlink_or_skip(model_dir / ("weights.bin" + suffix), outside)
    download = Mock()
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError, match="regular file"):
        setup_vega.install_files(model_dir, "repo", "revision", manifest())
    download.assert_not_called()
    assert outside.read_bytes() == b"KEEP" if target_exists else not outside.exists()


def test_hardlinked_partial_never_reaches_download(tmp_path, monkeypatch):
    import os
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"KEEP")
    os.link(outside, model_dir / "weights.bin.part")
    download = Mock()
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError, match="hard links"):
        setup_vega.install_files(model_dir, "repo", "revision", manifest())
    assert outside.read_bytes() == b"KEEP"
    download.assert_not_called()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("no_follow_available", [False, True])
def test_link_swap_during_open_cannot_redirect_writes(tmp_path, monkeypatch, existing, no_follow_available):
    import os
    outside = tmp_path / "outside"
    outside.write_bytes(b"KEEP")
    partial = tmp_path / "weights.bin.part"
    probe = tmp_path / "symlink-probe"
    symlink_or_skip(probe, outside)
    probe.unlink()
    if existing:
        partial.write_bytes(b"syn")
    if not no_follow_available:
        monkeypatch.delattr(setup_vega.os, "O_NOFOLLOW", raising=False)
    original_open = os.open
    def swapped_open(path, flags, *args, **kwargs):
        if Path(path) == partial:
            if partial.exists():
                partial.unlink()
            partial.symlink_to(outside)
        return original_open(path, flags, *args, **kwargs)
    monkeypatch.setattr(setup_vega.os, "open", swapped_open)
    download = Mock()
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert outside.read_bytes() == b"KEEP"
    download.assert_not_called()


def test_path_swap_after_open_keeps_stdout_on_original_file(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.write_bytes(b"KEEP")
    partial = tmp_path / "weights.bin.part"
    partial.write_bytes(b"syn")
    probe = tmp_path / "symlink-probe"
    symlink_or_skip(probe, outside)
    probe.unlink()
    monkeypatch.setattr(setup_vega.shutil, "which", lambda _: "/mock/curl")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    def download(command, *, stdout, **_):
        assert command[command.index("--continue-at") + 1] == "3"
        # Windows may deny renaming open handles. That denial itself prevents
        # redirection; the portable pre-open race tests above cover that host.
        try:
            partial.rename(tmp_path / "held-original")
        except PermissionError:
            pytest.skip("This host locks open files against path replacement")
        partial.symlink_to(outside)
        stdout.write(b"thetic weights")
        stdout.flush()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert outside.read_bytes() == b"KEEP"
    assert (tmp_path / "held-original").read_bytes() == b"synthetic weights"
    assert not (tmp_path / "weights.bin").exists()


def test_interrupted_stdout_download_resumes_exactly_from_retained_bytes(tmp_path, monkeypatch):
    partial = tmp_path / "weights.bin.part"
    partial.write_bytes(b"syn")
    monkeypatch.setattr(setup_vega.shutil, "which", lambda _: "/mock/curl")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    offsets = []
    def download(command, *, stdout, **_):
        offset = int(command[command.index("--continue-at") + 1])
        offsets.append(offset)
        assert stdout.tell() == offset
        stdout.write(b"thet" if len(offsets) == 1 else b"ic weights")
        stdout.flush()
        return SimpleNamespace(returncode=18 if len(offsets) == 1 else 0)
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError, match="resume"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert partial.read_bytes() == b"synthet"
    setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert offsets == [3, 7]
    assert (tmp_path / "weights.bin").read_bytes() == b"synthetic weights"
    assert not partial.exists()


def test_final_path_that_appears_during_transfer_is_not_overwritten(tmp_path, monkeypatch):
    final = tmp_path / "weights.bin"
    monkeypatch.setattr(setup_vega.shutil, "which", lambda _: "/mock/curl")
    monkeypatch.setattr(setup_vega.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    def download(command, *, stdout, **_):
        final.write_bytes(b"KEEP")
        stdout.write(b"synthetic weights")
        stdout.flush()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    with pytest.raises(ValueError, match="appeared during setup"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert final.read_bytes() == b"KEEP"
    assert (tmp_path / "weights.bin.part").read_bytes() == b"synthetic weights"


def test_windows_reparse_point_is_rejected_even_when_marked_regular(tmp_path, monkeypatch):
    import stat
    path = tmp_path / "weights.bin.part"
    path.write_bytes(b"KEEP")
    original = Path.lstat
    def reparse(current, *args, **kwargs):
        if current == path:
            return SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_nlink=1, st_file_attributes=0x400)
        return original(current, *args, **kwargs)
    monkeypatch.setattr(Path, "lstat", reparse)
    with pytest.raises(ValueError, match="regular file"):
        setup_vega.checked_file_stat(path)
    assert path.read_bytes() == b"KEEP"


def test_unsafe_file_open_error_is_sanitized(tmp_path, monkeypatch):
    def denied(*_args, **_kwargs):
        raise OSError("PRIVATE_LOCAL_PATH")
    monkeypatch.setattr(setup_vega.os, "open", denied)
    with pytest.raises(ValueError) as error:
        with setup_vega.open_setup_file(tmp_path / "engine.safetensors.part", writable=True):
            pytest.fail("Unsafe open must fail before yielding a handle")
    assert "PRIVATE" not in str(error.value) and str(tmp_path) not in str(error.value)
    assert "engine.safetensors.part" in str(error.value)


def test_destination_created_at_atomic_publication_is_not_overwritten(tmp_path, monkeypatch):
    import os
    partial, target = tmp_path / "weights.bin.part", tmp_path / "weights.bin"
    partial.write_bytes(b"synthetic weights")
    link = os.link
    def race(source, destination, **kwargs):
        if Path(destination) == target:
            target.write_bytes(b"KEEP CONCURRENT DESTINATION")
        return link(source, destination, **kwargs)
    monkeypatch.setattr(setup_vega.os, "link", race)
    with pytest.raises(ValueError, match="appeared during setup"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    assert target.read_bytes() == b"KEEP CONCURRENT DESTINATION"
    assert partial.read_bytes() == b"synthetic weights"
    assert partial.stat().st_nlink == 1
    assert not list(tmp_path.glob(".vega-promote-*"))


def test_source_replaced_before_staging_is_never_published(tmp_path, monkeypatch):
    import os
    partial, target = tmp_path / "weights.bin.part", tmp_path / "weights.bin"
    partial.write_bytes(b"synthetic weights")
    link = os.link
    def race(source, destination, **kwargs):
        if Path(source) == partial:
            partial.rename(tmp_path / "original")
            partial.write_bytes(b"KEEP REPLACEMENT")
        return link(source, destination, **kwargs)
    monkeypatch.setattr(setup_vega.os, "link", race)
    with pytest.raises(ValueError, match="changed during setup"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    assert not target.exists()
    assert partial.read_bytes() == b"KEEP REPLACEMENT"
    assert (tmp_path / "original").read_bytes() == b"synthetic weights"
    assert not list(tmp_path.glob(".vega-promote-*"))


def test_source_replaced_after_staging_is_not_deleted_and_publication_rolls_back(tmp_path, monkeypatch):
    import os
    partial, target = tmp_path / "weights.bin.part", tmp_path / "weights.bin"
    partial.write_bytes(b"synthetic weights")
    link = os.link
    def race(source, destination, **kwargs):
        result = link(source, destination, **kwargs)
        if Path(destination) == target:
            partial.rename(tmp_path / "original")
            partial.write_bytes(b"KEEP REPLACEMENT")
        return result
    monkeypatch.setattr(setup_vega.os, "link", race)
    with pytest.raises(ValueError):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    assert not target.exists()
    assert partial.read_bytes() == b"KEEP REPLACEMENT"
    assert (tmp_path / "original").read_bytes() == b"synthetic weights"
    assert not list(tmp_path.glob(".vega-promote-*"))


def test_destination_replaced_after_publication_is_never_removed_by_rollback(tmp_path, monkeypatch):
    import os
    partial, target = tmp_path / "weights.bin.part", tmp_path / "weights.bin"
    partial.write_bytes(b"synthetic weights")
    link = os.link
    def race(source, destination, **kwargs):
        result = link(source, destination, **kwargs)
        if Path(destination) == target:
            target.unlink()
            target.write_bytes(b"KEEP NEW DESTINATION")
        return result
    monkeypatch.setattr(setup_vega.os, "link", race)
    with pytest.raises(ValueError):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    assert target.read_bytes() == b"KEEP NEW DESTINATION"
    assert partial.read_bytes() == b"synthetic weights"
    assert partial.stat().st_nlink == 1
    assert not list(tmp_path.glob(".vega-promote-*"))


@pytest.mark.parametrize("step", ["stage", "publish"])
def test_unsupported_hardlink_preserves_partial_and_sanitizes_failure(tmp_path, monkeypatch, step):
    import os
    partial, target = tmp_path / "engine.safetensors.part", tmp_path / "engine.safetensors"
    partial.write_bytes(b"synthetic weights")
    link = os.link
    def fail(source, destination, **kwargs):
        if (Path(destination) == target) == (step == "publish"):
            raise OSError("PRIVATE FILESYSTEM PATH")
        return link(source, destination, **kwargs)
    monkeypatch.setattr(setup_vega.os, "link", fail)
    with pytest.raises(ValueError) as error:
        setup_vega.install_files(tmp_path, "repo", "revision", {"engine.safetensors": next(iter(manifest().values()))}, offline=True)
    assert "hard-link support" in str(error.value)
    assert "PRIVATE" not in str(error.value) and str(tmp_path) not in str(error.value)
    assert partial.read_bytes() == b"synthetic weights"
    assert partial.stat().st_nlink == 1
    assert not target.exists()
    assert not list(tmp_path.glob(".vega-promote-*"))


@pytest.mark.parametrize("concurrent_destination", [False, True])
def test_hardlink_without_follow_symlinks_keyword_is_atomic(tmp_path, monkeypatch, concurrent_destination):
    import os
    partial, target = tmp_path / "weights.bin.part", tmp_path / "weights.bin"
    partial.write_bytes(b"synthetic weights")
    native_link = os.link
    calls = []
    # Match a platform whose os.link rejects follow_symlinks as a keyword.
    def platform_link(source, destination):
        calls.append((Path(source), Path(destination)))
        if concurrent_destination and Path(destination) == target:
            target.write_bytes(b"KEEP CONCURRENT DESTINATION")
        return native_link(source, destination)
    monkeypatch.setattr(setup_vega, "LINK_SUPPORTS_NOFOLLOW", False)
    monkeypatch.setattr(setup_vega.os, "link", platform_link)
    if concurrent_destination:
        with pytest.raises(ValueError, match="appeared during setup"):
            setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
        assert partial.read_bytes() == b"synthetic weights"
        assert target.read_bytes() == b"KEEP CONCURRENT DESTINATION"
    else:
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
        assert not partial.exists()
        assert target.read_bytes() == b"synthetic weights"
        assert target.stat().st_nlink == 1
    assert len(calls) == 2
    assert not list(tmp_path.glob(".vega-promote-*"))


def test_mutation_after_initial_hash_is_rejected_before_publication(tmp_path, monkeypatch):
    import os
    partial, target = tmp_path / "weights.bin.part", tmp_path / "weights.bin"
    partial.write_bytes(b"synthetic weights")
    native_link = os.link
    def mutate_after_staging(source, destination, **kwargs):
        result = native_link(source, destination, **kwargs)
        if Path(source) == partial:
            # The name and inode are unchanged, so only a fresh digest catches it.
            partial.write_bytes(b"corrupted weights")
        return result
    monkeypatch.setattr(setup_vega.os, "link", mutate_after_staging)
    with pytest.raises(vega_runtime.ChecksumMismatch):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest(), offline=True)
    assert not target.exists()
    assert partial.read_bytes() == b"corrupted weights"
    assert partial.stat().st_nlink == 1
    assert not list(tmp_path.glob(".vega-promote-*"))
