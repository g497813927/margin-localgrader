"""Integrity and offline behavior of the explicit Vega setup command."""
import hashlib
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
    def download(command, **_):
        calls.append(command)
        (tmp_path / "weights.bin.part").write_bytes(b"synthetic weights")
        assert not (tmp_path / "weights.bin").exists()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup_vega.subprocess, "run", download)
    setup_vega.install_files(tmp_path, "org/repo", "immutable-sha", manifest())
    assert calls[0][-1] == "https://huggingface.co/org/repo/resolve/immutable-sha/weights.bin?download=true"
    assert "--continue-at" in calls[0]
    assert (tmp_path / "weights.bin").read_bytes() == b"synthetic weights"
    assert not (tmp_path / "weights.bin.part").exists()


def test_corrupt_completed_partial_never_becomes_active(tmp_path):
    (tmp_path / "weights.bin.part").write_bytes(b"corrupted weights")
    with pytest.raises(ValueError, match="checksum"):
        setup_vega.install_files(tmp_path, "repo", "revision", manifest())
    assert not (tmp_path / "weights.bin").exists()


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
    monkeypatch.setattr(type(path), "open", unreadable)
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
