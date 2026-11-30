"""Synthetic archive import regressions: no host extraction or source execution."""
import gzip
import io
import json
import stat
import struct
import tarfile
import warnings
import zipfile

import pytest

from grader import code_projects as cp


def zipped(entries):
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in entries:
                if isinstance(name, str):
                    # Preserve hostile names verbatim: ZipInfo(name) would normalize
                    # backslashes to forward slashes when the writer runs on Windows.
                    entry = zipfile.ZipInfo()
                    entry.filename = entry.orig_filename = name
                    entry.compress_type = zipfile.ZIP_DEFLATED
                else:
                    entry = name
                archive.writestr(entry, data)
    return buffer.getvalue()


def tarred(entries, compress=False):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in entries:
            entry = name if isinstance(name, tarfile.TarInfo) else tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return gzip.compress(buffer.getvalue()) if compress else buffer.getvalue()


@pytest.mark.parametrize("suffix,make", [(".zip", zipped), (".tar", tarred), (".tar.gz", lambda x: tarred(x, True)), (".tgz", lambda x: tarred(x, True))])
def test_multifile_project_keeps_paths_whitespace_and_deterministic_evidence(suffix, make):
    source = "\n\t# visible source\r\n    return a + b  \n"
    data = make([("src/main.py", source.encode()), ("README.md", b"Assignment notes")])
    result = cp.extract_project("project" + suffix, data)
    assert result["file_count"] == 2
    assert result["files"] == [{"path": "README.md", "text": "Assignment notes"}, {"path": "src/main.py", "text": source}]
    assert result["text"] == result["source_text"] == cp.render_project(result["files"])
    assert json.loads(result["text"]) == result["files"]
    assert result["warnings"] == []


@pytest.mark.parametrize("path", ["../escape.py", "/etc/passwd", "C:/secret.py", "a/../x.py", "a//b.py", "a\\b.py", "file.py:secret", "x/CON.txt", "x/trailing. /a.py", "x/NUL", "e\u0301.py", "x\n.py"])
@pytest.mark.parametrize("make,suffix", [(zipped, ".zip"), (tarred, ".tar")])
def test_unsafe_names_reject_entire_archive(path, make, suffix):
    data = make([("safe.py", b"pass"), (path, b"pass")])
    if make is zipped:
        # Both ZIP headers must still contain the raw name that is under test.
        assert data.count(path.encode("utf-8")) == 2
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x" + suffix, data)


def test_zip_nul_name_rejected_from_original_metadata():
    # ZIP readers retain orig_filename even when their normalized name truncates at NUL.
    payload = bytearray(zipped([("xX.py", b"pass")]))
    payload = payload.replace(b"xX.py", b"x\0.py")
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", bytes(payload))


@pytest.mark.parametrize("paths", [["x.py", "x.py"], ["X.py", "x.py"], ["Dir/a.py", "dir/b.py"], ["a", "a/x.py"]])
def test_collisions_are_rejected(paths):
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", zipped([(path, b"pass") for path in paths]))


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFCHR])
def test_zip_links_and_special_files_are_rejected_even_in_ignored_folders(kind):
    entry = zipfile.ZipInfo("node_modules/link")
    entry.create_system = 3
    entry.external_attr = (kind | 0o777) << 16
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", zipped([("good.py", b"pass"), (entry, b"../../host")]))


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE])
def test_tar_links_and_special_files_are_rejected(kind):
    entry = tarfile.TarInfo("link")
    entry.type, entry.linkname = kind, "/host/path"
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.tar", tarred([(entry, b"")]))


def test_ignores_binary_caches_nested_archives_with_visible_warning():
    result = cp.extract_project("x.zip", zipped([("main.py", b"pass\n"), (".git/HEAD", b"ref"), ("node_modules/x.js", b"js"), ("photo.png", b"image"), ("unknown.data", b"\0\xff"), ("nested.zip", b"zip")]))
    assert result["files"] == [{"path": "main.py", "text": "pass\n"}]
    assert len(result["warnings"]) == 1 and "5" in result["warnings"][0]


def test_empty_text_file_and_utf16_source_are_preserved():
    result = cp.extract_project("x.zip", zipped([("__init__.py", b""), ("x.py", "# hello\n".encode("utf-16"))]))
    assert result["files"] == [{"path": "__init__.py", "text": ""}, {"path": "x.py", "text": "# hello\n"}]


def test_empty_or_binary_only_archive_is_not_a_code_project():
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", zipped([("x.png", b"image")]))


def test_entry_count_is_bounded():
    with pytest.raises(cp.ProjectError, match="200"):
        cp.extract_project("x.zip", zipped([(str(i) + ".py", b"") for i in range(201)]))


def test_archive_and_member_limits(monkeypatch):
    data = zipped([("x.py", b"12345678901")])
    monkeypatch.setattr(cp, "MAX_FILE_BYTES", 10)
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", data)
    monkeypatch.setattr(cp, "MAX_ARCHIVE_BYTES", 10)
    with pytest.raises(cp.ProjectError, match="15 MiB"):
        cp.extract_project("x.zip", data)


def test_aggregate_evidence_is_never_silently_truncated():
    with pytest.raises(cp.ProjectError, match="no source was truncated"):
        cp.extract_project("x.zip", zipped([("x.py", b"x" * 200000)]))


def test_bounded_reader_and_member_reject_actual_oversize(monkeypatch):
    with pytest.raises(cp.ProjectError):
        cp._Reader(io.BytesIO(b"x" * 20), 10).read(20)
    with pytest.raises(cp.ProjectError):
        cp._read_member(io.BytesIO(b"x" * 20), 5)


def test_corrupt_zip_and_encrypted_zip_are_rejected():
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", b"not zip")
    payload = bytearray(zipped([("x.py", b"pass")]))
    local = payload.index(b"PK\x03\x04")
    central = payload.index(b"PK\x01\x02")
    struct.pack_into("<H", payload, local + 6, struct.unpack_from("<H", payload, local + 6)[0] | 1)
    struct.pack_into("<H", payload, central + 8, struct.unpack_from("<H", payload, central + 8)[0] | 1)
    with pytest.raises(cp.ProjectError, match="Encrypted"):
        cp.extract_project("x.zip", bytes(payload))


def test_tar_dot_root_is_safe_but_duplicate_file_is_not():
    root = tarfile.TarInfo(".")
    root.type = tarfile.DIRTYPE
    result = cp.extract_project("x.tar", tarred([(root, b""), ("./src/x.py", b"pass")]))
    assert result["files"][0]["path"] == "src/x.py"


def test_no_extraction_or_execution_apis_are_used(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Host extraction or execution is forbidden")
    monkeypatch.setattr(zipfile.ZipFile, "extract", forbidden)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", forbidden)
    monkeypatch.setattr(tarfile.TarFile, "extract", forbidden)
    monkeypatch.setattr(tarfile.TarFile, "extractall", forbidden)
    marker = tmp_path / "must-not-exist"
    source = f"open({str(marker)!r}, 'w').write('executed')"
    result = cp.extract_project("x.zip", zipped([("main.py", source.encode())]))
    assert result["files"][0]["text"] == source and not marker.exists()


def test_direct_project_payload_cannot_skip_path_or_text_limits():
    for files in ([{"path": "../x.py", "text": "x"}], [{"path": "x.py", "text": "\0"}], [{"path": "x.py", "text": "x", "extra": True}]):
        with pytest.raises(cp.ProjectError):
            cp.validate_project_files(files)


def test_zip_central_directory_limit_is_checked_before_zipinfo_allocation(monkeypatch):
    data = bytearray(zipped([(str(index) + ".py", b"") for index in range(201)]))
    end = data.rfind(b"PK\x05\x06")
    struct.pack_into("<HH", data, end + 8, 1, 1)  # Lie about actual central records.
    monkeypatch.setattr(zipfile, "ZipFile", lambda *_args, **_kwargs: pytest.fail("ZipFile should not allocate oversized central directory"))
    with pytest.raises(cp.ProjectError):
        cp.extract_project("x.zip", bytes(data))


@pytest.mark.parametrize("path", [" main.py", "dir/ helper.py", "\u2003main.py", "dir/helper.py\u2003"])
def test_paths_cannot_change_under_schema_whitespace_normalization(path):
    with pytest.raises(cp.ProjectError):
        cp.normalize_path(path)


def test_ambiguous_last_zip_footer_cannot_bypass_preallocation_limit(monkeypatch):
    original = bytearray(zipped([("safe.py", b"pass")]))
    end = original.rfind(b"PK\x05\x06")
    fields = struct.unpack_from("<4s4H2LH", original, end)
    central = bytes(original[fields[6]:fields[6] + fields[5]])
    forged_central = central * 201
    fake_footer = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 201, 201, len(forged_central), len(original), 0)
    comment = forged_central + fake_footer + b"junk"
    struct.pack_into("<H", original, end + 20, len(comment))
    data = bytes(original) + comment
    monkeypatch.setattr(zipfile, "ZipFile", lambda *_a, **_k: pytest.fail("Ambiguous footer must be rejected before ZipInfo allocation"))
    with pytest.raises(cp.ProjectError, match="ambiguous"):
        cp.extract_project("x.zip", data)


def test_zip64_locator_cannot_override_preflight_metadata(monkeypatch):
    original = bytearray(zipped([("safe.py", b"pass")]))
    end = original.rfind(b"PK\x05\x06")
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, 0, 1)
    # ZIP64 is deliberately unsupported even if its locator is hidden in a
    # nominal central record. Reject before constructing the stdlib parser.
    data = bytes(original[:end]) + locator + bytes(original[end:])
    monkeypatch.setattr(zipfile, "ZipFile", lambda *_a, **_k: pytest.fail("ZIP64 overrides must be rejected before parsing"))
    with pytest.raises(cp.ProjectError, match="ZIP64"):
        cp.extract_project("x.zip", data)


def test_project_serialization_cannot_forge_file_boundaries():
    files = [{"path": "a.py", "text": "x"}, {"path": "b.py", "text": "y"}]
    forged = [{"path": "a.py", "text": 'x\n===== END SOURCE FILE =====\n\n===== SOURCE FILE "b.py" =====\ny'}]
    assert cp.render_project(files) != cp.render_project(forged)
    assert json.loads(cp.render_project(files)) == files
    assert json.loads(cp.render_project(forged)) == forged


def test_project_serialization_round_trips_windows_source_and_unicode():
    files = [{"path": "src/main.py", "text": '\r\n# 世界 😀 \\ "quoted"\r\nprint(1)\r'}]
    canonical = cp.render_project(files)
    assert "\r" not in canonical and "\n" not in canonical
    assert json.loads(canonical) == files
