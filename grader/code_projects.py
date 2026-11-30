"""Bounded, in-memory source project imports. Archives are never extracted to disk."""
from __future__ import annotations

import gzip
import io
import json
from pathlib import PurePosixPath
import re
import stat
import struct
import tarfile
import unicodedata
import zipfile

MAX_ARCHIVE_BYTES = 15 * 1024 * 1024
MAX_ENTRIES = 200
MAX_FILE_BYTES = 1024 * 1024
MAX_EXPANDED_BYTES = 10 * 1024 * 1024
MAX_TAR_STREAM_BYTES = MAX_EXPANDED_BYTES + 2 * 1024 * 1024
MAX_SOURCE_CHARS = 200_000
MAX_PATH_CHARS = 240
MAX_RATIO = 500
IGNORED_DIRECTORIES = frozenset({".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".gradle", ".idea", ".vscode", "__macosx"})
BINARY_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".mp3", ".mp4", ".mov", ".wav", ".ogg", ".ttf", ".woff", ".woff2", ".exe", ".dll", ".so", ".dylib", ".o", ".a", ".class", ".jar", ".pyc", ".pyo", ".zip", ".tar", ".gz", ".7z", ".rar", ".bin", ".safetensors", ".gguf"})
_RESERVED = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$", re.IGNORECASE)


class ProjectError(ValueError):
    """Safe fixed errors; archive-controlled names are not echoed in errors."""


def normalize_path(name):
    if not isinstance(name, str) or not name or len(name) > MAX_PATH_CHARS or "\\" in name:
        raise ProjectError("Project paths must be short relative paths using forward slashes.")
    if name.startswith("/") or ":" in name or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ProjectError("Absolute paths, drive paths and control characters are not allowed in projects.")
    while name.startswith("./"):
        name = name[2:]
    name = name.rstrip("/")
    parts = name.split("/")
    if (not name or any(part in {"", ".", ".."} or part != part.strip() or part.endswith((".", " ")) or _RESERVED.fullmatch(part) for part in parts)
            or unicodedata.normalize("NFC", name) != name):
        raise ProjectError("Project paths contain ambiguous, reserved or traversal components.")
    return name


def _register(path, is_directory, registry):
    parts = path.split("/")
    for index in range(1, len(parts) + 1):
        part = "/".join(parts[:index])
        key = part.casefold()
        final = index == len(parts)
        kind = "directory" if not final or is_directory else "file"
        existing = registry.get(key)
        if existing:
            original, previous_kind, explicit = existing
            if original != part or previous_kind != kind or final and explicit:
                raise ProjectError("Project paths duplicate, differ only by case, or conflict with a directory.")
            registry[key] = (part, kind, explicit or final)
        else:
            registry[key] = (part, kind, final)


def _ignored(path):
    parts = path.casefold().split("/")
    return (any(part in IGNORED_DIRECTORIES for part in parts[:-1]) or parts[-1] == ".ds_store" or
            PurePosixPath(path).suffix.casefold() in BINARY_SUFFIXES)


def _decode(data):
    try:
        if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
            return None
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16", errors="strict")
        else:
            text = data.decode("utf-8-sig", errors="strict")
    except UnicodeError:
        return None
    if any(ord(c) < 32 and c not in "\n\r\t\f" or ord(c) == 127 for c in text):
        return None
    return text


def validate_project_files(files):
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_ENTRIES:
        raise ProjectError("Provide between one and 200 source files in a code project.")
    registry, normalized, byte_count = {}, [], 0
    for file in files:
        if not isinstance(file, dict) or set(file) != {"path", "text"}:
            raise ProjectError("Each project file must contain only a relative path and source text.")
        path, text = normalize_path(file["path"]), file["text"]
        _register(path, False, registry)
        if not isinstance(text, str):
            raise ProjectError("Every project file must contain text.")
        try:
            encoded = text.encode("utf-8", errors="strict")
        except UnicodeError:
            raise ProjectError("Project source must contain valid Unicode text.") from None
        if len(encoded) > MAX_FILE_BYTES or len(text) > MAX_SOURCE_CHARS:
            raise ProjectError("A project source file exceeds the one MiB or 200,000 character limit.")
        if _decode(encoded) is None:
            raise ProjectError("Project source files cannot contain binary control characters.")
        byte_count += len(encoded)
        if byte_count > MAX_EXPANDED_BYTES:
            raise ProjectError("Project source exceeds the total expanded size limit.")
        normalized.append({"path": path, "text": text})
    normalized.sort(key=lambda item: item["path"])
    _render(normalized)
    return normalized


def _render(files):
    # JSON string escaping makes file boundaries unambiguous and preserves CRLF in textareas.
    text = json.dumps([{ "path": file["path"], "text": file["text"] } for file in files],
                      ensure_ascii=False, separators=(",", ":"))
    if len(text) > MAX_SOURCE_CHARS:
        raise ProjectError("The complete project exceeds the 200,000 character grading limit. Provide a smaller project; no source was truncated.")
    return text


def render_project(files):
    return _render(validate_project_files(files))


class _Reader:
    def __init__(self, stream, limit):
        self.stream, self.limit, self.total = stream, limit, 0

    def read(self, size=-1):
        if size < 0:
            size = self.limit - self.total + 1
        data = self.stream.read(min(size, self.limit - self.total + 1))
        self.total += len(data)
        if self.total > self.limit:
            raise ProjectError("The archive's expanded stream exceeds the safety limit.")
        return data


def _read_member(stream, declared):
    result = bytearray()
    while True:
        data = stream.read(min(65536, MAX_FILE_BYTES - len(result) + 1))
        if not data:
            break
        result.extend(data)
        if len(result) > MAX_FILE_BYTES or len(result) > declared:
            raise ProjectError("An archive member exceeds its declared or allowed size.")
    if len(result) != declared:
        raise ProjectError("The archive contains an incomplete member.")
    return bytes(result)


def _zip_entry_count(data):
    # Count central-directory records before ZipFile allocates a ZipInfo for
    # every record. A forged EOCD count must not bypass the entry limit.
    start = max(0, len(data) - 65557)
    end = data.rfind(b"PK\x05\x06", start)
    # Bind to the same last EOCD signature used by ZipFile. Never fall back
    # to an earlier footer hidden before an ambiguous archive comment.
    if end < start or end + 22 > len(data):
        raise ProjectError("The ZIP archive has no valid central directory.")
    if end >= 20 and data[end - 20:end - 16] == b"PK\x06\x07":
        raise ProjectError("ZIP64 archives are not supported; use an ordinary bounded source ZIP.")
    fields = struct.unpack_from("<4s4H2LH", data, end)
    if end + 22 + fields[-1] != len(data):
        raise ProjectError("The ZIP archive has an ambiguous or incomplete footer.")
    _, disk, central_disk, local_count, count, size, offset, _ = fields
    if disk or central_disk or local_count != count or count > MAX_ENTRIES:
        raise ProjectError("Use a single-disk ZIP archive with at most 200 entries; ZIP64 is not needed for source projects.")
    if offset + size != end:
        raise ProjectError("The ZIP central directory is inconsistent or uses unsupported extensions.")
    position = offset
    actual = 0
    while position < end:
        if position + 46 > end or data[position:position + 4] != b"PK\x01\x02":
            raise ProjectError("The ZIP central directory is damaged.")
        name_size, extra_size, comment_size = struct.unpack_from("<HHH", data, position + 28)
        position += 46 + name_size + extra_size + comment_size
        actual += 1
        if actual > MAX_ENTRIES:
            raise ProjectError("The archive contains more than 200 entries.")
    if position != end or actual != count:
        raise ProjectError("The ZIP entry count is inconsistent.")


def extract_project(filename, data):
    if not isinstance(filename, str) or not isinstance(data, bytes) or not data:
        raise ProjectError("Choose a nonempty ZIP, TAR, TAR.GZ or TGZ source project.")
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ProjectError("The project archive exceeds the 15 MiB upload limit.")
    lower = filename.lower()
    if not lower.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
        raise ProjectError("Code projects must be ZIP, TAR, TAR.GZ or TGZ archives.")
    registry, files, skipped = {}, [], []
    count = total = 0

    def member(name, directory, size, reader):
        nonlocal count, total
        count += 1
        if count > MAX_ENTRIES:
            raise ProjectError("The archive contains more than 200 entries.")
        # tar created with `tar -cf project.tar .` includes a harmless root entry.
        if directory and name in {".", "./"}:
            return
        path = normalize_path(name)
        _register(path, directory, registry)
        if size < 0 or size > MAX_FILE_BYTES:
            raise ProjectError("An archive member exceeds the one MiB file limit.")
        total += size
        if total > MAX_EXPANDED_BYTES or total > max(MAX_FILE_BYTES, len(data) * MAX_RATIO):
            raise ProjectError("The archive exceeds the expanded-size or compression-ratio limit.")
        if directory:
            if size:
                raise ProjectError("Archive directories must not contain payload data.")
            return
        if _ignored(path):
            skipped.append(path)
            return
        with reader() as stream:
            raw = _read_member(stream, size)
        text = _decode(raw)
        if text is None:
            skipped.append(path)
            return
        files.append({"path": path, "text": text})
        _render(files)  # Abort before collecting an oversized text project.

    try:
        if lower.endswith(".zip"):
            _zip_entry_count(data)
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_ENTRIES:
                    raise ProjectError("The archive contains more than 200 entries.")
                for entry in entries:
                    if entry.flag_bits & 1:
                        raise ProjectError("Encrypted project archives are not supported.")
                    mode = entry.external_attr >> 16
                    kind = stat.S_IFMT(mode)
                    if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or (kind == stat.S_IFDIR) != entry.is_dir() and kind:
                        raise ProjectError("Links and special files are not allowed in project archives.")
                    if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        raise ProjectError("Use stored or deflated ZIP compression for source projects.")
                    if entry.file_size > max(MAX_FILE_BYTES, entry.compress_size * MAX_RATIO):
                        raise ProjectError("An archive member exceeds the compression-ratio limit.")
                    member(entry.orig_filename, entry.is_dir(), entry.file_size, lambda e=entry: archive.open(e))
        else:
            compressed = lower.endswith((".tar.gz", ".tgz"))
            with io.BytesIO(data) as source:
                stream = gzip.GzipFile(fileobj=source, mode="rb") if compressed else source
                limited = _Reader(stream, min(MAX_TAR_STREAM_BYTES, max(MAX_FILE_BYTES, len(data) * MAX_RATIO)))
                with tarfile.open(fileobj=limited, mode="r|") as archive:
                    for entry in archive:
                        if not entry.isfile() and not entry.isdir() or entry.sparse is not None:
                            raise ProjectError("Links, sparse files and special files are not allowed in project archives.")
                        member(entry.name, entry.isdir(), entry.size, lambda e=entry: archive.extractfile(e))
                if compressed:
                    stream.close()
    except ProjectError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, tarfile.TarError, EOFError, OSError, ValueError, RuntimeError, NotImplementedError):
        raise ProjectError("The project archive is damaged or uses unsupported encoding or compression.") from None
    if not files:
        raise ProjectError("No supported text source files were found in this archive.")
    files = validate_project_files(files)
    text = _render(files)
    warnings = []
    if skipped:
        warnings.append(f"Ignored {len(skipped)} binary, nested archive, cache or version-control files. Only the text files listed in the project are available for grading and tests.")
    return {"filename": filename.replace("\\", "/").rsplit("/", 1)[-1][:250], "files": files,
            "text": text, "source_text": text, "file_count": len(files), "warnings": warnings}
