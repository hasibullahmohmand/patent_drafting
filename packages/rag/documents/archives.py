"""Safe, read-only extraction of source archives (ZIP natively; RAR/7z via an external tool).

Why this module exists
----------------------
Case studies arrive as archives. Extraction must never modify the original archive, never
write outside the chosen destination (path traversal, absolute paths, drive letters) and
must leave an auditable manifest (relative path, size, SHA-256) of what was extracted.

RAR has no permissively licensed pure-Python extractor, so an installed tool is used:
``$PATENT_ARCHIVE_TOOL``, ``7z``, ``unrar``, ``rar`` (WinRAR) or ``bsdtar``/``tar`` (libarchive).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

_WINRAR_CANDIDATES = (
    Path("C:/Program Files/WinRAR/Rar.exe"),
    Path("C:/Program Files (x86)/WinRAR/Rar.exe"),
)


class UnsafeArchiveError(ValueError):
    """Raised when an archive member would be written outside the destination."""


@dataclass(frozen=True)
class ExtractedFile:
    relative_path: str
    size_bytes: int
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_safe_member(name: str) -> bool:
    """Reject absolute paths, drive letters, UNC paths and ``..`` components."""
    if not name or name.startswith(("/", "\\")):
        return False
    win = PureWindowsPath(name)
    if win.drive or win.root:
        return False
    parts = PurePosixPath(name.replace("\\", "/")).parts
    return ".." not in parts


def _find_tool() -> tuple[str, Path]:
    override = os.environ.get("PATENT_ARCHIVE_TOOL")
    if override:
        path = Path(override)
        return _tool_kind(path), path
    for name in ("7z", "unrar", "rar"):
        found = shutil.which(name)
        if found:
            return _tool_kind(Path(found)), Path(found)
    for candidate in _WINRAR_CANDIDATES:
        if candidate.is_file():
            return "rar", candidate
    for name in ("bsdtar", "tar"):
        found = shutil.which(name)
        if found:
            return "tar", Path(found)
    raise RuntimeError("No archive tool found; install 7-Zip or WinRAR or set PATENT_ARCHIVE_TOOL")


def _tool_kind(path: Path) -> str:
    stem = path.stem.lower()
    if stem.startswith("7z"):
        return "7z"
    if stem in ("unrar", "rar"):
        return "rar"
    return "tar"


def list_members(archive: Path) -> list[str]:
    archive = Path(archive)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            return [i.filename for i in zf.infolist() if not i.is_dir()]
    kind, tool = _find_tool()
    if kind == "rar":
        cmd = [str(tool), "lb", "-scfr", str(archive)]  # UTF-8 redirected output
        encoding = "utf-8"
    elif kind == "7z":
        cmd = [str(tool), "l", "-slt", "-sccUTF-8", str(archive)]
        encoding = "utf-8"
    else:
        cmd = [str(tool), "-tf", str(archive)]
        encoding = "utf-8"
    out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode(encoding, errors="replace")
    if kind == "7z":
        return [line[7:] for line in out.splitlines() if line.startswith("Path = ")][1:]
    return [line.strip().lstrip("\ufeff") for line in out.splitlines() if line.strip()]


def extract_archive(archive: Path, destination: Path) -> list[ExtractedFile]:
    """Validate member names, extract into ``destination`` and return a manifest.

    The archive is only read. After extraction every file is re-checked to resolve inside
    ``destination``; anything outside aborts the run.
    """
    archive, destination = Path(archive), Path(destination)
    members = list_members(archive)
    unsafe = [m for m in members if not is_safe_member(m)]
    if unsafe:
        raise UnsafeArchiveError(f"Unsafe archive members: {unsafe[:5]}")
    destination.mkdir(parents=True, exist_ok=True)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(destination)
    else:
        kind, tool = _find_tool()
        if kind == "rar":
            cmd = [str(tool), "x", "-o+", "-y", "-idq", str(archive), str(destination) + os.sep]
        elif kind == "7z":
            cmd = [str(tool), "x", "-y", f"-o{destination}", str(archive)]
        else:
            cmd = [str(tool), "-xf", str(archive), "-C", str(destination)]
        subprocess.run(cmd, check=True, capture_output=True)

    root = destination.resolve()
    manifest = []
    for path in sorted(destination.rglob("*")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if root not in resolved.parents:
            raise UnsafeArchiveError(f"Extracted file escapes destination: {path}")
        manifest.append(
            ExtractedFile(
                relative_path=resolved.relative_to(root).as_posix(),
                size_bytes=resolved.stat().st_size,
                sha256=sha256_file(resolved),
            )
        )
    return manifest
