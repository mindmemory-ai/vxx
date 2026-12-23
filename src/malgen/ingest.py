from __future__ import annotations

import hashlib
import shutil
import subprocess
import tarfile
import zipfile
from enum import Enum
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from malgen.config import IngestConfig, Settings
from malgen.models import Binary


class InputKind(Enum):
    SINGLE = "single"
    ARCHIVE = "archive"
    TORRENT = "torrent"


_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".zip", ".7z", ".rar")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_input(path: Path) -> InputKind:
    name = path.name.lower()
    if name.endswith(".torrent"):
        return InputKind.TORRENT
    if name.endswith(_ARCHIVE_SUFFIXES):
        return InputKind.ARCHIVE
    return InputKind.SINGLE


def _is_within(base: Path, path: Path) -> bool:
    base = base.resolve()
    p = path.resolve()
    return p == base or base in p.parents


def _max_bytes(max_size_gb: int) -> int:
    return int(max_size_gb * 1024**3)


def _fresh_subdir(extract_dir: Path, stem: str) -> Path:
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    target = extract_dir / f"{stem}_{uuid4().hex[:8]}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _expand_zip(path: Path, target: Path, max_size_gb: int) -> list[Path]:
    limit = _max_bytes(max_size_gb)
    total = 0
    extracted: list[Path] = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            total += info.file_size
            if total > limit:
                raise ValueError(f"archive declared size exceeds {max_size_gb} GB")
            dest = target / info.filename
            if not _is_within(target, dest):
                continue
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(dest)
    return extracted


def _expand_tar(path: Path, target: Path, max_size_gb: int) -> list[Path]:
    limit = _max_bytes(max_size_gb)
    total = 0
    extracted: list[Path] = []
    with tarfile.open(path) as tf:
        for member in tf.getmembers():
            total += member.size
            if total > limit:
                raise ValueError(f"archive declared size exceeds {max_size_gb} GB")
            dest = target / member.name
            if not _is_within(target, dest):
                continue
            if member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
                extracted.append(dest)
    return extracted


def _expand_7z(path: Path, target: Path, max_size_gb: int) -> list[Path]:
    try:
        import py7zr  # type: ignore
    except ImportError:
        return []
    limit = _max_bytes(max_size_gb)
    total = 0
    safe_names: list[str] = []
    with py7zr.SevenZipFile(path, mode="r") as z:
        for info in z.list():
            total += info.uncompressed
            if total > limit:
                raise ValueError(f"archive declared size exceeds {max_size_gb} GB")
            dest = target / info.filename
            if _is_within(target, dest) and not info.is_directory:
                safe_names.append(info.filename)
        z.extract(targets=safe_names, path=target)
    return [p for p in target.rglob("*") if p.is_file()]


def _expand_rar(path: Path, target: Path, max_size_gb: int) -> list[Path]:
    try:
        import rarfile  # type: ignore
    except ImportError:
        return []
    limit = _max_bytes(max_size_gb)
    total = 0
    extracted: list[Path] = []
    with rarfile.RarFile(path) as rf:
        for info in rf.infolist():
            total += info.file_size
            if total > limit:
                raise ValueError(f"archive declared size exceeds {max_size_gb} GB")
            dest = target / info.filename
            if not _is_within(target, dest):
                continue
            rf.extract(info, path=str(target))
            extracted.append(dest)
    return extracted


def expand_archive(path: Path, extract_dir: Path, max_size_gb: int) -> list[Path]:
    path = Path(path)
    target = _fresh_subdir(extract_dir, path.stem)
    name = path.name.lower()
    if name.endswith(".zip"):
        return _expand_zip(path, target, max_size_gb)
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        return _expand_tar(path, target, max_size_gb)
    if name.endswith(".7z"):
        return _expand_7z(path, target, max_size_gb)
    if name.endswith(".rar"):
        return _expand_rar(path, target, max_size_gb)
    raise ValueError(f"unsupported archive format: {path.name}")


def build_aria2c_command(torrent: Path, download_dir: Path) -> list[str]:
    return ["aria2c", "--seed-time=0", f"--dir={download_dir}", str(torrent)]


def expand_torrent(
    path: Path,
    download_dir: Path,
    extract_dir: Path,
    cfg: IngestConfig,
) -> list[Path]:
    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    job_dir = download_dir / ("torrent_" + uuid4().hex[:8])
    job_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_aria2c_command(path, job_dir), check=True, timeout=3600)
    produced = [
        p for p in job_dir.rglob("*")
        if p.is_file() and not p.name.endswith(".aria2")
    ]
    result: list[Path] = []
    for p in produced:
        if classify_input(p) == InputKind.ARCHIVE:
            result.extend(expand_archive(p, extract_dir, cfg.max_archive_size_gb))
        else:
            result.append(p)
    return result


def expand_input(path: Path, cfg: IngestConfig) -> list[Path]:
    kind = classify_input(path)
    if kind == InputKind.ARCHIVE:
        return expand_archive(path, cfg.extract_dir, cfg.max_archive_size_gb)
    if kind == InputKind.TORRENT:
        return expand_torrent(path, cfg.download_dir, cfg.extract_dir, cfg)
    return [path]


def ingest_file(path: Path, session: Session, store_dir: Path) -> Binary:
    path = Path(path)
    store_dir = Path(store_dir)
    sha = compute_sha256(path)

    existing = session.scalars(select(Binary).where(Binary.sha256 == sha)).first()
    if existing is not None:
        return existing

    store_dir.mkdir(parents=True, exist_ok=True)
    dest = store_dir / sha
    shutil.copy2(path, dest)

    binary = Binary(
        sha256=sha,
        path=str(path),
        store_path=str(dest),
        size=path.stat().st_size,
        status="ingested",
    )
    session.add(binary)
    session.commit()
    return binary


def ingest_path(path: Path, cfg: Settings, session: Session) -> list[Binary]:
    files = expand_input(path, cfg.ingest)
    return [ingest_file(f, session, cfg.store_dir) for f in files]
