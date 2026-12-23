from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from malgen.ingest import compute_sha256

_SOURCE_SUFFIXES = {".c", ".h", ".cpp", ".hpp", ".cc", ".cxx"}


def _safe_name(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^\w.-]", "_", base)
    return base or "snippet"


def _manifest_path(corpus_dir: Path) -> Path:
    return Path(corpus_dir) / "manifest.jsonl"


def _append_manifest(corpus_dir: Path, dest: Path, source: str, origin: str) -> None:
    rec = {
        "path": str(dest),
        "source": source,
        "origin": origin,
        "added_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(_manifest_path(corpus_dir), "a") as f:
        f.write(json.dumps(rec) + "\n")


def _read_manifest(corpus_dir: Path) -> list[dict]:
    mp = _manifest_path(corpus_dir)
    if not mp.exists():
        return []
    return [json.loads(l) for l in open(mp) if l.strip()]


def add_source_text(code: str, name: str, corpus_dir: Path) -> Path:
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    fname = _safe_name(name)
    if not fname.endswith((".c", ".h", ".cpp", ".hpp")):
        fname += ".c"
    dest = corpus_dir / fname
    dest.write_text(code)
    _append_manifest(corpus_dir, dest, "text", name)
    return dest


def add_source_github(url: str, corpus_dir: Path) -> list[Path]:
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    clone_dir = corpus_dir / ("clone_" + uuid4().hex[:8])
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(clone_dir)],
        check=True,
        timeout=600,
    )
    collected: list[Path] = []
    for p in clone_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in _SOURCE_SUFFIXES:
            dest = corpus_dir / p.relative_to(clone_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            _append_manifest(corpus_dir, dest, "github", url)
            collected.append(dest)
    return collected


def export_source_corpus(corpus_dir: Path) -> Path:
    corpus_dir = Path(corpus_dir)
    out = corpus_dir / "source_corpus.jsonl"
    with open(out, "w") as f:
        for m in _read_manifest(corpus_dir):
            p = Path(m["path"])
            if not p.exists():
                continue
            rec = {
                "path": str(p),
                "sha256": compute_sha256(p),
                "source": m["source"],
                "origin": m["origin"],
                "text": p.read_text(errors="replace"),
            }
            f.write(json.dumps(rec) + "\n")
    return out
