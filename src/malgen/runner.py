from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from malgen.config import Settings
from malgen.decompile import decompile_binary
from malgen.family import parse_family
from malgen.models import Binary, CorpusEntry
from malgen.scan import scan_binary
from malgen.train import run_training


@dataclass
class PipelineSummary:
    ingested: int = 0
    malicious: int = 0
    benign: int = 0
    corpus_ready: int = 0
    errors: int = 0


def process_binary(binary: Binary, cfg: Settings, session: Session) -> None:
    try:
        if binary.status == "ingested":
            _scan(binary, cfg, session)
        if binary.status == "scanned":
            _decompile(binary, cfg, session)
        if binary.status == "decompiled":
            _finalize_corpus(binary, session)
    except Exception as e:
        session.rollback()
        binary.status = "error"
        binary.decompile_error = (binary.decompile_error or "") + f" | unexpected: {e}"
        session.commit()


def _scan(binary: Binary, cfg: Settings, session: Session) -> None:
    path = Path(binary.store_path or binary.path)
    result = scan_binary(path, cfg.av)
    binary.av_signature = result.signature
    if result.verdict == "malicious":
        binary.label = "malicious"
        binary.status = "scanned"
    elif result.verdict == "benign":
        binary.label = "benign"
        binary.status = "scanned" if cfg.decompile.decompile_benign else "clean"
    else:
        binary.status = "error"
        binary.scan_error = result.stderr
    session.commit()


def _decompile(binary: Binary, cfg: Settings, session: Session) -> None:
    path = Path(binary.store_path or binary.path)
    result = decompile_binary(path, cfg.decompile)
    if result.error is not None or result.c_code is None:
        binary.status = "error"
        binary.decompile_error = result.error
        session.commit()
        return
    binary.decompiled_c = result.c_code
    binary.disassembly = result.disassembly
    binary.decompile_engine = result.engine
    fam = parse_family(binary.av_signature or "")
    binary.family = fam.family
    binary.subtype = fam.subtype
    binary.status = "decompiled"
    session.commit()


def _finalize_corpus(binary: Binary, session: Session) -> None:
    binary.status = "corpus_ready"
    session.add(
        CorpusEntry(
            binary_id=binary.id,
            label=binary.label or "",
            family=binary.family,
            signature=binary.av_signature,
            source="decompiled_c",
            split="train",
            dataset_version="v1",
        )
    )
    session.commit()


def _count(session: Session, where) -> int:
    return session.scalar(select(func.count()).select_from(Binary).where(where)) or 0


def run_pipeline(cfg: Settings, session: Session) -> PipelineSummary:
    if cfg.decompiled.data_source == "corpus":
        if cfg.decompiled.enabled and cfg.decompiled.corpus_path:
            p = Path(cfg.decompiled.corpus_path)
            if p.exists() and p.stat().st_size > 0:
                run_training("decompiled", cfg, session)
        return PipelineSummary()

    pending = session.scalars(
        select(Binary).where(Binary.status.in_(["ingested", "scanned", "decompiled"]))
    ).all()
    for b in pending:
        process_binary(b, cfg, session)

    summary = PipelineSummary(
        ingested=_count(session, Binary.status == "ingested"),
        malicious=_count(session, Binary.label == "malicious"),
        benign=_count(session, Binary.label == "benign"),
        corpus_ready=_count(session, Binary.status == "corpus_ready"),
        errors=_count(session, Binary.status == "error"),
    )
    if cfg.decompiled.enabled and summary.corpus_ready > 0:
        run_training("decompiled", cfg, session)
    return summary
