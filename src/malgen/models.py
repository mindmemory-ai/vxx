from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Binary(Base):
    __tablename__ = "binaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sha256: Mapped[str] = mapped_column(String, unique=True, index=True)
    path: Mapped[str] = mapped_column(String)
    store_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    size: Mapped[int] = mapped_column(Integer)
    first_seen: Mapped[datetime] = mapped_column(DateTime, default=_now)
    status: Mapped[str] = mapped_column(String)
    label: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    av_signature: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    family: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    subtype: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    decompiled_c: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    disassembly: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    decompile_engine: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    decompile_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    scan_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class CorpusEntry(Base):
    __tablename__ = "corpus_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    binary_id: Mapped[int] = mapped_column(ForeignKey("binaries.id"))
    label: Mapped[str] = mapped_column(String)
    family: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    signature: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source: Mapped[str] = mapped_column(String, default="decompiled_c")
    split: Mapped[str] = mapped_column(String)
    dataset_version: Mapped[str] = mapped_column(String)
    added_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String)
    method: Mapped[str] = mapped_column(String)
    config_hash: Mapped[str] = mapped_column(String)
    dataset_version: Mapped[str] = mapped_column(String)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    checkpoint_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String)
