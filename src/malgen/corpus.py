from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from malgen.models import Binary


@dataclass
class CorpusSample:
    sha256: str
    label: str
    family: Optional[str]
    signature: Optional[str]
    decompiled_c: str


def export_corpus(session: Session, corpus_dir: Path) -> Path:
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    out = corpus_dir / "corpus.jsonl"
    rows = session.scalars(select(Binary).where(Binary.status == "corpus_ready")).all()
    with open(out, "w") as f:
        for b in rows:
            rec = {
                "sha256": b.sha256,
                "label": b.label,
                "family": b.family,
                "signature": b.av_signature,
                "text": b.decompiled_c or "",
            }
            f.write(json.dumps(rec) + "\n")
    return out


def build_dataset(
    corpus_jsonl: Path,
    tokenizer,
    seq_len: int,
    include_benign: bool,
    output_dir: Path,
) -> Path:
    from datasets import Dataset

    corpus_jsonl = Path(corpus_jsonl)
    output_dir = Path(output_dir)

    texts: list[str] = []
    with open(corpus_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not include_benign and rec.get("label") == "benign":
                continue
            texts.append(rec["text"])

    chunks: list[dict] = []
    for text in texts:
        ids = tokenizer.encode(text)
        # Contiguous (non-overlapping) strided chunking into seq_len windows;
        # the final partial window is kept as-is. No BOS/EOS padding yet.
        for i in range(0, len(ids), seq_len):
            chunks.append({"input_ids": ids[i : i + seq_len]})

    Dataset.from_list(chunks).save_to_disk(str(output_dir))
    return output_dir


def build_pretrain_txt(
    corpus_jsonl: Path, include_benign: bool, output_dir: Path
) -> Path:
    """Write one decompiled sample per line into a `.txt` file that ChunkFT's
    `TASK_MODE=pretrain` consumes (`load_dataset("text", ...)` = one doc/line)."""
    corpus_jsonl = Path(corpus_jsonl)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "corpus.txt"
    with open(corpus_jsonl) as f_in, open(out, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not include_benign and rec.get("label") == "benign":
                continue
            text = " ".join(rec["text"].split())
            if text:
                f_out.write(text + "\n")
    return output_dir
