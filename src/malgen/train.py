from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from malgen.config import Settings
from malgen.corpus import build_pretrain_txt, export_corpus
from malgen.doctor import memory_checks
from malgen.models import TrainingRun
from malgen.source import export_source_corpus


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def build_train_env(target, cfg: Settings, dataset_dir: Path, output_dir: Path) -> dict[str, str]:
    env = {
        "TASK_MODE": "pretrain",
        "MODEL_NAME_OR_PATH": target.model,
        "DATASET_DIR": str(dataset_dir),
        "OUTPUT_DIR": str(output_dir),
        "LEARNING_RATE": str(cfg.train.lr),
        "NUM_TRAIN_EPOCHS": str(cfg.train.epochs),
        "PER_DEVICE_TRAIN_BATCH_SIZE": str(cfg.train.batch_size),
        "ENABLE_CHUNKFT": "1",
        "CHUNK_NUM": str(cfg.train.chunk_num),
        "CHUNK_UPDATE_INTERVAL": str(cfg.train.chunk_update_interval),
        "BLOCK_SIZE": str(cfg.train.seq_len),
        "DO_EVAL": "0",
        "USE_TF": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LOGGING_STEPS": "1",
    }
    if cfg.train.max_steps is not None:
        env["MAX_STEPS"] = str(cfg.train.max_steps)
    env["FP16"] = "1" if cfg.train.fp16 else "0"
    return env


def build_train_command(cfg: Settings, dataset_dir: Path, output_dir: Path) -> list[str]:
    # dataset_dir/output_dir flow through build_train_env; the ChunkFT launcher
    # takes chunk_num and chunk_update_interval as positional args.
    return [
        "bash",
        str(Path(cfg.chunkft_dir) / "scripts" / "run_chunkft.sh"),
        str(cfg.train.chunk_num),
        str(cfg.train.chunk_update_interval),
        "--",
        "--torch_dtype",
        "bfloat16",  # bf16 avoids fp32 cuBLAS issues on Blackwell (RTX 50-series)
    ]


def _include_benign(target_id: str, cfg: Settings) -> bool:
    if target_id == "decompiled":
        return cfg.decompiled.include_benign
    return False


def _config_hash(cfg: Settings) -> str:
    payload = json.dumps(cfg.train.model_dump(), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _dataset_version(corpus_jsonl: Path) -> str:
    return hashlib.sha256(str(corpus_jsonl).encode()).hexdigest()[:12]


def _get_target(target_id: str, cfg: Settings):
    if target_id == "decompiled":
        return cfg.decompiled
    if target_id == "source":
        return cfg.source
    raise ValueError(f"unknown target_id: {target_id}")


def _resolve_corpus_jsonl(target_id: str, cfg: Settings, session: Session) -> Path:
    if target_id == "decompiled":
        if cfg.decompiled.data_source == "corpus":
            p = Path(cfg.decompiled.corpus_path)
            if not p.exists():
                raise FileNotFoundError(f"corpus_path not found: {p}")
            return p
        return export_corpus(session, cfg.decompiled.corpus_dir)
    if target_id == "source":
        return export_source_corpus(cfg.source.corpus_dir)
    raise ValueError(f"unknown target_id: {target_id}")


def run_training(target_id: str, cfg: Settings, session: Session) -> TrainingRun:
    target = _get_target(target_id, cfg)

    if cfg.train.method == "chunkft":
        failed = [c for c in memory_checks(target_id, cfg) if not c.ok]
        if failed:
            run = TrainingRun(
                model_name=target.model,
                method=cfg.train.method,
                config_hash=_config_hash(cfg),
                dataset_version="",
                status="failed",
                metrics={"error": "; ".join(c.message for c in failed)},
            )
            session.add(run)
            session.commit()
            return run

    corpus_jsonl = _resolve_corpus_jsonl(target_id, cfg, session)
    output_dir = Path(cfg.output_dir) / target_id
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = build_pretrain_txt(
        corpus_jsonl, _include_benign(target_id, cfg), output_dir / "dataset"
    )

    run = TrainingRun(
        model_name=target.model,
        method=cfg.train.method,
        config_hash=_config_hash(cfg),
        dataset_version=_dataset_version(corpus_jsonl),
        status="running",
    )
    session.add(run)
    session.commit()

    cmd = build_train_command(cfg, dataset_dir, output_dir)
    env = {**os.environ, **build_train_env(target, cfg, dataset_dir, output_dir)}
    log_path = output_dir / "train.log"
    try:
        with open(log_path, "w") as log_f:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=cfg.train.timeout_s,
                cwd=cfg.chunkft_dir,
            )
    except (subprocess.TimeoutExpired, OSError) as e:
        run.status = "failed"
        run.metrics = {"error": str(e)}
    else:
        if proc.returncode != 0:
            tail = (
                log_path.read_text(errors="replace")[-1000:] if log_path.exists() else ""
            )
            run.status = "failed"
            run.metrics = {"returncode": proc.returncode, "stderr": tail}
        else:
            run.status = "done"
            run.checkpoint_path = str(output_dir)
            run.metrics = {"returncode": 0, "log": str(log_path)}
    run.finished_at = _now()
    session.commit()
    return run
