from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from malgen.config import Settings


@dataclass
class CheckResult:
    name: str
    ok: bool
    message: str


def _enabled_target_ids(cfg: Settings) -> list[str]:
    ids: list[str] = []
    if cfg.decompiled.enabled:
        ids.append("decompiled")
    if cfg.source.enabled:
        ids.append("source")
    return ids


def memory_checks(target_id: str, cfg: Settings) -> list[CheckResult]:
    target = cfg.decompiled if target_id == "decompiled" else cfg.source
    need_ram = 12 * target.params_b + 8
    need_vram = 2 * target.params_b + 16 * target.params_b / cfg.train.chunk_num
    return [
        CheckResult(
            name=f"ram:{target_id}",
            ok=need_ram <= cfg.hardware.ram_gb,
            message=(
                f"全量微调需 ~{need_ram:.1f} GB 内存（12×{target.params_b} + 8 余量），"
                f"配置 {cfg.hardware.ram_gb} GB"
            ),
        ),
        CheckResult(
            name=f"vram:{target_id}",
            ok=need_vram <= cfg.hardware.vram_gb,
            message=(
                f"需 ~{need_vram:.1f} GB 显存（2M + 16M/K，K={cfg.train.chunk_num}），"
                f"配置 {cfg.hardware.vram_gb} GB"
            ),
        ),
    ]


def _disk_free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        parent = p.parent
        if parent == p:
            break
        p = parent
    return shutil.disk_usage(p).free / (1024**3)


def _data_dirs(cfg: Settings) -> list[Path]:
    return [
        Path(cfg.store_dir),
        Path(cfg.ingest.download_dir),
        Path(cfg.decompiled.corpus_dir),
        Path(cfg.source.corpus_dir),
    ]


def run_doctor(cfg: Settings) -> list[CheckResult]:
    results: list[CheckResult] = []

    for tid in _enabled_target_ids(cfg):
        results.extend(memory_checks(tid, cfg))

    results.append(
        CheckResult(
            name="chunkft",
            ok=Path(cfg.chunkft_dir).exists(),
            message=f"ChunkFT 目录存在性: {cfg.chunkft_dir}",
        )
    )

    free_gb = min(_disk_free_gb(d) for d in _data_dirs(cfg))
    results.append(
        CheckResult(
            name="disk",
            ok=free_gb >= cfg.ingest.min_free_disk_gb,
            message=(
                f"数据盘最小剩余 {free_gb:.1f} GB，需 ≥ {cfg.ingest.min_free_disk_gb} GB"
            ),
        )
    )

    if cfg.decompiled.enabled and cfg.decompiled.data_source == "pipeline":
        results.append(
            CheckResult(
                name="clamscan",
                ok=shutil.which(cfg.av.clamscan_bin) is not None,
                message=f"clamscan 可执行: {cfg.av.clamscan_bin}",
            )
        )
        if cfg.decompile.engine == "ghidra":
            results.append(
                CheckResult(
                    name="ghidra",
                    ok=shutil.which(cfg.decompile.ghidra_headless_bin) is not None,
                    message=f"analyzeHeadless 可执行: {cfg.decompile.ghidra_headless_bin}",
                )
            )
        else:
            results.append(
                CheckResult(
                    name="claude",
                    ok=shutil.which(cfg.decompile.claude_bin) is not None,
                    message=f"claude 可执行: {cfg.decompile.claude_bin}",
                )
            )
            results.append(
                CheckResult(
                    name="node",
                    ok=shutil.which("node") is not None,
                    message="node 可执行（REA 需 Node 22.19+）",
                )
            )

    if cfg.source.enabled:
        results.append(
            CheckResult(
                name="git",
                ok=shutil.which("git") is not None,
                message="git 可执行（源码目标拉取 GitHub 用）",
            )
        )

    return results
