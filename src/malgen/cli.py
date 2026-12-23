from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer

from malgen.config import load_config
from malgen.db import get_session, init_db
from malgen.doctor import run_doctor
from malgen.ingest import ingest_path
from malgen.runner import run_pipeline
from malgen.source import add_source_github, add_source_text
from malgen.train import run_training

app = typer.Typer()

DEFAULT_CONFIG = Path("config/local.yaml")


@app.callback()
def main() -> None:
    """恶意代码生成函数建模原型 CLI。"""


@app.command(name="doctor")
def doctor(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
) -> None:
    """Run environment preflight checks and print each as [OK]/[FAIL]."""
    cfg = load_config(config)
    for r in run_doctor(cfg):
        mark = "OK" if r.ok else "FAIL"
        typer.echo(f"[{mark}] {r.name}: {r.message}")


@app.command(name="ingest")
def ingest(
    path: Path,
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
) -> None:
    """Ingest a single file / archive / torrent into target A."""
    cfg = load_config(config)
    init_db(cfg.db_url)
    session = get_session(cfg.db_url)
    for b in ingest_path(path, cfg, session):
        typer.echo(f"ingested {b.sha256} (status={b.status})")


@app.command(name="source")
def source(
    text: Optional[str] = typer.Option(None, "--text"),
    github: Optional[str] = typer.Option(None, "--github"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
) -> None:
    """Add source code (target B) via --text or --github. Not in the AV DB."""
    cfg = load_config(config)
    if text is not None:
        typer.echo(f"added {add_source_text(text, 'snippet', cfg.source.corpus_dir)}")
    if github is not None:
        for p in add_source_github(github, cfg.source.corpus_dir):
            typer.echo(f"added {p}")
    if text is None and github is None:
        typer.echo("provide --text or --github", err=True)
        raise typer.Exit(1)


@app.command(name="run")
def run(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
) -> None:
    """Run the target-A pipeline (scan → decompile → corpus → train)."""
    cfg = load_config(config)
    init_db(cfg.db_url)
    session = get_session(cfg.db_url)
    typer.echo(run_pipeline(cfg, session))


@app.command(name="train")
def train(
    target: str = typer.Argument("all"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
) -> None:
    """Train a target (decompiled | source | all)."""
    if target not in {"decompiled", "source", "all"}:
        typer.echo(f"unknown target: {target} (choose decompiled|source|all)", err=True)
        raise typer.Exit(1)
    cfg = load_config(config)
    init_db(cfg.db_url)
    session = get_session(cfg.db_url)
    ids = ("decompiled", "source") if target == "all" else (target,)
    for tid in ids:
        t = cfg.decompiled if tid == "decompiled" else cfg.source
        if t.enabled:
            run_training(tid, cfg, session)


@app.command(name="watch")
def watch(
    interval: int = typer.Option(10, "--interval"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
) -> None:
    """Poll inbox and ingest new files (single/archive/torrent)."""
    cfg = load_config(config)
    init_db(cfg.db_url)
    session = get_session(cfg.db_url)
    inbox = Path(cfg.inbox_dir)
    inbox.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    typer.echo(f"watching {inbox} every {interval}s")
    while True:
        for p in sorted(inbox.iterdir()):
            if p.is_file() and p.name not in seen:
                ingest_path(p, cfg, session)
                seen.add(p.name)
                typer.echo(f"ingested {p}")
        time.sleep(interval)


@app.command(name="serve")
def serve(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start the multi-target inference API + dashboard."""
    import uvicorn

    from malgen.serve import create_app

    cfg = load_config(config)
    uvicorn.run(create_app(cfg, config_path=config), host=host, port=port)


if __name__ == "__main__":
    app()
