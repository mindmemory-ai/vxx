import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import malgen.ingest as ingest
import malgen.runner as runner
import malgen.serve as serve
import malgen.train as train
from malgen.config import IngestConfig, Settings
from malgen.db import get_session, init_db
from malgen.models import Binary


# --- C1: 7z/rar traversal + bomb guards ---

class _Member:
    def __init__(self, filename, size, is_directory=False):
        self.filename = filename
        self.uncompressed = size
        self.file_size = size
        self.is_directory = is_directory


def _fake_7z(monkeypatch, members):
    class Fake7z:
        def __init__(self, members):
            self._members = members

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def list(self):
            return self._members

        def extract(self, targets=None, path=None):
            for t in (targets or []):
                (Path(path) / t).write_text("x")

    fake = types.ModuleType("py7zr")
    fake.SevenZipFile = lambda path, mode="r": Fake7z(members)
    monkeypatch.setitem(sys.modules, "py7zr", fake)


def _fake_rar(monkeypatch, members):
    class FakeRar:
        def __init__(self, members):
            self._members = members

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def infolist(self):
            return self._members

        def extract(self, member, path=None):
            (Path(path) / member.filename).write_text("x")

    fake = types.ModuleType("rarfile")
    fake.RarFile = lambda path: FakeRar(members)
    monkeypatch.setitem(sys.modules, "rarfile", fake)


def test_expand_archive_7z_blocks_slip(tmp_path, monkeypatch):
    _fake_7z(monkeypatch, [_Member("ok.c", 10), _Member("../evil.c", 10)])
    files = ingest.expand_archive(tmp_path / "a.7z", tmp_path / "out", max_size_gb=1)
    assert [p.name for p in files] == ["ok.c"]
    assert not (tmp_path / "out" / "evil.c").exists()


def test_expand_archive_7z_blocks_bomb(tmp_path, monkeypatch):
    _fake_7z(monkeypatch, [_Member("big.c", 2048)])
    with pytest.raises(ValueError):
        ingest.expand_archive(tmp_path / "a.7z", tmp_path / "out", max_size_gb=0.000001)


def test_expand_archive_rar_blocks_slip(tmp_path, monkeypatch):
    _fake_rar(monkeypatch, [_Member("ok.c", 10), _Member("../evil.c", 10)])
    files = ingest.expand_archive(tmp_path / "a.rar", tmp_path / "out", max_size_gb=1)
    assert [p.name for p in files] == ["ok.c"]
    assert not (tmp_path / "out" / "evil.c").exists()


# --- I1: serve checkpoint resolution ---

def test_resolve_checkpoint_prefers_checkpoint(tmp_path):
    cfg = Settings(output_dir=str(tmp_path / "out"))
    base = tmp_path / "out" / "decompiled"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}")
    assert serve.resolve_checkpoint(cfg, "decompiled") == str(base)


def test_resolve_checkpoint_falls_back_to_base(tmp_path):
    cfg = Settings(output_dir=str(tmp_path / "out"))
    assert serve.resolve_checkpoint(cfg, "decompiled") == cfg.decompiled.model


# --- I2: runner per-stage isolation ---

def test_process_binary_catches_unexpected_exception(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="ingested")
    session.add(b)
    session.commit()

    def _raise(p, av):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(runner, "scan_binary", _raise)
    runner.process_binary(b, Settings(), session)  # must not raise
    assert b.status == "error"


# --- I3: memory gate in run_training ---

def test_run_training_blocks_oversized(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    monkeypatch.setattr(
        train, "export_corpus",
        lambda s, d: (_ for _ in ()).throw(AssertionError("must not resolve corpus")),
    )
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not launch")),
    )
    cfg = Settings(
        decompiled={"params_b": 7.61},
        hardware={"ram_gb": 48},
        train={"method": "chunkft"},
        output_dir=str(tmp_path / "out"),
    )
    run = train.run_training("decompiled", cfg, session)
    assert run.status == "failed"
    assert "12×7.61" in (run.metrics or {}).get("error", "")


# --- I4: torrent partial-file hygiene ---

def test_expand_torrent_skips_aria2(tmp_path, monkeypatch):
    def _fake_run(cmd, **kwargs):
        dir_arg = [a for a in cmd if a.startswith("--dir=")][0]
        job = Path(dir_arg.split("=", 1)[1])
        job.mkdir(parents=True, exist_ok=True)
        (job / "real.exe").write_bytes(b"PE")
        (job / "partial.exe.aria2").write_bytes(b"x")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    files = ingest.expand_torrent(
        tmp_path / "x.torrent", tmp_path / "dl", tmp_path / "extract", IngestConfig()
    )
    names = [p.name for p in files]
    assert "real.exe" in names
    assert "partial.exe.aria2" not in names


# --- I5: skip training on empty corpus ---

def test_run_pipeline_skips_training_on_empty_corpus(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    trained = []
    monkeypatch.setattr(runner, "process_binary", lambda b, c, s: None)
    monkeypatch.setattr(runner, "run_training", lambda tid, c, s: trained.append(tid) or object())
    runner.run_pipeline(Settings(decompiled={"enabled": True}), session)
    assert trained == []
