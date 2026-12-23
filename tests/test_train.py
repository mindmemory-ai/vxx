import subprocess
from types import SimpleNamespace

import malgen.train as train
from malgen.config import Settings
from malgen.db import get_session, init_db


class FakeTok:
    @classmethod
    def from_pretrained(cls, *a, **k):
        return object()


def test_build_train_env_chunkft():
    cfg = Settings()
    env = train.build_train_env(cfg.decompiled, cfg, "/tmp/ds", "/tmp/out")
    assert env["ENABLE_CHUNKFT"] == "1"
    assert env["TASK_MODE"] == "pretrain"
    assert env["MODEL_NAME_OR_PATH"] == cfg.decompiled.model
    assert env["CHUNK_NUM"] == "8"
    assert env["FP16"] == "1"
    assert env["DO_EVAL"] == "0"
    assert env["BLOCK_SIZE"] == "2048"


def test_build_train_command_shape():
    cfg = Settings(chunkft_dir="/tmp/chunkft")
    cmd = train.build_train_command(cfg, "/tmp/ds", "/tmp/out")
    assert "run_chunkft.sh" in cmd[1]
    assert cmd[2] == "8"
    assert cmd[3] == "1"
    assert cmd[4] == "--"
    assert cmd[5] == "--torch_dtype"
    assert cmd[6] == "bfloat16"


def test_run_training_records_failure(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    monkeypatch.setattr(train, "export_corpus", lambda s, d: tmp_path / "corpus.jsonl")
    monkeypatch.setattr(train, "build_pretrain_txt", lambda *a, **k: tmp_path / "ds")
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stderr="boom"),
    )

    run = train.run_training("decompiled", Settings(output_dir=str(tmp_path / "out")), session)
    assert run.status == "failed"


def test_run_training_decompiled_corpus_mode(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    corpus = tmp_path / "existing.jsonl"
    corpus.write_text('{"label":"malicious","text":"AAAA"}\n')

    def _boom(*a, **k):
        raise AssertionError("export_corpus must not be called in corpus mode")

    monkeypatch.setattr(train, "export_corpus", _boom)
    seen = {}
    monkeypatch.setattr(
        train, "build_pretrain_txt",
        lambda jl, *a, **k: seen.setdefault("jl", jl) or (tmp_path / "ds"),
    )
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stderr=""),
    )

    cfg = Settings(
        decompiled={"data_source": "corpus", "corpus_path": str(corpus)},
        output_dir=str(tmp_path / "out"),
    )
    run = train.run_training("decompiled", cfg, session)
    assert seen["jl"] == corpus
    assert run.status == "done"


def test_run_training_source_target_uses_source_corpus(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    sc = tmp_path / "source_corpus.jsonl"
    monkeypatch.setattr(train, "export_source_corpus", lambda d: sc)

    seen = {}
    monkeypatch.setattr(
        train, "build_pretrain_txt",
        lambda jl, *a, **k: seen.setdefault("jl", jl) or (tmp_path / "ds"),
    )
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stderr=""),
    )

    run = train.run_training("source", Settings(output_dir=str(tmp_path / "out")), session)
    assert seen["jl"] == sc
    assert run.status == "done"
