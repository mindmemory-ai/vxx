import malgen.runner as runner
from malgen.config import Settings
from malgen.db import get_session, init_db
from malgen.decompile import DecompileResult
from malgen.models import Binary, CorpusEntry
from malgen.scan import ScanResult


def test_malicious_binary_flows_to_corpus_ready(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="ingested")
    session.add(b)
    session.commit()

    monkeypatch.setattr(
        runner, "scan_binary",
        lambda p, av: ScanResult(verdict="malicious", signature="Win.Trojan.Agent-123"),
    )
    monkeypatch.setattr(
        runner, "decompile_binary",
        lambda p, d: DecompileResult(c_code="int f(){}", engine="ghidra"),
    )

    runner.process_binary(b, Settings(), session)

    assert b.status == "corpus_ready"
    assert b.family == "Win.Trojan"
    assert b.decompiled_c == "int f(){}"
    entries = session.query(CorpusEntry).all()
    assert len(entries) == 1
    assert entries[0].binary_id == b.id


def test_clean_binary_stops_when_decompile_benign_false(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="ingested")
    session.add(b)
    session.commit()

    monkeypatch.setattr(runner, "scan_binary", lambda p, av: ScanResult(verdict="benign"))
    monkeypatch.setattr(
        runner, "decompile_binary",
        lambda p, d: (_ for _ in ()).throw(AssertionError("must not decompile")),
    )

    runner.process_binary(b, Settings(decompile={"decompile_benign": False}), session)

    assert b.status == "clean"
    assert session.query(CorpusEntry).count() == 0


def test_decompile_failure_marks_error(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="ingested")
    session.add(b)
    session.commit()

    monkeypatch.setattr(
        runner, "scan_binary",
        lambda p, av: ScanResult(verdict="malicious", signature="X"),
    )
    monkeypatch.setattr(
        runner, "decompile_binary",
        lambda p, d: DecompileResult(error="boom", engine="ghidra"),
    )

    runner.process_binary(b, Settings(), session)  # must not raise

    assert b.status == "error"
    assert b.decompile_error == "boom"


def test_process_binary_idempotent(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="ingested")
    session.add(b)
    session.commit()

    calls = {"scan": 0, "decomp": 0}

    def _scan(p, av):
        calls["scan"] += 1
        return ScanResult(verdict="malicious", signature="X")

    def _decomp(p, d):
        calls["decomp"] += 1
        return DecompileResult(c_code="int f(){}", engine="ghidra")

    monkeypatch.setattr(runner, "scan_binary", _scan)
    monkeypatch.setattr(runner, "decompile_binary", _decomp)

    cfg = Settings()
    runner.process_binary(b, cfg, session)
    runner.process_binary(b, cfg, session)

    assert calls == {"scan": 1, "decomp": 1}
    assert session.query(CorpusEntry).count() == 1
    assert b.status == "corpus_ready"


def test_run_pipeline_corpus_mode_skips_binaries(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")

    processed = []
    trained = []
    monkeypatch.setattr(runner, "process_binary", lambda b, c, s: processed.append(b))
    monkeypatch.setattr(runner, "run_training", lambda tid, c, s: trained.append(tid) or object())

    cfg = Settings(decompiled={"data_source": "corpus", "enabled": False})
    runner.run_pipeline(cfg, session)
    assert processed == [] and trained == []

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"label":"malicious","text":"AAAA"}\n')
    cfg2 = Settings(
        decompiled={"data_source": "corpus", "enabled": True, "corpus_path": str(corpus)}
    )
    runner.run_pipeline(cfg2, session)
    assert processed == [] and trained == ["decompiled"]
