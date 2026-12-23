import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import malgen.decompile as decompile
import malgen.doctor as doctor
import malgen.runner as runner
import malgen.serve as serve
from fastapi.testclient import TestClient
from malgen.cli import app
from malgen.config import DecompileConfig, Settings, load_config
from malgen.db import get_session, init_db
from malgen.models import Binary
from malgen.scan import ScanResult, parse_clamscan_output
from malgen.source import add_source_github, add_source_text


# M1 — doctor disk check on configured dirs
def test_doctor_disk_uses_configured_dirs(tmp_path):
    cfg = Settings(store_dir=str(tmp_path / "store"))
    dirs = doctor._data_dirs(cfg)
    assert Path(cfg.store_dir) in dirs
    assert doctor._disk_free_gb(tmp_path) > 0


# M4 — train target validation
def test_train_rejects_unknown_target():
    result = CliRunner().invoke(app, ["train", "bogus"])
    assert result.exit_code == 1
    assert "unknown target" in result.output


# M5 — multi-signature ClamAV lines
def test_parse_multiple_found_lines():
    r = parse_clamscan_output("x: SigA FOUND\nx: SigB FOUND\n", 1)
    assert r.verdict == "malicious"
    assert r.signature == "SigA; SigB"


# M6 — scan error trail
def test_scan_error_records_trail(tmp_path, monkeypatch):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="ingested")
    session.add(b)
    session.commit()

    monkeypatch.setattr(
        runner, "scan_binary",
        lambda p, av: ScanResult(verdict="error", stderr="clamscan crashed"),
    )
    runner.process_binary(b, Settings(), session)
    assert b.status == "error"
    assert b.scan_error == "clamscan crashed"


# M7 — source text filename sanitized
def test_add_source_text_sanitizes_traversal(tmp_path):
    cd = tmp_path / "source_corpus"
    p = add_source_text("int x;", "../evil", cd)
    assert p.parent == cd
    assert "evil" in p.name


# M8 — source github preserves subdirs
def test_add_source_github_preserves_subdirs(tmp_path, monkeypatch):
    def _fake_clone(cmd, **kwargs):
        clone_dir = Path(cmd[-1])
        (clone_dir / "src").mkdir(parents=True)
        (clone_dir / "src" / "a.c").write_text("int a;")
        (clone_dir / "lib").mkdir(parents=True)
        (clone_dir / "lib" / "b.c").write_text("int b;")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_clone)
    cd = tmp_path / "source_corpus"
    paths = add_source_github("https://github.com/x/y.git", cd)
    assert len(paths) == 2
    rels = sorted(str(p.relative_to(cd)) for p in paths)
    assert any("src" in r for r in rels) and any("lib" in r for r in rels)


# M10 — load_config raises on missing path
def test_load_config_raises_on_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


# M11 — ghidra nonzero exit must not read stale .c
def test_decompile_ghidra_nonzero_exit_is_error(tmp_path, monkeypatch):
    binary = tmp_path / "sample.exe"
    binary.with_suffix(".c").write_text("int stale(){}")
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stderr="fail"),
    )
    r = decompile.decompile_ghidra(binary, DecompileConfig(engine="ghidra"))
    assert r.error is not None
    assert r.c_code is None


# M12 — rea_skill wired into claude prompt
def test_build_claude_command_uses_rea_skill(tmp_path):
    cfg = DecompileConfig(claude_bin="claude", rea_skill="my-rea")
    cmd = decompile.build_claude_command(tmp_path / "m", cfg)
    assert "my-rea" in cmd[2]


# M14 — unknown target_id returns 404
def test_unknown_target_404(tmp_path):
    client = TestClient(serve.create_app(Settings(output_dir=str(tmp_path / "out"))))
    r = client.post("/generate", json={"target_id": "bogus", "prompt": "x"})
    assert r.status_code == 404
