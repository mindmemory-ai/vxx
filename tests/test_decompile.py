import subprocess
from pathlib import Path
from types import SimpleNamespace

import malgen.decompile as decompile
from malgen.config import DecompileConfig


def test_build_ghidra_command():
    cfg = DecompileConfig(ghidra_headless_bin="analyzeHeadless")
    cmd = decompile.build_ghidra_command(cfg, Path("/tmp/binary.exe"), "proj")
    assert "analyzeHeadless" in cmd
    assert "-import" in cmd and "/tmp/binary.exe" in cmd
    assert "-scriptPath" in cmd
    assert "-postScript" in cmd and "ghidra_export_c.py" in cmd
    assert "proj" in cmd


def test_decompile_ghidra_reads_c_file(tmp_path, monkeypatch):
    binary = tmp_path / "sample.exe"
    out = binary.with_suffix(".c")

    def _fake_run(*args, **kwargs):
        out.write_text("int f(void){return 0;}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    r = decompile.decompile_ghidra(binary, DecompileConfig(engine="ghidra"))
    assert r.c_code is not None and "int f" in r.c_code
    assert r.engine == "ghidra"


def test_build_claude_command(tmp_path):
    cfg = DecompileConfig(claude_bin="claude")
    b = tmp_path / "m.exe"
    cmd = decompile.build_claude_command(b, cfg)
    assert cmd[0] == "claude"
    assert "-p" in cmd
    assert str(b) in cmd[2]


def test_decompile_claude_returns_c(tmp_path, monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(stdout="int main(void){return 0;}"),
    )
    r = decompile.decompile_claude(tmp_path / "m.exe", DecompileConfig(engine="claude"))
    assert r.c_code is not None and "int main" in r.c_code
    assert r.engine == "claude"


def test_decompile_empty_output_is_error(tmp_path, monkeypatch):
    binary = tmp_path / "sample.exe"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    r = decompile.decompile_ghidra(binary, DecompileConfig(engine="ghidra"))
    assert r.c_code is None and r.function_count == 0 and r.error is not None

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))
    r2 = decompile.decompile_claude(binary, DecompileConfig(engine="claude"))
    assert r2.c_code is None and r2.function_count == 0 and r2.error is not None


def test_decompile_binary_dispatches_by_engine(tmp_path, monkeypatch):
    calls = []

    def _fake_claude(b, c):
        calls.append("claude")
        return decompile.DecompileResult(engine="claude", c_code="int x;")

    def _fake_ghidra(b, c):
        calls.append("ghidra")
        return decompile.DecompileResult(engine="ghidra", c_code="int x;")

    monkeypatch.setattr(decompile, "decompile_claude", _fake_claude)
    monkeypatch.setattr(decompile, "decompile_ghidra", _fake_ghidra)

    r = decompile.decompile_binary(tmp_path / "m", DecompileConfig(engine="claude"))
    assert calls == ["claude"]
    assert r.engine == "claude"
