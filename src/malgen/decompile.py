from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from malgen.config import DecompileConfig


@dataclass
class DecompileResult:
    c_code: Optional[str] = None
    disassembly: Optional[str] = None
    error: Optional[str] = None
    function_count: int = 0
    engine: str = ""


def _ghidra_output_path(binary: Path) -> Path:
    return binary.with_suffix(".c")


def _ghidra_asm_output_path(binary: Path) -> Path:
    return binary.with_suffix(".asm")


def _count_functions(c_code: str) -> int:
    # crude heuristic for the prototype; refine once the export format is fixed
    return c_code.count("(")


def build_ghidra_command(
    cfg: DecompileConfig, binary: Path, project_name: str
) -> list[str]:
    script = Path(cfg.script_path)
    return [
        cfg.ghidra_headless_bin,
        cfg.ghidra_project_dir,
        project_name,
        "-import",
        str(binary),
        "-scriptPath",
        str(script.parent),
        "-postScript",
        script.name,
        str(_ghidra_output_path(binary)),
        str(_ghidra_asm_output_path(binary)),
    ]


def build_claude_command(binary: Path, cfg: DecompileConfig) -> list[str]:
    prompt = (
        f"Decompile the binary at {binary} to C source code using your {cfg.rea_skill} "
        f"reverse-engineering skill and decompiler tools. Output only the C code."
    )
    return [cfg.claude_bin, "-p", prompt]


def decompile_ghidra(binary: Path, cfg: DecompileConfig) -> DecompileResult:
    binary = Path(binary)
    project_name = "proj_" + binary.stem[:16]
    output_path = _ghidra_output_path(binary)
    asm_path = _ghidra_asm_output_path(binary)
    Path(cfg.ghidra_project_dir).mkdir(parents=True, exist_ok=True)
    cmd = build_ghidra_command(cfg, binary, project_name)
    env = dict(os.environ)
    if cfg.java_home:
        env["JAVA_HOME"] = cfg.java_home
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=cfg.timeout_s, env=env
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        return DecompileResult(error=str(e), engine="ghidra")

    if proc.returncode != 0:
        return DecompileResult(
            error=f"ghidra exit {proc.returncode}: {(proc.stderr or '')[:500]}",
            engine="ghidra",
        )

    if not output_path.exists():
        return DecompileResult(error="no decompile output produced", engine="ghidra")
    c_code = output_path.read_text(errors="replace")
    if not c_code.strip():
        return DecompileResult(error="empty decompile output", engine="ghidra")
    disassembly = asm_path.read_text(errors="replace") if asm_path.exists() else None
    return DecompileResult(
        c_code=c_code,
        disassembly=disassembly,
        function_count=_count_functions(c_code),
        engine="ghidra",
    )


def decompile_claude(binary: Path, cfg: DecompileConfig) -> DecompileResult:
    binary = Path(binary)
    cmd = build_claude_command(binary, cfg)
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=cfg.timeout_s
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        return DecompileResult(error=str(e), engine="claude")

    c_code = proc.stdout
    if not c_code or not c_code.strip():
        return DecompileResult(error="empty claude output", engine="claude")
    return DecompileResult(
        c_code=c_code, function_count=_count_functions(c_code), engine="claude"
    )


def decompile_binary(binary: Path, cfg: DecompileConfig) -> DecompileResult:
    if cfg.engine == "claude":
        return decompile_claude(binary, cfg)
    return decompile_ghidra(binary, cfg)
