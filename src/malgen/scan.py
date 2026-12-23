from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from malgen.config import AVConfig


@dataclass
class ScanResult:
    verdict: Literal["malicious", "benign", "error"]
    signature: Optional[str] = None
    stderr: str = ""


def parse_clamscan_output(stdout: str, returncode: int) -> ScanResult:
    signatures: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.endswith("FOUND"):
            body = line[: -len(" FOUND")]
            if ": " in body:
                signatures.append(body.split(": ", 1)[1])
            else:
                signatures.append(body)
    if signatures:
        return ScanResult(verdict="malicious", signature="; ".join(signatures))
    if returncode == 0:
        return ScanResult(verdict="benign")
    return ScanResult(verdict="error", stderr=stdout)


def scan_binary(path: Path, av: AVConfig) -> ScanResult:
    cmd = [av.clamscan_bin, "--no-summary", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (subprocess.TimeoutExpired, OSError) as e:
        return ScanResult(verdict="error", stderr=str(e))
    return parse_clamscan_output(proc.stdout, proc.returncode)
