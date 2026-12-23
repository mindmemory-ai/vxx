import subprocess

from malgen.config import AVConfig
from malgen.scan import parse_clamscan_output, scan_binary


def test_parse_found_line():
    r = parse_clamscan_output("x: Win.Trojan.Agent-123 FOUND\n", 1)
    assert r.verdict == "malicious"
    assert r.signature == "Win.Trojan.Agent-123"


def test_parse_ok_line():
    r = parse_clamscan_output("x: OK\n", 0)
    assert r.verdict == "benign"
    assert r.signature is None


def test_parse_garbage():
    r = parse_clamscan_output("", 2)
    assert r.verdict == "error"


def test_scan_binary_timeout(tmp_path, monkeypatch):
    def _boom(*args, **kwargs):
        raise subprocess.TimeoutExpired("clamscan", 300)

    monkeypatch.setattr(subprocess, "run", _boom)
    result = scan_binary(tmp_path / "x", AVConfig())
    assert result.verdict == "error"
