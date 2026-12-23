from malgen.config import Settings
from malgen.doctor import run_doctor


def _by_name(results, name):
    return [r for r in results if r.name == name]


def test_doctor_blocks_oversized_model():
    cfg = Settings(
        decompiled={"params_b": 7.61, "data_source": "pipeline"},
        source={"enabled": False},
        train={"method": "chunkft"},
        hardware={"ram_gb": 48},
    )
    results = run_doctor(cfg)
    ram = _by_name(results, "ram:decompiled")[0]
    assert ram.ok is False
    assert "12×7.61" in ram.message


def test_doctor_passes_3b():
    cfg = Settings(
        decompiled={"params_b": 3.09},
        source={"enabled": False},
        hardware={"ram_gb": 48, "vram_gb": 24},
        train={"chunk_num": 8},
    )
    results = run_doctor(cfg)
    for name in ("ram:decompiled", "vram:decompiled"):
        assert _by_name(results, name)[0].ok is True


def test_doctor_skips_av_ghidra_for_source_target():
    cfg = Settings(decompiled={"enabled": False}, source={"enabled": True})
    results = run_doctor(cfg)
    names = {r.name for r in results}
    assert "ram:source" in names and "vram:source" in names
    assert "chunkft" in names and "git" in names
    assert "clamscan" not in names and "ghidra" not in names and "claude" not in names
