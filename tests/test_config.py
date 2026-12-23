from malgen.config import load_config


def test_load_defaults_and_override(tmp_path, monkeypatch):
    yaml_path = tmp_path / "local.yaml"
    yaml_path.write_text("db_url: sqlite:///./from_yaml.db\n")
    monkeypatch.setenv("MALGEN_DB_URL", "postgresql:///override")

    cfg = load_config(yaml_path)
    assert cfg.decompiled.model == "Qwen/Qwen2.5-Coder-3B"
    assert cfg.decompiled.include_benign is False
    assert cfg.decompiled.data_source == "pipeline"
    assert cfg.source.model == "Qwen/Qwen2.5-Coder-3B"
    assert cfg.source.corpus_dir == "./source_corpus"
    assert cfg.decompile.decompile_benign is True
    assert cfg.db_url == "postgresql:///override"  # env overrides yaml
