import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from malgen.source import add_source_github, add_source_text, export_source_corpus


def test_add_source_text_writes_file_and_manifest(tmp_path):
    cd = tmp_path / "source_corpus"
    p = add_source_text("int main(){return 0;}", "hello", cd)
    assert p.exists()
    manifest = [json.loads(l) for l in open(cd / "manifest.jsonl")]
    assert any(m["origin"] == "hello" for m in manifest)


def test_add_source_github_clones_and_collects_c(tmp_path, monkeypatch):
    def _fake_clone(cmd, **kwargs):
        clone_dir = Path(cmd[-1])
        clone_dir.mkdir(parents=True, exist_ok=True)
        (clone_dir / "main.c").write_text("int main(){}")
        (clone_dir / "readme.md").write_text("hi")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_clone)

    cd = tmp_path / "source_corpus"
    paths = add_source_github("https://github.com/x/y.git", cd)
    names = [p.name for p in paths]
    assert "main.c" in names
    assert "readme.md" not in names


def test_export_source_corpus_text_field(tmp_path):
    cd = tmp_path / "source_corpus"
    add_source_text("int foo(){return 1;}", "foo", cd)
    out = export_source_corpus(cd)
    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 1
    assert recs[0]["text"] == "int foo(){return 1;}"
