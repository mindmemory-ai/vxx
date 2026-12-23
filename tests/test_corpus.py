import json

from datasets import Dataset

from malgen.corpus import build_dataset, build_pretrain_txt, export_corpus
from malgen.db import get_session, init_db
from malgen.models import Binary


class FakeTokenizer:
    def encode(self, text):
        return list(range(len(text)))


def test_export_corpus_only_corpus_ready(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    session.add_all(
        [
            Binary(
                sha256="a", path="/a", size=1, status="corpus_ready",
                label="malicious", decompiled_c="int f(){}",
            ),
            Binary(
                sha256="b", path="/b", size=1, status="scanned",
                label="malicious", decompiled_c="int g(){}",
            ),
        ]
    )
    session.commit()

    out = export_corpus(session, tmp_path / "corpus")
    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 1
    assert recs[0]["sha256"] == "a"
    assert recs[0]["text"] == "int f(){}"


def test_build_dataset_excludes_benign_by_default(tmp_path):
    jl = tmp_path / "c.jsonl"
    jl.write_text(
        json.dumps({"label": "malicious", "text": "AAAA"}) + "\n"
        + json.dumps({"label": "benign", "text": "BBBBBBBB"}) + "\n"
    )

    out = build_dataset(
        jl, FakeTokenizer(), seq_len=10, include_benign=False,
        output_dir=tmp_path / "ds",
    )
    ds = Dataset.load_from_disk(str(out))
    assert len(ds) == 1


def test_build_dataset_chunks_long_sample(tmp_path):
    jl = tmp_path / "c.jsonl"
    jl.write_text(json.dumps({"label": "malicious", "text": "X" * 25}) + "\n")

    out = build_dataset(
        jl, FakeTokenizer(), seq_len=10, include_benign=True,
        output_dir=tmp_path / "ds",
    )
    ds = Dataset.load_from_disk(str(out))
    assert len(ds) == 3


def test_build_pretrain_txt_one_line_per_sample(tmp_path):
    jl = tmp_path / "c.jsonl"
    jl.write_text(
        json.dumps({"label": "malicious", "text": "int f(){\n  return 0;\n}"}) + "\n"
        + json.dumps({"label": "benign", "text": "int g(){}"}) + "\n"
    )

    out = build_pretrain_txt(jl, include_benign=False, output_dir=tmp_path / "txt")
    lines = [l for l in (out / "corpus.txt").read_text().splitlines() if l.strip()]
    assert len(lines) == 1  # benign filtered out
    assert "int f(){" in lines[0]
    assert "\n" not in lines[0]
