from fastapi.testclient import TestClient

from malgen.config import Settings
from malgen.db import get_session, init_db
from malgen.models import Binary, CorpusEntry, TrainingRun
from malgen.serve import create_app
from malgen.web import list_runs, tail_log


def test_config_get(tmp_path):
    cfg_path = tmp_path / "local.yaml"
    cfg_path.write_text("decompiled:\n  model: Qwen/Qwen2.5-0.5B\n")
    cfg = Settings(db_url="sqlite://")
    client = TestClient(create_app(cfg, config_path=cfg_path))
    r = client.get("/api/config")
    assert r.status_code == 200
    assert r.json()["decompiled"]["model"] == "Qwen/Qwen2.5-0.5B"


def test_config_set_writes_file(tmp_path):
    cfg_path = tmp_path / "local.yaml"
    cfg_path.write_text("decompiled:\n  model: Qwen/Qwen2.5-0.5B\n")
    cfg = Settings(db_url="sqlite://")
    client = TestClient(create_app(cfg, config_path=cfg_path))
    r = client.post("/api/config", json={"decompiled": {"model": "X"}, "db_url": "sqlite://"})
    assert r.status_code == 200
    assert "model: X" in cfg_path.read_text()


def test_runs_list(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    session.add(
        TrainingRun(
            model_name="m", method="chunkft", config_hash="c",
            dataset_version="v", status="done", metrics={"returncode": 0},
        )
    )
    session.commit()
    client = TestClient(create_app(Settings(db_url="sqlite://")))
    r = client.get("/api/runs")
    assert r.status_code == 200
    assert len(r.json()) == 1
    assert r.json()[0]["status"] == "done"


def test_tail_log(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("line1\nline2\nline3\n")
    assert tail_log(log, 100) == "line1\nline2\nline3\n"
    assert tail_log(log, 6) == "line3\n"


def test_auth_required(tmp_path):
    cfg = Settings(db_url="sqlite://", auth_token="secret")
    client = TestClient(create_app(cfg))
    assert client.get("/api/config").status_code == 401
    assert client.get("/api/config", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/api/auth-check").json()["required"] is True


def test_auth_disabled(tmp_path):
    client = TestClient(create_app(Settings(db_url="sqlite://")))
    assert client.get("/api/config").status_code == 200
    assert client.get("/api/auth-check").json()["required"] is False


def test_train_loss_endpoint(tmp_path):
    out = tmp_path / "out"
    (out / "decompiled").mkdir(parents=True)
    (out / "decompiled" / "train.log").write_text(
        "{'loss': 2.5, 'x': 1}\n{'loss': 1.5, 'x': 2}\n"
    )
    client = TestClient(create_app(Settings(db_url="sqlite://", output_dir=str(out))))
    r = client.get("/api/train/loss?target_id=decompiled")
    assert r.json()["losses"] == [2.5, 1.5]


def test_samples_list_and_detail(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    session.add(
        Binary(
            sha256="a", path="/x", size=1, status="corpus_ready", label="malicious",
            family="Win.Trojan", av_signature="Win.Trojan.X",
            decompiled_c="int f(){}", disassembly="push ebp",
        )
    )
    session.commit()
    client = TestClient(create_app(Settings(db_url="sqlite://")))
    r = client.get("/api/samples")
    assert len(r.json()) == 1
    assert r.json()[0]["family"] == "Win.Trojan"
    assert r.json()[0]["has_asm"] is True
    d = client.get("/api/samples/a").json()
    assert d["decompiled_c"] == "int f(){}"
    assert d["disassembly"] == "push ebp"


def test_corpus_list_and_detail(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    b = Binary(sha256="a", path="/x", size=1, status="corpus_ready", label="malicious",
               decompiled_c="int f(){}", disassembly="push ebp")
    session.add(b)
    session.commit()
    session.add(CorpusEntry(binary_id=b.id, label="malicious", family="Win.Trojan",
                            signature="Win.Trojan.X", source="decompiled_c",
                            split="train", dataset_version="v1"))
    session.commit()
    client = TestClient(create_app(Settings(db_url="sqlite://")))
    assert len(client.get("/api/corpus").json()) == 1
    d = client.get("/api/corpus/1").json()
    assert d["decompiled_c"] == "int f(){}"
    assert d["disassembly"] == "push ebp"
