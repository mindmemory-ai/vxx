from fastapi.testclient import TestClient

import malgen.serve as serve
from malgen.config import Settings
from malgen.db import get_session, init_db
from malgen.models import Binary, TrainingRun
from malgen.web import get_stats


def test_get_stats_counts_by_status(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    session.add_all(
        [
            Binary(sha256="a", path="/a", size=1, status="corpus_ready"),
            Binary(sha256="b", path="/b", size=1, status="error"),
        ]
    )
    session.add(
        TrainingRun(
            model_name="m", method="chunkft", config_hash="c",
            dataset_version="v", status="done", metrics={"loss": 0.5},
        )
    )
    session.add(
        TrainingRun(
            model_name="m", method="chunkft", config_hash="c",
            dataset_version="v", status="failed", metrics={"loss": 1.0},
        )
    )
    session.commit()

    cfg = Settings(source={"corpus_dir": str(tmp_path / "sc")})
    stats = get_stats(session, cfg)
    assert stats["status"]["corpus_ready"] == 1
    assert stats["status"]["error"] == 1
    assert stats["corpus_entries"] == 0
    assert len(stats["latest_runs"]) == 2
    assert stats["latest_runs"][0]["status"] == "failed"
    assert stats["latest_runs"][1]["metrics"] == {"loss": 0.5}


def test_dashboard_endpoint_200(tmp_path):
    init_db("sqlite://")
    get_session("sqlite://")
    cfg = Settings(db_url="sqlite://", source={"corpus_dir": str(tmp_path / "sc")})
    client = TestClient(serve.create_app(cfg))

    r = client.get("/api/stats")
    assert r.status_code == 200
    assert isinstance(r.json(), dict)

    d = client.get("/dashboard")
    assert d.status_code == 200
