import pytest
from sqlalchemy.exc import IntegrityError

from malgen.db import get_session, init_db
from malgen.models import Binary, TrainingRun


def test_binary_roundtrip_and_unique_sha256():
    init_db("sqlite://")
    session = get_session("sqlite://")
    session.add(Binary(sha256="a", path="/x", size=1, status="ingested"))
    session.commit()

    session.add(Binary(sha256="a", path="/y", size=1, status="ingested"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_training_run_metrics_json():
    init_db("sqlite://")
    session = get_session("sqlite://")
    run = TrainingRun(
        model_name="Qwen/Qwen2.5-Coder-3B",
        method="chunkft",
        config_hash="abc",
        dataset_version="v1",
        status="done",
        metrics={"loss": 1.2},
    )
    session.add(run)
    session.commit()

    loaded = session.get(TrainingRun, run.id)
    assert loaded.metrics == {"loss": 1.2}
