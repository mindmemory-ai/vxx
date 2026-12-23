from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient

import malgen.serve as serve
from malgen.config import Settings


class DummyTok:
    def __call__(self, text, return_tensors=None):
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, ids, skip_special_tokens=False):
        return "decoded text"


class DummyModel:
    def generate(self, **inputs):
        return [[4, 5, 6]]

    def __call__(self, **inputs):
        return SimpleNamespace(
            logits=torch.zeros(1, 3, 10),
            hidden_states=(torch.zeros(1, 3, 16),),
        )


def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "_get_model", lambda tid: (DummyModel(), DummyTok()))
    cfg = Settings(output_dir=str(tmp_path / "out"))
    return TestClient(serve.create_app(cfg))


def test_generate_returns_str(tmp_path, monkeypatch):
    client = _setup(monkeypatch, tmp_path)
    r = client.post("/generate", json={"target_id": "decompiled", "prompt": "int main"})
    assert r.status_code == 200
    assert r.json()["text"] == "decoded text"


def test_logprob_is_float(tmp_path, monkeypatch):
    client = _setup(monkeypatch, tmp_path)
    r = client.post("/logprob", json={"target_id": "decompiled", "text": "abc"})
    assert r.status_code == 200
    assert isinstance(r.json()["logprob"], float)


def test_embed_returns_list(tmp_path, monkeypatch):
    client = _setup(monkeypatch, tmp_path)
    r = client.post("/embed", json={"target_id": "decompiled", "text": "abc"})
    assert r.status_code == 200
    emb = r.json()["embedding"]
    assert isinstance(emb, list) and len(emb) == 16


def test_health(tmp_path, monkeypatch):
    client = _setup(monkeypatch, tmp_path)
    r = client.get("/health")
    assert r.status_code == 200
