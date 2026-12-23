from __future__ import annotations

import threading

import torch
import yaml
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path
from pydantic import BaseModel

from malgen.config import Settings, load_config
from malgen.db import get_session, init_db
from malgen.ingest import ingest_path
from malgen.models import TrainingRun
from malgen.runner import run_pipeline
from malgen.train import run_training
from malgen.web import (
    APP_HTML,
    get_corpus_entry,
    get_loss_history,
    get_sample,
    get_stats,
    list_corpus,
    list_runs,
    list_samples,
    parse_loss_from_log,
    tail_log,
)

_VALID_TARGETS = {"decompiled", "source"}


class _Registry:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.models: dict[str, tuple] = {}


_registry: _Registry | None = None


class GenerateReq(BaseModel):
    target_id: str
    prompt: str
    max_new_tokens: int = 256


class TextReq(BaseModel):
    target_id: str
    text: str


def resolve_checkpoint(cfg: Settings, target_id: str) -> str:
    if target_id == "decompiled":
        target = cfg.decompiled
    elif target_id == "source":
        target = cfg.source
    else:
        raise ValueError(f"unknown target_id: {target_id}")
    base = Path(cfg.output_dir) / target_id
    if base.is_dir():
        if (base / "config.json").exists():
            return str(base)
        candidates = [
            p for p in base.iterdir()
            if p.is_dir() and (p / "config.json").exists()
        ]
        if candidates:
            return str(max(candidates, key=lambda p: p.stat().st_mtime))
    return target.model


def _load(cfg: Settings, target_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = resolve_checkpoint(cfg, target_id)
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint)
    return model, tok


def _get_model(target_id: str):
    if _registry is None:
        raise RuntimeError("serve not configured")
    if target_id not in _registry.models:
        _registry.models[target_id] = _load(_registry.cfg, target_id)
    return _registry.models[target_id]


def _require_target(target_id: str) -> None:
    if target_id not in _VALID_TARGETS:
        raise HTTPException(status_code=404, detail=f"unknown target_id: {target_id}")


def generate(target_id: str, prompt: str, max_new_tokens: int = 256) -> str:
    model, tok = _get_model(target_id)
    inputs = tok(prompt, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return tok.decode(out[0], skip_special_tokens=True)


def logprob(target_id: str, text: str) -> float:
    model, tok = _get_model(target_id)
    inputs = tok(text, return_tensors="pt")
    out = model(**inputs)
    log_probs = torch.log_softmax(out.logits, dim=-1)
    ids = inputs["input_ids"]
    total = 0.0
    for t in range(1, ids.shape[1]):
        total += log_probs[0, t - 1, ids[0, t]].item()
    return total


def embed(target_id: str, text: str) -> list[float]:
    model, tok = _get_model(target_id)
    inputs = tok(text, return_tensors="pt")
    out = model(**inputs, output_hidden_states=True)
    hidden = out.hidden_states[-1]
    return hidden[0].mean(dim=0).tolist()


_jobs: dict[str, dict] = {}
_job_seq = 0


def _start_job(kind: str, fn) -> str:
    global _job_seq
    _job_seq += 1
    job_id = f"{kind}-{_job_seq}"
    _jobs[job_id] = {"id": job_id, "kind": kind, "status": "running", "error": None}

    def _run():
        try:
            fn()
            _jobs[job_id]["status"] = "done"
        except Exception as e:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(e)

    threading.Thread(target=_run, daemon=True).start()
    return job_id


def create_app(cfg: Settings, config_path: Path | None = None) -> FastAPI:
    global _registry
    _registry = _Registry(cfg)
    init_db(cfg.db_url)
    app = FastAPI()
    auth_token = cfg.auth_token

    @app.middleware("http")
    async def auth_middleware(request, call_next):
        if not auth_token or request.url.path in ("/health", "/api/auth-check"):
            return await call_next(request)
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else None
        if not token:
            token = request.cookies.get("malgen_token")
        if token == auth_token:
            return await call_next(request)
        return JSONResponse({"detail": "unauthorized"}, status_code=401)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/auth-check")
    def auth_check():
        return {"required": bool(auth_token)}

    @app.post("/generate")
    def _generate(req: GenerateReq):
        _require_target(req.target_id)
        return {"text": generate(req.target_id, req.prompt, req.max_new_tokens)}

    @app.post("/logprob")
    def _logprob(req: TextReq):
        _require_target(req.target_id)
        return {"logprob": logprob(req.target_id, req.text)}

    @app.post("/embed")
    def _embed(req: TextReq):
        _require_target(req.target_id)
        return {"embedding": embed(req.target_id, req.text)}

    @app.get("/api/stats")
    def stats():
        session = get_session(cfg.db_url)
        try:
            return get_stats(session, cfg)
        finally:
            session.close()

    @app.get("/api/config-path")
    def config_path_route():
        return {"path": str(config_path) if config_path else None}

    @app.get("/api/config")
    def get_config_route():
        current = load_config(config_path) if config_path else cfg
        return current.model_dump(mode="json")

    @app.post("/api/config")
    def set_config_route(payload: dict = Body(...)):
        if config_path is None:
            raise HTTPException(400, "no config_path configured for this server")
        if isinstance(payload.get("raw"), str):
            with open(config_path, "w") as f:
                f.write(payload["raw"])
        else:
            with open(config_path, "w") as f:
                yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
        return {"ok": True}

    @app.post("/api/actions/ingest")
    def action_ingest(payload: dict = Body(...)):
        path = payload.get("path")
        if not path:
            raise HTTPException(400, "path required")
        session = get_session(cfg.db_url)
        try:
            binaries = ingest_path(Path(path), cfg, session)
            return {"ok": True, "ingested": [b.sha256 for b in binaries]}
        finally:
            session.close()

    @app.post("/api/actions/run")
    def action_run():
        def _run():
            session = get_session(cfg.db_url)
            try:
                run_pipeline(cfg, session)
            finally:
                session.close()

        return {"job_id": _start_job("run", _run)}

    @app.post("/api/actions/train")
    def action_train(payload: dict = Body(...)):
        target_id = payload.get("target_id", "all")

        def _run():
            session = get_session(cfg.db_url)
            try:
                ids = ("decompiled", "source") if target_id == "all" else (target_id,)
                for tid in ids:
                    t = cfg.decompiled if tid == "decompiled" else cfg.source
                    if t.enabled:
                        run_training(tid, cfg, session)
            finally:
                session.close()

        return {"job_id": _start_job("train", _run)}

    @app.get("/api/jobs")
    def jobs():
        return list(_jobs.values())

    @app.get("/api/runs")
    def runs():
        session = get_session(cfg.db_url)
        try:
            return list_runs(session)
        finally:
            session.close()

    @app.get("/api/runs/{run_id}/loss")
    def run_loss(run_id: int):
        session = get_session(cfg.db_url)
        try:
            run = session.get(TrainingRun, run_id)
            if run is None:
                raise HTTPException(404, "run not found")
            return get_loss_history(run)
        finally:
            session.close()

    @app.get("/api/samples")
    def samples(q: str = "", limit: int = 50, offset: int = 0):
        session = get_session(cfg.db_url)
        try:
            return list_samples(session, limit=limit, offset=offset, q=q)
        finally:
            session.close()

    @app.get("/api/samples/{sha256}")
    def sample_detail(sha256: str):
        session = get_session(cfg.db_url)
        try:
            s = get_sample(session, sha256)
            if s is None:
                raise HTTPException(404, "sample not found")
            return s
        finally:
            session.close()

    @app.get("/api/corpus")
    def corpus(limit: int = 50, offset: int = 0):
        session = get_session(cfg.db_url)
        try:
            return list_corpus(session, limit=limit, offset=offset)
        finally:
            session.close()

    @app.get("/api/corpus/{entry_id}")
    def corpus_detail(entry_id: int):
        session = get_session(cfg.db_url)
        try:
            e = get_corpus_entry(session, entry_id)
            if e is None:
                raise HTTPException(404, "corpus entry not found")
            return e
        finally:
            session.close()

    @app.get("/api/train/log")
    def train_log(target_id: str = "decompiled"):
        log_path = Path(cfg.output_dir) / target_id / "train.log"
        return {"log": tail_log(log_path)}

    @app.get("/api/train/loss")
    def train_loss(target_id: str = "decompiled"):
        log_path = Path(cfg.output_dir) / target_id / "train.log"
        return parse_loss_from_log(log_path)

    @app.get("/", include_in_schema=False)
    @app.get("/dashboard", include_in_schema=False)
    def dashboard():
        return HTMLResponse(APP_HTML)

    return app
