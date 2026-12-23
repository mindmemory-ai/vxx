from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from malgen.config import Settings
from malgen.models import Binary, CorpusEntry, TrainingRun


def get_stats(session: Session, cfg: Settings) -> dict:
    status_counts = {
        row[0]: row[1]
        for row in session.execute(
            select(Binary.status, func.count()).group_by(Binary.status)
        ).all()
    }
    label_counts = {
        row[0]: row[1]
        for row in session.execute(
            select(Binary.label, func.count()).group_by(Binary.label)
        ).all()
    }
    corpus_entries = (
        session.scalar(select(func.count()).select_from(CorpusEntry)) or 0
    )
    source_dir = Path(cfg.source.corpus_dir)
    source_files = (
        len([p for p in source_dir.rglob("*.c") if p.is_file()])
        if source_dir.exists()
        else 0
    )
    runs = session.scalars(
        select(TrainingRun).order_by(TrainingRun.id.desc()).limit(2)
    ).all()
    return {
        "status": status_counts,
        "labels": label_counts,
        "corpus_entries": corpus_entries,
        "source_files": source_files,
        "latest_runs": [
            {"id": r.id, "status": r.status, "metrics": r.metrics} for r in runs
        ],
    }


def list_runs(session: Session) -> list[dict]:
    runs = session.scalars(
        select(TrainingRun).order_by(TrainingRun.id.desc()).limit(50)
    ).all()
    return [
        {
            "id": r.id,
            "model_name": r.model_name,
            "method": r.method,
            "status": r.status,
            "dataset_version": r.dataset_version,
            "started_at": r.started_at.isoformat() if r.started_at else None,
            "finished_at": r.finished_at.isoformat() if r.finished_at else None,
            "metrics": r.metrics,
            "checkpoint_path": r.checkpoint_path,
        }
        for r in runs
    ]


def tail_log(path, n: int = 2000) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        start = max(0, size - n)
        f.seek(start)
        return f.read().decode("utf-8", "replace")


def parse_loss_from_log(path) -> dict:
    """Parse per-step loss values out of a train.log (the `{'loss': ...}` lines)."""
    p = Path(path)
    if not p.exists():
        return {"steps": [], "losses": []}
    steps: list[int] = []
    losses: list[float] = []
    for line in p.read_text(errors="replace").splitlines():
        m = re.search(r"'loss':\s*([0-9.]+)", line)
        if m:
            losses.append(float(m.group(1)))
            steps.append(len(losses))
    return {"steps": steps, "losses": losses}


def get_loss_history(run: TrainingRun) -> dict:
    """Parse per-step loss out of a training run's train.log."""
    metrics = run.metrics or {}
    log = metrics.get("log")
    if not log and run.checkpoint_path:
        log = str(Path(run.checkpoint_path) / "train.log")
    if not log:
        return {"steps": [], "losses": []}
    return parse_loss_from_log(log)


def list_samples(session: Session, limit: int = 50, offset: int = 0, q: str = "") -> list[dict]:
    stmt = select(Binary).order_by(Binary.id.desc()).limit(limit).offset(offset)
    if q:
        like = f"%{q}%"
        stmt = (
            select(Binary)
            .where(or_(Binary.family.ilike(like), Binary.av_signature.ilike(like), Binary.sha256.ilike(like)))
            .order_by(Binary.id.desc())
            .limit(limit)
            .offset(offset)
        )
    return [
        {
            "sha256": b.sha256,
            "label": b.label,
            "family": b.family,
            "subtype": b.subtype,
            "av_signature": b.av_signature,
            "size": b.size,
            "status": b.status,
            "first_seen": b.first_seen.isoformat() if b.first_seen else None,
            "has_c": bool(b.decompiled_c),
            "has_asm": bool(b.disassembly),
        }
        for b in session.scalars(stmt).all()
    ]


def get_sample(session: Session, sha256: str) -> dict | None:
    b = session.scalars(select(Binary).where(Binary.sha256 == sha256)).first()
    if b is None:
        return None
    return {
        "sha256": b.sha256,
        "label": b.label,
        "family": b.family,
        "subtype": b.subtype,
        "av_signature": b.av_signature,
        "size": b.size,
        "status": b.status,
        "first_seen": b.first_seen.isoformat() if b.first_seen else None,
        "decompile_engine": b.decompile_engine,
        "decompile_error": b.decompile_error,
        "scan_error": b.scan_error,
        "decompiled_c": b.decompiled_c,
        "disassembly": b.disassembly,
    }


def list_corpus(session: Session, limit: int = 50, offset: int = 0) -> list[dict]:
    rows = session.execute(
        select(CorpusEntry, Binary)
        .join(Binary, CorpusEntry.binary_id == Binary.id)
        .order_by(CorpusEntry.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return [
        {
            "id": e.id,
            "sha256": b.sha256,
            "label": e.label,
            "family": e.family,
            "signature": e.signature,
            "added_at": e.added_at.isoformat() if e.added_at else None,
            "has_c": bool(b.decompiled_c),
            "has_asm": bool(b.disassembly),
        }
        for e, b in rows
    ]


def get_corpus_entry(session: Session, entry_id: int) -> dict | None:
    row = session.execute(
        select(CorpusEntry, Binary)
        .join(Binary, CorpusEntry.binary_id == Binary.id)
        .where(CorpusEntry.id == entry_id)
    ).first()
    if row is None:
        return None
    e, b = row
    return {
        "id": e.id,
        "sha256": b.sha256,
        "label": e.label,
        "family": e.family,
        "signature": e.signature,
        "added_at": e.added_at.isoformat() if e.added_at else None,
        "decompiled_c": b.decompiled_c,
        "disassembly": b.disassembly,
    }


APP_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VXX — 恶意代码生成函数建模</title>
<style>
  :root {
    --bg: #0B0E13; --surface: #12161E; --surface2: #171C26; --border: #232B3A;
    --text: #E9EDF3; --muted: #8593A6; --amber: #E8A33D; --cyan: #47C6DD;
    --red: #E5534B; --green: #3FB97A;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.55 -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
  .mono { font-family: ui-monospace, "SF Mono", "Cascadia Code", Menlo, Consolas, monospace; }
  .app { display: flex; min-height: 100vh; }
  .sidebar { width: 208px; flex-shrink: 0; background: var(--surface);
             border-right: 1px solid var(--border); padding: 22px 14px;
             display: flex; flex-direction: column; position: sticky; top: 0; height: 100vh; }
  .brand { padding: 0 10px; }
  .brand .name { font-size: 17px; font-weight: 650; letter-spacing: .3px; }
  .brand .name span { color: var(--amber); }
  .brand .sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .nav { margin-top: 26px; display: flex; flex-direction: column; gap: 3px; }
  .nav button { text-align: left; background: none; border: none; color: var(--muted);
                padding: 9px 12px; border-radius: 6px; cursor: pointer; font-size: 14px; }
  .nav button:hover { background: var(--surface2); color: var(--text); }
  .nav button.active { background: var(--surface2); color: var(--text); box-shadow: inset 2px 0 0 var(--amber); }
  .side-status { margin-top: auto; padding: 12px 10px 0; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
  .dot.ok { background: var(--green); } .dot.busy { background: var(--amber); }

  .main { flex: 1; padding: 30px 36px; max-width: 1020px; }
  h2 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
  .lead { color: var(--muted); font-size: 13px; margin: 0 0 22px; }
  .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 9px; padding: 20px 22px; margin-bottom: 18px; }
  .panel h3 { font-size: 13px; font-weight: 600; margin: 0 0 14px; color: var(--muted); }

  .flow { display: flex; align-items: center; }
  .flow .stage { flex: 1; text-align: center; }
  .flow .stage .n { font-size: 30px; font-weight: 620; }
  .flow .stage .n.dim { color: var(--muted); }
  .flow .stage .label { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .flow .stage .hint { font-size: 11px; color: var(--muted); opacity: .7; }
  .flow .sep { color: var(--amber); font-size: 20px; padding: 0 4px; flex-shrink: 0; }

  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
  .stat { background: var(--surface); border: 1px solid var(--border); border-radius: 9px; padding: 14px 16px; }
  .stat .v { font-size: 22px; font-weight: 620; }
  .stat .k { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .v.amber { color: var(--amber); } .v.cyan { color: var(--cyan); } .v.red { color: var(--red); } .v.green { color: var(--green); }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { border-bottom: 1px solid var(--border); padding: 9px 10px; text-align: left; }
  th { color: var(--muted); font-weight: 500; font-size: 12px; }
  tr:hover td { background: var(--surface2); }
  tr.sel td { background: var(--surface2); }
  td input[type=checkbox] { width: 15px; height: 15px; accent-color: var(--amber); }

  .pill { display: inline-block; padding: 1px 9px; border-radius: 10px; font-size: 12px; }
  .pill.done { background: #122a1c; color: var(--green); }
  .pill.failed { background: #2c1515; color: var(--red); }
  .pill.running { background: #2c2010; color: var(--amber); }

  form .group { border-bottom: 1px solid var(--border); padding: 12px 0; }
  form .group:last-child { border-bottom: none; }
  form .group h4 { margin: 0 0 10px; font-size: 13px; color: var(--amber); font-weight: 600; }
  form .row { display: grid; grid-template-columns: 220px 1fr; gap: 12px; align-items: center; margin: 6px 0; }
  form .row label { color: var(--muted); font-size: 13px; }
  form input[type=text], form input[type=number], form input[type=password], form select {
    background: var(--bg); border: 1px solid var(--border); color: var(--text);
    border-radius: 6px; padding: 7px 10px; font-size: 13px; width: 100%; font-family: inherit; }
  form input[type=checkbox] { width: 16px; height: 16px; accent-color: var(--amber); }
  form input:focus, form select:focus { outline: none; border-color: var(--amber); }

  button.primary { background: var(--amber); color: #1a1408; border: none; padding: 9px 18px;
                   border-radius: 7px; cursor: pointer; font-size: 14px; font-weight: 600; }
  button.ghost { background: var(--surface2); color: var(--text); border: 1px solid var(--border);
                 padding: 8px 14px; border-radius: 7px; cursor: pointer; font-size: 13px; }
  button:hover { filter: brightness(1.06); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  .msg { font-size: 12px; color: var(--muted); margin-left: 10px; }
  .msg.err { color: var(--red); }

  pre.log { background: #0a0d12; border: 1px solid var(--border); border-radius: 8px;
            padding: 14px; font-size: 12px; line-height: 1.5; overflow: auto;
            max-height: 380px; margin: 0; color: #b6c2d0; }
  .chart { width: 100%; }
  .muted { color: var(--muted); }
  .empty { color: var(--muted); font-size: 13px; padding: 16px 0; }

  #login-overlay { position: fixed; inset: 0; background: rgba(6,8,12,.94); z-index: 100;
                   display: none; align-items: center; justify-content: center; }
  #login-overlay .box { width: 340px; }
  #login-overlay input { margin: 12px 0; }

  .toolbar { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; }
  .toolbar input { background: var(--bg); border: 1px solid var(--border); color: var(--text);
                   border-radius: 6px; padding: 7px 10px; font-size: 13px; font-family: inherit; flex: 1; max-width: 340px; }
  .code-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .code-grid .code-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .code-grid pre { background: #0a0d12; border: 1px solid var(--border); border-radius: 8px;
                   padding: 12px; font-size: 12px; line-height: 1.5; overflow: auto;
                   max-height: 520px; margin: 0; color: #b6c2d0; }
  @media (max-width: 900px) { .code-grid { grid-template-columns: 1fr; } }
  @media (max-width: 760px) {
    .app { flex-direction: column; }
    .sidebar { width: 100%; height: auto; position: static; flex-direction: row; align-items: center; }
    .nav { flex-direction: row; margin: 0 0 0 16px; }
    .side-status { margin: 0 0 0 auto; border: none; }
    form .row { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div id="login-overlay">
  <div class="panel box">
    <h3 style="margin:0 0 4px">需要口令</h3>
    <p class="muted" style="font-size:13px;margin:0">此服务已启用鉴权，请输入访问口令。</p>
    <input id="login-input" type="password" placeholder="访问口令">
    <button class="primary" style="width:100%" onclick="doLogin()">进入</button>
    <div id="login-msg" class="msg err" style="margin:8px 0 0"></div>
  </div>
</div>

<div class="app">
  <aside class="sidebar">
    <div class="brand"><div class="name">V<span>XX</span></div><div class="sub">恶意代码生成函数建模</div></div>
    <nav class="nav">
      <button data-tab="overview" class="active">总览</button>
      <button data-tab="configure">配置</button>
      <button data-tab="train">训练</button>
      <button data-tab="results">结果</button>
      <button data-tab="samples">病毒库</button>
      <button data-tab="corpus">语料库</button>
    </nav>
    <div class="side-status"><span id="side-dot" class="dot ok"></span><span id="side-msg">服务就绪</span></div>
  </aside>

  <main class="main">
    <section id="tab-overview" class="tab">
      <h2>流水线</h2>
      <p class="lead">样本从投递到训练</p>
      <div class="panel"><div class="flow" id="flow"></div></div>
      <div class="stats" id="stats"></div>
    </section>

    <section id="tab-configure" class="tab" style="display:none">
      <h2>配置</h2>
      <p class="lead">样本来源、模型与训练参数。保存后重启服务生效。</p>
      <div class="panel">
        <form id="cfg-form"></form>
        <div style="margin-top:16px">
          <button class="primary" id="cfg-save" type="button">保存配置</button>
          <span class="msg" id="cfg-msg"></span>
        </div>
      </div>
    </section>

    <section id="tab-train" class="tab" style="display:none">
      <h2>训练</h2>
      <p class="lead">ChunkFT 全量微调</p>
      <div class="panel">
        <div style="display:flex; gap:12px; align-items:center">
          <select id="train-target" style="background:var(--bg);border:1px solid var(--border);color:var(--text);border-radius:6px;padding:8px 12px;font-size:14px">
            <option value="decompiled">目标 A · 反编译 C</option>
            <option value="source">目标 B · 源码 C</option>
            <option value="all">全部</option>
          </select>
          <button class="primary" id="train-start">开始训练</button>
          <span class="msg" id="train-status"></span>
        </div>
      </div>
      <div class="panel"><h3>实时 loss</h3><div class="chart" id="live-chart"><div class="empty">尚未开始训练。</div></div></div>
      <h3 style="font-size:13px;color:var(--muted);margin:16px 0 8px">实时日志</h3>
      <pre class="log mono" id="log">尚未开始训练。</pre>
    </section>

    <section id="tab-results" class="tab" style="display:none">
      <h2>训练结果</h2>
      <p class="lead">勾选多条可对比 loss 曲线</p>
      <div class="panel">
        <div class="toolbar">
          <button class="ghost" id="compare-btn">对比选中</button>
          <span class="muted" style="font-size:12px">勾选左侧复选框选择要对比的 run</span>
        </div>
        <table>
          <thead><tr><th style="width:30px"></th><th>id</th><th>模型</th><th>状态</th><th>最终 loss</th><th>结束时间</th></tr></thead>
          <tbody id="runs-tbody"></tbody>
        </table>
      </div>
      <div class="panel" id="loss-panel" style="display:none">
        <h3 id="loss-title">loss 曲线</h3>
        <div class="chart" id="loss-chart"></div>
      </div>
    </section>

    <section id="tab-samples" class="tab" style="display:none">
      <h2>病毒库</h2>
      <p class="lead">扫描过的样本</p>
      <div class="panel">
        <div class="toolbar">
          <input id="samples-q" type="text" placeholder="按家族 / 签名 / sha256 搜索">
          <button class="ghost" onclick="loadSamples(document.getElementById('samples-q').value)">搜索</button>
        </div>
        <table>
          <thead><tr><th>sha256</th><th>判定</th><th>家族</th><th>签名</th><th>代码</th></tr></thead>
          <tbody id="samples-tbody"></tbody>
        </table>
      </div>
      <div class="panel" id="sample-detail" style="display:none"></div>
    </section>

    <section id="tab-corpus" class="tab" style="display:none">
      <h2>语料库</h2>
      <p class="lead">进入训练集的样本</p>
      <div class="panel">
        <table>
          <thead><tr><th>id</th><th>sha256</th><th>家族</th><th>签名</th><th>代码</th></tr></thead>
          <tbody id="corpus-tbody"></tbody>
        </table>
      </div>
      <div class="panel" id="corpus-detail" style="display:none"></div>
    </section>
  </main>
</div>

<script>
const $ = s => document.querySelector(s);
const $$ = s => document.querySelectorAll(s);
const PALETTE = ['#E8A33D', '#47C6DD', '#3FB97A', '#E5534B', '#A78BFA', '#5B8DEF'];
let config = null;
let pollTimer = null;
let authToken = localStorage.getItem('malgen_token') || null;

function setSide(status, msg) {
  const dot = $('#side-dot');
  dot.className = 'dot ' + (status === 'ok' ? 'ok' : 'busy');
  $('#side-msg').textContent = msg;
}

async function j(url, opts) {
  opts = opts || {};
  opts.headers = opts.headers || {};
  if (authToken) opts.headers['Authorization'] = 'Bearer ' + authToken;
  const r = await fetch(url, opts);
  if (r.status === 401) { showLogin(); throw new Error('unauthorized'); }
  if (!r.ok) throw new Error((await r.text()) || r.status);
  return r.json();
}

// ---- auth ----
async function initAuth() {
  try {
    const r = await fetch('/api/auth-check');
    const d = await r.json();
    if (d.required && !authToken) showLogin();
  } catch (e) {}
}
function showLogin() { $('#login-overlay').style.display = 'flex'; $('#login-input').focus(); }
async function doLogin() {
  const t = $('#login-input').value.trim();
  if (!t) return;
  const r = await fetch('/api/config', { headers: {'Authorization': 'Bearer ' + t} });
  if (r.ok) {
    authToken = t; localStorage.setItem('malgen_token', t);
    $('#login-overlay').style.display = 'none';
    showTab('overview');
  } else {
    $('#login-msg').textContent = '口令不正确';
  }
}

// ---- navigation ----
$$('.nav button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
function showTab(name) {
  $$('.tab').forEach(t => t.style.display = 'none');
  $('#tab-' + name).style.display = 'block';
  $$('.nav button').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  if (name === 'overview') loadOverview();
  if (name === 'configure') loadConfig();
  if (name === 'results') loadRuns();
  if (name === 'samples') loadSamples('');
  if (name === 'corpus') loadCorpus();
}

// ---- overview ----
async function loadOverview() {
  const s = await j('/api/stats');
  const st = s.status || {}, lb = s.labels || {};
  const total = Object.values(st).reduce((a, b) => a + b, 0);
  const decompiled = (st.decompiled || 0) + (st.corpus_ready || 0);
  const mal = lb.malicious || 0;
  const latest = (s.latest_runs && s.latest_runs[0]) || null;
  const stages = [
    { n: total, label: '投递', hint: '样本入库' },
    { n: mal, label: '检出', hint: '杀软命中', color: 'red' },
    { n: decompiled, label: '反编译', hint: '转成 C' },
    { n: s.corpus_entries, label: '语料', hint: '进训练集', color: 'cyan' },
    { n: latest ? latest.status : '—', label: '训练', hint: latest ? '见日志' : '未开始', color: latest && latest.status === 'done' ? 'green' : 'amber' },
  ];
  $('#flow').innerHTML = stages.map((x, i) =>
    (i > 0 ? '<div class="sep">→</div>' : '') +
    '<div class="stage"><div class="n ' + (x.n === 0 || x.n === '—' ? 'dim' : x.color || '') + '">' + x.n + '</div>' +
    '<div class="label">' + x.label + '</div><div class="hint">' + x.hint + '</div></div>').join('');
  const cards = [
    ['恶意样本', mal, 'red'], ['良性样本', lb.benign || 0, ''],
    ['语料条目', s.corpus_entries, 'cyan'], ['源码文件', s.source_files, ''],
    ['错误', st.error || 0, st.error ? 'red' : ''],
  ];
  $('#stats').innerHTML = cards.map(c =>
    '<div class="stat"><div class="v ' + c[2] + '">' + c[1] + '</div><div class="k">' + c[0] + '</div></div>').join('');
}

// ---- config ----
const FORM = [
  { title: '样本来源 · 目标 A（反编译）', fields: [
    ['decompiled.data_source', '数据来源', 'select', ['pipeline', 'corpus']],
    ['decompiled.corpus_path', '现成语料路径（corpus 模式）', 'text'],
    ['inbox_dir', '投样目录（pipeline 模式，丢二进制进去）', 'text'],
    ['store_dir', '样本存储目录', 'text'],
    ['av.backend', '杀软引擎', 'select', ['clamav', 'virustotal']],
  ]},
  { title: '样本来源 · 目标 B（源码）', fields: [
    ['source.corpus_dir', '源码语料目录（存源码片段 / GitHub 克隆）', 'text'],
  ]},
  { title: '下载与解压（压缩包 / BT 种子）', fields: [
    ['ingest.input_type', '输入类型', 'select', ['auto', 'single', 'archive', 'torrent']],
    ['ingest.download_dir', 'BT 下载目录', 'text'],
    ['ingest.extract_dir', '解压目录', 'text'],
    ['ingest.max_archive_size_gb', '单包大小上限 (GB)', 'number'],
    ['ingest.min_free_disk_gb', '磁盘下限 (GB)', 'number'],
  ]},
  { title: '模型 A · 反编译 C', fields: [
    ['decompiled.enabled', '启用', 'bool'], ['decompiled.model', '基座模型', 'text'],
    ['decompiled.params_b', '参数量 (B)', 'number'], ['decompiled.include_benign', '训练集包含良性', 'bool'],
  ]},
  { title: '模型 B · 源码 C', fields: [
    ['source.enabled', '启用', 'bool'], ['source.model', '基座模型', 'text'], ['source.params_b', '参数量 (B)', 'number'],
  ]},
  { title: '训练参数', fields: [
    ['train.method', '方法', 'select', ['chunkft', 'lora', 'full_ds']], ['train.chunk_num', 'chunk 数', 'number'],
    ['train.seq_len', '序列长度 (block)', 'number'], ['train.lr', '学习率', 'number'], ['train.epochs', '轮数', 'number'],
    ['train.batch_size', 'batch size', 'number'], ['train.max_steps', '最大步数 (空=按轮数)', 'number'],
    ['train.fp16', 'fp16 混合精度', 'bool'],
  ]},
  { title: '硬件', fields: [
    ['hardware.ram_gb', '内存 (GB)', 'number'], ['hardware.vram_gb', '显存 (GB)', 'number'],
  ]},
  { title: '反编译引擎', fields: [
    ['decompile.engine', '引擎', 'select', ['ghidra', 'claude']], ['decompile.decompile_benign', '良性样本也反编译', 'bool'],
  ]},
];
function getp(o, p) { return p.split('.').reduce((x, k) => x[k], o); }
function setp(o, p, v) { const ks = p.split('.'); const l = ks[ks.length - 1]; ks.slice(0, -1).reduce((x, k) => x[k], o)[l] = v; }

async function loadConfig() {
  config = await j('/api/config');
  $('#cfg-form').innerHTML = FORM.map(g =>
    '<div class="group"><h4>' + g.title + '</h4>' + g.fields.map(f => {
      const [path, label, type, extra] = f;
      const val = getp(config, path);
      let input;
      if (type === 'bool') input = '<input type="checkbox" data-path="' + path + '" ' + (val ? 'checked' : '') + '>';
      else if (type === 'select') input = '<select data-path="' + path + '">' + extra.map(o =>
        '<option ' + (String(val) === o ? 'selected' : '') + '>' + o + '</option>').join('') + '</select>';
      else if (type === 'number') input = '<input type="number" step="any" data-path="' + path + '" value="' + (val === null ? '' : val) + '">';
      else input = '<input type="text" data-path="' + path + '" value="' + (val === null ? '' : val) + '">';
      return '<div class="row"><label>' + label + '</label>' + input + '</div>';
    }).join('') + '</div>').join('');
}

$('#cfg-save').onclick = async () => {
  $$('#cfg-form [data-path]').forEach(el => {
    const p = el.dataset.path;
    if (el.type === 'checkbox') setp(config, p, el.checked);
    else if (el.type === 'number') setp(config, p, el.value === '' ? null : parseFloat(el.value));
    else setp(config, p, el.value);
  });
  try {
    await fetch('/api/config', { method: 'POST', headers: {'content-type': 'application/json', 'Authorization': 'Bearer ' + authToken},
      body: JSON.stringify(config) });
    $('#cfg-msg').textContent = '已保存'; $('#cfg-msg').className = 'msg';
  } catch (e) { $('#cfg-msg').textContent = '保存失败: ' + e.message; $('#cfg-msg').className = 'msg err'; }
};

// ---- train ----
$('#train-start').onclick = async () => {
  const target = $('#train-target').value;
  $('#train-start').disabled = true;
  $('#train-status').textContent = '已提交…';
  setSide('busy', '训练中');
  try {
    const r = await fetch('/api/actions/train', { method: 'POST',
      headers: {'content-type': 'application/json', 'Authorization': 'Bearer ' + authToken},
      body: JSON.stringify({target_id: target}) }).then(x => x.json());
    $('#train-status').textContent = '运行中 · ' + r.job_id;
    poll(target);
  } catch (e) { $('#train-status').textContent = '失败: ' + e.message; $('#train-start').disabled = false; setSide('ok', '服务就绪'); }
};

function poll(target) {
  clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const log = await j('/api/train/log?target_id=' + target);
      const el = $('#log');
      el.textContent = log.log || '（等待日志…）';
      el.scrollTop = el.scrollHeight;
      const loss = await j('/api/train/loss?target_id=' + target);
      if (loss.losses.length) drawChart($('#live-chart'), [{label: target, losses: loss.losses}]);
      const jobs = await j('/api/jobs');
      const running = jobs.some(x => x.kind === 'train' && x.status === 'running');
      if (!running) {
        clearInterval(pollTimer);
        $('#train-start').disabled = false;
        $('#train-status').textContent = '完成';
        setSide('ok', '服务就绪');
        loadRuns();
      }
    } catch (e) {}
  }, 2000);
}

// ---- results ----
let runsCache = [];
async function loadRuns() {
  runsCache = await j('/api/runs');
  const tb = $('#runs-tbody');
  tb.innerHTML = runsCache.map(r => {
    const loss = r.metrics && (r.metrics.train_loss ?? '');
    return '<tr data-id="' + r.id + '"><td><input type="checkbox" class="cmp" value="' + r.id + '"></td><td>' + r.id +
      '</td><td class="mono">' + r.model_name + '</td><td><span class="pill ' + r.status + '">' + r.status + '</span></td>' +
      '<td>' + (loss === '' ? '—' : loss) + '</td><td class="muted">' + (r.finished_at || '') + '</td></tr>';
  }).join('');
  tb.querySelectorAll('tr').forEach(tr => tr.onclick = (e) => {
    if (e.target.tagName === 'INPUT') return;
    showLoss(tr.dataset.id, tr);
  });
}

async function showLoss(id, tr) {
  $$('#runs-tbody tr').forEach(x => x.classList.remove('sel'));
  tr.classList.add('sel');
  const data = await j('/api/runs/' + id + '/loss');
  $('#loss-panel').style.display = 'block';
  $('#loss-title').textContent = 'loss 曲线 · run #' + id;
  drawChart($('#loss-chart'), [{label: 'run #' + id, losses: data.losses}]);
}

$('#compare-btn').onclick = async () => {
  const ids = [...$$('.cmp:checked')].map(c => c.value);
  if (!ids.length) { $('#loss-title').textContent = '请先勾选要对比的 run'; return; }
  const series = [];
  for (const id of ids) {
    const data = await j('/api/runs/' + id + '/loss');
    const run = runsCache.find(r => String(r.id) === String(id));
    series.push({label: 'run #' + id + ' · ' + (run ? run.model_name.split('/').pop() : ''), losses: data.losses});
  }
  $('#loss-panel').style.display = 'block';
  $('#loss-title').textContent = 'loss 对比（' + series.length + ' 条）';
  drawChart($('#loss-chart'), series);
};

// ---- chart ----
function drawChart(container, series) {
  const all = series.flatMap(s => s.losses);
  if (!all.length) { container.innerHTML = '<div class="empty">无逐步 loss</div>'; return; }
  const w = container.clientWidth || 600, h = 280, padL = 40, padR = 16, padT = 16, padB = 30;
  const min = Math.min(...all), max = Math.max(...all), range = (max - min) || 1;
  const maxN = Math.max(...series.map(s => s.losses.length));
  const X = i => padL + (maxN <= 1 ? 0 : (i / (maxN - 1)) * (w - padL - padR));
  const Y = v => h - padB - ((v - min) / range) * (h - padT - padB);
  let paths = '', legend = '';
  series.forEach((s, si) => {
    const color = PALETTE[si % PALETTE.length];
    const pts = s.losses.map((v, i) => X(i).toFixed(1) + ',' + Y(v).toFixed(1)).join(' ');
    paths += '<polyline points="' + pts + '" fill="none" stroke="' + color + '" stroke-width="2"/>';
    legend += '<span style="margin-right:14px;font-size:12px;color:var(--muted)"><span style="color:' + color + '">●</span> ' + s.label + '</span>';
  });
  container.innerHTML = '<svg width="100%" height="' + h + '" viewBox="0 0 ' + w + ' ' + h + '">' +
    '<line x1="' + padL + '" y1="' + (h - padB) + '" x2="' + (w - padR) + '" y2="' + (h - padB) + '" stroke="#232B3A"/>' +
    paths +
    '<text x="' + (w - padR) + '" y="' + (h - 6) + '" fill="#8593A6" font-size="11" text-anchor="end">step</text>' +
    '<text x="' + padL + '" y="' + (padT - 6) + '" fill="#8593A6" font-size="11">loss ' + max.toFixed(3) + '</text>' +
    '<text x="' + padL + '" y="' + (h - padB - 6) + '" fill="#8593A6" font-size="11">' + min.toFixed(3) + '</text></svg>' +
    '<div style="margin-top:10px">' + legend + '</div>';
}

// ---- samples / corpus ----
function esc(s) { return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

async function loadSamples(q) {
  const samples = await j('/api/samples?q=' + encodeURIComponent(q || '') + '&limit=100');
  const tb = $('#samples-tbody');
  if (!samples.length) { tb.innerHTML = '<tr><td colspan="5" class="muted">没有匹配的样本</td></tr>'; return; }
  tb.innerHTML = samples.map(s => {
    const lb = s.label === 'malicious' ? '<span class="pill failed">恶意</span>'
             : s.label === 'benign' ? '<span class="pill done">良性</span>' : '<span class="muted">—</span>';
    const code = (s.has_c ? 'C' : '·') + (s.has_asm ? ' · ASM' : '');
    return '<tr data-sha="' + s.sha256 + '"><td class="mono">' + s.sha256.slice(0, 12) + '…</td><td>' + lb +
      '</td><td>' + (s.family || '—') + '</td><td class="mono muted">' + (s.av_signature || '—') +
      '</td><td class="muted">' + code + '</td></tr>';
  }).join('');
  tb.querySelectorAll('tr').forEach(tr => tr.onclick = () => showSample(tr.dataset.sha, tr));
}

async function showSample(sha, tr) {
  $$('#samples-tbody tr').forEach(x => x.classList.remove('sel'));
  tr.classList.add('sel');
  const d = await j('/api/samples/' + sha);
  $('#sample-detail').style.display = 'block';
  $('#sample-detail').innerHTML = codeDetail(d);
}

async function loadCorpus() {
  const corpus = await j('/api/corpus?limit=100');
  const tb = $('#corpus-tbody');
  if (!corpus.length) { tb.innerHTML = '<tr><td colspan="5" class="muted">语料库为空</td></tr>'; return; }
  tb.innerHTML = corpus.map(c => {
    const code = (c.has_c ? 'C' : '·') + (c.has_asm ? ' · ASM' : '');
    return '<tr data-id="' + c.id + '"><td>' + c.id + '</td><td class="mono">' + c.sha256.slice(0, 12) + '…</td>' +
      '<td>' + (c.family || '—') + '</td><td class="mono muted">' + (c.signature || '—') +
      '</td><td class="muted">' + code + '</td></tr>';
  }).join('');
  tb.querySelectorAll('tr').forEach(tr => tr.onclick = () => showCorpusEntry(tr.dataset.id, tr));
}

async function showCorpusEntry(id, tr) {
  $$('#corpus-tbody tr').forEach(x => x.classList.remove('sel'));
  tr.classList.add('sel');
  const d = await j('/api/corpus/' + id);
  $('#corpus-detail').style.display = 'block';
  $('#corpus-detail').innerHTML = codeDetail(d);
}

function codeDetail(d) {
  const lb = d.label === 'malicious' ? '<span class="pill failed">恶意</span>'
           : d.label === 'benign' ? '<span class="pill done">良性</span>' : '<span class="muted">—</span>';
  const sig = d.av_signature || d.signature || '—';
  return '<div style="margin-bottom:12px;font-size:13px">' + lb +
    ' <span class="muted">家族</span> ' + esc(d.family || '—') +
    ' <span class="muted" style="margin-left:12px">签名</span> <span class="mono">' + esc(sig) + '</span>' +
    (d.decompile_engine ? ' <span class="muted" style="margin-left:12px">引擎</span> ' + esc(d.decompile_engine) : '') +
    '</div>' +
    '<div class="code-grid">' +
    '<div><div class="code-label">反编译 C</div><pre class="mono">' + esc(d.decompiled_c || '（无）') + '</pre></div>' +
    '<div><div class="code-label">反汇编</div><pre class="mono">' + esc(d.disassembly || '（无）') + '</pre></div>' +
    '</div>';
}

initAuth().then(() => showTab('overview'));
</script>
</body>
</html>
"""
