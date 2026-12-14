"""
demo.py — JEPA LLM Router Interactive Demo
Run:  pip install flask  then  python demo.py
Open: http://localhost:5000
"""
import threading
import numpy as np
from flask import Flask, jsonify, request, render_template_string

import data as D
import train_jepa as T
from models import JEPARouter
from baselines import KNNRouter, MLPRouter

app = Flask(__name__)
state = {}   # filled after training


# ── Training (runs in background thread) ─────────────────────────────────────
def train():
    print("⏳ Training JEPA router (this takes ~60s)…", flush=True)
    world = D.World(seed=0)
    tr_raw = D.generate(world, 1500, 100)

    # save normalisation stats for live inference
    qm = tr_raw["q"].mean(0);  qs = tr_raw["q"].std(0) + 1e-6
    rm = tr_raw["R"].reshape(-1, D.D_R).mean(0)
    rs = tr_raw["R"].reshape(-1, D.D_R).std(0) + 1e-6

    tr = dict(tr_raw)
    tr["q"] = ((tr_raw["q"] - qm) / qs).astype(np.float32)
    tr["R"] = ((tr_raw["R"] - rm) / rs).astype(np.float32)

    M = 3
    router = JEPARouter(M, D.D_Q, D.D_R, seed=0)
    T.stage1_pretrain(router, tr["q"], tr["R"][:, :M], epochs=25, seed=0)
    T.fit_energy(router, tr["q"], tr["R"][:, :M], seed=0)
    T.stage2_quality(router, tr["q"][:300], tr["Q"][:300, :M], seed=0)

    mlp = MLPRouter(D.D_Q, M, seed=0).fit(tr["q"][:300], tr["Q"][:300, :M])
    knn = KNNRouter().fit(tr["q"][:300], tr["Q"][:300, :M])

    state.update(world=world, router=router, mlp=mlp, knn=knn,
                 qm=qm, qs=qs, M=M)
    print("✅ Ready! Open http://localhost:5000", flush=True)


# ── API endpoint ──────────────────────────────────────────────────────────────
@app.route("/api/route", methods=["POST"])
def route():
    if not state:
        return jsonify({"error": "still_training"}), 503

    d  = request.json
    ti = int(d["task"])
    df = float(d["difficulty"])
    lm = float(d["lam"])

    world = state["world"]
    q_raw = (world.centers[ti]
             + world.diff_dir * ((df - 0.5) * 3)).astype(np.float32)
    q = ((q_raw - state["qm"]) / state["qs"])[None]   # (1, D_Q)

    M     = state["M"]
    costs = D.COST_NORM[:M]

    def choose(scores):
        return int(np.argmax(np.array(scores) - lm * costs))

    jscores = state["router"].quality_all(q, M)[0].tolist()
    jenergy = state["router"].energy_all(q, M)[0].tolist()
    mscores = state["mlp"].predict(q)[0].tolist()
    kscores = state["knn"].predict(q)[0].tolist()

    return jsonify({
        "models": D.MODEL_NAMES[:M],
        "costs":  costs.tolist(),
        "task":   D.TASKS[ti],
        "diff":   df,
        "jepa":  {"scores": jscores, "energy": jenergy, "choice": choose(jscores)},
        "mlp":   {"scores": mscores, "choice": choose(mscores)},
        "knn":   {"scores": kscores, "choice": choose(kscores)},
    })


# ── HTML dashboard ────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>JEPA LLM Router — Live Demo</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',sans-serif;background:#07090f;color:#e2e8f0;min-height:100vh;
  background-image:radial-gradient(ellipse at 15% 60%,rgba(30,64,175,.18) 0%,transparent 55%),
                   radial-gradient(ellipse at 85% 15%,rgba(126,34,206,.12) 0%,transparent 50%)}

/* ── Loading overlay ── */
#loading{position:fixed;inset:0;background:rgba(7,9,15,.92);display:flex;align-items:center;
  justify-content:center;flex-direction:column;gap:18px;z-index:999;backdrop-filter:blur(6px)}
.spinner{width:44px;height:44px;border:3px solid rgba(99,102,241,.25);border-top-color:#6366f1;
  border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
#loading h2{font-size:1.05rem;color:#a5b4fc;font-weight:600}
#loading p{font-size:.78rem;color:#475569}

/* ── Header ── */
header{padding:16px 28px;border-bottom:1px solid rgba(255,255,255,.06);
  display:flex;align-items:center;gap:14px;background:rgba(255,255,255,.02)}
header h1{font-size:1.3rem;font-weight:800;
  background:linear-gradient(135deg,#60a5fa,#a78bfa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hbadge{padding:3px 11px;border-radius:100px;font-size:.7rem;font-weight:700}
.b-blue{background:rgba(99,102,241,.18);border:1px solid rgba(99,102,241,.35);color:#a5b4fc}
.b-green{background:rgba(52,211,153,.12);border:1px solid rgba(52,211,153,.3);color:#34d399;margin-left:auto}

/* ── Layout ── */
.layout{display:grid;grid-template-columns:280px 1fr;height:calc(100vh - 61px)}

/* ── Sidebar ── */
.sidebar{padding:22px;border-right:1px solid rgba(255,255,255,.06);
  background:rgba(255,255,255,.015);overflow-y:auto;display:flex;flex-direction:column;gap:22px}
.slabel{font-size:.68rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
  color:#475569;margin-bottom:10px}

/* Task buttons */
.task-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.tbtn{padding:8px 10px;border-radius:8px;border:1px solid rgba(255,255,255,.08);
  background:rgba(255,255,255,.04);color:#94a3b8;cursor:pointer;font-size:.76rem;
  font-weight:500;transition:all .2s;text-align:center;font-family:inherit}
.tbtn:hover{background:rgba(99,102,241,.15);border-color:rgba(99,102,241,.3);color:#c7d2fe}
.tbtn.active{background:rgba(99,102,241,.22);border-color:#6366f1;color:#a5b4fc;font-weight:700}

/* Sliders */
.sg{display:flex;flex-direction:column;gap:8px}
.sh{display:flex;justify-content:space-between;align-items:center}
.sl{font-size:.82rem;font-weight:500;color:#cbd5e1}
.sv{font-size:.85rem;font-weight:800;color:#60a5fa;min-width:38px;text-align:right}
input[type=range]{-webkit-appearance:none;width:100%;height:4px;border-radius:2px;
  background:rgba(255,255,255,.1);outline:none;cursor:pointer}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;
  border-radius:50%;background:#6366f1;cursor:pointer;transition:transform .15s;
  box-shadow:0 0 8px rgba(99,102,241,.6)}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.25)}
.sr{display:flex;justify-content:space-between;font-size:.68rem;color:#334155}

/* Info cards */
.ibox{background:rgba(99,102,241,.07);border:1px solid rgba(99,102,241,.18);
  border-radius:10px;padding:14px;font-size:.76rem;color:#94a3b8;line-height:1.65}
.ibox strong{color:#a5b4fc}
.ibox2{background:rgba(52,211,153,.05);border:1px solid rgba(52,211,153,.18);
  border-radius:10px;padding:14px;font-size:.76rem;color:#94a3b8;line-height:1.65}
.ibox2 strong{color:#34d399}

/* ── Main ── */
.main{padding:22px;overflow-y:auto;display:flex;flex-direction:column;gap:18px}

/* Model cards */
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.card{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);
  border-radius:14px;padding:18px;transition:all .35s;position:relative;overflow:hidden}
.card.chosen{background:rgba(99,102,241,.09);border-color:rgba(99,102,241,.45);
  box-shadow:0 0 28px rgba(99,102,241,.15),inset 0 0 20px rgba(99,102,241,.04)}
.chosen-tag{position:absolute;top:12px;right:12px;
  background:linear-gradient(135deg,#4f46e5,#7c3aed);color:#fff;
  font-size:.62rem;font-weight:700;padding:3px 9px;border-radius:100px;letter-spacing:.05em}
.mname{font-size:.9rem;font-weight:700;color:#e2e8f0;margin-bottom:3px}
.mcost{font-size:.72rem;color:#475569;margin-bottom:16px}
.bar-label{font-size:.7rem;color:#475569;display:flex;justify-content:space-between;margin-bottom:5px}
.bar-bg{height:7px;background:rgba(255,255,255,.07);border-radius:4px;overflow:hidden;margin-bottom:12px}
.bar-fill{height:100%;border-radius:4px;transition:width .5s cubic-bezier(.4,0,.2,1);
  background:linear-gradient(90deg,#3b82f6,#6366f1)}
.bar-fill.chosen-fill{background:linear-gradient(90deg,#6366f1,#8b5cf6)}
.qscore{font-size:1.5rem;font-weight:800;color:#60a5fa}
.ebadge{margin-top:12px;padding:6px 10px;border-radius:7px;background:rgba(255,255,255,.04);
  font-size:.72rem;color:#64748b;display:flex;justify-content:space-between;align-items:center}
.eval{font-weight:700;color:#fbbf24}

/* Decision banner */
.banner{background:rgba(99,102,241,.09);border:1px solid rgba(99,102,241,.22);
  border-radius:12px;padding:16px 22px;display:flex;align-items:center;gap:18px}
.bicon{font-size:1.8rem}
.btitle{font-size:1rem;font-weight:700;color:#a5b4fc;margin-bottom:3px}
.bsub{font-size:.76rem;color:#475569}
.bchip{margin-left:auto;background:linear-gradient(135deg,#4f46e5,#7c3aed);color:#fff;
  padding:10px 20px;border-radius:10px;font-weight:800;font-size:.95rem;white-space:nowrap;
  min-width:130px;text-align:center}

/* Comparison table */
.table{background:rgba(255,255,255,.02);border:1px solid rgba(255,255,255,.06);
  border-radius:12px;overflow:hidden}
.thead{padding:12px 20px;font-size:.68rem;font-weight:700;letter-spacing:.08em;
  text-transform:uppercase;color:#334155;border-bottom:1px solid rgba(255,255,255,.06)}
.tgrid{display:grid;grid-template-columns:70px 1fr 90px 80px 90px}
.trow{display:grid;grid-template-columns:70px 1fr 90px 80px 90px;
  padding:13px 20px;border-bottom:1px solid rgba(255,255,255,.04);
  align-items:center;font-size:.81rem;transition:background .2s}
.trow:hover{background:rgba(255,255,255,.02)}
.trow:last-child{border-bottom:none}
.chip{display:inline-block;padding:3px 9px;border-radius:100px;font-size:.68rem;font-weight:700}
.cj{background:rgba(99,102,241,.18);color:#a5b4fc;border:1px solid rgba(99,102,241,.3)}
.cm{background:rgba(251,146,60,.14);color:#fb923c;border:1px solid rgba(251,146,60,.28)}
.ck{background:rgba(52,211,153,.12);color:#34d399;border:1px solid rgba(52,211,153,.25)}
.tc-choice{font-weight:700;color:#e2e8f0}
.tc-score{color:#60a5fa;font-weight:600}
.tc-cost{color:#fbbf24}
.tc-util{color:#94a3b8}
</style>
</head>
<body>

<div id="loading">
  <div class="spinner"></div>
  <h2>Training JEPA Router…</h2>
  <p>Stage 1 self-supervised pre-training + Stage 2 quality head</p>
</div>

<header>
  <span style="font-size:1.5rem">🧠</span>
  <h1>JEPA LLM Router</h1>
  <span class="hbadge b-blue">Live Demo</span>
  <span class="hbadge b-green">300 labels · 3 models · JAX</span>
</header>

<div class="layout">
  <aside class="sidebar">
    <div>
      <div class="slabel">Task Type</div>
      <div class="task-grid">
        <button class="tbtn active" onclick="setTask(0,this)">🔍 Factual QA</button>
        <button class="tbtn" onclick="setTask(1,this)">📄 Summary</button>
        <button class="tbtn" onclick="setTask(2,this)">💻 Code</button>
        <button class="tbtn" onclick="setTask(3,this)">🔢 Math</button>
        <button class="tbtn" onclick="setTask(4,this)" style="grid-column:span 2">🎨 Creative Writing</button>
      </div>
    </div>

    <div class="sg">
      <div class="sh">
        <span class="sl">Query Difficulty</span>
        <span class="sv" id="dv">0.50</span>
      </div>
      <input type="range" id="ds" min="10" max="90" value="50" step="5"
        oninput="document.getElementById('dv').textContent=(this.value/100).toFixed(2);go()">
      <div class="sr"><span>Easy</span><span>Hard</span></div>
    </div>

    <div class="sg">
      <div class="sh">
        <span class="sl">Cost Sensitivity λ</span>
        <span class="sv" id="lv">0.30</span>
      </div>
      <input type="range" id="ls" min="0" max="150" value="30" step="5"
        oninput="document.getElementById('lv').textContent=(this.value/100).toFixed(2);go()">
      <div class="sr"><span>Quality first</span><span>Cost first</span></div>
    </div>

    <div class="ibox">
      <strong>How JEPA routes</strong><br><br>
      The context encoder embeds the query.
      The predictor asks <em>"what would model M's response look like?"</em>
      for each model. The quality head scores the predicted latents.<br><br>
      <strong>Decision:</strong> argmax(quality − λ × cost)
    </div>

    <div class="ibox2">
      <strong>Training used</strong><br>
      • Stage 1: 1 500 unlabelled logs (no judge)<br>
      • Stage 2: only 300 quality labels<br>
      • Baselines: same 300 labels (fair)
    </div>
  </aside>

  <main class="main">
    <div class="cards" id="cards"></div>

    <div class="banner">
      <div class="bicon">⚡</div>
      <div>
        <div class="btitle" id="btitle">JEPA Routing Decision</div>
        <div class="bsub" id="bsub">Waiting for model…</div>
      </div>
      <div class="bchip" id="bchip">—</div>
    </div>

    <div class="table">
      <div class="tgrid thead">
        <div>Method</div><div>Chosen Model</div>
        <div>Quality</div><div>Cost</div><div>Utility</div>
      </div>
      <div class="trow">
        <div><span class="chip cj">JEPA</span></div>
        <div class="tc-choice" id="jc">—</div>
        <div class="tc-score"  id="jq">—</div>
        <div class="tc-cost"   id="jco">—</div>
        <div class="tc-util"   id="ju">—</div>
      </div>
      <div class="trow">
        <div><span class="chip cm">MLP</span></div>
        <div class="tc-choice" id="mc">—</div>
        <div class="tc-score"  id="mq">—</div>
        <div class="tc-cost"   id="mco">—</div>
        <div class="tc-util"   id="mu">—</div>
      </div>
      <div class="trow">
        <div><span class="chip ck">kNN</span></div>
        <div class="tc-choice" id="kc">—</div>
        <div class="tc-score"  id="kq">—</div>
        <div class="tc-cost"   id="kco">—</div>
        <div class="tc-util"   id="ku">—</div>
      </div>
    </div>
  </main>
</div>

<script>
const ICONS  = ['🏃','🚶','🏋'];
const COSTLB = ['1×','4×','15×'];
let task = 0, timer = null;

function setTask(i, btn) {
  task = i;
  document.querySelectorAll('.tbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  go();
}

function go() {
  clearTimeout(timer);
  timer = setTimeout(fetchRoute, 90);
}

function fetchRoute() {
  const diff = parseFloat(document.getElementById('ds').value) / 100;
  const lam  = parseFloat(document.getElementById('ls').value) / 100;
  fetch('/api/route', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({task, difficulty: diff, lam})
  }).then(r => r.status === 503 ? null : r.json())
    .then(d => { if (d) render(d, lam); });
}

function render(d, lam) {
  document.getElementById('loading').style.display = 'none';
  const models = d.models, costs = d.costs;
  const jc = d.jepa.choice;

  // cards
  document.getElementById('cards').innerHTML = d.models.map((name, i) => {
    const q = d.jepa.scores[i], en = d.jepa.energy[i], chosen = i === jc;
    return `<div class="card${chosen?' chosen':''}">
      ${chosen ? '<div class="chosen-tag">✓ JEPA Picks</div>' : ''}
      <div class="mname">${ICONS[i]} ${name}</div>
      <div class="mcost">Relative cost: ${COSTLB[i]}</div>
      <div class="bar-label"><span>Predicted Quality</span><span class="qscore">${q.toFixed(2)}</span></div>
      <div class="bar-bg"><div class="bar-fill${chosen?' chosen-fill':''}" style="width:${(q*100).toFixed(0)}%"></div></div>
      <div class="ebadge"><span>Uncertainty (energy)</span><span class="eval">${en.toFixed(3)}</span></div>
    </div>`;
  }).join('');

  // banner
  document.getElementById('btitle').textContent = `Routing to: ${models[jc]}`;
  document.getElementById('bsub').textContent =
    `Quality ${d.jepa.scores[jc].toFixed(3)} · Cost ${COSTLB[jc]} · Task: ${d.task} · Difficulty ${d.diff.toFixed(2)}`;
  document.getElementById('bchip').textContent = models[jc];

  // table helper
  function fill(prefix, method) {
    const c = method.choice, q = method.scores[c], co = costs[c];
    document.getElementById(prefix+'c').textContent  = models[c];
    document.getElementById(prefix+'q').textContent  = q.toFixed(3);
    document.getElementById(prefix+'co').textContent = COSTLB[c];
    document.getElementById(prefix+'u').textContent  = (q - lam*co).toFixed(3);
  }
  fill('j', d.jepa); fill('m', d.mlp); fill('k', d.knn);
}

// poll until model is ready
(function poll() {
  fetch('/api/route', {method:'POST',headers:{'Content-Type':'application/json'},
    body: JSON.stringify({task:0,difficulty:0.5,lam:0.3})})
  .then(r => r.status === 503 ? (setTimeout(poll,2500), null) : r.json())
  .then(d => { if(d) render(d, 0.3); });
})();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


if __name__ == "__main__":
    threading.Thread(target=train, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False)
