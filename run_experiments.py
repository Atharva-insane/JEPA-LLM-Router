"""
run_experiments.py -- runs every experiment, saves results.json and figures/.

  E1  cost-vs-quality Pareto (full labels)            JEPA vs baselines
  E2  label efficiency (labels per stage-2 / baselines) the main JEPA hypothesis
  E3  adding an UNSEEN model from k samples           the second JEPA hypothesis
  E4  energy (JEPA error) as an escalation signal     uncertainty hypothesis

Usage:  python run_experiments.py            (3 seeds, ~ a few minutes on CPU)
        python run_experiments.py --quick    (1 seed, smoke test)
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data as D
from models import JEPARouter
from baselines import KNNRouter, MLPRouter
import train_jepa as T
import evaluate as E

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
SEEDS = [0] if args.quick else [0, 1, 2]
N_TRAIN, N_TEST = (1500, 1000) if args.quick else (2000, 2000)
N_LABELS = [30, 100, 300, 1000, N_TRAIN]
K_NEW = [5, 20, 50, 200]
EPOCHS = 15 if args.quick else 30
M = 3                                              # seen models (small, mid, large)
COST3, COST4 = D.COST_NORM[:3], D.COST_NORM
os.makedirs("figures", exist_ok=True)


def build_jepa(tr, n_labels, seed):
    """Stage 1 + 1b on ALL unlabeled logs, stage 2 on the first n_labels labelled queries."""
    m = JEPARouter(M, D.D_Q, D.D_R, seed=seed)
    hist = T.stage1_pretrain(m, tr["q"], tr["R"][:, :M], epochs=EPOCHS, seed=seed)
    T.fit_energy(m, tr["q"], tr["R"][:, :M], seed=seed)
    T.stage2_quality(m, tr["q"][:n_labels], tr["Q"][:n_labels, :M], seed=seed)
    return m, hist


def sup_arch(tr, n_labels, seed):
    m = JEPARouter(M, D.D_Q, D.D_R, seed=seed)
    T.supervised_same_arch(m, tr["q"][:n_labels], tr["Q"][:n_labels, :M], seed=seed)
    return m


res = dict(E1={}, E2={}, E3={}, E4={})
curves0, diag0 = {}, None
for seed in SEEDS:
    print(f"=== seed {seed} ===", flush=True)
    world = D.World(0)
    tr, te = D.standardize(D.generate(world, N_TRAIN, 100 + seed), D.generate(world, N_TEST, 200 + seed))
    qte, Qte = te["q"], te["Q"]
    Q3 = Qte[:, :M]

    # ---------- E1: Pareto, all labels ----------
    jepa, hist = build_jepa(tr, N_TRAIN, seed)
    sup = sup_arch(tr, N_TRAIN, seed)
    mlp = MLPRouter(D.D_Q, M, seed=seed).fit(tr["q"], tr["Q"][:, :M])
    knn = KNNRouter().fit(tr["q"], tr["Q"][:, :M])
    preds = {"JEPA router": jepa.quality_all(qte, M),
             "Supervised (same arch, no JEPA)": sup.quality_all(qte, M),
             "MLP router": mlp.predict(te["q"]),
             "kNN router": knn.predict(te["q"]),
             "Random router": np.random.default_rng(seed).random(Q3.shape)}
    rng = np.random.default_rng(seed)
    for name, qh in preds.items():
        if name == "Random router":
            # random: pick a model uniformly (lam-independent)
            ch = rng.integers(0, M, len(Q3)); qa, ca = E.outcome(Q3, COST3, ch)
            curve = np.array([[ca, qa]])
        else:
            curve = E.pareto(qh, Q3, COST3)
        r = res["E1"].setdefault(name, dict(regret=[], q_at_30=[], q_at_50=[]))
        r["regret"].append(E.regret(qh, Q3, COST3) if name != "Random router" else
                           float(np.mean([(Q3 - l * COST3).max(1).mean() - (Q3[np.arange(len(Q3)), ch] - l * COST3[ch]).mean() for l in E.REGRET_LAMS])))
        if name != "Random router":
            r["q_at_30"].append(E.quality_at_budget(curve, 0.30)); r["q_at_50"].append(E.quality_at_budget(curve, 0.50))
        if seed == SEEDS[0]:
            curves0[name] = curve
    orc = E.pareto(Q3, Q3, COST3)
    if seed == SEEDS[0]:
        curves0["Oracle"] = orc
        curves0["_always"] = [E.outcome(Q3, COST3, np.full(len(Q3), m)) for m in range(M)]
        diag0 = hist
    res["E1"].setdefault("Oracle", dict(regret=[0.0], q_at_30=[], q_at_50=[]))["q_at_30"].append(E.quality_at_budget(orc, .30))
    res["E1"]["Oracle"]["q_at_50"].append(E.quality_at_budget(orc, .50))
    for m in range(M):
        qa, ca = E.outcome(Q3, COST3, np.full(len(Q3), m))
        res["E1"].setdefault(f"Always {D.MODEL_NAMES[m]}", dict(q=[], c=[]))["q"].append(float(qa))
        res["E1"][f"Always {D.MODEL_NAMES[m]}"]["c"].append(float(ca))

    # ---------- E2: label efficiency ----------
    for n in N_LABELS:
        jm, _ = build_jepa(tr, n, seed) if n != N_TRAIN else (jepa, None)
        rows = {"JEPA (stage1 unlabeled + stage2)": jm.quality_all(qte, M),
                "Supervised (same arch, no JEPA)": (sup if n == N_TRAIN else sup_arch(tr, n, seed)).quality_all(qte, M),
                "MLP router": (mlp if n == N_TRAIN else MLPRouter(D.D_Q, M, seed=seed).fit(tr["q"][:n], tr["Q"][:n, :M])).predict(te["q"]),
                "kNN router": (knn if n == N_TRAIN else KNNRouter().fit(tr["q"][:n], tr["Q"][:n, :M])).predict(te["q"])}
        for name, qh in rows.items():
            res["E2"].setdefault(name, {}).setdefault(str(n), []).append(E.regret(qh, Q3, COST3))
    print("  E2 done", flush=True)

    # ---------- E3: unseen model ----------
    base_preds = dict(jepa=jepa.quality_all(qte, M), mlp=mlp.predict(te["q"]), knn=knn.predict(te["q"]))
    for k in K_NEW:
        qk, rk, yk = tr["q"][:k], tr["R"][:k, 3], tr["Q"][:k, 3]
        new = T.adapt_new_model(jepa, qk, rk, yk, seed=seed)
        jq = new.quality_all(qte, 4)
        mq = np.concatenate([base_preds["mlp"], mlp.new_head(qk, yk)(te["q"])[:, None]], 1)
        kn = KNNRouter(k=5).fit(qk, yk[:, None]).predict(te["q"])
        kq = np.concatenate([base_preds["knn"], kn.reshape(-1, 1)], 1)
        for name, qh in {"JEPA (new embedding only)": jq, "MLP (frozen trunk + new head)": mq, "kNN router": kq}.items():
            res["E3"].setdefault(name, {}).setdefault(str(k), []).append(E.regret(qh, Qte, COST4))
    # reference: not adding the new model at all
    res["E3"].setdefault("Ignore new model", {}).setdefault("0", []).append(
        E.regret(np.concatenate([base_preds["jepa"], np.zeros((len(Qte), 1))], 1), Qte, COST4))
    print("  E3 done", flush=True)

    # ---------- E4: energy-based escalation (lam=0.3) ----------
    lam, idx = 0.3, np.arange(len(Q3))
    qh = jepa.quality_all(qte, M)
    ch = E.choose(qh, COST3, lam)
    en = jepa.energy_all(qte, M)[idx, ch]
    order = np.argsort(-en)
    rnd = np.random.default_rng(seed).permutation(len(en))
    for frac in [0, .05, .1, .2, .3, .5]:
        n_esc = int(frac * len(en))
        for tag, who in (("energy", order), ("random", rnd)):
            c2 = ch.copy(); c2[who[:n_esc]] = M - 1                    # escalate to the large model
            qa, ca = E.outcome(Q3, COST3, c2)
            res["E4"].setdefault(tag, {}).setdefault(str(frac), []).append([float(qa), float(ca)])

# ---------------- aggregate & save ----------------
def ms(x): return [float(np.mean(x)), float(np.std(x))]
summary = {}
for k, v in res["E1"].items():
    summary[k] = {a: ms(b) for a, b in v.items()}
summary_all = dict(E1=summary,
                   E2={n: {k: ms(v) for k, v in d.items()} for n, d in res["E2"].items()},
                   E3={n: {k: ms(v) for k, v in d.items()} for n, d in res["E3"].items()},
                   E4={t: {f: np.mean(v, 0).tolist() for f, v in d.items()} for t, d in res["E4"].items()},
                   seeds=SEEDS)
json.dump(summary_all, open("results.json", "w"), indent=1)

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
COL = {"JEPA router": "#1f6feb", "JEPA (stage1 unlabeled + stage2)": "#1f6feb", "JEPA (new embedding only)": "#1f6feb",
       "MLP router": "#e07b00", "MLP (frozen trunk + new head)": "#e07b00", "kNN router": "#2a9d4b",
       "Supervised (same arch, no JEPA)": "#9b59b6", "Oracle": "#222222", "Random router": "#999999"}

fig, ax = plt.subplots(figsize=(7, 4.6))
for name in ["Oracle", "JEPA router", "Supervised (same arch, no JEPA)", "MLP router", "kNN router"]:
    c = curves0[name]; c = c[np.argsort(c[:, 0])]
    ax.plot(c[:, 0], c[:, 1], "--" if name == "Oracle" else "-", color=COL[name], lw=2, label=name)
rc = curves0["Random router"][0]; ax.scatter(*rc, color=COL["Random router"], marker="x", s=70, label="Random router", zorder=5)
for m, (qa, ca) in enumerate(curves0["_always"]):
    ax.scatter(ca, qa, color="k", s=25); ax.annotate(f"always {D.MODEL_NAMES[m]}", (ca, qa), textcoords="offset points", xytext=(6, -12), fontsize=9)
ax.set_xlabel("average cost per query (normalised)"); ax.set_ylabel("average quality (judge score)")
ax.set_title("E1: cost-quality trade-off (test set)"); ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout(); fig.savefig("figures/fig1_pareto.png", dpi=200); plt.close(fig)

def line_fig(block, xs, title, xlabel, fn, logx=False):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name, d in block.items():
        xk = [x for x in xs if str(x) in d]
        if len(xk) < 2: continue
        mu = np.array([d[str(x)][0] for x in xk]); sd = np.array([d[str(x)][1] for x in xk])
        ax.errorbar(xk, mu, yerr=sd, marker="o", lw=2, capsize=3, color=COL.get(name), label=name)
    if logx: ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel("regret vs oracle (lower is better)"); ax.set_title(title)
    ax.legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(fn, dpi=200); plt.close(fig)

line_fig(summary_all["E2"], N_LABELS, "E2: label efficiency", "labelled queries used for the quality predictor", "figures/fig2_label_efficiency.png", True)
line_fig(summary_all["E3"], K_NEW, "E3: onboarding an unseen model", "samples of the new model available (k)", "figures/fig3_new_model.png", True)

fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
ep = np.arange(1, len(diag0["loss"]) + 1)
axs[0].plot(ep, diag0["loss"], color="#1f6feb", lw=2); axs[0].set_title("Stage-1 JEPA loss"); axs[0].set_xlabel("epoch")
axs[1].plot(ep, diag0["std"], color="#2a9d4b", lw=2, label="mean latent std")
ax2 = axs[1].twinx(); ax2.plot(ep, diag0["rank"], color="#e07b00", lw=2, label="effective rank")
axs[1].set_title("Collapse monitor"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("std", color="#2a9d4b"); ax2.set_ylabel("eff. rank", color="#e07b00")
for tag, ls in (("energy", "-"), ("random", "--")):
    d = summary_all["E4"][tag]; fr = sorted(d, key=float)
    axs[2].plot([d[f][1] for f in fr], [d[f][0] for f in fr], ls, marker="o", lw=2, label=f"escalate by {tag}", color="#1f6feb" if tag == "energy" else "#999999")
axs[2].set_xlabel("average cost"); axs[2].set_ylabel("average quality"); axs[2].set_title("E4: escalate uncertain queries"); axs[2].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig("figures/fig4_diagnostics.png", dpi=200); plt.close(fig)

print(json.dumps({k: v for k, v in summary_all.items() if k != "E4"}, indent=1))
