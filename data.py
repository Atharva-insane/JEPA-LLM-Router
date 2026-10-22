"""
data.py -- a synthetic "LLM routing world".

Real routing logs (RouterBench etc.) need downloads and API calls. For a prototype we
simulate a world whose structure we KNOW, so we can verify the router learns it.

The world:
  * 5 task types (factual QA, summarization, code, math, creative).
  * 4 LLMs: small, mid, large, plus a held-out "new" model used for the unseen-model test.
  * Each query has a task type and a latent difficulty d in [0.1, 0.9].
  * Quality of model m on query x:  sigmoid(7 * (capability[m, task] - d) + 1) + noise
  * The query embedding encodes task (cluster centre) and difficulty (a linear direction).
  * The response embedding encodes the task, the model's "style", and how good the answer was.
    (Realistic stand-in for a response-text embedding: better answers look different.)
"""
import numpy as np

TASKS = ["factual_qa", "summarization", "code", "math", "creative"]
MODEL_NAMES = ["small-8B", "mid-70B", "large-frontier", "new-code-mid"]
COSTS = np.array([1.0, 4.0, 15.0, 6.0])          # relative $ per call
COST_NORM = COSTS / COSTS.max()                  # cost scaled to (0, 1]

#                       fact  summ  code  math  creative
CAP = np.array([[0.90, 0.80, 0.25, 0.15, 0.60],   # small: cheap, weak on code/math
                [0.95, 0.90, 0.60, 0.50, 0.80],   # mid
                [0.98, 0.95, 0.92, 0.90, 0.92],   # large: strong everywhere, expensive
                [0.90, 0.85, 0.90, 0.55, 0.50]])  # new model: strong at code only

D_Q, D_R = 32, 16                                 # query / response embedding dims


def _unit(v):
    return v / np.linalg.norm(v)


class World:
    """Fixed random structure of the simulated world (cluster centres, directions...)."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.centers = rng.normal(size=(len(TASKS), D_Q)) * 1.5
        self.diff_dir = _unit(rng.normal(size=D_Q))
        self.task_resp = rng.normal(size=(len(TASKS), D_R))
        self.model_resp = rng.normal(size=(len(MODEL_NAMES), D_R))
        self.q_dir = _unit(rng.normal(size=D_R))


def generate(world, n, seed):
    """Simulate n queries, each answered by ALL 4 models (like RouterBench)."""
    rng = np.random.default_rng(seed)
    task = rng.integers(0, len(TASKS), n)
    d = rng.uniform(0.1, 0.9, n)
    q = (world.centers[task] + world.diff_dir * ((d - 0.5) * 3)[:, None]
         + 0.6 * rng.normal(size=(n, D_Q)))
    logit = 7 * (CAP[:, task].T - d[:, None]) + 1                   # (n, 4)
    Q = 1 / (1 + np.exp(-logit)) + 0.05 * rng.normal(size=logit.shape)
    Q = np.clip(Q, 0, 1)
    R = (0.8 * world.task_resp[task][:, None, :] + 0.5 * world.model_resp[None]
         + 2.0 * (Q - 0.5)[..., None] * world.q_dir
         + 0.3 * rng.normal(size=(n, len(MODEL_NAMES), D_R)))
    return dict(q=q.astype(np.float32), Q=Q.astype(np.float32),
                R=R.astype(np.float32), task=task, d=d)


def standardize(train, *others):
    """Z-score query/response embeddings with TRAIN statistics only."""
    qm, qs = train["q"].mean(0), train["q"].std(0) + 1e-6
    rm, rs = train["R"].reshape(-1, D_R).mean(0), train["R"].reshape(-1, D_R).std(0) + 1e-6
    out = []
    for ds in (train, *others):
        ds = dict(ds)
        ds["q"] = ((ds["q"] - qm) / qs).astype(np.float32)
        ds["R"] = ((ds["R"] - rm) / rs).astype(np.float32)
        out.append(ds)
    return out
