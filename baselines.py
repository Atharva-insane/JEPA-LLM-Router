"""baselines.py -- routers to beat. All output predicted quality per model (N, M) so the SAME
decision rule  argmax(q_hat - lam * cost)  is used for every method (fair comparison)."""
import numpy as np
import jax
import jax.numpy as jnp
from sklearn.neighbors import KNeighborsRegressor
from train_jepa import fit_params


class KNNRouter:
    def __init__(self, k=15):
        self.k = k

    def fit(self, q, Q):
        self.m = KNeighborsRegressor(n_neighbors=min(self.k, len(q))).fit(q, Q)
        return self

    def predict(self, q):
        return self.m.predict(q)


def _trunk(p, x):
    return jax.nn.gelu(jax.nn.gelu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"])


def _mlp_loss(p, aux, q, Q):
    return jnp.mean((jax.nn.sigmoid(_trunk(p, q) @ p["hw"] + p["hb"]) - Q) ** 2)


def _head_loss(hp, aux, f, y):
    return jnp.mean((jax.nn.sigmoid(f @ hp["w"] + hp["b"])[:, 0] - y) ** 2)


class MLPRouter:
    """Plain supervised router: query -> quality of every model (shared trunk, one output each)."""

    def __init__(self, d_q, n_models, hid=128, seed=0):
        k = jax.random.split(jax.random.PRNGKey(seed), 3)
        self.seed = seed
        self.p = dict(w1=jax.random.normal(k[0], (d_q, hid)) * np.sqrt(2 / d_q), b1=jnp.zeros(hid),
                      w2=jax.random.normal(k[1], (hid, 64)) * np.sqrt(2 / hid), b2=jnp.zeros(64),
                      hw=jax.random.normal(k[2], (64, n_models)) * 0.1, hb=jnp.zeros(n_models))

    def fit(self, q, Q, steps=1500, lr=2e-3):
        self.p = fit_params(_mlp_loss, self.p, {}, (q, Q), steps, min(256, len(q)), lr, 1e-3, self.seed)
        return self

    def predict(self, q):
        return np.asarray(jax.nn.sigmoid(_trunk(self.p, jnp.asarray(q)) @ self.p["hw"] + self.p["hb"]))

    def new_head(self, q_k, y_k, steps=300, lr=1e-2):
        """Strong transfer baseline for a NEW model: frozen trunk + fresh linear head."""
        f = np.asarray(_trunk(self.p, jnp.asarray(q_k)))
        hp = fit_params(_head_loss, dict(w=jnp.zeros((64, 1)), b=jnp.zeros(1)), {}, (f, y_k), steps, None, lr, 0.0, self.seed)
        return lambda q: np.asarray(jax.nn.sigmoid(_trunk(self.p, jnp.asarray(q)) @ hp["w"] + hp["b"])[:, 0])
