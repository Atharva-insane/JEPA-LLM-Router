"""
models.py -- the JEPA router (JAX, pure-functional: parameters are plain dicts).

Three JEPA parts, mapped to routing:
  context encoder  s_x = E_ctx([query, 0])        what we know at routing time
  target  encoder  s_y = E_tgt([query, response]) what actually happened (EMA copy, no grad)
  predictor        s_y_hat = P(s_x, e_m)          "what will happen if I send this to model m?"

Plus two light heads trained AFTER the self-supervised stage:
  quality head  Q(s_x, s_y_hat) -> predicted judge score in [0, 1]
  energy head   predicts the JEPA prediction error itself (an uncertainty signal)
"""
import copy
import numpy as np
import jax
import jax.numpy as jnp


def init_mlp(key, i, h, o):
    k1, k2 = jax.random.split(key)
    return dict(w1=jax.random.normal(k1, (i, h)) * np.sqrt(2 / i), b1=jnp.zeros(h),
                w2=jax.random.normal(k2, (h, o)) * np.sqrt(1 / h), b2=jnp.zeros(o))


def mlp(p, x):
    return jax.nn.gelu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)


# ---- the JEPA functions (P is the parameter dict) ---------------------------------
def encode_ctx(P, q):
    d_r = P["ctx"]["w1"].shape[0] - q.shape[1]
    return mlp(P["ctx"], jnp.concatenate([q, jnp.zeros((q.shape[0], d_r))], -1))   # response masked


def encode_tgt(P, q, r):
    return layer_norm(mlp(P["tgt"], jnp.concatenate([q, r], -1)))


def predict(P, q, m):
    sx = encode_ctx(P, q)
    sy_hat = mlp(P["pred"], jnp.concatenate([sx, P["emb"][m]], -1))
    return sx, sy_hat


def quality(P, q, m):
    sx, sy_hat = predict(P, q, m)
    return jax.nn.sigmoid(mlp(P["qh"], jnp.concatenate([sx, sy_hat], -1)))[:, 0]


def energy(P, q, m):
    return mlp(P["eh"], jnp.concatenate([encode_ctx(P, q), P["emb"][m]], -1))[:, 0]


def vicreg(z, eps=1e-4):
    """Anti-collapse: keep every latent dim's std >= 1 and decorrelate dims."""
    z = z - z.mean(0)
    std = jnp.sqrt(z.var(0) + eps)
    var_loss = jax.nn.relu(1 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - jnp.diag(jnp.diag(cov))
    return var_loss + (off ** 2).sum() / z.shape[1]


def latent_diagnostics(z):
    """Collapse monitor: mean per-dim std and effective rank of a latent batch."""
    z = np.asarray(z); z = z - z.mean(0)
    s = np.linalg.svd(z, compute_uv=False); p = s / s.sum()
    return float(z.std(0).mean()), float(np.exp(-(p * np.log(p + 1e-12)).sum()))


_quality_j, _energy_j = jax.jit(quality), jax.jit(energy)


class JEPARouter:
    def __init__(self, n_models, d_q, d_r, d_lat=64, d_emb=16, hid=128, seed=0):
        k = jax.random.split(jax.random.PRNGKey(seed), 6)
        ctx = init_mlp(k[0], d_q + d_r, hid, d_lat)
        self.P = dict(ctx=ctx, tgt=jax.tree_util.tree_map(jnp.array, ctx),   # target = copy of ctx
                      emb=jax.random.normal(k[1], (n_models, d_emb)) * 0.5,
                      pred=init_mlp(k[2], d_lat + d_emb, hid, d_lat),
                      qh=init_mlp(k[3], 2 * d_lat, 64, 1), eh=init_mlp(k[4], d_lat + d_emb, 64, 1))
        self.n_models, self.d_q, self.d_r = n_models, d_q, d_r

    def quality_all(self, q, n=None):
        q = jnp.asarray(q)
        return np.stack([np.asarray(_quality_j(self.P, q, jnp.full(len(q), m))) for m in range(n or self.n_models)], 1)

    def energy_all(self, q, n=None):
        q = jnp.asarray(q)
        return np.stack([np.asarray(_energy_j(self.P, q, jnp.full(len(q), m))) for m in range(n or self.n_models)], 1)
