"""
train_jepa.py -- training stages for the JEPA router (JAX).

Stage 1  self-supervised JEPA pre-training  (needs query + response embeddings, NO judge labels)
Stage 1b energy head fit                   (still no labels)
Stage 2  quality head on a (possibly tiny) labelled subset
Adapt    add a new LLM by learning only its embedding vector
"""
import copy
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import models as Mo

LAM_REG, TAU = 0.1, 0.99


# ---------------- tiny optimiser + generic training loop ----------------
def adam_init(p):
    z = jax.tree_util.tree_map(jnp.zeros_like, p)
    return dict(m=z, v=jax.tree_util.tree_map(jnp.zeros_like, p), t=jnp.array(0.0))


def adam_update(p, g, st, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st["m"], g)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st["v"], g)
    p = jax.tree_util.tree_map(
        lambda p, m, v: p - lr * ((m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps) + wd * p), p, m, v)
    return p, dict(m=m, v=v, t=t)


@partial(jax.jit, static_argnums=(0,))
def _step(loss_fn, params, st, aux, batch, lr, wd):
    loss, g = jax.value_and_grad(loss_fn)(params, aux, *batch)
    params, st = adam_update(params, g, st, lr, wd)
    return params, st, loss


def fit_params(loss_fn, params, aux, data, steps, bs, lr, wd=1e-4, seed=0):
    """Minibatch Adam on `params`; `aux` = frozen extras; `data` = tuple of row-aligned arrays."""
    rng, st = np.random.default_rng(seed), adam_init(params)
    for _ in range(steps):
        idx = rng.integers(0, len(data[0]), bs) if bs else slice(None)
        params, st, _ = _step(loss_fn, params, st, aux, tuple(jnp.asarray(d[idx]) for d in data), lr, wd)
    return params


# ---------------- data helpers ----------------
def to_rows(q, R, M):
    """(N queries, M models) -> N*M rows of (query, model id, response)."""
    N = len(q)
    rr = None if R is None else R.reshape(N * M, -1)
    return np.repeat(q, M, 0), np.tile(np.arange(M), N), rr


# ---------------- loss functions (module level so jit caches them) ----------------
def stage1_loss(tr, aux, qb, mb, rb):
    P = {**aux, **tr}
    sx, sy_hat = Mo.predict(P, qb, mb)
    sy = jax.lax.stop_gradient(Mo.encode_tgt(P, qb, rb))                  # stop-gradient target
    return jnp.mean((sy_hat - sy) ** 2) + LAM_REG * (Mo.vicreg(sx) + Mo.vicreg(sy_hat))


def energy_loss(eh, aux, feats, target):
    return jnp.mean((Mo.mlp(eh, feats)[:, 0] - target) ** 2)


def qhead_loss(qh, aux, feats, y):
    return jnp.mean((jax.nn.sigmoid(Mo.mlp(qh, feats))[:, 0] - y) ** 2)


def sup_loss(tr, aux, qb, mb, y):
    return jnp.mean((Mo.quality(tr, qb, mb) - y) ** 2)


def adapt_loss(par, aux, qk, yk):
    P = {**aux["P"], "emb": jnp.concatenate([aux["P"]["emb"], par["e"][None]], 0)}
    m = jnp.full(len(qk), aux["P"]["emb"].shape[0])
    _, sy_hat = Mo.predict(P, qk, m)
    return jnp.mean((sy_hat - aux["sy"]) ** 2) + jnp.mean((Mo.quality(P, qk, m) - yk) ** 2)


@jax.jit
def _ema(tgt, ctx):
    return jax.tree_util.tree_map(lambda t, c: TAU * t + (1 - TAU) * c, tgt, ctx)


# ---------------- the stages ----------------
def stage1_pretrain(model, q, R, epochs=40, bs=256, lr=2e-3, seed=0):
    M = R.shape[1]
    qq, mm, rr = to_rows(q, R, M)
    tr = {k: model.P[k] for k in ("ctx", "pred", "emb")}
    aux, st = {"tgt": model.P["tgt"]}, adam_init(tr)
    rng, hist = np.random.default_rng(seed), dict(loss=[], std=[], rank=[])
    for ep in range(epochs):
        perm, tot = rng.permutation(len(qq)), 0.0
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            tr, st, loss = _step(stage1_loss, tr, st, aux, (jnp.asarray(qq[b]), jnp.asarray(mm[b]), jnp.asarray(rr[b])), lr, 1e-4)
            aux = {"tgt": _ema(aux["tgt"], tr["ctx"])}                    # EMA update of target encoder
            tot += float(loss)
        sx = Mo.encode_ctx({**model.P, **tr}, jnp.asarray(qq[:2048]))
        std, rank = Mo.latent_diagnostics(sx)
        hist["loss"].append(tot / (len(perm) // bs)); hist["std"].append(std); hist["rank"].append(rank)
    model.P = {**model.P, **tr, **aux}
    return hist


def fit_energy(model, q, R, steps=500, lr=2e-3, seed=0):
    """Teach e_head to predict log JEPA error from (query, model) alone -> usable at inference."""
    M = R.shape[1]
    qq, mm, rr = to_rows(q, R, M)
    P, qj, mj = model.P, jnp.asarray(qq), jnp.asarray(mm)
    sx, sy_hat = Mo.predict(P, qj, mj)
    err = ((sy_hat - Mo.encode_tgt(P, qj, jnp.asarray(rr))) ** 2).mean(-1)
    feats = np.asarray(jnp.concatenate([sx, P["emb"][mj]], -1))
    model.P = {**P, "eh": fit_params(energy_loss, P["eh"], {}, (feats, np.asarray(jnp.log(err + 1e-6))), steps, 256, lr, seed=seed)}


def stage2_quality(model, q, Q, steps=600, lr=3e-3, seed=0):
    """Train ONLY the quality head on frozen JEPA latents using the labelled subset."""
    M = Q.shape[1]
    qq, mm, _ = to_rows(q, None, M)
    sx, sy_hat = Mo.predict(model.P, jnp.asarray(qq), jnp.asarray(mm))
    feats = np.asarray(jnp.concatenate([sx, sy_hat], -1))
    qh = fit_params(qhead_loss, model.P["qh"], {}, (feats, Q.reshape(-1)), steps, min(256, len(feats)), lr, 1e-3, seed)
    model.P = {**model.P, "qh": qh}


def supervised_same_arch(model, q, Q, steps=1500, lr=2e-3, seed=0):
    """ABLATION: identical architecture, but trained end-to-end on quality labels only (no JEPA)."""
    M = Q.shape[1]
    qq, mm, _ = to_rows(q, None, M)
    tr = {k: model.P[k] for k in ("ctx", "pred", "emb", "qh")}
    tr = fit_params(sup_loss, tr, {}, (qq, mm, Q.reshape(-1)), steps, min(256, len(qq)), lr, 1e-3, seed)
    model.P = {**model.P, **tr}


def adapt_new_model(model, q_k, r_k, y_k, steps=300, lr=5e-2, seed=0):
    """Add an unseen LLM: everything frozen except ONE new embedding vector, fit on k samples
    with the JEPA latent loss + the (frozen) quality head loss."""
    P = model.P
    sy = Mo.encode_tgt(P, jnp.asarray(q_k), jnp.asarray(r_k))
    par = fit_params(adapt_loss, {"e": P["emb"].mean(0)}, {"P": P, "sy": sy}, (q_k, y_k), steps, None, lr, 0.0, seed)
    new = copy.copy(model)
    new.P = {**P, "emb": jnp.concatenate([P["emb"], par["e"][None]], 0)}
    new.n_models = model.n_models + 1
    return new
