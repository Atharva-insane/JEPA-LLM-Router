"""Milestone 3 acceptance tests: EMA, gradient flow, anti-collapse, predictors, and encoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_router.data import SyntheticWorldGenerator, create_splits, DatasetPreprocessor
from jepa_router.encoders import HashingTextEncoder, HuggingFaceTextEncoder, compute_ema_tau
from jepa_router.losses import (
    JEPAPretrainObjective,
    compute_representation_diagnostics,
    sigreg_loss,
    vicreg_loss,
)
from jepa_router.models import JEPABackbone, train_jepa_stage1
from jepa_router.utils import seed_everything


def test_ema_correctness_and_stop_gradient() -> None:
    seed_everything(0)
    model = JEPABackbone(
        num_models=4,
        query_dim=32,
        response_dim=24,
        latent_dim=32,
        hidden_dim=64,
        model_emb_dim=16,
        model_repr_type="id",
        predictor_type="concat_mlp",
    )
    for p in model.target_encoder.parameters():
        assert not p.requires_grad

    q = torch.randn(16, 32)
    m = torch.randint(0, 4, (16,))
    r = torch.randn(16, 24)
    obj = JEPAPretrainObjective(prediction_loss="mse", regularizer="vicreg", reg_weight=0.1)

    sx, pred, sy = model.forward_pretrain(q, m, r)
    assert not sy.requires_grad
    loss, _ = obj(sx, pred, sy)
    loss.backward()

    # Target encoder must have zero/no gradients
    for p in model.target_encoder.parameters():
        assert p.grad is None

    # Online modules must have non-zero gradients
    ctx_grads = [p.grad for p in model.context_encoder.parameters() if p.grad is not None]
    pred_grads = [p.grad for p in model.predictor.parameters() if p.grad is not None]
    assert len(ctx_grads) > 0 and any(g.abs().sum().item() > 0 for g in ctx_grads)
    assert len(pred_grads) > 0 and any(g.abs().sum().item() > 0 for g in pred_grads)

    # Exact EMA update verification
    with torch.no_grad():
        old_tgt = [p.clone() for p in model.target_encoder.trunk.parameters()]
        for p in model.context_encoder.trunk.parameters():
            p.add_(1.0)
        tau = 0.9
        model.ema_step(tau)
        for p_old, p_new, p_ctx in zip(
            old_tgt,
            model.target_encoder.trunk.parameters(),
            model.context_encoder.trunk.parameters(),
        ):
            expected = tau * p_old + (1.0 - tau) * p_ctx
            assert torch.allclose(p_new, expected, atol=1e-6)

    # Cosine EMA schedule monotonicity
    taus = [compute_ema_tau(s, 100, 0.99, 0.999, "cosine") for s in range(100)]
    assert taus[0] == pytest.approx(0.99)
    assert taus[-1] == pytest.approx(0.999)
    assert all(taus[i] <= taus[i + 1] + 1e-12 for i in range(99))


def test_collapse_detection_and_vicreg_sigreg_prevention() -> None:
    # Collapsed representation check
    collapsed = torch.ones(64, 32) + 1e-6 * torch.randn(64, 32)
    diag_col = compute_representation_diagnostics(collapsed)
    assert diag_col["mean_std"] < 1e-4
    assert vicreg_loss(collapsed).item() > 0.9
    assert sigreg_loss(collapsed).item() > 0.05

    # Standard normal isotropic representation check
    seed_everything(42)
    iso = torch.randn(512, 32)
    diag_iso = compute_representation_diagnostics(iso)
    assert diag_iso["mean_std"] > 0.85
    assert diag_iso["effective_rank"] > 20.0
    assert sigreg_loss(iso).item() < 0.02

    # End-to-end Stage-1 training with VICReg and SIGReg avoids collapse
    gen = SyntheticWorldGenerator("balanced_general")
    ds = gen.generate(160, seed=1, label_rate=0.0)
    splits = create_splits(ds, seed=1)
    prep = DatasetPreprocessor().fit(splits.pretrain)
    pre_ds = prep.transform(splits.pretrain)
    seen_ids = gen.registry.seen_model_ids

    for reg_name in ("vicreg", "sigreg"):
        seed_everything(0)
        model = JEPABackbone(
            num_models=len(seen_ids),
            query_dim=gen.spec.d_query,
            response_dim=gen.spec.d_resp,
            latent_dim=48,
            hidden_dim=96,
            model_emb_dim=16,
            model_repr_type="hybrid",
            predictor_type="film",
        )
        obj = JEPAPretrainObjective(prediction_loss="mse", regularizer=reg_name, reg_weight=0.2)
        hist = train_jepa_stage1(model, pre_ds, seen_ids, obj, epochs=8, batch_size=64, seed=0)
        assert hist["mean_std"][-1] > 0.30
        assert hist["effective_rank"][-1] > 10.0


@pytest.mark.parametrize("pred_type", ["concat_mlp", "film", "transformer"])
@pytest.mark.parametrize("prob_mode", ["deterministic", "gaussian", "mixture", "ensemble"])
def test_predictor_and_probabilistic_modes(pred_type: str, prob_mode: str) -> None:
    seed_everything(3)
    model = JEPABackbone(
        num_models=4,
        query_dim=24,
        response_dim=16,
        latent_dim=32,
        hidden_dim=64,
        model_emb_dim=16,
        model_repr_type="metadata",
        predictor_type=pred_type,  # type: ignore[arg-type]
        probabilistic_mode=prob_mode,  # type: ignore[arg-type]
        num_mixture_components=3,
        ensemble_size=3,
    )
    q = torch.randn(20, 24)
    m = torch.randint(0, 4, (20,))
    r = torch.randn(20, 16)
    pred_loss_name = "nll" if prob_mode in {"gaussian", "mixture"} else "mse"
    obj = JEPAPretrainObjective(prediction_loss=pred_loss_name, regularizer="vicreg", reg_weight=0.1)

    sx, pred, sy = model.forward_pretrain(q, m, r)
    loss, _ = obj(sx, pred, sy)
    assert torch.isfinite(loss)
    loss.backward()

    if prob_mode == "ensemble":
        assert pred.epistemic_var is not None
        assert pred.epistemic_var.mean().item() > 0.0


def test_model_representation_modes_and_text_encoders(tmp_path: Path) -> None:
    gen = SyntheticWorldGenerator("specialist_ecosystem")
    ds = gen.generate(40, seed=4)
    seen_ids = gen.registry.seen_model_ids

    for rtype in ("id", "metadata", "behavioural", "hybrid"):
        model = JEPABackbone(
            num_models=len(seen_ids),
            query_dim=gen.spec.d_query,
            response_dim=gen.spec.d_resp,
            latent_dim=32,
            hidden_dim=64,
            model_emb_dim=16,
            model_repr_type=rtype,  # type: ignore[arg-type]
        )
        model.populate_model_profiles(gen.registry, seen_ids, ds)
        em = model.model_encoder(torch.tensor([0, 1, 2]))
        assert em.shape == (3, 16)
        assert torch.isfinite(em).all()

    # HashingTextEncoder deterministic check
    enc = HashingTextEncoder(dim=32)
    e1 = enc.encode(["Write a fast binary search in Python."])
    e2 = enc.encode(["Write a fast binary search in Python."])
    np.testing.assert_allclose(e1, e2)
    assert e1.shape == (1, 32)

    # Offline local HuggingFace AutoModel/AutoTokenizer path check
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "solve": 4, "math": 5, "code": 6}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
    )
    hf_dir = tmp_path / "tiny_bert"
    fast_tok.save_pretrained(hf_dir)
    BertModel(
        BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    ).save_pretrained(hf_dir)

    hf_enc = HuggingFaceTextEncoder(str(hf_dir), local_files_only=True)
    out = hf_enc.encode(["solve math", "solve code"])
    assert out.shape == (2, 32)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-5)
