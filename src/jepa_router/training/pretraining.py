"""Self-supervised Stage-1 JEPA representation pretraining."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from jepa_router.data.schemas import RoutingDataset
from jepa_router.encoders.target import compute_ema_tau
from jepa_router.losses.diagnostics import compute_representation_diagnostics
from jepa_router.losses.jepa_losses import JEPAPretrainObjective
from jepa_router.models.jepa import JEPABackbone, extract_query_meta_tensor
from jepa_router.utils.checkpoints import save_checkpoint
from jepa_router.utils.logging import ExperimentTracker
from jepa_router.utils.reproducibility import get_git_revision


@dataclass
class PretrainResult:
    """Artifacts and diagnostics produced by Stage-1 JEPA pretraining."""

    history: dict[str, list[float]]
    train_time_sec: float
    checkpoint_path: Path | None = None


class Pretrainer:
    """Handles Stage-1 self-supervised context/target/predictor optimization and EMA updates."""

    def __init__(
        self,
        model: JEPABackbone,
        objective: JEPAPretrainObjective,
        *,
        epochs: int = 30,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        ema_tau_start: float = 0.99,
        ema_tau_end: float = 0.999,
        ema_schedule: Literal["constant", "cosine"] = "cosine",
        use_ema: bool = True,
        device: str = "cpu",
        seed: int = 0,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.model = model
        self.objective = objective
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.ema_tau_start = ema_tau_start
        self.ema_tau_end = ema_tau_end
        self.ema_schedule = ema_schedule
        self.use_ema = use_ema
        self.device = device
        self.seed = seed
        self.tracker = tracker

    def fit(
        self,
        pretrain_dataset: RoutingDataset,
        model_ids: list[str],
        *,
        checkpoint_path: str | Path | None = None,
        config_hash: str = "unspecified",
    ) -> PretrainResult:
        """Train JEPA Stage 1 on unlabelled (query, model, response) logs."""
        t0 = time.perf_counter()
        torch_device = torch.device(self.device)
        self.model.to(torch_device)
        self.model.populate_model_profiles(pretrain_dataset.registry, model_ids, pretrain_dataset)

        arrays = pretrain_dataset.to_long_arrays(model_ids)
        q_t = torch.from_numpy(arrays["query_emb"]).float()
        m_t = torch.from_numpy(arrays["model_idx"]).long()
        r_t = torch.from_numpy(arrays["response_emb"]).float()
        meta_t = (
            extract_query_meta_tensor(pretrain_dataset)
            if self.model.context_encoder.meta_dim > 0
            else None
        )

        tensors = [q_t, m_t, r_t] if meta_t is None else [q_t, m_t, r_t, meta_t]
        ds = TensorDataset(*tensors)
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=min(self.batch_size, len(ds)), shuffle=True, generator=gen)

        optimizer = torch.optim.AdamW(
            self.model.online_parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        total_steps = max(1, self.epochs * len(loader))
        global_step = 0

        history: dict[str, list[float]] = {
            "total_loss": [],
            "pred_loss": [],
            "reg_loss": [],
            "mean_std": [],
            "effective_rank": [],
            "isotropy_sv_ratio": [],
            "offdiag_cov_rms": [],
            "mean_norm": [],
        }

        for ep in range(self.epochs):
            self.model.train()
            ep_losses: list[dict[str, float]] = []
            for batch in loader:
                if meta_t is None:
                    qb, mb, rb = [x.to(torch_device) for x in batch]
                    metab = None
                else:
                    qb, mb, rb, metab = [x.to(torch_device) for x in batch]

                optimizer.zero_grad(set_to_none=True)
                sx, pred, sy = self.model.forward_pretrain(qb, mb, rb, query_meta=metab)
                loss, loss_parts = self.objective(sx, pred, sy)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.online_parameters(), max_norm=5.0)
                optimizer.step()

                if self.use_ema:
                    tau = compute_ema_tau(
                        global_step,
                        total_steps,
                        tau_start=self.ema_tau_start,
                        tau_end=self.ema_tau_end,
                        schedule=self.ema_schedule,
                    )
                    self.model.ema_step(tau)
                else:
                    self.model.ema_step(0.0)

                ep_losses.append(loss_parts)
                global_step += 1

            self.model.eval()
            with torch.no_grad():
                n_eval = min(2048, len(q_t))
                q_eval = q_t[:n_eval].to(torch_device)
                meta_eval = meta_t[:n_eval].to(torch_device) if meta_t is not None else None
                sx_eval = self.model.encode_context(q_eval, query_meta=meta_eval)
                diag = compute_representation_diagnostics(sx_eval)

            mean_parts: dict[str, Any] = {
                k: float(np.mean([row[k] for row in ep_losses]))
                for k in ("total_loss", "pred_loss", "reg_loss")
            }
            for k, v in mean_parts.items():
                history[k].append(v)
            for k in ("mean_std", "effective_rank", "isotropy_sv_ratio", "offdiag_cov_rms", "mean_norm"):
                history[k].append(diag[k])

            if self.tracker is not None:
                self.tracker.log_metrics("stage1", ep + 1, {**mean_parts, **diag})

        elapsed = float(time.perf_counter() - t0)
        saved_path: Path | None = None
        if checkpoint_path is not None:
            saved_path = save_checkpoint(
                checkpoint_path,
                self.model.state_dict(),
                model_class="JEPABackbone",
                config_hash=config_hash,
                train_fingerprint=pretrain_dataset.fingerprint,
                seed=self.seed,
                git_revision=get_git_revision(),
                metrics={
                    "final_pred_loss": history["pred_loss"][-1],
                    "final_effective_rank": history["effective_rank"][-1],
                },
            )
        return PretrainResult(history=history, train_time_sec=elapsed, checkpoint_path=saved_path)


def train_jepa_stage1(
    model: JEPABackbone,
    pretrain_dataset: RoutingDataset,
    model_ids: list[str],
    objective: JEPAPretrainObjective,
    *,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    ema_tau_start: float = 0.99,
    ema_tau_end: float = 0.999,
    ema_schedule: Literal["constant", "cosine"] = "cosine",
    use_ema: bool = True,
    device: str = "cpu",
    seed: int = 0,
    tracker: ExperimentTracker | None = None,
) -> dict[str, list[float]]:
    """Functional wrapper running Stage-1 JEPA pretraining and returning metric history."""
    res = Pretrainer(
        model,
        objective,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        ema_tau_start=ema_tau_start,
        ema_tau_end=ema_tau_end,
        ema_schedule=ema_schedule,
        use_ema=use_ema,
        device=device,
        seed=seed,
        tracker=tracker,
    ).fit(pretrain_dataset, model_ids)
    return res.history
