"""Training orchestrator connecting Stage 1 pretraining, Stage 2 downstream, calibration, and checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from jepa_router.config import ProjectConfig
from jepa_router.data.schemas import DatasetSplits
from jepa_router.losses.jepa_losses import JEPAPretrainObjective
from jepa_router.models.heads import JEPARouterModel
from jepa_router.models.jepa import JEPABackbone
from jepa_router.training.downstream import (
    DownstreamCalibrationArtifacts,
    DownstreamTrainer,
    fit_calibration_and_ood,
)
from jepa_router.training.pretraining import Pretrainer, PretrainResult
from jepa_router.utils.checkpoints import save_checkpoint
from jepa_router.utils.logging import ExperimentTracker
from jepa_router.utils.reproducibility import compute_config_fingerprint, get_git_revision


@dataclass
class TrainedRouterBundle:
    """Complete trained JEPA router with calibration artifacts and provenance."""

    router: JEPARouterModel
    model_ids: list[str]
    pretrain_result: PretrainResult | None
    stage2_history: dict[str, list[float]]
    calibration: DownstreamCalibrationArtifacts
    config_hash: str
    train_fingerprint: str
    cal_fingerprint: str
    checkpoint_path: Path | None = None


class TrainingOrchestrator:
    """End-to-end two-stage training orchestrator from validated ProjectConfig."""

    def __init__(self, config: ProjectConfig, *, tracker: ExperimentTracker | None = None) -> None:
        config.validate()
        self.config = config
        self.config_hash = compute_config_fingerprint(config)
        self.tracker = tracker

    def build_backbone(self, splits: DatasetSplits, model_ids: list[str]) -> JEPABackbone:
        first = splits.pretrain.records[0]
        assert first.query_embedding is not None and first.response_embedding is not None
        meta_dim = 4 if "pre_invocation_features" in first.metadata else 0
        return JEPABackbone(
            num_models=len(model_ids),
            query_dim=first.query_embedding.shape[0],
            response_dim=first.response_embedding.shape[0],
            latent_dim=self.config.encoder.latent_dim,
            hidden_dim=self.config.encoder.hidden_dim,
            meta_dim=meta_dim,
            model_emb_dim=self.config.encoder.model_emb_dim,
            model_repr_type=self.config.encoder.model_repr_type,
            predictor_type=self.config.jepa.predictor_type,
            probabilistic_mode=self.config.jepa.probabilistic_mode,
            num_mixture_components=self.config.jepa.num_mixture_components,
            ensemble_size=self.config.jepa.ensemble_size,
            dropout=self.config.jepa.dropout,
            transformer_heads=self.config.jepa.transformer_heads,
            transformer_layers=self.config.jepa.transformer_layers,
            disable_model_conditioning=self.config.jepa.disable_model_conditioning,
        )

    def run(
        self,
        splits: DatasetSplits,
        model_ids: list[str],
        *,
        pretrain_epochs: int = 12,
        stage2_steps: int = 350,
        batch_size: int = 128,
        use_ema: bool = True,
        checkpoint_dir: str | Path | None = None,
    ) -> TrainedRouterBundle:
        """Execute Stage-1 pretraining, Stage-2 downstream heads, and held-out calibration."""
        backbone = self.build_backbone(splits, model_ids)
        objective = JEPAPretrainObjective(
            prediction_loss=self.config.loss.prediction_loss,
            regularizer=self.config.loss.regularizer,
            reg_weight=self.config.loss.reg_weight,
            vicreg_var_weight=self.config.loss.vicreg_var_weight,
            vicreg_cov_weight=self.config.loss.vicreg_cov_weight,
            sigreg_num_slices=self.config.loss.sigreg_num_slices,
        )

        ckpt_s1 = Path(checkpoint_dir) / "stage1_backbone.pt" if checkpoint_dir else None
        pre_res = Pretrainer(
            backbone,
            objective,
            epochs=pretrain_epochs,
            batch_size=batch_size,
            ema_tau_start=self.config.encoder.ema_tau_start,
            ema_tau_end=self.config.encoder.ema_tau_end,
            ema_schedule=self.config.encoder.ema_schedule,
            use_ema=use_ema,
            device=self.config.device,
            seed=self.config.seed,
            tracker=self.tracker,
        ).fit(splits.pretrain, model_ids, checkpoint_path=ckpt_s1, config_hash=self.config_hash)

        num_heads = self.config.jepa.ensemble_size if self.config.jepa.probabilistic_mode == "ensemble" else 3
        router = JEPARouterModel(
            backbone,
            head_hidden_dim=max(64, self.config.encoder.hidden_dim // 2),
            num_quality_heads=num_heads,
            dropout=self.config.jepa.dropout,
        )
        s2_hist = DownstreamTrainer(
            router,
            freeze_backbone=True,
            steps=stage2_steps,
            batch_size=batch_size,
            quality_loss_type=self.config.loss.quality_loss_type,
            ranking_weight=self.config.loss.ranking_loss_weight,
            ranking_margin=self.config.loss.ranking_margin,
            device=self.config.device,
            seed=self.config.seed,
            tracker=self.tracker,
        ).fit(splits.train_sup, model_ids)

        cal_artifacts = fit_calibration_and_ood(
            router,
            ood_fit_ds=splits.pretrain,
            cal_ds=splits.cal,
            model_ids=model_ids,
            ood_method=self.config.uncertainty.ood_method,
            ood_shrinkage=self.config.uncertainty.ood_shrinkage,
            conformal_alpha=self.config.uncertainty.conformal_alpha,
            failure_threshold=self.config.uncertainty.failure_threshold,
            device=self.config.device,
        )

        ckpt_full: Path | None = None
        if checkpoint_dir is not None:
            ckpt_full = save_checkpoint(
                Path(checkpoint_dir) / "jepa_router.pt",
                router.state_dict(),
                model_class="JEPARouterModel",
                config_hash=self.config_hash,
                train_fingerprint=splits.train_sup.fingerprint,
                cal_fingerprint=splits.cal.fingerprint,
                seed=self.config.seed,
                git_revision=get_git_revision(),
                metrics={"final_stage2_quality_loss": s2_hist["quality_loss"][-1]},
                extra={
                    "model_ids": model_ids,
                    "calibration": cal_artifacts,
                },
            )

        return TrainedRouterBundle(
            router=router,
            model_ids=list(model_ids),
            pretrain_result=pre_res,
            stage2_history=s2_hist,
            calibration=cal_artifacts,
            config_hash=self.config_hash,
            train_fingerprint=splits.train_sup.fingerprint,
            cal_fingerprint=splits.cal.fingerprint,
            checkpoint_path=ckpt_full,
        )
