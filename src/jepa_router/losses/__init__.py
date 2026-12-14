"""JEPA prediction losses, VICReg/SIGReg regularizers, ranking losses, and diagnostics."""

from jepa_router.losses.diagnostics import (
    compute_representation_diagnostics,
    evaluate_linear_probes,
)
from jepa_router.losses.jepa_losses import (
    JEPAPretrainObjective,
    cosine_prediction_loss,
    gaussian_nll,
    latent_mse_loss,
    mixture_nll,
    pairwise_ranking_loss,
    sigreg_loss,
    supervised_quality_loss,
    vicreg_loss,
)

__all__ = [
    "JEPAPretrainObjective",
    "compute_representation_diagnostics",
    "cosine_prediction_loss",
    "evaluate_linear_probes",
    "gaussian_nll",
    "latent_mse_loss",
    "mixture_nll",
    "pairwise_ranking_loss",
    "sigreg_loss",
    "supervised_quality_loss",
    "vicreg_loss",
]
