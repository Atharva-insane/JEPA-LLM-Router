"""Predictive, epistemic, OOD uncertainty estimators and conformal calibration."""

from jepa_router.uncertainty.calibration import (
    FailureRiskCalibrator,
    SplitConformalCalibrator,
    WeightedSplitConformalCalibrator,
    brier_score,
    conformal_coverage_and_width,
    expected_calibration_error,
    ood_detection_metrics,
    selective_risk_coverage_aurc,
)
from jepa_router.uncertainty.estimators import (
    CosineKNNOODDetector,
    MahalanobisOODDetector,
    UncertaintyBundle,
    UncertaintyDecomposer,
)

__all__ = [
    "CosineKNNOODDetector",
    "FailureRiskCalibrator",
    "MahalanobisOODDetector",
    "SplitConformalCalibrator",
    "WeightedSplitConformalCalibrator",
    "UncertaintyBundle",
    "UncertaintyDecomposer",
    "brier_score",
    "conformal_coverage_and_width",
    "expected_calibration_error",
    "ood_detection_metrics",
    "selective_risk_coverage_aurc",
]
