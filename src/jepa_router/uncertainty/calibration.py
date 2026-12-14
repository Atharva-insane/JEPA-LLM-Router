"""Split conformal prediction, failure risk calibration, and uncertainty metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from jepa_router.uncertainty.estimators import UncertaintyBundle


class SplitConformalCalibrator:
    """Locally weighted split conformal predictor fitted strictly on held-out calibration data."""

    def __init__(self, alpha: float = 0.10, min_scale: float = 0.02) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        self.alpha = alpha
        self.min_scale = min_scale
        self.q_hat_two_sided_: float | None = None
        self.q_hat_lcb_: float | None = None
        self.cal_size_: int = 0

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        uncertainty_scale: np.ndarray,
        *,
        split_name: str = "cal",
    ) -> "SplitConformalCalibrator":
        if split_name != "cal":
            raise ValueError(
                f"Leakage guard: SplitConformalCalibrator must fit on split_name='cal', got {split_name!r}."
            )
        y_t = np.asarray(y_true, dtype=np.float64).ravel()
        y_p = np.asarray(y_pred, dtype=np.float64).ravel()
        sig = np.maximum(np.asarray(uncertainty_scale, dtype=np.float64).ravel(), self.min_scale)
        valid = ~np.isnan(y_t)
        y_t, y_p, sig = y_t[valid], y_p[valid], sig[valid]
        n = len(y_t)
        if n < 10:
            raise ValueError(f"Need at least 10 labelled calibration samples, got {n}.")

        scores_two = np.abs(y_t - y_p) / sig
        scores_lcb = (y_p - y_t) / sig
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat_two_sided_ = float(np.quantile(scores_two, level, method="higher"))
        self.q_hat_lcb_ = float(np.quantile(scores_lcb, level, method="higher"))
        self.cal_size_ = n
        return self

    def predict_bounds(
        self,
        y_pred: np.ndarray,
        uncertainty_scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return conformal (lower_bound, upper_bound) clipped to [0, 1]."""
        if self.q_hat_two_sided_ is None:
            raise RuntimeError("SplitConformalCalibrator must be fitted first.")
        sig = np.maximum(np.asarray(uncertainty_scale, dtype=np.float32), self.min_scale)
        half = self.q_hat_two_sided_ * sig
        lcb = np.clip(y_pred - half, 0.0, 1.0).astype(np.float32)
        ucb = np.clip(y_pred + half, 0.0, 1.0).astype(np.float32)
        return lcb, ucb

    def predict_one_sided_lcb(
        self,
        y_pred: np.ndarray,
        uncertainty_scale: np.ndarray,
    ) -> np.ndarray:
        """Return one-sided conformal lower confidence bound with >= 1 - alpha coverage."""
        if self.q_hat_lcb_ is None:
            raise RuntimeError("SplitConformalCalibrator must be fitted first.")
        sig = np.maximum(np.asarray(uncertainty_scale, dtype=np.float32), self.min_scale)
        return np.clip(y_pred - self.q_hat_lcb_ * sig, 0.0, 1.0).astype(np.float32)


class FailureRiskCalibrator:
    """Calibrates P(routing failure | aleatoric, epistemic, OOD, pred) on held-out calibration data."""

    def __init__(self, failure_threshold: float = 0.15) -> None:
        self.failure_threshold = failure_threshold
        self.clf: LogisticRegression | None = None
        self.base_rate_: float = 0.0

    @staticmethod
    def _build_features(y_pred: np.ndarray, bundle: UncertaintyBundle) -> np.ndarray:
        return np.stack(
            [
                y_pred.ravel(),
                bundle.aleatoric.ravel(),
                bundle.epistemic.ravel(),
                bundle.ood.ravel(),
                bundle.total_std.ravel(),
            ],
            axis=-1,
        ).astype(np.float64)

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        bundle: UncertaintyBundle,
        *,
        split_name: str = "cal",
    ) -> "FailureRiskCalibrator":
        if split_name != "cal":
            raise ValueError(
                f"Leakage guard: FailureRiskCalibrator must fit on split_name='cal', got {split_name!r}."
            )
        y_t = np.asarray(y_true, dtype=np.float64).ravel()
        y_p = np.asarray(y_pred, dtype=np.float64).ravel()
        valid = ~np.isnan(y_t)
        feats = self._build_features(y_pred, bundle)[valid]
        failures = (np.abs(y_t[valid] - y_p[valid]) > self.failure_threshold).astype(np.int64)
        self.base_rate_ = float(failures.mean())
        if len(np.unique(failures)) > 1:
            self.clf = LogisticRegression(C=1.0, max_iter=500).fit(feats, failures)
        else:
            self.clf = None
        return self

    def predict_failure_prob(self, y_pred: np.ndarray, bundle: UncertaintyBundle) -> np.ndarray:
        feats = self._build_features(y_pred, bundle)
        if self.clf is None:
            probs = np.full(feats.shape[0], self.base_rate_, dtype=np.float32)
        else:
            probs = self.clf.predict_proba(feats)[:, 1].astype(np.float32)
        return probs.reshape(y_pred.shape)

    def annotate(
        self,
        y_pred: np.ndarray,
        bundle: UncertaintyBundle,
        conformal: SplitConformalCalibrator | None = None,
    ) -> UncertaintyBundle:
        """Populate calibrated failure probabilities and conformal bounds onto an UncertaintyBundle."""
        fail_p = self.predict_failure_prob(y_pred, bundle)
        lcb, ucb = (
            conformal.predict_bounds(y_pred, bundle.total_std)
            if conformal is not None
            else (bundle.quality_lcb, bundle.quality_ucb)
        )
        return replace(bundle, quality_lcb=lcb, quality_ucb=ucb, failure_prob=fail_p)


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute ECE comparing mean predicted quality vs empirical mean quality per bin."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = ~np.isnan(yt)
    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        if mask.any():
            ece += (mask.sum() / len(yt)) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error between predicted probabilities/scores and observed targets."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = ~np.isnan(yt)
    return float(np.mean((yt[valid] - yp[valid]) ** 2))


def conformal_coverage_and_width(
    y_true: np.ndarray,
    lcb: np.ndarray,
    ucb: np.ndarray,
) -> dict[str, float]:
    """Compute empirical conformal interval coverage and mean interval width."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lcb, dtype=np.float64).ravel()
    hi = np.asarray(ucb, dtype=np.float64).ravel()
    valid = ~np.isnan(yt)
    yt, lo, hi = yt[valid], lo[valid], hi[valid]
    covered = (yt >= lo) & (yt <= hi)
    return {
        "coverage": float(covered.mean()),
        "mean_width": float((hi - lo).mean()),
    }


def selective_risk_coverage_aurc(errors: np.ndarray, uncertainties: np.ndarray) -> float:
    """Compute Area Under the Risk-Coverage Curve (lower is better)."""
    err = np.asarray(errors, dtype=np.float64).ravel()
    unc = np.asarray(uncertainties, dtype=np.float64).ravel()
    order = np.argsort(unc, kind="mergesort")
    sorted_err = err[order]
    n = len(sorted_err)
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1)
    return float(cum_risk.mean())


def ood_detection_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute AUROC, AUPRC, and FPR@95TPR for OOD vs IID separation."""
    id_s = np.asarray(id_scores, dtype=np.float64).ravel()
    ood_s = np.asarray(ood_scores, dtype=np.float64).ravel()
    y_true = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
    scores = np.concatenate([id_s, ood_s])
    auroc = float(roc_auc_score(y_true, scores))
    auprc = float(average_precision_score(y_true, scores))
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx_95 = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx_95, len(fpr) - 1)])
    return {"auroc": auroc, "auprc": auprc, "fpr95": fpr95}
