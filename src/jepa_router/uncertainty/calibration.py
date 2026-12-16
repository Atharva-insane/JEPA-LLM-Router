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


class WeightedSplitConformalCalibrator:
    """Covariate-reweighted split conformal predictor (Tibshirani et al., NeurIPS 2019).

    Estimates density-ratio importance weights w(x) = dP_target(x) / dP_cal(x) strictly from
    unlabelled covariate representations (never using target quality labels) to maintain coverage
    under covariate shift.
    """

    def __init__(self, alpha: float = 0.10, min_scale: float = 0.02, max_weight: float = 15.0) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        self.alpha = alpha
        self.min_scale = min_scale
        self.max_weight = max_weight
        self.cal_scores_two_: np.ndarray | None = None
        self.cal_feats_: np.ndarray | None = None
        self.cal_size_: int = 0

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        uncertainty_scale: np.ndarray,
        cal_covariates: np.ndarray,
        *,
        split_name: str = "cal",
    ) -> "WeightedSplitConformalCalibrator":
        if split_name != "cal":
            raise ValueError(
                f"Leakage guard: WeightedSplitConformalCalibrator must fit on split_name='cal', got {split_name!r}."
            )
        y_t = np.asarray(y_true, dtype=np.float64)
        y_p = np.asarray(y_pred, dtype=np.float64)
        sig = np.maximum(np.asarray(uncertainty_scale, dtype=np.float64), self.min_scale)
        cov = np.asarray(cal_covariates, dtype=np.float64)
        # Repeat query covariates if y_true is 2D (N_q, M)
        if y_t.ndim == 2 and cov.shape[0] == y_t.shape[0]:
            cov = np.repeat(cov, y_t.shape[1], axis=0)
        y_t_f = y_t.ravel()
        y_p_f = y_p.ravel()
        sig_f = sig.ravel()
        valid = ~np.isnan(y_t_f)
        self.cal_scores_two_ = np.abs(y_t_f[valid] - y_p_f[valid]) / sig_f[valid]
        self.cal_feats_ = cov[valid]
        self.cal_size_ = int(valid.sum())
        if self.cal_size_ < 10:
            raise ValueError(f"Need at least 10 labelled calibration samples, got {self.cal_size_}.")
        return self

    def _estimate_density_ratios(self, target_covariates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit logistic discriminator P(target | x) using ONLY unlabelled covariates."""
        assert self.cal_feats_ is not None
        tgt = np.asarray(target_covariates, dtype=np.float64)
        if np.allclose(self.cal_feats_.mean(axis=0), tgt.mean(axis=0), atol=1e-6) and np.allclose(
            self.cal_feats_.std(axis=0), tgt.std(axis=0), atol=1e-6
        ):
            return np.ones(len(self.cal_feats_), dtype=np.float64), np.ones(len(tgt), dtype=np.float64)
        x_dom = np.vstack([self.cal_feats_, tgt])
        y_dom = np.concatenate([np.zeros(len(self.cal_feats_)), np.ones(len(tgt))])
        clf = LogisticRegression(C=0.5, max_iter=300).fit(x_dom, y_dom)
        p_cal = np.clip(clf.predict_proba(self.cal_feats_)[:, 1], 1e-3, 1.0 - 1e-3)
        p_tgt = np.clip(clf.predict_proba(tgt)[:, 1], 1e-3, 1.0 - 1e-3)
        ratio_prior = len(self.cal_feats_) / max(len(tgt), 1)
        w_cal = np.clip(ratio_prior * (p_cal / (1.0 - p_cal)), 1.0 / self.max_weight, self.max_weight)
        w_tgt = np.clip(ratio_prior * (p_tgt / (1.0 - p_tgt)), 1.0 / self.max_weight, self.max_weight)
        return w_cal, w_tgt

    def predict_bounds(
        self,
        y_pred: np.ndarray,
        uncertainty_scale: np.ndarray,
        target_covariates: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return covariate-reweighted conformal (lcb, ucb) clipped to [0, 1]."""
        if self.cal_scores_two_ is None or self.cal_feats_ is None:
            raise RuntimeError("WeightedSplitConformalCalibrator must be fitted first.")
        y_p = np.asarray(y_pred, dtype=np.float64)
        sig = np.maximum(np.asarray(uncertainty_scale, dtype=np.float64), self.min_scale)
        tgt = np.asarray(target_covariates, dtype=np.float64)
        if y_p.ndim == 2 and tgt.shape[0] == y_p.shape[0]:
            tgt_expanded = np.repeat(tgt, y_p.shape[1], axis=0)
        else:
            tgt_expanded = tgt

        w_cal, w_tgt = self._estimate_density_ratios(tgt_expanded)
        order = np.argsort(self.cal_scores_two_)
        scores_sorted = self.cal_scores_two_[order]
        w_sorted = w_cal[order]
        cum_w = np.cumsum(w_sorted)
        sum_w_cal = float(w_sorted.sum())

        q_vals = np.empty(len(tgt_expanded), dtype=np.float64)
        max_score = float(scores_sorted[-1])
        for i, wt in enumerate(w_tgt):
            threshold = (1.0 - self.alpha) * (sum_w_cal + float(wt))
            pos = int(np.searchsorted(cum_w, threshold, side="left"))
            q_vals[i] = float(scores_sorted[pos]) if pos < len(scores_sorted) else max_score

        q_mat = q_vals.reshape(y_p.shape)
        half = q_mat * sig
        lcb = np.clip(y_p - half, 0.0, 1.0).astype(np.float32)
        ucb = np.clip(y_p + half, 0.0, 1.0).astype(np.float32)
        return lcb, ucb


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
