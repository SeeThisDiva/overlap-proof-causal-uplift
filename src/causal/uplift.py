"""From-scratch causal uplift meta-learners: S, T, X, cross-fitted DR, and baseline."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

from src.causal.config import load_config, resolve_path, resolve_project_root
from src.causal.utils import (
    PeakMemoryTracker,
    save_json,
    set_global_seed,
    validate_1d_finite,
    validate_2d_finite,
    validate_binary_1d,
    validate_prob_1d,
)

EstimatorFactory = Callable[[], Any]

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_jobs": 4,
    "verbose": -1,
    "force_col_wise": True,
}

DEFAULT_DR_STAGE2_OVERRIDES: dict[str, Any] = {
    "min_child_samples": 60,
    "reg_lambda": 5.0,
}


def _make_default_lgbm_classifier(
    seed: int = 42,
    lgbm_params: dict[str, Any] | None = None,
) -> lgb.LGBMClassifier:
    """Build a regularized default LightGBM binary classifier."""
    params: dict[str, Any] = {
        **DEFAULT_LGBM_PARAMS,
        "random_state": seed,
        **(lgbm_params or {}),
    }
    return lgb.LGBMClassifier(**params)


def _make_default_lgbm_regressor(
    seed: int = 42,
    lgbm_params: dict[str, Any] | None = None,
) -> lgb.LGBMRegressor:
    """Build a regularized default LightGBM regressor."""
    params: dict[str, Any] = {
        **DEFAULT_LGBM_PARAMS,
        "random_state": seed,
        **(lgbm_params or {}),
    }
    return lgb.LGBMRegressor(**params)


def _make_default_dr_stage2_regressor(
    seed: int = 42,
    lgbm_params: dict[str, Any] | None = None,
) -> lgb.LGBMRegressor:
    """Build a strongly regularized Stage-2 LightGBM regressor for DR pseudo-outcomes."""
    params: dict[str, Any] = {
        **DEFAULT_LGBM_PARAMS,
        **DEFAULT_DR_STAGE2_OVERRIDES,
        "random_state": seed,
        **(lgbm_params or {}),
    }
    return lgb.LGBMRegressor(**params)


def _clone_estimator(
    factory_or_none: EstimatorFactory | None,
    default_fn: EstimatorFactory,
) -> Any:
    """Instantiate a fresh unfitted estimator from a factory or fallback default."""
    if factory_or_none is None:
        return default_fn()
    if not callable(factory_or_none):
        raise TypeError(
            f"Estimator factory must be callable or None, got {type(factory_or_none).__name__}"
        )
    return factory_or_none()


def _is_binary_outcome(y: np.ndarray) -> bool:
    """Return True if all entries of y lie in {0, 1}."""
    return bool(np.all((y == 0.0) | (y == 1.0)))


def _predict_proba_pos(model: Any, X: np.ndarray) -> np.ndarray:
    """Extract positive-class probability (or continuous prediction) as float64 1D array."""
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=np.float64)
        if proba.ndim == 1:
            return proba.reshape(-1)
        if proba.ndim == 2:
            classes = getattr(model, "classes_", None)
            if classes is not None and len(classes) == 1:
                cls_val = float(classes[0])
                fill = 1.0 if cls_val == 1.0 else 0.0
                return np.full(proba.shape[0], fill, dtype=np.float64)
            if proba.shape[1] == 2:
                if classes is not None and len(classes) == 2:
                    cls_arr = np.asarray(classes, dtype=np.float64)
                    pos_idx = np.where(cls_arr == 1.0)[0]
                    if pos_idx.size == 1:
                        return proba[:, int(pos_idx[0])].copy()
                return proba[:, 1].copy()
            if proba.shape[1] == 1:
                return proba[:, 0].copy()
        raise ValueError(f"Unexpected predict_proba output shape: {proba.shape}")
    return np.asarray(model.predict(X), dtype=np.float64).reshape(-1)


def _validate_fit_inputs(
    X: Any,
    t: Any,
    y: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate (X, t, y) arrays for uplift meta-learners."""
    X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
    t_arr = np.ascontiguousarray(validate_binary_1d(t, "t"), dtype=np.int64)
    y_arr = np.ascontiguousarray(validate_1d_finite(y, "y"), dtype=np.float64)

    n = X_arr.shape[0]
    if t_arr.shape[0] != n or y_arr.shape[0] != n:
        raise ValueError(
            f"Length mismatch: X has {n} rows, t has {t_arr.shape[0]}, y has {y_arr.shape[0]}"
        )
    if not np.any(t_arr == 0) or not np.any(t_arr == 1):
        raise ValueError(
            "Both control (t=0) and treatment (t=1) arms must be present in training data."
        )
    return X_arr, t_arr, y_arr


def _validate_crossfit_hyperparams(n_folds: int, propensity_clip: float) -> None:
    """Validate K-fold cross-fitting hyperparameters."""
    if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 2:
        raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}")
    if (
        not isinstance(propensity_clip, (int, float))
        or isinstance(propensity_clip, bool)
        or not math.isfinite(float(propensity_clip))
        or not (0.0 < float(propensity_clip) < 0.5)
    ):
        raise ValueError(
            f"propensity_clip must be a finite float strictly in (0, 0.5), got {propensity_clip!r}"
        )


def _validate_crossfit_arm_counts(t_arr: np.ndarray, n_folds: int) -> None:
    """Ensure both treatment arms contain at least n_folds rows."""
    n_ctrl = int(np.sum(t_arr == 0))
    n_treat = int(np.sum(t_arr == 1))
    if n_ctrl < n_folds or n_treat < n_folds:
        raise ValueError(
            f"Each treatment arm must have >= n_folds ({n_folds}) rows; "
            f"got control={n_ctrl}, treated={n_treat}"
        )


def _build_stratified_splits(
    t_arr: np.ndarray,
    y_arr: np.ndarray,
    is_binary: bool,
    n_folds: int,
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Build deterministic stratified K-fold splits by (t, y) when possible, else t."""
    if is_binary:
        strata = 2 * t_arr + y_arr.astype(np.int64)
        _, counts = np.unique(strata, return_counts=True)
        strat_key = strata if np.all(counts >= n_folds) else t_arr
    else:
        strat_key = t_arr

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    n = t_arr.shape[0]
    fold_ids = np.full(n, -1, dtype=np.int64)
    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []
    dummy_x = np.empty((n, 1), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(dummy_x, strat_key)):
        fold_ids[va_idx] = fold
        train_indices.append(np.ascontiguousarray(tr_idx, dtype=np.int64))
        val_indices.append(np.ascontiguousarray(va_idx, dtype=np.int64))

    if np.any(fold_ids < 0):
        raise RuntimeError("Cross-fitting split failed to assign every row to a fold.")
    return fold_ids, train_indices, val_indices


def _compute_kish_ess(weights: np.ndarray) -> float:
    """Compute Kish's effective sample size (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(w * w))
    if denom <= 0.0:
        return 0.0
    numer = float(np.sum(w))
    return (numer * numer) / denom


def pehe(tau_true: Any, tau_pred: Any) -> float:
    """Precision in Estimation of Heterogeneous Effect: sqrt(mean((tau_true - tau_pred)^2))."""
    t_true = validate_1d_finite(tau_true, "tau_true")
    t_pred = validate_1d_finite(tau_pred, "tau_pred")
    if t_true.shape[0] != t_pred.shape[0]:
        raise ValueError(
            f"Length mismatch: tau_true has {t_true.shape[0]}, tau_pred has {t_pred.shape[0]}"
        )
    return float(np.sqrt(np.mean((t_true - t_pred) ** 2)))


def ate_bias(tau_true: Any, tau_pred: Any) -> float:
    """Signed ATE bias: mean(tau_pred) - mean(tau_true)."""
    t_true = validate_1d_finite(tau_true, "tau_true")
    t_pred = validate_1d_finite(tau_pred, "tau_pred")
    if t_true.shape[0] != t_pred.shape[0]:
        raise ValueError(
            f"Length mismatch: tau_true has {t_true.shape[0]}, tau_pred has {t_pred.shape[0]}"
        )
    return float(np.mean(t_pred) - np.mean(t_true))


class ConversionPropensityBaseline:
    """Non-causal conversion propensity baseline estimating P(Y=1 | X)."""

    def __init__(
        self,
        seed: int = 42,
        model_factory: EstimatorFactory | None = None,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.model_factory = model_factory
        self.lgbm_params = lgbm_params
        self._model: Any = None
        self._is_binary: bool = True
        self._n_features: int = 0
        self._is_fitted: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        t: np.ndarray | None = None,
    ) -> ConversionPropensityBaseline:
        """Fit outcome model predicting Y from X (optional t is ignored)."""
        del t
        X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
        y_arr = np.ascontiguousarray(validate_1d_finite(y, "y"), dtype=np.float64)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"Length mismatch: X has {X_arr.shape[0]} rows, y has {y_arr.shape[0]}"
            )

        self._is_binary = _is_binary_outcome(y_arr)
        y_fit = y_arr.astype(np.int64) if self._is_binary else y_arr
        default_fn = (
            (lambda: _make_default_lgbm_classifier(self.seed, self.lgbm_params))
            if self._is_binary
            else (lambda: _make_default_lgbm_regressor(self.seed, self.lgbm_params))
        )
        self._model = _clone_estimator(self.model_factory, default_fn)
        self._model.fit(X_arr, y_fit)
        self._n_features = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict conversion probability P(Y=1 | X) (or E[Y | X] if continuous)."""
        if not self._is_fitted:
            raise RuntimeError("ConversionPropensityBaseline must be fitted before predict().")
        X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
        if X_arr.shape[1] != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, got {X_arr.shape[1]}"
            )
        return _predict_proba_pos(self._model, X_arr)


class SLearner:
    """Single-model (S-learner) estimating mu(x, t) and returning mu(x, 1) - mu(x, 0)."""

    def __init__(
        self,
        seed: int = 42,
        outcome_model_factory: EstimatorFactory | None = None,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.outcome_model_factory = outcome_model_factory
        self.lgbm_params = lgbm_params
        self._model: Any = None
        self._n_features: int = 0
        self._is_fitted: bool = False

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> SLearner:
        """Fit a single response model on [X, t]."""
        X_arr, t_arr, y_arr = _validate_fit_inputs(X, t, y)
        is_binary = _is_binary_outcome(y_arr)
        y_fit = y_arr.astype(np.int64) if is_binary else y_arr
        X_aug = np.ascontiguousarray(
            np.column_stack([X_arr, t_arr.astype(np.float64)]),
            dtype=np.float64,
        )
        default_fn = (
            (lambda: _make_default_lgbm_classifier(self.seed, self.lgbm_params))
            if is_binary
            else (lambda: _make_default_lgbm_regressor(self.seed, self.lgbm_params))
        )
        self._model = _clone_estimator(self.outcome_model_factory, default_fn)
        self._model.fit(X_aug, y_fit)
        self._n_features = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict CATE tau_hat(x) = mu_hat(x, 1) - mu_hat(x, 0)."""
        if not self._is_fitted:
            raise RuntimeError("SLearner must be fitted before predict().")
        X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
        if X_arr.shape[1] != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, got {X_arr.shape[1]}"
            )
        n = X_arr.shape[0]
        X1 = np.ascontiguousarray(
            np.column_stack([X_arr, np.ones(n, dtype=np.float64)]),
            dtype=np.float64,
        )
        X0 = np.ascontiguousarray(
            np.column_stack([X_arr, np.zeros(n, dtype=np.float64)]),
            dtype=np.float64,
        )
        return _predict_proba_pos(self._model, X1) - _predict_proba_pos(self._model, X0)


class TLearner:
    """Two-model (T-learner) estimating separate mu0(x) and mu1(x) per arm."""

    def __init__(
        self,
        seed: int = 42,
        outcome_model_factory: EstimatorFactory | None = None,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.outcome_model_factory = outcome_model_factory
        self.lgbm_params = lgbm_params
        self._mu0_model: Any = None
        self._mu1_model: Any = None
        self._n_features: int = 0
        self._is_fitted: bool = False

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> TLearner:
        """Fit separate control (t=0) and treatment (t=1) outcome models."""
        X_arr, t_arr, y_arr = _validate_fit_inputs(X, t, y)
        is_binary = _is_binary_outcome(y_arr)
        y_fit = y_arr.astype(np.int64) if is_binary else y_arr

        ctrl_mask = t_arr == 0
        treat_mask = t_arr == 1
        if int(np.sum(ctrl_mask)) < 2 or int(np.sum(treat_mask)) < 2:
            raise ValueError("TLearner requires at least 2 samples in each treatment arm")

        default_mu0 = (
            (lambda: _make_default_lgbm_classifier(self.seed, self.lgbm_params))
            if is_binary
            else (lambda: _make_default_lgbm_regressor(self.seed, self.lgbm_params))
        )
        default_mu1 = (
            (lambda: _make_default_lgbm_classifier(self.seed + 1, self.lgbm_params))
            if is_binary
            else (lambda: _make_default_lgbm_regressor(self.seed + 1, self.lgbm_params))
        )

        self._mu0_model = _clone_estimator(self.outcome_model_factory, default_mu0)
        self._mu1_model = _clone_estimator(self.outcome_model_factory, default_mu1)
        self._mu0_model.fit(np.ascontiguousarray(X_arr[ctrl_mask]), y_fit[ctrl_mask])
        self._mu1_model.fit(np.ascontiguousarray(X_arr[treat_mask]), y_fit[treat_mask])

        self._n_features = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict CATE tau_hat(x) = mu1_hat(x) - mu0_hat(x)."""
        if not self._is_fitted:
            raise RuntimeError("TLearner must be fitted before predict().")
        X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
        if X_arr.shape[1] != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, got {X_arr.shape[1]}"
            )
        return _predict_proba_pos(self._mu1_model, X_arr) - _predict_proba_pos(
            self._mu0_model, X_arr
        )


class XLearner:
    """Strictly K-fold cross-fitted X-learner (Kunzel et al., 2019)."""

    def __init__(
        self,
        n_folds: int = 5,
        propensity_clip: float = 0.01,
        seed: int = 42,
        outcome_model_factory: EstimatorFactory | None = None,
        propensity_model_factory: EstimatorFactory | None = None,
        cate_model_factory: EstimatorFactory | None = None,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        _validate_crossfit_hyperparams(n_folds, propensity_clip)
        self.n_folds = n_folds
        self.propensity_clip = float(propensity_clip)
        self.seed = seed
        self.outcome_model_factory = outcome_model_factory
        self.propensity_model_factory = propensity_model_factory
        self.cate_model_factory = cate_model_factory
        self.lgbm_params = lgbm_params

        self._propensity_models: list[Any] = []
        self._tau0_model: Any = None
        self._tau1_model: Any = None
        self._n_features: int = 0
        self._is_fitted: bool = False
        self.crossfit_audit_: dict[str, Any] = {}

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> XLearner:
        """Fit cross-fitted Stage-1 nuisances (mu0, mu1, e) and Stage-2 (tau0, tau1)."""
        X_arr, t_arr, y_arr = _validate_fit_inputs(X, t, y)
        _validate_crossfit_arm_counts(t_arr, self.n_folds)

        is_binary = _is_binary_outcome(y_arr)
        y_fit = y_arr.astype(np.int64) if is_binary else y_arr
        n = X_arr.shape[0]

        fold_ids, train_indices, val_indices = _build_stratified_splits(
            t_arr, y_arr, is_binary, self.n_folds, self.seed
        )

        oof_mu0 = np.full(n, np.nan, dtype=np.float64)
        oof_mu1 = np.full(n, np.nan, dtype=np.float64)
        oof_e = np.full(n, np.nan, dtype=np.float64)
        self._propensity_models = []

        for k in range(self.n_folds):
            tr_idx = train_indices[k]
            va_idx = val_indices[k]
            tr_ctrl = tr_idx[t_arr[tr_idx] == 0]
            tr_treat = tr_idx[t_arr[tr_idx] == 1]

            base_seed = self.seed + 100 * k
            default_mu0 = (
                (lambda s=base_seed: _make_default_lgbm_classifier(s, self.lgbm_params))
                if is_binary
                else (lambda s=base_seed: _make_default_lgbm_regressor(s, self.lgbm_params))
            )
            default_mu1 = (
                (lambda s=base_seed + 1: _make_default_lgbm_classifier(s, self.lgbm_params))
                if is_binary
                else (lambda s=base_seed + 1: _make_default_lgbm_regressor(s, self.lgbm_params))
            )
            def default_e(s: int = base_seed + 2) -> Any:
                return _make_default_lgbm_classifier(s, self.lgbm_params)

            mu0_k = _clone_estimator(self.outcome_model_factory, default_mu0)
            mu1_k = _clone_estimator(self.outcome_model_factory, default_mu1)
            e_k = _clone_estimator(self.propensity_model_factory, default_e)

            mu0_k.fit(np.ascontiguousarray(X_arr[tr_ctrl]), y_fit[tr_ctrl])
            mu1_k.fit(np.ascontiguousarray(X_arr[tr_treat]), y_fit[tr_treat])
            e_k.fit(np.ascontiguousarray(X_arr[tr_idx]), t_arr[tr_idx])

            X_va = np.ascontiguousarray(X_arr[va_idx])
            oof_mu0[va_idx] = _predict_proba_pos(mu0_k, X_va)
            oof_mu1[va_idx] = _predict_proba_pos(mu1_k, X_va)
            oof_e[va_idx] = _predict_proba_pos(e_k, X_va)
            self._propensity_models.append(e_k)

        if not (
            np.all(np.isfinite(oof_mu0))
            and np.all(np.isfinite(oof_mu1))
            and np.all(np.isfinite(oof_e))
        ):
            raise RuntimeError("Cross-fitted OOF nuisance predictions contain NaN/Inf.")

        e_clip = np.clip(oof_e, self.propensity_clip, 1.0 - self.propensity_clip)
        n_clipped = int(
            np.sum((oof_e < self.propensity_clip) | (oof_e > 1.0 - self.propensity_clip))
        )
        ipw = np.where(t_arr == 1, 1.0 / e_clip, 1.0 / (1.0 - e_clip))
        max_ipw_weight = float(np.max(ipw))

        treat_mask = t_arr == 1
        ctrl_mask = t_arr == 0
        D1 = y_arr[treat_mask] - oof_mu0[treat_mask]
        D0 = oof_mu1[ctrl_mask] - y_arr[ctrl_mask]

        self._tau1_model = _clone_estimator(
            self.cate_model_factory,
            lambda: _make_default_lgbm_regressor(self.seed + 900, self.lgbm_params),
        )
        self._tau0_model = _clone_estimator(
            self.cate_model_factory,
            lambda: _make_default_lgbm_regressor(self.seed + 901, self.lgbm_params),
        )
        self._tau1_model.fit(np.ascontiguousarray(X_arr[treat_mask]), D1)
        self._tau0_model.fit(np.ascontiguousarray(X_arr[ctrl_mask]), D0)

        self.crossfit_audit_ = {
            "n_folds": self.n_folds,
            "fold_ids": fold_ids,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "oof_mu0": oof_mu0,
            "oof_mu1": oof_mu1,
            "oof_e": oof_e,
            "e_clipped": e_clip,
            "n_propensity_clipped": n_clipped,
            "max_ipw_weight": max_ipw_weight,
            "ess": _compute_kish_ess(ipw),
            "D1": D1,
            "D0": D0,
        }
        self._n_features = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict CATE tau_hat(x) = g(x) * tau0(x) + (1 - g(x)) * tau1(x)."""
        if not self._is_fitted:
            raise RuntimeError("XLearner must be fitted before predict().")
        X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
        if X_arr.shape[1] != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, got {X_arr.shape[1]}"
            )
        e_stack = np.vstack([_predict_proba_pos(m, X_arr) for m in self._propensity_models])
        g = np.clip(np.mean(e_stack, axis=0), self.propensity_clip, 1.0 - self.propensity_clip)
        tau0 = np.asarray(self._tau0_model.predict(X_arr), dtype=np.float64).reshape(-1)
        tau1 = np.asarray(self._tau1_model.predict(X_arr), dtype=np.float64).reshape(-1)
        return g * tau0 + (1.0 - g) * tau1


class DRLearner:
    """Strictly K-fold cross-fitted Doubly Robust (AIPW) meta-learner."""

    def __init__(
        self,
        n_folds: int = 5,
        propensity_clip: float = 0.01,
        seed: int = 42,
        outcome_model_factory: EstimatorFactory | None = None,
        propensity_model_factory: EstimatorFactory | None = None,
        cate_model_factory: EstimatorFactory | None = None,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        _validate_crossfit_hyperparams(n_folds, propensity_clip)
        self.n_folds = n_folds
        self.propensity_clip = float(propensity_clip)
        self.seed = seed
        self.outcome_model_factory = outcome_model_factory
        self.propensity_model_factory = propensity_model_factory
        self.cate_model_factory = cate_model_factory
        self.lgbm_params = lgbm_params

        self._cate_model: Any = None
        self._n_features: int = 0
        self._is_fitted: bool = False
        self.crossfit_audit_: dict[str, Any] = {}

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
        known_propensity: np.ndarray | None = None,
    ) -> DRLearner:
        """Fit cross-fitted nuisance models, construct DR pseudo-outcome psi, and fit Stage-2."""
        X_arr, t_arr, y_arr = _validate_fit_inputs(X, t, y)
        _validate_crossfit_arm_counts(t_arr, self.n_folds)

        n = X_arr.shape[0]
        kp_arr: np.ndarray | None = None
        if known_propensity is not None:
            kp_arr = validate_prob_1d(known_propensity, "known_propensity", strict_open=True)
            if kp_arr.shape[0] != n:
                raise ValueError(
                    f"Length mismatch: known_propensity has {kp_arr.shape[0]}, expected {n}"
                )

        is_binary = _is_binary_outcome(y_arr)
        y_fit = y_arr.astype(np.int64) if is_binary else y_arr

        fold_ids, train_indices, val_indices = _build_stratified_splits(
            t_arr, y_arr, is_binary, self.n_folds, self.seed
        )

        oof_mu0 = np.full(n, np.nan, dtype=np.float64)
        oof_mu1 = np.full(n, np.nan, dtype=np.float64)
        oof_e = kp_arr.copy() if kp_arr is not None else np.full(n, np.nan, dtype=np.float64)

        for k in range(self.n_folds):
            tr_idx = train_indices[k]
            va_idx = val_indices[k]
            tr_ctrl = tr_idx[t_arr[tr_idx] == 0]
            tr_treat = tr_idx[t_arr[tr_idx] == 1]

            base_seed = self.seed + 100 * k
            default_mu0 = (
                (lambda s=base_seed: _make_default_lgbm_classifier(s, self.lgbm_params))
                if is_binary
                else (lambda s=base_seed: _make_default_lgbm_regressor(s, self.lgbm_params))
            )
            default_mu1 = (
                (lambda s=base_seed + 1: _make_default_lgbm_classifier(s, self.lgbm_params))
                if is_binary
                else (lambda s=base_seed + 1: _make_default_lgbm_regressor(s, self.lgbm_params))
            )

            mu0_k = _clone_estimator(self.outcome_model_factory, default_mu0)
            mu1_k = _clone_estimator(self.outcome_model_factory, default_mu1)

            mu0_k.fit(np.ascontiguousarray(X_arr[tr_ctrl]), y_fit[tr_ctrl])
            mu1_k.fit(np.ascontiguousarray(X_arr[tr_treat]), y_fit[tr_treat])

            X_va = np.ascontiguousarray(X_arr[va_idx])
            oof_mu0[va_idx] = _predict_proba_pos(mu0_k, X_va)
            oof_mu1[va_idx] = _predict_proba_pos(mu1_k, X_va)

            if kp_arr is None:
                def default_e(s: int = base_seed + 2) -> Any:
                    return _make_default_lgbm_classifier(s, self.lgbm_params)

                e_k = _clone_estimator(self.propensity_model_factory, default_e)
                e_k.fit(np.ascontiguousarray(X_arr[tr_idx]), t_arr[tr_idx])
                oof_e[va_idx] = _predict_proba_pos(e_k, X_va)

        if not (
            np.all(np.isfinite(oof_mu0))
            and np.all(np.isfinite(oof_mu1))
            and np.all(np.isfinite(oof_e))
        ):
            raise RuntimeError("Cross-fitted OOF nuisance predictions contain NaN/Inf.")

        e_clip = np.clip(oof_e, self.propensity_clip, 1.0 - self.propensity_clip)
        n_clipped = int(
            np.sum((oof_e < self.propensity_clip) | (oof_e > 1.0 - self.propensity_clip))
        )
        ipw = np.where(t_arr == 1, 1.0 / e_clip, 1.0 / (1.0 - e_clip))
        max_ipw_weight = float(np.max(ipw))

        t_float = t_arr.astype(np.float64)
        psi = (
            (oof_mu1 - oof_mu0)
            + t_float * (y_arr - oof_mu1) / e_clip
            - (1.0 - t_float) * (y_arr - oof_mu0) / (1.0 - e_clip)
        )

        self._cate_model = _clone_estimator(
            self.cate_model_factory,
            lambda: _make_default_dr_stage2_regressor(self.seed + 999, self.lgbm_params),
        )
        self._cate_model.fit(X_arr, psi)

        self.crossfit_audit_ = {
            "n_folds": self.n_folds,
            "fold_ids": fold_ids,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "oof_mu0": oof_mu0,
            "oof_mu1": oof_mu1,
            "oof_e": oof_e,
            "e_clipped": e_clip,
            "psi": psi,
            "n_propensity_clipped": n_clipped,
            "max_ipw_weight": max_ipw_weight,
            "ess": _compute_kish_ess(ipw),
            "used_known_propensity": kp_arr is not None,
        }
        self._n_features = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict CATE tau_hat(x) from the Stage-2 DR regressor."""
        if not self._is_fitted:
            raise RuntimeError("DRLearner must be fitted before predict().")
        X_arr = np.ascontiguousarray(validate_2d_finite(X, "X"), dtype=np.float64)
        if X_arr.shape[1] != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, got {X_arr.shape[1]}"
            )
        return np.asarray(self._cate_model.predict(X_arr), dtype=np.float64).reshape(-1)


def fit_predict_leaky_dr_ablation(
    X_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    propensity_clip: float = 0.01,
    seed: int = 42,
    lgbm_params: dict[str, Any] | None = None,
) -> np.ndarray:
    """INTERNAL ABLATION ONLY: intentionally fits and predicts nuisances in-sample.

    Demonstrates the overfitting bias/variance penalty of omitting K-fold cross-fitting.
    NEVER use in production or evaluation pipelines.
    """
    _validate_crossfit_hyperparams(2, propensity_clip)
    X_tr, t_tr, y_tr = _validate_fit_inputs(X_train, t_train, y_train)
    X_te = np.ascontiguousarray(validate_2d_finite(X_test, "X_test"), dtype=np.float64)
    if X_te.shape[1] != X_tr.shape[1]:
        raise ValueError(
            f"Feature mismatch: X_train has {X_tr.shape[1]}, X_test has {X_te.shape[1]}"
        )

    is_binary = _is_binary_outcome(y_tr)
    y_fit = y_tr.astype(np.int64) if is_binary else y_tr
    ctrl_mask = t_tr == 0
    treat_mask = t_tr == 1

    if is_binary:
        mu0 = _make_default_lgbm_classifier(seed, lgbm_params)
        mu1 = _make_default_lgbm_classifier(seed + 1, lgbm_params)
    else:
        mu0 = _make_default_lgbm_regressor(seed, lgbm_params)
        mu1 = _make_default_lgbm_regressor(seed + 1, lgbm_params)
    e_model = _make_default_lgbm_classifier(seed + 2, lgbm_params)

    mu0.fit(np.ascontiguousarray(X_tr[ctrl_mask]), y_fit[ctrl_mask])
    mu1.fit(np.ascontiguousarray(X_tr[treat_mask]), y_fit[treat_mask])
    e_model.fit(X_tr, t_tr)

    # Intentionally leaky: in-sample nuisance predictions on X_tr
    mu0_in = _predict_proba_pos(mu0, X_tr)
    mu1_in = _predict_proba_pos(mu1, X_tr)
    e_in = np.clip(_predict_proba_pos(e_model, X_tr), propensity_clip, 1.0 - propensity_clip)

    t_float = t_tr.astype(np.float64)
    psi_leaky = (
        (mu1_in - mu0_in)
        + t_float * (y_tr - mu1_in) / e_in
        - (1.0 - t_float) * (y_tr - mu0_in) / (1.0 - e_in)
    )
    cate_model = _make_default_dr_stage2_regressor(seed + 999, lgbm_params)
    cate_model.fit(X_tr, psi_leaky)
    return np.asarray(cate_model.predict(X_te), dtype=np.float64).reshape(-1)


def _evaluate_score_vector(
    tau_true: np.ndarray,
    mu0_true: np.ndarray,
    scores: np.ndarray,
    elapsed_s: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute synthetic evaluation metrics for a single learner's predictions."""
    n = scores.shape[0]
    k_top = max(1, int(round(0.20 * n)))
    top_idx = np.argpartition(scores, -k_top)[-k_top:]

    sp_r: float | None
    if float(np.std(scores)) <= 1e-12 or float(np.std(tau_true)) <= 1e-12:
        sp_r = None
    else:
        stat = float(spearmanr(tau_true, scores).statistic)
        sp_r = stat if math.isfinite(stat) else None

    result: dict[str, Any] = {
        "pehe": round(pehe(tau_true, scores), 6),
        "ate_bias": round(ate_bias(tau_true, scores), 6),
        "pred_ate": round(float(np.mean(scores)), 6),
        "spearman_r": round(sp_r, 6) if sp_r is not None else None,
        "top20_mean_mu0": round(float(np.mean(mu0_true[top_idx])), 6),
        "top20_mean_tau": round(float(np.mean(tau_true[top_idx])), 6),
        "fit_predict_s": round(float(elapsed_s), 4),
    }
    if extra:
        result.update(extra)
    return result


def _plot_phase2_figure(
    tau_true: np.ndarray,
    preds: dict[str, np.ndarray],
    model_metrics: dict[str, dict[str, Any]],
    out_path: Any,
) -> None:
    """Create 2-panel Phase 2 diagnostic figure: PEHE bar comparison & CATE calibration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Okabe-Ito colorblind-safe palette
    palette = {
        "constant_ate": "#7F7F7F",
        "conversion_propensity": "#CC79A7",
        "s_learner": "#56B4E9",
        "t_learner": "#E69F00",
        "x_learner": "#009E73",
        "dr_learner": "#0072B2",
        "leaky_dr_ablation": "#D55E00",
    }
    labels = {
        "constant_ate": "Constant ATE",
        "conversion_propensity": "Conv. Propensity*",
        "s_learner": "S-Learner",
        "t_learner": "T-Learner",
        "x_learner": "X-Learner (CF)",
        "dr_learner": "DR-Learner (CF)",
        "leaky_dr_ablation": "Leaky DR (Abl.)",
    }
    order = [
        "dr_learner",
        "x_learner",
        "t_learner",
        "s_learner",
        "leaky_dr_ablation",
        "constant_ate",
        "conversion_propensity",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=150)

    # Panel A: PEHE horizontal bar chart
    pehe_vals = [model_metrics[k]["pehe"] for k in order]
    bar_labels = [labels[k] for k in order]
    bar_colors = [palette[k] for k in order]
    y_pos = np.arange(len(order))

    bars = ax1.barh(y_pos, pehe_vals, color=bar_colors, edgecolor="white", height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(bar_labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("PEHE (lower is better)", fontsize=10)
    ax1.set_title("A. Synthetic Held-Out CATE Error (PEHE)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    max_pehe = max(pehe_vals) if pehe_vals else 1.0
    ax1.set_xlim(0.0, max_pehe * 1.22)
    for bar, val in zip(bars, pehe_vals, strict=True):
        ax1.text(
            val + max_pehe * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    ax1.text(
        0.0,
        -0.15,
        "*Conv. Propensity predicts P(Y=1|X), not tau(x).",
        transform=ax1.transAxes,
        fontsize=8,
        color="#555555",
    )

    # Panel B: Predicted vs True tau(x) binned calibration curve
    n_bins = 20
    tau_min = float(np.quantile(tau_true, 0.005))
    tau_max = float(np.quantile(tau_true, 0.995))

    rng = np.random.default_rng(42)
    dr_pred = preds["dr_learner"]
    sub_n = min(3000, tau_true.shape[0])
    sub_idx = rng.choice(tau_true.shape[0], size=sub_n, replace=False)
    ax2.scatter(
        tau_true[sub_idx],
        dr_pred[sub_idx],
        s=7,
        alpha=0.14,
        color=palette["dr_learner"],
        edgecolors="none",
        rasterized=True,
        label="DR samples (n=3k)",
    )

    cal_models = ["s_learner", "t_learner", "x_learner", "dr_learner"]
    edges = np.quantile(tau_true, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    bin_ids = np.clip(np.digitize(tau_true, edges) - 1, 0, n_bins - 1)

    for key in cal_models:
        p = preds[key]
        bx: list[float] = []
        by: list[float] = []
        for b in range(n_bins):
            mask = bin_ids == b
            if np.any(mask):
                bx.append(float(np.mean(tau_true[mask])))
                by.append(float(np.mean(p[mask])))
        ax2.plot(
            bx,
            by,
            marker="o",
            markersize=3.8,
            linewidth=1.8,
            color=palette[key],
            label=labels[key],
        )

    ax2.plot(
        [tau_min, tau_max],
        [tau_min, tau_max],
        linestyle="--",
        linewidth=1.4,
        color="#222222",
        label="Ideal (y = x)",
    )
    ax2.set_xlabel("True CATE tau(x)", fontsize=10)
    ax2.set_ylabel(r"Predicted CATE $\hat{\tau}(x)$", fontsize=10)
    ax2.set_title("B. Predicted vs True CATE Calibration (20 Bins)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.2, frameon=True, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase_2(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run Phase 2 synthetic meta-learner benchmark, save metrics, figure, and predictions."""
    import polars as pl

    from src.causal.dgp import generate_synthetic_uplift_data

    cfg = config if config is not None else load_config()
    seed = int(cfg["seed"])
    set_global_seed(seed)

    syn_cfg = cfg["synthetic_dgp"]
    total_n = int(syn_cfg.get("n_samples", 50000))
    n_train = total_n // 2
    n_test = total_n - n_train
    n_features = int(syn_cfg.get("n_features", 12))
    n_folds = int(cfg["uplift"].get("n_folds_crossfit", 5))
    max_ram_gb = float(cfg["profiling"].get("max_ram_gb", 6.0))
    propensity_clip = 0.01
    p_min = 0.10

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        # Confounded observational training set
        dgp_train = generate_synthetic_uplift_data(
            n_samples=n_train,
            n_features=n_features,
            confounding_strength=1.0,
            p_min=p_min,
            noise_std=0.0,
            binary_outcome=True,
            seed=seed,
        )
        # Independent unconfounded RCT holdout test set for unbiased Qini/AUUC & profit eval
        dgp_test = generate_synthetic_uplift_data(
            n_samples=n_test,
            n_features=n_features,
            confounding_strength=0.0,
            p_min=p_min,
            noise_std=0.0,
            binary_outcome=True,
            seed=seed + 1,
        )

        X_train = np.ascontiguousarray(dgp_train.X, dtype=np.float64)
        t_train = np.ascontiguousarray(dgp_train.t, dtype=np.int64)
        y_train = np.ascontiguousarray(dgp_train.y, dtype=np.float64)

        X_test = np.ascontiguousarray(dgp_test.X, dtype=np.float64)
        t_test = np.ascontiguousarray(dgp_test.t, dtype=np.int64)
        y_test = np.ascontiguousarray(dgp_test.y, dtype=np.float64)
        mu0_test = np.ascontiguousarray(dgp_test.mu0, dtype=np.float64)
        mu1_test = np.ascontiguousarray(dgp_test.mu1, dtype=np.float64)
        tau_test = np.ascontiguousarray(dgp_test.tau, dtype=np.float64)
        prop_test = np.ascontiguousarray(dgp_test.propensity, dtype=np.float64)
        seg_test = np.asarray(dgp_test.segment)

        dgp_y0 = getattr(dgp_test, "y0", None)
        dgp_y1 = getattr(dgp_test, "y1", None)
        if dgp_y0 is not None and dgp_y1 is not None:
            y0_test = np.asarray(dgp_y0, dtype=np.float64)
            y1_test = np.asarray(dgp_y1, dtype=np.float64)
        else:
            y0_test = np.where(t_test == 0, y_test, np.nan)
            y1_test = np.where(t_test == 1, y_test, np.nan)

        preds: dict[str, np.ndarray] = {}
        model_metrics: dict[str, dict[str, Any]] = {}

        # 1. Constant-ATE (naive observational train difference in means)
        t0 = time.perf_counter()
        const_ate = float(np.mean(y_train[t_train == 1]) - np.mean(y_train[t_train == 0]))
        preds["constant_ate"] = np.full(X_test.shape[0], const_ate, dtype=np.float64)
        model_metrics["constant_ate"] = _evaluate_score_vector(
            tau_test,
            mu0_test,
            preds["constant_ate"],
            time.perf_counter() - t0,
            extra={"note": "naive observational train diff-in-means E[Y|T=1]-E[Y|T=0]"},
        )

        # 2. Conversion Propensity Baseline
        t0 = time.perf_counter()
        conv_model = ConversionPropensityBaseline(seed=seed).fit(X_train, y_train, t=t_train)
        preds["conversion_propensity"] = conv_model.predict(X_test)
        model_metrics["conversion_propensity"] = _evaluate_score_vector(
            tau_test, mu0_test, preds["conversion_propensity"], time.perf_counter() - t0
        )

        # 3. S-Learner
        t0 = time.perf_counter()
        s_model = SLearner(seed=seed).fit(X_train, t_train, y_train)
        preds["s_learner"] = s_model.predict(X_test)
        model_metrics["s_learner"] = _evaluate_score_vector(
            tau_test, mu0_test, preds["s_learner"], time.perf_counter() - t0
        )

        # 4. T-Learner
        t0 = time.perf_counter()
        t_model = TLearner(seed=seed).fit(X_train, t_train, y_train)
        preds["t_learner"] = t_model.predict(X_test)
        model_metrics["t_learner"] = _evaluate_score_vector(
            tau_test, mu0_test, preds["t_learner"], time.perf_counter() - t0
        )

        # 5. X-Learner (strict K-fold cross-fitted)
        t0 = time.perf_counter()
        x_model = XLearner(
            n_folds=n_folds, propensity_clip=propensity_clip, seed=seed
        ).fit(X_train, t_train, y_train)
        preds["x_learner"] = x_model.predict(X_test)
        x_audit = x_model.crossfit_audit_
        model_metrics["x_learner"] = _evaluate_score_vector(
            tau_test,
            mu0_test,
            preds["x_learner"],
            time.perf_counter() - t0,
            extra={
                "crossfit_audit": {
                    "n_folds": int(x_audit["n_folds"]),
                    "n_propensity_clipped": int(x_audit["n_propensity_clipped"]),
                    "max_ipw_weight": round(float(x_audit["max_ipw_weight"]), 4),
                    "ess": round(float(x_audit["ess"]), 2),
                }
            },
        )

        # 6. DR-Learner (strict K-fold cross-fitted)
        t0 = time.perf_counter()
        dr_model = DRLearner(
            n_folds=n_folds, propensity_clip=propensity_clip, seed=seed
        ).fit(X_train, t_train, y_train)
        preds["dr_learner"] = dr_model.predict(X_test)
        dr_audit = dr_model.crossfit_audit_
        model_metrics["dr_learner"] = _evaluate_score_vector(
            tau_test,
            mu0_test,
            preds["dr_learner"],
            time.perf_counter() - t0,
            extra={
                "crossfit_audit": {
                    "n_folds": int(dr_audit["n_folds"]),
                    "n_propensity_clipped": int(dr_audit["n_propensity_clipped"]),
                    "max_ipw_weight": round(float(dr_audit["max_ipw_weight"]), 4),
                    "ess": round(float(dr_audit["ess"]), 2),
                    "psi_mean": round(float(np.mean(dr_audit["psi"])), 6),
                    "psi_std": round(float(np.std(dr_audit["psi"])), 6),
                }
            },
        )

        # 7. Leaky DR Ablation (in-sample nuisance overfitting demonstration)
        t0 = time.perf_counter()
        preds["leaky_dr_ablation"] = fit_predict_leaky_dr_ablation(
            X_train, t_train, y_train, X_test, propensity_clip=propensity_clip, seed=seed
        )
        model_metrics["leaky_dr_ablation"] = _evaluate_score_vector(
            tau_test, mu0_test, preds["leaky_dr_ablation"], time.perf_counter() - t0
        )

        # Save held-out test predictions parquet for Phase 3, Phase 7, and Streamlit
        rng_rand = np.random.default_rng(seed + 777)
        score_random = rng_rand.uniform(0.0, 1.0, size=X_test.shape[0])

        parquet_cols: dict[str, Any] = {
            f"f{i}": X_test[:, i] for i in range(X_test.shape[1])
        }
        parquet_cols.update(
            {
                "t": t_test,
                "y": y_test,
                "y0": y0_test,
                "y1": y1_test,
                "mu0": mu0_test,
                "mu1": mu1_test,
                "tau": tau_test,
                "propensity": prop_test,
                "segment": seg_test,
                "score_random": score_random,
                "score_conversion": preds["conversion_propensity"],
                "score_s_learner": preds["s_learner"],
                "score_t_learner": preds["t_learner"],
                "score_x_learner": preds["x_learner"],
                "score_dr_learner": preds["dr_learner"],
                "score_leaky_dr_ablation": preds["leaky_dr_ablation"],
                "score_oracle": tau_test,
            }
        )
        preds_path = resolve_path("data/processed/synthetic_test_preds.parquet")
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(parquet_cols).write_parquet(preds_path)

        fig_path = resolve_path("figures/phase2_synthetic_cate_pehe.png")
        _plot_phase2_figure(tau_test, preds, model_metrics, fig_path)

    tracker.assert_within_limit()

    metrics_path = resolve_path("reports/metrics_phase_2.json")
    root = resolve_project_root().resolve()

    def _rel_posix(p: Path) -> str:
        resolved = p.resolve()
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            return resolved.as_posix()

    metrics: dict[str, Any] = {
        "phase": 2,
        "seed": seed,
        "dataset": {
            "name": "synthetic_dgp",
            "n_samples": total_n,
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "n_features": int(X_train.shape[1]),
            "train_confounding_strength": 1.0,
            "test_confounding_strength": 0.0,
            "test_is_unconfounded_rct": True,
            "naive_obs_diff_in_means_ate_train": round(const_ate, 6),
            "p_min": p_min,
            "true_ate_test": round(float(np.mean(tau_test)), 6),
            "true_tau_std_test": round(float(np.std(tau_test)), 6),
            "treat_rate_train": round(float(np.mean(t_train)), 6),
            "outcome_rate_train": round(float(np.mean(y_train)), 6),
            "n_folds_crossfit": n_folds,
            "propensity_clip": propensity_clip,
        },
        "models": model_metrics,
        "artifacts": {
            "metrics_json": _rel_posix(metrics_path),
            "figure_png": _rel_posix(fig_path),
            "test_preds_parquet": _rel_posix(preds_path),
        },
        "profiling": tracker.summary_dict(),
    }
    save_json(metrics, metrics_path)
    return metrics


if __name__ == "__main__":
    result = run_phase_2()
    print(f"Phase 2 complete | True ATE (test): {result['dataset']['true_ate_test']:.5f}")
    print(f"{'Model':<24} {'PEHE':>8} {'ATE Bias':>10} {'Spearman':>10} {'Top20 mu0':>10} {'Time(s)':>8}")
    print("-" * 74)
    for name, m in result["models"].items():
        sp = "None" if m["spearman_r"] is None else f"{m['spearman_r']:.4f}"
        print(
            f"{name:<24} {m['pehe']:>8.5f} {m['ate_bias']:>10.5f} "
            f"{sp:>10} {m['top20_mean_mu0']:>10.4f} {m['fit_predict_s']:>8.2f}"
        )
    prof = result["profiling"]
    print(f"Peak RAM: {prof['peak_rss_mb']:.1f} MB ({prof['peak_rss_gb']:.3f} GB) | Elapsed: {prof['elapsed_s']:.2f}s")
