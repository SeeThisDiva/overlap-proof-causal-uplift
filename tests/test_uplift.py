"""Unit tests for S, T, X, DR uplift meta-learners and ConversionPropensityBaseline."""

from __future__ import annotations

import numpy as np
import pytest

from src.causal.dgp import generate_synthetic_uplift_data
from src.causal.uplift import (
    ConversionPropensityBaseline,
    DRLearner,
    SLearner,
    TLearner,
    XLearner,
    ate_bias,
    pehe,
)


def _split_synthetic(n_samples: int = 6000, seed: int = 42) -> tuple[np.ndarray, ...]:
    """Generate and deterministically split synthetic uplift data 50/50."""
    dgp = generate_synthetic_uplift_data(
        n_samples=n_samples,
        n_features=12,
        confounding_strength=1.0,
        p_min=0.10,
        noise_std=0.0,
        binary_outcome=True,
        seed=seed,
    )
    mid = n_samples // 2
    return (
        dgp.X[:mid],
        dgp.t[:mid],
        dgp.y[:mid],
        dgp.X[mid:],
        dgp.mu0[mid:],
        dgp.tau[mid:],
    )


def test_metrics_exact_values() -> None:
    """Verify PEHE and signed ATE bias on simple hand-crafted arrays."""
    tau_true = np.array([0.0, 1.0, 2.0])
    tau_pred = np.array([0.0, 2.0, 2.0])
    assert np.isclose(pehe(tau_true, tau_pred), np.sqrt(1.0 / 3.0), atol=1e-12)
    assert np.isclose(ate_bias(tau_true, tau_pred), 1.0 / 3.0, atol=1e-12)


def test_all_learners_beat_constant_ate_on_synthetic() -> None:
    """S, T, X, and cross-fitted DR must all achieve lower PEHE than constant ATE."""
    X_tr, t_tr, y_tr, X_te, _, tau_te = _split_synthetic(n_samples=6000, seed=42)
    const_ate = float(np.mean(y_tr[t_tr == 1]) - np.mean(y_tr[t_tr == 0]))
    baseline_pehe = pehe(tau_te, np.full_like(tau_te, const_ate))

    fast_lgbm = {"n_estimators": 100, "learning_rate": 0.05, "n_jobs": 2}
    learners = {
        "S": SLearner(seed=42, lgbm_params=fast_lgbm),
        "T": TLearner(seed=42, lgbm_params=fast_lgbm),
        "X": XLearner(n_folds=3, seed=42, lgbm_params=fast_lgbm),
        "DR": DRLearner(n_folds=3, seed=42, lgbm_params=fast_lgbm),
    }
    for name, model in learners.items():
        preds = model.fit(X_tr, t_tr, y_tr).predict(X_te)
        model_pehe = pehe(tau_te, preds)
        assert model_pehe < baseline_pehe, (
            f"{name}-learner PEHE {model_pehe:.5f} did not beat constant ATE {baseline_pehe:.5f}"
        )


def test_deterministic_reproducibility() -> None:
    """Identical seeds must produce identical predictions across all learners."""
    X_tr, t_tr, y_tr, X_te, _, _ = _split_synthetic(n_samples=1200, seed=42)
    fast_lgbm = {"n_estimators": 30, "n_jobs": 1}

    c1 = ConversionPropensityBaseline(seed=42, lgbm_params=fast_lgbm).fit(X_tr, y_tr).predict(X_te)
    c2 = ConversionPropensityBaseline(seed=42, lgbm_params=fast_lgbm).fit(X_tr, y_tr).predict(X_te)
    np.testing.assert_allclose(c1, c2, atol=1e-12)

    for cls in (SLearner, TLearner):
        p1 = cls(seed=42, lgbm_params=fast_lgbm).fit(X_tr, t_tr, y_tr).predict(X_te)
        p2 = cls(seed=42, lgbm_params=fast_lgbm).fit(X_tr, t_tr, y_tr).predict(X_te)
        np.testing.assert_allclose(p1, p2, atol=1e-12)

    for cls in (XLearner, DRLearner):
        p1 = cls(n_folds=3, seed=42, lgbm_params=fast_lgbm).fit(X_tr, t_tr, y_tr).predict(X_te)
        p2 = cls(n_folds=3, seed=42, lgbm_params=fast_lgbm).fit(X_tr, t_tr, y_tr).predict(X_te)
        np.testing.assert_allclose(p1, p2, atol=1e-12)


def test_unfitted_predict_raises_runtime_error() -> None:
    """Calling predict() before fit() must raise RuntimeError on all 5 classes."""
    X = np.zeros((10, 4), dtype=np.float64)
    for model in (
        ConversionPropensityBaseline(),
        SLearner(),
        TLearner(),
        XLearner(),
        DRLearner(),
    ):
        with pytest.raises(RuntimeError):
            model.predict(X)


@pytest.mark.parametrize("learner_cls", [SLearner, TLearner, XLearner, DRLearner])
def test_single_arm_treatment_raises_value_error(learner_cls: type) -> None:
    """Single-arm treatment data (all t=0 or all t=1) must raise ValueError."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 4))
    y = rng.integers(0, 2, size=40).astype(np.float64)

    for val in (0, 1):
        t = np.full(40, val, dtype=np.int64)
        with pytest.raises(ValueError):
            learner_cls().fit(X, t, y)


def test_invalid_hyperparams_and_inputs_raise_value_error() -> None:
    """Reject bad n_folds, propensity_clip, mismatched shapes, and NaN/Inf inputs."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(40, 4))
    t = np.array([0, 1] * 20, dtype=np.int64)
    y = rng.integers(0, 2, size=40).astype(np.float64)

    for cls in (XLearner, DRLearner):
        for bad_folds in (0, 1, -2):
            with pytest.raises(ValueError):
                cls(n_folds=bad_folds)
        for bad_clip in (-0.1, 0.0, 0.5, 0.8, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                cls(propensity_clip=bad_clip)
        with pytest.raises(ValueError):
            cls(n_folds=5).fit(X[:6], np.array([0, 0, 1, 1, 1, 1]), y[:6])

    # Mismatched shapes
    with pytest.raises(ValueError):
        SLearner().fit(X, t[:-1], y)
    with pytest.raises(ValueError):
        TLearner().fit(X, t, y[:-1])
    with pytest.raises(ValueError):
        ConversionPropensityBaseline().fit(X, y[:-1])
    with pytest.raises(ValueError):
        DRLearner(n_folds=2).fit(X, t, y, known_propensity=np.full(10, 0.5))

    # Non-binary treatment and boundary propensity
    t_bad = t.copy()
    t_bad[0] = 2
    with pytest.raises(ValueError):
        SLearner().fit(X, t_bad, y)
    with pytest.raises(ValueError):
        DRLearner(n_folds=2).fit(X, t, y, known_propensity=np.zeros(40))
    with pytest.raises(ValueError):
        DRLearner(n_folds=2).fit(X, t, y, known_propensity=np.ones(40))

    # NaN / Inf checks
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        SLearner().fit(X_nan, t, y)
    with pytest.raises(ValueError):
        ConversionPropensityBaseline().fit(X_nan, y)

    y_inf = y.copy()
    y_inf[3] = np.inf
    with pytest.raises(ValueError):
        DRLearner(n_folds=2).fit(X, t, y_inf)

    with pytest.raises(ValueError):
        pehe(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        ate_bias(np.array([1.0, 2.0]), np.array([1.0]))

    # Wrong feature dimension on predict()
    fitted = SLearner(seed=42, lgbm_params={"n_estimators": 10, "n_jobs": 1}).fit(X, t, y)
    with pytest.raises(ValueError):
        fitted.predict(X[:, :3])


def test_conversion_baseline_ranks_sure_things_higher_than_dr() -> None:
    """ConversionPropensityBaseline must concentrate top-20% picks on higher-mu0 Sure Things."""
    X_tr, t_tr, y_tr, X_te, mu0_te, _ = _split_synthetic(n_samples=6000, seed=42)
    fast_lgbm = {"n_estimators": 100, "learning_rate": 0.05, "n_jobs": 2}

    conv_scores = (
        ConversionPropensityBaseline(seed=42, lgbm_params=fast_lgbm)
        .fit(X_tr, y_tr)
        .predict(X_te)
    )
    dr_scores = (
        DRLearner(n_folds=3, seed=42, lgbm_params=fast_lgbm)
        .fit(X_tr, t_tr, y_tr)
        .predict(X_te)
    )

    k_top = int(round(0.20 * X_te.shape[0]))
    conv_top = np.argpartition(conv_scores, -k_top)[-k_top:]
    dr_top = np.argpartition(dr_scores, -k_top)[-k_top:]

    conv_mean_mu0 = float(np.mean(mu0_te[conv_top]))
    dr_mean_mu0 = float(np.mean(mu0_te[dr_top]))
    assert conv_mean_mu0 > dr_mean_mu0, (
        f"Expected ConversionPropensity top-20% mean mu0 ({conv_mean_mu0:.4f}) "
        f"> DRLearner top-20% mean mu0 ({dr_mean_mu0:.4f})"
    )
