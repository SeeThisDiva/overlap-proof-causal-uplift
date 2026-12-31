"""Determinism, runner helper, and generated-report integrity tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.causal.budget_sim import simulate_campaign_policy
from src.causal.config import resolve_path
from src.causal.dgp import (
    generate_synthetic_bandit_data,
    generate_synthetic_uplift_data,
)
from src.causal.metrics import bootstrap_uplift_metrics
from src.causal.ope import evaluate_all_ope_estimators
from src.causal.run_all import assert_no_nan_or_inf, parse_phases
from src.causal.uplift import DRLearner, XLearner

SEED = 42
MAX_RAM_LIMIT_GB = 6.0

FAST_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 25,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 10,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_jobs": 1,
    "verbose": -1,
    "force_col_wise": True,
}


def _reject_nonfinite_json_constant(token: str) -> Any:
    """json.loads hook rejecting NaN, Infinity, and -Infinity tokens strictly."""
    raise ValueError(f"Forbidden non-finite JSON constant: {token!r}")


def _load_json_strict(path: Path) -> Any:
    """Parse JSON while rejecting NaN/Infinity tokens at parse time."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject_nonfinite_json_constant)


def _assert_dicts_identical(left: Any, right: Any, path: str = "root") -> None:
    """Recursively assert exact equality across nested dicts, lists, scalars, and arrays."""
    assert type(left) is type(right), f"Type mismatch at {path}: {type(left)} vs {type(right)}"
    if isinstance(left, dict):
        assert set(left.keys()) == set(right.keys()), f"Key mismatch at {path}"
        for key in left:
            _assert_dicts_identical(left[key], right[key], path=f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f"Length mismatch at {path}"
        for idx, (a, b) in enumerate(zip(left, right, strict=True)):
            _assert_dicts_identical(a, b, path=f"{path}[{idx}]")
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right), f"Array mismatch at {path}"
    elif isinstance(left, (float, np.floating)):
        assert math.isfinite(float(left)) and math.isfinite(float(right)), (
            f"Non-finite float at {path}: {left!r}, {right!r}"
        )
        assert float(left) == float(right), f"Float mismatch at {path}: {left!r} vs {right!r}"
    else:
        assert left == right, f"Value mismatch at {path}: {left!r} vs {right!r}"


def test_synthetic_uplift_dgp_bit_identical_with_same_seed() -> None:
    ds1 = generate_synthetic_uplift_data(
        n_samples=600, n_features=8, confounding_strength=1.0, p_min=0.10, seed=SEED
    )
    ds2 = generate_synthetic_uplift_data(
        n_samples=600, n_features=8, confounding_strength=1.0, p_min=0.10, seed=SEED
    )

    for field in ("X", "t", "y", "y0", "y1", "mu0", "mu1", "tau", "propensity", "segment"):
        assert np.array_equal(getattr(ds1, field), getattr(ds2, field)), (
            f"Field {field!r} differed across identical seeds"
        )
    _assert_dicts_identical(ds1.metadata, ds2.metadata, path="uplift.metadata")


def test_synthetic_bandit_dgp_bit_identical_with_same_seed() -> None:
    bd1 = generate_synthetic_bandit_data(
        n_rounds=600, n_actions=4, n_features=8, p_min=0.05, seed=SEED
    )
    bd2 = generate_synthetic_bandit_data(
        n_rounds=600, n_actions=4, n_features=8, p_min=0.05, seed=SEED
    )

    for field in (
        "X",
        "action",
        "reward",
        "pscore",
        "action_dist_behavior",
        "action_dist_eval",
        "q_true",
        "position",
    ):
        assert np.array_equal(getattr(bd1, field), getattr(bd2, field)), (
            f"Field {field!r} differed across identical seeds"
        )
    assert bd1.true_eval_value == bd2.true_eval_value
    _assert_dicts_identical(bd1.metadata, bd2.metadata, path="bandit.metadata")


def test_dr_and_x_learners_identical_predictions_with_same_seed() -> None:
    ds = generate_synthetic_uplift_data(
        n_samples=800, n_features=8, confounding_strength=1.0, p_min=0.10, seed=SEED
    )
    X_tr, t_tr, y_tr = ds.X[:600], ds.t[:600], ds.y[:600]
    X_te = ds.X[600:]

    dr1 = DRLearner(n_folds=3, propensity_clip=0.01, seed=SEED, lgbm_params=FAST_LGBM_PARAMS)
    dr2 = DRLearner(n_folds=3, propensity_clip=0.01, seed=SEED, lgbm_params=FAST_LGBM_PARAMS)
    pred_dr1 = dr1.fit(X_tr, t_tr, y_tr).predict(X_te)
    pred_dr2 = dr2.fit(X_tr, t_tr, y_tr).predict(X_te)
    assert np.all(np.isfinite(pred_dr1))
    assert np.array_equal(pred_dr1, pred_dr2)

    xl1 = XLearner(n_folds=3, propensity_clip=0.01, seed=SEED, lgbm_params=FAST_LGBM_PARAMS)
    xl2 = XLearner(n_folds=3, propensity_clip=0.01, seed=SEED, lgbm_params=FAST_LGBM_PARAMS)
    pred_xl1 = xl1.fit(X_tr, t_tr, y_tr).predict(X_te)
    pred_xl2 = xl2.fit(X_tr, t_tr, y_tr).predict(X_te)
    assert np.all(np.isfinite(pred_xl1))
    assert np.array_equal(pred_xl1, pred_xl2)


def test_bootstrap_uplift_metrics_identical_with_same_seed() -> None:
    ds = generate_synthetic_uplift_data(
        n_samples=800, n_features=8, confounding_strength=0.0, p_min=0.10, seed=SEED
    )
    rng = np.random.default_rng(SEED)
    noisy_score = ds.tau + rng.normal(0.0, 0.05, size=ds.tau.shape)

    res1 = bootstrap_uplift_metrics(
        y=ds.y,
        t=ds.t,
        uplift_score=noisy_score,
        k_values=(0.10, 0.20, 0.30),
        n_bootstrap=40,
        alpha=0.05,
        seed=SEED,
    )
    res2 = bootstrap_uplift_metrics(
        y=ds.y,
        t=ds.t,
        uplift_score=noisy_score,
        k_values=(0.10, 0.20, 0.30),
        n_bootstrap=40,
        alpha=0.05,
        seed=SEED,
    )
    assert_no_nan_or_inf(res1, path="bootstrap_uplift_metrics")
    _assert_dicts_identical(res1, res2, path="bootstrap_uplift_metrics")


def test_evaluate_all_ope_estimators_identical_with_same_seed() -> None:
    bd = generate_synthetic_bandit_data(
        n_rounds=600, n_actions=4, n_features=8, p_min=0.05, seed=SEED
    )
    res1 = evaluate_all_ope_estimators(
        reward=bd.reward,
        action=bd.action,
        pscore=bd.pscore,
        action_dist=bd.action_dist_eval,
        q_hat=bd.q_true,
        position=bd.position,
        clip_thresholds=(5.0, 10.0, 20.0),
        n_bootstrap=40,
        alpha=0.05,
        seed=SEED,
    )
    res2 = evaluate_all_ope_estimators(
        reward=bd.reward,
        action=bd.action,
        pscore=bd.pscore,
        action_dist=bd.action_dist_eval,
        q_hat=bd.q_true,
        position=bd.position,
        clip_thresholds=(5.0, 10.0, 20.0),
        n_bootstrap=40,
        alpha=0.05,
        seed=SEED,
    )

    assert set(res1.keys()) == set(res2.keys())
    for key in sorted(res1.keys()):
        d1 = res1[key].to_dict(include_round_rewards=False)
        d2 = res2[key].to_dict(include_round_rewards=False)
        assert_no_nan_or_inf(d1, path=f"ope.{key}")
        _assert_dicts_identical(d1, d2, path=f"ope.{key}")
        assert np.array_equal(res1[key].round_rewards, res2[key].round_rewards)


def test_simulate_campaign_policy_identical_with_same_seed() -> None:
    ds = generate_synthetic_uplift_data(
        n_samples=1000, n_features=8, confounding_strength=0.0, p_min=0.10, seed=SEED
    )
    rng = np.random.default_rng(SEED)
    scores = ds.tau + rng.normal(0.0, 0.03, size=ds.tau.shape)

    sim1 = simulate_campaign_policy(
        scores=scores,
        y=ds.y,
        t=ds.t,
        total_budget_usd=4_500.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        mu0_true=ds.mu0,
        tau_true=ds.tau,
        n_bootstrap=40,
        alpha=0.05,
        seed=SEED,
    )
    sim2 = simulate_campaign_policy(
        scores=scores,
        y=ds.y,
        t=ds.t,
        total_budget_usd=4_500.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        mu0_true=ds.mu0,
        tau_true=ds.tau,
        n_bootstrap=40,
        alpha=0.05,
        seed=SEED,
    )
    assert_no_nan_or_inf(sim1, path="simulate_campaign_policy")
    _assert_dicts_identical(sim1, sim2, path="simulate_campaign_policy")


def test_run_all_helpers() -> None:
    assert parse_phases("1,2,3") == [1, 2, 3]
    assert parse_phases("3, 1, 3, 7") == [3, 1, 7]
    with pytest.raises(ValueError):
        parse_phases("")
    with pytest.raises(ValueError):
        parse_phases("0,1")
    with pytest.raises(ValueError):
        parse_phases("1,8")
    with pytest.raises(ValueError):
        parse_phases("abc")

    assert_no_nan_or_inf({"ok": [1, 2.5, None, True, "hi"], "arr": np.array([0.0, 1.0])})
    with pytest.raises(ValueError):
        assert_no_nan_or_inf({"bad": float("nan")})
    with pytest.raises(ValueError):
        assert_no_nan_or_inf({"nested": [{"bad": float("inf")}]})
    with pytest.raises(ValueError):
        assert_no_nan_or_inf({"arr": np.array([1.0, float("-inf")])})


@pytest.mark.parametrize("phase", [1, 2, 3, 4, 5, 6, 7])
def test_phase_report_has_no_nan_or_inf(phase: int) -> None:
    report_path = resolve_path(f"reports/metrics_phase_{phase}.json")
    if not report_path.exists():
        pytest.skip(f"{report_path.name} not yet generated")
    data = _load_json_strict(report_path)
    assert_no_nan_or_inf(data, path=report_path.name)


def test_summary_all_report_integrity_and_memory_limit() -> None:
    summary_path = resolve_path("reports/summary_all.json")
    if not summary_path.exists():
        pytest.skip("summary_all.json not yet generated")
    data = _load_json_strict(summary_path)
    assert_no_nan_or_inf(data, path="summary_all.json")

    assert "peak_rss_gb" in data, "summary_all.json missing top-level peak_rss_gb"
    peak_rss_gb = float(data["peak_rss_gb"])
    assert peak_rss_gb <= MAX_RAM_LIMIT_GB, (
        f"summary_all.json peak_rss_gb={peak_rss_gb:.4f} exceeded {MAX_RAM_LIMIT_GB:.2f} GB"
    )
    if "max_ram_gb" in data:
        assert peak_rss_gb <= float(data["max_ram_gb"])

    for phase_rec in data.get("phases", []):
        mem = phase_rec.get("memory", {})
        if "peak_rss_gb" in mem:
            assert float(mem["peak_rss_gb"]) <= MAX_RAM_LIMIT_GB, (
                f"Phase {phase_rec.get('phase')} peak_rss_gb={mem['peak_rss_gb']} "
                f"exceeded {MAX_RAM_LIMIT_GB:.2f} GB"
            )
