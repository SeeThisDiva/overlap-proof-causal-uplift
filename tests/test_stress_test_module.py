"""Unit tests for Phase 5 propensity overlap & OPE variance stress test."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.causal.stress_test import (
    _bootstrap_rmse_ci,
    plot_overlap_stress_test,
    run_overlap_stress_test,
)

REQUIRED_METRIC_FIELDS: tuple[str, ...] = (
    "mean_estimate",
    "true_value",
    "bias",
    "abs_bias",
    "bias_sq",
    "variance",
    "std",
    "rmse",
    "rmse_ci_low",
    "rmse_ci_high",
    "mean_ess",
    "mean_ess_pct",
    "min_ess_pct",
    "mean_max_weight",
    "max_max_weight",
)


@pytest.fixture(scope="module")
def stress_results() -> dict[str, Any]:
    """Run a compact overlap stress test once for the module test suite."""
    return run_overlap_stress_test(
        p_min_grid=(0.20, 0.05, 0.005),
        n_trials=6,
        n_rounds=800,
        n_actions=4,
        n_features=10,
        clip_thresholds=(5.0, 10.0, 20.0, 50.0),
        dr_clip_threshold=20.0,
        reward_model_type="ridge",
        n_folds=3,
        n_rmse_bootstrap=100,
        seed=42,
    )


def test_output_schema_and_estimators(stress_results: dict[str, Any]) -> None:
    expected_estimators = [
        "dm",
        "ips",
        "snips",
        "clipped_ips_5",
        "clipped_ips_10",
        "clipped_ips_20",
        "clipped_ips_50",
        "dr",
        "sndr",
        "clipped_dr_20",
    ]
    assert stress_results["estimators"] == expected_estimators
    assert stress_results["config"]["p_min_grid"] == [0.20, 0.05, 0.005]
    assert len(stress_results["by_p_min"]) == 3

    for entry in stress_results["by_p_min"]:
        assert set(entry["estimators"].keys()) == set(expected_estimators)
        for est_name, metrics in entry["estimators"].items():
            for field in REQUIRED_METRIC_FIELDS:
                assert field in metrics, f"Missing {field} for {est_name} at p_min={entry['p_min']}"
            assert metrics["rmse_ci_low"] <= metrics["rmse_ci_high"]
            assert metrics["rmse"] >= 0.0
            assert metrics["variance"] >= 0.0
            assert math.isclose(metrics["bias_sq"], metrics["bias"] ** 2, rel_tol=1e-9, abs_tol=1e-12)
            assert math.isfinite(metrics["rmse"])

    exp = stress_results["ips_explosion_threshold"]
    for key in (
        "baseline_p_min",
        "baseline_ips_rmse",
        "rmse_2x_cutoff",
        "ess_pct_cutoff",
        "rmse_2x_p_min",
        "ess_below_25_p_min",
        "explosion_p_min",
        "reason",
    ):
        assert key in exp
    assert exp["baseline_p_min"] == pytest.approx(0.20)
    assert isinstance(exp["reason"], str) and len(exp["reason"]) > 0


def test_ips_ess_monotonic_decline(stress_results: dict[str, Any]) -> None:
    ess_pcts = [
        float(entry["estimators"]["ips"]["mean_ess_pct"])
        for entry in stress_results["by_p_min"]
    ]
    assert ess_pcts[0] > ess_pcts[1] > ess_pcts[2], f"Expected strictly declining ESS%, got {ess_pcts}"


def test_ips_variance_explodes_at_severe_overlap(stress_results: dict[str, Any]) -> None:
    by_p = {entry["p_min"]: entry["estimators"]["ips"] for entry in stress_results["by_p_min"]}
    assert by_p[0.005]["variance"] > by_p[0.20]["variance"]
    assert by_p[0.005]["mean_max_weight"] > by_p[0.20]["mean_max_weight"]


def test_bootstrap_rmse_ci_properties() -> None:
    zero_lo, zero_hi = _bootstrap_rmse_ci(np.full(10, 0.5), 0.5, n_bootstrap=50, seed=42)
    assert zero_lo == pytest.approx(0.0)
    assert zero_hi == pytest.approx(0.0)

    estimates = np.array([0.1, 0.4, 0.25, 0.8, 0.55, 0.35])
    lo_a, hi_a = _bootstrap_rmse_ci(estimates, 0.5, n_bootstrap=200, seed=42)
    lo_b, hi_b = _bootstrap_rmse_ci(estimates, 0.5, n_bootstrap=200, seed=42)
    point_rmse = float(np.sqrt(np.mean((estimates - 0.5) ** 2)))
    assert lo_a == pytest.approx(lo_b)
    assert hi_a == pytest.approx(hi_b)
    assert 0.0 <= lo_a <= point_rmse <= hi_a

    with pytest.raises(ValueError):
        _bootstrap_rmse_ci([], 0.5)
    with pytest.raises(ValueError):
        _bootstrap_rmse_ci(estimates, 0.5, n_bootstrap=0)
    with pytest.raises(ValueError):
        _bootstrap_rmse_ci(estimates, 0.5, alpha=1.0)


def test_plot_overlap_stress_test_creates_png(
    stress_results: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "phase5_test.png"
    returned = plot_overlap_stress_test(stress_results, out_file)
    assert returned == out_file
    assert out_file.exists()
    data = out_file.read_bytes()
    assert len(data) > 1000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"p_min_grid": ()},
        {"p_min_grid": (0.25,), "n_actions": 4},
        {"p_min_grid": (0.30, 0.10), "n_actions": 4},
        {"p_min_grid": (0.0, 0.10), "n_actions": 4},
        {"p_min_grid": (-0.05, 0.10), "n_actions": 4},
        {"p_min_grid": (0.20, 0.05), "n_trials": 1},
        {"p_min_grid": (0.20, 0.05), "n_rounds": 49},
        {"p_min_grid": (0.20, 0.05), "clip_thresholds": ()},
        {"p_min_grid": (0.20, 0.05), "dr_clip_threshold": 0.0},
    ],
)
def test_invalid_inputs_raise_value_error(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        run_overlap_stress_test(**kwargs)
