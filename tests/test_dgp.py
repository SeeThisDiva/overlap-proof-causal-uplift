"""Unit tests for Phase 1 synthetic uplift and contextual bandit DGPs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.causal import dgp
from src.causal.dgp import (
    SEGMENT_NAMES,
    SyntheticBanditDataset,
    SyntheticUpliftDataset,
    generate_synthetic_bandit_data,
    generate_synthetic_uplift_data,
    run_phase_1,
)


class TestSyntheticUpliftDGP:
    """Tests for generate_synthetic_uplift_data."""

    @pytest.mark.parametrize("p_min", [0.20, 0.10, 0.05, 0.01, 0.005])
    def test_propensity_strictly_within_bounds(self, p_min: float) -> None:
        ds = generate_synthetic_uplift_data(
            n_samples=5000,
            confounding_strength=3.0,
            p_min=p_min,
            seed=42,
        )
        assert isinstance(ds, SyntheticUpliftDataset)
        assert np.all(np.isfinite(ds.propensity))
        assert np.all(ds.propensity >= p_min)
        assert np.all(ds.propensity <= 1.0 - p_min)

    def test_rct_when_confounding_is_zero(self) -> None:
        ds = generate_synthetic_uplift_data(
            n_samples=10000,
            confounding_strength=0.0,
            p_min=0.10,
            seed=42,
        )
        assert np.all(ds.propensity == 0.5)
        assert abs(float(np.mean(ds.t)) - 0.5) < 0.03

    def test_empirical_ate_converges_to_mean_tau(self) -> None:
        ds = generate_synthetic_uplift_data(
            n_samples=50000,
            confounding_strength=0.0,
            p_min=0.10,
            seed=42,
        )
        true_ate = float(np.mean(ds.tau))
        po_ate = float(np.mean(ds.y1 - ds.y0))
        assert abs(po_ate - true_ate) < 0.01

        treated = ds.t == 1
        control = ~treated
        dim_ate = float(np.mean(ds.y[treated]) - np.mean(ds.y[control]))
        se = math.sqrt(
            float(np.var(ds.y[treated])) / int(np.sum(treated))
            + float(np.var(ds.y[control])) / int(np.sum(control))
        )
        assert abs(dim_ate - true_ate) < 4.0 * se
        assert true_ate > 0.0

    def test_exact_tau_and_factual_identities(self) -> None:
        ds = generate_synthetic_uplift_data(
            n_samples=5000,
            binary_outcome=True,
            seed=42,
        )
        assert np.allclose(ds.tau, ds.mu1 - ds.mu0, atol=1e-12, rtol=0.0)
        assert np.array_equal(ds.y, np.where(ds.t == 1, ds.y1, ds.y0))
        assert set(np.unique(ds.t)).issubset({0, 1})
        assert set(np.unique(ds.y)).issubset({0.0, 1.0})
        assert set(np.unique(ds.y0)).issubset({0.0, 1.0})
        assert set(np.unique(ds.y1)).issubset({0.0, 1.0})
        assert float(np.min(ds.mu0)) >= 0.02
        assert float(np.max(ds.mu0)) <= 0.85
        assert float(np.min(ds.mu1)) >= 0.001
        assert float(np.max(ds.mu1)) <= 0.999

    def test_all_four_segments_populated_and_semantically_separated(self) -> None:
        ds = generate_synthetic_uplift_data(
            n_samples=50000,
            confounding_strength=1.0,
            p_min=0.10,
            seed=42,
        )
        unique_segs = set(np.unique(ds.segment))
        assert unique_segs == set(SEGMENT_NAMES)

        for seg in SEGMENT_NAMES:
            share = float(np.mean(ds.segment == seg))
            assert share > 0.05, f"Segment {seg!r} share too small: {share:.4f}"

        sure = ds.segment == "sure_thing"
        pers = ds.segment == "persuadable"
        lost = ds.segment == "lost_cause"
        dog = ds.segment == "sleeping_dog"

        assert float(np.mean(ds.mu0[sure])) > 0.55
        assert float(np.mean(np.abs(ds.tau[sure]))) < 0.025

        assert float(np.mean(ds.tau[pers])) > 0.15
        assert 0.10 < float(np.mean(ds.mu0[pers])) < 0.35

        assert float(np.mean(ds.tau[dog])) < -0.05
        assert 0.30 < float(np.mean(ds.mu0[dog])) < 0.60

        assert float(np.mean(ds.mu0[lost])) < 0.12
        assert float(np.mean(np.abs(ds.tau[lost]))) < 0.025

        # Uplift ranking must dramatically outperform conversion-propensity ranking at top 13.3%.
        k = int(len(ds.tau) * (1_000_000 / 150) / 50_000)
        top_prop = np.argsort(-ds.mu0)[:k]
        top_uplift = np.argsort(-ds.tau)[:k]
        assert float(np.mean(ds.tau[top_uplift])) > float(np.mean(ds.tau[top_prop])) + 0.15

    def test_positive_confounding_targets_higher_baseline(self) -> None:
        ds = generate_synthetic_uplift_data(
            n_samples=10000,
            confounding_strength=1.5,
            p_min=0.05,
            seed=42,
        )
        corr = float(np.corrcoef(ds.propensity, ds.mu0)[0, 1])
        assert corr > 0.3

    def test_seed_determinism(self) -> None:
        ds1 = generate_synthetic_uplift_data(n_samples=500, n_features=6, seed=123)
        ds2 = generate_synthetic_uplift_data(n_samples=500, n_features=6, seed=123)
        ds3 = generate_synthetic_uplift_data(n_samples=500, n_features=6, seed=456)

        for field in ("X", "t", "y", "y0", "y1", "mu0", "mu1", "tau", "propensity", "segment"):
            assert np.array_equal(getattr(ds1, field), getattr(ds2, field))
        assert not np.array_equal(ds1.X, ds3.X)

    def test_continuous_outcome_mode(self) -> None:
        ds_clean = generate_synthetic_uplift_data(
            n_samples=1000,
            noise_std=0.0,
            binary_outcome=False,
            seed=42,
        )
        assert np.allclose(ds_clean.y0, ds_clean.mu0, atol=1e-12)
        assert np.allclose(ds_clean.y1, ds_clean.mu1, atol=1e-12)
        assert np.allclose(ds_clean.tau, ds_clean.mu1 - ds_clean.mu0, atol=1e-12)

        ds_noisy = generate_synthetic_uplift_data(
            n_samples=20000,
            noise_std=0.2,
            binary_outcome=False,
            seed=42,
        )
        assert np.allclose(ds_noisy.tau, ds_noisy.mu1 - ds_noisy.mu0, atol=1e-12)
        assert np.array_equal(ds_noisy.y, np.where(ds_noisy.t == 1, ds_noisy.y1, ds_noisy.y0))
        assert abs(float(np.std(ds_noisy.y0 - ds_noisy.mu0)) - 0.2) < 0.01
        assert abs(float(np.std(ds_noisy.y1 - ds_noisy.mu1)) - 0.2) < 0.01

    def test_minimal_valid_dimensions(self) -> None:
        ds = generate_synthetic_uplift_data(n_samples=100, n_features=4, seed=7)
        assert ds.X.shape == (100, 4)
        assert ds.t.shape == (100,)
        assert ds.segment.shape == (100,)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_samples": 99},
            {"n_samples": True},
            {"n_features": 3},
            {"p_min": 0.0},
            {"p_min": 0.5},
            {"p_min": -0.1},
            {"p_min": True},
            {"confounding_strength": -0.1},
            {"confounding_strength": float("nan")},
            {"confounding_strength": float("inf")},
            {"noise_std": -0.01},
            {"binary_outcome": 1},
            {"seed": -1},
            {"seed": False},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            generate_synthetic_uplift_data(**kwargs)


class TestSyntheticBanditDGP:
    """Tests for generate_synthetic_bandit_data."""

    @pytest.mark.parametrize("p_min", [0.20, 0.10, 0.05, 0.01, 0.005])
    def test_simplex_and_pscore_bounds(self, p_min: float) -> None:
        ds = generate_synthetic_bandit_data(
            n_rounds=3000,
            n_actions=4,
            n_features=10,
            p_min=p_min,
            seed=42,
        )
        assert isinstance(ds, SyntheticBanditDataset)
        assert ds.action_dist_behavior.shape == (3000, 4, 1)
        assert ds.action_dist_eval.shape == (3000, 4, 1)
        assert ds.q_true.shape == (3000, 4, 1)
        assert ds.position.shape == (3000,)
        assert ds.position.dtype == np.int64
        assert np.all(ds.position == 0)

        assert np.allclose(
            np.sum(ds.action_dist_behavior, axis=1), 1.0, atol=1e-12, rtol=0.0
        )
        assert np.allclose(
            np.sum(ds.action_dist_eval, axis=1), 1.0, atol=1e-12, rtol=0.0
        )
        assert float(np.min(ds.action_dist_behavior)) >= p_min
        assert float(np.min(ds.pscore)) >= p_min
        assert float(np.max(ds.pscore)) <= 1.0

        row_idx = np.arange(3000)
        assert np.array_equal(ds.pscore, ds.action_dist_behavior[row_idx, ds.action, 0])
        assert int(np.min(ds.action)) >= 0
        assert int(np.max(ds.action)) < 4

    def test_true_eval_value_matches_analytic_expectation(self) -> None:
        ds = generate_synthetic_bandit_data(
            n_rounds=5000,
            n_actions=4,
            n_features=8,
            p_min=0.05,
            behavior_temp=2.5,
            eval_temp=4.0,
            seed=42,
        )
        analytic_eval = float(
            np.mean(np.sum(ds.action_dist_eval[:, :, 0] * ds.q_true[:, :, 0], axis=1))
        )
        assert math.isclose(ds.true_eval_value, analytic_eval, abs_tol=1e-12)
        assert float(np.min(ds.q_true)) > 0.05
        assert float(np.max(ds.q_true)) < 0.85

        # Misaligned logging policy must underperform evaluation policy.
        analytic_behavior = float(
            np.mean(
                np.sum(ds.action_dist_behavior[:, :, 0] * ds.q_true[:, :, 0], axis=1)
            )
        )
        assert ds.true_eval_value > analytic_behavior

    def test_uniform_behavior_at_zero_temperature(self) -> None:
        ds = generate_synthetic_bandit_data(
            n_rounds=500,
            n_actions=5,
            n_features=3,
            p_min=0.05,
            behavior_temp=0.0,
            eval_temp=0.0,
            seed=42,
        )
        assert np.allclose(ds.action_dist_behavior, 0.2, atol=1e-12)
        assert np.allclose(ds.action_dist_eval, 0.2, atol=1e-12)

    def test_continuous_reward_and_seed_determinism(self) -> None:
        ds1 = generate_synthetic_bandit_data(
            n_rounds=1000, binary_reward=False, seed=99
        )
        ds2 = generate_synthetic_bandit_data(
            n_rounds=1000, binary_reward=False, seed=99
        )
        ds3 = generate_synthetic_bandit_data(
            n_rounds=1000, binary_reward=False, seed=100
        )
        for field in (
            "X",
            "action",
            "reward",
            "pscore",
            "action_dist_behavior",
            "action_dist_eval",
            "q_true",
        ):
            assert np.array_equal(getattr(ds1, field), getattr(ds2, field))
        assert not np.array_equal(ds1.reward, ds3.reward)
        # Continuous rewards are not restricted to {0, 1}.
        assert len(np.unique(ds1.reward)) > 10

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_rounds": 49},
            {"n_rounds": True},
            {"n_actions": 1},
            {"n_features": 1},
            {"p_min": 0.0},
            {"p_min": 0.25},  # equals 1 / n_actions for default n_actions=4
            {"p_min": 0.30},
            {"behavior_temp": -1.0},
            {"behavior_temp": float("inf")},
            {"eval_temp": -0.5},
            {"eval_temp": float("nan")},
            {"binary_reward": "yes"},
            {"seed": -5},
        ],
    )
    def test_invalid_bandit_inputs_raise_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            generate_synthetic_bandit_data(**kwargs)


class TestRunPhase1:
    """Tests for run_phase_1 runner and JSON artifact schema."""

    def test_run_phase_1_schema_and_artifact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out_file = tmp_path / "reports" / "metrics_phase_1.json"
        monkeypatch.setattr(dgp, "resolve_path", lambda _rel: out_file)

        cfg = {
            "seed": 42,
            "synthetic_dgp": {"n_samples": 1000, "n_features": 12},
            "campaign_budget_usd": {
                "total_budget_usd": 2_000,
                "coupon_cost_usd": 15,
                "incremental_margin_usd": 180,
            },
            "profiling": {"max_ram_gb": 6.0},
        }
        summary = run_phase_1(config=cfg)

        assert out_file.exists()
        disk = json.loads(out_file.read_text(encoding="utf-8"))
        assert disk == summary
        assert summary["phase"] == 1
        assert summary["seed"] == 42

        assert set(summary.keys()) == {
            "phase",
            "seed",
            "uplift",
            "bandit",
            "dgp_oracle_budget_check",
            "profiling",
        }
        assert set(summary["uplift"]["segments"].keys()) == set(SEGMENT_NAMES)
        assert summary["uplift"]["propensity_min"] >= 0.10
        assert summary["uplift"]["propensity_max"] <= 0.90
        assert summary["bandit"]["pscore_min"] >= 0.10
        assert summary["bandit"]["kish_ess"] > 0.0
        assert (
            summary["dgp_oracle_budget_check"]["uplift_rank_net_profit_usd"]
            > summary["dgp_oracle_budget_check"]["propensity_rank_net_profit_usd"]
        )
        assert "peak_rss_mb" in summary["profiling"]
        assert "elapsed_s" in summary["profiling"]
