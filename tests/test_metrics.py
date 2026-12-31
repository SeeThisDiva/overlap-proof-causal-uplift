"""Unit tests for Phase 3 uplift evaluation harness (src/causal/metrics.py)."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import src.causal.metrics as metrics_mod
from src.causal.metrics import (
    _bootstrap_multinomial_binary,
    _bootstrap_presorted_bincount,
    _sort_and_block_starts,
    auuc_score,
    bootstrap_uplift_metrics,
    qini_auc_score,
    qini_curve,
    run_phase_3,
    uplift_at_k,
    uplift_by_decile,
    uplift_curve,
)


def _make_binary_synthetic(
    n: int = 4000,
    p_treat: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean randomized binary-outcome dataset with known true tau."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n)
    tau = 0.25 * np.tanh(x)
    p0 = 1.0 / (1.0 + np.exp(-(0.2 * x - 0.5)))
    p1 = np.clip(p0 + tau, 1e-4, 1.0 - 1e-4)
    t = rng.binomial(1, p_treat, size=n).astype(np.int64)
    p_y = np.where(t == 1, p1, p0)
    y = rng.binomial(1, p_y).astype(np.float64)
    return y, t, tau


def _naive_row_bootstrap(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 123,
) -> dict[str, dict[str, float]]:
    """Naive row-index bootstrap reference for exact distribution verification."""
    rng = np.random.default_rng(seed)
    n = y.size
    q_list, qu_list, a_list, an_list, u20_list = [], [], [], [], []
    while len(q_list) < n_bootstrap:
        idx = rng.integers(0, n, size=n)
        yb, tb, sb = y[idx], t[idx], score[idx]
        if tb.sum() < 1 or (n - tb.sum()) < 1:
            continue
        q_list.append(qini_auc_score(yb, tb, sb, normalize=True))
        qu_list.append(qini_auc_score(yb, tb, sb, normalize=False))
        a_list.append(auuc_score(yb, tb, sb, normalize=False))
        an_list.append(auuc_score(yb, tb, sb, normalize=True))
        u20_list.append(uplift_at_k(yb, tb, sb, k=0.20))

    out: dict[str, dict[str, float]] = {}
    for name, vals in [
        ("qini_coeff", q_list),
        ("qini_unnorm", qu_list),
        ("auuc", a_list),
        ("auuc_norm", an_list),
        ("uplift@20", u20_list),
    ]:
        arr = np.asarray(vals, dtype=np.float64)
        lo, hi = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        out[name] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
            "ci_low": float(lo),
            "ci_high": float(hi),
        }
    return out


class TestRankingAndCurves:
    def test_oracle_gt_noisy_gt_random_gt_negated(self) -> None:
        rng = np.random.default_rng(42 + 100)
        y, t, tau = _make_binary_synthetic(n=6000, p_treat=0.5, seed=42)
        noisy = tau + rng.normal(0.0, 0.12, size=tau.size)
        rand_score = rng.normal(0.0, 1.0, size=tau.size)
        neg_tau = -tau

        q_oracle = qini_auc_score(y, t, tau, normalize=True)
        q_noisy = qini_auc_score(y, t, noisy, normalize=True)
        q_rand = qini_auc_score(y, t, rand_score, normalize=True)
        q_neg = qini_auc_score(y, t, neg_tau, normalize=True)
        assert q_oracle > q_noisy > q_rand > q_neg
        assert abs(q_rand) < 0.08
        assert q_neg < 0.0

        a_oracle = auuc_score(y, t, tau, normalize=False)
        a_noisy = auuc_score(y, t, noisy, normalize=False)
        a_rand = auuc_score(y, t, rand_score, normalize=False)
        a_neg = auuc_score(y, t, neg_tau, normalize=False)
        assert a_oracle > a_noisy > a_rand > a_neg
        assert a_neg < 0.0

        an_oracle = auuc_score(y, t, tau, normalize=True)
        an_rand = auuc_score(y, t, rand_score, normalize=True)
        an_neg = auuc_score(y, t, neg_tau, normalize=True)
        assert 0.0 < an_oracle <= 1.0
        assert an_oracle > an_rand > an_neg
        assert an_neg < 0.0

        u_oracle = uplift_at_k(y, t, tau, k=0.20)
        u_noisy = uplift_at_k(y, t, noisy, k=0.20)
        u_rand = uplift_at_k(y, t, rand_score, k=0.20)
        u_neg = uplift_at_k(y, t, neg_tau, k=0.20)
        assert u_oracle > u_noisy > u_rand > u_neg
        assert u_neg < 0.0

    def test_perfect_qini_score_equals_one(self) -> None:
        y, t, _ = _make_binary_synthetic(n=1000, p_treat=0.5, seed=7)
        perfect = np.where(t == 1, y, -y) + 0.0
        assert math.isclose(qini_auc_score(y, t, perfect, normalize=True), 1.0, abs_tol=1e-12)

    def test_constant_predictor_exact_zero_and_exact_ate(self) -> None:
        y, t, _ = _make_binary_synthetic(n=2000, p_treat=0.4, seed=11)
        const_score = np.full(y.size, 0.37, dtype=np.float64)
        overall_ate = float(np.mean(y[t == 1]) - np.mean(y[t == 0]))

        assert qini_auc_score(y, t, const_score, normalize=True) == 0.0
        assert qini_auc_score(y, t, const_score, normalize=False) == 0.0
        assert auuc_score(y, t, const_score, normalize=False) == 0.0
        assert auuc_score(y, t, const_score, normalize=True) == 0.0

        rng = np.random.default_rng(99)
        for k in (0.05, 0.20, 0.50, 1.0):
            assert uplift_at_k(y, t, const_score, k=k) == overall_ate
            perm = rng.permutation(y.size)
            assert uplift_at_k(y[perm], t[perm], const_score[perm], k=k) == overall_ate

    def test_permutation_and_tie_invariance(self) -> None:
        rng = np.random.default_rng(19)
        y, t, _ = _make_binary_synthetic(n=1500, p_treat=0.5, seed=19)
        # Heavy discrete ties spanning k=0.10, 0.20, 0.30 cutoffs
        tied_score = rng.choice([-1.0, 0.0, 0.5, 0.5, 0.5, 1.0], size=y.size)

        xq_ref, yq_ref, yr_ref = qini_curve(y, t, tied_score)
        xu_ref, yu_ref, yur_ref = uplift_curve(y, t, tied_score)
        q_norm_ref = qini_auc_score(y, t, tied_score, normalize=True)
        q_raw_ref = qini_auc_score(y, t, tied_score, normalize=False)
        auuc_ref = auuc_score(y, t, tied_score, normalize=False)
        auuc_n_ref = auuc_score(y, t, tied_score, normalize=True)
        u20_ref = uplift_at_k(y, t, tied_score, k=0.20)

        for _ in range(5):
            perm = rng.permutation(y.size)
            xq, yq, yr = qini_curve(y[perm], t[perm], tied_score[perm])
            xu, yu, yur = uplift_curve(y[perm], t[perm], tied_score[perm])
            np.testing.assert_allclose(xq, xq_ref, atol=0.0)
            np.testing.assert_allclose(yq, yq_ref, atol=1e-12)
            np.testing.assert_allclose(yr, yr_ref, atol=1e-12)
            np.testing.assert_allclose(xu, xu_ref, atol=0.0)
            np.testing.assert_allclose(yu, yu_ref, atol=1e-12)
            np.testing.assert_allclose(yur, yur_ref, atol=1e-12)
            assert math.isclose(qini_auc_score(y[perm], t[perm], tied_score[perm], True), q_norm_ref, abs_tol=1e-12)
            assert math.isclose(qini_auc_score(y[perm], t[perm], tied_score[perm], False), q_raw_ref, abs_tol=1e-12)
            assert math.isclose(auuc_score(y[perm], t[perm], tied_score[perm], False), auuc_ref, abs_tol=1e-12)
            assert math.isclose(auuc_score(y[perm], t[perm], tied_score[perm], True), auuc_n_ref, abs_tol=1e-12)
            assert math.isclose(uplift_at_k(y[perm], t[perm], tied_score[perm], 0.20), u20_ref, abs_tol=1e-12)

    def test_qini_curve_zero_control_prefix_no_warning(self) -> None:
        y = np.array([1, 1, 1, 0, 0, 1, 0, 0], dtype=np.float64)
        t = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
        score = np.array([10, 9, 8, 7, 6, 5, 4, 3], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x_pop, y_qini, y_rand = qini_curve(y, t, score)
        assert not caught
        assert np.all(np.isfinite(x_pop))
        assert np.all(np.isfinite(y_qini))
        assert np.all(np.isfinite(y_rand))
        assert x_pop[0] == 0.0 and y_qini[0] == 0.0
        assert y_qini[3] == 3.0
        assert math.isclose(y_qini[-1], y_rand[-1], abs_tol=1e-12)

    def test_uplift_at_k_nan_when_single_arm_selected(self) -> None:
        y = np.array([1, 0, 1, 0, 1, 0], dtype=np.float64)
        t = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
        score = np.array([6, 5, 4, 3, 2, 1], dtype=np.float64)
        assert math.isnan(uplift_at_k(y, t, score, k=0.50))
        assert math.isfinite(uplift_at_k(y, t, score, k=1.0))

    def test_imbalanced_treatment_criteo_like_random_near_zero(self) -> None:
        rng = np.random.default_rng(42 + 100)
        y, t, tau = _make_binary_synthetic(n=10000, p_treat=0.85, seed=42)
        rand_score = rng.normal(0.0, 1.0, size=y.size)
        q_rand = qini_auc_score(y, t, rand_score, normalize=True)
        q_oracle = qini_auc_score(y, t, tau, normalize=True)
        assert abs(q_rand) < 0.08
        assert q_oracle > q_rand

        table = uplift_by_decile(y, t, tau, n_bins=10)
        assert len(table) == 10
        assert sum(row["n_total"] for row in table) == y.size
        assert [row["decile"] for row in table] == list(range(1, 11))
        means = [row["mean_score"] for row in table]
        assert all(means[i] >= means[i + 1] for i in range(9))

    def test_decile_empty_arm_reports_none(self) -> None:
        y = np.array([1, 1, 0, 0, 1, 0], dtype=np.float64)
        t = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
        score = np.array([6, 5, 4, 3, 2, 1], dtype=np.float64)
        rows = uplift_by_decile(y, t, score, n_bins=2)
        assert rows[0]["n_control"] == 0
        assert rows[0]["conv_rate_control"] is None
        assert rows[0]["empirical_uplift"] is None
        assert rows[1]["n_treated"] == 0
        assert rows[1]["conv_rate_treated"] is None
        assert rows[1]["empirical_uplift"] is None

    def test_continuous_outcome_supported_everywhere(self) -> None:
        rng = np.random.default_rng(123)
        n = 3000
        x = rng.normal(0.0, 1.0, size=n)
        tau = 15.0 * np.tanh(x)
        mu0 = -2.0 + 4.0 * x
        t = rng.binomial(1, 0.5, size=n).astype(np.int64)
        y = mu0 + t * tau + rng.normal(0.0, 3.0, size=n)

        q_oracle = qini_auc_score(y, t, tau, normalize=True)
        q_rand = qini_auc_score(y, t, rng.normal(size=n), normalize=True)
        q_neg = qini_auc_score(y, t, -tau, normalize=True)
        assert q_oracle > q_rand > q_neg
        assert q_neg < 0.0

        a_oracle = auuc_score(y, t, tau, normalize=False)
        a_neg = auuc_score(y, t, -tau, normalize=False)
        assert a_oracle > 0.0 > a_neg
        assert uplift_at_k(y, t, tau, k=0.20) > uplift_at_k(y, t, -tau, k=0.20)

        const = np.zeros(n)
        assert qini_auc_score(y, t, const, normalize=True) == 0.0
        assert auuc_score(y, t, const, normalize=False) == 0.0

        boot = bootstrap_uplift_metrics(y, t, tau, k_values=(0.10, 0.20), n_bootstrap=40, seed=42)
        assert boot["qini_coeff"]["ci_low"] < boot["qini_coeff"]["ci_high"]
        assert boot["uplift@20"]["ci_low"] < boot["uplift@20"]["ci_high"]
        assert len(uplift_by_decile(y, t, tau, n_bins=5)) == 5


class TestBootstrapConsistency:
    def test_multinomial_and_bincount_match_naive_row_bootstrap(self) -> None:
        y, t, tau = _make_binary_synthetic(n=2000, p_treat=0.5, seed=42)
        # Quantized scores give moderate block count B so multinomial path runs
        score = np.round(tau, 3)

        # 1. Exact replicate-by-replicate identity: naive row resampling vs pre-sorted bincount
        naive_exact = _naive_row_bootstrap(y, t, score, n_bootstrap=200, alpha=0.05, seed=101)
        order, starts = _sort_and_block_starts(score)
        qc_b, qu_b, au_b, aun_b, uk_b = _bootstrap_presorted_bincount(
            y, t, order, starts, (0.20,), 200, np.random.default_rng(101)
        )
        for key, arr_b in [
            ("qini_coeff", qc_b),
            ("qini_unnorm", qu_b),
            ("auuc", au_b),
            ("auuc_norm", aun_b),
            ("uplift@20", uk_b[:, 0]),
        ]:
            ref = naive_exact[key]
            lo_b, hi_b = np.percentile(arr_b, [2.5, 97.5])
            assert math.isclose(float(np.mean(arr_b)), ref["mean"], abs_tol=1e-12)
            assert math.isclose(float(np.std(arr_b, ddof=1)), ref["std"], abs_tol=1e-12)
            assert math.isclose(float(lo_b), ref["ci_low"], abs_tol=1e-12)
            assert math.isclose(float(hi_b), ref["ci_high"], abs_tol=1e-12)

        # 2. Distributional agreement: exact multinomial group-count draw vs naive row resampling
        n_boot = 400
        naive = _naive_row_bootstrap(y, t, score, n_bootstrap=n_boot, alpha=0.05, seed=111)
        fast = bootstrap_uplift_metrics(
            y, t, score, k_values=(0.10, 0.20, 0.30), n_bootstrap=n_boot, alpha=0.05, seed=202
        )
        assert {
            "qini_coeff",
            "qini_unnorm",
            "auuc",
            "auuc_norm",
            "uplift@10",
            "uplift@20",
            "uplift@30",
        }.issubset(fast.keys())
        assert fast["n_bootstrap"] == n_boot
        assert fast["alpha"] == 0.05
        assert fast["n_samples"] == 2000

        qc_m, qu_m, au_m, aun_m, uk_m = _bootstrap_multinomial_binary(
            y, t, order, starts, (0.20,), n_boot, np.random.default_rng(404)
        )

        # Independent-sample Monte Carlo tolerances: SE(diff of means) = sqrt(2)*std/sqrt(B),
        # SE(diff of 2.5%/97.5% normal quantiles) ~= 2.67 * sqrt(2)*std/sqrt(B).
        for key, arr_m in [
            ("qini_coeff", qc_m),
            ("qini_unnorm", qu_m),
            ("auuc", au_m),
            ("auuc_norm", aun_m),
            ("uplift@20", uk_m[:, 0]),
        ]:
            ref = naive[key]
            se_mean_diff = max(math.sqrt(2.0) * ref["std"] / math.sqrt(float(n_boot)), 1e-6)
            se_ci_diff = 2.67 * se_mean_diff
            assert abs(fast[key]["mean"] - ref["mean"]) < 4.5 * se_mean_diff
            assert abs(float(np.mean(arr_m)) - ref["mean"]) < 4.5 * se_mean_diff
            assert math.isclose(fast[key]["std"], ref["std"], rel_tol=0.25, abs_tol=1e-4)
            assert fast[key]["ci_low"] <= fast[key]["point"] <= fast[key]["ci_high"]
            assert abs(fast[key]["ci_low"] - ref["ci_low"]) < 4.5 * se_ci_diff
            assert abs(fast[key]["ci_high"] - ref["ci_high"]) < 4.5 * se_ci_diff

    def test_bootstrap_deterministic_seed(self) -> None:
        y, t, tau = _make_binary_synthetic(n=800, p_treat=0.5, seed=5)
        r1 = bootstrap_uplift_metrics(y, t, tau, n_bootstrap=30, seed=42)
        r2 = bootstrap_uplift_metrics(y, t, tau, n_bootstrap=30, seed=42)
        assert r1 == r2

    def test_bootstrap_constant_outcome_no_div_zero(self) -> None:
        y = np.zeros(100, dtype=np.float64)
        t = np.array([1] * 50 + [0] * 50, dtype=np.int64)
        score = np.linspace(0.0, 1.0, 100)
        res = bootstrap_uplift_metrics(y, t, score, n_bootstrap=30, seed=42)
        assert res["qini_coeff"]["point"] == 0.0
        assert res["qini_coeff"]["ci_low"] == 0.0
        assert res["qini_coeff"]["ci_high"] == 0.0
        assert res["auuc"]["point"] == 0.0
        assert res["auuc_norm"]["point"] == 0.0


class TestInputValidation:
    def test_invalid_arrays_raise_value_error(self) -> None:
        y = np.array([0.0, 1.0, 0.0, 1.0])
        t = np.array([0, 1, 0, 1])
        s = np.array([0.1, 0.4, 0.2, 0.9])

        # NaN and Inf
        with pytest.raises(ValueError):
            qini_auc_score(np.array([0.0, np.nan, 0.0, 1.0]), t, s)
        with pytest.raises(ValueError):
            qini_auc_score(y, t, np.array([0.1, np.inf, 0.2, 0.9]))
        with pytest.raises(ValueError):
            auuc_score(np.array([0.0, -np.inf, 0.0, 1.0]), t, s)

        # Mismatched lengths
        with pytest.raises(ValueError):
            qini_curve(y[:-1], t, s)
        with pytest.raises(ValueError):
            uplift_at_k(y, t, s[:-1], k=0.5)

        # Non-binary treatment and single arm
        with pytest.raises(ValueError):
            qini_auc_score(y, np.array([0, 2, 0, 1]), s)
        with pytest.raises(ValueError):
            qini_auc_score(y, np.ones(4, dtype=np.int64), s)
        with pytest.raises(ValueError):
            uplift_curve(y, np.zeros(4, dtype=np.int64), s)

        # Empty / length-1 / 2D
        with pytest.raises(ValueError):
            qini_curve(np.array([]), np.array([]), np.array([]))
        with pytest.raises(ValueError):
            qini_curve(np.array([1.0]), np.array([1]), np.array([0.5]))
        with pytest.raises(ValueError):
            auuc_score(y.reshape(2, 2), t, s)

    def test_invalid_hyperparams_raise_value_error(self) -> None:
        y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
        t = np.array([0, 1, 0, 1, 1, 0])
        s = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])

        for bad_k in (-0.1, 0.0, 1.01, float("nan"), True):
            with pytest.raises(ValueError):
                uplift_at_k(y, t, s, k=bad_k)

        for bad_b in (0, 10, 19, True):
            with pytest.raises(ValueError):
                bootstrap_uplift_metrics(y, t, s, n_bootstrap=bad_b)

        for bad_alpha in (0.0, -0.05, 1.0, 1.5, float("nan"), False):
            with pytest.raises(ValueError):
                bootstrap_uplift_metrics(y, t, s, alpha=bad_alpha)

        with pytest.raises(ValueError):
            bootstrap_uplift_metrics(y, t, s, k_values=())
        with pytest.raises(ValueError):
            bootstrap_uplift_metrics(y, t, s, k_values=(0.20, 0.201))

        for bad_bins in (1, 0, 7, True):
            with pytest.raises(ValueError):
                uplift_by_decile(y, t, s, n_bins=bad_bins)

    def test_run_phase_3_missing_preds_raises_file_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(metrics_mod, "resolve_path", lambda p: tmp_path / str(p))
        cfg = {
            "seed": 42,
            "uplift": {"bootstrap_resamples": 20, "ci_alpha": 0.05},
            "profiling": {"max_ram_gb": 6.0},
        }
        with pytest.raises(FileNotFoundError):
            run_phase_3(config=cfg)
