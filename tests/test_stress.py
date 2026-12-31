"""Adversarial edge-case fuzzing suite covering all public functions in src/causal/.

Designed to expose crashes, silent wrong outputs, missing input validation,
overflow/underflow, warning leaks, and numerical inconsistencies.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from src.causal import benchmarks, budget_sim, config, dgp, metrics, ope, stress_test, uplift, utils

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_minimal_config_dict() -> dict[str, Any]:
    return {
        "seed": 42,
        "datasets": {"criteo_raw_path": "a", "criteo_processed_path": "b", "criteo_sample_rows": 100, "obd_dir": "c"},
        "synthetic_dgp": {"n_samples": 100, "n_features": 4},
        "uplift": {"n_folds_crossfit": 2, "bootstrap_resamples": 20, "ci_alpha": 0.05},
        "ope": {"clip_thresholds": [5.0], "obp_atol": 1e-6},
        "campaign_budget_usd": {
            "total_budget_usd": 100_000.0,
            "coupon_cost_usd": 15.0,
            "incremental_margin_usd": 180.0,
        },
        "profiling": {"max_ram_gb": 6.0},
    }


def _write_yaml(path: Path, payload: str) -> Path:
    path.write_text(payload, encoding="utf-8")
    return path


def _make_bandit_arrays(n: int = 10, k: int = 3, length: int = 1, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ad = rng.uniform(0.1, 1.0, size=(n, k, length))
    ad = ad / ad.sum(axis=1, keepdims=True)
    action = rng.integers(0, k, size=n)
    pos = rng.integers(0, length, size=n)
    pscore = np.full(n, 1.0 / k, dtype=np.float64)
    reward = rng.integers(0, 2, size=n).astype(np.float64)
    q_hat = rng.uniform(0.05, 0.95, size=(n, k, length))
    return {
        "action_dist": ad,
        "action": action,
        "position": pos,
        "pscore": pscore,
        "reward": reward,
        "q_hat": q_hat,
    }


def _criteo_csv_header(extra: tuple[str, ...] = ()) -> str:
    cols = [f"f{i}" for i in range(12)] + ["treatment", "conversion"] + list(extra)
    return ",".join(cols) + "\n"


def _criteo_csv_rows(rows: list[tuple[int, int]]) -> str:
    lines = []
    for idx, (t, c) in enumerate(rows):
        feats = [f"{0.1 * (idx + j):.3f}" for j in range(12)]
        lines.append(",".join(feats + [str(t), str(c)]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. config.py & utils.py
# ---------------------------------------------------------------------------


class TestConfigAndUtilsStress:
    def test_load_config_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            config.load_config(tmp_path / "does_not_exist.yaml")

    def test_load_config_non_dict_yaml(self, tmp_path: Path) -> None:
        p = _write_yaml(tmp_path / "list.yaml", "- 1\n- 2\n")
        with pytest.raises(ValueError):
            config.load_config(p)

    def test_load_config_missing_section(self, tmp_path: Path) -> None:
        p = _write_yaml(tmp_path / "bad.yaml", "seed: 42\n")
        with pytest.raises(ValueError):
            config.load_config(p)

    @pytest.mark.parametrize("bad_seed", [True, False, 1.5, "42", None])
    def test_load_config_rejects_bad_seed(self, tmp_path: Path, bad_seed: Any) -> None:
        cfg = _make_minimal_config_dict()
        cfg["seed"] = bad_seed
        p = tmp_path / "cfg.yaml"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            config.load_config(p)

    @pytest.mark.parametrize("bad_ram", [0, -1, True, False, float("nan"), float("inf"), float("-inf"), "6"])
    def test_load_config_rejects_bad_max_ram(self, tmp_path: Path, bad_ram: Any) -> None:
        import yaml

        cfg = _make_minimal_config_dict()
        cfg["profiling"]["max_ram_gb"] = bad_ram
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            config.load_config(p)

    @pytest.mark.parametrize(
        "field,bad_val",
        [
            ("coupon_cost_usd", 0),
            ("coupon_cost_usd", -10),
            ("coupon_cost_usd", float("nan")),
            ("coupon_cost_usd", float("inf")),
            ("coupon_cost_usd", True),
            ("total_budget_usd", -1),
            ("total_budget_usd", float("nan")),
            ("total_budget_usd", float("inf")),
            ("total_budget_usd", True),
            ("incremental_margin_usd", -1),
            ("incremental_margin_usd", float("nan")),
            ("incremental_margin_usd", float("inf")),
            ("incremental_margin_usd", True),
        ],
    )
    def test_load_config_rejects_bad_budget_fields(
        self, tmp_path: Path, field: str, bad_val: Any
    ) -> None:
        import yaml

        cfg = _make_minimal_config_dict()
        cfg["campaign_budget_usd"][field] = bad_val
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            config.load_config(p)

    def test_resolve_path_absolute_and_relative(self, tmp_path: Path) -> None:
        abs_p = (tmp_path / "x.txt").resolve()
        assert config.resolve_path(abs_p) == abs_p
        assert config.resolve_path("sub/y.txt", base=tmp_path) == (tmp_path / "sub" / "y.txt").resolve()
        assert (config.resolve_project_root() / "configs" / "config.yaml").exists()

    @pytest.mark.parametrize("bad_seed", [True, False, 3.14, "42", None])
    def test_set_global_seed_rejects_non_int(self, bad_seed: Any) -> None:
        with pytest.raises(ValueError):
            utils.set_global_seed(bad_seed)

    @pytest.mark.parametrize(
        "amount,signed,decimals,expected",
        [
            (0, False, 0, "$0"),
            (0, True, 0, "$0"),
            (-0.0, False, 0, "$0"),
            (-0.0, True, 0, "$0"),
            (-0.001, False, 0, "$0"),
            (-1, False, 0, "-$1"),
            (-999, False, 0, "-$999"),
            (-1000, False, 0, "-$1,000"),
            (-125000, False, 0, "-$125,000"),
            (-125000, True, 0, "-$125,000"),
            (-10000000, False, 0, "-$10,000,000"),
            (125000, True, 0, "+$125,000"),
            (125000, False, 0, "$125,000"),
            (-125000.5, False, 2, "-$125,000.50"),
            (125000.5, True, 2, "+$125,000.50"),
        ],
    )
    def test_format_usd_exact(self, amount: float, signed: bool, decimals: int, expected: str) -> None:
        out = utils.format_usd(amount, signed=signed, decimals=decimals)
        assert out == expected
        assert "$-" not in out
        if amount < 0 and round(float(amount), decimals) < 0:
            assert out.startswith("-$")

    @pytest.mark.parametrize(
        "amount,signed,decimals,expected",
        [
            (0, False, 1, "$0"),
            (0, True, 1, "$0"),
            (-0.0, False, 1, "$0"),
            (-0.4, False, 1, "$0"),
            (-500, False, 1, "-$500"),
            (999.9, True, 1, "+$1.0K"),
            (-1000, False, 1, "-$1.0K"),
            (-125000, False, 1, "-$125.0K"),
            (125000, True, 1, "+$125.0K"),
            (-10000000, False, 1, "-$10.0M"),
            (1250000, True, 2, "+$1.25M"),
        ],
    )
    def test_format_usd_compact_exact(
        self, amount: float, signed: bool, decimals: int, expected: str
    ) -> None:
        out = utils.format_usd_compact(amount, signed=signed, decimals=decimals)
        assert out == expected
        assert "$-" not in out

    @pytest.mark.parametrize("bad_amount", [float("nan"), float("inf"), float("-inf")])
    def test_format_usd_rejects_nonfinite(self, bad_amount: float) -> None:
        with pytest.raises(ValueError):
            utils.format_usd(bad_amount)
        with pytest.raises(ValueError):
            utils.format_usd_compact(bad_amount)

    @pytest.mark.parametrize("bad_decimals", [-1, -10])
    def test_format_usd_rejects_negative_decimals(self, bad_decimals: int) -> None:
        with pytest.raises(ValueError):
            utils.format_usd(100, decimals=bad_decimals)
        with pytest.raises(ValueError):
            utils.format_usd_compact(100, decimals=bad_decimals)

    def test_format_usd_rejects_bool_amount_and_bool_decimals(self) -> None:
        with pytest.raises((ValueError, TypeError)):
            utils.format_usd(True)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            utils.format_usd_compact(True)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            utils.format_usd(100, decimals=True)  # type: ignore[arg-type]

    def test_format_usd_large_finite_amount(self) -> None:
        out = utils.format_usd(1e20)
        assert out.startswith("$")
        assert math.isfinite(1e20)

    @pytest.mark.parametrize(
        "max_ram_gb,poll_interval_s",
        [
            (0.0, 0.05),
            (-1.0, 0.05),
            (6.0, 0.0),
            (6.0, -0.01),
            (float("nan"), 0.05),
            (float("inf"), 0.05),
            (6.0, float("nan")),
            (6.0, float("inf")),
            (True, 0.05),
            (6.0, True),
        ],
    )
    def test_peak_memory_tracker_rejects_invalid_args(
        self, max_ram_gb: Any, poll_interval_s: Any
    ) -> None:
        with pytest.raises(ValueError):
            utils.PeakMemoryTracker(max_ram_gb=max_ram_gb, poll_interval_s=poll_interval_s)

    def test_peak_memory_tracker_raises_memory_error_on_tiny_limit(self) -> None:
        with utils.PeakMemoryTracker(max_ram_gb=1e-6, poll_interval_s=0.01) as tracker:
            _ = np.zeros(1000, dtype=np.float64)
        with pytest.raises(MemoryError):
            tracker.assert_within_limit()
        summary = tracker.summary_dict()
        assert all(math.isfinite(v) for v in summary.values())

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"a": float("nan")},
            {"a": float("inf")},
            {"a": float("-inf")},
            {"a": np.nan},
            {"a": np.inf},
            {"nested": [1.0, np.array([1.0, float("nan")])]},
        ],
    )
    def test_save_json_rejects_nan_and_inf(self, tmp_path: Path, bad_payload: dict[str, Any]) -> None:
        out = tmp_path / "bad.json"
        with pytest.raises(ValueError):
            utils.save_json(bad_payload, out, allow_nan=False)
        assert not out.exists()

    def test_save_json_dataclass_and_numpy_roundtrip(self, tmp_path: Path) -> None:
        @dataclasses.dataclass
        class Sample:
            i: np.int64
            f: np.float64
            b: np.bool_
            arr: np.ndarray
            p: Path

        out = tmp_path / "ok.json"
        utils.save_json(
            Sample(np.int64(7), np.float64(1.5), np.bool_(True), np.array([1, 2]), out),
            out,
            allow_nan=False,
        )
        loaded = utils.load_json(out)
        assert loaded["i"] == 7 and loaded["b"] is True and loaded["arr"] == [1, 2]

    @pytest.mark.parametrize(
        "bad",
        [None, 1.0, "abc", np.array([[1.0, 2.0]]), [], ["a", "b"], [object()], [np.nan], [np.inf], [-np.inf]],
    )
    def test_validate_1d_finite_rejects_bad_inputs(self, bad: Any) -> None:
        with pytest.raises(ValueError):
            utils.validate_1d_finite(bad, "x", allow_empty=False)

    def test_validate_1d_finite_allow_empty_and_bool_check(self) -> None:
        empty = utils.validate_1d_finite([], "x", allow_empty=True)
        assert empty.size == 0
        # Check whether bool array is silently coerced to float64 numeric
        with pytest.raises(ValueError):
            utils.validate_1d_finite(np.array([True, False]), "x")

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            1.0,
            np.array([1.0, 2.0]),
            np.empty((0, 2)),
            np.empty((2, 0)),
            np.array([["a", "b"]]),
            np.array([[1.0, np.nan]]),
            np.array([[1.0, np.inf]]),
            np.array([[1.0, -np.inf]]),
            np.array([[object()]]),
        ],
    )
    def test_validate_2d_finite_rejects_bad_inputs(self, bad: Any) -> None:
        with pytest.raises(ValueError):
            utils.validate_2d_finite(bad, "X")

    def test_validate_2d_finite_rejects_bool(self) -> None:
        with pytest.raises(ValueError):
            utils.validate_2d_finite(np.array([[True, False]]), "X")

    @pytest.mark.parametrize(
        "bad",
        [None, 1, [], [[0, 1]], ["0", "1"], [np.nan], [np.inf], [0.5], [2], [-1], [0, 1, 2]],
    )
    def test_validate_binary_1d_rejects_bad_inputs(self, bad: Any) -> None:
        with pytest.raises(ValueError):
            utils.validate_binary_1d(bad, "t")

    def test_validate_binary_1d_rejects_bool(self) -> None:
        with pytest.raises(ValueError):
            utils.validate_binary_1d(np.array([True, False]), "t")

    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.1, np.nan, np.inf, -np.inf])
    def test_validate_prob_1d_strict_open(self, bad: float) -> None:
        with pytest.raises(ValueError):
            utils.validate_prob_1d([0.5, bad], "p", strict_open=True)

    def test_validate_prob_1d_closed_bounds_and_rejects_out_of_range(self) -> None:
        p = utils.validate_prob_1d([0.0, 0.5, 1.0], "p", strict_open=False)
        assert p.tolist() == [0.0, 0.5, 1.0]
        with pytest.raises(ValueError):
            utils.validate_prob_1d([-1e-9, 0.5], "p", strict_open=False)
        with pytest.raises(ValueError):
            utils.validate_prob_1d([0.5, 1.0 + 1e-9], "p", strict_open=False)


# ---------------------------------------------------------------------------
# 2. dgp.py
# ---------------------------------------------------------------------------


class TestDGPStress:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_samples": True},
            {"n_samples": False},
            {"n_features": True},
            {"confounding_strength": True},
            {"p_min": True},
            {"noise_std": True},
            {"seed": True},
            {"binary_outcome": 1},
            {"p_min": 0.0},
            {"p_min": 0.5},
            {"p_min": -0.05},
            {"p_min": float("nan")},
            {"confounding_strength": -0.1},
            {"confounding_strength": float("inf")},
            {"noise_std": -1.0},
            {"n_samples": 99},
            {"n_features": 3},
        ],
    )
    def test_generate_uplift_data_rejects_invalid_args(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            dgp.generate_synthetic_uplift_data(**kwargs)

    def test_generate_uplift_data_extreme_overlap_stays_bounded_no_warnings(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds = dgp.generate_synthetic_uplift_data(
                n_samples=2000,
                n_features=6,
                confounding_strength=20.0,
                p_min=1e-4,
                noise_std=0.0,
                binary_outcome=True,
                seed=42,
            )
        assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
        assert np.all(np.isfinite(ds.X))
        assert np.all(np.isfinite(ds.propensity))
        assert np.all(np.isfinite(ds.mu0))
        assert np.all(np.isfinite(ds.mu1))
        assert np.all(np.isfinite(ds.tau))
        assert float(ds.propensity.min()) >= 1e-4
        assert float(ds.propensity.max()) <= 1.0 - 1e-4

    def test_generate_uplift_data_continuous_with_noise(self) -> None:
        ds = dgp.generate_synthetic_uplift_data(
            n_samples=200,
            n_features=4,
            confounding_strength=0.0,
            p_min=0.1,
            noise_std=2.0,
            binary_outcome=False,
            seed=7,
        )
        assert np.all(ds.propensity == 0.5)
        assert np.all(np.isfinite(ds.y))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_rounds": True},
            {"n_actions": True},
            {"n_features": True},
            {"p_min": True},
            {"behavior_temp": True},
            {"eval_temp": True},
            {"seed": True},
            {"binary_reward": 1},
            {"p_min": 0.0},
            {"n_actions": 4, "p_min": 0.25},
            {"n_actions": 3, "p_min": 1.0 / 3.0},
            {"behavior_temp": -0.5},
            {"eval_temp": -0.5},
            {"behavior_temp": float("nan")},
            {"eval_temp": float("inf")},
            {"n_rounds": 49},
            {"n_actions": 1},
            {"n_features": 1},
        ],
    )
    def test_generate_bandit_data_rejects_invalid_args(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            dgp.generate_synthetic_bandit_data(**kwargs)

    def test_generate_bandit_data_extreme_pmin_and_temp(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds = dgp.generate_synthetic_bandit_data(
                n_rounds=1000,
                n_actions=4,
                n_features=6,
                p_min=1e-4,
                behavior_temp=100.0,
                eval_temp=100.0,
                binary_reward=True,
                seed=42,
            )
        assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
        pi0 = ds.action_dist_behavior[:, :, 0]
        pie = ds.action_dist_eval[:, :, 0]
        assert np.all(np.isfinite(pi0)) and np.all(np.isfinite(pie))
        assert np.all(pi0 >= 1e-4 - 1e-15)
        assert float(pi0.min()) >= 1e-4
        assert np.allclose(pi0.sum(axis=1), 1.0, atol=1e-12)
        assert np.allclose(pie.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(np.isfinite(ds.pscore))
        assert float(ds.pscore.min()) >= 1e-4
        assert float(ds.pscore.max()) <= 1.0


# ---------------------------------------------------------------------------
# 3. uplift.py
# ---------------------------------------------------------------------------


class TestUpliftStress:
    def test_unfitted_predict_raises_runtime_error(self) -> None:
        X = np.zeros((5, 3))
        for model in (
            uplift.ConversionPropensityBaseline(),
            uplift.SLearner(),
            uplift.TLearner(),
            uplift.XLearner(),
            uplift.DRLearner(),
        ):
            with pytest.raises(RuntimeError):
                model.predict(X)

    @pytest.mark.parametrize(
        "cls",
        [uplift.SLearner, uplift.TLearner, uplift.XLearner, uplift.DRLearner],
    )
    def test_empty_and_single_row_and_single_arm_rejected(self, cls: type) -> None:
        X_empty = np.empty((0, 3))
        with pytest.raises(ValueError):
            cls().fit(X_empty, np.empty(0), np.empty(0))

        with pytest.raises(ValueError):
            cls().fit(np.zeros((1, 3)), np.array([1]), np.array([1.0]))

        # Single arm (all treated or all control)
        X10 = np.random.default_rng(0).normal(size=(10, 3))
        y10 = np.array([0, 1] * 5, dtype=np.float64)
        with pytest.raises(ValueError):
            cls().fit(X10, np.ones(10, dtype=np.int64), y10)
        with pytest.raises(ValueError):
            cls().fit(X10, np.zeros(10, dtype=np.int64), y10)

    @pytest.mark.parametrize(
        "cls",
        [uplift.SLearner, uplift.TLearner, uplift.XLearner, uplift.DRLearner],
    )
    def test_nonfinite_inputs_rejected(self, cls: type) -> None:
        rng = np.random.default_rng(1)
        X = rng.normal(size=(20, 3))
        t = np.array([0, 1] * 10, dtype=np.int64)
        y = np.array([0, 1, 0, 1] * 5, dtype=np.float64)

        for bad_val in (np.nan, np.inf, -np.inf):
            X_bad = X.copy()
            X_bad[0, 0] = bad_val
            with pytest.raises(ValueError):
                cls().fit(X_bad, t, y)

            y_bad = y.copy()
            y_bad[0] = bad_val
            with pytest.raises(ValueError):
                cls().fit(X, t, y_bad)

            t_bad = t.astype(np.float64)
            t_bad[0] = bad_val
            with pytest.raises(ValueError):
                cls().fit(X, t_bad, y)

    @pytest.mark.parametrize("bad_kp", [0.0, 1.0, -0.1, 1.1, np.nan, np.inf])
    def test_dr_known_propensity_rejects_bad_values(self, bad_kp: float) -> None:
        rng = np.random.default_rng(2)
        X = rng.normal(size=(20, 3))
        t = np.array([0, 1] * 10, dtype=np.int64)
        y = np.array([0, 1, 0, 1] * 5, dtype=np.float64)
        kp = np.full(20, 0.5)
        kp[0] = bad_kp
        with pytest.raises(ValueError):
            uplift.DRLearner(n_folds=2, lgbm_params={"n_estimators": 5, "min_child_samples": 1}).fit(
                X, t, y, known_propensity=kp
            )

    def test_dr_known_propensity_length_mismatch(self) -> None:
        rng = np.random.default_rng(3)
        X = rng.normal(size=(20, 3))
        t = np.array([0, 1] * 10, dtype=np.int64)
        y = np.array([0, 1, 0, 1] * 5, dtype=np.float64)
        with pytest.raises(ValueError):
            uplift.DRLearner(n_folds=2).fit(X, t, y, known_propensity=np.full(19, 0.5))

    @pytest.mark.parametrize(
        "n_folds,propensity_clip",
        [
            (1, 0.01),
            (0, 0.01),
            (True, 0.01),
            (np.int64(3), 0.01),
            (2, 0.0),
            (2, 0.5),
            (2, -0.01),
            (2, float("nan")),
            (2, float("inf")),
            (2, True),
            (2, np.float32(0.01)),
        ],
    )
    def test_crossfit_hyperparams_validation(self, n_folds: Any, propensity_clip: Any) -> None:
        with pytest.raises(ValueError):
            uplift.XLearner(n_folds=n_folds, propensity_clip=propensity_clip)
        with pytest.raises(ValueError):
            uplift.DRLearner(n_folds=n_folds, propensity_clip=propensity_clip)

    def test_n2_minimal_fit_predict(self) -> None:
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        t = np.array([0, 1], dtype=np.int64)
        y = np.array([0.0, 1.0])
        params = {"n_estimators": 5, "min_child_samples": 1}
        conv = uplift.ConversionPropensityBaseline(lgbm_params=params).fit(X, y)
        s = uplift.SLearner(lgbm_params=params).fit(X, t, y)
        for m in (conv, s):
            pred = m.predict(X)
            assert pred.shape == (2,) and np.all(np.isfinite(pred))
        # T/X/DR require >= 2 samples per treatment arm.
        with pytest.raises(ValueError):
            uplift.TLearner(lgbm_params=params).fit(X, t, y)
        with pytest.raises(ValueError):
            uplift.XLearner(n_folds=2, lgbm_params=params).fit(X, t, y)
        with pytest.raises(ValueError):
            uplift.DRLearner(n_folds=2, lgbm_params=params).fit(X, t, y)
        X4 = np.array([[0.0, 1.0], [0.2, 0.8], [1.0, 0.0], [0.8, 0.2]])
        t4 = np.array([0, 0, 1, 1], dtype=np.int64)
        y4 = np.array([0.0, 1.0, 0.0, 1.0])
        tl = uplift.TLearner(lgbm_params=params).fit(X4, t4, y4)
        pred_t = tl.predict(X4)
        assert pred_t.shape == (4,) and np.all(np.isfinite(pred_t))

    @pytest.mark.parametrize("y_const", [0.0, 1.0])
    def test_constant_X_and_constant_y_all_learners(self, y_const: float) -> None:
        X = np.zeros((40, 4), dtype=np.float64)
        t = np.array([0, 1] * 20, dtype=np.int64)
        y = np.full(40, y_const, dtype=np.float64)
        params = {"n_estimators": 5, "min_child_samples": 1}

        for model in (
            uplift.ConversionPropensityBaseline(lgbm_params=params),
            uplift.SLearner(lgbm_params=params),
            uplift.TLearner(lgbm_params=params),
            uplift.XLearner(n_folds=3, lgbm_params=params),
            uplift.DRLearner(n_folds=3, lgbm_params=params),
        ):
            if isinstance(model, uplift.ConversionPropensityBaseline):
                model.fit(X, y)
            else:
                model.fit(X, t, y)
            preds = model.predict(X[:5])
            assert preds.shape == (5,)
            assert np.all(np.isfinite(preds))

        leaky = uplift.fit_predict_leaky_dr_ablation(X, t, y, X[:5], lgbm_params=params)
        assert leaky.shape == (5,) and np.all(np.isfinite(leaky))

    def test_extreme_rare_class_5_in_200_x_and_dr_default_lgbm(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 6))
        t = np.array([0, 1] * 100, dtype=np.int64)
        y = np.zeros(200, dtype=np.float64)
        # Put 5 positives asymmetrically (4 treated, 1 control -> some folds have 0 control positives!)
        y[[1, 3, 5, 7, 0]] = 1.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xl = uplift.XLearner(n_folds=5, seed=42).fit(X, t, y)
            dr = uplift.DRLearner(n_folds=5, seed=42).fit(X, t, y)
            p_x = xl.predict(X[:20])
            p_dr = dr.predict(X[:20])
        assert np.all(np.isfinite(p_x))
        assert np.all(np.isfinite(p_dr))
        assert np.all(np.isfinite(dr.crossfit_audit_["psi"]))
        assert not caught, f"Warnings on rare class (5/200): {[str(w.message) for w in caught]}"

    def test_extreme_rare_class_1_in_200_x_and_dr(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(200, 5))
        t = np.array([0, 1] * 100, dtype=np.int64)
        y = np.zeros(200, dtype=np.float64)
        y[1] = 1.0  # Single positive in entire dataset!
        params = {"n_estimators": 10, "min_child_samples": 5}
        xl = uplift.XLearner(n_folds=5, seed=42, lgbm_params=params).fit(X, t, y)
        dr = uplift.DRLearner(n_folds=5, seed=42, lgbm_params=params).fit(X, t, y)
        assert np.all(np.isfinite(xl.predict(X[:10])))
        assert np.all(np.isfinite(dr.predict(X[:10])))

    def test_feature_count_mismatch_on_predict(self) -> None:
        rng = np.random.default_rng(9)
        X = rng.normal(size=(30, 4))
        t = np.array([0, 1] * 15, dtype=np.int64)
        y = np.array([0, 1, 0] * 10, dtype=np.float64)
        params = {"n_estimators": 5, "min_child_samples": 1}
        for m in (
            uplift.ConversionPropensityBaseline(lgbm_params=params).fit(X, y),
            uplift.SLearner(lgbm_params=params).fit(X, t, y),
            uplift.TLearner(lgbm_params=params).fit(X, t, y),
            uplift.XLearner(n_folds=2, lgbm_params=params).fit(X, t, y),
            uplift.DRLearner(n_folds=2, lgbm_params=params).fit(X, t, y),
        ):
            with pytest.raises(ValueError):
                m.predict(X[:, :3])

    def test_pehe_and_ate_bias_edge_cases(self) -> None:
        assert uplift.pehe([1.0, -1.0], [1.0, -1.0]) == 0.0
        assert uplift.ate_bias([1.0, 2.0], [2.0, 3.0]) == pytest.approx(1.0)
        for bad_a, bad_b in (
            ([], []),
            ([1.0], [1.0, 2.0]),
            ([np.nan], [1.0]),
            ([1.0], [np.inf]),
            ([[1.0, 2.0]], [[1.0, 2.0]]),
        ):
            with pytest.raises(ValueError):
                uplift.pehe(bad_a, bad_b)
            with pytest.raises(ValueError):
                uplift.ate_bias(bad_a, bad_b)


# ---------------------------------------------------------------------------
# 4. metrics.py
# ---------------------------------------------------------------------------


class TestMetricsStress:
    @pytest.mark.parametrize("y_val", [0.0, 1.0])
    def test_all_zero_and_all_one_y_no_warnings(self, y_val: float) -> None:
        rng = np.random.default_rng(1)
        y = np.full(50, y_val, dtype=np.float64)
        t = np.array([0, 1] * 25, dtype=np.int64)
        score = rng.normal(size=50)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            q = metrics.qini_auc_score(y, t, score, normalize=True)
            qu = metrics.qini_auc_score(y, t, score, normalize=False)
            a = metrics.auuc_score(y, t, score, normalize=False)
            an = metrics.auuc_score(y, t, score, normalize=True)
            uk = metrics.uplift_at_k(y, t, score, k=0.2)
            boot = metrics.bootstrap_uplift_metrics(y, t, score, n_bootstrap=25, seed=42)
        assert not caught, f"Warnings: {[str(w.message) for w in caught]}"
        assert q == 0.0 and qu == 0.0 and a == 0.0 and an == 0.0
        assert uk == 0.0
        assert boot["qini_coeff"]["point"] == 0.0
        assert math.isfinite(boot["auuc"]["ci_low"]) and math.isfinite(boot["auuc"]["ci_high"])

    def test_all_tied_constant_score_exact_zero_and_ate(self) -> None:
        rng = np.random.default_rng(2)
        t = rng.integers(0, 2, size=80)
        y = rng.binomial(1, np.where(t == 1, 0.4, 0.2)).astype(np.float64)
        score = np.full(80, 0.123456)
        ate = float(y[t == 1].mean() - y[t == 0].mean())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert metrics.qini_auc_score(y, t, score, normalize=True) == 0.0
            assert metrics.qini_auc_score(y, t, score, normalize=False) == 0.0
            assert metrics.auuc_score(y, t, score, normalize=False) == 0.0
            assert metrics.auuc_score(y, t, score, normalize=True) == 0.0
            assert metrics.uplift_at_k(y, t, score, k=0.1) == ate
            assert metrics.uplift_at_k(y, t, score, k=1.0) == ate
            assert metrics.uplift_at_k(y, t, score, k=1e-12) == ate
        assert not caught, f"Warnings: {[str(w.message) for w in caught]}"

    def test_single_treated_and_single_control_and_n2(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # n = 2
            y2 = np.array([1.0, 0.0])
            t2 = np.array([1, 0])
            s2 = np.array([0.9, 0.1])
            assert metrics.qini_auc_score(y2, t2, s2, normalize=True) == pytest.approx(1.0)
            assert metrics.auuc_score(y2, t2, s2, normalize=True) == pytest.approx(0.0)
            assert math.isnan(metrics.uplift_at_k(y2, t2, s2, k=1e-12))
            assert metrics.uplift_at_k(y2, t2, s2, k=1.0) == pytest.approx(1.0)
            boot2 = metrics.bootstrap_uplift_metrics(y2, t2, s2, k_values=(0.5, 1.0), n_bootstrap=20, seed=42)
            assert math.isfinite(boot2["qini_coeff"]["point"])

            # n_t = 1
            y_nt1 = np.array([1.0] + [0.0, 1.0] * 10)
            t_nt1 = np.array([1] + [0] * 20)
            s_nt1 = np.linspace(1.0, 0.0, 21)
            assert math.isfinite(metrics.qini_auc_score(y_nt1, t_nt1, s_nt1))
            assert math.isfinite(metrics.auuc_score(y_nt1, t_nt1, s_nt1))
            boot_nt1 = metrics.bootstrap_uplift_metrics(y_nt1, t_nt1, s_nt1, n_bootstrap=25, seed=42)
            assert math.isfinite(boot_nt1["qini_coeff"]["ci_low"])

            # n_c = 1
            y_nc1 = np.array([0.0] + [1.0, 0.0] * 10)
            t_nc1 = np.array([0] + [1] * 20)
            s_nc1 = np.linspace(1.0, 0.0, 21)
            assert math.isfinite(metrics.qini_auc_score(y_nc1, t_nc1, s_nc1))
            assert math.isfinite(metrics.auuc_score(y_nc1, t_nc1, s_nc1))
            boot_nc1 = metrics.bootstrap_uplift_metrics(y_nc1, t_nc1, s_nc1, n_bootstrap=25, seed=42)
            assert math.isfinite(boot_nc1["auuc"]["ci_high"])
        assert not caught, f"Warnings: {[str(w.message) for w in caught]}"

    @pytest.mark.parametrize("bad_k", [0.0, -0.1, 1.0001, float("nan"), float("inf"), True, False, np.float32(0.2)])
    def test_uplift_at_k_rejects_bad_k(self, bad_k: Any) -> None:
        y = np.array([0.0, 1.0, 0.0, 1.0])
        t = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.4])
        with pytest.raises(ValueError):
            metrics.uplift_at_k(y, t, s, k=bad_k)

    def test_metrics_reject_nan_inf_2d_single_arm_n1(self) -> None:
        y_ok = np.array([0.0, 1.0, 0.0, 1.0])
        t_ok = np.array([0, 0, 1, 1])
        s_ok = np.array([0.1, 0.2, 0.3, 0.4])

        bad_cases = [
            (np.array([np.nan, 1.0, 0.0, 1.0]), t_ok, s_ok),
            (np.array([np.inf, 1.0, 0.0, 1.0]), t_ok, s_ok),
            (y_ok, t_ok, np.array([0.1, np.nan, 0.3, 0.4])),
            (y_ok, t_ok, np.array([0.1, -np.inf, 0.3, 0.4])),
            (y_ok.reshape(2, 2), t_ok, s_ok),
            (y_ok, t_ok.reshape(2, 2), s_ok),
            (y_ok, t_ok, s_ok.reshape(2, 2)),
            (np.array([1.0]), np.array([1]), np.array([0.5])),
            (y_ok, np.ones(4, dtype=np.int64), s_ok),
            (y_ok, np.zeros(4, dtype=np.int64), s_ok),
        ]
        for y, t, s in bad_cases:
            with pytest.raises(ValueError):
                metrics.qini_auc_score(y, t, s)
            with pytest.raises(ValueError):
                metrics.auuc_score(y, t, s)
            with pytest.raises(ValueError):
                metrics.uplift_at_k(y, t, s, k=0.5)
            with pytest.raises(ValueError):
                metrics.uplift_by_decile(y, t, s, n_bins=2)

    def test_negative_continuous_y_mixed_and_all_negative(self) -> None:
        rng = np.random.default_rng(3)
        t = rng.integers(0, 2, size=80)
        y_mixed = rng.normal(loc=0.0, scale=10.0, size=80)
        y_all_neg = -np.abs(rng.normal(loc=5.0, scale=2.0, size=80)) - 1.0
        s = rng.normal(size=80)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for y in (y_mixed, y_all_neg):
                p_q = metrics._perfect_qini_score(y, t)
                p_u = metrics._perfect_uplift_score(y, t)
                assert metrics.qini_auc_score(y, t, p_q, normalize=True) == pytest.approx(1.0)
                assert metrics.auuc_score(y, t, p_u, normalize=True) == pytest.approx(1.0)
                assert math.isfinite(metrics.qini_auc_score(y, t, s, normalize=True))
                assert math.isfinite(metrics.auuc_score(y, t, s, normalize=True))
                boot = metrics.bootstrap_uplift_metrics(y, t, s, n_bootstrap=25, seed=42)
                assert math.isfinite(boot["qini_coeff"]["ci_low"])
                assert math.isfinite(boot["auuc_norm"]["ci_high"])
        assert not caught, f"Warnings on negative continuous y: {[str(w.message) for w in caught]}"

    def test_uplift_by_decile_and_bootstrap_arg_validation(self) -> None:
        y = np.array([0.0, 1.0, 0.0, 1.0])
        t = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.4])
        for bad_bins in (1, 5, True, False, 2.0):
            with pytest.raises(ValueError):
                metrics.uplift_by_decile(y, t, s, n_bins=bad_bins)  # type: ignore[arg-type]
        for kwargs in (
            {"n_bootstrap": 19},
            {"n_bootstrap": True},
            {"alpha": 0.0},
            {"alpha": 1.0},
            {"alpha": float("nan")},
            {"alpha": True},
            {"seed": True},
            {"k_values": ()},
            {"k_values": (0.201, 0.202)},
        ):
            with pytest.raises(ValueError):
                metrics.bootstrap_uplift_metrics(y, t, s, **kwargs)


# ---------------------------------------------------------------------------
# 5. ope.py
# ---------------------------------------------------------------------------


class TestOPEStress:
    def test_kish_ess_extreme_weights_no_overflow(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ess_big, pct_big = ope.kish_ess(np.array([1e12, 1.0, 1.0]))
            ess_huge, pct_huge = ope.kish_ess(np.array([1e200, 1e200]))
            ess_tiny, pct_tiny = ope.kish_ess(np.array([1e-300, 1e-300]))
            ess_zero, pct_zero = ope.kish_ess(np.array([0.0, 0.0]))
        assert not caught, f"Warnings in kish_ess: {[str(w.message) for w in caught]}"
        assert math.isfinite(ess_big) and ess_big == pytest.approx(1.0, rel=1e-9)
        assert math.isfinite(pct_big)
        assert math.isfinite(ess_huge) and ess_huge == pytest.approx(2.0)
        assert math.isfinite(pct_huge)
        assert math.isfinite(ess_tiny) and ess_tiny == pytest.approx(2.0)
        assert math.isfinite(pct_tiny)
        assert (ess_zero, pct_zero) == (0.0, 0.0)

        for bad in (np.array([-1.0, 1.0]), np.array([]), np.array([np.nan]), np.array([np.inf])):
            with pytest.raises(ValueError):
                ope.kish_ess(bad)

    def test_importance_weights_extreme_small_pscore_1e_12(self) -> None:
        ad = np.array([[0.5, 0.5], [0.5, 0.5]])
        action = np.array([0, 1])
        pscore = np.array([1e-12, 0.5])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            iw, n_clip = ope.importance_weights(action, pscore, ad)
            ess, ess_pct = ope.kish_ess(iw)
        assert not caught, f"Warnings: {[str(w.message) for w in caught]}"
        assert n_clip == 0
        assert iw[0] == pytest.approx(5e11)
        assert math.isfinite(ess) and math.isfinite(ess_pct)
        assert 1.0 <= ess <= 2.0

        # Subnormal/extreme overflow to inf -> ValueError
        with pytest.raises(ValueError):
            ope.importance_weights(action, np.array([1e-310, 0.5]), ad)

    @pytest.mark.parametrize("bad_pscore", [0.0, 1.0001, -0.1, np.nan, np.inf, -np.inf])
    def test_pscore_bounds_rejected(self, bad_pscore: float) -> None:
        b = _make_bandit_arrays(n=5)
        b["pscore"][0] = bad_pscore
        with pytest.raises(ValueError):
            ope.estimate_ips(b["reward"], b["action"], b["pscore"], b["action_dist"], n_bootstrap=20)

    def test_pscore_equal_to_1_valid(self) -> None:
        b = _make_bandit_arrays(n=5)
        b["pscore"][:] = 1.0
        res = ope.estimate_ips(b["reward"], b["action"], b["pscore"], b["action_dist"], n_bootstrap=20)
        assert math.isfinite(res.value)

    def test_action_dist_and_index_validation(self) -> None:
        b = _make_bandit_arrays(n=5, k=3, length=2)

        # Not summing to 1
        ad_bad_sum = b["action_dist"].copy()
        ad_bad_sum[0, 0, 0] += 0.05
        with pytest.raises(ValueError):
            ope.estimate_dm(ad_bad_sum, b["q_hat"], n_bootstrap=20)

        # Negative entry (even summing to 1)
        ad_neg = np.array([[[-0.1, 0.5], [0.6, 0.5], [0.5, 0.0]]])
        with pytest.raises(ValueError):
            ope.estimate_dm(ad_neg, np.zeros_like(ad_neg), n_bootstrap=20)

        # Out-of-bounds action / position / float / bool
        for bad_act in (
            np.array([-1, 0, 0, 0, 0]),
            np.array([3, 0, 0, 0, 0]),
            np.array([0.5, 1.0, 0.0, 0.0, 0.0]),
            np.array([True, False, True, False, True]),
        ):
            with pytest.raises(ValueError):
                ope.estimate_ips(b["reward"], bad_act, b["pscore"], b["action_dist"], b["position"], n_bootstrap=20)

        for bad_pos in (
            np.array([-1, 0, 0, 0, 0]),
            np.array([2, 0, 0, 0, 0]),
            np.array([0.5, 0.0, 0.0, 0.0, 0.0]),
            np.array([True, False, True, False, True]),
        ):
            with pytest.raises(ValueError):
                ope.estimate_ips(b["reward"], b["action"], b["pscore"], b["action_dist"], bad_pos, n_bootstrap=20)

    def test_reward_bool_rejected(self) -> None:
        b = _make_bandit_arrays(n=5)
        with pytest.raises(ValueError):
            ope.estimate_ips(
                np.array([True, False, True, False, True]),
                b["action"],
                b["pscore"],
                b["action_dist"],
                n_bootstrap=20,
            )

    def test_zero_total_weight_snips_and_sndr_raise_value_error(self) -> None:
        ad = np.array([[0.0, 1.0], [1.0, 0.0]])
        action = np.array([0, 1])  # both actions have pi_e == 0!
        pscore = np.array([0.5, 0.5])
        reward = np.array([1.0, 0.0])
        q_hat = np.array([[0.2, 0.8], [0.7, 0.3]])
        with pytest.raises(ValueError):
            ope.estimate_snips(reward, action, pscore, ad, n_bootstrap=20)
        with pytest.raises(ValueError):
            ope.estimate_sndr(reward, action, pscore, ad, q_hat, n_bootstrap=20)

    @pytest.mark.parametrize("bad_clip", [0.0, -5.0, float("nan"), float("inf"), float("-inf"), True, None])
    def test_clipped_ips_rejects_bad_clip_max(self, bad_clip: Any) -> None:
        b = _make_bandit_arrays(n=5)
        with pytest.raises(ValueError):
            ope.estimate_clipped_ips(
                b["reward"], b["action"], b["pscore"], b["action_dist"], clip_max=bad_clip, n_bootstrap=20
            )

    def test_dr_and_importance_weights_inf_clip_max_behavior(self) -> None:
        b = _make_bandit_arrays(n=5)
        # estimate_dr and importance_weights treat clip_max=np.inf as unclipped
        # (matching estimate_dr's contract and obp's lambda_=np.inf default),
        # whereas estimate_clipped_ips strictly requires a finite positive clip_max.
        res_none = ope.estimate_dr(
            b["reward"], b["action"], b["pscore"], b["action_dist"], b["q_hat"],
            clip_max=None, n_bootstrap=20, seed=42,
        )
        res_inf = ope.estimate_dr(
            b["reward"], b["action"], b["pscore"], b["action_dist"], b["q_hat"],
            clip_max=np.inf, n_bootstrap=20, seed=42,
        )
        assert res_inf.estimator_name == "dr"
        assert res_inf.clip_max is None
        assert res_inf.n_clipped == 0
        assert res_inf.value == pytest.approx(res_none.value)

        iw_none, nc_none = ope.importance_weights(b["action"], b["pscore"], b["action_dist"], clip_max=None)
        iw_inf, nc_inf = ope.importance_weights(b["action"], b["pscore"], b["action_dist"], clip_max=np.inf)
        assert nc_none == 0 and nc_inf == 0
        assert np.array_equal(iw_inf, iw_none)

        with pytest.raises(ValueError):
            ope.estimate_clipped_ips(
                b["reward"], b["action"], b["pscore"], b["action_dist"],
                clip_max=np.inf, n_bootstrap=20,
            )

    @pytest.mark.parametrize("n", [1, 2])
    def test_all_ope_estimators_tiny_n(self, n: int) -> None:
        b = _make_bandit_arrays(n=n, k=3, length=1, seed=n)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            all_res = ope.evaluate_all_ope_estimators(
                reward=b["reward"],
                action=b["action"],
                pscore=b["pscore"],
                action_dist=b["action_dist"],
                q_hat=b["q_hat"],
                position=b["position"],
                clip_thresholds=(2.0, 10.0),
                n_bootstrap=20,
                seed=42,
            )
        assert not caught, f"Warnings for n={n}: {[str(w.message) for w in caught]}"
        for name, res in all_res.items():
            assert math.isfinite(res.value), f"{name} non-finite value"
            assert math.isfinite(res.ci_low) and math.isfinite(res.ci_high)
            assert math.isfinite(res.ess) and math.isfinite(res.max_weight)
            d = res.to_dict(include_round_rewards=True)
            assert len(d["round_rewards"]) == n

    def test_snips_and_sndr_subnormal_weights(self) -> None:
        ad = np.array([[1e-320, 1.0 - 1e-320], [1e-320, 1.0 - 1e-320]])
        action = np.array([0, 0])
        pscore = np.array([1.0, 1.0])
        reward = np.array([1.0, 0.0])
        q_hat = np.array([[0.2, 0.8], [0.2, 0.8]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r_snips = ope.estimate_snips(reward, action, pscore, ad, n_bootstrap=20, seed=42)
            r_sndr = ope.estimate_sndr(reward, action, pscore, ad, q_hat, n_bootstrap=20, seed=42)
        assert not caught, f"Warnings on subnormal weights: {[str(w.message) for w in caught]}"
        assert math.isfinite(r_snips.value) and np.all(np.isfinite(r_snips.round_rewards))
        assert math.isfinite(r_sndr.value) and np.all(np.isfinite(r_sndr.round_rewards))

    @pytest.mark.parametrize("model_type", ["lgbm", "logistic", "ridge"])
    @pytest.mark.parametrize("rew_val", [0.0, 1.0])
    def test_fit_crossfit_reward_model_constant_reward_and_constant_X(
        self, model_type: str, rew_val: float
    ) -> None:
        X = np.zeros((20, 4), dtype=np.float64)
        action = np.array([0, 1, 2, 0] * 5, dtype=np.int64)
        reward = np.full(20, rew_val, dtype=np.float64)
        q_hat = ope.fit_crossfit_reward_model(
            X=X, action=action, reward=reward, n_actions=3, n_folds=4, model_type=model_type, seed=42
        )
        assert q_hat.shape == (20, 3, 1)
        assert np.all(np.isfinite(q_hat))
        assert np.allclose(q_hat, rew_val)

    def test_fit_crossfit_reward_model_rare_single_positive_and_validation(self) -> None:
        rng = np.random.default_rng(5)
        X = rng.normal(size=(20, 4))
        action = rng.integers(0, 3, size=20)
        reward = np.zeros(20)
        reward[0] = 1.0
        for mt in ("lgbm", "logistic", "ridge"):
            q = ope.fit_crossfit_reward_model(X, action, reward, n_actions=3, n_folds=5, model_type=mt, seed=42)
            assert q.shape == (20, 3, 1) and np.all(np.isfinite(q))

        # n_folds > n_rows
        with pytest.raises(ValueError):
            ope.fit_crossfit_reward_model(X[:3], action[:3], reward[:3], n_actions=3, n_folds=5)
        # invalid model_type
        with pytest.raises(ValueError):
            ope.fit_crossfit_reward_model(X, action, reward, n_actions=3, n_folds=2, model_type="xgb")
        # logistic with continuous reward
        with pytest.raises(ValueError):
            ope.fit_crossfit_reward_model(X, action, np.linspace(-1, 1, 20), n_actions=3, model_type="logistic")
        # binary_reward=True with continuous reward
        with pytest.raises(ValueError):
            ope.fit_crossfit_reward_model(X, action, np.linspace(0, 2, 20), n_actions=3, binary_reward=True)
        # np.bool_ for binary_reward
        with pytest.raises(ValueError):
            ope.fit_crossfit_reward_model(X, action, reward, n_actions=3, binary_reward=np.bool_(True))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. budget_sim.py
# ---------------------------------------------------------------------------


class TestBudgetSimStress:
    @pytest.mark.parametrize(
        "budget,cost,margin",
        [
            (-1.0, 150.0, 1800.0),
            (1000.0, 0.0, 1800.0),
            (1000.0, -10.0, 1800.0),
            (1000.0, 150.0, -100.0),
            (float("nan"), 150.0, 1800.0),
            (float("inf"), 150.0, 1800.0),
            (1000.0, float("nan"), 1800.0),
            (1000.0, float("inf"), 1800.0),
            (1000.0, 150.0, float("nan")),
            (1000.0, 150.0, float("inf")),
            (True, 150.0, 1800.0),
            (1000.0, True, 1800.0),
            (1000.0, 150.0, True),
        ],
    )
    def test_simulate_rejects_invalid_economics(self, budget: Any, cost: Any, margin: Any) -> None:
        with pytest.raises(ValueError):
            budget_sim.simulate_campaign_policy(
                scores=np.array([0.2, 0.1]),
                y=np.array([1.0, 0.0]),
                t=np.array([1, 0]),
                total_budget_usd=budget,
                coupon_cost_usd=cost,
                incremental_margin_usd=margin,
            )

    def test_budget_zero_and_huge_and_margin_zero(self) -> None:
        scores = np.array([0.3, 0.2, 0.1, -0.1])
        y = np.array([1.0, 0.0, 1.0, 0.0])
        t = np.array([1, 0, 1, 0])

        r0 = budget_sim.simulate_campaign_policy(scores, y, t, total_budget_usd=0.0, n_bootstrap=20)
        assert r0["n_targeted"] == 0 and r0["spend_usd"] == 0.0 and r0["net_profit_usd"] == 0.0

        rh = budget_sim.simulate_campaign_policy(scores, y, t, total_budget_usd=1e12, n_bootstrap=20)
        assert rh["n_targeted"] == 4 and rh["spend_usd"] == 60.0

        rm0 = budget_sim.simulate_campaign_policy(
            scores, y, t, total_budget_usd=100.0, incremental_margin_usd=0.0, stop_at_breakeven=True, n_bootstrap=20
        )
        assert rm0["n_targeted"] == 0 and rm0["breakeven_tau"] is None

    def test_all_negative_scores_and_exact_breakeven_boundary(self) -> None:
        t = np.array([1, 0, 1, 0])
        y = np.array([1.0, 0.0, 1.0, 0.0])
        neg_scores = np.array([-0.5, -0.2, -0.1, -0.01])
        r_neg = budget_sim.simulate_campaign_policy(
            neg_scores, y, t, total_budget_usd=1_000.0, coupon_cost_usd=15.0,
            incremental_margin_usd=180.0, stop_at_breakeven=True, n_bootstrap=20,
        )
        assert r_neg["n_targeted"] == 0

        # Exact breakeven boundary: 15 / 180 = 1/12
        be = 15.0 / 180.0
        exact_scores = np.array([be, be, be + 1e-12, be - 1e-12])
        r_be = budget_sim.simulate_campaign_policy(
            exact_scores, y, t, total_budget_usd=1_000.0, coupon_cost_usd=15.0,
            incremental_margin_usd=180.0, stop_at_breakeven=True, n_bootstrap=20,
        )
        assert r_be["n_targeted"] == 1

    def test_nonfinite_scores_and_n1(self) -> None:
        for bad_s in (np.array([np.nan, 0.1]), np.array([np.inf, 0.1]), np.array([-np.inf, 0.1])):
            with pytest.raises(ValueError):
                budget_sim.simulate_campaign_policy(bad_s, np.array([1.0, 0.0]), np.array([1, 0]), n_bootstrap=20)

        r1 = budget_sim.simulate_campaign_policy(
            np.array([0.5]), np.array([1.0]), np.array([1]), total_budget_usd=100.0, n_bootstrap=20
        )
        assert r1["n_targeted"] == 1 and r1["has_both_arms"] is False

    def test_single_arm_targeted_subset_ci_contains_point(self) -> None:
        # Top 3 targeted are all t=1 -> has_both_arms=False
        scores = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
        t = np.array([1, 1, 1, 0, 0])
        y = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
        r = budget_sim.simulate_campaign_policy(
            scores, y, t, total_budget_usd=45.0, coupon_cost_usd=15.0,
            incremental_margin_usd=180.0, n_bootstrap=20,
        )
        assert r["has_both_arms"] is False
        assert r["net_profit_usd"] == -45.0
        # Undefined single-arm CI bounds must be None or NaN rather than falsely [0.0, 0.0].
        for key in (
            "inc_conv_ci_low",
            "inc_conv_ci_high",
            "net_profit_usd_ci_low",
            "net_profit_usd_ci_high",
            "roi_pct_ci_low",
            "roi_pct_ci_high",
            "wasted_sure_things_emp_usd_ci_low",
            "wasted_sure_things_emp_usd_ci_high",
        ):
            val = r[key]
            assert val is None or (isinstance(val, (int, float)) and math.isnan(val)), (
                f"Expected undefined single-arm CI bound {key} to be None or NaN, got {val!r}"
            )

    def test_rare_arm_zero_valid_bootstrap_draws_ci_contains_point(self) -> None:
        # 100 targeted rows with only 1 treated row -> with B=20, CI can be empty or degenerate
        scores = np.linspace(1.0, 0.0, 100)
        t = np.zeros(100, dtype=np.int64)
        t[0] = 1
        y = np.zeros(100)
        y[0] = 1.0
        r = budget_sim.simulate_campaign_policy(
            scores, y, t, total_budget_usd=1_500.0, coupon_cost_usd=15.0,
            incremental_margin_usd=180.0, n_bootstrap=20, seed=42,
        )
        assert r["has_both_arms"] is True
        assert r["net_profit_usd_ci_low"] <= r["net_profit_usd"] <= r["net_profit_usd_ci_high"]

    def test_extreme_budget_over_cost_overflow(self) -> None:
        scores = np.array([0.5, 0.4, 0.3])
        y = np.array([1.0, 0.0, 1.0])
        t = np.array([1, 0, 1])
        # Vectorized sweep int64 overflow: 1e15 // 1e-6 = 1e21 > int64 max!
        sweep = budget_sim.compute_budget_sweep_curve(
            {"s": scores}, y, t, budgets_usd=[1e15], coupon_cost_usd=1e-6, incremental_margin_usd=10.0
        )
        assert sweep["s"]["n_targeted"][0] == 3, (
            f"Expected n_targeted=3 for huge budget, got {sweep['s']['n_targeted'][0]} (int64 overflow!)"
        )

    def test_extreme_budget_over_tiny_cost_scalar_overflow(self) -> None:
        scores = np.array([0.5, 0.4])
        y = np.array([1.0, 0.0])
        t = np.array([1, 0])
        r = budget_sim.simulate_campaign_policy(
            scores, y, t, total_budget_usd=1e12, coupon_cost_usd=1e-300, incremental_margin_usd=10.0, n_bootstrap=20
        )
        assert r["n_targeted"] == 2

    def test_sweep_parity_edge_cases(self) -> None:
        scores = np.array([0.3, 0.2, 0.1, -0.2])
        y = np.array([1.0, 0.0, 1.0, 0.0])
        t = np.array([1, 0, 1, 0])
        budgets = [0.0, 15.0, 30.0, 1e12]
        sweep = budget_sim.compute_budget_sweep_curve(
            {"m": scores}, y, t, budgets_usd=budgets, coupon_cost_usd=15.0,
            incremental_margin_usd=180.0, stop_at_breakeven=True,
        )
        for i, b in enumerate(budgets):
            sc = budget_sim.simulate_campaign_policy(
                scores, y, t, total_budget_usd=b, coupon_cost_usd=15.0,
                incremental_margin_usd=180.0, stop_at_breakeven=True, n_bootstrap=20,
            )
            assert int(sweep["m"]["n_targeted"][i]) == sc["n_targeted"]
            assert float(sweep["m"]["net_profit_usd"][i]) == pytest.approx(sc["net_profit_usd"], abs=1e-9)

        with pytest.raises(ValueError):
            budget_sim.compute_budget_sweep_curve({}, y, t, budgets_usd=[100.0])
        with pytest.raises(ValueError):
            budget_sim.compute_budget_sweep_curve({"m": scores}, y, t, budgets_usd=[-1.0])


# ---------------------------------------------------------------------------
# 7. stress_test.py
# ---------------------------------------------------------------------------


class TestStressTestModuleFuzz:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"p_min_grid": []},
            {"p_min_grid": [0.0]},
            {"p_min_grid": [0.25], "n_actions": 4},
            {"p_min_grid": [-0.1]},
            {"p_min_grid": [float("nan")]},
            {"p_min_grid": [float("inf")]},
            {"n_trials": 1},
            {"n_trials": True},
            {"n_rounds": 10},
            {"n_rounds": True},
            {"n_actions": 1},
            {"n_features": 0},
            {"n_folds": 1},
            {"n_rmse_bootstrap": 0},
            {"clip_thresholds": []},
            {"clip_thresholds": [0.0]},
            {"clip_thresholds": [-1.0]},
            {"clip_thresholds": [float("nan")]},
            {"clip_thresholds": [float("inf")]},
            {"dr_clip_threshold": 0.0},
            {"dr_clip_threshold": -2.0},
            {"dr_clip_threshold": float("nan")},
            {"dr_clip_threshold": float("inf")},
        ],
    )
    def test_run_overlap_stress_test_rejects_invalid_args(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            stress_test.run_overlap_stress_test(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_features": 1, "n_trials": 2, "n_rounds": 50, "p_min_grid": (0.20,), "n_folds": 2, "n_rmse_bootstrap": 20},
            {"clip_thresholds": [True], "n_trials": 2, "n_rounds": 50, "p_min_grid": (0.20,), "n_folds": 2, "n_rmse_bootstrap": 20},
            {"dr_clip_threshold": True, "n_trials": 2, "n_rounds": 50, "p_min_grid": (0.20,), "n_folds": 2, "n_rmse_bootstrap": 20},
            {"behavior_temp": -1.0, "n_trials": 2, "n_rounds": 50, "p_min_grid": (0.20,), "n_folds": 2, "n_rmse_bootstrap": 20},
            {"eval_temp": float("nan"), "n_trials": 2, "n_rounds": 50, "p_min_grid": (0.20,), "n_folds": 2, "n_rmse_bootstrap": 20},
        ],
    )
    def test_run_overlap_stress_test_strict_validation_gaps(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            stress_test.run_overlap_stress_test(**kwargs)

    def test_dr_clip_threshold_fractional_label_consistency(self) -> None:
        res = stress_test.run_overlap_stress_test(
            p_min_grid=(0.20,),
            n_trials=2,
            n_rounds=50,
            n_actions=4,
            n_features=4,
            clip_thresholds=(2.5,),
            dr_clip_threshold=2.5,
            n_folds=2,
            n_rmse_bootstrap=20,
            seed=42,
        )
        assert "clipped_ips_2.5" in res["estimators"]
        assert "clipped_dr_2.5" in res["estimators"], f"Got estimators: {res['estimators']}"

    def test_bootstrap_rmse_ci_edge_cases(self) -> None:
        lo, hi = stress_test._bootstrap_rmse_ci([0.5], 0.3, n_bootstrap=20, seed=42)
        assert lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
        for bad_est, bad_true in (
            ([], 0.0),
            ([np.nan], 0.0),
            ([0.1, 0.2], [0.1]),
            ([0.1], np.inf),
        ):
            with pytest.raises(ValueError):
                stress_test._bootstrap_rmse_ci(bad_est, bad_true, n_bootstrap=10)


# ---------------------------------------------------------------------------
# 8. benchmarks.py
# ---------------------------------------------------------------------------


class TestBenchmarksStress:
    def test_hamilton_quotas_edge_cases(self) -> None:
        with pytest.raises(ValueError):
            benchmarks._hamilton_quotas({}, 10)
        with pytest.raises(ValueError):
            benchmarks._hamilton_quotas({(0, 0): 0, (1, 0): 0}, 10)
        with pytest.raises(ValueError):
            benchmarks._hamilton_quotas({(0, 0): 10, (1, 0): 10}, 0)
        with pytest.raises(ValueError):
            benchmarks._hamilton_quotas({(0, 0): 10, (1, 0): 10}, -5)

        # target > total caps at total
        counts = {(0, 0): 10, (0, 1): 2, (1, 0): 8, (1, 1): 1}
        assert benchmarks._hamilton_quotas(counts, 100) == counts

        # Extreme skew: every non-empty stratum guaranteed >= 1 when target >= len(non_empty)
        skew = {(0, 0): 100_000, (0, 1): 1, (1, 0): 1, (1, 1): 1}
        q4 = benchmarks._hamilton_quotas(skew, 4)
        assert sum(q4.values()) == 4 and all(v == 1 for v in q4.values())

        q1 = benchmarks._hamilton_quotas(skew, 1)
        assert sum(q1.values()) == 1

    @pytest.mark.parametrize(
        "bad_counts,bad_target",
        [
            ({(0, 0): -5, (1, 0): 10}, 3),
            ({(0, 0): 10, (1, 0): 10}, True),
            ({(0, 0): 10, (1, 0): 10}, 2.5),
        ],
    )
    def test_hamilton_quotas_rejects_bad_types_and_negative_counts(
        self, bad_counts: dict[tuple[int, int], int], bad_target: Any
    ) -> None:
        with pytest.raises(ValueError):
            benchmarks._hamilton_quotas(bad_counts, bad_target)

    def test_prepare_criteo_missing_file_and_bad_args(self, tmp_path: Path) -> None:
        out_pq = tmp_path / "out.parquet"
        with pytest.raises(FileNotFoundError):
            benchmarks.prepare_criteo_stratified_sample(tmp_path / "missing.csv", out_pq)

        good_csv = tmp_path / "good.csv"
        good_csv.write_text(_criteo_csv_header() + _criteo_csv_rows([(0, 0), (1, 1)]), encoding="utf-8")
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(good_csv, out_pq, sample_rows=0)
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(good_csv, out_pq, batch_size=0)

    def test_prepare_criteo_missing_required_columns(self, tmp_path: Path) -> None:
        bad_csv = tmp_path / "missing_cols.csv"
        bad_csv.write_text("f0,f1,treatment\n0.1,0.2,1\n", encoding="utf-8")
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(bad_csv, tmp_path / "out.parquet", sample_rows=1)

    def test_prepare_criteo_empty_and_header_only_csv(self, tmp_path: Path) -> None:
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(empty_csv, tmp_path / "o1.parquet", sample_rows=10)

        header_csv = tmp_path / "header_only.csv"
        header_csv.write_text(_criteo_csv_header(), encoding="utf-8")
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(header_csv, tmp_path / "o2.parquet", sample_rows=10)

    def test_prepare_criteo_null_and_nonbinary_rejected(self, tmp_path: Path) -> None:
        null_csv = tmp_path / "null.csv"
        null_row = ",".join(["0.0"] * 12 + ["", "0"]) + "\n"
        null_csv.write_text(_criteo_csv_header() + null_row, encoding="utf-8")
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(null_csv, tmp_path / "o1.parquet", sample_rows=1)

        nonbin_csv = tmp_path / "nonbin.csv"
        nonbin_csv.write_text(_criteo_csv_header() + _criteo_csv_rows([(2, 0), (0, 1)]), encoding="utf-8")
        with pytest.raises(ValueError):
            benchmarks.prepare_criteo_stratified_sample(nonbin_csv, tmp_path / "o2.parquet", sample_rows=2)

    def test_prepare_criteo_gzip_and_oversample_cap(self, tmp_path: Path) -> None:
        gz_path = tmp_path / "tiny.csv.gz"
        rows = [(0, 0), (0, 0), (0, 1), (1, 0), (1, 0), (1, 1)]
        with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
            fh.write(_criteo_csv_header() + _criteo_csv_rows(rows))
        out_pq = tmp_path / "tiny.parquet"
        summary = benchmarks.prepare_criteo_stratified_sample(
            gz_path, out_pq, sample_rows=100, batch_size=2, seed=42
        )
        assert summary["sample_rows"] == 6
        assert pl.read_parquet(out_pq).height == 6

    def test_sanitize_obd_context_and_empirical_action_dist(self) -> None:
        with pytest.raises(ValueError):
            benchmarks._sanitize_obd_context(np.array([1.0, 2.0]))
        X_clean, n_bad = benchmarks._sanitize_obd_context(np.array([[1.0, np.nan], [np.inf, -np.inf]]))
        assert n_bad == 3 and np.all(np.isfinite(X_clean))

        dist = benchmarks._compute_empirical_action_dist(
            action=np.array([0, 0, 1]),
            position=np.array([0, 0, 0]),
            n_actions=4,
            len_list=2,
            n_target_rounds=5,
        )
        assert dist.shape == (5, 4, 2)
        assert np.allclose(dist[:, :, 1], 0.25)


class TestStreamlitAndDocsIntegrity:
    """End-to-end Streamlit AppTest checks and README numeric-sync verification."""

    @pytest.mark.skipif(
        not (Path(__file__).resolve().parents[1] / "data" / "processed" / "synthetic_test_preds.parquet").exists(),
        reason="Requires generated synthetic_test_preds.parquet (gitignored in fresh CI clones)",
    )
    def test_streamlit_simulator_default_tabs_and_obp_badge(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "simulator.py", default_timeout=30)
        at.run()
        assert len(at.exception) == 0, f"Exceptions: {at.exception}"
        assert len(at.error) == 0, f"Errors: {at.error}"
        assert len(at.warning) == 0, f"Warnings: {at.warning}"

        # No inverted currency sign anywhere in metrics.
        assert len(at.metric) == 4
        for m in at.metric:
            assert "$-" not in str(m.value)
            assert "$-" not in str(m.delta)

        # Tab 2 & Tab 3 must be populated with real Phase 5/6 data and pass obp badge.
        md_blob = "\n".join(str(x.value) for x in at.markdown)
        assert "p_min = 0.05" in md_blob
        assert "obp verification: passed" in md_blob
        assert "High ROC-AUC" in md_blob
        assert len(at.dataframe) >= 4  # policy table, phase5 slice, criteo, obd

    @pytest.mark.skipif(
        not (
            (Path(__file__).resolve().parents[1] / "data" / "processed" / "synthetic_test_preds.parquet").exists()
            and (Path(__file__).resolve().parents[1] / "data" / "processed" / "criteo_test_preds.parquet").exists()
        ),
        reason="Requires generated held-out parquets (gitignored in fresh CI clones)",
    )
    def test_streamlit_negative_profit_breakeven_zero_and_criteo_toggle(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "simulator.py", default_timeout=30)
        at.run()
        assert len(at.exception) == 0

        # Force negative-profit regime: coupon=50, margin=30, break-even OFF.
        sliders = {s.label: s for s in at.slider}
        sliders["Coupon cost per user (USD)"].set_value(50.0)
        sliders["Incremental margin per conversion (USD)"].set_value(30)
        at.run()
        assert len(at.exception) == 0
        for m in at.metric:
            assert "$-" not in str(m.value)
            assert "$-" not in str(m.delta)
        assert at.metric[0].value.startswith("-$")

        # Toggle break-even cutoff ON -> 0 users targeted, no green UP arrow on ROI delta.
        cb = {c.label: c for c in at.checkbox}
        cb["Apply break-even uplift cutoff"].set_value(True)
        at.run()
        assert len(at.exception) == 0
        assert at.metric[3].value == "0"
        assert at.metric[1].value == "0.0%"
        assert str(at.metric[1].delta) in ("", "None")

        # Click Reset to config defaults.
        reset_btn = [b for b in at.button if "Reset" in b.label][0]
        reset_btn.click()
        at.run()
        assert len(at.exception) == 0
        assert float({s.label: s for s in at.slider}["Coupon cost per user (USD)"].value) == pytest.approx(15.0)

        # Switch to Criteo uplift held-out dataset.
        ds_sb = [sb for sb in at.selectbox if sb.label == "Dataset"][0]
        ds_sb.select("Criteo uplift held-out")
        at.run()
        assert len(at.exception) == 0
        assert len(at.error) == 0
        for m in at.metric:
            assert "$-" not in str(m.value)
            assert "$-" not in str(m.delta)

    def test_streamlit_tab1_missing_parquet_does_not_hide_tabs_2_and_3(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "simulator.py", default_timeout=30)
        # Monkeypatch load_parquet_table to simulate missing Tab 1 parquet.
        orig_exists = Path.exists

        def _fake_exists(self: Path) -> bool:
            if self.name == "synthetic_test_preds.parquet":
                return False
            return orig_exists(self)

        monkeypatch.setattr(Path, "exists", _fake_exists)
        import streamlit as st

        st.cache_data.clear()
        at.run()
        assert len(at.exception) == 0
        assert len(at.error) >= 1
        md_blob = "\n".join(str(x.value) for x in at.markdown)
        assert "obp verification: passed" in md_blob
        st.cache_data.clear()

    def test_readme_numbers_match_phase_reports(self) -> None:
        import json

        readme = Path("README.md").read_text(encoding="utf-8")
        assert "TBD" not in readme, "README.md still contains TBD placeholders"

        p2 = json.loads(Path("reports/metrics_phase_2.json").read_text(encoding="utf-8"))
        p3 = json.loads(Path("reports/metrics_phase_3.json").read_text(encoding="utf-8"))
        p5 = json.loads(Path("reports/metrics_phase_5.json").read_text(encoding="utf-8"))
        p6 = json.loads(Path("reports/metrics_phase_6.json").read_text(encoding="utf-8"))
        p7 = json.loads(Path("reports/metrics_phase_7.json").read_text(encoding="utf-8"))

        # Phase 2 PEHE
        assert f"{p2['models']['s_learner']['pehe']:.4f}" in readme
        assert f"{p2['models']['dr_learner']['pehe']:.4f}" in readme
        # Phase 3 Qini
        assert f"{p3['metrics']['score_s_learner']['qini_coeff']['point']:.4f}" in readme
        assert f"{p3['metrics']['score_dr_learner']['qini_coeff']['point']:.4f}" in readme
        # Phase 5 explosion threshold & extreme RMSE
        exp_p = p5["ips_explosion_threshold"]["explosion_p_min"]
        assert f"p_min = {exp_p:g}" in readme
        assert f"{p5['by_p_min'][-1]['estimators']['ips']['rmse']:.4f}" in readme
        assert f"{p5['by_p_min'][-1]['estimators']['snips']['rmse']:.4f}" in readme
        # Phase 6 Criteo & OBD
        assert f"{p6['criteo']['models']['s_learner']['metrics']['qini_coeff']['point']:.4f}" in readme
        assert f"{p6['criteo']['models']['conversion']['roc_auc_conversion']:.4f}" in readme
        assert f"{p6['obd']['max_obp_abs_diff']:.2e}" in readme
        # Phase 7 profit & report size sanity
        assert Path("reports/metrics_phase_6.json").stat().st_size < 500_000
        dr_prof = p7["synthetic"]["at_budget"]["DR-Learner"]["net_profit_oracle_usd"] / 1_000.0
        assert f"${dr_prof:.1f}K" in readme
