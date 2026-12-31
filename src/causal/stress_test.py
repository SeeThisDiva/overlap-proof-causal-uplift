"""Phase 5: Propensity overlap violation and OPE variance stress test."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator

from src.causal.config import load_config, resolve_path
from src.causal.dgp import generate_synthetic_bandit_data
from src.causal.ope import (
    OPEResult,
    estimate_clipped_ips,
    estimate_dm,
    estimate_dr,
    estimate_ips,
    estimate_sndr,
    estimate_snips,
    fit_crossfit_reward_model,
)
from src.causal.utils import PeakMemoryTracker, save_json, set_global_seed

# Okabe-Ito colorblind-safe palette
_PALETTE: dict[str, str] = {
    "ips": "#D55E00",        # vermilion
    "snips": "#0072B2",      # blue
    "dm": "#555555",         # charcoal
    "clipped_ips": "#E69F00",  # amber/orange
    "dr": "#009E73",         # bluish green / teal
    "clipped_dr": "#CC79A7",  # reddish purple
    "sndr": "#56B4E9",       # sky blue
    "threshold": "#222222",  # near-black dashed reference
}


def _format_clip_tag(clip_val: float) -> str:
    """Format clip threshold consistently (e.g., 20.0 -> '20', 7.5 -> '7.5')."""
    fval = float(clip_val)
    return str(int(fval)) if fval.is_integer() else f"{fval:g}"


def _format_p_min_tick(val: float) -> str:
    """Human-readable p_min tick label without scientific notation clutter."""
    if val >= 0.01:
        return f"{val:.2f}"
    if val >= 0.001:
        return f"{val:.3f}"
    return f"{val:.4g}"


def _pretty_estimator_label(name: str) -> str:
    """Map internal estimator key to a crisp display label."""
    if name == "dm":
        return "DM"
    if name == "ips":
        return "IPS"
    if name == "snips":
        return "SNIPS"
    if name == "dr":
        return "DR"
    if name == "sndr":
        return "SNDR"
    if name.startswith("clipped_ips_"):
        return f"Clip-IPS ({name.removeprefix('clipped_ips_')})"
    if name.startswith("clipped_dr_"):
        return f"Clip-DR ({name.removeprefix('clipped_dr_')})"
    return name


def _bootstrap_rmse_ci(
    estimates: np.ndarray | Sequence[float],
    true_value: float | np.ndarray | Sequence[float],
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap CI of RMSE = sqrt(mean((e_b - true_value)^2))."""
    est = np.asarray(estimates, dtype=np.float64)
    if est.ndim != 1 or est.size == 0:
        raise ValueError(f"estimates must be a non-empty 1D array, got shape {est.shape}")
    if not np.all(np.isfinite(est)):
        raise ValueError("estimates contains NaN or Inf values")

    true_arr = np.asarray(true_value, dtype=np.float64)
    if not np.all(np.isfinite(true_arr)):
        raise ValueError("true_value contains NaN or Inf values")
    if true_arr.ndim not in (0, 1) or (true_arr.ndim == 1 and true_arr.shape != est.shape):
        raise ValueError(
            f"true_value must be scalar or match estimates shape {est.shape}, "
            f"got {true_arr.shape}"
        )

    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be a positive integer, got {n_bootstrap!r}")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")

    sq_err = (est - true_arr) ** 2
    n = est.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_rmse = np.sqrt(np.mean(sq_err[idx], axis=1))
    low = float(np.quantile(boot_rmse, alpha / 2.0))
    high = float(np.quantile(boot_rmse, 1.0 - alpha / 2.0))
    return low, high


def _finite_mean(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def _finite_min(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.min(finite)) if finite else None


def _finite_max(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.max(finite)) if finite else None


def _validate_real_scalar(value: Any, name: str) -> float:
    """Validate that value is a finite real scalar (rejecting bool and np.bool_)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite numeric scalar, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_stress_test_args(
    p_min_grid: Sequence[float],
    n_trials: int,
    n_rounds: int,
    n_actions: int,
    n_features: int,
    clip_thresholds: Sequence[float],
    dr_clip_threshold: float,
    n_folds: int,
    n_rmse_bootstrap: int,
    behavior_temp: float,
    eval_temp: float,
) -> tuple[list[float], list[float]]:
    """Validate stress-test inputs and return descending p_min list + clip list."""
    if not isinstance(n_actions, int) or isinstance(n_actions, (bool, np.bool_)) or n_actions < 2:
        raise ValueError(f"n_actions must be an integer >= 2, got {n_actions!r}")
    if not isinstance(n_features, int) or isinstance(n_features, (bool, np.bool_)) or n_features < 2:
        raise ValueError(f"n_features must be an integer >= 2, got {n_features!r}")
    if not isinstance(n_trials, int) or isinstance(n_trials, (bool, np.bool_)) or n_trials < 2:
        raise ValueError(f"n_trials must be an integer >= 2, got {n_trials!r}")
    if not isinstance(n_rounds, int) or isinstance(n_rounds, (bool, np.bool_)) or n_rounds < 50:
        raise ValueError(f"n_rounds must be an integer >= 50, got {n_rounds!r}")
    if not isinstance(n_folds, int) or isinstance(n_folds, (bool, np.bool_)) or n_folds < 2:
        raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}")
    if (
        not isinstance(n_rmse_bootstrap, int)
        or isinstance(n_rmse_bootstrap, (bool, np.bool_))
        or n_rmse_bootstrap < 1
    ):
        raise ValueError(f"n_rmse_bootstrap must be >= 1, got {n_rmse_bootstrap!r}")

    behavior_temp_f = _validate_real_scalar(behavior_temp, "behavior_temp")
    if behavior_temp_f < 0.0:
        raise ValueError(f"behavior_temp must be >= 0, got {behavior_temp!r}")
    eval_temp_f = _validate_real_scalar(eval_temp, "eval_temp")
    if eval_temp_f < 0.0:
        raise ValueError(f"eval_temp must be >= 0, got {eval_temp!r}")

    p_raw = list(p_min_grid)
    if not p_raw:
        raise ValueError("p_min_grid must be non-empty")

    max_p_min = 1.0 / float(n_actions)
    p_clean: list[float] = []
    for p in p_raw:
        pf = _validate_real_scalar(p, "p_min")
        if pf <= 0.0 or pf >= max_p_min:
            raise ValueError(
                f"Every p_min must be strictly in (0, 1/n_actions={max_p_min:.6g}), "
                f"got {p!r}"
            )
        p_clean.append(pf)
    sorted_p_min = sorted(set(p_clean), reverse=True)

    c_raw = list(clip_thresholds)
    if not c_raw:
        raise ValueError("clip_thresholds must be non-empty")
    c_clean: list[float] = []
    for c in c_raw:
        cf = _validate_real_scalar(c, "clip_threshold")
        if cf <= 0.0:
            raise ValueError(f"Every clip threshold must be finite and > 0, got {c!r}")
        c_clean.append(cf)
    sorted_clips = sorted(set(c_clean))

    dr_clip_f = _validate_real_scalar(dr_clip_threshold, "dr_clip_threshold")
    if dr_clip_f <= 0.0:
        raise ValueError(f"dr_clip_threshold must be finite and > 0, got {dr_clip_threshold!r}")

    return sorted_p_min, sorted_clips


def _determine_ips_explosion_threshold(
    by_p_min: list[dict[str, Any]],
) -> dict[str, Any]:
    """Identify the highest p_min where raw IPS RMSE >= 2x baseline or ESS% < 25%."""
    baseline_entry = by_p_min[0]
    baseline_p_min = float(baseline_entry["p_min"])
    baseline_ips = baseline_entry["estimators"]["ips"]
    baseline_rmse = float(baseline_ips["rmse"])
    baseline_ess_pct = baseline_ips["mean_ess_pct"]
    rmse_2x_cutoff = 2.0 * baseline_rmse
    ess_pct_cutoff = 25.0
    baseline_already_violated = bool(
        baseline_ess_pct is not None and float(baseline_ess_pct) < ess_pct_cutoff
    )

    rmse_2x_p_min: float | None = None
    ess_below_25_p_min: float | None = None
    explosion_p_min: float | None = None
    explosion_metrics: dict[str, Any] | None = None
    reasons: list[str] = []

    for entry in by_p_min:
        p_min = float(entry["p_min"])
        ips = entry["estimators"]["ips"]
        ips_rmse = float(ips["rmse"])
        ips_ess_pct = ips["mean_ess_pct"]

        hit_rmse = (
            p_min < baseline_p_min
            and baseline_rmse > 0.0
            and ips_rmse >= rmse_2x_cutoff
        )
        hit_ess = ips_ess_pct is not None and float(ips_ess_pct) < ess_pct_cutoff

        if hit_rmse and rmse_2x_p_min is None:
            rmse_2x_p_min = p_min
        if hit_ess and ess_below_25_p_min is None:
            ess_below_25_p_min = p_min

        if explosion_p_min is None and (hit_rmse or hit_ess):
            explosion_p_min = p_min
            ratio = ips_rmse / baseline_rmse if baseline_rmse > 0.0 else None
            if hit_rmse:
                reasons.append(
                    f"IPS RMSE ({ips_rmse:.5f}) >= 2.0x baseline "
                    f"({baseline_rmse:.5f} at p_min={baseline_p_min:g})"
                )
            if hit_ess:
                reasons.append(
                    f"IPS mean ESS% ({float(ips_ess_pct):.2f}%) < {ess_pct_cutoff:.1f}%"
                )
            explosion_metrics = {
                "p_min": p_min,
                "ips_rmse": ips_rmse,
                "rmse_ratio_vs_baseline": ratio,
                "mean_ess_pct": ips_ess_pct,
                "mean_max_weight": ips["mean_max_weight"],
                "variance": ips["variance"],
            }

    if explosion_p_min is None:
        reason = (
            f"Neither RMSE >= 2.0x baseline ({rmse_2x_cutoff:.5f}) nor "
            f"ESS% < {ess_pct_cutoff:.1f}% was triggered across p_min grid."
        )
    else:
        reason = f"Triggered at p_min={explosion_p_min:g}: " + " AND ".join(reasons) + "."

    return {
        "baseline_p_min": baseline_p_min,
        "baseline_ips_rmse": baseline_rmse,
        "baseline_already_violated": baseline_already_violated,
        "rmse_2x_cutoff": rmse_2x_cutoff,
        "ess_pct_cutoff": ess_pct_cutoff,
        "rmse_2x_p_min": rmse_2x_p_min,
        "ess_below_25_p_min": ess_below_25_p_min,
        "explosion_p_min": explosion_p_min,
        "reason": reason,
        "explosion_metrics": explosion_metrics,
    }


def run_overlap_stress_test(
    p_min_grid: Sequence[float] = (0.20, 0.10, 0.05, 0.02, 0.01, 0.005),
    n_trials: int = 40,
    n_rounds: int = 5000,
    n_actions: int = 4,
    n_features: int = 10,
    clip_thresholds: Sequence[float] = (5.0, 10.0, 20.0, 50.0),
    dr_clip_threshold: float = 20.0,
    reward_model_type: str = "ridge",
    n_folds: int = 3,
    n_rmse_bootstrap: int = 200,
    seed: int = 42,
    behavior_temp: float = 2.5,
    eval_temp: float = 4.0,
) -> dict[str, Any]:
    """Sweep minimum behavior propensity p_min and quantify OPE bias/variance/ESS.

    Uses binary rewards with a cross-fitted linear (ridge/logistic) reward model
    against the nonlinear DGP outcome surface so DM exhibits realistic model
    misspecification bias while IPS exhibits overlap-driven variance explosion.

    Note: ``true_eval_value`` is the per-trial finite-sample expected policy
    value over that trial's covariate draw ``X``. Accordingly, ``variance``
    (``ddof=0``, satisfying ``bias_sq + variance == mse == rmse**2`` exactly)
    and ``sample_variance_ddof1`` measure estimation-error variance
    ``Var(estimate - true_eval_value)``, distinct from raw
    ``estimate_variance`` (``Var(estimate)``).
    """
    sorted_p_min, sorted_clips = _validate_stress_test_args(
        p_min_grid=p_min_grid,
        n_trials=n_trials,
        n_rounds=n_rounds,
        n_actions=n_actions,
        n_features=n_features,
        clip_thresholds=clip_thresholds,
        dr_clip_threshold=dr_clip_threshold,
        n_folds=n_folds,
        n_rmse_bootstrap=n_rmse_bootstrap,
        behavior_temp=behavior_temp,
        eval_temp=eval_temp,
    )
    set_global_seed(seed)
    t0 = time.perf_counter()

    clipped_ips_names = [f"clipped_ips_{_format_clip_tag(c)}" for c in sorted_clips]
    clipped_dr_name = f"clipped_dr_{_format_clip_tag(dr_clip_threshold)}"
    estimator_names = [
        "dm",
        "ips",
        "snips",
        *clipped_ips_names,
        "dr",
        "sndr",
        clipped_dr_name,
    ]

    inner_boot = 20
    by_p_min: list[dict[str, Any]] = []

    for p_idx, p_min in enumerate(sorted_p_min):
        records: dict[str, dict[str, list[float]]] = {
            name: {
                "estimates": [],
                "true_values": [],
                "ess": [],
                "ess_pct": [],
                "max_weight": [],
            }
            for name in estimator_names
        }
        true_values_all: list[float] = []

        for trial_idx in range(n_trials):
            trial_seed = int(seed + p_idx * 100_000 + trial_idx * 97)
            data = generate_synthetic_bandit_data(
                n_rounds=n_rounds,
                n_actions=n_actions,
                n_features=n_features,
                p_min=p_min,
                behavior_temp=behavior_temp,
                eval_temp=eval_temp,
                binary_reward=True,
                seed=trial_seed,
            )
            q_hat = fit_crossfit_reward_model(
                X=data.X,
                action=data.action,
                reward=data.reward,
                n_actions=data.n_actions,
                position=data.position,
                len_list=1,
                n_folds=n_folds,
                seed=trial_seed,
                model_type=reward_model_type,
                binary_reward=True,
            )

            trial_results: dict[str, OPEResult] = {
                "dm": estimate_dm(
                    action_dist=data.action_dist_eval,
                    q_hat=q_hat,
                    position=data.position,
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                ),
                "ips": estimate_ips(
                    reward=data.reward,
                    action=data.action,
                    pscore=data.pscore,
                    action_dist=data.action_dist_eval,
                    position=data.position,
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                ),
                "snips": estimate_snips(
                    reward=data.reward,
                    action=data.action,
                    pscore=data.pscore,
                    action_dist=data.action_dist_eval,
                    position=data.position,
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                ),
                "dr": estimate_dr(
                    reward=data.reward,
                    action=data.action,
                    pscore=data.pscore,
                    action_dist=data.action_dist_eval,
                    q_hat=q_hat,
                    position=data.position,
                    clip_max=None,
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                ),
                "sndr": estimate_sndr(
                    reward=data.reward,
                    action=data.action,
                    pscore=data.pscore,
                    action_dist=data.action_dist_eval,
                    q_hat=q_hat,
                    position=data.position,
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                ),
                clipped_dr_name: estimate_dr(
                    reward=data.reward,
                    action=data.action,
                    pscore=data.pscore,
                    action_dist=data.action_dist_eval,
                    q_hat=q_hat,
                    position=data.position,
                    clip_max=float(dr_clip_threshold),
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                ),
            }
            for clip_val, est_name in zip(sorted_clips, clipped_ips_names, strict=True):
                trial_results[est_name] = estimate_clipped_ips(
                    reward=data.reward,
                    action=data.action,
                    pscore=data.pscore,
                    action_dist=data.action_dist_eval,
                    clip_max=float(clip_val),
                    position=data.position,
                    n_bootstrap=inner_boot,
                    seed=trial_seed,
                )

            true_val = float(data.true_eval_value)
            true_values_all.append(true_val)
            for name in estimator_names:
                res = trial_results[name]
                rec = records[name]
                rec["estimates"].append(float(res.value))
                rec["true_values"].append(true_val)
                rec["ess"].append(float(res.ess))
                rec["ess_pct"].append(float(res.ess_pct))
                rec["max_weight"].append(float(res.max_weight))

        est_summaries: dict[str, dict[str, Any]] = {}
        for est_idx, name in enumerate(estimator_names):
            rec = records[name]
            ests = np.asarray(rec["estimates"], dtype=np.float64)
            trues = np.asarray(rec["true_values"], dtype=np.float64)
            errors = ests - trues

            mean_est = float(np.mean(ests))
            mean_true = float(np.mean(trues))
            bias = float(np.mean(errors))
            abs_bias = abs(bias)
            bias_sq = float(bias**2)
            mse = float(np.mean(errors**2))
            # Population (ddof=0) error variance makes bias_sq + variance == mse == rmse**2
            # hold to machine precision; error variance isolates estimation noise from
            # per-trial finite-sample X-draw variation in true_eval_value.
            var_mse = float(np.var(errors, ddof=0))
            sample_variance_ddof1 = float(np.var(errors, ddof=1))
            estimate_variance = float(np.var(ests, ddof=1))
            std = float(np.std(errors, ddof=1))
            rmse = float(np.sqrt(mse))
            ci_low, ci_high = _bootstrap_rmse_ci(
                estimates=ests,
                true_value=trues,
                n_bootstrap=n_rmse_bootstrap,
                alpha=0.05,
                seed=int(seed + p_idx * 1_000 + est_idx * 13),
            )

            est_summaries[name] = {
                "mean_estimate": mean_est,
                "true_value": mean_true,
                "bias": bias,
                "abs_bias": abs_bias,
                "bias_sq": bias_sq,
                "mse": mse,
                "variance": var_mse,
                "sample_variance_ddof1": sample_variance_ddof1,
                "estimate_variance": estimate_variance,
                "std": std,
                "rmse": rmse,
                "rmse_ci_low": ci_low,
                "rmse_ci_high": ci_high,
                "mean_ess": _finite_mean(rec["ess"]),
                "mean_ess_pct": _finite_mean(rec["ess_pct"]),
                "min_ess_pct": _finite_min(rec["ess_pct"]),
                "mean_max_weight": _finite_mean(rec["max_weight"]),
                "max_max_weight": _finite_max(rec["max_weight"]),
            }

        by_p_min.append(
            {
                "p_min": float(p_min),
                "mean_true_value": float(np.mean(true_values_all)),
                "estimators": est_summaries,
            }
        )

    explosion = _determine_ips_explosion_threshold(by_p_min)
    elapsed_s = time.perf_counter() - t0

    return {
        "config": {
            "p_min_grid": sorted_p_min,
            "n_trials": n_trials,
            "n_rounds": n_rounds,
            "n_actions": n_actions,
            "n_features": n_features,
            "behavior_temp": behavior_temp,
            "eval_temp": eval_temp,
            "clip_thresholds": sorted_clips,
            "dr_clip_threshold": float(dr_clip_threshold),
            "reward_model_type": reward_model_type,
            "n_folds": n_folds,
            "n_rmse_bootstrap": n_rmse_bootstrap,
            "seed": seed,
        },
        "estimators": estimator_names,
        "by_p_min": by_p_min,
        "ips_explosion_threshold": explosion,
        "runtime_s": round(elapsed_s, 4),
    }


def _select_plot_curve_estimators(available: list[str]) -> list[tuple[str, str, str, str]]:
    """Select (key, color, linestyle, marker) specs for Panel 1 RMSE curves."""
    specs: list[tuple[str, str, str, str]] = []
    if "ips" in available:
        specs.append(("ips", _PALETTE["ips"], "-", "o"))
    if "snips" in available:
        specs.append(("snips", _PALETTE["snips"], "-", "s"))
    if "dm" in available:
        specs.append(("dm", _PALETTE["dm"], ":", "D"))

    clipped_ips_choice: str | None = None
    for cand in ("clipped_ips_20", "clipped_ips_10"):
        if cand in available:
            clipped_ips_choice = cand
            break
    if clipped_ips_choice is None:
        clipped_ips_choice = next((e for e in available if e.startswith("clipped_ips_")), None)
    if clipped_ips_choice is not None:
        specs.append((clipped_ips_choice, _PALETTE["clipped_ips"], "-.", "^"))

    if "dr" in available:
        specs.append(("dr", _PALETTE["dr"], "--", "v"))

    clipped_dr_choice = "clipped_dr_20" if "clipped_dr_20" in available else next(
        (e for e in available if e.startswith("clipped_dr_")), None
    )
    if clipped_dr_choice is not None:
        specs.append((clipped_dr_choice, _PALETTE["clipped_dr"], "-", "P"))

    return specs


def plot_overlap_stress_test(results: dict[str, Any], output_path: str | Path) -> Path:
    """Render a 3-panel colorblind-safe figure summarizing the overlap stress test."""
    entries = sorted(results["by_p_min"], key=lambda d: float(d["p_min"]), reverse=True)
    p_mins = np.asarray([float(e["p_min"]) for e in entries], dtype=np.float64)
    available = list(results.get("estimators", entries[0]["estimators"].keys()))
    explosion = results.get("ips_explosion_threshold", {})
    explosion_p = explosion.get("explosion_p_min")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 6.0), facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.945, top=0.73, bottom=0.14, wspace=0.33)

    tick_labels = [_format_p_min_tick(float(p)) for p in p_mins]

    # --- Panel 1: RMSE vs p_min (log inverted x-axis) ---
    curve_specs = _select_plot_curve_estimators(available)
    max_upper_ci = 0.0
    for key, color, ls, marker in curve_specs:
        rmse = np.asarray([float(e["estimators"][key]["rmse"]) for e in entries])
        ci_lo = np.asarray([float(e["estimators"][key]["rmse_ci_low"]) for e in entries])
        ci_hi = np.asarray([float(e["estimators"][key]["rmse_ci_high"]) for e in entries])
        max_upper_ci = max(max_upper_ci, float(np.max(ci_hi)))
        ax1.plot(
            p_mins,
            rmse,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=5.5,
            linewidth=2.0,
            label=_pretty_estimator_label(key),
            zorder=3,
        )
        ax1.fill_between(p_mins, ci_lo, ci_hi, color=color, alpha=0.13, linewidth=0, zorder=2)

    ax1.set_xscale("log")
    ax1.invert_xaxis()
    ax1.xaxis.set_major_locator(FixedLocator(p_mins.tolist()))
    ax1.xaxis.set_major_formatter(FixedFormatter(tick_labels))
    ax1.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    ax1.set_ylim(bottom=0.0, top=max_upper_ci * 1.12 if max_upper_ci > 0 else 1.0)
    ax1.set_xlabel("Minimum propensity floor ($p_{\\min}$, log scale; worse →)", fontsize=9.5)
    ax1.set_ylabel("Policy Value RMSE", fontsize=9.5)
    ax1.set_title("1. RMSE vs. Overlap Floor (95% CI)", fontsize=11, fontweight="bold", pad=34)
    ax1.grid(True, which="major", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    if explosion_p is not None:
        exp_f = float(explosion_p)
        ax1.axvline(
            exp_f,
            color=_PALETTE["threshold"],
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
            zorder=1,
        )
        at_right_edge = math.isclose(exp_f, float(p_mins[-1]), rel_tol=1e-9, abs_tol=1e-12)
        ax1.annotate(
            f"IPS threshold\n$p_{{min}}$={_format_p_min_tick(exp_f)}",
            xy=(exp_f, ax1.get_ylim()[1] * 0.90),
            xytext=(-6, 0) if at_right_edge else (6, 0),
            textcoords="offset points",
            fontsize=8,
            color=_PALETTE["threshold"],
            va="top",
            ha="right" if at_right_edge else "left",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92},
        )

    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=False,
        fontsize=8,
        columnspacing=1.0,
        handlelength=1.8,
    )

    # --- Panel 2: Bias^2 vs Variance stacked horizontal bars (two severest p_min) ---
    severe_entries = entries[-2:] if len(entries) >= 2 else entries[-1:]
    # Display order: baseline/raw at top, stabilized/DR at bottom (reversed for barh).
    bar_keys = list(reversed(available))
    y_pos = np.arange(len(bar_keys), dtype=np.float64)
    n_sev = len(severe_entries)
    bar_h = 0.36 if n_sev == 2 else 0.56
    offsets = [bar_h / 2.0, -bar_h / 2.0] if n_sev == 2 else [0.0]

    max_mse = 0.0
    for s_idx, entry in enumerate(severe_entries):
        # Earlier (less severe) point gets subtle hatch; worst point is solid.
        is_worst = s_idx == n_sev - 1
        hatch = None if is_worst else "///"
        alpha = 0.95 if is_worst else 0.62
        edge = "white" if is_worst else "#374151"

        bias_sq_vals = np.asarray([float(entry["estimators"][k]["bias_sq"]) for k in bar_keys])
        var_vals = np.asarray([float(entry["estimators"][k]["variance"]) for k in bar_keys])
        totals = bias_sq_vals + var_vals
        max_mse = max(max_mse, float(np.max(totals)))

        ys = y_pos + offsets[s_idx]
        ax2.barh(
            ys,
            bias_sq_vals,
            height=bar_h * 0.92,
            color=_PALETTE["snips"],
            alpha=alpha,
            hatch=hatch,
            edgecolor=edge,
            linewidth=0.5,
            zorder=3,
        )
        ax2.barh(
            ys,
            var_vals,
            left=bias_sq_vals,
            height=bar_h * 0.92,
            color=_PALETTE["ips"],
            alpha=alpha,
            hatch=hatch,
            edgecolor=edge,
            linewidth=0.5,
            zorder=3,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([_pretty_estimator_label(k) for k in bar_keys], fontsize=8.5)
    ax2.set_xlim(left=0.0, right=max_mse * 1.12 if max_mse > 0 else 1.0)
    ax2.set_xlabel("Mean Squared Error (Bias² + Variance)", fontsize=9.5)
    sev_label = " & ".join(_format_p_min_tick(float(e["p_min"])) for e in severe_entries)
    ax2.set_title(
        f"2. Bias² vs. Variance ($p_{{\\min}}$ = {sev_label})",
        fontsize=11,
        fontweight="bold",
        pad=34,
    )
    ax2.grid(True, axis="x", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", labelsize=8)

    legend_handles = [
        Patch(facecolor=_PALETTE["snips"], edgecolor="white", label="Bias²"),
        Patch(facecolor=_PALETTE["ips"], edgecolor="white", label="Variance"),
    ]
    if n_sev == 2:
        p_less = _format_p_min_tick(float(severe_entries[0]["p_min"]))
        p_worst = _format_p_min_tick(float(severe_entries[1]["p_min"]))
        legend_handles.extend(
            [
                Patch(
                    facecolor="#D1D5DB",
                    edgecolor="#374151",
                    hatch="///",
                    label=f"$p_{{min}}$={p_less} (top)",
                ),
                Patch(
                    facecolor="#9CA3AF",
                    edgecolor="white",
                    label=f"$p_{{min}}$={p_worst} (bot.)",
                ),
            ]
        )
    ax2.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=False,
        fontsize=8,
        columnspacing=1.0,
        handlelength=1.5,
    )

    # --- Panel 3: Kish's ESS (%) and Mean Max Importance Weight vs p_min ---
    ess_pcts = np.asarray(
        [float(e["estimators"]["ips"]["mean_ess_pct"] or 0.0) for e in entries],
        dtype=np.float64,
    )
    max_ws = np.asarray(
        [max(float(e["estimators"]["ips"]["mean_max_weight"] or 1.0), 1e-6) for e in entries],
        dtype=np.float64,
    )

    ax3_r = ax3.twinx()
    line_ess = ax3.plot(
        p_mins,
        ess_pcts,
        color=_PALETTE["dr"],
        linestyle="-",
        marker="o",
        markersize=5.8,
        linewidth=2.2,
        label="Kish's ESS (%)",
        zorder=4,
    )
    ax3.axhline(25.0, color=_PALETTE["dr"], linestyle=":", linewidth=1.1, alpha=0.65, zorder=1)
    line_w = ax3_r.plot(
        p_mins,
        max_ws,
        color=_PALETTE["ips"],
        linestyle="--",
        marker="s",
        markersize=5.5,
        linewidth=2.1,
        label="Mean max weight (log)",
        zorder=3,
    )

    ax3.set_xscale("log")
    ax3.invert_xaxis()
    ax3.xaxis.set_major_locator(FixedLocator(p_mins.tolist()))
    ax3.xaxis.set_major_formatter(FixedFormatter(tick_labels))
    ax3.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    ax3.set_ylim(0.0, 105.0)
    ax3_r.set_yscale("log")
    ax3.set_xlabel("Minimum propensity floor ($p_{\\min}$, log scale; worse →)", fontsize=9.5)
    ax3.set_ylabel("Raw IPS Kish's ESS (%)", fontsize=9.5, color=_PALETTE["dr"])
    ax3_r.set_ylabel("Mean Max Importance Weight (log)", fontsize=9.5, color=_PALETTE["ips"])
    ax3.tick_params(axis="y", colors=_PALETTE["dr"])
    ax3_r.tick_params(axis="y", colors=_PALETTE["ips"])
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)
    ax3.spines["left"].set_color(_PALETTE["dr"])
    ax3_r.spines["left"].set_visible(False)
    ax3_r.spines["right"].set_color(_PALETTE["ips"])
    ax3.grid(True, which="major", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax3.set_title("3. ESS Collapse & Weight Explosion", fontsize=11, fontweight="bold", pad=34)

    if explosion_p is not None:
        ax3.axvline(
            float(explosion_p),
            color=_PALETTE["threshold"],
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
            zorder=1,
        )

    handles_3 = line_ess + line_w
    labels_3 = [h.get_label() for h in handles_3]
    ax3.legend(
        handles_3,
        labels_3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=False,
        fontsize=8,
        columnspacing=1.1,
        handlelength=2.0,
    )

    cfg = results.get("config", {})
    n_trials_hdr = cfg.get("n_trials", "?")
    n_rounds_hdr = cfg.get("n_rounds", "?")
    fig.suptitle(
        "Phase 5: Propensity Overlap Violation & OPE Variance Stress Test "
        f"({n_trials_hdr} trials × {n_rounds_hdr:,} rounds, binary reward)"
        if isinstance(n_rounds_hdr, int)
        else "Phase 5: Propensity Overlap Violation & OPE Variance Stress Test",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )

    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return out_path


def run_phase_5(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute Phase 5 stress test, persist metrics JSON and 3-panel PNG figure."""
    cfg = load_config() if config is None else config
    seed = int(cfg["seed"])
    set_global_seed(seed)

    dgp_cfg = cfg.get("synthetic_dgp", {})
    ope_cfg = cfg.get("ope", {})
    prof_cfg = cfg.get("profiling", {})

    p_min_grid = tuple(
        float(p) for p in dgp_cfg.get("p_min_sweep", [0.20, 0.10, 0.05, 0.02, 0.01, 0.005])
    )
    clip_thresholds = tuple(
        float(c) for c in ope_cfg.get("clip_thresholds", [5.0, 10.0, 20.0, 50.0])
    )
    dr_clip_threshold = 20.0 if 20.0 in clip_thresholds else float(clip_thresholds[-1])
    max_ram_gb = float(prof_cfg.get("max_ram_gb", 6.0))

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        results = run_overlap_stress_test(
            p_min_grid=p_min_grid,
            clip_thresholds=clip_thresholds,
            dr_clip_threshold=dr_clip_threshold,
            seed=seed,
        )
    tracker.assert_within_limit()

    metrics_rel = "reports/metrics_phase_5.json"
    figure_rel = "figures/phase5_overlap_stress_test.png"
    metrics_path = resolve_path(metrics_rel)
    figure_path = resolve_path(figure_rel)

    results["seed"] = int(seed)
    results["profiling"] = tracker.summary_dict()
    results["artifacts"] = {
        "metrics_json": Path(metrics_rel).as_posix(),
        "figure_png": Path(figure_rel).as_posix(),
    }

    save_json(results, metrics_path)
    plot_overlap_stress_test(results, figure_path)
    return results


if __name__ == "__main__":
    summary = run_phase_5()
    exp = summary["ips_explosion_threshold"]
    prof = summary["profiling"]
    base = summary["by_p_min"][0]
    worst = summary["by_p_min"][-1]
    base_ips = base["estimators"]["ips"]
    worst_ips = worst["estimators"]["ips"]
    print(f"Phase 5 complete in {prof['elapsed_s']:.2f}s | Peak RSS: {prof['peak_rss_mb']:.1f} MB")
    print(
        f"Baseline (p_min={base['p_min']:g}): IPS RMSE={base_ips['rmse']:.5f} "
        f"[{base_ips['rmse_ci_low']:.5f}, {base_ips['rmse_ci_high']:.5f}], "
        f"ESS={base_ips['mean_ess_pct']:.1f}%, max_w={base_ips['mean_max_weight']:.2f}"
    )
    print(
        f"Severe   (p_min={worst['p_min']:g}): IPS RMSE={worst_ips['rmse']:.5f} "
        f"[{worst_ips['rmse_ci_low']:.5f}, {worst_ips['rmse_ci_high']:.5f}], "
        f"ESS={worst_ips['mean_ess_pct']:.1f}%, max_w={worst_ips['mean_max_weight']:.2f}"
    )
    print(f"IPS explosion threshold: {exp['reason']}")
    print(f"Saved: {summary['artifacts']['metrics_json']}")
    print(f"Saved: {summary['artifacts']['figure_png']}")
