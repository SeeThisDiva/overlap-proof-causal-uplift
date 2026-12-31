"""Phase 7: Budgeted $100K campaign allocation simulator and vectorized sweep engine.

Compares targeting policies (Random, Conversion-Propensity, uplift meta-learners,
and oracle CATE) under a fixed monetary budget, per-user incentive cost, and
incremental order margin. Provides:
  - Scalar simulation with bootstrap 95% CIs and empirical/oracle sure-thing waste.
  - Vectorized O(n log n + B) prefix-sum budget sweep matching scalar output exactly.
  - Reproducible Phase 7 runner evaluating Synthetic DGP (and Criteo Uplift when
    available), saving metrics JSON and a 3-panel summary figure.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .config import load_config, resolve_path, resolve_project_root
from .utils import (
    PeakMemoryTracker,
    format_usd,
    format_usd_compact,
    save_json,
    validate_1d_finite,
    validate_binary_1d,
)

# Canonical column aliases for held-out prediction parquet files produced by Phases 2 & 6.
_TARGET_ALIASES: tuple[str, ...] = ("y", "outcome", "conversion")
_TREATMENT_ALIASES: tuple[str, ...] = ("t", "treatment")
_MU0_ALIASES: tuple[str, ...] = ("mu0_true", "mu0", "true_mu0")
_MU1_ALIASES: tuple[str, ...] = ("mu1_true", "mu1", "true_mu1")
_TAU_ALIASES: tuple[str, ...] = ("tau_true", "tau", "cate_true", "true_tau")

_STRATEGY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Conversion-Propensity",
        (
            "score_conversion",
            "conv_propensity",
            "propensity_conv",
            "p_conv",
            "conversion_propensity",
            "conv_score",
            "mu_conv",
            "pred_conv",
            "p_y1",
        ),
    ),
    ("S-Learner", ("score_s_learner", "s_learner", "tau_s", "pred_s", "s_pred", "uplift_s")),
    ("T-Learner", ("score_t_learner", "t_learner", "tau_t", "pred_t", "t_pred", "t_hat", "uplift_t")),
    ("X-Learner", ("score_x_learner", "x_learner", "tau_x", "pred_x", "x_pred", "uplift_x")),
    ("DR-Learner", ("score_dr_learner", "dr_learner", "tau_dr", "pred_dr", "dr_pred", "uplift_dr")),
)

_WASTED_SPEND_DEFINITION: str = (
    "Baseline-converter waste: E[Y(0)] * coupon_cost (includes untreated sure things and sleeping dogs)"
)


def _to_repo_relative_posix(path: Path) -> str:
    """Convert path under repo root to a portable relative POSIX string."""
    root = resolve_project_root().resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()

_UPLIFT_CANDIDATES: tuple[str, ...] = (
    "DR-Learner",
    "X-Learner",
    "T-Learner",
    "S-Learner",
)

# Display-ad sensitivity parameters for Criteo Uplift (~0.29% base conversion rate).
_CRITEO_DISPLAY_COST_USD: float = 0.20
_DEFAULT_SWEEP_BUDGETS_USD: np.ndarray = np.linspace(10_000.0, 250_000.0, 25)


def _validate_real_scalar(value: Any, name: str) -> float:
    """Validate that value is a finite real scalar (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_budget_params(
    total_budget_usd: float,
    coupon_cost_usd: float,
    incremental_margin_usd: float,
) -> tuple[float, float, float]:
    """Validate campaign budget, unit incentive cost, and incremental order margin.

    Rules:
      - ``total_budget_usd >= 0``
      - ``coupon_cost_usd > 0``
      - ``incremental_margin_usd >= 0``
      - All values must be finite real numbers (not bool/NaN/Inf).
    """
    budget = _validate_real_scalar(total_budget_usd, "total_budget_usd")
    cost = _validate_real_scalar(coupon_cost_usd, "coupon_cost_usd")
    margin = _validate_real_scalar(incremental_margin_usd, "incremental_margin_usd")

    if budget < 0.0:
        raise ValueError(f"total_budget_usd must be >= 0, got {budget}")
    if cost <= 0.0:
        raise ValueError(f"coupon_cost_usd must be > 0, got {cost}")
    if margin < 0.0:
        raise ValueError(f"incremental_margin_usd must be >= 0, got {margin}")

    return budget, cost, margin


def _compute_max_users(
    total_budget_usd: float,
    coupon_cost_usd: float,
    n_max: int | None = None,
) -> int:
    """Compute max affordable integer users with spend strictly <= total_budget_usd."""
    if total_budget_usd <= 0.0 or (n_max is not None and n_max <= 0):
        return 0
    if n_max is not None and (total_budget_usd / float(n_max)) >= coupon_cost_usd:
        return int(n_max)
    k = int(math.floor(total_budget_usd / coupon_cost_usd))
    if n_max is not None and k > n_max:
        k = int(n_max)
    while k > 0 and k * coupon_cost_usd > total_budget_usd:
        k -= 1
    return max(0, k)


def _compute_max_users_vec(
    budgets_arr: np.ndarray,
    coupon_cost_usd: float,
    n_max: int | None = None,
) -> np.ndarray:
    """Vectorized counterpart to _compute_max_users without float64->int64 overflow."""
    k_arr = np.zeros(budgets_arr.shape, dtype=np.int64)
    if budgets_arr.size == 0 or (n_max is not None and n_max <= 0):
        return k_arr

    pos = budgets_arr > 0.0
    if n_max is not None:
        at_cap = pos & ((budgets_arr / float(n_max)) >= coupon_cost_usd)
        k_arr[at_cap] = int(n_max)
        rem = pos & (~at_cap)
    else:
        rem = pos

    if np.any(rem):
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.floor(budgets_arr[rem] / coupon_cost_usd)
        k_arr[rem] = raw.astype(np.int64)
        k_arr[rem] = np.maximum(k_arr[rem], 0)
        if n_max is not None:
            k_arr[rem] = np.minimum(k_arr[rem], int(n_max))

    over = (k_arr > 0) & (k_arr.astype(np.float64) * coupon_cost_usd > budgets_arr)
    while np.any(over):
        k_arr = np.where(over, k_arr - 1, k_arr)
        over = (k_arr > 0) & (k_arr.astype(np.float64) * coupon_cost_usd > budgets_arr)
    return k_arr


def _prefix_sum_last(arr: np.ndarray) -> float:
    """Return final value of sequential float64 cumsum for exact sweep parity."""
    if arr.size == 0:
        return 0.0
    return float(np.cumsum(arr, dtype=np.float64)[-1])


def _bootstrap_ci(vals: list[float], alpha: float) -> tuple[float | None, float | None, float | None]:
    """Return (ci_low, ci_high, std) from bootstrap draws; (None, None, None) if empty."""
    if not vals:
        return None, None, None
    arr = np.asarray(vals, dtype=np.float64)
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    lo, hi = np.percentile(arr, [lo_q, hi_q])
    if arr.size <= 1:
        std = 0.0
    else:
        scale = float(np.max(np.abs(arr)))
        if scale > 0.0 and math.isfinite(scale):
            std = float(np.std(arr / scale, ddof=1) * scale)
        else:
            std = 0.0
    return float(lo), float(hi), std


def _compute_segment_breakdown(
    mu0_sel: np.ndarray,
    tau_sel: np.ndarray,
) -> dict[str, float]:
    """Decompose targeted cohort into expected potential-outcome segments.

    Uses monotonic coupling on clipped probabilities ``mu0 = clip(mu0_true, 0, 1)``
    and ``mu1 = clip(mu0_true + tau_true, 0, 1)`` so masses are non-negative and
    sum exactly to 100%:
      - Sure Things:  min(mu0, mu1)      [convert either way]
      - Persuadables: max(mu1 - mu0, 0)  [convert only if treated]
      - Sleeping Dogs: max(mu0 - mu1, 0) [harmed by treatment]
      - Lost Causes:  1 - max(mu0, mu1)  [do not convert either way]
    """
    n_sel = int(mu0_sel.size)
    if n_sel == 0:
        return {
            "sure_things_pct": 0.0,
            "persuadables_pct": 0.0,
            "lost_causes_pct": 0.0,
            "sleeping_dogs_pct": 0.0,
            "sure_things_expected": 0.0,
            "persuadables_expected": 0.0,
            "lost_causes_expected": 0.0,
            "sleeping_dogs_expected": 0.0,
        }

    mu0_c = np.clip(mu0_sel, 0.0, 1.0)
    mu1_c = np.clip(mu0_sel + tau_sel, 0.0, 1.0)
    p_sure = np.minimum(mu0_c, mu1_c)
    p_pers = np.maximum(mu1_c - mu0_c, 0.0)
    p_sleep = np.maximum(mu0_c - mu1_c, 0.0)
    p_lost = np.maximum(1.0 - np.maximum(mu0_c, mu1_c), 0.0)

    return {
        "sure_things_pct": float(100.0 * np.mean(p_sure)),
        "persuadables_pct": float(100.0 * np.mean(p_pers)),
        "lost_causes_pct": float(100.0 * np.mean(p_lost)),
        "sleeping_dogs_pct": float(100.0 * np.mean(p_sleep)),
        "sure_things_expected": float(np.sum(p_sure)),
        "persuadables_expected": float(np.sum(p_pers)),
        "lost_causes_expected": float(np.sum(p_lost)),
        "sleeping_dogs_expected": float(np.sum(p_sleep)),
    }


def simulate_campaign_policy(
    scores: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    total_budget_usd: float = 100_000.0,
    coupon_cost_usd: float = 15.0,
    incremental_margin_usd: float = 180.0,
    stop_at_breakeven: bool = False,
    mu0_true: np.ndarray | None = None,
    tau_true: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a single budgeted campaign targeting policy with bootstrap 95% CIs.

    Ranking is strictly deterministic via ``np.argsort(-scores, kind="mergesort")``
    (descending by score, preserving input order on ties). For a Random baseline,
    pass seeded Uniform scores (e.g., ``rng.uniform(0, 1, size=n)``) rather than
    constant scores; constant scores deterministically select the first ``max_users``
    rows.

    When ``stop_at_breakeven=True``:
      - If ``incremental_margin_usd > 0``, only candidates with
        ``scores > coupon_cost_usd / incremental_margin_usd`` are eligible.
      - If ``incremental_margin_usd == 0``, zero users are selected because no
        finite uplift breaks even against a strictly positive coupon cost.

    Args:
        scores: 1D finite ranking scores (predicted uplift, propensity, or random).
        y: 1D finite observed outcomes.
        t: 1D binary treatment assignments in ``{0, 1}``.
        total_budget_usd: Maximum campaign spend in USD (``>= 0``).
        coupon_cost_usd: Cost per targeted user in USD (``> 0``).
        incremental_margin_usd: Gross margin per incremental conversion in USD (``>= 0``).
        stop_at_breakeven: Whether to stop targeting once score <= break-even lift.
        mu0_true: Optional true control conversion probability ``E[Y(0) | X]``.
        tau_true: Optional true CATE ``E[Y(1) - Y(0) | X]``.
        n_bootstrap: Number of bootstrap resamples over the targeted cohort (``>= 20``).
        alpha: Significance level for two-sided CI in ``(0, 1)``.
        seed: Fixed integer RNG seed for bootstrap resampling.

    Returns:
        Dictionary containing targeting counts, spend, empirical RCT estimates,
        optional oracle counterfactual metrics, sure-thing waste (both empirical
        and oracle when available), segment breakdown (when both ``mu0_true`` and
        ``tau_true`` are provided), and bootstrap CIs.
    """
    budget, cost, margin = _validate_budget_params(
        total_budget_usd=total_budget_usd,
        coupon_cost_usd=coupon_cost_usd,
        incremental_margin_usd=incremental_margin_usd,
    )

    scores_arr = validate_1d_finite(scores, "scores", allow_empty=False)
    y_arr = validate_1d_finite(y, "y", allow_empty=False)
    t_arr = validate_binary_1d(t, "t")

    n = int(scores_arr.size)
    if y_arr.size != n or t_arr.size != n:
        raise ValueError(
            f"scores, y, and t must have equal lengths; got {n}, {y_arr.size}, {t_arr.size}"
        )

    mu0_arr: np.ndarray | None = None
    if mu0_true is not None:
        mu0_arr = validate_1d_finite(mu0_true, "mu0_true", allow_empty=False)
        if mu0_arr.size != n:
            raise ValueError(f"mu0_true length {mu0_arr.size} must match scores length {n}")

    tau_arr: np.ndarray | None = None
    if tau_true is not None:
        tau_arr = validate_1d_finite(tau_true, "tau_true", allow_empty=False)
        if tau_arr.size != n:
            raise ValueError(f"tau_true length {tau_arr.size} must match scores length {n}")

    if isinstance(n_bootstrap, (bool, np.bool_)) or not isinstance(n_bootstrap, (int, np.integer)):
        raise ValueError(f"n_bootstrap must be an integer >= 20, got {n_bootstrap!r}")
    n_boot = int(n_bootstrap)
    if n_boot < 20:
        raise ValueError(f"n_bootstrap must be >= 20, got {n_boot}")

    alpha_val = _validate_real_scalar(alpha, "alpha")
    if not (0.0 < alpha_val < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha_val}")

    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    seed_val = int(seed)

    max_users = _compute_max_users(budget, cost, n_max=n)
    breakeven_tau: float | None = float(cost / margin) if margin > 0.0 else None

    order = np.argsort(-scores_arr, kind="mergesort")
    if stop_at_breakeven:
        if margin == 0.0 or breakeven_tau is None:
            sel = np.empty(0, dtype=np.int64)
        else:
            eligible_mask = scores_arr[order] > breakeven_tau
            sel = order[eligible_mask][:max_users]
    else:
        sel = order[:max_users]

    n_targeted = int(sel.size)
    if n_targeted == 0:
        segment_breakdown = (
            _compute_segment_breakdown(np.empty(0), np.empty(0))
            if (mu0_arr is not None and tau_arr is not None)
            else None
        )
        return {
            "total_budget_usd": budget,
            "coupon_cost_usd": cost,
            "incremental_margin_usd": margin,
            "stop_at_breakeven": bool(stop_at_breakeven),
            "breakeven_tau": breakeven_tau,
            "total_population": n,
            "max_users_affordable": int(max_users),
            "n_targeted": 0,
            "pct_targeted": 0.0,
            "spend_usd": 0.0,
            "utilization_pct": 0.0,
            "n_treated": 0,
            "n_control": 0,
            "has_both_arms": False,
            "p1_hat": 0.0,
            "p0_hat": 0.0,
            "lift_hat": 0.0,
            "inc_conv": 0.0,
            "gross_revenue_usd": 0.0,
            "net_profit_usd": 0.0,
            "roi_pct": 0.0,
            "wasted_sure_things_emp_usd": 0.0,
            "wasted_sure_things_oracle_usd": 0.0 if mu0_arr is not None else None,
            "wasted_spend_sure_things_usd": 0.0,
            "wasted_spend_sure_things_source": "oracle" if mu0_arr is not None else "empirical",
            "wasted_spend_definition": _WASTED_SPEND_DEFINITION,
            "sure_things_targeted_emp_pct": 0.0,
            "sure_things_targeted_pct": 0.0 if mu0_arr is not None else None,
            "inc_conv_oracle": 0.0 if tau_arr is not None else None,
            "net_profit_oracle_usd": 0.0 if tau_arr is not None else None,
            "roi_oracle_pct": 0.0 if tau_arr is not None else None,
            "sleeping_dogs_targeted": 0 if tau_arr is not None else None,
            "sleeping_dogs_targeted_pct": 0.0 if tau_arr is not None else None,
            "segment_breakdown": segment_breakdown,
            "inc_conv_ci_low": 0.0,
            "inc_conv_ci_high": 0.0,
            "inc_conv_std": 0.0,
            "net_profit_usd_ci_low": 0.0,
            "net_profit_usd_ci_high": 0.0,
            "net_profit_usd_std": 0.0,
            "roi_pct_ci_low": 0.0,
            "roi_pct_ci_high": 0.0,
            "roi_pct_std": 0.0,
            "wasted_sure_things_emp_usd_ci_low": 0.0,
            "wasted_sure_things_emp_usd_ci_high": 0.0,
            "wasted_sure_things_emp_usd_std": 0.0,
            "n_bootstrap": n_boot,
            "n_bootstrap_valid": 0,
            "alpha": alpha_val,
            "seed": seed_val,
        }

    spend_usd = float(n_targeted * cost)
    utilization_pct = float(100.0 * spend_usd / budget) if budget > 0.0 else 0.0
    pct_targeted = float(100.0 * n_targeted / n)

    y_s = y_arr[sel]
    t_s = t_arr[sel]
    t_mask = t_s == 1
    c_mask = ~t_mask
    n_t = int(np.count_nonzero(t_mask))
    n_c = int(n_targeted - n_t)
    has_both_arms = (n_t > 0) and (n_c > 0)

    # Use sequential cumsum so scalar output agrees bit-for-bit with the sweep engine.
    sum_y1 = _prefix_sum_last(y_s * t_mask)
    sum_y0 = _prefix_sum_last(y_s * c_mask)
    p1_hat = float(sum_y1 / n_t) if n_t > 0 else 0.0
    p0_hat = float(sum_y0 / n_c) if n_c > 0 else 0.0

    if has_both_arms:
        lift_hat = float(p1_hat - p0_hat)
        inc_conv = float(n_targeted * lift_hat)
    else:
        lift_hat = 0.0
        inc_conv = 0.0

    gross_revenue_usd = float(inc_conv * margin)
    net_profit_usd = float(gross_revenue_usd - spend_usd)
    roi_pct = float(100.0 * net_profit_usd / spend_usd) if spend_usd > 0.0 else 0.0
    wasted_sure_things_emp_usd = float(cost * n_targeted * p0_hat)

    wasted_sure_things_oracle_usd: float | None = None
    sure_things_targeted_pct: float | None = None
    if mu0_arr is not None:
        sum_mu0 = _prefix_sum_last(mu0_arr[sel])
        wasted_sure_things_oracle_usd = float(cost * sum_mu0)
        sure_things_targeted_pct = float(100.0 * (sum_mu0 / n_targeted))

    inc_conv_oracle: float | None = None
    net_profit_oracle_usd: float | None = None
    roi_oracle_pct: float | None = None
    sleeping_dogs_targeted: int | None = None
    sleeping_dogs_targeted_pct: float | None = None
    if tau_arr is not None:
        tau_sel = tau_arr[sel]
        inc_conv_oracle = _prefix_sum_last(tau_sel)
        net_profit_oracle_usd = float(inc_conv_oracle * margin - spend_usd)
        roi_oracle_pct = (
            float(100.0 * net_profit_oracle_usd / spend_usd) if spend_usd > 0.0 else 0.0
        )
        sleeping_dogs_targeted = int(np.count_nonzero(tau_sel < 0.0))
        sleeping_dogs_targeted_pct = float(100.0 * sleeping_dogs_targeted / n_targeted)

    segment_breakdown = (
        _compute_segment_breakdown(mu0_arr[sel], tau_arr[sel])
        if (mu0_arr is not None and tau_arr is not None)
        else None
    )

    if wasted_sure_things_oracle_usd is not None:
        wasted_primary = wasted_sure_things_oracle_usd
        wasted_source = "oracle"
    else:
        wasted_primary = wasted_sure_things_emp_usd
        wasted_source = "empirical"

    # Non-parametric bootstrap over the targeted cohort (skipping single-arm draws).
    boot_inc: list[float] = []
    boot_prof: list[float] = []
    boot_roi: list[float] = []
    boot_waste: list[float] = []
    if has_both_arms:
        rng = np.random.default_rng(seed_val)
        for _ in range(n_boot):
            idx = rng.integers(0, n_targeted, size=n_targeted)
            y_b = y_s[idx]
            t_b = t_mask[idx]
            n_tb = int(np.count_nonzero(t_b))
            n_cb = n_targeted - n_tb
            if n_tb == 0 or n_cb == 0:
                continue
            p1_b = float(np.mean(y_b[t_b]))
            p0_b = float(np.mean(y_b[~t_b]))
            inc_b = n_targeted * (p1_b - p0_b)
            prof_b = inc_b * margin - spend_usd
            roi_b = 100.0 * prof_b / spend_usd if spend_usd > 0.0 else 0.0
            waste_b = cost * n_targeted * p0_b
            boot_inc.append(float(inc_b))
            boot_prof.append(float(prof_b))
            boot_roi.append(float(roi_b))
            boot_waste.append(float(waste_b))

    inc_lo, inc_hi, inc_std = _bootstrap_ci(boot_inc, alpha_val)
    prof_lo, prof_hi, prof_std = _bootstrap_ci(boot_prof, alpha_val)
    roi_lo, roi_hi, roi_std = _bootstrap_ci(boot_roi, alpha_val)
    waste_lo, waste_hi, waste_std = _bootstrap_ci(boot_waste, alpha_val)

    return {
        "total_budget_usd": budget,
        "coupon_cost_usd": cost,
        "incremental_margin_usd": margin,
        "stop_at_breakeven": bool(stop_at_breakeven),
        "breakeven_tau": breakeven_tau,
        "total_population": n,
        "max_users_affordable": int(max_users),
        "n_targeted": n_targeted,
        "pct_targeted": pct_targeted,
        "spend_usd": spend_usd,
        "utilization_pct": utilization_pct,
        "n_treated": n_t,
        "n_control": n_c,
        "has_both_arms": has_both_arms,
        "p1_hat": p1_hat,
        "p0_hat": p0_hat,
        "lift_hat": lift_hat,
        "inc_conv": inc_conv,
        "gross_revenue_usd": gross_revenue_usd,
        "net_profit_usd": net_profit_usd,
        "roi_pct": roi_pct,
        "wasted_sure_things_emp_usd": wasted_sure_things_emp_usd,
        "wasted_sure_things_oracle_usd": wasted_sure_things_oracle_usd,
        "wasted_spend_sure_things_usd": wasted_primary,
        "wasted_spend_sure_things_source": wasted_source,
        "wasted_spend_definition": _WASTED_SPEND_DEFINITION,
        "sure_things_targeted_emp_pct": float(100.0 * p0_hat),
        "sure_things_targeted_pct": sure_things_targeted_pct,
        "inc_conv_oracle": inc_conv_oracle,
        "net_profit_oracle_usd": net_profit_oracle_usd,
        "roi_oracle_pct": roi_oracle_pct,
        "sleeping_dogs_targeted": sleeping_dogs_targeted,
        "sleeping_dogs_targeted_pct": sleeping_dogs_targeted_pct,
        "segment_breakdown": segment_breakdown,
        "inc_conv_ci_low": inc_lo,
        "inc_conv_ci_high": inc_hi,
        "inc_conv_std": inc_std,
        "net_profit_usd_ci_low": prof_lo,
        "net_profit_usd_ci_high": prof_hi,
        "net_profit_usd_std": prof_std,
        "roi_pct_ci_low": roi_lo,
        "roi_pct_ci_high": roi_hi,
        "roi_pct_std": roi_std,
        "wasted_sure_things_emp_usd_ci_low": waste_lo,
        "wasted_sure_things_emp_usd_ci_high": waste_hi,
        "wasted_sure_things_emp_usd_std": waste_std,
        "n_bootstrap": n_boot,
        "n_bootstrap_valid": len(boot_inc),
        "alpha": alpha_val,
        "seed": seed_val,
    }


def compute_budget_sweep_curve(
    strategies_scores: dict[str, np.ndarray],
    y: np.ndarray,
    t: np.ndarray,
    budgets_usd: np.ndarray | list[float],
    coupon_cost_usd: float = 15.0,
    incremental_margin_usd: float = 180.0,
    mu0_true: np.ndarray | None = None,
    tau_true: np.ndarray | None = None,
    stop_at_breakeven: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute vectorized budget-sweep ROI curves via O(n log n) prefix sums.

    Sorts each strategy once via stable ``mergesort``, computes sequential float64
    prefix sums, and resolves all budget levels in ``O(len(budgets_usd))`` time.
    Output matches ``simulate_campaign_policy`` point-for-point (``atol=1e-9``).

    Args:
        strategies_scores: Non-empty mapping of strategy label to 1D finite scores.
        y: 1D finite observed outcomes.
        t: 1D binary treatment assignments in ``{0, 1}``.
        budgets_usd: Non-empty 1D sequence of non-negative budget values in USD.
        coupon_cost_usd: Cost per targeted user in USD (``> 0``).
        incremental_margin_usd: Gross margin per incremental conversion in USD (``>= 0``).
        mu0_true: Optional true control conversion probability ``E[Y(0) | X]``.
        tau_true: Optional true CATE ``E[Y(1) - Y(0) | X]``.
        stop_at_breakeven: Whether to cap selection at ``scores > cost / margin``.

    Returns:
        Dictionary mapping each strategy name to a dict of NumPy arrays covering
        ``budgets_usd``, ``n_targeted``, ``spend_usd``, ``inc_conv``, ``net_profit_usd``,
        ``roi_pct``, ``wasted_spend_sure_things_usd``, ``wasted_sure_things_emp_usd``,
        and optional oracle arrays when ``mu0_true`` / ``tau_true`` are provided.
    """
    if not isinstance(strategies_scores, dict) or not strategies_scores:
        raise ValueError("strategies_scores must be a non-empty dict of strategy -> 1D scores")

    _, cost, margin = _validate_budget_params(
        total_budget_usd=0.0,
        coupon_cost_usd=coupon_cost_usd,
        incremental_margin_usd=incremental_margin_usd,
    )

    y_arr = validate_1d_finite(y, "y", allow_empty=False)
    t_arr = validate_binary_1d(t, "t")
    n = int(y_arr.size)
    if t_arr.size != n:
        raise ValueError(f"y and t must have equal lengths; got {n} and {t_arr.size}")

    budgets_arr = validate_1d_finite(budgets_usd, "budgets_usd", allow_empty=False)
    if np.any(budgets_arr < 0.0):
        raise ValueError(
            f"All budgets_usd must be >= 0, got min={float(np.min(budgets_arr))}"
        )

    mu0_arr: np.ndarray | None = None
    if mu0_true is not None:
        mu0_arr = validate_1d_finite(mu0_true, "mu0_true", allow_empty=False)
        if mu0_arr.size != n:
            raise ValueError(f"mu0_true length {mu0_arr.size} must match y length {n}")

    tau_arr: np.ndarray | None = None
    if tau_true is not None:
        tau_arr = validate_1d_finite(tau_true, "tau_true", allow_empty=False)
        if tau_arr.size != n:
            raise ValueError(f"tau_true length {tau_arr.size} must match y length {n}")

    raw_k = _compute_max_users_vec(budgets_arr, cost, n_max=n)
    m = int(budgets_arr.size)
    breakeven_tau: float | None = float(cost / margin) if margin > 0.0 else None

    results: dict[str, dict[str, np.ndarray]] = {}
    for name, raw_scores in strategies_scores.items():
        scores_arr = validate_1d_finite(raw_scores, f"strategies_scores[{name!r}]", allow_empty=False)
        if scores_arr.size != n:
            raise ValueError(
                f"strategies_scores[{name!r}] length {scores_arr.size} must match y length {n}"
            )

        order = np.argsort(-scores_arr, kind="mergesort")
        sorted_scores = scores_arr[order]
        sorted_y = y_arr[order]
        sorted_t = t_arr[order]
        is_t = sorted_t == 1
        is_c = ~is_t

        cum_nt = np.cumsum(is_t, dtype=np.int64)
        cum_nc = np.cumsum(is_c, dtype=np.int64)
        cum_y1 = np.cumsum(sorted_y * is_t, dtype=np.float64)
        cum_y0 = np.cumsum(sorted_y * is_c, dtype=np.float64)

        cap = n
        if stop_at_breakeven:
            if margin == 0.0 or breakeven_tau is None:
                cap = 0
            else:
                cap = int(np.count_nonzero(sorted_scores > breakeven_tau))

        k_arr = np.minimum(raw_k, cap)
        spend_usd = k_arr.astype(np.float64) * cost
        inc_conv = np.zeros(m, dtype=np.float64)
        net_profit_usd = np.zeros(m, dtype=np.float64)
        roi_pct = np.zeros(m, dtype=np.float64)
        wasted_emp = np.zeros(m, dtype=np.float64)
        wasted_oracle = np.zeros(m, dtype=np.float64) if mu0_arr is not None else None
        inc_oracle = np.zeros(m, dtype=np.float64) if tau_arr is not None else None
        profit_oracle = np.zeros(m, dtype=np.float64) if tau_arr is not None else None
        roi_oracle = np.zeros(m, dtype=np.float64) if tau_arr is not None else None

        pos = k_arr > 0
        if np.any(pos):
            idx = k_arr[pos] - 1
            nt = cum_nt[idx]
            nc = cum_nc[idx]
            sy1 = cum_y1[idx]
            sy0 = cum_y0[idx]
            both = (nt > 0) & (nc > 0)

            p1 = np.zeros_like(sy1)
            p0 = np.zeros_like(sy0)
            np.divide(sy1, nt, out=p1, where=nt > 0)
            np.divide(sy0, nc, out=p0, where=nc > 0)

            lift = np.where(both, p1 - p0, 0.0)
            k_pos = k_arr[pos].astype(np.float64)
            spend_pos = spend_usd[pos]
            inc_pos = k_pos * lift
            prof_pos = inc_pos * margin - spend_pos
            roi_pos = np.zeros_like(prof_pos)
            np.divide(100.0 * prof_pos, spend_pos, out=roi_pos, where=spend_pos > 0.0)

            inc_conv[pos] = inc_pos
            net_profit_usd[pos] = prof_pos
            roi_pct[pos] = roi_pos
            wasted_emp[pos] = cost * k_pos * p0

            if wasted_oracle is not None and mu0_arr is not None:
                cum_mu0 = np.cumsum(mu0_arr[order], dtype=np.float64)
                wasted_oracle[pos] = cost * cum_mu0[idx]

            if (
                inc_oracle is not None
                and profit_oracle is not None
                and roi_oracle is not None
                and tau_arr is not None
            ):
                cum_tau = np.cumsum(tau_arr[order], dtype=np.float64)
                inc_o_pos = cum_tau[idx]
                prof_o_pos = inc_o_pos * margin - spend_pos
                roi_o_pos = np.zeros_like(prof_o_pos)
                np.divide(100.0 * prof_o_pos, spend_pos, out=roi_o_pos, where=spend_pos > 0.0)
                inc_oracle[pos] = inc_o_pos
                profit_oracle[pos] = prof_o_pos
                roi_oracle[pos] = roi_o_pos

        entry: dict[str, np.ndarray] = {
            "budgets_usd": budgets_arr.copy(),
            "n_targeted": k_arr,
            "spend_usd": spend_usd,
            "inc_conv": inc_conv,
            "net_profit_usd": net_profit_usd,
            "roi_pct": roi_pct,
            "wasted_sure_things_emp_usd": wasted_emp,
            "wasted_spend_sure_things_usd": wasted_oracle if wasted_oracle is not None else wasted_emp,
        }
        if wasted_oracle is not None:
            entry["wasted_sure_things_oracle_usd"] = wasted_oracle
        if inc_oracle is not None and profit_oracle is not None and roi_oracle is not None:
            entry["inc_conv_oracle"] = inc_oracle
            entry["net_profit_oracle_usd"] = profit_oracle
            entry["roi_oracle_pct"] = roi_oracle
        results[name] = entry

    return results


def _find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    """Return the first matching column name from aliases, or None."""
    col_set = set(columns)
    for alias in aliases:
        if alias in col_set:
            return alias
    return None


def _load_predictions_parquet(
    path: Path,
    seed: int,
    include_oracle: bool = True,
) -> tuple[
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, str],
]:
    """Load held-out predictions parquet and map available strategy columns."""
    df = pl.read_parquet(path)
    cols = df.columns

    y_col = _find_column(cols, _TARGET_ALIASES)
    t_col = _find_column(cols, _TREATMENT_ALIASES)
    if y_col is None or t_col is None:
        raise ValueError(
            f"Parquet {path} missing required outcome/treatment columns "
            f"(expected aliases {_TARGET_ALIASES} and {_TREATMENT_ALIASES}; got {cols})"
        )

    y = df.get_column(y_col).to_numpy().astype(np.float64, copy=False)
    t = df.get_column(t_col).to_numpy().astype(np.int64, copy=False)
    n = int(y.size)

    mu0_true: np.ndarray | None = None
    tau_true: np.ndarray | None = None
    col_map: dict[str, str] = {"y": y_col, "t": t_col}
    if include_oracle:
        mu0_col = _find_column(cols, _MU0_ALIASES)
        mu1_col = _find_column(cols, _MU1_ALIASES)
        tau_col = _find_column(cols, _TAU_ALIASES)
        if mu0_col is not None:
            mu0_true = df.get_column(mu0_col).to_numpy().astype(np.float64, copy=False)
            col_map["mu0_true"] = mu0_col
        if tau_col is not None:
            tau_true = df.get_column(tau_col).to_numpy().astype(np.float64, copy=False)
            col_map["tau_true"] = tau_col
        elif mu0_col is not None and mu1_col is not None and mu0_true is not None:
            mu1_arr = df.get_column(mu1_col).to_numpy().astype(np.float64, copy=False)
            tau_true = mu1_arr - mu0_true
            col_map["mu1_true"] = mu1_col

    rng = np.random.default_rng(seed)
    strategies: dict[str, np.ndarray] = {"Random": rng.uniform(0.0, 1.0, size=n)}
    for label, aliases in _STRATEGY_ALIASES:
        found = _find_column(cols, aliases)
        if found is not None:
            strategies[label] = df.get_column(found).to_numpy().astype(np.float64, copy=False)
            col_map[label] = found
        else:
            warnings.warn(
                f"Column for strategy '{label}' not found in {path.name}; skipping.",
                stacklevel=2,
            )

    if len(strategies) <= 1:
        raise ValueError(
            f"No model prediction columns found in {path} (available columns: {cols})"
        )

    if tau_true is not None:
        strategies["Oracle"] = tau_true

    return strategies, y, t, mu0_true, tau_true, col_map


def _compute_headline_delta(
    uplift_label: str,
    uplift_res: dict[str, Any],
    conv_res: dict[str, Any],
    use_oracle: bool,
) -> dict[str, Any]:
    """Compute profit delta and sure-thing waste reduction vs Conversion-Propensity."""
    if use_oracle and uplift_res.get("net_profit_oracle_usd") is not None:
        u_prof = float(uplift_res["net_profit_oracle_usd"])
        c_prof = float(conv_res["net_profit_oracle_usd"])
        basis = "oracle"
    else:
        u_prof = float(uplift_res["net_profit_usd"])
        c_prof = float(conv_res["net_profit_usd"])
        basis = "empirical"

    if use_oracle and uplift_res.get("wasted_sure_things_oracle_usd") is not None:
        u_waste = float(uplift_res["wasted_sure_things_oracle_usd"])
        c_waste = float(conv_res["wasted_sure_things_oracle_usd"])
    else:
        u_waste = float(uplift_res["wasted_sure_things_emp_usd"])
        c_waste = float(conv_res["wasted_sure_things_emp_usd"])

    abs_profit_delta = u_prof - c_prof
    pct_profit_gain: float | None = None
    if c_prof > 0.0:
        pct_profit_gain = 100.0 * abs_profit_delta / c_prof
        profit_phrase = f"{pct_profit_gain:+.1f}% incremental profit ({format_usd_compact(abs_profit_delta, signed=True)})"
    elif c_prof < 0.0:
        profit_phrase = (
            f"profit shift {format_usd_compact(abs_profit_delta, signed=True)} "
            f"(from {format_usd_compact(c_prof)} to {format_usd_compact(u_prof)})"
        )
    else:
        profit_phrase = f"profit shift {format_usd_compact(abs_profit_delta, signed=True)} from $0 baseline"

    abs_waste_cut = c_waste - u_waste
    pct_waste_cut: float | None = 100.0 * abs_waste_cut / c_waste if c_waste > 0.0 else None
    waste_phrase = (
        f"cut wasted spend on 'sure things' by {pct_waste_cut:.1f}% "
        f"({format_usd_compact(abs_waste_cut)} saved)"
        if pct_waste_cut is not None
        else "sure-thing waste baseline was $0"
    )

    return {
        "basis": basis,
        "uplift_strategy": uplift_label,
        "baseline_strategy": "Conversion-Propensity",
        "uplift_profit_usd": u_prof,
        "baseline_profit_usd": c_prof,
        "abs_profit_delta_usd": abs_profit_delta,
        "pct_profit_gain": pct_profit_gain,
        "uplift_wasted_sure_things_usd": u_waste,
        "baseline_wasted_sure_things_usd": c_waste,
        "abs_waste_cut_usd": abs_waste_cut,
        "pct_waste_cut": pct_waste_cut,
        "summary": f"{uplift_label} ({basis}): {profit_phrase} and {waste_phrase} vs Conversion-Propensity.",
    }


def _evaluate_population(
    strategies: dict[str, np.ndarray],
    y: np.ndarray,
    t: np.ndarray,
    total_budget_usd: float,
    coupon_cost_usd: float,
    incremental_margin_usd: float,
    n_bootstrap: int,
    alpha: float,
    seed: int,
    sweep_budgets_usd: np.ndarray,
    mu0_true: np.ndarray | None = None,
    tau_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run point-budget simulation, break-even variant, deltas, and sweep curves."""
    at_budget: dict[str, dict[str, Any]] = {}
    for name, scores in strategies.items():
        at_budget[name] = simulate_campaign_policy(
            scores=scores,
            y=y,
            t=t,
            total_budget_usd=total_budget_usd,
            coupon_cost_usd=coupon_cost_usd,
            incremental_margin_usd=incremental_margin_usd,
            stop_at_breakeven=False,
            mu0_true=mu0_true,
            tau_true=tau_true,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        )

    # Identify best learned uplift model (DR preferred on exact tie).
    available_uplift = [name for name in _UPLIFT_CANDIDATES if name in at_budget]
    profit_key = "net_profit_oracle_usd" if tau_true is not None else "net_profit_usd"
    best_uplift_name: str | None = None
    if available_uplift:
        best_uplift_name = max(available_uplift, key=lambda k: float(at_budget[k][profit_key]))

    # Evaluate break-even stopping policy on DR-Learner (or best uplift learner if DR missing).
    be_base_name = "DR-Learner" if "DR-Learner" in strategies else best_uplift_name
    be_label: str | None = None
    if be_base_name is not None:
        be_label = f"{be_base_name} (Break-Even)"
        at_budget[be_label] = simulate_campaign_policy(
            scores=strategies[be_base_name],
            y=y,
            t=t,
            total_budget_usd=total_budget_usd,
            coupon_cost_usd=coupon_cost_usd,
            incremental_margin_usd=incremental_margin_usd,
            stop_at_breakeven=True,
            mu0_true=mu0_true,
            tau_true=tau_true,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        )

    sweep = compute_budget_sweep_curve(
        strategies_scores=strategies,
        y=y,
        t=t,
        budgets_usd=sweep_budgets_usd,
        coupon_cost_usd=coupon_cost_usd,
        incremental_margin_usd=incremental_margin_usd,
        mu0_true=mu0_true,
        tau_true=tau_true,
        stop_at_breakeven=False,
    )
    if be_base_name is not None and be_label is not None:
        be_sweep = compute_budget_sweep_curve(
            strategies_scores={be_label: strategies[be_base_name]},
            y=y,
            t=t,
            budgets_usd=sweep_budgets_usd,
            coupon_cost_usd=coupon_cost_usd,
            incremental_margin_usd=incremental_margin_usd,
            mu0_true=mu0_true,
            tau_true=tau_true,
            stop_at_breakeven=True,
        )
        sweep[be_label] = be_sweep[be_label]

    headline_deltas: dict[str, dict[str, Any]] = {}
    if "Conversion-Propensity" in at_budget:
        conv_res = at_budget["Conversion-Propensity"]
        use_oracle = (mu0_true is not None) and (tau_true is not None)
        for label in ("DR-Learner", be_label, best_uplift_name):
            if label is None or label not in at_budget:
                continue
            if label in headline_deltas:
                continue
            headline_deltas[label] = _compute_headline_delta(
                uplift_label=label,
                uplift_res=at_budget[label],
                conv_res=conv_res,
                use_oracle=use_oracle,
            )
            if use_oracle:
                headline_deltas[f"{label}_empirical"] = _compute_headline_delta(
                    uplift_label=label,
                    uplift_res=at_budget[label],
                    conv_res=conv_res,
                    use_oracle=False,
                )

    return {
        "economics": {
            "total_budget_usd": total_budget_usd,
            "coupon_cost_usd": coupon_cost_usd,
            "incremental_margin_usd": incremental_margin_usd,
            "breakeven_tau": float(coupon_cost_usd / incremental_margin_usd)
            if incremental_margin_usd > 0.0
            else None,
            "population_size": int(y.size),
            "base_conversion_rate": float(np.mean(y)),
            "treatment_rate": float(np.mean(t)),
        },
        "best_uplift_learner": best_uplift_name,
        "breakeven_policy_label": be_label,
        "at_budget": at_budget,
        "headline_deltas": headline_deltas,
        "sweep_curve": {
            name: {k: v.tolist() for k, v in arrays.items()}
            for name, arrays in sweep.items()
        },
    }


def _save_phase7_figure(
    syn_eval: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render and save the 3-panel Phase 7 ROI, waste, and segment figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.parse_math"] = False

    econ = syn_eval["economics"]
    total_budget = float(econ["total_budget_usd"])
    coupon_cost = float(econ["coupon_cost_usd"])
    margin = float(econ["incremental_margin_usd"])
    at_budget = syn_eval["at_budget"]
    sweep = syn_eval["sweep_curve"]
    deltas = syn_eval["headline_deltas"]
    has_oracle_profit = any(
        "net_profit_oracle_usd" in vals for vals in sweep.values()
    )
    profit_key = "net_profit_oracle_usd" if has_oracle_profit else "net_profit_usd"

    palette = {
        "Random": "#7F8C8D",
        "Conversion-Propensity": "#C0392B",
        "S-Learner": "#95A5A6",
        "T-Learner": "#E67E22",
        "X-Learner": "#2980B9",
        "DR-Learner": "#0E7C7B",
        "Oracle": "#1F2937",
    }
    be_label = syn_eval.get("breakeven_policy_label")
    if be_label:
        palette[be_label] = "#6C3483"

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # ── Panel 1: Net Incremental Profit vs Budget ($10K–$250K) ──
    ax1 = axes[0]
    for name, curve in sweep.items():
        budgets = np.asarray(curve["budgets_usd"], dtype=np.float64)
        profits = np.asarray(curve[profit_key], dtype=np.float64)
        color = palette.get(name, "#4B5563")
        is_oracle = name == "Oracle"
        is_highlight = name in ("DR-Learner", be_label, "Conversion-Propensity")
        ax1.plot(
            budgets,
            profits,
            label=name,
            color=color,
            linestyle="--" if is_oracle else ("-." if name == be_label else "-"),
            linewidth=2.4 if is_highlight else (2.0 if is_oracle else 1.5),
            alpha=0.95 if (is_highlight or is_oracle) else 0.72,
        )

    ax1.axhline(0.0, color="#6B7280", linestyle=":", linewidth=1.1)
    ax1.axvline(total_budget, color="#111827", linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(
        total_budget,
        0.96,
        f" {format_usd_compact(total_budget, decimals=0)} budget",
        transform=ax1.get_xaxis_transform(),
        fontsize=8.5,
        color="#111827",
        va="top",
        ha="left",
    )
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: format_usd_compact(x, decimals=0)))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: format_usd_compact(y, decimals=0)))
    ax1.set_xlabel("Campaign Budget (USD)", fontsize=10, fontweight="bold")
    ax1.set_ylabel(
        "Oracle Net Incremental Profit (USD)"
        if has_oracle_profit
        else "Empirical Net Incremental Profit (USD)",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_title("1. Net Incremental Profit vs Budget", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, color="#E5E7EB", linewidth=0.7)
    ax1.legend(loc="best", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ── Panel 2: Wasted Spend on "Sure Things" at $100K Budget ──
    ax2 = axes[1]
    order_names = list(at_budget.keys())
    waste_vals = np.asarray(
        [float(at_budget[n]["wasted_spend_sure_things_usd"]) for n in order_names],
        dtype=np.float64,
    )
    bar_colors = [palette.get(n, "#4B5563") for n in order_names]
    y_pos = np.arange(len(order_names))
    bars = ax2.barh(y_pos, waste_vals, color=bar_colors, height=0.62, edgecolor="none", alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(order_names, fontsize=8.8)
    ax2.invert_yaxis()
    max_waste = float(np.max(waste_vals)) if waste_vals.size else 1.0
    ax2.set_xlim(0.0, max_waste * 1.28 if max_waste > 0.0 else 1.0)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: format_usd_compact(x, decimals=0)))

    conv_waste = (
        float(at_budget["Conversion-Propensity"]["wasted_spend_sure_things_usd"])
        if "Conversion-Propensity" in at_budget
        else 0.0
    )
    for bar, name, val in zip(bars, order_names, waste_vals, strict=True):
        label_txt = format_usd_compact(val, decimals=1)
        if conv_waste > 0.0 and name in ("DR-Learner", be_label, "Oracle"):
            delta_pct = 100.0 * (val - conv_waste) / conv_waste
            label_txt += f" ({delta_pct:+.0f}%)" if abs(delta_pct) >= 0.5 else " (0%)"
        ax2.text(
            val + max_waste * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            label_txt,
            va="center",
            ha="left",
            fontsize=8.0,
            color="#111827",
        )

    waste_basis = (
        "Oracle E[Y(0)]"
        if at_budget[order_names[0]]["wasted_spend_sure_things_source"] == "oracle"
        else "Empirical p0"
    )
    ax2.set_xlabel(f"Wasted Spend on Sure Things ({waste_basis})", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"2. Sure-Thing Waste at {format_usd_compact(total_budget, decimals=0)} Budget",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, axis="x", color="#E5E7EB", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ── Panel 3: Targeted Population Segment Breakdown ──
    ax3 = axes[2]
    has_segments = all(at_budget[n].get("segment_breakdown") is not None for n in order_names)
    if has_segments:
        sure = np.asarray([at_budget[n]["segment_breakdown"]["sure_things_pct"] for n in order_names])
        pers = np.asarray([at_budget[n]["segment_breakdown"]["persuadables_pct"] for n in order_names])
        lost = np.asarray([at_budget[n]["segment_breakdown"]["lost_causes_pct"] for n in order_names])
        sleep = np.asarray([at_budget[n]["segment_breakdown"]["sleeping_dogs_pct"] for n in order_names])

        x_pos = np.arange(len(order_names))
        ax3.bar(x_pos, pers, color="#0E7C7B", label="Persuadables", width=0.62)
        ax3.bar(x_pos, sure, bottom=pers, color="#E07A5F", label="Sure Things (Waste)", width=0.62)
        ax3.bar(x_pos, lost, bottom=pers + sure, color="#CBD5E1", label="Lost Causes", width=0.62)
        ax3.bar(
            x_pos,
            sleep,
            bottom=pers + sure + lost,
            color="#7F1D1D",
            label="Sleeping Dogs",
            width=0.62,
        )
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(order_names, rotation=28, ha="right", fontsize=8.0)
        ax3.set_ylim(0.0, 100.0)
        ax3.set_ylabel("Share of Targeted Users (%)", fontsize=10, fontweight="bold")
        ax3.set_title(
            f"3. Targeted Segment Mix ({format_usd_compact(total_budget, decimals=0)} Budget)",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        ax3.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=2,
            fontsize=8.0,
            frameon=False,
        )
        ax3.grid(True, axis="y", color="#E5E7EB", linewidth=0.7)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
    else:
        ax3.axis("off")
        ax3.text(
            0.5,
            0.5,
            "Counterfactual segment mix unavailable\n(mu0_true / tau_true not provided).",
            ha="center",
            va="center",
            fontsize=10,
            color="#6B7280",
        )

    coupon_dec = 0 if coupon_cost == round(coupon_cost) else 2
    subtitle_parts = [
        f"Budget: {format_usd(total_budget)} ({format_usd_compact(total_budget, decimals=0)})",
        f"Coupon: {format_usd(coupon_cost, decimals=coupon_dec)}",
        f"Incremental Margin: {format_usd(margin)}",
    ]
    if econ["breakeven_tau"] is not None:
        subtitle_parts.append(f"Break-Even Lift: {100.0 * econ['breakeven_tau']:.2f}%")
    fig.suptitle(
        "Phase 7: Campaign Budget Allocation Simulator (Synthetic Counterfactual Test Set)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(0.5, 0.935, " | ".join(subtitle_parts), ha="center", fontsize=9.8, color="#374151")

    headline_key = be_label if (be_label and be_label in deltas) else "DR-Learner"
    footer_lines = [
        "Note: Panel 3 uses monotonic coupling on true potential-outcome probabilities: "
        "Sure Things = min(mu0, mu1), Persuadables = max(tau, 0), Sleeping Dogs = max(-tau, 0), Lost Causes = 1 - max(mu0, mu1)."
    ]
    if headline_key in deltas:
        footer_lines.insert(0, deltas[headline_key]["summary"])
    fig.text(0.5, 0.01, "\n".join(footer_lines), ha="center", va="bottom", fontsize=7.8, color="#4B5563")

    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.915))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return output_path


def run_phase_7(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute Phase 7 budgeted campaign simulation on Synthetic (and Criteo if present).

    Saves:
      - ``reports/metrics_phase_7.json``
      - ``figures/phase7_budget_simulator_roi.png``
    """
    cfg = config if config is not None else load_config()
    seed = int(cfg["seed"])
    n_bootstrap = int(cfg["uplift"]["bootstrap_resamples"])
    alpha = float(cfg["uplift"]["ci_alpha"])
    budget_cfg = cfg["campaign_budget_usd"]
    total_budget_usd = float(budget_cfg["total_budget_usd"])
    coupon_cost_usd = float(budget_cfg["coupon_cost_usd"])
    incremental_margin_usd = float(budget_cfg["incremental_margin_usd"])
    max_ram_gb = float(cfg["profiling"]["max_ram_gb"])

    syn_path = resolve_path("data/processed/synthetic_test_preds.parquet")
    if not syn_path.exists():
        raise FileNotFoundError(
            f"Required synthetic test predictions not found: {syn_path}. "
            "Run Phase 2 first to generate synthetic_test_preds.parquet."
        )

    criteo_path = resolve_path("data/processed/criteo_test_preds.parquet")
    out_json = resolve_path("reports/metrics_phase_7.json")
    out_fig = resolve_path("figures/phase7_budget_simulator_roi.png")

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        syn_strats, syn_y, syn_t, syn_mu0, syn_tau, syn_cols = _load_predictions_parquet(
            syn_path, seed=seed, include_oracle=True
        )
        syn_eval = _evaluate_population(
            strategies=syn_strats,
            y=syn_y,
            t=syn_t,
            total_budget_usd=total_budget_usd,
            coupon_cost_usd=coupon_cost_usd,
            incremental_margin_usd=incremental_margin_usd,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
            sweep_budgets_usd=_DEFAULT_SWEEP_BUDGETS_USD,
            mu0_true=syn_mu0,
            tau_true=syn_tau,
        )
        syn_eval["source_path"] = _to_repo_relative_posix(syn_path)
        syn_eval["column_mapping"] = syn_cols

        _save_phase7_figure(syn_eval, out_fig)

        criteo_eval: dict[str, Any]
        if criteo_path.exists():
            cr_strats, cr_y, cr_t, _, _, cr_cols = _load_predictions_parquet(
                criteo_path, seed=seed, include_oracle=False
            )
            cr_coupon = _evaluate_population(
                strategies=cr_strats,
                y=cr_y,
                t=cr_t,
                total_budget_usd=total_budget_usd,
                coupon_cost_usd=coupon_cost_usd,
                incremental_margin_usd=incremental_margin_usd,
                n_bootstrap=n_bootstrap,
                alpha=alpha,
                seed=seed,
                sweep_budgets_usd=_DEFAULT_SWEEP_BUDGETS_USD,
                mu0_true=None,
                tau_true=None,
            )
            cr_display = _evaluate_population(
                strategies=cr_strats,
                y=cr_y,
                t=cr_t,
                total_budget_usd=total_budget_usd,
                coupon_cost_usd=_CRITEO_DISPLAY_COST_USD,
                incremental_margin_usd=incremental_margin_usd,
                n_bootstrap=n_bootstrap,
                alpha=alpha,
                seed=seed,
                sweep_budgets_usd=_DEFAULT_SWEEP_BUDGETS_USD,
                mu0_true=None,
                tau_true=None,
            )
            base_rate = float(np.mean(cr_y))
            coupon_be = coupon_cost_usd / incremental_margin_usd if incremental_margin_usd > 0 else float("inf")
            display_be = (
                _CRITEO_DISPLAY_COST_USD / incremental_margin_usd
                if incremental_margin_usd > 0
                else float("inf")
            )
            coupon_dec = 0 if coupon_cost_usd == round(coupon_cost_usd) else 2
            criteo_eval = {
                "status": "evaluated",
                "source_path": _to_repo_relative_posix(criteo_path),
                "column_mapping": cr_cols,
                "economics_note": (
                    f"Criteo Uplift held-out base conversion rate is {100.0 * base_rate:.3f}%. "
                    f"Under coupon economics ({format_usd(coupon_cost_usd, decimals=coupon_dec)} cost, "
                    f"{format_usd(incremental_margin_usd)} margin), "
                    f"break-even lift is {100.0 * coupon_be:.2f}%, which far exceeds typical display-ad lift "
                    f"so negative coupon ROI or 0 break-even selections are mathematically expected. "
                    f"The display-ad sensitivity ({format_usd(_CRITEO_DISPLAY_COST_USD, decimals=2)} impression cost, "
                    f"{100.0 * display_be:.3f}% break-even lift) matches real ad-auction unit economics."
                ),
                "coupon_regime": cr_coupon,
                "display_ad_sensitivity_regime": cr_display,
            }
        else:
            warnings.warn(
                f"Optional Criteo predictions not found at {criteo_path}; skipping Criteo simulation.",
                stacklevel=2,
            )
            criteo_eval = {
                "status": "missing",
                "source_path": _to_repo_relative_posix(criteo_path),
                "note": "criteo_test_preds.parquet not found; skipped Criteo campaign simulation.",
            }

    tracker.assert_within_limit()

    report: dict[str, Any] = {
        "phase": 7,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "campaign_budget_usd": {
            "total_budget_usd": total_budget_usd,
            "coupon_cost_usd": coupon_cost_usd,
            "incremental_margin_usd": incremental_margin_usd,
        },
        "artifacts": {
            "metrics_json": _to_repo_relative_posix(out_json),
            "figure_png": _to_repo_relative_posix(out_fig),
        },
        "synthetic": syn_eval,
        "criteo": criteo_eval,
        "profiling": tracker.summary_dict(),
    }
    save_json(report, out_json, allow_nan=False)
    return report


def _fmt_ci_compact(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "[n/a, n/a]"
    return f"[{format_usd_compact(lo, signed=True)}, {format_usd_compact(hi, signed=True)}]"


def _print_summary(report: dict[str, Any]) -> None:
    """Print concise Phase 7 results, headline deltas, and runtime/RAM summary."""
    syn = report["synthetic"]
    econ = syn["economics"]
    print(
        f"Phase 7 Complete | Budget={format_usd(econ['total_budget_usd'])} | "
        f"Coupon={format_usd(econ['coupon_cost_usd'])} | "
        f"Margin={format_usd(econ['incremental_margin_usd'])}"
    )
    print("\nSynthetic Counterfactual Population:")
    for name, res in syn["at_budget"].items():
        emp_prof = format_usd_compact(res["net_profit_usd"], signed=True)
        ci = _fmt_ci_compact(res["net_profit_usd_ci_low"], res["net_profit_usd_ci_high"])
        ora = (
            format_usd_compact(res["net_profit_oracle_usd"], signed=True)
            if res["net_profit_oracle_usd"] is not None
            else "n/a"
        )
        waste = format_usd_compact(res["wasted_spend_sure_things_usd"])
        print(
            f"  {name:<26} n={res['n_targeted']:>6}  spend={format_usd_compact(res['spend_usd']):>8}  "
            f"emp_profit={emp_prof:>9} 95%CI={ci}  oracle_profit={ora:>9}  waste={waste:>8}"
        )

    for key, delta in syn["headline_deltas"].items():
        if key.endswith("_empirical"):
            continue
        print(f"  HEADLINE: {delta['summary']}")

    criteo = report["criteo"]
    print(f"\nCriteo Uplift Status: {criteo['status']}")
    if criteo["status"] == "evaluated":
        print(f"  {criteo['economics_note']}")
        for reg_name in ("coupon_regime", "display_ad_sensitivity_regime"):
            reg = criteo[reg_name]
            print(f"  [{reg_name}]")
            for name, res in reg["at_budget"].items():
                ci = _fmt_ci_compact(res["net_profit_usd_ci_low"], res["net_profit_usd_ci_high"])
                print(
                    f"    {name:<26} n={res['n_targeted']:>7}  "
                    f"emp_profit={format_usd_compact(res['net_profit_usd'], signed=True):>9} "
                    f"{ci}  "
                    f"waste={format_usd_compact(res['wasted_spend_sure_things_usd']):>8}"
                )

    prof = report["profiling"]
    print(
        f"\nArtifacts: {report['artifacts']['metrics_json']} | {report['artifacts']['figure_png']}"
    )
    print(
        f"Runtime: {prof['elapsed_s']:.2f}s | Peak RSS: {prof['peak_rss_mb']:.1f} MB "
        f"({prof['peak_rss_gb']:.3f} GB / {prof['max_ram_gb']:.1f} GB limit)"
    )


if __name__ == "__main__":
    _print_summary(run_phase_7())
