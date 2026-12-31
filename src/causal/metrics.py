"""Phase 3: Tie-safe uplift evaluation harness and exact bootstrap CIs.

Implements Radcliffe (2007) Qini curves/AUC, uplift curves/AUUC, fractional
tie-safe Uplift@k, decile summary tables, and fast O(n) pre-sorted exact
multinomial bootstrap confidence intervals.

NumPy 2.x compatible: uses ``np.trapezoid`` throughout (never ``np.trapz``).
"""

from __future__ import annotations

import math
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .config import load_config, resolve_path, resolve_project_root
from .utils import (
    PeakMemoryTracker,
    save_json,
    validate_1d_finite,
    validate_binary_1d,
)

# Threshold for binary exact group-count multinomial draws vs pre-sorted index
# bincount/reduceat bootstrap (both are identically distributed to row resampling).
_MAX_MULTINOMIAL_BLOCKS = 50_000

_PHASE3_MODEL_SPECS: tuple[tuple[str, str, str, str, float], ...] = (
    ("score_oracle", "Oracle τ(x)", "#1F2937", "-.", 1.9),
    ("score_dr_learner", "DR-Learner (Cross-Fitted)", "#0F766E", "-", 2.3),
    ("score_x_learner", "X-Learner", "#2563EB", "-", 1.8),
    ("score_t_learner", "T-Learner", "#7C3AED", "-", 1.8),
    ("score_s_learner", "S-Learner", "#0891B2", "-", 1.6),
    ("score_conversion", "Conversion Propensity P(Y=1|X)", "#DC2626", "--", 2.0),
    ("score_random", "Random Targeting", "#6B7280", ":", 1.4),
)


def _validate_uplift_inputs(
    y: Any,
    t: Any,
    uplift_score: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate 1D finite arrays with binary treatment containing both arms."""
    y_arr = validate_1d_finite(y, "y", allow_empty=False)
    t_arr = validate_binary_1d(t, "t")
    score_arr = validate_1d_finite(uplift_score, "uplift_score", allow_empty=False)

    n = y_arr.size
    if t_arr.size != n or score_arr.size != n:
        raise ValueError(
            f"Input lengths must match: len(y)={y_arr.size}, "
            f"len(t)={t_arr.size}, len(uplift_score)={score_arr.size}"
        )
    if n < 2:
        raise ValueError(f"Need at least 2 observations, got n={n}")

    n_treated = int(np.sum(t_arr))
    n_control = n - n_treated
    if n_treated < 1 or n_control < 1:
        raise ValueError(
            f"Both treatment (t=1) and control (t=0) must be present; "
            f"got n_treated={n_treated}, n_control={n_control}"
        )
    return y_arr, t_arr, score_arr


def _validate_k(k: float) -> float:
    """Validate targeting fraction k in (0, 1]."""
    if isinstance(k, bool) or not isinstance(k, (int, float)):
        raise ValueError(f"k must be a float in (0, 1], got {k!r}")
    k_val = float(k)
    if not math.isfinite(k_val) or not (0.0 < k_val <= 1.0):
        raise ValueError(f"k must satisfy 0 < k <= 1, got {k!r}")
    return k_val


def _sort_and_block_starts(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort scores descending and return (order, block_starts) collapsing exact ties."""
    order = np.argsort(-score, kind="mergesort")
    sorted_scores = score[order]
    is_new_block = np.empty(sorted_scores.size, dtype=bool)
    is_new_block[0] = True
    is_new_block[1:] = sorted_scores[1:] != sorted_scores[:-1]
    starts = np.flatnonzero(is_new_block)
    return order, starts


def _aggregate_score_blocks(
    y: Any,
    t: Any,
    uplift_score: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate rows sharing exact identical uplift scores into descending blocks.

    Collapsing ties into single straight-line segments (as in
    ``sklearn.metrics.roc_curve``) ensures permutation invariance and gives
    exact ``0.0`` Qini/AUUC for constant predictors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(block_n, block_nt, block_nc, block_yt, block_yc)`` as 1D float64 arrays.
    """
    y_arr, t_arr, score_arr = _validate_uplift_inputs(y, t, uplift_score)
    order, starts = _sort_and_block_starts(score_arr)

    y_ord = y_arr[order]
    t_ord = t_arr[order]
    t_f = t_ord.astype(np.float64)
    c_f = 1.0 - t_f

    block_nt = np.add.reduceat(t_ord, starts).astype(np.float64)
    block_nc = np.add.reduceat(1 - t_ord, starts).astype(np.float64)
    block_n = block_nt + block_nc
    block_yt = np.add.reduceat(y_ord * t_f, starts)
    block_yc = np.add.reduceat(y_ord * c_f, starts)
    return block_n, block_nt, block_nc, block_yt, block_yc


def _qini_from_blocks(
    block_n: np.ndarray,
    block_nt: np.ndarray,
    block_nc: np.ndarray,
    block_yt: np.ndarray,
    block_yc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Radcliffe (2007) Qini curve arrays from pre-aggregated blocks.

    When cumulative control count ``N_c(b) == 0``, the scaling ratio
    ``N_t(b) / N_c(b)`` is set to ``0.0`` (so ``G(b) = Y_t(b)``), matching
    standard Radcliffe/scikit-uplift/causalml convention and avoiding the
    pathological ``qini_coeff > 1`` artifact that occurs if pure-treated
    converters at the top of the ranking are zeroed out.
    """
    cum_n = np.cumsum(block_n)
    cum_nt = np.cumsum(block_nt)
    cum_nc = np.cumsum(block_nc)
    cum_yt = np.cumsum(block_yt)
    cum_yc = np.cumsum(block_yc)

    ratio = np.zeros_like(cum_nt, dtype=np.float64)
    np.divide(cum_nt, cum_nc, out=ratio, where=cum_nc > 0.0)
    gains = cum_yt - cum_yc * ratio

    x_pop = np.empty(cum_n.size + 1, dtype=np.float64)
    x_pop[0] = 0.0
    x_pop[1:] = cum_n

    y_qini = np.empty(cum_n.size + 1, dtype=np.float64)
    y_qini[0] = 0.0
    y_qini[1:] = gains

    n_total = float(x_pop[-1])
    g_total = float(y_qini[-1])
    y_random = g_total * (x_pop / n_total)
    return x_pop, y_qini, y_random


def _uplift_from_blocks(
    block_n: np.ndarray,
    block_nt: np.ndarray,
    block_nc: np.ndarray,
    block_yt: np.ndarray,
    block_yc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cumulative uplift curve arrays from pre-aggregated blocks."""
    cum_n = np.cumsum(block_n)
    cum_nt = np.cumsum(block_nt)
    cum_nc = np.cumsum(block_nc)
    cum_yt = np.cumsum(block_yt)
    cum_yc = np.cumsum(block_yc)

    rate_t = np.zeros_like(cum_yt, dtype=np.float64)
    rate_c = np.zeros_like(cum_yc, dtype=np.float64)
    np.divide(cum_yt, cum_nt, out=rate_t, where=cum_nt > 0.0)
    np.divide(cum_yc, cum_nc, out=rate_c, where=cum_nc > 0.0)

    valid_both = (cum_nt > 0.0) & (cum_nc > 0.0)
    u_vals = np.where(valid_both, (rate_t - rate_c) * cum_n, 0.0)

    x_pop = np.empty(cum_n.size + 1, dtype=np.float64)
    x_pop[0] = 0.0
    x_pop[1:] = cum_n

    y_uplift = np.empty(cum_n.size + 1, dtype=np.float64)
    y_uplift[0] = 0.0
    y_uplift[1:] = u_vals

    n_total = float(x_pop[-1])
    u_total = float(y_uplift[-1])
    y_random = u_total * (x_pop / n_total)
    return x_pop, y_uplift, y_random


def _uplift_at_k_from_blocks(
    block_n: np.ndarray,
    block_nt: np.ndarray,
    block_nc: np.ndarray,
    block_yt: np.ndarray,
    block_yc: np.ndarray,
    k: float,
    cum_n: np.ndarray | None = None,
    cum_nt: np.ndarray | None = None,
    cum_nc: np.ndarray | None = None,
    cum_yt: np.ndarray | None = None,
    cum_yc: np.ndarray | None = None,
) -> float:
    """Tie-safe expected Uplift@k with fractional weighting inside boundary ties."""
    if cum_n is None:
        cum_n = np.cumsum(block_n)
    if cum_nt is None:
        cum_nt = np.cumsum(block_nt)
    if cum_nc is None:
        cum_nc = np.cumsum(block_nc)
    if cum_yt is None:
        cum_yt = np.cumsum(block_yt)
    if cum_yc is None:
        cum_yc = np.cumsum(block_yc)

    n_total = float(cum_n[-1])
    m = max(1, int(round(k * n_total)))
    idx = int(np.searchsorted(cum_n, m, side="left"))

    if idx == 0:
        # Entire top-k lies inside one tied block: skip redundant scaling to
        # guarantee bit-exact equality with the overall ATE for constant scores.
        sel_nt = float(block_nt[0])
        sel_nc = float(block_nc[0])
        sel_yt = float(block_yt[0])
        sel_yc = float(block_yc[0])
    else:
        prev_n = float(cum_n[idx - 1])
        frac = (float(m) - prev_n) / float(block_n[idx])
        sel_nt = float(cum_nt[idx - 1]) + frac * float(block_nt[idx])
        sel_nc = float(cum_nc[idx - 1]) + frac * float(block_nc[idx])
        sel_yt = float(cum_yt[idx - 1]) + frac * float(block_yt[idx])
        sel_yc = float(cum_yc[idx - 1]) + frac * float(block_yc[idx])

    if sel_nt <= 0.0 or sel_nc <= 0.0:
        return float("nan")
    return float(sel_yt / sel_nt - sel_yc / sel_nc)


def _perfect_qini_score(y_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
    """Perfect Radcliffe Qini ordering score for binary or continuous outcomes.

    Ranks ``(t=1, y=1)`` first, neutral zero-outcome rows next, and
    ``(t=0, y=1)`` last for binary ``y``; generalizes to ``t*y - (1-t)*y``
    for arbitrary finite continuous ``y``.
    """
    return np.where(t_arr == 1, y_arr, -y_arr) + 0.0


def _perfect_uplift_score(y_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
    """Perfect uplift curve ordering score aligned to ``y_mid``.

    Uses ``(2*t - 1) * (y - 0.5*(y_min + y_max))``, which reduces to ``t == y``
    for binary outcomes so ``(t=1, y=1)`` and ``(t=0, y=0)`` share the top block
    and avoid the ``N_c == 0 -> U(b) = 0`` collapse in cumulative rate differences.
    """
    y_mid = 0.5 * (float(np.min(y_arr)) + float(np.max(y_arr)))
    return (2.0 * t_arr.astype(np.float64) - 1.0) * (y_arr - y_mid) + 0.0


def qini_curve(
    y: Any,
    t: Any,
    uplift_score: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute tie-safe Radcliffe (2007) Qini curve.

    At each cumulative unique-score threshold block ``b``:
    ``G(b) = Y_t(b) - Y_c(b) * (N_t(b) / N_c(b))`` (with ratio ``0.0`` when
    ``N_c(b) == 0``, yielding ``G(b) = Y_t(b)`` cleanly with no warnings).

    Returns ``(x_pop, y_qini, y_random)`` as float64 1D arrays starting at ``(0, 0)``.
    """
    blocks = _aggregate_score_blocks(y, t, uplift_score)
    return _qini_from_blocks(*blocks)


def qini_auc_score(
    y: Any,
    t: Any,
    uplift_score: Any,
    normalize: bool = True,
) -> float:
    """Compute tie-safe Radcliffe Qini coefficient (normalized) or mean Qini gain.

    Parameters
    ----------
    normalize : bool, default=True
        If ``True``, returns ``(area_model - area_random) / (area_perfect - area_random)``,
        using the tie-safe perfect ordering ``t*y - (1-t)*y``. Returns ``0.0`` when
        ``abs(denom) <= 1e-12``. Note: ``_perfect_qini_score`` guarantees
        ``qini_coeff <= 1.0`` for non-negative outcomes (``y >= 0``, including
        binary outcomes); for continuous outcomes with negative values (``y < 0``),
        the normalized coefficient can exceed ``1.0`` due to the Radcliffe
        ``N_t / N_c`` prefix scaling convention.
        If ``False``, returns ``(area_model - area_random) / N``.
    """
    y_arr, t_arr, score_arr = _validate_uplift_inputs(y, t, uplift_score)
    x_pop, y_qini, _ = _qini_from_blocks(*_aggregate_score_blocks(y_arr, t_arr, score_arr))

    n_total = float(x_pop[-1])
    g_total = float(y_qini[-1])
    area_model = float(np.trapezoid(y_qini, x_pop))
    area_random = 0.5 * n_total * g_total
    area_diff = area_model - area_random

    if not normalize:
        return float(area_diff / n_total)

    p_score = _perfect_qini_score(y_arr, t_arr)
    x_perf, y_perf, _ = _qini_from_blocks(*_aggregate_score_blocks(y_arr, t_arr, p_score))
    denom = float(np.trapezoid(y_perf, x_perf)) - area_random
    if abs(denom) <= 1e-12:
        return 0.0
    return float(area_diff / denom)


def uplift_curve(
    y: Any,
    t: Any,
    uplift_score: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute tie-safe cumulative uplift curve.

    At each cumulative unique-score block ``b``:
    ``U(b) = (Y_t(b)/N_t(b) - Y_c(b)/N_c(b)) * (N_t(b) + N_c(b))``, set to
    ``0.0`` when ``N_t(b) == 0`` or ``N_c(b) == 0``.

    Returns ``(x_pop, y_uplift, y_random)`` as float64 1D arrays starting at ``(0, 0)``.
    """
    blocks = _aggregate_score_blocks(y, t, uplift_score)
    return _uplift_from_blocks(*blocks)


def auuc_score(
    y: Any,
    t: Any,
    uplift_score: Any,
    normalize: bool = False,
) -> float:
    """Compute Area Under the Uplift Curve (above random baseline).

    Parameters
    ----------
    normalize : bool, default=False
        If ``False``, returns ``(area_model - area_random) / N`` (mean incremental
        gain over random targeting across population cutoffs).
        If ``True``, divides ``(area_model - area_random)`` by the perfect-score
        uplift area above random using ``(2*t - 1) * (y - y_mid)`` (which equals
        ``t == y`` for binary outcomes and stays well-defined even when ``ATE == 0``).
        Returns ``0.0`` when ``abs(denom) <= 1e-12``.
    """
    y_arr, t_arr, score_arr = _validate_uplift_inputs(y, t, uplift_score)
    x_pop, y_uplift, _ = _uplift_from_blocks(*_aggregate_score_blocks(y_arr, t_arr, score_arr))

    n_total = float(x_pop[-1])
    u_total = float(y_uplift[-1])
    area_model = float(np.trapezoid(y_uplift, x_pop))
    area_random = 0.5 * n_total * u_total
    area_diff = area_model - area_random

    if not normalize:
        return float(area_diff / n_total)

    p_score = _perfect_uplift_score(y_arr, t_arr)
    x_perf, y_perf, _ = _uplift_from_blocks(*_aggregate_score_blocks(y_arr, t_arr, p_score))
    denom = float(np.trapezoid(y_perf, x_perf)) - area_random
    if abs(denom) <= 1e-12:
        return 0.0
    return float(area_diff / denom)


def uplift_at_k(
    y: Any,
    t: Any,
    uplift_score: Any,
    k: float = 0.20,
) -> float:
    """Compute tie-safe empirical uplift in the top-``k`` fraction of scored rows.

    When exact ties span the cutoff ``m = max(1, round(k * n))``, applies
    fractional weight ``(m - prev_n) / block_n`` to the boundary block so results
    are invariant to row ordering and constant predictors equal the exact ATE.
    Returns ``float("nan")`` if the selected subset lacks either treatment arm.
    """
    y_arr, t_arr, score_arr = _validate_uplift_inputs(y, t, uplift_score)
    k_val = _validate_k(k)
    blocks = _aggregate_score_blocks(y_arr, t_arr, score_arr)
    return _uplift_at_k_from_blocks(*blocks, k=k_val)


def uplift_by_decile(
    y: Any,
    t: Any,
    uplift_score: Any,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute empirical uplift summary table across descending score bins.

    Bin 1 contains the highest-scoring rows. Empty treatment or control arms
    within a bin are reported cleanly as ``None`` (JSON-safe).

    Notes
    -----
    Tie-splitting caveat: ``np.array_split`` partitions the sorted index array
    into nearly equal-sized bins, so exact tied scores spanning a bin boundary
    are split arbitrarily by input order (unlike ``qini_curve``, ``auuc_score``,
    and ``uplift_at_k``, which collapse or fractionally weight exact ties).
    """
    y_arr, t_arr, score_arr = _validate_uplift_inputs(y, t, uplift_score)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise ValueError(f"n_bins must be an int, got {n_bins!r}")
    if n_bins < 2 or n_bins > y_arr.size:
        raise ValueError(f"n_bins must satisfy 2 <= n_bins <= n ({y_arr.size}), got {n_bins}")

    order = np.argsort(-score_arr, kind="mergesort")
    chunks = np.array_split(order, n_bins)

    rows: list[dict[str, Any]] = []
    for bin_idx, idx in enumerate(chunks, start=1):
        yb = y_arr[idx]
        tb = t_arr[idx]
        sb = score_arr[idx]
        mask_t = tb == 1
        n_total = int(idx.size)
        n_treated = int(np.sum(mask_t))
        n_control = n_total - n_treated

        conv_t = float(np.mean(yb[mask_t])) if n_treated > 0 else None
        conv_c = float(np.mean(yb[~mask_t])) if n_control > 0 else None
        emp_uplift = float(conv_t - conv_c) if (conv_t is not None and conv_c is not None) else None

        rows.append(
            {
                "decile": bin_idx,
                "n_total": n_total,
                "n_treated": n_treated,
                "n_control": n_control,
                "conv_rate_treated": conv_t,
                "conv_rate_control": conv_c,
                "empirical_uplift": emp_uplift,
                "mean_score": float(np.mean(sb)),
            }
        )
    return rows


def _metrics_from_draw_blocks(
    b_n: np.ndarray,
    b_nt: np.ndarray,
    b_nc: np.ndarray,
    b_yt: np.ndarray,
    b_yc: np.ndarray,
    p_qini_blocks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    p_uplift_blocks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    k_values: tuple[float, ...],
) -> tuple[float, float, float, float, list[float]]:
    """Evaluate all scalar uplift metrics for a single bootstrap block draw."""
    cum_n = np.cumsum(b_n)
    cum_nt = np.cumsum(b_nt)
    cum_nc = np.cumsum(b_nc)
    cum_yt = np.cumsum(b_yt)
    cum_yc = np.cumsum(b_yc)
    n_total = float(cum_n[-1])

    # Qini curve & AUC
    ratio = np.zeros_like(cum_nt, dtype=np.float64)
    np.divide(cum_nt, cum_nc, out=ratio, where=cum_nc > 0.0)
    gains = cum_yt - cum_yc * ratio

    x_pop = np.empty(cum_n.size + 1, dtype=np.float64)
    x_pop[0] = 0.0
    x_pop[1:] = cum_n

    y_qini = np.empty(cum_n.size + 1, dtype=np.float64)
    y_qini[0] = 0.0
    y_qini[1:] = gains

    area_q = float(np.trapezoid(y_qini, x_pop))
    area_q_rand = 0.5 * n_total * float(y_qini[-1])
    diff_q = area_q - area_q_rand
    qini_unnorm = diff_q / n_total

    xp_q, yp_q, _ = _qini_from_blocks(*p_qini_blocks)
    denom_q = float(np.trapezoid(yp_q, xp_q)) - area_q_rand
    qini_coeff = 0.0 if abs(denom_q) <= 1e-12 else diff_q / denom_q

    # Uplift curve & AUUC
    rate_t = np.zeros_like(cum_yt, dtype=np.float64)
    rate_c = np.zeros_like(cum_yc, dtype=np.float64)
    np.divide(cum_yt, cum_nt, out=rate_t, where=cum_nt > 0.0)
    np.divide(cum_yc, cum_nc, out=rate_c, where=cum_nc > 0.0)
    valid_both = (cum_nt > 0.0) & (cum_nc > 0.0)
    u_vals = np.where(valid_both, (rate_t - rate_c) * cum_n, 0.0)

    y_uplift = np.empty(cum_n.size + 1, dtype=np.float64)
    y_uplift[0] = 0.0
    y_uplift[1:] = u_vals

    area_u = float(np.trapezoid(y_uplift, x_pop))
    area_u_rand = 0.5 * n_total * float(y_uplift[-1])
    diff_u = area_u - area_u_rand
    auuc = diff_u / n_total

    xp_u, yp_u, _ = _uplift_from_blocks(*p_uplift_blocks)
    denom_u = float(np.trapezoid(yp_u, xp_u)) - area_u_rand
    auuc_norm = 0.0 if abs(denom_u) <= 1e-12 else diff_u / denom_u

    uk_vals = [
        _uplift_at_k_from_blocks(
            b_n,
            b_nt,
            b_nc,
            b_yt,
            b_yc,
            k=k_val,
            cum_n=cum_n,
            cum_nt=cum_nt,
            cum_nc=cum_nc,
            cum_yt=cum_yt,
            cum_yc=cum_yc,
        )
        for k_val in k_values
    ]
    return qini_coeff, qini_unnorm, auuc, auuc_norm, uk_vals


def _summarize_bootstrap(
    point: float,
    samples: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    """Compute mean, std, and percentile CI from bootstrap replicates."""
    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return {
            "mean": float("nan"),
            "point": float(point),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(valid, [q_low, q_high])
    std = float(np.std(valid, ddof=1)) if valid.size >= 2 else 0.0
    return {
        "mean": float(np.mean(valid)),
        "point": float(point),
        "std": std,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _bootstrap_multinomial_binary(
    y_arr: np.ndarray,
    t_arr: np.ndarray,
    order: np.ndarray,
    starts: np.ndarray,
    k_values: tuple[float, ...],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(B) multinomial group-count bootstrap for binary outcomes."""
    n = y_arr.size
    y_ord = y_arr[order].astype(np.int64)
    t_ord = t_arr[order]

    c_00 = np.add.reduceat(((t_ord == 0) & (y_ord == 0)).astype(np.int64), starts)
    c_01 = np.add.reduceat(((t_ord == 0) & (y_ord == 1)).astype(np.int64), starts)
    c_10 = np.add.reduceat(((t_ord == 1) & (y_ord == 0)).astype(np.int64), starts)
    c_11 = np.add.reduceat(((t_ord == 1) & (y_ord == 1)).astype(np.int64), starts)

    counts_flat = np.column_stack([c_00, c_01, c_10, c_11]).ravel().astype(np.float64)
    probs = counts_flat / float(np.sum(counts_flat))

    n_blocks = starts.size
    qini_coeffs = np.empty(n_bootstrap, dtype=np.float64)
    qini_unnorms = np.empty(n_bootstrap, dtype=np.float64)
    auucs = np.empty(n_bootstrap, dtype=np.float64)
    auuc_norms = np.empty(n_bootstrap, dtype=np.float64)
    uk_mat = np.empty((n_bootstrap, len(k_values)), dtype=np.float64)

    done = 0
    attempts = 0
    max_attempts = 10 * n_bootstrap
    while done < n_bootstrap:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Exceeded {max_attempts} bootstrap attempts while seeking non-degenerate "
                f"two-arm draws (completed {done}/{n_bootstrap})."
            )
        draw = rng.multinomial(n, probs).reshape(n_blocks, 4).astype(np.float64)
        tot_00, tot_01, tot_10, tot_11 = draw.sum(axis=0)
        tot_t = tot_10 + tot_11
        tot_c = tot_00 + tot_01
        if tot_t < 1.0 or tot_c < 1.0:
            continue

        b_yt = draw[:, 3]
        b_yc = draw[:, 1]
        b_nt = draw[:, 2] + b_yt
        b_nc = draw[:, 0] + b_yc
        b_n = b_nt + b_nc

        # Exact 3-block Radcliffe perfect curve: (t=1,y=1) -> neutral -> (t=0,y=1)
        p_qini_blocks = (
            np.array([tot_11, tot_10 + tot_00, tot_01], dtype=np.float64),
            np.array([tot_11, tot_10, 0.0], dtype=np.float64),
            np.array([0.0, tot_00, tot_01], dtype=np.float64),
            np.array([tot_11, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, tot_01], dtype=np.float64),
        )

        # Exact 2-block uplift perfect curve: (t==y) -> (t!=y); single block if y constant
        if (tot_11 + tot_01 == 0.0) or (tot_10 + tot_00 == 0.0):
            p_uplift_blocks = (
                np.array([tot_t + tot_c], dtype=np.float64),
                np.array([tot_t], dtype=np.float64),
                np.array([tot_c], dtype=np.float64),
                np.array([tot_11], dtype=np.float64),
                np.array([tot_01], dtype=np.float64),
            )
        else:
            p_uplift_blocks = (
                np.array([tot_11 + tot_00, tot_10 + tot_01], dtype=np.float64),
                np.array([tot_11, tot_10], dtype=np.float64),
                np.array([tot_00, tot_01], dtype=np.float64),
                np.array([tot_11, 0.0], dtype=np.float64),
                np.array([0.0, tot_01], dtype=np.float64),
            )

        qc, qu, au, aun, uks = _metrics_from_draw_blocks(
            b_n, b_nt, b_nc, b_yt, b_yc, p_qini_blocks, p_uplift_blocks, k_values
        )
        qini_coeffs[done] = qc
        qini_unnorms[done] = qu
        auucs[done] = au
        auuc_norms[done] = aun
        uk_mat[done, :] = uks
        done += 1

    return qini_coeffs, qini_unnorms, auucs, auuc_norms, uk_mat


def _bootstrap_presorted_bincount(
    y_arr: np.ndarray,
    t_arr: np.ndarray,
    order: np.ndarray,
    starts: np.ndarray,
    k_values: tuple[float, ...],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(n) pre-sorted index bincount/reduceat bootstrap for any finite y."""
    n = y_arr.size
    t_f_orig = t_arr.astype(np.float64)
    c_f_orig = 1.0 - t_f_orig
    yt_orig = y_arr * t_f_orig
    yc_orig = y_arr * c_f_orig

    # Model-sorted view
    t_s = t_f_orig[order]
    c_s = c_f_orig[order]
    yt_s = yt_orig[order]
    yc_s = yc_orig[order]

    # Perfect Qini pre-sorted view
    pq_order, pq_starts = _sort_and_block_starts(_perfect_qini_score(y_arr, t_arr))
    t_pq, c_pq, yt_pq, yc_pq = t_f_orig[pq_order], c_f_orig[pq_order], yt_orig[pq_order], yc_orig[pq_order]

    # Perfect Uplift pre-sorted view
    pu_order, pu_starts = _sort_and_block_starts(_perfect_uplift_score(y_arr, t_arr))
    t_pu, c_pu, yt_pu, yc_pu = t_f_orig[pu_order], c_f_orig[pu_order], yt_orig[pu_order], yc_orig[pu_order]

    qini_coeffs = np.empty(n_bootstrap, dtype=np.float64)
    qini_unnorms = np.empty(n_bootstrap, dtype=np.float64)
    auucs = np.empty(n_bootstrap, dtype=np.float64)
    auuc_norms = np.empty(n_bootstrap, dtype=np.float64)
    uk_mat = np.empty((n_bootstrap, len(k_values)), dtype=np.float64)

    done = 0
    attempts = 0
    max_attempts = 10 * n_bootstrap
    while done < n_bootstrap:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Exceeded {max_attempts} bootstrap attempts while seeking non-degenerate "
                f"two-arm draws (completed {done}/{n_bootstrap})."
            )
        idx = rng.integers(0, n, size=n)
        w_orig = np.bincount(idx, minlength=n).astype(np.float64)
        tot_t = float(np.dot(w_orig, t_f_orig))
        if tot_t < 1.0 or (float(n) - tot_t) < 1.0:
            continue

        w_s = w_orig[order]
        b_nt = np.add.reduceat(w_s * t_s, starts)
        b_nc = np.add.reduceat(w_s * c_s, starts)
        b_n = b_nt + b_nc
        b_yt = np.add.reduceat(w_s * yt_s, starts)
        b_yc = np.add.reduceat(w_s * yc_s, starts)

        w_pq = w_orig[pq_order]
        pq_nt = np.add.reduceat(w_pq * t_pq, pq_starts)
        pq_nc = np.add.reduceat(w_pq * c_pq, pq_starts)
        pq_blocks = (
            pq_nt + pq_nc,
            pq_nt,
            pq_nc,
            np.add.reduceat(w_pq * yt_pq, pq_starts),
            np.add.reduceat(w_pq * yc_pq, pq_starts),
        )

        w_pu = w_orig[pu_order]
        pu_nt = np.add.reduceat(w_pu * t_pu, pu_starts)
        pu_nc = np.add.reduceat(w_pu * c_pu, pu_starts)
        pu_blocks = (
            pu_nt + pu_nc,
            pu_nt,
            pu_nc,
            np.add.reduceat(w_pu * yt_pu, pu_starts),
            np.add.reduceat(w_pu * yc_pu, pu_starts),
        )

        qc, qu, au, aun, uks = _metrics_from_draw_blocks(
            b_n, b_nt, b_nc, b_yt, b_yc, pq_blocks, pu_blocks, k_values
        )
        qini_coeffs[done] = qc
        qini_unnorms[done] = qu
        auucs[done] = au
        auuc_norms[done] = aun
        uk_mat[done, :] = uks
        done += 1

    return qini_coeffs, qini_unnorms, auucs, auuc_norms, uk_mat


def bootstrap_uplift_metrics(
    y: Any,
    t: Any,
    uplift_score: Any,
    k_values: tuple[float, ...] = (0.10, 0.20, 0.30),
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute uplift metrics with exact percentile bootstrap 95% CIs.

    Uses exact O(B) multinomial group-count resampling for binary outcomes when
    the number of unique score blocks ``B <= 50_000``, and exact O(n) pre-sorted
    index ``bincount``/``reduceat`` resampling otherwise (continuous outcomes or
    very high cardinality scores). Both are mathematically identical to full
    row-level resampling with replacement.
    """
    y_arr, t_arr, score_arr = _validate_uplift_inputs(y, t, uplift_score)
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 20:
        raise ValueError(f"n_bootstrap must be an int >= 20, got {n_bootstrap!r}")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    k_tuple = tuple(_validate_k(k) for k in k_values)
    if not k_tuple:
        raise ValueError("k_values must be non-empty")
    k_labels = [f"uplift@{int(round(k * 100))}" for k in k_tuple]
    if len(set(k_labels)) != len(k_labels):
        raise ValueError(f"k_values produce duplicate integer-percent labels: {k_labels}")

    # Full-sample point estimates
    pt_qini_coeff = qini_auc_score(y_arr, t_arr, score_arr, normalize=True)
    pt_qini_unnorm = qini_auc_score(y_arr, t_arr, score_arr, normalize=False)
    pt_auuc = auuc_score(y_arr, t_arr, score_arr, normalize=False)
    pt_auuc_norm = auuc_score(y_arr, t_arr, score_arr, normalize=True)
    pt_uks = [uplift_at_k(y_arr, t_arr, score_arr, k=k) for k in k_tuple]

    order, starts = _sort_and_block_starts(score_arr)
    is_binary_y = bool(np.all((y_arr == 0.0) | (y_arr == 1.0)))
    rng = np.random.default_rng(seed)

    if is_binary_y and starts.size <= _MAX_MULTINOMIAL_BLOCKS:
        qc, qu, au, aun, uk_mat = _bootstrap_multinomial_binary(
            y_arr, t_arr, order, starts, k_tuple, n_bootstrap, rng
        )
    else:
        qc, qu, au, aun, uk_mat = _bootstrap_presorted_bincount(
            y_arr, t_arr, order, starts, k_tuple, n_bootstrap, rng
        )

    result: dict[str, Any] = {
        "qini_coeff": _summarize_bootstrap(pt_qini_coeff, qc, float(alpha)),
        "qini_unnorm": _summarize_bootstrap(pt_qini_unnorm, qu, float(alpha)),
        "auuc": _summarize_bootstrap(pt_auuc, au, float(alpha)),
        "auuc_norm": _summarize_bootstrap(pt_auuc_norm, aun, float(alpha)),
        "n_bootstrap": int(n_bootstrap),
        "alpha": float(alpha),
        "n_samples": int(y_arr.size),
    }
    for col_idx, label in enumerate(k_labels):
        result[label] = _summarize_bootstrap(pt_uks[col_idx], uk_mat[:, col_idx], float(alpha))
    return result


def _downsample_curve(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 1500,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample dense curve arrays strictly for crisp plotting, keeping endpoints."""
    if x.size <= max_points:
        return x, y
    idx = np.linspace(0, x.size - 1, num=max_points, dtype=np.int64)
    idx[0] = 0
    idx[-1] = x.size - 1
    return x[idx], y[idx]


def _plot_phase3_figure(
    y: np.ndarray,
    t: np.ndarray,
    scores: dict[str, np.ndarray],
    model_metrics: dict[str, dict[str, Any]],
    out_path: Any,
    n_bootstrap: int,
    seed: int,
) -> None:
    """Render 2-panel Phase 3 Qini curves and Uplift@20% bootstrap CI comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel 1: Radcliffe Qini curves
    g_total = None
    for key, label, color, ls, lw in _PHASE3_MODEL_SPECS:
        x_pop, y_qini, y_rand = qini_curve(y, t, scores[key])
        x_pct = (x_pop / x_pop[-1]) * 100.0
        xp_plot, yq_plot = _downsample_curve(x_pct, y_qini)
        q_val = model_metrics[key]["qini_coeff"]["point"]
        ax1.plot(xp_plot, yq_plot, label=f"{label} (Qini={q_val:.3f})", color=color, linestyle=ls, linewidth=lw)
        if g_total is None:
            g_total = float(y_rand[-1])

    if g_total is not None:
        ax1.plot([0.0, 100.0], [0.0, g_total], color="#9CA3AF", linestyle="-", linewidth=1.1, alpha=0.8, label="Random Expected")

    ax1.set_title(
        "Radcliffe Qini Curves (Synthetic Unconfounded RCT Holdout)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Population Targeted (%)", fontsize=10.5)
    ax1.set_ylabel("Cumulative Incremental Gains", fontsize=10.5)
    ax1.set_xlim(0.0, 100.0)
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="best", fontsize=8.3, frameon=True, framealpha=0.92, edgecolor="#E5E7EB")

    # Panel 2: Uplift@20% with 95% bootstrap error bars (sorted low -> high)
    plot_items = []
    for key, label, color, _ls, _lw in _PHASE3_MODEL_SPECS:
        stat = model_metrics[key]["uplift@20"]
        plot_items.append((label, key, color, stat["point"], stat["ci_low"], stat["ci_high"]))
    plot_items.sort(key=lambda item: item[3])

    labels = [item[0] for item in plot_items]
    points = np.array([item[3] for item in plot_items], dtype=np.float64)
    err_low = np.maximum(0.0, points - np.array([item[4] for item in plot_items], dtype=np.float64))
    err_high = np.maximum(0.0, np.array([item[5] for item in plot_items], dtype=np.float64) - points)
    colors = [item[2] for item in plot_items]

    y_pos = np.arange(len(plot_items))
    ax2.barh(y_pos, points, color=colors, alpha=0.88, height=0.62, edgecolor="none")
    ax2.errorbar(
        points,
        y_pos,
        xerr=np.vstack([err_low, err_high]),
        fmt="none",
        ecolor="#111827",
        elinewidth=1.4,
        capsize=4,
        capthick=1.2,
        zorder=4,
    )
    ax2.axvline(0.0, color="#6B7280", linewidth=1.0, linestyle="--", alpha=0.8)

    min_x = float(np.min(points - err_low))
    max_x = float(np.max(points + err_high))
    span = max(max_x - min_x, 1e-3)
    ax2.set_xlim(min(0.0, min_x) - 0.08 * span, max(0.0, max_x) + 0.30 * span)

    for i, (_lbl, _key, _col, pt, ci_lo, ci_hi) in enumerate(plot_items):
        anchor_x = max(pt + float(err_high[i]), 0.0) + 0.025 * span
        ax2.text(
            anchor_x,
            i,
            f"{pt:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}]",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#1F2937",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.2)
    ax2.set_title("Uplift@20% with 95% Bootstrap CIs", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Empirical Uplift in Top 20% Targeted", fontsize=10.5)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Phase 3 Uplift Evaluation Harness: Conversion Propensity vs Uplift Learners "
        f"(Synthetic Unconfounded RCT Holdout, n={y.size:,}, B={n_bootstrap}, seed={seed})",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase_3(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run Phase 3 evaluation on Phase 2 synthetic test predictions."""
    cfg = config if config is not None else load_config()
    seed = int(cfg["seed"])
    n_bootstrap = int(cfg["uplift"]["bootstrap_resamples"])
    alpha = float(cfg["uplift"]["ci_alpha"])
    max_ram_gb = float(cfg["profiling"]["max_ram_gb"])

    pred_path = resolve_path("data/processed/synthetic_test_preds.parquet")
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Phase 2 prediction artifact not found at {pred_path}. "
            "Run Phase 2 before running Phase 3."
        )

    report_path = resolve_path("reports/metrics_phase_3.json")
    fig_path = resolve_path("figures/phase3_synthetic_qini_curves.png")
    model_cols = [spec[0] for spec in _PHASE3_MODEL_SPECS]
    required_cols = ["y", "t", *model_cols]

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        df = pl.read_parquet(pred_path)
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required columns {missing_cols} in {pred_path}; "
                f"available columns: {df.columns}"
            )

        y = df["y"].to_numpy()
        t = df["t"].to_numpy()
        scores = {col: df[col].to_numpy() for col in model_cols}

        model_results: dict[str, dict[str, Any]] = {}
        decile_tables: dict[str, list[dict[str, Any]]] = {}
        for col in model_cols:
            model_results[col] = bootstrap_uplift_metrics(
                y,
                t,
                scores[col],
                k_values=(0.10, 0.20, 0.30),
                n_bootstrap=n_bootstrap,
                alpha=alpha,
                seed=seed,
            )
            decile_tables[col] = uplift_by_decile(y, t, scores[col], n_bins=10)

        _plot_phase3_figure(
            y=y.astype(np.float64),
            t=t.astype(np.int64),
            scores=scores,
            model_metrics=model_results,
            out_path=fig_path,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    tracker.assert_within_limit()

    root = resolve_project_root().resolve()
    try:
        dataset_rel = pred_path.resolve().relative_to(root).as_posix()
    except ValueError:
        dataset_rel = pred_path.resolve().as_posix()

    try:
        fig_rel = fig_path.resolve().relative_to(root).as_posix()
    except ValueError:
        fig_rel = fig_path.name

    output: dict[str, Any] = {
        "phase": 3,
        "dataset": dataset_rel,
        "n_samples": int(y.size),
        "n_treated": int(np.sum(t == 1)),
        "n_control": int(np.sum(t == 0)),
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "metrics": model_results,
        "decile_tables": decile_tables,
        "figure_path": fig_rel,
        "profiling": tracker.summary_dict(),
    }
    save_json(output, report_path, allow_nan=False)
    return output


if __name__ == "__main__":
    summary = run_phase_3()
    print(f"Phase 3 complete | n={summary['n_samples']:,} | B={summary['n_bootstrap']} | seed={summary['seed']}")
    print(f"{'Model':<20} {'Qini [95% CI]':<32} {'AUUC [95% CI]':<32} {'Uplift@20% [95% CI]':<32}")
    for key, _label, _color, _ls, _lw in _PHASE3_MODEL_SPECS:
        m = summary["metrics"][key]
        q = m["qini_coeff"]
        a = m["auuc"]
        u = m["uplift@20"]
        print(
            f"{key:<20} "
            f"{q['point']:+.4f} [{q['ci_low']:+.4f}, {q['ci_high']:+.4f}]  "
            f"{a['point']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}]  "
            f"{u['point']:+.4f} [{u['ci_low']:+.4f}, {u['ci_high']:+.4f}]"
        )
    print(f"Peak RAM: {summary['profiling']['peak_rss_mb']:.1f} MB | Elapsed: {summary['profiling']['elapsed_s']:.2f}s")
    print("Saved report: reports/metrics_phase_3.json | Figure: figures/phase3_synthetic_qini_curves.png")
