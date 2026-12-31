"""From-scratch Off-Policy Evaluation (OPE) suite in pure NumPy + scikit-learn/LightGBM.

Implements:
- Direct Method (DM)
- Inverse Probability Scoring / Weighting (IPS)
- Clipped IPS
- Self-Normalized IPS (SNIPS)
- Doubly Robust (DR, optionally clipped)
- Self-Normalized Doubly Robust (SNDR)
- Kish's Effective Sample Size (ESS)
- Strictly K-fold cross-fitted reward model q_hat(x, a, l)

No estimator or helper in this module imports `obp` (Open Bandit Pipeline).
Only the lazy runner `run_phase_4()` imports `obp` strictly for dataset loading
and numerical parity verification.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from src.causal.config import load_config, resolve_path
from src.causal.utils import PeakMemoryTracker, save_json, validate_1d_finite


@dataclasses.dataclass
class OPEResult:
    """Container for an OPE policy-value estimate, uncertainty, and weight diagnostics.

    Warning
    -------
    For self-normalized estimators (``snips``, ``sndr``), ``round_rewards``
    divides by the full-sample mean importance weight and must not be naively
    bootstrapped as an i.i.d. mean. Use the joint ratio bootstrap interval
    (``ci_low``, ``ci_high``, ``std_error``) reported on this object instead.
    """

    estimator_name: str
    value: float
    ci_low: float
    ci_high: float
    std_error: float
    ess: float
    ess_pct: float
    max_weight: float
    p99_weight: float
    n_clipped: int
    clip_max: float | None
    n_rounds: int
    round_rewards: np.ndarray

    def to_dict(self, include_round_rewards: bool = False) -> dict[str, Any]:
        """Serialize estimate metadata to a JSON-friendly dictionary."""
        out: dict[str, Any] = {
            "estimator_name": self.estimator_name,
            "value": float(self.value),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "std_error": float(self.std_error),
            "ess": float(self.ess),
            "ess_pct": float(self.ess_pct),
            "max_weight": float(self.max_weight),
            "p99_weight": float(self.p99_weight),
            "n_clipped": int(self.n_clipped),
            "clip_max": None if self.clip_max is None else float(self.clip_max),
            "n_rounds": int(self.n_rounds),
        }
        if include_round_rewards:
            out["round_rewards"] = [float(x) for x in self.round_rewards]
        return out


def _format_clip_label(clip_val: float) -> str:
    """Format a clipping threshold cleanly (e.g. 10.0 -> '10', 2.5 -> '2.5')."""
    return str(int(clip_val)) if float(clip_val).is_integer() else str(float(clip_val))


def _validate_bootstrap_params(n_bootstrap: int, alpha: float, seed: int) -> None:
    if not isinstance(n_bootstrap, (int, np.integer)) or isinstance(n_bootstrap, bool):
        raise ValueError(f"n_bootstrap must be an integer, got {n_bootstrap!r}")
    if int(n_bootstrap) < 20:
        raise ValueError(f"n_bootstrap must be >= 20, got {n_bootstrap}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must be numeric in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")


def _validate_clip_max(clip_max: float | None, *, require_finite: bool = False) -> float | None:
    if clip_max is None:
        if require_finite:
            raise ValueError("clip_max must be a finite positive number, got None")
        return None
    if isinstance(clip_max, (bool, np.bool_)) or not isinstance(
        clip_max, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"clip_max must be numeric, got {clip_max!r}")
    val = float(clip_max)
    if math.isnan(val) or val <= 0.0:
        raise ValueError(f"clip_max must be positive and non-NaN, got {clip_max!r}")
    if math.isinf(val):
        if require_finite:
            raise ValueError(f"clip_max must be finite and > 0, got {clip_max!r}")
        return None
    return val


def _validate_index_array(
    arr: Any,
    name: str,
    n_expected: int,
    upper_exclusive: int,
) -> np.ndarray:
    if arr is None:
        raise ValueError(f"{name} must not be None")
    raw = np.asarray(arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {raw.shape}")
    if raw.shape[0] != n_expected:
        raise ValueError(f"{name} length {raw.shape[0]} does not match n_rounds {n_expected}")
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain integers, not bool")
    if raw.dtype.kind in ("i", "u"):
        idx = raw.astype(np.int64, copy=False)
    elif raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} contains NaN or Inf values")
        if not np.all(raw == np.trunc(raw)):
            raise ValueError(f"{name} must contain integer values, got fractional float values")
        if np.any(raw < 0.0) or np.any(raw >= float(upper_exclusive)):
            raise ValueError(
                f"{name} values must be in [0, {upper_exclusive - 1}]; "
                f"got min={raw.min()}, max={raw.max()}"
            )
        idx = raw.astype(np.int64)
    else:
        raise ValueError(f"{name} must be an integer 1D array, got dtype {raw.dtype}")

    if np.any(idx < 0) or np.any(idx >= upper_exclusive):
        raise ValueError(
            f"{name} values must be in [0, {upper_exclusive - 1}]; "
            f"got min={idx.min()}, max={idx.max()}"
        )
    return idx


def _normalize_bandit_arrays(
    action_dist: Any,
    *,
    action: Any = None,
    reward: Any = None,
    pscore: Any = None,
    position: Any = None,
    q_hat: Any = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
]:
    """Validate and normalize bandit feedback arrays to canonical 3D (n, K, L) layout."""
    if action_dist is None:
        raise ValueError("action_dist must not be None")
    ad_raw = np.asarray(action_dist)
    if ad_raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"action_dist must be numeric (non-bool), got dtype {ad_raw.dtype}")
    if ad_raw.ndim == 2:
        ad = ad_raw.astype(np.float64, copy=False)[:, :, np.newaxis]
    elif ad_raw.ndim == 3:
        ad = ad_raw.astype(np.float64, copy=False)
    else:
        raise ValueError(
            f"action_dist must be 2D (n, K) or 3D (n, K, L), got shape {ad_raw.shape}"
        )

    n_rounds, n_actions, len_list = ad.shape
    if n_rounds == 0 or n_actions == 0 or len_list == 0:
        raise ValueError(f"action_dist dimensions must be positive, got shape {ad.shape}")
    if not np.all(np.isfinite(ad)):
        raise ValueError("action_dist contains NaN or Inf values")
    if np.any(ad < 0.0):
        raise ValueError(f"action_dist must be non-negative; got min={ad.min():.6g}")
    prob_sums = ad.sum(axis=1)
    if not np.allclose(prob_sums, 1.0, atol=1e-4):
        max_dev = float(np.max(np.abs(prob_sums - 1.0)))
        raise ValueError(
            f"action_dist must sum to 1.0 along action axis=1 (atol=1e-4); max deviation={max_dev:.6g}"
        )

    q_norm: np.ndarray | None = None
    if q_hat is not None:
        q_raw = np.asarray(q_hat)
        if q_raw.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"q_hat must be numeric (non-bool), got dtype {q_raw.dtype}")
        if q_raw.ndim == 2:
            q_norm = q_raw.astype(np.float64, copy=False)[:, :, np.newaxis]
        elif q_raw.ndim == 3:
            q_norm = q_raw.astype(np.float64, copy=False)
        else:
            raise ValueError(f"q_hat must be 2D (n, K) or 3D (n, K, L), got shape {q_raw.shape}")
        if q_norm.shape != ad.shape:
            raise ValueError(
                f"q_hat shape {q_norm.shape} does not match action_dist shape {ad.shape}"
            )
        if not np.all(np.isfinite(q_norm)):
            raise ValueError("q_hat contains NaN or Inf values")

    if position is None:
        pos_norm = np.zeros(n_rounds, dtype=np.int64)
    else:
        pos_norm = _validate_index_array(position, "position", n_rounds, len_list)

    act_norm = (
        None if action is None else _validate_index_array(action, "action", n_rounds, n_actions)
    )

    rew_norm: np.ndarray | None = None
    if reward is not None:
        rew_raw = np.asarray(reward)
        if rew_raw.dtype.kind == "b":
            raise ValueError("reward must be numeric, not bool")
        rew_norm = validate_1d_finite(rew_raw, "reward", allow_empty=False)
        if rew_norm.shape[0] != n_rounds:
            raise ValueError(
                f"reward length {rew_norm.shape[0]} does not match n_rounds {n_rounds}"
            )

    ps_norm: np.ndarray | None = None
    if pscore is not None:
        ps_raw = np.asarray(pscore)
        if ps_raw.dtype.kind == "b":
            raise ValueError("pscore must be numeric, not bool")
        ps_norm = validate_1d_finite(ps_raw, "pscore", allow_empty=False)
        if ps_norm.shape[0] != n_rounds:
            raise ValueError(
                f"pscore length {ps_norm.shape[0]} does not match n_rounds {n_rounds}"
            )
        if np.any(ps_norm <= 0.0) or np.any(ps_norm > 1.0):
            raise ValueError(
                f"pscore must be strictly > 0 and <= 1.0; "
                f"got min={ps_norm.min():.6g}, max={ps_norm.max():.6g}"
            )

    return ad, q_norm, act_norm, rew_norm, ps_norm, pos_norm


def kish_ess(weights: np.ndarray) -> tuple[float, float]:
    """Compute Kish's Effective Sample Size (ESS) and percentage of total rounds.

    Uses max-weight rescaling to prevent float64 overflow/underflow while keeping
    ESS exact: (sum w)^2 / sum (w^2).
    """
    w = validate_1d_finite(weights, "weights", allow_empty=False)
    if np.any(w < 0.0):
        raise ValueError(f"weights must be non-negative; got min={w.min():.6g}")
    max_w = float(np.max(w))
    if max_w <= 0.0:
        return 0.0, 0.0
    w_scaled = w / max_w
    sum_w = float(np.sum(w_scaled))
    sum_w2 = float(np.sum(w_scaled * w_scaled))
    if sum_w2 <= 0.0:
        return 0.0, 0.0
    ess = (sum_w * sum_w) / sum_w2
    ess_pct = 100.0 * ess / float(w.size)
    return float(ess), float(ess_pct)


def _weight_diagnostics(weights: np.ndarray) -> tuple[float, float, float, float]:
    ess, ess_pct = kish_ess(weights)
    max_w = float(np.max(weights))
    p99_w = float(np.quantile(weights, 0.99))
    return ess, ess_pct, max_w, p99_w


def importance_weights(
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    position: np.ndarray | None = None,
    clip_max: float | None = None,
) -> tuple[np.ndarray, int]:
    """Compute (optionally capped) importance weights pi_e(a|x,l) / pi_b(a|x,l)."""
    clip_val = _validate_clip_max(clip_max, require_finite=False)
    ad, _, act, _, ps, pos = _normalize_bandit_arrays(
        action_dist,
        action=action,
        pscore=pscore,
        position=position,
    )
    assert act is not None and ps is not None
    rows = np.arange(ad.shape[0])
    with np.errstate(over="ignore", divide="ignore"):
        raw_iw = ad[rows, act, pos] / ps
    if not np.all(np.isfinite(raw_iw)):
        raise ValueError("Computed importance weights contain NaN or Inf values")
    if clip_val is None:
        return raw_iw, 0
    n_clipped = int(np.sum(raw_iw > clip_val))
    clipped_iw = np.minimum(raw_iw, clip_val)
    return clipped_iw, n_clipped


def _bootstrap_mean_ci(
    round_values: np.ndarray,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Nonparametric percentile bootstrap CI and SE for a sample mean."""
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    vals = validate_1d_finite(round_values, "round_values", allow_empty=False)
    n = vals.size
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_bootstrap), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.mean(vals[idx]))
    ci_low = float(np.quantile(boot, alpha / 2.0))
    ci_high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    std_error = float(np.std(boot, ddof=1))
    return ci_low, ci_high, std_error


def _bootstrap_sn_ci(
    numer: np.ndarray,
    denom: np.ndarray,
    offset: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Joint nonparametric bootstrap CI and SE for self-normalized estimators.

    Resamples (numer, denom[, offset]) with the same draw indices on every
    replicate and recomputes sum(numer_b) / sum(denom_b) inside each replicate.
    Draws with sum(denom_b) <= 0 are skipped and retried up to
    ``10 * n_bootstrap`` attempts, raising ``RuntimeError`` if fewer than
    ``n_bootstrap`` valid replicates are obtained.
    """
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    num = validate_1d_finite(numer, "numer", allow_empty=False)
    den = validate_1d_finite(denom, "denom", allow_empty=False)
    if num.shape != den.shape:
        raise ValueError(f"numer shape {num.shape} != denom shape {den.shape}")
    off: np.ndarray | None = None
    if offset is not None:
        off = validate_1d_finite(offset, "offset", allow_empty=False)
        if off.shape != num.shape:
            raise ValueError(f"offset shape {off.shape} != numer shape {num.shape}")

    n = num.size
    target_draws = int(n_bootstrap)
    max_attempts = 10 * target_draws
    attempts = 0
    rng = np.random.default_rng(int(seed))
    valid_draws: list[float] = []
    while len(valid_draws) < target_draws:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Self-normalized bootstrap exceeded {max_attempts} attempts while seeking "
                f"replicates with strictly positive weight sum "
                f"(completed {len(valid_draws)}/{target_draws})."
            )
        idx = rng.integers(0, n, size=n)
        d_sum = float(np.sum(den[idx]))
        if d_sum <= 0.0:
            continue
        ratio = float(np.sum(num[idx])) / d_sum
        if off is not None:
            valid_draws.append(float(np.mean(off[idx])) + ratio)
        else:
            valid_draws.append(ratio)

    boot = np.asarray(valid_draws, dtype=np.float64)
    ci_low = float(np.quantile(boot, alpha / 2.0))
    ci_high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    std_error = float(np.std(boot, ddof=1))
    return ci_low, ci_high, std_error


def _expected_q_under_policy(
    ad: np.ndarray,
    q: np.ndarray,
    pos: np.ndarray,
) -> np.ndarray:
    """Compute sum_a pi_e(a | x_i, l_i) * q_hat(x_i, a, l_i) per round."""
    rows = np.arange(ad.shape[0])
    # Transpose (n, K, L) -> (n, L, K) so fancy indices are adjacent -> guaranteed shape (n, K).
    q_hat_pos = q.transpose(0, 2, 1)[rows, pos, :]
    pi_e_pos = ad.transpose(0, 2, 1)[rows, pos, :]
    return np.sum(q_hat_pos * pi_e_pos, axis=1)


def estimate_dm(
    action_dist: np.ndarray,
    q_hat: np.ndarray,
    position: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> OPEResult:
    """Direct Method (DM) off-policy value estimator."""
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    if q_hat is None:
        raise ValueError("q_hat must not be None for DM")
    ad, q, _, _, _, pos = _normalize_bandit_arrays(
        action_dist,
        q_hat=q_hat,
        position=position,
    )
    assert q is not None
    n = ad.shape[0]
    round_rewards = _expected_q_under_policy(ad, q, pos)
    value = float(np.mean(round_rewards))
    ci_low, ci_high, std_error = _bootstrap_mean_ci(
        round_rewards, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    return OPEResult(
        estimator_name="dm",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        std_error=std_error,
        ess=float(n),
        ess_pct=100.0,
        max_weight=1.0,
        p99_weight=1.0,
        n_clipped=0,
        clip_max=None,
        n_rounds=n,
        round_rewards=round_rewards,
    )


def estimate_ips(
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    position: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> OPEResult:
    """Unclipped Inverse Probability Scoring / Weighting (IPS) estimator."""
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    ad, _, act, rew, ps, pos = _normalize_bandit_arrays(
        action_dist,
        action=action,
        reward=reward,
        pscore=pscore,
        position=position,
    )
    assert act is not None and rew is not None and ps is not None
    n = ad.shape[0]
    iw, _ = importance_weights(act, ps, ad, position=pos, clip_max=None)
    round_rewards = rew * iw
    value = float(np.mean(round_rewards))
    ci_low, ci_high, std_error = _bootstrap_mean_ci(
        round_rewards, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    ess, ess_pct, max_w, p99_w = _weight_diagnostics(iw)
    return OPEResult(
        estimator_name="ips",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        std_error=std_error,
        ess=ess,
        ess_pct=ess_pct,
        max_weight=max_w,
        p99_weight=p99_w,
        n_clipped=0,
        clip_max=None,
        n_rounds=n,
        round_rewards=round_rewards,
    )


def estimate_clipped_ips(
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    clip_max: float,
    position: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> OPEResult:
    """Clipped Inverse Probability Scoring (Clipped-IPS) estimator."""
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    clip_val = _validate_clip_max(clip_max, require_finite=True)
    assert clip_val is not None
    ad, _, act, rew, ps, pos = _normalize_bandit_arrays(
        action_dist,
        action=action,
        reward=reward,
        pscore=pscore,
        position=position,
    )
    assert act is not None and rew is not None and ps is not None
    n = ad.shape[0]
    iw, n_clipped = importance_weights(act, ps, ad, position=pos, clip_max=clip_val)
    round_rewards = rew * iw
    value = float(np.mean(round_rewards))
    ci_low, ci_high, std_error = _bootstrap_mean_ci(
        round_rewards, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    ess, ess_pct, max_w, p99_w = _weight_diagnostics(iw)
    return OPEResult(
        estimator_name=f"clipped_ips_{_format_clip_label(clip_val)}",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        std_error=std_error,
        ess=ess,
        ess_pct=ess_pct,
        max_weight=max_w,
        p99_weight=p99_w,
        n_clipped=n_clipped,
        clip_max=clip_val,
        n_rounds=n,
        round_rewards=round_rewards,
    )


def estimate_snips(
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    position: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> OPEResult:
    """Self-Normalized Inverse Probability Scoring (SNIPS) estimator.

    Warning
    -------
    ``round_rewards`` divides by the full-sample mean importance weight and
    must not be naively bootstrapped as an i.i.d. mean; use the joint ratio
    bootstrap CI (``ci_low``, ``ci_high``, ``std_error``) instead.
    """
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    ad, _, act, rew, ps, pos = _normalize_bandit_arrays(
        action_dist,
        action=action,
        reward=reward,
        pscore=pscore,
        position=position,
    )
    assert act is not None and rew is not None and ps is not None
    n = ad.shape[0]
    iw, _ = importance_weights(act, ps, ad, position=pos, clip_max=None)
    sum_w = float(np.sum(iw))
    if sum_w <= 0.0:
        raise ValueError("SNIPS is undefined when the sum of importance weights is <= 0")
    numer = rew * iw
    round_rewards = numer / float(np.mean(iw))
    value = float(np.sum(numer) / sum_w)
    ci_low, ci_high, std_error = _bootstrap_sn_ci(
        numer, iw, offset=None, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    ess, ess_pct, max_w, p99_w = _weight_diagnostics(iw)
    return OPEResult(
        estimator_name="snips",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        std_error=std_error,
        ess=ess,
        ess_pct=ess_pct,
        max_weight=max_w,
        p99_weight=p99_w,
        n_clipped=0,
        clip_max=None,
        n_rounds=n,
        round_rewards=round_rewards,
    )


def estimate_dr(
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    q_hat: np.ndarray,
    position: np.ndarray | None = None,
    clip_max: float | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> OPEResult:
    """Doubly Robust (DR, optionally weight-clipped) off-policy value estimator."""
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    clip_val = _validate_clip_max(clip_max, require_finite=False)
    if q_hat is None:
        raise ValueError("q_hat must not be None for DR")
    ad, q, act, rew, ps, pos = _normalize_bandit_arrays(
        action_dist,
        action=action,
        reward=reward,
        pscore=pscore,
        position=position,
        q_hat=q_hat,
    )
    assert q is not None and act is not None and rew is not None and ps is not None
    n = ad.shape[0]
    rows = np.arange(n)
    iw, n_clipped = importance_weights(act, ps, ad, position=pos, clip_max=clip_val)
    q_pi_e = _expected_q_under_policy(ad, q, pos)
    q_a = q[rows, act, pos]
    round_rewards = q_pi_e + iw * (rew - q_a)
    value = float(np.mean(round_rewards))
    ci_low, ci_high, std_error = _bootstrap_mean_ci(
        round_rewards, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    ess, ess_pct, max_w, p99_w = _weight_diagnostics(iw)
    name = "dr" if clip_val is None else f"clipped_dr_{_format_clip_label(clip_val)}"
    return OPEResult(
        estimator_name=name,
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        std_error=std_error,
        ess=ess,
        ess_pct=ess_pct,
        max_weight=max_w,
        p99_weight=p99_w,
        n_clipped=n_clipped,
        clip_max=clip_val,
        n_rounds=n,
        round_rewards=round_rewards,
    )


def estimate_sndr(
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    q_hat: np.ndarray,
    position: np.ndarray | None = None,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> OPEResult:
    """Self-Normalized Doubly Robust (SNDR) off-policy value estimator.

    Warning
    -------
    ``round_rewards`` uses the full-sample mean importance weight in the
    residual denominator and must not be naively bootstrapped as an i.i.d.
    mean; use the joint ratio bootstrap CI (``ci_low``, ``ci_high``,
    ``std_error``) instead.
    """
    _validate_bootstrap_params(n_bootstrap, alpha, seed)
    if q_hat is None:
        raise ValueError("q_hat must not be None for SNDR")
    ad, q, act, rew, ps, pos = _normalize_bandit_arrays(
        action_dist,
        action=action,
        reward=reward,
        pscore=pscore,
        position=position,
        q_hat=q_hat,
    )
    assert q is not None and act is not None and rew is not None and ps is not None
    n = ad.shape[0]
    rows = np.arange(n)
    iw, _ = importance_weights(act, ps, ad, position=pos, clip_max=None)
    sum_w = float(np.sum(iw))
    if sum_w <= 0.0:
        raise ValueError("SNDR is undefined when the sum of importance weights is <= 0")
    q_pi_e = _expected_q_under_policy(ad, q, pos)
    q_a = q[rows, act, pos]
    numer = iw * (rew - q_a)
    round_rewards = q_pi_e + numer / float(np.mean(iw))
    value = float(np.mean(q_pi_e) + np.sum(numer) / sum_w)
    ci_low, ci_high, std_error = _bootstrap_sn_ci(
        numer, iw, offset=q_pi_e, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    ess, ess_pct, max_w, p99_w = _weight_diagnostics(iw)
    return OPEResult(
        estimator_name="sndr",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        std_error=std_error,
        ess=ess,
        ess_pct=ess_pct,
        max_weight=max_w,
        p99_weight=p99_w,
        n_clipped=0,
        clip_max=None,
        n_rounds=n,
        round_rewards=round_rewards,
    )


def evaluate_all_ope_estimators(
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    q_hat: np.ndarray,
    position: np.ndarray | None = None,
    clip_thresholds: tuple[float, ...] | list[float] = (5.0, 10.0, 20.0, 50.0),
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, OPEResult]:
    """Run DM, IPS, SNIPS, DR, SNDR, and Clipped-IPS across configured thresholds."""
    results: dict[str, OPEResult] = {
        "dm": estimate_dm(
            action_dist=action_dist,
            q_hat=q_hat,
            position=position,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        ),
        "ips": estimate_ips(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            position=position,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        ),
        "snips": estimate_snips(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            position=position,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        ),
        "dr": estimate_dr(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            q_hat=q_hat,
            position=position,
            clip_max=None,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        ),
        "sndr": estimate_sndr(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            q_hat=q_hat,
            position=position,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        ),
    }
    for thresh in clip_thresholds:
        clip_val = _validate_clip_max(thresh, require_finite=True)
        assert clip_val is not None
        res = estimate_clipped_ips(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            clip_max=clip_val,
            position=position,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        )
        results[res.estimator_name] = res
    return results


def _build_reward_estimator(
    model_type: str,
    is_binary: bool,
    n_samples: int,
    seed: int,
) -> Any:
    if model_type == "logistic":
        if not is_binary:
            raise ValueError("model_type='logistic' requires binary reward in {0, 1}")
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
    if model_type == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        )
    if model_type == "lgbm":
        import lightgbm as lgb

        n_jobs = 1 if n_samples < 50_000 else -1
        common_kwargs: dict[str, Any] = {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        return lgb.LGBMClassifier(**common_kwargs) if is_binary else lgb.LGBMRegressor(**common_kwargs)
    raise ValueError(f"Unsupported model_type={model_type!r}; expected 'lgbm', 'logistic', or 'ridge'")


def fit_crossfit_reward_model(
    X: np.ndarray,
    action: np.ndarray,
    reward: np.ndarray,
    n_actions: int,
    position: np.ndarray | None = None,
    len_list: int = 1,
    n_folds: int = 5,
    seed: int = 42,
    model_type: str = "lgbm",
    binary_reward: bool | None = None,
) -> np.ndarray:
    """Fit a strictly K-fold cross-fitted out-of-fold reward model q_hat(x, a, l).

    Returns array of shape (n_rounds, n_actions, len_list) where every row i is
    predicted exclusively by a model trained without row i.
    """
    from sklearn.model_selection import KFold, StratifiedKFold

    if model_type not in ("lgbm", "logistic", "ridge"):
        raise ValueError(
            f"Unsupported model_type={model_type!r}; expected 'lgbm', 'logistic', or 'ridge'"
        )
    for val, name, minimum in (
        (n_actions, "n_actions", 1),
        (len_list, "len_list", 1),
        (n_folds, "n_folds", 2),
    ):
        if not isinstance(val, (int, np.integer)) or isinstance(val, bool) or int(val) < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    n_actions_i = int(n_actions)
    len_list_i = int(len_list)
    n_folds_i = int(n_folds)
    seed_i = int(seed)

    if X is None:
        raise ValueError("X must not be None")
    x_raw = np.asarray(X)
    if x_raw.ndim != 2 or x_raw.shape[0] == 0 or x_raw.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2D array, got shape {x_raw.shape}")
    if x_raw.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"X must be numeric, got dtype {x_raw.dtype}")
    x_arr = x_raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("X contains NaN or Inf values")

    n_rounds, d_x = x_arr.shape
    if n_rounds < n_folds_i:
        raise ValueError(f"n_rounds ({n_rounds}) must be >= n_folds ({n_folds_i})")

    act = _validate_index_array(action, "action", n_rounds, n_actions_i)
    rew = validate_1d_finite(reward, "reward", allow_empty=False)
    if rew.shape[0] != n_rounds:
        raise ValueError(f"reward length {rew.shape[0]} does not match X rows {n_rounds}")
    if position is None:
        pos = np.zeros(n_rounds, dtype=np.int64)
    else:
        pos = _validate_index_array(position, "position", n_rounds, len_list_i)

    is_binary_values = bool(np.all((rew == 0.0) | (rew == 1.0)))
    if binary_reward is None:
        is_binary = is_binary_values
    else:
        if not isinstance(binary_reward, bool):
            raise ValueError(f"binary_reward must be bool or None, got {binary_reward!r}")
        is_binary = binary_reward
        if is_binary and not is_binary_values:
            raise ValueError("binary_reward=True requires all rewards strictly in {0, 1}")

    if model_type == "logistic" and not is_binary:
        raise ValueError("model_type='logistic' requires binary reward in {0, 1}")

    use_pos_ohe = len_list_i > 1
    d_pos = len_list_i if use_pos_ohe else 0
    d_aug = d_x + n_actions_i + d_pos

    x_aug = np.zeros((n_rounds, d_aug), dtype=np.float64)
    x_aug[:, :d_x] = x_arr
    rows_all = np.arange(n_rounds)
    x_aug[rows_all, d_x + act] = 1.0
    if use_pos_ohe:
        x_aug[rows_all, d_x + n_actions_i + pos] = 1.0

    y_target = rew.astype(np.int64) if is_binary else rew
    if is_binary:
        n_pos = int(np.sum(y_target == 1))
        n_neg = n_rounds - n_pos
        if min(n_pos, n_neg) >= n_folds_i:
            splitter = StratifiedKFold(n_splits=n_folds_i, shuffle=True, random_state=seed_i)
            splits = splitter.split(x_aug, y_target)
        else:
            splitter = KFold(n_splits=n_folds_i, shuffle=True, random_state=seed_i)
            splits = splitter.split(x_aug)
    else:
        splitter = KFold(n_splits=n_folds_i, shuffle=True, random_state=seed_i)
        splits = splitter.split(x_aug)

    q_hat = np.empty((n_rounds, n_actions_i, len_list_i), dtype=np.float64)
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        x_tr = x_aug[train_idx]
        y_tr = y_target[train_idx]
        n_val = val_idx.size

        if is_binary and np.unique(y_tr).size < 2:
            q_hat[val_idx, :, :] = float(y_tr[0])
            continue

        model = _build_reward_estimator(
            model_type=model_type,
            is_binary=is_binary,
            n_samples=train_idx.size,
            seed=seed_i + fold_idx,
        )
        model.fit(x_tr, y_tr)
        pos_col: int | None = None
        if is_binary and model_type in ("lgbm", "logistic"):
            classes = getattr(model, "classes_", None)
            if classes is not None:
                pos_matches = np.flatnonzero(np.asarray(classes) == 1)
                pos_col = int(pos_matches[0]) if pos_matches.size > 0 else -1

        # Reuse a single validation buffer to avoid allocating (n_val * K * L, d_aug).
        x_val_buf = np.zeros((n_val, d_aug), dtype=np.float64)
        x_val_buf[:, :d_x] = x_arr[val_idx]
        for l_idx in range(len_list_i):
            if use_pos_ohe:
                x_val_buf[:, d_x + n_actions_i :] = 0.0
                x_val_buf[:, d_x + n_actions_i + l_idx] = 1.0
            for a_idx in range(n_actions_i):
                x_val_buf[:, d_x : d_x + n_actions_i] = 0.0
                x_val_buf[:, d_x + a_idx] = 1.0
                if is_binary and model_type in ("lgbm", "logistic"):
                    probs = model.predict_proba(x_val_buf)
                    if pos_col is None:
                        preds = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
                    elif pos_col >= 0:
                        preds = probs[:, pos_col]
                    else:
                        preds = np.zeros(n_val, dtype=np.float64)
                else:
                    preds = model.predict(x_val_buf)
                q_hat[val_idx, a_idx, l_idx] = preds

    if is_binary:
        np.clip(q_hat, 0.0, 1.0, out=q_hat)
    if not np.all(np.isfinite(q_hat)):
        raise ValueError("Cross-fitted q_hat contains NaN or Inf values")
    return q_hat


def _generate_synthetic_bandit_benchmark(
    n_rounds: int = 5000,
    n_actions: int = 5,
    n_features: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a reproducible single-position contextual bandit benchmark with oracle value."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rounds, n_features))
    weights_true = rng.normal(scale=0.6, size=(n_actions, n_features))
    bias_true = np.linspace(-0.4, 0.5, n_actions)
    logits_true = x @ weights_true.T + bias_true
    mu_true = 1.0 / (1.0 + np.exp(-logits_true))

    # Logging policy: non-uniform, covariate-dependent softmax with temperature=1.5.
    logits_b = 0.35 * (x @ weights_true.T)
    logits_b -= np.max(logits_b, axis=1, keepdims=True)
    exp_b = np.exp(logits_b)
    pi_b = exp_b / np.sum(exp_b, axis=1, keepdims=True)

    # Sample actions from pi_b.
    cdf = np.cumsum(pi_b, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(n_rounds)[:, np.newaxis]
    action = np.argmax(u <= cdf, axis=1).astype(np.int64)
    rows = np.arange(n_rounds)
    pscore = pi_b[rows, action]
    reward = rng.binomial(1, mu_true[rows, action]).astype(np.float64)

    # Target evaluation policy: sharper preference toward high true-reward actions.
    logits_e = 1.2 * logits_true
    logits_e -= np.max(logits_e, axis=1, keepdims=True)
    exp_e = np.exp(logits_e)
    pi_e = exp_e / np.sum(exp_e, axis=1, keepdims=True)
    action_dist = pi_e[:, :, np.newaxis]

    true_policy_value = float(np.mean(np.sum(pi_e * mu_true, axis=1)))
    return {
        "context": x,
        "action": action,
        "position": np.zeros(n_rounds, dtype=np.int64),
        "reward": reward,
        "pscore": pscore,
        "action_dist": action_dist,
        "n_actions": n_actions,
        "len_list": 1,
        "true_policy_value": true_policy_value,
    }


def _build_obd_eval_policy(
    train_action: np.ndarray,
    train_reward: np.ndarray,
    train_position: np.ndarray,
    n_eval: int,
    n_actions: int,
    len_list: int,
    temperature: float = 12.0,
) -> np.ndarray:
    """Build a held-out evaluation policy from train-split empirical click rates."""
    pi_per_pos = np.empty((n_actions, len_list), dtype=np.float64)
    global_ctr = (float(np.sum(train_reward)) + 1.0) / (float(train_reward.size) + 10.0)
    for l_idx in range(len_list):
        mask_l = train_position == l_idx
        scores = np.full(n_actions, global_ctr, dtype=np.float64)
        for a_idx in range(n_actions):
            mask_al = mask_l & (train_action == a_idx)
            cnt = int(np.sum(mask_al))
            clicks = float(np.sum(train_reward[mask_al]))
            scores[a_idx] = (clicks + 10.0 * global_ctr) / (float(cnt) + 10.0)
        logits = temperature * (scores - np.max(scores))
        exp_scores = np.exp(logits)
        pi_per_pos[:, l_idx] = exp_scores / np.sum(exp_scores)
    return np.broadcast_to(pi_per_pos[np.newaxis, :, :], (n_eval, n_actions, len_list)).copy()


def _verify_benchmark_against_obp(
    *,
    reward: np.ndarray,
    action: np.ndarray,
    pscore: np.ndarray,
    action_dist: np.ndarray,
    q_hat: np.ndarray,
    position: np.ndarray,
    clip_thresholds: tuple[float, ...],
    obp_atol: float,
    n_bootstrap: int,
    alpha: float,
    seed: int,
    obp_estimators_cls: dict[str, Any],
) -> dict[str, Any]:
    our_results = evaluate_all_ope_estimators(
        reward=reward,
        action=action,
        pscore=pscore,
        action_dist=action_dist,
        q_hat=q_hat,
        position=position,
        clip_thresholds=clip_thresholds,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        seed=seed,
    )

    obp_values: dict[str, float] = {
        "dm": float(
            obp_estimators_cls["DirectMethod"]().estimate_policy_value(
                action_dist=action_dist,
                estimated_rewards_by_reg_model=q_hat,
                position=position,
            )
        ),
        "ips": float(
            obp_estimators_cls["InverseProbabilityWeighting"]().estimate_policy_value(
                reward=reward,
                action=action,
                pscore=pscore,
                action_dist=action_dist,
                position=position,
            )
        ),
        "snips": float(
            obp_estimators_cls["SelfNormalizedInverseProbabilityWeighting"]().estimate_policy_value(
                reward=reward,
                action=action,
                pscore=pscore,
                action_dist=action_dist,
                position=position,
            )
        ),
        "dr": float(
            obp_estimators_cls["DoublyRobust"]().estimate_policy_value(
                reward=reward,
                action=action,
                pscore=pscore,
                action_dist=action_dist,
                estimated_rewards_by_reg_model=q_hat,
                position=position,
            )
        ),
        "sndr": float(
            obp_estimators_cls["SelfNormalizedDoublyRobust"]().estimate_policy_value(
                reward=reward,
                action=action,
                pscore=pscore,
                action_dist=action_dist,
                estimated_rewards_by_reg_model=q_hat,
                position=position,
            )
        ),
    }
    for thresh in clip_thresholds:
        key = f"clipped_ips_{_format_clip_label(float(thresh))}"
        obp_values[key] = float(
            obp_estimators_cls["InverseProbabilityWeighting"](
                lambda_=float(thresh), estimator_name=key
            ).estimate_policy_value(
                reward=reward,
                action=action,
                pscore=pscore,
                action_dist=action_dist,
                position=position,
            )
        )

    parity: dict[str, dict[str, Any]] = {}
    max_abs_diff = 0.0
    all_passed = True
    for name, obp_val in obp_values.items():
        our_val = float(our_results[name].value)
        abs_diff = abs(our_val - obp_val)
        passed = abs_diff <= obp_atol
        max_abs_diff = max(max_abs_diff, abs_diff)
        all_passed = all_passed and passed
        parity[name] = {
            "our_value": our_val,
            "obp_value": obp_val,
            "abs_diff": abs_diff,
            "passed": bool(passed),
        }

    return {
        "estimators": {k: v.to_dict(include_round_rewards=False) for k, v in our_results.items()},
        "obp_parity": parity,
        "max_abs_diff": float(max_abs_diff),
        "all_passed": bool(all_passed),
    }


def run_phase_4(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run Phase 4 OPE benchmarks and verify exact parity against `obp`.

    Lazily imports `obp` solely inside this runner for dataset loading and
    verification assertions. Writes `reports/metrics_phase_4.json`.
    """
    import obp
    from obp.ope import (
        DirectMethod,
        DoublyRobust,
        InverseProbabilityWeighting,
        SelfNormalizedDoublyRobust,
        SelfNormalizedInverseProbabilityWeighting,
    )

    from .obp_compat import load_open_bandit_dataset

    cfg = load_config() if config is None else config
    seed = int(cfg["seed"])
    n_bootstrap = int(cfg["uplift"]["bootstrap_resamples"])
    alpha = float(cfg["uplift"]["ci_alpha"])
    n_folds = int(cfg["uplift"]["n_folds_crossfit"])
    clip_thresholds = tuple(float(c) for c in cfg["ope"]["clip_thresholds"])
    obp_atol = float(cfg["ope"]["obp_atol"])
    max_ram_gb = float(cfg["profiling"]["max_ram_gb"])
    obd_dir = resolve_path(cfg["datasets"]["obd_dir"])

    obp_cls = {
        "DirectMethod": DirectMethod,
        "InverseProbabilityWeighting": InverseProbabilityWeighting,
        "SelfNormalizedInverseProbabilityWeighting": SelfNormalizedInverseProbabilityWeighting,
        "DoublyRobust": DoublyRobust,
        "SelfNormalizedDoublyRobust": SelfNormalizedDoublyRobust,
    }

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        # Benchmark 1: Synthetic single-position contextual bandit with oracle value.
        syn = _generate_synthetic_bandit_benchmark(
            n_rounds=5000, n_actions=5, n_features=8, seed=seed
        )
        syn_q_hat = fit_crossfit_reward_model(
            X=syn["context"],
            action=syn["action"],
            reward=syn["reward"],
            n_actions=syn["n_actions"],
            position=syn["position"],
            len_list=syn["len_list"],
            n_folds=n_folds,
            seed=seed,
            model_type="lgbm",
            binary_reward=True,
        )
        syn_report = _verify_benchmark_against_obp(
            reward=syn["reward"],
            action=syn["action"],
            pscore=syn["pscore"],
            action_dist=syn["action_dist"],
            q_hat=syn_q_hat,
            position=syn["position"],
            clip_thresholds=clip_thresholds,
            obp_atol=obp_atol,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
            obp_estimators_cls=obp_cls,
        )
        syn_report["n_rounds"] = int(syn["reward"].size)
        syn_report["n_actions"] = int(syn["n_actions"])
        syn_report["len_list"] = int(syn["len_list"])
        syn_report["true_policy_value"] = float(syn["true_policy_value"])

        # Benchmark 2: Real ZOZOTOWN Open Bandit Dataset (multi-position, len_list=3).
        local_men_csv = obd_dir / "random" / "men" / "men.csv"
        if local_men_csv.exists():
            obd_campaign = "men"
            obd_source = "local_full"
            obd_path: Any = obd_dir
        else:
            obd_source = "obp_sample"
            obd_path = None
            obd_campaign = "men"

        try:
            bandit_feedback = load_open_bandit_dataset(
                behavior_policy="random",
                campaign=obd_campaign,
                data_path=obd_path,
            )
        except FileNotFoundError:
            # Built-in obp wheel sample typically ships random/all only.
            obd_campaign = "all"
            obd_source = "obp_sample"
            bandit_feedback = load_open_bandit_dataset(
                behavior_policy="random",
                campaign=obd_campaign,
                data_path=None,
            )

        rng = np.random.default_rng(seed)
        n_total = int(bandit_feedback["n_rounds"])
        perm = rng.permutation(n_total)
        split = n_total // 2
        train_idx, eval_idx = perm[:split], perm[split:]

        n_actions_obd = int(bandit_feedback["n_actions"])
        len_list_obd = int(np.max(bandit_feedback["position"])) + 1

        obd_action_dist = _build_obd_eval_policy(
            train_action=np.asarray(bandit_feedback["action"])[train_idx],
            train_reward=np.asarray(bandit_feedback["reward"], dtype=np.float64)[train_idx],
            train_position=np.asarray(bandit_feedback["position"])[train_idx],
            n_eval=eval_idx.size,
            n_actions=n_actions_obd,
            len_list=len_list_obd,
        )
        eval_x = np.asarray(bandit_feedback["context"], dtype=np.float64)[eval_idx]
        eval_action = np.asarray(bandit_feedback["action"])[eval_idx]
        eval_reward = np.asarray(bandit_feedback["reward"], dtype=np.float64)[eval_idx]
        eval_pscore = np.asarray(bandit_feedback["pscore"], dtype=np.float64)[eval_idx]
        eval_position = np.asarray(bandit_feedback["position"])[eval_idx]

        obd_q_hat = fit_crossfit_reward_model(
            X=eval_x,
            action=eval_action,
            reward=eval_reward,
            n_actions=n_actions_obd,
            position=eval_position,
            len_list=len_list_obd,
            n_folds=n_folds,
            seed=seed,
            model_type="lgbm",
            binary_reward=True,
        )
        obd_report = _verify_benchmark_against_obp(
            reward=eval_reward,
            action=eval_action,
            pscore=eval_pscore,
            action_dist=obd_action_dist,
            q_hat=obd_q_hat,
            position=eval_position,
            clip_thresholds=clip_thresholds,
            obp_atol=obp_atol,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
            obp_estimators_cls=obp_cls,
        )
        obd_report["behavior_policy"] = "random"
        obd_report["campaign"] = obd_campaign
        obd_report["obd_source"] = obd_source
        obd_report["n_rounds_total"] = n_total
        obd_report["n_rounds"] = int(eval_idx.size)
        obd_report["n_actions"] = n_actions_obd
        obd_report["len_list"] = len_list_obd

    tracker.assert_within_limit()

    max_abs_diff_overall = max(syn_report["max_abs_diff"], obd_report["max_abs_diff"])
    all_passed = bool(syn_report["all_passed"] and obd_report["all_passed"])
    if not all_passed:
        raise AssertionError(
            f"OBP parity verification failed: max_abs_diff={max_abs_diff_overall:.3e} > {obp_atol:.3e}"
        )

    report: dict[str, Any] = {
        "phase": 4,
        "seed": seed,
        "obp_version": getattr(obp, "__version__", "unknown"),
        "obp_atol": obp_atol,
        "all_parity_passed": all_passed,
        "max_abs_diff_overall": float(max_abs_diff_overall),
        "benchmarks": {
            "synthetic_single_pos": syn_report,
            f"zozotown_random_{obd_campaign}": obd_report,
        },
        "profiling": tracker.summary_dict(),
    }
    out_path = resolve_path("reports/metrics_phase_4.json")
    save_json(report, out_path, allow_nan=False)
    return report


if __name__ == "__main__":
    summary = run_phase_4()
    print(
        f"Phase 4 complete | obp={summary['obp_version']} | "
        f"max_abs_diff={summary['max_abs_diff_overall']:.3e} | "
        f"passed={summary['all_parity_passed']} | "
        f"peak_rss={summary['profiling']['peak_rss_mb']:.1f} MB | "
        f"elapsed={summary['profiling']['elapsed_s']:.2f}s"
    )
    for bench_name, bench in summary["benchmarks"].items():
        print(f"\n[{bench_name}] n={bench['n_rounds']}, K={bench['n_actions']}, L={bench['len_list']}")
        for est_name, est in bench["estimators"].items():
            diff = bench["obp_parity"][est_name]["abs_diff"]
            print(
                f"  {est_name:16s} val={est['value']:.6f} "
                f"CI=[{est['ci_low']:.6f}, {est['ci_high']:.6f}] "
                f"ESS={est['ess']:.1f} ({est['ess_pct']:.1f}%) "
                f"max_w={est['max_weight']:.2f} |diff|={diff:.2e}"
            )
