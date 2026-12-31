"""Synthetic counterfactual uplift and contextual bandit data-generating processes.

This module provides deterministic, analytically verifiable synthetic datasets
for Phase 1 validation, cross-fitted meta-learner benchmarking, and off-policy
evaluation (OPE) overlap stress tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.causal.config import load_config, resolve_path
from src.causal.utils import PeakMemoryTracker, save_json, set_global_seed

SEGMENT_NAMES: tuple[str, ...] = (
    "sure_thing",
    "persuadable",
    "lost_cause",
    "sleeping_dog",
)


@dataclass
class SyntheticUpliftDataset:
    """Container for synthetic potential-outcomes uplift data."""

    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    y0: np.ndarray
    y1: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray
    tau: np.ndarray
    propensity: np.ndarray
    segment: np.ndarray
    metadata: dict[str, Any]


@dataclass
class SyntheticBanditDataset:
    """Container for synthetic logged contextual bandit data (OBP-compatible shapes)."""

    X: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    pscore: np.ndarray
    action_dist_behavior: np.ndarray
    action_dist_eval: np.ndarray
    q_true: np.ndarray
    true_eval_value: float
    position: np.ndarray
    n_actions: int
    metadata: dict[str, Any]


def _validate_int(value: Any, name: str, min_value: int) -> int:
    """Validate that value is an integer (not bool) >= min_value."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _validate_float(
    value: Any,
    name: str,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    """Validate that value is a finite real scalar (not bool) within bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite numeric scalar, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not strict_min and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None:
        if strict_max and out >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {out}")
        if not strict_max and out > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _validate_bool(value: Any, name: str) -> bool:
    """Validate that value is strictly a boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return bool(value)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise logistic sigmoid without overflow warnings."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _sample_block_gaussian(
    rng: np.random.Generator,
    n_rows: int,
    n_features: int,
    block_size: int = 4,
    block_rhos: tuple[float, ...] = (0.50, 0.35, 0.45),
) -> np.ndarray:
    """Sample correlated standard-normal covariates with a block-diagonal covariance matrix."""
    cov = np.eye(n_features, dtype=np.float64)
    for block_idx, start in enumerate(range(0, n_features, block_size)):
        end = min(start + block_size, n_features)
        if end - start <= 1:
            continue
        rho = block_rhos[block_idx] if block_idx < len(block_rhos) else block_rhos[-1]
        block = np.full((end - start, end - start), rho, dtype=np.float64)
        np.fill_diagonal(block, 1.0)
        cov[start:end, start:end] = block

    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_rows, n_features))
    return (z @ chol.T).astype(np.float64, copy=False)


def _classify_segments(mu0: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Classify each unit into one of the four canonical uplift segments."""
    segments = np.full(mu0.shape[0], "lost_cause", dtype="<U12")
    sure_mask = mu0 >= 0.40
    segments[sure_mask] = "sure_thing"
    segments[tau < -0.03] = "sleeping_dog"
    segments[tau > 0.05] = "persuadable"
    return segments


def _segment_summary(
    mu0: np.ndarray, mu1: np.ndarray, tau: np.ndarray, segment: np.ndarray
) -> dict[str, dict[str, float | int]]:
    """Compute counts, shares, and conditional outcome/CATE summaries per segment."""
    n = int(segment.shape[0])
    out: dict[str, dict[str, float | int]] = {}
    for name in SEGMENT_NAMES:
        mask = segment == name
        count = int(np.sum(mask))
        if count == 0:
            out[name] = {
                "count": 0,
                "share": 0.0,
                "mean_mu0": 0.0,
                "mean_mu1": 0.0,
                "mean_tau": 0.0,
                "mean_abs_tau": 0.0,
            }
        else:
            out[name] = {
                "count": count,
                "share": round(count / n, 6),
                "mean_mu0": round(float(np.mean(mu0[mask])), 6),
                "mean_mu1": round(float(np.mean(mu1[mask])), 6),
                "mean_tau": round(float(np.mean(tau[mask])), 6),
                "mean_abs_tau": round(float(np.mean(np.abs(tau[mask]))), 6),
            }
    return out


def generate_synthetic_uplift_data(
    n_samples: int = 50000,
    n_features: int = 12,
    confounding_strength: float = 1.0,
    p_min: float = 0.10,
    noise_std: float = 0.0,
    binary_outcome: bool = True,
    seed: int = 42,
) -> SyntheticUpliftDataset:
    """Generate a synthetic potential-outcomes dataset with all four uplift segments.

    Covariates follow a block-correlated standard normal distribution. Baseline
    conversion probability mu0(x) and treatment effect tau(x) are smooth nonlinear
    functions of the first four covariates, partitioning the population into
    substantial groups of sure things (high mu0, near-zero tau), persuadables
    (moderate mu0, strongly positive tau), sleeping dogs (moderate-to-high mu0,
    negative tau), and lost causes (low mu0, near-zero tau).

    When confounding_strength > 0, treatment propensity e(x) is positively
    correlated with mu0(x) (mimicking marketing policies that target likely
    buyers) and strictly bounded inside [p_min, 1 - p_min].
    """
    n_samples = _validate_int(n_samples, "n_samples", min_value=100)
    n_features = _validate_int(n_features, "n_features", min_value=4)
    confounding_strength = _validate_float(
        confounding_strength, "confounding_strength", min_value=0.0
    )
    p_min = _validate_float(
        p_min, "p_min", min_value=0.0, max_value=0.5, strict_min=True, strict_max=True
    )
    noise_std = _validate_float(noise_std, "noise_std", min_value=0.0)
    binary_outcome = _validate_bool(binary_outcome, "binary_outcome")
    seed = _validate_int(seed, "seed", min_value=0)

    rng = np.random.default_rng(seed)
    X = _sample_block_gaussian(
        rng,
        n_rows=n_samples,
        n_features=n_features,
        block_size=4,
        block_rhos=(0.50, 0.35, 0.45),
    )

    x0 = X[:, 0]
    x1 = X[:, 1]
    x2 = X[:, 2]
    x3 = X[:, 3]

    # Smooth C-infinity quadrant gates over (x0, x1) yield crisp, learnable segments:
    #   (x0 > 0, x1 > 0) -> sure_thing    (~27.5%): high mu0, near-zero tau
    #   (x0 > 0, x1 < 0) -> persuadable   (~22.5%): moderate mu0, strong positive tau
    #   (x0 < 0, x1 > 0) -> sleeping_dog  (~22.5%): moderate-to-high mu0, negative tau
    #   (x0 < 0, x1 < 0) -> lost_cause    (~27.5%): low mu0, near-zero tau
    gate_sharpness = 10.0
    g0 = _sigmoid(gate_sharpness * x0)
    g1 = _sigmoid(gate_sharpness * x1)

    w_sure = g0 * g1
    w_pers = g0 * (1.0 - g1)
    w_dog = (1.0 - g0) * g1
    w_lost = (1.0 - g0) * (1.0 - g1)

    # Nonlinear within-segment surfaces using (x2, x3) so meta-learners must model interactions.
    mu0_sure = 0.70 + 0.08 * np.tanh(0.7 * x2 + 0.3 * (x3**2 - 1.0))
    tau_sure = 0.004 * np.tanh(x2 - x3)

    mu0_pers = 0.20 + 0.07 * np.tanh(0.6 * x2 * x3)
    tau_pers = 0.265 + 0.065 * np.tanh(0.7 * x2 - 0.4 * (x3**2 - 1.0))

    mu0_dog = 0.46 + 0.09 * np.tanh(0.5 * x2 + 0.4 * x3)
    tau_dog = -0.155 + 0.045 * np.tanh(0.6 * x2 * x3)

    mu0_lost = 0.06 + 0.025 * np.tanh(0.5 * x2 - 0.5 * x3)
    tau_lost = 0.002 * np.tanh(x3)

    mu0 = w_sure * mu0_sure + w_pers * mu0_pers + w_dog * mu0_dog + w_lost * mu0_lost
    tau_raw = w_sure * tau_sure + w_pers * tau_pers + w_dog * tau_dog + w_lost * tau_lost
    mu0 = np.clip(mu0, 0.02, 0.85).astype(np.float64, copy=False)

    if binary_outcome:
        mu1 = np.clip(mu0 + tau_raw, 0.001, 0.999).astype(np.float64, copy=False)
        # Define tau identically from clipped potential means: E[Y(1)-Y(0)|X] == tau(X).
        tau = (mu1 - mu0).astype(np.float64, copy=False)
        y0 = (rng.random(n_samples) < mu0).astype(np.float64)
        y1 = (rng.random(n_samples) < mu1).astype(np.float64)
    else:
        mu1 = (mu0 + tau_raw).astype(np.float64, copy=False)
        tau = tau_raw.astype(np.float64, copy=True)
        if noise_std > 0.0:
            y0 = mu0 + rng.normal(0.0, noise_std, size=n_samples)
            y1 = mu1 + rng.normal(0.0, noise_std, size=n_samples)
        else:
            y0 = mu0.copy()
            y1 = mu1.copy()

    if confounding_strength == 0.0:
        propensity = np.full(n_samples, 0.5, dtype=np.float64)
    else:
        raw_logit = 2.0 * (mu0 - float(np.mean(mu0))) + 0.35 * x0 + 0.20 * x2
        std = float(np.std(raw_logit))
        z_score = (raw_logit - float(np.mean(raw_logit))) / (std if std > 1e-12 else 1.0)
        propensity = p_min + (1.0 - 2.0 * p_min) * _sigmoid(confounding_strength * z_score)
        # Guard against float64 rounding (e.g., 0.05 + 0.9 == 0.9500000000000001).
        propensity = np.clip(propensity, p_min, 1.0 - p_min).astype(np.float64, copy=False)

    t = (rng.random(n_samples) < propensity).astype(np.int64)
    y = np.where(t == 1, y1, y0).astype(np.float64, copy=False)
    segment = _classify_segments(mu0, tau)

    metadata: dict[str, Any] = {
        "n_samples": n_samples,
        "n_features": n_features,
        "confounding_strength": confounding_strength,
        "p_min": p_min,
        "noise_std": noise_std,
        "binary_outcome": binary_outcome,
        "seed": seed,
        "true_ate": float(np.mean(tau)),
        "empirical_ate": float(np.mean(y1 - y0)),
        "treated_rate": float(np.mean(t)),
        "segment_shares": {
            name: float(np.mean(segment == name)) for name in SEGMENT_NAMES
        },
    }

    return SyntheticUpliftDataset(
        X=X,
        t=t,
        y=y,
        y0=y0,
        y1=y1,
        mu0=mu0,
        mu1=mu1,
        tau=tau,
        propensity=propensity,
        segment=segment,
        metadata=metadata,
    )


def generate_synthetic_bandit_data(
    n_rounds: int = 10000,
    n_actions: int = 4,
    n_features: int = 10,
    p_min: float = 0.10,
    behavior_temp: float = 2.5,
    eval_temp: float = 4.0,
    binary_reward: bool = True,
    seed: int = 42,
) -> SyntheticBanditDataset:
    """Generate logged contextual bandit feedback with a misaligned logging policy.

    True expected rewards q(x, a) lie strictly in (0.05, 0.85) and include
    quadratic and sinusoidal interaction terms so linear reward models (DM) are
    mildly misspecified. The behavior policy pi_0 is anti-aligned with q(x, a) on
    ~75% of contexts while strictly maintaining pi_0(a | x) >= p_min and exact
    row-simplex normalization.
    """
    n_rounds = _validate_int(n_rounds, "n_rounds", min_value=50)
    n_actions = _validate_int(n_actions, "n_actions", min_value=2)
    n_features = _validate_int(n_features, "n_features", min_value=2)
    p_min = _validate_float(
        p_min,
        "p_min",
        min_value=0.0,
        max_value=1.0 / n_actions,
        strict_min=True,
        strict_max=True,
    )
    behavior_temp = _validate_float(behavior_temp, "behavior_temp", min_value=0.0)
    eval_temp = _validate_float(eval_temp, "eval_temp", min_value=0.0)
    binary_reward = _validate_bool(binary_reward, "binary_reward")
    seed = _validate_int(seed, "seed", min_value=0)

    rng = np.random.default_rng(seed)
    X = _sample_block_gaussian(
        rng,
        n_rows=n_rounds,
        n_features=n_features,
        block_size=4,
        block_rhos=(0.45, 0.35, 0.40),
    )

    # Nonlinear true reward function q(x, a) in (0.05, 0.85).
    w_lin = rng.normal(0.0, 0.8 / math.sqrt(n_features), size=(n_actions, n_features))
    w_quad = rng.normal(0.0, 1.0 / math.sqrt(n_features), size=(n_actions, n_features))
    w_cross = rng.normal(
        0.0, 1.2 / math.sqrt(max(n_features - 1, 1)), size=(n_actions, n_features - 1)
    )
    action_bias = np.linspace(-0.25, 0.25, n_actions, dtype=np.float64)

    x_quad = np.clip(X**2 - 1.0, -3.0, 3.0)
    x_cross = np.sin(X[:, :-1] * X[:, 1:])
    logits = (
        X @ w_lin.T
        + x_quad @ w_quad.T
        + x_cross @ w_cross.T
        + action_bias[None, :]
    )
    q_mat = np.clip(0.05 + 0.80 * _sigmoid(logits), 0.05 + 1e-6, 0.85 - 1e-6)
    q_true = q_mat[:, :, None].astype(np.float64, copy=False)

    # Misaligned logging policy: anti-aligned with q_true on ~75% of contexts.
    region_sign = np.where(X[:, 0] > -0.674, -1.0, 0.6)[:, None]
    q_centered = q_mat - np.mean(q_mat, axis=1, keepdims=True)
    s_0 = region_sign * (4.0 * q_centered) + rng.normal(0.0, 0.15, size=(n_rounds, n_actions))
    pi_0_raw = _softmax(behavior_temp * s_0)

    target_excess = 1.0 - n_actions * p_min
    pi_0 = p_min + target_excess * pi_0_raw
    # Renormalize only excess mass above p_min so rows sum to 1.0 without dipping below p_min.
    excess = np.maximum(pi_0 - p_min, 0.0)
    excess_sum = np.sum(excess, axis=1, keepdims=True)
    safe_sum = np.where(excess_sum > 0.0, excess_sum, 1.0)
    pi_0 = p_min + excess * (target_excess / safe_sum)

    pi_e = _softmax(eval_temp * q_mat)
    true_eval_value = float(np.mean(np.sum(pi_e * q_mat, axis=1)))
    true_behavior_value = float(np.mean(np.sum(pi_0 * q_mat, axis=1)))

    cdf = np.cumsum(pi_0, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((n_rounds, 1))
    action = np.argmax(u < cdf, axis=1).astype(np.int64)

    row_idx = np.arange(n_rounds)
    pscore = pi_0[row_idx, action].astype(np.float64, copy=True)
    chosen_q = q_mat[row_idx, action]
    if binary_reward:
        reward = (rng.random(n_rounds) < chosen_q).astype(np.float64)
    else:
        reward = (chosen_q + rng.normal(0.0, 0.1, size=n_rounds)).astype(np.float64)

    position = np.zeros(n_rounds, dtype=np.int64)
    action_dist_behavior = pi_0[:, :, None].astype(np.float64, copy=False)
    action_dist_eval = pi_e[:, :, None].astype(np.float64, copy=False)

    metadata: dict[str, Any] = {
        "n_rounds": n_rounds,
        "n_actions": n_actions,
        "n_features": n_features,
        "p_min": p_min,
        "behavior_temp": behavior_temp,
        "eval_temp": eval_temp,
        "binary_reward": binary_reward,
        "seed": seed,
        "true_eval_value": true_eval_value,
        "true_behavior_value": true_behavior_value,
        "empirical_behavior_reward": float(np.mean(reward)),
        "pscore_min": float(np.min(pscore)),
        "pscore_max": float(np.max(pscore)),
    }

    return SyntheticBanditDataset(
        X=X,
        action=action,
        reward=reward,
        pscore=pscore,
        action_dist_behavior=action_dist_behavior,
        action_dist_eval=action_dist_eval,
        q_true=q_true,
        true_eval_value=true_eval_value,
        position=position,
        n_actions=n_actions,
        metadata=metadata,
    )


def run_phase_1(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate default Phase 1 synthetic uplift and bandit datasets and save diagnostics."""
    cfg = load_config() if config is None else config
    seed = int(cfg["seed"])
    set_global_seed(seed)

    dgp_cfg = cfg["synthetic_dgp"]
    n_samples = int(dgp_cfg.get("n_samples", 50000))
    n_features = int(dgp_cfg.get("n_features", 12))
    budget_cfg = cfg["campaign_budget_usd"]
    total_budget_usd = float(budget_cfg["total_budget_usd"])
    coupon_cost_usd = float(budget_cfg["coupon_cost_usd"])
    incremental_margin_usd = float(budget_cfg["incremental_margin_usd"])
    max_ram_gb = float(cfg["profiling"]["max_ram_gb"])

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as mem:
        uplift_ds = generate_synthetic_uplift_data(
            n_samples=n_samples,
            n_features=n_features,
            confounding_strength=1.0,
            p_min=0.10,
            noise_std=0.0,
            binary_outcome=True,
            seed=seed,
        )
        bandit_ds = generate_synthetic_bandit_data(
            n_rounds=10000,
            n_actions=4,
            n_features=10,
            p_min=0.10,
            behavior_temp=2.5,
            eval_temp=4.0,
            binary_reward=True,
            seed=seed,
        )

        # Uplift diagnostics.
        treated_mask = uplift_ds.t == 1
        control_mask = ~treated_mask
        diff_in_means = float(np.mean(uplift_ds.y[treated_mask]) - np.mean(uplift_ds.y[control_mask]))
        corr_prop_mu0 = float(np.corrcoef(uplift_ds.propensity, uplift_ds.mu0)[0, 1])

        # Oracle budget-constrained targeting comparison (true mu0 vs true tau vs random).
        n_targeted = min(n_samples, int(total_budget_usd // coupon_cost_usd))
        actual_spend_usd = float(n_targeted * coupon_cost_usd)
        if n_targeted > 0:
            top_prop_idx = np.argsort(-uplift_ds.mu0, kind="mergesort")[:n_targeted]
            top_uplift_idx = np.argsort(-uplift_ds.tau, kind="mergesort")[:n_targeted]
            rng = np.random.default_rng(seed)
            rand_idx = rng.choice(n_samples, size=n_targeted, replace=False)

            prop_net = float(np.sum(uplift_ds.tau[top_prop_idx]) * incremental_margin_usd - actual_spend_usd)
            uplift_net = float(np.sum(uplift_ds.tau[top_uplift_idx]) * incremental_margin_usd - actual_spend_usd)
            rand_net = float(np.sum(uplift_ds.tau[rand_idx]) * incremental_margin_usd - actual_spend_usd)
        else:
            prop_net = 0.0
            uplift_net = 0.0
            rand_net = 0.0

        # Bandit diagnostics & Kish's ESS.
        row_idx = np.arange(bandit_ds.action.shape[0])
        pi_e_taken = bandit_ds.action_dist_eval[row_idx, bandit_ds.action, 0]
        weights = pi_e_taken / bandit_ds.pscore
        w_sum = float(np.sum(weights))
        w_sq_sum = float(np.sum(weights**2))
        kish_ess = (w_sum**2) / w_sq_sum if w_sq_sum > 0.0 else 0.0

    mem.assert_within_limit()

    summary: dict[str, Any] = {
        "phase": 1,
        "seed": seed,
        "uplift": {
            "n_samples": int(uplift_ds.X.shape[0]),
            "n_features": int(uplift_ds.X.shape[1]),
            "confounding_strength": 1.0,
            "p_min": 0.10,
            "true_ate": round(float(np.mean(uplift_ds.tau)), 6),
            "empirical_ate": round(float(np.mean(uplift_ds.y1 - uplift_ds.y0)), 6),
            "naive_diff_in_means": round(diff_in_means, 6),
            "treated_rate": round(float(np.mean(uplift_ds.t)), 6),
            "mean_y": round(float(np.mean(uplift_ds.y)), 6),
            "propensity_min": round(float(np.min(uplift_ds.propensity)), 6),
            "propensity_max": round(float(np.max(uplift_ds.propensity)), 6),
            "propensity_mean": round(float(np.mean(uplift_ds.propensity)), 6),
            "corr_propensity_mu0": round(corr_prop_mu0, 6),
            "segments": _segment_summary(
                uplift_ds.mu0, uplift_ds.mu1, uplift_ds.tau, uplift_ds.segment
            ),
        },
        "bandit": {
            "n_rounds": int(bandit_ds.X.shape[0]),
            "n_actions": bandit_ds.n_actions,
            "n_features": int(bandit_ds.X.shape[1]),
            "p_min": 0.10,
            "behavior_temp": 2.5,
            "eval_temp": 4.0,
            "true_eval_value": round(bandit_ds.true_eval_value, 6),
            "true_behavior_value": round(bandit_ds.metadata["true_behavior_value"], 6),
            "empirical_behavior_reward": round(bandit_ds.metadata["empirical_behavior_reward"], 6),
            "pscore_min": round(float(np.min(bandit_ds.pscore)), 6),
            "pscore_max": round(float(np.max(bandit_ds.pscore)), 6),
            "pscore_mean": round(float(np.mean(bandit_ds.pscore)), 6),
            "max_importance_weight": round(float(np.max(weights)), 6),
            "max_theoretical_iw": round(1.0 / 0.10, 6),
            "kish_ess": round(kish_ess, 2),
        },
        "dgp_oracle_budget_check": {
            "total_budget_usd": total_budget_usd,
            "coupon_cost_usd": coupon_cost_usd,
            "incremental_margin_usd": incremental_margin_usd,
            "n_targeted": n_targeted,
            "fraction_targeted": round(n_targeted / n_samples, 6),
            "actual_spend_usd": actual_spend_usd,
            "propensity_rank_net_profit_usd": round(prop_net, 2),
            "uplift_rank_net_profit_usd": round(uplift_net, 2),
            "random_rank_net_profit_usd": round(rand_net, 2),
        },
        "profiling": mem.summary_dict(),
    }

    out_path = resolve_path("reports/metrics_phase_1.json")
    save_json(summary, out_path, allow_nan=False)
    return summary


if __name__ == "__main__":
    import json

    result = run_phase_1()
    print(json.dumps(result, indent=2))
