"""Unit tests for Phase 7 budgeted campaign allocation simulator."""

from __future__ import annotations

import numpy as np
import pytest

from src.causal.budget_sim import compute_budget_sweep_curve, simulate_campaign_policy


def _make_toy_counterfactual(n_per_group: int = 200, seed: int = 42) -> dict[str, np.ndarray]:
    """Construct a toy 4-quadrant RCT population with clear Sure Things vs Persuadables.

    Quadrants (each ``n_per_group`` rows):
      - Sure Things:  mu0=0.85, tau=+0.01 (high conversion propensity, tiny lift)
      - Persuadables: mu0=0.10, tau=+0.45 (moderate propensity, huge positive lift)
      - Sleeping Dogs: mu0=0.55, tau=-0.25 (high propensity, harmed by coupon)
      - Lost Causes:  mu0=0.05, tau=0.00  (low propensity, zero lift)
    """
    rng = np.random.default_rng(seed)
    mu0 = np.concatenate([
        np.full(n_per_group, 0.85),
        np.full(n_per_group, 0.10),
        np.full(n_per_group, 0.55),
        np.full(n_per_group, 0.05),
    ])
    tau = np.concatenate([
        np.full(n_per_group, 0.01),
        np.full(n_per_group, 0.45),
        np.full(n_per_group, -0.25),
        np.full(n_per_group, 0.00),
    ])
    mu1 = np.clip(mu0 + tau, 0.0, 1.0)
    t = rng.binomial(1, 0.5, size=mu0.size).astype(np.int64)
    p_obs = np.where(t == 1, mu1, mu0)
    y = rng.binomial(1, p_obs).astype(np.float64)
    # Conversion-propensity baseline ranks by E[Y(0) | X] (or average conversion rate).
    conv_propensity = 0.5 * (mu0 + mu1)
    random_scores = rng.uniform(0.0, 1.0, size=mu0.size)
    return {
        "y": y,
        "t": t,
        "mu0_true": mu0,
        "tau_true": tau,
        "conv_propensity": conv_propensity,
        "random": random_scores,
    }


def test_budget_constraint_non_divisible_budgets() -> None:
    """Spend must never exceed total_budget_usd, including non-divisible budgets."""
    rng = np.random.default_rng(7)
    n = 100
    scores = rng.normal(size=n)
    t = rng.integers(0, 2, size=n)
    y = rng.integers(0, 2, size=n).astype(float)

    res = simulate_campaign_policy(
        scores=scores,
        y=y,
        t=t,
        total_budget_usd=100.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        seed=42,
    )
    assert res["n_targeted"] == 6
    assert res["spend_usd"] == 90.0
    assert res["spend_usd"] <= res["total_budget_usd"]
    assert res["utilization_pct"] == pytest.approx(90.0)

    # Edge floats around exact multiples
    for budget, cost, expected_k in [
        (14.999999, 15.0, 0),
        (15.0, 15.0, 1),
        (44.99, 15.0, 2),
        (0.3, 0.1, 2),  # 0.3 // 0.1 == 2.0 in IEEE 754; strictly <= 0.3
    ]:
        out = simulate_campaign_policy(
            scores=scores,
            y=y,
            t=t,
            total_budget_usd=budget,
            coupon_cost_usd=cost,
            incremental_margin_usd=100.0,
            seed=42,
        )
        assert out["n_targeted"] == expected_k
        assert out["spend_usd"] <= budget


def test_zero_budget_returns_clean_zeros() -> None:
    """total_budget_usd=0 selects zero users with zero spend/profit/ROI and no NaN/Inf."""
    data = _make_toy_counterfactual(n_per_group=25, seed=42)
    res = simulate_campaign_policy(
        scores=data["tau_true"],
        y=data["y"],
        t=data["t"],
        total_budget_usd=0.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        mu0_true=data["mu0_true"],
        tau_true=data["tau_true"],
        seed=42,
    )
    assert res["n_targeted"] == 0
    assert res["pct_targeted"] == 0.0
    assert res["spend_usd"] == 0.0
    assert res["utilization_pct"] == 0.0
    assert res["inc_conv"] == 0.0
    assert res["net_profit_usd"] == 0.0
    assert res["roi_pct"] == 0.0
    assert res["wasted_spend_sure_things_usd"] == 0.0
    assert res["wasted_sure_things_emp_usd"] == 0.0
    assert res["wasted_sure_things_oracle_usd"] == 0.0
    assert res["inc_conv_oracle"] == 0.0
    assert res["net_profit_oracle_usd"] == 0.0
    assert res["roi_oracle_pct"] == 0.0
    assert res["sleeping_dogs_targeted"] == 0
    assert res["has_both_arms"] is False
    assert res["net_profit_usd_ci_low"] == 0.0
    assert res["net_profit_usd_ci_high"] == 0.0
    assert res["roi_pct_ci_low"] == 0.0
    assert res["roi_pct_ci_high"] == 0.0
    assert res["wasted_sure_things_emp_usd_ci_low"] == 0.0
    assert res["wasted_sure_things_emp_usd_ci_high"] == 0.0


def test_budget_exceeding_population_caps_at_n() -> None:
    """Budgets above N * coupon_cost cap targeting at the full population size N."""
    data = _make_toy_counterfactual(n_per_group=20, seed=11)
    n = data["y"].size
    res = simulate_campaign_policy(
        scores=data["tau_true"],
        y=data["y"],
        t=data["t"],
        total_budget_usd=1_000_000.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        seed=42,
    )
    assert res["n_targeted"] == n
    assert res["spend_usd"] == pytest.approx(n * 15.0)
    assert res["pct_targeted"] == pytest.approx(100.0)


def test_stop_at_breakeven_cutoff_and_zero_margin() -> None:
    """Break-even filter selects zero rows for all-negative scores or margin=0, and strict '>'."""
    n = 10
    scores_neg = np.linspace(-0.5, -0.01, n)
    t = np.array([0, 1] * 5)
    y = np.array([0.0, 1.0] * 5)

    res_neg = simulate_campaign_policy(
        scores=scores_neg,
        y=y,
        t=t,
        total_budget_usd=1_000.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        stop_at_breakeven=True,
    )
    assert res_neg["n_targeted"] == 0
    assert res_neg["spend_usd"] == 0.0
    assert res_neg["breakeven_tau"] == pytest.approx(15.0 / 180.0)

    # margin = 0 with stop_at_breakeven=True must target 0 even with huge positive scores.
    res_zero_margin = simulate_campaign_policy(
        scores=np.full(n, 0.99),
        y=y,
        t=t,
        total_budget_usd=1_000.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=0.0,
        stop_at_breakeven=True,
    )
    assert res_zero_margin["n_targeted"] == 0
    assert res_zero_margin["spend_usd"] == 0.0
    assert res_zero_margin["breakeven_tau"] is None

    # Exact equality score == breakeven_tau must be excluded (strictly greater than).
    scores_boundary = np.array([0.20, 0.15, 0.10, 0.10, 0.05, 0.0, -0.1, -0.2, 0.12, 0.08])
    res_bound = simulate_campaign_policy(
        scores=scores_boundary,
        y=y,
        t=t,
        total_budget_usd=1_000.0,
        coupon_cost_usd=10.0,
        incremental_margin_usd=100.0,  # breakeven_tau == 0.10
        stop_at_breakeven=True,
    )
    # Only [0.20, 0.15, 0.12] strictly exceed 0.10.
    assert res_bound["n_targeted"] == 3
    assert res_bound["spend_usd"] == pytest.approx(30.0)


@pytest.mark.parametrize("stop_at_breakeven", [False, True])
@pytest.mark.parametrize("with_oracle", [False, True])
def test_vectorized_sweep_matches_scalar_exactly(
    stop_at_breakeven: bool,
    with_oracle: bool,
) -> None:
    """Vectorized prefix-sum sweep must agree with scalar simulator (atol=1e-9)."""
    data = _make_toy_counterfactual(n_per_group=120, seed=123)
    # Include a strategy whose top slice is purely single-arm (treatment=1 first).
    single_arm_scores = data["t"].astype(np.float64) * 10.0 + np.linspace(0.0, 0.5, data["y"].size)
    strategies = {
        "Oracle": data["tau_true"],
        "Conversion-Propensity": data["conv_propensity"],
        "Random": data["random"],
        "Single-Arm-Top": single_arm_scores,
    }
    budgets = np.array([0.0, 14.9, 15.0, 100.0, 1_500.0, 3_000.0, 6_000.0, 50_000.0])
    mu0_arg = data["mu0_true"] if with_oracle else None
    tau_arg = data["tau_true"] if with_oracle else None

    sweep = compute_budget_sweep_curve(
        strategies_scores=strategies,
        y=data["y"],
        t=data["t"],
        budgets_usd=budgets,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        mu0_true=mu0_arg,
        tau_true=tau_arg,
        stop_at_breakeven=stop_at_breakeven,
    )

    shared_keys = [
        "n_targeted",
        "spend_usd",
        "inc_conv",
        "net_profit_usd",
        "roi_pct",
        "wasted_sure_things_emp_usd",
        "wasted_spend_sure_things_usd",
    ]
    if with_oracle:
        shared_keys.extend([
            "wasted_sure_things_oracle_usd",
            "inc_conv_oracle",
            "net_profit_oracle_usd",
            "roi_oracle_pct",
        ])

    for name, scores in strategies.items():
        assert name in sweep
        np.testing.assert_allclose(sweep[name]["budgets_usd"], budgets, atol=0.0, rtol=0.0)
        for i, budget in enumerate(budgets):
            scalar = simulate_campaign_policy(
                scores=scores,
                y=data["y"],
                t=data["t"],
                total_budget_usd=float(budget),
                coupon_cost_usd=15.0,
                incremental_margin_usd=180.0,
                stop_at_breakeven=stop_at_breakeven,
                mu0_true=mu0_arg,
                tau_true=tau_arg,
                n_bootstrap=20,
                seed=42,
            )
            for key in shared_keys:
                assert float(sweep[name][key][i]) == pytest.approx(
                    float(scalar[key]), abs=1e-9, rel=0.0
                ), f"Mismatch for {name}, budget={budget}, key={key}"


def test_vectorized_sweep_zero_margin_breakeven() -> None:
    """Zero margin with stop_at_breakeven=True yields all zeros in sweep."""
    data = _make_toy_counterfactual(n_per_group=20, seed=42)
    budgets = [0.0, 50.0, 1_000.0]
    sweep = compute_budget_sweep_curve(
        strategies_scores={"Oracle": data["tau_true"]},
        y=data["y"],
        t=data["t"],
        budgets_usd=budgets,
        coupon_cost_usd=15.0,
        incremental_margin_usd=0.0,
        mu0_true=data["mu0_true"],
        tau_true=data["tau_true"],
        stop_at_breakeven=True,
    )
    for key in ("n_targeted", "spend_usd", "inc_conv", "net_profit_usd", "roi_pct", "inc_conv_oracle"):
        np.testing.assert_array_equal(sweep["Oracle"][key], np.zeros(len(budgets)))


def test_oracle_beats_conversion_propensity_and_cuts_sure_thing_waste() -> None:
    """On a counterfactual 4-quadrant population, Oracle beats Conversion-Propensity decisively."""
    data = _make_toy_counterfactual(n_per_group=250, seed=42)
    # Budget targets exactly 250 users (1 full quadrant: Oracle picks all Persuadables,
    # Conversion-Propensity picks all Sure Things!).
    budget = 250.0 * 15.0

    oracle_res = simulate_campaign_policy(
        scores=data["tau_true"],
        y=data["y"],
        t=data["t"],
        total_budget_usd=budget,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        mu0_true=data["mu0_true"],
        tau_true=data["tau_true"],
        n_bootstrap=100,
        seed=42,
    )
    conv_res = simulate_campaign_policy(
        scores=data["conv_propensity"],
        y=data["y"],
        t=data["t"],
        total_budget_usd=budget,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        mu0_true=data["mu0_true"],
        tau_true=data["tau_true"],
        n_bootstrap=100,
        seed=42,
    )

    assert oracle_res["net_profit_oracle_usd"] > conv_res["net_profit_oracle_usd"]
    assert oracle_res["wasted_sure_things_oracle_usd"] < conv_res["wasted_sure_things_oracle_usd"]
    assert oracle_res["sleeping_dogs_targeted"] == 0
    assert oracle_res["wasted_spend_sure_things_source"] == "oracle"

    # Expected potential-outcome segment shares sum exactly to 100%.
    for res in (oracle_res, conv_res):
        seg = res["segment_breakdown"]
        total_pct = (
            seg["sure_things_pct"]
            + seg["persuadables_pct"]
            + seg["lost_causes_pct"]
            + seg["sleeping_dogs_pct"]
        )
        assert total_pct == pytest.approx(100.0, abs=1e-9)

    assert conv_res["segment_breakdown"]["sure_things_pct"] == pytest.approx(85.0)
    assert oracle_res["segment_breakdown"]["persuadables_pct"] == pytest.approx(45.0)
    assert oracle_res["segment_breakdown"]["sure_things_pct"] == pytest.approx(10.0)


def test_reproducibility_and_ordered_bootstrap_cis() -> None:
    """Fixed seed yields identical results and valid ordered finite CIs."""
    data = _make_toy_counterfactual(n_per_group=150, seed=42)
    kwargs = dict(
        scores=data["tau_true"],
        y=data["y"],
        t=data["t"],
        total_budget_usd=3_000.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        n_bootstrap=100,
        alpha=0.05,
        seed=42,
    )
    r1 = simulate_campaign_policy(**kwargs)
    r2 = simulate_campaign_policy(**kwargs)
    assert r1 == r2
    assert r1["n_bootstrap_valid"] > 0
    for prefix in ("inc_conv", "net_profit_usd", "roi_pct", "wasted_sure_things_emp_usd"):
        assert r1[f"{prefix}_ci_low"] <= r1[f"{prefix}_ci_high"]
        assert np.isfinite(r1[f"{prefix}_std"])


def test_invalid_inputs_raise_value_error() -> None:
    """Invalid budget parameters, NaN/Inf arrays, non-binary t, or shape mismatches raise."""
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    t = np.array([0, 1, 0, 1])

    # Invalid coupon cost
    for bad_cost in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            simulate_campaign_policy(scores, y, t, coupon_cost_usd=bad_cost)  # type: ignore[arg-type]

    # Invalid budget / margin
    for bad_val in (-1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            simulate_campaign_policy(scores, y, t, total_budget_usd=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            simulate_campaign_policy(scores, y, t, incremental_margin_usd=bad_val)  # type: ignore[arg-type]

    # NaN / Inf in scores, y, mu0_true, tau_true
    with pytest.raises(ValueError):
        simulate_campaign_policy(np.array([0.1, np.nan, 0.3, 0.4]), y, t)
    with pytest.raises(ValueError):
        simulate_campaign_policy(np.array([0.1, np.inf, 0.3, 0.4]), y, t)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, np.array([0.0, np.nan, 0.0, 1.0]), t)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, mu0_true=np.array([0.1, np.nan, 0.2, 0.3]))
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, tau_true=np.array([0.1, -np.inf, 0.2, 0.3]))

    # Non-binary t
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, np.array([0, 2, 0, 1]))
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, np.array([0.0, 0.5, 0.0, 1.0]))

    # Mismatched shapes / 2D / empty
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores[:3], y, t)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y[:3], t)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, mu0_true=np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, tau_true=np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores.reshape(2, 2), y, t)
    with pytest.raises(ValueError):
        simulate_campaign_policy(np.array([]), np.array([]), np.array([]))

    # Invalid bootstrap / alpha / seed
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, n_bootstrap=10)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, n_bootstrap=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, alpha=0.0)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, alpha=1.0)
    with pytest.raises(ValueError):
        simulate_campaign_policy(scores, y, t, seed=False)  # type: ignore[arg-type]

    # Invalid sweep inputs
    with pytest.raises(ValueError):
        compute_budget_sweep_curve({}, y, t, [100.0])
    with pytest.raises(ValueError):
        compute_budget_sweep_curve({"s": scores}, y, t, [])
    with pytest.raises(ValueError):
        compute_budget_sweep_curve({"s": scores}, y, t, [-10.0, 100.0])
    with pytest.raises(ValueError):
        compute_budget_sweep_curve({"s": scores}, y, t, [np.nan, 100.0])
    with pytest.raises(ValueError):
        compute_budget_sweep_curve({"s": scores[:2]}, y, t, [100.0])
    with pytest.raises(ValueError):
        compute_budget_sweep_curve({"s": scores}, y, t, [100.0], coupon_cost_usd=0.0)


def test_single_arm_targeted_cohort_safe() -> None:
    """When targeted cohort lacks one treatment arm, return safe zeros without dividing by 0."""
    scores = np.array([10.0, 9.0, 1.0, 0.0])
    t = np.array([1, 1, 0, 0])
    y = np.array([1.0, 0.0, 0.0, 1.0])

    res = simulate_campaign_policy(
        scores=scores,
        y=y,
        t=t,
        total_budget_usd=30.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        seed=42,
    )
    assert res["n_targeted"] == 2
    assert res["n_treated"] == 2
    assert res["n_control"] == 0
    assert res["has_both_arms"] is False
    assert res["p1_hat"] == pytest.approx(0.5)
    assert res["p0_hat"] == 0.0
    assert res["lift_hat"] == 0.0
    assert res["inc_conv"] == 0.0
    assert res["net_profit_usd"] == pytest.approx(-30.0)
    assert res["roi_pct"] == pytest.approx(-100.0)
    assert res["n_bootstrap_valid"] == 0
