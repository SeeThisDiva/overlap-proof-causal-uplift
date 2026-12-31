"""Parity and unit tests for the from-scratch OPE suite against `obp`."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from obp.ope import (
    DirectMethod,
    DoublyRobust,
    InverseProbabilityWeighting,
    SelfNormalizedDoublyRobust,
    SelfNormalizedInverseProbabilityWeighting,
)

from src.causal.config import resolve_path
from src.causal.obp_compat import load_open_bandit_dataset
from src.causal.ope import (
    _bootstrap_mean_ci,
    _bootstrap_sn_ci,
    estimate_clipped_ips,
    estimate_dm,
    estimate_dr,
    estimate_ips,
    estimate_sndr,
    estimate_snips,
    evaluate_all_ope_estimators,
    fit_crossfit_reward_model,
    importance_weights,
    kish_ess,
)

STRICT_ATOL = 1e-10
REQUIRED_OBP_ATOL = 1e-6
SEED = 42


def _make_synthetic_bandit(
    n_rounds: int = 800,
    n_actions: int = 5,
    len_list: int = 1,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw_ad = rng.dirichlet(np.ones(n_actions), size=(n_rounds, len_list))
    action_dist = raw_ad.transpose(0, 2, 1)  # (n, K, L), sums to 1 along axis=1
    action = rng.integers(0, n_actions, size=n_rounds)
    position = rng.integers(0, len_list, size=n_rounds)
    pscore = rng.uniform(0.05, 0.85, size=n_rounds)
    reward = rng.binomial(1, 0.18, size=n_rounds).astype(np.float64)
    q_hat = rng.uniform(0.01, 0.5, size=(n_rounds, n_actions, len_list))
    return {
        "action_dist": action_dist,
        "action": action,
        "position": position,
        "pscore": pscore,
        "reward": reward,
        "q_hat": q_hat,
    }


def _assert_all_estimators_match_obp(
    data: dict[str, np.ndarray],
    clip_thresholds: tuple[float, ...] = (5.0, 10.0, 20.0),
    atol: float = STRICT_ATOL,
) -> None:
    pos = data["position"]
    action_dist = data["action_dist"]
    action = data["action"]
    pscore = data["pscore"]
    reward = data["reward"]
    q_hat = data["q_hat"]

    ours = evaluate_all_ope_estimators(
        reward=reward,
        action=action,
        pscore=pscore,
        action_dist=action_dist,
        q_hat=q_hat,
        position=pos,
        clip_thresholds=clip_thresholds,
        n_bootstrap=50,
        alpha=0.05,
        seed=SEED,
    )

    obp_expected = {
        "dm": DirectMethod().estimate_policy_value(
            action_dist=action_dist,
            estimated_rewards_by_reg_model=q_hat,
            position=pos,
        ),
        "ips": InverseProbabilityWeighting().estimate_policy_value(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            position=pos,
        ),
        "snips": SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            position=pos,
        ),
        "dr": DoublyRobust().estimate_policy_value(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            estimated_rewards_by_reg_model=q_hat,
            position=pos,
        ),
        "sndr": SelfNormalizedDoublyRobust().estimate_policy_value(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            estimated_rewards_by_reg_model=q_hat,
            position=pos,
        ),
    }
    for c in clip_thresholds:
        label = str(int(c)) if float(c).is_integer() else str(float(c))
        obp_expected[f"clipped_ips_{label}"] = InverseProbabilityWeighting(
            lambda_=float(c)
        ).estimate_policy_value(
            reward=reward,
            action=action,
            pscore=pscore,
            action_dist=action_dist,
            position=pos,
        )

    assert set(ours.keys()) == set(obp_expected.keys())
    for name, obp_val in obp_expected.items():
        diff = abs(ours[name].value - float(obp_val))
        assert diff < REQUIRED_OBP_ATOL, f"{name}: diff={diff:.3e} >= {REQUIRED_OBP_ATOL}"
        assert diff < atol, f"{name}: ours={ours[name].value:.12f}, obp={obp_val:.12f}, diff={diff:.3e}"


def test_obp_parity_synthetic_single_position() -> None:
    data = _make_synthetic_bandit(n_rounds=1000, n_actions=6, len_list=1, seed=SEED)
    _assert_all_estimators_match_obp(data, clip_thresholds=(5.0, 10.0, 20.0))

    # Also verify 2D (n, K) inputs produce exact same estimates as (n, K, 1).
    res_2d = estimate_dm(data["action_dist"][:, :, 0], data["q_hat"][:, :, 0], seed=SEED)
    res_3d = estimate_dm(data["action_dist"], data["q_hat"], position=None, seed=SEED)
    assert abs(res_2d.value - res_3d.value) < STRICT_ATOL
    assert res_2d.ess == float(data["reward"].size)
    assert res_2d.ess_pct == 100.0
    assert res_2d.max_weight == 1.0
    assert res_2d.p99_weight == 1.0
    assert res_2d.n_clipped == 0

    d_round = res_2d.to_dict(include_round_rewards=False)
    assert "round_rewards" not in d_round
    d_full = res_2d.to_dict(include_round_rewards=True)
    assert len(d_full["round_rewards"]) == data["reward"].size


def test_obp_parity_synthetic_multi_position() -> None:
    data = _make_synthetic_bandit(n_rounds=1200, n_actions=7, len_list=3, seed=SEED + 7)
    _assert_all_estimators_match_obp(data, clip_thresholds=(5.0, 10.0, 20.0, 50.0))


def test_obp_parity_real_zozotown_obd() -> None:
    obd_dir = resolve_path("data/raw/obd")
    if (obd_dir / "random" / "men" / "men.csv").exists():
        bf = load_open_bandit_dataset(behavior_policy="random", campaign="men", data_path=obd_dir)
    else:
        try:
            bf = load_open_bandit_dataset(behavior_policy="random", campaign="men", data_path=None)
        except FileNotFoundError:
            bf = load_open_bandit_dataset(behavior_policy="random", campaign="all", data_path=None)

    n_sample = min(2000, int(bf["n_rounds"]))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(int(bf["n_rounds"]), size=n_sample, replace=False)

    n_actions = int(bf["n_actions"])
    len_list = int(np.max(bf["position"])) + 1
    assert len_list == 3

    pi_eval = rng.dirichlet(np.ones(n_actions), size=len_list).T  # (K, L)
    action_dist = np.broadcast_to(pi_eval[np.newaxis, :, :], (n_sample, n_actions, len_list)).copy()
    q_hat = rng.uniform(0.0, 0.05, size=(n_sample, n_actions, len_list))

    data = {
        "action_dist": action_dist,
        "action": np.asarray(bf["action"])[idx],
        "position": np.asarray(bf["position"])[idx],
        "pscore": np.asarray(bf["pscore"], dtype=np.float64)[idx],
        "reward": np.asarray(bf["reward"], dtype=np.float64)[idx],
        "q_hat": q_hat,
    }
    _assert_all_estimators_match_obp(data, clip_thresholds=(5.0, 10.0, 20.0, 50.0))


def test_kish_ess_mathematical_identities() -> None:
    n = 50
    for scale in (1e-100, 1.0, 1e100):
        ess, ess_pct = kish_ess(np.full(n, scale))
        assert ess == pytest.approx(float(n), rel=1e-12)
        assert ess_pct == pytest.approx(100.0, rel=1e-12)

    single = np.zeros(n)
    single[7] = 42.0
    ess, ess_pct = kish_ess(single)
    assert ess == pytest.approx(1.0, rel=1e-12)
    assert ess_pct == pytest.approx(100.0 / n, rel=1e-12)

    two_equal = np.zeros(n)
    two_equal[0] = 3.5
    two_equal[19] = 3.5
    ess, ess_pct = kish_ess(two_equal)
    assert ess == pytest.approx(2.0, rel=1e-12)
    assert ess_pct == pytest.approx(200.0 / n, rel=1e-12)

    ess_zero, ess_pct_zero = kish_ess(np.zeros(n))
    assert ess_zero == 0.0
    assert ess_pct_zero == 0.0
    assert np.isfinite(ess_zero) and np.isfinite(ess_pct_zero)

    for bad in (np.array([-1.0, 1.0]), np.array([np.nan, 1.0]), np.array([np.inf, 1.0]), np.array([])):
        with pytest.raises(ValueError):
            kish_ess(bad)


def test_snips_and_sndr_bootstrap_recompute_denominator_jointly() -> None:
    rng = np.random.default_rng(SEED)
    n = 400
    # Heavy-tailed importance weights via small propensity on rare rounds.
    pscore = np.where(rng.random(n) < 0.05, 0.005, 0.5)
    action = np.zeros(n, dtype=np.int64)
    action_dist = np.tile(np.array([1.0, 0.0]), (n, 1))

    # Constant reward c=0.75: joint bootstrap MUST collapse to exact zero variance,
    # whereas freezing the denominator yields huge artificial variance!
    c = 0.75
    const_reward = np.full(n, c)
    snips_const = estimate_snips(const_reward, action, pscore, action_dist, n_bootstrap=150, seed=SEED)
    assert snips_const.value == pytest.approx(c, abs=1e-12)
    assert snips_const.ci_low == pytest.approx(c, abs=1e-12)
    assert snips_const.ci_high == pytest.approx(c, abs=1e-12)
    assert snips_const.std_error == pytest.approx(0.0, abs=1e-12)

    iw, _ = importance_weights(action, pscore, action_dist)
    naive_frozen_rounds = const_reward * iw / np.mean(iw)
    _, _, naive_se = _bootstrap_mean_ci(naive_frozen_rounds, n_bootstrap=150, seed=SEED)
    assert naive_se > 0.1

    # Non-constant reward: joint bootstrap SE differs cleanly from frozen-denominator SE.
    reward = rng.binomial(1, 0.4, size=n).astype(np.float64)
    snips_res = estimate_snips(reward, action, pscore, action_dist, n_bootstrap=200, seed=SEED)
    _, _, frozen_se = _bootstrap_mean_ci(snips_res.round_rewards, n_bootstrap=200, seed=SEED)
    assert abs(snips_res.std_error - frozen_se) > 1e-2

    # SNDR constant residual (r - q_a = c) with constant q_pi_e = 0.2 -> exact zero variance.
    q_hat = np.zeros((n, 2, 1))
    q_hat[:, 0, 0] = 0.2
    rew_sndr_const = np.full(n, 0.2 + c)
    sndr_const = estimate_sndr(
        rew_sndr_const,
        action,
        pscore,
        action_dist[:, :, np.newaxis],
        q_hat,
        n_bootstrap=150,
        seed=SEED,
    )
    assert sndr_const.value == pytest.approx(0.2 + c, abs=1e-12)
    assert sndr_const.std_error == pytest.approx(0.0, abs=1e-12)

    # Direct check of _bootstrap_sn_ci reproducibility.
    numer = reward * iw
    ci1 = _bootstrap_sn_ci(numer, iw, n_bootstrap=100, alpha=0.05, seed=SEED)
    ci2 = _bootstrap_sn_ci(numer, iw, n_bootstrap=100, alpha=0.05, seed=SEED)
    assert ci1 == ci2


def test_zero_obp_imports_outside_run_phase_4() -> None:
    ope_path = Path(__file__).resolve().parents[1] / "src" / "causal" / "ope.py"
    source = ope_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ope_path))

    # Top-level statements must contain zero obp imports.
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (alias.name == "obp" or alias.name.startswith("obp.")), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not (node.module == "obp" or node.module.startswith("obp.")), node.module

    # Only run_phase_4 may lazily import obp; no estimator or helper may reference it.
    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.violations: list[tuple[str | None, int, str]] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_Import(self, node: ast.Import) -> None:
            for alias in node.names:
                if alias.name == "obp" or alias.name.startswith("obp."):
                    scope = self.fn_stack[-1] if self.fn_stack else None
                    if scope != "run_phase_4":
                        self.violations.append((scope, node.lineno, alias.name))

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if node.module and (node.module == "obp" or node.module.startswith("obp.")):
                scope = self.fn_stack[-1] if self.fn_stack else None
                if scope != "run_phase_4":
                    self.violations.append((scope, node.lineno, node.module))

    visitor = _Visitor()
    visitor.visit(tree)
    assert visitor.violations == [], f"Forbidden obp imports found: {visitor.violations}"

    # Runtime verification: importing src.causal.ope alone must NOT load obp into sys.modules.
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.causal.ope; assert 'obp' not in sys.modules"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Importing src.causal.ope loaded obp: {proc.stderr}"


def test_input_validation_errors() -> None:
    data = _make_synthetic_bandit(n_rounds=40, n_actions=3, len_list=2, seed=SEED)
    ad = data["action_dist"]
    act = data["action"]
    pos = data["position"]
    ps = data["pscore"]
    rew = data["reward"]
    q = data["q_hat"]

    # Invalid pscore (<= 0, > 1, NaN, Inf)
    for bad_ps in (0.0, -0.1, 1.01, np.nan, np.inf):
        ps_bad = ps.copy()
        ps_bad[0] = bad_ps
        with pytest.raises(ValueError):
            estimate_ips(rew, act, ps_bad, ad, position=pos)

    # action_dist not summing to 1, negative, NaN
    ad_bad_sum = ad.copy()
    ad_bad_sum[0, 0, 0] += 0.2
    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad_bad_sum, position=pos)

    ad_neg = ad.copy()
    ad_neg[0, 0, 0] = -0.1
    ad_neg[0, 1, 0] += 0.1
    with pytest.raises(ValueError):
        estimate_dm(ad_neg, q, position=pos)

    ad_nan = ad.copy()
    ad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        estimate_dm(ad_nan, q, position=pos)

    # Out-of-range, non-integer float, and bool action / position
    for bad_act in (-1, 3):
        act_bad = act.copy()
        act_bad[0] = bad_act
        with pytest.raises(ValueError):
            estimate_ips(rew, act_bad, ps, ad, position=pos)

    act_float = act.astype(np.float64)
    act_float[0] = 1.5
    with pytest.raises(ValueError):
        estimate_ips(rew, act_float, ps, ad, position=pos)

    with pytest.raises(ValueError):
        estimate_ips(rew, act.astype(bool), ps, ad, position=pos)

    pos_bad = pos.copy()
    pos_bad[0] = 2
    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad, position=pos_bad)

    pos_float = pos.astype(np.float64)
    pos_float[0] = 0.25
    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad, position=pos_float)

    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad, position=pos.astype(bool))

    # Invalid clip_max
    for bad_clip in (0.0, -5.0, np.nan):
        with pytest.raises(ValueError):
            importance_weights(act, ps, ad, position=pos, clip_max=bad_clip)
    for bad_clip_req in (None, np.inf, 0.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            estimate_clipped_ips(rew, act, ps, ad, clip_max=bad_clip_req, position=pos)  # type: ignore[arg-type]

    # All-zero weights in SNIPS / SNDR
    ad_zero_logged = np.zeros_like(ad)
    for i in range(act.size):
        alt_a = (int(act[i]) + 1) % ad.shape[1]
        ad_zero_logged[i, alt_a, :] = 1.0
    with pytest.raises(ValueError):
        estimate_snips(rew, act, ps, ad_zero_logged, position=pos)
    with pytest.raises(ValueError):
        estimate_sndr(rew, act, ps, ad_zero_logged, q, position=pos)

    # NaN / Inf in reward and q_hat
    rew_nan = rew.copy()
    rew_nan[3] = np.nan
    with pytest.raises(ValueError):
        estimate_dr(rew_nan, act, ps, ad, q, position=pos)

    q_inf = q.copy()
    q_inf[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        estimate_dr(rew, act, ps, ad, q_inf, position=pos)

    # Mismatched shapes and invalid bootstrap settings
    with pytest.raises(ValueError):
        estimate_dm(ad, q[:, :-1, :], position=pos)
    with pytest.raises(ValueError):
        estimate_ips(rew[:-1], act, ps, ad, position=pos)
    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad, position=pos, n_bootstrap=10)
    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad, position=pos, alpha=0.0)
    with pytest.raises(ValueError):
        estimate_ips(rew, act, ps, ad, position=pos, alpha=1.0)


@pytest.mark.parametrize("model_type", ["lgbm", "logistic", "ridge"])
def test_fit_crossfit_reward_model_binary_and_multi_position(model_type: str) -> None:
    rng = np.random.default_rng(SEED)
    n, d, k, len_list = 240, 5, 4, 3
    x = rng.normal(size=(n, d))
    action = rng.integers(0, k, size=n)
    position = rng.integers(0, len_list, size=n)
    logits = 0.7 * x[:, 0] - 0.5 * x[:, 1] + 0.3 * action - 0.2 * position
    probs = 1.0 / (1.0 + np.exp(-logits))
    reward = rng.binomial(1, probs).astype(np.float64)

    q_hat = fit_crossfit_reward_model(
        X=x,
        action=action,
        reward=reward,
        n_actions=k,
        position=position,
        len_list=len_list,
        n_folds=4,
        seed=SEED,
        model_type=model_type,
        binary_reward=True,
    )
    assert q_hat.shape == (n, k, len_list)
    assert np.all(np.isfinite(q_hat))
    assert np.all((q_hat >= 0.0) & (q_hat <= 1.0))


def test_fit_crossfit_reward_model_strict_out_of_fold_isolation() -> None:
    rng = np.random.default_rng(SEED)
    n, d, k = 150, 4, 3
    x = rng.normal(size=(n, d))
    action = rng.integers(0, k, size=n)
    reward = x[:, 0] + 0.5 * action + rng.normal(scale=0.1, size=n)

    # Flipping row 0's continuous reward MUST leave row 0's out-of-fold predictions
    # bit-for-bit identical (KFold splits depend only on n and seed).
    reward_perturbed = reward.copy()
    reward_perturbed[0] += 1000.0

    q1 = fit_crossfit_reward_model(
        X=x, action=action, reward=reward, n_actions=k, n_folds=5, seed=SEED, model_type="ridge"
    )
    q2 = fit_crossfit_reward_model(
        X=x,
        action=action,
        reward=reward_perturbed,
        n_actions=k,
        n_folds=5,
        seed=SEED,
        model_type="ridge",
    )
    assert q1.shape == (n, k, 1)
    assert np.allclose(q1[0], q2[0], atol=0.0, rtol=0.0)
    assert not np.allclose(q1[1:], q2[1:])

    with pytest.raises(ValueError):
        fit_crossfit_reward_model(
            X=x, action=action, reward=reward, n_actions=k, n_folds=5, seed=SEED, model_type="logistic"
        )
