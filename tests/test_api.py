"""Integration tests for the FastAPI serving layer (src/causal/api.py)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.causal.api import create_app
from src.causal.budget_sim import simulate_campaign_policy
from src.causal.ope import evaluate_all_ope_estimators


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def _sample_bandit_payload(include_q_hat: bool = True) -> dict:
    rng = np.random.default_rng(42)
    n, k = 30, 3
    action_dist = rng.dirichlet(np.ones(k), size=n)
    action = rng.integers(0, k, size=n)
    pscore = rng.uniform(0.15, 0.7, size=n)
    reward = rng.binomial(1, 0.4, size=n).astype(float)
    payload: dict = {
        "reward": reward.tolist(),
        "action": action.tolist(),
        "pscore": pscore.tolist(),
        "action_dist": action_dist.tolist(),
        "clip_thresholds": [5.0, 10.0],
        "n_bootstrap": 40,
        "alpha": 0.05,
        "seed": 42,
    }
    if include_q_hat:
        payload["q_hat"] = rng.uniform(0.1, 0.7, size=(n, k)).tolist()
    return payload


def test_health_endpoint_and_middleware_headers(client: TestClient) -> None:
    resp = client.get("/health", headers={"X-Request-ID": "req-test-123"})
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"status": "ok", "service": "causal-uplift-ope", "version": "1.0.0"}
    assert resp.headers["X-Request-ID"] == "req-test-123"
    assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0


def test_ope_evaluate_with_and_without_q_hat_matches_core(client: TestClient) -> None:
    payload = _sample_bandit_payload(include_q_hat=True)
    resp = client.post("/v1/ope/evaluate", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["has_reward_model"] is True
    assert body["n_rounds"] == 30

    expected = evaluate_all_ope_estimators(
        reward=np.asarray(payload["reward"]),
        action=np.asarray(payload["action"]),
        pscore=np.asarray(payload["pscore"]),
        action_dist=np.asarray(payload["action_dist"]),
        q_hat=np.asarray(payload["q_hat"]),
        clip_thresholds=(5.0, 10.0),
        n_bootstrap=40,
        alpha=0.05,
        seed=42,
    )
    assert set(body["estimators"].keys()) == set(expected.keys())
    for name, exp in expected.items():
        got = body["estimators"][name]
        assert got["value"] == pytest.approx(exp.value, abs=1e-12)
        assert got["ess"] == pytest.approx(exp.ess, abs=1e-12)
        assert got["ess_pct"] == pytest.approx(exp.ess_pct, abs=1e-12)
        assert got["max_weight"] == pytest.approx(exp.max_weight, abs=1e-12)

    no_q_payload = _sample_bandit_payload(include_q_hat=False)
    resp_no_q = client.post("/v1/ope/evaluate", json=no_q_payload)
    assert resp_no_q.status_code == 200
    body_no_q = resp_no_q.json()
    assert body_no_q["has_reward_model"] is False
    assert set(body_no_q["estimators"].keys()) == {"ips", "snips", "clipped_ips_5", "clipped_ips_10"}


def test_ope_evaluate_rejects_invalid_inputs_422(client: TestClient) -> None:
    bad_pscore = _sample_bandit_payload()
    bad_pscore["pscore"][0] = 0.0
    assert client.post("/v1/ope/evaluate", json=bad_pscore).status_code == 422

    bad_simplex = _sample_bandit_payload()
    bad_simplex["action_dist"][0] = [0.5, 0.5, 0.5]
    assert client.post("/v1/ope/evaluate", json=bad_simplex).status_code == 422

    extra_field = _sample_bandit_payload()
    extra_field["unexpected"] = 123
    assert client.post("/v1/ope/evaluate", json=extra_field).status_code == 422


def test_budget_simulate_matches_core_and_formats_usd(client: TestClient) -> None:
    rng = np.random.default_rng(7)
    n = 120
    scores = rng.uniform(-0.1, 0.35, size=n)
    t = rng.binomial(1, 0.5, size=n)
    y = rng.binomial(1, np.clip(0.2 + 0.3 * t * (scores > 0.1), 0.0, 1.0), size=n).astype(float)

    req = {
        "scores": scores.tolist(),
        "y": y.tolist(),
        "t": t.tolist(),
        "total_budget_usd": 600.0,
        "coupon_cost_usd": 15.0,
        "incremental_margin_usd": 180.0,
        "stop_at_breakeven": True,
        "n_bootstrap": 40,
        "seed": 42,
    }
    resp = client.post("/v1/budget/simulate", json=req)
    assert resp.status_code == 200
    body = resp.json()

    expected = simulate_campaign_policy(
        scores=scores,
        y=y,
        t=t,
        total_budget_usd=600.0,
        coupon_cost_usd=15.0,
        incremental_margin_usd=180.0,
        stop_at_breakeven=True,
        n_bootstrap=40,
        seed=42,
    )
    assert body["metrics"]["n_targeted"] == expected["n_targeted"]
    assert body["metrics"]["net_profit_usd"] == pytest.approx(expected["net_profit_usd"], abs=1e-9)
    for fmt_val in body["formatted_usd"].values():
        assert "$-" not in fmt_val

    zero_req = dict(req, total_budget_usd=0.0)
    zero_resp = client.post("/v1/budget/simulate", json=zero_req)
    assert zero_resp.status_code == 200
    assert zero_resp.json()["metrics"]["n_targeted"] == 0
    assert zero_resp.json()["metrics"]["spend_usd"] == 0.0


def test_budget_simulate_rejects_invalid_inputs_422(client: TestClient) -> None:
    base = {
        "scores": [0.1, 0.2, 0.3],
        "y": [0.0, 1.0, 0.0],
        "t": [0, 1, 0],
        "total_budget_usd": 30.0,
        "coupon_cost_usd": 0.0,
        "incremental_margin_usd": 180.0,
    }
    assert client.post("/v1/budget/simulate", json=base).status_code == 422

    mismatch = dict(base, coupon_cost_usd=15.0, y=[0.0, 1.0])
    assert client.post("/v1/budget/simulate", json=mismatch).status_code == 422
