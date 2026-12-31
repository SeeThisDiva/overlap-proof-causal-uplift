"""Mandatory K-fold cross-fitting verification tests for X-learner and DR-learner."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pytest

from src.causal.dgp import generate_synthetic_uplift_data
from src.causal.uplift import DRLearner, XLearner


def _hash_row(row: np.ndarray) -> bytes:
    """Return a deterministic digest uniquely identifying a 1D float64 feature row."""
    buf = np.ascontiguousarray(row, dtype=np.float64).tobytes()
    return hashlib.blake2b(buf, digest_size=16).digest()


def _hash_matrix(X: np.ndarray) -> list[bytes]:
    """Hash every row of a 2D feature matrix."""
    return [_hash_row(X[i]) for i in range(X.shape[0])]


class _SpyEstimator:
    """Records exact row-byte hashes seen during fit() and predict_proba()/predict()."""

    def __init__(self, role: str, registry: list[_SpyEstimator], const_pred: float = 0.5) -> None:
        self.role = role
        self.const_pred = const_pred
        self.fit_hashes: list[bytes] = []
        self.fit_targets: list[float] = []
        self.predict_hashes: list[bytes] = []
        self.classes_ = np.array([0, 1], dtype=np.int64)
        registry.append(self)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _SpyEstimator:
        self.fit_hashes.extend(_hash_matrix(X))
        self.fit_targets.extend([float(v) for v in np.asarray(y).reshape(-1)])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        hashes = _hash_matrix(X)
        self.predict_hashes.extend(hashes)
        p = np.full(len(hashes), self.const_pred, dtype=np.float64)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        hashes = _hash_matrix(X)
        self.predict_hashes.extend(hashes)
        return np.full(len(hashes), self.const_pred, dtype=np.float64)


class _ExactMemorizer:
    """Adversarial memorizer returning exact seen y for training rows and 0.5 for unseen rows."""

    def __init__(self) -> None:
        self._table: dict[bytes, float] = {}
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _ExactMemorizer:
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        for i, h in enumerate(_hash_matrix(X)):
            self._table[h] = float(y_arr[i])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([self._table.get(h, 0.5) for h in _hash_matrix(X)], dtype=np.float64)
        return np.column_stack([1.0 - preds, preds])


class _DummyRegressor:
    """Lightweight constant Stage-2 regressor predicting the training target mean."""

    def __init__(self, fill_value: float | None = None) -> None:
        self._fill_value = fill_value

    def fit(self, X: np.ndarray, y: np.ndarray) -> _DummyRegressor:
        del X
        if self._fill_value is None:
            self._fill_value = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._fill_value is not None
        return np.full(X.shape[0], self._fill_value, dtype=np.float64)


class _RowLookupOracle:
    """Oracle nuisance model returning pre-specified true mu0(x) or mu1(x) by row hash."""

    def __init__(self, table: dict[bytes, float], expected_arm: int, arm_by_hash: dict[bytes, int]) -> None:
        self._table = table
        self._expected_arm = expected_arm
        self._arm_by_hash = arm_by_hash

    def fit(self, X: np.ndarray, y: np.ndarray) -> _RowLookupOracle:
        del y
        for h in _hash_matrix(X):
            assert self._arm_by_hash[h] == self._expected_arm, (
                f"Oracle for arm {self._expected_arm} received row from arm {self._arm_by_hash[h]}"
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._table[h] for h in _hash_matrix(X)], dtype=np.float64)


@pytest.mark.parametrize("learner_cls", [XLearner, DRLearner])
def test_spy_strict_out_of_fold_nuisance_estimation(learner_cls: type) -> None:
    """Prove zero row overlap between fit() and predict() inside every cross-fit fold."""
    rng = np.random.default_rng(42)
    n_train, n_test, n_features = 500, 100, 6
    X = rng.normal(size=(n_train, n_features))
    X_test = rng.normal(loc=10.0, size=(n_test, n_features))
    t = rng.integers(0, 2, size=n_train)
    y = rng.integers(0, 2, size=n_train).astype(np.float64)

    all_hashes = _hash_matrix(X)
    assert len(set(all_hashes)) == n_train, "Synthetic rows must have unique hashes"
    arm_by_hash = {all_hashes[i]: int(t[i]) for i in range(n_train)}

    outcome_spies: list[_SpyEstimator] = []
    propensity_spies: list[_SpyEstimator] = []
    outcome_call = {"count": 0}

    def outcome_factory() -> _SpyEstimator:
        role = "mu0" if outcome_call["count"] % 2 == 0 else "mu1"
        outcome_call["count"] += 1
        return _SpyEstimator(role=role, registry=outcome_spies, const_pred=0.4)

    def propensity_factory() -> _SpyEstimator:
        return _SpyEstimator(role="e", registry=propensity_spies, const_pred=0.5)

    n_folds = 5
    learner = learner_cls(
        n_folds=n_folds,
        propensity_clip=0.01,
        seed=42,
        outcome_model_factory=outcome_factory,
        propensity_model_factory=propensity_factory,
        cate_model_factory=_DummyRegressor,
    )
    learner.fit(X, t, y)

    audit = learner.crossfit_audit_
    assert audit["n_folds"] == n_folds
    assert len(audit["train_indices"]) == n_folds
    assert len(audit["val_indices"]) == n_folds

    # 1. Index-level disjointness and exact single OOF coverage
    val_counter: Counter[int] = Counter()
    for k in range(n_folds):
        tr_set = set(audit["train_indices"][k].tolist())
        va_set = set(audit["val_indices"][k].tolist())
        assert tr_set.isdisjoint(va_set), f"Fold {k} leaks train indices into val indices"
        assert tr_set.union(va_set) == set(range(n_train))
        val_counter.update(va_set)
    assert set(val_counter.keys()) == set(range(n_train))
    assert all(c == 1 for c in val_counter.values())

    # 2. Row-hash disjointness per nuisance model instance and arm purity
    assert len(outcome_spies) == 2 * n_folds
    assert len(propensity_spies) == n_folds

    role_pred_counts: dict[str, Counter[bytes]] = {
        "mu0": Counter(),
        "mu1": Counter(),
        "e": Counter(),
    }
    for spy in outcome_spies + propensity_spies:
        assert set(spy.fit_hashes).isdisjoint(set(spy.predict_hashes)), (
            f"Leakage detected in {spy.role}: model predicted on training rows"
        )
        if spy.role == "mu0":
            assert all(arm_by_hash[h] == 0 for h in spy.fit_hashes)
        elif spy.role == "mu1":
            assert all(arm_by_hash[h] == 1 for h in spy.fit_hashes)
        role_pred_counts[spy.role].update(spy.predict_hashes)

    expected_set = set(all_hashes)
    for role in ("mu0", "mu1", "e"):
        counts = role_pred_counts[role]
        assert set(counts.keys()) == expected_set, f"Role {role} did not predict every row OOF"
        assert all(c == 1 for c in counts.values()), (
            f"Role {role} predicted some rows more than once out-of-fold"
        )

    # Ensure held-out prediction works and keeps XLearner propensity spies leak-free
    preds_test = learner.predict(X_test)
    assert preds_test.shape == (n_test,)
    assert np.all(np.isfinite(preds_test))
    for spy in propensity_spies:
        assert set(spy.fit_hashes).isdisjoint(set(spy.predict_hashes))


@pytest.mark.parametrize("learner_cls", [XLearner, DRLearner])
def test_anti_memorization_oof_nuisance_equals_half(learner_cls: type) -> None:
    """An ExactMemorizer must output 0.5 on every OOF row, proving zero in-sample lookup."""
    rng = np.random.default_rng(123)
    n_samples, n_features = 600, 8
    X = rng.normal(size=(n_samples, n_features))
    t = rng.integers(0, 2, size=n_samples)
    y = rng.integers(0, 2, size=n_samples).astype(np.float64)

    assert len(set(_hash_matrix(X))) == n_samples

    learner = learner_cls(
        n_folds=5,
        propensity_clip=0.01,
        seed=42,
        outcome_model_factory=_ExactMemorizer,
        propensity_model_factory=_ExactMemorizer,
        cate_model_factory=_DummyRegressor,
    )
    learner.fit(X, t, y)

    audit = learner.crossfit_audit_
    np.testing.assert_array_equal(audit["oof_mu0"], np.full(n_samples, 0.5))
    np.testing.assert_array_equal(audit["oof_mu1"], np.full(n_samples, 0.5))
    np.testing.assert_array_equal(audit["oof_e"], np.full(n_samples, 0.5))


def test_dr_pseudo_outcome_double_robustness_property() -> None:
    """Verify exact DR algebra and double robustness under strong confounding."""
    dgp = generate_synthetic_uplift_data(
        n_samples=20000,
        n_features=12,
        confounding_strength=1.5,
        p_min=0.10,
        noise_std=0.0,
        binary_outcome=True,
        seed=42,
    )
    X = np.ascontiguousarray(dgp.X, dtype=np.float64)
    t = np.ascontiguousarray(dgp.t, dtype=np.int64)
    y = np.ascontiguousarray(dgp.y, dtype=np.float64)
    mu0_true = np.ascontiguousarray(dgp.mu0, dtype=np.float64)
    mu1_true = np.ascontiguousarray(dgp.mu1, dtype=np.float64)
    prop_true = np.ascontiguousarray(dgp.propensity, dtype=np.float64)
    true_ate = float(np.mean(dgp.tau))

    hashes = _hash_matrix(X)
    assert len(set(hashes)) == X.shape[0]
    mu0_table = {hashes[i]: float(mu0_true[i]) for i in range(X.shape[0])}
    mu1_table = {hashes[i]: float(mu1_true[i]) for i in range(X.shape[0])}
    arm_by_hash = {hashes[i]: int(t[i]) for i in range(X.shape[0])}

    call_state = {"count": 0}

    def oracle_mu_factory() -> _RowLookupOracle:
        is_mu0 = call_state["count"] % 2 == 0
        call_state["count"] += 1
        return _RowLookupOracle(
            table=mu0_table if is_mu0 else mu1_table,
            expected_arm=0 if is_mu0 else 1,
            arm_by_hash=arm_by_hash,
        )

    def zero_mu_factory() -> _DummyRegressor:
        return _DummyRegressor(fill_value=0.0)

    wrong_prop = np.full(X.shape[0], 0.5, dtype=np.float64)

    # Case (a): Exact outcome models + deliberately wrong constant propensity e = 0.5
    dr_a = DRLearner(
        n_folds=5,
        propensity_clip=0.01,
        seed=42,
        outcome_model_factory=oracle_mu_factory,
        cate_model_factory=_DummyRegressor,
    ).fit(X, t, y, known_propensity=wrong_prop)
    psi_a = dr_a.crossfit_audit_["psi"]
    expected_psi_a = (
        (mu1_true - mu0_true)
        + t * (y - mu1_true) / 0.5
        - (1.0 - t) * (y - mu0_true) / 0.5
    )
    np.testing.assert_allclose(psi_a, expected_psi_a, atol=1e-12)
    err_a = abs(float(np.mean(psi_a)) - true_ate)
    assert err_a < 0.025, f"Case (a) exact mu + wrong e failed: err={err_a:.5f}"

    # Case (b): Deliberately wrong outcome models (0.0) + exact propensity
    dr_b = DRLearner(
        n_folds=5,
        propensity_clip=0.01,
        seed=42,
        outcome_model_factory=zero_mu_factory,
        cate_model_factory=_DummyRegressor,
    ).fit(X, t, y, known_propensity=prop_true)
    psi_b = dr_b.crossfit_audit_["psi"]
    expected_psi_b = t * y / prop_true - (1.0 - t) * y / (1.0 - prop_true)
    np.testing.assert_allclose(psi_b, expected_psi_b, atol=1e-12)
    err_b = abs(float(np.mean(psi_b)) - true_ate)
    assert err_b < 0.04, f"Case (b) wrong mu + exact e failed: err={err_b:.5f}"

    # Case (c): BOTH outcome models (0.0) and propensity (0.5) are wrong -> fails badly
    dr_c = DRLearner(
        n_folds=5,
        propensity_clip=0.01,
        seed=42,
        outcome_model_factory=zero_mu_factory,
        cate_model_factory=_DummyRegressor,
    ).fit(X, t, y, known_propensity=wrong_prop)
    psi_c = dr_c.crossfit_audit_["psi"]
    err_c = abs(float(np.mean(psi_c)) - true_ate)
    assert err_c > max(err_a, err_b) * 2.0, (
        f"Expected doubly-wrong DR to fail badly vs single-correct cases: "
        f"err_a={err_a:.5f}, err_b={err_b:.5f}, err_c={err_c:.5f}"
    )
    assert err_c > 0.02, f"Expected substantial bias when both nuisances wrong: err_c={err_c:.5f}"
