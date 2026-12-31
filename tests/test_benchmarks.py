"""Tests for Phase 6 real-world benchmark pipelines (Criteo + ZOZOTOWN OBD)."""

from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path

import numpy as np
import polars as pl

from src.causal.benchmarks import (
    CRITEO_FEATURE_COLS,
    _hamilton_quotas,
    prepare_criteo_stratified_sample,
    run_obd_benchmark,
)
from src.causal.config import load_config


def _write_synthetic_criteo_gz(path: Path, n_rows: int = 10_000, seed: int = 42) -> dict[tuple[int, int], int]:
    """Create a realistic mini-Criteo .csv.gz (~85% treated, ~0.5% conversion)."""
    rng = np.random.default_rng(seed)
    features = rng.normal(loc=5.0, scale=2.0, size=(n_rows, len(CRITEO_FEATURE_COLS)))
    treatment = (rng.random(n_rows) < 0.85).astype(np.int8)
    conv_prob = np.where(treatment == 1, 0.0055, 0.0040)
    conversion = (rng.random(n_rows) < conv_prob).astype(np.int8)
    visit = np.maximum(conversion, (rng.random(n_rows) < 0.045).astype(np.int8))
    exposure = np.minimum(treatment, (rng.random(n_rows) < 0.030).astype(np.int8))

    # Guarantee every (treatment, conversion) stratum is populated.
    for idx, (t_req, c_req) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        treatment[idx] = t_req
        conversion[idx] = c_req

    header = list(CRITEO_FEATURE_COLS) + ["treatment", "conversion", "visit", "exposure"]
    counts: dict[tuple[int, int], int] = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i in range(n_rows):
            t_i = int(treatment[i])
            c_i = int(conversion[i])
            counts[(t_i, c_i)] += 1
            writer.writerow(
                [f"{features[i, j]:.6f}" for j in range(len(CRITEO_FEATURE_COLS))]
                + [t_i, c_i, int(visit[i]), int(exposure[i])]
            )
    return counts


def test_hamilton_quotas_exact_sum_and_min_one() -> None:
    counts = {(0, 0): 1490, (0, 1): 10, (1, 0): 8450, (1, 1): 50}
    quotas = _hamilton_quotas(counts, target_total=2000)
    assert sum(quotas.values()) == 2000
    assert all(q >= 1 for q in quotas.values())
    assert all(quotas[k] <= counts[k] for k in counts)


def test_prepare_criteo_stratified_sample_preserves_strata_and_gzip(tmp_path: Path) -> None:
    raw_path = tmp_path / "mini_criteo.csv.gz"
    out_path = tmp_path / "mini_sample.parquet"
    out_path_repeat = tmp_path / "mini_sample_repeat.parquet"
    pop_counts = _write_synthetic_criteo_gz(raw_path, n_rows=10_000, seed=42)

    meta = prepare_criteo_stratified_sample(
        raw_path=raw_path,
        processed_path=out_path,
        sample_rows=2000,
        batch_size=2500,
        seed=42,
        max_ram_gb=6.0,
    )

    assert out_path.exists()
    df = pl.read_parquet(out_path)
    assert df.height == 2000
    for col in CRITEO_FEATURE_COLS:
        assert col in df.columns
        assert df.schema[col] == pl.Float32
    for col in ("treatment", "conversion", "visit", "exposure"):
        assert col in df.columns
        assert df.schema[col] == pl.Int8

    assert meta["total_population_rows"] == 10_000
    assert meta["rows_seen_pass2"] == 10_000
    assert meta["sample_rows"] == 2000
    assert meta["max_stratum_prop_abs_diff"] <= 5e-3
    assert meta["profiling"]["peak_rss_gb"] <= 6.0

    # Independently verify stratum proportions from the saved Parquet.
    grouped = df.group_by(["treatment", "conversion"]).len()
    sample_counts = {
        (int(r["treatment"]), int(r["conversion"])): int(r["len"])
        for r in grouped.iter_rows(named=True)
    }
    assert set(sample_counts.keys()) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for stratum, pop_c in pop_counts.items():
        pop_prop = pop_c / 10_000.0
        samp_prop = sample_counts[stratum] / 2000.0
        assert abs(pop_prop - samp_prop) <= 5e-3

    # Verify deterministic reproducibility with the same seed.
    prepare_criteo_stratified_sample(
        raw_path=raw_path,
        processed_path=out_path_repeat,
        sample_rows=2000,
        batch_size=2500,
        seed=42,
        max_ram_gb=6.0,
    )
    assert df.equals(pl.read_parquet(out_path_repeat))


def test_obd_benchmark_men_smoke(tmp_path: Path) -> None:
    cfg = load_config()
    fig_path = tmp_path / "obd_men_smoke.png"
    res = run_obd_benchmark(cfg, campaigns=("men",), figure_path=fig_path)

    assert fig_path.exists()
    assert fig_path.stat().st_size > 0
    assert res["all_parity_passed"] is True
    assert res["max_obp_abs_diff"] <= 1e-6

    men = res["campaigns"]["men"]
    for policy in ("random", "bts"):
        gt = men["ground_truth"][policy]["value"]
        assert math.isfinite(gt)
        assert 0.0 <= gt <= 1.0

    for dir_key in ("random_to_bts", "bts_to_random"):
        d = men["directions"][dir_key]
        assert d["all_parity_passed"] is True
        assert d["max_obp_abs_diff"] <= 1e-6
        assert set(d["obp_parity"].keys()) == {"dm", "ips", "snips", "dr", "sndr"}
        for parity in d["obp_parity"].values():
            assert parity["abs_diff"] <= 1e-6
            assert parity["passed"] is True

        raw_ess = d["raw_iw_diagnostics"]["ess"]
        raw_ess_pct = d["raw_iw_diagnostics"]["ess_pct"]
        assert math.isfinite(raw_ess) and raw_ess > 0.0
        assert math.isfinite(raw_ess_pct) and 0.0 < raw_ess_pct <= 100.0 + 1e-6

        ests = d["estimators"]
        for expected in ("dm", "ips", "snips", "dr", "sndr", "clipped_ips_10"):
            assert expected in ests
        for est_key, metrics in ests.items():
            for field in (
                "value",
                "ci_low",
                "ci_high",
                "std_error",
                "ess",
                "ess_pct",
                "max_weight",
                "abs_error",
                "rel_error_pct",
            ):
                assert math.isfinite(metrics[field]), f"{dir_key}.{est_key}.{field} non-finite"
            assert metrics["ci_low"] <= metrics["ci_high"]
            assert metrics["ess"] > 0.0
            assert 0.0 < metrics["ess_pct"] <= 100.0 + 1e-6
