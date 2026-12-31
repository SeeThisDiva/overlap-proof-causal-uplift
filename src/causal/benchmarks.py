"""Phase 6 real-world benchmarks: Criteo Uplift v2.1 & ZOZOTOWN Open Bandit Dataset."""

from __future__ import annotations

import gc
import gzip
import io
import itertools
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.causal.config import load_config, resolve_path, resolve_project_root
from src.causal.metrics import (
    bootstrap_uplift_metrics,
    qini_curve,
    uplift_by_decile,
)
from src.causal.ope import (
    OPEResult,
    evaluate_all_ope_estimators,
    fit_crossfit_reward_model,
    kish_ess,
)
from src.causal.uplift import (
    ConversionPropensityBaseline,
    DRLearner,
    SLearner,
    TLearner,
    XLearner,
)
from src.causal.utils import PeakMemoryTracker, save_json, set_global_seed

CRITEO_FEATURE_COLS: tuple[str, ...] = tuple(f"f{i}" for i in range(12))
CRITEO_REQUIRED_COLS: tuple[str, ...] = CRITEO_FEATURE_COLS + ("treatment", "conversion")
CRITEO_OPTIONAL_COLS: tuple[str, ...] = ("visit", "exposure")
OBD_CAMPAIGNS: tuple[str, ...] = ("all", "men", "women")
OBD_PARITY_KEYS: tuple[str, ...] = ("dm", "ips", "snips", "dr", "sndr")


def _stratum_key(treatment: int, conversion: int) -> str:
    return f"t={int(treatment)},c={int(conversion)}"


def _to_repo_relative_posix(path: Path) -> str:
    """Return a repo-relative POSIX path when inside the project root, else POSIX path."""
    resolved = Path(path).resolve()
    root = resolve_project_root().resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _hamilton_quotas(
    counts: dict[tuple[int, int], int],
    target_total: int,
) -> dict[tuple[int, int], int]:
    """Apportion exact integer sample quotas via Hamilton (largest-remainder) method."""
    if not _is_strict_int(target_total):
        raise ValueError(f"target_total must be an int, got {target_total!r}")
    target_total_int = int(target_total)
    if target_total_int <= 0:
        raise ValueError(f"sample_rows must be > 0, got {target_total_int}")

    validated_counts: dict[tuple[int, int], int] = {}
    for s, c in counts.items():
        if not _is_strict_int(c):
            raise ValueError(f"Stratum {s} count must be an int, got {c!r}")
        c_int = int(c)
        if c_int < 0:
            raise ValueError(f"Stratum {s} count must be >= 0, got {c_int}")
        validated_counts[s] = c_int

    total = int(sum(validated_counts.values()))
    if total <= 0:
        raise ValueError("Population has 0 rows; cannot stratify sample.")

    target = min(target_total_int, total)
    non_empty = [s for s, c in validated_counts.items() if c > 0]
    if target == total:
        return {s: int(c) for s, c in validated_counts.items()}

    exact = {s: (validated_counts[s] * target) / total for s in validated_counts}
    quotas = {
        s: min(int(validated_counts[s]), int(math.floor(exact[s])))
        for s in validated_counts
    }
    remainder = target - sum(quotas.values())

    order = sorted(
        validated_counts.keys(),
        key=lambda s: (-(exact[s] - quotas[s]), -validated_counts[s], s),
    )
    for s in order:
        if remainder <= 0:
            break
        if quotas[s] < validated_counts[s]:
            quotas[s] += 1
            remainder -= 1

    # Guarantee every non-empty stratum gets at least 1 row when target allows it.
    if target >= len(non_empty):
        zero_strata = sorted(s for s in non_empty if quotas[s] == 0)
        for zs in zero_strata:
            donors = [d for d in non_empty if quotas[d] > 1]
            if not donors:
                break
            donor = max(donors, key=lambda d: (quotas[d] - exact[d], quotas[d]))
            quotas[donor] -= 1
            quotas[zs] = 1

    if sum(quotas.values()) != target:
        raise RuntimeError(
            f"Hamilton quota sum mismatch: expected {target}, got {sum(quotas.values())}"
        )
    return quotas


def _iter_criteo_batches(
    raw_path: Path,
    columns: list[str],
    schema_overrides: dict[str, pl.DataType],
    batch_size: int,
) -> Iterator[tuple[str, pl.DataFrame]]:
    """Stream CSV or CSV.GZ in bounded batches via Polars (with gzip chunk fallback)."""
    yielded_any = False
    try:
        reader = pl.read_csv_batched(  # type: ignore[attr-defined]
            raw_path,
            columns=columns,
            schema_overrides=schema_overrides,
            batch_size=batch_size,
        )
        while True:
            batches = reader.next_batches(1)
            if not batches:
                break
            for batch_df in batches:
                if batch_df.height > 0:
                    yielded_any = True
                    yield "polars_batched", batch_df.select(columns)
        return
    except (AttributeError, TypeError, NotImplementedError, pl.exceptions.PolarsError):
        if yielded_any:
            raise

    opener = gzip.open if raw_path.suffix.lower() == ".gz" else open
    with opener(raw_path, "rb") as fh:
        header = fh.readline()
        if not header:
            return
        while True:
            lines = list(itertools.islice(fh, batch_size))
            if not lines:
                break
            buf = io.BytesIO(header + b"".join(lines))
            batch_df = pl.read_csv(
                buf,
                columns=columns,
                schema_overrides=schema_overrides,
            ).select(columns)
            del buf, lines
            if batch_df.height > 0:
                yield "gzip_chunked_polars", batch_df


def _collect_streaming(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect a Polars LazyFrame using streaming engine across Polars 1.x/2.x APIs."""
    try:
        return lf.collect(engine="streaming")
    except TypeError:
        return lf.collect(streaming=True)  # type: ignore[call-overload]


def _compute_strata_counts_from_df(df: pl.DataFrame) -> dict[tuple[int, int], int]:
    """Return sorted {(treatment, conversion): count} dict from a Polars DataFrame."""
    grouped = (
        df.group_by(["treatment", "conversion"])
        .len()
        .sort(["treatment", "conversion"])
    )
    strata: dict[tuple[int, int], int] = {}
    for row in grouped.iter_rows(named=True):
        t_val = row["treatment"]
        c_val = row["conversion"]
        if t_val is None or c_val is None:
            raise ValueError("Found null values in treatment or conversion columns.")
        t_int, c_int = int(t_val), int(c_val)
        if t_int not in (0, 1) or c_int not in (0, 1):
            raise ValueError(
                f"Expected binary (treatment, conversion), got ({t_int}, {c_int})"
            )
        strata[(t_int, c_int)] = int(row["len"])
    return strata


def prepare_criteo_stratified_sample(
    raw_path: Path,
    processed_path: Path,
    sample_rows: int = 1_500_000,
    batch_size: int = 500_000,
    seed: int = 42,
    max_ram_gb: float = 6.0,
) -> dict[str, Any]:
    """Stream Criteo Uplift v2.1 and save an exact stratified SRSWOR Parquet sample."""
    raw_path = Path(raw_path)
    processed_path = Path(processed_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Criteo raw dataset not found: {raw_path}")
    if sample_rows <= 0:
        raise ValueError(f"sample_rows must be > 0, got {sample_rows}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    tracker = PeakMemoryTracker(max_ram_gb=max_ram_gb)
    with tracker:
        try:
            schema = pl.scan_csv(raw_path).collect_schema()
        except pl.exceptions.NoDataError as exc:
            raise ValueError(f"Empty CSV file: {raw_path}") from exc
        schema_names = list(schema.names())
        if not schema_names:
            raise ValueError(f"Empty CSV file: {raw_path}")
        missing = [c for c in CRITEO_REQUIRED_COLS if c not in schema_names]
        if missing:
            raise ValueError(
                f"Criteo dataset at {raw_path} missing required columns: {missing}"
            )
        present_optional = [c for c in CRITEO_OPTIONAL_COLS if c in schema_names]
        present_cols = list(CRITEO_REQUIRED_COLS) + present_optional

        schema_overrides: dict[str, Any] = {
            c: pl.Float32 for c in CRITEO_FEATURE_COLS
        }
        schema_overrides["treatment"] = pl.Int8
        schema_overrides["conversion"] = pl.Int8
        for opt_col in present_optional:
            schema_overrides[opt_col] = pl.Int8

        # Pass 1: exact population counts per (treatment, conversion) via lazy scan.
        try:
            counts_df = _collect_streaming(
                pl.scan_csv(raw_path, schema_overrides=schema_overrides)
                .group_by(["treatment", "conversion"])
                .len()
            ).sort(["treatment", "conversion"])
        except pl.exceptions.NoDataError as exc:
            raise ValueError(f"Empty CSV file: {raw_path}") from exc

        pop_strata: dict[tuple[int, int], int] = {}
        for row in counts_df.iter_rows(named=True):
            t_val = row["treatment"]
            c_val = row["conversion"]
            if t_val is None or c_val is None:
                raise ValueError("Null treatment/conversion encountered in Criteo scan.")
            t_int, c_int = int(t_val), int(c_val)
            if t_int not in (0, 1) or c_int not in (0, 1):
                raise ValueError(
                    f"Non-binary (treatment, conversion) encountered: ({t_int}, {c_int})"
                )
            pop_strata[(t_int, c_int)] = int(row["len"])

        total_rows = int(sum(pop_strata.values()))
        target_quotas = _hamilton_quotas(pop_strata, int(sample_rows))

        # Pass 2: single streaming pass with per-stratum uniform-priority SRSWOR.
        rng = np.random.default_rng(seed)
        reservoirs: dict[tuple[int, int], tuple[np.ndarray, pl.DataFrame] | None] = {
            s: None for s, q in target_quotas.items() if q > 0
        }
        max_keys: dict[tuple[int, int], float] = {
            s: float("inf") for s, q in target_quotas.items() if q > 0
        }
        rows_seen_pass2 = 0
        reader_backend = "none"

        for backend, batch_df in _iter_criteo_batches(
            raw_path=raw_path,
            columns=present_cols,
            schema_overrides=schema_overrides,
            batch_size=batch_size,
        ):
            reader_backend = backend
            rows_seen_pass2 += batch_df.height
            t_arr = batch_df["treatment"].to_numpy()
            c_arr = batch_df["conversion"].to_numpy()

            for stratum, quota in target_quotas.items():
                if quota <= 0:
                    continue
                t_s, c_s = stratum
                mask = (t_arr == t_s) & (c_arr == c_s)
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                cand_keys = rng.random(idx.size, dtype=np.float64)

                # Pre-filter incoming rows once reservoir is full to cut concat RAM.
                cur_max = max_keys[stratum]
                if np.isfinite(cur_max):
                    keep_cand = cand_keys < cur_max
                    if not np.any(keep_cand):
                        continue
                    idx = idx[keep_cand]
                    cand_keys = cand_keys[keep_cand]

                cand_df = batch_df.gather(idx)
                existing = reservoirs[stratum]
                if existing is None:
                    comb_keys = cand_keys
                    comb_df = cand_df
                else:
                    prev_keys, prev_df = existing
                    comb_keys = np.concatenate((prev_keys, cand_keys))
                    comb_df = pl.concat([prev_df, cand_df], rechunk=False)

                if comb_keys.size > quota:
                    keep_pos = np.argpartition(comb_keys, quota - 1)[:quota]
                    comb_keys = comb_keys[keep_pos]
                    comb_df = comb_df.gather(keep_pos)
                    max_keys[stratum] = float(comb_keys.max())
                elif comb_keys.size == quota:
                    max_keys[stratum] = float(comb_keys.max())

                reservoirs[stratum] = (comb_keys, comb_df)

            del batch_df, t_arr, c_arr

        if rows_seen_pass2 != total_rows:
            raise RuntimeError(
                f"Streaming pass row mismatch: pass 1 counted {total_rows}, "
                f"pass 2 read {rows_seen_pass2}"
            )

        pieces: list[pl.DataFrame] = []
        for stratum, quota in sorted(target_quotas.items()):
            if quota <= 0:
                continue
            entry = reservoirs[stratum]
            if entry is None or entry[1].height != quota:
                actual = 0 if entry is None else entry[1].height
                raise RuntimeError(
                    f"Stratum {stratum} expected {quota} rows, collected {actual}"
                )
            pieces.append(entry[1])

        reservoirs.clear()
        sample_df = pl.concat(pieces, rechunk=True)
        del pieces

        # Shuffle deterministically so rows are not grouped by stratum.
        perm = rng.permutation(sample_df.height)
        sample_df = sample_df.gather(perm)
        del perm

        processed_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = processed_path.with_name(f"{processed_path.stem}.tmp.parquet")
        sample_df.write_parquet(tmp_path)
        tmp_path.replace(processed_path)

        sample_strata = _compute_strata_counts_from_df(sample_df)
        sample_count = int(sample_df.height)
        del sample_df
        gc.collect()

    tracker.assert_within_limit()

    all_strata = sorted(set(pop_strata.keys()) | set(sample_strata.keys()))
    pop_strata_named = {_stratum_key(*s): int(pop_strata.get(s, 0)) for s in all_strata}
    sample_strata_named = {
        _stratum_key(*s): int(sample_strata.get(s, 0)) for s in all_strata
    }
    pop_props = {
        _stratum_key(*s): float(pop_strata.get(s, 0) / total_rows) for s in all_strata
    }
    sample_props = {
        _stratum_key(*s): float(sample_strata.get(s, 0) / sample_count)
        for s in all_strata
    }
    max_prop_diff = max(
        abs(pop_props[k] - sample_props[k]) for k in pop_props
    )

    pop_conv = sum(c for (_, conv), c in pop_strata.items() if conv == 1)
    samp_conv = sum(c for (_, conv), c in sample_strata.items() if conv == 1)
    pop_treat = sum(c for (treat, _), c in pop_strata.items() if treat == 1)
    samp_treat = sum(c for (treat, _), c in sample_strata.items() if treat == 1)

    return {
        "raw_path": str(raw_path),
        "processed_path": _to_repo_relative_posix(processed_path),
        "reader_backend": reader_backend,
        "columns": present_cols,
        "seed": int(seed),
        "total_population_rows": total_rows,
        "rows_seen_pass2": int(rows_seen_pass2),
        "requested_sample_rows": int(sample_rows),
        "sample_rows": sample_count,
        "target_quotas": {
            _stratum_key(*s): int(q) for s, q in sorted(target_quotas.items())
        },
        "population_strata": pop_strata_named,
        "sample_strata": sample_strata_named,
        "population_strata_props": pop_props,
        "sample_strata_props": sample_props,
        "max_stratum_prop_abs_diff": float(max_prop_diff),
        "population_conv_rate": float(pop_conv / total_rows),
        "sample_conv_rate": float(samp_conv / sample_count),
        "population_treat_rate": float(pop_treat / total_rows),
        "sample_treat_rate": float(samp_treat / sample_count),
        "profiling": tracker.summary_dict(),
    }


def _contains_array_or_large_nested(seq: list[Any] | tuple[Any, ...]) -> bool:
    """Return True if sequence holds any ndarray or nested sequence of length > 50."""
    return any(
        isinstance(item, np.ndarray)
        or (
            isinstance(item, (list, tuple))
            and (len(item) > 50 or _contains_array_or_large_nested(item))
        )
        for item in seq
    )


def _summarize_crossfit_audit(audit: Any) -> dict[str, Any] | None:
    """Keep compact audit summaries without dumping row-level arrays into JSON."""
    if audit is None:
        return None
    if isinstance(audit, dict):
        summary: dict[str, Any] = {}
        disjoint_all_folds: bool | None = None
        if "train_indices" in audit and "val_indices" in audit:
            tr_folds = audit["train_indices"]
            va_folds = audit["val_indices"]
            if (
                isinstance(tr_folds, (list, tuple))
                and isinstance(va_folds, (list, tuple))
                and len(tr_folds) == len(va_folds)
                and len(tr_folds) > 0
            ):
                all_disjoint = True
                for tr_f, va_f in zip(tr_folds, va_folds, strict=True):
                    if np.intersect1d(np.asarray(tr_f), np.asarray(va_f)).size > 0:
                        all_disjoint = False
                        break
                disjoint_all_folds = all_disjoint

        for k, v in audit.items():
            if isinstance(v, np.ndarray):
                if v.size <= 50:
                    summary[str(k)] = v.tolist()
                else:
                    summary[str(k)] = {
                        "shape": list(v.shape),
                        "mean": float(np.mean(v)),
                        "std": float(np.std(v)),
                        "min": float(np.min(v)),
                        "max": float(np.max(v)),
                    }
            elif isinstance(v, (list, tuple)):
                if _contains_array_or_large_nested(v):
                    summary[str(k)] = {
                        "n_folds": len(v),
                        "fold_sizes": [int(np.asarray(a).size) for a in v],
                    }
                elif len(v) > 50:
                    arr = np.asarray(v)
                    summary[str(k)] = {"length": len(v), "preview": arr[:5].tolist()}
                elif any(isinstance(x, dict) for x in v):
                    summary[str(k)] = [
                        _summarize_crossfit_audit(x) if isinstance(x, dict) else x
                        for x in v
                    ]
                else:
                    summary[str(k)] = list(v)
            elif isinstance(v, dict):
                summary[str(k)] = _summarize_crossfit_audit(v)
            else:
                summary[str(k)] = v

        if disjoint_all_folds is not None:
            summary["disjoint_all_folds"] = bool(disjoint_all_folds)
        return summary
    return {"value": str(audit)}


def _score_tie_stats(scores: np.ndarray) -> tuple[int, float]:
    """Return (n_unique_scores, largest_tie_pct) for a 1D prediction vector."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return 0, 0.0
    _, counts = np.unique(arr, return_counts=True)
    return int(counts.size), float(100.0 * int(np.max(counts)) / arr.size)


def _downsample_curve(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    if x.size <= max_points:
        return x, y
    idx = np.unique(np.linspace(0, x.size - 1, num=max_points, dtype=np.int64))
    return x[idx], y[idx]


def _plot_criteo_qini_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    model_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Generate 2-panel Criteo figure: Qini curves & Uplift@20% vs Conversion AUC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = {
        "random": "Random",
        "conversion": "Conversion Propensity",
        "s_learner": "S-Learner",
        "t_learner": "T-Learner",
        "x_learner": "X-Learner (5-fold)",
        "dr_learner": "DR-Learner (5-fold)",
    }
    colors = {
        "random": "#7f8c8d",
        "conversion": "#d55e00",
        "s_learner": "#56b4e9",
        "t_learner": "#009e73",
        "x_learner": "#cc79a7",
        "dr_learner": "#0072b2",
    }
    linestyles = {
        "random": "--",
        "conversion": "-.",
        "s_learner": "-",
        "t_learner": "-",
        "x_learner": "-",
        "dr_learner": "-",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    order = [
        "random",
        "conversion",
        "s_learner",
        "t_learner",
        "x_learner",
        "dr_learner",
    ]
    present = [m for m in order if m in curves]

    # Panel 1: Qini curves.
    if present:
        x_ref, _, y_rand_ref = curves[present[0]]
        xr, yr = _downsample_curve(x_ref, y_rand_ref)
        x_ref_total = float(x_ref[-1]) if x_ref.size > 0 else 0.0
        xr_pct = (xr / x_ref_total) * 100.0 if x_ref_total > 0.0 else xr
        ax1.plot(
            xr_pct,
            yr,
            color="#333333",
            linestyle=":",
            linewidth=1.3,
            label="Theoretical Random",
        )
    for name in present:
        x_pop, y_qini, _ = curves[name]
        xd, yd = _downsample_curve(x_pop, y_qini)
        x_pop_total = float(x_pop[-1]) if x_pop.size > 0 else 0.0
        xd_pct = (xd / x_pop_total) * 100.0 if x_pop_total > 0.0 else xd
        qini_pt = model_results[name]["metrics"]["qini_coeff"]["point"]
        ax1.plot(
            xd_pct,
            yd,
            color=colors.get(name, "#222222"),
            linestyle=linestyles.get(name, "-"),
            linewidth=2.0 if name != "random" else 1.3,
            label=f"{labels.get(name, name)} (Qini={qini_pt:.4f})",
        )
    ax1.set_xlim(0.0, 100.0)
    ax1.set_title("Criteo Uplift v2.1: Held-Out Qini Curves", fontweight="bold")
    ax1.set_xlabel("Population Targeted (%)")
    ax1.set_ylabel("Cumulative Incremental Conversions")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5, frameon=True)

    # Panel 2: Uplift@20% with 95% bootstrap CIs + Conversion ROC-AUC annotation.
    y_pos = np.arange(len(present))
    points = np.array(
        [model_results[m]["metrics"]["uplift@20"]["point"] for m in present],
        dtype=np.float64,
    )
    ci_lows = np.array(
        [model_results[m]["metrics"]["uplift@20"]["ci_low"] for m in present],
        dtype=np.float64,
    )
    ci_highs = np.array(
        [model_results[m]["metrics"]["uplift@20"]["ci_high"] for m in present],
        dtype=np.float64,
    )
    err_low = np.maximum(0.0, points - ci_lows)
    err_high = np.maximum(0.0, ci_highs - points)

    bar_colors = [colors.get(m, "#222222") for m in present]
    ax2.barh(
        y_pos,
        points * 100.0,
        xerr=np.vstack([err_low, err_high]) * 100.0,
        color=bar_colors,
        alpha=0.88,
        capsize=4,
        edgecolor="#222222",
        linewidth=0.6,
    )
    ax2.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([labels.get(m, m) for m in present], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Uplift@20% (percentage points, 95% bootstrap CI)")
    ax2.set_title("Uplift@20% vs. Conversion ROC-AUC", fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)

    x_min = float(min(np.min(ci_lows * 100.0), 0.0))
    x_max = float(max(np.max(ci_highs * 100.0), 0.05))
    span = max(x_max - x_min, 0.1)
    ax2.set_xlim(x_min - 0.08 * span, x_max + 0.42 * span)

    for i, m in enumerate(present):
        auc_val = model_results[m]["roc_auc_conversion"]
        anchor = max(ci_highs[i] * 100.0, 0.0) + 0.02 * span
        ax2.text(
            anchor,
            i,
            f"AUC={auc_val:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#111111",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_criteo_benchmark(
    config: dict[str, Any],
    skip_sample: bool = False,
) -> dict[str, Any]:
    """Run Criteo Uplift v2.1 benchmark across baseline and meta-learners."""
    seed = int(config["seed"])
    set_global_seed(seed)

    raw_path = resolve_path(config["datasets"]["criteo_raw_path"])
    processed_path = resolve_path(config["datasets"]["criteo_processed_path"])
    sample_rows = int(config["datasets"]["criteo_sample_rows"])
    n_folds = int(config["uplift"]["n_folds_crossfit"])
    n_bootstrap = int(config["uplift"]["bootstrap_resamples"])
    ci_alpha = float(config["uplift"]["ci_alpha"])
    max_ram_gb = float(config["profiling"]["max_ram_gb"])

    if skip_sample and processed_path.exists():
        sample_meta: dict[str, Any] = {
            "processed_path": _to_repo_relative_posix(processed_path),
            "skipped_sampling": True,
        }
    else:
        sample_meta = prepare_criteo_stratified_sample(
            raw_path=raw_path,
            processed_path=processed_path,
            sample_rows=sample_rows,
            seed=seed,
            max_ram_gb=max_ram_gb,
        )

    df = pl.read_parquet(processed_path)
    missing = [c for c in CRITEO_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Processed Criteo Parquet missing required columns: {missing}"
        )

    if sample_meta.get("skipped_sampling"):
        strata_existing = _compute_strata_counts_from_df(df)
        n_existing = int(df.height)
        sample_meta["sample_rows"] = n_existing
        sample_meta["sample_strata"] = {
            _stratum_key(*s): int(c) for s, c in strata_existing.items()
        }
        sample_meta["sample_conv_rate"] = float(
            sum(c for (_, conv), c in strata_existing.items() if conv == 1) / n_existing
        )

    X = df.select(CRITEO_FEATURE_COLS).to_numpy().astype(np.float32, copy=False)
    t = df["treatment"].to_numpy().astype(np.int64, copy=False)
    y = df["conversion"].to_numpy().astype(np.float64, copy=False)
    visit = (
        df["visit"].to_numpy().astype(np.int8, copy=False)
        if "visit" in df.columns
        else np.zeros(df.height, dtype=np.int8)
    )
    del df
    gc.collect()

    if not np.all(np.isfinite(X)):
        raise ValueError("Criteo feature matrix contains NaN or Inf values.")

    strat = (2 * t + y.astype(np.int64)).astype(np.int8)
    indices = np.arange(y.size, dtype=np.int64)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=strat,
    )
    del strat, indices

    X_train, X_test = X[train_idx], X[test_idx]
    t_train, t_test = t[train_idx], t[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    visit_test = visit[test_idx]
    del X, t, y, visit
    gc.collect()

    lgbm_params: dict[str, Any] = {
        "n_estimators": 150,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": 8,
    }

    rng = np.random.default_rng(seed)
    score_map: dict[str, np.ndarray] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    model_results: dict[str, dict[str, Any]] = {}

    # Random baseline.
    score_random = rng.random(y_test.size)
    score_map["random"] = score_random
    curves["random"] = qini_curve(y_test, t_test, score_random)
    rand_n_unique, rand_largest_tie_pct = _score_tie_stats(score_random)
    model_results["random"] = {
        "roc_auc_conversion": float(roc_auc_score(y_test, score_random)),
        "n_unique_scores": rand_n_unique,
        "largest_tie_pct": rand_largest_tie_pct,
        "metrics": bootstrap_uplift_metrics(
            y_test,
            t_test,
            score_random,
            k_values=(0.10, 0.20, 0.30),
            n_bootstrap=n_bootstrap,
            alpha=ci_alpha,
            seed=seed,
        ),
        "uplift_by_decile": uplift_by_decile(y_test, t_test, score_random, n_bins=10),
        "fit_time_s": 0.0,
        "predict_time_s": 0.0,
        "peak_rss_mb": 0.0,
        "crossfit_audit": None,
    }

    learners: list[tuple[str, Any, bool]] = [
        (
            "conversion",
            ConversionPropensityBaseline(seed=seed, lgbm_params=lgbm_params),
            False,
        ),
        ("s_learner", SLearner(seed=seed, lgbm_params=lgbm_params), True),
        ("t_learner", TLearner(seed=seed, lgbm_params=lgbm_params), True),
        (
            "x_learner",
            XLearner(
                n_folds=n_folds,
                propensity_clip=0.01,
                seed=seed,
                lgbm_params=lgbm_params,
            ),
            True,
        ),
        (
            "dr_learner",
            DRLearner(
                n_folds=n_folds,
                propensity_clip=0.01,
                seed=seed,
                lgbm_params=lgbm_params,
            ),
            True,
        ),
    ]

    for name, model, uses_treatment in learners:
        fit_tracker = PeakMemoryTracker(max_ram_gb=max_ram_gb)
        with fit_tracker:
            t0 = time.perf_counter()
            if uses_treatment:
                model.fit(X_train, t_train, y_train)
            else:
                model.fit(X_train, y_train)
            fit_time_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            scores = np.asarray(model.predict(X_test), dtype=np.float64)
            predict_time_s = time.perf_counter() - t1
        fit_tracker.assert_within_limit()

        if not np.all(np.isfinite(scores)):
            raise ValueError(f"Model {name} produced non-finite predictions.")

        score_map[name] = scores
        curves[name] = qini_curve(y_test, t_test, scores)
        n_unique_scores, largest_tie_pct = _score_tie_stats(scores)
        model_results[name] = {
            "roc_auc_conversion": float(roc_auc_score(y_test, scores)),
            "n_unique_scores": n_unique_scores,
            "largest_tie_pct": largest_tie_pct,
            "metrics": bootstrap_uplift_metrics(
                y_test,
                t_test,
                scores,
                k_values=(0.10, 0.20, 0.30),
                n_bootstrap=n_bootstrap,
                alpha=ci_alpha,
                seed=seed,
            ),
            "uplift_by_decile": uplift_by_decile(y_test, t_test, scores, n_bins=10),
            "fit_time_s": round(fit_time_s, 4),
            "predict_time_s": round(predict_time_s, 4),
            "peak_rss_mb": round(fit_tracker.peak_rss_mb, 2),
            "crossfit_audit": _summarize_crossfit_audit(
                getattr(model, "crossfit_audit_", None)
            ),
        }
        del model
        gc.collect()

    preds_path = resolve_path("data/processed/criteo_test_preds.parquet")
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df = pl.DataFrame(
        {
            "treatment": t_test.astype(np.int8),
            "conversion": y_test.astype(np.int8),
            "visit": visit_test.astype(np.int8),
            "score_random": score_map["random"].astype(np.float64),
            "score_conversion": score_map["conversion"].astype(np.float64),
            "score_s_learner": score_map["s_learner"].astype(np.float64),
            "score_t_learner": score_map["t_learner"].astype(np.float64),
            "score_x_learner": score_map["x_learner"].astype(np.float64),
            "score_dr_learner": score_map["dr_learner"].astype(np.float64),
        }
    )
    tmp_preds = preds_path.with_name(f"{preds_path.stem}.tmp.parquet")
    preds_df.write_parquet(tmp_preds)
    tmp_preds.replace(preds_path)
    del preds_df

    fig_path = _plot_criteo_qini_curves(
        curves=curves,
        model_results=model_results,
        out_path=resolve_path("figures/phase6_criteo_qini_curves.png"),
    )

    candidate_names = [m for m in model_results if m != "random"]
    best_by_qini = max(
        candidate_names,
        key=lambda m: model_results[m]["metrics"]["qini_coeff"]["point"],
    )
    best_by_auuc = max(
        candidate_names,
        key=lambda m: model_results[m]["metrics"]["auuc"]["point"],
    )
    best_by_uplift_20 = max(
        candidate_names,
        key=lambda m: model_results[m]["metrics"]["uplift@20"]["point"],
    )
    best_by_auc = max(
        candidate_names,
        key=lambda m: model_results[m]["roc_auc_conversion"],
    )
    qini_best_m = model_results[best_by_qini]["metrics"]["qini_coeff"]
    qini_auc_best_m = model_results[best_by_auc]["metrics"]["qini_coeff"]
    qini_diff_auc_best_minus_qini_best = float(
        qini_auc_best_m["point"] - qini_best_m["point"]
    )
    high_auc_vs_low_qini_point_diff_only = bool(best_by_auc != best_by_qini)
    high_auc_vs_low_qini_non_overlapping_ci = bool(
        best_by_auc != best_by_qini
        and float(qini_auc_best_m["ci_high"]) < float(qini_best_m["ci_low"])
    )

    return {
        "sampling": sample_meta,
        "split": {
            "train_rows": int(y_train.size),
            "test_rows": int(y_test.size),
            "train_conv_rate": float(np.mean(y_train)),
            "test_conv_rate": float(np.mean(y_test)),
            "train_treat_rate": float(np.mean(t_train)),
            "test_treat_rate": float(np.mean(t_test)),
        },
        "lgbm_params": lgbm_params,
        "n_folds_crossfit": n_folds,
        "n_bootstrap": n_bootstrap,
        "ci_alpha": ci_alpha,
        "models": model_results,
        "best_by_qini": best_by_qini,
        "best_by_auuc": best_by_auuc,
        "best_by_uplift_20": best_by_uplift_20,
        "best_by_conversion_auc": best_by_auc,
        "qini_diff_auc_best_minus_qini_best": qini_diff_auc_best_minus_qini_best,
        "high_auc_vs_low_qini_point_diff_only": high_auc_vs_low_qini_point_diff_only,
        "high_auc_vs_low_qini_non_overlapping_ci": high_auc_vs_low_qini_non_overlapping_ci,
        "high_auc_vs_low_qini_observed": high_auc_vs_low_qini_non_overlapping_ci,
        "test_preds_path": _to_repo_relative_posix(preds_path),
        "figure_path": _to_repo_relative_posix(fig_path),
    }


def _bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute sample mean and percentile bootstrap CI without huge memory allocations."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    point = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(arr[idx]))
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "value": point,
        "mean": float(np.mean(boot_means)),
        "std_error": float(np.std(boot_means, ddof=1)) if n_bootstrap > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "n_rounds": int(n),
    }


def _compute_empirical_action_dist(
    action: np.ndarray,
    position: np.ndarray,
    n_actions: int,
    len_list: int,
    n_target_rounds: int,
) -> np.ndarray:
    """Estimate empirical (action, position) policy probabilities broadcast to target rounds."""
    probs = np.zeros((n_actions, len_list), dtype=np.float64)
    for p in range(len_list):
        mask = position == p
        if np.any(mask):
            counts = np.bincount(action[mask], minlength=n_actions).astype(np.float64)
            probs[:, p] = counts / counts.sum()
        else:
            probs[:, p] = 1.0 / n_actions
    return np.broadcast_to(
        probs[None, :, :], (n_target_rounds, n_actions, len_list)
    ).copy()


def _sanitize_obd_context(raw_context: Any) -> tuple[np.ndarray, int]:
    """Convert OBD context to finite float64 2D matrix and return count of imputed entries."""
    X = np.asarray(raw_context, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D OBD context, got shape {X.shape}")
    non_finite_mask = ~np.isfinite(X)
    n_non_finite = int(np.sum(non_finite_mask))
    if n_non_finite > 0:
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, n_non_finite


def _evaluate_obd_direction(
    name: str,
    fb_log: dict[str, Any],
    action_dist: np.ndarray,
    true_value: float,
    n_actions: int,
    len_list: int,
    n_folds: int,
    clip_thresholds: tuple[float, ...],
    n_bootstrap: int,
    alpha: float,
    obp_atol: float,
    seed: int,
) -> dict[str, Any]:
    """Run from-scratch OPE estimators and exact obp parity check for one transfer direction."""
    from obp.ope import (
        DirectMethod,
        DoublyRobust,
        InverseProbabilityWeighting,
        SelfNormalizedDoublyRobust,
        SelfNormalizedInverseProbabilityWeighting,
    )

    action = np.asarray(fb_log["action"], dtype=np.int64)
    reward = np.asarray(fb_log["reward"], dtype=np.float64)
    pscore = np.asarray(fb_log["pscore"], dtype=np.float64)
    position = np.asarray(fb_log["position"], dtype=np.int64)
    X, n_non_finite = _sanitize_obd_context(fb_log["context"])

    if np.any(pscore <= 0.0) or not np.all(np.isfinite(pscore)):
        raise ValueError(f"Invalid propensity scores in OBD {name}.")

    q_hat = np.asarray(
        fit_crossfit_reward_model(
            X=X,
            action=action,
            reward=reward,
            n_actions=n_actions,
            position=position,
            len_list=len_list,
            n_folds=n_folds,
            seed=seed,
            model_type="logistic",
            binary_reward=True,
        ),
        dtype=np.float64,
    )

    ope_results: dict[str, OPEResult] = evaluate_all_ope_estimators(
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

    # Diagnostic raw importance-weight summary via shared kish_ess helper.
    raw_iw = action_dist[np.arange(reward.size), action, position] / pscore
    raw_ess, raw_ess_pct = kish_ess(raw_iw)

    # Exact verification against obp (used strictly as parity benchmark).
    obp_dm = DirectMethod().estimate_policy_value(
        action_dist=action_dist,
        estimated_rewards_by_reg_model=q_hat,
        position=position,
    )
    obp_ips = InverseProbabilityWeighting().estimate_policy_value(
        reward=reward,
        action=action,
        pscore=pscore,
        action_dist=action_dist,
        position=position,
    )
    obp_snips = SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(
        reward=reward,
        action=action,
        pscore=pscore,
        action_dist=action_dist,
        position=position,
    )
    obp_dr = DoublyRobust().estimate_policy_value(
        reward=reward,
        action=action,
        pscore=pscore,
        action_dist=action_dist,
        estimated_rewards_by_reg_model=q_hat,
        position=position,
    )
    obp_sndr = SelfNormalizedDoublyRobust().estimate_policy_value(
        reward=reward,
        action=action,
        pscore=pscore,
        action_dist=action_dist,
        estimated_rewards_by_reg_model=q_hat,
        position=position,
    )
    obp_ref = {
        "dm": float(obp_dm),
        "ips": float(obp_ips),
        "snips": float(obp_snips),
        "dr": float(obp_dr),
        "sndr": float(obp_sndr),
    }

    obp_parity: dict[str, dict[str, Any]] = {}
    for key in OBD_PARITY_KEYS:
        scratch_val = float(ope_results[key].value)
        ref_val = obp_ref[key]
        abs_diff = abs(scratch_val - ref_val)
        obp_parity[key] = {
            "scratch": scratch_val,
            "obp": ref_val,
            "abs_diff": float(abs_diff),
            "passed": bool(abs_diff <= obp_atol),
        }

    estimators_out: dict[str, dict[str, Any]] = {}
    for est_key, res in ope_results.items():
        d = res.to_dict(include_round_rewards=False)
        abs_err = abs(float(res.value) - true_value)
        rel_err_pct = 100.0 * abs_err / max(abs(true_value), 1e-12)
        d["abs_error"] = float(abs_err)
        d["rel_error_pct"] = float(rel_err_pct)
        d["ci_covers_truth"] = bool(res.ci_low <= true_value <= res.ci_high)
        estimators_out[est_key] = d

    best_est = min(
        estimators_out.keys(),
        key=lambda k: estimators_out[k]["abs_error"],
    )

    return {
        "direction": name,
        "n_rounds": int(reward.size),
        "n_context_non_finite_imputed": n_non_finite,
        "true_target_value": float(true_value),
        "pscore_stats": {
            "min": float(np.min(pscore)),
            "p01": float(np.quantile(pscore, 0.01)),
            "median": float(np.median(pscore)),
            "max": float(np.max(pscore)),
        },
        "raw_iw_diagnostics": {
            "ess": float(raw_ess),
            "ess_pct": float(raw_ess_pct),
            "max_weight": float(np.max(raw_iw)),
            "p99_weight": float(np.quantile(raw_iw, 0.99)),
        },
        "estimators": estimators_out,
        "best_estimator": best_est,
        "obp_parity": obp_parity,
        "max_obp_abs_diff": float(
            max(v["abs_diff"] for v in obp_parity.values())
        ),
        "all_parity_passed": bool(
            all(v["passed"] for v in obp_parity.values())
        ),
    }


def _plot_obd_benchmark(
    campaign_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Generate 2-panel ZOZOTOWN OBD figure: Relative OPE Error % and Kish's ESS %."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    campaigns = list(campaign_results.keys())
    directions = [("random_to_bts", "r→b"), ("bts_to_random", "b→r")]

    # Choose canonical estimator comparison subset (include clipped_ips_10 if present).
    sample_dir = campaign_results[campaigns[0]]["directions"]["random_to_bts"]
    est_keys = [
        k
        for k in ("dm", "ips", "snips", "clipped_ips_10", "dr", "sndr")
        if k in sample_dir["estimators"]
    ]
    est_labels = {
        "dm": "DM",
        "ips": "IPS",
        "snips": "SNIPS",
        "clipped_ips_10": "Clip-IPS(10)",
        "dr": "DR",
        "sndr": "SNDR",
    }
    est_colors = {
        "dm": "#999999",
        "ips": "#d55e00",
        "snips": "#009e73",
        "clipped_ips_10": "#e69f00",
        "dr": "#0072b2",
        "sndr": "#cc79a7",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=150)

    # Panel 1: Relative OPE Error (%) across (campaign, direction).
    group_labels: list[str] = []
    group_entries: list[dict[str, Any]] = []
    for camp in campaigns:
        for dir_key, dir_label in directions:
            group_labels.append(f"{camp}\n{dir_label}")
            group_entries.append(campaign_results[camp]["directions"][dir_key])

    x = np.arange(len(group_labels), dtype=np.float64)
    n_est = max(len(est_keys), 1)
    width = 0.80 / n_est
    offsets = (np.arange(n_est) - (n_est - 1) / 2.0) * width

    for j, ek in enumerate(est_keys):
        vals = [g["estimators"][ek]["rel_error_pct"] for g in group_entries]
        ax1.bar(
            x + offsets[j],
            vals,
            width=width * 0.92,
            color=est_colors.get(ek, "#333333"),
            label=est_labels.get(ek, ek),
            edgecolor="#222222",
            linewidth=0.4,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(group_labels, fontsize=9)
    ax1.tick_params(axis="x", pad=4)
    ax1.set_ylabel("Relative Policy Value Error (%)")
    ax1.set_title("ZOZOTOWN OBD: Relative OPE Error vs. Ground Truth", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="best", fontsize=8, ncol=2, frameon=True)

    # Panel 2: Kish's ESS% for random -> bts vs bts -> random.
    xc = np.arange(len(campaigns), dtype=np.float64)
    bw = 0.34
    r2b_ess = [
        campaign_results[c]["directions"]["random_to_bts"]["raw_iw_diagnostics"]["ess_pct"]
        for c in campaigns
    ]
    b2r_ess = [
        campaign_results[c]["directions"]["bts_to_random"]["raw_iw_diagnostics"]["ess_pct"]
        for c in campaigns
    ]
    bars1 = ax2.bar(
        xc - bw / 2.0,
        r2b_ess,
        width=bw,
        color="#0072b2",
        label="random→bts",
        edgecolor="#222222",
        linewidth=0.5,
    )
    bars2 = ax2.bar(
        xc + bw / 2.0,
        b2r_ess,
        width=bw,
        color="#d55e00",
        label="bts→random",
        edgecolor="#222222",
        linewidth=0.5,
    )
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        label = f"{h:.2f}%" if 0.0 < h < 0.1 else f"{h:.1f}%"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.2,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_xticks(xc)
    ax2.set_xticklabels(campaigns, fontsize=9.5)
    ax2.set_ylim(0.0, max(108.0, max(r2b_ess + b2r_ess, default=100.0) + 12.0))
    ax2.set_ylabel("Kish's Effective Sample Size (% of n)")
    ax2.set_title("ZOZOTOWN OBD: Importance-Weight ESS%", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="best", fontsize=9, frameon=True)

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.text(
        0.5,
        0.015,
        "r→b: random→bts, b→r: bts→random",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#333333",
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_obd_benchmark(
    config: dict[str, Any],
    campaigns: tuple[str, ...] = OBD_CAMPAIGNS,
    figure_path: Path | None = None,
) -> dict[str, Any]:
    """Run ZOZOTOWN Open Bandit Dataset OPE benchmark and verify obp parity."""
    from .obp_compat import load_open_bandit_dataset

    seed = int(config["seed"])
    set_global_seed(seed)

    obd_dir = resolve_path(config["datasets"]["obd_dir"])
    n_folds = int(config["uplift"]["n_folds_crossfit"])
    n_bootstrap = int(config["uplift"]["bootstrap_resamples"])
    ci_alpha = float(config["uplift"]["ci_alpha"])
    clip_thresholds = tuple(float(c) for c in config["ope"]["clip_thresholds"])
    obp_atol = float(config["ope"]["obp_atol"])

    campaign_results: dict[str, dict[str, Any]] = {}
    all_parity_ok = True
    global_max_diff = 0.0

    for camp_idx, campaign in enumerate(campaigns):
        has_local = (
            (obd_dir / "random" / campaign).exists()
            and (obd_dir / "bts" / campaign).exists()
        )
        data_path_arg: Path | None = obd_dir if has_local else None
        source = "local_obd_dir" if has_local else "obp_bundled_sample"

        fb_random = load_open_bandit_dataset(
            behavior_policy="random",
            campaign=campaign,
            data_path=data_path_arg,
        )
        fb_bts = load_open_bandit_dataset(
            behavior_policy="bts",
            campaign=campaign,
            data_path=data_path_arg,
        )

        n_actions = int(fb_random["n_actions"])
        if int(fb_bts["n_actions"]) != n_actions:
            raise ValueError(
                f"Campaign {campaign} n_actions mismatch: "
                f"random={n_actions}, bts={fb_bts['n_actions']}"
            )

        pos_random = np.asarray(fb_random["position"], dtype=np.int64)
        pos_bts = np.asarray(fb_bts["position"], dtype=np.int64)
        len_list = int(
            max(
                int(np.max(pos_random)) + 1,
                int(np.max(pos_bts)) + 1,
            )
        )

        act_bts = np.asarray(fb_bts["action"], dtype=np.int64)
        rew_bts = np.asarray(fb_bts["reward"], dtype=np.float64)
        n_bts = int(rew_bts.size)
        if n_bts < 2:
            raise ValueError(
                f"Campaign {campaign} BTS log needs at least 2 rounds for disjoint split, got {n_bts}"
            )
        bts_rng = np.random.default_rng(seed + camp_idx * 101)
        bts_perm = bts_rng.permutation(n_bts)
        split_mid = n_bts // 2
        bts_policy_idx = bts_perm[:split_mid]
        bts_eval_idx = bts_perm[split_mid:]

        gt_random = _bootstrap_mean_ci(
            fb_random["reward"],
            n_bootstrap=n_bootstrap,
            alpha=ci_alpha,
            seed=seed + camp_idx * 10,
        )
        gt_bts = _bootstrap_mean_ci(
            rew_bts[bts_eval_idx],
            n_bootstrap=n_bootstrap,
            alpha=ci_alpha,
            seed=seed + camp_idx * 10 + 1,
        )

        # Direction 1: evaluate empirical BTS policy (half 1) on random logs
        # against ground-truth BTS reward strictly on disjoint half 2.
        action_dist_bts = _compute_empirical_action_dist(
            action=act_bts[bts_policy_idx],
            position=pos_bts[bts_policy_idx],
            n_actions=n_actions,
            len_list=len_list,
            n_target_rounds=int(len(fb_random["reward"])),
        )
        dir_r2b = _evaluate_obd_direction(
            name="random_to_bts",
            fb_log=fb_random,
            action_dist=action_dist_bts,
            true_value=gt_bts["value"],
            n_actions=n_actions,
            len_list=len_list,
            n_folds=n_folds,
            clip_thresholds=clip_thresholds,
            n_bootstrap=n_bootstrap,
            alpha=ci_alpha,
            obp_atol=obp_atol,
            seed=seed + camp_idx * 10 + 2,
        )

        # Direction 2: evaluate uniform random policy on BTS logs.
        action_dist_uniform = np.full(
            (int(len(fb_bts["reward"])), n_actions, len_list),
            1.0 / n_actions,
            dtype=np.float64,
        )
        dir_b2r = _evaluate_obd_direction(
            name="bts_to_random",
            fb_log=fb_bts,
            action_dist=action_dist_uniform,
            true_value=gt_random["value"],
            n_actions=n_actions,
            len_list=len_list,
            n_folds=n_folds,
            clip_thresholds=clip_thresholds,
            n_bootstrap=n_bootstrap,
            alpha=ci_alpha,
            obp_atol=obp_atol,
            seed=seed + camp_idx * 10 + 3,
        )

        all_parity_ok = all_parity_ok and dir_r2b["all_parity_passed"] and dir_b2r["all_parity_passed"]
        global_max_diff = max(
            global_max_diff,
            dir_r2b["max_obp_abs_diff"],
            dir_b2r["max_obp_abs_diff"],
        )

        campaign_results[campaign] = {
            "data_source": source,
            "n_actions": n_actions,
            "len_list": len_list,
            "bts_policy_approximation": "static_context_free_marginal_P(a|l)",
            "bts_split": {
                "policy_est_rounds": int(bts_policy_idx.size),
                "eval_gt_rounds": int(bts_eval_idx.size),
            },
            "ground_truth": {
                "random": gt_random,
                "bts": gt_bts,
            },
            "directions": {
                "random_to_bts": dir_r2b,
                "bts_to_random": dir_b2r,
            },
        }

    out_fig = (
        Path(figure_path)
        if figure_path is not None
        else resolve_path("figures/phase6_obd_ope_benchmark.png")
    )
    saved_fig = _plot_obd_benchmark(campaign_results=campaign_results, out_path=out_fig)

    return {
        "campaigns": campaign_results,
        "obp_atol": obp_atol,
        "max_obp_abs_diff": float(global_max_diff),
        "all_parity_passed": bool(all_parity_ok),
        "n_folds_crossfit": n_folds,
        "n_bootstrap": n_bootstrap,
        "ci_alpha": ci_alpha,
        "clip_thresholds": list(clip_thresholds),
        "figure_path": _to_repo_relative_posix(saved_fig),
    }


def run_phase_6(
    config: dict[str, Any] | None = None,
    skip_criteo_sample: bool = False,
) -> dict[str, Any]:
    """Execute Phase 6 benchmarks (Criteo Uplift + ZOZOTOWN OBD) and save metrics."""
    cfg = config if config is not None else load_config()
    seed = int(cfg["seed"])
    max_ram_gb = float(cfg["profiling"]["max_ram_gb"])
    set_global_seed(seed)

    tracker = PeakMemoryTracker(max_ram_gb=max_ram_gb)
    with tracker:
        criteo_summary = run_criteo_benchmark(cfg, skip_sample=skip_criteo_sample)
        obd_summary = run_obd_benchmark(cfg)
    tracker.assert_within_limit()

    report: dict[str, Any] = {
        "phase": 6,
        "seed": seed,
        "criteo": criteo_summary,
        "obd": obd_summary,
        "profiling": tracker.summary_dict(),
    }
    metrics_path = resolve_path("reports/metrics_phase_6.json")
    save_json(report, metrics_path, allow_nan=False)
    report["metrics_path"] = _to_repo_relative_posix(metrics_path)
    return report


if __name__ == "__main__":
    summary = run_phase_6()
    print(f"Saved Phase 6 metrics to {summary['metrics_path']}")
    print(
        "Criteo best Qini model:",
        summary["criteo"]["best_by_qini"],
        "| Best Conv AUC model:",
        summary["criteo"]["best_by_conversion_auc"],
    )
    print(
        "OBD max |scratch - obp|:",
        f"{summary['obd']['max_obp_abs_diff']:.3e}",
        "| all_parity_passed:",
        summary["obd"]["all_parity_passed"],
    )
    print("Profiling:", summary["profiling"])
