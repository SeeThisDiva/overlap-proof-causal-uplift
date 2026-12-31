"""End-to-end reproducibility runner for causal-uplift-ope (Phases 1-7)."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.causal.config import load_config, resolve_path
from src.causal.utils import PeakMemoryTracker, load_json, save_json, set_global_seed

PHASE_REGISTRY: dict[int, tuple[str, str, str, str]] = {
    1: ("src.causal.dgp", "run_phase_1", "Synthetic DGP", "reports/metrics_phase_1.json"),
    2: ("src.causal.uplift", "run_phase_2", "Uplift Meta-Learners", "reports/metrics_phase_2.json"),
    3: ("src.causal.metrics", "run_phase_3", "Qini/AUUC Evaluation", "reports/metrics_phase_3.json"),
    4: ("src.causal.ope", "run_phase_4", "OPE Estimators & OBP", "reports/metrics_phase_4.json"),
    5: ("src.causal.stress_test", "run_phase_5", "Overlap Stress Test", "reports/metrics_phase_5.json"),
    6: ("src.causal.benchmarks", "run_phase_6", "Real-World Benchmarks", "reports/metrics_phase_6.json"),
    7: ("src.causal.budget_sim", "run_phase_7", "$100K Budget Sim", "reports/metrics_phase_7.json"),
}

DEFAULT_PHASES = "1,2,3,4,5,6,7"
SUMMARY_PATH = "reports/summary_all.json"


def parse_phases(phases_str: str) -> list[int]:
    """Parse a comma-separated phase string like '1,2,3' into ordered unique ints."""
    raw_tokens = [tok.strip() for tok in phases_str.split(",") if tok.strip()]
    if not raw_tokens:
        raise ValueError(f"No phases specified in --phases={phases_str!r}")

    parsed: list[int] = []
    for token in raw_tokens:
        try:
            phase_num = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid phase identifier {token!r}; expected integers 1-7") from exc
        if phase_num not in PHASE_REGISTRY:
            raise ValueError(
                f"Unknown phase {phase_num}; valid phases are {sorted(PHASE_REGISTRY)}"
            )
        if phase_num not in parsed:
            parsed.append(phase_num)
    return parsed


def assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    """Recursively verify that a nested metrics structure contains no NaN or Inf values."""
    if obj is None or isinstance(obj, (bool, np.bool_, str, bytes, Path)):
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        assert_no_nan_or_inf(dataclasses.asdict(obj), path=path)
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert_no_nan_or_inf(value, path=f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_nan_or_inf(item, path=f"{path}[{idx}]")
        return
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "f" and not np.all(np.isfinite(obj)):
            bad_count = int(np.sum(~np.isfinite(obj)))
            raise ValueError(f"Non-finite ndarray ({bad_count} NaN/Inf entries) at {path}")
        if obj.dtype == object:
            for idx, item in enumerate(obj.tolist()):
                assert_no_nan_or_inf(item, path=f"{path}[{idx}]")
        return
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float value ({val!r}) detected at {path}")
        return
    if isinstance(obj, (int, np.integer)):
        return


def _format_summary_table(
    phase_records: list[dict[str, Any]],
    overall_memory: dict[str, float],
    seed: int,
    max_ram_gb: float,
) -> str:
    """Render a crisp per-phase runtime and peak RSS table for stdout."""
    lines = [
        f"=== causal-uplift-ope Pipeline Summary (seed={seed}, max_ram={max_ram_gb:.2f} GB) ===",
        (
            f"{'Phase':<5} | {'Name':<23} | {'Elapsed (s)':>11} | "
            f"{'Start (MB)':>10} | {'Peak (MB)':>9} | {'Peak (GB)':>9} | {'Status':<6}"
        ),
        f"{'-' * 5}-+-{'-' * 23}-+-{'-' * 11}-+-{'-' * 10}-+-{'-' * 9}-+-{'-' * 9}-+-{'-' * 6}",
    ]
    for rec in phase_records:
        mem = rec["memory"]
        lines.append(
            f"{rec['phase']:<5} | {rec['name']:<23} | {mem['elapsed_s']:>11.2f} | "
            f"{mem['start_rss_mb']:>10.1f} | {mem['peak_rss_mb']:>9.1f} | "
            f"{mem['peak_rss_gb']:>9.4f} | {rec['status']:<6}"
        )
    lines.append(f"{'-' * 5}-+-{'-' * 23}-+-{'-' * 11}-+-{'-' * 10}-+-{'-' * 9}-+-{'-' * 9}-+-{'-' * 6}")
    lines.append(
        f"{'ALL':<5} | {'Total Pipeline':<23} | {overall_memory['elapsed_s']:>11.2f} | "
        f"{overall_memory['start_rss_mb']:>10.1f} | {overall_memory['peak_rss_mb']:>9.1f} | "
        f"{overall_memory['peak_rss_gb']:>9.4f} | {'OK':<6}"
    )
    return "\n".join(lines)


def _load_or_validate_phase_metrics(
    phase_num: int,
    result: Any,
    report_path: Path,
) -> dict[str, Any]:
    """Extract and recursively validate finite metrics returned or written by a phase."""
    if isinstance(result, dict):
        metrics: dict[str, Any] = result
    elif report_path.exists():
        metrics = load_json(report_path)
    else:
        raise ValueError(
            f"Phase {phase_num} returned {type(result).__name__} and report file not found: {report_path}"
        )
    assert_no_nan_or_inf(metrics, path=f"phase_{phase_num}")
    return metrics


def run_pipeline(
    config_path: str | Path = "configs/config.yaml",
    phases: list[int] | None = None,
    skip_criteo_sample: bool = False,
) -> dict[str, Any]:
    """Execute requested pipeline phases sequentially with memory & finiteness checks."""
    config = load_config(config_path)
    seed = int(config["seed"])
    max_ram_gb = float(config["profiling"]["max_ram_gb"])
    selected_phases = list(range(1, 8)) if phases is None else phases

    set_global_seed(seed)

    phase_records: list[dict[str, Any]] = []
    phase_metrics_map: dict[str, dict[str, Any]] = {}

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as overall_tracker:
        for phase_num in selected_phases:
            module_name, func_name, label, report_rel = PHASE_REGISTRY[phase_num]
            report_path = resolve_path(report_rel)

            print(f"\n>>> [Phase {phase_num}] {label} ({module_name}.{func_name}) ...")
            set_global_seed(seed)

            module = importlib.import_module(module_name)
            runner = getattr(module, func_name)

            with PeakMemoryTracker(max_ram_gb=max_ram_gb) as phase_tracker:
                if phase_num == 6:
                    result = runner(config, skip_criteo_sample=skip_criteo_sample)
                else:
                    result = runner(config)

            phase_tracker.assert_within_limit()
            metrics = _load_or_validate_phase_metrics(phase_num, result, report_path)
            mem_summary = phase_tracker.summary_dict()

            phase_metrics_map[str(phase_num)] = metrics
            phase_records.append(
                {
                    "phase": phase_num,
                    "name": label,
                    "module": module_name,
                    "function": func_name,
                    "report_path": report_rel,
                    "status": "OK",
                    "memory": mem_summary,
                }
            )
            print(
                f"<<< [Phase {phase_num}] OK | "
                f"elapsed={mem_summary['elapsed_s']:.2f}s | "
                f"peak_rss={mem_summary['peak_rss_mb']:.1f} MB ({mem_summary['peak_rss_gb']:.4f} GB)"
            )

    overall_tracker.assert_within_limit()
    overall_memory = overall_tracker.summary_dict()

    summary: dict[str, Any] = {
        "seed": seed,
        "config_path": str(config_path),
        "skip_criteo_sample": bool(skip_criteo_sample),
        "phases_run": selected_phases,
        "max_ram_gb": max_ram_gb,
        "peak_rss_gb": overall_memory["peak_rss_gb"],
        "peak_rss_mb": overall_memory["peak_rss_mb"],
        "total_elapsed_s": overall_memory["elapsed_s"],
        "overall_memory": overall_memory,
        "phases": phase_records,
        "metrics_by_phase": phase_metrics_map,
    }

    assert_no_nan_or_inf(summary, path="summary_all")
    out_path = resolve_path(SUMMARY_PATH)
    save_json(summary, out_path, allow_nan=False)

    print("\n" + _format_summary_table(phase_records, overall_memory, seed, max_ram_gb))
    print(f"\nSaved aggregated summary to: {out_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the reproducibility runner."""
    parser = argparse.ArgumentParser(
        description="Run causal-uplift-ope Phases 1-7 sequentially with RAM and NaN/Inf checks."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--skip-criteo-sample",
        action="store_true",
        help="Skip Criteo stratified resampling in Phase 6 (reuse existing parquet if present).",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default=DEFAULT_PHASES,
        help="Comma-separated list of phases to run (default: '1,2,3,4,5,6,7').",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    phases = parse_phases(args.phases)
    run_pipeline(
        config_path=args.config,
        phases=phases,
        skip_criteo_sample=args.skip_criteo_sample,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
