"""Configuration loading and path resolution for causal-uplift-ope."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS: tuple[str, ...] = (
    "seed",
    "datasets",
    "synthetic_dgp",
    "uplift",
    "ope",
    "campaign_budget_usd",
    "profiling",
)


def _validate_finite_real(val: Any, name: str, strict_pos: bool = False) -> float:
    """Validate that val is a finite real number (rejects bool, non-numeric, NaN, Inf)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    if not strict_pos and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val!r}")
    return fval


def resolve_project_root() -> Path:
    """Return the repository root containing configs/config.yaml."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs" / "config.yaml").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "configs" / "config.yaml").exists():
        return cwd
    return candidate


def resolve_path(rel_or_abs: str | Path, base: Path | None = None) -> Path:
    """Resolve a path relative to the project root (or provided base)."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    root = base if base is not None else resolve_project_root()
    return (root / p).resolve()


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load and validate the YAML project configuration."""
    cfg_path = resolve_path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration root must be a mapping, got {type(cfg).__name__}")

    missing = [sec for sec in REQUIRED_SECTIONS if sec not in cfg]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ValueError(f"config.seed must be an int, got {cfg['seed']!r}")

    _validate_finite_real(
        cfg["profiling"].get("max_ram_gb"),
        "config.profiling.max_ram_gb",
        strict_pos=True,
    )

    budget_cfg = cfg["campaign_budget_usd"]
    _validate_finite_real(
        budget_cfg.get("coupon_cost_usd"),
        "config.campaign_budget_usd.coupon_cost_usd",
        strict_pos=True,
    )
    _validate_finite_real(
        budget_cfg.get("total_budget_usd"),
        "config.campaign_budget_usd.total_budget_usd",
        strict_pos=False,
    )
    _validate_finite_real(
        budget_cfg.get("incremental_margin_usd"),
        "config.campaign_budget_usd.incremental_margin_usd",
        strict_pos=False,
    )

    return cfg
