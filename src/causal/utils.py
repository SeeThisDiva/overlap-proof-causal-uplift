"""Shared utilities: seeding, peak RAM tracking, validation, USD formatting, JSON IO."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil


def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PYTHONHASHSEED for reproducibility."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


class PeakMemoryTracker:
    """Context manager tracking process RSS peak via a background daemon sampler."""

    def __init__(self, max_ram_gb: float = 6.0, poll_interval_s: float = 0.05) -> None:
        if (
            isinstance(max_ram_gb, (bool, np.bool_))
            or not isinstance(max_ram_gb, (int, float, np.integer, np.floating))
            or not math.isfinite(float(max_ram_gb))
            or float(max_ram_gb) <= 0.0
        ):
            raise ValueError(f"max_ram_gb must be a finite number > 0, got {max_ram_gb!r}")
        if (
            isinstance(poll_interval_s, (bool, np.bool_))
            or not isinstance(poll_interval_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(poll_interval_s))
            or float(poll_interval_s) <= 0.0
        ):
            raise ValueError(f"poll_interval_s must be a finite number > 0, got {poll_interval_s!r}")
        self.max_ram_gb = float(max_ram_gb)
        self.poll_interval_s = float(poll_interval_s)
        self._proc = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.start_rss_mb: float = 0.0
        self.peak_rss_mb: float = 0.0
        self.end_rss_mb: float = 0.0
        self.elapsed_s: float = 0.0
        self._t0: float = 0.0

    def _current_rss_mb(self) -> float:
        return self._proc.memory_info().rss / (1024.0 * 1024.0)

    def _poll(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                rss = self._current_rss_mb()
                if rss > self.peak_rss_mb:
                    self.peak_rss_mb = rss
            except psutil.Error:
                break

    def __enter__(self) -> PeakMemoryTracker:
        self._stop_event.clear()
        self._t0 = time.perf_counter()
        rss = self._current_rss_mb()
        self.start_rss_mb = rss
        self.peak_rss_mb = rss
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        rss = self._current_rss_mb()
        self.end_rss_mb = rss
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss
        self.elapsed_s = time.perf_counter() - self._t0

    @property
    def peak_rss_gb(self) -> float:
        return self.peak_rss_mb / 1024.0

    def assert_within_limit(self) -> None:
        if self.peak_rss_gb > self.max_ram_gb:
            raise MemoryError(
                f"Peak RSS {self.peak_rss_gb:.3f} GB ({self.peak_rss_mb:.1f} MB) "
                f"exceeded limit of {self.max_ram_gb:.2f} GB"
            )

    def summary_dict(self) -> dict[str, float]:
        return {
            "elapsed_s": round(self.elapsed_s, 4),
            "start_rss_mb": round(self.start_rss_mb, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "end_rss_mb": round(self.end_rss_mb, 2),
            "peak_rss_gb": round(self.peak_rss_gb, 4),
            "max_ram_gb": self.max_ram_gb,
        }


def validate_1d_finite(arr: Any, name: str, allow_empty: bool = False) -> np.ndarray:
    """Validate that input is a 1D numeric array of finite values; return float64 copy."""
    if arr is None:
        raise ValueError(f"{name} must not be None")
    out = np.asarray(arr)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}")
    if out.dtype.kind == "b":
        raise ValueError(f"{name} must be numeric (not bool), got dtype {out.dtype}")
    if out.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be numeric, got dtype {out.dtype}")
    out = out.astype(np.float64, copy=False)
    if not allow_empty and out.size == 0:
        raise ValueError(f"{name} must not be empty")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def validate_2d_finite(arr: Any, name: str) -> np.ndarray:
    """Validate that input is a non-empty 2D numeric array of finite values; return float64."""
    if arr is None:
        raise ValueError(f"{name} must not be None")
    out = np.asarray(arr)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {out.shape}")
    if out.dtype.kind == "b":
        raise ValueError(f"{name} must be numeric (not bool), got dtype {out.dtype}")
    if out.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be numeric, got dtype {out.dtype}")
    out = out.astype(np.float64, copy=False)
    if out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def validate_binary_1d(arr: Any, name: str) -> np.ndarray:
    """Validate that input is a non-empty 1D array strictly in {0, 1}; return int64."""
    vals = validate_1d_finite(arr, name, allow_empty=False)
    is_valid = (vals == 0.0) | (vals == 1.0)
    if not np.all(is_valid):
        bad = np.unique(vals[~is_valid])[:5]
        raise ValueError(f"{name} must contain only binary values {{0, 1}}, found {bad}")
    return vals.astype(np.int64)


def validate_prob_1d(arr: Any, name: str, strict_open: bool = False) -> np.ndarray:
    """Validate that input is a non-empty 1D finite probability array in [0, 1] or (0, 1)."""
    vals = validate_1d_finite(arr, name, allow_empty=False)
    if strict_open:
        if np.any(vals <= 0.0) or np.any(vals >= 1.0):
            raise ValueError(
                f"{name} must be strictly in (0, 1); got min={vals.min():.6g}, max={vals.max():.6g}"
            )
    else:
        if np.any(vals < 0.0) or np.any(vals > 1.0):
            raise ValueError(
                f"{name} must be in [0, 1]; got min={vals.min():.6g}, max={vals.max():.6g}"
            )
    return vals


def format_usd(amount: float, signed: bool = False, decimals: int = 0) -> str:
    """Format USD with standard 3-digit comma grouping, always placing sign BEFORE '$'.

    Example: format_usd(-125000) -> '-$125,000' (never '$-125,000').
    """
    if isinstance(amount, (bool, np.bool_)) or not isinstance(
        amount, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"amount must be a finite numeric value, got {amount!r}")
    val = float(amount)
    if not math.isfinite(val):
        raise ValueError(f"amount must be finite, got {amount!r}")
    if isinstance(decimals, (bool, np.bool_)) or not isinstance(decimals, (int, np.integer)):
        raise ValueError(f"decimals must be an integer >= 0, got {decimals!r}")
    decimals_int = int(decimals)
    if decimals_int < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals!r}")

    rounded = round(val, decimals_int)
    if rounded == 0.0:
        rounded = 0.0  # eliminate -0.0

    abs_val = abs(rounded)
    if decimals_int == 0:
        formatted_num = f"{int(round(abs_val)):,}"
    else:
        formatted_num = f"{abs_val:,.{decimals_int}f}"

    if rounded < 0:
        return f"-${formatted_num}"
    if signed and rounded > 0:
        return f"+${formatted_num}"
    return f"${formatted_num}"


def format_usd_compact(amount: float, signed: bool = False, decimals: int = 1) -> str:
    """Format USD compactly ($1.2M, $125.0K, $500), placing sign strictly BEFORE '$'."""
    if isinstance(amount, (bool, np.bool_)) or not isinstance(
        amount, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"amount must be a finite numeric value, got {amount!r}")
    val = float(amount)
    if not math.isfinite(val):
        raise ValueError(f"amount must be finite, got {amount!r}")
    if isinstance(decimals, (bool, np.bool_)) or not isinstance(decimals, (int, np.integer)):
        raise ValueError(f"decimals must be an integer >= 0, got {decimals!r}")
    decimals_int = int(decimals)
    if decimals_int < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals!r}")

    abs_val = abs(val)
    if abs_val >= 1_000_000.0:
        scaled = round(val / 1_000_000.0, decimals_int)
        if scaled == 0.0:
            return "$0"
        abs_str = f"{abs(scaled):.{decimals_int}f}M"
        sign_val = scaled
    elif abs_val >= 1_000.0:
        scaled = round(val / 1_000.0, decimals_int)
        if scaled == 0.0:
            return "$0"
        if abs(scaled) >= 1_000.0:
            scaled_m = round(val / 1_000_000.0, decimals_int)
            abs_str = f"{abs(scaled_m):.{decimals_int}f}M"
            sign_val = scaled_m
        else:
            abs_str = f"{abs(scaled):.{decimals_int}f}K"
            sign_val = scaled
    else:
        rounded = round(val, 0)
        if rounded == 0.0:
            return "$0"
        if abs(rounded) >= 1_000.0:
            scaled = round(rounded / 1_000.0, decimals_int)
            abs_str = f"{abs(scaled):.{decimals_int}f}K"
            sign_val = scaled
        else:
            abs_str = f"{int(abs(rounded)):,}"
            sign_val = rounded

    if sign_val < 0:
        return f"-${abs_str}"
    if signed and sign_val > 0:
        return f"+${abs_str}"
    return f"${abs_str}"


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy types, Paths, and dataclasses to JSON-safe Python values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(data: Any, path: str | Path, allow_nan: bool = False) -> Path:
    """Atomically write JSON with numpy conversion and optional NaN rejection."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _to_jsonable(data)
    payload = json.dumps(clean, indent=2, allow_nan=allow_nan)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(payload + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON file into a dict."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
