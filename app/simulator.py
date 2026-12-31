"""Interactive Streamlit simulator for causal uplift targeting and OPE diagnostics."""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.causal.budget_sim import (
    compute_budget_sweep_curve,
    simulate_campaign_policy,
)
from src.causal.config import load_config, resolve_path
from src.causal.utils import format_usd, format_usd_compact, load_json

# ---------------------------------------------------------------------------
# Design tokens (calm neutral lab-notebook palette, single quantitative accent)
# ---------------------------------------------------------------------------

BG_PAGE = "#FAFAF9"
BG_SIDEBAR = "#F4F4F2"
BG_CARD = "#FFFFFF"
BORDER_HAIRLINE = "rgba(15, 23, 42, 0.08)"
BORDER_STRONG = "rgba(15, 23, 42, 0.14)"
INK_PRIMARY = "#0F172A"
INK_SECONDARY = "#475569"
INK_MUTED = "#64748B"
ACCENT = "#0F766E"
ACCENT_SOFT = "rgba(15, 118, 110, 0.08)"
POSITIVE = "#15803D"
NEGATIVE = "#B91C1C"
NEUTRAL_MID = "#94A3B8"
NEUTRAL_DARK = "#334155"

PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
}

DATASET_OPTIONS: tuple[str, ...] = (
    "Counterfactual ground truth",
    "Criteo uplift held-out",
)
LEARNER_OPTIONS: tuple[str, ...] = (
    "DR-Learner",
    "X-Learner",
    "T-Learner",
    "S-Learner",
)
LEARNER_COL_MAP: dict[str, str] = {
    "S-Learner": "score_s_learner",
    "T-Learner": "score_t_learner",
    "X-Learner": "score_x_learner",
    "DR-Learner": "score_dr_learner",
}
DEFAULT_OPE_SNAPSHOTS: tuple[int, ...] = (5, 10, 20, 50)

st.set_page_config(
    page_title="Causal Uplift and OPE Suite",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------


def _inject_css() -> None:
    """Inject calm lab-notebook CSS with full-width container and tabular numerals."""
    st.markdown(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

          :root {{
            --bg-page: {BG_PAGE};
            --bg-sidebar: {BG_SIDEBAR};
            --bg-card: {BG_CARD};
            --border-hairline: {BORDER_HAIRLINE};
            --border-strong: {BORDER_STRONG};
            --ink-primary: {INK_PRIMARY};
            --ink-secondary: {INK_SECONDARY};
            --ink-muted: {INK_MUTED};
            --accent: {ACCENT};
            --positive: {POSITIVE};
            --negative: {NEGATIVE};
          }}

          html, body, [class*="css"] {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            color: var(--ink-primary);
            font-variant-numeric: tabular-nums;
          }}

          .stApp {{
            background-color: var(--bg-page);
          }}

          header[data-testid="stHeader"] {{
            background-color: var(--bg-page);
            border-bottom: 1px solid rgba(15, 23, 42, 0.06);
          }}

          .block-container,
          [data-testid="stMainBlockContainer"] {{
            max-width: 100% !important;
            padding: 2rem 2.25rem 3rem !important;
          }}

          section[data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-hairline);
          }}

          section[data-testid="stSidebar"] .block-container {{
            padding: 1.5rem 1.25rem 2rem !important;
          }}

          .app-header {{
            margin: 0 0 20px 0;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--border-hairline);
          }}

          .app-title {{
            font-size: 28px;
            font-weight: 500;
            line-height: 1.2;
            letter-spacing: -0.02em;
            color: var(--ink-primary);
            margin: 0 0 8px 0;
          }}

          .app-subtitle {{
            font-size: 14px;
            font-weight: 400;
            line-height: 1.45;
            color: var(--ink-secondary);
            margin: 0;
          }}

          .section-heading {{
            font-size: 15px;
            font-weight: 500;
            line-height: 1.35;
            color: var(--ink-primary);
            margin: 20px 0 4px 0;
          }}

          .section-caption {{
            font-size: 13px;
            font-weight: 400;
            line-height: 1.45;
            color: var(--ink-muted);
            margin: 0 0 12px 0;
          }}

          .sidebar-heading {{
            font-size: 13px;
            font-weight: 500;
            color: var(--ink-primary);
            margin: 0 0 12px 0;
          }}

          .sidebar-readout {{
            font-family: "IBM Plex Mono", ui-monospace, monospace;
            font-size: 12px;
            color: var(--ink-secondary);
            margin: -8px 0 12px 0;
            font-variant-numeric: tabular-nums;
          }}

          .sidebar-meta {{
            margin-top: 20px;
            padding-top: 12px;
            border-top: 1px solid var(--border-hairline);
          }}

          .sidebar-meta-title {{
            font-size: 12px;
            font-weight: 500;
            color: var(--ink-secondary);
            margin: 0 0 8px 0;
          }}

          .sidebar-meta-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 4px 0;
            font-size: 12px;
            line-height: 1.4;
          }}

          .sidebar-meta-key {{
            color: var(--ink-muted);
          }}

          .sidebar-meta-val {{
            color: var(--ink-primary);
            font-family: "IBM Plex Mono", ui-monospace, monospace;
            font-variant-numeric: tabular-nums;
          }}

          [data-testid="stMetric"] {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
          }}

          [data-testid="stMetricLabel"] p,
          [data-testid="stMetricLabel"] label {{
            font-size: 13px !important;
            font-weight: 500 !important;
            color: var(--ink-secondary) !important;
            line-height: 1.35 !important;
          }}

          [data-testid="stMetricValue"] {{
            font-size: 28px !important;
            font-weight: 500 !important;
            line-height: 1.15 !important;
            color: var(--ink-primary) !important;
            font-variant-numeric: tabular-nums !important;
          }}

          [data-testid="stMetricDelta"] {{
            font-size: 12px !important;
            font-weight: 500 !important;
            font-variant-numeric: tabular-nums !important;
            margin-top: 8px !important;
          }}

          [data-testid="stPlotlyChart"] {{
            background-color: var(--bg-page);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 12px 12px 4px 12px;
          }}

          [data-testid="stDataFrame"] {{
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            overflow: hidden;
            background-color: var(--bg-card);
            font-variant-numeric: tabular-nums;
          }}

          .note-card {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 12px 16px;
            font-size: 13px;
            line-height: 1.5;
            color: var(--ink-secondary);
            margin: 12px 0 16px 0;
            font-variant-numeric: tabular-nums;
          }}

          .note-card strong {{
            color: var(--ink-primary);
            font-weight: 500;
          }}

          .status-strip {{
            display: inline-block;
            background-color: var(--bg-card);
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            padding: 8px 12px;
            font-family: "IBM Plex Mono", ui-monospace, monospace;
            font-size: 12px;
            color: var(--ink-secondary);
            margin: 0 0 12px 0;
            font-variant-numeric: tabular-nums;
          }}

          .status-strip-ok {{
            color: var(--positive);
          }}

          .status-strip-warn {{
            color: var(--negative);
          }}

          [data-baseweb="tab-list"] {{
            gap: 24px;
            border-bottom: 1px solid var(--border-hairline);
            background-color: transparent;
            margin-bottom: 16px;
          }}

          button[data-baseweb="tab"] {{
            padding: 8px 0 12px 0 !important;
            background-color: transparent !important;
            border-bottom: 2px solid transparent !important;
            color: var(--ink-muted) !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            border-radius: 0 !important;
          }}

          button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--ink-primary) !important;
            border-bottom-color: var(--accent) !important;
          }}

          button[data-baseweb="tab"]:focus-visible,
          .stButton > button:focus-visible,
          .stDownloadButton > button:focus-visible {{
            outline: 2px solid var(--accent) !important;
            outline-offset: 2px !important;
          }}

          .stButton > button,
          .stDownloadButton > button {{
            border-radius: 8px !important;
            border: 1px solid var(--border-strong) !important;
            background-color: var(--bg-card) !important;
            color: var(--ink-primary) !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            padding: 8px 16px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
            transition: border-color 140ms cubic-bezier(0.22, 1, 0.36, 1),
                        background-color 140ms cubic-bezier(0.22, 1, 0.36, 1) !important;
          }}

          .stButton > button:hover,
          .stDownloadButton > button:hover {{
            border-color: var(--accent) !important;
            background-color: {ACCENT_SOFT} !important;
            color: var(--ink-primary) !important;
          }}

          [data-baseweb="slider"] div[role="slider"] {{
            background-color: var(--accent) !important;
            border-color: var(--accent) !important;
          }}

          [data-baseweb="tag"] {{
            background-color: {ACCENT_SOFT} !important;
            color: var(--ink-primary) !important;
            border: 1px solid rgba(15, 118, 110, 0.22) !important;
            border-radius: 6px !important;
          }}

          input[type="checkbox"] {{
            accent-color: var(--accent);
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Artifact loading and caching
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_project_config() -> tuple[dict[str, Any] | None, str | None]:
    try:
        return load_config("configs/config.yaml"), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not load configs/config.yaml: {exc}"


@st.cache_data(show_spinner=False)
def _load_parquet(rel_path: str) -> tuple[pd.DataFrame | None, str | None]:
    path = resolve_path(rel_path)
    if not path.exists():
        return None, f"Required prediction artifact not found at {path}"
    try:
        return pd.read_parquet(path), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to read parquet artifact {path}: {exc}"


@st.cache_data(show_spinner=False)
def _load_json_report(rel_path: str) -> tuple[dict[str, Any] | None, str | None]:
    path = resolve_path(rel_path)
    if not path.exists():
        return None, f"Report artifact not found at {path}"
    try:
        data = load_json(path)
        if not isinstance(data, dict):
            return None, f"Expected JSON object in {path}, got {type(data).__name__}"
        return data, None
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to read JSON report {path}: {exc}"


# ---------------------------------------------------------------------------
# Defensive numeric & dictionary helpers
# ---------------------------------------------------------------------------


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _pick_float(mapping: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in mapping:
            parsed = _as_float(mapping[key])
            if parsed is not None:
                return parsed
    return None


def _extract_ci(mapping: dict[str, Any], base_keys: tuple[str, ...]) -> tuple[float | None, float | None]:
    for base in base_keys:
        low = _pick_float(mapping, (f"{base}_ci_low", f"{base}_ci_lower", f"{base}_low", f"{base}_lower"))
        high = _pick_float(mapping, (f"{base}_ci_high", f"{base}_ci_upper", f"{base}_high", f"{base}_upper"))
        if low is not None and high is not None:
            return low, high

        ci_obj = mapping.get(f"{base}_ci")
        if isinstance(ci_obj, dict):
            low = _pick_float(ci_obj, ("low", "lower", "ci_low", "ci_lower", "p025", "min"))
            high = _pick_float(ci_obj, ("high", "upper", "ci_high", "ci_upper", "p975", "max"))
            if low is not None and high is not None:
                return low, high
        elif isinstance(ci_obj, (list, tuple)) and len(ci_obj) == 2:
            low, high = _as_float(ci_obj[0]), _as_float(ci_obj[1])
            if low is not None and high is not None:
                return low, high

    nested = mapping.get("ci")
    if isinstance(nested, dict):
        for base in base_keys:
            if base in nested:
                entry = nested[base]
                if isinstance(entry, dict):
                    low = _pick_float(entry, ("low", "lower", "ci_low", "ci_lower"))
                    high = _pick_float(entry, ("high", "upper", "ci_high", "ci_upper"))
                    if low is not None and high is not None:
                        return low, high
                elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                    low, high = _as_float(entry[0]), _as_float(entry[1])
                    if low is not None and high is not None:
                        return low, high
    return None, None


def _extract_sweep_array(
    entry: dict[str, Any],
    candidate_keys: tuple[str, ...],
    expected_len: int,
) -> np.ndarray | None:
    for key in candidate_keys:
        if key in entry and entry[key] is not None:
            arr = np.asarray(entry[key], dtype=np.float64)
            if arr.ndim == 1 and arr.size == expected_len:
                return arr
    return None


def _parse_policy_result(res: dict[str, Any], is_synthetic: bool) -> dict[str, Any]:
    n_targeted = int(round(_pick_float(res, ("n_targeted", "targeted_users", "n_users_targeted")) or 0.0))
    spend_usd = _pick_float(res, ("spend_usd", "total_spend_usd", "budget_spent_usd", "cost_usd")) or 0.0
    inc_conv = _pick_float(
        res,
        ("inc_conv", "incremental_conversions", "inc_conversions", "expected_inc_conv", "inc_conv_emp"),
    )
    if inc_conv is None:
        inc_conv = 0.0
    net_profit_usd = _pick_float(
        res,
        ("net_profit_usd", "net_incremental_profit_usd", "incremental_profit_usd", "profit_usd"),
    )
    if net_profit_usd is None:
        net_profit_usd = 0.0
    roi_pct = _pick_float(res, ("roi_pct", "incremental_roi_pct", "roi"))
    if roi_pct is None:
        roi_pct = (100.0 * net_profit_usd / spend_usd) if spend_usd > 0.0 else 0.0

    waste_keys = (
        ("wasted_spend_sure_things_usd", "wasted_sure_things_usd", "wasted_sure_things_emp_usd", "wasted_spend_usd")
        if is_synthetic
        else ("wasted_sure_things_emp_usd", "wasted_spend_sure_things_usd", "wasted_sure_things_usd", "wasted_spend_usd")
    )
    wasted_usd = _pick_float(res, waste_keys)
    if wasted_usd is None:
        wasted_usd = 0.0

    ci_low, ci_high = _extract_ci(res, ("inc_conv", "incremental_conversions", "inc_conv_emp"))
    return {
        "n_targeted": n_targeted,
        "spend_usd": spend_usd,
        "inc_conv": inc_conv,
        "inc_conv_ci_low": ci_low,
        "inc_conv_ci_high": ci_high,
        "net_profit_usd": net_profit_usd,
        "roi_pct": roi_pct,
        "wasted_usd": wasted_usd,
    }


def _fmt_number(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_with_ci(
    val: float | None,
    ci_low: float | None,
    ci_high: float | None,
    decimals: int = 4,
    suffix: str = "",
) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    base = f"{val:.{decimals}f}{suffix}"
    if ci_low is not None and ci_high is not None and math.isfinite(ci_low) and math.isfinite(ci_high):
        return f"{base} [{ci_low:.{decimals}f}, {ci_high:.{decimals}f}]"
    return base


def _nice_usd_ticks(y_min: float, y_max: float, n_ticks: int = 6) -> tuple[list[float], list[str]]:
    """Build evenly spaced compact USD ticks with sign strictly before '$'."""
    if not math.isfinite(y_min) or not math.isfinite(y_max):
        return [0.0], [format_usd_compact(0.0)]
    if y_min == y_max:
        pad = max(10_000.0, abs(y_min) * 0.2)
        y_min -= pad
        y_max += pad
    raw_step = (y_max - y_min) / max(n_ticks - 1, 1)
    if raw_step <= 0:
        return [0.0], [format_usd_compact(0.0)]
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    lo = math.floor(y_min / step) * step
    hi = math.ceil(y_max / step) * step
    vals: list[float] = []
    cur = lo
    guard = 0
    while cur <= hi + step * 1e-6 and guard < 20:
        vals.append(0.0 if abs(cur) < step * 1e-9 else cur)
        cur += step
        guard += 1
    decimals = 0 if step >= 1_000.0 and abs(step % 1_000.0) < 1e-6 else 1
    if step < 500.0:
        decimals = 0
    labels = [format_usd_compact(v, decimals=decimals) for v in vals]
    return vals, labels


def _normalize_estimator_name(raw_name: str, clip_val: float | None = None) -> str:
    clean = str(raw_name).strip()
    lower = clean.lower().replace(" ", "_").replace("-", "_")
    if lower in ("ips", "ipw", "raw_ips"):
        return "IPS"
    if lower in ("snips", "snipw", "self_normalized_ips"):
        return "SNIPS"
    if lower in ("dm", "direct_method"):
        return "DM"
    if lower in ("dr", "doubly_robust"):
        return "DR"
    if lower in ("sndr", "self_normalized_dr", "self_normalized_doubly_robust"):
        return "SNDR"

    if "clipped" in lower or "clip" in lower:
        prefix = "Clipped-DR" if "dr" in lower else "Clipped-IPS"
        if clip_val is not None and math.isfinite(clip_val):
            tag = str(int(clip_val)) if float(clip_val).is_integer() else f"{clip_val:g}"
            return f"{prefix} ({tag})"
        # Extract trailing number if present in string
        digits = "".join(ch if (ch.isdigit() or ch == ".") else " " for ch in clean).split()
        if digits:
            num = _as_float(digits[-1])
            if num is not None:
                tag = str(int(num)) if float(num).is_integer() else f"{num:g}"
                return f"{prefix} ({tag})"
        return prefix
    return clean


def _extract_clip_threshold_from_label(label: str) -> int | None:
    if "Clipped-" not in label or "(" not in label or ")" not in label:
        return None
    inner = label.split("(", 1)[1].split(")", 1)[0].strip()
    parsed = _as_float(inner)
    if parsed is None:
        return None
    return int(round(parsed)) if abs(parsed - round(parsed)) < 1e-6 else None


def _normalize_learner_name(raw: str) -> str:
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "random": "Random",
        "score_random": "Random",
        "conversion": "Conversion propensity",
        "conversion_propensity": "Conversion propensity",
        "propensity": "Conversion propensity",
        "score_conversion": "Conversion propensity",
        "s_learner": "S-Learner",
        "s": "S-Learner",
        "score_s_learner": "S-Learner",
        "t_learner": "T-Learner",
        "t": "T-Learner",
        "score_t_learner": "T-Learner",
        "x_learner": "X-Learner",
        "x": "X-Learner",
        "score_x_learner": "X-Learner",
        "dr_learner": "DR-Learner",
        "dr": "DR-Learner",
        "score_dr_learner": "DR-Learner",
        "oracle": "Oracle",
        "score_oracle": "Oracle",
    }
    return mapping.get(key, str(raw).strip())


# ---------------------------------------------------------------------------
# Cached campaign simulation
# ---------------------------------------------------------------------------


def _extract_dataset_arrays(
    df: pd.DataFrame,
    is_synthetic: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray | None, np.ndarray | None, str | None]:
    t_col = "t" if "t" in df.columns else ("treatment" if "treatment" in df.columns else None)
    y_col = "y" if "y" in df.columns else ("conversion" if "conversion" in df.columns else None)
    if t_col is None or y_col is None:
        return (
            np.empty(0),
            np.empty(0),
            {},
            None,
            None,
            f"Dataset is missing required treatment/outcome columns (found: {', '.join(df.columns)})",
        )

    t = df[t_col].to_numpy(dtype=np.float64)
    y = df[y_col].to_numpy(dtype=np.float64)
    strategies: dict[str, np.ndarray] = {}

    ordered_cols: list[tuple[str, str]] = [
        ("Random", "score_random"),
        ("Conversion propensity", "score_conversion"),
        ("S-Learner", "score_s_learner"),
        ("T-Learner", "score_t_learner"),
        ("X-Learner", "score_x_learner"),
        ("DR-Learner", "score_dr_learner"),
    ]
    if is_synthetic and "score_oracle" in df.columns:
        ordered_cols.append(("Oracle", "score_oracle"))

    for label, col in ordered_cols:
        if col in df.columns:
            strategies[label] = df[col].to_numpy(dtype=np.float64)

    if "Conversion propensity" not in strategies:
        return np.empty(0), np.empty(0), {}, None, None, "Dataset is missing score_conversion baseline column"

    mu0_true = df["mu0"].to_numpy(dtype=np.float64) if (is_synthetic and "mu0" in df.columns) else None
    tau_true = df["tau"].to_numpy(dtype=np.float64) if (is_synthetic and "tau" in df.columns) else None
    return t, y, strategies, mu0_true, tau_true, None


@st.cache_data(show_spinner=False)
def _run_campaign_simulations(
    dataset_name: str,
    rel_path: str,
    is_synthetic: bool,
    total_budget_usd: int,
    coupon_cost_usd: float,
    incremental_margin_usd: int,
    stop_at_breakeven: bool,
    target_learner: str,
    n_bootstrap: int,
    alpha: float,
    seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], np.ndarray, str | None]:
    df, err = _load_parquet(rel_path)
    if err is not None or df is None:
        return {}, {}, np.empty(0), err

    t, y, strategies, mu0_true, tau_true, col_err = _extract_dataset_arrays(df, is_synthetic=is_synthetic)
    if col_err is not None:
        return {}, {}, np.empty(0), col_err

    # Point policy simulations for every strategy
    policy_results: dict[str, dict[str, Any]] = {}
    for label, scores in strategies.items():
        raw_res = simulate_campaign_policy(
            scores=scores,
            y=y,
            t=t,
            total_budget_usd=float(total_budget_usd),
            coupon_cost_usd=float(coupon_cost_usd),
            incremental_margin_usd=float(incremental_margin_usd),
            stop_at_breakeven=bool(stop_at_breakeven),
            mu0_true=mu0_true,
            tau_true=tau_true,
            n_bootstrap=int(n_bootstrap),
            alpha=float(alpha),
            seed=int(seed),
        )
        policy_results[label] = _parse_policy_result(raw_res, is_synthetic=is_synthetic)

    # Dynamic budget sweep grid covering $10K to max($300K, 1.25 * current budget)
    max_budget = max(300_000, int(round((total_budget_usd * 1.25) / 5_000.0) * 5_000))
    sweep_grid = np.linspace(10_000.0, float(max_budget), 24)
    budgets_usd = np.unique(np.sort(np.append(sweep_grid, float(total_budget_usd))))

    sweep_strategies: dict[str, np.ndarray] = {}
    for key in ("Random", "Conversion propensity", target_learner, "Oracle"):
        if key in strategies and key not in sweep_strategies:
            sweep_strategies[key] = strategies[key]

    sweep_out = compute_budget_sweep_curve(
        strategies_scores=sweep_strategies,
        y=y,
        t=t,
        budgets_usd=budgets_usd,
        coupon_cost_usd=float(coupon_cost_usd),
        incremental_margin_usd=float(incremental_margin_usd),
        mu0_true=mu0_true,
        tau_true=tau_true,
        stop_at_breakeven=bool(stop_at_breakeven),
    )
    return policy_results, sweep_out, budgets_usd, None


# ---------------------------------------------------------------------------
# Phase 5 & Phase 6 defensive parsers
# ---------------------------------------------------------------------------


def _parse_phase_5_records(data: dict[str, Any]) -> tuple[pd.DataFrame, float | None, str]:
    """Normalize reports/metrics_phase_5.json into a flat DataFrame."""
    records: list[dict[str, Any]] = []

    def _add_row(p_min_val: Any, est_name: str, metrics: dict[str, Any], clip_hint: float | None = None) -> None:
        p_min = _as_float(p_min_val)
        if p_min is None or not isinstance(metrics, dict):
            return
        clip_val = clip_hint if clip_hint is not None else _pick_float(metrics, ("clip_threshold", "clip_val", "clip", "max_weight_clip"))
        norm_est = _normalize_estimator_name(est_name, clip_val=clip_val)

        bias = _pick_float(metrics, ("bias", "mean_bias"))
        variance = _pick_float(metrics, ("variance", "var"))
        rmse = _pick_float(metrics, ("rmse",))
        rmse_low, rmse_high = _extract_ci(metrics, ("rmse",))

        ess_pct = _pick_float(metrics, ("ess_pct", "ess_percent", "mean_ess_pct"))
        if ess_pct is None:
            ess_ratio = _pick_float(metrics, ("ess_ratio", "mean_ess_ratio"))
            if ess_ratio is not None:
                ess_pct = ess_ratio * 100.0 if ess_ratio <= 1.01 else ess_ratio
        if ess_pct is None:
            ess_raw = _pick_float(metrics, ("ess", "mean_ess"))
            n_val = _pick_float(metrics, ("n_samples", "n", "n_eval"))
            if ess_raw is not None and n_val is not None and n_val > 0:
                ess_pct = 100.0 * ess_raw / n_val

        max_w = _pick_float(metrics, ("mean_max_weight", "max_weight_mean", "max_weight", "mean_w_max", "w_max"))
        records.append(
            {
                "p_min": p_min,
                "estimator": norm_est,
                "bias": bias,
                "variance": variance,
                "rmse": rmse,
                "rmse_ci_low": rmse_low,
                "rmse_ci_high": rmse_high,
                "ess_pct": ess_pct,
                "mean_max_weight": max_w,
            }
        )

    # Shape 1: flat list of row dicts (including by_p_min list emitted by Phase 5)
    for list_key in ("by_p_min", "rows", "records", "results", "sweep", "summary"):
        val = data.get(list_key)
        if isinstance(val, list) and val:
            for item in val:
                if not isinstance(item, dict):
                    continue
                if "estimators" in item and isinstance(item["estimators"], dict):
                    p_min_v = item.get("p_min")
                    for est_k, est_m in item["estimators"].items():
                        _add_row(p_min_v, est_k, est_m)
                elif "metrics" in item and isinstance(item["metrics"], dict):
                    p_min_v = item.get("p_min")
                    for est_k, est_m in item["metrics"].items():
                        _add_row(p_min_v, est_k, est_m)
                elif "estimator" in item or "name" in item:
                    est_k = str(item.get("estimator") or item.get("name"))
                    _add_row(item.get("p_min"), est_k, item)
            if records:
                break

    # Shape 2: dict keyed by p_min -> {estimator: metrics}
    if not records:
        for dict_key in ("by_p_min", "results", "sweep", "overlap_sweep", "summary"):
            val = data.get(dict_key)
            if isinstance(val, dict) and val:
                for p_k, inner in val.items():
                    if _as_float(p_k) is None or not isinstance(inner, dict):
                        continue
                    est_map = inner.get("estimators") if isinstance(inner.get("estimators"), dict) else inner
                    for est_k, est_m in est_map.items():
                        if isinstance(est_m, dict):
                            _add_row(p_k, est_k, est_m)
                if records:
                    break

    # Shape 3: dict keyed directly by estimator -> {p_min: metrics}
    if not records:
        est_container = data.get("estimators")
        if isinstance(est_container, dict):
            for est_k, by_p in est_container.items():
                if isinstance(by_p, dict):
                    for p_k, est_m in by_p.items():
                        if _as_float(p_k) is not None and isinstance(est_m, dict):
                            _add_row(p_k, est_k, est_m)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.drop_duplicates(subset=["p_min", "estimator"], keep="first")
        df = df.sort_values(["p_min", "estimator"], ascending=[False, True]).reset_index(drop=True)

    # Explosion threshold lookup
    threshold_keys = (
        "ips_explosion_threshold",
        "ips_explosion_p_min",
        "explosion_p_min",
        "explosion_threshold",
        "variance_explosion_threshold",
        "min_propensity_threshold",
    )
    threshold = _pick_float(data, threshold_keys)
    threshold_source = "reported in metrics_phase_5.json"
    if threshold is None:
        for sub_key in ("ips_explosion_threshold", "diagnostics", "summary", "findings"):
            sub = data.get(sub_key)
            if isinstance(sub, dict):
                threshold = _pick_float(sub, threshold_keys)
                if threshold is not None:
                    reason = sub.get("reason")
                    if isinstance(reason, str) and reason.strip():
                        threshold_source = reason.strip().rstrip(".")
                    break

    if threshold is None and not df.empty:
        ips_df = df[df["estimator"] == "IPS"].sort_values("p_min", ascending=False)
        if len(ips_df) >= 2:
            base_rmse = _as_float(ips_df.iloc[0]["rmse"])
            for _, row in ips_df.iterrows():
                ess_val = _as_float(row["ess_pct"])
                rmse_val = _as_float(row["rmse"])
                if (ess_val is not None and ess_val < 20.0) or (
                    base_rmse is not None and base_rmse > 0 and rmse_val is not None and rmse_val > 2.5 * base_rmse
                ):
                    threshold = float(row["p_min"])
                    threshold_source = "observed inflection (IPS ESS < 20% or RMSE > 2.5x baseline)"
                    break

    return df, threshold, threshold_source


def _parse_phase_6_criteo(data: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    section: dict[str, Any] = {}
    for key in ("criteo", "criteo_uplift", "criteo_benchmark"):
        if isinstance(data.get(key), dict):
            section = data[key]
            break

    sampling = section.get("sampling") if isinstance(section.get("sampling"), dict) else {}
    split_info = section.get("split") if isinstance(section.get("split"), dict) else {}
    meta = {
        "n_rows": _pick_float(sampling, ("sample_rows", "n_rows")) or _pick_float(section, ("n_rows", "sample_rows", "n_samples", "n_total")),
        "n_test": _pick_float(split_info, ("test_rows", "n_test")) or _pick_float(section, ("n_test", "test_rows")),
        "conversion_rate": _pick_float(sampling, ("sample_conv_rate", "population_conv_rate")) or _pick_float(section, ("conversion_rate", "base_conversion_rate")),
        "treatment_rate": _pick_float(sampling, ("sample_treat_rate", "population_treat_rate")) or _pick_float(section, ("treatment_rate",)),
    }

    container: Any = None
    for key in ("learners", "models", "results", "metrics", "rows", "summary_table"):
        if key in section and section[key]:
            container = section[key]
            break

    rows: list[dict[str, Any]] = []

    def _read_nested_metric(block: dict[str, Any], keys: tuple[str, ...]) -> tuple[float | None, float | None, float | None]:
        for k in keys:
            v = block.get(k)
            if isinstance(v, dict):
                pt = _pick_float(v, ("point", "mean", "value", "estimate"))
                lo = _pick_float(v, ("ci_low", "low", "lower"))
                hi = _pick_float(v, ("ci_high", "high", "upper"))
                if pt is not None:
                    return pt, lo, hi
        pt = _pick_float(block, keys)
        lo, hi = _extract_ci(block, keys)
        return pt, lo, hi

    def _add_criteo_row(name: str, m: dict[str, Any]) -> None:
        if not isinstance(m, dict):
            return
        nested_metrics = m.get("metrics") if isinstance(m.get("metrics"), dict) else m
        auc = _pick_float(m, ("roc_auc_conversion", "conversion_roc_auc", "roc_auc", "auc", "conversion_auc"))
        qini, qini_lo, qini_hi = _read_nested_metric(nested_metrics, ("qini_coeff", "qini", "qini_coefficient", "qini_score"))
        auuc, auuc_lo, auuc_hi = _read_nested_metric(nested_metrics, ("auuc",))
        u20, u20_lo, u20_hi = _read_nested_metric(
            nested_metrics,
            ("uplift@20", "uplift_at_20", "uplift_at_20_pct", "uplift_20", "uplift@20%", "uplift_at_0.2"),
        )
        if u20 is None and isinstance(nested_metrics.get("uplift_at_k"), dict):
            uk = nested_metrics["uplift_at_k"]
            for k_alias in ("0.2", "0.20", "20", "20%"):
                if k_alias in uk:
                    entry = uk[k_alias]
                    if isinstance(entry, dict):
                        u20 = _pick_float(entry, ("point", "value", "uplift", "estimate"))
                        u20_lo, u20_hi = _extract_ci(entry, ("point", "value", "uplift", "estimate"))
                    else:
                        u20 = _as_float(entry)
                    break

        rows.append(
            {
                "learner": _normalize_learner_name(name),
                "roc_auc": auc,
                "qini": qini,
                "qini_ci_low": qini_lo,
                "qini_ci_high": qini_hi,
                "auuc": auuc,
                "auuc_ci_low": auuc_lo,
                "auuc_ci_high": auuc_hi,
                "uplift_20": u20,
                "uplift_20_ci_low": u20_lo,
                "uplift_20_ci_high": u20_hi,
                "largest_tie_pct": _pick_float(m, ("largest_tie_pct",)),
            }
        )

    if isinstance(container, list):
        for item in container:
            if isinstance(item, dict):
                l_name = str(item.get("learner") or item.get("model") or item.get("name") or "")
                if l_name:
                    _add_criteo_row(l_name, item)
    elif isinstance(container, dict):
        for l_name, item in container.items():
            if isinstance(item, dict):
                _add_criteo_row(l_name, item)

    df = pd.DataFrame(rows)
    return df, meta


def _parse_phase_6_obd(data: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    section: dict[str, Any] = {}
    for key in ("obd", "open_bandit", "zozotown", "ope"):
        if isinstance(data.get(key), dict):
            section = data[key]
            break

    obp_meta: dict[str, Any] = {
        "verified": None,
        "atol": None,
        "max_abs_diff": None,
    }
    for container in (data, section):
        if isinstance(container, dict):
            for v_key in ("all_parity_passed", "obp_verified", "verification_passed", "obp_agreement_passed"):
                if isinstance(container.get(v_key), bool):
                    obp_meta["verified"] = container[v_key]
            ver_obj = container.get("obp_verification") or container.get("verification")
            if isinstance(ver_obj, dict):
                for v_key in ("passed", "verified", "all_passed", "all_parity_passed", "exact_match"):
                    if isinstance(ver_obj.get(v_key), bool):
                        obp_meta["verified"] = ver_obj[v_key]
                obp_meta["atol"] = obp_meta["atol"] or _pick_float(ver_obj, ("atol", "obp_atol", "tolerance"))
                obp_meta["max_abs_diff"] = obp_meta["max_abs_diff"] or _pick_float(
                    ver_obj, ("max_abs_diff", "max_obp_abs_diff", "max_abs_diff_overall", "max_diff", "max_error")
                )
            obp_meta["atol"] = obp_meta["atol"] or _pick_float(container, ("obp_atol", "atol"))
            obp_meta["max_abs_diff"] = obp_meta["max_abs_diff"] or _pick_float(
                container, ("max_obp_abs_diff", "max_abs_diff_overall", "obp_max_abs_diff", "max_abs_diff")
            )

    rows: list[dict[str, Any]] = []

    def _norm_direction(raw_dir: str) -> str:
        s = str(raw_dir).strip().lower().replace("_to_", " -> ").replace("->", " -> ")
        s = " ".join(s.split())
        return s

    def _add_obd_row(direction: str, campaign: str, est_name: str, m: dict[str, Any]) -> None:
        if not isinstance(m, dict):
            return
        policy_val = _pick_float(m, ("policy_value", "estimated_value", "estimate", "value", "v_hat"))
        gt_val = _pick_float(m, ("true_target_value", "ground_truth", "online_ground_truth", "online_value", "true_value", "target_policy_value"))
        rel_err = _pick_float(m, ("relative_error_pct", "rel_error_pct", "abs_rel_error_pct"))
        if rel_err is None and policy_val is not None and gt_val is not None and abs(gt_val) > 1e-12:
            rel_err = 100.0 * abs(policy_val - gt_val) / abs(gt_val)

        ess_pct = _pick_float(m, ("ess_pct", "ess_percent"))
        if ess_pct is None:
            ess_ratio = _pick_float(m, ("ess_ratio",))
            if ess_ratio is not None:
                ess_pct = ess_ratio * 100.0 if ess_ratio <= 1.01 else ess_ratio
        if ess_pct is None:
            ess_raw = _pick_float(m, ("ess",))
            n_val = _pick_float(m, ("n_rounds", "n_samples", "n"))
            if ess_raw is not None and n_val is not None and n_val > 0:
                ess_pct = 100.0 * ess_raw / n_val

        max_w = _pick_float(m, ("max_weight", "max_importance_weight", "w_max"))
        rows.append(
            {
                "direction": _norm_direction(direction),
                "campaign": str(campaign).strip().lower(),
                "estimator": _normalize_estimator_name(est_name),
                "policy_value": policy_val,
                "ground_truth": gt_val,
                "relative_error_pct": rel_err,
                "ess_pct": ess_pct,
                "max_weight": max_w,
            }
        )

    def _walk_obd(obj: Any, direction: str | None = None, campaign: str | None = None) -> None:
        if isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict):
                    continue
                d = item.get("direction") or item.get("pair") or direction or ""
                if not d and item.get("behavior_policy") and item.get("target_policy"):
                    d = f"{item['behavior_policy']} -> {item['target_policy']}"
                c = item.get("campaign") or item.get("domain") or campaign or "all"
                if isinstance(item.get("estimators"), dict):
                    gt_outer = _pick_float(item, ("ground_truth", "online_ground_truth", "online_value", "true_value"))
                    for est_k, est_m in item["estimators"].items():
                        if isinstance(est_m, dict):
                            merged = dict(est_m)
                            if gt_outer is not None and "ground_truth" not in merged:
                                merged["ground_truth"] = gt_outer
                            _add_obd_row(str(d), str(c), est_k, merged)
                else:
                    est_k = str(item.get("estimator") or item.get("name") or "")
                    if est_k:
                        _add_obd_row(str(d), str(c), est_k, item)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if not isinstance(v, (dict, list)):
                    continue
                kl = str(k).lower()
                if kl in ("campaigns", "directions", "rows", "results", "evaluations", "cross_policy", "cross_policy_results", "records"):
                    _walk_obd(v, direction, campaign)
                elif kl in ("all", "men", "women"):
                    if isinstance(v, dict) and isinstance(v.get("estimators"), dict):
                        gt_outer = _pick_float(v, ("true_target_value", "ground_truth", "online_ground_truth", "online_value", "true_value"))
                        for est_k, est_m in v["estimators"].items():
                            if isinstance(est_m, dict):
                                merged = dict(est_m)
                                if gt_outer is not None and "ground_truth" not in merged:
                                    merged["ground_truth"] = gt_outer
                                _add_obd_row(direction or "", kl, est_k, merged)
                    else:
                        _walk_obd(v, direction, kl)
                elif "to_" in kl or "->" in kl or "random" in kl or "bts" in kl:
                    if isinstance(v, dict) and isinstance(v.get("estimators"), dict):
                        gt_outer = _pick_float(v, ("true_target_value", "ground_truth", "online_ground_truth", "online_value", "true_value"))
                        for est_k, est_m in v["estimators"].items():
                            if isinstance(est_m, dict):
                                merged = dict(est_m)
                                if gt_outer is not None and "ground_truth" not in merged:
                                    merged["ground_truth"] = gt_outer
                                _add_obd_row(k, campaign or "all", est_k, merged)
                    else:
                        _walk_obd(v, k, campaign)
                elif direction and campaign and isinstance(v, dict):
                    _add_obd_row(direction, campaign, k, v)

    _walk_obd(section)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["direction", "campaign", "estimator"], keep="first").reset_index(drop=True)
    return df, obp_meta


# ---------------------------------------------------------------------------
# Plotly figure builders
# ---------------------------------------------------------------------------


def _base_layout(height: int) -> dict[str, Any]:
    return {
        "height": height,
        "paper_bgcolor": BG_PAGE,
        "plot_bgcolor": BG_PAGE,
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "color": INK_PRIMARY, "size": 12},
        "margin": {"l": 64, "r": 24, "t": 40, "b": 48},
        "hoverlabel": {
            "bgcolor": BG_CARD,
            "bordercolor": BORDER_STRONG,
            "font": {"family": "IBM Plex Mono, ui-monospace, monospace", "size": 12, "color": INK_PRIMARY},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 12, "color": INK_SECONDARY},
        },
    }


def _build_budget_sweep_figure(
    sweep_out: dict[str, dict[str, np.ndarray]],
    budgets_usd: np.ndarray,
    current_budget_usd: float,
    target_learner: str,
) -> go.Figure:
    fig = go.Figure()

    style_map: dict[str, dict[str, Any]] = {
        "Oracle": {"color": INK_PRIMARY, "width": 1.75, "dash": "dot", "rank": 0},
        target_learner: {"color": ACCENT, "width": 2.6, "dash": "solid", "rank": 1},
        "Conversion propensity": {"color": NEGATIVE, "width": 1.8, "dash": "solid", "rank": 2},
        "Random": {"color": NEUTRAL_MID, "width": 1.5, "dash": "dash", "rank": 3},
    }

    y_all: list[float] = [0.0]
    x_ticks = np.linspace(float(budgets_usd.min()), float(budgets_usd.max()), 6)
    x_tick_text = [format_usd_compact(float(v), decimals=0 if v % 1_000 == 0 else 1) for v in x_ticks]

    ordered_keys = sorted(
        [k for k in sweep_out if k in style_map],
        key=lambda k: style_map[k]["rank"],
    )
    for label in ordered_keys:
        entry = sweep_out[label]
        if not isinstance(entry, dict):
            continue
        x_vals = _extract_sweep_array(entry, ("budgets_usd", "budget_usd", "budgets"), budgets_usd.size)
        if x_vals is None:
            x_vals = budgets_usd
        y_vals = _extract_sweep_array(
            entry,
            ("net_profit_usd", "net_incremental_profit_usd", "profit_usd"),
            x_vals.size,
        )
        if y_vals is None:
            continue
        y_all.extend([float(v) for v in y_vals if math.isfinite(v)])
        hover_data = np.column_stack(
            [
                [format_usd_compact(float(b), decimals=1) for b in x_vals],
                [format_usd(float(p), signed=True) for p in y_vals],
            ]
        )
        st_cfg = style_map[label]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=label,
                line={"color": st_cfg["color"], "width": st_cfg["width"], "dash": st_cfg["dash"]},
                customdata=hover_data,
                hovertemplate=f"<b>{label}</b><br>Budget: %{{customdata[0]}}<br>Net profit: %{{customdata[1]}}<extra></extra>",
            )
        )

    y_min, y_max = min(y_all), max(y_all)
    pad = max(5_000.0, (y_max - y_min) * 0.12)
    tick_vals, tick_text = _nice_usd_ticks(y_min - pad * 0.5, y_max + pad)

    fig.add_hline(y=0.0, line={"color": "rgba(15, 23, 42, 0.24)", "width": 1.0})
    fig.add_vline(
        x=float(current_budget_usd),
        line={"color": INK_SECONDARY, "width": 1.25, "dash": "dot"},
        annotation_text=f"Selected {format_usd_compact(current_budget_usd, decimals=0 if current_budget_usd % 1000 == 0 else 1)}",
        annotation_position="top right",
        annotation_font={"size": 11, "color": INK_SECONDARY},
    )

    layout = _base_layout(height=420)
    layout.update(
        {
            "hovermode": "x unified",
            "xaxis": {
                "title": {"text": "Campaign budget (USD)", "font": {"size": 12, "color": INK_SECONDARY}},
                "tickvals": x_ticks.tolist(),
                "ticktext": x_tick_text,
                "gridcolor": BORDER_HAIRLINE,
                "zeroline": False,
                "showline": True,
                "linecolor": BORDER_STRONG,
                "tickfont": {"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
            },
            "yaxis": {
                "title": {"text": "Net incremental profit (USD)", "font": {"size": 12, "color": INK_SECONDARY}},
                "tickvals": tick_vals,
                "ticktext": tick_text,
                "gridcolor": BORDER_HAIRLINE,
                "zeroline": False,
                "showline": False,
                "tickfont": {"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _build_wasted_spend_figure(policy_results: dict[str, dict[str, Any]], target_learner: str) -> go.Figure:
    rows = [(label, float(res["wasted_usd"])) for label, res in policy_results.items()]
    # Highest waste at top, lowest waste at bottom
    rows.sort(key=lambda item: item[1])
    labels = [item[0] for item in rows]
    values = [item[1] for item in rows]
    colors = [
        ACCENT if lbl == target_learner else (NEGATIVE if lbl == "Conversion propensity" else NEUTRAL_MID)
        for lbl in labels
    ]
    text_labels = [format_usd_compact(v, decimals=1) for v in values]
    exact_labels = [format_usd(v) for v in values]

    max_val = max(values) if values else 1.0
    if max_val <= 0.0:
        max_val = 10_000.0
    x_ticks, x_tick_text = _nice_usd_ticks(0.0, max_val * 1.25, n_ticks=4)

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont={"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_SECONDARY},
            customdata=exact_labels,
            hovertemplate="<b>%{y}</b><br>Wasted spend: %{customdata}<extra></extra>",
        )
    )
    layout = _base_layout(height=max(296, 48 * len(rows) + 76))
    layout.update(
        {
            "showlegend": False,
            "margin": {"l": 136, "r": 64, "t": 16, "b": 40},
            "xaxis": {
                "range": [0.0, max_val * 1.32],
                "tickvals": x_ticks,
                "ticktext": x_tick_text,
                "gridcolor": BORDER_HAIRLINE,
                "zeroline": False,
                "showline": True,
                "linecolor": BORDER_STRONG,
                "tickfont": {"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
            },
            "yaxis": {
                "gridcolor": "rgba(0,0,0,0)",
                "tickfont": {"size": 12, "color": INK_SECONDARY},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _ope_estimator_style(estimator: str) -> dict[str, Any]:
    if estimator == "DR":
        return {"color": ACCENT, "width": 2.6, "dash": "solid", "symbol": "circle"}
    if estimator.startswith("Clipped-DR"):
        return {"color": "#0D9488", "width": 1.9, "dash": "dash", "symbol": "diamond"}
    if estimator == "IPS":
        return {"color": NEGATIVE, "width": 2.2, "dash": "solid", "symbol": "circle"}
    if estimator.startswith("Clipped-IPS"):
        return {"color": "#9F1239", "width": 1.8, "dash": "dash", "symbol": "square"}
    if estimator == "SNIPS":
        return {"color": NEUTRAL_DARK, "width": 1.9, "dash": "solid", "symbol": "circle"}
    if estimator == "DM":
        return {"color": NEUTRAL_MID, "width": 1.8, "dash": "dot", "symbol": "triangle-up"}
    return {"color": INK_SECONDARY, "width": 1.6, "dash": "solid", "symbol": "circle"}


def _build_overlap_figure(
    df_p5: pd.DataFrame,
    selected_estimators: list[str],
    explosion_threshold: float | None,
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "RMSE vs minimum propensity (log scale)",
            "Kish's ESS% vs minimum propensity (log scale)",
        ),
        horizontal_spacing=0.10,
    )

    p_vals = sorted(df_p5["p_min"].dropna().unique().tolist(), reverse=True)
    p_labels = [f"{v:g}" if v >= 0.01 else f"{v:.3f}" for v in p_vals]
    log_range = [math.log10(max(p_vals) * 1.18), math.log10(min(p_vals) * 0.85)] if len(p_vals) >= 2 else None

    for est in selected_estimators:
        sub = df_p5[df_p5["estimator"] == est].sort_values("p_min", ascending=False)
        if sub.empty:
            continue
        style = _ope_estimator_style(est)

        rmse_sub = sub.dropna(subset=["rmse"])
        if not rmse_sub.empty:
            ci_text = [
                _fmt_with_ci(
                    _as_float(r["rmse"]),
                    _as_float(r["rmse_ci_low"]),
                    _as_float(r["rmse_ci_high"]),
                    decimals=4,
                )
                for _, r in rmse_sub.iterrows()
            ]
            fig.add_trace(
                go.Scatter(
                    x=rmse_sub["p_min"],
                    y=rmse_sub["rmse"],
                    mode="lines+markers",
                    name=est,
                    legendgroup=est,
                    line={"color": style["color"], "width": style["width"], "dash": style["dash"]},
                    marker={"size": 6, "symbol": style["symbol"], "color": style["color"]},
                    customdata=ci_text,
                    hovertemplate=f"<b>{est}</b><br>p_min: %{{x}}<br>RMSE: %{{customdata}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        ess_sub = sub.dropna(subset=["ess_pct"])
        if not ess_sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=ess_sub["p_min"],
                    y=ess_sub["ess_pct"],
                    mode="lines+markers",
                    name=est,
                    legendgroup=est,
                    showlegend=False,
                    line={"color": style["color"], "width": style["width"], "dash": style["dash"]},
                    marker={"size": 6, "symbol": style["symbol"], "color": style["color"]},
                    hovertemplate=f"<b>{est}</b><br>p_min: %{{x}}<br>ESS: %{{y:.1f}}%<extra></extra>",
                ),
                row=1,
                col=2,
            )

    if explosion_threshold is not None and explosion_threshold > 0:
        for col_idx in (1, 2):
            fig.add_vline(
                x=float(explosion_threshold),
                line={"color": NEGATIVE, "width": 1.3, "dash": "dash"},
                annotation_text=f"p_min = {explosion_threshold:g}" if col_idx == 1 else "",
                annotation_position="top left",
                annotation_font={"size": 11, "color": NEGATIVE},
                row=1,
                col=col_idx,
            )

    layout = _base_layout(height=440)
    layout["margin"] = {"l": 64, "r": 24, "t": 68, "b": 48}
    layout["legend"]["y"] = 1.09
    fig.update_layout(**layout)

    for col_idx in (1, 2):
        fig.update_xaxes(
            type="log",
            range=log_range,
            tickvals=p_vals,
            ticktext=p_labels,
            title_text="Minimum propensity (p_min)",
            title_font={"size": 12, "color": INK_SECONDARY},
            gridcolor=BORDER_HAIRLINE,
            showline=True,
            linecolor=BORDER_STRONG,
            tickfont={"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
            row=1,
            col=col_idx,
        )

    fig.update_yaxes(
        title_text="RMSE",
        title_font={"size": 12, "color": INK_SECONDARY},
        gridcolor=BORDER_HAIRLINE,
        zeroline=True,
        zerolinecolor="rgba(15, 23, 42, 0.16)",
        tickfont={"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Kish's ESS (%)",
        title_font={"size": 12, "color": INK_SECONDARY},
        range=[0.0, 105.0],
        gridcolor=BORDER_HAIRLINE,
        zeroline=False,
        tickfont={"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
        row=1,
        col=2,
    )
    for ann in fig.layout.annotations:
        if ann.text in (
            "RMSE vs minimum propensity (log scale)",
            "Kish's ESS% vs minimum propensity (log scale)",
        ):
            ann.font = {"size": 13, "color": INK_SECONDARY}
    return fig


def _build_criteo_qini_figure(df_criteo: pd.DataFrame) -> go.Figure | None:
    sub = df_criteo.dropna(subset=["qini"]).copy()
    if len(sub) < 2:
        return None
    sub = sub.sort_values("qini", ascending=True)
    y_labels = sub["learner"].tolist()
    x_vals = sub["qini"].to_numpy(dtype=np.float64)

    err_plus = np.zeros_like(x_vals)
    err_minus = np.zeros_like(x_vals)
    has_ci = False
    for idx, (_, r) in enumerate(sub.iterrows()):
        lo = _as_float(r["qini_ci_low"])
        hi = _as_float(r["qini_ci_high"])
        if lo is not None and hi is not None:
            has_ci = True
            err_minus[idx] = max(0.0, x_vals[idx] - lo)
            err_plus[idx] = max(0.0, hi - x_vals[idx])

    best_idx = int(np.argmax(x_vals))
    colors = [
        ACCENT if i == best_idx else (NEGATIVE if lbl == "Conversion propensity" else NEUTRAL_DARK)
        for i, lbl in enumerate(y_labels)
    ]

    fig = go.Figure(
        go.Scatter(
            x=x_vals,
            y=y_labels,
            mode="markers",
            marker={"size": 9, "color": colors},
            error_x=(
                {"type": "data", "symmetric": False, "array": err_plus, "arrayminus": err_minus, "color": INK_MUTED, "thickness": 1.3}
                if has_ci
                else None
            ),
            hovertemplate="<b>%{y}</b><br>Qini coefficient: %{x:.5f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line={"color": "rgba(15, 23, 42, 0.28)", "width": 1.0, "dash": "dot"})
    layout = _base_layout(height=max(264, 46 * len(sub) + 72))
    layout.update(
        {
            "showlegend": False,
            "margin": {"l": 144, "r": 24, "t": 16, "b": 40},
            "xaxis": {
                "title": {"text": "Qini coefficient (95% bootstrap CI)", "font": {"size": 12, "color": INK_SECONDARY}},
                "gridcolor": BORDER_HAIRLINE,
                "zeroline": False,
                "showline": True,
                "linecolor": BORDER_STRONG,
                "tickfont": {"family": "IBM Plex Mono, ui-monospace, monospace", "size": 11, "color": INK_MUTED},
            },
            "yaxis": {
                "gridcolor": "rgba(0,0,0,0)",
                "tickfont": {"size": 12, "color": INK_SECONDARY},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Sidebar state & controls
# ---------------------------------------------------------------------------


def _init_sidebar_state(default_budget: int, default_coupon: float, default_margin: int) -> None:
    clamped_budget = int(min(max(default_budget, 10_000), 300_000))
    clamped_coupon = float(min(max(default_coupon, 0.20), 50.0))
    clamped_margin = int(min(max(default_margin, 30), 500))

    defaults: dict[str, Any] = {
        "dataset_choice": DATASET_OPTIONS[0],
        "target_learner": LEARNER_OPTIONS[0],
        "total_budget_usd": clamped_budget,
        "coupon_cost_usd": clamped_coupon,
        "incremental_margin_usd": clamped_margin,
        "stop_at_breakeven": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_sidebar_defaults(default_budget: int, default_coupon: float, default_margin: int) -> None:
    st.session_state["dataset_choice"] = DATASET_OPTIONS[0]
    st.session_state["target_learner"] = LEARNER_OPTIONS[0]
    st.session_state["total_budget_usd"] = int(min(max(default_budget, 10_000), 300_000))
    st.session_state["coupon_cost_usd"] = float(min(max(default_coupon, 0.20), 50.0))
    st.session_state["incremental_margin_usd"] = int(min(max(default_margin, 30), 500))
    st.session_state["stop_at_breakeven"] = False


def _render_sidebar(cfg: dict[str, Any]) -> None:
    budget_cfg = cfg["campaign_budget_usd"]
    uplift_cfg = cfg["uplift"]
    default_budget = int(budget_cfg["total_budget_usd"])
    default_coupon = float(budget_cfg["coupon_cost_usd"])
    default_margin = int(budget_cfg["incremental_margin_usd"])

    _init_sidebar_state(default_budget, default_coupon, default_margin)

    with st.sidebar:
        st.markdown('<div class="sidebar-heading">Simulation controls</div>', unsafe_allow_html=True)

        st.selectbox(
            "Dataset",
            options=list(DATASET_OPTIONS),
            key="dataset_choice",
        )
        st.selectbox(
            "Target uplift learner",
            options=list(LEARNER_OPTIONS),
            key="target_learner",
        )

        st.slider(
            "Total campaign budget (USD)",
            min_value=10_000,
            max_value=300_000,
            step=5_000,
            key="total_budget_usd",
        )
        st.markdown(
            f'<div class="sidebar-readout">{format_usd(st.session_state["total_budget_usd"])} ({format_usd_compact(st.session_state["total_budget_usd"], decimals=0 if st.session_state["total_budget_usd"] % 1000 == 0 else 1)})</div>',
            unsafe_allow_html=True,
        )

        st.slider(
            "Coupon cost per user (USD)",
            min_value=0.20,
            max_value=50.0,
            step=0.20,
            format="$%.2f",
            key="coupon_cost_usd",
        )
        st.markdown(
            f'<div class="sidebar-readout">{format_usd(st.session_state["coupon_cost_usd"], decimals=2)}</div>',
            unsafe_allow_html=True,
        )

        st.slider(
            "Incremental margin per conversion (USD)",
            min_value=30,
            max_value=500,
            step=10,
            key="incremental_margin_usd",
        )
        st.markdown(
            f'<div class="sidebar-readout">{format_usd(st.session_state["incremental_margin_usd"])}</div>',
            unsafe_allow_html=True,
        )

        st.checkbox(
            "Apply break-even uplift cutoff",
            key="stop_at_breakeven",
        )

        st.button(
            "Reset to config defaults",
            on_click=_reset_sidebar_defaults,
            args=(default_budget, default_coupon, default_margin),
            width="stretch",
        )

        breakeven_rate = 100.0 * float(st.session_state["coupon_cost_usd"]) / max(float(st.session_state["incremental_margin_usd"]), 1.0)
        st.markdown(
            f"""
            <div class="sidebar-meta">
              <div class="sidebar-meta-title">Experiment configuration</div>
              <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Random seed</span>
                <span class="sidebar-meta-val">{int(cfg["seed"])}</span>
              </div>
              <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Cross-fit folds</span>
                <span class="sidebar-meta-val">{int(uplift_cfg["n_folds_crossfit"])}</span>
              </div>
              <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Bootstrap resamples</span>
                <span class="sidebar-meta-val">{int(uplift_cfg["bootstrap_resamples"])}</span>
              </div>
              <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Confidence level</span>
                <span class="sidebar-meta-val">{int(round((1.0 - float(uplift_cfg["ci_alpha"])) * 100))}%</span>
              </div>
              <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Break-even uplift</span>
                <span class="sidebar-meta-val">{breakeven_rate:.2f}%</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------


def _render_tab_campaign(cfg: dict[str, Any]) -> None:
    dataset_choice = str(st.session_state["dataset_choice"])
    is_synthetic = dataset_choice == DATASET_OPTIONS[0]
    rel_path = (
        "data/processed/synthetic_test_preds.parquet"
        if is_synthetic
        else "data/processed/criteo_test_preds.parquet"
    )
    target_learner = str(st.session_state["target_learner"])
    total_budget = int(st.session_state["total_budget_usd"])
    coupon_cost = float(st.session_state["coupon_cost_usd"])
    margin = int(st.session_state["incremental_margin_usd"])
    coupon_dec = 0 if coupon_cost == round(coupon_cost) else 2
    stop_at_be = bool(st.session_state["stop_at_breakeven"])
    uplift_cfg = cfg["uplift"]

    policy_results, sweep_out, budgets_usd, err = _run_campaign_simulations(
        dataset_name=dataset_choice,
        rel_path=rel_path,
        is_synthetic=is_synthetic,
        total_budget_usd=total_budget,
        coupon_cost_usd=coupon_cost,
        incremental_margin_usd=margin,
        stop_at_breakeven=stop_at_be,
        target_learner=target_learner,
        n_bootstrap=int(uplift_cfg["bootstrap_resamples"]),
        alpha=float(uplift_cfg["ci_alpha"]),
        seed=int(cfg["seed"]),
    )
    if err is not None:
        st.error(err)
        return

    if target_learner not in policy_results:
        fallback = next((k for k in LEARNER_OPTIONS if k in policy_results), "Conversion propensity")
        st.warning(f"{target_learner} score column not found in {rel_path}; showing {fallback}")
        target_learner = fallback

    sel = policy_results[target_learner]
    conv = policy_results["Conversion propensity"]

    profit_delta = sel["net_profit_usd"] - conv["net_profit_usd"]
    roi_delta_pp = sel["roi_pct"] - conv["roi_pct"]
    waste_delta = sel["wasted_usd"] - conv["wasted_usd"]
    util_pct = (100.0 * sel["spend_usd"] / total_budget) if total_budget > 0 else 0.0

    # Row 1: 4 equal KPI stat cards
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.metric(
            label="Net incremental profit",
            value=format_usd_compact(sel["net_profit_usd"]),
            delta=f"{format_usd_compact(profit_delta, signed=True)} vs conversion propensity",
        )
    with c2:
        has_spend = sel["spend_usd"] > 0 or conv["spend_usd"] > 0
        st.metric(
            label="Incremental ROI",
            value=f"{sel['roi_pct']:.1f}%",
            delta=f"{roi_delta_pp:+.1f} pp vs conversion propensity" if has_spend else None,
        )
        if not has_spend:
            st.caption("No spend deployed")
    with c3:
        st.metric(
            label="Wasted spend on sure things",
            value=format_usd_compact(sel["wasted_usd"]),
            delta=f"{format_usd_compact(waste_delta, signed=True)} vs conversion propensity",
            delta_color="inverse",
        )
    with c4:
        st.metric(
            label="Users targeted",
            value=f"{sel['n_targeted']:,}",
            delta=f"{util_pct:.1f}% of budget utilized",
            delta_color="off",
        )

    waste_source = (
        "ground-truth P(Y(0) = 1)"
        if is_synthetic
        else "empirical control-group conversion rate"
    )
    if sel["n_targeted"] == 0 and stop_at_be:
        breakeven_pct = 100.0 * coupon_cost / max(margin, 1)
        st.markdown(
            f'<div class="note-card"><strong>Break-even cutoff filtered all users.</strong> No held-out user has predicted uplift above {breakeven_pct:.2f}% at coupon cost {format_usd(coupon_cost, decimals=coupon_dec)} and margin {format_usd(margin)}.</div>',
            unsafe_allow_html=True,
        )

    # Row 2: Dominant budget sweep chart
    st.markdown('<div class="section-heading">Net incremental profit across budget sweep</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-caption">Comparing {html.escape(target_learner)} against conversion propensity and random baselines ({html.escape(dataset_choice)}, sure-things waste from {waste_source})</div>',
        unsafe_allow_html=True,
    )
    fig_sweep = _build_budget_sweep_figure(
        sweep_out=sweep_out,
        budgets_usd=budgets_usd,
        current_budget_usd=float(total_budget),
        target_learner=target_learner,
    )
    st.plotly_chart(fig_sweep, width="stretch", config=PLOTLY_CONFIG)

    # Row 3: Asymmetric comparison table (1.2) and wasted spend bar chart (1.0)
    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        st.markdown('<div class="section-heading">Policy comparison at selected budget</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-caption">Fixed budget {format_usd(total_budget)}, coupon {format_usd(coupon_cost, decimals=coupon_dec)}, margin {format_usd(margin)}</div>',
            unsafe_allow_html=True,
        )

        display_rows: list[dict[str, str]] = []
        export_rows: list[dict[str, Any]] = []
        for label, res in policy_results.items():
            display_rows.append(
                {
                    "Strategy": label,
                    "Users targeted": f"{res['n_targeted']:,}",
                    "Spend": format_usd(res["spend_usd"]),
                    "Inc. conversions (95% CI)": _fmt_with_ci(
                        res["inc_conv"],
                        res["inc_conv_ci_low"],
                        res["inc_conv_ci_high"],
                        decimals=1,
                    ),
                    "Wasted spend": format_usd(res["wasted_usd"]),
                    "Net profit": format_usd(res["net_profit_usd"], signed=True),
                    "ROI": f"{res['roi_pct']:.1f}%",
                }
            )
            export_rows.append(
                {
                    "strategy": label,
                    "n_targeted": res["n_targeted"],
                    "spend_usd": round(res["spend_usd"], 2),
                    "inc_conv": round(res["inc_conv"], 4),
                    "inc_conv_ci_low": round(res["inc_conv_ci_low"], 4) if res["inc_conv_ci_low"] is not None else "",
                    "inc_conv_ci_high": round(res["inc_conv_ci_high"], 4) if res["inc_conv_ci_high"] is not None else "",
                    "wasted_spend_sure_things_usd": round(res["wasted_usd"], 2),
                    "net_profit_usd": round(res["net_profit_usd"], 2),
                    "roi_pct": round(res["roi_pct"], 4),
                    "budget_usd": total_budget,
                    "coupon_cost_usd": coupon_cost,
                    "incremental_margin_usd": margin,
                    "stop_at_breakeven": stop_at_be,
                }
            )

        st.dataframe(
            pd.DataFrame(display_rows),
            width="stretch",
            hide_index=True,
        )
        csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
        csv_filename = (
            "policy_comparison_synthetic.csv"
            if is_synthetic
            else "policy_comparison_criteo.csv"
        )
        st.download_button(
            "Download policy table (CSV)",
            data=csv_bytes,
            file_name=csv_filename,
            mime="text/csv",
            width="stretch",
        )

    with col_right:
        st.markdown('<div class="section-heading">Wasted spend on sure things</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-caption">Lower is better, measured via {waste_source}</div>',
            unsafe_allow_html=True,
        )
        fig_waste = _build_wasted_spend_figure(policy_results, target_learner=target_learner)
        st.plotly_chart(fig_waste, width="stretch", config=PLOTLY_CONFIG)

    # Compact Phase 7 summary note if present
    p7_data, p7_err = _load_json_report("reports/metrics_phase_7.json")
    if p7_err is None and isinstance(p7_data, dict):
        headline = p7_data.get("headline") or p7_data.get("summary_note")
        if isinstance(headline, str) and headline.strip():
            safe_headline = html.escape(headline.strip().replace("!", ""))
            st.markdown(
                f'<div class="note-card"><strong>Phase 7 reference run:</strong> {safe_headline}</div>',
                unsafe_allow_html=True,
            )


def _render_tab_overlap() -> None:
    p5_data, err = _load_json_report("reports/metrics_phase_5.json")
    if err is not None or p5_data is None:
        st.error(err or "Phase 5 report is unavailable")
        return

    df_p5, threshold, threshold_source = _parse_phase_5_records(p5_data)
    if df_p5.empty:
        keys_str = ", ".join(sorted(str(k) for k in p5_data.keys()))
        st.warning(f"Could not parse sweep rows from reports/metrics_phase_5.json (top-level keys: {keys_str})")
        return

    all_estimators = sorted(df_p5["estimator"].unique().tolist())
    available_clips = sorted(
        {
            c
            for est in all_estimators
            if (c := _extract_clip_threshold_from_label(est)) is not None
        }
    )
    clip_options = available_clips if available_clips else list(DEFAULT_OPE_SNAPSHOTS)
    default_clip_idx = clip_options.index(20) if 20 in clip_options else 0

    p_vals = sorted(df_p5["p_min"].dropna().unique().tolist(), reverse=True)
    default_p_idx = len(p_vals) - 1
    for target_p in (0.01, 0.02, 0.005):
        for idx, pv in enumerate(p_vals):
            if abs(pv - target_p) < 1e-6:
                default_p_idx = idx
                break
        else:
            continue
        break

    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.0, 1.0], gap="medium")
    with ctrl2:
        clip_snapshot = st.selectbox(
            "Clipping threshold snapshot",
            options=clip_options,
            index=default_clip_idx,
            key="ope_clip_snapshot",
        )
    with ctrl3:
        p_slice = st.selectbox(
            "Propensity slice (p_min)",
            options=p_vals,
            index=default_p_idx,
            format_func=lambda v: f"{v:g}" if v >= 0.01 else f"{v:.3f}",
            key="ope_p_slice",
        )

    preferred_defaults = [
        "IPS",
        "SNIPS",
        "DM",
        "DR",
        "SNDR",
        f"Clipped-IPS ({clip_snapshot})",
        f"Clipped-DR ({clip_snapshot})",
    ]
    valid_defaults = [e for e in preferred_defaults if e in all_estimators]
    if not valid_defaults:
        valid_defaults = all_estimators[:6]

    with ctrl1:
        selected_estimators = st.multiselect(
            "Estimators",
            options=all_estimators,
            default=valid_defaults,
            key="ope_selected_estimators",
        )

    if not selected_estimators:
        st.info("Select at least one estimator to render the overlap stress test chart")
        return

    fig_overlap = _build_overlap_figure(
        df_p5=df_p5,
        selected_estimators=selected_estimators,
        explosion_threshold=threshold,
    )
    st.plotly_chart(fig_overlap, width="stretch", config=PLOTLY_CONFIG)

    if threshold is not None:
        st.markdown(
            f'<div class="note-card"><strong>Propensity overlap failure threshold:</strong> Raw IPS variance rises sharply at or below p_min = {threshold:g} ({html.escape(threshold_source)})</div>',
            unsafe_allow_html=True,
        )

    # Snapshot table at selected p_min slice
    p_str = f"{p_slice:g}" if p_slice >= 0.01 else f"{p_slice:.3f}"
    st.markdown(f'<div class="section-heading">Estimator diagnostics at p_min = {p_str}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-caption">Showing unclipped estimators and clipped variants at threshold tau = {clip_snapshot}</div>',
        unsafe_allow_html=True,
    )

    slice_df = df_p5[np.isclose(df_p5["p_min"], p_slice)].copy()
    keep_names = {"IPS", "SNIPS", "DM", "DR", f"Clipped-IPS ({clip_snapshot})", f"Clipped-DR ({clip_snapshot})"}
    slice_filtered = slice_df[slice_df["estimator"].isin(keep_names) | slice_df["estimator"].isin(selected_estimators)]
    if slice_filtered.empty:
        slice_filtered = slice_df

    sort_order = {"IPS": 0, "SNIPS": 1, "DM": 2, "DR": 3, "SNDR": 4}
    slice_filtered = slice_filtered.assign(
        _ord=slice_filtered["estimator"].map(lambda n: sort_order.get(n, 5))
    ).sort_values(["_ord", "estimator"])

    table_rows: list[dict[str, str]] = []
    for _, r in slice_filtered.iterrows():
        table_rows.append(
            {
                "Estimator": str(r["estimator"]),
                "Bias": _fmt_number(_as_float(r["bias"]), decimals=5),
                "Variance": _fmt_number(_as_float(r["variance"]), decimals=5),
                "RMSE (95% CI)": _fmt_with_ci(
                    _as_float(r["rmse"]),
                    _as_float(r["rmse_ci_low"]),
                    _as_float(r["rmse_ci_high"]),
                    decimals=4,
                ),
                "ESS%": _fmt_number(_as_float(r["ess_pct"]), decimals=1, suffix="%"),
                "Mean max weight": _fmt_number(_as_float(r["mean_max_weight"]), decimals=1),
            }
        )

    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)


def _render_tab_benchmarks() -> None:
    p6_data, err = _load_json_report("reports/metrics_phase_6.json")
    if err is not None or p6_data is None:
        st.error(err or "Phase 6 benchmark report is unavailable")
        return

    # Section A: Criteo Uplift v2.1
    st.markdown('<div class="section-heading">Criteo Uplift v2.1 (stratified 1.5M sample)</div>', unsafe_allow_html=True)
    df_criteo, criteo_meta = _parse_phase_6_criteo(p6_data)

    if df_criteo.empty:
        st.warning("No Criteo Uplift rows could be parsed from reports/metrics_phase_6.json")
    else:
        meta_bits: list[str] = []
        if criteo_meta["n_rows"] is not None:
            meta_bits.append(f"Sample rows: {int(round(criteo_meta['n_rows'])):,}")
        if criteo_meta["n_test"] is not None:
            meta_bits.append(f"Held-out rows: {int(round(criteo_meta['n_test'])):,}")
        if criteo_meta["conversion_rate"] is not None:
            cr_pct = criteo_meta["conversion_rate"] * 100.0 if criteo_meta["conversion_rate"] < 0.1 else criteo_meta["conversion_rate"]
            meta_bits.append(f"Conversion rate: {cr_pct:.3f}%")
        if criteo_meta["treatment_rate"] is not None:
            tr_pct = criteo_meta["treatment_rate"] * 100.0 if criteo_meta["treatment_rate"] <= 1.0 else criteo_meta["treatment_rate"]
            meta_bits.append(f"Treatment share: {tr_pct:.1f}%")
        caption_text = " | ".join(meta_bits) if meta_bits else "Stratified by (treatment, conversion) to preserve rare positive conversions"
        st.markdown(f'<div class="section-caption">{html.escape(caption_text)}</div>', unsafe_allow_html=True)

        c_left, c_right = st.columns([1.55, 1.0], gap="large")
        with c_left:
            criteo_rows = [
                {
                    "Model": str(r["learner"]),
                    "Conversion ROC-AUC": _fmt_number(_as_float(r["roc_auc"]), decimals=4),
                    "Qini coefficient (95% CI)": _fmt_with_ci(
                        _as_float(r["qini"]),
                        _as_float(r["qini_ci_low"]),
                        _as_float(r["qini_ci_high"]),
                        decimals=5,
                    ),
                    "AUUC (95% CI)": _fmt_with_ci(
                        _as_float(r["auuc"]),
                        _as_float(r["auuc_ci_low"]),
                        _as_float(r["auuc_ci_high"]),
                        decimals=2,
                    ),
                    "Uplift@20% (95% CI)": _fmt_with_ci(
                        _as_float(r["uplift_20"]),
                        _as_float(r["uplift_20_ci_low"]),
                        _as_float(r["uplift_20_ci_high"]),
                        decimals=5,
                    ),
                }
                for _, r in df_criteo.iterrows()
            ]
            st.dataframe(pd.DataFrame(criteo_rows), width="stretch", hide_index=True)

        with c_right:
            fig_qini = _build_criteo_qini_figure(df_criteo)
            if fig_qini is not None:
                st.plotly_chart(fig_qini, width="stretch", config=PLOTLY_CONFIG)

        # Honest high-AUC vs low-Qini contrast callout
        conv_rows = df_criteo[df_criteo["learner"] == "Conversion propensity"]
        uplift_rows = df_criteo[~df_criteo["learner"].isin(["Conversion propensity", "Random"])].dropna(subset=["qini"])
        if not conv_rows.empty and not uplift_rows.empty:
            conv_auc = _as_float(conv_rows.iloc[0]["roc_auc"])
            conv_qini = _as_float(conv_rows.iloc[0]["qini"])
            best_up = uplift_rows.loc[uplift_rows["qini"].idxmax()]
            best_name = str(best_up["learner"])
            best_qini = _as_float(best_up["qini"])
            if conv_auc is not None and conv_qini is not None and best_qini is not None:
                st.markdown(
                    f'<div class="note-card"><strong>High ROC-AUC does not guarantee uplift ranking.</strong> Conversion propensity reaches ROC-AUC {conv_auc:.4f} on raw conversion risk, yet records Qini {conv_qini:.5f} versus {best_qini:.5f} for {html.escape(best_name)}. Predictive ranking surfaces likely organic converters rather than treatment-sensitive users.</div>',
                    unsafe_allow_html=True,
                )

    # Section B: Open Bandit Dataset (ZOZOTOWN)
    st.markdown('<div class="section-heading">Open Bandit Dataset (ZOZOTOWN) cross-policy OPE</div>', unsafe_allow_html=True)
    df_obd, obp_meta = _parse_phase_6_obd(p6_data)

    # Optional fallback to reports/metrics_phase_4.json solely for obp verification badge
    if obp_meta["verified"] is None:
        p4_data, p4_err = _load_json_report("reports/metrics_phase_4.json")
        if p4_err is None and isinstance(p4_data, dict):
            _, obp_fallback = _parse_phase_6_obd({"obd": p4_data})
            for k in ("verified", "atol", "max_abs_diff"):
                if obp_meta[k] is None and obp_fallback[k] is not None:
                    obp_meta[k] = obp_fallback[k]

    if obp_meta["verified"] is True:
        atol_txt = f"atol={obp_meta['atol']:.0e}" if obp_meta["atol"] is not None else "atol=1e-6"
        diff_txt = f", max |diff|={obp_meta['max_abs_diff']:.2e}" if obp_meta["max_abs_diff"] is not None else ""
        st.markdown(
            f'<div class="status-strip status-strip-ok">obp verification: passed ({atol_txt}{diff_txt})</div>',
            unsafe_allow_html=True,
        )
    elif obp_meta["verified"] is False:
        st.markdown(
            '<div class="status-strip status-strip-warn">obp verification: mismatch detected</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-strip">obp verification: not recorded in Phase 6 report</div>',
            unsafe_allow_html=True,
        )

    if df_obd.empty:
        st.warning("No Open Bandit cross-policy OPE rows could be parsed from reports/metrics_phase_6.json")
        return

    dir_options = ["All directions"] + sorted(df_obd["direction"].unique().tolist())
    camp_options = ["All campaigns"] + sorted(df_obd["campaign"].unique().tolist())
    f1, f2, _ = st.columns([1.0, 1.0, 2.0], gap="medium")
    with f1:
        dir_choice = st.selectbox("Policy direction", options=dir_options, key="obd_direction_filter")
    with f2:
        camp_choice = st.selectbox("Campaign", options=camp_options, key="obd_campaign_filter")

    filtered = df_obd.copy()
    if dir_choice != "All directions":
        filtered = filtered[filtered["direction"] == dir_choice]
    if camp_choice != "All campaigns":
        filtered = filtered[filtered["campaign"] == camp_choice]

    obd_rows = [
        {
            "Direction": str(r["direction"]),
            "Campaign": str(r["campaign"]),
            "Estimator": str(r["estimator"]),
            "Policy value": _fmt_number(_as_float(r["policy_value"]), decimals=5),
            "Online ground truth": _fmt_number(_as_float(r["ground_truth"]), decimals=5),
            "Relative error": _fmt_number(_as_float(r["relative_error_pct"]), decimals=2, suffix="%"),
            "ESS%": _fmt_number(_as_float(r["ess_pct"]), decimals=1, suffix="%"),
            "Max weight": _fmt_number(_as_float(r["max_weight"]), decimals=1),
        }
        for _, r in filtered.iterrows()
    ]
    st.dataframe(pd.DataFrame(obd_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    _inject_css()

    cfg, cfg_err = _load_project_config()
    if cfg_err is not None or cfg is None:
        st.error(cfg_err or "Failed to load project configuration")
        st.stop()

    _render_sidebar(cfg)

    st.markdown(
        """
        <div class="app-header">
          <h1 class="app-title">Causal uplift and off-policy evaluation</h1>
          <p class="app-subtitle">Counterfactual campaign budget allocation, propensity overlap variance diagnostics, and real-world benchmark tables</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_campaign, tab_overlap, tab_benchmarks = st.tabs(
        [
            "Campaign budget allocator",
            "Propensity overlap and OPE variance",
            "Real-world benchmarks",
        ]
    )

    with tab_campaign:
        _render_tab_campaign(cfg)

    with tab_overlap:
        _render_tab_overlap()

    with tab_benchmarks:
        _render_tab_benchmarks()


if __name__ == "__main__":
    main()
