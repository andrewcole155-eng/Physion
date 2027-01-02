# app/dashboard/human_console.py
"""
Human-Centred Diabetes Digital Twin Console UI & Deterministic Interpretation Engine.
Non-clinical observational telemetry interface:
- Zero LLM dependencies (100% transparent, testable Python rules).
- Never calculates, suggests, or recommends insulin doses, medication changes, or carbohydrate intake.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

AEST_TZ = ZoneInfo("Australia/Brisbane")

# Validated CGM rate-of-change thresholds in mmol/L/min
# (Standard CGM conventions: about 0.03 mmol/L/min = about 1.8 mmol/L/hr; 0.06 = 3.6/hr; 0.11 = 6.6/hr)
ROC_SLOW_THRESHOLD = 0.025       # >= 1.5 mmol/L per hour
ROC_MODERATE_THRESHOLD = 0.060   # >= 3.6 mmol/L per hour
ROC_RAPID_THRESHOLD = 0.110      # >= 6.6 mmol/L per hour

STALE_MINUTES_WARNING = 15.0
STALE_MINUTES_UNAVAILABLE = 30.0


@dataclass
class GlucoseInterpretation:
    """Deterministic, testable output state for the primary human-centred display."""
    has_valid_glucose: bool
    glucose_mmol: Optional[float]
    kalman_mmol: Optional[float]
    roc_mmol_min: Optional[float]
    direction_arrow: str
    direction_label: str
    rate_plain_english: str
    range_status_code: str          # IN_RANGE | BELOW_RANGE | URGENT_LOW | ABOVE_RANGE | HIGH | UNKNOWN
    range_sentence: str
    freshness_minutes: Optional[float]
    latest_time_str: str
    freshness_label: str
    is_stale: bool
    is_simulated: bool
    data_source_badge: str          # REAL SENSOR DATA | SIMULATED DATA — RESEARCH MODE | DATA UNAVAILABLE | STALE SENSOR DATA
    data_source_tone: str           # real | simulated | warning | unavailable
    what_this_means_title: str
    what_this_means_body: str
    action_state_code: str          # NO_ACTION | KEEP_AN_EYE | ATTENTION_REQUIRED | DATA_UNAVAILABLE
    action_state_heading: str
    action_state_icon: str
    action_explanation: str
    next_check_guidance: str
    forecast_30m_p50: Optional[float] = None
    forecast_30m_p10: Optional[float] = None
    forecast_30m_p90: Optional[float] = None
    forecast_60m_p50: Optional[float] = None
    forecast_60m_p10: Optional[float] = None
    forecast_60m_p90: Optional[float] = None
    forecast_is_uncertain: bool = False
    warnings: List[str] = field(default_factory=list)
    # Human-Centred Redesign structured transparency & progressive disclosure fields
    sensor_connection_state: str = "Live sensor data"
    sensor_quality_label: str = "Reliable signal"
    is_unreliable_sensor: bool = False
    action_category_badge: str = "Informational observation"   # Informational observation | Monitoring reminder | Safety alert
    action_why_status: str = ""
    prediction_summary_plain: str = ""
    prediction_confidence_plain: str = ""
    technical_drivers_list: List[str] = field(default_factory=list)
    historical_context_note: str = ""
    meal_period_label: str = ""


def inject_accessible_console_css() -> None:
    """Injects accessible WCAG-AA high-contrast, low-cognitive-load typography & layout CSS (15-16px body)."""
    st.markdown(
        """
        <style>
        .hc-status-strip {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            padding: 12px 18px;
            margin-bottom: 18px;
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            font-size: 0.96rem;
            line-height: 1.5;
            color: #e6edf3;
        }
        .hc-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 11px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.90rem;
            letter-spacing: 0.01em;
        }
        .hc-badge-real { background: rgba(46, 160, 67, 0.18); color: #7ee787; border: 1px solid rgba(126, 231, 135, 0.45); }
        .hc-badge-warning { background: rgba(210, 153, 34, 0.20); color: #f2cc60; border: 1px solid rgba(242, 204, 96, 0.50); }
        .hc-badge-unavailable { background: rgba(248, 81, 73, 0.20); color: #ffa198; border: 1px solid rgba(255, 161, 152, 0.55); }
        .hc-badge-simulated { background: rgba(163, 113, 247, 0.20); color: #d2a8ff; border: 1px solid rgba(210, 168, 255, 0.50); }
        .hc-prov-tag {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 6px;
            font-size: 0.84rem;
            font-weight: 600;
            background: rgba(110, 118, 129, 0.22);
            color: #e6edf3;
            border: 1px solid rgba(139, 148, 158, 0.38);
        }
        .hc-hero-card {
            background: linear-gradient(180deg, #161b22 0%, #11161d 100%);
            border: 1px solid #30363d;
            border-radius: 16px;
            padding: 24px 28px;
            margin-bottom: 22px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
        }
        .hc-eyebrow {
            font-size: 0.88rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #b1bac4;
            margin-bottom: 8px;
        }
        .hc-glucose-row {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 18px;
            margin-bottom: 12px;
        }
        .hc-glucose-value {
            font-size: 3.85rem;
            font-weight: 800;
            line-height: 1.05;
            color: #ffffff;
            letter-spacing: -0.02em;
        }
        .hc-glucose-unit {
            font-size: 1.35rem;
            font-weight: 500;
            color: #c9d1d9;
            margin-left: 6px;
        }
        .hc-trend-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 16px;
            background: #21262d;
            border: 1px solid #484f58;
            border-radius: 999px;
            font-size: 1.15rem;
            font-weight: 700;
            color: #f0f6fc;
        }
        .hc-range-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 1.02rem;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .hc-range-in { background: rgba(46, 160, 67, 0.16); color: #7ee787; border: 1px solid rgba(126, 231, 135, 0.40); }
        .hc-range-above { background: rgba(210, 153, 34, 0.18); color: #f2cc60; border: 1px solid rgba(242, 204, 96, 0.45); }
        .hc-range-below { background: rgba(248, 81, 73, 0.20); color: #ffa198; border: 1px solid rgba(255, 161, 152, 0.55); }
        .hc-range-unknown { background: rgba(110, 118, 129, 0.20); color: #c9d1d9; border: 1px solid rgba(139, 148, 158, 0.45); }
        .hc-meta-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 18px;
            font-size: 0.98rem;
            line-height: 1.55;
            color: #d0d7de;
            margin-top: 6px;
        }
        .hc-panel {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 22px 24px;
            height: 100%;
            margin-bottom: 18px;
        }
        .hc-panel-title {
            font-size: 1.24rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 12px;
            line-height: 1.35;
        }
        .hc-panel-body {
            font-size: 1.00rem;
            line-height: 1.62;
            color: #e6edf3;
        }
        .hc-pred-box {
            margin-top: 16px;
            padding: 14px 16px;
            background: #0d1117;
            border: 1px solid #30363d;
            border-radius: 10px;
            font-size: 0.96rem;
            line-height: 1.55;
            color: #e6edf3;
        }
        .hc-action-NO_ACTION, .hc-action-ALL_STABLE { border-left: 5px solid #3fb950; }
        .hc-action-KEEP_AN_EYE, .hc-action-CHANGING_QUICKLY, .hc-action-MORE_INFO { border-left: 5px solid #d29922; }
        .hc-action-ATTENTION_REQUIRED, .hc-action-DATA_UNAVAILABLE { border-left: 5px solid #f85149; }
        .hc-action-badge {
            font-size: 1.22rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 10px;
        }
        .hc-next-check {
            margin-top: 14px;
            padding-top: 12px;
            border-top: 1px solid #30363d;
            font-size: 0.96rem;
            color: #d0d7de;
            line-height: 1.5;
        }
        .hc-section-heading {
            font-size: 1.28rem;
            font-weight: 700;
            color: #f0f6fc;
            margin-top: 26px;
            margin-bottom: 6px;
        }
        .hc-section-subtitle {
            font-size: 0.97rem;
            color: #c9d1d9;
            margin-bottom: 16px;
            line-height: 1.55;
        }
        .hc-factor-card {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
            font-size: 0.96rem;
            line-height: 1.55;
            color: #e6edf3;
        }
        .hc-factor-meta {
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px solid #21262d;
            font-size: 0.90rem;
            color: #c9d1d9;
            line-height: 1.5;
        }
        .hc-snapshot-card {
            background: #0d1117;
            border: 1px solid #30363d;
            border-radius: 16px;
            padding: 26px 30px;
            margin-bottom: 20px;
            box-shadow: 0 6px 22px rgba(0, 0, 0, 0.32);
            color: #e6edf3;
        }
        .hc-snap-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 2px;
        }
        .hc-snap-sub {
            font-size: 0.95rem;
            color: #8b949e;
            margin-bottom: 18px;
        }
        .hc-snap-sec {
            border-top: 1px solid #21262d;
            padding: 18px 0;
        }
        .hc-snap-sec:first-of-type {
            border-top: none;
            padding-top: 4px;
        }
        .hc-snap-sec:last-of-type {
            padding-bottom: 2px;
        }
        .hc-snap-num {
            font-size: 0.88rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #f0f6fc;
            margin-bottom: 10px;
        }
        .hc-snap-g-val {
            font-size: 2.35rem;
            font-weight: 700;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .hc-snap-g-in { color: #3fb950; }
        .hc-snap-g-warn { color: #d29922; }
        .hc-snap-g-low { color: #f85149; }
        .hc-snap-g-muted { color: #8b949e; }
        .hc-snap-pill {
            display: inline-block;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            line-height: 1.4;
            vertical-align: middle;
        }
        .hc-pill-green {
            background: rgba(46, 160, 67, 0.18);
            color: #56d364;
            border: 1px solid rgba(86, 211, 100, 0.35);
        }
        .hc-pill-amber {
            background: rgba(187, 128, 9, 0.20);
            color: #e3b341;
            border: 1px solid rgba(227, 179, 65, 0.38);
        }
        .hc-pill-orange {
            background: rgba(219, 109, 40, 0.22);
            color: #f0883e;
            border: 1px solid rgba(240, 136, 62, 0.42);
        }
        .hc-pill-red {
            background: rgba(248, 81, 73, 0.22);
            color: #ff7b72;
            border: 1px solid rgba(255, 123, 114, 0.45);
        }
        .hc-pill-neutral {
            background: rgba(110, 118, 129, 0.20);
            color: #c9d1d9;
            border: 1px solid rgba(139, 148, 158, 0.32);
        }
        .hc-snap-row-between {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 12px;
        }
        .hc-snap-polar-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 20px 32px;
            margin-top: 6px;
        }
        .hc-snap-metric-lbl {
            font-size: 0.92rem;
            color: #8b949e;
            margin-bottom: 4px;
        }
        .hc-snap-metric-val {
            font-size: 1.45rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 2px;
        }
        .hc-snap-metric-sub {
            font-size: 0.85rem;
            color: #8b949e;
            margin-bottom: 7px;
        }
        .hc-snap-pred-lbl {
            font-size: 0.90rem;
            color: #8b949e;
            margin-bottom: 3px;
        }
        .hc-snap-pred-val {
            font-size: 1.32rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hc-snap-pred-band {
            font-size: 0.84rem;
            color: #b1bac4;
            margin-top: 2px;
        }
        .hc-snap-footnote {
            font-size: 0.85rem;
            color: #8b949e;
            margin-top: 10px;
        }
        .hc-snap-body {
            font-size: 0.98rem;
            line-height: 1.58;
            color: #e6edf3;
        }
        @media (max-width: 768px) {
            .hc-glucose-value { font-size: 3.0rem; }
            .hc-hero-card, .hc-panel { padding: 18px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _resolve_forecasts_map(gnn_pred: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Normalizes STGNN horizon dictionaries across `horizon_forecasts_mmol`, `horizon_forecasts`, and `forecasts`."""
    if not isinstance(gnn_pred, dict):
        return {}

    raw_map: Any = None
    for k in ("horizon_forecasts_mmol", "horizon_forecasts", "forecasts", "quantiles"):
        cand = gnn_pred.get(k)
        if isinstance(cand, dict) and cand:
            raw_map = cand
            break

    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_map, dict):
        for hk, hv in raw_map.items():
            if not isinstance(hv, dict):
                continue
            hk_norm = str(hk).strip().lower().replace("min", "m")
            if hk_norm in ("15", "15m", "+15m"):
                out["15m"] = hv
            elif hk_norm in ("30", "30m", "+30m"):
                out["30m"] = hv
            elif hk_norm in ("60", "60m", "+60m"):
                out["60m"] = hv
            elif hk_norm in ("90", "90m", "+90m"):
                out["90m"] = hv
            elif hk_norm in ("120", "120m", "+120m"):
                out["120m"] = hv
            else:
                out[str(hk)] = hv

    # Flat-key fallback if a caller passes forecast_30m_mmol / p50_30m directly on gnn_pred
    if "30m" not in out and gnn_pred.get("forecast_30m_mmol") is not None:
        out["30m"] = {
            "p10_mmol": gnn_pred.get("forecast_30m_p10"),
            "p50_mmol": gnn_pred.get("forecast_30m_mmol"),
            "p90_mmol": gnn_pred.get("forecast_30m_p90"),
        }
    if "60m" not in out and gnn_pred.get("forecast_60m_mmol") is not None:
        out["60m"] = {
            "p10_mmol": gnn_pred.get("forecast_60m_p10"),
            "p50_mmol": gnn_pred.get("forecast_60m_mmol"),
            "p90_mmol": gnn_pred.get("forecast_60m_p90"),
        }
    return out


def _extract_quantile_triplet(horizon_dict: Any) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Extracts (p10, p50, p90) floats safely across both `p50` and `p50_mmol` dictionary conventions."""
    if not isinstance(horizon_dict, dict):
        return None, None, None

    def _gf(*keys: str) -> Optional[float]:
        for k in keys:
            v = horizon_dict.get(k)
            if v is not None:
                try:
                    fv = float(v)
                    if np.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    pass
        return None

    return (
        _gf("p10_mmol", "p10", "q10"),
        _gf("p50_mmol", "p50", "q50", "median"),
        _gf("p90_mmol", "p90", "q90"),
    )


def _classify_movement(roc_mmol_min: Optional[float]) -> Tuple[str, str, str]:
    """
    Maps rate of change (mmol/L/min) to (arrow, clear_status_label, plain_english_rate).
    Thresholds:
      >= 0.110 mmol/L/min (6.6 mmol/L/hr): Rising quickly / Falling quickly
      >= 0.060 mmol/L/min (3.6 mmol/L/hr): Rising / Falling (noticeable pace — never called 'steadily')
      >= 0.025 mmol/L/min (1.5 mmol/L/hr): Rising slowly / Falling slowly
      <  0.025 mmol/L/min: Stable
    """
    if roc_mmol_min is None or not np.isfinite(roc_mmol_min):
        return "?", "Trend unavailable", "Rate of change unavailable (waiting for consecutive readings)"

    per_hr = abs(roc_mmol_min) * 60.0
    per_min = abs(roc_mmol_min)
    if roc_mmol_min >= ROC_RAPID_THRESHOLD:
        return "⇈", "Rising quickly", f"Rising quickly (+{per_min:.2f} mmol/L per min · about +{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min >= ROC_MODERATE_THRESHOLD:
        return "↑", "Rising", f"Rising at a noticeable pace (+{per_min:.2f} mmol/L per min · about +{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min >= ROC_SLOW_THRESHOLD:
        return "↗", "Rising slowly", f"Rising gradually (+{per_min:.2f} mmol/L per min · about +{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min <= -ROC_RAPID_THRESHOLD:
        return "⇊", "Falling quickly", f"Falling quickly (-{per_min:.2f} mmol/L per min · about -{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min <= -ROC_MODERATE_THRESHOLD:
        return "↓", "Falling", f"Falling at a noticeable pace (-{per_min:.2f} mmol/L per min · about -{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min <= -ROC_SLOW_THRESHOLD:
        return "↘", "Falling slowly", f"Falling gradually (-{per_min:.2f} mmol/L per min · about -{per_hr:.1f} mmol/L per hour)"
    return "→", "Stable", f"Stable (minimal recent change · {roc_mmol_min:+.2f} mmol/L per min · {roc_mmol_min * 60.0:+.1f} mmol/L per hour)"


def _to_aest_datetime(ts_val: Any) -> Optional[datetime]:
    """Normalizes timestamps (naive UTC, aware UTC, aware AEST, or pandas Timestamp) to AEST."""
    if ts_val is None or (isinstance(ts_val, float) and np.isnan(ts_val)):
        return None
    try:
        if isinstance(ts_val, pd.Timestamp):
            if pd.isna(ts_val):
                return None
            dt = ts_val.to_pydatetime()
        elif isinstance(ts_val, datetime):
            dt = ts_val
        else:
            dt = pd.to_datetime(ts_val).to_pydatetime()

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(AEST_TZ)
    except Exception:
        return None


def evaluate_human_glucose_status(
    latest_glucose_mmol: Optional[float],
    latest_timestamp: Any,
    kalman_mmol: Optional[float] = None,
    roc_mmol_min: Optional[float] = None,
    data_origin: str = "PHYSICAL",
    target_low_mmol: float = 3.9,
    target_high_mmol: float = 10.0,
    urgent_low_mmol: float = 3.0,
    marked_high_mmol: float = 13.9,
    gnn_pred: Optional[Dict[str, Any]] = None,
    corr: Optional[Dict[str, Any]] = None,
    recent_points_30m: int = 6,
    now_utc: Optional[datetime] = None,
) -> GlucoseInterpretation:
    """
    Deterministic, traceable Level-1 and Level-2 glucose evaluator.
    Distinguishes actual sensor measurements from model predictions and separates:
      - Informational observations
      - Monitoring reminders
      - Safety alerts (threshold-based CGM indicators)
    Never generates insulin or carbohydrate dosing instructions.
    """
    gnn_pred = gnn_pred or {}
    corr = corr or {}
    now_ref = (
        now_utc.astimezone(timezone.utc)
        if (now_utc is not None and getattr(now_utc, "tzinfo", None) is not None)
        else (now_utc.replace(tzinfo=timezone.utc) if now_utc is not None else datetime.now(timezone.utc))
    )

    origin_u = str(data_origin or "PHYSICAL").upper()
    is_sim = any(tok in origin_u for tok in ("SIM", "SYNTH", "MOCK"))

    dt_aest = _to_aest_datetime(latest_timestamp)
    freshness_min: Optional[float] = None
    if dt_aest is not None:
        latest_time_str = dt_aest.strftime("%-I:%M %p AEST")
        freshness_min = max(0.0, (now_ref.astimezone(AEST_TZ) - dt_aest).total_seconds() / 60.0)
        if freshness_min < 2.0:
            freshness_label = "just updated, <2 min ago"
        elif freshness_min < 60.0:
            freshness_label = f"{int(round(freshness_min))} min ago"
        else:
            freshness_label = f"{freshness_min / 60.0:.1f} hours ago"
    else:
        latest_time_str = "Timestamp unavailable"
        freshness_label = "Age unknown"

    warnings: List[str] = []
    valid_g = (
        latest_glucose_mmol is not None
        and np.isfinite(float(latest_glucose_mmol))
        and 1.1 <= float(latest_glucose_mmol) <= 33.3
    )

    pred_cls = str(gnn_pred.get("predicted_class") or corr.get("classification") or "").upper()
    sensor_artifact_flagged = ("COMPRESSION" in pred_cls) or ("DROPOUT" in pred_cls) or ("FAULT" in pred_cls)
    sparse_stream = (recent_points_30m is not None and int(recent_points_30m) < 2)

    # 1. MISSING OR INVALID SENSOR DATA
    if not valid_g or dt_aest is None or (freshness_min is not None and freshness_min >= STALE_MINUTES_UNAVAILABLE):
        reason_unavail = (
            f"The latest sensor reading is {int(round(freshness_min))} minutes old (older than 30 minutes)."
            if (valid_g and freshness_min is not None and freshness_min >= STALE_MINUTES_UNAVAILABLE)
            else "No valid current glucose reading is available from your sensor stream."
        )
        warnings.append(reason_unavail + " Forward predictions are paused until fresh readings resume.")
        return GlucoseInterpretation(
            has_valid_glucose=False,
            glucose_mmol=float(latest_glucose_mmol) if (valid_g and freshness_min is not None) else None,
            kalman_mmol=None,
            roc_mmol_min=None,
            direction_arrow="—",
            direction_label="Sensor data unavailable",
            rate_plain_english="Current movement cannot be determined without fresh readings",
            range_status_code="UNKNOWN",
            range_sentence="Sensor data unavailable — current target-range status cannot be confirmed.",
            freshness_minutes=freshness_min,
            latest_time_str=latest_time_str,
            freshness_label=freshness_label,
            is_stale=True,
            is_simulated=is_sim,
            data_source_badge="SENSOR DATA UNAVAILABLE",
            data_source_tone="unavailable",
            what_this_means_title="Sensor data unavailable",
            what_this_means_body=(
                f"{reason_unavail} Physion will not display predicted glucose movement as current when live sensor observations are missing."
            ),
            action_state_code="DATA_UNAVAILABLE",
            action_state_heading="Sensor information is unreliable",
            action_state_icon="⛔",
            action_explanation=reason_unavail,
            next_check_guidance="Check your FreeStyle Libre app or blood-glucose meter directly, and follow your standard diabetes care plan if you feel unwell.",
            forecast_is_uncertain=True,
            warnings=warnings,
            sensor_connection_state="Sensor communication delayed / offline" if freshness_min else "Missing sensor readings",
            sensor_quality_label="Unavailable — predictions paused",
            is_unreliable_sensor=True,
            action_category_badge="Monitoring reminder",
            action_why_status="Triggered because no valid CGM measurement was received within the last 30 minutes.",
            prediction_summary_plain="Predicted glucose movement unavailable: waiting for fresh sensor readings.",
            prediction_confidence_plain="Unavailable while sensor data is offline or older than 30 minutes.",
        )

    g = float(latest_glucose_mmol)
    is_stale = bool(freshness_min is not None and freshness_min >= STALE_MINUTES_WARNING)
    is_unreliable = bool(is_stale or sensor_artifact_flagged or sparse_stream)

    # Extract STGNN forecasts only when sensor stream is reasonably current (<15m)
    fmap = _resolve_forecasts_map(gnn_pred)
    f30_p10, f30_p50, f30_p90 = _extract_quantile_triplet(fmap.get("30m"))
    f60_p10, f60_p50, f60_p90 = _extract_quantile_triplet(fmap.get("60m"))

    # Sanity-check unexpected STGNN jumps (>9 mmol/L in 30m or non-finite)
    unexpected_forecast = False
    if f30_p50 is not None and (not (1.5 <= f30_p50 <= 28.0) or abs(f30_p50 - g) > 8.5):
        unexpected_forecast = True

    spread_30 = round(round(f30_p90, 1) - round(f30_p10, 1), 1) if (f30_p10 is not None and f30_p90 is not None) else None
    uncertain_forecast = bool(
        is_unreliable
        or unexpected_forecast
        or (spread_30 is not None and spread_30 >= 2.6)
    )

    if is_stale:
        f30_p10 = f30_p50 = f30_p90 = f60_p10 = f60_p50 = f60_p90 = None
        warnings.append(
            f"Latest reading is {int(round(freshness_min or 16))} minutes old. Short-term predictions are hidden until live readings update."
        )
    if sensor_artifact_flagged:
        warnings.append(
            "Sudden drop pattern resembles possible physical pressure on the sensor site (compression artifact). Confirm unexpected low readings directly."
        )
    if sparse_stream and not is_stale:
        warnings.append("Fewer than 2 readings arrived in the last 30 minutes; trend speed and predictions carry wider uncertainty.")

    arrow, dir_label, rate_plain = _classify_movement(roc_mmol_min if not is_stale else None)

    # Sensor connection & quality badges
    if is_sim:
        badge_txt, badge_tone = "SIMULATED DATA — RESEARCH MODE", "simulated"
        conn_state, qual_lbl = "Simulated stream", "Synthetic test data (not a real sensor)"
    elif is_stale:
        badge_txt, badge_tone = "DELAYED SENSOR DATA", "warning"
        conn_state, qual_lbl = f"Delayed ({int(round(freshness_min or 15))}m old)", "Delayed — verify directly before acting"
    elif sensor_artifact_flagged or sparse_stream:
        badge_txt, badge_tone = "CHECK SENSOR QUALITY", "warning"
        conn_state, qual_lbl = "Connected (gaps or pressure flag)", "Potentially unreliable reading — verify if unexpected"
    else:
        badge_txt, badge_tone = "ACTUAL SENSOR DATA · LIVE", "real"
        conn_state, qual_lbl = "Live sensor data", "Reliable measurement"

    # Range classification (text + icon + code — never colour alone)
    if g < urgent_low_mmol:
        r_code = "URGENT_LOW"
        r_sent = f"Below target range — urgent low region (below {urgent_low_mmol:.1f} mmol/L; target is {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
    elif g < target_low_mmol:
        r_code = "BELOW_RANGE"
        r_sent = f"Below target range (below {target_low_mmol:.1f} mmol/L; target is {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
    elif g > marked_high_mmol:
        r_code = "HIGH"
        r_sent = f"Above target range — markedly elevated (above {marked_high_mmol:.1f} mmol/L; target is {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
    elif g > target_high_mmol:
        r_code = "ABOVE_RANGE"
        r_sent = f"Above target range (above {target_high_mmol:.1f} mmol/L; target is {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
    else:
        r_code = "IN_RANGE"
        r_sent = f"Within target range ({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."

    roc_v = float(roc_mmol_min) if (roc_mmol_min is not None and np.isfinite(roc_mmol_min) and not is_stale) else None
    rapid_move = bool(roc_v is not None and abs(roc_v) >= ROC_MODERATE_THRESHOLD)

    # Prediction plain-language summary (clearly labelled Predicted + horizon + uncertainty)
    if is_stale or f30_p50 is None:
        pred_plain = "Predicted glucose movement is paused until current sensor readings are available."
        conf_plain = "Prediction unavailable (requires fresh consecutive sensor readings)."
    elif unexpected_forecast:
        pred_plain = (
            f"Predicted (+30 min): about {f30_p50:.1f} mmol/L (flagged as an unusual model jump from current {g:.1f} mmol/L — treat with caution)."
        )
        conf_plain = "Low confidence — predicted change is unusually steep; rely on actual sensor readings."
    else:
        band30 = f" (model uncertainty band {f30_p10:.1f}–{f30_p90:.1f} mmol/L)" if (f30_p10 is not None and f30_p90 is not None) else ""
        bit60 = f" · Predicted (+60 min): about {f60_p50:.1f} mmol/L" if f60_p50 is not None else ""
        pred_plain = f"Predicted (+30 min): about {f30_p50:.1f} mmol/L{band30}{bit60}."
        if spread_30 is None:
            conf_plain = "Unquantified model uncertainty (point estimate only — not a clinically validated probability)."
        elif spread_30 < 1.4 and not is_unreliable:
            conf_plain = f"Higher model consistency (30-min 10th–90th range spans {spread_30:.1f} mmol/L; exploratory estimate, not clinical certainty)."
        elif spread_30 < 2.6 and not is_unreliable:
            conf_plain = f"Moderate model uncertainty (30-min 10th–90th range spans {spread_30:.1f} mmol/L; actual path can differ)."
        else:
            conf_plain = f"Wide model uncertainty (30-min range spans {spread_30:.1f} mmol/L) — rely primarily on your actual sensor trend."

    # Traceable 6-State Observational Action Panel Rules
    if g < target_low_mmol:
        mean_title = "Below your target range"
        mean_body = (
            f"Your actual sensor reading is {g:.1f} mmol/L ({dir_label.lower()}), which is below your {target_low_mmol:.1f} mmol/L lower target boundary."
        )
        act_code = "ATTENTION_REQUIRED"
        act_head = "Additional attention may be needed"
        act_icon = "🚨"
        act_cat = "Safety alert (threshold indicator)"
        act_why = f"Actual sensor reading ({g:.1f} mmol/L) is below your configured {target_low_mmol:.1f} mmol/L lower target threshold."
        act_exp = (
            "Do not wait on model predictions when glucose is low or if you feel symptoms of hypoglycaemia. "
            "Check how you feel, confirm with a blood-glucose meter if readings do not match symptoms, and follow your established hypoglycaemia management plan."
        )
        next_chk = "Recheck your glucose in 15 minutes in line with standard low-glucose safety guidance."
    elif is_unreliable:
        mean_title = "Sensor reading needs verification"
        mean_body = (
            f"The latest reading is {g:.1f} mmol/L ({freshness_label}), but signal freshness or sensor-pressure checks indicate reduced reliability."
        )
        act_code = "DATA_UNAVAILABLE"
        act_head = "Sensor information is unreliable"
        act_icon = "⚠️"
        act_cat = "Monitoring reminder"
        act_why = (
            f"Latest reading age is {int(round(freshness_min or 0))} min."
            if is_stale
            else "Recent readings contain gaps or a sudden drop pattern consistent with possible sensor site pressure."
        )
        act_exp = "Avoid relying on automated trend estimates until steady sensor updates return."
        next_chk = "Check your primary sensor app or a fingerstick meter if you feel unwell or notice unexpected values."
    elif roc_v is None:
        mean_title = f"{r_sent.split('(')[0].strip()}, trend speed unavailable"
        mean_body = f"Your actual glucose is {g:.1f} mmol/L, though there are not enough consecutive readings right now to confirm how fast it is moving."
        act_code = "MORE_INFO"
        act_head = "More information is required"
        act_icon = "ℹ️"
        act_cat = "Informational observation"
        act_why = "Rate of change cannot be confirmed from recent consecutive sensor points."
        act_exp = "Wait for a few additional sensor updates (or check directly if experiencing symptoms) so trend direction becomes clear."
        next_chk = "Check again in 10–15 minutes once consecutive readings arrive."
    elif (
        (g <= (target_low_mmol + 0.7) and roc_v <= -ROC_SLOW_THRESHOLD)
        or (g <= (target_low_mmol + 1.6) and roc_v <= -ROC_MODERATE_THRESHOLD)
        or (not unexpected_forecast and f30_p10 is not None and f30_p10 < target_low_mmol and roc_v <= -ROC_SLOW_THRESHOLD and g <= (target_low_mmol + 2.0))
    ):
        mean_title = "Approaching your lower target boundary"
        mean_body = f"Your actual glucose is {g:.1f} mmol/L and {dir_label.lower()} ({roc_v*60:+.1f} mmol/L/hr), moving toward your {target_low_mmol:.1f} mmol/L lower boundary."
        act_code = "ATTENTION_REQUIRED"
        act_head = "Additional attention may be needed"
        act_icon = "⚠️"
        act_cat = "Safety alert (approaching low)"
        _p10_bit = f" (30-min lower band {f30_p10:.1f} mmol/L)" if (f30_p10 is not None and f30_p10 < target_low_mmol) else ""
        act_why = f"Glucose ({g:.1f} mmol/L) is falling ({roc_v*60:+.1f} mmol/L/hr) toward your {target_low_mmol:.1f} mmol/L lower boundary{_p10_bit}."
        act_exp = "Interstitial sensor readings can lag blood glucose by 5–10 minutes during brisk drops. Pay attention to any early low-glucose symptoms and follow your personal diabetes management plan rather than waiting if you feel low."
        next_chk = "Check your glucose again within 5–10 minutes (or sooner if you feel any low-glucose symptoms)."
    elif rapid_move:
        mean_title = f"{dir_label} {'within' if r_code == 'IN_RANGE' else ('above' if 'ABOVE' in r_code or r_code == 'HIGH' else 'near')} target range"
        mean_body = (
            f"Your actual glucose is {g:.1f} mmol/L ({r_sent.lower().rstrip('.')}) and is {dir_label.lower()} at about {roc_v*60:+.1f} mmol/L per hour."
        )
        act_code = "CHANGING_QUICKLY"
        act_head = "Glucose is changing quickly"
        act_icon = "⚡"
        act_cat = "Monitoring reminder"
        act_why = f"Rate of change ({roc_v*60:+.1f} mmol/L/hr) exceeds the ±3.6 mmol/L/hr noticeable-movement threshold."
        act_exp = "Faster changes can move glucose toward your target boundaries sooner than usual, and interstitial sensor readings can lag blood glucose by 5–10 minutes during brisk shifts."
        next_chk = "Take another look in 15–20 minutes (or sooner if you feel any change)."
    elif r_code in ("ABOVE_RANGE", "HIGH"):
        mean_title = "Above your target range"
        mean_body = f"Your actual sensor reading is {g:.1f} mmol/L ({dir_label.lower()}), which is above your {target_high_mmol:.1f} mmol/L upper target."
        act_code = "ATTENTION_REQUIRED" if r_code == "HIGH" else "KEEP_AN_EYE"
        act_head = "Additional attention may be needed" if r_code == "HIGH" else "Keep an eye on this"
        act_icon = "⚠️" if r_code == "HIGH" else "👀"
        act_cat = "Safety alert (threshold indicator)" if r_code == "HIGH" else "Monitoring reminder"
        act_why = f"Actual sensor reading ({g:.1f} mmol/L) is above your {target_high_mmol:.1f} mmol/L upper target boundary."
        act_exp = "Monitor whether levels begin settling back toward target range, and refer to your personal care plan if elevated readings persist or you feel unwell."
        next_chk = "Recheck your trend over the next 20–30 minutes."
    elif (not unexpected_forecast and f30_p50 is not None and (f30_p50 < target_low_mmol or f30_p50 > target_high_mmol)) or abs(roc_v) >= ROC_SLOW_THRESHOLD:
        mean_title = f"{dir_label} within target range"
        mean_body = f"Your actual glucose ({g:.1f} mmol/L) is within your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range and is {dir_label.lower()}."
        act_code = "KEEP_AN_EYE"
        act_head = "Keep an eye on this"
        act_icon = "👀"
        act_cat = "Monitoring reminder"
        _f30_note = (
            f" and the exploratory 30-minute forecast is about {f30_p50:.1f} mmol/L"
            if f30_p50 is not None
            else ""
        )
        act_why = (
            f"Glucose is moving gradually ({roc_v*60:+.1f} mmol/L/hr){_f30_note}."
        )
        act_exp = "No immediate alarm threshold is crossed, though gentle drift is worth watching to see whether it levels off inside range."
        next_chk = "Check again in about 20–30 minutes."
    else:
        mean_title = "Stable within target range"
        mean_body = f"Your actual glucose ({g:.1f} mmol/L) is steady inside your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range."
        act_code = "NO_ACTION"
        act_head = "All looks stable"
        act_icon = "✅"
        act_cat = "Informational observation"
        act_why = f"Actual glucose ({g:.1f} mmol/L) is inside target range with minimal movement ({roc_v*60:+.1f} mmol/L/hr)."
        act_exp = "Sensor readings are current and moving minimally within your configured target boundaries."
        next_chk = "Continue routine checks as normal (or check anytime you feel different)."

    return GlucoseInterpretation(
        has_valid_glucose=True,
        glucose_mmol=g,
        kalman_mmol=kalman_mmol,
        roc_mmol_min=roc_v,
        direction_arrow=arrow,
        direction_label=dir_label,
        rate_plain_english=rate_plain,
        range_status_code=r_code,
        range_sentence=r_sent,
        freshness_minutes=freshness_min,
        latest_time_str=latest_time_str,
        freshness_label=freshness_label,
        is_stale=is_stale,
        is_simulated=is_sim,
        data_source_badge=badge_txt,
        data_source_tone=badge_tone,
        what_this_means_title=mean_title,
        what_this_means_body=mean_body,
        action_state_code=act_code,
        action_state_heading=act_head,
        action_state_icon=act_icon,
        action_explanation=act_exp,
        next_check_guidance=next_chk,
        forecast_30m_p50=f30_p50,
        forecast_30m_p10=f30_p10,
        forecast_30m_p90=f30_p90,
        forecast_60m_p50=f60_p50,
        forecast_60m_p10=f60_p10,
        forecast_60m_p90=f60_p90,
        forecast_is_uncertain=uncertain_forecast,
        warnings=warnings,
        sensor_connection_state=conn_state,
        sensor_quality_label=qual_lbl,
        is_unreliable_sensor=is_unreliable,
        action_category_badge=act_cat,
        action_why_status=act_why,
        prediction_summary_plain=pred_plain,
        prediction_confidence_plain=conf_plain,
    )


def _c1_fast_aest_x(dt_col: pd.Series) -> np.ndarray:
    """Strips tz metadata while preserving AEST wall-clock time for fast C/NumPy Plotly serialization."""
    if hasattr(dt_col.dt, "tz") and dt_col.dt.tz is not None:
        return dt_col.dt.tz_localize(None).to_numpy()
    return dt_col.to_numpy()


def _c1_fast_scalar_aest(dt_val: Any) -> Any:
    ts = pd.Timestamp(dt_val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(AEST_TZ).tz_localize(None)
    return ts.to_pydatetime()


def _c1_series_to_epoch_ns(dt_series: pd.Series) -> np.ndarray:
    return pd.to_datetime(dt_series, utc=True, errors="coerce").dt.as_unit("ns").astype("int64").to_numpy()


def _c1_scalar_to_epoch_ns(dt_val: Any) -> int:
    ts = pd.Timestamp(dt_val)
    ts = ts.tz_localize(AEST_TZ) if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.as_unit("ns").value)


def _prepare_aest_dataframe(cgm_df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of cgm_df with a clean timezone-aware `aest_dt` column sorted chronologically."""
    if cgm_df is None or cgm_df.empty:
        return pd.DataFrame()
    df = cgm_df.copy()
    if "timestamp" in df.columns:
        ts_s = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["aest_dt"] = ts_s.dt.tz_convert(AEST_TZ)
    elif "local_aest" in df.columns:
        raw_s = pd.to_datetime(df["local_aest"], errors="coerce")
        if getattr(raw_s.dt, "tz", None) is None:
            df["aest_dt"] = raw_s.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward")
        else:
            df["aest_dt"] = raw_s.dt.tz_convert(AEST_TZ)
    else:
        return pd.DataFrame()

    df["glucose_mmol"] = pd.to_numeric(df["glucose_mmol"], errors="coerce")
    df = df.dropna(subset=["aest_dt", "glucose_mmol"]).sort_values("aest_dt")
    return df



@st.cache_data(ttl=30, show_spinner=False)
def _fetch_logged_insulin_events(
    start_aest: datetime,
    end_aest: datetime,
    tenant_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Fetches logged NovoRapid, Toujeo, and Levemir doses from MetabolicEventRecord
    within [start_aest, end_aest] for plotting directly on the trajectory chart.
    """
    try:
        from app.database.sqlite import SessionLocal
        from app.models.orm import MetabolicEventRecord
    except Exception:
        return []

    start_utc_naive = start_aest.astimezone(timezone.utc).replace(tzinfo=None)
    # Pad +5m on end bound so a dose logged right now isn't missed
    end_utc_naive = (end_aest + timedelta(minutes=5)).astimezone(timezone.utc).replace(tzinfo=None)

    events_out: List[Dict[str, Any]] = []
    try:
        with SessionLocal() as db:
            q = db.query(MetabolicEventRecord).filter(
                MetabolicEventRecord.timestamp >= (start_utc_naive - timedelta(hours=12)),
            )
            if tenant_id and hasattr(MetabolicEventRecord, "tenant_id"):
                q = q.filter(MetabolicEventRecord.tenant_id == tenant_id)
            rows = q.order_by(MetabolicEventRecord.timestamp.asc()).all()

        for r in rows:
            units = getattr(r, "insulin_units", None)
            if units is None or float(units) <= 0:
                continue
            brand_raw = str(getattr(r, "insulin_brand", "") or "").upper().strip()
            kind_raw = str(getattr(r, "insulin_kind", "") or "").upper().strip()

            if "NOVO" in brand_raw or (not brand_raw and kind_raw == "RAPID"):
                brand = "NOVORAPID"
            elif "TOUJEO" in brand_raw:
                brand = "TOUJEO"
            elif "LEVEMIR" in brand_raw:
                brand = "LEVEMIR"
            else:
                continue

            ev_aest = _to_aest_datetime(getattr(r, "timestamp", None))
            if ev_aest is None:
                continue
            if ev_aest < start_aest or ev_aest > (end_aest + timedelta(minutes=10)):
                continue

            events_out.append(
                {
                    "aest_dt": ev_aest,
                    "brand": brand,
                    "units": float(units),
                    "notes": str(getattr(r, "notes", "") or getattr(r, "note", "") or "").strip(),
                }
            )
    except Exception:
        return []

    return events_out


def _build_human_trajectory_figure(
    window_df: pd.DataFrame,
    interp: GlucoseInterpretation,
    gnn_pred: dict,
    target_low: float = 3.9,
    target_high: float = 10.0,
    insulin_events: Optional[List[Dict[str, Any]]] = None,
) -> go.Figure:
    """Builds the high-contrast glucose trajectory & forecast Plotly figure (vectorized, lean JSON, [ns]-safe)."""
    fig = go.Figure()

    fig.add_hrect(
        y0=target_low,
        y1=target_high,
        fillcolor="rgba(46, 160, 67, 0.13)",
        line_width=0,
        annotation_text=f"Configured Target Range ({target_low:.1f}–{target_high:.1f} mmol/L)",
        annotation_position="top left",
        annotation_font=dict(size=13, color="#7ee787"),
    )
    fig.add_hline(y=target_high, line_dash="dash", line_color="#e3b341", line_width=1.5)
    fig.add_hline(y=target_low, line_dash="dash", line_color="#ff7b72", line_width=1.5)
    fig.add_hline(y=3.0, line_dash="dot", line_color="#f85149", line_width=1.2)

    y_max = 15.5
    if not window_df.empty:
        g_numeric = window_df["glucose_mmol"].to_numpy(dtype=float)
        max_obs = float(np.nanmax(g_numeric)) if np.isfinite(g_numeric).any() else 14.0
        y_max = max(14.5, min(26.0, max_obs + 2.0))
        x_times = _c1_fast_aest_x(window_df["aest_dt"])
        ScatterCls = go.Scattergl if len(window_df) > 2500 else go.Scatter

        # 1. BLUE: Actual sensor readings
        fig.add_trace(
            ScatterCls(
                x=x_times,
                y=g_numeric,
                mode="lines+markers",
                name="Actual sensor readings (Blue)",
                line=dict(color="#58a6ff", width=2.2),
                marker=dict(size=5, color="#58a6ff"),
                hovertemplate="<b>Actual sensor reading</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
            )
        )

        # 2. GREEN: Vectorized Smoothed Kalman trend (zero Python iterrows()!)
        kal_col = next(
            (c for c in ("kalman_glucose_mmol", "kalman_mmol", "kalman_filtered") if c in window_df.columns and window_df[c].notna().any()),
            None,
        )
        if kal_col is not None:
            kal_arr = pd.to_numeric(window_df[kal_col], errors="coerce").to_numpy(dtype=float)
            ts_ns_all = _c1_series_to_epoch_ns(window_df["aest_dt"])
            valid_idx = np.flatnonzero(np.isfinite(kal_arr))
            if len(valid_idx) >= 2:
                # Find consecutive valid Kalman points > 360s (6 min) apart in vectorized NumPy
                dt_sec = np.diff(ts_ns_all[valid_idx]) / 1e9
                gap_pos = valid_idx[1:][dt_sec > 360.0]
                if len(gap_pos) > 0:
                    kal_x_obj = x_times.astype(object)
                    ins_x = x_times[gap_pos]
                    kal_segments_x = np.insert(kal_x_obj, gap_pos, ins_x).tolist()
                    kal_segments_y = np.insert(kal_arr, gap_pos, np.nan)
                else:
                    kal_segments_x = x_times
                    kal_segments_y = kal_arr
            else:
                kal_segments_x = x_times
                kal_segments_y = kal_arr

            fig.add_trace(
                ScatterCls(
                    x=kal_segments_x,
                    y=kal_segments_y,
                    mode="lines",
                    connectgaps=False,
                    name="Smoothed glucose trend (Green)",
                    line=dict(color="#3fb950", width=3.0),
                    hovertemplate="<b>Smoothed glucose trend</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
                )
            )

        last_row = window_df.iloc[-1]
        last_t = _c1_fast_scalar_aest(last_row["aest_dt"])
        last_g = float(g_numeric[-1])

        fig.add_trace(
            go.Scatter(
                x=[last_t],
                y=[last_g],
                mode="markers+text",
                name="Current glucose reading",
                text=[f"Now: {last_g:.1f} {interp.direction_arrow}"],
                textposition="top center",
                textfont=dict(size=13, color="#ffffff"),
                marker=dict(size=13, color="#ffffff", line=dict(width=3, color="#58a6ff")),
                hovertemplate=f"<b>Current reading ({interp.direction_label})</b><br>%{{x|%I:%M %p}}: <b>{last_g:.1f} mmol/L</b><extra></extra>",
            )
        )

        # 3. PURPLE + SHADED AREA: Forecast cone
        f_map_fig = _resolve_forecasts_map(gnn_pred)
        kal_anchor = float(interp.kalman_mmol) if (interp.kalman_mmol is not None and np.isfinite(interp.kalman_mmol)) else last_g
        pts_t = [last_t]
        pts_p10, pts_p50, pts_p90 = [kal_anchor], [kal_anchor], [kal_anchor]
        for h_min in (15, 30, 60):
            p10, p50, p90 = _extract_quantile_triplet(f_map_fig.get(f"{h_min}m"))
            if p50 is not None:
                pts_t.append(last_t + timedelta(minutes=h_min))
                pts_p50.append(p50)
                pts_p10.append(p10 if p10 is not None else p50)
                pts_p90.append(p90 if p90 is not None else p50)

        if len(pts_t) > 1:
            fig.add_trace(
                go.Scatter(
                    x=pts_t + pts_t[::-1],
                    y=pts_p90 + pts_p10[::-1],
                    fill="toself",
                    fillcolor="rgba(188, 140, 255, 0.20)",
                    line=dict(color="rgba(188, 140, 255, 0.0)"),
                    name="Model prediction uncertainty (Shaded)",
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=pts_t,
                    y=pts_p50,
                    mode="lines+markers",
                    name="Predicted glucose trajectory (Purple)",
                    line=dict(color="#d2a8ff", width=3.0, dash="dot"),
                    marker=dict(size=8, color="#d2a8ff", symbol="diamond"),
                    hovertemplate="<b>Estimated trajectory (model estimate)</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
                )
            )

    # 4. VECTORIZED LOGGED INSULIN NOTIFICATIONS (0 add_vline layout shapes + [ns]-safe timestamp interpolation)
    if insulin_events and not window_df.empty:
        brand_styles = {
            "NOVORAPID": {"label": "Logged NovoRapid (Amber ▼)", "short": "NR", "color": "#ffa657", "symbol": "triangle-down", "y_offset": 0.65, "text_pos": "top center"},
            "TOUJEO": {"label": "Logged Toujeo (Cyan ◆)", "short": "Toujeo", "color": "#39c5cf", "symbol": "diamond", "y_offset": 0.85, "text_pos": "top center"},
            "LEVEMIR": {"label": "Logged Levemir (Pink ■)", "short": "Levemir", "color": "#f778ba", "symbol": "square", "y_offset": -0.85, "text_pos": "bottom center"},
        }
        ts_numeric = _c1_series_to_epoch_ns(window_df["aest_dt"])
        g_numeric = window_df["glucose_mmol"].to_numpy(dtype=float)

        grouped: Dict[str, List[Dict[str, Any]]] = {"NOVORAPID": [], "TOUJEO": [], "LEVEMIR": []}
        vline_xs_by_brand: Dict[str, List[Any]] = {"NOVORAPID": [], "TOUJEO": [], "LEVEMIR": []}

        for ev in insulin_events:
            b = ev.get("brand", "")
            if b not in grouped:
                continue
            ev_ns = _c1_scalar_to_epoch_ns(ev["aest_dt"])
            g_at_ev = float(np.interp(ev_ns, ts_numeric, g_numeric))
            ev_copy = dict(ev)
            ev_copy["g_anchor"] = g_at_ev
            ev_copy["naive_dt"] = _c1_fast_scalar_aest(ev["aest_dt"])
            grouped[b].append(ev_copy)
            vline_xs_by_brand[b].extend([ev_copy["naive_dt"], ev_copy["naive_dt"], None])

        for b_key in ("NOVORAPID", "TOUJEO", "LEVEMIR"):
            v_xs = vline_xs_by_brand[b_key]
            if v_xs:
                n_seg = len(v_xs) // 3
                fig.add_trace(
                    go.Scatter(
                        x=v_xs,
                        y=[2.0, y_max, None] * n_seg,
                        mode="lines",
                        line=dict(color=brand_styles[b_key]["color"], width=1.2, dash="dot"),
                        opacity=0.45,
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

            evs = grouped[b_key]
            if not evs:
                continue
            st_cfg = brand_styles[b_key]
            xs = [e["naive_dt"] for e in evs]
            ys = [max(2.4, e["g_anchor"] + st_cfg["y_offset"]) for e in evs]
            labels, hovers = [], []
            for e in evs:
                u_val = e["units"]
                u_str = f"{u_val:.0f}U" if abs(u_val - round(u_val)) < 1e-6 else f"{u_val:.1f}U"
                labels.append(f"{u_str} {st_cfg['short']}")
                t_fmt = e["aest_dt"].strftime("%-I:%M %p")
                note_line = f"<br>Note: {e['notes']}" if e.get("notes") else ""
                hovers.append(
                    f"<b>💉 Logged {b_key.title()}: {u_str}</b>"
                    f"<br>Logged time: {t_fmt} AEST"
                    f"<br>Sensor glucose near dose: {e['g_anchor']:.1f} mmol/L"
                    f"{note_line}"
                )

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+text",
                    name=st_cfg["label"],
                    text=labels,
                    textposition=st_cfg["text_pos"],
                    textfont=dict(size=12, color=st_cfg["color"]),
                    customdata=hovers,
                    marker=dict(size=13, color=st_cfg["color"], symbol=st_cfg["symbol"], line=dict(width=1.5, color="#0d1117")),
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=430,
        margin=dict(l=55, r=45, t=35, b=55),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=14, color="#e6edf3"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=13, color="#e6edf3"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title=dict(text="Time of Day (AEST)", font=dict(size=14, color="#c9d1d9")),
            tickfont=dict(size=13, color="#c9d1d9"),
            tickformat="%-I:%M %p",
            gridcolor="rgba(240, 246, 252, 0.08)",
            showline=True,
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text="Glucose (mmol/L)", font=dict(size=14, color="#c9d1d9")),
            tickfont=dict(size=13, color="#c9d1d9"),
            range=[2.0, y_max],
            dtick=2.0,
            gridcolor="rgba(240, 246, 252, 0.08)",
            showline=True,
            linecolor="#30363d",
        ),
        hovermode="x unified",
    )
    return fig


def _estimate_sensor_completeness_pct(df_period: pd.DataFrame, elapsed_minutes: float) -> Tuple[float, str]:
    """
    Estimates percentage of time covered by CGM readings without inventing data.
    Accounts for both 1-minute live polling and 5/15-minute historical Libre memory intervals
    by measuring timeline coverage (each reading covers up to a 15-minute Libre memory window).
    """
    if df_period.empty or elapsed_minutes <= 0:
        return 0.0, "No readings recorded yet in this period"

    times = df_period["aest_dt"].sort_values()
    if len(times) == 1:
        cov_min = min(elapsed_minutes, 15.0)
    else:
        diffs_min = times.diff().dt.total_seconds().div(60.0).dropna()
        # Any gap <= 16 minutes represents continuous Libre sensor coverage; larger gaps reduce completeness
        covered_gaps = diffs_min.clip(upper=15.5).sum()
        cov_min = min(elapsed_minutes, float(covered_gaps) + 5.0)

    pct = float(np.clip((cov_min / elapsed_minutes) * 100.0, 0.0, 100.0))
    if pct >= 90.0:
        note = "Near-continuous sensor coverage"
    elif pct >= 70.0:
        note = "Good sensor coverage with minor gaps"
    else:
        note = "Partial sensor coverage — treat percentages as preliminary"
    return pct, note



def _render_inline_svg_sparkline(
    values: List[float],
    color: str = "#58a6ff",
    width: int = 260,
    height: int = 42,
    now_idx: Optional[int] = None,
    ref_bands: Optional[Tuple[float, float]] = None,
    footer_left: str = "",
    footer_right: str = "",
) -> str:
    """Renders a zero-dependency inline SVG sparkline (solid history + dashed future projection) for dark HTML cards."""
    clean = [float(v) if (v is not None and np.isfinite(v)) else 0.0 for v in values]
    if len(clean) < 2:
        return ""

    vmin, vmax = min(clean), max(clean)
    if ref_bands is not None:
        vmin = min(vmin, ref_bands[0])
        vmax = max(vmax, ref_bands[1])
    span = (vmax - vmin) if (vmax - vmin) > 1e-6 else 1.0
    pad_x, pad_y = 4.0, 5.0
    usable_w = width - 2 * pad_x
    usable_h = height - 2 * pad_y

    # When values are completely flat at 0, draw flat baseline near bottom
    all_zero = max(abs(v) for v in clean) < 1e-6
    pts: List[Tuple[float, float]] = []
    for i, v in enumerate(clean):
        x = pad_x + (i / (len(clean) - 1)) * usable_w
        if all_zero:
            y = height - pad_y
        else:
            y = (height - pad_y) - ((v - vmin) / span) * usable_h
        pts.append((x, y))

    ref_svg = ""
    if ref_bands is not None and not all_zero:
        y_lo = (height - pad_y) - ((ref_bands[0] - vmin) / span) * usable_h
        y_hi = (height - pad_y) - ((ref_bands[1] - vmin) / span) * usable_h
        ref_svg = (
            f'<rect x="{pad_x:.1f}" y="{min(y_lo, y_hi):.1f}" width="{usable_w:.1f}" '
            f'height="{max(1.5, abs(y_lo - y_hi)):.1f}" fill="#2ea043" fill-opacity="0.13"/>'
        )

    if now_idx is not None and 0 < now_idx < len(pts) - 1:
        past_pts = pts[: now_idx + 1]
        fut_pts = pts[now_idx:]
        past_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in past_pts)
        fut_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in fut_pts)
        area_str = (
            f"{past_pts[0][0]:.1f},{height - 2:.1f} "
            + past_str
            + f" {past_pts[-1][0]:.1f},{height - 2:.1f}"
        )
        nx, ny = pts[now_idx]
        curves_svg = (
            f'<polygon points="{area_str}" fill="{color}" fill-opacity="0.16"/>'
            f'<polyline fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" points="{past_str}"/>'
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" stroke-dasharray="3,3" stroke-opacity="0.82" stroke-linecap="round" points="{fut_str}"/>'
            f'<line x1="{nx:.1f}" y1="2" x2="{nx:.1f}" y2="{height - 1}" stroke="#c9d1d9" stroke-width="1" stroke-dasharray="2,2" opacity="0.55"/>'
            f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="3.3" fill="{color}" stroke="#0d1117" stroke-width="1.3"/>'
        )
    else:
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        area_str = f"{pts[0][0]:.1f},{height - 2:.1f} " + pts_str + f" {pts[-1][0]:.1f},{height - 2:.1f}"
        lx, ly = pts[-1]
        curves_svg = (
            f'<polygon points="{area_str}" fill="{color}" fill-opacity="0.15"/>'
            f'<polyline fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" points="{pts_str}"/>'
            f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.1" fill="{color}" stroke="#0d1117" stroke-width="1.3"/>'
        )

    footer_html = ""
    if footer_left or footer_right:
        footer_html = (
            f'<div style="display:flex; justify-content:space-between; font-size:0.76rem; color:#8b949e; margin-top:1px; margin-bottom:3px;">'
            f'<span>{footer_left}</span><span>{footer_right}</span>'
            f'</div>'
        )

    return (
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" style="margin-top:8px; display:block; overflow:visible;">'
        f'{ref_svg}{curves_svg}</svg>{footer_html}'
    )


@st.cache_data(ttl=30, show_spinner=False)
def _compute_pk_sparkline_series(
    now_utc: datetime,
    tenant_id: Optional[str] = None,
    fallback_novo: float = 0.0,
    fallback_carb: float = 0.0,
    fallback_bg: float = 0.69,
) -> Dict[str, Any]:
    """Evaluates active NovoRapid IOB, Basal U/hr, and Carb g/min from -4h to +2h at 5-minute resolution."""
    grid_offsets_min = list(range(-240, 125, 5))  # 73 points; index 48 == Now (0m)
    now_idx = grid_offsets_min.index(0)
    novo_series: List[float] = []
    carb_series: List[float] = []
    basal_series: List[float] = []

    try:
        from app.config.settings import settings
        from app.database.sqlite import SessionLocal
        from app.ml.physion_inference import _compute_logged_novorapid_and_carbs_at
        from app.models.orm import MetabolicEventRecord
        from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr

        cutoff = (now_utc - timedelta(hours=30)).replace(tzinfo=None)
        with SessionLocal() as db:
            q = db.query(MetabolicEventRecord).filter(MetabolicEventRecord.timestamp >= cutoff)
            if tenant_id and hasattr(MetabolicEventRecord, "tenant_id"):
                q = q.filter(MetabolicEventRecord.tenant_id == tenant_id)
            events = q.all()

        from app.ml.physion_inference import _safe_fetch_thermal_context
        _vf = float(_safe_fetch_thermal_context().get("vasodilation_factor", 1.0))
        for off_m in grid_offsets_min:
            t_eval = now_utc + timedelta(minutes=off_m)
            n_val, c_val = _compute_logged_novorapid_and_carbs_at(t_eval, events, vasodilation_factor=_vf)
            t_r, l_r = compute_scheduled_basal_rates_u_hr(
                t_eval,
                toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
                levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
            )
            novo_series.append(float(n_val or 0.0))
            carb_series.append(float(c_val or 0.0))
            basal_series.append(round(float(t_r or 0.0), 3) + round(float(l_r or 0.0), 3))
    except Exception:
        novo_series = [fallback_novo for _ in grid_offsets_min]
        carb_series = [fallback_carb for _ in grid_offsets_min]
        basal_series = [fallback_bg for _ in grid_offsets_min]

    return {
        "now_idx": now_idx,
        "novo": novo_series,
        "carb": carb_series,
        "basal": basal_series,
        "novo_plus1h": novo_series[min(len(novo_series) - 1, now_idx + 12)],
        "carb_plus1h": carb_series[min(len(carb_series) - 1, now_idx + 12)],
    }


def _compute_perf_subwindow_sparklines(
    df_all: pd.DataFrame,
    perf_df: pd.DataFrame,
    period_choice: str,
    latest_anchor: datetime,
    target_low: float,
    target_high: float,
) -> Dict[str, Any]:
    """Computes chronological sub-bucket sparkline arrays and prior-period deltas for Glucose Performance Summary."""
    result: Dict[str, Any] = {
        "tir_chart": [], "tbr_chart": [], "tar_chart": [], "med_chart": [], "cv_chart": [],
        "d_tir": None, "d_tbr": None, "d_tar": None, "d_med": None, "d_cv": None,
        "delta_suffix": "",
    }
    if perf_df.empty or len(perf_df) < 4:
        return result

    if period_choice == "Last 6 hours":
        freq = "30min"
        prior_df = df_all[
            (df_all["aest_dt"] >= (latest_anchor - timedelta(hours=12)))
            & (df_all["aest_dt"] < (latest_anchor - timedelta(hours=6)))
        ]
        result["delta_suffix"] = "vs prior 6h"
    elif period_choice == "Last 24 hours":
        freq = "2h"
        prior_df = df_all[
            (df_all["aest_dt"] >= (latest_anchor - timedelta(hours=48)))
            & (df_all["aest_dt"] < (latest_anchor - timedelta(hours=24)))
        ]
        result["delta_suffix"] = "vs prior 24h"
    else:
        span_h = max(1.0, (perf_df["aest_dt"].max() - perf_df["aest_dt"].min()).total_seconds() / 3600.0)
        freq = "1D" if span_h >= 72.0 else "4h"
        prior_df = pd.DataFrame()
        result["delta_suffix"] = ""

    tmp = perf_df.set_index("aest_dt").sort_index()
    for _, grp in tmp.resample(freq):
        g = grp["glucose_mmol"].dropna()
        if len(g) < 2:
            continue
        m_val = float(g.mean())
        result["tir_chart"].append(round(float(((g >= target_low) & (g <= target_high)).mean() * 100.0), 1))
        result["tbr_chart"].append(round(float((g < target_low).mean() * 100.0), 1))
        result["tar_chart"].append(round(float((g > target_high).mean() * 100.0), 1))
        result["med_chart"].append(round(float(g.median()), 2))
        result["cv_chart"].append(round(float((g.std(ddof=0) / m_val) * 100.0) if m_val > 0 else 0.0, 1))

    if not prior_df.empty and len(prior_df) >= 10:
        gp = prior_df["glucose_mmol"].dropna()
        gc = perf_df["glucose_mmol"].dropna()
        if len(gp) >= 10 and len(gc) >= 4:
            mp, mc = float(gp.mean()), float(gc.mean())
            result["d_tir"] = float(((gc >= target_low) & (gc <= target_high)).mean() * 100.0) - float(((gp >= target_low) & (gp <= target_high)).mean() * 100.0)
            result["d_tbr"] = float((gc < target_low).mean() * 100.0) - float((gp < target_low).mean() * 100.0)
            result["d_tar"] = float((gc > target_high).mean() * 100.0) - float((gp > target_high).mean() * 100.0)
            result["d_med"] = float(gc.median()) - float(gp.median())
            cv_p = (float(gp.std(ddof=0)) / mp * 100.0) if mp > 0 else 0.0
            cv_c = (float(gc.std(ddof=0)) / mc * 100.0) if mc > 0 else 0.0
            result["d_cv"] = cv_c - cv_p

    return result



def _classify_aest_meal_period(dt_aest: datetime) -> Tuple[str, str]:
    """Maps current AEST clock time to user-defined meal period + circadian physiology note."""
    hr = dt_aest.hour + dt_aest.minute / 60.0
    if 4.0 <= hr <= 9.0:
        return (
            "☀️ Breakfast Window (4–9 AM)",
            "Morning cortisol & hepatic glucose release (NODE-09) typically add mild upward resistance in this window.",
        )
    if 11.0 <= hr <= 14.0:
        return (
            "🌤️ Lunch Window (11 AM–2 PM)",
            "Midday period — historically your Afternoon (12–6 PM) block carries the highest post-meal >10 mmol/L exposure.",
        )
    if 17.0 <= hr <= 20.0:
        return (
            "🌙 Dinner Window (5–8 PM)",
            "Evening meal period — watch delayed high-fat/protein tails and evening NovoRapid stacking before your 9 PM dip window.",
        )
    if 0.0 <= hr < 4.0:
        return (
            "🌌 Overnight Fasting Window (12–4 AM)",
            "Basal-dominated window (NODE-05 Toujeo + NODE-06 Levemir); sudden isolated drops can also reflect sensor arm pressure (NODE-10).",
        )
    return (
        "🍎 Between-Meal / Snack Window",
        "Transition window — active bolus tails (NODE-04) and late meal digestion (NODE-03) dominate movement.",
    )


def _compute_upcoming_hour_historical_habit(
    window_df: pd.DataFrame,
    now_aest: datetime,
) -> Tuple[Optional[float], Optional[float], int]:
    """Computes multi-day historical median (p50) and low-cushion (p25) for [now .. now+60m] time-of-day."""
    if window_df is None or window_df.empty or "aest_dt" not in window_df.columns:
        return None, None, 0
    now_m = now_aest.hour * 60 + now_aest.minute
    mins = window_df["aest_dt"].dt.hour * 60 + window_df["aest_dt"].dt.minute
    diff = (mins - now_m) % 1440
    sub = window_df[(diff >= 0) & (diff <= 75)]
    n_days = int(sub["aest_dt"].dt.date.nunique()) if not sub.empty else 0
    if len(sub) < 12 or n_days < 2:
        return None, None, n_days
    g = sub["glucose_mmol"].dropna().to_numpy(dtype=float)
    return float(np.percentile(g, 50)), float(np.percentile(g, 25)), n_days


def _enrich_interpretation_with_pk_and_forecast(
    interp: GlucoseInterpretation,
    novo_u: float,
    rem_carbs_g: float,
    carb_gm: float,
    window_df: pd.DataFrame,
    gnn_pred: Optional[dict] = None,
    wear_h: float = 72.0,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> None:
    """
    Human-Centred Level-2 & Level-3 PK/Forecast Synthesizer:
    - Translates logged meal carbs & logged NovoRapid estimates into everyday language for Level 2
      (removing NODE-XX codes, hardcoded 1:10g negative-insulin subtraction, and unlabelled med 13.0 strings).
    - Preserves full NODE-01..15 technical driver diagnostics and sample-disclosed historical time-of-day
      context inside interp.technical_drivers_list and interp.historical_context_note for Level 3.
    """
    if not interp.has_valid_glucose or interp.is_stale or interp.glucose_mmol is None:
        return

    gnn_pred = gnn_pred or {}
    g_now = float(interp.glucose_mmol)
    roc = float(interp.roc_mmol_min or 0.0)
    roc_hr = roc * 60.0

    now_aest = (
        window_df["aest_dt"].iloc[-1].to_pydatetime()
        if (window_df is not None and not window_df.empty and "aest_dt" in window_df.columns)
        else datetime.now(timezone.utc).astimezone(AEST_TZ)
    )
    period_label, period_phys_note = _classify_aest_meal_period(now_aest)
    interp.meal_period_label = period_label

    # Historical clock comparison — kept strictly separate from predicted trajectory, with units & sample-day count!
    hist_p50, hist_p25, hist_days = _compute_upcoming_hour_historical_habit(window_df, now_aest)
    if hist_p50 is not None and hist_p25 is not None:
        maturity_tag = f"across {hist_days} recorded days" if hist_days >= 5 else f"preliminary sample — only {hist_days} recorded days"
        interp.historical_context_note = (
            f"Past readings at this time of day ({period_label.split('(')[0].strip()}, +1 hr window {maturity_tag}): "
            f"historical median {hist_p50:.1f} mmol/L (25th percentile {hist_p25:.1f} mmol/L). "
            "This reflects past recorded days, not today's live prediction."
        )

    # Plain-English Level 2 Meal & Insulin Context (zero NODE-XX jargon, zero uncalibrated 1:10g net subtraction)
    plain_pk_sentences: List[str] = []
    has_active_ins = novo_u >= 0.35
    has_active_carbs = rem_carbs_g >= 5.0 or carb_gm >= 0.08

    if has_active_ins and has_active_carbs:
        plain_pk_sentences.append(
            f"Rapid-acting insulin from an earlier logged dose may still be working (estimated about {novo_u:.2f} U remaining) "
            f"while your body continues absorbing carbohydrates from a logged meal (estimated about {rem_carbs_g:.0f} g still digesting)."
        )
    elif has_active_ins:
        plain_pk_sentences.append(
            f"Rapid-acting insulin from an earlier logged dose is estimated to still be active (about {novo_u:.2f} U remaining; population model estimate), "
            "with little or no logged meal carbohydrate remaining."
        )
    elif has_active_carbs:
        plain_pk_sentences.append(
            f"Carbohydrates from a recently logged meal are estimated to be absorbing (about {rem_carbs_g:.0f} g remaining), "
            "with minimal active rapid-acting insulin logged."
        )

    if wear_h >= 312.0:
        plain_pk_sentences.append(
            f"Your sensor is in its final wear days (Day {wear_h/24.0:.1f} of 15), when readings can occasionally show slightly wider drift."
        )

    if plain_pk_sentences:
        interp.what_this_means_body = interp.what_this_means_body.rstrip() + " " + " ".join(plain_pk_sentences)

    # Escalate observational monitoring reminder transparently if notable active insulin is present near lower-mid range without carbs
    if g_now >= target_low and g_now <= 5.4 and novo_u >= 1.2 and rem_carbs_g < 8.0 and roc_hr <= 0.3:
        if interp.action_state_code == "NO_ACTION":
            interp.action_state_code = "KEEP_AN_EYE"
            interp.action_state_heading = "Keep an eye on this"
            interp.action_state_icon = "👀"
            interp.action_category_badge = "Monitoring reminder"
            interp.action_why_status = (
                f"Estimated active rapid insulin (about {novo_u:.2f} U from logs) is present while glucose is {g_now:.1f} mmol/L with minimal logged carbs remaining."
            )
            interp.action_explanation = (
                "Remaining rapid-acting insulin from an earlier logged dose may continue pulling glucose downward over the next 60–90 minutes."
            )
            interp.next_check_guidance = "Check your glucose trend again in 15–20 minutes."
    elif novo_u >= 3.0 and interp.action_state_code == "NO_ACTION":
        interp.action_state_code = "KEEP_AN_EYE"
        interp.action_state_heading = "Keep an eye on this"
        interp.action_state_icon = "👀"
        interp.action_category_badge = "Monitoring reminder"
        interp.action_why_status = (
            f"Substantial rapid-acting insulin is estimated active (about {novo_u:.2f} U from logged doses) while glucose is {g_now:.1f} mmol/L."
        )
        interp.action_explanation = (
            "A larger active rapid-acting insulin tail can shift glucose over the next 1–3 hours, even when the current reading appears steady."
        )
        interp.next_check_guidance = "Check your glucose trend again in 20–30 minutes (or sooner if you feel any change)."

    # Preserve complete technical NODE-01..15 diagnostics cleanly for Level 3 ("Explore your physiological insights")
    therm = gnn_pred.get("ambient_thermal") or {}
    vaso_amb = float(therm.get("vasodilation_factor", 1.0) or 1.0)
    t_app = float(therm.get("apparent_temp_c", 24.5) or 24.5)
    tech_list: List[str] = [f"Time-of-day window: {period_label} — {period_phys_note}"]
    if has_active_carbs:
        tech_list.append(
            f"NODE-03 (Enteric Carb Absorption — Derived estimate): about {rem_carbs_g:.0f} g remaining ({carb_gm:.2f} g/min appearance rate from logged meals)."
        )
    if has_active_ins:
        tech_list.append(
            f"NODE-04 (NovoRapid PK — Derived estimate): about {novo_u:.2f} U estimated active IOB from logged bolus events."
        )
    if interp.forecast_30m_p50 is not None:
        tech_list.append(
            f"NODE-02/11 (STGNN Vascular & Kinematic State — Model prediction): Current velocity {roc_hr:+.1f} mmol/L/hr vs +30m median {interp.forecast_30m_p50:.1f} mmol/L."
        )
    tech_list.append(
        f"NODE-12 (Ambient Brisbane Thermal Context — Measured weather + Exploratory PK prior): {t_app:.1f} °C feels-like (ambient model factor ×{vaso_amb:.2f})."
    )
    tech_list.append(
        f"NODE-10 (Biosensor Wear — Actual telemetry): {wear_h:.1f} / 360.0 hours (Day {wear_h/24.0:.1f} of 15)."
    )
    interp.technical_drivers_list = tech_list


@st.cache_data(ttl=60, max_entries=16, show_spinner=False)
def _cached_c1_trajectory_fig(
    fp: str,
    _window_df: pd.DataFrame,
    _interp: GlucoseInterpretation,
    _gnn_pred: dict,
    target_low: float,
    target_high: float,
    _insulin_events: Any,
) -> go.Figure:
    return _build_human_trajectory_figure(
        window_df=_window_df,
        interp=_interp,
        gnn_pred=_gnn_pred,
        target_low=target_low,
        target_high=target_high,
        insulin_events=_insulin_events,
    )


@st.cache_data(ttl=30, max_entries=16, show_spinner=False)
def _cached_c1_polar_intel(
    g_round: float,
    roc_round: float,
    novo_round: float,
    carbs_round: float,
    f30_round: float,
    target_low: float,
    target_high: float,
) -> Any:
    from app.ml.polar_glycemic_intelligence import evaluate_polar_glycemic_intelligence
    return evaluate_polar_glycemic_intelligence(
        glucose_mmol=g_round,
        roc_mmol_min=roc_round,
        novo_iob_u=novo_round,
        rem_carbs_g=carbs_round,
        forecast_30m_p50=f30_round,
        target_low=target_low,
        target_high=target_high,
    )


@st.cache_data(ttl=60, max_entries=16, show_spinner=False)
def _cached_c1_polar_hr_df(start_iso: str, end_iso: str) -> pd.DataFrame:
    from app.ml.polar_glycemic_intelligence import fetch_polar_continuous_hr_aest
    return fetch_polar_continuous_hr_aest(pd.Timestamp(start_iso).to_pydatetime(), pd.Timestamp(end_iso).to_pydatetime())


def _overlay_polar_hr_on_trajectory_fig(fig: go.Figure, hr_df: pd.DataFrame) -> go.Figure:
    """Adds connected smartwatch 5-minute optical Heart Rate onto a cleanly scaled secondary right y-axis."""
    fig_out = go.Figure(fig)
    if hr_df is None or hr_df.empty:
        return fig_out
    x_hr = _c1_fast_aest_x(hr_df["aest_dt"])
    y_hr = hr_df["hr_bpm"].to_numpy(dtype=float)
    valid = y_hr[np.isfinite(y_hr)]
    if valid.size == 0:
        return fig_out

    hr_lo = max(30.0, float(np.floor((np.min(valid) - 10.0) / 10.0) * 10.0))
    hr_hi = max(hr_lo + 40.0, float(np.ceil((np.max(valid) + 15.0) / 10.0) * 10.0))
    dtick = 10.0 if (hr_hi - hr_lo) <= 70.0 else 20.0

    fig_out.add_trace(
        go.Scatter(
            x=x_hr,
            y=y_hr,
            yaxis="y2",
            mode="lines",
            name="⌚ Smartwatch Heart Rate (bpm)",
            line=dict(color="rgba(255, 123, 114, 0.78)", width=2.0, shape="spline", smoothing=0.5),
            hovertemplate="<b>⌚ Smartwatch Heart Rate</b><br>%{x|%I:%M %p}: <b>%{y:.0f} bpm</b><extra></extra>",
        )
    )
    fig_out.update_layout(
        margin=dict(l=55, r=62, t=35, b=55),
        yaxis2=dict(
            title=dict(text="Smartwatch HR (bpm)", font=dict(size=12.5, color="#ffa198")),
            tickfont=dict(size=11.5, color="#ffa198"),
            overlaying="y",
            side="right",
            range=[hr_lo, hr_hi],
            dtick=dtick,
            showgrid=False,
            zeroline=False,
        ),
    )
    return fig_out


def _render_polar_tailwinds_vs_headwinds_panel(p_intel: Any) -> None:
    """
    Human-Centred Smartwatch Context Renderer: 'What might be influencing your glucose?'
    Uses plain-English scannable cards and adapts cleanly when only one side has active factors.
    """
    import html as _html

    def _clean_brand(txt: Any) -> str:
        t = str(txt or "")
        for a, b in (
            ("Polar Vantage M3", "connected smartwatch"),
            ("Polar Sleep Plus Stages", "smartwatch sleep tracking"),
            ("Polar Flow", "connected smartwatch"),
            ("Polar Elixir", "smartwatch biosensor"),
            ("Polar ", "smartwatch "),
        ):
            t = t.replace(a, b)
        return _html.escape(t)

    st.markdown(
        '<div class="hc-section-heading">What might be influencing your glucose?</div>',
        unsafe_allow_html=True,
    )
    if not getattr(p_intel, "is_connected", False):
        st.info(
            "⌚ **Smartwatch signals currently unavailable:** No synced smartwatch heart-rate, activity, "
            "HRV, sleep, or wrist-temperature readings were found. Glucose tracking continues normally without wearable context."
        )
        return

    st.markdown(
        f'<div class="hc-section-subtitle" style="font-size:0.98rem; line-height:1.55; color:#c9d1d9; margin-bottom:14px;">'
        f'Live context from your connected smartwatch (<strong style="color:#f0f6fc;">{_clean_brand(p_intel.summary_pill)}</strong>). '
        f'<strong>How to read this section:</strong> These cards highlight daily movement, sleep, or recovery patterns happening alongside your glucose. '
        f'They are <em>helpful background clues</em>, not proven causes of a rise or drop.'
        f'</div>',
        unsafe_allow_html=True,
    )

    def _draw_readable_factor_card(f_item: Any, icon_prefix: str, accent_border: str, badge_bg: str, badge_fg: str, badge_txt: str) -> None:
        card_html = (
            f'<div class="hc-factor-card" style="border-left:4px solid {accent_border}; padding:18px 20px; margin-bottom:14px;">'
            f'<div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">'
            f'<div style="font-weight:700; font-size:1.08rem; color:#ffffff;">{icon_prefix} {_clean_brand(f_item.title)}</div>'
            f'<span style="background:{badge_bg}; color:{badge_fg}; border:1px solid {accent_border}; border-radius:999px; padding:2px 10px; font-size:0.80rem; font-weight:600;">{badge_txt}</span>'
            f'</div>'
            f'<div style="font-size:0.98rem; line-height:1.58; color:#e6edf3; margin-bottom:14px;">{_clean_brand(f_item.explanation)}</div>'
            f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:10px; background:rgba(255,255,255,0.03); border:1px solid #30363d; border-radius:10px; padding:12px 14px; font-size:0.90rem; line-height:1.45;">'
            f'<div><div style="color:#8b949e; font-size:0.80rem; text-transform:uppercase; font-weight:600; margin-bottom:2px;">Smartwatch reading</div><div style="color:#ffffff; font-weight:600;">{_clean_brand(f_item.actual_value_str)}</div></div>'
            f'<div><div style="color:#8b949e; font-size:0.80rem; text-transform:uppercase; font-weight:600; margin-bottom:2px;">Compared with usual</div><div style="color:#e6edf3;">{_clean_brand(f_item.baseline_status)}</div></div>'
            f'<div><div style="color:#8b949e; font-size:0.80rem; text-transform:uppercase; font-weight:600; margin-bottom:2px;">Source &amp; confidence</div><div style="color:#c9d1d9;">{_clean_brand(f_item.reliability_status)} · {_clean_brand(f_item.evidence_level)}</div></div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

    sup_list = getattr(p_intel, "supportive_factors", None) or getattr(p_intel, "tailwinds", [])
    mon_list = getattr(p_intel, "monitoring_factors", None) or getattr(p_intel, "headwinds", [])

    if not sup_list and mon_list:
        st.markdown(
            '<div style="background:rgba(110,118,129,0.12); border:1px solid #30363d; border-radius:10px; padding:10px 14px; margin-bottom:14px; font-size:0.92rem; color:#c9d1d9;">'
            '✅ <strong>Supportive smartwatch signals:</strong> No standout extra activity or sleep-recovery boost is active right now.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### 🔍 Smartwatch factors worth keeping in mind")
        if len(mon_list) >= 2:
            cols = st.columns(2, gap="medium")
            for idx, item in enumerate(mon_list):
                with cols[idx % 2]:
                    _draw_readable_factor_card(item, "🔍", "#f0883e", "rgba(219,109,40,0.18)", "#f0883e", "Worth monitoring")
        else:
            _draw_readable_factor_card(mon_list[0], "🔍", "#f0883e", "rgba(219,109,40,0.18)", "#f0883e", "Worth monitoring")
        return

    if sup_list and not mon_list:
        st.markdown(
            '<div style="background:rgba(46,160,67,0.14); border:1px solid rgba(126,231,135,0.38); border-radius:10px; padding:10px 14px; margin-bottom:14px; font-size:0.92rem; color:#7ee787;">'
            '✓ <strong>Factors worth monitoring:</strong> All clear — no elevated heart-rate, active-insulin overlap, HRV strain, or disrupted-sleep flags are active.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### ✅ Potentially supportive smartwatch factors")
        if len(sup_list) >= 2:
            cols = st.columns(2, gap="medium")
            for idx, item in enumerate(sup_list):
                with cols[idx % 2]:
                    _draw_readable_factor_card(item, "✅", "#3fb950", "rgba(46,160,67,0.18)", "#56d364", "Supportive context")
        else:
            _draw_readable_factor_card(sup_list[0], "✅", "#3fb950", "rgba(46,160,67,0.18)", "#56d364", "Supportive context")
        return

    col_sup, col_mon = st.columns(2, gap="medium")
    with col_sup:
        st.markdown("##### ✅ Potentially supportive factors")
        for item in sup_list:
            _draw_readable_factor_card(item, "✅", "#3fb950", "rgba(46,160,67,0.18)", "#56d364", "Supportive context")
    with col_mon:
        st.markdown("##### 🔍 Factors worth monitoring")
        if mon_list:
            for item in mon_list:
                _draw_readable_factor_card(item, "🔍", "#f0883e", "rgba(219,109,40,0.18)", "#f0883e", "Worth monitoring")
        else:
            st.caption("✓ No smartwatch factors require extra monitoring right now.")


def _render_health_snapshot_overview(
    interp: GlucoseInterpretation,
    p_intel: Any,
    target_low: float,
    target_high: float,
) -> None:
    """Renders the unified 5-section 'Your health snapshot' card in Console 1."""
    import html as _html

    # --- Section 1: YOUR GLUCOSE RIGHT NOW ---
    g_display = (
        f"{interp.glucose_mmol:.1f} mmol/L"
        if (interp.has_valid_glucose and interp.glucose_mmol is not None)
        else "— mmol/L"
    )
    if interp.range_status_code == "IN_RANGE":
        g_cls, r_lbl, r_pill = "hc-snap-g-in", "Within range", "hc-pill-green"
    elif interp.range_status_code == "ABOVE_RANGE":
        g_cls, r_lbl, r_pill = "hc-snap-g-warn", "Above range", "hc-pill-amber"
    elif interp.range_status_code == "HIGH":
        g_cls, r_lbl, r_pill = "hc-snap-g-low", "Markedly elevated", "hc-pill-orange"
    elif interp.range_status_code == "BELOW_RANGE":
        g_cls, r_lbl, r_pill = "hc-snap-g-low", "Below range", "hc-pill-red"
    elif interp.range_status_code == "URGENT_LOW":
        g_cls, r_lbl, r_pill = "hc-snap-g-low", "Urgent low", "hc-pill-red"
    else:
        g_cls, r_lbl, r_pill = "hc-snap-g-muted", "Unavailable", "hc-pill-neutral"

    if interp.roc_mmol_min is not None and np.isfinite(interp.roc_mmol_min) and not interp.is_unreliable_sensor:
        roc_str = f"{interp.roc_mmol_min*60:+.1f} mmol/L per hour ({interp.roc_mmol_min:+.2f}/min)"
    else:
        roc_str = "Rate unavailable"

    arrow_color = (
        "#f0883e"
        if interp.direction_arrow in ("↗", "↑", "⇈", "↘", "↓", "⇊")
        else "#7ee787"
    )
    src_line = (
        f"Source: {'Simulated stream' if interp.data_source_tone == 'simulated' else 'Live CGM measurement'} "
        f"· {interp.latest_time_str} ({interp.freshness_label})"
    )

    # --- Section 2: WHERE YOUR GLUCOSE IS HEADING ---
    if interp.is_unreliable_sensor or interp.forecast_30m_p50 is None:
        pred30_val = "Paused"
        pred30_band = "Waiting for fresh readings"
    else:
        pred30_val = f"About {interp.forecast_30m_p50:.1f} mmol/L"
        pred30_band = (
            f"Likely range: {interp.forecast_30m_p10:.1f}–{interp.forecast_30m_p90:.1f} mmol/L"
            if (interp.forecast_30m_p10 is not None and interp.forecast_30m_p90 is not None)
            else "Point estimate"
        )

    if interp.is_unreliable_sensor or interp.forecast_60m_p50 is None:
        pred60_val = "Paused"
        pred60_band = "Waiting for fresh readings"
    else:
        pred60_val = f"About {interp.forecast_60m_p50:.1f} mmol/L"
        pred60_band = (
            f"Likely range: {interp.forecast_60m_p10:.1f}–{interp.forecast_60m_p90:.1f} mmol/L"
            if (interp.forecast_60m_p10 is not None and interp.forecast_60m_p90 is not None)
            else "60-min median estimate"
        )

    pred_foot = _html.escape(
        interp.prediction_confidence_plain
        or "Digital twin estimate, with uncertainty indicated."
    )

    # --- Section 3: YOUR POLAR SMARTWATCH INSIGHTS ---
    p_conn = bool(getattr(p_intel, "is_connected", False))
    steps = getattr(p_intel, "steps_today", None) if p_conn else None
    sleep_sc = getattr(p_intel, "sleep_score", None) if p_conn else None
    hrv_ms = getattr(p_intel, "hrv_rmssd_ms", None) if p_conn else None
    skin_c = getattr(p_intel, "skin_temp_c", None) if p_conn else None

    mon_titles = " ".join(
        getattr(c, "title", "").lower()
        for c in (getattr(p_intel, "monitoring_factors", None) or [])
    )

    if steps is not None:
        act_val = f"{int(steps):,}"
        if "high daily activity" in mon_titles:
            act_pill_cls, act_pill_txt = "hc-pill-orange", "Worth monitoring"
        elif steps >= 12000:
            act_pill_cls, act_pill_txt = "hc-pill-green", "High activity"
        elif steps >= 6500:
            act_pill_cls, act_pill_txt = "hc-pill-green", "Active day"
        else:
            act_pill_cls, act_pill_txt = "hc-pill-neutral", "Light activity"
    else:
        act_val, act_pill_cls, act_pill_txt = "—", "hc-pill-neutral", "Unavailable"

    if sleep_sc is not None:
        slp_val = f"{int(round(sleep_sc))}/100"
        if sleep_sc < 70:
            slp_pill_cls, slp_pill_txt = "hc-pill-orange", "Worth monitoring"
        else:
            slp_pill_cls, slp_pill_txt = "hc-pill-green", "Restorative"
    else:
        slp_val, slp_pill_cls, slp_pill_txt = "—", "hc-pill-neutral", "Not synced"

    if hrv_ms is not None:
        hrv_val = f"{hrv_ms:.0f} ms"
        hrv_pill_cls = "hc-pill-orange" if "hrv" in mon_titles else "hc-pill-neutral"
        hrv_pill_txt = "Worth monitoring" if "hrv" in mon_titles else "Observational"
    else:
        hrv_val, hrv_pill_cls, hrv_pill_txt = "—", "hc-pill-neutral", "Observational"

    if skin_c is not None:
        tmp_val = f"{skin_c:.1f}°C"
        tmp_pill_cls, tmp_pill_txt = "hc-pill-neutral", "Context signal"
    else:
        tmp_val, tmp_pill_cls, tmp_pill_txt = "—", "hc-pill-neutral", "Context signal"

    # --- Section 4: WHAT DOES THIS MEAN TOGETHER? ---
    polar_notes = []
    if steps is not None:
        if "high daily activity" in mon_titles:
            polar_notes.append(f"high daily physical activity ({int(steps):,} steps, which can heighten insulin sensitivity)")
        elif steps >= 10000:
            polar_notes.append(f"elevated physical activity ({int(steps):,} steps)")
    if sleep_sc is not None and sleep_sc < 70:
        polar_notes.append(f"shorter or disrupted sleep ({int(round(sleep_sc))}/100)")
    if hrv_ms is not None and not polar_notes:
        polar_notes.append(f"HRV recovery telemetry ({hrv_ms:.0f} ms)")

    polar_sentence = ""
    if p_conn and polar_notes and not getattr(p_intel, "level2_plain_context", ""):
        polar_sentence = (
            f" Your smartwatch data also shows {' and '.join(polar_notes)} worth considering alongside your glucose trend."
        )

    together_p1 = _html.escape(f"{interp.what_this_means_body.strip()}{polar_sentence}")
    together_p2 = (
        "These wearable signals provide additional observational context, "
        "but do not establish that activity, sleep, or recovery directly caused the glucose movement."
    )

    # --- Section 5: WHAT SHOULD YOU DO NOW? ---
    ac = interp.action_state_code
    if ac == "NO_ACTION":
        act_pill_cls, act_pill_lbl = "hc-pill-green", "All stable"
    elif ac == "KEEP_AN_EYE":
        act_pill_cls, act_pill_lbl = "hc-pill-orange", "Keep monitoring"
    elif ac == "CHANGING_QUICKLY":
        act_pill_cls, act_pill_lbl = "hc-pill-orange", "Changing quickly"
    elif ac == "ATTENTION_REQUIRED":
        act_pill_cls, act_pill_lbl = "hc-pill-red", "Attention needed"
    else:
        act_pill_cls, act_pill_lbl = "hc-pill-amber", _html.escape(interp.action_state_heading)

    why_clean = _html.escape(interp.action_why_status.strip())
    exp_clean = _html.escape(interp.action_explanation.strip())
    nxt_clean = _html.escape(interp.next_check_guidance.strip())

    _isee_obj = st.session_state.get("_c1_isee_result")
    try:
        from app.dashboard.human_sensitivity_panel import (
            build_snapshot_section6_html as _build_sec6,
            build_unified_section5_guidance_html as _build_sec5_cue,
            render_sensitivity_details_expander as _render_isee_exp,
        )
        _sec6_html = _build_sec6(_isee_obj)
        _sec5_isee_cue_html = _build_sec5_cue(interp, p_intel, _isee_obj, target_low, target_high)
    except Exception:
        _sec6_html = ""
        _sec5_isee_cue_html = ""
        _render_isee_exp = None

    _snap_html = (
        f"""<div class="hc-snapshot-card" role="region" aria-label="Your health snapshot">
<div class="hc-snap-title">Your health snapshot</div>
<div class="hc-snap-sub">Live glucose and smartwatch insights · Target range {target_low:.1f}–{target_high:.1f} mmol/L</div>
<div class="hc-snap-sec">
<div class="hc-snap-num">1. YOUR GLUCOSE RIGHT NOW</div>
<div style="display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin-bottom:8px;">
<span class="hc-snap-g-val {g_cls}">{g_display}</span>
<span class="hc-snap-pill {r_pill}">{r_lbl}</span>
</div>
<div class="hc-snap-row-between" style="margin-bottom:6px;">
<div style="font-size:1.05rem; font-weight:600; color:#ffffff;">
<span style="color:{arrow_color}; margin-right:6px;">{interp.direction_arrow}</span>{_html.escape(interp.direction_label)}
</div>
<div style="font-size:0.98rem; color:#c9d1d9; font-variant-numeric:tabular-nums;">
{_html.escape(roc_str)}
</div>
</div>
<div class="hc-snap-footnote" style="margin-top:2px;">{_html.escape(src_line)}</div>
</div>
<div class="hc-snap-sec">
<div class="hc-snap-num">2. WHERE YOUR GLUCOSE IS HEADING</div>
<div class="hc-snap-row-between" style="align-items:flex-start;">
<div>
<div class="hc-snap-pred-lbl">30-minute prediction</div>
<div class="hc-snap-pred-val">{_html.escape(pred30_val)}</div>
<div class="hc-snap-pred-band">{_html.escape(pred30_band)}</div>
</div>
<div style="text-align:right;">
<div class="hc-snap-pred-lbl">60-minute prediction</div>
<div class="hc-snap-pred-val">{_html.escape(pred60_val)}</div>
<div class="hc-snap-pred-band">{_html.escape(pred60_band)}</div>
</div>
</div>
<div class="hc-snap-footnote">Digital twin estimate · {pred_foot}</div>
</div>
<div class="hc-snap-sec">
<div class="hc-snap-num">3. YOUR SMARTWATCH INSIGHTS</div>
<div class="hc-snap-polar-grid">
<div>
<div class="hc-snap-metric-lbl">👣 Activity</div>
<div class="hc-snap-metric-val">{act_val}</div>
<div class="hc-snap-metric-sub">Steps today</div>
<span class="hc-snap-pill {act_pill_cls}">{act_pill_txt}</span>
</div>
<div>
<div class="hc-snap-metric-lbl">🌙 Sleep</div>
<div class="hc-snap-metric-val">{slp_val}</div>
<div class="hc-snap-metric-sub">Sleep score</div>
<span class="hc-snap-pill {slp_pill_cls}">{slp_pill_txt}</span>
</div>
<div>
<div class="hc-snap-metric-lbl">🤍 HRV</div>
<div class="hc-snap-metric-val">{hrv_val}</div>
<div class="hc-snap-metric-sub">Recovery indicator</div>
<span class="hc-snap-pill {hrv_pill_cls}">{hrv_pill_txt}</span>
</div>
<div>
<div class="hc-snap-metric-lbl">🌡️ Wrist temperature</div>
<div class="hc-snap-metric-val">{tmp_val}</div>
<div class="hc-snap-metric-sub">Wearable measurement</div>
<span class="hc-snap-pill {tmp_pill_cls}">{tmp_pill_txt}</span>
</div>
</div>
</div>
<div class="hc-snap-sec">
<div class="hc-snap-num">4. WHAT DOES THIS MEAN TOGETHER?</div>
<div class="hc-snap-body" style="margin-bottom:10px;">{together_p1}</div>
<div class="hc-snap-body" style="color:#b1bac4; font-size:0.92rem;">{together_p2}</div>
</div>
<div class="hc-snap-sec">
<div class="hc-snap-num">5. WHAT SHOULD YOU DO NOW?</div>
<div style="margin-bottom:10px;">
<span class="hc-snap-pill {act_pill_cls}">{act_pill_lbl}</span>
</div>
<div class="hc-snap-body" style="margin-bottom:6px;">{why_clean} {exp_clean}</div>
{_sec5_isee_cue_html}<div class="hc-snap-body" style="font-weight:600; color:#f0f6fc;">Next check: {nxt_clean}</div>
<div class="hc-snap-footnote">Observational companion using live sensor &amp; wearable telemetry — never for insulin or carb dosing decisions.</div>
</div>
{_sec6_html}</div>"""
    )
    st.markdown(_snap_html, unsafe_allow_html=True)
    if _isee_obj is not None and _render_isee_exp is not None:
        _render_isee_exp(_isee_obj)


def render_human_centred_console1(
    latest_row: Any,
    cgm_df: pd.DataFrame,
    wear_h: float,
    gnn_pred: dict,
    corr: dict,
    local_scope: dict,
) -> None:
    """
    Main human-centred Console 1 renderer following the 8-step logical reading order:
    1. Current glucose & freshness
    2. Glucose direction and movement
    3. What does this mean?
    4. Do I need to do anything?
    5. Recent glucose graph (3h / 6h / 12h / 24h)
    6. Your Glucose Today
    7. Insulin & carbohydrate activity overview
    8. Advanced intelligence & sensor diagnostics (expandable)
    """
    inject_accessible_console_css()

    target_low = 3.9
    target_high = 10.0

    df_all = _prepare_aest_dataframe(cgm_df)

    # Extract latest values safely
    latest_dict = dict(latest_row) if hasattr(latest_row, "keys") else {}
    g_now: Optional[float] = None
    if latest_dict.get("glucose_mmol") is not None:
        try:
            g_now = float(latest_dict["glucose_mmol"])
        except (TypeError, ValueError):
            g_now = None
    elif not df_all.empty:
        g_now = float(df_all.iloc[-1]["glucose_mmol"])

    kalman_val: Optional[float] = None
    for k_name in ("kalman_glucose", "kalman_mmol", "kalman_val"):
        if local_scope.get(k_name) is not None:
            try:
                kalman_val = float(local_scope[k_name])
                break
            except (TypeError, ValueError):
                pass
    if kalman_val is None and latest_dict.get("kalman_glucose_mmol") is not None:
        try:
            kalman_val = float(latest_dict["kalman_glucose_mmol"])
        except (TypeError, ValueError):
            pass

    roc_min: Optional[float] = None
    for r_name in ("kalman_roc", "roc_val"):
        if local_scope.get(r_name) is not None:
            try:
                roc_min = float(local_scope[r_name])
                break
            except (TypeError, ValueError):
                pass
    if roc_min is None:
        for col_r in ("kalman_roc", "rate_of_change_mmol_min"):
            if latest_dict.get(col_r) is not None:
                try:
                    roc_min = float(latest_dict[col_r])
                    break
                except (TypeError, ValueError):
                    pass

    latest_ts = None
    if not df_all.empty:
        latest_ts = df_all.iloc[-1]["aest_dt"]
    elif latest_dict.get("timestamp") is not None:
        latest_ts = latest_dict.get("timestamp")

    data_origin = str(
        latest_dict.get("data_origin")
        or (df_all.iloc[-1]["data_origin"] if (not df_all.empty and "data_origin" in df_all.columns) else "PHYSICAL")
    )

    now_aest = datetime.now(timezone.utc).astimezone(AEST_TZ)
    recent_30m_count = (
        int((df_all["aest_dt"] >= (now_aest - timedelta(minutes=30))).sum())
        if not df_all.empty
        else 0
    )

    interp = evaluate_human_glucose_status(
        latest_glucose_mmol=g_now,
        latest_timestamp=latest_ts,
        kalman_mmol=kalman_val,
        roc_mmol_min=roc_min,
        data_origin=data_origin,
        target_low_mmol=target_low,
        target_high_mmol=target_high,
        gnn_pred=gnn_pred,
        corr=corr,
        recent_points_30m=recent_30m_count,
    )

    # Resolve authoritative active NovoRapid & Carbs before rendering Level 2 so explanations are complete & jargon-free
    try:
        from app.dashboard.shared_interpretation import resolve_authoritative_meal_and_insulin_pk as _early_pk_fn
        _early_pk = _early_pk_fn(local_scope=local_scope)
        _early_novo_u = float(_early_pk["novo_iob_u"])
        _early_carb_gm = float(_early_pk["carb_rate_g_min"])
        _early_rem_carbs = float(_early_pk["remaining_carbs_g"])
    except Exception:
        _early_novo_u = float(local_scope.get("novo_iob") or 0.0)
        _early_carb_gm = 0.0
        _early_rem_carbs = 0.0

    _enrich_interpretation_with_pk_and_forecast(
        interp=interp,
        novo_u=_early_novo_u,
        rem_carbs_g=_early_rem_carbs,
        carb_gm=_early_carb_gm,
        window_df=df_all,
        gnn_pred=gnn_pred,
        wear_h=wear_h,
        target_low=target_low,
        target_high=target_high,
    )

    _p_intel = _cached_c1_polar_intel(
        round(float(g_now or 6.0), 1),
        round(float(roc_min or 0.0), 3),
        round(float(_early_novo_u), 2),
        round(float(_early_rem_carbs), 1),
        round(float(interp.forecast_30m_p50 if interp.forecast_30m_p50 is not None else (g_now or 6.0)), 1),
        target_low,
        target_high,
    )
    if getattr(_p_intel, "is_connected", False) and not interp.is_unreliable_sensor and interp.has_valid_glucose:
        if getattr(_p_intel, "level2_plain_context", "") and _p_intel.level2_plain_context not in interp.what_this_means_body:
            interp.what_this_means_body = f"{interp.what_this_means_body.rstrip()} {_p_intel.level2_plain_context}"
        if _p_intel.escalate_to_monitor and interp.action_state_code == "NO_ACTION":
            interp.action_state_code = "KEEP_AN_EYE"
            interp.action_state_icon = "👀"
            interp.action_state_heading = "Keep an eye on this"
            interp.action_category_badge = "Monitoring reminder"
            interp.action_why_status = "Elevated heart rate overlaps with estimated active rapid insulin."
            interp.next_check_guidance = "Recheck your glucose trend in 15 minutes while movement and active insulin overlap."

    # ==========================================================================
    # LEVEL 1 — IMMEDIATE GLUCOSE AWARENESS & SENSOR RELIABILITY BAR
    # ==========================================================================
    badge_cls = f"hc-badge hc-badge-{interp.data_source_tone}"
    badge_dot = "🟢" if interp.data_source_tone == "real" else ("🧪" if interp.data_source_tone == "simulated" else ("⛔" if interp.data_source_tone == "unavailable" else "⚠️"))
    st.markdown(
        f"""
        <div class="hc-status-strip" role="status" aria-label="Sensor connection, reading age, and target range">
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:12px;">
                <span class="{badge_cls}">{badge_dot} {interp.data_source_badge}</span>
                <span><strong>Connection:</strong> {interp.sensor_connection_state}</span>
                <span>·</span>
                <span><strong>Latest reading:</strong> {interp.latest_time_str} ({interp.freshness_label})</span>
                <span>·</span>
                <span><strong>Reliability:</strong> {interp.sensor_quality_label}</span>
            </div>
            <div>
                <span>Configured Target Range: <strong>{target_low:.1f}–{target_high:.1f} mmol/L</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for w_msg in interp.warnings:
        st.warning(f"⚠️ **Sensor & Data Quality Notice:** {w_msg}")

    _render_health_snapshot_overview(
        interp=interp,
        p_intel=_p_intel,
        target_low=target_low,
        target_high=target_high,
    )

    with st.expander("⌚ View detailed smartwatch signal context & confidence", expanded=False):
        _render_polar_tailwinds_vs_headwinds_panel(_p_intel)

    # ==========================================================================
    # LEVEL 3 — PROGRESSIVE DISCLOSURE: EXPLORE YOUR PHYSIOLOGICAL INSIGHTS
    # ==========================================================================
    with st.expander("🧭 Explore your physiological insights (Predicted trajectory graph, active insulin & meal context, daily patterns & STGNN diagnostics)", expanded=False):
        if interp.technical_drivers_list or interp.historical_context_note:
            with st.expander("🔬 Technical model drivers & historical time-of-day comparison (NODE-01..15)", expanded=False):
                for _td in interp.technical_drivers_list:
                    st.markdown(f"- {_td}")
                if interp.historical_context_note:
                    st.caption(f"📅 **Historical clock comparison:** {interp.historical_context_note}")

        # 5. REDESIGNED RECENT GLUCOSE GRAPH
        st.markdown('<div class="hc-section-heading">Actual Sensor Glucose & Predicted Trajectory</div>', unsafe_allow_html=True)
        st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Where your glucose has actually been over the past few hours, how logged insulin doses line up with climbs or drops, and where the model estimates you are heading over the next 60 minutes.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Stay inside the <strong>green shaded target band (3.9–10.0 mmol/L)</strong>. Follow the <strong>blue dots and green curve</strong> up to the glowing <strong>Now</strong> dot for your real sensor history. To the right of Now, the <strong>purple dotted line</strong> shows the most likely path and the <strong>purple shaded fan</strong> shows uncertainty (a wider fan means less certainty — rely on your live sensor trend). <strong>Amber triangles (▼)</strong> mark logged rapid insulin doses.</div></div>", unsafe_allow_html=True)

        _w_col1, _w_col2 = st.columns([2.6, 1.4])
        with _w_col1:
            win_choice = st.radio(
                "Time window to display:",
                options=["Last 3 hours", "Last 6 hours", "Last 12 hours", "Last 24 hours"],
                index=1,
                horizontal=True,
                key="hc_graph_window_hours",
            )
        with _w_col2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            _show_polar_hr_overlay = st.checkbox(
                "⌚ Overlay Smartwatch 5-min Heart Rate (BPM)",
                value=False,
                key="hc_overlay_polar_hr",
            )
        hours_map = {"Last 3 hours": 3, "Last 6 hours": 6, "Last 12 hours": 12, "Last 24 hours": 24}
        sel_hours = hours_map[win_choice]

        if not df_all.empty:
            anchor_end = df_all["aest_dt"].max()
            window_df = df_all[df_all["aest_dt"] >= (anchor_end - timedelta(hours=sel_hours))].copy()
        else:
            window_df = df_all

        active_tenant_id = local_scope.get("active_tenant") or local_scope.get("tenant_id")
        if not window_df.empty:
            _win_start = anchor_end - timedelta(hours=sel_hours)
            _logged_ins_events = _fetch_logged_insulin_events(
                start_aest=_win_start,
                end_aest=anchor_end,
                tenant_id=active_tenant_id,
            )
        else:
            _logged_ins_events = []

        _c1_fp = f"{len(window_df)}|{window_df['glucose_mmol'].iloc[-1] if not window_df.empty else 0}|{interp.forecast_30m_p50}|{len(_logged_ins_events)}|{target_low}|{target_high}"
        fig = _cached_c1_trajectory_fig(
            _c1_fp,
            window_df,
            interp,
            gnn_pred,
            target_low,
            target_high,
            _logged_ins_events,
        )
        if _show_polar_hr_overlay and not window_df.empty:
            _hr_df = _cached_c1_polar_hr_df(_win_start.isoformat(), anchor_end.isoformat())
            if _hr_df is not None and not _hr_df.empty:
                fig = _overlay_polar_hr_on_trajectory_fig(fig, _hr_df)
            else:
                st.caption("⌚ No smartwatch 5-min heart-rate readings found in the selected time window.")
        st.plotly_chart(fig, width="stretch")

        with st.expander("📖 How to read the lines and shaded areas on this graph", expanded=False):
            st.markdown(
                "- **🔵 BLUE (Actual sensor readings):** Direct glucose measurements recorded by your CGM sensor.\n"
                "- **🟢 GREEN (Smoothed glucose trend):** Gently filtered trend line that reduces brief minute-to-minute sensor jitter.\n"
                "- **🟣 PURPLE DOTTED (Predicted glucose trajectory):** The digital-twin model's estimated path over the next 15 to 60 minutes (an estimate, never an actual sensor measurement).\n"
                "- **🟪 SHADED PURPLE AREA (Model prediction uncertainty):** The likely range around the model's short-term estimate — wider shading means lower certainty.\n"
                f"- **🟩 GREEN BAND ({target_low:.1f}–{target_high:.1f} mmol/L):** Your configured target glucose range.\n"
                "- **🔶 AMBER ▼ / 🔷 CYAN ◆ / 🌸 PINK ■ (Logged insulin doses):** Marks each time you logged **NovoRapid** (`NR`), **Toujeo**, or **Levemir** inside the selected time window (hover over any marker to see exact time, units, and notes)."
            )

        # 6. YOUR GLUCOSE TODAY (Midnight AEST -> Now)
        st.markdown('<div class="hc-section-heading">Your Glucose Today</div>', unsafe_allow_html=True)
        midnight_today = now_aest.replace(hour=0, minute=0, second=0, microsecond=0)
        elapsed_today_min = max(1.0, (now_aest - midnight_today).total_seconds() / 60.0)
        today_df = df_all[df_all["aest_dt"] >= midnight_today].copy() if not df_all.empty else pd.DataFrame()

        st.markdown(
            f'<div class="hc-section-subtitle">Daily overview since 12:00 AM AEST today ({now_aest.strftime("%A, %-d %B %Y")}).</div>',
            unsafe_allow_html=True,
        )

        if today_df.empty:
            st.info("No sensor readings have been recorded since midnight AEST today yet.")
        else:
            g_today = today_df["glucose_mmol"]
            n_today = int(len(g_today))
            t_in = float(((g_today >= target_low) & (g_today <= target_high)).mean() * 100.0)
            t_below = float((g_today < target_low).mean() * 100.0)
            t_above = float((g_today > target_high).mean() * 100.0)

            idx_max = g_today.idxmax()
            idx_min = g_today.idxmin()
            hi_val = float(today_df.loc[idx_max, "glucose_mmol"])
            hi_time = today_df.loc[idx_max, "aest_dt"].strftime("%-I:%M %p")
            lo_val = float(today_df.loc[idx_min, "glucose_mmol"])
            lo_time = today_df.loc[idx_min, "aest_dt"].strftime("%-I:%M %p")

            comp_pct, comp_note = _estimate_sensor_completeness_pct(today_df, elapsed_today_min)

            if n_today >= 4:
                first_med = float(g_today.iloc[: max(1, n_today // 3)].median())
                last_med = float(g_today.iloc[-max(1, n_today // 3) :].median())
                diff_today = last_med - first_med
                if diff_today > 1.2:
                    overall_trend_today = "Trending higher than earlier today"
                elif diff_today < -1.2:
                    overall_trend_today = "Trending lower than earlier today"
                else:
                    overall_trend_today = "Fairly balanced overall compared with earlier today"
            else:
                overall_trend_today = "Too few readings today to summarize an overall daily trend"

            _today_resampled = (
                today_df.set_index("aest_dt")["glucose_mmol"].resample("15min").median().dropna().tolist()
                if len(today_df) >= 4 else today_df["glucose_mmol"].tolist()
            )
            _today_svg = _render_inline_svg_sparkline(
                _today_resampled,
                color="#3fb950",
                height=34,
                ref_bands=(target_low, target_high),
                footer_left="12 AM",
                footer_right="Now",
            )
            td1, td2, td3, td4 = st.columns(4)
            with td1:
                st.markdown(
                    f"""
                    <div class="hc-stat-card">
                        <div class="hc-stat-label">Time Within Target Today</div>
                        <div class="hc-stat-val">{t_in:.0f}%</div>
                        {_today_svg}
                        <div class="hc-stat-sub">Below target: {t_below:.0f}% · Above target: {t_above:.0f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with td2:
                st.markdown(
                    f"""
                    <div class="hc-stat-card">
                        <div class="hc-stat-label">Highest & Lowest Today</div>
                        <div class="hc-stat-val">{hi_val:.1f} / {lo_val:.1f}</div>
                        <div class="hc-stat-sub">High at {hi_time} · Low at {lo_time} (mmol/L)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with td3:
                st.markdown(
                    f"""
                    <div class="hc-stat-card">
                        <div class="hc-stat-label">Overall Trend Today</div>
                        <div class="hc-stat-val" style="font-size:1.15rem; padding-top:4px;">{overall_trend_today}</div>
                        <div class="hc-stat-sub">Typical reading today: {float(g_today.median()):.1f} mmol/L</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with td4:
                st.markdown(
                    f"""
                    <div class="hc-stat-card">
                        <div class="hc-stat-label">Sensor Data Completeness</div>
                        <div class="hc-stat-val">{comp_pct:.0f}%</div>
                        <div class="hc-stat-sub">{n_today} readings today · {comp_note}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Simple visual horizontal range bar for Today
            bar_fig = go.Figure()
            bar_fig.add_trace(
                go.Bar(
                    y=["Today"],
                    x=[t_below],
                    name=f"Below Range (<{target_low:.1f}): {t_below:.1f}%",
                    orientation="h",
                    marker_color="#f85149",
                )
            )
            bar_fig.add_trace(
                go.Bar(
                    y=["Today"],
                    x=[t_in],
                    name=f"Within Target ({target_low:.1f}–{target_high:.1f}): {t_in:.1f}%",
                    orientation="h",
                    marker_color="#2ea043",
                )
            )
            bar_fig.add_trace(
                go.Bar(
                    y=["Today"],
                    x=[t_above],
                    name=f"Above Range (>{target_high:.1f}): {t_above:.1f}%",
                    orientation="h",
                    marker_color="#e3b341",
                )
            )
            bar_fig.update_layout(
                barmode="stack",
                template="none",
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                height=95,
                margin=dict(l=10, r=10, t=6, b=28),
                xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False, tickfont=dict(size=12)),
                yaxis=dict(showticklabels=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=12.5)),
            )
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> The share of today (since midnight) your glucose has spent below, inside, or above your 3.9–10.0 mmol/L target zone.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> A longer <strong>green middle bar</strong> means steadier glucose inside target range today (standard daily goal is 70% or more in green, with less than 4% in red below 3.9 mmol/L).</div></div>", unsafe_allow_html=True)
            st.plotly_chart(bar_fig, width="stretch")

        # 7. SIMPLIFIED INSULIN & CARBOHYDRATE ACTIVITY OVERVIEW
        st.markdown('<div class="hc-section-heading">Insulin & Carbohydrate Activity Overview</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hc-section-subtitle">'
            "Estimates derived from your manually logged doses/meals and configured background schedule. "
            "These are model estimates, not independently verified measurements of insulin inside your body."
            "</div>",
            unsafe_allow_html=True,
        )

        from app.dashboard.shared_interpretation import resolve_authoritative_meal_and_insulin_pk
        _auth_pk = resolve_authoritative_meal_and_insulin_pk(local_scope=local_scope)
        novo_u = float(_auth_pk["novo_iob_u"])
        carb_gm = float(_auth_pk["carb_rate_g_min"])
        rem_carbs_g = float(_auth_pk["remaining_carbs_g"])
        today_carbs_g = float(_auth_pk["today_carbs_g"])
        today_meals_n = int(_auth_pk["today_meal_count"])
        toujeo_r = float(local_scope.get("toujeo_r") or local_scope.get("toujeo_rate") or 0.48)
        levemir_r = float(local_scope.get("levemir_r") or local_scope.get("levemir_rate") or 0.05)
        total_bg_insulin = round(toujeo_r, 2) + round(levemir_r, 2)

        _pk_spark = _compute_pk_sparkline_series(
            now_utc=datetime.now(timezone.utc),
            tenant_id=active_tenant_id,
            fallback_novo=novo_u,
            fallback_carb=carb_gm,
            fallback_bg=total_bg_insulin,
        )
        _pk_now_i = _pk_spark["now_idx"]
        # Anchor the exact "Now" point to authoritative values so visual dot matches card headline
        _pk_spark["novo"][_pk_now_i] = novo_u
        _pk_spark["carb"][_pk_now_i] = carb_gm
        _pk_spark["basal"][_pk_now_i] = total_bg_insulin

        _novo_svg = _render_inline_svg_sparkline(
            _pk_spark["novo"],
            color="#58a6ff",
            now_idx=_pk_now_i,
            footer_left="-4h",
            footer_right=f"Now • +1h est: {_pk_spark['novo_plus1h']:.2f} U (+2h →)",
        )
        _basal_svg = _render_inline_svg_sparkline(
            _pk_spark["basal"],
            color="#a371f7",
            now_idx=_pk_now_i,
            footer_left="-4h",
            footer_right="Now • +2h schedule →",
        )
        _carb_svg = _render_inline_svg_sparkline(
            _pk_spark["carb"],
            color="#f0883e",
            now_idx=_pk_now_i,
            footer_left="-4h",
            footer_right=f"Now • +1h est: {_pk_spark['carb_plus1h']:.2f} g/m (+2h →)",
        )

        st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How much logged rapid insulin, background long-acting insulin, and meal carbohydrates are estimated to be active in your body right now.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Each mini-curve runs from <strong>4 hours ago</strong> on the left to <strong>2 hours ahead</strong> on the right, with the glowing dot marking <strong>Right Now</strong>. Use this to see whether insulin and meal digestion are still peaking or tapering off (unlogged meals or doses will not appear).</div></div>", unsafe_allow_html=True)
        ic1, ic2, ic3 = st.columns(3)
        with ic1:
            st.markdown(
                f"""
                <div class="hc-stat-card">
                    <div class="hc-stat-label">Active rapid-acting insulin <span title="Model estimate from recorded bolus logs">ⓘ</span></div>
                    <div class="hc-stat-val">{novo_u:.2f} units</div>
                    {_novo_svg}
                    <div class="hc-stat-sub"><strong>Source:</strong> Model estimate from recorded NovoRapid logs</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ic2:
            st.markdown(
                f"""
                <div class="hc-stat-card">
                    <div class="hc-stat-label">Background insulin delivery <span title="Configured nightly schedule & recorded long-acting logs">ⓘ</span></div>
                    <div class="hc-stat-val">{total_bg_insulin:.2f} units/hr</div>
                    {_basal_svg}
                    <div class="hc-stat-sub"><strong>Source:</strong> Configured 8:15 PM schedule (Toujeo {toujeo_r:.2f} + Levemir {levemir_r:.2f} U/hr)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ic3:
            if carb_gm >= 0.01 or rem_carbs_g >= 1.0:
                carb_desc = f"About {rem_carbs_g:.0f} g still digesting · Today's logged total: {today_carbs_g:.0f} g ({today_meals_n} meal{'s' if today_meals_n != 1 else ''})"
            elif today_meals_n > 0:
                carb_desc = f"Earlier meals absorbed · Today's logged total: {today_carbs_g:.0f} g ({today_meals_n} meal{'s' if today_meals_n != 1 else ''})"
            else:
                carb_desc = "No logged meals recorded since midnight AEST"
            st.markdown(
                f"""
                <div class="hc-stat-card">
                    <div class="hc-stat-label">Estimated carbohydrate absorption <span title="Model estimate from logged meals">ⓘ</span></div>
                    <div class="hc-stat-val">{carb_gm:.2f} g/min</div>
                    {_carb_svg}
                    <div class="hc-stat-sub"><strong>Source:</strong> {carb_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("ℹ️ What do these insulin and carbohydrate estimates mean?", expanded=False):
            st.markdown(
                "- **Active rapid-acting insulin:** An estimate of how much previously logged rapid-acting meal/bolus insulin (NovoRapid) may still be active over time. If a dose was not logged in the console, it will not appear here.\n"
                "- **Background insulin delivery:** The estimated hourly release rate from your configured long-acting insulin schedule (14 U Toujeo + 3 U Levemir at 8:15 PM AEST) or recorded doses.\n"
                "- **Estimated carbohydrate absorption:** An estimate of how quickly carbohydrates from logged meals are entering your bloodstream."
            )

        # 7B. SIMPLIFIED DIABETES PERFORMANCE SUMMARY (Selectable Reporting Period)
        st.markdown('<div class="hc-section-heading">Glucose Performance Summary</div>', unsafe_allow_html=True)
        st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Five core scorecard numbers summarizing how steady and in-range your glucose was across the selected reporting window, with mini trendlines across time.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Aim for <strong>Time in Range</strong> (card 1) above 70%, <strong>Time Below Range</strong> (card 2) below 4%, and <strong>Glucose Variability</strong> (card 5) at or below 36% (lower % means smoother swings around your <strong>Typical Glucose</strong>).</div></div>", unsafe_allow_html=True)
        period_choice = st.selectbox(
            "Select reporting period:",
            options=["Last 6 hours", "Last 24 hours", "All available history"],
            index=1,
            key="hc_perf_period",
        )

        if df_all.empty:
            st.info("No historical glucose data is available yet to compute summary statistics.")
        else:
            latest_anchor = df_all["aest_dt"].max()
            if period_choice == "Last 6 hours":
                perf_df = df_all[df_all["aest_dt"] >= (latest_anchor - timedelta(hours=6))]
                expected_span_h = 6.0
            elif period_choice == "Last 24 hours":
                perf_df = df_all[df_all["aest_dt"] >= (latest_anchor - timedelta(hours=24))]
                expected_span_h = 24.0
            else:
                perf_df = df_all
                span_sec = max(60.0, (df_all["aest_dt"].max() - df_all["aest_dt"].min()).total_seconds())
                expected_span_h = span_sec / 3600.0

            actual_span_h = (
                max(0.1, (perf_df["aest_dt"].max() - perf_df["aest_dt"].min()).total_seconds() / 3600.0)
                if len(perf_df) >= 2
                else 0.1
            )
            g_p = perf_df["glucose_mmol"]
            n_p = int(len(g_p))
            p_tir = float(((g_p >= target_low) & (g_p <= target_high)).mean() * 100.0) if n_p else 0.0
            p_tbr = float((g_p < target_low).mean() * 100.0) if n_p else 0.0
            p_tar = float((g_p > target_high).mean() * 100.0) if n_p else 0.0
            p_med = float(g_p.median()) if n_p else 0.0
            p_mean = float(g_p.mean()) if n_p else 0.0
            p_cv = float((g_p.std(ddof=0) / p_mean) * 100.0) if (n_p > 1 and p_mean > 0) else 0.0

            if actual_span_h < expected_span_h * 0.80:
                st.caption(
                    f"ℹ️ **Partial period notice:** Only **{actual_span_h:.1f} hours** ({n_p} readings) of recorded sensor data "
                    f"are available inside the selected **{period_choice.lower()}** window."
                )
            else:
                st.caption(f"Based on **{n_p} recorded readings** spanning **{actual_span_h:.1f} hours**.")

            _sp = _compute_perf_subwindow_sparklines(
                df_all=df_all,
                perf_df=perf_df,
                period_choice=period_choice,
                latest_anchor=latest_anchor,
                target_low=target_low,
                target_high=target_high,
            )
            _sfx = f" {_sp['delta_suffix']}" if _sp["delta_suffix"] else ""

            pc1, pc2, pc3, pc4, pc5 = st.columns(5)
            with pc1:
                st.metric(
                    "Time in Range",
                    f"{p_tir:.1f}%",
                    delta=(f"{_sp['d_tir']:+.1f}%{_sfx}" if _sp["d_tir"] is not None else None),
                    delta_color="normal",
                    chart_data=(_sp["tir_chart"] if len(_sp["tir_chart"]) >= 2 else None),
                    chart_type="area",
                    border=True,
                    help=f"Time in Range (TIR) — percentage of readings within {target_low:.1f}–{target_high:.1f} mmol/L, with sub-period trend sparkline.",
                )
            with pc2:
                st.metric(
                    "Time Below Range",
                    f"{p_tbr:.1f}%",
                    delta=(f"{_sp['d_tbr']:+.1f}%{_sfx}" if _sp["d_tbr"] is not None else None),
                    delta_color="inverse",
                    chart_data=(_sp["tbr_chart"] if len(_sp["tbr_chart"]) >= 2 else None),
                    chart_type="bar",
                    border=True,
                    help=f"Time Below Range (TBR) — percentage of readings below {target_low:.1f} mmol/L (lower is green).",
                )
            with pc3:
                st.metric(
                    "Time Above Range",
                    f"{p_tar:.1f}%",
                    delta=(f"{_sp['d_tar']:+.1f}%{_sfx}" if _sp["d_tar"] is not None else None),
                    delta_color="inverse",
                    chart_data=(_sp["tar_chart"] if len(_sp["tar_chart"]) >= 2 else None),
                    chart_type="line",
                    border=True,
                    help=f"Time Above Range (TAR) — percentage of readings above {target_high:.1f} mmol/L (lower is green).",
                )
            with pc4:
                st.metric(
                    "Typical Glucose",
                    f"{p_med:.1f} mmol/L",
                    delta=(f"{_sp['d_med']:+.1f} mmol/L{_sfx}" if _sp["d_med"] is not None else None),
                    delta_color="off",
                    chart_data=(_sp["med_chart"] if len(_sp["med_chart"]) >= 2 else None),
                    chart_type="line",
                    border=True,
                    help=f"Median glucose ({p_med:.1f} mmol/L) across sub-windows. Mean glucose was {p_mean:.1f} mmol/L.",
                )
            with pc5:
                fluct_word = "Moderate fluctuation" if p_cv <= 36.0 else "Higher fluctuation"
                st.metric(
                    "Glucose Variability",
                    f"{p_cv:.1f}%",
                    delta=(f"{_sp['d_cv']:+.1f}%{_sfx}" if _sp["d_cv"] is not None else None),
                    delta_color="inverse",
                    chart_data=(_sp["cv_chart"] if len(_sp["cv_chart"]) >= 2 else None),
                    chart_type="line",
                    border=True,
                    help=f"Coefficient of Variation (CV%) across sub-windows ({fluct_word}; reference benchmark ≤36%).",
                )

        # --- NEW SECTION 7C IN app/dashboard/human_console.py: LIVE FORECAST AUDIT & THERMAL CONTEXT ---
        try:
            from app.database.sqlite import SessionLocal as _AuditSession
            from app.ml.forecast_audit import fetch_brisbane_thermal_context, get_forecast_audit_summary

            _therm = gnn_pred.get("ambient_thermal") or fetch_brisbane_thermal_context()
            with _AuditSession() as _adb:
                _f_audit = get_forecast_audit_summary(_adb, tenant_id=active_tenant_id or "DEMO-ORG", days=14)
        except Exception:
            _therm, _f_audit = {}, {}

        with st.expander("🎯 Live STGNN Forecast Accuracy Ledger & Brisbane Thermal Perfusion (NODE-12)", expanded=False):
            st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How accurate the prediction model has actually been on your real past readings, alongside local outdoor heat/humidity context.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> <strong>Out-of-Sample MAE</strong> is the average gap (in mmol/L) between earlier predictions and what your sensor actually read 15, 30, and 60 minutes later — <strong>smaller numbers mean sharper predictions</strong>. <strong>80% Band Cov</strong> shows how often real readings landed inside the purple shaded range, and <strong>Thermal Load</strong> notes warm weather that can slightly speed up skin blood flow and insulin absorption.</div></div>", unsafe_allow_html=True)
            fa1, fa2, fa3, fa4 = st.columns(4)
            for col_obj, h_m in zip((fa1, fa2, fa3), (15, 30, 60)):
                h_stat = _f_audit.get(h_m)
                with col_obj:
                    if h_stat and h_stat["n"] > 0:
                        st.metric(
                            f"+{h_m}m Out-of-Sample MAE",
                            f"{h_stat['mae_mmol']:.2f} mmol/L",
                            delta=f"80% Band Cov: {h_stat['cov80_pct']:.0f}% (n={h_stat['n']})",
                            delta_color="off",
                            border=True,
                        )
                    else:
                        st.metric(
                            f"+{h_m}m Out-of-Sample MAE",
                            "Accumulating...",
                            delta="Awaiting matured horizon",
                            delta_color="off",
                            border=True,
                        )
            with fa4:
                t_app = _therm.get("apparent_temp_c", 24.0)
                vaso = _therm.get("vasodilation_factor", 1.0)
                st.metric(
                    "Brisbane Thermal Load",
                    f"{t_app:.1f} °C feels-like",
                    delta=f"PK Perfusion ×{vaso:.2f}",
                    delta_color="off",
                    border=True,
                    help="Keyless BOM ACCESS-G weather context: warm apparent temperatures gently increase modelled subcutaneous NovoRapid absorption speed.",
                )

        # 8. ADVANCED INTELLIGENCE & SENSOR DIAGNOSTICS (Collapsed by default)
        st.markdown("")
        with st.expander("🔬 Advanced Intelligence & Sensor Diagnostics", expanded=False):
            st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Behind-the-scenes sensor wear progress (out of 15 days), smoothed glucose speed, and live health checks on every data stream.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Check the <strong>progress bar at the top</strong> to see how many days your current arm sensor has been worn. The three columns underneath are technical health checks confirming whether each input comes from a real physical device (<code>PHYSICAL</code>) or a scheduled math estimate (<code>SCHEDULED_PK</code>) — everyday users rarely need to act on these.</div></div>", unsafe_allow_html=True)
            st.caption(
                "Engineering, physics-informed pharmacokinetic, and Sequence-STGNN diagnostics preserved for technical review."
            )
            wear_days = wear_h / 24.0
            sensor_serial = latest_dict.get("sensor_serial") or "SENSOR"
            st.progress(
                min(1.0, max(0.0, wear_h / 360.0)),
                text=(
                    f"FreeStyle Libre 2 Plus Wear: Day {wear_days:.1f} / 15 ({wear_h:.1f} / 360.0h · Serial {sensor_serial}) | "
                    f"Model: {gnn_pred.get('model_version', 'PhysionSTGNN-v4.0-11Node-Physics-Calibrated')} {gnn_pred.get('sequence_shape', '[30, 11, 5]')}"
                ),
            )

            ad1, ad2, ad3 = st.columns(3)
            pred_cls_tech = (
                gnn_pred.get("predicted_class")
                or gnn_pred.get("predicted_state")
                or corr.get("classification")
                or "UNKNOWN"
            )
            if gnn_pred.get("confidence_pct") is not None:
                top_conf = float(gnn_pred["confidence_pct"])
            else:
                class_probs = gnn_pred.get("class_probabilities_pct") or gnn_pred.get("class_probabilities") or {}
                raw_max = max(class_probs.values()) if isinstance(class_probs, dict) and class_probs else None
                top_conf = (raw_max * 100.0 if raw_max <= 1.0 else raw_max) if raw_max is not None else None

            with ad1:
                st.markdown("**Sequence-STGNN & Kalman Filter**")
                st.markdown(
                    f"- **STGNN State:** `{pred_cls_tech}`"
                    + (f" (`{top_conf:.1f}%` confidence)\n" if top_conf is not None else "\n")
                    + f"- **Correlator State:** `{corr.get('classification', 'N/A')}`\n"
                    + f"- **Kalman Filtered Glucose:** `{f'{kalman_val:.2f} mmol/L' if kalman_val is not None else 'N/A'}`\n"
                    + f"- **Kalman Rate of Change:** `{f'{roc_min:+.4f} mmol/L/min' if roc_min is not None else 'N/A'}`\n"
                    + f"- **Feature Grid:** `T=30 min × N=11 nodes × F=5 channels`"
                )
            with ad2:
                st.markdown("**Forecast Quantiles & PK Parameters**")
                _adv_fmap = _resolve_forecasts_map(gnn_pred)
                f15_t = _adv_fmap.get(15, (None, None, None))
                f30_t = _adv_fmap.get(30, (None, None, None))
                f60_t = _adv_fmap.get(60, (None, None, None))

                def _fmt_q(trip: Tuple[Optional[float], Optional[float], Optional[float]]) -> str:
                    if trip[1] is None:
                        return "Unavailable"
                    lo = f"{trip[0]:.2f}" if trip[0] is not None else "—"
                    hi = f"{trip[2]:.2f}" if trip[2] is not None else "—"
                    return f"p50 `{trip[1]:.2f}` (p10 `{lo}` – p90 `{hi}`) mmol/L"

                st.markdown(
                    f"- **+15m Forecast:** {_fmt_q(f15_t)}\n"
                    f"- **+30m Forecast:** {_fmt_q(f30_t)}\n"
                    f"- **+60m Forecast:** {_fmt_q(f60_t)}\n"
                    f"- **NovoRapid Bolus IOB (`τ=55m`):** `{novo_u:.3f} U`\n"
                    f"- **Scheduled Basal PK:** Toujeo `{toujeo_r:.3f} U/hr` + Levemir `{levemir_r:.3f} U/hr`"
                )
            with ad3:
                st.markdown("**Data Provenance & Pipeline Health**")
                st.markdown(
                    f"- **NODE-01 (`CGM_ISF`):** `{data_origin}` (Freshness: `{interp.freshness_label}`)\n"
                    f"- **NODE-02 (`PLASMA_BG_DECONV`):** `SCHEDULED_PK` (about 8m Fick vascular lag)\n"
                    f"- **NODE-03..06 (`CARB / 3-INSULIN`):** `SCHEDULED_PK` / Manual Event Logs\n"
                    f"- **NODE-07 (`FITBIT_VERSA_TWIN`):** `SIMULATED` (Digital-twin placeholder)\n" + f"- **NODE-08..11 (`CIRCADIAN / HEPATIC / QA / KINEMATICS`):** `SCHEDULED_PK` / `PHYSICAL` / `MODEL_ESTIMATE`\n"
                    f"- **Database Backend:** Self-Hosted PostgreSQL 16 (TLS · Loopback) · `{len(df_all)}` loaded records"
                )

            with st.expander("📘 Plain-English glossary of technical diagnostics", expanded=False):
                st.markdown(
                    "- **Sequence-STGNN:** Spatio-Temporal Graph Neural Network analyzing 30 minutes of interaction across 11 physiological and kinematic compartments.\n"
                    "- **Kalman Filter & Rate of Change (RoC):** Mathematical smoothing filter estimating true interstitial glucose speed in `mmol/L/min` while filtering sensor jitter.\n"
                    "- **p10 / p50 / p90 Prediction Intervals:** `p50` is the midpoint trajectory estimate; `p10` and `p90` represent the lower (10th percentile) and upper (90th percentile) uncertainty bounds.\n"
                    "- **Fick Vascular Lag (`NODE-02 → NODE-01`):** Interstitial fluid inside the arm typically trails capillary blood glucose by roughly 5–10 minutes during rapid changes.\n"
                    "- **Data Provenance:** Identifies whether a compartment comes from a physical sensor (`PHYSICAL`), pharmacokinetic math (`SCHEDULED_PK`), or a research placeholder (`SIMULATED`)."
                )
