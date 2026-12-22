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
# (Standard CGM conventions: ~0.03 mmol/L/min = ~1.8 mmol/L/hr; 0.06 = 3.6/hr; 0.11 = 6.6/hr)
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


def inject_accessible_console_css() -> None:
    """Applies readable typography, high-contrast dark theme cards, and generous spacing."""
    st.markdown(
        """
        <style>
        .hc-banner-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 10px 16px;
            border-radius: 10px;
            background: #161b22;
            border: 1px solid #30363d;
            margin-bottom: 16px;
            font-size: 0.96rem;
            color: #e6edf3;
        }
        .hc-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.88rem;
            letter-spacing: 0.02em;
        }
        .hc-badge-real {
            background: rgba(46, 160, 67, 0.20);
            color: #7ee787;
            border: 1px solid #2ea043;
        }
        .hc-badge-simulated {
            background: rgba(56, 139, 253, 0.22);
            color: #79c0ff;
            border: 1px solid #388bfd;
        }
        .hc-badge-warning {
            background: rgba(210, 153, 34, 0.22);
            color: #e3b341;
            border: 1px solid #d29922;
        }
        .hc-badge-unavailable {
            background: rgba(248, 81, 73, 0.22);
            color: #ffa198;
            border: 1px solid #f85149;
        }
        .hc-hero-card {
            background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
            border: 1px solid #30363d;
            border-radius: 16px;
            padding: 24px 28px;
            margin-bottom: 18px;
        }
        .hc-eyebrow {
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #8b949e;
            margin-bottom: 6px;
        }
        .hc-glucose-row {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 18px;
            margin: 4px 0 10px 0;
        }
        .hc-glucose-value {
            font-size: 3.35rem;
            font-weight: 800;
            line-height: 1.08;
            color: #ffffff;
        }
        .hc-glucose-unit {
            font-size: 1.45rem;
            font-weight: 600;
            color: #c9d1d9;
        }
        .hc-trend-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 16px;
            border-radius: 10px;
            background: #21262d;
            border: 1px solid #3d444d;
            font-size: 1.20rem;
            font-weight: 700;
            color: #f0f6fc;
        }
        .hc-range-line {
            font-size: 1.15rem;
            font-weight: 600;
            color: #e6edf3;
            margin: 8px 0 6px 0;
            line-height: 1.45;
        }
        .hc-meta-line {
            font-size: 0.98rem;
            color: #b1bac4;
            margin-top: 4px;
        }
        .hc-panel {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 20px 22px;
            height: 100%;
            margin-bottom: 14px;
        }
        .hc-panel-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #f0f6fc;
            margin-bottom: 10px;
        }
        .hc-panel-body {
            font-size: 1.05rem;
            line-height: 1.58;
            color: #e6edf3;
        }
        .hc-action-NO_ACTION {
            border-left: 6px solid #2ea043;
            background: rgba(46, 160, 67, 0.08);
        }
        .hc-action-KEEP_AN_EYE {
            border-left: 6px solid #d29922;
            background: rgba(210, 153, 34, 0.10);
        }
        .hc-action-ATTENTION_REQUIRED {
            border-left: 6px solid #f85149;
            background: rgba(248, 81, 73, 0.11);
        }
        .hc-action-DATA_UNAVAILABLE {
            border-left: 6px solid #8b949e;
            background: rgba(139, 148, 158, 0.12);
        }
        .hc-action-badge {
            display: inline-block;
            font-size: 1.04rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            margin-bottom: 8px;
            color: #ffffff;
        }
        .hc-next-check {
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px solid rgba(240, 246, 252, 0.12);
            font-size: 0.98rem;
            color: #c9d1d9;
        }
        .hc-stat-card {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
        }
        .hc-stat-label {
            font-size: 0.96rem;
            font-weight: 600;
            color: #b1bac4;
            margin-bottom: 4px;
        }
        .hc-stat-val {
            font-size: 1.75rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.2;
        }
        .hc-stat-sub {
            font-size: 0.92rem;
            color: #8b949e;
            margin-top: 5px;
            line-height: 1.4;
        }
        .hc-section-heading {
            font-size: 1.32rem;
            font-weight: 700;
            color: #f0f6fc;
            margin: 22px 0 6px 0;
        }
        .hc-section-subtitle {
            font-size: 0.98rem;
            color: #b1bac4;
            margin-bottom: 14px;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _resolve_forecasts_map(
    gnn_pred: Optional[dict],
) -> Dict[int, Tuple[Optional[float], Optional[float], Optional[float]]]:
    """Extracts {15: (p10, p50, p90), 30: (p10, p50, p90), 60: (p10, p50, p90)} from `horizon_forecasts_mmol`."""
    out: Dict[int, Tuple[Optional[float], Optional[float], Optional[float]]] = {}
    if not isinstance(gnn_pred, dict) or not gnn_pred:
        return out

    container = (
        gnn_pred.get("horizon_forecasts_mmol")
        or gnn_pred.get("forecasts")
        or gnn_pred.get("horizon_forecasts")
    )
    if not isinstance(container, dict):
        return out

    for h in (15, 30, 60):
        entry = container.get(f"{h}m") or container.get(str(h))
        if not isinstance(entry, dict):
            continue
        p10 = entry.get("p10_mmol") if entry.get("p10_mmol") is not None else entry.get("p10")
        p50 = entry.get("p50_mmol") if entry.get("p50_mmol") is not None else entry.get("p50")
        p90 = entry.get("p90_mmol") if entry.get("p90_mmol") is not None else entry.get("p90")
        try:
            p50_f = float(p50) if p50 is not None else None
            p10_f = float(p10) if p10 is not None else p50_f
            p90_f = float(p90) if p90 is not None else p50_f
            if p50_f is not None and np.isfinite(p50_f):
                out[h] = (p10_f, p50_f, p90_f)
        except (TypeError, ValueError):
            continue
    return out


def _extract_quantile_triplet(
    horizon_dict: Optional[dict],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not isinstance(horizon_dict, dict):
        return None, None, None
    return _resolve_forecasts_map({"horizon_forecasts_mmol": {"30m": horizon_dict}}).get(
        30, (None, None, None)
    )


def _classify_movement(roc_mmol_min: Optional[float]) -> Tuple[str, str, str]:
    """Maps rate of change (mmol/L/min) to (arrow, short_direction, plain_english_rate)."""
    if roc_mmol_min is None or not np.isfinite(roc_mmol_min):
        return "?", "Trend unavailable", "Movement rate cannot be confirmed from recent readings"

    per_hr = abs(roc_mmol_min) * 60.0
    if roc_mmol_min >= ROC_RAPID_THRESHOLD:
        return "⇈", "Rising quickly", f"Rising quickly (about +{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min >= ROC_MODERATE_THRESHOLD:
        return "↑", "Rising", f"Rising steadily (about +{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min >= ROC_SLOW_THRESHOLD:
        return "↗", "Rising slowly", f"Rising slowly (about +{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min <= -ROC_RAPID_THRESHOLD:
        return "⇊", "Falling quickly", f"Falling quickly (about -{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min <= -ROC_MODERATE_THRESHOLD:
        return "↓", "Falling", f"Falling steadily (about -{per_hr:.1f} mmol/L per hour)"
    if roc_mmol_min <= -ROC_SLOW_THRESHOLD:
        return "↘", "Falling slowly", f"Falling slowly (about -{per_hr:.1f} mmol/L per hour)"
    return "→", "Stable", "Relatively steady (minimal recent change)"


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
    data_origin: Optional[str] = "PHYSICAL",
    target_low_mmol: float = 3.9,
    target_high_mmol: float = 10.0,
    urgent_low_mmol: float = 3.0,
    marked_high_mmol: float = 13.9,
    gnn_pred: Optional[dict] = None,
    corr: Optional[dict] = None,
    recent_points_30m: int = 10,
    now_utc: Optional[datetime] = None,
) -> GlucoseInterpretation:
    """
    Deterministic, zero-LLM rule engine producing plain-English meaning and action status.
    Never recommends insulin dosing, medication adjustments, or specific carbohydrate doses.
    """
    now_ref_aest = (now_utc or datetime.now(timezone.utc)).astimezone(AEST_TZ)
    origin_upper = str(data_origin or "UNKNOWN").upper()
    is_simulated = origin_upper in {"SIMULATED", "SYNTHETIC", "DIGITAL_TWIN", "DEMO"}

    # Extract latest timestamp & freshness
    # Note: if latest_timestamp came from a column named `local_aest` that is tz-naive AEST, handle gracefully
    latest_aest = _to_aest_datetime(latest_timestamp)
    freshness_min: Optional[float] = None
    if latest_aest is not None:
        freshness_min = max(0.0, (now_ref_aest - latest_aest).total_seconds() / 60.0)
        latest_time_str = latest_aest.strftime("%-I:%M %p AEST")
        if freshness_min < 1.5:
            freshness_label = "just updated, under 2 minutes ago"
        elif freshness_min < 60.0:
            freshness_label = f"{int(round(freshness_min))} minutes ago"
        else:
            hrs = freshness_min / 60.0
            freshness_label = f"{hrs:.1f} hours ago"
    else:
        latest_time_str = "Unavailable"
        freshness_label = "Timestamp unavailable"

    # Check missing glucose
    if latest_glucose_mmol is None or not np.isfinite(float(latest_glucose_mmol)):
        return GlucoseInterpretation(
            has_valid_glucose=False,
            glucose_mmol=None,
            kalman_mmol=None,
            roc_mmol_min=None,
            direction_arrow="—",
            direction_label="No current reading",
            rate_plain_english="No recent sensor measurement is available",
            range_status_code="UNKNOWN",
            range_sentence="Your current target-range status cannot be confirmed without an active sensor reading.",
            freshness_minutes=freshness_min,
            latest_time_str=latest_time_str,
            freshness_label=freshness_label,
            is_stale=True,
            is_simulated=is_simulated,
            data_source_badge="DATA UNAVAILABLE",
            data_source_tone="unavailable",
            what_this_means_title="UNCERTAIN — NO ACTIVE READING",
            what_this_means_body=(
                "The console does not have a valid recent glucose reading to interpret. "
                "Check that your sensor and phone link are active, or refer directly to your primary glucose reader or meter."
            ),
            action_state_code="DATA_UNAVAILABLE",
            action_state_heading="DATA UNAVAILABLE",
            action_state_icon="🔌",
            action_explanation=(
                "Sensor readings are currently missing from the dashboard feed, so the console cannot evaluate your glucose status. "
                "Check your primary FreeStyle Libre app or blood glucose meter directly."
            ),
            next_check_guidance="When to check again: Check your primary glucose reader now, and revisit the console once live syncing resumes.",
        )

    g_val = float(latest_glucose_mmol)
    is_stale = freshness_min is None or freshness_min >= STALE_MINUTES_WARNING
    is_severely_stale = freshness_min is None or freshness_min >= STALE_MINUTES_UNAVAILABLE

    # Source badge
    if is_simulated:
        source_badge = "SIMULATED DATA — RESEARCH MODE"
        source_tone = "simulated"
    elif is_severely_stale:
        source_badge = "STALE SENSOR DATA"
        source_tone = "unavailable"
    elif is_stale:
        source_badge = "DELAYED SENSOR DATA"
        source_tone = "warning"
    else:
        source_badge = "REAL SENSOR DATA"
        source_tone = "real"

    # Extract STGNN forecasts safely
    gnn_pred = gnn_pred or {}
    corr = corr or {}
    f_map = _resolve_forecasts_map(gnn_pred)
    p10_30, p50_30, p90_30 = f_map.get(30, (None, None, None))
    p10_60, p50_60, p90_60 = f_map.get(60, (None, None, None))

    spread_30 = (p90_30 - p10_30) if (p90_30 is not None and p10_30 is not None) else 0.0
    spread_60 = (p90_60 - p10_60) if (p90_60 is not None and p10_60 is not None) else 0.0
    sparse_recent = recent_points_30m < 3
    forecast_is_uncertain = bool(
        sparse_recent or spread_30 > 4.5 or spread_60 > 6.0 or (p50_30 is None)
    )

    arrow, dir_label, rate_english = _classify_movement(roc_mmol_min)

    # Range classification
    if g_val < urgent_low_mmol:
        range_code = "URGENT_LOW"
        range_sentence = (
            f"Your glucose ({g_val:.1f} mmol/L) is significantly below your configured target range "
            f"({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
        )
    elif g_val < target_low_mmol:
        range_code = "BELOW_RANGE"
        range_sentence = (
            f"Your glucose ({g_val:.1f} mmol/L) is currently below your configured target range "
            f"({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
        )
    elif g_val > marked_high_mmol:
        range_code = "HIGH"
        range_sentence = (
            f"Your glucose ({g_val:.1f} mmol/L) is well above your configured target range "
            f"({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
        )
    elif g_val > target_high_mmol:
        range_code = "ABOVE_RANGE"
        range_sentence = (
            f"Your glucose ({g_val:.1f} mmol/L) is currently above your configured target range "
            f"({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
        )
    else:
        range_code = "IN_RANGE"
        range_sentence = (
            f"Your glucose is currently within your configured target range "
            f"({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L)."
        )

    warnings: List[str] = []
    if is_simulated:
        warnings.append(
            "Simulated research data is active. These figures do not come from a live physical sensor on your body."
        )
    if is_stale and freshness_min is not None:
        warnings.append(
            f"The latest sensor reading is {int(round(freshness_min))} minutes old and may not reflect your glucose right now."
        )

    # Severely stale or simulated overrides action state to DATA_UNAVAILABLE so stale/simulated data never gives false reassurance
    if is_severely_stale or is_simulated:
        if is_simulated:
            what_title = "SIMULATED RESEARCH MODE"
            what_body = (
                "The console is currently displaying simulated digital-twin data rather than live measurements from a physical sensor. "
                "Use your physical CGM app or blood glucose meter for real-world glucose monitoring."
            )
            act_expl = (
                "Because the displayed stream is simulated for research testing, the dashboard cannot assess your real-time personal glucose status."
            )
            next_chk = "When to check again: Switch back to physical LibreLinkUp sensor data to resume live personal monitoring."
        else:
            what_title = "UNCERTAIN — SENSOR DATA IS OUT OF DATE"
            what_body = (
                f"The most recent reading ({g_val:.1f} mmol/L) arrived {freshness_label}. "
                "Because glucose can change meaningfully over 30 minutes, the system cannot confidently interpret your current trend."
            )
            act_expl = (
                f"No new sensor readings have arrived in the last {int(round(freshness_min or 30))} minutes. "
                "Check your primary FreeStyle Libre app or blood glucose meter directly rather than relying on an older reading."
            )
            next_chk = "When to check again: Check your primary sensor app now, and return once the live connection updates."

        return GlucoseInterpretation(
            has_valid_glucose=True,
            glucose_mmol=g_val,
            kalman_mmol=kalman_mmol,
            roc_mmol_min=roc_mmol_min,
            direction_arrow=arrow,
            direction_label=dir_label,
            rate_plain_english=rate_english,
            range_status_code=range_code,
            range_sentence=range_sentence,
            freshness_minutes=freshness_min,
            latest_time_str=latest_time_str,
            freshness_label=freshness_label,
            is_stale=is_stale,
            is_simulated=is_simulated,
            data_source_badge=source_badge,
            data_source_tone=source_tone,
            what_this_means_title=what_title,
            what_this_means_body=what_body,
            action_state_code="DATA_UNAVAILABLE",
            action_state_heading="DATA UNAVAILABLE",
            action_state_icon="🔌",
            action_explanation=act_expl,
            next_check_guidance=next_chk,
            forecast_30m_p50=p50_30,
            forecast_30m_p10=p10_30,
            forecast_30m_p90=p90_30,
            forecast_60m_p50=p50_60,
            forecast_60m_p10=p10_60,
            forecast_60m_p90=p90_60,
            forecast_is_uncertain=True,
            warnings=warnings,
        )

    # Determine plain-English meaning + Action Status for live physical data
    roc = float(roc_mmol_min) if (roc_mmol_min is not None and np.isfinite(roc_mmol_min)) else None
    pred_class = str(
        gnn_pred.get("predicted_class")
        or gnn_pred.get("predicted_state")
        or corr.get("classification")
        or ""
    ).upper()
    compression_flag = pred_class == "SENSOR_COMPRESSION_ARTIFACT"

    # Case 1: Below target range or Urgent Low -> ATTENTION REQUIRED
    if range_code in {"URGENT_LOW", "BELOW_RANGE"}:
        if compression_flag:
            what_title = "BELOW TARGET RANGE (POSSIBLE SENSOR PRESSURE)"
            what_body = (
                f"Your sensor reading ({g_val:.1f} mmol/L) is below your configured target range ({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L). "
                "While sudden drops can occasionally occur when pressure is placed on a sensor (such as lying on your arm), "
                "low readings should always be verified directly rather than assumed to be a sensor artifact."
            )
        else:
            what_title = "BELOW CONFIGURED TARGET RANGE"
            what_body = (
                f"Your latest sensor reading ({g_val:.1f} mmol/L) is below your configured target floor of {target_low_mmol:.1f} mmol/L "
                f"and is currently {dir_label.lower()}."
            )
        act_code = "ATTENTION_REQUIRED"
        act_heading = "ATTENTION REQUIRED"
        act_icon = "⚠️"
        act_expl = (
            f"This status was triggered because your sensor reading ({g_val:.1f} mmol/L) is below {target_low_mmol:.1f} mmol/L. "
            "Check how you feel, verify with a fingerstick blood glucose meter if appropriate, and follow your established diabetes safety or low-glucose management plan. "
            "Seek clinical or emergency support if needed."
        )
        next_chk = "When to check again: Monitor closely every 10–15 minutes in accordance with your personal diabetes safety plan."

    # Case 2: Markedly high (>13.9 mmol/L) or above range & still climbing quickly -> ATTENTION REQUIRED
    elif range_code == "HIGH" or (range_code == "ABOVE_RANGE" and roc is not None and roc >= ROC_MODERATE_THRESHOLD):
        what_title = "ABOVE CONFIGURED TARGET RANGE"
        what_body = (
            f"Your glucose ({g_val:.1f} mmol/L) is above your configured target ceiling ({target_high_mmol:.1f} mmol/L) "
            f"and is {dir_label.lower()}."
        )
        act_code = "ATTENTION_REQUIRED"
        act_heading = "ATTENTION REQUIRED"
        act_icon = "⚠️"
        act_expl = (
            f"This status was triggered because your glucose ({g_val:.1f} mmol/L) is elevated above your {target_high_mmol:.1f} mmol/L target ceiling"
            + (" and continuing to rise." if (roc is not None and roc >= ROC_MODERATE_THRESHOLD) else ".")
            + " Review your symptoms, verify with a blood glucose meter if readings seem unexpected, and refer to your established diabetes management plan or healthcare team."
        )
        next_chk = "When to check again: Review your readings again in 15–30 minutes, or sooner as guided by your personal management plan."

    # Case 3: Inside range, but falling fast OR approaching the low floor OR model lower band dips < 3.9 -> KEEP AN EYE ON THIS
    elif (
        (roc is not None and roc <= -ROC_MODERATE_THRESHOLD)
        or (g_val <= target_low_mmol + 0.6 and roc is not None and roc <= -ROC_SLOW_THRESHOLD)
        or (p10_30 is not None and p10_30 < target_low_mmol and not forecast_is_uncertain)
        or pred_class == "IMPENDING_HYPO_30M"
    ):
        what_title = "FALLING — APPROACHING LOWER TARGET BOUNDARY"
        what_body = (
            f"Although your current reading ({g_val:.1f} mmol/L) is inside your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range, "
            "your glucose is decreasing. Being inside range right now does not guarantee it will stay there over the next 30 minutes."
        )
        act_code = "KEEP_AN_EYE"
        act_heading = "KEEP AN EYE ON THIS"
        act_icon = "👀"
        reason_bits = []
        if roc is not None and roc <= -ROC_SLOW_THRESHOLD:
            reason_bits.append(f"your glucose is {dir_label.lower()}")
        if p10_30 is not None and p10_30 < target_low_mmol:
            reason_bits.append(f"the short-term lower estimate reaches {p10_30:.1f} mmol/L within 30 minutes")
        why_str = " and ".join(reason_bits) if reason_bits else "downward movement was detected near the lower part of your target range"
        act_expl = (
            f"Worth watching because {why_str}. Continue monitoring closely and keep your established diabetes management plan in mind if the downward trend continues."
        )
        next_chk = "When to check again: Check the next few readings over the next 15 minutes to see whether the drop levels off."

    # Case 4: Moderately above target range (10.1–13.9) and stable or drifting down -> KEEP AN EYE ON THIS
    elif range_code == "ABOVE_RANGE":
        if roc is not None and roc <= -ROC_SLOW_THRESHOLD:
            what_title = "ABOVE TARGET RANGE, GRADUALLY EASING DOWN"
            what_body = (
                f"Your glucose ({g_val:.1f} mmol/L) is currently above your {target_high_mmol:.1f} mmol/L target ceiling, "
                "but recent readings show it gradually trending downward."
            )
        else:
            what_title = "ABOVE CONFIGURED TARGET RANGE"
            what_body = (
                f"Your glucose ({g_val:.1f} mmol/L) is moderately above your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range "
                f"and is currently {dir_label.lower()}."
            )
        act_code = "KEEP_AN_EYE"
        act_heading = "KEEP AN EYE ON THIS"
        act_icon = "👀"
        act_expl = (
            f"Your reading ({g_val:.1f} mmol/L) sits above {target_high_mmol:.1f} mmol/L. "
            "Watching the next few readings helps confirm whether your glucose is settling back toward your target range. "
            "Follow your established diabetes management plan if elevated readings persist."
        )
        next_chk = "When to check again: Review the console again in about 30 minutes to see whether levels are returning toward target range."

    # Case 5: In range, but rising noticeably OR 15-29m delayed OR uncertain/sparse readings OR forecast crossing > 10.0
    elif (
        is_stale
        or roc is None
        or sparse_recent
        or (roc >= ROC_SLOW_THRESHOLD)
        or (roc <= -ROC_SLOW_THRESHOLD)
        or (p50_30 is not None and p50_30 > target_high_mmol and not forecast_is_uncertain)
    ):
        if is_stale or roc is None or sparse_recent:
            what_title = "UNCERTAIN TREND — LIMITED RECENT READINGS"
            what_body = (
                f"Your latest recorded glucose ({g_val:.1f} mmol/L) was within your target range, "
                "but recent readings are delayed or incomplete, so the system cannot confidently confirm your current direction."
            )
            act_expl = (
                "Because recent 1-minute readings are sparse or slightly delayed, check that your phone and sensor are syncing normally before relying on trend arrows."
            )
            next_chk = "When to check again: Check back in 10–15 minutes to confirm fresh sensor readings are arriving."
        elif roc >= ROC_SLOW_THRESHOLD:
            what_title = "RISING WITHIN TARGET RANGE"
            what_body = (
                f"Your glucose ({g_val:.1f} mmol/L) is currently inside your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range, "
                f"and is {dir_label.lower()}. Keep an eye on upcoming readings to see whether the rise levels off inside range or continues above {target_high_mmol:.1f} mmol/L."
            )
            proj_note = (
                f" The model's 30-minute estimate is around {p50_30:.1f} mmol/L."
                if (p50_30 is not None and not forecast_is_uncertain)
                else ""
            )
            _rate_clean = rate_english[0].lower() + rate_english[1:]
            act_expl = (
                f"Your glucose is {_rate_clean}.{proj_note} "
                "Monitoring over the next 20–30 minutes helps you see whether this rise settles naturally."
            )
            next_chk = "When to check again: Take another look in about 20–30 minutes (or sooner if you feel any change)."
        else:
            what_title = "GENTLY DRIFTING DOWNWARD WITHIN TARGET RANGE"
            what_body = (
                f"Your glucose ({g_val:.1f} mmol/L) is inside your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range "
                "and is decreasing slowly. Continue routine monitoring and follow your established diabetes management plan if needed."
            )
            act_expl = (
                f"Your glucose is {rate_english[0].lower() + rate_english[1:]} while still comfortably inside range. "
                "Checking back ensures it levels off well above your lower boundary."
            )
            next_chk = "When to check again: Check back in about 20–30 minutes to confirm the downward drift stabilizes."

        act_code = "KEEP_AN_EYE"
        act_heading = "KEEP AN EYE ON THIS"
        act_icon = "👀"

    # Case 6: In range, fresh physical data, steady velocity, and forecast stays inside range -> NO ACTION CURRENTLY INDICATED
    else:
        what_title = "STEADY WITHIN CONFIGURED TARGET RANGE"
        if forecast_is_uncertain:
            what_body = (
                f"Your glucose ({g_val:.1f} mmol/L) is currently within your configured target range ({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L) "
                "and is showing relatively little movement right now. Short-term model projections have wider uncertainty than usual, so rely primarily on your actual sensor readings."
            )
        else:
            what_body = (
                f"Your glucose ({g_val:.1f} mmol/L) is currently within your configured target range ({target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L) "
                "and is showing relatively little movement. Note that being in range right now is an observational snapshot, not standalone medical clearance."
            )
        act_code = "NO_ACTION"
        act_heading = "NO ACTION CURRENTLY INDICATED"
        act_icon = "✅"
        act_expl = (
            "The available sensor readings show your glucose steady inside your configured target range and do not currently indicate "
            "a need for additional attention from the dashboard. Continue your usual routine and personal diabetes management plan."
        )
        next_chk = "When to check again: Continue your normal monitoring routine (for example, within 1–2 hours, before meals or driving, or any time you feel symptoms)."

    return GlucoseInterpretation(
        has_valid_glucose=True,
        glucose_mmol=g_val,
        kalman_mmol=kalman_mmol,
        roc_mmol_min=roc,
        direction_arrow=arrow,
        direction_label=dir_label,
        rate_plain_english=rate_english,
        range_status_code=range_code,
        range_sentence=range_sentence,
        freshness_minutes=freshness_min,
        latest_time_str=latest_time_str,
        freshness_label=freshness_label,
        is_stale=is_stale,
        is_simulated=is_simulated,
        data_source_badge=source_badge,
        data_source_tone=source_tone,
        what_this_means_title=what_title,
        what_this_means_body=what_body,
        action_state_code=act_code,
        action_state_heading=act_heading,
        action_state_icon=act_icon,
        action_explanation=act_expl,
        next_check_guidance=next_chk,
        forecast_30m_p50=p50_30,
        forecast_30m_p10=p10_30,
        forecast_30m_p90=p90_30,
        forecast_60m_p50=p50_60,
        forecast_60m_p10=p10_60,
        forecast_60m_p90=p90_60,
        forecast_is_uncertain=forecast_is_uncertain,
        warnings=warnings,
    )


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
    """Builds the high-contrast, accessible glucose trajectory & forecast Plotly figure."""
    fig = go.Figure()

    # Configured target range shading
    fig.add_hrect(
        y0=target_low,
        y1=target_high,
        fillcolor="rgba(46, 160, 67, 0.13)",
        line_width=0,
        annotation_text=f"Configured Target Range ({target_low:.1f}–{target_high:.1f} mmol/L)",
        annotation_position="top left",
        annotation_font=dict(size=13, color="#7ee787"),
    )
    fig.add_hline(
        y=target_high,
        line_dash="dash",
        line_color="#e3b341",
        line_width=1.5,
    )
    fig.add_hline(
        y=target_low,
        line_dash="dash",
        line_color="#ff7b72",
        line_width=1.5,
    )
    fig.add_hline(
        y=3.0,
        line_dash="dot",
        line_color="#f85149",
        line_width=1.2,
    )

    if not window_df.empty:
        x_times = window_df["aest_dt"]

        # 1. BLUE: Actual sensor readings
        fig.add_trace(
            go.Scatter(
                x=x_times,
                y=window_df["glucose_mmol"],
                mode="lines+markers",
                name="Actual sensor readings (Blue)",
                line=dict(color="#58a6ff", width=2.2),
                marker=dict(size=5, color="#58a6ff"),
                hovertemplate="<b>Actual sensor reading</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
            )
        )

        # 2. GREEN: Smoothed glucose trend (where causal Kalman filtered series exists)
        kal_col = None
        for candidate in ("kalman_glucose_mmol", "kalman_mmol", "kalman_filtered"):
            if candidate in window_df.columns and window_df[candidate].notna().any():
                kal_col = candidate
                break
        if kal_col is not None:
            kal_y = pd.to_numeric(window_df[kal_col], errors="coerce").copy()
            # Break green line whenever consecutive valid Kalman points are > 6 minutes apart
            valid_kal = window_df.loc[kal_y.notna(), "aest_dt"]
            if len(valid_kal) >= 2:
                gap_mask = valid_kal.diff().dt.total_seconds().div(60.0) > 6.0
                gap_indices = valid_kal.index[gap_mask]
                # Insert explicit NaN break points right before each gap so Plotly never draws diagonal bridges
                kal_segments_x = []
                kal_segments_y = []
                prev_t = None
                for idx_row, row_w in window_df.iterrows():
                    yv = kal_y.loc[idx_row]
                    tv = row_w["aest_dt"]
                    if pd.isna(yv):
                        kal_segments_x.append(tv)
                        kal_segments_y.append(np.nan)
                    else:
                        if prev_t is not None and (tv - prev_t).total_seconds() > 360.0:
                            kal_segments_x.append(prev_t + timedelta(seconds=1))
                            kal_segments_y.append(np.nan)
                        kal_segments_x.append(tv)
                        kal_segments_y.append(float(yv))
                        prev_t = tv
            else:
                kal_segments_x = list(window_df["aest_dt"])
                kal_segments_y = list(kal_y)

            fig.add_trace(
                go.Scatter(
                    x=kal_segments_x,
                    y=kal_segments_y,
                    mode="lines",
                    connectgaps=False,
                    name="Smoothed glucose trend (Green)",
                    line=dict(color="#3fb950", width=3.0),
                    hovertemplate="<b>Smoothed glucose trend</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
                )
            )

        # Highlight current glucose position clearly
        last_row = window_df.iloc[-1]
        last_t = last_row["aest_dt"]
        last_g = float(last_row["glucose_mmol"])

        fig.add_trace(
            go.Scatter(
                x=[last_t],
                y=[last_g],
                mode="markers+text",
                name="Current glucose reading",
                text=[f"Now: {last_g:.1f} {interp.direction_arrow}"],
                textposition="top center",
                textfont=dict(size=13, color="#ffffff"),
                marker=dict(
                    size=13,
                    color="#ffffff",
                    line=dict(width=3, color="#58a6ff"),
                ),
                hovertemplate=f"<b>Current reading ({interp.direction_label})</b><br>%{{x|%I:%M %p}}: <b>{last_g:.1f} mmol/L</b><extra></extra>",
            )
        )

        # 3. PURPLE + SHADED AREA: Predicted glucose trajectory & uncertainty cone (separated from historical)
        f_map_fig = _resolve_forecasts_map(gnn_pred)
        kal_anchor = float(interp.kalman_mmol) if (interp.kalman_mmol is not None and np.isfinite(interp.kalman_mmol)) else last_g
        pts_t = [last_t]
        pts_p10 = [kal_anchor]
        pts_p50 = [kal_anchor]
        pts_p90 = [kal_anchor]
        for h_min in (15, 30, 60):
            p10, p50, p90 = f_map_fig.get(h_min, (None, None, None))
            if p50 is not None:
                pts_t.append(last_t + timedelta(minutes=h_min))
                pts_p50.append(p50)
                pts_p10.append(p10 if p10 is not None else p50)
                pts_p90.append(p90 if p90 is not None else p50)

        # Extend x-axis slightly to the right so the +60m purple forecast & "Now" label never get clipped
        if len(pts_t) > 1:
            # Shaded uncertainty band (p10 to p90)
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
            # Purple dotted median forecast trajectory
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

    # 4. LOGGED INSULIN NOTIFICATIONS (NovoRapid, Toujeo, Levemir)
    if insulin_events and not window_df.empty:
        brand_styles = {
            "NOVORAPID": {
                "label": "Logged NovoRapid (Amber ▼)",
                "short": "NR",
                "color": "#ffa657",
                "symbol": "triangle-down",
                "y_offset": 0.65,
                "text_pos": "top center",
            },
            "TOUJEO": {
                "label": "Logged Toujeo (Cyan ◆)",
                "short": "Toujeo",
                "color": "#39c5cf",
                "symbol": "diamond",
                "y_offset": 0.85,
                "text_pos": "top center",
            },
            "LEVEMIR": {
                "label": "Logged Levemir (Pink ■)",
                "short": "Levemir",
                "color": "#f778ba",
                "symbol": "square",
                "y_offset": -0.85,
                "text_pos": "bottom center",
            },
        }

        ts_numeric = window_df["aest_dt"].astype("int64").to_numpy()
        g_numeric = window_df["glucose_mmol"].to_numpy(dtype=float)

        grouped: Dict[str, List[Dict[str, Any]]] = {"NOVORAPID": [], "TOUJEO": [], "LEVEMIR": []}
        for ev in insulin_events:
            b = ev.get("brand", "")
            if b not in grouped:
                continue
            ev_ns = pd.Timestamp(ev["aest_dt"]).value
            g_at_ev = float(np.interp(ev_ns, ts_numeric, g_numeric))
            ev_copy = dict(ev)
            ev_copy["g_anchor"] = g_at_ev
            grouped[b].append(ev_copy)

            # Subtle vertical timestamp guide line for each logged injection
            fig.add_vline(
                x=ev["aest_dt"],
                line_dash="dot",
                line_width=1.2,
                line_color=brand_styles[b]["color"],
                opacity=0.45,
            )

        for b_key in ("NOVORAPID", "TOUJEO", "LEVEMIR"):
            evs = grouped[b_key]
            if not evs:
                continue
            st_cfg = brand_styles[b_key]
            xs = [e["aest_dt"] for e in evs]
            ys = [max(2.4, e["g_anchor"] + st_cfg["y_offset"]) for e in evs]
            labels = []
            hovers = []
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
                    marker=dict(
                        size=13,
                        color=st_cfg["color"],
                        symbol=st_cfg["symbol"],
                        line=dict(width=1.5, color="#0d1117"),
                    ),
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )

    y_max = 15.5
    if not window_df.empty:
        max_obs = float(window_df["glucose_mmol"].max())
        y_max = max(14.5, min(26.0, max_obs + 2.0))

    fig.update_layout(
        template="plotly_dark",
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

    # 0. Data Transparency & Target Range Bar
    badge_cls = f"hc-badge hc-badge-{interp.data_source_tone}"
    badge_dot = "🟢" if interp.data_source_tone == "real" else ("🧪" if interp.data_source_tone == "simulated" else "⚠️")
    st.markdown(
        f"""
        <div class="hc-banner-row" role="status" aria-label="Sensor data source and configured target range">
            <div>
                <span class="{badge_cls}">{badge_dot} {interp.data_source_badge}</span>
                &nbsp;&nbsp;<span>Configured Target Range: <strong>{target_low:.1f}–{target_high:.1f} mmol/L</strong></span>
            </div>
            <div style="color:#b1bac4; font-size:0.90rem;">
                Observational personal telemetry companion — not for insulin dosing decisions
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for w_msg in interp.warnings:
        st.warning(f"⚠️ **Sensor & Data Notice:** {w_msg}")

    # 1 & 2. PRIMARY GLUCOSE DISPLAY + DIRECTION & MOVEMENT
    g_display = f"{interp.glucose_mmol:.1f}" if interp.has_valid_glucose and interp.glucose_mmol is not None else "—"
    st.markdown(
        f"""
        <div class="hc-hero-card" role="region" aria-label="Current glucose reading">
            <div class="hc-eyebrow">Current Glucose</div>
            <div class="hc-glucose-row">
                <div>
                    <span class="hc-glucose-value">{g_display}</span>
                    <span class="hc-glucose-unit">mmol/L</span>
                </div>
                <div class="hc-trend-pill" aria-label="Glucose trend direction">
                    <span>{interp.direction_arrow}</span>
                    <span>{interp.direction_label}</span>
                </div>
            </div>
            <div class="hc-range-line">{interp.range_sentence}</div>
            <div class="hc-meta-line">
                <strong>Movement:</strong> {interp.rate_plain_english} &nbsp;·&nbsp;
                <strong>Latest reading:</strong> {interp.latest_time_str} ({interp.freshness_label})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 & 4. WHAT DOES THIS MEAN? + DO I NEED TO DO ANYTHING?
    col_mean, col_act = st.columns([1, 1], gap="medium")
    with col_mean:
        st.markdown(
            f"""
            <div class="hc-panel" role="region" aria-label="What does this mean">
                <div class="hc-eyebrow">What Does This Mean?</div>
                <div class="hc-panel-title">💬 {interp.what_this_means_title}</div>
                <div class="hc-panel-body">{interp.what_this_means_body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_act:
        st.markdown(
            f"""
            <div class="hc-panel hc-action-{interp.action_state_code}" role="region" aria-label="Do I need to do anything">
                <div class="hc-eyebrow">Do I Need To Do Anything?</div>
                <div class="hc-action-badge">{interp.action_state_icon} {interp.action_state_heading}</div>
                <div class="hc-panel-body">{interp.action_explanation}</div>
                <div class="hc-next-check">🕒 <strong>{interp.next_check_guidance}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 5. REDESIGNED RECENT GLUCOSE GRAPH
    st.markdown('<div class="hc-section-heading">Recent Glucose & Short-Term Trajectory</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hc-section-subtitle">'
        "This graph shows your recent glucose readings and the model's estimated short-term trajectory. "
        "Predictions are estimates, not guaranteed outcomes."
        "</div>",
        unsafe_allow_html=True,
    )

    win_choice = st.radio(
        "Time window to display:",
        options=["Last 3 hours", "Last 6 hours", "Last 12 hours", "Last 24 hours"],
        index=1,
        horizontal=True,
        key="hc_graph_window_hours",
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

    fig = _build_human_trajectory_figure(
        window_df=window_df,
        interp=interp,
        gnn_pred=gnn_pred,
        target_low=target_low,
        target_high=target_high,
        insulin_events=_logged_ins_events,
    )
    st.plotly_chart(fig, use_container_width=True)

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

        td1, td2, td3, td4 = st.columns(4)
        with td1:
            st.markdown(
                f"""
                <div class="hc-stat-card">
                    <div class="hc-stat-label">Time Within Target Today</div>
                    <div class="hc-stat-val">{t_in:.0f}%</div>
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
            template="plotly_dark",
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            height=95,
            margin=dict(l=10, r=10, t=6, b=28),
            xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False, tickfont=dict(size=12)),
            yaxis=dict(showticklabels=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=12.5)),
        )
        st.plotly_chart(bar_fig, use_container_width=True)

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

    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown(
            f"""
            <div class="hc-stat-card">
                <div class="hc-stat-label">Active rapid-acting insulin <span title="Model estimate from recorded bolus logs">ⓘ</span></div>
                <div class="hc-stat-val">{novo_u:.2f} units</div>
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
                <div class="hc-stat-sub"><strong>Source:</strong> Configured 8:15 PM schedule (Toujeo {toujeo_r:.2f} + Levemir {levemir_r:.2f} U/hr)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ic3:
        if carb_gm >= 0.01 or rem_carbs_g >= 1.0:
            carb_desc = f"~{rem_carbs_g:.0f} g still digesting · Today's logged total: {today_carbs_g:.0f} g ({today_meals_n} meal{'s' if today_meals_n != 1 else ''})"
        elif today_meals_n > 0:
            carb_desc = f"Earlier meals absorbed · Today's logged total: {today_carbs_g:.0f} g ({today_meals_n} meal{'s' if today_meals_n != 1 else ''})"
        else:
            carb_desc = "No logged meals recorded since midnight AEST"
        st.markdown(
            f"""
            <div class="hc-stat-card">
                <div class="hc-stat-label">Estimated carbohydrate absorption <span title="Model estimate from logged meals">ⓘ</span></div>
                <div class="hc-stat-val">{carb_gm:.2f} g/min</div>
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

        pc1, pc2, pc3, pc4, pc5 = st.columns(5)
        with pc1:
            st.metric(
                "Time in Range",
                f"{p_tir:.1f}%",
                help=f"Time in Range (TIR) — the percentage of recorded readings within your {target_low:.1f}–{target_high:.1f} mmol/L target range.",
            )
        with pc2:
            st.metric(
                "Time Below Range",
                f"{p_tbr:.1f}%",
                help=f"Time Below Range (TBR) — the percentage of recorded readings below {target_low:.1f} mmol/L.",
            )
        with pc3:
            st.metric(
                "Time Above Range",
                f"{p_tar:.1f}%",
                help=f"Time Above Range (TAR) — the percentage of recorded readings above {target_high:.1f} mmol/L.",
            )
        with pc4:
            st.metric(
                "Typical Glucose",
                f"{p_med:.1f} mmol/L",
                help=f"Median glucose ({p_med:.1f} mmol/L) — your typical midpoint reading over this period. Average (mean) glucose was {p_mean:.1f} mmol/L.",
            )
        with pc5:
            fluct_word = "Moderate fluctuation" if p_cv <= 36.0 else "Higher fluctuation"
            st.metric(
                "Glucose Variability",
                f"{p_cv:.1f}%",
                help=f"Coefficient of Variation (CV%) — how much your glucose readings fluctuate ({fluct_word}; standard reference benchmark is 36% or under).",
            )

    # 8. ADVANCED INTELLIGENCE & SENSOR DIAGNOSTICS (Collapsed by default)
    st.markdown("")
    with st.expander("🔬 Advanced Intelligence & Sensor Diagnostics", expanded=False):
        st.caption(
            "Engineering, physics-informed pharmacokinetic, and Sequence-STGNN diagnostics preserved for technical review."
        )
        wear_days = wear_h / 24.0
        sensor_serial = latest_dict.get("sensor_serial") or "SENSOR"
        st.progress(
            min(1.0, max(0.0, wear_h / 360.0)),
            text=(
                f"FreeStyle Libre 2 Plus Wear: Day {wear_days:.1f} / 15 ({wear_h:.1f} / 360.0h · Serial {sensor_serial}) | "
                f"Model: {gnn_pred.get('model_version', 'PhysionSTGNN-v3.0-8Node')} {gnn_pred.get('sequence_shape', '[30, 8, 5]')}"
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
                + f"- **Feature Grid:** `T=30 min × N=8 nodes × F=5 channels`"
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
                f"- **NODE-02 (`PLASMA_BG_DECONV`):** `SCHEDULED_PK` (~8m Fick vascular lag)\n"
                f"- **NODE-03..06 (`CARB / 3-INSULIN`):** `SCHEDULED_PK` / Manual Event Logs\n"
                f"- **NODE-07 (`FITBIT_VERSA_TWIN`):** `SIMULATED` (Digital-twin placeholder)\n"
                f"- **Database Backend:** Neon Serverless PostgreSQL (`ap-southeast-2`) · `{len(df_all)}` loaded records"
            )

        with st.expander("📘 Plain-English glossary of technical diagnostics", expanded=False):
            st.markdown(
                "- **Sequence-STGNN:** Spatio-Temporal Graph Neural Network analyzing 30 minutes of interaction across 8 physiological compartments.\n"
                "- **Kalman Filter & Rate of Change (RoC):** Mathematical smoothing filter estimating true interstitial glucose speed in `mmol/L/min` while filtering sensor jitter.\n"
                "- **p10 / p50 / p90 Prediction Intervals:** `p50` is the midpoint trajectory estimate; `p10` and `p90` represent the lower (10th percentile) and upper (90th percentile) uncertainty bounds.\n"
                "- **Fick Vascular Lag (`NODE-02 → NODE-01`):** Interstitial fluid inside the arm typically trails capillary blood glucose by roughly 5–10 minutes during rapid changes.\n"
                "- **Data Provenance:** Identifies whether a compartment comes from a physical sensor (`PHYSICAL`), pharmacokinetic math (`SCHEDULED_PK`), or a research placeholder (`SIMULATED`)."
            )
