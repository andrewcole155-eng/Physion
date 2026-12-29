"""
Applies the Human-Centred Design, Readability, Accessibility & Scientific Integrity Redesign
to app/dashboard/human_console.py and app/dashboard/dashboard.py while preserving 100% of
underlying STGNN, Kalman, PK, and Polar Vantage M3 calculations.
"""
import ast
from pathlib import Path

# ==============================================================================
# 1. PATCH app/dashboard/human_console.py BY AST FUNCTION BOUNDARIES (CLEAN, COMPLETE FUNCTIONS)
# ==============================================================================
hc_path = Path("app/dashboard/human_console.py")
src = hc_path.read_text("utf-8")

# Add structured fields to GlucoseInterpretation (with defaults so all existing callers remain 100% compatible)
old_interp_tail = """    forecast_is_uncertain: bool = False
    warnings: List[str] = field(default_factory=list)"""

new_interp_tail = """    forecast_is_uncertain: bool = False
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
    meal_period_label: str = "" """

if "sensor_connection_state:" not in src:
    assert old_interp_tail in src, "Could not locate GlucoseInterpretation tail"
    src = src.replace(old_interp_tail, new_interp_tail.rstrip(), 1)

NEW_FUNCTIONS: dict[str, str] = {}

# --- Complete Updated Function 1: inject_accessible_console_css ---
NEW_FUNCTIONS["inject_accessible_console_css"] = '''def inject_accessible_console_css() -> None:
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
        @media (max-width: 768px) {
            .hc-glucose-value { font-size: 3.0rem; }
            .hc-hero-card, .hc-panel { padding: 18px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )'''

# --- Complete Updated Function 2: _classify_movement ---
NEW_FUNCTIONS["_classify_movement"] = '''def _classify_movement(roc_mmol_min: Optional[float]) -> Tuple[str, str, str]:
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
    return "→", "Stable", f"Stable (minimal recent change · {roc_mmol_min:+.2f} mmol/L per min)"'''

# --- Complete Updated Function 3: evaluate_human_glucose_status ---
NEW_FUNCTIONS["evaluate_human_glucose_status"] = '''def evaluate_human_glucose_status(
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
            freshness_label = "just updated (<2 min ago)"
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

    spread_30 = (f30_p90 - f30_p10) if (f30_p10 is not None and f30_p90 is not None) else None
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
            f"Predicted (+30 min): ~{f30_p50:.1f} mmol/L (flagged as an unusual model jump from current {g:.1f} mmol/L — treat with caution)."
        )
        conf_plain = "Low confidence — predicted change is unusually steep; rely on actual sensor readings."
    else:
        band30 = f" (model uncertainty band {f30_p10:.1f}–{f30_p90:.1f} mmol/L)" if (f30_p10 is not None and f30_p90 is not None) else ""
        bit60 = f" · Predicted (+60 min): ~{f60_p50:.1f} mmol/L" if f60_p50 is not None else ""
        pred_plain = f"Predicted (+30 min): ~{f30_p50:.1f} mmol/L{band30}{bit60}."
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
    elif g <= (target_low_mmol + 0.7) and roc_v <= -ROC_SLOW_THRESHOLD:
        mean_title = "Approaching your lower target boundary"
        mean_body = f"Your actual glucose is {g:.1f} mmol/L and {dir_label.lower()}, moving closer to your {target_low_mmol:.1f} mmol/L lower boundary."
        act_code = "ATTENTION_REQUIRED"
        act_head = "Additional attention may be needed"
        act_icon = "⚠️"
        act_cat = "Monitoring reminder"
        act_why = f"Glucose ({g:.1f} mmol/L) is within 0.7 mmol/L of your lower boundary and trending downward ({roc_v*60:+.1f} mmol/L/hr)."
        act_exp = "Pay attention to any early low-glucose symptoms and follow your personal diabetes management plan rather than waiting if you feel low."
        next_chk = "Check your glucose again within 10–15 minutes."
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
    elif (f30_p50 is not None and (f30_p50 < target_low_mmol or f30_p50 > target_high_mmol)) or abs(roc_v) >= ROC_SLOW_THRESHOLD:
        mean_title = f"{dir_label} within target range"
        mean_body = f"Your actual glucose ({g:.1f} mmol/L) is within your {target_low_mmol:.1f}–{target_high_mmol:.1f} mmol/L target range and is {dir_label.lower()}."
        act_code = "KEEP_AN_EYE"
        act_head = "Keep an eye on this"
        act_icon = "👀"
        act_cat = "Monitoring reminder"
        act_why = (
            f"Glucose is moving gradually ({roc_v*60:+.1f} mmol/L/hr) or the exploratory 30-minute forecast (~{f30_p50:.1f} mmol/L) approaches a target boundary."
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
    )'''

# --- Complete Updated Function 4: _enrich_interpretation_with_pk_and_forecast ---
NEW_FUNCTIONS["_enrich_interpretation_with_pk_and_forecast"] = '''def _enrich_interpretation_with_pk_and_forecast(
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
            f"Rapid-acting insulin from an earlier logged dose may still be working (estimated ~{novo_u:.2f} U remaining) "
            f"while your body continues absorbing carbohydrates from a logged meal (estimated ~{rem_carbs_g:.0f} g still digesting)."
        )
    elif has_active_ins:
        plain_pk_sentences.append(
            f"Rapid-acting insulin from an earlier logged dose is estimated to still be active (~{novo_u:.2f} U remaining; population model estimate), "
            "with little or no logged meal carbohydrate remaining."
        )
    elif has_active_carbs:
        plain_pk_sentences.append(
            f"Carbohydrates from a recently logged meal are estimated to be absorbing (~{rem_carbs_g:.0f} g remaining), "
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
                f"Estimated active rapid insulin (~{novo_u:.2f} U from logs) is present while glucose is {g_now:.1f} mmol/L with minimal logged carbs remaining."
            )
            interp.action_explanation = (
                "Remaining rapid-acting insulin from an earlier logged dose may continue pulling glucose downward over the next 60–90 minutes."
            )
            interp.next_check_guidance = "Check your glucose trend again in 15–20 minutes."

    # Preserve complete technical NODE-01..15 diagnostics cleanly for Level 3 ("Explore your physiological insights")
    therm = gnn_pred.get("ambient_thermal") or {}
    vaso_amb = float(therm.get("vasodilation_factor", 1.0) or 1.0)
    t_app = float(therm.get("apparent_temp_c", 24.5) or 24.5)
    tech_list: List[str] = [f"Time-of-day window: {period_label} — {period_phys_note}"]
    if has_active_carbs:
        tech_list.append(
            f"NODE-03 (Enteric Carb Absorption — Derived estimate): ~{rem_carbs_g:.0f} g remaining ({carb_gm:.2f} g/min appearance rate from logged meals)."
        )
    if has_active_ins:
        tech_list.append(
            f"NODE-04 (NovoRapid PK — Derived estimate): ~{novo_u:.2f} U estimated active IOB from logged bolus events."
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
    interp.technical_drivers_list = tech_list'''

# --- Complete Updated Function 5: _render_polar_tailwinds_vs_headwinds_panel ---
NEW_FUNCTIONS["_render_polar_tailwinds_vs_headwinds_panel"] = '''def _render_polar_tailwinds_vs_headwinds_panel(p_intel: Any) -> None:
    """
    Human-Centred Section 5 Renderer: 'What might be influencing your glucose?'
    Displays 6 explicit transparency attributes per factor without equating correlation to causation.
    """
    st.markdown(
        '<div class="hc-section-heading">What might be influencing your glucose?</div>',
        unsafe_allow_html=True,
    )
    if not getattr(p_intel, "is_connected", False):
        st.info(
            "⌚ **Wearable physiological signals currently unavailable:** No synced Polar Vantage M3 heart-rate, activity, "
            "HRV, sleep, or skin-temperature readings were found. Glucose tracking continues normally without wearable context."
        )
        return

    st.markdown(
        f'<div class="hc-section-subtitle">'
        f'Observational signals from your Polar Vantage M3 (<strong>{p_intel.summary_pill}</strong>). '
        f'These measurements represent <em>possible influences and associations</em>, not proven causes of glucose change.'
        f'</div>',
        unsafe_allow_html=True,
    )

    def _draw_factor_card(f_item: Any, icon_prefix: str) -> None:
        st.markdown(
            f"""
            <div class="hc-factor-card">
                <div style="font-weight:700; font-size:1.03rem; color:#ffffff; margin-bottom:6px;">
                    {icon_prefix} {f_item.title}
                </div>
                <div style="margin-bottom:8px;">{f_item.explanation}</div>
                <div class="hc-factor-meta">
                    <div><strong>Measured / derived value:</strong> {f_item.actual_value_str}</div>
                    <div><strong>Signal type:</strong> <span class="hc-prov-tag">{f_item.data_category}</span></div>
                    <div><strong>Personal baseline comparison:</strong> {f_item.baseline_status}</div>
                    <div><strong>Signal reliability:</strong> {f_item.reliability_status}</div>
                    <div><strong>Relationship to glucose:</strong> {f_item.evidence_level}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_sup, col_mon = st.columns(2, gap="medium")
    with col_sup:
        st.markdown("##### 🌿 Potentially supportive factors")
        sup_list = getattr(p_intel, "supportive_factors", None) or getattr(p_intel, "tailwinds", [])
        if sup_list:
            for item in sup_list:
                _draw_factor_card(item, "🌿")
        else:
            st.caption("No distinct supportive wearable activity or sleep recovery signals stand out right now.")

    with col_mon:
        st.markdown("##### 🔍 Factors worth monitoring")
        mon_list = getattr(p_intel, "monitoring_factors", None) or getattr(p_intel, "headwinds", [])
        if mon_list:
            for item in mon_list:
                _draw_factor_card(item, "🔍")
        else:
            st.caption("No elevated heart-rate, active-insulin overlap, or disrupted-sleep flags are active right now.")'''

# Apply function replacements cleanly via AST line offsets (bottom-to-top so line numbers don't shift)
tree = ast.parse(src)
lines = src.splitlines()
replacements = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in NEW_FUNCTIONS:
        start_0 = node.decorator_list[0].lineno - 1 if node.decorator_list else node.lineno - 1
        end_0 = node.end_lineno
        replacements.append((start_0, end_0, node.name, NEW_FUNCTIONS[node.name]))

assert len(replacements) == len(NEW_FUNCTIONS), f"Expected {len(NEW_FUNCTIONS)} AST matches, got {len(replacements)}"
for s0, e0, fname, new_code in sorted(replacements, key=lambda x: -x[0]):
    lines[s0:e0] = new_code.splitlines()
    print(f"[OK] Replaced complete function `{fname}` (L{s0+1}..{e0})")

src = "\n".join(lines) + "\n"

# ==============================================================================
# 2. REORGANISE render_human_centred_console1 INTO THE 3-LEVEL PROGRESSIVE DISCLOSURE HIERARCHY
# ==============================================================================
old_top_block_start = "    # 0. Data Transparency & Target Range Bar"
old_graph_anchor = "    # 5. REDESIGNED RECENT GLUCOSE GRAPH"
assert old_top_block_start in src and old_graph_anchor in src, "Could not locate Level 1-2 block in render_human_centred_console1"

new_level1_and_level2_block = '''    # Resolve authoritative active NovoRapid & Carbs before rendering Level 2 so explanations are complete & jargon-free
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

    g_display = f"{interp.glucose_mmol:.1f}" if (interp.has_valid_glucose and interp.glucose_mmol is not None) else "—"
    if interp.range_status_code == "IN_RANGE":
        r_pill_cls, r_pill_icon = "hc-range-pill hc-range-in", "✓"
    elif interp.range_status_code in ("ABOVE_RANGE", "HIGH"):
        r_pill_cls, r_pill_icon = "hc-range-pill hc-range-above", "▲"
    elif interp.range_status_code in ("BELOW_RANGE", "URGENT_LOW"):
        r_pill_cls, r_pill_icon = "hc-range-pill hc-range-below", "▼"
    else:
        r_pill_cls, r_pill_icon = "hc-range-pill hc-range-unknown", "—"

    st.markdown(
        f"""
        <div class="hc-hero-card" role="region" aria-label="Current glucose reading">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
                <div class="hc-eyebrow">Current Glucose · <span class="hc-prov-tag">Actual sensor measurement</span></div>
                <div style="font-size:0.88rem; color:#c9d1d9;">Observational companion — not for insulin or carb dosing decisions</div>
            </div>
            <div class="hc-glucose-row">
                <div>
                    <span class="hc-glucose-value">{g_display}</span>
                    <span class="hc-glucose-unit">mmol/L</span>
                </div>
                <div class="hc-trend-pill" aria-label="Glucose movement direction">
                    <span>{interp.direction_arrow}</span>
                    <span>{interp.direction_label}</span>
                </div>
            </div>
            <div>
                <span class="{r_pill_cls}">{r_pill_icon} {interp.range_sentence}</span>
            </div>
            <div class="hc-meta-grid">
                <div><strong>Rate of change:</strong> {interp.rate_plain_english}</div>
                <div><strong>Sensor freshness:</strong> {interp.latest_time_str} ({interp.freshness_label})</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==========================================================================
    # LEVEL 2 — PERSONAL GLUCOSE INTERPRETATION & ACTION PANEL
    # ==========================================================================
    col_mean, col_act = st.columns([1.05, 0.95], gap="medium")
    with col_mean:
        st.markdown(
            f"""
            <div class="hc-panel" role="region" aria-label="What does this mean">
                <div class="hc-eyebrow">What does this mean?</div>
                <div class="hc-panel-title">{interp.what_this_means_title}</div>
                <div class="hc-panel-body">{interp.what_this_means_body}</div>
                <div class="hc-pred-box">
                    <div style="margin-bottom:4px;">
                        <strong>Predicted glucose movement</strong> &nbsp;<span class="hc-prov-tag">Model prediction</span>
                    </div>
                    <div>{interp.prediction_summary_plain}</div>
                    <div style="margin-top:6px; font-size:0.90rem; color:#c9d1d9;">
                        <strong>How confident is the prediction?</strong> {interp.prediction_confidence_plain}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_act:
        st.markdown(
            f"""
            <div class="hc-panel hc-action-{interp.action_state_code}" role="region" aria-label="What should I do now">
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
                    <div class="hc-eyebrow" style="margin-bottom:0;">What should I do now?</div>
                    <span class="hc-prov-tag">{interp.action_category_badge}</span>
                </div>
                <div class="hc-action-badge">{interp.action_state_icon} {interp.action_state_heading}</div>
                <div class="hc-panel-body">
                    <div style="margin-bottom:8px;"><strong>Why this status is shown:</strong> {interp.action_why_status}</div>
                    <div>{interp.action_explanation}</div>
                </div>
                <div class="hc-next-check">
                    <strong>What to monitor next:</strong> {interp.next_check_guidance}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Simplified Wearable Physiology Section (Correlation-safe, 6 transparency fields per factor)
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

'''

# Indent existing Sections 5, 6, 7, 8 inside the Level 3 progressive disclosure expander!
s_idx = src.index(old_top_block_start)
g_idx = src.index(old_graph_anchor)
tail_sections = src[g_idx:]

# Update trajectory graph title to match plain-language hierarchy ("Actual Glucose & Predicted Trajectory")
tail_sections = tail_sections.replace(
    "Recent Glucose & Short-Term Trajectory",
    "Actual Sensor Glucose & Predicted Trajectory",
    1,
)
# Default Polar HR overlay checkbox to False so primary trajectory plot stays visually calm until toggled on
tail_sections = tail_sections.replace(
    '"⌚ Overlay Polar 5-min Heart Rate (BPM)",\n            value=True,',
    '"⌚ Overlay Polar 5-min Heart Rate (BPM)",\n            value=False,',
)

indented_tail = "\n".join(("    " + ln if ln.strip() else "") for ln in tail_sections.splitlines()) + "\n"
src = src[:s_idx] + new_level1_and_level2_block + indented_tail

hc_path.write_text(src, "utf-8")
print("[OK] Rebuilt Console 1 into 3-Level Progressive Disclosure Hierarchy in app/dashboard/human_console.py!")

# ==============================================================================
# 3. MOVE TECHNICAL MRV BANNER IN app/dashboard/dashboard.py INTO AN EXPANDER SO IT DOES NOT CLUTTER ABOVE LEVEL 1
# ==============================================================================
dash_path = Path("app/dashboard/dashboard.py")
d_src = dash_path.read_text("utf-8")
old_mrv_call = "render_console1_mrv_summary("
if old_mrv_call in d_src and 'with st.expander("📐 Technical Seq-STGNN & MRV Telemetry Briefing"' not in d_src:
    d_lines = d_src.splitlines()
    for idx, ln in enumerate(d_lines):
        if "render_console1_mrv_summary(" in ln and not ln.strip().startswith("def "):
            indent = ln[: len(ln) - len(ln.lstrip())]
            # Find closing paren of this call
            end_idx = idx
            while end_idx < len(d_lines) and ")" not in d_lines[end_idx]:
                end_idx += 1
            wrapped = [f'{indent}with st.expander("📐 Technical Seq-STGNN & MRV Telemetry Briefing (Advanced)", expanded=False):']
            for k in range(idx, end_idx + 1):
                wrapped.append("    " + d_lines[k])
            # Place it BELOW render_human_centred_console1 if render_human_centred_console1 immediately follows, or keep collapsed cleanly
            d_lines[idx : end_idx + 1] = wrapped
            print(f"[OK] Collapsed technical MRV header into progressive-disclosure expander in dashboard.py (L{idx+1})")
            break
    dash_path.write_text("\n".join(d_lines) + "\n", "utf-8")
