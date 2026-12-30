# app/ml/polar_glycemic_intelligence.py
"""
Human-Centred Wearable Physiological Context Evaluator (connected smartwatch).
Non-clinical observational module:
- Distinguishes correlation / exploratory associations from established physiology.
- Never equates spot low HRV with confirmed cortisol elevation or sympathetic activation.
- Never claims wrist skin temperature proves faster subcutaneous insulin absorption.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import text
from app.database.sqlite import SessionLocal

AEST_TZ = ZoneInfo("Australia/Brisbane")


@dataclass
class PhysiologicalFactorCard:
    category: str               # "SUPPORTIVE" or "MONITOR"
    title: str                  # Plain-language title
    explanation: str            # Calm everyday explanation (correlation-safe)
    actual_value_str: str       # Measured / derived value with units
    data_category: str          # "Actual sensor measurement" | "Derived calculation" | "Physiological interpretation"
    baseline_status: str        # Comparison to personal baseline (or explicit calibration notice)
    reliability_status: str     # Signal reliability & freshness
    evidence_level: str         # "Established physiological relationship" | "Exploratory association (model interpretation)"
    priority: int = 1


@dataclass
class PolarConsole1Intelligence:
    is_connected: bool = False
    summary_pill: str = "Wearable data unavailable"
    net_pressure_label: str = "No wearable signals active"
    effective_novo_tau_min: float = 55.0
    vasodilation_factor: float = 1.0
    sensitivity_mod: float = 1.0
    latest_hr_bpm: Optional[float] = None
    resting_hr_est: Optional[float] = None
    steps_today: Optional[int] = None
    active_kcal: Optional[float] = None
    hrv_rmssd_ms: Optional[float] = None
    ans_charge: Optional[float] = None
    sleep_score: Optional[float] = None
    skin_temp_c: Optional[float] = None
    skin_delta_c: Optional[float] = None
    supportive_factors: List[PhysiologicalFactorCard] = field(default_factory=list)
    monitoring_factors: List[PhysiologicalFactorCard] = field(default_factory=list)
    # Backward-compatible aliases so any external caller still works seamlessly
    tailwinds: List[PhysiologicalFactorCard] = field(default_factory=list)
    headwinds: List[PhysiologicalFactorCard] = field(default_factory=list)
    level2_plain_context: str = ""
    escalate_to_monitor: bool = False


def fetch_polar_continuous_hr_aest(start_aest: datetime, end_aest: datetime) -> pd.DataFrame:
    """Extracts 5-minute continuous optical HR samples from polar_telemetry_raw aligned to Brisbane AEST."""
    try:
        d_min = (start_aest.date() - timedelta(days=1)).isoformat()
        with SessionLocal() as db:
            rows = db.execute(
                text(
                    """
                    SELECT record_key, payload_json
                    FROM polar_telemetry_raw
                    WHERE stream_type = 'CONTINUOUS_HR'
                      AND record_key >= :dmin
                    ORDER BY record_key ASC
                    """
                ),
                {"dmin": d_min},
            ).mappings().all()
    except Exception:
        return pd.DataFrame(columns=["aest_dt", "hr_bpm"])

    pts: List[Tuple[datetime, float]] = []
    for r in rows:
        try:
            payload = json.loads(r["payload_json"])
        except Exception:
            continue
        day_str = str(payload.get("date") or r["record_key"])[:10]
        samples = payload.get("heart_rate_samples") or payload.get("samples") or []
        if not isinstance(samples, list):
            continue
        for s in samples:
            if not isinstance(s, dict):
                continue
            hr = s.get("heart_rate")
            stime = s.get("sample_time")
            if hr is None or not stime:
                continue
            try:
                dt_local = datetime.fromisoformat(f"{day_str}T{stime}").replace(tzinfo=AEST_TZ)
                if start_aest <= dt_local <= (end_aest + timedelta(minutes=10)):
                    pts.append((dt_local, float(hr)))
            except Exception:
                continue

    if not pts:
        return pd.DataFrame(columns=["aest_dt", "hr_bpm"])
    df = pd.DataFrame(pts, columns=["aest_dt", "hr_bpm"]).drop_duplicates(subset=["aest_dt"]).sort_values("aest_dt")
    return df.reset_index(drop=True)


def evaluate_polar_glycemic_intelligence(
    glucose_mmol: Optional[float],
    roc_mmol_min: Optional[float],
    novo_iob_u: float,
    rem_carbs_g: float,
    forecast_30m_p50: Optional[float] = None,
    target_low: float = 3.9,
    target_high: float = 10.0,
    polar_rows_override: Optional[List[Dict[str, Any]]] = None,
) -> PolarConsole1Intelligence:
    """
    Evaluates connected smartwatch telemetry into scientifically cautious, transparent
    'Potentially supportive factors' and 'Factors worth monitoring'.
    """
    out = PolarConsole1Intelligence()
    rows: List[Dict[str, Any]] = []
    if polar_rows_override is not None:
        rows = polar_rows_override
    else:
        try:
            with SessionLocal() as db:
                db_rows = db.execute(
                    text(
                        "SELECT node_id, primary_value, unit, secondary_json, "
                        "vasodilation_factor, insulin_sensitivity_mod, updated_utc "
                        "FROM polar_node_snapshots"
                    )
                ).mappings().all()
                rows = [dict(r) for r in db_rows]
        except Exception:
            return out

    if not rows:
        return out

    nmap = {r["node_id"]: dict(r) for r in rows}
    meta: Dict[str, Dict[str, Any]] = {}
    for nid, r in nmap.items():
        raw_j = r.get("secondary_json")
        if isinstance(raw_j, dict):
            meta[nid] = raw_j
        else:
            try:
                meta[nid] = json.loads(raw_j or "{}")
            except Exception:
                meta[nid] = {}

    n07 = nmap.get("NODE-07") or nmap.get("NODE-12") or {}
    m07 = meta.get("NODE-07") or meta.get("NODE-12") or {}
    n13 = nmap.get("NODE-13") or {}
    m13 = meta.get("NODE-13") or {}
    n14 = nmap.get("NODE-14") or {}
    m14 = meta.get("NODE-14") or {}
    n15 = nmap.get("NODE-15") or {}
    m15 = meta.get("NODE-15") or {}

    out.latest_hr_bpm = float(m07["latest_hr_bpm"]) if m07.get("latest_hr_bpm") is not None else (
        float(n07["primary_value"]) if (n07.get("primary_value") is not None and "bpm" in str(n07.get("unit", ""))) else None
    )
    hr_rng = m07.get("hr_range_today")
    if isinstance(hr_rng, list) and len(hr_rng) == 2 and hr_rng[0] is not None:
        out.resting_hr_est = float(hr_rng[0])

    out.steps_today = int(m07["steps_today"]) if m07.get("steps_today") is not None else None
    out.active_kcal = float(m07["active_kcal"]) if m07.get("active_kcal") is not None else None
    hr_time_str = str(m07.get("latest_hr_time") or "Recent sync")

    out.hrv_rmssd_ms = float(n13["primary_value"]) if n13.get("primary_value") is not None else None
    out.ans_charge = float(m13["ans_charge"]) if m13.get("ans_charge") is not None else None
    ecg_hrv_status = str(m13.get("ecg_hrv_status") or "")
    ptt_ms = float(m13["pulse_transit_time_sys_ms"]) if m13.get("pulse_transit_time_sys_ms") is not None else None

    out.sleep_score = float(n14["primary_value"]) if n14.get("primary_value") is not None else None
    deep_min = float(m14["deep_sleep_min"]) if m14.get("deep_sleep_min") is not None else None

    out.skin_temp_c = float(m15["skin_temp_celsius"]) if m15.get("skin_temp_celsius") is not None else None
    sleep_temp_delta = float(m15["sleep_temp_delta_c"]) if m15.get("sleep_temp_delta_c") is not None else None
    out.skin_delta_c = float(m15["effective_delta_c"]) if m15.get("effective_delta_c") is not None else None
    out.vasodilation_factor = float(n15.get("vasodilation_factor") or 1.0)
    out.effective_novo_tau_min = round(max(38.0, min(68.0, 55.0 / max(0.85, out.vasodilation_factor))), 1)
    out.sensitivity_mod = float(n13.get("insulin_sensitivity_mod") or n07.get("insulin_sensitivity_mod") or 1.0)

    has_any = any(v is not None for v in (out.latest_hr_bpm, out.steps_today, out.hrv_rmssd_ms, out.sleep_score, out.skin_temp_c))
    if not has_any:
        return out

    out.is_connected = True
    g = glucose_mmol if glucose_mmol is not None else 6.0
    roc_hr = (roc_mmol_min or 0.0) * 60.0
    f30 = forecast_30m_p50 if forecast_30m_p50 is not None else g

    # 1. PHYSICAL ACTIVITY & HEART RATE
    if out.latest_hr_bpm is not None:
        hr_baseline_txt = (
            f"Within today's observed range ({int(hr_rng[0])}–{int(hr_rng[1])} bpm)"
            if (isinstance(hr_rng, list) and len(hr_rng) == 2 and hr_rng[0] is not None)
            else "Personal multi-day resting baseline still forming"
        )
        if out.resting_hr_est is not None and out.latest_hr_bpm >= (out.resting_hr_est + 25.0):
            hr_baseline_txt = f"Elevated (+{out.latest_hr_bpm - out.resting_hr_est:.0f} bpm above today's lowest resting reading of {out.resting_hr_est:.0f} bpm)"

        if 92.0 <= out.latest_hr_bpm <= 142.0 and novo_iob_u >= 0.7 and (g <= 5.8 or f30 <= 4.5 or roc_hr < -0.9):
            out.monitoring_factors.append(
                PhysiologicalFactorCard(
                    category="MONITOR",
                    title="Elevated heart rate while rapid insulin is estimated active",
                    explanation=(
                        "Physical movement while rapid-acting insulin is still working may be associated with faster glucose decreases "
                        "than during quiet rest."
                    ),
                    actual_value_str=f"{out.latest_hr_bpm:.0f} bpm (with about {novo_iob_u:.2f} U estimated active insulin)",
                    data_category="Actual sensor measurement (smartwatch optical heart rate) + Derived calculation (logged IOB)",
                    baseline_status=hr_baseline_txt,
                    reliability_status=f"Reliable optical wrist HR ({hr_time_str})",
                    evidence_level="Established physiological relationship (exercise + active insulin interaction)",
                    priority=3,
                )
            )
            out.escalate_to_monitor = True
        elif 92.0 <= out.latest_hr_bpm <= 142.0 and g > 8.2:
            out.supportive_factors.append(
                PhysiologicalFactorCard(
                    category="SUPPORTIVE",
                    title="Moderate aerobic heart rate during above-average glucose",
                    explanation="Steady physical movement helps working muscles take up glucose directly from the bloodstream.",
                    actual_value_str=f"{out.latest_hr_bpm:.0f} bpm",
                    data_category="Actual sensor measurement (smartwatch optical heart rate)",
                    baseline_status=hr_baseline_txt,
                    reliability_status=f"Reliable optical wrist HR ({hr_time_str})",
                    evidence_level="Established physiological relationship (muscular glucose uptake)",
                    priority=2,
                )
            )
        elif out.latest_hr_bpm > 142.0:
            out.monitoring_factors.append(
                PhysiologicalFactorCard(
                    category="MONITOR",
                    title="High-intensity heart rate zone",
                    explanation=(
                        "Vigorous effort can sometimes be associated with temporary stress-hormone glucose rises, "
                        "followed later by increased insulin sensitivity."
                    ),
                    actual_value_str=f"{out.latest_hr_bpm:.0f} bpm",
                    data_category="Actual sensor measurement (smartwatch optical heart rate)",
                    baseline_status=hr_baseline_txt,
                    reliability_status=f"Optical wrist HR ({hr_time_str}; motion artifacts possible at peak intensity)",
                    evidence_level="Established physiological relationship (individual response varies)",
                    priority=2,
                )
            )

    if out.steps_today is not None and out.steps_today >= 2000:
        step_val_str = (
            f"{out.steps_today:,} steps"
            + (f" · {out.active_kcal:.0f} active kcal" if out.active_kcal is not None else "")
            + (f" · Latest HR {out.latest_hr_bpm:.0f} bpm" if out.latest_hr_bpm is not None else "")
        )
        _high_act_low_risk = (
            out.steps_today >= 15000
            and (
                (glucose_mmol is not None and glucose_mmol <= (target_low + 1.6))
                or (forecast_30m_p50 is not None and forecast_30m_p50 <= (target_low + 1.2))
                or (roc_mmol_min is not None and roc_mmol_min <= -0.04 and novo_iob_u >= 0.5)
            )
        )
        if _high_act_low_risk:
            out.monitoring_factors.append(
                PhysiologicalFactorCard(
                    category="MONITOR",
                    title="High daily activity with lower or falling glucose",
                    explanation=(
                        "High daily step volume (≥15,000 steps) can increase background insulin sensitivity "
                        "and overnight glucose uptake. Combined with lower or falling glucose or active insulin, "
                        "this can amplify downward drift."
                    ),
                    actual_value_str=step_val_str,
                    data_category="Actual sensor measurement (smartwatch motion & heart-rate sensors)",
                    baseline_status="High-volume activity day (≥15,000 steps) — heightened post-activity insulin sensitivity",
                    reliability_status="Reliable daily wearable counter (synced from connected smartwatch)",
                    evidence_level="Established physiological relationship (individual response varies)",
                    priority=3,
                )
            )
        else:
            step_base = (
                "Above typical sedentary threshold (≥6,500 steps)"
                if out.steps_today >= 6500
                else "Moderate daytime movement recorded so far today"
            )
            out.supportive_factors.append(
                PhysiologicalFactorCard(
                    category="SUPPORTIVE",
                    title="Recent physical activity and step volume",
                    explanation=(
                        "Regular daily movement is generally associated with steadier background insulin sensitivity "
                        "compared with completely sedentary days."
                    ),
                    actual_value_str=step_val_str,
                    data_category="Actual sensor measurement (smartwatch motion & heart-rate sensors)",
                    baseline_status=step_base,
                    reliability_status="Reliable daily wearable counter (synced from connected smartwatch)",
                    evidence_level="Established physiological relationship",
                    priority=2 if out.steps_today >= 6500 else 1,
                )
            )

    # 2. HRV / AUTONOMIC SIGNALS (Strictly correlation-safe — no cortisol claims!)
    if out.hrv_rmssd_ms is not None or out.ans_charge is not None:
        no_base = ("NO_BASELINE" in ecg_hrv_status) or (out.ans_charge is None)
        hrv_val_str = (
            f"{out.hrv_rmssd_ms:.1f} ms RMSSD"
            + (f" · Pulse transit time {ptt_ms:.0f} ms" if ptt_ms is not None else "")
            if out.hrv_rmssd_ms is not None
            else f"ANS score {out.ans_charge:+.1f}"
        )
        base_txt = (
            "Personal baseline not yet established (requires at least 3 overnight sleeps to calibrate personal HRV range)"
            if no_base
            else (
                f"Below your personal overnight baseline (ANS {out.ans_charge:+.1f})"
                if (out.ans_charge is not None and out.ans_charge < -1.5)
                else f"Within or above your personal overnight baseline (ANS {out.ans_charge:+.1f})"
            )
        )
        rel_txt = (
            "Single spot wrist-ECG test (short daytime readings vary with posture and breathing; less stable than overnight average)"
            if no_base
            else "Reliable multi-hour overnight optical/ECG summary"
        )

        if (out.ans_charge is not None and out.ans_charge <= -2.0) or (out.hrv_rmssd_ms is not None and out.hrv_rmssd_ms < 18.0):
            out.monitoring_factors.append(
                PhysiologicalFactorCard(
                    category="MONITOR",
                    title="Lower heart-rate variability (HRV) reading",
                    explanation=(
                        "A lower HRV reading can reflect everyday posture, recent activity, fatigue, caffeine, or physiological strain. "
                        "In some people, periods of physiological strain may be associated with slightly reduced insulin sensitivity, "
                        "though a single HRV reading does not prove stress-hormone elevation."
                    ),
                    actual_value_str=hrv_val_str,
                    data_category="Actual sensor measurement (smartwatch wrist ECG / beat-to-beat intervals)",
                    baseline_status=base_txt,
                    reliability_status=rel_txt,
                    evidence_level="Exploratory association (correlation only — not direct proof of hormone changes)",
                    priority=1 if no_base else 2,
                )
            )
        elif (out.ans_charge is not None and out.ans_charge >= 1.0) or (out.hrv_rmssd_ms is not None and out.hrv_rmssd_ms >= 32.0):
            out.supportive_factors.append(
                PhysiologicalFactorCard(
                    category="SUPPORTIVE",
                    title="Steady heart-rate variability (HRV) recovery",
                    explanation="Higher or steady overnight HRV is often associated with physical recovery and routine baseline conditions.",
                    actual_value_str=hrv_val_str,
                    data_category="Actual sensor measurement (smartwatch overnight HRV sensor)",
                    baseline_status=base_txt,
                    reliability_status=rel_txt,
                    evidence_level="Exploratory association (observational recovery context)",
                    priority=1,
                )
            )

    # 3. WRIST SKIN TEMPERATURE & EXPLORATORY PERFUSION
    if out.skin_temp_c is not None or sleep_temp_delta is not None:
        sk_str = f"{out.skin_temp_c:.2f} °C wrist skin" if out.skin_temp_c is not None else f"{sleep_temp_delta:+.2f} °C vs sleep baseline"
        sk_base = (
            f"{sleep_temp_delta:+.2f} °C relative to your personal overnight baseline"
            if sleep_temp_delta is not None
            else "Personal multi-night skin temperature baseline still calibrating (comparing against about 32.8 °C typical wrist reference)"
        )
        if out.vasodilation_factor >= 1.03:
            if novo_iob_u >= 0.65 and (g <= 5.2 or f30 <= 4.3):
                out.monitoring_factors.append(
                    PhysiologicalFactorCard(
                        category="MONITOR",
                        title="Warmer wrist skin temperature while glucose is near lower target range",
                        explanation=(
                            "Warmer skin can reflect warm weather, movement, or increased surface blood flow. "
                            "Physion's pharmacokinetic model treats skin warmth as a possible influence that may be associated "
                            "with somewhat faster insulin absorption, though wrist temperature does not directly measure injection-site absorption."
                        ),
                        actual_value_str=f"{sk_str} (exploratory model perfusion adjustment ×{out.vasodilation_factor:.2f})",
                        data_category="Actual sensor measurement (wrist skin °C) + Physiological interpretation (PK model)",
                        baseline_status=sk_base,
                        reliability_status="Reliable distal wrist thermistor (influenced by room/outdoor warmth and watch fit)",
                        evidence_level="Exploratory association (model interpretation — not direct absorption proof)",
                        priority=2,
                    )
                )
            else:
                out.supportive_factors.append(
                    PhysiologicalFactorCard(
                        category="SUPPORTIVE",
                        title="Warm peripheral skin temperature",
                        explanation=(
                            "Wrist skin temperature is mildly warm. Warm surface conditions may be associated with brisker "
                            "subcutaneous blood flow in the model's exploratory insulin-activity estimate, though local injection-site rates vary."
                        ),
                        actual_value_str=f"{sk_str}",
                        data_category="Actual sensor measurement (smartwatch wrist skin-temperature sensor)",
                        baseline_status=sk_base,
                        reliability_status="Reliable distal wrist thermistor (reflects local wrist warmth)",
                        evidence_level="Exploratory association (model interpretation)",
                        priority=1,
                    )
                )

    # 4. OVERNIGHT SLEEP
    if out.sleep_score is not None:
        if out.sleep_score < 68.0:
            out.monitoring_factors.append(
                PhysiologicalFactorCard(
                    category="MONITOR",
                    title="Shorter or disrupted overnight sleep",
                    explanation="Disrupted sleep is sometimes associated with reduced next-day insulin sensitivity or stronger morning glucose rises.",
                    actual_value_str=f"Sleep score {out.sleep_score:.0f}/100" + (f" ({deep_min:.0f} min deep sleep)" if deep_min is not None else ""),
                    data_category="Derived calculation (smartwatch sleep-stage tracking)",
                    baseline_status="Below typical 70–85 restorative sleep score range",
                    reliability_status="Reliable full-night wearable sleep log",
                    evidence_level="Established physiological relationship (population-level association; day-to-day effect varies)",
                    priority=2,
                )
            )
        elif out.sleep_score >= 75.0:
            out.supportive_factors.append(
                PhysiologicalFactorCard(
                    category="SUPPORTIVE",
                    title="Restorative overnight sleep",
                    explanation="Consistent, restful sleep is generally associated with steadier morning glucose patterns.",
                    actual_value_str=f"Sleep score {out.sleep_score:.0f}/100" + (f" ({deep_min:.0f} min deep sleep)" if deep_min is not None else ""),
                    data_category="Derived calculation (smartwatch sleep-stage tracking)",
                    baseline_status="Within restorative sleep range (≥75/100)",
                    reliability_status="Reliable full-night wearable sleep log",
                    evidence_level="Established physiological relationship",
                    priority=1,
                )
            )

    # 5. NEUTRAL BASELINE CONFIRMATION (prevents two empty columns on calm mornings)
    if not out.supportive_factors and not out.monitoring_factors:
        vals = []
        if out.latest_hr_bpm is not None:
            vals.append(f"Resting HR {out.latest_hr_bpm:.0f} bpm")
        if out.hrv_rmssd_ms is not None:
            vals.append(f"HRV {out.hrv_rmssd_ms:.1f} ms")
        if out.skin_temp_c is not None:
            vals.append(f"Skin {out.skin_temp_c:.1f} °C")
        if out.steps_today is not None:
            vals.append(f"{out.steps_today:,} steps")
        out.supportive_factors.append(
            PhysiologicalFactorCard(
                category="SUPPORTIVE",
                title="Calm, neutral resting wearable baseline",
                explanation=(
                    "Your heart rate, wrist skin temperature, and current activity are all within quiet resting ranges, "
                    "with no wearable stress or exercise-overlap modifiers active."
                ),
                actual_value_str=" · ".join(vals) if vals else "Connected smartwatch active",
                data_category="Actual sensor measurement (connected smartwatch)",
                baseline_status="Within neutral resting ranges (multi-night personal baselines continue calibrating)",
                reliability_status="Reliable connected smartwatch sync",
                evidence_level="Observational baseline context (no strong upward or downward wearable pressure)",
                priority=1,
            )
        )

    out.supportive_factors.sort(key=lambda x: -x.priority)
    out.monitoring_factors.sort(key=lambda x: -x.priority)
    out.tailwinds = out.supportive_factors
    out.headwinds = out.monitoring_factors

    parts = []
    if out.latest_hr_bpm is not None:
        parts.append(f"HR {out.latest_hr_bpm:.0f} bpm")
    if out.steps_today is not None:
        parts.append(f"{out.steps_today:,} steps")
    if out.hrv_rmssd_ms is not None:
        parts.append(f"HRV {out.hrv_rmssd_ms:.1f} ms")
    if out.skin_temp_c is not None:
        parts.append(f"Wrist skin {out.skin_temp_c:.1f} °C")
    out.summary_pill = " · ".join(parts) if parts else "Connected smartwatch active"

    if out.escalate_to_monitor:
        out.net_pressure_label = "Activity + active insulin overlap worth monitoring"
        out.level2_plain_context = "Recent heart-rate elevation while rapid insulin is still active may contribute to faster downward glucose movement."
    elif out.monitoring_factors and not out.supportive_factors:
        out.net_pressure_label = f"{len(out.monitoring_factors)} wearable factor(s) worth noting"
    elif out.supportive_factors and not out.monitoring_factors:
        out.net_pressure_label = f"{len(out.supportive_factors)} potentially supportive factor(s) observed"
    else:
        out.net_pressure_label = (
            f"{len(out.supportive_factors)} potentially supportive · {len(out.monitoring_factors)} worth monitoring"
        )

    return out
