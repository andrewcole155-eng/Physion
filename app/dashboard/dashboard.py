# app/dashboard/dashboard.py
"""
Physion — 12-Node Grounded Glucose, 3-Insulin PK (NovoRapid / Toujeo / Levemir), Kinematics & STGNN v4.0 Console.
STRICTLY FOR PERSONAL TELEMETRY & EXPLORATORY DATA ANALYSIS RESEARCH — NON-CLINICAL.
"""
import hashlib
import inspect
from zoneinfo import ZoneInfo
import os

# Keep CPU burst footprint tiny on shared containers during online inference
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
from datetime import datetime, timedelta, timezone
from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)):
            os.environ.setdefault(str(_k), str(_v))
except Exception:
    pass

from sqlalchemy import desc

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.anomaly.glycemic_analytics import (
    compute_agp_percentile_ribbons,
    compute_glycemic_summary_metrics,
    compute_rolling_robust_zscores,
)
from app.anomaly.metabolic_correlation import MetabolicCorrelationEngine
from app.config.settings import settings
from app.dashboard.human_agp import render_human_centred_agp_console2
from app.dashboard.human_console import render_human_centred_console1
from app.dashboard.human_graph import render_human_centred_graph_console3
from app.dashboard.human_logbook import render_human_centred_logbook_console5
from app.dashboard.human_workbench import render_human_centred_workbench_console4
from app.database.archiver import export_daily_historical_snapshot, get_historical_vault_stats
from app.database.sqlite import SessionLocal, init_db_tables
from app.graph.physiology_topology import (
    CANONICAL_CAUSAL_EDGES,
    PHYSION_NODE_ORDER,
    compute_dynamic_edge_overrides,
)
from app.ingestion.adapters.librelinkup_bridge import LibreLinkUpBridge
from app.ingestion.adapters.libreview_importer import import_libreview_csv
from app.ingestion.consumer import process_decoded_envelope
from app.ml.physion_inference import (
    PhysionGNNInferenceEngine,
    _compute_logged_novorapid_and_carbs_at,
)
from app.models.orm import MetabolicEventRecord, TelemetryRecord
from app.models.telemetry import PHYSION_CANONICAL_NODES
from app.simulator.metabolic_profiles import seed_physion_profiles_to_db
from app.simulator.metabolic_simulator import (
    CoupledMetabolicTwin,
    compute_scheduled_basal_rates_u_hr,
)


st.set_page_config(
    page_title="Physion — Libre 2 Plus, 3-Insulin PK & 12-Node STGNN v4.0",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_stgnn_engine(engine_version: str = "v4.0-11node") -> PhysionGNNInferenceEngine:
    return PhysionGNNInferenceEngine()


def render_console1_mrv_summary(
    latest_row,
    cgm_df,
    wear_h: float,
    gnn_pred: dict,
    corr: dict,
    local_scope: dict,
) -> None:
    """Deterministic zero-LLM Monitor / Report / Verify (MRV) briefing for Console 1."""
    g_now = float(latest_row.get("glucose_mmol") or 5.5)
    roc_min = float(
        local_scope.get("kalman_roc")
        or local_scope.get("roc_val")
        or latest_row.get("kalman_roc")
        or latest_row.get("rate_of_change_mmol_min")
        or 0.0
    )
    novo_u = float(
        local_scope.get("novo_iob")
        or local_scope.get("ev_novo")
        or local_scope.get("active_novo_iob")
        or local_scope.get("iob_u")
        or 0.0
    )
    carb_gm = float(
        local_scope.get("carb_rate")
        or local_scope.get("ev_carb")
        or local_scope.get("active_carb_rate")
        or 0.0
    )
    toujeo_r = float(local_scope.get("toujeo_r") or local_scope.get("toujeo_rate") or 0.48)
    levemir_r = float(local_scope.get("levemir_r") or local_scope.get("levemir_rate") or 0.05)

    g_series = pd.to_numeric(cgm_df["glucose_mmol"], errors="coerce").dropna()
    n_pts = int(len(g_series))
    if n_pts > 0:
        tir_pct = float(((g_series >= 3.9) & (g_series <= 10.0)).mean() * 100.0)
        tbr_pct = float((g_series < 3.9).mean() * 100.0)
        urg_low_pct = float((g_series < 3.0).mean() * 100.0)
        tar_pct = float((g_series > 10.0).mean() * 100.0)
        mean_g = float(g_series.mean())
        cv_pct = float((g_series.std(ddof=0) / mean_g) * 100.0) if mean_g > 0 else 0.0
        med_g = float(g_series.median())
    else:
        tir_pct = tbr_pct = urg_low_pct = tar_pct = cv_pct = 0.0
        med_g = g_now

    pred_state = str(
        gnn_pred.get("predicted_class")
        or gnn_pred.get("predicted_state")
        or corr.get("classification")
        or "EUGLYCEMIC_STABLE"
    )
    forecasts = gnn_pred.get("horizon_forecasts_mmol") or gnn_pred.get("forecasts") or {}
    f30 = forecasts.get("30m") or {}
    f60 = forecasts.get("60m") or {}
    p10_30 = float(f30.get("p10_mmol", f30.get("p10", g_now)))
    p50_30 = float(f30.get("p50_mmol", f30.get("p50", g_now)))
    p50_60 = float(f60.get("p50_mmol", f60.get("p50", p50_30)))
    p90_60 = float(f60.get("p90_mmol", f60.get("p90", g_now)))

    if "local_aest" in cgm_df.columns and len(cgm_df) >= 2:
        span_days = max(
            0.1,
            (cgm_df["local_aest"].max() - cgm_df["local_aest"].min()).total_seconds() / 86400.0,
        )
    else:
        span_days = max(0.1, n_pts / 1440.0)

    maturity_note = (
        f"Preliminary ({span_days:.1f}d / 14d consensus window, n={n_pts})"
        if span_days < 14.0
        else f"Consensus Window Met ({span_days:.1f}d, n={n_pts})"
    )

    wear_days = wear_h / 24.0
    roc_hr = roc_min * 60.0

    headline = (
        f"**Seq-STGNN State:** `{pred_state}` | **Current:** `{g_now:.2f} mmol/L` "
        f"(`{roc_min:+.3f}/min` · `{roc_hr:+.1f} mmol/L/hr`) → "
        f"**+30m / +60m Median:** `{p50_30:.2f}` / `{p50_60:.2f} mmol/L` "
        f"(30m p10 floor `{p10_30:.2f}` · 60m p90 ceiling `{p90_60:.2f}`) | "
        f"**Active PK:** NovoRapid `{novo_u:.2f} U` IOB · Carb `{carb_gm:.2f} g/m` · "
        f"Basal `{toujeo_r + levemir_r:.2f} U/hr`."
    )

    monitor_bullets = []
    if g_now < 4.2 or p10_30 < 3.9 or pred_state == "IMPENDING_HYPO_30M":
        monitor_bullets.append(
            f"**Low-Floor Watch:** +30m p10 lower bound reaches `{p10_30:.2f} mmol/L` with `{novo_u:.2f} U` active NovoRapid IOB — watch 15-minute velocity closely relative to `3.9 mmol/L`."
        )
    elif g_now > 10.0 or p90_60 > 10.0 or pred_state in ("POSTPRANDIAL_SPIKE", "DAWN_PHENOMENON"):
        monitor_bullets.append(
            f"**Excursion Clearance (`{pred_state}`):** Track whether active NovoRapid (`{novo_u:.2f} U` IOB) and `{toujeo_r + levemir_r:.2f} U/hr` basal bend the +60m trajectory (`{p50_60:.2f} mmol/L`, p90 `{p90_60:.2f}`) back inside `3.9–10.0 mmol/L`."
        )
    else:
        monitor_bullets.append(
            f"**In-Range Trajectory:** Current reading and +30m/+60m medians (`{p50_30:.2f}` / `{p50_60:.2f} mmol/L`) sit inside `3.9–10.0 mmol/L`; continue passive 60-second telemetry tracking."
        )
    if wear_days >= 13.5:
        monitor_bullets.append(
            f"**Sensor Lifecycle (`Day {wear_days:.1f}/15`):** `{max(0.0, 360.0 - wear_h):.1f}h` remaining on Libre 2 Plus — stage replacement sensor soon."
        )

    tir_gap = 70.0 - tir_pct
    tir_status = f"`{tir_gap:.1f}%` below >70% target" if tir_gap > 0 else "meeting >70% target"
    cv_status = "within ≤36% target" if cv_pct <= 36.0 else f"`{cv_pct - 36.0:.1f}%` above ≤36% target"
    report_bullets = [
        f"**Scorecard (`{maturity_note}`):** TIR `{tir_pct:.1f}%` ({tir_status}), Median `{med_g:.2f} mmol/L`, TBR <3.9 `{tbr_pct:.1f}%` (<3.0 `{urg_low_pct:.1f}%`), TAR >10.0 `{tar_pct:.1f}%`, CV `{cv_pct:.1f}%` ({cv_status})."
    ]
    if pred_state == "POSTPRANDIAL_SPIKE" and carb_gm <= 0.001 and novo_u <= 0.05:
        report_bullets.append(
            "**Event Log Gap Check:** Postprandial pattern detected with `0.00 g/m` carbs and `0.00 U` NovoRapid active — log any recent meal or bolus in the Event Logger to calibrate NODE-03/NODE-04."
        )
    else:
        report_bullets.append(
            "**PK Audit Trail:** Keep recording meals (grams + GI class), NovoRapid doses, and any deviation from the `20:15 AEST` Toujeo/Levemir basal schedule."
        )

    verify_bullets = []
    if pred_state == "SENSOR_COMPRESSION_ARTIFACT":
        verify_bullets.append(
            "**Compression Artifact Check:** Drop profile matches localized pressure on sensor site — relieve pressure and confirm with a capillary BGL check if needed."
        )
    elif abs(roc_min) >= 0.10 or g_now < 3.9 or g_now > 13.9:
        verify_bullets.append(
            f"**Fick Lag Verification:** Elevated velocity (`{roc_min:+.3f}/min`) or out-of-range reading amplifies the about 8-min vascular-to-ISF lag (NODE-02→NODE-01) — verify with a capillary BGL reading before acting on point values."
        )
    else:
        verify_bullets.append(
            "**Pipeline & Twin Provenance:** NODE-01 physical LibreLinkUp stream synced via Self-Hosted PostgreSQL 16 (TLS); note NODE-07 (Fitbit Versa HR/HRV/METs) currently reflects simulated digital-twin values."
        )

    with st.container(border=True):
        st.markdown("##### 🧠 AI Telemetry Briefing — Monitor · Report · Verify (MRV)")
        st.markdown(headline)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**1. MONITOR (Next 15–60m)**")
            for b in monitor_bullets:
                st.markdown(f"- {b}")
        with c2:
            st.markdown("**2. REPORT (Scorecard & Logs)**")
            for b in report_bullets:
                st.markdown(f"- {b}")
        with c3:
            st.markdown("**3. VERIFY (Sensor & Data QA)**")
            for b in verify_bullets:
                st.markdown(f"- {b}")


ARROW_GLYPHS: Dict[str, str] = {
    "FALLING_QUICKLY": "↓↓",
    "FALLING": "↘",
    "STABLE": "→",
    "RISING": "↗",
    "RISING_QUICKLY": "↑↑",
    "NOT_COMPUTABLE": "•",
}
SLEEP_STAGE_LABELS: Dict[int, str] = {0: "Awake", 1: "REM", 2: "Light", 3: "Deep"}


@st.cache_resource
def get_local_gnn_engine(engine_version: str = "v4.0-11node") -> PhysionGNNInferenceEngine:
    try:
        init_db_tables()
        with SessionLocal() as db:
            seed_physion_profiles_to_db(db)
    except Exception as db_boot_exc:
        st.warning(f"Database initializing or temporarily unreachable: {type(db_boot_exc).__name__}")
    return get_cached_stgnn_engine(engine_version)


def safe_gnn_predict(engine: PhysionGNNInferenceEngine, db, tenant_id: str, prefer_real_cgm: bool) -> dict:
    params = inspect.signature(engine.predict).parameters
    if "prefer_real_cgm" in params:
        return engine.predict(db, tenant_id=tenant_id, prefer_real_cgm=prefer_real_cgm)
    return engine.predict(db, tenant_id=tenant_id)


def get_twin_instance() -> CoupledMetabolicTwin:
    if "physion_twin" not in st.session_state:
        st.session_state["physion_twin"] = CoupledMetabolicTwin(
            seed=42,
            start_time_utc=datetime.now(timezone.utc),
            initial_wear_hours=72.0,
            basal_glucose_mmol=5.4,
        )
    return st.session_state["physion_twin"]


def run_twin_minutes(minutes: int) -> None:
    twin = get_twin_instance()
    with SessionLocal() as db:
        for _ in range(minutes):
            batch = twin.step_8_node_frame(dt_minutes=1.0)
            process_decoded_envelope(
                db,
                None,
                {
                    "envelope_type": "telemetry_batch",
                    "payload": {"telemetry": [p.model_dump(mode="json") for p in batch]},
                },
            )


@st.cache_data(ttl=30, show_spinner=False)
def load_cgm_dataframe(tenant_id: str, limit: int = 2880, origin_filter: str = "REAL_ONLY") -> pd.DataFrame:
    with SessionLocal() as db:
        q = db.query(TelemetryRecord).filter(
            TelemetryRecord.tenant_id == tenant_id,
            TelemetryRecord.node_id == "NODE-01",
        )
        if origin_filter == "REAL_ONLY":
            q = q.filter(TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]))
        elif origin_filter != "ALL":
            q = q.filter(TelemetryRecord.data_origin == origin_filter)
        rows = q.order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id)).limit(limit).all()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "timestamp": r.timestamp,
                "glucose_mmol": r.glucose_mmol,
                "glucose_mgdl": r.glucose_mgdl,
                "kalman_glucose_mmol": r.kalman_glucose_mmol,
                "rate_of_change_mmol_min": r.rate_of_change_mmol_min,
                "trend_arrow": r.trend_arrow,
                "wear_day": r.wear_day,
                "elapsed_wear_hours": r.elapsed_wear_hours,
                "sensor_serial": r.sensor_serial,
                "quality_flag": r.quality_flag,
                "record_source": r.record_source,
                "data_origin": r.data_origin,
                "simulation_state": r.simulation_state,
            }
            for r in reversed(rows)
        ]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # Convert cleanly to naive Brisbane wall-clock time so Streamlit charts never double-shift +10h
    df["local_aest"] = df["timestamp"].dt.tz_convert("Australia/Brisbane").dt.tz_localize(None)
    if df["glucose_mmol"].notna().any():
        df["robust_z"] = compute_rolling_robust_zscores(df["glucose_mmol"].ffill(), window=30)
    else:
        df["robust_z"] = 0.0
    return df


@st.cache_data(ttl=30, show_spinner=False)
def load_latest_nodes(tenant_id: str) -> Dict[str, dict]:
    snap: Dict[str, dict] = {}
    now_utc = datetime.now(timezone.utc)
    cutoff_naive = (now_utc - timedelta(hours=24)).replace(tzinfo=None)
    with SessionLocal() as db:
        recent_events = (
            db.query(MetabolicEventRecord)
            .filter(MetabolicEventRecord.timestamp >= cutoff_naive)
            .all()
        )
        ev_novo, ev_carb = _compute_logged_novorapid_and_carbs_at(now_utc, recent_events)
        toujeo_r, levemir_r = compute_scheduled_basal_rates_u_hr(
            now_utc,
            toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
            levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
        )

        extra_compartments = {
            "NODE-09": "HEPATIC_GLUCONEOGENESIS",
            "NODE-10": "BIOSENSOR_FILAMENT_QA",
            "NODE-11": "GLYCEMIC_KINEMATICS_FORCE",
        }

        for nid in PHYSION_NODE_ORDER:
            r = (
                db.query(TelemetryRecord)
                .filter(TelemetryRecord.tenant_id == tenant_id, TelemetryRecord.node_id == nid)
                .order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id))
                .first()
            )
            default_origin = (
                "PHYSICAL"
                if nid == "NODE-10"
                else (
                    "MODEL_ESTIMATE"
                    if nid in ("NODE-02", "NODE-09", "NODE-11")
                    else (
                        "SCHEDULED_PK"
                        if nid in ("NODE-03", "NODE-04", "NODE-05", "NODE-06", "NODE-08")
                        else "SIMULATED"
                    )
                )
            )
            snap[nid] = {
                "node_id": nid,
                "compartment": PHYSION_CANONICAL_NODES.get(nid, extra_compartments.get(nid, nid)),
                "timestamp": r.timestamp if r else now_utc,
                "data_origin": r.data_origin if r else default_origin,
                "glucose_mmol": r.glucose_mmol if r else None,
                "kalman_glucose_mmol": r.kalman_glucose_mmol if r else None,
                "rate_of_change_mmol_min": r.rate_of_change_mmol_min if r else None,
                "plasma_bg_est_mmol": r.plasma_bg_est_mmol if r else None,
                "carb_absorption_g_min": (r.carb_absorption_g_min if (r and r.carb_absorption_g_min) else ev_carb),
                "novorapid_iob_u": (r.novorapid_iob_u if (r and r.novorapid_iob_u) else ev_novo),
                "toujeo_basal_u_hr": (r.toujeo_basal_u_hr if (r and r.toujeo_basal_u_hr is not None) else toujeo_r),
                "levemir_basal_u_hr": (r.levemir_basal_u_hr if (r and r.levemir_basal_u_hr is not None) else levemir_r),
                "heart_rate_bpm": r.heart_rate_bpm if r else 64.0,
                "hrv_rmssd_ms": r.hrv_rmssd_ms if r else 52.0,
                "activity_mets": r.activity_mets if r else 1.0,
                "steps_per_min": r.steps_per_min if r else 0.0,
                "active_zone_min": r.active_zone_min if r else 0.0,
                "spo2_pct": r.spo2_pct if r else None,
                "breathing_rate_brpm": r.breathing_rate_brpm if r else 14.2,
                "skin_temp_delta_c": r.skin_temp_delta_c if r else 0.0,
                "sleep_stage_code": r.sleep_stage_code if r else 0,
                "cortisol_stress_index": r.cortisol_stress_index if r else 0.22,
                "sensor_drift_score": r.sensor_drift_score if r else 0.0,
                "compression_pressure_index": r.compression_pressure_index if r else 0.0,
                "wear_day": r.wear_day if r else None,
                "elapsed_wear_hours": r.elapsed_wear_hours if r else None,
            }
    return snap


# Backwards-compatible alias
load_latest_8_nodes = load_latest_nodes


# ==============================================================================
# SIDEBAR — HUMAN-CENTRED NAVIGATION, QUICK LOGGING & SYSTEM DRAWER
# ==============================================================================
gnn_engine = get_local_gnn_engine("v4.0-11node")
active_tenant = "DEMO-ORG"

from app.ingestion.polar_accesslink import (
    get_polar_vault_health,
    load_polar_nodes_snapshot,
    start_background_polar_archiver,
    sync_polar_vantage_m3,
)
start_background_polar_archiver(interval_seconds=1800)

st.sidebar.markdown(
    """
    <style>
    .sb-brand-wrap {
        padding: 2px 0 10px 0;
        border-bottom: 1px solid #283240;
        margin-bottom: 12px;
    }
    .sb-brand-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #f0f6fc;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .sb-brand-sub {
        font-size: 0.80rem;
        color: #8b949e;
        margin-top: 3px;
    }
    .sb-obs-pill {
        display: inline-block;
        margin-top: 8px;
        padding: 4px 9px;
        border-radius: 6px;
        background: rgba(210, 153, 34, 0.12);
        border: 1px solid rgba(210, 153, 34, 0.40);
        color: #e3b341;
        font-size: 0.74rem;
        font-weight: 600;
        line-height: 1.3;
    }
    .sb-sec-label {
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b98a9;
        margin: 14px 0 6px 0;
    }
    </style>
    <div class="sb-brand-wrap">
        <div class="sb-brand-title">Physion</div>
        <div class="sb-brand-sub">Personal Glucose, Insulin &amp; Wearable Telemetry</div>
        <div class="sb-obs-pill">🛡️ Observational log &amp; research twin — not for dosing decisions</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1. PRIMARY NAVIGATION (TOP OF SIDEBAR)
workspace = st.sidebar.radio(
    "Console Navigation",
    [
        "1. Live Glucose & Active Insulin",
        "2. Trends & Daily Patterns (AGP)",
        "3. How Systems Interact (Graph)",
        "4. What-If Explorer & Sensor Sync",
        "5. Logbook & Dual-Unit Export",
    ],
    label_visibility="collapsed",
)

with st.sidebar.expander("📖 How to Use & Daily Checklist", expanded=False):
    st.markdown(
        "**What you need to do each day:**\n"
        "1. **Wear your CGM & smartwatch:** Live glucose updates automatically every minute; smartwatch heart rate, steps, sleep, and temperature sync in the background.\n"
        "2. **Log meals & rapid insulin (`🍽️` below):** Whenever you eat or take NovoRapid, log the carbs (or snap a meal photo) and the units you took so active insulin and digestion estimates stay accurate.\n"
        "3. **Log standalone corrections (`💉` below):** Record any rapid insulin taken without food.\n"
        "4. **Confirm nightly background insulin (`🛡️` below):** Tap around 8:15 PM to record your long-acting Toujeo & Levemir doses.\n\n"
        "**Which screen should I look at?**\n"
        "- **1. Live Glucose:** Everyday snapshot — where your glucose is right now, where it is heading next, and whether to monitor closely.\n"
        "- **2. Trends (AGP):** Multi-day report card — recurring time-of-day highs/lows, glucose steadiness, and smartwatch trends.\n"
        "- **3. System Graph:** Visual map showing how food, active insulins, and activity are pushing or pulling on your glucose.\n"
        "- **4. What-If Explorer:** Educational sandbox to test hypothetical meal/timing scenarios (never for dosing) and import sensor CSVs.\n"
        "- **5. Logbook & Export:** Printable meal/insulin history paired with +2h glucose outcomes for your diabetes care team."
    )

# 2. VIEW & TIME WINDOW
st.sidebar.markdown('<div class="sb-sec-label">View &amp; Time Window</div>', unsafe_allow_html=True)
auto_refresh_60s = st.sidebar.toggle("Live 60s Auto-Refresh", value=True)

history_window_label = st.sidebar.selectbox(
    "Time Window",
    [
        "Last 12 Hours",
        "Last 24 Hours",
        "Last 7 Days",
        "Last 14 Days",
        "Last 30 Days",
        "Last 90 Days",
        "All Stored History",
    ],
    index=1,
)
WINDOW_CONFIG_MAP = {
    "Last 12 Hours": (12, 1500),
    "Last 24 Hours": (24, 3000),
    "Last 7 Days": (168, 15000),
    "Last 14 Days": (336, 30000),
    "Last 30 Days": (720, 60000),
    "Last 90 Days": (2160, 180000),
    "All Stored History": (None, 500000),
}
selected_hours, selected_row_limit = WINDOW_CONFIG_MAP[history_window_label]

# 3. QUICK DAILY LOGGING (RATIO-FREE, OBSERVATIONAL — STREAMLINED 2-TAP UX)
st.sidebar.markdown('<div class="sb-sec-label">Quick Meal &amp; Insulin Log</div>', unsafe_allow_html=True)

_SB_GI_PILLS = {
    "⚖️ Balanced": "MEDIUM_GI",
    "⚡ Fast": "HIGH_GI",
    "🐢 Slow": "LOW_GI",
    "🍕 High-Fat": "EXTENDED_DUAL",
}
_SB_CODE_TO_PILL = {v: k for k, v in _SB_GI_PILLS.items()}


def _parse_quick_shorthand(raw_txt: str):
    """
    Parses fast natural shorthand like:
      '45g 6u' | 'toast 30g 3.5u 15m' | '60g pizza 4u' | '3u'
    Never suggests or computes doses — purely parses user-entered values.
    """
    import re as _re
    t = raw_txt.strip()
    if not t:
        return None
    carbs_m = _re.search(r"(?:^|\s)(\d+(?:\.\d+)?)\s*(?:g|gm|grams?)\b", t, _re.I)
    novo_m = _re.search(r"(?:^|\s)(\d+(?:\.\d+)?)\s*(?:u|iu|units?)\b", t, _re.I)
    mins_m = _re.search(r"(?:^|\s)(\d+)\s*(?:m|min|mins)\s*(?:ago)?\b", t, _re.I)
    hrs_m = _re.search(r"(?:^|\s)(\d+(?:\.\d+)?)\s*(?:h|hr|hrs)\s*(?:ago)?\b", t, _re.I)
    if not carbs_m and not novo_m:
        return None

    carbs_v = float(carbs_m.group(1)) if carbs_m else 0.0
    novo_v = float(novo_m.group(1)) if novo_m else 0.0
    mins_v = int(mins_m.group(1)) if mins_m else (int(round(float(hrs_m.group(1)) * 60)) if hrs_m else 0)

    low_t = t.lower()
    if any(w in low_t for w in ("pizza", "burger", "chips", "fries", "pasta", "pie", "high-fat", "dual")):
        gi_code = "EXTENDED_DUAL"
    elif any(w in low_t for w in ("juice", "jelly", "hypo", "fast", "sushi", "white")):
        gi_code = "HIGH_GI"
    elif any(w in low_t for w in ("oats", "porridge", "low", "nuts", "cheese", "latte", "coffee")):
        gi_code = "LOW_GI"
    else:
        gi_code = "MEDIUM_GI"

    # Strip parsed tokens to keep any descriptive food label (e.g., "toast")
    cleaned_lbl = t
    for m_obj in (carbs_m, novo_m, mins_m, hrs_m):
        if m_obj:
            cleaned_lbl = cleaned_lbl.replace(m_obj.group(0), " ")
    cleaned_lbl = _re.sub(r"\bago\b", " ", cleaned_lbl, flags=_re.I)
    cleaned_lbl = " ".join(cleaned_lbl.split()).strip(" -·,")
    return {
        "carbs": carbs_v,
        "novo": novo_v,
        "mins_ago": min(720, max(0, mins_v)),
        "gi_code": gi_code,
        "label": cleaned_lbl,
    }


def _commit_sidebar_meal_and_insulin_log(
    carbs_g: float,
    novo_u: float,
    eff_gi: str,
    mins_ago: int,
    meal_ids=None,
    meal_label: str = "",
) -> None:
    st.session_state.pop("_sb_stgnn_bolus_ctx", None)
    from app.dashboard.meal_catalog import increment_meal_usage
    if meal_ids:
        increment_meal_usage(meal_ids)
    now_iso = (datetime.now(timezone.utc) - timedelta(minutes=int(mins_ago))).isoformat()
    is_dual = eff_gi == "EXTENDED_DUAL"
    is_slow = eff_gi == "LOW_GI"
    dual_tag = " [DUAL_WAVE]" if is_dual else ""
    if carbs_g > 0 and (is_dual or is_slow):
        _bcfg_s = st.session_state.get("physion_bolus_cfg") or {}
        _hr_s = datetime.now(ZoneInfo("Australia/Brisbane")).hour
        _icr_s = float(_bcfg_s.get("morning_icr" if 5 <= _hr_s < 11 else "day_icr", 10.0))
        _del_frac = 0.40 if is_dual else 0.30
        _del_min = 90 if is_dual else 60
        _del_u = round((float(carbs_g) / max(1.0, _icr_s)) * _del_frac * 2.0) / 2.0
        if _del_u >= 0.5:
            dual_tag += f" [SPLIT_DUE:{_del_u:.1f}U@{_del_min}m]"
    label_prefix = f"{meal_label.strip()} — " if meal_label and meal_label.strip() else ""

    with SessionLocal() as db:
        if carbs_g > 0:
            uid_m = "MEAL-" + hashlib.sha1(f"{now_iso}|{carbs_g}|{label_prefix}".encode()).hexdigest()[:10]
            process_decoded_envelope(
                db,
                None,
                {
                    "envelope_type": "metabolic_event",
                    "payload": {
                        "event_uid": uid_m,
                        "timestamp": now_iso,
                        "event_type": "MEAL",
                        "carbs_g": float(carbs_g),
                        "glycemic_index_class": eff_gi if eff_gi in ("LOW_GI", "MEDIUM_GI", "HIGH_GI") else "MEDIUM_GI",
                        "notes": f"{label_prefix}Logged with {novo_u:.1f}U NovoRapid{dual_tag}",
                    },
                },
            )
        if novo_u > 0:
            uid_i = "NOVO-" + hashlib.sha1(f"{now_iso}|{novo_u}|{label_prefix}".encode()).hexdigest()[:10]
            note_i = (
                f"{label_prefix}NovoRapid bolus ({carbs_g:.0f}g carbs){dual_tag}"
                if carbs_g > 0
                else (f"{label_prefix}Standalone NovoRapid bolus (0g carbs)")
            )
            process_decoded_envelope(
                db,
                None,
                {
                    "envelope_type": "metabolic_event",
                    "payload": {
                        "event_uid": uid_i,
                        "timestamp": now_iso,
                        "event_type": "INSULIN_LOG",
                        "insulin_units": float(novo_u),
                        "insulin_kind": "RAPID",
                        "insulin_brand": "NOVORAPID",
                        "notes": note_i,
                    },
                },
            )


with st.sidebar.expander("🍽️ Log Meal & Rapid Insulin", expanded=False):
    # A. Ultra-fast 1-line shorthand entry (optional)
    sh_c1, sh_c2 = st.columns([3.1, 1.1], gap="small")
    with sh_c1:
        sb_shorthand = st.text_input(
            "Quick shorthand",
            value="",
            placeholder="⚡ Type e.g. 45g 6u  or  toast 30g 3u 15m",
            key="sb_quick_shorthand_txt",
            label_visibility="collapsed",
        )
    with sh_c2:
        sb_sh_go = st.button("Log ↵", key="sb_btn_shorthand_go", width="stretch", help="Instantly log shorthand text")
    if sb_sh_go and sb_shorthand.strip():
        parsed_sh = _parse_quick_shorthand(sb_shorthand)
        if not parsed_sh:
            st.warning("Include `g` for carbs and/or `u` for insulin (e.g. `45g 6u` or `30g 3u 15m`).")
        else:
            _commit_sidebar_meal_and_insulin_log(
                carbs_g=parsed_sh["carbs"],
                novo_u=parsed_sh["novo"],
                eff_gi=parsed_sh["gi_code"],
                mins_ago=parsed_sh["mins_ago"],
                meal_label=parsed_sh["label"],
            )
            st.sidebar.success(
                f"Saved {parsed_sh['carbs']:.0f} g carbs + {parsed_sh['novo']:.1f} U NovoRapid"
                + (f" ({parsed_sh['mins_ago']}m ago)." if parsed_sh["mins_ago"] else ".")
            )
            st.cache_data.clear()
            st.rerun()

    # B. Mode-switched meal selector (⚡ Quick | 📚 Library | 📷 Photo)
    from app.dashboard.meal_catalog import render_smart_meal_selector_sidebar
    smart_sel = render_smart_meal_selector_sidebar()

    # Sync GI pill automatically if a favorite, library item, or photo estimate just populated it
    _pending_gi = st.session_state.pop("_sb_sync_gi_from_meal", None)
    if _pending_gi and _pending_gi in _SB_CODE_TO_PILL:
        st.session_state["sb_gi_pill_v2"] = _SB_CODE_TO_PILL[_pending_gi]

    if smart_sel.has_selection and smart_sel.total_carbs_g is not None:
        sb_carbs = float(smart_sel.total_carbs_g)
    elif st.session_state.get("sb_meal_entry_mode") in ("📚 Library", "📷 Photo"):
        sb_carbs = 0.0
        st.caption("👆 Pick a library item or estimate a photo above (or switch to **⚡ Quick** for manual carbs).")
    else:
        st.caption("**Carbohydrates (g)** — tap preset or fine-tune:")
        if "sb_quick_carbs_num" not in st.session_state:
            st.session_state["sb_quick_carbs_num"] = 0
        for row_idx, row_vals in enumerate(([15, 30, 45, 60], [0, 20, 75, 90])):
            cp_cols = st.columns(4, gap="small")
            for col_idx, cp_val in enumerate(row_vals):
                with cp_cols[col_idx]:
                    def _set_qcarbs(v=cp_val):
                        st.session_state.pop("sb_qfav_active_id", None)
                        st.session_state["sb_quick_carbs_num"] = int(v)
                    st.button(f"{cp_val}g", key=f"sb_cp_btn_{row_idx}_{cp_val}", width="stretch", on_click=_set_qcarbs)
        sb_carbs = float(
            st.number_input(
                "Carbohydrates (g)",
                min_value=0,
                max_value=300,
                step=5,
                key="sb_quick_carbs_num",
                label_visibility="collapsed",
            )
        )

    # C. Unified 1-row Digestion Speed selector (replaces dropdown + separate pizza checkbox)
    sb_gi_pill = st.radio(
        "Digestion speed",
        options=list(_SB_GI_PILLS.keys()),
        index=0,
        horizontal=True,
        key="sb_gi_pill_v2",
    )
    eff_gi = _SB_GI_PILLS[sb_gi_pill]

    # D. STGNN- & CGM-aware NovoRapid auto-calculator with Morning vs. Daytime profiles (editable to 0 U anytime)
    import json as _sb_json
    import time as _sb_time
    from pathlib import Path as _SbPath
    from zoneinfo import ZoneInfo as _SbZoneInfo

    _BOLUS_CFG_PATH = _SbPath("data/exports/bolus_profile.json")
    _DEFAULT_BOLUS_CFG = {
        "morning_end_hour": 11,
        "morning_icr": 10.0,
        "morning_isf": 1.5,
        "morning_target": 6.0,
        "day_icr": 10.0,
        "day_isf": 1.8,
        "day_target": 6.0,
        "pen_step": 1.0,
        "include_stgnn_corr": True,
    }
    if "_sb_bolus_cfg" not in st.session_state:
        _loaded_bcfg = dict(_DEFAULT_BOLUS_CFG)
        try:
            if _BOLUS_CFG_PATH.exists():
                _loaded_bcfg.update(_sb_json.loads(_BOLUS_CFG_PATH.read_text("utf-8")))
        except Exception:
            pass
        st.session_state["_sb_bolus_cfg"] = _loaded_bcfg
    _bcfg = st.session_state["_sb_bolus_cfg"]

    _aest_now = datetime.now(_SbZoneInfo("Australia/Brisbane"))
    _is_morning = 5 <= _aest_now.hour < int(_bcfg.get("morning_end_hour", 11))
    _prof_label = "🌅 Morning" if _is_morning else "☀️ Daytime"
    _active_icr = float(_bcfg["morning_icr"] if _is_morning else _bcfg["day_icr"])
    _active_isf = float(_bcfg["morning_isf"] if _is_morning else _bcfg["day_isf"])
    _active_target = float(_bcfg["morning_target"] if _is_morning else _bcfg["day_target"])
    _pen_step = float(_bcfg.get("pen_step", 1.0))

    _is_hypo_rescue = bool(
        smart_sel.canonical_summary
        and any(w in smart_sel.canonical_summary.lower() for w in ("hypo", "rescue", "jelly bean"))
    )
    _auto_icr_on = st.toggle(
        "Auto-fill insulin (Carbs + STGNN glucose correction)",
        value=True,
        key="sb_auto_icr_1to10_toggle",
        help="Calculates meal carbs + live CGM/STGNN trajectory correction (minus active IOB). Editable to 0U anytime.",
    )

    with st.expander(f"⚙️ Bolus Ratios ({_prof_label}: 1:{_active_icr:g}g · ISF {_active_isf:g} · Target {_active_target:g})", expanded=False):
        _use_corr = st.checkbox(
            "Include live CGM + STGNN trajectory correction",
            value=bool(_bcfg.get("include_stgnn_corr", True)),
            key="sb_bcfg_inc_corr",
        )
        _bc1, _bc2 = st.columns(2, gap="small")
        with _bc1:
            st.caption("**🌅 Morning (05–11h)**")
            _m_icr = st.number_input("ICR (g/U)", 3.0, 40.0, float(_bcfg["morning_icr"]), 0.5, key="sb_bcfg_m_icr")
            _m_isf = st.number_input("ISF (mmol/U)", 0.3, 10.0, float(_bcfg["morning_isf"]), 0.1, key="sb_bcfg_m_isf")
            _m_tgt = st.number_input("Target (mmol)", 4.5, 9.0, float(_bcfg["morning_target"]), 0.2, key="sb_bcfg_m_tgt")
        with _bc2:
            st.caption("**☀️ Daytime (11–05h)**")
            _d_icr = st.number_input("ICR (g/U) ", 3.0, 40.0, float(_bcfg["day_icr"]), 0.5, key="sb_bcfg_d_icr")
            _d_isf = st.number_input("ISF (mmol/U) ", 0.3, 10.0, float(_bcfg["day_isf"]), 0.1, key="sb_bcfg_d_isf")
            _d_tgt = st.number_input("Target (mmol) ", 4.5, 9.0, float(_bcfg["day_target"]), 0.2, key="sb_bcfg_d_tgt")
        _p_step = st.radio(
            "Pen rounding step",
            options=[1.0, 0.5],
            index=0 if float(_bcfg.get("pen_step", 1.0)) >= 0.9 else 1,
            format_func=lambda x: f"{x:g} U",
            horizontal=True,
            key="sb_bcfg_pstep",
        )
        _new_bcfg = {
            "morning_end_hour": 11,
            "morning_icr": float(_m_icr),
            "morning_isf": float(_m_isf),
            "morning_target": float(_m_tgt),
            "day_icr": float(_d_icr),
            "day_isf": float(_d_isf),
            "day_target": float(_d_tgt),
            "pen_step": float(_p_step),
            "include_stgnn_corr": bool(_use_corr),
        }
        if _new_bcfg != _bcfg:
            st.session_state["_sb_bolus_cfg"] = _new_bcfg
            _bcfg = _new_bcfg
            try:
                _BOLUS_CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
                _BOLUS_CFG_PATH.write_text(_sb_json.dumps(_new_bcfg, indent=2), "utf-8")
            except Exception:
                pass
            _active_icr = float(_bcfg["morning_icr"] if _is_morning else _bcfg["day_icr"])
            _active_isf = float(_bcfg["morning_isf"] if _is_morning else _bcfg["day_isf"])
            _active_target = float(_bcfg["morning_target"] if _is_morning else _bcfg["day_target"])
            _pen_step = float(_bcfg["pen_step"])

    # Lightweight cached read-only STGNN + instant MetabolicEventRecord IOB/COB snapshot (45s TTL, invalidated on Save)
    _sb_ctx_cache = st.session_state.get("_sb_stgnn_bolus_ctx")
    if not _sb_ctx_cache or (_sb_time.monotonic() - _sb_ctx_cache.get("ts", 0.0)) > 15.0:
        _ctx_curr_g, _ctx_p30, _ctx_p60, _ctx_iob, _ctx_cob, _ctx_roc = None, None, None, 0.0, 0.0, 0.0
        try:
            _sn = load_latest_nodes(active_tenant)
            _n4 = (_sn or {}).get("NODE-04") or {}
            _node_iob = float(
                _n4.get("novorapid_iob_u")
                or _n4.get("active_insulin_u")
                or _n4.get("iob_units")
                or 0.0
            )
            _n1 = (_sn or {}).get("NODE-01") or {}
            if _n1.get("glucose_mmol") is not None:
                _ctx_curr_g = float(_n1["glucose_mmol"])
            if _n1.get("rate_of_change_mmol_min") is not None:
                _ctx_roc = float(_n1["rate_of_change_mmol_min"])
            with SessionLocal() as _sb_db:
                # Reconstruct instant logged IOB & unabsorbed COB directly from recent metabolic events (last 6h)
                _ev_iob, _ev_cob = 0.0, 0.0
                try:
                    import math as _sb_math
                    from app.ml.physion_inference import (
                        MetabolicEventRecord as _SbMER,
                        _compute_logged_novorapid_and_carbs_at as _sb_comp_iob,
                    )
                    _now_u = datetime.now(timezone.utc)
                    _evs = (
                        _sb_db.query(_SbMER)
                        .filter(_SbMER.timestamp >= (_now_u - timedelta(hours=6)))
                        .all()
                    )
                    _ev_iob, _ = _sb_comp_iob(_now_u, _evs)
                    for _ev in _evs:
                        if _ev.carbs_g and float(_ev.carbs_g) > 0:
                            _ets = _ev.timestamp
                            _ets = _ets.replace(tzinfo=timezone.utc) if _ets.tzinfo is None else _ets.astimezone(timezone.utc)
                            _dt_m = (_now_u - _ets).total_seconds() / 60.0
                            if 0.0 <= _dt_m <= 240.0:
                                _gi_c = (_ev.glycemic_index_class or "MEDIUM_GI").upper()
                                _tau_c = 28.0 if _gi_c == "HIGH_GI" else (55.0 if _gi_c == "LOW_GI" else 40.0)
                                if "[DUAL_WAVE]" in (_ev.notes or ""):
                                    _rem = 0.6 * (1.0 + _dt_m / _tau_c) * _sb_math.exp(-_dt_m / _tau_c) + 0.4 * (1.0 + _dt_m / 95.0) * _sb_math.exp(-_dt_m / 95.0)
                                else:
                                    _rem = (1.0 + _dt_m / _tau_c) * _sb_math.exp(-_dt_m / _tau_c)
                                _ev_cob += float(_ev.carbs_g) * max(0.0, min(1.0, _rem))
                except Exception:
                    pass
                _ctx_iob = max(_node_iob, float(_ev_iob))
                _ctx_cob = round(float(_ev_cob), 1)

                _sb_pred = gnn_engine.predict(
                    _sb_db, tenant_id=active_tenant, prefer_real_cgm=True, skip_audit_write=True
                )
            if isinstance(_sb_pred, dict):
                if _sb_pred.get("current_glucose_mmol") is not None:
                    _ctx_curr_g = float(_sb_pred["current_glucose_mmol"])
                _hf = _sb_pred.get("horizon_forecasts_mmol") or {}
                if isinstance(_hf.get("30m"), dict) and _hf["30m"].get("p50_mmol") is not None:
                    _ctx_p30 = float(_hf["30m"]["p50_mmol"])
                if isinstance(_hf.get("60m"), dict) and _hf["60m"].get("p50_mmol") is not None:
                    _ctx_p60 = float(_hf["60m"]["p50_mmol"])
        except Exception:
            pass
        _sb_ctx_cache = {
            "ts": _sb_time.monotonic(),
            "curr_g": _ctx_curr_g,
            "p30": _ctx_p30,
            "p60": _ctx_p60,
            "iob": _ctx_iob,
            "cob": _ctx_cob,
            "roc": _ctx_roc,
        }
        st.session_state["_sb_stgnn_bolus_ctx"] = _sb_ctx_cache

    _cg = _sb_ctx_cache.get("curr_g")
    _p30 = _sb_ctx_cache.get("p30")
    _p60 = _sb_ctx_cache.get("p60")
    _iob_u = float(_sb_ctx_cache.get("iob") or 0.0)
    _cob_g = float(_sb_ctx_cache.get("cob") or 0.0)
    _roc_m = float(_sb_ctx_cache.get("roc") or 0.0)
    _is_falling_fast = (_roc_m <= -0.05)
    # Net correction IOB = active IOB not already spoken for by unabsorbed recent meal carbs (COB)
    _net_corr_iob = max(0.0, _iob_u - (_cob_g / max(1.0, _active_icr)))

    _eff_gi_val = str(
        locals().get("eff_gi")
        or locals().get("sb_gi")
        or _SB_GI_PILLS.get(st.session_state.get("sb_gi_pill", ""), "MEDIUM_GI")
    ).upper()
    _upfront_frac = 0.60 if _eff_gi_val == "EXTENDED_DUAL" else (0.70 if _eff_gi_val == "LOW_GI" else 1.0)
    _meal_u_total = (sb_carbs / max(1.0, _active_icr)) if sb_carbs > 0 else 0.0
    _meal_u = _meal_u_total * _upfront_frac
    _delayed_u = max(0.0, _meal_u_total - _meal_u)
    _corr_u = 0.0
    _eff_g = _cg
    if bool(_bcfg.get("include_stgnn_corr", True)) and _cg is not None:
        _pred_g = _p60 if _p60 is not None else (_p30 if _p30 is not None else _cg)
        if _net_corr_iob >= 0.15 or _iob_u >= 0.15:
            # Subtract net correction IOB from glucose (allowing excess IOB to trim new meal insulin if over-bolused)
            _iob_proj_g = _cg - (_net_corr_iob * _active_isf)
            _eff_g = min(0.5 * _cg + 0.5 * _pred_g, _pred_g, _iob_proj_g)
        else:
            # Blend current CGM with STGNN 60m p50 trajectory
            _eff_g = 0.5 * _cg + 0.5 * _pred_g

        if _cg < 4.3 or (_p30 is not None and _p30 < 4.2) or _is_falling_fast:
            # Hypo or rapid-drop guard: never add positive correction insulin while falling rapidly
            _corr_u = min(0.0, (_eff_g - _active_target) / max(0.2, _active_isf))
        else:
            _corr_u = (_eff_g - _active_target) / max(0.2, _active_isf)

    _raw_total_u = max(0.0, _meal_u + _corr_u)
    _step = 0.5 if _pen_step <= 0.5 else 1.0
    # Never auto-fill a dose on an empty form (0g carbs selected)
    _default_1to10_u = (
        0.0
        if (not _auto_icr_on or _is_hypo_rescue or sb_carbs <= 0)
        else float(round(_raw_total_u / _step) * _step)
    )

    # Stable signature updates when meal, carbs, glucose, IOB, or ratios change (preserving manual 0U overrides)
    _sorted_mids = tuple(sorted(int(x) for x in (smart_sel.meal_ids or [])))
    _cg_bucket = f"{round(_cg * 2) / 2:.1f}" if _cg is not None else "na"
    _iob_bucket = f"{round(_iob_u * 2) / 2:.1f}"
    _carb_sig = (
        f"{st.session_state.get('sb_meal_entry_mode', '⚡ Quick')}|{_sorted_mids}|"
        f"{smart_sel.canonical_summary}|{sb_carbs:.1f}|{_auto_icr_on}|"
        f"{_active_icr:.1f}|{_active_isf:.2f}|{_active_target:.1f}|{_step:.1f}|"
        f"{bool(_bcfg.get('include_stgnn_corr', True))}|{_cg_bucket}|{_iob_bucket}|{_eff_gi_val}"
    )

    if "_sb_persisted_novo_u" not in st.session_state:
        st.session_state["_sb_persisted_novo_u"] = _default_1to10_u
        st.session_state["_sb_last_carb_icr_sig"] = _carb_sig
    elif st.session_state.get("_sb_last_carb_icr_sig") != _carb_sig:
        st.session_state["_sb_last_carb_icr_sig"] = _carb_sig
        st.session_state["_sb_persisted_novo_u"] = _default_1to10_u

    # Keep widget key synchronized with persistent value before widget mounts
    st.session_state["sb_novo_meal_u_v2"] = float(st.session_state["_sb_persisted_novo_u"])

    def _set_sb_novo_preset(val: float) -> None:
        st.session_state["_sb_persisted_novo_u"] = float(val)
        st.session_state["sb_novo_meal_u_v2"] = float(val)

    def _on_sb_novo_input_change() -> None:
        st.session_state["_sb_persisted_novo_u"] = float(st.session_state.get("sb_novo_meal_u_v2", 0.0))

    if _auto_icr_on and not _is_hypo_rescue and _cg is not None and sb_carbs <= 0:
        st.caption("ℹ️ Select a meal or enter carbs above to calculate a suggested dose (defaults to **0 U**).")
    elif _auto_icr_on and not _is_hypo_rescue and _cg is not None:
        _p60_txt = f"{_p60:.1f}" if _p60 is not None else "—"
        _raw_bg_g = 0.5 * _cg + 0.5 * (_p60 if _p60 is not None else _cg)
        _unadjusted_corr_u = (_raw_bg_g - _active_target) / max(0.2, _active_isf)
        _iob_deduct_u = _corr_u - _unadjusted_corr_u  # negative when IOB trims the dose

        if _cg < 4.3 or (_p30 is not None and _p30 < 4.2):
            _accent, _bg_tint, _badge = "#ef4444", "rgba(239,68,68,0.14)", "⚠️ HYPO GUARD ACTIVE"
        elif _is_falling_fast:
            _accent, _bg_tint, _badge = "#ef4444", "rgba(239,68,68,0.14)", f"⚠️ FALLING FAST ({_roc_m * 60.0:+.1f}/hr) · CORR LOCKED"
        elif _is_morning:
            _accent, _bg_tint, _badge = "#f59e0b", "rgba(245,158,11,0.13)", "🌅 MORNING / DAWN CALC"
        else:
            _accent, _bg_tint, _badge = "#38bdf8", "rgba(56,189,248,0.11)", "☀️ DAYTIME CALC"

        _iob_banner = ""
        if _iob_u >= 0.15:
            _iob_banner = (
                f'<div style="margin-top:7px;padding:5px 8px;border-radius:6px;'
                f'background:rgba(249,115,22,0.16);border:1px solid rgba(249,115,22,0.45);'
                f'font-size:0.77rem;color:#fed7aa;font-weight:600;">'
                f'🛡️ IOB Anti-Stacking Guard: {_iob_u:.1f}U active'
                + (f' ({_cob_g:.0f}g COB)' if _cob_g >= 1.0 else '')
                + f' → net {_net_corr_iob:.1f}U trimming correction ({_iob_deduct_u:+.1f}U)'
                f'</div>'
            )

        _delayed_step_u = float(round(_delayed_u / _step) * _step) if _delayed_u >= 0.25 else 0.0
        _split_banner = ""
        if _delayed_step_u > 0:
            _delay_win = "90–120m" if _eff_gi_val == "EXTENDED_DUAL" else "60–90m"
            _pct_now = int(round(_upfront_frac * 100))
            _pct_del = 100 - _pct_now
            _split_banner = (
                f'<div style="margin-top:7px;padding:5px 8px;border-radius:6px;'
                f'background:rgba(139,92,246,0.16);border:1px solid rgba(139,92,246,0.45);'
                f'font-size:0.77rem;color:#ddd6fe;font-weight:600;">'
                f'⏱️ Split-Bolus ({_pct_now}/{_pct_del}): {_meal_u:.1f}U upfront + '
                f'~{_delayed_step_u:g}U delayed in {_delay_win} (check CGM before 2nd dose)'
                f'</div>'
            )
        _sugg_lbl = "Suggested Now" if _delayed_step_u > 0 else "Suggested"

        st.markdown(
            f'''
            <div style="margin:6px 0 10px 0;padding:10px 12px;border-radius:10px;
                        background:{_bg_tint};border-left:4px solid {_accent};
                        border-top:1px solid rgba(255,255,255,0.10);
                        border-right:1px solid rgba(255,255,255,0.10);
                        border-bottom:1px solid rgba(255,255,255,0.10);">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <div>
                  <div style="font-size:0.76rem;font-weight:800;letter-spacing:0.05em;color:{_accent};">
                    {_badge}
                  </div>
                  <div style="font-size:0.72rem;color:#cbd5e1;">
                    1U:{_active_icr:g}g · ISF {_active_isf:g} · Target {_active_target:g} mmol/L
                  </div>
                </div>
                <div style="text-align:right;background:rgba(15,23,42,0.75);padding:4px 10px;
                            border-radius:8px;border:1px solid {_accent};">
                  <div style="font-size:0.63rem;color:#94a3b8;text-transform:uppercase;font-weight:700;">{_sugg_lbl}</div>
                  <div style="font-size:1.30rem;font-weight:900;color:#ffffff;line-height:1.15;">
                    {_default_1to10_u:g} U
                  </div>
                </div>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;
                          background:rgba(15,23,42,0.55);padding:6px 8px;border-radius:7px;font-size:0.78rem;">
                <div>
                  <span style="color:#94a3b8;">🍽️ Carbs ({sb_carbs:.0f}g):</span><br/>
                  <strong style="color:#f8fafc;font-size:0.92rem;">+{_meal_u:.1f} U</strong>
                </div>
                <div>
                  <span style="color:#94a3b8;">📈 Net Corr ({_cg:.1f}→{_p60_txt}):</span><br/>
                  <strong style="color:{'#fca5a5' if _corr_u < 0 else '#fde68a'};font-size:0.92rem;">{_corr_u:+.1f} U</strong>
                </div>
              </div>
              {_split_banner}
              {_iob_banner}
            </div>
            ''',
            unsafe_allow_html=True,
        )

    _prefill_note = (
        " *(Hypo Rescue → 0 U)*"
        if _is_hypo_rescue
        else (
            f" *(Suggested = {_default_1to10_u:g}U · tap **0U** if no insulin)*"
            if _auto_icr_on and (sb_carbs > 0 or _corr_u > 0)
            else ""
        )
    )
    st.caption(f"**Logged NovoRapid taken (U)**{_prefill_note}:")

    u_presets = [0, 2, 3, 4, 6, 8]
    up_cols = st.columns(len(u_presets), gap="small")
    for idx, u_val in enumerate(u_presets):
        with up_cols[idx]:
            st.button(
                f"{u_val}U",
                key=f"sb_up_btn_{u_val}",
                width="stretch",
                on_click=_set_sb_novo_preset,
                args=(float(u_val),),
            )

    sb_novo = float(
        st.number_input(
            "Logged NovoRapid taken (U, 0 if none)",
            min_value=0.0,
            max_value=40.0,
            step=0.5,
            key="sb_novo_meal_u_v2",
            on_change=_on_sb_novo_input_change,
            label_visibility="collapsed",
            help="Pre-filled at 1 U : 10 g when you pick a meal. Tap 0U or enter 0.0 to log a meal or drink with no insulin.",
        )
    )
    st.session_state["_sb_persisted_novo_u"] = sb_novo

    # E. Compact Timing selector (hides numeric input unless 'Custom' is chosen)
    _TIME_PILLS = {"Now": 0, "15m": 15, "30m": 30, "1h": 60, "Custom": -1}
    sb_when_lbl = st.radio(
        "When",
        options=list(_TIME_PILLS.keys()),
        index=0,
        horizontal=True,
        key="sb_when_pill_v2",
    )
    if _TIME_PILLS[sb_when_lbl] >= 0:
        sb_meal_mins_ago = _TIME_PILLS[sb_when_lbl]
    else:
        sb_meal_mins_ago = int(
            st.number_input(
                "Minutes ago",
                min_value=0,
                max_value=720,
                value=45,
                step=5,
                key="sb_meal_mins_ago_custom",
            )
        )

    btn_summary = f"💾 Save ({sb_carbs:.0f}g" + (f" + {sb_novo:g}U NovoRapid" if sb_novo > 0 else " meal") + (f" · {sb_meal_mins_ago}m ago)" if sb_meal_mins_ago > 0 else ")")
    if st.button(btn_summary, width="stretch", type="primary", key="sb_btn_save_meal_v2"):
        if sb_carbs <= 0 and sb_novo <= 0:
            st.warning("Enter carbs > 0 g or NovoRapid > 0 U before saving.")
        else:
            _commit_sidebar_meal_and_insulin_log(
                carbs_g=sb_carbs,
                novo_u=sb_novo,
                eff_gi=eff_gi,
                mins_ago=sb_meal_mins_ago,
                meal_ids=smart_sel.meal_ids,
                meal_label=smart_sel.canonical_summary,
            )
            st.session_state.pop("sb_qfav_active_id", None)
            st.session_state.pop("_sb_persisted_novo_u", None)
            st.session_state.pop("sb_novo_meal_u_v2", None)
            st.session_state.pop("_sb_last_carb_icr_sig", None)
            st.session_state.pop("sb_smart_meal_picks", None)
            st.sidebar.success(f"Saved {sb_carbs:.0f} g carbs + {sb_novo:.1f} U NovoRapid.")
            st.cache_data.clear()
            st.rerun()

with st.sidebar.expander("💉 Log Rapid Insulin Only", expanded=False):
    st.caption("**Tap NovoRapid units** or fine-tune:")
    if "sb_novo_only_units" not in st.session_state:
        st.session_state["sb_novo_only_units"] = 2.0
    ro_presets = [1, 2, 3, 4, 6, 8]
    ro_cols = st.columns(len(ro_presets), gap="small")
    for idx, ro_u in enumerate(ro_presets):
        with ro_cols[idx]:
            if st.button(f"{ro_u}U", key=f"sb_ro_btn_{ro_u}", width="stretch"):
                st.session_state["sb_novo_only_units"] = float(ro_u)
                st.rerun()
    sb_novo_only = st.number_input(
        "Logged NovoRapid taken (U)",
        min_value=0.5,
        max_value=40.0,
        step=0.5,
        key="sb_novo_only_units",
        label_visibility="collapsed",
    )
    ro_when = st.radio(
        "Timing",
        options=["Now", "15m", "30m", "1h", "Custom"],
        index=0,
        horizontal=True,
        key="sb_ro_when_pill",
    )
    sb_novo_mins_ago = (
        {"Now": 0, "15m": 15, "30m": 30, "1h": 60}[ro_when]
        if ro_when != "Custom"
        else int(st.number_input("Minutes ago", min_value=0, max_value=360, value=20, step=5, key="sb_novo_only_mins_ago"))
    )
    sb_novo_note = st.text_input(
        "Optional note",
        value="",
        placeholder="Optional note (e.g. correction)",
        key="sb_novo_only_note",
        label_visibility="collapsed",
    )
    if st.button(f"💾 Save {sb_novo_only:g}U NovoRapid", width="stretch", type="primary", key="sb_btn_novo_only"):
        _commit_sidebar_meal_and_insulin_log(
            carbs_g=0.0,
            novo_u=float(sb_novo_only),
            eff_gi="MEDIUM_GI",
            mins_ago=sb_novo_mins_ago,
            meal_label=sb_novo_note.strip(),
        )
        st.sidebar.success(f"Saved {sb_novo_only:.1f} U NovoRapid.")
        st.cache_data.clear()
        st.rerun()

with st.sidebar.expander(
    f"🛡️ Confirm Nightly Basal ({settings.TOUJEO_DAILY_UNITS:.0f}U Toujeo + {settings.LEVEMIR_DAILY_UNITS:.0f}U Levemir)",
    expanded=False,
):
    st.caption("8:15 PM AEST schedule — two-step confirmation prevents accidental clicks.")
    sb_toujeo_u = st.number_input(
        "Toujeo taken (U)",
        min_value=0.0,
        max_value=80.0,
        value=float(settings.TOUJEO_DAILY_UNITS),
        step=0.5,
        key="sb_basal_toujeo_u",
    )
    sb_levemir_u = st.number_input(
        "Levemir taken (U)",
        min_value=0.0,
        max_value=60.0,
        value=float(settings.LEVEMIR_DAILY_UNITS),
        step=0.5,
        key="sb_basal_levemir_u",
    )
    sb_basal_mins_ago = st.number_input(
        "Minutes ago (0 = just now)",
        min_value=0,
        max_value=360,
        value=0,
        step=5,
        key="sb_basal_mins_ago",
    )
    sb_basal_ack = st.checkbox(
        "Confirm basal doses have been taken",
        value=False,
        key="sb_basal_confirm_chk",
    )
    if st.button(
        "💾 Save Nightly Basal Log",
        width="stretch",
        disabled=not sb_basal_ack,
        key="sb_btn_confirm_basal",
    ):
        ev_dt = datetime.now(timezone.utc) - timedelta(minutes=int(sb_basal_mins_ago))
        now_iso = ev_dt.isoformat()
        logged_parts = []
        with SessionLocal() as db:
            for brand, units in [("TOUJEO", sb_toujeo_u), ("LEVEMIR", sb_levemir_u)]:
                if units and float(units) > 0:
                    uid = f"{brand}-" + hashlib.sha1(f"{now_iso}|{brand}|{units}".encode()).hexdigest()[:10]
                    process_decoded_envelope(
                        db,
                        None,
                        {
                            "envelope_type": "metabolic_event",
                            "payload": {
                                "event_uid": uid,
                                "timestamp": now_iso,
                                "event_type": "INSULIN_LOG",
                                "insulin_units": float(units),
                                "insulin_kind": "BASAL",
                                "insulin_brand": brand,
                                "notes": f"Confirmed nightly {brand.title()} basal ({units:.1f}U)",
                            },
                        },
                    )
                    logged_parts.append(f"{units:.1f} U {brand.title()}")
        st.sidebar.success(
            "Saved basal: " + " + ".join(logged_parts)
            if logged_parts
            else "No basal units > 0 entered."
        )
        st.cache_data.clear()
        st.rerun()

with st.sidebar.expander("🗑️ Undo Recent Log Entry", expanded=False):
    from zoneinfo import ZoneInfo as _sb_ZI
    from sqlalchemy import desc as _sb_desc
    from app.models.orm import MetabolicEventRecord as _SBEventRec

    with SessionLocal() as _udb:
        _recent_evs = (
            _udb.query(_SBEventRec)
            .order_by(_sb_desc(_SBEventRec.timestamp), _sb_desc(_SBEventRec.id))
            .limit(6)
            .all()
        )
        _ev_choices = {}
        for _ev in _recent_evs:
            _ts = _ev.timestamp
            _ts_utc = _ts.replace(tzinfo=timezone.utc) if _ts.tzinfo is None else _ts.astimezone(timezone.utc)
            _ts_str = _ts_utc.astimezone(_sb_ZI("Australia/Brisbane")).strftime("%-I:%M %p (%d %b)")
            if _ev.carbs_g and float(_ev.carbs_g) > 0:
                _desc = f"{_ev.carbs_g:.0f} g carbs"
            else:
                _b_raw = str(_ev.insulin_brand or _ev.insulin_kind or "Insulin")
                _b_clean = "NovoRapid" if _b_raw.upper() == "NOVORAPID" else _b_raw.title()
                _desc = f"{_b_clean} {_ev.insulin_units or 0:.1f} U"
            _ev_choices[f"{_ts_str} — {_desc} (#{_ev.id})"] = _ev.id
    if not _ev_choices:
        st.caption("No recent log entries found.")
    else:
        _sel_labels = st.multiselect(
            "Select entry to remove:",
            options=list(_ev_choices.keys()),
            key="sb_undo_event_multiselect",
        )
        if _sel_labels and st.button("🗑️ Delete Selected", width="stretch", key="sb_btn_delete_evs"):
            _ids_to_del = [_ev_choices[_lbl] for _lbl in _sel_labels]
            with SessionLocal() as _ddb:
                _ddb.query(_SBEventRec).filter(_SBEventRec.id.in_(_ids_to_del)).delete(synchronize_session=False)
                _ddb.commit()
            st.sidebar.success(f"Removed {len(_ids_to_del)} entry(s).")
            st.cache_data.clear()
            st.rerun()

# 4. SYSTEM, WATCH SYNC & BACKUPS (DEMOTED MAINTENANCE DRAWER)
with SessionLocal() as _vdb:
    _vault = get_historical_vault_stats(_vdb, tenant_id=active_tenant)

st.sidebar.markdown('<div class="sb-sec-label">System &amp; Devices</div>', unsafe_allow_html=True)
with st.sidebar.expander("⚙️ Watch Sync, Backups & Data Source", expanded=False):
    _vh = get_polar_vault_health()
    _age_m = _vh.get("minutes_since_last_sync")
    if _vh.get("is_healthy"):
        st.caption(
            f"⌚ **Connected Smartwatch:** Active · `{_vh['total_vault_rows']:,}` rows · synced `{_age_m:.0f}m ago`"
        )
    elif _age_m is not None:
        st.warning(f"⌚ Smartwatch sync was {_age_m:.0f}m ago (>6h).")
    else:
        st.caption("⌚ Smartwatch archive initializing...")

    if st.button("🔄 Sync Smartwatch (27-Day Buffer)", width="stretch", key="sb_btn_polar_sync"):
        _p_res = sync_polar_vantage_m3(days_back=27, trigger_source="SIDEBAR_MANUAL")
        if _p_res.get("status") == "ok":
            st.success(f"Synced {_p_res.get('upserted_rows', 0)} smartwatch records ({_p_res.get('total_vault_rows', 0):,} total).")
            st.rerun()
        else:
            st.warning(_p_res.get("message", "Smartwatch sync returned a warning."))

    st.divider()
    st.caption(
        f"🗄️ **Sensor Archive:** `{_vault['real_cgm_records']:,}` real CGM readings (`{_vault['archived_span_days']}d` span)"
    )
    if st.button("📦 Backup Archive Snapshot (Parquet)", width="stretch", key="sb_btn_parquet_snap"):
        with SessionLocal() as _bdb:
            snap_path = export_daily_historical_snapshot(_bdb, tenant_id=active_tenant, force=True)
        pq_path = None
        try:
            from app.ml.forecast_audit import export_zstd_parquet_cold_archive
            _all_cgm = load_cgm_dataframe(active_tenant, limit=500000, origin_filter="REAL_ONLY")
            pq_path = export_zstd_parquet_cold_archive(_all_cgm, tenant_id=active_tenant)
        except Exception:
            pq_path = None
        st.success(f"Saved backup to `{pq_path or snap_path}`")

    st.divider()
    _ORIGIN_LABELS = {
        "Real sensor & imported history (Recommended)": "REAL_ONLY",
        "Live LibreLinkUp stream only": "PHYSICAL",
        "LibreView CSV imports only": "HISTORICAL_IMPORT",
        "Simulated research stream only": "SIMULATED",
        "All streams (Real + Simulated)": "ALL",
    }
    _orig_choice = st.selectbox(
        "Data source filter (advanced)",
        options=list(_ORIGIN_LABELS.keys()),
        index=0,
        help="Keep on 'Real sensor & imported history' for normal everyday viewing.",
    )
    origin_filter = _ORIGIN_LABELS[_orig_choice]

    _p_nodes = load_polar_nodes_snapshot()
    if _p_nodes:
        with st.popover("⌚ View Latest Smartwatch Channels"):
            for _pn in _p_nodes:
                _pv_str = f"{_pn['primary_value']:.1f} {_pn['unit']}" if _pn["primary_value"] is not None else "Awaiting first sleep/test"
                st.caption(f"**{str(_pn['node_name']).replace('Polar ', 'Smartwatch ')}**: `{_pv_str}`")


st.caption(
    f"🛡️ **{settings.RESEARCH_DISCLAIMER}** | Primary Units: **mmol/L** (AU Target `3.9–10.0 mmol/L`) | "
    f"Nightly Basal Schedule: **20:15 AEST (`14U` Toujeo + `3U` Levemir)**"
)


def _render_active_workspace() -> None:
    cgm_df = load_cgm_dataframe(active_tenant, limit=selected_row_limit, origin_filter=origin_filter)
    if not cgm_df.empty and selected_hours is not None:
        cutoff_ts = cgm_df["timestamp"].max() - pd.Timedelta(hours=selected_hours)
        cgm_df = cgm_df[cgm_df["timestamp"] >= cutoff_ts].reset_index(drop=True)
    prefer_real_in_gnn = origin_filter in ("REAL_ONLY", "PHYSICAL", "HISTORICAL_IMPORT")

    # 1. LIVE GLUCOSE HERO, 3-INSULIN PK & STGNN FORECAST
    if workspace.startswith("1."):
        st.markdown("### Personal Glucose & Digital Twin Companion")
        if cgm_df.empty:
            st.info(f"No CGM telemetry matches filter `{origin_filter}`.")
        else:
            latest = cgm_df.iloc[-1]
            try:
                import re as _sb_re
                _now_c1 = datetime.now(timezone.utc)
                _dismissed = st.session_state.setdefault("_dismissed_split_uids", set())
                with SessionLocal() as _c1_db:
                    _recent_evs = (
                        _c1_db.query(MetabolicEventRecord)
                        .filter(MetabolicEventRecord.tenant_id == active_tenant)
                        .filter(MetabolicEventRecord.timestamp >= (_now_c1 - timedelta(hours=5)))
                        .order_by(MetabolicEventRecord.timestamp.asc())
                        .all()
                    )
                # Collect meal timestamps so a NovoRapid dose taken WITH a new drink/snack doesn't falsely clear an older split-bolus
                _meal_ts_list = [
                    (_m_ev.timestamp.replace(tzinfo=timezone.utc) if _m_ev.timestamp.tzinfo is None else _m_ev.timestamp.astimezone(timezone.utc))
                    for _m_ev in _recent_evs
                    if (_m_ev.carbs_g and float(_m_ev.carbs_g) > 0)
                ]

                _pending_splits = []
                for _ev in _recent_evs:
                    if not (_ev.carbs_g and float(_ev.carbs_g) > 0):
                        continue
                    _m = _sb_re.search(r"\[SPLIT_DUE:(\d+(?:\.\d+)?)U@(\d+)m\]", _ev.notes or "")
                    if not _m:
                        continue
                    _uid = str(_ev.event_uid or _ev.id)
                    if _uid in _dismissed:
                        continue
                    _ets = _ev.timestamp.replace(tzinfo=timezone.utc) if _ev.timestamp.tzinfo is None else _ev.timestamp.astimezone(timezone.utc)

                    def _clears_this_split(_b, _target_uid=_uid, _meal_ts=_ets, _meal_notes=_ev.notes or ""):
                        if (_b.event_type or "").upper() != "INSULIN_LOG":
                            return False
                        if (_b.insulin_brand or "").upper() != "NOVORAPID" or float(_b.insulin_units or 0) <= 0:
                            return False
                        _b_notes = _b.notes or ""
                        if f"[SPLIT_CLEARS:{_target_uid}]" in _b_notes or f"for {_meal_notes.split('—')[0].strip()}" in _b_notes:
                            return True
                        _bts = _b.timestamp.replace(tzinfo=timezone.utc) if _b.timestamp.tzinfo is None else _b.timestamp.astimezone(timezone.utc)
                        if (_bts - _meal_ts).total_seconds() < 1500.0:
                            return False
                        _paired_with_other_meal = any(
                            abs((_bts - _mts).total_seconds()) <= 120.0 and abs((_mts - _meal_ts).total_seconds()) > 120.0
                            for _mts in _meal_ts_list
                        )
                        return not _paired_with_other_meal

                    if not any(_clears_this_split(_b) for _b in _recent_evs):
                        _meal_name = (_ev.notes or "Split-Bolus Meal").split("—")[0].strip()
                        _pending_splits.append((_uid, _meal_name, _ets, float(_m.group(1)), int(_m.group(2))))

                if _pending_splits:
                    import math as _c1_math
                    _cg_live = float(latest.get("glucose_mmol") or 0.0)
                    _roc_live = float(latest.get("rate_of_change_mmol_min") or 0.0)
                    _iob_live, _ = _compute_logged_novorapid_and_carbs_at(_now_c1, _recent_evs)

                    _cob_live = 0.0
                    for _cev in _recent_evs:
                        if _cev.carbs_g and float(_cev.carbs_g) > 0:
                            _cts = _cev.timestamp.replace(tzinfo=timezone.utc) if _cev.timestamp.tzinfo is None else _cev.timestamp.astimezone(timezone.utc)
                            _dtm = (_now_c1 - _cts).total_seconds() / 60.0
                            if 0.0 <= _dtm <= 240.0:
                                _gic = (_cev.glycemic_index_class or "MEDIUM_GI").upper()
                                _tau = 28.0 if _gic == "HIGH_GI" else (55.0 if _gic == "LOW_GI" else 40.0)
                                if "[DUAL_WAVE]" in (_cev.notes or ""):
                                    _rem_c = 0.6 * (1.0 + _dtm / _tau) * _c1_math.exp(-_dtm / _tau) + 0.4 * (1.0 + _dtm / 95.0) * _c1_math.exp(-_dtm / 95.0)
                                else:
                                    _rem_c = (1.0 + _dtm / _tau) * _c1_math.exp(-_dtm / _tau)
                                _cob_live += float(_cev.carbs_g) * max(0.0, min(1.0, _rem_c))

                    _bcfg_c1 = st.session_state.get("physion_bolus_cfg") or {}
                    _hr_c1 = datetime.now(ZoneInfo("Australia/Brisbane")).hour
                    _icr_c1 = float(_bcfg_c1.get("morning_icr" if 5 <= _hr_c1 < 11 else "day_icr", 10.0))
                    _isf_c1 = float(_bcfg_c1.get("morning_isf" if 5 <= _hr_c1 < 11 else "day_isf", 2.0))
                    _tgt_c1 = float(_bcfg_c1.get("morning_target" if 5 <= _hr_c1 < 11 else "day_target", 6.0))
                    _step_c1 = 0.5 if float(_bcfg_c1.get("pen_step", 1.0)) <= 0.5 else 1.0

                    _cob_equiv_u = _cob_live / max(1.0, _icr_c1)
                    _unbacked_iob = max(0.0, float(_iob_live) - _cob_equiv_u)

                    for _uid, _mname, _ets, _orig_u, _delay_m in _pending_splits:
                        _elapsed_m = (_now_c1 - _ets).total_seconds() / 60.0
                        _rem_m = _delay_m - _elapsed_m
                        _due_aest = (_ets + timedelta(minutes=_delay_m)).astimezone(ZoneInfo("Australia/Brisbane")).strftime("%I:%M %p")

                        if _rem_m > 0:
                            _c_ban, _c_btn = st.columns([5.2, 1.0])
                            with _c_ban:
                                st.markdown(
                                    f'<div style="padding:10px 14px;border-radius:10px;margin:4px 0 10px 0;'
                                    f'background:rgba(139,92,246,0.14);border:1px solid rgba(139,92,246,0.45);'
                                    f'border-left:4px solid #a78bfa;color:#e2e8f0;font-size:0.88rem;">'
                                    f'<strong>⏱️ Split-Bolus Pending ({_mname})</strong> — '
                                    f'2nd dose (est. <strong>{_orig_u:g} U</strong>) due in '
                                    f'<strong>{int(round(_rem_m))} min</strong> ({_due_aest} AEST). '
                                    f'Live IOB: {float(_iob_live):.1f} U · Active COB: {_cob_live:.0f} g · Auto-recalculates when due.'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                            with _c_btn:
                                if st.button("✕ Dismiss", key=f"dismiss_split_{_uid}", use_container_width=True):
                                    _dismissed.add(_uid)
                                    st.rerun()
                        else:
                            _over_m = int(round(abs(_rem_m)))
                            _hold_low = (_cg_live > 0 and _cg_live < 5.0) or (_roc_live <= -0.05)
                            if _hold_low:
                                _adj_u = 0.0
                                _reason = f"Live BGL {_cg_live:.1f} mmol/L ({_roc_live * 60.0:+.1f}/hr) — too low or falling too fast."
                            else:
                                _p60_c1 = (
                                    latest.get("pred_60m_mmol")
                                    or latest.get("stgnn_p60")
                                    or (st.session_state.get("_sb_stgnn_bolus_ctx") or {}).get("p60")
                                )
                                _anchor_g = float(_p60_c1) if _p60_c1 is not None else _cg_live
                                _anchor_lbl = f"STGNN 60m {_anchor_g:.1f}" if _p60_c1 is not None else f"Live BGL {_cg_live:.1f}"
                                _bgl_corr = (_anchor_g - _tgt_c1) / max(0.2, _isf_c1)
                                _net_delta = _bgl_corr - _unbacked_iob
                                _raw_adj = max(0.0, _orig_u + min(3.0, _net_delta))
                                _adj_u = float(round(_raw_adj / _step_c1) * _step_c1)
                                _reason = (
                                    f"{_anchor_lbl} mmol/L (now {_cg_live:.1f}) · IOB {float(_iob_live):.1f} U "
                                    f"(COB {_cob_live:.0f}g covers ~{_cob_equiv_u:.1f} U → {_unbacked_iob:.1f} U unbacked) · Target {_tgt_c1:g}"
                                )

                            if _adj_u <= 0.0:
                                _c_ban, _c_btn = st.columns([5.0, 1.2])
                                with _c_ban:
                                    st.markdown(
                                        f'<div style="padding:10px 14px;border-radius:10px;margin:4px 0 10px 0;'
                                        f'background:rgba(16,185,129,0.14);border:1px solid rgba(16,185,129,0.45);'
                                        f'border-left:4px solid #34d399;color:#e2e8f0;font-size:0.88rem;">'
                                        f'<strong>🛡️ Split-Bolus Due (+{_over_m} min · {_mname}) — HOLD / 0 U RECOMMENDED</strong><br/>'
                                        f'<span style="color:#a7f3d0;">{_reason} (Original est. {_orig_u:g} U not required right now.)</span>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                with _c_btn:
                                    if st.button("✅ Clear", key=f"clear_split_{_uid}", use_container_width=True):
                                        _dismissed.add(_uid)
                                        st.rerun()
                            else:
                                _c_ban, _c_log, _c_skp = st.columns([4.4, 1.3, 0.9])
                                with _c_ban:
                                    st.markdown(
                                        f'<div style="padding:10px 14px;border-radius:10px;margin:4px 0 10px 0;'
                                        f'background:rgba(245,158,11,0.16);border:1px solid rgba(245,158,11,0.55);'
                                        f'border-left:4px solid #f59e0b;color:#fef3c7;font-size:0.88rem;">'
                                        f'<strong>🔔 SPLIT-BOLUS OVERDUE (+{_over_m} min · {_mname}) — Recalculated: {_adj_u:g} U</strong><br/>'
                                        f'<span style="color:#fde68a;">Original est. {_orig_u:g} U → Adjusted {_adj_u:g} U ({_reason})</span>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                with _c_log:
                                    if st.button(f"💉 Log {_adj_u:g} U", key=f"log_split_{_uid}", type="primary", use_container_width=True):
                                        with SessionLocal() as _ldb:
                                            _b_uid = "SPLIT-" + hashlib.sha1(f"{_now_c1.isoformat()}|{_adj_u}|{_uid}".encode()).hexdigest()[:10]
                                            process_decoded_envelope(
                                                _ldb,
                                                None,
                                                {
                                                    "envelope_type": "metabolic_event",
                                                    "payload": {
                                                        "event_uid": _b_uid,
                                                        "tenant_id": active_tenant,
                                                        "timestamp": _now_c1.isoformat(),
                                                        "event_type": "INSULIN_LOG",
                                                        "insulin_brand": "NOVORAPID",
                                                        "insulin_kind": "RAPID",
                                                        "insulin_units": float(_adj_u),
                                                        "notes": f"Split-Bolus 2nd dose for {_mname} (orig {_orig_u:g}U → {_adj_u:g}U) [SPLIT_CLEARS:{_uid}]",
                                                    },
                                                },
                                            )
                                        st.session_state.pop("_sb_stgnn_bolus_ctx", None)
                                        st.rerun()
                                with _c_skp:
                                    if st.button("✕ Skip", key=f"skip_split_{_uid}", use_container_width=True):
                                        _dismissed.add(_uid)
                                        st.rerun()
            except Exception as _split_err:
                st.caption(f"⚠️ Split-bolus tracker notice: `{_split_err}`")

            # --- Dynamic Console 1 Advisor: Hypo Carb Rescue + Stubborn High Correction ---
            try:
                import math as _dyn_math
                _dyn_c1_guard = True
                _cg_d = float(latest.get("glucose_mmol") or 0.0)
                _roc_d = float(latest.get("rate_of_change_mmol_min") or 0.0)
                _hr_bpm_d = float(latest.get("heart_rate_bpm") or 64.0)
                _mets_d = float(latest.get("activity_mets") or 1.0)
                _is_active_hr = (_hr_bpm_d >= 105.0) or (_mets_d >= 3.0)
                _polar_isf_mod = 1.0
                try:
                    _pn_d = load_polar_nodes_snapshot() or []
                    _mods = [float(x.get("insulin_sensitivity_mod") or 1.0) for x in _pn_d if x.get("insulin_sensitivity_mod")]
                    if _mods:
                        _prod = 1.0
                        for _m_v in _mods:
                            _prod *= _m_v
                        _polar_isf_mod = max(0.85, min(1.25, _prod))
                except Exception:
                    _polar_isf_mod = 1.0
                _ctx_d = st.session_state.get("_sb_stgnn_bolus_ctx") or {}
                _p30_d = latest.get("pred_30m_mmol") or latest.get("stgnn_p30") or _ctx_d.get("p30")
                _p60_d = latest.get("pred_60m_mmol") or latest.get("stgnn_p60") or _ctx_d.get("p60")

                _iob_d, _ = _compute_logged_novorapid_and_carbs_at(_now_c1, _recent_evs)
                _cob_d = 0.0
                _mins_since_novo = 999.0
                _mins_since_fast_carb = 999.0
                for _ev_d in _recent_evs:
                    _ets_d = _ev_d.timestamp.replace(tzinfo=timezone.utc) if _ev_d.timestamp.tzinfo is None else _ev_d.timestamp.astimezone(timezone.utc)
                    _dtm_d = (_now_c1 - _ets_d).total_seconds() / 60.0
                    if _dtm_d < 0:
                        continue
                    if (_ev_d.event_type or "").upper() == "INSULIN_LOG" and (_ev_d.insulin_brand or "").upper() == "NOVORAPID" and float(_ev_d.insulin_units or 0) > 0:
                        _mins_since_novo = min(_mins_since_novo, _dtm_d)
                    if _ev_d.carbs_g and float(_ev_d.carbs_g) > 0:
                        _gic_d = (_ev_d.glycemic_index_class or "MEDIUM_GI").upper()
                        if _gic_d == "HIGH_GI" or "Hypo Rescue" in (_ev_d.notes or ""):
                            _mins_since_fast_carb = min(_mins_since_fast_carb, _dtm_d)
                        if _dtm_d <= 240.0:
                            _tau_d = 28.0 if _gic_d == "HIGH_GI" else (55.0 if _gic_d == "LOW_GI" else 40.0)
                            if "[DUAL_WAVE]" in (_ev_d.notes or ""):
                                _rc_d = 0.6 * (1.0 + _dtm_d / _tau_d) * _dyn_math.exp(-_dtm_d / _tau_d) + 0.4 * (1.0 + _dtm_d / 95.0) * _dyn_math.exp(-_dtm_d / 95.0)
                            else:
                                _rc_d = (1.0 + _dtm_d / _tau_d) * _dyn_math.exp(-_dtm_d / _tau_d)
                            _cob_d += float(_ev_d.carbs_g) * max(0.0, min(1.0, _rc_d))

                _bcfg_d = st.session_state.get("physion_bolus_cfg") or {}
                _hr_d = datetime.now(ZoneInfo("Australia/Brisbane")).hour
                _icr_d = float(_bcfg_d.get("morning_icr" if 5 <= _hr_d < 11 else "day_icr", 10.0))
                _isf_d = float(_bcfg_d.get("morning_isf" if 5 <= _hr_d < 11 else "day_isf", 2.0))
                _tgt_d = float(_bcfg_d.get("morning_target" if 5 <= _hr_d < 11 else "day_target", 6.0))
                _step_d = 0.5 if float(_bcfg_d.get("pen_step", 1.0)) <= 0.5 else 1.0
                _unbacked_iob_d = max(0.0, float(_iob_d) - (_cob_d / max(1.0, _icr_d)))

                # 1) HYPO / IMPENDING LOW CARB RESCUE (Overrides all other banners)
                _is_hypo_risk = (
                    (_cg_d > 0 and _cg_d < 4.4)
                    or (_p30_d is not None and float(_p30_d) < 4.2)
                    or (_cg_d > 0 and _cg_d < 5.5 and _roc_d <= -0.06)
                    or (_is_active_hr and _unbacked_iob_d >= 1.0 and ((_cg_d > 0 and _cg_d < 5.5) or (_p30_d is not None and float(_p30_d) < 5.0)))
                )
                if _is_hypo_risk:
                    if _mins_since_fast_carb < 15.0:
                        _wait_m = max(1, int(round(15.0 - _mins_since_fast_carb)))
                        st.markdown(
                            f'<div style="padding:10px 14px;border-radius:10px;margin:4px 0 10px 0;'
                            f'background:rgba(59,130,246,0.14);border:1px solid rgba(59,130,246,0.45);'
                            f'border-left:4px solid #60a5fa;color:#dbeafe;font-size:0.88rem;">'
                            f'<strong>🍬 Hypo Rescue Logged ({int(round(_mins_since_fast_carb))}m ago)</strong> — '
                            f'Give fast carbs time to absorb; recheck BGL in <strong>~{_wait_m} min</strong> '
                            f'(Live {_cg_d:.1f} mmol/L · Active COB {_cob_d:.0f}g).'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        _anchor_low = min(_cg_d, float(_p30_d)) if (_p30_d is not None and _cg_d > 0) else _cg_d
                        _csf_d = max(0.05, _isf_d / max(1.0, _icr_d))
                        _rec_floor = 6.0 if _is_active_hr else 5.5
                        _deficit_g = max(0.0, _rec_floor - _anchor_low) / _csf_d
                        _iob_buf_g = min(15.0, _unbacked_iob_d * _icr_d * 0.5)
                        _rescue_g = int(max(10, min(30, round((_deficit_g + _iob_buf_g) / 5.0) * 5)))
                        _p30_txt = f" · 30m pred {float(_p30_d):.1f}" if _p30_d is not None else ""
                        from datetime import datetime as _dt_h, timedelta as _td_h, timezone as _tz_h
                        from app.models.orm import MetabolicEventRecord as _MER_h
                        _now_utc_h = _now_c1.astimezone(_tz_h.utc) if getattr(_now_c1, "tzinfo", None) else _now_c1.replace(tzinfo=_tz_h.utc)
                        _cutoff_20m_naive = (_now_utc_h - _td_h(minutes=20)).replace(tzinfo=None)
                        _snooze_until_h = st.session_state.get("_c1_hypo_snooze_until_utc")
                        _is_snoozed_h = bool(_snooze_until_h and _now_utc_h < _snooze_until_h)
                        _recent_carb_logged = False
                        try:
                            with SessionLocal() as _hchk_db:
                                _recent_carb_logged = (
                                    _hchk_db.query(_MER_h.id)
                                    .filter(
                                        _MER_h.tenant_id == active_tenant,
                                        _MER_h.timestamp >= _cutoff_20m_naive,
                                        _MER_h.carbs_g >= 5.0,
                                    )
                                    .first()
                                    is not None
                                )
                        except Exception:
                            _recent_carb_logged = False
                        # Urgent-low safety override: never suppress if live glucose drops below 3.6 mmol/L
                        _suppress_hypo_banner = (_is_snoozed_h or _recent_carb_logged) and not (_cg_d > 0 and _cg_d < 3.6)
                        if not _suppress_hypo_banner:
                            if _rescue_g <= 8:
                                _carb_hint = "≈ 2 jellybeans or ⅓ juice popper"
                            elif _rescue_g <= 13:
                                _carb_hint = "≈ ½ juice popper (100 mL) or 3 jellybeans"
                            elif _rescue_g <= 18:
                                _carb_hint = "≈ ¾ juice popper or 4–5 jellybeans"
                            else:
                                _carb_hint = "≈ 1 full juice popper (200 mL)"
                            _c_hb, _c_hbtn, _c_hdism = st.columns([2.85, 0.95, 0.60])
                            with _c_hb:
                                st.markdown(
                                    f'<div style="padding:10px 14px;border-radius:10px;margin:4px 0 10px 0;'
                                    f'background:rgba(239,68,68,0.16);border:1px solid rgba(239,68,68,0.55);'
                                    f'border-left:4px solid #ef4444;color:#fee2e2;font-size:0.88rem;">'
                                    f'<strong>🚨 LOW / IMPENDING HYPO{" · 🏃 Active HR (" + str(int(round(_hr_bpm_d))) + " bpm)" if _is_active_hr else ""} — Est. Fast Carbs: {_rescue_g} g <span style="font-weight:400;color:#fecaca;">({_carb_hint})</span></strong><br/>'
                                    f'<span style="color:#fecaca;">Live {_cg_d:.1f} mmol/L ({_roc_d * 60.0:+.1f}/hr){_p30_txt} · '
                                    f'Unbacked IOB {_unbacked_iob_d:.1f} U · Target floor {_rec_floor:.1f} mmol/L</span>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                            with _c_hbtn:
                                if st.button(f"🍬 Log {_rescue_g}g Carbs", key="c1_log_hypo_rescue", type="primary", use_container_width=True):
                                    with SessionLocal() as _hdb:
                                        _h_uid = "HYPO-" + hashlib.sha1(f"{_now_c1.isoformat()}|{_rescue_g}".encode()).hexdigest()[:10]
                                        process_decoded_envelope(
                                            _hdb,
                                            None,
                                            {
                                                "envelope_type": "metabolic_event",
                                                "payload": {
                                                    "event_uid": _h_uid,
                                                    "tenant_id": active_tenant,
                                                    "timestamp": _now_c1.isoformat(),
                                                    "event_type": "MEAL",
                                                    "carbs_g": float(_rescue_g),
                                                    "glycemic_index_class": "HIGH_GI",
                                                    "notes": f"Hypo Rescue Fast Carbs ({_rescue_g}g) — Console 1 Advisor",
                                                },
                                            },
                                        )
                                    st.session_state["_c1_hypo_snooze_until_utc"] = _now_utc_h + _td_h(minutes=20)
                                    st.session_state.pop("_sb_stgnn_bolus_ctx", None)
                                    st.rerun()
                            with _c_hdism:
                                if st.button("✓ Dismiss", key="c1_dismiss_hypo_rescue", help="Snooze for 20 min (re-alerts if <3.6 mmol/L)", use_container_width=True):
                                    st.session_state["_c1_hypo_snooze_until_utc"] = _now_utc_h + _td_h(minutes=20)
                                    st.rerun()

                # 2) STUBBORN HIGH INTER-MEAL CORRECTION (Gated: no pending split, 90m+ since last NovoRapid, not falling)
                elif (
                    not _pending_splits
                    and not _is_active_hr
                    and _cg_d >= 10.5
                    and (_p60_d is None or float(_p60_d) >= 9.5)
                    and _roc_d > -0.05
                    and _mins_since_novo >= 90.0
                ):
                    _anchor_hi = float(_p60_d) if _p60_d is not None else _cg_d
                    _hi_lbl = f"STGNN 60m {_anchor_hi:.1f}" if _p60_d is not None else f"Live {_cg_d:.1f}"
                    _raw_hi_u = ((_anchor_hi - _tgt_d) / max(0.2, _isf_d)) - _unbacked_iob_d
                    _corr_hi_u = float(round(max(0.0, min(3.0, _raw_hi_u)) / _step_d) * _step_d)
                    if _corr_hi_u >= _step_d:
                        _c_hib, _c_hibtn = st.columns([4.8, 1.4])
                        with _c_hib:
                            st.markdown(
                                f'<div style="padding:10px 14px;border-radius:10px;margin:4px 0 10px 0;'
                                f'background:rgba(245,158,11,0.14);border:1px solid rgba(245,158,11,0.45);'
                                f'border-left:4px solid #f59e0b;color:#fef3c7;font-size:0.88rem;">'
                                f'<strong>📈 Stubborn High Advisor — Suggested Correction: {_corr_hi_u:g} U</strong><br/>'
                                f'<span style="color:#fde68a;">{_hi_lbl} mmol/L (now {_cg_d:.1f}) · '
                                f'Last NovoRapid {int(round(_mins_since_novo))}m ago · Unbacked IOB {_unbacked_iob_d:.1f} U · Cap 3.0 U</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        with _c_hibtn:
                            if st.button(f"💉 Log {_corr_hi_u:g} U", key="c1_log_stubborn_hi", type="primary", use_container_width=True):
                                with SessionLocal() as _cdb:
                                    _c_uid = "CORR-" + hashlib.sha1(f"{_now_c1.isoformat()}|{_corr_hi_u}".encode()).hexdigest()[:10]
                                    process_decoded_envelope(
                                        _cdb,
                                        None,
                                        {
                                            "envelope_type": "metabolic_event",
                                            "payload": {
                                                "event_uid": _c_uid,
                                                "tenant_id": active_tenant,
                                                "timestamp": _now_c1.isoformat(),
                                                "event_type": "INSULIN_LOG",
                                                "insulin_brand": "NOVORAPID",
                                                "insulin_kind": "RAPID",
                                                "insulin_units": float(_corr_hi_u),
                                                "notes": f"Stubborn High Correction ({_corr_hi_u:g}U) — Console 1 Advisor",
                                            },
                                        },
                                    )
                                st.session_state.pop("_sb_stgnn_bolus_ctx", None)
                                st.rerun()
            except Exception as _dyn_err:
                st.caption(f"⚠️ Dynamic Console 1 Advisor notice: `{_dyn_err}`")
            metrics = compute_glycemic_summary_metrics(cgm_df["glucose_mmol"])
            snap8 = load_latest_nodes(active_tenant)
            with SessionLocal() as db:
                gnn_pred = safe_gnn_predict(
                    gnn_engine, db, tenant_id=active_tenant, prefer_real_cgm=prefer_real_in_gnn
                )
                corr = MetabolicCorrelationEngine(db, tenant_id=active_tenant).evaluate_current_state()

            g_val = latest["glucose_mmol"]
            mgdl_val = latest["glucose_mgdl"]
            roc_val = latest["rate_of_change_mmol_min"]
            glyph = ARROW_GLYPHS.get(str(latest["trend_arrow"] or "NOT_COMPUTABLE"), "•")
            wear_h = float(latest["elapsed_wear_hours"] or 72.0)
            wear_day = int(latest["wear_day"] or min(15, int(wear_h // 24) + 1))
            rem_days = max(0.0, 15.0 - wear_h / 24.0)

            novo_iob = snap8["NODE-04"]["novorapid_iob_u"] or 0.0
            toujeo_r = snap8["NODE-05"]["toujeo_basal_u_hr"] or 0.0
            levemir_r = snap8["NODE-06"]["levemir_basal_u_hr"] or 0.0

            # --- ISEE: Observational Digital-Twin Insulin Sensitivity Overview Card ---
            try:
                from app.ml.insulin_sensitivity import InsulinSensitivityEngine as _C1ISEE
                from app.dashboard.human_sensitivity_panel import render_insulin_sensitivity_overview_card
                _bcfg_isee = st.session_state.get('physion_bolus_cfg') or {}
                _isee_eng = _C1ISEE(
                    morning_isf=float(_bcfg_isee.get('morning_isf', 1.8)),
                    day_isf=float(_bcfg_isee.get('day_isf', 1.8)),
                    morning_icr=float(_bcfg_isee.get('morning_icr', 10.0)),
                    day_icr=float(_bcfg_isee.get('day_icr', 10.0)),
                )
                with SessionLocal() as _isee_db:
                    _isee_res = _isee_eng.evaluate(
                        db=_isee_db,
                        tenant_id=active_tenant,
                        cgm_df_override=cgm_df,
                        persist_snapshot=True,
                    )
                st.session_state["_c1_isee_result"] = _isee_res
            except Exception as _isee_err:
                st.session_state["_c1_isee_result"] = None

            render_human_centred_console1(
                latest_row=latest,
                cgm_df=cgm_df,
                wear_h=wear_h,
                gnn_pred=gnn_pred,
                corr=corr,
                local_scope={**globals(), **locals()},
            )

    # 2. AGP PERCENTILE RIBBONS, KINEMATICS, GRI & ROBUST VARIABILITY
    elif workspace.startswith("2."):
        render_human_centred_agp_console2(
            cgm_df=cgm_df,
            local_scope={**globals(), **locals()},
        )

    # 3. 3D 11-NODE CAUSAL GRAPH, 3-INSULIN PK & KINEMATIC STGNN
    elif workspace.startswith("3."):
        _c3_latest = cgm_df.iloc[-1] if not cgm_df.empty else None
        _c3_wear_h = float(
            (
                _c3_latest.get("elapsed_wear_hours")
                if hasattr(_c3_latest, "get") and _c3_latest.get("elapsed_wear_hours") is not None
                else None
            )
            or (
                _c3_latest.get("sensor_wear_hours")
                if hasattr(_c3_latest, "get") and _c3_latest.get("sensor_wear_hours") is not None
                else None
            )
            or 72.0
        )
        snap8 = load_latest_nodes(active_tenant)
        with SessionLocal() as _c3_db:
            _c3_gnn = safe_gnn_predict(gnn_engine, _c3_db, active_tenant, prefer_real_in_gnn)
            _c3_corr = MetabolicCorrelationEngine(_c3_db, tenant_id=active_tenant).evaluate_current_state()
        render_human_centred_graph_console3(
            latest_row=_c3_latest,
            cgm_df=cgm_df,
            wear_h=_c3_wear_h,
            gnn_pred=_c3_gnn or {},
            corr=_c3_corr or {},
            local_scope={**globals(), **locals()},
        )

    # 4. LIBRE 2 PLUS INGESTION & DIGITAL TWIN WORKBENCH
    elif workspace.startswith("4."):
        render_human_centred_workbench_console4(
            cgm_df=cgm_df,
            SessionLocal=SessionLocal,
            import_libreview_csv_fn=import_libreview_csv,
            LibreLinkUpBridge_cls=LibreLinkUpBridge,
            active_tenant=active_tenant,
            vault_stats=_vault or {},
            local_scope={**globals(), **locals()},
        )

    # 5. DUAL-UNIT EXPORT & METABOLIC EVENT LOG
    else:
        # Console 5 manages its own date-range selector; always load full stored CGM history so multi-week events match
        c5_full_cgm_df = load_cgm_dataframe(active_tenant, limit=500000, origin_filter=origin_filter)
        render_human_centred_logbook_console5(
            cgm_df=c5_full_cgm_df,
            SessionLocal=SessionLocal,
            active_tenant=active_tenant,
            local_scope={**globals(), **locals()},
        )


if auto_refresh_60s:
    @st.fragment(run_every="60s")
    def _live_auto_fragment() -> None:
        _render_active_workspace()

    _live_auto_fragment()
else:
    _render_active_workspace()
