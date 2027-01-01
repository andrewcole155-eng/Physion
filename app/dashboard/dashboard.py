# app/dashboard/dashboard.py
"""
Physion — 12-Node Grounded Glucose, 3-Insulin PK (NovoRapid / Toujeo / Levemir), Kinematics & STGNN v4.0 Console.
STRICTLY FOR PERSONAL TELEMETRY & EXPLORATORY DATA ANALYSIS RESEARCH — NON-CLINICAL.
"""
import hashlib
import inspect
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
    from app.dashboard.meal_catalog import increment_meal_usage
    if meal_ids:
        increment_meal_usage(meal_ids)
    now_iso = (datetime.now(timezone.utc) - timedelta(minutes=int(mins_ago))).isoformat()
    is_dual = eff_gi == "EXTENDED_DUAL"
    dual_tag = " [DUAL_WAVE]" if is_dual else ""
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
            st.session_state["sb_quick_carbs_num"] = 30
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

    # D. Auto-prepopulate NovoRapid at 1 U : 10 g when meal/carbs change, while allowing 0 U override anytime
    _ICR_GRAMS_PER_UNIT = 10.0
    _is_hypo_rescue = bool(
        smart_sel.canonical_summary
        and any(w in smart_sel.canonical_summary.lower() for w in ("hypo", "rescue", "jelly bean"))
    )
    _auto_icr_on = st.toggle(
        "Auto-fill 1U : 10g carbs (editable to 0U)",
        value=True,
        key="sb_auto_icr_1to10_toggle",
        help="Defaults NovoRapid to 1 U per 10 g carbs when you pick a meal, and lets you tap 0U or type 0 anytime to log food/drink without insulin.",
    )

    # Stable signature of ONLY the selected meal/carbs (so manual edits to 0U are never overwritten)
    _sorted_mids = tuple(sorted(int(x) for x in (smart_sel.meal_ids or [])))
    _carb_sig = f"{st.session_state.get('sb_meal_entry_mode', '⚡ Quick')}|{_sorted_mids}|{smart_sel.canonical_summary}|{sb_carbs:.1f}"
    _default_1to10_u = (
        0.0
        if (not _auto_icr_on or _is_hypo_rescue or sb_carbs <= 0)
        else float(round((sb_carbs / _ICR_GRAMS_PER_UNIT) * 2.0) / 2.0)
    )

    # Persistent non-widget state survives Streamlit widget cleanups across reruns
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

    _prefill_note = (
        " *(Hypo Rescue → 0 U)*"
        if _is_hypo_rescue
        else (
            f" *(1:10 default = {_default_1to10_u:g}U · tap **0U** if no insulin)*"
            if _auto_icr_on and sb_carbs > 0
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
        render_human_centred_logbook_console5(
            cgm_df=cgm_df,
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
