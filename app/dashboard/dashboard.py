# app/dashboard/dashboard.py
"""
Physion — 8-Node Grounded Glucose, 3-Insulin PK (NovoRapid / Toujeo / Levemir) & Fitbit Versa Console.
STRICTLY FOR PERSONAL TELEMETRY & EXPLORATORY DATA ANALYSIS RESEARCH — NON-CLINICAL.
"""
import hashlib
import inspect
import os

# Keep CPU burst footprint tiny on shared Streamlit Community Cloud containers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import time
from datetime import datetime, timezone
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
from app.database.archiver import export_daily_historical_snapshot, get_historical_vault_stats


st.set_page_config(
    page_title="Physion — Libre 2 Plus, 3-Insulin PK & Fitbit Versa STGNN",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def get_cached_stgnn_engine() -> PhysionGNNInferenceEngine:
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
    import pandas as pd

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
    forecasts = gnn_pred.get("forecasts") or {}
    f30 = forecasts.get("30m") or {}
    f60 = forecasts.get("60m") or {}
    p10_30 = float(f30.get("p10", g_now))
    p50_30 = float(f30.get("p50", g_now))
    p50_60 = float(f60.get("p50", p50_30))
    p90_60 = float(f60.get("p90", g_now))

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
            f"**Fick Lag Verification:** Elevated velocity (`{roc_min:+.3f}/min`) or out-of-range reading amplifies the ~8-min vascular-to-ISF lag (NODE-02→NODE-01) — verify with a capillary BGL reading before acting on point values."
        )
    else:
        verify_bullets.append(
            "**Pipeline & Twin Provenance:** NODE-01 physical LibreLinkUp stream synced via Neon Postgres; note NODE-07 (Fitbit Versa HR/HRV/METs) currently reflects simulated digital-twin values."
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
def get_local_gnn_engine(engine_version: str = "v3.0-8node") -> PhysionGNNInferenceEngine:
    init_db_tables()
    with SessionLocal() as db:
        seed_physion_profiles_to_db(db)
    return get_cached_stgnn_engine()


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


def load_latest_8_nodes(tenant_id: str) -> Dict[str, dict]:
    snap: Dict[str, dict] = {}
    now_utc = datetime.now(timezone.utc)
    with SessionLocal() as db:
        recent_events = db.query(MetabolicEventRecord).filter_by(tenant_id=tenant_id).all()
        ev_novo, ev_carb = _compute_logged_novorapid_and_carbs_at(now_utc, recent_events)
        toujeo_r, levemir_r = compute_scheduled_basal_rates_u_hr(
            now_utc,
            toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
            levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
        )

        for nid in PHYSION_NODE_ORDER:
            r = (
                db.query(TelemetryRecord)
                .filter(TelemetryRecord.tenant_id == tenant_id, TelemetryRecord.node_id == nid)
                .order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id))
                .first()
            )
            snap[nid] = {
                "node_id": nid,
                "compartment": PHYSION_CANONICAL_NODES.get(nid, nid),
                "timestamp": r.timestamp if r else now_utc,
                "data_origin": r.data_origin if r else ("SCHEDULED_PK" if nid in ("NODE-04", "NODE-05", "NODE-06", "NODE-08") else "SIMULATED"),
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


# --- SIDEBAR & QUICK REAL INSULIN / MEAL LOGGER ---
gnn_engine = get_local_gnn_engine("v3.0-8node")

st.sidebar.title("Physion")
st.sidebar.caption("Libre 2 Plus • 3-Insulin PK • Fitbit Versa STGNN")
st.sidebar.warning(f"**Research Boundary:** {settings.RESEARCH_DISCLAIMER}")

active_tenant = st.sidebar.selectbox("Workspace Profile", ["DEMO-ORG"])
origin_filter = st.sidebar.selectbox(
    "Telemetry Provenance Filter",
    ["REAL_ONLY", "PHYSICAL", "HISTORICAL_IMPORT", "SIMULATED", "ALL"],
    index=0,
)

auto_refresh_60s = st.sidebar.toggle("Live 60s Auto-Refresh", value=True)

history_window_label = st.sidebar.selectbox(
    "Historical Timeframe",
    ["Last 12 Hours", "Last 24 Hours", "Last 7 Days", "Last 14 Days", "All Stored History"],
    index=1,
)
WINDOW_CONFIG_MAP = {
    "Last 12 Hours": (12, 1500),
    "Last 24 Hours": (24, 3000),
    "Last 7 Days": (168, 15000),
    "Last 14 Days": (336, 30000),
    "All Stored History": (None, 250000),
}
selected_hours, selected_row_limit = WINDOW_CONFIG_MAP[history_window_label]
with SessionLocal() as _vdb:
    _vault = get_historical_vault_stats(_vdb, tenant_id=active_tenant)
st.sidebar.caption(
    f"🗄️ **Permanent SQLite Vault:** `{_vault['real_cgm_records']:,}` real CGM pts "
    f"(`{_vault['archived_span_days']}d` span retained)"
)
if st.sidebar.button("📦 Snapshot Vault Backup Now", width="stretch"):
    with SessionLocal() as _bdb:
        snap_path = export_daily_historical_snapshot(_bdb, tenant_id=active_tenant, force=True)
    st.sidebar.success(f"Archived to `{snap_path}`")

workspace = st.sidebar.radio(
    "Analytics Console",
    [
        "1. Live Glucose, 3-Insulin PK & STGNN",
        "2. AGP Percentile Ribbons & Variability",
        "3. 8-Node Causal Graph & Fitbit Versa",
        "4. Libre 2 Plus Ingestion & Twin Workbench",
        "5. Dual-Unit Export & Event Log",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("**Quick Observational Meal & Insulin Log**")
with st.sidebar.expander("🍽️ Log Carbs + NovoRapid (1U : 10g)", expanded=False):
    sb_carbs = st.number_input("Meal Carbs (g)", min_value=0.0, max_value=250.0, value=40.0, step=5.0)
    sb_gi = st.selectbox("GI Speed", ["MEDIUM_GI", "HIGH_GI", "LOW_GI"])
    default_novo = round(sb_carbs / settings.NOVORAPID_CARB_RATIO_G_PER_U, 1)
    sb_novo = st.number_input("Injected NovoRapid (U)", min_value=0.0, max_value=40.0, value=default_novo, step=0.5)
    if st.button("💾 Record Meal & NovoRapid", width="stretch"):
        now_iso = datetime.now(timezone.utc).isoformat()
        with SessionLocal() as db:
            if sb_carbs > 0:
                uid_m = "MEAL-" + hashlib.sha1(f"{now_iso}|{sb_carbs}".encode()).hexdigest()[:10]
                process_decoded_envelope(
                    db,
                    None,
                    {
                        "envelope_type": "metabolic_event",
                        "payload": {
                            "event_uid": uid_m,
                            "timestamp": now_iso,
                            "event_type": "MEAL",
                            "carbs_g": sb_carbs,
                            "glycemic_index_class": sb_gi,
                            "notes": f"Logged with {sb_novo}U NovoRapid",
                        },
                    },
                )
            if sb_novo > 0:
                uid_i = "NOVO-" + hashlib.sha1(f"{now_iso}|{sb_novo}".encode()).hexdigest()[:10]
                process_decoded_envelope(
                    db,
                    None,
                    {
                        "envelope_type": "metabolic_event",
                        "payload": {
                            "event_uid": uid_i,
                            "timestamp": now_iso,
                            "event_type": "INSULIN_LOG",
                            "insulin_units": sb_novo,
                            "insulin_kind": "RAPID",
                            "insulin_brand": "NOVORAPID",
                            "notes": f"NovoRapid bolus ({sb_carbs}g carbs)",
                        },
                    },
                )
        st.sidebar.success(f"Logged {sb_carbs:.0f}g + {sb_novo:.1f}U NovoRapid.")
        st.rerun()

if st.sidebar.button("💉 Confirm 8:15 PM Basal (14U Toujeo + 3U Levemir)", width="stretch"):
    now_iso = datetime.now(timezone.utc).isoformat()
    with SessionLocal() as db:
        for brand, units in [("TOUJEO", settings.TOUJEO_DAILY_UNITS), ("LEVEMIR", settings.LEVEMIR_DAILY_UNITS)]:
            uid = f"{brand}-" + hashlib.sha1(f"{now_iso}|{brand}".encode()).hexdigest()[:10]
            process_decoded_envelope(
                db,
                None,
                {
                    "envelope_type": "metabolic_event",
                    "payload": {
                        "event_uid": uid,
                        "timestamp": now_iso,
                        "event_type": "INSULIN_LOG",
                        "insulin_units": units,
                        "insulin_kind": "BASAL",
                        "insulin_brand": brand,
                        "notes": "20:15 AEST nightly basal logged",
                    },
                },
            )
    st.sidebar.success("Logged 14U Toujeo + 3U Levemir.")
    st.rerun()

st.caption(
    f"🛡️ **{settings.RESEARCH_DISCLAIMER}** | Primary Units: **mmol/L** (AU Target `3.9–10.0 mmol/L`) | "
    f"Nightly Basal Schedule: **20:15 AEST (`14U` Toujeo + `3U` Levemir)**"
)

cgm_df = load_cgm_dataframe(active_tenant, limit=selected_row_limit, origin_filter=origin_filter)
if not cgm_df.empty and selected_hours is not None:
    cutoff_ts = cgm_df["timestamp"].max() - pd.Timedelta(hours=selected_hours)
    cgm_df = cgm_df[cgm_df["timestamp"] >= cutoff_ts].reset_index(drop=True)
prefer_real_in_gnn = origin_filter in ("REAL_ONLY", "PHYSICAL", "HISTORICAL_IMPORT")


# ==============================================================================
# 1. LIVE GLUCOSE HERO, 3-INSULIN PK & STGNN FORECAST
# ==============================================================================
if workspace.startswith("1."):
    st.markdown("### Live Interstitial Glucose, Active 3-Insulin PK & Sequence-STGNN Trajectory")

    if cgm_df.empty:
        st.info(f"No CGM telemetry matches filter `{origin_filter}`.")
    else:
        latest = cgm_df.iloc[-1]
        metrics = compute_glycemic_summary_metrics(cgm_df["glucose_mmol"])
        snap8 = load_latest_8_nodes(active_tenant)
        with SessionLocal() as db:
            gnn_pred = safe_gnn_predict(gnn_engine, db, tenant_id=active_tenant, prefer_real_cgm=prefer_real_in_gnn)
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

        h1, h2, h3, h4, h5, h6 = st.columns(6)
        h1.metric(
            "Live Glucose (NODE-01)",
            f"{g_val:.2f} mmol/L {glyph}" if pd.notna(g_val) else f"{latest['quality_flag']}",
            f"{mgdl_val:.0f} mg/dL | {latest['data_origin']}" if pd.notna(mgdl_val) else str(latest["data_origin"]),
            delta_color="off",
        )
        h2.metric(
            "Kalman Filtered & RoC",
            f"{(latest['kalman_glucose_mmol'] or g_val or 0.0):.2f} mmol/L",
            f"{(roc_val or 0.0):+.3f} mmol/L/min",
            delta_color="off",
        )
        h3.metric(
            "NovoRapid Bolus IOB",
            f"{novo_iob:.2f} U",
            f"Carb appearance: {(snap8['NODE-03']['carb_absorption_g_min'] or 0.0):.2f} g/m",
            delta_color="off",
        )
        h4.metric(
            "Active Basal (20:15 AEST)",
            f"{(toujeo_r + levemir_r):.2f} U/hr",
            f"Toujeo {toujeo_r:.2f} | Levemir {levemir_r:.2f}",
            delta_color="off",
        )
        h5.metric(
            "TIR (3.9–10.0) & CV%",
            f"{metrics['tir_pct']:.1f}% TIR",
            f"CV {metrics['cv_pct']:.1f}% | Median {metrics['median_mmol']:.2f}",
            delta_color="off",
        )
        h6.metric(
            "Libre 2 Plus Wear",
            f"Day {wear_day} / 15",
            f"{rem_days:.1f} days remaining",
            delta_color="off",
        )

        st.progress(
            min(1.0, wear_h / 360.0),
            text=(
                f"FreeStyle Libre 2 Plus: {wear_h:.1f} / 360.0h ({latest['sensor_serial'] or 'SENSOR'}) | "
                f"Engine: {gnn_pred.get('model_version', 'PhysionSTGNN')} {gnn_pred.get('sequence_shape', '')}"
            ),
        )

        cls_name = corr["classification"]
        if cls_name == "SENSOR_COMPRESSION_ARTIFACT":
            st.warning(f"🛏️ **COMPRESSION-LOW ARTIFACT ISOLATED:** {corr['summary']}")
        elif cls_name == "IMPENDING_HYPO_30M":
            st.error(f"⚠️ **HYPOGLYCEMIC TRAJECTORY RISK:** {corr['summary']}")
        elif cls_name in ("POSTPRANDIAL_SPIKE", "DAWN_PHENOMENON"):
            st.info(f"📈 **METABOLIC EXCURSION ({cls_name}):** {corr['summary']}")
        else:
            _live_novo = float(locals().get("novo_iob") or locals().get("ev_novo") or locals().get("active_novo_iob") or 0.0)
            _summary_txt = str(corr["summary"]).replace("NovoRapid 0.0U", f"NovoRapid {_live_novo:.2f}U") if _live_novo > 0 else corr["summary"]
            st.success(f"✅ **EUGLYCEMIC HOMEOSTASIS:** {_summary_txt}")

        render_console1_mrv_summary(
            latest_row=latest,
            cgm_df=cgm_df,
            wear_h=wear_h,
            gnn_pred=gnn_pred,
            corr=corr,
            local_scope=dict(locals()),
        )

        recent_df = cgm_df
        fig = go.Figure()
        fig.add_hrect(
            y0=3.9,
            y1=10.0,
            fillcolor="rgba(0, 200, 83, 0.09)",
            line_width=0,
            annotation_text="AU Target Range (3.9–10.0 mmol/L)",
        )
        fig.add_hline(y=3.9, line_dash="dash", line_color="#ff5252")
        fig.add_hline(y=3.0, line_dash="dot", line_color="#d50000")
        fig.add_hline(y=10.0, line_dash="dash", line_color="#ffb300")

        fig.add_trace(
            go.Scatter(
                x=recent_df["local_aest"],
                y=recent_df["glucose_mmol"],
                mode="markers+lines",
                marker=dict(size=5, color="#29b6f6"),
                line=dict(color="rgba(41,182,246,0.55)", width=1.6),
                name="Measured CGM (mmol/L)",
            )
        )
        if recent_df["kalman_glucose_mmol"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=recent_df["local_aest"],
                    y=recent_df["kalman_glucose_mmol"],
                    mode="lines",
                    line=dict(color="#00e676", width=2.5),
                    name="Causal Kalman Filtered (Live 1m)",
                )
            )

        y_candidates = [float(recent_df["glucose_mmol"].max()) if recent_df["glucose_mmol"].notna().any() else 11.0, 10.8]
        y_low_candidates = [float(recent_df["glucose_mmol"].min()) if recent_df["glucose_mmol"].notna().any() else 3.5, 3.0]

        if gnn_pred.get("horizon_forecasts_mmol") and pd.notna(g_val):
            t_last = recent_df["local_aest"].iloc[-1]
            f_times = [
                t_last,
                t_last + pd.Timedelta(minutes=15),
                t_last + pd.Timedelta(minutes=30),
                t_last + pd.Timedelta(minutes=60),
            ]
            hf = gnn_pred["horizon_forecasts_mmol"]
            p10s = [float(g_val), hf["15m"]["p10_mmol"], hf["30m"]["p10_mmol"], hf["60m"]["p10_mmol"]]
            p50s = [float(g_val), hf["15m"]["p50_mmol"], hf["30m"]["p50_mmol"], hf["60m"]["p50_mmol"]]
            p90s = [float(g_val), hf["15m"]["p90_mmol"], hf["30m"]["p90_mmol"], hf["60m"]["p90_mmol"]]
            y_candidates.append(max(p90s))
            y_low_candidates.append(min(p10s))

            fig.add_trace(go.Scatter(x=f_times, y=p90s, mode="lines", line=dict(width=0), showlegend=False))
            fig.add_trace(
                go.Scatter(
                    x=f_times,
                    y=p10s,
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(224, 64, 251, 0.20)",
                    line=dict(width=0),
                    name="Seq-STGNN p10–p90 Forecast Band",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=f_times,
                    y=p50s,
                    mode="lines+markers",
                    line=dict(color="#e040fb", width=2.5, dash="dot"),
                    name="Seq-STGNN Median Forecast (+15/30/60m)",
                )
            )

        fig.update_layout(
            yaxis=dict(
                title="Interstitial Glucose (mmol/L)",
                range=[max(1.8, min(y_low_candidates) - 0.5), max(y_candidates) + 0.8],
            ),
            xaxis_title="Local Time (AEST)",
            height=450,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig, width="stretch")


# ==============================================================================
# 2. AGP PERCENTILE RIBBONS & ROBUST VARIABILITY
# ==============================================================================
elif workspace.startswith("2."):
    st.markdown("### Ambulatory Glucose Profile (AGP) — 24-Hour AEST Median, IQR & 10th–90th Ribbons")
    if cgm_df.empty:
        st.info("No CGM readings available yet.")
    else:
        metrics = compute_glycemic_summary_metrics(cgm_df["glucose_mmol"])
        agp_df = compute_agp_percentile_ribbons(
            cgm_df, bin_minutes=30, tz_offset_hours=10, include_empty_slots=True
        )

        r1, r2, r3, r4, r5, r6 = st.columns(6)
        r1.metric("Median (p50)", f"{metrics['median_mmol']:.2f} mmol/L", f"Mean {metrics['mean_mmol']:.2f}", delta_color="off")
        r2.metric("Tukey's Trimean", f"{metrics['trimean_mmol']:.2f} mmol/L", f"10% Trimmed {metrics['trimmed_mean_mmol']:.2f}", delta_color="off")
        r3.metric("IQR (25th–75th)", f"{metrics['p25_mmol']:.2f}–{metrics['p75_mmol']:.2f}", f"Span {metrics['iqr_mmol']:.2f} mmol/L", delta_color="off")
        r4.metric("10th–90th Span", f"{metrics['p10_mmol']:.2f}–{metrics['p90_mmol']:.2f}", f"n = {metrics['sample_count']} ticks", delta_color="off")
        r5.metric("CV% & MAGE", f"{metrics['cv_pct']:.1f}%", f"MAGE {metrics['mage_mmol']:.2f} mmol/L", delta_color="off")
        r6.metric("Est. GMI", f"{metrics['gmi_pct']:.2f}%", "Research indicator only", delta_color="off")

        col_agp, col_tir = st.columns([1.65, 0.75])
        with col_agp:
            fig_agp = go.Figure()
            fig_agp.add_hrect(y0=3.9, y1=10.0, fillcolor="rgba(0, 200, 83, 0.08)", line_width=0)
            fig_agp.add_hline(y=3.9, line_dash="dash", line_color="#ff5252")
            fig_agp.add_hline(y=10.0, line_dash="dash", line_color="#ffb300")

            fig_agp.add_trace(go.Scatter(x=agp_df["slot_label"], y=agp_df["p90"], mode="lines", line=dict(width=0), connectgaps=False, showlegend=False))
            fig_agp.add_trace(
                go.Scatter(
                    x=agp_df["slot_label"],
                    y=agp_df["p10"],
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(41, 182, 246, 0.16)",
                    line=dict(width=0),
                    connectgaps=False,
                    name="10th–90th Percentile Band",
                )
            )
            fig_agp.add_trace(go.Scatter(x=agp_df["slot_label"], y=agp_df["p75"], mode="lines", line=dict(width=0), connectgaps=False, showlegend=False))
            fig_agp.add_trace(
                go.Scatter(
                    x=agp_df["slot_label"],
                    y=agp_df["p25"],
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(41, 182, 246, 0.38)",
                    line=dict(width=0),
                    connectgaps=False,
                    name="25th–75th IQR Band",
                )
            )
            fig_agp.add_trace(
                go.Scatter(
                    x=agp_df["slot_label"],
                    y=agp_df["p50"],
                    mode="lines+markers",
                    line=dict(color="#00e5ff", width=3),
                    connectgaps=False,
                    name="50th Percentile (Median)",
                )
            )
            fig_agp.update_layout(
                xaxis_title="Time of Day (Fixed 24-Hour AEST Clock: 00:00 → 23:30)",
                yaxis_title="Glucose (mmol/L)",
                height=400,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", y=1.08),
            )
            st.plotly_chart(fig_agp, width="stretch")

        with col_tir:
            st.markdown("#### AU Clinical Range Breakdown")
            tir_rows = [
                ("Urgent Low (<3.0 mmol/L)", metrics["tbr_level2_urgent_pct"]),
                ("Low (3.0–<3.9 mmol/L)", metrics["tbr_level1_pct"]),
                ("Target Range (3.9–10.0 mmol/L)", metrics["tir_pct"]),
                ("Tight Range (3.9–7.8 mmol/L)", metrics["tight_tir_pct"]),
                ("Elevated (>10.0–13.9 mmol/L)", metrics["tar_level1_pct"]),
                ("High (>13.9 mmol/L)", metrics["tar_level2_severe_pct"]),
            ]
            st.dataframe(pd.DataFrame(tir_rows, columns=["Glycemic Band", "Time (%)"]), width="stretch", hide_index=True)

        st.markdown("#### Rolling Robust MAD Z-Score Excursion Detector (AEST)")
        st.line_chart(cgm_df.tail(300), x="local_aest", y="robust_z", height=200)


# ==============================================================================
# 3. 8-NODE CAUSAL GRAPH, 3-INSULIN PK & FITBIT VERSA READINESS
# ==============================================================================
elif workspace.startswith("3."):
    st.markdown("### 8-Node Grounded Physiological Graph (Libre 2 Plus + 3 Insulins + Fitbit Versa Twin)")
    snap = load_latest_8_nodes(active_tenant)
    with SessionLocal() as db:
        gnn_pred = safe_gnn_predict(gnn_engine, db, tenant_id=active_tenant, prefer_real_cgm=prefer_real_in_gnn)
        corr = MetabolicCorrelationEngine(db, tenant_id=active_tenant).evaluate_current_state()

    overrides = compute_dynamic_edge_overrides(snap)
    coords = {
        "NODE-03": (-1.2, 0.9),   # Carbs
        "NODE-04": (-1.2, 0.35),  # NovoRapid Bolus
        "NODE-05": (-1.2, -0.25), # Toujeo 14U @ 20:15
        "NODE-06": (-1.2, -0.85), # Levemir 3U @ 20:15
        "NODE-02": (0.0, 0.2),    # Plasma BG Deconv
        "NODE-07": (0.15, -0.75), # Fitbit Versa Wearable
        "NODE-08": (0.45, 0.85),  # Circadian AEST + Sensor Wear
        "NODE-01": (1.2, 0.2),    # Libre 2 Plus CGM_ISF
    }

    fig_g = go.Figure()
    for e in CANONICAL_CAUSAL_EDGES:
        x0, y0 = coords[e.source]
        x1, y1 = coords[e.target]
        dyn_w = overrides.get((e.source, e.target), e.base_weight)
        edge_color = "#ff5252" if e.polarity == "ARTIFACT" else ("#00e676" if e.polarity == "EXCITATORY" else "#29b6f6")
        fig_g.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=max(1.6, dyn_w * 2.8), color=edge_color),
                hoverinfo="text",
                text=f"{e.source} → {e.target} ({e.mechanism}, w={dyn_w:.2f})",
                showlegend=False,
            )
        )

    nx_list, ny_list, n_labels, n_colors = [], [], [], []
    for nid in PHYSION_NODE_ORDER:
        x_c, y_c = coords[nid]
        nx_list.append(x_c)
        ny_list.append(y_c)
        nd = snap[nid]
        origin = nd.get("data_origin", "SIMULATED")
        n_labels.append(f"{nid}<br>{PHYSION_CANONICAL_NODES[nid]}")
        if origin == "PHYSICAL":
            n_colors.append("#00e676")   # Green = Live Hardware
        elif origin == "SCHEDULED_PK":
            n_colors.append("#ab47bc")   # Purple = Grounded PK / Clock Math
        else:
            n_colors.append("#29b6f6")   # Blue = Fitbit Versa Simulated Twin

    fig_g.add_trace(
        go.Scatter(
            x=nx_list,
            y=ny_list,
            mode="markers+text",
            marker=dict(size=28, color=n_colors, line=dict(width=2, color="#ffffff")),
            text=n_labels,
            textposition="top center",
            name="Green=Physical | Purple=Insulin PK/Clock | Blue=Fitbit Sim",
        )
    )
    fig_g.update_layout(
        height=420,
        xaxis=dict(visible=False, range=[-1.65, 1.65]),
        yaxis=dict(visible=False, range=[-1.25, 1.25]),
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.06),
    )

    c_graph, c_attr = st.columns([1.25, 1.0])
    with c_graph:
        st.plotly_chart(fig_g, width="stretch")
    with c_attr:
        st.markdown(
            f"#### Seq-STGNN State: `{gnn_pred.get('predicted_state', 'N/A')}` "
            f"({gnn_pred.get('confidence_pct', 0):.1f}%)"
        )
        if gnn_pred.get("top_causal_edges"):
            st.dataframe(pd.DataFrame(gnn_pred["top_causal_edges"]), width="stretch", hide_index=True)
        st.markdown("**Correlator Evidence:**")
        for ev in corr.get("causal_evidence", []):
            st.markdown(f"- {ev}")

    st.markdown("#### Synchronized 8-Node Compartment & Fitbit Versa Readiness Summary")
    compact_rows = []
    for nid in PHYSION_NODE_ORDER:
        d = snap[nid]
        if nid == "NODE-01":
            p_val = f"{d['glucose_mmol']:.2f} mmol/L" if d["glucose_mmol"] is not None else "WARMUP/OOR"
            s_val = f"Kalman {(d['kalman_glucose_mmol'] or 0.0):.2f} | RoC {(d['rate_of_change_mmol_min'] or 0.0):+.3f}/min"
        elif nid == "NODE-02":
            p_val = f"{(d['plasma_bg_est_mmol'] or d['glucose_mmol'] or 5.4):.2f} mmol/L"
            s_val = "Fick vascular lag deconvolution (~8m lead)"
        elif nid == "NODE-03":
            p_val = f"{(d['carb_absorption_g_min'] or 0.0):.3f} g/min"
            s_val = "Logged meal carbohydrate appearance"
        elif nid == "NODE-04":
            p_val = f"{(d['novorapid_iob_u'] or 0.0):.2f} U IOB"
            s_val = "NovoRapid (aspart) bolus (1U : 10g carb-coupled)"
        elif nid == "NODE-05":
            p_val = f"{(d['toujeo_basal_u_hr'] or 0.0):.3f} U/hr"
            s_val = f"Toujeo SoloStar ({settings.TOUJEO_DAILY_UNITS:.0f}U @ 20:15 AEST 36h depot)"
        elif nid == "NODE-06":
            p_val = f"{(d['levemir_basal_u_hr'] or 0.0):.3f} U/hr"
            s_val = f"Levemir ({settings.LEVEMIR_DAILY_UNITS:.0f}U @ 20:15 AEST overnight curve)"
        elif nid == "NODE-07":
            slp = SLEEP_STAGE_LABELS.get(int(d.get("sleep_stage_code") or 0), "Awake")
            p_val = f"{(d['heart_rate_bpm'] or 64):.0f} bpm | HRV {(d['hrv_rmssd_ms'] or 52):.0f} ms | {(d['activity_mets'] or 1.0):.1f} MET"
            s_val = (
                f"Fitbit Versa Sim: {int(d.get('steps_per_min') or 0)} steps/m | AZM {int(d.get('active_zone_min') or 0)} | "
                f"BrPM {(d.get('breathing_rate_brpm') or 14.0):.1f} | Skin dT {(d.get('skin_temp_delta_c') or 0.0):+.2f}°C | {slp}"
            )
        else:
            p_val = f"Dawn idx {(d['cortisol_stress_index'] or 0.2):.2f} | Comp {(d['compression_pressure_index'] or 0.0):.2f}"
            s_val = f"AEST 24h Clock + Libre Wear ({(d['elapsed_wear_hours'] or 0.0):.1f}/360h)"

        compact_rows.append(
            {
                "Node": nid,
                "Compartment": d["compartment"],
                "Provenance": d["data_origin"],
                "Primary Reading": p_val,
                "Details / Multimodal Channels": s_val,
            }
        )
    st.dataframe(pd.DataFrame(compact_rows), width="stretch", hide_index=True)


# ==============================================================================
# 4. LIBRE 2 PLUS INGESTION & DIGITAL TWIN WORKBENCH
# ==============================================================================
elif workspace.startswith("4."):
    st.markdown("### FreeStyle Libre 2 Plus Ingestion Hub & 8-Node Digital Twin Workbench")
    col_ing, col_sim = st.columns(2)

    with col_ing:
        st.markdown("#### 1. LibreView Historical CSV Batch Importer (AU `mmol/L` & `mg/dL`)")
        uploaded = st.file_uploader("Upload LibreView CSV Export", type=["csv"])
        if uploaded is not None and st.button("📥 Import LibreView CSV into Physion SQLite", type="primary"):
            csv_str = uploaded.getvalue().decode("utf-8-sig")
            with SessionLocal() as db:
                stats = import_libreview_csv(db, csv_str, tenant_id=active_tenant)
            st.success(
                f"Imported `{stats['glucose_imported']}` glucose readings & `{stats['events_imported']}` events "
                f"(`{stats['duplicates_skipped']}` duplicates skipped)."
            )

        st.divider()
        st.markdown("#### 2. Live LibreLinkUp Follower Poll (`1 Real + 7 PK/Fitbit Nodes`)")
        if st.button("🔄 Poll LibreLinkUp Follower API Once"):
            try:
                bridge = LibreLinkUpBridge(tenant_id=active_tenant, twin=get_twin_instance())
                res = bridge.poll_once()
                with SessionLocal() as db:
                    for b_obs in res["backfill_observations"]:
                        process_decoded_envelope(
                            db, None, {"envelope_type": "observation", "payload": b_obs.model_dump(mode="json")}
                        )
                    if res["hybrid_10_node_batch"]:
                        process_decoded_envelope(
                            db,
                            None,
                            {
                                "envelope_type": "telemetry_batch",
                                "payload": {"telemetry": [p.model_dump(mode="json") for p in res["hybrid_10_node_batch"]]},
                            },
                        )
                st.success(f"Polled sensor `{res['sensor_serial']}` cleanly.")
            except Exception as exc:
                st.error(f"LibreLinkUp poll error: {exc}")

    with col_sim:
        st.markdown("#### 3. Sandbox Perturbation Simulator *(Filter = `SIMULATED` or `ALL`)*")
        carbs = st.slider("Meal Carbohydrates (grams)", 0, 120, 50, 5)
        gi_cls = st.selectbox("Glycemic Index Class", ["LOW_GI", "MEDIUM_GI", "HIGH_GI"], index=1)
        novo_u = st.number_input("NovoRapid Bolus (U, default 1U:10g)", 0.0, 30.0, round(carbs / 10.0, 1), 0.5)
        ex_mets = st.slider("Fitbit Versa Workout Activity (METs)", 1.0, 12.0, 1.0, 0.5)
        sim_mins = st.slider("Advance Digital Twin Clock (minutes)", 5, 240, 90, 5)

        if st.button("🧪 Execute 8-Node Sandbox Run", type="primary", width="stretch"):
            twin = get_twin_instance()
            if carbs > 0 or novo_u > 0:
                twin.ingest_meal(float(carbs), gi_cls, accompanying_insulin_u=float(novo_u))
            if ex_mets > 1.2:
                twin.trigger_exercise(float(ex_mets), duration_minutes=min(45.0, float(sim_mins)))
            run_twin_minutes(int(sim_mins))
            st.success(f"Simulated {sim_mins}m across NODE-01..NODE-08.")
            st.rerun()


# ==============================================================================
# 5. DUAL-UNIT EXPORT & METABOLIC EVENT LOG
# ==============================================================================
else:
    st.markdown("### Dual-Unit Traceable Telemetry Export (`mmol/L` + `mg/dL`) & Insulin/Meal Log")
    if not cgm_df.empty:
        csv_bytes = cgm_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Dual-Unit CGM Telemetry CSV (mmol/L + mg/dL + AEST)",
            data=csv_bytes,
            file_name=f"physion_cgm_{active_tenant}_{origin_filter.lower()}.csv",
            mime="text/csv",
        )
        st.dataframe(cgm_df.tail(150), width="stretch", hide_index=True)

    with SessionLocal() as db:
        ev_rows = (
            db.query(MetabolicEventRecord)
            .filter_by(tenant_id=active_tenant)
            .order_by(desc(MetabolicEventRecord.timestamp))
            .limit(50)
            .all()
        )
    if ev_rows:
        st.markdown("#### Logged Meals & NovoRapid / Toujeo / Levemir Injections")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "timestamp_utc": r.timestamp,
                        "event_type": r.event_type,
                        "insulin_brand": r.insulin_brand,
                        "insulin_units": r.insulin_units,
                        "carbs_g": r.carbs_g,
                        "gi_class": r.glycemic_index_class,
                        "notes": r.notes,
                    }
                    for r in ev_rows
                ]
            ),
            width="stretch",
            hide_index=True,
        )

if auto_refresh_60s:
    time.sleep(60)
    st.rerun()