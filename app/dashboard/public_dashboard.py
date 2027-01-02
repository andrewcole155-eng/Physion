# app/dashboard/public_dashboard.py
"""
Physion Public Read-Only Viewer — Strictly Console 1 & Console 2, Zero Sidebar, Zero Write Paths.
Consoles 3, 4, and 5 and meal/bolus write loggers are intentionally never imported here.
"""
import inspect
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
from datetime import datetime, timedelta, timezone
from typing import Dict

import pandas as pd
import streamlit as st
from sqlalchemy import desc

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.anomaly.glycemic_analytics import (
    compute_glycemic_summary_metrics,
    compute_rolling_robust_zscores,
)
from app.anomaly.metabolic_correlation import MetabolicCorrelationEngine
from app.config.settings import settings
from app.dashboard.human_agp import render_human_centred_agp_console2
from app.dashboard.human_console import render_human_centred_console1
from app.database.sqlite import SessionLocal
from app.graph.physiology_topology import PHYSION_NODE_ORDER
from app.ml.physion_inference import (
    PhysionGNNInferenceEngine,
    _compute_logged_novorapid_and_carbs_at,
)
from app.models.orm import MetabolicEventRecord, TelemetryRecord
from app.models.telemetry import PHYSION_CANONICAL_NODES
from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr

st.set_page_config(
    page_title="Physion — Live Glucose & AGP Companion (Read-Only)",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Completely hide sidebar container, collapse chevron, and deploy button
st.markdown(
    """
    <style>
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarNav"],
    .stDeployButton {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Optional unlisted share-link guard (?k=<token>) if PHYSION_PUBLIC_TOKEN is set
_PUBLIC_TOKEN = os.getenv("PHYSION_PUBLIC_TOKEN", "").strip()
if _PUBLIC_TOKEN:
    _provided_k = str(st.query_params.get("k", "")).strip()
    if _provided_k != _PUBLIC_TOKEN:
        st.warning("This Physion live view requires a valid share link.")
        st.stop()

ARROW_GLYPHS: Dict[str, str] = {
    "DOUBLE_UP": "⇈",
    "SINGLE_UP": "↑",
    "FORTY_FIVE_UP": "↗",
    "FLAT": "→",
    "FORTY_FIVE_DOWN": "↘",
    "SINGLE_DOWN": "↓",
    "DOUBLE_DOWN": "⇊",
    "NOT_COMPUTABLE": "•",
}


@st.cache_resource
def get_cached_stgnn_engine(engine_version: str = "v4.3-readonly") -> PhysionGNNInferenceEngine:
    return PhysionGNNInferenceEngine()


def safe_readonly_gnn_predict(engine: PhysionGNNInferenceEngine, db, tenant_id: str) -> dict:
    params = inspect.signature(engine.predict).parameters
    kwargs = {"tenant_id": tenant_id}
    if "prefer_real_cgm" in params:
        kwargs["prefer_real_cgm"] = True
    if "skip_audit_write" in params:
        kwargs["skip_audit_write"] = True
    return engine.predict(db, **kwargs)


@st.cache_data(ttl=30, show_spinner=False)
def load_cgm_dataframe(tenant_id: str, limit: int = 4032, origin_filter: str = "REAL_ONLY") -> pd.DataFrame:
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


active_tenant = "DEMO-ORG"
tenant_id = active_tenant
origin_filter = "REAL_ONLY"
gnn_engine = get_cached_stgnn_engine()

_WINDOW_MAP = {
    "Last 6 hours": (6, 1500),
    "Last 12 hours": (12, 2000),
    "Last 24 hours": (24, 3500),
    "Last 3 days": (72, 9000),
    "Last 7 days": (168, 20000),
    "Last 14 days": (336, 40000),
}

hdr_col1, hdr_col2 = st.columns([3, 1])
with hdr_col1:
    workspace = st.radio(
        "Console View",
        options=[
            "1. Live Glucose & Companion",
            "2. AGP & Patterns",
        ],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="public_workspace_radio",
    )
with hdr_col2:
    win_label = st.selectbox(
        "History Window",
        options=list(_WINDOW_MAP.keys()),
        index=2 if workspace.startswith("1.") else 5,
        label_visibility="collapsed",
        key="public_window_select",
    )

selected_hours, selected_row_limit = _WINDOW_MAP[win_label]

st.caption(
    f"🛡️ **Read-Only Live View** | {settings.RESEARCH_DISCLAIMER} | "
    f"Primary Units: **mmol/L** (AU Target `3.9–10.0 mmol/L`)"
)

cgm_df = load_cgm_dataframe(active_tenant, limit=selected_row_limit, origin_filter=origin_filter)
if not cgm_df.empty and selected_hours is not None:
    cutoff_ts = cgm_df["timestamp"].max() - pd.Timedelta(hours=selected_hours)
    cgm_df = cgm_df[cgm_df["timestamp"] >= cutoff_ts].reset_index(drop=True)


@st.fragment(run_every="60s")
def _render_public_readonly_view() -> None:
    if workspace.startswith("1."):
        st.markdown("### Personal Glucose & Digital Twin Companion")
        if cgm_df.empty:
            st.info("No real CGM telemetry available right now.")
            return

        latest = cgm_df.iloc[-1]
        metrics = compute_glycemic_summary_metrics(cgm_df["glucose_mmol"])
        snap8 = load_latest_nodes(active_tenant)
        with SessionLocal() as db:
            gnn_pred = safe_readonly_gnn_predict(gnn_engine, db, tenant_id=active_tenant)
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
        toujeo_rate = toujeo_r
        levemir_rate = levemir_r

        # --- ISEE: Read-Only Observational Insulin Sensitivity Overview Card ---
        try:
            from app.ml.insulin_sensitivity import InsulinSensitivityEngine as _PubISEE
            from app.dashboard.human_sensitivity_panel import render_insulin_sensitivity_overview_card
            with SessionLocal() as _p_isee_db:
                _p_isee_res = _PubISEE().evaluate(
                    db=_p_isee_db,
                    tenant_id=active_tenant,
                    cgm_df_override=cgm_df,
                    persist_snapshot=False,
                )
            render_insulin_sensitivity_overview_card(_p_isee_res)
        except Exception:
            pass

        render_human_centred_console1(
            latest_row=latest,
            cgm_df=cgm_df,
            wear_h=wear_h,
            gnn_pred=gnn_pred,
            corr=corr,
            local_scope={**globals(), **locals()},
        )
    else:
        render_human_centred_agp_console2(
            cgm_df=cgm_df,
            local_scope={**globals(), **locals()},
        )


_render_public_readonly_view()
