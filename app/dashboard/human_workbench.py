# app/dashboard/human_workbench.py
"""
Console 4 — Human-Centred "What-If Simulator & Data Sync" Workspace.
- Demotes infrequent CSV import and manual LibreLinkUp polling into a compact Sync Health Strip + collapsed drawer.
- Elevates the hypothetical What-If Sandbox with 1-click presets, dynamic Carb-to-Insulin ratio feedback,
  and an immediate side-by-side Simulation Output Panel (KPI cards + Plotly trajectory against 3.9-10.0 mmol/L).
- Preserves all backend ingestion (`import_libreview_csv`, `LibreLinkUpBridge`) and 8-node PK/twin math intact.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

AEST_TZ = ZoneInfo("Australia/Brisbane")

GI_DISPLAY_TO_CODE = {
    "Medium GI — Balanced meal (pasta, basmati, wholegrain)": "MEDIUM_GI",
    "High GI — Fast-absorbing carbs (white bread, juice, glucose)": "HIGH_GI",
    "Low GI — Slow-absorbing meal (legumes, oats, mixed protein/fat)": "LOW_GI",
}
GI_CODE_TO_DISPLAY = {v: k for k, v in GI_DISPLAY_TO_CODE.items()}


def _inject_workbench_css() -> None:
    st.markdown(
        """
        <style>
        .wb-sync-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 12px 18px;
            margin-bottom: 10px;
            font-size: 0.94rem;
            color: #e6edf3;
        }
        .wb-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 700;
        }
        .wb-pill-connected {
            background: rgba(46, 160, 67, 0.18);
            color: #7ee787;
            border: 1px solid #2ea043;
        }
        .wb-pill-idle {
            background: rgba(210, 153, 34, 0.18);
            color: #e3b341;
            border: 1px solid #d29922;
        }
        .wb-pill-error {
            background: rgba(248, 81, 73, 0.18);
            color: #ffa198;
            border: 1px solid #f85149;
        }
        .wb-sandbox-banner {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background: rgba(56, 139, 253, 0.10);
            border: 1px solid rgba(56, 139, 253, 0.45);
            border-radius: 12px;
            padding: 11px 16px;
            margin: 14px 0 14px 0;
            color: #e6edf3;
            font-size: 0.95rem;
        }
        .wb-ratio-box {
            background: #0d1117;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 9px 13px;
            margin-top: 6px;
            font-size: 0.92rem;
            color: #c9d1d9;
        }
        /* Neutralize Streamlit's destructive red primary button inside the sandbox workspace */
        div[data-testid="stButton"] > button[kind="secondaryFormSubmit"],
        div.wb-run-btn button {
            border-color: #388bfd !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _to_aest(ts_val: Any) -> Optional[datetime]:
    if ts_val is None:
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


def simulate_what_if_trajectory(
    start_glucose_mmol: float,
    start_roc_mmol_min: float,
    carbs_g: float,
    gi_class: str,
    novorapid_u: float,
    activity_mets: float,
    horizon_min: int,
    existing_novo_iob_u: float = 0.0,
    basal_u_hr: float = 0.50,
    start_time_aest: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Deterministic physics-informed 8-node PK/PD forward trajectory simulator for the What-If Sandbox.
    Uses the exact compartment time constants from `physion_inference.py`:
    - Gut carbohydrate absorption alpha-curve: tau_c in {HIGH_GI: 26m, MEDIUM_GI: 42m, LOW_GI: 65m}
    - NovoRapid aspart bolus gamma decay: tau_novo = 55.0m
    - Non-insulin exercise GLUT4 uptake proportional to (METs - 1.0)
    - Damped momentum relaxation from current Kalman rate of change.
    """
    anchor_dt = start_time_aest or datetime.now(timezone.utc).astimezone(AEST_TZ)
    tau_c = 26.0 if gi_class == "HIGH_GI" else (65.0 if gi_class == "LOW_GI" else 42.0)
    tau_novo = 55.0

    # Grounded physiological sensitivity parameters (aligned with 1U : 10g carb ratio & ISF ~2.5 mmol/L/U)
    isf_mmol_per_u = 2.50
    carb_rise_mmol_per_g = isf_mmol_per_u / 10.0  # 0.25 mmol/L per gram -> 10g balanced by 1U

    g_sim = float(np.clip(start_glucose_mmol, 2.2, 26.0))
    g_base = g_sim
    roc_init = float(np.clip(start_roc_mmol_min, -0.22, 0.22))

    rows: List[Dict[str, Any]] = []
    rows.append(
        {
            "minute": 0,
            "aest_dt": anchor_dt,
            "sim_glucose_mmol": round(g_sim, 2),
            "baseline_glucose_mmol": round(g_base, 2),
            "carb_rate_g_min": 0.0,
            "novo_iob_u": round(float(novorapid_u + existing_novo_iob_u), 2),
        }
    )

    prev_novo_rem = float(novorapid_u)
    prev_existing_rem = float(existing_novo_iob_u)

    for t in range(1, int(horizon_min) + 1):
        dt_f = float(t)

        # 1. Carbohydrate gut appearance rate (g/min) integrated over 1-min step
        # Integral of (dt / tau^2) * exp(-dt / tau) from 0..inf equals 1.0
        carb_appearance_g = float(carbs_g) * (dt_f / (tau_c * tau_c)) * math.exp(-dt_f / tau_c)

        # 2. NovoRapid bolus activity consumed in this minute (differential of gamma survival curve)
        curr_novo_rem = float(novorapid_u) * (1.0 + dt_f / tau_novo) * math.exp(-dt_f / tau_novo)
        novo_consumed_u = max(0.0, prev_novo_rem - curr_novo_rem)
        prev_novo_rem = curr_novo_rem

        # Existing background bolus IOB tail already on board at t=0
        curr_existing_rem = float(existing_novo_iob_u) * (1.0 + dt_f / tau_novo) * math.exp(-dt_f / tau_novo)
        existing_consumed_u = max(0.0, prev_existing_rem - curr_existing_rem)
        prev_existing_rem = curr_existing_rem

        # 3. Physical activity non-insulin GLUT4 uptake + gentle insulin sensitivity multiplier
        excess_mets = max(0.0, float(activity_mets) - 1.0)
        activity_sens_mult = 1.0 + min(0.45, 0.07 * excess_mets)
        direct_exercise_drop = 0.011 * excess_mets * (1.0 - math.exp(-dt_f / 15.0))

        # 4. Decaying initial Kalman momentum (20-min relaxation constant) + gentle homeostatic basal balance
        momentum_delta = roc_init * math.exp(-dt_f / 20.0)
        basal_drift = -0.0025 * (basal_u_hr - 0.48)

        # Update What-If trajectory
        dg_sim = (
            momentum_delta
            + (carb_appearance_g * carb_rise_mmol_per_g)
            - (novo_consumed_u * isf_mmol_per_u * activity_sens_mult)
            - (existing_consumed_u * isf_mmol_per_u)
            - direct_exercise_drop
            + basal_drift
        )
        g_sim = float(np.clip(g_sim + dg_sim, 2.0, 27.0))

        # Update "No New Input" reference trajectory (only initial momentum + already-on-board IOB)
        dg_base = momentum_delta - (existing_consumed_u * isf_mmol_per_u) + basal_drift
        g_base = float(np.clip(g_base + dg_base, 2.0, 27.0))

        rows.append(
            {
                "minute": t,
                "aest_dt": anchor_dt + timedelta(minutes=t),
                "sim_glucose_mmol": round(g_sim, 2),
                "baseline_glucose_mmol": round(g_base, 2),
                "carb_rate_g_min": round(carb_appearance_g, 3),
                "novo_iob_u": round(curr_novo_rem + curr_existing_rem, 2),
            }
        )

    return pd.DataFrame(rows)


def _build_what_if_figure(
    sim_df: pd.DataFrame,
    recent_history_df: Optional[pd.DataFrame] = None,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> go.Figure:
    fig = go.Figure()

    fig.add_hrect(
        y0=target_low,
        y1=target_high,
        fillcolor="rgba(46, 160, 67, 0.13)",
        line_width=0,
        annotation_text=f"AU Target Band ({target_low:.1f}–{target_high:.1f} mmol/L)",
        annotation_position="top left",
        annotation_font=dict(size=12.5, color="#7ee787"),
    )
    fig.add_hline(y=target_high, line_dash="dash", line_color="#e3b341", line_width=1.4)
    fig.add_hline(y=target_low, line_dash="dash", line_color="#ff7b72", line_width=1.4)
    fig.add_hline(y=3.0, line_dash="dot", line_color="#f85149", line_width=1.1)

    # Optional trailing 60-minute actual sensor context for visual continuity
    if recent_history_df is not None and not recent_history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=recent_history_df["aest_dt"],
                y=recent_history_df["glucose_mmol"],
                mode="lines",
                name="Recent sensor readings (last 60m)",
                line=dict(color="#58a6ff", width=2.2),
                hovertemplate="<b>Actual sensor</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
            )
        )

    if not sim_df.empty:
        start_t = sim_df["aest_dt"].iloc[0]
        fig.add_vline(x=start_t, line_dash="dot", line_color="#8b949e", line_width=1.2)

        # Reference drift with no new meal/bolus/workout
        fig.add_trace(
            go.Scatter(
                x=sim_df["aest_dt"],
                y=sim_df["baseline_glucose_mmol"],
                mode="lines",
                name="No-change baseline drift",
                line=dict(color="rgba(139, 148, 158, 0.70)", width=2.0, dash="dash"),
                hovertemplate="<b>Baseline (no new input)</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
            )
        )

        # Hypothetical What-If curve
        fig.add_trace(
            go.Scatter(
                x=sim_df["aest_dt"],
                y=sim_df["sim_glucose_mmol"],
                mode="lines",
                name="Simulated What-If trajectory",
                line=dict(color="#d2a8ff", width=3.4),
                customdata=np.stack([sim_df["minute"], sim_df["novo_iob_u"], sim_df["carb_rate_g_min"]], axis=-1),
                hovertemplate=(
                    "<b>What-If (+%{customdata[0]:.0f} min · %{x|%I:%M %p})</b><br>"
                    "Projected glucose: <b>%{y:.2f} mmol/L</b><br>"
                    "Active NovoRapid IOB: %{customdata[1]:.2f} U · Carb absorption: %{customdata[2]:.2f} g/min<extra></extra>"
                ),
            )
        )

        # Highlight Projected Peak marker
        idx_pk = int(sim_df["sim_glucose_mmol"].idxmax())
        pk_row = sim_df.loc[idx_pk]
        fig.add_trace(
            go.Scatter(
                x=[pk_row["aest_dt"]],
                y=[pk_row["sim_glucose_mmol"]],
                mode="markers+text",
                name="Projected peak",
                text=[f"Peak {pk_row['sim_glucose_mmol']:.1f} (+{int(pk_row['minute'])}m)"],
                textposition="top center",
                textfont=dict(size=12, color="#f0f6fc"),
                marker=dict(size=10, color="#ffa657", symbol="diamond", line=dict(width=1.5, color="#0d1117")),
                hoverinfo="skip",
            )
        )

    all_y = list(sim_df["sim_glucose_mmol"]) + list(sim_df["baseline_glucose_mmol"]) if not sim_df.empty else [7.0]
    if recent_history_df is not None and not recent_history_df.empty:
        all_y.extend(recent_history_df["glucose_mmol"].dropna().tolist())
    y_max = max(13.5, min(27.0, float(max(all_y)) + 1.8))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=370,
        margin=dict(l=52, r=28, t=36, b=48),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=13.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=12.5)),
        xaxis=dict(
            title=dict(text="Time (AEST)", font=dict(size=13, color="#c9d1d9")),
            tickformat="%-I:%M %p",
            tickfont=dict(size=12.5, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text="Glucose (mmol/L)", font=dict(size=13, color="#c9d1d9")),
            range=[2.0, y_max],
            dtick=2.0,
            tickfont=dict(size=12.5, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        hovermode="x unified",
    )
    return fig


def _apply_preset(carbs: int, gi_code: str, bolus: float, mets: float, horizon: int, preset_name: str) -> None:
    st.session_state["wb_carbs_g"] = int(carbs)
    st.session_state["wb_gi_display"] = GI_CODE_TO_DISPLAY.get(gi_code, list(GI_DISPLAY_TO_CODE.keys())[0])
    st.session_state["wb_novo_u"] = float(bolus)
    st.session_state["wb_mets"] = float(mets)
    st.session_state["wb_horizon_min"] = int(horizon)
    st.session_state["wb_active_preset_name"] = preset_name
    st.session_state["wb_trigger_autorun"] = True


def render_human_centred_workbench_console4(
    cgm_df: Optional[pd.DataFrame],
    SessionLocal: Callable,
    import_libreview_csv_fn: Callable,
    LibreLinkUpBridge_cls: Any,
    active_tenant: str = "DEMO-ORG",
    vault_stats: Optional[dict] = None,
    local_scope: Optional[Dict[str, Any]] = None,
    legacy_sandbox_runner: Optional[Callable] = None,
) -> None:
    """
    Renders the refactored Console 4 ("What-If Simulator & Data Sync").
    """
    _inject_workbench_css()
    local_scope = local_scope or {}
    vault_stats = vault_stats or {}

    # 1. PLAIN-LANGUAGE PAGE HEADER
    st.markdown("## What-If Simulator & Data Sync")
    st.caption(
        "Explore hypothetical meal, insulin, and activity scenarios safely — "
        "observational research simulation only (never for real-world insulin dosing decisions)."
    )

    # Determine live baseline anchor & sync freshness from cgm_df / vault_stats
    last_sync_dt: Optional[datetime] = None
    start_g = 7.0
    recent_60m_df = pd.DataFrame()

    if cgm_df is not None and not cgm_df.empty:
        df_c = cgm_df.copy()
        if "timestamp" in df_c.columns:
            df_c["aest_dt"] = pd.to_datetime(df_c["timestamp"], utc=True, errors="coerce").dt.tz_convert(AEST_TZ)
        elif "local_aest" in df_c.columns:
            s_loc = pd.to_datetime(df_c["local_aest"], errors="coerce")
            df_c["aest_dt"] = (
                s_loc.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward")
                if getattr(s_loc.dt, "tz", None) is None
                else s_loc.dt.tz_convert(AEST_TZ)
            )
        df_c["glucose_mmol"] = pd.to_numeric(df_c["glucose_mmol"], errors="coerce")
        df_c = df_c.dropna(subset=["aest_dt", "glucose_mmol"]).sort_values("aest_dt")
        if not df_c.empty:
            last_sync_dt = df_c["aest_dt"].iloc[-1].to_pydatetime()
            start_g = float(df_c["glucose_mmol"].iloc[-1])
            recent_60m_df = df_c[df_c["aest_dt"] >= (last_sync_dt - timedelta(minutes=60))].copy()

    if last_sync_dt is None and vault_stats.get("max_ts") is not None:
        last_sync_dt = _to_aest(vault_stats.get("max_ts"))

    now_aest = datetime.now(timezone.utc).astimezone(AEST_TZ)
    last_poll_err = st.session_state.get("wb_last_sync_error")
    if last_poll_err:
        conn_badge_html = '<span class="wb-pill wb-pill-error">🔴 Error</span>'
    elif last_sync_dt is not None and (now_aest - last_sync_dt).total_seconds() <= 900:
        conn_badge_html = '<span class="wb-pill wb-pill-connected">🟢 Connected</span>'
    else:
        conn_badge_html = '<span class="wb-pill wb-pill-idle">🕒 Idle</span>'

    if last_sync_dt is not None:
        age_m = max(0, int(round((now_aest - last_sync_dt).total_seconds() / 60.0)))
        age_txt = "just now" if age_m <= 1 else (f"{age_m}m ago" if age_m < 60 else f"{age_m / 60.0:.1f}h ago")
        sync_ts_str = f"{last_sync_dt.strftime('%-I:%M %p AEST (%-d %b)')} · {age_txt}"
    else:
        sync_ts_str = "No sensor sync recorded yet"

    total_vault_rows = (
        vault_stats.get("cgm_count")
        or vault_stats.get("total_cgm_records")
        or (len(cgm_df) if cgm_df is not None else 0)
    )
    last_import_count = st.session_state.get("wb_last_import_count")
    rec_label = (
        f"{last_import_count} added in last sync ({total_vault_rows:,} total stored)"
        if last_import_count is not None
        else f"{int(total_vault_rows):,} stored sensor readings"
    )

    # 2. COMPACT SYNC HEALTH STRIP + COLLAPSIBLE DATA OPS DRAWER (Demoted)
    st.markdown(
        f"""
        <div class="wb-sync-strip" role="status" aria-label="Data sync health strip">
            <div><strong>Sensor Link:</strong> &nbsp;{conn_badge_html}</div>
            <div><strong>Last Sync:</strong> {sync_ts_str}</div>
            <div><strong>Records:</strong> {rec_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🔌 Data Sources & Sync Status (Manual Poll & LibreView CSV Import)", expanded=False):
        dc1, dc2 = st.columns([1.0, 1.35], gap="large")

        with dc1:
            st.markdown("#### Live Sensor Sync")
            st.caption(
                "Your background VPS poller syncs LibreLinkUp automatically every minute. "
                "Use **Poll Now** if you want an immediate manual refresh."
            )
            if st.button("🔄 Poll Now", use_container_width=True, key="wb_btn_poll_now"):
                try:
                    bridge = LibreLinkUpBridge_cls()
                    with SessionLocal() as db:
                        # Support whichever poll method signature LibreLinkUpBridge exposes
                        if hasattr(bridge, "poll_once"):
                            import inspect
                            sig = inspect.signature(bridge.poll_once).parameters
                            if "db" in sig and "tenant_id" in sig:
                                poll_res = bridge.poll_once(db=db, tenant_id=active_tenant)
                            elif "db" in sig:
                                poll_res = bridge.poll_once(db)
                            else:
                                poll_res = bridge.poll_once()
                        elif hasattr(bridge, "sync_once"):
                            poll_res = bridge.sync_once(db)
                        else:
                            raise AttributeError("LibreLinkUpBridge has no poll_once / sync_once method")

                    st.session_state["wb_last_sync_error"] = None
                    added_n = (
                        poll_res.get("inserted", poll_res.get("rows_added", poll_res.get("count", 1)))
                        if isinstance(poll_res, dict)
                        else 1
                    )
                    st.session_state["wb_last_import_count"] = added_n
                    msg_ok = f"Live sensor poll succeeded ({added_n} update(s) processed at {now_aest.strftime('%-I:%M:%S %p AEST')})."
                    st.toast(f"✅ {msg_ok}")
                    st.success(msg_ok)
                except Exception as exc:
                    st.session_state["wb_last_sync_error"] = str(exc)
                    st.toast("⚠️ Manual sensor poll encountered an error.")
                    st.error(f"Manual poll failed: {exc}")

        with dc2:
            st.markdown("#### LibreView Historical CSV Import")
            st.caption("Upload a historical LibreView CSV export (supports both Australian `mmol/L` and `mg/dL` files).")
            csv_file = st.file_uploader(
                "Select LibreView CSV file",
                type=["csv"],
                key="wb_libreview_csv_uploader",
                label_visibility="collapsed",
            )
            if csv_file is not None:
                if st.button("📥 Import Selected CSV History", use_container_width=True, key="wb_btn_import_csv"):
                    try:
                        import inspect
                        raw_bytes = csv_file.getvalue()
                        with SessionLocal() as db:
                            sig_imp = inspect.signature(import_libreview_csv_fn).parameters
                            if "tenant_id" in sig_imp:
                                imp_res = import_libreview_csv_fn(db, raw_bytes, tenant_id=active_tenant)
                            else:
                                imp_res = import_libreview_csv_fn(db, raw_bytes)

                        st.session_state["wb_last_sync_error"] = None
                        if isinstance(imp_res, dict):
                            rows_in = imp_res.get("inserted", imp_res.get("imported", imp_res.get("count", 0)))
                            d_min = imp_res.get("min_timestamp") or imp_res.get("start_date")
                            d_max = imp_res.get("max_timestamp") or imp_res.get("end_date")
                            range_clause = f" covering {d_min} → {d_max}" if (d_min and d_max) else ""
                        else:
                            rows_in = int(imp_res) if isinstance(imp_res, (int, float)) else 0
                            range_clause = ""

                        st.session_state["wb_last_import_count"] = rows_in
                        done_msg = f"Imported {rows_in:,} historical readings from `{csv_file.name}`{range_clause}."
                        st.toast(f"✅ {done_msg}")
                        st.success(done_msg)
                    except Exception as exc:
                        st.session_state["wb_last_sync_error"] = str(exc)
                        st.toast("⚠️ CSV import failed.")
                        st.error(f"Could not import `{csv_file.name}`: {exc}")

    # 3. ELEVATED "WHAT-IF" SAFE SANDBOX WORKSPACE
    start_roc = float(
        local_scope.get("kalman_roc")
        or local_scope.get("roc_val")
        or 0.0
    )
    existing_iob = float(
        local_scope.get("novo_iob")
        or local_scope.get("ev_novo")
        or 0.0
    )
    toujeo_r = float(local_scope.get("toujeo_r") or 0.45)
    levemir_r = float(local_scope.get("levemir_r") or 0.05)

    st.markdown(
        f"""
        <div class="wb-sandbox-banner" role="note">
            <div>
                🛡️ <strong>Safe What-If Sandbox:</strong> Simulated runs stay isolated in memory and
                <strong>do not</strong> overwrite your real daily sensor or insulin logs.
            </div>
            <div style="color:#b1bac4; font-size:0.88rem;">
                Starting anchor: <strong>{start_g:.1f} mmol/L</strong> (current active IOB: {existing_iob:.2f} U)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Session defaults
    if "wb_carbs_g" not in st.session_state:
        st.session_state["wb_carbs_g"] = 50
    if "wb_gi_display" not in st.session_state:
        st.session_state["wb_gi_display"] = GI_CODE_TO_DISPLAY["MEDIUM_GI"]
    if "wb_novo_u" not in st.session_state:
        st.session_state["wb_novo_u"] = 5.0
    if "wb_mets" not in st.session_state:
        st.session_state["wb_mets"] = 1.0
    if "wb_horizon_min" not in st.session_state:
        st.session_state["wb_horizon_min"] = 120

    # 1-Click Scenario Presets
    st.markdown("**1-Click Scenario Presets:**")
    p1, p2, p3, p4 = st.columns(4, gap="small")
    with p1:
        st.button(
            "🍽️ Standard Meal (50g)",
            use_container_width=True,
            on_click=_apply_preset,
            args=(50, "MEDIUM_GI", 5.0, 1.0, 120, "Standard Meal (50g)"),
            key="wb_pre_std",
        )
    with p2:
        st.button(
            "⚡ High-GI Spike (75g)",
            use_container_width=True,
            on_click=_apply_preset,
            args=(75, "HIGH_GI", 4.0, 1.0, 150, "High-GI Spike (75g)"),
            key="wb_pre_hgi",
        )
    with p3:
        st.button(
            "🚶 Post-Meal Walk (3.5 METs)",
            use_container_width=True,
            on_click=_apply_preset,
            args=(45, "MEDIUM_GI", 3.5, 3.5, 120, "Post-Meal Walk (3.5 METs)"),
            key="wb_pre_walk",
        )
    with p4:
        st.button(
            "🏃 Active Run (7.0 METs)",
            use_container_width=True,
            on_click=_apply_preset,
            args=(0, "LOW_GI", 0.0, 7.0, 90, "Active Run (7.0 METs, fasted)"),
            key="wb_pre_run",
        )

    st.markdown("")
    left_ctrl, right_out = st.columns([1.05, 1.35], gap="large")

    with left_ctrl:
        with st.container(border=True):
            st.markdown("#### Scenario Controls")
            sub_c1, sub_c2 = st.columns(2, gap="medium")

            with sub_c1:
                st.markdown("**Nutrition & Insulin**")
                carbs_val = st.slider(
                    "Meal Carbs (g)",
                    min_value=0,
                    max_value=200,
                    step=5,
                    key="wb_carbs_g",
                )
                gi_disp = st.selectbox(
                    "Glycemic Speed (GI)",
                    options=list(GI_DISPLAY_TO_CODE.keys()),
                    key="wb_gi_display",
                )
                novo_val = st.number_input(
                    "Hypothetical NovoRapid (U)",
                    min_value=0.0,
                    max_value=35.0,
                    step=0.5,
                    key="wb_novo_u",
                )

                # Dynamic Implied Carb-to-Insulin Ratio badge
                if carbs_val > 0 and novo_val > 0:
                    implied_ratio = carbs_val / novo_val
                    ratio_str = f"<strong>1 U : {implied_ratio:.1f} g</strong> carbs"
                elif carbs_val > 0 and novo_val == 0:
                    ratio_str = f"<strong>Unbolused meal</strong> ({carbs_val} g carbs, 0 U)"
                elif carbs_val == 0 and novo_val > 0:
                    ratio_str = f"<strong>Standalone insulin test</strong> ({novo_val:.1f} U, 0 g carbs)"
                else:
                    ratio_str = "<strong>Baseline drift</strong> (0 g carbs, 0 U bolus)"

                st.markdown(
                    f'<div class="wb-ratio-box">⚖️ Implied Carb-to-Insulin Ratio:<br>{ratio_str}</div>',
                    unsafe_allow_html=True,
                )

            with sub_c2:
                st.markdown("**Activity & Horizon**")
                mets_val = st.slider(
                    "Workout Intensity (METs)",
                    min_value=1.0,
                    max_value=12.0,
                    step=0.5,
                    key="wb_mets",
                    help="1.0 = Quiet Rest · 2.5 = Light Stroll · 3.5 = Brisk Walk · 6.0 = Cycling · 7.0+ = Running",
                )
                if mets_val < 1.6:
                    act_tag = "🛋️ Resting / Desk work (1.0 MET)"
                elif mets_val < 3.0:
                    act_tag = "🚶 Light movement / Gentle walk"
                elif mets_val < 5.0:
                    act_tag = "🥾 Brisk walk / Moderate activity"
                elif mets_val < 7.5:
                    act_tag = "🚴 Vigorous cardio / Jogging"
                else:
                    act_tag = "🏃 High-intensity running / Sport"
                st.caption(f"Activity level: **{act_tag}** (*1.0 = Rest · 3.5 = Brisk Walk · 7.0 = Run*)")

                horizon_val = st.slider(
                    "Simulation Horizon (minutes)",
                    min_value=30,
                    max_value=240,
                    step=15,
                    key="wb_horizon_min",
                )

                persist_db_chk = st.checkbox(
                    "Also write simulated ticks to database research stream",
                    value=False,
                    key="wb_persist_sim_db",
                    help="Leave unchecked (recommended) to keep What-If tests purely in this sandbox without writing SIMULATED rows to Neon Postgres.",
                )

            st.markdown("")
            btn_c1, btn_c2 = st.columns([1.6, 1.0], gap="small")
            with btn_c1:
                run_clicked = st.button(
                    "▶️ Run What-If Simulation",
                    use_container_width=True,
                    key="wb_btn_run_sim",
                )
            with btn_c2:
                def _reset_sandbox():
                    st.session_state["wb_carbs_g"] = 0
                    st.session_state["wb_gi_display"] = GI_CODE_TO_DISPLAY["MEDIUM_GI"]
                    st.session_state["wb_novo_u"] = 0.0
                    st.session_state["wb_mets"] = 1.0
                    st.session_state["wb_horizon_min"] = 90
                    st.session_state.pop("wb_last_sim_result", None)
                    st.session_state.pop("wb_active_preset_name", None)

                st.button(
                    "↺ Reset to Baseline",
                    use_container_width=True,
                    on_click=_reset_sandbox,
                    key="wb_btn_reset_sim",
                )

    # Execute simulation on button click, preset click, or initial load so the right panel is immediately alive
    should_run = (
        run_clicked
        or st.session_state.pop("wb_trigger_autorun", False)
        or ("wb_last_sim_result" not in st.session_state)
    )

    if should_run:
        gi_code_sel = GI_DISPLAY_TO_CODE.get(gi_disp, "MEDIUM_GI")
        sim_df = simulate_what_if_trajectory(
            start_glucose_mmol=start_g,
            start_roc_mmol_min=start_roc,
            carbs_g=float(carbs_val),
            gi_class=gi_code_sel,
            novorapid_u=float(novo_val),
            activity_mets=float(mets_val),
            horizon_min=int(horizon_val),
            existing_novo_iob_u=existing_iob,
            basal_u_hr=(toujeo_r + levemir_r),
            start_time_aest=last_sync_dt or now_aest,
        )
        st.session_state["wb_last_sim_result"] = {
            "df": sim_df,
            "carbs_g": carbs_val,
            "gi_code": gi_code_sel,
            "novo_u": novo_val,
            "mets": mets_val,
            "horizon_min": horizon_val,
            "start_g": start_g,
        }

        # If user explicitly asked to also trigger the legacy DB sandbox writer, preserve that hook intact
        if run_clicked and persist_db_chk and callable(legacy_sandbox_runner):
            try:
                legacy_sandbox_runner(
                    carbs_g=float(carbs_val),
                    gi_class=gi_code_sel,
                    novo_u=float(novo_val),
                    mets=float(mets_val),
                    horizon_min=int(horizon_val),
                )
                st.toast("🧪 Wrote simulated research ticks to database stream.")
            except Exception as exc:
                st.warning(f"In-memory simulation succeeded, but optional DB stream write reported: {exc}")

    # 4. IMMEDIATE SIMULATION OUTPUT PANEL (Right Column)
    with right_out:
        with st.container(border=True):
            res_bundle = st.session_state.get("wb_last_sim_result")
            if not res_bundle or res_bundle["df"].empty:
                st.info(
                    "Adjust any scenario slider or pick a **1-Click Scenario Preset**, then click **Run What-If Simulation** to preview the projected curve."
                )
            else:
                sdf: pd.DataFrame = res_bundle["df"]
                idx_peak = int(sdf["sim_glucose_mmol"].idxmax())
                idx_nadir = int(sdf["sim_glucose_mmol"].idxmin())

                peak_g = float(sdf.loc[idx_peak, "sim_glucose_mmol"])
                peak_min = int(sdf.loc[idx_peak, "minute"])
                nadir_g = float(sdf.loc[idx_nadir, "sim_glucose_mmol"])
                end_g = float(sdf["sim_glucose_mmol"].iloc[-1])
                net_delta = end_g - float(res_bundle["start_g"])

                st.markdown(
                    f"#### Simulation Outcome Preview "
                    f"<span style='font-size:0.86rem; font-weight:500; color:#8b949e;'>"
                    f"({res_bundle['carbs_g']}g carbs · {res_bundle['novo_u']:.1f}U · {res_bundle['mets']:.1f} METs · +{res_bundle['horizon_min']}m)"
                    f"</span>",
                    unsafe_allow_html=True,
                )

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.metric(
                        "Projected Peak Glucose",
                        f"{peak_g:.1f} mmol/L",
                        delta=f"{peak_g - res_bundle['start_g']:+.1f} vs start",
                        delta_color="off",
                    )
                with mc2:
                    st.metric(
                        "Time to Peak",
                        "At start (0 min)" if peak_min == 0 else f"+{peak_min} min",
                        delta=f"Lowest point: {nadir_g:.1f} mmol/L",
                        delta_color="off",
                    )
                with mc3:
                    st.metric(
                        f"End-of-Horizon (+{res_bundle['horizon_min']}m)",
                        f"{end_g:.1f} mmol/L",
                        delta=f"{net_delta:+.1f} mmol/L net",
                        delta_color="off",
                    )

                sim_fig = _build_what_if_figure(
                    sim_df=sdf,
                    recent_history_df=recent_60m_df,
                    target_low=3.9,
                    target_high=10.0,
                )
                st.plotly_chart(sim_fig, use_container_width=True)

                # Plain-English observational takeaway (non-clinical, zero dosing advice)
                if nadir_g < 3.9:
                    st.warning(
                        f"📉 **Sandbox Observation:** In this hypothetical scenario, the simulated curve dips below the `3.9 mmol/L` target floor (reaching **{nadir_g:.1f} mmol/L**)."
                    )
                elif peak_g > 10.0:
                    in_band_end = "returns inside" if (3.9 <= end_g <= 10.0) else "remains outside"
                    st.info(
                        f"📈 **Sandbox Observation:** Projected trajectory crests at **{peak_g:.1f} mmol/L** (+{peak_min} min) and {in_band_end} the `3.9–10.0 mmol/L` band (**{end_g:.1f} mmol/L**) by +{res_bundle['horizon_min']} min."
                    )
                else:
                    st.success(
                        f"✅ **Sandbox Observation:** Across the full +{res_bundle['horizon_min']}-minute simulation, the projected trajectory stays inside `3.9–10.0 mmol/L` ({nadir_g:.1f}–{peak_g:.1f} mmol/L)."
                    )
