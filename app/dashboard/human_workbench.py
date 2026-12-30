# app/dashboard/human_workbench.py
"""
Console 4 — Human-Centred "What-If Explorer" Workspace (Stage 2 UX Redesign).
- Core philosophy: "Make the science sophisticated. Make the experience simple."
- Preserves `simulate_what_if_trajectory` deterministic PK/PD math and `LibreLinkUpBridge` / `import_libreview_csv` intact.
- Organises the user experience into:
    Section A: Explore a Scenario (4 intuitive scenario cards + plain-language controls)
    Section B: Understand the Results (trajectory chart & outcome summary — expanded further in Stage 3)
    Section C: Advanced Research (collapsible GI/METs fine-tuning, experimental insulin input, assumptions, CSV export, DB research stream)
"""
from __future__ import annotations

import inspect
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.dashboard.shared_interpretation import resolve_authoritative_meal_and_insulin_pk

AEST_TZ = ZoneInfo("Australia/Brisbane")
MODEL_VERSION = "Physion-WhatIf-PKPD-v1.0"

# Plain-language carbohydrate absorption mapping -> underlying engine GI codes
ABSORPTION_OPTIONS: Dict[str, str] = {
    "Slower absorption — oats, legumes, or mixed meals with protein/fat": "LOW_GI",
    "Moderate absorption — balanced meal (basmati rice, pasta, wholegrain bread)": "MEDIUM_GI",
    "Faster absorption — quick sugars or refined carbs (juice, white bread, glucose)": "HIGH_GI",
}
CODE_TO_ABSORPTION: Dict[str, str] = {v: k for k, v in ABSORPTION_OPTIONS.items()}

# Backwards-compatible aliases if imported elsewhere
GI_DISPLAY_TO_CODE = ABSORPTION_OPTIONS
GI_CODE_TO_DISPLAY = CODE_TO_ABSORPTION

# Plain-language activity options -> underlying engine MET values
ACTIVITY_OPTIONS: Dict[str, float] = {
    "Resting — sitting, desk work, or relaxing": 1.0,
    "Light activity — gentle movement around home or standing tasks": 2.2,
    "Walking — steady neighbourhood or post-meal walk": 3.5,
    "Moderate exercise — brisk uphill walk, cycling, or swimming": 5.5,
    "Intense exercise — running, sport, or vigorous cardio": 8.0,
}

HORIZON_LABELS: Dict[str, int] = {
    "1 hour ahead (60 min)": 60,
    "1.5 hours ahead (90 min)": 90,
    "2 hours ahead (120 min)": 120,
    "3 hours ahead (180 min)": 180,
    "4 hours ahead (240 min)": 240,
}
MIN_TO_HORIZON_LABEL: Dict[int, str] = {v: k for k, v in HORIZON_LABELS.items()}

SCENARIO_CARDS: Dict[str, Dict[str, Any]] = {
    "MEAL": {
        "icon": "🍽️",
        "title": "Eating a Meal",
        "desc": "Explore how carbohydrate amount and digestion speed may shape a post-meal glucose curve.",
        "carbs_g": 45,
        "gi_code": "MEDIUM_GI",
        "activity_label": "Resting — sitting, desk work, or relaxing",
        "horizon_min": 120,
    },
    "WALK": {
        "icon": "🚶",
        "title": "Going for a Walk",
        "desc": "See how a steady walk on its own or after eating may gently nudge your glucose trajectory.",
        "carbs_g": 30,
        "gi_code": "MEDIUM_GI",
        "activity_label": "Walking — steady neighbourhood or post-meal walk",
        "horizon_min": 120,
    },
    "EXERCISE": {
        "icon": "🏃",
        "title": "Doing Exercise",
        "desc": "Explore how moderate or intense physical activity may increase muscle glucose demand over time.",
        "carbs_g": 0,
        "gi_code": "LOW_GI",
        "activity_label": "Moderate exercise — brisk uphill walk, cycling, or swimming",
        "horizon_min": 90,
    },
    "COMPARE": {
        "icon": "⚖️",
        "title": "Comparing Meals",
        "desc": "Compare two hypothetical food or activity choices side by side from the exact same starting point.",
        "carbs_g": 50,
        "gi_code": "HIGH_GI",
        "activity_label": "Resting — sitting, desk work, or relaxing",
        "horizon_min": 180,
    },
}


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
            padding: 12px 16px;
            margin: 12px 0 18px 0;
            color: #e6edf3;
            font-size: 0.95rem;
        }
        .wb-sec-heading {
            font-size: 1.22rem;
            font-weight: 800;
            color: #f0f6fc;
            margin: 16px 0 4px 0;
            letter-spacing: -0.01em;
        }
        .wb-sec-sub {
            font-size: 0.94rem;
            color: #8b949e;
            margin-bottom: 14px;
        }
        .wb-scenario-card {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 16px 16px 12px 16px;
            min-height: 138px;
            margin-bottom: 8px;
        }
        .wb-scenario-card-active {
            background: rgba(56, 139, 253, 0.13);
            border: 2px solid #58a6ff;
            border-radius: 14px;
            padding: 15px 15px 11px 15px;
            min-height: 138px;
            margin-bottom: 8px;
        }
        .wb-sc-icon {
            font-size: 1.65rem;
            line-height: 1.1;
            margin-bottom: 8px;
        }
        .wb-sc-title {
            font-size: 1.04rem;
            font-weight: 800;
            color: #f0f6fc;
            margin-bottom: 5px;
        }
        .wb-sc-desc {
            font-size: 0.88rem;
            color: #b1bac4;
            line-height: 1.4;
        }
        .wb-exp-notice {
            background: rgba(210, 153, 34, 0.12);
            border: 1px solid rgba(210, 153, 34, 0.50);
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.88rem;
            color: #e6edf3;
            margin-bottom: 10px;
        }
        div[data-testid="stButton"] > button:focus-visible {
            outline: 2px solid #58a6ff !important;
            outline-offset: 2px !important;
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
    Deterministic physics-informed 8-node PK/PD forward trajectory simulator for the What-If Explorer.
    Retains the exact compartment time constants from `physion_inference.py`:
    - Gut carbohydrate absorption alpha-curve: tau_c in {HIGH_GI: 26m, MEDIUM_GI: 42m, LOW_GI: 65m}
    - NovoRapid aspart bolus gamma decay: tau_novo = 55.0m
    - Non-insulin exercise GLUT4 uptake proportional to (METs - 1.0)
    - Damped momentum relaxation from current Kalman rate of change.
    """
    anchor_dt = start_time_aest or datetime.now(timezone.utc).astimezone(AEST_TZ)
    tau_c = 26.0 if gi_class == "HIGH_GI" else (65.0 if gi_class == "LOW_GI" else 42.0)
    tau_novo = 55.0

    # Population reference sensitivity constants (not personalized clinical parameters)
    isf_mmol_per_u = 2.50
    carb_rise_mmol_per_g = isf_mmol_per_u / 10.0  # 0.25 mmol/L per gram

    g_sim = float(np.clip(start_glucose_mmol, 2.2, 26.0))
    g_base = g_sim
    roc_init = float(np.clip(start_roc_mmol_min, -0.22, 0.22))

    rows: List[Dict[str, Any]] = [
        {
            "minute": 0,
            "aest_dt": anchor_dt,
            "sim_glucose_mmol": round(g_sim, 2),
            "baseline_glucose_mmol": round(g_base, 2),
            "carb_rate_g_min": 0.0,
            "novo_iob_u": round(float(novorapid_u + existing_novo_iob_u), 2),
        }
    ]

    prev_novo_rem = float(novorapid_u)
    prev_existing_rem = float(existing_novo_iob_u)

    for t in range(1, int(horizon_min) + 1):
        dt_f = float(t)

        carb_appearance_g = float(carbs_g) * (dt_f / (tau_c * tau_c)) * math.exp(-dt_f / tau_c)

        curr_novo_rem = float(novorapid_u) * (1.0 + dt_f / tau_novo) * math.exp(-dt_f / tau_novo)
        novo_consumed_u = max(0.0, prev_novo_rem - curr_novo_rem)
        prev_novo_rem = curr_novo_rem

        curr_existing_rem = float(existing_novo_iob_u) * (1.0 + dt_f / tau_novo) * math.exp(-dt_f / tau_novo)
        existing_consumed_u = max(0.0, prev_existing_rem - curr_existing_rem)
        prev_existing_rem = curr_existing_rem

        excess_mets = max(0.0, float(activity_mets) - 1.0)
        activity_sens_mult = 1.0 + min(0.45, 0.07 * excess_mets)
        direct_exercise_drop = 0.011 * excess_mets * (1.0 - math.exp(-dt_f / 15.0))

        momentum_delta = roc_init * math.exp(-dt_f / 20.0)
        basal_drift = -0.0025 * (basal_u_hr - 0.48)

        dg_sim = (
            momentum_delta
            + (carb_appearance_g * carb_rise_mmol_per_g)
            - (novo_consumed_u * isf_mmol_per_u * activity_sens_mult)
            - (existing_consumed_u * isf_mmol_per_u)
            - direct_exercise_drop
            + basal_drift
        )
        g_sim = float(np.clip(g_sim + dg_sim, 2.0, 27.0))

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
    compare_df: Optional[pd.DataFrame] = None,
    primary_label: str = "Simulated scenario (hypothetical)",
    compare_label: str = "Scenario B (hypothetical)",
) -> go.Figure:
    fig = go.Figure()

    fig.add_hrect(
        y0=target_low,
        y1=target_high,
        fillcolor="rgba(46, 160, 67, 0.11)",
        line_width=0,
    )
    fig.add_hline(y=target_high, line_dash="dot", line_color="rgba(227, 179, 65, 0.65)", line_width=1.2)
    fig.add_hline(y=target_low, line_dash="dot", line_color="rgba(255, 123, 114, 0.70)", line_width=1.2)

    if recent_history_df is not None and not recent_history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=recent_history_df["aest_dt"],
                y=recent_history_df["glucose_mmol"],
                mode="lines",
                name="Actual sensor readings (last 60 min)",
                line=dict(color="#58a6ff", width=2.8),
                hovertemplate="<b>Actual sensor reading</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
            )
        )

    if not sim_df.empty:
        start_t = sim_df["aest_dt"].iloc[0]
        fig.add_vline(x=start_t, line_dash="dash", line_color="#8b949e", line_width=1.5)
        fig.add_annotation(
            x=start_t,
            y=1.0,
            yref="paper",
            text="Simulation begins here – values to the right are hypothetical predictions",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            xshift=6,
            font=dict(size=11.5, color="#c9d1d9"),
            bgcolor="rgba(22, 27, 34, 0.88)",
            bordercolor="#30363d",
            borderwidth=1,
            borderpad=4,
        )

        fig.add_trace(
            go.Scatter(
                x=sim_df["aest_dt"],
                y=sim_df["baseline_glucose_mmol"],
                mode="lines",
                name="No-new-input reference drift",
                line=dict(color="rgba(139, 148, 158, 0.65)", width=1.8, dash="dot"),
                hovertemplate="<b>Reference (no new meal/activity)</b><br>%{x|%I:%M %p}: <b>%{y:.1f} mmol/L</b><extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=sim_df["aest_dt"],
                y=sim_df["sim_glucose_mmol"],
                mode="lines",
                name=primary_label,
                line=dict(color="#d2a8ff", width=3.3, dash="dash"),
                customdata=np.stack([sim_df["minute"], sim_df["carb_rate_g_min"]], axis=-1),
                hovertemplate=(
                    f"<b>{primary_label} (+%{{customdata[0]:.0f}} min · %{{x|%I:%M %p}})</b><br>"
                    "Hypothetical glucose: <b>%{y:.1f} mmol/L</b><br>"
                    "Modelled carb absorption: %{customdata[1]:.2f} g/min<extra></extra>"
                ),
            )
        )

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

    if compare_df is not None and not compare_df.empty:
        fig.add_trace(
            go.Scatter(
                x=compare_df["aest_dt"],
                y=compare_df["sim_glucose_mmol"],
                mode="lines",
                name=compare_label,
                line=dict(color="#3fb950", width=3.1, dash="dashdot"),
                customdata=np.stack([compare_df["minute"], compare_df["carb_rate_g_min"]], axis=-1),
                hovertemplate=(
                    f"<b>{compare_label} (+%{{customdata[0]:.0f}} min · %{{x|%I:%M %p}})</b><br>"
                    "Hypothetical glucose: <b>%{y:.1f} mmol/L</b><br>"
                    "Modelled carb absorption: %{customdata[1]:.2f} g/min<extra></extra>"
                ),
            )
        )

    all_y = list(sim_df["sim_glucose_mmol"]) + list(sim_df["baseline_glucose_mmol"]) if not sim_df.empty else [7.0]
    if compare_df is not None and not compare_df.empty:
        all_y.extend(compare_df["sim_glucose_mmol"].dropna().tolist())
    if recent_history_df is not None and not recent_history_df.empty:
        all_y.extend(recent_history_df["glucose_mmol"].dropna().tolist())
    y_max = max(13.5, min(27.0, float(max(all_y)) + 2.0))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=400,
        margin=dict(l=54, r=24, t=54, b=48),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=13.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0.0, font=dict(size=12.5)),
        xaxis=dict(
            title=dict(text="Time (AEST)", font=dict(size=13.5, color="#e6edf3")),
            tickformat="%-I:%M %p",
            tickfont=dict(size=12.5, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text=f"Glucose (mmol/L) · Shaded reference: {target_low:.1f}–{target_high:.1f}", font=dict(size=13, color="#e6edf3")),
            range=[2.0, y_max],
            dtick=2.0,
            tickfont=dict(size=12.5, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        hovermode="x unified",
    )
    return fig


def _select_scenario_card(card_key: str) -> None:
    spec = SCENARIO_CARDS.get(card_key, SCENARIO_CARDS["MEAL"])
    st.session_state["wb_active_scenario"] = card_key
    st.session_state["wb_carbs_g"] = int(spec["carbs_g"])
    st.session_state["wb_gi_display"] = CODE_TO_ABSORPTION[spec["gi_code"]]
    st.session_state["wb_activity_label"] = spec["activity_label"]
    st.session_state["wb_use_custom_mets"] = False
    st.session_state["wb_custom_mets"] = float(ACTIVITY_OPTIONS[spec["activity_label"]])
    h_min = int(spec["horizon_min"])
    st.session_state["wb_horizon_label"] = MIN_TO_HORIZON_LABEL.get(h_min, "2 hours ahead (120 min)")
    st.session_state["wb_horizon_min"] = h_min
    st.session_state["wb_novo_u"] = 0.0
    if card_key == "COMPARE":
        st.session_state["wb_b_carbs_g"] = 50
        st.session_state["wb_b_gi_display"] = CODE_TO_ABSORPTION["LOW_GI"]
        st.session_state["wb_b_activity_label"] = "Walking — steady neighbourhood or post-meal walk"
    st.session_state["wb_trigger_autorun"] = True


def _apply_preset(carbs: int, gi_code: str, bolus: float, mets: float, horizon: int, preset_name: str) -> None:
    """Backwards-compatible preset helper."""
    st.session_state["wb_carbs_g"] = int(carbs)
    st.session_state["wb_gi_display"] = CODE_TO_ABSORPTION.get(gi_code, CODE_TO_ABSORPTION["MEDIUM_GI"])
    st.session_state["wb_novo_u"] = float(bolus)
    st.session_state["wb_custom_mets"] = float(mets)
    st.session_state["wb_use_custom_mets"] = True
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
    Renders Console 4 — What-If Explorer (Stage 2 UX Redesign).
    """
    _inject_workbench_css()
    local_scope = local_scope or {}
    vault_stats = vault_stats or {}

    # 1. USER-FACING HEADER
    st.markdown("## What-If Explorer")
    st.caption(
        "Explore how food, activity and everyday situations may influence your glucose patterns. "
        "Educational & research simulation only — never for insulin dosing or medical decisions."
    )

    # 2. SENSOR SYNC STRIP & DATA SOURCES DRAWER (RETAINED)
    last_sync_dt: Optional[datetime] = None
    live_sensor_g = 7.0
    has_live_sensor = False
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
            live_sensor_g = float(df_c["glucose_mmol"].iloc[-1])
            has_live_sensor = True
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

    with st.expander("🔌 Sensor Sync & Historical CSV Import (LibreLinkUp & LibreView)", expanded=False):
        st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your sensor connection health check and one-click importer for historical LibreView CSV downloads.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> For normal daily use, automatic live polling keeps your readings current without touching this panel. Open this only if your live connection stalls or if you want to upload a multi-month CSV export from LibreView.</div></div>", unsafe_allow_html=True)
        dc1, dc2 = st.columns([1.0, 1.35], gap="large")
        with dc1:
            st.markdown("#### Live Sensor Sync")
            st.caption(
                "Your background VPS poller syncs LibreLinkUp automatically every minute. "
                "Use **Poll Now** if you want an immediate manual refresh."
            )
            if st.button("🔄 Poll Now", width="stretch", key="wb_btn_poll_now"):
                try:
                    bridge = LibreLinkUpBridge_cls()
                    with SessionLocal() as db:
                        if hasattr(bridge, "poll_once"):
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
                if st.button("📥 Import Selected CSV History", width="stretch", key="wb_btn_import_csv"):
                    try:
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

    # Resolve authoritative active IOB from MetabolicEventRecord PK engine (consistent with Consoles 1 & 3)
    start_roc = float(local_scope.get("kalman_roc") or local_scope.get("roc_val") or 0.0)
    try:
        _pk_sig = inspect.signature(resolve_authoritative_meal_and_insulin_pk).parameters
        _pk_kw: Dict[str, Any] = {}
        for _k in ("SessionLocal", "session_factory", "session_maker"):
            if _k in _pk_sig:
                _pk_kw[_k] = SessionLocal
        for _k in ("tenant_id", "active_tenant"):
            if _k in _pk_sig:
                _pk_kw[_k] = active_tenant
        if "local_scope" in _pk_sig:
            _pk_kw["local_scope"] = local_scope
        if "db" in _pk_sig and not any(k in _pk_kw for k in ("SessionLocal", "session_factory", "session_maker")):
            with SessionLocal() as _pk_db:
                _pk_kw["db"] = _pk_db
                pk_snap = resolve_authoritative_meal_and_insulin_pk(**_pk_kw)
        else:
            pk_snap = resolve_authoritative_meal_and_insulin_pk(**_pk_kw)
    except Exception:
        pk_snap = {}
    existing_iob = float(pk_snap.get("novo_iob_u") or 0.0)
    toujeo_r = float(local_scope.get("toujeo_r") or 0.43)
    levemir_r = float(local_scope.get("levemir_r") or 0.03)

    # Session defaults (everyday-safe: 0.0 U experimental insulin, 45g balanced meal)
    if "wb_active_scenario" not in st.session_state:
        st.session_state["wb_active_scenario"] = "MEAL"
    if "wb_carbs_g" not in st.session_state:
        st.session_state["wb_carbs_g"] = 45
    if "wb_gi_display" not in st.session_state or st.session_state["wb_gi_display"] not in ABSORPTION_OPTIONS:
        st.session_state["wb_gi_display"] = CODE_TO_ABSORPTION["MEDIUM_GI"]
    if "wb_activity_label" not in st.session_state or st.session_state["wb_activity_label"] not in ACTIVITY_OPTIONS:
        st.session_state["wb_activity_label"] = "Resting — sitting, desk work, or relaxing"
    if "wb_horizon_label" not in st.session_state or st.session_state["wb_horizon_label"] not in HORIZON_LABELS:
        st.session_state["wb_horizon_label"] = "2 hours ahead (120 min)"
    if "wb_horizon_min" not in st.session_state:
        st.session_state["wb_horizon_min"] = 120
    if "wb_novo_u" not in st.session_state:
        st.session_state["wb_novo_u"] = 0.0
    if "wb_use_custom_start_g" not in st.session_state:
        st.session_state["wb_use_custom_start_g"] = False
    if "wb_custom_start_g" not in st.session_state:
        st.session_state["wb_custom_start_g"] = round(live_sensor_g, 1)
    if "wb_use_custom_mets" not in st.session_state:
        st.session_state["wb_use_custom_mets"] = False
    if "wb_custom_mets" not in st.session_state:
        st.session_state["wb_custom_mets"] = 1.0
    if "wb_b_carbs_g" not in st.session_state:
        st.session_state["wb_b_carbs_g"] = 45
    if "wb_b_gi_display" not in st.session_state or st.session_state["wb_b_gi_display"] not in ABSORPTION_OPTIONS:
        st.session_state["wb_b_gi_display"] = CODE_TO_ABSORPTION["LOW_GI"]
    if "wb_b_activity_label" not in st.session_state or st.session_state["wb_b_activity_label"] not in ACTIVITY_OPTIONS:
        st.session_state["wb_b_activity_label"] = "Walking — steady neighbourhood or post-meal walk"

    active_sc = st.session_state["wb_active_scenario"]
    start_g = float(st.session_state["wb_custom_start_g"]) if st.session_state["wb_use_custom_start_g"] else live_sensor_g

    st.markdown(
        f"""
        <div class="wb-sandbox-banner" role="note">
            <div>
                🛡️ <strong>Isolated What-If Sandbox:</strong> Hypothetical runs stay separate from your real FreeStyle Libre readings and logged insulin doses.
            </div>
            <div style="color:#c9d1d9; font-size:0.90rem;">
                Starting glucose: <strong>{start_g:.1f} mmol/L</strong> {"(custom starting value)" if st.session_state["wb_use_custom_start_g"] else ("(latest sensor reading)" if has_live_sensor else "(default starting value)")}
                · Logged active insulin on board: <strong>{existing_iob:.2f} U</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # =========================================================================
    # SECTION A — EXPLORE A SCENARIO
    # =========================================================================
    st.markdown('<div class="wb-sec-heading">Section A · Explore a Scenario</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> An interactive learning sandbox where you can test 'What-If' situations (like faster vs. slower carbs, meal timing, or brisk walking) without affecting your real logbook.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Pick an everyday situation card below, adjust the sliders to experiment, or switch on <strong>Compare Two Scenarios (A vs. B)</strong> to see two hypothetical choices side by side. Never use sandbox simulations to calculate real insulin doses.</div></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="wb-sec-sub">Choose an everyday situation below, then adjust the simple sliders to explore a hypothetical glucose curve.</div>',
        unsafe_allow_html=True,
    )

    sc_cols = st.columns(4, gap="medium")
    for col_obj, (sc_key, sc_meta) in zip(sc_cols, SCENARIO_CARDS.items()):
        is_sel = active_sc == sc_key
        card_cls = "wb-scenario-card-active" if is_sel else "wb-scenario-card"
        with col_obj:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="wb-sc-icon">{sc_meta['icon']}</div>
                    <div class="wb-sc-title">{sc_meta['title']}</div>
                    <div class="wb-sc-desc">{sc_meta['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            btn_lbl = f"✓ Exploring: {sc_meta['title']}" if is_sel else f"Explore {sc_meta['title']}"
            st.button(
                btn_lbl,
                key=f"wb_sc_btn_{sc_key}",
                width="stretch",
                on_click=_select_scenario_card,
                args=(sc_key,),
            )

    st.markdown("")
    with st.container(border=True):
        is_compare = active_sc == "COMPARE"
        st.markdown(
            f"#### {'Compare Two Hypothetical Scenarios (A vs. B)' if is_compare else 'Customize Your Scenario'}"
        )

        top_c1, top_c2 = st.columns([1.15, 1.0], gap="large")
        with top_c1:
            use_custom_start = st.checkbox(
                f"Test a different starting glucose (instead of current {live_sensor_g:.1f} mmol/L)",
                key="wb_use_custom_start_g",
            )
            if use_custom_start:
                start_g = float(
                    st.slider(
                        "Hypothetical starting glucose (mmol/L)",
                        min_value=3.0,
                        max_value=20.0,
                        step=0.1,
                        key="wb_custom_start_g",
                    )
                )
            else:
                start_g = live_sensor_g
        with top_c2:
            horizon_lbl = st.selectbox(
                "How far ahead to explore",
                options=list(HORIZON_LABELS.keys()),
                key="wb_horizon_label",
            )
            horizon_val = int(HORIZON_LABELS[horizon_lbl])
            st.session_state["wb_horizon_min"] = horizon_val

        st.divider()

        if not is_compare:
            ctrl_c1, ctrl_c2 = st.columns(2, gap="large")
            with ctrl_c1:
                carbs_val = st.slider(
                    "Carbohydrates in meal (grams)",
                    min_value=0,
                    max_value=200,
                    step=5,
                    key="wb_carbs_g",
                    help="Set to 0 g to explore activity or resting trends without eating.",
                )
                gi_disp = st.selectbox(
                    "How quickly the meal may affect glucose",
                    options=list(ABSORPTION_OPTIONS.keys()),
                    key="wb_gi_display",
                    help="Meals with fibre, protein, or fat usually absorb more slowly than sugary drinks or refined starches.",
                )
            with ctrl_c2:
                act_lbl = st.selectbox(
                    "Activity level",
                    options=list(ACTIVITY_OPTIONS.keys()),
                    key="wb_activity_label",
                    help="Physical activity increases muscle glucose uptake in the simulation model.",
                )
                mets_val = (
                    float(st.session_state["wb_custom_mets"])
                    if st.session_state.get("wb_use_custom_mets")
                    else float(ACTIVITY_OPTIONS[act_lbl])
                )
                st.caption(
                    "Everyday controls assume **no extra unlogged insulin** (`0.0 U` experimental input) unless explicitly set in **Section C · Advanced Research** below."
                )
        else:
            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                st.markdown("**🟣 Scenario A**")
                carbs_val = st.slider(
                    "Scenario A — Carbohydrates in meal (grams)",
                    min_value=0,
                    max_value=200,
                    step=5,
                    key="wb_carbs_g",
                )
                gi_disp = st.selectbox(
                    "Scenario A — How quickly the meal may affect glucose",
                    options=list(ABSORPTION_OPTIONS.keys()),
                    key="wb_gi_display",
                )
                act_lbl = st.selectbox(
                    "Scenario A — Activity level",
                    options=list(ACTIVITY_OPTIONS.keys()),
                    key="wb_activity_label",
                )
                mets_val = float(ACTIVITY_OPTIONS[act_lbl])
            with col_b:
                st.markdown("**🟢 Scenario B (same starting glucose)**")
                b_carbs_val = st.slider(
                    "Scenario B — Carbohydrates in meal (grams)",
                    min_value=0,
                    max_value=200,
                    step=5,
                    key="wb_b_carbs_g",
                )
                b_gi_disp = st.selectbox(
                    "Scenario B — How quickly the meal may affect glucose",
                    options=list(ABSORPTION_OPTIONS.keys()),
                    key="wb_b_gi_display",
                )
                b_act_lbl = st.selectbox(
                    "Scenario B — Activity level",
                    options=list(ACTIVITY_OPTIONS.keys()),
                    key="wb_b_activity_label",
                )

        # =====================================================================
        # SECTION C — ADVANCED RESEARCH (Collapsible inside control surface)
        # =====================================================================
        with st.expander("🔬 Section C · Advanced Research (Experimental Model Inputs, Parameters & Data Stream)", expanded=False):
            st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Advanced physiological parameters (like absorption time constants and sensitivity assumptions) used by the simulator under the hood.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Leave these on their defaults for everyday educational exploring; open only if you want to inspect or tweak underlying mathematical assumptions for research.</div></div>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class="wb-exp-notice">
                    <strong>⚠️ Experimental Research Parameters Only:</strong>
                    Inputs in this section are mathematical test parameters for the compartment equations.
                    They are <strong>not</strong> insulin dosing recommendations, bolus calculations, or clinical instructions,
                    and they never modify your logged insulin history.
                </div>
                """,
                unsafe_allow_html=True,
            )
            adv_c1, adv_c2 = st.columns(2, gap="large")
            with adv_c1:
                novo_val = st.number_input(
                    "Experimental model insulin input — Hypothetical NovoRapid (U)",
                    min_value=0.0,
                    max_value=35.0,
                    step=0.5,
                    key="wb_novo_u",
                    help="Experimental PK model parameter only (tau = 55 min). Never interpret as a recommended insulin dose.",
                )
                use_custom_mets = st.checkbox(
                    "Override activity level with exact MET value",
                    key="wb_use_custom_mets",
                )
                if use_custom_mets:
                    mets_val = float(
                        st.slider(
                            "Exact Metabolic Equivalent (METs)",
                            min_value=1.0,
                            max_value=12.0,
                            step=0.5,
                            key="wb_custom_mets",
                        )
                    )
            with adv_c2:
                st.markdown("**Model Version & Fixed Assumptions**")
                st.caption(
                    f"- **Engine:** `{MODEL_VERSION}` (deterministic 1-min ODE integrator; *not clinically validated*)\n"
                    "- **Gut absorption time constants (tau_c):** Faster `26 min` · Moderate `42 min` · Slower `65 min`\n"
                    "- **Insulin decay (tau_novo):** `55 min` gamma survival curve · Population ISF placeholder `2.5 mmol/L/U` · Carb rise `0.25 mmol/L/g`\n"
                    "- **Not modelled:** Personal ISF/ICR variation, fat/protein gastric delay, stress/illness, dawn cortisol surge, injection-site variability."
                )
                persist_db_chk = st.checkbox(
                    "Also write simulated ticks to database research stream (default: disabled)",
                    value=False,
                    key="wb_persist_sim_db",
                    help="Keep unchecked for normal exploration. When enabled, rows are tagged SIMULATED so they never mix with real CGM readings.",
                )
                if persist_db_chk:
                    st.warning(
                        "Research stream write enabled: pressing **Explore Scenario** will write `SIMULATED`-tagged ticks to the research stream without overwriting real CGM or insulin records."
                    )

        act_b1, act_b2 = st.columns([1.8, 1.0], gap="medium")
        with act_b1:
            run_clicked = st.button(
                "▶️ Explore Scenario",
                type="primary",
                width="stretch",
                key="wb_btn_run_sim",
            )
        with act_b2:
            def _reset_sandbox() -> None:
                _select_scenario_card("MEAL")
                st.session_state["wb_use_custom_start_g"] = False
                st.session_state["wb_persist_sim_db"] = False
                st.session_state.pop("wb_last_sim_result", None)

            st.button(
                "↺ Reset to Default Scenario",
                width="stretch",
                on_click=_reset_sandbox,
                key="wb_btn_reset_sim",
            )

    # Execute deterministic simulation
    should_run = (
        run_clicked
        or st.session_state.pop("wb_trigger_autorun", False)
        or ("wb_last_sim_result" not in st.session_state)
    )

    if should_run:
        gi_code_sel = ABSORPTION_OPTIONS.get(gi_disp, "MEDIUM_GI")
        anchor_ts = last_sync_dt or now_aest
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
            start_time_aest=anchor_ts,
        )

        comp_df = None
        comp_meta = None
        if is_compare:
            b_gi_code = ABSORPTION_OPTIONS.get(st.session_state["wb_b_gi_display"], "LOW_GI")
            b_mets = float(ACTIVITY_OPTIONS.get(st.session_state["wb_b_activity_label"], 3.5))
            b_carbs = float(st.session_state["wb_b_carbs_g"])
            comp_df = simulate_what_if_trajectory(
                start_glucose_mmol=start_g,
                start_roc_mmol_min=start_roc,
                carbs_g=b_carbs,
                gi_class=b_gi_code,
                novorapid_u=float(novo_val),
                activity_mets=b_mets,
                horizon_min=int(horizon_val),
                existing_novo_iob_u=existing_iob,
                basal_u_hr=(toujeo_r + levemir_r),
                start_time_aest=anchor_ts,
            )
            comp_meta = {
                "carbs_g": b_carbs,
                "gi_code": b_gi_code,
                "mets": b_mets,
                "activity_label": st.session_state["wb_b_activity_label"],
            }

        st.session_state["wb_last_sim_result"] = {
            "df": sim_df,
            "compare_df": comp_df,
            "compare_meta": comp_meta,
            "is_compare": is_compare,
            "carbs_g": carbs_val,
            "gi_code": gi_code_sel,
            "novo_u": novo_val,
            "mets": mets_val,
            "horizon_min": horizon_val,
            "start_g": start_g,
            "existing_iob": existing_iob,
            "model_version": MODEL_VERSION,
        }

        if run_clicked and persist_db_chk and callable(legacy_sandbox_runner):
            try:
                legacy_sandbox_runner(
                    carbs_g=float(carbs_val),
                    gi_class=gi_code_sel,
                    novo_u=float(novo_val),
                    mets=float(mets_val),
                    horizon_min=int(horizon_val),
                )
                st.toast("🧪 Wrote SIMULATED research ticks to database stream.")
            except Exception as exc:
                st.warning(f"In-memory simulation succeeded, but optional DB research stream write reported: {exc}")

    # =========================================================================
    # SECTION B — UNDERSTAND THE RESULTS (Foundation; expanded in Stage 3)
    # =========================================================================
    st.markdown('<div class="wb-sec-heading">Section B · Understand the Results</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Summary milestones from your hypothetical simulation — highlighting starting glucose, peak height, lowest dip, and where the simulated curve finishes.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Check whether the simulated peak climbs above 10.0 mmol/L or dips below 3.9 mmol/L on the summary cards before scrolling down to inspect the full curve.</div></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="wb-sec-sub">Your simulated glucose response — hypothetical model output, not real-time sensor readings.</div>',
        unsafe_allow_html=True,
    )

    res_bundle = st.session_state.get("wb_last_sim_result")
    if res_bundle and not res_bundle["df"].empty:
        sdf: pd.DataFrame = res_bundle["df"]
        cdf: Optional[pd.DataFrame] = res_bundle.get("compare_df")
        idx_peak = int(sdf["sim_glucose_mmol"].idxmax())
        peak_g = float(sdf.loc[idx_peak, "sim_glucose_mmol"])
        peak_min = int(sdf.loc[idx_peak, "minute"])
        end_g = float(sdf["sim_glucose_mmol"].iloc[-1])
        s_g = float(res_bundle["start_g"])
        net_delta = end_g - s_g

        with st.container(border=True):
            st.markdown("#### Your simulated glucose response")
            m1, m2, m3 = st.columns(3, gap="medium")
            with m1:
                st.metric(
                    "Starting glucose",
                    f"{s_g:.1f} mmol/L",
                    delta=f"Active logged IOB: {res_bundle.get('existing_iob', 0.0):.2f} U",
                    delta_color="off",
                    border=True,
                )
            with m2:
                st.metric(
                    "Projected peak glucose",
                    f"{peak_g:.1f} mmol/L",
                    delta=("At start (0 min)" if peak_min == 0 else f"Time to peak: +{peak_min} min ({peak_g - s_g:+.1f} mmol/L)"),
                    delta_color="off",
                    border=True,
                )
            with m3:
                st.metric(
                    f"End of simulation (+{res_bundle['horizon_min']} min)",
                    f"{end_g:.1f} mmol/L",
                    delta=f"{net_delta:+.1f} mmol/L vs. starting glucose",
                    delta_color="off",
                    border=True,
                )

            recent_hist = None if st.session_state.get("wb_use_custom_start_g") else recent_60m_df
            sim_fig = _build_what_if_figure(
                sim_df=sdf,
                recent_history_df=recent_hist,
                target_low=3.9,
                target_high=10.0,
                compare_df=cdf if res_bundle.get("is_compare") else None,
                primary_label="Scenario A (hypothetical)" if res_bundle.get("is_compare") else "Simulated trajectory (hypothetical)",
                compare_label="Scenario B (hypothetical)",
            )
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> An educational 'What-If' sandbox showing how different hypothetical carb amounts, digestion speeds, or timing scenarios could bend a simulated glucose curve.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> The curve to the left of <strong>Now (0 min)</strong> is your starting context; the curve(s) to the right compare hypothetical paths against the <strong>green 3.9–10.0 mmol/L target band</strong>. Use this strictly to explore timing concepts — never to calculate real insulin doses.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(sim_fig, width="stretch")

            csv_bytes = sdf.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Simulated Trajectory CSV (Research Data)",
                data=csv_bytes,
                file_name=f"physion_what_if_{now_aest.strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                key="wb_dl_sim_csv",
            )
