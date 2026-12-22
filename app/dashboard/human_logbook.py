# app/dashboard/human_logbook.py
"""
Console 5 — Human-Centred "Logbook & Telemetry Export" Hub.
- Transforms raw database tables into an AEST-first, scannable logbook with progressive disclosure.
- Pairs +/-60s co-logged MEAL + INSULIN_LOG rows in the display layer (leaving database rows untouched).
- Preserves 100% of full-precision technical/audit columns in the Dual-Unit CGM and Event CSV exports.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

AEST_TZ = ZoneInfo("Australia/Brisbane")

TREND_PRETTY_MAP = {
    "RISING_RAPID": "⇈ Rising quickly",
    "RISING": "↑ Rising",
    "RISING_SLIGHT": "↗ Rising slowly",
    "RISING_SLOW": "↗ Rising slowly",
    "STABLE": "→ Stable",
    "FLAT": "→ Stable",
    "FALLING_SLIGHT": "↘ Falling slowly",
    "FALLING_SLOW": "↘ Falling slowly",
    "FALLING": "↓ Falling",
    "FALLING_RAPID": "⇊ Falling quickly",
}

GI_PRETTY_MAP = {
    "HIGH_GI": "High GI",
    "MEDIUM_GI": "Medium GI",
    "LOW_GI": "Low GI",
}

ORIGIN_PRETTY_MAP = {
    "PHYSICAL": "🟢 Real Sensor",
    "HISTORICAL_IMPORT": "📥 LibreView Import",
    "SIMULATED": "🧪 Simulated",
}


def _to_aest_series(s: pd.Series, assume_utc_if_naive: bool = True) -> pd.Series:
    """Safely parses a timestamp series into timezone-aware Australia/Brisbane timestamps."""
    if assume_utc_if_naive:
        parsed = pd.to_datetime(s, utc=True, errors="coerce")
        return parsed.dt.tz_convert(AEST_TZ)
    parsed = pd.to_datetime(s, errors="coerce")
    if getattr(parsed.dt, "tz", None) is None:
        return parsed.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward")
    return parsed.dt.tz_convert(AEST_TZ)


def _fmt_aest_short(dt_val: Any) -> str:
    if dt_val is None or pd.isna(dt_val):
        return "—"
    try:
        return pd.Timestamp(dt_val).tz_convert(AEST_TZ).strftime("%d %b, %H:%M")
    except Exception:
        return str(dt_val)


def _fmt_num_or_dash(val: Any, fmt: str) -> str:
    if val is None or pd.isna(val):
        return "—"
    try:
        fv = float(val)
        if not np.isfinite(fv):
            return "—"
        return format(fv, fmt)
    except (TypeError, ValueError):
        return "—"


def _clean_str_or_dash(val: Any, mapping: Optional[Dict[str, str]] = None) -> str:
    if val is None or pd.isna(val):
        return "—"
    s = str(val).strip()
    if not s or s.lower() in {"none", "nan", "null", "nat"}:
        return "—"
    if mapping:
        return mapping.get(s.upper(), s)
    return s


def prepare_cgm_export_and_display(
    cgm_df: Optional[pd.DataFrame],
    start_aest: Optional[datetime],
    end_aest: Optional[datetime],
    include_simulated: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Filters `cgm_df` by AEST window and data source, returning:
      1. `export_df`: Full-precision dual-unit technical CSV DataFrame (preserving all original columns + AEST).
      2. `display_df`: Clean AEST-first human-formatted DataFrame sorted newest-first.
      3. `metrics`: Summary counts & data-quality percentage.
    """
    if cgm_df is None or cgm_df.empty:
        return pd.DataFrame(), pd.DataFrame(), {"total_readings": 0, "valid_pct": 0.0}

    df = cgm_df.copy()

    # Resolve canonical AEST & UTC timestamps without mutating original schema destructively
    if "timestamp" in df.columns:
        utc_s = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        aest_s = utc_s.dt.tz_convert(AEST_TZ)
    elif "local_aest" in df.columns:
        aest_s = _to_aest_series(df["local_aest"], assume_utc_if_naive=False)
        utc_s = aest_s.dt.tz_convert(timezone.utc)
    else:
        return pd.DataFrame(), pd.DataFrame(), {"total_readings": 0, "valid_pct": 0.0}

    df["_aest_dt"] = aest_s
    df["_utc_dt"] = utc_s
    df = df.dropna(subset=["_aest_dt"]).copy()

    # Source filter (Real Only vs Include Simulated)
    if not include_simulated and "data_origin" in df.columns:
        origin_up = df["data_origin"].fillna("PHYSICAL").astype(str).str.upper()
        df = df[~origin_up.isin({"SIMULATED", "SYNTHETIC", "DEMO"})].copy()

    # Date window filter
    if start_aest is not None:
        df = df[df["_aest_dt"] >= start_aest].copy()
    if end_aest is not None:
        df = df[df["_aest_dt"] <= end_aest].copy()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), {"total_readings": 0, "valid_pct": 0.0}

    # Sort newest first for scannable logbook inspection
    df = df.sort_values("_aest_dt", ascending=False).reset_index(drop=True)

    # Ensure dual-unit columns exist accurately on export_df (1 mmol/L = 18.0182 mg/dL)
    g_mmol = pd.to_numeric(df.get("glucose_mmol"), errors="coerce")
    if "glucose_mgdl" in df.columns:
        g_mgdl = pd.to_numeric(df["glucose_mgdl"], errors="coerce").fillna((g_mmol * 18.0182).round())
    else:
        g_mgdl = (g_mmol * 18.0182).round()
        df["glucose_mgdl"] = g_mgdl

    if "local_aest" not in df.columns:
        df["local_aest"] = df["_aest_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Compute valid percentage
    total_n = len(df)
    if "quality_flag" in df.columns:
        q_up = df["quality_flag"].fillna("").astype(str).str.upper()
        valid_mask = q_up.isin({"VALID", "OK", "GOOD", "PASS"}) & g_mmol.notna()
    else:
        valid_mask = g_mmol.notna()
    valid_pct = float(valid_mask.mean() * 100.0) if total_n > 0 else 0.0

    # 1. Full-precision technical export DataFrame (place local_aest alongside preserved original columns)
    drop_internal = ["_aest_dt", "_utc_dt"]
    orig_cols = [c for c in df.columns if c not in drop_internal]
    ordered_export_cols = ["local_aest"] + [c for c in orig_cols if c != "local_aest"]
    export_df = df[ordered_export_cols].copy()

    # 2. Clean Human-Formatted Display DataFrame
    kal_col = next(
        (c for c in ("kalman_glucose_mmol", "kalman_mmol", "kalman_filtered") if c in df.columns),
        None,
    )
    roc_col = next(
        (c for c in ("rate_of_change_mmol_min", "kalman_roc") if c in df.columns),
        None,
    )
    wear_day_col = "wear_day" if "wear_day" in df.columns else None
    wear_hr_col = next(
        (c for c in ("elapsed_wear_hours", "sensor_wear_hours") if c in df.columns),
        None,
    )

    disp = pd.DataFrame()
    disp["Time (AEST)"] = df["_aest_dt"].map(_fmt_aest_short)
    disp["Glucose (mmol/L)"] = g_mmol.round(1)
    disp["Glucose (mg/dL)"] = g_mgdl.round(0).astype("Int64")
    disp["Trend"] = (
        df["trend_arrow"].map(lambda x: _clean_str_or_dash(x, TREND_PRETTY_MAP))
        if "trend_arrow" in df.columns
        else "—"
    )
    disp["Kalman (mmol/L)"] = (
        df[kal_col].map(lambda x: _fmt_num_or_dash(x, ".1f")) if kal_col else "—"
    )
    disp["Source"] = (
        df["data_origin"].map(lambda x: _clean_str_or_dash(x, ORIGIN_PRETTY_MAP))
        if "data_origin" in df.columns
        else "🟢 Real Sensor"
    )
    disp["Quality"] = (
        df["quality_flag"].map(lambda x: "✓ Valid" if str(x).upper() == "VALID" else _clean_str_or_dash(x))
        if "quality_flag" in df.columns
        else "✓ Valid"
    )

    # Technical / Audit progressive-disclosure columns
    disp["Rate of Change"] = (
        df[roc_col].map(lambda x: f"{float(x):+.3f} /min" if (x is not None and pd.notna(x)) else "—")
        if roc_col
        else "—"
    )
    disp["UTC Timestamp"] = df["_utc_dt"].dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    disp["Sensor Serial"] = (
        df["sensor_serial"].map(_clean_str_or_dash) if "sensor_serial" in df.columns else "—"
    )
    if wear_day_col:
        disp["Wear Day"] = df[wear_day_col].map(lambda x: _fmt_num_or_dash(x, ".0f"))
    elif wear_hr_col:
        disp["Wear Day"] = pd.to_numeric(df[wear_hr_col], errors="coerce").div(24.0).add(1.0).map(
            lambda x: _fmt_num_or_dash(np.floor(x) if pd.notna(x) else None, ".0f")
        )
    else:
        disp["Wear Day"] = "—"

    disp["Elapsed Wear (h)"] = (
        df[wear_hr_col].map(lambda x: _fmt_num_or_dash(x, ".1f")) if wear_hr_col else "—"
    )
    disp["Record Stream"] = (
        df["record_source"].map(_clean_str_or_dash) if "record_source" in df.columns else "—"
    )
    disp["Robust Z-Score"] = (
        df["robust_z"].map(lambda x: _fmt_num_or_dash(x, "+.2f")) if "robust_z" in df.columns else "—"
    )
    disp["Simulation State"] = (
        df["simulation_state"].map(_clean_str_or_dash) if "simulation_state" in df.columns else "—"
    )

    return export_df, disp, {"total_readings": total_n, "valid_pct": valid_pct}


def _fetch_raw_events_df(
    SessionLocal: Optional[Callable],
    fallback_events_df: Optional[pd.DataFrame] = None,
    active_tenant: Optional[str] = None,
) -> pd.DataFrame:
    """Loads MetabolicEventRecord rows cleanly from DB (or uses an already-loaded fallback DataFrame)."""
    if fallback_events_df is not None and isinstance(fallback_events_df, pd.DataFrame) and not fallback_events_df.empty:
        return fallback_events_df.copy()

    if SessionLocal is None:
        return pd.DataFrame()

    try:
        from app.models.orm import MetabolicEventRecord

        with SessionLocal() as db:
            q = db.query(MetabolicEventRecord)
            if active_tenant and hasattr(MetabolicEventRecord, "tenant_id"):
                q = q.filter(MetabolicEventRecord.tenant_id == active_tenant)
            rows = q.order_by(MetabolicEventRecord.timestamp.desc()).all()

        records = []
        for r in rows:
            records.append(
                {
                    "id": getattr(r, "id", None),
                    "event_uid": getattr(r, "event_uid", None),
                    "timestamp_utc": getattr(r, "timestamp", None),
                    "event_type": getattr(r, "event_type", None),
                    "insulin_brand": getattr(r, "insulin_brand", None),
                    "insulin_kind": getattr(r, "insulin_kind", None),
                    "insulin_units": getattr(r, "insulin_units", None),
                    "carbs_g": getattr(r, "carbs_g", None),
                    "gi_class": getattr(r, "glycemic_index_class", getattr(r, "gi_class", None)),
                    "notes": getattr(r, "notes", getattr(r, "note", None)),
                }
            )
        return pd.DataFrame(records)
    except Exception:
        return pd.DataFrame()


def pair_and_format_metabolic_events(
    raw_events_df: pd.DataFrame,
    start_aest: Optional[datetime],
    end_aest: Optional[datetime],
    event_category_filter: str = "All",
    merge_co_logged: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Filters MetabolicEventRecord rows by AEST date range, builds:
      1. `export_events_df`: Unmerged full-precision CSV DataFrame with `local_aest` + all raw columns intact.
      2. `display_events_df`: Unified scannable logbook pairing MEAL + INSULIN_LOG within +/-60 seconds
         (and pairing simultaneous Toujeo + Levemir basal confirmations cleanly if desired, or formatting cleanly).
      3. `paired_count`: Count of unified meal/bolus/basal log entries in the window.
    """
    if raw_events_df is None or raw_events_df.empty:
        return pd.DataFrame(), pd.DataFrame(), 0

    df = raw_events_df.copy()
    ts_col = next((c for c in ("timestamp_utc", "timestamp", "created_at") if c in df.columns), None)
    if ts_col is None:
        return pd.DataFrame(), pd.DataFrame(), 0

    utc_s = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    aest_s = utc_s.dt.tz_convert(AEST_TZ)
    df["_utc_dt"] = utc_s
    df["_aest_dt"] = aest_s
    df = df.dropna(subset=["_aest_dt"]).copy()

    if start_aest is not None:
        df = df[df["_aest_dt"] >= start_aest].copy()
    if end_aest is not None:
        df = df[df["_aest_dt"] <= end_aest].copy()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), 0

    # Normalize column names for predictable export + pairing
    if "gi_class" not in df.columns and "glycemic_index_class" in df.columns:
        df["gi_class"] = df["glycemic_index_class"]
    if "timestamp_utc" not in df.columns:
        df["timestamp_utc"] = df["_utc_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        df["timestamp_utc"] = df["_utc_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    df["local_aest"] = df["_aest_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.sort_values("_utc_dt", ascending=False).reset_index(drop=True)

    # 1. Full unmerged export CSV (AEST first, all raw columns retained)
    export_cols = ["local_aest", "timestamp_utc"] + [
        c for c in df.columns if c not in {"local_aest", "timestamp_utc", "_utc_dt", "_aest_dt"}
    ]
    export_events_df = df[export_cols].copy()

    # Classify each raw row as MEAL, BOLUS, or BASAL
    def _row_kind(row: pd.Series) -> str:
        et = str(row.get("event_type") or "").upper()
        brand = str(row.get("insulin_brand") or "").upper()
        ikind = str(row.get("insulin_kind") or "").upper()
        carbs = pd.to_numeric(row.get("carbs_g"), errors="coerce")
        if et == "MEAL" or (pd.notna(carbs) and float(carbs) > 0 and not brand):
            return "MEAL"
        if ikind == "BASAL" or brand in {"TOUJEO", "LEVEMIR", "LANTUS", "TRESIBA"}:
            return "BASAL"
        return "BOLUS"

    df["_kind"] = df.apply(_row_kind, axis=1)

    # 2. Pair co-logged MEAL + BOLUS rows within +/- 60 seconds (chronological greedy nearest-match)
    df_asc = df.sort_values("_utc_dt", ascending=True).reset_index(drop=True)
    used_indices = set()
    unified_rows: List[Dict[str, Any]] = []

    for i, r_i in df_asc.iterrows():
        if i in used_indices:
            continue

        k_i = r_i["_kind"]
        t_i = r_i["_utc_dt"]

        paired_partner = None
        if merge_co_logged and k_i in {"MEAL", "BOLUS"}:
            target_partner_kind = "BOLUS" if k_i == "MEAL" else "MEAL"
            best_j = None
            best_dt = 61.0
            for j in range(i + 1, len(df_asc)):
                if j in used_indices:
                    continue
                r_j = df_asc.loc[j]
                dt_sec = abs((r_j["_utc_dt"] - t_i).total_seconds())
                if dt_sec > 60.0:
                    break
                if r_j["_kind"] == target_partner_kind and dt_sec < best_dt:
                    # Only pair if neither side already carries both meal AND insulin on the same row
                    i_has_both = (pd.notna(r_i.get("carbs_g")) and float(r_i.get("carbs_g") or 0) > 0) and (
                        pd.notna(r_i.get("insulin_units")) and float(r_i.get("insulin_units") or 0) > 0
                    )
                    if not i_has_both:
                        best_j = j
                        best_dt = dt_sec
            if best_j is not None:
                paired_partner = df_asc.loc[best_j]
                used_indices.add(best_j)

        used_indices.add(i)

        if paired_partner is not None:
            meal_r = r_i if k_i == "MEAL" else paired_partner
            bolus_r = paired_partner if k_i == "MEAL" else r_i
            anchor_aest = max(meal_r["_aest_dt"], bolus_r["_aest_dt"])
            anchor_utc = max(meal_r["_utc_dt"], bolus_r["_utc_dt"])

            brand_str = _clean_str_or_dash(bolus_r.get("insulin_brand")).title()
            u_val = float(bolus_r.get("insulin_units") or 0.0)
            u_fmt = f"{u_val:.0f} U" if abs(u_val - round(u_val)) < 1e-6 else f"{u_val:.1f} U"
            ins_disp = f"{brand_str} {u_fmt}" if brand_str != "—" else u_fmt

            c_val = float(meal_r.get("carbs_g") or 0.0)
            carbs_disp = f"{int(round(c_val))} g" if c_val > 0 else "—"
            gi_disp = _clean_str_or_dash(meal_r.get("gi_class"), GI_PRETTY_MAP)

            # Deduplicate redundant auto-generated cross-notes ("NovoRapid bolus (40.0g carbs)" + "Logged with 6.0U NovoRapid")
            n_m = _clean_str_or_dash(meal_r.get("notes"))
            n_b = _clean_str_or_dash(bolus_r.get("notes"))
            is_auto_m = n_m.startswith("Logged with ") and "NovoRapid" in n_m
            is_auto_b = n_b.startswith("NovoRapid bolus (") and "carbs)" in n_b
            if is_auto_m and is_auto_b:
                ratio_txt = f" (1 U : {c_val / u_val:.1f} g)" if (u_val > 0 and c_val > 0) else ""
                note_disp = f"Paired meal & bolus{ratio_txt}"
            else:
                distinct_notes = [n for n in (n_m, n_b) if n != "—" and not is_auto_m and not is_auto_b]
                note_disp = " · ".join(dict.fromkeys(distinct_notes)) if distinct_notes else (n_b if n_b != "—" else n_m)

            unified_rows.append(
                {
                    "_sort_ts": anchor_utc,
                    "_cat_tags": {"All", "Meals", "Bolus"},
                    "Time (AEST)": _fmt_aest_short(anchor_aest),
                    "Event": "🍽️💉 Meal + Bolus",
                    "Insulin (Brand & Units)": ins_disp,
                    "Carbs (g)": carbs_disp,
                    "GI Class": gi_disp,
                    "Notes": note_disp,
                    "UTC Timestamp": anchor_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
            )
        else:
            anchor_aest = r_i["_aest_dt"]
            anchor_utc = r_i["_utc_dt"]
            brand_raw = _clean_str_or_dash(r_i.get("insulin_brand"))
            brand_pretty = "NovoRapid" if brand_raw.upper() == "NOVORAPID" else (brand_raw.title() if brand_raw != "—" else "—")
            u_num = pd.to_numeric(r_i.get("insulin_units"), errors="coerce")
            if pd.notna(u_num) and float(u_num) > 0:
                uv = float(u_num)
                u_fmt = f"{uv:.0f} U" if abs(uv - round(uv)) < 1e-6 else f"{uv:.1f} U"
                ins_disp = f"{brand_pretty} {u_fmt}" if brand_pretty != "—" else u_fmt
            else:
                ins_disp = "—"

            c_num = pd.to_numeric(r_i.get("carbs_g"), errors="coerce")
            carbs_disp = f"{int(round(float(c_num)))} g" if (pd.notna(c_num) and float(c_num) > 0) else "—"
            gi_disp = _clean_str_or_dash(r_i.get("gi_class"), GI_PRETTY_MAP) if carbs_disp != "—" else "—"
            note_disp = _clean_str_or_dash(r_i.get("notes"))

            if k_i == "MEAL":
                ev_label = "🍽️ Meal"
                tags = {"All", "Meals"}
            elif k_i == "BASAL":
                ev_label = "🛡️ Basal Insulin"
                tags = {"All", "Basal"}
            else:
                ev_label = "💉 Rapid Bolus"
                tags = {"All", "Bolus"}

            unified_rows.append(
                {
                    "_sort_ts": anchor_utc,
                    "_cat_tags": tags,
                    "Time (AEST)": _fmt_aest_short(anchor_aest),
                    "Event": ev_label,
                    "Insulin (Brand & Units)": ins_disp,
                    "Carbs (g)": carbs_disp,
                    "GI Class": gi_disp,
                    "Notes": note_disp,
                    "UTC Timestamp": anchor_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
            )

    total_paired_in_window = len(unified_rows)

    # Filter by quick category pill (All | Meals | Bolus | Basal)
    filtered_rows = [r for r in unified_rows if event_category_filter in r["_cat_tags"]]
    filtered_rows.sort(key=lambda r: r["_sort_ts"], reverse=True)

    if not filtered_rows:
        return export_events_df, pd.DataFrame(), total_paired_in_window

    disp_ev_df = pd.DataFrame(filtered_rows).drop(columns=["_sort_ts", "_cat_tags"])
    return export_events_df, disp_ev_df, total_paired_in_window


def render_human_centred_logbook_console5(
    cgm_df: Optional[pd.DataFrame],
    SessionLocal: Optional[Callable] = None,
    events_df: Optional[pd.DataFrame] = None,
    active_tenant: Optional[str] = None,
    local_scope: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Renders Console 5 ("Logbook & Telemetry Export").
    """
    local_scope = local_scope or {}

    st.markdown(
        """
        <style>
        .lb-export-bar {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 12px 16px;
            margin: 8px 0 14px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. HEADER & TOP HORIZONTAL FILTER BAR
    st.markdown("## Logbook & Telemetry Export")
    st.caption(
        "Scannable Brisbane AEST meal, insulin, and sensor history with full-precision dual-unit CSV exports for personal records or clinical review."
    )

    now_aest = datetime.now(timezone.utc).astimezone(AEST_TZ)

    f_col1, f_col2, f_col3 = st.columns([1.4, 1.2, 1.4], gap="medium")
    with f_col1:
        range_preset = st.selectbox(
            "Date Range",
            options=["Last 24 Hours", "Last 7 Days", "Last 30 Days", "All History", "Custom Range"],
            index=1,
            key="lb_c5_date_preset",
        )
    with f_col2:
        src_choice = st.radio(
            "Data Source",
            options=["Real Only", "Include Simulated"],
            index=0,
            horizontal=True,
            key="lb_c5_source_filter",
        )

    start_aest: Optional[datetime] = None
    end_aest: Optional[datetime] = now_aest + timedelta(minutes=10)

    if range_preset == "Last 24 Hours":
        start_aest = now_aest - timedelta(hours=24)
    elif range_preset == "Last 7 Days":
        start_aest = now_aest - timedelta(days=7)
    elif range_preset == "Last 30 Days":
        start_aest = now_aest - timedelta(days=30)
    elif range_preset == "All History":
        start_aest = None
        end_aest = None
    elif range_preset == "Custom Range":
        with f_col3:
            default_start = (now_aest - timedelta(days=7)).date()
            picked_dates = st.date_input(
                "Custom AEST Dates",
                value=(default_start, now_aest.date()),
                key="lb_c5_custom_dates",
            )
            if isinstance(picked_dates, (list, tuple)) and len(picked_dates) == 2:
                d0, d1 = picked_dates[0], picked_dates[1]
                start_aest = datetime.combine(d0, time.min, tzinfo=AEST_TZ)
                end_aest = datetime.combine(d1, time.max, tzinfo=AEST_TZ)
            elif isinstance(picked_dates, date):
                start_aest = datetime.combine(picked_dates, time.min, tzinfo=AEST_TZ)
                end_aest = datetime.combine(picked_dates, time.max, tzinfo=AEST_TZ)

    if range_preset != "Custom Range":
        with f_col3:
            win_txt = (
                "Full stored archive"
                if start_aest is None
                else f"{start_aest.strftime('%d %b %H:%M')} → {now_aest.strftime('%d %b %H:%M')} AEST"
            )
            st.caption("Active AEST Window")
            st.markdown(f"**{win_txt}**")

    include_sim = (src_choice == "Include Simulated")

    # Prepare filtered CGM & Events datasets
    cgm_export_df, cgm_disp_df, cgm_metrics = prepare_cgm_export_and_display(
        cgm_df=cgm_df,
        start_aest=start_aest,
        end_aest=end_aest,
        include_simulated=include_sim,
    )

    raw_ev_df = _fetch_raw_events_df(
        SessionLocal=SessionLocal,
        fallback_events_df=events_df,
        active_tenant=active_tenant,
    )
    ev_export_all, _, total_paired_logs = pair_and_format_metabolic_events(
        raw_events_df=raw_ev_df,
        start_aest=start_aest,
        end_aest=end_aest,
        event_category_filter="All",
        merge_co_logged=True,
    )

    # 3-METRIC SUMMARY STRIP
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric(
            "Total CGM Readings",
            f"{cgm_metrics['total_readings']:,}",
            help="Number of sensor glucose readings matching your active Date Range and Data Source filter.",
        )
    with m2:
        raw_ev_count = len(ev_export_all)
        sub_note = f"{raw_ev_count} raw DB records" if raw_ev_count != total_paired_logs else "Meals, boluses & basal"
        st.metric(
            "Logged Meals / Boluses",
            f"{total_paired_logs:,}",
            delta=sub_note,
            delta_color="off",
            help="Co-logged meal + NovoRapid entries within ±1 minute are counted together as one unified logbook entry.",
        )
    with m3:
        q_str = f"{cgm_metrics['valid_pct']:.1f}%" if cgm_metrics["total_readings"] > 0 else "—"
        st.metric(
            "Data Quality (% Valid)",
            q_str,
            help="Percentage of filtered CGM observations passing sensor quality validation (`VALID`).",
        )

    # 5. DEDICATED FULL-PRECISION EXPORT BAR
    file_stamp = now_aest.strftime("%Y%m%d_%H%M_AEST")
    with st.container(border=True):
        ex_c1, ex_c2 = st.columns(2, gap="medium")
        with ex_c1:
            cgm_csv_bytes = (
                cgm_export_df.to_csv(index=False).encode("utf-8")
                if not cgm_export_df.empty
                else b"local_aest,timestamp,glucose_mmol,glucose_mgdl\n"
            )
            st.download_button(
                label=f"📥 Download CGM Telemetry (CSV - Dual Unit + AEST) [{len(cgm_export_df):,} rows]",
                data=cgm_csv_bytes,
                file_name=f"physion_cgm_telemetry_{file_stamp}.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=cgm_export_df.empty,
                help="Exports all full-precision technical columns (local_aest, UTC timestamp, mmol/L, mg/dL, Kalman, RoC, wear hours, serial, quality, robust_z).",
            )
        with ex_c2:
            ev_csv_bytes = (
                ev_export_all.to_csv(index=False).encode("utf-8")
                if not ev_export_all.empty
                else b"local_aest,timestamp_utc,event_type,insulin_brand,insulin_units,carbs_g,gi_class,notes\n"
            )
            st.download_button(
                label=f"📥 Download Meals & Insulin Log (CSV - AEST) [{len(ev_export_all):,} rows]",
                data=ev_csv_bytes,
                file_name=f"physion_meals_insulin_log_{file_stamp}.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=ev_export_all.empty,
                help="Exports all unmerged raw MetabolicEventRecord rows in the selected date window with both AEST and UTC timestamps.",
            )

    # SUB-TABS FOR ZERO VERTICAL SCROLL FATIGUE
    tab_logs, tab_cgm = st.tabs(["🍽️ Meals & Insulin Log", "📈 CGM Telemetry Stream"])

    # TAB A — UNIFIED MEAL & INSULIN LOGBOOK
    with tab_logs:
        ctrl_l1, ctrl_l2 = st.columns([2.2, 1.2])
        with ctrl_l1:
            ev_pill = st.radio(
                "Filter event types:",
                options=["All", "Meals", "Bolus", "Basal"],
                index=0,
                horizontal=True,
                key="lb_c5_event_type_pills",
            )
        with ctrl_l2:
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            show_raw_events = st.toggle(
                "Show Raw Unmerged Rows & UTC",
                value=False,
                key="lb_c5_raw_events_toggle",
                help="Off (default): pairs Meal + NovoRapid entries logged within ±1 minute into a single clean row. On: displays individual unmerged rows and UTC timestamps.",
            )

        _, disp_ev_filtered, _ = pair_and_format_metabolic_events(
            raw_events_df=raw_ev_df,
            start_aest=start_aest,
            end_aest=end_aest,
            event_category_filter=ev_pill,
            merge_co_logged=(not show_raw_events),
        )

        if disp_ev_filtered.empty:
            st.info(f"No **{ev_pill.lower()}** meal or insulin entries found in the selected **{range_preset}** window.")
        else:
            ev_cols = [
                "Time (AEST)",
                "Event",
                "Insulin (Brand & Units)",
                "Carbs (g)",
                "GI Class",
                "Notes",
            ]
            if show_raw_events:
                ev_cols.append("UTC Timestamp")

            st.dataframe(
                disp_ev_filtered[ev_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Time (AEST)": st.column_config.TextColumn("Time (AEST)", width="medium"),
                    "Event": st.column_config.TextColumn("Event", width="medium"),
                    "Insulin (Brand & Units)": st.column_config.TextColumn("Insulin (Brand & Units)", width="medium"),
                    "Carbs (g)": st.column_config.TextColumn("Carbs (g)", width="small"),
                    "GI Class": st.column_config.TextColumn("GI Class", width="small"),
                    "Notes": st.column_config.TextColumn("Notes", width="large"),
                    "UTC Timestamp": st.column_config.TextColumn("UTC Timestamp", width="medium"),
                },
            )

    # TAB B — PROGRESSIVE-DISCLOSURE CGM TELEMETRY TABLE
    with tab_cgm:
        t_col1, t_col2 = st.columns([2.2, 1.2])
        with t_col1:
            st.caption(
                "Sorted newest-first in Brisbane AEST. Historical backfill ticks without live 1-minute Kalman filtering show `—`."
            )
        with t_col2:
            show_tech_cols = st.toggle(
                "Show Technical / Audit Columns",
                value=False,
                key="lb_c5_show_tech_cols",
            )

        if cgm_disp_df.empty:
            st.info(f"No CGM telemetry readings match **{range_preset}** ({src_choice}).")
        else:
            compact_cols = [
                "Time (AEST)",
                "Glucose (mmol/L)",
                "Glucose (mg/dL)",
                "Trend",
                "Kalman (mmol/L)",
                "Source",
                "Quality",
            ]
            tech_extra_cols = [
                "Rate of Change",
                "UTC Timestamp",
                "Sensor Serial",
                "Wear Day",
                "Elapsed Wear (h)",
                "Record Stream",
                "Robust Z-Score",
                "Simulation State",
            ]
            visible_cgm_cols = compact_cols + (tech_extra_cols if show_tech_cols else [])

            st.dataframe(
                cgm_disp_df[visible_cgm_cols],
                use_container_width=True,
                hide_index=True,
                height=480,
                column_config={
                    "Time (AEST)": st.column_config.TextColumn("Time (AEST)", width="medium"),
                    "Glucose (mmol/L)": st.column_config.NumberColumn("Glucose (mmol/L)", format="%.1f"),
                    "Glucose (mg/dL)": st.column_config.NumberColumn("Glucose (mg/dL)", format="%d"),
                    "Trend": st.column_config.TextColumn("Trend", width="medium"),
                    "Kalman (mmol/L)": st.column_config.TextColumn("Kalman (mmol/L)", width="small"),
                    "Source": st.column_config.TextColumn("Source", width="medium"),
                    "Quality": st.column_config.TextColumn("Quality", width="small"),
                    "Rate of Change": st.column_config.TextColumn("Rate of Change", width="small"),
                    "UTC Timestamp": st.column_config.TextColumn("UTC Timestamp", width="medium"),
                    "Sensor Serial": st.column_config.TextColumn("Sensor Serial", width="medium"),
                    "Wear Day": st.column_config.TextColumn("Wear Day", width="small"),
                    "Elapsed Wear (h)": st.column_config.TextColumn("Elapsed Wear (h)", width="small"),
                    "Record Stream": st.column_config.TextColumn("Record Stream", width="medium"),
                    "Robust Z-Score": st.column_config.TextColumn("Robust Z-Score", width="small"),
                    "Simulation State": st.column_config.TextColumn("Simulation State", width="small"),
                },
            )
