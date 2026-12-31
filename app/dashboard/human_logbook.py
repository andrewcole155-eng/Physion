# app/dashboard/human_logbook.py
"""
Console 5 — Human-Centred "Logbook & Telemetry Export" Hub (HCD Dual-Unit Redesign).
- Pairs +/-60s co-logged MEAL + INSULIN_LOG rows in the display layer while keeping raw DB rows untouched.
- Enriches every logged event with dual-unit Sensor @ Event and +2h Post-Event glucose context (mmol/L + mg/dL).
- Replaces raw database jargon KPIs with robust statistical metrics (Median + IQR, Time in 3.9-10.0 Band, Capture Coverage, Daily Carbs/Bolus).
- Provides 3 full-precision exports: Dual-Unit CGM CSV, Raw Meals/Insulin CSV, and Event-Matched Clinical Review CSV.
- Includes a Daily Summary Rollup tab, Time-of-Day + text search filters, and a confirmation-gated duplicate manual log remover.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

AEST_TZ = ZoneInfo("Australia/Brisbane")
MMOL_TO_MGDL = 18.0182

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
    "HIGH_GI": "Faster (High GI)",
    "MEDIUM_GI": "Moderate (Med GI)",
    "LOW_GI": "Slower (Low GI)",
}

BRAND_PRETTY_MAP = {
    "NOVORAPID": "NovoRapid",
    "TOUJEO": "Toujeo",
    "LEVEMIR": "Levemir",
    "LANTUS": "Lantus",
    "TRESIBA": "Tresiba",
    "FIASP": "Fiasp",
    "HUMALOG": "Humalog",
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


def _pretty_brand(raw_brand: Any) -> str:
    cleaned = _clean_str_or_dash(raw_brand)
    if cleaned == "—":
        return "—"
    return BRAND_PRETTY_MAP.get(cleaned.upper(), cleaned.title())


def _fmt_dual_glucose(mmol_val: Optional[float], delta_from_mmol: Optional[float] = None) -> str:
    if mmol_val is None or not np.isfinite(mmol_val):
        return "—"
    mgdl_val = int(round(mmol_val * MMOL_TO_MGDL))
    base = f"{mmol_val:.1f} mmol/L ({mgdl_val} mg/dL)"
    if delta_from_mmol is not None and np.isfinite(delta_from_mmol):
        diff = mmol_val - delta_from_mmol
        return f"{base} [{diff:+.1f}]"
    return base


def _build_cgm_lookup_arrays(cgm_export_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Builds sorted UTC epoch-second and mmol/L arrays for fast O(log N) nearest-reading lookup."""
    if cgm_export_df is None or cgm_export_df.empty or "glucose_mmol" not in cgm_export_df.columns:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    ts_col = "timestamp" if "timestamp" in cgm_export_df.columns else None
    if ts_col is not None:
        utc_s = pd.to_datetime(cgm_export_df[ts_col], utc=True, errors="coerce")
    elif "local_aest" in cgm_export_df.columns:
        utc_s = _to_aest_series(cgm_export_df["local_aest"], assume_utc_if_naive=False).dt.tz_convert(timezone.utc)
    else:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    g_s = pd.to_numeric(cgm_export_df["glucose_mmol"], errors="coerce")
    valid = utc_s.notna() & g_s.notna()
    if not valid.any():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    epochs = (utc_s[valid].astype("int64") // 10**9).to_numpy(dtype=np.float64)
    vals = g_s[valid].to_numpy(dtype=np.float64)
    order = np.argsort(epochs)
    return epochs[order], vals[order]


def _nearest_glucose_at(
    target_utc: pd.Timestamp,
    cgm_epochs: np.ndarray,
    cgm_vals: np.ndarray,
    tolerance_min: float = 15.0,
) -> Optional[float]:
    if cgm_epochs.size == 0 or target_utc is None or pd.isna(target_utc):
        return None
    t_sec = float(pd.Timestamp(target_utc).tz_convert(timezone.utc).timestamp())
    idx = int(np.searchsorted(cgm_epochs, t_sec))
    best_diff = float("inf")
    best_val: Optional[float] = None
    for cand in (idx - 1, idx):
        if 0 <= cand < cgm_epochs.size:
            diff = abs(cgm_epochs[cand] - t_sec)
            if diff < best_diff:
                best_diff = diff
                best_val = float(cgm_vals[cand])
    if best_val is not None and best_diff <= (tolerance_min * 60.0):
        return best_val
    return None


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
      3. `metrics`: Robust statistical & coverage summary dictionary.
    """
    empty_metrics = {
        "total_readings": 0,
        "valid_pct": 0.0,
        "coverage_pct": None,
        "median_mmol": None,
        "iqr_low_mmol": None,
        "iqr_high_mmol": None,
        "tir_pct": None,
        "tbr_pct": None,
        "tar_pct": None,
        "sim_count": 0,
    }
    if cgm_df is None or cgm_df.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_metrics

    df = cgm_df.copy()

    if "timestamp" in df.columns:
        utc_s = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        aest_s = utc_s.dt.tz_convert(AEST_TZ)
    elif "local_aest" in df.columns:
        aest_s = _to_aest_series(df["local_aest"], assume_utc_if_naive=False)
        utc_s = aest_s.dt.tz_convert(timezone.utc)
    else:
        return pd.DataFrame(), pd.DataFrame(), empty_metrics

    df["_aest_dt"] = aest_s
    df["_utc_dt"] = utc_s
    df = df.dropna(subset=["_aest_dt"]).copy()

    if not include_simulated and "data_origin" in df.columns:
        origin_up = df["data_origin"].fillna("PHYSICAL").astype(str).str.upper()
        df = df[~origin_up.isin({"SIMULATED", "SYNTHETIC", "DEMO"})].copy()

    if start_aest is not None:
        df = df[df["_aest_dt"] >= start_aest].copy()
    if end_aest is not None:
        df = df[df["_aest_dt"] <= end_aest].copy()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_metrics

    df = df.sort_values("_aest_dt", ascending=False).reset_index(drop=True)

    g_mmol = pd.to_numeric(df.get("glucose_mmol"), errors="coerce")
    if "glucose_mgdl" in df.columns:
        g_mgdl = pd.to_numeric(df["glucose_mgdl"], errors="coerce").fillna((g_mmol * MMOL_TO_MGDL).round())
    else:
        g_mgdl = (g_mmol * MMOL_TO_MGDL).round()
        df["glucose_mgdl"] = g_mgdl

    if "local_aest" not in df.columns:
        df["local_aest"] = df["_aest_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    total_n = len(df)
    if "quality_flag" in df.columns:
        q_up = df["quality_flag"].fillna("").astype(str).str.upper()
        valid_mask = q_up.isin({"VALID", "OK", "GOOD", "PASS"}) & g_mmol.notna()
    else:
        valid_mask = g_mmol.notna()
    valid_pct = float(valid_mask.mean() * 100.0) if total_n > 0 else 0.0

    sim_count = 0
    if "data_origin" in df.columns:
        sim_count = int(df["data_origin"].fillna("").astype(str).str.upper().isin({"SIMULATED", "SYNTHETIC", "DEMO"}).sum())

    # Robust statistics (Median, IQR, Time in 3.9-10.0 mmol/L Band, 5-min Capture Coverage)
    g_clean = g_mmol.dropna()
    if not g_clean.empty:
        med_mmol = float(g_clean.median())
        q25_mmol = float(g_clean.quantile(0.25))
        q75_mmol = float(g_clean.quantile(0.75))
        tir_pct = float(((g_clean >= 3.9) & (g_clean <= 10.0)).mean() * 100.0)
        tbr_pct = float((g_clean < 3.9).mean() * 100.0)
        tar_pct = float((g_clean > 10.0).mean() * 100.0)
    else:
        med_mmol = q25_mmol = q75_mmol = tir_pct = tbr_pct = tar_pct = None

    # Estimate 5-minute capture coverage across active span (deduplicated to 5-min buckets so 1-min polls don't >100%)
    cov_pct: Optional[float] = None
    span_start = start_aest if start_aest is not None else df["_aest_dt"].min().to_pydatetime()
    span_end = min(end_aest, datetime.now(timezone.utc).astimezone(AEST_TZ)) if end_aest is not None else df["_aest_dt"].max().to_pydatetime()
    span_mins = max(5.0, (span_end - span_start).total_seconds() / 60.0)
    expected_5m_slots = max(1, int(round(span_mins / 5.0)))
    covered_5m_slots = int(df["_utc_dt"].dt.floor("5min").nunique())
    cov_pct = float(min(100.0, (covered_5m_slots / expected_5m_slots) * 100.0))

    # 1. Full-precision technical export DataFrame
    drop_internal = ["_aest_dt", "_utc_dt"]
    orig_cols = [c for c in df.columns if c not in drop_internal]
    ordered_export_cols = ["local_aest"] + [c for c in orig_cols if c != "local_aest"]
    export_df = df[ordered_export_cols].copy()

    # 2. Clean Human-Formatted Display DataFrame
    kal_col = next((c for c in ("kalman_glucose_mmol", "kalman_mmol", "kalman_filtered") if c in df.columns), None)
    roc_col = next((c for c in ("rate_of_change_mmol_min", "kalman_roc") if c in df.columns), None)
    wear_day_col = "wear_day" if "wear_day" in df.columns else None
    wear_hr_col = next((c for c in ("elapsed_wear_hours", "sensor_wear_hours") if c in df.columns), None)

    disp = pd.DataFrame()
    disp["Time (AEST)"] = df["_aest_dt"].map(_fmt_aest_short)
    disp["Glucose (mmol/L)"] = g_mmol.round(1)
    disp["Glucose (mg/dL)"] = g_mgdl.round(0).astype("Int64")
    disp["Band Status"] = g_mmol.map(
        lambda v: "—" if pd.isna(v) else ("🔻 Below 3.9" if v < 3.9 else ("🔺 Above 10.0" if v > 10.0 else "🟢 In 3.9–10.0"))
    )
    disp["Trend"] = df["trend_arrow"].map(lambda x: _clean_str_or_dash(x, TREND_PRETTY_MAP)) if "trend_arrow" in df.columns else "—"
    disp["Kalman (mmol/L)"] = df[kal_col].map(lambda x: _fmt_num_or_dash(x, ".1f")) if kal_col else "—"
    disp["Source"] = df["data_origin"].map(lambda x: _clean_str_or_dash(x, ORIGIN_PRETTY_MAP)) if "data_origin" in df.columns else "🟢 Real Sensor"
    disp["Quality"] = (
        df["quality_flag"].map(lambda x: "✓ Valid" if str(x).upper() == "VALID" else _clean_str_or_dash(x))
        if "quality_flag" in df.columns
        else "✓ Valid"
    )

    disp["Rate of Change"] = (
        df[roc_col].map(lambda x: f"{float(x):+.3f} /min" if (x is not None and pd.notna(x)) else "—")
        if roc_col
        else "—"
    )
    disp["UTC Timestamp"] = df["_utc_dt"].dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    disp["Sensor Serial"] = df["sensor_serial"].map(_clean_str_or_dash) if "sensor_serial" in df.columns else "—"
    if wear_day_col:
        disp["Wear Day"] = df[wear_day_col].map(lambda x: _fmt_num_or_dash(x, ".0f"))
    elif wear_hr_col:
        disp["Wear Day"] = pd.to_numeric(df[wear_hr_col], errors="coerce").div(24.0).add(1.0).map(
            lambda x: _fmt_num_or_dash(np.floor(x) if pd.notna(x) else None, ".0f")
        )
    else:
        disp["Wear Day"] = "—"

    disp["Elapsed Wear (h)"] = df[wear_hr_col].map(lambda x: _fmt_num_or_dash(x, ".1f")) if wear_hr_col else "—"
    disp["Record Stream"] = df["record_source"].map(_clean_str_or_dash) if "record_source" in df.columns else "—"
    disp["Robust Z-Score"] = df["robust_z"].map(lambda x: _fmt_num_or_dash(x, "+.2f")) if "robust_z" in df.columns else "—"
    disp["Simulation State"] = df["simulation_state"].map(_clean_str_or_dash) if "simulation_state" in df.columns else "—"

    metrics = {
        "total_readings": total_n,
        "valid_pct": valid_pct,
        "coverage_pct": cov_pct,
        "median_mmol": med_mmol,
        "iqr_low_mmol": q25_mmol,
        "iqr_high_mmol": q75_mmol,
        "tir_pct": tir_pct,
        "tbr_pct": tbr_pct,
        "tar_pct": tar_pct,
        "sim_count": sim_count,
    }
    return export_df, disp, metrics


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
    cgm_context_df: Optional[pd.DataFrame] = None,
    time_of_day_filter: str = "All Hours",
    search_query: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Filters MetabolicEventRecord rows by AEST date range, builds:
      1. `export_events_df`: Unmerged full-precision CSV DataFrame with `local_aest` + all raw columns intact.
      2. `display_events_df`: Unified scannable logbook pairing MEAL + INSULIN_LOG within +/-60 seconds,
         enriched with dual-unit Sensor @ Event and +2h Post-Event glucose context (without implied dosing ratios).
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

    if "gi_class" not in df.columns and "glycemic_index_class" in df.columns:
        df["gi_class"] = df["glycemic_index_class"]
    df["timestamp_utc"] = df["_utc_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["local_aest"] = df["_aest_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.sort_values("_utc_dt", ascending=False).reset_index(drop=True)

    export_cols = ["local_aest", "timestamp_utc"] + [
        c for c in df.columns if c not in {"local_aest", "timestamp_utc", "_utc_dt", "_aest_dt"}
    ]
    export_events_df = df[export_cols].copy()

    cgm_epochs, cgm_vals = _build_cgm_lookup_arrays(cgm_context_df) if cgm_context_df is not None else (
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
    )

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

            brand_str = _pretty_brand(bolus_r.get("insulin_brand"))
            u_val = float(bolus_r.get("insulin_units") or 0.0)
            u_fmt = f"{u_val:.0f} U" if abs(u_val - round(u_val)) < 1e-6 else f"{u_val:.1f} U"
            ins_disp = f"{brand_str} {u_fmt}" if brand_str != "—" else u_fmt

            c_val = float(meal_r.get("carbs_g") or 0.0)
            carbs_disp = f"{int(round(c_val))} g" if c_val > 0 else "—"
            gi_disp = _clean_str_or_dash(meal_r.get("gi_class"), GI_PRETTY_MAP)

            # Neutral observational note without implied carb-to-insulin dosing ratio
            n_m = _clean_str_or_dash(meal_r.get("notes"))
            n_b = _clean_str_or_dash(bolus_r.get("notes"))
            is_auto_m = n_m.startswith("Logged with ") and "NovoRapid" in n_m
            is_auto_b = n_b.startswith("NovoRapid bolus (") and "carbs)" in n_b
            if is_auto_m and is_auto_b:
                note_disp = "Co-logged meal & bolus (within 1 min)"
            else:
                distinct_notes = [n for n in (n_m, n_b) if n != "—" and not is_auto_m and not is_auto_b]
                note_disp = " · ".join(dict.fromkeys(distinct_notes)) if distinct_notes else "Co-logged meal & bolus"

            g_at = _nearest_glucose_at(anchor_utc, cgm_epochs, cgm_vals, tolerance_min=15.0)
            g_2h = _nearest_glucose_at(anchor_utc + pd.Timedelta(hours=2), cgm_epochs, cgm_vals, tolerance_min=20.0)

            unified_rows.append(
                {
                    "_sort_ts": anchor_utc,
                    "_aest_dt": anchor_aest,
                    "_cat_tags": {"All", "Meals", "Bolus"},
                    "_carbs_num": c_val,
                    "_rapid_u": u_val,
                    "_basal_u": 0.0,
                    "_g_at_mmol": round(g_at, 2) if g_at is not None else None,
                    "_g_at_mgdl": int(round(g_at * MMOL_TO_MGDL)) if g_at is not None else None,
                    "_g_2h_mmol": round(g_2h, 2) if g_2h is not None else None,
                    "_g_2h_mgdl": int(round(g_2h * MMOL_TO_MGDL)) if g_2h is not None else None,
                    "Time (AEST)": _fmt_aest_short(anchor_aest),
                    "Event": "🍽️💉 Meal + Bolus",
                    "Insulin (Brand & Units)": ins_disp,
                    "Carbs (g)": carbs_disp,
                    "GI Class": gi_disp,
                    "Sensor @ Event": _fmt_dual_glucose(g_at),
                    "+2h Glucose": _fmt_dual_glucose(g_2h, delta_from_mmol=g_at),
                    "Notes": note_disp,
                    "UTC Timestamp": anchor_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
            )
        else:
            anchor_aest = r_i["_aest_dt"]
            anchor_utc = r_i["_utc_dt"]
            brand_pretty = _pretty_brand(r_i.get("insulin_brand"))
            u_num = pd.to_numeric(r_i.get("insulin_units"), errors="coerce")
            uv = float(u_num) if (pd.notna(u_num) and float(u_num) > 0) else 0.0
            if uv > 0:
                u_fmt = f"{uv:.0f} U" if abs(uv - round(uv)) < 1e-6 else f"{uv:.1f} U"
                ins_disp = f"{brand_pretty} {u_fmt}" if brand_pretty != "—" else u_fmt
            else:
                ins_disp = "—"

            c_num = pd.to_numeric(r_i.get("carbs_g"), errors="coerce")
            cv = float(c_num) if (pd.notna(c_num) and float(c_num) > 0) else 0.0
            carbs_disp = f"{int(round(cv))} g" if cv > 0 else "—"
            gi_disp = _clean_str_or_dash(r_i.get("gi_class"), GI_PRETTY_MAP) if carbs_disp != "—" else "—"
            raw_note = _clean_str_or_dash(r_i.get("notes"))
            if raw_note.startswith("Logged with 0.0U"):
                note_disp = "Meal logged without concurrent bolus"
            else:
                note_disp = raw_note

            if k_i == "MEAL":
                ev_label = "🍽️ Meal"
                tags = {"All", "Meals"}
                rapid_u, basal_u = 0.0, 0.0
            elif k_i == "BASAL":
                ev_label = "🛡️ Basal Insulin"
                tags = {"All", "Basal"}
                rapid_u, basal_u = 0.0, uv
            else:
                ev_label = "💉 Rapid Bolus"
                tags = {"All", "Bolus"}
                rapid_u, basal_u = uv, 0.0

            g_at = _nearest_glucose_at(anchor_utc, cgm_epochs, cgm_vals, tolerance_min=15.0)
            g_2h = _nearest_glucose_at(anchor_utc + pd.Timedelta(hours=2), cgm_epochs, cgm_vals, tolerance_min=20.0)

            unified_rows.append(
                {
                    "_sort_ts": anchor_utc,
                    "_aest_dt": anchor_aest,
                    "_cat_tags": tags,
                    "_carbs_num": cv,
                    "_rapid_u": rapid_u,
                    "_basal_u": basal_u,
                    "_g_at_mmol": round(g_at, 2) if g_at is not None else None,
                    "_g_at_mgdl": int(round(g_at * MMOL_TO_MGDL)) if g_at is not None else None,
                    "_g_2h_mmol": round(g_2h, 2) if g_2h is not None else None,
                    "_g_2h_mgdl": int(round(g_2h * MMOL_TO_MGDL)) if g_2h is not None else None,
                    "Time (AEST)": _fmt_aest_short(anchor_aest),
                    "Event": ev_label,
                    "Insulin (Brand & Units)": ins_disp,
                    "Carbs (g)": carbs_disp,
                    "GI Class": gi_disp,
                    "Sensor @ Event": _fmt_dual_glucose(g_at),
                    "+2h Glucose": _fmt_dual_glucose(g_2h, delta_from_mmol=g_at) if k_i != "BASAL" else _fmt_dual_glucose(g_2h),
                    "Notes": note_disp,
                    "UTC Timestamp": anchor_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
            )

    total_paired_in_window = len(unified_rows)

    def _matches_tod(dt_aest: pd.Timestamp) -> bool:
        if time_of_day_filter == "All Hours":
            return True
        hr = int(dt_aest.hour)
        if time_of_day_filter.startswith("Morning"):
            return 6 <= hr < 11
        if time_of_day_filter.startswith("Daytime"):
            return 11 <= hr < 17
        if time_of_day_filter.startswith("Evening"):
            return 17 <= hr < 22
        if time_of_day_filter.startswith("Overnight"):
            return hr >= 22 or hr < 6
        return True

    q_low = search_query.strip().lower()

    def _matches_search(r_dict: Dict[str, Any]) -> bool:
        if not q_low:
            return True
        hay = " ".join(
            str(r_dict.get(k, ""))
            for k in ("Time (AEST)", "Event", "Insulin (Brand & Units)", "Carbs (g)", "GI Class", "Notes")
        ).lower()
        return q_low in hay

    filtered_rows = [
        r
        for r in unified_rows
        if (event_category_filter in r["_cat_tags"]) and _matches_tod(r["_aest_dt"]) and _matches_search(r)
    ]
    filtered_rows.sort(key=lambda r: r["_sort_ts"], reverse=True)

    if not filtered_rows:
        return export_events_df, pd.DataFrame(), total_paired_in_window

    disp_ev_df = pd.DataFrame(filtered_rows)
    return export_events_df, disp_ev_df, total_paired_in_window


def _build_daily_rollup_df(
    cgm_export_df: pd.DataFrame,
    unified_events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Builds an AEST day-by-day summary rollup combining robust CGM metrics with daily carbs & insulin totals."""
    cgm_days: Dict[date, Dict[str, Any]] = {}
    if cgm_export_df is not None and not cgm_export_df.empty and "local_aest" in cgm_export_df.columns:
        dfc = cgm_export_df.copy()
        dfc["_dt"] = pd.to_datetime(dfc["local_aest"], errors="coerce")
        dfc["_g"] = pd.to_numeric(dfc.get("glucose_mmol"), errors="coerce")
        dfc = dfc.dropna(subset=["_dt", "_g"])
        if not dfc.empty:
            dfc["_day"] = dfc["_dt"].dt.date
            for d_key, grp in dfc.groupby("_day"):
                gs = grp["_g"]
                med = float(gs.median())
                q25 = float(gs.quantile(0.25))
                q75 = float(gs.quantile(0.75))
                tir = float(((gs >= 3.9) & (gs <= 10.0)).mean() * 100.0)
                tbr = float((gs < 3.9).mean() * 100.0)
                cgm_days[d_key] = {
                    "n_cgm": len(gs),
                    "med": med,
                    "q25": q25,
                    "q75": q75,
                    "tir": tir,
                    "tbr": tbr,
                }

    ev_days: Dict[date, Dict[str, Any]] = {}
    if unified_events_df is not None and not unified_events_df.empty and "_aest_dt" in unified_events_df.columns:
        dfe = unified_events_df.copy()
        dfe["_day"] = pd.to_datetime(dfe["_aest_dt"]).dt.date
        for d_key, grp in dfe.groupby("_day"):
            ev_days[d_key] = {
                "meals": int((grp["_carbs_num"] > 0).sum()),
                "carbs_g": float(grp["_carbs_num"].sum()),
                "rapid_u": float(grp["_rapid_u"].sum()),
                "basal_u": float(grp["_basal_u"].sum()),
            }

    all_dates = sorted(set(cgm_days.keys()) | set(ev_days.keys()), reverse=True)
    if not all_dates:
        return pd.DataFrame()

    rows = []
    for d_obj in all_dates:
        c_info = cgm_days.get(d_obj, {})
        e_info = ev_days.get(d_obj, {})
        med = c_info.get("med")
        if med is not None:
            med_str = f"{med:.1f} mmol/L ({int(round(med * MMOL_TO_MGDL))} mg/dL)"
            iqr_str = f"{c_info['q25']:.1f}–{c_info['q75']:.1f} mmol/L"
            tir_str = f"{c_info['tir']:.0f}% ({c_info['tbr']:.0f}% <3.9)"
        else:
            med_str = iqr_str = tir_str = "—"

        rows.append(
            {
                "Date (AEST)": d_obj.strftime("%a %d %b %Y"),
                "Sensor Readings": c_info.get("n_cgm", 0),
                "Median Glucose": med_str,
                "IQR (25th–75th)": iqr_str,
                "In 3.9–10.0 Band": tir_str,
                "Logged Meals": e_info.get("meals", 0),
                "Total Carbs (g)": f"{int(round(e_info.get('carbs_g', 0.0)))} g" if e_info.get("carbs_g", 0.0) > 0 else "—",
                "Rapid Bolus (U)": f"{e_info.get('rapid_u', 0.0):.1f} U" if e_info.get("rapid_u", 0.0) > 0 else "—",
                "Basal Logged (U)": f"{e_info.get('basal_u', 0.0):.1f} U" if e_info.get("basal_u", 0.0) > 0 else "—",
            }
        )
    return pd.DataFrame(rows)



def _build_c5_svg_sparkline(values: List[float], stroke_hex: str, width: int = 156, height: int = 34) -> str:
    """Renders a crisp inline SVG area sparkline with endpoint dot matching Console 2 summary cards."""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if len(clean) < 2:
        clean = [clean[0], clean[0]] if len(clean) == 1 else [0.0, 0.0]

    # Downsample to about 84 points max so high-frequency 1-min streams stay sharp and lightweight
    max_pts = 84
    if len(clean) > max_pts:
        idxs = np.linspace(0, len(clean) - 1, max_pts).round().astype(int)
        clean = [clean[i] for i in idxs]

    vmin, vmax = min(clean), max(clean)
    span = (vmax - vmin) if (vmax - vmin) > 1e-6 else 1.0
    pad_x, pad_top, pad_bot = 4.0, 4.5, 4.0
    usable_w = width - 2.0 * pad_x
    usable_h = height - pad_top - pad_bot

    pts: List[Tuple[float, float]] = []
    n_pts = len(clean)
    for i, val in enumerate(clean):
        x = pad_x + (i / max(1, n_pts - 1)) * usable_w
        norm = (val - vmin) / span if (vmax - vmin) > 1e-6 else 0.5
        y = pad_top + (1.0 - norm) * usable_h
        pts.append((x, y))

    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    base_y = height - 1.5
    area_pts = f"{pts[0][0]:.1f},{base_y:.1f} {poly_pts} {pts[-1][0]:.1f},{base_y:.1f}"
    lx, ly = pts[-1]

    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-hidden="true" style="overflow:visible;">'
        f'<polygon points="{area_pts}" fill="{stroke_hex}" fill-opacity="0.16" />'
        f'<polyline points="{poly_pts}" fill="none" stroke="{stroke_hex}" stroke-width="1.55" '
        f'stroke-linecap="round" stroke-linejoin="round" />'
        f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.6" fill="{stroke_hex}" />'
        f'</svg>'
    )


def _render_c5_summary_card(
    eyebrow: str,
    value_str: str,
    sub_str: str,
    spark_vals: List[float],
    stroke_hex: str,
    tooltip: str = "",
) -> None:
    svg_html = _build_c5_svg_sparkline(spark_vals, stroke_hex=stroke_hex)
    title_attr = tooltip.replace('"', "&quot;")
    st.markdown(
        f"""
        <div class="lb-kpi-card" title="{title_attr}">
            <div class="lb-kpi-eyebrow">{eyebrow}</div>
            <div class="lb-kpi-value">{value_str}</div>
            <div class="lb-kpi-sub">{sub_str}</div>
            <div class="lb-kpi-spark">{svg_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_console5_fullwidth_logger(
    SessionLocal: Any,
    active_tenant: Optional[str],
) -> None:
    """
    Full-width Meal, Drink & Insulin Logger living directly inside Console 5.
    Records Meal Period (Breakfast / Lunch / Dinner / Snack), supports 1-tap Library lookup,
    AI Meal Photo estimation, shorthand entry, and optional simultaneous save to Food & Drink Library.
    """
    import hashlib
    import re as _re
    from zoneinfo import ZoneInfo
    from sqlalchemy import text
    from app.dashboard.meal_catalog import (
        current_aest_meal_period,
        ensure_meal_catalog_table,
        estimate_meal_from_photo,
        fetch_sorted_meal_catalog,
        increment_meal_usage,
        upsert_meal_in_catalog,
    )

    if SessionLocal is None:
        st.info("Database session unavailable.")
        return

    ensure_meal_catalog_table()
    aest_tz = ZoneInfo("Australia/Brisbane")
    active_p = current_aest_meal_period()
    period_opts = ["Breakfast", "Lunch", "Dinner", "Snack"]
    def_p_idx = period_opts.index(active_p) if active_p in period_opts else 1

    catalog = fetch_sorted_meal_catalog(active_period=active_p)
    by_id: Dict[int, Dict[str, Any]] = {}
    label_by_id: Dict[int, str] = {}
    id_by_label: Dict[str, int] = {}
    for it in catalog:
        mid = int(it["id"])
        p_tag = it.get("meal_period") or "Snack"
        cat_tag = it.get("category") or p_tag
        type_badge = "☕ " if cat_tag == "Drinks & Rescue" else ("🔗 " if cat_tag == "Combos" else "")
        dual_icon = " 🍕" if it.get("is_dual_wave") else ""
        lbl = f"{type_badge}{it['name']} [{p_tag}] — {int(it['carbs_g'])}g ({it['gi_tier']} GI{dual_icon})"
        by_id[mid] = it
        label_by_id[mid] = lbl
        id_by_label[lbl] = mid

    def _save_c5_metabolic_log(
        carbs_g: float,
        novo_u: float,
        gi_code: str,
        meal_period_lbl: str,
        ev_utc_naive: datetime,
        food_title: str = "",
        picked_ids: Optional[List[int]] = None,
    ) -> None:
        if picked_ids:
            increment_meal_usage(picked_ids)
        is_dual = gi_code == "EXTENDED_DUAL"
        dual_tag = " [DUAL_WAVE]" if is_dual else ""
        period_prefix = f"[{meal_period_lbl}] " if meal_period_lbl else ""
        title_part = f"{food_title.strip()} — " if food_title and food_title.strip() else ""
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        tid_val = active_tenant or "DEMO-ORG"

        with SessionLocal() as db:
            if carbs_g > 0:
                uid_m = "MEAL-" + hashlib.sha1(f"{ev_utc_naive.isoformat()}|{carbs_g}|{title_part}".encode()).hexdigest()[:10]
                note_m = f"{period_prefix}{title_part}Logged with {novo_u:.1f}U NovoRapid{dual_tag}"
                db.execute(
                    text(
                        """
                        INSERT INTO metabolic_events (
                            event_uid, tenant_id, project_id, timestamp, event_type,
                            duration_minutes, carbs_g, glycemic_index_class,
                            notes, metadata_json, data_origin, created_at
                        ) VALUES (
                            :uid, :tid, 'DEMO-PRJ-01', :ts, 'MEAL',
                            0.0, :carbs, :gi,
                            :notes, :meta, 'MANUAL', :cat
                        )
                        """
                    ),
                    {
                        "uid": uid_m,
                        "tid": tid_val,
                        "ts": ev_utc_naive,
                        "carbs": float(carbs_g),
                        "gi": gi_code,
                        "notes": note_m,
                        "meta": f'{{"meal_period": "{meal_period_lbl}"}}',
                        "cat": now_naive,
                    },
                )
            if novo_u > 0:
                uid_i = "NOVO-" + hashlib.sha1(f"{ev_utc_naive.isoformat()}|{novo_u}|{title_part}".encode()).hexdigest()[:10]
                note_i = (
                    f"{period_prefix}{title_part}NovoRapid bolus ({carbs_g:.0f}g carbs){dual_tag}"
                    if carbs_g > 0
                    else f"{period_prefix}{title_part}Standalone NovoRapid bolus (0g carbs)"
                )
                db.execute(
                    text(
                        """
                        INSERT INTO metabolic_events (
                            event_uid, tenant_id, project_id, timestamp, event_type,
                            duration_minutes, insulin_units, insulin_kind, insulin_brand,
                            notes, metadata_json, data_origin, created_at
                        ) VALUES (
                            :uid, :tid, 'DEMO-PRJ-01', :ts, 'INSULIN_LOG',
                            0.0, :units, 'RAPID', 'NOVORAPID',
                            :notes, :meta, 'MANUAL', :cat
                        )
                        """
                    ),
                    {
                        "uid": uid_i,
                        "tid": tid_val,
                        "ts": ev_utc_naive,
                        "units": float(novo_u),
                        "notes": note_i,
                        "meta": f'{{"meal_period": "{meal_period_lbl}"}}',
                        "cat": now_naive,
                    },
                )
            db.commit()

    with st.expander("🍽️ Log a Meal, Drink or Rapid Insulin Entry (Full-Width Workspace)", expanded=False):
        st.caption(
            "Pick one or more items from your **Food & Drink Library**, enter quick carbs, or snap a meal photo — tagged directly with the **Meal Period** (*Breakfast, Lunch, Dinner, or Snack*)."
        )

        top_c1, top_c2, top_c3 = st.columns([1.15, 2.35, 1.1], gap="medium")
        with top_c1:
            c5_period = st.selectbox(
                "Meal Period",
                options=period_opts,
                index=def_p_idx,
                key="c5_log_meal_period",
            )
        with top_c2:
            c5_picked = st.multiselect(
                "Pick from Food & Drink Library (optional — search any food or drink)",
                options=list(id_by_label.keys()),
                default=[],
                placeholder="🔍 Type e.g. Latte, Porridge, Sandwich, Pasta...",
                key="c5_log_lib_picks",
            )
        with top_c3:
            c5_mult_map = {
                "0.5× Half": 0.5,
                "0.75× Light": 0.75,
                "1.0× Standard": 1.0,
                "1.25× Generous": 1.25,
                "1.5× Large": 1.5,
                "2.0× Double": 2.0,
            }
            c5_mult_lbl = st.selectbox(
                "Portion Multiplier",
                options=list(c5_mult_map.keys()),
                index=2,
                key="c5_log_portion_mult",
                disabled=(len(c5_picked) == 0),
            )
            c5_mult = c5_mult_map[c5_mult_lbl]

        # Sync library selection into carbs & GI automatically when selection changes
        picked_ids: List[int] = []
        picked_names: List[str] = []
        if c5_picked:
            tot_c = 0.0
            any_dw = False
            gi_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
            weighted_gi = 0.0
            for lbl in c5_picked:
                it = by_id[id_by_label[lbl]]
                ic = float(it["carbs_g"]) * c5_mult
                tot_c += ic
                any_dw = any_dw or bool(it["is_dual_wave"])
                weighted_gi += gi_rank.get(str(it["gi_tier"]).upper(), 2) * max(ic, 1.0)
                picked_ids.append(int(it["id"]))
                picked_names.append(str(it["name"]))
            avg_rank = weighted_gi / max(tot_c, 1.0)
            blended_gi = "LOW_GI" if avg_rank < 1.5 else ("HIGH_GI" if avg_rank > 2.45 else "MEDIUM_GI")
            if any_dw:
                blended_gi = "EXTENDED_DUAL"
            sig_c5 = f"{picked_ids}|{c5_mult}"
            if st.session_state.get("_c5_last_pick_sig") != sig_c5:
                st.session_state["_c5_last_pick_sig"] = sig_c5
                st.session_state["c5_log_carbs_num"] = float(round(tot_c))
                st.session_state["c5_log_gi_sel"] = blended_gi
                st.session_state["c5_log_custom_title"] = " + ".join(picked_names)

        # Optional AI Photo helper in a clean popover
        mid_c1, mid_c2, mid_c3, mid_c4 = st.columns([1.15, 1.25, 1.15, 1.25], gap="medium")
        with mid_c1:
            if "c5_log_carbs_num" not in st.session_state:
                st.session_state["c5_log_carbs_num"] = 30.0
            c5_carbs = st.number_input(
                "Carbohydrates (g)",
                min_value=0.0,
                max_value=350.0,
                step=5.0,
                key="c5_log_carbs_num",
            )
        with mid_c2:
            gi_map = {
                "⚖️ Balanced (Med GI)": "MEDIUM_GI",
                "⚡ Fast (High GI)": "HIGH_GI",
                "🐢 Slow (Low GI)": "LOW_GI",
                "🍕 High-Fat Tail (3–5h)": "EXTENDED_DUAL",
            }
            rev_gi = {v: k for k, v in gi_map.items()}
            def_gi_lbl = rev_gi.get(st.session_state.get("c5_log_gi_sel", "MEDIUM_GI"), "⚖️ Balanced (Med GI)")
            c5_gi_lbl = st.selectbox(
                "Digestion Speed",
                options=list(gi_map.keys()),
                index=list(gi_map.keys()).index(def_gi_lbl),
                key="c5_log_gi_box",
            )
            c5_gi_code = gi_map[c5_gi_lbl]
        with mid_c3:
            if "c5_log_novo_u" not in st.session_state:
                st.session_state["c5_log_novo_u"] = 0.0
            c5_novo = st.number_input(
                "NovoRapid Taken (U, 0 if none)",
                min_value=0.0,
                max_value=40.0,
                step=0.5,
                key="c5_log_novo_u",
                help="Actual dose taken — Physion does not calculate insulin doses.",
            )
        with mid_c4:
            c5_when_mode = st.selectbox(
                "When Taken",
                options=["Just now", "15 min ago", "30 min ago", "60 min ago", "Custom minutes ago"],
                index=0,
                key="c5_log_when_sel",
            )

        bot_c1, bot_c2, bot_c3 = st.columns([2.1, 1.3, 1.2], gap="medium")
        with bot_c1:
            c5_title = st.text_input(
                "Food / Drink Description or Note",
                placeholder="e.g. Chicken wrap & flat white",
                key="c5_log_custom_title",
            )
        with bot_c2:
            if c5_when_mode == "Custom minutes ago":
                c5_mins_ago = int(
                    st.number_input("Minutes ago", min_value=0, max_value=1440, value=45, step=5, key="c5_log_custom_mins")
                )
            else:
                c5_mins_ago = {"Just now": 0, "15 min ago": 15, "30 min ago": 30, "60 min ago": 60}[c5_when_mode]
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                save_also_lib = st.checkbox(
                    "➕ Also save to Food & Drink Library",
                    value=False,
                    key="c5_also_save_to_lib",
                    disabled=(len(c5_picked) > 0),
                )
            if c5_when_mode == "Custom minutes ago":
                save_also_lib = False
        with bot_c3:
            st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
            with st.popover("📷 AI Photo Carbs", use_container_width=True):
                ph_file = st.file_uploader("Upload meal photo", type=["jpg", "jpeg", "png", "webp"], key="c5_ph_up")
                if ph_file is not None and st.button("🤖 Estimate Carbs", key="c5_ph_btn", width="stretch"):
                    est = estimate_meal_from_photo(ph_file.getvalue(), mime_type=getattr(ph_file, "type", None) or "image/jpeg")
                    if est and est.get("status") not in ("placeholder", "error"):
                        st.session_state["c5_log_carbs_num"] = float(round(float(est.get("carbs_g", 30.0))))
                        st.session_state["c5_log_custom_title"] = str(est.get("canonical_name", "Photo Meal"))
                        st.session_state["c5_log_gi_sel"] = (
                            "EXTENDED_DUAL" if est.get("is_dual_wave") else f"{str(est.get('gi_tier', 'MEDIUM')).upper()}_GI"
                        )
                        st.rerun()
                    elif est:
                        st.warning(est.get("message", "Could not estimate photo."))

        if st.button(
            f"💾 Save {c5_period} Entry ({c5_carbs:.0f}g carbs" + (f" + {c5_novo:g}U NovoRapid)" if c5_novo > 0 else ")"),
            type="primary",
            width="stretch",
            key="c5_btn_commit_log",
        ):
            if c5_carbs <= 0 and c5_novo <= 0:
                st.warning("Enter carbs > 0 g or NovoRapid > 0 U first.")
            else:
                ev_utc_naive = (datetime.now(timezone.utc) - timedelta(minutes=int(c5_mins_ago))).replace(tzinfo=None)
                if save_also_lib and c5_title.strip() and c5_carbs > 0:
                    gi_short = "MEDIUM" if c5_gi_code in ("MEDIUM_GI", "EXTENDED_DUAL") else c5_gi_code.replace("_GI", "")
                    upsert_meal_in_catalog(
                        name=c5_title.strip(),
                        carbs_g=float(c5_carbs),
                        gi_tier=gi_short,
                        is_dual_wave=(c5_gi_code == "EXTENDED_DUAL"),
                        meal_period=c5_period,
                        category=c5_period,
                    )
                _save_c5_metabolic_log(
                    carbs_g=float(c5_carbs),
                    novo_u=float(c5_novo),
                    gi_code=c5_gi_code,
                    meal_period_lbl=c5_period,
                    ev_utc_naive=ev_utc_naive,
                    food_title=c5_title.strip(),
                    picked_ids=picked_ids,
                )
                st.session_state["c5_log_novo_u"] = 0.0
                st.cache_data.clear()
                st.success(f"✅ Logged {c5_period}: {c5_carbs:.0f} g carbs + {c5_novo:.1f} U NovoRapid.")
                st.rerun()


def _infer_period_from_aest_hour(hr: int) -> str:
    if 5 <= hr < 11:
        return "Breakfast"
    if 11 <= hr < 16:
        return "Lunch"
    if 16 <= hr < 22:
        return "Dinner"
    return "Snack"


def _render_interactive_metabolic_events_editor(
    SessionLocal: Any,
    active_tenant: Optional[str],
    start_aest: datetime,
    end_aest: datetime,
) -> None:
    """Interactive inline editor, Meal Period tagger, historical backfill & batch delete for `metabolic_events`."""
    import hashlib
    import json as _json
    import re as _re
    from zoneinfo import ZoneInfo
    from sqlalchemy import text

    if SessionLocal is None:
        st.info("Database session unavailable for editing.")
        return

    aest_tz = ZoneInfo("Australia/Brisbane")
    start_utc_naive = (start_aest - timedelta(minutes=5)).astimezone(timezone.utc).replace(tzinfo=None)
    end_utc_naive = (end_aest + timedelta(hours=2)).astimezone(timezone.utc).replace(tzinfo=None)

    with SessionLocal() as db:
        params: Dict[str, Any] = {"s_utc": start_utc_naive, "e_utc": end_utc_naive}
        tenant_clause = ""
        if active_tenant:
            tenant_clause = "AND (tenant_id = :tid OR tenant_id IS NULL)"
            params["tid"] = active_tenant
        rows = db.execute(
            text(
                f"""
                SELECT id, timestamp, event_type, carbs_g, glycemic_index_class,
                       insulin_brand, insulin_kind, insulin_units, notes, metadata_json
                FROM metabolic_events
                WHERE timestamp >= :s_utc AND timestamp <= :e_utc
                {tenant_clause}
                ORDER BY timestamp DESC, id DESC
                LIMIT 250
                """
            ),
            params,
        ).mappings().all()

    edit_records = []
    orig_by_id: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        rid = int(r["id"])
        ts_utc = r["timestamp"].replace(tzinfo=timezone.utc)
        dt_aest = ts_utc.astimezone(aest_tz)
        ts_aest_str = dt_aest.strftime("%Y-%m-%d %H:%M")

        meta_raw = r.get("metadata_json")
        meta_dict = meta_raw if isinstance(meta_raw, dict) else {}
        notes_raw = str(r["notes"] or "")
        m_p = _re.match(r"^\[(Breakfast|Lunch|Dinner|Snack)\]\s*", notes_raw, flags=_re.I)
        period_val = (
            meta_dict.get("meal_period")
            or (m_p.group(1).title() if m_p else None)
            or _infer_period_from_aest_hour(dt_aest.hour)
        )
        if period_val not in ("Breakfast", "Lunch", "Dinner", "Snack"):
            period_val = _infer_period_from_aest_hour(dt_aest.hour)

        rec = {
            "id": rid,
            "Delete": False,
            "Time (AEST)": ts_aest_str,
            "Meal Period": period_val,
            "Type": str(r["event_type"] or "MEAL"),
            "Carbs (g)": float(r["carbs_g"]) if r["carbs_g"] is not None else 0.0,
            "GI Class": str(r["glycemic_index_class"] or "MEDIUM_GI"),
            "Insulin Brand": str(r["insulin_brand"] or "NONE").upper(),
            "Units (U)": float(r["insulin_units"]) if r["insulin_units"] is not None else 0.0,
            "Notes": notes_raw,
        }
        edit_records.append(rec)
        orig_by_id[rid] = rec.copy()

    df_edit_in = pd.DataFrame(
        edit_records,
        columns=[
            "id",
            "Delete",
            "Time (AEST)",
            "Meal Period",
            "Type",
            "Carbs (g)",
            "GI Class",
            "Insulin Brand",
            "Units (U)",
            "Notes",
        ],
    )

    st.caption(
        "✏️ **Inline Edit / Add / Delete:** Double-click any cell to edit time (`YYYY-MM-DD HH:MM` AEST), **Meal Period** (*Breakfast, Lunch, Dinner, Snack*), carbs, GI, insulin brand, units, or notes. "
        "Use the bottom `+` row to backfill a missed entry, or tick **🗑️ Delete** to remove rows, then click **💾 Save Event Changes**."
    )

    edited_df = st.data_editor(
        df_edit_in,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key="lb_c5_metabolic_events_data_editor_v2",
        disabled=["id"],
        column_config={
            "id": st.column_config.NumberColumn("ID", width="small"),
            "Delete": st.column_config.CheckboxColumn("🗑️ Delete", width="small", default=False),
            "Time (AEST)": st.column_config.TextColumn("Time (AEST)", width="medium"),
            "Meal Period": st.column_config.SelectboxColumn(
                "Meal Period",
                options=["Breakfast", "Lunch", "Dinner", "Snack"],
                width="small",
            ),
            "Type": st.column_config.SelectboxColumn(
                "Event Type",
                options=["MEAL", "INSULIN_LOG"],
                required=True,
                width="small",
            ),
            "Carbs (g)": st.column_config.NumberColumn("Carbs (g)", min_value=0.0, max_value=400.0, step=1.0, format="%.0f", width="small"),
            "GI Class": st.column_config.SelectboxColumn(
                "Digestion / GI",
                options=["MEDIUM_GI", "HIGH_GI", "LOW_GI", "EXTENDED_DUAL"],
                width="medium",
            ),
            "Insulin Brand": st.column_config.SelectboxColumn(
                "Insulin Brand",
                options=["NONE", "NOVORAPID", "TOUJEO", "LEVEMIR"],
                width="small",
            ),
            "Units (U)": st.column_config.NumberColumn("Units (U)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f", width="small"),
            "Notes": st.column_config.TextColumn("Notes", width="large"),
        },
    )

    def _parse_aest_to_utc_naive(val_str: Any) -> datetime:
        s = str(val_str or "").strip()
        if not s or s.lower() in ("none", "nan"):
            return datetime.now(timezone.utc).replace(tzinfo=None)
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"):
            try:
                dt_local = datetime.strptime(s, fmt).replace(tzinfo=aest_tz)
                return dt_local.astimezone(timezone.utc).replace(tzinfo=None)
            except ValueError:
                continue
        parsed = pd.to_datetime(s, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Unrecognized AEST timestamp '{s}' (use YYYY-MM-DD HH:MM)")
        dt_py = parsed.to_pydatetime()
        if dt_py.tzinfo is None:
            dt_py = dt_py.replace(tzinfo=aest_tz)
        return dt_py.astimezone(timezone.utc).replace(tzinfo=None)

    if st.button("💾 Save Event Changes to Database", type="primary", key="lb_c5_btn_save_events_editor_v2"):
        n_upd, n_ins, n_del = 0, 0, 0
        try:
            with SessionLocal() as db:
                seen_ids = set()
                for _, row in edited_df.iterrows():
                    raw_id = row.get("id")
                    has_id = pd.notna(raw_id) and str(raw_id).strip() != ""
                    is_del = bool(row.get("Delete", False))

                    if has_id:
                        rid = int(raw_id)
                        seen_ids.add(rid)
                        if is_del:
                            db.execute(text("DELETE FROM metabolic_events WHERE id = :id"), {"id": rid})
                            n_del += 1
                            continue

                        cur_norm = {
                            "Time (AEST)": str(row.get("Time (AEST)") or "").strip(),
                            "Meal Period": str(row.get("Meal Period") or "Snack").strip(),
                            "Type": str(row.get("Type") or "MEAL").strip(),
                            "Carbs (g)": float(row.get("Carbs (g)") or 0.0) if pd.notna(row.get("Carbs (g)")) else 0.0,
                            "GI Class": str(row.get("GI Class") or "MEDIUM_GI").strip(),
                            "Insulin Brand": str(row.get("Insulin Brand") or "NONE").strip().upper(),
                            "Units (U)": float(row.get("Units (U)") or 0.0) if pd.notna(row.get("Units (U)")) else 0.0,
                            "Notes": str(row.get("Notes") or "").strip(),
                        }
                        orig = orig_by_id.get(rid)
                        if orig and all(
                            (abs(cur_norm[k] - orig[k]) < 1e-6 if isinstance(cur_norm[k], float) else cur_norm[k] == orig[k])
                            for k in cur_norm
                        ):
                            continue

                        ts_utc_naive = _parse_aest_to_utc_naive(cur_norm["Time (AEST)"])
                        brand_val = None if cur_norm["Insulin Brand"] == "NONE" else cur_norm["Insulin Brand"]
                        kind_val = (
                            None
                            if brand_val is None
                            else ("BASAL" if brand_val in ("TOUJEO", "LEVEMIR") else "RAPID")
                        )
                        carbs_db = cur_norm["Carbs (g)"] if cur_norm["Carbs (g)"] > 0 else None
                        gi_db = cur_norm["GI Class"] if carbs_db is not None else None
                        units_db = cur_norm["Units (U)"] if cur_norm["Units (U)"] > 0 else None
                        clean_note = _re.sub(r"^\[(Breakfast|Lunch|Dinner|Snack)\]\s*", "", cur_norm["Notes"], flags=_re.I)
                        tagged_note = f"[{cur_norm['Meal Period']}] {clean_note}".strip()

                        db.execute(
                            text(
                                """
                                UPDATE metabolic_events
                                SET timestamp = :ts,
                                    event_type = :etype,
                                    carbs_g = :carbs,
                                    glycemic_index_class = :gi,
                                    insulin_brand = :brand,
                                    insulin_kind = :kind,
                                    insulin_units = :units,
                                    notes = :notes,
                                    metadata_json = :meta
                                WHERE id = :id
                                """
                            ),
                            {
                                "ts": ts_utc_naive,
                                "etype": cur_norm["Type"],
                                "carbs": carbs_db,
                                "gi": gi_db,
                                "brand": brand_val,
                                "kind": kind_val,
                                "units": units_db,
                                "notes": tagged_note,
                                "meta": _json.dumps({"meal_period": cur_norm["Meal Period"]}),
                                "id": rid,
                            },
                        )
                        n_upd += 1
                    else:
                        if is_del:
                            continue
                        carbs_v = float(row.get("Carbs (g)") or 0.0) if pd.notna(row.get("Carbs (g)")) else 0.0
                        units_v = float(row.get("Units (U)") or 0.0) if pd.notna(row.get("Units (U)")) else 0.0
                        notes_v = str(row.get("Notes") or "").strip()
                        if carbs_v <= 0 and units_v <= 0 and not notes_v:
                            continue
                        ts_utc_naive = _parse_aest_to_utc_naive(row.get("Time (AEST)"))
                        mp_v = str(row.get("Meal Period") or "Lunch").strip()
                        etype_v = str(row.get("Type") or ("MEAL" if carbs_v > 0 else "INSULIN_LOG")).strip()
                        brand_raw = str(row.get("Insulin Brand") or ("NOVORAPID" if units_v > 0 else "NONE")).upper()
                        brand_val = None if brand_raw == "NONE" else brand_raw
                        kind_val = (
                            None
                            if brand_val is None
                            else ("BASAL" if brand_val in ("TOUJEO", "LEVEMIR") else "RAPID")
                        )
                        gi_val = str(row.get("GI Class") or "MEDIUM_GI") if carbs_v > 0 else None
                        prefix = "MEAL-" if etype_v == "MEAL" else f"{brand_val or 'INS'}-"
                        uid_new = prefix + hashlib.sha1(f"{ts_utc_naive.isoformat()}|{carbs_v}|{units_v}|{n_ins}".encode()).hexdigest()[:10]
                        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
                        tagged_note = f"[{mp_v}] {notes_v or 'Added via Console 5 Logbook Editor'}".strip()

                        db.execute(
                            text(
                                """
                                INSERT INTO metabolic_events (
                                    event_uid, tenant_id, project_id, timestamp, event_type,
                                    duration_minutes, carbs_g, glycemic_index_class,
                                    insulin_units, insulin_kind, insulin_brand,
                                    notes, metadata_json, data_origin, created_at
                                ) VALUES (
                                    :uid, :tid, 'DEMO-PRJ-01', :ts, :etype,
                                    0.0, :carbs, :gi,
                                    :units, :kind, :brand,
                                    :notes, :meta, 'MANUAL', :cat
                                )
                                """
                            ),
                            {
                                "uid": uid_new,
                                "tid": active_tenant or "DEMO-ORG",
                                "ts": ts_utc_naive,
                                "etype": etype_v,
                                "carbs": carbs_v if carbs_v > 0 else None,
                                "gi": gi_val,
                                "units": units_v if units_v > 0 else None,
                                "kind": kind_val,
                                "brand": brand_val,
                                "notes": tagged_note,
                                "meta": _json.dumps({"meal_period": mp_v}),
                                "cat": now_naive,
                            },
                        )
                        n_ins += 1

                removed_via_grid = set(orig_by_id.keys()) - seen_ids
                for rem_id in removed_via_grid:
                    db.execute(text("DELETE FROM metabolic_events WHERE id = :id"), {"id": rem_id})
                    n_del += 1

                db.commit()

            st.cache_data.clear()
            st.success(f"✅ Saved event changes ({n_upd} updated, {n_ins} added, {n_del} deleted).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save event changes: {exc}")


def _render_interactive_meal_catalog_editor(SessionLocal: Any) -> None:
    """
    Full interactive Food & Drink Library manager (`meal_catalog`) inside Console 5:
      - Quick Add Food / Drink bar with Meal Period (Breakfast / Lunch / Dinner / Snack) & Category
      - Filter by Meal Period or Drinks & Rescue / Combos + instant text search
      - Inline cell editing + multi-row checkbox delete (or grid row delete)
    """
    from zoneinfo import ZoneInfo
    from sqlalchemy import text
    from app.dashboard.meal_catalog import ensure_meal_catalog_table, upsert_meal_in_catalog

    if SessionLocal is None:
        st.info("Database session unavailable.")
        return

    aest_tz = ZoneInfo("Australia/Brisbane")
    ensure_meal_catalog_table()

    # A. Quick-Add New Food or Drink Bar
    with st.expander("➕ Quick-Add a New Food or Drink to Your Library", expanded=False):
        qa1, qa2, qa3, qa4, qa5, qa6 = st.columns([2.2, 1.15, 1.25, 0.9, 0.95, 0.85], gap="small")
        with qa1:
            qa_name = st.text_input(
                "Food or Drink Name",
                placeholder="e.g. Iced Oat Latte or Grilled Salmon & Rice",
                key="lb_c5_qa_food_name",
            )
        with qa2:
            qa_period = st.selectbox(
                "Meal Period",
                options=["Breakfast", "Lunch", "Dinner", "Snack"],
                index=1,
                key="lb_c5_qa_period",
                help="Which period you normally have this food or drink (Breakfast, Lunch, Dinner, or Snack)",
            )
        with qa3:
            qa_cat_choice = st.selectbox(
                "Item Type",
                options=["Same as Meal Period", "Drinks & Rescue", "Combos"],
                index=0,
                key="lb_c5_qa_cat",
            )
        with qa4:
            qa_carbs = st.number_input(
                "Carbs (g)",
                min_value=0.0,
                max_value=350.0,
                value=30.0,
                step=5.0,
                key="lb_c5_qa_carbs",
            )
        with qa5:
            qa_gi = st.selectbox("Digestion (GI)", options=["LOW", "MEDIUM", "HIGH"], index=1, key="lb_c5_qa_gi")
        with qa6:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            qa_dual = st.checkbox("🍕 High-Fat", value=False, key="lb_c5_qa_dual")

        if st.button("➕ Add Food / Drink to Library", type="primary", key="lb_c5_qa_submit"):
            if not qa_name.strip():
                st.warning("Enter a food or drink name first.")
            else:
                final_cat = qa_period if qa_cat_choice == "Same as Meal Period" else qa_cat_choice
                upsert_meal_in_catalog(
                    name=qa_name.strip(),
                    carbs_g=float(qa_carbs),
                    gi_tier=qa_gi,
                    is_dual_wave=bool(qa_dual),
                    meal_period=qa_period,
                    category=final_cat,
                )
                st.cache_data.clear()
                st.success(f"✅ Added **{qa_name.strip()}** ({qa_carbs:.0f} g · {qa_period}) to your Food & Drink Library.")
                st.rerun()

    # B. Load Catalog from PostgreSQL
    with SessionLocal() as db:
        rows = db.execute(
            text(
                """
                SELECT id, name, meal_period, category, carbs_g, gi_tier,
                       is_dual_wave, usage_count, last_used_utc
                FROM meal_catalog
                ORDER BY
                    CASE meal_period
                        WHEN 'Breakfast' THEN 1
                        WHEN 'Lunch' THEN 2
                        WHEN 'Dinner' THEN 3
                        WHEN 'Snack' THEN 4
                        ELSE 5
                    END,
                    usage_count DESC,
                    name ASC
                """
            )
        ).mappings().all()

    # C. Filter by Meal Period / Drinks & Search
    fc1, fc2 = st.columns([2.5, 1.3], gap="medium")
    with fc1:
        period_filter = st.radio(
            "Filter by Meal Period or Type",
            options=["All", "Breakfast", "Lunch", "Dinner", "Snack", "Drinks & Rescue", "Combos"],
            index=0,
            horizontal=True,
            key="lb_c5_food_period_filter",
        )
    with fc2:
        food_search = st.text_input(
            "Search food or drink",
            value="",
            placeholder="🔍 e.g. coffee, toast, pasta, 30...",
            key="lb_c5_food_search_q",
        )

    cat_records = []
    orig_by_id: Dict[int, Dict[str, Any]] = {}
    q_low = food_search.strip().lower()

    for r in rows:
        mid = int(r["id"])
        nm = str(r["name"] or "")
        mp = str(r["meal_period"] or "Snack")
        cat = str(r["category"] or mp)
        cg = float(r["carbs_g"] or 0.0)
        gi = str(r["gi_tier"] or "MEDIUM").upper()
        dw = bool(r["is_dual_wave"])
        uc = int(r["usage_count"] or 0)
        lu_raw = r["last_used_utc"]
        if lu_raw is not None:
            lu_utc = lu_raw.replace(tzinfo=timezone.utc) if getattr(lu_raw, "tzinfo", None) is None else lu_raw.astimezone(timezone.utc)
            lu_str = lu_utc.astimezone(aest_tz).strftime("%d %b %Y %I:%M %p")
        else:
            lu_str = "Never logged yet"

        if period_filter != "All":
            if period_filter in ("Drinks & Rescue", "Combos"):
                if cat != period_filter:
                    continue
            else:
                if mp != period_filter and cat != period_filter:
                    continue

        if q_low:
            haystack = f"{nm} {mp} {cat} {cg:.0f}g {gi}".lower()
            if q_low not in haystack:
                continue

        rec = {
            "id": mid,
            "Delete": False,
            "Food or Drink": nm,
            "Meal Period": mp if mp in ("Breakfast", "Lunch", "Dinner", "Snack") else "Snack",
            "Category": cat if cat in ("Breakfast", "Lunch", "Dinner", "Snack", "Drinks & Rescue", "Combos") else mp,
            "Carbs (g)": cg,
            "GI Tier": gi if gi in ("LOW", "MEDIUM", "HIGH") else "MEDIUM",
            "High-Fat Tail (🍕)": dw,
            "Times Had (★)": uc,
            "Last Had (AEST)": lu_str,
        }
        cat_records.append(rec)
        orig_by_id[mid] = rec.copy()

    st.caption(
        f"Showing **{len(cat_records)}** of **{len(rows)}** saved foods & drinks. "
        "Double-click any cell to edit its **name**, **Meal Period** (*Breakfast, Lunch, Dinner, Snack*), **Category** (*Drinks & Rescue, Combos*), **carbs**, or **GI**. "
        "Tick **🗑️ Delete** on any row(s) to delete them, or click the bottom `+` row to add directly inside the table."
    )

    df_cat_in = pd.DataFrame(
        cat_records,
        columns=[
            "id",
            "Delete",
            "Food or Drink",
            "Meal Period",
            "Category",
            "Carbs (g)",
            "GI Tier",
            "High-Fat Tail (🍕)",
            "Times Had (★)",
            "Last Had (AEST)",
        ],
    )

    edited_cat = st.data_editor(
        df_cat_in,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key="lb_c5_meal_catalog_data_editor_v3",
        disabled=["id", "Last Had (AEST)"],
        column_config={
            "id": st.column_config.NumberColumn("ID", width="small"),
            "Delete": st.column_config.CheckboxColumn("🗑️ Delete", width="small", default=False),
            "Food or Drink": st.column_config.TextColumn("Food or Drink Name", width="large", required=True),
            "Meal Period": st.column_config.SelectboxColumn(
                "Meal Period",
                options=["Breakfast", "Lunch", "Dinner", "Snack"],
                required=True,
                width="small",
                help="Which period you have this food or drink (Breakfast, Lunch, Dinner, or Snack)",
            ),
            "Category": st.column_config.SelectboxColumn(
                "Category / Type",
                options=["Breakfast", "Lunch", "Dinner", "Snack", "Drinks & Rescue", "Combos"],
                required=True,
                width="medium",
            ),
            "Carbs (g)": st.column_config.NumberColumn(
                "Carbs (g)", min_value=0.0, max_value=350.0, step=1.0, format="%.0f", width="small"
            ),
            "GI Tier": st.column_config.SelectboxColumn(
                "Digestion (GI)", options=["LOW", "MEDIUM", "HIGH"], required=True, width="small"
            ),
            "High-Fat Tail (🍕)": st.column_config.CheckboxColumn("🍕 High-Fat", width="small", default=False),
            "Times Had (★)": st.column_config.NumberColumn("★ Times Had", min_value=0, max_value=9999, step=1, width="small"),
            "Last Had (AEST)": st.column_config.TextColumn("Last Had (AEST)", width="medium"),
        },
    )

    if st.button("💾 Save Food & Drink Library Changes", type="primary", key="lb_c5_btn_save_meal_catalog_v3"):
        n_upd, n_ins, n_del = 0, 0, 0
        try:
            with SessionLocal() as db:
                seen_ids = set()
                now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
                for _, row in edited_cat.iterrows():
                    raw_id = row.get("id")
                    has_id = pd.notna(raw_id) and str(raw_id).strip() != ""
                    is_del = bool(row.get("Delete", False))
                    nm = str(row.get("Food or Drink") or "").strip()

                    if has_id:
                        mid = int(raw_id)
                        seen_ids.add(mid)
                        if is_del:
                            db.execute(text("DELETE FROM meal_catalog WHERE id = :id"), {"id": mid})
                            n_del += 1
                            continue
                        if not nm:
                            continue

                        mp_v = str(row.get("Meal Period") or "Snack").strip()
                        cat_v = str(row.get("Category") or mp_v).strip()
                        cur_norm = {
                            "Food or Drink": nm,
                            "Meal Period": mp_v,
                            "Category": cat_v,
                            "Carbs (g)": float(row.get("Carbs (g)") or 0.0) if pd.notna(row.get("Carbs (g)")) else 0.0,
                            "GI Tier": str(row.get("GI Tier") or "MEDIUM").strip().upper(),
                            "High-Fat Tail (🍕)": bool(row.get("High-Fat Tail (🍕)", False)),
                            "Times Had (★)": int(row.get("Times Had (★)") or 0) if pd.notna(row.get("Times Had (★)")) else 0,
                        }
                        orig = orig_by_id.get(mid)
                        if orig and all(
                            (abs(cur_norm[k] - orig[k]) < 1e-6 if isinstance(cur_norm[k], float) else cur_norm[k] == orig[k])
                            for k in cur_norm
                        ):
                            continue

                        db.execute(
                            text(
                                """
                                UPDATE meal_catalog
                                SET name = :nm,
                                    meal_period = :mp,
                                    category = :cat,
                                    carbs_g = :cg,
                                    gi_tier = :gi,
                                    is_dual_wave = :dw,
                                    usage_count = :uc
                                WHERE id = :id
                                """
                            ),
                            {
                                "nm": cur_norm["Food or Drink"],
                                "mp": cur_norm["Meal Period"],
                                "cat": cur_norm["Category"],
                                "cg": cur_norm["Carbs (g)"],
                                "gi": cur_norm["GI Tier"],
                                "dw": cur_norm["High-Fat Tail (🍕)"],
                                "uc": cur_norm["Times Had (★)"],
                                "id": mid,
                            },
                        )
                        n_upd += 1
                    else:
                        if is_del or not nm:
                            continue
                        default_mp = (
                            period_filter
                            if period_filter in ("Breakfast", "Lunch", "Dinner", "Snack")
                            else "Lunch"
                        )
                        mp_v = str(row.get("Meal Period") or default_mp).strip()
                        default_cat = (
                            period_filter
                            if period_filter in ("Drinks & Rescue", "Combos")
                            else mp_v
                        )
                        cat_v = str(row.get("Category") or default_cat).strip()
                        cg_v = float(row.get("Carbs (g)") or 30.0) if pd.notna(row.get("Carbs (g)")) else 30.0
                        gi_v = str(row.get("GI Tier") or "MEDIUM").strip().upper()
                        dw_v = bool(row.get("High-Fat Tail (🍕)", False))
                        uc_v = int(row.get("Times Had (★)") or 0) if pd.notna(row.get("Times Had (★)")) else 0

                        db.execute(
                            text(
                                """
                                INSERT INTO meal_catalog (
                                    name, carbs_g, gi_tier, is_dual_wave, meal_period,
                                    usage_count, created_utc, category
                                ) VALUES (
                                    :nm, :cg, :gi, :dw, :mp,
                                    :uc, :cutc, :cat
                                )
                                """
                            ),
                            {
                                "nm": nm,
                                "cg": cg_v,
                                "gi": gi_v,
                                "dw": dw_v,
                                "mp": mp_v,
                                "uc": uc_v,
                                "cutc": now_naive,
                                "cat": cat_v,
                            },
                        )
                        n_ins += 1

                removed_via_grid = set(orig_by_id.keys()) - seen_ids
                for rem_id in removed_via_grid:
                    db.execute(text("DELETE FROM meal_catalog WHERE id = :id"), {"id": rem_id})
                    n_del += 1

                db.commit()

            st.cache_data.clear()
            st.success(f"✅ Updated Food & Drink Library ({n_upd} edited, {n_ins} added, {n_del} deleted).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save Food & Drink Library changes: {exc}")


def render_human_centred_logbook_console5(
    cgm_df: Optional[pd.DataFrame],
    SessionLocal: Optional[Callable] = None,
    events_df: Optional[pd.DataFrame] = None,
    active_tenant: Optional[str] = None,
    local_scope: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Renders Console 5 ("Logbook & Telemetry Export") with Dual-Unit Event Context & Daily Rollups.
    """
    local_scope = local_scope or {}

    st.markdown(
        """
        <style>
        .lb-kpi-card {
            background: linear-gradient(180deg, #151c26 0%, #111720 100%);
            border: 1px solid #283240;
            border-radius: 12px;
            padding: 15px 18px 13px 18px;
            min-height: 154px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 10px;
        }
        .lb-kpi-eyebrow {
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.045em;
            text-transform: uppercase;
            color: #8b98a9;
            margin-bottom: 5px;
        }
        .lb-kpi-value {
            font-size: 1.62rem;
            font-weight: 800;
            color: #f0f6fc;
            line-height: 1.18;
            margin-bottom: 4px;
        }
        .lb-kpi-sub {
            font-size: 0.83rem;
            color: #8b949e;
            margin-bottom: 10px;
            line-height: 1.3;
        }
        .lb-kpi-spark {
            display: flex;
            justify-content: center;
            align-items: center;
            padding-top: 2px;
        }
        .lb-sim-banner {
            background: rgba(210, 153, 34, 0.14);
            border: 1px solid rgba(210, 153, 34, 0.55);
            border-radius: 10px;
            padding: 10px 14px;
            margin: 8px 0 12px 0;
            font-size: 0.90rem;
            color: #f0f6fc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. HEADER & TOP HORIZONTAL FILTER BAR
    st.markdown("## Logbook & Telemetry Export")
    st.caption(
        "Scannable Brisbane AEST meal, insulin, and dual-unit sensor history (`mmol/L` + `mg/dL`) with event-matched clinical review exports."
    )

    now_aest = datetime.now(timezone.utc).astimezone(AEST_TZ)

    f_col1, f_col2, f_col3 = st.columns([1.35, 1.25, 1.4], gap="medium")
    with f_col1:
        range_preset = st.selectbox(
            "Date Range",
            options=["Last 24 Hours", "Last 7 Days", "Last 14 Days", "Last 30 Days", "All History", "Custom Range"],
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
            help="Keep on 'Real Only' for personal records or clinical sharing so synthetic What-If rows remain excluded.",
        )

    start_aest: Optional[datetime] = None
    end_aest: Optional[datetime] = now_aest + timedelta(minutes=10)

    if range_preset == "Last 24 Hours":
        start_aest = now_aest - timedelta(hours=24)
    elif range_preset == "Last 7 Days":
        start_aest = now_aest - timedelta(days=7)
    elif range_preset == "Last 14 Days":
        start_aest = now_aest - timedelta(days=14)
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

    include_sim = src_choice == "Include Simulated"

    cgm_export_df, cgm_disp_df, cgm_metrics = prepare_cgm_export_and_display(
        cgm_df=cgm_df,
        start_aest=start_aest,
        end_aest=end_aest,
        include_simulated=include_sim,
    )

    if include_sim:
        st.markdown(
            f"""
            <div class="lb-sim-banner" role="alert">
                🧪 <strong>Simulated Research Data Included:</strong>
                This view currently allows synthetic What-If rows ({cgm_metrics.get('sim_count', 0):,} simulated CGM row(s) in window).
                Switch <strong>Data Source</strong> back to <strong>Real Only</strong> before exporting files for clinical review.
            </div>
            """,
            unsafe_allow_html=True,
        )

    raw_ev_df = _fetch_raw_events_df(
        SessionLocal=SessionLocal,
        fallback_events_df=events_df,
        active_tenant=active_tenant,
    )
    ev_export_all, unified_all_df, total_paired_logs = pair_and_format_metabolic_events(
        raw_events_df=raw_ev_df,
        start_aest=start_aest,
        end_aest=end_aest,
        event_category_filter="All",
        merge_co_logged=True,
        cgm_context_df=cgm_export_df,
    )

    # Calculate active window days for human-meaningful daily averages
    if start_aest is not None and end_aest is not None:
        active_days = max(1.0, min((now_aest - start_aest).total_seconds(), (end_aest - start_aest).total_seconds()) / 86400.0)
    elif not cgm_export_df.empty and "local_aest" in cgm_export_df.columns:
        _dts = pd.to_datetime(cgm_export_df["local_aest"], errors="coerce").dropna()
        active_days = max(1.0, (_dts.max() - _dts.min()).total_seconds() / 86400.0) if len(_dts) > 1 else 1.0
    else:
        active_days = 1.0

    tot_carbs = float(unified_all_df["_carbs_num"].sum()) if (not unified_all_df.empty and "_carbs_num" in unified_all_df.columns) else 0.0
    tot_rapid = float(unified_all_df["_rapid_u"].sum()) if (not unified_all_df.empty and "_rapid_u" in unified_all_df.columns) else 0.0

    # 2. HUMAN-CENTRED 4-CARD SUMMARY STRIP (Console 2 Dark-Navy Style + Chronological SVG Sparklines)
    spark_glucose: List[float] = [0.0, 0.0]
    spark_tir: List[float] = [0.0, 0.0]
    spark_density: List[float] = [0.0, 0.0]
    active_span_txt = "No sensor readings"

    if not cgm_export_df.empty and "local_aest" in cgm_export_df.columns and "glucose_mmol" in cgm_export_df.columns:
        _sc = pd.DataFrame(
            {
                "dt": pd.to_datetime(cgm_export_df["local_aest"], errors="coerce"),
                "g": pd.to_numeric(cgm_export_df["glucose_mmol"], errors="coerce"),
            }
        ).dropna().sort_values("dt", ascending=True)

        if not _sc.empty:
            spark_glucose = _sc["g"].tolist()
            span_hrs = max(0.1, (_sc["dt"].iloc[-1] - _sc["dt"].iloc[0]).total_seconds() / 3600.0)
            span_lbl = f"{span_hrs:.1f}h span" if span_hrs < 48.0 else f"{span_hrs / 24.0:.1f}d active span"
            active_span_txt = f"{cgm_metrics['valid_pct']:.0f}% valid · {span_lbl}"

            # Adaptive chronological buckets (up to 60 bins) for smooth in-band % and capture-density sparklines
            n_bins = min(60, max(12, int(round(span_hrs * 2))))
            _sc["bin"] = pd.cut(_sc["dt"].astype("int64"), bins=n_bins, labels=False)
            grp_b = _sc.groupby("bin")["g"]
            spark_tir = [float(((s >= 3.9) & (s <= 10.0)).mean() * 100.0) for _, s in grp_b]
            counts_by_bin = _sc.groupby("bin").size().reindex(range(n_bins), fill_value=0)
            spark_density = counts_by_bin.astype(float).tolist()

    spark_events: List[float] = [0.0, 0.0]
    ev_logged_days = active_days
    if not unified_all_df.empty and "_aest_dt" in unified_all_df.columns:
        _se = unified_all_df.copy()
        _se["_dt_clean"] = pd.to_datetime(_se["_aest_dt"], errors="coerce")
        _se = _se.dropna(subset=["_dt_clean"]).sort_values("_dt_clean", ascending=True)
        if not _se.empty:
            distinct_ev_days = max(1, _se["_dt_clean"].dt.date.nunique())
            ev_span_days = max(1.0, (_se["_dt_clean"].iloc[-1] - _se["_dt_clean"].iloc[0]).total_seconds() / 86400.0)
            ev_logged_days = max(float(distinct_ev_days), ev_span_days)
            n_ebins = min(48, max(10, int(round(ev_logged_days * 6))))
            _se["load"] = _se["_carbs_num"].astype(float) + (_se["_rapid_u"].astype(float) * 8.0) + (_se["_basal_u"].astype(float) * 2.0)
            _se["ebin"] = pd.cut(_se["_dt_clean"].astype("int64"), bins=n_ebins, labels=False)
            ev_series = _se.groupby("ebin")["load"].sum().reindex(range(n_ebins), fill_value=0.0)
            spark_events = ev_series.astype(float).tolist()

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        med_v = cgm_metrics.get("median_mmol")
        if med_v is not None:
            med_mgdl = int(round(med_v * MMOL_TO_MGDL))
            _render_c5_summary_card(
                eyebrow="MEDIAN GLUCOSE (IQR)",
                value_str=f"{med_v:.1f} mmol/L",
                sub_str=f"{med_mgdl} mg/dL · IQR {cgm_metrics['iqr_low_mmol']:.1f}–{cgm_metrics['iqr_high_mmol']:.1f}",
                spark_vals=spark_glucose,
                stroke_hex="#58a6ff",
                tooltip="Robust median and 25th–75th percentile interquartile range across the selected window.",
            )
        else:
            _render_c5_summary_card("MEDIAN GLUCOSE (IQR)", "—", "No readings in window", [0.0, 0.0], "#58a6ff")

    with m2:
        tir_v = cgm_metrics.get("tir_pct")
        if tir_v is not None:
            tbr_v = cgm_metrics.get("tbr_pct") or 0.0
            tar_v = cgm_metrics.get("tar_pct") or 0.0
            _render_c5_summary_card(
                eyebrow="IN 3.9–10.0 BAND",
                value_str=f"{tir_v:.1f}%",
                sub_str=f"Below 3.9: {tbr_v:.1f}% · Above 10.0: {tar_v:.1f}%",
                spark_vals=spark_tir,
                stroke_hex="#3fb950",
                tooltip="Share of filtered sensor readings inside the 3.9–10.0 mmol/L (70–180 mg/dL) reference band.",
            )
        else:
            _render_c5_summary_card("IN 3.9–10.0 BAND", "—", "No readings in window", [0.0, 0.0], "#3fb950")

    with m3:
        _render_c5_summary_card(
            eyebrow="SENSOR READINGS",
            value_str=f"{cgm_metrics['total_readings']:,}",
            sub_str=active_span_txt,
            spark_vals=spark_density,
            stroke_hex="#d2a8ff",
            tooltip="Filtered sensor reading count, sensor quality pass rate, and active telemetry time span.",
        )

    with m4:
        ev_sub = (
            f"Avg {tot_carbs / ev_logged_days:.0f} g carbs & {tot_rapid / ev_logged_days:.1f} U rapid/day"
            if total_paired_logs > 0
            else "No meals or insulin logged"
        )
        _render_c5_summary_card(
            eyebrow="LOGGED EVENTS",
            value_str=f"{total_paired_logs:,}",
            sub_str=ev_sub,
            spark_vals=spark_events,
            stroke_hex="#e3b341",
            tooltip="Unified meal, rapid bolus, and basal entries with daily averages across active logged days.",
        )

    # Build Event-Matched Clinical Review Export DataFrame (Dual-Unit Sensor @ Event + +2h Post-Event)
    if not unified_all_df.empty:
        matched_export_df = pd.DataFrame(
            {
                "time_aest": pd.to_datetime(unified_all_df["_aest_dt"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_utc": unified_all_df["UTC Timestamp"].str.replace(" UTC", "", regex=False),
                "event_category": unified_all_df["Event"].str.replace(r"^[^\w]+", "", regex=True).str.strip(),
                "insulin": unified_all_df["Insulin (Brand & Units)"],
                "carbs_g": unified_all_df["_carbs_num"].round(1),
                "gi_class": unified_all_df["GI Class"],
                "sensor_at_event_mmol": unified_all_df["_g_at_mmol"],
                "sensor_at_event_mgdl": unified_all_df["_g_at_mgdl"],
                "sensor_plus_2h_mmol": unified_all_df["_g_2h_mmol"],
                "sensor_plus_2h_mgdl": unified_all_df["_g_2h_mgdl"],
                "delta_2h_mmol": (
                    pd.to_numeric(unified_all_df["_g_2h_mmol"], errors="coerce")
                    - pd.to_numeric(unified_all_df["_g_at_mmol"], errors="coerce")
                ).round(2),
                "notes": unified_all_df["Notes"],
                "cgm_source_mode": "INCLUDE_SIMULATED" if include_sim else "REAL_ONLY",
            }
        )
    else:
        matched_export_df = pd.DataFrame(
            columns=[
                "time_aest",
                "timestamp_utc",
                "event_category",
                "insulin",
                "carbs_g",
                "gi_class",
                "sensor_at_event_mmol",
                "sensor_at_event_mgdl",
                "sensor_plus_2h_mmol",
                "sensor_plus_2h_mgdl",
                "delta_2h_mmol",
                "notes",
                "cgm_source_mode",
            ]
        )

    # 3. DEDICATED DUAL-UNIT EXPORT BAR (3 EXPORTS)
    file_stamp = now_aest.strftime("%Y%m%d_%H%M_AEST")
    src_tag = "with_sim" if include_sim else "real_only"
    with st.container(border=True):
        ex_c1, ex_c2, ex_c3 = st.columns(3, gap="medium")
        with ex_c1:
            cgm_csv_bytes = (
                cgm_export_df.to_csv(index=False).encode("utf-8")
                if not cgm_export_df.empty
                else b"local_aest,timestamp,glucose_mmol,glucose_mgdl\n"
            )
            st.download_button(
                label=f"📥 CGM Telemetry CSV (Dual-Unit) [{len(cgm_export_df):,}]",
                data=cgm_csv_bytes,
                file_name=f"physion_cgm_dual_unit_{src_tag}_{file_stamp}.csv",
                mime="text/csv",
                width="stretch",
                disabled=cgm_export_df.empty,
                help="Full-precision technical CGM stream with Brisbane AEST, UTC, mmol/L, mg/dL, Kalman, RoC, wear hours, serial, and quality.",
            )
        with ex_c2:
            ev_csv_bytes = (
                ev_export_all.to_csv(index=False).encode("utf-8")
                if not ev_export_all.empty
                else b"local_aest,timestamp_utc,event_type,insulin_brand,insulin_units,carbs_g,gi_class,notes\n"
            )
            st.download_button(
                label=f"📥 Raw Meals & Insulin CSV [{len(ev_export_all):,}]",
                data=ev_csv_bytes,
                file_name=f"physion_raw_events_{file_stamp}.csv",
                mime="text/csv",
                width="stretch",
                disabled=ev_export_all.empty,
                help="Unmerged raw MetabolicEventRecord rows in the selected window with both AEST and UTC timestamps.",
            )
        with ex_c3:
            matched_csv_bytes = matched_export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"🩺 Event-Matched Review CSV (Dual-Unit +2h) [{len(matched_export_df):,}]",
                data=matched_csv_bytes,
                file_name=f"physion_clinical_review_matched_{src_tag}_{file_stamp}.csv",
                mime="text/csv",
                width="stretch",
                disabled=matched_export_df.empty,
                help="Ready-to-share logbook joining each meal/bolus with nearest dual-unit sensor glucose at event time and +2 hours later.",
            )

    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your complete shareable diabetes record — combining summary scorecard tiles, one-click clinical CSV downloads (in both mmol/L and mg/dL), and detailed event tables below.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Use the <strong>date-range selector and CSV download buttons above</strong> when preparing for an endocrinologist or diabetes educator visit, then switch across the three tabs below to review paired meal outcomes, daily totals, or raw sensor readings.</div></div>", unsafe_allow_html=True)
    # 4. THREE SUB-TABS FOR PROGRESSIVE DISCLOSURE
    tab_logs, tab_catalog, tab_daily, tab_cgm = st.tabs(
        [
            "🍽️ Meals & Insulin Log (View, Edit & Delete)",
            "🍎 Food & Drink Library (Edit & Delete)",
            "📅 Daily Summary Rollup",
            "📈 CGM Telemetry Stream",
        ]
    )

    # TAB A — UNIFIED MEAL & INSULIN LOGBOOK WITH DUAL-UNIT SENSOR CONTEXT
    with tab_logs:
        st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Every logged meal and insulin dose automatically paired with your sensor glucose at the time of the event and 2 hours later.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Compare <strong>Sensor @ Event</strong> with <strong>+2h Glucose</strong> on each row to see how specific meals settled two hours after eating — ready to review yourself or export for your diabetes care team.</div></div>", unsafe_allow_html=True)
        f1, f2, f3, f4 = st.columns([1.55, 1.15, 1.15, 0.95], gap="small")
        with f1:
            ev_pill = st.radio(
                "Event type",
                options=["All", "Meals", "Bolus", "Basal"],
                index=0,
                horizontal=True,
                key="lb_c5_event_type_pills",
            )
        with f2:
            tod_filter = st.selectbox(
                "Time of day (AEST)",
                options=[
                    "All Hours",
                    "Morning (06:00–11:00)",
                    "Daytime (11:00–17:00)",
                    "Evening (17:00–22:00)",
                    "Overnight (22:00–06:00)",
                ],
                key="lb_c5_tod_filter",
            )
        with f3:
            search_q = st.text_input(
                "Quick search notes / brand / carbs",
                value="",
                placeholder="e.g. Toujeo, 30 g, dinner...",
                key="lb_c5_search_q",
            )
        with f4:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            show_raw_events = st.toggle(
                "Unmerged + UTC",
                value=False,
                key="lb_c5_raw_events_toggle",
                help="Off (default): pairs Meal + NovoRapid entries logged within ±1 minute. On: shows unmerged rows and UTC timestamps.",
            )

        _, disp_ev_filtered, _ = pair_and_format_metabolic_events(
            raw_events_df=raw_ev_df,
            start_aest=start_aest,
            end_aest=end_aest,
            event_category_filter=ev_pill,
            merge_co_logged=(not show_raw_events),
            cgm_context_df=cgm_export_df,
            time_of_day_filter=tod_filter,
            search_query=search_q,
        )

        if disp_ev_filtered.empty:
            st.info(f"No matching **{ev_pill.lower()}** entries found for **{range_preset}** ({tod_filter}).")
        else:
            ev_cols = [
                "Time (AEST)",
                "Event",
                "Insulin (Brand & Units)",
                "Carbs (g)",
                "GI Class",
                "Sensor @ Event",
                "+2h Glucose",
                "Notes",
            ]
            if show_raw_events:
                ev_cols.append("UTC Timestamp")

            st.dataframe(
                disp_ev_filtered[ev_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "Time (AEST)": st.column_config.TextColumn("Time (AEST)", width="small"),
                    "Event": st.column_config.TextColumn("Event", width="medium"),
                    "Insulin (Brand & Units)": st.column_config.TextColumn("Insulin", width="small"),
                    "Carbs (g)": st.column_config.TextColumn("Carbs", width="small"),
                    "GI Class": st.column_config.TextColumn("Absorption / GI", width="small"),
                    "Sensor @ Event": st.column_config.TextColumn(
                        "Sensor @ Event",
                        width="medium",
                        help="Nearest filtered CGM reading within ±15 minutes of the logged event in mmol/L and mg/dL.",
                    ),
                    "+2h Glucose": st.column_config.TextColumn(
                        "+2h Post-Event [Δ]",
                        width="medium",
                        help="Nearest filtered CGM reading 2 hours after the event (±20 min), with net mmol/L change in brackets.",
                    ),
                    "Notes": st.column_config.TextColumn("Notes", width="large"),
                    "UTC Timestamp": st.column_config.TextColumn("UTC Timestamp", width="medium"),
                },
            )

        with st.expander("✏️ Edit, Backfill or Delete Logged Meals & Insulin Entries", expanded=False):
            _render_interactive_metabolic_events_editor(
                SessionLocal=SessionLocal,
                active_tenant=active_tenant,
                start_aest=start_aest,
                end_aest=end_aest,
            )

    # TAB A2 — INTERACTIVE FOOD & DRINK LIBRARY (meal_catalog)
    with tab_catalog:
        st.markdown(
            '<div class="physion-reading-guide" style="background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); '
            'border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; '
            'font-size:0.93rem; line-height:1.55; color:#e6edf3;">'
            '<div style="margin-bottom:4px;"><strong style="color:#79c0ff;">💡 What this informs you about:</strong> '
            'Your complete personal library of foods, drinks, hypo treatments, and combos — including which Meal Period (Breakfast, Lunch, Dinner, or Snack) you normally have them in.</div>'
            '<div><strong style="color:#7ee787;">📖 How to use it:</strong> '
            'Filter by Meal Period or search at the top, double-click any cell in the table to edit its name, Meal Period, Category, Carbs, GI, or High-Fat Tail (🍕), add new rows via Quick-Add or the bottom <strong>+</strong> row, or tick <strong>🗑️ Delete</strong> and click <strong>💾 Save Food &amp; Drink Library Changes</strong>.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        _render_interactive_meal_catalog_editor(SessionLocal=SessionLocal)

    # TAB B — DAILY SUMMARY ROLLUP (Day-by-Day Carbs, Insulin, Dual-Unit Median/IQR & Band %)
    with tab_daily:
        st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> A day-by-day summary rollup combining total logged carbs, insulin totals, and daily sensor glucose performance.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Scan down the rows to compare high-carb or active days against each day's Time-in-Range and average glucose.</div></div>", unsafe_allow_html=True)
        st.caption(
            "Day-by-day Brisbane AEST rollup combining your logged carbohydrates and insulin totals with robust daily dual-unit glucose statistics."
        )
        daily_df = _build_daily_rollup_df(cgm_export_df=cgm_export_df, unified_events_df=unified_all_df)
        if daily_df.empty:
            st.info("No daily telemetry or logged events available for the active date range.")
        else:
            st.dataframe(
                daily_df,
                width="stretch",
                hide_index=True,
            )

    # TAB C — PROGRESSIVE-DISCLOSURE CGM TELEMETRY TABLE
    with tab_cgm:
        st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your raw timestamped sensor glucose stream shown in both Australian standard units (mmol/L) and international units (mg/dL).</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Use this table when cross-checking exact timestamps against a fingerstick meter or exporting raw sensor history for clinical software.</div></div>", unsafe_allow_html=True)
        t_col1, t_col2 = st.columns([2.2, 1.2])
        with t_col1:
            st.caption(
                "Sorted newest-first in Brisbane AEST with simultaneous `mmol/L` and `mg/dL` columns. Historical imports without live Kalman state show `—`."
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
                "Band Status",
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
                width="stretch",
                hide_index=True,
                height=480,
                column_config={
                    "Time (AEST)": st.column_config.TextColumn("Time (AEST)", width="medium"),
                    "Glucose (mmol/L)": st.column_config.NumberColumn("Glucose (mmol/L)", format="%.1f"),
                    "Glucose (mg/dL)": st.column_config.NumberColumn("Glucose (mg/dL)", format="%d"),
                    "Band Status": st.column_config.TextColumn("3.9–10.0 Band", width="small"),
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
