# app/dashboard/polar_console2_analytics.py
"""
Console 2 Longitudinal connected smartwatch Biosensing & Time-Series Analytics.
Reads directly from the permanent PostgreSQL 16 `polar_telemetry_raw` vault:
- Robust statistics (Median, IQR [25th-75th], 10th-90th percentiles) over simple averages.
- Inline zero-JS SVG sparkline KPI cards for instant trends.
- Lazy-rendered, cached Plotly time-series charts (Continuous HR + Skin Temp + CGM,
  Daily Steps/Calories/Cardio Strain, High-Res 130Hz Wrist ECG Waveform & PTT, Sleep & ANS).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sqlalchemy import text

from app.database.sqlite import SessionLocal

AEST_TZ = ZoneInfo("Australia/Brisbane")


def _parse_iso_duration_minutes(dur_str: Any) -> Optional[float]:
    """Parses ISO-8601 duration strings like 'PT2H43M10S' into total minutes."""
    if not dur_str or not isinstance(dur_str, str):
        return None
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$", dur_str.strip())
    if not m:
        return None
    hrs = float(m.group(1) or 0.0)
    mins = float(m.group(2) or 0.0)
    secs = float(m.group(3) or 0.0)
    return round(hrs * 60.0 + mins + secs / 60.0, 1)


def _robust_summary(values: List[float]) -> Dict[str, Optional[float]]:
    """Computes Median, IQR (p25, p75), and p10-p90 percentiles for skewed physiological data."""
    arr = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0, "latest": None, "median": None, "p25": None, "p75": None, "iqr": None, "p10": None, "p90": None}
    p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "n": int(arr.size),
        "latest": float(arr[-1]),
        "median": float(p50),
        "p25": float(p25),
        "p75": float(p75),
        "iqr": float(p75 - p25),
        "p10": float(p10),
        "p90": float(p90),
    }


def _svg_sparkline(values: List[float], stroke_hex: str = "#58a6ff", fill_rgba: str = "rgba(88,166,255,0.14)") -> str:
    """Builds a lightweight, crisp inline SVG sparkline with median dashed reference line."""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    w, h = 230, 44
    if not clean:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" style="display:block; margin-top:8px;">'
            f'<line x1="4" y1="{h//2}" x2="{w-4}" y2="{h//2}" stroke="#30363d" stroke-width="1.5" stroke-dasharray="4,4"/>'
            f'</svg>'
        )
    if len(clean) == 1:
        y_mid = h / 2.0
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" style="display:block; margin-top:8px;">'
            f'<line x1="6" y1="{y_mid:.1f}" x2="{w-6}" y2="{y_mid:.1f}" stroke="{stroke_hex}" stroke-opacity="0.45" stroke-width="1.6"/>'
            f'<circle cx="{w/2:.1f}" cy="{y_mid:.1f}" r="4.0" fill="{stroke_hex}"/>'
            f'</svg>'
        )

    # Downsample smoothly if >140 points so SVG DOM stays tiny
    if len(clean) > 140:
        idx = np.linspace(0, len(clean) - 1, 140).astype(int)
        clean = [clean[i] for i in idx]

    vmin, vmax = min(clean), max(clean)
    span = max(1e-6, vmax - vmin)
    pad_x, pad_y = 5.0, 5.0
    usable_w = w - 2 * pad_x
    usable_h = h - 2 * pad_y

    pts = []
    for i, val in enumerate(clean):
        x = pad_x + (i / (len(clean) - 1)) * usable_w
        y = pad_y + usable_h - ((val - vmin) / span) * usable_h
        pts.append((x, y))

    med = float(np.median(clean))
    y_med = pad_y + usable_h - ((med - vmin) / span) * usable_h

    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area_pts = f"{pts[0][0]:.1f},{h-2:.1f} " + poly_pts + f" {pts[-1][0]:.1f},{h-2:.1f}"
    lx, ly = pts[-1]

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" style="display:block; margin-top:8px;">'
        f'<polygon points="{area_pts}" fill="{fill_rgba}"/>'
        f'<line x1="{pad_x}" y1="{y_med:.1f}" x2="{w-pad_x}" y2="{y_med:.1f}" stroke="#484f58" stroke-width="1" stroke-dasharray="3,3"/>'
        f'<polyline fill="none" stroke="{stroke_hex}" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round" points="{poly_pts}"/>'
        f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.2" fill="{stroke_hex}"/>'
        f'</svg>'
    )


@st.cache_data(ttl=45, max_entries=8, show_spinner=False)
def load_polar_longitudinal_bundle(days_horizon: int = 14) -> Dict[str, Any]:
    """Loads and parses all archived connected smartwatch telemetry streams from PostgreSQL 16."""
    now_aest = datetime.now(timezone.utc).astimezone(AEST_TZ)
    cutoff_aest = now_aest - timedelta(days=max(1, int(days_horizon)))
    cutoff_date_str = (cutoff_aest.date() - timedelta(days=1)).isoformat()

    try:
        with SessionLocal() as db:
            rows = db.execute(
                text(
                    """
                    SELECT stream_type, record_key, payload_json, ingested_utc
                    FROM polar_telemetry_raw
                    ORDER BY stream_type ASC, record_key ASC
                    """
                )
            ).mappings().all()
    except Exception as exc:
        return {"error": str(exc), "total_rows": 0}

    hr_pts: List[Tuple[datetime, float]] = []
    act_by_day: Dict[str, Dict[str, Any]] = {}
    cl_by_day: Dict[str, Dict[str, Any]] = {}
    skin_pts: List[Tuple[datetime, float, str]] = []
    ecg_records: List[Dict[str, Any]] = []
    hrv_pts: List[Tuple[datetime, float, Optional[float], str]] = []
    sleep_by_day: Dict[str, Dict[str, Any]] = {}
    spo2_pts: List[Tuple[datetime, float]] = []
    stream_counts: Dict[str, int] = {}

    for r in rows:
        stype = str(r["stream_type"])
        stream_counts[stype] = stream_counts.get(stype, 0) + 1
        try:
            p = json.loads(r["payload_json"])
        except Exception:
            continue
        if not isinstance(p, dict):
            continue

        # 1. CONTINUOUS_HR
        if stype == "CONTINUOUS_HR":
            d_str = str(p.get("date") or r["record_key"])[:10]
            if d_str < cutoff_date_str:
                continue
            for s in (p.get("heart_rate_samples") or p.get("samples") or []):
                if isinstance(s, dict) and s.get("heart_rate") is not None and s.get("sample_time"):
                    try:
                        dt = datetime.fromisoformat(f"{d_str}T{s['sample_time']}").replace(tzinfo=AEST_TZ)
                        if dt >= cutoff_aest:
                            hr_pts.append((dt, float(s["heart_rate"])))
                    except Exception:
                        pass

        # 2. ACTIVITIES (keep latest/highest segment per calendar date)
        elif stype == "ACTIVITIES":
            st_raw = str(p.get("start_time") or r["record_key"])
            d_str = st_raw[:10]
            if len(d_str) == 10 and d_str >= cutoff_date_str:
                steps = int(p.get("steps") or 0)
                prev = act_by_day.get(d_str)
                if prev is None or steps >= prev.get("steps", 0):
                    act_by_day[d_str] = {
                        "date": d_str,
                        "steps": steps,
                        "active_kcal": float(p.get("active_calories") or 0.0),
                        "total_kcal": float(p.get("calories") or 0.0),
                        "distance_km": round(float(p.get("distance_from_steps") or 0.0) / 1000.0, 2),
                        "active_min": _parse_iso_duration_minutes(p.get("active_duration")) or 0.0,
                        "daily_activity_score": float(p.get("daily_activity") or 0.0),
                    }

        # 3. CARDIO_LOAD
        elif stype == "CARDIO_LOAD":
            d_str = str(p.get("date") or r["record_key"])[:10]
            if len(d_str) == 10 and d_str >= cutoff_date_str:
                strain = float(p.get("strain") if p.get("strain") is not None else (p.get("cardio_load") or -1.0))
                tol = float(p.get("tolerance") if p.get("tolerance") is not None else -1.0)
                ratio = float(p.get("cardio_load_ratio") if p.get("cardio_load_ratio") is not None else -1.0)
                cl_by_day[d_str] = {
                    "date": d_str,
                    "strain": max(0.0, strain) if strain >= 0 else 0.0,
                    "has_load": strain > 0.0,
                    "tolerance": tol if tol > 0 else None,
                    "ratio": ratio if ratio > 0 else None,
                    "status": str(p.get("cardio_load_status") or ""),
                }

        # 4. BODY_TEMP & SLEEP_SKIN_TEMP
        elif stype in ("BODY_TEMP", "SLEEP_SKIN_TEMP"):
            st_raw = str(p.get("start_time") or p.get("sleep_date") or r["record_key"])
            base_dt: Optional[datetime] = None
            try:
                base_dt = datetime.fromisoformat(st_raw[:19]).replace(tzinfo=AEST_TZ)
            except Exception:
                try:
                    base_dt = datetime.fromisoformat(f"{st_raw[:10]}T06:00:00").replace(tzinfo=AEST_TZ)
                except Exception:
                    base_dt = None

            samples = p.get("samples") or []
            if isinstance(samples, list) and samples and base_dt is not None:
                for s in samples:
                    if isinstance(s, dict) and s.get("temperature_celsius") is not None:
                        delta_ms = float(s.get("recording_time_delta_milliseconds") or 0.0)
                        pt_dt = base_dt + timedelta(milliseconds=delta_ms)
                        if pt_dt >= cutoff_aest:
                            skin_pts.append((pt_dt, float(s["temperature_celsius"]), "Distal Skin °C"))
            elif base_dt is not None and base_dt >= cutoff_aest:
                dev = p.get("deviation_from_baseline") or p.get("temperature_deviation")
                abs_t = p.get("average_temperature") or p.get("temperature_celsius")
                if abs_t is not None:
                    skin_pts.append((base_dt, float(abs_t), "Sleep Avg °C"))
                elif dev is not None:
                    skin_pts.append((base_dt, 32.8 + float(dev), f"Baseline Δ ({float(dev):+.2f}°C)"))

        # 5. ECG (Spot wrist ECG waveform + RMSSD + Pulse Transit Time)
        elif stype == "ECG":
            st_raw = str(p.get("start_time") or r["record_key"])
            dt_ecg: Optional[datetime] = None
            try:
                dt_ecg = datetime.fromisoformat(st_raw[:19]).replace(tzinfo=timezone.utc).astimezone(AEST_TZ)
            except Exception:
                dt_ecg = now_aest

            hrv_ms = float(p["heart_rate_variability_ms"]) if p.get("heart_rate_variability_ms") is not None else None
            ptt_sys = float(p["pulse_transit_time_systolic_ms"]) if p.get("pulse_transit_time_systolic_ms") is not None else None
            ptt_dia = float(p["pulse_transit_time_diastolic_ms"]) if p.get("pulse_transit_time_diastolic_ms") is not None else None
            avg_hr = float(p["average_heart_rate_bpm"]) if p.get("average_heart_rate_bpm") is not None else None
            rri = float(p["rri_ms"]) if p.get("rri_ms") is not None else None

            raw_samples = p.get("samples") or []
            mv_vals: List[float] = []
            for sv in raw_samples:
                if isinstance(sv, (int, float)):
                    mv_vals.append(float(sv))
                elif isinstance(sv, dict):
                    val_found = None
                    for k_mv in ("amplitude_mv", "amplitude_uv", "millivolts", "mv", "voltage_mv", "value", "ecg"):
                        if sv.get(k_mv) is not None:
                            val_found = sv[k_mv]
                            break
                    if val_found is None:
                        for k_any, v_any in sv.items():
                            if isinstance(v_any, (int, float)) and not any(t in k_any.lower() for t in ("time", "delta", "index", "seq")):
                                val_found = v_any
                                break
                    if val_found is not None:
                        try:
                            mv_vals.append(float(val_found))
                        except Exception:
                            pass

            if dt_ecg >= cutoff_aest and hrv_ms is not None:
                hrv_pts.append((dt_ecg, hrv_ms, ptt_sys, "Wrist ECG"))

            ecg_records.append(
                {
                    "record_key": str(r["record_key"]),
                    "aest_dt": dt_ecg,
                    "label": f"{dt_ecg.strftime('%d %b %Y · %-I:%M %p AEST')} — HR {avg_hr or 0:.0f} bpm · HRV {hrv_ms or 0:.1f} ms",
                    "avg_hr_bpm": avg_hr,
                    "hrv_ms": hrv_ms,
                    "rri_ms": rri,
                    "ptt_sys_ms": ptt_sys,
                    "ptt_dia_ms": ptt_dia,
                    "ptt_qi": p.get("pulse_transit_time_quality_index"),
                    "hrv_level": str(p.get("heart_rate_variability_level") or ""),
                    "waveform": mv_vals,
                }
            )

        # 6. NIGHTLY_RECHARGE
        elif stype == "NIGHTLY_RECHARGE":
            d_str = str(p.get("date") or r["record_key"])[:10]
            if len(d_str) == 10 and d_str >= cutoff_date_str:
                try:
                    dt_nr = datetime.fromisoformat(f"{d_str}T06:30:00").replace(tzinfo=AEST_TZ)
                except Exception:
                    dt_nr = now_aest
                hrv_avg = p.get("heart_rate_variability_avg") or p.get("hrv_avg")
                ans_c = p.get("ans_charge")
                br_avg = p.get("breathing_rate_avg")
                if hrv_avg is not None and dt_nr >= cutoff_aest:
                    hrv_pts.append((dt_nr, float(hrv_avg), None, "Nightly Recharge"))
                entry = sleep_by_day.setdefault(d_str, {"date": d_str})
                if ans_c is not None:
                    entry["ans_charge"] = float(ans_c)
                if br_avg is not None:
                    entry["breathing_rpm"] = float(br_avg)

        # 7. SLEEP
        elif stype == "SLEEP":
            d_str = str(p.get("date") or r["record_key"])[:10]
            if len(d_str) == 10 and d_str >= cutoff_date_str and (p.get("sleep_score") is not None or p.get("light_sleep") is not None):
                entry = sleep_by_day.setdefault(d_str, {"date": d_str})
                entry["sleep_score"] = float(p["sleep_score"]) if p.get("sleep_score") is not None else None
                entry["deep_min"] = round(float(p.get("deep_sleep") or 0.0) / 60.0, 1)
                entry["rem_min"] = round(float(p.get("rem_sleep") or 0.0) / 60.0, 1)
                entry["light_min"] = round(float(p.get("light_sleep") or 0.0) / 60.0, 1)
                entry["continuity"] = p.get("continuity")

        # 8. SPO2
        elif stype == "SPO2":
            st_raw = str(p.get("start_time") or p.get("test_time") or r["record_key"])
            val = p.get("blood_oxygen_percent") or p.get("spo2_percentage") or p.get("spo2")
            if val is not None:
                try:
                    dt_sp = datetime.fromisoformat(st_raw[:19]).replace(tzinfo=timezone.utc).astimezone(AEST_TZ)
                except Exception:
                    dt_sp = now_aest
                if dt_sp >= cutoff_aest:
                    spo2_pts.append((dt_sp, float(val)))

    hr_df = pd.DataFrame(hr_pts, columns=["aest_dt", "hr_bpm"]).drop_duplicates("aest_dt").sort_values("aest_dt") if hr_pts else pd.DataFrame(columns=["aest_dt", "hr_bpm"])
    skin_df = pd.DataFrame(skin_pts, columns=["aest_dt", "temp_c", "kind"]).drop_duplicates("aest_dt").sort_values("aest_dt") if skin_pts else pd.DataFrame(columns=["aest_dt", "temp_c", "kind"])
    hrv_df = pd.DataFrame(hrv_pts, columns=["aest_dt", "hrv_ms", "ptt_sys_ms", "source"]).sort_values("aest_dt") if hrv_pts else pd.DataFrame(columns=["aest_dt", "hrv_ms", "ptt_sys_ms", "source"])
    spo2_df = pd.DataFrame(spo2_pts, columns=["aest_dt", "spo2_pct"]).sort_values("aest_dt") if spo2_pts else pd.DataFrame(columns=["aest_dt", "spo2_pct"])

    # Merge daily ACTIVITIES + CARDIO_LOAD
    all_days = sorted(set(act_by_day.keys()) | set(cl_by_day.keys()))
    daily_rows = []
    for d in all_days:
        a = act_by_day.get(d, {})
        c = cl_by_day.get(d, {})
        daily_rows.append(
            {
                "date": d,
                "steps": a.get("steps"),
                "active_kcal": a.get("active_kcal"),
                "total_kcal": a.get("total_kcal"),
                "distance_km": a.get("distance_km"),
                "active_min": a.get("active_min"),
                "strain": c.get("strain", 0.0),
                "has_load": c.get("has_load", False),
                "tolerance": c.get("tolerance"),
                "ratio": c.get("ratio"),
            }
        )
    daily_df = pd.DataFrame(daily_rows) if daily_rows else pd.DataFrame()
    sleep_df = pd.DataFrame(sorted(sleep_by_day.values(), key=lambda x: x["date"])) if sleep_by_day else pd.DataFrame()
    ecg_records.sort(key=lambda x: x["aest_dt"], reverse=True)

    return {
        "total_rows": len(rows),
        "stream_counts": stream_counts,
        "hr_df": hr_df,
        "skin_df": skin_df,
        "hrv_df": hrv_df,
        "spo2_df": spo2_df,
        "daily_df": daily_df,
        "sleep_df": sleep_df,
        "ecg_records": ecg_records,
    }


def _render_polar_kpi_card(
    title: str,
    badge: str,
    primary_val: str,
    robust_line: str,
    sub_line: str,
    spark_vals: List[float],
    stroke_hex: str,
    fill_rgba: str,
) -> None:
    svg = _svg_sparkline(spark_vals, stroke_hex=stroke_hex, fill_rgba=fill_rgba)
    st.markdown(
        f"""
        <div style="background:#161b22; border:1px solid #30363d; border-radius:14px; padding:16px 18px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
                <span style="font-size:0.86rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#b1bac4;">{title}</span>
                <span style="font-size:0.78rem; padding:2px 8px; border-radius:999px; background:rgba(110,118,129,0.22); color:#e6edf3; border:1px solid rgba(139,148,158,0.35);">{badge}</span>
            </div>
            <div style="font-size:1.72rem; font-weight:800; color:#ffffff; line-height:1.15; margin-bottom:4px;">{primary_val}</div>
            <div style="font-size:0.90rem; color:#d0d7de; line-height:1.45;">{robust_line}</div>
            <div style="font-size:0.84rem; color:#8b949e; margin-top:2px;">{sub_line}</div>
            {svg}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _ensure_full_horizon_cgm_df(cgm_df: Optional[pd.DataFrame], days_horizon: int) -> Optional[pd.DataFrame]:
    """Loads full real CGM history from PostgreSQL across `days_horizon` whenever the passed sidebar slice is shorter."""
    now_utc = datetime.now(timezone.utc)
    cutoff_utc_naive = (now_utc - timedelta(days=max(1, int(days_horizon)))).replace(tzinfo=None)

    # Check if passed cgm_df already covers at least 85% of the requested horizon
    if cgm_df is not None and not cgm_df.empty and "timestamp" in cgm_df.columns:
        try:
            ts_min = pd.to_datetime(cgm_df["timestamp"], utc=True, errors="coerce").min()
            if pd.notna(ts_min) and ts_min <= (now_utc - timedelta(days=max(1, int(days_horizon)) * 0.85)):
                return cgm_df
        except Exception:
            pass

    try:
        from sqlalchemy import text
        from app.database.sqlite import SessionLocal
        with SessionLocal() as db:
            rows = db.execute(
                text(
                    """
                    SELECT timestamp, glucose_mmol
                    FROM telemetry_records
                    WHERE node_id = 'NODE-01'
                      AND data_origin IN ('PHYSICAL', 'HISTORICAL_IMPORT')
                      AND glucose_mmol IS NOT NULL
                      AND timestamp >= :cutoff
                    ORDER BY timestamp ASC
                    """
                ),
                {"cutoff": cutoff_utc_naive},
            ).fetchall()
        if rows:
            return pd.DataFrame(rows, columns=["timestamp", "glucose_mmol"])
    except Exception:
        pass
    return cgm_df


def _build_hr_skin_cgm_figure(
    hr_df: pd.DataFrame,
    skin_df: pd.DataFrame,
    cgm_df: Optional[pd.DataFrame],
    days_horizon: int,
    target_low: float,
    target_high: float,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=(
            "Continuous Optical Heart Rate (BPM) vs. Sensor Glucose (mmol/L)",
            "Wrist Skin Temperature (°C)",
        ),
    )

    now_aest = datetime.now(timezone.utc).astimezone(AEST_TZ)
    cutoff = now_aest - timedelta(days=max(1, days_horizon))

    cgm_df = _ensure_full_horizon_cgm_df(cgm_df, days_horizon)
    # CGM Glucose trace on Row 1 Left Axis (if available)
    if cgm_df is not None and not cgm_df.empty and "glucose_mmol" in cgm_df.columns:
        gdf = cgm_df.copy()
        ts_col = "local_aest" if "local_aest" in gdf.columns else ("timestamp" if "timestamp" in gdf.columns else None)
        if ts_col:
            dt_s = pd.to_datetime(gdf[ts_col], utc=(ts_col == "timestamp"), errors="coerce")
            if ts_col == "timestamp":
                dt_s = dt_s.dt.tz_convert(AEST_TZ)
            elif getattr(dt_s.dt, "tz", None) is None:
                dt_s = dt_s.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="NaT")
            gdf["_dt"] = dt_s
            gdf["g"] = pd.to_numeric(gdf["glucose_mmol"], errors="coerce")
            gdf = gdf.dropna(subset=["_dt", "g"])
            gdf = gdf[gdf["_dt"] >= cutoff].sort_values("_dt")
            if len(gdf) > 1800:
                gdf = gdf.iloc[:: max(1, len(gdf) // 1800)]
            if not gdf.empty:
                x_g = gdf["_dt"].dt.tz_localize(None)
                fig.add_hrect(
                    y0=target_low, y1=target_high, row=1, col=1, secondary_y=False,
                    fillcolor="rgba(63, 185, 80, 0.07)", line_width=0,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_g,
                        y=gdf["g"],
                        name="Sensor Glucose (mmol/L)",
                        mode="lines",
                        line=dict(color="#58a6ff", width=2.2),
                        hovertemplate="<b>Glucose:</b> %{y:.1f} mmol/L<br>%{x|%d %b %I:%M %p}<extra></extra>",
                    ),
                    row=1, col=1, secondary_y=False,
                )

    # Polar Optical HR on Row 1 Right Axis
    if not hr_df.empty:
        x_hr = hr_df["aest_dt"].dt.tz_localize(None)
        fig.add_trace(
            go.Scatter(
                x=x_hr,
                y=hr_df["hr_bpm"],
                name="Smartwatch Heart Rate (bpm)",
                mode="lines",
                line=dict(color="#ff7b72", width=1.8),
                hovertemplate="<b>Smartwatch HR:</b> %{y:.0f} bpm<br>%{x|%d %b %I:%M %p}<extra></extra>",
            ),
            row=1, col=1, secondary_y=True,
        )

    # Distal Wrist Skin Temp on Row 2
    if not skin_df.empty:
        x_sk = skin_df["aest_dt"].dt.tz_localize(None)
        fig.add_hline(
            y=32.8, row=2, col=1,
            line=dict(color="rgba(240,246,252,0.28)", width=1.2, dash="dash"),
            annotation_text="32.8°C neutral wrist ref",
            annotation_font_color="#8b949e",
        )
        fig.add_trace(
            go.Scatter(
                x=x_sk,
                y=skin_df["temp_c"],
                name="Wrist Skin Temp (°C)",
                mode="lines+markers",
                marker=dict(size=7, color="#f2cc60"),
                line=dict(color="#f2cc60", width=2.0),
                hovertemplate="<b>Wrist Skin:</b> %{y:.2f} °C<br>%{x|%d %b %I:%M %p}<extra></extra>",
            ),
            row=2, col=1,
        )

    fig.update_layout(
        template="none",
        height=520,
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(color="#e6edf3", size=13),
        margin=dict(l=55, r=55, t=48, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="rgba(240,246,252,0.07)", zeroline=False)
    fig.update_yaxes(title_text="Glucose (mmol/L)", gridcolor="rgba(240,246,252,0.08)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Heart Rate (bpm)", showgrid=False, title_font=dict(color="#ffa198"), tickfont=dict(color="#ffa198"), row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Skin Temp (°C)", gridcolor="rgba(240,246,252,0.08)", row=2, col=1)
    return fig


def _build_daily_activity_strain_figure(daily_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if daily_df.empty:
        return fig

    # Filter to days that have either step activity or positive cardio strain (or last 14 calendar days)
    df = daily_df.tail(28).copy()
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["steps"].fillna(0),
            name="Daily Steps",
            marker_color="rgba(63, 185, 80, 0.72)",
            hovertemplate="<b>%{x}</b><br>Steps: %{y:,}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["strain"].fillna(0),
            name="Cardio Strain (TRIMP)",
            mode="lines+markers",
            marker=dict(size=7, color="#d2a8ff"),
            line=dict(color="#d2a8ff", width=2.3),
            hovertemplate="<b>%{x}</b><br>Cardio Strain: %{y:.2f}<extra></extra>",
        ),
        secondary_y=True,
    )
    if df["tolerance"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["tolerance"],
                name="28d Cardio Tolerance",
                mode="lines",
                line=dict(color="#79c0ff", width=1.8, dash="dash"),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        template="none",
        height=390,
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(color="#e6edf3", size=13),
        margin=dict(l=55, r=55, t=36, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="rgba(240,246,252,0.06)", type="category")
    fig.update_yaxes(title_text="Steps / Day", gridcolor="rgba(240,246,252,0.08)", secondary_y=False)
    fig.update_yaxes(title_text="Cardio Strain (TRIMP)", showgrid=False, title_font=dict(color="#d2a8ff"), tickfont=dict(color="#d2a8ff"), secondary_y=True)
    return fig


def _build_ecg_waveform_figure(ecg_rec: Dict[str, Any]) -> go.Figure:
    wf = ecg_rec.get("waveform") or []
    fig = go.Figure()
    if not wf:
        return fig
    # connected smartwatch wrist ECG samples about 130 Hz (3,154 samples ~= 24.3–30 seconds)
    n_pts = len(wf)
    fs_hz = 130.0
    t_sec = np.arange(n_pts, dtype=float) / fs_hz
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=wf,
            mode="lines",
            name="Wrist Wrist ECG",
            line=dict(color="#39d353", width=1.35),
            hovertemplate="t = %{x:.2f} s<br>ECG = %{y:.3f}<extra></extra>",
        )
    )
    # Default initial zoom to first 8 seconds for crisp QRS complex inspection while preserving full 30s pan/rangeslider!
    fig.update_layout(
        template="none",
        height=380,
        paper_bgcolor="#0d1117",
        plot_bgcolor="#11161d",
        font=dict(color="#e6edf3", size=13),
        margin=dict(l=55, r=30, t=32, b=48),
        xaxis=dict(
            title="Elapsed Test Time (seconds) — drag range slider below to pan full 30-second strip",
            range=[0.0, min(8.0, float(t_sec[-1]))],
            gridcolor="rgba(57, 211, 83, 0.12)",
            rangeslider=dict(visible=True, thickness=0.10),
        ),
        yaxis=dict(
            title="ECG Amplitude",
            gridcolor="rgba(57, 211, 83, 0.10)",
            zeroline=True,
            zerolinecolor="rgba(240,246,252,0.18)",
        ),
    )
    return fig


@st.fragment
def render_polar_console2_longitudinal_section(
    cgm_df: Optional[pd.DataFrame] = None,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> None:
    """Renders connected smartwatch Time-Series KPI Sparkline Cards & Multi-Stream Explorer inside Console 2."""
    st.markdown("---")
    st.markdown(
        '<div style="font-size:1.42rem; font-weight:800; color:#f0f6fc; margin-top:8px; margin-bottom:4px;">'
        "7. Connected Smartwatch — Multi-Day Activity, Sleep & Recovery Trends"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="font-size:0.97rem; color:#c9d1d9; margin-bottom:16px; line-height:1.55;">'
        "Long-term wearable measurements synced from your connected smartwatch. "
        "Cards report robust medians, interquartile ranges (25th–75th percentile), and 10th–90th percentile spans so outlier spikes do not distort your baseline."
        "</div>",
        unsafe_allow_html=True,
    )

    h_col1, h_col2 = st.columns([2.8, 1.2])
    with h_col1:
        horizon_lbl = st.radio(
            "Smartwatch trend window:",
            options=["Last 24 Hours", "Last 7 Days", "Last 14 Days", "Last 30 Days", "All Vault History"],
            index=2,
            horizontal=True,
            key="c2_polar_horizon_radio",
        )
    horizon_days_map = {
        "Last 24 Hours": 1,
        "Last 7 Days": 7,
        "Last 14 Days": 14,
        "Last 30 Days": 30,
        "All Vault History": 3650,
    }
    sel_days = horizon_days_map[horizon_lbl]
    bundle = load_polar_longitudinal_bundle(days_horizon=sel_days)

    with h_col2:
        st.markdown(
            f"<div style='text-align:right; padding-top:24px; font-size:0.90rem; color:#8b949e;'>"
            f"PG16 Vault: <strong>{bundle.get('total_rows', 0):,}</strong> archived records</div>",
            unsafe_allow_html=True,
        )

    if bundle.get("total_rows", 0) == 0:
        st.info("No smartwatch records synced yet. Open 'Watch Sync, Backups & Data Source' in the sidebar to sync your smartwatch.")
        return

    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Six multi-day smartwatch vital signs (heart rate, daily steps, cardio workload, wrist temperature, HRV recovery, and sleep quality) that often explain background shifts in insulin sensitivity.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Each card displays your latest reading in large text, your typical multi-day middle range (<strong>Median &amp; IQR</strong>) underneath, and a mini trendline across days — making it easy to spot unusually active days, disrupted nights, or elevated resting heart rate/temperature.</div></div>", unsafe_allow_html=True)
    hr_df: pd.DataFrame = bundle["hr_df"]
    skin_df: pd.DataFrame = bundle["skin_df"]
    hrv_df: pd.DataFrame = bundle["hrv_df"]
    spo2_df: pd.DataFrame = bundle["spo2_df"]
    daily_df: pd.DataFrame = bundle["daily_df"]
    sleep_df: pd.DataFrame = bundle["sleep_df"]
    ecg_records: List[Dict[str, Any]] = bundle["ecg_records"]

    # Compute robust distributions for the 6 Time-Series Sparkline Cards
    hr_vals = hr_df["hr_bpm"].tolist() if not hr_df.empty else []
    hr_st = _robust_summary(hr_vals)

    step_vals = [float(v) for v in daily_df["steps"].dropna().tolist()] if (not daily_df.empty and "steps" in daily_df) else []
    step_st = _robust_summary(step_vals)
    latest_act_row = daily_df.dropna(subset=["steps"]).iloc[-1] if (not daily_df.empty and "steps" in daily_df and daily_df["steps"].notna().any()) else None

    active_strain_vals = [
        float(r["strain"]) for _, r in daily_df.iterrows() if r.get("has_load")
    ] if not daily_df.empty else []
    all_strain_spark = [float(v) for v in daily_df["strain"].fillna(0).tolist()] if not daily_df.empty else []
    strain_st = _robust_summary(active_strain_vals)

    skin_vals = skin_df["temp_c"].tolist() if not skin_df.empty else []
    skin_st = _robust_summary(skin_vals)

    hrv_vals = hrv_df["hrv_ms"].tolist() if not hrv_df.empty else []
    hrv_st = _robust_summary(hrv_vals)
    latest_ptt = ecg_records[0].get("ptt_sys_ms") if ecg_records else None
    latest_ptt_dia = ecg_records[0].get("ptt_dia_ms") if ecg_records else None

    slp_vals = [float(v) for v in sleep_df["sleep_score"].dropna().tolist()] if (not sleep_df.empty and "sleep_score" in sleep_df) else []
    slp_st = _robust_summary(slp_vals)

    # --- ROW 1 & ROW 2: 6 TIME-SERIES SPARKLINE CARDS ---
    r1c1, r1c2, r1c3 = st.columns(3, gap="medium")
    with r1c1:
        _render_polar_kpi_card(
            title="Optical Heart Rate",
            badge=f"Measured · n={hr_st['n']:,} pts",
            primary_val=f"{hr_st['latest']:.0f} bpm" if hr_st["latest"] is not None else "No samples in window",
            robust_line=(
                f"Median <strong>{hr_st['median']:.0f} bpm</strong> · IQR {hr_st['p25']:.0f}–{hr_st['p75']:.0f} bpm"
                if hr_st["median"] is not None else "Waiting for continuous 5-min HR samples"
            ),
            sub_line=(
                f"10th–90th span: {hr_st['p10']:.0f}–{hr_st['p90']:.0f} bpm (resting floor {min(hr_vals):.0f} bpm)"
                if hr_vals else "Wear watch continuously to build intraday HR curve"
            ),
            spark_vals=hr_vals,
            stroke_hex="#ff7b72",
            fill_rgba="rgba(255,123,114,0.14)",
        )
    with r1c2:
        _render_polar_kpi_card(
            title="Daily Movement & Steps",
            badge=f"Measured · {step_st['n']} day(s)",
            primary_val=f"{int(step_st['latest']):,} steps" if step_st["latest"] is not None else "No step logs",
            robust_line=(
                f"Median <strong>{int(round(step_st['median'])):,}</strong> · IQR {int(round(step_st['p25'])):,}–{int(round(step_st['p75'])):,}"
                if step_st["median"] is not None else "Accumulating multi-day step baseline"
            ),
            sub_line=(
                f"Latest: {latest_act_row['distance_km']:.2f} km · {latest_act_row['active_kcal']:.0f} active kcal · {latest_act_row['active_min']:.0f}m active"
                if latest_act_row is not None else "Sync your smartwatch to update daily movement"
            ),
            spark_vals=step_vals,
            stroke_hex="#3fb950",
            fill_rgba="rgba(63,185,80,0.14)",
        )
    with r1c3:
        _render_polar_kpi_card(
            title="Cardio Strain (TRIMP)",
            badge=f"Derived · {strain_st['n']} active day(s)",
            primary_val=f"{strain_st['latest']:.1f} strain" if strain_st["latest"] is not None else "Calibrating load",
            robust_line=(
                f"Median <strong>{strain_st['median']:.1f}</strong> · IQR {strain_st['p25']:.1f}–{strain_st['p75']:.1f}"
                if strain_st["median"] is not None else "Awaiting cardiovascular training/movement load"
            ),
            sub_line="28-day rolling strain vs. tolerance unlocks after ≥3 days of HR load",
            spark_vals=all_strain_spark,
            stroke_hex="#d2a8ff",
            fill_rgba="rgba(210,168,255,0.14)",
        )

    r2c1, r2c2, r2c3 = st.columns(3, gap="medium")
    with r2c1:
        _render_polar_kpi_card(
            title="Wrist Skin Temperature",
            badge=f"Measured · n={skin_st['n']} sample(s)",
            primary_val=f"{skin_st['latest']:.2f} °C" if skin_st["latest"] is not None else "Awaiting skin temp",
            robust_line=(
                f"Median <strong>{skin_st['median']:.2f} °C</strong> · IQR {skin_st['p25']:.2f}–{skin_st['p75']:.2f} °C"
                if skin_st["median"] is not None else "Distal thermistor logs continuously during wear"
            ),
            sub_line=(
                f"Delta vs 32.8°C ref: {skin_st['latest'] - 32.8:+.2f} °C (personal sleep Δ°C calibrates over 3 nights)"
                if skin_st["latest"] is not None else "Personal baseline requires 3 overnight sleeps"
            ),
            spark_vals=skin_vals,
            stroke_hex="#f2cc60",
            fill_rgba="rgba(242,204,96,0.14)",
        )
    with r2c2:
        _render_polar_kpi_card(
            title="Autonomic HRV & Vascular PTT",
            badge=f"Measured · n={hrv_st['n']} reading(s)",
            primary_val=f"{hrv_st['latest']:.1f} ms RMSSD" if hrv_st["latest"] is not None else "Awaiting ECG / Sleep",
            robust_line=(
                f"Median <strong>{hrv_st['median']:.1f} ms</strong> · IQR {hrv_st['p25']:.1f}–{hrv_st['p75']:.1f} ms"
                if hrv_st["median"] is not None else "Run wrist ECG or wear overnight for Nightly Recharge"
            ),
            sub_line=(
                f"Pulse Transit Time: {latest_ptt:.0f} ms sys / {latest_ptt_dia:.0f} ms dia"
                if (latest_ptt is not None and latest_ptt_dia is not None)
                else "Overnight ANS Charge unlocks after 3 nights"
            ),
            spark_vals=hrv_vals,
            stroke_hex="#39c5cf",
            fill_rgba="rgba(57,197,207,0.14)",
        )
    with r2c3:
        spo2_latest = float(spo2_df["spo2_pct"].iloc[-1]) if not spo2_df.empty else None
        _render_polar_kpi_card(
            title="Overnight Sleep & SpO2",
            badge=f"{slp_st['n']} night(s) · {len(spo2_df)} SpO2",
            primary_val=(
                f"{slp_st['latest']:.0f} / 100" if slp_st["latest"] is not None
                else (f"{spo2_latest:.0f}% SpO2" if spo2_latest is not None else "Awaiting Night 1")
            ),
            robust_line=(
                f"Median score <strong>{slp_st['median']:.0f}/100</strong> · IQR {slp_st['p25']:.0f}–{slp_st['p75']:.0f}"
                if slp_st["median"] is not None else "First Sleep Plus Stages card populates tomorrow morning"
            ),
            sub_line=(
                f"Latest SpO2: {spo2_latest:.0f}%" if spo2_latest is not None else "Tip: Run an SpO2 spot test on watch anytime to log blood O₂"
            ),
            spark_vals=slp_vals if slp_vals else (spo2_df["spo2_pct"].tolist() if not spo2_df.empty else []),
            stroke_hex="#79c0ff",
            fill_rgba="rgba(121,192,255,0.14)",
        )

    # --- ON-DEMAND INTERACTIVE TIME-SERIES EXPLORER ---
    view_sel = st.radio(
        "Select smartwatch trend chart:",
        options=[
            "💓 Continuous HR, Skin Temp & CGM Glucose",
            "🏃 Daily Steps, Active Energy & Cardio Strain",
            "⚡ Wrist ECG Waveform & Pulse Timing",
            "😴 Sleep Stages, Overnight Recovery & Signal Coverage",
        ],
        index=0,
        horizontal=True,
        key="c2_polar_active_chart_view",
    )

    if view_sel.startswith("💓"):
        st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How your continuous heart rate and overnight wrist skin temperature line up against your glucose curve across days.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Compare heart-rate rises (exercise, brisk walking, or acute stress) with glucose dips or climbs at the same timestamp to spot how physical exertion or recovery affects your levels.</div></div>", unsafe_allow_html=True)
        st.plotly_chart(
            _build_hr_skin_cgm_figure(hr_df, skin_df, cgm_df, sel_days, target_low, target_high),
            width="stretch",
        )
    elif view_sel.startswith("🏃"):
        if daily_df.empty:
            st.info("No daily activity or cardio load records available in the selected horizon.")
        else:
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your day-by-day step volume, active calories burned, and cardiovascular workload.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Taller bars highlight high-activity days (15,000+ steps) — useful context because heavy movement days often increase insulin sensitivity through that evening and overnight.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(_build_daily_activity_strain_figure(daily_df), width="stretch")
    elif view_sel.startswith("⚡"):
        if not ecg_records:
            st.info("No wrist ECG recordings synced yet. Record a wrist ECG on your smartwatch and sync to view the waveform here.")
        else:
            sel_lbl = st.selectbox(
                "Recorded smartwatch wrist ECG strips:",
                options=[r["label"] for r in ecg_records],
                index=0,
                key="c2_polar_ecg_select",
            )
            chosen = next((r for r in ecg_records if r["label"] == sel_lbl), ecg_records[0])
            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Average HR", f"{chosen['avg_hr_bpm']:.0f} bpm" if chosen["avg_hr_bpm"] else "—")
            ec2.metric("Beat-to-Beat HRV", f"{chosen['hrv_ms']:.2f} ms" if chosen["hrv_ms"] else "—")
            ec3.metric("Mean R-R Interval", f"{chosen['rri_ms']:.1f} ms" if chosen["rri_ms"] else "—")
            ec4.metric(
                "Systolic / Diastolic PTT",
                f"{chosen['ptt_sys_ms']:.0f} / {chosen['ptt_dia_ms']:.0f} ms"
                if (chosen["ptt_sys_ms"] and chosen["ptt_dia_ms"]) else "—",
            )
            if chosen.get("waveform"):
                st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> A spot wrist electrical heart-rhythm trace (ECG) and beat-to-beat recovery spacing recorded on your smartwatch.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Regularly spaced upright peaks (R-waves) reflect a steady pulse during the spot check. This is an observational wearable trace for personal recovery context, not a diagnostic hospital 12-lead ECG.</div></div>", unsafe_allow_html=True)
                st.plotly_chart(_build_ecg_waveform_figure(chosen), width="stretch")
                st.caption(
                    f"Showing **{len(chosen['waveform']):,} raw wrist ECG waveform samples** from your connected smartwatch "
                    "(observational personal telemetry strip — not a diagnostic 12-lead clinical ECG)."
                )
            else:
                st.info("Summary ECG metrics are archived, though raw millivolt array was empty on this record.")
    else:
        if sleep_df.empty or "sleep_score" not in sleep_df or sleep_df["sleep_score"].isna().all():
            st.info(
                "🌙 **Overnight Sleep Plus Stages & Nightly Recharge awaiting Night 1:** Wear your connected smartwatch to sleep tonight "
                "and open smartwatch companion app tomorrow morning — Deep, REM, Light sleep stacks and ANS Charge trends will appear here automatically."
            )
        else:
            sdf = sleep_df.dropna(subset=["sleep_score"]).copy()
            sfig = go.Figure()
            for col_k, lbl, col_hex in [
                ("deep_min", "Deep Sleep (min)", "#58a6ff"),
                ("rem_min", "REM Sleep (min)", "#d2a8ff"),
                ("light_min", "Light Sleep (min)", "#3fb950"),
            ]:
                if col_k in sdf:
                    sfig.add_trace(go.Bar(x=sdf["date"], y=sdf[col_k], name=lbl, marker_color=col_hex))
            sfig.update_layout(
                template="none",
                barmode="stack",
                height=360,
                paper_bgcolor="#0d1117",
                plot_bgcolor="#161b22",
                font=dict(color="#e6edf3", size=13),
                margin=dict(l=55, r=35, t=32, b=42),
            )
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How much Deep, REM, and Light sleep you logged each night on your smartwatch.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Compare shorter or fragmented sleep bars against the next morning's glucose — disrupted nights are often associated with stiffer morning insulin resistance.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(sfig, width="stretch")

        st.markdown("##### 🗄️ Synced Smartwatch Signal Coverage")
        cov_rows = [{"Smartwatch Signal Stream": k, "Archived Records": v} for k, v in sorted(bundle["stream_counts"].items())]
        st.dataframe(pd.DataFrame(cov_rows), width="stretch", hide_index=True)
