# app/dashboard/human_agp.py
"""
Console 2 — Human-Centred Ambulatory Glucose Profile (AGP) & Deterministic Statistical Interpretation Engine.
Separates pure statistical calculation/validation from Streamlit presentation.
- Zero LLM dependencies (100% transparent, deterministic Python rules).
- Preserves all existing statistical measurements (Median, Mean, Tukey's Trimean, 10% Trimmed Mean,
  IQR, 10th-90th span, CV%, MAGE, Bergenstal GMI, AU Range Breakdown, and Rolling Robust MAD Z-Score).
- Non-clinical observational historical reporting only: never recommends insulin doses or treatment changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

AEST_TZ = ZoneInfo("Australia/Brisbane")

# Documented reference thresholds used strictly for neutral descriptive categorization:
# - Configured AU Glucose Ranges (preserved from application settings):
#   Urgent Low < 3.0 | Low 3.0 to < 3.9 | Target 3.9 to 10.0 (Tight subset 3.9 to 7.8) | Elevated > 10.0 to 13.9 | High > 13.9 mmol/L
# - Variability descriptive bands (International Consensus on CGM, Battelino et al. 2019 uses 36% CV reference):
#   < 25% relatively little variation | 25% to 36% moderate variation | > 36% substantial variation
# - Robust MAD Z-Score statistical anomaly reference threshold:
#   |Z_robust| >= 3.0 (standard 3-sigma equivalent under 1.4826 * MAD normal consistency factor)
ROBUST_Z_THRESHOLD = 3.0
MIN_OBS_FOR_BASIC_STATS = 12
MIN_DAYS_FOR_GMI_CONFIDENCE = 10.0
MIN_DAYS_FOR_MULTIDAY_AGP = 3.0
MIN_DAYS_FOR_FULL_AGP = 14.0


@dataclass
class ExcursionEvent:
    timestamp_aest: datetime
    time_str: str
    glucose_mmol: float
    robust_z: float
    direction: str  # "upward" | "downward"


@dataclass
class DataQualityReport:
    n_raw_rows: int
    n_dedup_obs: int
    duplicates_removed: int
    start_aest: Optional[datetime]
    end_aest: Optional[datetime]
    duration_hours: float
    duration_days: float
    distinct_calendar_days: int
    median_interval_min: Optional[float]
    sampling_description: str
    expected_coverage_pct: float
    missing_gaps: List[Tuple[datetime, datetime, float]]  # (gap_start, gap_end, gap_minutes)
    timezone_name: str
    data_sources: List[str]
    has_simulated_data: bool
    bins_with_multiday_support: int
    total_half_hour_bins_populated: int


@dataclass
class AGPStatisticalAudit:
    is_sufficient: bool
    median_mmol: Optional[float]
    mean_mmol: Optional[float]
    trimmed_10_mmol: Optional[float]
    tukeys_trimean_mmol: Optional[float]
    q25_mmol: Optional[float]
    q75_mmol: Optional[float]
    iqr_span_mmol: Optional[float]
    p10_mmol: Optional[float]
    p90_mmol: Optional[float]
    p10_p90_span_mmol: Optional[float]
    cv_pct: Optional[float]
    mage_mmol: Optional[float]
    mage_reliable: bool
    mage_note: str
    gmi_pct: Optional[float]
    gmi_from_mean_verified: bool
    # AU Range percentages (mutually exclusive 5 bands + Tight subset)
    urgent_low_pct: float
    low_pct: float
    target_pct: float
    tight_subset_pct: float
    elevated_pct: float
    high_pct: float
    below_target_total_pct: float
    above_target_total_pct: float
    exclusive_bands_sum_pct: float
    time_weighted_target_pct: Optional[float]
    # Approximate durations in hours based on active covered timeline
    covered_hours: float
    # 24h profile table (48 half-hour slots)
    profile_bins_df: pd.DataFrame
    # Robust MAD Z-score series & detected excursions
    z_df: pd.DataFrame
    z_threshold: float
    current_robust_z: Optional[float]
    max_abs_robust_z: Optional[float]
    max_abs_z_time_str: Optional[str]
    excursions: List[ExcursionEvent]
    detector_confidence_label: str
    quality: DataQualityReport


@dataclass
class AGPHumanExplanation:
    patterns_bullets: List[Tuple[str, str]]  # (Category Label, Plain-English Observation)
    variability_level_word: str
    excursion_headline: str
    action_state_code: str      # NO_IMMEDIATE_ACTION | PATTERN_TO_REVIEW | DATA_QUALITY_ATTENTION | INSUFFICIENT_INFO
    action_state_title: str
    action_state_icon: str
    action_state_body: str
    action_state_caveat: str


def _compute_preserved_mage(series_mmol: pd.Series) -> Tuple[Optional[float], bool, str]:
    """
    Computes classic Service et al. (1970) Mean Amplitude of Glycemic Excursions (MAGE):
    identifies local turning points (peaks/nadirs) and averages amplitudes exceeding 1 SD.
    If an upstream `mage_mmol` value is passed from dashboard.py, the caller preserves it directly.
    """
    vals = pd.to_numeric(series_mmol, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(vals)
    if n < 24:
        return None, False, "Fewer than 24 glucose observations available — insufficient data to estimate MAGE reliably."

    sd = float(np.std(vals, ddof=1))
    if sd <= 1e-6 or not np.isfinite(sd):
        return 0.0, n >= 96, "Minimal variance across observations (no excursions exceeded 1 standard deviation)."

    # Smooth consecutive ties and find local extrema on 15-min resampled or raw sequence
    turning_pts: List[float] = [vals[0]]
    direction = 0  # +1 rising, -1 falling
    for v in vals[1:]:
        diff = v - turning_pts[-1]
        if abs(diff) < 1e-9:
            continue
        step_dir = 1 if diff > 0 else -1
        if direction == 0:
            direction = step_dir
            turning_pts.append(v)
        elif step_dir == direction:
            turning_pts[-1] = v
        else:
            direction = step_dir
            turning_pts.append(v)

    amplitudes = [
        abs(turning_pts[i] - turning_pts[i - 1])
        for i in range(1, len(turning_pts))
        if abs(turning_pts[i] - turning_pts[i - 1]) >= sd
    ]
    if not amplitudes:
        return 0.0, n >= 96, "No turning-point swings exceeded 1 standard deviation during this period."

    mage_val = float(np.mean(amplitudes))
    reliable = len(amplitudes) >= 3 and n >= 96
    note = (
        f"Calculated across {len(amplitudes)} qualifying swing(s) exceeding 1 SD ({sd:.2f} mmol/L)."
        if reliable
        else f"Preliminary estimate based on {len(amplitudes)} qualifying swing(s) (1 SD = {sd:.2f} mmol/L); longer multi-day windows improve stability."
    )
    return mage_val, reliable, note


def _compute_rolling_mad_z(df: pd.DataFrame, existing_z_col: Optional[str] = None) -> pd.DataFrame:
    """
    Preserves existing `robust_z` column if already computed by dashboard.py;
    otherwise computes causal rolling median / (1.4826 * MAD) Z-scores cleanly.
    """
    out = df[["aest_dt", "glucose_mmol"]].copy()
    if existing_z_col and existing_z_col in df.columns and df[existing_z_col].notna().any():
        out["robust_z"] = pd.to_numeric(df[existing_z_col], errors="coerce").fillna(0.0)
        return out

    g = out["glucose_mmol"]
    # Use a 25-observation rolling window (min 9 points) with normal-consistent MAD scaling (1.4826)
    roll_med = g.rolling(window=25, min_periods=9).median()
    abs_dev = (g - roll_med).abs()
    roll_mad = abs_dev.rolling(window=25, min_periods=9).median()
    denom = (1.4826 * roll_mad).clip(lower=0.22)
    out["robust_z"] = ((g - roll_med) / denom).fillna(0.0)
    return out


def compute_and_audit_agp_statistics(
    cgm_df: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
    tight_high: float = 7.8,
    urgent_low: float = 3.0,
    marked_high: float = 13.9,
    upstream_overrides: Optional[Dict[str, Any]] = None,
    z_threshold: float = ROBUST_Z_THRESHOLD,
) -> AGPStatisticalAudit:
    """
    Audits and computes all AGP, distribution, variability, GMI, range breakdown,
    data quality, and Robust MAD Z-score statistics without fabricating or distorting values.
    """
    upstream_overrides = upstream_overrides or {}
    raw_count = 0 if cgm_df is None else len(cgm_df)

    if cgm_df is None or cgm_df.empty:
        empty_q = DataQualityReport(
            n_raw_rows=0,
            n_dedup_obs=0,
            duplicates_removed=0,
            start_aest=None,
            end_aest=None,
            duration_hours=0.0,
            duration_days=0.0,
            distinct_calendar_days=0,
            median_interval_min=None,
            sampling_description="No sensor observations available",
            expected_coverage_pct=0.0,
            missing_gaps=[],
            timezone_name="Australia/Brisbane (AEST, UTC+10)",
            data_sources=[],
            has_simulated_data=False,
            bins_with_multiday_support=0,
            total_half_hour_bins_populated=0,
        )
        return AGPStatisticalAudit(
            is_sufficient=False,
            median_mmol=None,
            mean_mmol=None,
            trimmed_10_mmol=None,
            tukeys_trimean_mmol=None,
            q25_mmol=None,
            q75_mmol=None,
            iqr_span_mmol=None,
            p10_mmol=None,
            p90_mmol=None,
            p10_p90_span_mmol=None,
            cv_pct=None,
            mage_mmol=None,
            mage_reliable=False,
            mage_note="No observations available.",
            gmi_pct=None,
            gmi_from_mean_verified=True,
            urgent_low_pct=0.0,
            low_pct=0.0,
            target_pct=0.0,
            tight_subset_pct=0.0,
            elevated_pct=0.0,
            high_pct=0.0,
            below_target_total_pct=0.0,
            above_target_total_pct=0.0,
            exclusive_bands_sum_pct=0.0,
            time_weighted_target_pct=None,
            covered_hours=0.0,
            profile_bins_df=pd.DataFrame(),
            z_df=pd.DataFrame(),
            z_threshold=z_threshold,
            current_robust_z=None,
            max_abs_robust_z=None,
            max_abs_z_time_str=None,
            excursions=[],
            detector_confidence_label="Unavailable (no data)",
            quality=empty_q,
        )

    df = cgm_df.copy()
    if "timestamp" in df.columns:
        ts_utc = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["aest_dt"] = ts_utc.dt.tz_convert(AEST_TZ)
    elif "local_aest" in df.columns:
        raw_loc = pd.to_datetime(df["local_aest"], errors="coerce")
        if getattr(raw_loc.dt, "tz", None) is None:
            df["aest_dt"] = raw_loc.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward")
        else:
            df["aest_dt"] = raw_loc.dt.tz_convert(AEST_TZ)
    else:
        raise ValueError("cgm_df must contain 'timestamp' or 'local_aest'")

    df["glucose_mmol"] = pd.to_numeric(df["glucose_mmol"], errors="coerce")
    df = df.dropna(subset=["aest_dt", "glucose_mmol"]).sort_values("aest_dt")

    # Deduplicate exact duplicate sensor timestamps (keeping latest record)
    n_before_dedup = len(df)
    df["ts_sec"] = df["aest_dt"].dt.floor("s")
    df = df.drop_duplicates(subset=["ts_sec"], keep="last").drop(columns=["ts_sec"]).reset_index(drop=True)
    dups_removed = max(0, n_before_dedup - len(df))

    n_obs = len(df)
    sources = (
        sorted(df["data_origin"].dropna().astype(str).unique().tolist())
        if "data_origin" in df.columns
        else ["PHYSICAL"]
    )
    has_sim = any(s.upper() in {"SIMULATED", "SYNTHETIC", "DEMO"} for s in sources)

    if n_obs == 0:
        return compute_and_audit_agp_statistics(pd.DataFrame())

    start_dt = df["aest_dt"].iloc[0].to_pydatetime()
    end_dt = df["aest_dt"].iloc[-1].to_pydatetime()
    dur_sec = max(0.0, (end_dt - start_dt).total_seconds())
    dur_hours = dur_sec / 3600.0
    dur_days = dur_sec / 86400.0
    distinct_days = int(df["aest_dt"].dt.date.nunique())

    # Sampling cadence & missing data gap detection (gaps > 20 minutes)
    missing_gaps: List[Tuple[datetime, datetime, float]] = []
    if n_obs >= 2:
        diffs_min = df["aest_dt"].diff().dt.total_seconds().div(60.0).dropna()
        med_int = float(diffs_min.median())
        pct_1m = float((diffs_min <= 2.5).mean() * 100.0)
        pct_15m = float(((diffs_min >= 10.0) & (diffs_min <= 20.0)).mean() * 100.0)
        if pct_1m > 20.0 and pct_15m > 10.0:
            samp_desc = "Mixed cadence: 1-minute live sensor polling + 15-minute historical sensor memory"
        elif med_int <= 2.5:
            samp_desc = f"High-frequency live polling (about {med_int:.0f}-minute intervals)"
        elif med_int <= 6.5:
            samp_desc = f"Standard 5-minute CGM intervals (about {med_int:.0f} min)"
        else:
            samp_desc = f"15-minute historical sensor memory intervals (about {med_int:.0f} min)"

        for idx_g in diffs_min[diffs_min > 20.0].index:
            g_start = df.loc[idx_g - 1, "aest_dt"].to_pydatetime()
            g_end = df.loc[idx_g, "aest_dt"].to_pydatetime()
            missing_gaps.append((g_start, g_end, float(diffs_min.loc[idx_g])))

        # Timeline coverage: each reading covers up to a 15.5-minute Libre memory window
        covered_min = float(diffs_min.clip(upper=15.5).sum()) + min(15.0, med_int)
        covered_hours = min(max(dur_hours, 0.25), covered_min / 60.0)
        coverage_pct = float(np.clip((covered_min / max(dur_hours * 60.0, 1.0)) * 100.0, 0.0, 100.0)) if dur_hours > 0 else 100.0
    else:
        med_int = None
        samp_desc = "Single observation only"
        covered_hours = 0.25
        coverage_pct = 0.0

    g = df["glucose_mmol"].to_numpy(dtype=float)
    is_sufficient = n_obs >= MIN_OBS_FOR_BASIC_STATS

    # Core distributional statistics
    med_val = float(np.median(g))
    mean_val = float(np.mean(g))
    q25_val, q75_val = [float(x) for x in np.percentile(g, [25, 75])]
    iqr_span = q75_val - q25_val
    p10_val, p90_val = [float(x) for x in np.percentile(g, [10, 90])]
    p10_90_span = p90_val - p10_val

    # Tukey's Trimean = (Q1 + 2*Q2 + Q3) / 4
    trimean_val = (q25_val + 2.0 * med_val + q75_val) / 4.0

    # 10% Trimmed Mean (trim 10% from each tail)
    g_sorted = np.sort(g)
    k_trim = int(np.floor(0.10 * n_obs))
    trimmed_slice = g_sorted[k_trim : n_obs - k_trim] if (n_obs - 2 * k_trim) > 0 else g_sorted
    trimmed_10_val = float(np.mean(trimmed_slice))

    # Coefficient of Variation (CV% = SD / Mean * 100)
    sd_pop = float(np.std(g, ddof=0))
    cv_val = (sd_pop / mean_val * 100.0) if mean_val > 0 else 0.0

    # MAGE (preserve upstream calculation if passed, else compute Service et al. 1970)
    calc_mage, mage_rel, mage_note = _compute_preserved_mage(df["glucose_mmol"])
    if upstream_overrides.get("mage_mmol") is not None:
        try:
            mage_val = float(upstream_overrides["mage_mmol"])
            mage_rel = bool(n_obs >= 96 and dur_hours >= 12.0)
        except (TypeError, ValueError):
            mage_val = calc_mage
    else:
        mage_val = calc_mage
    if dur_days < 2.0 and mage_val is not None:
        mage_note = (
            f"Based on {dur_hours:.1f} hours of data ({n_obs} readings). "
            "Multi-day windows (3–14 days) give a steadier estimate of typical excursion size."
        )

    # Bergenstal et al. (2018) GMI (%) = 3.31 + 0.02392 * Mean_mg_dL (strictly from arithmetic MEAN, never median)
    mean_mg_dl = mean_val * 18.0182
    gmi_val = 3.31 + 0.02392 * mean_mg_dl

    # Australian Glucose Range Breakdown (5 mutually exclusive bands + 1 Tight Range subset)
    urg_low_pct = float((g < urgent_low).mean() * 100.0)
    low_pct = float(((g >= urgent_low) & (g < target_low)).mean() * 100.0)
    target_pct = float(((g >= target_low) & (g <= target_high)).mean() * 100.0)
    tight_pct = float(((g >= target_low) & (g <= tight_high)).mean() * 100.0)
    elev_pct = float(((g > target_high) & (g <= marked_high)).mean() * 100.0)
    high_pct = float((g > marked_high).mean() * 100.0)

    below_tot = urg_low_pct + low_pct
    above_tot = elev_pct + high_pct
    excl_sum = urg_low_pct + low_pct + target_pct + elev_pct + high_pct

    # Audit uniform 15-minute resampled Time-in-Range to diagnose mixed-cadence weighting differences
    tw_tir: Optional[float] = None
    if n_obs >= 10 and dur_hours >= 2.0:
        resamp = (
            df.set_index("aest_dt")["glucose_mmol"]
            .resample("15min")
            .median()
            .dropna()
        )
        if len(resamp) >= 4:
            tw_tir = float(((resamp >= target_low) & (resamp <= target_high)).mean() * 100.0)

    # 24-Hour Time-of-Day Aggregation (48 x 30-minute AEST clock slots: 00:00 -> 23:30)
    df["slot_idx"] = df["aest_dt"].dt.hour * 2 + (df["aest_dt"].dt.minute // 30)
    df["cal_date"] = df["aest_dt"].dt.date

    slot_rows = []
    for s_idx in range(48):
        hh = s_idx // 2
        mm = (s_idx % 2) * 30
        dt_dummy = datetime(2026, 1, 1, hh, mm)
        label_24 = f"{hh:02d}:{mm:02d}"
        label_12 = dt_dummy.strftime("%-I:%M %p")
        sub = df[df["slot_idx"] == s_idx]
        cnt = len(sub)
        n_days_slot = int(sub["cal_date"].nunique()) if cnt > 0 else 0
        if cnt > 0:
            sv = sub["glucose_mmol"].to_numpy(dtype=float)
            p10_s, p25_s, p50_s, p75_s, p90_s = [float(x) for x in np.percentile(sv, [10, 25, 50, 75, 90])]
        else:
            p10_s = p25_s = p50_s = p75_s = p90_s = np.nan
        slot_rows.append(
            {
                "slot_idx": s_idx,
                "time_24h": label_24,
                "time_12h": label_12,
                "obs_count": cnt,
                "distinct_days": n_days_slot,
                "p10": p10_s,
                "p25": p25_s,
                "p50": p50_s,
                "p75": p75_s,
                "p90": p90_s,
            }
        )
    profile_df = pd.DataFrame(slot_rows)
    populated_bins = int((profile_df["obs_count"] > 0).sum())
    multiday_bins = int((profile_df["distinct_days"] >= 3).sum())

    # Rolling Robust MAD Z-Score Excursion Detection
    existing_z = "robust_z" if "robust_z" in df.columns else None
    z_df = _compute_rolling_mad_z(df, existing_z_col=existing_z)
    curr_z = float(z_df["robust_z"].iloc[-1]) if not z_df.empty else None
    if not z_df.empty:
        abs_z = z_df["robust_z"].abs()
        idx_peak = int(abs_z.idxmax())
        max_abs_z = float(abs_z.loc[idx_peak])
        max_z_time = z_df.loc[idx_peak, "aest_dt"].strftime("%-I:%M %p (%-d %b)")
    else:
        max_abs_z = None
        max_z_time = None

    # Group contiguous |Z| >= z_threshold crossings into distinct excursion events (>= 20 min apart)
    excursions: List[ExcursionEvent] = []
    flagged = z_df[z_df["robust_z"].abs() >= z_threshold]
    if not flagged.empty:
        cluster_rows: List[pd.Series] = []
        for _, r_z in flagged.iterrows():
            if not cluster_rows:
                cluster_rows.append(r_z)
            else:
                gap_s = (r_z["aest_dt"] - cluster_rows[-1]["aest_dt"]).total_seconds()
                if gap_s <= 1200.0:
                    cluster_rows.append(r_z)
                else:
                    peak_r = max(cluster_rows, key=lambda x: abs(float(x["robust_z"])))
                    zv = float(peak_r["robust_z"])
                    excursions.append(
                        ExcursionEvent(
                            timestamp_aest=peak_r["aest_dt"].to_pydatetime(),
                            time_str=peak_r["aest_dt"].strftime("%-I:%M %p (%-d %b)"),
                            glucose_mmol=float(peak_r["glucose_mmol"]),
                            robust_z=zv,
                            direction="upward" if zv > 0 else "downward",
                        )
                    )
                    cluster_rows = [r_z]
        if cluster_rows:
            peak_r = max(cluster_rows, key=lambda x: abs(float(x["robust_z"])))
            zv = float(peak_r["robust_z"])
            excursions.append(
                ExcursionEvent(
                    timestamp_aest=peak_r["aest_dt"].to_pydatetime(),
                    time_str=peak_r["aest_dt"].strftime("%-I:%M %p (%-d %b)"),
                    glucose_mmol=float(peak_r["glucose_mmol"]),
                    robust_z=zv,
                    direction="upward" if zv > 0 else "downward",
                )
            )

    if n_obs >= 120 and coverage_pct >= 75.0:
        det_conf = "High data continuity across active polling window"
    elif n_obs >= 30:
        det_conf = "Moderate — mixed sampling intervals or partial coverage"
    else:
        det_conf = "Low — too few observations for stable rolling baseline"

    quality = DataQualityReport(
        n_raw_rows=raw_count,
        n_dedup_obs=n_obs,
        duplicates_removed=dups_removed,
        start_aest=start_dt,
        end_aest=end_dt,
        duration_hours=dur_hours,
        duration_days=dur_days,
        distinct_calendar_days=distinct_days,
        median_interval_min=med_int,
        sampling_description=samp_desc,
        expected_coverage_pct=coverage_pct,
        missing_gaps=missing_gaps,
        timezone_name="Australia/Brisbane (AEST, UTC+10)",
        data_sources=sources,
        has_simulated_data=has_sim,
        bins_with_multiday_support=multiday_bins,
        total_half_hour_bins_populated=populated_bins,
    )

    return AGPStatisticalAudit(
        is_sufficient=is_sufficient,
        median_mmol=med_val,
        mean_mmol=mean_val,
        trimmed_10_mmol=trimmed_10_val,
        tukeys_trimean_mmol=trimean_val,
        q25_mmol=q25_val,
        q75_mmol=q75_val,
        iqr_span_mmol=iqr_span,
        p10_mmol=p10_val,
        p90_mmol=p90_val,
        p10_p90_span_mmol=p10_90_span,
        cv_pct=cv_val,
        mage_mmol=mage_val,
        mage_reliable=mage_rel,
        mage_note=mage_note,
        gmi_pct=gmi_val,
        gmi_from_mean_verified=True,
        urgent_low_pct=urg_low_pct,
        low_pct=low_pct,
        target_pct=target_pct,
        tight_subset_pct=tight_pct,
        elevated_pct=elev_pct,
        high_pct=high_pct,
        below_target_total_pct=below_tot,
        above_target_total_pct=above_tot,
        exclusive_bands_sum_pct=excl_sum,
        time_weighted_target_pct=tw_tir,
        covered_hours=covered_hours,
        profile_bins_df=profile_df,
        z_df=z_df,
        z_threshold=z_threshold,
        current_robust_z=curr_z,
        max_abs_robust_z=max_abs_z,
        max_abs_z_time_str=max_z_time,
        excursions=excursions,
        detector_confidence_label=det_conf,
        quality=quality,
    )


def generate_agp_human_explanations(
    audit: AGPStatisticalAudit,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> AGPHumanExplanation:
    """
    Deterministic, zero-LLM rule engine converting AGP statistics into neutral, plain-English
    explanations and historical review statuses. Never offers dosing or medical decisions.
    """
    q = audit.quality

    if not audit.is_sufficient or audit.median_mmol is None or audit.cv_pct is None:
        return AGPHumanExplanation(
            patterns_bullets=[
                (
                    "LIMITED DATASET",
                    f"Only {q.n_dedup_obs} glucose observation(s) are currently available, which is not enough to build a reliable historical glucose profile.",
                )
            ],
            variability_level_word="undetermined",
            excursion_headline="Insufficient observations are available to run statistical fluctuation detection reliably.",
            action_state_code="INSUFFICIENT_INFO",
            action_state_title="INSUFFICIENT INFORMATION",
            action_state_icon="📭",
            action_state_body=(
                f"The current historical dataset ({q.n_dedup_obs} reading(s) across {q.duration_hours:.1f} hours) is too small "
                "to support a reliable statistical pattern interpretation. Allow continuous sensor syncing to accumulate more readings."
            ),
            action_state_caveat=(
                "Historical reports summarize past data only. Always check Console 1 (or your primary glucose app/meter) for your current real-time glucose."
            ),
        )

    bullets: List[Tuple[str, str]] = []

    # 1. Time in Range
    bullets.append(
        (
            "TIME IN RANGE",
            f"Your glucose was within your configured target range ({target_low:.1f}–{target_high:.1f} mmol/L) "
            f"for approximately {audit.target_pct:.1f}% of the recorded observations.",
        )
    )

    # 2. Above Target
    if audit.above_target_total_pct >= 1.0:
        bullets.append(
            (
                "ABOVE TARGET",
                f"Approximately {audit.above_target_total_pct:.1f}% of your recorded glucose readings were above {target_high:.1f} mmol/L "
                f"({audit.elevated_pct:.1f}% between 10.1–13.9 mmol/L and {audit.high_pct:.1f}% above 13.9 mmol/L).",
            )
        )
    else:
        bullets.append(
            (
                "ABOVE TARGET",
                f"Very few or none ({audit.above_target_total_pct:.1f}%) of your recorded readings exceeded {target_high:.1f} mmol/L during this period.",
            )
        )

    # 3. Below Target
    if audit.below_target_total_pct > 0.0:
        bullets.append(
            (
                "BELOW TARGET",
                f"Readings below {target_low:.1f} mmol/L accounted for {audit.below_target_total_pct:.1f}% of recorded observations "
                f"({audit.low_pct:.1f}% between 3.0–3.8 mmol/L and {audit.urgent_low_pct:.1f}% below 3.0 mmol/L).",
            )
        )
    else:
        bullets.append(
            (
                "BELOW TARGET",
                f"No recorded readings fell below {target_low:.1f} mmol/L during the selected reporting period.",
            )
        )

    # 4. Glucose Variability (documented 25% / 36% CV descriptive boundaries)
    if audit.cv_pct < 25.0:
        var_word = "relatively little"
    elif audit.cv_pct <= 36.0:
        var_word = "moderate"
    else:
        var_word = "substantial"

    bullets.append(
        (
            "GLUCOSE VARIABILITY",
            f"Your glucose readings showed {var_word} variation during this reporting period (CV of {audit.cv_pct:.1f}%).",
        )
    )

    # 5. Glucose Distribution
    bullets.append(
        (
            "GLUCOSE DISTRIBUTION",
            f"Half of your readings fell between {audit.q25_mmol:.1f} and {audit.q75_mmol:.1f} mmol/L, "
            f"and most (the central 80%) fell between {audit.p10_mmol:.1f} and {audit.p90_mmol:.1f} mmol/L.",
        )
    )

    # 6. Time-of-Day Pattern Identification (strictly gated on multi-day bin support)
    p_df = audit.profile_bins_df
    if q.duration_days >= MIN_DAYS_FOR_MULTIDAY_AGP and q.bins_with_multiday_support >= 8:
        supported_high = p_df[(p_df["distinct_days"] >= 3) & (p_df["p50"] > target_high)]
        supported_low = p_df[(p_df["distinct_days"] >= 3) & (p_df["p25"] < target_low)]
        pattern_msgs = []
        def _format_contiguous_slots(sub_df: pd.DataFrame) -> str:
            idxs = sub_df["slot_idx"].tolist()
            lbls = sub_df["time_12h"].tolist()
            if not idxs:
                return ""
            runs = []
            r_start, r_prev = 0, 0
            for k in range(1, len(idxs)):
                if idxs[k] <= idxs[r_prev] + 2:
                    r_prev = k
                else:
                    runs.append((lbls[r_start], lbls[r_prev]))
                    r_start = r_prev = k
            runs.append((lbls[r_start], lbls[r_prev]))
            return ", ".join(a if a == b else f"{a}–{b}" for a, b in runs[:3])

        if not supported_high.empty:
            span_lbl = _format_contiguous_slots(supported_high)
            pattern_msgs.append(f"recurring higher median glucose (> {target_high:.1f} mmol/L) during {span_lbl}")
        if not supported_low.empty:
            low_lbl = _format_contiguous_slots(supported_low)
            pattern_msgs.append(f"lower-quartile dips (< {target_low:.1f} mmol/L) around {low_lbl}")
        if pattern_msgs:
            bullets.append(
                (
                    "PATTERN IDENTIFICATION",
                    "Across multiple recorded days, your historical profile shows " + " and ".join(pattern_msgs) + ".",
                )
            )
        else:
            bullets.append(
                (
                    "PATTERN IDENTIFICATION",
                    "Across time-of-day slots with multi-day coverage, median glucose stayed within your configured target range without a single dominant out-of-range time window.",
                )
            )
    else:
        bullets.append(
            (
                "PATTERN IDENTIFICATION (DATA LIMITATION)",
                f"This dataset currently spans {q.duration_hours:.1f} hours ({q.duration_days:.1f} days across {q.distinct_calendar_days} calendar date(s)). "
                "Because at least 3 to 14 days of overlapping readings are needed to distinguish a recurring daily habit from a one-off event, "
                "the system does not yet claim recurring time-of-day patterns.",
            )
        )

    # Excursion plain-English headline
    if audit.excursions:
        latest_ex = audit.excursions[-1]
        if len(audit.excursions) == 1:
            ex_headline = (
                f"An unusual {latest_ex.direction} glucose fluctuation was detected at approximately {latest_ex.time_str} "
                f"(robust Z-score {latest_ex.robust_z:+.2f} at {latest_ex.glucose_mmol:.1f} mmol/L)."
            )
        else:
            times_preview = ", ".join(e.time_str for e in audit.excursions[-3:])
            ex_headline = (
                f"{len(audit.excursions)} unusual statistical glucose fluctuations were detected during this reporting period "
                f"(most recently at approximately {times_preview})."
            )
    else:
        ex_headline = "No significant statistical excursions (|Z| ≥ 3.0) were detected during the selected reporting period."

    # Stage 8 — Historical Action Status (4 states, zero dosing recommendations, separate from live monitoring)
    has_data_quality_gap = (
        q.has_simulated_data
        or q.duration_hours < 18.0
        or q.expected_coverage_pct < 70.0
        or len(q.missing_gaps) >= 3
    )
    pattern_reasons: List[str] = []
    if audit.below_target_total_pct >= 4.0 or audit.urgent_low_pct >= 1.0:
        pattern_reasons.append(
            f"recorded time below {target_low:.1f} mmol/L ({audit.below_target_total_pct:.1f}%, including {audit.urgent_low_pct:.1f}% below 3.0 mmol/L)"
        )
    if audit.above_target_total_pct >= 25.0:
        pattern_reasons.append(
            f"proportion of readings above {target_high:.1f} mmol/L ({audit.above_target_total_pct:.1f}%)"
        )
    if audit.cv_pct > 36.0:
        pattern_reasons.append(f"elevated glucose variability (CV of {audit.cv_pct:.1f}%)")

    if has_data_quality_gap and not pattern_reasons:
        act_code = "DATA_QUALITY_ATTENTION"
        act_title = "ATTENTION TO DATA QUALITY"
        act_icon = "📋"
        gap_bits = []
        if q.has_simulated_data:
            gap_bits.append("simulated records are mixed into the dataset")
        if q.duration_hours < 18.0:
            gap_bits.append(f"the reporting window covers only {q.duration_hours:.1f} hours")
        if q.expected_coverage_pct < 70.0:
            gap_bits.append(f"timeline sensor coverage is {q.expected_coverage_pct:.0f}% with {len(q.missing_gaps)} gap(s)")
        act_body = (
            "Please note data-completeness limitations when reading these summary figures: "
            + (", ".join(gap_bits) if gap_bits else "several sensor gaps were detected")
            + ". Keep your sensor and background poller syncing so multi-day statistics stabilize."
        )
    elif pattern_reasons:
        act_code = "PATTERN_TO_REVIEW"
        act_title = "HISTORICAL PATTERN TO REVIEW"
        act_icon = "🔎"
        maturity_qualifier = (
            f" Note that this report currently reflects {q.duration_days:.1f} days ({q.n_dedup_obs} readings), whereas clinical AGP reviews typically evaluate 14 days of data."
            if q.duration_days < MIN_DAYS_FOR_FULL_AGP
            else ""
        )
        act_body = (
            "This historical summary highlights patterns that may be useful to note or discuss with your diabetes care team over time — specifically "
            + ", ".join(pattern_reasons)
            + "."
            + maturity_qualifier
        )
    elif q.duration_days < MIN_DAYS_FOR_MULTIDAY_AGP:
        act_code = "DATA_QUALITY_ATTENTION"
        act_title = "ATTENTION TO DATA QUALITY"
        act_icon = "📋"
        act_body = (
            f"Your metrics so far show {audit.target_pct:.1f}% time in range and {audit.cv_pct:.1f}% variability, "
            f"but the archive currently spans {q.duration_days:.1f} days ({q.n_dedup_obs} readings). "
            "Continue collecting 7–14 days of readings before treating this profile as an established multi-day baseline."
        )
    else:
        act_code = "NO_IMMEDIATE_ACTION"
        act_title = "NO IMMEDIATE ACTION INDICATED BY THIS REPORT"
        act_icon = "✅"
        act_body = (
            "Based on the available historical data, this retrospective statistical report does not highlight major pattern anomalies requiring special review. "
            "Continue your routine monitoring and established diabetes management plan."
        )

    act_caveat = (
        "Important: This AGP console summarizes historical data only and does not establish your current live glucose status. "
        "Refer to Console 1 (Live Companion) or your primary CGM app/meter for real-time monitoring."
    )

    return AGPHumanExplanation(
        patterns_bullets=bullets,
        variability_level_word=var_word,
        excursion_headline=ex_headline,
        action_state_code=act_code,
        action_state_title=act_title,
        action_state_icon=act_icon,
        action_state_body=act_body,
        action_state_caveat=act_caveat,
    )


def _inject_agp_css() -> None:
    st.markdown(
        """
        <style>
        .agp-context-bar {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 14px 18px;
            margin-bottom: 18px;
            color: #e6edf3;
            font-size: 0.96rem;
            line-height: 1.55;
        }
        .agp-section-title {
            font-size: 1.38rem;
            font-weight: 800;
            color: #f0f6fc;
            margin: 24px 0 6px 0;
        }
        .agp-section-sub {
            font-size: 1.00rem;
            color: #b1bac4;
            margin-bottom: 14px;
            line-height: 1.5;
        }
        .agp-card {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            height: 100%;
        }
        .agp-card-highlight {
            background: linear-gradient(180deg, #161b22 0%, #0f1722 100%);
            border: 1px solid #388bfd;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }
        .agp-card-label {
            font-size: 0.92rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #8b949e;
            margin-bottom: 6px;
        }
        .agp-card-val {
            font-size: 2.05rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.15;
            margin-bottom: 8px;
        }
        .agp-card-desc {
            font-size: 0.95rem;
            color: #c9d1d9;
            line-height: 1.48;
        }
        .agp-card-meta {
            font-size: 0.86rem;
            color: #8b949e;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid rgba(240, 246, 252, 0.08);
        }
        .agp-action-NO_IMMEDIATE_ACTION {
            border-left: 6px solid #2ea043;
            background: rgba(46, 160, 67, 0.08);
        }
        .agp-action-PATTERN_TO_REVIEW {
            border-left: 6px solid #d29922;
            background: rgba(210, 153, 34, 0.10);
        }
        .agp-action-DATA_QUALITY_ATTENTION {
            border-left: 6px solid #58a6ff;
            background: rgba(56, 139, 253, 0.10);
        }
        .agp-action-INSUFFICIENT_INFO {
            border-left: 6px solid #8b949e;
            background: rgba(139, 148, 158, 0.12);
        }
        .agp-range-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            padding: 11px 14px;
            border-radius: 10px;
            background: #161b22;
            border: 1px solid #30363d;
            margin-bottom: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _fmt_duration_hours(hours_val: float) -> str:
    total_min = int(round(max(0.0, hours_val) * 60.0))
    if total_min == 0:
        return "0 min"
    h, m = divmod(total_min, 60)
    if h == 0:
        return f"About {m} min"
    if m == 0:
        return f"About {h} hr"
    return f"About {h} hr {m} min"


def _build_redesigned_agp_figure(
    profile_df: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> go.Figure:
    fig = go.Figure()

    # Configured target range band
    fig.add_hrect(
        y0=target_low,
        y1=target_high,
        fillcolor="rgba(46, 160, 67, 0.13)",
        line_width=0,
        annotation_text=f"Target Range ({target_low:.1f}–{target_high:.1f} mmol/L)",
        annotation_position="top left",
        annotation_font=dict(size=13, color="#7ee787"),
    )
    fig.add_hline(y=target_high, line_dash="dash", line_color="#e3b341", line_width=1.5)
    fig.add_hline(y=target_low, line_dash="dash", line_color="#ff7b72", line_width=1.5)

    valid = profile_df.dropna(subset=["p50"]).copy()
    if not valid.empty:
        x_labels = profile_df["time_12h"].tolist()

        # Plot contiguous segments so unpopulated 30-min slots are not bridged artificially
        # 1. Outer 10th-90th Percentile Band (Central 80%)
        fig.add_trace(
            go.Scatter(
                x=valid["time_12h"].tolist() + valid["time_12h"].tolist()[::-1],
                y=valid["p90"].tolist() + valid["p10"].tolist()[::-1],
                fill="toself",
                fillcolor="rgba(56, 139, 253, 0.16)",
                line=dict(color="rgba(56, 139, 253, 0.30)", width=1),
                name="10th–90th Percentile (Central 80%)",
                hoverinfo="skip",
            )
        )

        # 2. Inner 25th-75th Percentile Band (Middle 50% / IQR)
        fig.add_trace(
            go.Scatter(
                x=valid["time_12h"].tolist() + valid["time_12h"].tolist()[::-1],
                y=valid["p75"].tolist() + valid["p25"].tolist()[::-1],
                fill="toself",
                fillcolor="rgba(57, 197, 207, 0.30)",
                line=dict(color="rgba(57, 197, 207, 0.45)", width=1),
                name="Middle 50% (25th–75th Percentile)",
                hoverinfo="skip",
            )
        )

        # Build rich hover text per time-of-day slot on full 48-slot axis (with connectgaps=False)
        hover_cards = []
        for _, r in profile_df.iterrows():
            if pd.isna(r["p50"]):
                hover_cards.append("No historical readings in this 30-min slot")
            else:
                hover_cards.append(
                    f"<b>{r['time_12h']} AEST ({r['time_24h']})</b><br>"
                    f"Median (middle): <b>{r['p50']:.1f} mmol/L</b><br>"
                    f"Middle 50% (25th–75th): {r['p25']:.1f}–{r['p75']:.1f} mmol/L<br>"
                    f"Central 80% (10th–90th): {r['p10']:.1f}–{r['p90']:.1f} mmol/L<br>"
                    f"Observations in slot: {int(r['obs_count'])} across {int(r['distinct_days'])} day(s)"
                )

        # 3. Median Line
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=profile_df["p50"],
                mode="lines+markers",
                connectgaps=False,
                name="Median (Middle Reading)",
                line=dict(color="#39d353", width=3.2),
                marker=dict(size=6, color="#58ff73"),
                customdata=hover_cards,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    # Clean 2-hour tick labels instead of 48 cramped vertical labels
    tick_vals = [profile_df.loc[i, "time_12h"] for i in range(0, 48, 4)] if not profile_df.empty else []
    y_max = 16.0
    if not valid.empty and valid["p90"].notna().any():
        y_max = max(15.0, min(26.0, float(valid["p90"].max()) + 1.8))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=430,
        margin=dict(l=58, r=32, t=42, b=58),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=14, color="#e6edf3"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=13, color="#e6edf3"),
        ),
        xaxis=dict(
            title=dict(text="Time of Day (24-Hour AEST Clock)", font=dict(size=14, color="#c9d1d9")),
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_vals,
            tickfont=dict(size=13, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text="Glucose (mmol/L)", font=dict(size=14, color="#c9d1d9")),
            tickfont=dict(size=13, color="#c9d1d9"),
            range=[2.0, y_max],
            dtick=2.0,
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
    )
    return fig



@st.cache_data(ttl=45, show_spinner=False)
def _fetch_agp_metabolic_events(
    start_aest: Optional[datetime],
    end_aest: Optional[datetime],
    tenant_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetches logged meals and insulin events from PostgreSQL within [start_aest, end_aest] for overlay on Z-score & kinematics charts."""
    if start_aest is None or end_aest is None:
        return []
    try:
        from app.database.sqlite import SessionLocal
        from app.models.orm import MetabolicEventRecord
    except Exception:
        return []

    start_utc_naive = (start_aest - timedelta(minutes=15)).astimezone(timezone.utc).replace(tzinfo=None)
    end_utc_naive = max((end_aest + timedelta(hours=2)).astimezone(timezone.utc), datetime.now(timezone.utc) + timedelta(minutes=15)).replace(tzinfo=None)

    out: List[Dict[str, Any]] = []
    try:
        with SessionLocal() as db:
            q = db.query(MetabolicEventRecord).filter(
                MetabolicEventRecord.timestamp >= start_utc_naive,
                MetabolicEventRecord.timestamp <= end_utc_naive,
            )
            if tenant_id and hasattr(MetabolicEventRecord, "tenant_id"):
                from sqlalchemy import or_; q = q.filter(or_(MetabolicEventRecord.tenant_id == tenant_id, MetabolicEventRecord.tenant_id.is_(None)))
            rows = q.order_by(MetabolicEventRecord.timestamp.asc()).all()

        for r in rows:
            ts_raw = getattr(r, "timestamp", None)
            if ts_raw is None:
                continue
            dt_utc = ts_raw.replace(tzinfo=timezone.utc) if ts_raw.tzinfo is None else ts_raw.astimezone(timezone.utc)
            ev_aest = dt_utc.astimezone(AEST_TZ)
            if ev_aest < (start_aest - timedelta(hours=1)):
                continue

            import re as _re; _n_str = str(getattr(r, "notes", "") or ""); _m_g = _re.search(r"(\d+(?:\.\d+)?)\s*g\b", _n_str, _re.I); carbs = float(getattr(r, "carbs_g", 0.0) or (float(_m_g.group(1)) if (_m_g and str(getattr(r, "event_type", "")).upper() == "MEAL") else 0.0))
            units = float(getattr(r, "insulin_units", 0.0) or 0.0)
            brand = str(getattr(r, "insulin_brand", "") or getattr(r, "insulin_kind", "") or "").upper().strip()
            gi_cls = str(getattr(r, "glycemic_index_class", "") or "").upper().strip()
            notes = str(getattr(r, "notes", "") or "").strip()

            if carbs > 0:
                out.append(
                    {
                        "aest_dt": ev_aest,
                        "kind": "MEAL",
                        "label": f"{carbs:.0f}g",
                        "detail": f"🍽️ Meal: {carbs:.0f}g carbs" + (f" ({gi_cls})" if gi_cls else ""),
                        "color": "#3fb950",
                        "symbol": "circle",
                        "notes": notes,
                    }
                )
            if units > 0:
                is_basal = any(b in brand for b in ("TOUJEO", "LEVEMIR", "BASAL"))
                short_b = "Toujeo" if "TOUJEO" in brand else ("Levemir" if "LEVEMIR" in brand else "NovoRapid")
                u_fmt = f"{units:.0f}U" if abs(units - round(units)) < 1e-6 else f"{units:.1f}U"
                out.append(
                    {
                        "aest_dt": ev_aest,
                        "kind": "BASAL" if is_basal else "BOLUS",
                        "label": f"{u_fmt} {short_b}",
                        "detail": f"💉 {brand.title() or 'Insulin'}: {u_fmt}",
                        "color": "#39c5cf" if is_basal else "#ffa657",
                        "symbol": "diamond" if is_basal else "triangle-down",
                        "notes": notes,
                    }
                )
    except Exception:
        return []
    return out


def _compute_glucose_kinematics_df(df_filtered: pd.DataFrame) -> pd.DataFrame:
    """
    Computes regularized glucose kinematics on a uniform 5-minute AEST grid (breaking across sensor gaps > 20 min)
    so higher-order derivatives (acceleration & jerk) reflect physiological/artifact dynamics rather than raw quantization noise:
      - velocity_hr:      dG/dt   (mmol/L per hour)
      - speed_hr:        |dG/dt|  (mmol/L per hour, unsigned magnitude)
      - accel_hr2:       d²G/dt²  (mmol/L per hour²)
      - jerk_hr3:        d³G/dt³  (mmol/L per hour³)
    """
    if df_filtered is None or df_filtered.empty:
        return pd.DataFrame()

    wdf = df_filtered.copy()
    if "timestamp" in wdf.columns:
        wdf["aest_dt"] = pd.to_datetime(wdf["timestamp"], utc=True, errors="coerce").dt.tz_convert(AEST_TZ)
    elif "local_aest" in wdf.columns:
        raw_s = pd.to_datetime(wdf["local_aest"], errors="coerce")
        wdf["aest_dt"] = (
            raw_s.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward")
            if getattr(raw_s.dt, "tz", None) is None
            else raw_s.dt.tz_convert(AEST_TZ)
        )
    else:
        return pd.DataFrame()

    # Prefer Kalman-filtered glucose when populated, falling back cleanly to raw sensor glucose
    use_col = "glucose_mmol"
    if "kalman_glucose_mmol" in wdf.columns and wdf["kalman_glucose_mmol"].notna().mean() > 0.5:
        wdf["g_signal"] = pd.to_numeric(wdf["kalman_glucose_mmol"], errors="coerce").fillna(
            pd.to_numeric(wdf["glucose_mmol"], errors="coerce")
        )
    else:
        wdf["g_signal"] = pd.to_numeric(wdf["glucose_mmol"], errors="coerce")

    wdf["glucose_mmol"] = pd.to_numeric(wdf["glucose_mmol"], errors="coerce")
    wdf = wdf.dropna(subset=["aest_dt", "g_signal"]).sort_values("aest_dt")
    if len(wdf) < 6:
        return pd.DataFrame()

    # Segment contiguous runs separated by > 20 min gaps so derivatives never bridge missing data
    gap_mins = wdf["aest_dt"].diff().dt.total_seconds().div(60.0).fillna(0.0)
    wdf["seg_id"] = (gap_mins > 20.0).cumsum()

    seg_frames: List[pd.DataFrame] = []
    dt_hr = 5.0 / 60.0  # 5-minute uniform grid in hours (0.08333 hr)

    for _, seg in wdf.groupby("seg_id"):
        if len(seg) < 5:
            continue
        # Resample to uniform 5-minute grid and interpolate small internal 15-min historical memory steps (up to 3 bins = 15m)
        rs = (
            seg.set_index("aest_dt")[["g_signal", "glucose_mmol"]]
            .resample("5min")
            .median()
            .interpolate(method="time", limit=3)
            .dropna(subset=["g_signal"])
        )
        if len(rs) < 5:
            continue

        # Causal + symmetric low-pass smoothing (EMA span=3 -> centered 3-pt Savitzky/moving window) to suppress discrete tick jitter
        g_smooth = rs["g_signal"].ewm(span=3, adjust=False).mean().rolling(3, center=True, min_periods=1).mean()
        g_arr = g_smooth.to_numpy(dtype=float)

        vel = np.gradient(g_arr, dt_hr)
        vel_smooth = pd.Series(vel, index=rs.index).ewm(span=3, adjust=False).mean().to_numpy(dtype=float)
        acc = np.gradient(vel_smooth, dt_hr)
        acc_smooth = pd.Series(acc, index=rs.index).ewm(span=3, adjust=False).mean().to_numpy(dtype=float)
        jrk = np.gradient(acc_smooth, dt_hr)

        seg_out = pd.DataFrame(
            {
                "aest_dt": rs.index,
                "glucose_mmol": rs["glucose_mmol"].fillna(rs["g_signal"]).to_numpy(dtype=float),
                "g_smooth": g_arr,
                "velocity_hr": vel_smooth,
                "speed_hr": np.abs(vel_smooth),
                "accel_hr2": acc_smooth,
                "jerk_hr3": jrk,
            }
        )
        seg_frames.append(seg_out)
        # Append explicit NaN row break between disconnected segments so Plotly breaks lines cleanly
        seg_frames.append(
            pd.DataFrame(
                [
                    {
                        "aest_dt": rs.index[-1] + timedelta(seconds=1),
                        "glucose_mmol": np.nan,
                        "g_smooth": np.nan,
                        "velocity_hr": np.nan,
                        "speed_hr": np.nan,
                        "accel_hr2": np.nan,
                        "jerk_hr3": np.nan,
                    }
                ]
            )
        )

    if not seg_frames:
        return pd.DataFrame()
    return pd.concat(seg_frames[:-1], ignore_index=True)


def _describe_kinematic_regime(v_hr: float, a_hr2: float) -> Tuple[str, str]:
    """Translates instantaneous velocity (dG/dt) and acceleration (d²G/dt²) into an intuitive physical motion state."""
    if abs(v_hr) < 0.8 and abs(a_hr2) < 1.5:
        return "Dynamic Equilibrium (Cruising)", "Velocity and net acceleration are both near zero — upward and downward metabolic forces are balanced."
    if v_hr >= 0.8 and a_hr2 >= 0.5:
        return "Accelerating Climb", "Glucose is rising and upward momentum is still building (upward carb/hepatic force exceeds active insulin braking)."
    if v_hr >= 0.8 and a_hr2 < -0.5:
        return "Braking Climb (Cresting)", "Glucose is still rising, but negative acceleration shows braking force is bending the trajectory toward a peak."
    if v_hr <= -0.8 and a_hr2 <= -0.5:
        return "Accelerating Drop", "Glucose is falling and downward speed is increasing — watch lower boundary proximity closely."
    if v_hr <= -0.8 and a_hr2 > 0.5:
        return "Cushioned Descent (Landing)", "Glucose is drifting downward, but positive acceleration indicates the drop is decelerating and flattening out."
    if a_hr2 >= 1.5:
        return "Upward Inflection", "Flat speed is beginning to curve upward."
    if a_hr2 <= -1.5:
        return "Downward Inflection", "Flat speed is beginning to curve downward."
    return "Gentle Drift", "Low-speed movement with mild net acceleration."


def _fast_aest_x(dt_col: pd.Series) -> np.ndarray:
    """Strips tz metadata while preserving AEST wall-clock time so Plotly serializes in C/NumPy instead of Python loops."""
    if hasattr(dt_col.dt, "tz") and dt_col.dt.tz is not None:
        return dt_col.dt.tz_localize(None).to_numpy()
    return dt_col.to_numpy()


def _fast_scalar_aest(dt_val: Any) -> Any:
    ts = pd.Timestamp(dt_val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(AEST_TZ).tz_localize(None)
    return ts.to_pydatetime()


def _series_to_epoch_ns(dt_series: pd.Series) -> np.ndarray:
    """Converts any tz-aware or naive datetime Series strictly to int64 epoch nanoseconds (Pandas 2.x/3.x [us]-safe)."""
    utc_s = pd.to_datetime(dt_series, utc=True, errors="coerce")
    return utc_s.dt.as_unit("ns").astype("int64").to_numpy()


def _scalar_to_epoch_ns(dt_val: Any) -> int:
    """Converts a single datetime/Timestamp strictly to int64 epoch nanoseconds."""
    ts = pd.Timestamp(dt_val)
    if ts.tzinfo is None:
        ts = ts.tz_localize(AEST_TZ)
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.as_unit("ns").value)


def _add_vectorized_event_vlines(
    fig: go.Figure,
    events: List[Dict[str, Any]],
    y_low: float,
    y_high: float,
    row: Optional[int] = None,
    col: Optional[int] = None,
) -> None:
    """Draws all vertical dotted event guides using 1 None-separated Scatter trace per distinct color instead of N*rows add_vline shapes."""
    if not events or y_high <= y_low:
        return
    by_color: Dict[str, List[Any]] = {}
    for ev in events:
        c = str(ev.get("color") or "#8b949e")
        pts = by_color.setdefault(c, [])
        ts = _fast_scalar_aest(ev["aest_dt"])
        pts.extend([ts, ts, None])

    for c, xs in by_color.items():
        n_seg = len(xs) // 3
        ys = [y_low, y_high, None] * n_seg
        tr = go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color=c, width=1.1, dash="dot"),
            opacity=0.45,
            hoverinfo="skip",
            showlegend=False,
        )
        if row is not None and col is not None:
            fig.add_trace(tr, row=row, col=col)
        else:
            fig.add_trace(tr)


def _build_kinematics_stack_figure(
    kin_df: pd.DataFrame,
    metabolic_events: Optional[List[Dict[str, Any]]] = None,
) -> go.Figure:
    """Builds a 3-row synchronized physics telemetry stack with vectorized vertical event guides and WebGL auto-promotion."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. Velocity (dG/dt, signed direction) & Speed (|dG/dt|, dotted magnitude) [mmol/L/hr]",
            "2. Acceleration (d²G/dt² — net upward pushing vs. downward braking force) [mmol/L/hr²]",
            "3. Jerk (d³G/dt³ — sudden metabolic impulse or mechanical sensor shock) [mmol/L/hr³]",
        ),
    )

    ev_sub = (metabolic_events or [])[-160:]

    if not kin_df.empty:
        t_x = _fast_aest_x(kin_df["aest_dt"])
        ScatterCls = go.Scattergl if len(kin_df) > 2500 else go.Scatter

        v_arr = kin_df["velocity_hr"].to_numpy(dtype=float)
        s_arr = kin_df["speed_hr"].to_numpy(dtype=float)
        a_arr = kin_df["accel_hr2"].to_numpy(dtype=float)
        j_arr = kin_df["jerk_hr3"].to_numpy(dtype=float)

        # Row 1: Signed Velocity + Speed Envelope
        fig.add_hline(y=0.0, line_color="rgba(240,246,252,0.30)", line_width=1.0, row=1, col=1)
        fig.add_hrect(y0=-1.8, y1=1.8, fillcolor="rgba(46, 160, 67, 0.10)", line_width=0, row=1, col=1)
        if ev_sub:
            v_min = float(np.nanmin(v_arr)) if np.isfinite(v_arr).any() else -3.0
            v_max = float(np.nanmax(np.maximum(np.nan_to_num(v_arr, nan=0.0), np.nan_to_num(s_arr, nan=0.0)))) if len(v_arr) else 3.0
            _add_vectorized_event_vlines(fig, ev_sub, min(-2.0, v_min * 1.05), max(2.0, v_max * 1.05), row=1, col=1)

        fig.add_trace(
            ScatterCls(
                x=t_x,
                y=v_arr,
                mode="lines",
                connectgaps=False,
                name="Velocity dG/dt (mmol/L/hr)",
                line=dict(color="#58a6ff", width=2.2),
                hovertemplate="<b>Velocity:</b> %{y:+.2f} mmol/L/hr<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            ScatterCls(
                x=t_x,
                y=s_arr,
                mode="lines",
                connectgaps=False,
                name="Speed |dG/dt| (mmol/L/hr)",
                line=dict(color="#7ee787", width=1.6, dash="dot"),
                hovertemplate="<b>Speed:</b> %{y:.2f} mmol/L/hr<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Row 2: Acceleration
        fig.add_hline(y=0.0, line_color="rgba(240,246,252,0.30)", line_width=1.0, row=2, col=1)
        if ev_sub and np.isfinite(a_arr).any():
            _add_vectorized_event_vlines(fig, ev_sub, float(np.nanmin(a_arr)) * 1.05, float(np.nanmax(a_arr)) * 1.05, row=2, col=1)
        fig.add_trace(
            ScatterCls(
                x=t_x,
                y=a_arr,
                mode="lines",
                connectgaps=False,
                fill="tozeroy",
                fillcolor="rgba(163, 113, 247, 0.14)",
                name="Acceleration d²G/dt² (mmol/L/hr²)",
                line=dict(color="#a371f7", width=2.0),
                hovertemplate="<b>Acceleration:</b> %{y:+.2f} mmol/L/hr²<extra></extra>",
            ),
            row=2,
            col=1,
        )

        # Row 3: Jerk
        fig.add_hline(y=0.0, line_color="rgba(240,246,252,0.30)", line_width=1.0, row=3, col=1)
        if ev_sub and np.isfinite(j_arr).any():
            _add_vectorized_event_vlines(fig, ev_sub, float(np.nanmin(j_arr)) * 1.05, float(np.nanmax(j_arr)) * 1.05, row=3, col=1)
        fig.add_trace(
            ScatterCls(
                x=t_x,
                y=j_arr,
                mode="lines",
                connectgaps=False,
                name="Jerk d³G/dt³ (mmol/L/hr³)",
                line=dict(color="#f0883e", width=1.9),
                hovertemplate="<b>Jerk:</b> %{y:+.1f} mmol/L/hr³<extra></extra>",
            ),
            row=3,
            col=1,
        )

    # Single marker trace for event hover details on Row 1
    if ev_sub:
        ev_x = [_fast_scalar_aest(e["aest_dt"]) for e in ev_sub]
        ev_hov = [
            f"<b>{e['detail']}</b><br>{e['aest_dt'].strftime('%-I:%M %p (%-d %b)')}"
            + (f"<br>Note: {e['notes']}" if e.get("notes") else "")
            for e in ev_sub
        ]
        fig.add_trace(
            go.Scatter(
                x=ev_x,
                y=[0.0] * len(ev_x),
                mode="markers+text",
                name="Logged Meals & Insulin",
                text=[e["label"] for e in ev_sub],
                textposition="top center",
                textfont=dict(size=11, color="#e6edf3"),
                customdata=ev_hov,
                marker=dict(
                    size=10,
                    color=[e["color"] for e in ev_sub],
                    symbol=[e["symbol"] for e in ev_sub],
                    line=dict(width=1.2, color="#0d1117"),
                ),
                hovertemplate="%{customdata}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=620,
        margin=dict(l=58, r=32, t=48, b=48),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=13, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0.0, font=dict(size=12)),
        hovermode="x unified",
    )
    for r_i in (1, 2, 3):
        fig.update_xaxes(gridcolor="rgba(240,246,252,0.07)", linecolor="#30363d", row=r_i, col=1)
        fig.update_yaxes(gridcolor="rgba(240,246,252,0.07)", linecolor="#30363d", row=r_i, col=1)
    fig.update_xaxes(title_text="Observation Time (AEST)", row=3, col=1)
    return fig

def _build_3d_spatiotemporal_helix_figure(
    kin_df: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
    excursions: Optional[List[ExcursionEvent]] = None,
    metabolic_events: Optional[List[Dict[str, Any]]] = None,
    color_mode: str = "Jerk Shock |d³G/dt³|",
) -> go.Figure:
    """
    3D Spatio-Temporal Phase Helix:
      X = Observation Time (AEST)
      Y = Glucose Position G (mmol/L)
      Z = Velocity dG/dt (mmol/L per hour)
    Strictly sanitizes NaN values on marker arrays so Plotly Scatter3d never raises ValueError.
    """
    fig = go.Figure()
    if kin_df is None or kin_df.empty:
        return fig

    # Keep NaN-break frame for clean disconnected line segments, and a strictly finite frame for 3D markers
    valid = kin_df.dropna(subset=["aest_dt", "glucose_mmol", "velocity_hr"]).copy()
    if valid.empty:
        return fig

    valid["accel_clean"] = pd.to_numeric(valid["accel_hr2"], errors="coerce").fillna(0.0)
    valid["jerk_clean"] = pd.to_numeric(valid["jerk_hr3"], errors="coerce").fillna(0.0)
    valid["abs_jerk"] = valid["jerk_clean"].abs()

    t_min = valid["aest_dt"].min()
    t_max = valid["aest_dt"].max()

    # 1. Translucent 3D Homeostatic Target Corridor rails (G in [3.9, 10.0], Velocity in [-1.8, +1.8])
    rail_corners = [
        (target_low, -1.8, "#ff7b72", f"Low Floor ({target_low:.1f} mmol/L)"),
        (target_low, 1.8, "#ff7b72", None),
        (target_high, -1.8, "#e3b341", f"High Ceiling ({target_high:.1f} mmol/L)"),
        (target_high, 1.8, "#e3b341", None),
    ]
    for g_c, v_c, col_c, rail_name in rail_corners:
        fig.add_trace(
            go.Scatter3d(
                x=[t_min, t_max],
                y=[g_c, g_c],
                z=[v_c, v_c],
                mode="lines",
                name=rail_name or "Target Corridor Rail",
                showlegend=bool(rail_name),
                line=dict(color=col_c, width=3, dash="dash"),
                hoverinfo="skip",
            )
        )

    # Zero-velocity equilibrium centerline along time (G = 6.0 mmol/L, dG/dt = 0.0)
    fig.add_trace(
        go.Scatter3d(
            x=[t_min, t_max],
            y=[6.0, 6.0],
            z=[0.0, 0.0],
            mode="lines",
            name="Equilibrium Axis (6.0 mmol/L, 0.0/hr)",
            line=dict(color="rgba(63, 185, 80, 0.50)", width=4),
            hoverinfo="skip",
        )
    )

    # 2. Continuous 3D Phase Helix Backbone (breaks cleanly across >20m gaps via connectgaps=False)
    line_df = kin_df.copy()
    line_df["x_str"] = pd.to_datetime(line_df["aest_dt"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    fig.add_trace(
        go.Scatter3d(
            x=line_df["x_str"],
            y=line_df["glucose_mmol"],
            z=line_df["velocity_hr"],
            mode="lines",
            connectgaps=False,
            name="3D Phase Helix Trajectory",
            line=dict(color="rgba(88, 166, 255, 0.55)", width=4),
            hoverinfo="skip",
        )
    )

    # 3. Downsampled State Nodes with strictly finite marker size & color arrays
    step = max(1, len(valid) // 1600)
    v_plot = valid.iloc[::step].copy()
    v_plot["x_str"] = v_plot["aest_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    j_p95 = float(max(1.0, np.nanpercentile(v_plot["abs_jerk"].to_numpy(dtype=float), 95)))
    norm_j = np.clip(np.nan_to_num(v_plot["abs_jerk"].to_numpy(dtype=float) / j_p95, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.5)
    marker_sizes = np.round(3.8 + 4.5 * norm_j, 2).tolist()

    if color_mode == "Net Acceleration d²G/dt²":
        c_vals = np.nan_to_num(v_plot["accel_clean"].to_numpy(dtype=float), nan=0.0).tolist()
        c_scale = "RdBu_r"
        c_title = "Accel (/hr²)"
        a_lim = float(max(2.0, np.nanpercentile(np.abs(c_vals), 96)))
        c_min, c_max = -a_lim, a_lim
    elif color_mode == "Glucose Level (mmol/L)":
        c_vals = np.nan_to_num(v_plot["glucose_mmol"].to_numpy(dtype=float), nan=5.5).tolist()
        c_scale = "Turbo"
        c_title = "mmol/L"
        c_min, c_max = 3.0, max(14.0, float(max(c_vals)))
    else:
        c_vals = np.nan_to_num(v_plot["abs_jerk"].to_numpy(dtype=float), nan=0.0).tolist()
        c_scale = "Plasma"
        c_title = "|Jerk| (/hr³)"
        c_min, c_max = 0.0, j_p95 * 1.15

    hovers = [
        f"<b>{r['aest_dt'].strftime('%-I:%M %p (%-d %b)')} AEST</b><br>"
        f"Glucose (Y): <b>{r['glucose_mmol']:.1f} mmol/L</b><br>"
        f"Velocity (Z): <b>{r['velocity_hr']:+.2f} mmol/L/hr</b><br>"
        f"Acceleration: {r['accel_clean']:+.2f} mmol/L/hr²<br>"
        f"Jerk Shock: {r['jerk_clean']:+.1f} mmol/L/hr³"
        for _, r in v_plot.iterrows()
    ]

    fig.add_trace(
        go.Scatter3d(
            x=v_plot["x_str"],
            y=v_plot["glucose_mmol"].tolist(),
            z=v_plot["velocity_hr"].tolist(),
            mode="markers",
            name=f"Kinematic States (Colored by {c_title})",
            marker=dict(
                size=marker_sizes,
                color=c_vals,
                colorscale=c_scale,
                cmin=c_min,
                cmax=c_max,
                opacity=0.88,
                colorbar=dict(title=dict(text=c_title, font=dict(size=11)), thickness=12, len=0.62),
            ),
            customdata=hovers,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    # Helper to interpolate (Glucose, Velocity) at any arbitrary timestamp along valid timeline
    ts_ns = valid["aest_dt"].astype("int64").to_numpy()
    g_arr = valid["glucose_mmol"].to_numpy(dtype=float)
    v_arr = valid["velocity_hr"].to_numpy(dtype=float)

    # 4. Pin Robust Z-Score Excursions (|Z| >= 3.0) directly in 3D space so issue timestamps stand out
    if excursions:
        ex_x, ex_y, ex_z, ex_txt, ex_hov = [], [], [], [], []
        for e in excursions[:40]:
            e_ns = pd.Timestamp(e.timestamp_aest).tz_localize(AEST_TZ).value if e.timestamp_aest.tzinfo is None else pd.Timestamp(e.timestamp_aest).value
            g_i = float(np.interp(e_ns, ts_ns, g_arr))
            v_i = float(np.interp(e_ns, ts_ns, v_arr))
            ex_x.append(pd.Timestamp(e.timestamp_aest).strftime("%Y-%m-%d %H:%M:%S"))
            ex_y.append(e.glucose_mmol if np.isfinite(e.glucose_mmol) else g_i)
            ex_z.append(v_i)
            ex_txt.append(f"⚠️ {e.time_str} (Z={e.robust_z:+.1f})")
            ex_hov.append(
                f"<b>⚠️ Unusual Fluctuation ({e.direction.title()})</b><br>"
                f"Time: <b>{e.time_str} AEST</b><br>"
                f"Glucose: <b>{e.glucose_mmol:.1f} mmol/L</b><br>"
                f"Velocity: <b>{v_i:+.2f} mmol/L/hr</b><br>"
                f"Robust Z-Score: <b>{e.robust_z:+.2f}</b>"
            )
        fig.add_trace(
            go.Scatter3d(
                x=ex_x,
                y=ex_y,
                z=ex_z,
                mode="markers+text",
                name="Flagged Excursion Shocks (|Z| ≥ 3)",
                text=ex_txt,
                textposition="top center",
                textfont=dict(size=10.5, color="#ffa657"),
                marker=dict(size=7.5, color="#ffa657", symbol="diamond", line=dict(width=1.5, color="#0d1117")),
                customdata=ex_hov,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    # 5. Pin Logged Meals & Insulin directly onto the 3D helix
    if metabolic_events:
        ev_x, ev_y, ev_z, ev_txt, ev_cols, ev_hov = [], [], [], [], [], []
        for ev in metabolic_events[-160:]:
            ev_ns = pd.Timestamp(ev["aest_dt"]).value
            ev_x.append(ev["aest_dt"].strftime("%Y-%m-%d %H:%M:%S"))
            ev_y.append(float(np.interp(ev_ns, ts_ns, g_arr)))
            ev_z.append(float(np.interp(ev_ns, ts_ns, v_arr)))
            ev_txt.append(ev["label"])
            ev_cols.append(ev["color"])
            ev_hov.append(
                f"<b>{ev['detail']}</b><br>"
                f"Logged: <b>{ev['aest_dt'].strftime('%-I:%M %p (%-d %b)')} AEST</b>"
                + (f"<br>Note: {ev['notes']}" if ev.get("notes") else "")
            )
        fig.add_trace(
            go.Scatter3d(
                x=ev_x,
                y=ev_y,
                z=ev_z,
                mode="markers+text",
                name="Logged Meals & Insulin",
                text=ev_txt,
                textposition="bottom center",
                textfont=dict(size=10, color="#7ee787"),
                marker=dict(size=6.5, color=ev_cols, symbol="circle", line=dict(width=1.2, color="#0d1117")),
                customdata=ev_hov,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    # 6. Highlight Latest State at the tip of the 3D helix
    last_pt = valid.iloc[-1]
    fig.add_trace(
        go.Scatter3d(
            x=[last_pt["aest_dt"].strftime("%Y-%m-%d %H:%M:%S")],
            y=[float(last_pt["glucose_mmol"])],
            z=[float(last_pt["velocity_hr"])],
            mode="markers+text",
            name="Latest State",
            text=[f"Now ({last_pt['glucose_mmol']:.1f}, {last_pt['velocity_hr']:+.1f}/hr)"],
            textposition="top center",
            textfont=dict(size=11.5, color="#ffffff"),
            marker=dict(size=9, color="#39d353", line=dict(width=2.5, color="#ffffff")),
            hovertemplate=(
                f"<b>Latest State ({last_pt['aest_dt'].strftime('%-I:%M %p')})</b><br>"
                f"Glucose: {last_pt['glucose_mmol']:.1f} mmol/L<br>"
                f"Velocity: {last_pt['velocity_hr']:+.2f} mmol/L/hr<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        height=600,
        margin=dict(l=0, r=0, t=38, b=10),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=12.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0, font=dict(size=11.5)),
        scene=dict(
            bgcolor="#0d1117",
            xaxis=dict(
                title="Time (AEST)",
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
                showbackground=True,
            ),
            yaxis=dict(
                title="Glucose G (mmol/L)",
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
                showbackground=True,
            ),
            zaxis=dict(
                title="Velocity dG/dt (/hr)",
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
                showbackground=True,
            ),
            aspectratio=dict(x=1.65, y=1.0, z=0.85),
            camera=dict(eye=dict(x=1.55, y=-1.65, z=0.92)),
        ),
    )
    return fig


def _build_phase_space_portrait_figure(
    kin_df: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> go.Figure:
    """
    2D Phase-Space Portrait: Glucose Position G (X-axis) vs. Velocity dG/dt (Y-axis).
    Healthy homeostatic control orbits tightly clockwise inside [3.9, 10.0] x [-1.8, +1.8].
    """
    fig = go.Figure()
    valid = kin_df.dropna(subset=["glucose_mmol", "velocity_hr"]).copy() if not kin_df.empty else pd.DataFrame()

    # Target equilibrium attractor box
    fig.add_shape(
        type="rect",
        x0=target_low,
        x1=target_high,
        y0=-1.8,
        y1=1.8,
        fillcolor="rgba(46, 160, 67, 0.14)",
        line=dict(color="#2ea043", width=1.3, dash="dot"),
    )
    fig.add_vline(x=target_low, line_dash="dash", line_color="#ff7b72", line_width=1.3)
    fig.add_vline(x=target_high, line_dash="dash", line_color="#e3b341", line_width=1.3)
    fig.add_hline(y=0.0, line_color="rgba(240,246,252,0.30)", line_width=1.1)

    if not valid.empty:
        # Downsample very dense multi-month frames slightly to keep WebGL/SVG crisp while preserving orbit shape
        step = max(1, len(valid) // 1800)
        v_plot = valid.iloc[::step].copy()
        prog = np.linspace(0.0, 1.0, len(v_plot))
        hovers = [
            f"<b>{r['aest_dt'].strftime('%-I:%M %p (%-d %b)')} AEST</b><br>"
            f"Glucose (Position): <b>{r['glucose_mmol']:.1f} mmol/L</b><br>"
            f"Velocity (dG/dt): <b>{r['velocity_hr']:+.2f} mmol/L/hr</b><br>"
            f"Acceleration (d²G/dt²): {r['accel_hr2']:+.2f} mmol/L/hr²<br>"
            f"Jerk (d³G/dt³): {r['jerk_hr3']:+.1f} mmol/L/hr³"
            for _, r in v_plot.iterrows()
        ]

        # Faint orbital trajectory path
        fig.add_trace(
            go.Scatter(
                x=kin_df["glucose_mmol"],
                y=kin_df["velocity_hr"],
                mode="lines",
                connectgaps=False,
                name="Clockwise Phase Trajectory",
                line=dict(color="rgba(88, 166, 255, 0.28)", width=1.6),
                hoverinfo="skip",
            )
        )
        # Time-colored state points (darker blue = older, bright cyan/amber = most recent)
        fig.add_trace(
            go.Scatter(
                x=v_plot["glucose_mmol"],
                y=v_plot["velocity_hr"],
                mode="markers",
                name="Metabolic States (Color = Time Progression)",
                marker=dict(
                    size=6.5,
                    color=prog,
                    colorscale="Viridis",
                    showscale=False,
                    opacity=0.85,
                ),
                customdata=hovers,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

        last_pt = valid.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=[last_pt["glucose_mmol"]],
                y=[last_pt["velocity_hr"]],
                mode="markers+text",
                name="Latest State",
                text=[f"Latest ({last_pt['glucose_mmol']:.1f}, {last_pt['velocity_hr']:+.1f}/hr)"],
                textposition="top center",
                textfont=dict(size=12.5, color="#ffffff"),
                marker=dict(size=13, color="#ffffff", line=dict(width=3, color="#39d353")),
                hovertemplate=(
                    f"<b>Latest Kinematic State</b><br>"
                    f"Glucose: {last_pt['glucose_mmol']:.1f} mmol/L<br>"
                    f"Velocity: {last_pt['velocity_hr']:+.2f} mmol/L/hr<extra></extra>"
                ),
            )
        )

    x_max = max(15.0, float(valid["glucose_mmol"].max()) + 1.5) if not valid.empty else 15.0
    v_lim = max(5.0, min(18.0, float(valid["velocity_hr"].abs().quantile(0.99)) + 1.8)) if not valid.empty else 6.0

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=430,
        margin=dict(l=58, r=32, t=40, b=55),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=13.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=12.5)),
        xaxis=dict(
            title=dict(text="Glucose Position G (mmol/L)", font=dict(size=14, color="#c9d1d9")),
            range=[2.2, x_max],
            gridcolor="rgba(240,246,252,0.08)",
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text="Velocity dG/dt (mmol/L per hour)", font=dict(size=14, color="#c9d1d9")),
            range=[-v_lim, v_lim],
            gridcolor="rgba(240,246,252,0.08)",
            linecolor="#30363d",
        ),
    )
    return fig


def _build_redesigned_excursion_figure(
    audit: AGPStatisticalAudit,
    metabolic_events: Optional[List[Dict[str, Any]]] = None,
) -> go.Figure:
    fig = go.Figure()
    z_df = audit.z_df
    thr = audit.z_threshold

    fig.add_hrect(
        y0=-thr,
        y1=thr,
        fillcolor="rgba(139, 148, 158, 0.08)",
        line_width=0,
        annotation_text=f"Typical Local Fluctuation Band (-{thr:.1f} to +{thr:.1f})",
        annotation_position="top left",
        annotation_font=dict(size=12.5, color="#8b949e"),
    )
    fig.add_hline(
        y=thr,
        line_dash="dash",
        line_color="#ffa657",
        line_width=1.4,
        annotation_text=f"+{thr:.1f} Upward Threshold",
        annotation_position="top right",
        annotation_font=dict(size=12, color="#ffa657"),
    )
    fig.add_hline(
        y=-thr,
        line_dash="dash",
        line_color="#f778ba",
        line_width=1.4,
        annotation_text=f"-{thr:.1f} Downward Threshold",
        annotation_position="bottom right",
        annotation_font=dict(size=12, color="#f778ba"),
    )
    fig.add_hline(y=0.0, line_color="rgba(240, 246, 252, 0.25)", line_width=1.0)

    if not z_df.empty:
        ScatterCls = go.Scattergl if len(z_df) > 2500 else go.Scatter
        z_num = z_df["robust_z"].to_numpy(dtype=float)
        y_lo = min(-thr * 1.25, float(np.nanmin(z_num)) * 1.08) if np.isfinite(z_num).any() else -4.0
        y_hi = max(thr * 1.25, float(np.nanmax(z_num)) * 1.08) if np.isfinite(z_num).any() else 4.0

        if metabolic_events:
            ev_sub = metabolic_events[-160:]
            _add_vectorized_event_vlines(fig, ev_sub, y_lo, y_hi)

        fig.add_trace(
            ScatterCls(
                x=_fast_aest_x(z_df["aest_dt"]),
                y=z_num,
                mode="lines",
                name="Fluctuation Score (Robust Z)",
                line=dict(color="#58a6ff", width=2.2),
                customdata=z_df["glucose_mmol"],
                hovertemplate=(
                    "<b>%{x|%I:%M %p (%d %b)} AEST</b><br>"
                    "Fluctuation Z-Score: <b>%{y:+.2f}</b><br>"
                    "Sensor Glucose: %{customdata:.1f} mmol/L<extra></extra>"
                ),
            )
        )

        if audit.excursions:
            fig.add_trace(
                go.Scatter(
                    x=[_fast_scalar_aest(e.timestamp_aest) for e in audit.excursions],
                    y=[e.robust_z for e in audit.excursions],
                    mode="markers+text",
                    name=f"Detected Unusual Fluctuation (|Z| ≥ {thr:.1f})",
                    text=[f"{e.robust_z:+.1f}" for e in audit.excursions],
                    textposition="top center",
                    textfont=dict(size=12, color="#ffa657"),
                    marker=dict(size=11, color="#ffa657", symbol="diamond", line=dict(width=1.5, color="#0d1117")),
                    customdata=[f"{e.direction.title()} fluctuation ({e.glucose_mmol:.1f} mmol/L)" for e in audit.excursions],
                    hovertemplate="<b>%{x|%I:%M %p (%d %b)}</b><br>%{customdata}<br>Peak Z-Score: <b>%{y:+.2f}</b><extra></extra>",
                )
            )

        if metabolic_events:
            ev_sub = metabolic_events[-160:]
            ts_num = _series_to_epoch_ns(z_df["aest_dt"])
            ev_ns = np.array([_scalar_to_epoch_ns(e["aest_dt"]) for e in ev_sub], dtype=np.int64)
            ev_ys = np.interp(ev_ns, ts_num, z_num).tolist()
            ev_hovs = [
                f"<b>{e['detail']}</b><br>Logged at {e['aest_dt'].strftime('%-I:%M %p (%-d %b)')} AEST"
                + (f"<br>Note: {e['notes']}" if e.get("notes") else "")
                for e in ev_sub
            ]
            fig.add_trace(
                go.Scatter(
                    x=[_fast_scalar_aest(e["aest_dt"]) for e in ev_sub],
                    y=ev_ys,
                    mode="markers+text",
                    name="Logged Meals (🟢) & Insulin (🔶/🔷)",
                    text=[e["label"] for e in ev_sub],
                    textposition="bottom center",
                    textfont=dict(size=11, color="#e6edf3"),
                    customdata=ev_hovs,
                    marker=dict(
                        size=11,
                        color=[e["color"] for e in ev_sub],
                        symbol=[e["symbol"] for e in ev_sub],
                        line=dict(width=1.4, color="#0d1117"),
                    ),
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=340,
        margin=dict(l=58, r=32, t=36, b=52),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=13.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=12.5)),
        xaxis=dict(
            title=dict(text="Observation Time (AEST)", font=dict(size=13.5, color="#c9d1d9")),
            tickfont=dict(size=12.5, color="#c9d1d9"),
            nticks=9,
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text="Deviation Score (Robust Z)", font=dict(size=13.5, color="#c9d1d9")),
            tickfont=dict(size=12.5, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
    )
    return fig

AGP_PROFILE_HORIZONS: Dict[str, Tuple[Optional[int], int]] = {
    "Last 24 hours": (1, 3000),
    "Last 7 days": (7, 15000),
    "Last 14 days": (14, 30000),
    "Last 30 days": (30, 60000),
    "Last 90 days": (90, 180000),
    "All time": (None, 500000),
}


def _resolve_agp_horizon_dataframe(
    cgm_df: Optional[pd.DataFrame],
    period_sel: str,
    local_scope: Dict[str, Any],
) -> pd.DataFrame:
    """
    Ensures Console 2 always loads the full requested historical horizon (24h, 7d, 14d, 30d, 90d, or All time)
    directly from PostgreSQL via cached `load_cgm_dataframe`, even when the sidebar is set to Last 24 Hours.
    """
    days_back, needed_limit = AGP_PROFILE_HORIZONS.get(period_sel, (14, 30000))
    base_df = cgm_df.copy() if (cgm_df is not None and not cgm_df.empty) else pd.DataFrame()

    # Check if base_df was truncated by a shorter sidebar Historical Timeframe
    need_db_fetch = base_df.empty
    if not base_df.empty:
        ts_col = "timestamp" if "timestamp" in base_df.columns else "local_aest"
        ts_s = pd.to_datetime(base_df[ts_col], utc=(ts_col == "timestamp"), errors="coerce").dropna()
        if not ts_s.empty:
            loaded_span_days = (ts_s.max() - ts_s.min()).total_seconds() / 86400.0
            if days_back is None or loaded_span_days < (days_back - 0.15):
                need_db_fetch = True

    loader_fn = local_scope.get("load_cgm_dataframe")
    if need_db_fetch and callable(loader_fn):
        tenant_id = local_scope.get("active_tenant", "DEMO-ORG")
        origin_flt = local_scope.get("origin_filter", "REAL_ONLY")
        fetched = loader_fn(tenant_id, limit=needed_limit, origin_filter=origin_flt)
        if fetched is not None and not fetched.empty:
            base_df = fetched.copy()

    if base_df.empty or days_back is None:
        return base_df

    ts_col = "timestamp" if "timestamp" in base_df.columns else "local_aest"
    ts_parsed = pd.to_datetime(base_df[ts_col], utc=(ts_col == "timestamp"), errors="coerce")
    max_t = ts_parsed.max()
    if pd.isna(max_t):
        return base_df
    return base_df[ts_parsed >= (max_t - timedelta(days=days_back))].copy()


def _build_multiday_longitudinal_profile_figure(
    df_filtered: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> Optional[go.Figure]:
    """
    Builds a day-by-day longitudinal percentile ribbon (Median, IQR 25-75%, 10-90%) across
    7d / 14d / 30d / 90d / All-time horizons so multi-week drift is immediately visible alongside the 24h folded AGP.
    """
    if df_filtered is None or df_filtered.empty:
        return None

    wdf = df_filtered.copy()
    if "timestamp" in wdf.columns:
        wdf["aest_dt"] = pd.to_datetime(wdf["timestamp"], utc=True, errors="coerce").dt.tz_convert(AEST_TZ)
    elif "local_aest" in wdf.columns:
        raw_s = pd.to_datetime(wdf["local_aest"], errors="coerce")
        wdf["aest_dt"] = (
            raw_s.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward")
            if getattr(raw_s.dt, "tz", None) is None
            else raw_s.dt.tz_convert(AEST_TZ)
        )
    else:
        return None

    wdf["glucose_mmol"] = pd.to_numeric(wdf["glucose_mmol"], errors="coerce")
    wdf = wdf.dropna(subset=["aest_dt", "glucose_mmol"]).sort_values("aest_dt")
    if wdf.empty:
        return None

    wdf["cal_date"] = wdf["aest_dt"].dt.date
    daily_rows = []
    for d_key, grp in wdf.groupby("cal_date", sort=True):
        gv = grp["glucose_mmol"].to_numpy(dtype=float)
        if len(gv) < 3:
            continue
        p10, p25, p50, p75, p90 = [float(x) for x in np.percentile(gv, [10, 25, 50, 75, 90])]
        tir_d = float(((gv >= target_low) & (gv <= target_high)).mean() * 100.0)
        daily_rows.append(
            {
                "date": pd.Timestamp(d_key),
                "date_str": pd.Timestamp(d_key).strftime("%-d %b %Y"),
                "n": len(gv),
                "p10": p10,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p90": p90,
                "tir": tir_d,
            }
        )

    if len(daily_rows) < 2:
        return None

    ddf = pd.DataFrame(daily_rows)
    fig = go.Figure()
    fig.add_hrect(
        y0=target_low,
        y1=target_high,
        fillcolor="rgba(46, 160, 67, 0.13)",
        line_width=0,
        annotation_text=f"Target Range ({target_low:.1f}–{target_high:.1f} mmol/L)",
        annotation_position="top left",
        annotation_font=dict(size=13, color="#7ee787"),
    )
    fig.add_hline(y=target_high, line_dash="dash", line_color="#e3b341", line_width=1.4)
    fig.add_hline(y=target_low, line_dash="dash", line_color="#ff7b72", line_width=1.4)

    x_dates = ddf["date"].tolist()
    fig.add_trace(
        go.Scatter(
            x=x_dates + x_dates[::-1],
            y=ddf["p90"].tolist() + ddf["p10"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(56, 139, 253, 0.16)",
            line=dict(color="rgba(56, 139, 253, 0.30)", width=1),
            name="Daily 10th–90th Percentile",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates + x_dates[::-1],
            y=ddf["p75"].tolist() + ddf["p25"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(57, 197, 207, 0.30)",
            line=dict(color="rgba(57, 197, 207, 0.45)", width=1),
            name="Daily Middle 50% (25th–75th)",
            hoverinfo="skip",
        )
    )

    hovers = [
        f"<b>{r['date_str']}</b><br>"
        f"Daily Median: <b>{r['p50']:.1f} mmol/L</b><br>"
        f"Middle 50% (IQR): {r['p25']:.1f}–{r['p75']:.1f} mmol/L<br>"
        f"Central 80% (10th–90th): {r['p10']:.1f}–{r['p90']:.1f} mmol/L<br>"
        f"Daily Time in Range: <b>{r['tir']:.1f}%</b> ({int(r['n'])} readings)"
        for _, r in ddf.iterrows()
    ]
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=ddf["p50"],
            mode="lines+markers",
            name="Daily Median Glucose",
            line=dict(color="#39d353", width=3.0),
            marker=dict(size=7, color="#58ff73"),
            customdata=hovers,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    y_max = max(15.0, min(26.0, float(ddf["p90"].max()) + 1.8))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=400,
        margin=dict(l=58, r=32, t=42, b=55),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=14, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=13)),
        xaxis=dict(
            title=dict(text="Calendar Date (AEST)", font=dict(size=14, color="#c9d1d9")),
            tickformat="%-d %b",
            tickfont=dict(size=13, color="#c9d1d9"),
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
        yaxis=dict(
            title=dict(text="Glucose (mmol/L)", font=dict(size=14, color="#c9d1d9")),
            tickfont=dict(size=13, color="#c9d1d9"),
            range=[2.0, y_max],
            dtick=2.0,
            gridcolor="rgba(240, 246, 252, 0.08)",
            linecolor="#30363d",
        ),
    )
    return fig

# --- ADD TO app/dashboard/human_agp.py ---


def _render_hc_novel_summary_card(
    eyebrow: str,
    headline: str,
    bullets: List[str],
    how_to_read: str,
    accent_color: str = "#58a6ff",
) -> None:
    """Renders an accessible, human-centred plain-English summary card above novel visuals."""
    items_html = "".join(f'<li style="margin-bottom:6px;">{b}</li>' for b in bullets if b)
    st.markdown(
        f"""
        <div style="background:linear-gradient(180deg,#161b22 0%,#10151c 100%);
                    border:1px solid #30363d; border-left:5px solid {accent_color};
                    border-radius:12px; padding:16px 20px; margin:8px 0 16px 0;">
            <div style="font-size:0.84rem; font-weight:700; text-transform:uppercase;
                        letter-spacing:0.06em; color:#8b949e; margin-bottom:4px;">
                {eyebrow}
            </div>
            <div style="font-size:1.10rem; font-weight:700; color:#f0f6fc; margin-bottom:8px; line-height:1.4;">
                {headline}
            </div>
            <ul style="margin:0 0 10px 0; padding-left:18px; color:#e6edf3; font-size:0.96rem; line-height:1.52;">
                {items_html}
            </ul>
            <div style="font-size:0.90rem; color:#b1bac4; padding-top:8px;
                        border-top:1px solid rgba(240,246,252,0.08); line-height:1.48;">
                👁️ <strong>How to read this visual:</strong> {how_to_read}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _summarize_section6_excursions_hc(
    audit: AGPStatisticalAudit,
    metabolic_events: List[Dict[str, Any]],
) -> Tuple[str, List[str], str, str]:
    """Plain-English interpretation of Robust MAD Z-Score spikes cross-checked against logged meals/insulin."""
    excs = audit.excursions or []
    evs = metabolic_events or []

    if not excs:
        headline = "Smooth local changes — no sudden or unusual jumps stood out in this timeframe."
        bullets = [
            "Your glucose still moved up and down normally during the day, but every shift happened gradually rather than as an abrupt surprise spike or sudden drop.",
            f"All readings stayed inside the typical local movement band (between -{audit.z_threshold:.0f} and +{audit.z_threshold:.0f} on the chart below).",
        ]
        if evs:
            bullets.append(f"{len(evs)} logged meal/insulin entries are marked on the timeline for reference.")
        accent = "#2ea043"
    else:
        up_n = sum(1 for e in excs if e.direction == "upward")
        dn_n = len(excs) - up_n
        matched_meal = 0
        for e in excs:
            e_dt = e.timestamp_aest if e.timestamp_aest.tzinfo else e.timestamp_aest.replace(tzinfo=AEST_TZ)
            if any(-1800.0 <= (e_dt - ev["aest_dt"]).total_seconds() <= 8100.0 for ev in evs):
                matched_meal += 1
        unmatched = len(excs) - matched_meal

        headline = (
            f"{len(excs)} sudden glucose shift{'s' if len(excs) != 1 else ''} stood out as sharper than your usual surrounding pattern "
            f"({up_n} rapid rise{'s' if up_n != 1 else ''}, {dn_n} rapid drop{'s' if dn_n != 1 else ''})."
        )
        bullets = []
        if matched_meal > 0:
            bullets.append(
                f"<strong>Explained by logs ({matched_meal} of {len(excs)}):</strong> Occurred within an hour of a logged meal or insulin dose — common when fast-acting carbs kick in quickly."
            )
        if unmatched > 0:
            bullets.append(
                f"<strong>Unlogged or unexpected ({unmatched} of {len(excs)}):</strong> Happened without a nearby logged meal or dose. Sharp isolated downward dips (especially overnight) can sometimes reflect lying on the sensor, while upward jumps often point to an unlogged snack or fast-digesting meal."
            )
        latest_e = excs[-1]
        bullets.append(
            f"<strong>Most recent standout shift:</strong> {latest_e.direction.title()} movement around <strong>{latest_e.time_str}</strong> (sensor reading {latest_e.glucose_mmol:.1f} mmol/L)."
        )
        accent = "#d29922"

    how_to = (
        "Think of this chart as a <strong>'suddenness detector'</strong> rather than a high/low glucose chart. "
        "Points near <strong>0</strong> mean your glucose was moving steadily at its recent pace. "
        "Orange diamonds above <strong>+3</strong> flag unusually sudden climbs; dips below <strong>-3</strong> flag unusually abrupt drops. "
        "Green/orange markers along the line show your logged meals and insulin so you can see at a glance whether a spike followed food."
    )
    return headline, bullets, how_to, accent


def _summarize_section6b_kinematics_hc(
    kin_valid: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> Tuple[str, List[str], str, str]:
    """Translates Velocity, Speed, Acceleration, Jerk, Phase Space, and 3D Helix into everyday motion analogies."""
    k_last = kin_valid.iloc[-1]
    v_now = float(k_last["velocity_hr"])
    a_now = float(k_last["accel_hr2"])
    s_mean = float(kin_valid["speed_hr"].mean())
    reg_title, reg_desc = _describe_kinematic_regime(v_now, a_now)

    # Proportion of time spent in calm homeostatic cruising (in range AND speed <= 1.8 mmol/L/hr)
    calm_pct = float(
        (
            (kin_valid["glucose_mmol"] >= target_low)
            & (kin_valid["glucose_mmol"] <= target_high)
            & (kin_valid["speed_hr"] <= 1.8)
        ).mean()
        * 100.0
    )

    if s_mean < 1.1:
        pace_word = "very calm and gentle"
        accent = "#2ea043"
    elif s_mean <= 2.0:
        pace_word = "moderate, everyday"
        accent = "#58a6ff"
    else:
        pace_word = "fast-moving"
        accent = "#d29922"

    headline = f"Overall glucose pace was {pace_word} (average speed {s_mean:.1f} mmol/L per hour), spending {calm_pct:.0f}% of the time in calm, in-range cruising."
    bullets = [
        f"<strong>Latest 5-min smoothed physics bin ({reg_title}):</strong> {reg_desc}",
        "<strong>Everyday car analogy:</strong> <em>Velocity</em> is your speedometer (+ rising, − falling); <em>Acceleration</em> tells you whether the gas pedal or the insulin brake pedal is currently winning (for example, if glucose is still rising but acceleration turns negative, the climb is already slowing down toward a peak); <em>Jerk</em> spots sudden jolts like fast sugar hitting or rolling onto your sensor arm.",
    ]
    how_to = (
        "Use the <strong>3 tabs below</strong> to view motion three ways: "
        "<strong>(1) Timeline</strong> stacks speed, braking force, and jolts over clock time; "
        "<strong>(2) 2D Phase Orbit</strong> plots glucose level (left–right) against rate of change (up–down) — your loop naturally travels <em>clockwise</em>, and staying inside the green center box means steady, in-range control; "
        "<strong>(3) 3D Phase Helix</strong> stretches that clockwise loop across time like a spring so you can rotate and zoom onto individual meal loops."
    )
    return headline, bullets, how_to, accent


def _compute_gri_and_glycemic_ulcer_index(
    audit: AGPStatisticalAudit,
    df_filtered: pd.DataFrame,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> Dict[str, Any]:
    """
    Computes:
      1. Klonoff et al. Glycemia Risk Index (GRI 0-100) & Zone A-E classification:
         CHypo  = VLow(<3.0) + 0.8 * Low(3.0-3.9)
         CHyper = VHigh(>13.9) + 0.5 * High(10.0-13.9)
         GRI    = min(100, 3.0 * CHypo + 1.6 * CHyper)
      2. Glycemic Excursion Ulcer Index (mmol/L):
         Root-mean-square percentage/mmol excursion outside [target_low, target_high],
         heavily weighting deeper and longer-lasting excursions (with 2.5x hypo asymmetry weight).
    """
    c_hypo = float(audit.urgent_low_pct + 0.8 * audit.low_pct)
    c_hyper = float(audit.high_pct + 0.5 * audit.elevated_pct)
    gri = float(min(100.0, 3.0 * c_hypo + 1.6 * c_hyper))

    if gri <= 20.0:
        zone = ("Zone A (0–20)", "#2ea043")
    elif gri <= 40.0:
        zone = ("Zone B (21–40)", "#7ee787")
    elif gri <= 60.0:
        zone = ("Zone C (41–60)", "#e3b341")
    elif gri <= 80.0:
        zone = ("Zone D (61–80)", "#ffa657")
    else:
        zone = ("Zone E (81–100)", "#f85149")

    ulcer_idx = 0.0
    if df_filtered is not None and not df_filtered.empty and "glucose_mmol" in df_filtered.columns:
        g = pd.to_numeric(df_filtered["glucose_mmol"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(g) > 0:
            above_exc = np.maximum(0.0, g - target_high)
            below_exc = 2.5 * np.maximum(0.0, target_low - g)
            sq_depth = above_exc ** 2 + below_exc ** 2
            ulcer_idx = float(np.sqrt(np.mean(sq_depth)))

    return {
        "c_hypo": round(c_hypo, 2),
        "c_hyper": round(c_hyper, 2),
        "gri": round(gri, 1),
        "zone_label": zone[0],
        "zone_color": zone[1],
        "ulcer_index_mmol": round(ulcer_idx, 2),
    }


def _build_gri_2d_zone_figure(gri_stats: Dict[str, Any]) -> go.Figure:
    """Plots Klonoff GRI 2D Hypoglycemia vs Hyperglycemia plane with iso-GRI diagonal zone contours (20/40/60/80/100)."""
    fig = go.Figure()
    x_grid = np.linspace(0, 35, 120)

    zone_lines = [
        (20.0, "#2ea043", "Zone A/B (GRI=20)"),
        (40.0, "#7ee787", "Zone B/C (GRI=40)"),
        (60.0, "#e3b341", "Zone C/D (GRI=60)"),
        (80.0, "#ffa657", "Zone D/E (GRI=80)"),
        (100.0, "#f85149", "GRI=100 Ceiling"),
    ]
    for g_thr, col_z, lbl_z in zone_lines:
        y_iso = np.clip((g_thr - 3.0 * x_grid) / 1.6, 0.0, 65.0)
        mask = (g_thr - 3.0 * x_grid) >= -1.0
        fig.add_trace(
            go.Scatter(
                x=x_grid[mask],
                y=y_iso[mask],
                mode="lines",
                name=lbl_z,
                line=dict(color=col_z, width=1.6, dash="dash"),
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[gri_stats["c_hypo"]],
            y=[gri_stats["c_hyper"]],
            mode="markers+text",
            name="Current Operating Point",
            text=[f"GRI {gri_stats['gri']:.1f} ({gri_stats['zone_label'].split()[0]} {gri_stats['zone_label'].split()[1]})"],
            textposition="top right",
            textfont=dict(size=13, color="#ffffff"),
            marker=dict(size=15, color=gri_stats["zone_color"], line=dict(width=3, color="#ffffff")),
            hovertemplate=(
                f"<b>Glycemia Risk Index: {gri_stats['gri']:.1f}</b> ({gri_stats['zone_label']})<br>"
                f"Hypoglycemia Component: {gri_stats['c_hypo']:.2f}%<br>"
                f"Hyperglycemia Component: {gri_stats['c_hyper']:.2f}%<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=370,
        margin=dict(l=55, r=28, t=36, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11.5)),
        xaxis=dict(title="Hypoglycemia Component CHypo (%)", range=[0, max(12.0, gri_stats["c_hypo"] + 4.0)], gridcolor="rgba(240,246,252,0.08)"),
        yaxis=dict(title="Hyperglycemia Component CHyper (%)", range=[0, max(35.0, gri_stats["c_hyper"] + 8.0)], gridcolor="rgba(240,246,252,0.08)"),
    )
    return fig


def _build_event_aligned_meal_response_figure(
    df_filtered: pd.DataFrame,
    metabolic_events: List[Dict[str, Any]],
) -> Optional[go.Figure]:
    """Vectorized O(M log N) post-meal trajectory alignment using np.searchsorted and a preallocated 2D NumPy matrix."""
    meals = [e for e in (metabolic_events or []) if e.get("kind") == "MEAL"]
    if not meals or df_filtered is None or df_filtered.empty:
        return None

    # Reuse existing aest_dt column when available to avoid full DataFrame copy & tz re-parsing
    if "aest_dt" in df_filtered.columns:
        dt_s = df_filtered["aest_dt"]
    elif "timestamp" in df_filtered.columns:
        dt_s = pd.to_datetime(df_filtered["timestamp"], utc=True, errors="coerce").dt.tz_convert(AEST_TZ)
    elif "local_aest" in df_filtered.columns:
        raw_s = pd.to_datetime(df_filtered["local_aest"], errors="coerce")
        dt_s = raw_s.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward") if getattr(raw_s.dt, "tz", None) is None else raw_s.dt.tz_convert(AEST_TZ)
    else:
        return None

    g_s = pd.to_numeric(df_filtered["glucose_mmol"], errors="coerce")
    valid_mask = dt_s.notna() & g_s.notna()
    if int(valid_mask.sum()) < 10:
        return None

    ts_ns = _series_to_epoch_ns(dt_s[valid_mask])
    g_arr = g_s[valid_mask].to_numpy(dtype=float)

    # Ensure monotonic sort once in NumPy if needed
    if len(ts_ns) > 1 and not np.all(ts_ns[:-1] <= ts_ns[1:]):
        order = np.argsort(ts_ns)
        ts_ns = ts_ns[order]
        g_arr = g_arr[order]

    NS_PER_MIN = 60_000_000_000
    rel_grid = np.arange(0, 185, 5, dtype=float)  # 37 grid points (0..180m)
    delta_mat = np.full((len(meals), len(rel_grid)), np.nan, dtype=float)
    valid_rows = 0

    fig = go.Figure()
    fig.add_hline(y=0.0, line_color="rgba(240,246,252,0.35)", line_dash="dot")
    seen_period_groups = set()

    for m_ev in meals:
        t0 = m_ev["aest_dt"]
        t0_ns = _scalar_to_epoch_ns(t0)
        lo_idx = int(np.searchsorted(ts_ns, t0_ns - 10 * NS_PER_MIN, side="left"))
        hi_idx = int(np.searchsorted(ts_ns, t0_ns + 185 * NS_PER_MIN, side="right"))
        if (hi_idx - lo_idx) < 2:
            continue

        sub_ts = ts_ns[lo_idx:hi_idx]
        sub_g = g_arr[lo_idx:hi_idx]
        base_cut = int(np.searchsorted(sub_ts, t0_ns + 5 * NS_PER_MIN, side="right"))
        g0 = float(sub_g[base_cut - 1]) if base_cut > 0 else float(sub_g[0])

        rel_mins = (sub_ts - t0_ns) / float(NS_PER_MIN)
        valid_max = float(rel_mins[-1])
        if valid_max < 10.0:
            continue

        g_vals = sub_g - g0
        n_pts = int(np.searchsorted(rel_grid, valid_max, side="right"))
        grid_sub = rel_grid[:n_pts]
        interp_d = np.interp(grid_sub, rel_mins, g_vals)
        delta_mat[valid_rows, :n_pts] = interp_d
        valid_rows += 1

        is_dual = "DUAL_WAVE" in str(m_ev.get("notes", "")).upper() or "EXTENDED_DUAL" in str(m_ev.get("detail", "")).upper()
        hr_dec = t0.hour + (t0.minute / 60.0)
        if 4.0 <= hr_dec <= 9.0:
            p_tag, col_m = "☀️ Breakfast", "#e3b341"
        elif 11.0 <= hr_dec <= 14.0:
            p_tag, col_m = "🌤️ Lunch", "#58a6ff"
        elif 17.0 <= hr_dec <= 20.0:
            p_tag, col_m = "🌙 Dinner", "#f0883e"
        else:
            p_tag, col_m = "🍎 Snack", "#bc8cff"

        hover_lbl = f"{p_tag} · {t0.strftime('%-d %b %Y, %-I:%M %p')} ({m_ev['label']}{' 🍕Dual' if is_dual else ''})"
        show_in_leg = p_tag not in seen_period_groups
        seen_period_groups.add(p_tag)
        fig.add_trace(
            go.Scatter(
                x=grid_sub,
                y=interp_d,
                mode="lines",
                name=p_tag,
                legendgroup=p_tag,
                showlegend=show_in_leg,
                line=dict(color=col_m, width=2.4 if is_dual else 2.0, dash="dash" if is_dual else "solid"),
                hovertemplate=f"<b>{hover_lbl}</b><br>+<b>%{{x:.0f}} min</b>: %{{y:+.2f}} mmol/L vs meal start ({g0:.1f} mmol/L)<extra></extra>",
            )
        )

    if valid_rows == 0:
        return None

    active_mat = delta_mat[:valid_rows, :]
    has_col = np.isfinite(active_mat).any(axis=0)
    med_vals = np.nanmedian(active_mat[:, has_col], axis=0)
    fig.add_trace(
        go.Scatter(
            x=rel_grid[has_col],
            y=med_vals,
            mode="lines+markers",
            name="Median Post-Meal Excursion (Δ mmol/L)",
            line=dict(color="#39d353", width=3.4),
            marker=dict(size=5, color="#58ff73"),
        )
    )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=370,
        margin=dict(l=55, r=28, t=36, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        xaxis=dict(title="Minutes After Logged Meal (0 to +180m)", ticksuffix="m", gridcolor="rgba(240,246,252,0.08)"),
        yaxis=dict(title="Δ Glucose from Meal Start (mmol/L)", gridcolor="rgba(240,246,252,0.08)"),
    )
    return fig

def _render_gri_ulcer_and_meal_alignment(
    audit: AGPStatisticalAudit,
    df_filtered: pd.DataFrame,
    metabolic_events: List[Dict[str, Any]],
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> None:
    st.markdown('<div class="agp-section-title">6C. Overall Out-of-Range Severity (GRI), Excursion Depth & Post-Meal Response</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">'
        "Standard Time-in-Range treats a barely out-of-range reading (10.2 mmol/L) the same as a severe low or marked high. "
        "These visuals weight <strong>how far and how long</strong> readings strayed outside range, and compare how your body responded in the 3 hours after logged meals."
        "</div>",
        unsafe_allow_html=True,
    )
    gri_s = _compute_gri_and_glycemic_ulcer_index(audit, df_filtered, target_low=target_low, target_high=target_high)

    # Compute deterministic plain-English GRI + Meal summary bullets
    hypo_pts = 3.0 * gri_s["c_hypo"]
    hyper_pts = 1.6 * gri_s["c_hyper"]
    tot_pts = max(1e-6, hypo_pts + hyper_pts)
    hyper_share = (hyper_pts / tot_pts) * 100.0 if (hypo_pts + hyper_pts) > 0.2 else 0.0

    zone_short = gri_s["zone_label"].split("(")[0].strip()
    zone_meaning_map = {
        "Zone A": "very low overall out-of-range exposure (the calmest tier on the 0–100 scale)",
        "Zone B": "low-to-moderate out-of-range exposure (the second-best tier on the 0–100 scale)",
        "Zone C": "moderate out-of-range exposure worth reviewing over multi-day trends",
        "Zone D": "elevated out-of-range exposure with frequent highs or lows",
        "Zone E": "high out-of-range severity warranting close clinical review",
    }
    z_desc = zone_meaning_map.get(zone_short, "composite out-of-range summary")

    if (hypo_pts + hyper_pts) <= 0.5:
        driver_bullet = "<strong>What drives this score:</strong> Readings stayed almost entirely within your target range, with negligible low or high penalty."
    elif hyper_share >= 75.0:
        driver_bullet = (
            f"<strong>What drives this score:</strong> Low-glucose exposure is minimal ({gri_s['c_hypo']:.1f}%). "
            f"Roughly <strong>{hyper_share:.0f}%</strong> of your risk score comes from time spent above {target_high:.1f} mmol/L — meaning post-meal highs are the main contributor rather than lows."
        )
    elif hyper_share <= 35.0:
        driver_bullet = (
            f"<strong>What drives this score:</strong> Readings below {target_low:.1f} mmol/L account for most of this score (lows are weighted nearly twice as heavily as highs because low glucose carries higher immediate risk)."
        )
    else:
        driver_bullet = (
            f"<strong>What drives this score:</strong> A mix of time below {target_low:.1f} mmol/L (CHypo {gri_s['c_hypo']:.1f}%) and time above {target_high:.1f} mmol/L (CHyper {gri_s['c_hyper']:.1f}%)."
        )

    ulcer_v = gri_s["ulcer_index_mmol"]
    ulcer_word = "shallow/brief" if ulcer_v < 1.2 else ("moderate" if ulcer_v <= 2.5 else "sustained or tall")
    ulcer_bullet = (
        f"<strong>Excursion Ulcer Index ({ulcer_v:.2f} mmol/L):</strong> Measures the combined <em>height and duration</em> of out-of-range waves (0.00 means zero time outside range). Your score indicates {ulcer_word} excursions when readings leave {target_low:.1f}–{target_high:.1f} mmol/L."
    )

    meals_list = [e for e in (metabolic_events or []) if e.get("kind") == "MEAL"]
    if meals_list:
        meal_bullet = (
            f"<strong>Post-Meal Comparison ({len(meals_list)} logged meal{'s' if len(meals_list) != 1 else ''}):</strong> "
            "On the second tab below, every logged meal is lined up at minute 0 (0.0 change) so you can compare how high glucose rose above your pre-meal starting level over the following 3 hours."
        )
    else:
        meal_bullet = "<strong>Post-Meal Comparison:</strong> Log meals in the left sidebar to unlock automatic 3-hour post-meal response curves."

    _render_hc_novel_summary_card(
        eyebrow="Plain-English Summary · Risk Grid & Meal Response",
        headline=f"Your Composite Glycemia Risk Index is {gri_s['gri']:.1f}/100 ({zone_short}) — indicating {z_desc}.",
        bullets=[driver_bullet, ulcer_bullet, meal_bullet],
        how_to_read=(
            "<strong>Tab 1 (2D GRI Risk Plane):</strong> Closer to the <strong>bottom-left corner (Zone A, green)</strong> is calmer. Moving <em>right</em> means more low readings; moving <em>up</em> means more high readings. "
            "<strong>Tab 2 (Post-Meal Curves):</strong> The dotted horizontal line at <strong>0</strong> is whatever glucose level you started eating at; a curve reaching <strong>+4</strong> at 90m means glucose rose 4 mmol/L above where the meal started, while the thick green line shows your typical (median) meal curve."
        ),
        accent_color=gri_s["zone_color"],
    )

    from app.dashboard.polar_console2_analytics import _svg_sparkline

    _d_gri, _d_hypo, _d_hyper, _d_ulcer = [], [], [], []
    if df_filtered is not None and not df_filtered.empty and "glucose_mmol" in df_filtered.columns:
        _ts_g = "local_aest" if "local_aest" in df_filtered.columns else ("timestamp" if "timestamp" in df_filtered.columns else None)
        if _ts_g:
            _tmpg = df_filtered[[_ts_g, "glucose_mmol"]].dropna().copy()
            _tmpg["_d"] = pd.to_datetime(_tmpg[_ts_g], errors="coerce").dt.date
            for _, _grp in _tmpg.dropna(subset=["_d"]).groupby("_d", sort=True):
                _arr = pd.to_numeric(_grp["glucose_mmol"], errors="coerce").dropna().to_numpy(dtype=float)
                if _arr.size >= 6:
                    _vlow = float(np.mean(_arr < 3.0) * 100.0)
                    _low = float(np.mean((_arr >= 3.0) & (_arr < target_low)) * 100.0)
                    _high = float(np.mean((_arr > target_high) & (_arr <= 13.9)) * 100.0)
                    _vhigh = float(np.mean(_arr > 13.9) * 100.0)
                    _ch = _vlow + 0.8 * _low
                    _cy = _vhigh + 0.5 * _high
                    _d_hypo.append(_ch)
                    _d_hyper.append(_cy)
                    _d_gri.append(min(100.0, 3.0 * _ch + 1.6 * _cy))
                    _exc = np.maximum(0.0, np.maximum(target_low - _arr, _arr - target_high))
                    _d_ulcer.append(float(np.sqrt(np.mean(_exc ** 2))))

    def _render_s6c_spark_card(title: str, val_str: str, sub_str: str, vals: list, stroke: str, fill: str, tip: str) -> None:
        svg = _svg_sparkline(vals, stroke_hex=stroke, fill_rgba=fill)
        st.markdown(
            f"""
            <div title="{tip}" style="background:#161b22; border:1px solid #30363d; border-radius:14px; padding:14px 16px; margin-bottom:12px;">
                <div style="font-size:0.82rem; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; color:#b1bac4; margin-bottom:4px;">{title}</div>
                <div style="font-size:1.58rem; font-weight:800; color:#ffffff; line-height:1.15; margin-bottom:4px;">{val_str}</div>
                <div style="font-size:0.84rem; color:#8b949e;">{sub_str}</div>
                {svg}
            </div>
            """,
            unsafe_allow_html=True,
        )

    gc1, gc2, gc3, gc4 = st.columns(4, gap="medium")
    with gc1:
        _render_s6c_spark_card(
            "Glycemia Risk Index (GRI)",
            f"{gri_s['gri']:.1f} / 100",
            f"{gri_s['zone_label']} · {len(_d_gri)}d trend",
            _d_gri,
            "#3fb950",
            "rgba(63,185,80,0.14)",
            "Composite 0-100 risk score weighting both lows and highs.",
        )
    with gc2:
        _render_s6c_spark_card(
            "Hypo Risk Component (CHypo)",
            f"{gri_s['c_hypo']:.2f}%",
            "Weighted 3.0× in GRI",
            _d_hypo,
            "#ff7b72",
            "rgba(255,123,114,0.14)",
            "VLow(<3.0) + 0.8 × Low(3.0-3.9). Weighted 3.0× in GRI.",
        )
    with gc3:
        _render_s6c_spark_card(
            "Hyper Risk Component (CHyper)",
            f"{gri_s['c_hyper']:.2f}%",
            "Weighted 1.6× in GRI",
            _d_hyper,
            "#f2cc60",
            "rgba(242,204,96,0.14)",
            "VHigh(>13.9) + 0.5 × High(10.0-13.9). Weighted 1.6× in GRI.",
        )
    with gc4:
        _render_s6c_spark_card(
            "Glycemic Excursion Ulcer Index",
            f"{gri_s['ulcer_index_mmol']:.2f} mmol/L",
            "RMS depth × duration outside range",
            _d_ulcer,
            "#d2a8ff",
            "rgba(210,168,255,0.14)",
            "RMS depth × duration penalty outside 3.9-10.0 mmol/L (0.00 = zero time outside range).",
        )

    @st.fragment
    def _render_lazy_s6c_views() -> None:
        _g_views = ["🗺️ 2D GRI Risk Plane (Zones A–E)", "🍽️ Event-Aligned Post-Meal Curves (0 to +180m)"]
        _chosen_g = st.radio(
            "Select Risk & Meal Response View (loads on demand):",
            options=_g_views,
            index=0,
            horizontal=True,
            key="agp_s6c_lazy_view_radio",
        )
        _gri_fp = f"{gri_s['gri']}|{gri_s['c_hypo']}|{gri_s['c_hyper']}|{len(df_filtered)}|{len(metabolic_events or [])}"
        if _chosen_g == _g_views[0]:
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your overall Glycemia Risk Index (GRI) — a single clinical map balancing low-glucose risk (horizontal axis) against high-glucose risk (vertical axis), weighting lows more heavily for safety.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Find your plotted marker across <strong>Zones A to E</strong>: <strong>Zone A (bottom-left green)</strong> is lowest risk, while moving right signals more frequent lows and moving up signals more frequent highs.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(_cached_s6c_gri_fig(_gri_fp, gri_s), width="stretch")
        else:
            meal_fig = _cached_s6c_meal_fig(_gri_fp, df_filtered, metabolic_events)
            if meal_fig is not None:
                st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How your glucose responded during the 3 hours (0 to +180 minutes) after each logged meal, lined up at Meal Time = 0.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Compare individual meal curves starting from <strong>0 min</strong>: check how high the peak climbs around <strong>60–90 min</strong> and whether glucose settles back inside the 3.9–10.0 mmol/L band by <strong>180 min</strong> without crashing low.</div></div>", unsafe_allow_html=True)
                st.plotly_chart(meal_fig, width="stretch")
            else:
                _n_meals_here = sum(1 for e in (metabolic_events or []) if e.get("kind") == "MEAL")
                if _n_meals_here > 0:
                    st.info(f"Found {_n_meals_here} logged meal(s) in this period, waiting for at least 10+ minutes of post-meal CGM readings overlapping those timestamps.")
                else:
                    st.info("Log meals in the sidebar to compare aligned 0 → +180 minute post-meal glucose response curves here.")

    _render_lazy_s6c_views()


def _render_t1d_decision_and_logging_brief(
    audit: AGPStatisticalAudit,
    df_filtered: pd.DataFrame,
    metabolic_events: List[Dict[str, Any]],
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> None:
    """
    3-Pillar Type 1 Diabetes Pattern & Logging Intelligence Brief for Console 2:
    1. Upcoming Clock-Hour Habit & Recent Momentum Improvement (24h vs Multi-Day)
    2. Where Time-in-Range Is Won or Lost (4 Time Blocks + 1 AM -> 5 AM Basal Stability)
    3. Log Completeness & Exact Unlogged Spike Timestamps (Trains Your STGNN)
    """
    if df_filtered is None or df_filtered.empty or not audit.is_sufficient:
        return

    wdf = df_filtered.copy()
    if "timestamp" in wdf.columns:
        wdf["aest_dt"] = pd.to_datetime(wdf["timestamp"], utc=True, errors="coerce").dt.tz_convert(AEST_TZ)
    else:
        raw_s = pd.to_datetime(wdf["local_aest"], errors="coerce")
        wdf["aest_dt"] = raw_s.dt.tz_localize(AEST_TZ, ambiguous="NaT", nonexistent="shift_forward") if getattr(raw_s.dt, "tz", None) is None else raw_s.dt.tz_convert(AEST_TZ)
    wdf["g"] = pd.to_numeric(wdf["glucose_mmol"], errors="coerce")
    wdf = wdf.dropna(subset=["aest_dt", "g"]).sort_values("aest_dt")
    if wdf.empty:
        return

    # 1. Compare last 24h TIR against full multi-day window + check upcoming 2-hour historical clock habit
    now_dt = wdf["aest_dt"].iloc[-1]
    last24 = wdf[wdf["aest_dt"] >= (now_dt - timedelta(hours=24))]["g"]
    tir_24 = float(((last24 >= target_low) & (last24 <= target_high)).mean() * 100.0) if len(last24) >= 20 else audit.target_pct
    tbr_24 = float((last24 < target_low).mean() * 100.0) if len(last24) >= 20 else audit.below_target_total_pct
    tir_diff = tir_24 - audit.target_pct

    curr_slot = now_dt.hour * 2 + (now_dt.minute // 30)
    upcoming_slots = [(curr_slot + k) % 48 for k in (1, 2, 3, 4)]  # Next 2 hours on 24h AGP clock
    p_bins = audit.profile_bins_df
    up_sub = p_bins[p_bins["slot_idx"].isin(upcoming_slots)].dropna(subset=["p50"])
    if not up_sub.empty:
        min_p25 = float(up_sub["p25"].min())
        max_p50 = float(up_sub["p50"].max())
        win_lbl = f"{p_bins.loc[upcoming_slots[0], 'time_12h']}–{p_bins.loc[upcoming_slots[-1], 'time_12h']}"
        if min_p25 < target_low:
            clock_habit = f"⚠️ <strong>Upcoming 2-Hr Historical Habit ({win_lbl}):</strong> Lower-quartile readings dipped to <strong>{min_p25:.1f} mmol/L</strong> in this clock window on past days — watch active evening NovoRapid IOB in Console 1 so a late correction doesn't overshoot."
            c1_border = "#d29922"
        elif max_p50 > target_high:
            clock_habit = f"📈 <strong>Upcoming 2-Hr Historical Habit ({win_lbl}):</strong> Multi-day median typically runs elevated (<strong>{max_p50:.1f} mmol/L</strong>) during this evening/overnight window."
            c1_border = "#58a6ff"
        else:
            clock_habit = f"✅ <strong>Upcoming 2-Hr Historical Habit ({win_lbl}):</strong> Multi-day median stays in range (up to <strong>{max_p50:.1f} mmol/L</strong>, 25th pct floor <strong>{min_p25:.1f} mmol/L</strong>)."
            c1_border = "#2ea043"
    else:
        clock_habit = "Accumulating multi-day readings for upcoming clock-hour habit."
        c1_border = "#58a6ff"

    # 2. 4-Block Time-of-Day Breakdown & 1 AM -> 5 AM Overnight Basal Stability
    wdf["hr"] = wdf["aest_dt"].dt.hour
    blocks = [
        ("Overnight 12a–6a", wdf[(wdf["hr"] >= 0) & (wdf["hr"] < 6)]),
        ("Morning 6a–12p", wdf[(wdf["hr"] >= 6) & (wdf["hr"] < 12)]),
        ("Afternoon 12p–6p", wdf[(wdf["hr"] >= 12) & (wdf["hr"] < 18)]),
        ("Evening 6p–12a", wdf[(wdf["hr"] >= 18) & (wdf["hr"] < 24)]),
    ]
    block_stats = []
    for b_name, b_sub in blocks:
        if len(b_sub) < 10:
            continue
        bg = b_sub["g"]
        block_stats.append((
            b_name,
            float(((bg >= target_low) & (bg <= target_high)).mean() * 100.0),
            float((bg > target_high).mean() * 100.0),
            float((bg < target_low).mean() * 100.0),
            float(bg.median()),
        ))
    worst_tar = max(block_stats, key=lambda x: x[2]) if block_stats else None

    n_1am, n_5am = wdf[wdf["hr"] == 1]["g"], wdf[wdf["hr"] == 5]["g"]
    if len(n_1am) >= 15 and len(n_5am) >= 15:
        ov_d = float(n_5am.median() - n_1am.median())
        basal_msg = (
            f"<strong>Overnight Basal Audit (1 AM → 5 AM):</strong> {ov_d:+.1f} mmol/L median drift ({n_1am.median():.1f} → {n_5am.median():.1f} mmol/L)."
        )
    else:
        basal_msg = "<strong>Overnight Basal Audit:</strong> Accumulating clean 1 AM → 5 AM nights."

    # 3. Logging Completeness & Unlogged Rapid Rises
    meals_logged = [e for e in (metabolic_events or []) if e.get("kind") == "MEAL"]
    bolus_logged = [e for e in (metabolic_events or []) if e.get("kind") == "BOLUS"]
    basal_logged = [e for e in (metabolic_events or []) if e.get("kind") == "BASAL"]
    dur_d = max(1.0, audit.quality.duration_days)
    exp_meals = max(3.0, round(dur_d * 3.0))
    meal_pct = min(100.0, (len(meals_logged) / exp_meals) * 100.0)
    meals_24h = [m for m in meals_logged if m["aest_dt"] >= (now_dt - timedelta(hours=24))]

    up_excs = [e for e in (audit.excursions or []) if e.direction == "upward"]
    unlogged_rises = [
        e for e in up_excs
        if not any(-30.0 <= (((e.timestamp_aest if e.timestamp_aest.tzinfo else e.timestamp_aest.replace(tzinfo=AEST_TZ)) - m["aest_dt"]).total_seconds() / 60.0) <= 135.0 for m in meals_logged)
    ]
    missed_str = ", ".join(f"<strong>{e.time_str}</strong> ({e.glucose_mmol:.1f})" for e in unlogged_rises[-3:]) or "None!"

    tir_gap = max(0.0, 70.0 - audit.target_pct)
    hrs_needed = (tir_gap / 100.0) * 24.0

    st.markdown('<div class="agp-section-title">🎯 T1D Pattern, Time-Block & Data-Logging Coach</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">Connects your multi-day patterns to upcoming clock-hour habits, pinpoints which 6-hour block costs the most Time-in-Range, and flags missed meal logs to sharpen STGNN forecasts. <em>(For 1-minute live trend & active IOB, use Console 1.)</em></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        trend_badge = (
            f"Last 24h TIR is <strong>{tir_24:.1f}%</strong> ({tir_diff:+.1f}% vs {dur_d:.1f}d average of {audit.target_pct:.1f}%, with {tbr_24:.1f}% lows)."
        )
        st.markdown(
            f"""
            <div class="agp-card" style="border-left:5px solid {c1_border};">
                <div class="agp-card-label">1. Recent Trajectory & Next 2-Hr Habit</div>
                <div class="agp-card-desc" style="color:#f0f6fc;">{trend_badge}</div>
                <div class="agp-card-meta" style="color:#c9d1d9;">{clock_habit}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        gap_txt = (
            f"Need <strong>+{tir_gap:.1f}% TIR</strong> (~<strong>{hrs_needed:.1f} hr/day</strong> moved under 10.0) to hit 70% multi-day target."
            if tir_gap > 0 else f"<strong>Exceeding 70% multi-day TIR target ({audit.target_pct:.1f}%)!</strong>"
        )
        blks_html = "".join(
            f"<li><strong>{bn}:</strong> TIR <strong>{bt:.0f}%</strong> (High {bh:.0f}% · Low {bl:.1f}% · Med {bm:.1f})</li>"
            for bn, bt, bh, bl, bm in block_stats
        )
        lever_txt = f"Biggest high-glucose block: <strong>{worst_tar[0]}</strong> ({worst_tar[2]:.0f}% &gt;10.0)." if worst_tar else ""
        st.markdown(
            f"""
            <div class="agp-card" style="border-left:5px solid #58a6ff;">
                <div class="agp-card-label">2. Where Time-in-Range Is Won or Lost</div>
                <div class="agp-card-desc">{gap_txt}<ul style="margin:6px 0; padding-left:17px; font-size:0.89rem;">{blks_html}</ul></div>
                <div class="agp-card-meta" style="color:#c9d1d9;">{lever_txt}<br>{basal_msg}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        l_col = "#2ea043" if len(meals_24h) >= 3 else "#ffa657"
        st.markdown(
            f"""
            <div class="agp-card" style="border-left:5px solid {l_col};">
                <div class="agp-card-label">3. Log Completeness (Trains STGNN)</div>
                <div class="agp-card-desc">
                    <strong>Last 24h Meals Logged:</strong> <strong>{len(meals_24h)}</strong> (6.4d total: {len(meals_logged)}/about {exp_meals:.0f} est. meals, {meal_pct:.0f}%)<br>
                    <strong>Insulin Logs:</strong> {len(bolus_logged)} boluses · {len(basal_logged)}/{max(1, round(dur_d))} basals<br>
                    <strong>Unlogged Rapid Rises:</strong> <strong>{len(unlogged_rises)}</strong> of {len(up_excs)} sharp jumps.
                </div>
                <div class="agp-card-meta" style="color:#c9d1d9;">
                    📝 Recent unlogged jumps: {missed_str}. Use the sidebar <em>Minutes ago</em> field to backfill missed meals!
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def _cached_kinematics_by_fingerprint(fp_key: str, _df_in: pd.DataFrame) -> pd.DataFrame:
    """Caches 1st/2nd/3rd glucose derivative resampling keyed by dataframe window fingerprint."""
    return _compute_glucose_kinematics_df(_df_in)


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def _cached_s6_excursion_fig(fp: str, _audit: Any, _events: Any) -> go.Figure:
    return _build_redesigned_excursion_figure(_audit, metabolic_events=_events)


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def _cached_s6b_kin_stack_fig(fp: str, _kin_df: pd.DataFrame, _events: Any) -> go.Figure:
    return _build_kinematics_stack_figure(_kin_df, metabolic_events=_events)


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def _cached_s6c_gri_fig(fp: str, gri_stats: Dict[str, Any]) -> go.Figure:
    return _build_gri_2d_zone_figure(gri_stats)


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def _cached_s6c_meal_fig(fp: str, _df_filtered: pd.DataFrame, _events: Any) -> Optional[go.Figure]:
    return _build_event_aligned_meal_response_figure(_df_filtered, _events)


def _get_fast_kinematics_df(df_filtered: pd.DataFrame) -> pd.DataFrame:
    if df_filtered is None or df_filtered.empty:
        return pd.DataFrame()
    t_col = "aest_dt" if "aest_dt" in df_filtered.columns else df_filtered.columns[0]
    fp = f"{len(df_filtered)}|{df_filtered[t_col].iloc[0]}|{df_filtered[t_col].iloc[-1]}|{float(df_filtered['glucose_mmol'].iloc[-1]):.3f}"
    return _cached_kinematics_by_fingerprint(fp, df_filtered)


def render_human_centred_agp_console2(
    cgm_df: pd.DataFrame,
    local_scope: Optional[Dict[str, Any]] = None,
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> None:
    """
    Renders the complete human-centred Console 2 (Ambulatory Glucose Profile) interface.
    """
    _inject_agp_css()
    local_scope = local_scope or {}

    # Preserve upstream MAGE if already computed inside dashboard.py's existing engine
    upstream_overrides: Dict[str, Any] = {}
    for cand_mage in ("mage_mmol", "mage_val", "mage"):
        if local_scope.get(cand_mage) is not None:
            upstream_overrides["mage_mmol"] = local_scope[cand_mage]
            break
    if isinstance(local_scope.get("agp_stats"), dict) and local_scope["agp_stats"].get("mage_mmol") is not None:
        upstream_overrides["mage_mmol"] = local_scope["agp_stats"]["mage_mmol"]

    # Reporting horizon selector (24h, 7d, 14d, 30d, 90d, All time) — queries PG16 directly so sidebar 24h cap never starves AGP
    hdr_col1, hdr_col2 = st.columns([2.2, 1.2])
    with hdr_col1:
        st.markdown("## Historical Glucose Profile & Patterns (AGP)")
        st.caption(
            "Non-clinical historical statistics & time-of-day pattern companion — summarizes past sensor data only, not for insulin dosing decisions."
        )
    with hdr_col2:
        period_sel = st.selectbox(
            "Profile horizon:",
            options=[
                "Last 24 hours",
                "Last 7 days",
                "Last 14 days",
                "Last 30 days",
                "Last 90 days",
                "All time",
            ],
            index=2,  # Default to 14-day standard AGP profile
            key="agp_c2_window_select",
        )

    df_filtered = _resolve_agp_horizon_dataframe(cgm_df, period_sel, local_scope)
    if period_sel != "All time":
        upstream_overrides = {}

    audit = compute_and_audit_agp_statistics(
        df_filtered,
        target_low=target_low,
        target_high=target_high,
        upstream_overrides=upstream_overrides,
    )
    expl = generate_agp_human_explanations(audit, target_low=target_low, target_high=target_high)
    q = audit.quality

    # STAGE 9 — REPORTING PERIOD & DATA QUALITY TRANSPARENCY BAR
    try:
        from app.ml.forecast_audit import fetch_brisbane_thermal_context as _c2_fetch_th
        _c2_th = _c2_fetch_th()
        _c2_th_str = f"{_c2_th.get('apparent_temp_c', 24.5):.1f}°C feels-like (PK Perfusion ×{_c2_th.get('vasodilation_factor', 1.0):.2f})"
    except Exception:
        _c2_th_str = "24.5°C baseline (×1.00)" 
    if q.start_aest and q.end_aest:
        start_s = q.start_aest.strftime("%-d %b %Y, %-I:%M %p")
        end_s = q.end_aest.strftime("%-d %b %Y, %-I:%M %p")
        src_badge = "SIMULATED DATA PRESENT" if q.has_simulated_data else ("REAL SENSOR & IMPORTED ARCHIVE" if len(q.data_sources) > 1 else f"SOURCE: {', '.join(q.data_sources)}")
        multiday_msg = (
            f"Single-day / short-window dataset ({q.duration_days:.1f} days across {q.distinct_calendar_days} calendar date(s)) — "
            "a 24-hour AGP typically combines 14 days of readings to reflect multi-day habits."
            if q.duration_days < MIN_DAYS_FOR_MULTIDAY_AGP
            else f"Multi-day dataset spanning {q.duration_days:.1f} days ({q.distinct_calendar_days} calendar dates combined into 24-hour time slots)."
        )
        st.markdown(
            f"""
            <div class="agp-context-bar" role="region" aria-label="Reporting period and data quality">
                <div>
                    <strong>📅 Reporting Period:</strong> {start_s} → {end_s} ({q.timezone_name}) &nbsp;·&nbsp;
                    <strong>Duration:</strong> {q.duration_hours:.1f} hours ({q.duration_days:.1f} days)
                </div>
                <div style="margin-top:4px;">
                    <strong>📊 Observations:</strong> <strong>{q.n_dedup_obs}</strong> CGM readings
                    ({q.sampling_description}) &nbsp;·&nbsp;
                    <strong>Timeline Coverage:</strong> {q.expected_coverage_pct:.0f}% &nbsp;·&nbsp;
                    <strong>{src_badge}</strong> &nbsp;·&nbsp;
                    <strong>🌡️ NODE-12 Thermal Context:</strong> {_c2_th_str}
                </div>
                <div style="margin-top:4px; color:#b1bac4; font-size:0.91rem;">
                    ℹ️ {multiday_msg}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not audit.is_sufficient or audit.median_mmol is None:
        st.warning(expl.action_state_body)
        return

    # T1D PATTERN, TIME-BLOCK & DATA-LOGGING COACH BRIEF
    _top_events = _fetch_agp_metabolic_events(
        start_aest=q.start_aest,
        end_aest=q.end_aest,
        tenant_id=local_scope.get("active_tenant"),
    )
    _render_t1d_decision_and_logging_brief(
        audit=audit,
        df_filtered=df_filtered,
        metabolic_events=_top_events,
        target_low=target_low,
        target_high=target_high,
    )

    # SECTION 1 — YOUR GLUCOSE OVERVIEW (Visual Hierarchy #1)
    st.markdown('<div class="agp-section-title">1. Your Glucose Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">Key historical summary measurements across the selected reporting window, translated into plain English.</div>',
        unsafe_allow_html=True,
    )

    # Prominent Time in Range Card + Horizontal Distribution Bar
    st.markdown(
        f"""
        <div class="agp-card-highlight" role="region" aria-label="Time in Range overview">
            <div class="agp-card-label">Time in Range ({target_low:.1f}–{target_high:.1f} mmol/L)</div>
            <div style="display:flex; flex-wrap:wrap; align-items:baseline; gap:24px;">
                <div class="agp-card-val" style="font-size:2.55rem; color:#7ee787; margin-bottom:2px;">{audit.target_pct:.1f}%</div>
                <div style="font-size:1.05rem; color:#e6edf3;">
                    <strong>Within target:</strong> {audit.target_pct:.1f}% &nbsp;·&nbsp;
                    <span style="color:#ffa198;"><strong>Below target (&lt;{target_low:.1f}):</strong> {audit.below_target_total_pct:.1f}%</span> &nbsp;·&nbsp;
                    <span style="color:#e3b341;"><strong>Above target (&gt;{target_high:.1f}):</strong> {audit.above_target_total_pct:.1f}%</span>
                </div>
            </div>
            <div class="agp-card-desc" style="margin-top:6px;">
                This shows how much of the recorded observations your glucose was within, below or above your configured target range.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tir_bar = go.Figure()
    tir_bar.add_trace(go.Bar(y=["Distribution"], x=[audit.below_target_total_pct], name=f"Below (<{target_low:.1f}): {audit.below_target_total_pct:.1f}%", orientation="h", marker_color="#f85149"))
    tir_bar.add_trace(go.Bar(y=["Distribution"], x=[audit.target_pct], name=f"Within Target ({target_low:.1f}–{target_high:.1f}): {audit.target_pct:.1f}%", orientation="h", marker_color="#2ea043"))
    tir_bar.add_trace(go.Bar(y=["Distribution"], x=[audit.above_target_total_pct], name=f"Above (>{target_high:.1f}): {audit.above_target_total_pct:.1f}%", orientation="h", marker_color="#e3b341"))
    tir_bar.update_layout(
        barmode="stack",
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=88,
        margin=dict(l=8, r=8, t=4, b=24),
        xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False, tickfont=dict(size=12)),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=12.5)),
    )
    st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your overall Time-in-Range balance across the selected multi-day window.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Look at the <strong>green segment</strong> first (time between 3.9 and 10.0 mmol/L — clinical consensus generally aims for 70%+), then check the <strong>red segment on the left</strong> for any low-glucose exposure (<3.9 mmol/L, aim for under 4%) and <strong>amber on the right</strong> for highs (>10.0 mmol/L).</div></div>", unsafe_allow_html=True)
    st.plotly_chart(tir_bar, width="stretch")

    # Remaining 5 Overview Cards in a clean responsive grid (3 top + 2 bottom)
    ov1, ov2, ov3 = st.columns(3)
    with ov1:
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Median Glucose</div>
                <div class="agp-card-val">{audit.median_mmol:.2f} <span style="font-size:1.1rem; font-weight:600; color:#b1bac4;">mmol/L</span></div>
                <div class="agp-card-desc">
                    This is the middle glucose reading in your recorded dataset. Half of your readings were higher and half were lower.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ov2:
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Average Glucose</div>
                <div class="agp-card-val">{audit.mean_mmol:.2f} <span style="font-size:1.1rem; font-weight:600; color:#b1bac4;">mmol/L</span></div>
                <div class="agp-card-desc">
                    This is the arithmetic average of all available glucose readings during the reporting period.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ov3:
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Glucose Variability (CV)</div>
                <div class="agp-card-val">{audit.cv_pct:.1f}%</div>
                <div class="agp-card-desc">
                    This measures how much your glucose readings fluctuate relative to your average glucose.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    ov4, ov5 = st.columns(2)
    with ov4:
        gmi_maturity = (
            f"Preliminary ({q.duration_days:.1f}d recorded; 10–14+ days recommended)"
            if q.duration_days < MIN_DAYS_FOR_GMI_CONFIDENCE
            else f"{q.duration_days:.1f}-day window ({q.n_dedup_obs} CGM readings)"
        )
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Estimated GMI</div>
                <div class="agp-card-val">{audit.gmi_pct:.2f}%</div>
                <div class="agp-card-desc">
                    This is a glucose-derived estimate of your Glucose Management Indicator (derived from your {audit.mean_mmol:.2f} mmol/L average glucose). It is <strong>not</strong> a laboratory HbA1c result.
                </div>
                <div class="agp-card-meta">
                    Period &amp; Source: {gmi_maturity} · {q.n_dedup_obs} sensor readings ({', '.join(q.data_sources)})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ov5:
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Glucose Distribution (Typical Spread)</div>
                <div class="agp-card-val" style="font-size:1.65rem;">
                    {audit.q25_mmol:.1f}–{audit.q75_mmol:.1f} <span style="font-size:1.0rem; font-weight:600; color:#b1bac4;">mmol/L (Middle 50%)</span>
                </div>
                <div class="agp-card-desc">
                    <strong>Middle 50% (Interquartile Range):</strong> Half of all readings landed between <strong>{audit.q25_mmol:.2f}</strong> and <strong>{audit.q75_mmol:.2f} mmol/L</strong>.<br>
                    <strong>Central 80% (10th–90th Percentile):</strong> 8 out of 10 readings landed between <strong>{audit.p10_mmol:.2f}</strong> and <strong>{audit.p90_mmol:.2f} mmol/L</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # SECTION 2 — YOUR GLUCOSE PATTERNS EXPLAINED + DO I NEED TO DO ANYTHING? (Hierarchy #2)
    st.markdown('<div class="agp-section-title">2. Your Glucose Patterns Explained & Review Status</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Plain-English takeaways summarizing your biggest time-of-day strengths, trouble spots, and meal-logging coverage.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Read the three summary cards from left to right: <strong>Card 1</strong> flags what typically happens over the next 2 hours of the clock, <strong>Card 2</strong> compares overnight vs. daytime control, and <strong>Card 3</strong> shows whether any big glucose spikes lacked a meal log.</div></div>", unsafe_allow_html=True)
    p_col1, p_col2 = st.columns([1.35, 1.0], gap="medium")
    with p_col1:
        bullets_html = "".join(
            f'<li style="margin-bottom:9px;"><strong>{lbl}:</strong> {txt_b}</li>'
            for lbl, txt_b in expl.patterns_bullets
        )
        st.markdown(
            f"""
            <div class="agp-card" role="region" aria-label="Your glucose patterns explained">
                <div class="agp-card-label">Your Glucose Patterns Explained</div>
                <ul style="margin:8px 0 0 0; padding-left:18px; color:#e6edf3; font-size:0.99rem; line-height:1.55;">
                    {bullets_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_col2:
        st.markdown(
            f"""
            <div class="agp-card agp-action-{expl.action_state_code}" role="region" aria-label="Do I need to do anything">
                <div class="agp-card-label">Do I Need To Do Anything?</div>
                <div style="font-size:1.12rem; font-weight:800; color:#ffffff; margin-bottom:10px;">
                    {expl.action_state_icon} {expl.action_state_title}
                </div>
                <div style="font-size:0.99rem; color:#e6edf3; line-height:1.55;">
                    {expl.action_state_body}
                </div>
                <div class="agp-card-meta" style="color:#c9d1d9;">
                    🧭 {expl.action_state_caveat}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # SECTION 3 — TIME SPENT IN EACH GLUCOSE RANGE (Hierarchy #3)
    st.markdown('<div class="agp-section-title">3. Time Spent in Each Glucose Range</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> A detailed five-tier breakdown separating mild highs and lows from more urgent extremes, converted into everyday hours and minutes.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Focus first on keeping <strong>Very Low (<3.0 mmol/L)</strong> near zero and <strong>Low (3.0–3.8 mmol/L)</strong> minimal for safety, then work on shifting yellow/orange high-glucose hours back into the <strong>green Target Range (3.9–10.0 mmol/L)</strong>.</div></div>", unsafe_allow_html=True)
    completeness_clause = (
        f"Percentages cover {q.n_dedup_obs} observations across about {audit.covered_hours:.1f} hours of active sensor coverage."
        + (
            f" Note: Timeline coverage is {q.expected_coverage_pct:.0f}% (incomplete period), so durations reflect recorded coverage rather than a continuous 24-hour clock."
            if q.expected_coverage_pct < 90.0
            else ""
        )
    )
    st.markdown(f'<div class="agp-section-sub">{completeness_clause}</div>', unsafe_allow_html=True)

    range_specs = [
        ("🔴 Urgent Low", "Below 3.0 mmol/L", audit.urgent_low_pct, "#f85149", "Readings significantly below your target floor."),
        ("🟠 Low", "3.0 to below 3.9 mmol/L", audit.low_pct, "#ff7b72", "Readings moderately below your configured target floor."),
        ("🟢 Target Range", "3.9–10.0 mmol/L", audit.target_pct, "#2ea043", "Readings inside your configured Australian target glucose range."),
        ("🟡 Elevated", "Above 10.0 to 13.9 mmol/L", audit.elevated_pct, "#e3b341", "Readings moderately above your configured target ceiling."),
        ("🟧 High", "Above 13.9 mmol/L", audit.high_pct, "#ffa657", "Readings substantially above your configured target ceiling."),
    ]

    for title_r, band_r, pct_r, col_r, desc_r in range_specs:
        approx_dur = _fmt_duration_hours(audit.covered_hours * (pct_r / 100.0))
        st.markdown(
            f"""
            <div class="agp-range-row" style="border-left: 5px solid {col_r};">
                <div style="min-width:230px;">
                    <strong style="font-size:1.03rem; color:#ffffff;">{title_r}</strong>
                    <span style="color:#b1bac4; font-size:0.93rem;"> ({band_r})</span>
                    <div style="color:#8b949e; font-size:0.89rem; margin-top:2px;">{desc_r}</div>
                </div>
                <div style="text-align:right;">
                    <span style="font-size:1.25rem; font-weight:800; color:#ffffff;">{pct_r:.1f}%</span>
                    <div style="color:#b1bac4; font-size:0.88rem;">{approx_dur}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tight_dur = _fmt_duration_hours(audit.covered_hours * (audit.tight_subset_pct / 100.0))
    st.caption(
        f"✅ **Category total validation:** The 5 mutually exclusive ranges above sum to **{audit.exclusive_bands_sum_pct:.1f}%** (100% within rounding).  \n"
        f"🎯 **Tight Range Subset (3.9–7.8 mmol/L): `{audit.tight_subset_pct:.1f}%` ({tight_dur})** — "
        "This is a narrower subset *already counted inside* your 3.9–10.0 mmol/L Target Range above, so it is shown separately rather than added to the 100% total."
    )

    # SECTION 4 — GLUCOSE PROFILE ACROSS SELECTED HORIZON (24h, 7d, 14d, 30d, 90d, All time)
    _req_days = AGP_PROFILE_HORIZONS.get(period_sel, (14, 30000))[0]
    _coverage_badge = (
        f"{q.duration_days:.1f}d recorded across {q.distinct_calendar_days} calendar day(s)"
        if (_req_days is not None and q.duration_days < _req_days * 0.85 and _req_days > 1)
        else f"{q.distinct_calendar_days} calendar day(s), n={q.n_dedup_obs:,}"
    )
    st.markdown(
        f'<div class="agp-section-title">4. Glucose Profile — {period_sel.title()} ({_coverage_badge})</div>',
        unsafe_allow_html=True,
    )

    # Quick profile horizon pill selector right above Section 4 synced with top dropdown
    st.caption(
        "Switch profile horizon at the top right (**Last 24 hours · 7 days · 14 days · 30 days · 90 days · All time**). "
        "**Note:** Shaded ribbons show past historical distributions — never a future STGNN prediction."
    )

    _long_fig = _build_multiday_longitudinal_profile_figure(
        df_filtered, target_low=target_low, target_high=target_high
    )
    if _long_fig is not None and period_sel != "Last 24 hours":
        tab_diurnal, tab_multiday = st.tabs(
            [
                f"🕒 Time-of-Day Diurnal AGP ({period_sel} folded onto 24h clock)",
                f"📆 Day-by-Day Trend Profile ({period_sel} daily ribbons)",
            ]
        )
        with tab_diurnal:
            agp_fig = _build_redesigned_agp_figure(
                audit.profile_bins_df, target_low=target_low, target_high=target_high
            )
            st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your typical 24-hour daily glucose rhythm — folding multiple days onto one Midnight-to-Midnight clock to reveal recurring trouble spots (like morning rises or post-dinner highs).</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> The <strong>solid green line</strong> is your typical (median) glucose at each hour. A <strong>narrow teal/blue ribbon</strong> means your glucose behaves consistently at that time of day; a <strong>wide bulging ribbon</strong> means results vary widely from day to day at that hour.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(agp_fig, width="stretch")
        with tab_multiday:
            st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How your daily glucose average and day-to-day spread have shifted across consecutive calendar days.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Follow the central line across dates to spot multi-day drift (such as illness, stress, or active weekends) and check whether each day's shaded ribbon stays mostly between the 3.9 and 10.0 mmol/L target lines.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(_long_fig, width="stretch")
            st.caption(
                f"Shows how your daily median glucose, middle 50% (IQR), and 10th–90th percentile spread evolved across each calendar day in **{period_sel.lower()}**."
            )
    else:
        agp_fig = _build_redesigned_agp_figure(
            audit.profile_bins_df, target_low=target_low, target_high=target_high
        )
        st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Your 24-hour glucose profile folded onto a Midnight-to-Midnight clock.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Keep the <strong>green median line</strong> and shaded bands inside the <strong>3.9–10.0 mmol/L target corridor</strong>. Bulges above 10.0 or dips near 3.9 pinpoint times of day worth reviewing.</div></div>", unsafe_allow_html=True)
        st.plotly_chart(agp_fig, width="stretch")

    with st.expander("📖 What do the lines and shaded bands on this 24-hour profile mean?", expanded=False):
        st.markdown(
            "- **🟢 MEDIAN (Green line):** The middle glucose reading at each 30-minute time-of-day slot (half of historical readings in that slot were higher, half were lower).\n"
            "- **🩵 MIDDLE 50% (Inner teal band, 25th–75th percentile):** The central distribution where half of your historical readings fell at that time of day.\n"
            "- **🔵 10TH–90TH PERCENTILE (Outer blue band):** The wider distribution covering the central 80% of your historical readings.\n"
            f"- **🟩 TARGET RANGE ({target_low:.1f}–{target_high:.1f} mmol/L):** Your configured target glucose zone.\n"
            f"- **How days are combined:** Each 30-minute clock slot groups readings taken at that time of day across **{q.distinct_calendar_days} calendar date(s)**. "
            + (
                f"Because this dataset spans **{q.duration_days:.1f} days**, most clock slots currently reflect only 1–2 days of readings rather than a multi-week distribution."
                if q.duration_days < MIN_DAYS_FOR_MULTIDAY_AGP
                else f"**{q.bins_with_multiday_support} of 48** half-hour slots currently have 3 or more days of observations."
            )
        )

    # SECTION 5 — HOW MUCH DOES YOUR GLUCOSE FLUCTUATE? (Separated CV & MAGE — Hierarchy #5)
    st.markdown('<div class="agp-section-title">5. How Much Does Your Glucose Fluctuate?</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How smooth or 'roller-coaster' your glucose readings are — because two people can have the exact same average glucose while one has gentle waves and the other has sharp highs and lows.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> <strong>Left card (CV %):</strong> Measures overall bounce relative to your average — <strong>under 36%</strong> generally indicates steadier, lower-risk daily control. <strong>Right card (MAGE):</strong> Measures the average height (in mmol/L) of your biggest daily peaks-to-valleys — <strong>smaller mmol/L swings</strong> mean gentler post-meal peaks and recoveries. Mini-sparklines at the bottom track whether your daily steadiness is trending flatter over time.</div></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">Two complementary measures of glucose steadiness, separated so each is easy to interpret.</div>',
        unsafe_allow_html=True,
    )
    from app.dashboard.polar_console2_analytics import _svg_sparkline

    _s5_df = locals().get("df_filtered")
    if _s5_df is None or getattr(_s5_df, "empty", True):
        _s5_df = cgm_df
    _daily_cv, _daily_mage = [], []
    if _s5_df is not None and not _s5_df.empty and "glucose_mmol" in _s5_df.columns:
        _ts_c = "local_aest" if "local_aest" in _s5_df.columns else ("timestamp" if "timestamp" in _s5_df.columns else None)
        if _ts_c:
            _tmp5 = _s5_df[[_ts_c, "glucose_mmol"]].dropna().copy()
            _tmp5["_d"] = pd.to_datetime(_tmp5[_ts_c], errors="coerce").dt.date
            for _, _grp in _tmp5.dropna(subset=["_d"]).groupby("_d", sort=True):
                _gv = pd.to_numeric(_grp["glucose_mmol"], errors="coerce").dropna()
                if len(_gv) >= 6:
                    _m = float(_gv.mean())
                    if _m > 0:
                        _daily_cv.append(float(_gv.std(ddof=1) / _m * 100.0))
                    try:
                        _mg_res = _compute_preserved_mage(_gv)
                        _mg_v = _mg_res[0] if isinstance(_mg_res, tuple) else _mg_res
                        if _mg_v is not None and np.isfinite(float(_mg_v)):
                            _daily_mage.append(float(_mg_v))
                    except Exception:
                        pass

    _cv_svg = _svg_sparkline(_daily_cv, stroke_hex="#58a6ff", fill_rgba="rgba(88,166,255,0.14)")
    _mage_svg = _svg_sparkline(_daily_mage, stroke_hex="#f2cc60", fill_rgba="rgba(242,204,96,0.14)")

    vc1, vc2 = st.columns(2, gap="medium")
    with vc1:
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Coefficient of Variation (CV)</div>
                <div class="agp-card-val">{audit.cv_pct:.1f}%</div>
                <div class="agp-card-desc">
                    CV describes how much your glucose readings fluctuate relative to your average glucose ({expl.variability_level_word} variation observed).
                </div>
                <div class="agp-card-meta">
                    Reference context: Diabetes technology consensus commonly uses 36% as a general reference boundary between lower and higher relative variability.
                </div>
                {_cv_svg}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with vc2:
        mage_disp = f"{audit.mage_mmol:.2f} mmol/L" if audit.mage_mmol is not None else "Insufficient data"
        st.markdown(
            f"""
            <div class="agp-card">
                <div class="agp-card-label">Mean Amplitude of Glycemic Excursions (MAGE)</div>
                <div class="agp-card-val">{mage_disp}</div>
                <div class="agp-card-desc">
                    MAGE estimates the typical size of significant upward and downward glucose excursions (swings larger than 1 standard deviation).
                </div>
                <div class="agp-card-meta">
                    Data status: {audit.mage_note}
                </div>
                {_mage_svg}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("ℹ️ Technical explanation: How do CV and MAGE differ?", expanded=False):
        st.markdown(
            "- **CV (Coefficient of Variation):** Calculated as `(Standard Deviation ÷ Mean Glucose) × 100`. It measures overall spread relative to your average level.\n"
            "- **MAGE (Mean Amplitude of Glycemic Excursions):** Measures the average peak-to-trough height (in `mmol/L`) of major swings that exceed 1 standard deviation of the dataset, ignoring minor sensor ripple."
        )

    # SECTION 6 — UNUSUAL GLUCOSE FLUCTUATIONS (Redesigned Robust MAD Z-Score Detector — Hierarchy #6)
    import time as _s6_time
    _s6_t0 = _s6_time.perf_counter()
    st.markdown('<div class="agp-section-title">6. Unusual Glucose Fluctuations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">'
        "This analysis looks for glucose movements that differ substantially from the surrounding pattern of readings. "
        "A statistical anomaly flags an unusually sharp local change, which does not necessarily represent a clinically significant event — "
        "and having zero statistical anomalies does not guarantee absence of clinical risk."
        "</div>",
        unsafe_allow_html=True,
    )

    _t_ev0 = _s6_time.perf_counter()
    _agp_events_early = _fetch_agp_metabolic_events(
        start_aest=q.start_aest,
        end_aest=q.end_aest,
        tenant_id=local_scope.get("active_tenant"),
    )
    _ms_ev = (_s6_time.perf_counter() - _t_ev0) * 1000.0
    _t_z0 = _s6_time.perf_counter()
    _s6_head, _s6_bullets, _s6_howto, _s6_col = _summarize_section6_excursions_hc(audit, _agp_events_early)
    _render_hc_novel_summary_card(
        eyebrow="Plain-English Summary · Unusual Fluctuation Detector",
        headline=_s6_head,
        bullets=_s6_bullets,
        how_to_read=_s6_howto,
        accent_color=_s6_col,
    )

    zc1, zc2, zc3, zc4 = st.columns(4)
    with zc1:
        st.metric(
            "Latest Fluctuation Score",
            f"{audit.current_robust_z:+.2f}" if audit.current_robust_z is not None else "N/A",
            help="Positive values (+) mean glucose rose faster/higher than surrounding readings; negative values (-) mean glucose dropped below the local baseline.",
        )
    with zc2:
        st.metric(
            "Largest Peak Score (|Z|)",
            f"{audit.max_abs_robust_z:.2f}" if audit.max_abs_robust_z is not None else "N/A",
            help=f"Occurred at {audit.max_abs_z_time_str or 'N/A'}. Scores of {audit.z_threshold:.1f} or above are flagged as unusual statistical excursions.",
        )
    with zc3:
        st.metric(
            f"Detected Excursions (|Z| ≥ {audit.z_threshold:.1f})",
            str(len(audit.excursions)),
            help="Number of distinct episodes crossing the ±3.0 robust MAD Z-score threshold.",
        )
    with zc4:
        st.metric(
            "Detector Data Confidence",
            "High" if "High" in audit.detector_confidence_label else ("Moderate" if "Moderate" in audit.detector_confidence_label else "Low"),
            help=audit.detector_confidence_label,
        )

    _agp_events = _agp_events_early
    _s6_fp = f"{len(df_filtered)}|{df_filtered['glucose_mmol'].iloc[-1] if not df_filtered.empty else 0}|{len(_agp_events or [])}|{f"{_agp_events[0]['aest_dt']}_{_agp_events[-1]['aest_dt']}" if _agp_events else 'none'}"
    z_fig = _cached_s6_excursion_fig(_s6_fp, audit, _agp_events)
    st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Unusual glucose swings (spikes or drops) that stood out sharply against your normal personal baseline, paired with your logged meals and insulin.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Highlighted markers flag readings that jumped well outside your usual pattern. Check the <strong>vertical dotted meal/insulin lines</strong>: if a spike lines up with a meal log, it explains the trigger; if no line is nearby, an unlogged snack, missed dose, or stress event may be involved.</div></div>", unsafe_allow_html=True)
    st.plotly_chart(z_fig, width="stretch")
    if _agp_events:
        st.caption(
            f"🍽️💉 Overlaid **{len(_agp_events)} logged meal/insulin event(s)** in this window — vertical dotted guides show whether Z-score spikes align with a logged meal/bolus or represent an unlogged shock."
        )

    if audit.excursions:
        with st.expander(f"🕒 View timestamps of all {len(audit.excursions)} detected statistical fluctuation(s)", expanded=False):
            for idx_e, ev_z in enumerate(audit.excursions, start=1):
                st.markdown(
                    f"{idx_e}. **{ev_z.time_str} AEST** — **{ev_z.direction.title()} deviation** "
                    f"(Score `{ev_z.robust_z:+.2f}`, sensor reading `{ev_z.glucose_mmol:.1f} mmol/L`)"
                )

    # SECTION 6B — GLUCOSE KINEMATICS: SPEED, VELOCITY, ACCELERATION, JERK & PHASE-SPACE
    st.markdown('<div class="agp-section-title">6B. Glucose Kinematics — Velocity, Speed, Acceleration & Jerk</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">'
        "Physics-based motion analysis derived from regularized 5-minute glucose trajectories. "
        "<strong>Velocity</strong> tracks signed rate of change, <strong>Speed</strong> tracks unsigned kinetic magnitude, "
        "<strong>Acceleration</strong> detects inflection forces (pushing up vs. braking), and <strong>Jerk</strong> isolates sudden metabolic impulses or mechanical compression shocks."
        "</div>",
        unsafe_allow_html=True,
    )

    _ms_s6 = (_s6_time.perf_counter() - _t_z0) * 1000.0
    _t_k0 = _s6_time.perf_counter()
    _kin_df = _get_fast_kinematics_df(df_filtered)
    _ms_kin = (_s6_time.perf_counter() - _t_k0) * 1000.0
    _t_6b0 = _s6_time.perf_counter()
    _kin_valid = _kin_df.dropna(subset=["velocity_hr", "accel_hr2", "jerk_hr3"]) if not _kin_df.empty else pd.DataFrame()
    if len(_kin_valid) < 5:
        st.info("At least 30 minutes of contiguous sensor readings are needed to compute smoothed velocity, acceleration, and jerk derivatives.")
    else:
        _k_last = _kin_valid.iloc[-1]
        _v_now = float(_k_last["velocity_hr"])
        _s_mean = float(_kin_valid["speed_hr"].mean())
        _s_p95 = float(_kin_valid["speed_hr"].quantile(0.95))
        _a_now = float(_k_last["accel_hr2"])
        _a_peak = float(_kin_valid.loc[_kin_valid["accel_hr2"].abs().idxmax(), "accel_hr2"])
        _j_peak_idx = _kin_valid["jerk_hr3"].abs().idxmax()
        _j_peak = float(_kin_valid.loc[_j_peak_idx, "jerk_hr3"])
        _j_peak_t = _kin_valid.loc[_j_peak_idx, "aest_dt"].strftime("%-I:%M %p (%-d %b)")
        _reg_title, _reg_desc = _describe_kinematic_regime(_v_now, _a_now)

        _s6b_head, _s6b_bullets, _s6b_howto, _s6b_col = _summarize_section6b_kinematics_hc(
            _kin_valid, target_low=target_low, target_high=target_high
        )
        _render_hc_novel_summary_card(
            eyebrow="Plain-English Summary · Glucose Motion & Physics",
            headline=_s6b_head,
            bullets=_s6b_bullets,
            how_to_read=_s6b_howto,
            accent_color=_s6b_col,
        )

        from app.dashboard.polar_console2_analytics import _svg_sparkline

        def _kin_series(df_k, *cands):
            for c in cands:
                if c in df_k.columns:
                    return df_k[c].dropna().astype(float).tolist()
            return []

        _v_ser = _kin_series(_kin_valid, "velocity_hr", "vel_hr", "v_hr", "velocity")
        _s_ser = _kin_series(_kin_valid, "speed_hr", "speed", "abs_vel_hr") or [abs(x) for x in _v_ser]
        _a_ser = _kin_series(_kin_valid, "accel_hr2", "acc_hr2", "a_hr2", "acceleration_hr2", "acceleration")
        _j_ser = [abs(x) for x in _kin_series(_kin_valid, "jerk_hr3", "j_hr3", "jerk")]

        def _render_kin_spark_card(title: str, val_str: str, sub_str: str, vals: list, stroke: str, fill: str, tip: str) -> None:
            svg = _svg_sparkline(vals, stroke_hex=stroke, fill_rgba=fill)
            st.markdown(
                f"""
                <div title="{tip}" style="background:#161b22; border:1px solid #30363d; border-radius:14px; padding:14px 16px; margin-bottom:12px;">
                    <div style="font-size:0.82rem; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; color:#b1bac4; margin-bottom:4px;">{title}</div>
                    <div style="font-size:1.58rem; font-weight:800; color:#ffffff; line-height:1.15; margin-bottom:4px;">{val_str}</div>
                    <div style="font-size:0.84rem; color:#8b949e;">{sub_str}</div>
                    {svg}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("🧠 Deep Dive: Why Physics Derivatives & Phase-Space Orbits Are a Novel Lens for Glucose", expanded=False):
            st.markdown(
                "Most standard diabetes reports treat glucose like a static photograph — counting what share of readings sat between `3.9` and `10.0 mmol/L`. "
                "**Glucose Kinematics** instead treats your body as a *moving physical system*, unlocking early-warning signals hidden inside the curve's momentum:\n\n"
                "1. **Velocity ($dG/dt$, mmol/L/hr) — Your Speedometer:** Measures signed direction and pace (`+` climbing, `−` falling). **Speed ($|v|$)** strips the sign to measure pure overall metabolic turbulence.\n"
                "2. **Acceleration ($d^2G/dt^2$, mmol/L/hr²) — Gas Pedal vs. Insulin Brake Pedal:** Measures whether a climb or drop is *speeding up* or *slowing down*. "
                "Crucially, after a meal, **acceleration turns negative roughly 15–30 minutes before your glucose actually peaks**. Seeing negative acceleration while glucose is still rising shows that active insulin is already braking the climb — a classic insight that helps explain why extra 'impatience' doses mid-climb often cause late lows.\n"
                "3. **Jerk ($d^3G/dt^3$, mmol/L/hr³) — Biological Smoothness vs. Sensor Shock:** Real digestion and subcutaneous insulin act through fluid compartments, producing relatively smooth changes in acceleration. "
                "Extreme isolated jerk spikes often point either to rapid liquid sugars hitting the bloodstream or to **mechanical sensor compression** (rolling onto your arm overnight, squeezing interstitial fluid away from the filament).\n"
                "4. **2D Phase-Space Orbits ($G$ vs. $dG/dt$) — The Clockwise Meal Loop:** Plotting *where glucose is* (horizontal) against *how fast it is moving* (vertical) turns every meal-and-recovery cycle into a **clockwise orbit** across four quadrants:\n"
                "   - *Top-Left → Top-Right (Climbing):* Carbs enter the blood (`Velocity > 0`). Once insulin braking takes hold, the loop bends downward toward `Velocity = 0` at its rightmost peak.\n"
                "   - *Bottom-Right → Bottom-Left (Recovering):* Glucose descends (`Velocity < 0`) back toward baseline. When the loop flattens gently back into the **central green cruising box** (`3.9–10.0 mmol/L`, speed within `±1.8 mmol/L/hr`), the landing is cushioned; a steep plunge toward the bottom-left warns of excess downward momentum.\n"
                "5. **3D Spatio-Temporal Helix (`Time × G × dG/dt`):** Pulls those 2D clockwise loops forward along a time axis like a coiled spring so you can inspect *which specific meal or night* generated wide high-energy coils versus tight, calm cruising."
            )

        kc1, kc2, kc3, kc4 = st.columns(4, gap="medium")
        with kc1:
            _render_kin_spark_card(
                "Latest Velocity (dG/dt)",
                f"{_v_now:+.2f} mmol/L/hr",
                f"{_v_now / 60.0:+.3f} mmol/L/min",
                _v_ser,
                "#58a6ff",
                "rgba(88,166,255,0.14)",
                "Signed directional velocity (+ climbing, - falling).",
            )
        with kc2:
            _render_kin_spark_card(
                "Mean Kinetic Speed (|v|)",
                f"{_s_mean:.2f} mmol/L/hr",
                f"95th pct: {_s_p95:.2f} /hr",
                _s_ser,
                "#3fb950",
                "rgba(63,185,80,0.14)",
                "Unsigned average speed of glucose movement.",
            )
        with kc3:
            _render_kin_spark_card(
                "Latest Acceleration (d²G/dt²)",
                f"{_a_now:+.2f} /hr²",
                f"Peak: {_a_peak:+.1f} /hr²",
                _a_ser,
                "#d2a8ff",
                "rgba(210,168,255,0.14)",
                "Second derivative: insulin braking vs. upward push.",
            )
        with kc4:
            _render_kin_spark_card(
                "Peak Jerk Shock (|d³G/dt³|)",
                f"{_j_peak:+.1f} /hr³",
                f"At {_j_peak_t}",
                _j_ser,
                "#f2cc60",
                "rgba(242,204,96,0.14)",
                "Third derivative impulse detector (rapid carb onset or compression snap).",
            )

        @st.fragment
        def _render_lazy_kinematics_views() -> None:
            _k_views = [
                "📈 Velocity, Speed, Acceleration & Jerk Timeline",
                "🌀 2D Phase-Space Portrait (G vs. dG/dt)",
                "🧬 3D Spatio-Temporal Phase Helix (Time × G × dG/dt)",
            ]
            _chosen_k_view = st.radio(
                "Select Kinematics Visualization (loads on demand):",
                options=_k_views,
                index=0,
                horizontal=True,
                key="agp_s6b_lazy_view_radio",
            )
            if _chosen_k_view == _k_views[0]:
                st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How fast your glucose was rising or falling (speed) and where momentum suddenly sped up or braked.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> <strong>Top track (Velocity &amp; Speed):</strong> Above 0 is rising, below 0 is falling. <strong>Middle track (Acceleration):</strong> Watch when the purple curve dips below 0 during a post-meal rise — that marks the exact moment insulin braking starts overcoming carb absorption, ahead of the visible glucose peak. <strong>Bottom track (Jerk):</strong> Tall narrow spikes highlight sudden metabolic impulses or overnight arm-sensor compression jolts.</div></div>", unsafe_allow_html=True)
                st.plotly_chart(
                    _cached_s6b_kin_stack_fig(_s6_fp, _kin_df, _agp_events),
                    width="stretch",
                )
            elif _chosen_k_view == _k_views[1]:
                st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Glucose stability plotted as loops — combining your glucose level (left-to-right) with how fast it is moving (up-or-down).</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Time travels <strong>clockwise</strong>. Tight loops parked inside the <strong>central green box</strong> mean calm, steady glucose. Wide loops swinging high and right show fast post-meal climbs; loops dipping low and left warn of brisk drops toward low glucose.</div></div>", unsafe_allow_html=True)
                st.plotly_chart(
                    _build_phase_space_portrait_figure(_kin_df, target_low=target_low, target_high=target_high),
                    width="stretch",
                )
                st.caption(
                    "**How to read Phase Space:** Time moves **clockwise**. Points inside the dashed green box (`3.9–10.0 mmol/L` and `-1.8 to +1.8 mmol/L/hr`) represent calm homeostatic cruising. "
                    "Upper loops (`Velocity > 0`) show post-meal climbs; once active insulin brakes the rise, the orbit crosses `Velocity = 0` at its rightmost peak and arcs back left through the lower recovery half (`Velocity < 0`)."
                )
            else:
                _c3d_col1, _c3d_col2 = st.columns([1.3, 2.2])
                with _c3d_col1:
                    _helix_color = st.selectbox(
                        "Color 3D nodes by:",
                        options=[
                            "Jerk Shock |d³G/dt³|",
                            "Net Acceleration d²G/dt²",
                            "Glucose Level (mmol/L)",
                        ],
                        index=0,
                        key="agp_3d_helix_color_mode",
                    )
                with _c3d_col2:
                    st.caption(
                        "**Interactive 3D Controls:** Drag to rotate · Scroll/pinch to zoom onto an excursion timestamp · Double-click to reset camera. "
                        "Dashed red (`3.9`) and amber (`10.0`) rails mark your target corridor along time."
                    )
                st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> A 3D corkscrew view unfolding those stability loops over time so you can pinpoint exact hours when rapid swings occurred.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Drag to rotate. A smooth, flat ribbon staying between the <strong>red (3.9) and amber (10.0) rails</strong> reflects steady control; tall corkscrew loops show intense post-meal rises and recoveries.</div></div>", unsafe_allow_html=True)
                st.plotly_chart(
                    _build_3d_spatiotemporal_helix_figure(
                        _kin_df,
                        target_low=target_low,
                        target_high=target_high,
                        excursions=audit.excursions,
                        metabolic_events=_agp_events,
                        color_mode=_helix_color,
                    ),
                    width="stretch",
                )

        _render_lazy_kinematics_views()

    _ms_6b = (_s6_time.perf_counter() - _t_6b0) * 1000.0
    _t_6c0 = _s6_time.perf_counter()
    # SECTION 6C — COMPOSITE GLYCEMIA RISK INDEX (GRI), ULCER INDEX & POST-MEAL RESPONSE
    _render_gri_ulcer_and_meal_alignment(
        audit=audit,
        df_filtered=df_filtered,
        metabolic_events=_agp_events,
        target_low=target_low,
        target_high=target_high,
    )
    _s6_ms = (_s6_time.perf_counter() - _s6_t0) * 1000.0
    _ms_6c = (_s6_time.perf_counter() - _t_6c0) * 1000.0
    st.caption(f"⚡ Section 6 total: **{_s6_ms:.0f} ms** (`events_sql={_ms_ev:.0f}ms` · `6_zchart={_ms_s6:.0f}ms` · `kin_math={_ms_kin:.0f}ms` · `6B_chart={_ms_6b:.0f}ms` · `6C={_ms_6c:.0f}ms` · `rows={len(df_filtered)}`)")

    # SECTION 7 — ADVANCED STATISTICAL DIAGNOSTICS & DATA QUALITY AUDIT (Hierarchy #7)
    st.markdown("")
    # --- POLAR VANTAGE M3 LONGITUDINAL BIOSENSING & TIME-SERIES CARDS ---
    try:
        from app.dashboard.polar_console2_analytics import render_polar_console2_longitudinal_section
        render_polar_console2_longitudinal_section(
            cgm_df=cgm_df,
            target_low=target_low,
            target_high=target_high,
        )
    except Exception as _polar_c2_err:
        st.warning(f"Smartwatch longitudinal panel notice: {_polar_c2_err}")

    with st.expander("🔬 8. Advanced Statistical Diagnostics & Data Quality Details", expanded=False):
        st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Data completeness, sensor gap checks, and outlier-resistant math metrics verifying that missing sensor readings did not skew your multi-day report.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Check sensor coverage % and gap counts to confirm your sensor was worn consistently across the selected period; the statistical estimators alongside them are engineering audit checks for technical or clinical review.</div></div>", unsafe_allow_html=True)
        st.caption("Complete preserved statistical estimators, mixed-cadence weighting audit, and missing-data gap log.")
        ad1, ad2, ad3 = st.columns(3)
        with ad1:
            st.markdown("**Robust Location & Scale Estimators**")
            st.markdown(
                f"- **Median (`p50`):** `{audit.median_mmol:.2f} mmol/L`\n"
                f"- **Arithmetic Mean:** `{audit.mean_mmol:.2f} mmol/L`\n"
                f"- **Tukey's Trimean `(Q1+2·Q2+Q3)/4`:** `{audit.tukeys_trimean_mmol:.2f} mmol/L`\n"
                f"- **10% Trimmed Mean:** `{audit.trimmed_10_mmol:.2f} mmol/L`\n"
                f"- **IQR (`25th–75th`):** `{audit.q25_mmol:.2f}–{audit.q75_mmol:.2f} mmol/L` (Span `{audit.iqr_span_mmol:.2f}`)\n"
                f"- **10th–90th Span:** `{audit.p10_mmol:.2f}–{audit.p90_mmol:.2f} mmol/L` (Span `{audit.p10_p90_span_mmol:.2f}`)"
            )
        with ad2:
            tw_str = f"`{audit.time_weighted_target_pct:.1f}%`" if audit.time_weighted_target_pct is not None else "N/A"
            st.markdown("**Sampling Cadence & Formula Verification**")
            st.markdown(
                f"- **Raw Observation TIR (`n={q.n_dedup_obs}`):** `{audit.target_pct:.1f}%`\n"
                f"- **Uniform 15-Min Time-Weighted TIR:** {tw_str}\n"
                f"- **Median Sampling Interval:** `{f'{q.median_interval_min:.1f} min' if q.median_interval_min is not None else 'N/A'}`\n"
                f"- **Duplicates Filtered:** `{q.duplicates_removed}`\n"
                f"- **GMI Formula Verification:** `3.31 + 0.02392 × ({audit.mean_mmol:.2f} × 18.0182) = {audit.gmi_pct:.2f}%` (Mean-derived ✓)\n"
                f"- **Mutually Exclusive Band Sum:** `{audit.exclusive_bands_sum_pct:.2f}%`"
            )
        with ad3:
            st.markdown("**Time-of-Day Bin Support & Missing Gaps**")
            sparse_bins = int((audit.profile_bins_df["obs_count"] < 3).sum()) if not audit.profile_bins_df.empty else 48
            st.markdown(
                f"- **Populated 30-Min Clock Slots:** `{q.total_half_hour_bins_populated} / 48`\n"
                f"- **Slots with ≥3 Days of Data:** `{q.bins_with_multiday_support} / 48`\n"
                f"- **Sparse Slots (<3 readings):** `{sparse_bins} / 48`\n"
                f"- **Missing Data Gaps (>20 min):** `{len(q.missing_gaps)}`"
            )
            if q.missing_gaps:
                for gs, ge, gmin in q.missing_gaps[:4]:
                    st.caption(f"Gap: {gs.strftime('%-I:%M %p')} → {ge.strftime('%-I:%M %p (%-d %b)')} ({gmin:.0f} min)")
