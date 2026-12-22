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
            samp_desc = f"High-frequency live polling (~{med_int:.0f}-minute intervals)"
        elif med_int <= 6.5:
            samp_desc = f"Standard 5-minute CGM intervals (~{med_int:.0f} min)"
        else:
            samp_desc = f"15-minute historical sensor memory intervals (~{med_int:.0f} min)"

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
        if not supported_high.empty:
            t_first = supported_high.iloc[0]["time_12h"]
            t_last = supported_high.iloc[-1]["time_12h"]
            span_lbl = t_first if t_first == t_last else f"{t_first} – {t_last}"
            pattern_msgs.append(f"recurring periods of higher median glucose around {span_lbl}")
        if not supported_low.empty:
            tl_first = supported_low.iloc[0]["time_12h"]
            pattern_msgs.append(f"lower-quartile dips below {target_low:.1f} mmol/L around {tl_first}")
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
        return f"~{m} min"
    if m == 0:
        return f"~{h} hr"
    return f"~{h} hr {m} min"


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


def _build_redesigned_excursion_figure(audit: AGPStatisticalAudit) -> go.Figure:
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
        fig.add_trace(
            go.Scatter(
                x=z_df["aest_dt"],
                y=z_df["robust_z"],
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
                    x=[e.timestamp_aest for e in audit.excursions],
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

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=310,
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

    # Optional reporting window filter so the user can inspect 24h, 7d, 14d, or all available history
    hdr_col1, hdr_col2 = st.columns([2.4, 1.0])
    with hdr_col1:
        st.markdown("## Historical Glucose Profile & Patterns (AGP)")
        st.caption(
            "Non-clinical historical statistics & time-of-day pattern companion — summarizes past sensor data only, not for insulin dosing decisions."
        )
    with hdr_col2:
        period_sel = st.selectbox(
            "Reporting window:",
            options=["All available history", "Last 14 days", "Last 7 days", "Last 24 hours"],
            index=0,
            key="agp_c2_window_select",
        )

    df_filtered = cgm_df.copy() if cgm_df is not None else pd.DataFrame()
    if not df_filtered.empty and period_sel != "All available history":
        ts_col = "timestamp" if "timestamp" in df_filtered.columns else "local_aest"
        ts_parsed = pd.to_datetime(df_filtered[ts_col], utc=(ts_col == "timestamp"), errors="coerce")
        max_t = ts_parsed.max()
        days_back = {"Last 14 days": 14, "Last 7 days": 7, "Last 24 hours": 1}[period_sel]
        df_filtered = df_filtered[ts_parsed >= (max_t - timedelta(days=days_back))].copy()
        # Only use upstream_overrides when viewing the exact full unfiltered dataset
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
                    <strong>{src_badge}</strong>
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
    st.plotly_chart(tir_bar, use_container_width=True)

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
    completeness_clause = (
        f"Percentages cover {q.n_dedup_obs} observations across ~{audit.covered_hours:.1f} hours of active sensor coverage."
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

    # SECTION 4 — YOUR 24-HOUR GLUCOSE PROFILE (Hierarchy #4)
    st.markdown('<div class="agp-section-title">4. Your 24-Hour Glucose Profile</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">'
        "This graph combines historical glucose readings by time of day. It shows how your glucose typically behaved during the selected reporting period. "
        "<strong>Note:</strong> These shaded ribbons show past historical distributions — they are not a future STGNN glucose prediction."
        "</div>",
        unsafe_allow_html=True,
    )

    agp_fig = _build_redesigned_agp_figure(audit.profile_bins_df, target_low=target_low, target_high=target_high)
    st.plotly_chart(agp_fig, use_container_width=True)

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
    st.markdown(
        '<div class="agp-section-sub">Two complementary measures of glucose steadiness, separated so each is easy to interpret.</div>',
        unsafe_allow_html=True,
    )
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
    st.markdown('<div class="agp-section-title">6. Unusual Glucose Fluctuations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="agp-section-sub">'
        "This analysis looks for glucose movements that differ substantially from the surrounding pattern of readings. "
        "A statistical anomaly flags an unusually sharp local change, which does not necessarily represent a clinically significant event — "
        "and having zero statistical anomalies does not guarantee absence of clinical risk."
        "</div>",
        unsafe_allow_html=True,
    )

    st.info(f"📌 **Summary:** {expl.excursion_headline}")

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

    z_fig = _build_redesigned_excursion_figure(audit)
    st.plotly_chart(z_fig, use_container_width=True)

    if audit.excursions:
        with st.expander(f"🕒 View timestamps of all {len(audit.excursions)} detected statistical fluctuation(s)", expanded=False):
            for idx_e, ev_z in enumerate(audit.excursions, start=1):
                st.markdown(
                    f"{idx_e}. **{ev_z.time_str} AEST** — **{ev_z.direction.title()} deviation** "
                    f"(Score `{ev_z.robust_z:+.2f}`, sensor reading `{ev_z.glucose_mmol:.1f} mmol/L`)"
                )

    # SECTION 7 — ADVANCED STATISTICAL DIAGNOSTICS & DATA QUALITY AUDIT (Hierarchy #7)
    st.markdown("")
    with st.expander("🔬 7. Advanced Statistical Diagnostics & Data Quality Details", expanded=False):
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
