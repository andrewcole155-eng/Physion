# app/anomaly/glycemic_analytics.py
"""
Robust Non-Parametric Glycemic & Physiological Statistical Engine for Physion (AU mmol/L Standard).
Prioritizes Median, Tukey's Trimean, 10% Trimmed Mean, IQR (25th-75th), 10th-90th Percentile Ribbons,
Rolling MAD Z-Scores, CV%, MAGE, GMI, and Time-in-Range (TIR / TBR / TAR) over naive simple averages.
NON-CLINICAL PERSONAL TELEMETRY & EDA RESEARCH ONLY.
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from app.config.settings import settings


def compute_tukey_trimean(q25: float, q50: float, q75: float) -> float:
    return (q25 + 2.0 * q50 + q75) / 4.0


def compute_trimmed_mean(values: np.ndarray, trim_fraction: float = 0.10) -> float:
    if len(values) == 0:
        return 0.0
    sorted_v = np.sort(values)
    k = int(len(sorted_v) * trim_fraction)
    if k * 2 >= len(sorted_v):
        return float(np.median(sorted_v))
    return float(np.mean(sorted_v[k : len(sorted_v) - k]))


def compute_mage_mmol(values: np.ndarray) -> float:
    """
    Computes Mean Amplitude of Glycemic Excursions (MAGE) in mmol/L:
    identifies local turning points (extrema) and averages adjacent peak-to-nadir / nadir-to-peak
    swings whose amplitude exceeds 1 standard deviation of the series.
    """
    if len(values) < 5:
        return 0.0
    sd = float(np.std(values, ddof=1))
    if sd < 1e-6:
        return 0.0

    # Smooth micro-quantization chatter lightly with a 3-point median before turning-point scan
    s = pd.Series(values).rolling(3, center=True, min_periods=1).median().to_numpy()
    extrema: List[float] = [float(s[0])]
    for i in range(1, len(s) - 1):
        if (s[i] > s[i - 1] and s[i] >= s[i + 1]) or (s[i] < s[i - 1] and s[i] <= s[i + 1]):
            if abs(s[i] - extrema[-1]) >= 0.05:
                extrema.append(float(s[i]))
    extrema.append(float(s[-1]))

    qualifying_swings = [
        abs(extrema[i] - extrema[i - 1])
        for i in range(1, len(extrema))
        if abs(extrema[i] - extrema[i - 1]) >= sd
    ]
    return round(float(np.mean(qualifying_swings)), 2) if qualifying_swings else round(sd, 2)


def compute_rolling_robust_zscores(series: pd.Series, window: int = 30) -> pd.Series:
    """
    Computes causal rolling Median Absolute Deviation (MAD) Z-scores:
        Z_robust = 0.6745 * (x - rolling_median) / max(rolling_MAD, 0.12)
    """
    med = series.rolling(window=window, min_periods=5).median()
    mad = (series - med).abs().rolling(window=window, min_periods=5).median()
    denom = mad.clip(lower=0.12)
    return (0.6745 * (series - med) / denom).fillna(0.0).round(2)


def compute_glycemic_summary_metrics(glucose_mmol_series: pd.Series) -> Dict[str, float]:
    """
    Computes comprehensive Australian mmol/L TIR/TBR/TAR, robust percentiles, CV%, MAGE, and GMI.
    Excludes null / warmup / LO / HI clipped flags automatically.
    """
    clean = pd.to_numeric(glucose_mmol_series, errors="coerce").dropna().to_numpy(dtype=float)
    n = int(len(clean))
    if n == 0:
        return {
            "sample_count": 0,
            "median_mmol": 0.0,
            "trimean_mmol": 0.0,
            "trimmed_mean_mmol": 0.0,
            "iqr_mmol": 0.0,
            "p10_mmol": 0.0,
            "p25_mmol": 0.0,
            "p75_mmol": 0.0,
            "p90_mmol": 0.0,
            "mean_mmol": 0.0,
            "sd_mmol": 0.0,
            "cv_pct": 0.0,
            "mage_mmol": 0.0,
            "gmi_pct": 0.0,
            "tir_pct": 0.0,
            "tight_tir_pct": 0.0,
            "tbr_level1_pct": 0.0,
            "tbr_level2_urgent_pct": 0.0,
            "tbr_total_pct": 0.0,
            "tar_level1_pct": 0.0,
            "tar_level2_severe_pct": 0.0,
            "tar_total_pct": 0.0,
        }

    p10, p25, p50, p75, p90 = np.percentile(clean, [10, 25, 50, 75, 90])
    iqr = float(p75 - p25)
    trimean = compute_tukey_trimean(float(p25), float(p50), float(p75))
    trimmed = compute_trimmed_mean(clean, trim_fraction=0.10)

    mean_v = float(np.mean(clean))
    sd_v = float(np.std(clean, ddof=1)) if n > 1 else 0.0
    cv_pct = (sd_v / mean_v * 100.0) if mean_v > 0 else 0.0

    # Bergenstal GMI (%) = 3.31 + 0.02392 * mean_mg/dL
    mean_mgdl = mean_v * settings.MMOL_TO_MGDL_FACTOR
    gmi_pct = 3.31 + 0.02392 * mean_mgdl
    mage = compute_mage_mmol(clean)

    u_hypo = settings.GLUCOSE_URGENT_HYPO_MMOL   # 3.0
    hypo = settings.GLUCOSE_HYPO_MMOL            # 3.9
    tight_hi = settings.GLUCOSE_TIGHT_HIGH_MMOL  # 7.8
    targ_hi = settings.GLUCOSE_TARGET_HIGH_MMOL  # 10.0
    sev_hi = settings.GLUCOSE_SEVERE_HYPER_MMOL  # 13.9

    tbr_l2 = float(np.sum(clean < u_hypo)) / n * 100.0
    tbr_l1 = float(np.sum((clean >= u_hypo) & (clean < hypo))) / n * 100.0
    tir = float(np.sum((clean >= hypo) & (clean <= targ_hi))) / n * 100.0
    tight_tir = float(np.sum((clean >= hypo) & (clean <= tight_hi))) / n * 100.0
    tar_l1 = float(np.sum((clean > targ_hi) & (clean <= sev_hi))) / n * 100.0
    tar_l2 = float(np.sum(clean > sev_hi)) / n * 100.0

    return {
        "sample_count": n,
        "median_mmol": round(float(p50), 2),
        "trimean_mmol": round(float(trimean), 2),
        "trimmed_mean_mmol": round(float(trimmed), 2),
        "iqr_mmol": round(iqr, 2),
        "p10_mmol": round(float(p10), 2),
        "p25_mmol": round(float(p25), 2),
        "p75_mmol": round(float(p75), 2),
        "p90_mmol": round(float(p90), 2),
        "mean_mmol": round(mean_v, 2),
        "sd_mmol": round(sd_v, 2),
        "cv_pct": round(cv_pct, 2),
        "mage_mmol": mage,
        "gmi_pct": round(gmi_pct, 2),
        "tir_pct": round(tir, 1),
        "tight_tir_pct": round(tight_tir, 1),
        "tbr_level1_pct": round(tbr_l1, 1),
        "tbr_level2_urgent_pct": round(tbr_l2, 1),
        "tbr_total_pct": round(tbr_l1 + tbr_l2, 1),
        "tar_level1_pct": round(tar_l1, 1),
        "tar_level2_severe_pct": round(tar_l2, 1),
        "tar_total_pct": round(tar_l1 + tar_l2, 1),
    }


def compute_agp_percentile_ribbons(
    df: pd.DataFrame,
    bin_minutes: int = 30,
    tz_offset_hours: int = 10,
    include_empty_slots: bool = False,
) -> pd.DataFrame:
    """
    Projects timestamped CGM rows onto a 24-hour local-time (default AEST UTC+10)
    Ambulatory Glucose Profile (AGP) ribbon dataframe with p10, p25, p50 (Median), p75, p90.
    """
    if df.empty or "glucose_mmol" not in df.columns or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["slot_label", "hour_float", "p10", "p25", "p50", "p75", "p90", "count"])

    work = df[["timestamp", "glucose_mmol"]].copy()
    work["glucose_mmol"] = pd.to_numeric(work["glucose_mmol"], errors="coerce")
    work = work.dropna(subset=["glucose_mmol"])
    if work.empty:
        return pd.DataFrame(columns=["slot_label", "hour_float", "p10", "p25", "p50", "p75", "p90", "count"])

    ts_utc = pd.to_datetime(work["timestamp"], utc=True)
    ts_local = ts_utc + pd.Timedelta(hours=tz_offset_hours)
    total_min = ts_local.dt.hour * 60 + ts_local.dt.minute
    work["bin_start_min"] = (total_min // bin_minutes) * bin_minutes

    rows = []
    for b_min, grp in work.groupby("bin_start_min"):
        vals = grp["glucose_mmol"].to_numpy(dtype=float)
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        hh = int(b_min // 60)
        mm = int(b_min % 60)
        rows.append(
            {
                "slot_label": f"{hh:02d}:{mm:02d}",
                "hour_float": round(b_min / 60.0, 2),
                "p10": round(float(q10), 2),
                "p25": round(float(q25), 2),
                "p50": round(float(q50), 2),
                "p75": round(float(q75), 2),
                "p90": round(float(q90), 2),
                "count": int(len(vals)),
            }
        )
    agp_out = pd.DataFrame(rows)
    if not include_empty_slots:
        return agp_out

    full_bins = pd.DataFrame(
        {
            "slot_label": [f"{m // 60:02d}:{m % 60:02d}" for m in range(0, 1440, bin_minutes)],
            "hour_float": [round(m / 60.0, 2) for m in range(0, 1440, bin_minutes)],
        }
    )
    if agp_out.empty:
        for col in ("p10", "p25", "p50", "p75", "p90", "count"):
            full_bins[col] = np.nan
        return full_bins
    return full_bins.merge(agp_out, on=["slot_label", "hour_float"], how="left")