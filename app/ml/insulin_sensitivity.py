"""
Physion Insulin Sensitivity Estimation Engine (ISEE).

Three-tier dynamic physiological insulin sensitivity framework:
  1. clinical_isf_mmol_per_u  : Read-only configured reference ISF (never modified).
  2. observed_isf_mmol_per_u  : Deterministic compartmental PK/PD deconvolution of real CGM,
                                rapid/basal insulin, and GI/dual-wave carbohydrate dynamics.
  3. model_estimated_isf_mmol_per_u : Empirical Bayes circadian state-space estimate with
                                strictly causal, non-dogmatic Polar contextual attribution.

Observational research & digital-twin context only — never modifies insulin doses.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import desc, text
from sqlalchemy.orm import Session

from app.database.sqlite import engine as default_engine
from app.ingestion.polar_accesslink import load_polar_nodes_snapshot
from app.models.orm import MetabolicEventRecord, TelemetryRecord
from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr

AEST = ZoneInfo("Australia/Brisbane")
ISEE_MODEL_VERSION = "PhysionISEE-v1.1-CausalPKPD-EmpBayes"
UNAVAILABLE_MSG = "Insulin sensitivity estimate unavailable — insufficient reliable data."
_ISEE_TABLES_READY: set[int] = set()

CIRCADIAN_BLOCKS: Tuple[Tuple[str, str, int, int], ...] = (
    ("OVERNIGHT", "Overnight (10 PM – 5 AM)", 22, 5),
    ("DAWN_MORNING", "Dawn & Morning (5 AM – 11 AM)", 5, 11),
    ("DAYTIME", "Daytime (11 AM – 5 PM)", 11, 17),
    ("EVENING", "Evening (5 PM – 10 PM)", 17, 22),
)


@dataclass
class ContributingFactorNote:
    factor_key: str
    label: str
    direction: str  # "TAILWIND_SENSITIVITY", "HEADWIND_RESISTANCE", "NEUTRAL_CONTEXT"
    observed_summary: str
    empirical_weight: float
    is_validated_association: bool


@dataclass
class InsulinSensitivityResult:
    available: bool
    status_code: str  # WITHIN_BASELINE | HIGHER_SENSITIVITY | LOWER_SENSITIVITY | INSUFFICIENT_DATA
    shift_persistence: str  # NORMAL_VARIATION | TEMPORARY_SHIFT | PERSISTENT_DEVIATION | UNAVAILABLE
    state_headline: str
    circadian_block: str
    circadian_label: str
    evaluated_at_utc: str
    model_version: str

    # Three distinct sensitivity representations (mmol/L per 1 U)
    clinical_isf_mmol_per_u: float
    observed_isf_8h_mmol_per_u: Optional[float]
    observed_isf_24h_mmol_per_u: Optional[float]
    observed_isf_72h_mmol_per_u: Optional[float]
    episodic_correction_isf_mmol_per_u: Optional[float]
    episodic_correction_count_7d: int
    model_estimated_isf_mmol_per_u: Optional[float]

    # Personal baseline & relative responsiveness ratios (1.0 = nominal clinical; >1.0 = stronger drop/U)
    baseline_isf_mmol_per_u: Optional[float]
    baseline_ratio_median: Optional[float]
    baseline_ratio_mad: Optional[float]
    baseline_sample_days: int
    current_ratio_vs_clinical: Optional[float]
    deviation_pct_vs_baseline: Optional[float]

    # Confidence, trend & shadow forecast coupling
    confidence_score: float
    confidence_tier: str  # High | Moderate | Low | Unavailable
    trend_direction: str  # Improving | Stable | Declining | Unavailable
    data_quality_flags: List[str] = field(default_factory=list)
    contributing_factors: List[ContributingFactorNote] = field(default_factory=list)
    plain_language_summary: str = UNAVAILABLE_MSG
    what_changed_line: str = ""
    shadow_forecast_deltas_mmol: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["contributing_factors"] = [asdict(f) for f in self.contributing_factors]
        return d


def classify_aest_circadian_block(ts_utc: datetime) -> Tuple[str, str]:
    dt_loc = ts_utc.astimezone(AEST)
    hr = dt_loc.hour
    if hr >= 22 or hr < 5:
        return "OVERNIGHT", "Overnight (10 PM – 5 AM)"
    if 5 <= hr < 11:
        return "DAWN_MORNING", "Dawn & Morning (5 AM – 11 AM)"
    if 11 <= hr < 17:
        return "DAYTIME", "Daytime (11 AM – 5 PM)"
    return "EVENING", "Evening (5 PM – 10 PM)"


def ensure_insulin_sensitivity_tables(target_engine=None) -> None:
    """Idempotently creates historical tracking & personal baseline tables (PostgreSQL & SQLite safe)."""
    eng = target_engine or default_engine
    if id(eng) in _ISEE_TABLES_READY:
        return
    is_pg = eng.dialect.name == "postgresql"
    pk_type = "SERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    ts_type = "TIMESTAMP" if is_pg else "DATETIME"
    num_type = "DOUBLE PRECISION" if is_pg else "REAL"

    ddl_snapshots = f"""
    CREATE TABLE IF NOT EXISTS insulin_sensitivity_snapshots (
        id {pk_type},
        tenant_id VARCHAR(64) NOT NULL,
        bucket_utc {ts_type} NOT NULL,
        evaluated_at_utc {ts_type} NOT NULL,
        circadian_block VARCHAR(32) NOT NULL,
        status_code VARCHAR(32) NOT NULL,
        shift_persistence VARCHAR(32) NOT NULL,
        clinical_isf_mmol_per_u {num_type} NOT NULL,
        observed_isf_8h_mmol_per_u {num_type},
        observed_isf_24h_mmol_per_u {num_type},
        observed_isf_72h_mmol_per_u {num_type},
        episodic_correction_isf_mmol_per_u {num_type},
        model_estimated_isf_mmol_per_u {num_type},
        baseline_isf_mmol_per_u {num_type},
        deviation_pct_vs_baseline {num_type},
        confidence_score {num_type} NOT NULL,
        confidence_tier VARCHAR(24) NOT NULL,
        trend_direction VARCHAR(24) NOT NULL,
        cgm_completeness_8h_pct {num_type},
        active_iob_u {num_type},
        active_cob_g {num_type},
        shadow_delta_15m_mmol {num_type},
        shadow_delta_30m_mmol {num_type},
        shadow_delta_60m_mmol {num_type},
        contributing_factors_json TEXT,
        data_quality_json TEXT,
        model_version VARCHAR(96) NOT NULL,
        UNIQUE(tenant_id, bucket_utc, model_version)
    );
    """

    ddl_baselines = f"""
    CREATE TABLE IF NOT EXISTS insulin_sensitivity_baselines (
        id {pk_type},
        tenant_id VARCHAR(64) NOT NULL,
        circadian_block VARCHAR(32) NOT NULL,
        window_days INTEGER NOT NULL,
        sample_intervals INTEGER NOT NULL,
        sample_days INTEGER NOT NULL,
        clinical_ref_isf_mmol_per_u {num_type} NOT NULL,
        baseline_ratio_median {num_type} NOT NULL,
        baseline_ratio_mad {num_type} NOT NULL,
        baseline_isf_mmol_per_u {num_type} NOT NULL,
        contextual_oos_r2 {num_type},
        contextual_weights_json TEXT,
        updated_at_utc {ts_type} NOT NULL,
        model_version VARCHAR(96) NOT NULL,
        UNIQUE(tenant_id, circadian_block, model_version)
    );
    """
    idx_snap = (
        "CREATE INDEX IF NOT EXISTS idx_isee_snap_tenant_ts "
        "ON insulin_sensitivity_snapshots (tenant_id, evaluated_at_utc DESC);"
    )

    with eng.begin() as conn:
        conn.execute(text(ddl_snapshots))
        conn.execute(text(ddl_baselines))
        conn.execute(text(idx_snap))
    _ISEE_TABLES_READY.add(id(eng))


def _ensure_utc(dt_val: datetime) -> datetime:
    if dt_val.tzinfo is None:
        return dt_val.replace(tzinfo=timezone.utc)
    return dt_val.astimezone(timezone.utc)


def _iob_fraction(dt_min: float, tau_min: float = 55.0, dia_min: float = 300.0) -> float:
    if dt_min <= 0.0:
        return 1.0
    if dt_min >= dia_min:
        return 0.0
    raw = (1.0 + dt_min / tau_min) * math.exp(-dt_min / tau_min)
    end_raw = (1.0 + dia_min / tau_min) * math.exp(-dia_min / tau_min)
    return max(0.0, min(1.0, (raw - end_raw) / max(1e-6, 1.0 - end_raw)))


def _cob_fraction(dt_min: float, gi_class: str, is_dual_wave: bool) -> float:
    if dt_min <= 0.0:
        return 1.0
    if dt_min >= 300.0:
        return 0.0
    gi = (gi_class or "MEDIUM_GI").upper()
    tau_fast = 28.0 if gi == "HIGH_GI" else (55.0 if gi == "LOW_GI" else 40.0)
    f_fast = (1.0 + dt_min / tau_fast) * math.exp(-dt_min / tau_fast)
    if is_dual_wave:
        f_slow = (1.0 + dt_min / 95.0) * math.exp(-dt_min / 95.0)
        rem = 0.60 * f_fast + 0.40 * f_slow
    else:
        rem = f_fast
    return max(0.0, min(1.0, rem))


def _huber_weighted_slope_through_origin(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    delta: float = 0.25,
    prior_mean: float = 1.0,
    prior_precision: float = 0.15,
    bounds: Tuple[float, float] = (0.35, 2.20),
) -> Tuple[Optional[float], float]:
    """
    Solves weighted Huber M-estimation for y ≈ R * x with weak ridge prior toward `prior_mean`.
    Returns (estimated_R, effective_information_weight).
    """
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 1e-6) & (x > 1e-4)
    if int(mask.sum()) < 12:
        return None, 0.0

    xv = x[mask]
    yv = y[mask]
    wv = w[mask]
    eff_info = float(np.sum(wv * (xv ** 2)))
    if eff_info < 0.04:
        return None, eff_info

    r_est = float(
        np.clip(
            (np.sum(wv * xv * yv) + prior_precision * prior_mean)
            / (np.sum(wv * xv * xv) + prior_precision),
            bounds[0],
            bounds[1],
        )
    )
    for _ in range(10):
        resid = yv - r_est * xv
        abs_r = np.abs(resid)
        psi_w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
        tw = wv * psi_w
        denom = float(np.sum(tw * xv * xv) + prior_precision)
        if denom <= 1e-8:
            break
        r_new = float(
            np.clip(
                (np.sum(tw * xv * yv) + prior_precision * prior_mean) / denom,
                bounds[0],
                bounds[1],
            )
        )
        if abs(r_new - r_est) < 1e-4:
            r_est = r_new
            break
        r_est = r_new
    return r_est, eff_info


class InsulinSensitivityEngine:
    """
    Causal PK/PD Deconvolution & Adaptive Digital Twin Sensitivity Estimator.
    """

    def __init__(
        self,
        morning_isf: float = 1.8,
        day_isf: float = 1.8,
        morning_icr: float = 10.0,
        day_icr: float = 10.0,
        toujeo_daily_u: float = 14.0,
        levemir_daily_u: float = 3.0,
        tau_insulin_min: float = 55.0,
    ) -> None:
        self.morning_isf = max(0.3, float(morning_isf))
        self.day_isf = max(0.3, float(day_isf))
        self.morning_icr = max(2.0, float(morning_icr))
        self.day_icr = max(2.0, float(day_icr))
        self.toujeo_daily_u = max(0.0, float(toujeo_daily_u))
        self.levemir_daily_u = max(0.0, float(levemir_daily_u))
        self.tau_insulin_min = max(35.0, min(85.0, float(tau_insulin_min)))

    def clinical_isf_at(self, ts_utc: datetime) -> float:
        hr = ts_utc.astimezone(AEST).hour
        return self.morning_isf if 5 <= hr < 11 else self.day_isf

    def clinical_icr_at(self, ts_utc: datetime) -> float:
        hr = ts_utc.astimezone(AEST).hour
        return self.morning_icr if 5 <= hr < 11 else self.day_icr

    def build_causal_5min_deconvolution_grid(
        self,
        cgm_df: pd.DataFrame,
        events: Sequence[Any],
        start_utc: datetime,
        end_utc: datetime,
    ) -> pd.DataFrame:
        """
        Constructs a strict causal 5-minute physiological balance grid from actual (non-simulated)
        CGM and metabolic records. Returns empty DataFrame if real CGM data are missing.
        """
        if cgm_df is None or cgm_df.empty:
            return pd.DataFrame()

        df = cgm_df.copy()
        if "is_simulated" in df.columns:
            df = df[df["is_simulated"].fillna(False) == False]  # noqa: E712
        if "data_origin" in df.columns:
            df = df[df["data_origin"].fillna("").astype(str).str.upper() != "SIMULATED"]
        if df.empty or "timestamp" not in df.columns:
            return pd.DataFrame()

        df["ts_utc"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["ts_utc"]).sort_values("ts_utc")
        df = df[(df["ts_utc"] >= start_utc - timedelta(minutes=20)) & (df["ts_utc"] <= end_utc)]
        if len(df) < 12:
            return pd.DataFrame()

        # Prefer Kalman-filtered glucose where finite, falling back to raw glucose_mmol
        g_raw = pd.to_numeric(df.get("glucose_mmol"), errors="coerce")
        if "kalman_glucose_mmol" in df.columns:
            g_kal = pd.to_numeric(df.get("kalman_glucose_mmol"), errors="coerce")
            df["g_clean"] = g_kal.where(g_kal.notna() & (g_kal > 1.5), g_raw)
        else:
            df["g_clean"] = g_raw
        df = df.dropna(subset=["g_clean"])
        df = df[(df["g_clean"] >= 1.8) & (df["g_clean"] <= 30.0)]
        if len(df) < 12:
            return pd.DataFrame()

        # Sensor artifact / compression / warmup quality weights
        comp = pd.to_numeric(df.get("compression_pressure_index", 0.0), errors="coerce").fillna(0.0)
        drift = pd.to_numeric(df.get("sensor_drift_score", 0.0), errors="coerce").fillna(0.0)
        wear_h = pd.to_numeric(df.get("elapsed_wear_hours", 48.0), errors="coerce").fillna(48.0)
        df["sensor_w"] = np.where(
            (comp > 0.45) | (drift > 0.60) | (wear_h < 2.0),
            0.0,
            np.clip(1.0 - 0.5 * comp - 0.4 * drift, 0.2, 1.0),
        )

        # Causal 5-minute resampling (last observed value inside each 5m bin; no forward-looking interpolation)
        num_cols = ["g_clean", "sensor_w"]
        for opt_c in ("heart_rate_bpm", "hrv_rmssd_ms", "activity_mets", "skin_temp_delta_c", "sleep_debt_score"):
            if opt_c in df.columns:
                df[opt_c] = pd.to_numeric(df[opt_c], errors="coerce")
                num_cols.append(opt_c)

        grid = (
            df.set_index("ts_utc")[num_cols]
            .resample("5min", label="right", closed="right")
            .last()
        )
        # Track actual sample gap so intervals spanning >15m CGM dropouts are masked out
        obs_counts = df.set_index("ts_utc")["g_clean"].resample("5min", label="right", closed="right").count()
        grid["has_obs"] = obs_counts > 0
        grid["g_clean"] = grid["g_clean"].ffill(limit=2)
        grid["sensor_w"] = grid["sensor_w"].ffill(limit=2).fillna(0.0)
        grid["dg_5m"] = grid["g_clean"].diff()
        # Invalidate diffs across gaps > 10m
        valid_step = grid["g_clean"].notna() & grid["g_clean"].shift(1).notna() & (
            grid["has_obs"] | grid["has_obs"].shift(1)
        )
        grid.loc[~valid_step, "dg_5m"] = np.nan
        grid = grid[(grid.index >= start_utc) & (grid.index <= end_utc)].copy()
        if grid.empty:
            return pd.DataFrame()

        # Pre-extract rapid boluses, meals, and extra basal doses from metabolic_events
        boluses: List[Tuple[datetime, float]] = []
        meals: List[Tuple[datetime, float, str, bool]] = []
        basal_extras: List[Dict[str, Any]] = []
        for ev in events or []:
            ets = _ensure_utc(ev.timestamp)
            if ets > end_utc or ets < start_utc - timedelta(hours=30):
                continue
            etype = (getattr(ev, "event_type", "") or "").upper()
            brand = (getattr(ev, "insulin_brand", "") or "").upper()
            ikind = (getattr(ev, "insulin_kind", "") or "").upper()
            u_val = float(getattr(ev, "insulin_units", 0.0) or 0.0)
            c_val = float(getattr(ev, "carbs_g", 0.0) or 0.0)
            fat_val = float(getattr(ev, "fat_g", 0.0) or 0.0)
            notes = getattr(ev, "notes", "") or ""

            if u_val > 0 and (brand == "NOVORAPID" or ikind == "RAPID" or (etype == "INSULIN_LOG" and brand not in ("TOUJEO", "LEVEMIR"))):
                boluses.append((ets, u_val))
            elif u_val > 0 and (brand in ("TOUJEO", "LEVEMIR") or ikind in ("BASAL", "LONG")):
                basal_extras.append({"timestamp": ets, "brand": brand or "TOUJEO", "units": u_val})

            if c_val > 0:
                gi_cls = getattr(ev, "glycemic_index_class", None) or "MEDIUM_GI"
                is_dw = ("[DUAL_WAVE]" in notes) or (fat_val >= 20.0)
                meals.append((ets, c_val, gi_cls, is_dw))

        eq_basal_5m_u = ((self.toujeo_daily_u + self.levemir_daily_u) / 24.0) * (5.0 / 60.0)
        n_rows = len(grid)
        du_bolus = np.zeros(n_rows, dtype=float)
        iob_arr = np.zeros(n_rows, dtype=float)
        u_basal_arr = np.zeros(n_rows, dtype=float)
        dc_carb = np.zeros(n_rows, dtype=float)
        cob_arr = np.zeros(n_rows, dtype=float)
        s_clin_arr = np.zeros(n_rows, dtype=float)
        csf_arr = np.zeros(n_rows, dtype=float)
        blocks: List[str] = []

        idx_list = list(grid.index)
        for i, ts in enumerate(idx_list):
            ts_py = ts.to_pydatetime()
            s_c = self.clinical_isf_at(ts_py)
            icr_c = self.clinical_icr_at(ts_py)
            s_clin_arr[i] = s_c
            csf_arr[i] = s_c / icr_c
            blk, _ = classify_aest_circadian_block(ts_py)
            blocks.append(blk)

            # Scheduled + extra basal rate
            try:
                b_rates = compute_scheduled_basal_rates_u_hr(
                    ts_py,
                    toujeo_daily_u=self.toujeo_daily_u,
                    levemir_daily_u=self.levemir_daily_u,
                    extra_doses=basal_extras or None,
                )
                if isinstance(b_rates, dict):
                    r_hr = float(b_rates.get("total_basal_u_hr") or (float(b_rates.get("toujeo_u_hr", 0.0)) + float(b_rates.get("levemir_u_hr", 0.0))))
                elif isinstance(b_rates, (tuple, list)):
                    r_hr = float(sum(float(x) for x in b_rates[:2]))
                else:
                    r_hr = float(b_rates)
            except Exception:
                r_hr = (self.toujeo_daily_u + self.levemir_daily_u) / 24.0
            u_basal_arr[i] = max(0.01, r_hr * (5.0 / 60.0))

            # Active bolus IOB & 5m insulin disappearance
            iob_now = 0.0
            du_now = 0.0
            for b_ts, b_u in boluses:
                dtm = (ts_py - b_ts).total_seconds() / 60.0
                if 0.0 <= dtm <= 305.0:
                    f_curr = _iob_fraction(dtm, self.tau_insulin_min)
                    f_prev = _iob_fraction(max(0.0, dtm - 5.0), self.tau_insulin_min) if dtm > 0 else 1.0
                    iob_now += b_u * f_curr
                    if dtm <= 305.0:
                        du_now += b_u * max(0.0, f_prev - f_curr)
            iob_arr[i] = iob_now
            du_bolus[i] = du_now

            # Active COB & 5m carbohydrate appearance
            cob_now = 0.0
            dc_now = 0.0
            for m_ts, m_c, m_gi, m_dw in meals:
                dtm = (ts_py - m_ts).total_seconds() / 60.0
                if 0.0 <= dtm <= 305.0:
                    f_curr = _cob_fraction(dtm, m_gi, m_dw)
                    f_prev = _cob_fraction(max(0.0, dtm - 5.0), m_gi, m_dw) if dtm > 0 else 1.0
                    cob_now += m_c * f_curr
                    dc_now += m_c * max(0.0, f_prev - f_curr)
            cob_arr[i] = cob_now
            dc_carb[i] = dc_now

        grid["circadian_block"] = blocks
        grid["s_clin"] = s_clin_arr
        grid["iob_u"] = iob_arr
        grid["du_bolus_5m"] = du_bolus
        grid["u_basal_5m"] = u_basal_arr
        grid["cob_g"] = cob_arr
        grid["dg_carb_5m"] = dc_carb * csf_arr
        # Expected upward drift A_t (hepatic equilibrium + carb appearance) & nominal insulin pull B_t
        grid["A_up_5m"] = (eq_basal_5m_u * s_clin_arr) + grid["dg_carb_5m"]
        grid["B_ins_5m"] = (du_bolus + u_basal_arr) * s_clin_arr
        # Target response y_t = A_t - dG_5m ≈ R * B_t
        grid["y_resp_5m"] = grid["A_up_5m"] - grid["dg_5m"]
        # Confounding-aware precision weights: down-weight heavy active COB digestion noise
        meal_w = 1.0 / (1.0 + np.square(cob_arr / 15.0))
        signal_w = grid["B_ins_5m"] / (grid["B_ins_5m"] + 0.05)
        grid["step_weight"] = np.where(
            grid["dg_5m"].notna(),
            grid["sensor_w"] * meal_w * signal_w,
            0.0,
        )
        return grid

    def extract_clean_correction_episodes(
        self,
        grid: pd.DataFrame,
        events: Sequence[Any],
        since_utc: datetime,
    ) -> List[float]:
        """
        Extracts direct observed ISF (mmol/L per U) from isolated correction boluses:
          - Rapid bolus >= 0.5 U
          - Mean COB < 4.0 g across [t0, t0 + 150m] and zero new carb rescues logged in window
          - >= 80% valid CGM coverage across the 150m response window
        """
        if grid.empty or not events:
            return []

        bolus_evs = [
            (_ensure_utc(e.timestamp), float(e.insulin_units or 0.0))
            for e in events
            if float(getattr(e, "insulin_units", 0.0) or 0.0) >= 0.5
            and (getattr(e, "insulin_brand", "") or "NOVORAPID").upper() not in ("TOUJEO", "LEVEMIR")
            and _ensure_utc(e.timestamp) >= since_utc
        ]
        carb_ts = [
            _ensure_utc(e.timestamp)
            for e in events
            if float(getattr(e, "carbs_g", 0.0) or 0.0) > 0
        ]

        observed_isfs: List[float] = []
        for b_ts, _ in bolus_evs:
            win_end = b_ts + timedelta(minutes=150)
            if any(b_ts - timedelta(minutes=30) <= cts <= win_end for cts in carb_ts):
                continue
            sub = grid[(grid.index >= b_ts) & (grid.index <= win_end)]
            if len(sub) < 24 or float(sub["dg_5m"].notna().mean()) < 0.80:
                continue
            if float(sub["cob_g"].mean()) > 4.0:
                continue
            du_net = float(sub["du_bolus_5m"].sum() + (sub["u_basal_5m"] - sub["u_basal_5m"].median()).sum())
            if du_net < 0.35:
                continue
            g_start = float(sub["g_clean"].iloc[0])
            g_end = float(sub["g_clean"].iloc[-1])
            dg_carb = float(sub["dg_carb_5m"].sum())
            isf_ep = (-(g_end - g_start) + dg_carb) / du_net
            if 0.3 <= isf_ep <= 6.5:
                observed_isfs.append(isf_ep)
        return observed_isfs

    def _fit_causal_contextual_attribution(
        self,
        hist_grid: pd.DataFrame,
        curr_grid_24h: pd.DataFrame,
        polar_nodes: Sequence[Dict[str, Any]],
    ) -> Tuple[float, Optional[float], List[ContributingFactorNote]]:
        """
        Evaluates contextual physiological variables (activity, sleep, RMSSD HRV, skin temp,
        sustained hyperglycemia exposure) strictly as non-dogmatic associative covariates.
        Applies a numerical sensitivity adjustment ONLY when chronological walk-forward OOS R^2 > 0.02.
        """
        notes: List[ContributingFactorNote] = []
        if hist_grid.empty or curr_grid_24h.empty:
            return 0.0, None, notes

        # Build 4-hour non-overlapping blocks on historical data [t-28d, t-24h] for walk-forward Ridge test
        hg = hist_grid.copy()
        hg["high_bg_flag"] = (hg["g_clean"] > 10.0).astype(float)
        blocks_4h = hg.resample("4h").agg(
            y_sum=("y_resp_5m", "sum"),
            b_sum=("B_ins_5m", "sum"),
            w_mean=("step_weight", "mean"),
            hr_mean=("heart_rate_bpm", "mean") if "heart_rate_bpm" in hg.columns else ("sensor_w", "mean"),
            hrv_mean=("hrv_rmssd_ms", "mean") if "hrv_rmssd_ms" in hg.columns else ("sensor_w", "mean"),
            mets_mean=("activity_mets", "mean") if "activity_mets" in hg.columns else ("sensor_w", "mean"),
            high_frac=("high_bg_flag", "mean"),
        )
        blocks_4h = blocks_4h[(blocks_4h["b_sum"] > 0.4) & (blocks_4h["w_mean"] > 0.05)].copy()
        blocks_4h["r_obs"] = np.clip(blocks_4h["y_sum"] / blocks_4h["b_sum"], 0.35, 2.20)

        oos_r2: Optional[float] = None
        ctx_delta = 0.0
        learned_weights: Dict[str, float] = {}

        feat_cols = ["mets_mean", "hr_mean", "hrv_mean", "high_frac"]
        valid_b = blocks_4h.dropna(subset=feat_cols + ["r_obs"])
        if len(valid_b) >= 24:  # >= 4+ days of 4h blocks in purged history
            X_raw = valid_b[feat_cols].to_numpy(dtype=float)
            y_raw = valid_b["r_obs"].to_numpy(dtype=float)
            med = np.median(X_raw, axis=0)
            iqr = np.maximum(np.percentile(X_raw, 75, axis=0) - np.percentile(X_raw, 25, axis=0), 1e-3)
            Xz = np.clip((X_raw - med) / iqr, -3.0, 3.0)

            # Strict expanding-window chronological walk-forward validation (zero lookahead)
            split_start = max(16, len(Xz) // 2)
            preds_ridge: List[float] = []
            preds_null: List[float] = []
            actuals: List[float] = []
            l2_alpha = 12.0
            for t_idx in range(split_start, len(Xz)):
                X_tr, y_tr = Xz[:t_idx], y_raw[:t_idx]
                y_mean = float(np.mean(y_tr))
                yc = y_tr - y_mean
                beta = np.linalg.solve(X_tr.T @ X_tr + l2_alpha * np.eye(X_tr.shape[1]), X_tr.T @ yc)
                preds_ridge.append(float(y_mean + Xz[t_idx] @ beta))
                preds_null.append(y_mean)
                actuals.append(float(y_raw[t_idx]))

            sse_model = float(np.sum(np.square(np.array(actuals) - np.array(preds_ridge))))
            sse_null = float(np.sum(np.square(np.array(actuals) - np.array(preds_null))))
            if sse_null > 1e-6:
                oos_r2 = 1.0 - (sse_model / sse_null)

            # Fit final causal beta on purged history
            yc_all = y_raw - float(np.mean(y_raw))
            beta_all = np.linalg.solve(Xz.T @ Xz + l2_alpha * np.eye(Xz.shape[1]), Xz.T @ yc_all)
            learned_weights = dict(zip(feat_cols, [float(b) for b in beta_all]))

            # Evaluate current 6h context vector against historical median/IQR
            c6 = curr_grid_24h.tail(72).copy()
            c6["high_bg_flag"] = (c6["g_clean"] > 10.0).astype(float)
            curr_vec = np.array([
                float(c6["activity_mets"].mean()) if "activity_mets" in c6.columns and c6["activity_mets"].notna().any() else med[0],
                float(c6["heart_rate_bpm"].mean()) if "heart_rate_bpm" in c6.columns and c6["heart_rate_bpm"].notna().any() else med[1],
                float(c6["hrv_rmssd_ms"].mean()) if "hrv_rmssd_ms" in c6.columns and c6["hrv_rmssd_ms"].notna().any() else med[2],
                float(c6["high_bg_flag"].mean()),
            ])
            cz = np.clip((curr_vec - med) / iqr, -2.5, 2.5)
            if oos_r2 is not None and oos_r2 > 0.02:
                ctx_delta = float(np.clip(cz @ beta_all, -0.12, 0.12))

        # Assemble human-readable, non-causal contextual factor cards from actual CGM & Polar snapshots
        c6 = curr_grid_24h.tail(72)
        high_pct_6h = float((c6["g_clean"] > 10.0).mean() * 100.0) if not c6.empty else 0.0
        if high_pct_6h >= 40.0:
            notes.append(
                ContributingFactorNote(
                    factor_key="SUSTAINED_HYPERGLYCEMIA",
                    label="Recent elevated glucose exposure",
                    direction="HEADWIND_RESISTANCE",
                    observed_summary=f"{high_pct_6h:.0f}% of the last 6 hours above 10.0 mmol/L (sustained hyperglycemia can temporarily blunt insulin action).",
                    empirical_weight=round(float(learned_weights.get("high_frac", -0.05)), 3),
                    is_validated_association=bool(oos_r2 and oos_r2 > 0.02),
                )
            )

        p_map = {str(r.get("node_id")): r for r in (polar_nodes or [])}
        # NODE-07: Activity / Steps / Cardio Strain
        n07 = p_map.get("NODE-07")
        if n07:
            sec7 = json.loads(n07.get("secondary_json") or "{}")
            steps = float(sec7.get("steps_today") or 0.0)
            trimp = float(sec7.get("cardio_strain_trimp") or 0.0)
            if steps >= 10000 or trimp >= 80.0:
                notes.append(
                    ContributingFactorNote(
                        factor_key="POLAR_ACTIVITY_LOAD",
                        label="Physical activity & muscular demand",
                        direction="TAILWIND_SENSITIVITY",
                        observed_summary=f"Polar Vantage M3 logged {int(steps):,} steps (cardio strain {trimp:.0f}), which is often associated with enhanced muscle glucose uptake.",
                        empirical_weight=round(float(learned_weights.get("mets_mean", 0.04)), 3),
                        is_validated_association=bool(oos_r2 and oos_r2 > 0.02),
                    )
                )

        # NODE-14: Sleep & Circadian Recovery
        n14 = p_map.get("NODE-14")
        if n14 and n14.get("primary_value") is not None:
            sleep_score = float(n14["primary_value"])
            sec14 = json.loads(n14.get("secondary_json") or "{}")
            deep_m = float(sec14.get("deep_sleep_min") or 0.0)
            dir_s = "HEADWIND_RESISTANCE" if sleep_score < 65.0 else ("TAILWIND_SENSITIVITY" if sleep_score >= 80.0 else "NEUTRAL_CONTEXT")
            notes.append(
                ContributingFactorNote(
                    factor_key="POLAR_SLEEP_RECOVERY",
                    label="Prior-night sleep & circadian recovery",
                    direction=dir_s,
                    observed_summary=f"Sleep score {sleep_score:.0f}/100 (deep sleep {deep_m:.0f} min) recorded as background recovery context.",
                    empirical_weight=0.0,
                    is_validated_association=False,
                )
            )

        # NODE-13: HRV / Autonomic Tone (strictly neutral/empirical — never assumed deterministic)
        n13 = p_map.get("NODE-13")
        if n13 and n13.get("primary_value") is not None:
            rmssd = float(n13["primary_value"])
            sec13 = json.loads(n13.get("secondary_json") or "{}")
            ans_c = sec13.get("ans_charge")
            hrv_w = float(learned_weights.get("hrv_mean", 0.0))
            ans_txt = f", ANS charge {float(ans_c):+.1f}" if ans_c is not None else ""
            notes.append(
                ContributingFactorNote(
                    factor_key="POLAR_AUTONOMIC_HRV",
                    label="Autonomic HRV context (non-direct)",
                    direction="NEUTRAL_CONTEXT",
                    observed_summary=f"Nightly/Elixir RMSSD {rmssd:.0f} ms{ans_txt} (treated as contextual recovery telemetry rather than a direct measure of insulin sensitivity).",
                    empirical_weight=round(hrv_w, 3),
                    is_validated_association=bool(oos_r2 and oos_r2 > 0.02 and abs(hrv_w) > 0.02),
                )
            )

        return ctx_delta, oos_r2, notes

    def evaluate(
        self,
        db: Session,
        tenant_id: str,
        now_utc: Optional[datetime] = None,
        cgm_df_override: Optional[pd.DataFrame] = None,
        persist_snapshot: bool = True,
        precomputed_grid: Optional[pd.DataFrame] = None,
        preloaded_events: Optional[Sequence[Any]] = None,
        polar_nodes_override: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> InsulinSensitivityResult:
        """
        Executes full causal sensitivity estimation, updates personal baseline if mature,
        and throttles DB snapshot writes to 15-minute buckets.
        """
        ensure_insulin_sensitivity_tables()
        eval_utc = _ensure_utc(now_utc or datetime.now(timezone.utc))
        c_block, c_label = classify_aest_circadian_block(eval_utc)
        s_clin_now = self.clinical_isf_at(eval_utc)

        lookback_start = eval_utc - timedelta(days=28)
        if precomputed_grid is not None and preloaded_events is not None:
            grid = precomputed_grid[(precomputed_grid.index >= lookback_start) & (precomputed_grid.index <= eval_utc)]
            ev_rows = [
                e for e in preloaded_events
                if (lookback_start - timedelta(hours=12)) <= _ensure_utc(e.timestamp) <= eval_utc
            ]
        else:
            grid = None
            ev_rows = None

        if grid is None and cgm_df_override is not None and not cgm_df_override.empty:
            ts_series = pd.to_datetime(cgm_df_override["timestamp"], utc=True, errors="coerce")
            span_hours = (eval_utc - ts_series.min()).total_seconds() / 3600.0 if ts_series.notna().any() else 0.0
        else:
            span_hours = 0.0

        # Query 28-day non-simulated telemetry from DB if override DataFrame is only a short Console 1 window
        if cgm_df_override is not None and span_hours >= 96.0:
            raw_cgm_df = cgm_df_override
        elif grid is None:
            q_rows = (
                db.query(
                    TelemetryRecord.timestamp,
                    TelemetryRecord.glucose_mmol,
                    TelemetryRecord.kalman_glucose_mmol,
                    TelemetryRecord.heart_rate_bpm,
                    TelemetryRecord.hrv_rmssd_ms,
                    TelemetryRecord.activity_mets,
                    TelemetryRecord.skin_temp_delta_c,
                    TelemetryRecord.sleep_debt_score,
                    TelemetryRecord.elapsed_wear_hours,
                    TelemetryRecord.sensor_drift_score,
                    TelemetryRecord.compression_pressure_index,
                    TelemetryRecord.is_simulated,
                    TelemetryRecord.data_origin,
                )
                .filter(
                    TelemetryRecord.tenant_id == tenant_id,
                    TelemetryRecord.timestamp >= lookback_start.replace(tzinfo=None),
                    TelemetryRecord.timestamp <= eval_utc.replace(tzinfo=None),
                    TelemetryRecord.glucose_mmol.isnot(None),
                )
                .order_by(TelemetryRecord.timestamp.asc())
                .all()
            )
            raw_cgm_df = pd.DataFrame(
                [
                    {
                        "timestamp": r.timestamp,
                        "glucose_mmol": r.glucose_mmol,
                        "kalman_glucose_mmol": r.kalman_glucose_mmol,
                        "heart_rate_bpm": r.heart_rate_bpm,
                        "hrv_rmssd_ms": r.hrv_rmssd_ms,
                        "activity_mets": r.activity_mets,
                        "skin_temp_delta_c": r.skin_temp_delta_c,
                        "sleep_debt_score": r.sleep_debt_score,
                        "elapsed_wear_hours": r.elapsed_wear_hours,
                        "sensor_drift_score": r.sensor_drift_score,
                        "compression_pressure_index": r.compression_pressure_index,
                        "is_simulated": r.is_simulated,
                        "data_origin": r.data_origin,
                    }
                    for r in q_rows
                ]
            )

        if grid is None:
            if span_hours < 96.0:
                pass
            ev_rows = (
                db.query(MetabolicEventRecord)
                .filter(
                    MetabolicEventRecord.tenant_id == tenant_id,
                    MetabolicEventRecord.timestamp >= (lookback_start - timedelta(hours=12)).replace(tzinfo=None),
                    MetabolicEventRecord.timestamp <= eval_utc.replace(tzinfo=None),
                )
                .order_by(MetabolicEventRecord.timestamp.asc())
                .all()
            )
            grid = self.build_causal_5min_deconvolution_grid(raw_cgm_df, ev_rows, lookback_start, eval_utc)
        dq_flags: List[str] = []

        if grid.empty:
            dq_flags.append("NO_VALID_REAL_CGM")
            return self._unavailable_result(eval_utc, c_block, c_label, s_clin_now, dq_flags)

        g_8h = grid[grid.index > eval_utc - timedelta(hours=8)]
        g_24h = grid[grid.index > eval_utc - timedelta(hours=24)]
        g_72h = grid[grid.index > eval_utc - timedelta(hours=72)]
        # Purged historical baseline window: strictly older than 24h to prevent self-leakage
        g_hist = grid[grid.index <= eval_utc - timedelta(hours=24)]

        valid_8h = int(g_8h["dg_5m"].notna().sum()) if not g_8h.empty else 0
        comp_8h_pct = (valid_8h / 96.0) * 100.0
        if comp_8h_pct < 70.0:
            dq_flags.append(f"LOW_CGM_COMPLETENESS_8H ({comp_8h_pct:.0f}%)")

        # Check insulin logging completeness over past 36h
        recent_insulin_evs = [
            e for e in ev_rows
            if _ensure_utc(e.timestamp) >= eval_utc - timedelta(hours=36)
            and float(getattr(e, "insulin_units", 0.0) or 0.0) > 0
        ]
        if not recent_insulin_evs:
            dq_flags.append("NO_LOGGED_INSULIN_36H")

        # Establish personal circadian baseline from purged history (falling back to 72h if history < 3d)
        hist_block = g_hist[g_hist["circadian_block"] == c_block] if not g_hist.empty else pd.DataFrame()
        sample_days = int(g_hist.index.normalize().nunique()) if not g_hist.empty else 0

        base_ratio_med = 1.0
        base_ratio_mad = 0.12
        if not hist_block.empty and int(hist_block["dg_5m"].notna().sum()) >= 36:
            day_ratios: List[float] = []
            for _, d_grp in hist_block.groupby(hist_block.index.normalize()):
                r_d, _ = _huber_weighted_slope_through_origin(
                    d_grp["B_ins_5m"].to_numpy(),
                    d_grp["y_resp_5m"].to_numpy(),
                    d_grp["step_weight"].to_numpy(),
                    prior_mean=1.0,
                    prior_precision=0.20,
                )
                if r_d is not None:
                    day_ratios.append(r_d)
            if len(day_ratios) >= 3:
                arr_dr = np.array(day_ratios, dtype=float)
                base_ratio_med = float(np.median(arr_dr))
                base_ratio_mad = float(max(0.08, np.median(np.abs(arr_dr - base_ratio_med))))
            else:
                r_blk, _ = _huber_weighted_slope_through_origin(
                    hist_block["B_ins_5m"].to_numpy(),
                    hist_block["y_resp_5m"].to_numpy(),
                    hist_block["step_weight"].to_numpy(),
                )
                if r_blk is not None:
                    base_ratio_med = r_blk

        # Windowed observed responsiveness ratios
        r_8h, info_8h = _huber_weighted_slope_through_origin(
            g_8h["B_ins_5m"].to_numpy(),
            g_8h["y_resp_5m"].to_numpy(),
            g_8h["step_weight"].to_numpy(),
            prior_mean=base_ratio_med,
            prior_precision=0.12,
        ) if not g_8h.empty else (None, 0.0)

        r_24h, info_24h = _huber_weighted_slope_through_origin(
            g_24h["B_ins_5m"].to_numpy(),
            g_24h["y_resp_5m"].to_numpy(),
            g_24h["step_weight"].to_numpy(),
            prior_mean=base_ratio_med,
            prior_precision=0.12,
        ) if not g_24h.empty else (None, 0.0)

        r_72h, _ = _huber_weighted_slope_through_origin(
            g_72h["B_ins_5m"].to_numpy(),
            g_72h["y_resp_5m"].to_numpy(),
            g_72h["step_weight"].to_numpy(),
            prior_mean=base_ratio_med,
            prior_precision=0.12,
        ) if not g_72h.empty else (None, 0.0)

        ep_isfs = self.extract_clean_correction_episodes(grid, ev_rows, eval_utc - timedelta(days=7))
        ep_isf_med = float(np.median(ep_isfs)) if ep_isfs else None

        # Confidence scoring (Section 6)
        cgm_score = min(1.0, max(0.0, (comp_8h_pct - 50.0) / 45.0))
        ins_score = min(1.0, len(recent_insulin_evs) / 3.0)
        info_score = min(1.0, info_8h / 0.35)
        hist_score = min(1.0, max(0.25, sample_days / 10.0))
        cob_now = float(g_8h["cob_g"].iloc[-1]) if not g_8h.empty else 0.0
        iob_now = float(g_8h["iob_u"].iloc[-1]) if not g_8h.empty else 0.0
        meal_clean_score = 1.0 if cob_now < 10.0 else max(0.55, 1.0 - (cob_now - 10.0) / 80.0)
        if cob_now >= 20.0:
            dq_flags.append(f"ACTIVE_DIGESTION_COB ({cob_now:.0f}g)")

        polar_nodes = list(polar_nodes_override) if polar_nodes_override is not None else (load_polar_nodes_snapshot() or [])
        polar_fresh_score = 1.0 if polar_nodes else 0.6
        if not polar_nodes:
            dq_flags.append("POLAR_SNAPSHOT_UNAVAILABLE")

        conf_score = float(
            np.clip(
                0.32 * cgm_score
                + 0.24 * ins_score
                + 0.22 * info_score
                + 0.12 * hist_score
                + 0.10 * meal_clean_score * polar_fresh_score,
                0.0,
                1.0,
            )
        )

        # Hard unavailability gate (Section 6)
        if comp_8h_pct < 70.0 or r_8h is None or not recent_insulin_evs or conf_score < 0.40:
            return self._unavailable_result(
                eval_utc,
                c_block,
                c_label,
                s_clin_now,
                dq_flags or ["INSUFFICIENT_INSULIN_RESPONSE_SIGNAL"],
                conf_score=conf_score,
                sample_days=sample_days,
            )

        conf_tier = "High" if conf_score >= 0.75 else ("Moderate" if conf_score >= 0.55 else "Low")

        # Contextual covariates & Empirical Bayes model-estimated physiological sensitivity
        ctx_delta, oos_r2, factor_notes = self._fit_causal_contextual_attribution(g_hist, g_24h, polar_nodes)
        r_24_eff = r_24h if r_24h is not None else r_8h
        r_prior = conf_score * (0.65 * r_8h + 0.35 * r_24_eff) + (1.0 - conf_score) * base_ratio_med
        r_model = float(np.clip(r_prior + conf_score * ctx_delta, 0.40, 2.10))

        obs_8h_isf = round(r_8h * s_clin_now, 2)
        obs_24h_isf = round(r_24h * s_clin_now, 2) if r_24h is not None else None
        obs_72h_isf = round(r_72h * s_clin_now, 2) if r_72h is not None else None
        base_isf = round(base_ratio_med * s_clin_now, 2)
        model_isf = round(r_model * s_clin_now, 2)

        dev_pct = ((r_model - base_ratio_med) / max(0.25, base_ratio_med)) * 100.0
        band_thresh = max(0.12, 1.25 * base_ratio_mad)

        if (r_model - base_ratio_med) > band_thresh:
            status_code = "HIGHER_SENSITIVITY"
            persistent = (r_24h is not None and (r_24h - base_ratio_med) > 0.85 * band_thresh)
            shift_persistence = "PERSISTENT_DEVIATION" if persistent else "TEMPORARY_SHIFT"
            state_headline = "Higher than personal baseline (stronger insulin effect)"
        elif (base_ratio_med - r_model) > band_thresh:
            status_code = "LOWER_SENSITIVITY"
            persistent = (r_24h is not None and (base_ratio_med - r_24h) > 0.85 * band_thresh)
            shift_persistence = "PERSISTENT_DEVIATION" if persistent else "TEMPORARY_SHIFT"
            state_headline = "Lower than personal baseline (weaker insulin effect)"
        else:
            status_code = "WITHIN_BASELINE"
            shift_persistence = "NORMAL_VARIATION"
            state_headline = "Within personal baseline"

        # Trend: compare acute 8h responsiveness against 24h responsiveness
        if r_24h is not None:
            diff_trend = r_8h - r_24h
            trend_dir = "Improving" if diff_trend >= 0.08 else ("Declining" if diff_trend <= -0.08 else "Stable")
        else:
            trend_dir = "Stable"

        # Shadow STGNN residual adjustment deltas (zero-mean acute-vs-72h shift + hard hypo safety clamp)
        shadow_deltas: Dict[str, float] = {}
        g_now_val = float(g_8h["g_clean"].iloc[-1]) if not g_8h.empty else 7.0
        dg_now_val = float(g_8h["dg_5m"].iloc[-1]) if (not g_8h.empty and pd.notna(g_8h["dg_5m"].iloc[-1])) else 0.0
        r_ref_local = r_72h if r_72h is not None else (r_24h if r_24h is not None else r_model)
        acute_shift = (r_ref_local - r_model) if sample_days >= 3 else 0.0
        # Never allow positive upward adjustment when glucose < 6.5 mmol/L or actively falling
        if (g_now_val < 6.5 or dg_now_val <= -0.08) and acute_shift > 0.0:
            acute_shift = 0.0
        for h_min, kappa in ((15, 0.15), (30, 0.25), (60, 0.35)):
            rem_now = _iob_fraction(0.0, self.tau_insulin_min)
            rem_h = _iob_fraction(float(h_min), self.tau_insulin_min)
            du_fut = iob_now * max(0.0, rem_now - rem_h)
            delta_g = kappa * conf_score * acute_shift * du_fut * s_clin_now
            shadow_deltas[f"{h_min}m"] = round(float(np.clip(delta_g, -1.2, 1.2)), 3)

        # Add IOB/COB pharmacokinetic context note
        if iob_now >= 0.5 or cob_now >= 5.0:
            factor_notes.insert(
                0,
                ContributingFactorNote(
                    factor_key="PKPD_ACTIVE_BALANCE",
                    label="Active insulin & meal digestion accounted for",
                    direction="NEUTRAL_CONTEXT",
                    observed_summary=f"Deconvolved against {iob_now:.1f} U active rapid IOB and {cob_now:.0f} g digesting carbs.",
                    empirical_weight=1.0,
                    is_validated_association=True,
                ),
            )

        summary_txt, changed_txt = self._build_plain_language_copy(
            status_code=status_code,
            shift_persistence=shift_persistence,
            dev_pct=dev_pct,
            model_isf=model_isf,
            base_isf=base_isf,
            c_label=c_label,
            factor_notes=factor_notes,
        )

        res = InsulinSensitivityResult(
            available=True,
            status_code=status_code,
            shift_persistence=shift_persistence,
            state_headline=state_headline,
            circadian_block=c_block,
            circadian_label=c_label,
            evaluated_at_utc=eval_utc.isoformat(),
            model_version=ISEE_MODEL_VERSION,
            clinical_isf_mmol_per_u=round(s_clin_now, 2),
            observed_isf_8h_mmol_per_u=obs_8h_isf,
            observed_isf_24h_mmol_per_u=obs_24h_isf,
            observed_isf_72h_mmol_per_u=obs_72h_isf,
            episodic_correction_isf_mmol_per_u=round(ep_isf_med, 2) if ep_isf_med is not None else None,
            episodic_correction_count_7d=len(ep_isfs),
            model_estimated_isf_mmol_per_u=model_isf,
            baseline_isf_mmol_per_u=base_isf,
            baseline_ratio_median=round(base_ratio_med, 3),
            baseline_ratio_mad=round(base_ratio_mad, 3),
            baseline_sample_days=sample_days,
            current_ratio_vs_clinical=round(r_model, 3),
            deviation_pct_vs_baseline=round(dev_pct, 1),
            confidence_score=round(conf_score, 3),
            confidence_tier=conf_tier,
            trend_direction=trend_dir,
            data_quality_flags=dq_flags,
            contributing_factors=factor_notes,
            plain_language_summary=summary_txt,
            what_changed_line=changed_txt,
            shadow_forecast_deltas_mmol=shadow_deltas,
        )

        if persist_snapshot:
            self._persist_throttled(db, tenant_id, eval_utc, res, comp_8h_pct, iob_now, cob_now, oos_r2)

        return res

    def _unavailable_result(
        self,
        eval_utc: datetime,
        c_block: str,
        c_label: str,
        s_clin: float,
        dq_flags: List[str],
        conf_score: float = 0.0,
        sample_days: int = 0,
    ) -> InsulinSensitivityResult:
        return InsulinSensitivityResult(
            available=False,
            status_code="INSUFFICIENT_DATA",
            shift_persistence="UNAVAILABLE",
            state_headline="Insufficient data",
            circadian_block=c_block,
            circadian_label=c_label,
            evaluated_at_utc=eval_utc.isoformat(),
            model_version=ISEE_MODEL_VERSION,
            clinical_isf_mmol_per_u=round(s_clin, 2),
            observed_isf_8h_mmol_per_u=None,
            observed_isf_24h_mmol_per_u=None,
            observed_isf_72h_mmol_per_u=None,
            episodic_correction_isf_mmol_per_u=None,
            episodic_correction_count_7d=0,
            model_estimated_isf_mmol_per_u=None,
            baseline_isf_mmol_per_u=None,
            baseline_ratio_median=None,
            baseline_ratio_mad=None,
            baseline_sample_days=sample_days,
            current_ratio_vs_clinical=None,
            deviation_pct_vs_baseline=None,
            confidence_score=round(conf_score, 3),
            confidence_tier="Low",
            trend_direction="Unavailable",
            data_quality_flags=dq_flags,
            contributing_factors=[],
            plain_language_summary=UNAVAILABLE_MSG,
            what_changed_line=UNAVAILABLE_MSG,
            shadow_forecast_deltas_mmol={},
        )

    @staticmethod
    def _build_plain_language_copy(
        status_code: str,
        shift_persistence: str,
        dev_pct: float,
        model_isf: float,
        base_isf: float,
        c_label: str,
        factor_notes: Sequence[ContributingFactorNote],
    ) -> Tuple[str, str]:
        dur_word = "sustained multi-day" if shift_persistence == "PERSISTENT_DEVIATION" else "recent short-term"
        headwinds = [f.label.lower() for f in factor_notes if f.direction == "HEADWIND_RESISTANCE"]
        tailwinds = [f.label.lower() for f in factor_notes if f.direction == "TAILWIND_SENSITIVITY"]

        if status_code == "LOWER_SENSITIVITY":
            changed = (
                f"Estimated glucose drop per unit is ~{abs(dev_pct):.0f}% smaller than your usual "
                f"{c_label.lower()} pattern ({model_isf:.2f} vs {base_isf:.2f} mmol/L per U baseline)."
            )
            ctx_clause = (
                f" Observed { ' and '.join(headwinds[:2]) } may be contributing factors, although these associations do not establish the cause."
                if headwinds
                else " Meal fat/protein delay or background physiological variation may be contributing factors, although observational data cannot establish a single cause."
            )
            summary = f"Your {dur_word} glucose responses suggest that insulin may be having a weaker effect than your usual pattern.{ctx_clause}"
        elif status_code == "HIGHER_SENSITIVITY":
            changed = (
                f"Estimated glucose drop per unit is ~{abs(dev_pct):.0f}% stronger than your usual "
                f"{c_label.lower()} pattern ({model_isf:.2f} vs {base_isf:.2f} mmol/L per U baseline)."
            )
            ctx_clause = (
                f" Recent { ' and '.join(tailwinds[:2]) } may be contributing factors, although these associations do not establish the cause."
                if tailwinds
                else " Residual post-activity glucose uptake or normal circadian recovery may be contributing factors, although observational data do not establish the cause."
            )
            summary = f"Your {dur_word} glucose responses suggest that insulin may be having a stronger glucose-lowering effect than your usual pattern.{ctx_clause}"
        else:
            changed = (
                f"Recent glucose responses ({model_isf:.2f} mmol/L per U) align closely with your established "
                f"{c_label.lower()} baseline ({base_isf:.2f} mmol/L per U)."
            )
            summary = (
                "After accounting for active insulin on board and carbohydrate digestion, your glucose is responding "
                "to insulin within your usual personal baseline range."
            )
        return summary, changed

    @staticmethod
    def _persist_throttled(
        db: Session,
        tenant_id: str,
        eval_utc: datetime,
        res: InsulinSensitivityResult,
        comp_8h_pct: float,
        iob_now: float,
        cob_now: float,
        oos_r2: Optional[float],
    ) -> None:
        """Writes at most one snapshot per 15-minute UTC bucket to prevent DB bloat on UI refreshes."""
        minute_bucket = (eval_utc.minute // 15) * 15
        bucket_dt = eval_utc.replace(minute=minute_bucket, second=0, microsecond=0, tzinfo=None)
        now_naive = eval_utc.replace(tzinfo=None)
        try:
            existing = db.execute(
                text(
                    "SELECT id FROM insulin_sensitivity_snapshots "
                    "WHERE tenant_id = :tid AND bucket_utc = :bdt AND model_version = :mv LIMIT 1"
                ),
                {"tid": tenant_id, "bdt": bucket_dt, "mv": res.model_version},
            ).fetchone()
            if existing is None:
                db.execute(
                    text(
                        """
                        INSERT INTO insulin_sensitivity_snapshots (
                            tenant_id, bucket_utc, evaluated_at_utc, circadian_block, status_code,
                            shift_persistence, clinical_isf_mmol_per_u, observed_isf_8h_mmol_per_u,
                            observed_isf_24h_mmol_per_u, observed_isf_72h_mmol_per_u,
                            episodic_correction_isf_mmol_per_u, model_estimated_isf_mmol_per_u,
                            baseline_isf_mmol_per_u, deviation_pct_vs_baseline, confidence_score,
                            confidence_tier, trend_direction, cgm_completeness_8h_pct, active_iob_u,
                            active_cob_g, shadow_delta_15m_mmol, shadow_delta_30m_mmol,
                            shadow_delta_60m_mmol, contributing_factors_json, data_quality_json, model_version
                        ) VALUES (
                            :tid, :bdt, :eat, :cblk, :scode, :spers, :cisf, :o8, :o24, :o72,
                            :episf, :misf, :bisf, :dev, :cscore, :ctier, :tdir, :comp, :iob,
                            :cob, :sd15, :sd30, :sd60, :cfjson, :dqjson, :mv
                        )
                        """
                    ),
                    {
                        "tid": tenant_id,
                        "bdt": bucket_dt,
                        "eat": now_naive,
                        "cblk": res.circadian_block,
                        "scode": res.status_code,
                        "spers": res.shift_persistence,
                        "cisf": res.clinical_isf_mmol_per_u,
                        "o8": res.observed_isf_8h_mmol_per_u,
                        "o24": res.observed_isf_24h_mmol_per_u,
                        "o72": res.observed_isf_72h_mmol_per_u,
                        "episf": res.episodic_correction_isf_mmol_per_u,
                        "misf": res.model_estimated_isf_mmol_per_u,
                        "bisf": res.baseline_isf_mmol_per_u,
                        "dev": res.deviation_pct_vs_baseline,
                        "cscore": res.confidence_score,
                        "ctier": res.confidence_tier,
                        "tdir": res.trend_direction,
                        "comp": round(comp_8h_pct, 1),
                        "iob": round(iob_now, 3),
                        "cob": round(cob_now, 1),
                        "sd15": res.shadow_forecast_deltas_mmol.get("15m"),
                        "sd30": res.shadow_forecast_deltas_mmol.get("30m"),
                        "sd60": res.shadow_forecast_deltas_mmol.get("60m"),
                        "cfjson": json.dumps([asdict(f) for f in res.contributing_factors]),
                        "dqjson": json.dumps(res.data_quality_flags),
                        "mv": res.model_version,
                    },
                )

            if res.baseline_isf_mmol_per_u is not None and res.baseline_ratio_median is not None:
                db.execute(
                    text(
                        "DELETE FROM insulin_sensitivity_baselines "
                        "WHERE tenant_id = :tid AND circadian_block = :cblk AND model_version = :mv"
                    ),
                    {"tid": tenant_id, "cblk": res.circadian_block, "mv": res.model_version},
                )
                db.execute(
                    text(
                        """
                        INSERT INTO insulin_sensitivity_baselines (
                            tenant_id, circadian_block, window_days, sample_intervals, sample_days,
                            clinical_ref_isf_mmol_per_u, baseline_ratio_median, baseline_ratio_mad,
                            baseline_isf_mmol_per_u, contextual_oos_r2, contextual_weights_json,
                            updated_at_utc, model_version
                        ) VALUES (
                            :tid, :cblk, 28, 0, :sdays, :cisf, :bmed, :bmad, :bisf, :oos, :wjson, :uat, :mv
                        )
                        """
                    ),
                    {
                        "tid": tenant_id,
                        "cblk": res.circadian_block,
                        "sdays": res.baseline_sample_days,
                        "cisf": res.clinical_isf_mmol_per_u,
                        "bmed": res.baseline_ratio_median,
                        "bmad": res.baseline_ratio_mad,
                        "bisf": res.baseline_isf_mmol_per_u,
                        "oos": oos_r2,
                        "wjson": json.dumps({f.factor_key: f.empirical_weight for f in res.contributing_factors}),
                        "uat": now_naive,
                        "mv": res.model_version,
                    },
                )
            db.commit()
        except Exception:
            db.rollback()