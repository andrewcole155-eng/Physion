# app/simulator/metabolic_simulator.py
"""
8-Node Grounded Physiological, 3-Insulin PK & Fitbit Versa Digital Twin Engine.
Models:
  - NODE-01: Live FreeStyle Libre 2 Plus CGM_ISF (or synthetic quantized CGM)
  - NODE-02: Lag-compensated Plasma BG estimate
  - NODE-03: Hovorka two-compartment Gut Carbohydrate Appearance (g/min)
  - NODE-04: NovoRapid (aspart) fast-acting bolus IOB (U, peak ~55m, ~4.5h duration; 1U:10g default)
  - NODE-05: Toujeo SoloStar (glargine U300) 14U @ 20:15 AEST ultra-flat 32-36h overlapping basal (U/hr)
  - NODE-06: Levemir (detemir) 3U @ 20:15 AEST albumin-bound evening curve (U/hr, peak ~02:30 AEST, ~15h span)
  - NODE-07: Fitbit Versa Multimodal Wearable (HR, HRV RMSSD, Steps/min, AZM, SpO2 %, BrPM, Skin dT, Sleep Stage)
  - NODE-08: Exact AEST Circadian sin/cos phase + Libre wear lifecycle + nocturnal compression detector
"""
import math
import random
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Literal, Optional, Tuple

from app.config.settings import settings
from app.ingestion.kalman import CausalGlucoseKalmanFilter
from app.models.telemetry import (
    DataOrigin,
    GlucoseTrendArrow,
    MeasurementQuality,
    RecordSource,
    SimulationStateLiteral,
    TelemetryPayload,
    mmol_to_mgdl,
)
from app.simulator.metabolic_profiles import build_physion_8_node_catalog

GI_TAU_MINUTES: Dict[str, float] = {
    "HIGH_GI": 26.0,
    "MEDIUM_GI": 42.0,
    "LOW_GI": 65.0,
}


def compute_scheduled_basal_rates_u_hr(
    utc_dt: datetime,
    toujeo_daily_u: float = 14.0,
    levemir_daily_u: float = 3.0,
    schedule_hour_aest: int = 20,
    schedule_min_aest: int = 15,
    extra_doses: Optional[List[Tuple[datetime, str, float]]] = None,
) -> Tuple[float, float]:
    """
    Computes instantaneous active basal release rates (U/hr) at `utc_dt` for:
      1. Toujeo SoloStar (U300 glargine, default 14U @ 20:15 AEST): slow micro-precipitate depot
         modeled across the last 3 daily injections (72h superposition) with gentle gamma-like profile
         peaking broadly around 10-14h and extending ~34h so overlapping doses yield ~0.58 U/hr steady tone.
      2. Levemir (detemir, default 3U @ 20:15 AEST): Rayleigh/gamma pharmacokinetic curve peaking around
         ~6.5 hours post-injection (~02:45 AEST overnight) and tapering cleanly by ~15-16 hours (~12:00 PM AEST).
    If explicit manual `TOUJEO` or `LEVEMIR` logs exist within the last 36h in `extra_doses`, uses those timestamps.
    """
    aest_dt = utc_dt + timedelta(hours=10)
    sched_anchor_today = aest_dt.replace(
        hour=schedule_hour_aest, minute=schedule_min_aest, second=0, microsecond=0
    )

    # Collect dose events (hours_elapsed, brand, units)
    toujeo_events: List[Tuple[float, float]] = []
    levemir_events: List[Tuple[float, float]] = []

    manual_toujeo = [d for d in (extra_doses or []) if d[1] == "TOUJEO"]
    manual_levemir = [d for d in (extra_doses or []) if d[1] == "LEVEMIR"]

    if manual_toujeo:
        for dt_ev, _, units in manual_toujeo:
            h_ago = (utc_dt - dt_ev).total_seconds() / 3600.0
            if 0.0 <= h_ago <= 48.0:
                toujeo_events.append((h_ago, units))
    else:
        for day_back in range(-1, 3):
            dose_aest = sched_anchor_today - timedelta(days=day_back)
            h_ago = (aest_dt - dose_aest).total_seconds() / 3600.0
            if 0.0 <= h_ago <= 48.0 and toujeo_daily_u > 0:
                toujeo_events.append((h_ago, toujeo_daily_u))

    if manual_levemir:
        for dt_ev, _, units in manual_levemir:
            h_ago = (utc_dt - dt_ev).total_seconds() / 3600.0
            if 0.0 <= h_ago <= 24.0:
                levemir_events.append((h_ago, units))
    else:
        for day_back in range(-1, 2):
            dose_aest = sched_anchor_today - timedelta(days=day_back)
            h_ago = (aest_dt - dose_aest).total_seconds() / 3600.0
            if 0.0 <= h_ago <= 24.0 and levemir_daily_u > 0:
                levemir_events.append((h_ago, levemir_daily_u))

    # Gamma(k=2, theta) normalized PDF: f(h) = (h / theta^2) * exp(-h / theta), integral_0^inf = 1.0
    # Toujeo U300: broad flat depot blended with theta=13.5h (spans >36h with multi-day overlap)
    toujeo_u_hr = 0.0
    theta_t = 13.5
    for h, u in toujeo_events:
        # Smooth onset over first 1.5h, flat plateau
        kernel = (h / (theta_t * theta_t)) * math.exp(-h / theta_t)
        toujeo_u_hr += u * kernel

    # Levemir 3U: theta=5.2h -> gentle peak around ~5.2-6.5h post-20:15 (~01:30-02:45 AEST), mostly gone by ~16h
    levemir_u_hr = 0.0
    theta_l = 5.2
    for h, u in levemir_events:
        kernel = (h / (theta_l * theta_l)) * math.exp(-h / theta_l)
        levemir_u_hr += u * kernel

    return round(toujeo_u_hr, 4), round(levemir_u_hr, 4)


class CoupledMetabolicTwin:
    """Deterministic 1-minute ODE engine for the 8-Node Grounded Physion Graph."""

    def __init__(
        self,
        seed: int = 42,
        start_time_utc: Optional[datetime] = None,
        sensor_serial: str = "SIM-LIBRE2PLUS-0001",
        initial_wear_hours: float = 48.0,
        basal_glucose_mmol: float = 5.4,
        toujeo_daily_u: Optional[float] = None,
        levemir_daily_u: Optional[float] = None,
        carb_ratio_g_per_u: Optional[float] = None,
    ):
        self.rng = random.Random(seed)
        self.current_time = start_time_utc or datetime(2026, 12, 21, 0, 0, 0, tzinfo=timezone.utc)
        self.sensor_serial = sensor_serial
        self.elapsed_wear_hours = float(initial_wear_hours)
        self.basal_glucose_mmol = float(basal_glucose_mmol)

        self.toujeo_daily_u = (
            float(toujeo_daily_u) if toujeo_daily_u is not None else settings.TOUJEO_DAILY_UNITS
        )
        self.levemir_daily_u = (
            float(levemir_daily_u) if levemir_daily_u is not None else settings.LEVEMIR_DAILY_UNITS
        )
        self.carb_ratio = (
            float(carb_ratio_g_per_u)
            if carb_ratio_g_per_u is not None
            else settings.NOVORAPID_CARB_RATIO_G_PER_U
        )

        # Plasma, ISF & Hovorka 2-compartment gut state
        self.plasma_bg_mmol: float = basal_glucose_mmol
        self.isf_bg_mmol: float = basal_glucose_mmol
        self.gut_comp1_g: float = 0.0
        self.gut_comp2_g: float = 0.0
        self.current_gi_tau_min: float = 42.0

        # NovoRapid 2-compartment subcutaneous bolus PK (tau_novo ~ 55 min peak)
        self.novorapid_sc1_u: float = 0.0
        self.novorapid_sc2_u: float = 0.0
        self.remote_insulin_action_x: float = 0.0
        self.manual_basal_doses: List[Tuple[datetime, str, float]] = []

        # Fitbit Versa wearable & behavioral state
        self.activity_mets: float = 1.0
        self.exercise_remaining_min: float = 0.0
        self.sleep_debt_score: float = 16.0
        self.is_asleep: bool = False
        self.external_stress_boost: float = 0.0

        # Libre 2 Plus mechanical compression state
        self.compression_target: float = 0.0
        self.compression_load: float = 0.0
        self.compression_remaining_min: float = 0.0
        self.compression_isf_dip_mmol: float = 0.0

        self.kalman = CausalGlucoseKalmanFilter()
        self._catalog = {p.node_id: p for p in build_physion_8_node_catalog()}

    # --- Meal, Insulin & Wearable Scenario Triggers ---

    def ingest_meal(
        self,
        carbs_g: float,
        gi_class: Literal["LOW_GI", "MEDIUM_GI", "HIGH_GI"] = "MEDIUM_GI",
        accompanying_insulin_u: Optional[float] = None,
    ) -> None:
        """Logs carbs into NODE-03 and accompanying NovoRapid bolus (default 1U : 10g) into NODE-04."""
        c_g = max(0.0, float(carbs_g))
        self.gut_comp1_g += c_g
        self.current_gi_tau_min = GI_TAU_MINUTES.get(gi_class, 42.0)
        bolus_u = (
            float(accompanying_insulin_u)
            if accompanying_insulin_u is not None
            else (c_g / max(1.0, self.carb_ratio))
        )
        self.inject_novorapid(bolus_u)

    def inject_novorapid(self, units: float) -> None:
        self.novorapid_sc1_u += max(0.0, float(units))

    def log_basal_injection(
        self, brand: Literal["TOUJEO", "LEVEMIR"], units: float, timestamp_utc: Optional[datetime] = None
    ) -> None:
        ts = timestamp_utc or self.current_time
        self.manual_basal_doses.append((ts, brand, max(0.0, float(units))))

    def trigger_exercise(self, intensity_mets: float = 6.5, duration_minutes: float = 35.0) -> None:
        self.activity_mets = max(1.0, float(intensity_mets))
        self.exercise_remaining_min = max(1.0, float(duration_minutes))

    def trigger_compression_low(self, pressure_index: float = 0.88, duration_minutes: float = 25.0) -> None:
        self.is_asleep = True
        self.compression_target = min(1.0, max(0.45, float(pressure_index)))
        self.compression_remaining_min = max(2.0, float(duration_minutes))

    def release_compression(self) -> None:
        self.compression_target = 0.0
        self.compression_remaining_min = 0.0

    def trigger_true_hypoglycemia(self, excess_insulin_u: float = 4.2) -> None:
        added_u = max(0.5, float(excess_insulin_u))
        self.novorapid_sc2_u += added_u
        self.remote_insulin_action_x += added_u * 0.0048

    def reset_euglycemic(self) -> None:
        self.plasma_bg_mmol = self.basal_glucose_mmol
        self.isf_bg_mmol = self.basal_glucose_mmol
        self.gut_comp1_g = 0.0
        self.gut_comp2_g = 0.0
        self.novorapid_sc1_u = 0.0
        self.novorapid_sc2_u = 0.0
        self.remote_insulin_action_x = 0.0
        self.activity_mets = 1.0
        self.exercise_remaining_min = 0.0
        self.compression_target = 0.0
        self.compression_load = 0.0
        self.compression_remaining_min = 0.0
        self.compression_isf_dip_mmol = 0.0

    # --- Helpers ---

    def _compute_circadian_dawn_index(self, local_hour_float: float) -> float:
        dawn_gaussian = 0.58 * math.exp(-0.5 * ((local_hour_float - 6.5) / 1.8) ** 2)
        afternoon_base = 0.16 + 0.08 * math.cos((local_hour_float - 14.0) * math.pi / 12.0)
        return min(1.0, max(0.05, afternoon_base + dawn_gaussian + self.external_stress_boost))

    def _classify_state(
        self,
        displayed_cgm_mmol: Optional[float],
        roc_mmol_min: Optional[float],
        carb_rate_g_min: float,
        dawn_idx: float,
    ) -> SimulationStateLiteral:
        if self.elapsed_wear_hours < 1.0 or displayed_cgm_mmol is None:
            return "SENSOR_WARMUP"
        if self.compression_load >= 0.45 and self.compression_isf_dip_mmol >= 0.7:
            return "SENSOR_COMPRESSION_ARTIFACT"
        if displayed_cgm_mmol < 3.9 or (
            displayed_cgm_mmol < 4.65 and (roc_mmol_min or 0.0) <= -0.045
        ):
            return "IMPENDING_HYPO_30M"
        if displayed_cgm_mmol > 8.2 and carb_rate_g_min > 0.10:
            return "POSTPRANDIAL_SPIKE"
        if dawn_idx >= 0.52 and displayed_cgm_mmol > self.basal_glucose_mmol + 0.9 and carb_rate_g_min < 0.05:
            return "DAWN_PHENOMENON"
        if self.activity_mets >= 3.0 and (roc_mmol_min or 0.0) < -0.03:
            return "EXERCISE_UPTAKE_DROP"
        return "EUGLYCEMIC_STABLE"

    def step_8_node_frame(
        self,
        dt_minutes: float = 1.0,
        real_cgm_mmol: Optional[float] = None,
        real_timestamp_iso: Optional[str] = None,
        real_trend_arrow: Optional[GlucoseTrendArrow] = None,
        real_record_source: RecordSource = RecordSource.LIVE_1M_STREAM,
        real_sensor_serial: Optional[str] = None,
        tenant_id: str = "DEMO-ORG",
        project_id: str = "DEMO-PRJ-01",
    ) -> List[TelemetryPayload]:
        """Advances the 8-node physiological, 3-insulin & Fitbit Versa graph by 1 minute."""
        if real_timestamp_iso:
            ts_dt = datetime.fromisoformat(real_timestamp_iso.replace("Z", "+00:00"))
            ts_dt = ts_dt.replace(tzinfo=timezone.utc) if ts_dt.tzinfo is None else ts_dt.astimezone(timezone.utc)
            self.current_time = ts_dt
        else:
            self.current_time = self.current_time + timedelta(minutes=dt_minutes)

        ts_iso = self.current_time.isoformat()
        self.elapsed_wear_hours += dt_minutes / 60.0
        serial = real_sensor_serial or self.sensor_serial
        wear_day = min(15, max(1, int(self.elapsed_wear_hours // 24.0) + 1))

        # Local Brisbane AEST clock (UTC+10)
        local_dt = self.current_time + timedelta(hours=10)
        local_hour = local_dt.hour + local_dt.minute / 60.0
        circ_angle = 2.0 * math.pi * (local_hour / 24.0)
        circ_sin = round(math.sin(circ_angle), 4)
        circ_cos = round(math.cos(circ_angle), 4)

        auto_sleep = (local_hour >= 22.75 or local_hour <= 6.25) and self.activity_mets < 1.5
        asleep = self.is_asleep or auto_sleep

        # 1. Activity / Exercise METs decay (part of NODE-07 Fitbit Versa)
        if self.exercise_remaining_min > 0.0:
            self.exercise_remaining_min = max(0.0, self.exercise_remaining_min - dt_minutes)
            if self.exercise_remaining_min == 0.0:
                self.activity_mets = 1.0
        mets = round(max(0.85, self.activity_mets + (0.0 if asleep else self.rng.uniform(-0.04, 0.08))), 2)

        # 2. Hovorka 2-Compartment Gut Carbohydrate Appearance (NODE-03)
        k_gut = 1.0 / max(10.0, self.current_gi_tau_min)
        d_c1 = -k_gut * self.gut_comp1_g * dt_minutes
        self.gut_comp1_g = max(0.0, self.gut_comp1_g + d_c1)
        carb_appearance_g_min = k_gut * self.gut_comp2_g
        self.gut_comp2_g = max(0.0, self.gut_comp2_g - d_c1 - carb_appearance_g_min * dt_minutes)

        # 3. Specific 3-Insulin Pharmacokinetics:
        #    NODE-04: NovoRapid 2-compartment rapid bolus (tau_novo = 55 min)
        tau_novo = 55.0
        d_n1 = (self.novorapid_sc1_u / tau_novo) * dt_minutes
        self.novorapid_sc1_u = max(0.0, self.novorapid_sc1_u - d_n1)
        novo_appearance_u_min = self.novorapid_sc2_u / tau_novo
        self.novorapid_sc2_u = max(0.0, self.novorapid_sc2_u + d_n1 - novo_appearance_u_min * dt_minutes)
        novorapid_iob_u = round(self.novorapid_sc1_u + self.novorapid_sc2_u, 3)

        #    NODE-05 (Toujeo 14U @ 20:15 AEST) & NODE-06 (Levemir 3U @ 20:15 AEST)
        toujeo_u_hr, levemir_u_hr = compute_scheduled_basal_rates_u_hr(
            self.current_time,
            toujeo_daily_u=self.toujeo_daily_u,
            levemir_daily_u=self.levemir_daily_u,
            schedule_hour_aest=settings.BASAL_SCHEDULE_HOUR_AEST,
            schedule_min_aest=settings.BASAL_SCHEDULE_MINUTE_AEST,
            extra_doses=self.manual_basal_doses,
        )
        total_basal_u_hr = toujeo_u_hr + levemir_u_hr
        equilibrium_basal_u_hr = (self.toujeo_daily_u + self.levemir_daily_u) / 24.0  # ~0.708 U/hr
        basal_deviation_u_hr = total_basal_u_hr - equilibrium_basal_u_hr

        # Effective remote insulin action X combines NovoRapid bolus flux + basal deviation from 24h mean
        target_x = max(0.0, novo_appearance_u_min * 0.42 + max(-0.004, basal_deviation_u_hr * 0.006))
        self.remote_insulin_action_x += (target_x - self.remote_insulin_action_x) * (dt_minutes / 24.0)
        combined_active_u = round(novorapid_iob_u + total_basal_u_hr, 3)

        # 4. Circadian Dawn Hepatic Drive (NODE-08) & Plasma BG ODE (NODE-02)
        dawn_idx = self._compute_circadian_dawn_index(local_hour)
        dawn_hepatic_push = max(0.0, (dawn_idx - 0.34)) * 0.072
        sg = 0.022
        carb_bg_gain = carb_appearance_g_min * 0.155
        exercise_uptake = max(0.0, mets - 1.15) * 0.018

        d_plasma = (
            -sg * (self.plasma_bg_mmol - self.basal_glucose_mmol)
            - self.remote_insulin_action_x * self.plasma_bg_mmol
            + carb_bg_gain
            + dawn_hepatic_push
            - exercise_uptake
        ) * dt_minutes
        self.plasma_bg_mmol = max(2.0, min(26.0, self.plasma_bg_mmol + d_plasma + self.rng.gauss(0.0, 0.014)))

        # 5. Vascular-to-ISF Diffusion Lag (NODE-02 -> NODE-01)
        tau_isf_min = 6.5 if mets > 3.0 else (10.5 if self.plasma_bg_mmol > self.isf_bg_mmol + 0.5 else 8.0)
        self.isf_bg_mmol += ((self.plasma_bg_mmol - self.isf_bg_mmol) / tau_isf_min) * dt_minutes

        # 6. Compression-Low & Sensor Wear Kinematics (NODE-08)
        if self.compression_remaining_min > 0.0:
            self.compression_remaining_min = max(0.0, self.compression_remaining_min - dt_minutes)
            if self.compression_remaining_min == 0.0:
                self.compression_target = 0.0
        tau_comp = 3.5 if self.compression_target > self.compression_load else 2.0
        self.compression_load = max(
            0.0, min(1.0, self.compression_load + ((self.compression_target - self.compression_load) / tau_comp) * dt_minutes)
        )
        self.compression_isf_dip_mmol = 2.45 * (self.compression_load ** 1.35)

        if self.elapsed_wear_hours < 12.0:
            drift_score = -0.22 + self.rng.gauss(0.0, 0.12)
        elif self.elapsed_wear_hours > 324.0:
            drift_score = -0.16 * ((self.elapsed_wear_hours - 324.0) / 36.0)
        else:
            drift_score = self.rng.gauss(0.0, 0.025)

        # 7. Resolve NODE-01 (Live Libre 2 Plus Physical vs Synthetic)
        is_warmup = self.elapsed_wear_hours < 1.0 and real_cgm_mmol is None
        if real_cgm_mmol is not None:
            cgm_origin = DataOrigin.PHYSICAL
            cgm_source = real_record_source
            displayed_mmol: Optional[float] = round(float(real_cgm_mmol), 2)
            k_g, k_roc, k_arrow = self.kalman.update(f"{tenant_id}:{serial}", ts_iso, displayed_mmol)
            deconv_plasma = (k_g or displayed_mmol) + tau_isf_min * (k_roc or 0.0)
            self.plasma_bg_mmol = 0.30 * self.plasma_bg_mmol + 0.70 * max(2.0, deconv_plasma)
            self.isf_bg_mmol = displayed_mmol
            cgm_arrow = real_trend_arrow or k_arrow
            cgm_quality = MeasurementQuality.VALID
        elif is_warmup:
            cgm_origin = DataOrigin.SIMULATED
            cgm_source = RecordSource.SIMULATED
            displayed_mmol = None
            k_g, k_roc, cgm_arrow = None, None, GlucoseTrendArrow.NOT_COMPUTABLE
            cgm_quality = MeasurementQuality.WARMUP
        else:
            cgm_origin = DataOrigin.SIMULATED
            cgm_source = RecordSource.SIMULATED
            raw_isf = self.isf_bg_mmol - self.compression_isf_dip_mmol + drift_score * 0.25
            quantized_mgdl = round(max(38.0, min(505.0, raw_isf * 18.0182)))
            if quantized_mgdl < 40:
                displayed_mmol, k_g, k_roc, cgm_arrow = None, None, None, GlucoseTrendArrow.NOT_COMPUTABLE
                cgm_quality = MeasurementQuality.OUT_OF_RANGE_LO
            elif quantized_mgdl > 500:
                displayed_mmol, k_g, k_roc, cgm_arrow = None, None, None, GlucoseTrendArrow.NOT_COMPUTABLE
                cgm_quality = MeasurementQuality.OUT_OF_RANGE_HI
            else:
                displayed_mmol = round(quantized_mgdl / 18.0182, 2)
                k_g, k_roc, cgm_arrow = self.kalman.update(f"{tenant_id}:{serial}", ts_iso, displayed_mmol)
                cgm_quality = (
                    MeasurementQuality.COMPRESSION_SUSPECT
                    if self.compression_load >= 0.55
                    else MeasurementQuality.VALID
                )

        # 8. Fitbit Versa Multimodal Telemetry Synthesis (NODE-07)
        #    Models HR (bpm), RMSSD HRV (ms), Steps/min, Active Zone Minutes, SpO2 (%), BrPM, Skin dT (C), Sleep Stage
        adrenergic_hypo_drive = max(0.0, (3.85 - self.plasma_bg_mmol)) * 18.5
        base_hr = 55.0 if asleep else 66.0
        hr_bpm = round(
            base_hr + (mets - 1.0) * 14.5 + adrenergic_hypo_drive + dawn_idx * 4.5 + self.rng.gauss(0.0, 0.9),
            1,
        )
        hrv_rmssd = round(
            max(8.0, (63.0 if asleep else 46.0) - adrenergic_hypo_drive * 1.4 - (mets - 1.0) * 6.5 + self.rng.gauss(0.0, 1.1)),
            1,
        )
        steps_min = 0.0 if asleep or mets < 1.35 else round(min(185.0, (mets - 1.0) * 24.0 + self.rng.uniform(0, 8)), 0)
        azm_rate = 2.0 if hr_bpm >= 122.0 else (1.0 if hr_bpm >= 102.0 else 0.0)
        spo2_pct = round(min(99.5, max(92.0, 96.8 + self.rng.gauss(0.0, 0.35))), 1) if asleep else None
        brpm = round(13.8 + (mets - 1.0) * 2.2 + adrenergic_hypo_drive * 0.12 + self.rng.gauss(0.0, 0.25), 1)
        skin_temp_delta = round(
            (0.65 * self.compression_load)
            - (0.35 * max(0.0, 3.8 - self.plasma_bg_mmol))
            + (0.20 * min(3.0, mets - 1.0))
            + self.rng.gauss(0.0, 0.03),
            2,
        )
        if not asleep:
            sleep_stage = 0  # Awake
        else:
            # 90-minute ultradian sleep cycle across Light (2), Deep (3), REM (1)
            cycle_phase = (local_hour * 60.0) % 90.0
            sleep_stage = 3 if cycle_phase < 28.0 else (1 if cycle_phase > 68.0 else 2)

        sim_state = self._classify_state(displayed_mmol, k_roc, carb_appearance_g_min, dawn_idx)

        def _make_node(
            node_id: str,
            origin: DataOrigin,
            rec_src: RecordSource,
            src_label: str,
            **fields,
        ) -> TelemetryPayload:
            prof = self._catalog[node_id]
            return TelemetryPayload(
                timestamp=ts_iso,
                well_id=prof.well_id,
                node_id=node_id,
                sensor_id=prof.sensor_id,
                sensor_serial=serial if node_id == "NODE-01" else None,
                sensor_type=prof.sensor_technology,
                zone=prof.zone,
                wear_day=wear_day if node_id in ("NODE-01", "NODE-08") else None,
                elapsed_wear_hours=round(self.elapsed_wear_hours, 3) if node_id in ("NODE-01", "NODE-08") else None,
                data_origin=origin,
                record_source=rec_src,
                source_id=src_label,
                tenant_id=tenant_id,
                project_id=project_id,
                simulation_state=sim_state,
                **fields,
            )

        return [
            _make_node(
                "NODE-01",
                cgm_origin,
                cgm_source,
                "LIBRE2PLUS-BRIDGE" if cgm_origin == DataOrigin.PHYSICAL else "PHYSION-TWIN-V2",
                glucose_mmol=displayed_mmol,
                glucose_mgdl=mmol_to_mgdl(displayed_mmol) if displayed_mmol is not None else None,
                kalman_glucose_mmol=k_g,
                rate_of_change_mmol_min=k_roc,
                trend_arrow=cgm_arrow,
                quality_flag=cgm_quality,
            ),
            _make_node(
                "NODE-02",
                DataOrigin.SCHEDULED_PK if cgm_origin == DataOrigin.PHYSICAL else DataOrigin.SIMULATED,
                RecordSource.PK_PROJECTION if cgm_origin == DataOrigin.PHYSICAL else RecordSource.SIMULATED,
                "FICK-DECONVOLUTION",
                plasma_bg_est_mmol=round(self.plasma_bg_mmol, 3),
            ),
            _make_node(
                "NODE-03",
                DataOrigin.SCHEDULED_PK,
                RecordSource.PK_PROJECTION,
                "HOVORKA-CARB-LOG",
                carb_absorption_g_min=round(carb_appearance_g_min, 4),
            ),
            _make_node(
                "NODE-04",
                DataOrigin.SCHEDULED_PK,
                RecordSource.PK_PROJECTION,
                "NOVORAPID-PK-1U10G",
                novorapid_iob_u=novorapid_iob_u,
                active_insulin_u=combined_active_u,
            ),
            _make_node(
                "NODE-05",
                DataOrigin.SCHEDULED_PK,
                RecordSource.PK_PROJECTION,
                "TOUJEO-14U-2015AEST",
                toujeo_basal_u_hr=toujeo_u_hr,
            ),
            _make_node(
                "NODE-06",
                DataOrigin.SCHEDULED_PK,
                RecordSource.PK_PROJECTION,
                "LEVEMIR-3U-2015AEST",
                levemir_basal_u_hr=levemir_u_hr,
            ),
            _make_node(
                "NODE-07",
                DataOrigin.SIMULATED,
                RecordSource.SIMULATED,
                "FITBIT-VERSA-SIM-TWIN",
                heart_rate_bpm=hr_bpm,
                hrv_rmssd_ms=hrv_rmssd,
                activity_mets=mets,
                steps_per_min=steps_min,
                active_zone_min=azm_rate,
                spo2_pct=spo2_pct,
                breathing_rate_brpm=brpm,
                skin_temp_delta_c=skin_temp_delta,
                sleep_stage_code=sleep_stage,
                skin_temp_c=round(33.1 + skin_temp_delta, 2),
            ),
            _make_node(
                "NODE-08",
                DataOrigin.SCHEDULED_PK,
                RecordSource.PK_PROJECTION,
                "AEST-CLOCK-AND-LIBRE-META",
                circadian_sin=circ_sin,
                circadian_cos=circ_cos,
                cortisol_stress_index=round(dawn_idx, 4),
                sensor_drift_score=round(drift_score, 4),
                compression_pressure_index=round(self.compression_load, 4),
            ),
        ]

    # Backward-compatible method alias for existing Step 3/4/5 unit tests
    step_10_node_frame = step_8_node_frame