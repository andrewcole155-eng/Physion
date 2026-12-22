# app/ingestion/normalizer.py
import math
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

from app.ingestion.kalman import CausalGlucoseKalmanFilter, shared_glucose_kalman
from app.models.telemetry import (
    MMOL_TO_MGDL,
    MeasurementQuality,
    MeasurementType,
    RecordSource,
    StandardizedObservation,
    TelemetryPayload,
    mmol_to_mgdl,
)

LIBRE2_PLUS_LO_MMOL = 2.2   # ~40 mg/dL sensor LO display cutoff
LIBRE2_PLUS_HI_MMOL = 27.8  # ~500 mg/dL sensor HI display cutoff

CANONICAL_UNITS: Dict[MeasurementType, str] = {
    # Physion canonical physiological units
    MeasurementType.GLUCOSE_ISF: "mmol/L",
    MeasurementType.GLUCOSE_PLASMA_EST: "mmol/L",
    MeasurementType.GLUCOSE_ROC: "mmol/L/min",
    MeasurementType.CARB_ABSORPTION: "g/min",
    MeasurementType.ACTIVE_INSULIN: "U",
    MeasurementType.HEART_RATE: "bpm",
    MeasurementType.HRV_RMSSD: "ms",
    MeasurementType.ACTIVITY_METS: "MET",
    MeasurementType.SLEEP_DEBT: "score",
    MeasurementType.CORTISOL_INDEX: "index",
    MeasurementType.SKIN_TEMPERATURE: "C",
    MeasurementType.HYDRATION_INDEX: "index",
    MeasurementType.SENSOR_DRIFT: "score",
    MeasurementType.COMPRESSION_PRESSURE: "index",
    # Legacy bridge units (retained until Step 5)
    MeasurementType.PRESSURE: "psi",
    MeasurementType.TEMPERATURE: "C",
    MeasurementType.CO2_CONCENTRATION: "ppm",
    MeasurementType.CO2_FLUX: "umol/m2/s",
    MeasurementType.DISSOLVED_CO2: "mg/L",
    MeasurementType.PH: "pH",
    MeasurementType.CONDUCTIVITY: "uS/cm",
    MeasurementType.SEISMIC_NOISE: "dB",
    MeasurementType.SEISMIC_MAGNITUDE: "Mw",
    MeasurementType.INJECTION_RATE: "tpd",
    MeasurementType.DAS_ACOUSTIC_ENERGY: "dB_rel_strain_rate",
    MeasurementType.DTS_TEMPERATURE: "C",
}

PHYSICAL_PLAUSIBILITY_BOUNDS: Dict[MeasurementType, Tuple[float, float]] = {
    MeasurementType.GLUCOSE_ISF: (LIBRE2_PLUS_LO_MMOL, LIBRE2_PLUS_HI_MMOL),
    MeasurementType.GLUCOSE_PLASMA_EST: (1.5, 35.0),
    MeasurementType.GLUCOSE_ROC: (-0.6, 0.6),
    MeasurementType.CARB_ABSORPTION: (0.0, 5.0),
    MeasurementType.ACTIVE_INSULIN: (0.0, 50.0),
    MeasurementType.HEART_RATE: (25.0, 240.0),
    MeasurementType.HRV_RMSSD: (2.0, 300.0),
    MeasurementType.ACTIVITY_METS: (0.7, 25.0),
    MeasurementType.SLEEP_DEBT: (0.0, 100.0),
    MeasurementType.CORTISOL_INDEX: (0.0, 1.0),
    MeasurementType.SKIN_TEMPERATURE: (20.0, 43.0),
    MeasurementType.HYDRATION_INDEX: (0.0, 1.0),
    MeasurementType.SENSOR_DRIFT: (-5.0, 5.0),
    MeasurementType.COMPRESSION_PRESSURE: (0.0, 1.0),
    # Legacy bridge bounds
    MeasurementType.PRESSURE: (0.0, 15000.0),
    MeasurementType.TEMPERATURE: (-40.0, 250.0),
    MeasurementType.CO2_CONCENTRATION: (0.0, 1_000_000.0),
    MeasurementType.CO2_FLUX: (-50.0, 5000.0),
    MeasurementType.DISSOLVED_CO2: (0.0, 10000.0),
    MeasurementType.PH: (0.0, 14.0),
    MeasurementType.CONDUCTIVITY: (0.0, 200000.0),
    MeasurementType.SEISMIC_NOISE: (-140.0, 120.0),
    MeasurementType.SEISMIC_MAGNITUDE: (-4.0, 8.0),
    MeasurementType.INJECTION_RATE: (0.0, 50000.0),
}


def convert_to_canonical_unit(
    value: float, raw_unit: str, measurement_type: MeasurementType
) -> Tuple[float, str]:
    """Normalizes incoming physiological (mmol/L, mg/dL) and bridge units into canonical units."""
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"Non-finite measurement value: {value}")

    u = raw_unit.strip()
    u_low = u.lower()
    canonical = CANONICAL_UNITS[measurement_type]

    if measurement_type in (MeasurementType.GLUCOSE_ISF, MeasurementType.GLUCOSE_PLASMA_EST):
        if u_low in ("mmol/l", "mmol", "mm"):
            return round(value, 3), canonical
        if u_low in ("mg/dl", "mgdl", "mg/100ml"):
            return round(value / MMOL_TO_MGDL, 3), canonical

    elif measurement_type == MeasurementType.GLUCOSE_ROC:
        if u_low in ("mmol/l/min", "mmol/min"):
            return round(value, 4), canonical
        if u_low in ("mg/dl/min", "mgdl/min"):
            return round(value / MMOL_TO_MGDL, 4), canonical

    elif measurement_type in (
        MeasurementType.SKIN_TEMPERATURE,
        MeasurementType.TEMPERATURE,
        MeasurementType.DTS_TEMPERATURE,
    ):
        if u_low in ("c", "°c", "degc", "celsius"):
            return round(value, 4), canonical
        if u_low in ("k", "kelvin"):
            return round(value - 273.15, 4), canonical
        if u_low in ("f", "°f", "degf", "fahrenheit"):
            return round((value - 32.0) * (5.0 / 9.0), 4), canonical

    elif measurement_type == MeasurementType.PRESSURE:
        if u_low in ("psi", "psia", "psig"):
            return round(value, 4), canonical
        if u_low == "mpa":
            return round(value * 145.037738, 4), canonical
        if u_low == "kpa":
            return round(value * 0.1450377, 4), canonical
        if u_low == "bar":
            return round(value * 14.5037738, 4), canonical
        if u_low == "pa":
            return round(value / 6894.757, 4), canonical

    elif measurement_type == MeasurementType.CO2_CONCENTRATION:
        if u_low in ("ppm", "ppmv", "umol/mol"):
            return round(value, 3), canonical
        if u_low in ("%", "%vol", "%_vol", "percent", "vol%"):
            return round(value * 10000.0, 3), canonical
        if u_low in ("mg/m3", "mg/m^3"):
            return round(value * (24.45 / 44.01), 3), canonical

    elif measurement_type == MeasurementType.DISSOLVED_CO2:
        if u_low in ("mg/l", "ppm_aq", "g/m3"):
            return round(value, 3), canonical
        if u_low in ("mmol/l", "mm"):
            return round(value * 44.01, 3), canonical

    elif measurement_type == MeasurementType.CO2_FLUX:
        if u_low in ("umol/m2/s", "µmol/m2/s", "umol m-2 s-1"):
            return round(value, 4), canonical
        if u_low in ("g/m2/d", "g/m2/day"):
            return round(value / 3.80246, 4), canonical

    elif measurement_type == MeasurementType.CONDUCTIVITY:
        if u_low in ("us/cm", "µs/cm"):
            return round(value, 3), canonical
        if u_low in ("ms/cm",):
            return round(value * 1000.0, 3), canonical

    elif measurement_type == MeasurementType.INJECTION_RATE:
        if u_low in ("tpd", "t/d", "tons/day"):
            return round(value, 3), canonical
        if u_low in ("kg/s",):
            return round(value * 86.4, 3), canonical
        if u_low in ("mtpa", "mt/yr"):
            return round((value * 1_000_000.0) / 365.25, 3), canonical

    if u_low == canonical.lower():
        return round(value, 4), canonical

    raise ValueError(f"Unsupported unit '{raw_unit}' for measurement type {measurement_type.value}")


def validate_observation_timestamp(
    timestamp_iso: str, max_future_skew_seconds: float = 120.0
) -> datetime:
    dt = datetime.fromisoformat(timestamp_iso.replace("Z", "+00:00"))
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    now = datetime.now(timezone.utc)
    if dt > now + timedelta(seconds=max_future_skew_seconds):
        raise ValueError(f"Observation timestamp {dt.isoformat()} exceeds future clock skew tolerance.")
    return dt


def normalize_and_validate_observation(
    obs: StandardizedObservation,
    range_min: Optional[float] = None,
    range_max: Optional[float] = None,
) -> Tuple[StandardizedObservation, float, str]:
    validate_observation_timestamp(obs.timestamp)
    norm_val, norm_unit = convert_to_canonical_unit(obs.value, obs.unit, obs.measurement_type)

    quality = obs.quality
    if obs.measurement_type == MeasurementType.GLUCOSE_ISF:
        if norm_val < LIBRE2_PLUS_LO_MMOL:
            quality = MeasurementQuality.OUT_OF_RANGE_LO
        elif norm_val > LIBRE2_PLUS_HI_MMOL:
            quality = MeasurementQuality.OUT_OF_RANGE_HI
    else:
        bounds = PHYSICAL_PLAUSIBILITY_BOUNDS.get(obs.measurement_type)
        if bounds and not (bounds[0] <= norm_val <= bounds[1]):
            quality = MeasurementQuality.OUT_OF_RANGE

        if range_min is not None and norm_val < range_min:
            quality = MeasurementQuality.OUT_OF_RANGE
        if range_max is not None and norm_val > range_max:
            quality = MeasurementQuality.OUT_OF_RANGE

    updated = obs.model_copy(update={"quality": quality})
    return updated, norm_val, norm_unit


def project_observation_to_telemetry_payload(
    obs: StandardizedObservation,
    norm_val: float,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    sensor_type: str = "CGM_LIBRE2_PLUS",
    kalman_filter: Optional[CausalGlucoseKalmanFilter] = shared_glucose_kalman,
) -> TelemetryPayload:
    """
    Projects a single-channel StandardizedObservation onto TelemetryPayload without fabricating
    unmeasured channels. For GLUCOSE_ISF readings, stores both mmol/L and mg/dL and computes
    causal 2-state Kalman glucose & RoC on sequential streams.
    """
    kwargs = {
        "timestamp": obs.timestamp,
        "well_id": obs.well_id,
        "node_id": obs.node_id,
        "sensor_id": obs.sensor_id,
        "sensor_serial": obs.sensor_serial,
        "sensor_type": sensor_type,
        "zone": obs.zone,
        "depth_m": z,
        "x": x,
        "y": y,
        "z": z,
        "record_source": obs.record_source,
        "measurement_uncertainty": obs.uncertainty,
        "quality_flag": obs.quality,
        "sensor_status": obs.sensor_status,
        "data_origin": obs.data_origin,
        "source_id": obs.source_id,
        "tenant_id": obs.tenant_id,
        "project_id": obs.project_id,
        "simulation_state": "NORMAL",
    }

    mt = obs.measurement_type
    if mt == MeasurementType.GLUCOSE_ISF:
        # Null out clipped LO/HI numeric glucose so downstream CV%/IQR/GNN aren't poisoned
        if obs.quality in (
            MeasurementQuality.WARMUP,
            MeasurementQuality.SENSOR_ERROR,
            MeasurementQuality.OUT_OF_RANGE_LO,
            MeasurementQuality.OUT_OF_RANGE_HI,
        ):
            kwargs["glucose_mmol"] = None
            kwargs["glucose_mgdl"] = None
        else:
            kwargs["glucose_mmol"] = norm_val
            kwargs["glucose_mgdl"] = (
                round(obs.value, 1)
                if obs.unit.strip().lower() in ("mg/dl", "mgdl")
                else mmol_to_mgdl(norm_val)
            )
            if kalman_filter is not None and obs.record_source != RecordSource.BACKFILL_HISTORIC:
                stream_key = f"{obs.tenant_id}:{obs.sensor_serial or obs.sensor_id}"
                k_g, k_roc, k_arrow = kalman_filter.update(stream_key, obs.timestamp, norm_val)
                kwargs["kalman_glucose_mmol"] = k_g
                kwargs["rate_of_change_mmol_min"] = k_roc
                kwargs["trend_arrow"] = k_arrow
    elif mt == MeasurementType.GLUCOSE_PLASMA_EST:
        kwargs["plasma_bg_est_mmol"] = norm_val
    elif mt == MeasurementType.CARB_ABSORPTION:
        kwargs["carb_absorption_g_min"] = norm_val
    elif mt == MeasurementType.ACTIVE_INSULIN:
        kwargs["active_insulin_u"] = norm_val
    elif mt == MeasurementType.HEART_RATE:
        kwargs["heart_rate_bpm"] = norm_val
    elif mt == MeasurementType.HRV_RMSSD:
        kwargs["hrv_rmssd_ms"] = norm_val
    elif mt == MeasurementType.ACTIVITY_METS:
        kwargs["activity_mets"] = norm_val
    elif mt == MeasurementType.SLEEP_DEBT:
        kwargs["sleep_debt_score"] = norm_val
    elif mt == MeasurementType.CORTISOL_INDEX:
        kwargs["cortisol_stress_index"] = norm_val
    elif mt == MeasurementType.SKIN_TEMPERATURE:
        kwargs["skin_temp_c"] = norm_val
    elif mt == MeasurementType.HYDRATION_INDEX:
        kwargs["hydration_index"] = norm_val
    elif mt == MeasurementType.SENSOR_DRIFT:
        kwargs["sensor_drift_score"] = norm_val
    elif mt == MeasurementType.COMPRESSION_PRESSURE:
        kwargs["compression_pressure_index"] = norm_val
    # Legacy bridge projections
    elif mt == MeasurementType.PRESSURE:
        kwargs["pressure_psi"] = norm_val
    elif mt in (MeasurementType.TEMPERATURE, MeasurementType.DTS_TEMPERATURE):
        kwargs["temperature_c"] = norm_val
    elif mt == MeasurementType.SEISMIC_NOISE:
        kwargs["seismic_noise_db"] = norm_val
    elif mt == MeasurementType.INJECTION_RATE:
        kwargs["injection_rate_tpd"] = norm_val
    elif mt == MeasurementType.CO2_CONCENTRATION:
        kwargs["co2_concentration_ppm"] = norm_val
    elif mt == MeasurementType.CO2_FLUX:
        kwargs["co2_flux_umol_m2_s"] = norm_val
    elif mt == MeasurementType.DISSOLVED_CO2:
        kwargs["dissolved_co2_mg_l"] = norm_val
    elif mt == MeasurementType.PH:
        kwargs["aquifer_ph"] = norm_val
    elif mt == MeasurementType.CONDUCTIVITY:
        kwargs["conductivity_us_cm"] = norm_val

    return TelemetryPayload(**kwargs)