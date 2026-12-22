# app/models/telemetry.py
"""
Canonical Physion 8-Node Telemetry, 3-Insulin PK & Fitbit Versa Pydantic Contracts.
(Do NOT put SQLAlchemy Base ORM tables in this file — those live in app/models/orm.py.)
"""
import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

MMOL_TO_MGDL = 18.0182

PHYSION_CANONICAL_NODES: Dict[str, str] = {
    "NODE-01": "CGM_ISF",
    "NODE-02": "PLASMA_BG_DECONV",
    "NODE-03": "CARB_GUT_APPEARANCE",
    "NODE-04": "NOVORAPID_BOLUS_IOB",
    "NODE-05": "TOUJEO_BASAL_ACTIVE",
    "NODE-06": "LEVEMIR_BASAL_ACTIVE",
    "NODE-07": "FITBIT_VERSA_WEARABLE",
    "NODE-08": "CIRCADIAN_SENSOR_STATE",
}


class DataOrigin(str, Enum):
    SIMULATED = "SIMULATED"
    PHYSICAL = "PHYSICAL"
    HISTORICAL_IMPORT = "HISTORICAL_IMPORT"
    SCHEDULED_PK = "SCHEDULED_PK"
    MANUAL = "MANUAL"


class RecordSource(str, Enum):
    LIVE_1M_STREAM = "LIVE_1M_STREAM"
    BACKFILL_HISTORIC = "BACKFILL_HISTORIC"
    LAN_WEBHOOK = "LAN_WEBHOOK"
    FITBIT_SYNC = "FITBIT_SYNC"
    CSV_IMPORT = "CSV_IMPORT"
    PK_PROJECTION = "PK_PROJECTION"
    SIMULATED = "SIMULATED"


class InsulinBrand(str, Enum):
    NOVORAPID = "NOVORAPID"
    TOUJEO = "TOUJEO"
    LEVEMIR = "LEVEMIR"


class GlucoseTrendArrow(str, Enum):
    FALLING_QUICKLY = "FALLING_QUICKLY"
    FALLING = "FALLING"
    STABLE = "STABLE"
    RISING = "RISING"
    RISING_QUICKLY = "RISING_QUICKLY"
    NOT_COMPUTABLE = "NOT_COMPUTABLE"

    @classmethod
    def from_libre_code(cls, code: Optional[int]) -> "GlucoseTrendArrow":
        mapping = {
            1: cls.FALLING_QUICKLY,
            2: cls.FALLING,
            3: cls.STABLE,
            4: cls.RISING,
            5: cls.RISING_QUICKLY,
        }
        return mapping.get(code or 0, cls.NOT_COMPUTABLE)

    @classmethod
    def from_roc_mmol_min(cls, roc: Optional[float]) -> "GlucoseTrendArrow":
        if roc is None:
            return cls.NOT_COMPUTABLE
        if roc <= -0.111:
            return cls.FALLING_QUICKLY
        if roc <= -0.055:
            return cls.FALLING
        if roc < 0.055:
            return cls.STABLE
        if roc < 0.111:
            return cls.RISING
        return cls.RISING_QUICKLY


class MeasurementQuality(str, Enum):
    VALID = "VALID"
    WARMUP = "WARMUP"
    SENSOR_ERROR = "SENSOR_ERROR"
    OUT_OF_RANGE_LO = "OUT_OF_RANGE_LO"
    OUT_OF_RANGE_HI = "OUT_OF_RANGE_HI"
    COMPRESSION_SUSPECT = "COMPRESSION_SUSPECT"
    INSERTION_TRAUMA_WINDOW = "INSERTION_TRAUMA_WINDOW"
    SUSPECT = "SUSPECT"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    STUCK = "STUCK"
    DRIFTING = "DRIFTING"
    INTERFERENCE = "INTERFERENCE"
    MISSING = "MISSING"


class SensorOperationalStatus(str, Enum):
    ONLINE = "ONLINE"
    WARMUP = "WARMUP"
    DEGRADED = "DEGRADED"
    EXPIRED = "EXPIRED"
    FAULT = "FAULT"
    OFFLINE = "OFFLINE"


class MeasurementType(str, Enum):
    GLUCOSE_ISF = "GLUCOSE_ISF"
    GLUCOSE_PLASMA_EST = "GLUCOSE_PLASMA_EST"
    GLUCOSE_ROC = "GLUCOSE_ROC"
    CARB_ABSORPTION = "CARB_ABSORPTION"
    NOVORAPID_IOB = "NOVORAPID_IOB"
    TOUJEO_BASAL_RATE = "TOUJEO_BASAL_RATE"
    LEVEMIR_BASAL_RATE = "LEVEMIR_BASAL_RATE"
    ACTIVE_INSULIN = "ACTIVE_INSULIN"
    HEART_RATE = "HEART_RATE"
    HRV_RMSSD = "HRV_RMSSD"
    ACTIVITY_METS = "ACTIVITY_METS"
    STEPS_PER_MIN = "STEPS_PER_MIN"
    SPO2_PCT = "SPO2_PCT"
    BREATHING_RATE = "BREATHING_RATE"
    SKIN_TEMP_DELTA = "SKIN_TEMP_DELTA"
    SLEEP_STAGE = "SLEEP_STAGE"
    SLEEP_DEBT = "SLEEP_DEBT"
    CORTISOL_INDEX = "CORTISOL_INDEX"
    SKIN_TEMPERATURE = "SKIN_TEMPERATURE"
    HYDRATION_INDEX = "HYDRATION_INDEX"
    SENSOR_DRIFT = "SENSOR_DRIFT"
    COMPRESSION_PRESSURE = "COMPRESSION_PRESSURE"

    PRESSURE = "PRESSURE"
    TEMPERATURE = "TEMPERATURE"
    CO2_CONCENTRATION = "CO2_CONCENTRATION"
    CO2_FLUX = "CO2_FLUX"
    DISSOLVED_CO2 = "DISSOLVED_CO2"
    PH = "PH"
    CONDUCTIVITY = "CONDUCTIVITY"
    SEISMIC_NOISE = "SEISMIC_NOISE"
    SEISMIC_MAGNITUDE = "SEISMIC_MAGNITUDE"
    INJECTION_RATE = "INJECTION_RATE"
    DAS_ACOUSTIC_ENERGY = "DAS_ACOUSTIC_ENERGY"
    DTS_TEMPERATURE = "DTS_TEMPERATURE"


SimulationStateLiteral = Literal[
    "EUGLYCEMIC_STABLE",
    "IMPENDING_HYPO_30M",
    "POSTPRANDIAL_SPIKE",
    "DAWN_PHENOMENON",
    "EXERCISE_UPTAKE_DROP",
    "REBOUND_HYPOGLYCEMIA",
    "SENSOR_COMPRESSION_ARTIFACT",
    "SENSOR_WARMUP",
    "NORMAL",
    "INJECTION_INCREASE",
    "INJECTION_DECREASE",
    "INJECTION_SHUTDOWN",
    "PLUME_MIGRATION",
    "CAPROCK_BREACH",
    "GROUNDWATER_ANOMALY",
    "LEAK",
    "DRIFT",
    "FLATLINE",
    "NOISE",
    "DROPOUT",
    "COMMS_OUTAGE",
    "ENVIRONMENTAL_INTERFERENCE",
    "MULTI_ANOMALY",
]


def mmol_to_mgdl(mmol: float) -> float:
    return round(float(mmol) * MMOL_TO_MGDL, 1)


def mgdl_to_mmol(mgdl: float) -> float:
    return round(float(mgdl) / MMOL_TO_MGDL, 2)


class StandardizedObservation(BaseModel):
    sensor_id: str = Field(..., min_length=2)
    node_id: str = Field(..., min_length=2)
    well_id: str = Field(default="HOST-METABOLIC-01", min_length=2)
    zone: str = "INTERSTITIAL"
    timestamp: str
    measurement_type: MeasurementType
    value: float
    unit: str
    uncertainty: float = Field(default=0.0, ge=0.0)
    quality: MeasurementQuality = MeasurementQuality.VALID
    sensor_status: SensorOperationalStatus = SensorOperationalStatus.ONLINE
    source_id: str = "PHYSION-SIM-V2"
    data_origin: DataOrigin = DataOrigin.SIMULATED
    record_source: RecordSource = RecordSource.SIMULATED
    sensor_serial: Optional[str] = None
    tenant_id: str = "DEMO-ORG"
    project_id: str = "DEMO-PRJ-01"
    scenario_tag: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def validate_utc_timestamp(cls, v: str) -> str:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        return dt.isoformat()

    def compute_dedup_hash(self) -> str:
        serial_or_sensor = self.sensor_serial or self.sensor_id
        raw_key = (
            f"{self.tenant_id}|{serial_or_sensor}|{self.measurement_type.value}|"
            f"{self.record_source.value}|{self.timestamp}"
        )
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class MetabolicEventPayload(BaseModel):
    event_uid: str
    timestamp: str
    event_type: Literal[
        "MEAL", "EXERCISE", "SLEEP", "INSULIN_LOG", "SYMPTOM", "FINGERSTICK_BG", "SENSOR_NOTE"
    ]
    duration_minutes: float = 0.0
    carbs_g: Optional[float] = None
    glycemic_index_class: Optional[Literal["LOW_GI", "MEDIUM_GI", "HIGH_GI"]] = None
    protein_g: Optional[float] = None
    fat_g: Optional[float] = None
    insulin_units: Optional[float] = None
    insulin_kind: Optional[str] = None
    insulin_brand: Optional[Literal["NOVORAPID", "TOUJEO", "LEVEMIR"]] = None
    intensity_mets: Optional[float] = None
    capillary_bg_mmol: Optional[float] = None
    notes: Optional[str] = None
    data_origin: DataOrigin = DataOrigin.MANUAL
    tenant_id: str = "DEMO-ORG"
    project_id: str = "DEMO-PRJ-01"

    @field_validator("timestamp")
    @classmethod
    def normalize_ts(cls, v: str) -> str:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        return dt.isoformat()


class MicroseismicEventPayload(BaseModel):
    event_uid: str
    timestamp: str
    array_id: str = "MS-ARRAY-01"
    magnitude_mw: float
    hypocenter_x: float
    hypocenter_y: float
    hypocenter_z: float
    location_uncertainty_m: float = 25.0
    associated_structure: Optional[str] = None
    event_cluster_rate_per_min: float = 0.0
    data_origin: DataOrigin = DataOrigin.SIMULATED
    tenant_id: str = "DEMO-ORG"
    project_id: str = "DEMO-PRJ-01"


class DistributedFiberPayload(BaseModel):
    timestamp: str
    fiber_id: str
    well_id: str
    modality: Literal["DAS", "DTS"]
    unit: str
    spatial_resolution_m: float = 50.0
    depths_m: List[float]
    values: List[float]
    max_anomaly_depth_m: Optional[float] = None
    max_deviation: float = 0.0
    data_origin: DataOrigin = DataOrigin.SIMULATED
    tenant_id: str = "DEMO-ORG"
    project_id: str = "DEMO-PRJ-01"


class TelemetryPayload(BaseModel):
    timestamp: str
    well_id: str = "HOST-METABOLIC-01"
    node_id: str
    sensor_id: Optional[str] = None
    sensor_serial: Optional[str] = None
    sensor_type: str = "CGM_LIBRE2_PLUS"
    zone: str = "INTERSTITIAL"

    wear_day: Optional[int] = Field(default=None, ge=1, le=16)
    elapsed_wear_hours: Optional[float] = Field(default=None, ge=0.0)
    glucose_mmol: Optional[float] = None
    glucose_mgdl: Optional[float] = None
    kalman_glucose_mmol: Optional[float] = None
    rate_of_change_mmol_min: Optional[float] = None
    trend_arrow: Optional[GlucoseTrendArrow] = None

    plasma_bg_est_mmol: Optional[float] = None
    carb_absorption_g_min: Optional[float] = None

    novorapid_iob_u: Optional[float] = None
    toujeo_basal_u_hr: Optional[float] = None
    levemir_basal_u_hr: Optional[float] = None
    active_insulin_u: Optional[float] = None

    heart_rate_bpm: Optional[float] = None
    hrv_rmssd_ms: Optional[float] = None
    activity_mets: Optional[float] = None
    steps_per_min: Optional[float] = None
    active_zone_min: Optional[float] = None
    spo2_pct: Optional[float] = None
    breathing_rate_brpm: Optional[float] = None
    skin_temp_delta_c: Optional[float] = None
    sleep_stage_code: Optional[int] = None
    sleep_debt_score: Optional[float] = None
    skin_temp_c: Optional[float] = None
    hydration_index: Optional[float] = None

    circadian_sin: Optional[float] = None
    circadian_cos: Optional[float] = None
    cortisol_stress_index: Optional[float] = None
    sensor_drift_score: Optional[float] = None
    compression_pressure_index: Optional[float] = None

    pressure_psi: Optional[float] = None
    temperature_c: Optional[float] = None
    seismic_noise_db: Optional[float] = None
    injection_rate_tpd: float = 0.0
    co2_concentration_ppm: Optional[float] = None
    co2_flux_umol_m2_s: Optional[float] = None
    dissolved_co2_mg_l: Optional[float] = None
    aquifer_ph: Optional[float] = None
    conductivity_us_cm: Optional[float] = None
    depth_m: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    is_simulated: Optional[bool] = None
    record_source: RecordSource = RecordSource.SIMULATED
    measurement_uncertainty: float = 0.0
    quality_flag: MeasurementQuality = MeasurementQuality.VALID
    sensor_status: SensorOperationalStatus = SensorOperationalStatus.ONLINE
    data_origin: DataOrigin = DataOrigin.SIMULATED
    source_id: str = "PHYSION-SIM-V2"
    tenant_id: str = "DEMO-ORG"
    project_id: str = "DEMO-PRJ-01"
    simulation_state: SimulationStateLiteral = "NORMAL"

    @field_validator("timestamp")
    @classmethod
    def normalize_iso_utc(cls, v: str) -> str:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        return dt.isoformat()

    @model_validator(mode="after")
    def sync_dual_glucose_units_and_provenance(self) -> "TelemetryPayload":
        if self.glucose_mmol is not None and self.glucose_mgdl is None:
            self.glucose_mgdl = mmol_to_mgdl(self.glucose_mmol)
        elif self.glucose_mgdl is not None and self.glucose_mmol is None:
            self.glucose_mmol = mgdl_to_mmol(self.glucose_mgdl)

        if self.elapsed_wear_hours is not None and self.wear_day is None:
            self.wear_day = min(15, max(1, int(self.elapsed_wear_hours // 24.0) + 1))

        if self.trend_arrow is None and self.rate_of_change_mmol_min is not None:
            self.trend_arrow = GlucoseTrendArrow.from_roc_mmol_min(self.rate_of_change_mmol_min)

        if self.is_simulated is None:
            self.is_simulated = self.data_origin == DataOrigin.SIMULATED

        return self