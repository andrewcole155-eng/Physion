# app/models/orm.py
"""
Physion Relational ORM Schema (SQLite & PostgreSQL compatible).
8-Node Grounded Physiological + 3-Insulin PK + Fitbit Versa Wearable Schema.
NON-CLINICAL PERSONAL TELEMETRY & EDA RESEARCH ONLY.
"""
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from app.database.sqlite import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Organization(Base):
    __tablename__ = "organizations"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    tier = Column(String, default="RESEARCH_PERSONAL")

    projects = relationship("Project", back_populates="organization")


class Project(Base):
    __tablename__ = "projects"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=False, index=True)
    name = Column(String, nullable=False)
    region = Column(String, default="QLD-AU")

    organization = relationship("Organization", back_populates="projects")
    wells = relationship("Well", back_populates="project")


class Well(Base):
    __tablename__ = "wells"

    id = Column(String, primary_key=True, index=True)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False, index=True)
    well_type = Column(String, nullable=False)
    x = Column(Float, default=0.0)
    y = Column(Float, default=0.0)
    surface_elevation_m = Column(Float, default=0.0)

    project = relationship("Project", back_populates="wells")


class SensorSessionRecord(Base):
    __tablename__ = "sensor_sessions"
    __table_args__ = (Index("ix_sensor_sessions_tenant_status", "tenant_id", "status"),)

    sensor_serial = Column(String, primary_key=True, index=True)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)
    sensor_id = Column(String, default="SNS-LIBRE2PLUS-01", nullable=False, index=True)
    node_id = Column(String, default="NODE-01", nullable=False, index=True)

    sensor_model = Column(String, default="FREESTYLE_LIBRE_2_PLUS", nullable=False)
    anatomical_site = Column(String, default="UPPER_ARM")
    max_wear_days = Column(Integer, default=15, nullable=False)
    warmup_minutes = Column(Integer, default=60, nullable=False)

    activated_at = Column(DateTime, nullable=False, default=utc_now)
    warmup_ends_at = Column(DateTime, nullable=True)
    expires_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    last_stream_ts = Column(DateTime, nullable=True)
    last_backfill_ts = Column(DateTime, nullable=True)

    status = Column(String, default="ACTIVE", index=True)
    firmware_version = Column(String, nullable=True)
    notes = Column(Text, nullable=True)


class SensorProfileRecord(Base):
    __tablename__ = "sensor_profiles"

    sensor_id = Column(String, primary_key=True, index=True)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)
    well_id = Column(String, ForeignKey("wells.id"), nullable=False, index=True)
    node_id = Column(String, nullable=False, index=True)

    sensor_technology = Column(String, nullable=False)
    zone = Column(String, nullable=False)
    primary_measurement = Column(String, nullable=False)
    unit = Column(String, nullable=False)

    x = Column(Float, nullable=False, default=0.0)
    y = Column(Float, nullable=False, default=0.0)
    z = Column(Float, nullable=False, default=0.0)

    range_min = Column(Float, nullable=False)
    range_max = Column(Float, nullable=False)
    expected_min = Column(Float, nullable=False)
    expected_max = Column(Float, nullable=False)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    resolution = Column(Float, nullable=False)
    detection_threshold = Column(Float, nullable=False)
    sampling_frequency_hz = Column(Float, default=1.0 / 60.0)

    calibration_date = Column(DateTime, default=utc_now)
    calibration_due_date = Column(DateTime, nullable=True)
    calibration_status = Column(String, default="FACTORY_CALIBRATED")
    communication_status = Column(String, default="ONLINE")
    power_source = Column(String, default="SILVER_OXIDE_COIN_CELL")
    battery_pct = Column(Float, nullable=True)
    health_status = Column(String, default="GOOD")
    maintenance_notes = Column(Text, default="Factory-calibrated biosensor / PK compartment.")
    is_active = Column(Boolean, default=True)


class ObservationRecord(Base):
    """Permanent immutable historical archive of every raw 1m stream & 15m backfill reading."""
    __tablename__ = "raw_observations"
    __table_args__ = (
        UniqueConstraint("dedup_hash", name="uq_raw_observations_dedup_hash"),
        Index("ix_obs_tenant_node_type_ts", "tenant_id", "node_id", "measurement_type", "timestamp"),
        Index("ix_obs_tenant_origin_ts", "tenant_id", "data_origin", "timestamp"),
    )

    id = Column(Integer, primary_key=True, index=True)
    dedup_hash = Column(String(64), nullable=False)

    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", nullable=False)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", nullable=False)

    sensor_id = Column(String, nullable=False, index=True)
    node_id = Column(String, nullable=False, index=True)
    well_id = Column(String, nullable=False, index=True)
    zone = Column(String, default="INTERSTITIAL", index=True)

    timestamp = Column(DateTime, nullable=False, index=True)
    ingested_at = Column(DateTime, default=utc_now, nullable=False)

    measurement_type = Column(String, nullable=False, index=True)
    raw_value = Column(Float, nullable=False)
    raw_unit = Column(String, nullable=False)
    normalized_value = Column(Float, nullable=False)
    normalized_unit = Column(String, nullable=False)
    uncertainty = Column(Float, default=0.0)

    quality_flag = Column(String, default="VALID")
    sensor_status = Column(String, default="ONLINE")
    source_id = Column(String, nullable=False)
    data_origin = Column(String, nullable=False, default="SIMULATED")
    record_source = Column(String, nullable=False, default="SIMULATED")
    scenario_tag = Column(String, nullable=True)


class TelemetryRecord(Base):
    """Permanent queryable multi-day / multi-year time-series table for all 8 Physion nodes."""
    __tablename__ = "telemetry_records"
    __table_args__ = (
        Index("ix_telemetry_tenant_node_ts", "tenant_id", "node_id", "timestamp"),
        Index("ix_telemetry_node_ts", "node_id", "timestamp"),
        Index("ix_telemetry_serial_src_ts", "sensor_serial", "record_source", "timestamp"),
    )

    id = Column(Integer, primary_key=True, index=True)

    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)

    timestamp = Column(DateTime, index=True, nullable=False)
    well_id = Column(String, index=True, nullable=False, default="HOST-METABOLIC-01")
    node_id = Column(String, index=True, nullable=False)
    sensor_id = Column(String, index=True, nullable=True)
    sensor_serial = Column(String, index=True, nullable=True)
    sensor_type = Column(String, nullable=False, default="CGM_LIBRE2_PLUS")
    zone = Column(String, default="INTERSTITIAL", index=True)

    # NODE-01: FreeStyle Libre 2 Plus Interstitial CGM
    wear_day = Column(Integer, nullable=True)
    elapsed_wear_hours = Column(Float, nullable=True)
    glucose_mmol = Column(Float, nullable=True)
    glucose_mgdl = Column(Float, nullable=True)
    kalman_glucose_mmol = Column(Float, nullable=True)
    rate_of_change_mmol_min = Column(Float, nullable=True)
    trend_arrow = Column(String, nullable=True)

    # NODE-02 & NODE-03: Deconvolved Plasma BG & Hovorka Gut Carb Appearance
    plasma_bg_est_mmol = Column(Float, nullable=True)
    carb_absorption_g_min = Column(Float, nullable=True)

    # NODE-04, NODE-05, NODE-06: Specific 3-Insulin Pharmacokinetic Compartments
    novorapid_iob_u = Column(Float, nullable=True)
    toujeo_basal_u_hr = Column(Float, nullable=True)
    levemir_basal_u_hr = Column(Float, nullable=True)
    active_insulin_u = Column(Float, nullable=True)

    # NODE-07: Fitbit Versa Smartwatch Multimodal Stream
    heart_rate_bpm = Column(Float, nullable=True)
    hrv_rmssd_ms = Column(Float, nullable=True)
    activity_mets = Column(Float, nullable=True)
    steps_per_min = Column(Float, nullable=True)
    active_zone_min = Column(Float, nullable=True)
    spo2_pct = Column(Float, nullable=True)
    breathing_rate_brpm = Column(Float, nullable=True)
    skin_temp_delta_c = Column(Float, nullable=True)
    sleep_stage_code = Column(Integer, nullable=True)
    sleep_debt_score = Column(Float, nullable=True)
    skin_temp_c = Column(Float, nullable=True)
    hydration_index = Column(Float, nullable=True)

    # NODE-08: Circadian AEST Clock & Libre 2 Plus Mechanical/Wear State
    circadian_sin = Column(Float, nullable=True)
    circadian_cos = Column(Float, nullable=True)
    cortisol_stress_index = Column(Float, nullable=True)
    sensor_drift_score = Column(Float, nullable=True)
    compression_pressure_index = Column(Float, nullable=True)

    # Provenance & Quality
    is_simulated = Column(Boolean, default=True, nullable=False, index=True)
    record_source = Column(String, default="SIMULATED", index=True)
    measurement_uncertainty = Column(Float, default=0.0)
    quality_flag = Column(String, default="VALID")
    sensor_status = Column(String, default="ONLINE")
    data_origin = Column(String, default="SIMULATED", index=True)
    source_id = Column(String, default="PHYSION-SIM-V2")
    simulation_state = Column(String, default="NORMAL")

    # Legacy bridge columns retained for existing unit/integration tests
    pressure_psi = Column(Float, nullable=True)
    temperature_c = Column(Float, nullable=True)
    seismic_noise_db = Column(Float, nullable=True)
    injection_rate_tpd = Column(Float, default=0.0)
    co2_concentration_ppm = Column(Float, nullable=True)
    co2_flux_umol_m2_s = Column(Float, nullable=True)
    dissolved_co2_mg_l = Column(Float, nullable=True)
    aquifer_ph = Column(Float, nullable=True)
    conductivity_us_cm = Column(Float, nullable=True)
    depth_m = Column(Float, default=0.0)
    x = Column(Float, default=0.0)
    y = Column(Float, default=0.0)
    z = Column(Float, default=0.0)


class MetabolicEventRecord(Base):
    __tablename__ = "metabolic_events"
    __table_args__ = (
        Index("ix_metabolic_events_tenant_type_ts", "tenant_id", "event_type", "timestamp"),
    )

    id = Column(Integer, primary_key=True, index=True)
    event_uid = Column(String, unique=True, index=True, nullable=False)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)

    timestamp = Column(DateTime, nullable=False, index=True)
    event_type = Column(String, nullable=False, index=True)
    duration_minutes = Column(Float, default=0.0)

    carbs_g = Column(Float, nullable=True)
    glycemic_index_class = Column(String, nullable=True)
    protein_g = Column(Float, nullable=True)
    fat_g = Column(Float, nullable=True)
    insulin_units = Column(Float, nullable=True)
    insulin_kind = Column(String, nullable=True)
    insulin_brand = Column(String, nullable=True, index=True)
    intensity_mets = Column(Float, nullable=True)
    capillary_bg_mmol = Column(Float, nullable=True)

    notes = Column(Text, nullable=True)
    metadata_json = Column(JSON, default=dict)
    data_origin = Column(String, default="MANUAL")
    created_at = Column(DateTime, default=utc_now)


class MicroseismicEventRecord(Base):
    __tablename__ = "microseismic_events"
    __table_args__ = (Index("ix_seismic_tenant_ts", "tenant_id", "timestamp"),)

    id = Column(Integer, primary_key=True, index=True)
    event_uid = Column(String, unique=True, index=True, nullable=False)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    array_id = Column(String, default="MS-ARRAY-01")
    magnitude_mw = Column(Float, nullable=False)
    hypocenter_x = Column(Float, nullable=False)
    hypocenter_y = Column(Float, nullable=False)
    hypocenter_z = Column(Float, nullable=False)
    location_uncertainty_m = Column(Float, default=25.0)
    associated_structure = Column(String, nullable=True)
    event_cluster_rate_per_min = Column(Float, default=0.0)
    data_origin = Column(String, default="SIMULATED")


class DistributedFiberRecord(Base):
    __tablename__ = "distributed_fiber_frames"
    __table_args__ = (Index("ix_fiber_tenant_well_mod_ts", "tenant_id", "well_id", "modality", "timestamp"),)

    id = Column(Integer, primary_key=True, index=True)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    fiber_id = Column(String, nullable=False, index=True)
    well_id = Column(String, nullable=False, index=True)
    modality = Column(String, nullable=False)
    unit = Column(String, nullable=False)
    spatial_resolution_m = Column(Float, default=50.0)
    depths_m_json = Column(JSON, nullable=False)
    values_json = Column(JSON, nullable=False)
    max_anomaly_depth_m = Column(Float, nullable=True)
    max_deviation = Column(Float, nullable=True, default=0.0)
    data_origin = Column(String, default="SIMULATED")


class ScenarioRunRecord(Base):
    __tablename__ = "scenario_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, unique=True, index=True, nullable=False)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)
    random_seed = Column(Integer, nullable=False)
    speed_multiplier = Column(Float, default=1.0)
    sim_start_time = Column(DateTime, nullable=False)
    sim_current_time = Column(DateTime, nullable=False)
    active_scenarios_json = Column(JSON, default=list)
    parameters_json = Column(JSON, default=dict)
    status = Column(String, default="RUNNING")
    created_at = Column(DateTime, default=utc_now)


class InvestigationRecord(Base):
    __tablename__ = "investigation_records"
    __table_args__ = (Index("ix_inv_tenant_status_created", "tenant_id", "status", "created_at"),)

    id = Column(Integer, primary_key=True, index=True)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    project_id = Column(String, ForeignKey("projects.id"), default="DEMO-PRJ-01", index=True)

    event_id = Column(String, unique=True, index=True, nullable=False)
    status = Column(String, default="DETECTED", index=True)
    workflow_step = Column(Integer, default=1)
    severity = Column(String, default="GUARDED")
    primary_node = Column(String, index=True)
    risk_score = Column(Float, default=0.0)
    confidence = Column(Float, default=0.0)
    sensor_health_status = Column(String, default="GOOD")
    classification = Column(String, default="EUGLYCEMIC_STABLE")
    data_origin = Column(String, default="SIMULATED")

    assigned_operator = Column(String, nullable=True)
    root_cause_findings = Column(Text, nullable=True)
    corrective_actions = Column(Text, nullable=True)
    resolution_summary = Column(Text, nullable=True)

    analysis_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)
    closed_at = Column(DateTime, nullable=True)


class InvestigationAuditLog(Base):
    __tablename__ = "investigation_audit_logs"
    __table_args__ = (Index("ix_audit_event_ts", "event_id", "timestamp"),)

    id = Column(Integer, primary_key=True, index=True)
    tenant_id = Column(String, ForeignKey("organizations.id"), default="DEMO-ORG", index=True)
    event_id = Column(String, ForeignKey("investigation_records.event_id"), nullable=False, index=True)
    timestamp = Column(DateTime, default=utc_now, nullable=False)
    actor = Column(String, nullable=False, default="SYSTEM_AUTONOMOUS")
    action_type = Column(String, nullable=False)
    workflow_step = Column(Integer, default=1)
    previous_status = Column(String, nullable=True)
    new_status = Column(String, nullable=True)
    notes = Column(Text, nullable=False)
    evidence_snapshot_json = Column(JSON, default=dict)