# app/simulator/metabolic_profiles.py
"""
Canonical 8-Node Grounded Physiological, 3-Insulin PK & Fitbit Versa Instrument Catalog.
"""
from dataclasses import dataclass
from typing import List, Optional

from sqlalchemy.orm import Session

from app.models.orm import Organization, Project, SensorProfileRecord, Well


@dataclass(frozen=True)
class PhysiologicalNodeProfile:
    node_id: str
    compartment_code: str
    sensor_id: str
    well_id: str
    sensor_technology: str
    zone: str
    primary_measurement: str
    unit: str
    range_min: float
    range_max: float
    expected_min: float
    expected_max: float
    accuracy: float
    precision: float
    resolution: float
    detection_threshold: float
    sampling_frequency_hz: float = 1.0 / 60.0
    power_source: str = "DIGITAL_TWIN_PK"
    initial_battery_pct: Optional[float] = None


def build_physion_8_node_catalog() -> List[PhysiologicalNodeProfile]:
    host = "HOST-METABOLIC-01"
    return [
        PhysiologicalNodeProfile(
            node_id="NODE-01",
            compartment_code="CGM_ISF",
            sensor_id="SNS-LIBRE2PLUS-01",
            well_id=host,
            sensor_technology="ABBOTT_LIBRE2_PLUS_ISF_BLE",
            zone="INTERSTITIAL",
            primary_measurement="GLUCOSE_ISF",
            unit="mmol/L",
            range_min=2.2,
            range_max=27.8,
            expected_min=3.9,
            expected_max=10.0,
            accuracy=0.45,
            precision=0.12,
            resolution=0.055,
            detection_threshold=0.30,
            power_source="SILVER_OXIDE_15D_COIN",
            initial_battery_pct=100.0,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-02",
            compartment_code="PLASMA_BG_DECONV",
            sensor_id="SNS-PHYS-PLASMA-02",
            well_id=host,
            sensor_technology="FICK_DIFFUSION_DECONVOLUTION",
            zone="VASCULAR",
            primary_measurement="GLUCOSE_PLASMA_EST",
            unit="mmol/L",
            range_min=1.8,
            range_max=33.0,
            expected_min=3.9,
            expected_max=9.5,
            accuracy=0.35,
            precision=0.10,
            resolution=0.01,
            detection_threshold=0.25,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-03",
            compartment_code="CARB_GUT_APPEARANCE",
            sensor_id="SNS-LOG-CARBS-03",
            well_id=host,
            sensor_technology="HOVORKA_2COMP_MEAL_LOG",
            zone="GASTROINTESTINAL",
            primary_measurement="CARB_ABSORPTION",
            unit="g/min",
            range_min=0.0,
            range_max=3.5,
            expected_min=0.0,
            expected_max=1.2,
            accuracy=0.08,
            precision=0.03,
            resolution=0.005,
            detection_threshold=0.12,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-04",
            compartment_code="NOVORAPID_BOLUS_IOB",
            sensor_id="SNS-PK-NOVORAPID-04",
            well_id=host,
            sensor_technology="ASPART_RAPID_BIEXP_PK",
            zone="ENDOCRINE_RAPID",
            primary_measurement="NOVORAPID_IOB",
            unit="U",
            range_min=0.0,
            range_max=30.0,
            expected_min=0.0,
            expected_max=8.0,
            accuracy=0.05,
            precision=0.02,
            resolution=0.01,
            detection_threshold=0.15,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-05",
            compartment_code="TOUJEO_BASAL_ACTIVE",
            sensor_id="SNS-PK-TOUJEO-05",
            well_id=host,
            sensor_technology="GLARGINE_U300_36H_DEPOT_PK",
            zone="ENDOCRINE_BASAL",
            primary_measurement="TOUJEO_BASAL_RATE",
            unit="U/hr",
            range_min=0.0,
            range_max=2.0,
            expected_min=0.45,
            expected_max=0.70,
            accuracy=0.03,
            precision=0.01,
            resolution=0.005,
            detection_threshold=0.10,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-06",
            compartment_code="LEVEMIR_BASAL_ACTIVE",
            sensor_id="SNS-PK-LEVEMIR-06",
            well_id=host,
            sensor_technology="DETEMIR_ALBUMIN_EVENING_PK",
            zone="ENDOCRINE_BASAL",
            primary_measurement="LEVEMIR_BASAL_RATE",
            unit="U/hr",
            range_min=0.0,
            range_max=1.0,
            expected_min=0.0,
            expected_max=0.35,
            accuracy=0.02,
            precision=0.01,
            resolution=0.005,
            detection_threshold=0.05,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-07",
            compartment_code="FITBIT_VERSA_WEARABLE",
            sensor_id="SNS-FITBIT-VERSA-07",
            well_id=host,
            sensor_technology="FITBIT_VERSA_PPG_ACCEL_SPO2_TEMP",
            zone="WEARABLE_AUTONOMIC",
            primary_measurement="HEART_RATE",
            unit="bpm",
            range_min=35.0,
            range_max=215.0,
            expected_min=50.0,
            expected_max=105.0,
            accuracy=1.5,
            precision=0.8,
            resolution=1.0,
            detection_threshold=10.0,
            power_source="LIPO_RECHARGEABLE_6D",
            initial_battery_pct=92.0,
        ),
        PhysiologicalNodeProfile(
            node_id="NODE-08",
            compartment_code="CIRCADIAN_SENSOR_STATE",
            sensor_id="SNS-CLOCK-BIOSENSOR-08",
            well_id=host,
            sensor_technology="AEST_CIRCADIAN_AND_FILAMENT_KINEMATICS",
            zone="BIOSENSOR_DIAGNOSTIC",
            primary_measurement="CORTISOL_INDEX",
            unit="index",
            range_min=0.0,
            range_max=1.0,
            expected_min=0.05,
            expected_max=0.70,
            accuracy=0.02,
            precision=0.01,
            resolution=0.005,
            detection_threshold=0.25,
        ),
    ]


# Backward-compatible alias
build_physion_10_node_catalog = build_physion_8_node_catalog


def seed_physion_profiles_to_db(
    db: Session, tenant_id: str = "DEMO-ORG", project_id: str = "DEMO-PRJ-01"
) -> int:
    if not db.query(Organization).filter_by(id=tenant_id).first():
        db.add(Organization(id=tenant_id, name="Physion Personal Lab", tier="RESEARCH_PERSONAL"))
    if not db.query(Project).filter_by(id=project_id).first():
        db.add(Project(id=project_id, org_id=tenant_id, name="Metabolic Digital Twin", region="QLD-AU"))
    if not db.query(Well).filter_by(id="HOST-METABOLIC-01").first():
        db.add(Well(id="HOST-METABOLIC-01", project_id=project_id, well_type="INTERSTITIAL_CGM"))
    db.flush()

    inserted = 0
    for idx, prof in enumerate(build_physion_8_node_catalog()):
        rec = db.query(SensorProfileRecord).filter_by(sensor_id=prof.sensor_id).first()
        if not rec:
            db.add(
                SensorProfileRecord(
                    sensor_id=prof.sensor_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    well_id=prof.well_id,
                    node_id=prof.node_id,
                    sensor_technology=prof.sensor_technology,
                    zone=prof.zone,
                    primary_measurement=prof.primary_measurement,
                    unit=prof.unit,
                    x=float(idx),
                    y=0.0,
                    z=0.0,
                    range_min=prof.range_min,
                    range_max=prof.range_max,
                    expected_min=prof.expected_min,
                    expected_max=prof.expected_max,
                    accuracy=prof.accuracy,
                    precision=prof.precision,
                    resolution=prof.resolution,
                    detection_threshold=prof.detection_threshold,
                    sampling_frequency_hz=prof.sampling_frequency_hz,
                    power_source=prof.power_source,
                    battery_pct=prof.initial_battery_pct,
                )
            )
            inserted += 1
    db.commit()
    return inserted