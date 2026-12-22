# app/simulator/sensor_profiles.py
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional


@dataclass(frozen=True)
class InstrumentProfile:
    sensor_id: str
    node_id: str
    well_id: str
    sensor_technology: str
    zone: str
    primary_measurement: str
    unit: str
    x: float
    y: float
    z: float
    range_min: float
    range_max: float
    expected_min: float
    expected_max: float
    accuracy: float
    precision: float
    resolution: float
    detection_threshold: float
    sampling_frequency_hz: float = 1.0
    ema_alpha: float = 0.65
    power_source: str = "WIRED_24VDC"
    initial_battery_pct: Optional[float] = None


def build_default_instrument_catalog() -> List[InstrumentProfile]:
    """
    Builds the canonical multi-technology CCS monitoring instrument network:
      - 5 Deep Reservoir Quartz P/T + Borehole Acoustic nodes (2100m)
      - 5 Primary Caprock Piezoresistive P/T seal-integrity gauges (1800m)
      - 2 Shallow Groundwater Geochemical Sondes: Dissolved CO2, pH, EC (450m)
      - 3 Surface / Vadose Soil-Gas NDIR CO2 & Flux stations (0m)
    """
    deep_coords = [
        ("INJ-01", 0.0, 0.0),
        ("OW-01", 0.0, 500.0),
        ("OW-02", -500.0, 0.0),
        ("OW-03", 500.0, 0.0),
        ("OW-04", 0.0, -500.0),
    ]

    profiles: List[InstrumentProfile] = []

    # A. Deep Reservoir Quartz P/T + Geophone Nodes (2100m)
    for well_id, x, y in deep_coords:
        is_inj = well_id == "INJ-01"
        exp_min = 1830.0 if not is_inj else 1950.0
        exp_max = 1980.0 if not is_inj else 2450.0
        profiles.append(
            InstrumentProfile(
                sensor_id=f"SNS-{well_id}-RES-PT",
                node_id=f"{well_id}-RES-NODE",
                well_id=well_id,
                sensor_technology="DOWNHOLE_QUARTZ_PT_GEOPHONE",
                zone="RESERVOIR",
                primary_measurement="PRESSURE",
                unit="psi",
                x=x,
                y=y,
                z=2100.0,
                range_min=0.0,
                range_max=5000.0,
                expected_min=exp_min,
                expected_max=exp_max,
                accuracy=0.25,
                precision=0.08,
                resolution=0.05,
                detection_threshold=2.0,
                sampling_frequency_hz=1.0,
                ema_alpha=0.65,
                power_source="WIRED_ARMORED_TEC",
            )
        )

    # B. Overlying Primary Caprock Piezoresistive P/T Gauges (1800m)
    for well_id, x, y in deep_coords:
        profiles.append(
            InstrumentProfile(
                sensor_id=f"SNS-{well_id}-CAP-PT",
                node_id=f"{well_id}-CAP-NODE",
                well_id=well_id,
                sensor_technology="CAPROCK_PIEZORESISTIVE_PT",
                zone="CAPROCK",
                primary_measurement="PRESSURE",
                unit="psi",
                x=x,
                y=y,
                z=1800.0,
                range_min=0.0,
                range_max=4000.0,
                expected_min=1565.0,
                expected_max=1605.0,
                accuracy=0.50,
                precision=0.15,
                resolution=0.02,
                detection_threshold=2.5,
                sampling_frequency_hz=1.0,
                ema_alpha=0.55,
                power_source="WIRED_ARMORED_TEC",
            )
        )

    # C. Shallow Protected Groundwater Aquifer Geochemical Sondes (450m)
    gw_specs = [
        ("GW-01", "GW-01-AQF-NODE", 580.0, 60.0),
        ("GW-02", "GW-02-AQF-NODE", -350.0, 300.0),
    ]
    for well_id, node_id, x, y in gw_specs:
        profiles.append(
            InstrumentProfile(
                sensor_id=f"SNS-{well_id}-GEOCHEM",
                node_id=node_id,
                well_id=well_id,
                sensor_technology="GROUNDWATER_GEOCHEM_SONDE",
                zone="AQUIFER",
                primary_measurement="DISSOLVED_CO2",
                unit="mg/L",
                x=x,
                y=y,
                z=450.0,
                range_min=0.0,
                range_max=1500.0,
                expected_min=12.0,
                expected_max=28.0,
                accuracy=0.8,
                precision=0.35,
                resolution=0.02,
                detection_threshold=6.0,
                sampling_frequency_hz=1.0,
                ema_alpha=0.35,
                power_source="SOLAR_BATTERY",
                initial_battery_pct=96.0,
            )
        )

    # D. Surface & Soil-Gas NDIR CO2 / Flux Chambers (0m)
    surf_specs = [
        ("SURF-01", "SURF-01-CO2-NODE", "SURFACE_CO2_NDIR_FLUX", 635.0, 20.0),
        ("SURF-02", "SURF-02-CO2-NODE", "SURFACE_CO2_NDIR_FLUX", 30.0, -25.0),
        ("SURF-03", "SURF-03-CO2-NODE", "SURFACE_CO2_NDIR", -850.0, -600.0),
    ]
    for well_id, node_id, tech, x, y in surf_specs:
        profiles.append(
            InstrumentProfile(
                sensor_id=f"SNS-{well_id}-NDIR",
                node_id=node_id,
                well_id=well_id,
                sensor_technology=tech,
                zone="SURFACE",
                primary_measurement="CO2_CONCENTRATION",
                unit="ppm",
                x=x,
                y=y,
                z=0.0,
                range_min=0.0,
                range_max=5000.0,
                expected_min=405.0,
                expected_max=465.0,
                accuracy=30.0,
                precision=3.5,
                resolution=0.2,
                detection_threshold=55.0,
                sampling_frequency_hz=1.0,
                ema_alpha=0.30,
                power_source="SOLAR_BATTERY",
                initial_battery_pct=94.0,
            )
        )

    return profiles


def get_profile_map() -> Dict[str, InstrumentProfile]:
    return {p.node_id: p for p in build_default_instrument_catalog()}


def seed_sensor_profiles_to_db(db_session, tenant_id: str = "DEMO-ORG", project_id: str = "DEMO-PRJ-01"):
    """Idempotently synchronizes parent tenant/project/wells and the 15-instrument catalog into SQLite."""
    from app.models.orm import Organization, Project, SensorProfileRecord, Well

    now = datetime.now(timezone.utc)
    cal_due = now + timedelta(days=180)

    # 1. Ensure parent Organization and Project exist for FK integrity
    if not db_session.query(Organization).filter_by(id=tenant_id).first():
        db_session.add(Organization(id=tenant_id, name="Global Carbon Management Inc.", tier="ENTERPRISE"))
        db_session.flush()

    if not db_session.query(Project).filter_by(id=project_id).first():
        db_session.add(
            Project(
                id=project_id,
                org_id=tenant_id,
                name="Mango Hill Geological Storage Facility",
                region="Queensland, Australia",
            )
        )
        db_session.flush()

    # 2. Insert and flush all parent Well rows first
    catalog = build_default_instrument_catalog()
    existing_wells = {w.id for w in db_session.query(Well).all()}

    for p in catalog:
        if p.well_id not in existing_wells:
            w_type = (
                "INJECTION" if p.well_id.startswith("INJ")
                else "GROUNDWATER" if p.well_id.startswith("GW")
                else "SURFACE_STATION" if p.well_id.startswith("SURF")
                else "MONITORING"
            )
            db_session.add(
                Well(
                    id=p.well_id,
                    project_id=project_id,
                    well_type=w_type,
                    x=p.x,
                    y=p.y,
                    surface_elevation_m=0.0,
                )
            )
            existing_wells.add(p.well_id)

    db_session.flush()

    # 3. Insert child SensorProfileRecord rows now that parent wells exist
    for p in catalog:
        existing = (
            db_session.query(SensorProfileRecord)
            .filter(SensorProfileRecord.sensor_id == p.sensor_id)
            .first()
        )
        if not existing:
            db_session.add(
                SensorProfileRecord(
                    sensor_id=p.sensor_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    well_id=p.well_id,
                    node_id=p.node_id,
                    sensor_technology=p.sensor_technology,
                    zone=p.zone,
                    primary_measurement=p.primary_measurement,
                    unit=p.unit,
                    x=p.x,
                    y=p.y,
                    z=p.z,
                    range_min=p.range_min,
                    range_max=p.range_max,
                    expected_min=p.expected_min,
                    expected_max=p.expected_max,
                    accuracy=p.accuracy,
                    precision=p.precision,
                    resolution=p.resolution,
                    detection_threshold=p.detection_threshold,
                    sampling_frequency_hz=p.sampling_frequency_hz,
                    calibration_date=now - timedelta(days=30),
                    calibration_due_date=cal_due,
                    calibration_status="VALID",
                    communication_status="ONLINE",
                    power_source=p.power_source,
                    battery_pct=p.initial_battery_pct,
                    health_status="GOOD",
                )
            )

    db_session.commit()
