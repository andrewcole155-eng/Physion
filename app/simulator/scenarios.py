# app/simulator/scenarios.py
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class ScenarioType(str, Enum):
    NORMAL_INJECTION = "NORMAL_INJECTION"
    INJECTION_INCREASE = "INJECTION_INCREASE"
    INJECTION_DECREASE = "INJECTION_DECREASE"
    INJECTION_SHUTDOWN = "INJECTION_SHUTDOWN"
    CO2_PLUME_MIGRATION = "CO2_PLUME_MIGRATION"
    CAPROCK_BREACH = "CAPROCK_BREACH"
    FAULT_LEAKAGE = "FAULT_LEAKAGE"
    GROUNDWATER_ANOMALY = "GROUNDWATER_ANOMALY"
    SENSOR_DRIFT = "SENSOR_DRIFT"
    SENSOR_FAILURE = "SENSOR_FAILURE"          # Supports FLATLINE or NOISE sub-modes
    COMMUNICATION_OUTAGE = "COMMUNICATION_OUTAGE"
    ENVIRONMENTAL_INTERFERENCE = "ENVIRONMENTAL_INTERFERENCE"
    MULTIPLE_ANOMALIES = "MULTIPLE_ANOMALIES"


@dataclass
class ActiveScenario:
    scenario_type: ScenarioType
    severity: float = 1.0                      # 0.1 (subtle) to 2.0 (severe)
    target_node_id: Optional[str] = None       # e.g., "OW-03-RES-NODE", "SURF-01-CO2-NODE"
    fault_mode: str = "FLATLINE"               # FLATLINE, NOISE, OUT_OF_RANGE
    started_at_sim_s: float = 0.0
    duration_s: Optional[float] = None         # None = stays active until cleared
    metadata: Dict[str, str] = field(default_factory=dict)


SCENARIO_CATALOG: List[dict] = [
    {
        "id": ScenarioType.NORMAL_INJECTION.value,
        "name": "Normal Injection Baseline",
        "category": "Operational",
        "description": "Steady 1,250 tpd supercritical CO2 injection with normal triplex pump harmonics, diurnal surface CO2 cycles, and healthy instrument noise.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.INJECTION_INCREASE.value,
        "name": "Injection Rate Step-Up",
        "category": "Operational",
        "description": "Increases injection rate up to +60% (2,000 tpd), driving radial Theis pressure diffusion outward from INJ-01 across observation wells.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.INJECTION_DECREASE.value,
        "name": "Injection Rate Curtailment",
        "category": "Operational",
        "description": "Reduces injection rate to ~550 tpd, producing smooth logarithmic reservoir pressure relaxation.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.INJECTION_SHUTDOWN.value,
        "name": "Emergency / Planned Injection Shut-In",
        "category": "Operational",
        "description": "Halts CO2 injection (0 tpd), allowing full transient pressure falloff test (PFO) recovery toward hydrostatic equilibrium.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.CO2_PLUME_MIGRATION.value,
        "name": "Lateral CO2 Plume Migration",
        "category": "Subsurface Integrity",
        "description": "Preferential high-permeability eastward CO2 plume advance toward OW-03 without caprock breach—gradual pressure front and subtle thermal shift.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.FAULT_LEAKAGE.value,
        "name": "Fault F-01 Reactivation & Migration",
        "category": "Subsurface Integrity",
        "description": "Pore pressure triggers slip along Eastern Boundary Fault F-01: reservoir pressure drawdown, Joule-Thomson cooling, microseismic swarm, followed by delayed caprock, aquifer, and surface CO2 anomalies.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.CAPROCK_BREACH.value,
        "name": "Potential Caprock Seal Breach",
        "category": "Subsurface Integrity",
        "description": "Vertical CO2 migration across primary shale caprock (1800m): overpressurization and warm thermal anomaly at OW-03-CAP-NODE & DTS fiber.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.GROUNDWATER_ANOMALY.value,
        "name": "Shallow Groundwater Geochemical Excursion",
        "category": "Environmental / USDW",
        "description": "Dissolved CO2 intrusion in 450m protected aquifer at GW-01: rising dissolved CO2 (mg/L), carbonic-acid pH depression, and elevated electrical conductivity.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.SENSOR_DRIFT.value,
        "name": "Instrument Calibration Drift",
        "category": "Instrumentation Fault",
        "description": "Gradual monotonic transducer zero-point drift on target sensor with normal local noise—tests distinction between calibration drift and corroborated reservoir events.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.SENSOR_FAILURE.value,
        "name": "Sensor Hardware Failure (Stuck / EMI Noise)",
        "category": "Instrumentation Fault",
        "description": "Simulates ADC register freeze (FLATLINE) or loose-shielding erratic noise (NOISE) on target sensor without affecting physical reservoir conditions.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.COMMUNICATION_OUTAGE.value,
        "name": "Telemetry Communication Outage",
        "category": "Instrumentation Fault",
        "description": "Interrupts packet transmission from target well/station (RTU/MQTT dropout) and resumes cleanly when cleared.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.ENVIRONMENTAL_INTERFERENCE.value,
        "name": "Surface Weather / Biological CO2 Interference",
        "category": "Environmental / Surface",
        "description": "Barometric pumping / soil respiration spike elevates surface NDIR CO2 stations while deep reservoir, caprock, and aquifer sensors remain completely stable.",
        "default_severity": 1.0,
    },
    {
        "id": ScenarioType.MULTIPLE_ANOMALIES.value,
        "name": "Compound Event (Injection Ramp + Caprock Breach + Sensor Drift)",
        "category": "Compound Stress Test",
        "description": "Simultaneously combines an injection rate step-up, localized caprock breach at OW-03, and calibration drift on OW-02.",
        "default_severity": 1.0,
    },
]