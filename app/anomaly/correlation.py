# app/anomaly/correlation.py
from datetime import datetime, timezone
from typing import Dict, List, Optional
import pandas as pd
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.models.orm import SensorProfileRecord, TelemetryRecord
from app.sensor_quality.engine import SensorQualityEngine
from app.sensor_quality.models import NodeQualityAssessment


class MultiSensorCorrelationEngine:
    """
    Deterministic cross-sensor spatial, temporal, and multi-phenomenon correlation engine.
    Explicitly distinguishes:
      1. SENSOR_FAILURE (instrument malfunction / calibration drift)
      2. ENVIRONMENTAL_ANOMALY (surface weather/respiration interference or uncorroborated single-channel shift)
      3. RESERVOIR_INTEGRITY_RISK (multi-phenomenon or multi-zone corroborated subsurface event)
    """

    def __init__(self, db: Session, tenant_id: str = "DEMO-ORG"):
        self.db = db
        self.tenant_id = tenant_id
        self.sq_engine = SensorQualityEngine()

    def evaluate_network_quality_and_correlation(
        self, anomalies: List[dict], reference_time: Optional[datetime] = None
    ) -> dict:
        profiles: Dict[str, SensorProfileRecord] = {
            p.node_id: p
            for p in self.db.query(SensorProfileRecord)
            .filter(SensorProfileRecord.tenant_id == self.tenant_id)
            .all()
        }

        # Derive reference clock from latest telemetry timestamp so virtual-clock speedups don't false-flag stale
        if reference_time is None:
            latest_rec = (
                self.db.query(TelemetryRecord)
                .filter(TelemetryRecord.tenant_id == self.tenant_id)
                .order_by(desc(TelemetryRecord.timestamp))
                .first()
            )
            reference_time = (
                latest_rec.timestamp.replace(tzinfo=timezone.utc)
                if (latest_rec and latest_rec.timestamp.tzinfo is None)
                else (latest_rec.timestamp if latest_rec else datetime.now(timezone.utc))
            )

        node_assessments: Dict[str, NodeQualityAssessment] = {}
        faulty_nodes: List[str] = []
        drifting_nodes: List[str] = []

        # Evaluate quality across all profiled nodes (catches silent dropouts/flatlines that don't trip Z-scores!)
        target_nodes = list(profiles.keys()) if profiles else [a["node_id"] for a in anomalies]
        for node_id in target_nodes:
            recs = (
                self.db.query(TelemetryRecord)
                .filter(
                    TelemetryRecord.tenant_id == self.tenant_id,
                    TelemetryRecord.node_id == node_id,
                )
                .order_by(desc(TelemetryRecord.timestamp))
                .limit(30)
                .all()
            )
            if not recs:
                continue

            df = pd.DataFrame(
                [
                    {
                        "timestamp": r.timestamp,
                        "pressure_psi": r.pressure_psi,
                        "temperature_c": r.temperature_c,
                        "seismic_noise_db": r.seismic_noise_db,
                        "co2_concentration_ppm": r.co2_concentration_ppm,
                        "dissolved_co2_mg_l": r.dissolved_co2_mg_l,
                        "simulation_state": r.simulation_state,
                    }
                    for r in recs
                ]
            ).sort_values("timestamp")

            prof = profiles.get(node_id)
            assessment = self.sq_engine.evaluate_node(node_id, df, reference_time, profile=prof)
            node_assessments[node_id] = assessment

            if prof is not None and prof.health_status != assessment.status:
                prof.health_status = assessment.status
                prof.communication_status = "OFFLINE" if assessment.checks.is_stale else "ONLINE"
                if assessment.checks.is_drifting:
                    prof.calibration_status = "DRIFT_WARNING"

            if assessment.is_hardware_malfunction:
                faulty_nodes.append(node_id)
            elif assessment.checks.is_drifting:
                drifting_nodes.append(node_id)

        self.db.commit()

        # Partition anomalies into trustworthy physical observations vs hardware/drift artifacts
        verified_anomalies = []
        rejected_fault_anomalies = []
        for anom in anomalies:
            nid = anom["node_id"]
            qa = node_assessments.get(nid)
            if nid in faulty_nodes or (qa and qa.checks.is_drifting and anom["severity"] == 1):
                rejected_fault_anomalies.append(anom)
            else:
                verified_anomalies.append(anom)

        affected_zones = sorted({a.get("zone", "RESERVOIR") for a in verified_anomalies})
        total_independent_signals = sum(len(a.get("signals", [])) for a in verified_anomalies)

        # Classification Logic
        if not verified_anomalies and (faulty_nodes or drifting_nodes):
            root_category = "SENSOR_FAILURE"
            summary = (
                f"Instrumentation malfunction/drift isolated on {', '.join(faulty_nodes + drifting_nodes)}. "
                "Subsurface containment signals remain normal; reservoir leak alert suppressed."
            )
        elif not verified_anomalies:
            root_category = "NOMINAL"
            summary = "All monitoring zones and instrumentation operating within commissioned parameters."
        elif affected_zones == ["SURFACE"]:
            # Surface CO2 elevated with ZERO reservoir, caprock, or groundwater corroboration -> Environmental Interference
            root_category = "ENVIRONMENTAL_ANOMALY"
            summary = (
                "Surface CO2 excursion detected WITHOUT subsurface pressure, caprock, or groundwater corroboration. "
                "Pattern consistent with atmospheric/barometric or biological soil respiration interference."
            )
        elif len(affected_zones) >= 2 or total_independent_signals >= 2:
            root_category = "RESERVOIR_INTEGRITY_RISK"
            summary = (
                f"Corroborated multi-signal subsurface anomaly across zones {affected_zones} "
                f"({total_independent_signals} independent physical indicators)."
            )
        else:
            root_category = "ENVIRONMENTAL_ANOMALY"
            summary = (
                f"Single-channel deviation at {verified_anomalies[0]['node_id']} ({affected_zones[0]}). "
                "Awaiting secondary sensor corroboration before confirming containment breach."
            )

        return {
            "root_category": root_category,
            "correlation_summary": summary,
            "verified_anomalies": verified_anomalies,
            "rejected_fault_anomalies": rejected_fault_anomalies,
            "faulty_nodes": faulty_nodes,
            "drifting_nodes": drifting_nodes,
            "affected_zones": affected_zones,
            "corroborated_signal_count": total_independent_signals,
            "node_quality": {k: v.model_dump() for k, v in node_assessments.items()},
        }