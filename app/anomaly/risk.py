# app/anomaly/risk.py
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy.orm import Session

from app.anomaly.correlation import MultiSensorCorrelationEngine
from app.graph.analysis import GraphAnalyzer
from app.models.orm import InvestigationAuditLog, InvestigationRecord
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.anomaly.risk")

ACTIVE_INVESTIGATION_STATUSES = ("DETECTED", "OPEN", "VERIFYING", "INVESTIGATING", "MITIGATING", "ESCALATED")


class RiskEngine:
    def __init__(self, neo4j_driver, db: Optional[Session] = None):
        self.driver = neo4j_driver
        self.db = db
        self.analyzer = GraphAnalyzer(self.driver)

    def _check_fault_proximity(self, node_id: str) -> bool:
        query = """
        MATCH (n:MonitoringNode {id: $node_id})-[r:NEAR]->(f:Fault)
        RETURN count(r) AS rel_count
        """
        with self.driver.session() as session:
            result = session.run(query, node_id=node_id)
            rec = result.single()
            return (rec["rel_count"] > 0) if rec else False

    def calculate_risk(
        self, anomalies: List[dict], correlation: Optional[dict] = None
    ) -> dict:
        """
        Calculates an explainable system-wide containment risk score, integrating
        multi-sensor correlation, sensor fault suppression, and Neo4j structural fault proximity.
        """
        effective_anomalies = (
            correlation["verified_anomalies"]
            if (correlation is not None and "verified_anomalies" in correlation)
            else anomalies
        )

        # Case 1: Pure instrumentation fault / calibration drift with no physical breach
        if not effective_anomalies and correlation and (correlation["faulty_nodes"] or correlation["drifting_nodes"]):
            fault_targets = correlation["faulty_nodes"] + correlation["drifting_nodes"]
            primary_fault_node = fault_targets[0]
            return {
                "score": 18,
                "classification": "SENSOR_FAILURE",
                "integrity_category": "SENSOR_FAILURE",
                "suspected_source": f"Instrument Fault ({primary_fault_node})",
                "primary_node": primary_fault_node,
                "propagation_paths": [],
                "active_anomalies": correlation.get("rejected_fault_anomalies", []),
                "correlation_summary": correlation["correlation_summary"],
                "affected_zones": [],
            }

        # Case 2: Nominal healthy reservoir & instrumentation
        if not effective_anomalies:
            return {
                "score": 0,
                "classification": "LOW",
                "integrity_category": "NOMINAL",
                "suspected_source": None,
                "primary_node": "NONE",
                "propagation_paths": [],
                "active_anomalies": [],
                "correlation_summary": (
                    correlation["correlation_summary"]
                    if correlation
                    else "All monitoring zones operating within commissioned baseline."
                ),
                "affected_zones": [],
            }

        # Case 3: Surface-only environmental interference (cap risk at GUARDED 25/100)
        if correlation and correlation.get("root_category") == "ENVIRONMENTAL_ANOMALY" and correlation.get("affected_zones") == ["SURFACE"]:
            primary_node = effective_anomalies[0]["node_id"]
            return {
                "score": 25,
                "classification": "GUARDED",
                "integrity_category": "ENVIRONMENTAL_ANOMALY",
                "suspected_source": f"Surface Environmental Interference ({primary_node})",
                "primary_node": primary_node,
                "propagation_paths": [],
                "active_anomalies": effective_anomalies,
                "correlation_summary": correlation["correlation_summary"],
                "affected_zones": ["SURFACE"],
            }

        # Case 4: Subsurface / Multi-Zone Containment Risk Scoring
        base_score = 0
        suspected_fault = False
        primary_node = effective_anomalies[0]["node_id"]

        zone_weights = {"RESERVOIR": 20, "CAPROCK": 24, "AQUIFER": 28, "SURFACE": 15}
        zones_hit = set()

        for anomaly in effective_anomalies:
            z_name = anomaly.get("zone", "RESERVOIR")
            zones_hit.add(z_name)
            w = zone_weights.get(z_name, 20)
            base_score += anomaly["severity"] * w
            if self._check_fault_proximity(anomaly["node_id"]):
                suspected_fault = True
                primary_node = anomaly["node_id"]

        if suspected_fault:
            base_score = int(round(base_score * 1.5))
        if len(zones_hit) >= 2:
            base_score += 10 * (len(zones_hit) - 1)

        final_score = min(base_score, 100)

        if final_score <= 20:
            classification = "LOW"
        elif final_score <= 40:
            classification = "GUARDED"
        elif final_score <= 60:
            classification = "MODERATE"
        elif final_score <= 80:
            classification = "HIGH"
        else:
            classification = "CRITICAL"

        path_data = self.analyzer.trace_propagation_path(primary_node)
        integrity_cat = (
            correlation["root_category"]
            if correlation
            else ("RESERVOIR_INTEGRITY_RISK" if final_score >= 45 else "ENVIRONMENTAL_ANOMALY")
        )

        return {
            "score": final_score,
            "classification": classification,
            "integrity_category": integrity_cat,
            "suspected_source": primary_node,
            "primary_node": primary_node,
            "propagation_paths": path_data["suspected_paths"],
            "active_anomalies": effective_anomalies,
            "correlation_summary": (
                correlation["correlation_summary"]
                if correlation
                else f"Detected {len(effective_anomalies)} anomalous node(s) near {primary_node}."
            ),
            "affected_zones": sorted(zones_hit),
        }

    def evaluate_and_record_risk(
        self,
        anomalies: List[dict],
        tenant_id: str = "DEMO-ORG",
        project_id: str = "DEMO-PRJ-01",
    ) -> Optional[InvestigationRecord]:
        """
        Idempotently creates OR updates an active investigation without flooding duplicates.
        Never auto-closes an active investigation behind an operator's back.
        """
        if self.db is None:
            raise RuntimeError("Database session required to persist investigation records.")

        corr_engine = MultiSensorCorrelationEngine(self.db, tenant_id=tenant_id)
        correlation = corr_engine.evaluate_network_quality_and_correlation(anomalies)
        risk_data = self.calculate_risk(anomalies, correlation=correlation)
        risk_data["correlation"] = {
            "root_category": correlation["root_category"],
            "summary": correlation["correlation_summary"],
            "faulty_nodes": correlation["faulty_nodes"],
            "drifting_nodes": correlation["drifting_nodes"],
            "affected_zones": correlation["affected_zones"],
            "corroborated_signal_count": correlation["corroborated_signal_count"],
        }

        if risk_data["score"] < 18 and not correlation["faulty_nodes"] and not correlation["drifting_nodes"]:
            return None

        primary_node = risk_data.get("primary_node") or "UNKNOWN"
        node_qa = correlation["node_quality"].get(primary_node, {})
        sensor_health = node_qa.get("status", "GOOD")
        sensor_conf = float(node_qa.get("confidence", 90.0))

        # Determine data origin from anomalous observations (never mix up PHYSICAL vs SIMULATED)
        origins = {a.get("data_origin", "SIMULATED") for a in anomalies}
        data_origin = "PHYSICAL" if "PHYSICAL" in origins else "SIMULATED"

        existing = (
            self.db.query(InvestigationRecord)
            .filter(
                InvestigationRecord.tenant_id == tenant_id,
                InvestigationRecord.status.in_(ACTIVE_INVESTIGATION_STATUSES),
            )
            .order_by(InvestigationRecord.created_at.desc())
            .first()
        )

        if existing:
            prev_score = existing.risk_score or 0.0
            existing.risk_score = max(prev_score, float(risk_data["score"]))
            existing.severity = risk_data["classification"]
            existing.classification = risk_data["integrity_category"]
            existing.sensor_health_status = sensor_health
            existing.confidence = sensor_conf
            if primary_node not in ("UNKNOWN", "NONE"):
                existing.primary_node = primary_node
            existing.data_origin = data_origin

            merged_json = dict(existing.analysis_json or {})
            merged_json.update(risk_data)
            existing.analysis_json = merged_json
            existing.updated_at = datetime.now(timezone.utc)

            if float(risk_data["score"]) >= prev_score + 15.0:
                self.db.add(
                    InvestigationAuditLog(
                        tenant_id=tenant_id,
                        event_id=existing.event_id,
                        actor="SYSTEM_CORRELATOR",
                        action_type="RISK_ESCALATED",
                        workflow_step=max(existing.workflow_step or 1, 5),
                        previous_status=existing.status,
                        new_status=existing.status,
                        notes=f"Risk escalated from {prev_score:.0f} to {risk_data['score']}/100 ({risk_data['correlation_summary']})",
                        evidence_snapshot_json={"score": risk_data["score"], "zones": risk_data["affected_zones"]},
                    )
                )
            self.db.commit()
            self.db.refresh(existing)
            return existing

        event_id = f"EVT-{datetime.now(timezone.utc).year}-{uuid.uuid4().hex[:6].upper()}"
        investigation = InvestigationRecord(
            tenant_id=tenant_id,
            project_id=project_id,
            event_id=event_id,
            status="DETECTED",
            workflow_step=5,  # Steps 1-5 (Detection, Alert, Quality, Supporting Obs, Spatial Correlation) completed autonomously
            severity=risk_data["classification"],
            primary_node=primary_node,
            risk_score=float(risk_data["score"]),
            confidence=sensor_conf,
            sensor_health_status=sensor_health,
            classification=risk_data["integrity_category"],
            data_origin=data_origin,
            analysis_json=risk_data,
        )
        self.db.add(investigation)
        self.db.flush()

        self.db.add(
            InvestigationAuditLog(
                tenant_id=tenant_id,
                event_id=event_id,
                actor="SYSTEM_AUTONOMOUS",
                action_type="ALERT_CREATED",
                workflow_step=5,
                previous_status=None,
                new_status="DETECTED",
                notes=f"Alert initiated ({risk_data['integrity_category']}, Score {risk_data['score']}/100): {risk_data['correlation_summary']}",
                evidence_snapshot_json=risk_data,
            )
        )
        self.db.commit()
        self.db.refresh(investigation)
        logger.warning(f"Correlated MRV Incident Created: {event_id} [{risk_data['integrity_category']} | {risk_data['score']}/100]")
        return investigation