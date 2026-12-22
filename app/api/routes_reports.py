# app/api/routes_reports.py
import hashlib
from datetime import datetime, timezone
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.anomaly.baseline import AnomalyDetector
from app.api.auth import get_current_tenant
from app.database.sqlite import get_db
from app.models.orm import (
    InvestigationAuditLog,
    InvestigationRecord,
    SensorProfileRecord,
    TelemetryRecord,
)
from app.mrv.pdf_report import ReportGenerator
from app.sensor_quality.engine import SensorQualityEngine
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.api.reports")
router = APIRouter(prefix="/reports", tags=["MRV Reporting"])


class ReportRequest(BaseModel):
    event_id: str


@router.post("/generate")
async def generate_report(
    request: ReportRequest,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    inv = (
        db.query(InvestigationRecord)
        .filter(
            InvestigationRecord.event_id == request.event_id,
            InvestigationRecord.tenant_id == tenant_id,
        )
        .first()
    )
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")

    analysis_data = inv.analysis_json if isinstance(inv.analysis_json, dict) else {}

    sensor_health = inv.sensor_health_status
    if (not sensor_health or sensor_health == "PENDING") and inv.primary_node not in (None, "UNKNOWN", "NONE"):
        records = (
            db.query(TelemetryRecord)
            .filter(
                TelemetryRecord.node_id == inv.primary_node,
                TelemetryRecord.tenant_id == tenant_id,
            )
            .order_by(desc(TelemetryRecord.timestamp))
            .limit(30)
            .all()
        )
        if records:
            prof = (
                db.query(SensorProfileRecord)
                .filter_by(tenant_id=tenant_id, node_id=inv.primary_node)
                .first()
            )
            df = pd.DataFrame(
                [
                    {
                        "timestamp": r.timestamp,
                        "pressure_psi": r.pressure_psi,
                        "co2_concentration_ppm": r.co2_concentration_ppm,
                        "dissolved_co2_mg_l": r.dissolved_co2_mg_l,
                    }
                    for r in records
                ]
            ).sort_values("timestamp")
            ref_ts = records[0].timestamp
            assessment = SensorQualityEngine().evaluate_node(inv.primary_node, df, ref_ts, profile=prof)
            sensor_health = assessment.status
            inv.sensor_health_status = sensor_health
            inv.confidence = assessment.score

    detector = AnomalyDetector(db, tenant_id=tenant_id)
    cfg_str = f"{detector.pressure_z_threshold}_{detector.seismic_z_threshold}_{detector.co2_z_threshold}"
    cfg_hash = hashlib.sha256(cfg_str.encode()).hexdigest()[:8].upper()

    default_governance = {
        "baseline_version": "DB-3.0 (Multi-Zone Commissioned MAD Baseline)",
        "gnn_version": "GCN-v2.0 (Physics-Informed)",
        "training_window": f"Commissioning Phase (First {detector.baseline_engine.rolling_window_size} Ticks)",
        "config_hash": f"SHA256-{cfg_hash}",
        "execution_environment": "Python 3.12 / Deterministic Physics + PyTorch / Neo4j",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    stored_gov = analysis_data.get("model_governance")
    model_governance = stored_gov if (isinstance(stored_gov, dict) and stored_gov) else default_governance

    audit_logs = (
        db.query(InvestigationAuditLog)
        .filter_by(tenant_id=tenant_id, event_id=inv.event_id)
        .order_by(asc(InvestigationAuditLog.timestamp))
        .all()
    )

    evidence = {
        "event_id": inv.event_id,
        "tenant_id": tenant_id,
        "data_origin": inv.data_origin or "SIMULATED",
        "workflow_status": inv.status,
        "workflow_step": inv.workflow_step,
        "assigned_operator": inv.assigned_operator or "Unassigned",
        "root_cause_findings": inv.root_cause_findings or "Pending operator root-cause entry.",
        "corrective_actions": inv.corrective_actions or "Pending corrective action entry.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "risk_assessment": {
            "score": inv.risk_score,
            "classification": inv.classification,
            "severity": inv.severity,
            "sensor_health": sensor_health or "GOOD",
            "suspected_source": inv.primary_node,
            "correlation_summary": analysis_data.get("correlation_summary", ""),
            "active_anomalies": analysis_data.get("active_anomalies", []),
            "propagation_paths": analysis_data.get("propagation_paths", []),
            "model_governance": model_governance,
        },
        "audit_trail": [
            {
                "timestamp": a.timestamp.isoformat(),
                "actor": a.actor,
                "action_type": a.action_type,
                "notes": a.notes,
            }
            for a in audit_logs
        ],
    }

    try:
        generator = ReportGenerator()
        pdf_path = generator.generate_compliance_report(evidence)
        db.add(
            InvestigationAuditLog(
                tenant_id=tenant_id,
                event_id=inv.event_id,
                actor="MRV_REPORT_ENGINE",
                action_type="REPORT_SEALED",
                workflow_step=max(inv.workflow_step or 1, 8),
                previous_status=inv.status,
                new_status=inv.status,
                notes=f"Generated audit report package: {pdf_path}",
            )
        )
        db.commit()
        return {"status": "success", "pdf_report_file": pdf_path, "data_origin": evidence["data_origin"]}
    except Exception as e:
        logger.error(f"Failed to generate PDF: {e}")
        raise HTTPException(status_code=500, detail="Report generation failed internally")