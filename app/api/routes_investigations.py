# app/api/routes_investigations.py
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.api.auth import get_current_tenant
from app.database.sqlite import get_db
from app.models.orm import InvestigationAuditLog, InvestigationRecord, TelemetryRecord

router = APIRouter(prefix="/investigations", tags=["MRV Investigations"])

MRV_13_STEP_WORKFLOW = [
    {"step": 1, "name": "Anomaly Detected"},
    {"step": 2, "name": "Alert Generated"},
    {"step": 3, "name": "Sensor Quality Assessed"},
    {"step": 4, "name": "Supporting Sensor Observations Retrieved"},
    {"step": 5, "name": "Spatial & Temporal Correlation Undertaken"},
    {"step": 6, "name": "Potential Causes Identified"},
    {"step": 7, "name": "Investigation Initiated"},
    {"step": 8, "name": "Evidence Collected"},
    {"step": 9, "name": "Risk Classification Assigned"},
    {"step": 10, "name": "Investigation Findings Recorded"},
    {"step": 11, "name": "Corrective Actions Documented"},
    {"step": 12, "name": "Incident Resolved or Escalated"},
    {"step": 13, "name": "Investigation Closed with Auditable Record"},
]

VALID_STATUSES = {"DETECTED", "OPEN", "VERIFYING", "INVESTIGATING", "MITIGATING", "ESCALATED", "RESOLVED", "CLOSED"}


class InvestigationUpdateRequest(BaseModel):
    actor: str = Field(default="Lead MRV Engineer", min_length=2)
    status: Optional[str] = None
    workflow_step: Optional[int] = Field(default=None, ge=1, le=13)
    classification: Optional[str] = None
    severity: Optional[str] = None
    assigned_operator: Optional[str] = None
    root_cause_findings: Optional[str] = None
    corrective_actions: Optional[str] = None
    resolution_summary: Optional[str] = None
    notes: str = Field(..., min_length=3)


@router.get("/workflow-definition")
async def get_workflow_steps():
    return {"steps": MRV_13_STEP_WORKFLOW}


@router.get("/")
async def list_investigations(
    status: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    q = db.query(InvestigationRecord).filter(InvestigationRecord.tenant_id == tenant_id)
    if status:
        q = q.filter(InvestigationRecord.status == status.upper())
    return q.order_by(desc(InvestigationRecord.created_at)).limit(min(limit, 200)).all()


@router.get("/{event_id}")
async def get_investigation(
    event_id: str,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    record = (
        db.query(InvestigationRecord)
        .filter(
            InvestigationRecord.event_id == event_id,
            InvestigationRecord.tenant_id == tenant_id,
        )
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")
    return record


@router.patch("/{event_id}/workflow")
async def update_investigation_workflow(
    event_id: str,
    req: InvestigationUpdateRequest,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    """Advances the 13-step MRV investigation workflow and writes an immutable audit trail entry."""
    record = (
        db.query(InvestigationRecord)
        .filter(
            InvestigationRecord.event_id == event_id,
            InvestigationRecord.tenant_id == tenant_id,
        )
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")

    if record.status == "CLOSED":
        raise HTTPException(status_code=400, detail="Closed MRV investigations are immutable.")

    prev_status = record.status
    if req.status:
        new_st = req.status.upper()
        if new_st not in VALID_STATUSES:
            raise HTTPException(status_code=422, detail=f"Invalid status '{new_st}'")
        if new_st == "CLOSED" and not (req.root_cause_findings or record.root_cause_findings):
            raise HTTPException(
                status_code=400,
                detail="Root cause findings must be recorded before closing an auditable MRV investigation.",
            )
        record.status = new_st
        if new_st == "CLOSED":
            record.closed_at = datetime.now(timezone.utc)
            record.workflow_step = 13

    if req.workflow_step is not None and record.status != "CLOSED":
        record.workflow_step = max(record.workflow_step or 1, req.workflow_step)
    elif record.status == "INVESTIGATING":
        record.workflow_step = max(record.workflow_step or 1, 7)
    elif record.status in ("RESOLVED", "ESCALATED"):
        record.workflow_step = max(record.workflow_step or 1, 12)

    if req.classification:
        record.classification = req.classification
    if req.severity:
        record.severity = req.severity
    if req.assigned_operator is not None:
        record.assigned_operator = req.assigned_operator
    if req.root_cause_findings is not None:
        record.root_cause_findings = req.root_cause_findings
        record.workflow_step = max(record.workflow_step or 1, 10)
    if req.corrective_actions is not None:
        record.corrective_actions = req.corrective_actions
        record.workflow_step = max(record.workflow_step or 1, 11)
    if req.resolution_summary is not None:
        record.resolution_summary = req.resolution_summary

    record.updated_at = datetime.now(timezone.utc)

    audit_entry = InvestigationAuditLog(
        tenant_id=tenant_id,
        event_id=event_id,
        actor=req.actor,
        action_type="INVESTIGATION_CLOSED" if record.status == "CLOSED" else "WORKFLOW_UPDATED",
        workflow_step=record.workflow_step,
        previous_status=prev_status,
        new_status=record.status,
        notes=req.notes,
        evidence_snapshot_json={
            "classification": record.classification,
            "severity": record.severity,
            "root_cause_findings": record.root_cause_findings,
            "corrective_actions": record.corrective_actions,
        },
    )
    db.add(audit_entry)
    db.commit()
    db.refresh(record)
    return {"status": "updated", "investigation": record}


@router.get("/{event_id}/audit-logs")
async def get_investigation_audit_logs(
    event_id: str,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    logs = (
        db.query(InvestigationAuditLog)
        .filter(
            InvestigationAuditLog.event_id == event_id,
            InvestigationAuditLog.tenant_id == tenant_id,
        )
        .order_by(asc(InvestigationAuditLog.timestamp))
        .all()
    )
    return {"event_id": event_id, "audit_logs": logs}


@router.get("/{event_id}/telemetry")
async def get_investigation_telemetry(
    event_id: str,
    window_minutes: int = 15,
    include_correlated_nodes: bool = True,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    """Retrieves telemetry bounded around the actual incident window (+/- window_minutes)."""
    record = (
        db.query(InvestigationRecord)
        .filter(
            InvestigationRecord.event_id == event_id,
            InvestigationRecord.tenant_id == tenant_id,
        )
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")

    nodes = {record.primary_node}
    if include_correlated_nodes and isinstance(record.analysis_json, dict):
        for anom in record.analysis_json.get("active_anomalies", []):
            if "node_id" in anom:
                nodes.add(anom["node_id"])

    start_ts = record.created_at - timedelta(minutes=max(1, window_minutes))
    end_ts = (record.closed_at or record.updated_at or record.created_at) + timedelta(minutes=max(1, window_minutes))

    telemetry = (
        db.query(TelemetryRecord)
        .filter(
            TelemetryRecord.tenant_id == tenant_id,
            TelemetryRecord.node_id.in_(list(nodes)),
            TelemetryRecord.timestamp >= start_ts,
            TelemetryRecord.timestamp <= end_ts,
        )
        .order_by(asc(TelemetryRecord.timestamp))
        .limit(800)
        .all()
    )

    if not telemetry:
        # Fallback if virtual simulation clock differs from wall-clock created_at
        telemetry = (
            db.query(TelemetryRecord)
            .filter(
                TelemetryRecord.tenant_id == tenant_id,
                TelemetryRecord.node_id.in_(list(nodes)),
            )
            .order_by(desc(TelemetryRecord.timestamp))
            .limit(250)
            .all()
        )
    return telemetry


@router.get("/{event_id}/timeline")
async def get_investigation_timeline(
    event_id: str,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    record = (
        db.query(InvestigationRecord)
        .filter(
            InvestigationRecord.event_id == event_id,
            InvestigationRecord.tenant_id == tenant_id,
        )
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")

    timeline = [
        {
            "timestamp": (record.created_at - timedelta(minutes=5)).isoformat(),
            "title": "Step 1: Commissioned Baseline Active",
            "description": f"Monitoring network operating with provenance [{record.data_origin}].",
            "type": "NORMAL",
        },
        {
            "timestamp": record.created_at.isoformat(),
            "title": f"Step 2-3: Deviation & Sensor Quality Assessed ({record.sensor_health_status})",
            "description": f"Primary node {record.primary_node} assessed at {record.confidence:.1f}% quality confidence.",
            "type": "WARNING",
        },
    ]

    analysis = record.analysis_json if isinstance(record.analysis_json, dict) else {}
    for anomaly in analysis.get("active_anomalies", []):
        sigs = ", ".join(f"{s['type']} ({s['observed']} {s.get('unit', '')}, Z={s['z_score']})" for s in anomaly.get("signals", []))
        timeline.append(
            {
                "timestamp": (record.created_at + timedelta(seconds=1)).isoformat(),
                "title": f"Step 4: Supporting Evidence [{anomaly['node_id']} | {anomaly.get('zone', 'RESERVOIR')}]",
                "description": sigs,
                "type": "EVIDENCE",
            }
        )

    if analysis.get("correlation_summary"):
        timeline.append(
            {
                "timestamp": (record.created_at + timedelta(seconds=2)).isoformat(),
                "title": f"Step 5-6: Cross-Sensor Correlation -> {record.classification}",
                "description": analysis["correlation_summary"],
                "type": "CORRELATION",
            }
        )

    if analysis.get("propagation_paths"):
        timeline.append(
            {
                "timestamp": (record.created_at + timedelta(seconds=3)).isoformat(),
                "title": "Spatial Geological Pathway Traced",
                "description": f"Primary structural conduit: {analysis['propagation_paths'][0]}",
                "type": "GRAPH",
            }
        )

    audit_logs = (
        db.query(InvestigationAuditLog)
        .filter(
            InvestigationAuditLog.event_id == event_id,
            InvestigationAuditLog.tenant_id == tenant_id,
        )
        .order_by(asc(InvestigationAuditLog.timestamp))
        .all()
    )
    for log in audit_logs:
        timeline.append(
            {
                "timestamp": log.timestamp.isoformat(),
                "title": f"Step {log.workflow_step}: {log.action_type} ({log.actor})",
                "description": log.notes,
                "type": "AUDIT",
            }
        )

    return {"event_id": event_id, "workflow_step": record.workflow_step, "status": record.status, "timeline": timeline}