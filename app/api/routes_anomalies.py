# app/api/routes_anomalies.py
import hashlib
from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.anomaly.baseline import AnomalyDetector
from app.anomaly.correlation import MultiSensorCorrelationEngine
from app.anomaly.risk import ACTIVE_INVESTIGATION_STATUSES, RiskEngine
from app.api.auth import get_current_tenant
from app.api.deps import get_shared_gnn_engine, get_shared_neo4j_driver
from app.database.sqlite import get_db
from app.models.orm import InvestigationRecord

router = APIRouter(prefix="/risk", tags=["Risk Analysis"])


@router.get("/current")
async def get_current_risk(
    db: Session = Depends(get_db),
    neo4j_driver=Depends(get_shared_neo4j_driver),
    gnn_engine=Depends(get_shared_gnn_engine),
    tenant_id: str = Depends(get_current_tenant),
):
    """
    Read-only deterministic risk, multi-sensor correlation, sensor quality, and GNN XAI snapshot.
    Never mutates or prematurely auto-closes active operator investigations during HTTP GET polling.
    """
    detector = AnomalyDetector(db, tenant_id=tenant_id)
    anomalies = detector.detect_anomalies()

    correlator = MultiSensorCorrelationEngine(db, tenant_id=tenant_id)
    correlation = correlator.evaluate_network_quality_and_correlation(anomalies)

    risk_engine = RiskEngine(neo4j_driver, db)
    risk_assessment = risk_engine.calculate_risk(anomalies, correlation=correlation)

    primary_node = risk_assessment.get("primary_node", "NONE")
    node_quality = correlation["node_quality"]
    if primary_node in node_quality:
        sensor_health = node_quality[primary_node]["status"]
        sensor_conf = node_quality[primary_node]["score"]
    elif node_quality:
        worst = min(node_quality.values(), key=lambda q: q["score"])
        sensor_health = worst["status"]
        sensor_conf = worst["score"]
    else:
        sensor_health = "PENDING"
        sensor_conf = 100.0

    gnn_results = gnn_engine.predict(db, neo4j_driver, tenant_id=tenant_id)
    risk_assessment["gnn_inference"] = gnn_results
    gnn_version = (
        gnn_results.get("model_version", "GCN-v2.0 (Physics-Informed)")
        if gnn_results.get("status") == "online"
        else "OFFLINE"
    )

    window_size = detector.baseline_engine.rolling_window_size
    cfg_str = f"{detector.pressure_z_threshold}_{detector.seismic_z_threshold}_{detector.co2_z_threshold}_{window_size}"
    cfg_hash = hashlib.sha256(cfg_str.encode()).hexdigest()[:8].upper()

    risk_assessment["model_governance"] = {
        "baseline_version": "DB-3.0 (Multi-Zone Commissioned MAD Baseline)",
        "gnn_version": gnn_version,
        "training_window": f"Commissioning Phase (First {window_size} Normal Ticks)",
        "config_hash": f"SHA256-{cfg_hash}",
        "execution_environment": "Python 3.12 / Deterministic Physics + PyTorch Geometric / Neo4j",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    risk_assessment["sensor_health"] = sensor_health
    risk_assessment["sensor_confidence"] = sensor_conf
    risk_assessment["node_quality_summary"] = node_quality

    active_inv = (
        db.query(InvestigationRecord)
        .filter(
            InvestigationRecord.tenant_id == tenant_id,
            InvestigationRecord.status.in_(ACTIVE_INVESTIGATION_STATUSES),
        )
        .order_by(InvestigationRecord.created_at.desc())
        .first()
    )
    if active_inv:
        risk_assessment["active_event_id"] = active_inv.event_id
        risk_assessment["active_event_status"] = active_inv.status

    return risk_assessment