# app/api/routes_telemetry.py
import csv
import io
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.anomaly.glycemic_analytics import (
    compute_agp_percentile_ribbons,
    compute_glycemic_summary_metrics,
)
from app.anomaly.metabolic_correlation import MetabolicCorrelationEngine
from app.api.auth import get_current_tenant
from app.api.deps import get_shared_neo4j_driver
from app.config.settings import settings
from app.database.sqlite import get_db
from app.ingestion.adapters.libreview_importer import import_libreview_csv
from app.ingestion.consumer import process_decoded_envelope
from app.ml.physion_inference import PhysionGNNInferenceEngine
from app.models.orm import (
    DistributedFiberRecord,
    MetabolicEventRecord,
    MicroseismicEventRecord,
    ObservationRecord,
    SensorProfileRecord,
    SensorSessionRecord,
    TelemetryRecord,
)
from app.models.telemetry import MetabolicEventPayload, StandardizedObservation

router = APIRouter(prefix="/telemetry", tags=["Physion Telemetry & Metabolic Analytics"])
_physion_gnn_singleton = PhysionGNNInferenceEngine()


@router.post("/ingest")
async def ingest_external_observations(
    observations: List[StandardizedObservation],
    db: Session = Depends(get_db),
    neo4j_driver=Depends(get_shared_neo4j_driver),
    tenant_id: str = Depends(get_current_tenant),
):
    accepted = 0
    for obs in observations:
        payload_dict = obs.model_copy(update={"tenant_id": tenant_id}).model_dump(mode="json")
        try:
            process_decoded_envelope(db, neo4j_driver, {"envelope_type": "observation", "payload": payload_dict})
            accepted += 1
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=str(ve))
    return {"status": "ingested", "accepted_count": accepted}


@router.get("/agp-summary")
async def get_physion_agp_and_metrics(
    limit: int = Query(default=4320, ge=10, le=25000),
    data_origin: Optional[str] = None,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    """Returns non-parametric AGP ribbons (Median, IQR, p10-p90), TIR/TBR/TAR, CV%, MAGE, GMI & Libre 2 Plus wear state."""
    q = db.query(TelemetryRecord).filter(
        TelemetryRecord.tenant_id == tenant_id,
        TelemetryRecord.node_id == "NODE-01",
    )
    if data_origin:
        q = q.filter(TelemetryRecord.data_origin == data_origin.upper())

    rows = q.order_by(desc(TelemetryRecord.timestamp)).limit(limit).all()
    df = pd.DataFrame(
        [
            {
                "timestamp": r.timestamp,
                "glucose_mmol": r.glucose_mmol,
                "kalman_glucose_mmol": r.kalman_glucose_mmol,
                "rate_of_change_mmol_min": r.rate_of_change_mmol_min,
                "trend_arrow": r.trend_arrow,
                "wear_day": r.wear_day,
                "elapsed_wear_hours": r.elapsed_wear_hours,
                "sensor_serial": r.sensor_serial,
                "quality_flag": r.quality_flag,
                "data_origin": r.data_origin,
                "record_source": r.record_source,
            }
            for r in reversed(rows)
        ]
    )

    metrics = compute_glycemic_summary_metrics(df["glucose_mmol"] if not df.empty else pd.Series(dtype=float))
    agp_df = compute_agp_percentile_ribbons(df)

    session_rec = (
        db.query(SensorSessionRecord)
        .filter(SensorSessionRecord.tenant_id == tenant_id)
        .order_by(desc(SensorSessionRecord.activated_at))
        .first()
    )
    latest_cgm = rows[0] if rows else None
    elapsed_h = (
        float(latest_cgm.elapsed_wear_hours)
        if (latest_cgm and latest_cgm.elapsed_wear_hours is not None)
        else (
            max(0.0, (datetime.now(timezone.utc) - session_rec.activated_at.replace(tzinfo=timezone.utc)).total_seconds() / 3600.0)
            if session_rec and session_rec.activated_at
            else 0.0
        )
    )
    remaining_days = round(max(0.0, 15.0 - (elapsed_h / 24.0)), 2)

    return {
        "disclaimer": settings.RESEARCH_DISCLAIMER,
        "metrics": metrics,
        "agp_ribbons": agp_df.to_dict(orient="records"),
        "sensor_session": {
            "sensor_serial": (latest_cgm.sensor_serial if latest_cgm and latest_cgm.sensor_serial else (session_rec.sensor_serial if session_rec else "UNREGISTERED")),
            "wear_day": min(15, max(1, int(elapsed_h // 24.0) + 1)) if elapsed_h > 0 else 1,
            "elapsed_wear_hours": round(elapsed_h, 1),
            "remaining_days_of_15": remaining_days,
            "latest_glucose_mmol": latest_cgm.glucose_mmol if latest_cgm else None,
            "latest_kalman_mmol": latest_cgm.kalman_glucose_mmol if latest_cgm else None,
            "latest_roc_mmol_min": latest_cgm.rate_of_change_mmol_min if latest_cgm else None,
            "latest_trend_arrow": latest_cgm.trend_arrow if latest_cgm else None,
            "latest_quality_flag": latest_cgm.quality_flag if latest_cgm else None,
            "latest_data_origin": latest_cgm.data_origin if latest_cgm else None,
        },
    }


@router.get("/gnn-forecast")
async def get_physion_gnn_forecast_and_correlation(
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    """Returns CPU PhysionSTGNN 15/30/60-min quantile forecasts, causal edge attribution & compression-low isolation."""
    gnn_out = _physion_gnn_singleton.predict(db, tenant_id=tenant_id)
    corr_out = MetabolicCorrelationEngine(db, tenant_id=tenant_id).evaluate_current_state()
    return {
        "disclaimer": settings.RESEARCH_DISCLAIMER,
        "correlation": corr_out,
        "gnn": gnn_out,
    }


@router.get("/physion/insulin-sensitivity")
def get_physion_insulin_sensitivity(
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    """Returns three-tier observational insulin sensitivity state and confidence metrics."""
    from app.ml.insulin_sensitivity import InsulinSensitivityEngine

    isee = InsulinSensitivityEngine()
    result = isee.evaluate(db=db, tenant_id=tenant_id, persist_snapshot=True)
    return result.to_dict()


@router.get("/metabolic-events")
async def list_metabolic_events(
    limit: int = Query(default=100, ge=1, le=1000),
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    return (
        db.query(MetabolicEventRecord)
        .filter(MetabolicEventRecord.tenant_id == tenant_id)
        .order_by(desc(MetabolicEventRecord.timestamp))
        .limit(limit)
        .all()
    )


@router.post("/metabolic-events")
async def create_metabolic_event(
    event: MetabolicEventPayload,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    payload = event.model_copy(update={"tenant_id": tenant_id}).model_dump(mode="json")
    process_decoded_envelope(db, None, {"envelope_type": "metabolic_event", "payload": payload})
    return {"status": "logged", "event_uid": event.event_uid}


@router.post("/import-libreview-csv")
async def upload_libreview_csv_text(
    csv_text: str = Body(..., media_type="text/plain"),
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    stats = import_libreview_csv(db, csv_text, tenant_id=tenant_id)
    return {"status": "imported", "stats": stats}


@router.get("/sensors")
async def list_sensor_profiles(
    zone: Optional[str] = None,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    q = db.query(SensorProfileRecord).filter(SensorProfileRecord.tenant_id == tenant_id)
    if zone:
        q = q.filter(SensorProfileRecord.zone == zone.upper())
    return q.order_by(asc(SensorProfileRecord.z), asc(SensorProfileRecord.sensor_id)).all()


@router.get("/latest")
async def get_latest_telemetry(
    limit: int = Query(default=300, ge=10, le=5000),
    zone: Optional[str] = None,
    data_origin: Optional[str] = None,
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    q = db.query(TelemetryRecord).filter(TelemetryRecord.tenant_id == tenant_id)
    if zone:
        q = q.filter(TelemetryRecord.zone == zone.upper())
    if data_origin:
        q = q.filter(TelemetryRecord.data_origin == data_origin.upper())
    return q.order_by(desc(TelemetryRecord.timestamp)).limit(limit).all()


@router.get("/history")
async def query_historical_telemetry(
    node_id: Optional[str] = None,
    zone: Optional[str] = None,
    data_origin: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    limit: int = Query(default=1000, ge=10, le=15000),
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    q = db.query(TelemetryRecord).filter(TelemetryRecord.tenant_id == tenant_id)
    if node_id:
        q = q.filter(TelemetryRecord.node_id == node_id)
    if zone:
        q = q.filter(TelemetryRecord.zone == zone.upper())
    if data_origin:
        q = q.filter(TelemetryRecord.data_origin == data_origin.upper())
    if start_time:
        q = q.filter(TelemetryRecord.timestamp >= datetime.fromisoformat(start_time.replace("Z", "+00:00")))
    if end_time:
        q = q.filter(TelemetryRecord.timestamp <= datetime.fromisoformat(end_time.replace("Z", "+00:00")))
    return q.order_by(asc(TelemetryRecord.timestamp)).limit(limit).all()


@router.get("/export")
async def export_telemetry(
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    node_id: Optional[str] = None,
    data_origin: Optional[str] = None,
    limit: int = Query(default=1000, ge=1, le=20000),
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    q = db.query(TelemetryRecord).filter(TelemetryRecord.tenant_id == tenant_id)
    if node_id:
        q = q.filter(TelemetryRecord.node_id == node_id)
    if data_origin:
        q = q.filter(TelemetryRecord.data_origin == data_origin.upper())
    rows = q.order_by(desc(TelemetryRecord.timestamp)).limit(limit).all()

    cols = [
        "timestamp", "well_id", "node_id", "sensor_id", "sensor_serial", "sensor_type", "zone",
        "wear_day", "elapsed_wear_hours", "glucose_mmol", "glucose_mgdl",
        "kalman_glucose_mmol", "rate_of_change_mmol_min", "trend_arrow",
        "plasma_bg_est_mmol", "carb_absorption_g_min", "active_insulin_u",
        "heart_rate_bpm", "hrv_rmssd_ms", "activity_mets", "sleep_debt_score",
        "cortisol_stress_index", "skin_temp_c", "hydration_index",
        "sensor_drift_score", "compression_pressure_index",
        "pressure_psi", "temperature_c", "seismic_noise_db", "injection_rate_tpd",
        "co2_concentration_ppm", "co2_flux_umol_m2_s", "dissolved_co2_mg_l",
        "aquifer_ph", "conductivity_us_cm", "measurement_uncertainty",
        "is_simulated", "record_source", "quality_flag", "sensor_status",
        "data_origin", "source_id", "simulation_state",
    ]
    serialized = [
        {c: (getattr(r, c).isoformat() if c == "timestamp" and getattr(r, c) else getattr(r, c)) for c in cols}
        for r in reversed(rows)
    ]

    if format == "json":
        return {"tenant_id": tenant_id, "count": len(serialized), "records": serialized}

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    writer.writerows(serialized)
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=physion_telemetry_{tenant_id}.csv"},
    )


@router.get("/microseismic")
async def get_microseismic_events(
    limit: int = Query(default=100, ge=5, le=1000),
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    return (
        db.query(MicroseismicEventRecord)
        .filter(MicroseismicEventRecord.tenant_id == tenant_id)
        .order_by(desc(MicroseismicEventRecord.timestamp))
        .limit(limit)
        .all()
    )


@router.get("/fiber")
async def get_latest_distributed_fiber(
    well_id: str = "OW-03",
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    das = (
        db.query(DistributedFiberRecord)
        .filter_by(tenant_id=tenant_id, well_id=well_id, modality="DAS")
        .order_by(desc(DistributedFiberRecord.timestamp))
        .first()
    )
    dts = (
        db.query(DistributedFiberRecord)
        .filter_by(tenant_id=tenant_id, well_id=well_id, modality="DTS")
        .order_by(desc(DistributedFiberRecord.timestamp))
        .first()
    )
    return {"well_id": well_id, "das": das, "dts": dts}


@router.get("/observations")
async def list_raw_observations(
    data_origin: Optional[str] = None,
    limit: int = Query(default=200, ge=10, le=2000),
    db: Session = Depends(get_db),
    tenant_id: str = Depends(get_current_tenant),
):
    q = db.query(ObservationRecord).filter(ObservationRecord.tenant_id == tenant_id)
    if data_origin:
        q = q.filter(ObservationRecord.data_origin == data_origin.upper())
    return q.order_by(desc(ObservationRecord.timestamp)).limit(limit).all()