# app/ingestion/adapters/local_webhook_bridge.py
"""
Offline Local LAN / Wi-Fi Webhook Bridge for xDrip+, Juggluco, and Nightscout v1 Pushes.
Allows an Android handset reading FreeStyle Libre 2 Plus over BLE to push 1-minute readings
directly over local Wi-Fi into Physion (SQLite + optional MQTT) without internet access.
"""
import hashlib
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Union

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.database.sqlite import get_db
from app.ingestion.consumer import process_decoded_envelope
from app.models.telemetry import (
    DataOrigin,
    GlucoseTrendArrow,
    RecordSource,
)
from app.simulator.metabolic_simulator import CoupledMetabolicTwin

NIGHTSCOUT_DIRECTION_MAP: Dict[str, GlucoseTrendArrow] = {
    "DOUBLEDOWN": GlucoseTrendArrow.FALLING_QUICKLY,
    "SINGLEDOWN": GlucoseTrendArrow.FALLING,
    "FORTYFIVEDOWN": GlucoseTrendArrow.FALLING,
    "FLAT": GlucoseTrendArrow.STABLE,
    "FORTYFIVEUP": GlucoseTrendArrow.RISING,
    "SINGLEUP": GlucoseTrendArrow.RISING,
    "DOUBLEUP": GlucoseTrendArrow.RISING_QUICKLY,
    "NOT COMPUTABLE": GlucoseTrendArrow.NOT_COMPUTABLE,
    "NONE": GlucoseTrendArrow.NOT_COMPUTABLE,
}

_shared_lan_twin = CoupledMetabolicTwin()
router = APIRouter(prefix="/ingestion/lan", tags=["Local LAN CGM Webhook"])


def verify_lan_secret(api_secret_header: Optional[str]) -> None:
    """Verifies plain or SHA-1 hashed Nightscout `api-secret` header when configured."""
    expected = settings.LOCAL_WEBHOOK_SHARED_SECRET.strip()
    if not expected:
        return
    if not api_secret_header:
        raise HTTPException(status_code=401, detail="Missing api-secret header for LAN webhook.")
    expected_sha1 = hashlib.sha1(expected.encode("utf-8")).hexdigest().lower()
    provided = api_secret_header.strip()
    if provided != expected and provided.lower() != expected_sha1:
        raise HTTPException(status_code=403, detail="Invalid api-secret header.")


def normalize_lan_cgm_entries(
    raw_body: Union[Dict[str, Any], List[Dict[str, Any]]],
    twin: Optional[CoupledMetabolicTwin] = None,
    tenant_id: str = "DEMO-ORG",
    project_id: str = "DEMO-PRJ-01",
) -> List[dict]:
    """
    Normalizes xDrip+ / Juggluco / Nightscout `/api/v1/entries` JSON payloads into
    coupled 10-node Physion `telemetry_batch` envelopes.
    """
    active_twin = twin or _shared_lan_twin
    entries = raw_body if isinstance(raw_body, list) else [raw_body]
    envelopes: List[dict] = []

    for entry in entries:
        # Ignore pure non-glucose treatments/devicestatus packets if mixed
        if "sgv" not in entry and "glucose_mmol" not in entry and "mbg" not in entry:
            continue

        if entry.get("glucose_mmol") is not None:
            mmol_val = float(entry["glucose_mmol"])
        else:
            raw_mgdl = float(entry.get("sgv") if entry.get("sgv") is not None else entry["mbg"])
            mmol_val = round(raw_mgdl / 18.0182, 3)

        if entry.get("dateString"):
            dt = datetime.fromisoformat(str(entry["dateString"]).replace("Z", "+00:00"))
            dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        elif entry.get("date"):
            epoch_val = float(entry["date"])
            if epoch_val > 1e11:  # Milliseconds epoch (standard Nightscout/xDrip+)
                epoch_val /= 1000.0
            dt = datetime.fromtimestamp(epoch_val, tz=timezone.utc)
        else:
            dt = datetime.now(timezone.utc)

        raw_dir = str(entry.get("direction") or "").strip().upper()
        arrow = NIGHTSCOUT_DIRECTION_MAP.get(raw_dir)
        serial = str(entry.get("sensor_serial") or entry.get("device") or "LAN-LIBRE2PLUS")

        batch = active_twin.step_10_node_frame(
            dt_minutes=1.0,
            real_cgm_mmol=mmol_val,
            real_timestamp_iso=dt.isoformat(),
            real_trend_arrow=arrow if arrow != GlucoseTrendArrow.NOT_COMPUTABLE else None,
            real_record_source=RecordSource.LAN_WEBHOOK,
            real_sensor_serial=serial,
            tenant_id=tenant_id,
            project_id=project_id,
        )
        # Ensure NODE-01 explicitly carries PHYSICAL + LAN_WEBHOOK provenance
        batch[0].data_origin = DataOrigin.PHYSICAL
        batch[0].record_source = RecordSource.LAN_WEBHOOK
        batch[0].source_id = "LAN-XDRIP-JUGGLUCO-WEBHOOK"

        envelopes.append(
            {
                "envelope_type": "telemetry_batch",
                "payload": {"telemetry": [p.model_dump(mode="json") for p in batch]},
            }
        )
    return envelopes


@router.post("/entries")
async def receive_lan_cgm_entries(
    request: Request,
    db: Session = Depends(get_db),
    api_secret: Optional[str] = Header(default=None, alias="api-secret"),
):
    """Nightscout / xDrip+ / Juggluco compatible local LAN ingestion endpoint."""
    verify_lan_secret(api_secret)
    body = await request.json()
    envelopes = normalize_lan_cgm_entries(body)
    for env in envelopes:
        process_decoded_envelope(db, None, env)
    return {"status": "accepted", "batches_ingested": len(envelopes)}