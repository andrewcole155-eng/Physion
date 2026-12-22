# app/ingestion/adapters/libreview_importer.py
"""
Batch Historical Importer for Abbott LibreView CSV Exports (AU mmol/L & International mg/dL).
Parses LibreView preamble headers, Record Types 0/1 (historic & scan glucose) and
Record Types 4/5 (logged insulin & meal carbohydrates), populating raw_observations,
telemetry_records, sensor_sessions, and metabolic_events idempotently.
"""
import csv
import hashlib
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

from sqlalchemy.orm import Session

from app.ingestion.consumer import process_decoded_envelope
from app.models.orm import SensorSessionRecord
from app.models.telemetry import (
    DataOrigin,
    MeasurementType,
    MetabolicEventPayload,
    RecordSource,
    StandardizedObservation,
)


def _parse_libreview_datetime(raw_ts: str, tz_offset_hours: int = 10) -> str:
    """
    Parses Australian ('DD-MM-YYYY HH:MM' / 'DD/MM/YYYY HH:MM') and US/ISO LibreView timestamps.
    Defaults naive local timestamps to AEST (UTC+10, Australia/Brisbane) and converts to UTC ISO.
    """
    cleaned = raw_ts.strip()
    local_tz = timezone(timedelta(hours=tz_offset_hours))
    for fmt in (
        "%d-%m-%Y %H:%M",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%m-%d-%Y %I:%M %p",
        "%m/%d/%Y %I:%M %p",
    ):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=local_tz)
            return dt.astimezone(timezone.utc).isoformat()
        except ValueError:
            continue
    dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    dt = dt.replace(tzinfo=local_tz) if dt.tzinfo is None else dt
    return dt.astimezone(timezone.utc).isoformat()


def import_libreview_csv(
    db: Session,
    csv_source: Union[str, Path, io.TextIOBase],
    tenant_id: str = "DEMO-ORG",
    project_id: str = "DEMO-PRJ-01",
    tz_offset_hours: int = 10,
) -> Dict[str, int]:
    """
    Imports a LibreView CSV file or string buffer into SQLite/PostgreSQL.
    Returns counts of imported glucose observations, skipped duplicates, and metabolic events.
    """
    if isinstance(csv_source, Path):
        text_content = csv_source.read_text(encoding="utf-8-sig")
    elif hasattr(csv_source, "read"):
        text_content = csv_source.read()
    else:
        path_candidate = Path(str(csv_source))
        if "\n" not in str(csv_source) and path_candidate.exists():
            text_content = path_candidate.read_text(encoding="utf-8-sig")
        else:
            text_content = str(csv_source)

    lines = [ln for ln in text_content.splitlines() if ln.strip()]
    header_idx = 0
    for idx, ln in enumerate(lines[:10]):
        if "Device Timestamp" in ln and "Record Type" in ln:
            header_idx = idx
            break

    reader = csv.DictReader(lines[header_idx:])
    stats = {"glucose_imported": 0, "duplicates_skipped": 0, "events_imported": 0, "sensors_registered": 0}
    seen_serials: Dict[str, datetime] = {}

    rows = list(reader)
    for row in rows:
        serial = (row.get("Serial Number") or "LIBREVIEW-CSV-SENSOR").strip()
        raw_ts = (row.get("Device Timestamp") or "").strip()
        rec_type = (row.get("Record Type") or "").strip()
        if not raw_ts or not rec_type:
            continue

        ts_iso = _parse_libreview_datetime(raw_ts, tz_offset_hours=tz_offset_hours)
        ts_dt = datetime.fromisoformat(ts_iso)
        if serial not in seen_serials or ts_dt < seen_serials[serial]:
            seen_serials[serial] = ts_dt

        # 1. Glucose rows (Record Type 0 = Historic 15m/5m, Record Type 1 = Scan/1m)
        if rec_type in ("0", "1"):
            val_str: Optional[str] = None
            unit = "mmol/L"
            for col_name, col_unit in (
                ("Historic Glucose mmol/L", "mmol/L"),
                ("Scan Glucose mmol/L", "mmol/L"),
                ("Historic Glucose mg/dL", "mg/dL"),
                ("Scan Glucose mg/dL", "mg/dL"),
            ):
                candidate = (row.get(col_name) or "").strip()
                if candidate:
                    val_str = candidate
                    unit = col_unit
                    break

            if not val_str:
                continue

            obs = StandardizedObservation(
                sensor_id="SNS-LIBRE2PLUS-01",
                sensor_serial=serial,
                node_id="NODE-01",
                well_id="HOST-METABOLIC-01",
                zone="INTERSTITIAL",
                timestamp=ts_iso,
                measurement_type=MeasurementType.GLUCOSE_ISF,
                value=float(val_str),
                unit=unit,
                source_id="LIBREVIEW-CSV-IMPORTER",
                data_origin=DataOrigin.HISTORICAL_IMPORT,
                record_source=RecordSource.CSV_IMPORT,
                tenant_id=tenant_id,
                project_id=project_id,
            )
            before_count = stats["glucose_imported"]
            # Use ingest_standardized_observation via process_decoded_envelope
            from app.ingestion.consumer import ingest_standardized_observation

            inserted = ingest_standardized_observation(db, obs.model_dump(mode="json"))
            if inserted:
                stats["glucose_imported"] += 1
            else:
                stats["duplicates_skipped"] += 1

        # 2. Meal Carbohydrate & Insulin Annotation rows (Record Types 4, 5, 6)
        elif rec_type in ("4", "5", "6"):
            carbs_str = (row.get("Carbohydrates (grams)") or row.get("Carbohydrates (servings)") or "").strip()
            rapid_str = (row.get("Rapid-Acting Insulin (units)") or "").strip()
            basal_str = (row.get("Long-Acting Insulin (units)") or "").strip()
            notes_str = (row.get("Notes") or "").strip()

            if carbs_str:
                uid = "CSV-MEAL-" + hashlib.sha1(f"{serial}|{ts_iso}|{carbs_str}".encode()).hexdigest()[:14]
                ev = MetabolicEventPayload(
                    event_uid=uid,
                    timestamp=ts_iso,
                    event_type="MEAL",
                    carbs_g=float(carbs_str),
                    notes=notes_str or "Imported from LibreView CSV",
                    data_origin=DataOrigin.HISTORICAL_IMPORT,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )
                process_decoded_envelope(db, None, {"envelope_type": "metabolic_event", "payload": ev.model_dump(mode="json")})
                stats["events_imported"] += 1

            if rapid_str or basal_str:
                u_val = float(rapid_str) if rapid_str else float(basal_str)
                kind = "RAPID" if rapid_str else "BASAL"
                uid = "CSV-INS-" + hashlib.sha1(f"{serial}|{ts_iso}|{kind}|{u_val}".encode()).hexdigest()[:14]
                ev = MetabolicEventPayload(
                    event_uid=uid,
                    timestamp=ts_iso,
                    event_type="INSULIN_LOG",
                    insulin_units=u_val,
                    insulin_kind=kind,
                    notes=notes_str or "Imported from LibreView CSV",
                    data_origin=DataOrigin.HISTORICAL_IMPORT,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )
                process_decoded_envelope(db, None, {"envelope_type": "metabolic_event", "payload": ev.model_dump(mode="json")})
                stats["events_imported"] += 1

    # Register any discovered physical sensor serials in sensor_sessions
    for serial, first_seen in seen_serials.items():
        if not db.query(SensorSessionRecord).filter_by(sensor_serial=serial).first():
            db.add(
                SensorSessionRecord(
                    sensor_serial=serial,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    activated_at=first_seen,
                    warmup_ends_at=first_seen + timedelta(minutes=60),
                    expires_at=first_seen + timedelta(days=15),
                    status="HISTORICAL_IMPORT",
                    notes="Auto-registered from LibreView CSV export.",
                )
            )
            stats["sensors_registered"] += 1

    db.commit()
    return stats