# app/database/archiver.py
"""
Permanent Historical Archive & Daily Snapshot Manager for Physion
(PostgreSQL 16 & SQLite Dual-Dialect Compatible).

Ensures every 1-minute BLE tick, 15-minute backfill point, and logged meal/insulin event
is snapshotted strictly ONCE per Brisbane AEST calendar day to `data/archives/`
(Parquet/CSV columnar master snapshots + daily seal manifest, plus SQLite backup when on SQLite).
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.database.sqlite import RESOLVED_DATABASE_URL, is_sqlite
from app.models.orm import MetabolicEventRecord, ObservationRecord, TelemetryRecord
from app.utils.logging import setup_logger

logger = setup_logger("physion.database.archiver")


def get_historical_vault_stats(db: Session, tenant_id: str = "DEMO-ORG") -> Dict[str, object]:
    """Returns total permanent row counts and earliest-to-latest date span in the active relational vault."""
    cgm_q = db.query(
        func.count(TelemetryRecord.id),
        func.min(TelemetryRecord.timestamp),
        func.max(TelemetryRecord.timestamp),
    ).filter(
        or_(TelemetryRecord.tenant_id == tenant_id, TelemetryRecord.tenant_id.is_(None)),
        TelemetryRecord.node_id == "NODE-01",
        TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]),
    )
    cgm_count, min_ts, max_ts = cgm_q.one()
    raw_obs_count = (
        db.query(func.count(ObservationRecord.id))
        .filter(or_(ObservationRecord.tenant_id == tenant_id, ObservationRecord.tenant_id.is_(None)))
        .scalar()
        or 0
    )
    events_count = (
        db.query(func.count(MetabolicEventRecord.id))
        .filter(or_(MetabolicEventRecord.tenant_id == tenant_id, MetabolicEventRecord.tenant_id.is_(None)))
        .scalar()
        or 0
    )

    span_days = 0.0
    if min_ts and max_ts:
        span_days = round(max(0.0, (max_ts - min_ts).total_seconds() / 86400.0), 2)

    return {
        "real_cgm_records": int(cgm_count or 0),
        "raw_observations_total": int(raw_obs_count),
        "metabolic_events_total": int(events_count),
        "earliest_utc": min_ts.isoformat() if min_ts else None,
        "latest_utc": max_ts.isoformat() if max_ts else None,
        "archived_span_days": span_days,
    }


def export_daily_historical_snapshot(
    db: Session,
    archive_dir: str = "data/archives",
    tenant_id: str = "DEMO-ORG",
    force: bool = False,
) -> Optional[str]:
    """
    Creates an atomic once-per-AEST-day historical snapshot of all real CGM telemetry AND
    all logged MetabolicEventRecord rows (meals & insulin) to `data/archives/`.
    Uses a dialect-agnostic daily seal manifest so PostgreSQL never re-runs full-table
    exports on every 60-second poller tick.
    """
    out_dir = Path(archive_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aest_now = datetime.now(timezone.utc) + timedelta(hours=10)
    date_tag = aest_now.strftime("%Y%m%d")
    seal_manifest_path = out_dir / f"physion_daily_seal_{date_tag}.json"
    sqlite_backup_path = out_dir / f"physion_vault_{date_tag}.db"

    if not force and (seal_manifest_path.exists() or sqlite_backup_path.exists()):
        return None  # Today's AEST snapshot is already sealed

    # 1. Optional atomic online SQLite backup when running in local SQLite mode
    if is_sqlite and RESOLVED_DATABASE_URL.startswith("sqlite:///"):
        src_path = RESOLVED_DATABASE_URL.replace("sqlite:///", "", 1)
        if os.path.exists(src_path):
            src_conn = sqlite3.connect(src_path)
            dst_conn = sqlite3.connect(str(sqlite_backup_path))
            with dst_conn:
                src_conn.backup(dst_conn)
            dst_conn.close()
            src_conn.close()

    # 2. Export real NODE-01 CGM history to Apache Parquet (or .csv.gz fallback)
    cgm_rows = (
        db.query(TelemetryRecord)
        .filter(
            or_(TelemetryRecord.tenant_id == tenant_id, TelemetryRecord.tenant_id.is_(None)),
            TelemetryRecord.node_id == "NODE-01",
            TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]),
        )
        .order_by(TelemetryRecord.timestamp.asc())
        .all()
    )
    saved_cgm_path: Optional[str] = None
    if cgm_rows:
        df_cgm = pd.DataFrame(
            [
                {
                    "timestamp_utc": r.timestamp,
                    "sensor_serial": r.sensor_serial,
                    "wear_day": r.wear_day,
                    "elapsed_wear_hours": r.elapsed_wear_hours,
                    "glucose_mmol": r.glucose_mmol,
                    "glucose_mgdl": r.glucose_mgdl,
                    "kalman_glucose_mmol": r.kalman_glucose_mmol,
                    "rate_of_change_mmol_min": r.rate_of_change_mmol_min,
                    "trend_arrow": r.trend_arrow,
                    "record_source": r.record_source,
                    "data_origin": r.data_origin,
                    "quality_flag": r.quality_flag,
                }
                for r in cgm_rows
            ]
        )
        parquet_path = out_dir / "physion_cgm_master_history.parquet"
        try:
            df_cgm.to_parquet(parquet_path, index=False)
            saved_cgm_path = str(parquet_path)
        except Exception:
            csv_gz_path = out_dir / "physion_cgm_master_history.csv.gz"
            df_cgm.to_csv(csv_gz_path, index=False, compression="gzip")
            saved_cgm_path = str(csv_gz_path)

    # 3. Export all logged Meal & Insulin events (`MetabolicEventRecord`) to Parquet/CSV
    ev_rows = (
        db.query(MetabolicEventRecord)
        .filter(or_(MetabolicEventRecord.tenant_id == tenant_id, MetabolicEventRecord.tenant_id.is_(None)))
        .order_by(MetabolicEventRecord.timestamp.asc())
        .all()
    )
    saved_events_path: Optional[str] = None
    if ev_rows:
        df_ev = pd.DataFrame(
            [
                {
                    "event_uid": e.event_uid,
                    "tenant_id": e.tenant_id,
                    "project_id": e.project_id,
                    "timestamp_utc": e.timestamp,
                    "event_type": e.event_type,
                    "duration_minutes": e.duration_minutes,
                    "carbs_g": e.carbs_g,
                    "glycemic_index_class": e.glycemic_index_class,
                    "protein_g": e.protein_g,
                    "fat_g": e.fat_g,
                    "insulin_units": e.insulin_units,
                    "insulin_kind": e.insulin_kind,
                    "insulin_brand": e.insulin_brand,
                    "intensity_mets": e.intensity_mets,
                    "capillary_bg_mmol": e.capillary_bg_mmol,
                    "notes": e.notes,
                    "data_origin": e.data_origin,
                }
                for e in ev_rows
            ]
        )
        ev_pq = out_dir / "physion_metabolic_events_master.parquet"
        try:
            df_ev.to_parquet(ev_pq, index=False)
            saved_events_path = str(ev_pq)
        except Exception:
            ev_csv = out_dir / "physion_metabolic_events_master.csv.gz"
            df_ev.to_csv(ev_csv, index=False, compression="gzip")
            saved_events_path = str(ev_csv)

    # 4. Write daily seal manifest so poller skips redundant exports until tomorrow AEST
    manifest = {
        "sealed_date_aest": date_tag,
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dialect": "sqlite" if is_sqlite else "postgresql",
        "cgm_rows_archived": len(cgm_rows),
        "metabolic_events_archived": len(ev_rows),
        "cgm_archive_file": saved_cgm_path,
        "events_archive_file": saved_events_path,
    }
    seal_manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info(
        f"Sealed daily historical archive ({date_tag}): "
        f"{len(cgm_rows)} CGM rows, {len(ev_rows)} metabolic events -> {seal_manifest_path}"
    )
    return saved_cgm_path or str(seal_manifest_path)
