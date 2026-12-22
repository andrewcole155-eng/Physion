# app/database/archiver.py
"""
Permanent Historical Archive & Daily Snapshot Manager for Physion.
Ensures every 1-minute BLE tick and 15-minute backfill point polled from LibreLinkUp
is permanently retained in `data/physion.db` AND snapshotted once per AEST calendar day
to `data/archives/` (SQLite online backup + Parquet/CSV columnar snapshot).
"""
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.models.orm import MetabolicEventRecord, ObservationRecord, TelemetryRecord
from app.utils.logging import setup_logger

logger = setup_logger("physion.database.archiver")


def get_historical_vault_stats(db: Session, tenant_id: str = "DEMO-ORG") -> Dict[str, object]:
    """Returns total permanent row counts and earliest-to-latest date span in `data/physion.db`."""
    cgm_q = db.query(
        func.count(TelemetryRecord.id),
        func.min(TelemetryRecord.timestamp),
        func.max(TelemetryRecord.timestamp),
    ).filter(
        TelemetryRecord.tenant_id == tenant_id,
        TelemetryRecord.node_id == "NODE-01",
        TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]),
    )
    cgm_count, min_ts, max_ts = cgm_q.one()
    raw_obs_count = db.query(func.count(ObservationRecord.id)).filter_by(tenant_id=tenant_id).scalar() or 0
    events_count = db.query(func.count(MetabolicEventRecord.id)).filter_by(tenant_id=tenant_id).scalar() or 0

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
    Creates an atomic daily SQLite backup + columnar Parquet (or compressed CSV fallback)
    archive of all real CGM and insulin/meal history once per AEST day.
    """
    out_dir = Path(archive_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aest_now = datetime.now(timezone.utc) + timedelta(hours=10)
    date_tag = aest_now.strftime("%Y%m%d")
    sqlite_backup_path = out_dir / f"physion_vault_{date_tag}.db"

    if sqlite_backup_path.exists() and not force:
        return None  # Today's snapshot already sealed

    # 1. Atomic online SQLite backup (safe even while WAL writes are active)
    if settings.DATABASE_URL.startswith("sqlite:///"):
        src_path = settings.DATABASE_URL.replace("sqlite:///", "", 1)
        if os.path.exists(src_path):
            src_conn = sqlite3.connect(src_path)
            dst_conn = sqlite3.connect(str(sqlite_backup_path))
            with dst_conn:
                src_conn.backup(dst_conn)
            dst_conn.close()
            src_conn.close()

    # 2. Export real CGM history to Apache Parquet (falling back to .csv.gz if pyarrow isn't installed)
    rows = (
        db.query(TelemetryRecord)
        .filter(
            TelemetryRecord.tenant_id == tenant_id,
            TelemetryRecord.node_id == "NODE-01",
            TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]),
        )
        .order_by(TelemetryRecord.timestamp.asc())
        .all()
    )
    if rows:
        df = pd.DataFrame(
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
                for r in rows
            ]
        )
        parquet_path = out_dir / "physion_cgm_master_history.parquet"
        try:
            df.to_parquet(parquet_path, index=False)
            saved_tabular = str(parquet_path)
        except Exception:
            csv_gz_path = out_dir / "physion_cgm_master_history.csv.gz"
            df.to_csv(csv_gz_path, index=False, compression="gzip")
            saved_tabular = str(csv_gz_path)
        logger.info(f"Sealed daily historical archive -> {sqlite_backup_path} & {saved_tabular}")
        return saved_tabular

    return str(sqlite_backup_path)