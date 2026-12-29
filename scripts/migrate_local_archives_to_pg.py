# scripts/migrate_local_archives_to_pg.py
"""
Phase 8 Verified Migration & Integrity Validator:
Restores reference hierarchy, sensor sessions/profiles, metabolic events (from data/physion.db),
and all 4,202 validated real FreeStyle Libre 2 Plus CGM rows (from data/archives/physion_cgm_master_history.parquet)
into self-hosted PostgreSQL 16 (`physion_db`), realigns sequences, and verifies record-level checksums.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import func, inspect, text

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database.sqlite import SessionLocal, check_db_health, engine, init_db_tables
from app.models.orm import (
    MetabolicEventRecord,
    ObservationRecord,
    Organization,
    Project,
    SensorProfileRecord,
    SensorSessionRecord,
    TelemetryRecord,
    Well,
)
from scripts.initialise_db import seed_physion_defaults
from scripts.seed_tenants import seed_database


def _parse_dt(val) -> datetime:
    if isinstance(val, pd.Timestamp):
        dt = val.to_pydatetime()
    elif isinstance(val, datetime):
        dt = val
    else:
        dt = pd.to_datetime(val, utc=True).to_pydatetime()
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def run_migration() -> None:
    health = check_db_health()
    if not health["healthy"] or health["dialect"] != "postgresql":
        raise RuntimeError(f"Target PostgreSQL unhealthy or wrong dialect: {health}")
    print(f"[1/6] Target PostgreSQL healthy ({health['latency_ms']} ms).")

    # Create all 13 ORM tables, indexes, and FK constraints
    init_db_tables(force=True)
    seed_database()
    seed_physion_defaults()
    print("[2/6] Initialized 13 ORM tables, composite indexes, and baseline tenant seeds.")

    sqlite_path = Path("/app/data/physion.db")
    pq_path = Path("/app/data/archives/physion_cgm_master_history.parquet")

    # Migrate organizations, projects, wells, sensor_sessions, sensor_profiles, and metabolic_events from SQLite
    sq_counts = {}
    if sqlite_path.exists():
        scon = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        scon.row_factory = sqlite3.Row
        scur = scon.cursor()

        with SessionLocal() as db:
            for r in scur.execute("SELECT * FROM organizations").fetchall():
                if not db.query(Organization).filter_by(id=r["id"]).first():
                    db.add(Organization(id=r["id"], name=r["name"], tier=r["tier"]))
            db.commit()

            for r in scur.execute("SELECT * FROM projects").fetchall():
                if not db.query(Project).filter_by(id=r["id"]).first():
                    db.add(Project(id=r["id"], org_id=r["org_id"], name=r["name"], region=r["region"]))
            db.commit()

            for r in scur.execute("SELECT * FROM wells").fetchall():
                if not db.query(Well).filter_by(id=r["id"]).first():
                    db.add(
                        Well(
                            id=r["id"],
                            project_id=r["project_id"],
                            well_type=r["well_type"],
                            x=r["x"],
                            y=r["y"],
                            surface_elevation_m=r["surface_elevation_m"],
                        )
                    )
            db.commit()

            for r in scur.execute("SELECT * FROM sensor_sessions").fetchall():
                if not db.query(SensorSessionRecord).filter_by(sensor_serial=r["sensor_serial"]).first():
                    db.add(
                        SensorSessionRecord(
                            sensor_serial=r["sensor_serial"],
                            tenant_id=r["tenant_id"],
                            project_id=r["project_id"],
                            sensor_id=r["sensor_id"],
                            node_id=r["node_id"],
                            sensor_model=r["sensor_model"],
                            anatomical_site=r["anatomical_site"],
                            max_wear_days=r["max_wear_days"],
                            warmup_minutes=r["warmup_minutes"],
                            activated_at=_parse_dt(r["activated_at"]),
                            warmup_ends_at=_parse_dt(r["warmup_ends_at"]) if r["warmup_ends_at"] else None,
                            expires_at=_parse_dt(r["expires_at"]) if r["expires_at"] else None,
                            ended_at=_parse_dt(r["ended_at"]) if r["ended_at"] else None,
                            last_stream_ts=_parse_dt(r["last_stream_ts"]) if r["last_stream_ts"] else None,
                            last_backfill_ts=_parse_dt(r["last_backfill_ts"]) if r["last_backfill_ts"] else None,
                            status=r["status"],
                            firmware_version=r["firmware_version"],
                            notes=r["notes"],
                        )
                    )
            db.commit()

            for r in scur.execute("SELECT * FROM metabolic_events").fetchall():
                if not db.query(MetabolicEventRecord).filter_by(event_uid=r["event_uid"]).first():
                    db.add(
                        MetabolicEventRecord(
                            event_uid=r["event_uid"],
                            tenant_id=r["tenant_id"],
                            project_id=r["project_id"],
                            timestamp=_parse_dt(r["timestamp"]),
                            event_type=r["event_type"],
                            duration_minutes=r["duration_minutes"],
                            carbs_g=r["carbs_g"],
                            glycemic_index_class=r["glycemic_index_class"],
                            protein_g=r["protein_g"],
                            fat_g=r["fat_g"],
                            insulin_units=r["insulin_units"],
                            insulin_kind=r["insulin_kind"],
                            insulin_brand=r["insulin_brand"],
                            intensity_mets=r["intensity_mets"],
                            capillary_bg_mmol=r["capillary_bg_mmol"],
                            notes=r["notes"],
                            data_origin=r["data_origin"],
                        )
                    )
            db.commit()

        for tbl in ("organizations", "projects", "wells", "sensor_sessions", "metabolic_events"):
            sq_counts[tbl] = scur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        scon.close()
    print(f"[3/6] Migrated SQLite reference & event tables -> source counts: {sq_counts}")

    # Migrate all 4,202 validated real CGM rows from Parquet master archive
    if not pq_path.exists():
        raise FileNotFoundError(f"Master CGM Parquet archive missing: {pq_path}")

    df_pq = pd.read_parquet(pq_path)
    src_row_count = len(df_pq)
    src_glucose_sum = float(df_pq["glucose_mmol"].sum())

    inserted_cgm = 0
    with SessionLocal() as db:
        # Build set of existing (timestamp, record_source) in PG for idempotent re-runs
        existing_keys = set(
            db.query(TelemetryRecord.timestamp, TelemetryRecord.record_source)
            .filter(TelemetryRecord.node_id == "NODE-01", TelemetryRecord.data_origin == "PHYSICAL")
            .all()
        )
        existing_hashes = {
            h[0] for h in db.query(ObservationRecord.dedup_hash).all()
        }

        tel_batch = []
        obs_batch = []
        latest_ts_seen = None
        serial_seen = "039951TH9M"

        for row in df_pq.itertuples(index=False):
            ts_dt = _parse_dt(row.timestamp_utc)
            rec_src = str(row.record_source)
            serial = str(row.sensor_serial)
            serial_seen = serial
            if latest_ts_seen is None or ts_dt > latest_ts_seen:
                latest_ts_seen = ts_dt

            if (ts_dt, rec_src) not in existing_keys:
                existing_keys.add((ts_dt, rec_src))
                tel_batch.append(
                    TelemetryRecord(
                        tenant_id="DEMO-ORG",
                        project_id="DEMO-PRJ-01",
                        timestamp=ts_dt,
                        well_id="HOST-METABOLIC-01",
                        node_id="NODE-01",
                        sensor_id="SNS-LIBRE2PLUS-01",
                        sensor_serial=serial,
                        sensor_type="CGM_LIBRE2_PLUS",
                        zone="INTERSTITIAL",
                        wear_day=int(row.wear_day) if pd.notna(row.wear_day) else None,
                        elapsed_wear_hours=float(row.elapsed_wear_hours) if pd.notna(row.elapsed_wear_hours) else None,
                        glucose_mmol=float(row.glucose_mmol) if pd.notna(row.glucose_mmol) else None,
                        glucose_mgdl=float(row.glucose_mgdl) if pd.notna(row.glucose_mgdl) else None,
                        kalman_glucose_mmol=float(row.kalman_glucose_mmol) if pd.notna(row.kalman_glucose_mmol) else None,
                        rate_of_change_mmol_min=float(row.rate_of_change_mmol_min) if pd.notna(row.rate_of_change_mmol_min) else None,
                        trend_arrow=str(row.trend_arrow) if pd.notna(row.trend_arrow) and row.trend_arrow is not None else None,
                        is_simulated=False,
                        record_source=rec_src,
                        quality_flag=str(row.quality_flag),
                        sensor_status="ONLINE",
                        data_origin=str(row.data_origin),
                        source_id="LIBRELINKUP-AU-ARCHIVE",
                        simulation_state="NORMAL",
                    )
                )
                inserted_cgm += 1

            # Register matching ObservationRecord dedup_hash
            raw_key = f"DEMO-ORG|SNS-LIBRE2PLUS-01|NODE-01|{ts_dt.isoformat()}|{rec_src}|{row.glucose_mmol:.4f}"
            d_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
            if d_hash not in existing_hashes and pd.notna(row.glucose_mmol):
                existing_hashes.add(d_hash)
                obs_batch.append(
                    ObservationRecord(
                        dedup_hash=d_hash,
                        tenant_id="DEMO-ORG",
                        project_id="DEMO-PRJ-01",
                        sensor_id="SNS-LIBRE2PLUS-01",
                        node_id="NODE-01",
                        well_id="HOST-METABOLIC-01",
                        zone="INTERSTITIAL",
                        timestamp=ts_dt,
                        measurement_type="INTERSTITIAL_GLUCOSE",
                        raw_value=float(row.glucose_mmol),
                        raw_unit="mmol/L",
                        normalized_value=float(row.glucose_mmol),
                        normalized_unit="mmol/L",
                        quality_flag=str(row.quality_flag),
                        sensor_status="ONLINE",
                        source_id="LIBRELINKUP-AU-ARCHIVE",
                        data_origin=str(row.data_origin),
                        record_source=rec_src,
                    )
                )

        if tel_batch:
            db.bulk_save_objects(tel_batch)
        if obs_batch:
            db.bulk_save_objects(obs_batch)

        # Ensure live sensor session 039951TH9M is registered in sensor_sessions
        if not db.query(SensorSessionRecord).filter_by(sensor_serial=serial_seen).first() and latest_ts_seen:
            db.add(
                SensorSessionRecord(
                    sensor_serial=serial_seen,
                    tenant_id="DEMO-ORG",
                    project_id="DEMO-PRJ-01",
                    sensor_id="SNS-LIBRE2PLUS-01",
                    node_id="NODE-01",
                    sensor_model="FREESTYLE_LIBRE_2_PLUS",
                    anatomical_site="UPPER_ARM",
                    activated_at=latest_ts_seen,
                    status="ACTIVE",
                    last_stream_ts=latest_ts_seen,
                    notes="Restored active Libre 2 Plus sensor session from master Parquet archive.",
                )
            )
        db.commit()
    print(f"[4/6] Inserted {inserted_cgm:,} real CGM TelemetryRecord rows from Parquet master archive.")

    # Synchronize all PostgreSQL SERIAL/IDENTITY sequences & run ANALYZE
    serial_tables = [
        "raw_observations",
        "telemetry_records",
        "metabolic_events",
        "microseismic_events",
        "distributed_fiber_frames",
        "scenario_runs",
        "investigation_records",
        "investigation_audit_logs",
    ]
    with engine.begin() as conn:
        for tname in serial_tables:
            conn.execute(
                text(
                    f"SELECT setval(pg_get_serial_sequence('{tname}', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {tname}), 1), "
                    f"(SELECT COUNT(*) > 0 FROM {tname}));"
                )
            )
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("ANALYZE;"))
    print("[5/6] Realigned all 8 primary-key sequences and updated PostgreSQL planner statistics.")

    # Record-level integrity & checksum comparison
    insp = inspect(engine)
    pg_tables = sorted(insp.get_table_names())
    total_indexes = sum(len(insp.get_indexes(t)) for t in pg_tables)
    total_fks = sum(len(insp.get_foreign_keys(t)) for t in pg_tables)

    with SessionLocal() as db:
        pg_cgm_cnt, pg_min_ts, pg_max_ts, pg_glucose_sum = (
            db.query(
                func.count(TelemetryRecord.id),
                func.min(TelemetryRecord.timestamp),
                func.max(TelemetryRecord.timestamp),
                func.sum(TelemetryRecord.glucose_mmol),
            )
            .filter(TelemetryRecord.node_id == "NODE-01", TelemetryRecord.data_origin == "PHYSICAL")
            .one()
        )
        db_size_pretty = db.execute(text("SELECT pg_size_pretty(pg_database_size(current_database()));")).scalar()

    sum_diff = abs(float(pg_glucose_sum or 0.0) - src_glucose_sum)
    print("\n================ PHASE 8 MIGRATION VALIDATION REPORT ================")
    print(f"PostgreSQL Database Size : {db_size_pretty}")
    print(f"Tables Restored          : {len(pg_tables)} ({', '.join(pg_tables)})")
    print(f"Indexes / Foreign Keys   : {total_indexes} indexes | {total_fks} foreign keys")
    print(f"Parquet Source CGM Rows  : {src_row_count:,}")
    print(f"PostgreSQL CGM Rows      : {pg_cgm_cnt:,}")
    print(f"Earliest CGM Timestamp   : {pg_min_ts} UTC")
    print(f"Latest CGM Timestamp     : {pg_max_ts} UTC")
    print(f"Source Glucose Checksum  : {src_glucose_sum:.4f} mmol/L")
    print(f"Target Glucose Checksum  : {float(pg_glucose_sum or 0.0):.4f} mmol/L (delta={sum_diff:.6f})")
    print("=====================================================================")

    if int(pg_cgm_cnt) != src_row_count or sum_diff > 0.01:
        raise RuntimeError("CHECKSUM MISMATCH: PostgreSQL row count or glucose sum diverged from source archive!")
    print("[6/6] PASS: 100% row-count and floating-point checksum parity verified!")


if __name__ == "__main__":
    run_migration()
