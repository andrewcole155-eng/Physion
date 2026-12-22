# scripts/run_librelinkup_poller.py
"""
Standalone 60-Second Live Poller & Permanent Historical Archiver for FreeStyle Libre 2 Plus.
Persists every 8-hour backfill point and 1-minute live tick permanently in `data/physion.db`
(preventing LibreLinkUp's 12-24h rolling deletion from losing yesterday's data) and seals
a daily backup snapshot into `data/archives/`.
NON-CLINICAL PERSONAL TELEMETRY & EDA RESEARCH ONLY.
"""
import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import paho.mqtt.client as mqtt
from sqlalchemy import desc

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config.settings import settings
from app.database.archiver import export_daily_historical_snapshot, get_historical_vault_stats
from app.database.sqlite import SessionLocal, init_db_tables
from app.ingestion.adapters.librelinkup_bridge import LibreLinkUpBridge
from app.ingestion.consumer import process_decoded_envelope
from app.models.orm import SensorSessionRecord, TelemetryRecord
from app.simulator.metabolic_profiles import seed_physion_profiles_to_db
from app.utils.logging import setup_logger

logger = setup_logger("physion.live_poller")
_running = True


def _handle_stop(signum, frame):
    global _running
    logger.info("Shutdown signal received; stopping Libre 2 Plus poller cleanly...")
    _running = False


def _upsert_physical_sensor_session(
    db,
    sensor_serial: str,
    activation_epoch: Optional[float],
    latest_ts_iso: Optional[str],
    tenant_id: str = "DEMO-ORG",
    project_id: str = "DEMO-PRJ-01",
) -> None:
    if not sensor_serial or sensor_serial == "LIBRE2PLUS-UNKNOWN":
        return

    now_utc = datetime.now(timezone.utc)
    act_dt = (
        datetime.fromtimestamp(float(activation_epoch), tz=timezone.utc)
        if activation_epoch
        else now_utc - timedelta(days=1)
    )
    rec = db.query(SensorSessionRecord).filter_by(sensor_serial=sensor_serial).first()
    if rec is None:
        rec = SensorSessionRecord(
            sensor_serial=sensor_serial,
            tenant_id=tenant_id,
            project_id=project_id,
            sensor_id="SNS-LIBRE2PLUS-01",
            node_id="NODE-01",
            sensor_model="FREESTYLE_LIBRE_2_PLUS",
            activated_at=act_dt,
            warmup_ends_at=act_dt + timedelta(minutes=60),
            expires_at=act_dt + timedelta(days=15),
            status="ACTIVE",
            notes="Auto-discovered live FreeStyle Libre 2 Plus session via LibreLinkUp.",
        )
        db.add(rec)

    if latest_ts_iso:
        rec.last_stream_ts = datetime.fromisoformat(latest_ts_iso)
    rec.status = "ACTIVE"
    db.commit()


def build_optional_mqtt_publisher():
    host = settings.MQTT_BROKER_HOST.strip()
    if not host:
        return None, None

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="Physion_Libre2Plus_LivePoller")
    client.connect(host, settings.MQTT_BROKER_PORT, 60)
    client.loop_start()
    logger.info(f"Connected optional MQTT publisher -> {host}:{settings.MQTT_BROKER_PORT}")

    def _publish(topic: str, envelope: dict) -> None:
        client.publish(topic, json.dumps(envelope), qos=1)

    return client, _publish


def run_poller(once: bool = False, interval_seconds: int = 60) -> None:
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    init_db_tables()
    with SessionLocal() as db:
        seed_physion_profiles_to_db(db)
        vault = get_historical_vault_stats(db)
        logger.info(
            f"Permanent SQLite Vault active (`data/physion.db`): "
            f"{vault['real_cgm_records']} real CGM readings across {vault['archived_span_days']} days."
        )

    mqtt_client, mqtt_pub = build_optional_mqtt_publisher()
    bridge = LibreLinkUpBridge(mqtt_publisher=mqtt_pub)

    backoff_s = 5
    last_live_dedup: Optional[str] = None

    logger.info(
        f"Starting FreeStyle Libre 2 Plus poller (region={bridge.region.upper()}, "
        f"cadence={interval_seconds}s, one_shot={once})..."
    )

    try:
        while _running:
            cycle_start = time.monotonic()
            try:
                parsed = bridge.poll_once()
                serial = parsed["sensor_serial"]
                backfills = parsed["backfill_observations"]
                live_obs = parsed["live_observation"]
                hybrid_batch = parsed["hybrid_10_node_batch"]

                with SessionLocal() as db:
                    bf_saved = 0
                    for b_obs in backfills:
                        process_decoded_envelope(
                            db,
                            None,
                            {"envelope_type": "observation", "payload": b_obs.model_dump(mode="json")},
                        )
                        bf_saved += 1

                    if live_obs is not None:
                        cur_hash = live_obs.compute_dedup_hash()
                        if cur_hash != last_live_dedup:
                            process_decoded_envelope(
                                db,
                                None,
                                {"envelope_type": "observation", "payload": live_obs.model_dump(mode="json")},
                            )
                            coupled_only = [
                                p.model_dump(mode="json")
                                for p in hybrid_batch
                                if p.node_id != "NODE-01"
                            ]
                            if coupled_only:
                                process_decoded_envelope(
                                    db,
                                    None,
                                    {"envelope_type": "telemetry_batch", "payload": {"telemetry": coupled_only}},
                                )

                            node1_payload = next((p for p in hybrid_batch if p.node_id == "NODE-01"), None)
                            if node1_payload is not None:
                                latest_row = (
                                    db.query(TelemetryRecord)
                                    .filter_by(node_id="NODE-01", data_origin="PHYSICAL")
                                    .order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id))
                                    .first()
                                )
                                if latest_row is not None:
                                    latest_row.wear_day = node1_payload.wear_day
                                    latest_row.elapsed_wear_hours = node1_payload.elapsed_wear_hours
                                    if node1_payload.trend_arrow:
                                        latest_row.trend_arrow = node1_payload.trend_arrow.value
                                    db.commit()

                                _upsert_physical_sensor_session(
                                    db,
                                    sensor_serial=serial,
                                    activation_epoch=parsed["activation_epoch"],
                                    latest_ts_iso=live_obs.timestamp,
                                )
                                vault = get_historical_vault_stats(db)
                                g_str = (
                                    f"{node1_payload.glucose_mmol:.2f} mmol/L ({node1_payload.glucose_mgdl:.0f} mg/dL)"
                                    if node1_payload.glucose_mmol is not None
                                    else f"NON-NUMERIC ({node1_payload.quality_flag.value})"
                                )
                                logger.info(
                                    f"[LIVE {serial}] {g_str} | "
                                    f"Arrow={node1_payload.trend_arrow.value if node1_payload.trend_arrow else 'N/A'} | "
                                    f"Kalman RoC={(node1_payload.rate_of_change_mmol_min or 0.0):+.3f}/min | "
                                    f"Day {node1_payload.wear_day}/15 | +{bf_saved} backfill | "
                                    f"Vault={vault['real_cgm_records']} pts ({vault['archived_span_days']}d)"
                                )
                            last_live_dedup = cur_hash

                    # Seal once-per-day backup + Parquet master archive automatically
                    export_daily_historical_snapshot(db)

                backoff_s = 5

            except Exception as exc:
                logger.error(f"LibreLinkUp poll failed: {exc} (retrying in {backoff_s}s)")
                if once:
                    raise
                time.sleep(backoff_s)
                backoff_s = min(300, backoff_s * 2)
                continue

            if once:
                break

            elapsed = time.monotonic() - cycle_start
            sleep_for = max(1.0, interval_seconds - elapsed)
            for _ in range(int(sleep_for)):
                if not _running:
                    break
                time.sleep(1.0)
    finally:
        if mqtt_client is not None:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live FreeStyle Libre 2 Plus Poller & Historical Archiver")
    parser.add_argument("--once", action="store_true", help="Poll once (sync 8h backfill + live tick) and exit.")
    parser.add_argument(
        "--interval",
        type=int,
        default=settings.LLU_POLL_INTERVAL_SECONDS,
        help="Polling interval in seconds (default: 60).",
    )
    args = parser.parse_args()
    run_poller(once=args.once, interval_seconds=args.interval)