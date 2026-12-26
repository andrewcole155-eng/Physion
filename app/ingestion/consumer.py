# app/ingestion/consumer.py
import json
import os
import sys
from datetime import datetime

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.anomaly.baseline import AnomalyDetector
from app.anomaly.risk import RiskEngine
from app.database.neo4j_client import get_neo4j_driver
from app.database.sqlite import SessionLocal, init_db_tables
from app.graph.topology import update_dynamic_stresses
from app.ingestion.normalizer import (
    normalize_and_validate_observation,
    project_observation_to_telemetry_payload,
)
from app.ingestion.rabbitmq import get_rabbitmq_client
from app.models.orm import (
    DistributedFiberRecord,
    MetabolicEventRecord,
    MicroseismicEventRecord,
    ObservationRecord,
    SensorProfileRecord,
    TelemetryRecord,
)
from app.models.telemetry import (
    DistributedFiberPayload,
    MetabolicEventPayload,
    MicroseismicEventPayload,
    StandardizedObservation,
    TelemetryPayload,
)
from app.simulator.sensor_profiles import seed_sensor_profiles_to_db
from app.utils.logging import setup_logger

logger = setup_logger("physion.consumer")
QUEUE_NAME = "telemetry_queue"


def _enum_str(val):
    if val is None:
        return None
    return val.value if hasattr(val, "value") else str(val)


def _persist_telemetry_payload(db: Session, payload: TelemetryPayload) -> TelemetryRecord:
    ts = datetime.fromisoformat(payload.timestamp.replace("Z", "+00:00"))
    rec_src = _enum_str(payload.record_source)
    origin_str = _enum_str(payload.data_origin)

    # Guard physical NODE-01 CGM rows against duplicate timestamp+source insertion across backfill overlaps
    if payload.node_id == "NODE-01" and origin_str in ("PHYSICAL", "HISTORICAL_IMPORT"):
        existing_tel = (
            db.query(TelemetryRecord)
            .filter(
                TelemetryRecord.tenant_id == payload.tenant_id,
                TelemetryRecord.node_id == "NODE-01",
                TelemetryRecord.record_source == rec_src,
                TelemetryRecord.timestamp == ts,
            )
            .first()
        )
        if existing_tel is not None:
            return existing_tel

    rec = TelemetryRecord(
        tenant_id=payload.tenant_id,
        project_id=payload.project_id,
        timestamp=ts,
        well_id=payload.well_id,
        node_id=payload.node_id,
        sensor_id=payload.sensor_id,
        sensor_serial=payload.sensor_serial,
        sensor_type=payload.sensor_type,
        zone=payload.zone,
        wear_day=payload.wear_day,
        elapsed_wear_hours=payload.elapsed_wear_hours,
        glucose_mmol=payload.glucose_mmol,
        glucose_mgdl=payload.glucose_mgdl,
        kalman_glucose_mmol=payload.kalman_glucose_mmol,
        rate_of_change_mmol_min=payload.rate_of_change_mmol_min,
        trend_arrow=_enum_str(payload.trend_arrow),
        plasma_bg_est_mmol=payload.plasma_bg_est_mmol,
        carb_absorption_g_min=payload.carb_absorption_g_min,
        novorapid_iob_u=payload.novorapid_iob_u,
        toujeo_basal_u_hr=payload.toujeo_basal_u_hr,
        levemir_basal_u_hr=payload.levemir_basal_u_hr,
        active_insulin_u=payload.active_insulin_u,
        heart_rate_bpm=payload.heart_rate_bpm,
        hrv_rmssd_ms=payload.hrv_rmssd_ms,
        activity_mets=payload.activity_mets,
        steps_per_min=payload.steps_per_min,
        active_zone_min=payload.active_zone_min,
        spo2_pct=payload.spo2_pct,
        breathing_rate_brpm=payload.breathing_rate_brpm,
        skin_temp_delta_c=payload.skin_temp_delta_c,
        sleep_stage_code=payload.sleep_stage_code,
        sleep_debt_score=payload.sleep_debt_score,
        skin_temp_c=payload.skin_temp_c,
        hydration_index=payload.hydration_index,
        circadian_sin=payload.circadian_sin,
        circadian_cos=payload.circadian_cos,
        cortisol_stress_index=payload.cortisol_stress_index,
        sensor_drift_score=payload.sensor_drift_score,
        compression_pressure_index=payload.compression_pressure_index,
        pressure_psi=payload.pressure_psi,
        temperature_c=payload.temperature_c,
        seismic_noise_db=payload.seismic_noise_db,
        injection_rate_tpd=payload.injection_rate_tpd,
        co2_concentration_ppm=payload.co2_concentration_ppm,
        co2_flux_umol_m2_s=payload.co2_flux_umol_m2_s,
        dissolved_co2_mg_l=payload.dissolved_co2_mg_l,
        aquifer_ph=payload.aquifer_ph,
        conductivity_us_cm=payload.conductivity_us_cm,
        depth_m=payload.depth_m,
        x=payload.x,
        y=payload.y,
        z=payload.z,
        is_simulated=bool(payload.is_simulated),
        record_source=rec_src,
        measurement_uncertainty=payload.measurement_uncertainty,
        quality_flag=_enum_str(payload.quality_flag),
        sensor_status=_enum_str(payload.sensor_status),
        data_origin=origin_str,
        source_id=payload.source_id,
        simulation_state=payload.simulation_state,
    )
    db.add(rec)
    return rec


def _persist_metabolic_event(db: Session, mep: MetabolicEventPayload) -> None:
    if not db.query(MetabolicEventRecord.id).filter_by(event_uid=mep.event_uid).first():
        db.add(
            MetabolicEventRecord(
                event_uid=mep.event_uid,
                tenant_id=mep.tenant_id,
                project_id=mep.project_id,
                timestamp=datetime.fromisoformat(mep.timestamp.replace("Z", "+00:00")),
                event_type=mep.event_type,
                duration_minutes=mep.duration_minutes,
                carbs_g=mep.carbs_g,
                glycemic_index_class=mep.glycemic_index_class,
                protein_g=mep.protein_g,
                fat_g=mep.fat_g,
                insulin_units=mep.insulin_units,
                insulin_kind=mep.insulin_kind,
                insulin_brand=mep.insulin_brand,
                intensity_mets=mep.intensity_mets,
                capillary_bg_mmol=mep.capillary_bg_mmol,
                notes=mep.notes,
                data_origin=mep.data_origin.value,
            )
        )


def ingest_standardized_observation(db: Session, raw_obs_dict: dict) -> bool:
    obs = StandardizedObservation(**raw_obs_dict)
    profile = (
        db.query(SensorProfileRecord)
        .filter(SensorProfileRecord.sensor_id == obs.sensor_id)
        .first()
    )
    r_min = profile.range_min if profile else None
    r_max = profile.range_max if profile else None

    validated_obs, norm_val, norm_unit = normalize_and_validate_observation(obs, r_min, r_max)
    dedup_hash = validated_obs.compute_dedup_hash()

    existing = db.query(ObservationRecord.id).filter_by(dedup_hash=dedup_hash).first()
    if existing:
        return False

    ts = datetime.fromisoformat(validated_obs.timestamp.replace("Z", "+00:00"))
    obs_rec = ObservationRecord(
        dedup_hash=dedup_hash,
        tenant_id=validated_obs.tenant_id,
        project_id=validated_obs.project_id,
        sensor_id=validated_obs.sensor_id,
        node_id=validated_obs.node_id,
        well_id=validated_obs.well_id,
        zone=validated_obs.zone,
        timestamp=ts,
        measurement_type=validated_obs.measurement_type.value,
        raw_value=obs.value,
        raw_unit=obs.unit,
        normalized_value=norm_val,
        normalized_unit=norm_unit,
        uncertainty=validated_obs.uncertainty,
        quality_flag=validated_obs.quality.value,
        sensor_status=validated_obs.sensor_status.value,
        source_id=validated_obs.source_id,
        data_origin=validated_obs.data_origin.value,
        record_source=validated_obs.record_source.value,
        scenario_tag=validated_obs.scenario_tag,
    )
    db.add(obs_rec)

    px = profile.x if profile else 0.0
    py = profile.y if profile else 0.0
    pz = profile.z if profile else 0.0
    s_tech = profile.sensor_technology if profile else "EXTERNAL_PHYSICAL_SENSOR"

    projected = project_observation_to_telemetry_payload(
        validated_obs, norm_val, x=px, y=py, z=pz, sensor_type=s_tech
    )
    _persist_telemetry_payload(db, projected)
    return True


def _safe_commit(db: Session) -> bool:
    """Commits cleanly on PostgreSQL & SQLite, rolling back cleanly if a concurrent unique constraint fires."""
    try:
        db.commit()
        return True
    except IntegrityError:
        db.rollback()
        logger.debug("Skipped duplicate envelope record on PostgreSQL/SQLite IntegrityError.")
        return False


def process_decoded_envelope(db: Session, neo4j_driver, raw_json: dict):
    envelope_type = raw_json.get("envelope_type")
    tenant_id = "DEMO-ORG"
    project_id = "DEMO-PRJ-01"

    if envelope_type == "telemetry_batch":
        bundle = raw_json["payload"]
        for item in bundle.get("telemetry", []):
            tp = TelemetryPayload(**item)
            tenant_id = tp.tenant_id
            project_id = tp.project_id
            _persist_telemetry_payload(db, tp)
            if tp.node_id == "OW-03-RES-NODE" and tp.pressure_psi is not None and neo4j_driver is not None:
                try:
                    update_dynamic_stresses(neo4j_driver, tp.node_id, tp.pressure_psi)
                except Exception as ge:
                    logger.debug(f"Dynamic stress update skipped: {ge}")

        for me_item in bundle.get("metabolic_events", []):
            _persist_metabolic_event(db, MetabolicEventPayload(**me_item))

        for ms_item in bundle.get("microseismic", []):
            mp = MicroseismicEventPayload(**ms_item)
            if not db.query(MicroseismicEventRecord.id).filter_by(event_uid=mp.event_uid).first():
                db.add(
                    MicroseismicEventRecord(
                        event_uid=mp.event_uid,
                        tenant_id=mp.tenant_id,
                        project_id=mp.project_id,
                        timestamp=datetime.fromisoformat(mp.timestamp.replace("Z", "+00:00")),
                        array_id=mp.array_id,
                        magnitude_mw=mp.magnitude_mw,
                        hypocenter_x=mp.hypocenter_x,
                        hypocenter_y=mp.hypocenter_y,
                        hypocenter_z=mp.hypocenter_z,
                        location_uncertainty_m=mp.location_uncertainty_m,
                        associated_structure=mp.associated_structure,
                        event_cluster_rate_per_min=mp.event_cluster_rate_per_min,
                        data_origin=mp.data_origin.value,
                    )
                )

        for fb_item in bundle.get("fiber", []):
            fp = DistributedFiberPayload(**fb_item)
            db.add(
                DistributedFiberRecord(
                    tenant_id=fp.tenant_id,
                    project_id=fp.project_id,
                    timestamp=datetime.fromisoformat(fp.timestamp.replace("Z", "+00:00")),
                    fiber_id=fp.fiber_id,
                    well_id=fp.well_id,
                    modality=fp.modality,
                    unit=fp.unit,
                    spatial_resolution_m=fp.spatial_resolution_m,
                    depths_m_json=fp.depths_m,
                    values_json=fp.values,
                    max_anomaly_depth_m=fp.max_anomaly_depth_m,
                    max_deviation=fp.max_deviation,
                    data_origin=fp.data_origin.value,
                )
            )
        _safe_commit(db)

    elif envelope_type == "metabolic_event":
        _persist_metabolic_event(db, MetabolicEventPayload(**raw_json["payload"]))
        _safe_commit(db)
        return

    elif envelope_type == "observation":
        obs_dict = raw_json["payload"]
        tenant_id = obs_dict.get("tenant_id", "DEMO-ORG")
        project_id = obs_dict.get("project_id", "DEMO-PRJ-01")
        inserted = ingest_standardized_observation(db, obs_dict)
        if not inserted:
            return
        if not _safe_commit(db):
            return

    else:
        payload_dict = raw_json["payload"] if envelope_type == "telemetry" else raw_json
        tp = TelemetryPayload(**payload_dict)
        tenant_id = tp.tenant_id
        project_id = tp.project_id
        _persist_telemetry_payload(db, tp)
        _safe_commit(db)

    if neo4j_driver is not None:
        detector = AnomalyDetector(db, tenant_id=tenant_id)
        anomalies = detector.detect_anomalies()
        risk_engine = RiskEngine(neo4j_driver, db)
        risk_engine.evaluate_and_record_risk(
            anomalies=anomalies,
            tenant_id=tenant_id,
            project_id=project_id,
        )


def get_message_processor(neo4j_driver):
    def process_message(ch, method, properties, body):
        db = SessionLocal()
        try:
            data = json.loads(body)
            process_decoded_envelope(db, neo4j_driver, data)
            ch.basic_ack(delivery_tag=method.delivery_tag)
        except IntegrityError:
            db.rollback()
            ch.basic_ack(delivery_tag=method.delivery_tag)
        except Exception as e:
            db.rollback()
            logger.error(f"Rejected malformed/invalid message: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
        finally:
            db.close()

    return process_message


def main():
    init_db_tables()
    with SessionLocal() as seed_db:
        try:
            seed_sensor_profiles_to_db(seed_db)
        except Exception:
            seed_db.rollback()

    rmq_client = get_rabbitmq_client()
    neo4j_driver = get_neo4j_driver()

    try:
        rmq_client.connect()
        rmq_client.channel.queue_declare(queue=QUEUE_NAME, durable=True)
        rmq_client.channel.basic_qos(prefetch_count=25)
        rmq_client.channel.basic_consume(
            queue=QUEUE_NAME,
            on_message_callback=get_message_processor(neo4j_driver),
        )
        logger.info("Started Physion 8-Node Telemetry Consumer.")
        rmq_client.channel.start_consuming()
    except KeyboardInterrupt:
        logger.info("Consumer stopped by operator.")
    finally:
        rmq_client.close()
        neo4j_driver.close()


if __name__ == "__main__":
    main()
