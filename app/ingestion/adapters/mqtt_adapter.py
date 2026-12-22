# app/ingestion/adapters/mqtt_adapter.py
import json
import os
from datetime import datetime, timezone
from typing import List, Optional, Union

import paho.mqtt.client as mqtt

from app.ingestion.adapters.base import BaseTelemetryAdapter
from app.models.telemetry import (
    DataOrigin,
    MeasurementQuality,
    MeasurementType,
    RecordSource,
    SensorOperationalStatus,
    StandardizedObservation,
)
from app.utils.logging import setup_logger

logger = setup_logger("physion.adapters.mqtt")


class MQTTAdapter(BaseTelemetryAdapter):
    """
    Hardware-independent MQTT v5 ingestion bridge for Physion (`physion/telemetry/real` & `sim`),
    supporting LibreLinkUp bridge envelopes, local wearable gateways, and compact IoT payloads.
    """

    def __init__(
        self,
        broker_url: Optional[str] = None,
        port: Optional[int] = None,
        topic: str = "physion/telemetry/#",
        username: Optional[str] = None,
        password: Optional[str] = None,
        auto_connect_rmq: bool = True,
    ):
        super().__init__(auto_connect=auto_connect_rmq)
        self.broker_url = broker_url or os.getenv("MQTT_BROKER_HOST", "")
        self.port = int(port or os.getenv("MQTT_BROKER_PORT", "1883"))
        self.topic = topic

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="Physion_MQTT_Bridge")
        if username or os.getenv("MQTT_USERNAME"):
            self.client.username_pw_set(
                username or os.getenv("MQTT_USERNAME"),
                password or os.getenv("MQTT_PASSWORD"),
            )
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            logger.info(f"Connected to MQTT Broker at {self.broker_url}:{self.port}")
            self.client.subscribe(self.topic)
            logger.info(f"Subscribed to telemetry topic: {self.topic}")
        else:
            logger.error(f"MQTT Broker connection failed with code: {reason_code}")

    def _on_message(self, client, userdata, msg):
        try:
            raw_data = json.loads(msg.payload.decode("utf-8"))
            # Canonical Physion envelopes (telemetry_batch, observation, metabolic_event) forward directly
            if isinstance(raw_data, dict) and raw_data.get("envelope_type") in (
                "telemetry_batch",
                "observation",
                "metabolic_event",
            ):
                if self.rmq_client:
                    self.rmq_client.publish(queue_name="telemetry_queue", message=raw_data)
                return

            normalized = self.normalize_payload(raw_data)
            self.publish_to_pipeline(normalized)
        except json.JSONDecodeError:
            logger.warning(f"Rejected malformed JSON on MQTT topic {msg.topic}")
        except Exception as e:
            logger.error(f"Rejected invalid MQTT telemetry on {msg.topic}: {e}")

    def normalize_payload(
        self, raw_data: dict
    ) -> Union[StandardizedObservation, List[StandardizedObservation]]:
        """
        Parses canonical StandardizedObservation JSON or compact physiological / bridge sensor payloads
        (e.g. {"sensor_id": "SNS-LIBRE2PLUS-01", "node_id": "NODE-01", "glucose_mmol": 5.8}).
        """
        ts = raw_data.get("timestamp") or raw_data.get("time") or datetime.now(timezone.utc).isoformat()
        sensor_id = raw_data.get("sensor_id")
        if not sensor_id:
            raise ValueError("Hardware payload missing required 'sensor_id'.")

        node_id = raw_data.get("node_id", "NODE-01" if "LIBRE" in sensor_id.upper() else sensor_id)
        well_id = raw_data.get("well_id") or raw_data.get("well") or (
            "HOST-METABOLIC-01" if node_id.startswith("NODE-") else node_id.split("-")[0]
        )
        zone = raw_data.get(
            "zone",
            "INTERSTITIAL"
            if node_id.startswith("NODE-")
            else ("SURFACE" if "SURF" in node_id or "CO2" in node_id else "RESERVOIR"),
        )
        origin_raw = raw_data.get("data_origin", DataOrigin.PHYSICAL.value)
        data_origin = DataOrigin(origin_raw)
        rec_src = RecordSource(
            raw_data.get(
                "record_source",
                RecordSource.LIVE_1M_STREAM.value
                if data_origin == DataOrigin.PHYSICAL
                else RecordSource.SIMULATED.value,
            )
        )
        source_id = raw_data.get("source_id", f"MQTT-{sensor_id}")
        sensor_serial = raw_data.get("sensor_serial")
        tenant_id = raw_data.get("tenant_id", "DEMO-ORG")
        project_id = raw_data.get("project_id", "DEMO-PRJ-01")

        if "measurement_type" in raw_data and "value" in raw_data:
            return StandardizedObservation(
                sensor_id=sensor_id,
                sensor_serial=sensor_serial,
                node_id=node_id,
                well_id=well_id,
                zone=zone,
                timestamp=ts,
                measurement_type=MeasurementType(raw_data["measurement_type"]),
                value=float(raw_data["value"]),
                unit=str(raw_data.get("unit", CANONICAL_FALLBACK_UNIT(raw_data["measurement_type"]))),
                uncertainty=float(raw_data.get("uncertainty", 0.0)),
                quality=MeasurementQuality(raw_data.get("quality", "VALID")),
                sensor_status=SensorOperationalStatus(raw_data.get("sensor_status", "ONLINE")),
                source_id=source_id,
                data_origin=data_origin,
                record_source=rec_src,
                tenant_id=tenant_id,
                project_id=project_id,
            )

        key_mapping = [
            # Physion physiological channels
            ("glucose_mmol", MeasurementType.GLUCOSE_ISF, "mmol/L"),
            ("glucose_mgdl", MeasurementType.GLUCOSE_ISF, "mg/dL"),
            ("sgv", MeasurementType.GLUCOSE_ISF, "mg/dL"),
            ("plasma_bg_est_mmol", MeasurementType.GLUCOSE_PLASMA_EST, "mmol/L"),
            ("carb_absorption_g_min", MeasurementType.CARB_ABSORPTION, "g/min"),
            ("active_insulin_u", MeasurementType.ACTIVE_INSULIN, "U"),
            ("heart_rate_bpm", MeasurementType.HEART_RATE, "bpm"),
            ("hrv_rmssd_ms", MeasurementType.HRV_RMSSD, "ms"),
            ("activity_mets", MeasurementType.ACTIVITY_METS, "MET"),
            ("sleep_debt_score", MeasurementType.SLEEP_DEBT, "score"),
            ("cortisol_stress_index", MeasurementType.CORTISOL_INDEX, "index"),
            ("skin_temp_c", MeasurementType.SKIN_TEMPERATURE, "C"),
            ("hydration_index", MeasurementType.HYDRATION_INDEX, "index"),
            ("sensor_drift_score", MeasurementType.SENSOR_DRIFT, "score"),
            ("compression_pressure_index", MeasurementType.COMPRESSION_PRESSURE, "index"),
            # Legacy bridge channels
            ("co2_ppm", MeasurementType.CO2_CONCENTRATION, "ppm"),
            ("co2_pct", MeasurementType.CO2_CONCENTRATION, "%vol"),
            ("co2_flux", MeasurementType.CO2_FLUX, "umol/m2/s"),
            ("pressure_psi", MeasurementType.PRESSURE, "psi"),
            ("pressure_mpa", MeasurementType.PRESSURE, "MPa"),
            ("pressure_bar", MeasurementType.PRESSURE, "bar"),
            ("p_val", MeasurementType.PRESSURE, raw_data.get("p_unit", "psi")),
            ("temp_c", MeasurementType.TEMPERATURE, "C"),
            ("t_val", MeasurementType.TEMPERATURE, raw_data.get("t_unit", "C")),
            ("dissolved_co2_mg_l", MeasurementType.DISSOLVED_CO2, "mg/L"),
            ("ph", MeasurementType.PH, "pH"),
            ("conductivity_us_cm", MeasurementType.CONDUCTIVITY, "uS/cm"),
            ("seismic_db", MeasurementType.SEISMIC_NOISE, "dB"),
            ("s_val", MeasurementType.SEISMIC_NOISE, "dB"),
        ]

        observations: List[StandardizedObservation] = []
        for field_key, m_type, default_unit in key_mapping:
            if field_key in raw_data and raw_data[field_key] is not None:
                observations.append(
                    StandardizedObservation(
                        sensor_id=sensor_id,
                        sensor_serial=sensor_serial,
                        node_id=node_id,
                        well_id=well_id,
                        zone=zone,
                        timestamp=ts,
                        measurement_type=m_type,
                        value=float(raw_data[field_key]),
                        unit=str(default_unit),
                        uncertainty=float(raw_data.get("uncertainty", 0.0)),
                        source_id=source_id,
                        data_origin=data_origin,
                        record_source=rec_src,
                        tenant_id=tenant_id,
                        project_id=project_id,
                    )
                )

        if not observations:
            raise ValueError(f"No recognized physical measurement channels in MQTT payload for {sensor_id}")

        return observations

    def start(self):
        if not self.broker_url:
            logger.info("MQTT_BROKER_HOST not configured; MQTT bridge standing by in idle readiness mode.")
            return
        logger.info(f"Starting Physion MQTT Bridge -> {self.broker_url}:{self.port}")
        self.client.connect(self.broker_url, self.port, 60)
        self.client.loop_start()

    def stop(self):
        logger.info("Stopping Physion MQTT Bridge...")
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass
        if self.rmq_client:
            self.rmq_client.close()


def CANONICAL_FALLBACK_UNIT(m_type_str: str) -> str:
    from app.ingestion.normalizer import CANONICAL_UNITS

    return CANONICAL_UNITS[MeasurementType(m_type_str)]