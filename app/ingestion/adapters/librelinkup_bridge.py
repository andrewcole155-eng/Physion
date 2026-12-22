# app/ingestion/adapters/librelinkup_bridge.py
"""
Primary Live FreeStyle Libre 2 Plus Connector via LibreLinkUp Follower API.
- Handles regional redirects (e.g. AU -> https://api-au.libreview.io)
- Computes SHA-256 Account-Id header required by LLU API >= 4.10+
- Caches bearer JWT token & reconciles 1-minute live BLE ticks + 8-hour graphData backfill
- Publishes canonical JSON envelopes to MQTT (`physion/telemetry/real` & `sim`) or local DB
"""
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.config.settings import settings
from app.models.telemetry import (
    DataOrigin,
    GlucoseTrendArrow,
    MeasurementQuality,
    MeasurementType,
    RecordSource,
    StandardizedObservation,
)
from app.simulator.metabolic_simulator import CoupledMetabolicTwin
from app.utils.logging import setup_logger

logger = setup_logger("physion.ingestion.librelinkup")

REGIONAL_LLU_HOSTS: Dict[str, str] = {
    "au": "https://api-au.libreview.io",
    "ap": "https://api-ap.libreview.io",
    "eu": "https://api-eu.libreview.io",
    "eu2": "https://api-eu2.libreview.io",
    "us": "https://api-us.libreview.io",
    "ca": "https://api-ca.libreview.io",
    "de": "https://api-de.libreview.io",
    "fr": "https://api-fr.libreview.io",
    "jp": "https://api-jp.libreview.io",
    "global": "https://api.libreview.io",
}


def parse_llu_timestamp(raw_ts: str) -> str:
    """
    Parses Abbott LibreLinkUp FactoryTimestamp / Timestamp strings
    (typically 'M/D/YYYY h:mm:ss AM/PM' in UTC or ISO-8601) into canonical ISO-8601 UTC.
    """
    cleaned = raw_ts.strip()
    for fmt in (
        "%m/%d/%Y %I:%M:%S %p",
        "%d/%m/%Y %I:%M:%S %p",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except ValueError:
            continue
    dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return dt.isoformat()


class LibreLinkUpBridge:
    """
    60-second LibreLinkUp Follower polling client & MQTT/Twin publisher.
    Supports injected `http_transport` and `mqtt_publisher` callables for deterministic offline testing.
    """

    def __init__(
        self,
        email: Optional[str] = None,
        password: Optional[str] = None,
        region: Optional[str] = None,
        client_version: Optional[str] = None,
        product: Optional[str] = None,
        tenant_id: str = "DEMO-ORG",
        project_id: str = "DEMO-PRJ-01",
        twin: Optional[CoupledMetabolicTwin] = None,
        http_transport: Optional[Callable[[str, str, Dict[str, str], Optional[dict]], dict]] = None,
        mqtt_publisher: Optional[Callable[[str, dict], None]] = None,
    ):
        self.email = (email if email is not None else settings.LLU_EMAIL).strip()
        self.password = password if password is not None else settings.LLU_PASSWORD
        self.region = (region or settings.LLU_REGION or "au").lower()
        self.base_url = REGIONAL_LLU_HOSTS.get(self.region, REGIONAL_LLU_HOSTS["au"])
        self.client_version = client_version or settings.LLU_CLIENT_VERSION
        self.product = product or settings.LLU_PRODUCT
        self.tenant_id = tenant_id
        self.project_id = project_id

        self.twin = twin or CoupledMetabolicTwin()
        self._http_transport = http_transport or self._default_http_json
        self._mqtt_publisher = mqtt_publisher

        self.auth_token: Optional[str] = None
        self.token_expires_epoch: float = 0.0
        self.account_id_hash: Optional[str] = None
        self.patient_id: Optional[str] = None
        self._seen_backfill_hashes: set[str] = set()

    def _build_headers(self) -> Dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "version": self.client_version,
            "product": self.product,
            "Cache-Control": "no-cache",
        }
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if self.account_id_hash:
            headers["Account-Id"] = self.account_id_hash
        return headers

    @staticmethod
    def _default_http_json(
        method: str, url: str, headers: Dict[str, str], body: Optional[dict] = None
    ) -> dict:
        raw_data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=raw_data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def authenticate(self) -> str:
        """Logs into LibreLinkUp, automatically following AU/APAC regional redirects."""
        if self.auth_token and time.time() < (self.token_expires_epoch - 120):
            return self.auth_token

        if not self.email or not self.password:
            raise ValueError("LibreLinkUp credentials (LLU_EMAIL / LLU_PASSWORD) are not configured.")

        payload = {"email": self.email, "password": self.password}
        resp = self._http_transport("POST", f"{self.base_url}/llu/auth/login", self._build_headers(), payload)
        data = resp.get("data") or {}

        # Follow regional redirect (e.g., global -> au / ap)
        if data.get("redirect") and data.get("region"):
            new_region = str(data["region"]).lower()
            self.region = new_region
            self.base_url = REGIONAL_LLU_HOSTS.get(new_region, f"https://api-{new_region}.libreview.io")
            logger.info(f"Following LibreLinkUp regional redirect to {new_region} ({self.base_url})")
            resp = self._http_transport("POST", f"{self.base_url}/llu/auth/login", self._build_headers(), payload)
            data = resp.get("data") or {}

        ticket = data.get("authTicket") or {}
        token = ticket.get("token")
        if not token:
            raise RuntimeError(f"LibreLinkUp login did not return an authTicket (status={resp.get('status')}).")

        self.auth_token = token
        self.token_expires_epoch = float(ticket.get("expires") or (time.time() + 3600))
        user_id = str((data.get("user") or {}).get("id") or "")
        if user_id:
            self.account_id_hash = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        return token

    def resolve_patient_connection(self) -> str:
        """Resolves the primary followed patientId on the LibreLinkUp account."""
        self.authenticate()
        if self.patient_id:
            return self.patient_id

        resp = self._http_transport("GET", f"{self.base_url}/llu/connections", self._build_headers(), None)
        connections = resp.get("data") or []
        if not connections:
            raise RuntimeError("No active LibreLinkUp Follower connections found on this account.")

        self.patient_id = str(connections[0]["patientId"])
        return self.patient_id

    @staticmethod
    def _extract_glucose_item_to_observation(
        item: dict,
        sensor_serial: str,
        record_source: RecordSource,
        tenant_id: str,
        project_id: str,
    ) -> Tuple[StandardizedObservation, GlucoseTrendArrow]:
        """Normalizes a single LibreLinkUp glucoseMeasurement or graphData item."""
        raw_ts = item.get("FactoryTimestamp") or item.get("Timestamp")
        ts_iso = parse_llu_timestamp(raw_ts)

        # Prefer ValueInMgPerDl when present for exact integer preservation, fallback to mmol/L Value
        mgdl_val = item.get("ValueInMgPerDl")
        mmol_val = item.get("Value")
        is_low = bool(item.get("isLow"))
        is_high = bool(item.get("isHigh"))

        if mgdl_val is not None:
            val, unit = float(mgdl_val), "mg/dL"
        elif mmol_val is not None:
            val, unit = float(mmol_val), "mmol/L"
        else:
            raise ValueError("LibreLinkUp glucose item contained neither ValueInMgPerDl nor Value.")

        quality = MeasurementQuality.VALID
        if is_low and (mgdl_val is not None and float(mgdl_val) < 40.0):
            quality = MeasurementQuality.OUT_OF_RANGE_LO
        elif is_high and (mgdl_val is not None and float(mgdl_val) > 500.0):
            quality = MeasurementQuality.OUT_OF_RANGE_HI

        arrow = GlucoseTrendArrow.from_libre_code(item.get("TrendArrow"))

        obs = StandardizedObservation(
            sensor_id="SNS-LIBRE2PLUS-01",
            sensor_serial=sensor_serial,
            node_id="NODE-01",
            well_id="HOST-METABOLIC-01",
            zone="INTERSTITIAL",
            timestamp=ts_iso,
            measurement_type=MeasurementType.GLUCOSE_ISF,
            value=val,
            unit=unit,
            quality=quality,
            source_id="LIBRELINKUP-FOLLOWER-API",
            data_origin=DataOrigin.PHYSICAL,
            record_source=record_source,
            tenant_id=tenant_id,
            project_id=project_id,
        )
        return obs, arrow

    def parse_graph_response(self, graph_response: dict) -> dict:
        """
        Parses `/llu/connections/{patientId}/graph` JSON into:
          - `sensor_metadata`: serial, activation epoch, elapsed wear hours
          - `backfill_observations`: 8-hour `graphData` StandardizedObservations
          - `live_observation`: latest 1-minute `glucoseMeasurement` StandardizedObservation
          - `hybrid_10_node_batch`: coupled 10-node TelemetryPayload list (`1 Real + 9 Sim`)
        """
        data = graph_response.get("data") or {}
        conn = data.get("connection") or {}
        sensor_info = conn.get("sensor") or (data.get("activeSensors") or [{}])[0].get("sensor") or {}

        sensor_serial = str(sensor_info.get("sn") or "LIBRE2PLUS-UNKNOWN")
        activation_epoch = sensor_info.get("a")

        backfill_obs: List[StandardizedObservation] = []
        for g_item in data.get("graphData") or []:
            try:
                b_obs, _ = self._extract_glucose_item_to_observation(
                    g_item,
                    sensor_serial=sensor_serial,
                    record_source=RecordSource.BACKFILL_HISTORIC,
                    tenant_id=self.tenant_id,
                    project_id=self.project_id,
                )
                d_hash = b_obs.compute_dedup_hash()
                if d_hash not in self._seen_backfill_hashes:
                    self._seen_backfill_hashes.add(d_hash)
                    backfill_obs.append(b_obs)
            except Exception as e:
                logger.debug(f"Skipped malformed graphData backfill point: {e}")

        live_item = conn.get("glucoseMeasurement") or conn.get("glucoseItem")
        live_obs: Optional[StandardizedObservation] = None
        hybrid_batch = []

        if live_item:
            live_obs, live_arrow = self._extract_glucose_item_to_observation(
                live_item,
                sensor_serial=sensor_serial,
                record_source=RecordSource.LIVE_1M_STREAM,
                tenant_id=self.tenant_id,
                project_id=self.project_id,
            )
            live_dt = datetime.fromisoformat(live_obs.timestamp)
            if activation_epoch:
                act_dt = datetime.fromtimestamp(float(activation_epoch), tz=timezone.utc)
                self.twin.elapsed_wear_hours = max(0.1, (live_dt - act_dt).total_seconds() / 3600.0)

            live_mmol = (
                round(live_obs.value / 18.0182, 3)
                if live_obs.unit.lower() == "mg/dl"
                else round(live_obs.value, 3)
            )
            hybrid_batch = self.twin.step_10_node_frame(
                dt_minutes=1.0,
                real_cgm_mmol=live_mmol,
                real_timestamp_iso=live_obs.timestamp,
                real_trend_arrow=live_arrow if live_arrow != GlucoseTrendArrow.NOT_COMPUTABLE else None,
                real_record_source=RecordSource.LIVE_1M_STREAM,
                real_sensor_serial=sensor_serial,
                tenant_id=self.tenant_id,
                project_id=self.project_id,
            )

        return {
            "sensor_serial": sensor_serial,
            "activation_epoch": activation_epoch,
            "live_observation": live_obs,
            "backfill_observations": backfill_obs,
            "hybrid_10_node_batch": hybrid_batch,
        }

    def poll_once(self) -> dict:
        """Executes one authenticated LibreLinkUp graph poll and dispatches MQTT envelopes if configured."""
        pid = self.resolve_patient_connection()
        resp = self._http_transport(
            "GET", f"{self.base_url}/llu/connections/{pid}/graph", self._build_headers(), None
        )
        parsed = self.parse_graph_response(resp)

        if self._mqtt_publisher is not None:
            for b_obs in parsed["backfill_observations"]:
                self._mqtt_publisher(
                    settings.MQTT_TOPIC_REAL,
                    {"envelope_type": "observation", "payload": b_obs.model_dump(mode="json")},
                )
            if parsed["hybrid_10_node_batch"]:
                real_node = [p.model_dump(mode="json") for p in parsed["hybrid_10_node_batch"] if p.node_id == "NODE-01"]
                sim_nodes = [p.model_dump(mode="json") for p in parsed["hybrid_10_node_batch"] if p.node_id != "NODE-01"]
                self._mqtt_publisher(
                    settings.MQTT_TOPIC_REAL,
                    {"envelope_type": "telemetry_batch", "payload": {"telemetry": real_node}},
                )
                self._mqtt_publisher(
                    settings.MQTT_TOPIC_SIM,
                    {"envelope_type": "telemetry_batch", "payload": {"telemetry": sim_nodes}},
                )
        return parsed