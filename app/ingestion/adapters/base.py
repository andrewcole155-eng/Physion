# app/ingestion/adapters/base.py
import json
from abc import ABC, abstractmethod
from typing import List, Union
import pika

from app.ingestion.rabbitmq import get_rabbitmq_client
from app.models.telemetry import StandardizedObservation, TelemetryPayload
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.adapters.base")


class BaseTelemetryAdapter(ABC):
    """
    Manufacturer-independent abstract adapter unifying physical sensors (MQTT, REST,
    Modbus TCP, Serial UART) and mock hardware harnesses into the central ingestion queue.
    """

    def __init__(self, target_queue: str = "telemetry_queue", auto_connect: bool = True):
        self.target_queue = target_queue
        self.rmq_client = get_rabbitmq_client()
        if auto_connect:
            self._ensure_connection()

    def _ensure_connection(self):
        if (
            self.rmq_client.connection is None
            or self.rmq_client.connection.is_closed
            or self.rmq_client.channel is None
            or self.rmq_client.channel.is_closed
        ):
            self.rmq_client.connect()
            self.rmq_client.channel.queue_declare(queue=self.target_queue, durable=True)

    @abstractmethod
    def start(self):
        """Initiates connection to the external hardware or protocol endpoint."""

    @abstractmethod
    def stop(self):
        """Gracefully closes external protocol and broker connections."""

    @abstractmethod
    def normalize_payload(
        self, raw_data: dict
    ) -> Union[StandardizedObservation, List[StandardizedObservation], TelemetryPayload]:
        """Normalizes device-specific payloads into strict StandardizedObservation or TelemetryPayload schemas."""

    def publish_envelope(self, envelope_type: str, payload_dict: dict):
        """Publishes a typed envelope to RabbitMQ with automatic single-retry reconnection."""
        body = json.dumps({"envelope_type": envelope_type, "payload": payload_dict})
        for attempt in range(2):
            try:
                self._ensure_connection()
                self.rmq_client.channel.basic_publish(
                    exchange="",
                    routing_key=self.target_queue,
                    body=body,
                    properties=pika.BasicProperties(delivery_mode=2),
                )
                return
            except Exception as e:
                logger.warning(f"Publish attempt {attempt + 1} failed ({e}); reconnecting...")
                try:
                    self.rmq_client.close()
                except Exception:
                    pass
                if attempt == 1:
                    logger.error(f"Dropping telemetry envelope after reconnect failure: {e}")
                    raise

    def publish_to_pipeline(
        self, item: Union[StandardizedObservation, List[StandardizedObservation], TelemetryPayload]
    ):
        """Pushes normalized observations or legacy telemetry payloads into the ingestion queue."""
        if isinstance(item, list):
            for sub in item:
                self.publish_to_pipeline(sub)
        elif isinstance(item, StandardizedObservation):
            self.publish_envelope("observation", item.model_dump(mode="json"))
            logger.debug(f"Published physical/standardized observation {item.sensor_id} ({item.measurement_type.value})")
        elif isinstance(item, TelemetryPayload):
            self.publish_envelope("telemetry", item.model_dump(mode="json"))
            logger.debug(f"Published telemetry frame for node {item.node_id}")