# scripts/run_mqtt_bridge.py
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ingestion.adapters.mqtt_adapter import MQTTAdapter
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.mqtt_bridge_runner")

if __name__ == "__main__":
    broker_host = os.getenv("MQTT_BROKER_HOST", "").strip()
    topic = os.getenv("MQTT_TOPIC", "ccs_mrv/telemetry/#")
    adapter = MQTTAdapter(broker_url=broker_host, topic=topic, auto_connect_rmq=bool(broker_host))

    try:
        adapter.start()
        if broker_host:
            logger.info(f"MQTT Hardware Bridge active on {broker_host} ({topic}).")
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        adapter.stop()
        logger.info("MQTT Bridge terminated.")