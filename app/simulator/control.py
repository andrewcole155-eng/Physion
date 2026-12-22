# app/simulator/control.py
import json
import os
from typing import Optional
import pika
from app.ingestion.rabbitmq import get_rabbitmq_client
from app.simulator.scenarios import SCENARIO_CATALOG
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.simulator.control")

CONTROL_QUEUE = "simulator_control_queue"
STATUS_FILE_PATH = "data/sim_status.json"


def publish_simulator_command(command: dict) -> bool:
    """Publishes a non-blocking control command (scenario, speed, pause, resume, reset) to ccs_simulator."""
    client = get_rabbitmq_client()
    try:
        client.connect()
        client.channel.queue_declare(queue=CONTROL_QUEUE, durable=False)
        client.channel.basic_publish(
            exchange="",
            routing_key=CONTROL_QUEUE,
            body=json.dumps(command),
            properties=pika.BasicProperties(delivery_mode=1),
        )
        return True
    except Exception as e:
        logger.error(f"Failed to send command to simulator queue: {e}")
        return False
    finally:
        client.close()


def write_simulator_status_snapshot(status_dict: dict):
    try:
        os.makedirs(os.path.dirname(STATUS_FILE_PATH), exist_ok=True)
        tmp_path = f"{STATUS_FILE_PATH}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(status_dict, f)
        os.replace(tmp_path, STATUS_FILE_PATH)
    except Exception as e:
        logger.debug(f"Could not write simulator status snapshot: {e}")


def read_simulator_status_snapshot() -> Optional[dict]:
    if not os.path.exists(STATUS_FILE_PATH):
        return {
            "status": "unknown",
            "available_scenarios": SCENARIO_CATALOG,
        }
    try:
        with open(STATUS_FILE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "status": "unknown",
            "available_scenarios": SCENARIO_CATALOG,
        }