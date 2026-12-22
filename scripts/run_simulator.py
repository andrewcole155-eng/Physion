# scripts/run_simulator.py
import json
import os
import sys
import threading
import time
import pika

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config.settings import settings
from app.ingestion.rabbitmq import get_rabbitmq_client
from app.simulator.control import CONTROL_QUEUE, write_simulator_status_snapshot
from app.simulator.generator import ReservoirSimulator
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.simulator")
QUEUE_NAME = "telemetry_queue"


def apply_control_command(simulator: ReservoirSimulator, cmd_data: dict):
    action = cmd_data.get("action", "").upper()
    if action == "PAUSE":
        simulator.pause()
        logger.info("Simulation PAUSED via control interface.")
    elif action == "RESUME":
        simulator.resume()
        logger.info("Simulation RESUMED via control interface.")
    elif action == "SET_SPEED":
        simulator.set_speed(float(cmd_data.get("speed_multiplier", 1.0)))
        logger.info(f"Simulation speed set to {simulator.speed_multiplier}x.")
    elif action == "RESET":
        seed = cmd_data.get("seed", simulator.seed)
        simulator.reset_simulation(seed=int(seed))
        from app.anomaly.baseline import invalidate_baseline_cache
        invalidate_baseline_cache()
        logger.info(f"Simulation RESET cleanly with deterministic seed={simulator.seed}.")
    elif action == "ACTIVATE_SCENARIO":
        key = simulator.activate_scenario(
            scenario_type=cmd_data["scenario_type"],
            severity=float(cmd_data.get("severity", 1.0)),
            target_node_id=cmd_data.get("target_node_id"),
            fault_mode=cmd_data.get("fault_mode", "FLATLINE"),
            duration_s=cmd_data.get("duration_s"),
            clear_existing=bool(cmd_data.get("clear_existing", False)),
        )
        logger.warning(f"Activated Scenario: {key} (severity={cmd_data.get('severity', 1.0)})")
    elif action == "DEACTIVATE_SCENARIO":
        simulator.deactivate_scenario(cmd_data["scenario_key"])
        logger.info(f"Deactivated Scenario: {cmd_data['scenario_key']}")
    elif action == "CLEAR_SCENARIOS":
        simulator.clear_scenarios()
        logger.info("Cleared all active scenarios -> NORMAL_INJECTION.")


def keyboard_listener(simulator: ReservoirSimulator):
    print("\n--- CCS DIGITAL TWIN TERMINAL CONTROLS ---")
    print("[N] Normal Injection       [L] Fault F-01 Leakage")
    print("[C] Caprock Breach         [G] Groundwater CO2 Intrusion")
    print("[E] Surface Weather Noise  [I] Injection Step-Up (+60%)")
    print("[S] Injection Shut-In      [R] Calibration Drift (OW-02)")
    print("[F] Sensor Flatline (OW-03)[X] Sensor EMI Noise (OW-03)")
    print("[D] Comms Outage (OW-03)   [P] Pause / Resume")
    print("------------------------------------------\n")

    while True:
        try:
            cmd = input().strip().upper()
            if cmd == "N":
                simulator.reset_normal()
            elif cmd == "L":
                simulator.trigger_leak()
            elif cmd == "C":
                simulator.activate_scenario("CAPROCK_BREACH", severity=1.0, clear_existing=True)
            elif cmd == "G":
                simulator.activate_scenario("GROUNDWATER_ANOMALY", severity=1.0, clear_existing=True)
            elif cmd == "E":
                simulator.activate_scenario("ENVIRONMENTAL_INTERFERENCE", severity=1.0, clear_existing=True)
            elif cmd == "I":
                simulator.activate_scenario("INJECTION_INCREASE", severity=1.0, clear_existing=True)
            elif cmd == "S":
                simulator.activate_scenario("INJECTION_SHUTDOWN", severity=1.0, clear_existing=True)
            elif cmd == "R":
                simulator.activate_scenario("SENSOR_DRIFT", severity=1.0, target_node_id="OW-02-RES-NODE", clear_existing=True)
            elif cmd == "F":
                simulator.trigger_sensor_flatline()
            elif cmd == "X":
                simulator.trigger_sensor_noise()
            elif cmd == "D":
                simulator.trigger_sensor_dropout()
            elif cmd == "P":
                if simulator.is_paused:
                    simulator.resume()
                else:
                    simulator.pause()
        except (KeyboardInterrupt, EOFError):
            break


def drain_control_queue(channel, simulator: ReservoirSimulator):
    while True:
        method_frame, _, body = channel.basic_get(queue=CONTROL_QUEUE, auto_ack=True)
        if not method_frame:
            break
        try:
            cmd_data = json.loads(body.decode("utf-8"))
            apply_control_command(simulator, cmd_data)
        except Exception as e:
            logger.error(f"Invalid control command ignored: {e}")


def main():
    simulator = ReservoirSimulator(
        seed=settings.SIMULATION_RANDOM_SEED,
        speed_multiplier=settings.SIMULATION_SPEED_MULTIPLIER,
        include_multi_zone_nodes=True,
    )
    rmq_client = get_rabbitmq_client()

    try:
        rmq_client.connect()
        rmq_client.channel.queue_declare(queue=QUEUE_NAME, durable=True)
        rmq_client.channel.queue_declare(queue=CONTROL_QUEUE, durable=False)
    except Exception as e:
        logger.error(f"Failed to connect simulator to RabbitMQ: {e}")
        sys.exit(1)

    if sys.stdin and sys.stdin.isatty():
        threading.Thread(target=keyboard_listener, args=(simulator,), daemon=True).start()

    logger.info("Started Deterministic Multi-Zone CCS Simulator.")
    tick_counter = 0

    try:
        while True:
            drain_control_queue(rmq_client.channel, simulator)

            batch = simulator.generate_telemetry_batch(base_dt_seconds=settings.SIMULATION_INTERVAL_SECONDS)
            if batch:
                tick_counter += 1
                # Include fiber profiles every 3 ticks to keep SQLite compact and responsive
                include_fiber = (tick_counter % 3 == 1)
                envelope = {
                    "envelope_type": "telemetry_batch",
                    "payload": {
                        "telemetry": [p.model_dump(mode="json") for p in batch],
                        "microseismic": [m.model_dump(mode="json") for m in simulator.latest_microseismic_events],
                        "fiber": (
                            [f.model_dump(mode="json") for f in simulator.latest_fiber_frames]
                            if include_fiber
                            else []
                        ),
                    },
                }
                rmq_client.channel.basic_publish(
                    exchange="",
                    routing_key=QUEUE_NAME,
                    body=json.dumps(envelope),
                    properties=pika.BasicProperties(delivery_mode=2),
                )

            write_simulator_status_snapshot(simulator.get_simulation_status())
            time.sleep(settings.SIMULATION_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        logger.info("Stopping simulator gracefully...")
    finally:
        rmq_client.close()


if __name__ == "__main__":
    main()