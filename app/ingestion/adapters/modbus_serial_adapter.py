# app/ingestion/adapters/modbus_serial_adapter.py
from datetime import datetime, timezone
from typing import Dict, List
from app.ingestion.adapters.base import BaseTelemetryAdapter
from app.models.telemetry import (
    DataOrigin,
    MeasurementType,
    StandardizedObservation,
)
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.adapters.industrial")


class ModbusTCPRegisterAdapter(BaseTelemetryAdapter):
    """
    Hardware-independent Modbus TCP Holding/Input Register adapter for industrial PLC/RTU
    wellhead transmitters (4-20mA / HART -> Modbus gateways).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 502,
        register_map: List[Dict] = None,
        auto_connect: bool = False,
    ):
        super().__init__(auto_connect=auto_connect)
        self.host = host
        self.port = port
        self.running = False
        self.register_map = register_map or [
            {
                "address": 40001,
                "sensor_id": "SNS-INJ-01-RES-PT",
                "node_id": "INJ-01-RES-NODE",
                "well_id": "INJ-01",
                "zone": "RESERVOIR",
                "measurement_type": MeasurementType.PRESSURE,
                "unit": "psi",
                "scale": 0.1,
                "offset": 0.0,
                "uncertainty": 0.25,
            }
        ]

    def start(self):
        self.running = True
        logger.info(f"Modbus TCP Adapter initialized for {self.host}:{self.port}")

    def stop(self):
        self.running = False
        self.rmq_client.close()

    def normalize_payload(self, raw_data: dict) -> List[StandardizedObservation]:
        """
        Translates a dictionary of raw 16-bit/32-bit integer register reads
        e.g. {"timestamp": "...", "registers": {40001: 20925}} -> 2092.5 psi.
        """
        ts = raw_data.get("timestamp") or datetime.now(timezone.utc).isoformat()
        registers = raw_data.get("registers", {})
        tenant_id = raw_data.get("tenant_id", "DEMO-ORG")
        project_id = raw_data.get("project_id", "DEMO-PRJ-01")

        out: List[StandardizedObservation] = []
        for spec in self.register_map:
            addr = spec["address"]
            if addr not in registers and str(addr) not in registers:
                continue
            raw_reg = registers.get(addr, registers.get(str(addr)))
            scaled_val = (float(raw_reg) * float(spec.get("scale", 1.0))) + float(spec.get("offset", 0.0))
            out.append(
                StandardizedObservation(
                    sensor_id=spec["sensor_id"],
                    node_id=spec["node_id"],
                    well_id=spec["well_id"],
                    zone=spec["zone"],
                    timestamp=ts,
                    measurement_type=spec["measurement_type"],
                    value=round(scaled_val, 4),
                    unit=spec["unit"],
                    uncertainty=float(spec.get("uncertainty", 0.0)),
                    source_id=f"MODBUS-{self.host}:{addr}",
                    data_origin=DataOrigin.PHYSICAL,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )
            )
        if not out:
            raise ValueError("No mapped Modbus registers found in raw frame.")
        return out


class SerialUARTCO2Adapter(BaseTelemetryAdapter):
    """
    Serial UART adapter supporting standard 9-byte NDIR CO2 sensor frames
    (0xFF 0x86 HIGH LOW ... CHECKSUM, e.g., MH-Z19E / Senseair UART) and ASCII CSV lines.
    """

    def __init__(
        self,
        serial_port: str = "COM3",
        baud_rate: int = 9600,
        sensor_id: str = "SNS-SURF-01-NDIR",
        node_id: str = "SURF-01-CO2-NODE",
        well_id: str = "SURF-01",
        auto_connect: bool = False,
    ):
        super().__init__(auto_connect=auto_connect)
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.sensor_id = sensor_id
        self.node_id = node_id
        self.well_id = well_id
        self.running = False

    def start(self):
        self.running = True
        logger.info(f"Serial UART CO2 Adapter configured on {self.serial_port} @ {self.baud_rate} baud")

    def stop(self):
        self.running = False
        self.rmq_client.close()

    @staticmethod
    def parse_ndir_9byte_frame(frame: bytes) -> dict:
        """Validates 9-byte NDIR response frame checksum and extracts integer CO2 ppm and optical bench temperature."""
        if len(frame) != 9 or frame[0] != 0xFF or frame[1] != 0x86:
            raise ValueError("Invalid 9-byte NDIR UART header.")
        checksum = (0xFF - (sum(frame[1:8]) & 0xFF) + 1) & 0xFF
        if frame[8] != checksum:
            raise ValueError(f"NDIR UART checksum mismatch: expected {checksum:#x}, got {frame[8]:#x}")
        co2_ppm = (frame[2] << 8) | frame[3]
        bench_temp_c = float(frame[4]) - 40.0
        return {"co2_ppm": float(co2_ppm), "temp_c": bench_temp_c}

    def normalize_payload(self, raw_data: dict) -> List[StandardizedObservation]:
        ts = raw_data.get("timestamp") or datetime.now(timezone.utc).isoformat()
        if "uart_frame_bytes" in raw_data:
            parsed = self.parse_ndir_9byte_frame(bytes(raw_data["uart_frame_bytes"]))
        else:
            parsed = raw_data

        obs = []
        if "co2_ppm" in parsed:
            obs.append(
                StandardizedObservation(
                    sensor_id=self.sensor_id,
                    node_id=self.node_id,
                    well_id=self.well_id,
                    zone="SURFACE",
                    timestamp=ts,
                    measurement_type=MeasurementType.CO2_CONCENTRATION,
                    value=float(parsed["co2_ppm"]),
                    unit="ppm",
                    uncertainty=30.0,
                    source_id=f"UART-{self.serial_port}",
                    data_origin=DataOrigin.PHYSICAL,
                    tenant_id=raw_data.get("tenant_id", "DEMO-ORG"),
                    project_id=raw_data.get("project_id", "DEMO-PRJ-01"),
                )
            )
        if "temp_c" in parsed:
            obs.append(
                StandardizedObservation(
                    sensor_id=self.sensor_id,
                    node_id=self.node_id,
                    well_id=self.well_id,
                    zone="SURFACE",
                    timestamp=ts,
                    measurement_type=MeasurementType.TEMPERATURE,
                    value=float(parsed["temp_c"]),
                    unit="C",
                    uncertainty=0.5,
                    source_id=f"UART-{self.serial_port}",
                    data_origin=DataOrigin.PHYSICAL,
                    tenant_id=raw_data.get("tenant_id", "DEMO-ORG"),
                    project_id=raw_data.get("project_id", "DEMO-PRJ-01"),
                )
            )
        if not obs:
            raise ValueError("No valid CO2 or temperature reading in Serial UART payload.")
        return obs