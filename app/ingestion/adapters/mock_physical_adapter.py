# app/ingestion/adapters/mock_physical_adapter.py
from datetime import datetime, timezone
from typing import List
from app.ingestion.adapters.base import BaseTelemetryAdapter
from app.ingestion.adapters.modbus_serial_adapter import SerialUARTCO2Adapter
from app.models.telemetry import DataOrigin, MeasurementType, StandardizedObservation


class MockPhysicalCO2SensorAdapter(BaseTelemetryAdapter):
    """
    Phase 7 Hardware Integration Readiness Harness.
    Emulates an external physical field NDIR CO2 station publishing real protocol frames
    (tagged DataOrigin.PHYSICAL) into the live ingestion pipeline without touching simulator internals.
    """

    def __init__(
        self,
        sensor_id: str = "SNS-SURF-01-NDIR",
        node_id: str = "SURF-01-CO2-NODE",
        well_id: str = "SURF-01",
        auto_connect: bool = False,
    ):
        super().__init__(auto_connect=auto_connect)
        self.sensor_id = sensor_id
        self.node_id = node_id
        self.well_id = well_id
        self.active = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False
        if self.rmq_client.connection:
            self.rmq_client.close()

    @staticmethod
    def build_raw_ndir_uart_frame(co2_ppm: int, temp_c: int = 24) -> bytes:
        """Encodes an authentic 9-byte NDIR sensor UART binary packet with valid two's-complement checksum."""
        co2_clamped = max(0, min(5000, int(co2_ppm)))
        high_byte = (co2_clamped >> 8) & 0xFF
        low_byte = co2_clamped & 0xFF
        temp_byte = max(0, min(255, int(temp_c) + 40))
        body = [0x86, high_byte, low_byte, temp_byte, 0x00, 0x00, 0x00]
        checksum = (0xFF - (sum(body) & 0xFF) + 1) & 0xFF
        return bytes([0xFF] + body + [checksum])

    def normalize_payload(self, raw_data: dict) -> List[StandardizedObservation]:
        ts = raw_data.get("timestamp") or datetime.now(timezone.utc).isoformat()
        if "co2_ppm" in raw_data and "uart_frame_bytes" not in raw_data:
            frame = self.build_raw_ndir_uart_frame(int(round(raw_data["co2_ppm"])), int(round(raw_data.get("temp_c", 24))))
        else:
            frame = bytes(raw_data["uart_frame_bytes"])

        parsed = SerialUARTCO2Adapter.parse_ndir_9byte_frame(frame)
        tenant_id = raw_data.get("tenant_id", "DEMO-ORG")
        project_id = raw_data.get("project_id", "DEMO-PRJ-01")
        source_id = raw_data.get("source_id", "MOCK-HW-NDIR-BENCH-01")

        obs: List[StandardizedObservation] = [
            StandardizedObservation(
                sensor_id=self.sensor_id,
                node_id=self.node_id,
                well_id=self.well_id,
                zone="SURFACE",
                timestamp=ts,
                measurement_type=MeasurementType.CO2_CONCENTRATION,
                value=parsed["co2_ppm"],
                unit=raw_data.get("unit", "ppm"),
                uncertainty=30.0,
                source_id=source_id,
                data_origin=DataOrigin.PHYSICAL,
                tenant_id=tenant_id,
                project_id=project_id,
            ),
            StandardizedObservation(
                sensor_id=self.sensor_id,
                node_id=self.node_id,
                well_id=self.well_id,
                zone="SURFACE",
                timestamp=ts,
                measurement_type=MeasurementType.TEMPERATURE,
                value=parsed["temp_c"],
                unit="C",
                uncertainty=0.5,
                source_id=source_id,
                data_origin=DataOrigin.PHYSICAL,
                tenant_id=tenant_id,
                project_id=project_id,
            ),
        ]
        if "co2_flux" in raw_data and raw_data["co2_flux"] is not None:
            obs.append(
                StandardizedObservation(
                    sensor_id=self.sensor_id,
                    node_id=self.node_id,
                    well_id=self.well_id,
                    zone="SURFACE",
                    timestamp=ts,
                    measurement_type=MeasurementType.CO2_FLUX,
                    value=float(raw_data["co2_flux"]),
                    unit=raw_data.get("flux_unit", "umol/m2/s"),
                    uncertainty=0.25,
                    source_id=source_id,
                    data_origin=DataOrigin.PHYSICAL,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )
            )
        return obs