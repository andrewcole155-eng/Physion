# app/api/routes_simulator.py
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.auth import get_current_tenant
from app.api.deps import get_shared_neo4j_driver
from app.database.sqlite import get_db
from app.ingestion.adapters.mock_physical_adapter import MockPhysicalCO2SensorAdapter
from app.ingestion.consumer import process_decoded_envelope
from app.simulator.control import publish_simulator_command, read_simulator_status_snapshot
from app.simulator.scenarios import SCENARIO_CATALOG

router = APIRouter(prefix="/simulator", tags=["Simulation & Scenario Control"])


class ScenarioTriggerRequest(BaseModel):
    scenario_type: str
    severity: float = Field(default=1.0, ge=0.1, le=2.0)
    target_node_id: Optional[str] = None
    fault_mode: str = "FLATLINE"
    duration_s: Optional[float] = None
    clear_existing: bool = False


class SpeedRequest(BaseModel):
    speed_multiplier: float = Field(..., ge=0.1, le=300.0)


class ResetRequest(BaseModel):
    seed: int = 42


class MockHardwareTestRequest(BaseModel):
    co2_ppm: float = Field(default=845.0, ge=350.0, le=5000.0)
    temp_c: float = Field(default=24.0, ge=-10.0, le=60.0)
    co2_flux: Optional[float] = Field(default=8.4, ge=0.0, le=200.0)
    sensor_id: str = "SNS-SURF-01-NDIR"
    node_id: str = "SURF-01-CO2-NODE"
    well_id: str = "SURF-01"


@router.get("/status")
async def get_simulator_status():
    return read_simulator_status_snapshot()


@router.get("/scenarios")
async def list_available_scenarios():
    return {"scenarios": SCENARIO_CATALOG}


@router.post("/scenario/activate")
async def activate_scenario(req: ScenarioTriggerRequest):
    ok = publish_simulator_command({"action": "ACTIVATE_SCENARIO", **req.model_dump()})
    if not ok:
        raise HTTPException(status_code=503, detail="Simulator control queue unreachable.")
    return {"status": "dispatched", "command": req.model_dump()}


@router.post("/scenario/clear")
async def clear_all_scenarios():
    ok = publish_simulator_command({"action": "CLEAR_SCENARIOS"})
    if not ok:
        raise HTTPException(status_code=503, detail="Simulator control queue unreachable.")
    return {"status": "dispatched", "action": "CLEAR_SCENARIOS"}


@router.post("/pause")
async def pause_simulator():
    publish_simulator_command({"action": "PAUSE"})
    return {"status": "paused"}


@router.post("/resume")
async def resume_simulator():
    publish_simulator_command({"action": "RESUME"})
    return {"status": "resumed"}


@router.post("/speed")
async def set_simulation_speed(req: SpeedRequest):
    publish_simulator_command({"action": "SET_SPEED", "speed_multiplier": req.speed_multiplier})
    return {"status": "updated", "speed_multiplier": req.speed_multiplier}


@router.post("/reset")
async def reset_simulator(req: ResetRequest):
    publish_simulator_command({"action": "RESET", "seed": req.seed})
    return {"status": "reset_dispatched", "seed": req.seed}


@router.post("/mock-physical-test")
async def trigger_mock_physical_sensor_packet(
    req: MockHardwareTestRequest,
    db: Session = Depends(get_db),
    neo4j_driver=Depends(get_shared_neo4j_driver),
    tenant_id: str = Depends(get_current_tenant),
):
    """
    Executes an end-to-end Phase 7 Mock Physical Sensor Integration check:
    Encodes a real 9-byte binary NDIR UART frame, parses & validates checksum, tags provenance
    as PHYSICAL, and routes every observation through the live database & correlation pipeline.
    """
    adapter = MockPhysicalCO2SensorAdapter(
        sensor_id=req.sensor_id,
        node_id=req.node_id,
        well_id=req.well_id,
        auto_connect=False,
    )
    observations = adapter.normalize_payload(
        {
            "co2_ppm": req.co2_ppm,
            "temp_c": req.temp_c,
            "co2_flux": req.co2_flux,
            "tenant_id": tenant_id,
        }
    )
    for obs in observations:
        process_decoded_envelope(
            db,
            neo4j_driver,
            {"envelope_type": "observation", "payload": obs.model_dump(mode="json")},
        )
    return {
        "status": "success",
        "data_origin": "PHYSICAL",
        "ingested_observations": [o.model_dump(mode="json") for o in observations],
    }