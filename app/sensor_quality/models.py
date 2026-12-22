# app/sensor_quality/models.py
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class QualityChecks(BaseModel):
    is_stale: bool = False
    is_missing_data: bool = False
    is_flatline: bool = False
    is_noisy: bool = False
    has_sudden_jump: bool = False
    is_drifting: bool = False
    is_out_of_range: bool = False
    is_calibration_expired: bool = False
    is_low_battery: bool = False


class NodeQualityAssessment(BaseModel):
    """Canonical multi-instrument assessment of a monitoring sensor's operational health."""
    node_id: str
    sensor_id: Optional[str] = None
    evaluated_channel: str = "pressure_psi"
    timestamp: str
    score: float = Field(..., ge=0.0, le=100.0)
    status: Literal["GOOD", "FAIR", "DEGRADED", "POOR", "FAILED"]
    checks: QualityChecks
    confidence: float = Field(..., ge=0.0, le=100.0)
    diagnostic_notes: List[str] = Field(default_factory=list)

    @property
    def is_hardware_malfunction(self) -> bool:
        """
        True when instrumentation telemetry is corrupted, dead, stuck, or out of physical range
        (must NOT be interpreted as a geological CO2 leak).
        """
        return (
            self.checks.is_flatline
            or self.checks.is_stale
            or self.checks.is_missing_data
            or self.checks.is_out_of_range
            or (self.checks.is_noisy and self.checks.has_sudden_jump)
        )

    @classmethod
    def get_status_from_score(cls, score: float) -> str:
        if score >= 81.0:
            return "GOOD"
        if score >= 61.0:
            return "FAIR"
        if score >= 41.0:
            return "DEGRADED"
        if score >= 21.0:
            return "POOR"
        return "FAILED"