# app/models/investigation.py
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime

class InvestigationBase(BaseModel):
    event_id: str
    status: str
    severity: str
    primary_node: str
    risk_score: float
    confidence: float
    sensor_health_status: str
    classification: str
    analysis_json: Dict[str, Any]

class InvestigationCreate(InvestigationBase):
    pass

class InvestigationResponse(InvestigationBase):
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True