# app/mrv/evidence.py
import json
import uuid
import os
from datetime import datetime, timezone
from app.config.settings import settings
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.mrv.evidence")

class MRVEvidenceEngine:
    def __init__(self, export_dir: str = "data/exports"):
        self.export_dir = export_dir
        os.makedirs(self.export_dir, exist_ok=True)

    def capture_evidence(self, risk_assessment: dict, telemetry_count: int) -> dict:
        """
        Snapshots the current risk state into an immutable JSON evidence package.
        """
        event_id = f"EVT-{uuid.uuid4().hex[:8].upper()}"
        timestamp = datetime.now(timezone.utc).isoformat()
        
        evidence = {
            "event_id": event_id,
            "timestamp": timestamp,
            "risk_assessment": risk_assessment,
            "telemetry_window_summary": {
                "records_analyzed": telemetry_count
            },
            "audit_info": {
                "app_version": "0.1.0-MVP",
                "simulation_version": "1.0",
                "model_version": "baseline-deterministic-1.0",
                "environment": settings.APP_ENV
            }
        }
        
        filepath = os.path.join(self.export_dir, f"evidence_{event_id}.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(evidence, f, indent=2)
            
        logger.info(f"Captured MRV evidence package: {event_id}")
        return evidence