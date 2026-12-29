# app/api/routes_health.py
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from app.config.settings import settings
from app.database.sqlite import check_db_health

router = APIRouter(tags=["System"])


class HealthResponse(BaseModel):
    status: str
    environment: str
    timestamp: str
    database: Optional[Dict[str, Any]] = None


class VersionResponse(BaseModel):
    app_name: str
    version: str
    debug_mode: bool


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Returns the current health status of the API and local PostgreSQL connection."""
    db_status = check_db_health()
    overall = "healthy" if db_status.get("healthy") else "degraded"
    return HealthResponse(
        status=overall,
        environment=settings.APP_ENV,
        timestamp=datetime.now(timezone.utc).isoformat(),
        database=db_status,
    )


@router.get("/version", response_model=VersionResponse)
async def get_version():
    """Returns the application version and configuration summary."""
    return VersionResponse(
        app_name=settings.APP_NAME,
        version="0.2.0",
        debug_mode=settings.DEBUG,
    )
