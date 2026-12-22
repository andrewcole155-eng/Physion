# app/main.py
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import (
    routes_anomalies,
    routes_graph,
    routes_health,
    routes_investigations,
    routes_reports,
    routes_simulator,
    routes_telemetry,
)
from app.api.deps import close_api_singletons, init_api_singletons
from app.config.settings import settings
from app.database.sqlite import SessionLocal, init_db_tables
from app.ingestion.adapters.local_webhook_bridge import router as lan_webhook_router
from app.simulator.metabolic_profiles import seed_physion_profiles_to_db
from app.simulator.sensor_profiles import seed_sensor_profiles_to_db
from app.utils.logging import setup_logger

logger = setup_logger("physion.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.APP_NAME} API in {settings.APP_ENV} mode.")
    init_db_tables()
    with SessionLocal() as db:
        try:
            seed_physion_profiles_to_db(db)
            seed_sensor_profiles_to_db(db)
        except Exception as e:
            db.rollback()
            logger.debug(f"Profile seed check skipped during boot: {e}")
    try:
        init_api_singletons()
    except Exception as e:
        logger.warning(f"Deferred singleton initialization (waiting for Neo4j): {e}")
    yield
    close_api_singletons()
    logger.info("Shutting down Physion API server gracefully.")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Physion Real-Time Physiological Telemetry, 10-Node Metabolic Digital Twin & "
            f"Causal Graph Analytics Platform. {settings.RESEARCH_DISCLAIMER}"
        ),
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    app.include_router(routes_health.router)
    app.include_router(lan_webhook_router)
    app.include_router(routes_anomalies.router)
    app.include_router(routes_reports.router)
    app.include_router(routes_graph.router)
    app.include_router(routes_investigations.router)
    app.include_router(routes_telemetry.router)
    app.include_router(routes_simulator.router)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
        reload_dirs=["app"],
    )