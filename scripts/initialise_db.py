# scripts/initialise_db.py
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database.neo4j_client import get_neo4j_client
from app.database.sqlite import Base, SessionLocal, engine, init_db_tables
from app.graph.topology import initialize_subsurface_graph
from app.models.orm import SensorSessionRecord, Well
from app.utils.logging import setup_logger
from scripts.seed_tenants import seed_database

logger = setup_logger("physion.initialise_db")


def seed_physion_defaults() -> None:
    """Seeds default Physion host anatomical site and initial Libre 2 Plus session record."""
    with SessionLocal() as db:
        if not db.query(Well).filter_by(id="HOST-METABOLIC-01").first():
            db.add(
                Well(
                    id="HOST-METABOLIC-01",
                    project_id="DEMO-PRJ-01",
                    well_type="INTERSTITIAL_CGM",
                )
            )
        if not db.query(SensorSessionRecord).filter_by(sensor_serial="SIM-LIBRE2PLUS-0001").first():
            now = datetime.now(timezone.utc)
            db.add(
                SensorSessionRecord(
                    sensor_serial="SIM-LIBRE2PLUS-0001",
                    tenant_id="DEMO-ORG",
                    project_id="DEMO-PRJ-01",
                    sensor_id="SNS-LIBRE2PLUS-01",
                    node_id="NODE-01",
                    sensor_model="FREESTYLE_LIBRE_2_PLUS",
                    anatomical_site="LEFT_UPPER_ARM",
                    max_wear_days=15,
                    warmup_minutes=60,
                    activated_at=now - timedelta(days=3),
                    warmup_ends_at=now - timedelta(days=3) + timedelta(minutes=60),
                    expires_at=now + timedelta(days=12),
                    status="ACTIVE",
                    notes="Default commissioned Libre 2 Plus research session.",
                )
            )
        db.commit()


def initialize_all(drop_existing: bool = True, skip_neo4j: bool = False):
    """Master initialization sequence synchronizing SQLite schemas/sessions and optional Neo4j graph."""
    logger.info("Starting Physion database initialization...")

    if drop_existing:
        import app.models.orm  # noqa: F401
        Base.metadata.drop_all(bind=engine)

    init_db_tables(force=True)
    seed_database()
    seed_physion_defaults()
    logger.info("Relational tables (telemetry_records, metabolic_events, sensor_sessions) initialized.")

    if skip_neo4j:
        logger.info("Skipping Neo4j initialization (--skip-neo4j flag active).")
        return

    logger.info("Attempting Neo4j graph database initialization...")
    client = get_neo4j_client()
    try:
        client.connect()
        initialize_subsurface_graph(client.driver)
        logger.info("Neo4j graph initialization complete.")
    except Exception as e:
        logger.warning(
            f"Neo4j offline or unreachable ({e}). SQLite initialization succeeded; "
            "run again after starting Docker to seed Neo4j."
        )
    finally:
        try:
            client.close()
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize Physion SQLite & Neo4j databases.")
    parser.add_argument("--keep-existing", action="store_true", help="Do not drop existing SQLite tables.")
    parser.add_argument("--skip-neo4j", action="store_true", help="Initialize SQLite only (Docker offline).")
    args = parser.parse_args()

    initialize_all(drop_existing=not args.keep_existing, skip_neo4j=args.skip_neo4j)