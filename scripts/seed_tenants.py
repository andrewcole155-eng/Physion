# scripts/seed_tenants.py
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database.sqlite import Base, SessionLocal, engine, init_db_tables
from app.models.orm import Organization, Project
from app.simulator.sensor_profiles import seed_sensor_profiles_to_db
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.db_seed")


def seed_database():
    """Seeds SQLite with pilot tenants, projects, multi-zone wells, and instrument profiles."""
    init_db_tables()
    db = SessionLocal()
    try:
        if not db.query(Organization).filter_by(id="DEMO-ORG").first():
            db.add(Organization(id="DEMO-ORG", name="Global Carbon Management Inc.", tier="ENTERPRISE"))
        if not db.query(Organization).filter_by(id="ORG-CHEVRON").first():
            db.add(Organization(id="ORG-CHEVRON", name="Chevron New Energies", tier="ENTERPRISE"))
        if not db.query(Organization).filter_by(id="ORG-EXXON").first():
            db.add(Organization(id="ORG-EXXON", name="ExxonMobil Low Carbon", tier="ENTERPRISE"))

        if not db.query(Project).filter_by(id="DEMO-PRJ-01").first():
            db.add(
                Project(
                    id="DEMO-PRJ-01",
                    org_id="DEMO-ORG",
                    name="Mango Hill Geological Storage Facility",
                    region="Queensland, Australia",
                )
            )
        db.commit()

        # Seed all deep, caprock, groundwater, and surface CO2 instrument profiles
        seed_sensor_profiles_to_db(db, tenant_id="DEMO-ORG", project_id="DEMO-PRJ-01")
        logger.info("Seeded organizations, project, multi-zone wells, and 15 instrument profiles.")

    except Exception as e:
        logger.error(f"Failed to seed database: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    Base.metadata.drop_all(bind=engine)
    init_db_tables()
    seed_database()