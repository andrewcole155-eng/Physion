# app/database/sqlite.py
"""
Dual-Dialect Relational Database Engine (Local SQLite WAL + Cloud PostgreSQL).
Automatically resolves DATABASE_URL from OS environment, Streamlit Cloud `st.secrets`,
or `app.config.settings`, while preserving full local SQLite unit-test compatibility.
"""
import os
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config.settings import settings


def _resolve_database_url() -> str:
    """
    Priority order:
      1. Explicit OS environment variable `DATABASE_URL` (Docker / VPS / PowerShell)
      2. Streamlit Community Cloud `st.secrets["DATABASE_URL"]` (when running in Streamlit)
      3. `settings.DATABASE_URL` (.env or default local `sqlite:///./data/physion.db`)
    """
    url = os.getenv("DATABASE_URL", "").strip()

    if not url:
        try:
            import streamlit as st

            if hasattr(st, "secrets") and "DATABASE_URL" in st.secrets:
                url = str(st.secrets["DATABASE_URL"]).strip()
                os.environ["DATABASE_URL"] = url
        except Exception:
            pass

    if not url:
        url = settings.DATABASE_URL.strip()

    # Normalize cloud PostgreSQL URIs (Neon, Supabase, Heroku, etc.) for SQLAlchemy 2.0
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://") and "+psycopg" not in url:
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)

    return url


RESOLVED_DATABASE_URL = _resolve_database_url()
is_sqlite = RESOLVED_DATABASE_URL.startswith("sqlite")

if is_sqlite and RESOLVED_DATABASE_URL.startswith("sqlite:///"):
    db_file_rel = RESOLVED_DATABASE_URL.replace("sqlite:///", "", 1)
    if db_file_rel and db_file_rel != ":memory:":
        parent_dir = os.path.dirname(os.path.abspath(db_file_rel))
        if parent_dir:
            Path(parent_dir).mkdir(parents=True, exist_ok=True)

connect_args = {}
engine_kwargs = {"pool_pre_ping": True}

if is_sqlite:
    connect_args = {
        "check_same_thread": False,
        "timeout": 30,
    }
else:
    # Serverless Postgres (Neon / Supabase) pool tuning across idle scale-to-zero wakeups
    engine_kwargs.update(
        {
            "pool_size": 5,
            "max_overflow": 10,
            "pool_recycle": 300,
        }
    )

engine = create_engine(
    RESOLVED_DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

if is_sqlite:
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def ensure_sqlite_columns(target_engine=None) -> list[str]:
    """
    Idempotent schema self-healer for both SQLite and PostgreSQL: inspects declared ORM
    columns on existing tables and issues dialect-safe ADD COLUMN statements for new fields.
    """
    bind_engine = target_engine or engine
    import app.models.orm  # noqa: F401

    dialect_name = bind_engine.dialect.name.lower()
    inspector = inspect(bind_engine)
    existing_tables = set(inspector.get_table_names())
    added_columns: list[str] = []

    if dialect_name == "postgresql":
        type_map = {
            "VARCHAR": "TEXT",
            "STRING": "TEXT",
            "TEXT": "TEXT",
            "FLOAT": "DOUBLE PRECISION",
            "INTEGER": "INTEGER",
            "BOOLEAN": "BOOLEAN",
            "DATETIME": "TIMESTAMP",
            "JSON": "JSONB",
        }
    else:
        type_map = {
            "VARCHAR": "TEXT",
            "STRING": "TEXT",
            "TEXT": "TEXT",
            "FLOAT": "REAL",
            "INTEGER": "INTEGER",
            "BOOLEAN": "INTEGER",
            "DATETIME": "DATETIME",
            "JSON": "TEXT",
        }

    with bind_engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            present = {col["name"] for col in inspector.get_columns(table.name)}
            for col in table.columns:
                if col.name not in present:
                    col_type_key = col.type.__class__.__name__.upper()
                    sql_type = type_map.get(col_type_key, "TEXT")
                    if dialect_name == "postgresql":
                        stmt = f'ALTER TABLE "{table.name}" ADD COLUMN IF NOT EXISTS "{col.name}" {sql_type}'
                    else:
                        stmt = f"ALTER TABLE {table.name} ADD COLUMN {col.name} {sql_type}"
                    conn.execute(text(stmt))
                    added_columns.append(f"{table.name}.{col.name}")
    return added_columns


def init_db_tables(target_engine=None):
    """Imports ORM models, creates missing tables, and heals any missing columns."""
    bind_engine = target_engine or engine
    import app.models.orm  # noqa: F401

    Base.metadata.create_all(bind_engine)
    ensure_sqlite_columns(bind_engine)


def get_db():
    """FastAPI dependency generator for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()