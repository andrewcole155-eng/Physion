# app/database/sqlite.py
"""
Dual-Dialect Relational Database Engine (Local SQLite WAL + Cloud Serverless PostgreSQL).
Uses SQLAlchemy's `do_connect` hook with retry backoff + `pool_pre_ping` warm LIFO pooling
to absorb cross-region TLS handshake hiccups and Neon PgBouncer idle disconnects cleanly.
"""
import os
import time
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config.settings import settings


def _resolve_database_url() -> str:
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

    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://") and "+psycopg" not in url:
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)

    if "channel_binding=require" in url:
        url = (
            url.replace("&channel_binding=require", "")
            .replace("?channel_binding=require&", "?")
            .replace("?channel_binding=require", "")
        )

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
    connect_args = {
        "connect_timeout": 25,
        "keepalives": 1,
        "keepalives_idle": 20,
        "keepalives_interval": 10,
        "keepalives_count": 5,
    }
    # Small LIFO pool with pre_ping + 60s recycle avoids 12x US->Sydney TLS handshakes
    # per Streamlit rerun while pre_ping transparently replaces dropped idle sockets.
    engine_kwargs.update(
        {
            "pool_size": 2,
            "max_overflow": 4,
            "pool_timeout": 30,
            "pool_recycle": 60,
            "pool_use_lifo": True,
        }
    )

engine = create_engine(
    RESOLVED_DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

if not is_sqlite:
    import psycopg2

    @event.listens_for(engine, "do_connect")
    def _do_connect_with_retry(dialect, conn_rec, cargs, cparams):
        last_err = None
        for attempt in range(4):
            try:
                return dialect.connect(*cargs, **cparams)
            except psycopg2.OperationalError as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(1.0 * (attempt + 1))
        raise last_err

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
    """Idempotent schema self-healer for both SQLite and PostgreSQL."""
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
