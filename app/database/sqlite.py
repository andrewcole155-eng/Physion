# app/database/sqlite.py
"""
Central Relational Database Connection Manager for Physion
(Self-Hosted PostgreSQL 16 Primary + Local SQLite WAL Test/Fallback Dialect).

Preserves 100% backward compatibility with existing imports:
  - RESOLVED_DATABASE_URL, is_sqlite, engine, SessionLocal, Base
  - ensure_sqlite_columns(), init_db_tables(), get_db()
Adds:
  - check_db_health() for structured availability & latency monitoring
  - session_scope() transactional context manager with safe rollback
  - Process-level schema-init memoization to eliminate redundant DDL reflection on UI reruns
  - PostgreSQL application_name & statement_timeout protection
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, Optional

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config.settings import settings
from app.utils.logging import setup_logger

logger = setup_logger("physion.database.manager")

_INIT_LOCK = threading.Lock()
_INITIALIZED_ENGINES: set[int] = set()


def _resolve_database_url() -> str:
    """Resolves DATABASE_URL from environment, Streamlit secrets, or Pydantic settings."""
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

connect_args: Dict[str, Any] = {}
engine_kwargs: Dict[str, Any] = {"pool_pre_ping": True}

if is_sqlite:
    connect_args = {
        "check_same_thread": False,
        "timeout": 30,
    }
else:
    app_component = os.getenv("PHYSION_APP_COMPONENT", "physion_service").strip() or "physion_service"
    stmt_timeout_ms = int(os.getenv("PHYSION_PG_STATEMENT_TIMEOUT_MS", "30000"))
    connect_args = {
        "connect_timeout": int(os.getenv("PHYSION_PG_CONNECT_TIMEOUT", "10")),
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 5,
        "application_name": app_component,
        "options": f"-c statement_timeout={stmt_timeout_ms}",
    }
    engine_kwargs.update(
        {
            "pool_size": int(os.getenv("PHYSION_DB_POOL_SIZE", "5")),
            "max_overflow": int(os.getenv("PHYSION_DB_MAX_OVERFLOW", "10")),
            "pool_timeout": int(os.getenv("PHYSION_DB_POOL_TIMEOUT", "20")),
            "pool_recycle": int(os.getenv("PHYSION_DB_POOL_RECYCLE", "1800")),
            "pool_use_lifo": True,
        }
    )

engine: Engine = create_engine(
    RESOLVED_DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

if not is_sqlite:
    import psycopg2

    @event.listens_for(engine, "do_connect")
    def _do_connect_with_retry(dialect, conn_rec, cargs, cparams):
        last_err: Optional[Exception] = None
        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                return dialect.connect(*cargs, **cparams)
            except psycopg2.OperationalError as exc:
                last_err = exc
                if attempt < max_attempts - 1:
                    backoff = 0.75 * (attempt + 1)
                    logger.warning(
                        f"PostgreSQL connection attempt {attempt + 1}/{max_attempts} failed; "
                        f"retrying in {backoff:.2f}s..."
                    )
                    time.sleep(backoff)
        logger.error("PostgreSQL connection failed after exhausting retry attempts.")
        raise last_err  # type: ignore[misc]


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


@contextmanager
def session_scope(commit: bool = False) -> Generator[Session, None, None]:
    """
    Managed database session context guaranteeing rollback on error and deterministic close.
    """
    db = SessionLocal()
    try:
        yield db
        if commit:
            db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_health(target_engine: Optional[Engine] = None) -> Dict[str, Any]:
    """
    Executes a lightweight connectivity and latency probe (`SELECT 1`) without exposing credentials.
    """
    bind_engine = target_engine or engine
    t0 = time.perf_counter()
    try:
        with bind_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "healthy": True,
            "dialect": bind_engine.dialect.name,
            "latency_ms": latency_ms,
            "error": None,
        }
    except SQLAlchemyError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        logger.error(f"Database health probe failed ({latency_ms} ms): {type(exc).__name__}")
        return {
            "healthy": False,
            "dialect": bind_engine.dialect.name,
            "latency_ms": latency_ms,
            "error": f"{type(exc).__name__}: {err_line[:180]}",
        }


def ensure_sqlite_columns(target_engine: Optional[Engine] = None) -> list[str]:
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


def init_db_tables(target_engine: Optional[Engine] = None, force: bool = False) -> None:
    """
    Imports ORM models, creates missing tables, and heals missing columns.
    Memoized per Engine instance so repeated dashboard/API calls in the same process
    do not re-run pg_catalog reflection unless `force=True` (e.g. after drop_all).
    """
    bind_engine = target_engine or engine
    eng_id = id(bind_engine)
    if not force and eng_id in _INITIALIZED_ENGINES:
        return

    with _INIT_LOCK:
        if not force and eng_id in _INITIALIZED_ENGINES:
            return
        import app.models.orm  # noqa: F401

        Base.metadata.create_all(bind_engine)
        ensure_sqlite_columns(bind_engine)
        _INITIALIZED_ENGINES.add(eng_id)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency generator for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
