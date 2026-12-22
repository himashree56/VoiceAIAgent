from __future__ import annotations

import os
from pathlib import Path
import sys
import uuid

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import load_settings
from backend.app.db.base import Base
import backend.app.db.models  # noqa: F401


def _resolve_postgres_test_url() -> str | None:
    explicit = os.environ.get("TEST_DATABASE_URL")
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        settings = load_settings()
    except Exception:
        return None
    return settings.test_database_url or settings.database_url


@pytest.fixture(scope="session")
def pg_test_url() -> str | None:
    """Return a reachable PostgreSQL URL for integration tests, or None if unavailable."""
    url = _resolve_postgres_test_url()
    if not url or not url.startswith("postgresql"):
        return None

    try:
        engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 2})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return url
    except Exception:
        return None


@pytest.fixture()
def pg_schema_session(pg_test_url: str | None):
    """Provide an isolated temporary PostgreSQL schema session so dev tables are never touched."""
    if not pg_test_url:
        pytest.skip("PostgreSQL is not reachable; skipping live PostgreSQL test.")

    schema_name = f"test_vox_{uuid.uuid4().hex[:10]}"
    admin_engine = create_engine(pg_test_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema_name}"'))

    scoped_engine = create_engine(
        pg_test_url,
        connect_args={"options": f"-csearch_path={schema_name}"},
    )
    Base.metadata.create_all(scoped_engine)
    SessionLocal = sessionmaker(bind=scoped_engine, autoflush=False, autocommit=False, expire_on_commit=False)

    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        scoped_engine.dispose()
        with admin_engine.connect() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        admin_engine.dispose()


@pytest.fixture()
def sqlite_session() -> Session:
    """Provide an isolated in-memory SQLite session with foreign keys enabled for fast unit checks."""
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()
