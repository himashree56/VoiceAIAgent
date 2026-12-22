from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import load_settings


def create_db_engine(database_url: str | None = None, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine from an explicit URL or validated environment settings."""
    url = database_url or load_settings().database_url
    if url.startswith("sqlite"):
        engine = create_engine(
            url,
            echo=echo,
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_connection, _record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine
    return create_engine(url, echo=echo, pool_pre_ping=True, future=True)


def create_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Create a session factory bound to the provided or default engine."""
    target_engine = engine or create_db_engine()
    return sessionmaker(bind=target_engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def get_db(session_factory: sessionmaker[Session] | None = None) -> Generator[Session, None, None]:
    """Yield a transactional database session that rolls back on error and closes cleanly."""
    factory = session_factory or create_session_factory()
    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
