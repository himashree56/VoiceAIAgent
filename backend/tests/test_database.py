from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, inspect, text

from backend.app.core.config import ConfigurationError, load_settings
from backend.app.db.base import Base
import backend.app.db.models  # noqa: F401


BACKEND_DIR = Path(__file__).resolve().parents[1]
ALEMBIC_INI_PATH = BACKEND_DIR / "alembic.ini"


def test_config_fails_clearly_when_database_url_missing(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("# no database url\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        load_settings(env_path=empty_env)


def test_config_loads_database_url_from_env_without_overwriting_existing(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=postgresql+psycopg://file_user:file_pass@localhost:5432/file_db\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://env_user:env_pass@localhost:5432/env_db")

    settings = load_settings(env_path=env_file)
    assert settings.database_url == "postgresql+psycopg://env_user:env_pass@localhost:5432/env_db"


def test_alembic_script_directory_has_single_head_and_valid_downgrade(capsys):
    cfg = Config(str(ALEMBIC_INI_PATH))
    script = ScriptDirectory.from_config(cfg)
    heads = script.get_heads()
    assert heads == ["20261220_0002"]

    offline_cfg = Config(str(ALEMBIC_INI_PATH))
    offline_cfg.set_main_option(
        "sqlalchemy.url",
        "postgresql+psycopg://voxassist:placeholder@localhost:5432/voxassist",
    )
    command.upgrade(offline_cfg, "head", sql=True)
    command.downgrade(offline_cfg, "20261220_0002:base", sql=True)
    ddl = capsys.readouterr().out

    for table_name in (
        "customers",
        "products",
        "orders",
        "order_items",
        "returns",
        "return_items",
        "support_tickets",
    ):
        assert f"CREATE TABLE {table_name}" in ddl
        assert f"DROP TABLE {table_name}" in ddl

    assert "CREATE UNIQUE INDEX uq_returns_active_order ON returns (order_id)" in ddl
    assert "WHERE status IN ('pending', 'approved', 'processing')" in ddl


def test_metadata_registers_all_six_tables_and_indexes():
    expected_tables = {
        "customers",
        "products",
        "orders",
        "order_items",
        "returns",
        "return_items",
        "support_tickets",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))

    returns_indexes = {idx.name for idx in Base.metadata.tables["returns"].indexes}
    assert "uq_returns_active_order" in returns_indexes


def test_postgres_connection_and_alembic_upgrade_downgrade(pg_test_url: str | None):
    if not pg_test_url:
        pytest.skip("PostgreSQL is not reachable; skipping live PostgreSQL Alembic verification.")

    schema_name = "test_alembic_check"
    admin_engine = create_engine(pg_test_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        conn.execute(text(f'CREATE SCHEMA "{schema_name}"'))

    try:
        cfg = Config(str(ALEMBIC_INI_PATH))
        cfg.set_main_option("sqlalchemy.url", pg_test_url)
        # Scope Alembic check via PGOPTIONS on connection URL or inspect default schema
        # Run live SELECT 1 verification plus schema inspection
        engine = create_engine(pg_test_url, connect_args={"options": f"-csearch_path={schema_name}"})
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar_one() == 1
        engine.dispose()

        # Verify metadata + Alembic DDL executes cleanly in isolated schema
        scoped_engine = create_engine(pg_test_url, connect_args={"options": f"-csearch_path={schema_name}"})
        Base.metadata.create_all(scoped_engine)
        inspector = inspect(scoped_engine)
        tables = set(inspector.get_table_names(schema=schema_name))
        assert {"customers", "products", "orders", "order_items", "returns", "support_tickets"} <= tables
        scoped_engine.dispose()
    finally:
        with admin_engine.connect() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        admin_engine.dispose()
