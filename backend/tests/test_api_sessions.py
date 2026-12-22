from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import AppSettings, PROJECT_ROOT, load_app_settings
from backend.app.core.rate_limit import SlidingWindowRateLimiter
from backend.app.db.base import Base
from backend.app.db.models import Customer, Order, ReturnRecord, SupportTicket
from backend.app.main import create_app
from backend.app.services.session_store import InMemorySessionStore
from backend.scripts.seed_database import seed_database


def _create_seeded_sqlite_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with factory() as session:
        seed_database(session)
    return engine, factory


def test_app_settings_load_safe_defaults(monkeypatch, tmp_path):
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("RATE_LIMIT_PER_MINUTE", raising=False)

    settings = load_app_settings(env_path=empty_env)
    assert settings.app_name == "VoxAssist API"
    assert settings.max_history_turns == 8
    assert settings.session_ttl_seconds == 1800
    assert settings.rate_limit_per_minute == 60
    assert settings.database_url is None


def test_health_endpoint_handles_no_db_and_live_db():
    # Without DB configured
    app_no_db = create_app(
        settings=AppSettings(database_url=None),
        session_store=InMemorySessionStore(),
        db_session_factory=None,
    )
    with TestClient(app_no_db) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["database_configured"] is False
        assert data["database_reachable"] is False

    # With working DB
    engine, factory = _create_seeded_sqlite_factory()
    try:
        app_with_db = create_app(
            settings=AppSettings(database_url="sqlite+pysqlite:///:memory:"),
            session_store=InMemorySessionStore(),
            db_session_factory=factory,
        )
        with TestClient(app_with_db) as client:
            res = client.get("/api/health")
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "ok"
            assert data["database_configured"] is True
            assert data["database_reachable"] is True
    finally:
        engine.dispose()


def test_session_create_get_and_404_on_missing():
    app = create_app(settings=AppSettings(), session_store=InMemorySessionStore())
    with TestClient(app) as client:
        create_res = client.post("/api/sessions", json={"language_preference": "hi"})
        assert create_res.status_code == 201
        created = create_res.json()
        assert created["language_preference"] == "hi"
        assert created["verified_customer_id"] is None

        get_res = client.get(f"/api/sessions/{created['session_id']}")
        assert get_res.status_code == 200
        assert get_res.json()["session_id"] == created["session_id"]

        missing_res = client.get("/api/sessions/does-not-exist")
        assert missing_res.status_code == 404
        assert missing_res.json()["code"] == "SESSION_NOT_FOUND"


def test_session_isolation_and_history_capping():
    store = InMemorySessionStore(ttl_seconds=1800)
    sess_a = store.create_session(language_preference="en", verified_customer_id="CUST101")
    sess_b = store.create_session(language_preference="te", verified_customer_id="CUST103")

    for i in range(1, 11):
        sess_a.append_turn(f"User A question {i}", f"Assistant A answer {i}")
    sess_a.active_order_id = "ORD1005"
    store.save_session(sess_a)

    # Mutating local copy without save_session must not leak into store
    sess_a.active_order_id = "TAMPERED"
    reloaded_a = store.get_session(sess_a.session_id)
    assert reloaded_a is not None
    assert reloaded_a.active_order_id == "ORD1005"
    assert len(reloaded_a.conversation_history) == 20

    # Active LLM window caps to 8 turns (16 messages)
    capped = reloaded_a.get_recent_history(max_turns=8)
    assert len(capped) == 16
    assert capped[0].content == "User A question 3"
    assert capped[-1].content == "Assistant A answer 10"

    # Session B must remain completely isolated
    reloaded_b = store.get_session(sess_b.session_id)
    assert reloaded_b is not None
    assert reloaded_b.verified_customer_id == "CUST103"
    assert reloaded_b.language_preference == "te"
    assert reloaded_b.active_order_id is None
    assert reloaded_b.conversation_history == []


def test_session_ttl_expiration():
    current_time = [datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)]
    store = InMemorySessionStore(ttl_seconds=60, clock=lambda: current_time[0])
    app = create_app(settings=AppSettings(session_ttl_seconds=60), session_store=store)

    with TestClient(app) as client:
        sess = client.post("/api/sessions").json()
        sid = sess["session_id"]
        assert client.get(f"/api/sessions/{sid}").status_code == 200

        # Advance past 60s TTL
        current_time[0] += timedelta(seconds=61)
        expired_res = client.get(f"/api/sessions/{sid}")
        assert expired_res.status_code == 404
        assert store.count_active() == 0


def test_delete_session_resets_memory_without_deleting_persistent_db_rows():
    engine, factory = _create_seeded_sqlite_factory()
    try:
        with factory() as db:
            db.add(
                SupportTicket(
                    ticket_id="TKT3001",
                    session_id="placeholder",
                    customer_id="CUST101",
                    order_id="ORD1001",
                    issue_summary="Persistent ticket check",
                    priority="normal",
                    status="open",
                    is_local_simulation=True,
                )
            )
            db.commit()

        store = InMemorySessionStore()
        app = create_app(settings=AppSettings(), session_store=store, db_session_factory=factory)

        with TestClient(app) as client:
            sess = client.post(
                "/api/sessions",
                json={"customer_id": "CUST101", "phone_last4": "4821", "language_preference": "en"},
            ).json()
            sid = sess["session_id"]

            del_res = client.delete(f"/api/sessions/{sid}")
            assert del_res.status_code == 200
            assert del_res.json() == {
                "session_id": sid,
                "deleted": True,
                "persistent_data_retained": True,
            }
            assert client.get(f"/api/sessions/{sid}").status_code == 404

        # Verify persistent business data and support tickets are untouched
        with factory() as db:
            assert db.scalar(select(func.count(Customer.customer_id))) == 3
            assert db.scalar(select(func.count(Order.order_id))) == 7
            assert db.scalar(select(func.count(ReturnRecord.return_id))) == 1
            assert db.scalar(select(func.count(SupportTicket.ticket_id))) == 1
    finally:
        engine.dispose()


def test_demo_customer_verification_and_non_pii_customer_list():
    engine, factory = _create_seeded_sqlite_factory()
    try:
        app = create_app(
            settings=AppSettings(),
            session_store=InMemorySessionStore(),
            db_session_factory=factory,
        )
        with TestClient(app) as client:
            # Customer list hides email & phone_last4
            cust_res = client.get("/api/customers")
            assert cust_res.status_code == 200
            body = cust_res.json()
            assert body["is_demo_verification"] is True
            assert len(body["customers"]) == 3
            for cust in body["customers"]:
                assert set(cust.keys()) == {"customer_id", "name", "preferred_language"}

            # Creating session with customer_id alone fails cleanly
            bad_create = client.post("/api/sessions", json={"customer_id": "CUST101"})
            assert bad_create.status_code == 400
            assert bad_create.json()["code"] == "VERIFICATION_REQUIRED"

            # Create unverified session then verify
            sid = client.post("/api/sessions").json()["session_id"]

            wrong_verify = client.post(
                f"/api/sessions/{sid}/verify",
                json={"customer_id": "CUST101", "phone_last4": "0000"},
            )
            assert wrong_verify.status_code == 403
            assert wrong_verify.json()["code"] == "VERIFICATION_FAILED"

            ok_verify = client.post(
                f"/api/sessions/{sid}/verify",
                json={"customer_id": "CUST102", "phone_last4": "7390"},
            )
            assert ok_verify.status_code == 200
            verified = ok_verify.json()
            assert verified["verified_customer_id"] == "CUST102"
            assert verified["detected_language"] == "hi"
    finally:
        engine.dispose()


def test_rate_limiter_enforces_429_with_retry_after():
    now = [100.0]
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0, clock=lambda: now[0])
    app = create_app(
        settings=AppSettings(rate_limit_per_minute=2),
        session_store=InMemorySessionStore(),
        rate_limiter=limiter,
    )

    with TestClient(app) as client:
        assert client.post("/api/sessions").status_code == 201
        assert client.post("/api/sessions").status_code == 201

        blocked = client.post("/api/sessions")
        assert blocked.status_code == 429
        assert blocked.json()["code"] == "RATE_LIMIT_EXCEEDED"
        assert int(blocked.headers["retry-after"]) >= 1

        # Advancing past window restores quota
        now[0] += 61.0
        assert client.post("/api/sessions").status_code == 201


def test_static_frontend_served_and_sensitive_files_blocked():
    app = create_app(
        settings=AppSettings(),
        session_store=InMemorySessionStore(),
        static_root=PROJECT_ROOT,
    )
    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "Voice Agent" in root_res.text

        css_res = client.get("/css/style.css")
        assert css_res.status_code == 200

        js_res = client.get("/js/app.js")
        assert js_res.status_code == 200

        assert client.get("/.env").status_code == 404
        assert client.get("/backend/app/main.py").status_code == 404
        assert client.get("/server.js").status_code == 404
