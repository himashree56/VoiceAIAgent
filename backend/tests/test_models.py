from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.db.models import Customer, Order, OrderItem, Product, ReturnRecord, SupportTicket
from backend.scripts.seed_database import seed_database


def _create_sample_customer_and_product(session: Session) -> tuple[Customer, Product]:
    now = datetime.now(timezone.utc)
    customer = Customer(
        customer_id="CUST901",
        name="Test User",
        email="test.user@example.test",
        phone_last4="9999",
        preferred_language="en",
        created_at=now,
    )
    product = Product(
        product_id="PROD901",
        name="Sample Headphones",
        category="Electronics",
        description="Studio headphones",
        price_cents=199900,
        currency="INR",
        stock=10,
        return_window_days=14,
        warranty_months=12,
        is_returnable=True,
        created_at=now,
    )
    session.add_all([customer, product])
    session.commit()
    return customer, product


def test_model_creation_and_relationships(sqlite_session: Session):
    now = datetime.now(timezone.utc)
    customer, product = _create_sample_customer_and_product(sqlite_session)

    order = Order(
        order_id="ORD9001",
        customer_id=customer.customer_id,
        order_status="delivered",
        payment_status="paid",
        total_amount_cents=399800,
        currency="INR",
        order_date=now,
        created_at=now,
    )
    item = OrderItem(
        order_id="ORD9001",
        product_id=product.product_id,
        quantity=2,
        unit_price_cents=199900,
    )
    ret = ReturnRecord(
        return_id="RET9001",
        order_id="ORD9001",
        customer_id=customer.customer_id,
        reason="Wrong color",
        status="pending",
        refund_amount_cents=399800,
        created_at=now,
    )
    ticket = SupportTicket(
        ticket_id="TKT9001",
        session_id="sess-123",
        customer_id=customer.customer_id,
        order_id="ORD9001",
        issue_summary="Need callback on return pickup",
        escalation_reason="Customer requested human callback",
        priority="high",
        status="open",
        is_local_simulation=True,
        created_at=now,
    )

    sqlite_session.add_all([order, item, ret, ticket])
    sqlite_session.commit()

    fetched_customer = sqlite_session.get(Customer, "CUST901")
    assert fetched_customer is not None
    assert len(fetched_customer.orders) == 1
    assert len(fetched_customer.returns) == 1
    assert len(fetched_customer.support_tickets) == 1

    fetched_order = sqlite_session.get(Order, "ORD9001")
    assert fetched_order is not None
    assert fetched_order.customer.name == "Test User"
    assert fetched_order.items[0].product.name == "Sample Headphones"
    assert fetched_order.returns[0].return_id == "RET9001"
    assert fetched_order.support_tickets[0].ticket_id == "TKT9001"


def test_foreign_key_constraint_rejects_missing_customer(sqlite_session: Session):
    order = Order(
        order_id="ORD9999",
        customer_id="DOES_NOT_EXIST",
        order_status="pending",
        payment_status="paid",
        total_amount_cents=1000,
        order_date=datetime.now(timezone.utc),
    )
    sqlite_session.add(order)
    with pytest.raises(IntegrityError):
        sqlite_session.commit()
    sqlite_session.rollback()


def test_unique_order_item_constraint(sqlite_session: Session):
    now = datetime.now(timezone.utc)
    customer, product = _create_sample_customer_and_product(sqlite_session)
    order = Order(
        order_id="ORD9002",
        customer_id=customer.customer_id,
        order_status="pending",
        payment_status="paid",
        total_amount_cents=199900,
        order_date=now,
    )
    sqlite_session.add(order)
    sqlite_session.flush()

    sqlite_session.add(
        OrderItem(order_id="ORD9002", product_id=product.product_id, quantity=1, unit_price_cents=199900)
    )
    sqlite_session.commit()

    sqlite_session.add(
        OrderItem(order_id="ORD9002", product_id=product.product_id, quantity=2, unit_price_cents=199900)
    )
    with pytest.raises(IntegrityError):
        sqlite_session.commit()
    sqlite_session.rollback()


def test_positive_order_item_quantity_constraint(sqlite_session: Session):
    now = datetime.now(timezone.utc)
    customer, product = _create_sample_customer_and_product(sqlite_session)
    order = Order(
        order_id="ORD9003",
        customer_id=customer.customer_id,
        order_status="pending",
        payment_status="paid",
        total_amount_cents=0,
        order_date=now,
    )
    sqlite_session.add(order)
    sqlite_session.flush()

    sqlite_session.add(
        OrderItem(order_id="ORD9003", product_id=product.product_id, quantity=0, unit_price_cents=100)
    )
    with pytest.raises(IntegrityError):
        sqlite_session.commit()
    sqlite_session.rollback()


def test_non_negative_price_and_refund_constraints(sqlite_session: Session):
    now = datetime.now(timezone.utc)
    customer, product = _create_sample_customer_and_product(sqlite_session)

    bad_product = Product(
        product_id="PROD_NEG",
        name="Invalid Price",
        category="Test",
        price_cents=-1,
        created_at=now,
    )
    sqlite_session.add(bad_product)
    with pytest.raises(IntegrityError):
        sqlite_session.commit()
    sqlite_session.rollback()

    order = Order(
        order_id="ORD9004",
        customer_id=customer.customer_id,
        order_status="delivered",
        payment_status="paid",
        total_amount_cents=199900,
        order_date=now,
    )
    sqlite_session.add(order)
    sqlite_session.flush()

    bad_return = ReturnRecord(
        return_id="RET_NEG",
        order_id="ORD9004",
        customer_id=customer.customer_id,
        reason="Test",
        status="pending",
        refund_amount_cents=-50,
        created_at=now,
    )
    sqlite_session.add(bad_return)
    with pytest.raises(IntegrityError):
        sqlite_session.commit()
    sqlite_session.rollback()


def test_seed_script_idempotency(sqlite_session: Session):
    first = seed_database(sqlite_session)
    assert first.customers.inserted == 3
    assert first.products.inserted == 4
    assert first.orders.inserted == 7
    assert first.order_items.inserted == 7
    assert first.returns.inserted == 1

    second = seed_database(sqlite_session)
    assert second.customers.inserted == 0
    assert second.products.inserted == 0
    assert second.orders.inserted == 0
    assert second.order_items.inserted == 0
    assert second.returns.inserted == 0
    assert second.orders.skipped == 7
    assert second.returns.skipped == 1

    assert sqlite_session.scalar(select(func.count(Order.order_id))) == 7
    assert sqlite_session.scalar(select(func.count(ReturnRecord.return_id))) == 1


def test_postgres_partial_unique_index_prevents_duplicate_active_returns(pg_schema_session: Session):
    """Verify PostgreSQL partial unique index uq_returns_active_order blocks >1 active return."""
    seed_database(pg_schema_session)

    # ORD1007 already has RET5001 with status='pending'; inserting a second active return must fail
    duplicate_active = ReturnRecord(
        return_id="RET5002",
        order_id="ORD1007",
        customer_id="CUST103",
        reason="Duplicate active return attempt",
        status="approved",
        refund_amount_cents=499900,
    )
    pg_schema_session.add(duplicate_active)
    with pytest.raises(IntegrityError):
        pg_schema_session.commit()
    pg_schema_session.rollback()

    # Non-active status (e.g., rejected) is allowed as a separate historical row
    rejected_return = ReturnRecord(
        return_id="RET5003",
        order_id="ORD1001",
        customer_id="CUST101",
        reason="First attempt rejected",
        status="rejected",
        refund_amount_cents=499900,
    )
    pg_schema_session.add(rejected_return)
    pg_schema_session.commit()

    # Followed by one active return on ORD1001 should succeed
    active_after_rejected = ReturnRecord(
        return_id="RET5004",
        order_id="ORD1001",
        customer_id="CUST101",
        reason="Second valid attempt",
        status="pending",
        refund_amount_cents=499900,
    )
    pg_schema_session.add(active_after_rejected)
    pg_schema_session.commit()
