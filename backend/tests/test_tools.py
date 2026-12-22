from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import Order, OrderItem, ReturnRecord, SupportTicket
from backend.app.services.session_store import SessionData
from backend.app.tools.common import ToolContext
from backend.app.tools.registry import ToolRegistry
from backend.scripts.seed_database import seed_database


FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)


def _seed_and_context(
    session: Session,
    *,
    verified_customer_id: str | None = "CUST101",
    user_confirmed: bool = False,
) -> tuple[ToolRegistry, ToolContext]:
    seed_database(session, now=FIXED_NOW)
    sess = SessionData(
        session_id="sess-test-1",
        verified_customer_id=verified_customer_id,
    )
    ctx = ToolContext(
        db=session,
        session=sess,
        user_confirmed_in_turn=user_confirmed,
        now=FIXED_NOW,
    )
    return ToolRegistry(), ctx


def test_order_status_and_details_enforce_verification_and_ownership(sqlite_session: Session):
    registry, unverified_ctx = _seed_and_context(sqlite_session, verified_customer_id=None)
    unauth = registry.execute("get_order_status", {"order_id": "ORD1005"}, unverified_ctx)
    assert unauth.success is False
    assert unauth.error_code == "AUTHORIZATION_REQUIRED"

    _, ctx_101 = _seed_and_context(sqlite_session, verified_customer_id="CUST101")
    short_fmt = registry.execute("get_order_status", {"order_id": "123"}, ctx_101)
    assert short_fmt.success is False
    assert short_fmt.error_code == "INVALID_ARGUMENTS"

    bad_fmt = registry.execute("get_order_status", {"order_id": "BAD123"}, ctx_101)
    assert bad_fmt.success is False
    assert bad_fmt.error_code == "INVALID_ORDER_ID"

    # Cross-customer order (ORD1003 belongs to CUST102) must not be disclosed to CUST101
    cross = registry.execute("get_order_status", {"order_id": "ORD1003"}, ctx_101)
    assert cross.success is False
    assert cross.error_code == "ORDER_NOT_FOUND"

    ok_status = registry.execute("get_order_status", {"order_id": "ORD1005"}, ctx_101)
    assert ok_status.success is True
    assert ok_status.data["order_status"] == "in_transit"
    assert ctx_101.session.active_order_id == "ORD1005"

    ok_details = registry.execute("get_order_details", {"order_id": "ORD1001"}, ctx_101)
    assert ok_details.success is True
    assert ok_details.data["total_amount_cents"] == 499900
    assert ok_details.data["items"][0]["product_name"] == "PulseBuds Wireless ANC"
    assert "email" not in str(ok_details.data)


def test_return_eligibility_across_all_scenarios(sqlite_session: Session):
    registry, ctx_101 = _seed_and_context(sqlite_session, verified_customer_id="CUST101")
    eligible = registry.execute("check_return_eligibility", {"order_id": "ORD1001"}, ctx_101)
    assert eligible.success is True
    assert eligible.data["eligible"] is True

    expired = registry.execute("check_return_eligibility", {"order_id": "ORD1002"}, ctx_101)
    assert expired.success is True
    assert expired.data["eligible"] is False
    assert "expired" in expired.data["reason"].lower()

    _, ctx_102 = _seed_and_context(sqlite_session, verified_customer_id="CUST102")
    non_ret = registry.execute("check_return_eligibility", {"order_id": "ORD1003"}, ctx_102)
    assert non_ret.success is True
    assert non_ret.data["eligible"] is False
    assert "non-returnable" in non_ret.data["reason"].lower()

    _, ctx_103 = _seed_and_context(sqlite_session, verified_customer_id="CUST103")
    dup = registry.execute("check_return_eligibility", {"order_id": "ORD1007"}, ctx_103)
    assert dup.success is True
    assert dup.data["eligible"] is False
    assert dup.data["error_code"] == "DUPLICATE_RETURN"

    disputed = registry.execute("check_return_eligibility", {"order_id": "ORD1006"}, ctx_103)
    assert disputed.success is True
    assert disputed.data["eligible"] is False
    assert disputed.requires_escalation is True


def test_initiate_return_enforces_confirmation_gate_and_persists(sqlite_session: Session):
    registry, ctx = _seed_and_context(sqlite_session, verified_customer_id="CUST101", user_confirmed=False)

    # First call without prior confirmation must fail with CONFIRMATION_REQUIRED
    first = registry.execute(
        "initiate_return",
        {"order_id": "ORD1001", "return_reason": "Doesn't fit well", "customer_confirmation": True},
        ctx,
    )
    assert first.success is False
    assert first.error_code == "CONFIRMATION_REQUIRED"
    assert ctx.session.pending_confirmation is not None
    assert ctx.session.pending_confirmation["order_id"] == "ORD1001"

    # Second call with explicit user confirmation succeeds and updates DB
    ctx.user_confirmed_in_turn = True
    second = registry.execute(
        "initiate_return",
        {"order_id": "ORD1001", "return_reason": "Doesn't fit well", "customer_confirmation": True},
        ctx,
    )
    assert second.success is True
    assert second.data["status"] == "pending"
    assert second.data["refund_amount_cents"] == 499900
    assert ctx.session.pending_confirmation is None

    updated_order = sqlite_session.get(Order, "ORD1001")
    assert updated_order is not None and updated_order.order_status == "return_requested"
    ret = sqlite_session.execute(
        select(ReturnRecord).where(ReturnRecord.order_id == "ORD1001")
    ).scalar_one()
    assert ret.return_id == second.data["return_id"]


def test_cancellation_eligibility_and_confirmed_cancel_order(sqlite_session: Session):
    registry, ctx = _seed_and_context(sqlite_session, verified_customer_id="CUST101", user_confirmed=False)

    # In-transit order cannot be cancelled
    in_transit = registry.execute("check_cancellation_eligibility", {"order_id": "ORD1005"}, ctx)
    assert in_transit.success is True
    assert in_transit.data["eligible"] is False
    assert in_transit.data["error_code"] == "INELIGIBLE_FOR_CANCELLATION"

    # Add a pending paid order ORD1008 for CUST101
    pending_order = Order(
        order_id="ORD1008",
        customer_id="CUST101",
        order_status="pending",
        payment_status="paid",
        total_amount_cents=129900,
        currency="INR",
        order_date=FIXED_NOW - timedelta(hours=2),
        created_at=FIXED_NOW - timedelta(hours=2),
    )
    sqlite_session.add(pending_order)
    sqlite_session.flush()
    sqlite_session.add(
        OrderItem(order_id="ORD1008", product_id="PROD203", quantity=1, unit_price_cents=129900)
    )
    sqlite_session.commit()

    elig = registry.execute("check_cancellation_eligibility", {"order_id": "ORD1008"}, ctx)
    assert elig.success is True and elig.data["eligible"] is True

    # Must ask confirmation first
    blocked = registry.execute(
        "cancel_order",
        {"order_id": "ORD1008", "cancellation_reason": "Ordered by mistake", "customer_confirmation": True},
        ctx,
    )
    assert blocked.success is False
    assert blocked.error_code == "CONFIRMATION_REQUIRED"

    # Confirmed cancellation updates order & payment status
    ctx.user_confirmed_in_turn = True
    done = registry.execute(
        "cancel_order",
        {"order_id": "ORD1008", "cancellation_reason": "Ordered by mistake", "customer_confirmation": True},
        ctx,
    )
    assert done.success is True
    assert done.data["order_status"] == "cancelled"
    assert done.data["payment_status"] == "refunded"
    assert done.data["refund_amount_cents"] == 129900


def test_catalog_faq_ticket_and_escalation_tools(sqlite_session: Session):
    registry, ctx = _seed_and_context(sqlite_session, verified_customer_id="CUST102")

    prod_res = registry.execute("get_product_information", {"query": "AeroBook"}, ctx)
    assert prod_res.success is True
    assert prod_res.data["matches"][0]["product_id"] == "PROD201"

    missing_prod = registry.execute("get_product_information", {"query": "NonExistentGadget"}, ctx)
    assert missing_prod.success is False
    assert missing_prod.error_code == "PRODUCT_NOT_FOUND"

    faq_stub = registry.execute("search_faq", {"question": "What is the shipping policy?"}, ctx)
    assert faq_stub.success is True
    assert faq_stub.data["found"] is False

    # Ticket creation and duplicate ticket prevention
    t1 = registry.execute(
        "create_support_ticket",
        {"issue": "Packaging arrived dented", "conversation_summary": "Customer reported damaged box."},
        ctx,
    )
    assert t1.success is True
    t2 = registry.execute(
        "create_support_ticket",
        {"issue": "Packaging arrived dented", "conversation_summary": "Duplicate retry."},
        ctx,
    )
    assert t2.success is False
    assert t2.error_code == "DUPLICATE_TICKET"

    # Escalation sets session flag and persists escalated_local_queue ticket
    esc = registry.execute(
        "escalate_to_human",
        {
            "reason": "Disputed charge",
            "conversation_summary": "Customer disputes payment on order.",
            "priority": "high",
        },
        ctx,
    )
    assert esc.success is True
    assert esc.data["escalation_status"] == "queued_local_demo"
    assert ctx.session.escalated is True
    saved_ticket = sqlite_session.get(SupportTicket, esc.data["ticket_id"])
    assert saved_ticket is not None and saved_ticket.status == "escalated_local_queue"
