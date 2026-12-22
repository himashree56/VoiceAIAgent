from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import Order
from backend.app.services.session_store import SessionData

ORDER_ID_PATTERN = re.compile(r"^ORD\d{4,}$")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass
class ToolContext:
    """Execution context injected into every backend tool call."""

    db: Session
    session: SessionData
    user_message: str = ""
    user_confirmed_in_turn: bool = False
    faq_retriever: Callable[[str, str | None], dict[str, Any]] | None = None
    crm_dispatcher: Any | None = None
    now: datetime | None = None

    def current_time(self) -> datetime:
        return self.now or utc_now()


class ToolExecutionResult(BaseModel):
    """Structured result returned by every tool handler."""

    tool_name: str
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    error_code: str | None = None
    requires_escalation: bool = False
    escalation_reason: str | None = None
    duration_ms: float = 0.0


def get_authorized_order(
    ctx: ToolContext,
    raw_order_id: str,
    *,
    tool_name: str,
    lock_for_update: bool = False,
) -> tuple[Order | None, ToolExecutionResult | None]:
    """Validate order_id format, require session customer verification, and enforce order ownership."""
    cleaned_id = raw_order_id.strip().upper()
    if not ORDER_ID_PATTERN.match(cleaned_id):
        return None, ToolExecutionResult(
            tool_name=tool_name,
            success=False,
            error="Invalid order ID format. Please provide an order ID like ORD1005.",
            error_code="INVALID_ORDER_ID",
        )

    if not ctx.session.verified_customer_id:
        return None, ToolExecutionResult(
            tool_name=tool_name,
            success=False,
            error="Please verify your customer ID and last 4 phone digits before accessing order details.",
            error_code="AUTHORIZATION_REQUIRED",
        )

    stmt = select(Order).where(Order.order_id == cleaned_id)
    if lock_for_update and ctx.db.bind is not None and ctx.db.bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update()

    order = ctx.db.execute(stmt).scalar_one_or_none()
    if order is None or order.customer_id != ctx.session.verified_customer_id:
        return None, ToolExecutionResult(
            tool_name=tool_name,
            success=False,
            error=f"Order {cleaned_id} was not found for your account.",
            error_code="ORDER_NOT_FOUND",
        )

    ctx.session.active_order_id = order.order_id
    return order, None
