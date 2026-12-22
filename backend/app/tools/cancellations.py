from __future__ import annotations

from pydantic import BaseModel, Field

from backend.app.db.models import Order
from backend.app.tools.common import ToolContext, ToolExecutionResult, get_authorized_order
from backend.app.tools.orders import OrderIdInput


class CancelOrderInput(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=32, description="Order ID such as ORD1008")
    cancellation_reason: str = Field(
        ..., min_length=3, max_length=300, description="Reason for cancelling the order"
    )
    customer_confirmation: bool = Field(
        default=False,
        description="Must be true only after the customer explicitly confirms cancellation.",
    )


def evaluate_cancellation_eligibility(order: Order) -> dict:
    """Authoritatively determine whether an order can be cancelled before dispatch."""
    if order.payment_status == "disputed":
        return {
            "order_id": order.order_id,
            "eligible": False,
            "order_status": order.order_status,
            "applicable_policy": "Disputed Payment Escalation Policy",
            "reason": "This order has a disputed payment and requires human support review.",
            "error_code": "PAYMENT_DISPUTED",
            "requires_escalation": True,
        }

    if order.order_status == "cancelled":
        return {
            "order_id": order.order_id,
            "eligible": False,
            "order_status": order.order_status,
            "applicable_policy": "Order Cancellation Policy",
            "reason": "This order has already been cancelled.",
            "error_code": "ALREADY_CANCELLED",
            "requires_escalation": False,
        }

    if order.order_status in ("pending", "processing"):
        return {
            "order_id": order.order_id,
            "eligible": True,
            "order_status": order.order_status,
            "applicable_policy": "Pre-Dispatch Cancellation Policy",
            "reason": "Order has not shipped yet and can be cancelled.",
            "requires_escalation": False,
        }

    return {
        "order_id": order.order_id,
        "eligible": False,
        "order_status": order.order_status,
        "applicable_policy": "Post-Dispatch Cancellation Policy",
        "reason": (
            f"Order status is '{order.order_status}' and cannot be cancelled directly; "
            "you can request a return once delivered."
        ),
        "error_code": "INELIGIBLE_FOR_CANCELLATION",
        "requires_escalation": False,
    }


def check_cancellation_eligibility(ctx: ToolContext, params: OrderIdInput) -> ToolExecutionResult:
    """Check whether an order is eligible for pre-dispatch cancellation."""
    order, err = get_authorized_order(
        ctx, params.order_id, tool_name="check_cancellation_eligibility"
    )
    if err is not None or order is None:
        return err  # type: ignore[return-value]

    assessment = evaluate_cancellation_eligibility(order)
    return ToolExecutionResult(
        tool_name="check_cancellation_eligibility",
        success=True,
        data=assessment,
        requires_escalation=bool(assessment.get("requires_escalation")),
        escalation_reason=assessment["reason"] if assessment.get("requires_escalation") else None,
    )


def cancel_order(ctx: ToolContext, params: CancelOrderInput) -> ToolExecutionResult:
    """Cancel an eligible pending/processing order only after explicit customer confirmation."""
    order, err = get_authorized_order(
        ctx, params.order_id, tool_name="cancel_order", lock_for_update=True
    )
    if err is not None or order is None:
        return err  # type: ignore[return-value]

    assessment = evaluate_cancellation_eligibility(order)
    if not assessment["eligible"]:
        return ToolExecutionResult(
            tool_name="cancel_order",
            success=False,
            data=assessment,
            error=assessment["reason"],
            error_code=assessment.get("error_code", "INELIGIBLE_FOR_CANCELLATION"),
            requires_escalation=bool(assessment.get("requires_escalation")),
            escalation_reason=assessment["reason"] if assessment.get("requires_escalation") else None,
        )

    pending = ctx.session.pending_confirmation
    confirmed_by_session = (
        isinstance(pending, dict)
        and pending.get("action") == "cancel_order"
        and pending.get("order_id") == order.order_id
        and ctx.user_confirmed_in_turn
        and params.customer_confirmation
    )
    if not confirmed_by_session:
        ctx.session.pending_confirmation = {
            "action": "cancel_order",
            "order_id": order.order_id,
            "cancellation_reason": params.cancellation_reason.strip(),
        }
        return ToolExecutionResult(
            tool_name="cancel_order",
            success=False,
            data={"order_id": order.order_id, "confirmation_required": True},
            error=f"Explicit confirmation required before cancelling order {order.order_id}.",
            error_code="CONFIRMATION_REQUIRED",
        )

    refund_amount = order.total_amount_cents if order.payment_status == "paid" else 0
    order.order_status = "cancelled"
    if order.payment_status == "paid":
        order.payment_status = "refunded"
    ctx.db.commit()
    ctx.session.pending_confirmation = None

    return ToolExecutionResult(
        tool_name="cancel_order",
        success=True,
        data={
            "order_id": order.order_id,
            "order_status": order.order_status,
            "payment_status": order.payment_status,
            "refund_amount_cents": refund_amount,
            "currency": order.currency,
        },
    )
