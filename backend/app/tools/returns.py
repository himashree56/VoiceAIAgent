from __future__ import annotations

import uuid

from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.app.db.models import ACTIVE_RETURN_STATUSES, Order, ReturnItemRecord, ReturnRecord
from backend.app.tools.common import (
    ToolContext,
    ToolExecutionResult,
    get_authorized_order,
    normalize_utc,
)


class ReturnItemSelection(BaseModel):
    product_id: str = Field(..., min_length=3, max_length=32, description="Product ID such as PROD203")
    quantity: int = Field(..., ge=1, le=100, description="Quantity of this product to return")


class CheckReturnEligibilityInput(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=32, description="Order ID such as ORD1001")
    items: list[ReturnItemSelection] | None = Field(
        default=None,
        description="Optional item-level return quantities; omit to check whole-order eligibility.",
    )


class InitiateReturnInput(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=32, description="Order ID such as ORD1001")
    return_reason: str = Field(..., min_length=3, max_length=300, description="Reason for returning the order")
    customer_confirmation: bool = Field(
        default=False,
        description="Must be true only after the customer explicitly confirms the return.",
    )
    items: list[ReturnItemSelection] | None = Field(
        default=None,
        description="Optional item-level return quantities; omit to return the entire remaining order.",
    )


def _already_returned_by_order_item(ctx: ToolContext, order_id: str) -> dict[int, int]:
    rows = ctx.db.execute(
        select(ReturnItemRecord)
        .join(ReturnRecord, ReturnItemRecord.return_id == ReturnRecord.return_id)
        .where(
            ReturnRecord.order_id == order_id,
            ReturnRecord.status != "rejected",
        )
    ).scalars().all()
    counts: dict[int, int] = {}
    for row in rows:
        counts[row.order_item_id] = counts.get(row.order_item_id, 0) + row.quantity
    return counts


def evaluate_return_eligibility(
    ctx: ToolContext,
    order: Order,
    requested_items: list[ReturnItemSelection] | None = None,
) -> dict:
    """Authoritatively evaluate return eligibility against DB state, return windows, and item quantities."""
    if order.payment_status == "disputed":
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Disputed Payment Escalation Policy",
            "reason": "This order has a disputed payment and requires human support review.",
            "error_code": "PAYMENT_DISPUTED",
            "requires_escalation": True,
        }

    existing_active = ctx.db.execute(
        select(ReturnRecord).where(
            ReturnRecord.order_id == order.order_id,
            ReturnRecord.status.in_(ACTIVE_RETURN_STATUSES),
        )
    ).scalar_one_or_none()
    if existing_active is not None:
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Single Active Return Policy",
            "reason": f"An active return request ({existing_active.return_id}) already exists for this order.",
            "active_return_id": existing_active.return_id,
            "error_code": "DUPLICATE_RETURN",
            "requires_escalation": False,
        }

    if order.order_status == "cancelled":
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Cancelled Order Policy",
            "reason": "Cancelled orders cannot be returned.",
            "error_code": "INELIGIBLE_FOR_RETURN",
            "requires_escalation": False,
        }

    if order.order_status != "delivered":
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Delivery Required Before Return",
            "reason": f"Order status is '{order.order_status}'. Only delivered orders can be returned.",
            "error_code": "INELIGIBLE_FOR_RETURN",
            "requires_escalation": False,
        }

    if order.payment_status != "paid":
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Paid Order Return Policy",
            "reason": f"Order payment status is '{order.payment_status}', so it is not eligible for return.",
            "error_code": "INELIGIBLE_FOR_RETURN",
            "requires_escalation": False,
        }

    if not order.items:
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Standard Return Policy",
            "reason": "No items found on this order.",
            "error_code": "INELIGIBLE_FOR_RETURN",
            "requires_escalation": False,
        }

    already_returned = _already_returned_by_order_item(ctx, order.order_id)
    order_items_by_product = {item.product_id.upper(): item for item in order.items}

    target_pairs: list[tuple[object, int]] = []
    if requested_items:
        merged_qty: dict[str, int] = {}
        for sel in requested_items:
            pid = sel.product_id.strip().upper()
            merged_qty[pid] = merged_qty.get(pid, 0) + sel.quantity

        for pid, qty in merged_qty.items():
            item = order_items_by_product.get(pid)
            if item is None:
                return {
                    "order_id": order.order_id,
                    "eligible": False,
                    "applicable_policy": "Order Item Validation Policy",
                    "reason": f"Product {pid} is not part of order {order.order_id}.",
                    "error_code": "INVALID_RETURN_ITEM",
                    "requires_escalation": False,
                }
            remaining = item.quantity - already_returned.get(item.order_item_id, 0)
            if qty > remaining:
                return {
                    "order_id": order.order_id,
                    "eligible": False,
                    "applicable_policy": "Return Quantity Limit Policy",
                    "reason": (
                        f"Requested return quantity ({qty}) for {pid} exceeds remaining returnable quantity ({max(0, remaining)})."
                    ),
                    "error_code": "INVALID_RETURN_QUANTITY",
                    "requires_escalation": False,
                }
            target_pairs.append((item, qty))
    else:
        for item in order.items:
            remaining = item.quantity - already_returned.get(item.order_item_id, 0)
            if remaining > 0:
                target_pairs.append((item, remaining))

    if not target_pairs:
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": "Single Active Return Policy",
            "reason": "All items in this order have already been returned.",
            "error_code": "DUPLICATE_RETURN",
            "requires_escalation": False,
        }

    for item, _qty in target_pairs:
        if item.product and not item.product.is_returnable:
            return {
                "order_id": order.order_id,
                "eligible": False,
                "applicable_policy": "Non-Returnable Product Policy",
                "reason": f"'{item.product.name}' is marked non-returnable.",
                "error_code": "INELIGIBLE_FOR_RETURN",
                "requires_escalation": False,
            }

    windows = [item.product.return_window_days for item, _ in target_pairs if item.product]
    min_window = min(windows) if windows else 7
    delivery_ref = normalize_utc(order.estimated_delivery or order.order_date)
    days_since_delivery = max(0, (normalize_utc(ctx.current_time()) - delivery_ref).days)

    if days_since_delivery > min_window:
        return {
            "order_id": order.order_id,
            "eligible": False,
            "applicable_policy": f"{min_window}-Day Return Window Policy",
            "reason": (
                f"The {min_window}-day return window has expired "
                f"({days_since_delivery} days since delivery)."
            ),
            "days_since_delivery": days_since_delivery,
            "return_window_days": min_window,
            "error_code": "INELIGIBLE_FOR_RETURN",
            "requires_escalation": False,
        }

    refund_amount_cents = sum(qty * item.unit_price_cents for item, qty in target_pairs)
    selected_items = [
        {
            "order_item_id": item.order_item_id,
            "product_id": item.product_id,
            "product_name": item.product.name if item.product else item.product_id,
            "quantity": qty,
            "unit_price_cents": item.unit_price_cents,
            "line_refund_cents": qty * item.unit_price_cents,
        }
        for item, qty in target_pairs
    ]

    return {
        "order_id": order.order_id,
        "eligible": True,
        "applicable_policy": f"{min_window}-Day Return Window Policy",
        "reason": f"Order is delivered, paid, and within the {min_window}-day return window.",
        "days_since_delivery": days_since_delivery,
        "return_window_days": min_window,
        "refund_amount_cents": refund_amount_cents,
        "eligible_items": selected_items,
        "requires_escalation": False,
    }


def check_return_eligibility(ctx: ToolContext, params: CheckReturnEligibilityInput) -> ToolExecutionResult:
    """Check whether an order or specific item quantities are eligible for return."""
    order, err = get_authorized_order(ctx, params.order_id, tool_name="check_return_eligibility")
    if err is not None or order is None:
        return err  # type: ignore[return-value]

    assessment = evaluate_return_eligibility(ctx, order, requested_items=params.items)
    return ToolExecutionResult(
        tool_name="check_return_eligibility",
        success=True,
        data=assessment,
        requires_escalation=bool(assessment.get("requires_escalation")),
        escalation_reason=assessment["reason"] if assessment.get("requires_escalation") else None,
    )


def initiate_return(ctx: ToolContext, params: InitiateReturnInput) -> ToolExecutionResult:
    """Create a return record (and item-level return quantities) after eligibility and explicit confirmation."""
    order, err = get_authorized_order(
        ctx, params.order_id, tool_name="initiate_return", lock_for_update=True
    )
    if err is not None or order is None:
        return err  # type: ignore[return-value]

    pending = ctx.session.pending_confirmation
    effective_items = params.items
    if (
        effective_items is None
        and isinstance(pending, dict)
        and pending.get("action") == "initiate_return"
        and pending.get("order_id") == order.order_id
        and pending.get("items")
    ):
        effective_items = [ReturnItemSelection(**entry) for entry in pending["items"]]

    assessment = evaluate_return_eligibility(ctx, order, requested_items=effective_items)
    if not assessment["eligible"]:
        return ToolExecutionResult(
            tool_name="initiate_return",
            success=False,
            data=assessment,
            error=assessment["reason"],
            error_code=assessment.get("error_code", "INELIGIBLE_FOR_RETURN"),
            requires_escalation=bool(assessment.get("requires_escalation")),
            escalation_reason=assessment["reason"] if assessment.get("requires_escalation") else None,
        )

    refund_amount_cents = int(assessment["refund_amount_cents"])
    selected_items: list[dict] = list(assessment.get("eligible_items", []))

    confirmed_by_session = (
        isinstance(pending, dict)
        and pending.get("action") == "initiate_return"
        and pending.get("order_id") == order.order_id
        and ctx.user_confirmed_in_turn
        and params.customer_confirmation
    )
    if not confirmed_by_session:
        ctx.session.pending_confirmation = {
            "action": "initiate_return",
            "order_id": order.order_id,
            "return_reason": params.return_reason.strip(),
            "refund_amount_cents": refund_amount_cents,
            "items": [
                {"product_id": item["product_id"], "quantity": item["quantity"]}
                for item in selected_items
            ]
            if effective_items
            else None,
        }
        return ToolExecutionResult(
            tool_name="initiate_return",
            success=False,
            data={
                "order_id": order.order_id,
                "refund_amount_cents": refund_amount_cents,
                "selected_items": selected_items,
                "confirmation_required": True,
            },
            error=(
                f"Explicit confirmation required before initiating return for order {order.order_id} "
                f"(refund {refund_amount_cents / 100:.2f} {order.currency})."
            ),
            error_code="CONFIRMATION_REQUIRED",
        )

    return_id = f"RET{uuid.uuid4().hex[:8].upper()}"
    record = ReturnRecord(
        return_id=return_id,
        order_id=order.order_id,
        customer_id=order.customer_id,
        reason=params.return_reason.strip(),
        status="pending",
        refund_amount_cents=refund_amount_cents,
        created_at=ctx.current_time(),
    )
    ctx.db.add(record)
    for item in selected_items:
        ctx.db.add(
            ReturnItemRecord(
                return_id=return_id,
                order_item_id=int(item["order_item_id"]),
                product_id=str(item["product_id"]),
                quantity=int(item["quantity"]),
                unit_refund_cents=int(item["unit_price_cents"]),
            )
        )
    order.order_status = "return_requested"
    ctx.db.commit()
    ctx.session.pending_confirmation = None

    return ToolExecutionResult(
        tool_name="initiate_return",
        success=True,
        data={
            "return_id": record.return_id,
            "order_id": order.order_id,
            "status": record.status,
            "refund_amount_cents": record.refund_amount_cents,
            "currency": order.currency,
            "returned_items": selected_items,
        },
    )
