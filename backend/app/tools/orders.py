from __future__ import annotations

from pydantic import BaseModel, Field

from backend.app.tools.common import ToolContext, ToolExecutionResult, get_authorized_order


class OrderIdInput(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=32, description="Order ID such as ORD1005")


def get_order_status(ctx: ToolContext, params: OrderIdInput) -> ToolExecutionResult:
    """Retrieve order tracking status, order date, and estimated delivery."""
    order, err = get_authorized_order(ctx, params.order_id, tool_name="get_order_status")
    if err is not None or order is None:
        return err  # type: ignore[return-value]

    return ToolExecutionResult(
        tool_name="get_order_status",
        success=True,
        data={
            "order_id": order.order_id,
            "order_status": order.order_status,
            "order_date": order.order_date.date().isoformat(),
            "estimated_delivery": (
                order.estimated_delivery.date().isoformat() if order.estimated_delivery else None
            ),
            "tracking_number_masked": order.tracking_number_masked,
        },
    )


def get_order_details(ctx: ToolContext, params: OrderIdInput) -> ToolExecutionResult:
    """Retrieve ordered items, quantities, payment status, and order status without exposing PII."""
    order, err = get_authorized_order(ctx, params.order_id, tool_name="get_order_details")
    if err is not None or order is None:
        return err  # type: ignore[return-value]

    items_payload = [
        {
            "product_id": item.product_id,
            "product_name": item.product.name if item.product else item.product_id,
            "quantity": item.quantity,
            "unit_price_cents": item.unit_price_cents,
        }
        for item in order.items
    ]

    return ToolExecutionResult(
        tool_name="get_order_details",
        success=True,
        data={
            "order_id": order.order_id,
            "order_status": order.order_status,
            "payment_status": order.payment_status,
            "total_amount_cents": order.total_amount_cents,
            "currency": order.currency,
            "items": items_payload,
        },
    )
