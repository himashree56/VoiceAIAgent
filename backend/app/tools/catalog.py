from __future__ import annotations

from pydantic import BaseModel, Field
from sqlalchemy import or_, select

from backend.app.db.models import Product
from backend.app.tools.common import ToolContext, ToolExecutionResult


class ProductQueryInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=120, description="Product ID or product name")


def get_product_information(ctx: ToolContext, params: ProductQueryInput) -> ToolExecutionResult:
    """Look up product details, description, pricing, warranty, and stock availability."""
    cleaned = params.query.strip()
    matches = ctx.db.execute(
        select(Product)
        .where(
            or_(
                Product.product_id == cleaned.upper(),
                Product.name.ilike(f"%{cleaned}%"),
                Product.category.ilike(f"%{cleaned}%"),
            )
        )
        .limit(5)
    ).scalars().all()

    if not matches:
        return ToolExecutionResult(
            tool_name="get_product_information",
            success=False,
            error=f"No product matching '{cleaned}' was found in the catalog.",
            error_code="PRODUCT_NOT_FOUND",
        )

    return ToolExecutionResult(
        tool_name="get_product_information",
        success=True,
        data={
            "matches": [
                {
                    "product_id": prod.product_id,
                    "name": prod.name,
                    "category": prod.category,
                    "description": prod.description,
                    "price_cents": prod.price_cents,
                    "currency": prod.currency,
                    "in_stock": prod.stock > 0,
                    "stock": prod.stock,
                    "return_window_days": prod.return_window_days,
                    "warranty_months": prod.warranty_months,
                    "is_returnable": prod.is_returnable,
                }
                for prod in matches
            ]
        },
    )
