from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, CheckConstraint, DateTime, Integer, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, utc_now

if TYPE_CHECKING:
    from backend.app.db.models.order_item import OrderItem


class Product(Base):
    """E-commerce product catalog record using integer currency units (paise/cents)."""

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("price_cents >= 0", name="price_cents_non_negative"),
        CheckConstraint("stock >= 0", name="stock_non_negative"),
        CheckConstraint("return_window_days >= 0", name="return_window_non_negative"),
        CheckConstraint("warranty_months >= 0", name="warranty_months_non_negative"),
    )

    product_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    price_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="INR", server_default="INR")
    stock: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    return_window_days: Mapped[int] = mapped_column(Integer, nullable=False, default=7, server_default="7")
    warranty_months: Mapped[int] = mapped_column(Integer, nullable=False, default=12, server_default="12")
    is_returnable: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )

    order_items: Mapped[list[OrderItem]] = relationship(
        "OrderItem",
        back_populates="product",
        cascade="save-update, merge",
        passive_deletes=True,
    )
