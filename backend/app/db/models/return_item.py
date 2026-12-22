from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base

if TYPE_CHECKING:
    from backend.app.db.models.order_item import OrderItem
    from backend.app.db.models.product import Product
    from backend.app.db.models.return_record import ReturnRecord


class ReturnItemRecord(Base):
    """Line-item return quantity and prorated refund amount belonging to a ReturnRecord."""

    __tablename__ = "return_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="return_item_quantity_positive"),
        CheckConstraint("unit_refund_cents >= 0", name="return_item_unit_refund_non_negative"),
    )

    return_item_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    return_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("returns.return_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    order_item_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("order_items.order_item_id", ondelete="RESTRICT"),
        nullable=False,
    )
    product_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("products.product_id", ondelete="RESTRICT"),
        nullable=False,
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_refund_cents: Mapped[int] = mapped_column(Integer, nullable=False)

    return_record: Mapped[ReturnRecord] = relationship("ReturnRecord", back_populates="items")
    order_item: Mapped[OrderItem] = relationship("OrderItem")
    product: Mapped[Product] = relationship("Product")
