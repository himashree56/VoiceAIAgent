from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, utc_now

if TYPE_CHECKING:
    from backend.app.db.models.customer import Customer
    from backend.app.db.models.order import Order
    from backend.app.db.models.return_item import ReturnItemRecord


ACTIVE_RETURN_STATUSES = ("pending", "approved", "processing")


class ReturnRecord(Base):
    """Return request record with partial unique index preventing duplicate active returns per order."""

    __tablename__ = "returns"
    __table_args__ = (
        CheckConstraint("refund_amount_cents >= 0", name="refund_amount_non_negative"),
        Index(
            "uq_returns_active_order",
            "order_id",
            unique=True,
            postgresql_where=text("status IN ('pending', 'approved', 'processing')"),
        ),
    )

    return_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    order_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("orders.order_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    customer_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("customers.customer_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default="pending"
    )
    refund_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )

    order: Mapped[Order] = relationship("Order", back_populates="returns")
    customer: Mapped[Customer] = relationship("Customer", back_populates="returns")
    items: Mapped[list[ReturnItemRecord]] = relationship(
        "ReturnItemRecord", back_populates="return_record", cascade="all, delete-orphan"
    )
