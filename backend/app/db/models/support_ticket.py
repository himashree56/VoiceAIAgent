from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, ForeignKey, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, utc_now

if TYPE_CHECKING:
    from backend.app.db.models.customer import Customer
    from backend.app.db.models.order import Order


class SupportTicket(Base):
    """Customer support and escalation ticket record."""

    __tablename__ = "support_tickets"

    ticket_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    customer_id: Mapped[str | None] = mapped_column(
        String(32),
        ForeignKey("customers.customer_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    order_id: Mapped[str | None] = mapped_column(
        String(32),
        ForeignKey("orders.order_id", ondelete="SET NULL"),
        nullable=True,
    )
    issue_summary: Mapped[str] = mapped_column(Text, nullable=False)
    escalation_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    priority: Mapped[str] = mapped_column(
        String(20), nullable=False, default="normal", server_default="normal"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="open", server_default="open", index=True
    )
    is_local_simulation: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )

    customer: Mapped[Customer | None] = relationship("Customer", back_populates="support_tickets")
    order: Mapped[Order | None] = relationship("Order", back_populates="support_tickets")
