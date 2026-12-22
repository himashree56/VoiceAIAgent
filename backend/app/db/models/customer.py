from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, utc_now

if TYPE_CHECKING:
    from backend.app.db.models.order import Order
    from backend.app.db.models.return_record import ReturnRecord
    from backend.app.db.models.support_ticket import SupportTicket


class Customer(Base):
    """Customer profile record (synthetic demo data; PII never exposed in voice output)."""

    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    phone_last4: Mapped[str | None] = mapped_column(String(4), nullable=True)
    preferred_language: Mapped[str] = mapped_column(
        String(10), nullable=False, default="en", server_default="en"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )

    orders: Mapped[list[Order]] = relationship(
        "Order",
        back_populates="customer",
        cascade="save-update, merge",
        passive_deletes=True,
    )
    returns: Mapped[list[ReturnRecord]] = relationship(
        "ReturnRecord",
        back_populates="customer",
        cascade="save-update, merge",
        passive_deletes=True,
    )
    support_tickets: Mapped[list[SupportTicket]] = relationship(
        "SupportTicket",
        back_populates="customer",
        cascade="save-update, merge",
        passive_deletes=True,
    )
