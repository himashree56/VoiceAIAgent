"""Idempotent synthetic seed script for VoxAssist PostgreSQL database."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

# Allow running directly as `python backend/scripts/seed_database.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.models import Customer, Order, OrderItem, Product, ReturnRecord
from backend.app.db.session import create_session_factory


@dataclass
class EntityCounts:
    inserted: int = 0
    updated: int = 0
    skipped: int = 0


@dataclass
class SeedSummary:
    customers: EntityCounts = field(default_factory=EntityCounts)
    products: EntityCounts = field(default_factory=EntityCounts)
    orders: EntityCounts = field(default_factory=EntityCounts)
    order_items: EntityCounts = field(default_factory=EntityCounts)
    returns: EntityCounts = field(default_factory=EntityCounts)


def _values_equal(current, target) -> bool:
    if isinstance(current, datetime) and isinstance(target, datetime):
        c_utc = current.replace(tzinfo=timezone.utc) if current.tzinfo is None else current.astimezone(timezone.utc)
        t_utc = target.replace(tzinfo=timezone.utc) if target.tzinfo is None else target.astimezone(timezone.utc)
        return c_utc == t_utc
    return current == target


def _upsert_by_pk(session: Session, model_cls, pk_value: str, data: dict, counts: EntityCounts) -> None:
    existing = session.get(model_cls, pk_value)
    if existing is None:
        session.add(model_cls(**data))
        counts.inserted += 1
        return

    changed = False
    for key, value in data.items():
        if key == "created_at":
            continue
        if not _values_equal(getattr(existing, key), value):
            setattr(existing, key, value)
            changed = True

    if changed:
        counts.updated += 1
    else:
        counts.skipped += 1


def build_seed_dataset(now: datetime | None = None) -> dict:
    """Build deterministic synthetic e-commerce records covering all 7 Phase 3A scenarios."""
    ref_time = now or datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)

    customers = [
        {
            "customer_id": "CUST101",
            "name": "Aarav Sharma",
            "email": "aarav.sharma@example.test",
            "phone_last4": "4821",
            "preferred_language": "en",
            "created_at": ref_time - timedelta(days=90),
        },
        {
            "customer_id": "CUST102",
            "name": "Priya Nair",
            "email": "priya.nair@example.test",
            "phone_last4": "7390",
            "preferred_language": "hi",
            "created_at": ref_time - timedelta(days=75),
        },
        {
            "customer_id": "CUST103",
            "name": "Karthik Reddy",
            "email": "karthik.reddy@example.test",
            "phone_last4": "1154",
            "preferred_language": "te",
            "created_at": ref_time - timedelta(days=60),
        },
    ]

    products = [
        {
            "product_id": "PROD201",
            "name": "AeroBook Pro 14 Laptop",
            "category": "Electronics",
            "description": "14-inch aluminum ultrabook with 16GB RAM and 512GB NVMe SSD.",
            "price_cents": 6499900,
            "currency": "INR",
            "stock": 15,
            "return_window_days": 14,
            "warranty_months": 12,
            "is_returnable": True,
            "created_at": ref_time - timedelta(days=120),
        },
        {
            "product_id": "PROD202",
            "name": "PulseBuds Wireless ANC",
            "category": "Electronics",
            "description": "Active noise-cancelling true wireless earbuds with 30-hour case.",
            "price_cents": 499900,
            "currency": "INR",
            "stock": 42,
            "return_window_days": 14,
            "warranty_months": 12,
            "is_returnable": True,
            "created_at": ref_time - timedelta(days=110),
        },
        {
            "product_id": "PROD203",
            "name": "EcoTherm Flask",
            "category": "Home",
            "description": "750ml double-wall stainless steel insulated water flask.",
            "price_cents": 129900,
            "currency": "INR",
            "stock": 85,
            "return_window_days": 30,
            "warranty_months": 6,
            "is_returnable": True,
            "created_at": ref_time - timedelta(days=100),
        },
        {
            "product_id": "PROD204",
            "name": "Digital Gift Voucher",
            "category": "Gift Voucher",
            "description": "Instant electronic store credit voucher. Non-returnable once issued.",
            "price_cents": 200000,
            "currency": "INR",
            "stock": 999,
            "return_window_days": 0,
            "warranty_months": 0,
            "is_returnable": False,
            "created_at": ref_time - timedelta(days=95),
        },
    ]

    orders = [
        # 1. Eligible return (delivered 4 days ago, 14-day window)
        {
            "order_id": "ORD1001",
            "customer_id": "CUST101",
            "order_status": "delivered",
            "payment_status": "paid",
            "total_amount_cents": 499900,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=7),
            "estimated_delivery": ref_time - timedelta(days=4),
            "tracking_number_masked": "TRK-****-4101",
            "created_at": ref_time - timedelta(days=7),
        },
        # 2. Expired return window (delivered 28 days ago, 14-day window)
        {
            "order_id": "ORD1002",
            "customer_id": "CUST101",
            "order_status": "delivered",
            "payment_status": "paid",
            "total_amount_cents": 6499900,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=32),
            "estimated_delivery": ref_time - timedelta(days=28),
            "tracking_number_masked": "TRK-****-4102",
            "created_at": ref_time - timedelta(days=32),
        },
        # 3. Non-returnable product (Digital Gift Voucher)
        {
            "order_id": "ORD1003",
            "customer_id": "CUST102",
            "order_status": "delivered",
            "payment_status": "paid",
            "total_amount_cents": 200000,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=3),
            "estimated_delivery": ref_time - timedelta(days=3),
            "tracking_number_masked": None,
            "created_at": ref_time - timedelta(days=3),
        },
        # 4. Cancelled / refunded order
        {
            "order_id": "ORD1004",
            "customer_id": "CUST102",
            "order_status": "cancelled",
            "payment_status": "refunded",
            "total_amount_cents": 259800,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=10),
            "estimated_delivery": None,
            "tracking_number_masked": None,
            "created_at": ref_time - timedelta(days=10),
        },
        # 5. In-transit order
        {
            "order_id": "ORD1005",
            "customer_id": "CUST101",
            "order_status": "in_transit",
            "payment_status": "paid",
            "total_amount_cents": 6499900,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=2),
            "estimated_delivery": ref_time + timedelta(days=3),
            "tracking_number_masked": "TRK-****-8821",
            "created_at": ref_time - timedelta(days=2),
        },
        # 6. Disputed payment
        {
            "order_id": "ORD1006",
            "customer_id": "CUST103",
            "order_status": "processing",
            "payment_status": "disputed",
            "total_amount_cents": 6499900,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=1),
            "estimated_delivery": ref_time + timedelta(days=5),
            "tracking_number_masked": None,
            "created_at": ref_time - timedelta(days=1),
        },
        # 7. Order with an existing active return (RET5001)
        {
            "order_id": "ORD1007",
            "customer_id": "CUST103",
            "order_status": "return_requested",
            "payment_status": "paid",
            "total_amount_cents": 499900,
            "currency": "INR",
            "order_date": ref_time - timedelta(days=8),
            "estimated_delivery": ref_time - timedelta(days=5),
            "tracking_number_masked": "TRK-****-7719",
            "created_at": ref_time - timedelta(days=8),
        },
    ]

    order_items = [
        {"order_id": "ORD1001", "product_id": "PROD202", "quantity": 1, "unit_price_cents": 499900},
        {"order_id": "ORD1002", "product_id": "PROD201", "quantity": 1, "unit_price_cents": 6499900},
        {"order_id": "ORD1003", "product_id": "PROD204", "quantity": 1, "unit_price_cents": 200000},
        {"order_id": "ORD1004", "product_id": "PROD203", "quantity": 2, "unit_price_cents": 129900},
        {"order_id": "ORD1005", "product_id": "PROD201", "quantity": 1, "unit_price_cents": 6499900},
        {"order_id": "ORD1006", "product_id": "PROD201", "quantity": 1, "unit_price_cents": 6499900},
        {"order_id": "ORD1007", "product_id": "PROD202", "quantity": 1, "unit_price_cents": 499900},
    ]

    returns = [
        {
            "return_id": "RET5001",
            "order_id": "ORD1007",
            "customer_id": "CUST103",
            "reason": "Left earbud intermittent audio dropout",
            "status": "pending",
            "refund_amount_cents": 499900,
            "created_at": ref_time - timedelta(days=2),
        }
    ]

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "returns": returns,
    }


def seed_database(session: Session, *, now: datetime | None = None) -> SeedSummary:
    """Insert or update deterministic synthetic data idempotently without deleting existing records."""
    dataset = build_seed_dataset(now=now)
    summary = SeedSummary()

    try:
        for row in dataset["customers"]:
            _upsert_by_pk(session, Customer, row["customer_id"], row, summary.customers)

        for row in dataset["products"]:
            _upsert_by_pk(session, Product, row["product_id"], row, summary.products)

        session.flush()

        for row in dataset["orders"]:
            _upsert_by_pk(session, Order, row["order_id"], row, summary.orders)

        session.flush()

        for row in dataset["order_items"]:
            existing_item = session.execute(
                select(OrderItem).where(
                    OrderItem.order_id == row["order_id"],
                    OrderItem.product_id == row["product_id"],
                )
            ).scalar_one_or_none()
            if existing_item is None:
                session.add(OrderItem(**row))
                summary.order_items.inserted += 1
            elif (
                existing_item.quantity != row["quantity"]
                or existing_item.unit_price_cents != row["unit_price_cents"]
            ):
                existing_item.quantity = row["quantity"]
                existing_item.unit_price_cents = row["unit_price_cents"]
                summary.order_items.updated += 1
            else:
                summary.order_items.skipped += 1

        for row in dataset["returns"]:
            _upsert_by_pk(session, ReturnRecord, row["return_id"], row, summary.returns)

        session.commit()
    except Exception:
        session.rollback()
        raise

    return summary


def format_summary(summary: SeedSummary) -> str:
    lines = ["Seed summary:"]
    for name in ("customers", "products", "orders", "order_items", "returns"):
        counts = getattr(summary, name)
        lines.append(
            f"  - {name}: inserted={counts.inserted}, updated={counts.updated}, skipped={counts.skipped}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    session_factory = create_session_factory()
    with session_factory() as db_session:
        result = seed_database(db_session)
    print(format_summary(result))
