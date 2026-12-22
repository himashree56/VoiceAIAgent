"""Add return_items table for item-level return quantities.

Revision ID: 20261220_0002
Revises: 20261219_0001
Create Date: 2026-12-20 00:35:00+00:00

"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20261220_0002"
down_revision = "20261219_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "return_items",
        sa.Column("return_item_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("return_id", sa.String(length=32), nullable=False),
        sa.Column("order_item_id", sa.Integer(), nullable=False),
        sa.Column("product_id", sa.String(length=32), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("unit_refund_cents", sa.Integer(), nullable=False),
        sa.CheckConstraint("quantity > 0", name=op.f("ck_return_items_return_item_quantity_positive")),
        sa.CheckConstraint(
            "unit_refund_cents >= 0",
            name=op.f("ck_return_items_return_item_unit_refund_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["return_id"],
            ["returns.return_id"],
            name=op.f("fk_return_items_return_id_returns"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["order_item_id"],
            ["order_items.order_item_id"],
            name=op.f("fk_return_items_order_item_id_order_items"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.product_id"],
            name=op.f("fk_return_items_product_id_products"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("return_item_id", name=op.f("pk_return_items")),
    )
    op.create_index(op.f("ix_return_items_return_id"), "return_items", ["return_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_return_items_return_id"), table_name="return_items")
    op.drop_table("return_items")
