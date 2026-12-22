from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from backend.app.tools.cancellations import (
    CancelOrderInput,
    cancel_order,
    check_cancellation_eligibility,
)
from backend.app.tools.catalog import ProductQueryInput, get_product_information
from backend.app.tools.common import ToolContext, ToolExecutionResult
from backend.app.tools.orders import OrderIdInput, get_order_details, get_order_status
from backend.app.tools.returns import (
    CheckReturnEligibilityInput,
    InitiateReturnInput,
    check_return_eligibility,
    initiate_return,
)
from backend.app.tools.support import (
    CreateSupportTicketInput,
    EscalateToHumanInput,
    SearchFaqInput,
    create_support_ticket,
    escalate_to_human,
    search_faq,
)


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], ToolExecutionResult]


class ToolRegistry:
    """Central registry validating tool inputs and executing backend functions safely."""

    def __init__(self, tools: list[RegisteredTool] | None = None) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        for tool in tools or self._default_tools():
            self._tools[tool.name] = tool

    @staticmethod
    def _default_tools() -> list[RegisteredTool]:
        return [
            RegisteredTool(
                name="get_order_status",
                description="Get current order status, order date, and estimated delivery date for an order ID.",
                input_model=OrderIdInput,
                handler=get_order_status,
            ),
            RegisteredTool(
                name="get_order_details",
                description="Get product items, quantities, payment status, and total amount for an order ID.",
                input_model=OrderIdInput,
                handler=get_order_details,
            ),
            RegisteredTool(
                name="check_return_eligibility",
                description="Check whether an order or specific item quantities are eligible for return according to store policy and DB state.",
                input_model=CheckReturnEligibilityInput,
                handler=check_return_eligibility,
            ),
            RegisteredTool(
                name="initiate_return",
                description="Initiate a return for an eligible order after explicit customer confirmation.",
                input_model=InitiateReturnInput,
                handler=initiate_return,
            ),
            RegisteredTool(
                name="check_cancellation_eligibility",
                description="Check whether a pending or processing order can be cancelled.",
                input_model=OrderIdInput,
                handler=check_cancellation_eligibility,
            ),
            RegisteredTool(
                name="cancel_order",
                description="Cancel an eligible order after explicit customer confirmation.",
                input_model=CancelOrderInput,
                handler=cancel_order,
            ),
            RegisteredTool(
                name="get_product_information",
                description="Look up product description, price, warranty, and stock availability by ID or name.",
                input_model=ProductQueryInput,
                handler=get_product_information,
            ),
            RegisteredTool(
                name="search_faq",
                description="Search store shipping, return, refund, cancellation, payment, or warranty policies.",
                input_model=SearchFaqInput,
                handler=search_faq,
            ),
            RegisteredTool(
                name="create_support_ticket",
                description="Create a customer support ticket for follow-up.",
                input_model=CreateSupportTicketInput,
                handler=create_support_ticket,
            ),
            RegisteredTool(
                name="escalate_to_human",
                description="Escalate the conversation to a human support agent and create a support ticket.",
                input_model=EscalateToHumanInput,
                handler=escalate_to_human,
            ),
        ]

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    @staticmethod
    def _compact_schema(obj: Any, *, minimal: bool = False) -> Any:
        skip_keys = {"title"}
        if minimal:
            skip_keys |= {"minLength", "maxLength", "default", "additionalProperties"}
        if isinstance(obj, dict):
            return {
                k: ToolRegistry._compact_schema(v, minimal=minimal)
                for k, v in obj.items()
                if k not in skip_keys
            }
        if isinstance(obj, list):
            return [ToolRegistry._compact_schema(item, minimal=minimal) for item in obj]
        return obj

    def to_openai_tools(
        self,
        *,
        allowed_names: set[str] | None = None,
        minimal: bool = False,
    ) -> list[dict[str, Any]]:
        """Return OpenAI/Ollama-compatible JSON schemas for all or selected registered tools."""
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            if allowed_names is not None and tool.name not in allowed_names:
                continue
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": self._compact_schema(
                            tool.input_model.model_json_schema(), minimal=minimal
                        ),
                    },
                }
            )
        return schemas

    def execute(
        self, name: str, raw_arguments: dict[str, Any] | None, ctx: ToolContext
    ) -> ToolExecutionResult:
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                error=f"Unknown tool '{name}'.",
                error_code="UNKNOWN_TOOL",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        try:
            validated = tool.input_model.model_validate(raw_arguments or {})
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                error=f"Invalid tool arguments: {exc.errors()[0].get('msg', 'validation error')}",
                error_code="INVALID_ARGUMENTS",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        try:
            result = tool.handler(ctx, validated)
        except SQLAlchemyError:
            ctx.db.rollback()
            result = ToolExecutionResult(
                tool_name=name,
                success=False,
                error="Database error while executing the requested operation.",
                error_code="DB_ERROR",
            )

        result.duration_ms = (time.perf_counter() - started) * 1000.0
        return result
