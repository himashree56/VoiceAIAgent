from __future__ import annotations

from datetime import timedelta
from typing import Literal
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.app.db.models import SupportTicket
from backend.app.tools.common import ToolContext, ToolExecutionResult, normalize_utc


class SearchFaqInput(BaseModel):
    question: str = Field(..., min_length=3, max_length=300, description="Customer policy or FAQ question")
    category_filter: str | None = Field(default=None, max_length=60)


class CreateSupportTicketInput(BaseModel):
    issue: str = Field(..., min_length=5, max_length=300, description="Short issue description")
    conversation_summary: str = Field(
        ..., min_length=5, max_length=1000, description="Concise summary of the customer issue"
    )
    order_id: str | None = Field(default=None, max_length=32)


class EscalateToHumanInput(BaseModel):
    reason: str = Field(..., min_length=3, max_length=255, description="Reason for escalating to human")
    conversation_summary: str = Field(
        ..., min_length=5, max_length=1000, description="Summary of conversation for human agent"
    )
    priority: Literal["low", "normal", "high", "urgent"] = "normal"


def search_faq(ctx: ToolContext, params: SearchFaqInput) -> ToolExecutionResult:
    """Retrieve grounded policy/FAQ information via injected RAG retriever."""
    if ctx.faq_retriever is None:
        return ToolExecutionResult(
            tool_name="search_faq",
            success=True,
            data={
                "found": False,
                "passages": [],
                "confidence": "none",
                "note": "Knowledge base retrieval index is not initialized yet.",
            },
        )

    try:
        result = ctx.faq_retriever(params.question, params.category_filter)
    except Exception:
        return ToolExecutionResult(
            tool_name="search_faq",
            success=False,
            error="Knowledge base retrieval service is temporarily unavailable.",
            error_code="RAG_INDEX_UNAVAILABLE",
        )
    return ToolExecutionResult(tool_name="search_faq", success=True, data=result)


def create_support_ticket(ctx: ToolContext, params: CreateSupportTicketInput) -> ToolExecutionResult:
    """Persist a support ticket while preventing duplicate tickets within the same session."""
    cleaned_issue = params.issue.strip()
    cleaned_order_id = params.order_id.strip().upper() if params.order_id else ctx.session.active_order_id

    now = ctx.current_time()
    recent_cutoff = normalize_utc(now) - timedelta(minutes=5)
    existing = ctx.db.execute(
        select(SupportTicket).where(
            SupportTicket.session_id == ctx.session.session_id,
            SupportTicket.issue_summary == cleaned_issue,
            SupportTicket.status == "open",
        )
    ).scalar_one_or_none()

    if existing is not None and normalize_utc(existing.created_at) >= recent_cutoff:
        return ToolExecutionResult(
            tool_name="create_support_ticket",
            success=False,
            data={"existing_ticket_id": existing.ticket_id},
            error=f"A support ticket ({existing.ticket_id}) already exists for this issue.",
            error_code="DUPLICATE_TICKET",
        )

    ticket_id = f"TKT{uuid.uuid4().hex[:8].upper()}"
    ticket = SupportTicket(
        ticket_id=ticket_id,
        session_id=ctx.session.session_id,
        customer_id=ctx.session.verified_customer_id,
        order_id=cleaned_order_id,
        issue_summary=cleaned_issue,
        escalation_reason=None,
        priority="normal",
        status="open",
        is_local_simulation=True,
        created_at=now,
    )
    crm_result = None
    if ctx.crm_dispatcher is not None and getattr(ctx.crm_dispatcher, "is_configured", False):
        crm_result = ctx.crm_dispatcher.dispatch_ticket(
            "ticket_created",
            {
                "ticket_id": ticket_id,
                "session_id": ctx.session.session_id,
                "customer_id": ctx.session.verified_customer_id,
                "order_id": cleaned_order_id,
                "issue_summary": cleaned_issue,
                "priority": "normal",
            },
        )
        if crm_result.delivered:
            ticket.is_local_simulation = False

    ctx.db.add(ticket)
    ctx.db.commit()
    ctx.session.ticket_id = ticket_id

    response_data: dict = {
        "ticket_id": ticket.ticket_id,
        "status": ticket.status,
        "is_local_simulation": ticket.is_local_simulation,
    }
    if crm_result is not None and crm_result.configured:
        response_data["crm_delivered"] = crm_result.delivered
        if crm_result.external_ticket_id:
            response_data["crm_external_ticket_id"] = crm_result.external_ticket_id
        if crm_result.error:
            response_data["crm_error"] = crm_result.error

    return ToolExecutionResult(
        tool_name="create_support_ticket",
        success=True,
        data=response_data,
    )


def escalate_to_human(ctx: ToolContext, params: EscalateToHumanInput) -> ToolExecutionResult:
    """Stop automated workflow, persist an escalated support ticket, and queue local handoff."""
    now = ctx.current_time()
    ticket_id = f"TKT{uuid.uuid4().hex[:8].upper()}"
    ticket = SupportTicket(
        ticket_id=ticket_id,
        session_id=ctx.session.session_id,
        customer_id=ctx.session.verified_customer_id,
        order_id=ctx.session.active_order_id,
        issue_summary=params.conversation_summary.strip(),
        escalation_reason=params.reason.strip(),
        priority=params.priority,
        status="escalated_local_queue",
        is_local_simulation=True,
        created_at=now,
    )
    crm_result = None
    if ctx.crm_dispatcher is not None and getattr(ctx.crm_dispatcher, "is_configured", False):
        crm_result = ctx.crm_dispatcher.dispatch_ticket(
            "ticket_escalated",
            {
                "ticket_id": ticket_id,
                "session_id": ctx.session.session_id,
                "customer_id": ctx.session.verified_customer_id,
                "order_id": ctx.session.active_order_id,
                "issue_summary": params.conversation_summary.strip(),
                "escalation_reason": params.reason.strip(),
                "priority": params.priority,
            },
        )
        if crm_result.delivered:
            ticket.is_local_simulation = False
            ticket.status = "escalated_crm"

    ctx.db.add(ticket)
    ctx.db.commit()

    ctx.session.escalated = True
    ctx.session.ticket_id = ticket_id
    ctx.session.pending_confirmation = None

    esc_data: dict = {
        "escalation_status": "dispatched_to_crm" if not ticket.is_local_simulation else "queued_local_demo",
        "ticket_id": ticket_id,
        "priority": params.priority,
        "is_local_simulation": ticket.is_local_simulation,
    }
    if crm_result is not None and crm_result.configured:
        esc_data["crm_delivered"] = crm_result.delivered
        if crm_result.external_ticket_id:
            esc_data["crm_external_ticket_id"] = crm_result.external_ticket_id
        if crm_result.error:
            esc_data["crm_error"] = crm_result.error

    return ToolExecutionResult(
        tool_name="escalate_to_human",
        success=True,
        data=esc_data,
    )
