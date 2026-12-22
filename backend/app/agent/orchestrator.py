from __future__ import annotations

from collections import Counter
from collections.abc import AsyncIterator, Callable
from datetime import datetime
import json
import re
import time
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.agent.prompts import build_system_prompt
from backend.app.agent.voice_parsers import normalize_spoken_entities, parse_voice_verification
from backend.app.db.models import Customer
from backend.app.llm.base import LLMMessage, LLMProvider, LLMResult, ToolCall
from backend.app.multilingual.language import SPEECH_LOCALES, detect_language
from backend.app.multilingual.messages import (
    ALREADY_ESCALATED_MESSAGES,
    CANCELLED_CONFIRMATION_MESSAGES,
    EMPTY_INPUT_MESSAGES,
    ESCALATED_NOW_MESSAGES,
    format_fast_path_tool_reply,
    get_localized_message,
)
from backend.app.services.session_store import LanguagePreference, SessionData, SupportedLanguage
from backend.app.speech.streaming_tts import IncrementalSpeechSplitter
from backend.app.tools.common import ToolContext, ToolExecutionResult
from backend.app.tools.registry import ToolRegistry


_AFFIRMATIVE_RE = re.compile(
    r"(?:^|\b)(yes|yeah|yep|yup|sure|confirm|confirmed|go ahead|proceed|please do|ok|okay|"
    r"haan|haa|ji|avunu|sare)(?:\b|$)|हाँ|जी\s*हाँ|ठीक\s*है|అవును|సరే",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"(?:^|\b)(no|nope|nah|cancel|stop|don't|do not|nevermind|never mind|"
    r"nahi|nahin|mat|vaddu|oddu)(?:\b|$)|नहीं|मत\s*करो|వద్దు|కాదు",
    re.IGNORECASE,
)
_HUMAN_ESCALATION_RE = re.compile(
    r"(?:^|\b)(human|real person|representative|supervisor|manager|agent|talk to someone|"
    r"speak to someone|escalate)(?:\b|$)|मानव\s*(?:सहायता|एजेंट|प्रतिनिधि)|इंसान\s*से\s*बात|"
    r"మనిషి|మానవ\s*(?:సహాయం|ఏజెంట్)",
    re.IGNORECASE,
)

INFRA_ERROR_CODES = {"DB_ERROR", "RAG_INDEX_UNAVAILABLE"}


class AgentTurnResult(BaseModel):
    """Final structured result of executing one customer turn through the orchestrator."""

    reply: str
    language: SupportedLanguage = "en"
    language_preference: LanguagePreference = "auto"
    speech_locale: str = "en-IN"
    is_code_switched: bool = False
    tools_used: list[str] = Field(default_factory=list)
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    escalated: bool = False
    ticket_id: str | None = None
    active_order_id: str | None = None
    verified_customer_id: str | None = None
    pending_confirmation: dict[str, Any] | None = None
    state_trace: list[str] = Field(default_factory=list)
    llm_duration_ms: float = 0.0
    total_turn_duration_ms: float = 0.0


class AgentOrchestrator:
    """Coordinates LLM reasoning, multilingual detection, tool execution, confirmation gates, and escalation."""

    def __init__(
        self,
        *,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        max_tool_steps: int = 4,
        max_history_turns: int = 8,
        faq_retriever: Callable[[str, str | None], dict[str, Any]] | None = None,
        crm_dispatcher: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm = llm_provider
        self._registry = tool_registry or ToolRegistry()
        self._max_tool_steps = max_tool_steps
        self._max_history_turns = max_history_turns
        self._faq_retriever = faq_retriever
        self._crm_dispatcher = crm_dispatcher
        self._clock = clock

    def _select_tools_for_step(
        self,
        *,
        cleaned_input: str,
        session: SessionData,
        step: int,
        tool_results: list[ToolExecutionResult],
        fast_path_executed: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Select compact relevant tools on CPU Ollama to keep latency low without changing mock/cloud behavior."""
        if getattr(self._llm, "provider_name", "") != "ollama":
            return self._registry.to_openai_tools()

        # Once a fast-path or prior tool call already ran, synthesize the spoken reply with tools=None (~2-4s).
        if fast_path_executed or (step >= 1 and any(tr.success for tr in tool_results)):
            return None

        text = cleaned_input.lower()
        has_order_id = bool(re.search(r"\bord\d{4,}\b", text))
        selected: set[str] = set()

        if session.pending_confirmation and session.pending_confirmation.get("action"):
            selected.add(str(session.pending_confirmation["action"]))

        if has_order_id or any(
            k in text
            for k in (
                "order",
                "status",
                "where",
                "track",
                "delivery",
                "deliver",
                "items",
                "details",
                "ऑर्डर",
                "स्थिति",
                "कहाँ",
                "ఆర్డర్",
                "ఎక్కడ",
                "స్టేటస్",
            )
        ):
            selected.update({"get_order_status", "get_order_details"})

        if any(
            k in text
            for k in ("return", "refund", "वापस", "रिटर्न", "रिफंड", "రిటర్న్", "వాపసు")
        ):
            if has_order_id or session.active_order_id:
                selected.update({"check_return_eligibility", "initiate_return"})
            else:
                selected.add("search_faq")

        if any(k in text for k in ("cancel", "रद्द", "రద్దు")):
            if has_order_id or session.active_order_id:
                selected.update({"check_cancellation_eligibility", "cancel_order"})
            else:
                selected.add("search_faq")

        if any(
            k in text
            for k in (
                "shipping",
                "policy",
                "faq",
                "warranty",
                "payment",
                "cod",
                "cash on delivery",
                "how many days",
                "how long",
                "पॉलिसी",
                "డెలివరీ",
                "వారంటీ",
                "कितने",
                "ఎన్ని",
            )
        ):
            selected.add("search_faq")

        if any(
            k in text
            for k in (
                "prod",
                "laptop",
                "aerobook",
                "pulsebuds",
                "earbuds",
                "flask",
                "ecotherm",
                "voucher",
                "price",
                "stock",
                "लैपटॉप",
                "ల్యాప్‌టాప్",
            )
        ):
            selected.add("get_product_information")

        if any(k in text for k in ("ticket", "complaint", "problem", "issue")):
            selected.update({"create_support_ticket", "escalate_to_human"})

        if not selected:
            return None

        return self._registry.to_openai_tools(allowed_names=selected, minimal=True)

    @staticmethod
    def _infer_fast_path_call(
        cleaned_input: str,
        session: SessionData,
        user_confirmed: bool,
    ) -> ToolCall | None:
        """Match clear single-intent customer queries directly to an authoritative backend tool for CPU speed."""
        if user_confirmed and isinstance(session.pending_confirmation, dict):
            action = str(session.pending_confirmation.get("action") or "")
            order_id = str(session.pending_confirmation.get("order_id") or "")
            if action == "initiate_return" and order_id:
                return ToolCall(
                    id="call_fast_confirm",
                    name="initiate_return",
                    arguments={
                        "order_id": order_id,
                        "return_reason": str(
                            session.pending_confirmation.get("return_reason") or "Customer confirmed return"
                        ),
                        "customer_confirmation": True,
                    },
                )
            if action == "cancel_order" and order_id:
                return ToolCall(
                    id="call_fast_confirm",
                    name="cancel_order",
                    arguments={
                        "order_id": order_id,
                        "cancellation_reason": str(
                            session.pending_confirmation.get("cancellation_reason")
                            or "Customer confirmed cancellation"
                        ),
                        "customer_confirmation": True,
                    },
                )

        text = normalize_spoken_entities(cleaned_input).lower()
        order_match = re.search(r"\b(ord\d{4,})\b", text, re.IGNORECASE)
        prod_match = re.search(r"\b(prod\d{4,})\b", text, re.IGNORECASE)
        order_id = order_match.group(1).upper() if order_match else session.active_order_id

        wants_return = any(
            k in text for k in ("return", "वापस", "रिटर्न", "వాపసు", "రిటర్న్", "తిరిగి", "wapas")
        )
        wants_cancel = any(k in text for k in ("cancel", "रद्द", "कैंसल", "రద్దు", "క్యాన్సల్"))
        wants_details = any(
            k in text
            for k in ("item", "items", "detail", "details", "what is in", "paid", "how much", "वस्तु", "వస్తువు")
        )
        wants_status = any(
            k in text
            for k in (
                "where",
                "status",
                "track",
                "check",
                "delivery",
                "deliver",
                "कहाँ",
                "स्थिति",
                "ఎక్కడ",
                "స్టేటస్",
                "kaha",
                "kahan",
                "ekkada",
            )
        )

        if wants_return and order_id and "policy" not in text and "पॉलिसी" not in text and "పాలసీ" not in text:
            asks_initiate = any(
                k in text
                for k in ("initiate", "start", "submit", "confirm", "process", "want to return", "because")
            )
            if asks_initiate:
                return ToolCall(
                    id="call_fast_1",
                    name="initiate_return",
                    arguments={
                        "order_id": order_id,
                        "return_reason": cleaned_input[:280],
                        "customer_confirmation": False,
                    },
                )
            return ToolCall(
                id="call_fast_1",
                name="check_return_eligibility",
                arguments={"order_id": order_id},
            )

        if wants_cancel and order_id and "policy" not in text and "पॉलिसी" not in text and "పాలసీ" not in text:
            return ToolCall(
                id="call_fast_1",
                name="check_cancellation_eligibility",
                arguments={"order_id": order_id},
            )

        if order_match:
            oid = order_match.group(1).upper()
            if wants_details:
                return ToolCall(id="call_fast_1", name="get_order_details", arguments={"order_id": oid})
            if wants_status or len(cleaned_input) <= 60:
                return ToolCall(id="call_fast_1", name="get_order_status", arguments={"order_id": oid})

        if prod_match:
            return ToolCall(
                id="call_fast_1",
                name="get_product_information",
                arguments={"query": prod_match.group(1).upper()},
            )

        for product_kw, product_query in (
            ("aerobook", "AeroBook Pro 14 Laptop"),
            ("laptop", "AeroBook Pro 14 Laptop"),
            ("लैपटॉप", "AeroBook Pro 14 Laptop"),
            ("ల్యాప్", "AeroBook Pro 14 Laptop"),
            ("pulsebuds", "PulseBuds Wireless ANC"),
            ("earbuds", "PulseBuds Wireless ANC"),
            ("ecotherm", "EcoTherm Flask"),
            ("flask", "EcoTherm Flask"),
            ("voucher", "Digital Gift Voucher"),
        ):
            if product_kw in text and "policy" not in text and "return" not in text:
                return ToolCall(
                    id="call_fast_1",
                    name="get_product_information",
                    arguments={"query": product_query},
                )

        if any(
            k in text
            for k in (
                "shipping",
                "delivery",
                "refund",
                "policy",
                "warranty",
                "payment",
                "cod",
                "cash on delivery",
                "how many days",
                "how long",
                "डिलीवरी",
                "शिपिंग",
                "रिटर्न",
                "रिफंड",
                "वारंटी",
                "पॉलिसी",
                "पेमेंट",
                "డెలివరీ",
                "షిప్పింగ్",
                "వారంటీ",
                "రీఫండ్",
                "పాలసీ",
                "rojulu",
                "enni",
                "paise",
                "paisa",
                "dabbulu",
                "wapas",
            )
        ):
            return ToolCall(id="call_fast_1", name="search_faq", arguments={"question": cleaned_input})

        return None

    def _run_fast_path_step(
        self,
        *,
        fast_call: ToolCall,
        ctx: ToolContext,
        cleaned_input: str,
        language: SupportedLanguage,
        is_code_switched: bool,
        tools_used: list[str],
        tool_results: list[ToolExecutionResult],
        sources: list[dict[str, Any]],
        state_trace: list[str],
        messages: list[LLMMessage],
    ) -> tuple[ToolExecutionResult, AgentTurnResult | None]:
        """Execute a fast-path tool call and append its structured context for single-call LLM phrasing."""
        state_trace.append("RETRIEVING" if fast_call.name == "search_faq" else "TOOL_EXECUTION")
        tool_res = self._registry.execute(fast_call.name, fast_call.arguments, ctx)
        tools_used.append(fast_call.name)
        tool_results.append(tool_res)
        ctx.session.tool_results.append(tool_res.model_dump())

        if tool_res.requires_escalation:
            escalation_result = self._trigger_escalation(
                ctx=ctx,
                reason=tool_res.escalation_reason
                or "Policy or payment dispute requires human review",
                summary=f"Customer asked: {cleaned_input}. Finding: {tool_res.error or tool_res.data.get('reason', '')}",
                priority="high",
                language=language,
                is_code_switched=is_code_switched,
                tools_used=tools_used,
                tool_results=tool_results,
                sources=sources,
                state_trace=state_trace,
            )
            ctx.session.append_turn(cleaned_input, escalation_result.reply)
            return tool_res, escalation_result

        if fast_call.name == "search_faq" and tool_res.success and tool_res.data.get("found"):
            for passage in tool_res.data.get("passages", []):
                sources.append(
                    {
                        "doc_id": passage.get("doc_id"),
                        "category": passage.get("category"),
                        "section": passage.get("section"),
                        "score": passage.get("score"),
                    }
                )

        tool_payload: dict[str, Any] = {
            "success": tool_res.success,
            "data": tool_res.data,
            "error": tool_res.error,
            "error_code": tool_res.error_code,
        }
        if fast_call.name == "search_faq" and tool_res.data.get("found"):
            context_lines = [
                f"[{p.get('doc_id')} | {p.get('section')}] {p.get('content')}"
                for p in tool_res.data.get("passages", [])
            ]
            tool_payload["policy_context"] = (
                "<policy_context>\n" + "\n".join(context_lines) + "\n</policy_context>"
            )
        messages.append(LLMMessage(role="assistant", content="", tool_calls=[fast_call]))
        messages.append(
            LLMMessage(
                role="tool",
                name=fast_call.name,
                tool_call_id=fast_call.id,
                content=json.dumps(tool_payload),
            )
        )
        return tool_res, None

    def _try_voice_verification(
        self,
        *,
        ctx: ToolContext,
        cleaned_input: str,
        active_lang: SupportedLanguage,
        is_code_switched: bool,
        state_trace: list[str],
        turn_started: float,
    ) -> AgentTurnResult | None:
        """Verify customer_id + phone_last4 spoken directly in voice/chat and auto-check pending order."""
        creds = parse_voice_verification(cleaned_input)
        if creds is None:
            return None

        cust_id, phone_last4 = creds
        customer = ctx.db.get(Customer, cust_id)
        tools_used: list[str] = ["verify_customer"]
        tool_results: list[ToolExecutionResult] = []
        state_trace.append("TOOL_EXECUTION")

        if customer is None or customer.phone_last4 != phone_last4:
            fail_reply = {
                "en": "I could not verify those credentials. Please check your customer ID and last 4 phone digits and try again.",
                "hi": "मैं उन विवरणों को सत्यापित नहीं कर सका। कृपया अपनी ग्राहक आईडी और फोन के आखिरी 4 अंक जांचकर फिर से प्रयास करें।",
                "te": "ఆ వివరాలను ధృవీకరించలేకపోయాను. దయచేసి మీ కస్టమర్ ఐడి మరియు ఫోన్ చివరి 4 అంకెలను తనిఖీ చేసి మళ్ళీ ప్రయత్నించండి.",
            }.get(active_lang, "I could not verify those credentials.")
            tool_results.append(
                ToolExecutionResult(
                    tool_name="verify_customer",
                    success=False,
                    error="Verification credentials did not match.",
                    error_code="VERIFICATION_FAILED",
                )
            )
            ctx.session.append_turn(cleaned_input, fail_reply)
            state_trace.append("SPEAKING")
            return AgentTurnResult(
                reply=fail_reply,
                language=active_lang,
                language_preference=ctx.session.language_preference,
                speech_locale=SPEECH_LOCALES[active_lang],
                is_code_switched=is_code_switched,
                tools_used=tools_used,
                tool_results=tool_results,
                verified_customer_id=ctx.session.verified_customer_id,
                active_order_id=ctx.session.active_order_id,
                state_trace=state_trace,
                llm_duration_ms=0.0,
                total_turn_duration_ms=round((time.perf_counter() - turn_started) * 1000.0, 2),
            )

        ctx.session.verified_customer_id = customer.customer_id
        resolved_lang: SupportedLanguage = active_lang
        if ctx.session.language_preference == "auto" and customer.preferred_language in (
            "en",
            "hi",
            "te",
        ):
            resolved_lang = customer.preferred_language  # type: ignore[assignment]
            ctx.session.detected_language = resolved_lang

        tool_results.append(
            ToolExecutionResult(
                tool_name="verify_customer",
                success=True,
                data={
                    "verified_customer_id": customer.customer_id,
                    "preferred_language": customer.preferred_language,
                },
            )
        )

        # Look for an order ID mentioned in this turn or recent user history and answer it immediately.
        recent_order_id = ctx.session.active_order_id
        norm_now = normalize_spoken_entities(cleaned_input)
        ord_now = re.search(r"\b(ORD\d{4,})\b", norm_now, re.IGNORECASE)
        if ord_now:
            recent_order_id = ord_now.group(1).upper()
        elif not recent_order_id:
            for msg in reversed(ctx.session.conversation_history[-6:]):
                if msg.role == "user":
                    norm_prev = normalize_spoken_entities(msg.content)
                    ord_prev = re.search(r"\b(ORD\d{4,})\b", norm_prev, re.IGNORECASE)
                    if ord_prev:
                        recent_order_id = ord_prev.group(1).upper()
                        break

        verified_prefix = {
            "en": f"Verified as {customer.customer_id}.",
            "hi": f"{customer.customer_id} के रूप में सत्यापित हो गया।",
            "te": f"{customer.customer_id} గా ధృవీకరించబడింది.",
        }.get(resolved_lang, f"Verified as {customer.customer_id}.")

        reply = verified_prefix + " " + {
            "en": "How can I help you today?",
            "hi": "मैं आपकी क्या मदद कर सकता हूँ?",
            "te": "నేను మీకు ఎలా సహాయం చేయగలను?",
        }.get(resolved_lang, "How can I help you today?")

        if recent_order_id:
            status_res = self._registry.execute(
                "get_order_status", {"order_id": recent_order_id}, ctx
            )
            tools_used.append("get_order_status")
            tool_results.append(status_res)
            status_text = format_fast_path_tool_reply(
                "get_order_status",
                success=status_res.success,
                data=status_res.data,
                error_code=status_res.error_code,
                error=status_res.error,
                language=resolved_lang,
            )
            if status_text:
                reply = f"{verified_prefix} {status_text}"

        ctx.session.append_turn(cleaned_input, reply)
        state_trace.append("SPEAKING")
        return AgentTurnResult(
            reply=reply,
            language=resolved_lang,
            language_preference=ctx.session.language_preference,
            speech_locale=SPEECH_LOCALES[resolved_lang],
            is_code_switched=is_code_switched,
            tools_used=tools_used,
            tool_results=tool_results,
            verified_customer_id=ctx.session.verified_customer_id,
            active_order_id=ctx.session.active_order_id,
            state_trace=state_trace,
            llm_duration_ms=0.0,
            total_turn_duration_ms=round((time.perf_counter() - turn_started) * 1000.0, 2),
        )

    def _trigger_escalation(
        self,
        *,
        ctx: ToolContext,
        reason: str,
        summary: str,
        priority: str,
        language: SupportedLanguage,
        is_code_switched: bool,
        tools_used: list[str],
        tool_results: list[ToolExecutionResult],
        sources: list[dict[str, Any]],
        state_trace: list[str],
    ) -> AgentTurnResult:
        state_trace.append("ESCALATED")
        esc_result = self._registry.execute(
            "escalate_to_human",
            {
                "reason": reason[:250],
                "conversation_summary": summary[:950],
                "priority": priority,
            },
            ctx,
        )
        tools_used.append("escalate_to_human")
        tool_results.append(esc_result)

        ticket_id = esc_result.data.get("ticket_id") or ctx.session.ticket_id or "PENDING"
        reply = get_localized_message(ESCALATED_NOW_MESSAGES, language, ticket_id=ticket_id)
        return AgentTurnResult(
            reply=reply,
            language=language,
            language_preference=ctx.session.language_preference,
            speech_locale=SPEECH_LOCALES[language],
            is_code_switched=is_code_switched,
            tools_used=tools_used,
            tool_results=tool_results,
            sources=sources,
            escalated=True,
            ticket_id=ticket_id,
            active_order_id=ctx.session.active_order_id,
            verified_customer_id=ctx.session.verified_customer_id,
            pending_confirmation=ctx.session.pending_confirmation,
            state_trace=state_trace,
        )

    async def run_turn(
        self,
        *,
        session: SessionData,
        user_text: str,
        db: Session,
    ) -> AgentTurnResult:
        turn_started = time.perf_counter()
        llm_duration_ms = 0.0
        cleaned_input = user_text.strip()
        state_trace: list[str] = ["THINKING"]
        tools_used: list[str] = []
        tool_results: list[ToolExecutionResult] = []
        sources: list[dict[str, Any]] = []

        detection = detect_language(
            cleaned_input,
            preference=session.language_preference,
            fallback=session.detected_language,
        )
        session.detected_language = detection.language
        active_lang = detection.language

        if not cleaned_input:
            return AgentTurnResult(
                reply=get_localized_message(EMPTY_INPUT_MESSAGES, active_lang),
                language=active_lang,
                language_preference=session.language_preference,
                speech_locale=detection.speech_locale,
                is_code_switched=False,
                active_order_id=session.active_order_id,
                verified_customer_id=session.verified_customer_id,
                pending_confirmation=session.pending_confirmation,
                state_trace=state_trace,
            )

        if session.escalated:
            state_trace.append("ESCALATED")
            ticket_ref = session.ticket_id or "pending"
            reply = get_localized_message(
                ALREADY_ESCALATED_MESSAGES, active_lang, ticket_id=ticket_ref
            )
            return AgentTurnResult(
                reply=reply,
                language=active_lang,
                language_preference=session.language_preference,
                speech_locale=detection.speech_locale,
                is_code_switched=detection.is_code_switched,
                escalated=True,
                ticket_id=session.ticket_id,
                active_order_id=session.active_order_id,
                verified_customer_id=session.verified_customer_id,
                pending_confirmation=session.pending_confirmation,
                state_trace=state_trace,
            )

        user_confirmed = False
        if session.pending_confirmation is not None:
            if _NEGATIVE_RE.search(cleaned_input):
                action_label = session.pending_confirmation.get("action", "request").replace("_", " ")
                order_id = session.pending_confirmation.get("order_id", "")
                session.pending_confirmation = None
                reply = get_localized_message(
                    CANCELLED_CONFIRMATION_MESSAGES,
                    active_lang,
                    action=action_label,
                    order_id=order_id,
                )
                session.append_turn(cleaned_input, reply)
                return AgentTurnResult(
                    reply=reply,
                    language=active_lang,
                    language_preference=session.language_preference,
                    speech_locale=detection.speech_locale,
                    is_code_switched=detection.is_code_switched,
                    active_order_id=session.active_order_id,
                    verified_customer_id=session.verified_customer_id,
                    pending_confirmation=None,
                    state_trace=state_trace,
                )
            if _AFFIRMATIVE_RE.search(cleaned_input):
                user_confirmed = True

        ctx = ToolContext(
            db=db,
            session=session,
            user_message=cleaned_input,
            user_confirmed_in_turn=user_confirmed,
            faq_retriever=self._faq_retriever,
            crm_dispatcher=self._crm_dispatcher,
            now=self._clock() if self._clock else None,
        )

        # Hands-free voice/chat customer verification (e.g. "Customer ID is C u s t 102 ... seven three nine zero")
        voice_verify_result = self._try_voice_verification(
            ctx=ctx,
            cleaned_input=cleaned_input,
            active_lang=active_lang,
            is_code_switched=detection.is_code_switched,
            state_trace=state_trace,
            turn_started=turn_started,
        )
        if voice_verify_result is not None:
            return voice_verify_result

        # Deterministic check: explicit customer request for a human agent
        if _HUMAN_ESCALATION_RE.search(cleaned_input):
            result = self._trigger_escalation(
                ctx=ctx,
                reason="Customer explicitly requested human support",
                summary=cleaned_input,
                priority="high",
                language=active_lang,
                is_code_switched=detection.is_code_switched,
                tools_used=tools_used,
                tool_results=tool_results,
                sources=sources,
                state_trace=state_trace,
            )
            session.append_turn(cleaned_input, result.reply)
            return result

        messages: list[LLMMessage] = [
            LLMMessage(
                role="system",
                content=build_system_prompt(session, is_code_switched=detection.is_code_switched),
            ),
        ]
        for hist_msg in session.get_recent_history(max_turns=self._max_history_turns):
            messages.append(LLMMessage(role=hist_msg.role, content=hist_msg.content))
        messages.append(
            LLMMessage(role="user", content=f"<customer_message>{cleaned_input}</customer_message>")
        )

        infra_failures: Counter[str] = Counter()
        repair_attempts = 0
        fast_path_executed = False

        if getattr(self._llm, "provider_name", "") == "ollama":
            fast_call = self._infer_fast_path_call(cleaned_input, session, user_confirmed)
            if fast_call is not None:
                tool_res, esc = self._run_fast_path_step(
                    fast_call=fast_call,
                    ctx=ctx,
                    cleaned_input=cleaned_input,
                    language=active_lang,
                    is_code_switched=detection.is_code_switched,
                    tools_used=tools_used,
                    tool_results=tool_results,
                    sources=sources,
                    state_trace=state_trace,
                    messages=messages,
                )
                if esc is not None:
                    return esc
                templated = format_fast_path_tool_reply(
                    fast_call.name,
                    success=tool_res.success,
                    data=tool_res.data,
                    error_code=tool_res.error_code,
                    error=tool_res.error,
                    language=active_lang,
                )
                if templated is not None:
                    session.append_turn(cleaned_input, templated)
                    state_trace.append("SPEAKING")
                    return AgentTurnResult(
                        reply=templated,
                        language=active_lang,
                        language_preference=session.language_preference,
                        speech_locale=detection.speech_locale,
                        is_code_switched=detection.is_code_switched,
                        tools_used=tools_used,
                        tool_results=tool_results,
                        sources=sources,
                        escalated=session.escalated,
                        ticket_id=session.ticket_id,
                        active_order_id=session.active_order_id,
                        verified_customer_id=session.verified_customer_id,
                        pending_confirmation=session.pending_confirmation,
                        state_trace=state_trace,
                        llm_duration_ms=0.0,
                        total_turn_duration_ms=round(
                            (time.perf_counter() - turn_started) * 1000.0, 2
                        ),
                    )
                fast_path_executed = True

        for _step in range(self._max_tool_steps):
            step_tools = self._select_tools_for_step(
                cleaned_input=cleaned_input,
                session=session,
                step=_step,
                tool_results=tool_results,
                fast_path_executed=fast_path_executed,
            )
            llm_call_started = time.perf_counter()
            llm_result = await self._llm.chat(messages, tools=step_tools)
            llm_duration_ms += llm_result.latency_ms or (
                (time.perf_counter() - llm_call_started) * 1000.0
            )

            if llm_result.malformed_tool_payload and not llm_result.tool_calls:
                if repair_attempts < 1:
                    repair_attempts += 1
                    messages.append(
                        LLMMessage(
                            role="system",
                            content=(
                                "Your previous tool call was malformed. Either emit a valid tool call "
                                "matching the schema or respond directly to the customer in 1 to 2 sentences."
                            ),
                        )
                    )
                    continue
                result = self._trigger_escalation(
                    ctx=ctx,
                    reason="Assistant could not produce a valid structured action",
                    summary=cleaned_input,
                    priority="normal",
                    language=active_lang,
                    is_code_switched=detection.is_code_switched,
                    tools_used=tools_used,
                    tool_results=tool_results,
                    sources=sources,
                    state_trace=state_trace,
                )
                session.append_turn(cleaned_input, result.reply)
                return result

            if not llm_result.tool_calls:
                reply = llm_result.content.strip() or (
                    "I'm not sure I have enough details to answer that. Would you like me to connect you to human support?"
                )
                session.append_turn(cleaned_input, reply)
                state_trace.append("SPEAKING")
                return AgentTurnResult(
                    reply=reply,
                    language=active_lang,
                    language_preference=session.language_preference,
                    speech_locale=detection.speech_locale,
                    is_code_switched=detection.is_code_switched,
                    tools_used=tools_used,
                    tool_results=tool_results,
                    sources=sources,
                    escalated=session.escalated,
                    ticket_id=session.ticket_id,
                    active_order_id=session.active_order_id,
                    verified_customer_id=session.verified_customer_id,
                    pending_confirmation=session.pending_confirmation,
                    state_trace=state_trace,
                    llm_duration_ms=round(llm_duration_ms, 2),
                    total_turn_duration_ms=round((time.perf_counter() - turn_started) * 1000.0, 2),
                )

            messages.append(
                LLMMessage(
                    role="assistant",
                    content=llm_result.content,
                    tool_calls=llm_result.tool_calls,
                )
            )

            for call in llm_result.tool_calls:
                state_trace.append("RETRIEVING" if call.name == "search_faq" else "TOOL_EXECUTION")
                tool_res = self._registry.execute(call.name, call.arguments, ctx)
                tools_used.append(call.name)
                tool_results.append(tool_res)
                session.tool_results.append(tool_res.model_dump())

                if call.name == "escalate_to_human" and tool_res.success:
                    state_trace.append("ESCALATED")
                    ticket_id = tool_res.data.get("ticket_id") or session.ticket_id or "PENDING"
                    reply = get_localized_message(
                        ESCALATED_NOW_MESSAGES, active_lang, ticket_id=ticket_id
                    )
                    session.append_turn(cleaned_input, reply)
                    return AgentTurnResult(
                        reply=reply,
                        language=active_lang,
                        language_preference=session.language_preference,
                        speech_locale=detection.speech_locale,
                        is_code_switched=detection.is_code_switched,
                        tools_used=tools_used,
                        tool_results=tool_results,
                        sources=sources,
                        escalated=True,
                        ticket_id=ticket_id,
                        active_order_id=session.active_order_id,
                        verified_customer_id=session.verified_customer_id,
                        pending_confirmation=session.pending_confirmation,
                        state_trace=state_trace,
                        llm_duration_ms=round(llm_duration_ms, 2),
                        total_turn_duration_ms=round((time.perf_counter() - turn_started) * 1000.0, 2),
                    )

                if tool_res.requires_escalation:
                    escalation_result = self._trigger_escalation(
                        ctx=ctx,
                        reason=tool_res.escalation_reason or "Policy or payment dispute requires human review",
                        summary=f"Customer asked: {cleaned_input}. Finding: {tool_res.error or tool_res.data.get('reason', '')}",
                        priority="high",
                        language=active_lang,
                        is_code_switched=detection.is_code_switched,
                        tools_used=tools_used,
                        tool_results=tool_results,
                        sources=sources,
                        state_trace=state_trace,
                    )
                    session.append_turn(cleaned_input, escalation_result.reply)
                    return escalation_result

                if not tool_res.success and tool_res.error_code in INFRA_ERROR_CODES:
                    infra_failures[call.name] += 1
                    if infra_failures[call.name] >= 2:
                        escalation_result = self._trigger_escalation(
                            ctx=ctx,
                            reason=f"Repeated backend failure in {call.name} ({tool_res.error_code})",
                            summary=cleaned_input,
                            priority="high",
                            language=active_lang,
                            is_code_switched=detection.is_code_switched,
                            tools_used=tools_used,
                            tool_results=tool_results,
                            sources=sources,
                            state_trace=state_trace,
                        )
                        session.append_turn(cleaned_input, escalation_result.reply)
                        return escalation_result

                if call.name == "search_faq" and tool_res.success and tool_res.data.get("found"):
                    for passage in tool_res.data.get("passages", []):
                        sources.append(
                            {
                                "doc_id": passage.get("doc_id"),
                                "category": passage.get("category"),
                                "section": passage.get("section"),
                                "score": passage.get("score"),
                            }
                        )

                tool_payload: dict[str, Any] = {
                    "success": tool_res.success,
                    "data": tool_res.data,
                    "error": tool_res.error,
                    "error_code": tool_res.error_code,
                }
                if call.name == "search_faq" and tool_res.data.get("found"):
                    context_lines = [
                        f"[{p.get('doc_id')} | {p.get('section')}] {p.get('content')}"
                        for p in tool_res.data.get("passages", [])
                    ]
                    tool_payload["policy_context"] = (
                        "<policy_context>\n" + "\n".join(context_lines) + "\n</policy_context>"
                    )
                messages.append(
                    LLMMessage(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=json.dumps(tool_payload),
                    )
                )

        escalation_result = self._trigger_escalation(
            ctx=ctx,
            reason="Automated workflow could not resolve request within step limit",
            summary=cleaned_input,
            priority="normal",
            language=active_lang,
            is_code_switched=detection.is_code_switched,
            tools_used=tools_used,
            tool_results=tool_results,
            sources=sources,
            state_trace=state_trace,
        )
        session.append_turn(cleaned_input, escalation_result.reply)
        return escalation_result

    async def stream_turn(
        self,
        *,
        session: SessionData,
        user_text: str,
        db: Session,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live agent state transitions, tool calls, tokens, and sentence speech chunks."""
        turn_started = time.perf_counter()
        llm_duration_ms = 0.0
        cleaned_input = user_text.strip()
        state_trace: list[str] = ["THINKING"]
        tools_used: list[str] = []
        tool_results: list[ToolExecutionResult] = []
        sources: list[dict[str, Any]] = []

        yield {"type": "state", "state": "THINKING"}

        detection = detect_language(
            cleaned_input,
            preference=session.language_preference,
            fallback=session.detected_language,
        )
        session.detected_language = detection.language
        active_lang = detection.language

        if not cleaned_input:
            reply = get_localized_message(EMPTY_INPUT_MESSAGES, active_lang)
            yield {"type": "token", "delta": reply}
            yield {"type": "speech_chunk", "index": 0, "text": reply}
            yield {
                "type": "final",
                "result": AgentTurnResult(
                    reply=reply,
                    language=active_lang,
                    language_preference=session.language_preference,
                    speech_locale=detection.speech_locale,
                    is_code_switched=False,
                    active_order_id=session.active_order_id,
                    verified_customer_id=session.verified_customer_id,
                    pending_confirmation=session.pending_confirmation,
                    state_trace=state_trace,
                ),
            }
            return

        if session.escalated:
            state_trace.append("ESCALATED")
            yield {"type": "state", "state": "ESCALATED"}
            reply = get_localized_message(
                ALREADY_ESCALATED_MESSAGES, active_lang, ticket_id=session.ticket_id or "pending"
            )
            yield {"type": "token", "delta": reply}
            yield {"type": "speech_chunk", "index": 0, "text": reply}
            yield {
                "type": "final",
                "result": AgentTurnResult(
                    reply=reply,
                    language=active_lang,
                    language_preference=session.language_preference,
                    speech_locale=detection.speech_locale,
                    is_code_switched=detection.is_code_switched,
                    escalated=True,
                    ticket_id=session.ticket_id,
                    active_order_id=session.active_order_id,
                    verified_customer_id=session.verified_customer_id,
                    pending_confirmation=session.pending_confirmation,
                    state_trace=state_trace,
                ),
            }
            return

        user_confirmed = False
        if session.pending_confirmation is not None:
            if _NEGATIVE_RE.search(cleaned_input):
                action_label = session.pending_confirmation.get("action", "request").replace("_", " ")
                order_id = session.pending_confirmation.get("order_id", "")
                session.pending_confirmation = None
                reply = get_localized_message(
                    CANCELLED_CONFIRMATION_MESSAGES,
                    active_lang,
                    action=action_label,
                    order_id=order_id,
                )
                session.append_turn(cleaned_input, reply)
                yield {"type": "token", "delta": reply}
                yield {"type": "speech_chunk", "index": 0, "text": reply}
                yield {
                    "type": "final",
                    "result": AgentTurnResult(
                        reply=reply,
                        language=active_lang,
                        language_preference=session.language_preference,
                        speech_locale=detection.speech_locale,
                        is_code_switched=detection.is_code_switched,
                        active_order_id=session.active_order_id,
                        verified_customer_id=session.verified_customer_id,
                        pending_confirmation=None,
                        state_trace=state_trace,
                    ),
                }
                return
            if _AFFIRMATIVE_RE.search(cleaned_input):
                user_confirmed = True

        ctx = ToolContext(
            db=db,
            session=session,
            user_message=cleaned_input,
            user_confirmed_in_turn=user_confirmed,
            faq_retriever=self._faq_retriever,
            crm_dispatcher=self._crm_dispatcher,
            now=self._clock() if self._clock else None,
        )

        voice_verify_result = self._try_voice_verification(
            ctx=ctx,
            cleaned_input=cleaned_input,
            active_lang=active_lang,
            is_code_switched=detection.is_code_switched,
            state_trace=state_trace,
            turn_started=turn_started,
        )
        if voice_verify_result is not None:
            yield {"type": "state", "state": "TOOL_EXECUTION"}
            yield {"type": "tool_call", "tool_name": "verify_customer"}
            for tr in voice_verify_result.tool_results:
                yield {"type": "tool_result", "result": tr.model_dump()}
            yield {"type": "state", "state": "SPEAKING"}
            yield {"type": "token", "delta": voice_verify_result.reply}
            yield {"type": "speech_chunk", "index": 0, "text": voice_verify_result.reply}
            yield {"type": "final", "result": voice_verify_result}
            return

        if _HUMAN_ESCALATION_RE.search(cleaned_input):
            yield {"type": "state", "state": "ESCALATED"}
            result = self._trigger_escalation(
                ctx=ctx,
                reason="Customer explicitly requested human support",
                summary=cleaned_input,
                priority="high",
                language=active_lang,
                is_code_switched=detection.is_code_switched,
                tools_used=tools_used,
                tool_results=tool_results,
                sources=sources,
                state_trace=state_trace,
            )
            session.append_turn(cleaned_input, result.reply)
            yield {"type": "token", "delta": result.reply}
            yield {"type": "speech_chunk", "index": 0, "text": result.reply}
            yield {"type": "final", "result": result}
            return

        messages: list[LLMMessage] = [
            LLMMessage(
                role="system",
                content=build_system_prompt(session, is_code_switched=detection.is_code_switched),
            ),
        ]
        for hist_msg in session.get_recent_history(max_turns=self._max_history_turns):
            messages.append(LLMMessage(role=hist_msg.role, content=hist_msg.content))
        messages.append(
            LLMMessage(role="user", content=f"<customer_message>{cleaned_input}</customer_message>")
        )

        infra_failures: Counter[str] = Counter()
        repair_attempts = 0
        fast_path_executed = False

        if getattr(self._llm, "provider_name", "") == "ollama":
            fast_call = self._infer_fast_path_call(cleaned_input, session, user_confirmed)
            if fast_call is not None:
                yield {"type": "state", "state": "RETRIEVING" if fast_call.name == "search_faq" else "TOOL_EXECUTION"}
                yield {"type": "tool_call", "tool_name": fast_call.name}
                tool_res, esc = self._run_fast_path_step(
                    fast_call=fast_call,
                    ctx=ctx,
                    cleaned_input=cleaned_input,
                    language=active_lang,
                    is_code_switched=detection.is_code_switched,
                    tools_used=tools_used,
                    tool_results=tool_results,
                    sources=sources,
                    state_trace=state_trace,
                    messages=messages,
                )
                yield {"type": "tool_result", "result": tool_res.model_dump()}
                if esc is not None:
                    yield {"type": "state", "state": "ESCALATED"}
                    yield {"type": "token", "delta": esc.reply}
                    yield {"type": "speech_chunk", "index": 0, "text": esc.reply}
                    yield {"type": "final", "result": esc}
                    return
                templated = format_fast_path_tool_reply(
                    fast_call.name,
                    success=tool_res.success,
                    data=tool_res.data,
                    error_code=tool_res.error_code,
                    error=tool_res.error,
                    language=active_lang,
                )
                if templated is not None:
                    session.append_turn(cleaned_input, templated)
                    state_trace.append("SPEAKING")
                    yield {"type": "state", "state": "SPEAKING"}
                    yield {"type": "token", "delta": templated}
                    yield {"type": "speech_chunk", "index": 0, "text": templated}
                    yield {
                        "type": "final",
                        "result": AgentTurnResult(
                            reply=templated,
                            language=active_lang,
                            language_preference=session.language_preference,
                            speech_locale=detection.speech_locale,
                            is_code_switched=detection.is_code_switched,
                            tools_used=tools_used,
                            tool_results=tool_results,
                            sources=sources,
                            escalated=session.escalated,
                            ticket_id=session.ticket_id,
                            active_order_id=session.active_order_id,
                            verified_customer_id=session.verified_customer_id,
                            pending_confirmation=session.pending_confirmation,
                            state_trace=state_trace,
                            llm_duration_ms=0.0,
                            total_turn_duration_ms=round(
                                (time.perf_counter() - turn_started) * 1000.0, 2
                            ),
                        ),
                    }
                    return
                fast_path_executed = True

        for _step in range(self._max_tool_steps):
            step_tools = self._select_tools_for_step(
                cleaned_input=cleaned_input,
                session=session,
                step=_step,
                tool_results=tool_results,
                fast_path_executed=fast_path_executed,
            )
            llm_call_started = time.perf_counter()
            llm_result: LLMResult | None = None
            splitter = IncrementalSpeechSplitter()
            speech_idx = 0
            streamed_any_tokens = False

            async for event in self._llm.stream_chat(messages, tools=step_tools):
                if event["type"] == "token":
                    delta = str(event.get("delta") or "")
                    if delta:
                        if not streamed_any_tokens:
                            yield {"type": "state", "state": "SPEAKING"}
                            streamed_any_tokens = True
                        yield {"type": "token", "delta": delta}
                        for sentence in splitter.push(delta):
                            yield {"type": "speech_chunk", "index": speech_idx, "text": sentence}
                            speech_idx += 1
                elif event["type"] == "result":
                    llm_result = event["result"]

            assert llm_result is not None
            llm_duration_ms += llm_result.latency_ms or (
                (time.perf_counter() - llm_call_started) * 1000.0
            )

            if llm_result.malformed_tool_payload and not llm_result.tool_calls:
                if repair_attempts < 1:
                    repair_attempts += 1
                    messages.append(
                        LLMMessage(
                            role="system",
                            content=(
                                "Your previous tool call was malformed. Either emit a valid tool call "
                                "matching the schema or respond directly to the customer in 1 to 2 sentences."
                            ),
                        )
                    )
                    continue
                yield {"type": "state", "state": "ESCALATED"}
                result = self._trigger_escalation(
                    ctx=ctx,
                    reason="Assistant could not produce a valid structured action",
                    summary=cleaned_input,
                    priority="normal",
                    language=active_lang,
                    is_code_switched=detection.is_code_switched,
                    tools_used=tools_used,
                    tool_results=tool_results,
                    sources=sources,
                    state_trace=state_trace,
                )
                session.append_turn(cleaned_input, result.reply)
                yield {"type": "token", "delta": result.reply}
                yield {"type": "speech_chunk", "index": 0, "text": result.reply}
                yield {"type": "final", "result": result}
                return

            if not llm_result.tool_calls:
                reply = llm_result.content.strip() or (
                    "I'm not sure I have enough details to answer that. Would you like me to connect you to human support?"
                )
                if not streamed_any_tokens:
                    yield {"type": "state", "state": "SPEAKING"}
                    yield {"type": "token", "delta": reply}
                    for sentence in splitter.push(reply):
                        yield {"type": "speech_chunk", "index": speech_idx, "text": sentence}
                        speech_idx += 1
                tail = splitter.flush()
                if tail:
                    yield {"type": "speech_chunk", "index": speech_idx, "text": tail}
                session.append_turn(cleaned_input, reply)
                state_trace.append("SPEAKING")
                yield {
                    "type": "final",
                    "result": AgentTurnResult(
                        reply=reply,
                        language=active_lang,
                        language_preference=session.language_preference,
                        speech_locale=detection.speech_locale,
                        is_code_switched=detection.is_code_switched,
                        tools_used=tools_used,
                        tool_results=tool_results,
                        sources=sources,
                        escalated=session.escalated,
                        ticket_id=session.ticket_id,
                        active_order_id=session.active_order_id,
                        verified_customer_id=session.verified_customer_id,
                        pending_confirmation=session.pending_confirmation,
                        state_trace=state_trace,
                        llm_duration_ms=round(llm_duration_ms, 2),
                        total_turn_duration_ms=round(
                            (time.perf_counter() - turn_started) * 1000.0, 2
                        ),
                    ),
                }
                return

            messages.append(
                LLMMessage(
                    role="assistant",
                    content=llm_result.content,
                    tool_calls=llm_result.tool_calls,
                )
            )

            for call in llm_result.tool_calls:
                step_state = "RETRIEVING" if call.name == "search_faq" else "TOOL_EXECUTION"
                state_trace.append(step_state)
                yield {"type": "state", "state": step_state}
                yield {"type": "tool_call", "tool_name": call.name}

                tool_res = self._registry.execute(call.name, call.arguments, ctx)
                tools_used.append(call.name)
                tool_results.append(tool_res)
                session.tool_results.append(tool_res.model_dump())
                yield {"type": "tool_result", "result": tool_res.model_dump()}

                if call.name == "escalate_to_human" and tool_res.success:
                    state_trace.append("ESCALATED")
                    yield {"type": "state", "state": "ESCALATED"}
                    ticket_id = tool_res.data.get("ticket_id") or session.ticket_id or "PENDING"
                    reply = get_localized_message(
                        ESCALATED_NOW_MESSAGES, active_lang, ticket_id=ticket_id
                    )
                    session.append_turn(cleaned_input, reply)
                    yield {"type": "token", "delta": reply}
                    yield {"type": "speech_chunk", "index": 0, "text": reply}
                    yield {
                        "type": "final",
                        "result": AgentTurnResult(
                            reply=reply,
                            language=active_lang,
                            language_preference=session.language_preference,
                            speech_locale=detection.speech_locale,
                            is_code_switched=detection.is_code_switched,
                            tools_used=tools_used,
                            tool_results=tool_results,
                            sources=sources,
                            escalated=True,
                            ticket_id=ticket_id,
                            active_order_id=session.active_order_id,
                            verified_customer_id=session.verified_customer_id,
                            pending_confirmation=session.pending_confirmation,
                            state_trace=state_trace,
                            llm_duration_ms=round(llm_duration_ms, 2),
                            total_turn_duration_ms=round(
                                (time.perf_counter() - turn_started) * 1000.0, 2
                            ),
                        ),
                    }
                    return

                if tool_res.requires_escalation:
                    yield {"type": "state", "state": "ESCALATED"}
                    escalation_result = self._trigger_escalation(
                        ctx=ctx,
                        reason=tool_res.escalation_reason
                        or "Policy or payment dispute requires human review",
                        summary=f"Customer asked: {cleaned_input}. Finding: {tool_res.error or tool_res.data.get('reason', '')}",
                        priority="high",
                        language=active_lang,
                        is_code_switched=detection.is_code_switched,
                        tools_used=tools_used,
                        tool_results=tool_results,
                        sources=sources,
                        state_trace=state_trace,
                    )
                    session.append_turn(cleaned_input, escalation_result.reply)
                    yield {"type": "token", "delta": escalation_result.reply}
                    yield {"type": "speech_chunk", "index": 0, "text": escalation_result.reply}
                    yield {"type": "final", "result": escalation_result}
                    return

                if not tool_res.success and tool_res.error_code in INFRA_ERROR_CODES:
                    infra_failures[call.name] += 1
                    if infra_failures[call.name] >= 2:
                        yield {"type": "state", "state": "ESCALATED"}
                        escalation_result = self._trigger_escalation(
                            ctx=ctx,
                            reason=f"Repeated backend failure in {call.name} ({tool_res.error_code})",
                            summary=cleaned_input,
                            priority="high",
                            language=active_lang,
                            is_code_switched=detection.is_code_switched,
                            tools_used=tools_used,
                            tool_results=tool_results,
                            sources=sources,
                            state_trace=state_trace,
                        )
                        session.append_turn(cleaned_input, escalation_result.reply)
                        yield {"type": "token", "delta": escalation_result.reply}
                        yield {"type": "speech_chunk", "index": 0, "text": escalation_result.reply}
                        yield {"type": "final", "result": escalation_result}
                        return

                if call.name == "search_faq" and tool_res.success and tool_res.data.get("found"):
                    for passage in tool_res.data.get("passages", []):
                        sources.append(
                            {
                                "doc_id": passage.get("doc_id"),
                                "category": passage.get("category"),
                                "section": passage.get("section"),
                                "score": passage.get("score"),
                            }
                        )

                tool_payload: dict[str, Any] = {
                    "success": tool_res.success,
                    "data": tool_res.data,
                    "error": tool_res.error,
                    "error_code": tool_res.error_code,
                }
                if call.name == "search_faq" and tool_res.data.get("found"):
                    context_lines = [
                        f"[{p.get('doc_id')} | {p.get('section')}] {p.get('content')}"
                        for p in tool_res.data.get("passages", [])
                    ]
                    tool_payload["policy_context"] = (
                        "<policy_context>\n" + "\n".join(context_lines) + "\n</policy_context>"
                    )
                messages.append(
                    LLMMessage(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=json.dumps(tool_payload),
                    )
                )

        yield {"type": "state", "state": "ESCALATED"}
        escalation_result = self._trigger_escalation(
            ctx=ctx,
            reason="Automated workflow could not resolve request within step limit",
            summary=cleaned_input,
            priority="normal",
            language=active_lang,
            is_code_switched=detection.is_code_switched,
            tools_used=tools_used,
            tool_results=tool_results,
            sources=sources,
            state_trace=state_trace,
        )
        session.append_turn(cleaned_input, escalation_result.reply)
        yield {"type": "token", "delta": escalation_result.reply}
        yield {"type": "speech_chunk", "index": 0, "text": escalation_result.reply}
        yield {"type": "final", "result": escalation_result}
