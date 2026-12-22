from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
import fnmatch
import hashlib
import hmac
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.auth import AuthError, decode_access_token, issue_access_token
from backend.app.core.config import AppSettings
from backend.app.db.base import Base
from backend.app.db.models import Order, ReturnItemRecord, SupportTicket
from backend.app.integrations.crm_webhook import CRMWebhookDispatcher, sign_webhook_payload
from backend.app.llm.base import LLMMessage, LLMResult, ToolCall
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.llm.ollama_provider import OllamaProvider
from backend.app.main import create_app
from backend.app.services.redis_session_store import RedisSessionStore
from backend.app.speech.base import SpeechProviderError
from backend.app.speech.streaming_tts import IncrementalSpeechSplitter, LocalStreamingTTSProvider
from backend.app.speech.whisper_stt import FasterWhisperSTTProvider, MockSTTProvider
from backend.app.tools.common import ToolContext
from backend.app.tools.returns import (
    CheckReturnEligibilityInput,
    InitiateReturnInput,
    ReturnItemSelection,
    check_return_eligibility,
    initiate_return,
)
from backend.scripts.seed_database import seed_database


FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)


def _create_seeded_db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _record):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with factory() as session:
        seed_database(session, now=FIXED_NOW)
    return engine, factory


class FakeRedisClient:
    """Minimal Redis client double implementing ping, get, setex, delete, scan_iter."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def setex(self, key: str, _ttl: int, value: str) -> bool:
        self._data[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def delete(self, key: str) -> int:
        return 1 if self._data.pop(key, None) is not None else 0

    def scan_iter(self, match: str = "*"):
        for key in list(self._data.keys()):
            if fnmatch.fnmatch(key, match):
                yield key


def test_faster_whisper_stt_and_streaming_tts_providers():
    # Empty audio is rejected cleanly
    stt_missing = FasterWhisperSTTProvider()
    with pytest.raises(SpeechProviderError) as exc_info:
        asyncio.run(stt_missing.transcribe(b""))
    assert exc_info.value.code == "EMPTY_AUDIO"

    # Mocked WhisperModel cleans up temp file and aggregates segments
    captured_paths = []

    class FakeModel:
        def transcribe(self, path: str, language=None, vad_filter=True):
            captured_paths.append((path, language, vad_filter))
            return [SimpleNamespace(text="Where is"), SimpleNamespace(text="ORD1005?")], SimpleNamespace(
                language="en"
            )

    stt = FasterWhisperSTTProvider(model_loader=lambda: FakeModel())
    res = asyncio.run(stt.transcribe(b"RIFF....WAVE", language="en", content_type="audio/wav"))
    assert res.text == "Where is ORD1005?"
    assert res.language == "en"
    assert res.provider == "faster_whisper"
    assert len(captured_paths) == 1

    # Incremental speech splitter & LocalStreamingTTSProvider
    splitter = IncrementalSpeechSplitter()
    assert splitter.push("Order ORD1005 is in transit.") == []
    assert splitter.push(" Expected delivery is") == ["Order ORD1005 is in transit."]
    assert splitter.flush() == "Expected delivery is"

    tts = LocalStreamingTTSProvider(
        mode="windows_sapi",
        wav_synthesizer=lambda sentence, _lang: b"WAV:" + sentence.encode("utf-8"),
    )

    async def _collect():
        return [c async for c in tts.stream_synthesize("Hello there. Your package is ready!")]

    chunks = asyncio.run(_collect())
    assert len(chunks) == 2
    assert chunks[0].text == "Hello there."
    assert chunks[0].audio_bytes == b"WAV:Hello there."
    assert chunks[0].is_final is False
    assert chunks[1].text == "Your package is ready!"
    assert chunks[1].is_final is True


def test_speech_api_endpoints_transcribe_and_synthesize_stream():
    engine, factory = _create_seeded_db()
    try:
        app = create_app(
            settings=AppSettings(llm_provider="mock"),
            db_session_factory=factory,
            stt_provider=MockSTTProvider(transcript="Check order ORD1001", language="en"),
            tts_provider=LocalStreamingTTSProvider(mode="browser_stream"),
        )
        with TestClient(app) as client:
            audio_b64 = base64.b64encode(b"fake-wav-bytes").decode("ascii")
            stt_res = client.post(
                "/api/speech/transcribe",
                json={"audio_base64": audio_b64, "language": "en", "content_type": "audio/wav"},
            )
            assert stt_res.status_code == 200
            assert stt_res.json()["text"] == "Check order ORD1001"
            assert stt_res.json()["provider"] == "mock"

            with client.stream(
                "POST",
                "/api/speech/synthesize/stream",
                json={"text": "First sentence. Second sentence!", "language": "en"},
            ) as stream_res:
                assert stream_res.status_code == 200
                frames = [
                    json.loads(line[5:].strip())
                    for line in stream_res.iter_lines()
                    if line.startswith("data:")
                ]
            assert len(frames) == 2
            assert frames[0]["text"] == "First sentence."
            assert frames[1]["is_final"] is True
    finally:
        engine.dispose()


def test_redis_session_store_crud_and_ttl_expiry():
    now_holder = [FIXED_NOW]
    fake_redis = FakeRedisClient()
    store = RedisSessionStore(
        redis_client=fake_redis,
        ttl_seconds=60,
        clock=lambda: now_holder[0],
    )
    assert store.ping() is True

    sess = store.create_session(language_preference="hi", verified_customer_id="CUST102")
    assert store.count_active() == 1

    fetched = store.get_session(sess.session_id)
    assert fetched is not None
    assert fetched.verified_customer_id == "CUST102"
    fetched.append_turn("Hi", "Namaste")
    store.save_session(fetched)

    again = store.get_session(sess.session_id)
    assert again is not None
    assert len(again.conversation_history) == 2

    # Advance clock past TTL
    now_holder[0] = FIXED_NOW + timedelta(seconds=61)
    assert store.get_session(sess.session_id) is None
    assert store.count_active() == 0

    sess2 = store.create_session()
    assert store.delete_session(sess2.session_id) is True
    assert store.delete_session(sess2.session_id) is False


def test_item_level_return_quantities_and_prorated_refund():
    engine, factory = _create_seeded_db()
    try:
        from backend.app.services.session_store import SessionData

        with factory() as db:
            # Make ORD1004 (2x EcoTherm Flask @ 129900 paise) delivered & paid so partial qty 1 of 2 can be returned
            ord4 = db.get(Order, "ORD1004")
            assert ord4 is not None
            ord4.order_status = "delivered"
            ord4.payment_status = "paid"
            ord4.estimated_delivery = FIXED_NOW - timedelta(days=2)
            db.commit()

            sess = SessionData(session_id="sess-item-ret", verified_customer_id="CUST102")
            ctx = ToolContext(db=db, session=sess, now=FIXED_NOW)

            # Over-quantity (>2) is rejected
            bad_elig = check_return_eligibility(
                ctx,
                CheckReturnEligibilityInput(
                    order_id="ORD1004",
                    items=[ReturnItemSelection(product_id="PROD203", quantity=3)],
                ),
            )
            assert bad_elig.data["eligible"] is False
            assert bad_elig.data["error_code"] == "INVALID_RETURN_QUANTITY"

            # Partial quantity (1 of 2) is eligible for prorated refund 129900 paise
            good_elig = check_return_eligibility(
                ctx,
                CheckReturnEligibilityInput(
                    order_id="ORD1004",
                    items=[ReturnItemSelection(product_id="PROD203", quantity=1)],
                ),
            )
            assert good_elig.data["eligible"] is True
            assert good_elig.data["refund_amount_cents"] == 129900
            assert good_elig.data["eligible_items"][0]["quantity"] == 1

            # Step 1: confirmation gate preserves item selection
            unconfirmed = initiate_return(
                ctx,
                InitiateReturnInput(
                    order_id="ORD1004",
                    return_reason="Extra flask not needed",
                    customer_confirmation=False,
                    items=[ReturnItemSelection(product_id="PROD203", quantity=1)],
                ),
            )
            assert unconfirmed.success is False
            assert unconfirmed.error_code == "CONFIRMATION_REQUIRED"
            assert sess.pending_confirmation is not None
            assert sess.pending_confirmation["items"] == [{"product_id": "PROD203", "quantity": 1}]

            # Step 2: confirmed partial return creates ReturnRecord + ReturnItemRecord
            ctx.user_confirmed_in_turn = True
            confirmed = initiate_return(
                ctx,
                InitiateReturnInput(
                    order_id="ORD1004",
                    return_reason="Extra flask not needed",
                    customer_confirmation=True,
                ),
            )
            assert confirmed.success is True
            assert confirmed.data["refund_amount_cents"] == 129900
            ret_items = (
                db.query(ReturnItemRecord)
                .filter(ReturnItemRecord.return_id == confirmed.data["return_id"])
                .all()
            )
            assert len(ret_items) == 1
            assert ret_items[0].product_id == "PROD203"
            assert ret_items[0].quantity == 1
            assert ret_items[0].unit_refund_cents == 129900
    finally:
        engine.dispose()


def test_sse_token_streaming_endpoint_and_ollama_ndjson():
    # Verify OllamaProvider.stream_chat handles NDJSON streaming
    ndjson_body = "\n".join(
        [
            json.dumps({"model": "llama3.2:3b", "message": {"content": "Your order "}, "done": False}),
            json.dumps({"model": "llama3.2:3b", "message": {"content": "is in transit."}, "done": True}),
        ]
    )
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, text=ndjson_body))

    async def _run_ollama_stream():
        async with httpx.AsyncClient(transport=transport) as client:
            provider = OllamaProvider(client=client)
            return [
                ev
                async for ev in provider.stream_chat(
                    [LLMMessage(role="user", content="Where is ORD1005?")]
                )
            ]

    ollama_events = asyncio.run(_run_ollama_stream())
    tokens = [e["delta"] for e in ollama_events if e["type"] == "token"]
    assert "".join(tokens) == "Your order is in transit."
    assert ollama_events[-1]["type"] == "result"
    assert ollama_events[-1]["result"].content == "Your order is in transit."

    # Verify FastAPI /api/assistant/turn/stream SSE endpoint end-to-end
    engine, factory = _create_seeded_db()
    try:
        mock_llm = MockLLMProvider(
            responses=[
                LLMResult(tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "ORD1005"})]),
                LLMResult(content="Order ORD1005 is currently in transit. Expected delivery is December 22."),
            ]
        )
        app = create_app(
            settings=AppSettings(llm_provider="mock"),
            db_session_factory=factory,
            llm_provider=mock_llm,
        )
        with TestClient(app) as client:
            sess = client.post(
                "/api/sessions",
                json={"customer_id": "CUST101", "phone_last4": "4821"},
            ).json()

            with client.stream(
                "POST",
                "/api/assistant/turn/stream",
                json={"session_id": sess["session_id"], "transcript": "Where is ORD1005?"},
            ) as sse_res:
                assert sse_res.status_code == 200
                frames = [
                    json.loads(line[5:].strip())
                    for line in sse_res.iter_lines()
                    if line.startswith("data:")
                ]

            types = [f["type"] for f in frames]
            assert "state" in types
            assert "tool_call" in types
            assert "speech_chunk" in types
            assert types[-1] == "final"
            chunks = [f["text"] for f in frames if f["type"] == "speech_chunk"]
            assert chunks == [
                "Order ORD1005 is currently in transit.",
                "Expected delivery is December 22.",
            ]
            assert frames[-1]["turn"]["tools_used"] == ["get_order_status"]
    finally:
        engine.dispose()


def test_oauth_bearer_auth_and_signed_crm_ticketing_webhook():
    engine, factory = _create_seeded_db()
    captured_requests = []

    def crm_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((str(request.url), dict(request.headers), request.content))
        if str(request.url).endswith("/oauth/token"):
            return httpx.Response(200, json={"access_token": "crm-oauth-tok-99", "token_type": "bearer"})
        return httpx.Response(201, json={"external_ticket_id": "ZENDESK-771"})

    crm_client = httpx.Client(transport=httpx.MockTransport(crm_handler))
    dispatcher = CRMWebhookDispatcher(
        webhook_url="https://crm.example.test/webhooks/tickets",
        webhook_secret="hook-secret-123",
        oauth_token_url="https://crm.example.test/oauth/token",
        client_id="vox-client",
        client_secret="vox-secret",
        client=crm_client,
    )

    try:
        settings = AppSettings(
            llm_provider="mock",
            jwt_secret_key="test-jwt-secret-key-at-least-32-bytes",
            require_oauth_token=True,
        )
        token_info = issue_access_token(customer_id="CUST101", settings=settings)
        claims = decode_access_token(str(token_info["access_token"]), settings)
        assert claims.sub == "CUST101"

        with pytest.raises(AuthError):
            decode_access_token("not.a.valid.jwt", settings)

        app = create_app(
            settings=settings,
            db_session_factory=factory,
            llm_provider=MockLLMProvider(
                responses=[LLMResult(content="I have connected you with support.")]
            ),
            crm_dispatcher=dispatcher,
        )

        with TestClient(app) as client:
            # Token endpoint issues valid JWT for CUST101
            tok_resp = client.post(
                "/api/auth/token",
                json={"customer_id": "CUST101", "phone_last4": "4821"},
            )
            assert tok_resp.status_code == 200
            bearer = tok_resp.json()["access_token"]

            # Missing bearer token is blocked when require_oauth_token=True
            unauth = client.post("/api/assistant/turn", json={"transcript": "Where is ORD1005?"})
            assert unauth.status_code == 401

            # Authenticated escalation dispatches HMAC-signed CRM webhook
            esc_resp = client.post(
                "/api/assistant/turn",
                headers={"Authorization": f"Bearer {bearer}"},
                json={"transcript": "Connect me to a human representative now."},
            )
            assert esc_resp.status_code == 200
            esc_data = esc_resp.json()
            assert esc_data["escalated"] is True
            assert esc_data["verified_customer_id"] == "CUST101"

            # Verify CRM webhook received OAuth Bearer + valid HMAC-SHA256 signature
            assert len(captured_requests) == 2
            hook_url, hook_headers, hook_body = captured_requests[1]
            assert hook_url == "https://crm.example.test/webhooks/tickets"
            assert hook_headers["authorization"] == "Bearer crm-oauth-tok-99"
            expected_sig = sign_webhook_payload(hook_body, "hook-secret-123")
            assert hook_headers["x-voxassist-signature"] == expected_sig
            assert hmac.compare_digest(
                "sha256=" + hashlib.sha256(b"x").hexdigest(),
                "sha256=" + hashlib.sha256(b"x").hexdigest(),
            )

            with factory() as db:
                tkt = db.get(SupportTicket, esc_data["ticket_id"])
                assert tkt is not None
                assert tkt.is_local_simulation is False
                assert tkt.status == "escalated_crm"
    finally:
        crm_client.close()
        engine.dispose()


def test_ollama_fast_path_runs_single_llm_call_without_tool_schemas():
    from backend.app.agent.orchestrator import AgentOrchestrator
    from backend.app.llm.base import LLMProvider
    from backend.app.services.session_store import SessionData

    class SpyOllamaLikeProvider(LLMProvider):
        provider_name = "ollama"

        def __init__(self) -> None:
            self.calls: list[tuple[list[LLMMessage], object]] = []

        async def chat(self, messages: list[LLMMessage], tools=None) -> LLMResult:
            self.calls.append((messages, tools))
            return LLMResult(content="Standard shipping takes 3 to 5 business days.")

    engine, factory = _create_seeded_db()
    try:
        spy = SpyOllamaLikeProvider()
        orch = AgentOrchestrator(
            llm_provider=spy,
            faq_retriever=lambda _q, _c: {
                "found": True,
                "passages": [
                    {
                        "doc_id": "POL-SHIP-001",
                        "category": "shipping_policy",
                        "section": "Standard Shipping",
                        "content": "Standard shipping takes 3 to 5 business days.",
                        "score": 0.85,
                    }
                ],
                "confidence": "high",
            },
        )
        with factory() as db:
            # Grounded EN status template (zero LLM call needed)
            sess_en = SessionData(session_id="fast-en", verified_customer_id="CUST101")
            res_en = asyncio.run(
                orch.run_turn(session=sess_en, user_text="Where is my order ORD1005?", db=db)
            )
            assert res_en.tools_used == ["get_order_status"]
            assert "in transit" in res_en.reply.lower()
            assert len(spy.calls) == 0

            # Grounded HI cancelled status (never mistranslates cancelled)
            sess_hi = SessionData(session_id="fast-hi", verified_customer_id="CUST102")
            res_hi = asyncio.run(
                orch.run_turn(
                    session=sess_hi, user_text="मेरा ऑर्डर ORD1004 किस स्थिति में है?", db=db
                )
            )
            assert res_hi.language == "hi"
            assert "रद्द" in res_hi.reply
            assert len(spy.calls) == 0

            # Grounded TE return_requested status + accurate INR product price formatting
            sess_te = SessionData(session_id="fast-te", verified_customer_id="CUST103")
            res_te = asyncio.run(
                orch.run_turn(session=sess_te, user_text="నా ఆర్డర్ ORD1007 స్టేటస్ ఏంటి?", db=db)
            )
            assert res_te.language == "te"
            assert "రిటర్న్ అభ్యర్థించబడింది" in res_te.reply
            res_prod = asyncio.run(
                orch.run_turn(session=sess_te, user_text="Tell me about EcoTherm Flask", db=db)
            )
            assert "₹1,299.00" in res_prod.reply
            assert len(spy.calls) == 0

            # RAG FAQ fast-path executes tool and calls Ollama exactly ONCE with tools=None
            res_faq = asyncio.run(
                orch.run_turn(
                    session=sess_en, user_text="How many days does standard shipping take?", db=db
                )
            )
            assert res_faq.tools_used == ["search_faq"]
            assert len(spy.calls) == 1
            assert spy.calls[0][1] is None

            # Telugu disputed payment escalation on return check escalates without extra LLM call
            esc_res = asyncio.run(
                orch.run_turn(session=sess_te, user_text="నా ఆర్డర్ ORD1006 రిటర్న్ చేయండి", db=db)
            )
            assert esc_res.escalated is True
            assert esc_res.language == "te"
            assert esc_res.tools_used == ["check_return_eligibility", "escalate_to_human"]
            assert len(spy.calls) == 1
    finally:
        engine.dispose()


def test_voice_customer_verification_and_spoken_order_normalization():
    from backend.app.agent.orchestrator import AgentOrchestrator
    from backend.app.agent.voice_parsers import normalize_spoken_entities, parse_voice_verification
    from backend.app.llm.base import LLMProvider
    from backend.app.services.session_store import SessionData

    assert normalize_spoken_entities("Up order 1004") == "Up ORD1004"
    assert normalize_spoken_entities("Uh one zero zero four") == "Uh 1004"
    assert (
        parse_voice_verification(
            "Customer ID is  C u s t 102  And  And then the last four digits of my phone number are seven three nine zero"
        )
        == ("CUST102", "7390")
    )

    class FailIfCalledLLM(LLMProvider):
        provider_name = "ollama"

        async def chat(self, messages, tools=None):
            raise AssertionError("LLM should not be called for deterministic voice verification + status!")

    engine, factory = _create_seeded_db()
    try:
        orch = AgentOrchestrator(llm_provider=FailIfCalledLLM())
        sess = SessionData(session_id="voice-verify-1")
        with factory() as db:
            # Turn 1: unverified user asks about "Up order 1004"
            r1 = asyncio.run(orch.run_turn(session=sess, user_text="Up order 1004", db=db))
            assert r1.tools_used == ["get_order_status"]
            assert r1.verified_customer_id is None
            assert "verify" in r1.reply.lower()

            # Turn 2: user speaks exact Whisper transcript with spaced CUST 102 + word digits
            r2 = asyncio.run(
                orch.run_turn(
                    session=sess,
                    user_text="Customer ID is  C u s t 102  And  And then the last four digits of my phone number are seven three nine zero",
                    db=db,
                )
            )
            assert r2.verified_customer_id == "CUST102"
            assert r2.language == "hi"
            assert r2.tools_used == ["verify_customer", "get_order_status"]
            assert "CUST102" in r2.reply
            assert "ORD1004" in r2.reply
            assert "रद्द" in r2.reply

            # Wrong phone last4 is rejected cleanly
            sess2 = SessionData(session_id="voice-verify-bad")
            r_bad = asyncio.run(
                orch.run_turn(session=sess2, user_text="Customer ID CUST102 phone 0000", db=db)
            )
            assert r_bad.verified_customer_id is None
            assert r_bad.tool_results[0].error_code == "VERIFICATION_FAILED"
    finally:
        engine.dispose()


def test_hybrid_multilingual_stt_routes_telugu_to_indic_model():
    from backend.app.speech.base import STTResult
    from backend.app.speech.factory import create_stt_provider
    from backend.app.speech.indic_stt import (
        HybridMultilingualSTTProvider,
        IndicTransformersSTTProvider,
    )

    class SpyProvider:
        def __init__(self, name: str, text: str) -> None:
            self.provider_name = name
            self.text = text
            self.calls: list[str | None] = []

        async def transcribe(self, audio_bytes: bytes, *, language=None, content_type="audio/wav"):
            self.calls.append(language)
            return STTResult(text=self.text, language=language or "en", duration_ms=1.0, provider=self.provider_name)

    default_spy = SpyProvider("faster_whisper", "Where is ORD1005?")
    telugu_spy = SpyProvider("indic_transformers", "నా ఆర్డర్ ORD1007 ఎక్కడ ఉంది?")
    hybrid = HybridMultilingualSTTProvider(
        default_provider=default_spy,
        language_providers={"te": telugu_spy},
    )

    res_te = asyncio.run(hybrid.transcribe(b"RIFFdata", language="te-IN"))
    res_hi = asyncio.run(hybrid.transcribe(b"RIFFdata", language="hi"))
    res_auto = asyncio.run(hybrid.transcribe(b"RIFFdata", language="auto"))

    assert res_te.provider == "indic_transformers"
    assert res_te.text == "నా ఆర్డర్ ORD1007 ఎక్కడ ఉంది?"
    assert res_hi.provider == "faster_whisper"
    assert res_auto.provider == "faster_whisper"
    assert telugu_spy.calls == ["te-IN"]
    assert default_spy.calls == ["hi", "auto"]

    # IndicTransformersSTTProvider works with injected fake processor + model
    class FakeInputs:
        def __init__(self):
            self.input_features = [[0.0]]

    class FakeProcessor:
        def __call__(self, _audio, sampling_rate=16000, return_tensors="pt"):
            assert sampling_rate == 16000
            return FakeInputs()

        def get_decoder_prompt_ids(self, language, task):
            assert language == "te" and task == "transcribe"
            return [(1, 2)]

        def batch_decode(self, _ids, skip_special_tokens=True):
            assert skip_special_tokens is True
            return ["నమస్కారం నా ఆర్డర్ ORD1007"]

    class FakeModel:
        def generate(self, _features, **kwargs):
            assert kwargs["forced_decoder_ids"] == [(1, 2)]
            return [[10, 20]]

    indic = IndicTransformersSTTProvider(loader=lambda: (FakeProcessor(), FakeModel()))
    indic_res = asyncio.run(indic.transcribe(b"RIFFaudio", language="te"))
    assert indic_res.text == "నమస్కారం నా ఆర్డర్ ORD1007"
    assert indic_res.language == "te"
    assert indic_res.provider == "indic_transformers"

    # Factory creates HybridMultilingualSTTProvider when whisper + enable_indic_te_asr=True
    created = create_stt_provider(AppSettings(stt_provider="whisper", enable_indic_te_asr=True))
    assert isinstance(created, HybridMultilingualSTTProvider)
