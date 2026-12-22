# VoxAssist — Multilingual Agentic AI Customer Support Voice Assistant

> **Customer support that listens, understands, and takes action.**

---

## 1. Project Overview

**VoxAssist** is a local-first, multilingual, agentic e-commerce customer support voice assistant evolved from the browser-based **VoiceAIAgent** loop. It combines browser Web Speech APIs (`SpeechRecognition` and `SpeechSynthesis`), Web Audio waveform visualization, a FastAPI backend, structured tool execution backed by PostgreSQL/SQLAlchemy, a FAISS + `sentence-transformers` Retrieval-Augmented Generation (RAG) policy knowledge base, and local Ollama (or optional Groq / deterministic mock) inference.

Unlike generic LLM chatbots, VoxAssist separates conversational understanding from authoritative business logic: every order lookup, return eligibility decision, cancellation, and support ticket creation is validated and persisted by backend Python tools rather than fabricated by the language model.

---

## 2. Problem Statement

Traditional rule-based IVR trees frustrate customers with rigid menus, while naive LLM voice bots hallucinate order statuses, ignore store return windows, fail on Hinglish/Tenglish/regional code-switching, and lack transactional guardrails (such as requiring explicit confirmation before creating returns or cancelling orders).

VoxAssist addresses these challenges with:
- Grounded policy Q&A via FAISS RAG over Markdown policy documents.
- Authoritative database-backed order, return, cancellation, and product tools.
- Explicit backend confirmation gates and customer-ownership validation before mutating state.
- Multilingual support across **English (`en`)**, **Hindi (`hi`)**, and **Telugu (`te`)**, including Romanized code-switching.
- Deterministic human escalation workflows that create tracked support tickets when automation is unsafe or unauthorized.

---

## 3. Features

- **Hands-Free Voice Interaction Loop:** `isFinal` + silence-timeout utterance capture, automatic mic pause while the assistant speaks (echo prevention), automatic mic resume afterward, live `<canvas>` audio waveform (`js/vad.js`), and text-input fallback.
- **SaaS Customer Support Dashboard:** Responsive 3-column interface (`index.html`, `css/style.css`, `js/ui.js`) showing pipeline state (`Listening`, `Thinking`, `Speaking`, `Error`), session/language controls, conversation transcript with timestamps, tool-execution & RAG source chips, and a non-PII Customer Context sidebar.
- **Agentic Tool Calling (10 Backend Tools):** Order tracking, order details, return eligibility, confirmed return initiation, cancellation eligibility, confirmed order cancellation, product catalog lookup, RAG FAQ search, support ticket creation, and human escalation.
- **Backend Business Guardrails:** Demo customer verification (`customer_id` + `phone_last4`), order ownership verification, two-step confirmation gates for `initiate_return` and `cancel_order`, partial-index duplicate return protection, and deterministic escalation on payment disputes, explicit human requests, or repeated DB failures.
- **Policy RAG Pipeline:** 7 Markdown policy/FAQ documents chunked with heading metadata, embedded with `sentence-transformers/all-MiniLM-L6-v2`, indexed with FAISS (`IndexFlatIP`), and gated by a configurable similarity threshold (`RAG_MIN_SIMILARITY_THRESHOLD=0.35`).
- **Multilingual (`en` / `hi` / `te`):** Script + Romanized code-switching detection, canonical English query normalization before FAISS search, dynamic `SpeechRecognition` locale switching (`en-IN`, `hi-IN`, `te-IN`), and graceful text fallback when an OS lacks regional TTS voices.
- **Session Memory & Isolation:** Per-session `InMemorySessionStore` (`SessionStore` interface) with TTL expiration (`SESSION_TTL_SECONDS=1800`), deep-copy isolation, capped LLM history (`MAX_HISTORY_TURNS=8`), and non-destructive reset (`DELETE /api/sessions/{session_id}` preserves DB records).
- **Observability & Evaluation:** Structured JSONL logging (`logs/voxassist.jsonl`) with PII/secret redaction, latency/tool metrics endpoints (`GET /api/metrics`, `POST /api/metrics/speech`), a 52-scenario deterministic evaluation suite, and a live Ollama benchmark (`llama3.2:3b` vs `qwen2:7b`).

---

## 4. Architecture Diagram

```mermaid
flowchart LR
    subgraph Browser["Browser Dashboard (Vanilla ES Modules)"]
        SR["SpeechRecognition<br/>en-IN / hi-IN / te-IN"]
        VAD["Audio Waveform<br/>js/vad.js"]
        APP["Voice Controller<br/>js/app.js + js/llm.js"]
        TTS["SpeechSynthesis<br/>Echo-safe TTS"]
        UI["3-Column SaaS UI<br/>index.html + js/ui.js"]
    end

    subgraph FastAPI["FastAPI Backend (backend/app)"]
        API["REST Routes<br/>/api/sessions, /api/assistant/turn, /api/metrics"]
        SESS["InMemorySessionStore<br/>TTL + Capped History"]
        LANG["Multilingual Module<br/>detect + normalize_policy_query"]
        ORCH["AgentOrchestrator<br/>Confirmation Gates & Escalation"]
        TOOLS["ToolRegistry (10 Tools)<br/>Pydantic Validation & Ownership Checks"]
        OBS["StructuredLogger + MetricsCollector"]
    end

    subgraph Data["AI, RAG & Storage"]
        LLM["LLMProvider<br/>Ollama / Groq / Mock"]
        RAG["FAISS Index + MiniLM-L6-v2<br/>7 Policy Markdown Docs"]
        DB["PostgreSQL 16 (Docker)<br/>SQLAlchemy 2 + Alembic"]
    end

    SR --> APP
    VAD --> UI
    APP -->|"JSON HTTP"| API
    API --> SESS
    API --> LANG
    API --> ORCH
    ORCH <--> LLM
    ORCH --> TOOLS
    TOOLS --> RAG
    TOOLS --> DB
    API --> OBS
    API -->|"reply + context + tools"| APP
    APP --> UI
    APP --> TTS
```

---

## 5. Voice Interaction Lifecycle

```text
IDLE ──(Start Listening)──▶ LISTENING (Web Speech API + Canvas Waveform)
                                │
             (isFinal + 1.4s silence or manual Stop)
                                ▼
                    STOP MIC & THINKING
          POST /api/assistant/turn (JSON request + AbortController)
                                │
         ┌──────────────────────┴──────────────────────┐
         ▼                                             ▼
   AGENT + TOOLS + RAG                           ERROR / TIMEOUT
 (PostgreSQL / FAISS / Ollama)              Display error + speak fallback
         │                                             │
         └──────────────────────┬──────────────────────┘
                                ▼
                            SPEAKING
      SpeechSynthesis speaks 1–2 concise sentences (mic stays paused)
                                │
             (TTS onend / onerror + 300ms echo guard)
                                ▼
                       LISTENING (auto-resume)
```

---

## 6. Agent Workflow

1. **Session & Language Setup:** `POST /api/sessions` creates an isolated session. Optional demo verification (`POST /api/sessions/{session_id}/verify`) binds `verified_customer_id` using synthetic `customer_id` + `phone_last4`.
2. **Pre-LLM Guardrails:** `AgentOrchestrator.run_turn()` detects input language (`en`, `hi`, `te`, or code-switched Hinglish/Tenglish), detects explicit human-agent requests, checks pending two-step confirmation prompts (`yes`/`no` in `en`/`hi`/`te`), and routes unambiguous confirmation replies directly to the confirmed tool.
3. **LLM Reasoning & Tool Loop:** The LLM receives a concise multilingual system prompt, capped session history (`MAX_HISTORY_TURNS=8`), active customer/order context, and OpenAI/Ollama-format JSON schemas for all 10 tools. Native `tool_calls` and JSON fallback tool calls are parsed; malformed tool JSON triggers one schema-repair retry.
4. **Backend Validation & Confirmation Gates:** Before executing `initiate_return` or `cancel_order`, `AgentOrchestrator` intercepts unconfirmed calls, validates eligibility via backend tools, stores a `pending_action` in the session, and asks the customer to confirm.
5. **Escalation Rules:** Disputed payments (`ORDER` `payment_status == "disputed"`), explicit customer requests for a human, or repeated backend tool failures automatically trigger `escalate_to_human`, creating a simulated local support ticket and updating the UI Escalation banner.

---

## 7. RAG Architecture

- **Knowledge Base (`backend/app/knowledge_base/`):** 7 Markdown documents covering `shipping_policy.md`, `return_policy.md`, `refund_policy.md`, `cancellation_policy.md`, `payment_faq.md`, `product_faqs.md`, and `warranty_policy.md`.
- **Loader & Chunker:** `load_policy_documents()` reads Markdown files; `chunk_document()` splits on sections while preserving category, title, section heading, and overlap.
- **Embeddings & Index:** `SentenceTransformerEmbedder` (`sentence-transformers/all-MiniLM-L6-v2`, dimension `384`, L2-normalized) builds a FAISS `IndexFlatIP` inner-product index saved under `backend/data/faiss_index/` (`policies.index` + `chunks_metadata.json`).
- **Multilingual Query Normalization:** Because `all-MiniLM-L6-v2` is English-centric, `normalize_policy_query()` translates Hindi, Telugu, Hinglish, and Tenglish policy terms into canonical English retrieval keywords before querying FAISS.
- **Threshold Calibration (`RAG_MIN_SIMILARITY_THRESHOLD=0.35`):** Queries below threshold return an explicit *no sufficient policy evidence* response rather than guessing, instructing the assistant to admit uncertainty or offer escalation.

---

## 8. Database Schema

PostgreSQL 16 (via Docker Compose + Alembic revisions `20261219_0001` and `20261220_0002`) stores all structured customer support records. Monetary columns store integer currency subunits (**paise** for `INR`, named `*_cents` in the initial schema for compatibility).

| Table | Primary Key | Key Columns | Constraints & Indexes |
| --- | --- | --- | --- |
| `customers` | `customer_id` | `name`, `email` (unique, nullable), `phone_last4`, `preferred_language`, `created_at` | `email` never spoken in voice replies or `/api/customers` |
| `products` | `product_id` | `name`, `category`, `description`, `price_cents`, `currency` (`INR`), `stock`, `return_window_days`, `warranty_months`, `is_returnable`, `created_at` | Non-negative checks on `price_cents`, `stock`, `return_window_days`, `warranty_months` |
| `orders` | `order_id` | `customer_id` (FK), `order_status`, `payment_status`, `total_amount_cents`, `currency`, `order_date`, `estimated_delivery`, `tracking_number_masked`, `created_at` | `total_amount_cents >= 0`; indexes on `customer_id`, `order_status` |
| `order_items` | `order_item_id` | `order_id` (FK), `product_id` (FK), `quantity`, `unit_price_cents` | `UNIQUE(order_id, product_id)`, `quantity > 0`, `unit_price_cents >= 0` |
| `returns` | `return_id` | `order_id` (FK), `customer_id` (FK), `reason`, `status`, `refund_amount_cents`, `created_at` | `refund_amount_cents >= 0`; PostgreSQL partial unique index `uq_returns_active_order` preventing >1 active (`pending`, `approved`, `processing`) return per `order_id` |
| `return_items` | `return_item_id` | `return_id` (FK), `order_item_id` (FK), `product_id` (FK), `quantity`, `unit_refund_cents` | `quantity > 0`, `unit_refund_cents >= 0`; prorated item-level return tracking |
| `support_tickets` | `ticket_id` | `session_id`, `customer_id` (FK, nullable), `order_id` (FK, nullable), `issue_summary`, `escalation_reason`, `priority`, `status`, `is_local_simulation`, `created_at` | Indexes on `session_id`, `customer_id`, `status` |

**Synthetic Seed Data (`backend/scripts/seed_database.py`):**
- **Customers:** `CUST101` (`Aarav Sharma`, `en`, last-4 `4821`), `CUST102` (`Priya Nair`, `hi`, last-4 `7390`), `CUST103` (`Karthik Reddy`, `te`, last-4 `1154`).
- **Products:** `PROD201` (`AeroBook Pro 14 Laptop`), `PROD202` (`PulseBuds Wireless ANC`), `PROD203` (`EcoTherm Flask`), `PROD204` (`Digital Gift Voucher`, non-returnable).
- **Orders:** `ORD1001` (delivered 4d ago, eligible return), `ORD1002` (delivered 28d ago, expired return window), `ORD1003` (Digital Gift Voucher, non-returnable), `ORD1004` (cancelled/refunded), `ORD1005` (in transit), `ORD1006` (processing + disputed payment), `ORD1007` (existing active return `RET5001`).

---

## 9. Tool Descriptions

All 10 tools are registered in `backend/app/tools/registry.py` with Pydantic input validation and server-side ownership enforcement:

| Tool | Required Verification | Confirmation Required | Purpose & Rules |
| --- | --- | --- | --- |
| `get_order_status` | Verified session & ownership | No | Returns `order_status`, `order_date`, `estimated_delivery`, and masked tracking reference |
| `get_order_details` | Verified session & ownership | No | Returns itemized products, quantities, payment status, and formatted total |
| `check_return_eligibility` | Verified session & ownership | No | Evaluates delivery status, existing active returns, item returnability, product return window, and optional item-level quantities (`items`) |
| `initiate_return` | Verified session & ownership | **Yes** | Re-checks eligibility and inserts `returns` + `return_items` rows (`pending`) with prorated refund and updates order status to `return_requested` |
| `check_cancellation_eligibility` | Verified session & ownership | No | Allows cancellation only for `pending` or `processing` orders (unless payment is disputed) |
| `cancel_order` | Verified session & ownership | **Yes** | Marks eligible order `cancelled` (and `refund_initiated` if `paid`) |
| `get_product_information` | No | No | Queries `products` by ID or name substring for description, price, warranty, and stock |
| `search_faq` | No | No | Runs FAISS similarity search across the 7 policy documents with source attribution |
| `create_support_ticket` | No | No | Creates (or deduplicates open) `support_tickets` row with `is_local_simulation=True` |
| `escalate_to_human` | No | No | Creates/updates high-priority `support_tickets` row for human handoff and flags session escalation |

---

## 10. Technology Stack

- **Frontend:** Vanilla HTML5, CSS3, ES-module JavaScript, Web Speech API (`SpeechRecognition`, `SpeechSynthesis`), Web Audio API (`AnalyserNode` + `<canvas>` waveform)
- **Backend:** Python 3.12, FastAPI, Pydantic 2, Uvicorn, HTTPX, PyJWT, Redis (`redis-py`)
- **Database & Migrations:** PostgreSQL 16 (Docker Compose), SQLAlchemy 2.x, Alembic, `psycopg[binary]`
- **AI, Speech & RAG:** Ollama (`llama3.2:3b` default, optional `qwen2:7b`), deterministic `MockLLMProvider`, local `faster-whisper` STT adapter, streaming TTS chunker/Windows SAPI adapter, FAISS (`faiss-cpu`), `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Testing:** `pytest` (backend + 52-scenario eval), Node.js 20+ built-in `node --test` (frontend + legacy server)
- **Legacy Reference:** `server.js` + `lib/ollama.js` preserved for Week 1/Week 2 compatibility

---

## 11. Installation Instructions

Run from the `VoiceAIAgent` directory (`cd VoiceAIAgent` in Windows PowerShell):

```powershell
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python backend dependencies
pip install -r requirements.txt

# 3. Copy environment template (never commit .env)
Copy-Item .env.example .env
```

Requirements:
- **Python 3.12+**
- **Node.js 20+** (for `node --test` and optional legacy `npm start`)
- **Docker Desktop** (for PostgreSQL 16)
- **Ollama** (for local LLM inference)
- **Google Chrome** or **Microsoft Edge** (for browser Web Speech API support)

---

## 12. Environment Variables

Defined in `.env.example` (never hardcode secrets or place keys in frontend files):

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `VoxAssist API` | FastAPI OpenAPI title |
| `APP_ENV` | `development` | Environment label |
| `BACKEND_HOST` | `127.0.0.1` | FastAPI bind host |
| `BACKEND_PORT` | `8000` | FastAPI bind port |
| `SESSION_TTL_SECONDS` | `1800` | In-memory session expiry in seconds |
| `MAX_HISTORY_TURNS` | `8` | Conversation turns kept in LLM prompt context |
| `RATE_LIMIT_PER_MINUTE` | `60` | Sliding-window API rate limit per client/session |
| `DATABASE_URL` | `postgresql+psycopg://voxassist:change_me@localhost:5432/voxassist` | Primary PostgreSQL SQLAlchemy URL |
| `TEST_DATABASE_URL` | `postgresql+psycopg://voxassist:change_me@localhost:5432/voxassist_test` | Isolated PostgreSQL test URL |
| `POSTGRES_DB` | `voxassist` | Docker Postgres database name |
| `POSTGRES_USER` | `voxassist` | Docker Postgres user |
| `POSTGRES_PASSWORD` | `change_me` | Docker Postgres password (required by `docker-compose.yml`) |
| `LLM_PROVIDER` | `ollama` | `ollama` or `mock` |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Default local Ollama model |
| `LLM_TIMEOUT_MS` | `30000` | Backend LLM request timeout (ms) |
| `SESSION_STORE_BACKEND` | `memory` | `memory` or `redis` |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Redis connection URL when `SESSION_STORE_BACKEND=redis` |
| `STT_PROVIDER` | `browser` | `browser`, `whisper` (`faster-whisper`), or `mock` |
| `TTS_PROVIDER` | `browser_stream` | `browser_stream` or `windows_sapi` |
| `JWT_SECRET_KEY` | *(dev default)* | HS256 secret for `POST /api/auth/token` Bearer JWTs |
| `REQUIRE_OAUTH_TOKEN` | `false` | Require `Authorization: Bearer <token>` on `/api/assistant/turn*` |
| `CRM_WEBHOOK_URL` | *(empty)* | Optional CRM ticketing webhook endpoint (`X-VoxAssist-Signature` HMAC-SHA256) |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | SentenceTransformer embedding model |
| `RAG_MIN_SIMILARITY_THRESHOLD` | `0.35` | Minimum cosine/IP score to accept retrieved chunks |
| `RAG_TOP_K` | `4` | Maximum policy chunks passed to `search_faq` |

---

## 13. Ollama Setup

1. Install and start Ollama locally (`http://127.0.0.1:11434`).
2. Pull the default local model:

```powershell
ollama pull llama3.2:3b
ollama list
```

*(Optional)* For model benchmarking, also pull `qwen2:7b`: `ollama pull qwen2:7b`. If you want to run without an external LLM during demos/tests, set `LLM_PROVIDER=mock` in `.env`.

---

## 14. Database Setup

```powershell
# 1. Start PostgreSQL 16 in Docker (persists data in named volume voxassist_pgdata)
docker compose up -d
docker compose ps

# 2. Apply Alembic migrations
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head

# 3. Seed synthetic e-commerce data (idempotent)
.\.venv\Scripts\python.exe backend/scripts/seed_database.py

# 4. Build the local FAISS policy index (required once if index files are absent)
.\.venv\Scripts\python.exe backend/scripts/build_rag_index.py
```

To stop PostgreSQL without deleting data:

```powershell
docker compose down
```

*(Wait until Docker Desktop engine is running before executing `docker compose up -d`. Running `backend/scripts/seed_database.py` multiple times updates/skips rows cleanly without duplicates.)*

---

## 15. Running the Application

Start the FastAPI backend (which also serves the frontend dashboard at `/` and OpenAPI docs at `/api/docs`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Then open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in **Google Chrome** or **Microsoft Edge**.

Key API endpoints:
- `GET /api/health` — API health, DB reachability, active session count
- `POST /api/auth/token` — Issues signed HS256 OAuth-style Bearer JWT for customer verification
- `POST /api/sessions` / `GET /api/sessions/{id}` / `DELETE /api/sessions/{id}`
- `POST /api/sessions/{id}/verify` — Demo customer verification (`customer_id` + `phone_last4`)
- `PATCH /api/sessions/{id}/language` — Update active session language (`en`, `hi`, `te`)
- `GET /api/customers` — Non-PII demo customer directory
- `POST /api/assistant/turn` — JSON agent turn orchestration
- `POST /api/assistant/turn/stream` — SSE streaming (`state`, `tool_call`, `token`, `speech_chunk`, `final`) for lower time-to-first-audio
- `POST /api/speech/transcribe` — Local audio transcription via configured STT provider (`faster-whisper` / `mock`)
- `POST /api/speech/synthesize/stream` — Streaming incremental TTS sentence/WAV chunks
- `GET /api/metrics` / `POST /api/metrics/speech` — Local performance and speech-duration telemetry

*(Legacy Week 1/2 Node.js server remains runnable with `npm start` on `http://localhost:3000`.)*

---

## 16. Testing and Evaluation

```powershell
# Backend Python test suite (46 tests)
.\.venv\Scripts\python.exe -m pytest backend/tests -v

# Frontend & legacy server test suite (22 tests)
node --test

# RAG threshold calibration check
.\.venv\Scripts\python.exe backend/scripts/calibrate_rag.py

# Deterministic 52-scenario evaluation suite (writes backend/eval/evaluation_report.md)
.\.venv\Scripts\python.exe backend/eval/run_eval.py

# Live local Ollama benchmark: llama3.2:3b vs qwen2:7b (writes backend/eval/benchmark_report.md)
.\.venv\Scripts\python.exe backend/eval/benchmark_models.py
```

### Verified Evaluation Summary (`backend/eval/evaluation_report.md`)
- **52 / 52 scenarios passed (100.0%)** across `order_tracking` (9/9), `returns_and_cancellations` (10/10), `rag_and_hallucination` (9/9), `voice_and_api` (8/8), `agent_behavior` (8/8), and `multilingual` (8/8) using deterministic `MockLLMProvider` + real `ToolRegistry` + real FAISS `all-MiniLM-L6-v2` + seeded SQLite DB.
- **Tool Selection Accuracy:** `100.0%` | **RAG Retrieval Relevance:** `100.0%` | **Escalation Accuracy:** `100.0%` | **End-to-End Turn Latency (p50 / p95):** `6.94 ms / 52.27 ms`.

### Live CPU Ollama Benchmark (`backend/eval/benchmark_report.md`)
Measured with `ollama ps` running 100% on CPU and a 45s per-call timeout across 8 cases (`BM01`–`BM08`):
- **`llama3.2:3b`:** `5/8` completed (`p50 = 24680.38 ms`, `p95 = 55454.43 ms`), `100%` tool selection accuracy on completed tool calls, `38%` strict term-match correctness, `0%` multilingual completion within 45s CPU timeout.
- **`qwen2:7b`:** `1/8` completed (`p50 = 33462.36 ms`), timed out at 45s on 7/8 multi-turn tool calls on CPU.

---

## 17. Screenshots and Demo

### 90-Second Portfolio Demonstration Script

1. **0:00–0:15 — Dashboard & Demo Verification:**
   Open `http://127.0.0.1:8000` in Chrome/Edge. Show the header (`Connected`, active session badge, `EN / HI / TE` language selector) and the **Customer Context** sidebar. Select **CUST101 (Aarav Sharma)** and verify with last 4 digits **`4821`**.
2. **0:15–0:35 — Order Tracking (`ORD1005`) via Voice:**
   Click **Start Listening** (watch the animated audio waveform) and ask:
   *"Where is my order ORD1005?"*
   Point out `Thinking...`, the `get_order_status` tool badge in the transcript, spoken reply (*in transit*, expected delivery date), Customer Context updating to `ORD1005`, and automatic mic resume.
3. **0:35–0:55 — Two-Step Return Confirmation Gate (`ORD1001`):**
   Ask: *"Can I return order ORD1001 because it does not fit well?"*
   Show `check_return_eligibility` confirming eligibility (delivered 4 days ago within 14-day window) and asking for explicit confirmation; reply *"Yes, confirm the return."* to trigger `initiate_return`, creating a real return record (`RET...`) in the Customer Context sidebar.
4. **0:55–1:15 — Policy Grounding (RAG) & Multilingual Switch:**
   Ask: *"How many days do card refunds take?"* (shows `search_faq` + `refund_policy` source chip). Switch language to **Hindi (`hi`)** or speak *"मेरा ऑर्डर ORD1002 वापस हो सकता है क्या?"* and show Hindi response + language chip update.
5. **1:15–1:30 — Human Escalation (`ORD1006` / Complaint):**
   Switch to **CUST103 (`1154`)** or ask to speak to a human representative; show `escalate_to_human` creating a simulated local ticket (`TKT...`) and displaying the Escalation badge in Customer Context.

---

## 18. Limitations

- **Browser Speech API Dependency:** Default browser `SpeechRecognition` requires Chromium-based browsers (Chrome/Edge) and internet connectivity for browser speech servers unless `faster-whisper` (`faster-whisper` pip package) is installed for `POST /api/speech/transcribe`; regional TTS voice availability (`hi-IN`, `te-IN`) depends on OS speech packs (falling back gracefully to displayed text when absent).
- **CPU Inference Latency:** Local 7B Ollama models (`qwen2:7b`) exceed a 45s timeout on CPU-only hardware, and `llama3.2:3b` averages ~24.7s p50 on CPU and can misformat paise amounts (e.g., `129900` paise rendered as `₹129.90` instead of `₹1,299.00`).
- **Simulated Fallback When CRM/Redis Unconfigured:** By default (`SESSION_STORE_BACKEND=memory`, `CRM_WEBHOOK_URL` empty), sessions run in-memory and tickets stay local (`is_local_simulation=True`) until Redis (`docker compose --profile redis up -d`) and CRM webhook env vars are configured.
- **PostgreSQL Docker Tests Require Running Engine:** When Docker Desktop is stopped, the 2 live PostgreSQL schema/partial-index tests skip cleanly while SQLite-backed backend tests run.

---

## 19. Future Improvements

- **GPU-Backed Local LLM Inference:** Run `qwen2.5:7b` or `llama3.1:8b` on GPU for sub-2s voice latency and stronger Hindi/Telugu tool-calling accuracy.
- **Pre-installed Local Neural TTS & Browser MediaRecorder UI:** Bundle `piper-tts` / `faster-whisper` weights in Docker and wire a one-click `MediaRecorder` toggle in the UI for offline STT/TTS.
- **Live PostgreSQL & Redis CI Pipeline:** Add GitHub Actions services for PostgreSQL 16 and Redis 7 to execute all DB and Redis integration tests on every commit.
