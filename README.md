---
title: AI Invoice Auditor
emoji: 📄
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# AI Invoice Auditor

A multi-agent system that ingests invoices (PDF, DOCX, scanned images), extracts
structured data with schema-validated LLM outputs, translates non-English line
items, validates against configurable business rules, pauses for human review
when confidence is low, and answers natural-language questions about processed
invoices over a vector index. Built on LangGraph, LangChain, Groq (Llama 3.3
70B), ChromaDB, Supabase (Postgres + Storage), FastAPI and Next.js, with a Redis
cache-aside layer and Arq workers for the asynchronous ingest path.

---

## Architecture

```
   Next.js dashboard                FastAPI (api/server.py)
   /, /invoices/[name], /chat  ──►  /process  /invoices  /chat  /upload
                                     │                    │
                    ┌────────────────┘                    └──────────────┐
                    ▼                                                    ▼
        ┌───────────────────────┐                          ┌──────────────────────┐
        │  LangGraph pipeline   │                          │  Agentic RAG chat    │
        │  extractor            │                          │  retrieve → generate │
        │    → translate        │                          │       → reflect      │
        │    → validation       │                          └──────────┬───────────┘
        │    → reporting        │                                     │
        │    → [human review]   │◄── HITL interrupt                   ▼
        │    → final saver      │                              ChromaDB vectors
        └───────────┬───────────┘
                    │
   ┌────────────────┼─────────────────┬──────────────────┐
   ▼                ▼                 ▼                  ▼
 Redis          Supabase          Supabase           Arq workers
 cache +        Postgres          Storage            (async ingest,
 locks +        (reports,         (invoice           retries, DLQ)
 token bucket   checkpoints)      blobs)
```

---

## Agent pipeline

- **Six-node LangGraph DAG** — `extractor → translate → validation → reporting →
  {human | final}`. A strictly linear chain: every node consumes the previous
  node's state write.
- **Human-in-the-loop** — `reporting` routes low-confidence or discrepant
  invoices to an `interrupt()` node. State is checkpointed to Postgres, so the
  pause survives a redeploy and resumes on approve/reject from the dashboard.
- **Schema-validated structured outputs** — extraction and translation use
  Pydantic models via `with_structured_output(method="function_calling")`, so
  the model is constrained to a schema instead of emitting free-form JSON.
- **Guardrails** — regex-based PII redaction and prompt-injection filtering on
  chat input and output (`api/guardrails.py`).
- **Agentic RAG** — a second LangGraph subgraph (`retrieve → generate →
  reflect`) over ChromaDB, plus a generative-UI tool registry the model calls to
  render invoice cards, vendor stats and anomalies.
- **MCP server** — `mcp_server.py` exposes the same tools to any MCP client
  (Claude Desktop, Cursor) as a thin wrapper over the HTTP API.
- **Rules engine** — tolerances, accepted currencies, required fields and the
  auto-approval threshold live in `config/rules.yaml`, decoupled from code.

## Infrastructure

- **Accept-and-poll API** — `POST /invoices` persists, enqueues and returns
  `202 + job_id`; `GET /invoices/jobs/{job_id}` reports status. The original
  synchronous `POST /upload` + `POST /process` path still works unchanged.
- **Arq workers** — async end to end over the Redis already present, with
  exponential-backoff retries, a max-attempts ceiling, and a bounded dead-letter
  list so a poison document is inspectable rather than silently dropped.
- **Cache-aside** (`cache.py`) — OCR keyed on file content hash (TTL 7d) and
  temperature-0 LLM calls keyed on prompt hash (TTL 24h). Never read-through: a
  Redis outage makes every lookup a miss and every write a no-op, so the
  pipeline degrades to its uncached speed rather than erroring.
- **Shared token bucket** — denominated in **tokens** per minute, because Groq
  enforces quota as TPM rather than RPM. Estimates cost before the call and
  reconciles against real usage after. Fails open.
- **Distributed locks** — per-invoice `SET NX PX`, released only via a Lua
  compare-and-delete, so an expired lock now held by another worker is never
  deleted by its previous holder.
- **Idempotency** — `SET idem:{action}:{request_id} NX EX 86400` on
  approve/reject, so a replayed decision does not resume a graph interrupt twice.
- **Bounded concurrency** — across invoices, not inside the DAG. Both graphs are
  linear chains, so there is nothing within one invoice to overlap.
- **Docker Compose** — `api`, `worker`, `redis`, `postgres`, with worker replicas
  configurable for benchmarking.

---

## Benchmarks

10 fixtures, Apple M4, Groq free tier. Full detail, raw JSONL/CSV and method
notes in [BENCHMARKS.md](BENCHMARKS.md).

| Result | Measured |
|---|---|
| Groq round-trips per invoice | 4 → **3** |
| Warm re-run of the corpus | 44.85 s → **0.69 s**, 29 → 0 LLM calls, 20,375 → 0 tokens |
| Request latency, 202 vs synchronous | ~0.1 ms p50 vs **1.81 s** median |
| Concurrency, 1 → 4 workers | **No speedup** — see below |

Two results that did **not** go the way the plan assumed, kept here rather than
buried:

- **Concurrency does not help.** The workload is token-quota-bound. The corpus
  costs 20,348 tokens against a 12,000 TPM ceiling, so it cannot complete faster
  than ~102 s of quota time at any worker count. Four workers *appeared* 2.5×
  faster only because they silently failed 47% of LLM calls with 429s. Only the
  sequential run completed all 10 invoices.
- **The cache win is a re-run win.** The 65× figure is the same corpus processed
  twice. Hit rate on genuinely new invoices is ~0. The defensible claim is
  "eliminates redundant recomputation on reprocessing", not "65× faster".

A correctness bug found by measuring: translation was silently failing and
falling back to untranslated text with `confidence = 1.0` — the sentinel for
"already English" — which let untranslated foreign invoices pass the
auto-approval threshold. Fixed; see BENCHMARKS.md.

---

## Quickstart

```bash
git clone https://github.com/Jaskirat-s7/ai-invoice-auditor.git
cd ai-invoice-auditor
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Fill in `GROQ_API_KEY` and the Supabase credentials. Tesseract is required for
the OCR path (`brew install tesseract`, or `apt-get install tesseract-ocr`).

Run the whole stack:

```bash
docker compose up --build
```

Or the API alone against a local Redis:

```bash
redis-server --daemonize yes --maxmemory-policy allkeys-lru
.venv/bin/uvicorn api.server:app --reload --port 8000
```

Frontend:

```bash
cd web && npm install && npm run dev
```

Tests (Redis-backed tests skip cleanly if Redis is not running):

```bash
.venv/bin/python -m pytest
```

Benchmarks:

```bash
.venv/bin/python scripts/benchmark.py --agents-only --label my-run
```

---

## Versions

| Tag | Contents |
|---|---|
| [v1.0-agentic](https://github.com/Jaskirat-s7/ai-invoice-auditor/tree/v1.0-agentic) | The agent pipeline alone — 6-node LangGraph DAG, HITL with Postgres checkpointing, agentic RAG over ChromaDB, MCP server. No caching, no queue, no distributed coordination. |
| [v2.0-distributed](https://github.com/Jaskirat-s7/ai-invoice-auditor/tree/v2.0-distributed) | Adds the infrastructure layer — Redis cache-aside, Arq workers, shared token bucket, distributed locks, idempotency, Docker Compose, a pytest suite, and the measured benchmarks above. |

---

## Project layout

```
├── api/                  # FastAPI app (server.py), Supabase db/storage, guardrails
├── web/                  # Next.js frontend (App Router)
├── graph.py              # LangGraph workflow definition + Postgres checkpointer
├── agents/               # extractor, translator, validation, reporting, saver, rag_agents/
├── graph_utils/          # parsing, OCR, embeddings, mailbox, LLM gateway, instrumentation
├── cache.py              # Redis cache-aside, token bucket, locks, idempotency
├── jobs.py               # Arq worker, bounded-concurrency batch runner, DLQ
├── scripts/              # benchmark harness, fixture generator, Supabase migration
├── tests/                # pytest suite
├── benchmarks/           # raw JSONL/CSV results + environment capture
├── config/rules.yaml     # Business rules
├── inbox/                # Sample invoice fixtures
└── docDB/                # Local ChromaDB vector store (when not using Chroma Cloud)
```

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required |
| `GROQ_REASON_MODEL` | `llama-3.3-70b-versatile` | Extraction, translation, reporting, chat |
| `SUPABASE_DB_URL` | — | Required; LangGraph Postgres checkpointer |
| `REDIS_URL` | `redis://localhost:6379/0` | Cache, locks, queue |
| `CACHE_ENABLED` | `1` | Set `0` to bypass the cache entirely |
| `GROQ_TPM_LIMIT` | `0` | Shared tokens-per-minute ceiling; `0` disables |
| `PROCESS_CONCURRENCY` | `4` | Invoices processed in parallel by `/process` |
| `CHECKPOINT_POOL_SIZE` | `10` | Postgres connection pool for concurrent graph runs |
| `ARQ_MAX_TRIES` | `3` | Retries before a job goes to the dead-letter list |

---

## Deployment

| Layer | Host | Notes |
|---|---|---|
| Backend API | HuggingFace Spaces (Docker) | Free tier, 16 GB RAM |
| Frontend | Vercel | Set `NEXT_PUBLIC_API_URL` to the Space URL |
| Postgres + Storage | Supabase | Free tier |
| Redis | Upstash | Free tier, `rediss://` TLS |
| LLM | Groq | Free tier |

**Memory is the binding constraint.** `api/server.py` loads
sentence-transformers at module import, which is **~500 MB RSS before the app
does anything**; real usage lands around 700 MB–1 GB. That rules out every
512 MB free tier — Render free, Fly's default VM, Railway's smallest. Measured
with `resource.getrusage` after `get_embedding_model()`.

HuggingFace Spaces is the recommended target because it gives 16 GB on the free
CPU tier, runs Docker (so `tesseract` and `poppler` install properly), and this
repo already ships a `Dockerfile` on port 7860 plus
`.github/workflows/sync-to-hf.yml` to auto-deploy on push to `main`.

The Dockerfile bakes the embedding model into the image at build time — without
that it downloads during startup, before uvicorn binds the port, which risks
the platform's startup timeout on a cold boot.

Copy `.env.deploy.example` for the full list of required variables. Three that
are easy to get wrong:

- **`SUPABASE_DB_URL`** — use the **session pooler** host
  (`aws-0-<region>.pooler.supabase.com`), not `db.<ref>.supabase.co`. The
  direct host is IPv6-only and many hosts cannot resolve it. Username is
  `postgres.<ref>`, not `postgres`. URL-encode the password (`@` → `%40`).
- **`CORS_ORIGINS`** — must exactly match the deployed frontend origin, scheme
  included, no trailing slash, or the browser blocks every request.
- **`PROCESS_CONCURRENCY=1`** — the workload is token-quota-bound; concurrency
  produces 429s rather than throughput. See BENCHMARKS.md.

The Arq worker is a second process and is **not** deployed on Spaces (one
container per Space). The synchronous `POST /process` path is unaffected; only
the `POST /invoices` accept-and-poll route needs a worker, and it is available
via `docker compose` locally.

---

## License

MIT — see [LICENSE](LICENSE).
