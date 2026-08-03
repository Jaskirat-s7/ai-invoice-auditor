# CONTEXT HANDOFF — Interview-Prep Sessions on ai-invoice-auditor

> **To the assistant reading this:** This file is a handoff from a previous Claude Code
> session. Read it fully, then continue from the **"WHERE WE LEFT OFF"** section at the
> bottom. Do not re-explain things already covered unless asked.

---

## 1. Who the user is & the goal

- **Jaskirat Singh** — B.Tech CSE student at NIT Jalandhar (2023–27), GSoC 2026 contributor.
- **Goal:** placement interviews are coming up. He must understand THIS repo deeply enough
  to answer any question about it.
- **Level:** genuine beginner to AI / RAG / agents. Knows Python and basic backend.
- **Resume** (at `/Users/jaskiratsingh/Downloads/resume_best-30.pdf`) lists this project as
  **"Agentic Invoice Pipeline"** — headline bullet is the *6-agent LangGraph pipeline with
  HITL + Postgres checkpointing*; second bullet is the *agentic RAG chat (ChromaDB Cloud,
  10 function-calling tools, MCP server, guardrails, SSE streaming)*.

## 2. Teaching rules the user asked for (FOLLOW THESE)

1. Explain every AI concept **from scratch, plain language + real-world analogy**; define
   terms inline the first time they appear.
2. Explain **his actual code** (file:line references), NOT generic textbook RAG.
3. Be **honest where the code deviates from best practice** — interviewers probe gaps.
4. Work in **phases; pause after each** and ask before going deeper / moving on.
5. When he asked for "easier," it meant: slower, story-first, every term justified.

## 3. The agreed phase plan & status

| Phase | Content | Status |
|---|---|---|
| 0 | Repo map, what/why, file-by-file | ✅ Done (twice — second time beginner-friendly, every term defined) |
| 1 | Concepts from zero (LLM, embeddings, vector store, chunking, RAG, agentic, LangGraph, HITL, Postgres roles) | ✅ Done |
| 2 | Architecture + data flow; traced INV_DE_004.pdf end-to-end with real data; State field-by-field table | ✅ Done |
| — | (Detour) LOC count; RAG side from scratch; code simplification; learn_rag.py build-along | ✅ / ⏳ see below |
| 3 | Design decisions (why LangGraph/Postgres/HITL/embedding model/prompts + alternatives) | ❌ Not started |
| 4 | Interview prep: 60-sec pitch, 20–25 Q&A, weak spots, questions to ask back | ❌ Not started |
| 5 | Save everything to STUDY_GUIDE.md | ❌ Not started |
| — | Pipeline deep-dive ("learn the pipeline afterwards") | ❌ Promised, not started |

## 4. Code changes made in the previous session (UNCOMMITTED)

`git status`: modified `agents/rag_agents/retrieval_agent.py`; deleted
`agents/rag_agents/sql_agent.py` and `agents/rag_agents/indexing_agent.py`.

1. **Simplified `agents/rag_agents/retrieval_agent.py`** — removed the LLM tool-call
   routing (old flow: bind `@tool retrieve` → LLM decides → ToolNode executes). Now it
   directly does `db.similarity_search(query, k=5)` and joins
   `f"{doc.metadata}\n{doc.page_content}"`. Contract unchanged
   (`state["query"]` in → `state["content"]` out). Saves one LLM call + a Groq
   malformed-tool-JSON failure mode. Verified: py_compile OK, rag.py wiring untouched.
   **NOT verified end-to-end** (needs Groq + Chroma keys).
2. **Deleted dead files:** `sql_agent.py` (broken import `from testing import demo`) and
   `indexing_agent.py` (tutorial chunker, chunk_size=1000/overlap=200, never imported).
   Verified zero remaining references.
- Interview narrative this enables: *"I audited the RAG module, removed an unused indexer
  and a broken SQL stub, and cut an unnecessary LLM routing call from retrieval."*
- User has NOT committed these; offer to commit when appropriate.

## 5. Key findings / honesty flags (the "weak spots" list so far)

1. **README overclaims**: says FAISS (code uses **Chroma**); lists `mock_erp/` and
   `data/ERP_mockdata/` which **don't exist**. `validation.py` comments "No ERP lookup" —
   the "ERP discrepancies detected" reason string is a leftover label on plain math checks.
2. **Tax bug (big one)**: `validation.py` compares header total vs sum of line totals, but
   header includes tax → almost every taxed invoice gets a false "totals don't match" flag
   → routed to manual review. Real trace: INV_DE_004 header 1760 vs lines 1600 (10% MwSt);
   INV_EN_001 same (1617 vs 1470).
3. **`api/server.py` is 1,667 lines (~47% of Python)** — does routing, indexing, chat
   tools, stats, streaming. Should be split. Own it before being caught.
4. **"Agents" that aren't AI**: validation + approve/reject decision are deterministic
   Python (good engineering, but don't oversell as autonomous agents).
5. **translation_confidence is LLM self-grading** (translator asks the LLM to score its own
   translation 0–1); reflection node likewise self-grades — noisy/biased, and
   `/chat/stream` code itself dropped self-scoring with a comment saying so.
6. **RAG state carries `llm`/`db` as state fields** — works, but state should be data, not
   dependencies (idiomatic: closures or `configurable`).
7. **Embeds `str(chunk)` of JSON** rather than prose summaries — embedding models prefer
   natural language.
8. Aggregate-query regex bypass (`_AGG_PATTERNS` in server.py) is a smart fix for "top-k
   can't count" — interview gold, know it.

## 6. Facts established (don't re-derive)

- **Two graphs**: pipeline graph (`graph.py`, 6 nodes: extractor → translate → validation
  → reporting → [router] → human/final, PostgresSaver checkpointer, `interrupt()` in
  `human_review`, `resumer()` resumes via `Command(resume=...)` + `thread_id`=file stem)
  and RAG subgraph (`agents/rag_agents/rag.py`: retrive → generate → reflection, no
  checkpointer).
- **Postgres (Supabase) plays 3 roles**: `reports` table, LangGraph checkpoints,
  `processed_files` tracker. Vectors are in **Chroma** (cloud if CHROMA_API_KEY+TENANT set,
  else local `docDB/chroma.sqlite3`) — NOT pgvector.
- **Two chat endpoints**: `/chat` (pure RAG subgraph + aggregate bypass) and
  `/chat/stream` (guardrails → LLM picks from ~10 tools incl. approve/reject write actions
  → SSE streaming with PII redaction). Frontend uses the stream one.
- **Indexing**: `_refresh_index_from_reports` (server.py) is the single writer;
  RecursiveJsonSplitter max_chunk_size=1999; manifest file tracks payload-hash + vector IDs
  to avoid duplicate embeddings on re-process.
- **Models**: Groq Llama 3.3 70B ("reason") + Llama 3.1 8B (base) via `LLM_Gateway`
  (rate-limit retry/backoff); embeddings = sentence-transformers/all-MiniLM-L6-v2
  (384-dim, local, singleton in graph_utils/embeddings.py).
- **LOC**: Python 3,553 · web/ 4,349 · total ~7.9k. graph.py is only 85 lines.
- **Sample invoices extracted** (real data used in the Phase-2 trace):
  INV_EN_001 = Global Logistics Ltd, $1617 total, 3 line items, subtotal 1470 + 10% tax.
  INV_DE_004 = HafenLogistik GmbH (German), €1760, 2 items (Transportkisten,
  Sicherheitswesten), subtotal 1600 + 10% MwSt → gets manual_review via tax flag.

## 7. DECISION MADE: keep the pipeline

User asked whether to delete the 6-agent pipeline to make it "just a RAG project."
**Answer given and accepted: NO.** Reasons: resume's headline claim IS the pipeline; repo
is linked on the resume (integrity risk); the RAG chat indexes reports the pipeline
produces (no pipeline → no data); HITL+checkpointing is the differentiator (RAG chatbots
are commodity). Do not re-open this unless he insists.

## 8. learn_rag.py build-along (Steps 1–5 delivered, Step 6 pending)

We are rebuilding a minimal RAG in `learn_rag.py` (repo root) with the user typing each
step himself. **The file does not exist in the repo yet** — user may have it untyped or
elsewhere. Full code delivered so far:

```python
# learn_rag.py — my RAG, rebuilt from scratch to understand it.

# ---- Step 1: the "library" (embeddings + vector store) ----

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(collection_name="learn_rag", embedding_function=embedder)

invoices = [
    Document(
        page_content="Invoice INV-1001 from Global Logistics Ltd, total $1617.00. "
                     "Items: pallet wrapping film, industrial gloves, safety helmets.",
        metadata={"file_name": "INV_EN_001", "vendor": "Global Logistics Ltd"},
    ),
    Document(
        page_content="Invoice RE-2025-004 from HafenLogistik GmbH, total EUR 1760.00. "
                     "Items: 40 transport crates, 60 safety vests.",
        metadata={"file_name": "INV_DE_004", "vendor": "HafenLogistik GmbH"},
    ),
    Document(
        page_content="Invoice INV-2003 from Iberia Office Supplies, total EUR 240.50. "
                     "Items: printer paper, ink cartridges, staplers.",
        metadata={"file_name": "INV_ES_003", "vendor": "Iberia Office Supplies"},
    ),
]

db.add_documents(invoices)
print(f"Indexed {db._collection.count()} invoices.")

# ---- Step 2: the shared clipboard (state) ----

from typing import TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStore


class RAGState(TypedDict):
    llm: BaseChatModel      # the LLM every node will use
    db: VectorStore         # the Chroma store from Step 1
    query: str              # the user's question (input)
    content: str            # what retrieval found (middle)
    response: str           # the final answer (output)

# ---- Step 3: node 1 — retrieval ----

def retrieval_node(state: RAGState) -> RAGState:
    """Find the invoice chunks most similar to the query."""
    query = state["query"]
    db = state["db"]

    docs = db.similarity_search(query, k=2)

    if docs:
        content = "\n\n".join(
            f"{doc.metadata}\n{doc.page_content}" for doc in docs
        )
    else:
        content = "No relevant invoices found."

    state["content"] = content
    return state

# ---- Step 4: node 2 — generation ----

def generation_node(state: RAGState) -> RAGState:
    """Answer the query using ONLY the retrieved content."""
    query = state["query"]
    content = state["content"]
    llm = state["llm"]

    prompt = f"""You are an invoice assistant.
Answer the user's question using ONLY the content below.
If the answer is not in the content, say "I don't have that information."
Cite the file_name of the invoice you used.

## Question
{query}

## Content
{content}
"""

    result = llm.invoke(prompt)
    state["response"] = result.content
    return state

# ---- Step 5: wire the graph ----

from langgraph.graph import StateGraph, START, END

graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieval_node)
graph.add_node("generate", generation_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

rag_app = graph.compile()
```

**Step 6 (NOT yet delivered): run it.** Plan: create `ChatGroq` LLM (needs GROQ_API_KEY
from .env), call `rag_app.invoke({"query": "...", "llm": llm, "db": db})`, print
`result["response"]`, ask 2–3 questions (one answerable, one about a non-indexed invoice
to show the "I don't have that information" grounding, one showing k=2 filtering).
Teaching points per step were: node=plain function; same-embedder rule; grounding
instruction + permission to say "I don't know" + citations; nodes communicate only via
state; `.content` unwrap of AIMessage; compile() validates; no checkpointer needed for
fire-and-forget chat (vs pipeline's PostgresSaver).

## 9. WHERE WE LEFT OFF / NEXT STEPS (in order)

1. **Finish Step 6 of learn_rag.py** — run it live (check whether the user created the
   file first; if not, have him create it from §8 above).
2. **Pipeline deep-dive** (was deferred by user: "the pipeline thing lets learn it
   afterwards") — graph.py + the 6 agents, same line-by-line style.
3. **Phase 3** — design decisions & tradeoffs (why LangGraph vs plain loop/LangChain; why
   Postgres+Supabase vs Pinecone etc.; why HITL; why MiniLM; prompt structure; be honest
   about convenience choices).
4. **Phase 4** — 60-second pitch, 20–25 grouped Q&A with model answers grounded in the
   code, 5 weak spots + honest answers (seed from §5), 5 questions to ask interviewers.
5. **Phase 5** — write STUDY_GUIDE.md into the repo.
6. Housekeeping: offer to commit the uncommitted changes (§4).
