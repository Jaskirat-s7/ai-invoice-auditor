# RAG Study Guide — ai-invoice-auditor

> Interview-prep notes for Jaskirat. Plain-language, grounded in THIS repo's code
> (file:line references), honest about where the code deviates from best practice.
> Built stage-by-stage. Each stage lists the **resume keywords** it explains.

## The RAG lifecycle (the map)

| Stage | Name | Status |
|---|---|---|
| 1 | Ingestion & Chunking | ✅ (this doc) |
| 2 | Embeddings | ✅ (this doc) |
| 3 | Vector Store & Retrieval | ✅ (this doc) |
| 4 | Generation & Grounding | ✅ (this doc) |
| 5 | Agentic RAG (reflection, tools, aggregate bypass) | ✅ (this doc) |
| 6 | Evaluation & Failure Modes | ⬜ |

Your happy-path model (correct): chunk → embed → store → embed query → retrieve
top-k → generate. Each stage below is the *depth under one of those steps*.

---

# STAGE 1 — Ingestion & Chunking

**Resume keywords covered:** *"processing multilingual PDFs, DOCX, and Tesseract
OCR scans"*, *"HuggingFace embeddings"* (feeds this), *"ChromaDB (vector store)"*
(what ingestion writes to).

**Definition.** *Ingestion* = getting raw source material INTO the system in a
usable form. It has two sub-steps:
1. **Loading / parsing** — pull raw *text* out of files (PDF, DOCX, image).
2. **Chunking** — cut that text into small pieces the embedder can handle.

## 1.0 The key insight: this project has TWO ingestion flows

Most candidates say "we chunk the PDFs." In *your* repo that's wrong, and knowing
the difference is an instant credibility win.

**Flow A — Document ingestion (into the PIPELINE).** Raw invoice files →
extract text → LLM turns text into a structured JSON report → saved in Postgres.
This is where *"multilingual PDFs, DOCX, Tesseract OCR"* lives.
- Dispatcher: `graph_utils/readcontent.py:5` — routes by file extension.
- PDF → `pdfplumber` (`graph_utils/read_pdf.py:14`) — reads the text layer page by page.
- PNG/JPG → `pytesseract` OCR (`graph_utils/read_images.py:22`).
- DOCX → `python-docx`, walks the body preserving paragraphs + tables
  (`graph_utils/read_docx.py:24`).
- Then the extractor agent (`agents/extractor_agent.py`) sends that text to the
  LLM and gets structured fields back.

**Flow B — RAG ingestion (into the VECTOR STORE).** The *already-structured JSON
reports* (output of Flow A, stored in Postgres) → chunked → embedded → Chroma.
- `_refresh_index_from_reports` in `api/server.py:822` is the **single writer**.
- **So the RAG never chunks a PDF. It chunks JSON reports.** That's why the code
  uses a *JSON* splitter, not a text splitter.

## 1.1 Loading / parsing (Flow A) — the keyword details

- **PDF (`pdfplumber`)** extracts the *embedded text layer*. ⚠️ **Weak spot:** a
  *scanned* (image-only) PDF has no text layer → `pdfplumber` returns empty and
  there is **no OCR fallback for PDFs** (only PNG/JPG go through Tesseract). Say
  this before an interviewer finds it: "digital PDFs work; a scanned PDF would
  need a pdf2image→Tesseract fallback I haven't added."
- **OCR = Optical Character Recognition** — turns a *picture of text* into real
  characters. Tesseract is the open-source OCR engine. Needed when the invoice is
  a scan/photo, not a digital file.
- **Multilingual.** pdfplumber & python-docx are language-agnostic (they copy
  whatever characters are in the file). ⚠️ **Weak spot:** Tesseract defaults to
  **English**. `read_images.py:22` calls `image_to_string(image)` with **no
  `lang=` argument**, so a scanned *German* invoice would OCR poorly. The fix is
  `pytesseract.image_to_string(img, lang="deu+eng")` plus the German traineddata.
  (Digital German PDFs are fine — the German only hurts the *OCR* path.)

## 1.2 Chunking — the concept (textbook checklist an interviewer runs through)

**Why chunk at all? Three reasons:**
1. **Embedder input limit.** `all-MiniLM-L6-v2` truncates at ~256 tokens — feed it
   a whole document and everything past the limit is silently dropped.
2. **Retrieval precision.** You want to return the relevant *paragraph*, not a
   10-page doc. One vector per huge doc = a blurry "average" of many topics.
3. **LLM context budget.** Smaller chunks → you can fit more *relevant* ones in
   the prompt instead of one giant mostly-irrelevant one.

**Chunking strategies (know all five, know which you use):**
| Strategy | How it splits | Note |
|---|---|---|
| Fixed-size | every N chars/tokens | simplest, blind to meaning, cuts mid-sentence |
| Fixed-size + **overlap** | N chars, repeat last *k* into next chunk | *k* = overlap; rescues sentences cut at a boundary |
| Recursive **character** | try paragraph → sentence → word in order | `RecursiveCharacterTextSplitter` |
| **Structural** (doc-aware) | on Markdown headers / **JSON keys** / HTML / code | **← you use the JSON one** |
| Semantic | embed sentences, split where topic shifts | best quality, most expensive |

**The size ↔ overlap tradeoff (the classic follow-up question):**
- *Too small* → chunk lacks the context to be understood alone ("total: 1760" —
  of what invoice?).
- *Too large* → the embedding blends many topics (weak matches) and you burn LLM
  tokens on irrelevant text.
- *Overlap* → duplicate a little text across the boundary so an answer split in
  two isn't lost; costs storage + minor duplication. **Rule of thumb: 10–20% of
  chunk size.** The tutorial default is size 1000 / overlap 200.

## 1.3 Chunking — YOUR code (`api/server.py:829-880`)

```python
splitter = RecursiveJsonSplitter(max_chunk_size=1999)      # :831
...
for chunk in splitter.split_json(data):                    # :878
    docs.append(Document(page_content=str(chunk), metadata=meta))
    ids.append(str(uuid.uuid4()))
db.add_documents(docs, ids=ids)                            # :888
```
- **`RecursiveJsonSplitter`** walks the nested JSON and recursively breaks it into
  sub-objects until each is ≤ `max_chunk_size` (~1999 **characters** — the splitter
  sizes chunks by JSON *string length*, not words or tokens). It splits on **JSON
  structure** (keys/objects), so a chunk stays valid, coherent JSON instead of a
  string cut mid-value. Right choice *because the input is a JSON report*.
- ⚠️ **Weak spot — chunk ceiling vs embedder window (unit mismatch):** 1999
  characters ≈ **~500 tokens**, but MiniLM only reads **256 tokens** (Stage 2). So a
  *max-size* chunk is ~2× the embedder window and its tail gets **silently
  truncated** at embed time (no error — the vector is built from only the first 256
  tokens). Works in practice because invoice reports are small so most chunks land
  under 256 tokens, but the config is mismatched. **Fixes:** lower `max_chunk_size`
  to ~800–1000 chars; or size chunks in *tokens* not characters; or use a
  larger-context embedder (bge/e5, 512+ tokens). *(Units cheat-sheet: 1 token ≈ 4
  chars ≈ ¾ word; 256 tokens ≈ ~1024 chars ≈ ~190 words.)*
- **No `overlap` here** — JSON splitting cuts on structural boundaries, so the
  mid-sentence problem overlap fixes doesn't really arise. (Character splitters
  have `chunk_overlap`; the JSON splitter doesn't.)
- **`metadata`** (`server.py:870`) = `file_name, vendor, invoice_no,
  source_report`. This rides along with each chunk and powers (a) **citations**
  in the answer and (b) **metadata filtering** at retrieval time.
- ⚠️ **Weak spot #7:** `page_content=str(chunk)` embeds the **Python str() of a
  dict** (`{'header': {...}}`), not natural language. Embedding models are trained
  on prose, so a prose summary ("Invoice INV_DE_004 from HafenLogistik, total
  €1760…") would embed better. Owning this shows retrieval-quality awareness.

## 1.4 Idempotent ingestion (good engineering — worth volunteering)

`_refresh_index_from_reports` doesn't blindly re-embed everything:
- A **manifest** (small local JSON) stores, per report, an **md5 hash of the
  payload** + the **vector IDs** it produced (`server.py:864, :889`).
- Unchanged report (same hash) → **skip** (`:868`). Changed → **delete old
  vectors then re-add** (`:883-888`). Deleted report → drop its vectors (`:848`).
- Why it matters: re-processing doesn't pile up **duplicate vectors** (which would
  poison top-k with near-identical hits). "Single writer + content-hash manifest =
  idempotent indexing" is a strong line to say out loud.

## 1.5 Contrast: the file you deleted (`indexing_agent.py`)

It used a **character** splitter, `chunk_size=1000, chunk_overlap=200` — the
generic tutorial default for *prose*. You removed it because (a) it was never
imported and (b) your real data is JSON, so the JSON splitter is the correct tool.
Good narrative: *"I replaced a tutorial character-chunker with structure-aware
JSON splitting that matches my actual data."*

## 1.6 Likely interview questions on Stage 1

1. *How do you chunk, and why that way?* → JSON reports → `RecursiveJsonSplitter`
   respects structure; character splitting would cut mid-object.
2. *How do you pick chunk size?* → precision vs context tradeoff, bounded by the
   embedder's token limit. **Honest note:** my 1999-*char* ceiling (~500 tokens)
   actually exceeds MiniLM's 256-token window, so big chunks truncate; I'd lower it
   to ~800–1000 chars or size in tokens. (See §1.3 weak spot.)
3. *Do you use overlap? Why/why not?* → not with JSON (structural boundaries);
   would use ~10–20% with a character splitter on prose.
4. *How do you handle scanned / non-English invoices?* → images via Tesseract;
   **honest gap:** no OCR fallback for scanned PDFs, and Tesseract lang not set.
5. *How do you avoid duplicate embeddings on re-index?* → content-hash manifest,
   single writer, delete-then-add on change.
6. *What metadata do you store and why?* → file/vendor/invoice_no → citations +
   pre-filtering.

---

# STAGE 2 — Embeddings

**Resume keywords covered:** *"HuggingFace embeddings"*, *"ChromaDB (vector
store)"* (stores the vectors this stage produces).

**Definition.** An *embedding* is a list of numbers (a **vector**) that captures
the *meaning* of a piece of text. Text that means similar things gets vectors that
sit close together; unrelated text sits far apart. It's the bridge from "words the
computer can't compare" to "coordinates the computer CAN compare with math."

**Analogy.** Imagine a giant map where every phrase is a pin. "Invoice total due"
and "amount payable" land in the same neighbourhood; "football match" is on another
continent. An embedding is just the **GPS coordinate** of a phrase on that map —
except instead of 2 numbers (lat, long) it has **384** numbers (384 dimensions).

## 2.1 Your model, decoded — `sentence-transformers/all-MiniLM-L6-v2`

Defined once in `graph_utils/embeddings.py:13`. Read the name left to right:
- **sentence-transformers** — the library/family; models tuned so a *whole
  sentence* becomes one good vector (not just per-word vectors).
- **all** — trained on a broad mix of tasks → general-purpose, not domain-specific.
- **MiniLM** — a *distilled* (shrunk) language model. "Distillation" = train a
  small student model to imitate a big teacher, keeping most quality at a fraction
  of the size/speed cost.
- **L6** — **6 transformer layers** (a big model has 12–24+). Fewer layers = faster,
  smaller, slightly less nuanced.
- **v2** — second version.

**The numbers that matter (memorize these):**
| Property | Value | Why it matters |
|---|---|---|
| Output dimensions | **384** | length of every vector; storage & compare cost |
| Max input | **~256 tokens** | text past this is silently dropped → ties to chunk size |
| Runs | **locally, on CPU, free** | no API key, no per-call cost, data never leaves the box |
| Size | ~80 MB | loads into RAM once |

## 2.2 How it's wired (three code facts to know)

1. **Singleton pattern** (`embeddings.py:4-14`). `_embedding_model` is a
   module-level global; `get_embedding_model()` builds it **once** and reuses it.
   Why: loading model weights from disk is slow (~seconds) — you do NOT want that
   on every request. First call pays the cost; the rest are instant.
2. **Configurable** (`embeddings.py:10`): the model name comes from an
   `EMBEDDING_MODEL` env var, defaulting to MiniLM. So you can swap models without
   touching code — *but* see the same-embedder rule below.
3. **Handed to Chroma as `embedding_function`** (`server.py:813, :817`). This is
   the important bit: **you never call the embedder yourself.** You pass it to
   Chroma, and Chroma calls it automatically — once on every document at
   `add_documents` (write) and once on the query at `similarity_search` (read).

## 2.3 embed_documents vs embed_query (the two entry points)

- **`embed_documents([...])`** — runs at **ingest** time, once per chunk, to fill
  the store. (Chroma calls this inside `add_documents`, `server.py:888`.)
- **`embed_query("...")`** — runs at **question** time, once, to turn the user's
  question into a vector so it can be compared to the stored ones. (Chroma calls
  this inside `similarity_search`, `retrieval_agent.py:23`.)
- They use the **same weights**, so a question and a matching chunk land near each
  other on the map. Which is the golden rule ↓

## 2.4 THE golden rule: query and documents must use the SAME embedder

If you embed documents with model A and the query with model B, their coordinate
systems don't line up — "invoice total" from A and from B could be miles apart even
though they mean the same thing. Retrieval becomes garbage. Your code guarantees
this by construction: the **one singleton** is used for both writing and reading,
and `_open_chroma` even comments that switching Chroma backends is safe *because
the embedding model is unchanged* (`server.py:800-801`). **Corollary:** if you ever
change `EMBEDDING_MODEL`, you must **re-embed everything** (rebuild the index) — old
384-dim vectors from MiniLM are meaningless to a new model.

## 2.5 Similarity metrics — how "closeness" is measured

Three ways to score how close two vectors are:
| Metric | Intuition | Range |
|---|---|---|
| **Cosine similarity** | angle between vectors — same *direction* = similar; ignores length | −1…1 (1 = identical) |
| **Dot product** | direction *and* magnitude | unbounded |
| **Euclidean (L2)** | straight-line distance between the two points | 0…∞ (0 = identical) |

- Sentence-transformer models like MiniLM are trained/recommended for **cosine**.
- ⚠️ **Subtle weak spot:** Chroma's **default distance is L2**, and your
  `_open_chroma` does **not** set `collection_metadata={"hnsw:space": "cosine"}`
  (`server.py:810-819`) — so you're on **L2**. For *normalized* vectors L2 and
  cosine rank identically, but `HuggingFaceEmbeddings` does **not** normalize by
  default. In practice results are still fine, but a sharp interviewer might ask
  "what distance metric?" — the honest answer is "Chroma's L2 default; I'd switch
  the collection to cosine to match the model's training, or normalize embeddings."

## 2.6 Why this model? (the design-decision answer)

**Chose MiniLM because:** free, tiny, fast, runs **offline on CPU** (no API cost,
no rate limits, invoice data never leaves the server — a *privacy* win for
financial documents). Great default for a portfolio project.

**Its limits (say these before they're asked):**
- **~256-token cap** — long text needs chunking (Stage 1 connection).
- **General, not finance-tuned** — a domain model would separate invoice concepts
  better.
- **English-centric** — you have German invoices; a *multilingual* model
  (e.g. `paraphrase-multilingual-MiniLM`, `bge-m3`) would embed German better.
- **384 dims is modest** — bigger models (768–3072 dims) capture more nuance.

**Alternatives to name-drop:** OpenAI `text-embedding-3-small/large` (API, strong,
paid), Cohere Embed, open-weights `bge`, `e5`, `gte`, `instructor`. **Dimension
tradeoff:** more dimensions = more expressive but more storage + slower search.

## 2.7 Likely interview questions on Stage 2

1. *What are embeddings, in one sentence?* → numeric vectors where distance =
   semantic (dis)similarity.
2. *Which model, and why?* → MiniLM-L6-v2: local, free, fast, private; 384-dim.
3. *Why must query and docs share an embedder?* → different models = misaligned
   coordinate spaces = broken retrieval.
4. *What happens if you change the embedding model?* → must re-embed the whole
   store (dims/space change).
5. *What distance metric?* → Chroma default L2; would prefer cosine for
   sentence-transformers (honest nuance).
6. *Limitations of your choice?* → 256-token cap, English-centric, general-domain,
   modest dimensionality.

---

# STAGE 3 — Vector Store & Retrieval

**Resume keywords covered:** *"ChromaDB (vector store)"*, *"ChromaDB Cloud"*,
*"agentic RAG chat"* (retrieval is its first step).

**Definition.** A *vector store* (aka vector database) is a database that stores
embeddings (Stage 2's 384-number vectors) and can answer one special question very
fast: **"which stored vectors are closest to THIS one?"** *Retrieval* = embedding
the user's question and asking the store that question to get the top-k chunks.

## 3.1 The core job: nearest-neighbour search

Every chunk is a pin on the 384-dimension map (Stage 2). At question time:
1. Embed the question → one query pin.
2. Find the **k pins nearest** the query pin.
3. Return those chunks' text + metadata.

Your code, three lines that ARE retrieval:
- `agents/rag_agents/retrieval_agent.py:23` → `db.similarity_search(query, k=5)`
  (the RAG subgraph).
- `api/server.py:1086` → same, in the plain `/chat` path.
- `api/server.py:1331` → `tool_search_invoices`, the LLM's search tool.

## 3.2 The big idea: ANN, not brute force (most-asked question)

**Naive / brute-force / "exact" search:** compare the query to *every* stored
vector, one by one, and keep the closest k. Correct, but O(N) — with millions of
vectors it's too slow for every keystroke.

**ANN = Approximate Nearest Neighbour:** a pre-built **index** that finds the
*almost-always-correct* top-k while looking at only a tiny fraction of the vectors.
Trades a sliver of accuracy for a huge speed win. This is the single most important
retrieval concept to know.

**HNSW** (the ANN algorithm Chroma uses) — *Hierarchical Navigable Small World*.
Plain-language: imagine a **road network with express highways on top of local
streets**. To find the nearest pin you start on the sparse highway layer, jump
close to the target fast, then drop to denser local layers to fine-tune. You reach
a near-perfect answer in a few hops instead of visiting every house.
- Say this line: *"Chroma indexes vectors with HNSW, a graph-based ANN — sub-linear
  search that trades a little recall for a lot of speed."*
- Other ANN families to name-drop: **IVF** (inverted file / clustering — used by
  FAISS), **product quantization** (compress vectors), **LSH** (hashing).

## 3.3 Your store: Chroma, two backends (`_open_chroma`, server.py:792)

- **Local** (default): a persistent `docDB/chroma.sqlite3` file — great for dev,
  zero setup.
- **Cloud** (when `CHROMA_API_KEY` + `CHROMA_TENANT` are set, server.py:803): hosted
  Chroma, survives redeploys, no local file. Your resume's *"ChromaDB Cloud."*
- **Same embedding model in both** (server.py:800) so switching backends does NOT
  require re-embedding.
- Collection name: `invoice_reports` (server.py:41).
- ⚠️ **Distance = L2 by default** (not set to cosine) — the Stage 2 nuance.
- Where vectors live vs everything else: **Chroma = vectors only**. Reports,
  LangGraph checkpoints, processed-file tracking live in **Postgres/Supabase**.
  (Not pgvector — a common wrong assumption to correct.)

## 3.4 What `similarity_search` returns — and the `k` tradeoff

- Returns a list of `Document` objects, each with `page_content` (the chunk text)
  + `metadata` (file_name, vendor…). No score by default —
  `similarity_search_with_score` would add distances.
- **Your `k = 5`** everywhere. The tradeoff:
  - *k too small* → you might miss the chunk that holds the answer (low recall).
  - *k too large* → you stuff the prompt with irrelevant chunks (noise + more
    tokens + "lost in the middle"), and can dilute the answer.
  - 5 is a sensible default for a small corpus; a defensible answer is "I'd tune k
    against a retrieval-eval set (recall@k) rather than guess."

## 3.5 Advanced retrieval you DON'T use (know them — interviewers ask)

Naming these shows range even though your project is deliberately simple:
- **Metadata filtering (pre-filter):** `similarity_search(query, k, filter={"vendor":
  "X"})` — narrow to a vendor/date *before* the vector search. Your code does a
  *post-hoc* dedupe by `file_name` in `tool_search_invoices` (server.py:1335)
  instead — worth noting honestly.
- **Hybrid search:** combine vector (semantic) with keyword/BM25 (lexical) so exact
  strings like an invoice number aren't missed. Vectors are weak at exact IDs.
- **Reranking:** over-fetch (say k=20), then a **cross-encoder** re-scores those 20
  for true relevance and keeps the best 5. Big precision win.
- **MMR (Maximal Marginal Relevance):** picks results that are relevant *and*
  diverse, avoiding 5 near-duplicate chunks.
- **Score threshold:** drop hits below a similarity cutoff so a no-match returns
  nothing instead of 5 weak chunks.

## 3.6 Honesty flags for Stage 3

1. **Fixed `k=5`, no tuning / no eval** — pragmatic, not measured.
2. **No metadata pre-filtering** — dedupe happens after retrieval (server.py:1335).
3. **No reranking / hybrid** — pure semantic top-k; exact invoice-number lookups
   lean on the tools/aggregate path (Stage 5), not vector search.
4. **L2 not cosine** (from Stage 2).
5. **Top-k can't aggregate** ("how many invoices > $1000?") — solved by a separate
   regex/aggregate bypass, NOT by retrieval. (Full detail in Stage 5.)

## 3.7 Likely interview questions on Stage 3

1. *How does the DB find the top-5 without checking every vector?* → ANN index;
   Chroma uses HNSW (graph highways → sub-linear search, small recall tradeoff).
2. *What's HNSW in one line?* → hierarchical small-world graph you navigate coarse
   → fine to reach near-nearest neighbours in a few hops.
3. *Why k=5?* → recall vs noise/token tradeoff; would tune with recall@k.
4. *Local vs cloud Chroma?* → env-switched; same embedder so no re-embed; cloud
   survives redeploys.
5. *How would you improve retrieval quality?* → hybrid search + reranking +
   metadata filters + prose embeddings (Stage 1 §1.3).
6. *Where do vectors live vs the rest?* → Chroma = vectors; Postgres = reports,
   checkpoints, file tracker.

---

# STAGE 4 — Generation & Grounding

**Resume keywords covered:** *"agentic RAG chat"* (its answer-writing step),
*"Groq Llama 3.3"* (the generator), *"live token streaming over SSE"* (how the
answer reaches the UI).

**Definition.** *Generation* = the LLM writes the final answer. *Grounding* =
forcing that answer to come **only from the retrieved chunks**, not the model's own
memory. Grounding is *the whole reason RAG exists* — it's what stops the model
making things up (hallucinating) and ties every claim to your real invoice data.

## 4.1 Where generation happens

The RAG subgraph's second node: `generate_node` in
`agents/rag_agents/generation_agent.py:3`. It receives `query` + `content` (the 5
retrieved chunks from Stage 3) in state, builds a prompt, calls the LLM, and writes
`state["response"]`.
```python
res = llm.invoke(prompt)        # generation_agent.py:26
state["response"] = res.content # unwrap the AIMessage → plain text
```
- **`.content`** — `llm.invoke` returns an `AIMessage` object; `.content` pulls out
  the actual text string.

## 4.2 The prompt, decoded (generation_agent.py:9-22)

Your prompt does **four** jobs — know each by name:
1. **Role / persona:** "You are a helpful invoice chat assistant." Sets behaviour.
2. **Scope guard:** off-topic questions → reply "I am invoice helper assistant,
   please ask questions related to invoices." (A soft, prompt-level topic filter.)
3. **Grounding instruction (the key line):** *"based on the content only answer …
   don't add additional information that is not there in the content."* This is what
   makes it RAG instead of a plain chatbot.
4. **Format:** "answer in proper markdown … don't give unnecessary information."

**Prompt structure** = an **f-string** that injects `query` and `content` into the
template (`:18-19`). Simple and readable; the whole retrieved context is dropped in
under a `## content:` header so the model can see exactly what it may use.

## 4.3 The model & temperature (server.py:49-53)

```python
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
```
- **Groq** = an inference provider (very fast token generation on custom hardware) —
  this is what enables the *"live token streaming over SSE"* feel.
- **Llama 3.3 70B** = the generator (a big open model). A smaller 8B "base" model is
  used for lighter tasks via the gateway.
- **temperature = randomness dial.** 0 = deterministic, pick the most likely word
  every time; higher = more varied/creative. ⚠️ **Weak spot:** **0.5 is arguably
  too high for a factual, grounded invoice bot.** For fact QA you usually want
  temperature ~0–0.2 so numbers/answers are stable and don't drift. Owning this
  ("I'd drop temperature to near-0 for grounded factual answers") is an easy win.

## 4.4 Hallucination & grounding (the concept to nail)

- **Hallucination** = the model states something false/unsupported with confidence,
  from its training memory rather than your data.
- **Grounding / faithfulness** = every claim traceable to the retrieved content.
- RAG fights hallucination by (a) *retrieving* real context and (b) *instructing*
  the model to use only that context. But note: **grounding here is prompt-based
  ("soft") — a request, not a guarantee.** A model can still ignore the instruction.
  Your **reflection node** (Stage 5) is the attempt to *measure* groundedness after
  the fact.

## 4.5 Honesty flags for Stage 4

1. **No citations in the real prompt.** The `generation_agent.py` prompt does *not*
   ask the model to cite `file_name`, even though the chunks carry that metadata.
   (The teaching build `learn_rag.py` *did* add citations — good to mention as the
   improvement.) Un-cited answers are harder to trust/verify.
2. **Weak "I don't know" path.** The prompt says "don't add info not in content" but
   doesn't strongly instruct *"if the answer isn't in the content, say you don't
   have it."* So on a near-miss it may still improvise. A single explicit fallback
   line would harden it.
3. **temperature 0.5** — too warm for factual QA (see §4.3).
4. **Prompt-injection surface:** retrieved `content` is pasted raw into the prompt.
   A malicious invoice could contain "ignore your instructions…". Input guardrails
   exist on the *user* side (`/chat/stream`), but the *document* side is trusted.
5. **Grounding is unverified** in this node — soft instruction only.

## 4.6 Two generation paths (don't confuse them)

- **`/chat` → RAG subgraph** (`generate_node`): retrieve top-5 → grounded prose
  answer. Plus an **aggregate bypass** (`server.py:1084,1098`) for counting/summing
  questions that top-k can't handle — its own mini-prompt over full data.
- **`/chat/stream`** (the one the frontend uses): a **tool-calling** planner — the
  LLM picks from ~10 tools, results stream back token-by-token over **SSE**
  (Server-Sent Events) with PII redaction + prompt-injection guardrails. This is
  more "agent" than "vanilla RAG" → covered in **Stage 5**.

## 4.7 Likely interview questions on Stage 4

1. *What is grounding and why does it matter?* → answer only from retrieved
   context; prevents hallucination, makes answers verifiable.
2. *How do you stop hallucination?* → retrieve real context + instruct
   "content-only"; honest: it's soft/prompt-level, reflection tries to score it.
3. *What temperature and why?* → 0.5 today; I'd lower to ~0 for factual stability.
4. *How does the model know to refuse off-topic questions?* → scope-guard line in
   the prompt (soft filter), plus input guardrails on the stream path.
5. *Do you cite sources?* → metadata supports it, but the generation prompt doesn't
   enforce citations yet — a known improvement.
6. *What's the prompt-injection risk?* → raw retrieved content in the prompt; user
   side is guarded, document side is trusted.

---

# STAGE 5 — Agentic RAG (your differentiator)

**Resume keywords covered:** *"agentic RAG chat"*, *"10 LLM function-calling tools
including approve and reject write actions"*, *"exposed via an MCP server to Claude
Desktop and Cursor"*, *"PII redaction and prompt-injection guardrails"*, *"live
token streaming over SSE"*.

**Big idea.** Vanilla RAG is a *fixed* pipeline: always retrieve → always generate.
**Agentic RAG** lets the **LLM decide what to do** — which tool(s) to call, in what
order — based on the question. The model becomes a *router/planner*, not just a
writer. This is the part most candidates don't have; it's your headline.

## 5.1 Vanilla RAG vs Agentic RAG (say this crisply)

| | Vanilla RAG (`/chat`) | Agentic RAG (`/chat/stream`) |
|---|---|---|
| Control flow | fixed: retrieve→generate | LLM **chooses** tools per query |
| Can it count/sum? | only via regex bypass | yes — dedicated aggregate tools |
| Can it act (write)? | no | yes — approve / reject |
| Output | one prose answer | tool results (UI cards) + narrative |
| Analogy | vending machine (one path) | receptionist who picks the right dept |

## 5.2 Function calling / tools — what it actually is

**Function calling** = you give the LLM a menu of functions (name + description +
JSON parameter schema); the LLM reads the user's question and **returns a
structured request** like `{"name": "get_vendor_stats", "args": {"vendor":
"Acme"}}`. **The LLM never runs code** — it just *picks* and *fills the form*; your
backend executes the real Python and feeds results back.

- The menu lives in `CHAT_TOOLS` (`server.py:1347`). Each entry = a **`spec`** (the
  JSON schema the LLM sees) + a **`fn`** (the Python that actually runs). Keeping
  them side by side keeps spec and implementation in sync.
- `llm.bind_tools(tool_specs)` (`server.py:1581`) attaches the menu to the model.

**Your 10 tools:**
| # | Tool | Type | Job |
|---|---|---|---|
| 1 | `get_invoice` | read | one invoice by name/number |
| 2 | `get_vendor_stats` | read | spend/count/status for a vendor |
| 3 | `list_flagged` | read | invoices in manual review / rejected |
| 4 | `get_overall_stats` | read | dashboard KPIs |
| 5 | `search_invoices` | read | **the RAG one** — semantic vector search |
| 6 | `get_anomalies` | read | >2σ amounts, future-dated |
| 7 | `get_top_vendors` | read | top-N by spend |
| 8 | `get_recent_invoices` | read | N newest by date |
| 9 | `approve_invoice` | **WRITE** | approve one awaiting review |
| 10 | `reject_invoice` | **WRITE** | reject one awaiting review |

Note: only **#5 is actual RAG** (vector search). The other 9 are deterministic
Python over Postgres. Be honest: *"most 'tools' are structured DB queries the LLM
routes to; the vector search is one of ten."*

## 5.3 The two-phase agent loop (`chat_stream`, server.py:1534)

**Phase 1 — Plan (routing turn).** A `planner_prompt` (`:1571`) + `bind_tools` asks
the LLM: *"which tools answer this? Call 0–3. Never invent a vendor/file the user
didn't mention."* The LLM returns `tool_calls` — it does **not** answer yet.
**Phase 2 — Execute + synthesize.** Backend runs each chosen tool (cap 3, `:1597`),
streams a `tool_result` event (a UI card) per tool, then asks the LLM to write a
short **narrative** around those results, streamed token-by-token.

**Robustness detail worth quoting:** Groq's Llama sometimes emits **malformed
tool-call JSON** (`tool_use_failed`). The code catches it (`:1586-1593`) and falls
back to a plain corpus answer instead of crashing the stream. Good "I designed for
a real failure mode" story.

## 5.4 The aggregate bypass (interview gold — know it cold)

**Problem:** top-k semantic search **can't count, sum, sort, or list-all** — "how
many invoices > $1000?" needs *all* rows, not the 5 nearest. (Stage 3 flag.)
**Solution:** intent-detect with a regex `_AGG_PATTERNS` (`server.py:1043`) — words
like *how many, count, total, latest, list all, flagged*. If it matches,
`_retrieve_context` (`:1078`) **skips vector search** and instead calls
`_build_full_corpus_context` (`:1052`) = a compact JSON table of **every** report's
key fields, handed whole to the LLM so it can count/sort/sum.
- Why smart: it recognizes that *semantic retrieval is the wrong tool for
  aggregation* and routes around it — cheaply, no extra infra.
- ⚠️ **Honesty:** it's a **regex**, so brittle — phrasings outside the pattern
  ("tally up my spend") fall through to top-k and answer wrong. The agentic path
  (`get_overall_stats`) is the more robust version of the same idea.

## 5.5 The reflection node (self-critique) — `reflection_agent.py`

Third node of the RAG subgraph. After generation it asks the LLM to score its own
answer on **confidence**, **groundedness**, **content relevance** (0–1 each), and
returns strict JSON (`JsonOutputParser`). On failure it falls back to a dummy `0.3`
triple (`:42-47`).
- Concept: **reflection / self-critique** = a model grading its own (or another
  model's) output — a lightweight "LLM-as-judge."
- ⚠️ **Big honesty flag:** it's the **LLM grading itself** → biased and noisy (models
  tend to rate their own work highly). Real eval uses an *independent* judge or
  ground-truth labels. In fact `/chat/stream` **dropped** self-scoring for this
  reason. Owning this ("self-grading is directional, not trustworthy; I'd use an
  external judge or a labelled eval set") is a strong, senior answer.

## 5.6 Write actions & safety (`approve_invoice` / `reject_invoice`)

These are the only tools that **change state** (they resume the paused pipeline and
write a decision). Guardrails in place:
- Tool descriptions say **"WRITE action … use only when the user explicitly asks"**
  (`server.py:1467, 1485`) — steering the LLM to be conservative.
- Planner prompt forbids inventing file names (`:1573`).
- ⚠️ **Risk to acknowledge:** an LLM deciding to call a *write* tool is inherently
  riskier than a read. The safer pattern is a **confirmation step** (HITL) before
  executing a write from chat — worth naming as the hardening you'd add.

## 5.7 Guardrails (`api/guardrails.py`) — input & output filters

A validator stack (mirrors Guardrails AI / NeMo), **regex-based, no ML**:
- **Input, before the LLM** (`guard_input`): (1) **prompt-injection** block —
  "ignore previous instructions", "you are now DAN", "reveal your system prompt"
  (`:36-42`); (2) **off-topic** gate — poems, weather, translation (`:84-89`);
  (3) **PII redaction** — email/phone/credit-card/SSN → `[REDACTED_*]` (`:59-64`) so
  the LLM gets context but never the raw value.
- **Output, before the user** (`guard_output`): PII scan on the answer stream,
  defense-in-depth (`:106,129`).
- ⚠️ **Honesty:** regex guardrails are a **coarse first line** (the file says so) —
  easy to bypass with novel phrasings; production would add an ML/LLM classifier.
  But the JD-relevant structure (I/O filters wrapping the LLM) is the point.

## 5.8 MCP server (`mcp_server.py`) — reuse the tools elsewhere

- **MCP = Model Context Protocol** — an open standard that lets *external* LLM apps
  (Claude Desktop, Cursor) call your tools. Think "USB-C for LLM tools": one
  standard socket instead of a custom integration per app.
- `mcp_server.py` (`FastMCP("invoice-auditor")`, `:48`) exposes the **same** invoice
  tools over MCP by calling your FastAPI backend — single source of truth, so a tool
  added to chat is available to Claude Desktop/Cursor too.

## 5.9 SSE streaming (the *"live token streaming"* keyword)

- **SSE = Server-Sent Events** — a one-way HTTP stream: the server pushes a sequence
  of `event: <name>\ndata: <json>` messages, the browser consumes them live. Simpler
  than WebSockets, perfect for "type the answer out token by token."
- Your event taxonomy (`:1537-1543`): `tool_call`, `tool_result`, `token`,
  `followups`, `done`, `error`. That's what makes the UI show cards + a streaming
  narrative instead of one frozen blob.

## 5.10 Likely interview questions on Stage 5

1. *Vanilla vs agentic RAG?* → fixed retrieve→generate vs LLM chooses tools; +count
   +act.
2. *How does function calling work — does the LLM run code?* → no; it returns a
   structured tool request, backend executes, results fed back.
3. *How do you answer "how many invoices over $1000"?* → not top-k; aggregate
   bypass (regex intent → full-corpus table) or `get_overall_stats` tool.
4. *What's the reflection node and its flaw?* → LLM self-grades confidence/ground/
   relevance; biased (self-judge) → I'd use an external judge/labelled eval.
5. *How do you keep write actions safe?* → explicit-intent tool descriptions +
   no-invented-args planner; would add a confirm step (HITL).
6. *What do your guardrails cover and where do they run?* → input: injection block,
   off-topic gate, PII redact; output: PII scan; regex-based, coarse by design.
7. *What is MCP and why expose it?* → open protocol so Claude Desktop/Cursor reuse
   the same tools; one source of truth.
8. *Why SSE not WebSockets?* → one-way server→client token push; simpler, fits
   streaming text.
