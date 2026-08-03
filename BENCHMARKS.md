# Benchmarks

Every number here comes from an executed run. Raw per-call records are committed
under `benchmarks/` (JSONL + CSV + environment capture) so any figure quoted
below can be traced back to individual calls.

Reproduce with:

```
.venv/bin/python scripts/benchmark.py --parse-only --label baseline-parse
.venv/bin/python scripts/benchmark.py --full --label baseline-full
```

---

## Baseline (v1.0-agentic)

### Status: PARTIAL — parse stage measured, LLM stages NOT yet measured

The document-parsing half of the pipeline is measured and recorded below. The
LLM half is **not measured**, because running it requires credentials that are
not present in this environment (`GROQ_API_KEY`, `SUPABASE_DB_URL`). No LLM
timing, token, or round-trip figure is stated anywhere in this document until
that run happens. See "Not yet measured" below.

### Environment

| | |
|---|---|
| Date | 2026-08-03 11:22 UTC |
| Git SHA | `caa0c44` |
| Machine | Apple M4, 10 cores |
| OS | Darwin 25.5.0 (arm64) |
| Python | 3.11.14 |
| Tesseract | 5.5.3 |
| Corpus | 10 fixtures in `inbox/` — 5 PDF, 4 PNG scans, 1 DOCX |

Total 287 KB. All 10 parsed successfully (no error strings returned).

### Parse stage — `read_invoice()`, by branch

| Branch | n | mean | min | max |
|---|---:|---:|---:|---:|
| pdf (pdfplumber) | 5 | 0.0101 s | 0.0061 s | 0.0138 s |
| png (Tesseract OCR) | 4 | 0.1219 s | 0.0961 s | 0.1388 s |
| docx (python-docx) | 1 | 0.0042 s | 0.0042 s | 0.0042 s |

Total parse wall clock across all 10 fixtures: **0.85 s**.

#### Correction: the first OCR figure was cold-start inflation

An earlier run of this same harness, with only one PNG in the corpus, recorded
**0.4346 s** for OCR and would have supported a claim that OCR costs ~42× a PDF
extract. That number was wrong — it was the first Tesseract invocation in a
fresh process, paying subprocess spawn and cold page cache.

Re-running the *same file* three times in one process:

```
call 1: 0.1427s
call 2: 0.1347s
call 3: 0.1362s
```

Steady state is ~0.135 s. The corrected ratio is **OCR ≈ 12× a PDF extract**,
not 42×. Recording it here rather than quietly replacing the number, because
the single-sample version is exactly the kind of figure that does not survive
being questioned.

**Reading this honestly:**

- OCR is the most expensive parse branch by an order of magnitude, and DOCX is
  the cheapest — but all three are cheap in absolute terms.
- Parse totals **0.85 s for the entire 10-fixture corpus**. If the LLM stages
  cost seconds each (4 sequential Groq calls per invoice), parse will be a low
  single-digit percentage of end-to-end time, and an OCR cache will be a small
  absolute win no matter how good the hit rate is. That is not the headline an
  OCR-cache bullet wants, and it should not be dressed up as one. Whether the
  cache is worth claiming at all can only be settled once the LLM half is
  measured.

### Reader coverage

All four `read_invoice()` branches now execute against a real fixture:

| Branch | Fixture | Result |
|---|---|---|
| pdf | 5 PDFs | ok |
| png | `INV_EN_005_scan.png`, `INV_FR_008_scan.png`, `INV_ES_009_scan.png`, `INV_EN_010_scan.png` | ok |
| docx | `INV_DE_007.docx` | ok |

`graph_utils/read_docx.py` had never been executed before this run. It works:
both the paragraph walk and the table-cell join produce correct output, with
`INV-2007`, `1255.00`, `ART-101`, `Containertransport` and the table header all
recovered. The DOCX ingestion claim is true at the reader level. It has not yet
been exercised through the full pipeline (that needs credentials).

OCR probe checks on the three new scans recovered invoice number, total, and
document-type keyword 3/3 on each.

### Not yet measured (blocked on credentials)

Instrumentation is in place at all 9 LLM call sites and records
compute/backoff/tokens/round-trips, but no run has produced data for:

- per-stage LLM timings (extractor, translate.text, translate.confidence,
  reporting.human_report)
- compute vs. rate-limit-backoff split
- round-trips and tokens per invoice
- end-to-end per-invoice latency

`--full` requires `GROQ_API_KEY` and `SUPABASE_DB_URL`. `graph.py` constructs a
`PostgresSaver` at module import, so the graph cannot even be imported without
the latter.

---

## Method notes

**Compute vs. backoff.** `LLM_Gateway.invoke` sleeps inside its retry loop on
HTTP 429. Wall clock measured from outside that call silently folds provider
throttling into what looks like compute cost. Each LLM record therefore carries
`wall_s`, `backoff_s`, and `compute_s = wall_s − backoff_s`. Only `compute_s` is
a property of this code; `backoff_s` is a property of the Groq account's quota
tier and will differ on another account.

**Percentiles.** With 10 fixtures, p95 is effectively the max of a 10-element
sample. It is reported by the harness for completeness but is noise, not a
percentile. Any p95 in this document should be read as "worst observed",
nothing more.

**Cold start.** The first call into any parser in a fresh process is inflated
(subprocess spawn for Tesseract, import and page-cache costs elsewhere). See
the correction above. Timings quoted as steady-state come from repeated calls
within one process; first-call numbers are labelled as such.

**Token accounting.** The extractor uses
`with_structured_output(..., include_raw=True)` so token usage remains
reachable on the raw `AIMessage`; a bare Pydantic result carries none. The RAG
reflection stage is timed at the chain level only — its `JsonOutputParser`
consumes the `AIMessage` before usage metadata can be read, so that one stage
reports wall time without tokens.
