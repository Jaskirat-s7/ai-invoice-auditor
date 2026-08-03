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
| Date | 2026-08-03 11:14 UTC |
| Git SHA | `f75db51` (pre-instrumentation tree; instrumentation added in this commit) |
| Machine | Apple M4, 10 cores |
| OS | Darwin 25.5.0 (arm64) |
| Python | 3.11.14 |
| Tesseract | 5.5.3 |
| Corpus | 6 fixtures in `inbox/` — 5 PDF, 1 PNG scan |

Corpus detail: `INV_DE_004.pdf`, `INV_EN_001.pdf`, `INV_EN_002.pdf`,
`INV_EN_005_scan.png`, `INV_EN_006_malformed.pdf`, `INV_ES_003.pdf`.
Total 204 KB. All 6 parsed successfully (no error strings returned).

### Parse stage — `read_invoice()`, by branch

| Branch | n | mean | min | max |
|---|---:|---:|---:|---:|
| pdf (pdfplumber) | 5 | 0.0104 s | 0.0074 s | 0.0131 s |
| png (Tesseract OCR) | 1 | 0.4346 s | 0.4346 s | 0.4346 s |
| docx (python-docx) | 0 | — | — | — |

Total parse wall clock across all 6 fixtures: **0.80 s**.

**Reading this honestly:**

- OCR costs **~42× a PDF text extraction** (0.435 s vs 0.010 s mean). That ratio
  is the entire case for caching OCR specifically. It is a single sample, so
  treat 0.435 s as one observation, not a distribution.
- In absolute terms parse is **cheap** — 0.80 s for the whole corpus. If the LLM
  stages turn out to cost seconds each (4 sequential Groq calls per invoice),
  parse will be a low single-digit percentage of end-to-end time, and an OCR
  cache will be a small absolute win however good the hit rate is. That is not
  the headline an OCR-cache bullet wants, and it should not be dressed up as one.
  The honest framing will only be settleable once the LLM half is measured.
- The `docx` branch has **zero coverage** — no `.docx` fixture exists in the
  repo, so `graph_utils/read_docx.py` has never been executed. It is untested,
  not merely unmeasured.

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

**Percentiles.** With 6 fixtures, p95 is the max of a 6-element sample. It is
reported by the harness for completeness but is noise, not a percentile. Any
p95 in this document should be read as "worst observed", nothing more.

**Token accounting.** The extractor uses
`with_structured_output(..., include_raw=True)` so token usage remains
reachable on the raw `AIMessage`; a bare Pydantic result carries none. The RAG
reflection stage is timed at the chain level only — its `JsonOutputParser`
consumes the `AIMessage` before usage metadata can be read, so that one stage
reports wall time without tokens.
