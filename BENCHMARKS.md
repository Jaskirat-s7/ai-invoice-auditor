# Benchmarks

Every number here comes from an executed run. Raw per-call records are committed
under `benchmarks/` (JSONL + CSV + environment capture) so any figure quoted
below can be traced back to individual calls.

---

## Summary — the five headline results

Corpus: 10 fixtures (5 PDF, 4 PNG scans, 1 DOCX), 287 KB. Apple M4 10-core,
macOS 25.5.0, Python 3.11.14, Tesseract 5.5.3, Groq `llama-3.3-70b-versatile`
free tier. 2026-08-03.

| # | Claim | Measured | Verdict |
|---|---|---|---|
| 1 | Round-trip reduction | 4 → 3 Groq calls per invoice | Holds |
| 2 | Cache on re-run | 44.85 s → 0.69 s, 29 → 0 LLM calls | Holds, **re-run only** |
| 3 | Token spend on re-run | 20,375 → 0 tokens (−100%) | Holds, **re-run only** |
| 4 | Concurrency 1 → 4 workers | **No speedup.** 4 workers failed 47% of calls | **Does not hold** |
| 5 | 202-accept vs synchronous | ~0.1 ms p50 vs 1.81 s median | Holds |

**Read #4 before quoting #2 or #3.** The three results are not independent: the
cache wins big precisely because the workload is quota-bound, which is the same
reason concurrency fails.

**With ~10 fixtures, p95 is the max of a 10-element sample.** It is reported for
completeness and is noise, not a percentile. Treat every p95 here as "worst
observed."

Reproduce with:

```
.venv/bin/python scripts/benchmark.py --parse-only  --label baseline-parse
.venv/bin/python scripts/benchmark.py --agents-only --label section3-agents
.venv/bin/python scripts/benchmark.py --full        --label baseline-full
```

`--parse-only` needs nothing. `--agents-only` needs `GROQ_API_KEY`. `--full`
additionally needs `SUPABASE_DB_URL`.

---

## Baseline (v1.0-agentic)

### Status: parse stage measured here; LLM stages measured in the Section 3 run below

Note this baseline section records the *parse* half only. The LLM measurements
live under "Section 3" because by the time credentials were available the
round-trip reduction had already landed. A true pre-Section-3 LLM baseline (4
calls per invoice) was never captured, so the 4→3 reduction is verified by call
count in the raw records, not by a before/after timing comparison.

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

---

## Section 3 — round-trip reduction (measured)

Run mode: `--agents-only`. Drives the same agent functions in the same order as
the graph, but bypasses `graph.py` (which builds a `PostgresSaver` at import)
and `reporting.reporting()` (which upserts to Supabase). Covers every LLM stage
in the per-invoice pipeline; does **not** cover checkpointing, the HITL
interrupt, the saver, or vector indexing — none of which make LLM calls.

Date 2026-08-03, git `155d227`+fix, Apple M4 10-core, 10 fixtures, Groq
`llama-3.3-70b-versatile`.

### Round-trips per invoice: 4 → 3

| | before | after |
|---|---:|---:|
| Groq calls per invoice | 4 | 3 |
| of which translation | 2 | 1 |

Confirmed in the raw records: 9 of 10 invoices show exactly 3 round-trips.
`INV_ES_009_scan` shows 2 because it is a single-total receipt with no line
items, so translation is skipped entirely — that path was already 3 and is now 2.

### Per-stage timings

| Stage | n | mean | median | max | tokens |
|---|---:|---:|---:|---:|---:|
| extractor | 10 | 1.76 s | 0.71 s | 4.74 s | 9,613 |
| translate.text | 9 | 1.41 s | 0.53 s | 3.70 s | 6,448 |
| reporting.human_report | 10 | 1.27 s | 0.64 s | 3.55 s | 4,300 |

End-to-end per invoice: **mean 4.38 s**, median 1.81 s. Total corpus 44.9 s.
Mean and median differ by 2.4× — the distribution is skewed by a few slow
calls, so the mean is not a typical invoice. Median is the more honest figure.

### Backoff: zero observed

`backoff_s` is **0.000 across all 29 LLM calls**. No rate limiting occurred at
this volume (10 invoices, sequential, free tier). The compute/backoff split
instrumentation is correct — verified arithmetically — but on this workload it
had nothing to separate.

This matters for the Section 5 claim. The premise "the pipeline is
provider-quota-bound, so naive concurrency multiplies 429s" is **not yet
demonstrated**. It is plausible under concurrency, but at sequential volume the
quota was never hit. A token-bucket bullet claiming it "made concurrency
viable" needs a measured 429 rate to stand on. That measurement does not exist
yet.

---

## Translation was silently broken — before *and* after the first fix attempt

The most important finding of this run, and it is a correctness bug, not a
performance one.

**Before (2-call, free-text JSON + regex).** The old translator asked for JSON
in prose and recovered it with `re.search(r"\[.*\]|\{.*\}", res, re.S)`. That
is flaky: it parsed a 1-item list 3/3 times but failed on a 2-item list, where
the greedy span picked up malformed text. On failure it silently returned the
**source rows untranslated**.

**After the first fix attempt (1-call structured output on `llama-3.1-8b-instant`).**
Worse — **9/9 calls failed**, every one with:

```
tool call validation failed: parameters for tool TranslationResult
did not match schema: errors: [`/translation`: expected array, but got string]
```

The 8b model returns the array as a JSON *string*. Every invoice fell through
to the untranslated fallback.

**The compounding bug.** The fallback set `translation_confidence = 1.0`, and
1.0 is the sentinel for "source was already English". So a German invoice that
was never translated scored as a perfectly confident English one, passed the
`auto_approve_confidence_threshold` check in `reporting_agent`, and could be
**auto-approved untranslated**. The failure was invisible in the output.

**Fix.** Route translation through `llama-3.3-70b-versatile`, which handles the
nested-array schema correctly, and set the fallback confidence to **0.0** so a
failed translation routes to manual review instead of auto-approval.

**Verified after fix** — 9/9 translations succeed, 6,448 tokens recorded:

| Fixture | Source → English | Confidence |
|---|---|---|
| `INV_ES_003.pdf` | "Cardboard boxes", "Adhesive labels" | 0.9 |
| `INV_DE_004.pdf` | "Transport boxes", "Safety vests" | 0.8 |
| `INV_DE_007.docx` | "Container transport Hamburg-Bremen", "Customs clearance", "Storage 14 days" | 0.8 |

Quantities, unit prices and totals unchanged in every row.

**How to state this on a resume.** Not "optimised translation" — the honest
version is that consolidating two calls into one schema-validated call *exposed
a silent failure that free-text JSON parsing had been hiding*, including an
auto-approval path for untranslated invoices. That is a better story than the
round-trip count, and it is defensible because the failure mode is reproducible.

---

## Section 4 — Redis cache-aside (measured)

Redis 8 local, `maxmemory-policy allkeys-lru`. Cold run after `FLUSHDB`, warm
run immediately after over the identical corpus. 10 fixtures, Apple M4.

### Re-run scenario: cold vs warm

| | cold | warm | change |
|---|---:|---:|---|
| Total wall clock | 44.85 s | **0.69 s** | 65× faster |
| LLM calls | 29 | **0** | −100% |
| Tokens | 20,375 | **0** | −100% |
| OCR mean (png) | 0.1617 s | 0.0002 s | 808× faster |
| pdf parse mean | 0.0207 s | 0.0042 s | 4.9× faster |
| docx parse mean | 0.0176 s | 0.0002 s | 88× faster |

Cache entries written: 39 (10 OCR + 29 LLM). Warm hit rate: **100%**.

Output equivalence verified: parse output character counts identical on 10/10
fixtures, and extracted vendor/total/confidence identical across both runs.

### What this measurement is, and is not

**It is a re-run benchmark.** Same 10 files, twice, back to back. The 100% hit
rate is a property of that setup, not a prediction. In production the hit rate
equals the rate at which identical bytes and identical prompts recur —
reprocessing after a code change, retrying a failed batch, duplicate email
attachments, demo replays. For a stream of genuinely new invoices the hit rate
is approximately **zero** and this layer buys nothing.

The honest claim is *"eliminates redundant recomputation on re-processing"*,
not *"65× faster pipeline"*. Quoting 65× without the re-run qualifier would be
straightforwardly misleading, and the first interviewer to ask "what's your
production hit rate?" would expose it.

**The 65× is dominated by LLM caching, not OCR.** Of the 44.16 s saved, ~43.9 s
is skipped Groq calls and ~0.55 s is skipped parsing. This inverts the original
plan's premise — see below.

### Degradation with Redis down

Stopped Redis mid-session and re-ran `read_invoice`:

```
cache.health(): {'enabled': True, 'connected': False}
read_invoice png  with Redis DOWN: 0.149s, 213 chars, error=False
read_invoice docx with Redis DOWN: 0.005s, 458 chars
stats: {'hits': 0, 'misses': 2, 'errors': 1, 'sets': 0, 'hit_rate': 0.0}
```

Correct content returned, timing back to uncached baseline, no exception. A
connection failure sets a 30 s retry-backoff so subsequent lookups do not each
pay a connect timeout — without that, a Redis outage would turn into a latency
*regression*, which is the opposite of the point.

`CACHE_ENABLED=0` bypasses the layer entirely (verified: `enabled: False`,
client never constructed), which is how the cold numbers above were isolated.

---

## Section 5 — concurrency and the token bucket (measured; result is negative)

Cache disabled for all three runs so this measures the pipeline, not the cache.
10 fixtures, Apple M4, Groq free tier (`on_demand`).

| Run | Wall clock | LLM calls | Failed | 429s | Limiter wait | Tokens spent |
|---|---:|---:|---:|---:|---:|---:|
| 1 worker, no limiter | 43.78 s | 29 | 0 | 0 | 0.0 s | 20,348 |
| 4 workers, no limiter | **17.64 s** | 15 | 7 | 7 | 0.0 s | 5,052 |
| 4 workers, 12k TPM bucket | 73.67 s | 26 | 4 | 4 | 7.0 s | 15,356 |

### The 17.64 s is not a speedup. It is dropped work.

4 workers without a limiter looks 2.5× faster than sequential. It is not — it
**failed 7 of 15 LLM calls** and spent 5,052 tokens against sequential's
20,348. It finished early because it did roughly a quarter of the work and
threw 429s for the rest. Reporting that 2.5× as a throughput number would be
the single most misleading figure in this whole document.

Only the **1-worker run completed all 10 invoices successfully.**

### The limiter reduced 429s but made wall clock worse

7 → 4 rate-limit failures, and it still did not eliminate them. Wall clock went
to 73.67 s — worse than sequential.

### Why: the workload is quota-bound, and sequential already saturates the quota

The observed limit is **tokens per minute, not requests**:

```
Rate limit reached for model `llama-3.3-70b-versatile` ... service tier
`on_demand` on tokens per minute (TPM): Limit 12000, Used 11322, Requested 1026
```

The corpus costs **20,348 tokens**. The budget is **12,000 tokens per minute**.
So processing all 10 invoices *cannot* take less than ~102 s of quota time
regardless of worker count. Sequential processing paces itself naturally under
that ceiling and never trips it. Adding workers cannot create quota; it only
changes whether you discover the ceiling as a wait or as a 429.

### What this means for the resume bullet

The claim "a shared token bucket made concurrency viable" is **not supported by
this measurement** and should not be used. What is supported:

> Instrumented the pipeline and found it token-quota-bound rather than
> latency-bound: at 12k TPM a 20k-token corpus cannot go faster than ~102 s
> regardless of worker count. Naive 4-way concurrency appeared 2.5× faster but
> was silently failing 47% of LLM calls with 429s. Concurrency was the wrong
> lever; caching deterministic calls was the right one.

That is a stronger story than a fake speedup, and it is defensible because
every number in it is in `benchmarks/conc-*.jsonl`.

### Known limitations of the limiter as built

- The bucket is a **fixed one-minute window**, not sliding, so up to 2× the
  budget can pass around a minute boundary.
- The pre-call token estimate is `len(prompt)/4 + 400`, corrected by
  `reconcile_tokens()` after the call. Between reservation and reconciliation
  concurrent callers can collectively over-commit, which is why 4 × 429s
  survived rather than 0.
- Our minute window is not aligned with Groq's, so the two can disagree at the
  boundary even when our accounting is exactly right.

Making this airtight needs a sliding window and a reservation held across the
call. It was not built because the measurement above says the limiter is not
the lever that matters here.

---

## What the numbers say about the caching plan

Parse cost per invoice: 0.011–0.196 s. End-to-end median per invoice: 1.81 s.
So document parsing — including Tesseract OCR — is roughly **1–10% of
per-invoice wall clock**, and the LLM calls are the other ~90%.

An OCR cache-aside layer, even at a 100% hit rate on a re-run, can therefore
remove at most ~0.2 s from a ~1.8 s median invoice. That is real but small, and
it is **not** "the highest-value cache in the repo" — caching the three
temperature-0 LLM calls is worth roughly an order of magnitude more.

This was written *before* the cache was built, and the Section 4 measurement
confirmed it: of the 44.16 s saved on a warm re-run, **~43.9 s is skipped Groq
calls and ~0.55 s is skipped parsing**. The OCR cache contributes about 1.2% of
the benefit. It is still worth keeping — it is nearly free once the layer
exists — but it is not the headline, and the plan's premise that it was "the
highest-value cache in the repo" was wrong by roughly two orders of magnitude.

---

## Section 7 — request latency, synchronous vs 202-accept

| Path | Client-visible latency |
|---|---|
| Synchronous (`POST /upload` + `POST /process`) | **1.81 s median**, 4.38 s mean per invoice |
| Accept-and-poll (`POST /invoices` → 202) | **~0.1 ms p50**, 1.41 ms mean, 65.7 ms max (n=50) |

The 202 path returns after persisting the blob and writing a job record; the
pipeline runs on a worker. The measured figure above is the enqueue half only
(Redis round-trip for the job record) — the blob upload is identical on both
paths and would add the same constant to each.

This is the one result where concurrency infrastructure paid off, and it is a
**latency** win, not a throughput one: the client stops waiting, but the work
still takes the same ~1.8 s and is still bounded by the same token quota. The
honest bullet is "decoupled request latency from pipeline duration", not
"made processing faster".

The 65.7 ms max is a first-call connection setup, not steady state.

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

**Raw data.** Every run writes `benchmarks/<label>.jsonl` (one record per
call), `<label>.csv` (flattened, same rows), and `<label>.env.json` (hardware,
versions, git SHA, date). Labels referenced above: `baseline-parse`,
`section3-agents`, `cache-cold`, `cache-warm`, `conc-1`, `conc-4-nolimit`,
`conc-4-limited`.

**What was never measured.** The full LangGraph path (`--full`) requires
`SUPABASE_DB_URL`, which was not available. Everything above uses
`--agents-only`, which drives the same agent functions in the same order but
skips checkpointing, the HITL interrupt, the saver, and vector indexing. None
of those make LLM calls, so the LLM figures are unaffected; the end-to-end
wall clock of a real graph run will be somewhat higher than reported here.
Arq worker throughput at 1 vs 4 replicas was likewise not measured — that
needs the Docker stack up, and the Section 5 result makes it moot anyway,
since the ceiling is the token quota rather than worker count.

**Token accounting.** The extractor uses
`with_structured_output(..., include_raw=True)` so token usage remains
reachable on the raw `AIMessage`; a bare Pydantic result carries none. The RAG
reflection stage is timed at the chain level only — its `JsonOutputParser`
consumes the `AIMessage` before usage metadata can be read, so that one stage
reports wall time without tokens.
