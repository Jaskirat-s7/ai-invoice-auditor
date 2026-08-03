"""Lightweight, additive timing/token instrumentation.

Design goals, in priority order:

1. **Separate compute time from rate-limit backoff.** `LLM_Gateway.invoke`
   sleeps inside its retry loop on HTTP 429. Any wall clock measured from
   *outside* that call silently folds provider throttling into what looks
   like compute cost. Every LLM record here therefore carries three distinct
   numbers: ``wall_s`` (what an outside observer sees), ``backoff_s`` (time
   spent asleep waiting on quota), and ``compute_s = wall_s - backoff_s``
   (time actually spent in flight). Only ``compute_s`` is a property of our
   code; ``backoff_s`` is a property of the account's rate limit.

2. **Zero behaviour change.** Nothing here raises into the caller. A failure
   to record a metric must never fail a pipeline run.

3. **Attribution.** Records are tagged with the invoice currently being
   processed via a ContextVar, so per-invoice roll-ups are possible without
   threading a context object through every function signature.

Records are appended to a JSONL sink (one JSON object per line) so a
benchmark harness can aggregate them after the fact. Set ``METRICS_PATH`` to
choose the file; unset means in-memory only.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _enabled() -> bool:
    """Instrumentation is on unless explicitly disabled.

    Read at call time rather than import time so tests and the benchmark
    harness can flip it without re-importing the module.
    """
    return os.environ.get("METRICS_ENABLED", "1").lower() not in {"0", "false", "no"}


def _sink_path() -> str:
    return os.environ.get("METRICS_PATH", "")


# ---------------------------------------------------------------------------
# Record types
# ---------------------------------------------------------------------------

@dataclass
class ParseRecord:
    """One `read_invoice()` call."""
    kind: str = "parse"
    invoice: str = ""
    branch: str = ""          # pdf | png | docx | unsupported
    wall_s: float = 0.0
    bytes_in: int = 0
    chars_out: int = 0
    ok: bool = True
    error: str = ""
    ts: float = field(default_factory=time.time)


@dataclass
class LLMRecord:
    """One logical LLM call, including any internal retries."""
    kind: str = "llm"
    invoice: str = ""
    stage: str = ""           # extractor | translate.text | reporting.human_report | ...
    model: str = ""
    temperature: Optional[float] = None
    wall_s: float = 0.0       # total observed from outside
    backoff_s: float = 0.0    # slept waiting on rate limit
    compute_s: float = 0.0    # wall_s - backoff_s
    attempts: int = 1         # HTTP round-trips, including retries
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    ok: bool = True
    error: str = ""
    ts: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------

_current_invoice: ContextVar[str] = ContextVar("current_invoice", default="")


class _Collector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[dict] = []

    def add(self, rec: Any) -> None:
        if not _enabled():
            return
        try:
            payload = asdict(rec)
        except Exception:
            return
        with self._lock:
            self._records.append(payload)
            path = _sink_path()
            if path:
                try:
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(payload) + "\n")
                except OSError:
                    # A metrics sink that cannot be written must not break a run.
                    pass

    def records(self) -> list[dict]:
        with self._lock:
            return list(self._records)

    def reset(self) -> None:
        with self._lock:
            self._records.clear()


COLLECTOR = _Collector()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def set_current_invoice(name: str) -> None:
    _current_invoice.set(name or "")


def current_invoice() -> str:
    return _current_invoice.get()


@contextmanager
def invoice_scope(name: str) -> Iterator[None]:
    """Tag every record emitted inside this block with `name`."""
    token = _current_invoice.set(name or "")
    try:
        yield
    finally:
        _current_invoice.reset(token)


def record_parse(branch: str, wall_s: float, *, bytes_in: int = 0,
                 chars_out: int = 0, ok: bool = True, error: str = "") -> None:
    COLLECTOR.add(ParseRecord(
        invoice=current_invoice(), branch=branch, wall_s=wall_s,
        bytes_in=bytes_in, chars_out=chars_out, ok=ok, error=error,
    ))


def record_llm(stage: str, *, model: str = "", temperature: Optional[float] = None,
               wall_s: float = 0.0, backoff_s: float = 0.0, attempts: int = 1,
               prompt_tokens: int = 0, completion_tokens: int = 0,
               total_tokens: int = 0, ok: bool = True, error: str = "") -> None:
    COLLECTOR.add(LLMRecord(
        invoice=current_invoice(), stage=stage, model=model, temperature=temperature,
        wall_s=wall_s, backoff_s=backoff_s, compute_s=max(wall_s - backoff_s, 0.0),
        attempts=attempts, prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens, total_tokens=total_tokens,
        ok=ok, error=error,
    ))


def extract_token_usage(response: Any) -> tuple[int, int, int]:
    """Pull (prompt, completion, total) tokens off a LangChain response.

    LangChain populates `usage_metadata` on AIMessage for Groq; older shapes
    put it under `response_metadata["token_usage"]`. Returns zeros when the
    response carries no usage information (e.g. a streamed chunk).

    Handles the `with_structured_output(include_raw=True)` envelope
    ({"raw": AIMessage, "parsed": ..., "parsing_error": ...}) by unwrapping to
    the raw message, since the parsed Pydantic model carries no usage data.
    """
    try:
        if isinstance(response, dict) and "raw" in response:
            response = response.get("raw")
        um = getattr(response, "usage_metadata", None)
        if um:
            return (
                int(um.get("input_tokens", 0) or 0),
                int(um.get("output_tokens", 0) or 0),
                int(um.get("total_tokens", 0) or 0),
            )
        rm = getattr(response, "response_metadata", None) or {}
        tu = rm.get("token_usage") or {}
        if tu:
            return (
                int(tu.get("prompt_tokens", 0) or 0),
                int(tu.get("completion_tokens", 0) or 0),
                int(tu.get("total_tokens", 0) or 0),
            )
    except Exception:
        pass
    return (0, 0, 0)


def timed_llm_invoke(llm: Any, prompt: Any, stage: str, *,
                     model: str = "", temperature: Optional[float] = None) -> Any:
    """Invoke a LangChain chat model, recording timing and token usage.

    Used at the call sites that do NOT route through `LLM_Gateway` (the
    extractor's structured-output client, the RAG subgraph, and the chat
    endpoints), which construct their own `ChatGroq` instances. Those paths
    have no internal retry loop, so `backoff_s` is 0 by construction and
    `compute_s == wall_s`.
    """
    # Shared quota gate before the call. Waiting here is recorded as
    # backoff_s, not compute_s: it is time spent respecting a provider limit,
    # not time our code spent working.
    limiter_wait = 0.0
    est = 0
    try:
        import cache
        tpm = _groq_tpm()
        if tpm > 0:
            est = cache.estimate_tokens(str(prompt))
            limiter_wait = cache.acquire_tokens("groq_tpm", tpm, est)
    except Exception:
        limiter_wait = 0.0

    t0 = time.perf_counter()
    try:
        resp = llm.invoke(prompt)
    except Exception as e:
        record_llm(stage, model=model, temperature=temperature,
                   wall_s=time.perf_counter() - t0 + limiter_wait,
                   backoff_s=limiter_wait, ok=False,
                   error=f"{type(e).__name__}: {e}")
        raise
    wall = time.perf_counter() - t0 + limiter_wait
    p, c, t = extract_token_usage(resp)
    if est and t:
        try:
            import cache
            cache.reconcile_tokens("groq_tpm", est, t)
        except Exception:
            pass
    record_llm(stage, model=model, temperature=temperature, wall_s=wall,
               backoff_s=limiter_wait, prompt_tokens=p, completion_tokens=c,
               total_tokens=t)
    return resp


def _groq_tpm() -> int:
    """Tokens-per-minute ceiling for the shared Groq bucket.

    Groq enforces on-demand quota in tokens per minute, so the bucket is
    denominated in tokens rather than requests. 0 disables the limiter, which
    is the default: the correct ceiling depends on the account tier, and
    guessing one would silently throttle a paid account.
    """
    try:
        return int(os.environ.get("GROQ_TPM_LIMIT", "0"))
    except ValueError:
        return 0


def summarize(records: Optional[list[dict]] = None) -> dict:
    """Aggregate raw records into per-invoice and per-stage roll-ups."""
    recs = COLLECTOR.records() if records is None else records
    by_invoice: dict[str, dict] = {}
    by_stage: dict[str, dict] = {}

    for r in recs:
        inv = r.get("invoice", "") or "(none)"
        slot = by_invoice.setdefault(inv, {
            "parse_s": 0.0, "llm_wall_s": 0.0, "llm_compute_s": 0.0,
            "llm_backoff_s": 0.0, "round_trips": 0, "llm_calls": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "errors": 0,
        })
        if r.get("kind") == "parse":
            slot["parse_s"] += r.get("wall_s", 0.0)
            stage_key = f"parse.{r.get('branch','?')}"
        else:
            slot["llm_wall_s"] += r.get("wall_s", 0.0)
            slot["llm_compute_s"] += r.get("compute_s", 0.0)
            slot["llm_backoff_s"] += r.get("backoff_s", 0.0)
            slot["round_trips"] += r.get("attempts", 1)
            slot["llm_calls"] += 1
            slot["prompt_tokens"] += r.get("prompt_tokens", 0)
            slot["completion_tokens"] += r.get("completion_tokens", 0)
            slot["total_tokens"] += r.get("total_tokens", 0)
            stage_key = r.get("stage", "?")
        if not r.get("ok", True):
            slot["errors"] += 1

        s = by_stage.setdefault(stage_key, {
            "n": 0, "wall_s": 0.0, "compute_s": 0.0, "backoff_s": 0.0,
            "total_tokens": 0, "round_trips": 0,
        })
        s["n"] += 1
        s["wall_s"] += r.get("wall_s", 0.0)
        s["compute_s"] += r.get("compute_s", r.get("wall_s", 0.0))
        s["backoff_s"] += r.get("backoff_s", 0.0)
        s["total_tokens"] += r.get("total_tokens", 0)
        s["round_trips"] += r.get("attempts", 1) if r.get("kind") == "llm" else 0

    return {"by_invoice": by_invoice, "by_stage": by_stage, "n_records": len(recs)}
