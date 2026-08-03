"""Job queue, worker task, and bounded-concurrency invoice processing.

Why Arq rather than Celery: the API is already async (FastAPI), and Arq is
async end to end over the Redis we already run for caching. Celery would add a
broker abstraction plus a thread pool to bridge sync workers into an async app,
for no benefit here.

Concurrency model — deliberately **across invoices, not inside the DAG**. Both
LangGraph graphs in this repo are strictly linear chains where every node
consumes the previous node's state write, so there is no pair of nodes to
overlap. Attempting `asyncio.gather` inside the graph would be a no-op at best.
The parallelism that exists is running N invoices at once.

Because the pipeline is synchronous (LangGraph `invoke`, blocking Groq calls),
concurrency is realised with a bounded thread pool rather than coroutines. The
bound matters: unbounded fan-out would multiply provider 429s, which is what
the shared token bucket in `cache.acquire()` exists to prevent.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

import cache

JOB_TTL = 24 * 3600
DEFAULT_CONCURRENCY = int(os.environ.get("PROCESS_CONCURRENCY", "4"))

# Per-invoice lock lifetime. Generous relative to a ~2s invoice so a slow Groq
# call cannot let the lock lapse mid-run and admit a second worker.
INVOICE_LOCK_MS = 300_000


@dataclass
class JobRecord:
    job_id: str
    status: str          # queued | running | done | failed | duplicate
    file_name: str = ""
    result: Optional[dict] = None
    error: str = ""
    attempts: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0


def _job_key(job_id: str) -> str:
    return f"job:v1:{job_id}"


def put_job(rec: JobRecord) -> None:
    rec.updated_at = time.time()
    cache.set(_job_key(rec.job_id), asdict(rec), JOB_TTL)


def get_job(job_id: str) -> Optional[dict]:
    return cache.get(_job_key(job_id))


# ---------------------------------------------------------------------------
# The unit of work
# ---------------------------------------------------------------------------

def process_one(file_name: str, run: Callable[[], Any]) -> dict:
    """Run one invoice under a distributed lock.

    The lock is keyed on the invoice, not the job, so two different jobs for
    the same file cannot both run it. Released only if our token still matches
    (`cache.release_lock` does a Lua compare-and-delete), so an expired lock
    that another worker has since taken is never deleted by us.
    """
    token = cache.acquire_lock(f"invoice:{file_name}", ttl_ms=INVOICE_LOCK_MS)
    if token is None:
        return {"file": file_name, "status": "duplicate",
                "detail": "another worker holds the lock for this invoice"}
    t0 = time.perf_counter()
    try:
        result = run()
        return {"file": file_name, "status": "ok",
                "seconds": round(time.perf_counter() - t0, 3),
                "result": result if isinstance(result, dict) else None}
    except Exception as e:
        return {"file": file_name, "status": "error",
                "seconds": round(time.perf_counter() - t0, 3),
                "error": f"{type(e).__name__}: {e}"}
    finally:
        cache.release_lock(f"invoice:{file_name}", token)


def run_batch(items: list[tuple[str, Callable[[], Any]]],
              concurrency: int = DEFAULT_CONCURRENCY) -> list[dict]:
    """Process invoices with bounded concurrency, preserving input order.

    Returns one result dict per input, in the order given, so callers can
    correlate results with the files they submitted regardless of completion
    order.
    """
    if concurrency <= 1 or len(items) <= 1:
        return [process_one(name, fn) for name, fn in items]

    results: list[Optional[dict]] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=concurrency,
                            thread_name_prefix="invoice") as pool:
        futures = {pool.submit(process_one, name, fn): i
                   for i, (name, fn) in enumerate(items)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                results[i] = {"file": items[i][0], "status": "error",
                              "error": f"{type(e).__name__}: {e}"}
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Arq worker
# ---------------------------------------------------------------------------

DEAD_LETTER_KEY = "dlq:v1:invoices"


async def process_invoice_task(ctx: dict, file_name: str, file_path: str,
                               metadata_path: str = "") -> dict:
    """Arq task: run one invoice through the graph.

    Arq retries this on exception with exponential backoff up to `max_tries`
    (configured on WorkerSettings). On the final failure the job is pushed to
    a dead-letter list rather than vanishing, so a poison document is
    inspectable instead of silently dropped.
    """
    import asyncio

    job_id = ctx.get("job_id", "")
    attempt = ctx.get("job_try", 1)
    put_job(JobRecord(job_id=job_id, status="running", file_name=file_name,
                      attempts=attempt, created_at=time.time()))

    def _run():
        from graph import app as graph_app
        from graph_utils import instrumentation
        with instrumentation.invoice_scope(file_name):
            return graph_app.invoke(
                {"file_path": file_path, "metadata_path": metadata_path,
                 "file_name": file_name},
                config={"configurable": {"thread_id": file_name}},
            )

    try:
        # The graph is synchronous; keep it off the event loop.
        outcome = await asyncio.to_thread(process_one, file_name, _run)
    except Exception as e:
        outcome = {"file": file_name, "status": "error",
                   "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-2000:]}

    if outcome.get("status") == "error":
        max_tries = int(os.environ.get("ARQ_MAX_TRIES", "3"))
        if attempt >= max_tries:
            _dead_letter(job_id, file_name, outcome, attempt)
            put_job(JobRecord(job_id=job_id, status="failed",
                              file_name=file_name, error=outcome.get("error", ""),
                              attempts=attempt, created_at=time.time()))
            return outcome
        raise RuntimeError(outcome.get("error", "processing failed"))

    put_job(JobRecord(job_id=job_id, status="done", file_name=file_name,
                      result=outcome, attempts=attempt, created_at=time.time()))
    return outcome


def _dead_letter(job_id: str, file_name: str, outcome: dict, attempts: int) -> None:
    c = cache._get_client()
    if c is None:
        return
    try:
        c.rpush(DEAD_LETTER_KEY, json.dumps({
            "job_id": job_id, "file_name": file_name, "attempts": attempts,
            "outcome": outcome, "ts": time.time(),
        }).encode())
        c.ltrim(DEAD_LETTER_KEY, -1000, -1)  # bound growth
    except Exception:
        pass


def dead_letters(limit: int = 50) -> list[dict]:
    c = cache._get_client()
    if c is None:
        return []
    try:
        return [json.loads(x) for x in c.lrange(DEAD_LETTER_KEY, -limit, -1)]
    except Exception:
        return []


class WorkerSettings:
    """Arq worker config. Run with: arq jobs.WorkerSettings"""
    functions = [process_invoice_task]
    max_tries = int(os.environ.get("ARQ_MAX_TRIES", "3"))
    # Exponential backoff between retries; Arq multiplies by the attempt number.
    retry_delay = int(os.environ.get("ARQ_RETRY_DELAY", "5"))
    job_timeout = int(os.environ.get("ARQ_JOB_TIMEOUT", "300"))
    max_jobs = int(os.environ.get("ARQ_MAX_JOBS", "4"))

    @staticmethod
    def redis_settings():
        from arq.connections import RedisSettings
        return RedisSettings.from_dsn(
            os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
