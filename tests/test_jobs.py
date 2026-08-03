"""Batch processing, per-invoice locking, and the dead-letter path."""

from __future__ import annotations

import threading
import time

import pytest

from conftest import requires_redis


@requires_redis
def test_run_batch_preserves_input_order(unique):
    import jobs
    items = [(f"{unique}-{i}", (lambda i=i: {"n": i})) for i in range(6)]
    out = jobs.run_batch(items, concurrency=4)
    assert [o["file"] for o in out] == [name for name, _ in items]


@requires_redis
def test_run_batch_concurrency_one_matches_sequential(unique):
    import jobs
    items = [(f"{unique}-seq-{i}", (lambda i=i: {"n": i})) for i in range(4)]
    a = jobs.run_batch(items, concurrency=1)
    b = jobs.run_batch(items, concurrency=4)
    assert [x["file"] for x in a] == [x["file"] for x in b]
    assert all(x["status"] == "ok" for x in a + b)


@requires_redis
def test_errors_are_captured_not_raised(unique):
    import jobs

    def boom():
        raise ValueError("bad document")

    out = jobs.run_batch([(f"{unique}-boom", boom)], concurrency=1)
    assert out[0]["status"] == "error"
    assert "ValueError" in out[0]["error"]


@requires_redis
def test_same_invoice_is_not_processed_twice_concurrently(unique):
    """Two workers on one invoice: the second must be refused, not run."""
    import cache
    import jobs

    name = f"{unique}-locked"
    # Hold the lock as if another worker already had it.
    token = cache.acquire_lock(f"invoice:{name}", ttl_ms=5_000)
    assert token is not None

    ran = {"n": 0}

    def work():
        ran["n"] += 1
        return {}

    out = jobs.process_one(name, work)
    assert out["status"] == "duplicate"
    assert ran["n"] == 0, "work ran despite the invoice being locked"

    cache.release_lock(f"invoice:{name}", token)


@requires_redis
def test_lock_released_after_success_allows_reprocessing(unique):
    import cache
    import jobs

    name = f"{unique}-rerun"
    assert jobs.process_one(name, lambda: {})["status"] == "ok"
    # Lock must be free again.
    tok = cache.acquire_lock(f"invoice:{name}", ttl_ms=1_000)
    assert tok is not None
    cache.release_lock(f"invoice:{name}", tok)


@requires_redis
def test_lock_released_even_when_work_raises(unique):
    import cache
    import jobs

    name = f"{unique}-raises"

    def boom():
        raise RuntimeError("kaboom")

    assert jobs.process_one(name, boom)["status"] == "error"
    tok = cache.acquire_lock(f"invoice:{name}", ttl_ms=1_000)
    assert tok is not None, "lock leaked after a failing job"
    cache.release_lock(f"invoice:{name}", tok)


@requires_redis
def test_job_record_roundtrip(unique):
    import jobs
    rec = jobs.JobRecord(job_id=unique, status="queued", file_name="INV_X",
                         created_at=time.time())
    jobs.put_job(rec)
    got = jobs.get_job(unique)
    assert got is not None
    assert got["status"] == "queued"
    assert got["file_name"] == "INV_X"


def test_get_job_unknown_returns_none(monkeypatch):
    import cache
    import jobs
    monkeypatch.setattr(cache, "_get_client", lambda: None)
    assert jobs.get_job("nope") is None


@requires_redis
def test_dead_letter_records_failures(unique):
    import jobs
    before = len(jobs.dead_letters(limit=1000))
    jobs._dead_letter(unique, "INV_POISON", {"status": "error", "error": "x"}, 3)
    after = jobs.dead_letters(limit=1000)
    assert len(after) == before + 1
    assert after[-1]["file_name"] == "INV_POISON"
    assert after[-1]["attempts"] == 3
