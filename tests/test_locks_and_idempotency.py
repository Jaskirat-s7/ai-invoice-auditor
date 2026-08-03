"""Distributed lock and idempotency semantics.

The release-only-if-mine property is the one worth testing hardest: getting it
wrong lets an expired lock be deleted by its original holder while a *different*
worker owns it, admitting two workers onto the same invoice. That is a
correctness bug that only shows up under load, which is exactly the kind that
never surfaces in manual testing.
"""

from __future__ import annotations

import threading
import time

import pytest

from conftest import requires_redis


@requires_redis
def test_lock_is_exclusive(cache_mod, unique):
    res = f"invoice:{unique}"
    first = cache_mod.acquire_lock(res, ttl_ms=10_000)
    assert first is not None

    second = cache_mod.acquire_lock(res, ttl_ms=10_000)
    assert second is None, "second acquirer must not get the lock"

    assert cache_mod.release_lock(res, first) is True
    third = cache_mod.acquire_lock(res, ttl_ms=10_000)
    assert third is not None, "lock must be re-acquirable after release"
    cache_mod.release_lock(res, third)


@requires_redis
def test_release_only_if_mine(cache_mod, unique):
    """A stale token must not delete a lock someone else now holds."""
    res = f"invoice:{unique}"
    mine = cache_mod.acquire_lock(res, ttl_ms=10_000)
    assert mine is not None

    # Someone else's token — releasing with it must be a no-op.
    assert cache_mod.release_lock(res, "not-my-token") is False

    # The real owner still holds it.
    assert cache_mod.acquire_lock(res, ttl_ms=10_000) is None
    assert cache_mod.release_lock(res, mine) is True


@requires_redis
def test_expired_lock_not_stolen_by_previous_holder(cache_mod, unique):
    """The scenario the compare-and-delete exists for.

    Worker A takes a short lock and runs long. The lock expires. Worker B
    acquires it. Worker A finally finishes and calls release. A's release must
    NOT remove B's lock.
    """
    res = f"invoice:{unique}"
    a_token = cache_mod.acquire_lock(res, ttl_ms=300)
    assert a_token is not None

    time.sleep(0.45)  # A's lock lapses

    b_token = cache_mod.acquire_lock(res, ttl_ms=10_000)
    assert b_token is not None, "B should acquire once A's lock expired"

    # A now finishes and releases. This must not touch B's lock.
    assert cache_mod.release_lock(res, a_token) is False
    assert cache_mod.acquire_lock(res, ttl_ms=1_000) is None, \
        "B's lock was wrongly deleted by A's stale release"

    cache_mod.release_lock(res, b_token)


@requires_redis
def test_lock_under_concurrent_contention(cache_mod, unique):
    """Only one of N threads may hold the lock at a time."""
    res = f"invoice:{unique}"
    holders: list[str] = []
    overlap = []
    lock = threading.Lock()
    active = {"n": 0}

    def worker():
        tok = cache_mod.acquire_lock(res, ttl_ms=5_000)
        if tok is None:
            return
        with lock:
            active["n"] += 1
            if active["n"] > 1:
                overlap.append(active["n"])
            holders.append(tok)
        time.sleep(0.05)
        with lock:
            active["n"] -= 1
        cache_mod.release_lock(res, tok)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert overlap == [], f"lock admitted concurrent holders: {overlap}"
    assert len(holders) >= 1


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

@requires_redis
def test_replayed_approve_is_rejected_second_time(cache_mod, unique):
    rid = f"req-{unique}"
    assert cache_mod.claim_idempotency("approved", rid) is True
    assert cache_mod.claim_idempotency("approved", rid) is False
    assert cache_mod.claim_idempotency("approved", rid) is False


@requires_redis
def test_idempotency_is_scoped_per_action(cache_mod, unique):
    """Approve and reject with the same request_id are distinct operations."""
    rid = f"req-{unique}"
    assert cache_mod.claim_idempotency("approved", rid) is True
    assert cache_mod.claim_idempotency("rejected", rid) is True


@requires_redis
def test_concurrent_replays_admit_exactly_one(cache_mod, unique):
    rid = f"req-{unique}"
    wins: list[bool] = []
    lock = threading.Lock()

    def attempt():
        got = cache_mod.claim_idempotency("approved", rid)
        with lock:
            wins.append(got)

    threads = [threading.Thread(target=attempt) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(1 for w in wins if w) == 1, \
        f"exactly one caller must win, got {sum(1 for w in wins if w)}"


def test_idempotency_fails_open_without_redis(monkeypatch):
    """An unreachable cache must not block a human's approve/reject.

    Trades exactly-once for at-least-once during an outage, which is the right
    way round for an operation a person is waiting on.
    """
    import cache
    monkeypatch.setattr(cache, "_get_client", lambda: None)
    assert cache.claim_idempotency("approved", "any-id") is True
    assert cache.claim_idempotency("approved", "any-id") is True
