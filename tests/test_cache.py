"""Cache hit / miss / degradation, and the token bucket.

The degradation tests matter most: the whole justification for cache-aside over
read-through is that a Redis outage becomes a slow path, never an error path.
If that stops being true the layer is a liability.
"""

from __future__ import annotations

import threading
import time

import pytest

from conftest import requires_redis


# ---------------------------------------------------------------------------
# Hit / miss
# ---------------------------------------------------------------------------

@requires_redis
def test_miss_then_hit(cache_mod, unique):
    key = f"llm:v1:test:t0:{unique}"
    assert cache_mod.get(key) is None
    assert cache_mod.STATS.snapshot()["misses"] == 1

    cache_mod.set(key, {"value": 42}, ttl=60)
    assert cache_mod.get(key) == {"value": 42}
    assert cache_mod.STATS.snapshot()["hits"] == 1


@requires_redis
def test_get_or_compute_computes_once(cache_mod, unique):
    key = f"llm:v1:test:t0:{unique}"
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"result": "expensive"}

    assert cache_mod.get_or_compute(key, compute, ttl=60) == {"result": "expensive"}
    assert cache_mod.get_or_compute(key, compute, ttl=60) == {"result": "expensive"}
    assert calls["n"] == 1, "second call must be served from cache"


@requires_redis
def test_stampede_lock_collapses_concurrent_misses(cache_mod, unique):
    """N workers hitting a cold key should not all run the expensive compute.

    This is the difference between 1 Groq call and N identical Groq calls on a
    cold start, which is the cost the cache exists to avoid.
    """
    key = f"llm:v1:test:t0:{unique}"
    calls = {"n": 0}
    lock = threading.Lock()

    def compute():
        with lock:
            calls["n"] += 1
        time.sleep(0.3)  # simulate a slow LLM call
        return {"result": "expensive"}

    results = []
    rlock = threading.Lock()

    def worker():
        r = cache_mod.get_or_compute(key, compute, ttl=60)
        with rlock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r == {"result": "expensive"} for r in results)
    assert calls["n"] == 1, f"stampede lock failed: compute ran {calls['n']}x"


@requires_redis
def test_corrupt_entry_is_treated_as_miss(cache_mod, unique):
    """A non-JSON value must not raise into the caller."""
    key = f"llm:v1:test:t0:{unique}"
    c = cache_mod._get_client()
    c.setex(key, 60, b"this is not json")
    assert cache_mod.get(key) is None


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------

def test_get_returns_none_when_redis_down(monkeypatch):
    import cache
    cache.STATS.reset()
    monkeypatch.setattr(cache, "_get_client", lambda: None)
    assert cache.get("any-key") is None
    assert cache.STATS.snapshot()["misses"] == 1


def test_set_is_noop_when_redis_down(monkeypatch):
    import cache
    monkeypatch.setattr(cache, "_get_client", lambda: None)
    assert cache.set("any-key", {"a": 1}, ttl=60) is False


def test_get_or_compute_still_computes_when_redis_down(monkeypatch):
    """The critical degradation property: no cache means slow, not broken."""
    import cache
    monkeypatch.setattr(cache, "_get_client", lambda: None)
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return "computed"

    assert cache.get_or_compute("k", compute, ttl=60) == "computed"
    assert cache.get_or_compute("k", compute, ttl=60) == "computed"
    assert calls["n"] == 2, "with no cache, every call must recompute"


def test_broken_client_does_not_raise(monkeypatch):
    """Redis raising mid-operation degrades to a miss, not an exception."""
    import cache

    class Exploding:
        def get(self, *a, **k):
            raise ConnectionError("boom")

        def setex(self, *a, **k):
            raise ConnectionError("boom")

        def set(self, *a, **k):
            raise ConnectionError("boom")

    monkeypatch.setattr(cache, "_get_client", lambda: Exploding())
    cache.STATS.reset()
    assert cache.get("k") is None
    assert cache.set("k", {"a": 1}, ttl=60) is False
    assert cache.STATS.snapshot()["errors"] >= 1


def test_cache_disabled_by_env(monkeypatch):
    import cache
    monkeypatch.setenv("CACHE_ENABLED", "0")
    cache.reset_client()
    assert cache.enabled() is False
    assert cache._get_client() is None


# ---------------------------------------------------------------------------
# Key construction
# ---------------------------------------------------------------------------

def test_ocr_key_is_content_addressed():
    import cache
    a = cache.ocr_key(b"same bytes")
    b = cache.ocr_key(b"same bytes")
    c = cache.ocr_key(b"different bytes")
    assert a == b, "identical bytes must share a key regardless of filename"
    assert a != c, "different bytes must not collide"


def test_llm_key_pins_temperature_zero():
    import cache
    k = cache.llm_key("some-model", "a prompt")
    assert ":t0:" in k, "temperature must be in the key so sampled calls cannot collide"
    assert cache.llm_key("model-a", "p") != cache.llm_key("model-b", "p")


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------

@requires_redis
def test_token_bucket_admits_up_to_limit(cache_mod, unique):
    name = f"tb-{unique}"
    assert cache_mod.try_acquire_tokens(name, limit=1000, cost=400) is True
    assert cache_mod.try_acquire_tokens(name, limit=1000, cost=400) is True
    # 800 used; a third 400 would exceed 1000 and must be refused.
    assert cache_mod.try_acquire_tokens(name, limit=1000, cost=400) is False


@requires_redis
def test_rejected_reservation_is_refunded(cache_mod, unique):
    """A refused caller must not permanently consume quota it never spent."""
    name = f"tb-{unique}"
    assert cache_mod.try_acquire_tokens(name, limit=1000, cost=900) is True
    assert cache_mod.try_acquire_tokens(name, limit=1000, cost=500) is False
    used = cache_mod.bucket_usage(name)
    assert used == 900, f"refused reservation was not refunded, bucket={used}"
    # The remaining 100 is still usable.
    assert cache_mod.try_acquire_tokens(name, limit=1000, cost=100) is True


@requires_redis
def test_reconcile_corrects_estimate(cache_mod, unique):
    name = f"tb-{unique}"
    cache_mod.try_acquire_tokens(name, limit=10_000, cost=500)
    assert cache_mod.bucket_usage(name) == 500
    cache_mod.reconcile_tokens(name, estimated=500, actual=800)
    assert cache_mod.bucket_usage(name) == 800
    cache_mod.reconcile_tokens(name, estimated=800, actual=300)
    assert cache_mod.bucket_usage(name) == 300


@requires_redis
def test_bucket_is_shared_across_callers(cache_mod, unique):
    """The point of putting the bucket in Redis: workers cooperate on one quota."""
    name = f"tb-{unique}"
    admitted = []
    lock = threading.Lock()

    def worker():
        got = cache_mod.try_acquire_tokens(name, limit=1000, cost=250)
        with lock:
            admitted.append(got)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 1000 / 250 = exactly 4 may pass; the rest must be refused.
    assert sum(1 for a in admitted if a) == 4, \
        f"shared bucket admitted {sum(1 for a in admitted if a)}, expected 4"


def test_limiter_fails_open_without_redis(monkeypatch):
    """A limiter whose store is down must not block all work."""
    import cache
    monkeypatch.setattr(cache, "_get_client", lambda: None)
    assert cache.try_acquire_tokens("x", limit=1, cost=999_999) is True
    assert cache.acquire_tokens("x", limit=1, cost=999_999, timeout=0.1) == 0.0


def test_limit_zero_disables_limiter():
    import cache
    assert cache.try_acquire_tokens("x", limit=0, cost=10**9) is True


def test_estimate_tokens_is_biased_high():
    import cache
    # ~4 chars per token plus output headroom; must never return 0.
    assert cache.estimate_tokens("") >= 1
    assert cache.estimate_tokens("a" * 400) >= 100
