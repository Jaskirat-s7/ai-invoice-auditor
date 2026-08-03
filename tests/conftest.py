"""Shared fixtures.

Tests that need Redis skip cleanly when it is unreachable rather than failing,
so the suite is runnable on a machine without the stack up. The Redis-backed
tests are the ones that matter most (locks, idempotency, degradation), so
`-m redis` is worth running before trusting a change to `cache.py`.
"""

from __future__ import annotations

import os
import sys
import uuid

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Import-time guard: agents construct ChatGroq at module scope and raise
# without a key. Tests here never make network calls, but the import must work.
os.environ.setdefault("GROQ_API_KEY", "gsk_test_key_not_used_for_network_calls")


def _redis_available() -> bool:
    try:
        import redis
        c = redis.Redis.from_url(
            os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
            socket_connect_timeout=0.3, socket_timeout=0.3)
        c.ping()
        return True
    except Exception:
        return False


REDIS_UP = _redis_available()
requires_redis = pytest.mark.skipif(not REDIS_UP, reason="no Redis on REDIS_URL")


@pytest.fixture
def cache_mod():
    """Fresh cache module state, isolated to its own Redis DB key prefix."""
    import cache
    cache.reset_client()
    cache.STATS.reset()
    yield cache
    cache.reset_client()
    cache.STATS.reset()


@pytest.fixture
def unique():
    """A collision-free suffix so parallel test runs don't share keys."""
    return uuid.uuid4().hex[:12]
