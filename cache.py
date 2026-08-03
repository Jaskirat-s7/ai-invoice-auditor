"""Redis cache-aside layer.

**Cache-aside, not read-through.** Callers ask the cache, and on a miss compute
the value themselves and hand it back for storage. The cache never reaches into
the compute path. That keeps the failure story simple: if Redis is unreachable,
every `get` is a miss and every `set` is a no-op, so the pipeline runs exactly
as it did before this module existed. A cache outage must never become a 500.

**What is safe to cache here.** Only deterministic work:

  * `read_invoice()` output, keyed on the *content hash* of the file rather
    than its name — two uploads of the same bytes under different names share
    an entry, and re-uploading changed bytes under the same name does not
    collide.
  * The three temperature-0 LLM stages (extraction, translation, human-readable
    report), keyed on a hash of the exact prompt input.

**What is never cached.** The chat and RAG paths. Beyond running at
temperature 0.5, their answers depend on live corpus state, and the chat tool
registry exposes `approve_invoice` / `reject_invoice` — replaying a cached
planner turn could re-trigger a state mutation. There is no key format in this
module that would let a caller cache them by accident.

Key formats are version-prefixed so a change to prompt text, schema, or model
can be rolled out by bumping the version rather than flushing the database:

    ocr:v1:{tesseract_version}:{sha256(file_bytes)[:16]}   TTL 7d
    llm:v1:{model}:t0:{sha256(prompt)[:16]}                TTL 24h
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# TTLs. OCR output is a pure function of file bytes and Tesseract version, so
# it can live long. LLM output is pinned to a prompt and model that we may
# revise, so it expires sooner.
TTL_OCR = 7 * 24 * 3600
TTL_LLM = 24 * 3600

# How long a worker may hold the stampede lock, and how long others wait.
_LOCK_TTL_MS = 30_000
_LOCK_WAIT_S = 5.0
_LOCK_POLL_S = 0.05


def enabled() -> bool:
    """Read at call time so benchmarks can toggle caching without re-importing."""
    return os.environ.get("CACHE_ENABLED", "1").lower() not in {"0", "false", "no"}


def _redis_url() -> str:
    return os.environ.get("REDIS_URL", "redis://localhost:6379/0")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    errors: int = 0
    sets: int = 0
    lock_waits: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def bump(self, name: str) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + 1)

    def snapshot(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "hits": self.hits, "misses": self.misses, "errors": self.errors,
                "sets": self.sets, "lock_waits": self.lock_waits,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }

    def reset(self) -> None:
        with self._lock:
            self.hits = self.misses = self.errors = self.sets = self.lock_waits = 0


STATS = CacheStats()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_client = None
_client_lock = threading.Lock()
_client_failed_at = 0.0
_RETRY_AFTER_S = 30.0  # after a connection failure, stop retrying for a while


def _get_client():
    """Lazily connect. After a failure, back off before retrying.

    Without the backoff every cache lookup would pay a connection timeout
    while Redis is down, turning a degraded cache into a latency regression —
    the opposite of what this layer is for.
    """
    global _client, _client_failed_at
    if not enabled():
        return None
    if _client is not None:
        return _client
    if time.time() - _client_failed_at < _RETRY_AFTER_S:
        return None
    with _client_lock:
        if _client is not None:
            return _client
        try:
            import redis
            c = redis.Redis.from_url(
                _redis_url(), socket_connect_timeout=0.5, socket_timeout=0.5,
                decode_responses=False,
            )
            c.ping()
            _client = c
            return _client
        except Exception:
            _client_failed_at = time.time()
            STATS.bump("errors")
            return None


def reset_client() -> None:
    """Drop the cached connection. Used by tests that stop/start Redis."""
    global _client, _client_failed_at
    with _client_lock:
        _client = None
        _client_failed_at = 0.0


# ---------------------------------------------------------------------------
# Key builders
# ---------------------------------------------------------------------------

def _sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


_tesseract_ver_cache: Optional[str] = None


def tesseract_version() -> str:
    """Part of the OCR key: a Tesseract upgrade can change extracted text."""
    global _tesseract_ver_cache
    if _tesseract_ver_cache is None:
        try:
            out = subprocess.run(["tesseract", "--version"], capture_output=True,
                                 text=True, timeout=5)
            line = (out.stdout or out.stderr).splitlines()[0].strip()
            _tesseract_ver_cache = line.split()[-1]
        except Exception:
            _tesseract_ver_cache = "unknown"
    return _tesseract_ver_cache


def ocr_key(file_bytes: bytes) -> str:
    return f"ocr:v1:{tesseract_version()}:{_sha16(file_bytes)}"


def llm_key(model: str, prompt: str) -> str:
    """Temperature is pinned to t0 in the key.

    Only temperature-0 calls are cacheable, so encoding it makes a sampled
    call physically unable to collide with a deterministic one.
    """
    return f"llm:v1:{model}:t0:{_sha16(prompt.encode('utf-8'))}"


# ---------------------------------------------------------------------------
# Core get / set
# ---------------------------------------------------------------------------

def get(key: str) -> Optional[Any]:
    """Return the decoded value, or None on miss / any Redis problem."""
    c = _get_client()
    if c is None:
        STATS.bump("misses")
        return None
    try:
        raw = c.get(key)
    except Exception:
        STATS.bump("errors")
        STATS.bump("misses")
        return None
    if raw is None:
        STATS.bump("misses")
        return None
    try:
        value = json.loads(raw)
    except Exception:
        # Corrupt or foreign entry — treat as a miss rather than crashing.
        STATS.bump("errors")
        STATS.bump("misses")
        return None
    STATS.bump("hits")
    return value


def set(key: str, value: Any, ttl: int) -> bool:
    c = _get_client()
    if c is None:
        return False
    try:
        c.setex(key, ttl, json.dumps(value).encode("utf-8"))
        STATS.bump("sets")
        return True
    except Exception:
        STATS.bump("errors")
        return False


# ---------------------------------------------------------------------------
# Stampede protection
# ---------------------------------------------------------------------------

def get_or_compute(key: str, compute: Callable[[], Any], ttl: int) -> Any:
    """Cache-aside with a stampede lock.

    On a miss, one caller takes `SET <key>:lock <uuid> NX PX 30000` and does
    the work; concurrent callers poll briefly for the value to appear rather
    than all recomputing it. With N workers hitting a cold cache on the same
    invoice, this turns N expensive LLM calls into 1.

    Deliberately chosen over the alternatives:

      * *No lock* — simpler, but a cold start with 4 workers means 4× the Groq
        spend on identical prompts, which is exactly the cost this cache exists
        to avoid.
      * *Blocking until the leader finishes* — a hung leader would stall every
        waiter for the full lock TTL. Here waiters give up after `_LOCK_WAIT_S`
        and compute it themselves: duplicated work in the worst case, never a
        stall.

    The lock is released only if the stored value still matches this caller's
    token, so a slow leader whose lock has already expired cannot delete a lock
    a different worker now holds.
    """
    hit = get(key)
    if hit is not None:
        return hit

    c = _get_client()
    if c is None:
        return compute()

    lock_key = f"{key}:lock"
    token = uuid.uuid4().hex.encode()
    acquired = False
    try:
        acquired = bool(c.set(lock_key, token, nx=True, px=_LOCK_TTL_MS))
    except Exception:
        STATS.bump("errors")

    if not acquired:
        # Someone else is computing it. Poll for their result.
        STATS.bump("lock_waits")
        deadline = time.time() + _LOCK_WAIT_S
        while time.time() < deadline:
            time.sleep(_LOCK_POLL_S)
            again = get(key)
            if again is not None:
                return again
        # Leader is slow or died — compute it ourselves rather than stalling.
        return compute()

    try:
        value = compute()
        set(key, value, ttl)
        return value
    finally:
        _release_lock(c, lock_key, token)


def _release_lock(c, lock_key: str, token: bytes) -> None:
    """Delete the lock only if we still own it (compare-and-delete)."""
    try:
        # Lua so the compare and delete are atomic; a GET-then-DEL race could
        # otherwise delete a lock another worker acquired after ours expired.
        c.eval(
            "if redis.call('get', KEYS[1]) == ARGV[1] then "
            "return redis.call('del', KEYS[1]) else return 0 end",
            1, lock_key, token,
        )
    except Exception:
        STATS.bump("errors")


# ---------------------------------------------------------------------------
# Shared rate limiter (token bucket over a fixed per-minute window)
# ---------------------------------------------------------------------------

class RateLimitTimeout(Exception):
    """Raised when a caller waited past its deadline for quota."""


def _minute_bucket_key(name: str) -> str:
    return f"ratelimit:v1:{name}:{int(time.time() // 60)}"


def try_acquire(name: str, limit: int) -> bool:
    """Consume one unit from this minute's bucket. True if allowed.

    `INCR` then `EXPIRE` on a key that embeds the current minute. The counter
    is shared across every process pointing at the same Redis, so N workers
    cooperate on one provider quota instead of each assuming it owns the whole
    thing — which is exactly how naive concurrency turns into a 429 storm.

    This is a fixed window, not a sliding one or a leaky bucket. The tradeoff
    is a known burst edge: up to 2*limit calls can pass in the 2 ms around a
    minute boundary. Accepted deliberately — it costs one round-trip instead of
    the sorted-set bookkeeping a sliding window needs, and provider quotas are
    themselves usually per-minute, so the window lines up with what we are
    actually protecting.

    Fails **open**: if Redis is unreachable we allow the call. A limiter that
    blocks all work when its bookkeeping store is down has converted a
    degraded optimisation into an outage.
    """
    if limit <= 0:
        return True
    c = _get_client()
    if c is None:
        return True
    key = _minute_bucket_key(name)
    try:
        pipe = c.pipeline()
        pipe.incr(key)
        pipe.expire(key, 120)  # outlive the window so a clock skew cannot orphan it
        used, _ = pipe.execute()
        return int(used) <= limit
    except Exception:
        STATS.bump("errors")
        return True


def acquire(name: str, limit: int, timeout: float = 60.0) -> float:
    """Block until quota is available. Returns seconds spent waiting.

    The wait is reported so a benchmark can separate limiter-induced waiting
    from provider-induced backoff — otherwise the limiter would look like it
    was making things slower when it is in fact preventing 429s.
    """
    if limit <= 0:
        return 0.0
    waited = 0.0
    deadline = time.time() + timeout
    while True:
        if try_acquire(name, limit):
            return waited
        if time.time() >= deadline:
            raise RateLimitTimeout(
                f"waited {waited:.1f}s for {name} quota (limit {limit}/min)"
            )
        # Sleep to the top of the next minute rather than spinning: the bucket
        # cannot free up before then, so polling sooner only burns round-trips.
        nap = min(max(60 - (time.time() % 60), 0.05), 1.0)
        time.sleep(nap)
        waited += nap


def try_acquire_tokens(name: str, limit: int, cost: int) -> bool:
    """Reserve `cost` units from this minute's bucket. True if within budget.

    Groq's on-demand quota is enforced in **tokens per minute**, not requests
    per minute — the observed 429 reads:

        Rate limit reached ... on tokens per minute (TPM):
        Limit 12000, Used 11322, Requested 1026

    A request-counting limiter is therefore the wrong unit: three small calls
    and three large ones consume wildly different quota while counting the
    same. This reserves an *estimated* token cost up front and
    `reconcile_tokens()` corrects it once real usage is known.
    """
    if limit <= 0:
        return True
    c = _get_client()
    if c is None:
        return True
    key = _minute_bucket_key(name)
    try:
        pipe = c.pipeline()
        pipe.incrby(key, max(int(cost), 0))
        pipe.expire(key, 120)
        used, _ = pipe.execute()
        if int(used) <= limit:
            return True
        # Over budget — give the reservation back so a rejected caller does
        # not permanently consume quota it never spent.
        try:
            c.incrby(key, -max(int(cost), 0))
        except Exception:
            pass
        return False
    except Exception:
        STATS.bump("errors")
        return True


def reconcile_tokens(name: str, estimated: int, actual: int) -> None:
    """Adjust the bucket once the real token count is known.

    Estimates drift; without reconciliation the bucket slowly desynchronises
    from the provider's own accounting and the limiter either throttles too
    early or stops protecting anything.
    """
    delta = int(actual) - int(estimated)
    if delta == 0:
        return
    c = _get_client()
    if c is None:
        return
    try:
        c.incrby(_minute_bucket_key(name), delta)
    except Exception:
        STATS.bump("errors")


def estimate_tokens(prompt: str, expected_output: int = 400) -> int:
    """Rough pre-call token estimate: ~4 chars per token, plus headroom.

    Deliberately crude — an exact tokenizer would cost more than it saves, and
    `reconcile_tokens()` corrects the error immediately afterwards. Biased
    slightly high so the limiter errs toward throttling rather than toward
    blowing the quota.
    """
    return max(len(prompt) // 4, 1) + expected_output


def acquire_tokens(name: str, limit: int, cost: int, timeout: float = 90.0) -> float:
    """Block until `cost` tokens fit in the bucket. Returns seconds waited."""
    if limit <= 0:
        return 0.0
    waited = 0.0
    deadline = time.time() + timeout
    while True:
        if try_acquire_tokens(name, limit, cost):
            return waited
        if time.time() >= deadline:
            raise RateLimitTimeout(
                f"waited {waited:.1f}s for {name} token quota "
                f"(limit {limit}/min, need {cost})"
            )
        nap = min(max(60 - (time.time() % 60), 0.05), 1.0)
        time.sleep(nap)
        waited += nap


def bucket_usage(name: str) -> int:
    c = _get_client()
    if c is None:
        return 0
    try:
        v = c.get(_minute_bucket_key(name))
        return int(v) if v else 0
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Distributed per-resource lock
# ---------------------------------------------------------------------------

def acquire_lock(resource: str, ttl_ms: int = 300_000) -> Optional[str]:
    """`SET lock:{resource} {uuid} NX PX ttl`. Returns the token, or None.

    The token is the caller's proof of ownership; `release_lock` deletes the
    key only if the stored value still matches. Without that check, a worker
    whose lock had already expired could delete a lock a *different* worker
    has since acquired, letting two workers process one invoice concurrently.
    """
    c = _get_client()
    if c is None:
        # No Redis means no coordination is possible. Returning a token lets
        # single-worker deployments keep working rather than deadlocking.
        return uuid.uuid4().hex
    token = uuid.uuid4().hex
    try:
        if c.set(f"lock:{resource}", token.encode(), nx=True, px=ttl_ms):
            return token
        return None
    except Exception:
        STATS.bump("errors")
        return uuid.uuid4().hex


def release_lock(resource: str, token: str) -> bool:
    """Release only if we still hold it. Atomic compare-and-delete via Lua."""
    c = _get_client()
    if c is None or not token:
        return False
    try:
        res = c.eval(
            "if redis.call('get', KEYS[1]) == ARGV[1] then "
            "return redis.call('del', KEYS[1]) else return 0 end",
            1, f"lock:{resource}", token.encode(),
        )
        return bool(res)
    except Exception:
        STATS.bump("errors")
        return False


# ---------------------------------------------------------------------------
# Idempotency (used by approve/reject in Section 5)
# ---------------------------------------------------------------------------

def claim_idempotency(action: str, request_id: str, ttl: int = 86400) -> bool:
    """True if this (action, request_id) is being seen for the first time.

    Returns True when Redis is unavailable: an unreachable cache must not block
    a human's approve/reject. That trades exactly-once for at-least-once during
    an outage, which is the right way round for an operation a person is
    waiting on.
    """
    c = _get_client()
    if c is None:
        return True
    try:
        return bool(c.set(f"idem:{action}:{request_id}", b"1", nx=True, ex=ttl))
    except Exception:
        STATS.bump("errors")
        return True


def health() -> dict:
    c = _get_client()
    return {
        "enabled": enabled(),
        "connected": c is not None,
        "url": _redis_url(),
        **STATS.snapshot(),
    }
