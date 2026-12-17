"""Operational hardening for the CookiX HTTP server.

The embedded library is the primary, trusted interface. The moment CookiX is
exposed over HTTP it needs the controls any production service does, so this
module adds them as **opt-in** layers (all default to off, so the demo UI and the
existing test suite keep working unchanged):

* **Authentication** — an optional API key (``Authorization: Bearer <key>`` or
  ``X-API-Key``), compared in constant time. When set, the data endpoints require it.
* **Rate limiting** — a fixed-window per-client limiter (keyed by API key, else
  client host) returning ``429`` with ``Retry-After``.
* **Resource limits** — a request body-size cap (``413``) and clamps on ``k`` and
  ``max_hops`` so a single query cannot ask the engine to do unbounded work.
* **Read-only mode** — reject all mutations with ``403`` for serving a frozen DB.
* **Observability** — structured JSON request logs, Prometheus-format ``/metrics``,
  and ``/healthz`` / ``/readyz`` probes.

Everything here is standard-library + Starlette (already a FastAPI dependency);
no new packages, no `prometheus_client`, so it ships with `cookix[server]` as-is.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger("cookix.server")


# Role hierarchy for API keys: a higher rank implies every lower capability.
ROLE_RANK = {"read": 0, "write": 1, "admin": 2}


@dataclass
class ServerConfig:
    """Operational policy for the HTTP server. All protections default to off."""

    api_key: str | None = None       # shorthand: a single admin key
    api_keys: dict[str, str] = field(default_factory=dict)  # key -> role
    api_key_tenants: dict[str, str] = field(default_factory=dict)  # key -> tenant
    rate_limit_rpm: int = 0          # requests/minute/client; 0 disables
    max_body_bytes: int = 1_000_000  # 1 MB request-body cap
    max_k: int = 100                 # upper bound on retrieval k
    max_hops_limit: int = 8          # upper bound on traversal depth
    read_only: bool = False          # reject mutations
    enable_metrics: bool = True
    metrics_auth: bool = False       # require auth on /metrics and /api/info
    redis_url: str | None = None     # share rate-limit counts across processes
    otel_endpoint: str | None = None  # OTLP/HTTP traces endpoint; off when unset
    allow_insecure: bool = False     # permit binding a public iface without auth

    @classmethod
    def from_env(cls) -> ServerConfig:
        """Build config from ``COOKIX_*`` environment variables."""
        def _int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            return int(raw) if raw and raw.isdigit() else default

        # COOKIX_API_KEYS = "key1:write,key2:read,key3:admin"
        # or, for multi-tenant deployments, "key1:write:acme,key2:read:globex"
        keys: dict[str, str] = {}
        tenants: dict[str, str] = {}
        for pair in (os.environ.get("COOKIX_API_KEYS") or "").split(","):
            pair = pair.strip()
            if ":" not in pair:
                continue
            parts = [p.strip() for p in pair.split(":")]
            if len(parts) >= 3 and parts[-2] in ROLE_RANK:
                # key:role:tenant — the key itself may contain colons, so the
                # role and tenant are taken from the right.
                key, role, tenant = ":".join(parts[:-2]), parts[-2], parts[-1]
                if key and tenant:
                    keys[key] = role
                    tenants[key] = tenant
            elif parts[-1] in ROLE_RANK:
                key = ":".join(parts[:-1])
                if key:
                    keys[key] = parts[-1]

        return cls(
            redis_url=os.environ.get("COOKIX_REDIS_URL") or None,
            otel_endpoint=os.environ.get("COOKIX_OTEL_ENDPOINT") or None,
            api_key_tenants=tenants,
            api_key=os.environ.get("COOKIX_API_KEY") or None,
            api_keys=keys,
            rate_limit_rpm=_int("COOKIX_RATE_LIMIT_RPM", 0),
            max_body_bytes=_int("COOKIX_MAX_BODY_BYTES", 1_000_000),
            max_k=_int("COOKIX_MAX_K", 100),
            max_hops_limit=_int("COOKIX_MAX_HOPS", 8),
            read_only=os.environ.get("COOKIX_READ_ONLY", "").lower() in ("1", "true", "yes"),
            enable_metrics=os.environ.get("COOKIX_METRICS", "1").lower() not in ("0", "false"),
            metrics_auth=os.environ.get("COOKIX_METRICS_AUTH", "").lower()
            in ("1", "true", "yes"),
            allow_insecure=os.environ.get("COOKIX_ALLOW_INSECURE", "").lower()
            in ("1", "true", "yes"),
        )

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key or self.api_keys)

    def _effective_keys(self) -> dict[str, str]:
        keys = dict(self.api_keys)
        if self.api_key:
            keys.setdefault(self.api_key, "admin")
        return keys

    def role_for(self, provided: str | None) -> str | None:
        """Resolve a presented key to its role, or ``None`` if it is invalid.

        When auth is disabled, every request is treated as ``admin``. The match is
        constant-time and checks every configured key (no early-out on length).
        """
        if not self.auth_enabled:
            return "admin"
        matched: str | None = None
        for key, role in self._effective_keys().items():
            if hmac.compare_digest(provided or "", key):
                matched = role
        return matched

    def tenant_for(self, provided: str | None) -> str | None:
        """Resolve a presented key to its tenant, or ``None`` for single-tenant.

        Constant-time for the same reason :meth:`role_for` is: the comparison
        result must not leak which key was close. A key with no tenant configured
        returns ``None`` and gets the default database, so adding tenants to some
        keys does not silently relocate the others.
        """
        if not self.api_key_tenants:
            return None
        matched: str | None = None
        for key, tenant in self.api_key_tenants.items():
            if hmac.compare_digest(provided or "", key):
                matched = tenant
        return matched

    @property
    def multi_tenant(self) -> bool:
        return bool(self.api_key_tenants)

    def has_role(self, provided: str | None, required: str) -> bool:
        role = self.role_for(provided)
        if role is None:
            return False
        return ROLE_RANK[role] >= ROLE_RANK[required]


# --------------------------------------------------------------------------- #
# Metrics registry (Prometheus text exposition, no external dependency)
# --------------------------------------------------------------------------- #
@dataclass
class Metrics:
    _lock: threading.Lock = field(default_factory=threading.Lock)
    requests: dict[tuple[str, int], int] = field(default_factory=lambda: defaultdict(int))
    latency_sum_ms: float = 0.0
    latency_count: int = 0
    rate_limited: int = 0
    auth_failures: int = 0

    def observe(self, path: str, status: int, elapsed_ms: float) -> None:
        with self._lock:
            self.requests[(path, status)] += 1
            self.latency_sum_ms += elapsed_ms
            self.latency_count += 1

    def inc_rate_limited(self) -> None:
        with self._lock:
            self.rate_limited += 1

    def inc_auth_failure(self) -> None:
        with self._lock:
            self.auth_failures += 1

    def render_prometheus(self) -> str:
        with self._lock:
            lines = [
                "# HELP cookix_requests_total HTTP requests by path and status.",
                "# TYPE cookix_requests_total counter",
            ]
            for (path, status), count in sorted(self.requests.items()):
                safe = path.replace('"', "")
                lines.append(
                    f'cookix_requests_total{{path="{safe}",status="{status}"}} {count}'
                )
            avg = (self.latency_sum_ms / self.latency_count) if self.latency_count else 0.0
            lines += [
                "# HELP cookix_request_latency_ms_avg Mean request latency (ms).",
                "# TYPE cookix_request_latency_ms_avg gauge",
                f"cookix_request_latency_ms_avg {avg:.4f}",
                "# HELP cookix_rate_limited_total Requests rejected by the rate limiter.",
                "# TYPE cookix_rate_limited_total counter",
                f"cookix_rate_limited_total {self.rate_limited}",
                "# HELP cookix_auth_failures_total Requests rejected for bad credentials.",
                "# TYPE cookix_auth_failures_total counter",
                f"cookix_auth_failures_total {self.auth_failures}",
            ]
            return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Fixed-window rate limiter
# --------------------------------------------------------------------------- #
class CounterStore(ABC):
    """Where a rate limiter keeps its per-window counts.

    Split out because the limit means different things depending on where the
    count lives. In one process an in-memory dict is exactly right. Behind
    ``uvicorn --workers 4`` it is not: each worker keeps its own dict, so a
    configured 600/min is really 2400/min and the limit silently stops being the
    limit. A shared store makes the number mean what it says.
    """

    @abstractmethod
    def incr(self, key: str, window: int, ttl: int) -> int:
        """Increment the count for ``key`` in ``window`` and return the new value.

        Must be atomic: two concurrent callers must not both read the same value
        and both write value+1, or the limit leaks by the number of racers.
        """


class MemoryCounterStore(CounterStore):
    """Process-local counts. Correct for a single process; see :class:`CounterStore`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, int], int] = {}

    def incr(self, key: str, window: int, ttl: int) -> int:
        with self._lock:
            # Drop windows that can no longer be consulted, so a long-lived
            # server does not accumulate one entry per client per minute forever.
            if len(self._counts) > 10_000:
                self._counts = {
                    k: v for k, v in self._counts.items() if k[1] >= window
                }
            new = self._counts.get((key, window), 0) + 1
            self._counts[(key, window)] = new
            return new


class RedisCounterStore(CounterStore):
    """Counts shared across processes and hosts, via Redis ``INCR``.

    ``INCR`` is atomic server-side, which is the property the contract needs —
    the increment and the read are one operation, so concurrent workers cannot
    both see the pre-increment value. The key carries the window, so expiry is
    just a TTL and no sweeping is required.

    Requires ``pip install "cookix[redis]"``; ``client`` is injectable so the
    logic is testable without a server (as with the LLM extractor and linker).
    """

    def __init__(self, url: str = "redis://localhost:6379/0",
                 client: object | None = None, prefix: str = "cookix:rl:") -> None:
        self.prefix = prefix
        if client is not None:
            self._redis = client
        else:  # pragma: no cover - needs the optional dep + a server
            try:
                import redis
            except ImportError as exc:
                raise ImportError(
                    'RedisCounterStore requires redis-py. '
                    'Install with: pip install "cookix[redis]"'
                ) from exc
            self._redis = redis.Redis.from_url(url)

    def incr(self, key: str, window: int, ttl: int) -> int:
        full = f"{self.prefix}{key}:{window}"
        count = int(self._redis.incr(full))  # type: ignore[attr-defined]
        if count == 1:
            # First hit in this window: set the TTL so the key cleans itself up.
            self._redis.expire(full, ttl)  # type: ignore[attr-defined]
        return count


class RateLimiter:
    """Per-client fixed-window limiter: ``limit`` requests per 60-second window.

    Pass a ``store`` to share counts across processes; the default keeps them in
    this process, which under multiple workers means the effective limit is the
    configured one times the worker count.
    """

    WINDOW = 60

    def __init__(self, limit_per_minute: int, store: CounterStore | None = None) -> None:
        self.limit = limit_per_minute
        self.store = store or MemoryCounterStore()

    def check(self, client: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``."""
        if self.limit <= 0:
            return True, 0
        now = int(time.time())
        window = now - (now % self.WINDOW)
        retry_after = self.WINDOW - (now % self.WINDOW)
        # Count first, then compare: incrementing past the limit is harmless and
        # keeps the store contract to a single atomic operation, which is what
        # makes a shared backend safe under concurrency.
        count = self.store.incr(client, window, ttl=self.WINDOW * 2)
        if count > self.limit:
            return False, retry_after
        return True, 0


# --------------------------------------------------------------------------- #
# Helpers used by the app
# --------------------------------------------------------------------------- #
def check_api_key(provided: str | None, expected: str | None) -> bool:
    """Constant-time API-key comparison; ``True`` when auth is disabled."""
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


def extract_key(headers) -> str | None:
    """Pull a bearer token or ``X-API-Key`` from request headers."""
    auth = headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return headers.get("x-api-key")


def log_request(method: str, path: str, status: int, elapsed_ms: float, client: str) -> None:
    """Emit a structured (JSON) access log line."""
    logger.info(json.dumps({
        "event": "request",
        "method": method,
        "path": path,
        "status": status,
        "ms": round(elapsed_ms, 2),
        "client": client,
    }))
