from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from cookix.demos import umbrella_db  # noqa: E402
from cookix.server import ServerConfig, create_app  # noqa: E402
from cookix.server.security import RateLimiter, check_api_key  # noqa: E402


# --------------------------------------------------------------------------- #
# Unit: primitives
# --------------------------------------------------------------------------- #
def test_api_key_check_is_permissive_when_unset():
    assert check_api_key(None, None) is True
    assert check_api_key("anything", None) is True


def test_api_key_check_requires_exact_match():
    assert check_api_key("secret", "secret") is True
    assert check_api_key("wrong", "secret") is False
    assert check_api_key(None, "secret") is False


def test_rate_limiter_blocks_after_limit():
    rl = RateLimiter(limit_per_minute=2)
    assert rl.check("c")[0] is True
    assert rl.check("c")[0] is True
    allowed, retry = rl.check("c")
    assert allowed is False and 0 < retry <= 60
    # A different client has its own budget.
    assert rl.check("other")[0] is True


# --------------------------------------------------------------------------- #
# Integration: auth
# --------------------------------------------------------------------------- #
def test_open_server_allows_data_endpoints():
    client = TestClient(create_app(umbrella_db()))
    assert client.get("/api/graph").status_code == 200


def test_auth_required_when_key_set():
    client = TestClient(create_app(umbrella_db(), ServerConfig(api_key="s3cret")))
    assert client.get("/api/graph").status_code == 401
    ok = client.get("/api/graph", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    ok2 = client.get("/api/graph", headers={"X-API-Key": "s3cret"})
    assert ok2.status_code == 200
    assert client.get("/api/graph", headers={"X-API-Key": "nope"}).status_code == 401


def test_health_and_metrics_need_no_auth():
    client = TestClient(create_app(umbrella_db(), ServerConfig(api_key="s3cret")))
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").json()["status"] == "ready"
    assert client.get("/metrics").status_code == 200


# --------------------------------------------------------------------------- #
# Integration: limits, read-only, metrics
# --------------------------------------------------------------------------- #
def test_read_only_rejects_inserts():
    client = TestClient(create_app(umbrella_db(), ServerConfig(read_only=True)))
    r = client.post("/api/insert", json={"_id": "x", "content": "x"})
    assert r.status_code == 403


def test_body_size_limit():
    client = TestClient(create_app(umbrella_db(), ServerConfig(max_body_bytes=10)))
    r = client.post("/api/query", json={"query": "what prevents rain?" * 50})
    assert r.status_code == 413


def test_k_is_clamped_to_max():
    client = TestClient(create_app(umbrella_db(), ServerConfig(max_k=3)))
    r = client.post("/api/query", json={"anchor": "umbrella", "mode": "graph", "k": 9999})
    assert r.status_code == 200
    assert len(r.json()["results"]) <= 3


def test_rate_limit_returns_429():
    client = TestClient(create_app(umbrella_db(), ServerConfig(rate_limit_rpm=2)))
    codes = [client.get("/healthz").status_code for _ in range(4)]
    assert 429 in codes


def test_metrics_report_request_counts():
    client = TestClient(create_app(umbrella_db()))
    client.get("/api/graph")
    body = client.get("/metrics").text
    assert "cookix_requests_total" in body
    assert "cookix_request_latency_ms_avg" in body


def test_invalid_document_is_rejected():
    client = TestClient(create_app(umbrella_db()))
    r = client.post("/api/insert", json={"document": "not-an-object"})
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# Rate-limit counter stores. The limit only means what it says if the count is
# shared: behind `uvicorn --workers 4` a process-local dict turns a configured
# 600/min into 2400/min, silently.
# --------------------------------------------------------------------------- #
def test_memory_store_counts_per_client_and_window():
    from cookix.server.security import MemoryCounterStore

    store = MemoryCounterStore()
    assert store.incr("a", window=60, ttl=120) == 1
    assert store.incr("a", window=60, ttl=120) == 2
    assert store.incr("b", window=60, ttl=120) == 1, "clients must not share a count"
    assert store.incr("a", window=120, ttl=120) == 1, "a new window resets"


def test_memory_store_is_atomic_under_threads():
    """Concurrent increments must not lose counts, or the limit leaks."""
    import threading

    from cookix.server.security import MemoryCounterStore

    store = MemoryCounterStore()
    seen: list[int] = []
    lock = threading.Lock()

    def hit():
        for _ in range(50):
            v = store.incr("shared", window=60, ttl=120)
            with lock:
                seen.append(v)

    threads = [threading.Thread(target=hit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # 8 threads x 50 increments must produce exactly the values 1..400, once each.
    assert sorted(seen) == list(range(1, 401))


def test_limiter_shares_a_store_across_instances():
    """Two 'workers' with one store must enforce one combined limit."""
    from cookix.server.security import MemoryCounterStore, RateLimiter

    store = MemoryCounterStore()
    worker_a = RateLimiter(3, store=store)
    worker_b = RateLimiter(3, store=store)
    assert worker_a.check("c")[0] is True
    assert worker_b.check("c")[0] is True
    assert worker_a.check("c")[0] is True
    # Fourth request against a limit of 3, whichever worker sees it.
    allowed, retry = worker_b.check("c")
    assert allowed is False
    assert 0 < retry <= 60


def test_separate_stores_do_not_share_a_limit():
    """The failure mode this exists to prevent, made explicit."""
    from cookix.server.security import RateLimiter

    a, b = RateLimiter(1), RateLimiter(1)   # independent default stores
    assert a.check("c")[0] is True
    assert b.check("c")[0] is True          # b has its own count: limit doubled
    assert a.check("c")[0] is False


def test_redis_store_uses_atomic_incr_and_sets_a_ttl():
    """Logic is testable without a Redis server, via an injected client."""
    from cookix.server.security import RedisCounterStore

    class FakeRedis:
        def __init__(self):
            self.counts: dict[str, int] = {}
            self.expires: dict[str, int] = {}

        def incr(self, key):
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key]

        def expire(self, key, ttl):
            self.expires[key] = ttl

    fake = FakeRedis()
    store = RedisCounterStore(client=fake, prefix="p:")
    assert store.incr("client", window=60, ttl=120) == 1
    assert store.incr("client", window=60, ttl=120) == 2
    assert "p:client:60" in fake.counts
    # The TTL is set once, on the first hit of the window — not on every request.
    assert fake.expires == {"p:client:60": 120}


# --------------------------------------------------------------------------- #
# Tracing. The requirement is that it never affects serving: telemetry is
# optional, and a broken collector must not turn into failed requests.
# --------------------------------------------------------------------------- #
def test_tracing_is_off_by_default_and_spans_are_safe_to_use():
    from cookix.server.tracing import NoopTracer, get_tracer

    tracer = get_tracer(None)
    assert isinstance(tracer, NoopTracer)
    assert tracer.enabled is False
    # A no-op span must accept everything a real one does, so call sites need no
    # conditionals.
    with tracer.span("x", a=1, b="two") as sp:
        sp.set_attribute("c", 3)
        sp.set_status("ok")
        sp.record_exception(ValueError("ignored"))


def test_tracing_falls_back_to_noop_when_the_dependency_is_missing(monkeypatch):
    """A configured endpoint with no OpenTelemetry installed must not raise."""
    import builtins

    from cookix.server.tracing import NoopTracer, get_tracer

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("opentelemetry"):
            raise ImportError("blocked for the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    tracer = get_tracer("http://collector:4318/v1/traces")
    assert isinstance(tracer, NoopTracer), "a missing dep must degrade, not fail"


def test_a_traced_span_propagates_the_exception_it_records():
    """Recording must not swallow — an error has to keep travelling."""
    from cookix.server.tracing import OtelTracer

    class FakeSpan:
        def __init__(self):
            self.recorded: list[BaseException] = []
            self.attrs: dict = {}

        def set_attribute(self, k, v):
            self.attrs[k] = v

        def record_exception(self, exc):
            self.recorded.append(exc)

    class FakeTracer:
        def __init__(self):
            self.span_obj = FakeSpan()

        def start_as_current_span(self, name):
            from contextlib import contextmanager

            @contextmanager
            def cm():
                yield self.span_obj
            return cm()

    fake = FakeTracer()
    tracer = OtelTracer(fake)
    with pytest.raises(ValueError):
        with tracer.span("op", k=1):
            raise ValueError("boom")
    assert fake.span_obj.attrs == {"k": 1}
    assert len(fake.span_obj.recorded) == 1


# --------------------------------------------------------------------------- #
# Hardening: streamed body cap, rate-limit keying, trace clamps, metrics auth
# --------------------------------------------------------------------------- #
def _chunks(total: int, size: int = 64):
    """A request body with no Content-Length (sent chunked)."""
    sent = 0
    while sent < total:
        n = min(size, total - sent)
        yield b" " * n
        sent += n


def test_chunked_body_over_cap_is_rejected_with_413():
    client = TestClient(create_app(umbrella_db(), ServerConfig(max_body_bytes=100)))
    r = client.post(
        "/api/query",
        content=_chunks(5000),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 413


def test_chunked_body_under_cap_still_works():
    client = TestClient(create_app(umbrella_db(), ServerConfig(max_body_bytes=10_000)))

    def body():
        yield b'{"anchor": "umbrella",'
        yield b' "mode": "graph"}'

    r = client.post("/api/query", content=body(), headers={"Content-Type": "application/json"})
    assert r.status_code == 200


def test_rotating_fake_keys_share_the_per_ip_rate_limit():
    cfg = ServerConfig(api_key="s3cret", rate_limit_rpm=3)
    client = TestClient(create_app(umbrella_db(), cfg))
    codes = [
        client.get("/healthz", headers={"X-API-Key": f"{i:04d}-fake-key"}).status_code
        for i in range(6)
    ]
    assert 429 in codes


def test_rate_limit_without_auth_ignores_presented_keys():
    client = TestClient(create_app(umbrella_db(), ServerConfig(rate_limit_rpm=3)))
    codes = [
        client.get("/healthz", headers={"X-API-Key": f"{i}-anything"}).status_code
        for i in range(6)
    ]
    assert 429 in codes


def test_valid_keys_get_their_own_rate_budget():
    cfg = ServerConfig(api_keys={"key-aaaa-one": "read", "key-bbbb-two": "read"}, rate_limit_rpm=2)
    client = TestClient(create_app(umbrella_db(), cfg))
    a = [client.get("/healthz", headers={"X-API-Key": "key-aaaa-one"}).status_code for _ in range(3)]
    assert a[-1] == 429
    # A different valid key is a different client, so it still has budget.
    assert client.get("/healthz", headers={"X-API-Key": "key-bbbb-two"}).status_code == 200


def test_sheaf_trace_rejects_oversized_relation_chain():
    client = TestClient(create_app(umbrella_db(), ServerConfig(max_hops_limit=4)))
    r = client.post(
        "/api/sheaf/trace",
        json={"anchor": "umbrella", "relation_chain": ["prevents"] * 5000},
    )
    assert r.status_code == 422


def test_sheaf_trace_accepts_chain_within_limit():
    client = TestClient(create_app(umbrella_db(), ServerConfig(max_hops_limit=4)))
    r = client.post(
        "/api/sheaf/trace",
        json={"anchor": "umbrella", "relation_chain": ["prevents"] * 2},
    )
    assert r.status_code == 200


def test_sheaf_trace_rejects_malformed_chain_and_params():
    client = TestClient(create_app(umbrella_db()))
    assert client.post(
        "/api/sheaf/trace", json={"anchor": "umbrella", "relation_chain": "prevents"}
    ).status_code == 422
    assert client.post(
        "/api/sheaf/trace", json={"anchor": "umbrella", "relation_chain": [1, 2]}
    ).status_code == 422
    assert client.post(
        "/api/sheaf/trace", json={"anchor": "umbrella", "k": "lots"}
    ).status_code == 422


def test_sheaf_trace_clamps_k_and_max_hops(monkeypatch):
    db = umbrella_db()
    seen: dict = {}
    real = db.query

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(db, "query", spy)
    cfg = ServerConfig(max_k=3, max_hops_limit=2)
    client = TestClient(create_app(db, cfg))
    r = client.post(
        "/api/sheaf/trace",
        json={"anchor": "umbrella", "target": "dry", "k": 10**9, "max_hops": 10**9},
    )
    assert r.status_code == 200
    assert seen["k"] <= 3 and seen["max_hops"] <= 2


def test_metrics_and_info_open_by_default_even_with_auth():
    client = TestClient(create_app(umbrella_db(), ServerConfig(api_key="s3cret")))
    assert client.get("/metrics").status_code == 200
    assert client.get("/api/info").status_code == 200


def test_metrics_auth_protects_metrics_and_info():
    cfg = ServerConfig(api_key="s3cret", metrics_auth=True)
    client = TestClient(create_app(umbrella_db(), cfg))
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/info").status_code == 401
    h = {"Authorization": "Bearer s3cret"}
    assert client.get("/metrics", headers=h).status_code == 200
    assert client.get("/api/info", headers=h).status_code == 200
    # Probes stay open for orchestrators.
    assert client.get("/healthz").status_code == 200


def test_metrics_auth_env_var(monkeypatch):
    monkeypatch.delenv("COOKIX_METRICS_AUTH", raising=False)
    assert ServerConfig.from_env().metrics_auth is False
    monkeypatch.setenv("COOKIX_METRICS_AUTH", "1")
    assert ServerConfig.from_env().metrics_auth is True
