"""HTTP server for CookiX: the substrate for non-Python clients and the UI.

The embedded library (``import cookix``) is the primary interface. This module
exposes the same operations over HTTP so a browser, or a non-Python service,
can talk to a CookiX database. It also serves the reasoning-path explorer UI,
which is the feature a vector database cannot offer: every answer comes with
the *path* that justifies it, rendered as an interactive graph.

Run with ``cookix serve`` (see :mod:`cookix.cli`).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..database import Database
from ..engine import RetrievalMode
from ..model import QueryResult
from .security import (
    Metrics,
    RateLimiter,
    ServerConfig,
    extract_key,
    log_request,
)
from .tracing import get_tracer

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}

_STATIC_DIR = Path(__file__).parent / "static"


class _BodyLimitMiddleware:
    """Cap the request body by the bytes actually received, not by a header.

    ``Content-Length`` is only a hint (and absent on chunked uploads), so the cap
    is enforced on the streamed byte count; a declared oversize length is still
    rejected up front without reading anything.
    """

    def __init__(self, app: Any, max_bytes: int, on_reject: Callable[[str], None]) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.on_reject = on_reject

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False
        cut_off = False

        async def _send(message: Any) -> None:
            nonlocal started
            if cut_off:  # we already answered 413; discard whatever the app says next
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        async def _reject() -> None:
            nonlocal started
            self.on_reject(scope.get("path", ""))
            body = b"request body too large"
            started = True
            await send({"type": "http.response.start", "status": 413, "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                (b"connection", b"close"),
            ]})
            await send({"type": "http.response.body", "body": body})

        declared = dict(scope.get("headers") or []).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await _reject()
            return

        seen = 0

        async def _receive() -> Any:
            nonlocal seen, cut_off
            if cut_off:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    # The framework turns exceptions raised while reading the body
                    # into a 400, so answer here and tell the app the client is gone.
                    if not started:
                        await _reject()
                    cut_off = True
                    return {"type": "http.disconnect"}
            return message

        await self.app(scope, _receive, _send)


def _serialize_graph(db: Database) -> dict[str, Any]:
    """Whole-database graph for visualization: nodes + typed directed edges."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for obj_id in db.storage.all_ids():
        obj = db.storage.get(obj_id)
        nodes.append({"id": obj_id, "label": obj_id, "content": obj.content if obj else ""})
        for edge in db.storage.out_edges(obj_id):
            edges.append(
                {
                    "source": obj_id,
                    "target": edge.target,
                    "relation": edge.relation,
                    "weight": edge.weight,
                }
            )
    # Include dangling edge targets as light placeholder nodes so the graph
    # renders even when an edge points at an object that was never inserted.
    known = {n["id"] for n in nodes}
    for e in edges:
        if e["target"] not in known:
            nodes.append({"id": e["target"], "label": e["target"], "content": "", "dangling": True})
            known.add(e["target"])
    return {"nodes": nodes, "edges": edges}


def _sheaf_stalk(db: Database, obj_id: str, dim: int) -> Any:
    """The object's sheaf stalk at ``dim`` (its own if it matches, else default)."""
    from .. import sheaf

    obj = db.storage.get(obj_id)
    if obj is not None and obj.sheaf_stalk is not None and obj.sheaf_stalk.shape[0] == dim:
        return obj.sheaf_stalk
    return sheaf.default_stalk(obj_id, dim)


def _serialize_sheaf(db: Database, dim: int = 3) -> dict[str, Any]:
    """The sheaf as 3D geometry: each object's stalk is a unit vector on the sphere.

    At ``dim=3`` the restriction maps are 3x3 orthogonal matrices (rotations),
    so the whole sheaf is directly visualizable: objects are points on the unit
    sphere and relations rotate them. This is a *visualizable instance* of the
    same construction the engine runs at its configured ``sheaf_dim``.
    """
    nodes = []
    seen = set()
    edges = _serialize_graph(db)["edges"]
    for obj_id in db.storage.all_ids():
        nodes.append({"id": obj_id, "stalk": _sheaf_stalk(db, obj_id, dim).tolist()})
        seen.add(obj_id)
    for e in edges:
        if e["target"] not in seen:
            nodes.append({"id": e["target"], "stalk": _sheaf_stalk(db, e["target"], dim).tolist()})
            seen.add(e["target"])
    return {"dim": dim, "nodes": nodes, "edges": edges}


def _serialize_result(r: QueryResult) -> dict[str, Any]:
    return {
        "object_id": r.object_id,
        "content": r.content,
        "score": r.score,
        "hops": r.hops,
        "explain": r.explain(),
        "components": r.components,
        "path": [
            {"source": s.source, "relation": s.relation, "target": s.target, "weight": s.weight}
            for s in r.path
        ],
    }


def create_app(
    db: Database,
    config: ServerConfig | None = None,
    tenant_db: Callable[[str], Database] | None = None,
) -> Any:
    """Build a FastAPI app bound to ``db``.

    Imported lazily so the core library has no hard dependency on FastAPI;
    ``cookix[server]`` installs it. Raises a helpful error if it is missing.

    ``config`` carries the operational policy (auth, rate limiting, resource
    limits, read-only, metrics). It defaults to :meth:`ServerConfig.from_env`, so
    all protections are off unless explicitly enabled — the demo UI just works.

    ``tenant_db`` turns the server multi-tenant: given a tenant name (resolved
    from the presented API key via ``COOKIX_API_KEYS="key:role:tenant"``) it
    returns that tenant's :class:`~cookix.database.Database`. Isolation is by
    *separate database*, not by filtering a shared one — there is no query path
    that could leak across tenants, because a request never holds a handle to
    another tenant's graph. Keys with no tenant configured keep using ``db``, so
    adding tenants to some keys does not relocate the others.
    """
    try:
        from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
        from fastapi.responses import FileResponse, PlainTextResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The CookiX server requires extra dependencies. Install them with:\n"
            '    pip install "cookix[server]"'
        ) from exc

    cfg = config or ServerConfig.from_env()
    metrics = Metrics()
    # A shared counter store makes the configured limit mean what it says behind
    # `uvicorn --workers N`; without one, each worker enforces it separately.
    counter_store = None
    if cfg.redis_url:
        from .security import RedisCounterStore

        counter_store = RedisCounterStore(cfg.redis_url)
    limiter = RateLimiter(cfg.rate_limit_rpm, store=counter_store)
    tracer = get_tracer(cfg.otel_endpoint)

    app = FastAPI(title="CookiX", version=_version())

    _tenant_cache: dict[str, Database] = {}

    def _db_for(provided: str | None) -> Database:
        """The database this key may see. Never another tenant's."""
        if tenant_db is None:
            return db
        tenant = cfg.tenant_for(provided)
        if tenant is None:
            return db
        existing = _tenant_cache.get(tenant)
        if existing is None:
            existing = tenant_db(tenant)
            _tenant_cache[tenant] = existing
        return existing

    def tenant_db_dep(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> Database:
        """Resolve this request's database from its API key.

        Header params rather than the raw ``Request`` for the same reason
        :func:`require` uses them: under ``from __future__ import annotations`` the
        endpoint annotations are strings, and FastAPI resolves them against module
        globals — where the lazily-imported ``Request`` does not exist, so it would
        be treated as a missing query parameter.
        """
        return _db_for(_provided_key(authorization, x_api_key))

    def _client(request: Request) -> str:
        """Identity for rate limiting.

        A presented key only earns its own bucket once it validates; anything
        else (no key, a wrong key, auth off) is limited per client IP, so
        rotating made-up keys cannot mint fresh budgets. The bucket name is a
        digest, so the access log never carries part of a real key.
        """
        key = extract_key(request.headers)
        if key and cfg.auth_enabled and cfg.role_for(key) is not None:
            return "key:" + hashlib.sha256(key.encode()).hexdigest()[:16]
        return request.client.host if request.client else "unknown"

    @app.middleware("http")
    async def _ops_middleware(request: Request, call_next):
        start = time.perf_counter()
        client = _client(request)

        # Rate limit.
        allowed, retry = limiter.check(client)
        if not allowed:
            metrics.inc_rate_limited()
            elapsed = (time.perf_counter() - start) * 1000.0
            log_request(request.method, request.url.path, 429, elapsed, client)
            metrics.observe(request.url.path, 429, elapsed)
            return PlainTextResponse(
                "rate limit exceeded", status_code=429, headers={"Retry-After": str(retry)}
            )

        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000.0
        if cfg.enable_metrics:
            metrics.observe(request.url.path, response.status_code, elapsed)
        log_request(request.method, request.url.path, response.status_code, elapsed, client)
        return response

    # Outermost, so an oversized body is cut off before anything else sees it.
    app.add_middleware(
        _BodyLimitMiddleware,
        max_bytes=cfg.max_body_bytes,
        on_reject=lambda path: metrics.observe(path, 413, 0.0),
    )

    def _provided_key(authorization: str | None, x_api_key: str | None) -> str | None:
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return x_api_key

    def require(role: str):
        """Build a dependency enforcing at least ``role`` (read < write < admin).

        Header params (not the raw Request) keep the annotation resolvable under
        ``from __future__ import annotations``.
        """
        def dep(
            authorization: str | None = Header(default=None),
            x_api_key: str | None = Header(default=None),
        ) -> None:
            if not cfg.auth_enabled:
                return
            provided = _provided_key(authorization, x_api_key)
            resolved = cfg.role_for(provided)
            if resolved is None:
                metrics.inc_auth_failure()
                raise HTTPException(status_code=401, detail="invalid or missing API key")
            if not cfg.has_role(provided, role):
                raise HTTPException(
                    status_code=403,
                    detail=f"this key has role '{resolved}'; '{role}' required",
                )

        return dep

    read_auth = [Depends(require("read"))]
    write_auth = [Depends(require("write"))]
    # Off by default (backward compatible); COOKIX_METRICS_AUTH=1 gates the two
    # endpoints that reveal object counts and the relation vocabulary.
    info_auth = read_auth if cfg.metrics_auth else []

    def _bounded_k_hops(payload: dict, default_k: int = 5) -> tuple[int, int | None]:
        """Clamp ``k`` / ``max_hops`` to the configured ceilings (422 if not integers)."""
        try:
            k = max(1, min(int(payload.get("k", default_k)), cfg.max_k))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="k must be an integer") from None
        max_hops = payload.get("max_hops")
        if max_hops is not None:
            try:
                max_hops = max(1, min(int(max_hops), cfg.max_hops_limit))
            except (TypeError, ValueError):
                raise HTTPException(status_code=422, detail="max_hops must be an integer") from None
        return k, max_hops

    @app.get("/api/info", dependencies=info_auth)
    def info() -> dict[str, Any]:
        from .. import relations
        from ..client import API_VERSION

        return {
            "name": "CookiX",
            "version": _version(),
            "api_version": API_VERSION,
            "objects": len(db),
            "modes": [m.value for m in RetrievalMode],
            "relations": relations.vocabulary(),
        }

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness probe: the process is up and serving."""
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        """Readiness probe: the database is reachable."""
        try:
            n = len(db)
        except Exception:  # pragma: no cover - defensive
            raise HTTPException(status_code=503, detail="database not ready") from None
        return {"status": "ready", "objects": n}

    @app.get("/metrics", dependencies=info_auth)
    def metrics_endpoint() -> Any:
        if not cfg.enable_metrics:
            raise HTTPException(status_code=404, detail="metrics disabled")
        return PlainTextResponse(metrics.render_prometheus())

    @app.get("/api/graph", dependencies=read_auth)
    def graph(rdb: Database = Depends(tenant_db_dep)) -> dict[str, Any]:
        return _serialize_graph(rdb)

    @app.get("/api/sheaf", dependencies=read_auth)
    def sheaf_geometry(rdb: Database = Depends(tenant_db_dep)) -> dict[str, Any]:
        """Stalks as 3D unit vectors + the edges connecting them."""
        return _serialize_sheaf(rdb, dim=3)

    @app.post("/api/sheaf/trace", dependencies=read_auth)
    def sheaf_trace(payload: dict = Body(...),
                    rdb: Database = Depends(tenant_db_dep)) -> dict[str, Any]:
        """Carry an object's stalk along a reasoning path, step by step.

        Resolves a path from ``anchor`` to ``target`` (via graph traversal, or a
        supplied ``relation_chain``), then applies each relation's restriction
        map in turn. The returned ``steps`` are the cumulative transformed
        vectors; ``residual`` is how far the carried meaning lands from the
        target's own stalk (0 = perfect composition).
        """
        from .. import sheaf

        dim = 3
        anchor = payload.get("anchor")
        target = payload.get("target")
        relation_chain = payload.get("relation_chain")

        if anchor is None:
            return {"error": "anchor is required"}

        k, max_hops = _bounded_k_hops(payload)
        if relation_chain is not None:
            if not isinstance(relation_chain, list) or not all(
                isinstance(r, str) for r in relation_chain
            ):
                raise HTTPException(
                    status_code=422, detail="relation_chain must be a list of strings"
                )
            if len(relation_chain) > cfg.max_hops_limit:
                raise HTTPException(
                    status_code=422,
                    detail=f"relation_chain longer than the {cfg.max_hops_limit}-hop limit",
                )

        if relation_chain:
            chain = list(relation_chain)
            path = []
            cur = anchor
            for r in chain:
                path.append({"source": cur, "relation": r, "target": "?"})
        else:
            results = rdb.query(anchor=anchor, target=target, mode="graph", k=k, max_hops=max_hops)
            if not results:
                return {"anchor": anchor, "target": target, "path": [], "steps": [],
                        "residual": None, "error": "no path found"}
            best = results[0]
            path = [
                {"source": s.source, "relation": s.relation, "target": s.target}
                for s in best.path
            ]
            chain = [s.relation for s in best.path]
            target = best.object_id

        v = _sheaf_stalk(rdb, anchor, dim)
        steps = [{"relation": None, "label": anchor, "vector": v.tolist()}]
        for step, r in zip(path, chain, strict=True):
            v = sheaf.restriction_map(r, dim) @ v
            steps.append({"relation": r, "label": step.get("target", "?"), "vector": v.tolist()})

        target_stalk = _sheaf_stalk(rdb, target, dim) if target else None
        residual = None
        if target_stalk is not None:
            denom = float(np.linalg.norm(target_stalk)) or 1.0
            residual = float(np.linalg.norm(v - target_stalk) / denom)

        return {
            "anchor": anchor,
            "target": target,
            "path": path,
            "steps": steps,
            "target_stalk": target_stalk.tolist() if target_stalk is not None else None,
            "residual": residual,
        }

    @app.post("/api/insert", dependencies=write_auth)
    def insert(payload: dict = Body(...),
               rdb: Database = Depends(tenant_db_dep)) -> dict[str, str]:
        if cfg.read_only:
            raise HTTPException(status_code=403, detail="server is read-only")
        document = payload.get("document", payload)
        if not isinstance(document, dict):
            raise HTTPException(status_code=422, detail="document must be an object")
        obj_id = rdb.insert(document)
        return {"id": obj_id}

    @app.post("/api/query", dependencies=read_auth)
    def query(payload: dict = Body(...),
              rdb: Database = Depends(tenant_db_dep)) -> dict[str, Any]:
        # Clamp resource-bounding parameters so one request cannot ask the engine
        # to do unbounded work.
        k, max_hops = _bounded_k_hops(payload)
        with tracer.span("cookix.query", mode=str(payload.get("mode", "reasoning")),
                         k=k, has_anchor=bool(payload.get("anchor"))) as sp:
            results = rdb.query(
                payload.get("query"),
                anchor=payload.get("anchor"),
                relation=payload.get("relation"),
                target=payload.get("target"),
                k=k,
                mode=payload.get("mode", "reasoning"),
                max_hops=max_hops,
            )
            sp.set_attribute("results", len(results))
        return {"results": [_serialize_result(r) for r in results]}

    @app.get("/")
    def index() -> Any:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/sheaf")
    def sheaf_page() -> Any:
        return FileResponse(_STATIC_DIR / "sheaf.html")

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    return app


def _version() -> str:
    from .. import __version__

    return __version__


def serve(
    db: Database | None = None,
    *,
    demo: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    config: ServerConfig | None = None,
) -> None:
    """Start the CookiX HTTP server + reasoning-path explorer UI.

    If no database is supplied, loads a named ``demo`` (default ``"umbrella"``)
    so the UI has something to show on first launch. ``config`` (or the
    ``COOKIX_*`` environment) controls auth, rate limiting and resource limits.
    """
    import logging

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            'The CookiX server requires uvicorn. Install it with: pip install "cookix[server]"'
        ) from exc

    logging.basicConfig(level=logging.INFO)  # surface the structured access logs

    cfg = config or ServerConfig.from_env()

    # Secure by default: refuse to expose an unauthenticated server on a
    # non-loopback interface unless the operator explicitly opts into it.
    if host not in _LOOPBACK and not cfg.auth_enabled and not cfg.allow_insecure:
        raise RuntimeError(
            f"refusing to bind {host} without authentication. Set an API key "
            "(COOKIX_API_KEY / --api-key) for a network-exposed server, or set "
            "COOKIX_ALLOW_INSECURE=1 to override (not recommended)."
        )

    if db is None:
        from ..demos import DEMOS

        builder = DEMOS.get(demo or "umbrella")
        db = builder() if builder else Database()

    app = create_app(db, cfg)
    uvicorn.run(app, host=host, port=port)
