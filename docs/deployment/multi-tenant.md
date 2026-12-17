# Multi-tenant deployment

A worked deployment for the Phase 16 gate. Every setting here is one CookiX
actually reads; nothing is aspirational.

## Isolation model

Tenants get **separate databases**, not filtered views of a shared one.

That is a deliberate choice. A filter is a promise that every query path
remembers to apply it, and the cost of forgetting once is a cross-tenant leak.
Separate databases make the leak unrepresentable: a request never holds a handle
to another tenant's graph, so there is no code path to audit and no filter to
forget.

```python
import cookix
from cookix.server import ServerConfig, create_app

def tenant_db(tenant: str):
    # One durable store per tenant. Sharded also works: pass shards=N.
    return cookix.connect(f"/data/tenants/{tenant}", backend="durable")

app = create_app(
    cookix.connect("/data/default", backend="durable"),
    ServerConfig.from_env(),
    tenant_db=tenant_db,
)
```

Keys map to tenants in one variable:

```bash
COOKIX_API_KEYS="acme-key-1:write:acme,globex-key-1:read:globex,ops-key:admin"
```

`ops-key` has no tenant, so it uses the default database. That matters for
migration: adding tenants to some keys does not silently relocate the others.

**Rotate a tenant's key** by adding the new one and removing the old in a single
update of `COOKIX_API_KEYS`, then restarting. Keys are compared in constant time
across the whole set, so the number of keys does not leak through timing.

## Environment

| Variable | Purpose |
|---|---|
| `COOKIX_API_KEYS` | `key:role[:tenant]`, comma-separated. Roles: `read` < `write` < `admin` |
| `COOKIX_RATE_LIMIT_RPM` | requests/minute/client; `0` disables |
| `COOKIX_REDIS_URL` | **share rate-limit counts across workers** — see below |
| `COOKIX_OTEL_ENDPOINT` | OTLP/HTTP traces endpoint; tracing off when unset |
| `COOKIX_READ_ONLY` | reject all mutations |
| `COOKIX_MAX_BODY_BYTES` | request-body cap (413 beyond it) |
| `COOKIX_MAX_K`, `COOKIX_MAX_HOPS` | clamp per-request work |
| `COOKIX_ALLOW_INSECURE` | permit a non-loopback bind without auth. Don't. |

## Multiple workers: set `COOKIX_REDIS_URL`

Rate-limit counts default to process-local. Behind `uvicorn --workers 4` that
means each worker enforces the limit **separately**, so a configured 600/min is
really 2400/min — and nothing warns you.

```bash
pip install "cookix[redis,server]"
COOKIX_REDIS_URL=redis://cache:6379/0 \
COOKIX_RATE_LIMIT_RPM=600 \
  uvicorn cookix.server:app --workers 4
```

With a shared store the number means what it says. Counting uses Redis `INCR`,
which is atomic server-side, so concurrent workers cannot both observe the
pre-increment value.

## TLS

CookiX does not terminate TLS. Run it on loopback behind a reverse proxy — that
keeps certificate handling, renewal and cipher policy in software built for it.

### Caddy (automatic certificates)

```caddyfile
cookix.example.com {
    encode gzip
    reverse_proxy 127.0.0.1:8000 {
        header_up X-Forwarded-For {remote_host}
    }
    request_body {
        max_size 1MB          # match COOKIX_MAX_BODY_BYTES
    }
}
```

### nginx

```nginx
server {
    listen 443 ssl http2;
    server_name cookix.example.com;

    ssl_certificate     /etc/letsencrypt/live/cookix.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/cookix.example.com/privkey.pem;
    ssl_protocols       TLSv1.2 TLSv1.3;
    ssl_prefer_server_ciphers off;

    client_max_body_size 1m;          # match COOKIX_MAX_BODY_BYTES

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 60s;
    }
}
```

Bind CookiX itself to loopback only:

```bash
cookix serve --host 127.0.0.1 --port 8000
```

`serve` refuses a non-loopback bind without auth anyway, which is the default
worth keeping.

**Client identity behind a proxy.** Rate limiting keys on the API key when one is
presented, falling back to the socket peer — which behind a proxy is the proxy.
So with a proxy in front, **require auth**, or every client shares one bucket.

## Pen-test checklist

What to actually try. Each line is a check that has an expected result, not a
reassurance.

| Check | Expected |
|---|---|
| Data endpoint with no key, auth enabled | `401` |
| `read` key on `/api/insert` | `403` |
| Another tenant's object id via `anchor` | empty results, not data |
| Another tenant's object in `/api/graph` | absent |
| Body larger than `COOKIX_MAX_BODY_BYTES` | `413`, before the body is read |
| `k=10^9` / `max_hops=10^9` | clamped, not honoured |
| Requests past `COOKIX_RATE_LIMIT_RPM` | `429` with `Retry-After` |
| Same, across 4 workers with no `COOKIX_REDIS_URL` | limit multiplied — misconfiguration |
| Mutation with `COOKIX_READ_ONLY=1` | `403` |
| Non-loopback bind, no auth, no `--insecure` | refuses to start |
| Timing of a wrong key vs a near-correct one | indistinguishable |
| `/metrics` reachable from outside | should be proxied off or firewalled |

The first ten are covered by the automated suite
(`tests/test_server_security.py`, `tests/test_server_roles.py`,
`tests/test_server_tenants.py`).

## What this deployment does not give you

- **An external security review.** The gate asks for one, and it cannot be
  self-served — by anyone, including the tool that wrote this file. The checklist
  above is a starting point for a reviewer, not a substitute for one.
- **Distributed rate limiting without Redis.** There is no gossip fallback; the
  memory store is honest about being process-local.
- **Per-tenant quotas or usage accounting.** Rate limits are per client key, not
  per tenant, and there is no billing surface.
- **Tenant deletion / export.** Removing a tenant means removing its database
  directory yourself. There is no GDPR erasure workflow.
