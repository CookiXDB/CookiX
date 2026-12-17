# Single-node deployment

How to run CookiX as one server process with durable storage, behind a TLS
reverse proxy. Every setting below is one CookiX reads today. Items marked
**(not run)** were written from the code and docs but not executed when this
guide was written.

The example stack is [`docker-compose.yml`](../../docker-compose.yml) at the repo
root, built from the repo [`Dockerfile`](../../Dockerfile).

## What you get

- One server process, one writer, one durable store on a named volume.
- API-key auth with `read` < `write` < `admin` roles.
- A write-ahead log that is `fsync`'d before a write is acknowledged, atomic
  snapshots, and automatic recovery on start (see [RUNBOOK.md](../../RUNBOOK.md)).

## Quick start

```bash
mkdir -p secrets
python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > secrets/cookix_api_key
chmod 700 secrets && chmod 444 secrets/cookix_api_key   # uid 10001 in the container must read it
docker compose up -d --build
curl -s http://127.0.0.1:8000/readyz
```

Keep `secrets/` out of git. The key file is mounted at `/run/secrets/cookix_api_key`
and never appears in the compose file, the image or `docker inspect` output.

## Authentication

The server reads its key only from the `COOKIX_API_KEY` or `COOKIX_API_KEYS`
environment variables. There is no `*_FILE` variant, so the compose `command`
reads the secret file into `COOKIX_API_KEY` just before starting the server, and
exits if the file is missing or empty.

**The image refuses to run without a key.** The container binds `0.0.0.0`, and
`serve()` raises `RuntimeError: refusing to bind 0.0.0.0 without authentication`
unless a key is set or `COOKIX_ALLOW_INSECURE=1` is set explicitly. The
Dockerfile no longer sets that flag. Checked with a local build:

| Run | Result |
|---|---|
| `docker run cookix` (no key) | exits 1 with the error above |
| `docker run -e COOKIX_API_KEY=… cookix` | starts; `/healthz` 200; `/api/graph` 401 without the key, 200 with it |
| `docker run -e COOKIX_ALLOW_INSECURE=1 cookix` | starts, open to anyone who can reach the port |

Clients send the key as `Authorization: Bearer <key>` or `X-API-Key: <key>`.
For several keys and roles use `COOKIX_API_KEYS="key1:admin,key2:read"`; the
roles are enforced per endpoint, and a `read` key gets `403` on writes.

**Rotation:** change the key (or keys) and restart the container. Keys are
compared in constant time.

**What auth does not cover.** `/healthz`, `/readyz`, `/metrics` and `/api/info`
need no key ([SECURITY.md](../../SECURITY.md)). `/metrics` and `/api/info` expose
object counts, version and relation vocabulary. The compose file therefore sets
`COOKIX_METRICS=0`, which makes `/metrics` return 404 (checked). If you scrape
metrics, set it to `1` and block `/metrics` at the proxy from outside your
monitoring network. The key does not protect it.

## TLS

CookiX does not terminate TLS. Keep the container published on loopback
(`127.0.0.1:8000`, as in the compose file) and put a proxy in front.
[multi-tenant.md](multi-tenant.md) has Caddy and nginx examples; add a rule that
hides `/metrics`, for example in Caddy **(not run)**:

```caddyfile
cookix.example.com {
    @metrics path /metrics
    respond @metrics 404
    reverse_proxy 127.0.0.1:8000
    request_body {
        max_size 1MB
    }
}
```

Set a body limit at the proxy as well: the server's own cap checks
`Content-Length`, so a chunked request without that header bypasses it
(SECURITY.md). With a proxy in front, keep auth on, or rate limiting sees every
client as the proxy and uses one bucket.

## Storage and the data volume

The stock `cookix serve` entry point only loads an in-memory demo database, so
data would be lost on every restart. The compose `command` instead calls
`serve(db=cookix.connect('/data/cookix', backend='durable'), ...)`. `/data` is the
named volume `cookix-data`, created owned by the container user (the Dockerfile
creates and chowns `/data`).

Checked locally with the same flags as the compose service (non-root uid 10001,
read-only root filesystem, all capabilities dropped, key from a mounted file,
named volume): an inserted object was still there after `docker restart`
(`/readyz` reported `objects: 1` before and after) and `/data/cookix/wal.log`
existed. The full `docker compose up` was **not** run.

The durable backend holds the whole graph in memory and logs writes to disk, so
memory use grows with the number of objects. This guide gives no per-object
figure because none is reproduced in the repo for this setup. Measure your own
data with `cookix loadtest` (see [RUNBOOK.md](../../RUNBOOK.md)).

## Backups

`DurableBackend.backup()` writes an atomic, point-in-time snapshot file.
Do not open the data directory a second time as a *writer*: the backend's lock is
in-process only. A **read-only** handle is safe to open next to the running
server, and can write the backup (checked in one Python process: a read-only
handle on a directory with a live writer saw both objects, wrote the backup, and
`DurableBackend.restore()` rebuilt both):

```bash
mkdir -p backups && chmod 777 backups     # or chown to uid 10001
docker compose run --rm --no-deps -v "$PWD/backups:/backup" cookix \
  python -c "
from cookix.storage.durable import DurableBackend as D
D('/data/cookix', read_only=True).backup('/backup/cookix-latest.pkl')
"
```

The Python call is tested; the `docker compose run` wrapper is **(not run)**.
A read-only handle sees the store as of when it was opened. Schedule the job
(cron or a systemd timer), copy the file off the host, and test a restore
periodically.

**Restore** into a new directory, then point the service at it:

```python
from cookix.storage.durable import DurableBackend as D
D.restore('/backup/cookix-latest.pkl', '/data/cookix-restored')
```

Snapshots and the write-ahead log are `pickle` files. Only restore backups you
made yourself.

**Protect the data directory.** The checksum on the log catches corruption, not
tampering. Anyone who can write to the data directory gets code execution as the
CookiX user the next time the store loads. Make the directory (and the mounted
volume) writable only by that user, mode `0700` or `0750`, and keep backups
under the same rule.

## Upgrades

1. Take a backup (above).
2. Pull the new source, then `docker compose up -d --build`.
3. Check `/readyz` reports the object count you expect.

A build refuses to load a snapshot written in a newer format than it supports,
and older formats are migrated on load ([API_STABILITY.md](../../API_STABILITY.md)).
That means rolling back to an older image after the data has been written by a
newer one can fail. Keep the pre-upgrade backup until the new version has run
for a while. The rollback path itself has not been tested.

## Resource limits

Server-side limits, all environment variables, defaults from
`src/cookix/server/security.py`:

| Variable | Default | Effect |
|---|---|---|
| `COOKIX_RATE_LIMIT_RPM` | `0` (off) | requests per minute per client; compose sets 600 |
| `COOKIX_MAX_BODY_BYTES` | `1000000` | `413` beyond it (needs `Content-Length`) |
| `COOKIX_MAX_K` | `100` | clamps `k` per request |
| `COOKIX_MAX_HOPS` | `8` | clamps `max_hops` per request |
| `COOKIX_READ_ONLY` | off | rejects all writes |

Rate-limit counts are per process. This setup runs one process, so the number
means what it says.

Container limits in the compose file (`mem_limit: 2g`, `cpus: 2.0`,
`pids_limit: 256`) are placeholders, not measured requirements. Set the memory
ceiling from your own data size, with headroom, because the graph lives in memory.

## Not supported

- **Multi-node.** No clustering, no automatic failover, no live WAL streaming
  (README Phase 17 lists these as remaining). Rate limiting is not shared across
  replicas unless you set `COOKIX_REDIS_URL`. Read-only follower replicas exist
  (`DurableBackend(path, read_only=True)` plus `refresh()`) but are not wired into
  this compose file.
- **More than one writer on a data directory.** Do not run two server containers
  on the same volume, and do not use `uvicorn --workers N` with this store.
  `storage/lease.py` is a building block for single-writer failover on shared
  storage, not a deployed feature, and it is not consensus.
- **Multi-tenant hosting.** Tenant isolation exists in code
  (`create_app(..., tenant_db=...)`, keys as `key:role:tenant`) but this compose
  file and `cookix serve` do not set it up, and it has had no external security
  review. If you need it, start from [multi-tenant.md](multi-tenant.md) and read
  its limits section.
- **Track record.** RUNBOOK.md states that production confidence has to be earned
  through real uptime. Treat a new deployment as young: back up often and alert
  on `/readyz`.
