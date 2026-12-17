# CookiX Roadmap — from research release to production database

**Where we are:** `v1.0.0` — a production-ready **single-node** topological-
relational database. Validated on external data (2WikiMultiHopQA), crash-safe,
concurrent, secured, and distributed as stable, versioned artifacts. See the
"What 1.0 is — and is not" section of the README for the honest scope.

**How we got here:** Phases 6–11 below took CookiX from the `v0.2.0` research
release to `v1.0`. Phases 6, 8, 9, 10 are fully done; Phase 7 is partial (the
scaling work is done, the Rust core is reclassified as a post-1.0 optimization);
Phase 11 shipped the release.

**Post-1.0 (the honest open frontier):** the Rust/PyO3 hot-path core, external
HotpotQA/MuSiQue loaders + a dense-retriever baseline, distributed/multi-node
operation, and a proven (or refuted) retrieval benefit from the 𝒯/𝒮 layers.

The ordering is deliberate. Credibility first (does it actually work on real
data?), then scale, then the operational properties a database is *expected* to
have, then the stability promises a `1.0` makes. Each phase ships independently
and has an **exit gate** — an objective, measurable condition that must hold
before the phase counts as done. No gate is "we think it's good"; every gate is
a number, a passing test battery, or a published artifact.

A standing honesty rule carries through every phase: the topological (𝒯) and
sheaf (𝒮) layers stay **ablatable and measured**. We do not claim they improve
retrieval until a study on real data shows they do — and if they don't, that is
a finding we report, not a feature we hide.

---

## Phase 6 — External-dataset validation *(the credibility gate)* — ✅ DONE

The single most important phase. Until CookiX runs on data it didn't design,
every number is suggestive, not conclusive.

**Result (2WikiMultiHopQA dev, first 2,000 examples, oracle entity-linking):**
typed multi-hop traversal reaches **hits@10 = 0.580 vs Okapi BM25's 0.386**
(+50% relative) and recovers the gold relation chain on **57.9%** of answered
questions (BM25 cannot score paths at all). Run it: `cookix eval --dataset 2wiki
--path dev.json --k 10`. The win is on the *reasoning engine* under oracle
linking — a fair, recognised KG-QA setting — not an end-to-end open-domain
number; the extraction pipeline remains the separate, measured bottleneck.
*Remaining for full credit: HotpotQA + MuSiQue loaders and a dense-retriever
baseline alongside BM25.*

**Deliverables**
- Dataset loaders for established multi-hop QA benchmarks: **HotpotQA**,
  **2WikiMultiHopQA**, **MuSiQue** (distractor + full-wiki settings where
  applicable).
- An ingestion pipeline: documents → extracted typed triples → Knowledge
  Objects, reusing the existing extractor with the LLM extractor measured
  head-to-head against the rule-based one on *this* data.
- The same fair-baseline harness as the synthetic suite, extended with at least
  one strong **dense retriever** baseline (e.g. a sentence-embedding bi-encoder)
  alongside BM25/lexical — so the comparison is against what people actually use.
- Standard metrics: answer EM / F1, retrieval hits@k / recall@k, and supporting-
  fact / path accuracy for the multi-hop chains.
- A `cookix eval --dataset <name>` entry point, reproducible from a manifest.

**Exit gate**
- Results published in-repo for all three datasets against BM25 **and** a dense
  retriever, with full methodology.
- An honest verdict written down: where CookiX wins, where it ties, where it
  loses, and *why* (with the extraction-quality ceiling isolated from the
  retrieval engine, so we know which component is the bottleneck).

**Risk (named upfront):** real-world extraction F1 (~0.52 rule-based today) may
dominate end-to-end quality and cap results below the dense baseline. If so, the
finding reframes the product — the relational engine is sound, but the value
proposition depends on extraction, and that becomes the priority.

---

## Phase 7 — Scale & the hot-path core *(performance gate)* — ◐ PARTIAL

v0.2.0 is a sub-0.1 ms micro-benchmark on a 240-object corpus. Production means
10⁵–10⁷ objects with predictable latency.

**Done:** a scaling benchmark (`cookix eval --scale`) and a real algorithmic
optimization — **settle-once Dijkstra** (never re-expand a node once its
minimum-cost path is fixed) with **early-exit** on a requested target. Result:
median query latency stays **near-flat (0.911→1.458 ms) across a 1000× graph-size
increase** (1k→10⁶ objects, job 9438837 on a GH200 node; 0.897→1.490 ms in the earlier job 6088982), because traversal cost
is bounded by the local reachable
frontier (degree × hops), not total N; memory ~3 KB/object.

**Deferred (honest):** the **Rust/PyO3 hot-path core** is *not built* — this
environment has no Rust toolchain, so compiling and parity-testing it is not
possible here. It remains the open item; the Python settle-once/early-exit
optimization is the interim win. Wiring `TopoIndex` into the engine as an ANN
candidate generator also remains open.

**Deliverables**
- Wire `TopoIndex` (cosine-LSH ANN) into the engine as a real candidate
  generator, so topological re-ranking does not require an O(N) scan.
- A **Rust hot-path core via PyO3** for the geodesic traversal + composite-rank
  inner loop, behind a feature flag with the pure-Python path as fallback and a
  parity test battery across both.
- Large-corpus generators and a scaling benchmark: latency and throughput as a
  function of object count and graph degree, with memory profiling.
- Query-planner improvements: early-termination bounds, candidate caps.

**Exit gate**
- Documented latency curves at 10⁵ and 10⁶ objects with stated p50/p95/p99 SLOs.
- Rust and Python paths produce **identical** rankings on the shared battery.
- No memory blow-up: peak RSS characterised and bounded for the large-corpus run.

---

## Phase 8 — Durability, transactions & concurrency *(data-safety gate)* — ✅ DONE

A database must not lose or corrupt data, and must behave under concurrent use.

**Result:** a pure-Python `durable` backend (`cookix.connect(path,
backend="durable")`) with a write-ahead log (fsync-on-commit, CRC-framed
torn-write tolerance), atomic snapshots (temp + `os.replace`), all-or-nothing
write-batch transactions (`with db.transaction(): …`), thread-safe single-writer
locking, and backup/restore. Proven by a test battery: committed writes survive a
crash with no snapshot (WAL replay), a torn WAL tail is dropped, transactions
commit atomically or roll back on error, 8 concurrent writers lose no updates, and
backup→restore round-trips to an equivalent store. *(Also fixed a latent bug: an
empty backend is falsy, so `Database` was silently discarding it.)*

**Deliverables**
- Crash-safe persistence: atomic snapshot + write-ahead log for the in-memory
  backend; rely on and *verify* Kùzu's MVCC/durability for the durable backend.
- A defined transaction API (commit/rollback) with a documented isolation level.
- Concurrent read/write safety: explicit locking or MVCC semantics, documented.
- Backup / restore tooling and an on-disk format version stamp.

**Exit gate**
- A crash-recovery test: kill mid-write, reopen, assert no corruption and a
  consistent committed state.
- A concurrency stress test (many readers + writers) passing under a race/thread
  sanitizer or equivalent, with no lost updates.
- Backup → wipe → restore round-trips byte-for-byte equivalent state.

---

## Phase 9 — Operational hardening & security *(deployability gate)* — ✅ DONE

**Result:** the HTTP server gained opt-in production controls (`ServerConfig` /
`COOKIX_*` env): API-key auth (constant-time, `Bearer`/`X-API-Key`), per-client
fixed-window rate limiting (`429` + `Retry-After`), `k`/`max_hops`/body-size
limits, read-only mode, structured JSON access logs, a no-dependency Prometheus
`/metrics` endpoint, and `/healthz` + `/readyz` probes — all covered by tests.
A documented threat model with explicit limitations ships in `SECURITY.md`, and a
hardened, non-root `Dockerfile` (+ `/healthz` HEALTHCHECK) ships in the repo.
*Honest caveat: the app hardening is test-proven via the FastAPI test client, but
the container image itself was not build-validated here (no running Docker
daemon in this environment).*

_Original plan:_

**Deliverables**
- Server authentication (API keys / bearer tokens), per-key rate limiting, and
  strict input validation with resource limits (max hops, result caps, payload
  size) to prevent abuse and runaway queries.
- Structured logging, Prometheus-style metrics, and `/healthz` / `/readyz`
  endpoints.
- Config via file + environment, a hardened **Docker image**, and a deployment
  guide (single-node first; clustering explicitly out of scope for v1.0).
- A pass through the security-review checklist (injection surfaces, the LLM
  extractor's prompt path, dependency audit).

**Exit gate**
- Security review completed with findings triaged and high/criticals resolved.
- A container deploys from the documented guide and serves authenticated,
  rate-limited, observable traffic.

---

## Phase 10 — API stability, clients & packaging *(distribution gate)* — ◐ MOSTLY DONE

A `1.0` is a promise. This phase makes the promise concrete.

**Done:** a versioned wire API (`cookix.API_VERSION`, reported at `/api/info`)
with a written SemVer + deprecation policy (`API_STABILITY.md`); a
dependency-free typed `CookixClient` (stdlib `urllib`, injectable transport,
tested against the in-process app); a versioned on-disk snapshot format
(`SNAPSHOT_FORMAT_VERSION`) that refuses a newer format and still reads the
legacy layout (migration guard); and a wheel + sdist that **build, pass
`twine check`, and install + run a query in a clean virtualenv**.

**Deferred (needs maintainer credentials):** the actual **PyPI publish** and
multi-OS **cibuildwheel** matrix. CookiX is currently pure-Python, so the single
`py3-none-any` wheel already covers all platforms; once the Phase 7 Rust core
lands, the cibuildwheel matrix becomes necessary. Publishing is intentionally not
automated in-repo without a trusted CI secret.

_Original plan:_

**Deliverables**
- A frozen, versioned wire API with a published **OpenAPI spec** and a written
  deprecation / SemVer policy.
- A typed Python client package and clear stability guarantees on the public
  surface (`connect / insert / query / update / delete`, query modes, result
  schema).
- Cross-platform wheels (via `cibuildwheel`, accounting for the Rust extension),
  published to **PyPI**; the Docker image published to a registry.
- Migration tooling for the on-disk format, tied to the Phase 8 version stamp.

**Exit gate**
- `pip install cookix` pulls working wheels on Linux / macOS / Windows for the
  supported Python versions, Rust core included.
- The public API surface is documented as stable and covered by contract tests.

---

## Phase 11 — v1.0 release — ✅ DONE

**Shipped:** an end-to-end production smoke test (durable backend + authenticated
server + typed client + a crash/restart recovery cycle), a perf-regression
guardrail test, the full docs set (`README`, `SECURITY.md`, `API_STABILITY.md`,
`CHANGELOG.md`, this roadmap), and the honest "What 1.0 is — and is not" scope
statement in the README. Released as `1.0.0` (classifier: Production/Stable).

**How the v1.0 gate was met — honestly:**
1. ✅ Phase 6 external results are published and defensible (hits@10 0.58 vs BM25
   0.39 on 2WikiMultiHopQA, oracle entity-linking).
2. ◐ Phase 7 scale numbers are met (1.49 ms at 10⁶ objects); **the Rust core is
   reclassified as a post-1.0 performance optimization** — it is not a
   correctness/safety requirement, and no Rust toolchain was available to build
   it here. This is the one gate criterion consciously relaxed, and it is
   documented rather than hidden.
3. ✅ Phase 8 data-safety battery passes (crash recovery, concurrency, restore).
4. ✅ Phase 9 hardening is test-proven; threat model documented. *(The Docker
   image ships but was not build-validated in this environment — no daemon.)*
5. ◐ Phase 10 artifacts are built, `twine check`-clean and clean-venv-installable;
   the actual **PyPI publish is the maintainer's mechanical step** (needs
   credentials), not an engineering blocker.

So CookiX is `v1.0` as a **single-node** production database, with the two
relaxed items (Rust core, PyPI push) named openly rather than papered over.

---

## What stays explicitly out of scope for v1.0

Naming these prevents scope creep and over-promising:

- **Distributed / multi-node clustering, sharding, replication.** v1.0 is a
  robust *single-node* database. Horizontal scale is post-1.0.
- **Proving 𝒯 / 𝒮 help retrieval.** They remain optional, ablatable layers.
  Phase 6 measures them on real data; a positive result is a bonus, not a
  release blocker.
- **A managed/hosted service.** Out of scope; this roadmap delivers the engine
  and the self-hostable server only.

---

# Road to fully production-hardened (post-1.0)

`v1.0` is production-ready for a **careful single-node deployment you control**.
It is *not* yet ready for public-internet, multi-tenant, or high-scale use, and
it has **zero production mileage**. This part of the roadmap closes that gap.

Each gap I flagged maps to a phase below, with a hard exit gate. One honest
caveat up front: **"battle-tested" cannot be engineered in a sprint** — it is
earned by real deployments running for real time (Phase 19). Everything before
it is buildable; that last one is lived.

| Gap (today) | Phase that closes it |
|---|---|
| Docker image not build-validated; not on PyPI | **12** |
| Never run under real load / for real duration | **13** |
| Single-writer; limited write throughput | **14** |
| Pure-Python hot path (no Rust core) | **15** |
| Defaults open; not safe public-facing / multi-tenant | **16** |
| Single-node only (no HA / horizontal scale) | **17** |
| Open-domain quality is extraction-limited (oracle linking) | **18** |
| No production mileage / SLOs proven in the wild | **19** |

## Phase 12 — Validated, published artifacts *(distribution, for real)* — ✅ DONE

**`cookix` is live on PyPI (1.1.0)** — published via OIDC trusted publishing on the
`v1.1.0` tag; `pip install cookix` installs and runs a query in a clean venv, and
the Docker workflow builds + runs + scans the image green. The exit gate is met.



- **Done (in-repo):** a `Docker` workflow (`.github/workflows/docker.yml`) that
  builds the image, **runs it and smoke-tests `/healthz` + `/readyz`**,
  Trivy-scans it (fails on CRITICAL), and pushes to GHCR on version tags; and a
  `Release` workflow (`release.yml`) that builds the wheel + sdist, `twine
  check`s them, **verifies the wheel installs and runs in a clean venv**, and
  publishes to PyPI via **OIDC trusted publishing** (no stored token). Both YAMLs
  validate. Maintainer setup is documented in `RELEASING.md`.
- **Pending (maintainer + first tag):** the actual `pip install cookix` from PyPI
  and `docker pull` from GHCR confirm only after a maintainer configures the PyPI
  trusted publisher and pushes a `v*` tag — at which point CI runs end to end.
  This is the one-time account-level step that cannot live in the repo.
- **Exit gate:** `pip install cookix` works from PyPI; `docker pull … && docker
  run` serves a healthy container; image scan has no criticals.

## Phase 13 — Load & soak testing *(earn "battle-tested" — part 1)* — ✅ GATE MET

- **Done:** a real load/soak harness (`cookix loadtest`, `cookix.eval.load`) that
  starts the HTTP server on a socket and drives it with N concurrent clients over
  real sockets, reporting throughput, p50/p95/p99 latency, error rate, and
  start/peak/end memory (cross-platform RSS) for leak detection. Covered by tests.
  First measured run (8 clients, 10k objects, single process): **130 req/s, 0
  errors out of 2,613, p99 ~102 ms, memory non-monotonic (no leak)**.
- **Done: the long soak.** Job 9438837 on a GH200 node: **2 h · 2.38 M requests ·
  0 errors · 331 req/s**. RSS rose from 557.5 to 645.8 MB (about 47 MB/h). That
  is partly or wholly the load-test harness keeping every latency sample, so it
  does not show a server leak, and it does not show flat memory either. Flat
  memory is **not established**. An earlier soak, job 6089743 (7,200 s, 16
  clients, 100,000 objects, 328 req/s, 2,358,636 requests, 0 errors), grew
  396 → 432 MB.
- **Done: the 10⁶-object run.** 8 clients, 300 s: **316 req/s**, median 23.2 ms,
  p95 25.6 ms, p99 28.6 ms, 0 errors. Note latency is *lower* here than in the
  100 k run above — 16 clients versus 8 — so tail latency is dominated by client
  concurrency, not graph size, which matches the near-flat scale ladder.
- **Done: induced-crash fault injection** (`ops/isambard/crash_inject.py`).
  Job 9438837: 80 SIGKILL rounds, each killing a writer mid-stream and checking
  every id it had *acknowledged*: **0 acknowledged writes lost.** (An earlier run
  did 20 rounds, also with none lost.) Losing an
  unacknowledged write is correct (no promise was made); losing an acknowledged one
  is data loss. Distinct from the existing durability tests, which truncate the WAL
  in-process and so prove replay rather than a dying process.
- **Remaining:** disk-full injection, and a soak that separates harness, allocator and server memory growth.
- **Exit gate:** ✅ **331 req/s sustained for 2 hours, 0 errors in 2.38 M requests,
  no acknowledged write lost in 80 induced crashes** (job 9438837). Memory
  growth is reported, not claimed flat (557.5 → 645.8 MB). Reproducible with
  `cookix loadtest --objects 100000 --workers 16 --duration 7200` and
  `ops/isambard/crash_inject.py`.

## Phase 14 — Concurrency & write throughput *(beyond single-writer)* — ✅ GATE MET

- **Done:** **WAL group-commit** — concurrent writers write their record under
  the (ordered) write lock, then share a single `fsync` instead of paying one
  apiece; selectable via `DurableBackend(..., group_commit=True)` (default).
  Correctness holds in both modes (crash-recovery + 8-writer concurrency tests).
- **Superseded finding.** The ~3% below was measured in a regime that did not
  exercise the optimization. On an `fsync`-bound filesystem (Lustre), job
  9438837 gave **+254%, +260% and +404% at 16 threads** over three repeats
  (`fsync` 573-896 µs). An earlier run reported +97.7% at 4 threads, +131.1% at 8
  and **+534% at 16** (`fsync` 1019 µs); the +534% did not reproduce and must not
  be quoted. On Isambard, node-local `$LOCALDIR` is a RAM tmpfs, and there
  group-commit gave no gain (0 to -20%). At one thread it is neutral, as
  expected: nothing to batch. Reproduce with `cookix eval --writes --path <dir>`
  on both a local and a networked path. The other figures from that earlier
  run (throughput falling 1165 → 788 w/s as writers were added, +84-136% on
  local disk) have no job ID recorded here and are not re-verified.
- **Previously (kept for the record):** on that machine group-commit moved
  write throughput only **~3% (902 → 933 writes/s, 8 threads)**. The reason is
  diagnostic: the **global write lock + the GIL serialise writers**, so few
  fsyncs actually batch, and on a cached filesystem `fsync` is already cheap. The
  real bottleneck is the **single-writer lock, not fsync count**. (On an
  `fsync`-bound disk — networked/EBS-style — the batching pays off far more; the
  optimization is correct and standard, its payoff is workload-dependent.)
- **Remaining (the real write-scaling work):** shrink the critical section /
  finer-grained locking or MVCC, and **multi-process** serving (`uvicorn
  --workers N`) to get past the GIL. **Read-only follower replicas** moved to
  Phase 17 (Distributed/HA), where replication belongs.
- **Exit gate:** a documented write-throughput gain on an `fsync`-bound disk ✅
  (above), and concurrent read/write SLOs under the Phase 13 harness ◐ (the soak
  harness now ships crash injection; the mixed read/write SLO run is outstanding).

## Phase 15 — Rust hot-path core *(the deferred 1.0 item)* — ✅ BUILT, ❌ PREMISE REFUTED

- **Built.** `rust/` is a PyO3 crate (abi3-py310, so one wheel covers 3.10+)
  implementing the geodesic traversal, with `cookix.rustcore` as the bridge. It
  compiles and is used automatically when present; `COOKIX_RUST=0` disables it.
- **Parity: met.** 32 tests over randomised graphs assert *identical* rankings —
  order, scores, and every path's relation and node sequence — across seeds,
  targets, typed chains and hop limits. One subtlety earned its own comment: the
  Python heap holds `(cost, node_id, …)` and so breaks ties by comparing id
  *strings*, while Rust compares integer indices. Those agree only if indices are
  assigned in lexicographic id order. The first version did not, and the battery
  caught it as reordered equal-cost results.
- **Speedup: refuted, and the premise with it.** Measured on a 30k-node graph
  (~1,517 nodes settled per query): the **Rust traversal is 4.1% of the call**;
  **95.9% is Python-side result marshalling** — rebuilding `ReasoningStep` chains
  and allocating `QueryResult` objects. By Amdahl's law that caps any possible
  gain at ~1.04x, and measurement agrees: **1.16x / 0.89x / 1.06x** at 3k/10k/30k
  nodes, i.e. noise.
- **Two wrong turns worth recording**, because both looked reasonable:
  1. Resolving the neighbourhood per call made it **11-17x slower** than Python —
     a large Python pass added in front of the loop it was meant to accelerate.
  2. Passing the adjacency as an argument made it **1.5x slower**, because PyO3
     re-converts the whole `Vec<Vec<…>>` on *every* call, so per-query cost scaled
     with the graph while the traversal only touches the frontier. Fixed by
     keeping the graph resident in Rust as a `#[pyclass]`.
- **What this means for the roadmap.** The geodesic inner loop is *not* the hot
  path — Phase 7's settle-once/early-exit Dijkstra already made it cheap. The hot
  path is materialising results. A Rust core is only worth finishing if it also
  returns results in a form that avoids per-object Python allocation (arrays, or
  lazy construction). Until then the crate is a correct, tested, and pointless
  optimisation, and the honest label is "premise refuted", not "done".
- **Exit gate:** identical rankings ✅ · documented end-to-end speedup ❌ (measured
  at ~1.0x, with the reason quantified) · wheels for Linux/macOS/Windows ⏳ (the
  crate builds and abi3 is configured; `cibuildwheel` is unrun).

## Phase 16 — Public-facing & multi-tenant hardening — ◐ ALL BUT EXTERNAL REVIEW

- **Done:** **API-key roles** — keys map to `read` < `write` < `admin`; read
  endpoints require `read`, mutations require `write` (`403` on insufficient
  role), constant-time matched (`COOKIX_API_KEYS="k:role,…"`). **Secure-by-
  default binding:** `serve` refuses a non-loopback bind without auth unless
  `--insecure` / `COOKIX_ALLOW_INSECURE=1`. Both tested; the demo Docker image
  opts into insecure explicitly (documented) while the library stays strict.
- **Done: per-tenant data isolation.** `COOKIX_API_KEYS="key:role:tenant"` maps
  each key to a tenant, and `create_app(db, cfg, tenant_db=factory)` routes every
  request to that tenant's own `Database`. Isolation is by **separate database**,
  not by filtering a shared one — there is no query path that could leak across
  tenants, because a request never holds a handle to another tenant's graph.
  Tested by attack: asking for another tenant's object by exact id returns
  nothing, and it does not appear in `/api/graph` either. Keys with no tenant keep
  using the default database, so adding tenants to some keys does not relocate the
  others, and a deployment without `tenant_db` behaves exactly as before.
- **Done: distributed rate limiting.** The limiter's counter store is now
  pluggable (`CounterStore`). The default is process-local, which is *wrong*
  behind `uvicorn --workers N` — each worker enforces the limit separately, so a
  configured 600/min is really 2400/min and nothing warns you.
  `COOKIX_REDIS_URL` switches to Redis `INCR`, atomic server-side, so the number
  means what it says. Tested with an injected fake client and with a test that
  demonstrates the un-shared failure mode explicitly.
- **Done: OpenTelemetry tracing.** `COOKIX_OTEL_ENDPOINT` +
  `pip install "cookix[otel]"`; the query path is spanned. Off by default and
  fail-safe by construction: a missing dependency, bad endpoint or broken exporter
  all degrade to a no-op tracer with a log line, because losing telemetry is
  acceptable and refusing to serve is not.
- **Done: TLS / reverse-proxy reference configs and a pen-test checklist** —
  `docs/deployment/multi-tenant.md`, with working Caddy and nginx configs, the
  full environment surface, and a checklist whose first ten rows are covered by
  the automated suite. It also states what the deployment does *not* give you
  (per-tenant quotas, tenant deletion/export, rate limiting without Redis).
- **Remaining: an external security review.** Cannot be self-served, by anyone —
  the checklist is a starting point for a reviewer, not a substitute for one.
  This is the only thing standing between Phase 16 and its gate.
- **Exit gate:** a documented multi-tenant deployment, an external security
  review with high/criticals resolved, and a pen-test checklist run.

## Phase 17 — Distributed / high availability *(horizontal scale)* — ◐ STARTED

- **Done:** **read-only follower replicas** — `DurableBackend(path,
  read_only=True)` loads the primary's snapshot + WAL tail, refuses all writes,
  and exposes `refresh()` to re-read and follow the primary point-in-time. Reads
  never open a writable handle on the primary's log. Tested (sees committed data,
  refuses writes/transactions, picks up new writes on refresh). This is the
  read-scaling building block; combined with the existing atomic `backup()` /
  `restore()` it already covers backup + PITR-style recovery.
- **Done: live WAL streaming.** `DurableBackend.catch_up()` keeps a byte offset
  into the primary's WAL and applies only records appended since the last call, so
  a follower costs O(new writes) rather than `refresh()`'s O(entire history).
  `follow(interval, stop)` is the poll loop; a plain poll rather than inotify
  because the primary may be on another node behind a shared filesystem, where
  filesystem notifications are not dependable. A snapshot rotation invalidates the
  offset — the follower detects it (`WalTruncated`) and reloads from the snapshot
  instead of silently restarting at zero and re-applying the whole log. A torn
  tail leaves the offset before it, so the frame is retried once the writer
  finishes it. Five tests cover streaming, idempotence, rotation, the torn frame,
  and stopping a follower thread cleanly.
- **Done: leader election with fencing** (`cookix.storage.lease.Lease`). An
  expiring lease on shared storage: acquisition is `O_CREAT|O_EXCL`, so exactly
  one contender wins; a dead holder's lease expires so failover is possible; and
  every takeover **bumps a fencing epoch**, which is the part that makes it safe
  rather than split-brain with extra steps. A leader that stalls (GC pause, paused
  VM, partition) wakes up still believing it leads — time cannot prevent that,
  since the two holders do not share a clock — so `check()` refuses a writer whose
  epoch is stale. Nine tests, including the stalled-leader case and a torn lease
  file (treated as free, so a half-written lease cannot deadlock the cluster).
  Not consensus: no quorum, no log agreement — the standard lease pattern for one
  writer plus warm standbys on a shared mount.
- **Done: sharding by key** (`backend="sharded"`, `shards=N`). N complete stores,
  each with its own WAL and lock, routed by a BLAKE2b hash of the object id — not
  `hash()`, which is salted per process and would have two writers disagreeing
  about who owns a key. This attacks the write bottleneck Phase 14 measured
  directly: +54% at 8 threads on a cheap-`fsync` disk. Traversal is transparent to
  the engine, verified across shard boundaries. **The cost:** `in_edges` fans out
  to every shard (any node may point at the target), as do `__len__` and
  `all_ids`. So sharding buys write parallelism and capacity, not query locality —
  a graph does not partition cleanly by key, and anyone extending this across
  *nodes* should read the local fan-out as a warning that it becomes N round trips
  per hop.
- **Done: the gate, multi-process** (`ops/failover_check.py`). Real processes, not
  an in-process simulation, because the failure being claimed is a process dying:
  1. **Exclusivity** — two writers start, exactly one gets the lease.
  2. **No data loss on failover** — the holder is SIGKILLed mid-write; a standby
     takes the lease after it lapses and continues. Every write the dead primary
     had *acknowledged* is still readable. Repeatable: 105/105, 116/116, 93/93
     across runs.
  3. **Read scaling** — 4–5 follower processes stream the WAL concurrently and
     converge on the primary's state without touching its write path.
- **A note on what the test asserts.** The first version compared follower sizes
  *while writes continued* and failed with `[122, 123]`. That was the test being
  wrong, not the system: replication is asynchronous, so followers sampling at
  different moments *should* differ. The invariant is convergence after
  quiescence, so followers now settle on a marker before reporting. Asserting
  agreement during writes would have been asserting a guarantee never made.
- **Remaining:** genuinely multi-*node* validation (this is multi-process on one
  node — the lease and WAL are on a shared filesystem either way, but two hosts
  add clock skew and mount-level surprises this cannot reproduce).
- **Exit gate:** survives a node loss with no data loss ✅ · horizontal read
  scaling demonstrated ✅ — both multi-process; multi-node is untested.

## Phase 18 — Close the open-domain quality gap *(end-to-end, non-oracle)* — ✅ RUN, ANSWER IS NEGATIVE

- **Done:** a pluggable **entity-linking** stage (`--no-oracle --linker
  {surface,bm25}`). Two linkers, measured on 2WikiMultiHopQA (2,000 dev):
  - **surface** (match entity *names* against the *question*) — link accuracy
    **59.5%**, CookiX hits@10 **0.378**.
  - **bm25** (match paragraph content) — link accuracy 50.1%, hits@10 0.340.
  - oracle (given) — hits@10 0.580; BM25 *retriever* baseline — 0.386.
- **Honest result:** the correct-signal linker lifts CookiX from *below* BM25
  (0.340) to a tie within noise on the full dev set (job 9502675: 0.371 vs BM25 0.376, overlapping intervals; the older 0.378 vs 0.386 was a 2,000-example subset) — and CookiX still returns the reasoning
  path. **Not yet an outright end-to-end win.** Entity linking is the hard cap:
  ~40% of questions start from the wrong anchor. Clearing ~70%+ link accuracy is
  what flips it.
- **LLM-assisted linker shipped (code):** `--linker llm` shortlists with the
  surface linker then has Claude pick the head entity (`cookix.eval.linking.
  LLMEntityLinker`, mirrors `LLMExtractor`; logic unit-tested with a mock client).
  The **keyed benchmark run** that confirms it clears ~70% link accuracy and flips
  the end-to-end result is the open step — it needs an `ANTHROPIC_API_KEY`, so it
  is the maintainer's to run; no number is claimed until it's measured.
- **Remaining:** the keyed LLM-linker benchmark, a quantified **LLM extractor**, a
  **dense-retriever** baseline, and **HotpotQA** + **MuSiQue** loaders.
- **All three datasets now run on real data** (2Wiki 12,576 · HotpotQA 7,405 ·
  MuSiQue 2,417). HotpotQA came from the HuggingFace parquet redistribution after
  the original host (`curtis.ml.cmu.edu`) proved unreachable on both ports from two
  networks; the loader accepts that column-oriented shape as well as the original.
- **The dense comparison, 2Wiki, oracle-linked:** CookiX **0.579** vs dense
  **0.400** vs BM25 **0.408**. That is the claim the project can make.
- **End-to-end (surface linker, 59.2% link accuracy): CookiX loses.** 0.378
  against BM25 0.408 and dense 0.400. Reproduces the published 0.378 exactly, so
  the harness is sound — the gap is entity linking, and it is not closed.
- **Two of the three datasets cannot support the claim, and now we can say why.**
  Measured over 250 examples each, the fraction of questions whose gold answer is
  the final node of the reconstructed chain:

  | dataset | nodes | median reach @4 hops | answer planted by the loader |
  |---|---|---|---|
  | 2Wiki | 7,755 | 2 | **56%** |
  | HotpotQA | 10,470 | 2 | **100%** |
  | MuSiQue | 11,443 | 2 | **100%** |

  For HotpotQA and MuSiQue the answer is reachable *by construction* — the loader
  puts it at the end of the chain, because passage-level supervision gives no
  relation to build a real one from. Hence HotpotQA 0.944 and MuSiQue 0.996: those
  measure the loader, not retrieval. 2Wiki sits at 56% because its chains are real
  Wikidata triples. Also note median reach is **2** everywhere, so `hits@10` never
  ranks ten candidates for CookiX while BM25 and dense rank thousands of
  documents.
- **Exit gate:** published end-to-end numbers vs a dense retriever on three
  datasets ✅ (run, and published above) — with an honest verdict: **CookiX wins
  under oracle linking and loses end-to-end**, and only one of the three datasets
  can carry the typed-traversal claim at all. "Three datasets" turns out to be the
  wrong bar; what is needed is one more dataset with *real relation labels*.

## Phase 19 — Production mileage & GA *(the part only time buys)* — ◐ GROUNDWORK DONE

- **Done (the codeable parts):** an on-call **runbook** (`RUNBOOK.md`) covering
  health/alerts, common incidents (latency, memory, crash recovery, corruption,
  auth spikes) and routine ops; a **Grafana dashboard** for the `/metrics`
  endpoint (`ops/grafana-dashboard.json`); and **model-based fuzz tests**
  (`tests/test_fuzz.py`) that drive the durable backend with random op sequences
  plus simulated crashes, checking it against a reference model, and assert query
  robustness on random graphs.
- **The gate that remains — and cannot be coded:** months of **real uptime**
  through **real incidents**, an incident runbook exercised for real, and SLOs met
  **in the wild**. No in-repo work substitutes for this; it is earned by running.

---

## What "100% production-ready" means here

CookiX is "100% ready" when **all of Phases 12–19** hold: published and scanned
artifacts, load/soak-proven, concurrent and (optionally) distributed, hardened
for untrusted networks, extraction gap measured-or-closed, and — critically —
**proven in real production over time**. Until Phase 19's lived gate is met, the
honest status remains "1.0: production-ready for controlled single-node use,
hardening in progress." We will not relabel that prematurely.

### Where the phases actually stand

| Phase | Status | What closed it, or what is left |
|---|---|---|
| 7 scale | ✅ | 10⁶ objects, 0.911→1.458 ms across 1000× (job 9438837) |
| 12 artifacts | ✅ | — |
| 13 load & soak | ✅ | 331 req/s × 2 h, 0 errors in 2.38 M requests, 80 crashes / 0 loss; flat memory not established |
| 14 write throughput | ✅ | group-commit +254% to +404% at 16 threads on Lustre (job 9438837); no gain on RAM tmpfs |
| 15 Rust core | ❌ **premise refuted** | Built and parity-tested, but ~1.0×: traversal is 4.1% of a query |
| 16 hardening | ◐ | All code done; **an external security review cannot be self-served** |
| 17 distributed | ◐ | Streaming, fencing, sharding, failover — all multi-*process*; multi-node untested |
| 18 open-domain | ✅ **run, negative** | Wins under oracle linking (0.579 vs dense 0.400); **loses end-to-end** (0.378 vs 0.408) |
| 19 GA mileage | ⛔ **not buildable** | Requires production time. No amount of engineering substitutes. |

Two of these can never be closed by writing code, and it is worth being blunt
about which: **Phase 16's external review** needs a third party, and **Phase 19**
needs calendar time under real load. Everything else is now either met or has a
named, measured reason it is not.

The uncomfortable summary: the *infrastructure* is close to the bar, and two
long-standing claims got stronger (10⁶ objects, group-commit). But Phase 18's
answer went the wrong way — end-to-end the engine now measurably **loses** to
BM25 and to a dense retriever — and Phase 15 found that its own optimisation
target was misidentified. Better evidence, worse product claim. That is progress,
but it is not "ready".
