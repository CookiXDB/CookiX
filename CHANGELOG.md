# Changelog

All notable changes to CookiX are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Docs: truth pass
- Figures re-stated from Isambard job 9438837 (scale 0.911 to 1.458 ms at 10⁶, 1.608 ms at 10⁷; soak 331 req/s, 0 errors; 80 crash rounds, 0 acked writes lost). The group-commit +534% did not reproduce (+254%, +260%, +404% at 16 threads on Lustre; no gain on RAM tmpfs). Flat memory is not established. The surface linker ties BM25 within noise on the full dev set (job 9502675). Older entries below are history and keep their original figures. SECURITY.md and the deployment guide now say the data directory must be writable only by the CookiX user (pickle).

### Fixed
- **`loadtest`'s reported memory peak could be lower than its final reading.** The
  sampler thread stops at the deadline while the end reading is taken after the
  workers join, so a samples-only maximum missed the tail. The 2-hour soak printed
  `start 396.0 · peak 396.0 · end 432.0` — which reads as "memory never rose" when
  it had risen 36 MB, in the one column a soak exists to watch. The peak now
  includes the start and end readings, and a test asserts it can never undershoot
  either. `growth` is unchanged (`end - start`, the actual leak signal).

### Measured (Isambard job 6089743 — the 2-hour soak)
- **Phase 13's gate met.** 7,200 s · 16 clients · 100,000 objects: **328 req/s**,
  **2,358,636 requests**, **0 errors**, median 44.1 ms / p95 49.3 ms / p99
  375.5 ms. Memory 396 MB → 432 MB, **+36 MB over 2.36 M requests** (~16 bytes per
  request) — small but not literally flat, so `CLAIMS.md` now forbids "memory is
  flat / there is no leak" and requires quoting the number instead.
- **10⁶ objects under load:** 8 clients, 300 s, **316 req/s**, median 23.2 ms, p99
  28.6 ms, 0 errors. Latency is *lower* than the 100 k run because that used twice
  the clients — tail latency tracks client concurrency, not graph size.
- **20 induced SIGKILLs, zero data loss.** `ops/isambard/crash_inject.py` kills a
  writer mid-stream and verifies every *acknowledged* id survives recovery.

### Measured (all three datasets, real data)
- **Phase 18 ran, and the answer is negative.** 2Wiki (12,576), HotpotQA (7,405)
  and MuSiQue (2,417) all load from real splits. On 2Wiki, 1,000 examples, k=10:
  oracle-linked CookiX **0.579** vs dense **0.400** vs BM25 **0.408** — the claim
  the project can make. End-to-end with the surface linker at 59.2% link accuracy,
  **CookiX loses**: 0.378 against BM25 0.408. That reproduces the published 0.378
  exactly, so the harness is sound and the gap is entity linking.
- **Two of the three datasets cannot support the claim, quantified.** The gold
  answer is the final node of the reconstructed chain in **100%** of HotpotQA and
  MuSiQue examples — because the loader puts it there, passage supervision giving
  no relation to build a real chain from — against **56%** for 2Wiki's Wikidata
  triples. So HotpotQA 0.944 and MuSiQue 0.996 measure the loader, not retrieval,
  and `CLAIMS.md` marks both unusable. Median nodes reachable within 4 hops is
  **2** on all three, so `hits@10` never ranks ten candidates.
- **HotpotQA is reachable again.** Its original host is down on both ports from
  two networks; the loader now also accepts the HuggingFace parquet
  redistribution's column-oriented shape, with `ops/isambard/parquet_to_json.py`
  for the conversion (pyarrow stays a tool, not a dependency).

### Added
- **Rust hot-path core** (`rust/`, `cookix.rustcore`) — PyO3, abi3-py310, one
  wheel for 3.10+. Parity-tested to *identical* rankings (32 tests: order, scores,
  every path's relations and nodes, across seeds/targets/typed chains/hop limits).
  **It is not faster**: ~1.0x (1.16x/0.89x/1.06x at 3k/10k/30k nodes). Profiled,
  the Rust traversal is **4.1%** of a query and Python result marshalling is
  **95.9%**, so Amdahl caps the gain at ~1.04x. The geodesic loop is not the hot
  path — Phase 7 already made it cheap — so the crate is correct, tested, and
  currently pointless. Recorded as such rather than shipped as a win.

### Measured (Isambard, job 6088982 — the full scale ladder)
- **10⁶ objects, measured.** The ladder now runs 10³ → 10⁶ on one GH200 node:
  median query latency **0.897 → 1.490 ms**, a 1.66× cost for a **1000×** larger
  graph, with p95 within 5% of median at every rung. Ingest 69 s and 674 q/s at
  10⁶. This retires the `CLAIMS.md` limitation *"Handles 10⁵ objects — 5×10⁴
  measured"*, and replaces the README's 50× claim with three orders of magnitude.
- **Provision from resident memory, not the traced peak.** At 10⁶ objects
  `tracemalloc` reports 3121 MB while the process is **8425 MB** resident — 2.7×
  higher, because `tracemalloc` counts only Python allocations. Sizing a
  deployment from the traced column would under-provision it threefold. The
  README table now carries both, and "memory is ~3 KB/object" is recorded in
  `CLAIMS.md` as a figure that must not be quoted for capacity planning.

### Measured (Isambard, job 6088682 — GH200 node, aarch64)
- **The dense-retriever comparison, finally run.** 2Wiki, 500 examples (453 evaluable),
  k=10, all-MiniLM-L6-v2. Oracle-linked: CookiX **0.578** vs dense **0.400** vs BM25
  0.413. The dense retriever does *not* beat BM25 (0.400 vs 0.413), so TF-IDF/BM25
  standing in for the dense family was a fair approximation — now measured rather
  than assumed.
- **End-to-end is a loss, not parity.** With the surface linker at 57.2% link accuracy:
  CookiX **0.366** vs BM25 0.413 vs dense 0.400 — below both. The previously reported
  0.378 vs 0.386 (2,000 examples) was parity; `docs/paper/CLAIMS.md` now says which run
  produced which figure.
- **The sheaf probe's negative result holds after the reproducibility fix**, on the real
  12,576-example dev set: learned 0.541 vs identity 0.524, gap 0.017 against a 0.023
  noise floor — NEGATIVE. Byte-identical under `PYTHONHASHSEED` 0 and 424242, which is
  the BLAKE2b token seed verified on real data.
- **The oracle comparison is not like-for-like.** Median nodes reachable within 4 hops is
  **2**, and 100% of anchors reach fewer than 10. `hits@10` therefore never ranks ten
  candidates for CookiX while the baselines rank thousands of documents. Recorded as a
  scope limit; it bounds what 0.578 means without invalidating it.
- **MuSiQue results are unusable and must not be cited** (0.998 oracle). Reconstructed
  chains make the gold answer reachable by construction, so the metric largely confirms
  the loader works.
- **aarch64 Linux validated under Slurm**: 140 passed, 13 skipped on a GH200 compute node.
- The dense stage ran on **CPU** — `sentence-transformers` installs on aarch64 but torch
  reported no CUDA, so `sm_90` went unused. Affects speed only, not the numbers.

### Added
- **`cookix eval --scale --sizes N[,N…]`** — the scale ladder is now
  parameterisable from the CLI. Previously the sizes were hardcoded to
  `(1_000, 5_000, 20_000)`, so the shipped command *could not reproduce the
  scaling table in the README*, which reports 1k/10k/50k — a violation of the
  rule in `docs/paper/CLAIMS.md` that no published number may lack a command
  that produces it. The README now cites
  `cookix eval --scale --sizes 1000,10000,50000`. The default ladder is
  unchanged (`DEFAULT_SCALE_SIZES`), so bare `--scale` behaves as before.
- **Isambard-AI batch harness** (`ops/isambard/`) — `sbatch` job + ladder driver
  for running the scale benchmark on GH200 nodes (aarch64, ~115 GiB per quarter
  node). Targets the `CLAIMS.md` limitation *"Handles 10⁵ objects — 5×10⁴
  measured"* by climbing to 10⁶, checkpointing every rung so a walltime kill
  keeps completed results, and recording process max RSS alongside the
  `tracemalloc` peak. Doubles as Linux-aarch64 platform validation, which the CI
  matrix (x86 Linux, Windows, macOS-ARM) does not cover. The job also
  runs the retrieval comparison against the dense bi-encoder across whichever of
  2Wiki / HotpotQA / MuSiQue are present, in both the oracle and end-to-end
  settings — encoding the entity paragraphs is the only stage a GH200
  accelerates, and the numbers are identical on CPU. Each dataset skips or fails
  independently, so one missing file or one bad run cannot cost the others. The
  job also regenerates the sheaf-probe result (`DATASET=/path/to/dev.json`), running it
  under two `PYTHONHASHSEED` values and diffing — identical output is the
  evidence that the token-seed fix holds on real data and this platform's BLAS,
  and the check was mutation-tested by restoring the old `hash()` call. Skips
  cleanly with instructions when the dataset is absent.

- **HotpotQA and MuSiQue loaders** (`cookix eval --dataset {hotpotqa,musique}`,
  `load_hotpotqa`, `load_musique`). Neither dataset labels relations — both give
  passage-level supervision only — so chains are reconstructed: HotpotQA from
  `supporting_facts` titles in the order given, MuSiQue from its *ordered*
  `question_decomposition` (the better fit, since each sub-question references
  the previous answer, so hop order is real rather than inferred). Edges carry a
  placeholder `linked_to`.
  `RelationalDataset.typed_relations=False` marks this, and **`path_match` is
  suppressed** for such datasets: with one relation on every edge, any traversal
  would match the gold sequence and report a meaningless 1.000. hits@k and MRR
  stay valid. 2Wiki remains the only dataset that can test the typed claim.
- **Boolean answers are excluded from scoring.** `_evaluable` now rejects
  yes/no/true/false answers explicitly. Redundant for 2Wiki, whose gold triples
  never carry them as an object — but not for reconstructed chains, which append
  the answer as an edge target and so would have made the literal string "no" a
  graph node and then scored retrieving it. Verified to leave 2Wiki's numbers
  bit-identical.
- **Dense-retriever baseline** (`cookix eval --dataset 2wiki --dense`,
  `cookix.eval.DenseRetriever`, `pip install "cookix[dense]"`). The comparison
  `docs/paper/CLAIMS.md` names as missing: every baseline so far was random,
  TF-IDF or BM25, so "beats vector databases" rested on TF-IDF standing in for
  the dense family — an argument, not a measurement. A bi-encoder is now scored
  over exactly the same per-entity documents as BM25, so the comparison isolates
  the retrieval model rather than the corpus. Ties break by id so a run is
  reproducible; the encoder is injectable, so the logic is unit-tested without
  the model or a GPU (mirroring `LLMEntityLinker`). `--dense-device cuda` moves
  encoding to a GPU. **No number is claimed** — the keyed run needs the dataset
  and model weights and has not happened.

### Fixed
- **The sheaf probe's numbers no longer depend on which process computed them.**
  `text_stalks` derived each token's projection vector from
  `hash((seed, token))`, but `hash()` on a `str` is salted per interpreter
  (PYTHONHASHSEED) — so every stalk, residual and pooled AUC silently varied
  between runs of the same command at a fixed `seed`. Measured on the test
  fixture, placeholder pooled AUC ranged over **0.0 – 1.0** across processes.
  Replaced with a BLAKE2b digest, stable across processes, platforms and Python
  versions; verified under several `PYTHONHASHSEED` values and by a subprocess
  regression test. **This affects every previously reported sheaf-probe number**
  — the `--sheaf-probe` result in `docs/paper/CLAIMS.md` should be regenerated
  before it is cited again.
- **`auc` matches ties to a tolerance instead of exact equality.** It is a rank
  statistic, so a pair separated by one ULP scored a whole unit differently from
  an exact tie — and the residuals come from an SVD whose BLAS reduction order
  is not fixed run to run. Ties are now `rel=1e-9`; genuine gaps still score
  outright wins and losses (regression-tested at 1e-3 and at magnitude 1e6).
- **`test_ablation_is_deterministic` no longer flakes on ULP noise.** It compared
  `SheafAblation` dataclasses with exact `==`, but the residuals run through
  `orthogonal_procrustes` -> SVD -> LAPACK, whose reduction order is not stable
  run to run (Apple Accelerate reorders freely and ignores `OMP_NUM_THREADS`).
  It failed roughly two runs in three on macOS/arm64 at the last bit
  (`0.7829329376568752` vs `...753`). Structural fields are still compared
  exactly; only floats get `rel=1e-9` — ~7 orders looser than the observed noise
  and ~7 tighter than a real break. Verified by mutation: unseeding the RNG
  still fails the test (1.390 vs 1.432).

### Known issues
- **The learned family's pooled AUC is still not reproducible when the
  Procrustes fit is ill-conditioned.** On the tiny test fixture (4 training
  edges, 1 test chain, dim 16) it varies between 0.125 and 0.375 across
  identical calls: with near-tied singular values the orthogonal solution is
  genuinely non-unique, so LAPACK may return a different valid map each time.
  This is not the tie-tolerance issue above, and a tolerance cannot fix it. The
  regime is already reported as `degenerate=True` / `UNRELIABLE`, so no cited
  number rests on it, but the guard arguably ought to cover reproducibility
  explicitly rather than only sample adequacy.

## [1.1.10] - 2026-05-29

### Added
- **LLM-assisted entity linker** (`cookix.eval.linking.LLMEntityLinker`,
  `cookix eval --dataset 2wiki --no-oracle --linker llm`). Shortlists candidates
  with the surface linker, then has Claude pick the question's head entity —
  mirrors `LLMExtractor` (lazy `anthropic` import, injectable client). Logic is
  unit-tested with a mock client; the keyed at-scale benchmark (which would
  confirm whether it clears the ~70% link accuracy needed to flip the end-to-end
  result) needs an `ANTHROPIC_API_KEY` and is the maintainer's to run. No number
  is claimed until measured.

## [1.1.9] - 2026-05-29

### Added
- **Pluggable entity linkers** (`cookix.eval.linking`, `cookix eval --dataset
  2wiki --no-oracle --linker {surface,bm25}`). The new **surface-form linker**
  matches entity *names* against the *question* (the right signal) instead of
  paragraph content. On 2WikiMultiHopQA (2,000 dev): link accuracy 50.1% →
  **59.5%**, end-to-end CookiX hits@10 0.340 → **0.378** — lifting CookiX from
  *below* the BM25 retriever (0.386) to **parity**, while still returning the
  reasoning path. Honest finding: entity linking remains the hard cap; clearing
  ~70%+ link accuracy (an LLM-assisted linker) is what flips it to an outright
  end-to-end win.

## [1.1.8] - 2026-05-29

### Changed
- **Sharper positioning for adoption** (README + PyPI landing page): a one-line
  value proposition, a PyPI version badge, a **"Who should use CookiX?"** section
  (when to use it / when not), an honest **when-to-reach-for-what** table (vector
  DB vs Neo4j/Kùzu vs GraphRAG vs CookiX), and the supply-chain example promoted
  as the headline real-world quickstart.

## [1.1.7] - 2026-05-29

### Added
- **Real-world example: software supply-chain impact analysis**
  (`examples/supply_chain.py`, `cookix demo deps`, `cookix serve --demo deps`).
  "Which services are reachable by this CVE, and through which dependency chain?"
  — a service `depends_on` a library that `depends_on` another that is
  `affected_by` a CVE. Computes the blast radius with the exact multi-hop path
  per service. A `supply_chain_db()` demo + a standalone script + a test.

## [1.1.6] - 2026-05-29

### Fixed
- **Graph canvas no longer renders blank.** The vis-network container used
  `height:100%`, which can resolve to 0 inside a CSS grid cell (so the canvas
  painted into nothing while the results panel worked). The graph now fills its
  wrapper via `position:absolute; inset:0`, with a `redraw()`/`fit()` nudge and an
  "afterDrawing" overlay-hide. Graph rendering is also now best-effort: if the viz
  library can't load, results/examples still work and a clear note is shown.

## [1.1.5] - 2026-05-29

### Changed
- **Explorer UIs now teach themselves.** The reasoning-path explorer auto-runs a
  demo query on load (highlighting a real multi-hop path) and offers **clickable
  example chips generated from whatever database is loaded** — so a first-time
  visitor sees CookiX working without knowing what to type. Results are redesigned
  with relation badges, the answer highlighted, and a graph legend. The 3D sheaf
  explorer auto-traces its default anchor→target on load. Both degrade gracefully
  when the 3D view is unavailable.

## [1.1.4] - 2026-05-29

### Fixed
- **Sheaf explorer dropdowns populate even if the 3D view fails.** `init()` called
  `initScene()` first, so any three.js/WebGL failure threw before the anchor/target
  `<select>`s were filled — leaving them empty. Controls and the server-side path
  trace are now wired *before* the best-effort 3D scene, which is wrapped in a
  try/catch that shows a note instead of blanking the page.

## [1.1.3] - 2026-05-29

### Fixed
- **Explorer UIs now work offline / behind firewalls.** The reasoning-path and
  3D sheaf explorers loaded `vis-network` and `three.js` from the unpkg CDN, so a
  blocked/offline browser saw a blank canvas. The libraries are now **vendored**
  under `static/vendor/` and served locally — no external requests. This also
  fixes the sheaf explorer's broken OrbitControls (the pinned `three@0.149`
  global `examples/js` build no longer exists upstream); vendored a matched
  `three@0.137` + OrbitControls pair instead.

## [1.1.2] - 2026-05-29

### Added
- **`python -m cookix`** now works as an alias for the `cookix` CLI (added
  `cookix/__main__.py`). Handy on Windows when the console-script shim isn't on
  PATH — `python -m cookix info` needs no PATH setup.

## [1.1.1] - 2026-05-29

### Fixed
- **PyPI README rendering** — the logo and demo media used repo-relative paths,
  which render on GitHub but break on PyPI. Switched all images to absolute
  raw-GitHub URLs so the project page on PyPI shows them.

## [1.1.0] - 2026-05-29

The hardening release: post-1.0 work toward production-readiness. Read-only
follower replicas, API-key roles + secure-by-default binding, WAL group-commit,
a load/soak harness, non-oracle entity-linking evaluation, release automation
(Docker + PyPI OIDC), an ops runbook, a Grafana dashboard, and model-based fuzz
tests. Single-node scope and the honest open items (Rust core, distributed HA,
lived production mileage) are unchanged — see ROADMAP.md.

### Added
- **Operational groundwork (Phase 19)** — an on-call `RUNBOOK.md`, a Grafana
  dashboard (`ops/grafana-dashboard.json`) for the `/metrics` endpoint, and
  model-based fuzz tests (`tests/test_fuzz.py`) that check the durable backend
  against a reference model under random ops + simulated crashes, and assert
  query robustness on random graphs.
- **Read-only follower replicas (Phase 17)** — `DurableBackend(path,
  read_only=True)` loads the primary's snapshot + WAL tail, refuses writes, and
  offers `refresh()` to follow the primary point-in-time (the read-scaling
  building block). Reads never hold a writable handle on the primary's log.
- **Non-oracle entity linking (Phase 18)** — `cookix eval --dataset 2wiki
  --no-oracle` chooses the anchor with a lexical BM25 entity linker instead of
  the gold one. Honest end-to-end result on 2WikiMultiHopQA: linker recovers the
  gold head 50.1% of the time and CookiX drops from hits@10 0.58 (oracle) to 0.34
  (linked, below BM25's 0.39) — entity linking is the open-domain bottleneck.
- **API-key roles + secure-by-default binding (Phase 16)** — keys map to
  `read`/`write`/`admin` (`COOKIX_API_KEYS="k:role,…"`); reads need `read`,
  mutations need `write` (`403` otherwise). `serve` now refuses to bind a
  non-loopback interface without auth unless `--insecure` /
  `COOKIX_ALLOW_INSECURE=1`.
- **WAL group-commit (Phase 14)** — concurrent writers share a single `fsync`
  instead of one apiece (`DurableBackend(..., group_commit=True)`, default on),
  correctness preserved in both modes. Measured ~3% here (the global write lock
  and GIL, not fsync, are the bottleneck on a cached filesystem); the payoff is
  larger on fsync-bound disks.
- **Load & soak harness (Phase 13)** — `cookix loadtest` (`cookix.eval.load`)
  starts the real HTTP server and drives it with N concurrent clients over real
  sockets, reporting throughput, p50/p95/p99 latency, error rate, and
  start/peak/end memory (cross-platform RSS) for leak detection. First run:
  130 req/s, 0 errors, p99 ~102 ms, no memory leak.
- **Release automation (Phase 12)** — a `Docker` CI workflow that builds, runs,
  smoke-tests (`/healthz` + `/readyz`), Trivy-scans, and (on tags) pushes the
  image to GHCR; and a `Release` workflow that builds + `twine check`s +
  clean-venv-verifies the wheel and publishes to PyPI via OIDC trusted publishing.
  Maintainer setup documented in `RELEASING.md`.

## [1.0.0] - 2026-05-29

First production release: a single-node topological-relational database that is
validated on external data, durable, secured, and distributed as stable
artifacts. See the "What 1.0 is — and is not" section of the README for the
honest scope. Highlights folded in from the development line below: external
2WikiMultiHopQA validation (typed traversal beats BM25 hits@10 0.58 vs 0.39),
the crash-safe `durable` backend, production server hardening, the typed client,
API + on-disk-format versioning, and an end-to-end production smoke test.

Out of scope for 1.0 (documented, not hidden): distributed/multi-node operation,
a proven retrieval benefit from the topological/sheaf layers (they stay optional
and ablatable), and the Rust hot-path core (a post-1.0 performance optimization —
the pure-Python engine already holds ~2 ms query latency to 50k objects).

### Added
- **Typed Python client** (`cookix.CookixClient`) — a dependency-free
  (stdlib-`urllib`) client over the stable HTTP wire API, with an injectable
  transport for testing. Plus `cookix.API_VERSION` (reported at `/api/info`), a
  documented SemVer/deprecation policy (`API_STABILITY.md`), and a **versioned,
  migration-guarded on-disk snapshot format** (`SNAPSHOT_FORMAT_VERSION`) that
  refuses a newer format and still reads the legacy layout.
- **Production server hardening** (`cookix.server.ServerConfig`, `COOKIX_*` env,
  `cookix serve --api-key/--rate-limit/--read-only`) — opt-in API-key auth
  (constant-time), per-client rate limiting, `k`/`max_hops`/body-size limits,
  read-only mode, structured JSON access logs, a dependency-free Prometheus
  `/metrics` endpoint, and `/healthz` + `/readyz` probes. Documented threat model
  in `SECURITY.md`; a hardened non-root `Dockerfile` ships in the repo.
- **Crash-safe `durable` storage backend** (`cookix.connect(path,
  backend="durable")`) — a write-ahead log (fsync-on-commit, CRC-framed
  torn-write tolerance), atomic snapshots (temp file + `os.replace`),
  all-or-nothing write-batch transactions (`with db.transaction(): …`),
  thread-safe single-writer locking, and backup/restore. Three backends now
  share the behavioural-parity contract (memory, durable, Kùzu).
- **Scaling benchmark** (`cookix eval --scale`, `cookix.eval.run_scale_benchmark`)
  — build cost, query latency and peak memory as the graph grows from 1k to 50k+
  objects. Query latency stays near-flat (~1.5→2.2 ms across a 50× size increase).
- **External multi-hop QA evaluation** (`cookix eval --dataset 2wiki --path …`,
  `cookix.eval.datasets`) — a real 2WikiMultiHopQA loader, an in-repo Okapi BM25
  baseline, a global knowledge graph built from gold evidence triples, and
  multi-hop answer/path metrics under the oracle entity-linking setting. On the
  first 2,000 dev examples, typed traversal beats BM25 hits@10 0.580 vs 0.386
  (+50% relative) with `path_match` 0.579. Ships with an offline fixture so the
  pipeline is exercised in CI without the dataset download.

### Changed
- **Geodesic search is now settle-once Dijkstra** with early-exit on a requested
  target: a node is never re-expanded once its minimum-cost path is fixed. Same
  results, far less work on large/dense graphs.
- **In-memory `save()` is now atomic** (temp file + `os.replace`), so a crash
  mid-write can no longer leave a corrupt snapshot.

### Fixed
- `Database` no longer discards a non-default backend when it happens to be empty
  (an empty backend is falsy via `__len__`; the constructor now tests `is None`).

## [0.2.0] - 2026-05-29

The evidence release: every research claim now has a reproducible study behind
it, the durable backend reaches in-memory parity, and the query path is measured.

### Added
- **HTTP server** (`cookix serve`, `cookix[server]` extra) — FastAPI app
  exposing `/api/info`, `/api/graph`, `/api/insert`, `/api/query`.
- **Reasoning-path explorer UI** — a browser graph view that highlights the
  typed path justifying each answer, with live ablation-mode switching.
- **3D sheaf explorer** (`/sheaf`, `/api/sheaf`, `/api/sheaf/trace`) — a Three.js
  view where each object's stalk is a unit vector on the sphere and each
  relation is a rotation; animates an anchor's meaning being carried along a
  reasoning path and shows the composition residual as the gap to the target.
- **Reproducible benchmark harness** (`cookix eval`) — synthetic relational
  corpus, fair vector-family (TF-IDF) and no-skill baselines, all ablations,
  deterministic from a single seed.
- **Extraction-quality study** (`cookix eval --extraction`) — gold-triple
  corpus with precision/recall/F1, relation-typing accuracy, and the measured
  per-edge `pʰ` multi-hop accuracy ceiling.
- **Learned sheaf restriction maps** (`cookix eval --sheaf`,
  `cookix.sheaf.set_learned_maps`) — per-relation orthogonal-Procrustes maps
  learned from edge evidence, with inverses tied to transposes; ~50–60%
  held-out composition-residual drop vs the random placeholder.
- **`TopoIndex`** — cosine-LSH approximate nearest-neighbour search over
  persistence signatures, with an exact fallback and a `recall_at_k` measure.
- **Performance benchmark** (`cookix eval --perf`) — per-ablation-mode
  end-to-end query latency (median/mean/p95) and throughput on the synthetic
  corpus; deterministic workload, honest about machine-dependent timings.

### Changed
- **Inverse relations are now virtual in single-hop lookup.** Querying a
  relation's inverse (e.g. `prevented_by`) resolves against incoming forward
  edges, so natural-language object-position queries like *"what prevents
  rain?"* return the subject without reverse edges being stored.
- **Kùzu backend hardened to in-memory parity** — a shared test battery pins
  identical dangling-target and incoming-edge semantics across both backends;
  edge targets are materialised lazily and traversable before insertion.
- **Ranking memoises per-query object lookups**, so adding the topology/sheaf
  layers no longer re-fetches the anchor once per candidate.

## [0.1.0] - 2026-05-29

First public release: a working Python-first reference implementation of the
NoVectDB paradigm.

### Added
- **Core data model** — Knowledge Object `K = (V, E, 𝒯, 𝒮)`, typed/directed/
  weighted edges, interpretable `QueryResult` with reasoning paths.
- **Controlled relation vocabulary** with algebraic properties (symmetry,
  transitivity, inverses) and user extensibility.
- **Storage backends** — in-memory (NetworkX, default, zero heavy deps) and an
  optional durable Kùzu backend, behind a common interface.
- **Query engine** implementing the NoVectDB pipeline (paper Algorithm 1):
  deterministic typed lookup, type-filtered geodesic BFS, and a composite
  distance over geodesic / topological / sheaf terms.
- **Ablation modes** (`graph`, `topo`, `sheaf`, `reasoning`) so each research
  layer's contribution can be measured against the graph-only baseline.
- **Topological layer** — persistent-homology signatures + TVS (optional,
  graceful degradation when `ripser`/`persim` are absent).
- **Sheaf layer** — composition residual with deterministic relation-typed
  restriction maps (experimental; learned maps are future work).
- **Relation extraction** — rule-based (dependency-free) and LLM-backed extractors.
- **MongoDB-style API** — `connect / insert / query / update / delete`,
  natural-language and structured queries, contradiction detection.
- **CLI** (`cookix info`, `cookix demo`), worked examples, and a pytest suite.

### Notes
- Paper benchmarks are not yet reproduced on public datasets; a reproducible
  evaluation harness with fair GraphRAG/KG baselines is the next priority.
