# Claim discipline (internal note)

What this project may and may not claim, and the measurement behind each. Internal
working note, not a publication. Its purpose is to stop overclaims being reintroduced —
an earlier draft of the paper contained several, and every one of them was the kind that
sounds reasonable while you are writing it.

## The rule

**No number appears in the paper that a command in this repository cannot produce.**
Each figure in the paper names its command. If a comparison has not been run, the paper
says so in its own words rather than leaving a gap a reader will fill in generously.

## Claims we can make

| Claim | Evidence |
|---|---|
| Typed traversal beats strong lexical retrieval on multi-hop questions **under oracle entity linking** | 2Wiki, hits@10 0.580 vs BM25 0.386, `path_match` 0.579 — `cookix eval --dataset 2wiki` |
| Typed traversal also beats a **dense bi-encoder** under oracle entity linking | 2Wiki (500-example subset, 453 evaluable): hits@10 **0.578** vs dense **0.400** vs BM25 0.413 — `cookix eval --dataset 2wiki --path dev.json --k 10 --limit 500 --dense`. Measured on Isambard, job 6088682. Read with the ranking-asymmetry caveat in scope limits. |
| A dense retriever does **not** beat BM25 on this task | 0.400 vs 0.413, same run. TF-IDF/BM25 standing in for the dense family was a fair approximation after all — but that is now measured rather than assumed. |
| Retrieval returns the justifying path; passage retrieval structurally cannot | `path_acc` 1.000 vs 0.000 (synthetic); `path_match` 0.579 vs n/a (2Wiki) |
| Relation *typing* is reliable; free-text *coverage* is not | extraction relation accuracy 1.000, recall 0.444 — `cookix eval --extraction` |
| Query latency is near-flat in graph size | **0.897 → 1.490 ms across 1k → 10⁶ objects** — 1.66× for a 1000× larger graph, p95 within 5% of median at every rung. `cookix eval --scale --sizes 1000,10000,50000,200000,1000000`, job 6088982 on a GH200 node. Bare `--scale` stops at 20k. |
| Handles 10⁶ objects on one node | 10⁶ objects / 4×10⁶ edges built in 69 s, 3121 MB traced, **8425 MB resident**, 674 q/s — same run. Quote the resident figure when sizing a deployment. |
| WAL group-commit is a large win on `fsync`-bound storage | Lustre (`fsync` 1019 µs): **+97.7%/+131.1%/+534%** at 4/8/16 threads; without it throughput *falls* 1165 → 788 w/s as writers are added. Local disk (`fsync` 70 µs): +84–136%. Neutral at 1 thread. `cookix eval --writes --path <dir>`. The 16-thread Lustre figure is superlinear vs 8 and wants repeating. |
| Every acknowledged write survives a process kill | `ops/isambard/crash_inject.py` SIGKILLs a writer mid-stream and checks each acked id after recovery; 5/5 rounds locally with zero loss. Distinct from the in-process WAL-truncation tests, which prove replay rather than a dying process. |
| Sustains 328 req/s for 2 hours with zero errors | Job 6089743: 7,200 s, 16 clients, 100 k objects, 2,358,636 requests, 0 errors, p99 375 ms. `cookix loadtest --objects 100000 --workers 16 --duration 7200`. |
| The durable backend survives crashes, torn writes and concurrent writers | crash-recovery, rollback, concurrency-stress and fuzz test batteries |
| A symmetric distance cannot represent an asymmetric relation | proved, for *metric-ranked* retrieval (see scope limits below) |

## Claims we cannot make

| Tempting claim | Why not |
|---|---|
| "Beats vector databases" | Too broad for what was measured. One encoder (all-MiniLM-L6-v2), one dataset, 500 examples, **under oracle linking**, and with the ranking asymmetry below. The defensible sentence is the row above: typed traversal beat a dense bi-encoder in that setting. It says nothing about a tuned dense retriever, a reranker, or a vector *database* as a system. |
| "An LLM linker closes the end-to-end gap" | **Refuted — it makes things worse.** `gpt-oss-20b` served locally on a GH200, 134 model calls, 0 failures, 3.7% unparsed, diverging from the top lexical candidate 41% of the time (so it *was* choosing): link accuracy **49.3%** against the surface linker's **57.5%**, CookiX **0.358** vs **0.381**. Eight points worse than exact name matching, with the gold anchor present in the shortlist 99.1% of the time. `cookix eval --dataset 2wiki --no-oracle --linker open`, job 6107454. |
| "…and earlier runs showed the same thing" | No — they showed nothing, and this matters more than the result. Four prior runs produced plausible numbers that were artefacts: `accelerate` missing; the model silently on CPU with every call timing out; no check that the model's reply was ever understood; and candidates presented in surface-score order, which produced **134 calls with zero departures from `candidates[0]`** — positional anchoring, not agreement. Only after shuffling the candidate order did the model make independent choices at all. Any linking number from before job 6107454 should be discarded. |
| "The candidate shortlist is what caps entity linking" | **Refuted.** Surface-linker recall@20 is **0.991** on 453 examples (recall@5 0.980, recall@1 0.572) — the gold anchor is nearly always among the candidates, so a better candidate generator buys almost nothing. `cookix eval --linker-recall --path dev.json`. |
| "Beats BM25 end-to-end" | It does not, and the position is now **worse than parity**. On the 500-example 2Wiki subset with the surface linker at 57.2% link accuracy: CookiX **0.366** vs BM25 **0.413** vs dense **0.400** — a loss to both. The earlier 0.378 vs 0.386 (2,000 examples) was parity; do not quote parity as the general result without saying which run produced it. |
| "Validated end-to-end on HotpotQA or MuSiQue" | Both are **not usable** and must not be cited (HotpotQA 0.944 oracle, MuSiQue 0.996). Neither labels relations, so chains are reconstructed with the gold answer as the final node — measured, the answer is planted by the loader in **100%** of examples for both, against **56%** for 2Wiki's real Wikidata triples. The metric confirms the loader, not retrieval. Their baselines are degenerate for the same reason (BM25 0.224 and 0.045). |
| "Validated on three datasets" | Three *run*; one is meaningful. Median nodes reachable within 4 hops is **2** on all three, so `hits@10` never ranks ten candidates. What Phase 18 needs is not a third passage-supervision dataset but one more with real relation labels. |
| "Strictly dominates vector retrieval for relational queries" | The advantage is conditional: `Prec ≲ ℓ · pʰ`. At measured p=0.444, ℓ=0.595 the condition **fails** (two-hop ≈ 0.117). State the condition or state nothing. |
| "The topological layer improves retrieval" | It has never changed a metric outside noise on any benchmark. |
| "Learned sheaf maps improve retrieval" | Negative result: 9/9 configurations below the noise floor against an identity control. See `--sheaf-probe`. |
| "Learned maps cut residual by 48–62%, so the layer works" | That measurement fitted maps on data *generated to be sheaf-consistent*. It shows Procrustes recovers a linear map when a linear map made the data. It is not evidence of retrieval signal. |
| "Any embedding exhibits a semantic gap for directed relations" | False. Holds for **metric-ranked** retrieval only. Asymmetric scorers — TransE, ComplEx, RotatE — are not metrics and escape it. Cite them. |
| "Precision collapse makes vector retrieval fail" | Concentration of measure applies to **isotropic** data. Learned embeddings are anisotropic and concentrate near low-dimensional manifolds, which is why cosine works at n=3072. Asymptotic caution, not observed failure mode. |
| "Group-commit gives ~3%" | Superseded. That was measured where `fsync` was cheap and concurrency low. See the row above. |
| "Handles 10⁷ objects" | 10⁶ measured (was 5×10⁴). At the observed 3.1 KB/object traced and ~8.4 KB/object resident, 10⁷ would need ~84 GB resident — inside one node's 460 GB, but unmeasured, and ingest would be ~11 minutes. |
| "Memory is flat under load / there is no leak" | Growth over a 2-hour soak was **+36 MB across 2.36 M requests** (~16 bytes/request). Small, but not zero. Say the number; a longer soak is needed to separate allocator behaviour from a slow leak. |
| "Memory is ~3 KB/object" | That is the `tracemalloc` figure, which counts Python allocations only. Resident is ~8.4 KB/object — 2.7× higher at 10⁶. Quote resident for capacity planning. |
| "Validated on three multi-hop datasets" | Loaders exist for three; only 2Wiki has been run. And HotpotQA/MuSiQue cannot test the *typed* traversal claim at all — they carry no relation labels, so their chains are untyped reconstructions. Three datasets for hits@k, one for `path_match`. |
| "Rust core makes CookiX faster" | The crate exists, is parity-tested (32 tests, identical rankings) and is **~1.0x** — 1.16x/0.89x/1.06x at 3k/10k/30k nodes. Profiled: the Rust traversal is **4.1%** of a query, 95.9% is Python result marshalling, so Amdahl caps the gain at ~1.04x. The geodesic loop is not the hot path. |
| "HNSW over persistence diagrams" | It is cosine LSH. |
| "Uses a small local LLM for extraction" | Rule-based keyword extractor, or an API-backed extractor. No local model. |
| "Every finite-diagram query has a well-defined answer" (category theory) | The supporting claim — that the knowledge category has all finite limits and colimits when the graph is finite and connected — is false. A free category on a finite graph generally has neither. Dropped; it carried no operational content. |

## Scope limits worth restating

- **Oracle linking is a real setting but not an end-to-end one.** Never quote 0.580
  without saying "under oracle entity linking" in the same breath.
- **A returned path is a claim, not a proof.** Traversal from a wrong anchor fails
  confidently and emits a clean typed path. The interpretability benefit inverts into a
  liability when the graph or anchor is wrong.
- **The oracle comparison is not like-for-like, and the asymmetry is large.** Measured on
  the 500-example subsets: median nodes reachable within 4 hops is **2**, and **100%** of
  anchors reach fewer than 10 (2Wiki 4,203 nodes, MuSiQue 6,672). So `hits@10` never ranks
  ten candidates for CookiX — it asks whether traversal reached the answer at all — while
  BM25 and the dense encoder rank thousands of documents. CookiX is also handed a graph
  built from the gold evidence. State this wherever 0.578/0.580 appears; it does not
  invalidate the number, it bounds what the number means.
- **Multiplicative fragility is structural.** Traversal accuracy is multiplicative in
  extraction and linking accuracy; lexical and dense retrieval degrade gracefully. This
  is a property of the architecture, not a bug awaiting a fix.

## Open experiments, in value order

1. **~~Dense-retrieval baseline, keyed run.~~ Done** (job 6088682): 0.578 vs 0.400 oracle,
   0.366 vs 0.400 end-to-end, on 500 2Wiki examples with all-MiniLM-L6-v2 on CPU. What is
   still open: a **stronger encoder** (MiniLM is the small end), the **full 12,576-example**
   run rather than a subset, and a **reranker**, any of which could move the dense column.
2. **~~LLM linker.~~ Done, and negative — the model is *worse* than lexical matching.**
   `gpt-oss-20b` reached **49.3%** link accuracy against the surface linker's
   **57.5%** (CookiX 0.358 vs 0.381), diverging from the top lexical candidate 41% of
   the time, so it was genuinely choosing. With the gold anchor in the shortlist 99.1%
   of the time, it had every opportunity and still degraded the result.
   What is *not* established: that no prompt or model could do better. The reply
   format is still not fully obeyed (3.7% of replies leak reasoning instead of
   answering), the candidate keys are normalised so disambiguators are lost, and only
   one model at one size was tried. What *is* established is that this is not
   low-hanging fruit, and that four earlier runs of this same experiment produced
   numbers that were artefacts rather than measurements — see the row above.
   **Follow-up, also negative:** showing the model original titles
   (`Polish-Russian War (film)`) instead of normalised keys (`polish russian war
   film`) gave **48.5%** — no better than the 49.3% with keys. So candidate
   legibility was not the constraint either. Four hypotheses tested, four refuted:
   shortlist recall (0.991), instrumentation (3.7% unmatched), positional anchoring
   (fixed, divergence 0% → 41%), and legibility. The remaining honest reading is
   that this model chooses worse than lexical matching on this task, and closing
   the end-to-end gap needs a different idea rather than a better version of this
   one.

3. **LLM extractor, quantified.** How much of the 0.444 recall ceiling it recovers.
4. **Neural stalks for the sheaf probe.** The one substantive untried variable in the
   negative result; the harness takes them as a drop-in.
5. **A dataset that can actually test the typed claim beyond 2Wiki.** MuSiQue and HotpotQA
   cannot: no relation labels, so reconstructed chains make reachability trivial (see
   above). This needs a relation-labelled multi-hop set, or extraction-based chains scored
   against gold — not another passage-supervision dataset.
6. **HotpotQA, keyed run.** Loader shipped, never run: `curtis.ml.cmu.edu` was unreachable
   on both ports from two networks, so the split could not be fetched.
7. **~~MuSiQue, keyed run.~~** Run, and the result is unusable — see above.

## Reproducing every number in the paper

```bash
cookix eval --seed 0 --worlds 40 --k 5                          # synthetic corpus
cookix eval --dataset 2wiki --path dev.json --k 10              # oracle-linked
cookix eval --dataset 2wiki --path dev.json --no-oracle --linker surface
cookix eval --extraction                                        # extraction ceiling
cookix eval --sheaf-probe --path dev.json --dim 32              # the negative result
cookix eval --dataset 2wiki --path dev.json --k 10 --limit 500 --dense
cookix eval --dataset 2wiki --path dev.json --k 10 --limit 500 --no-oracle --dense
cookix eval --perf                                              # per-mode latency
cookix eval --scale --sizes 1000,10000,50000                    # scaling table
cookix loadtest                                                 # server under load
```

`dev.json` is the 2WikiMultiHopQA dev split in its original schema, not vendored here
(~56 MB).
