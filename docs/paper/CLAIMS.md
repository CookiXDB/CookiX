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
| Under oracle linking, typed traversal beats BM25 on the **full** 2Wiki dev set | hits@10 **0.574** [0.565, 0.583] vs BM25 **0.376** [0.367, 0.384], 11,281 evaluable of 12,576, 95% bootstrap CI (10,000 resamples, seed 0). `cookix eval --dataset 2wiki --path dev.json --k 10`, Slurm job 9502675. Supersedes the 0.580 vs 0.386 subset figure. |
| Better anchor selection lifts end-to-end retrieval above BM25 on 2Wiki, under the pre-registered rule | Same run, job 9502675, `python -m cookix.eval.linking --linker <arm> --k 10 --n-boot 10000 --seed 0`: `multi-anchor-3` **0.552** [0.543, 0.561], `multi-anchor-5` **0.561** [0.552, 0.570], `graph-rerank` **0.399** [0.390, 0.408], against BM25 0.376 [0.367, 0.384] and the surface baseline 0.371 [0.362, 0.380]. Rule (`docs/experiments/anchor-selection.md`): above BM25 with a lower CI bound above BM25's upper bound (0.384). All three arms pass; `graph-rerank` passes by 0.006. Read with the three caveats in "Claims we cannot make". |
| Retrieval returns the justifying path; passage retrieval structurally cannot | `path_acc` 1.000 vs 0.000 (synthetic); `path_match` 0.579 vs n/a (2Wiki) |
| Relation *typing* is reliable; free-text *coverage* is not | extraction relation accuracy 1.000, recall 0.444 — `cookix eval --extraction` |
| Query latency is near-flat in graph size | **Median 0.911 ms at 1k to 1.458 ms at 10⁶ objects** (peak RSS 8.3 GiB at 10⁶), job 9438837 on a GH200 node; at 10⁷ objects the median is 1.608 ms with peak RSS 80 GiB. An earlier run, job 6088982, gave 0.897 → 1.490 ms. `cookix eval --scale --sizes 1000,10000,50000,200000,1000000`. Bare `--scale` stops at 20k. |
| Handles 10⁶ objects on one node | Job 9438837: median 1.458 ms, peak RSS 8.3 GiB at 10⁶ objects. Job 6088982 (earlier): 69 s ingest, 3121 MB traced, 8425 MB resident, 674 q/s. Quote the resident figure when sizing a deployment. |
| WAL group-commit helps on `fsync`-bound storage, by less than first reported | Lustre, job 9438837 (`fsync` 573-896 µs): **+254%, +260%, +404%** at 16 threads over three repeats. The earlier **+534%** did not reproduce, so it must not be quoted. Node-local `$LOCALDIR` on Isambard is a RAM tmpfs, where group-commit gave no gain (0 to -20%). `cookix eval --writes --path <dir>`. |
| Every acknowledged write survives a process kill | `ops/isambard/crash_inject.py` SIGKILLs a writer mid-stream and checks each acked id after recovery: 80 SIGKILL rounds, 0 acknowledged writes lost (job 9438837). Distinct from the in-process WAL-truncation tests, which prove replay rather than a dying process. |
| Sustains 331 req/s for 2 hours with zero errors | Job 9438837: 2.38 M requests over 2 h, 0 errors, 331 req/s. An earlier soak, job 6089743, gave 328 req/s and 2,358,636 requests. `cookix loadtest --objects 100000 --workers 16 --duration 7200`. |
| The durable backend survives crashes, torn writes and concurrent writers | crash-recovery, rollback, concurrency-stress and fuzz test batteries |
| A symmetric distance cannot represent an asymmetric relation | proved, for *metric-ranked* retrieval (see scope limits below) |

## Claims we cannot make

| Tempting claim | Why not |
|---|---|
| "Beats vector databases" | Too broad for what was measured. One encoder (all-MiniLM-L6-v2), one dataset, 500 examples, **under oracle linking**, and with the ranking asymmetry below. The defensible sentence is the row above: typed traversal beat a dense bi-encoder in that setting. It says nothing about a tuned dense retriever, a reranker, or a vector *database* as a system. |
| "An LLM linker closes the end-to-end gap" | **Refuted — it makes things worse.** `gpt-oss-20b` served locally on a GH200, 134 model calls, 0 failures, 3.7% unparsed, diverging from the top lexical candidate 41% of the time (so it *was* choosing): link accuracy **49.3%** against the surface linker's **57.5%**, CookiX **0.358** vs **0.381**. Eight points worse than exact name matching, with the gold anchor present in the shortlist 99.1% of the time. `cookix eval --dataset 2wiki --no-oracle --linker open`, job 6107454. |
| "…and earlier runs showed the same thing" | No — they showed nothing, and this matters more than the result. Four prior runs produced plausible numbers that were artefacts: `accelerate` missing; the model silently on CPU with every call timing out; no check that the model's reply was ever understood; and candidates presented in surface-score order, which produced **134 calls with zero departures from `candidates[0]`** — positional anchoring, not agreement. Only after shuffling the candidate order did the model make independent choices at all. Any linking number from before job 6107454 should be discarded. |
| "The candidate shortlist is what caps entity linking" | **Refuted.** Surface-linker recall@20 is **0.991** on 453 examples (recall@5 0.980, recall@1 0.572) — the gold anchor is nearly always among the candidates, so a better candidate generator buys almost nothing. `cookix eval --linker-recall --path dev.json`. |
| "Beats BM25 end-to-end" | It does not, and the position is now **worse than parity**. On the 500-example 2Wiki subset with the surface linker at 57.2% link accuracy: CookiX **0.366** vs BM25 **0.413** vs dense **0.400** — a loss to both. The earlier 0.378 vs 0.386 (2,000 examples) was parity; do not quote parity as the general result without saying which run produced it. **Full-set update (job 9502675, 11,281 evaluable):** the plain surface linker scores **0.371** [0.362, 0.380] against BM25 **0.376** [0.367, 0.384]. The intervals overlap, so this is parity on the full set, not a loss. The 0.366 vs 0.413 figure came from a 500-example slice; quote the full-set number. Only the improved-anchor arms beat BM25 (see "Claims we can make"). |
| "Validated end-to-end on HotpotQA or MuSiQue" | Both are **not usable** and must not be cited (HotpotQA 0.944 oracle, MuSiQue 0.996). Neither labels relations, so chains are reconstructed with the gold answer as the final node — measured, the answer is planted by the loader in **100%** of examples for both, against **56%** for 2Wiki's real Wikidata triples. The metric confirms the loader, not retrieval. Their baselines are degenerate for the same reason (BM25 0.224 and 0.045). |
| "CookiX beats plain search" | **No.** In every arm CookiX scores **0.0** on comparison and bridge-comparison questions, where BM25 scores about **0.9**. The gains over BM25 come only from compositional and inference questions. Any statement of the result must name the question types. |
| "Multi-anchor fixes entity linking" | **No.** Its gain comes from recovering when the link is wrong: hit rate on link-wrong questions is **0.443** (`multi-anchor-3`) and **0.465** (`multi-anchor-5`) against **0.008** for the surface linker, while on link-correct questions it is unchanged (0.628, 0.629 vs 0.627). It tries several starting points; it does not link better. |
| "`graph-rerank` is a clear win" | **No.** It lifts link accuracy from 58.7% to 61.4% and hits@10 from 0.371 to 0.399, and passes the rule by a margin of 0.006 on the CI lower bound. One seed, one dataset: treat it as a pass, not a robust effect. |
| "Validated on three datasets" | Three *run*; one is meaningful. Median nodes reachable within 4 hops is **2** on all three, so `hits@10` never ranks ten candidates. What Phase 18 needs is not a third passage-supervision dataset but one more with real relation labels. |
| "Strictly dominates vector retrieval for relational queries" | The advantage is conditional: `Prec ≲ ℓ · pʰ`. At measured p=0.444, ℓ=0.595 the condition **fails** (two-hop ≈ 0.117). State the condition or state nothing. |
| "The topological layer improves retrieval" | It has never changed a metric outside noise on any benchmark. |
| "Learned sheaf maps improve retrieval" | Negative result: 9/9 configurations below the noise floor against an identity control. See `--sheaf-probe`. |
| "Learned maps cut residual by 48–62%, so the layer works" | That measurement fitted maps on data *generated to be sheaf-consistent*. It shows Procrustes recovers a linear map when a linear map made the data. It is not evidence of retrieval signal. |
| "Any embedding exhibits a semantic gap for directed relations" | False. Holds for **metric-ranked** retrieval only. Asymmetric scorers — TransE, ComplEx, RotatE — are not metrics and escape it. Cite them. |
| "Precision collapse makes vector retrieval fail" | Concentration of measure applies to **isotropic** data. Learned embeddings are anisotropic and concentrate near low-dimensional manifolds, which is why cosine works at n=3072. Asymptotic caution, not observed failure mode. |
| "Group-commit gives ~3%" | Superseded. That was measured where `fsync` was cheap and concurrency low. See the row above. |
| "Handles 10⁷ objects" | Measured in job 9438837: median query 1.608 ms, peak RSS 80 GiB. One run, one node; no soak or crash test at that size. |
| "Memory is flat under load / there is no leak" | **Not established.** In the 2-hour soak, job 9438837, RSS rose from 557.5 to 645.8 MB (about 47 MB/h). Part or all of that may be the load-test harness keeping every latency sample, so it is not proven to be a server leak either. The earlier soak, job 6089743, grew +36 MB. Say the numbers; a soak that separates harness, allocator and server is still needed. |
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
8. **~~Anchor selection (pre-registered).~~ Done, rule met.** `multi-anchor-3`, `multi-anchor-5` and
   `graph-rerank` all beat BM25 end-to-end on the full 2Wiki dev set under the rule written
   before the run (`docs/experiments/anchor-selection.md`; job 9502675, 4 h 35 min, six
   parallel slots). Numbers in "Claims we can make". **Not established:** a second seed,
   any dataset other than 2Wiki, a dense baseline on the full set (weights not staged), the
   `bm25` linker, and why CookiX scores 0.0 on comparison questions (the largest remaining
   weakness). The surface link accuracy measured here, 58.7%, differs from the 57.2% in the
   pre-registration and has not been reconciled.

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
python -m cookix.eval.linking --path dev.json --linker surface --k 10 --n-boot 10000 --seed 0 --json out.json
# likewise --linker multi-anchor-3 | multi-anchor-5 | graph-rerank (anchor-selection experiment)
```

`dev.json` is the 2WikiMultiHopQA dev split in its original schema, not vendored here
(~56 MB).
