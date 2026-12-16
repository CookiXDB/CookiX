# Pre-registration: anchor selection on 2WikiMultiHopQA

Written on 15 December 2026, before any run of these arms on real data. Nothing in this
file is a result. The run is executed later on Isambard; results go to
`results/isambard/<date>/` with Slurm job IDs and `sacct` end states, and the verdict goes
to `docs/paper/CLAIMS.md` whichever way it falls.

## Why this experiment

End to end, the surface linker picks the gold head entity first 57.2% of the time, but the
gold entity is in its top 20 candidates 99.1% of the time (`cookix eval --linker-recall`,
CLAIMS.md). The loss is in choosing among candidates, not in finding them. Both arms below
change only the choice. Neither is on the settled-negatives list: the shortlist stays at
20 (not a bigger shortlist), and no model is called (not LLM-assisted linking, not prompts).

## Hypotheses

- **H1 (multi-anchor).** Traversing from several top candidates and fusing the results
  recovers answers whose gold anchor was ranked 2nd to k-th, enough to raise end-to-end
  hits@10 above BM25.
- **H2 (graph re-rank).** Among the top 20 candidates, the gold anchor is the one whose
  2-hop neighbourhood shares words with the rest of the question (relation words such as
  "director" or "father", or a second entity's name). Re-ranking on that raises link
  accuracy and, through it, end-to-end hits@10 above BM25.
- **H0.** Neither arm beats BM25 by the rule below.

## Arms

All arms are deterministic and LLM-free. Code: `src/cookix/eval/linking.py`.

| arm | `--linker` | what it does |
|---|---|---|
| baseline | `surface` | `SurfaceFormLinker`, top-1 anchor (the current end-to-end path) |
| A1 | `multi-anchor-3` | top 3 surface candidates as anchors |
| A2 | `multi-anchor-5` | top 5 surface candidates as anchors |
| B | `graph-rerank` | re-rank the top 20 surface candidates, take the new top 1 |

Fixed details, not to be tuned after seeing data:

- **Multi-anchor weight.** Link weight = candidate's surface score / top surface score
  (top candidate weighs 1.0). Path score = 1 / (1 + traversal distance). Each reached
  entity gets `max` over anchors of link weight x path score (max, not sum, so hubs reached
  weakly from several anchors do not win). Stable sort, so k=1 reproduces the baseline
  ranking exactly. Each anchor's traversal is the same `db.query(k=10, max_hops=4)` call as
  the baseline.
- **Graph re-rank score.** Content words = question tokens minus a fixed function-word
  list minus the candidate's own name tokens. Neighbourhood tokens = name tokens of every
  entity within 2 hops (edges in both directions) plus the relation labels on those edges.
  Score = surface score + sum of IDF (same IDF table as the surface linker) over content
  words found in the neighbourhood. Ties keep surface order. top=1 reproduces the baseline.
- The graph is the one `build_graph` builds from the full dev set's gold triples, as in
  every earlier 2Wiki run.

Unit tests on a synthetic graph pin both behaviours and the k=1 / top=1 fallback:
`tests/test_anchor_selection.py`.

## Metric

- **Primary:** `cookix-graph` hits@10, non-oracle, per arm. BM25 hits@10 on the same
  examples in the same run is the comparator.
- **Uncertainty:** 95% percentile-bootstrap CI over examples, 10,000 resamples, seed 0
  (`bootstrap_ci` in `src/cookix/eval/datasets.py`). The arms are deterministic, so the
  bootstrap seed is the only seed; one run per arm.
- **Secondary, reported but not used for the verdict:** link accuracy, `cookix-reasoning`
  hits@10, MRR, path_match, and hits@10 split by whether the top anchor was the gold head
  entity (link correct vs link wrong). For multi-anchor the split uses the top-1 anchor.

## Dataset

2WikiMultiHopQA dev split, original schema, the **full** file (12,576 examples; evaluable
count is whatever `_evaluable` keeps and is reported by the run). No `--limit`. The
500-example subset behind the 0.366 vs 0.413 figure is not used for this verdict.

## Commands

Run each arm as one task inside a single pilot allocation on `brics.u6yu`
(`~/.claude/skills/pilot/SKILL.md`). Paths as in the CookiX Isambard setup:

```bash
PY=$SCRATCH/venvs/cookix/bin/python
DEV=$PROJECTDIR/datasets/2wiki/dev.json
OUT=$SCRATCH/cookix-anchor/$(date -u +%F); mkdir -p "$OUT"
cd $HOME/CookiX && git checkout feat/anchor-selection
for L in surface multi-anchor-3 multi-anchor-5 graph-rerank; do
  $PY -m cookix.eval.linking --path "$DEV" --linker "$L" --k 10 \
      --n-boot 10000 --seed 0 --json "$OUT/$L.json" > "$OUT/$L.md"
done
```

Each `$L.md` holds the table, CIs and link split; each `$L.json` holds the same numbers in
full. Pull both, with job IDs and `sacct` end states, into `results/isambard/<date>/`.

## Success rule (fixed in advance)

An arm **succeeds** only if its `cookix-graph` hits@10 is above BM25's on the full dev set
**and** the two 95% bootstrap CIs do not overlap (arm's lower bound > BM25's upper bound).
Each arm is judged on its own; with three arms, non-overlap is the deliberately
conservative test and no further correction is applied.

Anything else, including a higher point estimate with overlapping CIs, is recorded in
CLAIMS.md as a **negative**, and positioning stays "answers with a checkable path", not
"better than search". If an arm raises link accuracy without passing the rule, that is
reported as a secondary finding, not as success.

## What would invalidate a run

- A crash, an `sacct` state other than COMPLETED, or a run on fewer examples than the full
  file: rerun, do not report.
- Any change to the arm definitions above after a full-set result exists: that becomes a
  new, separately pre-registered experiment.
