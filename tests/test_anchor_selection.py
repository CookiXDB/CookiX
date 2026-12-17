"""Anchor-selection arms: multi-anchor fusion and graph-consistency re-rank.

Pre-registered in docs/experiments/anchor-selection.md. These tests pin each
arm's behaviour on a tiny synthetic graph, including the fallback to the plain
surface linker when the arm is given a single candidate.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cookix.eval.datasets import (
    bootstrap_ci,
    load_2wiki,
    run_dataset_eval,
    to_markdown_dataset,
)
from cookix.eval.linking import (
    GraphRerankLinker,
    MultiAnchorLinker,
    SurfaceFormLinker,
    fuse_traversals,
    main,
    make_linker,
    path_score,
)
from cookix.model import QueryResult

FIXTURE = str(Path(__file__).parent / "fixtures" / "twowiki_sample.json")

# Two films share the token "war"; only "red war" has a director edge, so a
# question about a director should prefer it once the graph is consulted.
NODES = ["zed war", "red war", "jan kowal", "anna kowal", "warsaw"]
ADJ = {
    "red war": {("director", "jan kowal")},
    "jan kowal": {("director", "red war"), ("father", "anna kowal")},
    "anna kowal": {("father", "jan kowal")},
    "zed war": {("located in", "warsaw")},
    "warsaw": {("located in", "zed war")},
}


def _r(oid: str, dist: float) -> QueryResult:
    return QueryResult(object_id=oid, content="", score=dist)


# ----------------------------------------------------------- multi-anchor
def test_multi_anchor_k1_equals_surface():
    q = "Who directed zed war or red war?"
    surface = SurfaceFormLinker(NODES)
    ma = MultiAnchorLinker(NODES, k=1)
    assert ma.link(q) == surface.link(q)
    assert ma.anchors(q) == [(surface.link(q), 1.0)]


def test_multi_anchor_weights_are_relative_to_top():
    ma = MultiAnchorLinker(NODES, k=3)
    anchors = ma.anchors("Was zed war shot in warsaw like red war?")
    assert len(anchors) == 3
    assert anchors[0][1] == 1.0
    assert all(0.0 < w <= 1.0 for _, w in anchors)
    assert [w for _, w in anchors] == sorted((w for _, w in anchors), reverse=True)


def test_fuse_single_anchor_keeps_traversal_order():
    results = [_r("a", 0.5), _r("b", 0.5), _r("c", 2.0)]
    fused = fuse_traversals([(1.0, results)], k=10)
    assert [r.object_id for _, r in fused] == ["a", "b", "c"]


def test_fuse_scores_link_weight_times_path_score_and_takes_max():
    top = [_r("x", 1.0)]                 # 1.0 * 0.5 = 0.5
    second = [_r("y", 0.0), _r("x", 0.0)]  # 0.6 * 1.0 = 0.6 for both
    fused = fuse_traversals([(1.0, top), (0.6, second)], k=10)
    scores = {r.object_id: s for s, r in fused}
    assert scores["x"] == pytest.approx(0.6)  # max, not 0.5 + 0.6
    assert scores["y"] == pytest.approx(0.6)
    assert path_score(1.0) == pytest.approx(0.5)
    assert len(fuse_traversals([(1.0, top), (0.6, second)], k=1)) == 1


def test_fuse_lets_second_anchor_answer_when_top_anchor_reaches_nothing():
    fused = fuse_traversals([(1.0, []), (0.4, [_r("gold", 0.0)])], k=5)
    assert [r.object_id for _, r in fused] == ["gold"]


# ----------------------------------------------------------- graph re-rank
def test_graph_rerank_prefers_candidate_whose_neighbourhood_matches():
    q = "Who is the father of the director of war?"
    # Surface alone cannot separate the two films (same overlap, same length).
    surface = SurfaceFormLinker(NODES).rank_scored(q, 5)
    assert surface[0][1] == surface[1][1]
    assert SurfaceFormLinker(NODES).link(q) == "zed war"  # wrong film wins the tie
    gr = GraphRerankLinker(NODES, ADJ, top=20)
    assert gr.link(q) == "red war"  # 2-hop hood has 'director' and 'father'


def test_graph_rerank_top1_equals_surface():
    q = "Who is the father of the director of war?"
    assert GraphRerankLinker(NODES, ADJ, top=1).link(q) == SurfaceFormLinker(NODES).link(q)


def test_graph_rerank_neighbourhood_is_two_hops_both_directions():
    gr = GraphRerankLinker(NODES, ADJ)
    hood = gr.neighbourhood_tokens("red war")
    assert {"director", "jan", "kowal", "father", "anna"} <= hood
    assert "warsaw" not in hood


def test_graph_rerank_ignores_candidate_own_name_and_stopwords():
    # "war" is the candidate's own name and "the/of" are stopwords: no bonus.
    gr = GraphRerankLinker(["war a", "war b"], {"war b": {("of", "the war")}})
    assert gr.link("the war of") == SurfaceFormLinker(["war a", "war b"]).link("the war of")


def test_make_linker_builds_both_arms():
    assert make_linker("multi-anchor-5", NODES, {}).k == 5
    assert make_linker("graph-rerank", NODES, {}, adjacency=ADJ).top == 20
    with pytest.raises(ValueError):
        make_linker("graph-rerank", NODES, {})


# ----------------------------------------------------------- eval wiring
@pytest.mark.parametrize("linker", ["multi-anchor-1", "graph-rerank-1"])
def test_arms_with_one_candidate_match_surface_end_to_end(linker):
    ds = load_2wiki(FIXTURE)
    base = run_dataset_eval(ds, k=10, oracle_anchor=False, linker="surface", n_boot=0)
    arm = run_dataset_eval(ds, k=10, oracle_anchor=False, linker=linker, n_boot=0)
    assert [s.overall for s in arm.scores] == [s.overall for s in base.scores]
    assert arm.link_accuracy == base.link_accuracy


@pytest.mark.parametrize("linker", ["multi-anchor-3", "multi-anchor-5", "graph-rerank"])
def test_arms_run_end_to_end_with_ci_and_link_split(linker):
    ds = load_2wiki(FIXTURE)
    rep = run_dataset_eval(ds, k=10, oracle_anchor=False, linker=linker, n_boot=200)
    for s in rep.scores:
        lo, hi = s.ci
        assert 0.0 <= lo <= s.overall["hits@k"] <= hi <= 1.0
        n = sum(c for c, _ in s.link_split.values())
        assert n == rep.n_evaluable
    md = to_markdown_dataset(rep)
    assert "95% CI" in md and "link correct" in md


def test_bootstrap_ci_is_seeded_and_brackets_mean():
    vals = [1.0] * 30 + [0.0] * 70
    a = bootstrap_ci(vals, n_boot=2000, seed=0)
    assert a == bootstrap_ci(vals, n_boot=2000, seed=0)
    assert a[0] < 0.3 < a[1]
    assert bootstrap_ci([], n_boot=10) == (0.0, 0.0)
    assert bootstrap_ci([1.0] * 5, n_boot=10) == (1.0, 1.0)


def test_runner_writes_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["--path", FIXTURE, "--linker", "multi-anchor-3",
                 "--n-boot", "100", "--json", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["linker"] == "multi-anchor-3"
    assert data["bootstrap"] == {"n_boot": 100, "seed": 0}
    assert "hits@k" in capsys.readouterr().out
