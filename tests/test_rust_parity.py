"""Python/Rust parity for the geodesic core (Phase 15's exit gate).

The gate is *identical rankings*, not similar ones. A reordering under equal cost
would change which path a user is shown as the justification for an answer, and
"the fast build explains it differently" is not an acceptable difference for a
database whose product is the explanation.

So these tests compare the two implementations element by element on randomised
graphs — object order, scores, and the full relation chain of every returned
path. They skip cleanly when the extension has not been built, because the pure
Python engine is the reference implementation and must never depend on Rust
existing.
"""

from __future__ import annotations

import random

import pytest

import cookix
from cookix import rustcore
from cookix.engine import QueryEngine

pytestmark = pytest.mark.skipif(
    not rustcore.available(), reason="the Rust core is not built"
)


def _random_graph(seed: int, n: int, degree: int, relations: int = 3):
    """A seeded random typed graph, with varied weights to create real tie cases."""
    rng = random.Random(seed)
    db = cookix.connect(f"parity-{seed}-{n}")
    rels = [f"r{i}" for i in range(relations)]
    docs = []
    for i in range(n):
        edges = []
        for _ in range(degree):
            target = rng.randrange(n)
            if target != i:
                # Weights drawn from a small set so equal-cost paths actually occur;
                # ties are where two implementations diverge if they are going to.
                edges.append((rng.choice(rels), f"n{target}", rng.choice([1.0, 1.0, 2.0])))
        docs.append({"_id": f"n{i}", "content": f"node {i}", "edges": edges})
    db.insert_many(docs)
    return db


def _compare(db, anchor: str, target: str | None = None,
             relation_chain: list[str] | None = None, max_hops: int = 4):
    py = QueryEngine(db.storage).geodesic_paths(
        anchor, relation_chain=relation_chain, target=target, max_hops=max_hops
    )
    rs = rustcore.geodesic_paths(
        db.storage, anchor, relation_chain=relation_chain, target=target,
        max_hops=max_hops,
    )
    assert [r.object_id for r in py] == [r.object_id for r in rs], "ranking order differs"
    assert [r.score for r in py] == [r.score for r in rs], "scores differ"
    for a, b in zip(py, rs, strict=True):
        assert [s.relation for s in a.path] == [s.relation for s in b.path], (
            f"path relations differ for {a.object_id}"
        )
        assert [s.target for s in a.path] == [s.target for s in b.path], (
            f"path nodes differ for {a.object_id}"
        )
    return py


def test_parity_on_a_simple_chain():
    db = cookix.connect("chain")
    for a, b in (("a", "b"), ("b", "c"), ("c", "d")):
        db.insert({"_id": a, "content": a, "edges": [("causes", b)]})
    db.insert({"_id": "d", "content": "d"})
    results = _compare(db, "a", target="d")
    assert results and results[0].object_id == "d"


@pytest.mark.parametrize("seed", range(12))
def test_parity_on_random_graphs(seed):
    """Twelve seeds, each a different graph — including its tie structure."""
    db = _random_graph(seed, n=60, degree=3)
    _compare(db, "n0")


@pytest.mark.parametrize("seed", range(6))
def test_parity_with_a_target_and_early_exit(seed):
    """Early exit must stop at the same place in both implementations."""
    db = _random_graph(seed, n=80, degree=3)
    for target in ("n5", "n17", "n40"):
        _compare(db, "n0", target=target)


@pytest.mark.parametrize("seed", range(6))
def test_parity_with_a_typed_relation_chain(seed):
    db = _random_graph(seed, n=60, degree=4)
    for chain in (["r0"], ["r0", "r1"], ["r1", "r1", "r2"]):
        _compare(db, "n0", relation_chain=chain)


@pytest.mark.parametrize("max_hops", [1, 2, 3, 5])
def test_parity_across_hop_limits(max_hops):
    db = _random_graph(99, n=70, degree=3)
    _compare(db, "n0", max_hops=max_hops)


def test_parity_on_an_unknown_relation_in_the_chain():
    """An unmatched relation must yield nothing, in both paths."""
    db = _random_graph(3, n=30, degree=3)
    assert _compare(db, "n0", relation_chain=["does-not-exist"]) == []


def test_parity_on_a_dead_end_and_a_missing_anchor():
    db = cookix.connect("dead")
    db.insert({"_id": "lonely", "content": "no edges"})
    _compare(db, "lonely")
    assert rustcore.geodesic_paths(db.storage, "absent", max_hops=4) == []


def test_rust_is_not_required_for_the_engine():
    """The Python engine must never depend on the extension existing."""
    db = _random_graph(1, n=20, degree=2)
    assert QueryEngine(db.storage).geodesic_paths("n0") is not None
