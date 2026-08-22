"""Sharded backend tests.

Sharding buys write parallelism (N independent locks) at the cost of two
operations no longer being local. These tests pin down both halves: that routing
is stable and traversal still works across shard boundaries, and that the
fan-out operations actually find what lives in other shards.
"""

from __future__ import annotations

import pytest

import cookix
from cookix.engine import QueryEngine
from cookix.model import Edge, KnowledgeObject
from cookix.storage.sharded import ShardedBackend, shard_for


def _obj(oid: str, target: str | None = None) -> KnowledgeObject:
    edges = [Edge(relation="causes", target=target)] if target else []
    return KnowledgeObject(id=oid, content=f"content {oid}", edges=edges)


def test_routing_is_stable_across_processes():
    """Routing must not depend on `hash()`, which is salted per process.

    If two writers disagreed about which shard owns a key, the same id would end
    up in two shards. These are golden values: a regression to `hash()` breaks
    them immediately.
    """
    assert shard_for("umbrella", 4) == shard_for("umbrella", 4)
    assert shard_for("umbrella", 8) == 5
    assert shard_for("rain", 8) == 5
    assert shard_for("wet_coat", 8) == 7
    # Different ids land in different shards (the hash spreads at all).
    assert len({shard_for(f"k{i}", 8) for i in range(50)}) > 1


def test_objects_spread_across_shards(tmp_path):
    b = ShardedBackend(tmp_path / "s", shards=4)
    for i in range(400):
        b.put(_obj(f"k{i}"))
    sizes = b.shard_sizes()
    assert sum(sizes) == 400 == len(b)
    # No shard should be empty or hold everything — that would mean the hash is
    # not distributing and sharding buys nothing.
    assert all(s > 400 // 16 for s in sizes), sizes
    b.close()


def test_traversal_crosses_shard_boundaries(tmp_path):
    """The engine must not be able to tell that storage is sharded."""
    b = ShardedBackend(tmp_path / "s", shards=4)
    chain = ["umbrella", "rain", "wet_coat", "mildew"]
    for i, node in enumerate(chain):
        b.put(_obj(node, chain[i + 1] if i + 1 < len(chain) else None))
    # Confirm the chain really does span more than one shard, or the test is void.
    assert len({shard_for(n, 4) for n in chain}) > 1

    results = QueryEngine(b).geodesic_paths("umbrella", target="mildew")
    assert results, "no path found across shards"
    assert [s.relation for s in results[0].path] == ["causes"] * 3
    b.close()


def test_in_edges_fans_out_to_every_shard(tmp_path):
    """The operation sharding makes expensive — and it must still be correct."""
    b = ShardedBackend(tmp_path / "s", shards=8)
    # Point many sources at one target, so the sources land in several shards.
    for i in range(40):
        b.put(_obj(f"src{i}", "target"))
    b.put(_obj("target"))
    assert len({shard_for(f"src{i}", 8) for i in range(40)}) > 1

    incoming = b.in_edges("target")
    assert len(incoming) == 40, "fan-out missed sources in other shards"
    assert {s for s, _ in incoming} == {f"src{i}" for i in range(40)}
    b.close()


def test_delete_removes_edges_held_in_other_shards(tmp_path):
    b = ShardedBackend(tmp_path / "s", shards=8)
    for i in range(20):
        b.put(_obj(f"src{i}", "victim"))
    b.put(_obj("victim"))
    assert b.delete("victim") is True
    assert b.get("victim") is None
    # Edges pointing at the deleted node must be gone from every shard.
    assert b.in_edges("victim") == []
    b.close()


def test_all_ids_covers_every_shard(tmp_path):
    b = ShardedBackend(tmp_path / "s", shards=4)
    expected = {f"k{i}" for i in range(60)}
    for oid in expected:
        b.put(_obj(oid))
    assert set(b.all_ids()) == expected
    assert all(oid in b for oid in expected)
    b.close()


def test_one_shard_behaves_like_a_plain_store(tmp_path):
    b = ShardedBackend(tmp_path / "s", shards=1)
    b.put(_obj("a", "b"))
    b.put(_obj("b"))
    assert len(b) == 2
    assert [e.target for e in b.out_edges("a")] == ["b"]
    b.close()


def test_zero_shards_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="shards must be >= 1"):
        ShardedBackend(tmp_path / "s", shards=0)


def test_reachable_through_connect(tmp_path):
    db = cookix.connect(str(tmp_path / "db"), backend="sharded", shards=4)
    db.insert({"_id": "umbrella", "content": "blocks rain",
               "edges": [("prevents", "rain")]})
    db.insert({"_id": "rain", "content": "water", "edges": [("causes", "wet_coat")]})
    db.insert({"_id": "wet_coat", "content": "soaked"})
    results = db.query(anchor="umbrella", target="wet_coat", mode="reasoning")
    assert results and results[0].object_id == "wet_coat"
    assert sum(db.storage.shard_sizes()) == 3


def test_unknown_backend_names_sharded_in_the_error():
    from cookix.storage import get_backend

    with pytest.raises(ValueError, match="sharded"):
        get_backend("nonsense")
