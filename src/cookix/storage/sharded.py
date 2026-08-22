"""Sharded storage: N independent stores behind one backend interface.

The single-writer lock is the write bottleneck — Phase 14 measured that directly:
on Lustre, adding writers made throughput *fall* (1165 → 788 w/s) because they
serialise. Sharding attacks that structurally. Each shard is a complete store
with its own WAL and its own lock, so writers to different shards never contend.
N shards means N independent write paths.

Routing is by a stable hash of the object id, so a given id always lands in the
same shard and any process can compute where without coordination.

**The cost, stated plainly.** Two operations are not local:

* :meth:`out_edges` is local — it needs one object, and the owning shard has it.
* :meth:`in_edges` is **not**. Any node in any shard may point at the target, so
  it fans out to every shard. Cost is O(shards), and the engine uses it for
  inverse relations, so a query mixing inverse relations with many shards pays
  that on every hop.
* :meth:`__len__` and :meth:`all_ids` likewise touch every shard.

So sharding here buys write parallelism and capacity, not query locality. A graph
does not partition cleanly by key: edges cross shards, and traversal follows
edges. Anyone extending this to multiple *nodes* should read that as a warning —
what is a local fan-out here becomes N network round trips per hop there, which
is a distributed query engine, not a routing table.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

from ..model import Edge, KnowledgeObject
from .base import StorageBackend


def shard_for(obj_id: str, shards: int) -> int:
    """Which shard owns ``obj_id``.

    BLAKE2b rather than :func:`hash`, which is salted per process — routing has to
    agree across processes and runs, or two writers disagree about who owns a key
    and the same id ends up in two shards.
    """
    digest = hashlib.blake2b(obj_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % shards


class ShardedBackend(StorageBackend):
    """Route objects across ``shards`` durable stores under ``path``."""

    def __init__(self, path: str | Path, shards: int = 4, **backend_kwargs: object) -> None:
        if shards < 1:
            raise ValueError("shards must be >= 1")
        from .durable import DurableBackend

        self.root = Path(path)
        self.shards = shards
        self._backends: list[StorageBackend] = [
            DurableBackend(str(self.root / f"shard-{i:03d}"), **backend_kwargs)  # type: ignore[arg-type]
            for i in range(shards)
        ]

    # ------------------------------------------------------------------ #
    def _shard(self, obj_id: str) -> StorageBackend:
        return self._backends[shard_for(obj_id, self.shards)]

    def put(self, obj: KnowledgeObject) -> None:
        self._shard(obj.id).put(obj)

    def get(self, obj_id: str) -> KnowledgeObject | None:
        return self._shard(obj_id).get(obj_id)

    def delete(self, obj_id: str) -> bool:
        """Remove the object and every edge pointing at it, in any shard.

        The owning shard's ``delete`` handles the object and its own in-edges, but
        a shard that does not hold the object has nothing to key on: calling
        ``delete`` there is a no-op and leaves edges pointing at an id that no
        longer exists. Those references have to be pruned explicitly, source
        object by source object, or the graph keeps dangling cross-shard edges.
        """
        owner = shard_for(obj_id, self.shards)
        removed = self._backends[owner].delete(obj_id)

        for i, backend in enumerate(self._backends):
            if i == owner:
                continue
            for source_id, _edge in backend.in_edges(obj_id):
                source = backend.get(source_id)
                if source is None:
                    continue
                kept = [e for e in source.edges if e.target != obj_id]
                if len(kept) != len(source.edges):
                    source.edges = kept
                    backend.put(source)   # rewrite without the dangling edge
        return removed

    def __contains__(self, obj_id: str) -> bool:
        return obj_id in self._shard(obj_id)

    def __len__(self) -> int:
        return sum(len(b) for b in self._backends)

    def all_ids(self) -> Iterator[str]:
        for backend in self._backends:
            yield from backend.all_ids()

    def out_edges(self, obj_id: str) -> list[Edge]:
        # Local: the owning shard holds the object and therefore its out-edges.
        return self._shard(obj_id).out_edges(obj_id)

    def in_edges(self, obj_id: str) -> list[tuple[str, Edge]]:
        # Fan-out: any shard may contain a node pointing here. See the module
        # docstring — this is the operation sharding makes more expensive.
        found: list[tuple[str, Edge]] = []
        for backend in self._backends:
            found.extend(backend.in_edges(obj_id))
        return found

    def close(self) -> None:
        for backend in self._backends:
            backend.close()

    # ------------------------------------------------------------------ #
    def shard_sizes(self) -> list[int]:
        """Objects per shard — for checking the hash actually spreads the load."""
        return [len(b) for b in self._backends]
