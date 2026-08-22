"""Optional Rust acceleration for the geodesic inner loop.

Loaded if the compiled extension is importable, ignored otherwise, so the pure
Python engine remains the reference implementation and the only thing that must
exist. The Rust core is a constant-factor optimisation of an algorithm that is
already settle-once with early exit — it changes speed, never results.

Which is the contract worth stating precisely: **identical rankings, including
tie order.** Not "close". A reordering under equal cost would change which path a
user is shown as the justification for an answer, and "the fast path explains it
differently" is not an acceptable difference for a database whose product is the
explanation. :mod:`tests.test_rust_parity` asserts that on randomised graphs.

Enable/disable explicitly with ``COOKIX_RUST=1`` / ``COOKIX_RUST=0``; unset means
use it when available.
"""

from __future__ import annotations

import os
from typing import Any

_core: Any | None
try:  # pragma: no cover - depends on whether the extension was built
    import cookix_core as _core  # type: ignore[no-redef]
except ImportError:
    _core = None


def _env_preference() -> bool | None:
    raw = os.environ.get("COOKIX_RUST")
    if raw is None or raw == "":
        return None
    return raw not in ("0", "false", "no")


def available() -> bool:
    """Whether the Rust core is compiled, importable and not disabled."""
    if _core is None:
        return False
    pref = _env_preference()
    return True if pref is None else pref


def version() -> str | None:
    """The extension's version, or None when it is not in use."""
    if not available():
        return None
    return getattr(_core, "__version__", "unknown")


def geodesic(
    adjacency: list[list[tuple[int, float, int]]],
    anchor: int,
    max_hops: int,
    target: int | None = None,
    relation_chain: list[int] | None = None,
) -> tuple[list[tuple[int, float, int, int]], list[tuple[int, int, int]]]:
    """Run the Rust traversal over pre-resolved integer adjacency.

    The caller resolves ids and relations to indices before calling, for two
    reasons: it keeps string handling (and its allocation cost) out of the hot
    loop, and it means iteration order is fixed by Python, so the two
    implementations cannot silently disagree about edge order.
    """
    if _core is None:  # pragma: no cover - guarded by available()
        raise RuntimeError("the Rust core is not built; use the Python path")
    return _core.geodesic(adjacency, anchor, max_hops, target, relation_chain)


# --------------------------------------------------------------------------- #
# Bridge: a *prepared* graph, resolved once and queried many times.
#
# The first version of this resolved the reachable neighbourhood on every call,
# which made the extension 11-17x *slower* than pure Python: it added a large
# Python-level pass in front of the very loop it was meant to accelerate, while
# the Python traversal explores lazily and exits early. Moving an inner loop to
# Rust is worthless if you pay more to feed it than it saves.
#
# So resolution is amortised instead. A database's graph changes rarely relative
# to how often it is queried, so paying O(graph) once and O(frontier) per query
# is the right trade — but it means the prepared graph is a *snapshot*, and
# mutating the store invalidates it. `prepare()` is explicit about that rather
# than pretending to be transparent.
# --------------------------------------------------------------------------- #
class PreparedGraph:
    """A graph resolved to integer adjacency for repeated Rust traversals.

    Node indices are assigned in **lexicographic id order**, which is not
    cosmetic: Python's heap holds ``(cost, node_id, ...)`` and breaks ties by
    comparing id strings, while Rust compares integer indices. They agree only if
    index order matches string order. Getting it wrong silently reorders
    equal-cost results instead of failing.
    """

    def __init__(self, storage: Any) -> None:
        self.order: list[str] = sorted(storage.all_ids())
        self.index: dict[str, int] = {n: i for i, n in enumerate(self.order)}
        self.relations: dict[str, int] = {}
        self.rel_names: dict[int, str] = {}
        self.adjacency: list[list[tuple[int, float, int]]] = []
        self._content: list[str] = []

        for node in self.order:
            obj = storage.get(node)
            self._content.append(obj.content if obj else "")
            row: list[tuple[int, float, int]] = []
            for edge in storage.out_edges(node):
                target = self.index.get(edge.target)
                if target is None:
                    continue  # an edge to an object that is not stored
                rel = self.relations.get(edge.relation)
                if rel is None:
                    rel = len(self.relations)
                    self.relations[edge.relation] = rel
                    self.rel_names[rel] = edge.relation
                row.append((target, float(edge.weight), rel))
            self.adjacency.append(row)

        # Hand the adjacency to Rust *once*. Without this the per-query cost is
        # proportional to the whole graph, because PyO3 re-converts the argument
        # on every call — which measured 1.5x slower than pure Python.
        self._graph = _core.Graph(self.adjacency) if _core is not None else None

    def __len__(self) -> int:
        return len(self.order)

    def geodesic_paths(
        self,
        anchor: str,
        relation_chain: list[str] | None = None,
        target: str | None = None,
        max_hops: int = 4,
    ) -> list[Any]:
        """Traverse in Rust, returning exactly what the Python engine returns."""
        from .model import QueryResult, ReasoningStep

        if anchor not in self.index:
            return []

        chain_ids: list[int] | None = None
        if relation_chain is not None:
            # Must be unsigned (Rust takes Vec<usize>) and must not collide with a
            # real id, which len(relations) satisfies since ids are 0..len-1.
            unknown = len(self.relations)
            chain_ids = [self.relations.get(r, unknown) for r in relation_chain]

        settled, steps = self._graph.geodesic(
            self.index[anchor],
            max_hops,
            self.index.get(target) if target is not None else None,
            chain_ids,
        )

        # Map node -> its step parent once, so path rebuilding is linear overall
        # rather than a scan of `settled` per result.
        parent_of = {node: parent for node, _cost, _hop, parent in settled}
        anchor_idx = self.index[anchor]

        results = []
        for node_idx, cost, _hop, _parent in settled:
            chain: list[tuple[int, int, int]] = []
            cursor = parent_of.get(node_idx, _NO_PARENT)
            guard = 0
            while cursor != _NO_PARENT and cursor < len(steps) and guard <= max_hops:
                src, rel, dst = steps[cursor]
                chain.append((src, rel, dst))
                if src == anchor_idx:
                    break
                cursor = parent_of.get(src, _NO_PARENT)
                guard += 1
            chain.reverse()
            path = [
                ReasoningStep(self.order[src], self.rel_names[rel], self.order[dst],
                              self._weight(src, dst, rel))
                for src, rel, dst in chain
            ]
            results.append(QueryResult(
                object_id=self.order[node_idx],
                content=self._content[node_idx],
                score=cost,
                path=path,
                components={"geodesic": cost},
            ))

        results.sort(key=lambda r: r.score)
        if target is not None:
            results = [r for r in results if r.object_id == target]
        return results

    def _weight(self, src: int, dst: int, rel: int) -> float:
        for target, weight, relation in self.adjacency[src]:
            if target == dst and relation == rel:
                return weight
        return 1.0


_NO_PARENT = (1 << 64) - 1  # usize::MAX from the Rust side


def prepare(storage: Any) -> PreparedGraph:
    """Resolve ``storage`` once for repeated Rust traversals.

    The result is a snapshot: writes to the store afterwards are not visible to
    it. Re-prepare after mutating.
    """
    return PreparedGraph(storage)


def geodesic_paths(
    storage: Any,
    anchor: str,
    relation_chain: list[str] | None = None,
    target: str | None = None,
    max_hops: int = 4,
) -> list[Any]:
    """One-shot convenience wrapper: prepare, query, discard.

    Correct but rarely what you want — it pays the full resolution cost for a
    single query, which is how the first version of this module ended up slower
    than pure Python. Use :func:`prepare` and reuse the result.
    """
    return prepare(storage).geodesic_paths(anchor, relation_chain, target, max_hops)
