"""Entity linking: pick the question's head entity (drop the oracle anchor).

The 2Wiki engine result is strong *given* the right anchor. End-to-end, something
must choose that anchor from the raw question — that is **entity linking**, and it
is the open-domain bottleneck. This module provides two linkers so the cost of
linking can be measured honestly:

* :class:`ContextBM25Linker` — the naive baseline: rank entities by BM25 over
  their *paragraph text* and take the top one. It conflates "mentioned in the
  question" with "topically similar", so it links the gold head entity only about
  half the time.
* :class:`SurfaceFormLinker` — the right signal: match entity **names** against
  the **question string**. An entity whose name tokens all appear in the question
  (a literal mention) wins, weighted by token rarity (IDF) and a contiguous-
  substring bonus, with ties broken toward the most specific (longest) name.

Both expose ``link(question) -> entity_key | None`` over a fixed node set.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .datasets import BM25Retriever, normalise_entity

_TOKEN = re.compile(r"[a-z0-9]+")


class ContextBM25Linker:
    """Baseline linker: BM25 over entity paragraph text, take the top hit."""

    name = "bm25-context"

    def __init__(self, nodes: Iterable[str], entity_text: dict[str, str]) -> None:
        self._nodes = set(nodes)
        self._bm25 = BM25Retriever({n: entity_text.get(n, n) for n in self._nodes})

    def link(self, question: str) -> str | None:
        hits = self._bm25.retrieve_ids(question, k=1)
        return hits[0].object_id if hits and hits[0].object_id in self._nodes else None


class SurfaceFormLinker:
    """Match entity *names* against the *question* — the signal linking needs.

    Scores each entity by the IDF-weighted overlap between its name tokens and the
    question's tokens; a full mention (every name token present) and a contiguous
    substring match are boosted, and more-specific (longer) names win ties. This
    is a deliberately simple, dependency-free linker — the point is to show how
    much of the oracle gap a *correct signal* recovers before reaching for an LLM.
    """

    name = "surface"

    def __init__(self, nodes: Iterable[str]) -> None:
        self._nodes = [n for n in dict.fromkeys(nodes)]  # de-dup, keep order
        self._toks = {n: set(_TOKEN.findall(n)) for n in self._nodes}
        df: Counter[str] = Counter()
        for toks in self._toks.values():
            df.update(toks)
        total = max(len(self._nodes), 1)
        self._idf = {w: math.log(total / (1 + d)) + 1.0 for w, d in df.items()}

    def _scored(self, question: str) -> list[tuple[float, str]]:
        qnorm = normalise_entity(question)
        qtoks = set(_TOKEN.findall(qnorm))
        if not qtoks:
            return []
        padded_q = f" {qnorm} "
        scored: list[tuple[float, str]] = []
        for node in self._nodes:
            name_toks = self._toks[node]
            present = name_toks & qtoks
            if not present:
                continue
            score = sum(self._idf.get(w, 1.0) for w in present)
            if present == name_toks:               # every name token is in the question
                score *= 2.0
            if f" {node} " in padded_q:             # contiguous literal mention
                score *= 1.5
            score += 0.01 * len(present)            # nudge toward more-specific names
            scored.append((score, node))
        scored.sort(reverse=True)
        return scored

    def link(self, question: str) -> str | None:
        scored = self._scored(question)
        return scored[0][1] if scored else None

    def rank(self, question: str, k: int = 20) -> list[str]:
        """Top-``k`` candidate entity keys for the question (best first)."""
        return [n for _, n in self._scored(question)[:k]]

    def rank_scored(self, question: str, k: int = 20) -> list[tuple[str, float]]:
        """Top-``k`` ``(entity, surface score)`` pairs, best first."""
        return [(n, s) for s, n in self._scored(question)[:k]]

    def idf(self, token: str) -> float:
        return self._idf.get(token, 1.0)


# --------------------------------------------------------------------------- #
# Anchor-selection arms (pre-registered in docs/experiments/anchor-selection.md)
# --------------------------------------------------------------------------- #
# Function words carry no evidence about which entity the question is about.
_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have he her his how "
    "in is it its of on or she that the their there they this to was were what "
    "when where which who whom whose why will with".split()
)


class MultiAnchorLinker:
    """Keep the top-``k`` surface candidates as weighted anchors.

    ``link`` still returns the top surface candidate (so link accuracy equals the
    surface linker's); ``anchors`` returns up to ``k`` ``(entity, weight)`` pairs
    where ``weight`` is the surface score divided by the top score, so the best
    candidate weighs 1.0. The evaluator traverses from each anchor and fuses the
    results with :func:`fuse_traversals`. With ``k=1`` this is exactly the
    surface linker.
    """

    def __init__(self, nodes: Iterable[str], k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.name = f"multi-anchor-{k}"
        self._surface = SurfaceFormLinker(nodes)

    def link(self, question: str) -> str | None:
        return self._surface.link(question)

    def anchors(self, question: str) -> list[tuple[str, float]]:
        ranked = self._surface.rank_scored(question, self.k)
        if not ranked:
            return []
        top = ranked[0][1]
        return [(n, (s / top) if top > 0 else 1.0) for n, s in ranked]


def path_score(distance: float) -> float:
    """Map a traversal distance (lower is better, >= 0) to (0, 1]."""
    return 1.0 / (1.0 + max(distance, 0.0))


def fuse_traversals(anchor_results, k: int) -> list[tuple[float, object]]:
    """Fuse per-anchor traversals by ``link weight x path score``.

    ``anchor_results`` is a sequence of ``(weight, results)`` where ``results`` is
    a traversal's ranked :class:`~cookix.model.QueryResult` list. Each reached
    entity keeps its best (max) fused score and the result that produced it, so
    its reasoning path is preserved. Max rather than sum, so an entity reachable
    from several weak anchors (a hub) does not beat one reached cleanly from the
    best anchor. Sorting is stable: with one anchor the order is the traversal's.
    """
    best: dict[str, tuple[float, object]] = {}
    order: list[str] = []
    for weight, results in anchor_results:
        for r in results:
            fused = weight * path_score(r.score)
            prev = best.get(r.object_id)
            if prev is None:
                order.append(r.object_id)
                best[r.object_id] = (fused, r)
            elif fused > prev[0]:
                best[r.object_id] = (fused, r)
    ranked = sorted((best[o] for o in order), key=lambda t: -t[0])
    return ranked[:k]


class GraphRerankLinker:
    """Re-rank the top ``top`` surface candidates by graph consistency.

    For each candidate, the question's *other* content words (question tokens
    minus stopwords minus the candidate's own name tokens) are matched against
    the tokens of its 2-hop neighbourhood: neighbour entity names and the
    relation labels on those edges, both directions. The re-rank score is the
    surface score plus the IDF-weighted sum of matched words, so the two terms
    share a scale. Ties keep the surface order. With ``top=1`` this is exactly
    the surface linker.
    """

    def __init__(
        self,
        nodes: Iterable[str],
        adjacency: dict[str, set[tuple[str, str]]],
        top: int = 20,
    ) -> None:
        if top < 1:
            raise ValueError("top must be >= 1")
        self.top = top
        self.name = f"graph-rerank-{top}"
        self._surface = SurfaceFormLinker(nodes)
        self._adj = adjacency
        self._hood_cache: dict[str, frozenset[str]] = {}

    def neighbourhood_tokens(self, node: str) -> frozenset[str]:
        cached = self._hood_cache.get(node)
        if cached is not None:
            return cached
        toks: set[str] = set()
        frontier = {node}
        seen = {node}
        for _ in range(2):
            nxt: set[str] = set()
            for u in frontier:
                for rel, v in self._adj.get(u, ()):
                    toks.update(_TOKEN.findall(rel))
                    if v not in seen:
                        seen.add(v)
                        nxt.add(v)
                        toks.update(_TOKEN.findall(v))
            frontier = nxt
        out = frozenset(toks)
        self._hood_cache[node] = out
        return out

    def rerank(self, question: str) -> list[tuple[str, float]]:
        cands = self._surface.rank_scored(question, self.top)
        if len(cands) <= 1:
            return cands
        qtoks = set(_TOKEN.findall(normalise_entity(question))) - _STOPWORDS
        scored = []
        for i, (node, surf) in enumerate(cands):
            content = qtoks - set(_TOKEN.findall(node))
            matched = content & self.neighbourhood_tokens(node)
            bonus = sum(self._surface.idf(w) for w in matched)
            scored.append((surf + bonus, -i, node))
        scored.sort(reverse=True)
        return [(n, s) for s, _, n in scored]

    def link(self, question: str) -> str | None:
        ranked = self.rerank(question)
        return ranked[0][0] if ranked else None


def build_adjacency(dataset) -> dict[str, set[tuple[str, str]]]:
    """Undirected ``node -> {(relation, neighbour)}`` from a dataset's gold triples."""
    from .datasets import _slug

    adj: dict[str, set[tuple[str, str]]] = {}
    for ex in dataset.examples:
        for s, r, o in ex.evidences:
            sk, ok, rel = normalise_entity(s), normalise_entity(o), _slug(r)
            adj.setdefault(sk, set()).add((rel, ok))
            adj.setdefault(ok, set()).add((rel, sk))
    return adj


class LLMEntityLinker:
    """LLM-assisted linker: shortlist with the surface linker, let Claude pick.

    Requires ``pip install "cookix[llm]"`` and an ``ANTHROPIC_API_KEY`` (or an
    injected ``client`` for testing). The surface linker narrows thousands of
    entities to a small shortlist so token cost is bounded; the model then chooses
    the single head entity the question is *about*. This is the lever expected to
    push link accuracy past the ~70% needed to flip the end-to-end result.
    """

    name = "llm"

    def __init__(
        self,
        nodes: Iterable[str],
        model: str = "claude-sonnet-5",
        api_key: str | None = None,
        shortlist: int = 20,
        client: object | None = None,
    ) -> None:
        nodes = list(nodes)
        self._surface = SurfaceFormLinker(nodes)
        self._node_set = set(nodes)
        self._model = model
        self._shortlist = shortlist
        if client is not None:
            self._client = client            # injectable: tests pass a fake client
        else:  # pragma: no cover - needs the optional SDK + network
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    'LLMEntityLinker requires the Anthropic SDK. '
                    'Install with: pip install "cookix[llm]"'
                ) from exc
            self._client = (
                anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
            )

    def link(self, question: str) -> str | None:
        candidates = self._surface.rank(question, self._shortlist)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]            # no need to spend a call on a sure thing
        numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(candidates))
        prompt = (
            "A question reasons from a head entity to an answer. From the candidate "
            "entity names below, return ONLY the single candidate the question is "
            "primarily ABOUT (its starting point) — copy it exactly, nothing else.\n\n"
            f"Question: {question}\n\nCandidates:\n{numbered}"
        )
        msg = self._client.messages.create(
            model=self._model, max_tokens=64,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0].text.strip()  # type: ignore[union-attr]
        return self._match(raw, candidates)

    def _match(self, raw: str, candidates: list[str]) -> str | None:
        norm = normalise_entity(raw)
        if norm in self._node_set:
            return norm
        for c in candidates:                # tolerate numbering / extra words
            if c == norm or c in norm or norm in c:
                return c
        return candidates[0]                # fall back to the top surface candidate


class OpenModelEntityLinker:
    """Entity linker backed by a locally served open-weights model.

    Same idea as :class:`LLMEntityLinker` — shortlist with the surface linker,
    then have a model pick the head entity — but pointed at an OpenAI-compatible
    ``/v1/chat/completions`` endpoint instead of a paid API. That covers vLLM,
    llama.cpp's server, Ollama and TGI without picking one.

    Why this exists rather than only the hosted path: the benchmark it feeds is a
    *published number*, and a number that costs money per run and depends on a
    third-party endpoint is one nobody can reproduce cheaply. Weights on a GPU you
    already own are reproducible, free per call, and the model is pinned rather
    than silently updated underneath the result.

    Uses ``urllib`` from the standard library on purpose — no new dependency for a
    single HTTP POST, and nothing to install on a compute node.
    """

    name = "open"

    def __init__(
        self,
        nodes: Iterable[str],
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "gpt-oss-20b",
        shortlist: int = 20,
        timeout: float = 300.0,
        api_key: str = "not-needed",
        transport: object | None = None,
        entity_text: dict[str, str] | None = None,
        entity_titles: dict[str, str] | None = None,
    ) -> None:
        nodes = list(nodes)
        self._surface = SurfaceFormLinker(nodes)
        # Candidate keys are normalised — lowercased, punctuation stripped,
        # disambiguators lost — so "polish russian war film" and "polish russian
        # war" are near-indistinguishable as strings. A snippet of each entity's
        # own text gives the model something to actually choose on.
        self._entity_text = entity_text or {}
        # Original titles, so the candidate list is legible. Normalisation strips
        # the qualifiers that tell two entities apart — "Polish-Russian War
        # (film)" and "Polish-Russian War" both become "polish russian war".
        self._entity_titles = entity_titles or {}
        self._node_set = set(nodes)
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._shortlist = shortlist
        self._timeout = timeout
        self._api_key = api_key
        # Injectable so the prompt/parse logic is testable without a server.
        self._transport = transport
        # Failures must be counted, not just absorbed. A silent fallback on every
        # request makes a broken endpoint look like a working linker with poor
        # accuracy — which is a wrong conclusion that reads like a finding. See
        # :attr:`failures` and :meth:`health`.
        self.calls = 0
        self.failures = 0
        self.last_error: str | None = None
        # Transport failures are not the only silent fallback. If the model's
        # reply matches no candidate, _match returns candidates[0] — the surface
        # linker's answer — and the run looks like a model that picks badly rather
        # than a reply that was never understood. Count those separately.
        self.unmatched = 0
        self.last_unmatched: str | None = None
        # How often the model's pick differs from the top surface candidate. If
        # this is ~0 the model is adding nothing — either it genuinely agrees, or
        # it is anchored to the first item in the list. Identical accuracy to the
        # surface linker is otherwise indistinguishable from a broken picker.
        self.diverged = 0

    # ------------------------------------------------------------------ #
    def _post(self, payload: dict) -> str:
        """POST to the endpoint and return the assistant's text."""
        if self._transport is not None:
            return self._transport(payload)  # type: ignore[operator]
        import json as _json
        import urllib.request

        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=_json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                # Sent unconditionally: vLLM ignores it unless --api-key is set,
                # and llama.cpp/Ollama tolerate it. Saves a config branch.
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            body = _json.loads(resp.read().decode())
        return body["choices"][0]["message"]["content"]

    def link(self, question: str) -> str | None:
        candidates = self._surface.rank(question, self._shortlist)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Present in a stable but non-surface order. A previous run recorded 134
        # model calls and *zero* departures from candidates[0] — the signature of
        # positional anchoring rather than agreement — because candidates arrived
        # in surface-score order and the model read position, not content.
        shuffled = self._shuffled(question, candidates)
        lines = []
        for i, c in enumerate(shuffled, start=1):
            label = self._entity_titles.get(c, c)
            snippet = " ".join(self._entity_text.get(c, "").split()[:14])
            lines.append(f"{i}. {label}" + (f" — {snippet}" if snippet else ""))
        listing = "\n".join(lines)
        prompt = (
            "Below is a question and a numbered list of candidate entities.\n"
            "The question reasons from one head entity towards an answer. Identify "
            "the head entity: the thing the question starts FROM, not the answer it "
            "is looking for.\n\n"
            f"Question: {question}\n\nCandidates:\n{listing}\n\n"
            "Reply with the NUMBER of the correct candidate and nothing else. "
            "No explanation, no reasoning, no punctuation — just the digits."
        )
        self.calls += 1
        try:
            raw = self._post({
                "model": self._model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64,
                # Deterministic: a linking benchmark that moves between identical
                # runs is not a measurement.
                "temperature": 0.0,
            })
        except Exception as exc:  # noqa: BLE001
            # Degrade rather than abort a 2,000-example run — but record it, so a
            # run where the endpoint was down cannot be mistaken for a run where
            # the model was unhelpful.
            self.failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return candidates[0]
        picked = self._match_index(raw.strip(), shuffled) or self._match(
            raw.strip(), shuffled
        )
        if picked != candidates[0]:
            self.diverged += 1
        return picked

    def _shuffled(self, question: str, candidates: list[str]) -> list[str]:
        """Deterministic per-question shuffle — same question, same order, always.

        BLAKE2b rather than :func:`hash`, which is salted per process: the order
        has to be identical across runs or the benchmark is not repeatable.
        """
        import hashlib
        import random as _random

        seed = int.from_bytes(
            hashlib.blake2b(question.encode(), digest_size=8).digest(), "little"
        )
        out = list(candidates)
        _random.Random(seed).shuffle(out)
        return out

    def _match_index(self, raw: str, shuffled: list[str]) -> str | None:
        """Read a 1-based index from the reply, if that is what it contains.

        Asking for a number rather than a name removes the string-matching problem
        entirely — there is nothing to quote, truncate or mangle.
        """
        # Only when the reply *is* a number. A reply like "3) Malgorzata Braunek"
        # is a numbered name, not an index answer, and reading its digit would
        # silently pick whatever happens to sit at position 3 — discarding the
        # name the model actually gave. Name matching handles those.
        cleaned = raw.strip().strip(".):,'\"").strip()
        if not cleaned.isdigit():
            return None
        idx = int(cleaned)
        return shuffled[idx - 1] if 1 <= idx <= len(shuffled) else None

    def health(self) -> str:
        """One line on whether the endpoint actually answered.

        Read this before trusting any accuracy figure from this linker: if every
        call failed, the accuracy reported is the *surface* linker's, not the
        model's.
        """
        if not self.calls:
            return "no model calls were made (every question had a single candidate)"
        fail_rate = self.failures / self.calls
        unmatched_rate = self.unmatched / self.calls
        # Either path ends in the surface linker's answer, so either one at scale
        # means the number reported is not the model's.
        degraded = fail_rate + unmatched_rate
        verdict = (
            "UNUSABLE — the reported accuracy is largely the surface linker's"
            if degraded > 0.5 else
            "degraded" if degraded > 0.05 else "ok"
        )
        detail = ""
        if self.last_error:
            detail += f" · last error: {self.last_error}"
        if self.last_unmatched:
            detail += f" · last unmatched reply: {self.last_unmatched!r}"
        div_rate = self.diverged / self.calls
        agreement = (
            " · the model NEVER departed from the top surface candidate, so it "
            "contributed nothing"
            if self.diverged == 0 else
            f" · diverged from the top surface candidate {self.diverged} times "
            f"({div_rate:.1%})"
        )
        return (f"{self.calls} calls, {self.failures} failed "
                f"({fail_rate:.1%}), {self.unmatched} unmatched "
                f"({unmatched_rate:.1%}) — {verdict}{agreement}{detail}")

    def _match(self, raw: str, candidates: list[str]) -> str | None:
        # Open models are chattier than hosted ones, so strip the usual wrappers
        # before matching. Order matters here: take the first line, *then* remove
        # a numbering prefix, and never split on "." mid-string — doing so turns
        # "1. Xawery Zulawski" into "1", and would also destroy any entity whose
        # name contains a period ("St. George's").
        first = raw.strip().splitlines()[0] if raw.strip() else ""
        first = re.sub(r"^\s*\d+[.)]\s*", "", first)      # "3. Foo" -> "Foo"
        raw = first.strip().strip('"').strip("'").rstrip(".")
        norm = normalise_entity(raw)
        if norm in self._node_set:
            return norm
        for c in candidates:
            if c == norm or c in norm or norm in c:
                return c
        # Nothing matched: fall back, but record what the model actually said so
        # the cause is visible instead of being absorbed into the accuracy figure.
        self.unmatched += 1
        self.last_unmatched = raw[:200]
        return candidates[0]


# --------------------------------------------------------------------------- #
# Diagnostic: is the shortlist the ceiling, or the picker?
# --------------------------------------------------------------------------- #
@dataclass
class RecallReport:
    """Recall@k of the candidate generator, and what it implies for any picker."""

    n: int
    recall_at: dict[int, float]
    achieved: float | None = None   # a picker's measured link accuracy, if known


def shortlist_recall(
    dataset: object,
    ks: tuple[int, ...] = (1, 5, 10, 20, 50, 100),
    achieved: float | None = None,
) -> RecallReport:
    """Does the gold anchor even appear in the surface linker's top-k?

    This separates two very different diagnoses that a single link-accuracy
    number cannot. If recall@20 is high but a model picking from those 20 only
    reaches 57%, the *picker* is weak and a better model should help. If
    recall@20 is itself near 57%, the shortlist is the ceiling — the right entity
    is not among the candidates, so no picker can do better and improving the
    model is wasted effort.

    Measured after the observation that a 20B reasoning model moved link accuracy
    by +0.2 points over exact name matching, which is the signature of a capped
    candidate set rather than a weak chooser.
    """
    from .datasets import _evaluable, build_graph, normalise_entity

    _db, entity_text = build_graph(dataset)  # type: ignore[arg-type]
    nodes = set(entity_text) | {
        normalise_entity(x)
        for ex in dataset.examples  # type: ignore[attr-defined]
        for s, _, o in ex.evidences
        for x in (s, o)
    }
    evaluable = [
        ex for ex in dataset.examples  # type: ignore[attr-defined]
        if _evaluable(ex, nodes)
    ]
    surface = SurfaceFormLinker(nodes)

    biggest = max(ks)
    hits = dict.fromkeys(ks, 0)
    for ex in evaluable:
        gold = normalise_entity(ex.anchor) if ex.anchor else None
        if gold is None:
            continue
        ranked = surface.rank(ex.question, biggest)
        try:
            position = ranked.index(gold) + 1
        except ValueError:
            continue                      # gold is nowhere in the top `biggest`
        for k in ks:
            if position <= k:
                hits[k] += 1

    n = len(evaluable)
    return RecallReport(
        n=n,
        recall_at={k: (hits[k] / n if n else 0.0) for k in ks},
        achieved=achieved,
    )


def to_markdown_recall(report: RecallReport) -> str:
    lines = [
        "### Candidate-generator recall (surface linker)",
        "",
        f"{report.n} evaluable examples · is the gold anchor in the top k?",
        "",
        "| k | recall@k |",
        "|---|---|",
    ]
    for k, r in sorted(report.recall_at.items()):
        lines.append(f"| {k} | {r:.3f} |")
    lines.append("")
    at20 = report.recall_at.get(20)
    if at20 is not None and report.achieved is not None:
        gap = at20 - report.achieved
        lines.append(
            f"A picker choosing from the top 20 cannot exceed **{at20:.3f}**. "
            f"Measured link accuracy is {report.achieved:.3f}, leaving "
            f"{gap:+.3f} of headroom — "
            + ("so the shortlist is the binding constraint and a better picker "
               "buys almost nothing." if gap < 0.05 else
               "so there is room for a better picker to help.")
        )
    return "\n".join(lines)


def make_linker(
    strategy: str,
    nodes: Iterable[str],
    entity_text: dict[str, str],
    entity_titles: dict[str, str] | None = None,
    adjacency: dict[str, set[tuple[str, str]]] | None = None,
):
    """Factory: ``"surface"`` (default), ``"bm25"``, ``"open"``, ``"llm"``,
    ``"multi-anchor-<k>"`` or ``"graph-rerank[-<top>]"``.

    The two anchor-selection arms are deterministic and LLM-free. ``graph-rerank``
    needs ``adjacency`` (see :func:`build_adjacency`); default ``top`` is 20.

    ``"open"`` talks to a locally served open-weights model over an
    OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama), configured with
    ``COOKIX_OPEN_BASE_URL`` and ``COOKIX_OPEN_MODEL``. No key, no per-call cost,
    and the weights are pinned — so the published number is reproducible.
    ``"llm"`` is the hosted path and needs the ``cookix[llm]`` extra plus an
    ``ANTHROPIC_API_KEY``.
    """
    nodes = list(nodes)
    if strategy.startswith("multi-anchor"):
        k = int(strategy.rsplit("-", 1)[1]) if strategy != "multi-anchor" else 3
        return MultiAnchorLinker(nodes, k=k)
    if strategy.startswith("graph-rerank"):
        if adjacency is None:
            raise ValueError("graph-rerank needs the graph adjacency")
        top = int(strategy.rsplit("-", 1)[1]) if strategy != "graph-rerank" else 20
        return GraphRerankLinker(nodes, adjacency, top=top)
    if strategy in ("bm25", "bm25-context"):
        return ContextBM25Linker(nodes, entity_text)
    if strategy in ("open", "openmodel", "vllm"):
        import os

        return OpenModelEntityLinker(
            nodes,
            base_url=os.environ.get("COOKIX_OPEN_BASE_URL", "http://127.0.0.1:8000/v1"),
            model=os.environ.get("COOKIX_OPEN_MODEL", "gpt-oss-20b"),
            entity_text=entity_text,
            entity_titles=entity_titles,
        )
    if strategy == "llm":
        return LLMEntityLinker(nodes)
    return SurfaceFormLinker(nodes)


def main(argv: list[str] | None = None) -> int:
    """Run one arm of the anchor-selection experiment on 2Wiki (non-oracle).

    ``python -m cookix.eval.linking --path dev.json --linker multi-anchor-3
    --json out.json`` prints the markdown report and, with ``--json``, writes the
    full report (scores, bootstrap CIs, link split) for the results record.
    """
    import argparse
    import dataclasses
    import json

    from .datasets import load_2wiki, run_dataset_eval, to_markdown_dataset

    ap = argparse.ArgumentParser(prog="python -m cookix.eval.linking")
    ap.add_argument("--path", required=True, help="2WikiMultiHopQA dev.json")
    ap.add_argument("--linker", default="surface",
                    help="surface | multi-anchor-<k> | graph-rerank[-<top>] | bm25")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke runs only; the pre-registered run uses the full set")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--json", default=None, help="write the full report here")
    args = ap.parse_args(argv)

    ds = load_2wiki(args.path, limit=args.limit)
    report = run_dataset_eval(ds, k=args.k, modes=("graph", "reasoning"),
                              oracle_anchor=False, linker=args.linker,
                              n_boot=args.n_boot, boot_seed=args.seed)
    print(to_markdown_dataset(report))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dataclasses.asdict(report), fh, indent=2)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
