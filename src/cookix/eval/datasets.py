"""External multi-hop QA evaluation (the credibility gate, Phase 6).

The synthetic benchmark (:mod:`cookix.eval.harness`) shows CookiX recovers
relational answers a content baseline cannot — but on a corpus CookiX designed.
This module runs the same question on data CookiX did **not** design:
**2WikiMultiHopQA**, which is uniquely suited because each example ships *gold*
``(subject, relation, object)`` evidence triples alongside the supporting
paragraphs. That lets us separate two very different questions:

1. *Does the relational engine work?* — build the knowledge graph from the gold
   evidence triples and ask whether typed multi-hop traversal recovers the answer
   entity better than strong lexical passage retrieval (Okapi BM25) over the same
   paragraphs. This is the **oracle entity-linking** setting standard in KG-QA:
   the question's head entity (anchor) is given, so we measure the *reasoning*
   engine in isolation, not the upstream extraction/linking pipeline.

2. *Does the end-to-end product work?* — that depends on triple extraction from
   free text, measured separately (``cookix eval --extraction``) and known to be
   the current bottleneck. We do not conflate the two.

Honest framing, stated in the report itself: result (1) is a claim about the
**engine under oracle linking**, which is exactly what the NoVectDB paper's
Algorithm 1 is. It is a fair, recognised setting — and a real win there is real —
but it is not an end-to-end open-domain QA number, and we never present it as one.

The 2Wiki schema we parse (one JSON list of examples)::

    {"_id", "question", "answer", "type",
     "context":    [[title, [sentence, ...]], ...],
     "evidences":  [[subject, relation, object], ...],
     "supporting_facts": [[title, sent_id], ...]}

Loaders are format-real; a tiny fixture in the same schema ships with the tests
so the whole pipeline runs offline and in CI. Point ``--path`` at the full
2Wiki dev download to reproduce at scale.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .. import connect
from .baselines import Retrieved

_TOKEN = re.compile(r"[a-z0-9]+")
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def normalise_entity(name: str) -> str:
    """Canonical entity key: lowercase, punctuation-stripped, whitespace-folded.

    Entity surfaces in 2Wiki differ in case/punctuation between the answer field,
    the context titles, and the evidence triples; this folds them so the same
    real-world entity maps to one graph node.
    """
    return _PUNCT.sub(" ", name.lower()).strip().replace("  ", " ")


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RelExample:
    """One multi-hop question with its gold relational chain and answer."""

    qid: str
    question: str
    answer: str
    qtype: str
    evidences: tuple[tuple[str, str, str], ...]  # (subject, relation, object)
    context: tuple[tuple[str, str], ...]  # (title, joined sentences)

    @property
    def anchor(self) -> str | None:
        """The head entity of the reasoning chain (oracle-linked anchor)."""
        return self.evidences[0][0] if self.evidences else None

    @property
    def gold_relations(self) -> tuple[str, ...]:
        return tuple(r for _, r, _ in self.evidences)


# HotpotQA and MuSiQue label *which* passages support an answer, never *how* one
# entity relates to the next. Chains derived from them therefore carry this
# placeholder instead of a real relation type.
UNTYPED_RELATION = "linked_to"


@dataclass
class RelationalDataset:
    name: str
    examples: list[RelExample] = field(default_factory=list)
    typed_relations: bool = True
    """Whether ``evidences`` carry real relation labels.

    ``False`` for datasets whose chains were reconstructed from passage-level
    supervision (HotpotQA, MuSiQue). It exists to stop ``path_match`` being
    reported for them: every edge would carry :data:`UNTYPED_RELATION`, so a
    traversal would "match" the gold relation sequence trivially and score
    1.000 while demonstrating nothing. Only 2Wiki, which is Wikidata-derived,
    has the relation labels that metric needs.
    """

    def __len__(self) -> int:
        return len(self.examples)

    def type_counts(self) -> dict[str, int]:
        c: Counter[str] = Counter(e.qtype for e in self.examples)
        return dict(c)


# --------------------------------------------------------------------------- #
# Loader (real 2WikiMultiHopQA schema)
# --------------------------------------------------------------------------- #
def load_2wiki(path: str, limit: int | None = None) -> RelationalDataset:
    """Load a 2WikiMultiHopQA split (``train``/``dev``) from its JSON file.

    Only examples that carry gold ``evidences`` are kept — those are the ones
    with an explicit relational chain to evaluate the engine against.
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    examples: list[RelExample] = []
    for row in raw:
        evidences = row.get("evidences") or []
        if not evidences:
            continue
        ctx = tuple(
            (title, " ".join(sents)) for title, sents in row.get("context", [])
        )
        examples.append(
            RelExample(
                qid=str(row.get("_id", len(examples))),
                question=row["question"],
                answer=row["answer"],
                qtype=row.get("type", "unknown"),
                evidences=tuple((s, r, o) for s, r, o in evidences),
                context=ctx,
            )
        )
        if limit is not None and len(examples) >= limit:
            break
    return RelationalDataset(name="2wikimultihop", examples=examples)


# --------------------------------------------------------------------------- #
# Strong lexical baseline: Okapi BM25 over paragraph text
# --------------------------------------------------------------------------- #
class BM25Retriever:
    """Okapi BM25 (k1=1.5, b=0.75) over per-entity paragraph text.

    BM25 is the standard strong lexical baseline for passage retrieval — a far
    more honest comparison than raw TF-IDF. It retrieves the entity whose
    paragraph best lexically matches the question; it has no notion of typed,
    directed edges, so multi-hop answers that are never lexically adjacent to the
    question are exactly what it cannot reach.
    """

    name = "bm25"

    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._ids = list(docs)
        toks = [_tokenize(docs[i]) for i in self._ids]
        self._len = [len(t) for t in toks]
        self._avglen = (sum(self._len) / len(self._len)) if self._len else 0.0
        self._tf = [Counter(t) for t in toks]
        df: Counter[str] = Counter()
        for t in self._tf:
            df.update(t.keys())
        n = max(len(self._ids), 1)
        # BM25 idf with the +0.5 smoothing, floored at a small positive value.
        self._idf = {
            term: max(1e-6, math.log((n - d + 0.5) / (d + 0.5) + 1.0))
            for term, d in df.items()
        }

    def retrieve_ids(self, question: str, k: int) -> list[Retrieved]:
        q = _tokenize(question)
        scored: list[Retrieved] = []
        for i, tf in enumerate(self._tf):
            dl = self._len[i] or 1
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avglen or 1))
                s += self._idf.get(term, 0.0) * (f * (self.k1 + 1)) / denom
            if s > 0:
                scored.append(Retrieved(self._ids[i], s))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]


# --------------------------------------------------------------------------- #
# Loaders for datasets without relation labels (HotpotQA, MuSiQue)
#
# Both give passage-level supervision — *which* paragraphs justify the answer —
# and never the relation between one entity and the next. A chain can still be
# reconstructed, but its edges are untyped, so these datasets test whether
# traversal reaches the answer, not whether typed traversal does. See
# `RelationalDataset.typed_relations`.
# --------------------------------------------------------------------------- #
def load_hotpotqa(path: str, limit: int | None = None) -> RelationalDataset:
    """Load a HotpotQA split (``dev`` distractor or fullwiki) from its JSON file.

    Chain reconstruction: ``supporting_facts`` names the paragraphs that justify
    the answer, so the chain is taken as those titles in the order given, with a
    final edge into the answer. Two caveats, both real:

    * **The order is HotpotQA's, not necessarily the reasoning order.** The
      dataset does not state which hop comes first; for ``bridge`` questions the
      listed order usually follows it, and for ``comparison`` questions there is
      no chain at all — two entities are compared in parallel.
    * **The answer is often not an entity.** HotpotQA answers are spans ("Chief
      of Protocol"), dates, or yes/no. Examples whose answer is not a graph node
      are dropped by the harness, so the evaluable subset is a biased slice of
      the dataset. The report shows how many survived; read that number before
      reading the scores.
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    examples: list[RelExample] = []
    for row in raw:
        titles = _hotpot_titles(row.get("supporting_facts"))
        answer = row.get("answer")
        if not titles or not answer:
            continue
        # titles[0] -> titles[1] -> ... -> answer
        chain = [
            (a, UNTYPED_RELATION, b)
            for a, b in zip(titles, titles[1:], strict=False)
        ]
        chain.append((titles[-1], UNTYPED_RELATION, answer))
        examples.append(
            RelExample(
                qid=str(row.get("_id", len(examples))),
                question=row["question"],
                answer=answer,
                qtype=row.get("type", "unknown"),
                evidences=tuple(chain),
                context=_hotpot_context(row.get("context")),
            )
        )
        if limit is not None and len(examples) >= limit:
            break
    return RelationalDataset(
        name="hotpotqa", examples=examples, typed_relations=False,
    )


def _hotpot_titles(facts: object) -> list[str]:
    """Supporting-fact titles, in order, deduped, from either HotpotQA shape.

    The original release is row-oriented — ``[[title, sent_id], ...]``. The
    HuggingFace redistribution is column-oriented — ``{"title": [...],
    "sent_id": [...]}``. Accepting both means the loader works from whichever
    copy is reachable, which matters: the original host
    (``curtis.ml.cmu.edu``) has been unreachable.
    """
    titles: list[str] = []
    if isinstance(facts, dict):
        candidates = facts.get("title") or []
    elif isinstance(facts, (list, tuple)):
        candidates = [f[0] if isinstance(f, (list, tuple)) else f for f in facts]
    else:
        return titles
    for title in candidates:
        if isinstance(title, str) and title not in titles:
            titles.append(title)   # one title, several sentences -> one node
    return titles


def _hotpot_context(context: object) -> tuple[tuple[str, str], ...]:
    """Per-title paragraph text, from either HotpotQA shape."""
    if isinstance(context, dict):
        titles = context.get("title") or []
        sentence_lists = context.get("sentences") or []
        return tuple(
            (t, " ".join(sents))
            for t, sents in zip(titles, sentence_lists, strict=False)
        )
    if isinstance(context, (list, tuple)):
        out: list[tuple[str, str]] = []
        for entry in context:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                title, sents = entry[0], entry[1]
                joined = " ".join(sents) if isinstance(sents, (list, tuple)) else str(sents)
                out.append((title, joined))
        return tuple(out)
    return ()


def load_musique(path: str, limit: int | None = None) -> RelationalDataset:
    """Load a MuSiQue split from its JSONL (or JSON array) file.

    MuSiQue is the better fit of the two: ``question_decomposition`` gives an
    *ordered* chain of sub-questions where each step's question references the
    previous step's answer (``#1``), so the hop order is real rather than
    inferred. The chain is built as

        title(support of step 1) -> answer(step 1) -> answer(step 2) -> ...

    taking the first step's supporting paragraph title as the head entity, which
    is the closest thing the schema offers to an anchor. The relations are still
    placeholders — MuSiQue never labels them.

    Unanswerable examples (``answerable: false``) are skipped: they have no gold
    answer entity to retrieve.
    """
    rows = _load_json_or_jsonl(path)
    examples: list[RelExample] = []
    for row in rows:
        steps = row.get("question_decomposition") or []
        answer = row.get("answer")
        if not steps or not answer or row.get("answerable") is False:
            continue

        titles = {
            para.get("idx"): para.get("title", "")
            for para in row.get("paragraphs") or []
        }
        head = titles.get(steps[0].get("paragraph_support_idx"))
        hops = [s.get("answer") for s in steps if s.get("answer")]
        if not head or not hops:
            continue

        chain = [(head, UNTYPED_RELATION, hops[0])]
        chain += [
            (a, UNTYPED_RELATION, b)
            for a, b in zip(hops, hops[1:], strict=False)
        ]
        examples.append(
            RelExample(
                qid=str(row.get("id", len(examples))),
                question=row["question"],
                answer=answer,
                # MuSiQue ids encode the hop count ("2hop__...", "3hop1__...").
                qtype=str(row.get("id", "")).split("__")[0] or "unknown",
                evidences=tuple(chain),
                context=tuple(
                    (para.get("title", ""), para.get("paragraph_text", ""))
                    for para in row.get("paragraphs") or []
                ),
            )
        )
        if limit is not None and len(examples) >= limit:
            break
    return RelationalDataset(
        name="musique", examples=examples, typed_relations=False,
    )


def _load_json_or_jsonl(path: str) -> list[dict]:
    """MuSiQue ships as JSONL; accept a plain JSON array too."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read().strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# Dense baseline: a neural bi-encoder over the same paragraph text
# --------------------------------------------------------------------------- #
class DenseRetriever:
    """Dense bi-encoder retrieval over per-entity paragraph text.

    This is the baseline `docs/paper/CLAIMS.md` lists as missing: every
    comparison so far has been against random, TF-IDF and BM25, so the claim
    "beats vector databases" has never been *measured* — TF-IDF standing in for
    the dense family was an argument, not a measurement. This is that family for
    real: embed each entity's paragraph, embed the question, rank by cosine.

    It is the same shape as :class:`BM25Retriever` — text in, ranked entity ids
    out — and shares its blind spot: it scores topical proximity, so a multi-hop
    answer that is never lexically *or* semantically adjacent to the question is
    exactly what it cannot reach. Whether that blind spot is large enough for
    typed traversal to win is the open question this baseline exists to settle.

    The real encoder needs ``pip install "cookix[dense]"``; ``encoder`` is
    injectable so the logic is testable without the model or a GPU (mirroring
    :class:`~cookix.eval.linking.LLMEntityLinker`). Pass ``device="cuda"`` to
    encode on a GPU — the only part of this benchmark that wants one.
    """

    name = "dense"

    def __init__(
        self,
        docs: dict[str, str],
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        encoder: object | None = None,
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        self._ids = list(docs)
        if encoder is not None:
            self._encode = encoder  # injectable: tests pass a deterministic stub
        else:  # pragma: no cover - needs the optional model + weights
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    'DenseRetriever requires sentence-transformers. '
                    'Install with: pip install "cookix[dense]"'
                ) from exc
            st = SentenceTransformer(model, device=device)

            def _encode(texts: list[str]):
                return st.encode(
                    texts, batch_size=batch_size, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=False,
                )

            self._encode = _encode

        if self._ids:
            self._mat = _unit_rows(np.asarray(
                self._encode([docs[i] for i in self._ids]), dtype=np.float64
            ))
        else:
            self._mat = np.zeros((0, 0))

    def retrieve_ids(self, question: str, k: int) -> list[Retrieved]:
        if not self._ids:
            return []
        q = _unit_rows(np.asarray(self._encode([question]), dtype=np.float64))[0]
        scores = self._mat @ q
        # Break ties by id, so a run is reproducible rather than dependent on
        # whatever order the encoder's float noise happens to produce.
        order = sorted(range(len(self._ids)), key=lambda i: (-scores[i], self._ids[i]))
        return [Retrieved(self._ids[i], float(scores[i])) for i in order[:k]]


def _unit_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalise each row, so a dot product is a cosine.

    Applied even when the encoder already normalises: an injected stub should not
    have to, and a zero row must not become NaN.
    """
    mat = np.atleast_2d(mat)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0.0, 1.0, norms)


# --------------------------------------------------------------------------- #
# Build the knowledge graph from gold evidence triples
# --------------------------------------------------------------------------- #
def _slug(relation: str) -> str:
    return re.sub(r"\s+", "_", relation.strip().lower())


def entity_titles(dataset: RelationalDataset) -> dict[str, str]:
    """Map each normalised entity key back to its original title.

    Normalisation is lossy in exactly the way that matters for a human or a model
    reading a candidate list: ``"Polish-Russian War (film)"`` becomes
    ``"polish russian war film"``, so capitalisation, punctuation and — critically
    — the disambiguating parenthetical are gone. Two entities that a reader could
    tell apart at a glance become near-identical strings.

    Keeping the originals lets a linker *display* something legible while still
    returning the normalised key the graph is built on.
    """
    titles: dict[str, str] = {}
    for ex in dataset.examples:
        for title, _text in ex.context:
            key = normalise_entity(title)
            # Prefer the longest surface form seen: it is the one most likely to
            # carry the qualifier that distinguishes it.
            if key and (key not in titles or len(title) > len(titles[key])):
                titles[key] = title
    return titles


def build_graph(dataset: RelationalDataset):
    """Construct one global CookiX graph from every example's gold triples.

    Building a *single* graph (not one per question) is what makes this a real
    retrieval task: traversal from an anchor must find the right multi-hop path
    among the distractor edges contributed by every other example.

    Returns ``(db, entity_text)`` where ``entity_text`` maps each entity key to
    its paragraph text — the shared corpus BM25 ranks over, so both retrievers
    see identical content.
    """
    entity_text: dict[str, str] = {}
    for ex in dataset.examples:
        for title, text in ex.context:
            key = normalise_entity(title)
            if text and (key not in entity_text or len(text) > len(entity_text[key])):
                entity_text[key] = text

    # Collect typed edges between normalised entity keys.
    edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
    nodes: set[str] = set(entity_text)
    for ex in dataset.examples:
        for s, r, o in ex.evidences:
            sk, ok = normalise_entity(s), normalise_entity(o)
            nodes.add(sk)
            nodes.add(ok)
            edges[sk].append((_slug(r), ok))

    db = connect(dataset.name)
    docs = []
    for key in nodes:
        seen: set[tuple[str, str]] = set()
        uniq = []
        for rel, tgt in edges.get(key, []):
            if (rel, tgt) not in seen:
                seen.add((rel, tgt))
                uniq.append((rel, tgt))
        docs.append(
            {"_id": key, "content": entity_text.get(key, key), "edges": uniq}
        )
    db.insert_many(docs)
    return db, entity_text


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
@dataclass
class DatasetScore:
    name: str
    n: int
    overall: dict[str, float]
    by_type: dict[str, dict[str, float]] = field(default_factory=dict)
    # 95% percentile-bootstrap CI of hits@k over examples: (low, high).
    ci: tuple[float, float] | None = None
    # Non-oracle only: hits@k split by whether the linker's top anchor was the
    # gold head entity. {"link_correct": (n, hits@k), "link_wrong": (n, hits@k)}.
    link_split: dict[str, tuple[int, float]] = field(default_factory=dict)


@dataclass
class DatasetReport:
    dataset: str
    n_examples: int
    n_evaluable: int
    k: int
    type_counts: dict[str, int]
    scores: list[DatasetScore]
    note: str = ""
    linker: str = ""
    link_accuracy: float | None = None
    bootstrap: dict[str, int] = field(default_factory=dict)


def bootstrap_ci(
    values: list[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile-bootstrap ``1 - alpha`` CI of the mean of ``values``.

    Resamples examples with replacement ``n_boot`` times from a seeded generator,
    so the interval is reproducible. Empty input gives ``(0.0, 0.0)``.
    """
    if not values:
        return (0.0, 0.0)
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):  # chunk-free loop keeps memory flat on 12k examples
        means[i] = arr[rng.integers(0, arr.size, arr.size)].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def _answer_key(ex: RelExample) -> str:
    return normalise_entity(ex.answer)


# Boolean answers are not entities, so retrieving them is not a meaningful task.
_BOOLEAN_ANSWERS = frozenset({"yes", "no", "true", "false"})


def _evaluable(ex: RelExample, nodes: set[str]) -> bool:
    """Keep examples whose answer is a graph entity and whose anchor exists.

    Comparison questions with yes/no answers are excluded — they are not an
    entity-retrieval target — and we report how many were dropped.

    The boolean check is explicit rather than implied by graph membership. For
    2Wiki it is redundant: its gold triples never carry "yes"/"no" as an object,
    so such answers were already absent from ``nodes``. For chains rebuilt from
    passage supervision it is not, because those append the answer as an edge
    target — which would make the literal string "no" a node and then score
    retrieving it.
    """
    a = ex.anchor
    return (
        a is not None
        and _answer_key(ex) not in _BOOLEAN_ANSWERS
        and normalise_entity(a) in nodes
        and _answer_key(ex) in nodes
    )


def link_anchor(question: str, bm25: BM25Retriever, nodes: set[str]) -> str | None:
    """Pick the question's most likely head entity by lexical match (no oracle).

    A deliberately simple entity linker: rank graph entities by BM25 over the
    question and take the best one. It is imperfect on purpose — the gap between
    this and the gold anchor is exactly the entity-linking cost that the oracle
    setting hides.
    """
    ranked = bm25.retrieve_ids(question, k=1)
    if ranked and ranked[0].object_id in nodes:
        return ranked[0].object_id
    return None


def run_dataset_eval(
    dataset: RelationalDataset,
    k: int = 10,
    modes: tuple[str, ...] = ("graph", "reasoning"),
    max_hops: int = 4,
    oracle_anchor: bool = True,
    linker: str = "surface",
    dense: bool = False,
    dense_encoder: object | None = None,
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    dense_device: str | None = None,
    n_boot: int = 10_000,
    boot_seed: int = 0,
) -> DatasetReport:
    """Score CookiX traversal vs BM25 on multi-hop answer-entity retrieval.

    For each evaluable example: BM25 ranks all entities by the question text;
    CookiX traverses from the oracle anchor and ranks reachable entities. We
    measure whether the gold answer entity appears in the top-``k`` (hits/MRR),
    and for CookiX additionally whether the recovered path's relation sequence
    matches the gold chain (``path_match`` — something BM25 cannot score).

    Every row carries a seeded 95% bootstrap CI of hits@k (``n_boot`` resamples,
    ``boot_seed``; ``n_boot=0`` skips it). Non-oracle rows also report hits@k split
    by whether the linker's top anchor was correct. A ``multi-anchor-<k>`` linker
    traverses from each of its anchors and fuses the results
    (:func:`~cookix.eval.linking.fuse_traversals`).
    """
    db, entity_text = build_graph(dataset)
    nodes = set(entity_text) | {
        normalise_entity(x) for ex in dataset.examples
        for s, _, o in ex.evidences for x in (s, o)
    }
    evaluable = [ex for ex in dataset.examples if _evaluable(ex, nodes)]

    doc_map = {key: entity_text.get(key, key) for key in nodes}
    bm25 = BM25Retriever(doc_map)

    # The dense baseline scores the *same* documents as BM25, so the comparison
    # isolates the retrieval model rather than the corpus.
    dense_retriever = None
    if dense or dense_encoder is not None:
        dense_retriever = DenseRetriever(
            doc_map, model=dense_model, encoder=dense_encoder, device=dense_device,
        )

    entity_linker = None
    fuse = None
    if not oracle_anchor:
        from .linking import build_adjacency, fuse_traversals, make_linker
        adjacency = build_adjacency(dataset) if linker.startswith("graph-rerank") else None
        entity_linker = make_linker(
            linker, nodes, entity_text, entity_titles=entity_titles(dataset),
            adjacency=adjacency,
        )
        if hasattr(entity_linker, "anchors"):
            fuse = fuse_traversals

    rows: dict[str, _Acc] = {"bm25": _Acc()}
    if dense_retriever is not None:
        rows["dense"] = _Acc()
    for m in modes:
        rows[f"cookix-{m}"] = _Acc()
    link_hits = 0  # how often the linker recovers the gold anchor (non-oracle)

    for ex in evaluable:
        gold = _answer_key(ex)
        gold_anchor = normalise_entity(ex.anchor) if ex.anchor else None
        link_ok: bool | None = None
        if oracle_anchor:
            anchor = gold_anchor
        else:
            anchor = entity_linker.link(ex.question)
            link_ok = anchor == gold_anchor
            if link_ok:
                link_hits += 1

        bm = bm25.retrieve_ids(ex.question, k)
        rows["bm25"].add(ex, _hit(bm, gold, k), _mrr(bm, gold), path_match=None,
                         link_ok=link_ok)

        if dense_retriever is not None:
            dn = dense_retriever.retrieve_ids(ex.question, k)
            rows["dense"].add(ex, _hit(dn, gold, k), _mrr(dn, gold), path_match=None,
                              link_ok=link_ok)

        for m in modes:
            if fuse is not None:
                fused = fuse(
                    [(w, db.query(anchor=a, k=k, mode=m, max_hops=max_hops))
                     for a, w in entity_linker.anchors(ex.question)],
                    k,
                )
                results = [r for _, r in fused]
                ranked = [Retrieved(r.object_id, -s) for s, r in fused]
            else:
                results = (
                    db.query(anchor=anchor, k=k, mode=m, max_hops=max_hops)
                    if anchor is not None else []
                )
                ranked = [Retrieved(r.object_id, -r.score) for r in results]
            # Only meaningful where the gold chain has real relation labels.
            pm = (
                _path_match(results, gold, ex.gold_relations)
                if dataset.typed_relations else None
            )
            rows[f"cookix-{m}"].add(ex, _hit(ranked, gold, k), _mrr(ranked, gold), pm,
                                    link_ok=link_ok)

    scores = [
        DatasetScore(name=name, n=len(evaluable),
                     overall=acc.means(), by_type=acc.by_type(),
                     ci=bootstrap_ci(acc.hits, n_boot, boot_seed) if n_boot else None,
                     link_split=acc.link_split())
        for name, acc in rows.items()
    ]
    if oracle_anchor:
        note = (
            "Oracle entity-linking setting: CookiX is given the question's head "
            "entity as anchor and traverses the gold-evidence knowledge graph; BM25 "
            "ranks the same paragraphs by the raw question. This measures the "
            "relational reasoning engine, not free-text extraction/linking."
        )
    else:
        acc = (link_hits / len(evaluable)) if evaluable else 0.0
        # If the linker degraded, say so in the note. A run where the endpoint was
        # down otherwise reads as a run where the model was unhelpful.
        health = getattr(entity_linker, "health", None)
        health_note = f" Linker health: {health()}." if callable(health) else ""
        note = (
            f"End-to-end (non-oracle) setting: the anchor is chosen by the "
            f"'{linker}' entity linker, which recovered the gold head entity "
            f"{acc * 100:.1f}% of the time. CookiX's drop vs the oracle run is the "
            f"entity-linking cost — the honest open-domain frontier.{health_note}"
        )
    if not dataset.typed_relations:
        note += (
            f" This dataset has no relation labels, so its chains were rebuilt from "
            f"passage-level supervision with a placeholder relation "
            f"('{UNTYPED_RELATION}'). `path_match` is therefore **not reported** — "
            f"every edge shares one relation, so any traversal would match the gold "
            f"sequence trivially. hits@k and MRR remain valid; the typed-traversal "
            f"claim cannot be tested here."
        )
    if dense_retriever is not None:
        note += (
            f" A dense bi-encoder baseline ({dense_model}) is scored over the same "
            f"documents — the vector-database family, measured rather than argued."
        )
    return DatasetReport(
        dataset=dataset.name,
        n_examples=len(dataset),
        n_evaluable=len(evaluable),
        k=k,
        type_counts=dataset.type_counts(),
        scores=scores,
        note=note,
        linker="oracle" if oracle_anchor else linker,
        link_accuracy=None if oracle_anchor else (
            link_hits / len(evaluable) if evaluable else 0.0),
        bootstrap={"n_boot": n_boot, "seed": boot_seed} if n_boot else {},
    )


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def _hit(ranked: list[Retrieved], gold: str, k: int) -> float:
    return 1.0 if any(r.object_id == gold for r in ranked[:k]) else 0.0


def _mrr(ranked: list[Retrieved], gold: str) -> float:
    for i, r in enumerate(ranked, start=1):
        if r.object_id == gold:
            return 1.0 / i
    return 0.0


def _path_match(results, gold: str, gold_relations: tuple[str, ...]) -> float | None:
    """1.0 if CookiX reached the answer via the gold relation sequence.

    Only a path-returning retriever can score this; BM25 gets ``None`` (n/a).
    """
    gold_slugs = tuple(_slug(r) for r in gold_relations)
    for r in results:
        if r.object_id == gold:
            chain = tuple(s.relation for s in r.path)
            return 1.0 if chain == gold_slugs else 0.0
    return 0.0


@dataclass
class _Acc:
    _sums: dict[str, float] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)
    _by_type: dict[str, dict[str, float]] = field(default_factory=dict)
    _type_n: dict[str, int] = field(default_factory=dict)
    hits: list[float] = field(default_factory=list)
    _split: dict[str, list[float]] = field(default_factory=dict)

    def add(
        self, ex: RelExample, hit: float, mrr: float, path_match: float | None,
        link_ok: bool | None = None,
    ) -> None:
        self.hits.append(hit)
        if link_ok is not None:
            key = "link_correct" if link_ok else "link_wrong"
            self._split.setdefault(key, []).append(hit)
        self._bump("hits@k", hit)
        self._bump("mrr", mrr)
        if path_match is not None:
            self._bump("path_match", path_match)
        t = ex.qtype
        self._type_n[t] = self._type_n.get(t, 0) + 1
        bucket = self._by_type.setdefault(t, {})
        bucket["hits@k"] = bucket.get("hits@k", 0.0) + hit

    def _bump(self, key: str, value: float) -> None:
        self._sums[key] = self._sums.get(key, 0.0) + value
        self._counts[key] = self._counts.get(key, 0) + 1

    def means(self) -> dict[str, float]:
        return {k: self._sums[k] / self._counts[k] for k in self._sums if self._counts[k]}

    def link_split(self) -> dict[str, tuple[int, float]]:
        return {k: (len(v), sum(v) / len(v)) for k, v in self._split.items() if v}

    def by_type(self) -> dict[str, dict[str, float]]:
        return {
            t: {"hits@k": vals.get("hits@k", 0.0) / self._type_n[t]}
            for t, vals in self._by_type.items() if self._type_n.get(t)
        }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def to_markdown_dataset(report: DatasetReport) -> str:
    metrics = ["hits@k", "mrr", "path_match"]
    lines = [
        f"### External dataset: `{report.dataset}`",
        "",
        f"{report.n_examples} examples with gold chains · "
        f"{report.n_evaluable} evaluable (answer is a graph entity) · k={report.k}",
        "",
        "| retriever | " + " | ".join(metrics) + " |",
        "|" + "---|" * (len(metrics) + 1),
    ]
    for s in report.scores:
        cells = [s.name]
        for m in metrics:
            v = s.overall.get(m)
            cells.append(f"{v:.3f}" if v is not None else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    if any(s.ci for s in report.scores):
        b = report.bootstrap
        lines += ["", f"hits@k 95% bootstrap CI ({b.get('n_boot')} resamples, "
                      f"seed {b.get('seed')}):", "",
                  "| retriever | hits@k | 95% CI |", "|---|---|---|"]
        for s in report.scores:
            if s.ci:
                lines.append(f"| {s.name} | {s.overall.get('hits@k', 0.0):.3f} | "
                             f"[{s.ci[0]:.3f}, {s.ci[1]:.3f}] |")
    if any(s.link_split for s in report.scores):
        lines += ["", "hits@k split by whether the top anchor was the gold head entity:",
                  "", "| retriever | link correct (n) | hits@k | link wrong (n) | hits@k |",
                  "|---|---|---|---|---|"]
        for s in report.scores:
            c = s.link_split.get("link_correct", (0, 0.0))
            w = s.link_split.get("link_wrong", (0, 0.0))
            lines.append(f"| {s.name} | {c[0]} | {c[1]:.3f} | {w[0]} | {w[1]:.3f} |")
    lines.append("")
    lines.append(f"_{report.note}_")
    return "\n".join(lines)
