from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cookix.eval.datasets import (
    BM25Retriever,
    DenseRetriever,
    _unit_rows,
    build_graph,
    link_anchor,
    load_2wiki,
    normalise_entity,
    run_dataset_eval,
    to_markdown_dataset,
)

FIXTURE = str(Path(__file__).parent / "fixtures" / "twowiki_sample.json")


def test_loader_keeps_only_examples_with_evidence():
    ds = load_2wiki(FIXTURE)
    assert len(ds) == 3
    assert all(ex.evidences for ex in ds.examples)
    assert ds.type_counts()["compositional"] == 1


def test_anchor_and_gold_relations():
    ds = load_2wiki(FIXTURE)
    ex = next(e for e in ds.examples if e.qid == "ex_bridge_1")
    assert normalise_entity(ex.anchor) == "polish russian war film"
    assert ex.gold_relations == ("director", "father")


def test_graph_builds_typed_edges_from_triples():
    ds = load_2wiki(FIXTURE)
    db, text = build_graph(ds)
    director = db.get(normalise_entity("Polish-Russian War (film)"))
    assert director is not None
    rels = {(e.relation, e.target) for e in director.edges}
    assert ("director", normalise_entity("Xawery Zulawski")) in rels


def test_bm25_ranks_lexically_matching_paragraph_first():
    bm = BM25Retriever({
        "kabul": "Kabul is the capital and largest city of Afghanistan.",
        "coral": "An article about marine biology and coral reefs.",
    })
    top = bm.retrieve_ids("What is the capital of Afghanistan?", k=2)
    assert top[0].object_id == "kabul"


def test_cookix_traversal_recovers_multihop_answer():
    # The whole point: a 2-hop answer (director -> father) that is not lexically
    # adjacent to the question should be reachable by typed traversal.
    ds = load_2wiki(FIXTURE)
    report = run_dataset_eval(ds, k=10, modes=("graph",))
    cookix = next(s for s in report.scores if s.name == "cookix-graph")
    # Both bridge examples are evaluable (yes/no comparison answer is dropped).
    assert report.n_evaluable == 2
    assert cookix.overall["hits@k"] == 1.0  # traversal finds both answers
    # path_match is 0.5, not 1.0, and that is the honest result: the comparison
    # example injects a direct `boraq airlines --country--> afghanistan` edge into
    # the *global* graph, so bridge_2's answer is reached via that 1-hop shortcut
    # rather than its gold 2-hop chain. Strict gold-chain matching catches this —
    # exactly the distractor realism a single shared KG is meant to expose.
    assert cookix.overall["path_match"] == 0.5


def test_entity_linker_finds_head_entity():
    ds = load_2wiki(FIXTURE)
    _, text = build_graph(ds)
    nodes = set(text)
    bm = BM25Retriever({k: text.get(k, k) for k in nodes})
    # The director question should link to the film, not the answer entity.
    linked = link_anchor("Who is the director of film Polish-Russian War?", bm, nodes)
    assert linked == normalise_entity("Polish-Russian War (film)")


def test_non_oracle_eval_runs_and_notes_linking():
    ds = load_2wiki(FIXTURE)
    report = run_dataset_eval(ds, k=10, modes=("graph",), oracle_anchor=False)
    assert "non-oracle" in report.note.lower()
    # A cookix score is still produced (possibly lower than oracle).
    assert any(s.name == "cookix-graph" for s in report.scores)


def test_report_renders_markdown_with_both_retrievers():
    ds = load_2wiki(FIXTURE)
    md = to_markdown_dataset(run_dataset_eval(ds, k=10, modes=("graph", "reasoning")))
    assert "2wikimultihop" in md
    assert "bm25" in md
    assert "cookix-graph" in md
    assert "path_match" in md
    assert "Oracle entity-linking" in md


# --------------------------------------------------------------------------- #
# Dense baseline. `docs/paper/CLAIMS.md` lists "beats vector databases" as a
# claim that cannot be made because no dense retriever had ever been
# benchmarked. These tests cover the retriever's logic without the model, so the
# only thing the keyed run adds is the encoder's quality.
# --------------------------------------------------------------------------- #
def _stub_encoder(dim: int = 64):
    """Deterministic bag-of-words hashing — stands in for a neural encoder.

    Uses a stable hash rather than `hash()`, which is salted per process and
    would make these assertions depend on which interpreter ran them.
    """
    import hashlib

    def encode(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim))
        for i, text in enumerate(texts):
            for word in text.lower().split():
                h = hashlib.blake2b(word.encode(), digest_size=4).digest()
                out[i, int.from_bytes(h, "little") % dim] += 1.0
        return out

    return encode


def test_dense_ranks_the_semantically_closest_document_first():
    docs = {
        "paris": "capital city of france",
        "berlin": "capital city of germany",
        "reef": "coral marine biology ocean",
    }
    dense = DenseRetriever(docs, encoder=_stub_encoder())
    assert dense.retrieve_ids("coral marine biology", 3)[0].object_id == "reef"
    assert dense.retrieve_ids("france capital", 3)[0].object_id == "paris"


def test_dense_respects_k_and_returns_descending_scores():
    docs = {f"d{i}": f"document number {i} text" for i in range(10)}
    ranked = DenseRetriever(docs, encoder=_stub_encoder()).retrieve_ids("document text", 4)
    assert len(ranked) == 4
    assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)


def test_dense_is_reproducible_and_breaks_ties_deterministically():
    """Identical documents tie exactly; the order must not be arbitrary."""
    docs = {"b": "same text", "a": "same text", "c": "same text"}
    dense = DenseRetriever(docs, encoder=_stub_encoder())
    first = [r.object_id for r in dense.retrieve_ids("same text", 3)]
    second = [r.object_id for r in dense.retrieve_ids("same text", 3)]
    assert first == second == ["a", "b", "c"]  # tie broken by id, not insertion


def test_dense_handles_an_empty_corpus_and_empty_documents():
    assert DenseRetriever({}, encoder=_stub_encoder()).retrieve_ids("q", 5) == []
    # An empty document encodes to a zero vector; cosine must not be NaN.
    ranked = DenseRetriever({"a": "", "b": "real words"},
                            encoder=_stub_encoder()).retrieve_ids("real", 2)
    assert all(not np.isnan(r.score) for r in ranked)


def test_unit_rows_normalises_and_leaves_zero_rows_alone():
    out = _unit_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(out[0]), 1.0)
    assert np.allclose(out[1], 0.0)  # zero row stays zero rather than becoming NaN


def test_dense_appears_as_its_own_row_in_the_report():
    ds = load_2wiki(FIXTURE)
    report = run_dataset_eval(ds, k=10, dense_encoder=_stub_encoder())
    names = [s.name for s in report.scores]
    assert "dense" in names and "bm25" in names
    # It must be scored on the same documents, so it is comparable to BM25.
    assert "dense bi-encoder" in report.note
    md = to_markdown_dataset(report)
    assert "| dense |" in md


def test_dense_is_absent_unless_asked_for():
    """The default run must not change, and must not import the optional model."""
    report = run_dataset_eval(load_2wiki(FIXTURE), k=10)
    assert "dense" not in [s.name for s in report.scores]


def test_dense_without_the_optional_dependency_explains_the_install():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("sentence-transformers is installed; the error path cannot fire")
    with pytest.raises(ImportError, match=r'cookix\[dense\]'):
        DenseRetriever({"a": "text"})
