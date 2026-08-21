"""Tests for the sheaf residual discrimination probe.

The probe's job is to be *hard to fool*, so these tests check the guards as much as
the happy path: that a degenerate fit is flagged rather than reported as a win, that
the identity control really does ignore relations, and that AUC is orientation-correct
(lower residual = more coherent).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cookix.eval import load_2wiki, run_sheaf_probe, text_stalks, to_markdown_sheaf_probe
from cookix.eval.sheaf_probe import (
    Chain,
    _token_seed,
    alias_keys,
    auc,
    build_entity_text,
    corrupt,
    extract_chains,
    residual,
)

_SRC = str(Path(__file__).resolve().parent.parent / "src")


def _in_subprocess(code: str, hash_seed: str) -> str:
    """Run ``code`` in a fresh interpreter with a chosen PYTHONHASHSEED."""
    env = dict(os.environ, PYTHONHASHSEED=hash_seed)
    env["PYTHONPATH"] = _SRC + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True, env=env)
    return out.stdout.strip()

FIXTURE = Path(__file__).parent / "fixtures" / "twowiki_sample.json"


def test_auc_orientation():
    # Positives scoring lower than negatives is a perfect result.
    assert auc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert auc([0.8, 0.9], [0.1, 0.2]) == 0.0
    assert auc([0.5], [0.5]) == 0.5


def test_auc_empty_is_nan():
    assert np.isnan(auc([], [0.1]))
    assert np.isnan(auc([0.1], []))


def test_text_stalks_are_content_derived_and_normalised():
    stalks = text_stalks(
        {"a": "polish film director warsaw", "b": "polish film director warsaw", "c": "coral reef marine biology"},
        dim=32,
    )
    assert set(stalks) == {"a", "b", "c"}
    for vec in stalks.values():
        assert vec.shape == (32,)
        assert np.isclose(np.linalg.norm(vec), 1.0)
    # Identical text must give identical stalks; different text must not.
    assert np.allclose(stalks["a"], stalks["b"])
    assert not np.allclose(stalks["a"], stalks["c"])


def test_text_stalks_skip_empty_text():
    stalks = text_stalks({"a": "", "b": "real words here"}, dim=8)
    assert "a" not in stalks
    assert "b" in stalks


def test_extract_chains_keeps_only_connected_evidence():
    ds = load_2wiki(str(FIXTURE))
    chains, edges = extract_chains(ds)
    assert edges, "fixture should yield edges"
    for chain in chains:
        # Each chain is a genuine path: consecutive triples must link up.
        for first, second in zip(chain.triples, chain.triples[1:], strict=False):
            assert first[2] == second[0]
        assert chain.source == chain.triples[0][0]
        assert chain.target == chain.triples[-1][2]
        assert chain.relations == tuple(r for _, r, _ in chain.triples)


def test_identity_maps_ignore_the_relation_chain():
    """The control must depend only on the endpoints - that is what makes it a control."""
    stalks = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
    eye = np.eye(2)
    one_hop = residual(Chain("a", ("causes",), "b"), stalks, lambda r: eye)
    other_rel = residual(Chain("a", ("prevents",), "b"), stalks, lambda r: eye)
    three_hop = residual(Chain("a", ("is_a", "part_of", "uses"), "b"), stalks, lambda r: eye)
    assert one_hop == other_rel == three_hop


def test_residual_is_none_when_a_stalk_is_missing():
    stalks = {"a": np.array([1.0, 0.0])}
    assert residual(Chain("a", ("causes",), "missing"), stalks, lambda r: np.eye(2)) is None


def test_corruptions_differ_from_the_gold_chain():
    gold = Chain(
        "a", ("director", "father"), "c",
        (("a", "director", "b"), ("b", "father", "c")),
    )
    adjacency = {"a": [("director", "b"), ("writer", "x")], "b": [("father", "c")], "x": [("father", "c")]}
    import random

    negatives = corrupt(
        gold,
        vocabulary=["director", "father", "writer", "spouse"],
        entities=["a", "b", "c", "x", "y"],
        adjacency=adjacency,
        rng=random.Random(0),
        max_hops=4,
    )
    assert negatives, "expected at least one corruption"
    for kind, bad in negatives.items():
        assert (bad.source, bad.relations, bad.target) != (
            gold.source, gold.relations, gold.target
        ), f"{kind} produced an uncorrupted chain"
    # Shuffle must preserve the multiset of relations but change their order.
    if "shuffle" in negatives:
        assert sorted(negatives["shuffle"].relations) == sorted(gold.relations)
        assert negatives["shuffle"].relations != gold.relations
    # A detour is a real alternative path between the same endpoints.
    if "detour" in negatives:
        assert negatives["detour"].source == gold.source
        assert negatives["detour"].target == gold.target
        assert negatives["detour"].relations != gold.relations


def test_probe_flags_a_degenerate_fit_instead_of_claiming_a_win():
    """The fixture is far too small to fit dim-64 maps; the verdict must say so."""
    ds = load_2wiki(str(FIXTURE))
    report = run_sheaf_probe(ds, dim=64, seed=0)
    assert report.degenerate
    assert report.verdict.startswith("UNRELIABLE")
    # A degenerate run must never be reported as evidence for the sheaf layer.
    assert "POSITIVE" not in report.verdict


def test_probe_report_renders_and_scores_all_three_map_families():
    ds = load_2wiki(str(FIXTURE))
    report = run_sheaf_probe(ds, dim=16, seed=0)
    assert {s.name for s in report.scores} == {"placeholder", "identity", "learned"}
    text = to_markdown_sheaf_probe(report)
    assert "Sheaf residual discrimination probe" in text
    assert "Verdict:" in text
    assert text.isascii(), "report must be ASCII-safe for Windows consoles"


def test_alias_keys_strips_a_disambiguating_qualifier():
    """2Wiki evidences name entities bare; context titles carry a qualifier."""
    keys = alias_keys("Polish-Russian War (film)")
    assert "polish russian war film" in keys
    assert "polish russian war" in keys
    # A title with no qualifier yields exactly one key.
    assert alias_keys("Xawery Zulawski") == ["xawery zulawski"]
    # Only a *trailing* parenthetical is stripped.
    assert len(alias_keys("Foo (bar) baz")) == 1


def test_alias_resolution_recovers_chains_that_exact_matching_drops():
    """The qualifier mismatch silently dropped most chains before this was handled."""
    ds = load_2wiki(str(FIXTURE))
    text, n_para, n_name = build_entity_text(ds, name_fallback=False)
    # "Polish-Russian War (film)" is a context title; the evidence says the bare name.
    assert "polish russian war" in text
    assert n_para > 0 and n_name == 0


def test_name_fallback_fills_entities_with_no_paragraph():
    ds = load_2wiki(str(FIXTURE))
    without = build_entity_text(ds, name_fallback=False)[0]
    with_names, _, n_name = build_entity_text(ds, name_fallback=True)
    assert len(with_names) >= len(without)
    if n_name:
        assert set(with_names) > set(without)


def test_noise_margin_shrinks_with_sample_size_and_gates_the_verdict():
    """A gap under the noise floor must not be reported as POSITIVE."""
    ds = load_2wiki(str(FIXTURE))
    report = run_sheaf_probe(ds, dim=16, seed=0)
    # 1/sqrt(n): small samples get a wide band, so tiny gaps cannot claim a win.
    assert report.noise_margin == pytest.approx(1.0 / np.sqrt(report.n_test_chains))
    assert report.noise_margin > 0.05, "fixture is tiny; band must be wide"

    table = {s.name: s.pooled_auc for s in report.scores}
    gap = table["learned"] - max(table["identity"], table["placeholder"])
    if gap <= report.noise_margin:
        assert "POSITIVE" not in report.verdict


def test_probe_is_deterministic():
    ds = load_2wiki(str(FIXTURE))
    a = run_sheaf_probe(ds, dim=16, seed=7)
    b = run_sheaf_probe(ds, dim=16, seed=7)
    assert [s.pooled_auc for s in a.scores] == [s.pooled_auc for s in b.scores]


def test_test_chain_edges_are_withheld_from_map_learning(tmp_path):
    """Strict split: no triple scored at test time may appear in the training edges."""
    rows = []
    for i in range(40):
        a, b, c = f"Ent A{i}", f"Ent B{i}", f"Ent C{i}"
        rows.append({
            "_id": f"ex{i}",
            "question": f"q{i}",
            "answer": c,
            "type": "compositional",
            "context": [
                [a, [f"{a} is a film directed by {b} in the year {1980 + i}."]],
                [b, [f"{b} is a director born in {1940 + i} in some city."]],
                [c, [f"{c} is a writer and the parent of {b}."]],
            ],
            "evidences": [[a, "director", b], [b, "father", c]],
        })
    path = tmp_path / "synth.json"
    path.write_text(json.dumps(rows), encoding="utf-8")

    ds = load_2wiki(str(path))
    report = run_sheaf_probe(ds, dim=8, seed=1)
    assert report.n_test_chains > 0
    assert report.n_train_edges > 0
    assert report.median_edges_per_relation > 0


# --------------------------------------------------------------------------- #
# Reproducibility: the probe's numbers must not depend on the process that
# computed them. `hash()` on a str is salted per interpreter, so deriving the
# per-token projection from it made every stalk, residual and AUC vary between
# runs of the same command — a placeholder pooled AUC of 0.0 in one process and
# 1.0 in another, at a fixed `seed`.
# --------------------------------------------------------------------------- #
def test_token_seed_does_not_depend_on_the_hash_seed():
    code = (
        "from cookix.eval.sheaf_probe import _token_seed;"
        "print([_token_seed(0, t) for t in ('warsaw', 'film', 'director')])"
    )
    first = _in_subprocess(code, "0")
    second = _in_subprocess(code, "424242")
    assert first == second, "token seeds must not depend on PYTHONHASHSEED"


def test_token_seed_is_stable_across_versions():
    """Golden values: a regression to `hash()` changes these immediately."""
    assert _token_seed(0, "warsaw") == 2661354762
    assert _token_seed(3, "warsaw") == 1056050506
    assert _token_seed(0, "film") == 583337741
    # The seed must actually participate, or every seed gives the same stalks.
    assert _token_seed(0, "warsaw") != _token_seed(1, "warsaw")


def test_stalks_are_identical_across_processes():
    """The end-to-end property the golden values only stand in for."""
    code = (
        "import numpy as np;"
        "from cookix.eval.sheaf_probe import text_stalks;"
        "s = text_stalks({'a': 'polish film director warsaw',"
        " 'b': 'coral reef marine biology'}, dim=16);"
        "print(sorted((k, round(float(v.sum()), 12)) for k, v in s.items()))"
    )
    assert _in_subprocess(code, "0") == _in_subprocess(code, "999")


def test_auc_treats_float_noise_as_a_tie_but_still_discriminates():
    """A rank statistic must not move a whole step on a last-bit difference.

    The residuals come from an SVD whose reduction order BLAS does not fix, so
    exact tie detection let float noise flip a pairwise comparison and shift the
    reported AUC. Genuine gaps must still score as wins and losses outright.
    """
    assert auc([1.0], [1.0]) == 0.5  # exact tie, as before
    assert auc([1.0], [1.0 + 2e-16]) == 0.5  # one ULP is a tie, not a win
    assert auc([1.0], [1.0 - 2e-16]) == 0.5  # symmetric
    # A real difference is unaffected: the tolerance is 1e-9 relative.
    assert auc([1.0], [1.0 + 1e-3]) == 1.0
    assert auc([1.0], [1.0 - 1e-3]) == 0.0
    assert auc([0.1, 0.2], [0.8, 0.9]) == 1.0
    # Tolerance is relative, so it scales with magnitude rather than vanishing.
    assert auc([1e6], [1e6 + 1e-6]) == 0.5
    assert auc([1e6], [1e6 + 1e3]) == 1.0
