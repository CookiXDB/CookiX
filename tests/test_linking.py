from __future__ import annotations

import pytest

from cookix.eval.datasets import normalise_entity
from cookix.eval.linking import LLMEntityLinker, SurfaceFormLinker, make_linker


class _FakeClient:
    """Stand-in Anthropic client: returns whatever text we program, records the prompt."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompt = None
        self.messages = self

    def create(self, model, max_tokens, messages):  # noqa: D401, ANN001
        self.prompt = messages[0]["content"]
        text = self.reply
        return type("Msg", (), {"content": [type("C", (), {"text": text})()]})()


def test_surface_linker_finds_literal_mention():
    nodes = [
        normalise_entity("Polish-Russian War (film)"),
        normalise_entity("Xawery Zulawski"),
        normalise_entity("Andrzej Zulawski"),
        normalise_entity("Boraq Airlines"),
    ]
    linker = SurfaceFormLinker(nodes)
    q = "Who is the father of the director of film Polish-Russian War (Film)?"
    assert linker.link(q) == normalise_entity("Polish-Russian War (film)")


def test_surface_linker_prefers_more_specific_name():
    nodes = [normalise_entity("War"), normalise_entity("Polish-Russian War (film)")]
    linker = SurfaceFormLinker(nodes)
    # Both share "war", but the full multi-token mention should win.
    assert linker.link("about the Polish-Russian War film") \
        == normalise_entity("Polish-Russian War (film)")


def test_surface_linker_returns_none_when_no_overlap():
    linker = SurfaceFormLinker([normalise_entity("Boraq Airlines")])
    assert linker.link("an unrelated question about cooking") is None


def test_make_linker_dispatch():
    nodes = [normalise_entity("Kabul")]
    assert make_linker("surface", nodes, {}).name == "surface"
    assert make_linker("bm25", nodes, {"kabul": "Kabul is in Afghanistan"}).name \
        == "bm25-context"


def test_llm_linker_picks_from_shortlist_with_fake_client():
    # Two nodes share the token "russian", so both are shortlisted -> the LLM is
    # actually consulted (a single candidate would short-circuit without a call).
    nodes = [
        normalise_entity("Polish-Russian War (film)"),
        normalise_entity("Russian Cinema"),
        normalise_entity("Andrzej Zulawski"),
    ]
    fake = _FakeClient(reply=normalise_entity("Polish-Russian War (film)"))
    linker = LLMEntityLinker(nodes, client=fake)
    out = linker.link("Who is the father of the director of film Polish-Russian War?")
    assert out == normalise_entity("Polish-Russian War (film)")
    assert fake.prompt is not None and "polish russian war film" in fake.prompt


def test_llm_linker_tolerates_numbered_or_noisy_reply():
    nodes = [normalise_entity("Boraq Airlines"), normalise_entity("Kabul")]
    fake = _FakeClient(reply="The answer is: Boraq Airlines.")
    linker = LLMEntityLinker(nodes, client=fake)
    assert linker.link("Where is Boraq Airlines headquartered?") \
        == normalise_entity("Boraq Airlines")


# --------------------------------------------------------------------------- #
# Open-model linker. Points at any OpenAI-compatible endpoint (vLLM, llama.cpp,
# Ollama) so the benchmark it feeds costs nothing per call and pins its weights —
# a published number that needs a paid third-party endpoint is one nobody can
# reproduce.
# --------------------------------------------------------------------------- #
_NODES = ["polish russian war film", "xawery zulawski", "malgorzata braunek",
          "war and peace", "russian revolution", "polish cinema", "st georges park"]
_Q = "Who is the mother of the director of the film Polish-Russian War?"


def _linker(reply=None, **kw):
    from cookix.eval.linking import OpenModelEntityLinker

    transport = (lambda payload: reply) if reply is not None else None
    return OpenModelEntityLinker(_NODES, transport=transport, **kw)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("xawery zulawski", "xawery zulawski"),                    # exact
        ('"Xawery Zulawski"', "xawery zulawski"),                  # quoted
        ("Xawery Zulawski.", "xawery zulawski"),                   # trailing period
        ("1. Xawery Zulawski\nThat is the director.", "xawery zulawski"),
        ("3) Malgorzata Braunek", "malgorzata braunek"),            # paren numbering
        ("St. Georges Park", "st georges park"),                    # entity contains a dot
        ("Sure! The answer is Polish Cinema.", "polish cinema"),    # prose wrapper
    ],
)
def test_open_model_replies_are_parsed(reply, expected):
    """Open models are chattier than hosted ones; the parse has to survive it.

    Two of these were regressions. Splitting on "." to trim prose turned
    "1. Xawery Zulawski" into "1" — matching nothing and silently falling back to
    the surface linker's answer, which looks like a working linker producing bad
    accuracy rather than a parsing bug. It also destroyed any entity whose name
    contains a period.
    """
    assert _linker(reply).link(_Q) == expected


def test_open_model_degrades_when_the_endpoint_is_down():
    """A dead server must not abort a 2,000-example run partway through."""
    from cookix.eval.linking import OpenModelEntityLinker

    def boom(payload):
        raise OSError("connection refused")

    got = OpenModelEntityLinker(_NODES, transport=boom).link(_Q)
    assert got is not None, "should fall back to the surface candidate"


def test_open_model_requests_are_deterministic():
    """A linking benchmark that moves between identical runs is not a measurement."""
    seen = []
    _linker("xawery zulawski", model="gpt-oss-20b").link(_Q)

    def capture(payload):
        seen.append(payload)
        return "xawery zulawski"

    from cookix.eval.linking import OpenModelEntityLinker

    OpenModelEntityLinker(_NODES, transport=capture, model="gpt-oss-20b").link(_Q)
    assert seen[0]["temperature"] == 0.0
    assert seen[0]["model"] == "gpt-oss-20b"
    assert seen[0]["max_tokens"] == 64


def test_a_single_candidate_skips_the_model_call():
    """No point spending a call — or a GPU second — on a sure thing."""
    from cookix.eval.linking import OpenModelEntityLinker

    calls = []

    def counting(payload):
        calls.append(payload)
        return "anything"

    linker = OpenModelEntityLinker(["only one entity"], transport=counting)
    assert linker.link("something about only one entity") == "only one entity"
    assert calls == []


def test_factory_exposes_the_open_strategy(monkeypatch):
    from cookix.eval.linking import OpenModelEntityLinker, make_linker

    monkeypatch.setenv("COOKIX_OPEN_MODEL", "gpt-oss-120b")
    monkeypatch.setenv("COOKIX_OPEN_BASE_URL", "http://node:9000/v1")
    linker = make_linker("open", _NODES, {})
    assert isinstance(linker, OpenModelEntityLinker)
    assert linker._model == "gpt-oss-120b"
    assert linker._base_url == "http://node:9000/v1"


def test_cli_accepts_the_open_linker():
    """The strategy existed in make_linker but not in argparse's choices, so
    `--linker open` was rejected at the CLI and a whole benchmark stage failed
    after the model had already loaded."""
    from cookix.cli import main

    # Returns 2 for the missing --path. The point is that argparse accepted
    # "open" as a choice at all; before this it exited with an invalid-choice
    # error after the model had already been loaded by the job.
    assert main(["eval", "--dataset", "2wiki", "--linker", "open"]) == 2


def test_open_linker_counts_failures_instead_of_hiding_them():
    """A silent fallback turns a dead endpoint into a plausible accuracy figure.

    This is exactly what happened on the first real run: the model was on CPU
    because torch was built for the wrong CUDA version, every request exceeded
    the timeout, and the linker returned the surface answer each time. Without
    accounting, the benchmark would have reported "the open model does not beat
    exact name matching" — a wrong conclusion indistinguishable from a result.
    """
    from cookix.eval.linking import OpenModelEntityLinker

    def dead(payload):
        raise TimeoutError("timed out")

    linker = OpenModelEntityLinker(_NODES, transport=dead)
    for _ in range(4):
        linker.link(_Q)
    assert linker.calls == 4
    assert linker.failures == 4
    assert "UNUSABLE" in linker.health()
    assert "TimeoutError" in linker.health()


def test_open_linker_health_is_clean_when_the_endpoint_answers():
    from cookix.eval.linking import OpenModelEntityLinker

    # Reply must actually be one of the candidates, or it counts as unmatched.
    linker = OpenModelEntityLinker(_NODES, transport=lambda p: "xawery zulawski")
    linker.link(_Q)
    assert linker.failures == 0
    assert linker.unmatched == 0
    # The verdict is "ok"; the divergence note follows it, so match on substring
    # rather than the end of the line.
    assert "— ok" in linker.health()


def test_open_linker_counts_unmatched_replies_separately():
    """A reply that matches no candidate also ends in the surface answer.

    Counting only transport failures gave a misleading "0 failed — ok" on a run
    whose accuracy was 57.4% against a shortlist containing the right answer 99.1%
    of the time. Either path — a failed call or an unparseable reply — returns
    candidates[0], so both have to be visible.
    """
    from cookix.eval.linking import OpenModelEntityLinker

    linker = OpenModelEntityLinker(_NODES, transport=lambda p: "not a candidate at all")
    for _ in range(4):
        linker.link(_Q)
    assert linker.failures == 0
    assert linker.unmatched == 4
    assert "UNUSABLE" in linker.health()
    assert "unmatched reply" in linker.health()


def test_open_linker_timeout_allows_for_a_slow_local_model():
    """60s is not enough for a 20B model on a cold cache; that was the bug."""
    from cookix.eval.linking import OpenModelEntityLinker

    assert OpenModelEntityLinker(_NODES)._timeout >= 300.0


def test_open_linker_counts_divergence_from_the_top_candidate():
    """Identical accuracy to the surface linker has two explanations.

    Either the model genuinely agrees with the top lexical match, or it is
    anchored to the first item it is shown. The accuracy figure cannot tell those
    apart — a run where the model contributed nothing looks exactly like a run
    where it agreed. Counting divergence separates them.
    """
    from cookix.eval.linking import OpenModelEntityLinker, SurfaceFormLinker

    order = SurfaceFormLinker(_NODES).rank(_Q, 20)
    top, other = order[0], next(c for c in order if c != order[0])

    echoes = OpenModelEntityLinker(_NODES, transport=lambda p: top)
    echoes.link(_Q)
    assert echoes.diverged == 0
    assert "NEVER departed" in echoes.health()

    picks = OpenModelEntityLinker(_NODES, transport=lambda p: other)
    picks.link(_Q)
    assert picks.diverged == 1
    assert "diverged from the top surface candidate" in picks.health()


def test_open_linker_shuffles_candidates_deterministically():
    """Surface-score order caused positional anchoring: 134 calls, 0 divergences.

    Shuffling breaks the bias, but it has to be reproducible or the benchmark
    stops being repeatable — so the seed comes from the question via BLAKE2b, not
    from `hash()`, which is salted per process.
    """
    from cookix.eval.linking import OpenModelEntityLinker

    linker = OpenModelEntityLinker(_NODES, transport=lambda p: "1")
    a = linker._shuffled(_Q, _NODES)
    b = linker._shuffled(_Q, _NODES)
    assert a == b, "same question must give the same order"
    assert sorted(a) == sorted(_NODES), "shuffle must not drop or add candidates"
    assert linker._shuffled("a different question", _NODES) != a or len(_NODES) < 3


def test_open_linker_reads_an_index_reply():
    """Asking for a number removes the string-matching problem entirely."""
    from cookix.eval.linking import OpenModelEntityLinker

    linker = OpenModelEntityLinker(_NODES, transport=lambda p: "3")
    order = linker._shuffled(_Q, linker._surface.rank(_Q, 20))
    assert linker.link(_Q) == order[2]

    # Out-of-range and non-numeric fall through to name matching.
    assert OpenModelEntityLinker(_NODES, transport=lambda p: "999").link(_Q) is not None
    assert OpenModelEntityLinker(
        _NODES, transport=lambda p: "xawery zulawski"
    ).link(_Q) == "xawery zulawski"


def test_open_linker_includes_disambiguating_text_when_available():
    """Normalised keys alone are often not distinguishable; snippets fix that."""
    from cookix.eval.linking import OpenModelEntityLinker

    captured = {}

    def capture(payload):
        captured["prompt"] = payload["messages"][0]["content"]
        return "1"

    # Must be an entity the surface ranker actually shortlists for this question,
    # or its snippet never reaches the prompt.
    text = {"polish russian war film": "a 2009 Polish film directed by Xawery Zulawski"}
    OpenModelEntityLinker(_NODES, transport=capture, entity_text=text).link(_Q)
    assert "directed by Xawery Zulawski" in captured["prompt"]
    assert "just the digits" in captured["prompt"]


def test_entity_titles_recover_what_normalisation_strips():
    from cookix.eval.datasets import entity_titles, load_2wiki, normalise_entity

    ds = load_2wiki("tests/fixtures/twowiki_sample.json")
    titles = entity_titles(ds)
    # The disambiguating parenthetical is the whole point: without it,
    # "Polish-Russian War (film)" and "Polish-Russian War" are the same string.
    assert titles["polish russian war film"] == "Polish-Russian War (film)"
    for key, title in titles.items():
        assert normalise_entity(title) == key, "title must normalise back to its key"


def test_open_linker_shows_titles_but_returns_keys():
    """The model reads a legible list; the graph still gets its normalised key."""
    from cookix.eval.linking import OpenModelEntityLinker

    nodes = ["polish russian war film", "polish russian war", "polish cinema"]
    titles = {"polish russian war film": "Polish-Russian War (film)",
              "polish russian war": "Polish-Russian War",
              "polish cinema": "Polish Cinema"}
    seen = {}

    def capture(payload):
        seen["prompt"] = payload["messages"][0]["content"]
        return "1"

    linker = OpenModelEntityLinker(nodes, transport=capture, entity_titles=titles)
    picked = linker.link("Who directed the film Polish-Russian War?")
    assert "Polish-Russian War (film)" in seen["prompt"], "titles must be displayed"
    assert picked in nodes, "but the returned value must be a graph key, not a title"
