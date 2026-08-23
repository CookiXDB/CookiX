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
    ) -> None:
        nodes = list(nodes)
        self._surface = SurfaceFormLinker(nodes)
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
        numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(candidates))
        prompt = (
            "A question reasons from a head entity to an answer. From the candidate "
            "entity names below, return ONLY the single candidate the question is "
            "primarily ABOUT (its starting point) — copy it exactly, nothing else.\n\n"
            f"Question: {question}\n\nCandidates:\n{numbered}"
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
        return self._match(raw.strip(), candidates)

    def health(self) -> str:
        """One line on whether the endpoint actually answered.

        Read this before trusting any accuracy figure from this linker: if every
        call failed, the accuracy reported is the *surface* linker's, not the
        model's.
        """
        if not self.calls:
            return "no model calls were made (every question had a single candidate)"
        rate = self.failures / self.calls
        verdict = (
            "UNUSABLE — the reported accuracy is the surface linker's"
            if rate > 0.5 else
            "degraded" if self.failures else "ok"
        )
        detail = f" · last error: {self.last_error}" if self.last_error else ""
        return (f"{self.calls} calls, {self.failures} failed "
                f"({rate:.1%}) — {verdict}{detail}")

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
        return candidates[0]


def make_linker(strategy: str, nodes: Iterable[str], entity_text: dict[str, str]):
    """Factory: ``"surface"`` (default), ``"bm25"``, ``"open"`` or ``"llm"``.

    ``"open"`` talks to a locally served open-weights model over an
    OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama), configured with
    ``COOKIX_OPEN_BASE_URL`` and ``COOKIX_OPEN_MODEL``. No key, no per-call cost,
    and the weights are pinned — so the published number is reproducible.
    ``"llm"`` is the hosted path and needs the ``cookix[llm]`` extra plus an
    ``ANTHROPIC_API_KEY``.
    """
    nodes = list(nodes)
    if strategy in ("bm25", "bm25-context"):
        return ContextBM25Linker(nodes, entity_text)
    if strategy in ("open", "openmodel", "vllm"):
        import os

        return OpenModelEntityLinker(
            nodes,
            base_url=os.environ.get("COOKIX_OPEN_BASE_URL", "http://127.0.0.1:8000/v1"),
            model=os.environ.get("COOKIX_OPEN_MODEL", "gpt-oss-20b"),
        )
    if strategy == "llm":
        return LLMEntityLinker(nodes)
    return SurfaceFormLinker(nodes)
