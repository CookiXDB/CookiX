from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from cookix.extraction import extractor as ex
from cookix.extraction.extractor import LLMExtractor, Triple, parse_llm_triples


def _reply(*items: object) -> str:
    return json.dumps(list(items))


def _t(s: object = "aspirin", r: object = "causes", o: object = "relief") -> dict:
    return {"subject": s, "relation": r, "object": o}


def test_valid_triples_unchanged() -> None:
    out = parse_llm_triples("Here you go:\n" + _reply(_t(), _t("a b", "requires", "c")))
    assert out == [Triple("aspirin", "causes", "relief"), Triple("a b", "requires", "c")]


def test_off_vocabulary_relation_still_filtered() -> None:
    assert parse_llm_triples(_reply(_t(r="not_a_relation"), _t(r=5), _t(r=None))) == []


@pytest.mark.parametrize(
    "bad",
    [None, 7, ["x"], {"a": 1}, "", "   ", "x" * (ex.MAX_ENTITY_LEN + 1), "a\nb", "a\x00b", "a\tb"],
)
@pytest.mark.parametrize("side", ["subject", "object"])
def test_invalid_entity_dropped(bad: object, side: str, caplog: pytest.LogCaptureFixture) -> None:
    item = _t()
    item[side] = bad
    with caplog.at_level(logging.WARNING, logger=ex.logger.name):
        out = parse_llm_triples(_reply(item, _t("ok", "causes", "fine")))
    assert out == [Triple("ok", "causes", "fine")]
    assert "dropped 1" in caplog.text


def test_entity_at_length_cap_accepted() -> None:
    name = "x" * ex.MAX_ENTITY_LEN
    assert parse_llm_triples(_reply(_t(s=name))) == [Triple(name, "causes", "relief")]


def test_malformed_items_do_not_crash() -> None:
    assert parse_llm_triples(_reply("str", 3, None, [1], _t())) == [Triple("aspirin", "causes", "relief")]
    assert parse_llm_triples("[not json]") == []
    assert parse_llm_triples("no array here") == []
    assert parse_llm_triples("") == []


def test_triple_count_bounded(caplog: pytest.LogCaptureFixture) -> None:
    items = [_t(s=f"s{i}") for i in range(ex.MAX_TRIPLES + 10)]
    with caplog.at_level(logging.WARNING, logger=ex.logger.name):
        out = parse_llm_triples(_reply(*items))
    assert len(out) == ex.MAX_TRIPLES
    assert out[0].subject == "s0"
    assert "dropped 10" in caplog.text


def test_reply_bytes_bounded(caplog: pytest.LogCaptureFixture) -> None:
    pad = " " * ex.MAX_REPLY_BYTES
    with caplog.at_level(logging.WARNING, logger=ex.logger.name):
        assert parse_llm_triples(_reply(_t()) + pad) == []
    assert "exceeds" in caplog.text


def test_reply_bound_counts_bytes_not_chars() -> None:
    # Multi-byte characters: under the cap in characters, over it in bytes.
    raw = _reply(_t()) + "é" * (ex.MAX_REPLY_BYTES // 2)
    assert len(raw) < ex.MAX_REPLY_BYTES < len(raw.encode())
    assert parse_llm_triples(raw) == []


def _extractor_with_reply(text: str | None) -> LLMExtractor:
    blocks = [] if text is None else [SimpleNamespace(text=text)]
    client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **_: SimpleNamespace(content=blocks))
    )
    inst = object.__new__(LLMExtractor)
    inst._client = client
    inst._model = "m"
    return inst


def test_extract_uses_validation() -> None:
    e = _extractor_with_reply(_reply(_t(), _t(s="")))
    assert e.extract("text") == [Triple("aspirin", "causes", "relief")]


def test_extract_empty_content_returns_empty() -> None:
    assert _extractor_with_reply(None).extract("text") == []
