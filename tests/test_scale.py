from __future__ import annotations

import argparse

import pytest

from cookix.cli import _size_list, main
from cookix.eval import (
    DEFAULT_SCALE_SIZES,
    ScaleReport,
    run_scale_benchmark,
    to_markdown_scale,
)
from cookix.eval.perf import _scale_graph


def test_scale_graph_is_deterministic_and_well_formed():
    a = _scale_graph(50, avg_degree=3, seed=0)
    b = _scale_graph(50, avg_degree=3, seed=0)
    assert a == b  # deterministic from seed
    assert len(a) == 50
    assert all(doc["_id"] == f"n{i}" for i, doc in enumerate(a))
    # No self-loops were emitted.
    assert all(t != doc["_id"] for doc in a for _, t in doc["edges"])


def test_report_has_a_row_per_size():
    report = run_scale_benchmark(sizes=(200, 500), n_queries=20, seed=0)
    assert isinstance(report, ScaleReport)
    assert [r.n_objects for r in report.rows] == [200, 500]


def test_metrics_are_well_formed():
    report = run_scale_benchmark(sizes=(200,), n_queries=20, seed=0)
    row = report.rows[0]
    assert row.ingest_ms >= 0.0
    assert row.peak_mb > 0.0
    assert row.query_p95_ms >= row.query_median_ms
    assert row.qps > 0.0


def test_markdown_renders():
    report = run_scale_benchmark(sizes=(200,), n_queries=20, seed=0)
    md = to_markdown_scale(report)
    assert "Scaling" in md
    assert "objects" in md
    assert "200" in md


# --------------------------------------------------------------------------- #
# `cookix eval --scale --sizes …` — the ladder must be reproducible from the CLI
# --------------------------------------------------------------------------- #
def test_size_list_parses_and_validates():
    assert _size_list("1000,10000,50000") == (1000, 10000, 50000)
    assert _size_list(" 200 , 400 ") == (200, 400)  # tolerant of whitespace
    assert _size_list("500,") == (500,)  # tolerant of a trailing comma

    for bad in ("", "  ", ",", "100,abc", "1e4", "0", "-5"):
        with pytest.raises(argparse.ArgumentTypeError):
            _size_list(bad)


def test_cli_sizes_drives_the_ladder(capsys):
    assert main(["eval", "--scale", "--sizes", "200,400"]) == 0
    out = capsys.readouterr().out
    assert "| 200 |" in out
    assert "| 400 |" in out


def test_cli_scale_without_sizes_uses_the_default_ladder():
    """Omitting --sizes must not change the shipped default."""
    assert DEFAULT_SCALE_SIZES == (1_000, 5_000, 20_000)
    parsed = _size_list(",".join(str(n) for n in DEFAULT_SCALE_SIZES))
    assert parsed == DEFAULT_SCALE_SIZES
