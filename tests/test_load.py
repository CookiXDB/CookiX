from __future__ import annotations

import socket

import pytest

from cookix.eval.load import _rss_mb

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from cookix.eval import LoadReport, run_load_test, to_markdown_load  # noqa: E402


def _free_port() -> int:
    """Ask the OS for an unused port, so tests never collide with each other, with a
    running server, or with ops/isambard/soak.sbatch (which uses 18931 and 18932)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_rss_is_positive_or_none():
    m = _rss_mb()
    assert m is None or m > 0.0


def test_load_test_runs_with_no_errors():
    # A short real load test: starts the server on a socket and hammers it.
    report = run_load_test(objects=500, workers=4, duration_s=2.0, port=_free_port())
    assert isinstance(report, LoadReport)
    assert report.requests > 0
    assert report.errors == 0  # the server must not drop requests under load
    assert report.rps > 0.0
    assert report.p99_ms >= report.median_ms


def test_load_markdown_renders():
    report = run_load_test(objects=300, workers=2, duration_s=1.5, port=_free_port())
    md = to_markdown_load(report)
    assert "Load / soak" in md
    assert "Throughput" in md
    assert "Errors" in md


def test_peak_memory_is_never_below_start_or_end():
    """A 'peak' that undershoots the final reading is not a peak.

    The sampler thread stops at the deadline while the end reading is taken after
    the workers join, so a samples-only maximum can be lower than `end`. A real
    2-hour soak printed `start 396.0 · peak 396.0 · end 432.0`, which reads as
    "memory never rose" when it had risen by 36 MB.
    """
    report = run_load_test(objects=200, workers=2, duration_s=1.0, port=_free_port())
    if report.mem_start_mb is None:
        pytest.skip("no RSS available on this platform")
    assert report.mem_peak_mb >= report.mem_start_mb
    assert report.mem_peak_mb >= report.mem_end_mb
    # growth stays defined as end - start, which is the leak signal.
    assert report.mem_growth_mb == pytest.approx(
        report.mem_end_mb - report.mem_start_mb
    )
