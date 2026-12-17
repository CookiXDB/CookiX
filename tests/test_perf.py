from __future__ import annotations

import pytest

from cookix.eval import PerfReport, run_perf_benchmark, to_markdown_perf
from cookix.eval.perf import _percentile


def test_report_has_a_row_per_mode():
    report = run_perf_benchmark(seed=0, n_worlds=4, k=5, repeats=1,
                                modes=("graph", "reasoning"))
    assert isinstance(report, PerfReport)
    labels = [r.label for r in report.rows]
    assert labels == ["cookix-graph", "cookix-reasoning"]


def test_call_count_matches_workload():
    # n_calls must equal n_queries * repeats — every query is timed each repeat.
    report = run_perf_benchmark(seed=1, n_worlds=4, k=5, repeats=2,
                                modes=("graph",))
    row = report.rows[0]
    assert row.n_calls == report.n_queries * report.repeats


def test_timings_are_well_formed():
    report = run_perf_benchmark(seed=0, n_worlds=4, k=3, repeats=1,
                                modes=("graph",))
    row = report.rows[0]
    assert row.median_ms >= 0.0
    assert row.mean_ms >= 0.0
    assert row.p95_ms >= row.median_ms  # p95 cannot sit below the median
    assert row.qps > 0.0
    assert report.ingest_ms >= 0.0


def test_workload_is_deterministic_in_shape():
    a = run_perf_benchmark(seed=3, n_worlds=5, k=5, repeats=1, modes=("graph",))
    b = run_perf_benchmark(seed=3, n_worlds=5, k=5, repeats=1, modes=("graph",))
    assert a.corpus_name == b.corpus_name
    assert a.n_docs == b.n_docs
    assert a.n_queries == b.n_queries


def test_percentile_nearest_rank():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert _percentile(values, 100.0) == 50.0
    assert _percentile(values, 0.0) == 10.0  # clamps to the first element
    assert _percentile([], 95.0) == 0.0


def test_markdown_renders_every_mode():
    report = run_perf_benchmark(seed=0, n_worlds=4, k=5, repeats=1,
                                modes=("graph", "reasoning"))
    md = to_markdown_perf(report)
    assert "Performance" in md
    assert "cookix-graph" in md
    assert "cookix-reasoning" in md
    assert "queries/s" in md


# --------------------------------------------------------------------------- #
# Write-throughput benchmark. Phase 14's gate asks for a documented gain on an
# fsync-bound disk, so the benchmark has to ship rather than be run ad hoc.
# --------------------------------------------------------------------------- #
def test_write_benchmark_measures_both_modes(tmp_path):
    from cookix.eval import run_write_benchmark, to_markdown_writes

    report = run_write_benchmark(str(tmp_path / "wb"), thread_counts=(1, 2),
                                 writes_per_thread=20)
    assert report.fsync_us > 0.0  # the independent variable was measured
    assert {(r.threads, r.group_commit) for r in report.rows} == {
        (1, False), (1, True), (2, False), (2, True)
    }
    for row in report.rows:
        assert row.writes_per_s > 0.0
        assert row.writes == row.threads * 20
    md = to_markdown_writes(report)
    assert "group-commit" in md and "fsync" in md


def test_write_benchmark_refuses_to_report_unverified_numbers(tmp_path, monkeypatch):
    """A thread that raises does not fail its join.

    Without an explicit check the benchmark would report the speed of throwing
    exceptions as throughput — which is exactly what it did on first run.
    """
    import cookix.eval.writebench as wb

    class Exploding:
        def __init__(self, *a, **k):
            pass

        def put(self, obj):
            raise ValueError("boom")

        def __len__(self):
            return 0

    monkeypatch.setattr("cookix.storage.durable.DurableBackend", Exploding)
    with pytest.raises(RuntimeError, match="writer threads failed"):
        wb.run_write_benchmark(str(tmp_path / "wb2"), thread_counts=(2,),
                               writes_per_thread=5)
