"""Write-throughput benchmark: does WAL group-commit actually pay off?

Phase 14's exit gate asks for "a documented write-throughput gain on an
``fsync``-bound disk". That qualifier is the whole point. Group-commit lets
concurrent writers share one ``fsync`` instead of paying one apiece, so its value
depends entirely on what an ``fsync`` costs:

* On a **local, cached** filesystem ``fsync`` is nearly free, the global write
  lock and the GIL serialise writers anyway, and batching has almost nothing to
  batch — the previously measured ~3% (902 → 933 writes/s) is that regime.
* On a **networked** filesystem (Lustre, NFS, EBS-style block storage) an
  ``fsync`` is a round trip. Sharing one across N writers is then the difference
  between N round trips and one.

So the honest way to report this optimization is as a curve against ``fsync``
cost, not a single number. This measures both modes at a caller-chosen path, so
the same command run on ``$LOCALDIR`` (tmpfs) and on Lustre produces the two ends
of that curve.
"""

from __future__ import annotations

import shutil
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class WriteRow:
    """One (mode, threads) measurement."""

    label: str
    group_commit: bool
    threads: int
    writes: int
    seconds: float
    writes_per_s: float
    fsync_us: float


@dataclass
class WriteReport:
    path: str
    filesystem: str
    fsync_us: float
    rows: list[WriteRow]


def measure_fsync_us(path: Path, samples: int = 40) -> float:
    """Median cost of one ``fsync`` on this filesystem, in microseconds.

    This is the independent variable the whole benchmark turns on, so it is
    measured rather than assumed from the mount type.
    """
    import os

    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".fsync_probe"
    times: list[float] = []
    fd = os.open(probe, os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        for _ in range(samples):
            os.write(fd, b"x" * 512)
            start = time.perf_counter()
            os.fsync(fd)
            times.append((time.perf_counter() - start) * 1e6)
    finally:
        os.close(fd)
        probe.unlink(missing_ok=True)
    return statistics.median(times)


def _run_one(path: Path, group_commit: bool, threads: int, per_thread: int) -> float:
    """Return elapsed seconds for ``threads × per_thread`` concurrent inserts."""
    from ..storage.durable import DurableBackend

    if path.exists():
        shutil.rmtree(path)
    backend = DurableBackend(str(path), group_commit=group_commit)

    from ..model import Edge, KnowledgeObject

    barrier = threading.Barrier(threads)
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def worker(w: int) -> None:
        try:
            barrier.wait()  # start together, so the concurrency is real
            for i in range(per_thread):
                backend.put(KnowledgeObject(
                    id=f"w{w}-{i}", content=f"value {i}",
                    edges=[Edge(relation="causes", target=f"w{w}-{max(0, i - 1)}")],
                ))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the parent
            with errors_lock:
                errors.append(exc)

    workers = [threading.Thread(target=worker, args=(w,)) for w in range(threads)]
    start = time.perf_counter()
    for t in workers:
        t.start()
    for t in workers:
        t.join()
    elapsed = time.perf_counter() - start

    # A thread that raises does not fail its join, so without these checks the
    # benchmark happily reports the speed of throwing exceptions. Ask for it.
    if errors:
        raise RuntimeError(
            f"{len(errors)} of {threads} writer threads failed; "
            f"first error: {errors[0]!r}"
        ) from errors[0]
    expected = threads * per_thread
    stored = len(backend)
    if stored != expected:
        raise RuntimeError(
            f"wrote {expected} objects but the store holds {stored} — "
            "the measurement is not of what it claims"
        )
    close = getattr(backend, "close", None)
    if callable(close):
        close()
    shutil.rmtree(path, ignore_errors=True)
    return elapsed


def run_write_benchmark(
    path: str,
    thread_counts: tuple[int, ...] = (1, 4, 8, 16),
    writes_per_thread: int = 200,
) -> WriteReport:
    """Measure writes/s with and without group-commit at each thread count."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    fsync_us = measure_fsync_us(root)

    rows: list[WriteRow] = []
    for threads in thread_counts:
        for group_commit in (False, True):
            elapsed = _run_one(root / "bench", group_commit, threads, writes_per_thread)
            total = threads * writes_per_thread
            rows.append(WriteRow(
                label=f"{'group' if group_commit else 'single'}-commit",
                group_commit=group_commit, threads=threads, writes=total,
                seconds=elapsed, writes_per_s=total / elapsed if elapsed else 0.0,
                fsync_us=fsync_us,
            ))
    return WriteReport(path=str(root), filesystem=_fstype(root),
                       fsync_us=fsync_us, rows=rows)


def _fstype(path: Path) -> str:
    """Best-effort filesystem name, for the record in the report."""
    try:
        import subprocess
        out = subprocess.run(["stat", "-f", "-c", "%T", str(path)],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:  # noqa: BLE001 - a missing `stat` must not fail the benchmark
        pass
    return "unknown"


def to_markdown_writes(report: WriteReport) -> str:
    lines = [
        "### Write throughput: group-commit vs single-commit",
        "",
        f"path `{report.path}` · filesystem **{report.filesystem}** · "
        f"median `fsync` **{report.fsync_us:.0f} µs**",
        "",
        "| threads | single-commit w/s | group-commit w/s | gain |",
        "|---|---|---|---|",
    ]
    by_threads: dict[int, dict[bool, float]] = {}
    for r in report.rows:
        by_threads.setdefault(r.threads, {})[r.group_commit] = r.writes_per_s
    for threads in sorted(by_threads):
        single = by_threads[threads].get(False, 0.0)
        group = by_threads[threads].get(True, 0.0)
        gain = ((group / single) - 1.0) * 100 if single else 0.0
        lines.append(f"| {threads} | {single:.0f} | {group:.0f} | {gain:+.1f}% |")
    lines += [
        "",
        "Group-commit shares one `fsync` across concurrent writers, so its payoff "
        "scales with what an `fsync` costs. Run this on a local filesystem and on "
        "a networked one to see both ends of that curve: the optimization is "
        "standard and correct, but its value is a property of the storage, not of "
        "the code.",
    ]
    return "\n".join(lines)
