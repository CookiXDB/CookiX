#!/usr/bin/env python3
"""Scale-ladder driver: how far does the in-memory backend actually go?

`cookix eval --scale` hardcodes ``sizes=(1_000, 5_000, 20_000)``, so the shipped
CLI cannot produce a rung above 20k. This driver calls
:func:`cookix.eval.run_scale_benchmark` once per size instead, which does three
things the CLI path cannot:

* **Reaches 10**6.** Sizes come from the command line.
* **Checkpoints every rung.** Results are written to disk after each size, so a
  walltime kill or an OOM at the top of the ladder still leaves every completed
  rung recorded rather than losing the whole run.
* **Cross-checks memory.** The library reports the ``tracemalloc`` peak (Python
  allocations only); we also record process max RSS, which is the number an
  operator actually has to provision for.

Machine metadata is recorded alongside the numbers because the timings are
wall-clock and only meaningful with the CPU and Python build named.

    python scale_run.py --sizes 1000,10000,50000,200000,1000000 --out-dir results
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from cookix import __version__ as cookix_version
from cookix.eval import ScaleReport, run_scale_benchmark, to_markdown_scale


def max_rss_mb() -> float:
    """Process high-water RSS in MiB.

    Note this is *monotonic* — it never falls when a rung's graph is freed, so
    per-rung values read as "max RSS reached by the end of this rung".
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS/BSD reports bytes.
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return raw / divisor


def machine_info() -> dict:
    return {
        "cookix": cookix_version,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "platform": platform.platform(),
        "node": platform.node(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", default="1000,10000,50000,200000,1000000",
                   help="comma-separated object counts, ascending (default: 1k…1M)")
    p.add_argument("--avg-degree", type=int, default=4,
                   help="outgoing typed edges per object (default: 4, matches README)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    p.add_argument("--n-queries", type=int, default=200,
                   help="anchor-only traversals timed per size (default: 200)")
    p.add_argument("--max-hops", type=int, default=4, help="traversal depth (default: 4)")
    p.add_argument("--out-dir", default=".", help="where to write results (default: cwd)")
    args = p.parse_args()

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "scale.json", out_dir / "scale.md"

    info = machine_info()
    print(f"CookiX {info['cookix']} · Python {info['python']} · {info['machine']}")
    print(f"host {info['node']}")
    print(f"ladder: {sizes}  (degree {args.avg_degree}, "
          f"{args.n_queries} queries/rung, max_hops {args.max_hops})")
    print(f"results → {json_path} (rewritten after every rung)\n", flush=True)

    rows, records = [], []
    for n in sizes:
        gc.collect()  # free the previous rung's graph before measuring this one
        print(f"[{n:>9,}] building…", end=" ", flush=True)
        started = time.perf_counter()
        try:
            report = run_scale_benchmark(
                sizes=(n,), avg_degree=args.avg_degree, seed=args.seed,
                n_queries=args.n_queries, max_hops=args.max_hops,
            )
        except MemoryError:
            # The ceiling is itself a result — record where it landed and stop.
            print(f"MemoryError at {n:,} objects (max RSS {max_rss_mb():.0f} MiB)")
            records.append({"n_objects": n, "error": "MemoryError",
                            "max_rss_mb": round(max_rss_mb(), 1)})
            break

        row = report.rows[0]
        rows.append(row)
        wall_s = time.perf_counter() - started
        rss = max_rss_mb()
        records.append({**asdict(row), "max_rss_mb": round(rss, 1),
                        "rung_wall_s": round(wall_s, 1)})
        print(f"ingest {row.ingest_ms / 1000:.1f}s · median {row.query_median_ms:.2f}ms "
              f"· p95 {row.query_p95_ms:.2f}ms · {row.qps:.0f} q/s "
              f"· traced {row.peak_mb:.0f}MiB · RSS {rss:.0f}MiB · {wall_s:.0f}s")

        # Checkpoint after every rung: a kill at 10**6 must not lose 2*10**5.
        payload = {"machine": info, "seed": args.seed, "avg_degree": args.avg_degree,
                   "max_hops": args.max_hops, "n_queries": args.n_queries,
                   "rungs": records}
        json_path.write_text(json.dumps(payload, indent=2) + "\n")
        if rows:
            # Reuse the library's own formatter so the table matches `cookix eval --scale`.
            md = to_markdown_scale(ScaleReport(
                seed=args.seed, avg_degree=args.avg_degree, max_hops=args.max_hops,
                n_queries=args.n_queries, rows=rows,
            ))
            md_path.write_text(
                f"{md}\n\nMeasured on {info['machine']} · {info['platform']}\n"
                f"Python {info['python']} · CookiX {info['cookix']}\n"
            )

    print(f"\ndone: {len(rows)}/{len(sizes)} rungs · peak RSS {max_rss_mb():.0f} MiB")
    print(f"  {md_path}\n  {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
