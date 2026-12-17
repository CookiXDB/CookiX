#!/usr/bin/env python3
"""Convert a HuggingFace dataset parquet file to the JSON the loaders read.

The original HotpotQA host (``curtis.ml.cmu.edu``) has been unreachable on both
ports from multiple networks, so the reachable copy is the HuggingFace
redistribution — which is parquet. The loaders stay JSON-only on purpose: parquet
would mean a hard pyarrow dependency for a library that otherwise needs numpy and
networkx. So the conversion lives here, in ops, where pyarrow is a tool rather
than a dependency.

Column-oriented fields (``supporting_facts``, ``context``) are written through
unchanged — ``load_hotpotqa`` accepts both that shape and the original's.

    python parquet_to_json.py --in validation.parquet --out dev.json --limit 2000
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print('this converter needs pyarrow: pip install pyarrow', file=sys.stderr)
        return 2

    table = pq.read_table(args.src)
    rows = table.to_pylist()
    if args.limit:
        rows = rows[: args.limit]

    with open(args.dst, "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print(f"wrote {len(rows):,} rows to {args.dst}")
    if rows:
        keys = sorted(rows[0].keys())
        print(f"  columns: {keys}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
