#!/usr/bin/env python3
"""Induced-crash fault injection for the durable backend (Phase 13 gate).

The crash-recovery tests in `tests/test_durability.py` simulate a crash by
truncating or corrupting the WAL in-process. That proves the replay logic, but it
is not the same event as a process dying: a real crash can land anywhere,
including inside `fsync`, and leaves whatever the kernel had actually flushed.

So this kills a child with SIGKILL mid-write, repeatedly, and after each kill
reopens the store and checks the invariant that matters:

    every write the child *acknowledged* is present after recovery.

The child prints each id as soon as `insert` returns, so the parent knows exactly
what was acknowledged before the kill. Losing an unacknowledged write is correct
behaviour — the client never got a promise. Losing an acknowledged one is data
loss, and that is what this is looking for.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

CHILD = textwrap.dedent("""
    import sys
    import cookix
    path, n = sys.argv[1], int(sys.argv[2])
    db = cookix.connect(path, backend="durable")
    for i in range(n):
        db.insert({"_id": f"k{i}", "content": f"value {i}",
                   "edges": [("causes", f"k{max(0, i - 1)}")]})
        # Acknowledged: insert has returned and the WAL fsync with it.
        print(i, flush=True)
""")


def one_round(path: Path, writes: int, rng: random.Random) -> tuple[int, int, str]:
    """Kill a writer mid-run; return (acknowledged, recovered, verdict)."""
    if path.exists():
        shutil.rmtree(path)

    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(path), str(writes)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    # Let it get going, then kill at an arbitrary point mid-stream.
    target = rng.randint(max(1, writes // 10), max(2, writes // 2))
    acked = 0
    assert proc.stdout is not None
    for line in proc.stdout:
        try:
            acked = int(line.strip()) + 1
        except ValueError:
            continue
        if acked >= target:
            break
    proc.kill()          # SIGKILL: no cleanup, no flush, no atexit
    proc.wait()

    # Reopen and count what survived.
    import cookix
    db = cookix.connect(str(path), backend="durable")
    recovered = sum(1 for i in range(writes) if db.get(f"k{i}") is not None)
    lost = [i for i in range(acked) if db.get(f"k{i}") is None]
    verdict = "OK" if not lost else f"DATA LOSS: {len(lost)} acked writes missing"
    return acked, recovered, verdict


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", required=True)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--writes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base = Path(args.path)
    losses, rows = 0, []
    for r in range(1, args.rounds + 1):
        acked, recovered, verdict = one_round(base, args.writes, rng)
        rows.append({"round": r, "acked": acked, "recovered": recovered,
                     "verdict": verdict})
        if verdict != "OK":
            losses += 1
        print(f"round {r:>3}: killed after {acked:>4} acked writes · "
              f"{recovered:>4} recovered · {verdict}", flush=True)

    print()
    print(f"{args.rounds} induced SIGKILLs · {losses} with data loss")
    if losses == 0:
        print("VERDICT: every acknowledged write survived every crash")
    else:
        print("VERDICT: DATA LOSS DETECTED — see rounds above")
    Path(f"{base}-crash-report.json").write_text(json.dumps(rows, indent=2))
    return 1 if losses else 0


if __name__ == "__main__":
    raise SystemExit(main())
