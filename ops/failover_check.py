#!/usr/bin/env python3
"""Phase 17 gate: survive a writer's death with no data loss, and scale reads.

The lease and streaming tests in the suite are single-process. This is the
multi-process version, because the failure being claimed — a node loss — is a
process dying, and an in-process simulation cannot produce one.

Three things are checked:

1. **Exclusivity across processes.** Two writers start; only the lease holder
   writes. If both wrote to one WAL the log would interleave and recovery would be
   undefined, so this is the precondition for everything else.
2. **No data loss on failover.** The holder is SIGKILLed mid-write. A standby
   takes the lease after it expires and continues. Every write the dead primary
   *acknowledged* must still be readable afterwards.
3. **Read scaling.** N follower processes stream the primary's WAL concurrently
   via `catch_up()` and must converge on the same state — reads scaling out
   without touching the primary's write path.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import cookix

WRITER = textwrap.dedent("""
    import sys, time
    import cookix
    from cookix.storage.lease import Lease, LeaseLost
    path, holder, n, ack_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    lease = Lease(path + ".lease", holder, ttl=2.0)
    if not lease.acquire():
        print("NOT_LEADER", flush=True); sys.exit(0)
    print("LEADER", flush=True)
    db = cookix.connect(path, backend="durable")
    with open(ack_file, "a", buffering=1) as ack:
        for i in range(n):
            try:
                lease.check()          # the fence: refuse to write if superseded
            except LeaseLost as exc:
                print(f"FENCED {exc}", flush=True); break
            db.insert({"_id": f"{holder}-{i}", "content": f"v{i}"})
            ack.write(f"{holder}-{i}\\n")   # only after insert returned
            if i % 5 == 0:
                lease.renew()
            time.sleep(0.01)
    print("DONE", flush=True)
""")

# Followers stream until a quiescence marker appears, then do one final
# catch_up before reporting. Sampling mid-write would legitimately give different
# sizes — replication is asynchronous, so followers at different wall-clock
# moments *should* differ. The invariant worth asserting is that they converge
# once writing stops; asserting agreement during writes tests something the
# system never promised.
FOLLOWER = textwrap.dedent("""
    import os, sys, time
    from cookix.storage.durable import DurableBackend
    path, marker, timeout = sys.argv[1], sys.argv[2], float(sys.argv[3])
    f = DurableBackend(path, read_only=True)
    end = time.time() + timeout
    applied = 0
    while time.time() < end and not os.path.exists(marker):
        n = f.catch_up()
        if n > 0:
            applied += n
        time.sleep(0.05)
    time.sleep(0.2)              # let the last fsync land
    n = f.catch_up()             # final catch-up after quiescence
    if n > 0:
        applied += n
    print(f"{len(f)} {applied}", flush=True)
""")


def _spawn(code: str, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", code, *args],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--followers", type=int, default=4)
    ap.add_argument("--writes", type=int, default=200)
    args = ap.parse_args()

    root = Path(tempfile.mkdtemp())
    path = str(root / "db")
    ack = str(root / "acked.txt")
    Path(ack).touch()
    failures = 0

    # --- 1. exclusivity ---------------------------------------------------- #
    print("1. exclusivity across processes")
    a = _spawn(WRITER, path, "node-a", str(args.writes), ack)
    time.sleep(0.5)
    b = _spawn(WRITER, path, "node-b", str(args.writes), ack)
    b_first = (b.stdout.readline() or "").strip() if b.stdout else ""
    a_first = (a.stdout.readline() or "").strip() if a.stdout else ""
    print(f"   node-a: {a_first} · node-b: {b_first}")
    if not (a_first == "LEADER" and b_first == "NOT_LEADER"):
        print("   FAIL: two processes both believed they were leader")
        failures += 1
    else:
        print("   ok: exactly one leader")
    b.kill()
    b.wait()

    # --- 3. read scaling (started while the primary is still writing) ------ #
    print(f"3. read scaling: {args.followers} streaming followers")
    marker = str(root / "writes-finished")
    followers = [_spawn(FOLLOWER, path, marker, "30.0")
                 for _ in range(args.followers)]

    # --- 2. kill the primary mid-write, then fail over --------------------- #
    time.sleep(0.8)
    a.kill()
    a.wait()
    acked = [ln.strip() for ln in Path(ack).read_text().splitlines() if ln.strip()]
    print("2. failover with no data loss")
    print(f"   primary killed after {len(acked)} acknowledged writes")

    time.sleep(2.2)                    # let the 2s lease lapse
    c = _spawn(WRITER, path, "node-c", "20", ack)
    c_first = (c.stdout.readline() or "").strip() if c.stdout else ""
    print(f"   standby node-c: {c_first}")
    if c_first != "LEADER":
        print("   FAIL: no standby could take over after the primary died")
        failures += 1
    c.wait(timeout=30)
    Path(marker).touch()          # writes are done: followers may settle and report

    db = cookix.connect(path, backend="durable")
    missing = [k for k in acked if db.get(k) is None]
    if missing:
        print(f"   FAIL: {len(missing)} acknowledged writes lost across failover")
        failures += 1
    else:
        print(f"   ok: all {len(acked)} acknowledged writes survived")

    results = []
    for f in followers:
        out = (f.stdout.readline() or "").strip() if f.stdout else ""
        f.wait(timeout=10)
        if out:
            size, applied = out.split()
            results.append((int(size), int(applied)))
    print(f"   followers converged on sizes: {sorted({s for s, _ in results})}")
    if not results:
        print("   FAIL: no follower reported")
        failures += 1
    elif len({s for s, _ in results}) != 1:
        print(f"   FAIL: followers disagreed after quiescence: {results}")
        failures += 1
    elif results[0][0] != len(db):
        print(f"   FAIL: followers at {results[0][0]}, primary at {len(db)}")
        failures += 1
    else:
        total = sum(a for _, a in results)
        print(f"   ok: {len(results)} followers agreed, {total} records applied in total")

    print()
    print("VERDICT:", "PASS" if failures == 0 else f"{failures} FAILURE(S)")
    Path(root / "report.json").write_text(json.dumps(
        {"acked": len(acked), "followers": results, "failures": failures}, indent=2))
    shutil.rmtree(root, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
