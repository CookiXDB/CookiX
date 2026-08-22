"""Leader election by expiring lease, for a single-writer store on shared storage.

The durable backend is single-writer: two processes writing one WAL would
interleave records and corrupt it. When the writer can move between processes or
nodes — failover — something has to decide which one is allowed to write, using
only the shared filesystem both can see.

The mechanism is an expiring lease:

* **Acquisition is atomic.** ``open(..., O_CREAT | O_EXCL)`` either creates the
  lease file or fails, and on POSIX that decision is made by one syscall, so two
  contenders cannot both believe they won.
* **A dead holder does not block forever.** The lease carries an expiry. A
  contender may take over only after it passes, which is what makes this failover
  rather than a lock.
* **Takeover bumps a fencing epoch.** This is the part that matters. A leader
  that stalls — a long GC pause, a paused VM, a network partition — can wake up
  still believing it holds the lease, after someone else has taken it. Time alone
  cannot prevent that: the old leader's clock and the new leader's clock are not
  the same clock. So every takeover increments an epoch, and a writer must present
  its epoch to be allowed to write. The stale leader presents an old epoch and is
  refused. Without fencing this class would be split-brain with extra steps.

What this is not: consensus. There is no quorum, no log agreement, and it trusts
the filesystem for atomic create and the holders for roughly-sane clocks. It is
the standard lease pattern, appropriate for one writer plus warm standbys on a
shared mount — not a substitute for Raft across a partitioned network.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path


class LeaseLost(RuntimeError):
    """The caller's epoch is stale: someone else holds the lease now."""


@dataclass(frozen=True)
class LeaseState:
    """What the lease file says."""

    holder: str
    epoch: int
    expires_at: float

    @property
    def expired(self) -> bool:
        return time.time() >= self.expires_at


class Lease:
    """An expiring, fenced lease over one path.

    ``holder`` should identify the process durably enough to be recognisable in
    an operator's logs — a Slurm job id, or ``host:pid``.
    """

    def __init__(self, path: str | Path, holder: str, ttl: float = 15.0) -> None:
        self.path = Path(path)
        self.holder = holder
        self.ttl = ttl
        self._epoch: int | None = None

    # ------------------------------------------------------------------ #
    @property
    def epoch(self) -> int | None:
        """The epoch this instance holds, or None if it holds nothing."""
        return self._epoch

    def read(self) -> LeaseState | None:
        """Current lease state, or None if unheld. Never raises on a torn file."""
        try:
            raw = self.path.read_text()
        except FileNotFoundError:
            return None
        try:
            blob = json.loads(raw)
            return LeaseState(holder=blob["holder"], epoch=int(blob["epoch"]),
                              expires_at=float(blob["expires_at"]))
        except (ValueError, KeyError, TypeError):
            # A half-written lease is treated as absent: the writer that was
            # mid-update either finishes and rewrites it, or died and the lease
            # should be takeable.
            return None

    def _write(self, epoch: int) -> None:
        """Publish the lease atomically, so a reader never sees a partial file."""
        tmp = self.path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps({
            "holder": self.holder, "epoch": epoch,
            "expires_at": time.time() + self.ttl,
        }))
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ #
    def acquire(self) -> bool:
        """Take the lease if it is free or expired. True if we now hold it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Fast path: nobody has ever held it. O_CREAT|O_EXCL makes this a race
        # exactly one contender can win.
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
            self._epoch = 1
            self._write(1)
            return True

        state = self.read()
        if state is None:
            # Torn or empty file: rewrite it as ours, starting a fresh epoch. The
            # epoch cannot be trusted from an unreadable file, so bump past any
            # we have seen to keep fencing monotonic for this instance.
            self._epoch = (self._epoch or 0) + 1
            self._write(self._epoch)
            return True
        if state.holder == self.holder:
            return self.renew()
        if not state.expired:
            return False

        # Expired: take over, bumping the epoch so the previous holder is fenced.
        self._epoch = state.epoch + 1
        self._write(self._epoch)
        return True

    def renew(self) -> bool:
        """Extend our lease. False if we have been fenced out."""
        if self._epoch is None:
            return False
        state = self.read()
        if state is not None and (state.holder != self.holder
                                  or state.epoch > self._epoch):
            self._epoch = None
            return False
        self._write(self._epoch)
        return True

    def check(self) -> None:
        """Raise :class:`LeaseLost` unless we still hold the lease.

        Call this before a write. It is the fence: a stalled leader that wakes up
        finds a higher epoch on disk and is refused, instead of appending to a log
        another process now owns.
        """
        if self._epoch is None:
            raise LeaseLost(f"{self.holder} holds no lease on {self.path}")
        state = self.read()
        if state is None:
            raise LeaseLost(f"lease file {self.path} vanished")
        if state.holder != self.holder or state.epoch > self._epoch:
            self._epoch = None
            raise LeaseLost(
                f"{self.holder} was fenced: lease now held by {state.holder} "
                f"at epoch {state.epoch} (we had {self._epoch})"
            )

    def release(self) -> None:
        """Give up the lease so a standby can take over immediately."""
        if self._epoch is None:
            return
        state = self.read()
        if state is not None and state.holder == self.holder:
            self.path.unlink(missing_ok=True)
        self._epoch = None

    def __enter__(self) -> Lease:
        if not self.acquire():
            state = self.read()
            held_by = state.holder if state else "unknown"
            raise LeaseLost(f"lease on {self.path} is held by {held_by}")
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
