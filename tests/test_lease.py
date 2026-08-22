"""Leader-election lease tests.

The interesting cases are not the happy path but the ones that decide whether
failover is safe: contention, takeover after expiry, and above all fencing — a
stalled leader waking up must be refused, not allowed to write into a log
someone else now owns.
"""

from __future__ import annotations

import json
import time

import pytest

from cookix.storage.lease import Lease, LeaseLost


def test_first_contender_wins_and_second_is_refused(tmp_path):
    p = tmp_path / "lease"
    a, b = Lease(p, "node-a", ttl=30), Lease(p, "node-b", ttl=30)
    assert a.acquire() is True
    assert a.epoch == 1
    assert b.acquire() is False, "two holders at once — the lease is not exclusive"
    assert b.epoch is None


def test_takeover_only_after_expiry_and_it_bumps_the_epoch(tmp_path):
    p = tmp_path / "lease"
    a = Lease(p, "node-a", ttl=0.3)
    assert a.acquire()
    b = Lease(p, "node-b", ttl=30)
    assert b.acquire() is False        # still live
    time.sleep(0.4)
    assert b.acquire() is True         # expired, so failover is allowed
    assert b.epoch == 2, "takeover must advance the epoch to fence the old holder"


def test_a_stalled_leader_is_fenced_out(tmp_path):
    """The case time alone cannot solve.

    `a` holds the lease and then stalls — a GC pause, a paused VM, a partition.
    `b` takes over. When `a` resumes it still believes it is the leader. It must
    be refused before it writes, or the WAL gets two writers.
    """
    p = tmp_path / "lease"
    a = Lease(p, "node-a", ttl=0.3)
    assert a.acquire()
    a.check()                          # fine while genuinely held

    time.sleep(0.4)                    # `a` is stalled; its lease lapses
    b = Lease(p, "node-b", ttl=30)
    assert b.acquire() is True

    with pytest.raises(LeaseLost, match="fenced"):
        a.check()                      # `a` wakes up and is refused
    assert a.epoch is None
    assert b.epoch == 2
    b.check()                          # the real holder is unaffected


def test_renew_extends_and_fails_once_fenced(tmp_path):
    p = tmp_path / "lease"
    a = Lease(p, "node-a", ttl=0.4)
    assert a.acquire()
    time.sleep(0.2)
    assert a.renew() is True           # still ours: extend
    a.check()

    time.sleep(0.5)
    b = Lease(p, "node-b", ttl=30)
    assert b.acquire()
    assert a.renew() is False, "a fenced holder must not be able to renew"


def test_release_lets_a_standby_take_over_immediately(tmp_path):
    p = tmp_path / "lease"
    a = Lease(p, "node-a", ttl=300)    # long TTL: without release, b waits ages
    assert a.acquire()
    b = Lease(p, "node-b", ttl=30)
    assert b.acquire() is False
    a.release()
    assert b.acquire() is True         # no need to wait out the TTL


def test_a_torn_lease_file_is_treated_as_free(tmp_path):
    """A half-written lease must not deadlock the cluster."""
    p = tmp_path / "lease"
    p.write_text('{"holder": "node-a", "epo')   # truncated mid-write
    b = Lease(p, "node-b", ttl=30)
    assert b.read() is None
    assert b.acquire() is True
    assert b.read() is not None and b.read().holder == "node-b"


def test_context_manager_acquires_and_releases(tmp_path):
    p = tmp_path / "lease"
    with Lease(p, "node-a", ttl=30) as held:
        assert held.epoch == 1
        assert Lease(p, "node-b", ttl=30).acquire() is False
    assert Lease(p, "node-b", ttl=30).acquire() is True


def test_context_manager_refuses_when_already_held(tmp_path):
    p = tmp_path / "lease"
    a = Lease(p, "node-a", ttl=300)
    assert a.acquire()
    with pytest.raises(LeaseLost, match="held by node-a"):
        with Lease(p, "node-b", ttl=30):
            pass


def test_lease_file_is_never_seen_partially_written(tmp_path):
    """Publication is an os.replace, so a reader sees old or new, never half."""
    p = tmp_path / "lease"
    a = Lease(p, "node-a", ttl=30)
    a.acquire()
    for _ in range(50):
        a.renew()
        blob = json.loads(p.read_text())   # must parse every time
        assert blob["holder"] == "node-a"
