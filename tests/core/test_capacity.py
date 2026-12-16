"""Unit tests for reservation, hand-off and in-flight access protection."""

import pytest

from infrarig.core.capacity import (
    Acquire,
    Allocate,
    Borrow,
    Cancel,
    Cancelled,
    Capacity,
    Denied,
    Granted,
    ObjectRef,
    PoolState,
    Queued,
    Release,
    Retire,
)


def grant(cap, actor, key, *claims):
    cap.acquire(actor, Acquire((key, 0), claims), (0, 0))
    [(holder, receipt)] = cap.arbitrate()
    assert holder == actor and isinstance(receipt, Granted)
    assert cap.deliver(holder, receipt) == receipt
    return receipt


def test_priority_then_age_then_actor_and_attempt_break_ties():
    cap = Capacity({"X": 5})
    for actor, request, priority, tag in (
        ("Z", "priority", -1, (5, 1)),
        ("Y", "age", 0, (5, 0)),
        ("B", "b", 0, (5, 1)),
        ("A", "z", 0, (5, 1)),
        ("A", "a", 0, (5, 1)),
    ):
        cap.acquire(actor, Acquire((request, 1), (Allocate("X"),), priority=priority), tag)
    pending = cap.arbitrate()
    assert [r.attempt[0] for _, r in pending] == ["priority", "age", "a", "z", "b"]
    assert cap.pool("X") == PoolState(5, 0, 5, 0)
    for actor, receipt in pending:
        assert isinstance(receipt, Granted)
        assert cap.object(receipt.allocations[0]) is None
        assert cap.begin(actor, receipt.leases, "premature") == "STALE"
        assert cap.deliver(actor, receipt) == receipt
        assert cap.deliver(actor, receipt) is None
        assert cap.object(receipt.allocations[0]).owner == actor
    assert cap.pool("X") == PoolState(5, 5, 0, 0)


@pytest.mark.parametrize("mode,reserved", [("ATOMIC", 0), ("STEPWISE", 2)])
def test_cancel_reverses_only_this_attempt(mode, reserved):
    cap = Capacity({"X": 3, "Y": 1})
    previous = grant(cap, "A", "original", Allocate("Y"))
    claims = (Allocate("X", 2), Allocate("Y"))
    request = Acquire(("new", 1), claims, mode=mode, notify_queued=True)
    cap.acquire("A", request, (1, 0))
    [(actor, notice)] = cap.arbitrate()
    assert isinstance(notice, Queued)
    assert notice.reserved == claims[: reserved // 2]
    assert cap.pool("X") == PoolState(3, 0, reserved, 3 - reserved)
    assert cap.arbitrate() == []
    cancelled = cap.cancel(actor, Cancel(request.attempt))
    assert cancelled == Cancelled(request.attempt)
    assert cap.deliver(actor, notice) is None
    assert cap.deliver(actor, cancelled) == cancelled
    assert cap.pool("X").free == 3
    assert cap.can_publish(actor, previous.allocations[0])
    assert not cap.waiting()


def test_failed_and_rolled_back_claims_do_not_leak_or_consume_generations():
    cap = Capacity({"X": 3, "Y": 1})
    grant(cap, "A", "initial", Allocate("Y"))
    cap.acquire("B", Acquire(("b", 1), (Allocate("X", 2), Allocate("X", 2))), (1, 0))
    cap.acquire(
        "B",
        Acquire(("b", 2), (Allocate("X"), Allocate("Y")), mode="STEPWISE", on_busy="REJECT"),
        (1, 0),
    )
    cap.acquire("B", Acquire(("b", 3), (Allocate("X", 3),)), (1, 0))
    [(_, impossible), (_, busy), (_, success)] = cap.arbitrate()
    assert impossible == Denied(("b", 1), "IMPOSSIBLE")
    assert busy == Denied(("b", 2), "BUSY")
    assert cap.cancel("B", Cancel(("b", 2))) is None
    assert cap.deliver("B", busy) == busy
    assert success.allocations == (ObjectRef("X", 0, 1),)
    assert cap.pool("X") == PoolState(3, 0, 3, 0)


def test_idempotency_and_cancellation_before_and_after_authorization():
    cap = Capacity({"X": 1})
    effect = Acquire(("same", 0), (Allocate("X"),))
    cap.acquire("A", effect, (0, 0))
    cap.acquire("A", effect, (0, 1))
    with pytest.raises(ValueError):
        cap.acquire("A", Acquire(("same", 0), (Allocate("X", 2),)), (0, 1))
    [(_, offer)] = cap.arbitrate()
    with pytest.raises(ValueError):
        cap.cancel("B", Cancel(effect.attempt))
    result = cap.cancel("A", Cancel(effect.attempt))
    assert cap.deliver("A", offer) is None
    assert cap.deliver("A", result) == Cancelled(effect.attempt)
    cap.acquire("A", effect, (1, 0))
    assert not cap.arbitrate()
    new = grant(cap, "A", "fresh", Allocate("X"))
    assert cap.cancel("A", Cancel(new.attempt)) is None
    assert cap.pool("X").allocated == 1


def test_writer_conflicts_and_release_hold_until_physical_completion():
    cap = Capacity({"X": 2}, first_slot=7, first_generation=8)
    writer = grant(cap, "A", "write", Allocate("X", 2))
    (ref,) = writer.allocations
    assert ref == ObjectRef("X", 7, 8)
    assert cap.can_publish("A", ref)
    assert not cap.can_publish("B", ref)
    assert cap.begin("A", writer.leases, "dma") is None
    assert cap.begin("A", writer.leases, "second") == "BUSY"
    with pytest.raises(ValueError):
        cap.retire("B", Retire(ref))
    with pytest.raises(ValueError):
        cap.release("B", Release(writer.leases[0]))
    cap.release("A", Release(writer.leases[0]))
    assert not cap.can_publish("A", ref)
    cap.retire("A", Retire(ref))
    assert cap.object(ref).retiring and cap.object(ref).has_writer
    assert cap.pool("X").free == 0
    cap.acquire("B", Acquire(("b", 0), (Allocate("X"),)), (1, 0))
    assert cap.arbitrate() == []
    assert cap.waiting()[0][2] == ("A",)
    cap.end("dma")
    assert cap.object(ref) is None
    [(_, replacement)] = cap.arbitrate()
    cap.deliver("B", replacement)
    assert replacement.allocations == (ObjectRef("X", 7, 9),)
    before = cap.digest()
    cap.end("dma")
    cap.retire("A", Retire(ref))
    cap.release("A", Release(writer.leases[0]))
    assert cap.digest() == before
    cap.acquire("C", Acquire(("c", 0), (Borrow(ref),)), (2, 0))
    assert cap.arbitrate() == [("C", Denied(("c", 0), "STALE"))]


def test_shared_reads_hold_until_all_uses_end_then_writer_wakes():
    cap = Capacity({"P": 1})
    owner = grant(cap, "owner", "create", Allocate("P"))
    (ref,) = owner.allocations
    cap.release("owner", Release(owner.leases[0]))
    first = grant(cap, "A", "read1", Borrow(ref))
    second = grant(cap, "B", "read2", Borrow(ref))
    assert cap.object(ref).reader_count == 2
    assert cap.pool("P").allocated == 1
    assert cap.begin("A", first.leases, "one") is None
    assert cap.begin("A", first.leases, "two") is None
    cap.acquire("C", Acquire(("c", 0), (Borrow(ref, "WRITE"),)), (1, 0))
    assert not cap.arbitrate()
    cap.release("A", Release(first.leases[0]))
    assert cap.begin("A", first.leases, "three") == "STALE"
    cap.release("B", Release(second.leases[0]))
    cap.end("one")
    assert not cap.arbitrate()
    cap.end("two")
    [(actor, receipt)] = cap.arbitrate()
    assert not cap.can_publish(actor, ref)
    cap.deliver(actor, receipt)
    assert cap.can_publish("C", ref)
    assert cap.object(ref).owner == "owner"


def test_retire_invalidates_queued_borrow_even_behind_another_missing_claim():
    cap = Capacity({"P": 1, "Q": 1})
    (ref,) = grant(cap, "A", "create", Allocate("P")).allocations
    grant(cap, "B", "occupy", Allocate("Q"))
    cap.acquire("C", Acquire(("c", 0), (Allocate("Q"), Borrow(ref))), (1, 0))
    assert not cap.arbitrate()
    cap.retire("A", Retire(ref))
    assert cap.arbitrate() == [("C", Denied(("c", 0), "STALE"))]


def test_retire_revokes_undelivered_borrow_and_returns_all_reservations():
    cap = Capacity({"P": 2})
    owner = grant(cap, "A", "create", Allocate("P"))
    (ref,) = owner.allocations
    cap.release("A", Release(owner.leases[0]))
    cap.acquire("B", Acquire(("b", 0), (Borrow(ref), Allocate("P"))), (1, 0))
    [(_, offer)] = cap.arbitrate()
    cap.retire("A", Retire(ref))
    assert cap.deliver("B", offer) == Denied(("b", 0), "STALE")
    assert cap.pool("P").free == 2


@pytest.mark.parametrize(
    "claims",
    [
        (),
        (Allocate("P", -1),),
        (Allocate("P", 1.0),),
        (Allocate("missing"),),
        (Borrow(ObjectRef("P", 1, 1), "X"),),
    ],
)
def test_malformed_claims_are_not_shortage(claims):
    with pytest.raises(ValueError):
        Capacity({"P": 1}).acquire("A", Acquire(("a", 0), claims), (0, 0))


def test_borrow_keeps_source_resident_for_joint_allocation():
    cap = Capacity({"P": 3})
    source = grant(cap, "A", "source", Allocate("P", 2))
    cap.release("A", Release(source.leases[0]))
    (ref,) = source.allocations
    cap.acquire("B", Acquire(("b", 0), (Borrow(ref), Allocate("P", 2))), (1, 0))
    assert cap.arbitrate() == [("B", Denied(("b", 0), "IMPOSSIBLE"))]
    valid = grant(cap, "C", "two reads", Borrow(ref), Borrow(ref), Allocate("P"))
    assert len(valid.leases) == 3
    assert cap.object(ref).reader_count == 2


def test_stale_stepwise_withdrawal_wakes_earlier_waiter_in_same_arbitration():
    cap = Capacity({"P": 1, "X": 1, "Y": 1})
    owner = grant(cap, "A", "source", Allocate("P"))
    (ref,) = owner.allocations
    cap.release("A", Release(owner.leases[0]))
    grant(cap, "B", "occupy", Allocate("Y"))
    claims = (Allocate("X"), Borrow(ref), Allocate("Y"))
    cap.acquire("C", Acquire(("c", 0), claims, mode="STEPWISE"), (1, 0))
    assert not cap.arbitrate()
    cap.acquire("D", Acquire(("d", 0), (Allocate("X"),), priority=-1), (2, 0))
    assert not cap.arbitrate()
    cap.retire("A", Retire(ref))
    [(_, success), (_, failure)] = cap.arbitrate()
    assert isinstance(success, Granted) and success.attempt == ("d", 0)
    assert failure == Denied(("c", 0), "STALE")
    assert not cap.waiting()
    assert cap.pool("P").free == 1


@pytest.mark.parametrize("forged", [True, 1.0])
def test_numeric_aliases_cannot_release_a_lease_or_retire_a_slot(forged):
    cap = Capacity({"P": 1})
    owner = grant(cap, "A", "job", Allocate("P"))
    (ref,) = owner.allocations
    with pytest.raises(ValueError):
        cap.release("A", Release(forged))
    with pytest.raises(ValueError):
        cap.retire("A", Retire(ObjectRef("P", 0, forged)))
    assert cap.can_publish("A", ref)
