"""Ordering contract shared by the two event queues."""

from fractions import Fraction

import pytest


@pytest.fixture(params=("heap", "simpy"))
def queue(request):
    from infragym.core.schedulers import HeapScheduler, SimPyScheduler

    if request.param == "simpy":
        pytest.importorskip("simpy")
        return SimPyScheduler()
    return HeapScheduler()


def test_peek_is_nondestructive_and_later_push_can_take_precedence(queue):
    at = Fraction(1, 3)
    late = at, 6, 1
    first = at, 1, 9
    second = at, 2, 3
    third = at, 2, 4
    payload = object()
    assert queue.peek_key() is None
    queue.push(late, payload)
    assert queue.peek_key() == late
    queue.push(third, "third")
    queue.push(first, "first")
    assert queue.pop() == (first, "first")
    assert queue.peek_key() == third
    queue.push(second, "second")
    assert queue.peek_key() == second
    assert queue.peek_key() == second
    assert queue.pop() == (second, "second")
    assert queue.pop() == (third, "third")
    assert queue.pop() == (late, payload)
    assert queue.peek_key() is None
    with pytest.raises(IndexError):
        queue.pop()


def test_exact_times_outrank_phase_and_use_absolute_origin(queue):
    # Both later timestamps round to the same float.
    start = Fraction(5, 7), 0, 2
    earlier = Fraction(10**20), 10, 0
    later = Fraction(10**20) + Fraction(1, 3), 0, 1
    queue.push(later, "last")
    queue.push(start, "start")
    assert queue.pop() == (start, "start")
    queue.push(earlier, "middle")
    assert queue.peek_key() == earlier
    assert queue.pop() == (earlier, "middle")
    assert queue.pop() == (later, "last")


def test_past_timestamp_is_rejected_without_disturbing_pending_work(queue):
    queue.push((Fraction(3), 0, 1), "done")
    queue.push((Fraction(5), 0, 2), "future")
    queue.pop()
    with pytest.raises(ValueError):
        queue.push((Fraction(2), 8, 3), "past")
    assert queue.pop() == ((Fraction(5), 0, 2), "future")
