"""A stream serializes execution while accepting work ahead of readiness."""

import pytest

import infragym as g
from infragym.components.execution.stream import StreamQueue


def test_pending_head_blocks_ready_successor_and_retains_start_metadata():
    head = g.Start("a", g.Fixed(7), (12,), ("x", "y"), correlation_ids=("request",))
    tail = g.Start("b", g.Fixed(1))
    empty = StreamQueue()
    queue = empty.submit(head).submit(tail)
    assert empty.idle
    assert not queue.idle
    assert queue.dispatch(frozenset({"x"})) == (queue, None)

    ready = frozenset({"x", "y"})
    running, start = queue.dispatch(ready)
    assert start == head
    assert running.dispatch(ready) == (running, None)
    running, start = running.complete("a").dispatch(ready)
    assert start == tail
    assert not running.idle
    drained = running.complete("b")
    assert drained.idle
    assert drained.dispatch(ready) == (drained, None)


def test_submission_during_execution_does_not_change_the_expected_completion():
    submitted = StreamQueue().submit(g.Start("a", g.Fixed(1)))
    with pytest.raises(ValueError):
        submitted.complete("a")
    running, _ = submitted.dispatch(frozenset())
    queue = running.submit(g.Start("b", g.Fixed(0)))
    with pytest.raises(ValueError):
        queue.complete("b")
    pending = queue.complete("a")
    with pytest.raises(ValueError):
        pending.complete("a")
    assert not pending.idle
    assert pending.dispatch(frozenset())[1] == g.Start("b", g.Fixed(0))


@pytest.mark.parametrize(
    "command",
    [
        g.Finished("a"),
        g.Start("a", g.Fixed(0), dependencies=("a",)),
        g.Start("a", g.Fixed(0), dependencies=((g.ObjectRef("p", 0, 1), 1),)),
    ],
)
def test_invalid_commands_cannot_silently_block_a_local_activity_queue(command):
    with pytest.raises(ValueError):
        StreamQueue().submit(command)


@pytest.mark.parametrize("backend", [g.HeapScheduler, g.SimPyScheduler])
def test_zero_work_fans_out_to_two_streams_with_overlapped_transfer_and_compute(backend):
    if backend is g.SimPyScheduler:
        pytest.importorskip("simpy")

    def react(state, event, view):
        copy, compute, ready = state
        if isinstance(event, g.Message):
            # Submit both streams before even the first copy has finished.
            copy = copy.submit(g.Start("copy0", g.Flow(0, (("link", 1),))))
            copy = copy.submit(g.Start("copy1", g.Flow(6, (("link", 1),)), dependencies=("copy0",)))
            compute = compute.submit(g.Start("compute0", g.Fixed(5), dependencies=("copy0",)))
            compute = compute.submit(g.Start("compute1", g.Fixed(1), dependencies=("copy1",)))
        else:
            assert isinstance(event, g.Finished) and event.outcome == "COMPLETED"
            if event.activity_id == copy.active:
                copy = copy.complete(event.activity_id)
            else:
                compute = compute.complete(event.activity_id)
            ready = ready.union((event.activity_id,))
        copy, transfer = copy.dispatch(ready)
        compute, kernel = compute.dispatch(ready)
        return (copy, compute, ready), tuple(x for x in (transfer, kernel) if x is not None)

    initial = (StreamQueue(), StreamQueue(), frozenset())
    sim = g.Simulation(flows={"link": 2}, scheduler=backend)
    sim.component("host", react, initial=initial, flows=("link",))
    sim.send(0, "host", "submit")
    result = sim.run()
    assert result.spans == (
        g.Span("copy0", 0, 0, "COMPLETED"),
        g.Span("copy1", 0, 3, "COMPLETED"),
        g.Span("compute0", 0, 5, "COMPLETED"),
        g.Span("compute1", 5, 6, "COMPLETED"),
    )
    copy, compute, ready = result.states["host"]
    assert copy.idle and compute.idle
    assert ready == {"copy0", "copy1", "compute0", "compute1"}
