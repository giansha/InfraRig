"""One allocation can have many writes, but only one readable physical version."""

import pytest

import infrarig as g

REF = g.ObjectRef("p", 0, 1)


def overwrite(
    *,
    publish=True,
    abort=None,
    reject=False,
    interruptible=False,
    scheduler=g.HeapScheduler,
    trace=False,
):
    def writer(s, e, v):
        if isinstance(e, g.Message):
            if e.payload == "first":
                return s, (g.Acquire(("slot", 0), (g.Allocate("p"),)),)
            if e.payload == "borrow":
                return s, (g.Acquire(("slot", 1), (g.Borrow(REF, "WRITE"),)),)
            if e.payload == "overwrite":
                effects = [g.Start("w2", g.Fixed(5), s, interruptible=interruptible)]
                if reject:
                    effects.append(g.Release(s[0]))
                if publish:
                    effects.append(g.Publish(REF, 2, ("reader",), ("w2",), 2))
                return s, tuple(effects)
        if isinstance(e, g.Granted):
            if e.attempt[1] == 1:
                return e.leases, ()
            return e.leases, (
                g.Start("w1", g.Fixed(1), e.leases),
                g.Start("gate", g.Fixed(10)),
                g.Publish(REF, 1, ("reader",), ("w1",)),
                g.Publish(REF, 1, ("delayed",), ("w1",), 4),
                g.Publish(REF, 1, ("gated",), ("w1", "gate")),
            )
        if isinstance(e, (g.Finished, g.Stopped)) and e.activity_id != "gate":
            return s, (g.Release(s[0]),)
        return s, ()

    def reader(log, event, view):
        if isinstance(event, g.Message):
            if view.actor != "reader":
                return log, (g.Await(REF, 1),)
            obj = view.object(REF)
            return (
                *log,
                (
                    view.now,
                    view.query(REF, 1),
                    view.query(REF, 2),
                    obj.latest_version,
                    obj.has_writer,
                ),
            ), ()
        return (*log, (view.now, view.mu, event)), ()

    sim = g.Simulation(pools={"p": 1}, scheduler=scheduler, trace=trace)
    sim.component("writer", writer, pools=("p",))
    for name in ("reader", "delayed", "gated"):
        sim.component(name, reader, initial=(), pools=("p",))
    sim.send(0, "writer", "first")
    sim.send(2, "writer", "borrow")
    sim.send(3, "writer", "overwrite")
    for name in ("delayed", "gated"):
        sim.send(2, name, "subscribe")
    for at in (3, 4, 9, 10):
        sim.send(at, "reader", "query")
    if abort is not None:
        sim.control(abort, "writer", g.Stop("w2"))
    return sim.run()


@pytest.mark.parametrize(
    "stop, interruptible, outcome",
    [
        (5, False, "DRAINED"),
        (8, False, "DRAINED"),
        (5, True, "STOPPED"),
    ],
)
def test_cancel_does_not_resurrect_the_previous_contents(stop, interruptible, outcome):
    out = overwrite(abort=stop, interruptible=interruptible)
    assert out.states["reader"] == (
        (3, "Ready", "NotReady", 1, True),  # WRITE held, before Start commits
        (4, "Unknown", "NotReady", None, True),
        (9, "Unknown", "Unknown", None, False),
        (10, "Unknown", "Unknown", None, False),
    )
    assert [s.outcome for s in out.spans if s.activity_id == "w2"] == [outcome]
    assert not out.visible and out.reason == "Completed"


@pytest.mark.parametrize("publish", [True, False])
def test_start_invalidates_delayed_and_gated_results_even_without_new_publication(publish):
    out = overwrite(publish=publish)
    assert out.states["delayed"] == out.states["gated"] == ((3, 1, g.Invalidated(REF, 1)),)
    assert out.states["reader"][2] == (9, "Unknown", "NotReady", None, False)
    assert out.visible == ((("reader", REF, 2),) if publish else ())
    assert not out.waiting


def test_rejected_write_does_not_spoil_previous_contents():
    out = overwrite(reject=True)
    assert all(row[1] == "Ready" for row in out.states["reader"])
    assert out.states["delayed"] == ((5, 0, g.DataReady(REF, 1)),)
    assert out.states["gated"] == ((10, 0, g.DataReady(REF, 1)),)
    assert not any(span.activity_id == "w2" for span in out.spans)


def test_cancel_and_overwrite_across_backends():
    pytest.importorskip("simpy")
    for kwargs in ({"abort": 5}, {"publish": False}, {"reject": True}, {}):
        assert overwrite(**kwargs) == overwrite(**kwargs, scheduler=g.SimPyScheduler, trace=True)


@pytest.mark.parametrize("interruptible, grant_time", [(False, 6), (True, 3)])
def test_released_writer_protects_physical_access_but_read_can_never_consume_dirty_v1(
    interruptible, grant_time
):
    def writer(s, e, v):
        if isinstance(e, g.Granted):
            return e.leases, (g.Publish(REF, 1, ("reader",)),)
        if isinstance(e, g.Message):
            if e.payload == "new":
                return s, (g.Acquire(("make", 0), (g.Allocate("p"),)),)
            if e.payload == "write":
                return s, (g.Start("w", g.Fixed(5), s, interruptible=interruptible),)
            return s, (g.Release(s[0]),)
        return s, ()

    def reader(log, e, v):
        if isinstance(e, g.Message):
            return log, (g.Acquire(("read", 0), (g.Borrow(REF),)),)
        if isinstance(e, g.Granted):
            return (e.leases[0], v.now, v.query(REF, 1)), (
                g.Start("read", g.Fixed(1), e.leases, dependencies=((REF, 1),)),
            )
        return (*log[1:], e), (g.Release(log[0]),)

    sim = g.Simulation(pools={"p": 1})
    sim.component("writer", writer, pools=("p",))
    sim.component("reader", reader, pools=("p",))
    for t, action in enumerate(("new", "write", "release")):
        sim.send(t, "writer", action)
    sim.send(2, "reader", "try")
    sim.control(3, "writer", g.Stop("w"))
    out = sim.run()
    assert out.states["reader"] == (grant_time, "Unknown", g.StartRejected("read", "DEPENDENCY"))
    assert len(out.spans) == 1
    assert out.now == grant_time


def test_later_write_replaces_pending_only_version_without_counting_starts_as_versions():
    def react(s, e, v):
        if isinstance(e, g.Message) and e.payload == "start":
            return s, (g.Acquire(("slot", 0), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return e.leases, (
                g.Start("barrier", g.Fixed(7)),
                g.Publish(REF, 4, ("a",), ("barrier",)),
                g.Await(REF, 4),
            )
        if isinstance(e, g.Message) and e.payload == "rewrite":
            return s, (
                g.Start("win", g.Fixed(2), s),
                g.Start("lose", g.Fixed(3), s),
                g.Publish(REF, 5, ("a",), ("win",)),
            )
        return s, ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("a", react, pools=("p",))
    sim.send(0, "a", "start")
    sim.send(1, "a", "rewrite")
    out = sim.run()
    assert out.visible == (("a", REF, 5),)
    assert (1, 1, "a", g.Invalidated(REF, 4)) in out.deliveries
    assert (1, 1, "a", g.StartRejected("lose", "BUSY")) in out.deliveries
