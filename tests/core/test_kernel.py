"""Failure paths and boundary cases outside the nine worked examples."""

from fractions import Fraction

import pytest

import infrarig as g


def test_zero_work_started_is_opt_in_and_before_terminal():
    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (
                g.Start("a", g.Fixed(0), notify_started=True),
                g.Start("b", g.Flow(0, (("net", 1),))),
            )
        return (*s, (v.mu, e)), ()

    sim = g.Simulation(flows={"net": 1})
    sim.component("c", react, initial=(), flows=("net",))
    sim.send(0, "c", "init")
    assert sim.run().states["c"] == (
        (1, g.Started("a")),
        (1, g.Finished("a")),
        (1, g.Finished("b")),
    )


def test_dependency_is_checked_at_start_and_released_lease_cannot_launch():
    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire(("a", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return s, (
                g.Start("x", g.Fixed(2), e.leases),
                g.Release(e.leases[0]),
                g.Start("y", g.Fixed(3), dependencies=("x",)),
            )
        return (*s, e), ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("c", react, initial=(), pools=("p",))
    sim.send(0, "c", "init")
    out = sim.run()
    assert out.now == 0 and not out.spans
    assert [e.activity_id for e in out.states["c"] if isinstance(e, g.StartRejected)] == ["x", "y"]


def test_aborted_flow_and_fixed_timer_do_not_extend_run():
    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (
                g.Start("a", g.Fixed(8), interruptible=True),
                g.Start("b", g.Flow(10, (("net", 1),)), interruptible=True),
            )
        return (*s, e), ()

    sim = g.Simulation(flows={"net": 1})
    sim.component("c", react, initial=(), flows=("net",))
    sim.send(0, "c", "init")
    for name in "ab":
        sim.control(3, "c", g.Stop(name))
    out = sim.run()
    assert out.states["c"] == (g.Stopped("a"), g.Stopped("b"))
    assert out.now == 3


def test_link_restart_fractional_ns_and_stall():
    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Start("a", g.Flow(1, (("net", 1),))),)
        return v.now, ()

    for wake in [False, True]:
        sim = g.Simulation(flows={"net": 0})
        sim.component("c", react, flows=("net",), controls=("net",))
        sim.send(0, "c", "go")
        if wake:
            sim.control(3, "c", g.SetCapacity("net", 3))
        out = sim.run()
        if wake:
            assert out.now == out.states["c"] == Fraction(10, 3)
        else:
            assert out.reason == "Stalled" and out.waiting and out.now == 0


def test_zero_delay_fanout_loop_has_a_diagnostic():
    def loop(s, e, v):
        return s + 1, (g.Emit("out", e.payload),)

    sim = g.Simulation(max_microsteps=4)
    sim.component("echo", loop, initial=0)
    sim.component("listener", lambda s, e, v: (s + 1, ()), initial=0)
    sim.connect("echo", "out", "echo", "listener")
    sim.send(2, "echo", "tick")
    out = sim.run()
    assert out.reason == "ZeroTimeLoop" and out.now == 2 and out.waiting
    assert out.states == {"echo": 4, "listener": 3}


def test_publication_invalidated_and_await_already_ready():
    ref = g.ObjectRef("p", 0, 1)

    def react(s, e, v):
        if isinstance(e, g.Message) and e.payload == "go":
            return s, (g.Acquire(("job", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return s, (g.Publish(ref, 1, ("a",)),)
        if isinstance(e, g.Message) and e.payload == "write2":
            return s, (g.Publish(ref, 2, ("a",), delay=9),)
        if isinstance(e, g.Message):
            return s, (g.Await(ref, 1), g.Await(ref, 2))
        return (*s, (v.now, v.mu, e)), ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("a", react, initial=(), pools=("p",))
    sim.send(0, "a", "go")
    sim.send(1, "a", "await")
    sim.send(2, "a", "write2")
    sim.control(3, "a", g.Retire(ref))
    out = sim.run()
    assert out.states["a"] == ((1, 1, g.DataReady(ref, 1)), (3, 0, g.Invalidated(ref, 2)))
    assert out.now == 3


def test_undeclared_access_and_wrong_time_types_are_rejected():
    sim = g.Simulation(pools={"p": 1})
    sim.component("a", lambda s, e, v: (s, (g.Acquire(("x", 1), (g.Allocate("p"),)),)))
    for bad in (0.5, -1, True):
        with pytest.raises(ValueError):
            sim.send(bad, "a", "go")
    with pytest.raises(ValueError):
        sim.observe(g.Snapshot("n", 0, "q", 1, 3, 1, "bad"))
    sim.send(0, "a", "go")
    with pytest.raises(ValueError):
        sim.run()


def test_overwrite_invalidates_other_audience_before_new_visibility():
    # A delayed notification for v1 cannot resurrect data overwritten by v2.
    ref = g.ObjectRef("p", 0, 1)

    def write(s, e, v):
        if isinstance(e, g.Message) and e.payload == "go":
            return s, (g.Acquire(("a", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return e.leases, (
                g.Start("w1", g.Fixed(1), e.leases),
                g.Publish(ref, 1, ("old",), ("w1",), 9),
                g.Publish(ref, 1, ("fast",), ("w1",)),
            )
        if isinstance(e, g.Message):
            return s, (g.Start("w2", g.Fixed(1), s), g.Publish(ref, 2, ("new",), ("w2",), 2))
        return s, ()

    def read(s, e, v):
        if isinstance(e, g.Message):
            if v.actor == "fast":
                return (*s, v.query(ref, 1)), ()
            return s, (g.Await(ref, e.payload),)
        return (*s, (v.now, e)), ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("writer", write, pools=("p",))
    for actor in ("fast", "old", "new"):
        sim.component(actor, read, pools=("p",), initial=())
    sim.send(0, "writer", "go")
    sim.send(1, "old", 1)
    sim.send(1, "fast", 1)
    sim.send(2, "writer", "overwrite")
    sim.send(2, "new", 2)
    sim.send(3, "fast", 1)
    result = sim.run()
    # Commit at t=2 destroys v1 even before w2 completes at t=3.
    assert result.states["old"] == ((2, g.Invalidated(ref, 1)),)
    assert result.states["fast"] == ("Ready", "Unknown")
    assert result.states["new"] == ((5, g.DataReady(ref, 2)),)
    assert result.visible == (("new", ref, 2),)
    assert result.now == 5


@pytest.mark.parametrize("stop_at, outcome", [(1, "DRAINED"), (3, "DRAINED"), (4, "COMPLETED")])
def test_stop_can_cancel_a_publication_without_retiring_its_slot(stop_at, outcome):
    ref = g.ObjectRef("p", 0, 1)

    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire(("a", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return s, (
                g.Start("dma", g.Fixed(3), e.leases),
                g.Publish(ref, 1, ("a",), ("dma",), 1),
                g.Await(ref, 1),
            )
        return (*s, (v.now, e)), ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("a", react, initial=(), pools=("p",))
    sim.send(0, "a", "go")
    sim.control(stop_at, "a", g.Stop("dma"))
    out = sim.run()
    assert not out.visible and out.now == max(3, stop_at)
    assert (3, g.Finished("dma", outcome)) in out.states["a"]
    assert (stop_at, g.Invalidated(ref, 1)) in out.states["a"]


def test_publish_and_release_at_finish_is_safe_for_successor():
    ref = g.ObjectRef("p", 0, 1)

    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire(("a", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return e.leases[0], (g.Start("fill", g.Fixed(2), e.leases),)
        if isinstance(e, g.Finished):
            return s, (g.Release(s), g.Publish(ref, 1, ("a",), ("fill",)), g.Await(ref, 1))
        return (v.object(ref).latest_version, v.object(ref).has_writer, v.now), ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("a", react, pools=("p",))
    sim.send(0, "a", "go")
    assert sim.run().states["a"] == (1, False, 2)


def test_publication_cannot_omit_inflight_writer():
    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire(("a", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return s, (g.Start("dma", g.Fixed(5), e.leases), g.Publish(e.allocations[0], 1, ("a",)))
        return s, ()

    sim = g.Simulation(pools={"p": 1})
    sim.component("a", react, pools=("p",))
    sim.send(0, "a", "go")
    with pytest.raises(ValueError, match="writer"):
        sim.run()


def test_stalled_opposite_claims_show_the_wait_cycle():
    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire((v.actor, 1), (g.Allocate(v.actor),)),)
        if isinstance(e, g.Granted):
            other = "B" if v.actor == "A" else "A"
            return s, (g.Acquire((v.actor, 2), (g.Allocate(other),)),)
        return s, ()

    sim = g.Simulation(pools={"A": 1, "B": 1})
    for name in "AB":
        sim.component(name, react, pools=("A", "B"))
        sim.send(0, name, "go")
    out = sim.run()
    assert out.reason == "Stalled" and out.now == 0
    assert out.wait_cycle == ("A", "B", "A")


@pytest.mark.parametrize("name", ["remote", "missing"])
def test_guessing_an_activity_id_cannot_observe_another_actor(name):
    def react(s, e, v):
        if not isinstance(e, g.Message):
            return e, ()
        if v.actor == "writer":
            return s, (g.Start("remote", g.Fixed(1)),)
        return s, (g.Start("observer", g.Fixed(1), dependencies=(name,)),)

    sim = g.Simulation()
    sim.component("writer", react)
    sim.component("listener", react)
    sim.send(0, "writer", "go")
    sim.send(2, "listener", "go")
    assert sim.run().states["listener"] == g.StartRejected("observer", "DEPENDENCY")


def test_late_duplicate_physical_completion_cannot_end_the_next_generation():
    class DuplicateCompletion(g.HeapScheduler):
        def push(self, key, event):
            super().push(key, event)
            # Inject a delayed copy of the first physical-completion packet.
            t, rank, seq = key
            if t == 1 and rank == 0:
                super().push((3, 0, seq), event)

    def react(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire((v.actor, 0), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            return e, (g.Start(v.actor, g.Fixed(1 if v.actor == "A" else 5), e.leases),)
        assert isinstance(e, g.Finished)
        return (s.allocations[0].generation, v.now), (
            g.Release(s.leases[0]),
            g.Retire(s.allocations[0]),
        )

    sim = g.Simulation(
        pools={"p": 1}, scheduler=DuplicateCompletion, first_generation=8, first_slot=7
    )
    for actor in "AB":
        sim.component(actor, react, pools=("p",))
        sim.send(0, actor, "go")
    result = sim.run()
    assert result.states == {"A": (8, 1), "B": (9, 6)}
    assert len(result.spans) == 2


def test_real_ref_crosses_port_before_await_and_borrow():
    def writer(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire(("write", 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted):
            ref = e.allocations[0]
            return e, (
                g.Start("fill", g.Fixed(2), e.leases),
                g.Emit("out", (ref, 1)),
                g.Publish(ref, 1, ("reader",), ("fill",)),
            )
        return s, (g.Release(s.leases[0]),)

    def reader(s, e, v):
        if isinstance(e, g.Message):
            return e.payload, (g.Await(*e.payload),)
        if isinstance(e, g.DataReady):
            return s, (g.Acquire(("read", 1), (g.Borrow(e.ref),)),)
        if isinstance(e, g.Granted):
            return e, (g.Start("consume", g.Fixed(1), e.leases, dependencies=(s,)),)
        assert isinstance(e, g.Finished)
        return v.now, (g.Release(s.leases[0]),)

    sim = g.Simulation(pools={"p": 1}, trace=True)
    sim.component("writer", writer, pools=("p",))
    sim.component("reader", reader, pools=("p",))
    sim.connect("writer", "out", "reader")
    sim.send(0, "writer", "go")
    result = sim.run()
    assert result.states["reader"] == 3
    (ready,) = [r for r in sim.trace if r.label == "Visibility"]
    (consume,) = [r for r in sim.trace if r.label == "Intent" and r.subject == "consume"]
    assert ready.event_id in consume.cause_ids


def test_two_zero_delay_launches_can_share_one_rate_solve():
    class CountingSolver(g.GlobalFractionRateSolver):
        def __init__(self):
            self.calls = []

        def solve(self, problem):
            self.calls.append(tuple(problem.flows))
            return super().solve(problem)

    def run(defer):
        def react(s, e, v):
            if isinstance(e, g.Message):
                return s, (g.Start("a", shared), g.Acquire(("gate", 1), (g.Allocate("p"),)))
            if isinstance(e, g.Granted):
                return s, (g.Start("b", shared, e.leases),)
            return s, ()

        shared = g.Flow(5, (("net", 1),))
        solver = CountingSolver()
        sim = g.Simulation(flows={"net": 1}, pools={"p": 1}, solver=solver, defer_solve=defer)
        sim.component("job", react, pools=("p",), flows=("net",))
        sim.send(0, "job", "go")
        return sim.run(), solver.calls

    eager, eager_calls = run(False)
    deferred, deferred_calls = run(True)
    assert eager == deferred and deferred.now == 10
    assert eager_calls == [("a",), ("a", "b")]
    assert deferred_calls == [("a", "b")]
