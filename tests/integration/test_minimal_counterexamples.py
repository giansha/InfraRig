"""Hand-computed examples from ARCHITECTURE_V01 §7. All simulation times are ns."""

from fractions import Fraction as F

import pytest

import infragym as g

MS = MB = 1_000_000


@pytest.fixture(params=["heap", "simpy"])
def replay(request):
    """C9: compare all observable outputs, not just totals or trace hashes."""
    if request.param == "simpy":
        pytest.importorskip("simpy")

    def run(build, **kwargs):
        def once(scheduler, trace, local, defer_solve):
            sim = g.Simulation(
                scheduler=scheduler, trace=trace, local=local, defer_solve=defer_solve, **kwargs
            )
            build(sim)
            result = sim.run()
            assert bool(sim.trace) == trace
            assert result.reason == "Completed"
            return sim, result

        reference = once(g.HeapScheduler, False, False, False)[1]
        backend = g.HeapScheduler if request.param == "heap" else g.SimPyScheduler
        for trace in (False, True):
            sim, result = once(backend, trace, True, True)
            assert result == reference
        return sim, result

    return run


def receipts(result, cls):
    return [
        (t, mu, name, event) for t, mu, name, event in result.deliveries if isinstance(event, cls)
    ]


@pytest.mark.parametrize("cancel", [False, True])
def test_c1_same_slot_winner_is_independent_of_insertion(replay, cancel):
    def react(state, event, view):
        if isinstance(event, g.Message):
            assert view.pool("p").free == 1
            key = (view.actor, 1)
            claim = g.Acquire(key, (g.Allocate("p"),), on_busy="WAIT" if cancel else "REJECT")
            return "pending", ((claim, g.Cancel(key)) if cancel and view.actor == "A" else (claim,))
        assert state == "pending"
        if isinstance(event, g.Granted):
            assert view.pool("p").allocated == 1
            return "running", ()
        return "lost", ()

    def scenario(order):
        def build(sim):
            for actor in order:
                sim.component(actor, react, pools=("p",))
                sim.send(5 * MS, actor, "go")

        return replay(build, pools={"p": 1})[1]

    out = scenario("BA")
    assert out == scenario("AB")
    won = "B" if cancel else "A"
    assert out.states[won] == "running"
    assert [(mu, a) for _, mu, a, _ in receipts(out, g.Granted)] == [(2 if cancel else 1, won)]
    assert [a for _, _, a, _ in receipts(out, g.Cancelled if cancel else g.Denied)] == [
        "A" if cancel else "B"
    ]
    assert len(out.deliveries) == 4
    assert not out.spans


@pytest.mark.parametrize("mode, reserved", [("ATOMIC", 0), ("STEPWISE", 1)])
def test_c2_cancel_partial_before_grant(replay, mode, reserved):
    def holder(s, e, v):
        if isinstance(e, g.Message):
            return s, (g.Acquire(("hold", 1), (g.Allocate("Y"),)),)
        return e.allocations[0], ()

    def client(s, e, v):
        if isinstance(e, g.Message):
            return s, (
                g.Acquire(
                    ("job", 1), (g.Allocate("X"), g.Allocate("Y")), mode=mode, notify_queued=True
                ),
            )
        if isinstance(e, g.Queued):
            return (v.pool("X").reserved_pending,), (g.Cancel(e.attempt),)
        assert isinstance(e, g.Cancelled)
        return (*s, v.pool("X").free, v.object(g.ObjectRef("Y", 0, 1)).owner), ()

    def build(sim):
        sim.component("owner", holder, pools=("Y",))
        sim.component("job", client, pools=("X", "Y"))
        sim.send(0, "owner", "hold")
        sim.send(MS, "job", "try")

    _, result = replay(build, pools={"X": 1, "Y": 1})
    assert result.states["job"] == (reserved, 1, "owner")
    assert not result.spans


@pytest.mark.parametrize("stop_at", [2, 5])
def test_c3_stop_suppresses_publication_but_does_not_free_dma_early(replay, stop_at):
    ref = g.ObjectRef("p", 7, 1)

    def react(s, e, v):
        if isinstance(e, g.Message) and e.payload == "release":
            return s, (g.Release(s),)
        if isinstance(e, g.Message):
            return s, (g.Acquire((v.actor, 1), (g.Allocate("p"),)),)
        if isinstance(e, g.Granted) and v.actor == "A":
            return e.leases[0], (
                g.Start("dma", g.Fixed(5 * MS), e.leases),
                g.Publish(ref, 1, ("B",), ("dma",)),
            )
        return s, ()

    def build(sim):
        for name in "AB":
            sim.component(name, react, pools=("p",))
        sim.send(0, "A", "write")
        sim.send(2 * MS, "A", "release")
        sim.send(3 * MS, "B", "wait")
        sim.control(stop_at * MS, "A", g.Stop("dma"))
        sim.control(stop_at * MS, "A", g.Retire(ref))

    sim, out = replay(build, pools={"p": 1}, first_slot=7)
    assert [(t, a, e.allocations[0].generation) for t, _, a, e in receipts(out, g.Granted)] == [
        (0, "A", 1),
        (5 * MS, "B", 2),
    ]
    assert receipts(out, g.Finished) == [(5 * MS, 0, "A", g.Finished("dma", "DRAINED"))]
    assert not any(r.label == "Visibility" for r in sim.trace)
    assert out.now == 5 * MS


def test_c4_stale_notices_cannot_touch_reused_slot(replay):
    old, new = (g.ObjectRef("p", 7, gen) for gen in (8, 9))

    def writer(s, e, v):
        if isinstance(e, g.Granted):
            ref = e.allocations[0]
            return e.leases[0], (
                g.Start(v.actor, g.Fixed(MS), e.leases),
                g.Publish(ref, ref.generation, ("reader",), (v.actor,), 3 * MS),
            )
        if isinstance(e, g.Message):
            if e.payload == "release":
                return s, (g.Release(s), g.Retire(old))
            if e.payload == "duplicate":
                return s, (g.Release(s), g.Retire(old))
            return s, (g.Acquire((v.actor, 1), (g.Allocate("p"),)),)
        return s, ()

    def reader(s, e, v):
        if isinstance(e, g.Message) and e.payload == "wait":
            return s, (g.Await(new, 9),)
        if isinstance(e, g.Message):
            return (
                v.object(new).owner,
                v.pool("p").allocated,
                v.query(old, 8),
                v.query(new, 9),
            ), ()
        return s, ()

    def build(sim):
        for actor in "AB":
            sim.component(actor, writer, pools=("p",))
        sim.component("reader", reader, pools=("p",))
        sim.send(0, "A", "go")
        sim.send(2 * MS, "A", "release")
        sim.send(2 * MS, "B", "go")
        sim.send(3 * MS, "reader", "wait")
        sim.send(4 * MS, "A", "duplicate")
        sim.send(5 * MS, "reader", "check")

    sim, out = replay(build, pools={"p": 1}, first_slot=7, first_generation=8)
    assert out.states["reader"] == ("B", 1, "Unknown", "NotReady")
    assert receipts(out, g.DataReady) == [(6 * MS, 0, "reader", g.DataReady(new, 9))]
    assert [r.time_bounds for r in sim.trace if r.label == "Visibility"] == [(6 * MS, 6 * MS)]


def run_flows(replay, capacities, jobs, message=False):
    def react(s, e, v):
        if isinstance(e, g.Message) and e.payload != "marker":
            return s, (g.Start(e.payload, jobs[e.payload][1]),)
        return (*s, (v.now, e)), ()

    def build(sim):
        sim.component("client", react, initial=(), flows=tuple(capacities))
        for name, (at, _) in jobs.items():
            sim.send(at * MS, "client", name)
        if message:
            sim.send(12 * MS, "client", "marker")

    sim, out = replay(build, flows=capacities)
    return out, [(t / MS, e.activity_id) for t, _, _, e in receipts(out, g.Finished)], sim


def test_c5_work_is_settled_once_and_invalid_timers_do_not_advance_time(replay):
    shared = g.Flow(100 * MB, (("X", 1),))
    out, times, sim = run_flows(replay, {"X": 20}, {"A": (0, shared), "B": (2, shared)})
    assert times == [(8, "A"), (10, "B")]
    assert out.now == 10 * MS
    assert sim.progress[2 * MS]["A"] == (60 * MB, 10)


def test_c6_a_slow_receiver_returns_spare_capacity_to_other_flow(replay):
    jobs = {
        "A": (0, g.Flow(100 * MB, (("X", 1), ("Y", 1)))),
        "B": (0, g.Flow(100 * MB, (("X", 1),))),
    }
    _, times, sim = run_flows(replay, {"X": 20, "Y": 4}, jobs)
    assert times == [(F(25, 4), "B"), (25, "A")]
    assert sim.progress[0] == {"A": (100 * MB, 4), "B": (100 * MB, 16)}


def test_c6_split_old_b_timer_must_not_hide_a_or_reorder_message(replay):
    jobs = {
        "A": (0, g.Flow(100 * MB, (("X", 1),))),
        "B": (0, g.Flow(120 * MB, (("Y", 1),))),
        "C": (2, g.Flow(20 * MB, (("X", 1), ("Y", 1)))),
    }
    out, times, sim = run_flows(replay, {"X": 10, "Y": 10}, jobs, message=True)
    assert times == [(6, "C"), (12, "A"), (14, "B")]
    assert sim.progress[2 * MS] == {"A": (80 * MB, 5), "B": (100 * MB, 5), "C": (20 * MB, 5)}
    assert sim.progress[6 * MS] == {"A": (60 * MB, 10), "B": (80 * MB, 10)}
    assert [type(e) for t, e in out.states["client"] if t == 12 * MS] == [g.Finished, g.Message]


@pytest.mark.parametrize("work, coeff, weight, first_rate", [(10, 2, 1, 4), (20, 1, 2, 8)])
def test_c6_heterogeneous_work_rescaling_includes_weight(replay, work, coeff, weight, first_rate):
    _, times, sim = run_flows(
        replay,
        {"R": 12},
        {
            "A": (0, g.Flow(work * MB, (("R", coeff),), weight)),
            "B": (0, g.Flow(10 * MB, (("R", 1),))),
        },
    )
    assert sim.progress[0] == {"A": (work * MB, first_rate), "B": (10 * MB, 4)}
    assert times == [(F(5, 2), "A"), (F(5, 2), "B")]


def test_c7_only_delivered_newer_snapshots_are_visible(replay):
    def read(s, e, v):
        report = v.read("node", "queue")
        return (*s, report.value if report else None), ()

    def build(sim):
        sim.component("router", read, initial=(), sources=("node",))
        for epoch, version, sample, delivery, value in [
            (1, 1, 1, 6, "old"),
            (1, 2, 2, 4, "new"),
            (2, 0, 7, 7, "restart"),
            (1, 99, 3, 8, "late"),
        ]:
            sim.observe(
                g.Snapshot("node", epoch, "queue", version, sample * MS, delivery * MS, value)
            )
        for at in (3, 4, 6, 7, 8):
            sim.send(at * MS, "router", "sample")

    _, out = replay(build)
    assert out.states["router"] == (None, "new", "new", "restart", "restart")


def test_c8_api_and_device_overlap_and_only_waiters_get_notified(replay):
    dst = g.ObjectRef("dst", 0, 1)

    def producer(s, e, v):
        if isinstance(e, g.Message) and e.payload == "api":
            return s, (
                g.Start("api", g.Fixed(4 * MS), correlation_ids=("copy",)),
                g.Acquire(("alloc", 1), (g.Allocate("src"), g.Allocate("dst"))),
            )
        if isinstance(e, g.Granted):
            return e, ()
        if isinstance(e, g.Message):
            return s, (
                g.Start("device", g.Fixed(3 * MS), s.leases, correlation_ids=("copy",)),
                g.Publish(dst, 1, ("poll", "wait"), ("device",), 2 * MS),
            )
        if isinstance(e, g.Finished) and e.activity_id == "device":
            return s, (g.Release(s.leases[0]), g.Retire(s.allocations[0]), g.Release(s.leases[1]))
        return s, ()

    def consumer(s, e, v):
        if isinstance(e, g.DataReady):
            return (*s, v.query(dst, 1)), ()
        assert v.pool("src").free == 1
        return (v.query(dst, 1),), (g.Await(dst, 1),) if v.actor == "wait" else ()

    def build(sim):
        sim.component("prod", producer, pools=("src", "dst"))
        sim.send(0, "prod", "api")
        sim.send(2 * MS, "prod", "device")
        for actor in ("poll", "wait"):
            sim.component(actor, consumer, pools=("src", "dst"))
            sim.send(6 * MS, actor, "query")

    sim, out = replay(build, pools={"src": 1, "dst": 1})
    assert out.states["poll"] == ("NotReady",)
    assert out.states["wait"] == ("NotReady", "Ready")
    assert receipts(out, g.DataReady) == [(7 * MS, 0, "wait", g.DataReady(dst, 1))]
    spans = [r for r in sim.trace if r.label == "Span"]
    assert [r.time_bounds for r in spans] == [(0, 4 * MS), (2 * MS, 5 * MS)]
    assert all(r.correlation_ids == ("copy",) for r in spans)
    assert spans[0].event_id not in spans[1].cause_ids
    visible = [r for r in sim.trace if r.label == "Visibility"]
    assert [r.subject for r in visible] == [("poll", dst, 1), ("wait", dst, 1)]
    assert all(r.cause_ids == (spans[1].event_id,) for r in visible)


@pytest.mark.parametrize("seed", [0, 17, 866])
def test_c9_seeded_contention_cancellations_and_delayed_snapshots(replay, seed):
    from random import Random

    def build(sim):
        rng = Random(seed)
        jobs = {}

        def react(s, e, v):
            if isinstance(e, g.Message):
                key = (v.actor, 1)
                acquire = g.Acquire(key, (g.Allocate("ring"),))
                return s, (acquire, g.Cancel(key)) if e.payload else (acquire,)
            if isinstance(e, g.Granted):
                report = v.read("router", "pressure")
                link = "y" if report and report.value else "x"
                demands = ((link, 1), ("z", 1)) if jobs[v.actor] % 3 else ((link, 1),)
                work = g.Flow(jobs[v.actor], demands)
                return (e, link), (g.Start(v.actor, work, e.leases),)
            if isinstance(e, g.Finished):
                grant, link = s
                return (link, v.now), (g.Retire(grant.allocations[0]), g.Release(grant.leases[0]))
            assert isinstance(e, g.Cancelled)
            return "cancelled", ()

        for index in range(16):
            name = f"job-{index:02}"
            jobs[name] = rng.randrange(1, 81)
            sim.component(name, react, pools=("ring",), flows=("x", "y", "z"), sources=("router",))
            sim.send(rng.randrange(6), name, index % 4 == 0)
        for version in range(8):
            sim.observe(
                g.Snapshot(
                    "router",
                    1,
                    "pressure",
                    version,
                    version,
                    version + rng.randrange(5),
                    rng.randrange(2),
                )
            )

    _, result = replay(build, pools={"ring": 3}, flows={"x": 5, "y": 7, "z": 10})
    assert len(result.spans) == len(receipts(result, g.Granted)) == 12
    assert len(receipts(result, g.Cancelled)) == 4
    assert not result.waiting and not result.remaining
