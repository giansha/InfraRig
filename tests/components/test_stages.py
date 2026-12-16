"""Connect both stages through the public API, including the credit return path."""

import pytest

import infrarig as g
from infrarig.components.device.stages import compute, staging


def pipeline(*jobs, slots=1, engines=1, visibility=0, observe=()):
    sim = g.Simulation(pools={"slots": slots, "engines": engines}, flows={"link": 4}, trace=True)

    def source(state, event, view):
        if event.port == "input":
            return state, tuple(g.Emit("dispatch", job) for job in jobs)
        assert event.port == "credit"
        return (*state, (event.payload, view.now)), ()

    def probe(state, event, view):
        objects = tuple(view.object(ref) for ref in event.payload)
        return (*state, (objects, view.pool("slots").free, view.pool("engines").free)), ()

    sim.component("source", source, initial=())
    sim.component(
        "prep",
        staging(slots="slots", link="link", consumer="gpu", visibility_ns=visibility),
        pools=("slots",),
        flows=("link",),
    )
    sim.component("gpu", compute(engines="engines"), pools=("slots", "engines"))
    sim.component("probe", probe, initial=(), pools=("slots", "engines"))
    sim.connect("source", "dispatch", "prep")
    sim.connect("prep", "handoff", "gpu")
    sim.connect("gpu", "consumed", "prep")
    sim.connect("prep", "credit", "source")
    sim.send(0, "source", None)
    for at, refs in observe:
        sim.send(at, "probe", refs)
    return sim


def run(sim):
    out = sim.run()
    assert out.reason == "Completed"
    assert not out.states["prep"] and not out.states["gpu"]
    pools, objects, leases, waiting = out.capacity
    assert not objects and not leases and not waiting
    assert all(pool.free == pool.capacity for _, pool, _ in pools)
    assert not out.visible
    return out


def test_handoff_precedes_visibility_and_slot_survives_until_credit():
    ref = g.ObjectRef("slots", 0, 1)
    sim = pipeline(("A", 2, 8, 5), visibility=3, observe=((5, (ref,)), (8, (ref,))))
    out = run(sim)
    assert out.states["source"] == (("A", 12),)
    assert out.states["probe"] == (
        ((g.ObjectState("prep", False, 0, False),), 0, 1),
        ((g.ObjectState("prep", False, 1, False),), 0, 0),
    )
    assert [(s.activity_id, s.start, s.end) for s in out.spans] == [
        ("prep:A:prepare", 0, 2),
        ("prep:A:transfer", 2, 4),
        ("gpu:A:compute", 7, 12),
    ]
    assert [
        (t, e)
        for t, _, actor, e in out.deliveries
        if actor == "gpu" and isinstance(e, (g.Message, g.DataReady))
    ] == [
        (2, g.Message("handoff", ("A", ref, 1, 5), "prep")),
        (7, g.DataReady(ref, 1)),
    ]
    spans = [r for r in sim.trace if r.label == "Span"]
    assert len(spans) == 3 and all(r.correlation_ids == ("A",) for r in spans)
    (visible,) = (r for r in sim.trace if r.label == "Visibility")
    assert visible.cause_ids == (spans[1].event_id,)
    intents = {r.subject: r for r in sim.trace if r.label == "Intent"}
    assert intents["prep:A:transfer"].cause_ids == (spans[0].event_id,)
    assert intents["gpu:A:compute"].cause_ids == (visible.event_id,)


def test_shared_transfer_atomic_engine_and_slot_reuse():
    ref = g.ObjectRef("slots", 0, 1)
    other = g.ObjectRef("slots", 1, 1)
    reused = g.ObjectRef("slots", 0, 2)
    out = run(
        pipeline(
            ("A", 2, 8, 5),
            ("B", 2, 8, 5),
            ("C", 1, 4, 2),
            slots=2,
            observe=((8, (ref, other)), (14, (other, reused))),
        )
    )
    assert out.states["source"] == (("A", 11), ("B", 16), ("C", 18))
    assert {s.activity_id: (s.start, s.end) for s in out.spans} == {
        "prep:A:prepare": (0, 2),
        "prep:B:prepare": (0, 2),
        "prep:A:transfer": (2, 6),
        "prep:B:transfer": (2, 6),
        "gpu:A:compute": (6, 11),
        "gpu:B:compute": (11, 16),
        "prep:C:prepare": (11, 12),
        "prep:C:transfer": (12, 13),
        "gpu:C:compute": (16, 18),
    }
    for (running, waiting), free_slots, free_engines in out.states["probe"]:
        # The job waiting on the engine must not pin a partial read lease.
        assert (running.reader_count, waiting.reader_count) == (1, 0)
        assert free_slots == free_engines == 0


def test_all_zero_work_reuses_the_slot_without_advancing_time():
    out = run(pipeline(("A", 0, 0, 0), ("B", 0, 0, 0)))
    assert out.now == 0 and len(out.spans) == 6
    assert out.states["source"] == (("A", 0), ("B", 0))


@pytest.mark.parametrize("sizes", [{"slots": 0}, {"engines": 0}])
def test_impossible_reservation_fails_explicitly(sizes):
    with pytest.raises(RuntimeError, match="Denied"):
        pipeline(("A", 0, 4, 1), **sizes).run()


def test_retiring_an_unpublished_slot_aborts_the_waiter():
    sim = pipeline(("A", 0, 8, 1))
    sim.control(1, "prep", g.Retire(g.ObjectRef("slots", 0, 1)))
    with pytest.raises(RuntimeError, match="Invalidated"):
        sim.run()


def test_drained_preparation_must_not_start_a_transfer():
    sim = pipeline(("A", 2, 8, 1))
    sim.control(1, "prep", g.Stop("prep:A:prepare"))
    with pytest.raises(RuntimeError, match="DRAINED"):
        sim.run()


@pytest.mark.parametrize("job", [("A:B", 1, 1, 1), ("A", -1, 1, 1), ("A", 1, 1.0, 1), ("A", 1, 1)])
def test_invalid_dispatch_payload_is_rejected(job):
    with pytest.raises(ValueError):
        pipeline(job).run()


def test_malformed_handoff_rejected_before_waiting():
    sim = pipeline()
    sim.send(0, "gpu", ("A", "not-a-ref", 1, 1), port="handoff")
    with pytest.raises(ValueError):
        sim.run()
