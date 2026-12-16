"""Admission decisions through actual port delivery and completion feedback."""

from fractions import Fraction

import pytest

import infragym as g
from infragym.components.device.admission import admission, validate_job


def model(*, feedback=True, **settings):
    def worker(log, event, view):
        if isinstance(event, g.Message):
            assert event.port == "dispatch"
            job = event.payload
            work = g.Start(f"work:{job[0]}", g.Fixed(job[3]))
            return (*log, (view.now, job)), (work,) if feedback else ()
        assert isinstance(event, g.Finished)
        return log, (g.Emit("credit", event.activity_id.split(":")[1]),)

    sim = g.Simulation()
    sim.component("gate", admission(**settings))
    sim.component("worker", worker, initial=())
    sim.connect("gate", "dispatch", "worker")
    sim.connect("worker", "credit", "gate")
    return sim


def test_fifo_refills_only_the_returned_slots_and_preserves_payloads():
    sim = model(window=2)
    a, b, c, d = ("A", 8, 2, 5), ("B", 1, 4, 2), ("C", 1, 3, 2), ("D", 1, 8, 0)
    for job in (a, b, c, d):
        sim.send(0, "gate", job, "arrive")
    result = sim.run()
    assert result.reason == "Completed"
    assert result.states["worker"] == ((0, a), (0, b), (2, c), (4, d))
    state = result.states["gate"]
    assert not state.pending and not state.active
    assert state.completed == (("B", 2), ("C", 4), ("D", 4), ("A", 5))


def test_shortest_sees_entire_simultaneous_batch_and_breaks_ties_by_arrival():
    sim = model(window=1, policy="shortest_compute")
    a, b, c = ("A", 1, 0, 8), ("Z", 7, 9, 1), ("B", 0, 0, 1)
    for job in (a, b, c):
        sim.send(0, "gate", job, "arrive")
    result = sim.run()
    assert result.states["worker"] == ((0, b), (1, c), (2, a))
    assert result.states["gate"].completed == (("Z", 1), ("B", 2), ("A", 10))


def test_arrival_and_credit_in_one_microstep_compete_with_pending_jobs():
    sim = model(window=1, policy="shortest_compute", feedback=False)
    a, b, c = ("A", 1, 0, 1), ("B", 0, 0, 9), ("C", 0, 0, 2)
    sim.send(0, "gate", a, "arrive")
    sim.send(0, "gate", b, "arrive")
    sim.send(Fraction(3, 2), "gate", "A", "credit")
    sim.send(Fraction(3, 2), "gate", c, "arrive")
    result = sim.run()
    assert result.states["worker"] == ((0, a), (Fraction(3, 2), c))
    state = result.states["gate"]
    assert state.active == ("C",)
    assert state.pending == (b,)
    assert state.completed == (("A", Fraction(3, 2)),)


def test_custom_policy_sees_only_the_remaining_immutable_candidates():
    def largest_transfer(jobs):
        assert isinstance(jobs, tuple)
        return max(range(len(jobs)), key=lambda i: jobs[i][2])

    sim = model(window=2, policy=largest_transfer)
    a, b, c = ("A", 4, 1, 3), ("B", 2, 8, 2), ("C", 1, 4, 1)
    for job in (a, b, c):
        sim.send(0, "gate", job, "arrive")
    assert sim.run().states["worker"] == ((0, b), (0, c), (1, a))


@pytest.mark.parametrize("index", [-1, 1, False, 0.5])
def test_custom_policy_must_return_valid_index(index):
    sim = model(window=1, policy=lambda jobs: index)
    sim.send(0, "gate", ("A", 0, 0, 0), "arrive")
    with pytest.raises(ValueError):
        sim.run()


@pytest.mark.parametrize(
    "settings",
    [
        {"window": 0},
        {"window": True},
        {"window": 1.5},
        {"window": 1, "policy": "unknown"},
        {"window": 1, "policy": None},
    ],
)
def test_invalid_settings_fail_at_assembly(settings):
    with pytest.raises(ValueError):
        admission(**settings)


@pytest.mark.parametrize(
    "job",
    [
        (),
        ("A", 0, 0),
        ("A", 0, 0, 0, 0),
        ["A", 0, 0, 0],
        ("", 0, 0, 0),
        ("a:b", 0, 0, 0),
        (1, 0, 0, 0),
        ("A", -1, 0, 0),
        ("A", 0, False, 0),
        ("A", 0, 0, 1.0),
    ],
)
def test_bad_job(job):
    with pytest.raises(ValueError):
        validate_job(job)


@pytest.mark.parametrize(
    "events",
    [
        [(0, "arrive", ("A", 0, -1, 0))],
        [(0, "unknown", "A")],
        [(0, "credit", "A")],
        [(1, "credit", "B")],
        [(1, "credit", "A"), (2, "credit", "A")],
        [(0, "arrive", ("B", 0, 0, 1))],
        [(1, "arrive", ("A", 0, 0, 1))],
        [(1, "credit", "A"), (2, "arrive", ("A", 0, 0, 1))],
    ],
)
def test_reject_duplicate_jobs_and_unearned_credits(events):
    sim = model(window=1, feedback=False)
    for name in ("A", "B"):
        sim.send(0, "gate", (name, 1, 2, 3), "arrive")
    for at, port, payload in events:
        sim.send(at, "gate", payload, port)
    with pytest.raises(ValueError):
        sim.run()
