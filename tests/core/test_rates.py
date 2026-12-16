"""Exact rate policy and dynamic invalidation, independent of event queues."""

from fractions import Fraction
from random import Random

import pytest

from infrarig.core.rates import Flow, FlowNetwork


def test_c5_arrival_and_departure_reschedule_the_shared_exit():
    net = FlowNetwork({"X": 20})
    net.add("A", Flow(100, (("X", 1),)))
    (old,) = net.solve()
    assert old[:2] == (5, "A")
    assert net.advance(2) == ()
    assert net.remaining == {"A": 60}
    net.add("B", Flow(100, (("X", 1),)))
    timers = net.solve()
    assert not net.valid(*old[1:])
    assert {key: t for t, key, _ in timers} == {"A": 8, "B": 12}
    assert net.advance(8) == ("A",)
    assert net.remaining == {"B": 40}
    (last,) = net.solve()
    assert last[:2] == (10, "B")
    assert net.advance(10) == ("B",)
    assert all(not net.valid(key, epoch) for _, key, epoch in (*timers, last))
    assert not net.solve()


def test_c6_redistributes_unused_share_after_receiver_saturates():
    net = FlowNetwork({"X": 20, "Y": 4})
    net.add("A", Flow(100, (("X", 1), ("Y", 1))))
    net.add("B", Flow(100, (("X", 1),)))
    net.solve()
    assert net.rates == {"A": 4, "B": 16}
    assert net.advance(Fraction(25, 4)) == ("B",)
    assert net.remaining == {"A": 75}
    net.solve()
    assert net.advance(25) == ("A",)


def test_c6_heterogeneous_coefficients_require_rescaling_weights_with_work():
    for work, cost, weight, rate in [(10, 2, 1, 4), (20, 1, 2, 8), (20, 1, 1, 6)]:
        net = FlowNetwork({"X": 12})
        net.add("A", Flow(work, (("X", cost),), weight))
        net.add("B", Flow(10, (("X", 1),)))
        net.solve()
        assert net.rates == {"A": rate, "B": 12 - cost * rate}


def test_bridge_split_recomputes_both_sides_but_preserves_unrelated_timer():
    net = FlowNetwork({"X": 10, "Y": 10, "Z": 1})
    net.add("A", Flow(100, (("X", 1),)))
    net.add("B", Flow(120, (("Y", 1),)))
    net.add("other", Flow(20, (("Z", 1),)))
    first = {key: (time, epoch) for time, key, epoch in net.solve()}
    assert first["B"][0] == 12
    net.advance(2)
    net.add("C", Flow(20, (("X", 1), ("Y", 1), ("Z", 0))))
    net.solve()
    assert net.rates == {"A": 5, "B": 5, "C": 5, "other": 1}
    assert net.advance(6) == ("C",)
    assert net.remaining == {"A": 60, "B": 80, "other": 14}
    assert {key: t for t, key, _ in net.solve()} == {"A": 12, "B": 14}
    assert not net.valid("B", first["B"][1])
    assert net.valid("other", first["other"][1])
    assert net.advance(12) == ("A",)


def test_zero_capacity_pauses_only_users_and_resume_keeps_subtick_precision():
    net = FlowNetwork({"X": 3, "Y": 0})
    net.add("A", Flow(1, (("X", 1), ("Y", 1))))
    net.add("B", Flow(1, (("X", 1),)))
    (timer,) = net.solve()
    assert timer[:2] == (Fraction(1, 3), "B")
    assert net.rates == {"A": 0, "B": 3}
    assert net.advance(Fraction(1, 3)) == ("B",)
    assert not net.solve()
    net.advance(2)
    net.set_capacity("Y", 3)
    (timer,) = net.solve()
    assert timer[:2] == (Fraction(7, 3), "A")
    assert net.advance(Fraction(7, 3)) == ("A",)


def test_local_vs_global_for_dynamic_merges_aborts_and_capacity_changes():
    rng = Random(9248)
    capacities = {"X": 9, "Y": 7, "Z": 0, "W": 6, "V": 10}
    local = FlowNetwork(capacities)
    global_net = FlowNetwork(capacities, local=False)
    timers = {local: [], global_net: []}
    now = Fraction(0)
    for i in range(175):
        stop = rng.choice(list(local.remaining)) if local.remaining and i % 4 == 0 else None
        resource, capacity = rng.choice(list(capacities)), rng.randrange(11)
        demands = tuple(
            (r, Fraction(rng.randint(1, 4), rng.randint(1, 2)))
            for r in rng.sample(list(capacities), rng.choice((1, 1, 2, 3)))
        )
        flow = Flow(rng.randint(1, 8), demands, rng.randint(1, 3))
        predictions = []
        for net, pending in timers.items():
            if stop:
                net.remove(stop)
            if i % 3 == 0:
                net.set_capacity(resource, capacity)
            if i % 5 != 0:
                net.add(str(i), flow)
            pending.extend(net.solve())
            pending[:] = [p for p in pending if net.valid(*p[1:])]
            predictions.append(sorted((t, name) for t, name, _ in pending))
        assert local.rates == global_net.rates, i
        assert predictions[0] == predictions[1], i
        now = min([now + 1] + [t for t, _ in predictions[0]])
        assert local.advance(now) == global_net.advance(now), i
        assert local.remaining == global_net.remaining, i


@pytest.mark.parametrize(
    "make_invalid",
    [
        lambda: Flow(-1, (("X", 1),)),
        lambda: Flow(1.0, (("X", 1),)),
        lambda: Flow(1, (("X", 1),), 0),
        lambda: Flow(1, (("X", 0),)),
        lambda: Flow(1, (("X", 1), ("Y", -1))),
        lambda: Flow(1, (("X", 1), ("X", 1))),
        lambda: FlowNetwork({"X": -1}),
        lambda: FlowNetwork({"X": 1.0}),
        lambda: FlowNetwork({}).add("A", Flow(1, (("X", 1),))),
        lambda: FlowNetwork({"X": 1}).add("A", Flow(0, (("X", 1),))),
    ],
)
def test_invalid_inputs_rejected(make_invalid):
    with pytest.raises(ValueError):
        make_invalid()


@pytest.mark.parametrize("bad_rates", [{}, {"A": -1}, {"A": 1.0}, {"A": 6}])
def test_reject_solver_contract_violations(bad_rates):
    class BadSolver:
        def solve(self, problem):
            return bad_rates

    net = FlowNetwork({"X": 10}, solver=BadSolver())
    net.add("A", Flow(1, (("X", 2),)))
    with pytest.raises(ValueError):
        net.solve()


def test_global_policy_sees_frozen_problem_and_current_work_for_all_components():
    class GlobalLimit:
        def solve(self, problem):
            with pytest.raises(TypeError):
                problem.capacities["X"] = 10
            with pytest.raises(TypeError):
                problem.flows["A"] = None
            if "B" in problem.flows:
                assert problem.flows["A"].remaining == 9
            return {key: Fraction(1, len(problem.flows)) for key in problem.flows}

    net = FlowNetwork({"X": 1, "Y": 1}, solver=GlobalLimit())
    net.add("A", Flow(10, (("X", 1),)))
    net.solve()
    net.advance(1)
    net.add("B", Flow(10, (("Y", 1),)))
    net.solve()
    assert net.rates == {"A": Fraction(1, 2), "B": Fraction(1, 2)}


def test_no_advance_with_unsettled_rates_or_across_a_completion():
    net = FlowNetwork({"X": 10})
    net.add("A", Flow(10, (("X", 1),)))
    with pytest.raises(ValueError):
        net.advance(1)
    net.solve()
    with pytest.raises(ValueError):
        net.advance(2)
    assert net.advance(1) == ("A",)


def test_flow_max_rate_caps_single_activity_and_redistributes_unused_capacity():
    # Single capped activity cannot exceed max_rate even when shared resource is larger.
    net = FlowNetwork({"cpu": 16})
    net.add("w0", Flow(40, (("cpu", 1),), max_rate=4))
    net.solve()
    assert net.rates == {"w0": 4}

    # Two concurrent capped activities each run at full per-core max_rate (4 + 4 <= 16).
    net.add("w1", Flow(40, (("cpu", 1),), max_rate=4))
    net.solve()
    assert net.rates == {"w0": 4, "w1": 4}

    # Uncapped activity receives all remaining capacity (work-conserving: 16 - 8 = 8).
    net.add("bulk", Flow(80, (("cpu", 1),)))
    net.solve()
    assert net.rates == {"w0": 4, "w1": 4, "bulk": 8}

    # Aggregate oversubscription: 5 workers capped at 4 on 16-capacity host share 16/5 each.
    over = FlowNetwork({"cpu": 16})
    for i in range(5):
        over.add(f"w{i}", Flow(32, (("cpu", 1),), max_rate=4))
    over.solve()
    assert all(r == Fraction(16, 5) for r in over.rates.values())

    # Zero-capacity resource still pauses a capped flow cleanly.
    paused = FlowNetwork({"cpu": 0})
    paused.add("w0", Flow(10, (("cpu", 1),), max_rate=4))
    assert paused.solve() == ()
    assert paused.rates == {"w0": 0}

    # Non-positive max_rate is rejected; solver exceeding max_rate is rejected.
    with pytest.raises(ValueError, match="max_rate"):
        Flow(10, (("cpu", 1),), max_rate=0)

    class OverCapSolver:
        def solve(self, problem):
            return {"w0": Fraction(5)}

    bad = FlowNetwork({"cpu": 16}, solver=OverCapSolver())
    bad.add("w0", Flow(10, (("cpu", 1),), max_rate=4))
    with pytest.raises(ValueError, match="max_rate"):
        bad.solve()
