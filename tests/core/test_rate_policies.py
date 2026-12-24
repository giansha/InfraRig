"""Minimal counterexamples C10 (SimGrid NONLINEAR) and C11 (SimGrid FATPIPE) for RateSolver."""

from fractions import Fraction
import importlib.util

import pytest

from infrarig import (
    Flow,
    HeapScheduler,
    Message,
    Model,
    ResourcePolicy,
    SimPyScheduler,
    Simulation,
    Start,
)
from infrarig.core.rates import FlowNetwork, GlobalFractionRateSolver, RateProblem
from infrarig.library import Workspace
from infrarig.library.blocks.comm import all_reduce
from infrarig.library.blocks.workloads import comm_driver
from infrarig.library.runner import replay_with_artifacts


def _schedulers():
    out = [HeapScheduler]
    if importlib.util.find_spec("simpy") is not None:
        out.append(SimPyScheduler)
    return out


def test_resource_policy_validation_and_piecewise_interpolation():
    pol = ResourcePolicy(
        sharing="nonlinear",
        concurrency_curve=((1, Fraction(1)), (2, Fraction(9, 10)), (4, Fraction(3, 4))),
    )
    assert pol.effective_capacity(Fraction(100), 1) == Fraction(100)
    assert pol.effective_capacity(Fraction(100), 2) == Fraction(90)
    # Concurrency 3 linearly interpolates halfway between 9/10 and 3/4 -> 33/40 = 82.5.
    assert pol.effective_capacity(Fraction(100), 3) == Fraction(165, 2)
    assert pol.effective_capacity(Fraction(100), 8) == Fraction(75)

    with pytest.raises(ValueError):
        ResourcePolicy(sharing="invalid")
    with pytest.raises(ValueError):
        ResourcePolicy(sharing="nonlinear")
    with pytest.raises(ValueError):
        ResourcePolicy(sharing="shared", concurrency_curve=((1, Fraction(1)),))
    with pytest.raises(ValueError):
        ResourcePolicy(sharing="fatpipe", concurrency_curve=((1, Fraction(1)),))
    with pytest.raises(ValueError):
        ResourcePolicy(
            sharing="nonlinear", concurrency_curve=((2, Fraction(1)), (2, Fraction(1, 2)))
        )
    with pytest.raises(ValueError):
        ResourcePolicy(sharing="nonlinear", concurrency_curve=((1, Fraction(0)),))
    with pytest.raises(ValueError):
        ResourcePolicy(sharing="nonlinear", concurrency_curve=((1, Fraction(3, 2)),))


@pytest.mark.parametrize("local", (True, False))
@pytest.mark.parametrize("scheduler", _schedulers())
def test_c10_nonlinear_concurrency_degradation_and_dynamic_recalc(local, scheduler):
    """C10: 20 B/ns nonlinear link with eta(1)=1, eta(2)=4/5; A(100B)@0, B(100B)@2.

    Hand-verified exact rational solution:
    - [0, 2): A solo (k=1) -> C_eff = 20 B/ns -> A finishes 40 B, remaining 60 B.
    - [2, ?): A + B (k=2) -> C_eff = 20 * 4/5 = 16 B/ns -> each gets 8 B/ns!
      A finishes remaining 60 B in 60/8 = 15/2 = 7.5 ns -> A completes at t = 9.5 ns.
      During [2, 9.5), B transfers 8 * 7.5 = 60 B, remaining 40 B.
    - [9.5, ?): B solo (k=1) -> C_eff recovers to 20 B/ns!
      B finishes remaining 40 B in 40/20 = 2 ns -> B completes at t = 11.5 ns.
    (Under linear SHARED, A finishes at 8 ns and B at 10 ns — proving linear cannot express C10.)
    """
    policy = ResourcePolicy(
        sharing="nonlinear",
        concurrency_curve=((1, Fraction(1)), (2, Fraction(4, 5))),
    )
    sim = Simulation(
        flows={"bus": 20},
        flow_policies={"bus": policy},
        scheduler=scheduler,
        local=local,
    )

    def actor(state, event, view):
        if isinstance(event, Message) and event.port == "go":
            return state, (Start(f"{view.actor}:tx", Flow(100, (("bus", 1),))),)
        return view.now, ()

    sim.component("A", actor, flows=("bus",))
    sim.component("B", actor, flows=("bus",))
    sim.send(0, "A", "start", "go")
    sim.send(2, "B", "start", "go")
    res = sim.run()
    assert res.reason == "Completed"
    assert res.states["A"] == Fraction(19, 2)
    assert res.states["B"] == Fraction(23, 2)
    assert res.now == Fraction(23, 2)


@pytest.mark.parametrize("local", (True, False))
@pytest.mark.parametrize("scheduler", _schedulers())
def test_c11_fatpipe_non_contending_backplane_and_shared_coupling(local, scheduler):
    """C11: Non-blocking fatpipe backplane (50 B/ns/flow) coupled with a shared 80 B/ns NIC.

    - Flow A (100 B) and Flow B (100 B) cross fatpipe 'switch' (50) and shared 'nic' (80):
      each gets min(50, 80/2) = 40 B/ns -> both finish at 2.5 ns.
    - Flow C (100 B) and Flow D (100 B) cross ONLY fatpipe 'switch' (50 B/ns):
      neither divides the backplane -> BOTH get full 50 B/ns -> both finish at 2 ns!
    """
    sim = Simulation(
        flows={"switch": 50, "nic": 80},
        flow_policies={"switch": ResourcePolicy(sharing="fatpipe")},
        scheduler=scheduler,
        local=local,
    )

    def mk(demands):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "go":
                return state, (Start(f"{view.actor}:tx", Flow(100, demands)),)
            return view.now, ()

        return react

    sim.component("A", mk((("switch", 1), ("nic", 1))), flows=("switch", "nic"))
    sim.component("B", mk((("switch", 1), ("nic", 1))), flows=("switch", "nic"))
    sim.component("C", mk((("switch", 1),)), flows=("switch",))
    sim.component("D", mk((("switch", 1),)), flows=("switch",))
    for name in ("A", "B", "C", "D"):
        sim.send(0, name, "go", "go")
    res = sim.run()
    assert res.reason == "Completed"
    assert res.states["A"] == Fraction(5, 2)
    assert res.states["B"] == Fraction(5, 2)
    assert res.states["C"] == Fraction(2)
    assert res.states["D"] == Fraction(2)


def test_fatpipe_zero_capacity_stalls_cleanly():
    solver = GlobalFractionRateSolver()
    prob = RateProblem(
        {"sw": Fraction(0)},
        {"a": Flow(10, (("sw", 1),))},
        {"sw": ResourcePolicy(sharing="fatpipe")},
    )
    assert solver.solve(prob) == {"a": Fraction(0)}

    net = FlowNetwork({"sw": 0}, policies={"sw": ResourcePolicy(sharing="fatpipe")})
    net.add("a", Flow(10, (("sw", 1),)))
    assert net.solve() == ()
    net.set_capacity("sw", 5)
    timers = net.solve()
    assert timers == ((Fraction(2), "a", 2),)


def test_schema_v1_json_roundtrip_for_nonlinear_and_fatpipe(tmp_path):
    """Workspace.flow(sharing=..., concurrency_curve=...) round-trips via Schema v1 JSON."""
    w = Workspace()
    nl = w.flow("hbm", "B/ns", 100, sharing="nonlinear", concurrency_curve=((1, 1), (2, "4/5")))
    fp = w.flow("sw", "B/ns", 50, sharing="fatpipe")
    d1, d2, d3 = (w.add(f"d{i}", comm_driver()) for i in (1, 2, 3))
    c1 = w.add("c1", all_reduce(nl, ranks=2, algo="flat"))
    c2 = w.add("c2", all_reduce(nl, ranks=2, algo="flat"))
    c3 = w.add("c3", all_reduce(fp, ranks=2, algo="flat"))
    for drv, op in ((d1, c1), (d2, c2), (d3, c3)):
        w.connect(drv["send"], op["work"])
        w.connect(op["done"], drv["done"])
    w.send(0, d1["arrive"], ("op1", 80))
    w.send(0, d2["arrive"], ("op2", 80))
    w.send(0, d3["arrive"], ("op3", 100))

    model = w.compile()
    p = tmp_path / "policies.json"
    model.save(p)
    reloaded = Model.load(p)
    assert reloaded.sha256 == model.sha256
    res = replay_with_artifacts(reloaded)
    # Two flows on 100 B/ns nonlinear (eta(2)=4/5 -> 80 B/ns -> 40 B/ns each): 80 B takes 2 ns.
    assert res["report"]["actor_reports"]["d1"]["completed_ns"]["op1"] == Fraction(2)
    assert res["report"]["actor_reports"]["d2"]["completed_ns"]["op2"] == Fraction(2)
    # Fatpipe 50 B/ns: 100 B takes 2 ns.
    assert res["report"]["actor_reports"]["d3"]["completed_ns"]["op3"] == Fraction(2)
