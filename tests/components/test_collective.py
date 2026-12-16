"""Hand-sized rank exchanges independent of the routing policy and cluster recipe."""

from typing import NamedTuple

import pytest

import infrarig as g


class Plan(NamedTuple):
    batch_id: str
    width: int = 4
    traffic: tuple = ((1, 6), (0, 1))
    phase: str = "routed"


def _path(src, dst, phase="dispatch", links=()):
    from infrarig.components.comm.collective import path

    params = {"phase": phase, "src": src, "dst": dst}
    resources = {f"r{i}": name for i, name in enumerate(links)}
    return path(g.Binding("net", params, resources, {}, {}))


def test_concurrent_batches_share_all_hops_and_recompute_after_link_change():
    from infrarig.components.comm.collective import control

    flows = {"tx": 8, "fabric": 12, "rx": 4}
    sim = g.Simulation(flows=flows)
    ctx = g.Binding("fault", {}, {"link": "rx"}, {}, {})
    sim.component("fault", control(ctx), flows=("rx",), controls=("rx",))
    sim.component("net", _path(0, 1, links=flows), flows=flows)
    sim.component(
        "sink", lambda state, event, view: ((*state, (view.now, event.payload)), ()), initial=()
    )
    sim.connect("net", "done", "sink")
    long = Plan("a")
    short = Plan("b", traffic=((0, 3), (0, 0)))
    for plan in (long, short):
        sim.send(0, "net", plan, "work")
    sim.send(2, "fault", 2, "capacity")
    out = sim.run()
    # Each gets 4 B by t=2, then 1 B/ns until the 12 B batch completes.
    # The remaining 12 B of the 24 B batch take another 6 ns.
    assert out.states["sink"] == (
        (10, (short, "dispatch", 0, 1)),
        (16, (long, "dispatch", 0, 1)),
    )
    assert not out.states["net"] and out.states["fault"] is None


def test_combine_uses_original_dispatch_coordinates_and_reversed_bindings():
    react = _path(0, 1, "combine", ("remote_tx", "fabric", "local_rx"))
    plan = Plan("b", phase="expert_gemm")
    state, (start,) = react(None, g.Message("work", plan), None)
    assert start.activity_id == "net:b:combine"
    assert start.work == g.Flow(24, (("remote_tx", 1), ("fabric", 1), ("local_rx", 1)))
    with pytest.raises(RuntimeError):
        react(state, g.Finished(start.activity_id, "DRAINED"), None)
    empty, effects = react(state, g.Finished(start.activity_id, "COMPLETED"), None)
    assert not empty and effects == (g.Emit("done", (plan, "combine", 0, 1)),)


@pytest.mark.parametrize("src,dst,links", [(0, 0, ()), (1, 0, ("nvlink",))])
def test_local_or_empty_exchange_acknowledges_without_transfer(src, dst, links):
    react = _path(src, dst, links=links)
    state, effects = react(None, g.Message("work", Plan("x")), None)
    assert not state and effects == (g.Emit("done", (Plan("x"), "dispatch", src, dst)),)


@pytest.mark.parametrize(
    "src,dst,links",
    [(0, 0, ("bus",)), (1, 0, ()), (-1, 0, ("bus",)), (0, True, ("bus",)), (0, 1, ("bus", "bus"))],
)
def test_invalid_path_bindings(src, dst, links):
    with pytest.raises(ValueError):
        _path(src, dst, links=links)


def _barrier(phase="dispatch", sources=("aa", "ab", "ba", "bb")):
    from infrarig.components.comm.collective import barrier

    return barrier(g.Binding("join", {"phase": phase, "ranks": 2}, {}, {"ack": sources}, {}))


def _ack(src, dst, batch="a", phase="dispatch"):
    return g.Message("ack", (Plan(batch), phase, src, dst), "ab"[src] + "ab"[dst])


def test_all_pairs_are_required_per_batch_even_when_zero_or_local():
    from infrarig.components.comm.collective import barrier_report

    react = _barrier()
    state = None
    params = {"phase": "dispatch", "ranks": 2}
    for batch in ("a", "b"):
        for src, dst in ((0, 1), (1, 1), (0, 0)):
            state, effects = react(state, _ack(src, dst, batch), None)
            assert not effects
    state, effects = react(state, _ack(1, 0, "b"), None)
    assert effects == (g.Emit("ready", Plan("b", phase="dispatch")),)
    with pytest.raises(RuntimeError, match="incomplete"):
        barrier_report(state, params)
    state, effects = react(state, _ack(1, 0), None)
    assert effects == (g.Emit("ready", Plan("a", phase="dispatch")),)
    assert barrier_report(state, params) == {"completed_batches": 2}
    with pytest.raises(ValueError):
        react(state, _ack(1, 0), None)


def test_expert_barrier_requires_one_diagonal_reply_per_rank():
    react = _barrier("expert_gemm", ("aa", "bb"))
    with pytest.raises(ValueError):
        react(None, g.Message("ack", (Plan("a"), "expert_gemm", 0, 1), "aa"), None)
    state, effects = react(None, _ack(1, 1, phase="expert_gemm"), None)
    assert not effects
    _, effects = react(state, _ack(0, 0, phase="expert_gemm"), None)
    assert effects == (g.Emit("ready", Plan("a", phase="expert_gemm")),)


@pytest.mark.parametrize(
    "source,plan,phase,src,dst",
    [
        ("x", Plan("a"), "dispatch", 0, 1),
        ("aa", Plan("a"), "dispatch", 0, 1),
        ("ab", Plan("a"), "dispatch", 0, 0),
        ("ab", Plan("a"), "combine", 0, 1),
        ("ab", Plan("a", width=8), "dispatch", 0, 1),
        ("ab", Plan("a"), "dispatch", 0, 2),
        ("ab", Plan("a"), "dispatch", True, 1),
    ],
)
def test_barrier_rejects_foreign_duplicate_or_inconsistent_ack(source, plan, phase, src, dst):
    react = _barrier()
    state, _ = react(None, _ack(0, 0), None)
    with pytest.raises(ValueError):
        react(state, g.Message("ack", (plan, phase, src, dst), source), None)


def test_reject_impossible_barrier_at_assembly():
    with pytest.raises(ValueError):
        _barrier("combine", ("aa", "ab", "ba"))


def test_control_supports_zero_capacity_but_not_invalid_rates():
    from infrarig.components.comm.collective import control

    react = control(g.Binding("fault", {}, {"link": "nic"}, {}, {}))
    assert react(None, g.Message("capacity", 0), None) == (None, (g.SetCapacity("nic", 0),))
    for rate in (True, -1, 0.2, "1"):
        with pytest.raises(ValueError):
            react(None, g.Message("capacity", rate), None)
