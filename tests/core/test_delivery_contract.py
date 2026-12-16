from fractions import Fraction

import pytest

import infrarig as g


def test_undeclared_channel_is_not_missing_telemetry():
    def read(s, e, v):
        return v.read("load", "q"), ()

    for sources in [(), ("load",)]:
        sim = g.Simulation()
        sim.component("router", read, sources=sources)
        sim.send(0, "router", "sample")
        if sources:
            assert sim.run().states["router"] is None
        else:
            with pytest.raises(ValueError, match="load"):
                sim.run()


@pytest.mark.parametrize("scheduler", [g.HeapScheduler, g.SimPyScheduler])
def test_delivery_delay_sums_emit_and_distinct_hops(scheduler):
    if scheduler is g.SimPyScheduler:
        pytest.importorskip("simpy")

    def send(s, e, v):
        return s, (g.Emit("out", "item", Fraction(1, 3)),)

    def recv(s, e, v):
        return (e.source, e.payload, v.now, v.mu), ()

    sim = g.Simulation(scheduler=scheduler)
    sim.component("src", send)
    for name in ("fast", "slow"):
        sim.component(name, recv)
    sim.connect("src", "out", "fast", "slow", delays={"slow": Fraction(2, 3)})
    sim.send(1, "src", "go")
    result = sim.run()
    assert result.states["fast"] == ("src", "item", Fraction(4, 3), 0)
    assert result.states["slow"] == ("src", "item", 2, 0)


@pytest.mark.parametrize("delays", [{"x": 1}, {"dst": 0.5}, {"dst": True}, {"dst": -1}])
def test_bad_link_delay_rejected_before_running(delays):
    sim = g.Simulation()
    for name in ("src", "dst"):
        sim.component(name, lambda s, e, v: (s, ()))
    with pytest.raises(ValueError):
        sim.connect("src", "out", "dst", delays=delays)


def test_api_exports_graph_registration_without_loading_plugins():
    from infrarig.assembly import Binding, ComponentType, Model, Port

    assert (g.Model, g.ComponentType, g.Port, g.Binding) == (Model, ComponentType, Port, Binding)
