"""Users own graph choices, and the same Python subsystem can be mounted twice."""

import pytest


def test_custom_nested_subsystems_compile_to_one_portable_model(tmp_path):
    from infrarig import Model
    from infrarig.library import Workspace, replay, subsystem
    from infrarig.library.blocks import host_thread, operator_source, roofline_op

    @subsystem
    def branch(w, host, device):
        source = w.add("requests", operator_source())
        cpu = w.add("thread", host_thread(host, cycles=2), scope="host")
        op = w.add("op", roofline_op(*device, streams=1), scope="shared-card")
        w.connect(source["send"], cpu["work"])
        w.connect(cpu["submitted"], op["work"])
        w.connect(op["done"], source["result"])
        return source["arrive"]

    @subsystem
    def pair(w):
        host = w.flow("cpu", "cycle/ns", 2)
        device = (w.flow("sm", "FLOP/ns", 2), w.flow("hbm", "B/ns", 10))
        return [w.add(name, branch(host, device)) for name in ("a", "b")]

    workspace = Workspace()
    left, right = workspace.add("my_node", pair())
    workspace.send(0, left, ["x", 6, 2])
    workspace.send(0, right, ["y", 6, 2])
    model = workspace.compile()
    path = tmp_path / "model.json"
    model.save(path)
    out = replay(Model.load(path))
    # CPU shared 2+2 cycles at 2/ns, then shared 6+6 FLOP at 2/ns.
    assert out["simulation_end_ns"] == 8
    assert out["actor_reports"]["my_node/a/requests"]["completed_ns"] == {"x": 8}
    assert out["by_scope"]["shared-card"]["busy_ns"]["compute"] == 6
    assert set(model.document["resources"]) == {"my_node/cpu", "my_node/sm", "my_node/hbm"}


def test_workspace_refuses_name_collision_or_cross_graph_endpoint_or_resource():
    from infrarig.library import Workspace
    from infrarig.library.blocks import host_thread, operator_source

    a, b = Workspace(), Workspace()
    producer = a.add("jobs", operator_source())
    rate = a.flow("host", "cycle/ns", 2)
    other = b.add("jobs", operator_source())
    b.flow("host", "cycle/ns", 2)
    with pytest.raises(ValueError):
        a.add("jobs", operator_source())
    with pytest.raises(ValueError):
        b.add("cpu", host_thread(rate, cycles=1))
    with pytest.raises(ValueError):
        a.connect(producer["send"], other["result"])
    with pytest.raises(ValueError):
        a.send(0, other["arrive"], ["x", 1, 1])


def test_templates_are_local_values_and_do_not_leave_partial_blocks_on_failure():
    from infrarig.library import Workspace, subsystem
    from infrarig.library.blocks import operator_source

    @subsystem
    def broken(w):
        w.add("source", operator_source())
        raise ValueError("invalid node")

    w = Workspace()
    with pytest.raises(ValueError, match="invalid node"):
        w.add("node", broken())
    w.add("node", operator_source())
    with pytest.raises(ValueError, match="unbound"):
        w.compile()


def test_runtime_extension_is_local_to_one_workspace():
    from infrarig import ComponentType, Port
    from infrarig.library import Block, Workspace, components

    def accumulate(state, event, view):
        return (state or 0) + event.payload, ()

    tally = ComponentType(
        lambda ctx: accumulate,
        {"add": Port("count@1", "items", external=True)},
        {},
        finish=lambda state, params: {"count": state},
    )
    w = Workspace(extra={"my_counter@1": tally})
    counter = w.add("count", Block("my_counter@1"))
    w.send(0, counter["add"], 5)
    assert w.run()["actor_reports"]["count"] == {"count": 5}
    assert "my_counter@1" not in components()
    with pytest.raises(ValueError, match="unregistered"):
        Workspace().add("count", Block("my_counter@1"))
