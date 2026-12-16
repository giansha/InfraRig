"""The exact thread and device blocks used by EP must also work without an expert router."""

import pytest

from infragym import Model


def test_operator_recipe_runs_without_any_moe_context():
    from examples.operator_stream import operator_stream
    from infragym.library import GPU, NodeSpec, replay

    # 2 cycles each at 1 cycle/ns. Two separate streams, 6 FLOP/ns shared.
    # a starts at 2, executes 12 FLOP before b starts at 4. Each completes
    # its remaining 12 FLOP at t=8.
    graph = operator_stream(
        NodeSpec((GPU(6, 100),), 50, 10, 10, 1),
        jobs=[(0, "a", 24, 6), (0, "b", 12, 3)],
        cycles=2,
        streams=2,
    )
    out = replay(graph)
    assert out["actor_reports"]["source"]["completed_ns"] == {"a": 8, "b": 8}
    assert out["by_scope"]["gpu0"]["busy_ns"]["compute"] == 6
    assert out["by_scope"]["cpu0"]["busy_ns"]["submit"] == 4
    assert out["global"]["overlap_ns"] == 2


def test_memory_bound_work_and_device_queue_are_explicit():
    from examples.operator_stream import operator_stream
    from infragym.library import GPU, NodeSpec, replay

    node_spec = NodeSpec((GPU(3, 5), GPU(100, 2)), 40, 10, 10, 1)
    graph = operator_stream(node_spec, jobs=[(0, "x", 10, 20), (2, "y", 10, 10)], cycles=0, rank=1)
    assert replay(graph)["actor_reports"]["source"]["completed_ns"] == {"x": 10, "y": 15}
    bad = graph.document
    bad["inputs"][0]["payload"][1] = -2
    with pytest.raises(ValueError):
        replay(Model(bad))


def test_expanded_rank_and_operator_template_use_the_same_thread_and_device_ports():
    from examples.moe_ep import assemble
    from examples.operator_stream import operator_stream
    from infragym.library import GPU, NodeSpec, TokenBatch, refine, replay

    node_spec = NodeSpec((GPU(6, 10),), 1, 1, 1, 2)
    standalone = operator_stream(node_spec, jobs=[(0, "b", 24, 40)], cycles=4)
    parent = assemble(
        [node_spec],
        fabric=1,
        placement=[0],
        top_k=1,
        batches=[TokenBatch("b", (2,), 5)],
        flops_per_token=12,
        weight_bytes=20,
    )
    child = refine(parent, "gpu0", {"host_submit"}, {"host": "n0/host", "cycles": 4})
    for name in ("thread", "device"):
        assert (
            child.document["components"]["gpu0/" + name]["type"]
            == standalone.document["components"][name]["type"]
        )
    assert replay(child)["simulation_end_ns"] == replay(standalone)["simulation_end_ns"] == 6
