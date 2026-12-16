"""Model assembly with no user callbacks. Costs here are artificial exact units."""

from fractions import Fraction

import pytest

from infragym import Model, SimPyScheduler


def cluster(*, nodes=2, gpus=1, top_k=1, changes=(), batches=None, streams=1, hot=()):
    from examples.moe_ep import assemble
    from infragym.library import GPU, NodeSpec, TokenBatch

    card = GPU(compute=10, memory=100)
    machine = NodeSpec(devices=(card,) * gpus, local=50, tx=4, rx=4, host=2)
    if batches is None:
        # One token per source, each selects the other rank.
        batches = [TokenBatch("job", (1, 1), 8, scores=((0, 1), (1, 0)))]
    return assemble(
        [machine] * nodes,
        fabric=8,
        top_k=top_k,
        placement=tuple(range(gpus * nodes)),
        batches=batches,
        hot=hot,
        flops_per_token=10,
        weight_bytes=0,
        changes=changes,
        streams=streams,
    )


def test_multisource_exchange_then_grouped_experts_then_reverse_exchange(tmp_path):
    from infragym.library import components, replay

    model = cluster()
    path = tmp_path / "m.json"
    model.save(path)
    result = Model.load(path).build(components()).run()
    assert result.reason == "Completed"
    phases = {}
    for span in result.spans:
        phases.setdefault(span.activity_id.split(":")[2], set()).add((span.start, span.end))
    assert phases == {"dispatch": {(0, 2)}, "expert_gemm": {(2, 3)}, "combine": {(3, 5)}}
    report = replay(model)
    job = report["actor_reports"]["router"]["batches"]["job"]
    assert job["assignments"] == 2
    assert job["source_to_rank"] == ((0, 1), (1, 0))
    assert job["latency_ns"] == 5
    assert report["global"]["overlap_ns"] == 0
    assert report["by_scope"]["gpu0"]["busy_ns"]["expert_gemm"] == 1


def test_interrupted_link_settles_old_progress_and_reverse_path_uses_reverse_nic():
    from infragym.library import TokenBatch, replay

    # Only 0->1 assigned. 8B at 4 B/ns for 1 ns, then remaining 4B at 1.
    # Dispatch ends at t=5, kernel 1 ns, reverse path 2 ns on independent ports.
    batches = [TokenBatch("job", (1, 0), 8, scores=((0, 1),))]
    out = replay(cluster(changes=[(1, "n1/rx", 1)], batches=batches))
    assert out["simulation_end_ns"] == 8
    assert out["by_scope"]["gpu0"]["busy_ns"]["expert_gemm"] == 0
    assert replay(cluster(changes=[(0, "n1/rx", 1)], batches=batches))["simulation_end_ns"] == 11
    assert (
        replay(cluster(changes=[(1, "n1/rx", 0), (4, "n1/rx", 4)], batches=batches))[
            "simulation_end_ns"
        ]
        == 8
    )
    with pytest.raises(RuntimeError, match="Stalled"):
        replay(cluster(changes=[(1, "n1/rx", 0)], batches=batches))


def test_same_rank_is_free_and_intra_node_uses_only_the_local_interconnect():
    from infragym.library import TokenBatch, replay

    local = cluster(nodes=1, gpus=1, batches=[TokenBatch("x", (1,), 8)])
    assert replay(local)["simulation_end_ns"] == 1
    # Two directions share the 50 B/ns local resource.
    assert replay(cluster(nodes=1, gpus=2))["simulation_end_ns"] == 1 + Fraction(32, 50)


def test_simultaneous_batches_share_compute_scaling_with_stream_count():
    from infragym.library import TokenBatch, replay

    batches = [TokenBatch(i, (1,), 8) for i in ("a", "b")]

    def run(streams):
        return replay(cluster(nodes=1, streams=streams, batches=batches))["actor_reports"][
            "router"
        ]["batches"]

    serial, parallel = run(1), run(2)
    assert sorted(j["latency_ns"] for j in serial.values()) == [1, 2]
    assert sorted(j["latency_ns"] for j in parallel.values()) == [2, 2]


def test_rank_expansion_preserves_external_hardware_and_changes_only_one_actor():
    from infragym.library import refine, replay

    model = cluster()
    child = refine(model, "gpu1", {"host_submit"}, {"host": "n1/host", "cycles": 6})
    original, expanded = model.document, child.document
    assert original["resources"] == expanded["resources"]
    assert "gpu1" not in expanded["components"]
    assert expanded["components"]["gpu1/device"]["bind"] == original["components"]["gpu1"]["bind"]
    assert expanded["components"]["gpu0"] == original["components"]["gpu0"]
    report = replay(child)
    assert report["simulation_end_ns"] == 8
    assert report["by_scope"]["gpu1"]["busy_ns"]["submit"] == 3
    with pytest.raises(ValueError):
        refine(model, "gpu1", {"host_submit"}, {"host": "n1/rx", "cycles": 1})


def test_bursts_and_skew_do_not_lose_or_invent_tokens():
    from infragym.library import TokenBatch, replay

    batches = [TokenBatch("a", (64, 64, 64, 64), 8), TokenBatch("b", (0, 3, 5, 0), 8, at_ns=5)]
    report = replay(cluster(gpus=2, top_k=2, batches=batches, hot=(2,)))
    jobs = report["actor_reports"]["router"]["batches"]
    assert jobs["a"]["tokens_by_rank"][2] == 256
    assert jobs["b"]["arrival_ns"] == 5
    assert sum(jobs["b"]["expert_load"]) == 16
    assert all(j["latency_ns"] > 0 for j in jobs.values())
    assert report["global"]["overlap_ns"] > 0


def test_saved_model_is_identical_on_simpy():
    pytest.importorskip("simpy")
    from infragym.library import replay

    model = cluster(changes=[(1, "n1/rx", 1)])
    assert replay(model) == replay(model, scheduler=SimPyScheduler)


def test_swapping_collective_phases_cannot_report_early_success():
    from infragym.library import replay

    doc = cluster().document
    for edge in doc["links"]:
        if edge[0] == "dispatch/join.ready":
            edge[0] = "combine/join.ready"
        elif edge[0] == "combine/join.ready":
            edge[0] = "dispatch/join.ready"
    with pytest.raises(ValueError, match="phase"):
        replay(Model(doc))


def test_small_batches_cycle_across_experts_instead_of_resetting_every_batch():
    from infragym.library import TokenBatch, replay

    out = replay(cluster(batches=[TokenBatch(str(i), (1, 0), 4) for i in range(2)]))
    rows = out["actor_reports"]["router"]["batches"]
    assert rows["0"]["expert_load"] == (1, 0) and rows["1"]["expert_load"] == (0, 1)
