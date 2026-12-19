"""T4 group identities, ordered work, placement and off-backend replay."""

from dataclasses import replace
import json
from fractions import Fraction as F
import pytest
import infrarig as g
from infrarig.library import Workspace, execution_device, replay
from infrarig.library.analytical import ExecutionPlan, KernelCost, HardwareSpec
from infrarig.library.matmul import analytical, materialize
from infrarig.components.device.routed import Unpriced
from experiments.grouped.study import ep, provider, task, probes


@pytest.mark.parametrize("loads,groups", [((64,) * 4, 4), ((253, 1, 1, 1), 7)])
def test_g1_g4(loads, groups):
    t = task("a", enumerate(loads))
    hw, p = provider(t, "native")
    assert p.groups == groups and t.useful == 256 * 8192
    assert p.details["executed_flops"] == groups * 64 * 8192
    for capacity, misses in ((0, groups), (1, 4), (4, 4)):
        plan = analytical(t, hw, tile=(64, 64), engine="matrix", cache=capacity)
        assert plan.details["weight_ddr_bytes"] == misses * 8192
    assert ExecutionPlan.load(json.loads(json.dumps(p.record()))) == p
    if groups == 7:
        plan = analytical(
            t, hw, tile=(64, 64), engine="matrix", cache=1, order=(0, 4, 1, 5, 2, 6, 3)
        )
        assert plan.details["weight_ddr_bytes"] == 7 * 8192
        assert [s["distance"] for s in plan.details["dispatch"]] == [
            None,
            None,
            1,
            None,
            1,
            None,
            1,
        ]


def test_native_grid_identity_gap_and_tail_accounting():
    pytest.importorskip("tilesight")
    a, b, c = probes()
    assert [x["groups"] for x in (a, b, c)] == [4, 7, 7]
    assert [x["native_ddr"] for x in (a, b, c)] == [16384] * 3
    assert [x["lru_ddr"] for x in (a, b, c)] == [65536, 65536, 114688]
    assert b["per_group"][-1]["a_payload"] == 128
    assert b["per_group"][-1]["a_transaction"] == 8192
    assert b["per_group"][0]["memory"] - b["per_group"][1]["memory"] == 16384
    assert b["order"] == [0, 0, 0, 0, 1, 2, 3] and c["order"] == [0, 1, 0, 2, 0, 3, 0]


@pytest.mark.parametrize("rows", [(64,), (253, 1, 1, 1)])
def test_providers_preserve_same_device_dispatch_and_precision(rows):
    pytest.importorskip("tilesight")
    t = task("x", enumerate(rows))
    hw, p = materialize(t, lambda x: provider(x, "tilesight"))
    _, native = materialize(
        t, lambda x: (hw, analytical(x, hw, tile=(64, 64), cache=1, space=p.space))
    )
    _, custom = materialize(t, lambda x: (hw, replace(native, launch_ns=15)))
    for plan in (native, custom):
        assert p.groups == plan.groups
        for i in range(p.groups):
            a, b = p.costs(i)[0], plan.costs(i)[0]
            assert a.signature == b.signature and a.service["tensor"] == b.service["tensor"]
            assert p.details["dispatch"][i]["expert"] == plan.details["dispatch"][i]["expert"]
        assert p.details["weight_ddr_bytes"] == plan.details["weight_ddr_bytes"]


def test_g5_heterogeneous_single_launch_release_and_contract():
    hw = HardwareSpec(2, {"block": 1}, {"local": 800}, {"memory": 1000}, units={"local": "B/ns"})
    read = KernelCost("read", 6250, {"local": 5000000, "memory": 5000000})
    plan = ExecutionPlan(
        "one", (read,), groups=2, launch_ns=10, other_groups=((read, KernelCost("emit", 1)),)
    )

    def run(plan):
        w = Workspace()
        dev = w.add("d", execution_device(hw, [plan]))
        w.send(0, dev["limit"], ["d0_local", 250])
        w.send(0, dev["submit"], "one")
        return w.run()["actor_reports"]["d/scheduler"]

    assert [g["end_ns"] for g in run(plan)["groups"]["one"]] == [11 + F(20000, 3), 20010]
    with pytest.raises(ValueError, match="additional group"):
        replace(plan, groups=3)
    with pytest.raises(ValueError, match="capacity"):
        run(replace(plan, other_groups=((replace(read, solo_ns=1),),)))
    with pytest.raises(ValueError, match="version"):
        ExecutionPlan.load(plan.record() | {"version": 1})


@pytest.mark.parametrize("kind", ["native", "python", "tilesight", "npu"])
def test_ep_discover_save_replay(kind, tmp_path):
    if kind == "tilesight":
        pytest.importorskip("tilesight")
    tables = {}
    with pytest.raises(Unpriced):
        replay(ep(kind, discover=False))
    model = ep(kind, tables=tables)
    assert ep(kind, tables=tables, discover=False).sha256 == model.sha256
    assert list(tables) == [2]
    path = tmp_path / "ep.json"
    model.save(path)
    res = replay(g.Model.load(path))
    assert res["actor_reports"]["router"]["batches"]["b0"]["assignments"] == 512
    assert len(res["actor_reports"]["gpu2/scheduler"]["groups"]["projection_b0"]) == 8
    import importlib.util

    if importlib.util.find_spec("simpy"):
        assert replay(model, scheduler=g.SimPyScheduler) == res
    changed = model.document
    changed["components"]["gpu2/scheduler"]["params"]["coverage"][0][2] = 77
    with pytest.raises(ValueError, match="coverage"):
        replay(g.Model(changed))


def test_callable_boundary_and_balanced_ep():
    t = task("x", [(0, 64)])
    hw, p = materialize(t, lambda x: provider(x, "python"))
    with pytest.raises(ValueError, match="logical"):
        materialize(replace(t, dtype="bf16"), lambda x: (hw, p))
    res = replay(ep(hot=()))
    assert all(res["actor_reports"][f"gpu{r}/scheduler"]["peak_residents"] == 2 for r in range(4))


def test_packed_weights_same_task_different_architectures():
    t = task("projection", [(0, 67), (1, 3)])
    for kind in ("gpu_w4", "npu_w4"):
        hw, p = materialize(t, lambda x: provider(x, kind))
        assert p.details["weight_ddr_bytes"] == 4608
        assert (
            sum(c.service.get("memory", 0) for i in range(3) for c in p.costs(i))
            == 3 * 16384 + 4608
        )
        assert sum(c.service.get("vector", 0) for i in range(3) for c in p.costs(i)) == 3 * 4096
        assert len(p.phases) == (1 if kind == "gpu_w4" else 4)
        assert replay(ep(kind))["actor_reports"]["router"]["batches"]["b0"]["assignments"] == 512
