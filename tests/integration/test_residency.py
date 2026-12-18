"""T0c, T1 and T3a–m through real grants, service arbitration and completion."""

from fractions import Fraction as F
import pytest
import infrarig as g
from infrarig.library import Workspace, components, replay, analytical as a
from infrarig.library.runner import replay_with_artifacts

P, C, H = a.ExecutionPlan, a.KernelCost, a.HardwareSpec


def device(plans, *, hw=None, arrivals=None, limits=(), cancels=(), **options):
    w = Workspace()
    gpu = w.add(
        "gpu",
        a.execution_device(hw or H(2, {"block": 2}, {"alu": 1}, {"mem": 1000}), plans, **options),
    )
    for p in plans:
        w.send((arrivals or {}).get(p.key, 0), gpu["submit"], p.key)
    for t, k, value in limits:
        w.send(t, gpu["limit"], [k, value])
    for t, k in cancels:
        w.send(t, gpu["cancel"], k)
    return w.compile()


def run(*args, **kwargs):
    model = device(*args, **kwargs)
    sim = model.build(components(), trace=True)
    r = sim.run()
    assert r.reason == "Completed"
    assert not r.remaining
    assert not any(r.capacity[1:])
    report = replay(model)
    import importlib.util

    if importlib.util.find_spec("simpy"):
        assert (
            replay_with_artifacts(model, scheduler=g.SimPyScheduler, trace=True)["report"] == report
        )
    assert report["simulation_end_ns"] == r.now
    return report["actor_reports"]["gpu/scheduler"]


def test_t0_missing_phases_are_rejected():
    doc = device([compute("a")]).document
    doc["components"]["gpu/scheduler"]["params"]["plans"][0].pop("phases")
    with pytest.raises(ValueError):
        g.Model(doc).build(components())


def test_t0b_reject_duplicate_resources_and_invalid_limit():
    doc = device([compute("a")]).document
    roles = doc["components"]["gpu/scheduler"]["bind"]
    roles["d1_alu"] = roles["d0_alu"]
    with pytest.raises(ValueError, match="aliased"):
        g.Model(doc).build(components())
    with pytest.raises(ValueError, match="rate"):
        device([compute("a")], limits=[(0, "p0_block", 0)])


def test_t0c_invalid_and_duplicate_submission_fail_before_run():
    for keys in [["a", "a"], ["missing"]]:
        w = Workspace()
        gpu = w.add("gpu", a.execution_device(H(1, {"block": 1}, {"alu": 1}, {}), [compute("a")]))
        for key in keys:
            w.send(0, gpu["submit"], key)
        with pytest.raises(ValueError, match="submission"):
            w.compile()


def test_cross_device_shared_service_and_evidence():
    hw = H(1, {"block": 1}, {}, {"bus": 100})
    w = Workspace()
    link = w.flow("bus", "B/ns", 100)
    for k in ("g1", "g2", "independent"):
        p = P("load", (C("read", 1000, {"bus": 100000}),), dma=True, evidence="transfer")
        unit = w.add(
            k, a.execution_device(hw, [p], shared={} if k == "independent" else {"bus": link})
        )
        w.send(0, unit["submit"], "load")
    out = w.run()["actor_reports"]
    assert out["independent/scheduler"]["completed_ns"]["load"] == 1000
    for key in ["g1/scheduler", "g2/scheduler"]:
        assert out[key]["completed_ns"]["load"] == 2000
        assert out[key]["evidence"] == "transfer"


def test_cancel_during_launch_and_waiting():
    out = run(
        [
            compute("a", launch_ns=4000),
            compute("b", space={"smem": 100}),
            compute("c", space={"smem": 100}),
        ],
        hw=ONE,
        cancels=[(2000, "c"), (3000, "a")],
    )
    assert out["completed_ns"] == {"b": 10000}
    assert out["cancelled"] == ["a", "c"]


def compute(key, us=10, **kw):
    return P(key, (C("compute", us * 1000, {"alu": us * 1000}),), **kw)


def test_t0c_launch_once_json_parity(tmp_path):
    model = device([compute("a", 20, groups=2, launch_ns=2000)])
    model.save(tmp_path / "m.json")
    copy = g.Model.load(tmp_path / "m.json")
    r = replay(model)
    assert r["simulation_end_ns"] == 22000
    assert r["global"]["sum_ns"]["launch"] == 2000
    assert r == replay_with_artifacts(copy, trace=True)["report"]


def test_t0b_bad_model_and_resource_identity():
    with pytest.raises(ValueError):
        device([compute("bad", space={"block": 3})])
    with pytest.raises(ValueError):
        device([P("bad", (C("copy", 1, {"mem": 1001}),))])
    with pytest.raises(ValueError):
        device([compute("a", after=("b",)), compute("b", after=("a",))])
    doc = device([compute("a")]).document
    first = next(iter(doc["resources"].values()))
    first["capacity"] += 1
    with pytest.raises(ValueError):
        g.Model(doc).build(components())


def test_t1_t3l_170_workgroups_and_persistent_reservation():
    hw = H(170, {"block": 1}, {"alu": 1}, {"mem": 1000})
    out = run([P("persistent", (C("wait", 25000),), groups=20), compute("a", groups=170)], hw=hw)
    assert out["completed_ns"] == {"a": 20000, "persistent": 25000}
    assert out["peak_residents"] == 170
    assert sum(x["end_ns"] == 10000 for x in out["groups"]["a"]) == 150


def test_t3a_independent_dma_uses_no_slots():
    hw = H(2, {"block": 1}, {"alu": 1}, {"mem": 1000, "pcie": 100})
    plans = [
        P("a", (C("compute", 20000, {"mem": 2_000_000, "alu": 20000}),), groups=2),
        P("b", (C("transfer", 10000, {"mem": 1_000_000, "pcie": 1_000_000}),), dma=True),
    ]
    assert run(plans, hw=hw)["completed_ns"] == {"a": 20000, "b": 10000}


def test_t3b_freeze_recover_no_duplicate():
    read = C("read", 10000, {"mem": 10_000_000})
    out = run(
        [P("a", (read,)), P("dma", (read,), dma=True)],
        limits=[(5000, "mem", 0), (10000, "mem", 1000)],
    )
    assert out["completed_ns"] == {"a": 25000, "dma": 25000}
    assert out["peak_residents"] == 1


ONE = H(1, {"block": 2, "smem": 100, "reg": 256, "warp": 48}, {"alu": 1}, {"mem": 1000})


def test_t3c_independent_successor():
    out = run(
        [
            compute("a", 20, space={"smem": 96}),
            compute("b", 20, space={"smem": 96}),
            P("d", (C("transfer", 5000),), after=("a",), dma=True),
        ],
        hw=ONE,
    )
    assert out["completed_ns"] == {"a": 20000, "b": 40000, "d": 25000}


@pytest.mark.parametrize("cancel", [False, True])
def test_t3d_stalled_or_draining_retains_space(cancel):
    out = run(
        [
            P("a", (C("read", 20000, {"mem": 20_000_000}),), space={"smem": 96}),
            compute("b", 20, space={"smem": 96}),
            compute("child", after=("a",)),
        ],
        arrivals={"b": 6000},
        hw=ONE,
        limits=[(5000, "mem", 0), (15000, "mem", 1000)],
        cancels=[(7000, "a")] if cancel else [],
    )
    assert out["groups"]["a"][0]["end_ns"] == 30000
    assert out["groups"]["b"][0]["start_ns"] == 30000
    if cancel:
        assert out["completed_ns"] == {"b": 50000}
        assert out["groups"]["a"][0]["outcome"] == "DRAINED"
        assert set(out["cancelled"]) == {"a", "child"}


def test_t3e_backfill_vs_grid_order():
    plans = [
        P("a", (C("wait", 10000),), groups=2, space={"smem": 70, "reg": 40, "warp": 16}),
        P("b", (C("wait", 5000),), space={"smem": 20, "reg": 180, "warp": 16}),
    ]
    assert run(plans, hw=ONE, policy="backfill")["completed_ns"]["b"] == 5000
    assert run(plans, hw=ONE, policy="grid_order_leftover")["completed_ns"]["b"] == 15000


def test_t3f_no_fragment_pooling():
    out = run(
        [
            compute("a", space={"smem": 60}, domains=(0,)),
            compute("b", 20, space={"smem": 60}, domains=(1,)),
            compute("c", space={"smem": 70}),
        ],
        hw=H(2, ONE.space, ONE.local, ONE.shared),
    )
    assert out["groups"]["c"][0]["start_ns"] == 10000


@pytest.mark.parametrize("arrival,end", [(0, 40000), (10000, 30000)])
def test_t3g_shift_phase(arrival, end):
    read = C("read", 10000, {"mem": 10_000_000})
    plans = [P("a", (read, C("math", 20000, {"alu": 20000}))), P("b", (read,), dma=True)]
    assert run(plans, arrivals={"b": arrival})["completed_ns"]["a"] == end


@pytest.mark.parametrize("arrival,end", [(0, 20000), (5000, 15000)])
def test_t3h_i_k_domain_progress_and_local_release(arrival, end):
    plans = [
        compute("a", groups=2),
        compute("b", domains=(0,)),
        compute("d", 5, domains=(1,), space={"block": 2}),
    ]
    out = run(plans, arrivals={"b": arrival, "d": 1000})
    assert out["completed_ns"] == {"a": end, "b": 20000, "d": 15000}
    assert {x["domain"]: x["end_ns"] for x in out["groups"]["a"]} == {0: end, 1: 10000}


def test_t3j_latency_scenarios_are_explicit():
    plans = [
        P("l", (C("read", 10000, {"mem": 3_000_000}, latency_sensitive=True),)),
        P("bg", (C("read", 50000, {"mem": 30_000_000}),)),
    ]
    u = run(plans)
    assert u["completed_ns"]["l"] == 10000 and u["latency_unknown"] == ["l"]
    assert run(plans, latency_multiplier=2)["completed_ns"]["l"] == 20000


def test_t3m_no_sibling_share_in_cap():
    cost = C("read", 6250, {"mem": 5_000_000, "lsu": 5_000_000})
    hw = H(2, {"block": 1}, {"lsu": 800}, {"mem": 1000}, units={"lsu": "B/ns"})
    plan = [P("a", (cost,), groups=2)]
    assert run(plan, hw=hw)["completed_ns"]["a"] == 10000
    out = run(plan, hw=hw, limits=[(0, "d0_lsu", 250)])
    assert {x["domain"]: x["end_ns"] for x in out["groups"]["a"]} == {0: 20000, 1: F(20000, 3)}


def test_two_backends_equal_during_backfill():
    pytest.importorskip("simpy")
    model = device([compute("a", groups=2), compute("b", domains=(0,))], arrivals={"b": 5000})
    assert (
        replay(model)
        == replay_with_artifacts(model, scheduler=g.SimPyScheduler, trace=True)["report"]
    )


def test_physical_busy_time_retains_partial_work_without_success():
    m = device([compute("a", interruptible=True)], cancels=[(1500, "a")])
    r = replay(m)
    assert r["global"]["busy_ns"]["compute"] == 1500
    assert r["by_scope"]["gpu/scheduler"]["sum_ns"]["compute"] == 1500
    assert not r["actor_reports"]["gpu/scheduler"]["completed_ns"]
