"""Tests for colocation qos_controller@1 and SimGrid-style fault_profile@1."""

from fractions import Fraction
import importlib.util

import pytest

from infrarig import Model, SimPyScheduler
from infrarig.library import Workspace
from infrarig.library.blocks.cluster import fault_profile, qos_controller
from infrarig.library.blocks.comm import all_reduce
from infrarig.library.blocks.workloads import comm_driver
from infrarig.library.runner import replay_with_artifacts


def test_qos_controller_delayed_telemetry_suppress_and_restore(tmp_path):
    """Delayed LS telemetry triggers BE suppression (100->50->25) then hysteresis recovery."""
    w = Workspace()
    be_link = w.flow("be_nic", "B/ns", 100)
    drv = w.add("drv", comm_driver())
    be_op = w.add("be_op", all_reduce(be_link, ranks=2, algo="flat"))
    ctrl = w.add(
        "qos",
        qos_controller(
            be_link,
            source_id="koordlet",
            metric_key="ls_cpi_x100",
            interval_ns=10,
            horizon_ns=50,
            nominal_capacity=100,
            min_capacity=20,
            high_watermark=150,
            low_watermark=110,
            suppress_bps=5000,
            restore_bps=2500,
        ),
    )
    w.connect(drv["send"], be_op["work"])
    w.connect(be_op["done"], drv["done"])

    # Delayed telemetry:
    # t=10: no snapshot yet -> hold 100.
    # v1 (cpi=180) sampled at 5, delivered at 15 -> seen at t=20 (100->50) and t=30 (50->25).
    # v2 (cpi=100) sampled at 32, delivered at 35 -> seen at t=40 (25->50) and t=50 (50->75).
    w.observe("koordlet", "ls_cpi_x100", 180, sampled_at=5, delivered_at=15, version=1)
    w.observe("koordlet", "ls_cpi_x100", 100, sampled_at=32, delivered_at=35, version=2)

    w.send(0, ctrl["control"], "start")
    w.send(0, drv["arrive"], ("be_job", 3000))
    model = w.compile()

    path = tmp_path / "qos.json"
    model.save(path)
    reloaded = Model.load(path)
    assert reloaded.sha256 == model.sha256

    res = replay_with_artifacts(reloaded)
    rep = res["report"]["actor_reports"]["qos"]
    assert rep["suppress_events"] == 2
    assert rep["restore_events"] == 2
    assert rep["final_capacity"] == 75
    assert [(t["at_ns"], t["capacity"]) for t in rep["transitions"]] == [
        (Fraction(20), 50),
        (Fraction(30), 25),
        (Fraction(40), 50),
        (Fraction(50), 75),
    ]
    # Exact transferred bytes through t=50:
    # [0,20): 20*100 = 2000; [20,30): 10*50 = 500; [30,40): 10*25 = 250; [40,50): 10*50 = 500
    # Wait: 2000+500+250 = 2750 by t=40; remaining 250 B at 50 B/ns finishes at t = 45 ns!
    assert res["report"]["actor_reports"]["drv"]["completed_ns"]["be_job"] == Fraction(45)

    if importlib.util.find_spec("simpy") is not None:
        simpy_res = replay_with_artifacts(reloaded, scheduler=SimPyScheduler)
        assert simpy_res["result"].now == res["result"].now
        assert simpy_res["report"]["actor_reports"] == res["report"]["actor_reports"]


def test_fault_profile_degradation_outage_and_recovery():
    """SimGrid-style FaultProfile degrades link, stalls during outage (0 B/ns), then recovers."""
    w = Workspace()
    link = w.flow("ib", "B/ns", 100)
    drv = w.add("drv", comm_driver())
    op = w.add("op", all_reduce(link, ranks=2, algo="flat"))
    fp = w.add(
        "fault",
        fault_profile(
            link,
            schedule=[[10, 50], [20, 0], [30, 100]],
        ),
    )
    w.connect(drv["send"], op["work"])
    w.connect(op["done"], drv["done"])
    w.send(0, fp["arm"], "arm")
    w.send(0, drv["arrive"], ("job", 2000))

    # [0,10): 10*100 = 1000 B (rem 1000)
    # [10,20): 10*50 = 500 B (rem 500)
    # [20,30): 0 B (outage stall, rem 500)
    # [30,35): 5*100 = 500 B -> finishes at exactly t = 35 ns!
    model = w.compile()
    res = replay_with_artifacts(model)
    assert res["report"]["actor_reports"]["drv"]["completed_ns"]["job"] == Fraction(35)
    assert res["report"]["actor_reports"]["fault"]["final_capacity"] == 100
    if importlib.util.find_spec("simpy") is not None:
        assert replay_with_artifacts(model, scheduler=SimPyScheduler)["result"].now == Fraction(35)


def test_cluster_control_rejects_invalid_params():
    w = Workspace()
    link = w.flow("ib", "B/ns", 100)
    w.add("bad_fault", fault_profile(link, schedule=[[20, 50], [10, 100]]))
    with pytest.raises(ValueError):
        w.compile()
