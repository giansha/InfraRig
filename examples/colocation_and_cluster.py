"""Direction C example: NONLINEAR incast, 2D hier_collective, QoS suppression & fault recovery.

Mathematical Model:
    Combines four Direction C cluster & colocation primitives in one deterministic Schema v1 JSON
    workspace:
    1. ``ResourcePolicy(sharing='nonlinear')`` on shared inter-node IB fabric (degrading aggregate
       effective bandwidth from 100% at k=1 to 80% at k=2 concurrent flows).
    2. ``hier_collective@1`` 2D NVLink + IB AllReduce (8x4 ranks) comparing ``chunks=1`` vs
       pipelined ``chunks=4``.
    3. ``fault_profile@1`` injecting a mid-transfer IB link brownout and outage/recovery window.
    4. ``qos_controller@1`` polling delayed LS telemetry Snapshots to suppress colocated BE traffic.

Reference(s):
    - SimGrid ``NONLINEAR`` / ``FATPIPE`` / ``Profile`` models.
    - ASTRA-sim 2.0 2D hierarchical collective decomposition.
    - Alibaba Koordinator / C-Koordinator delayed-telemetry BE suppression loop.
    - InfraRig ``docs/zh/SIMULATOR_SURVEY.md`` & ``ROADMAP.md`` v0.5.

Applicability:
    Standalone zero-GPU example runnable via ``python -m examples.colocation_and_cluster``.

Simplifications & Omissions:
    Synthetic bandwidths (NVLink 400 B/ns, IB 50 B/ns) and synthetic LS telemetry timeline used
    solely to illustrate causal interactions, not calibrated to a specific production cluster.
"""

from __future__ import annotations

import json

from infrarig.library import Workspace
from infrarig.library.blocks.cluster import fault_profile, qos_controller
from infrarig.library.blocks.comm import all_reduce, hier_collective
from infrarig.library.blocks.workloads import comm_driver
from infrarig.library.runner import replay_with_artifacts


def run_hier_comparison(size_bytes: int = 32_000_000) -> dict:
    """Compare 2D AllReduce (8x4) under chunks=1 vs chunks=4, and under IB brownout fault."""
    out = {}
    for label, chunks, schedule in (
        ("chunks_1_healthy", 1, None),
        ("chunks_4_healthy", 4, None),
        ("chunks_4_brownout_fault", 4, [[20_000, 25], [45_000, 0], [55_000, 50]]),
    ):
        w = Workspace(metadata={"scenario": label})
        nvlink = w.flow("nvlink", "B/ns", 400)
        ib = w.flow(
            "ib",
            "B/ns",
            50,
            sharing="nonlinear",
            concurrency_curve=((1, 1), (2, "4/5"), (4, "7/10")),
        )
        drv = w.add("drv", comm_driver())
        hc = w.add(
            "ar2d",
            hier_collective(
                nvlink,
                ib,
                collective="all_reduce",
                intra_ranks=8,
                inter_ranks=4,
                chunks=chunks,
                alpha_intra_ns=1_000,
                alpha_inter_ns=5_000,
            ),
        )
        w.connect(drv["send"], hc["work"])
        w.connect(hc["done"], drv["done"])
        w.send(0, drv["arrive"], ("ar", size_bytes))
        if schedule is not None:
            fp = w.add("fault", fault_profile(ib, schedule=schedule))
            w.send(0, fp["arm"], "arm")
        res = replay_with_artifacts(w.compile())
        out[label] = {
            "completed_ns": float(res["report"]["actor_reports"]["drv"]["completed_ns"]["ar"]),
        }
    return out


def run_colocation_qos() -> dict:
    """Demonstrate delayed-telemetry QoS suppression throttling BE bandwidth during an LS spike."""
    w = Workspace(metadata={"scenario": "colocation_qos_suppression"})
    be_link = w.flow("be_nic", "B/ns", 100)
    drv = w.add("drv", comm_driver())
    be = w.add("be_xfer", all_reduce(be_link, ranks=2, algo="flat"))
    ctrl = w.add(
        "qos",
        qos_controller(
            be_link,
            source_id="koordlet",
            metric_key="ls_cpi_x100",
            interval_ns=1_000,
            horizon_ns=6_000,
            nominal_capacity=100,
            min_capacity=25,
            high_watermark=150,
            low_watermark=110,
            suppress_bps=5000,
            restore_bps=2500,
        ),
    )
    w.connect(drv["send"], be["work"])
    w.connect(be["done"], drv["done"])
    w.observe("koordlet", "ls_cpi_x100", 185, sampled_at=500, delivered_at=1_500, version=1)
    w.observe("koordlet", "ls_cpi_x100", 102, sampled_at=3_200, delivered_at=3_500, version=2)
    w.send(0, ctrl["control"], "start")
    w.send(0, drv["arrive"], ("be_batch", 400_000))
    res = replay_with_artifacts(w.compile())
    return {
        "be_completed_ns": float(res["report"]["actor_reports"]["drv"]["completed_ns"]["be_batch"]),
        "qos": {
            k: v for k, v in res["report"]["actor_reports"]["qos"].items() if k != "transitions"
        },
        "transitions": [
            {"at_ns": float(t["at_ns"]), "capacity": t["capacity"], "observed": t["observed"]}
            for t in res["report"]["actor_reports"]["qos"]["transitions"]
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "hier_collective_2d": run_hier_comparison(),
                "colocation_qos": run_colocation_qos(),
            },
            indent=2,
        )
    )
