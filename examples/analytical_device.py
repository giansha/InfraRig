"""Two-domain user workspace with local backfill and an independent successor.

Mathematical Model:
    Each group has 10,000 units at one unit/ns alone. At 5 us B
    halves A0's speed. A1 releases at 10 us and D takes 5 us there.
Reference(s):
    ANALYTICAL_MODEL.md, T3i and T3k.
Applicability:
    Synthetic counterexample for deterministic per-domain fair sharing.
Simplifications & Omissions:
    No external memory traffic, hardware timing data or launch overhead.
"""

import argparse

from infrarig.library import Workspace, replay
from infrarig.library.analytical import HardwareSpec, ExecutionPlan, KernelCost, execution_device


def build(policy="backfill"):
    hw = HardwareSpec(domains=2, space={"block": 2}, local={"matrix": 1}, shared={})
    body = KernelCost("compute", 10000, {"matrix": 10000})
    plans = [
        ExecutionPlan("A", (body,), groups=2),
        ExecutionPlan("B", (body,), domains=(0,)),
        ExecutionPlan(
            "D", (KernelCost("tail", 5000, {"matrix": 5000}),), space={"block": 2}, domains=(1,)
        ),
    ]
    w = Workspace()
    device = w.add("gpu", execution_device(hw, plans, policy=policy))
    for t, key in [(0, "A"), (5000, "B"), (6000, "D")]:
        w.send(t, device["submit"], key)
    return w.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-model")
    args = parser.parse_args()
    graph = build()
    if args.save_model:
        graph.save(args.save_model)
    report = replay(graph)["actor_reports"]["gpu/scheduler"]
    for key, groups in report["groups"].items():
        for g in groups:
            print(
                key, g["index"], "domain", g["domain"], "start/end ns", g["start_ns"], g["end_ns"]
            )
