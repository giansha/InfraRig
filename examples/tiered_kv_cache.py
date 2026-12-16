"""Standalone tiered KV/weight cache user workspace comparing write_through, write_back and none."""

import argparse
from pathlib import Path

from infrarig.library import Workspace, replay
from infrarig.library.blocks import cache_driver, tiered_cache


def build(*, write_policy: str = "write_through", evict_overhead_ns: int = 0):
    w = Workspace(
        stages=["restore_setup", "restore", "evict_setup", "writeback", "write_through"],
        overlap=["restore", "write_through"],
    )
    l1 = w.pool("gpu_vram", "page", 4)
    l2 = w.pool("host_dram", "page", 12)
    h2d = w.flow("pcie_h2d", "B/ns", 32)
    d2h = w.flow("pcie_d2h", "B/ns", 32)

    drv = w.add("driver", cache_driver())
    cache = w.add(
        "hicache",
        tiered_cache(
            l1,
            l2,
            h2d,
            evict_link=d2h,
            write_policy=write_policy,
            restore_overhead_ns=50,
            evict_overhead_ns=evict_overhead_ns,
        ),
        scope="node0",
    )
    w.connect(drv["request"], cache["request"])
    w.connect(cache["result"], drv["result"])

    # Multi-turn prefix reuse trace: populate p0/p1, evict via p2/p3, then concurrently restore p0/p1.
    ops = [
        (0, ["put0", "put", "prefix_a", 2, 6400]),
        (0, ["put1", "put", "prefix_b", 2, 6400]),
        (500, ["put2", "put", "prefix_c", 2, 6400]),
        (501, ["put3", "put", "prefix_d", 2, 6400]),
        (1200, ["get0", "get", "prefix_a", 2, 6400]),
        (1200, ["get1", "get", "prefix_b", 2, 6400]),
    ]
    for at_ns, payload in ops:
        w.send(at_ns, drv["arrive"], payload)
    return w.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("none", "write_through", "write_back"))
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    runs = (
        [(args.policy, 200 if args.policy == "write_back" else 0)]
        if args.policy
        else [("none", 0), ("write_through", 0), ("write_back", 0), ("write_back", 200)]
    )
    for policy, overhead in runs:
        model = build(write_policy=policy, evict_overhead_ns=overhead)
        if args.save_model and len(runs) == 1:
            model.save(args.save_model)
        out = replay(model)
        creport = out["actor_reports"]["hicache"]
        done = out["actor_reports"]["driver"]["completed"]
        label = f"{policy}+ov{overhead}" if overhead else policy
        print(
            f"{label:18s} end_ns={float(out['simulation_end_ns']):7.1f} "
            f"get0={done['get0']['outcome']:10s}@{float(done['get0']['completed_ns']):6.1f} "
            f"restores={creport['l2_restores']} wb={creport['writebacks']} wt={creport['write_throughs']}"
        )


if __name__ == "__main__":
    main()
