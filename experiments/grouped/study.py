"""T4 CPU-only experiments. All topology and placement decisions live here.

Mathematical Model:
    One 64x64 FP16 projection per active expert, M from routed assignments.
    Runtime lookup is exact. Discover missing projections by deterministic
    replay with an expanded table. For a portability control use local vector
    unpack (K*N conversions), matrix and DMA phases in series per group.
Reference(s):
    ARCHITECTURE_V02A.md T4, examples.moe_ep and library.matmul.
Applicability:
    Synthetic fixed traffic, one rank-local device per node slot. Full barriers.
Simplifications & Omissions:
    Restart on new shape, not incremental execution. Synthetic NPU is a
    portability check with FP16 data and vector staging; no vendor validation.
"""

from dataclasses import replace
from time import perf_counter
import tracemalloc
import json
from examples.moe_ep import assemble
from infrarig.components.device.routed import Unpriced
from infrarig.library import GPU, NPU, NodeSpec, TokenBatch, replay
from infrarig.library.analytical import HardwareSpec, KernelCost, routed_device
from infrarig.library.matmul import Matmul, GroupedMatmul, analytical, materialize


def task(key, loads, n=64, k=64):
    return GroupedMatmul(key, tuple(Matmul(e, m, n, k) for e, m in loads if m))


def provider(t, kind):
    if kind == "tilesight":
        from tilesight.arch.h200_sxm import H200_SXM
        from infrarig.library.tile_grouped import grouped

        return grouped(t, H200_SXM().set_to_microbench(), cache=1)
    if kind not in ("native", "python", "npu"):
        raise ValueError("unknown provider")
    sig = t.signature("matrix")
    hw = HardwareSpec(
        4,
        {"block": 1, "scratch": 32768},
        {"matrix": 1024, "vector": 64},
        {"memory": 256, "dma": 128},
        {sig: 1024},
        units={"vector": "element/ns"},
    )
    plan = analytical(t, hw, tile=(64, 64), engine="matrix", cache=1, space={"scratch": 24576})
    if kind == "native":
        return hw, plan
    rows = []
    for i in range(plan.groups):
        c = plan.costs(i)[0]
        b = c.service["memory"]
        if kind == "python":
            rows.append((replace(c, solo_ns=c.solo_ns + 10),))
        else:
            rows.append(
                (
                    KernelCost("load", (b - 8192) / 128, {"dma": b - 8192, "memory": b - 8192}),
                    KernelCost("unpack", 64, {"vector": 4096}),
                    hw.roofline("expert_gemm", sig, 524288),
                    KernelCost("store", 64, {"dma": 8192, "memory": 8192}),
                )
            )
    return hw, replace(
        plan, phases=rows[0], other_groups=tuple(rows[1:]), details=plan.details | {"backend": kind}
    )


def ep(kind="native", *, hot=(2, 6), tables=None, discover=True):
    """A user-owned four-rank graph. Capture discovered rows into a replayable Model."""
    tables = {} if tables is None else tables
    hw, _ = provider(task("sample", [(0, 64)]), kind)
    device = (
        NPU(cube=4096, vector=256, memory=256)
        if kind == "npu"
        else GPU(compute=100000, memory=int(hw.shared["memory"]))
    )
    machine = NodeSpec(devices=(device,) * 2, local=400, tx=50, rx=50, host=4)

    def projection(rank, dev):
        return routed_device(hw, rank, tables.get(rank, {}), shared={"memory": dev.memory()})

    while True:
        model = assemble(
            [machine, machine],
            fabric=80,
            placement=(0, 1, 2, 3) * 2,
            top_k=2,
            batches=[TokenBatch("b0", (64, 64, 64, 64), 128)],
            flops_per_token=8192,
            weight_bytes=8192,
            hot=hot,
            projection=projection,
        )
        if not discover:
            return model
        try:
            replay(model)
            return model
        except Unpriced as missing:
            t = task("projection_" + missing.batch, missing.loads)
            _, plan = materialize(t, lambda x: provider(x, kind))
            tables.setdefault(missing.rank, {})[missing.batch] = (missing.width, plan)


def probes():
    """G1-G4. G5 additionally runs the independent T3m oracle in the integration suite."""
    from tilesight.arch.h200_sxm import H200_SXM
    from infrarig.library.tile_grouped import grouped

    arch = H200_SXM().set_to_microbench()
    for rows, order in [
        ((64,) * 4, None),
        ((253, 1, 1, 1), None),
        ((253, 1, 1, 1), (0, 4, 1, 5, 2, 6, 3)),
    ]:
        t = task("probe", enumerate(rows), k=128)
        hw, p = grouped(t, arch, cache=1, order=order)
        d = p.details
        yield dict(
            rows=rows,
            groups=p.groups,
            order=[s["expert"] for s in d["dispatch"]],
            native_ddr=sum(s["native_b_ddr"] for s in d["dispatch"]),
            lru_ddr=d["weight_ddr_bytes"],
            useful=t.useful,
            executed=d["executed_flops"],
            per_group=[
                dict(
                    valid=s["valid"],
                    a_payload=s["a_payload"],
                    a_transaction=s["a_transaction"],
                    distance=s["distance"],
                    solo_ns=float(p.costs(i)[0].solo_ns),
                    memory=int(p.costs(i)[0].service["memory"]),
                )
                for i, s in enumerate(d["dispatch"])
            ],
        )


def measure(kind):
    tracemalloc.start()
    start = perf_counter()
    model = ep(kind)
    solve = perf_counter() - start
    from infrarig.library.runner import replay_with_artifacts

    r = replay_with_artifacts(model)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(
        provider=kind,
        wall_ns=float(r["result"].now),
        deliveries=len(r["result"].deliveries),
        build_including_discovery_s=solve,
        peak_python_bytes=peak,
        sha256=model.sha256,
    )


if __name__ == "__main__":
    import sys

    optional = "--tilesight" in sys.argv
    print(
        json.dumps(
            dict(
                probes=list(probes()) if optional else [],
                ep=[
                    measure(k)
                    for k in (["native", "python", "npu"] + (["tilesight"] if optional else []))
                ],
            ),
            indent=2,
        )
    )
