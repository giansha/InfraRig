"""Optional TileSight provider for aligned single-N-strip grouped products.

Mathematical Model:
    One WorkRun per output tile. Set effective M fractions for A, MMA,
    cast and C. Charge full 2*bM*N*K issue FLOPs. The upstream B[k,n]
    projection cannot distinguish experts on a flattened M axis. Rebind
    each group's B to a cold strip or an L2 hit according to matmul.strips.
    Reprice one isolated domain per distinct traffic context, preserving
    per-iteration A/C traffic and K loop counts. DES owns sibling sharing.
Reference(s):
    TileSight 75428c41 gemm_program, WorkUnits, TrafficAssumption;
    ARCHITECTURE_V02A.md section 7 and T4 G1-G5.
Applicability:
    H200 preset, calibrated, FP16 inputs and outputs, FP32 accumulation,
    full K tiles, one resident per domain, one B strip per expert.
Simplifications & Omissions:
    Cold or warm B is a serial scenario. No cross-expert alias, concurrent
    replacement, persistent CTA, shared activation reuse or dynamic repricing.
    Full grid native B traffic is diagnostic only. Cast is outside MMA FLOPs.
"""

from dataclasses import asdict, replace
from .analytical import HardwareSpec, ExecutionPlan, KernelCost, seconds_to_ns
from .matmul import strips
from .tile_backend import _details, _shared, _ns_rate, _services, _single_access
from infrarig.components.device.plans import integer


def grouped(task, arch, *, tile=(64, 64, 64), cache=0, order=None, launch_ns=0):
    """Return materialized phases and native diagnostics without serializing TileSight objects."""
    import tilesight as ts
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.modeling.program.contract import WorkGroup, WorkUnits, WorkRun
    from tilesight.modeling.program.examples import gemm_program

    bm, bn, bk = map(integer, tile)
    k = task.products[0].k
    if (
        not isinstance(arch, H200_SXM)
        or task.dtype != "fp16"
        or task.accumulator != "fp32"
        or k % bk
        or any(p.n != bn for p in task.products)
    ):
        raise ValueError("need H200 FP16/FP32, single N strip and aligned K")
    rows = list(strips(task, bm, bn, cache=cache, order=order))
    opts = ts.Options(kernel_launch_s=0)
    ctx = ts.Context(residency_overrides={"main": 1})

    def solve(grid, context=ctx):
        r = ts.analyze(grid, arch, options=opts, context=context)
        if r.diagnostics.unsupported:
            raise ValueError(r.diagnostics.unsupported)
        return r

    def program(count):
        return gemm_program(count * bm, bn, k, bm, bn, bk)

    grid = program(len(rows))
    groups = tuple(
        (
            f"g{i}",
            WorkGroup(
                effective_fractions={
                    key: row.valid / bm for key in ("load_A", "mma", "store_C", "cast_C")
                }
            ),
        )
        for i, row in enumerate(rows)
    )
    units = WorkUnits(groups, tuple(WorkRun(g, 1) for g, _ in groups))
    launch = replace(grid.launches[0], work_units=units)
    full = solve(replace(grid, launches=(launch,)))
    sig = task.signature()
    peak = _ns_rate(arch.fp16_tensor_flops) / arch.sm_count
    hw = HardwareSpec(
        arch.sm_count,
        {"block": 1, "smem": int(arch.configurable_smem_capacity)},
        {"tensor": peak},
        _shared(arch),
        peaks={sig: peak},
        source=arch.core,
    )
    single = program(1)
    weight = "main/k/load_B"
    cold = _single_access(solve(single).ops[weight])
    if cold.ddr_read_bytes != bk * bn * 2:
        raise ValueError("unsupported cold strip traffic")
    traffic = {}
    for path, op in full.ops.items():
        if op.kind not in ("load", "store"):
            continue
        for group in op.cost_groups:
            key = group.key.work_group_id
            accesses = traffic.setdefault(key, {})
            value = group.traffic_per_execution
            if path in accesses and accesses[path] != value:
                raise ValueError("cannot collapse nonuniform within-tile traffic")
            accesses[path] = value
    costs = []
    memo = {}
    dispatch = []
    for (gid, _), row in zip(groups, rows, strict=True):
        native = traffic[gid]
        accesses = native | {weight: cold if row.miss else replace(cold, ddr_read_bytes=0.0)}
        key = tuple((path, repr(t)) for path, t in accesses.items())
        if key not in memo:
            isolated = solve(
                single,
                replace(
                    ctx,
                    traffic_assumptions={
                        path: ts.TrafficAssumption(t, "expert_strip")
                        for path, t in accesses.items()
                    },
                ),
            )
            body = isolated.launches["main"]
            service = _services(body.traffic_total)
            service["tensor"] = 2 * bm * bn * k
            solo = max(
                seconds_to_ns(body.kernel_body_s),
                *(v / (hw.shared | hw.local)[r] for r, v in service.items()),
            )
            memo[key] = (
                KernelCost("expert_gemm", solo, service, signature=sig),
                isolated.input_digest,
            )
        cost, digest = memo[key]
        costs.append((cost,))
        a = native["main/k/load_A"]
        dispatch.append(
            asdict(row)
            | dict(
                group=gid,
                isolated_digest=digest,
                a_payload=a.payload_read_bytes,
                a_transaction=a.l1_5_read_request_bytes,
                native_b_ddr=native[weight].ddr_read_bytes * k / bk,
            )
        )
    mma = full.ops["main/k/mma"]
    if mma.useful_flops != task.useful or mma.executed_flops != len(rows) * 2 * bm * bn * k:
        raise ValueError("MMA work mismatch")
    details = task.record() | dict(
        backend="tilesight",
        native_grid=_details(full, "main", arch, opts, ctx),
        hardware_digest=hw.digest,
        dispatch=dispatch,
        tile=list(tile),
        cache_strips=cache,
        executed_flops=int(mma.executed_flops),
        weight_ddr_bytes=sum(s.miss for s in rows) * 2 * bn * k,
    )
    return hw, ExecutionPlan(
        task.key,
        costs[0],
        len(rows),
        space={"smem": int(launch.storage_bytes()["smem"])},
        launch_ns=launch_ns,
        other_groups=tuple(costs[1:]),
        evidence="calibrated",
        details=details,
    )
