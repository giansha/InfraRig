"""Optional TileSight adapter for closed launches and uniform domain shards.

Mathematical Model:
    Each sequential launch pays body_s once plus the explicit launch/host/gap
    allowance once. DDR service is read+write bytes, already inclusive of
    writebacks. In warm-read scenarios only the selected DDR reads go to
    zero. For a homogeneous tiled GEMM, measure traffic on the full traversal,
    bind those per-execution accesses into a one-output-tile solve and let
    the DES arbitrate sibling DDR and L2 requests. Local tensor work counts
    2*m*n*k FLOPs per output tile, with one resident group per domain.
Reference(s):
    TileSight 75428c41 (program.analysis, generic_oracle and cache_binding),
    ARCHITECTURE_V02A.md sections 4 and 7. The adapter imports TileSight
    lazily, so materialized records need no external solver to replay.
Applicability:
    Mode A single closed launch at a time, or mode B dense full tiles with
    no per-domain variation and explicit reference capability. All rates
    at the public InfraRig boundary use ns, TileSight uses seconds.
Simplifications & Omissions:
    Warm reads are overrides, not inferred residency. Internal port service
    remains in the body. No generic decomposition of arbitrary fused kernels,
    calibration recovery from a digest, or inference of vendor dispatch.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import json

from .analytical import ComputeSignature, ExecutionPlan, HardwareSpec, KernelCost, seconds_to_ns
from infrarig.components.device.plans import integer, number, quantity

REFERENCE_REVISION = "75428c41b7a1127497151a3db4316a1223d342cf"


def _ns_rate(rate):
    return quantity(str(rate), positive=True) / 10**9


def _services(traffic):
    ddr = traffic.value_sum("ddr_read_bytes", "ddr_write_bytes")
    l2 = traffic.value("l2_request_bytes")
    if ddr is None or l2 is None:
        raise ValueError("missing device or L2 traffic")
    return {key: Fraction(str(value)) for key, value in (("memory", ddr), ("l2", l2)) if value}


def _shared(arch):
    if not 1e6 <= getattr(arch, "max_freq", 0) <= 1e11:
        raise ValueError("GPU profile requires max_freq in Hz (1 MHz to 100 GHz sanity range)")
    if arch.core == "RTX5090" and arch.l2_bandwidth > 1e20:
        raise ValueError("audit RTX5090 L2 bandwidth units before analysis")
    return {"memory": _ns_rate(arch.ddr_bandwidth), "l2": _ns_rate(arch.l2_bandwidth)}


def _single_access(op):
    first = op.cost_groups[0].traffic_per_execution
    if any(group.traffic_per_execution != first for group in op.cost_groups):
        raise ValueError(f"{op.path} needs separate costs for distinct access groups")
    return first


def _details(result, key, arch, options, context):
    launch = result.launches[key]
    ops = [op for op in result.ops.values() if op.launch == key]
    if result.diagnostics.unsupported:
        raise ValueError(result.diagnostics.unsupported)
    return dict(
        backend="tilesight",
        reference_revision=REFERENCE_REVISION,
        backend_path_version=dict(result.diagnostics.provenance).get("model_version"),
        input_digest=result.input_digest,
        workload_digest=result.program_workload_digest,
        arch=arch.core,
        options=options.canonical(),
        search_config=asdict(options.search_config),
        context=context.canonical(),
        latency_entries=[asdict(row) for row in context.latency_table.entries],
        traffic=launch.traffic_total.to_dict(),
        useful_flops=sum(o.useful_flops for o in ops),
        executed_flops=sum(o.executed_flops for o in ops),
        diagnostics=result.diagnostics.to_dict(),
        launch_body_ns=number(seconds_to_ns(launch.kernel_body_s)),
        body_seconds=launch.kernel_body_s,
        residency_source=launch.residency_source,
        waves=launch.waves,
        work_units=launch.work_units,
        ii=[
            group.ii.to_dict()
            for region in result.regions.values()
            if region.path.startswith(key + "/")
            for group in region.groups
            if group.ii is not None
        ],
    )


def materialize(
    program, arch, *, options=None, context=None, warm_reads=(), evidence="calibrated", memo=None
):
    """Return (hardware, sequential plans) for mode A. See module assumptions.

    warm_reads contains full access paths. Explicit memory and L2 traffic
    can contend with DMA. The single placement excludes concurrent kernels.
    """
    import tilesight as ts

    options = options or ts.Options()
    context = context or ts.Context()
    if context.clock_overrides:
        raise ValueError("bind effective clocks in the hardware profile")
    hw = HardwareSpec(1, {"block": 1}, {}, _shared(arch), source=arch.core)
    warm_reads = tuple(warm_reads)
    if memo is not None:
        from tilesight.modeling.program.generic_oracle import ArchView

        raw = json.dumps(
            [
                REFERENCE_REVISION,
                ts.program_to_snapshot(program),
                ArchView.digest_of(arch),
                options.canonical(),
                asdict(options.search_config),
                context.canonical(),
                warm_reads,
                evidence,
            ],
            sort_keys=True,
            allow_nan=False,
        )
        digest = hashlib.sha256(raw.encode()).hexdigest()
        if digest in memo:
            return hw, tuple(ExecutionPlan.load(p) for p in json.loads(memo[digest]))
    result = ts.analyze(program, arch, options=options, context=context)
    if warm_reads:
        overrides = dict(context.traffic_assumptions)
        for path in warm_reads:
            if path not in result.ops or result.ops[path].kind != "load":
                raise ValueError(f"expected a load path: {path!r}")
            request = _single_access(result.ops[path])
            if not request.ddr_read_bytes or not request.l2_read_request_bytes:
                raise ValueError("warm scenario needs a priced external read via L2")
            overrides[path] = ts.TrafficAssumption(
                replace(request, ddr_read_bytes=0.0), "warm_read_scenario", 1.0
            )
        context = replace(context, traffic_assumptions=overrides)
        result = ts.analyze(program, arch, options=options, context=context)
    plans = []
    for k, launch in result.launches.items():
        overhead = launch.launch_overhead_s + launch.host_dispatch_s + result.program.gap_before(k)
        cost = KernelCost(
            "compute", seconds_to_ns(launch.kernel_body_s), _services(launch.traffic_total)
        )
        plans.append(
            ExecutionPlan(
                k,
                (cost,),
                after=(plans[-1].key,) if plans else (),
                launch_ns=seconds_to_ns(overhead),
                evidence=evidence,
                details=_details(result, k, arch, options, context)
                | {"mode": "closed_launch", "hardware_digest": hw.digest},
            )
        )
    if memo is not None:
        memo[digest] = json.dumps([p.record() for p in plans], sort_keys=True, allow_nan=False)
        return hw, tuple(ExecutionPlan.load(p) for p in json.loads(memo[digest]))
    return hw, tuple(plans)


def tiled_gemm(
    arch, *, key, shape, tile, stages=3, signature=None, peak=None, evidence="calibrated"
):
    """Price uniform full tiles twice. peak is an explicit device-wide FLOP/ns override."""
    import tilesight as ts
    from tilesight.modeling.program.examples import gemm_program
    from tilesight.modeling.ops.throughput import ThroughputFallbackPolicy

    shared = _shared(arch)
    m, n, k = map(integer, shape)
    bm, bn, bk = map(integer, tile)
    if m % bm or n % bn or k % bk:
        raise ValueError("partial tile needs separate groups")
    sig = signature or ComputeSignature("tensor", "mma", "fp16", "fp16", "fp32", "fp16")
    if (
        sig.engine != "tensor"
        or sig.op != "mma"
        or sig.sparsity != "dense"
        or sig.scaling != "none"
        or sig.operand_a not in ("fp16", "bf16")
        or sig.operand_a != sig.operand_b
        or sig.output != sig.operand_a
        or sig.accumulator not in ("fp16", "fp32")
    ):
        raise ValueError("unsupported full-tile signature")
    if peak is None and (
        sig.operand_a != "fp16" or sig.accumulator != "fp32" or arch.core.startswith("RTX")
    ):
        raise ValueError("explicit peak required for this signature or SKU")
    rate = _ns_rate(arch.fp16_tensor_flops) if peak is None else quantity(peak, positive=True)
    opt = ts.Options(
        kernel_launch_s=0,
        throughput_fallback=ThroughputFallbackPolicy(
            explicit_capacities=((f"tensor.{sig.operand_a}.mma", float(rate * 10**9)),)
        ),
    )
    ctx = ts.Context(residency_overrides={"main": 1})

    def make(rows, cols):
        return gemm_program(
            rows,
            cols,
            k,
            bm,
            bn,
            bk,
            stages=integer(stages),
            dtype=sig.operand_a,
            accumulation_dtype=sig.accumulator,
        )

    grid = make(m, n)
    full = ts.analyze(grid, arch, options=opt, context=ctx)
    accesses = {
        path: ts.TrafficAssumption(_single_access(op), "full_grid_per_execution")
        for path, op in full.ops.items()
        if op.kind in ("load", "store")
    }
    single = ts.analyze(
        make(bm, bn), arch, options=opt, context=replace(ctx, traffic_assumptions=accesses)
    )
    if single.diagnostics.unsupported:
        raise ValueError(single.diagnostics.unsupported)
    service = _services(single.launches["main"].traffic_total)
    service["tensor"] = 2 * bm * bn * k
    time = seconds_to_ns(single.launches["main"].kernel_body_s)
    hw = HardwareSpec(
        arch.sm_count,
        {"block": 1, "smem": int(arch.configurable_smem_capacity)},
        {"tensor": rate / arch.sm_count},
        shared,
        peaks={sig: rate / arch.sm_count},
        source=arch.core,
    )
    space = {"smem": int(grid.launches[0].storage_bytes()["smem"])}
    info = _details(full, "main", arch, opt, ctx)
    info.update(
        mode="uniform_shards",
        hardware_digest=hw.digest,
        shape=list(shape),
        tile=list(tile),
        stages=stages,
        isolation_digest=single.input_digest,
        isolation_body_s=single.launches["main"].kernel_body_s,
    )
    return hw, ExecutionPlan(
        key,
        (KernelCost("compute", time, service, signature=sig),),
        groups=full.launches["main"].work_units,
        space=space,
        evidence=evidence,
        details=info,
    )


def mma_proxy(key, items, peaks):
    """Build a pricing-only ReduceOp carrier for (signature, FMA count) pairs.

    Input peaks are device FLOP/ns. Each FMA contributes two semantic and
    issue FLOPs. This proxy tests mixed-rate accounting, not data layout.
    """
    import tilesight as ts
    from tilesight.modeling.ops.schema import (
        ReduceOpSpec,
        ReductionAxisSpec,
        ScalarWorkSpec,
        TensorOperandSpec,
        TensorResultSpec,
    )
    from tilesight.modeling.ops.throughput import ThroughputFallbackPolicy

    work = []
    caps = {}
    for sig, count in items:
        if sig.engine != "tensor" or sig.op != "mma" or sig.sparsity != "dense" or sig not in peaks:
            raise ValueError("unsupported MMA proxy")
        label = (
            "mma_" + hashlib.sha256(json.dumps(asdict(sig), sort_keys=True).encode()).hexdigest()
        )
        caps[f"tensor.uint8.{label}"] = float(quantity(peaks[sig], positive=True) * 10**9)
        work.append(
            ScalarWorkSpec(label, integer(count), "tensor", "uint8", 2.0, 2.0, attrs=asdict(sig))
        )
    spec = ReduceOpSpec(
        key,
        (TensorOperandSpec("input", (1,)),),
        TensorResultSpec("output", (1,)),
        (ReductionAxisSpec(0, 1, 1, ("input",)),),
        work=tuple(work),
    )
    return ts.Compute(key, spec, engine="tensor"), ThroughputFallbackPolicy(
        explicit_capacities=tuple(caps.items())
    )
