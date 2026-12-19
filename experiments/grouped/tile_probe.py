"""Isolate what the pinned TileSight cost binder knows about a T6-like step.

Mathematical Model:
    One K=16 step on an 8x16 output block stages 4*16*(8+16) bytes
    and issues 8*16*16 CUDA FMA instructions (4096 semantic FLOPs).
    A single actor serializes load, sync, dot and sync. Injecting a
    completion delay d into the load and both syncs adds 3*d.
    A separate synthetic 16-iteration pipeline has independent load and
    compute actors with 40 ns and 60 ns explicit completion times. One
    versus two slots restricts how many iterations can overlap.
Reference(s):
    TileSight 75428c41 program/generic_oracle.py and benchmark.cu.
Applicability:
    One synthetic work unit, stock RTX4090 profile, assume-miss traffic.
    The purpose is to check propagation of explicit delays in a private IR.
    Pipeline latencies and separate actors are hypothetical control inputs.
Simplifications & Omissions:
    No claim of 4070 or 5090 D timing. The probe omits stores, the shared
    operand reads, other CTAs, and actual SASS dependencies. It never
    participates in T6 forecast.py. The independent-actor pipeline is
    not the single-CTA T6 implementation and does not infer its schedule.
"""

import json


def probe(extra_ns=None):
    import tilesight as ts
    from tilesight.arch.rtx4090 import RTX4090
    from tilesight.modeling.ops.schema import (
        ReduceOpSpec,
        ReductionAxisSpec,
        ScalarWorkSpec,
        TensorOperandSpec,
        TensorResultSpec,
    )

    extra = None if extra_ns is None else extra_ns * 1e-9
    dot = ts.Compute(
        "dot",
        ReduceOpSpec(
            "dot",
            (TensorOperandSpec("src", (1,)),),
            TensorResultSpec("dst", (1,)),
            (ReductionAxisSpec(0, 1, 1, ("src",)),),
            work=(
                ScalarWorkSpec(
                    "fma", 2048, "cuda", "fp32", 2, 1, attrs={"issue_unit": "cuda_instruction"}
                ),
            ),
        ),
        engine="cuda",
    )
    load = ts.Load("load", "global", "smem", engine="ldst", bytes=1536, latency_extra_s=extra)
    body = ts.Sequence(
        (
            load,
            ts.Sync("sync1", latency_extra_s=extra),
            dot,
            ts.Sync("sync2", latency_extra_s=extra),
        )
    )
    result = ts.analyze(
        ts.Program(launches=(ts.Launch("main", body, (ts.WorkAxis("x", 1),)),)),
        RTX4090(),
        options=ts.Options(kernel_launch_s=0, missing_traffic_policy="assume_miss"),
    )
    return dict(
        body_ns=result.launches["main"].kernel_body_s * 1e9,
        ops={
            key: dict(
                ns=op.cost_groups[0].completion_latency_s * 1e9,
                extra_source=dict(op.cost_groups[0].provenance)["latency_extra_source"],
            )
            for key, op in result.ops.items()
        },
    )


def pipeline_probe(slots):
    """Demonstrate an explicit loop and buffer-lifetime constraint using fixed costs."""
    import tilesight as ts
    from tilesight.arch.rtx4090 import RTX4090
    from tilesight.modeling.ir import ResourceTiming, Timing
    from tilesight.modeling.ops.schema import GemmOpSpec

    load = ts.Load(
        "load",
        "global",
        "smem",
        "tma",
        bytes=1024,
        actor="producer",
        writes=("buf",),
        timing=Timing(40e-9, (ResourceTiming("tma", 10e-9),)),
    )
    compute = ts.Compute(
        "compute",
        GemmOpSpec(m=8, n=8, k=8, compute_dtype="fp16"),
        actor="consumer",
        reads=("buf",),
        timing=Timing(60e-9, (ResourceTiming("tensor", 10e-9),)),
    )
    body = ts.Pipeline(
        actors=(ts.Actor("producer", (load,)), ts.Actor("consumer", (compute,))),
        buffers=(ts.Buffer("buf", "smem", (8,), "fp16", slots=slots),),
        buffer_slots=(ts.BufferSlots("buf", ts.start(load), ts.done(compute), slots),),
    )
    program = ts.Program(
        (
            ts.Launch(
                "main", ts.Loop("k", 16, body, boundary_anchor_op="compute"), (ts.WorkAxis("i", 1),)
            ),
        )
    )
    result = ts.analyze(
        program,
        RTX4090(),
        options=ts.Options(
            cache="none",
            ii_mode="periodic_best",
            boundary_policy="finite_witness",
            kernel_launch_s=0,
            missing_traffic_policy="assume_miss",
        ),
    )
    return dict(
        slots=slots,
        body_ns=result.launches["main"].kernel_body_s * 1e9,
        selected_ii_ns=result.regions["main/k"].groups[0].ii.selected_ii_s * 1e9,
        ops={name: op.count for name, op in result.ops.items()},
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(serial=[probe(), probe(10)], pipeline=[pipeline_probe(1), pipeline_probe(2)]),
            indent=2,
        )
    )
