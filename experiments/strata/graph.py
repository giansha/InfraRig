"""Map a calibrated workload onto stock library blocks. No simulation callbacks."""

from fractions import Fraction

from infrarig.analysis import summarize
from infrarig.library import components, paired_windows


def ns(value):
    return int(value) if value == int(value) else str(value)


def assemble(rows, costs, residual):
    """Assemble Strata MoE v1 workload as sequential ``paired_windows@1`` blocks on standard catalog.

    Mathematical Model:
        Translates each layer ``i`` into alternating demand and prefetch window tuples sharing one
        ``h2d`` flow resource (``capacity = bytes_per_ns``):
        - ``demand`` leg: ``(host_per_copy['demand'] * d_i, copy_bytes * d_i, 0)``.
        - ``prefetch`` leg: ``(host_per_copy['prefetch'] * p_i, copy_bytes * p_i, compute_per_layer)``.
        Refine the ``prefetch`` worker via ``refine(..., {'post_submit_compute'|'launch_gaps'}, ...)``
        to shift compute segments after host prepare while conserving total work.

    Reference(s):
        ``experiments/strata/study.py`` & ``docs/M3_STRATA_OVERLAP.md``; ``MODEL_LIBRARY.md``.

    Applicability:
        Controlled multi-granularity refinement experiments over fixed-window Strata Nsight traces.

    Simplifications & Omissions:
        - Serializes layers inside one ``pair_sequence@1`` driver (cross-layer prefetching across non-
          adjacent layers is omitted unless explicitly pipelined); holds fixed scoring residual offset
          outside simulated kernel spans.
    """
    pairs = []
    for row in rows:
        for i, (current, predicted) in enumerate(row["layers"]):
            key = f"{row['position']}-{i}"
            pairs.append(
                [
                    [
                        f"d-{key}",
                        ns(costs.host_per_copy["demand"] * current),
                        costs.copy_bytes * current,
                        0,
                    ],
                    [
                        f"p-{key}",
                        ns(costs.host_per_copy["prefetch"] * predicted),
                        costs.copy_bytes * predicted,
                        ns(costs.compute_per_layer),
                    ],
                ]
            )
    return paired_windows(
        pairs,
        workers=("demand", "prefetch"),
        link="h2d",
        capacity=ns(costs.bytes_per_ns),
        metadata={
            "system": "Strata / Nemotron",
            "scenario": "v1 workload, remove v1 fault-associated off-CPU time",
            "assumptions": [
                "Serial MoE windows",
                "One DMA per group after host scope",
                "Private compute stream",
            ],
            "tokens": len(rows),
            "scoring_residual_ns_per_token": ns(residual),
        },
    )


def predict(model, scheduler):
    doc = model.document
    meta = doc["metadata"]
    count = meta["tokens"]
    result = model.build(components(), scheduler=scheduler).run()
    pairs = doc["components"]["driver"]["params"]["pairs"]
    if (
        result.reason != "Completed"
        or result.states["driver"] != 2 * len(pairs)
        or any(result.states[key] is not None for key in ("demand", "prefetch"))
    ):
        raise RuntimeError("window replay did not drain")

    spans = result.spans
    metrics = summarize(spans)
    # Jobs cannot overlap across window boundaries. Each DMA can overlap
    # only the early or the late work in its own phase.
    demand = summarize(s for s in spans if s.activity_id.startswith("demand:"))["overlap_ns"]
    post = summarize(
        s
        for s in spans
        if s.activity_id.startswith("prefetch:")
        and (":transfer" in s.activity_id or ":compute:tail-" in s.activity_id)
    )["overlap_ns"]
    total = metrics["overlap_ns"]
    variant = doc["components"]["prefetch"]["type"]
    return dict(
        variant=variant,
        sha256=model.sha256,
        spans=len(spans),
        forward_ns=result.now / count + Fraction(meta["scoring_residual_ns_per_token"]),
        overlap_ns=total / count,
        demand_ns=demand / count,
        before_ns=(total - post - demand) / count,
        same_layer_tail_ns=post / count,
        later_ns=0,
        work_ns=metrics["sum_ns"],
    )
