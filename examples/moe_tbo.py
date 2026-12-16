"""Standalone MoE Two-Batch Overlap (TBO) workspace showing SM-contention ranking reversal."""

import argparse
from pathlib import Path

from infragym.library import GPU, Workspace, device, replay
from infragym.library.blocks import (
    all_reduce_compute,
    comm_driver,
    operator_source,
    roofline_op,
)


def build(
    *,
    mode: str = "tbo",
    batch_scale: str = "large",
    compute_flops_per_byte: int = 1000,
    alpha_ns: int = 110,
):
    """Compare sequential vs two-batch overlap on shared device compute + RDMA fabric.

    Synthetic parameters illustrating Evidence Card E-04:
    - Large batch: TBO overlaps micro-batch compute with RDMA comm -> lower latency.
    - Small batch with compute contention + alpha: TBO pays 2*alpha and slows compute -> reversal!
    - Small batch with 0 compute contention (low-latency pure RDMA): removes compute slowdown.
    """
    w = Workspace(stages=["alpha", "compute", "all_reduce"], overlap=["compute", "all_reduce"])
    dev = w.add("gpu0", device(GPU(compute=100_000, memory=10_000)))
    rdma = w.flow("rdma", "B/ns", 50)

    if batch_scale == "large":
        total_flops, total_bytes = 120_000_000, 60_000
    elif batch_scale == "small":
        total_flops, total_bytes = 28_000_000, 4_000
    else:
        raise ValueError(f"unknown batch_scale {batch_scale!r}")

    osrc = w.add("osrc", operator_source())
    op = w.add(
        "op", roofline_op(dev.compute(), dev.memory(), streams=1, stage="compute"), scope="gpu0"
    )
    csrc = w.add("csrc", comm_driver())
    comm = w.add(
        "comm",
        all_reduce_compute(
            rdma,
            dev.compute(),
            ranks=2,
            algo="flat",
            alpha_ns=alpha_ns,
            compute_flops_per_byte=compute_flops_per_byte,
        ),
        scope="gpu0",
    )
    w.connect(osrc["send"], op["work"])
    w.connect(op["done"], osrc["result"])
    w.connect(csrc["send"], comm["work"])
    w.connect(comm["done"], csrc["done"])

    if mode == "seq":
        # Sequential: compute completes before comm begins (zero overlap, 1 alpha).
        t_compute = total_flops // 100_000
        w.send(0, osrc["arrive"], ["b0_gemm", total_flops, 0])
        w.send(t_compute, csrc["arrive"], ["b0_comm", total_bytes])
    elif mode == "tbo":
        # Two-Batch Overlap: mb0 comm overlaps with mb1 compute, paying 2*alpha and SM contention.
        half_f, half_b = total_flops // 2, total_bytes // 2
        t_half_c = half_f // 100_000
        w.send(0, osrc["arrive"], ["mb0_gemm", half_f, 0])
        w.send(t_half_c, csrc["arrive"], ["mb0_comm", half_b])
        w.send(t_half_c, osrc["arrive"], ["mb1_gemm", half_f, 0])
        w.send(t_half_c + t_half_c, csrc["arrive"], ["mb1_comm", half_b])
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return w.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    scenarios = [
        ("large_seq_ht", "seq", "large", 1000),
        ("large_tbo_ht", "tbo", "large", 1000),
        ("small_seq_ht", "seq", "small", 1000),
        ("small_tbo_ht", "tbo", "small", 1000),
        ("small_tbo_ll0sm", "tbo", "small", 0),
    ]
    for label, mode, scale, c_fpb in scenarios:
        model = build(mode=mode, batch_scale=scale, compute_flops_per_byte=c_fpb)
        if args.save_model and label == "large_tbo_ht":
            model.save(args.save_model)
        out = replay(model)
        ov = out["by_scope"]["gpu0"]["overlap_ns"]
        gemm_end = max(out["actor_reports"]["osrc"]["completed_ns"].values())
        print(
            f"{label:16s} end_ns={float(out['simulation_end_ns']):8.1f} "
            f"gemm_end_ns={float(gemm_end):7.1f} overlap_ns={float(ov):7.1f}"
        )


if __name__ == "__main__":
    main()
