"""Standalone PD Disaggregation user workspace comparing colocated, PD healthy and PD degraded."""

import argparse
from pathlib import Path

from infrarig.library import GPU, NodeSpec, Workspace, node, replay
from infrarig.library.blocks import (
    attention_op,
    comm_driver,
    continuous_batcher,
    kv_transfer,
    rate_control,
)


def build(*, case: str = "pd_healthy"):
    """Compare colocated serving vs disaggregated Prefill/Decode + RDMA KV transfer degradation."""
    gpu_spec = GPU(compute=1000, memory=2000)
    node_spec = NodeSpec(devices=(gpu_spec,), local=400, tx=50, rx=50, host=4)

    if case == "colocated":
        w = Workspace(stages=["launch", "attention"])
        n0 = w.add("n0", node(node_spec))
        kv = w.pool("kv", "page", 128)
        sched = w.add(
            "serving",
            continuous_batcher(
                kv,
                max_num_batched_tokens=64,
                max_num_seqs=8,
                page_size=16,
                chunked_prefill=False,
                policy="prefill_first",
            ),
            scope="gpu0",
        )
        op = w.add(
            "op",
            attention_op(
                n0.devices[0].compute("attention"),
                n0.devices[0].memory(),
                flops_per_token=2000,
                attention_flops_per_kv_token=64,
                weight_bytes=20000,
                kv_bytes_per_token=256,
                launch_overhead_ns=10,
            ),
            scope="gpu0",
        )
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.send(0, sched["arrive"], ["decode_req", 16, 8, "", 256, 0])
        w.send(30, sched["arrive"], ["long_prompt", 512, 1, "", 256, 0])
        return w.compile()

    if case not in ("pd_healthy", "pd_degraded"):
        raise ValueError(f"unknown case {case!r}")

    w = Workspace(stages=["launch", "attention", "alpha", "kv_transfer"])
    p_node = w.add("prefill_node", node(node_spec))
    d_node = w.add("decode_node", node(node_spec))
    fabric = w.flow("fabric", "B/ns", 80)

    p_kv = w.pool("p_kv", "page", 128)
    d_kv = w.pool("d_kv", "page", 128)
    pd_buf = w.pool("pd_xfer_buf", "page", 64)

    p_sched = w.add(
        "prefill",
        continuous_batcher(p_kv, max_num_batched_tokens=512, max_num_seqs=8, page_size=16),
        scope="prefill_gpu",
    )
    p_op = w.add(
        "p_op",
        attention_op(
            p_node.devices[0].compute("attention"),
            p_node.devices[0].memory(),
            flops_per_token=2000,
            attention_flops_per_kv_token=64,
            weight_bytes=20000,
            kv_bytes_per_token=256,
            launch_overhead_ns=10,
        ),
        scope="prefill_gpu",
    )
    w.connect(p_sched["dispatch"], p_op["work"])
    w.connect(p_op["done"], p_sched["step_done"])

    d_sched = w.add(
        "decode",
        continuous_batcher(d_kv, max_num_batched_tokens=64, max_num_seqs=8, page_size=16),
        scope="decode_gpu",
    )
    d_op = w.add(
        "d_op",
        attention_op(
            d_node.devices[0].compute("attention"),
            d_node.devices[0].memory(),
            flops_per_token=2000,
            attention_flops_per_kv_token=64,
            weight_bytes=20000,
            kv_bytes_per_token=256,
            launch_overhead_ns=10,
        ),
        scope="decode_gpu",
    )
    w.connect(d_sched["dispatch"], d_op["work"])
    w.connect(d_op["done"], d_sched["step_done"])

    xfer_drv = w.add("kv_drv", comm_driver())
    xfer = w.add(
        "kv_xfer",
        kv_transfer(
            tx=p_node.tx,
            fabric=fabric,
            rx=d_node.rx,
            kv_pool=pd_buf,
            bytes_per_page=4096,
            alpha_ns=50,
        ),
        scope="pd_rdma",
    )
    w.connect(xfer_drv["send"], xfer["work"])
    w.connect(xfer["done"], xfer_drv["done"])

    # Decode node stays isolated from the 512-token prefill burst on prefill_node.
    w.send(0, d_sched["arrive"], ["decode_req", 16, 8, "", 256, 0])
    w.send(30, p_sched["arrive"], ["long_prompt", 512, 1, "", 256, 0])
    # Burst of 3 KV handoffs (512 * 256 B = 131072 B each = 32 pages -> 2 concurrent max in 64-page buf).
    w.send(100, xfer_drv["arrive"], ["kv_h0", 131_072])
    w.send(100, xfer_drv["arrive"], ["kv_h1", 131_072])
    w.send(100, xfer_drv["arrive"], ["kv_h2", 131_072])

    if case == "pd_degraded":
        fault = w.add("nic_fault", rate_control(d_node.rx))
        w.send(500, fault["capacity"], 10)
    return w.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("colocated", "pd_healthy", "pd_degraded"))
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    cases = (args.case,) if args.case else ("colocated", "pd_healthy", "pd_degraded")
    for name in cases:
        model = build(case=name)
        if args.save_model and len(cases) == 1:
            model.save(args.save_model)
        out = replay(model)
        reports = out["actor_reports"]
        if name == "colocated":
            req = reports["serving"]["requests"]["decode_req"]
            print(f"{name:12s} decode_max_itl_ns={float(req['max_itl_ns']):9.2f}")
        else:
            req = reports["decode"]["requests"]["decode_req"]
            kv_done = reports["kv_drv"]["completed_ns"]
            print(
                f"{name:12s} decode_max_itl_ns={float(req['max_itl_ns']):9.2f} "
                f"kv_h2_done_ns={float(kv_done['kv_h2']):9.2f}"
            )


if __name__ == "__main__":
    main()
