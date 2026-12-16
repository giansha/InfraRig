"""Standalone continuous-batching user workspace comparing scheduling and operator models."""

import argparse
from pathlib import Path

from infrarig.library import GPU, Workspace, device, replay
from infrarig.library.blocks import attention_op, continuous_batcher, curve_op


def build(
    *,
    case: str = "chunked",
    compute: int = 1000,
    memory: int = 2000,
    page_size: int = 16,
):
    w = Workspace(stages=["launch", "attention", "compute"])
    dev = w.add("gpu0", device(GPU(compute=compute, memory=memory)))

    if case == "unchunked":
        kv_pages, chunked, policy, use_curve = 128, False, "prefill_first", False
        requests = [(0, ["short", 16, 8, "", 256, 0]), (30, ["long", 512, 2, "", 256, 0])]
    elif case == "chunked":
        kv_pages, chunked, policy, use_curve = 128, True, "decode_first", False
        requests = [(0, ["short", 16, 8, "", 256, 0]), (30, ["long", 512, 2, "", 256, 0])]
    elif case == "preempt":
        kv_pages, chunked, policy, use_curve = 5, True, "decode_first", False
        requests = [(0, ["r1", 32, 8, "", 256, 0]), (0, ["r2", 32, 6, "", 256, 0])]
    elif case == "curve":
        kv_pages, chunked, policy, use_curve = 128, True, "decode_first", True
        requests = [(0, ["short", 16, 8, "", 256, 0]), (30, ["long", 512, 2, "", 256, 0])]
    else:
        raise ValueError(f"unknown case {case!r}")

    kv_pool = w.pool("kv_pool", "page", kv_pages)
    sched = w.add(
        "scheduler",
        continuous_batcher(
            kv_pool,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            page_size=page_size,
            chunked_prefill=chunked,
            policy=policy,
        ),
        scope="gpu0",
    )
    if use_curve:
        op = w.add(
            "op",
            curve_op(
                dev.compute(),
                ref_compute_rate=compute,
                base_ns=20,
                prefill_points=[[16, 40], [64, 160], [256, 720]],
                decode_points=[[1, 15], [8, 45]],
                kv_points=[[64, 10], [512, 80]],
            ),
            scope="gpu0",
        )
    else:
        op = w.add(
            "op",
            attention_op(
                dev.compute("attention"),
                dev.memory(),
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
    for at_ns, payload in requests:
        w.send(at_ns, sched["arrive"], payload)
    return w.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("unchunked", "chunked", "preempt", "curve"))
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    cases = (args.case,) if args.case else ("unchunked", "chunked", "preempt", "curve")
    for name in cases:
        model = build(case=name)
        if args.save_model and len(cases) == 1:
            model.save(args.save_model)
        rep = replay(model)["actor_reports"]["scheduler"]
        summary = {
            k: dict(ttft_ns=float(v["ttft_ns"]), max_itl_ns=float(v["max_itl_ns"]))
            for k, v in rep["requests"].items()
        }
        print(f"{name:10s} steps={rep['steps']:2d} preemptions={rep['preemptions']} {summary}")


if __name__ == "__main__":
    main()
