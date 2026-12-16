"""Standalone serving workspace combining closed-loop multi-turn agents and open-loop tidal bursts."""

import argparse
from pathlib import Path

from infrarig.library import GPU, Workspace, device, replay
from infrarig.library.blocks import (
    attention_op,
    cached_serving_batcher,
    closed_loop_source,
    open_workload,
    prefix_cache,
    serving_batcher,
)


def build(
    *,
    with_burst: bool = True,
    max_context_tokens: int = 256,
    with_cache_and_spec: bool = False,
):
    w = Workspace(stages=["think", "launch", "attention"])
    dev = w.add("gpu0", device(GPU(compute=1000, memory=2000)))
    kv = w.pool("kv_pool", "page", 128)

    agents = w.add(
        "agents",
        closed_loop_source(
            accumulate_context=True,
            max_context_tokens=max_context_tokens,
            think_jitter_ns=30,
            seed=7,
            stage="think",
        ),
        scope="agent_clients",
    )
    if with_cache_and_spec:
        radix = w.add("radix", prefix_cache(kv), scope="gpu0")
        sched = w.add(
            "scheduler",
            cached_serving_batcher(
                kv,
                max_num_batched_tokens=64,
                max_num_seqs=16,
                page_size=16,
                chunked_prefill=True,
                policy="fcfs",
                spec_draft_tokens=3,
                spec_accept_weights=[10, 29, 31, 30],
                seed=7,
            ),
            scope="gpu0",
        )
        w.connect(sched["cache_req"], radix["request"])
        w.connect(radix["result"], sched["cache_res"])
    else:
        sched = w.add(
            "scheduler",
            serving_batcher(
                kv,
                max_num_batched_tokens=64,
                max_num_seqs=16,
                page_size=16,
                chunked_prefill=True,
                policy="decode_first",
            ),
            scope="gpu0",
        )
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

    w.connect(agents["send"], sched["arrive"])
    w.connect(sched["completed"], agents["done"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])

    if with_burst:
        bg = w.add(
            "tidal_bg",
            open_workload(
                mode="phases",
                phases=[[0, 1500, 3], [5000, 150, 8], [12000, 1500, 3]],
                profiles=[[3, 32, 6, 256, 3000], [1, 192, 6, 256, 6000]],
                seed=42,
            ),
            scope="open_clients",
        )
        w.connect(bg["send"], sched["arrive"])
        w.connect(sched["completed"], bg["done"])
        w.send(0, bg["begin"], 1)

    # Four concurrent multi-turn coding agents (4 turns, growing context, 150 +/- 30 ns tool think).
    for idx in range(4):
        w.send(
            idx * 50,
            agents["arrive"],
            [f"agent{idx}", 4, 48, 32, 8, 150, f"sess_{idx}", 256, 6800],
        )
    return w.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("calm", "mixed_burst", "cached_spec"))
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    cases = (args.case,) if args.case else ("calm", "mixed_burst", "cached_spec")
    for name in cases:
        model = build(
            with_burst=(name != "calm"),
            with_cache_and_spec=(name == "cached_spec"),
        )
        if args.save_model and len(cases) == 1:
            model.save(args.save_model)
        out = replay(model)
        ag = out["actor_reports"]["agents"]
        sched = out["actor_reports"]["scheduler"]
        extra = (
            f" l1_hits={sched['cache_l1_hits']} avg_accept={float(sched['avg_accept_length']):.2f}"
            if name == "cached_spec"
            else ""
        )
        print(
            f"{name:12s} end_ns={float(out['simulation_end_ns']):8.1f} "
            f"sessions={ag['sessions_total']} "
            f"session_timeout_rate={float(ag['session_timeout_rate']) * 100:5.1f}% "
            f"turn_timeout_rate={float(ag['turn_timeout_rate']) * 100:5.1f}%{extra}"
        )


if __name__ == "__main__":
    main()
