"""Standalone user workspace: first-principles Hybrid MoE (GDN + GQA + MoE) across GPU / NPU / TPU.

Demonstrates assembling a per-operator serving model directly from public hardware
specs (DeviceSpec subclasses: GPU, NPU, TPU), HuggingFace-style hybrid architecture
config (40 layers = 30 Gated DeltaNet + 10 Full GQA, 256-expert Top-8 MoE + shared
expert), and vendor-neutral DType / QuantPolicy rules.

All outputs are pre-measurement predictions from public specs and default roofline
efficiency priors (not calibrated to a specific host machine).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from infrarig.analysis import (
    export_mermaid,
    export_profile_svg,
    roofline_gap,
    write_perfetto_trace,
)
from infrarig.library import (
    BF16,
    FP8,
    FP16,
    GPU,
    INT8,
    NPU,
    NVFP4,
    TPU,
    DeviceSpec,
    DispatchSpec,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    Workspace,
    components,
    derive_layer_params,
    device,
    estimate_memory_budget,
    replay,
    subsystem,
)
from infrarig.library.blocks import (
    cached_serving_batcher,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    launch_overhead_op,
    linear_attn_op,
    prefix_cache,
    request_source,
    step_finish,
)

# Public HuggingFace-style hybrid GDN + GQA + 256-expert MoE geometry (Qwen3.5-35B-A3B class).
HYBRID_MOE_HF_CONFIG = {
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 151_936,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "attn_output_gate": True,
    }
}

# Public reference DeviceSpecs illustrating heterogeneous hardware abstraction:
RTX_5090D = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=32 * 1024**3,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)

# Illustrative DaVinci-style NPU (decoupled Cube + Vector engines, W8A8 INT8 support)
ASCEND_CLASS_NPU = NPU(
    cube=380_000,
    vector=48_000,
    memory=1_600,
    cube_rates={"int8": 760_000},
    memory_bytes=64 * 1024**3,
    dispatch_spec=DispatchSpec("acl_graph", eager_launch_ns=6_000, graph_launch_ns=2_500),
)

# Illustrative systolic TPU (MXU + VPU, compiled XLA zero per-op host launch)
TPU_CLASS = TPU(
    mxu=918_000,
    vpu=64_000,
    memory=1_600,
    mxu_rates={"fp8": 1_836_000, "int8": 1_836_000},
    memory_bytes=32 * 1024**3,
)

QUANT_NVFP4 = QuantPolicy(
    weight=NVFP4,
    activation=BF16,
    kv_cache=NVFP4,
    overrides={
        "lm_head": QuantRule(weight=BF16),
        "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
    },
)
QUANT_W8A8 = QuantPolicy(
    weight=INT8,
    activation=INT8,
    kv_cache=FP16,
    overrides={
        "lm_head": QuantRule(weight=FP16, activation=FP16),
        "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
    },
)
QUANT_FP8 = QuantPolicy(
    weight=FP8,
    activation=FP8,
    kv_cache=FP8,
    overrides={"lm_head": QuantRule(weight=BF16, activation=BF16)},
)


@subsystem
def hybrid_moe_forward(w, dev, params):
    """User-wired per-operator forward pass working identically across GPU, NPU, and TPU."""
    scope = f"{dev.arch_family}0"
    launch = w.add("launch", launch_overhead_op(**params["launch"]), scope=scope)
    elem = w.add("elementwise", elementwise_op(dev.memory(), **params["elementwise"]), scope=scope)
    f_proj = w.add(
        "full_proj",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["full_proj"]),
        scope=scope,
    )
    gqa = w.add(
        "gqa",
        gqa_attention_op(dev.compute("attention"), dev.memory(), **params["gqa_attention"]),
        scope=scope,
    )
    l_proj = w.add(
        "linear_proj",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["linear_proj"]),
        scope=scope,
    )
    lin = w.add(
        "linear",
        linear_attn_op(dev.compute("linear_attn"), dev.memory(), **params["linear_attn"]),
        scope=scope,
    )
    moe = w.add(
        "moe",
        grouped_moe_op(dev.compute("moe"), dev.memory(), **params["moe_ffn"]),
        scope=scope,
    )
    head = w.add(
        "lm_head", gemm_op(dev.compute("matmul"), dev.memory(), **params["lm_head"]), scope=scope
    )
    fin = w.add("finish", step_finish(), scope=scope)

    pipeline = [launch, elem, f_proj, gqa, l_proj, lin, moe, head]
    for upstream, downstream in zip(pipeline, pipeline[1:]):
        w.connect(upstream["next"], downstream["work"])
    w.connect(head["next"], fin["work"])
    return {"work": launch["work"], "done": fin["done"]}


def build(
    *,
    hw: DeviceSpec,
    quant: QuantPolicy,
    efficiency: EfficiencySpec | None = None,
    ideal_launch: bool = False,
    graph_max_tokens: int = 32,
    chunk_size: int = 2048,
    spec_draft_tokens: int = 0,
    spec_accept_weights: tuple[int, ...] = (),
    routing_skew_bps: int = 0,
    prompt_tokens: int = 4096,
    max_new_tokens: int = 32,
):
    arch = ModelArch.from_hf_config(HYBRID_MOE_HF_CONFIG)
    params = derive_layer_params(
        arch,
        hw,
        quant,
        ParallelSpec(tp=1, ep=1),
        EfficiencySpec() if efficiency is None else efficiency,
        graph_max_tokens=graph_max_tokens,
        routing_skew_bps=routing_skew_bps,
        ideal_launch=ideal_launch,
    )
    kv_bpt = params["summary"]["kv_bytes_per_token"]

    w = Workspace(
        metadata={
            "scenario": "hybrid_moe_serving",
            "arch_family": hw.arch_family,
            "evidence_tier": "first_principles_prediction",
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": max_new_tokens,
        }
    )
    dev = w.add(f"{hw.arch_family}0", device(hw))
    kv = w.pool("kv", "page", 8192)
    cache = w.add("radix", prefix_cache(kv), scope=f"{hw.arch_family}0")
    sched = w.add(
        "sched",
        cached_serving_batcher(
            kv,
            max_num_batched_tokens=chunk_size,
            max_num_seqs=2,
            page_size=64,
            policy="fcfs",
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=spec_accept_weights,
            seed=42,
        ),
        scope="host",
    )
    fwd = w.add("forward", hybrid_moe_forward(dev, params))
    src = w.add("client", request_source(), scope="client")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    w.send(0, src["arrive"], ("req_0", prompt_tokens, max_new_tokens, "cold", kv_bpt, 0))
    return w.compile(), params


SCENARIOS = {
    "gpu_nvfp4_graph": dict(hw=RTX_5090D, quant=QUANT_NVFP4, graph_max_tokens=32),
    "gpu_nvfp4_eager": dict(hw=RTX_5090D, quant=QUANT_NVFP4, graph_max_tokens=0),
    "gpu_chunk512": dict(hw=RTX_5090D, quant=QUANT_NVFP4, graph_max_tokens=32, chunk_size=512),
    "gpu_nvfp4_spec": dict(
        hw=RTX_5090D,
        quant=QUANT_NVFP4,
        graph_max_tokens=32,
        spec_draft_tokens=3,
        spec_accept_weights=(1, 2, 5, 4),
    ),
    "gpu_spec_skew": dict(
        hw=RTX_5090D,
        quant=QUANT_NVFP4,
        graph_max_tokens=32,
        spec_draft_tokens=3,
        spec_accept_weights=(1, 2, 5, 4),
        routing_skew_bps=7000,
    ),
    "npu_w8a8_graph": dict(hw=ASCEND_CLASS_NPU, quant=QUANT_W8A8, graph_max_tokens=32),
    "tpu_fp8_xla": dict(hw=TPU_CLASS, quant=QUANT_FP8, graph_max_tokens=0),
}


def _stage_totals(spans) -> dict[str, tuple[float, int]]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for span in spans:
        parts = span.activity_id.split(":")
        stage = parts[2] if len(parts) >= 3 else span.activity_id
        totals[stage] = totals.get(stage, 0.0) + float(span.end - span.start)
        counts[stage] = counts.get(stage, 0) + 1
    return {k: (totals[k], counts[k]) for k in totals}


def run_case(
    name: str, *, prompt_tokens: int = 4096, max_new_tokens: int = 32, with_roofline: bool = False
):
    cfg = SCENARIOS[name]
    model, params = build(prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens, **cfg)
    run = model.build(components()).run()
    stage_stats = _stage_totals(run.spans)
    full_rep = replay(model)
    rep = full_rep["actor_reports"]["sched"]
    req = rep["requests"]["req_0"]
    ttft_ms = req["ttft_ns"] / 1e6
    decode_tokens = max(1, max_new_tokens - 1)
    tpot_ms = (req["completed_ns"] - req["ttft_ns"]) / decode_tokens / 1e6
    budget = estimate_memory_budget(
        params["summary"], cfg["hw"], kv_total_tokens=8192 * 64, recurrent_state_slots=2
    )
    gap = None
    if with_roofline:
        m_roof, _ = build(
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            efficiency=EfficiencySpec.roofline(),
            ideal_launch=True,
            **cfg,
        )
        gap = roofline_gap(full_rep, replay(m_roof), device_scopes=(f"{cfg['hw'].arch_family}0",))
    return model, run, params, stage_stats, ttft_ms, tpot_ms, rep, budget, gap


def main():
    parser = argparse.ArgumentParser(description="Hybrid MoE serving sweep across GPU / NPU / TPU")
    parser.add_argument("--case", choices=sorted(SCENARIOS), default=None)
    parser.add_argument("--prompt", type=int, default=4096)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument(
        "--roofline", action="store_true", help="Compare against pure-device Roofline"
    )
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--export-trace", type=Path, default=None)
    parser.add_argument("--export-mermaid", type=Path, default=None)
    parser.add_argument("--export-svg", type=Path, default=None)
    args = parser.parse_args()

    names = [args.case] if args.case else list(SCENARIOS)
    print(
        f"First-principles prediction across heterogeneous devices "
        f"(prompt={args.prompt}, new_tokens={args.new_tokens})"
    )
    print(
        f"{'scenario':<18} {'weights_GB':>10} {'TTFT_ms':>10} {'TPOT_ms':>10} "
        f"{'peak_kv_pg':>10} {'top_bottleneck':>20}"
    )
    last = None
    for name in names:
        model, run, params, stage_stats, ttft_ms, tpot_ms, rep, budget, gap = run_case(
            name,
            prompt_tokens=args.prompt,
            max_new_tokens=args.new_tokens,
            with_roofline=args.roofline,
        )
        w_gb = params["summary"]["total_weight_bytes"] / (1024**3)
        top_stage = max(stage_stats, key=lambda k: stage_stats[k][0])
        top_pct = 100.0 * stage_stats[top_stage][0] / max(1.0, float(run.now))
        print(
            f"{name:<18} {w_gb:>10.2f} {ttft_ms:>10.2f} {tpot_ms:>10.3f} "
            f"{rep['peak_kv_pages_used']:>10d} {top_stage + f' ({top_pct:.0f}%)':>20}"
        )
        last = (model, run, stage_stats, budget, gap)

    if last and args.case:
        model, run, stage_stats, budget, gap = last
        print("\nPer-operator latency breakdown:")
        total_ns = max(1.0, float(run.now))
        for stage, (dur_ns, count) in sorted(stage_stats.items(), key=lambda kv: -kv[1][0]):
            ms = dur_ns / 1e6
            pct = 100.0 * dur_ns / total_ns
            print(f"  {stage:<18} {ms:>9.3f} ms  ({pct:>5.1f}%)  count={count}")
        print(
            f"\nDevice memory budget: required={budget.total_required_bytes / 1024**3:.2f} GiB / "
            f"usable={(budget.usable_capacity_bytes or 0) / 1024**3:.2f} GiB "
            f"(util={(budget.utilization_bps or 0) / 100:.1f}%, exceeds={budget.exceeds_capacity})"
        )
        if gap is not None:
            print(
                f"Pure-device Roofline: ops={float(gap.baseline_device_ops_ns) / 1e6:.2f} ms vs "
                f"roofline={float(gap.roofline_device_ops_ns) / 1e6:.2f} ms "
                f"(op_eff={gap.operator_efficiency_pct:.1f}%, "
                f"active_sys_eff={gap.active_system_efficiency_pct:.1f}%, "
                f"launch/host_oh={float(gap.baseline_overhead_ns) / 1e6:.2f} ms)"
            )
        scopes = model.document["metadata"]["analysis"]["scopes"]
        if args.save_json:
            model.save(args.save_json)
        if args.export_trace:
            write_perfetto_trace(args.export_trace, run.spans, scopes)
        if args.export_mermaid:
            args.export_mermaid.write_text(export_mermaid(model.document), encoding="utf-8")
        if args.export_svg:
            args.export_svg.write_text(export_profile_svg(run.spans, scopes), encoding="utf-8")


if __name__ == "__main__":
    main()
