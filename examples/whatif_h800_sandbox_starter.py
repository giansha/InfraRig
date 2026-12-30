"""Calibrated H800 EP32 Prefill & EP128 Decode What-If Sandbox Starter.

Provides self-contained, calibrated baseline ``WhatIfSandbox`` factories and physical lever
bounds for iterative counterfactual exploration on DeepSeek-V3-class MoE serving clusters.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.whatif import CalibrationAnchorSpec, CalibrationEnvelope
from infrarig.assembly import ComponentType, Model, Port
from infrarig.core.events import Emit, Message
from infrarig.library import Workspace
from infrarig.library.blocks.comm import hier_collective
from infrarig.library.blocks.execution import launch_overhead_op
from infrarig.library.blocks.operators import (
    batch_fork,
    batch_join,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    step_finish,
)
from infrarig.library.whatif import WhatIfSandbox
from infrarig.library.workspace import Block

H800_BF16_FLOP_PER_NS = 989_000
H800_HBM3_B_PER_NS = 3_350

PREFILL_LEVER_BOUNDS: dict[str, Any] = {
    "precision": ("fp8", "fp4"),
    "fp4_mfu_bps": (3800, 5000),
    "ib_bw_gb_s": (38, 76),
    "nvl_bw_gb_s": (145, 290),
    "notify_reduction_pct": (0, 60),
    "elem_fusion_pct": (0, 45),
    "exposed_layers": (2, 5),
}

DECODE_LEVER_BOUNDS: dict[str, Any] = {
    "kv_len": (4096, 65536),
    "hbm_bw_gb_s": (3350, 8000),
    "weight_precision": ("fp8", "fp4"),
    "fp4_mbu_bps": (2800, 4200),
    "kv_bits": (8, 16),
    "fp8_kv_mfu_bps": (2400, 3200),
    "fp8_kv_mbu_bps": (2800, 3600),
    "cuda_graph": (False, True),
    "rdma_hook_reduction_pct": (0, 55),
    "mtp_draft_k": (0, 1, 2),
    "mtp_accept_bounds": {0: (1.0, 1.0), 1: (1.2, 1.8), 2: (1.5, 2.5)},
    "seqs_per_mb": (32, 64),
}

PREFILL_BASE_CONFIG: dict[str, Any] = {
    "precision": "fp8",
    "fp4_mfu_bps": 4400,
    "ib_bw_gb_s": 38,
    "nvl_bw_gb_s": 145,
    "notify_reduction_pct": 0,
    "elem_fusion_pct": 0,
    "exposed_layers": 5,
}

DECODE_BASE_CONFIG: dict[str, Any] = {
    "kv_len": 4096,
    "hbm_bw_gb_s": 3350,
    "weight_precision": "fp8",
    "fp4_mbu_bps": 3550,
    "kv_bits": 16,
    "fp8_kv_mfu_bps": 2830,
    "fp8_kv_mbu_bps": 3200,
    "cuda_graph": False,
    "rdma_hook_reduction_pct": 0,
    "mtp_draft_k": 0,
    "mtp_expected_accept": 1.0,
    "seqs_per_mb": 64,
}


def validate_prefill_config(cfg: Mapping[str, Any]) -> None:
    """Validate that all Prefill EP32 What-If levers remain inside physical bounds."""
    unknown = set(cfg) - set(PREFILL_BASE_CONFIG)
    if unknown:
        raise ValueError(f"unknown prefill config keys: {sorted(unknown)}")
    if cfg["precision"] not in PREFILL_LEVER_BOUNDS["precision"]:
        raise ValueError(f"precision must be in {PREFILL_LEVER_BOUNDS['precision']}")
    for k in ("fp4_mfu_bps", "ib_bw_gb_s", "nvl_bw_gb_s", "notify_reduction_pct", "elem_fusion_pct", "exposed_layers"):
        lo, hi = PREFILL_LEVER_BOUNDS[k]
        v = cfg[k]
        if isinstance(v, bool) or not (lo <= v <= hi):
            raise ValueError(f"{k}={v!r} out of physical bounds [{lo}, {hi}]")


def validate_decode_config(cfg: Mapping[str, Any]) -> None:
    """Validate that all Decode EP128 What-If levers remain inside physical bounds."""
    unknown = set(cfg) - set(DECODE_BASE_CONFIG)
    if unknown:
        raise ValueError(f"unknown decode config keys: {sorted(unknown)}")
    if cfg["weight_precision"] not in DECODE_LEVER_BOUNDS["weight_precision"]:
        raise ValueError(f"weight_precision must be in {DECODE_LEVER_BOUNDS['weight_precision']}")
    if cfg["kv_bits"] not in DECODE_LEVER_BOUNDS["kv_bits"]:
        raise ValueError(f"kv_bits must be in {DECODE_LEVER_BOUNDS['kv_bits']}")
    if type(cfg["cuda_graph"]) is not bool:
        raise ValueError("cuda_graph must be bool")
    k_draft = cfg["mtp_draft_k"]
    if type(k_draft) is not int or k_draft not in DECODE_LEVER_BOUNDS["mtp_draft_k"]:
        raise ValueError(f"mtp_draft_k must be in {DECODE_LEVER_BOUNDS['mtp_draft_k']}")
    lo_acc, hi_acc = DECODE_LEVER_BOUNDS["mtp_accept_bounds"][k_draft]
    acc = cfg["mtp_expected_accept"]
    if isinstance(acc, bool) or not (lo_acc <= acc <= hi_acc):
        raise ValueError(f"mtp_expected_accept={acc!r} out of bounds [{lo_acc}, {hi_acc}] for k={k_draft}")
    for k in ("kv_len", "hbm_bw_gb_s", "fp4_mbu_bps", "fp8_kv_mfu_bps", "fp8_kv_mbu_bps", "rdma_hook_reduction_pct", "seqs_per_mb"):
        lo, hi = DECODE_LEVER_BOUNDS[k]
        v = cfg[k]
        if isinstance(v, bool) or not (lo <= v <= hi):
            raise ValueError(f"{k}={v!r} out of physical bounds [{lo}, {hi}]")


def _make_batch_step_driver() -> dict[str, ComponentType]:
    bp_ext = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
        external=True,
    )
    bp = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    sd = Port("step_done@1", "batch_id,status")

    def drv(ctx):
        def react(state, event, view):
            queue, busy = state or ((), False)
            queue = list(queue)
            if isinstance(event, Message) and event.port == "arrive":
                queue.append(event.payload)
                if not busy:
                    nxt = queue.pop(0)
                    return (tuple(queue), True), (Emit("dispatch", nxt),)
                return (tuple(queue), True), ()
            if isinstance(event, Message) and event.port == "step_done":
                if queue:
                    nxt = queue.pop(0)
                    return (tuple(queue), True), (Emit("dispatch", nxt),)
                return None, ()
            raise RuntimeError(event)

        return react

    return {"batch_step_driver@1": ComponentType(drv, {"arrive": bp_ext, "step_done": sd}, {"dispatch": bp})}


def _make_b2c(fixed_bytes: int, type_name: str) -> dict[str, ComponentType]:
    bp = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    cp = Port("comm_op@1", "op_id,bytes")

    def to_comm(ctx):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "work":
                bid = event.payload[0]
                pending = dict(state or {})
                pending[bid] = event.payload
                return pending, (Emit("to_comm", (bid, fixed_bytes)),)
            if isinstance(event, Message) and event.port == "comm_done":
                bid = event.payload[0]
                pending = dict(state or {})
                payload = pending.pop(bid)
                return (pending or None), (Emit("next", payload),)
            raise RuntimeError(event)

        return react

    return {
        type_name: ComponentType(
            to_comm,
            {"work": bp, "comm_done": cp},
            {"to_comm": cp, "next": bp},
        )
    }


def _build_prefill_model(cfg: dict[str, Any]) -> tuple[Model, dict[str, ComponentType]]:
    validate_prefill_config(cfg)
    pref_mla_out = round((7168 * 2112 + 1536 * 24576 + 512 * 32768 + 16384 * 7168) / 7168)
    e_distinct_nodes = 4.0 * (1.0 - (0.75 ** 8))
    disp_1l = int(round(8192 * 7168 * 1 * e_distinct_nodes))
    comb_1l = int(round(8192 * 7168 * 2 * e_distinct_nodes))

    is_fp4 = cfg["precision"] == "fp4"
    w_bits = 4 if is_fp4 else 8
    p_mult = 4 if is_fp4 else 2
    fp4_mfu = int(cfg["fp4_mfu_bps"])
    proj_mfu = fp4_mfu if is_fp4 else 4580
    moe_mfu = fp4_mfu if is_fp4 else 4880
    dense_mfu = min(6500, fp4_mfu + 1000) if is_fp4 else 6420

    # FP4 introduces +12% dynamic quantization glue before fusion savings
    fp4_glue_mult = 1.12 if is_fp4 else 1.0
    fusion_mult = 1.0 - float(cfg["elem_fusion_pct"]) / 100.0
    elem_bpt = max(1, int(round(7168 * 64 * fp4_glue_mult * fusion_mult)))
    elem_fix_ns = max(0, int(round(860_000 * fp4_glue_mult * fusion_mult)))

    notify_ns = max(0, int(round(2_245_000 * (1.0 - float(cfg["notify_reduction_pct"]) / 100.0))))
    exposed_layers = int(cfg["exposed_layers"])
    ov_layers = 58 - exposed_layers

    extra = {
        **_make_batch_step_driver(),
        **_make_b2c(disp_1l * ov_layers, "b2c_disp_ov@1"),
        **_make_b2c(comb_1l * ov_layers, "b2c_comb_ov@1"),
        **_make_b2c(disp_1l * exposed_layers, "b2c_disp_ex@1"),
        **_make_b2c(comb_1l * exposed_layers, "b2c_comb_ex@1"),
    }
    w = Workspace(extra=extra)
    comp = w.flow("comp", "FLOP/ns", H800_BF16_FLOP_PER_NS)
    mem = w.flow("mem", "B/ns", H800_HBM3_B_PER_NS)
    nvl = w.flow("nvl", "B/ns", int(cfg["nvl_bw_gb_s"]))
    ib = w.flow("ib", "B/ns", int(cfg["ib_bw_gb_s"]))

    drv = w.add("drv", Block("batch_step_driver@1"))
    launch = w.add("launch", launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=6_190_000, stage="idle_gap"))
    attn = w.add(
        "attn",
        gqa_attention_op(
            comp, mem, num_q_heads=128, num_kv_heads=128, head_dim=192, v_head_dim=128,
            layers=61, kv_bits=16, act_bits=16, mfu_bps=4950, mbu_bps=7500, stage="mla_attn_core",
        ),
    )
    mla_proj = w.add(
        "mla_proj",
        gemm_op(
            comp, mem, in_features=7168, out_features=pref_mla_out, matrices=1, layers=61,
            weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=proj_mfu, mbu_bps=7500,
            stage="mla_proj_gemm",
        ),
    )
    dense = w.add(
        "dense_ffn",
        gemm_op(
            comp, mem, in_features=7168, out_features=18432, matrices=3, layers=3,
            weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=dense_mfu, mbu_bps=7500,
            stage="dense_ffn_gemm",
        ),
    )
    moe = w.add(
        "moe",
        grouped_moe_op(
            comp, mem, hidden_size=7168, moe_intermediate_size=2048, shared_intermediate_size=2048,
            num_experts=8, top_k=8, matrices_per_expert=3, layers=58,
            weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=moe_mfu, mbu_bps=7000,
            stage="moe_gemm_combined",
        ),
    )
    elem = w.add(
        "elem",
        elementwise_op(
            mem, bytes_per_token=elem_bpt, layers=61, fixed_ns=elem_fix_ns, mbu_bps=5600,
            stage="elementwise_quant_glue",
        ),
    )
    router = w.add(
        "router",
        gemm_op(
            comp, mem, in_features=7168, out_features=256, matrices=1, layers=58,
            weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=2800, mbu_bps=7500,
            stage="lm_head_or_router",
        ),
    )

    b2c_d = w.add("b2c_d", Block("b2c_disp_ov@1"))
    hc_d = w.add(
        "hc_d",
        hier_collective(
            nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=ov_layers,
            alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_dispatch",
        ),
    )
    b2c_c = w.add("b2c_c", Block("b2c_comb_ov@1"))
    hc_c = w.add(
        "hc_c",
        hier_collective(
            nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=ov_layers,
            alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_combine",
        ),
    )
    ntf_ov = w.add(
        "ep_ntf_ov",
        launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=ov_layers * notify_ns, stage="ep_notify_layout"),
    )

    b2c_dx = w.add("b2c_dx", Block("b2c_disp_ex@1"))
    hc_dx = w.add(
        "hc_dx",
        hier_collective(
            nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=exposed_layers,
            alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_dispatch",
        ),
    )
    b2c_cx = w.add("b2c_cx", Block("b2c_comb_ex@1"))
    hc_cx = w.add(
        "hc_cx",
        hier_collective(
            nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=exposed_layers,
            alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_combine",
        ),
    )
    ntf_ex = w.add(
        "ep_ntf_ex",
        launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=exposed_layers * notify_ns, stage="ep_notify_layout"),
    )

    fork = w.add("fork", batch_fork())
    join = w.add("join", batch_join(branches=2))
    fin = w.add("fin", step_finish(branches=1))

    w.connect(drv["dispatch"], fork["work"])
    for a, b in zip(
        (launch, attn, mla_proj, dense, moe, elem, router),
        (attn, mla_proj, dense, moe, elem, router, join),
    ):
        w.connect(a["next"], b["work"])
    w.connect(fork["next"], launch["work"])

    w.connect(fork["next"], b2c_d["work"])
    w.connect(b2c_d["to_comm"], hc_d["work"])
    w.connect(hc_d["done"], b2c_d["comm_done"])
    w.connect(b2c_d["next"], b2c_c["work"])
    w.connect(b2c_c["to_comm"], hc_c["work"])
    w.connect(hc_c["done"], b2c_c["comm_done"])
    w.connect(b2c_c["next"], ntf_ov["work"])
    w.connect(ntf_ov["next"], join["work"])

    w.connect(join["next"], b2c_dx["work"])
    w.connect(b2c_dx["to_comm"], hc_dx["work"])
    w.connect(hc_dx["done"], b2c_dx["comm_done"])
    w.connect(b2c_dx["next"], b2c_cx["work"])
    w.connect(b2c_cx["to_comm"], hc_cx["work"])
    w.connect(hc_cx["done"], b2c_cx["comm_done"])
    w.connect(b2c_cx["next"], ntf_ex["work"])
    w.connect(ntf_ex["next"], fin["work"])
    w.connect(fin["done"], drv["step_done"])

    w.send(0, drv["arrive"], ("mb0", 8192, 0, 0, 2, 8192, ((4096, 0), (4096, 0))))
    w.send(0, drv["arrive"], ("mb1", 8192, 0, 0, 2, 8192, ((4096, 0), (4096, 0))))
    return w.compile(), extra


def _extract_prefill_metrics(art: dict[str, Any], cfg: Mapping[str, Any]) -> dict[str, float]:
    del cfg
    wall_ms = float(art["result"].now) / 1e6
    tps_per_gpu = 16384.0 / (wall_ms / 1000.0)
    return {
        "throughput_tps_per_gpu": round(tps_per_gpu, 3),
        "wall_ms": round(wall_ms, 3),
    }


def make_h800_prefill_sandbox(*, verify_simpy: bool = False) -> WhatIfSandbox:
    """Create a calibrated H800 EP32 Prefill ``WhatIfSandbox`` with physical lever bounds."""
    envelope = CalibrationEnvelope(
        baseline_id="baseline",
        evidence_tier="single_node_calibrated_cluster_extrapolation",
        anchors=(
            CalibrationAnchorSpec("moe", "weight_bits", calibrated_value=8, sensitivity_class="kernel_regime_break"),
            CalibrationAnchorSpec("mla_proj", "weight_bits", calibrated_value=8, sensitivity_class="kernel_regime_break"),
            CalibrationAnchorSpec("ib", "capacity", calibrated_value=38, sensitivity_class="structural_extrapolation"),
            CalibrationAnchorSpec("nvl", "capacity", calibrated_value=145, sensitivity_class="structural_extrapolation"),
        ),
        calibrated_workload_ranges={"tokens_per_gpu": (16384, 16384)},
    )
    return WhatIfSandbox(
        study_id="h800_ep32_prefill_whatif",
        build_fn=_build_prefill_model,
        base_config=PREFILL_BASE_CONFIG,
        extract_metrics=_extract_prefill_metrics,
        objectives=[
            ObjectiveSpec("throughput_tps_per_gpu", "higher", "tok/s/GPU", "prefill_ep32"),
            ObjectiveSpec("wall_ms", "lower", "ms", "prefill_ep32"),
        ],
        groups={
            "compute": [
                "idle_gap",
                "mla_attn_core",
                "mla_proj_gemm",
                "dense_ffn_gemm",
                "moe_gemm_combined",
                "elementwise_quant_glue",
                "lm_head_or_router",
            ],
            "comm": ["ep_dispatch", "ep_combine", "ep_notify_layout"],
        },
        calibration_envelope=envelope,
        evidence_tier="single_node_calibrated_cluster_extrapolation",
        verify_simpy=verify_simpy,
    )


def _build_decode_model(cfg: dict[str, Any]) -> tuple[Model, dict[str, ComponentType]]:
    validate_decode_config(cfg)
    dec_mla_fp8_out = round((7168 * 2112 + 1536 * 24576 + 16384 * 7168) / 7168)
    dec_mla_bf16_out = round((2 * 128 * 128 * 512) / 7168)

    is_fp4_w = cfg["weight_precision"] == "fp4"
    w_bits = 4 if is_fp4_w else 8
    p_mult = 4 if is_fp4_w else 2
    fp4_mbu = int(cfg["fp4_mbu_bps"])

    kv_bits = int(cfg["kv_bits"])
    # kv_bits=8 models FlashMLA-FP8 (FP8 latent KV + FP8 QK^T/PV TensorCore MMA)
    attn_prec_mult = 2 if kv_bits == 8 else 1
    attn_mbu = int(cfg["fp8_kv_mbu_bps"]) if kv_bits == 8 else 3460
    attn_mfu = int(cfg["fp8_kv_mfu_bps"]) if kv_bits == 8 else 2830

    proj_mbu = min(6500, fp4_mbu + 1500) if is_fp4_w else 5600
    routed_mbu = fp4_mbu if is_fp4_w else 3550
    shared_mbu = min(5500, fp4_mbu + 1000) if is_fp4_w else 4850
    dense_mbu = min(6500, fp4_mbu + 1800) if is_fp4_w else 6100

    use_graph = bool(cfg["cuda_graph"])
    launch_per_mb_ns = 603_000 if use_graph else 3_013_000
    elem_fix_ns = 37_700 if use_graph else 58_000
    hook_fix_ns = max(0, int(round(147_000 * (1.0 - float(cfg["rdma_hook_reduction_pct"]) / 100.0))))
    k_draft = int(cfg["mtp_draft_k"])
    seqs = int(cfg["seqs_per_mb"])
    kv_len = int(cfg["kv_len"])

    extra = _make_batch_step_driver()
    w = Workspace(extra=extra)
    comp = w.flow("comp", "FLOP/ns", H800_BF16_FLOP_PER_NS)
    mem = w.flow("mem", "B/ns", int(cfg["hbm_bw_gb_s"]))

    drv = w.add("drv", Block("batch_step_driver@1"))
    nodes = [
        w.add("launch", launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=launch_per_mb_ns, stage="idle_gap")),
        w.add(
            "attn",
            gqa_attention_op(
                comp, mem, num_q_heads=128, num_kv_heads=1, head_dim=576, v_head_dim=512,
                shared_kv_latent=True, layers=60, kv_bits=kv_bits, act_bits=16,
                qk_precision_mult=attn_prec_mult, pv_precision_mult=attn_prec_mult,
                mfu_bps=attn_mfu, mbu_bps=attn_mbu, stage="mla_attn_core",
            ),
        ),
        w.add(
            "mla_fp8",
            gemm_op(
                comp, mem, in_features=7168, out_features=dec_mla_fp8_out, matrices=1, layers=60,
                weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=5000, mbu_bps=proj_mbu,
                stage="mla_proj_gemm",
            ),
        ),
        w.add(
            "mla_bmm",
            gemm_op(
                comp, mem, in_features=7168, out_features=dec_mla_bf16_out, matrices=1, layers=60,
                weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=5000, mbu_bps=4800,
                stage="mla_proj_gemm",
            ),
        ),
        w.add(
            "dense",
            gemm_op(
                comp, mem, in_features=7168, out_features=9216, matrices=3, layers=3,
                weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=5000, mbu_bps=dense_mbu,
                stage="dense_ffn_gemm",
            ),
        ),
        w.add(
            "routed_moe",
            grouped_moe_op(
                comp, mem, hidden_size=7168, moe_intermediate_size=2048, shared_intermediate_size=0,
                num_experts=3, top_k=3, matrices_per_expert=3, layers=58,
                weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=3500, mbu_bps=routed_mbu,
                stage="routed_moe_gemm",
            ),
        ),
        w.add(
            "shared_moe",
            gemm_op(
                comp, mem, in_features=7168, out_features=2048, matrices=3, layers=58,
                weight_bits=w_bits, act_bits=16, precision_mult=p_mult, mfu_bps=5000, mbu_bps=shared_mbu,
                stage="shared_moe_gemm",
            ),
        ),
        w.add(
            "elem",
            elementwise_op(
                mem, bytes_per_token=7168 * 24, layers=60, fixed_ns=elem_fix_ns, mbu_bps=5000,
                stage="elementwise_quant_glue",
            ),
        ),
        w.add(
            "ep_hooks",
            elementwise_op(
                mem, bytes_per_token=512, layers=58, fixed_ns=hook_fix_ns, mbu_bps=7000,
                stage="ep_hooks_total",
            ),
        ),
        w.add(
            "lm_rtr",
            gemm_op(
                comp, mem, in_features=7168, out_features=2048, matrices=1, layers=58,
                weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=4000, mbu_bps=4500,
                stage="lm_head_or_router",
            ),
        ),
    ]
    if k_draft > 0:
        # Lightweight MTP draft module: k sequential 1-layer projections + draft head + launch floor
        nodes.append(
            w.add(
                "mtp_draft",
                elementwise_op(
                    mem,
                    bytes_per_token=7168 * 32,
                    layers=k_draft,
                    fixed_ns=1_800_000,
                    mbu_bps=5000,
                    stage="mtp_draft",
                ),
            )
        )

    fin = w.add("fin", step_finish(branches=1))
    w.connect(drv["dispatch"], nodes[0]["work"])
    for a, b in zip(nodes, nodes[1:]):
        w.connect(a["next"], b["work"])
    w.connect(nodes[-1]["next"], fin["work"])
    w.connect(fin["done"], drv["step_done"])

    # In speculative verification, decode_tokens = seqs * (k_draft + 1) while active_seqs = seqs
    dec_tok = seqs * (k_draft + 1)
    w.send(0, drv["arrive"], ("mb0", 0, dec_tok, 0, seqs, seqs * kv_len))
    w.send(0, drv["arrive"], ("mb1", 0, dec_tok, 0, seqs, seqs * kv_len))
    return w.compile(), extra


def _extract_decode_metrics(art: dict[str, Any], cfg: Mapping[str, Any]) -> dict[str, float]:
    step_wall_ms = float(art["result"].now) / 1e6
    acc = float(cfg["mtp_expected_accept"])
    seqs_total = 2 * int(cfg["seqs_per_mb"])
    tpot_ms = step_wall_ms / acc
    tps_per_gpu = (seqs_total * acc) / (step_wall_ms / 1000.0)
    return {
        "tpot_ms": round(tpot_ms, 4),
        "decode_tps_per_gpu": round(tps_per_gpu, 3),
        "step_wall_ms": round(step_wall_ms, 4),
    }


def make_h800_decode_sandbox(
    *,
    kv_len: int = 4096,
    verify_simpy: bool = False,
) -> WhatIfSandbox:
    """Create a calibrated H800 EP128 Decode ``WhatIfSandbox`` with physical lever bounds."""
    base_cfg = dict(DECODE_BASE_CONFIG)
    base_cfg["kv_len"] = kv_len
    envelope = CalibrationEnvelope(
        baseline_id="baseline",
        evidence_tier="single_node_calibrated_cluster_extrapolation",
        anchors=(
            CalibrationAnchorSpec("attn", "kv_bits", calibrated_value=16, sensitivity_class="kernel_regime_break"),
            CalibrationAnchorSpec("routed_moe", "weight_bits", calibrated_value=8, sensitivity_class="kernel_regime_break"),
            CalibrationAnchorSpec("mem", "capacity", calibrated_value=3350, sensitivity_class="structural_extrapolation"),
        ),
        calibrated_workload_ranges={"kv_len": (4096, 4096), "seqs_per_mb": (64, 64)},
    )
    return WhatIfSandbox(
        study_id=f"h800_ep128_decode_kv{kv_len}_whatif",
        build_fn=_build_decode_model,
        base_config=base_cfg,
        extract_metrics=_extract_decode_metrics,
        objectives=[
            ObjectiveSpec("tpot_ms", "lower", "ms/tok", "decode_ep128"),
            ObjectiveSpec("decode_tps_per_gpu", "higher", "tok/s/GPU", "decode_ep128"),
        ],
        constraints=[ConstraintSpec("decode_tps_per_gpu", ">=", 500.0, "tok/s/GPU")],
        calibration_envelope=envelope,
        evidence_tier="single_node_calibrated_cluster_extrapolation",
        workload_meta_fn=lambda c: {"kv_len": int(c["kv_len"]), "seqs_per_mb": int(c["seqs_per_mb"])},
        verify_simpy=verify_simpy,
    )


if __name__ == "__main__":
    p_sb = make_h800_prefill_sandbox()
    p_base = p_sb.run_baseline()
    d_sb = make_h800_decode_sandbox(kv_len=4096)
    d_base = d_sb.run_baseline()
    print("Prefill EP32 baseline:", p_base["metrics"], "top_bn:", p_base["headroom"]["top_bottleneck_stage"])
    print("Decode EP128 4K baseline:", d_base["metrics"], "top_bn:", d_base["headroom"]["top_bottleneck_stage"])
