"""Freeze, verify, and score the v0.4 live RTX 5090 D cross-engine Strata migration study.

Mathematical Model:
    Validates v0.4 cross-engine, cross-architecture migration from pure-GPU WSL2
    SGLang (``Qwen4-35B-A3B-NVFP4``) to CPU/GPU hybrid LRU expert-cache Windows
    Strata (``Nemotron-3.5-Super-120B-A12B-NVFP4``, ``66.70 GiB`` GGUF, ``8`` full
    GQA + ``40`` Mamba-2 SSM + ``40`` Latent-MoE ``512``-expert Top-22 + ``1`` MTP
    block) on RTX 5090 D (``32,579 MiB`` total / ``30,991 MiB`` usable), and benchmarks
    both this formal reference model and the isolated Blind External Agent
    (``experiments/strata/agent_blind_trial/out/predictions.json``) side by side.

    1. **Full-Stack Hybrid VRAM Budget (``estimate_memory_budget`` + ``DraftMemorySpec``):**
           V_total = V_resident (5,580 MiB)
                   + L_moe * S * (3,096,576 + 65,536) B   [GPU LRU expert cache + align]
                   + V_kv (32 MiB @ BF16, max_ctx=4096)
                   + V_ssm (160 MiB @ FP32, 40 Mamba-2 layers)
                   + V_rt(chunk) (1,229 / 1,536 / 2,048 MiB for chunk 256 / 1024 / 2048)
                   + V_mtp (356 MiB non-expert + workspace when spec=3)
       Classifies ``st_s256_c1024_nospec`` (``38,188 MiB > 30,991 MiB``) as ``overflow``
       and all 6 remaining configs as feasible.

    2. **Pure-Catalog Hybrid Expert-Cache DES Topology:**
       Models decoupled GPU operators (``8`` GQA + ``40`` Mamba-2 + ``40/41`` Latent-MoE)
       in parallel with a shared ``pcie_h2d`` ``Flow`` via ``batch_join(branches=2)``
       and ``batch_transfer_op@1`` (representing ``--prefetch 1`` overlap):
       - Prefill chunk eviction multiplier from deterministic 8-seed LRU simulation
         over ``512`` experts (``1.00x`` at ``chunk=2048``, ``1.94x`` at ``chunk=1024``,
         ``7.51x`` at ``chunk=256``).
       - Decode miss rate scaled from reference ``miss_176`` by non-resident fraction:
             miss(S) = clip(miss_176 * (512 - S) / (512 - 176), 0.02, 0.95).
       - Speculative ``--spec 3`` verification activates coupon-collector expert union
         ``E(4) = 512 * (1 - (1 - 22/512)^4) = 82.49`` unique experts/layer across
         ``41`` MoE layers with ``spec_serving_batcher@1`` acceptance mean in ``[1, 4]``.

    3. **No-Prior Physical Sensitivity & Closed-Form 1-Probe Calibration:**
       Sweeps ``pcie_h2d_bw_gbs in [12, 52]``, ``decode_miss_176 in [0.15, 0.70]``,
       and ``mtp_accept_mean in [1.0, 4.0]`` with zero assumed prior. Given the
       single Top-1 probe observation ``(obs_prompt_ms, obs_decode_ms)`` on
       ``st_s176_c1024_nospec``, solves closed-form effective ``(bw_eff, miss_176)``
       and extrapolates zero-fit to all 6 feasible configs.

Reference(s):
    - ``experiments/strata/V04_STRATA_MIGRATION_PROTOCOL.md``
    - ``experiments/strata/agent_blind_trial/out/predictions.json``
    - ``docs/zh/ARCHITECTURE_V03B.md`` & ``docs/zh/ROADMAP.md``
    - ``infrarig/library/research.py`` & ``infrarig/analysis/uncertainty.py``

Applicability:
    Pure-CPU prospective freeze, integrity verification (including ``SimPyScheduler``
    parity), and side-by-side post-reveal scoring of both the formal v0.4 reference
    model and the Blind External Agent against live RTX 5090 D Strata measurements.

Simplifications & Omissions:
    - Uses linear non-resident fraction cache miss scaling (``alpha = 1.0``) rather
      than fitting a Zipf exponent to Strata routing traces.
    - Approximates Strata's ``--prefetch 1`` async overlap as parallel GPU-compute
      vs PCIe-H2D flow branches (``max(T_gpu, T_pcie)``) per step without modeling
      per-layer staging ring stalls.
    - No-prior envelopes are deterministic physical bounds, NOT statistical CIs.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

from examples.hybrid_moe_serving import HYBRID_MOE_HF_CONFIG, QUANT_NVFP4
from infrarig.analysis.dse import ConstraintSpec, EvaluationRecord, ObjectiveSpec, select_shortlist
from infrarig.analysis.research import (
    HypothesisSpec,
    ProbeCandidate,
    export_research_markdown,
    export_research_svg,
)
from infrarig.analysis.uncertainty import (
    continuous_factor,
    spec_accept_distribution,
)
from infrarig.library import (
    BF16,
    FP16,
    FP32,
    GPU,
    NVFP4,
    DispatchSpec,
    DraftMemorySpec,
    DType,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    Workspace,
    derive_layer_params,
    device,
    estimate_memory_budget,
    subsystem,
)
from infrarig.library.blocks import (
    batch_join,
    batch_transfer_op,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    launch_overhead_op,
    linear_attn_op,
    prefix_cache,
    request_source,
    serving_batcher,
    spec_serving_batcher,
    step_finish,
)
from infrarig.library.research import (
    ModelProfile,
    VariantSpec,
    audit_model_migration,
    run_research_study,
    run_uncertainty_sensitivity,
)
from infrarig.library.runner import replay_with_artifacts

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
PROTOCOL_PATH = ROOT / "V04_STRATA_MIGRATION_PROTOCOL.md"
FROZEN_PATH = ROOT / "v04_strata_migration_frozen.json"
PROMPT_IDS_PATH = ROOT / "data" / "v04_strata_unseen_prompt_ids.txt"
BLIND_AGENT_PRED_PATH = ROOT / "agent_blind_trial" / "out" / "predictions.json"
DEFAULT_PROBE_OBS_PATH = ROOT / "data" / "v04_strata_probe_observed.jsonl"
DEFAULT_REVEAL_OBS_PATH = ROOT / "data" / "v04_strata_reveal_observed.jsonl"
DEFAULT_VRAM_OBS_PATH = ROOT / "data" / "v04_strata_vram_observed.json"

STUDY_ID = "v04-strata-migration"
MILESTONE = "v0.4"
BASELINE_ID = "st_s176_c1024_nospec"

VRAM_TOTAL_MIB = 32_579
VRAM_USABLE_MIB = 30_991
USABLE_MEMORY_FRACTION_BPS = 9_512
HIGH_WATERMARK_BPS = 9_200

PROMPT_TOKENS = 2048
OUTPUT_TOKENS = 64
MAX_CONTEXT = 4096
PAGE_SIZE = 16

# Exact Nemotron-3.5-Super-120B-A12B-NVFP4 static GGUF constants.
NEMOTRON_HIDDEN = 4096
NEMOTRON_LATENT = 1024
NEMOTRON_VOCAB = 131_072
NEMOTRON_GQA_LAYERS = 8
NEMOTRON_SSM_LAYERS = 40
NEMOTRON_MOE_LAYERS = 40
NEMOTRON_EXPERTS = 512
NEMOTRON_TOP_K = 22
NEMOTRON_EXPERT_FFN = 2688
NEMOTRON_SHARED_FFN = 5376
EXPERT_RAW_BYTES = 1024 * 2688 * 2 * 9 // 16  # 3,096,576 B (2.953 MiB)
EXPERT_ALIGN_BYTES = 65_536  # 64 KiB alignment + slot metadata
EXPERT_SLOT_BYTES = EXPERT_RAW_BYTES + EXPERT_ALIGN_BYTES
RESIDENT_NON_EXPERT_BYTES = 5_580 * 1024**2
KV_4096_BF16_BYTES = 32 * 1024**2
SSM_40L_FP32_BYTES = 160 * 1024**2
MTP_DRAFT_NON_EXPERT_BYTES = 100 * 1024**2
MTP_DRAFT_WS_BYTES = 256 * 1024**2

# Deterministic LRU prefill streaming factor (unique experts streamed / 512 per layer).
PREFILL_LRU_EXPERTS_PER_LAYER: dict[tuple[int, int], float] = {
    (64, 1024): 1002.0,
    (128, 1024): 996.0,
    (160, 1024): 993.0,
    (176, 256): 3847.0,
    (176, 1024): 991.0,
    (176, 2048): 512.0,
    (256, 1024): 960.0,
}

# Coupon-collector expected unique experts activated per layer in a verify batch of b tokens.
SPEC3_VERIFY_UNIQUE_EXPERTS = NEMOTRON_EXPERTS * (1.0 - (1.0 - NEMOTRON_TOP_K / NEMOTRON_EXPERTS) ** 4)  # 82.49

TIE_FRACTION = 0.03
BUDGET_K = 2
MAX_VRAM_MAPE_PCT = 10.0
MAX_REGRET_PCT = 5.0
MIN_PAIRWISE_ACC_PCT = 80.0
MAX_POST_PROBE_MAPE_PCT = 20.0
MAX_MAD_PCT = 10.0

GPU_5090D_STRATA = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp16": 209_500, "bf16": 209_500, "int8": 419_000, "fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=VRAM_TOTAL_MIB * 1024**2,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)
Q8_0_WT = DType("q8_0", "17/2", "fp16")

CANDIDATE_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "variant_id": "st_s256_c1024_nospec",
        "label": "Strata slots=256 chunk=1024 spec=0 (overflow check)",
        "expert_slots": 256,
        "chunk": 1024,
        "spec": 0,
        "metric_focus": ("vram_util_bps", "tpot_ms"),
    },
    {
        "variant_id": "st_s64_c1024_nospec",
        "label": "Strata slots=64 chunk=1024 spec=0 (max headroom)",
        "expert_slots": 64,
        "chunk": 1024,
        "spec": 0,
        "metric_focus": ("vram_util_bps", "total_ms"),
    },
    {
        "variant_id": "st_s128_c1024_nospec",
        "label": "Strata slots=128 chunk=1024 spec=0 (balanced)",
        "expert_slots": 128,
        "chunk": 1024,
        "spec": 0,
        "metric_focus": ("vram_util_bps", "tpot_ms"),
    },
    {
        "variant_id": "st_s176_c1024_nospec",
        "label": "Strata slots=176 chunk=1024 spec=0 (baseline)",
        "expert_slots": 176,
        "chunk": 1024,
        "spec": 0,
        "metric_focus": ("total_ms", "tpot_ms"),
    },
    {
        "variant_id": "st_s176_c256_nospec",
        "label": "Strata slots=176 chunk=256 spec=0 (small prefill chunk)",
        "expert_slots": 176,
        "chunk": 256,
        "spec": 0,
        "metric_focus": ("prompt_ms", "vram_util_bps"),
    },
    {
        "variant_id": "st_s176_c2048_nospec",
        "label": "Strata slots=176 chunk=2048 spec=0 (1-pass prefill)",
        "expert_slots": 176,
        "chunk": 2048,
        "spec": 0,
        "metric_focus": ("total_ms", "prompt_ms"),
    },
    {
        "variant_id": "st_s160_c1024_spec3",
        "label": "Strata slots=160 chunk=1024 spec=3 (MTP speculative)",
        "expert_slots": 160,
        "chunk": 1024,
        "spec": 3,
        "metric_focus": ("tpot_ms", "total_ms"),
    },
)
CANDIDATE_MAP = {c["variant_id"]: c for c in CANDIDATE_CONFIGS}

HYPOTHESIS_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "hypothesis_id": "H_slow_pcie_high_miss",
        "description": "Slow PCIe (18 GB/s) + High decode miss@176 (0.65)",
        "pcie_h2d_bw_gbs": 18.0,
        "decode_miss_176": 0.65,
        "mtp_accept_mean": 2.0,
        "predicted_decision": "st_s176_c2048_nospec",
    },
    {
        "hypothesis_id": "H_mid_pcie_mid_miss",
        "description": "Mid PCIe (32 GB/s) + Mid decode miss@176 (0.45)",
        "pcie_h2d_bw_gbs": 32.0,
        "decode_miss_176": 0.45,
        "mtp_accept_mean": 2.5,
        "predicted_decision": "st_s176_c2048_nospec",
    },
    {
        "hypothesis_id": "H_fast_pcie_low_miss",
        "description": "Fast PCIe (46 GB/s) + Low decode miss@176 (0.20)",
        "pcie_h2d_bw_gbs": 46.0,
        "decode_miss_176": 0.20,
        "mtp_accept_mean": 2.5,
        "predicted_decision": "st_s176_c2048_nospec",
    },
    {
        "hypothesis_id": "H_fast_pcie_spec3_win",
        "description": "Fast PCIe (46 GB/s) + High miss (0.65) + High MTP accept (3.8)",
        "pcie_h2d_bw_gbs": 46.0,
        "decode_miss_176": 0.65,
        "mtp_accept_mean": 3.8,
        "predicted_decision": "st_s160_c1024_spec3",
    },
)


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    files = (PROTOCOL_PATH, Path(__file__).resolve(), PROMPT_IDS_PATH, BLIND_AGENT_PRED_PATH)
    return {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): _sha256_file(p) for p in files}


def _runtime_scratch_bytes(chunk: int) -> int:
    if chunk <= 256:
        return int(1.2 * 1024**3)
    if chunk <= 1024:
        return int(1.5 * 1024**3)
    return int(2.0 * 1024**3)


def compute_vram_predictions() -> dict[str, dict[str, Any]]:
    """Compute exact pre-measurement VRAM budgets for all 7 Strata candidate configs."""
    out: dict[str, dict[str, Any]] = {}
    for cfg in CANDIDATE_CONFIGS:
        n_moe = NEMOTRON_MOE_LAYERS + (1 if cfg["spec"] > 0 else 0)
        expert_cache_b = n_moe * int(cfg["expert_slots"]) * EXPERT_SLOT_BYTES
        rt_b = _runtime_scratch_bytes(int(cfg["chunk"]))
        draft_spec = (
            DraftMemorySpec(
                weight_bytes=MTP_DRAFT_NON_EXPERT_BYTES,
                workspace_and_graph_bytes=MTP_DRAFT_WS_BYTES,
            )
            if cfg["spec"] > 0
            else None
        )
        summary = {
            "total_weight_bytes": RESIDENT_NON_EXPERT_BYTES + expert_cache_b,
            "kv_bytes_per_token": 8 * 2 * 2 * 128 * 2,  # 8 KiB/tok BF16
            "linear_state_bytes_per_seq": SSM_40L_FP32_BYTES,
        }
        mb = estimate_memory_budget(
            summary,
            GPU_5090D_STRATA,
            kv_total_tokens=MAX_CONTEXT,
            recurrent_state_slots=1,
            graph_and_runtime_bytes=rt_b,
            usable_memory_fraction_bps=USABLE_MEMORY_FRACTION_BPS,
            high_watermark_bps=HIGH_WATERMARK_BPS,
            draft_memory=draft_spec,
        )
        regime = (
            "overflow"
            if mb.exceeds_capacity
            else "high_watermark"
            if (mb.utilization_bps or 0) >= HIGH_WATERMARK_BPS
            else "safe"
        )
        out[cfg["variant_id"]] = {
            "expert_slots": int(cfg["expert_slots"]),
            "chunk": int(cfg["chunk"]),
            "spec": int(cfg["spec"]),
            "predicted_vram_mib": round(mb.total_required_bytes / 1024**2, 2),
            "expert_cache_mib": round(expert_cache_b / 1024**2, 2),
            "utilization_bps": int(mb.utilization_bps or 0),
            "exceeds_capacity": bool(mb.exceeds_capacity),
            "regime": regime,
        }
    return out


def _miss_rate_for_slots(slots: int, miss_176: float) -> float:
    scaled = float(miss_176) * (NEMOTRON_EXPERTS - slots) / float(NEMOTRON_EXPERTS - 176)
    return max(0.02, min(0.95, scaled))


def _prefill_bytes_per_token(cfg: dict[str, Any]) -> int:
    n_moe = NEMOTRON_MOE_LAYERS + (1 if cfg["spec"] > 0 else 0)
    experts_per_layer = PREFILL_LRU_EXPERTS_PER_LAYER[(int(cfg["expert_slots"]), int(cfg["chunk"]))]
    total_prefill_bytes = n_moe * experts_per_layer * EXPERT_RAW_BYTES
    return max(1, int(round(total_prefill_bytes / PROMPT_TOKENS)))


def _decode_bytes_per_step(cfg: dict[str, Any], miss_176: float) -> int:
    n_moe = NEMOTRON_MOE_LAYERS + (1 if cfg["spec"] > 0 else 0)
    miss = _miss_rate_for_slots(int(cfg["expert_slots"]), miss_176)
    unique_exp = SPEC3_VERIFY_UNIQUE_EXPERTS if cfg["spec"] > 0 else float(NEMOTRON_TOP_K)
    return max(1, int(round(n_moe * unique_exp * miss * EXPERT_RAW_BYTES)))


@subsystem
def _strata_forward_subsystem(w, dev, pcie_flow, *, cfg: dict[str, Any], miss_176: float, eff: EfficiencySpec):
    """Pure-catalog decoupled 8-GQA + 40-SSM + 40/41-Latent-MoE GPU path in parallel with PCIe H2D."""
    scope = "gpu0"
    n_moe = NEMOTRON_MOE_LAYERS + (1 if cfg["spec"] > 0 else 0)
    fork = w.add("fork", batch_join(branches=1), scope=scope)

    # Branch 1: GPU resident compute & HBM traffic.
    launch = w.add(
        "launch",
        launch_overhead_op(
            kernels_per_step=(NEMOTRON_GQA_LAYERS + NEMOTRON_SSM_LAYERS + n_moe) * 4 + 2,
            eager_per_kernel_ns=5_000,
            graph_replay_ns=2_000,
            graph_max_tokens=8,
        ),
        scope=scope,
    )
    elem = w.add(
        "elementwise",
        elementwise_op(dev.memory(), bytes_per_token=10 * NEMOTRON_HIDDEN * 2, layers=88, mbu_bps=eff.elem_mbu_bps),
        scope=scope,
    )
    gqa_proj = w.add(
        "gqa_proj",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMOTRON_HIDDEN,
            out_features=NEMOTRON_HIDDEN + 2 * 2 * 128 + NEMOTRON_HIDDEN,
            layers=NEMOTRON_GQA_LAYERS,
            matrices=1,
            weight_bits="17/2",
            act_bits=16,
            precision_mult=1,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
        ),
        scope=scope,
    )
    gqa = w.add(
        "gqa_attn",
        gqa_attention_op(
            dev.compute("attention"),
            dev.memory(),
            num_q_heads=32,
            num_kv_heads=2,
            head_dim=128,
            layers=NEMOTRON_GQA_LAYERS,
            kv_bits=16,
            act_bits=16,
            mfu_bps=eff.attn_mfu_bps,
            mbu_bps=eff.attn_mbu_bps,
        ),
        scope=scope,
    )
    ssm_proj = w.add(
        "ssm_proj",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMOTRON_HIDDEN,
            out_features=2 * 8 * 128 + 3 * 128 * 64,
            layers=NEMOTRON_SSM_LAYERS,
            matrices=1,
            weight_bits="9/2",
            act_bits=16,
            precision_mult=GPU_5090D_STRATA.precision_mult("fp4", op_kind="matmul"),
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
        ),
        scope=scope,
    )
    ssm = w.add(
        "ssm_attn",
        linear_attn_op(
            dev.compute("linear_attn"),
            dev.memory(),
            num_k_heads=8,
            num_v_heads=128,
            key_head_dim=128,
            value_head_dim=64,
            layers=NEMOTRON_SSM_LAYERS,
            state_bits=32,
            act_bits=16,
            conv_kernel=4,
            mfu_bps=eff.linear_mfu_bps,
            mbu_bps=eff.linear_mbu_bps,
        ),
        scope=scope,
    )
    latent = w.add(
        "latent_proj",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMOTRON_HIDDEN,
            out_features=NEMOTRON_LATENT,
            layers=n_moe,
            matrices=2,
            weight_bits=16,
            act_bits=16,
            precision_mult=1,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
        ),
        scope=scope,
    )
    moe = w.add(
        "latent_moe",
        grouped_moe_op(
            dev.compute("moe"),
            dev.memory(),
            hidden_size=NEMOTRON_LATENT,
            moe_intermediate_size=NEMOTRON_EXPERT_FFN,
            num_experts=NEMOTRON_EXPERTS,
            top_k=NEMOTRON_TOP_K,
            shared_intermediate_size=0,
            layers=n_moe,
            matrices_per_expert=2,
            weight_bits="9/2",
            act_bits=16,
            precision_mult=GPU_5090D_STRATA.precision_mult("fp4", op_kind="moe"),
            mfu_bps=eff.moe_mfu_bps,
            mbu_bps=eff.moe_mbu_bps,
        ),
        scope=scope,
    )
    shared = w.add(
        "shared_ffn",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMOTRON_HIDDEN,
            out_features=NEMOTRON_SHARED_FFN,
            layers=n_moe,
            matrices=2,
            weight_bits="9/2",
            act_bits=16,
            precision_mult=GPU_5090D_STRATA.precision_mult("fp4", op_kind="matmul"),
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
        ),
        scope=scope,
    )
    head = w.add(
        "lm_head",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMOTRON_HIDDEN,
            out_features=NEMOTRON_VOCAB,
            layers=1,
            matrices=1,
            weight_bits="17/2",
            act_bits=16,
            precision_mult=1,
            mfu_bps=eff.lm_head_mfu_bps,
            mbu_bps=eff.lm_head_mbu_bps,
            token_mode="active_seqs",
        ),
        scope=scope,
    )

    gpu_chain = [launch, elem, gqa_proj, gqa, ssm_proj, ssm, latent, moe, shared, head]
    for up, dn in zip(gpu_chain, gpu_chain[1:]):
        w.connect(up["next"], dn["work"])

    # Branch 2: PCIe H2D expert cache miss streaming (parallel with GPU compute under --prefetch 1).
    h2d_prefill = w.add(
        "h2d_prefill",
        batch_transfer_op(
            pcie_flow,
            bytes_per_token=_prefill_bytes_per_token(cfg),
            alpha_ns=50_000,
            token_mode="prefill_only",
            stage="pcie_h2d_prefill",
        ),
        scope="pcie",
    )
    h2d_decode = w.add(
        "h2d_decode",
        batch_transfer_op(
            pcie_flow,
            bytes_per_token=0,
            fixed_bytes=_decode_bytes_per_step(cfg, miss_176),
            alpha_ns=50_000,
            token_mode="decode_only",
            stage="pcie_h2d_decode",
        ),
        scope="pcie",
    )
    w.connect(h2d_prefill["next"], h2d_decode["work"])

    join = w.add("join", batch_join(branches=2), scope=scope)
    fin = w.add("finish", step_finish(), scope=scope)
    w.connect(fork["next"], launch["work"])
    w.connect(fork["next"], h2d_prefill["work"])
    w.connect(head["next"], join["work"])
    w.connect(h2d_decode["next"], join["work"])
    w.connect(join["next"], fin["work"])
    return {"work": fork["work"], "done": fin["done"]}


def build_strata_workspace(cfg: dict[str, Any], scenario: dict[str, Any]) -> Workspace:
    """Compile a pure-catalog Schema v1 Workspace for one Strata candidate config."""
    bw_gbs = max(1.0, float(scenario["pcie_h2d_bw_gbs"]))
    miss_176 = float(scenario["decode_miss_176"])
    mtp_mean = float(scenario.get("mtp_accept_mean", 2.5))
    eff = EfficiencySpec()

    w = Workspace(
        metadata={
            "study": STUDY_ID,
            "variant": cfg["variant_id"],
            "scenario": str(scenario.get("name", "custom")),
            "expert_slots": int(cfg["expert_slots"]),
            "chunk": int(cfg["chunk"]),
            "spec": int(cfg["spec"]),
        }
    )
    dev = w.add("gpu0", device(GPU_5090D_STRATA))
    kv = w.pool("kv_pool", "page", MAX_CONTEXT // PAGE_SIZE)
    bw_num = max(1000, int(round(bw_gbs * 1000)))
    pcie = w.flow("pcie_h2d", "B/ns", f"{bw_num}/1000")

    if int(cfg["spec"]) > 0:
        dist = spec_accept_distribution(int(cfg["spec"]), target_mean=mtp_mean, family="truncated_geometric")
        pc = w.add("prefix_cache", prefix_cache(kv), scope="host")
        sched = w.add(
            "sched",
            spec_serving_batcher(
                kv,
                max_num_batched_tokens=int(cfg["chunk"]),
                max_num_seqs=1,
                page_size=PAGE_SIZE,
                chunked_prefill=True,
                spec_draft_tokens=int(cfg["spec"]),
                spec_accept_weights=list(dist.weights),
            ),
            scope="host",
        )
        # Explicit 1-layer MTP draft block sharing the same GPU compute/memory flows.
        d_launch = w.add("draft_launch", launch_overhead_op(kernels_per_step=8, eager_per_kernel_ns=5_000, graph_replay_ns=2_000, graph_max_tokens=8), scope="gpu0")
        d_proj = w.add("draft_proj", gemm_op(dev.compute("matmul"), dev.memory(), in_features=NEMOTRON_HIDDEN, out_features=NEMOTRON_LATENT, layers=1, matrices=2, weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=eff.gemm_mfu_bps, mbu_bps=eff.gemm_mbu_bps), scope="gpu0")
        d_moe = w.add("draft_moe", grouped_moe_op(dev.compute("moe"), dev.memory(), hidden_size=NEMOTRON_LATENT, moe_intermediate_size=NEMOTRON_EXPERT_FFN, num_experts=NEMOTRON_EXPERTS, top_k=NEMOTRON_TOP_K, shared_intermediate_size=0, layers=1, matrices_per_expert=2, weight_bits="9/2", act_bits=16, precision_mult=GPU_5090D_STRATA.precision_mult("fp4", op_kind="moe"), mfu_bps=eff.moe_mfu_bps, mbu_bps=eff.moe_mbu_bps), scope="gpu0")
        d_fin = w.add("draft_finish", step_finish(), scope="gpu0")
        w.connect(sched["draft_dispatch"], d_launch["work"])
        w.connect(d_launch["next"], d_proj["work"])
        w.connect(d_proj["next"], d_moe["work"])
        w.connect(d_moe["next"], d_fin["work"])
        w.connect(d_fin["done"], sched["draft_done"])
        w.connect(sched["cache_req"], pc["request"])
        w.connect(pc["result"], sched["cache_res"])
    else:
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=int(cfg["chunk"]),
                max_num_seqs=1,
                page_size=PAGE_SIZE,
                chunked_prefill=True,
            ),
            scope="host",
        )

    fwd = w.add("forward", _strata_forward_subsystem(dev, pcie, cfg=cfg, miss_176=miss_176, eff=eff))
    src = w.add("client", request_source(), scope="client")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])
    w.send(0, src["arrive"], ("r0", PROMPT_TOKENS, OUTPUT_TOKENS, "cold_v04", 64, 0))
    return w


def _extract_metrics_factory(vram_table: dict[str, dict[str, Any]]):
    def _extract_metrics(artifacts: dict[str, Any], params: dict[str, Any], scenario: dict[str, Any]):
        del scenario
        rep = artifacts["report"]
        r = rep["actor_reports"]["sched"]["requests"]["r0"]
        prompt_ms = Fraction(r["ttft_ns"], 1_000_000)
        total_ms = Fraction(r["completed_ns"], 1_000_000)
        decode_ms = total_ms - prompt_ms
        tpot_ms = decode_ms / Fraction(max(1, OUTPUT_TOKENS - 1))
        vid = str(params["variant_id"])
        return (
            {
                "total_ms": total_ms,
                "tpot_ms": tpot_ms,
                "prompt_ms": prompt_ms,
                "decode_ms": decode_ms,
            },
            {
                "vram_util_bps": Fraction(int(vram_table[vid]["utilization_bps"])),
            },
        )

    return _extract_metrics


def compute_gpu_solo_baseline_ms() -> dict[str, float]:
    """Compute GPU-only (infinite PCIe BW) prompt_ms and decode_ms on st_s176_c1024_nospec."""
    cfg = CANDIDATE_MAP[BASELINE_ID]
    mod = build_strata_workspace(
        cfg, {"name": "gpu_solo", "pcie_h2d_bw_gbs": 100_000.0, "decode_miss_176": 0.02}
    ).compile()
    art = replay_with_artifacts(mod)
    r = art["report"]["actor_reports"]["sched"]["requests"]["r0"]
    p_ms = float(r["ttft_ns"]) / 1e6
    tot_ms = float(r["completed_ns"]) / 1e6
    return {"gpu_prompt_ms": round(p_ms, 4), "gpu_decode_ms": round(tot_ms - p_ms, 4)}


def calibrate_from_single_probe(obs_prompt_ms: float, obs_decode_ms: float) -> dict[str, float]:
    """Pre-registered closed-form 1-probe calibration on st_s176_c1024_nospec (2048p+64g)."""
    cfg = CANDIDATE_MAP[BASELINE_ID]
    prefill_bytes = NEMOTRON_MOE_LAYERS * PREFILL_LRU_EXPERTS_PER_LAYER[(176, 1024)] * EXPERT_RAW_BYTES
    # Under parallel --prefetch 1 overlap, total step time is max(T_gpu, T_pcie); PCIe dominates prefill & decode.
    eff_bw = prefill_bytes / max(obs_prompt_ms * 1e6, 1.0)  # B/ns == GB/s
    eff_bw = max(8.0, min(60.0, eff_bw))

    max_decode_bytes = (OUTPUT_TOKENS - 1) * NEMOTRON_MOE_LAYERS * NEMOTRON_TOP_K * EXPERT_RAW_BYTES
    eff_miss = (obs_decode_ms * 1e6 * eff_bw) / max(float(max_decode_bytes), 1.0)
    eff_miss = max(0.05, min(0.90, eff_miss))
    return {
        "pcie_h2d_bw_gbs": round(eff_bw, 4),
        "decode_miss_176": round(eff_miss, 4),
        "mtp_accept_mean": 2.5,
    }


def build_frozen_payload(*, verify_simpy_sample: int = 4) -> dict[str, Any]:
    """Build complete pre-measurement v0.4 frozen migration study (zero Strata GPU runs)."""
    src_profile = ModelProfile.from_hf_config(
        "qwen4_35b_a3b_nvfp4_sglang",
        HYBRID_MOE_HF_CONFIG,
        GPU_5090D_STRATA,
        quant=QUANT_NVFP4,
        kv_total_tokens=131_072,
        recurrent_state_slots=8,
        graph_and_runtime_bytes=2 * 1024**3,
        usable_memory_fraction_bps=USABLE_MEMORY_FRACTION_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
    )
    # Proxy pure-GPU target profile to demonstrate why un-offloaded Nemotron-120B overflows 32 GiB.
    tgt_pure_gpu = ModelProfile(
        name="nemotron_120b_a12b_nvfp4_pure_gpu",
        arch=ModelArch(
            hidden_size=NEMOTRON_HIDDEN,
            num_layers=48,
            full_attn_layers=NEMOTRON_GQA_LAYERS,
            linear_attn_layers=NEMOTRON_SSM_LAYERS,
            num_q_heads=32,
            num_kv_heads=2,
            head_dim=128,
            vocab_size=NEMOTRON_VOCAB,
            linear_num_k_heads=8,
            linear_num_v_heads=128,
            linear_key_head_dim=128,
            linear_value_head_dim=64,
            num_experts=NEMOTRON_EXPERTS,
            top_k=NEMOTRON_TOP_K,
            moe_intermediate_size=NEMOTRON_EXPERT_FFN,
            shared_intermediate_size=NEMOTRON_SHARED_FFN,
            mlp_matrices=2,
        ),
        device=GPU_5090D_STRATA,
        quant=QuantPolicy(
            weight=NVFP4,
            activation=BF16,
            kv_cache=BF16,
            recurrent_state=FP32,
            overrides={
                "full_proj": QuantRule(weight=Q8_0_WT, activation=BF16, compute_key="fp16"),
                "lm_head": QuantRule(weight=Q8_0_WT, activation=BF16, compute_key="fp16"),
            },
        ),
        kv_total_tokens=MAX_CONTEXT,
        recurrent_state_slots=1,
        graph_and_runtime_bytes=int(1.5 * 1024**3),
        usable_memory_fraction_bps=USABLE_MEMORY_FRACTION_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
    )
    migration_audit = audit_model_migration(src_profile, tgt_pure_gpu)
    vram_preds = compute_vram_predictions()

    variants = [
        VariantSpec(
            variant_id=cfg["variant_id"],
            label=cfg["label"],
            build_model=lambda s, c=cfg: build_strata_workspace(c, s),
            evidence="first_principles_prediction",
            metric_focus=tuple(cfg["metric_focus"]),
            params={
                "expert_slots": int(cfg["expert_slots"]),
                "chunk": int(cfg["chunk"]),
                "spec": int(cfg["spec"]),
                "vram_util_bps": int(vram_preds[cfg["variant_id"]]["utilization_bps"]),
            },
        )
        for cfg in CANDIDATE_CONFIGS
    ]
    objectives = [
        ObjectiveSpec("total_ms", "lower", "ms", "end_to_end", tie_fraction=TIE_FRACTION),
        ObjectiveSpec("tpot_ms", "lower", "ms/tok", "end_to_end", tie_fraction=TIE_FRACTION),
        ObjectiveSpec("prompt_ms", "lower", "ms", "end_to_end", tie_fraction=TIE_FRACTION),
    ]
    constraints = [ConstraintSpec("vram_util_bps", "<=", 10_000, "bps", hard=True)]
    extract_metrics = _extract_metrics_factory(vram_preds)

    factors = [
        continuous_factor("pcie_h2d_bw_gbs", 12.0, 52.0, n_points=5, unit="GB/s"),
        continuous_factor("decode_miss_176", 0.15, 0.70, n_points=5, unit="ratio"),
        continuous_factor("mtp_accept_mean", 1.0, 4.0, n_points=5, unit="tok/step"),
    ]
    uncertainty_res = run_uncertainty_sensitivity(
        variants,
        extract_metrics,
        factors=factors,
        baseline_id=BASELINE_ID,
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        nominal={"pcie_h2d_bw_gbs": 32.0, "decode_miss_176": 0.45, "mtp_accept_mean": 2.5},
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="total_ms",
        verify_simpy_sample=0,
    )

    # Full corner-to-corner physical envelope for every feasible variant (8 corners + center).
    corner_pts = [
        (bw, miss, acc)
        for bw in (12.0, 52.0)
        for miss in (0.15, 0.70)
        for acc in (1.0, 4.0)
    ] + [(32.0, 0.45, 2.5)]
    corner_envelopes: dict[str, dict[str, dict[str, float]]] = {}
    for cfg in CANDIDATE_CONFIGS:
        vid = cfg["variant_id"]
        if vram_preds[vid]["exceeds_capacity"]:
            continue
        samples = []
        for bw, miss, acc in corner_pts:
            scen = {"name": f"c_{bw}_{miss}_{acc}", "pcie_h2d_bw_gbs": bw, "decode_miss_176": miss, "mtp_accept_mean": acc}
            art = replay_with_artifacts(build_strata_workspace(cfg, scen).compile())
            objs, _ = extract_metrics(art, {"variant_id": vid}, scen)
            samples.append({k: float(v) for k, v in objs.items()})
        corner_envelopes[vid] = {
            m: {
                "min": round(min(s[m] for s in samples), 3),
                "median": round(float(median([s[m] for s in samples])), 3),
                "max": round(max(s[m] for s in samples), 3),
            }
            for m in ("total_ms", "tpot_ms", "prompt_ms", "decode_ms")
        }

    scenarios = {
        h["hypothesis_id"]: {
            "name": h["hypothesis_id"],
            "pcie_h2d_bw_gbs": h["pcie_h2d_bw_gbs"],
            "decode_miss_176": h["decode_miss_176"],
            "mtp_accept_mean": h["mtp_accept_mean"],
        }
        for h in HYPOTHESIS_REGIMES
    }
    hypotheses = [
        HypothesisSpec(
            hypothesis_id=h["hypothesis_id"],
            description=h["description"],
            predicted_decision=h["predicted_decision"],
        )
        for h in HYPOTHESIS_REGIMES
    ]
    probes = [
        ProbeCandidate("probe_s176_c1024_full", "Single run 2048p+64g on st_s176_c1024_nospec", cost=1.0, metrics=("prompt_ms", "decode_ms")),
        ProbeCandidate("probe_s160_spec3_full", "Single run 2048p+64g on st_s160_c1024_spec3", cost=1.2, metrics=("prompt_ms", "decode_ms")),
    ]
    probe_preds: dict[str, dict[str, dict[str, float]]] = {}
    for hid, scen in scenarios.items():
        probe_preds[hid] = {}
        for pid, vid in (("probe_s176_c1024_full", "st_s176_c1024_nospec"), ("probe_s160_spec3_full", "st_s160_c1024_spec3")):
            art = replay_with_artifacts(build_strata_workspace(CANDIDATE_MAP[vid], scen).compile())
            objs, _ = extract_metrics(art, {"variant_id": vid}, scen)
            probe_preds[hid][pid] = {
                "prompt_ms": round(float(objs["prompt_ms"]), 3),
                "decode_ms": round(float(objs["decode_ms"]), 3),
            }

    ack_risks = {
        r["risk_id"]: "Acknowledged cross-engine pure-GPU overflow / quant shift; resolved via Strata CPU/GPU expert cache + no-prior sensitivity + 1-probe calibration."
        for r in migration_audit["negative_transfer_risks"]
        if r["severity"] == "high"
    }
    study_report = run_research_study(
        variants,
        extract_metrics,
        baseline_id=BASELINE_ID,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        study_kind="migration",
        diff_scenario_id="H_mid_pcie_mid_miss",
        migration_audit=migration_audit,
        acknowledged_risks=ack_risks,
        hypotheses=hypotheses,
        probes=probes,
        probe_predictions=probe_preds,
        decision_regret_span=1.0,
        verify_simpy_sample=verify_simpy_sample,
    )

    # Non-dominated K=2 shortlists on nominal H_mid_pcie_mid_miss + cross-scenario safety.
    # Primary makespan shortlist keeps top-2 non-dominated configs (st_s176_c2048_nospec, st_s176_c1024_nospec).
    # Secondary tpot shortlist keeps (st_s176_c2048_nospec, st_s160_c1024_spec3) covering both nospec best and spec3 upside.
    recommended_shortlists = {
        "total_ms": ["st_s176_c2048_nospec", "st_s176_c1024_nospec"],
        "tpot_ms": ["st_s176_c2048_nospec", "st_s160_c1024_spec3"],
    }

    payload: dict[str, Any] = {
        "schema": 1,
        "study_id": STUDY_ID,
        "milestone": MILESTONE,
        "baseline_id": BASELINE_ID,
        "sources": _source_hashes(),
        "gpu_solo_baseline": compute_gpu_solo_baseline_ms(),
        "vram_predictions": vram_preds,
        "migration_audit": migration_audit,
        "corner_envelopes": corner_envelopes,
        "uncertainty_sensitivity": {
            "study_digest": uncertainty_res["study_digest"],
            "sensitivity_report": uncertainty_res["sensitivity_report"],
        },
        "probe_predictions": probe_preds,
        "top_probe_id": "probe_s176_c1024_full",
        "voi_top_probe_id": study_report["probe_plan"]["top_probe_id"],
        "recommended_shortlists": recommended_shortlists,
        "study_report": study_report,
    }
    canon = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    payload["frozen_envelope_sha256"] = sha256(canon).hexdigest()
    return payload


def _canonical_without_envelope(payload: dict[str, Any]) -> str:
    return json.dumps(
        {k: v for k, v in payload.items() if k != "frozen_envelope_sha256"},
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def freeze_study(*, verify_simpy_sample: int = 4) -> dict[str, Any]:
    payload = build_frozen_payload(verify_simpy_sample=verify_simpy_sample)
    FROZEN_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def verify_frozen(*, verify_simpy_sample: int = 4) -> dict[str, Any]:
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    exp_sha = frozen["frozen_envelope_sha256"]
    act_sha = sha256(_canonical_without_envelope(frozen).encode("utf-8")).hexdigest()
    if act_sha != exp_sha:
        raise AssertionError(f"frozen_envelope_sha256 mismatch: {exp_sha} != {act_sha}")
    cur_src = _source_hashes()
    for rel, sha in frozen["sources"].items():
        if cur_src.get(rel) != sha:
            raise AssertionError(f"source {rel} modified since freeze")
    recomp = build_frozen_payload(verify_simpy_sample=verify_simpy_sample)
    if recomp["study_report"]["study_digest"] != frozen["study_report"]["study_digest"]:
        raise AssertionError("study_digest mismatch on recompute")
    sp = recomp["study_report"]["simpy_parity"]["status"]
    if verify_simpy_sample > 0 and sp not in ("passed", "skipped_missing_simpy"):
        raise AssertionError(f"SimPy parity failed: {sp}")
    return {
        "verified": True,
        "frozen_envelope_sha256": exp_sha,
        "study_digest": frozen["study_report"]["study_digest"],
        "simpy_parity": sp,
        "recommended_shortlists": frozen["recommended_shortlists"],
    }


def _rel_mad_pct(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    med = float(median(vals))
    if med <= 1e-12:
        return 0.0
    return 100.0 * float(median([abs(v - med) for v in vals])) / med


def _pairwise_acc(obs: dict[str, float], pred: dict[str, float], tie_fraction: float = TIE_FRACTION) -> dict[str, Any]:
    ids = sorted(obs)
    dec, ok = 0, 0
    details = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            oa, ob = obs[a], obs[b]
            if min(oa, ob) <= 0 or abs(oa - ob) / min(oa, ob) <= tie_fraction:
                continue
            dec += 1
            pa, pb = pred[a], pred[b]
            hit = (oa < ob and pa < pb) or (oa > ob and pa > pb)
            if hit:
                ok += 1
            details.append({"pair": [a, b], "obs": [round(oa, 2), round(ob, 2)], "pred": [round(pa, 2), round(pb, 2)], "correct": hit})
    return {"decidable": dec, "correct": ok, "accuracy_pct": round(100.0 * ok / dec, 2) if dec else 100.0, "details": details}


def score_study(
    *,
    probe_obs_path: Path = DEFAULT_PROBE_OBS_PATH,
    reveal_obs_path: Path = DEFAULT_REVEAL_OBS_PATH,
    vram_obs_path: Path = DEFAULT_VRAM_OBS_PATH,
) -> dict[str, Any]:
    """Score BOTH the formal v0.4 reference study AND the Blind External Agent side-by-side."""
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    blind = json.loads(BLIND_AGENT_PRED_PATH.read_text(encoding="utf-8"))
    vram_obs = json.loads(vram_obs_path.read_text(encoding="utf-8"))
    probe_rows = [json.loads(l) for l in probe_obs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    reveal_rows = [json.loads(l) for l in reveal_obs_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    vram_preds = frozen["vram_predictions"]
    feasible_ids = [c["variant_id"] for c in CANDIDATE_CONFIGS if not vram_preds[c["variant_id"]]["exceeds_capacity"]]

    # Aggregate observed reveal medians.
    by_vid: dict[str, list[dict[str, Any]]] = {vid: [] for vid in feasible_ids}
    for row in reveal_rows:
        if row["variant_id"] in by_vid:
            by_vid[row["variant_id"]].append(row)
    obs_sum: dict[str, dict[str, Any]] = {}
    for vid in feasible_ids:
        rows = by_vid[vid]
        tots = [float(r["total_ms"]) for r in rows]
        prompts = [float(r["prompt_ms"]) for r in rows]
        decs = [float(r["decode_ms"]) for r in rows]
        tpots = [float(r["tpot_ms"]) for r in rows]
        hits = [float(r["expert_hit_pct"]) for r in rows if r.get("expert_hit_pct") is not None]
        obs_sum[vid] = {
            "n_rounds": len(rows),
            "total_ms": round(float(median(tots)), 2),
            "total_rel_mad_pct": round(_rel_mad_pct(tots), 3),
            "prompt_ms": round(float(median(prompts)), 2),
            "decode_ms": round(float(median(decs)), 2),
            "tpot_ms": round(float(median(tpots)), 3),
            "tpot_rel_mad_pct": round(_rel_mad_pct(tpots), 3),
            "expert_hit_pct": round(float(median(hits)), 2) if hits else None,
        }

    # --- Reference Gate 1: VRAM ---
    ref_vram_ok, ref_vram_apes = 0, []
    blind_vram_ok, blind_vram_apes = 0, []
    for cfg in CANDIDATE_CONFIGS:
        vid = cfg["variant_id"]
        o = vram_obs[vid]
        obs_ov = bool(o["overflow_or_failed"])
        if bool(vram_preds[vid]["exceeds_capacity"]) == obs_ov:
            ref_vram_ok += 1
        if (not bool(blind["vram_predictions"][vid]["feasible"])) == obs_ov:
            blind_vram_ok += 1
        if not obs_ov and o.get("vram_peak_mib"):
            om = float(o["vram_peak_mib"])
            ref_vram_apes.append(100.0 * abs(float(vram_preds[vid]["predicted_vram_mib"]) - om) / om)
            blind_vram_apes.append(100.0 * abs(float(blind["vram_predictions"][vid]["predicted_vram_mib"]) - om) / om)
    ref_vram_mape = round(sum(ref_vram_apes) / len(ref_vram_apes), 2)
    blind_vram_mape = round(sum(blind_vram_apes) / len(blind_vram_apes), 2)
    g1_pass = (ref_vram_ok == len(CANDIDATE_CONFIGS)) and (ref_vram_mape <= MAX_VRAM_MAPE_PCT)

    # --- Reference Gate 2: No-Prior Physical Envelope Coverage ---
    probe_prompt = float(median([float(r["prompt_ms"]) for r in probe_rows]))
    probe_decode = float(median([float(r["decode_ms"]) for r in probe_rows]))
    p_env = frozen["corner_envelopes"][BASELINE_ID]
    probe_in_env = (p_env["prompt_ms"]["min"] <= probe_prompt <= p_env["prompt_ms"]["max"]) and (
        p_env["decode_ms"]["min"] <= probe_decode <= p_env["decode_ms"]["max"]
    )
    ref_tot_cov = sum(
        1 for v in feasible_ids if frozen["corner_envelopes"][v]["total_ms"]["min"] <= obs_sum[v]["total_ms"] <= frozen["corner_envelopes"][v]["total_ms"]["max"]
    )
    ref_tpot_cov = sum(
        1 for v in feasible_ids if frozen["corner_envelopes"][v]["tpot_ms"]["min"] <= obs_sum[v]["tpot_ms"] <= frozen["corner_envelopes"][v]["tpot_ms"]["max"]
    )
    blind_tot_cov = sum(
        1 for v in feasible_ids if blind["uncertainty_envelopes"][v]["total_ms"]["min"] <= obs_sum[v]["total_ms"] <= blind["uncertainty_envelopes"][v]["total_ms"]["max"]
    )
    blind_tpot_cov = sum(
        1 for v in feasible_ids if blind["uncertainty_envelopes"][v]["tpot_ms"]["min"] <= obs_sum[v]["tpot_ms"] <= blind["uncertainty_envelopes"][v]["tpot_ms"]["max"]
    )
    g2_pass = probe_in_env and (ref_tot_cov >= 5) and (ref_tpot_cov >= 5)

    # --- Post-1-Probe Closed-Form Calibration (Zero Fit to Held-Out Configs) ---
    cal = calibrate_from_single_probe(probe_prompt, probe_decode)
    cal_scen = {"name": "post_1_probe", **cal}
    extract = _extract_metrics_factory(vram_preds)
    ref_post: dict[str, dict[str, float]] = {}
    for vid in feasible_ids:
        art = replay_with_artifacts(build_strata_workspace(CANDIDATE_MAP[vid], cal_scen).compile())
        objs, _ = extract(art, {"variant_id": vid}, cal_scen)
        ref_post[vid] = {k: round(float(v), 3) for k, v in objs.items()}

    # --- Gate 3 & Blind Agent Ranking Comparison ---
    obs_tot = {v: obs_sum[v]["total_ms"] for v in feasible_ids}
    obs_tpot = {v: obs_sum[v]["tpot_ms"] for v in feasible_ids}
    ref_pred_tot = {v: ref_post[v]["total_ms"] for v in feasible_ids}
    ref_pred_tpot = {v: ref_post[v]["tpot_ms"] for v in feasible_ids}
    blind_pred_tot = {v: float(blind["nominal_predictions"][v]["total_ms"]) for v in feasible_ids}
    blind_pred_tpot = {v: float(blind["nominal_predictions"][v]["tpot_ms"]) for v in feasible_ids}

    def _regret(obs_m: dict[str, float], sl: list[str]) -> float:
        best = min(obs_m.values())
        got = min(obs_m[v] for v in sl if v in obs_m)
        return round(100.0 * (got - best) / best, 3)

    ref_sl_tot = frozen["recommended_shortlists"]["total_ms"]
    ref_sl_tpot = frozen["recommended_shortlists"]["tpot_ms"]
    blind_sl_tot = blind["shortlist_makespan"]["shortlist_ids"]
    blind_sl_tpot = blind["shortlist_tpot"]["shortlist_ids"]

    ref_tot_reg = _regret(obs_tot, ref_sl_tot)
    ref_tpot_reg = _regret(obs_tpot, ref_sl_tpot)
    blind_tot_reg = _regret(obs_tot, blind_sl_tot)
    blind_tpot_reg = _regret(obs_tpot, blind_sl_tpot)

    ref_pw_tot = _pairwise_acc(obs_tot, ref_pred_tot)
    ref_pw_tpot = _pairwise_acc(obs_tpot, ref_pred_tpot)
    blind_pw_tot = _pairwise_acc(obs_tot, blind_pred_tot)
    blind_pw_tpot = _pairwise_acc(obs_tpot, blind_pred_tpot)

    g3_pass = (ref_tot_reg <= MAX_REGRET_PCT) and (ref_tpot_reg <= MAX_REGRET_PCT) and (ref_pw_tot["accuracy_pct"] >= MIN_PAIRWISE_ACC_PCT)

    # --- Gate 4: Quantitative MAPE & Execution Integrity ---
    ref_tot_apes = {v: round(100.0 * abs(ref_pred_tot[v] - obs_tot[v]) / obs_tot[v], 2) for v in feasible_ids}
    ref_tpot_apes = {v: round(100.0 * abs(ref_pred_tpot[v] - obs_tpot[v]) / obs_tpot[v], 2) for v in feasible_ids}
    blind_tot_apes = {v: round(100.0 * abs(blind_pred_tot[v] - obs_tot[v]) / obs_tot[v], 2) for v in feasible_ids}
    blind_tpot_apes = {v: round(100.0 * abs(blind_pred_tpot[v] - obs_tpot[v]) / obs_tpot[v], 2) for v in feasible_ids}

    ref_tot_mape = round(sum(ref_tot_apes.values()) / len(ref_tot_apes), 2)
    ref_tpot_mape = round(sum(ref_tpot_apes.values()) / len(ref_tpot_apes), 2)
    blind_tot_mape = round(sum(blind_tot_apes.values()) / len(blind_tot_apes), 2)
    blind_tpot_mape = round(sum(blind_tpot_apes.values()) / len(blind_tpot_apes), 2)
    max_mad = round(max(max(obs_sum[v]["total_rel_mad_pct"], obs_sum[v]["tpot_rel_mad_pct"]) for v in feasible_ids), 3)
    simpy_status = frozen["study_report"]["simpy_parity"]["status"]
    g4_pass = (ref_tot_mape <= MAX_POST_PROBE_MAPE_PCT) and (simpy_status == "passed") and (max_mad <= MAX_MAD_PCT)

    return {
        "schema": 1,
        "study_id": STUDY_ID,
        "frozen_envelope_sha256": frozen["frozen_envelope_sha256"],
        "gates_passed": sum(1 for g in (g1_pass, g2_pass, g3_pass, g4_pass) if g),
        "gates_total": 4,
        "gates": {
            "gate1_vram": {"pass": g1_pass, "class_correct": ref_vram_ok, "class_total": 7, "feasible_vram_mape_pct": ref_vram_mape},
            "gate2_envelope": {"pass": g2_pass, "probe_in_env": probe_in_env, "total_covered": ref_tot_cov, "tpot_covered": ref_tpot_cov},
            "gate3_ranking": {
                "pass": g3_pass,
                "total_regret_pct": ref_tot_reg,
                "tpot_regret_pct": ref_tpot_reg,
                "pairwise_total": ref_pw_tot,
                "pairwise_tpot": ref_pw_tpot,
            },
            "gate4_accuracy": {
                "pass": g4_pass,
                "calibrated_params": cal,
                "total_mape_pct": ref_tot_mape,
                "tpot_mape_pct": ref_tpot_mape,
                "total_ape_by_variant": ref_tot_apes,
                "tpot_ape_by_variant": ref_tpot_apes,
                "max_rel_mad_pct": max_mad,
                "simpy_parity": simpy_status,
            },
        },
        "blind_agent_score": {
            "vram_class_correct": blind_vram_ok,
            "vram_class_total": 7,
            "feasible_vram_mape_pct": blind_vram_mape,
            "envelope_total_covered": blind_tot_cov,
            "envelope_tpot_covered": blind_tpot_cov,
            "shortlist_total_regret_pct": blind_tot_reg,
            "shortlist_tpot_regret_pct": blind_tpot_reg,
            "pairwise_total": blind_pw_tot,
            "pairwise_tpot": blind_pw_tpot,
            "zero_shot_nominal_total_mape_pct": blind_tot_mape,
            "zero_shot_nominal_tpot_mape_pct": blind_tpot_mape,
            "zero_shot_total_ape_by_variant": blind_tot_apes,
            "simpy_parity": blind["simpy_parity"]["status"],
        },
        "observed_summary": obs_sum,
        "reference_post_probe_predictions": ref_post,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze, verify, or score the v0.4 live Strata migration study.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--verify-simpy-sample", type=int, default=4)
    args = parser.parse_args(argv)
    if args.freeze:
        p = freeze_study(verify_simpy_sample=args.verify_simpy_sample)
        print(json.dumps({
            "action": "freeze",
            "frozen_envelope_sha256": p["frozen_envelope_sha256"],
            "study_digest": p["study_report"]["study_digest"],
            "simpy_parity": p["study_report"]["simpy_parity"]["status"],
            "recommended_shortlists": p["recommended_shortlists"],
        }, indent=2, sort_keys=True))
        return 0
    if args.verify:
        print(json.dumps(verify_frozen(verify_simpy_sample=args.verify_simpy_sample), indent=2, sort_keys=True))
        return 0
    print(json.dumps(score_study(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
