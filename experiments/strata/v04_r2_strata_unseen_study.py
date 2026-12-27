"""Freeze, verify, and score the Round-2 unseen decode-heavy v0.4 Strata study.

Mathematical Model:
    Validates InfraRig ``v0.4`` (``9924cb5``) upgrades natively on an unseen
    decode-heavy Windows Strata benchmark (``Nemotron-3.5-Super-120B-A12B-NVFP4``,
    ``prompt_tokens=512``, ``output_tokens=128``, ``max_context=4096``, ``--prefetch 1``,
    ``--temp 0``) on RTX 5090 D (``32,579 MiB`` total / ``30,991 MiB`` exact usable,
    ``63.37 GiB`` visible / ``55.84 GiB`` free Host RAM):

    1. **Native Decoupled Latent-MoE & Host-RAM Pinning Audit:**
       Builds ``ModelArch`` via ``ModelArch.from_hf_config()`` using
       ``hybrid_override_pattern`` (``8 *``, ``40 M``, ``40 E``) and
       ``moe_latent_size=1024`` (with ``mlp_matrices=2`` for ReLU^2 experts),
       yielding exact derived routed expert bytes:
           B_routed = 40 * 2 * 1024 * 2688 * 512 * (9/16) = 63,417,876,480 B (59.0625 GiB).
       Passes exact ``usable_capacity_bytes = 30,991 * 1024^2``,
       ``host_memory_bytes = int(55.84 * 1024^3)``, and
       ``offload_weight_bytes = B_routed`` into ``estimate_memory_budget()`` and
       ``audit_model_migration()``, natively emitting ``host_pin_overflow:target``
       with ``recommended_h2d_floor_gbps = 1.0``.

    2. **Pure-Catalog v0.4 Hybrid Expert-Cache DES Topology:**
       Replaces custom transfer approximations with the three ``v0.4`` catalog blocks:
       - ``batch_fork@1`` + ``batch_join@1(branches=2)`` for parallel GPU compute
         versus H2D prefetch overlap (``max(T_gpu, T_pcie)`` per forward step);
       - ``expert_cache_op@1`` bound to shared ``pcie_h2d`` ``Flow`` (``B/ns``),
         evaluating analytical coupon-collector occupancy and skewed LRU hit rate:
             E_active = (1 - s) * E_unif(N, K, T) + s * K,
             h(S, T)  = f_res + (1 - f_res) * s * min(1, S / E_active),
             misses   = L_moe * E_active * (1 - h),
             bytes    = misses * B_e,
         with zero hard-coded Round-1 hit rates;
       - ``spec_batcher@1`` (via ``spec_serving_batcher(..., use_cache=False)``) for
         ``spec=2`` and ``spec=3`` with zero dummy ``prefix_cache@1`` wiring and an
         explicit 1-layer MTP draft chain on ``draft_dispatch`` / ``draft_done``.

    3. **Host-Pin-Aware No-Prior Sensitivity & Unclamped 1-Probe Calibration:**
       Sweeps ``pcie_h2d_bw_gbs in [1.0, 2.0, 5.0, 15.0, 52.0]``,
       ``routing_skew_bps in [0, 3000, 6000, 8500]``, and full-domain
       ``spec_accept_distribution`` across ``[1, draft+1]`` for ``spec=2`` and
       ``spec=3``. Selects Top-1 probe via ``plan_discriminating_probes()`` and
       computes ``K=2`` Minimax-Regret shortlists via ``select_shortlist()``
       (verifying zero unanimously dominated candidates in slot 2).

       Given the Top-1 probe's ``(obs_prompt_ms, obs_decode_ms)``, infers
       ``(bw_eff, routing_skew_bps)`` by minimizing the exact log-space residual
       against ``expert_cache_op@1``'s analytical ``(bytes_p(s), bytes_d(s))`` over
       ``s in [0, 9500]`` bps with closed-form geometric-mean bandwidth:
           bw_eff = clip(sqrt((bytes_p(s) / T_p) * (bytes_d(s) / T_d)), 0.25, 60.0) GB/s,
       (unclamped down to ``0.25 GB/s``, never clamped at ``8 GB/s``), then
       extrapolates zero-fit to all 6 feasible configs through the identical
       ``expert_cache_op@1`` DES model.

Reference(s):
    - ``experiments/strata/V04_R2_STRATA_UNSEEN_PROTOCOL.md``
    - ``experiments/strata/v04_strata_migration_study.py`` (Round-1 baseline)
    - ``infrarig/library/arch.py`` & ``infrarig/library/research.py``
    - ``infrarig/components/operators/moe.py`` & ``infrarig/components/operators/pipeline.py``
    - ``infrarig/components/device/batching.py``
    - ``infrarig/analysis/dse.py`` & ``infrarig/analysis/uncertainty.py``

Applicability:
    Pure-CPU prospective freeze, integrity verification (including ``SimPyScheduler``
    parity on all 6 feasible configs), and side-by-side post-reveal scoring of both
    the Formal ``v0.4-R2`` Reference and the isolated Round-2 Blind External Agent
    (``experiments/strata/agent_blind_trial_r2/out/predictions.json``) against live
    RTX 5090 D Strata measurements.

Simplifications & Omissions:
    - Primary ``expert_cache_op@1`` model shares one ``routing_skew_bps`` parameter
      across prefill and decode without per-phase skew overrides; a separate
      two-phase diagnostic is computed post-reveal in ``--score`` without affecting
      Gate 4 scoring.
    - Approximates Strata's ``--prefetch 1`` async overlap as parallel GPU-compute
      vs PCIe-H2D flow branches (``max(T_gpu, T_pcie)``) per step without modeling
      per-layer staging ring stalls or dynamic OS standby-RAM cache warming.
    - No-prior envelopes are deterministic physical-domain bounds, NOT statistical CIs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

from examples.hybrid_moe_serving import HYBRID_MOE_HF_CONFIG, QUANT_NVFP4
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec, select_shortlist
from infrarig.analysis.research import HypothesisSpec, ProbeCandidate
from infrarig.analysis.uncertainty import (
    UncertainFactor,
    spec_accept_distribution,
)
from infrarig.components.operators.moe import (
    _expected_active_experts,
    _expert_cache_hit_rate,
)
from infrarig.library import (
    BF16,
    FP32,
    GPU,
    NVFP4,
    DispatchSpec,
    DraftMemorySpec,
    DType,
    EfficiencySpec,
    ModelArch,
    QuantPolicy,
    QuantRule,
    Workspace,
    derive_layer_params,
    device,
    estimate_memory_budget,
    subsystem,
)
from infrarig.library.blocks import (
    batch_fork,
    batch_join,
    elementwise_op,
    expert_cache_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    launch_overhead_op,
    linear_attn_op,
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
PROTOCOL_PATH = ROOT / "V04_R2_STRATA_UNSEEN_PROTOCOL.md"
FROZEN_PATH = ROOT / "v04_r2_strata_unseen_frozen.json"
PROMPT_IDS_PATH = ROOT / "data" / "v04_r2_unseen_prompt_ids.txt"
BLIND_AGENT_R2_PRED_PATH = ROOT / "agent_blind_trial_r2" / "out" / "predictions.json"
DEFAULT_PROBE_OBS_PATH = ROOT / "data" / "v04_r2_probe_observed.jsonl"
DEFAULT_REVEAL_OBS_PATH = ROOT / "data" / "v04_r2_reveal_observed.jsonl"
DEFAULT_VRAM_OBS_PATH = ROOT / "data" / "v04_r2_vram_observed.json"

STUDY_ID = "v04-r2-strata-unseen"
MILESTONE = "v0.4-R2"
BASELINE_ID = "r2_s144_c512_nospec"

VRAM_TOTAL_MIB = 32_579
VRAM_USABLE_MIB = 30_991
USABLE_CAPACITY_BYTES = VRAM_USABLE_MIB * 1024 * 1024
HIGH_WATERMARK_BPS = 9_200

HOST_RAM_VISIBLE_GIB = 63.37
HOST_RAM_FREE_GIB = 55.84
HOST_MEMORY_BYTES = int(HOST_RAM_FREE_GIB * 1024**3)
HOST_PIN_FRACTION_BPS = 10_000  # Exact free RAM ceiling; still < 59.0625 GiB routed experts.

PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
MAX_CONTEXT = 4096
PAGE_SIZE = 16

# Nemotron-3.5-Super-120B-A12B-NVFP4 static geometry (8 GQA '*', 40 SSM 'M', 40 Latent-MoE 'E').
NEMOTRON_HYBRID_PATTERN = ("ME" * 5 + "*") * 8  # 88 layers: 8 '*', 40 'M', 40 'E'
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
EXPERT_RAW_BYTES = NEMOTRON_LATENT * NEMOTRON_EXPERT_FFN * 2 * 9 // 16  # 3,096,576 B
EXPERT_ALIGN_BYTES = 65_536  # 64 KiB alignment + slot metadata
EXPERT_SLOT_BYTES = EXPERT_RAW_BYTES + EXPERT_ALIGN_BYTES  # 3,162,112 B
EXPECTED_ROUTED_EXPERT_BYTES = NEMOTRON_MOE_LAYERS * NEMOTRON_EXPERTS * EXPERT_RAW_BYTES  # 59.0625 GiB
RESIDENT_NON_EXPERT_BYTES = 5_580 * 1024**2
SSM_40L_FP32_BYTES = 160 * 1024**2
MTP_DRAFT_NON_EXPERT_BYTES = 100 * 1024**2
MTP_DRAFT_WS_BYTES = 256 * 1024**2

NEMOTRON_HF_CONFIG: dict[str, Any] = {
    "hidden_size": NEMOTRON_HIDDEN,
    "num_hidden_layers": 88,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": NEMOTRON_VOCAB,
    "hybrid_override_pattern": NEMOTRON_HYBRID_PATTERN,
    "linear_num_key_heads": 8,
    "linear_num_value_heads": 128,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 64,
    "n_routed_experts": NEMOTRON_EXPERTS,
    "num_experts_per_tok": NEMOTRON_TOP_K,
    "moe_latent_size": NEMOTRON_LATENT,
    "moe_intermediate_size": NEMOTRON_EXPERT_FFN,
    "shared_expert_intermediate_size": NEMOTRON_SHARED_FFN,
}

BW_SWEEP_GRID = (1.0, 2.0, 5.0, 15.0, 52.0)
SKEW_SWEEP_GRID = (0, 3000, 6000, 8500)
SPEC_FRAC_SWEEP_GRID = (0.0, 0.5, 1.0)
CALIB_BW_FLOOR_GBS = 0.25
CALIB_BW_CEIL_GBS = 60.0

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
    compute_rates={
        "fp16": 209_500,
        "bf16": 209_500,
        "int8": 419_000,
        "fp8": 419_000,
        "fp4": 1_187_500,
    },
    memory_bytes=VRAM_TOTAL_MIB * 1024**2,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)
Q8_0_WT = DType("q8_0", "17/2", "fp16")
NEMOTRON_QUANT = QuantPolicy(
    weight=NVFP4,
    activation=BF16,
    kv_cache=BF16,
    recurrent_state=FP32,
    overrides={
        "full_proj": QuantRule(weight=Q8_0_WT, activation=BF16, compute_key="fp16"),
        "lm_head": QuantRule(weight=Q8_0_WT, activation=BF16, compute_key="fp16"),
    },
)

CANDIDATE_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "variant_id": "r2_s224_c512_nospec",
        "label": "Strata R2 slots=224 chunk=512 spec=0 (overflow check)",
        "expert_slots": 224,
        "chunk": 512,
        "spec": 0,
        "metric_focus": ("vram_util_bps", "tpot_ms"),
    },
    {
        "variant_id": "r2_s96_c512_nospec",
        "label": "Strata R2 slots=96 chunk=512 spec=0 (high headroom)",
        "expert_slots": 96,
        "chunk": 512,
        "spec": 0,
        "metric_focus": ("vram_util_bps", "total_ms"),
    },
    {
        "variant_id": "r2_s144_c512_nospec",
        "label": "Strata R2 slots=144 chunk=512 spec=0 (baseline)",
        "expert_slots": 144,
        "chunk": 512,
        "spec": 0,
        "metric_focus": ("total_ms", "tpot_ms"),
    },
    {
        "variant_id": "r2_s180_c512_nospec",
        "label": "Strata R2 slots=180 chunk=512 spec=0 (max slots)",
        "expert_slots": 180,
        "chunk": 512,
        "spec": 0,
        "metric_focus": ("total_ms", "tpot_ms"),
    },
    {
        "variant_id": "r2_s180_c128_nospec",
        "label": "Strata R2 slots=180 chunk=128 spec=0 (4-chunk prefill)",
        "expert_slots": 180,
        "chunk": 128,
        "spec": 0,
        "metric_focus": ("prompt_ms", "tpot_ms"),
    },
    {
        "variant_id": "r2_s156_c512_spec2",
        "label": "Strata R2 slots=156 chunk=512 spec=2 (MTP draft=2)",
        "expert_slots": 156,
        "chunk": 512,
        "spec": 2,
        "metric_focus": ("tpot_ms", "total_ms"),
    },
    {
        "variant_id": "r2_s144_c512_spec3",
        "label": "Strata R2 slots=144 chunk=512 spec=3 (MTP draft=3)",
        "expert_slots": 144,
        "chunk": 512,
        "spec": 3,
        "metric_focus": ("tpot_ms", "total_ms"),
    },
)
CANDIDATE_MAP = {c["variant_id"]: c for c in CANDIDATE_CONFIGS}

HYPOTHESIS_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "hypothesis_id": "H_unpinned_low_skew",
        "description": "Unpinned mmap (1.0 GB/s) + low routing skew (3000 bps)",
        "pcie_h2d_bw_gbs": 1.0,
        "routing_skew_bps": 3000,
        "spec_accept_frac": 0.5,
        "predicted_decision": "r2_s180_c512_nospec",
    },
    {
        "hypothesis_id": "H_unpinned_high_skew",
        "description": "Unpinned mmap (1.3 GB/s) + high routing skew (8500 bps)",
        "pcie_h2d_bw_gbs": 1.3,
        "routing_skew_bps": 8500,
        "spec_accept_frac": 0.5,
        "predicted_decision": "r2_s180_c512_nospec",
    },
    {
        "hypothesis_id": "H_mid_staging_mid_skew",
        "description": "Mid staging (5.0 GB/s) + moderate routing skew (6000 bps)",
        "pcie_h2d_bw_gbs": 5.0,
        "routing_skew_bps": 6000,
        "spec_accept_frac": 0.5,
        "predicted_decision": "r2_s180_c512_nospec",
    },
    {
        "hypothesis_id": "H_fast_pcie_spec3_ceiling",
        "description": "Pinned PCIe (52.0 GB/s) + mid skew (6000 bps) + ceiling spec accept",
        "pcie_h2d_bw_gbs": 52.0,
        "routing_skew_bps": 6000,
        "spec_accept_frac": 1.0,
        "predicted_decision": "r2_s144_c512_spec3",
    },
    {
        "hypothesis_id": "H_fast_pcie_uniform_floor",
        "description": "Pinned PCIe (52.0 GB/s) + uniform routing (0 bps) + floor spec accept",
        "pcie_h2d_bw_gbs": 52.0,
        "routing_skew_bps": 0,
        "spec_accept_frac": 0.0,
        "predicted_decision": "r2_s180_c512_nospec",
    },
)


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    files = (PROTOCOL_PATH, Path(__file__).resolve(), PROMPT_IDS_PATH)
    return {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): _sha256_file(p) for p in files}


def build_nemotron_arch() -> tuple[ModelArch, dict[str, Any]]:
    """Build Nemotron-3.5-Super-120B-A12B-NVFP4 via ``ModelArch.from_hf_config()``.

    Mathematical Model:
        Parses the 88-character ``hybrid_override_pattern`` (``8 *``, ``40 M``,
        ``40 E``) and ``moe_latent_size=1024``, sets ``mlp_matrices=2`` for ReLU^2
        two-matrix experts, and asserts exact derived routed expert bytes equal
        ``40 * 2 * 1024 * 2688 * 512 * (9/16) = 63,417,876,480 B (59.0625 GiB)``.

    Reference(s):
        ``infrarig/library/arch.py`` (``ModelArch.from_hf_config``,
        ``derive_layer_params``).

    Applicability:
        Single-rank unsharded architecture derivation and migration auditing.

    Simplifications & Omissions:
        Sets ``mlp_matrices=2`` explicitly because HuggingFace config schemas omit
        the two-matrix ReLU^2 expert flag.
    """
    assert len(NEMOTRON_HYBRID_PATTERN) == 88
    assert NEMOTRON_HYBRID_PATTERN.count("*") == NEMOTRON_GQA_LAYERS
    assert NEMOTRON_HYBRID_PATTERN.count("M") == NEMOTRON_SSM_LAYERS
    assert NEMOTRON_HYBRID_PATTERN.count("E") == NEMOTRON_MOE_LAYERS

    arch = replace(ModelArch.from_hf_config(NEMOTRON_HF_CONFIG), mlp_matrices=2)
    derived = derive_layer_params(arch, GPU_5090D_STRATA, NEMOTRON_QUANT)

    moe_p = derived["moe_ffn"]
    w_bpe = Fraction(moe_p["weight_bits"]) / 8
    routed_bytes = int(
        moe_p["layers"]
        * moe_p["matrices_per_expert"]
        * moe_p["hidden_size"]
        * moe_p["moe_intermediate_size"]
        * moe_p["num_experts"]
        * w_bpe
    )
    if routed_bytes != EXPECTED_ROUTED_EXPERT_BYTES:
        raise AssertionError(
            f"derived routed expert bytes {routed_bytes} != expected {EXPECTED_ROUTED_EXPERT_BYTES}"
        )
    summary_info = {
        "full_attn_layers": arch.full_attn_layers,
        "linear_attn_layers": arch.linear_attn_layers,
        "moe_layers": arch.moe_layers,
        "dense_ffn_layers": arch.dense_ffn_layers,
        "moe_latent_size": arch.moe_latent_size,
        "mlp_matrices": arch.mlp_matrices,
        "routed_expert_bytes": routed_bytes,
        "routed_expert_gib": round(routed_bytes / 1024**3, 6),
        "total_weight_bytes": int(derived["summary"]["total_weight_bytes"]),
        "total_weight_gib": round(derived["summary"]["total_weight_bytes"] / 1024**3, 4),
        "kv_bytes_per_token": int(derived["summary"]["kv_bytes_per_token"]),
        "linear_state_bytes_per_seq": int(derived["summary"]["linear_state_bytes_per_seq"]),
    }
    return arch, summary_info


def _runtime_scratch_bytes(chunk: int) -> int:
    # Keep Round-1 chunk scratchpad schedule unchanged (zero ad-hoc Round-2 tuning).
    if chunk <= 256:
        return int(1.2 * 1024**3)
    if chunk <= 1024:
        return int(1.5 * 1024**3)
    return int(2.0 * 1024**3)


def compute_vram_predictions(arch_info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compute exact pre-measurement VRAM and host-pin budgets for all 7 R2 configs."""
    out: dict[str, dict[str, Any]] = {}
    kv_bpt = int(arch_info["kv_bytes_per_token"])
    lin_bps = int(arch_info["linear_state_bytes_per_seq"])
    for cfg in CANDIDATE_CONFIGS:
        n_moe = NEMOTRON_MOE_LAYERS + (1 if int(cfg["spec"]) > 0 else 0)
        expert_cache_b = n_moe * int(cfg["expert_slots"]) * EXPERT_SLOT_BYTES
        rt_b = _runtime_scratch_bytes(int(cfg["chunk"]))
        draft_spec = (
            DraftMemorySpec(
                weight_bytes=MTP_DRAFT_NON_EXPERT_BYTES,
                workspace_and_graph_bytes=MTP_DRAFT_WS_BYTES,
            )
            if int(cfg["spec"]) > 0
            else None
        )
        offload_b = (NEMOTRON_EXPERTS - int(cfg["expert_slots"])) * n_moe * EXPERT_RAW_BYTES
        summary = {
            "total_weight_bytes": RESIDENT_NON_EXPERT_BYTES + expert_cache_b,
            "kv_bytes_per_token": kv_bpt,
            "linear_state_bytes_per_seq": lin_bps,
        }
        mb = estimate_memory_budget(
            summary,
            GPU_5090D_STRATA,
            kv_total_tokens=MAX_CONTEXT,
            recurrent_state_slots=1,
            graph_and_runtime_bytes=rt_b,
            usable_capacity_bytes=USABLE_CAPACITY_BYTES,
            high_watermark_bps=HIGH_WATERMARK_BPS,
            draft_memory=draft_spec,
            host_memory_bytes=HOST_MEMORY_BYTES,
            host_pin_fraction_bps=HOST_PIN_FRACTION_BPS,
            offload_weight_bytes=offload_b,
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
            "n_moe_layers": n_moe,
            "predicted_vram_mib": round(mb.total_required_bytes / 1024**2, 2),
            "expert_cache_mib": round(expert_cache_b / 1024**2, 2),
            "offload_weight_gib": round(offload_b / 1024**3, 3),
            "host_pin_exceeds": bool(mb.host_pin_exceeds),
            "utilization_bps": int(mb.utilization_bps or 0),
            "exceeds_capacity": bool(mb.exceeds_capacity),
            "regime": regime,
        }
    return out


@subsystem
def _strata_r2_forward_subsystem(
    w, dev, pcie_flow, *, cfg: dict[str, Any], routing_skew_bps: int, eff: EfficiencySpec
):
    """Pure-catalog v0.4 parallel GPU compute vs ``expert_cache_op@1`` H2D subsystem."""
    scope = "gpu0"
    n_moe = NEMOTRON_MOE_LAYERS + (1 if int(cfg["spec"]) > 0 else 0)
    fork = w.add("fork", batch_fork(), scope=scope)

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
        elementwise_op(
            dev.memory(),
            bytes_per_token=10 * NEMOTRON_HIDDEN * 2,
            layers=88,
            mbu_bps=eff.elem_mbu_bps,
        ),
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
            routing_skew_bps=routing_skew_bps,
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

    # Branch 2: Native v0.4 analytical skewed LRU expert cache & H2D transfer.
    cache_op = w.add(
        "expert_cache",
        expert_cache_op(
            pcie_flow,
            num_experts=NEMOTRON_EXPERTS,
            top_k=NEMOTRON_TOP_K,
            cache_slots=int(cfg["expert_slots"]),
            expert_weight_bytes=EXPERT_RAW_BYTES,
            layers=n_moe,
            routing_skew_bps=routing_skew_bps,
            miss_overhead_ns=0,
            streams=1,
            stage="expert_h2d",
        ),
        scope="pcie",
    )

    join = w.add("join", batch_join(branches=2), scope=scope)
    fin = w.add("finish", step_finish(branches=1), scope=scope)
    w.connect(fork["next"], launch["work"])
    w.connect(fork["next"], cache_op["work"])
    w.connect(head["next"], join["work"])
    w.connect(cache_op["next"], join["work"])
    w.connect(join["next"], fin["work"])
    return {"work": fork["work"], "done": fin["done"]}


def build_strata_r2_workspace(cfg: dict[str, Any], scenario: dict[str, Any]) -> Workspace:
    """Compile a pure-catalog ``v0.4`` Schema v1 ``Workspace`` for one R2 config."""
    bw_gbs = max(CALIB_BW_FLOOR_GBS, float(scenario["pcie_h2d_bw_gbs"]))
    routing_skew_bps = max(0, min(10_000, int(round(float(scenario["routing_skew_bps"])))))
    spec_frac = max(0.0, min(1.0, float(scenario.get("spec_accept_frac", 0.5))))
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
    bw_num = max(250, int(round(bw_gbs * 1000)))
    pcie = w.flow("pcie_h2d", "B/ns", f"{bw_num}/1000")

    spec_k = int(cfg["spec"])
    if spec_k > 0:
        target_mean = 1.0 + float(spec_k) * spec_frac
        dist = spec_accept_distribution(spec_k, target_mean=target_mean, family="truncated_geometric")
        sched = w.add(
            "sched",
            spec_serving_batcher(
                kv,
                max_num_batched_tokens=int(cfg["chunk"]),
                max_num_seqs=1,
                page_size=PAGE_SIZE,
                chunked_prefill=True,
                spec_draft_tokens=spec_k,
                spec_draft_steps=1,
                spec_accept_weights=list(dist.weights),
                use_cache=False,
            ),
            scope="host",
        )
        # Explicit 1-layer MTP draft chain on draft_dispatch / draft_done (no dummy prefix_cache).
        d_launch = w.add(
            "draft_launch",
            launch_overhead_op(
                kernels_per_step=8, eager_per_kernel_ns=5_000, graph_replay_ns=2_000, graph_max_tokens=8
            ),
            scope="gpu0",
        )
        d_proj = w.add(
            "draft_proj",
            gemm_op(
                dev.compute("matmul"),
                dev.memory(),
                in_features=NEMOTRON_HIDDEN,
                out_features=NEMOTRON_LATENT,
                layers=1,
                matrices=2,
                weight_bits=16,
                act_bits=16,
                precision_mult=1,
                mfu_bps=eff.gemm_mfu_bps,
                mbu_bps=eff.gemm_mbu_bps,
            ),
            scope="gpu0",
        )
        d_moe = w.add(
            "draft_moe",
            grouped_moe_op(
                dev.compute("moe"),
                dev.memory(),
                hidden_size=NEMOTRON_LATENT,
                moe_intermediate_size=NEMOTRON_EXPERT_FFN,
                num_experts=NEMOTRON_EXPERTS,
                top_k=NEMOTRON_TOP_K,
                shared_intermediate_size=0,
                layers=1,
                matrices_per_expert=2,
                weight_bits="9/2",
                act_bits=16,
                routing_skew_bps=routing_skew_bps,
                precision_mult=GPU_5090D_STRATA.precision_mult("fp4", op_kind="moe"),
                mfu_bps=eff.moe_mfu_bps,
                mbu_bps=eff.moe_mbu_bps,
            ),
            scope="gpu0",
        )
        d_fin = w.add("draft_finish", step_finish(branches=1), scope="gpu0")
        w.connect(sched["draft_dispatch"], d_launch["work"])
        w.connect(d_launch["next"], d_proj["work"])
        w.connect(d_proj["next"], d_moe["work"])
        w.connect(d_moe["next"], d_fin["work"])
        w.connect(d_fin["done"], sched["draft_done"])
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

    fwd = w.add(
        "forward",
        _strata_r2_forward_subsystem(dev, pcie, cfg=cfg, routing_skew_bps=routing_skew_bps, eff=eff),
    )
    src = w.add("client", request_source(), scope="client")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])
    w.send(0, src["arrive"], ("r0", PROMPT_TOKENS, OUTPUT_TOKENS, "", 64, 0))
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


def _probe_h2d_bytes(skew_bps: int, *, slots: int = 144, chunk: int = 512) -> tuple[float, float]:
    """Exact ``expert_cache_op@1`` prefill and decode H2D bytes for a single baseline probe."""
    n_chunks = math.ceil(PROMPT_TOKENS / chunk)
    rem = PROMPT_TOKENS
    p_bytes = 0.0
    for _ in range(n_chunks):
        tok = min(chunk, rem)
        rem -= tok
        ap = _expected_active_experts(NEMOTRON_EXPERTS, NEMOTRON_TOP_K, tok, skew_bps)
        hp = _expert_cache_hit_rate(
            num_experts=NEMOTRON_EXPERTS,
            cache_slots=slots,
            active_experts=ap,
            routing_skew_bps=skew_bps,
            is_prefill=True,
            prefill_hit_bps=None,
            decode_hit_bps=None,
        )
        p_bytes += float(NEMOTRON_MOE_LAYERS * ap * (1 - hp) * EXPERT_RAW_BYTES)

    ad = _expected_active_experts(NEMOTRON_EXPERTS, NEMOTRON_TOP_K, 1, skew_bps)
    hd = _expert_cache_hit_rate(
        num_experts=NEMOTRON_EXPERTS,
        cache_slots=slots,
        active_experts=ad,
        routing_skew_bps=skew_bps,
        is_prefill=False,
        prefill_hit_bps=None,
        decode_hit_bps=None,
    )
    d_bytes = float((OUTPUT_TOKENS - 1) * NEMOTRON_MOE_LAYERS * ad * (1 - hd) * EXPERT_RAW_BYTES)
    return p_bytes, d_bytes


def calibrate_from_single_probe(
    obs_prompt_ms: float, obs_decode_ms: float
) -> dict[str, float | int]:
    """Unclamped closed-form 1-probe calibration inferring ``(bw_eff, routing_skew_bps)``.

    Mathematical Model:
        For the Top-1 baseline probe ``r2_s144_c512_nospec`` (``slots=144``, ``chunk=512``,
        ``512`` prompt + ``128`` output tokens), evaluates exact ``expert_cache_op@1``
        phase byte totals ``(B_p(s), B_d(s))`` over discrete ``s in [0, 9500]`` bps
        (step ``50`` bps). For each ``s``, the log-space least-squares effective link
        bandwidth (``B/ns == GB/s``) has exact closed form:
            bw*(s) = clip(sqrt((B_p(s) / T_p) * (B_d(s) / T_d)), 0.25, 60.0),
        minimizing:
            L(s) = (ln(B_p(s) / (bw*(s) * T_p)))^2 + (ln(B_d(s) / (bw*(s) * T_d)))^2.
        Lower bound is ``0.25 GB/s`` (never clamped at ``8.0 GB/s``) so unpinned host-RAM
        ``mmap`` staging regimes (~1 GB/s) are recovered directly from a single probe.

    Reference(s):
        ``infrarig/components/operators/moe.py`` (``_expected_active_experts``,
        ``_expert_cache_hit_rate``).

    Applicability:
        Zero-fit extrapolation from a single probe observation on ``r2_s144_c512_nospec``
        to all 6 feasible Round-2 configs via the identical ``expert_cache_op@1`` DES graph.

    Simplifications & Omissions:
        - Assumes PCIe H2D dominates both prefill and decode durations relative to GPU
          compute inside ``max(T_gpu, T_pcie)``.
        - Fits a single ``routing_skew_bps`` parameter shared across prefill and decode.
    """
    t_p_ns = max(float(obs_prompt_ms) * 1e6, 1.0)
    t_d_ns = max(float(obs_decode_ms) * 1e6, 1.0)
    best_loss = math.inf
    best_skew = 0
    best_bw = 1.0
    for s_bps in range(0, 9501, 50):
        bp, bd = _probe_h2d_bytes(s_bps, slots=144, chunk=512)
        if bp <= 0.0 or bd <= 0.0:
            continue
        bw_raw = math.sqrt((bp / t_p_ns) * (bd / t_d_ns))
        bw_eff = max(CALIB_BW_FLOOR_GBS, min(CALIB_BW_CEIL_GBS, bw_raw))
        lp = math.log((bp / bw_eff) / t_p_ns)
        ld = math.log((bd / bw_eff) / t_d_ns)
        loss = lp * lp + ld * ld
        if loss < best_loss:
            best_loss = loss
            best_skew = s_bps
            best_bw = bw_eff
    return {
        "pcie_h2d_bw_gbs": round(best_bw, 4),
        "routing_skew_bps": int(best_skew),
        "spec_accept_frac": 0.5,
    }


def _two_phase_skew_diagnostic(obs_prompt_ms: float, obs_decode_ms: float) -> dict[str, float | int]:
    """Secondary diagnostic: cold prefill ``bw_eff`` + implied decode hit rate on 1 probe."""
    bp_cold, _ = _probe_h2d_bytes(0, slots=144, chunk=512)
    bw_cold = max(CALIB_BW_FLOOR_GBS, min(CALIB_BW_CEIL_GBS, bp_cold / max(obs_prompt_ms * 1e6, 1.0)))
    max_dec_bytes = float((OUTPUT_TOKENS - 1) * NEMOTRON_MOE_LAYERS * NEMOTRON_TOP_K * EXPERT_RAW_BYTES)
    implied_miss = max(0.01, min(0.99, (obs_decode_ms * 1e6 * bw_cold) / max_dec_bytes))
    return {
        "cold_prefill_bw_gbs": round(bw_cold, 4),
        "implied_decode_hit_pct": round(100.0 * (1.0 - implied_miss), 2),
    }


def compute_gpu_solo_baseline_ms() -> dict[str, float]:
    """Compute GPU-only (infinite PCIe BW) prompt_ms and decode_ms on baseline."""
    cfg = CANDIDATE_MAP[BASELINE_ID]
    mod = build_strata_r2_workspace(
        cfg, {"name": "gpu_solo", "pcie_h2d_bw_gbs": 100_000.0, "routing_skew_bps": 6000}
    ).compile()
    art = replay_with_artifacts(mod)
    r = art["report"]["actor_reports"]["sched"]["requests"]["r0"]
    p_ms = float(r["ttft_ns"]) / 1e6
    tot_ms = float(r["completed_ns"]) / 1e6
    return {"gpu_prompt_ms": round(p_ms, 4), "gpu_decode_ms": round(tot_ms - p_ms, 4)}


def _build_uncertain_factors() -> list[UncertainFactor]:
    return [
        UncertainFactor(
            name="pcie_h2d_bw_gbs",
            kind="continuous",
            bounds=(BW_SWEEP_GRID[0], BW_SWEEP_GRID[-1]),
            unit="GB/s",
            description="Host-pin-aware H2D bandwidth grid spanning unpinned mmap (~1 GB/s) to PCIe Gen5 (52 GB/s).",
            scenarios=tuple(
                {
                    "label": f"bw_{bw:g}",
                    "value": float(bw),
                    "shape": "grid",
                    "payload": {"pcie_h2d_bw_gbs": float(bw)},
                }
                for bw in BW_SWEEP_GRID
            ),
        ),
        UncertainFactor(
            name="routing_skew_bps",
            kind="continuous",
            bounds=(float(SKEW_SWEEP_GRID[0]), float(SKEW_SWEEP_GRID[-1])),
            unit="bps",
            description="Analytical skewed LRU routing concentration parameter for expert_cache_op@1.",
            scenarios=tuple(
                {
                    "label": f"skew_{s}",
                    "value": float(s),
                    "shape": "grid",
                    "payload": {"routing_skew_bps": int(s)},
                }
                for s in SKEW_SWEEP_GRID
            ),
        ),
        UncertainFactor(
            name="spec_accept_frac",
            kind="spec_accept",
            bounds=(0.0, 1.0),
            unit="norm",
            description="Normalized full-domain speculative acceptance mean mapping to [1, draft+1] for spec=2 and spec=3.",
            scenarios=tuple(
                {
                    "label": f"spec_frac_{f:.2f}",
                    "value": float(f),
                    "shape": "floor" if f == 0.0 else "ceiling" if f == 1.0 else "geometric",
                    "payload": {"spec_accept_frac": float(f)},
                }
                for f in SPEC_FRAC_SWEEP_GRID
            ),
        ),
    ]


def build_frozen_payload(*, verify_simpy_sample: int = 6) -> dict[str, Any]:
    """Build complete pre-measurement Round-2 ``v0.4`` frozen study (zero GPU runs)."""
    arch, arch_info = build_nemotron_arch()
    src_profile = ModelProfile.from_hf_config(
        "qwen4_35b_a3b_nvfp4_sglang",
        HYBRID_MOE_HF_CONFIG,
        GPU_5090D_STRATA,
        quant=QUANT_NVFP4,
        kv_total_tokens=131_072,
        recurrent_state_slots=8,
        graph_and_runtime_bytes=2 * 1024**3,
        usable_capacity_bytes=USABLE_CAPACITY_BYTES,
        high_watermark_bps=HIGH_WATERMARK_BPS,
    )
    tgt_profile = ModelProfile(
        name="nemotron_120b_a12b_nvfp4_r2",
        arch=arch,
        device=GPU_5090D_STRATA,
        quant=NEMOTRON_QUANT,
        kv_total_tokens=MAX_CONTEXT,
        recurrent_state_slots=1,
        graph_and_runtime_bytes=int(1.5 * 1024**3),
        usable_capacity_bytes=USABLE_CAPACITY_BYTES,
        high_watermark_bps=HIGH_WATERMARK_BPS,
        host_memory_bytes=HOST_MEMORY_BYTES,
        host_pin_fraction_bps=HOST_PIN_FRACTION_BPS,
        offload_weight_bytes=EXPECTED_ROUTED_EXPERT_BYTES,
    )
    migration_audit = audit_model_migration(src_profile, tgt_profile)
    risks_by_id = {r["risk_id"]: r for r in migration_audit["negative_transfer_risks"]}
    if "host_pin_overflow:target" not in risks_by_id:
        raise AssertionError("expected audit_model_migration() to emit host_pin_overflow:target")
    h2d_floor = risks_by_id["host_pin_overflow:target"]["details"].get("recommended_h2d_floor_gbps")
    if float(h2d_floor) != 1.0:
        raise AssertionError(f"expected recommended_h2d_floor_gbps=1.0, got {h2d_floor!r}")

    vram_preds = compute_vram_predictions(arch_info)
    feasible_ids = [
        c["variant_id"] for c in CANDIDATE_CONFIGS if not vram_preds[c["variant_id"]]["exceeds_capacity"]
    ]
    if len(feasible_ids) != 6:
        raise AssertionError(f"expected 6 feasible configs, got {len(feasible_ids)}: {feasible_ids}")

    variants = [
        VariantSpec(
            variant_id=cfg["variant_id"],
            label=cfg["label"],
            build_model=lambda s, c=cfg: build_strata_r2_workspace(c, s),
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

    factors = _build_uncertain_factors()
    uncertainty_res = run_uncertainty_sensitivity(
        variants,
        extract_metrics,
        factors=factors,
        baseline_id=BASELINE_ID,
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        nominal={"pcie_h2d_bw_gbs": 5.0, "routing_skew_bps": 6000, "spec_accept_frac": 0.5},
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="total_ms",
        verify_simpy_sample=0,
    )

    # Full corner-to-corner physical envelope for every feasible variant (8 corners + center).
    corner_pts = [
        (bw, skew, sf)
        for bw in (BW_SWEEP_GRID[0], BW_SWEEP_GRID[-1])
        for skew in (SKEW_SWEEP_GRID[0], SKEW_SWEEP_GRID[-1])
        for sf in (0.0, 1.0)
    ] + [(5.0, 6000, 0.5)]
    corner_envelopes: dict[str, dict[str, dict[str, float]]] = {}
    for cfg in CANDIDATE_CONFIGS:
        vid = cfg["variant_id"]
        if vram_preds[vid]["exceeds_capacity"]:
            continue
        samples = []
        for bw, skew, sf in corner_pts:
            scen = {
                "name": f"c_{bw}_{skew}_{sf}",
                "pcie_h2d_bw_gbs": bw,
                "routing_skew_bps": skew,
                "spec_accept_frac": sf,
            }
            art = replay_with_artifacts(build_strata_r2_workspace(cfg, scen).compile())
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
            "routing_skew_bps": h["routing_skew_bps"],
            "spec_accept_frac": h["spec_accept_frac"],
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
    probe_defs = (
        ("probe_r2_s144_c512_nospec", "r2_s144_c512_nospec", 1.0, "Single run 512p+128g on r2_s144_c512_nospec"),
        ("probe_r2_s180_c128_nospec", "r2_s180_c128_nospec", 1.1, "Single run 512p+128g on r2_s180_c128_nospec"),
        ("probe_r2_s144_c512_spec3", "r2_s144_c512_spec3", 1.2, "Single run 512p+128g on r2_s144_c512_spec3"),
    )
    probes = [
        ProbeCandidate(pid, desc, cost=cost, metrics=("prompt_ms", "decode_ms"))
        for pid, _vid, cost, desc in probe_defs
    ]
    probe_preds: dict[str, dict[str, dict[str, float]]] = {}
    for hid, scen in scenarios.items():
        probe_preds[hid] = {}
        for pid, vid, _cost, _desc in probe_defs:
            art = replay_with_artifacts(build_strata_r2_workspace(CANDIDATE_MAP[vid], scen).compile())
            objs, _ = extract_metrics(art, {"variant_id": vid}, scen)
            probe_preds[hid][pid] = {
                "prompt_ms": round(float(objs["prompt_ms"]), 3),
                "decode_ms": round(float(objs["decode_ms"]), 3),
            }

    ack_risks = {
        r["risk_id"]: (
            "Acknowledged v0.4 audit risk; mitigated via CPU/GPU expert_cache_op@1, "
            "host-pin-aware [1.0, 52.0] GB/s sensitivity, and unclamped 1-probe calibration."
        )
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
        diff_scenario_id="H_mid_staging_mid_skew",
        migration_audit=migration_audit,
        acknowledged_risks=ack_risks,
        hypotheses=hypotheses,
        probes=probes,
        probe_predictions=probe_preds,
        decision_regret_span=1.0,
        verify_simpy_sample=verify_simpy_sample,
    )

    # Verify SimPyScheduler parity across ALL 6 feasible configs when requested.
    simpy_feasible_check: dict[str, Any] = {"status": "not_run", "checked": 0, "mismatches": []}
    if verify_simpy_sample > 0:
        from infrarig.core.schedulers import HeapScheduler, SimPyScheduler

        nom_scen = {"name": "parity_nominal", "pcie_h2d_bw_gbs": 5.0, "routing_skew_bps": 6000, "spec_accept_frac": 0.5}
        mismatches = []
        for vid in feasible_ids:
            mod = build_strata_r2_workspace(CANDIDATE_MAP[vid], nom_scen).compile()
            heap_art = replay_with_artifacts(mod, scheduler=HeapScheduler)
            simpy_art = replay_with_artifacts(mod, scheduler=SimPyScheduler)
            h_end = heap_art["report"]["simulation_end_ns"]
            s_end = simpy_art["report"]["simulation_end_ns"]
            h_ec = heap_art["report"]["actor_reports"]["forward/expert_cache"]
            s_ec = simpy_art["report"]["actor_reports"]["forward/expert_cache"]
            if h_end != s_end or h_ec != s_ec:
                mismatches.append({"variant_id": vid, "heap_end": str(h_end), "simpy_end": str(s_end)})
        simpy_feasible_check = {
            "status": "passed" if not mismatches else "failed",
            "checked": len(feasible_ids),
            "variants": feasible_ids,
            "mismatches": mismatches,
        }

    # Compute K=2 Minimax-Regret shortlists natively via select_shortlist() and verify no dominated slot-2.
    from infrarig.analysis.dse import EvaluationRecord

    records_by_scen: dict[str, list[EvaluationRecord]] = {}
    for hid, scen in scenarios.items():
        recs = []
        for cfg in CANDIDATE_CONFIGS:
            vid = cfg["variant_id"]
            art = replay_with_artifacts(build_strata_r2_workspace(cfg, scen).compile())
            objs, _ = extract_metrics(art, {"variant_id": vid}, scen)
            status = "infeasible" if vram_preds[vid]["exceeds_capacity"] else "feasible"
            recs.append(
                EvaluationRecord(
                    candidate_id=vid,
                    scenario_id=hid,
                    params={"variant_id": vid},
                    objectives=objs,
                    constraints={"vram_util_bps": not vram_preds[vid]["exceeds_capacity"]},
                    status=status,
                )
            )
        records_by_scen[hid] = recs

    sl_total = select_shortlist(
        records_by_scen, objectives, budget_k=BUDGET_K, tie_fraction=TIE_FRACTION, primary_objective="total_ms"
    )
    sl_tpot = select_shortlist(
        records_by_scen, objectives, budget_k=BUDGET_K, tie_fraction=TIE_FRACTION, primary_objective="tpot_ms"
    )
    excl_total = {r["candidate_id"] for r in sl_total["unanimous_exclusions"]}
    excl_tpot = {r["candidate_id"] for r in sl_tpot["unanimous_exclusions"]}
    if any(cid in excl_total for cid in sl_total["shortlist_ids"]):
        raise AssertionError(f"total_ms shortlist contains unanimously excluded candidate: {sl_total['shortlist_ids']}")
    if any(cid in excl_tpot for cid in sl_tpot["shortlist_ids"]):
        raise AssertionError(f"tpot_ms shortlist contains unanimously excluded candidate: {sl_tpot['shortlist_ids']}")

    recommended_shortlists = {
        "total_ms": list(sl_total["shortlist_ids"]),
        "tpot_ms": list(sl_tpot["shortlist_ids"]),
    }

    payload: dict[str, Any] = {
        "schema": 1,
        "study_id": STUDY_ID,
        "milestone": MILESTONE,
        "baseline_id": BASELINE_ID,
        "sources": _source_hashes(),
        "nemotron_arch_derivation": arch_info,
        "host_pin_config": {
            "host_ram_visible_gib": HOST_RAM_VISIBLE_GIB,
            "host_ram_free_gib": HOST_RAM_FREE_GIB,
            "host_memory_bytes": HOST_MEMORY_BYTES,
            "host_pin_fraction_bps": HOST_PIN_FRACTION_BPS,
            "offload_weight_bytes": EXPECTED_ROUTED_EXPERT_BYTES,
            "recommended_h2d_floor_gbps": float(h2d_floor),
        },
        "gpu_solo_baseline": compute_gpu_solo_baseline_ms(),
        "vram_predictions": vram_preds,
        "migration_audit": migration_audit,
        "corner_envelopes": corner_envelopes,
        "uncertainty_sensitivity": {
            "study_digest": uncertainty_res["study_digest"],
            "sensitivity_report": uncertainty_res["sensitivity_report"],
        },
        "probe_predictions": probe_preds,
        "voi_top_probe_id": study_report["probe_plan"]["top_probe_id"],
        "top_probe_id": study_report["probe_plan"]["top_probe_id"],
        "recommended_shortlists": recommended_shortlists,
        "shortlist_details": {
            "total_ms": {
                "shortlist_ids": sl_total["shortlist_ids"],
                "worst_case_regret": sl_total["worst_case_regret"],
                "unanimous_excluded_ids": sorted(excl_total),
            },
            "tpot_ms": {
                "shortlist_ids": sl_tpot["shortlist_ids"],
                "worst_case_regret": sl_tpot["worst_case_regret"],
                "unanimous_excluded_ids": sorted(excl_tpot),
            },
        },
        "simpy_all_feasible_parity": simpy_feasible_check,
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


def freeze_study(*, verify_simpy_sample: int = 6) -> dict[str, Any]:
    payload = build_frozen_payload(verify_simpy_sample=verify_simpy_sample)
    FROZEN_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return payload


def verify_frozen(*, verify_simpy_sample: int = 6) -> dict[str, Any]:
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
    sp = recomp["simpy_all_feasible_parity"]["status"]
    if verify_simpy_sample > 0 and sp != "passed":
        raise AssertionError(f"SimPy parity failed across all feasible configs: {sp}")
    return {
        "verified": True,
        "frozen_envelope_sha256": exp_sha,
        "study_digest": frozen["study_report"]["study_digest"],
        "simpy_all_feasible_parity": recomp["simpy_all_feasible_parity"],
        "voi_top_probe_id": frozen["voi_top_probe_id"],
        "recommended_shortlists": frozen["recommended_shortlists"],
        "routed_expert_gib": frozen["nemotron_arch_derivation"]["routed_expert_gib"],
        "host_pin_overflow_risk": "host_pin_overflow:target"
        in {r["risk_id"] for r in frozen["migration_audit"]["negative_transfer_risks"]},
    }


def _rel_mad_pct(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    med = float(median(vals))
    if med <= 1e-12:
        return 0.0
    return 100.0 * float(median([abs(v - med) for v in vals])) / med


def _pairwise_acc(
    obs: dict[str, float], pred: dict[str, float], tie_fraction: float = TIE_FRACTION
) -> dict[str, Any]:
    ids = sorted(obs)
    dec, ok = 0, 0
    details = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            oa, ob = obs[a], obs[b]
            if min(oa, ob) <= 0 or abs(oa - ob) / min(oa, ob) <= tie_fraction:
                continue
            dec += 1
            pa, pb = pred[a], pred[b]
            hit = (oa < ob and pa < pb) or (oa > ob and pa > pb)
            if hit:
                ok += 1
            details.append(
                {
                    "pair": [a, b],
                    "obs": [round(oa, 2), round(ob, 2)],
                    "pred": [round(pa, 2), round(pb, 2)],
                    "correct": hit,
                }
            )
    return {
        "decidable": dec,
        "correct": ok,
        "accuracy_pct": round(100.0 * ok / dec, 2) if dec else 100.0,
        "details": details,
    }


def score_study(
    *,
    probe_obs_path: Path = DEFAULT_PROBE_OBS_PATH,
    reveal_obs_path: Path = DEFAULT_REVEAL_OBS_PATH,
    vram_obs_path: Path = DEFAULT_VRAM_OBS_PATH,
    blind_pred_path: Path = BLIND_AGENT_R2_PRED_PATH,
) -> dict[str, Any]:
    """Score Formal ``v0.4-R2`` Reference and Round-2 Blind External Agent side by side."""
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    vram_obs = json.loads(vram_obs_path.read_text(encoding="utf-8"))
    probe_rows = [json.loads(l) for l in probe_obs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    reveal_rows = [json.loads(l) for l in reveal_obs_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    vram_preds = frozen["vram_predictions"]
    feasible_ids = [
        c["variant_id"] for c in CANDIDATE_CONFIGS if not vram_preds[c["variant_id"]]["exceeds_capacity"]
    ]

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

    # --- Gate 1: VRAM ---
    ref_vram_ok, ref_vram_apes = 0, []
    for cfg in CANDIDATE_CONFIGS:
        vid = cfg["variant_id"]
        o = vram_obs[vid]
        obs_ov = bool(o["overflow_or_failed"])
        if bool(vram_preds[vid]["exceeds_capacity"]) == obs_ov:
            ref_vram_ok += 1
        if not obs_ov and o.get("vram_peak_mib"):
            om = float(o["vram_peak_mib"])
            ref_vram_apes.append(100.0 * abs(float(vram_preds[vid]["predicted_vram_mib"]) - om) / om)
    ref_vram_mape = round(sum(ref_vram_apes) / len(ref_vram_apes), 2)
    g1_pass = (ref_vram_ok == len(CANDIDATE_CONFIGS)) and (ref_vram_mape <= MAX_VRAM_MAPE_PCT)

    # --- Gate 2: No-Prior Physical Envelope Coverage ---
    probe_prompt = float(median([float(r["prompt_ms"]) for r in probe_rows]))
    probe_decode = float(median([float(r["decode_ms"]) for r in probe_rows]))
    p_env = frozen["corner_envelopes"][BASELINE_ID]
    probe_in_env = (p_env["prompt_ms"]["min"] <= probe_prompt <= p_env["prompt_ms"]["max"]) and (
        p_env["decode_ms"]["min"] <= probe_decode <= p_env["decode_ms"]["max"]
    )
    ref_tot_cov = sum(
        1
        for v in feasible_ids
        if frozen["corner_envelopes"][v]["total_ms"]["min"]
        <= obs_sum[v]["total_ms"]
        <= frozen["corner_envelopes"][v]["total_ms"]["max"]
    )
    ref_tpot_cov = sum(
        1
        for v in feasible_ids
        if frozen["corner_envelopes"][v]["tpot_ms"]["min"]
        <= obs_sum[v]["tpot_ms"]
        <= frozen["corner_envelopes"][v]["tpot_ms"]["max"]
    )
    g2_pass = probe_in_env and (ref_tot_cov >= 5) and (ref_tpot_cov >= 5)

    # --- Unclamped 1-Probe Calibration (Zero Fit to Held-Out Configs) ---
    cal = calibrate_from_single_probe(probe_prompt, probe_decode)
    cal_scen = {"name": "post_1_probe_unclamped", **cal}
    extract = _extract_metrics_factory(vram_preds)
    ref_post: dict[str, dict[str, float]] = {}
    for vid in feasible_ids:
        art = replay_with_artifacts(build_strata_r2_workspace(CANDIDATE_MAP[vid], cal_scen).compile())
        objs, _ = extract(art, {"variant_id": vid}, cal_scen)
        ref_post[vid] = {k: round(float(v), 3) for k, v in objs.items()}

    # --- Gate 3: Ranking & Shortlists ---
    obs_tot = {v: obs_sum[v]["total_ms"] for v in feasible_ids}
    obs_tpot = {v: obs_sum[v]["tpot_ms"] for v in feasible_ids}
    ref_pred_tot = {v: ref_post[v]["total_ms"] for v in feasible_ids}
    ref_pred_tpot = {v: ref_post[v]["tpot_ms"] for v in feasible_ids}

    def _regret(obs_m: dict[str, float], sl: list[str]) -> float:
        best = min(obs_m.values())
        got = min(obs_m[v] for v in sl if v in obs_m)
        return round(100.0 * (got - best) / best, 3)

    ref_tot_reg = _regret(obs_tot, frozen["recommended_shortlists"]["total_ms"])
    ref_tpot_reg = _regret(obs_tpot, frozen["recommended_shortlists"]["tpot_ms"])
    ref_pw_tot = _pairwise_acc(obs_tot, ref_pred_tot)
    ref_pw_tpot = _pairwise_acc(obs_tpot, ref_pred_tpot)
    g3_pass = (
        (ref_tot_reg <= MAX_REGRET_PCT)
        and (ref_tpot_reg <= MAX_REGRET_PCT)
        and (ref_pw_tot["accuracy_pct"] >= MIN_PAIRWISE_ACC_PCT)
    )

    # --- Gate 4: Quantitative MAPE & Integrity ---
    ref_tot_apes = {v: round(100.0 * abs(ref_pred_tot[v] - obs_tot[v]) / obs_tot[v], 2) for v in feasible_ids}
    ref_tpot_apes = {v: round(100.0 * abs(ref_pred_tpot[v] - obs_tpot[v]) / obs_tpot[v], 2) for v in feasible_ids}
    ref_tot_mape = round(sum(ref_tot_apes.values()) / len(ref_tot_apes), 2)
    ref_tpot_mape = round(sum(ref_tpot_apes.values()) / len(ref_tpot_apes), 2)
    max_mad = round(
        max(max(obs_sum[v]["total_rel_mad_pct"], obs_sum[v]["tpot_rel_mad_pct"]) for v in feasible_ids), 3
    )
    simpy_status = frozen["simpy_all_feasible_parity"]["status"]
    g4_pass = (ref_tot_mape <= MAX_POST_PROBE_MAPE_PCT) and (simpy_status == "passed") and (max_mad <= MAX_MAD_PCT)

    # --- Side-by-Side Round-2 Blind External Agent Scoring ---
    blind_score: dict[str, Any]
    if not blind_pred_path.exists():
        blind_score = {"status": "missing_predictions", "path": str(blind_pred_path)}
    else:
        blind = json.loads(blind_pred_path.read_text(encoding="utf-8"))
        b_vram_ok, b_vram_apes = 0, []
        for cfg in CANDIDATE_CONFIGS:
            vid = cfg["variant_id"]
            o = vram_obs[vid]
            obs_ov = bool(o["overflow_or_failed"])
            bp = blind["vram_predictions"][vid]
            b_ov = bool(bp["exceeds_capacity"]) if "exceeds_capacity" in bp else (not bool(bp["feasible"]))
            if b_ov == obs_ov:
                b_vram_ok += 1
            if not obs_ov and o.get("vram_peak_mib"):
                om = float(o["vram_peak_mib"])
                b_vram_apes.append(100.0 * abs(float(bp["predicted_vram_mib"]) - om) / om)
        b_vram_mape = round(sum(b_vram_apes) / len(b_vram_apes), 2)

        b_env = blind["uncertainty_envelopes"]
        b_tot_cov = sum(
            1 for v in feasible_ids if b_env[v]["total_ms"]["min"] <= obs_sum[v]["total_ms"] <= b_env[v]["total_ms"]["max"]
        )
        b_tpot_cov = sum(
            1 for v in feasible_ids if b_env[v]["tpot_ms"]["min"] <= obs_sum[v]["tpot_ms"] <= b_env[v]["tpot_ms"]["max"]
        )
        b_probe_env = b_env[BASELINE_ID]
        b_probe_in = (b_probe_env["prompt_ms"]["min"] <= probe_prompt <= b_probe_env["prompt_ms"]["max"]) and (
            b_probe_env["decode_ms"]["min"] <= probe_decode <= b_probe_env["decode_ms"]["max"]
        )
        b_nom = blind["nominal_predictions"]
        b_pred_tot = {v: float(b_nom[v]["total_ms"]) for v in feasible_ids}
        b_pred_tpot = {v: float(b_nom[v]["tpot_ms"]) for v in feasible_ids}
        b_sl_tot = blind["shortlist_makespan"]["shortlist_ids"]
        b_sl_tpot = blind["shortlist_tpot"]["shortlist_ids"]
        b_tot_reg = _regret(obs_tot, b_sl_tot)
        b_tpot_reg = _regret(obs_tpot, b_sl_tpot)
        b_pw_tot = _pairwise_acc(obs_tot, b_pred_tot)
        b_pw_tpot = _pairwise_acc(obs_tpot, b_pred_tpot)
        b_tot_apes = {v: round(100.0 * abs(b_pred_tot[v] - obs_tot[v]) / obs_tot[v], 2) for v in feasible_ids}
        b_tpot_apes = {v: round(100.0 * abs(b_pred_tpot[v] - obs_tpot[v]) / obs_tpot[v], 2) for v in feasible_ids}
        b_tot_mape = round(sum(b_tot_apes.values()) / len(b_tot_apes), 2)
        b_tpot_mape = round(sum(b_tpot_apes.values()) / len(b_tpot_apes), 2)
        b_simpy = blind.get("simpy_parity", {}).get("status", "unknown")

        b_g1 = (b_vram_ok == len(CANDIDATE_CONFIGS)) and (b_vram_mape <= MAX_VRAM_MAPE_PCT)
        b_g2 = b_probe_in and (b_tot_cov >= 5) and (b_tpot_cov >= 5)
        b_g3 = (b_tot_reg <= MAX_REGRET_PCT) and (b_tpot_reg <= MAX_REGRET_PCT) and (b_pw_tot["accuracy_pct"] >= MIN_PAIRWISE_ACC_PCT)
        b_g4 = (b_tot_mape <= MAX_POST_PROBE_MAPE_PCT) and (b_simpy == "passed") and (max_mad <= MAX_MAD_PCT)

        blind_score = {
            "status": "scored",
            "gates_passed": sum(1 for g in (b_g1, b_g2, b_g3, b_g4) if g),
            "gates_total": 4,
            "gate1_vram": {"pass": b_g1, "class_correct": b_vram_ok, "class_total": 7, "feasible_vram_mape_pct": b_vram_mape},
            "gate2_envelope": {"pass": b_g2, "probe_in_env": b_probe_in, "total_covered": b_tot_cov, "tpot_covered": b_tpot_cov},
            "gate3_ranking": {
                "pass": b_g3,
                "shortlist_total_regret_pct": b_tot_reg,
                "shortlist_tpot_regret_pct": b_tpot_reg,
                "pairwise_total": b_pw_tot,
                "pairwise_tpot": b_pw_tpot,
            },
            "gate4_accuracy": {
                "pass": b_g4,
                "zero_shot_nominal_total_mape_pct": b_tot_mape,
                "zero_shot_nominal_tpot_mape_pct": b_tpot_mape,
                "zero_shot_total_ape_by_variant": b_tot_apes,
                "zero_shot_tpot_ape_by_variant": b_tpot_apes,
                "simpy_parity": b_simpy,
            },
        }

    return {
        "schema": 1,
        "study_id": STUDY_ID,
        "frozen_envelope_sha256": frozen["frozen_envelope_sha256"],
        "gates_passed": sum(1 for g in (g1_pass, g2_pass, g3_pass, g4_pass) if g),
        "gates_total": 4,
        "gates": {
            "gate1_vram": {
                "pass": g1_pass,
                "class_correct": ref_vram_ok,
                "class_total": 7,
                "feasible_vram_mape_pct": ref_vram_mape,
            },
            "gate2_envelope": {
                "pass": g2_pass,
                "probe_in_env": probe_in_env,
                "total_covered": ref_tot_cov,
                "tpot_covered": ref_tpot_cov,
            },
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
                "two_phase_skew_diagnostic": _two_phase_skew_diagnostic(probe_prompt, probe_decode),
                "total_mape_pct": ref_tot_mape,
                "tpot_mape_pct": ref_tpot_mape,
                "total_ape_by_variant": ref_tot_apes,
                "tpot_ape_by_variant": ref_tpot_apes,
                "max_rel_mad_pct": max_mad,
                "simpy_parity": simpy_status,
            },
        },
        "blind_agent_r2_score": blind_score,
        "observed_summary": obs_sum,
        "reference_post_probe_predictions": ref_post,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze, verify, or score the Round-2 unseen decode-heavy v0.4 Strata study."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--verify-simpy-sample", type=int, default=6)
    args = parser.parse_args(argv)
    if args.freeze:
        p = freeze_study(verify_simpy_sample=args.verify_simpy_sample)
        print(
            json.dumps(
                {
                    "action": "freeze",
                    "frozen_envelope_sha256": p["frozen_envelope_sha256"],
                    "study_digest": p["study_report"]["study_digest"],
                    "simpy_all_feasible_parity": p["simpy_all_feasible_parity"]["status"],
                    "voi_top_probe_id": p["voi_top_probe_id"],
                    "recommended_shortlists": p["recommended_shortlists"],
                    "routed_expert_gib": p["nemotron_arch_derivation"]["routed_expert_gib"],
                    "host_pin_recommended_floor_gbps": p["host_pin_config"]["recommended_h2d_floor_gbps"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.verify:
        print(
            json.dumps(
                verify_frozen(verify_simpy_sample=args.verify_simpy_sample),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    print(json.dumps(score_study(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
