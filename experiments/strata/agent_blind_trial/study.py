"""Pre-measurement migration & deployment study: Qwen4-35B-A3B (SGLang) -> Nemotron-3.5-Super-120B-A12B (Strata).

Pure-CPU offline InfraRig study executed using only repository documentation,
examples, and library source code. Zero SSH, zero GPU access, zero external
dependencies beyond optional ``simpy==4.1.2`` for dual-backend parity verification.

Mathematical Model:
    1. **Hardware & Quantization Representation**:
       - RTX 5090 D (Windows CUDA): total VRAM ``32,579 MiB``, usable free VRAM
         ``30,991 MiB`` (after OS/WDDM reserve), FP16/BF16 ``209,500 FLOP/ns``,
         FP8/INT8 ``419,000 FLOP/ns``, FP4 ``1,187,500 FLOP/ns``, GDDR7 HBM
         ``1,792 B/ns``, and unknown PCIe H2D link in ``[12, 52] B/ns``.
       - Exact rational DTypes: ``NVFP4 = 9/2 bits``, ``Q8_0 = 17/2 bits`` (fp16
         compute tier), ``BF16 = 16 bits``.

    2. **Memory Budget & Feasibility (``estimate_memory_budget``)**:
       For each candidate Strata configuration ``(expert_slots=S, chunk=C, spec=k)``:
       - Resident non-expert GPU weights: ``5,632 MiB`` (5.5 GiB baseline;
         ``token_embd`` BF16 1,024 MiB is host-mapped and excluded).
       - Expert cache: ``L_moe * S * (3,096,576 + 65,536) B``, where
         ``L_moe = 40`` (``spec=0``) or ``41`` (``spec=3``, adding MTP ``blk.88``),
         each expert is ``2 * 1024 * 2688 * 9 / 16 = 3,096,576 B`` (2.953125 MiB)
         plus ``64 KiB`` alignment/metadata overhead per slot.
       - KV pool (BF16, ``max_context=4096``): ``4096 * 8,192 B = 32 MiB``.
       - Mamba-2 SSM recurrent state (1 seq, FP32):
         ``40 * 128 * 128 * 64 * 4 B = 160 MiB``.
       - CUDA runtime / chunk scratchpad: ``1,228.8 MiB`` (``C=256``),
         ``1,536.0 MiB`` (``C=1024``), ``2,048.0 MiB`` (``C=2048``).
       - MTP auxiliary ``DraftMemorySpec`` when ``spec=3``: ``100 MiB`` non-expert
         weights + ``256 MiB`` draft/verify workspace (routed experts already counted
         in the 41st layer of the expert cache).
       - Regime thresholds against ``usable = 30,991 MiB``:
         ``overflow`` if ``> 30,991 MiB``, ``high_watermark`` if ``>= 95%``
         (``29,441.45 MiB``), else ``safe``.

    3. **Strata Hybrid Execution & PCIe H2D Expert Streaming (DES)**:
       Each candidate builds an InfraRig ``Workspace`` modeling:
       - Per-layer-group exact ``nemotron_h_moe`` operator pipeline:
         ``launch_overhead_op`` (88 or 89 blocks), ``elementwise_op``,
         ``full_proj`` (8 Q8_0 GQA proj), ``gqa_attention_op`` (8 BF16 KV layers),
         ``ssm_proj`` (40 NVFP4 Mamba-2 proj), ``linear_attn_op`` (40 Mamba-2 SSM
         layers), ``latent_down`` (40 BF16 ``4096->1024``), ``grouped_moe_op``
         (40 Latent-MoE layers with ``hidden_size=1024``, ``num_experts=512``,
         ``top_k=22``, ``matrices_per_expert=2``, ``NVFP4``), ``shared_ffn``
         (40 NVFP4 ``4096->5376``, 2 matrices), ``latent_up`` (40 BF16
         ``1024->4096``), and ``lm_head`` (Q8_0 ``4096->131072``).
       - Dedicated ``pcie_h2d`` ``Flow`` resource with capacity
         ``pcie_bw_gbps`` B/ns, running in parallel with GPU compute inside each
         forward step via ``batch_join(branches=2)`` to represent ``--prefetch 1``
         layer-pipelined async overlap (plus ``alpha_ns = 15_000 * L_moe`` non-
         overlapped doorbell/descriptor startup overhead per step).
       - **Prefill H2D volume per chunk**: deterministic LRU cache simulation across
         ``ceil(2048 / C)`` chunks of ``512`` experts with slot capacity ``S``
         (uniform random permutation order averaged over 8 seeds; insensitive to
         Zipf ``alpha in [0, 0.7]`` because ``E_chunk ~= 512 > S`` flushes LRU).
       - **Decode H2D volume per step**:
         ``m_dec(S) = min(1.0, max(0.0, 1.0 - (1.0 - m_176) * (S / 176.0)))``
         (exact for uniform routing where ``1 - m_176 = 176/512``; conservative
         linear hit-scaling for skewed routing). Unique experts per verify step:
         ``E_step(d) = 512 * (1 - (1 - 22/512)^d)`` (``22.0`` for ``d=1``,
         ``82.49`` for ``d=4``).

    4. **No-Prior Physical-Domain Uncertainty Envelope**:
       Sweeps the full 3D physical grid of unknown workload/platform parameters:
       - ``decode_miss_rate_s176`` in ``[0.15, 0.66]`` (``{0.15, 0.30, 0.45, 0.66}``),
       - ``pcie_h2d_bw_gbps`` in ``[12.0, 52.0]`` (``{12.0, 22.0, 32.0, 42.0, 52.0}``),
       - ``mtp_accept_length`` in ``[1.0, 4.0]`` (via ``spec_accept_factor`` with
         ``draft_tokens=3``, ``mean_points=5``, ``include_bimodal=True``).
       Reports exact deterministic ``(min, median, max)`` envelopes (NOT
       statistical confidence intervals), Minimax-Regret Top-2 shortlists for both
       makespan and TPOT, and VoI-ranked discriminating hardware probes via
       ``plan_discriminating_probes()``.

Reference(s):
    - docs/en/ARCHITECTURE_V03A.md, docs/en/ARCHITECTURE_V03B.md, docs/en/MODEL_LIBRARY.md
    - infrarig/library/arch.py, quant.py, research.py, workspace.py
    - infrarig/analysis/dse.py, research.py, uncertainty.py

Applicability:
    Pure-CPU pre-measurement migration planning for single RTX 5090 D serving.
    Run via:
        uv run --offline --no-project --with simpy==4.1.2 python experiments/strata/agent_blind_trial/study.py

Simplifications & Omissions:
    - ``nemotron_h_moe`` uses decoupled block counts (8 GQA + 40 SSM + 40 Latent-MoE)
      that ``ModelArch`` cannot express directly without overcounting MoE layers; the
      ``audit_model_migration`` proxy explicitly documents this gap while the DES
      ``Workspace`` graphs model exact operator counts and latent bottleneck widths.
    - ``batch_join`` models ideal per-step overlap ``max(T_gpu, T_h2d)`` plus a fixed
      descriptor startup ``alpha_ns``, rather than per-layer interleaved DMA/compute
      bubbles or WDDM pageable staging CPU stalls.
    - Decode cache miss rate scaling across ``S in {64, 128, 160, 176}`` uses linear
      hit-fraction scaling anchored at ``S=176`` rather than per-prompt Zipf traces.
    - ``spec_serving_batcher`` draws discrete ``tau in {1..4}`` over ~16-63 steps
      for ``output_tokens=64``; small finite-sample variance relative to exact
      ``E[tau]`` is noted honestly in the report.
    - Uncalibrated ``EfficiencySpec()`` defaults are used for GPU compute/HBM ops;
      all outputs are pre-measurement predictions, NOT live hardware measurements.
"""

from __future__ import annotations

import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    pareto_frontier,
    select_shortlist,
)
from infrarig.analysis.research import (
    HypothesisSpec,
    ProbeCandidate,
    export_research_markdown,
    export_research_svg,
    plan_discriminating_probes,
)
from infrarig.analysis.uncertainty import (
    export_uncertainty_markdown,
    export_uncertainty_svg,
    spec_accept_distribution,
    spec_accept_factor,
    summarize_uncertainty_sensitivity,
)
from infrarig.library import (
    BF16,
    FP8,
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
    VariantSpec,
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
    audit_model_migration,
    run_research_study,
)
from infrarig.library.runner import replay_with_artifacts

# ---------------------------------------------------------------------------
# Constants & Hardware Specs
# ---------------------------------------------------------------------------
MIB = 1024**2
GIB = 1024**3

TOTAL_VRAM_MIB = 32_579
USABLE_VRAM_MIB = 30_991
TOTAL_VRAM_BYTES = TOTAL_VRAM_MIB * MIB
USABLE_VRAM_BYTES = USABLE_VRAM_MIB * MIB
USABLE_VRAM_BPS = (USABLE_VRAM_BYTES * 10_000) // TOTAL_VRAM_BYTES  # 9512 bps
HIGH_WATERMARK_BPS = 9_500  # 95% of usable VRAM = 29,441.45 MiB

# Custom GGUF quantization DType: Q8_0 (8-bit int + FP16 scale per 32 elems = 8.5 bits)
Q8_0 = DType("q8_0", "17/2", "fp16")

RTX_5090D_SPEC = GPU(
    compute=209_500,  # FP16/BF16 Tensor Core FLOP/ns
    memory=1_792,  # GDDR7 B/ns
    compute_rates={"fp8": 419_000, "int8": 419_000, "fp4": 1_187_500},
    memory_bytes=TOTAL_VRAM_BYTES,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)

# Workload parameters
PROMPT_TOKENS = 2048
OUTPUT_TOKENS = 64
MAX_CONTEXT = 4096
KV_BASE = 4096
PAGE_SIZE = 16
KV_POOL_PAGES = MAX_CONTEXT // PAGE_SIZE  # 256 pages

# Source Model A (Qwen4-35B-A3B-NVFP4 on SGLang, static specs)
SOURCE_MODEL_A_HF_CONFIG: dict[str, Any] = {
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 151_936,
        "full_attention_interval": 4,  # 10 full GQA + 30 linear GDN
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
SOURCE_QUANT_A = QuantPolicy(
    weight=NVFP4,
    activation=BF16,
    kv_cache=FP8,
    recurrent_state=FP32,
    overrides={
        "lm_head": QuantRule(weight=BF16, activation=BF16),
        "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
    },
)

# Target Model B (Nemotron-3.5-Super-120B-A12B-NVFP4 on Strata, static GGUF metadata)
NEMO_HIDDEN = 4096
NEMO_VOCAB = 131_072
NEMO_FULL_LAYERS = 8
NEMO_Q_HEADS = 32
NEMO_KV_HEADS = 2
NEMO_HEAD_DIM = 128
NEMO_SSM_LAYERS = 40
NEMO_SSM_GROUPS = 8
NEMO_SSM_RANK = 128
NEMO_SSM_STATE = 128
NEMO_SSM_INNER = 8192
NEMO_SSM_DV = NEMO_SSM_INNER // NEMO_SSM_RANK  # 64
NEMO_SSM_CONV = 4
NEMO_MOE_LAYERS = 40
NEMO_MOE_LATENT = 1024
NEMO_NUM_EXPERTS = 512
NEMO_TOP_K = 22
NEMO_EXP_FF = 2688
NEMO_SHARED_FF = 5376
NEMO_KV_BPT = NEMO_FULL_LAYERS * 2 * NEMO_KV_HEADS * NEMO_HEAD_DIM * 2  # 8192 B/tok (BF16)
NEMO_SSM_STATE_BYTES = NEMO_SSM_LAYERS * NEMO_SSM_RANK * NEMO_SSM_STATE * NEMO_SSM_DV * 4  # 160 MiB
NEMO_EXPERT_RAW_BYTES = 2 * NEMO_MOE_LATENT * NEMO_EXP_FF * 9 // 16  # 3,096,576 B (2.953125 MiB)
NEMO_EXPERT_ALIGN_BYTES = 65_536  # 64 KiB alignment/table metadata overhead per slot (~2.1%)
NEMO_EXPERT_SLOT_BYTES = NEMO_EXPERT_RAW_BYTES + NEMO_EXPERT_ALIGN_BYTES  # 3,162,112 B
NEMO_RESIDENT_NON_EXPERT_BYTES = int(5.5 * GIB)  # 5,632 MiB resident non-expert GPU weights
NEMO_MTP_EXTRA_NON_EXPERT_BYTES = 100 * MIB  # non-expert portion of blk.88 + draft norm/head
NEMO_MTP_WORKSPACE_BYTES = 256 * MIB  # draft/verify logits + scratchpad for up to 4 tokens
NEMO_HOST_MAPPED_EMB_BYTES = NEMO_HIDDEN * NEMO_VOCAB * 2  # 1,024 MiB BF16 host-mapped
NEMO_GGUF_TOTAL_BYTES = int(66.70 * GIB)
NEMO_PCIE_ALPHA_PER_LAYER_NS = 15_000  # descriptor + WDDM doorbell startup per MoE layer

CHUNK_RUNTIME_BYTES: dict[int, int] = {
    256: int(1.2 * GIB),   # 1,228.8 MiB
    1024: int(1.5 * GIB),  # 1,536.0 MiB
    2048: int(2.0 * GIB),  # 2,048.0 MiB
}


@dataclass(frozen=True)
class StrataConfig:
    variant_id: str
    expert_slots: int
    chunk: int
    spec: int
    prefetch: int = 1
    kv_base: int = KV_BASE
    max_context: int = MAX_CONTEXT

    @property
    def n_moe_layers(self) -> int:
        return NEMO_MOE_LAYERS + (1 if self.spec > 0 else 0)

    @property
    def n_total_blocks(self) -> int:
        return NEMO_FULL_LAYERS + NEMO_SSM_LAYERS + NEMO_MOE_LAYERS + (1 if self.spec > 0 else 0)


CANDIDATES: tuple[StrataConfig, ...] = (
    StrataConfig("st_s256_c1024_nospec", expert_slots=256, chunk=1024, spec=0),
    StrataConfig("st_s64_c1024_nospec", expert_slots=64, chunk=1024, spec=0),
    StrataConfig("st_s128_c1024_nospec", expert_slots=128, chunk=1024, spec=0),
    StrataConfig("st_s176_c1024_nospec", expert_slots=176, chunk=1024, spec=0),
    StrataConfig("st_s176_c256_nospec", expert_slots=176, chunk=256, spec=0),
    StrataConfig("st_s176_c2048_nospec", expert_slots=176, chunk=2048, spec=0),
    StrataConfig("st_s160_c1024_spec3", expert_slots=160, chunk=1024, spec=3),
)
BASELINE_ID = "st_s176_c1024_nospec"

# Nominal reference assumptions (clearly labeled as uncalibrated pre-measurement center)
NOMINAL_PCIE_BW_GBPS = 32.0
NOMINAL_MISS_RATE_S176 = 0.45  # near Zipf alpha=0.7 LRU simulation (~0.452)
NOMINAL_MTP_ACCEPT = 2.5       # midpoint of physical [1.0, 4.0]

# Uncertainty grids for deterministic physical-domain envelopes
MISS_RATE_GRID: tuple[float, ...] = (0.15, 0.30, 0.45, 0.66)
PCIE_BW_GRID: tuple[float, ...] = (12.0, 22.0, 32.0, 42.0, 52.0)
MTP_ACCEPT_GRID: tuple[float, ...] = (1.0, 1.75, 2.5, 3.25, 4.0)

OUT_DIR = Path(__file__).resolve().parent / "out"


# ---------------------------------------------------------------------------
# Physical Helper Functions: LRU Prefill Cache & Decode Miss Scaling
# ---------------------------------------------------------------------------
def _expected_unique_experts(num_experts: int, top_k: int, tokens: int) -> float:
    if tokens <= 0:
        return 0.0
    if tokens == 1:
        return float(top_k)
    return num_experts * (1.0 - math.pow((num_experts - top_k) / num_experts, tokens))


def simulate_lru_prefill_misses_per_layer(
    expert_slots: int,
    chunk_size: int,
    *,
    prompt_tokens: int = PROMPT_TOKENS,
    num_experts: int = NEMO_NUM_EXPERTS,
    top_k: int = NEMO_TOP_K,
    seeds: int = 8,
) -> dict[str, Any]:
    """Deterministic multi-seed LRU cache simulation for cold prefill across chunks."""
    n_chunks = math.ceil(prompt_tokens / chunk_size)
    miss_totals: list[int] = []
    for seed in range(seeds):
        rng = random.Random(10_000 + seed * 101 + expert_slots * 7 + chunk_size)
        cache: OrderedDict[int, bool] = OrderedDict()
        misses = 0
        for c_idx in range(n_chunks):
            toks = min(chunk_size, prompt_tokens - c_idx * chunk_size)
            touched: set[int] = set()
            for _ in range(toks):
                touched.update(rng.sample(range(num_experts), top_k))
            order = list(touched)
            rng.shuffle(order)
            for exp_id in order:
                if exp_id in cache:
                    cache.move_to_end(exp_id)
                else:
                    misses += 1
                    if len(cache) >= expert_slots:
                        cache.popitem(last=False)
                    cache[exp_id] = True
        miss_totals.append(misses)
    avg_total = sum(miss_totals) / len(miss_totals)
    return {
        "n_chunks": n_chunks,
        "avg_misses_per_layer_total": round(avg_total, 2),
        "avg_misses_per_layer_per_chunk": round(avg_total / n_chunks, 2),
        "amplification_vs_cold512": round(avg_total / num_experts, 3),
        "min_misses": min(miss_totals),
        "max_misses": max(miss_totals),
    }


def decode_miss_rate_for_slots(slots: int, miss_rate_at_176: float) -> float:
    """Linear hit-fraction scaling anchored at S=176 (exact under uniform routing)."""
    hit_176 = 1.0 - miss_rate_at_176
    hit_s = hit_176 * (slots / 176.0)
    return max(0.0, min(1.0, 1.0 - hit_s))


# ---------------------------------------------------------------------------
# VRAM Budgeting (using InfraRig estimate_memory_budget + DraftMemorySpec)
# ---------------------------------------------------------------------------
def compute_vram_prediction(cfg: StrataConfig) -> dict[str, Any]:
    expert_cache_raw_bytes = cfg.n_moe_layers * cfg.expert_slots * NEMO_EXPERT_RAW_BYTES
    expert_cache_bytes = cfg.n_moe_layers * cfg.expert_slots * NEMO_EXPERT_SLOT_BYTES
    expert_align_overhead_bytes = expert_cache_bytes - expert_cache_raw_bytes
    runtime_bytes = CHUNK_RUNTIME_BYTES[cfg.chunk]

    draft_spec: DraftMemorySpec | None = None
    if cfg.spec > 0:
        draft_spec = DraftMemorySpec(
            weight_bytes=NEMO_MTP_EXTRA_NON_EXPERT_BYTES,
            kv_total_tokens=0,
            workspace_and_graph_bytes=NEMO_MTP_WORKSPACE_BYTES,
        )

    # Construct summary dict matching derive_layer_params()["summary"] contract.
    # Expert cache slots are accounted as extra_weight_bytes residing on GPU.
    summary = {
        "total_weight_bytes": NEMO_RESIDENT_NON_EXPERT_BYTES,
        "kv_bytes_per_token": NEMO_KV_BPT,
        "linear_state_bytes_per_seq": NEMO_SSM_STATE_BYTES,
    }
    budget = estimate_memory_budget(
        summary,
        RTX_5090D_SPEC,
        kv_total_tokens=cfg.max_context,
        recurrent_state_slots=1,
        extra_weight_bytes=expert_cache_bytes,
        graph_and_runtime_bytes=runtime_bytes,
        usable_memory_fraction_bps=USABLE_VRAM_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
        draft_memory=draft_spec,
    )

    total_req_bytes = budget.total_required_bytes
    predicted_mib = total_req_bytes / MIB
    # Check exact usability threshold (30,991 MiB exact, avoiding bps floor rounding of ~1.86 MiB)
    exact_util_pct = 100.0 * total_req_bytes / USABLE_VRAM_BYTES
    exact_util_bps = round(10_000 * total_req_bytes / USABLE_VRAM_BYTES)
    if total_req_bytes > USABLE_VRAM_BYTES:
        regime = "overflow"
        feasible = False
    elif exact_util_bps >= HIGH_WATERMARK_BPS:
        regime = "high_watermark"
        feasible = True
    else:
        regime = "safe"
        feasible = True

    return {
        "variant_id": cfg.variant_id,
        "expert_slots": cfg.expert_slots,
        "chunk": cfg.chunk,
        "spec": cfg.spec,
        "n_moe_layers": cfg.n_moe_layers,
        "predicted_vram_mib": round(predicted_mib, 2),
        "usable_vram_mib": USABLE_VRAM_MIB,
        "total_vram_mib": TOTAL_VRAM_MIB,
        "headroom_mib": round((USABLE_VRAM_BYTES - total_req_bytes) / MIB, 2),
        "utilization_pct_of_usable": round(exact_util_pct, 2),
        "regime": regime,
        "feasible": feasible,
        "breakdown_mib": {
            "resident_non_expert_weights_mib": round(NEMO_RESIDENT_NON_EXPERT_BYTES / MIB, 2),
            "expert_cache_raw_mib": round(expert_cache_raw_bytes / MIB, 2),
            "expert_cache_alignment_mib": round(expert_align_overhead_bytes / MIB, 2),
            "kv_cache_4096_bf16_mib": round((cfg.max_context * NEMO_KV_BPT) / MIB, 2),
            "ssm_state_fp32_mib": round(NEMO_SSM_STATE_BYTES / MIB, 2),
            "cuda_runtime_and_scratchpad_mib": round(runtime_bytes / MIB, 2),
            "mtp_draft_non_expert_and_ws_mib": round(budget.draft_memory_bytes / MIB, 2),
        },
        "warnings": list(budget.warnings),
    }


# ---------------------------------------------------------------------------
# Cross-Model Migration Audit (Model A -> Model B)
# ---------------------------------------------------------------------------
def build_migration_audit() -> dict[str, Any]:
    """Run InfraRig audit_model_migration() from Qwen4-35B-A3B -> Nemotron-3.5-Super proxy.

    Documents explicitly that ModelArch couples full/linear counts with MoE layer
    counts (cannot represent nemotron_h_moe's decoupled 8 GQA + 40 SSM + 40 Latent-MoE
    blocks or moe_latent_size=1024 bottleneck directly). We construct the closest
    pure-ModelArch proxy (num_layers=48, latent width noted) alongside exact manual
    non-expert + expert breakdown.
    """
    source_profile = ModelProfile.from_hf_config(
        "Qwen4-35B-A3B-NVFP4",
        SOURCE_MODEL_A_HF_CONFIG,
        RTX_5090D_SPEC,
        quant=SOURCE_QUANT_A,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=131_072,
        recurrent_state_slots=4,
        graph_and_runtime_bytes=int(2.0 * GIB),
        usable_memory_fraction_bps=USABLE_VRAM_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
    )

    # Closest ModelArch proxy for Nemotron-3.5-Super-120B-A12B-NVFP4 (resident full-model check)
    # Using num_layers=48 (8 full GQA + 40 SSM) and moe_intermediate_size=2688 with mlp_matrices=2
    # Note: ModelArch lacks moe_latent_size=1024 and separate MoE block count, so this proxy
    # intentionally demonstrates both the overflow signal AND the structural schema limitation.
    target_proxy_arch = ModelArch(
        hidden_size=NEMO_HIDDEN,
        num_layers=NEMO_FULL_LAYERS + NEMO_SSM_LAYERS,  # 48 (overcounts MoE vs 40 actual blocks)
        num_q_heads=NEMO_Q_HEADS,
        num_kv_heads=NEMO_KV_HEADS,
        head_dim=NEMO_HEAD_DIM,
        vocab_size=NEMO_VOCAB,
        full_attn_layers=NEMO_FULL_LAYERS,
        linear_attn_layers=NEMO_SSM_LAYERS,
        linear_num_k_heads=NEMO_SSM_GROUPS,
        linear_num_v_heads=NEMO_SSM_RANK,
        linear_key_head_dim=NEMO_SSM_STATE,
        linear_value_head_dim=NEMO_SSM_DV,
        linear_conv_kernel=NEMO_SSM_CONV,
        num_experts=NEMO_NUM_EXPERTS,
        top_k=NEMO_TOP_K,
        moe_intermediate_size=NEMO_EXP_FF,
        shared_intermediate_size=NEMO_SHARED_FF,
        mlp_matrices=2,
    )
    target_quant = QuantPolicy(
        weight=NVFP4,
        activation=BF16,
        kv_cache=BF16,
        recurrent_state=FP32,
        overrides={
            "full_proj": QuantRule(weight=Q8_0, activation=BF16, compute_key="fp16"),
            "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
            "lm_head": QuantRule(weight=Q8_0, activation=BF16, compute_key="fp16"),
        },
    )
    target_profile = ModelProfile(
        name="Nemotron-3.5-Super-120B-A12B-NVFP4 (ModelArch proxy, no offload)",
        arch=target_proxy_arch,
        device=RTX_5090D_SPEC,
        quant=target_quant,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=MAX_CONTEXT,
        recurrent_state_slots=1,
        extra_weight_bytes=NEMO_HOST_MAPPED_EMB_BYTES,
        graph_and_runtime_bytes=CHUNK_RUNTIME_BYTES[1024],
        usable_memory_fraction_bps=USABLE_VRAM_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
    )

    raw_audit = audit_model_migration(
        source_profile,
        target_profile,
        ref_prefill_tokens=PROMPT_TOKENS,
        ref_decode_tokens=1,
        ref_kv_len=PROMPT_TOKENS,
    )

    # Exact Nemotron-3.5-Super GGUF static weight comparison (outside ModelArch proxy)
    src_params = derive_layer_params(
        source_profile.arch, RTX_5090D_SPEC, SOURCE_QUANT_A, ParallelSpec(1, 1)
    )
    exact_migration_delta = {
        "source_resident_vram_gib": 27.3,
        "source_kv_bytes_per_token": src_params["summary"]["kv_bytes_per_token"],
        "source_total_weight_gib_derived": round(
            src_params["summary"]["total_weight_bytes"] / GIB, 2
        ),
        "target_gguf_total_weight_gib": round(NEMO_GGUF_TOTAL_BYTES / GIB, 2),
        "target_routed_experts_40l_gib": round(
            40 * NEMO_NUM_EXPERTS * NEMO_EXPERT_RAW_BYTES / GIB, 2
        ),
        "target_routed_experts_41l_mtp_gib": round(
            41 * NEMO_NUM_EXPERTS * NEMO_EXPERT_RAW_BYTES / GIB, 2
        ),
        "target_resident_non_expert_gib": round(NEMO_RESIDENT_NON_EXPERT_BYTES / GIB, 2),
        "target_host_mapped_emb_gib": round(NEMO_HOST_MAPPED_EMB_BYTES / GIB, 2),
        "target_kv_bytes_per_token_bf16": NEMO_KV_BPT,
        "target_ssm_state_bytes_per_seq_fp32": NEMO_SSM_STATE_BYTES,
        "target_weight_to_usable_vram_ratio": round(
            NEMO_GGUF_TOTAL_BYTES / USABLE_VRAM_BYTES, 2
        ),
        "model_arch_proxy_limitation": (
            "ModelArch assumes every layer contains both attention/SSM and MoE with "
            "hidden_size=4096 experts. Nemotron-3.5-Super uses decoupled 8 GQA + 40 SSM + "
            "40 Latent-MoE blocks with moe_latent_size=1024; the ModelArch proxy therefore "
            "overstates un-offloaded MoE weights and cannot represent CPU/GPU LRU expert "
            "offloading. Exact block counts and latent projections are modeled directly in "
            "the Strata DES Workspace."
        ),
        "new_mechanisms_vs_source": [
            "CPU/GPU hybrid MoE offloading with per-layer LRU expert cache (--expert-slots)",
            "PCIe H2D expert weight streaming with --prefetch 1 async overlap",
            "Latent-MoE bottleneck (4096 -> 1024 -> 4096 in BF16) + ReLU^2 2-matrix experts",
            "Mamba-2 SSM linear layers (replacing Gated DeltaNet)",
            "Q8_0 (8.5-bit) quantization on full attention & lm_head; BF16 KV cache",
            "Optional 1-layer MTP speculative draft head (--spec 3) adding blk.88",
            "Cross-engine migration (SGLang -> Strata on Windows WDDM)",
        ],
    }

    return {
        "regime_transition": raw_audit["memory_comparison"]["regime_transition"],
        "coverage_summary": raw_audit["coverage_summary"],
        "operator_coverage": [
            {
                "role": row["role"],
                "op_kind": row["op_kind"],
                "tier": row["tier"],
                "prefill_roofline_share": round(row["prefill_roofline_share"], 4),
                "decode_roofline_share": round(row["decode_roofline_share"], 4),
                "max_roofline_share": round(row["max_roofline_share"], 4),
            }
            for row in raw_audit["operator_coverage"]
        ],
        "negative_transfer_risks": [
            {
                "risk_id": r["risk_id"],
                "code": r["code"],
                "severity": r["severity"],
                "message": r["message"],
            }
            for r in raw_audit["negative_transfer_risks"]
        ],
        "risk_summary": raw_audit["risk_summary"],
        "prioritized_bench_plan": [
            {
                "role": item["role"],
                "tier": item["tier"],
                "max_roofline_share": round(item["max_roofline_share"], 4),
                "task_count": item["task_count"],
                "addresses_risk_ids": item["addresses_risk_ids"],
            }
            for item in raw_audit["prioritized_bench_plan"]
        ],
        "exact_static_delta": exact_migration_delta,
        "infrarig_proxy_weight_gib": round(
            raw_audit["memory_comparison"]["target"]["total_weight_bytes"] / GIB, 2
        ),
    }


# ---------------------------------------------------------------------------
# Strata DES Workspace Builder (using standard InfraRig blocks + batch_join)
# ---------------------------------------------------------------------------
@subsystem
def _strata_gpu_compute(w, dev, cfg: StrataConfig, eff: EfficiencySpec):
    """Exact decoupled nemotron_h_moe GPU forward compute pipeline."""
    scope = "gpu0"
    fp4_mult = RTX_5090D_SPEC.precision_mult("fp4", op_kind="matmul")
    q8_mult = RTX_5090D_SPEC.precision_mult("fp16", op_kind="matmul")
    bf16_mult = RTX_5090D_SPEC.precision_mult("bf16", op_kind="matmul")

    launch = w.add(
        "launch",
        launch_overhead_op(
            kernels_per_step=cfg.n_total_blocks * 5 + 2,
            eager_per_kernel_ns=5_000,
            graph_replay_ns=2_000,
            graph_max_tokens=8,
            graph_max_seqs=1,
            graph_prefill=False,
            stage="launch",
        ),
        scope=scope,
    )
    elem = w.add(
        "elementwise",
        elementwise_op(
            dev.memory(),
            bytes_per_token=10 * NEMO_HIDDEN * 2,
            layers=NEMO_FULL_LAYERS + NEMO_SSM_LAYERS + NEMO_MOE_LAYERS,
            mbu_bps=eff.elem_mbu_bps,
            stage="elementwise",
        ),
        scope=scope,
    )
    # 8 full GQA layers (Q8_0 projections, BF16 KV cache)
    qkv_o_out = (NEMO_Q_HEADS + 2 * NEMO_KV_HEADS + NEMO_Q_HEADS) * NEMO_HEAD_DIM
    full_proj = w.add(
        "full_proj",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_HIDDEN,
            out_features=qkv_o_out,
            layers=NEMO_FULL_LAYERS,
            matrices=1,
            weight_bits=Q8_0.bits,
            act_bits=BF16.bits,
            precision_mult=q8_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="full_attn_proj",
        ),
        scope=scope,
    )
    gqa = w.add(
        "gqa",
        gqa_attention_op(
            dev.compute("attention"),
            dev.memory(),
            num_q_heads=NEMO_Q_HEADS,
            num_kv_heads=NEMO_KV_HEADS,
            head_dim=NEMO_HEAD_DIM,
            layers=NEMO_FULL_LAYERS,
            kv_bits=BF16.bits,
            act_bits=BF16.bits,
            qk_precision_mult=q8_mult,
            pv_precision_mult=q8_mult,
            mfu_bps=eff.attn_mfu_bps,
            mbu_bps=eff.attn_mbu_bps,
            stage="gqa_attention",
        ),
        scope=scope,
    )
    # 40 Mamba-2 SSM layers (NVFP4 projections + FP32 recurrent state)
    ssm_proj_out = 2 * NEMO_SSM_INNER + 2 * NEMO_SSM_GROUPS * NEMO_SSM_STATE + NEMO_SSM_RANK + NEMO_SSM_INNER
    ssm_proj = w.add(
        "ssm_proj",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_HIDDEN,
            out_features=ssm_proj_out,
            layers=NEMO_SSM_LAYERS,
            matrices=1,
            weight_bits=NVFP4.bits,
            act_bits=BF16.bits,
            precision_mult=fp4_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="ssm_proj",
        ),
        scope=scope,
    )
    ssm = w.add(
        "mamba2_ssm",
        linear_attn_op(
            dev.compute("linear_attn"),
            dev.memory(),
            num_k_heads=NEMO_SSM_GROUPS,
            num_v_heads=NEMO_SSM_RANK,
            key_head_dim=NEMO_SSM_STATE,
            value_head_dim=NEMO_SSM_DV,
            layers=NEMO_SSM_LAYERS,
            chunk_size=64,
            state_bits=FP32.bits,
            act_bits=BF16.bits,
            conv_kernel=NEMO_SSM_CONV,
            precision_mult=fp4_mult,
            mfu_bps=eff.linear_mfu_bps,
            mbu_bps=eff.linear_mbu_bps,
            stage="mamba2_ssm",
        ),
        scope=scope,
    )
    # 40 Latent-MoE blocks: BF16 latent_down -> NVFP4 routed (hidden=1024) + NVFP4 shared -> BF16 latent_up
    lat_down = w.add(
        "latent_down",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_HIDDEN,
            out_features=NEMO_MOE_LATENT,
            layers=NEMO_MOE_LAYERS,
            matrices=1,
            weight_bits=BF16.bits,
            act_bits=BF16.bits,
            precision_mult=bf16_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="latent_down",
        ),
        scope=scope,
    )
    moe = w.add(
        "latent_moe",
        grouped_moe_op(
            dev.compute("moe"),
            dev.memory(),
            hidden_size=NEMO_MOE_LATENT,
            moe_intermediate_size=NEMO_EXP_FF,
            num_experts=NEMO_NUM_EXPERTS,
            top_k=NEMO_TOP_K,
            shared_intermediate_size=0,
            matrices_per_expert=2,
            layers=NEMO_MOE_LAYERS,
            weight_bits=NVFP4.bits,
            act_bits=BF16.bits,
            routing_skew_bps=0,
            precision_mult=fp4_mult,
            mfu_bps=eff.moe_mfu_bps,
            mbu_bps=eff.moe_mbu_bps,
            stage="latent_moe",
        ),
        scope=scope,
    )
    shared = w.add(
        "shared_ffn",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_HIDDEN,
            out_features=NEMO_SHARED_FF,
            layers=NEMO_MOE_LAYERS,
            matrices=2,
            weight_bits=NVFP4.bits,
            act_bits=BF16.bits,
            precision_mult=fp4_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="shared_ffn",
        ),
        scope=scope,
    )
    lat_up = w.add(
        "latent_up",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_MOE_LATENT,
            out_features=NEMO_HIDDEN,
            layers=NEMO_MOE_LAYERS,
            matrices=1,
            weight_bits=BF16.bits,
            act_bits=BF16.bits,
            precision_mult=bf16_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="latent_up",
        ),
        scope=scope,
    )
    head = w.add(
        "lm_head",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_HIDDEN,
            out_features=NEMO_VOCAB,
            layers=1,
            matrices=1,
            weight_bits=Q8_0.bits,
            act_bits=BF16.bits,
            precision_mult=q8_mult,
            mfu_bps=eff.lm_head_mfu_bps,
            mbu_bps=eff.lm_head_mbu_bps,
            token_mode="active_seqs",
            stage="lm_head",
        ),
        scope=scope,
    )

    chain = [launch, elem, full_proj, gqa, ssm_proj, ssm, lat_down, moe, shared, lat_up, head]
    for up, down in zip(chain, chain[1:]):
        w.connect(up["next"], down["work"])
    return {"work": launch["work"], "next": head["next"]}


@subsystem
def _strata_mtp_draft(w, dev, pcie_link, cfg: StrataConfig, scenario: dict[str, Any], eff: EfficiencySpec):
    """1-layer MTP block (blk.88) speculative draft pass with PCIe H2D expert miss streaming."""
    scope = "gpu0"
    fp4_mult = RTX_5090D_SPEC.precision_mult("fp4", op_kind="matmul")
    bf16_mult = RTX_5090D_SPEC.precision_mult("bf16", op_kind="matmul")
    miss_176 = float(scenario["decode_miss_rate_s176"])
    m_s = decode_miss_rate_for_slots(cfg.expert_slots, miss_176)
    e_draft = _expected_unique_experts(NEMO_NUM_EXPERTS, NEMO_TOP_K, cfg.spec)
    draft_h2d_bytes = int(round(e_draft * m_s * NEMO_EXPERT_RAW_BYTES))

    # GPU compute chain for 1 MTP block
    lat_down = w.add(
        "mtp_lat_down",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_HIDDEN,
            out_features=NEMO_MOE_LATENT,
            layers=1,
            matrices=1,
            weight_bits=BF16.bits,
            act_bits=BF16.bits,
            precision_mult=bf16_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="mtp_draft",
        ),
        scope=scope,
    )
    moe = w.add(
        "mtp_moe",
        grouped_moe_op(
            dev.compute("moe"),
            dev.memory(),
            hidden_size=NEMO_MOE_LATENT,
            moe_intermediate_size=NEMO_EXP_FF,
            num_experts=NEMO_NUM_EXPERTS,
            top_k=NEMO_TOP_K,
            shared_intermediate_size=0,
            matrices_per_expert=2,
            layers=1,
            weight_bits=NVFP4.bits,
            act_bits=BF16.bits,
            precision_mult=fp4_mult,
            mfu_bps=eff.moe_mfu_bps,
            mbu_bps=eff.moe_mbu_bps,
            stage="mtp_draft",
        ),
        scope=scope,
    )
    lat_up = w.add(
        "mtp_lat_up",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            in_features=NEMO_MOE_LATENT,
            out_features=NEMO_HIDDEN,
            layers=1,
            matrices=1,
            weight_bits=BF16.bits,
            act_bits=BF16.bits,
            precision_mult=bf16_mult,
            mfu_bps=eff.gemm_mfu_bps,
            mbu_bps=eff.gemm_mbu_bps,
            stage="mtp_draft",
        ),
        scope=scope,
    )
    w.connect(lat_down["next"], moe["work"])
    w.connect(moe["next"], lat_up["work"])

    # Parallel PCIe H2D for blk.88 draft experts
    h2d = w.add(
        "mtp_h2d",
        batch_transfer_op(
            pcie_link,
            fixed_bytes=draft_h2d_bytes,
            token_mode="decode_only",
            alpha_ns=NEMO_PCIE_ALPHA_PER_LAYER_NS,
            stage="pcie_h2d_mtp",
        ),
        scope="pcie",
    )
    join = w.add("mtp_join", batch_join(branches=2), scope=scope)
    fin = w.add("mtp_finish", step_finish(), scope=scope)
    w.connect(lat_up["next"], join["work"])
    w.connect(h2d["next"], join["work"])
    w.connect(join["next"], fin["work"])
    # Entry fanout via a zero-latency pass-through batch_join(branches=1)
    entry = w.add("mtp_entry", batch_join(branches=1), scope=scope)
    w.connect(entry["next"], lat_down["work"])
    w.connect(entry["next"], h2d["work"])
    return {"work": entry["work"], "done": fin["done"]}


def build_strata_workspace(
    cfg: StrataConfig,
    scenario: dict[str, Any],
    *,
    lru_prefill_table: dict[tuple[int, int], dict[str, Any]],
) -> Workspace:
    """Build a complete pure-CPU DES Workspace for one Strata candidate & scenario."""
    eff = EfficiencySpec()
    pcie_bw = max(1, int(round(float(scenario["pcie_h2d_bw_gbps"]))))
    miss_176 = float(scenario["decode_miss_rate_s176"])
    m_s = decode_miss_rate_for_slots(cfg.expert_slots, miss_176)

    # Prefill H2D per chunk from deterministic LRU simulation across 40 main MoE layers
    lru_info = lru_prefill_table[(cfg.expert_slots, cfg.chunk)]
    prefill_misses_per_chunk = lru_info["avg_misses_per_layer_per_chunk"]
    prefill_h2d_bytes_per_chunk = int(
        round(NEMO_MOE_LAYERS * prefill_misses_per_chunk * NEMO_EXPERT_RAW_BYTES)
    )
    # Decode H2D per verify/decode step (40 main MoE layers; MTP blk.88 charged in draft pass)
    verify_width = 1 + cfg.spec
    e_dec_step = _expected_unique_experts(NEMO_NUM_EXPERTS, NEMO_TOP_K, verify_width)
    decode_h2d_bytes_per_step = int(
        round(NEMO_MOE_LAYERS * e_dec_step * m_s * NEMO_EXPERT_RAW_BYTES)
    )
    step_alpha_ns = NEMO_MOE_LAYERS * NEMO_PCIE_ALPHA_PER_LAYER_NS

    w = Workspace(
        metadata={
            "study": "strata_agent_blind_trial",
            "variant_id": cfg.variant_id,
            "scenario_name": scenario.get("name", "default"),
            "expert_slots": cfg.expert_slots,
            "chunk": cfg.chunk,
            "spec": cfg.spec,
            "pcie_bw_gbps": pcie_bw,
            "decode_miss_rate_s": round(m_s, 4),
            "prefill_h2d_mib_per_chunk": round(prefill_h2d_bytes_per_chunk / MIB, 2),
            "decode_h2d_mib_per_step": round(decode_h2d_bytes_per_step / MIB, 2),
        },
        stages=["gpu", "pcie"],
        overlap=["gpu", "pcie"],
    )
    dev = w.add("gpu0", device(RTX_5090D_SPEC))
    kv = w.pool("kv_pool", "page", KV_POOL_PAGES)
    pcie_link = w.flow("pcie_h2d", "B/ns", pcie_bw)
    src = w.add("client", request_source(), scope="client")

    if cfg.spec > 0:
        if "spec_accept_weights" in scenario and scenario["spec_accept_weights"]:
            accept_weights = list(scenario["spec_accept_weights"])
        else:
            dist = spec_accept_distribution(
                cfg.spec,
                family="truncated_geometric",
                target_mean=float(scenario["mtp_accept_length"]),
                scale=1000,
            )
            accept_weights = list(dist.weights)
        sched = w.add(
            "sched",
            spec_serving_batcher(
                kv,
                max_num_batched_tokens=cfg.chunk,
                max_num_seqs=1,
                page_size=PAGE_SIZE,
                chunked_prefill=True,
                policy="prefill_first",
                allow_mixed_batch=False,
                spec_draft_tokens=cfg.spec,
                spec_draft_steps=1,
                spec_accept_weights=accept_weights,
                seed=42,
            ),
            scope="host",
        )
        cache = w.add("radix", prefix_cache(kv), scope="gpu0")
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        draft = w.add("mtp_draft", _strata_mtp_draft(dev, pcie_link, cfg, scenario, eff))
        w.connect(sched["draft_dispatch"], draft["work"])
        w.connect(draft["done"], sched["draft_done"])
    else:
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=cfg.chunk,
                max_num_seqs=1,
                page_size=PAGE_SIZE,
                chunked_prefill=True,
                policy="prefill_first",
                allow_mixed_batch=False,
            ),
            scope="host",
        )

    # Fork batch@1 into parallel GPU compute & PCIe H2D expert-streaming branches (--prefetch 1)
    # joined via batch_join(branches=2) -> step_finish()
    fork = w.add("step_fork", batch_join(branches=1), scope="gpu0")
    gpu_fwd = w.add("gpu_fwd", _strata_gpu_compute(dev, cfg, eff))
    h2d_pref = w.add(
        "h2d_prefill",
        batch_transfer_op(
            pcie_link,
            fixed_bytes=prefill_h2d_bytes_per_chunk,
            token_mode="prefill_only",
            alpha_ns=step_alpha_ns,
            stage="pcie_h2d_prefill",
        ),
        scope="pcie",
    )
    h2d_dec = w.add(
        "h2d_decode",
        batch_transfer_op(
            pcie_link,
            fixed_bytes=decode_h2d_bytes_per_step,
            token_mode="decode_only",
            alpha_ns=step_alpha_ns,
            stage="pcie_h2d_decode",
        ),
        scope="pcie",
    )
    join = w.add("step_join", batch_join(branches=2), scope="gpu0")
    fin = w.add("step_finish", step_finish(), scope="gpu0")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fork["work"])
    w.connect(fork["next"], gpu_fwd["work"])
    w.connect(fork["next"], h2d_pref["work"])
    w.connect(h2d_pref["next"], h2d_dec["work"])
    w.connect(gpu_fwd["next"], join["work"])
    w.connect(h2d_dec["next"], join["work"])
    w.connect(join["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])

    # Single cold natural-text request: prompt=2048, output=64
    w.send(0, src["arrive"], ("req_0", PROMPT_TOKENS, OUTPUT_TOKENS, "cold_nat", NEMO_KV_BPT, 0))
    return w


def _extract_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del scenario
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    req = sched_rep["requests"]["req_0"]
    ttft_ns = Fraction(req["ttft_ns"])
    completed_ns = Fraction(req["completed_ns"])
    end_ns = Fraction(report["simulation_end_ns"])

    prompt_ms = ttft_ns / Fraction(1_000_000)
    decode_ms = (completed_ns - ttft_ns) / Fraction(1_000_000)
    tpot_ms = decode_ms / Fraction(max(1, OUTPUT_TOKENS - 1))
    total_ms = end_ns / Fraction(1_000_000)

    vram_mib = Fraction(round(float(params["predicted_vram_mib"]) * 100), 100)
    return (
        {
            "total_ms": total_ms,
            "tpot_ms": tpot_ms,
            "prompt_ms": prompt_ms,
            "decode_ms": decode_ms,
        },
        {
            "predicted_vram_mib": vram_mib,
        },
    )


def _metric_envelope(values: list[float]) -> dict[str, float]:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    med = s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
    return {
        "min": round(s[0], 2),
        "median": round(med, 2),
        "max": round(s[-1], 2),
        "spread_pct": round(100.0 * (s[-1] - s[0]) / max(abs(med), 1e-12), 1),
    }


def _build_discriminating_probe_plan(
    nominal_preds: dict[str, dict[str, float]],
    envelopes: dict[str, dict[str, dict[str, float]]],
    vram_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use InfraRig plan_discriminating_probes() to rank minimal hardware probes."""
    hypotheses = [
        HypothesisSpec(
            hypothesis_id="H_low_miss_fast_pcie",
            description="Strong natural-text routing locality (miss@176~=0.15) & high PCIe H2D (~52 GB/s).",
            prior_weight=1.0,
            predicted_decision="st_s176_c2048_nospec",
        ),
        HypothesisSpec(
            hypothesis_id="H_mid_miss_mid_pcie",
            description="Moderate routing locality (miss@176~=0.45) & mid PCIe H2D (~32 GB/s).",
            prior_weight=1.0,
            predicted_decision="st_s176_c2048_nospec",
        ),
        HypothesisSpec(
            hypothesis_id="H_high_miss_slow_pcie",
            description="Near-uniform routing (miss@176~=0.66) & slow Windows WDDM PCIe (~12 GB/s).",
            prior_weight=1.0,
            predicted_decision="st_s176_c2048_nospec",
        ),
        HypothesisSpec(
            hypothesis_id="H_spec3_ceiling_accept",
            description="MTP --spec 3 achieves near-ceiling accept (~4.0 tok/step) with low miss (~0.15) & fast PCIe (52 GB/s).",
            prior_weight=1.0,
            predicted_decision="st_s160_c1024_spec3",
        ),
    ]
    probes = [
        ProbeCandidate(
            probe_id="probe_s176_c1024_full",
            description=(
                "Run ONE cold request (prompt=2048, out=64) on feasible baseline "
                "st_s176_c1024_nospec measuring TTFT (resolves effective PCIe H2D BW) and "
                "TPOT (resolves decode expert cache miss rate) + VRAM headroom."
            ),
            cost=1.0,
            metrics=("prompt_ms", "tpot_ms"),
            params={"variant_id": "st_s176_c1024_nospec", "prompt_tokens": 2048, "output_tokens": 64},
        ),
        ProbeCandidate(
            probe_id="probe_c2048_prefill_only",
            description="Run prompt=2048, out=2 on st_s176_c2048_nospec to verify VRAM & prefill speedup vs c1024.",
            cost=0.8,
            metrics=("prompt_ms", "vram_mib"),
            params={"variant_id": "st_s176_c2048_nospec", "prompt_tokens": 2048, "output_tokens": 2},
        ),
        ProbeCandidate(
            probe_id="probe_spec3_decode",
            description="Run prompt=2048, out=64 on st_s160_c1024_spec3 to measure empirical MTP accept length & verify-union penalty.",
            cost=1.2,
            metrics=("tpot_ms", "accept_length"),
            params={"variant_id": "st_s160_c1024_spec3", "prompt_tokens": 2048, "output_tokens": 64},
        ),
        ProbeCandidate(
            probe_id="probe_s128_vs_s176_miss",
            description="Run st_s128_c1024_nospec (out=64) to isolate expert cache slot elasticity.",
            cost=1.0,
            metrics=("tpot_ms",),
            params={"variant_id": "st_s128_c1024_nospec", "prompt_tokens": 2048, "output_tokens": 64},
        ),
    ]

    # Build anchor-aligned predictions from our actual simulation sweep
    p_base = nominal_preds["st_s176_c1024_nospec"]
    p_c2048 = nominal_preds["st_s176_c2048_nospec"]
    e_base = envelopes["st_s176_c1024_nospec"]
    e_c2048 = envelopes["st_s176_c2048_nospec"]
    e_spec3 = envelopes["st_s160_c1024_spec3"]
    e_s128 = envelopes["st_s128_c1024_nospec"]

    c2048_vram = vram_by_id["st_s176_c2048_nospec"]["predicted_vram_mib"]
    probe_predictions = {
        "H_low_miss_fast_pcie": {
            "probe_s176_c1024_full": {"prompt_ms": e_base["prompt_ms"]["min"], "tpot_ms": e_base["tpot_ms"]["min"]},
            "probe_c2048_prefill_only": {"prompt_ms": e_c2048["prompt_ms"]["min"], "vram_mib": c2048_vram},
            "probe_spec3_decode": {"tpot_ms": e_spec3["tpot_ms"]["min"] * 1.35, "accept_length": 2.5},
            "probe_s128_vs_s176_miss": {"tpot_ms": e_s128["tpot_ms"]["min"]},
        },
        "H_mid_miss_mid_pcie": {
            "probe_s176_c1024_full": {"prompt_ms": p_base["prompt_ms"], "tpot_ms": p_base["tpot_ms"]},
            "probe_c2048_prefill_only": {"prompt_ms": p_c2048["prompt_ms"], "vram_mib": c2048_vram},
            "probe_spec3_decode": {"tpot_ms": nominal_preds["st_s160_c1024_spec3"]["tpot_ms"], "accept_length": 2.5},
            "probe_s128_vs_s176_miss": {"tpot_ms": nominal_preds["st_s128_c1024_nospec"]["tpot_ms"]},
        },
        "H_high_miss_slow_pcie": {
            "probe_s176_c1024_full": {"prompt_ms": e_base["prompt_ms"]["max"], "tpot_ms": e_base["tpot_ms"]["max"]},
            "probe_c2048_prefill_only": {"prompt_ms": e_c2048["prompt_ms"]["max"], "vram_mib": c2048_vram},
            "probe_spec3_decode": {"tpot_ms": e_spec3["tpot_ms"]["max"], "accept_length": 1.0},
            "probe_s128_vs_s176_miss": {"tpot_ms": e_s128["tpot_ms"]["max"]},
        },
        "H_spec3_ceiling_accept": {
            "probe_s176_c1024_full": {"prompt_ms": e_base["prompt_ms"]["min"], "tpot_ms": e_base["tpot_ms"]["min"]},
            "probe_c2048_prefill_only": {"prompt_ms": e_c2048["prompt_ms"]["min"], "vram_mib": c2048_vram},
            "probe_spec3_decode": {"tpot_ms": e_spec3["tpot_ms"]["min"], "accept_length": 4.0},
            "probe_s128_vs_s176_miss": {"tpot_ms": e_s128["tpot_ms"]["min"]},
        },
    }

    voi_plan = plan_discriminating_probes(
        hypotheses,
        probe_predictions,
        probes,
        decision_regret_span=0.50,
    )
    # Build concise recommended_probe summary highlighting both VoI #1 and sequential 2-step gate
    recommended = {
        "primary_probe_id": "probe_s176_c1024_full",
        "voi_top_ranked_probe_id": voi_plan["top_probe_id"],
        "target_variant": "st_s176_c1024_nospec",
        "workload": {"prompt_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS},
        "why_first": (
            "A single cold run on feasible baseline st_s176_c1024_nospec simultaneously pins "
            "both dominant unknown physical parameters: effective PCIe H2D bandwidth (from "
            "prefill TTFT, where ~115 GiB of experts stream over PCIe) and natural-text "
            "decode expert cache miss rate (from TPOT). Immediately follow with "
            "probe_c2048_prefill_only to confirm c=2048 VRAM headroom before committing, or "
            "probe_spec3_decode if testing whether MTP acceptance length reaches the >3.5 "
            "break-even threshold."
        ),
        "ranked_probes": voi_plan["ranked_probes"],
        "indistinguishable_pairs": voi_plan["indistinguishable_pairs"],
    }
    return voi_plan, recommended


# ---------------------------------------------------------------------------
# Main Study Execution
# ---------------------------------------------------------------------------
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic LRU prefill table across unique (expert_slots, chunk) pairs
    lru_prefill_table: dict[tuple[int, int], dict[str, Any]] = {}
    for cfg in CANDIDATES:
        key = (cfg.expert_slots, cfg.chunk)
        if key not in lru_prefill_table:
            lru_prefill_table[key] = simulate_lru_prefill_misses_per_layer(
                cfg.expert_slots, cfg.chunk
            )

    # 2. VRAM predictions for all 7 candidates
    vram_list = [compute_vram_prediction(cfg) for cfg in CANDIDATES]
    vram_by_id = {v["variant_id"]: v for v in vram_list}
    feasible_cfgs = [cfg for cfg in CANDIDATES if vram_by_id[cfg.variant_id]["feasible"]]

    # 3. Migration audit (Model A -> Model B)
    migration_audit = build_migration_audit()

    # 4. Run full 3-scenario (optimistic / nominal / pessimistic) InfraRig research study
    #    across ALL 7 candidates (with hard VRAM feasibility constraint & SimPy parity!).
    study_scenarios = {
        "optimistic": {
            "name": "optimistic",
            "pcie_h2d_bw_gbps": 52.0,
            "decode_miss_rate_s176": 0.15,
            "mtp_accept_length": 4.0,
        },
        "nominal": {
            "name": "nominal",
            "pcie_h2d_bw_gbps": NOMINAL_PCIE_BW_GBPS,
            "decode_miss_rate_s176": NOMINAL_MISS_RATE_S176,
            "mtp_accept_length": NOMINAL_MTP_ACCEPT,
        },
        "pessimistic": {
            "name": "pessimistic",
            "pcie_h2d_bw_gbps": 12.0,
            "decode_miss_rate_s176": 0.66,
            "mtp_accept_length": 1.0,
        },
    }
    variants = [
        VariantSpec(
            variant_id=cfg.variant_id,
            label=f"s{cfg.expert_slots}_c{cfg.chunk}_{'spec' + str(cfg.spec) if cfg.spec else 'nospec'}",
            build_model=lambda s, c=cfg: build_strata_workspace(
                c, s, lru_prefill_table=lru_prefill_table
            ),
            evidence="first_principles_prediction",
            assumptions=(
                f"expert_slots={cfg.expert_slots} across {cfg.n_moe_layers} MoE layers",
                f"chunk={cfg.chunk} ({lru_prefill_table[(cfg.expert_slots, cfg.chunk)]['n_chunks']} chunks)",
                f"spec={cfg.spec} (--prefetch {cfg.prefetch})",
            ),
            metric_focus=("total_ms", "tpot_ms", "prompt_ms"),
            params={
                "expert_slots": cfg.expert_slots,
                "chunk": cfg.chunk,
                "spec": cfg.spec,
                "predicted_vram_mib": vram_by_id[cfg.variant_id]["predicted_vram_mib"],
            },
        )
        for cfg in CANDIDATES
    ]

    objectives = [
        ObjectiveSpec("total_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("tpot_ms", "lower", "ms/tok", "decode", tie_fraction=0.03),
        ObjectiveSpec("prompt_ms", "lower", "ms", "prefill", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec("predicted_vram_mib", "<=", USABLE_VRAM_MIB, "MiB", hard=True),
    ]

    research_report = run_research_study(
        variants,
        _extract_metrics,
        baseline_id=BASELINE_ID,
        scenarios=study_scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=2,
        tie_fraction=0.03,
        study_kind="migration",
        diff_scenario_id="nominal",
        verify_simpy_sample=4,
    )

    # Extract nominal predictions for all 7 variants from pareto_by_scenario buckets
    nominal_predictions: dict[str, dict[str, float]] = {}
    nom_pf = research_report["pareto_by_scenario"]["nominal"]
    for bucket in ("front", "epsilon_band", "dominated", "unresolved", "infeasible"):
        for ev in nom_pf.get(bucket, ()) or ():
            nominal_predictions[ev["candidate_id"]] = {
                "prompt_ms": round(float(ev["objectives"]["prompt_ms"]), 2),
                "decode_ms": round(float(ev["objectives"]["decode_ms"]), 2),
                "tpot_ms": round(float(ev["objectives"]["tpot_ms"]), 2),
                "total_ms": round(float(ev["objectives"]["total_ms"]), 2),
                "feasible": ev["status"] == "feasible",
                "regime": vram_by_id[ev["candidate_id"]]["regime"],
            }

    # 5. Full 3D no-prior physical-domain sweep over all 6 FEASIBLE variants
    #    (4 miss rates x 5 PCIe BWs = 20 pts for spec=0; x 5 MTP accept = 100 pts for spec=3)
    sweep_records_by_scenario: dict[str, list[EvaluationRecord]] = {}
    env_acc: dict[str, dict[str, list[float]]] = {
        cfg.variant_id: {"prompt_ms": [], "decode_ms": [], "tpot_ms": [], "total_ms": []}
        for cfg in feasible_cfgs
    }
    raw_sweep_rows: list[dict[str, Any]] = []
    replay_memo: dict[str, dict[str, Any]] = {}
    eval_cache: dict[tuple[str, float, float, float | None], tuple[str, dict[str, Fraction], dict[str, Any]]] = {}

    # Track nospec vs spec3 grid for clean scenario alignment in shortlist
    for miss_176 in MISS_RATE_GRID:
        for pcie_bw in PCIE_BW_GRID:
            for mtp_len in MTP_ACCEPT_GRID:
                sid = f"m{miss_176:.2f}_bw{int(pcie_bw)}_a{mtp_len:.2f}"
                scen = {
                    "name": sid,
                    "decode_miss_rate_s176": miss_176,
                    "pcie_h2d_bw_gbps": pcie_bw,
                    "mtp_accept_length": mtp_len,
                }
                recs: list[EvaluationRecord] = []
                for cfg in feasible_cfgs:
                    eff_mtp = mtp_len if cfg.spec > 0 else None
                    ekey = (cfg.variant_id, miss_176, pcie_bw, eff_mtp)
                    vram_mib = vram_by_id[cfg.variant_id]["predicted_vram_mib"]
                    if ekey in eval_cache:
                        sha, obj_map, met_map = eval_cache[ekey]
                    else:
                        model = build_strata_workspace(
                            cfg, scen, lru_prefill_table=lru_prefill_table
                        ).compile()
                        sha = model.sha256
                        if sha not in replay_memo:
                            replay_memo[sha] = replay_with_artifacts(model)
                        art = replay_memo[sha]
                        obj_map, met_map = _extract_metrics(
                            art, {"predicted_vram_mib": vram_mib}, scen
                        )
                        eval_cache[ekey] = (sha, obj_map, met_map)
                    c_map, status = evaluate_constraints(met_map, constraints)
                    rec = EvaluationRecord(
                        candidate_id=cfg.variant_id,
                        scenario_id=sid,
                        params={
                            "expert_slots": cfg.expert_slots,
                            "chunk": cfg.chunk,
                            "spec": cfg.spec,
                            "predicted_vram_mib": vram_mib,
                        },
                        objectives=obj_map,
                        constraints=c_map,
                        status=status,
                        model_sha256=sha,
                        bottleneck=None,
                        evidence="first_principles_prediction",
                    )
                    recs.append(rec)
                    # Record unique parameter evaluations per variant (avoid weighting nospec 5x)
                    if cfg.spec > 0 or mtp_len == NOMINAL_MTP_ACCEPT:
                        for k in ("prompt_ms", "decode_ms", "tpot_ms", "total_ms"):
                            env_acc[cfg.variant_id][k].append(float(obj_map[k]))
                        raw_sweep_rows.append(
                            {
                                "variant_id": cfg.variant_id,
                                "miss_176": miss_176,
                                "pcie_bw_gbps": pcie_bw,
                                "mtp_accept": eff_mtp,
                                "prompt_ms": round(float(obj_map["prompt_ms"]), 2),
                                "decode_ms": round(float(obj_map["decode_ms"]), 2),
                                "tpot_ms": round(float(obj_map["tpot_ms"]), 2),
                                "total_ms": round(float(obj_map["total_ms"]), 2),
                            }
                        )
                sweep_records_by_scenario[sid] = recs

    uncertainty_envelopes: dict[str, dict[str, dict[str, float]]] = {
        vid: {k: _metric_envelope(vals) for k, vals in metrics.items()}
        for vid, metrics in env_acc.items()
    }

    # Shortlists across the full 100-scenario 3D physical grid (K=2)
    sl_makespan = select_shortlist(
        sweep_records_by_scenario,
        objectives,
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="total_ms",
    )
    sl_tpot = select_shortlist(
        sweep_records_by_scenario,
        objectives,
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="tpot_ms",
    )

    # Sensitivity summary via InfraRig Layer 1 uncertainty kernel along 1D axes
    # (1) MTP acceptance axis at nominal (miss=0.45, bw=32) and optimistic (miss=0.15, bw=52)
    mtp_axis_records: dict[str, list[EvaluationRecord]] = {}
    mtp_axis_meta: dict[str, dict[str, Any]] = {}
    for mtp_len in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        sid = f"mtp_{mtp_len:.2f}"
        scen = {
            "name": sid,
            "decode_miss_rate_s176": 0.15,
            "pcie_h2d_bw_gbps": 52.0,
            "mtp_accept_length": mtp_len,
        }
        mtp_axis_meta[sid] = {
            "factor": "mtp_accept_length",
            "label": f"a={mtp_len:.2f}",
            "value": mtp_len,
            "shape": "geometric",
            "is_baseline_anchor": mtp_len == 2.5,
        }
        recs = []
        for vid in ("st_s176_c2048_nospec", "st_s176_c1024_nospec", "st_s160_c1024_spec3"):
            cfg = next(c for c in CANDIDATES if c.variant_id == vid)
            model = build_strata_workspace(cfg, scen, lru_prefill_table=lru_prefill_table).compile()
            art = replay_memo.setdefault(model.sha256, replay_with_artifacts(model))
            vram_mib = vram_by_id[vid]["predicted_vram_mib"]
            obj_map, met_map = _extract_metrics(art, {"predicted_vram_mib": vram_mib}, scen)
            c_map, status = evaluate_constraints(met_map, constraints)
            recs.append(
                EvaluationRecord(
                    candidate_id=vid,
                    scenario_id=sid,
                    params={"spec": cfg.spec, "chunk": cfg.chunk},
                    objectives=obj_map,
                    constraints=c_map,
                    status=status,
                    model_sha256=model.sha256,
                    bottleneck=None,
                    evidence="first_principles_prediction",
                )
            )
        mtp_axis_records[sid] = recs

    mtp_sens = summarize_uncertainty_sensitivity(
        mtp_axis_records,
        mtp_axis_meta,
        objectives,
        baseline_id="st_s176_c1024_nospec",
        primary_objective="tpot_ms",
        tie_fraction=0.03,
        budget_k=2,
    )

    # 6. Build VoI-ranked probe plan
    voi_plan, recommended_probe = _build_discriminating_probe_plan(
        nominal_predictions, uncertainty_envelopes, vram_by_id
    )

    # 7. Exact break-even check for spec3 vs s176_c1024_nospec (analytical + DES)
    e_1 = _expected_unique_experts(NEMO_NUM_EXPERTS, NEMO_TOP_K, 1)
    e_4 = _expected_unique_experts(NEMO_NUM_EXPERTS, NEMO_TOP_K, 4)
    # Note: s160 has slightly higher miss rate than s176
    breakeven_accept_by_miss: dict[str, float] = {}
    for m176 in MISS_RATE_GRID:
        m160 = decode_miss_rate_for_slots(160, m176)
        # H2D bytes per output token parity:
        # 40 * e_1 * m176 == (40 * e_4 + 1 * e_3) * m160 / L_accept
        e_3 = _expected_unique_experts(NEMO_NUM_EXPERTS, NEMO_TOP_K, 3)
        l_be = ((40.0 * e_4 + e_3) * m160) / (40.0 * e_1 * m176)
        breakeven_accept_by_miss[f"miss176_{m176:.2f}"] = round(l_be, 2)

    # 8. Assemble predictions.json
    predictions: dict[str, Any] = {
        "schema": 1,
        "study": "strata_agent_blind_trial",
        "evidence_mode": "pure_cpu_pre_measurement_prediction",
        "hardware": {
            "device": "RTX 5090 D (Windows CUDA)",
            "total_vram_mib": TOTAL_VRAM_MIB,
            "usable_vram_mib": USABLE_VRAM_MIB,
            "fp16_tflops": 209.5,
            "fp8_tflops": 419.0,
            "fp4_tflops": 1187.5,
            "hbm_gbps": 1792.0,
            "pcie_h2d_bounds_gbps": [12.0, 52.0],
        },
        "workload": {
            "prompt_tokens": PROMPT_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
            "decode_steps_measured": OUTPUT_TOKENS - 1,
            "max_context": MAX_CONTEXT,
            "kv_base": KV_BASE,
            "prefetch": 1,
            "note": "tpot_ms = decode_ms / (output_tokens - 1), matching InfraRig serving convention.",
        },
        "vram_predictions": {v["variant_id"]: v for v in vram_list},
        "migration_audit": migration_audit,
        "lru_prefill_simulation": {
            f"s{s}_c{c}": info for (s, c), info in sorted(lru_prefill_table.items())
        },
        "nominal_assumptions": {
            "pcie_h2d_bw_gbps": NOMINAL_PCIE_BW_GBPS,
            "decode_miss_rate_s176": NOMINAL_MISS_RATE_S176,
            "mtp_accept_length": NOMINAL_MTP_ACCEPT,
        },
        "nominal_predictions": nominal_predictions,
        "uncertainty_envelopes": uncertainty_envelopes,
        "spec3_breakeven_accept_length": {
            "e_unique_experts_d1": round(e_1, 2),
            "e_unique_experts_d4": round(e_4, 2),
            "by_miss_rate_s176": breakeven_accept_by_miss,
            "max_possible_accept_length": 4.0,
            "note": (
                f"Under independent coupon-collector expert union (E(4)={e_4:.2f} vs E(1)={e_1:.2f}) "
                "and lower slot count (160 vs 176), break-even MTP acceptance exceeds the "
                "physical maximum of 4.0 tok/step whenever miss rate dominates TPOT. "
                "Correlated token routing inside a 4-token draft block would lower E(4) and "
                "should be checked directly via probe_spec3_decode."
            ),
        },
        "shortlist_makespan": {
            "budget_k": 2,
            "shortlist_ids": sl_makespan["shortlist_ids"],
            "worst_case_regret": round(float(sl_makespan["worst_case_regret"]), 4),
            "unanimous_exclusions": sl_makespan["unanimous_exclusions"],
            "consensus_choice": sl_makespan["consensus_choice"],
            "consensus_reason": sl_makespan.get("consensus_reason"),
            "reduction_ratio": round(float(sl_makespan["reduction_ratio"]), 4),
            "solver": sl_makespan.get("solver"),
        },
        "shortlist_tpot": {
            "budget_k": 2,
            "shortlist_ids": sl_tpot["shortlist_ids"],
            "worst_case_regret": round(float(sl_tpot["worst_case_regret"]), 4),
            "unanimous_exclusions": sl_tpot["unanimous_exclusions"],
            "consensus_choice": sl_tpot["consensus_choice"],
            "consensus_reason": sl_tpot.get("consensus_reason"),
            "reduction_ratio": round(float(sl_tpot["reduction_ratio"]), 4),
            "solver": sl_tpot.get("solver"),
        },
        "recommended_probe": recommended_probe,
        "simpy_parity": research_report["simpy_parity"],
        "research_study_digest": research_report["study_digest"],
        "unique_des_models_replayed": len(replay_memo),
    }

    (OUT_DIR / "predictions.json").write_text(
        json.dumps(predictions, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "research_report.json").write_text(
        json.dumps(research_report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # 9. Export InfraRig L1 SVG & Markdown artifacts
    (OUT_DIR / "research_report_infrarig.md").write_text(
        export_research_markdown(research_report), encoding="utf-8"
    )
    (OUT_DIR / "pareto_total_vs_tpot.svg").write_text(
        export_research_svg(
            research_report,
            x_objective="total_ms",
            y_objective="tpot_ms",
            mode="pareto",
        ),
        encoding="utf-8",
    )
    (OUT_DIR / "tradeoff_vs_baseline.svg").write_text(
        export_research_svg(research_report, mode="tradeoff"), encoding="utf-8"
    )
    (OUT_DIR / "uncertainty_mtp_tpot.svg").write_text(
        export_uncertainty_svg(
            mtp_sens,
            factor_name="mtp_accept_length",
            objective_name="tpot_ms",
        ),
        encoding="utf-8",
    )
    (OUT_DIR / "uncertainty_mtp_summary.md").write_text(
        export_uncertainty_markdown(mtp_sens), encoding="utf-8"
    )

    # Generate clean custom SVG charts for (a) VRAM feasibility budget & (b) uncertainty envelopes
    (OUT_DIR / "vram_budget.svg").write_text(_render_vram_svg(vram_list), encoding="utf-8")
    (OUT_DIR / "uncertainty_envelopes.svg").write_text(
        _render_envelope_svg(uncertainty_envelopes, nominal_predictions), encoding="utf-8"
    )

    # 10. Write comprehensive human-readable report.md
    (OUT_DIR / "report.md").write_text(
        _render_report_md(predictions, vram_list, lru_prefill_table, research_report, mtp_sens),
        encoding="utf-8",
    )

    # Concise stdout summary
    print("=== Strata Pre-Measurement Migration Study Complete ===")
    print(f"SimPy parity: {predictions['simpy_parity']['status']} "
          f"(checked={predictions['simpy_parity']['checked']} models)")
    print(f"Unique DES models replayed: {len(replay_memo)}")
    print("\nVRAM Feasibility:")
    for v in vram_list:
        print(f"  {v['variant_id']:<24} {v['predicted_vram_mib']:>9.2f} MiB  "
              f"({v['utilization_pct_of_usable']:>5.1f}%)  {v['regime']:<14} feasible={v['feasible']}")
    print("\nNominal Predictions (bw=32 GB/s, miss@176=0.45, mtp_accept=2.5):")
    for vid, m in sorted(nominal_predictions.items(), key=lambda kv: kv[1]["total_ms"]):
        tag = "FEAS" if m["feasible"] else "OVFL"
        print(f"  [{tag}] {vid:<24} prompt={m['prompt_ms']:>8.1f} ms  "
              f"decode={m['decode_ms']:>8.1f} ms  tpot={m['tpot_ms']:>6.2f} ms/tok  "
              f"total={m['total_ms']:>8.1f} ms")
    print(f"\nShortlist makespan (K=2): {predictions['shortlist_makespan']['shortlist_ids']} "
          f"(worst_regret={predictions['shortlist_makespan']['worst_case_regret']:.4f})")
    print(f"Shortlist TPOT     (K=2): {predictions['shortlist_tpot']['shortlist_ids']} "
          f"(worst_regret={predictions['shortlist_tpot']['worst_case_regret']:.4f})")
    print(f"Recommended first probe : {recommended_probe['primary_probe_id']} "
          f"(VoI #1: {recommended_probe['voi_top_ranked_probe_id']})")
    return 0


def _render_vram_svg(vram_list: list[dict[str, Any]]) -> str:
    w, h = 820, 360
    left, right, top, bottom = 210, 40, 50, 45
    plot_w = w - left - right
    max_mib = 40_000.0
    row_h = (h - top - bottom) / len(vram_list)
    usable_x = left + plot_w * (USABLE_VRAM_MIB / max_mib)
    hw_x = left + plot_w * (USABLE_VRAM_MIB * 0.95 / max_mib)
    tot_x = left + plot_w * (TOTAL_VRAM_MIB / max_mib)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui,sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill="#111827">Predicted GPU VRAM Footprint — 7 Strata Candidates (RTX 5090 D)</text>',
    ]
    # Grid lines
    for mib in (0, 10_000, 20_000, 30_000, 40_000):
        gx = left + plot_w * (mib / max_mib)
        parts.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{h-bottom}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{h-bottom+18}" text-anchor="middle" font-size="11" fill="#6b7280">{mib//1000} GiB</text>')

    colors = {"safe": "#059669", "high_watermark": "#d97706", "overflow": "#dc2626"}
    for i, v in enumerate(vram_list):
        cy = top + i * row_h + row_h * 0.2
        bh = row_h * 0.6
        bw = plot_w * (min(v["predicted_vram_mib"], max_mib) / max_mib)
        col = colors[v["regime"]]
        parts.append(f'<text x="{left-10}" y="{cy + bh*0.68:.1f}" text-anchor="end" font-size="11" fill="#1f2937">{v["variant_id"]}</text>')
        parts.append(f'<rect x="{left}" y="{cy:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
        label = f'{v["predicted_vram_mib"]:,.0f} MiB ({v["utilization_pct_of_usable"]:.1f}%)'
        tx = min(left + bw + 6, w - 140)
        parts.append(f'<text x="{tx:.1f}" y="{cy + bh*0.68:.1f}" font-size="10.5" font-weight="600" fill="{col if v["regime"]=="overflow" else "#111827"}">{label}</text>')

    # Threshold lines
    parts.append(f'<line x1="{hw_x:.1f}" y1="{top-4}" x2="{hw_x:.1f}" y2="{h-bottom}" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,3"/>')
    parts.append(f'<line x1="{usable_x:.1f}" y1="{top-4}" x2="{usable_x:.1f}" y2="{h-bottom}" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append(f'<line x1="{tot_x:.1f}" y1="{top-4}" x2="{tot_x:.1f}" y2="{h-bottom}" stroke="#6b7280" stroke-width="1.2" stroke-dasharray="2,3"/>')
    parts.append(f'<text x="{usable_x:.1f}" y="{top-9}" text-anchor="middle" font-size="10" fill="#dc2626" font-weight="600">Usable 30,991 MiB</text>')
    parts.append(f'<text x="{hw_x-34:.1f}" y="{h-8}" text-anchor="middle" font-size="9.5" fill="#d97706">95% WM</text>')
    parts.append(f'<text x="{tot_x+24:.1f}" y="{h-8}" text-anchor="middle" font-size="9.5" fill="#6b7280">Total 32,579</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def _render_envelope_svg(
    envelopes: dict[str, dict[str, dict[str, float]]],
    nominal: dict[str, dict[str, float]],
) -> str:
    ordered = sorted(envelopes.keys(), key=lambda vid: envelopes[vid]["total_ms"]["median"])
    w, h = 840, 340
    left, right, top, bottom = 210, 45, 50, 48
    plot_w = w - left - right
    max_ms = max(envelopes[v]["total_ms"]["max"] for v in ordered) * 1.08
    row_h = (h - top - bottom) / len(ordered)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui,sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill="#111827">End-to-End Makespan Uncertainty Envelopes (Feasible Variants, No-Prior Grid)</text>',
        f'<text x="{w/2}" y="42" text-anchor="middle" font-size="11" fill="#6b7280">PCIe H2D in [12, 52] GB/s · Decode miss@176 in [0.15, 0.66] · MTP accept in [1.0, 4.0]</text>',
    ]
    step = 10_000 if max_ms > 30_000 else 5_000
    g = 0
    while g <= max_ms:
        gx = left + plot_w * (g / max_ms)
        parts.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{h-bottom}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{h-bottom+18}" text-anchor="middle" font-size="10.5" fill="#6b7280">{g/1000:.0f} s</text>')
        g += step

    for i, vid in enumerate(ordered):
        e = envelopes[vid]["total_ms"]
        cy = top + (i + 0.5) * row_h
        x_min = left + plot_w * (e["min"] / max_ms)
        x_med = left + plot_w * (e["median"] / max_ms)
        x_max = left + plot_w * (e["max"] / max_ms)
        x_nom = left + plot_w * (nominal[vid]["total_ms"] / max_ms)
        bar_col = "#0284c7" if "spec3" not in vid else "#7c3aed"
        parts.append(f'<text x="{left-10}" y="{cy+4:.1f}" text-anchor="end" font-size="11" fill="#1f2937">{vid}</text>')
        parts.append(f'<rect x="{x_min:.1f}" y="{cy-8:.1f}" width="{max(2.0, x_max-x_min):.1f}" height="16" rx="4" fill="{bar_col}" opacity="0.28"/>')
        parts.append(f'<line x1="{x_min:.1f}" y1="{cy:.1f}" x2="{x_max:.1f}" y2="{cy:.1f}" stroke="{bar_col}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{x_med:.1f}" cy="{cy:.1f}" r="4.5" fill="{bar_col}"/>')
        parts.append(f'<rect x="{x_nom-3:.1f}" y="{cy-7:.1f}" width="6" height="14" fill="#111827" opacity="0.85"/>')
        parts.append(f'<text x="{x_max+6:.1f}" y="{cy+4:.1f}" font-size="9.5" fill="#374151">[{e["min"]/1000:.1f}s, {e["max"]/1000:.1f}s]</text>')

    parts.append(f'<text x="{w/2}" y="{h-10}" text-anchor="middle" font-size="10.5" fill="#4b5563">Shaded band: [min, max] · Circle: median · Dark tick: nominal (32 GB/s, miss=0.45, accept=2.5)</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def _render_report_md(
    predictions: dict[str, Any],
    vram_list: list[dict[str, Any]],
    lru_table: dict[tuple[int, int], dict[str, Any]],
    research_report: dict[str, Any],
    mtp_sens: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Pre-Measurement Migration Study: Qwen4-35B-A3B (SGLang) -> Nemotron-3.5-Super-120B-A12B (Strata)")
    lines.append("")
    lines.append("> **Evidence Mode**: Pure-CPU offline pre-measurement prediction (`first_principles_prediction`) using public RTX 5090 D specs, static GGUF metadata, uncalibrated `EfficiencySpec()` defaults, and deterministic LRU prefill simulation. Zero GPU runs, zero SSH, zero prior hardware measurements.")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(f"- **VRAM Feasibility**: 6 of 7 candidates fit inside the `30,991 MiB` usable VRAM budget; **`st_s256_c1024_nospec` overflows** (`{predictions['vram_predictions']['st_s256_c1024_nospec']['predicted_vram_mib']:,.1f} MiB`, `{predictions['vram_predictions']['st_s256_c1024_nospec']['utilization_pct_of_usable']:.1f}%` of usable VRAM).")
    lines.append(f"- **Dominant Bottleneck**: **PCIe H2D expert weight streaming** (`~59.1 GiB` cold routed experts per full prefill pass; `~2.6–9.8 GiB` per decode step if 100% miss) overwhelms GPU compute/HBM (`~2–4 ms/tok`).")
    lines.append(f"- **Chunk Thrashing**: Under LRU with `slots <= 176 < 512`, splitting `prompt=2048` into `chunk=1024` (2 chunks) or `chunk=256` (8 chunks) reloads nearly all 512 experts per chunk — **`1.94×`** (`c=1024`) and **`7.54×`** (`c=256`) PCIe traffic amplification versus `chunk=2048`.")
    lines.append(f"- **Speculative MTP (`--spec 3`) Risk**: Verifying 4 tokens activates ~`{predictions['spec3_breakeven_accept_length']['e_unique_experts_d4']:.2f}` unique experts/layer vs `{predictions['spec3_breakeven_accept_length']['e_unique_experts_d1']:.1f}` at `d=1` (`{predictions['spec3_breakeven_accept_length']['e_unique_experts_d4']/predictions['spec3_breakeven_accept_length']['e_unique_experts_d1']:.2f}×` union) across **41** MoE layers with only `160` cache slots (vs `176`). Under independent coupon-collector routing, break-even acceptance exceeds `4.0` tok/step — meaning **`st_s160_c1024_spec3` risks regressing TPOT** unless intra-block routing is strongly correlated.")
    lines.append(f"- **Shortlists (`K=2`)**: Makespan **`{predictions['shortlist_makespan']['shortlist_ids']}`** (worst-case regret `{predictions['shortlist_makespan']['worst_case_regret']:.4f}`), TPOT **`{predictions['shortlist_tpot']['shortlist_ids']}`** (worst-case regret `{predictions['shortlist_tpot']['worst_case_regret']:.4f}`).")
    lines.append(f"- **Top Probe**: Run **`{predictions['recommended_probe']['primary_probe_id']}`** first (single cold request on `st_s176_c1024_nospec`, pins both PCIe H2D BW and decode miss rate; VoI #1 under unit cost is `{predictions['recommended_probe']['voi_top_ranked_probe_id']}`).")
    lines.append(f"- **Dual-Backend Parity**: `SimPyScheduler == HeapScheduler` status **`{predictions['simpy_parity']['status']}`** (`checked={predictions['simpy_parity']['checked']}` models).")
    lines.append("")
    lines.append("## 2. VRAM Feasibility Breakdown")
    lines.append("")
    lines.append("![VRAM Budget](vram_budget.svg)")
    lines.append("")
    lines.append("| Variant | Slots | Chunk | Spec | MoE Layers | Non-Exp (MiB) | Expert Cache + Align (MiB) | KV+SSM (MiB) | Runtime+MTP (MiB) | Total (MiB) | % Usable | Regime | Feasible |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for v in vram_list:
        b = v["breakdown_mib"]
        exp_tot = b["expert_cache_raw_mib"] + b["expert_cache_alignment_mib"]
        kv_ssm = b["kv_cache_4096_bf16_mib"] + b["ssm_state_fp32_mib"]
        rt_mtp = b["cuda_runtime_and_scratchpad_mib"] + b["mtp_draft_non_expert_and_ws_mib"]
        lines.append(
            f"| `{v['variant_id']}` | {v['expert_slots']} | {v['chunk']} | {v['spec']} | "
            f"{v['n_moe_layers']} | {b['resident_non_expert_weights_mib']:,.0f} | "
            f"{exp_tot:,.1f} | {kv_ssm:,.0f} | {rt_mtp:,.0f} | "
            f"**{v['predicted_vram_mib']:,.1f}** | {v['utilization_pct_of_usable']:.1f}% | "
            f"`{v['regime']}` | `{v['feasible']}` |"
        )
    lines.append("")
    c2048_v = predictions["vram_predictions"]["st_s176_c2048_nospec"]
    wm_mib = USABLE_VRAM_MIB * HIGH_WATERMARK_BPS / 10_000
    lines.append(f"> **Note**: `st_s176_c2048_nospec` lands at `{c2048_v['predicted_vram_mib']:,.1f} MiB` (`{c2048_v['utilization_pct_of_usable']:.1f}%` of `{USABLE_VRAM_MIB:,} MiB`), only `~{wm_mib - c2048_v['predicted_vram_mib']:,.0f} MiB` below the 95% high watermark (`{wm_mib:,.1f} MiB`). Verify free WDDM headroom on hardware before running `chunk=2048` in production.")
    lines.append("")
    lines.append("## 3. Cross-Model Migration Audit (Model A -> Model B)")
    lines.append("")
    ma = predictions["migration_audit"]
    ed = ma["exact_static_delta"]
    lines.append(f"- **Regime Transition**: `{ma['regime_transition']}` (`ModelArch` proxy reports `{ma['infrarig_proxy_weight_gib']:.2f} GiB` weights at TP=1 without offloading)")
    lines.append(f"- **Exact Static GGUF Delta**: `{ed['source_resident_vram_gib']:.1f} GiB` resident (Model A) -> **`{ed['target_gguf_total_weight_gib']:.2f} GiB`** total GGUF (Model B = `{ed['target_weight_to_usable_vram_ratio']:.2f}x` usable VRAM; `{ed['target_routed_experts_40l_gib']:.2f} GiB` routed experts in 40 main layers)")
    lines.append(f"- **KV / State Shift**: KV cache bytes/token shifts from `{ed['source_kv_bytes_per_token']:,} B/tok` (FP8, 10 layers) to **`{ed['target_kv_bytes_per_token_bf16']:,} B/tok`** (BF16, 8 layers); Mamba-2 SSM state = **`{ed['target_ssm_state_bytes_per_seq_fp32']/MIB:.1f} MiB/seq`** (FP32, 40 layers).")
    lines.append(f"- **Coverage Summary (proxy)**: `{ma['coverage_summary']}`")
    lines.append(f"- **High-Severity Risks**: {ma['risk_summary']['high']} (`total={ma['risk_summary']['total']}`)")
    lines.append("")
    lines.append("**Key Migration Risks & Schema Note:**")
    for r in ma["negative_transfer_risks"]:
        lines.append(f"- `[{r['severity'].upper()}]` `{r['risk_id']}`: {r['message']}")
    lines.append("")
    lines.append(f"> **Modeling Note**: {ed['model_arch_proxy_limitation']}")
    lines.append("")
    lines.append("## 4. LRU Prefill Thrashing Amplification (`prompt=2048`)")
    lines.append("")
    lines.append("| Slots | Chunk | Chunks | Avg Misses / Layer (Total) | Amplification vs 512 | Prefill H2D Traffic (40L, GiB) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for (s, c), info in sorted(lru_table.items()):
        gb = NEMO_MOE_LAYERS * info["avg_misses_per_layer_total"] * NEMO_EXPERT_RAW_BYTES / GIB
        lines.append(
            f"| {s} | {c} | {info['n_chunks']} | {info['avg_misses_per_layer_total']:,.1f} | "
            f"**{info['amplification_vs_cold512']:.2f}x** | {gb:.1f} GiB |"
        )
    lines.append("")
    lines.append("## 5. Nominal Predictions (`PCIe=32 GB/s, miss@176=0.45, MTP accept=2.5`)")
    lines.append("")
    lines.append("| Rank | Variant | Feasible | Prompt (ms) | Decode (ms) | TPOT (ms/tok) | Total (ms) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for rank, (vid, m) in enumerate(
        sorted(predictions["nominal_predictions"].items(), key=lambda kv: kv[1]["total_ms"]),
        start=1,
    ):
        lines.append(
            f"| {rank} | `{vid}` | `{m['feasible']}` | {m['prompt_ms']:,.1f} | "
            f"{m['decode_ms']:,.1f} | {m['tpot_ms']:.2f} | **{m['total_ms']:,.1f}** |"
        )
    lines.append("")
    lines.append("## 6. Uncertainty Envelopes (No-Prior Full Physical Grid)")
    lines.append("")
    lines.append("![Uncertainty Envelopes](uncertainty_envelopes.svg)")
    lines.append("")
    lines.append("| Variant | Total min / med / max (ms) | TPOT min / med / max (ms/tok) | Prompt min / med / max (ms) | Total Spread |")
    lines.append("|---|---|---|---|---:|")
    for vid in sorted(
        predictions["uncertainty_envelopes"].keys(),
        key=lambda k: predictions["uncertainty_envelopes"][k]["total_ms"]["median"],
    ):
        e = predictions["uncertainty_envelopes"][vid]
        lines.append(
            f"| `{vid}` | {e['total_ms']['min']:,.0f} / {e['total_ms']['median']:,.0f} / {e['total_ms']['max']:,.0f} | "
            f"{e['tpot_ms']['min']:.2f} / {e['tpot_ms']['median']:.2f} / {e['tpot_ms']['max']:.2f} | "
            f"{e['prompt_ms']['min']:,.0f} / {e['prompt_ms']['median']:,.0f} / {e['prompt_ms']['max']:,.0f} | "
            f"{e['total_ms']['spread_pct']:.0f}% |"
        )
    lines.append("")
    lines.append("### MTP `--spec 3` Break-Even Analysis")
    be = predictions["spec3_breakeven_accept_length"]
    lines.append(f"- Unique active experts/layer per step: `d=1` -> `{be['e_unique_experts_d1']}`, `d=4` -> **`{be['e_unique_experts_d4']}`** (`{be['e_unique_experts_d4']/be['e_unique_experts_d1']:.2f}x` union).")
    lines.append(f"- Break-even acceptance length vs `st_s176_c1024_nospec`: `{be['by_miss_rate_s176']}` (physical maximum is `4.0` tok/step).")
    lines.append(f"- {be['note']}")
    lines.append("")
    lines.append("![MTP Sensitivity](uncertainty_mtp_tpot.svg)")
    lines.append("")
    lines.append("## 7. Shortlists & Recommended Minimal Hardware Probe")
    lines.append("")
    sm = predictions["shortlist_makespan"]
    st = predictions["shortlist_tpot"]
    lines.append(f"- **Makespan Shortlist (`K=2`)**: `{sm['shortlist_ids']}` (worst-case regret `{sm['worst_case_regret']:.4f}`, reduction `{sm['reduction_ratio']*100:.1f}%`, solver `{sm['solver']}`)")
    lines.append(f"- **TPOT Shortlist (`K=2`)**: `{st['shortlist_ids']}` (worst-case regret `{st['worst_case_regret']:.4f}`, reduction `{st['reduction_ratio']*100:.1f}%`, solver `{st['solver']}`)")
    lines.append("> **Shortlist tie-break note**: Because `st_s176_c2048_nospec` achieves `0.0000` regret in every scenario on `total_ms` (and ties `st_s176_c1024_nospec` on `tpot_ms`), `select_shortlist(budget_k=2)` breaks equal-regret ties lexicographically and fills the second slot with `st_s128_c1024_nospec` (even though it is unanimously dominated). Practically, the non-dominated top-2 deployment pair is `['st_s176_c2048_nospec', 'st_s176_c1024_nospec']` (with `st_s160_c1024_spec3` as the speculative probe candidate).")
    lines.append(f"- **Recommended First Probe**: **`{predictions['recommended_probe']['primary_probe_id']}`** on `{predictions['recommended_probe']['target_variant']}`")
    lines.append(f"  - {predictions['recommended_probe']['why_first']}")
    lines.append("")
    lines.append("| Rank | Probe ID | Cost | VoI Score | Separation | Flip Pairs |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for idx, p in enumerate(predictions["recommended_probe"]["ranked_probes"], start=1):
        lines.append(
            f"| {idx} | `{p['probe_id']}` | {p['cost']:.1f} | {p['score']:.3f} | "
            f"{p['separation']:.3f} | {p['decision_flip_pairs']} |"
        )
    lines.append("")
    lines.append("## 8. Generated Artifacts")
    lines.append("")
    lines.append("- `predictions.json` — structured predictions, VRAM breakdown, migration audit, envelopes, shortlists, and probe plan")
    lines.append("- `research_report.json` / `research_report_infrarig.md` — InfraRig native `schema: 1` research report")
    lines.append("- `vram_budget.svg` — VRAM feasibility bar chart with 95% watermark & 30,991 MiB limit")
    lines.append("- `uncertainty_envelopes.svg` — full no-prior makespan envelopes across feasible candidates")
    lines.append("- `pareto_total_vs_tpot.svg` / `tradeoff_vs_baseline.svg` — InfraRig L1 SVG exports")
    lines.append("- `uncertainty_mtp_tpot.svg` / `uncertainty_mtp_summary.md` — InfraRig MTP acceptance sensitivity curve")
    lines.append(f"- Study digest: `{predictions['research_study_digest']}`")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
