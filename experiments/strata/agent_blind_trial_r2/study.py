"""Offline blind-trial InfraRig modeling & decision study: v04-r2-strata-unseen.

Mathematical Model:
    Evaluates a cross-engine, cross-architecture migration from pure-GPU resident
    ``Qwen4-35B-A3B-NVFP4`` (``WSL2 SGLang``) to hybrid CPU/GPU expert-cache
    ``Nemotron-3.5-Super-120B-A12B-NVFP4`` (``Windows Strata``, ``--prefetch 1``)
    on a single RTX 5090 D workstation (``30,991 MiB`` usable VRAM, ``55.84 GiB``
    free host DRAM before launch, PCIe Gen5 x16 interconnect with unknown effective
    H2D bandwidth prior to measurement).

    1. **VRAM & Host-Memory Feasibility Audit** (``estimate_memory_budget`` &
       ``audit_model_migration``):
       For each candidate ``(expert_slots=S, chunk=C, spec=K)``:
           n_moe_cached  = 40 + 1_{K > 0}   (blk.88 MTP adds a 41st MoE layer)
           B_cache       = n_moe_cached * S * 3_162_112   [bytes]
           B_non_expert  = 5_580 * 2^20                   [bytes]
           B_kv          = 32 * 2^20                      [bytes] (BF16, ctx=4096)
           B_ssm         = 160 * 2^20                     [bytes] (FP32 SSM state)
           B_rt          = (1_229 if C == 128 else 1_408) * 2^20
           B_mtp         = (356 * 2^20) if K > 0 else 0
           B_total       = B_cache + B_non_expert + B_kv + B_ssm + B_rt + B_mtp
       Feasibility checks ``B_total <= 30_991 * 2^20`` (exact usable VRAM).
       Host-memory pinning audit checks total offloaded routed experts
       (``40 * 512 * 3_096_576 = 59.0625 GiB``) against free host RAM
       (``55.84 GiB``), flagging ``host_pin_overflow:target`` when page-locked
       allocation cannot hold the expert arena (forcing unpinned/mmap staging
       fallback where H2D bandwidth can collapse toward ``~1 GB/s``).

    2. **Discrete-Event Prefetch-Overlapped Serving Pipeline**:
       Uses InfraRig catalog blocks inside a ``@subsystem`` forward pipeline with
       ``batch_fork@1`` / ``batch_join@1(branches=2)`` modeling ``--prefetch 1``
       overlap between H2D expert transfers (``expert_cache_op@1`` bound to shared
       ``pcie_h2d`` flow in ``B/ns``) and GPU compute/memory stages
       (``launch_overhead_op@1``, ``elementwise_op@1``, ``gemm_op@1``,
       ``gqa_attention_op@1``, ``linear_attn_op@1``, ``grouped_moe_op@1``).
       Speculative variants (``spec in {2, 3}``) use uncached ``spec_batcher@1``
       with a 1-layer MTP draft subsystem (``blk.88``) sharing the exact same
       physical ``compute``, ``memory``, and ``pcie_h2d`` flows.

    3. **No-Prior Physical-Domain Uncertainty & Sensitivity Sweep**:
       Spans three unknown physical axes without assumed prior densities:
       - Effective H2D bandwidth ``pcie_h2d_bpns`` in ``[1, 48]`` B/ns (from
         ``~1 GB/s`` unpinned/mmap fallback floor up to ``48 GB/s`` pinned PCIe
         Gen5 x16 sustained throughput);
       - Expert routing skew ``routing_skew_bps`` in ``[0, 10_000]`` bps
         (uniform coupon-collector occupancy to fully hot-skewed reuse);
       - Speculative acceptance fraction ``spec_accept_level`` in ``[0.0, 1.0]``
         mapped to ``[1.0, K + 1]`` tokens/verify step via
         ``spec_accept_distribution()`` (floor, truncated-geometric interior,
         and ceiling).

    4. **Minimax-Regret Shortlists & VoI Discriminating Probe Ranking**:
       Computes ``K=2`` Minimax-Regret shortlists via ``select_shortlist()`` for
       both ``total_ms`` (makespan) and ``tpot_ms``, pairwise dominance/win counts,
       and ranks candidate hardware probes using ``plan_discriminating_probes()``
       driven directly by simulated DES predictions across distinct physical
       winner regimes.

Reference(s):
    - docs/en/ARCHITECTURE_V03A.md, docs/en/ARCHITECTURE_V03B.md
    - infrarig/library/arch.py (ModelArch, MemoryBudget, estimate_memory_budget)
    - infrarig/library/research.py (ModelProfile, audit_model_migration, VariantSpec)
    - infrarig/analysis/dse.py (select_shortlist, ObjectiveSpec, ConstraintSpec)
    - infrarig/analysis/uncertainty.py (spec_accept_distribution, summarize_uncertainty_sensitivity)
    - infrarig/analysis/research.py (model_diff, plan_discriminating_probes)

Applicability:
    Pure-CPU offline reproducible modeling script runnable via:
        uv run --offline --no-project --with simpy==4.1.2 python experiments/strata/agent_blind_trial_r2/study.py
    Use ``--verify`` to re-run and assert schema/parity/SHA-256 checks against
    ``out/predictions.json``.

Simplifications & Omissions:
    - Uses uncalibrated default ``EfficiencySpec()`` roofline priors (no live GPU
      measurements or remote traces).
    - Models steady-state expected LRU hit rate per step via ``expert_cache_op@1``
      rather than per-expert discrete eviction tables over concrete token IDs.
    - Approximates ``--prefetch 1`` overlap via ``max(gpu_compute_branch, h2d_branch)``
      per step inside ``batch_fork@1`` / ``batch_join@1``.
    - Uses standard ``token_mode="active_seqs"`` from ``derive_layer_params()`` on ``lm_head``.
    - Does not model Windows WDDM virtual memory paging slowdown above ``30,991 MiB``;
      overflow candidates are flagged infeasible rather than assigned synthetic spill times.
    - Envelopes are deterministic physical-domain bounds, NOT statistical confidence
      intervals or Bayesian posteriors.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

# Ensure repo root is importable when run directly as a script path.
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    select_shortlist,
)
from infrarig.analysis.research import (
    HypothesisSpec,
    ProbeCandidate,
    model_diff,
    plan_discriminating_probes,
)
from infrarig.analysis.uncertainty import (
    spec_accept_distribution,
    summarize_uncertainty_sensitivity,
)
from infrarig.core.schedulers import HeapScheduler
from infrarig.library import (
    BF16,
    FP32,
    GPU,
    NVFP4,
    DispatchSpec,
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
    spec_batcher,
    step_finish,
)
from infrarig.library.research import ModelProfile, audit_model_migration
from infrarig.library.runner import replay_with_artifacts

# ---------------------------------------------------------------------------
# Constants (all derived strictly from the task specification)
# ---------------------------------------------------------------------------

MIB = 1024**2
GIB = 1024**3

# Hardware: RTX 5090 D + 64 GiB host DRAM
GPU_TOTAL_VRAM_BYTES = 32_579 * MIB
GPU_USABLE_VRAM_BYTES = 30_991 * MIB
HOST_INSTALLED_BYTES = 64 * GIB
HOST_VISIBLE_BYTES = int(round(63.37 * GIB))
HOST_FREE_BEFORE_LAUNCH_BYTES = int(round(55.84 * GIB))

RTX_5090D = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "int8": 419_000, "fp4": 1_187_500},
    memory_bytes=GPU_TOTAL_VRAM_BYTES,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)

# Exact Q8_0 (8.5 bits/elem) vendor-neutral DType for GQA projections & lm_head
Q8_0 = DType("q8_0", "17/2", "int8")

# Target model geometry: Nemotron-3.5-Super-120B-A12B-NVFP4 (nemotron_h_moe)
EXPERT_RAW_BYTES = 3_096_576  # 2 * 1024 * 2688 * 4.5 / 8
EXPERT_ALIGN_BYTES = 65_536
EXPERT_SLOT_BYTES = EXPERT_RAW_BYTES + EXPERT_ALIGN_BYTES  # 3,162,112 B
NUM_MOE_LAYERS_BASE = 40
NUM_EXPERTS = 512
TOP_K = 22
ROUTED_EXPERTS_TOTAL_BYTES = NUM_MOE_LAYERS_BASE * NUM_EXPERTS * EXPERT_SLOT_BYTES  # padded
ROUTED_EXPERTS_RAW_BYTES = NUM_MOE_LAYERS_BASE * NUM_EXPERTS * EXPERT_RAW_BYTES  # 59.0625 GiB
TOKEN_EMBD_HOST_BYTES = 1_024 * MIB
SPLIT_GGUF_TOTAL_BYTES = int(round(66.70 * GIB))

NON_EXPERT_RESIDENT_BYTES = 5_580 * MIB
KV_CACHE_BYTES_4096 = 32 * MIB
SSM_STATE_FP32_BYTES = 160 * MIB
RUNTIME_SCRATCH_C128_BYTES = 1_229 * MIB
RUNTIME_SCRATCH_C512_BYTES = 1_408 * MIB
MTP_AUX_BYTES = 356 * MIB

# Workload
PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
MAX_CONTEXT = 4096
KV_PAGE_SIZE = 16
KV_POOL_PAGES = MAX_CONTEXT // KV_PAGE_SIZE  # 256 pages

BASELINE_ID = "r2_s144_c512_nospec"

# Source model geometry: Qwen4-35B-A3B-NVFP4 (WSL2 SGLang pure-GPU resident)
SOURCE_ARCH = ModelArch(
    hidden_size=2048,
    num_layers=40,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=256,
    vocab_size=151_936,
    full_attn_layers=10,
    linear_attn_layers=30,
    linear_num_k_heads=16,
    linear_num_v_heads=32,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel=4,
    num_experts=256,
    top_k=8,
    moe_intermediate_size=512,
    shared_intermediate_size=512,
    moe_layers=40,
    dense_ffn_layers=0,
    mlp_matrices=3,
    attn_q_gate=True,
)
SOURCE_QUANT = QuantPolicy(
    weight=NVFP4,
    activation=NVFP4,
    kv_cache=BF16,
    recurrent_state=FP32,
    overrides={
        "lm_head": QuantRule(weight=BF16, activation=BF16, compute_key="bf16"),
    },
)

# Target model geometry: Nemotron-3.5-Super-120B-A12B-NVFP4 (88 base blocks)
TARGET_ARCH = ModelArch(
    hidden_size=4096,
    num_layers=88,
    num_q_heads=32,
    num_kv_heads=2,
    head_dim=128,
    vocab_size=131_072,
    full_attn_layers=8,
    linear_attn_layers=40,
    linear_num_k_heads=128,
    linear_num_v_heads=128,
    linear_key_head_dim=64,
    linear_value_head_dim=128,
    linear_conv_kernel=4,
    num_experts=NUM_EXPERTS,
    top_k=TOP_K,
    moe_intermediate_size=2688,
    shared_intermediate_size=5376,
    moe_layers=NUM_MOE_LAYERS_BASE,
    dense_ffn_layers=0,
    moe_latent_size=1024,
    mlp_matrices=2,
)
TARGET_QUANT = QuantPolicy(
    weight=NVFP4,
    activation=NVFP4,
    kv_cache=BF16,
    recurrent_state=FP32,
    overrides={
        "full_proj": QuantRule(weight=Q8_0, activation=BF16, compute_key="int8"),
        "gqa_attention": QuantRule(qk_compute_key="bf16", pv_compute_key="bf16"),
        "linear_proj": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
        "linear_attn": QuantRule(weight=BF16, activation=BF16, compute_key="bf16"),
        "moe_latent_proj": QuantRule(weight=BF16, activation=BF16, compute_key="bf16"),
        "moe_ffn": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
        "shared_expert": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
        "lm_head": QuantRule(weight=Q8_0, activation=BF16, compute_key="int8"),
    },
)

CATALOG_BLOCKS_USED: list[str] = [
    "batch_fork@1",
    "batch_join@1",
    "elementwise_op@1",
    "expert_cache_op@1",
    "gemm_op@1",
    "gqa_attention_op@1",
    "grouped_moe_op@1",
    "launch_overhead_op@1",
    "linear_attn_op@1",
    "request_source@1",
    "serving_batcher@1",
    "spec_batcher@1",
    "step_finish@1",
]


@dataclass(frozen=True)
class CandidateConfig:
    variant_id: str
    expert_slots: int
    chunk_size: int
    spec_tokens: int


CANDIDATES: tuple[CandidateConfig, ...] = (
    CandidateConfig("r2_s224_c512_nospec", expert_slots=224, chunk_size=512, spec_tokens=0),
    CandidateConfig("r2_s96_c512_nospec", expert_slots=96, chunk_size=512, spec_tokens=0),
    CandidateConfig("r2_s144_c512_nospec", expert_slots=144, chunk_size=512, spec_tokens=0),
    CandidateConfig("r2_s180_c512_nospec", expert_slots=180, chunk_size=512, spec_tokens=0),
    CandidateConfig("r2_s180_c128_nospec", expert_slots=180, chunk_size=128, spec_tokens=0),
    CandidateConfig("r2_s156_c512_spec2", expert_slots=156, chunk_size=512, spec_tokens=2),
    CandidateConfig("r2_s144_c512_spec3", expert_slots=144, chunk_size=512, spec_tokens=3),
)

# No-prior physical-domain sweep grids (NO assumed point priors)
H2D_BW_GRID_BPNS: tuple[int, ...] = (1, 4, 16, 48)  # 1 GB/s mmap floor -> 48 GB/s PCIe Gen5 x16
SKEW_GRID_BPS: tuple[int, ...] = (0, 3000, 6000, 9000)  # uniform -> high locality
SPEC_LEVEL_GRID: tuple[tuple[str, float], ...] = (
    ("floor", 0.0),      # mean = 1.0 tokens/verify step (worst case)
    ("mid_geom", 0.5),   # truncated geometric centered at 1 + 0.5 * K
    ("ceiling", 1.0),    # mean = K + 1 tokens/verify step (best case)
)


def _runtime_scratch_bytes(chunk_size: int) -> int:
    if chunk_size == 128:
        return RUNTIME_SCRATCH_C128_BYTES
    if chunk_size == 512:
        return RUNTIME_SCRATCH_C512_BYTES
    raise ValueError(f"unsupported chunk_size={chunk_size}")


def _target_memory_budget(cfg: CandidateConfig, target_summary: dict[str, Any]) -> dict[str, Any]:
    """Compute exact VRAM & host-RAM pinning budget for one candidate via estimate_memory_budget."""
    n_moe_cached = NUM_MOE_LAYERS_BASE + (1 if cfg.spec_tokens > 0 else 0)
    expert_cache_bytes = n_moe_cached * cfg.expert_slots * EXPERT_SLOT_BYTES
    mtp_aux_bytes = MTP_AUX_BYTES if cfg.spec_tokens > 0 else 0
    rt_bytes = _runtime_scratch_bytes(cfg.chunk_size)

    # Supply exact component breakdown through summary/extra fields so
    # estimate_memory_budget() evaluates the hardware-authoritative footprint
    # (non-expert resident GPU weights + cache slots + KV + SSM + runtime + MTP).
    exact_summary = {
        "total_weight_bytes": NON_EXPERT_RESIDENT_BYTES + expert_cache_bytes,
        "kv_bytes_per_token": int(target_summary["kv_bytes_per_token"]),
        "linear_state_bytes_per_seq": int(target_summary["linear_state_bytes_per_seq"]),
    }
    budget = estimate_memory_budget(
        exact_summary,
        RTX_5090D,
        kv_total_tokens=MAX_CONTEXT,
        recurrent_state_slots=1,
        extra_weight_bytes=mtp_aux_bytes,
        graph_and_runtime_bytes=rt_bytes,
        usable_capacity_bytes=GPU_USABLE_VRAM_BYTES,
        high_watermark_bps=9_500,
        host_memory_bytes=HOST_FREE_BEFORE_LAUNCH_BYTES,
        host_pin_fraction_bps=10_000,
        offload_weight_bytes=ROUTED_EXPERTS_RAW_BYTES,
    )
    if budget.exceeds_capacity:
        regime = "overflow"
    elif budget.utilization_bps is not None and budget.utilization_bps >= 9_500:
        regime = "high_watermark"
    else:
        regime = "safe"

    return {
        "pred_vram_mib": round(budget.total_required_bytes / MIB, 2),
        "headroom_mib": round((budget.headroom_bytes or 0) / MIB, 2),
        "utilization_pct": round((budget.utilization_bps or 0) / 100.0, 2),
        "regime": regime,
        "feasible": not budget.exceeds_capacity,
        "expert_cache_layers": n_moe_cached,
        "expert_cache_mib": round(expert_cache_bytes / MIB, 2),
        "mtp_aux_mib": round(mtp_aux_bytes / MIB, 2),
        "runtime_scratch_mib": round(rt_bytes / MIB, 2),
        "host_pin_exceeds": budget.host_pin_exceeds,
        "host_pin_overflow_gib": round(budget.host_pin_overflow_bytes / GIB, 2),
        "offload_vs_free_host_gib": round(
            (ROUTED_EXPERTS_RAW_BYTES - expert_cache_bytes) / GIB, 2
        ),
        "warnings": list(budget.warnings),
    }


def _spec_weights_for_level(draft_tokens: int, shape: str, level: float) -> list[int]:
    """Build integer spec_accept_weights of length draft_tokens + 1 from normalized level."""
    if draft_tokens <= 0:
        return []
    target_mean = 1.0 + draft_tokens * level
    if shape == "floor" or level <= 0.0:
        dist = spec_accept_distribution(draft_tokens, family="degenerate", target_mean=1.0)
    elif shape == "ceiling" or level >= 1.0:
        dist = spec_accept_distribution(
            draft_tokens, family="degenerate", target_mean=float(draft_tokens + 1)
        )
    else:
        dist = spec_accept_distribution(
            draft_tokens, family="truncated_geometric", target_mean=target_mean
        )
    return list(dist.weights)


@subsystem
def _nemotron_forward_subsystem(w, dev, pcie_link, params, *, cache_slots: int, routing_skew_bps: int):
    """Prefetch-overlapped (--prefetch 1) Nemotron-3.5-Super hybrid forward pipeline."""
    scope = f"{dev.arch_family}0"
    fork = w.add("prefetch_fork", batch_fork(), scope="host")

    # Branch A: H2D expert cache misses contending on shared PCIe link flow.
    h2d = w.add(
        "expert_h2d",
        expert_cache_op(
            pcie_link,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            cache_slots=cache_slots,
            expert_weight_bytes=EXPERT_SLOT_BYTES,
            layers=NUM_MOE_LAYERS_BASE,
            routing_skew_bps=routing_skew_bps,
            miss_overhead_ns=0,
            streams=1,
            stage="expert_h2d",
        ),
        scope="pcie",
    )

    # Branch B: GPU resident compute & memory pipeline (all 88 base blocks + lm_head).
    launch = w.add("launch", launch_overhead_op(**params["launch"]), scope=scope)
    elem = w.add("elementwise", elementwise_op(dev.memory(), **params["elementwise"]), scope=scope)
    f_proj = w.add("full_proj", gemm_op(dev.compute("matmul"), dev.memory(), **params["full_proj"]), scope=scope)
    gqa = w.add("gqa", gqa_attention_op(dev.compute("attention"), dev.memory(), **params["gqa_attention"]), scope=scope)
    l_proj = w.add("linear_proj", gemm_op(dev.compute("matmul"), dev.memory(), **params["linear_proj"]), scope=scope)
    ssm = w.add("linear_attn", linear_attn_op(dev.compute("linear_attn"), dev.memory(), **params["linear_attn"]), scope=scope)
    lat_proj = w.add("moe_latent_proj", gemm_op(dev.compute("matmul"), dev.memory(), **params["moe_latent_proj"]), scope=scope)
    sh_ffn = w.add("shared_ffn", gemm_op(dev.compute("matmul"), dev.memory(), **params["shared_ffn"]), scope=scope)
    moe = w.add("moe_ffn", grouped_moe_op(dev.compute("moe"), dev.memory(), **params["moe_ffn"]), scope=scope)
    head = w.add("lm_head", gemm_op(dev.compute("matmul"), dev.memory(), **params["lm_head"]), scope=scope)

    join = w.add("prefetch_join", batch_join(branches=2), scope="host")
    fin = w.add("finish", step_finish(), scope=scope)

    # Wire Branch A (H2D)
    w.connect(fork["next"], h2d["work"])
    w.connect(h2d["next"], join["work"])

    # Wire Branch B (GPU)
    gpu_chain = [launch, elem, f_proj, gqa, l_proj, ssm, lat_proj, sh_ffn, moe, head]
    w.connect(fork["next"], gpu_chain[0]["work"])
    for up, dn in zip(gpu_chain, gpu_chain[1:]):
        w.connect(up["next"], dn["work"])
    w.connect(gpu_chain[-1]["next"], join["work"])

    w.connect(join["next"], fin["work"])
    return {"work": fork["work"], "done": fin["done"]}


@subsystem
def _mtp_draft_subsystem(w, dev, pcie_link, params, *, cache_slots: int, routing_skew_bps: int):
    """1-layer MTP speculative draft block (blk.88) sharing GPU & PCIe flows."""
    scope = f"{dev.arch_family}0"
    fork = w.add("mtp_fork", batch_fork(), scope="host")

    # Draft block blk.88 adds a 41st MoE layer subject to the same cache_slots & PCIe link.
    h2d = w.add(
        "mtp_expert_h2d",
        expert_cache_op(
            pcie_link,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            cache_slots=cache_slots,
            expert_weight_bytes=EXPERT_SLOT_BYTES,
            layers=1,
            routing_skew_bps=routing_skew_bps,
            miss_overhead_ns=0,
            streams=1,
            stage="mtp_expert_h2d",
        ),
        scope="pcie",
    )

    lat_p = dict(params["moe_latent_proj"], layers=1, stage="mtp_latent_proj")
    sh_p = dict(params["shared_ffn"], layers=1, stage="mtp_shared_ffn")
    moe_p = dict(params["moe_ffn"], layers=1, stage="mtp_grouped_moe")
    head_p = dict(params["lm_head"], layers=1, stage="mtp_lm_head")

    lat_proj = w.add("mtp_latent_proj", gemm_op(dev.compute("matmul"), dev.memory(), **lat_p), scope=scope)
    sh_ffn = w.add("mtp_shared_ffn", gemm_op(dev.compute("matmul"), dev.memory(), **sh_p), scope=scope)
    moe = w.add("mtp_moe_ffn", grouped_moe_op(dev.compute("moe"), dev.memory(), **moe_p), scope=scope)
    head = w.add("mtp_lm_head", gemm_op(dev.compute("matmul"), dev.memory(), **head_p), scope=scope)

    join = w.add("mtp_join", batch_join(branches=2), scope="host")
    fin = w.add("mtp_finish", step_finish(), scope=scope)

    w.connect(fork["next"], h2d["work"])
    w.connect(h2d["next"], join["work"])

    gpu_chain = [lat_proj, sh_ffn, moe, head]
    w.connect(fork["next"], gpu_chain[0]["work"])
    for up, dn in zip(gpu_chain, gpu_chain[1:]):
        w.connect(up["next"], dn["work"])
    w.connect(gpu_chain[-1]["next"], join["work"])

    w.connect(join["next"], fin["work"])
    return {"work": fork["work"], "done": fin["done"]}


def _build_candidate_workspace(cfg: CandidateConfig, scenario: dict[str, Any]) -> Workspace:
    """Build a complete InfraRig Workspace for one feasible candidate & scenario."""
    pcie_bw = int(scenario["pcie_h2d_bpns"])
    skew_bps = int(scenario["routing_skew_bps"])
    spec_shape = str(scenario.get("spec_shape", "mid_geom"))
    spec_level = float(scenario.get("spec_level", 0.5))

    params = derive_layer_params(
        TARGET_ARCH,
        RTX_5090D,
        TARGET_QUANT,
        ParallelSpec(tp=1, ep=1),
        EfficiencySpec(),
        routing_skew_bps=skew_bps,
        graph_max_tokens=16 if cfg.spec_tokens > 0 else 4,
        graph_max_seqs=1,
    )
    kv_bpt = int(params["summary"]["kv_bytes_per_token"])

    w = Workspace(
        metadata={
            "study": "v04-r2-strata-unseen",
            "variant_id": cfg.variant_id,
            "expert_slots": cfg.expert_slots,
            "chunk_size": cfg.chunk_size,
            "spec_tokens": cfg.spec_tokens,
            "pcie_h2d_bpns": pcie_bw,
            "routing_skew_bps": skew_bps,
            "spec_shape": spec_shape if cfg.spec_tokens > 0 else "nospec",
            "spec_level": spec_level if cfg.spec_tokens > 0 else 0.0,
            "evidence_tier": "first_principles_prediction",
        }
    )
    dev = w.add("gpu0", device(RTX_5090D))
    pcie_link = w.flow("pcie_h2d", "B/ns", pcie_bw)
    kv = w.pool("kv_pool", "page", KV_POOL_PAGES)
    src = w.add("client", request_source(), scope="client")
    fwd = w.add(
        "forward",
        _nemotron_forward_subsystem(
            dev,
            pcie_link,
            params,
            cache_slots=cfg.expert_slots,
            routing_skew_bps=skew_bps,
        ),
    )

    if cfg.spec_tokens > 0:
        weights = _spec_weights_for_level(cfg.spec_tokens, spec_shape, spec_level)
        draft = w.add(
            "draft",
            _mtp_draft_subsystem(
                dev,
                pcie_link,
                params,
                cache_slots=cfg.expert_slots,
                routing_skew_bps=skew_bps,
            ),
        )
        sched = w.add(
            "sched",
            spec_batcher(
                kv,
                max_num_batched_tokens=cfg.chunk_size,
                max_num_seqs=1,
                page_size=KV_PAGE_SIZE,
                chunked_prefill=True,
                policy="prefill_first",
                allow_mixed_batch=False,
                spec_draft_tokens=cfg.spec_tokens,
                spec_draft_steps=cfg.spec_tokens,
                spec_accept_weights=weights,
                seed=0,
            ),
            scope="host",
        )
        w.connect(sched["draft_dispatch"], draft["work"])
        w.connect(draft["done"], sched["draft_done"])
    else:
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=cfg.chunk_size,
                max_num_seqs=1,
                page_size=KV_PAGE_SIZE,
                chunked_prefill=True,
                policy="prefill_first",
                allow_mixed_batch=False,
            ),
            scope="host",
        )

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    # Cold single-sequence request (identical canonical input across all variants).
    w.send(0, src["arrive"], ("r0", PROMPT_TOKENS, OUTPUT_TOKENS, "cold_r0", kv_bpt, 0))
    return w


def _extract_metrics(artifacts: dict[str, Any]) -> dict[str, Fraction]:
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    req = sched_rep["requests"]["r0"]
    ttft_ns = Fraction(req["ttft_ns"])
    completed_ns = Fraction(req["completed_ns"])
    decode_ns = completed_ns - ttft_ns
    tpot_ns = decode_ns / Fraction(max(1, OUTPUT_TOKENS - 1))
    return {
        "total_ms": completed_ns / Fraction(1_000_000),
        "prompt_ms": ttft_ns / Fraction(1_000_000),
        "decode_ms": decode_ns / Fraction(1_000_000),
        "tpot_ms": tpot_ns / Fraction(1_000_000),
    }


def _compute_pairwise_rankings(
    records_by_scenario: dict[str, list[EvaluationRecord]],
    feasible_ids: list[str],
    objective_name: str,
) -> dict[str, dict[str, int]]:
    """Count scenario wins for every ordered pair (a beats b) on objective_name."""
    wins: dict[str, dict[str, int]] = {
        a: {b: 0 for b in feasible_ids if b != a} for a in feasible_ids
    }
    for sid, recs in records_by_scenario.items():
        by_id = {r.candidate_id: float(r.objectives[objective_name]) for r in recs}
        for i, a in enumerate(feasible_ids):
            for b in feasible_ids[i + 1 :]:
                if by_id[a] < by_id[b]:
                    wins[a][b] += 1
                elif by_id[b] < by_id[a]:
                    wins[b][a] += 1
    return wins


def run_study() -> dict[str, Any]:
    # 1. Profiles & migration audit
    source_profile = ModelProfile(
        name="qwen4_35b_a3b_nvfp4_sglang",
        arch=SOURCE_ARCH,
        device=RTX_5090D,
        quant=SOURCE_QUANT,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=MAX_CONTEXT,
        recurrent_state_slots=1,
        extra_weight_bytes=int(round(1.51 * GIB)),  # align to ~19.7 GiB stated weight footprint
        graph_and_runtime_bytes=2 * GIB,
        usable_capacity_bytes=GPU_USABLE_VRAM_BYTES,
    )
    target_params = derive_layer_params(
        TARGET_ARCH, RTX_5090D, TARGET_QUANT, ParallelSpec(tp=1, ep=1), EfficiencySpec()
    )
    target_profile = ModelProfile(
        name="nemotron_3_5_super_120b_a12b_nvfp4_strata",
        arch=TARGET_ARCH,
        device=RTX_5090D,
        quant=TARGET_QUANT,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=MAX_CONTEXT,
        recurrent_state_slots=1,
        graph_and_runtime_bytes=RUNTIME_SCRATCH_C512_BYTES,
        usable_capacity_bytes=GPU_USABLE_VRAM_BYTES,
        host_memory_bytes=HOST_FREE_BEFORE_LAUNCH_BYTES,
        host_pin_fraction_bps=10_000,
        offload_weight_bytes=ROUTED_EXPERTS_RAW_BYTES,
    )
    migration_audit = audit_model_migration(
        source_profile,
        target_profile,
        ref_prefill_tokens=PROMPT_TOKENS,
        ref_decode_tokens=1,
        ref_kv_len=PROMPT_TOKENS + OUTPUT_TOKENS,
    )

    # 2. Per-variant VRAM + host-RAM feasibility audit (all 7 candidates)
    vram_predictions: dict[str, dict[str, Any]] = {}
    vram_details: dict[str, dict[str, Any]] = {}
    feasible_cfgs: list[CandidateConfig] = []
    infeasible_ids: list[str] = []
    for cfg in CANDIDATES:
        detail = _target_memory_budget(cfg, target_params["summary"])
        vram_details[cfg.variant_id] = detail
        vram_predictions[cfg.variant_id] = {
            "pred_vram_mib": detail["pred_vram_mib"],
            "regime": detail["regime"],
            "feasible": detail["feasible"],
        }
        if detail["feasible"]:
            feasible_cfgs.append(cfg)
        else:
            infeasible_ids.append(cfg.variant_id)

    feasible_ids = [c.variant_id for c in feasible_cfgs]

    # Build explicit risk list summarizing audit + engine/migration findings
    audit_risk_codes = sorted({r["code"] for r in migration_audit["negative_transfer_risks"]})
    # Add explicit per-candidate overflow note and engine/host-pinning risk summary
    migration_summary = {
        "source_model": source_profile.name,
        "target_model": target_profile.name,
        "hardware": {
            "gpu_total_mib": 32_579,
            "gpu_usable_mib": 30_991,
            "host_installed_gib": 64.0,
            "host_visible_gib": 63.37,
            "host_free_before_launch_gib": 55.84,
            "split_gguf_gib": 66.70,
            "routed_experts_raw_gib": round(ROUTED_EXPERTS_RAW_BYTES / GIB, 4),
            "routed_experts_padded_gib": round(ROUTED_EXPERTS_TOTAL_BYTES / GIB, 4),
            "token_embd_host_mib": 1_024,
        },
        "regime_transition": migration_audit["memory_comparison"]["regime_transition"],
        "risk_codes": audit_risk_codes,
        "risk_summary": migration_audit["risk_summary"],
        "negative_transfer_risks": migration_audit["negative_transfer_risks"],
        "coverage_summary": migration_audit["coverage_summary"],
        "prioritized_bench_plan": migration_audit["prioritized_bench_plan"][:5],
        "infeasible_candidates": infeasible_ids,
        "per_variant_vram_detail": vram_details,
        "engine_migration_note": (
            "Migrating WSL2 SGLang (pure-GPU resident) -> Windows Strata (--prefetch 1 "
            "hybrid CPU/GPU expert cache) invalidates pure-GPU host-overhead and memory-"
            "residency priors; routed experts (59.0625 GiB raw, plus 1 GiB host-mapped "
            "token_embd) exceed free host RAM (55.84 GiB), risking page-locked pinning "
            "failure and unpinned/mmap H2D fallback (~1 GB/s)."
        ),
    }

    # 3. Build no-prior Cartesian uncertainty scenarios
    scenarios: dict[str, dict[str, Any]] = {}
    scenario_meta: dict[str, dict[str, Any]] = {}
    for bw, skew, (sp_shape, sp_level) in itertools.product(
        H2D_BW_GRID_BPNS, SKEW_GRID_BPS, SPEC_LEVEL_GRID
    ):
        sid = f"bw{bw}_skew{skew}_{sp_shape}"
        scenarios[sid] = {
            "pcie_h2d_bpns": bw,
            "routing_skew_bps": skew,
            "spec_shape": sp_shape,
            "spec_level": sp_level,
        }
        scenario_meta[sid] = {
            "factor": "cartesian",
            "label": f"bw={bw}|skew={skew}|{sp_shape}",
            "value": None,
            "shape": "cartesian",
            "is_baseline_anchor": False,
            "factors": {
                "pcie_h2d_bpns": {"label": f"{bw}Bns", "value": float(bw), "shape": "grid"},
                "routing_skew_bps": {"label": f"{skew}bps", "value": float(skew), "shape": "grid"},
                "spec_accept_level": {"label": sp_shape, "value": float(sp_level), "shape": sp_shape},
            },
        }

    # 4. Run DES replays with model_sha256 memoization for all 6 feasible variants
    objectives = [
        ObjectiveSpec("total_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("tpot_ms", "lower", "ms/tok", "decode", tie_fraction=0.03),
        ObjectiveSpec("prompt_ms", "lower", "ms", "prefill", tie_fraction=0.03),
        ObjectiveSpec("decode_ms", "lower", "ms", "decode", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec("vram_mib", "<=", GPU_USABLE_VRAM_BYTES / MIB, "MiB", hard=True),
    ]

    replay_cache: dict[str, tuple[dict[str, Any], dict[str, Fraction]]] = {}
    compiled_nominal: dict[str, Any] = {}
    records_by_scenario: dict[str, list[EvaluationRecord]] = {sid: [] for sid in scenarios}
    sim_by_var_scen: dict[tuple[str, str], dict[str, float]] = {}

    nominal_sid = "bw16_skew3000_mid_geom"
    cache_hits = 0
    exact_runs = 0

    for sid, sparams in scenarios.items():
        for cfg in feasible_cfgs:
            model = _build_candidate_workspace(cfg, sparams).compile()
            sha = model.sha256
            if sid == nominal_sid:
                compiled_nominal[cfg.variant_id] = model
            if sha in replay_cache:
                cache_hits += 1
                _art, metrics = replay_cache[sha]
            else:
                exact_runs += 1
                art = replay_with_artifacts(model, scheduler=HeapScheduler)
                metrics = _extract_metrics(art)
                replay_cache[sha] = (art, metrics)

            vram_mib = vram_details[cfg.variant_id]["pred_vram_mib"]
            c_map, status = evaluate_constraints({"vram_mib": vram_mib}, constraints)
            rec = EvaluationRecord(
                candidate_id=cfg.variant_id,
                scenario_id=sid,
                params={
                    "variant_id": cfg.variant_id,
                    "expert_slots": cfg.expert_slots,
                    "chunk_size": cfg.chunk_size,
                    "spec_tokens": cfg.spec_tokens,
                },
                objectives=dict(metrics),
                constraints=c_map,
                status=status,
                model_sha256=sha,
                bottleneck=None,
                evidence="first_principles_prediction",
            )
            records_by_scenario[sid].append(rec)
            sim_by_var_scen[(cfg.variant_id, sid)] = {k: float(v) for k, v in metrics.items()}

    # 5. Structural model_diff vs baseline at nominal scenario (integrity audit)
    base_model = compiled_nominal[BASELINE_ID]
    diff_summary: dict[str, Any] = {}
    for vid in feasible_ids:
        if vid == BASELINE_ID:
            continue
        d = model_diff(base_model, compiled_nominal[vid], base_label=BASELINE_ID, target_label=vid)
        diff_summary[vid] = {
            "high_risk_flags": [rf for rf in d["risk_flags"] if rf["severity"] == "high"],
            "all_risk_codes": [rf["code"] for rf in d["risk_flags"]],
            "identical": d["identical"],
        }

    # 6. Dual-backend HeapScheduler vs SimPyScheduler parity across ALL 6 feasible variants
    from infrarig.core.schedulers import SimPyScheduler

    checked_variants: list[str] = []
    parity_mismatches: list[dict[str, Any]] = []
    for cfg in feasible_cfgs:
        model = compiled_nominal[cfg.variant_id]
        heap_art = replay_with_artifacts(model, scheduler=HeapScheduler)
        simpy_art = replay_with_artifacts(model, scheduler=SimPyScheduler)
        checked_variants.append(cfg.variant_id)
        if heap_art["report"]["simulation_end_ns"] != simpy_art["report"]["simulation_end_ns"]:
            parity_mismatches.append(
                {
                    "variant_id": cfg.variant_id,
                    "field": "simulation_end_ns",
                    "heap": heap_art["report"]["simulation_end_ns"],
                    "simpy": simpy_art["report"]["simulation_end_ns"],
                }
            )
        hm = _extract_metrics(heap_art)
        sm = _extract_metrics(simpy_art)
        for k in ("total_ms", "prompt_ms", "decode_ms", "tpot_ms"):
            if hm[k] != sm[k]:
                parity_mismatches.append(
                    {
                        "variant_id": cfg.variant_id,
                        "field": k,
                        "heap": float(hm[k]),
                        "simpy": float(sm[k]),
                    }
                )
    simpy_parity = {
        "passed": len(parity_mismatches) == 0,
        "checked_variants": checked_variants,
        "nominal_scenario": nominal_sid,
        "mismatches": parity_mismatches,
    }

    # 7. Uncertainty sensitivity summary & envelopes (official Layer 1 API)
    sens_total = summarize_uncertainty_sensitivity(
        records_by_scenario,
        scenario_meta,
        objectives,
        baseline_id=BASELINE_ID,
        primary_objective="total_ms",
        tie_fraction=0.03,
        budget_k=2,
    )
    envelopes: dict[str, dict[str, dict[str, float]]] = {}
    for vid in feasible_ids:
        raw_objs = sens_total["variant_envelopes"][vid]["objectives"]
        envelopes[vid] = {
            metric: {
                "min": round(float(raw_objs[metric]["min"]), 3),
                "median": round(float(raw_objs[metric]["median"]), 3),
                "max": round(float(raw_objs[metric]["max"]), 3),
            }
            for metric in ("total_ms", "tpot_ms", "prompt_ms", "decode_ms")
        }

    # 8. K=2 Minimax-Regret shortlists for BOTH total_ms and tpot_ms
    sl_total = select_shortlist(
        records_by_scenario,
        objectives,
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="total_ms",
    )
    sl_tpot = select_shortlist(
        records_by_scenario,
        objectives,
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="tpot_ms",
    )
    shortlists = {
        "total_ms_k2": list(sl_total["shortlist_ids"]),
        "tpot_ms_k2": list(sl_tpot["shortlist_ids"]),
        "total_ms_worst_case_regret": round(float(sl_total["worst_case_regret"]), 6),
        "tpot_ms_worst_case_regret": round(float(sl_tpot["worst_case_regret"]), 6),
        "total_ms_consensus_choice": sl_total["consensus_choice"],
        "tpot_ms_consensus_choice": sl_tpot["consensus_choice"],
        "total_ms_unanimous_exclusions": list(sl_total["unanimous_exclusions"]),
        "tpot_ms_unanimous_exclusions": list(sl_tpot["unanimous_exclusions"]),
        "total_ms_winner_counts": sens_total["dse_summary"]["winner_counts"],
    }

    # 9. Pairwise rankings across all 48 scenarios
    pairwise_total = _compute_pairwise_rankings(records_by_scenario, feasible_ids, "total_ms")
    pairwise_tpot = _compute_pairwise_rankings(records_by_scenario, feasible_ids, "tpot_ms")

    # 10. VoI-ranked Top-1 hardware probe via plan_discriminating_probes()
    # Grounded directly in simulated DES predictions across distinct physical regimes:
    # - H_unpinned_low_skew: mmap/unpinned fallback (1 GB/s), uniform routing (0 bps), floor spec
    # - H_pinned_high_skew_nospec: pinned Gen5 (48 GB/s), high locality (9000 bps), floor spec
    # - H_pinned_mid_skew_spec_hi: pinned Gen5 (48 GB/s), mid locality (6000 bps), ceiling spec
    # - H_partial_mid_skew_spec_hi: unpinned/partial (4 GB/s), mid locality (6000 bps), ceiling spec
    regime_specs = [
        (
            "H_unpinned_low_skew",
            "bw1_skew0_floor",
            "Unpinned/mmap fallback (1 GB/s H2D), uniform routing (0 bps), low spec acceptance.",
        ),
        (
            "H_partial_mid_skew_spec_hi",
            "bw4_skew6000_ceiling",
            "Partial H2D (4 GB/s), moderate locality (6000 bps), high spec acceptance.",
        ),
        (
            "H_pinned_mid_skew_spec_hi",
            "bw48_skew6000_ceiling",
            "Pinned PCIe Gen5 (48 GB/s H2D), moderate locality (6000 bps), high spec acceptance.",
        ),
        (
            "H_pinned_high_skew_nospec",
            "bw48_skew9000_floor",
            "Pinned PCIe Gen5 (48 GB/s H2D), high locality (9000 bps), low spec acceptance.",
        ),
    ]
    hypotheses: list[HypothesisSpec] = []
    for hid, sid, desc in regime_specs:
        best_vid = min(
            feasible_ids, key=lambda vid: sim_by_var_scen[(vid, sid)]["total_ms"]
        )
        hypotheses.append(
            HypothesisSpec(
                hypothesis_id=hid,
                description=desc,
                prior_weight=1.0,
                assumptions=(sid,),
                predicted_decision=best_vid,
            )
        )

    probe_candidates = [
        ProbeCandidate(
            probe_id="probe_s144_baseline_cold",
            description="Single cold run on baseline r2_s144_c512_nospec measuring total/prompt/tpot to identify H2D pinning & locality regime.",
            cost=1.0,
            metrics=("total_ms", "tpot_ms", "prompt_ms"),
            params={"variant_id": "r2_s144_c512_nospec"},
        ),
        ProbeCandidate(
            probe_id="probe_s180_c512_cold",
            description="Single cold run on r2_s180_c512_nospec (highest VRAM slot count, 93.23% util) measuring total/prompt/tpot.",
            cost=1.1,
            metrics=("total_ms", "tpot_ms", "prompt_ms"),
            params={"variant_id": "r2_s180_c512_nospec"},
        ),
        ProbeCandidate(
            probe_id="probe_s156_spec2_cold",
            description="Single cold run on r2_s156_c512_spec2 (MTP spec=2) separating speculative acceptance & H2D amplification.",
            cost=1.15,
            metrics=("total_ms", "tpot_ms", "prompt_ms"),
            params={"variant_id": "r2_s156_c512_spec2"},
        ),
        ProbeCandidate(
            probe_id="probe_s144_spec3_cold",
            description="Single cold run on r2_s144_c512_spec3 (MTP spec=3) separating aggressive speculative acceptance & cache thrash.",
            cost=1.2,
            metrics=("total_ms", "tpot_ms", "prompt_ms"),
            params={"variant_id": "r2_s144_c512_spec3"},
        ),
        ProbeCandidate(
            probe_id="probe_s180_c128_cold",
            description="Single cold run on r2_s180_c128_nospec testing small-chunk prefill re-fetch overhead.",
            cost=1.15,
            metrics=("total_ms", "tpot_ms", "prompt_ms"),
            params={"variant_id": "r2_s180_c128_nospec"},
        ),
    ]
    probe_predictions: dict[str, dict[str, dict[str, float]]] = {}
    for hid, sid, _desc in regime_specs:
        probe_predictions[hid] = {}
        for pc in probe_candidates:
            vid = str(pc.params["variant_id"])
            m = sim_by_var_scen[(vid, sid)]
            probe_predictions[hid][pc.probe_id] = {
                "total_ms": m["total_ms"],
                "tpot_ms": m["tpot_ms"],
                "prompt_ms": m["prompt_ms"],
            }

    probe_plan = plan_discriminating_probes(
        hypotheses,
        probe_predictions,
        probe_candidates,
        decision_regret_span=max(0.5, float(sl_total["worst_case_regret"])),
    )
    top_ranked = probe_plan["ranked_probes"][0]
    top_probe_meta = next(
        p for p in probe_candidates if p.probe_id == top_ranked["probe_id"]
    )
    top_probe = {
        "probe_id": top_ranked["probe_id"],
        "variant_id": str(top_probe_meta.params["variant_id"]),
        "score": round(float(top_ranked["score"]), 4),
        "separation": round(float(top_ranked["separation"]), 4),
        "decision_flip_pairs": int(top_ranked["decision_flip_pairs"]),
        "rationale": (
            f"Highest VoI score/cost ({top_ranked['score']:.3f}) across physical regimes "
            f"(normalized separation={top_ranked['separation']:.3f}, "
            f"decision-flip pairs={top_ranked['decision_flip_pairs']}); "
            f"single cold run on {top_probe_meta.params['variant_id']} simultaneously pins "
            "effective H2D bandwidth (unpinned ~1 GB/s fallback vs pinned PCIe Gen5) "
            "and distinguishes whether MTP speculation or high-slot no-spec dominates."
        ),
    }

    # 11. Sensitivity slices (headline comparisons at key regime corners)
    slice_sids = [
        "bw1_skew0_floor",
        "bw1_skew6000_mid_geom",
        "bw4_skew3000_mid_geom",
        "bw16_skew3000_mid_geom",
        "bw48_skew0_ceiling",
        "bw48_skew6000_ceiling",
        "bw48_skew9000_floor",
        "bw48_skew9000_ceiling",
    ]
    regime_slices: dict[str, dict[str, dict[str, float]]] = {
        sid: {
            vid: {k: round(v, 3) for k, v in sim_by_var_scen[(vid, sid)].items()}
            for vid in feasible_ids
        }
        for sid in slice_sids
    }

    # Assemble canonical machine-readable predictions.json
    output: dict[str, Any] = {
        "schema": 1,
        "study_id": "v04-r2-strata-unseen",
        "prior_mode": "no_prior_physical_envelope",
        "prior_note": (
            "Deterministic physical-domain envelopes over H2D bandwidth [1, 48] B/ns, "
            "expert routing skew [0, 9000] bps, and speculative acceptance "
            "levels [floor, mid_geom, ceiling]; NOT statistical confidence intervals."
        ),
        "migration_audit": migration_summary,
        "vram_predictions": vram_predictions,
        "envelopes": envelopes,
        "shortlists": shortlists,
        "pairwise_rankings": {
            "total_ms_wins_out_of_48": pairwise_total,
            "tpot_ms_wins_out_of_48": pairwise_tpot,
        },
        "top_probe": top_probe,
        "probe_plan_ranked": [
            {
                "probe_id": p["probe_id"],
                "score": round(float(p["score"]), 4),
                "separation": round(float(p["separation"]), 4),
                "cost": float(p["cost"]),
                "decision_flip_pairs": int(p["decision_flip_pairs"]),
            }
            for p in probe_plan["ranked_probes"]
        ],
        "regime_hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "predicted_decision": h.predicted_decision,
                "scenario_id": h.assumptions[0],
                "description": h.description,
            }
            for h in hypotheses
        ],
        "regime_slices": regime_slices,
        "model_diff_summary": diff_summary,
        "simpy_parity": simpy_parity,
        "catalog_blocks_used": list(CATALOG_BLOCKS_USED),
        "sweep_stats": {
            "scenarios_count": len(scenarios),
            "feasible_variants_count": len(feasible_cfgs),
            "total_pairs": len(scenarios) * len(feasible_cfgs),
            "unique_models": len(replay_cache),
            "cache_hits": cache_hits,
            "exact_runs": exact_runs,
            "h2d_bw_grid_bpns": list(H2D_BW_GRID_BPNS),
            "skew_grid_bps": list(SKEW_GRID_BPS),
            "spec_level_grid": [{"shape": s, "level": l} for s, l in SPEC_LEVEL_GRID],
        },
    }
    json.dumps(output, sort_keys=True, allow_nan=False)
    return output


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify(out_path: Path) -> int:
    data = run_study()
    assert data["simpy_parity"]["passed"] is True, "SimPy parity failed!"
    assert len(data["vram_predictions"]) == 7, "Expected 7 VRAM predictions"
    assert len(data["envelopes"]) == 6, "Expected 6 feasible envelopes"
    assert data["vram_predictions"]["r2_s224_c512_nospec"]["feasible"] is False
    assert data["vram_predictions"]["r2_s224_c512_nospec"]["regime"] == "overflow"
    for vid, d in data["model_diff_summary"].items():
        assert len(d["high_risk_flags"]) == 0, f"High risk diff flag on {vid}: {d['high_risk_flags']}"
    if out_path.exists():
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        saved_dump = json.dumps(saved, sort_keys=True, allow_nan=False)
        fresh_dump = json.dumps(data, sort_keys=True, allow_nan=False)
        assert saved_dump == fresh_dump, "Saved predictions.json drifted from fresh run!"
    print(f"[verify OK] sha256={_sha256_file(out_path) if out_path.exists() else 'not_written'}")
    print(f"  simpy_parity={data['simpy_parity']['passed']} ({len(data['simpy_parity']['checked_variants'])} variants)")
    print(f"  shortlists: total_ms_k2={data['shortlists']['total_ms_k2']}, tpot_ms_k2={data['shortlists']['tpot_ms_k2']}")
    print(f"  top_probe: {data['top_probe']['probe_id']} ({data['top_probe']['variant_id']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InfraRig blind-trial study: v04-r2-strata-unseen")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_HERE / "out",
        help="Output directory for predictions.json (default: out/).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Re-run and verify invariants + determinism against saved predictions.json.",
    )
    args = parser.parse_args(argv)
    out_path = args.out_dir / "predictions.json"

    if args.verify:
        return _verify(out_path)

    result = run_study()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    sha = _sha256_file(out_path)
    print(f"Wrote {out_path} (sha256={sha})")
    print(f"  risk_codes: {result['migration_audit']['risk_codes']}")
    print(f"  infeasible: {result['migration_audit']['infeasible_candidates']}")
    print(f"  simpy_parity: {result['simpy_parity']['passed']} ({len(result['simpy_parity']['checked_variants'])} variants)")
    print(f"  shortlists: total_ms_k2={result['shortlists']['total_ms_k2']} (regret={result['shortlists']['total_ms_worst_case_regret']}), "
          f"tpot_ms_k2={result['shortlists']['tpot_ms_k2']} (regret={result['shortlists']['tpot_ms_worst_case_regret']})")
    print(f"  top_probe: {result['top_probe']['probe_id']} -> {result['top_probe']['variant_id']} (score={result['top_probe']['score']})")
    print(f"  sweep_stats: {result['sweep_stats']['exact_runs']} exact runs, {result['sweep_stats']['cache_hits']} cache hits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
