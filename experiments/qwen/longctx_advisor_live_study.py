"""End-to-end ultra-long context + complex concurrency advisor loop (Steps 2-5 offline + Step 6 scorer).

Mathematical Model:
    Implements the complete 6-step InfraRig advisor workflow for Qwen4-35B-A3B-NVFP4 (+ DFlash2)
    on a single RTX 5090 D (32,607 MiB, PCIe Gen5 x16, WSL2 SGLang) over an unseen
    ultra-long-context, multi-session, mixed cold/warm concurrent workload (614,400 total
    prompt tokens across 6 requests, peak unique KV working set 221,952 tokens):

    - Phase 1 (seed): ``S0_cold_128k`` (131,072 cold prompt tokens, 128 output tokens, ``t = 0``).
    - Phase 2 (staggered concurrent wave starting at ``t_S0_done``):
      * ``cold_64k``     ( 65,536 cold,          128 out, ``+  0 ms``)
      * ``warm_128k_a``  (131,072 hit +  2,048,  128 out, ``+ 50 ms``)
      * ``warm_128k_b``  (131,072 hit +  2,048,  128 out, ``+100 ms``)
      * ``cold_16k``     ( 16,384 cold,          128 out, ``+150 ms``)
      * ``warm_128k_c``  (131,072 hit +  4,096,  128 out, ``+200 ms``)

    Steps executed offline (zero post-hoc fitting to any new live run):
      1. **Step 2 (VRAM & Quantization Tier Evaluation):**
         Uses ``ModelArch.from_hf_config()`` + ``QuantPolicy`` + ``DraftMemorySpec`` +
         ``estimate_memory_budget()`` across BF16, FP8, and NVFP4 tiers at
         ``kv_total_tokens in {131072, 262144, 524288}``. Reports both standard
         ``recurrent_state_multiplier = 1`` and ``v04``-informed ``multiplier = 3``
         (accounting for ``intermediate_ssm_state_cache`` = 2x SSM state).
      2. **Step 3 (First-Principles vs 100% Roofline Ceiling):**
         Derives uncalibrated operator latencies via ``derive_layer_params(..., EfficiencySpec())``
         and theoretical ceiling via ``EfficiencySpec.roofline()`` (``ideal_launch=True``),
         reporting exact ``roofline_gap()`` decomposition over the identical workload.
      3. **Step 4 (Calibrated Single-GPU Extrapolation Baseline):**
         Reuses ONLY existing ``experiments/qwen/`` constants (zero refit):
         - 10-op ``forward/*`` + 4-op ``draft/*`` from ``data/v3_burst.json``
         - ``command_ring_buffer@1`` host backpressure from ``host_backpressure.py``
         - ``H_mid_accept`` weights ``[25, 25, 25, 25, 0, 0, 0, 0]`` (``E[acc] = 2.50``)
           from ``v03b_multi_opt_study.py`` (matching ``v04`` coding-agent regime)
         - Compressed-QSA ``page_size = arch.effective_kv_page_size(16) = 64``,
           ``topk_select_budget = 2048``, ``kv_bpt = 6080 B/tok``, ``ssm = 30 MiB``
           from ``v041_longctx_eviction_study.py``
         - ``radix_prefix_cache@1`` with ``write_policy="write_through"``,
           ``write_through_min_hits = 0``, ``aux_state_capacity = 0`` (source-verified
           in ``V041_LONGCTX_EVICTION_RESULTS.md`` Section 4.1-4.2)
         - Linearly interpolated M2a WDDM spill ceiling ``alpha = 90/100``
           (``V_cap = 29,346.30 MiB``) across ``mt in {131072, 262144, 524288}``.
         Baseline launch config: ``ar_mt262k_c2048_cap1`` (conservative autoregressive,
         ``chunk=2048``, ``cap=1``, ``mt=262144``).
      4. **Step 5 (WhatIfSandbox Counterfactual Optimization Exploration):**
         Sweeps ``spec_mode in {ar, dflash2}``, ``chunked_prefill_size in {2048, 4096, 8192}``,
         ``admission_cap in {1, 2, 4}``, and ``max_total_tokens in {131072, 262144, 524288}``
         (13 candidate configs) to identify throughput/makespan winner, lowest-TPOT config,
         and concrete traps (WDDM spill cliff at ``mt=524k``, L1 KV eviction cliff at ``mt=131k``).
         Freezes predictions to ``experiments/qwen/data/longctx_advisor_frozen.json``
         BEFORE running Step 6 live on ``campus-target``.

Reference(s):
    - ``infrarig/library/arch.py`` (``ModelArch.from_hf_config``, ``derive_layer_params``,
      ``estimate_memory_budget``, ``DraftMemorySpec``, ``EfficiencySpec``).
    - ``infrarig/analysis/roofline.py`` (``roofline_gap``).
    - ``infrarig/library/whatif.py`` (``WhatIfSandbox``).
    - ``experiments/qwen/host_backpressure.py``, ``prefill_8192_diagnosis.py``,
      ``service_mixed_cold_study.py``, ``v03b_multi_opt_study.py``,
      ``v04_longctx_agent_study.py``, ``v041_longctx_eviction_study.py``.

Applicability:
    Offline prediction freeze and post-reveal comparison for Qwen4-35B-A3B-NVFP4 (+ DFlash2)
    ultra-long-context + concurrent serving on RTX 5090 D WSL2 SGLang.

Simplifications & Omissions:
    - Uses ``write_through_async=True`` without charging background D2H contention inside
      ``radix_prefix_cache@1``; live Turn-2 hits also incur HiCache D2H backup overlap and
      ``~95 ns/tok`` HTTP JSON ``input_ids`` parsing overhead (reported explicitly in residual audit).
    - Uses ``alpha = 90/100`` sharp WDDM spill threshold interpolated linearly from M2a's
      measured ``mt = 131072`` and ``mt = 524288`` offsets.
    - First-principles Roofline model uses ideal analytical operator formulas without
      per-kernel SM120 NVFP4 QSA tuning or host ring serialization.
"""

from __future__ import annotations

import argparse
import copy
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from infrarig import Model
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.roofline import roofline_gap
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import components
from infrarig.library.arch import (
    DraftMemorySpec,
    EfficiencySpec,
    ModelArch,
    derive_layer_params,
    estimate_memory_budget,
)
from infrarig.library.hardware import GPU
from infrarig.library.quant import BF16, FP8, NVFP4, QuantPolicy, QuantRule
from infrarig.library.runner import replay_with_artifacts
from infrarig.library.whatif import WhatIfSandbox

from . import host_backpressure as hb
from . import prefill_8192_diagnosis as m2a
from . import service_mixed_cold_study as smc
from . import v03b_multi_opt_study as v03b
from . import v041_longctx_eviction_study as v041

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FROZEN_OUT = DATA_DIR / "longctx_advisor_frozen.json"

STUDY_ID = "longctx-advisor-live"
BASE_PAGE_SIZE = 16
PAGE_SIZE = 64  # arch.effective_kv_page_size(16) == 16 * 4
L2_POOL_TOKENS = 1_181_120
L2_POOL_PAGES = L2_POOL_TOKENS // PAGE_SIZE
MAMBA_CACHE_SLOTS = 11
TOPK_SELECT_BUDGET = 2048
OUTPUT_TOKENS = 128
SHARED_PREFIX_TOKENS = 131_072
TOTAL_KV_BPT = 6080  # 5760 FP4 main KV + 320 FP8 compressed QSA indexer
AUX_STATE_BYTES = 31_457_280  # 30 MiB BF16 Gated DeltaNet state
PCIE_BW_B_PER_NS = 12  # conservative central value from v041 (live PCIe Gen5 x16 is faster)
RESTORE_OVERHEAD_NS = 5_000
PRIMARY_V_CAP_ALPHA = Fraction(90, 100)
MID_SPEC_WEIGHTS = list(v03b.MID_SPEC_WEIGHTS)  # E[accept] = 2.5000
HIGH_SPEC_WEIGHTS = list(v03b.HIGH_SPEC_WEIGHTS)  # E[accept] = 5.4424
# Observed coding-agent cold/warm acceptance from v04_longctx_agent_observed.jsonl (~3.0 cold, ~3.66-4.74 warm)
V04_AGENT_EMPIRICAL_MEAN_RANGE = (2.51, 4.83)

# Exact Qwen4-35B-A3B HF text_config extracted verbatim from campus-target config.json
QWEN4_HF_CONFIG: dict[str, Any] = {
    "model_type": "qwen4_moe",
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "output_gate_type": "sigmoid",
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
    },
}

RTX5090D_GPU = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=int(m2a.VRAM_TOTAL_MIB) * 1_048_576,
    copy_bw=50,
)

HOST_CFG = hb.HostBackpressureConfig(
    segments_per_prefill=1,
    queue_depth=4,
    sync_blocking=True,
)

# Exact 6-request ultra-long context + complex concurrency workload (614,400 total prompt tokens)
PHASE1_REQ: dict[str, Any] = {
    "request_id": "S0_cold_128k",
    "prompt_tokens": 131_072,
    "output_tokens": OUTPUT_TOKENS,
    "prefix_key": "repo128k#2048",
    "role": "seed",
    "wave_offset_ms": 0,
}

PHASE2_WAVE: tuple[dict[str, Any], ...] = (
    {
        "request_id": "cold_64k",
        "prompt_tokens": 65_536,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "cold64k#1024",
        "role": "cold_long",
        "wave_offset_ms": 0,
    },
    {
        "request_id": "warm_128k_a",
        "prompt_tokens": 133_120,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "repo128k#2048/a#32",
        "role": "warm_turn2",
        "wave_offset_ms": 50,
    },
    {
        "request_id": "warm_128k_b",
        "prompt_tokens": 133_120,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "repo128k#2048/b#32",
        "role": "warm_turn2",
        "wave_offset_ms": 100,
    },
    {
        "request_id": "cold_16k",
        "prompt_tokens": 16_384,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "cold16k#256",
        "role": "cold_med",
        "wave_offset_ms": 150,
    },
    {
        "request_id": "warm_128k_c",
        "prompt_tokens": 135_168,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "repo128k#2048/c#64",
        "role": "warm_turn2_4k",
        "wave_offset_ms": 200,
    },
)

BASELINE_CFG: dict[str, Any] = {
    "spec_mode": "ar",
    "chunked_prefill_size": 2048,
    "admission_cap": 1,
    "max_total_tokens": 262_144,
}

# Candidate counterfactuals explored by WhatIfSandbox
TRIALS: tuple[tuple[str, dict[str, Any], str], ...] = (
    ("ar_c4096_cap1", {"chunked_prefill_size": 4096}, "Doubling chunk 2048->4096 cuts prefill step overhead"),
    ("ar_c8192_cap1", {"chunked_prefill_size": 8192}, "Chunk 8192 further reduces prefill steps under mt=262K"),
    ("ar_c2048_cap2", {"admission_cap": 2}, "Raising cap 1->2 enables concurrent decode+prefill batching"),
    ("ar_c2048_cap4", {"admission_cap": 4}, "Raising cap 1->4 maximizes AR batch concurrency"),
    ("ar_c4096_cap2", {"chunked_prefill_size": 4096, "admission_cap": 2}, "Balanced AR chunk=4096 cap=2"),
    ("ar_c8192_cap4", {"chunked_prefill_size": 8192, "admission_cap": 4}, "Aggressive AR chunk=8192 cap=4"),
    ("dflash_c2048_cap1", {"spec_mode": "dflash2"}, "Add DFlash2 speculative decoding at cap=1 (isolation)"),
    ("dflash_c4096_cap1", {"spec_mode": "dflash2", "chunked_prefill_size": 4096}, "DFlash2 isolation with chunk=4096"),
    ("dflash_c2048_cap2", {"spec_mode": "dflash2", "admission_cap": 2}, "DFlash2 balanced chunk=2048 cap=2"),
    ("dflash_c4096_cap2", {"spec_mode": "dflash2", "chunked_prefill_size": 4096, "admission_cap": 2}, "DFlash2 balanced chunk=4096 cap=2"),
    ("dflash_c8192_cap2", {"spec_mode": "dflash2", "chunked_prefill_size": 8192, "admission_cap": 2}, "DFlash2 large-chunk mt=262K cap=2"),
    ("dflash_c4096_cap4", {"spec_mode": "dflash2", "chunked_prefill_size": 4096, "admission_cap": 4}, "DFlash2 high-concurrency chunk=4096 cap=4"),
    ("dflash_c8192_cap4", {"spec_mode": "dflash2", "chunked_prefill_size": 8192, "admission_cap": 4}, "DFlash2 high-concurrency chunk=8192 cap=4"),
    ("trap_dflash_mt524k_c8192_cap2", {"spec_mode": "dflash2", "chunked_prefill_size": 8192, "admission_cap": 2, "max_total_tokens": 524_288}, "Trap: mt=524K + chunk=8192 + DFlash2 crosses WDDM V_cap spill cliff"),
)

CAPACITY_CLIFF_TRAPS: tuple[tuple[str, int, str], ...] = (
    ("trap_dflash_mt131k_c4096_cap2", 131_072, "S0_cold_128k (131,200 tok incl. 128 out) exceeds mt=131,072 KV pool"),
    ("trap_dflash_mt192k_c4096_cap2", 196_608, "Concurrent S0+cold_64k+warm_128k working set exceeds mt=196,608 KV pool"),
)


def _ns_to_ms(val: int | Fraction) -> float:
    return float(Fraction(val) / Fraction(1_000_000))


def _qwen4_quant_nvfp4_fp4kv() -> QuantPolicy:
    return QuantPolicy(
        weight=BF16,
        activation=BF16,
        kv_cache=NVFP4,
        recurrent_state=BF16,
        overrides={
            "moe_ffn": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
            "attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8"),
        },
    )


def compute_step2_vram_tiers() -> dict[str, Any]:
    """Step 2: Evaluate deployable models & quantization tiers via estimate_memory_budget()."""
    arch = ModelArch.from_hf_config(QWEN4_HF_CONFIG)
    eff_page = arch.effective_kv_page_size(BASE_PAGE_SIZE)
    draft_arch = ModelArch(
        hidden_size=2048,
        num_layers=5,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=248_320,
        intermediate_size=6144,
    )
    draft_spec = DraftMemorySpec(
        arch=draft_arch,
        quant=QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16),
        weight_bytes=v03b.DFLASH2_SAFETENSORS_BYTES,
        kv_total_tokens=6592,
        workspace_and_graph_bytes=0,
    )

    tiers: list[tuple[str, QuantPolicy, DraftMemorySpec | None]] = [
        ("BF16_all_no_draft", QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16, recurrent_state=BF16), None),
        (
            "FP8_MoE_FP8_KV_no_draft",
            QuantPolicy(
                weight=BF16,
                activation=BF16,
                kv_cache=FP8,
                recurrent_state=BF16,
                overrides={
                    "moe_ffn": QuantRule(weight=FP8, activation=FP8, compute_key="fp8"),
                    "attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8"),
                },
            ),
            None,
        ),
        (
            "NVFP4_MoE_FP8_KV_no_draft",
            QuantPolicy(
                weight=BF16,
                activation=BF16,
                kv_cache=FP8,
                recurrent_state=BF16,
                overrides={
                    "moe_ffn": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
                    "attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8"),
                },
            ),
            None,
        ),
        ("NVFP4_MoE_FP4_KV_no_draft", _qwen4_quant_nvfp4_fp4kv(), None),
        ("NVFP4_MoE_FP4_KV_DFlash2", _qwen4_quant_nvfp4_fp4kv(), draft_spec),
    ]

    # Measured unmodeled static runtime overhead gap from v04 (29,645 live idle vs 25,098 modeled = +4,547 MiB;
    # ~776 MiB is intermediate_ssm_state_cache + conv_state = recurrent_state_multiplier=3).
    rows: list[dict[str, Any]] = []
    for name, qp, dm in tiers:
        summ = derive_layer_params(arch, RTX5090D_GPU, qp)["summary"]
        for mt in (131_072, 262_144, 524_288):
            mb1 = estimate_memory_budget(
                summ,
                RTX5090D_GPU,
                kv_total_tokens=mt,
                recurrent_state_slots=MAMBA_CACHE_SLOTS,
                recurrent_state_multiplier=1,
                usable_memory_fraction_bps=9200,
                draft_memory=dm,
            )
            mb3 = estimate_memory_budget(
                summ,
                RTX5090D_GPU,
                kv_total_tokens=mt,
                recurrent_state_slots=MAMBA_CACHE_SLOTS,
                recurrent_state_multiplier=3,
                usable_memory_fraction_bps=9200,
                draft_memory=dm,
            )
            verdict = "OOM" if mb1.exceeds_capacity else ("TIGHT_WDDM_RISK" if mt == 524_288 and dm is not None else "DEPLOYABLE")
            rows.append(
                {
                    "tier": name,
                    "kv_total_tokens": mt,
                    "weights_mib": round(mb1.model_weight_bytes / 1_048_576, 1),
                    "kv_pool_mib": round(mb1.kv_pool_bytes / 1_048_576, 1),
                    "indexer_kv_mib": round(mb1.indexer_kv_bytes / 1_048_576, 1),
                    "ssm_pool_m1_mib": round(mb1.recurrent_pool_bytes / 1_048_576, 1),
                    "ssm_pool_m3_mib": round(mb3.recurrent_pool_bytes / 1_048_576, 1),
                    "draft_mib": round(mb1.draft_memory_bytes / 1_048_576, 1),
                    "total_m1_mib": round(mb1.total_required_bytes / 1_048_576, 1),
                    "total_m3_mib": round(mb3.total_required_bytes / 1_048_576, 1),
                    "usable_92pct_mib": round(mb1.usable_capacity_bytes / 1_048_576, 1),
                    "headroom_m1_mib": round(mb1.headroom_bytes / 1_048_576, 1),
                    "headroom_m3_mib": round(mb3.headroom_bytes / 1_048_576, 1),
                    "exceeds_92pct": bool(mb1.exceeds_capacity),
                    "verdict": verdict,
                }
            )
    return {
        "device": "NVIDIA GeForce RTX 5090 D (32,607 MiB)",
        "usable_92pct_mib": round(32_607.0 * 0.92, 1),
        "derived_effective_page_size": eff_page,
        "kv_bpt_fp4_main": 5760,
        "idx_bpt_fp8_compressed": 320,
        "note": (
            "estimate_memory_budget() excludes embeddings, CUDA graphs, and PyTorch allocator fragmentation; "
            "v04 measured 29,645 MiB live idle at mt=524K+DFlash2 vs 25,098 MiB (m=1) / 25,758 MiB (m=3)."
        ),
        "rows": rows,
    }


def compute_spill_params_ext(
    chunk: int,
    max_total_tokens: int,
    spec_mode: str,
    alpha: Fraction = PRIMARY_V_CAP_ALPHA,
) -> dict[str, Any]:
    """Extend v03b M2a WDDM spill helper cleanly to mt=262,144 via exact rational interpolation."""
    if max_total_tokens in (131_072, 524_288):
        return v03b.compute_spill_params(chunk, max_total_tokens, spec_mode, alpha)
    if not (131_072 < max_total_tokens < 524_288):
        raise ValueError(f"unsupported max_total_tokens: {max_total_tokens}")
    ws_mib, res_524k_mib = smc.allocator_estimate_mt524288(chunk)
    # Exact linear interpolation between M2a measured anchors:
    # mt=131,072 -> -2,334 MiB; mt=524,288 -> 0 MiB
    mt_offset = v03b.MT_RESERVED_OFFSET_MIB * Fraction(524_288 - max_total_tokens, 524_288 - 131_072)
    res_mib = res_524k_mib - mt_offset
    if spec_mode == "dflash2":
        draft_offset_mib = Fraction(0)
    elif spec_mode == "ar":
        res_mib = res_mib - v03b.DRAFT_WEIGHT_OFFSET_MIB
        draft_offset_mib = v03b.DRAFT_WEIGHT_OFFSET_MIB
    else:
        raise ValueError(f"unsupported spec_mode: {spec_mode!r}")
    v_cap_mib = alpha * v03b.VRAM_TOTAL_MIB
    if ws_mib <= 0 or res_mib <= v_cap_mib:
        f_spill = Fraction(0)
    else:
        f_spill = min(Fraction(1), (res_mib - v_cap_mib) / ws_mib)
    bpt = int(round(f_spill * Fraction(m2a.B_MOE_W2_OUT_PER_TOK)))
    return {
        "working_set_delta_mib": ws_mib,
        "peak_reserved_mib": res_mib,
        "draft_offset_mib": draft_offset_mib,
        "v_cap_mib": v_cap_mib,
        "v_cap_alpha": alpha,
        "f_spill": f_spill,
        "bytes_per_token": bpt,
        "source_mode": "linear_interp_m2a_mt131k_mt524k",
    }


def _make_inputs(t_s0_done_ns: int | None) -> list[dict[str, Any]]:
    def _item(r: dict[str, Any], at_ns: int) -> dict[str, Any]:
        return {
            "at_ns": int(at_ns),
            "to": "client.arrive",
            "payload": [
                r["request_id"],
                int(r["prompt_tokens"]),
                int(r["output_tokens"]),
                str(r["prefix_key"]),
                TOTAL_KV_BPT,
                0,
            ],
        }

    items = [_item(PHASE1_REQ, 0)]
    if t_s0_done_ns is not None:
        for r in PHASE2_WAVE:
            items.append(_item(r, t_s0_done_ns + int(r["wave_offset_ms"]) * 1_000_000))
    return items


def _build_calibrated_doc(
    cfg: dict[str, Any],
    *,
    inputs: list[dict[str, Any]],
    spec_accept_weights: list[int] | None = None,
    wddm_spill_enabled: bool = True,
    pcie_bw_b_per_ns: int = PCIE_BW_B_PER_NS,
    tag: str = "calib",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build pure-catalog Schema v1 DES document reusing existing Qwen4 calibrated constants."""
    spec_mode = str(cfg["spec_mode"])
    chunk = int(cfg["chunked_prefill_size"])
    cap = int(cfg["admission_cap"])
    mt = int(cfg["max_total_tokens"])
    weights = MID_SPEC_WEIGHTS if spec_accept_weights is None else list(spec_accept_weights)

    spill = compute_spill_params_ext(chunk, mt, spec_mode, PRIMARY_V_CAP_ALPHA)
    f_spill = spill["f_spill"] if wddm_spill_enabled else Fraction(0)
    bpt = int(spill["bytes_per_token"]) if wddm_spill_enabled else 0

    doc = copy.deepcopy(hb.BASE.document)
    doc["inputs"] = copy.deepcopy(inputs)

    l1_pages = mt // PAGE_SIZE
    doc["resources"]["kv_pool"]["capacity"] = l1_pages
    doc["resources"]["mamba_pool"]["capacity"] = MAMBA_CACHE_SLOTS
    doc["resources"]["host_kv"] = {"kind": "pool", "capacity": L2_POOL_PAGES, "unit": "page"}
    doc["resources"]["pcie_h2d"] = {"kind": "flow", "capacity": int(pcie_bw_b_per_ns), "unit": "B/ns"}
    doc["resources"]["pcie_d2h"] = {"kind": "flow", "capacity": int(pcie_bw_b_per_ns), "unit": "B/ns"}
    doc["resources"]["cmd_ring"] = {"kind": "pool", "capacity": HOST_CFG.queue_depth, "unit": "slot"}
    doc["resources"]["wddm_spill_pcie"] = {"kind": "flow", "capacity": int(m2a.PCIE_BW_B_PER_NS), "unit": "B/ns"}

    # Swap scheduler for AR vs DFlash2
    if spec_mode == "dflash2":
        doc["components"]["sched"]["type"] = "spec_serving_batcher@1"
        doc["components"]["sched"]["params"].update(
            max_num_batched_tokens=chunk,
            max_num_seqs=cap,
            page_size=PAGE_SIZE,
            chunked_prefill=True,
            allow_mixed_batch=False,
            policy="prefill_first",
            spec_draft_tokens=7,
            spec_draft_steps=1,
            spec_accept_weights=weights,
            cache_prefix_write="on_complete",
        )
        doc["components"]["draft/launch"]["params"]["graph_max_seqs"] = max(2, cap)
    elif spec_mode == "ar":
        sp = doc["components"]["sched"]["params"]
        for k in ("spec_draft_tokens", "spec_draft_steps", "spec_accept_weights", "seed"):
            sp.pop(k, None)
        doc["components"]["sched"]["type"] = "cached_serving_batcher@1"
        sp.update(
            max_num_batched_tokens=chunk,
            max_num_seqs=cap,
            page_size=PAGE_SIZE,
            chunked_prefill=True,
            allow_mixed_batch=False,
            policy="prefill_first",
            cache_prefix_write="on_complete",
        )
        for cname in [c for c in list(doc["components"]) if c.startswith("draft/")]:
            doc["components"].pop(cname)
            doc["costs"].pop(cname, None)
            doc["metadata"]["analysis"]["scopes"].pop(cname, None)
        doc["links"] = [
            lnk
            for lnk in doc["links"]
            if not lnk[0].startswith("draft/")
            and not lnk[1].startswith("draft/")
            and lnk[0] != "sched.draft_dispatch"
            and lnk[1] != "sched.draft_done"
        ]
        if "hierarchy" in doc["metadata"]:
            doc["metadata"]["hierarchy"].pop("draft", None)
    else:
        raise ValueError(f"unsupported spec_mode: {spec_mode!r}")

    # QSA indexer Top-K budget (v0.4.1 gqa_attention_op@1)
    doc["components"]["forward/attn_indexer"]["params"]["topk_select_budget"] = TOPK_SELECT_BUDGET

    # Source-verified v0.4.1 HiCache: UnifiedRadixCache write_through -> write_through_min_hits=0, host Mamba backup
    doc["components"]["hicache"] = {
        "type": "radix_prefix_cache@1",
        "scope": "hicache",
        "bind": {
            "l1_pool": "kv_pool",
            "l2_pool": "host_kv",
            "restore_link": "pcie_h2d",
            "evict_link": "pcie_d2h",
        },
        "params": {
            "write_policy": "write_through",
            "write_through_min_hits": 0,
            "write_through_async": True,
            "restore_overhead_ns": RESTORE_OVERHEAD_NS,
            "evict_overhead_ns": 0,
            "aux_state_bytes_per_entry": AUX_STATE_BYTES,
            "aux_state_capacity": 0,
        },
    }
    doc["costs"]["hicache"] = ["cache"]
    doc["metadata"]["analysis"]["scopes"]["hicache"] = "gpu0"

    # Replace monolithic forward/launch (15 ms) with canonical command_ring_buffer@1 + wddm_spill
    doc["components"].pop("forward/launch")
    doc["costs"].pop("forward/launch", None)
    doc["metadata"]["analysis"]["scopes"].pop("forward/launch", None)
    doc["links"] = [
        lnk
        for lnk in doc["links"]
        if lnk[0].split(".")[0] != "forward/launch"
        and lnk[1].split(".")[0] != "forward/launch"
        and lnk[0] != "sched.dispatch"
        and lnk[1] != "sched.step_done"
        and not (lnk[0] == "forward/lm_head.next" and lnk[1] == "forward/finish.work")
    ]
    doc["components"]["forward"] = {
        "type": "command_ring_buffer@1",
        "scope": "forward",
        "bind": {"cmd_ring": "cmd_ring"},
        "params": {
            "segments_per_prefill": HOST_CFG.segments_per_prefill,
            "segments_per_decode": 1,
            "sync_blocking": HOST_CFG.sync_blocking,
            "sched_fixed_ns": HOST_CFG.sched_fixed_ns,
            "sched_per_seq_ns": HOST_CFG.sched_per_seq_ns,
            "prep_fixed_ns": HOST_CFG.prep_fixed_ns,
            "prep_per_seq_ns": HOST_CFG.prep_per_seq_ns,
            "post_fixed_ns": HOST_CFG.post_fixed_ns,
            "post_per_seq_ns": HOST_CFG.post_per_seq_ns,
            "kernels_per_step": HOST_CFG.kernels_per_step,
            "eager_per_kernel_ns": HOST_CFG.eager_per_kernel_ns,
            "graph_replay_ns": HOST_CFG.graph_replay_ns,
            "graph_max_tokens": 0,
            "graph_max_seqs": max(2, cap),
            "graph_prefill": HOST_CFG.graph_prefill,
            "stage": "cmd_ring",
        },
    }
    doc["costs"]["forward"] = ["submit"]
    doc["components"]["forward/wddm_spill"] = {
        "type": "batch_transfer_op@1",
        "scope": "forward/wddm_spill",
        "bind": {"link": "wddm_spill_pcie"},
        "params": {
            "fixed_bytes": 0,
            "bytes_per_token": bpt,
            "bytes_per_seq": 0,
            "token_mode": "prefill_only",
            "alpha_ns": 0,
            "streams": 1,
            "stage": "wddm_spill",
        },
    }
    doc["costs"]["forward/wddm_spill"] = ["transfer"]
    doc["links"].extend(
        [
            ["sched.dispatch", "forward.work"],
            ["forward.issue", "forward/ple_h2d.work"],
            ["forward/lm_head.next", "forward/wddm_spill.work"],
            ["forward/wddm_spill.next", "forward/finish.work"],
            ["forward/finish.done", "forward.segment_done"],
            ["forward.done", "sched.step_done"],
        ]
    )
    doc["metadata"]["analysis"]["scopes"]["forward"] = "host"
    doc["metadata"]["analysis"]["scopes"]["forward/wddm_spill"] = "pcie_spill"
    if "hierarchy" in doc["metadata"] and "forward" in doc["metadata"]["hierarchy"]:
        fwd_h = doc["metadata"]["hierarchy"]["forward"]
        fwd_h["components"] = [c for c in fwd_h["components"] if c != "forward/launch"]
        fwd_h["components"].append("forward/wddm_spill")
        fwd_h["exposed"] = {"work": "forward.work", "done": "forward.done"}

    doc["metadata"]["scenario"] = f"{STUDY_ID}:{tag}"
    spill_info = {
        "peak_reserved_mib": round(float(spill["peak_reserved_mib"]), 2),
        "working_set_delta_mib": round(float(spill["working_set_delta_mib"]), 2),
        "v_cap_mib": round(float(spill["v_cap_mib"]), 2),
        "f_spill": round(float(f_spill), 4),
        "bytes_per_token": bpt,
        "source_mode": spill["source_mode"],
    }
    return doc, spill_info


def _build_full_model(
    cfg: dict[str, Any],
    *,
    efficiency_override: EfficiencySpec | None = None,
    ideal_launch: bool = False,
    spec_accept_weights: list[int] | None = None,
    wddm_spill_enabled: bool = True,
    tag: str = "calib",
) -> tuple[Model, dict[str, Any]]:
    """Run exact 2-phase model: first resolve t_S0_done, then attach Wave 2 at t_S0_done + offsets."""
    reg = components()

    def _apply_eff(doc: dict[str, Any]) -> dict[str, Any]:
        if efficiency_override is None:
            return doc
        arch = ModelArch.from_hf_config(QWEN4_HF_CONFIG)
        qp = _qwen4_quant_nvfp4_fp4kv()
        derived = derive_layer_params(
            arch,
            RTX5090D_GPU,
            qp,
            efficiency=efficiency_override,
            ideal_launch=ideal_launch,
            graph_max_seqs=0 if ideal_launch else 2,
        )
        # Map derived operator params onto v3_burst's 10-op forward/* actors
        mapping = {
            "forward/moe": "moe_ffn",
            "forward/shared_ffn": "shared_ffn",
            "forward/linear": "linear_attn",
            "forward/linear_proj": "linear_proj",
            "forward/full_proj": "full_proj",
            "forward/attn_indexer": "attn_indexer",
            "forward/gqa": "gqa_attention",
            "forward/elementwise": "elementwise",
            "forward/lm_head": "lm_head",
        }
        for actor, key in mapping.items():
            if key in derived and actor in doc["components"]:
                params = dict(derived[key])
                params.setdefault("streams", doc["components"][actor]["params"].get("streams", 1))
                if actor == "forward/attn_indexer":
                    params["topk_select_budget"] = TOPK_SELECT_BUDGET
                doc["components"][actor]["params"] = params
        if "forward/ple_h2d" in doc["components"]:
            doc["components"]["forward/ple_h2d"]["params"]["bytes_per_token"] = 0
            doc["components"]["forward/ple_h2d"]["params"]["fixed_bytes"] = 0
            doc["components"]["forward/ple_h2d"]["params"]["alpha_ns"] = 0
        if ideal_launch:
            fp = doc["components"]["forward"]["params"]
            for k in (
                "sched_fixed_ns", "sched_per_seq_ns",
                "prep_fixed_ns", "prep_per_seq_ns",
                "post_fixed_ns", "post_per_seq_ns",
                "eager_per_kernel_ns", "graph_replay_ns",
            ):
                fp[k] = 0
            fp["sync_blocking"] = False
        return doc

    # Pass 1: exact S0 completion time
    d1, _ = _build_calibrated_doc(
        cfg,
        inputs=_make_inputs(None),
        spec_accept_weights=spec_accept_weights,
        wddm_spill_enabled=wddm_spill_enabled,
        tag=f"{tag}:p1",
    )
    d1 = _apply_eff(d1)
    r1 = Model(d1).build(reg, scheduler=HeapScheduler).run()
    if r1.reason != "Completed":
        raise RuntimeError(f"phase1 failed for {tag}: {r1.reason}")
    st = d1["components"]["sched"]["type"]
    sr1 = reg[st].finish(r1.states["sched"], d1["components"]["sched"]["params"])
    t_s0_done_ns = int(-(-sr1["requests"]["S0_cold_128k"]["completed_ns"] // 1))  # exact ceil

    # Pass 2: full 6-request workload with Wave 2 anchored at t_s0_done_ns
    d2, spill_info = _build_calibrated_doc(
        cfg,
        inputs=_make_inputs(t_s0_done_ns),
        spec_accept_weights=spec_accept_weights,
        wddm_spill_enabled=wddm_spill_enabled,
        tag=tag,
    )
    d2 = _apply_eff(d2)
    d2["metadata"]["phase2_start_ns"] = t_s0_done_ns
    d2["metadata"]["spill_info"] = spill_info
    return Model(d2), spill_info


def _extract_workload_metrics(artifacts: dict[str, Any], cfg: dict[str, Any], model_doc: dict[str, Any]) -> dict[str, Any]:
    rep = artifacts["report"]
    sched_rep = rep["actor_reports"]["sched"]
    hc_rep = rep["actor_reports"]["hicache"]
    reqs = sched_rep["requests"]
    t_wave_start = Fraction(model_doc["metadata"]["phase2_start_ns"])

    req_rows: dict[str, dict[str, Any]] = {}
    ttfts_cold: list[float] = []
    ttfts_warm: list[float] = []
    tpots: list[float] = []
    for rid, r in reqs.items():
        arr = Fraction(r["arrival_ns"])
        ft = Fraction(r["first_token_ns"])
        done = Fraction(r["completed_ns"])
        gen = int(r["generated_tokens"])
        ttft_ms = _ns_to_ms(ft - arr)
        decode_ms = _ns_to_ms(done - ft)
        tpot_ms = decode_ms / max(1, gen - 1)
        total_ms = _ns_to_ms(done - arr)
        cached = int(r["cached_prefix_tokens"])
        req_rows[rid] = {
            "prompt_tokens": int(r["prompt_tokens"]),
            "cached_tokens": cached,
            "new_prefill": int(r["prompt_tokens"]) - cached,
            "output_tokens": gen,
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "tpot_ms": round(tpot_ms, 4),
            "total_ms": round(total_ms, 3),
        }
        tpots.append(tpot_ms)
        if rid.startswith("warm_"):
            ttfts_warm.append(ttft_ms)
        elif rid.startswith("cold_") or rid == "S0_cold_128k":
            ttfts_cold.append(ttft_ms)

    full_makespan_ms = _ns_to_ms(max(Fraction(r["completed_ns"]) for r in reqs.values()))
    wave_makespan_ms = _ns_to_ms(
        max(Fraction(r["completed_ns"]) for rid, r in reqs.items() if rid != "S0_cold_128k") - t_wave_start
    )
    s0_total_ms = req_rows["S0_cold_128k"]["total_ms"]
    mean_tpot_ms = sum(tpots) / len(tpots)
    mean_cold_ttft_ms = sum(ttfts_cold) / len(ttfts_cold)
    mean_warm_ttft_ms = sum(ttfts_warm) / len(ttfts_warm) if ttfts_warm else 0.0
    max_req_tpot_ms = max(tpots)
    agg_out_tok_s = (6 * OUTPUT_TOKENS) / (full_makespan_ms / 1000.0)
    agg_prompt_tok_s = 614_400.0 / (full_makespan_ms / 1000.0)
    # SLO: cold TTFT <= 0.15 ms/tok * prompt (e.g. 128K<=19.6s, 64K<=9.8s, 16K<=2.5s),
    # warm TTFT <= 2500 ms (accounts for concurrent queueing), TPOT <= 20 ms
    slo_pass = 0
    for rid, row in req_rows.items():
        if rid.startswith("warm_"):
            ok = row["ttft_ms"] <= 2500.0 and row["tpot_ms"] <= 20.0
        else:
            ok = row["ttft_ms"] <= 0.15 * row["prompt_tokens"] and row["tpot_ms"] <= 20.0
        if ok:
            slo_pass += 1
    goodput_rps = slo_pass / (full_makespan_ms / 1000.0)
    return {
        "full_makespan_ms": round(full_makespan_ms, 3),
        "wave_makespan_ms": round(wave_makespan_ms, 3),
        "s0_total_ms": round(s0_total_ms, 3),
        "mean_tpot_ms": round(mean_tpot_ms, 4),
        "max_req_tpot_ms": round(max_req_tpot_ms, 4),
        "mean_cold_ttft_ms": round(mean_cold_ttft_ms, 3),
        "mean_warm_ttft_ms": round(mean_warm_ttft_ms, 3),
        "agg_output_tok_s": round(agg_out_tok_s, 2),
        "agg_prompt_tok_s": round(agg_prompt_tok_s, 1),
        "goodput_rps": round(goodput_rps, 4),
        "slo_pass_count": slo_pass,
        "l1_hits": int(hc_rep.get("l1_hits", 0)),
        "l2_hits": int(hc_rep.get("l2_hits", 0)),
        "evictions": int(hc_rep.get("evictions", 0)),
        "requests": req_rows,
        "spill_info": model_doc["metadata"].get("spill_info", {}),
    }


def compute_step3_roofline() -> dict[str, Any]:
    """Step 3: First-principles uncalibrated DES vs 100% Roofline ceiling on the exact workload."""
    reg = components()
    # Uncalibrated baseline (default MFU/MBU) vs 100% Roofline ceiling (ideal launch)
    m_fp, _ = _build_full_model(
        BASELINE_CFG,
        efficiency_override=EfficiencySpec(),
        ideal_launch=False,
        wddm_spill_enabled=False,
        tag="step3_first_principles_ar",
    )
    m_rf, _ = _build_full_model(
        BASELINE_CFG,
        efficiency_override=EfficiencySpec.roofline(),
        ideal_launch=True,
        wddm_spill_enabled=False,
        tag="step3_roofline_100pct_ar",
    )
    m_rf_df, _ = _build_full_model(
        {"spec_mode": "dflash2", "chunked_prefill_size": 8192, "admission_cap": 2, "max_total_tokens": 262_144},
        efficiency_override=EfficiencySpec.roofline(),
        ideal_launch=True,
        wddm_spill_enabled=False,
        tag="step3_roofline_100pct_dflash",
    )
    a_fp = replay_with_artifacts(m_fp, scheduler=HeapScheduler)
    a_rf = replay_with_artifacts(m_rf, scheduler=HeapScheduler)
    a_rf_df = replay_with_artifacts(m_rf_df, scheduler=HeapScheduler)

    met_fp = _extract_workload_metrics(a_fp, BASELINE_CFG, m_fp.document)
    met_rf = _extract_workload_metrics(a_rf, BASELINE_CFG, m_rf.document)
    met_rf_df = _extract_workload_metrics(
        a_rf_df,
        {"spec_mode": "dflash2", "chunked_prefill_size": 8192, "admission_cap": 2, "max_total_tokens": 262_144},
        m_rf_df.document,
    )
    gap_ar = roofline_gap(a_fp["report"], a_rf["report"], device_scopes=("gpu0",), overhead_stages=("cmd_ring", "draft_launch"))
    return {
        "workload_total_prompt_tokens": 614_400,
        "workload_total_output_tokens": 6 * OUTPUT_TOKENS,
        "peak_unique_kv_tokens": 131_072 + 65_536 + 2048 + 2048 + 16_384 + 4096 + 6 * OUTPUT_TOKENS,
        "first_principles_ar_baseline": {k: v for k, v in met_fp.items() if k != "requests"},
        "roofline_100pct_ar_baseline": {k: v for k, v in met_rf.items() if k != "requests"},
        "roofline_100pct_dflash_c8192_cap2": {k: v for k, v in met_rf_df.items() if k != "requests"},
        "roofline_gap_ar": gap_ar.to_dict(),
    }


def compute_step4_and_5_sandbox() -> dict[str, Any]:
    """Steps 4 & 5: Calibrated single-GPU baseline + WhatIfSandbox counterfactual exploration."""
    # Capture per-trial full request details for Step 6 comparison
    detailed: dict[str, dict[str, Any]] = {}

    def _build_fn(cfg: dict[str, Any]) -> Model:
        m, _ = _build_full_model(
            cfg,
            efficiency_override=None,  # reuse calibrated v3_burst.json operators untouched
            spec_accept_weights=MID_SPEC_WEIGHTS,
            wddm_spill_enabled=True,
            tag=f"sandbox:{cfg['spec_mode']}_mt{cfg['max_total_tokens']//1024}k_c{cfg['chunked_prefill_size']}_cap{cfg['admission_cap']}",
        )
        return m

    def _extract_fn(artifacts: dict[str, Any], cfg: dict[str, Any]) -> dict[str, float]:
        key = f"{cfg['spec_mode']}_mt{cfg['max_total_tokens']//1024}k_c{cfg['chunked_prefill_size']}_cap{cfg['admission_cap']}"
        # Build a lightweight doc stub holding phase2_start_ns via actor span/result
        sched_rep = artifacts["report"]["actor_reports"]["sched"]
        reqs = sched_rep["requests"]
        t_wave_start = min(Fraction(r["arrival_ns"]) for rid, r in reqs.items() if rid != "S0_cold_128k")
        stub = {"metadata": {"phase2_start_ns": t_wave_start, "spill_info": compute_spill_params_ext(cfg["chunked_prefill_size"], cfg["max_total_tokens"], cfg["spec_mode"])}}
        stub["metadata"]["spill_info"] = {k: (float(v) if isinstance(v, Fraction) else v) for k, v in stub["metadata"]["spill_info"].items()}
        met = _extract_workload_metrics(artifacts, cfg, stub)
        detailed[key] = met
        return {
            "full_makespan_ms": float(met["full_makespan_ms"]),
            "wave_makespan_ms": float(met["wave_makespan_ms"]),
            "mean_tpot_ms": float(met["mean_tpot_ms"]),
            "mean_cold_ttft_ms": float(met["mean_cold_ttft_ms"]),
            "mean_warm_ttft_ms": float(met["mean_warm_ttft_ms"]),
            "goodput_rps": float(met["goodput_rps"]),
            "agg_output_tok_s": float(met["agg_output_tok_s"]),
            "max_req_tpot_ms": float(met["max_req_tpot_ms"]),
            "slo_pass_count": float(met["slo_pass_count"]),
        }

    sb = WhatIfSandbox(
        study_id=STUDY_ID,
        build_fn=_build_fn,
        base_config=BASELINE_CFG,
        extract_metrics=_extract_fn,
        objectives=(
            ObjectiveSpec("full_makespan_ms", "lower", "ms", "e2e_2phase"),
            ObjectiveSpec("mean_tpot_ms", "lower", "ms/tok", "e2e_2phase"),
            ObjectiveSpec("goodput_rps", "higher", "req/s", "e2e_2phase"),
        ),
        constraints=(ConstraintSpec("max_req_tpot_ms", "<=", 20.0, "ms/tok"),),
        verify_simpy=False,
    )
    sb.run_baseline(
        trial_id="baseline_ar_mt262k_c2048_cap1",
        label="Baseline (AR, mt=262K, chunk=2048, cap=1)",
        hypothesis="Conservative autoregressive baseline with zero WDDM spill and full L1 KV residency",
        verify_simpy=True,
    )
    for tid, changes, hyp in TRIALS:
        sb.try_changes(tid, changes=changes, label=tid, hypothesis=hyp)

    ledger = sb.ledger_dict()
    trials_out = []
    for tid, tdata in ledger["trials"].items():
        cfg = dict(BASELINE_CFG)
        cfg.update(tdata.get("cumulative_levers", {}))
        key = f"{cfg['spec_mode']}_mt{cfg['max_total_tokens']//1024}k_c{cfg['chunked_prefill_size']}_cap{cfg['admission_cap']}"
        det = detailed[key]
        trials_out.append(
            {
                "trial_id": tid,
                "config": cfg,
                "metrics": tdata["metrics"],
                "l1_hits": det["l1_hits"],
                "l2_hits": det["l2_hits"],
                "evictions": det["evictions"],
                "spill_info": det["spill_info"],
                "requests": det["requests"],
                "hypothesis": tdata.get("hypothesis", ""),
            }
        )

    # Identify winners and traps
    by_makespan = sorted(trials_out, key=lambda r: r["metrics"]["full_makespan_ms"])
    by_tpot = sorted(trials_out, key=lambda r: r["metrics"]["mean_tpot_ms"])
    winner = by_makespan[0]
    lowest_tpot = by_tpot[0]

    # Also evaluate sensitivity of winner & baseline under H_high_accept (E[acc]=5.44) as pre-registered bracket
    reg = components()
    w_high_m, _ = _build_full_model(winner["config"], spec_accept_weights=HIGH_SPEC_WEIGHTS, tag="winner_H_high")
    w_high_a = replay_with_artifacts(w_high_m, scheduler=HeapScheduler)
    w_high_met = _extract_workload_metrics(w_high_a, winner["config"], w_high_m.document)

    # Verify SimPy parity on winner as well
    sp_a = replay_with_artifacts(
        _build_full_model(winner["config"], spec_accept_weights=MID_SPEC_WEIGHTS, tag="winner_simpy")[0],
        scheduler=SimPyScheduler,
    )
    hp_a = replay_with_artifacts(
        _build_full_model(winner["config"], spec_accept_weights=MID_SPEC_WEIGHTS, tag="winner_heap")[0],
        scheduler=HeapScheduler,
    )
    simpy_winner_ok = sp_a["result"].now == hp_a["result"].now

    # Probe capacity cliff traps explicitly without crashing the sandbox ledger
    cliff_results: list[dict[str, Any]] = []
    for tid, mt_val, desc in CAPACITY_CLIFF_TRAPS:
        c_cfg = {"spec_mode": "dflash2", "chunked_prefill_size": 4096, "admission_cap": 2, "max_total_tokens": mt_val}
        try:
            cm, _ = _build_full_model(c_cfg, tag=tid)
            replay_with_artifacts(cm, scheduler=HeapScheduler)
            cliff_results.append({"trial_id": tid, "config": c_cfg, "status": "completed", "description": desc})
        except Exception as exc:
            cliff_results.append({"trial_id": tid, "config": c_cfg, "status": "failed_kv_capacity", "error": str(exc), "description": desc})

    return {
        "calibration_provenance": {
            "operators": "experiments/qwen/data/v3_burst.json (untouched 10-op forward/* + 4-op draft/*)",
            "host_backpressure": "experiments/qwen/host_backpressure.py (command_ring_buffer@1, D=4, sync_blocking=True)",
            "spec_acceptance": "experiments/qwen/v03b_multi_opt_study.py MID_SPEC_WEIGHTS (E[acc]=2.5000)",
            "qsa_page_and_topk": "experiments/qwen/v041_longctx_eviction_study.py (page_size=64, topk_select_budget=2048, kv_bpt=6080)",
            "hicache_policy": "V041_LONGCTX_EVICTION_RESULTS.md Sec 4.1-4.2 (write_through_min_hits=0, aux_state_capacity=0)",
            "wddm_spill": "experiments/qwen/prefill_8192_diagnosis.py + v03b (alpha=90/100, V_cap=29346.30 MiB)",
            "zero_post_hoc_fit_to_new_run": True,
        },
        "baseline_id": "baseline_ar_mt262k_c2048_cap1",
        "winner_makespan_id": winner["trial_id"],
        "winner_tpot_id": lowest_tpot["trial_id"],
        "winner_simpy_parity": simpy_winner_ok,
        "winner_H_high_sensitivity": {k: v for k, v in w_high_met.items() if k != "requests"},
        "capacity_cliff_traps": cliff_results,
        "trials": trials_out,
        "ledger_headroom_baseline": sb.diagnose_headroom("baseline_ar_mt262k_c2048_cap1"),
    }


def run_freeze() -> dict[str, Any]:
    step2 = compute_step2_vram_tiers()
    step3 = compute_step3_roofline()
    step45 = compute_step4_and_5_sandbox()

    payload = {
        "study_id": STUDY_ID,
        "evidence": "pure_cpu_pre_live_freeze_zero_post_hoc_fit",
        "workload": {
            "phase1": PHASE1_REQ,
            "phase2_wave": list(PHASE2_WAVE),
            "total_prompt_tokens": 614_400,
            "total_output_tokens": 6 * OUTPUT_TOKENS,
            "peak_unique_kv_tokens": 131_072 + 65_536 + 2048 + 2048 + 16_384 + 4096 + 6 * OUTPUT_TOKENS,
            "page_size": PAGE_SIZE,
        },
        "step2_vram_tiers": step2,
        "step3_roofline": step3,
        "step45_calibrated_and_sandbox": step45,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    FROZEN_OUT.write_text(text, encoding="utf-8")
    digest = sha256(text.encode("utf-8")).hexdigest()
    print(f"FROZEN saved to {FROZEN_OUT} (sha256={digest})")
    print(f"Step 2: derived_effective_page_size={step2['derived_effective_page_size']}")
    print(
        "Step 3 Roofline (AR baseline): "
        f"first_principles={step3['first_principles_ar_baseline']['full_makespan_ms']:.1f} ms | "
        f"roofline_100pct={step3['roofline_100pct_ar_baseline']['full_makespan_ms']:.1f} ms | "
        f"op_eff={step3['roofline_gap_ar']['operator_efficiency_pct']}% | "
        f"sys_eff={step3['roofline_gap_ar']['active_system_efficiency_pct']}%"
    )
    print(f"Step 3 Roofline (DFlash2 c8192 cap2): {step3['roofline_100pct_dflash_c8192_cap2']['full_makespan_ms']:.1f} ms")
    print(f"\nStep 4/5 WhatIfSandbox (winner_simpy_parity={step45['winner_simpy_parity']}):")
    print(f"{'trial_id':32s} {'full_ms':>9s} {'wave_ms':>9s} {'cold_ttft':>10s} {'warm_ttft':>10s} {'tpot':>7s} {'goodput':>8s} {'L1/L2/Ev':>10s} {'f_sp':>6s}")
    for t in sorted(step45["trials"], key=lambda x: x["metrics"]["full_makespan_ms"]):
        m = t["metrics"]
        print(
            f"{t['trial_id']:32s} {m['full_makespan_ms']:9.1f} {m['wave_makespan_ms']:9.1f} "
            f"{m['mean_cold_ttft_ms']:10.1f} {m['mean_warm_ttft_ms']:10.1f} {m['mean_tpot_ms']:7.3f} "
            f"{m['goodput_rps']:8.3f} {t['l1_hits']}/{t['l2_hits']}/{t['evictions']:>4d} "
            f"{t['spill_info']['f_spill']:6.3f}"
        )
    print(f"\nWINNER (makespan): {step45['winner_makespan_id']}")
    print(f"WINNER (tpot):     {step45['winner_tpot_id']}")
    print(f"WINNER under H_high (E[acc]=5.44): {step45['winner_H_high_sensitivity']}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", help="Run Steps 2-5 offline and freeze predictions")
    args = parser.parse_args()
    if args.freeze:
        run_freeze()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
