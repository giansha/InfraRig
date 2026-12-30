"""Independent blind What-If modeling and counterfactual optimization for Qwen4 long-context serving.

Mathematical Model:
    Combines InfraRig's first-principles architecture/memory derivation, static invariant audits,
    unified shared-PCIe flow contention, two-tier radix prefix caching, and multi-round
    ``WhatIfSandbox`` counterfactual exploration for ``Qwen4-35B-A3B-NVFP4-Abliterated``
    (optional ``Qwen4-35B-A3B-Dflash2`` speculative draft model) on RTX 5090 D under WSL2/WDDM:

    1. **Architecture & Effective KV Paging Geometry (``ModelArch.from_hf_config``):**
       From HuggingFace config parameters (``40`` layers: ``30`` linear GDN + ``10`` full GQA,
       ``256`` MoE experts top-``8``, compressed QSA indexer ``sigma = 4``):
           page_size_eff(16) = 16 * 4 = 64 tokens/page
           kv_bytes_per_token = 5,760 (NVFP4 main) + 320 (FP8 indexer) = 6,080 B/tok
           linear_state_bytes_per_seq = 31,457,280 B = 30.0 MiB/slot (BF16)
           total_weight_bytes = 21,959,802,880 B = 20,942.5 MiB

    2. **Recurrent State-Pool Concurrency & Speculative Rollback Memory:**
       For ``total_slots = M`` (``11`` or ``21``), ``slots_per_req = s`` (``1`` AR, ``5`` DFlash2
       with radix checkpoints), requested ``max_running_requests = C``:
           eff_cap = min(C, floor(M / s))
           base_pool_bytes = M * 30 MiB
           intermediate_pool_bytes = (eff_cap + 1) * 7 * (8/7) * 30 MiB   [if DFlash2]
                                   = (eff_cap + 1) * 240 MiB
       Reproduces the measured single-stream log ``intermediate_ssm_state_cache: 0.47 GB``
       (``480 MiB = 0.46875 GiB``) at ``eff_cap = 1``, and reveals that raising ``M: 11 -> 21``
       for ``eff_cap = 4`` adds ``+300 MiB`` base + ``+720 MiB`` rollback = ``+1,020 MiB`` VRAM
       relative to ``(M=11, eff_cap=1)`` (``+780 MiB`` relative to ``(M=11, eff_cap=2)``).

    3. **Full-Stack Idle VRAM Budget & Two-Regime WDDM Spill Model:**
       Anchors ``RuntimeMemorySpec`` (``extra_embedding_or_head_bytes = 970.0 MiB`` + calibrated
       ``fixed_runtime_bytes``) to the single-stream AR idle VRAM anchor (``26,027.0 MiB`` at
       ``mt=262,144, cap=1, mamba=11``) and ``DraftMemorySpec`` (``weight_bytes = 790,326,352 B``,
       ``kv_total_tokens = 2048``, calibrated ``workspace_and_graph_bytes``) to the single-stream
       DFlash2 idle VRAM anchor (``27,813.0 MiB``). Peak active VRAM adds chunk working set:
           W_chunk(B) = 872.41 + (1729.30 - 872.41) * (B - 4096) / 4096   [MiB]
           P(cfg) = V_idle(cfg) + W_chunk(B)
           f_cold = clip((P - alpha * V_total) / W_chunk(B), 0, 1)
           f_steady = f_cold * (steady_retention_bps / 10_000)
       with ``V_total = 32,607 MiB``, ``alpha = 0.90`` (``V_soft = 29,346.3 MiB``), and
       ``allow_host_paging = True``. Spill transfers bind to the shared ``pcie_bus`` (``50 B/ns``)
       as ``bytes_per_token = round(f_spill * 1,310,720)`` inside ``batch_transfer_op@1``.

    4. **Unified Shared-PCIe Contention, Radix Prefix Cache & Pre-Tokenized Ingress:**
       Binds ``forward/ple_h2d.link``, ``forward/wddm_spill.link``, ``hicache.evict_link``, and
       ``hicache.restore_link`` to one shared ``pcie_bus`` flow (``50 B/ns``), with
       ``radix_prefix_cache@1`` configured as ``write_policy="write_through"``,
       ``write_through_min_hits=0``, ``write_through_async=True``,
       ``write_through_overhead_ns=5000``, ``evict_granularity="page"``,
       ``lazy_branch_checkpoint=True``, ``aux_state_bytes_per_entry=30 MiB``, and L2 pool
       ``18,432`` pages (``1,179,648`` tokens). Pre-tokenized HTTP ``input_ids`` ingress uses
       ``fixed_cycles=8,700,000`` (``2.175 ms``) and ``cycles_per_token=420`` (``105 ns/tok``) at
       ``4 cycle/ns``, fitted purely from the single-stream ``cap=1`` ``client - server`` anchors.

    5. **Counterfactual Exploration & Sensitivity Envelopes:**
       Runs multi-round ``WhatIfSandbox`` exploration over ``spec_mode``, ``chunked_prefill_size``,
       ``max_running_requests``, ``max_mamba_cache_size``, ``max_total_tokens``, and
       ``max_consecutive_prefill_steps``, with per-prefix acceptance (``spec_accept_by_prefix`` from
       ``cap=1`` single-stream observations) plus ``H_mid`` (``E[acc]=2.50``) and ``H_high``
       (``E[acc]=5.44``) sensitivity brackets.

Reference(s):
    - ``infrarig/library/arch.py`` (``ModelArch``, ``derive_layer_params``,
      ``RecurrentStateMemorySpec``, ``RuntimeMemorySpec``, ``GraphCaptureMemorySpec``,
      ``DraftMemorySpec``, ``MemorySpillRegime``, ``estimate_memory_budget``,
      ``evaluate_memory_spill_regime``).
    - ``infrarig/analysis/whatif.py`` (``audit_model_invariants``, ``WhatIfLedger``).
    - ``infrarig/library/whatif.py`` (``WhatIfSandbox``).
    - ``infrarig/components/device/radix_cache.py`` & ``batching.py``.
    - ``experiments/qwen/host_backpressure.py``, ``prefill_8192_diagnosis.py``, and
      ``v03b_multi_opt_study.py`` (unmodified base operator chain, host constants, and M2a
      working-set scaling).
    - SimGrid ``maxmin.cpp`` (shared flow contention / capacity spill), gem5 ``AQLRingBuffer``,
      Vidur host decomposition, SGLang ``kv_cache_configurator.py`` (``mamba_cap``).

Applicability:
    Pure-CPU pre-benchmark blind modeling and counterfactual prediction for RTX 5090 D serving
    ``Qwen4-35B-A3B-NVFP4-Abliterated`` on the two-phase 614,400-prompt-token workload
    (``S0_cold_128k`` seed + staggered 5-request concurrent wave). Zero GPU, SSH, or concurrent
    live measurements are used.

Simplifications & Omissions:
    - Uses unmodified zero-fit operator templates from ``v3_burst.json`` (no MFU/MBU fitting),
      so single-stream anchor residuals (``-5.9%`` AR TTFT, ``-9.6%`` to ``-11.9%`` decode TPOT)
      remain transparently disclosed rather than absorbed into fudge factors.
    - Uses ``segments_per_prefill = 1`` in pure-catalog ``command_ring_buffer@1`` (step wall time
      matches serialized ``K=10, sync_blocking=True``).
    - Linearly extrapolates M2a's ``W_chunk(B)`` from ``{4096, 8192}`` to ``2048`` and models
      WDDM residency eviction with a sharp threshold ``V_soft = 0.90 * V_total``.
    - Evaluates ``steady_state`` at ``steady_retention_bps = 0`` (optimistic zero steady spill
      once resident) alongside a ``2500 bps`` sensitivity bracket, noting explicitly when idle
      VRAM itself exceeds ``V_soft``.
    - Does not model stochastic acceptance variance across repeated live trials or dynamic
      host-paging latency spikes beyond the deterministic ``batch_transfer_op@1`` flow term.
"""

from __future__ import annotations

import copy
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from infrarig import Model
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec, pareto_frontier
from infrarig.analysis.whatif import audit_model_invariants
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import (
    BF16,
    FP8,
    GPU,
    NVFP4,
    DraftMemorySpec,
    GraphCaptureMemorySpec,
    ModelArch,
    QuantPolicy,
    QuantRule,
    RecurrentStateMemorySpec,
    RuntimeMemorySpec,
    WhatIfSandbox,
    components,
    derive_layer_params,
    estimate_memory_budget,
    estimate_recurrent_state_bytes,
    evaluate_memory_spill_regime,
)
from infrarig.library.runner import _run_detailed

from . import host_backpressure as hb
from . import prefill_8192_diagnosis as m2a

ROOT = Path(__file__).resolve().parent
DATA_OUT_PATH = ROOT / "data" / "longctx_blind_agent_whatif.json"
REPORT_OUT_PATH = ROOT / "LONGCTX_BLIND_AGENT_WHATIF.md"

STUDY_ID = "qwen4-longctx-blind-whatif"
MIB = 1_048_576
VRAM_TOTAL_MIB = 32_607
VRAM_TOTAL_BYTES = VRAM_TOTAL_MIB * MIB
ALPHA_SOFT = Fraction(90, 100)
MEM_FRACTION_STATIC = Fraction(92, 100)
SOFT_CAP_BYTES = int(ALPHA_SOFT * VRAM_TOTAL_BYTES)  # 29,346.3 MiB
MEM_STATIC_BYTES = int(MEM_FRACTION_STATIC * VRAM_TOTAL_BYTES)  # 29,998.44 MiB
PCIE_BW_B_PER_NS = int(m2a.PCIE_BW_B_PER_NS)  # 50 B/ns (Gen5 x16)
B_MOE_W2_OUT_PER_TOK = int(m2a.B_MOE_W2_OUT_PER_TOK)  # 1,310,720 B/tok

# Single-stream hardware/runtime anchors (zero concurrent data)
DFLASH2_SAFETENSORS_BYTES = 790_326_352
AR_IDLE_ANCHOR_BYTES = 26_027 * MIB
DF_IDLE_ANCHOR_BYTES = 27_813 * MIB
EMBED_BYTES = 248_320 * 2048 * 2  # BF16 input embedding table (970.0 MiB)
DRAFT_KV_TOKENS = 2048
MAX_PREFILL_TOKENS = 16_384
BASE_PAGE_SIZE = 16
L2_HOST_KV_PAGES = 18_432  # 18,432 * 64 = 1,179,648 tokens (~1.18M)
WRITE_THROUGH_OVERHEAD_NS = 5_000
RESTORE_OVERHEAD_NS = 5_000
OUTPUT_TOKENS_EACH = 128

# Target HuggingFace geometry (given facts)
QWEN4_HF_CONFIG: dict[str, Any] = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248_320,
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
}

DFLASH2_ARCH = ModelArch(
    hidden_size=2048,
    num_layers=5,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=128,
    intermediate_size=6144,
    vocab_size=248_320,
)

RTX_5090D = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=VRAM_TOTAL_BYTES,
    copy_bw=PCIE_BW_B_PER_NS,
)

QWEN4_QUANT = QuantPolicy(
    weight=BF16,
    activation=BF16,
    kv_cache=NVFP4,
    recurrent_state=BF16,
    overrides={
        "moe_ffn": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
        "attn_indexer": QuantRule(
            weight=FP8, activation=FP8, qk_compute_key="fp8", pv_compute_key="fp8"
        ),
    },
)

DFLASH2_QUANT = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16)

# Target two-phase workload (614,400 prompt tokens total, 128 output tokens each)
SEED_REQUEST: dict[str, Any] = {
    "id": "S0_cold_128k",
    "prompt_tokens": 131_072,
    "output_tokens": OUTPUT_TOKENS_EACH,
    "prefix_key": "repo128k#2048",
    "offset_ms": 0,
    "phase": 1,
    "expected_hit_tokens": 0,
}

PHASE2_REQUESTS: tuple[dict[str, Any], ...] = (
    {
        "id": "cold_64k",
        "prompt_tokens": 65_536,
        "output_tokens": OUTPUT_TOKENS_EACH,
        "prefix_key": "cold64k#1024",
        "offset_ms": 0,
        "phase": 2,
        "expected_hit_tokens": 0,
    },
    {
        "id": "warm_128k_a",
        "prompt_tokens": 133_120,
        "output_tokens": OUTPUT_TOKENS_EACH,
        "prefix_key": "repo128k#2048/a#32",
        "offset_ms": 50,
        "phase": 2,
        "expected_hit_tokens": 131_072,
    },
    {
        "id": "warm_128k_b",
        "prompt_tokens": 133_120,
        "output_tokens": OUTPUT_TOKENS_EACH,
        "prefix_key": "repo128k#2048/b#32",
        "offset_ms": 100,
        "phase": 2,
        "expected_hit_tokens": 131_072,
    },
    {
        "id": "cold_16k",
        "prompt_tokens": 16_384,
        "output_tokens": OUTPUT_TOKENS_EACH,
        "prefix_key": "cold16k#256",
        "offset_ms": 150,
        "phase": 2,
        "expected_hit_tokens": 0,
    },
    {
        "id": "warm_128k_c",
        "prompt_tokens": 135_168,
        "output_tokens": OUTPUT_TOKENS_EACH,
        "prefix_key": "repo128k#2048/c#64",
        "offset_ms": 200,
        "phase": 2,
        "expected_hit_tokens": 131_072,
    },
)

ALL_REQUESTS: tuple[dict[str, Any], ...] = (SEED_REQUEST, *PHASE2_REQUESTS)

# Strictly single-stream (cap=1) measured anchors
SINGLE_STREAM_ANCHORS: dict[str, Any] = {
    "ar": {
        "config": "ar, mt=262144, chunk=2048, cap=1, mamba=11",
        "idle_vram_mib": 26_027.0,
        "S0_cold_128k": {
            "ttft_server_ms": 6_075.65,
            "ttft_client_ms": 6_091.13,
            "cli_minus_srv_ms": 15.48,
            "decode_server_ms": 774.90,
            "tpot_server_ms": 6.1016,
        },
    },
    "dflash2": {
        "config": "dflash2, mt=262144, chunk=4096, cap=1, mamba=11",
        "idle_vram_mib": 27_813.0,
        "intermediate_ssm_state_cache_gb_logged": 0.47,
        "per_req": {
            "S0_cold_128k": {"cli_minus_srv_ms": 15.89, "spec_accept_length": 3.122, "tpot_ms": 3.099},
            "cold_64k": {"cli_minus_srv_ms": 9.21, "spec_accept_length": 4.129, "tpot_ms": 2.300},
            "warm_128k_a": {"cli_minus_srv_ms": 16.40, "spec_accept_length": 3.122, "tpot_ms": 3.099},
            "warm_128k_b": {"cli_minus_srv_ms": 17.11, "spec_accept_length": 3.200, "tpot_ms": 2.991},
            "cold_16k": {"cli_minus_srv_ms": 3.89, "spec_accept_length": 3.048, "tpot_ms": 3.092},
            "warm_128k_c": {"cli_minus_srv_ms": 16.77, "spec_accept_length": 5.333, "tpot_ms": 1.809},
        },
    },
}

# Pre-tokenized HTTP input_ids ingress linear fit strictly from single-stream cli-srv anchors:
# 16,384 -> 3.89 ms, 65,536 -> 9.21 ms, 131,072 -> 15.48-15.89 ms (host_cpu = 4 cycle/ns).
INGRESS_FIXED_CYCLES = 8_700_000  # 2.175 ms
INGRESS_CYCLES_PER_TOKEN = 420  # 105.0 ns/tok

# Host pipeline constants matching host_backpressure.py (segments_per_prefill=1 serialized equivalent)
_HOST_CFG = hb.HostBackpressureConfig(
    segments_per_prefill=1,
    queue_depth=4,
    sync_blocking=True,
)

# Speculative acceptance regimes
H_MID_WEIGHTS: list[int] = [25, 25, 25, 25, 0, 0, 0, 0]  # E[acc] = 2.5000
H_HIGH_WEIGHTS: list[int] = [102, 13, 6, 4, 1, 0, 3, 201]  # E[acc] = 5.4424

OBJECTIVES: tuple[ObjectiveSpec, ...] = (
    ObjectiveSpec(
        name="round_wall_ms",
        direction="lower",
        unit="ms",
        boundary="t0_S0_start_to_last_phase2_client_done",
        tie_fraction=0.03,
    ),
    ObjectiveSpec(
        name="phase2_makespan_ms",
        direction="lower",
        unit="ms",
        boundary="t_S0_done_to_last_phase2_client_done",
        tie_fraction=0.03,
    ),
    ObjectiveSpec(
        name="mean_tpot_ms",
        direction="lower",
        unit="ms/tok",
        boundary="mean_per_request_decode_tpot",
        tie_fraction=0.03,
    ),
    ObjectiveSpec(
        name="p95_ttft_ms",
        direction="lower",
        unit="ms",
        boundary="phase2_max_ttft_client_ms",
        tie_fraction=0.03,
    ),
)

CONSTRAINTS: tuple[ConstraintSpec, ...] = (
    ConstraintSpec(name="kv_feasible", op="==", limit=1, hard=True),
    ConstraintSpec(name="no_sustained_spill", op="==", limit=1, hard=False),
)


def _weights_for_mean(mean: float, draft: int = 7) -> list[int]:
    """Build exact integer acceptance weights length ``draft + 1`` hitting ``mean``."""
    scale = 1000
    lo = int(mean)
    hi = min(draft + 1, lo + 1)
    frac = round((mean - lo) * scale)
    weights = [0] * (draft + 1)
    if lo == hi:
        weights[lo - 1] = scale
    else:
        weights[lo - 1] = scale - frac
        weights[hi - 1] = frac
    return weights


def _build_prefix_spec_map() -> dict[str, list[int]]:
    """Derive ``spec_accept_by_prefix`` strictly from single-stream ``cap=1`` observations."""
    per_req = SINGLE_STREAM_ANCHORS["dflash2"]["per_req"]
    out: dict[str, list[int]] = {}
    for req in ALL_REQUESTS:
        acc = float(per_req[req["id"]]["spec_accept_length"])
        out[req["prefix_key"]] = _weights_for_mean(acc)
    return out


PREFIX_SPEC_WEIGHTS: dict[str, list[int]] = _build_prefix_spec_map()


def _expected_acc(weights: list[int]) -> float:
    return sum((i + 1) * w for i, w in enumerate(weights)) / sum(weights)


def _working_set_bytes(chunk: int) -> int:
    """M2a linear chunk working-set delta ``W_chunk(B)`` in exact rounded bytes."""
    w_mib = Fraction(87241, 100) + (Fraction(172930, 100) - Fraction(87241, 100)) * Fraction(
        chunk - 4096, 4096
    )
    return round(w_mib * MIB)


def derive_stack_calibration() -> dict[str, Any]:
    """Derive architecture summary and calibrate runtime/draft memory specs to ``cap=1`` anchors."""
    arch = ModelArch.from_hf_config(QWEN4_HF_CONFIG)
    eff_page_size = arch.effective_kv_page_size(BASE_PAGE_SIZE)
    derived = derive_layer_params(arch, RTX_5090D, QWEN4_QUANT)
    summary = derived["summary"]
    kv_bpt = int(summary["kv_bytes_per_token"]) + int(summary["indexer_kv_bytes_per_token"])
    lin_bps = int(summary["linear_state_bytes_per_seq"])

    # Verify exact match to hardware/model facts
    assert eff_page_size == 64, eff_page_size
    assert kv_bpt == 6_080, kv_bpt
    assert lin_bps == 30 * MIB, lin_bps

    # Calibrate RuntimeMemorySpec against AR cap=1 idle anchor (26,027.0 MiB)
    ar_rec = RecurrentStateMemorySpec(
        total_slots=11,
        slots_per_request=1,
        max_running_requests=1,
        spec_draft_tokens=0,
        store_intermediate_states=False,
    )
    ar_gc = GraphCaptureMemorySpec(num_buckets=1, max_capture_tokens=1, per_bucket_fixed_bytes=0)
    ar_core_only = estimate_memory_budget(
        summary,
        RTX_5090D,
        kv_total_tokens=262_144,
        recurrent_state_spec=ar_rec,
        graph_capture=ar_gc,
    )
    fixed_rt_bytes = AR_IDLE_ANCHOR_BYTES - ar_core_only.total_required_bytes - EMBED_BYTES
    assert fixed_rt_bytes >= 0, fixed_rt_bytes
    rt_spec = RuntimeMemorySpec(
        fixed_runtime_bytes=fixed_rt_bytes,
        extra_embedding_or_head_bytes=EMBED_BYTES,
    )

    # Demonstrate DraftMemorySpec weight-only warning explicitly
    draft_weight_only_spec = DraftMemorySpec(
        arch=DFLASH2_ARCH,
        quant=DFLASH2_QUANT,
        weight_bytes=DFLASH2_SAFETENSORS_BYTES,
        kv_total_tokens=0,
        workspace_and_graph_bytes=0,
    )
    draft_weight_only_budget = estimate_memory_budget(
        summary,
        RTX_5090D,
        kv_total_tokens=262_144,
        runtime_memory=rt_spec,
        draft_memory=draft_weight_only_spec,
    )

    # Calibrate DraftMemorySpec workspace_and_graph_bytes against DFlash2 cap=1 idle anchor (27,813.0 MiB)
    df_rec = RecurrentStateMemorySpec(
        total_slots=11,
        slots_per_request=5,
        max_running_requests=1,
        spec_draft_tokens=7,
        intermediate_state_factor=Fraction(8, 7),
        store_intermediate_states=True,
    )
    df_gc = GraphCaptureMemorySpec(num_buckets=1, max_capture_tokens=8, per_bucket_fixed_bytes=0)
    df_no_ws = DraftMemorySpec(
        arch=DFLASH2_ARCH,
        quant=DFLASH2_QUANT,
        weight_bytes=DFLASH2_SAFETENSORS_BYTES,
        kv_total_tokens=DRAFT_KV_TOKENS,
        workspace_and_graph_bytes=0,
    )
    df_base = estimate_memory_budget(
        summary,
        RTX_5090D,
        kv_total_tokens=262_144,
        recurrent_state_spec=df_rec,
        graph_capture=df_gc,
        runtime_memory=rt_spec,
        draft_memory=df_no_ws,
    )
    draft_ws_bytes = DF_IDLE_ANCHOR_BYTES - df_base.total_required_bytes
    assert draft_ws_bytes >= 0, draft_ws_bytes
    df_spec = DraftMemorySpec(
        arch=DFLASH2_ARCH,
        quant=DFLASH2_QUANT,
        weight_bytes=DFLASH2_SAFETENSORS_BYTES,
        kv_total_tokens=DRAFT_KV_TOKENS,
        workspace_and_graph_bytes=draft_ws_bytes,
    )

    # Verify intermediate_ssm_state_cache reproduces logged 0.47 GB at eff_cap=1
    inter_table: dict[str, dict[str, Any]] = {}
    for label, slots, spr, cap, sd in (
        ("ar_m11_cap1", 11, 1, 1, 0),
        ("ar_m11_cap4", 11, 1, 4, 0),
        ("df_m11_cap1", 11, 5, 1, 7),
        ("df_m11_cap2", 11, 5, 2, 7),
        ("df_m11_cap4", 11, 5, 4, 7),
        ("df_m21_cap4", 21, 5, 4, 7),
    ):
        rs = RecurrentStateMemorySpec(
            total_slots=slots,
            slots_per_request=spr,
            max_running_requests=cap,
            spec_draft_tokens=sd,
            intermediate_state_factor=Fraction(8, 7),
            store_intermediate_states=(sd > 0),
        )
        info = estimate_recurrent_state_bytes(rs, summary)
        inter_table[label] = {
            "total_slots": slots,
            "slots_per_request": spr,
            "requested_cap": cap,
            "effective_cap": info["effective_max_running_requests"],
            "capped_by_recurrent_state": info["capped_by_recurrent_state"],
            "base_pool_mib": round(info["base_pool_bytes"] / MIB, 2),
            "intermediate_pool_mib": round(info["intermediate_pool_bytes"] / MIB, 2),
            "intermediate_pool_gib": round(info["intermediate_pool_bytes"] / (MIB * 1024), 4),
            "total_recurrent_mib": round(info["total_recurrent_bytes"] / MIB, 2),
            "warnings": info["warnings"],
        }

    return {
        "arch": arch,
        "eff_page_size": eff_page_size,
        "summary": summary,
        "kv_bpt": kv_bpt,
        "lin_bps": lin_bps,
        "rt_spec": rt_spec,
        "df_spec": df_spec,
        "fixed_rt_mib": round(fixed_rt_bytes / MIB, 2),
        "embed_mib": round(EMBED_BYTES / MIB, 2),
        "draft_ws_mib": round(draft_ws_bytes / MIB, 2),
        "draft_kv_mib": round(df_base.draft_breakdown["kv_pool_bytes"] / MIB, 2),
        "draft_weight_only_warnings": list(draft_weight_only_budget.draft_breakdown["warnings"]),
        "recurrent_state_table": inter_table,
    }


def evaluate_config_memory(
    cfg: dict[str, Any],
    cal: dict[str, Any],
    *,
    steady_retention_bps: int | None = None,
) -> dict[str, Any]:
    """Compute exact full-stack ``MemoryBudget`` and ``MemorySpillRegime`` for one config."""
    is_df = cfg["spec_mode"] == "dflash2"
    spr = 5 if is_df else 1
    mt = int(cfg["max_total_tokens"])
    chunk = int(cfg["chunked_prefill_size"])
    cap = int(cfg["max_running_requests"])
    mamba = int(cfg["max_mamba_cache_size"])
    eff_cap = min(cap, mamba // spr)
    ret_bps = int(cfg.get("steady_retention_bps", 0)) if steady_retention_bps is None else steady_retention_bps

    rec_spec = RecurrentStateMemorySpec(
        total_slots=mamba,
        slots_per_request=spr,
        max_running_requests=cap,
        spec_draft_tokens=7 if is_df else 0,
        intermediate_state_factor=Fraction(8, 7),
        store_intermediate_states=is_df,
    )
    gc_spec = GraphCaptureMemorySpec(
        num_buckets=max(1, eff_cap),
        max_capture_tokens=8 if is_df else 1,
        per_bucket_fixed_bytes=0,
    )
    budget = estimate_memory_budget(
        cal["summary"],
        RTX_5090D,
        kv_total_tokens=mt,
        recurrent_state_spec=rec_spec,
        graph_capture=gc_spec,
        runtime_memory=cal["rt_spec"],
        draft_memory=cal["df_spec"] if is_df else None,
        usable_capacity_bytes=SOFT_CAP_BYTES,
    )
    idle_bytes = budget.total_required_bytes
    ws_bytes = _working_set_bytes(chunk)
    peak_bytes = idle_bytes + ws_bytes

    spill_cold_vs_0 = evaluate_memory_spill_regime(
        peak_bytes,
        ws_bytes,
        SOFT_CAP_BYTES,
        VRAM_TOTAL_BYTES,
        allow_host_paging=True,
        steady_retention_bps=ret_bps,
    )
    spill_ret25 = evaluate_memory_spill_regime(
        peak_bytes,
        ws_bytes,
        SOFT_CAP_BYTES,
        VRAM_TOTAL_BYTES,
        allow_host_paging=True,
        steady_retention_bps=2500,
    )

    f_spill_active = (
        spill_cold_vs_0.steady_spill_fraction
        if cfg.get("regime", "cold") == "steady"
        else spill_cold_vs_0.cold_spill_fraction
    )
    spill_bpt = round(f_spill_active * Fraction(B_MOE_W2_OUT_PER_TOK))

    return {
        "effective_max_running_requests": eff_cap,
        "slots_per_req": spr,
        "capped_by_recurrent_state": budget.capped_by_recurrent_state,
        "idle_vram_bytes": idle_bytes,
        "idle_vram_mib": round(idle_bytes / MIB, 2),
        "idle_exceeds_v_soft": idle_bytes > SOFT_CAP_BYTES,
        "idle_exceeds_mem_static": idle_bytes > MEM_STATIC_BYTES,
        "working_set_mib": round(ws_bytes / MIB, 2),
        "peak_reserved_bytes": peak_bytes,
        "peak_reserved_mib": round(peak_bytes / MIB, 2),
        "v_soft_mib": round(SOFT_CAP_BYTES / MIB, 2),
        "v_mem_static_mib": round(MEM_STATIC_BYTES / MIB, 2),
        "v_hard_mib": float(VRAM_TOTAL_MIB),
        "headroom_vs_v_soft_mib": round((SOFT_CAP_BYTES - peak_bytes) / MIB, 2),
        "headroom_vs_mem_static_mib": round((MEM_STATIC_BYTES - peak_bytes) / MIB, 2),
        "cold_spill_fraction": float(spill_cold_vs_0.cold_spill_fraction),
        "cold_spill_fraction_exact": str(spill_cold_vs_0.cold_spill_fraction),
        "steady_spill_fraction": float(spill_cold_vs_0.steady_spill_fraction),
        "steady_spill_fraction_ret25": float(spill_ret25.steady_spill_fraction),
        "active_regime": cfg.get("regime", "cold"),
        "active_f_spill": float(f_spill_active),
        "spill_bytes_per_token": spill_bpt,
        "risk_tier_ret0": spill_cold_vs_0.risk_tier,
        "risk_tier_ret25": spill_ret25.risk_tier,
        "budget_breakdown_mib": {
            "weights": round(budget.model_weight_bytes / MIB, 2),
            "kv_pool": round(budget.kv_pool_bytes / MIB, 2),
            "indexer_kv": round(budget.indexer_kv_bytes / MIB, 2),
            "recurrent_base": round((budget.recurrent_pool_bytes - budget.intermediate_recurrent_bytes) / MIB, 2),
            "recurrent_intermediate": round(budget.intermediate_recurrent_bytes / MIB, 2),
            "draft_total": round(budget.draft_memory_bytes / MIB, 2),
            "graph_capture": round(budget.graph_capture_bytes / MIB, 2),
            "runtime_overhead": round(budget.runtime_overhead_bytes / MIB, 2),
        },
        "warnings": list(budget.warnings) + list(spill_cold_vs_0.warnings),
    }


def _build_base_model_doc(
    cfg: dict[str, Any],
    mem: dict[str, Any],
    requests: tuple[dict[str, Any], ...],
    *,
    arrival_times_ns: list[int | Fraction],
    shared_pcie: bool = True,
    slots_per_req_override: int | None = None,
) -> dict[str, Any]:
    """Construct pure-catalog Schema v1 Model JSON using upgraded InfraRig blocks."""
    is_df = cfg["spec_mode"] == "dflash2"
    chunk = int(cfg["chunked_prefill_size"])
    cap = int(cfg["max_running_requests"])
    mt = int(cfg["max_total_tokens"])
    mamba = int(cfg["max_mamba_cache_size"])
    mcps = int(cfg.get("max_consecutive_prefill_steps", 0))
    page_size = 64
    kv_pages = mt // page_size
    spr = slots_per_req_override if slots_per_req_override is not None else (5 if is_df else 1)
    spill_bpt = int(mem["spill_bytes_per_token"])

    doc = copy.deepcopy(hb.BASE.document)

    # Pre-tokenized HTTP input_ids ingress calibrated strictly from cap=1 anchors
    doc["components"]["ingress"]["params"].update(
        fixed_cycles=INGRESS_FIXED_CYCLES,
        cycles_per_token=INGRESS_CYCLES_PER_TOKEN,
    )

    # Resources: mamba_pool, kv_pool, L2 host_kv, cmd_ring, and shared vs disjoint PCIe bus
    doc["resources"]["mamba_pool"]["capacity"] = mamba
    doc["resources"]["kv_pool"]["capacity"] = kv_pages
    doc["resources"]["host_kv"]["capacity"] = L2_HOST_KV_PAGES
    doc["resources"]["cmd_ring"] = {
        "kind": "pool",
        "capacity": _HOST_CFG.queue_depth,
        "unit": "slot",
    }
    if shared_pcie:
        doc["resources"].pop("pcie_h2d", None)
        doc["resources"].pop("pcie_d2h", None)
        doc["resources"]["pcie_bus"] = {
            "kind": "flow",
            "capacity": PCIE_BW_B_PER_NS,
            "unit": "B/ns",
        }
        ple_link = "pcie_bus"
        spill_link = "pcie_bus"
        cache_restore_link = "pcie_bus"
        cache_evict_link = "pcie_bus"
    else:
        doc["resources"]["wddm_spill_pcie"] = {
            "kind": "flow",
            "capacity": PCIE_BW_B_PER_NS,
            "unit": "B/ns",
        }
        ple_link = "pcie_h2d"
        spill_link = "wddm_spill_pcie"
        cache_restore_link = "pcie_h2d"
        cache_evict_link = "pcie_d2h"

    doc["components"]["forward/ple_h2d"]["bind"]["link"] = ple_link

    # Hybrid recurrent state-pool gate
    doc["components"]["mamba_gate"]["params"].update(
        slots_per_req=spr,
        allow_prefix_cache=True,
    )

    # Two-tier UnifiedRadixCache (radix_prefix_cache@1)
    doc["components"]["hicache"] = {
        "type": "radix_prefix_cache@1",
        "scope": "hicache",
        "bind": {
            "l1_pool": "kv_pool",
            "l2_pool": "host_kv",
            "restore_link": cache_restore_link,
            "evict_link": cache_evict_link,
        },
        "params": {
            "write_policy": "write_through",
            "write_through_min_hits": 0,
            "write_through_async": True,
            "write_through_overhead_ns": WRITE_THROUGH_OVERHEAD_NS,
            "restore_overhead_ns": RESTORE_OVERHEAD_NS,
            "evict_overhead_ns": 0,
            "aux_state_bytes_per_entry": 30 * MIB,
            "evict_granularity": "page",
            "lazy_branch_checkpoint": True,
        },
    }

    # Batcher configuration (with max_prefill_tokens, chunk_align_pages, mcps, spec_accept_by_prefix)
    sched_params: dict[str, Any] = {
        "max_num_batched_tokens": chunk,
        "max_prefill_tokens": MAX_PREFILL_TOKENS,
        "max_num_seqs": cap,
        "page_size": page_size,
        "chunked_prefill": True,
        "chunk_align_pages": True,
        "allow_mixed_batch": False,
        "policy": "prefill_first",
        "preemption": "recompute",
        "cache_prefix_write": "on_complete",
    }
    if mcps > 0:
        sched_params["max_consecutive_prefill_steps"] = mcps

    if is_df:
        spec_mode_weights = cfg.get("spec_regime", "anchor_prefix")
        sched_params.update(
            spec_draft_tokens=7,
            spec_draft_steps=1,
            seed=42,
        )
        if spec_mode_weights == "anchor_prefix":
            sched_params["spec_accept_weights"] = PREFIX_SPEC_WEIGHTS["repo128k#2048"]
            sched_params["spec_accept_by_prefix"] = copy.deepcopy(PREFIX_SPEC_WEIGHTS)
        elif spec_mode_weights == "H_mid":
            sched_params["spec_accept_weights"] = list(H_MID_WEIGHTS)
        elif spec_mode_weights == "H_high":
            sched_params["spec_accept_weights"] = list(H_HIGH_WEIGHTS)
        else:
            raise ValueError(f"unknown spec_regime: {spec_mode_weights!r}")
        doc["components"]["sched"]["type"] = "spec_serving_batcher@1"
        doc["components"]["sched"]["params"] = sched_params
    else:
        doc["components"]["sched"]["type"] = "cached_serving_batcher@1"
        doc["components"]["sched"]["params"] = sched_params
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

    # Replace monolithic launch_overhead_op@1 with command_ring_buffer@1 + wddm_spill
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
            "segments_per_prefill": _HOST_CFG.segments_per_prefill,
            "segments_per_decode": 1,
            "sync_blocking": _HOST_CFG.sync_blocking,
            "sched_fixed_ns": _HOST_CFG.sched_fixed_ns,
            "sched_per_seq_ns": _HOST_CFG.sched_per_seq_ns,
            "prep_fixed_ns": _HOST_CFG.prep_fixed_ns,
            "prep_per_seq_ns": _HOST_CFG.prep_per_seq_ns,
            "post_fixed_ns": _HOST_CFG.post_fixed_ns,
            "post_per_seq_ns": _HOST_CFG.post_per_seq_ns,
            "kernels_per_step": _HOST_CFG.kernels_per_step,
            "eager_per_kernel_ns": _HOST_CFG.eager_per_kernel_ns,
            "graph_replay_ns": _HOST_CFG.graph_replay_ns,
            "graph_max_tokens": 0,
            "graph_max_seqs": _HOST_CFG.graph_max_seqs,
            "graph_prefill": _HOST_CFG.graph_prefill,
            "stage": "cmd_ring",
        },
    }
    doc["costs"]["forward"] = ["submit"]
    doc["components"]["forward/wddm_spill"] = {
        "type": "batch_transfer_op@1",
        "scope": "forward/wddm_spill",
        "bind": {"link": spill_link},
        "params": {
            "fixed_bytes": 0,
            "bytes_per_token": spill_bpt,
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

    doc["inputs"] = [
        {
            "at_ns": (
                int(t_ns)
                if isinstance(t_ns, int) or t_ns.denominator == 1
                else f"{t_ns.numerator}/{t_ns.denominator}"
            ),
            "to": "client.arrive",
            "payload": [
                req["id"],
                int(req["prompt_tokens"]),
                int(req["output_tokens"]),
                req["prefix_key"],
                6_080,
                0,
            ],
        }
        for req, t_ns in zip(requests, arrival_times_ns)
    ]

    doc["metadata"]["scenario"] = (
        f"{STUDY_ID}:{cfg['spec_mode']}:mt{mt}:c{chunk}:cap{cap}:m{mamba}"
        f":mcps{mcps}:{cfg.get('spec_regime', 'anchor_prefix')}:{cfg.get('regime', 'cold')}"
        f":{'shared_pcie' if shared_pcie else 'disjoint_pcie'}"
    )
    doc["metadata"]["spill_model"] = {
        "idle_vram_mib": mem["idle_vram_mib"],
        "peak_reserved_mib": mem["peak_reserved_mib"],
        "active_regime": mem["active_regime"],
        "f_spill": mem["active_f_spill"],
        "bytes_per_token": spill_bpt,
        "risk_tier_ret0": mem["risk_tier_ret0"],
        "risk_tier_ret25": mem["risk_tier_ret25"],
    }
    return doc


def build_two_phase_model(
    cfg: dict[str, Any],
    cal: dict[str, Any],
    *,
    shared_pcie: bool = True,
    slots_per_req_override: int | None = None,
) -> tuple[Model, dict[str, Any], Fraction]:
    """Compute exact Phase-1 ``t_S0_done_ns`` then build full 6-request two-phase ``Model``."""
    mem = evaluate_config_memory(cfg, cal)
    registry = components()

    # Phase 1 seed probe: exact completion time of S0_cold_128k
    p1_doc = _build_base_model_doc(
        cfg,
        mem,
        (SEED_REQUEST,),
        arrival_times_ns=[0],
        shared_pcie=shared_pcie,
        slots_per_req_override=slots_per_req_override,
    )
    p1_res = _run_detailed(Model(p1_doc), registry, scheduler=HeapScheduler)
    s0_info = p1_res["report"]["actor_reports"]["client"]["requests"]["S0_cold_128k"]
    t_s0_done_ns = Fraction(s0_info["completed_ns"])

    # Full 2-phase workload: Phase 2 arrives at t_S0_done + offset_ms
    arrivals: list[int | Fraction] = [0] + [
        t_s0_done_ns + Fraction(req["offset_ms"] * 1_000_000) for req in PHASE2_REQUESTS
    ]
    full_doc = _build_base_model_doc(
        cfg,
        mem,
        ALL_REQUESTS,
        arrival_times_ns=arrivals,
        shared_pcie=shared_pcie,
        slots_per_req_override=slots_per_req_override,
    )
    return Model(full_doc), mem, t_s0_done_ns


def _extract_full_details(artifacts: dict[str, Any], cfg: dict[str, Any], cal: dict[str, Any]) -> dict[str, Any]:
    """Extract per-request latencies, aggregate metrics, cache stats, and gate stats."""
    reports = artifacts["report"]["actor_reports"]
    raw_reqs = reports["client"]["requests"]
    sched = reports["sched"]
    cache = reports["hicache"]
    gate = reports["mamba_gate"]
    fwd = reports["forward"]

    t_s0_done_ns = Fraction(raw_reqs["S0_cold_128k"]["completed_ns"])
    round_end_ns = max(Fraction(r["completed_ns"]) for r in raw_reqs.values())
    phase2_end_ns = max(Fraction(raw_reqs[r["id"]]["completed_ns"]) for r in PHASE2_REQUESTS)

    per_req: dict[str, dict[str, Any]] = {}
    tpots: list[float] = []
    phase2_ttfts: list[float] = []
    for req in ALL_REQUESTS:
        rid = req["id"]
        rr = raw_reqs[rid]
        ttft_ms = float(Fraction(rr["ttft_ns"]) / 1_000_000)
        lat_ms = float(Fraction(rr["latency_ns"]) / 1_000_000)
        gen_tok = int(rr["generated_tokens"])
        tpot_ms = float((Fraction(rr["latency_ns"]) - Fraction(rr["ttft_ns"])) / (gen_tok - 1) / 1_000_000)
        tpots.append(tpot_ms)
        if req["phase"] == 2:
            phase2_ttfts.append(ttft_ms)
        per_req[rid] = {
            "phase": req["phase"],
            "prompt_tokens": req["prompt_tokens"],
            "prefix_key": req["prefix_key"],
            "output_tokens": gen_tok,
            "ttft_client_ms": round(ttft_ms, 3),
            "latency_client_ms": round(lat_ms, 3),
            "tpot_client_ms": round(tpot_ms, 4),
            "completed_ms": round(float(Fraction(rr["completed_ns"]) / 1_000_000), 3),
        }

    mem = evaluate_config_memory(cfg, cal)
    return {
        "round_wall_ms": round(float(round_end_ns / 1_000_000), 3),
        "s0_completed_ms": round(float(t_s0_done_ns / 1_000_000), 3),
        "phase2_makespan_ms": round(float((phase2_end_ns - t_s0_done_ns) / 1_000_000), 3),
        "drain_ms": round(float(Fraction(artifacts["result"].now) / 1_000_000), 3),
        "mean_tpot_ms": round(sum(tpots) / len(tpots), 4),
        "max_tpot_ms": round(max(tpots), 4),
        "p95_ttft_ms": round(max(phase2_ttfts), 3),
        "mean_phase2_ttft_ms": round(sum(phase2_ttfts) / len(phase2_ttfts), 3),
        "kv_feasible": 1,
        "no_sustained_spill": 0 if mem["risk_tier_ret25"] == "SUSTAINED_SPILL" else 1,
        "peak_active_reqs": int(gate["peak_active_reqs"]),
        "peak_mamba_slots_used": int(gate["peak_slots_used"]),
        "gate_total_wait_ms": round(float(Fraction(gate["total_wait_ns"]) / 1_000_000), 3),
        "sched_steps": int(sched["steps"]),
        "preemptions": int(sched.get("preemptions", 0)),
        "cache_l1_hits": int(cache["l1_hits"]),
        "cache_partial_l1_hits": int(cache["partial_l1_hits"]),
        "cache_misses": int(cache["misses"]),
        "cache_write_throughs": int(cache["write_throughs"]),
        "cache_matched_pages": int(cache["matched_pages_total"]),
        "forward_prefill_steps": int(fwd["prefill_steps"]),
        "forward_decode_steps": int(fwd["decode_steps"]),
        "forward_total_gpu_ms": round(float(Fraction(fwd["total_gpu_ns"]) / 1_000_000), 3),
        "forward_exposed_host_ms": round(float(Fraction(fwd["exposed_host_ns"]) / 1_000_000), 3),
        "per_request": per_req,
        "memory": mem,
    }


def validate_single_stream_anchors(cal: dict[str, Any]) -> dict[str, Any]:
    """Compare zero-fit single-stream predictions against ``cap=1`` AR and DFlash2 anchors."""
    registry = components()
    ar_cfg = {
        "spec_mode": "ar",
        "max_total_tokens": 262_144,
        "chunked_prefill_size": 2048,
        "max_running_requests": 1,
        "max_mamba_cache_size": 11,
        "max_consecutive_prefill_steps": 0,
        "spec_regime": "anchor_prefix",
        "regime": "cold",
    }
    ar_mem = evaluate_config_memory(ar_cfg, cal)
    ar_doc = _build_base_model_doc(ar_cfg, ar_mem, (SEED_REQUEST,), arrival_times_ns=[0])
    ar_res = _run_detailed(Model(ar_doc), registry, scheduler=HeapScheduler)
    ar_r = ar_res["report"]["actor_reports"]["client"]["requests"]["S0_cold_128k"]
    ar_ttft_cli = float(Fraction(ar_r["ttft_ns"]) / 1_000_000)
    ar_tpot = float((Fraction(ar_r["latency_ns"]) - Fraction(ar_r["ttft_ns"])) / 127 / 1_000_000)
    ar_meas = SINGLE_STREAM_ANCHORS["ar"]["S0_cold_128k"]

    df_cfg = {
        "spec_mode": "dflash2",
        "max_total_tokens": 262_144,
        "chunked_prefill_size": 4096,
        "max_running_requests": 1,
        "max_mamba_cache_size": 11,
        "max_consecutive_prefill_steps": 0,
        "spec_regime": "anchor_prefix",
        "regime": "cold",
    }
    df_mem = evaluate_config_memory(df_cfg, cal)
    df_checks: dict[str, Any] = {}
    for req in ALL_REQUESTS:
        rid = req["id"]
        d_doc = _build_base_model_doc(df_cfg, df_mem, (req,), arrival_times_ns=[0])
        d_res = _run_detailed(Model(d_doc), registry, scheduler=HeapScheduler)
        dr = d_res["report"]["actor_reports"]["client"]["requests"][rid]
        pred_tpot = float((Fraction(dr["latency_ns"]) - Fraction(dr["ttft_ns"])) / 127 / 1_000_000)
        meas_tpot = float(SINGLE_STREAM_ANCHORS["dflash2"]["per_req"][rid]["tpot_ms"])
        df_checks[rid] = {
            "spec_accept_length": SINGLE_STREAM_ANCHORS["dflash2"]["per_req"][rid]["spec_accept_length"],
            "pred_tpot_ms": round(pred_tpot, 4),
            "meas_tpot_ms": round(meas_tpot, 4),
            "rel_err_pct": round((pred_tpot - meas_tpot) / meas_tpot * 100.0, 2),
        }

    return {
        "ar_S0_cold_128k": {
            "pred_ttft_client_ms": round(ar_ttft_cli, 2),
            "meas_ttft_client_ms": ar_meas["ttft_client_ms"],
            "ttft_rel_err_pct": round(
                (ar_ttft_cli - ar_meas["ttft_client_ms"]) / ar_meas["ttft_client_ms"] * 100.0, 2
            ),
            "pred_tpot_ms": round(ar_tpot, 4),
            "meas_tpot_ms": ar_meas["tpot_server_ms"],
            "tpot_rel_err_pct": round(
                (ar_tpot - ar_meas["tpot_server_ms"]) / ar_meas["tpot_server_ms"] * 100.0, 2
            ),
            "idle_vram_pred_mib": ar_mem["idle_vram_mib"],
            "idle_vram_meas_mib": SINGLE_STREAM_ANCHORS["ar"]["idle_vram_mib"],
        },
        "dflash2_cap1_tpot": df_checks,
        "dflash2_idle_vram_pred_mib": df_mem["idle_vram_mib"],
        "dflash2_idle_vram_meas_mib": SINGLE_STREAM_ANCHORS["dflash2"]["idle_vram_mib"],
        "note": (
            "Zero MFU/MBU fitting applied; pre-tokenized ingress fitted solely to cap=1 "
            "(client - server) ms anchors. Residual -5.9% AR TTFT and -9.6%..-11.9% TPOT "
            "reflect uncalibrated base operator templates."
        ),
    }


def run_invariant_audit_showcase(cal: dict[str, Any]) -> dict[str, Any]:
    """Demonstrate all 3 static ``audit_model_invariants`` codes and the clean fixed model."""
    cases = [
        (
            "trap_cap4_mamba11_shared_pcie",
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 262_144,
                "chunked_prefill_size": 8192,
                "max_running_requests": 4,
                "max_mamba_cache_size": 11,
                "spec_regime": "anchor_prefix",
                "regime": "cold",
            },
            True,
            None,
        ),
        (
            "trap_naive_slots_per_req_1",
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 262_144,
                "chunked_prefill_size": 4096,
                "max_running_requests": 2,
                "max_mamba_cache_size": 11,
                "spec_regime": "anchor_prefix",
                "regime": "cold",
            },
            True,
            1,
        ),
        (
            "trap_disjoint_pcie_mt524k",
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 524_288,
                "chunked_prefill_size": 8192,
                "max_running_requests": 2,
                "max_mamba_cache_size": 11,
                "spec_regime": "anchor_prefix",
                "regime": "cold",
            },
            False,
            None,
        ),
        (
            "fixed_cap4_mamba21_shared_pcie",
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 262_144,
                "chunked_prefill_size": 8192,
                "max_running_requests": 4,
                "max_mamba_cache_size": 21,
                "spec_regime": "anchor_prefix",
                "regime": "cold",
            },
            True,
            None,
        ),
    ]
    out: dict[str, Any] = {}
    for name, cfg, shared, spr_ovr in cases:
        mem = evaluate_config_memory(cfg, cal)
        doc = _build_base_model_doc(
            cfg,
            mem,
            ALL_REQUESTS,
            arrival_times_ns=[0] * len(ALL_REQUESTS),
            shared_pcie=shared,
            slots_per_req_override=spr_ovr,
        )
        warns = audit_model_invariants(doc)
        out[name] = {
            "warning_count": len(warns),
            "codes": [w["code"] for w in warns],
            "warnings": warns,
        }
    return out


def run_shared_vs_disjoint_pcie_ablation(cal: dict[str, Any]) -> dict[str, Any]:
    """Quantify shared ``pcie_bus`` write-through D2H vs PLE/spill contention impact."""
    registry = components()
    targets = (
        (
            "dflash_c4096_cap2_mamba11",
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 262_144,
                "chunked_prefill_size": 4096,
                "max_running_requests": 2,
                "max_mamba_cache_size": 11,
                "max_consecutive_prefill_steps": 0,
                "spec_regime": "anchor_prefix",
                "regime": "cold",
            },
        ),
        (
            "trap_dflash_mt524k_c8192_cap2_cold",
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 524_288,
                "chunked_prefill_size": 8192,
                "max_running_requests": 2,
                "max_mamba_cache_size": 11,
                "max_consecutive_prefill_steps": 0,
                "spec_regime": "anchor_prefix",
                "regime": "cold",
            },
        ),
    )
    out: dict[str, Any] = {}
    for name, cfg in targets:
        m_shared, _, _ = build_two_phase_model(cfg, cal, shared_pcie=True)
        m_disjoint, _, _ = build_two_phase_model(cfg, cal, shared_pcie=False)
        r_shared = _extract_full_details(
            _run_detailed(m_shared, registry, scheduler=HeapScheduler), cfg, cal
        )
        r_disjoint = _extract_full_details(
            _run_detailed(m_disjoint, registry, scheduler=HeapScheduler), cfg, cal
        )
        out[name] = {
            "shared_pcie_round_wall_ms": r_shared["round_wall_ms"],
            "disjoint_pcie_round_wall_ms": r_disjoint["round_wall_ms"],
            "contention_delta_ms": round(r_shared["round_wall_ms"] - r_disjoint["round_wall_ms"], 3),
            "shared_phase2_makespan_ms": r_shared["phase2_makespan_ms"],
            "disjoint_phase2_makespan_ms": r_disjoint["phase2_makespan_ms"],
            "disjoint_audit_codes": [w["code"] for w in audit_model_invariants(m_disjoint.document)],
            "shared_audit_codes": [w["code"] for w in audit_model_invariants(m_shared.document)],
        }
    return out


def verify_heap_simpy_parity(model: Model, label: str) -> dict[str, Any]:
    """Assert exact ``HeapScheduler == SimPyScheduler`` time and actor-report parity."""
    registry = components()
    h = _run_detailed(model, registry, scheduler=HeapScheduler)
    s = _run_detailed(model, registry, scheduler=SimPyScheduler)
    if h["result"].now != s["result"].now:
        raise AssertionError(f"{label}: Heap/SimPy now mismatch: {h['result'].now} vs {s['result'].now}")
    if h["report"]["actor_reports"] != s["report"]["actor_reports"]:
        raise AssertionError(f"{label}: Heap/SimPy actor_reports mismatch")
    return {
        "label": label,
        "model_sha256": model.sha256,
        "sim_end_ns": str(h["result"].now),
        "exact_parity": True,
    }


def run_study() -> dict[str, Any]:
    """Execute full blind What-If study, sensitivity envelopes, parity checks, and freeze JSON."""
    cal = derive_stack_calibration()
    anchor_val = validate_single_stream_anchors(cal)
    audit_showcase = run_invariant_audit_showcase(cal)
    pcie_ablation = run_shared_vs_disjoint_pcie_ablation(cal)

    # Check mt=131,072 KV feasibility explicitly before sandbox run
    mt131k_max_req_tokens = max(r["prompt_tokens"] + r["output_tokens"] for r in ALL_REQUESTS)
    mt131k_infeasibility = {
        "config_id": "trap_dflash_mt131k_c4096_cap2",
        "max_total_tokens": 131_072,
        "max_single_request_tokens": mt131k_max_req_tokens,
        "deficit_tokens": mt131k_max_req_tokens - 131_072,
        "memory": evaluate_config_memory(
            {
                "spec_mode": "dflash2",
                "max_total_tokens": 131_072,
                "chunked_prefill_size": 4096,
                "max_running_requests": 2,
                "max_mamba_cache_size": 11,
                "regime": "cold",
            },
            cal,
        ),
        "verdict": (
            "INFEASIBLE (KV pool capacity): warm_128k_c requires 135,168 prompt + 128 output = "
            "135,296 tokens (2,114 pages), exceeding max_total_tokens=131,072 (2,048 pages)."
        ),
    }

    # Build WhatIfSandbox
    base_cfg: dict[str, Any] = {
        "spec_mode": "ar",
        "max_total_tokens": 262_144,
        "chunked_prefill_size": 2048,
        "max_running_requests": 1,
        "max_mamba_cache_size": 11,
        "max_consecutive_prefill_steps": 0,
        "spec_regime": "anchor_prefix",
        "regime": "cold",
    }

    built_cache: dict[str, tuple[Model, dict[str, Any]]] = {}

    def _build_fn(cfg: dict[str, Any]) -> Model:
        model, mem, _ = build_two_phase_model(cfg, cal, shared_pcie=True)
        built_cache[model.sha256] = (model, mem)
        return model

    def _extract_metrics(artifacts: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
        det = _extract_full_details(artifacts, cfg, cal)
        return {
            "round_wall_ms": det["round_wall_ms"],
            "phase2_makespan_ms": det["phase2_makespan_ms"],
            "mean_tpot_ms": det["mean_tpot_ms"],
            "p95_ttft_ms": det["p95_ttft_ms"],
            "kv_feasible": det["kv_feasible"],
            "no_sustained_spill": det["no_sustained_spill"],
        }

    sandbox = WhatIfSandbox(
        study_id=STUDY_ID,
        build_fn=_build_fn,
        base_config=base_cfg,
        extract_metrics=_extract_metrics,
        objectives=OBJECTIVES,
        constraints=CONSTRAINTS,
        evidence_tier="single_stream_cap1_anchored_blind_extrapolation",
        verify_simpy=False,
    )

    trial_details: dict[str, dict[str, Any]] = {}
    registry = components()

    def _record_detail(tid: str, cfg: dict[str, Any], model_sha: str) -> None:
        model, _ = built_cache[model_sha]
        art = _run_detailed(model, registry, scheduler=HeapScheduler)
        det = _extract_full_details(art, cfg, cal)
        det["model_sha256"] = model_sha
        det["invariant_warnings"] = audit_model_invariants(model.document)
        det["config"] = copy.deepcopy(cfg)
        trial_details[tid] = det

    # Round 1: AR baseline & chunk/cap scaling
    rec = sandbox.run_baseline(
        trial_id="baseline_ar_mt262k_c2048_cap1",
        label="AR Baseline (mt=262K, chunk=2048, cap=1, mamba=11)",
        hypothesis="Single-stream autoregressive baseline anchored at cap=1.",
        verify_simpy=True,
    )
    _record_detail("baseline_ar_mt262k_c2048_cap1", base_cfg, rec["model_sha256"])

    r1_specs = [
        (
            "ar_mt262k_c4096_cap1",
            "baseline_ar_mt262k_c2048_cap1",
            {"chunked_prefill_size": 4096},
            "AR chunk=4096 halves prefill step count and host overhead.",
        ),
        (
            "ar_mt262k_c4096_cap4",
            "ar_mt262k_c4096_cap1",
            {"max_running_requests": 4},
            "AR slots_per_req=1 allows full cap=4 under default mamba=11 with SAFE VRAM.",
        ),
        (
            "ar_mt262k_c8192_cap4",
            "ar_mt262k_c4096_cap4",
            {"chunked_prefill_size": 8192},
            "AR stays SAFE even at chunk=8192, cap=4 (27,756 MiB peak).",
        ),
    ]
    for tid, parent, chg, hyp in r1_specs:
        r = sandbox.try_changes(tid, changes=chg, parent=parent, hypothesis=hyp)
        _record_detail(tid, sandbox._configs[tid], r["model_sha256"])

    # Round 2: DFlash2 speculative decoding + silent mamba=11 cap trap
    r2_specs = [
        (
            "dflash_c4096_cap1",
            "ar_mt262k_c4096_cap1",
            {"spec_mode": "dflash2"},
            "Enable DFlash2 speculative decoding (cap=1, matches single-stream anchor).",
        ),
        (
            "dflash_c2048_cap2_mamba11",
            "dflash_c4096_cap1",
            {"chunked_prefill_size": 2048, "max_running_requests": 2},
            "DFlash2 cap=2 with small chunk=2048 keeps peak VRAM under V_soft (28,497 MiB).",
        ),
        (
            "dflash_c4096_cap2_mamba11",
            "dflash_c4096_cap1",
            {"max_running_requests": 2},
            "DFlash2 cap=2, chunk=4096 stays under V_soft (28,925 MiB, zero cold spill).",
        ),
        (
            "dflash_c8192_cap2_mamba11",
            "dflash_c4096_cap2_mamba11",
            {"chunked_prefill_size": 8192},
            "Test chunk=8192 at cap=2: crosses V_soft (29,782 MiB, f_cold=0.252).",
        ),
        (
            "dflash_c8192_cap4_mamba11",
            "dflash_c8192_cap2_mamba11",
            {"max_running_requests": 4},
            "Request cap=4 under default mamba=11: expect audit_model_invariants to catch eff_cap=2.",
        ),
    ]
    for tid, parent, chg, hyp in r2_specs:
        r = sandbox.try_changes(tid, changes=chg, parent=parent, hypothesis=hyp)
        _record_detail(tid, sandbox._configs[tid], r["model_sha256"])

    # Round 3: Autonomous branch raising max_mamba_cache_size 11 -> 21 to unlock eff_cap=4
    r3_specs = [
        (
            "dflash_c8192_cap4_mamba21",
            "dflash_c8192_cap4_mamba11",
            {"max_mamba_cache_size": 21},
            "Fix state_pool_caps_concurrency by raising mamba 11->21; check +1,020 MiB VRAM tax.",
        ),
        (
            "dflash_c4096_cap4_mamba21",
            "dflash_c8192_cap4_mamba21",
            {"chunked_prefill_size": 4096},
            "Cut chunk 8192->4096 at cap=4, mamba=21 to halve working-set pressure.",
        ),
        (
            "dflash_c2048_cap4_mamba21",
            "dflash_c4096_cap4_mamba21",
            {"chunked_prefill_size": 2048},
            "Cut chunk 4096->2048 at cap=4, mamba=21 to drop BELOW V_soft (29,277 MiB, f_cold=0!).",
        ),
    ]
    for tid, parent, chg, hyp in r3_specs:
        r = sandbox.try_changes(tid, changes=chg, parent=parent, hypothesis=hyp)
        _record_detail(tid, sandbox._configs[tid], r["model_sha256"])

    # Round 4: Interleaving decode steps (max_consecutive_prefill_steps = 1 / 2)
    r4_specs = [
        (
            "dflash_c2048_cap4_mamba21_mcps1",
            "dflash_c2048_cap4_mamba21",
            {"max_consecutive_prefill_steps": 1},
            "Cap consecutive prefill steps to 1 on zero-spill cap=4, mamba=21.",
        ),
        (
            "dflash_c2048_cap4_mamba21_mcps2",
            "dflash_c2048_cap4_mamba21",
            {"max_consecutive_prefill_steps": 2},
            "Cap consecutive prefill steps to 2 on zero-spill cap=4, mamba=21.",
        ),
        (
            "dflash_c4096_cap2_mamba11_mcps1",
            "dflash_c4096_cap2_mamba11",
            {"max_consecutive_prefill_steps": 1},
            "Cap consecutive prefill steps to 1 on zero-spill cap=2, mamba=11.",
        ),
        (
            "dflash_c4096_cap2_mamba11_mcps2",
            "dflash_c4096_cap2_mamba11",
            {"max_consecutive_prefill_steps": 2},
            "Cap consecutive prefill steps to 2 on zero-spill cap=2, mamba=11.",
        ),
        (
            "dflash_c4096_cap4_mamba21_mcps1",
            "dflash_c4096_cap4_mamba21",
            {"max_consecutive_prefill_steps": 1},
            "Cap consecutive prefill steps to 1 on cap=4, mamba=21, chunk=4096.",
        ),
    ]
    for tid, parent, chg, hyp in r4_specs:
        r = sandbox.try_changes(tid, changes=chg, parent=parent, hypothesis=hyp)
        _record_detail(tid, sandbox._configs[tid], r["model_sha256"])

    # Round 5: mt=524K trap (BOTH cold-transient AND steady-state)
    r5_specs = [
        (
            "trap_dflash_mt524k_c8192_cap2",
            "dflash_c8192_cap2_mamba11",
            {"max_total_tokens": 524_288, "regime": "cold"},
            "mt=524K cold transient: idle=29,573 MiB > V_soft, peak=31,302 MiB (f_cold=1.000).",
        ),
        (
            "trap_dflash_mt524k_c8192_cap2_steady",
            "trap_dflash_mt524k_c8192_cap2",
            {"regime": "steady"},
            "mt=524K steady-state (steady_retention_bps=0 optimistic resident lower bound).",
        ),
        (
            "dflash_c8192_cap4_mamba21_steady",
            "dflash_c8192_cap4_mamba21",
            {"regime": "steady"},
            "mamba=21, chunk=8192, cap=4 steady-state (if cold spike resolves once resident).",
        ),
    ]
    for tid, parent, chg, hyp in r5_specs:
        r = sandbox.try_changes(tid, changes=chg, parent=parent, hypothesis=hyp)
        _record_detail(tid, sandbox._configs[tid], r["model_sha256"])

    # Sensitivity envelopes on key frozen configs: anchor_prefix, H_mid (2.50), H_high (5.44)
    key_frozen_ids = [
        "baseline_ar_mt262k_c2048_cap1",
        "dflash_c8192_cap4_mamba11",
        "dflash_c4096_cap1",
        "trap_dflash_mt524k_c8192_cap2",
        "trap_dflash_mt524k_c8192_cap2_steady",
        "dflash_c8192_cap4_mamba21",
        "dflash_c8192_cap4_mamba21_steady",
        "dflash_c4096_cap2_mamba11",
        "dflash_c2048_cap4_mamba21",
        "dflash_c2048_cap4_mamba21_mcps1",
        "dflash_c4096_cap4_mamba21",
    ]
    sensitivity_envelopes: dict[str, dict[str, Any]] = {}
    for tid in key_frozen_ids:
        base_tcfg = copy.deepcopy(trial_details[tid]["config"])
        if base_tcfg["spec_mode"] != "dflash2":
            sensitivity_envelopes[tid] = {
                "applicable": False,
                "nominal_round_wall_ms": trial_details[tid]["round_wall_ms"],
                "nominal_phase2_makespan_ms": trial_details[tid]["phase2_makespan_ms"],
                "nominal_mean_tpot_ms": trial_details[tid]["mean_tpot_ms"],
            }
            continue
        env: dict[str, Any] = {}
        for sname in ("anchor_prefix", "H_mid", "H_high"):
            scfg = {**base_tcfg, "spec_regime": sname}
            sm, _, _ = build_two_phase_model(scfg, cal, shared_pcie=True)
            sdet = _extract_full_details(
                _run_detailed(sm, registry, scheduler=HeapScheduler), scfg, cal
            )
            env[sname] = {
                "round_wall_ms": sdet["round_wall_ms"],
                "phase2_makespan_ms": sdet["phase2_makespan_ms"],
                "mean_tpot_ms": sdet["mean_tpot_ms"],
                "p95_ttft_ms": sdet["p95_ttft_ms"],
            }
        sensitivity_envelopes[tid] = {
            "applicable": True,
            "mean_acc_H_mid": round(_expected_acc(H_MID_WEIGHTS), 4),
            "mean_acc_H_high": round(_expected_acc(H_HIGH_WEIGHTS), 4),
            "regimes": env,
            "round_wall_spread_ms": round(
                max(v["round_wall_ms"] for v in env.values())
                - min(v["round_wall_ms"] for v in env.values()),
                3,
            ),
        }

    # Additional steady-state sensitivity at retention_bps=2500 for mt=524K & mamba=21 c8192
    retention_2500_checks: dict[str, Any] = {}
    for tid in ("trap_dflash_mt524k_c8192_cap2_steady", "dflash_c8192_cap4_mamba21_steady"):
        cfg_r = copy.deepcopy(trial_details[tid]["config"])
        cfg_r["steady_retention_bps"] = 2500
        mr, _, _ = build_two_phase_model(cfg_r, cal, shared_pcie=True)
        dr = _extract_full_details(
            _run_detailed(mr, registry, scheduler=HeapScheduler), cfg_r, cal
        )
        retention_2500_checks[tid] = {
            "steady_retention_bps": 2500,
            "active_f_spill": dr["memory"]["active_f_spill"],
            "round_wall_ms": dr["round_wall_ms"],
            "phase2_makespan_ms": dr["phase2_makespan_ms"],
            "mean_tpot_ms": dr["mean_tpot_ms"],
            "p95_ttft_ms": dr["p95_ttft_ms"],
        }

    # Pareto frontier over cold-arrival primary objective set (exclude *_steady duplicates)
    from infrarig.analysis.dse import EvaluationRecord

    cold_records = []
    for tid, det in trial_details.items():
        if tid.endswith("_steady"):
            continue
        cold_records.append(
            EvaluationRecord(
                candidate_id=tid,
                scenario_id="cold_anchor_prefix",
                params=det["config"],
                objectives={
                    "round_wall_ms": det["round_wall_ms"],
                    "phase2_makespan_ms": det["phase2_makespan_ms"],
                    "mean_tpot_ms": det["mean_tpot_ms"],
                    "p95_ttft_ms": det["p95_ttft_ms"],
                },
                constraints={"kv_feasible": True},
                status="feasible",
                model_sha256=det["model_sha256"],
            )
        )
    pareto_result = pareto_frontier(cold_records, OBJECTIVES[:4])
    pareto_ids = [entry["candidate_id"] for entry in pareto_result["front"]]

    # Pick winning zero-spill cold recommendation & overall fastest cold config
    zero_spill_cold = [
        tid
        for tid, det in trial_details.items()
        if not tid.endswith("_steady") and det["memory"]["cold_spill_fraction"] == 0.0
    ]
    best_zero_spill_id = min(zero_spill_cold, key=lambda t: trial_details[t]["round_wall_ms"])
    best_overall_cold_id = min(
        (t for t in trial_details if not t.endswith("_steady")),
        key=lambda t: trial_details[t]["round_wall_ms"],
    )

    # Verify HeapScheduler == SimPyScheduler bit-exact parity on baseline & winners
    parity_checks = []
    for tid in sorted(
        {
            "baseline_ar_mt262k_c2048_cap1",
            best_zero_spill_id,
            "dflash_c8192_cap4_mamba21",
            "dflash_c8192_cap4_mamba11",
            "trap_dflash_mt524k_c8192_cap2",
        }
    ):
        m, _ = built_cache[trial_details[tid]["model_sha256"]]
        parity_checks.append(verify_heap_simpy_parity(m, tid))

    # Build frozen predictions payload
    frozen_predictions = {
        tid: {
            "config": trial_details[tid]["config"],
            "model_sha256": trial_details[tid]["model_sha256"],
            "effective_max_running_requests": trial_details[tid]["memory"]["effective_max_running_requests"],
            "idle_vram_mib": trial_details[tid]["memory"]["idle_vram_mib"],
            "peak_reserved_mib": trial_details[tid]["memory"]["peak_reserved_mib"],
            "active_f_spill": trial_details[tid]["memory"]["active_f_spill"],
            "risk_tier_ret0": trial_details[tid]["memory"]["risk_tier_ret0"],
            "risk_tier_ret25": trial_details[tid]["memory"]["risk_tier_ret25"],
            "round_wall_ms": trial_details[tid]["round_wall_ms"],
            "s0_completed_ms": trial_details[tid]["s0_completed_ms"],
            "phase2_makespan_ms": trial_details[tid]["phase2_makespan_ms"],
            "mean_tpot_ms": trial_details[tid]["mean_tpot_ms"],
            "max_tpot_ms": trial_details[tid]["max_tpot_ms"],
            "p95_ttft_ms": trial_details[tid]["p95_ttft_ms"],
            "peak_active_reqs": trial_details[tid]["peak_active_reqs"],
            "peak_mamba_slots_used": trial_details[tid]["peak_mamba_slots_used"],
            "cache_l1_hits": trial_details[tid]["cache_l1_hits"],
            "cache_matched_pages": trial_details[tid]["cache_matched_pages"],
            "invariant_warning_codes": [w["code"] for w in trial_details[tid]["invariant_warnings"]],
            "per_request": trial_details[tid]["per_request"],
            "sensitivity_envelope": sensitivity_envelopes[tid],
        }
        for tid in key_frozen_ids
    }

    ledger_dict = sandbox.ledger.to_dict()
    payload: dict[str, Any] = {
        "study_id": STUDY_ID,
        "evidence_tier": "blind_pure_cpu_single_stream_cap1_anchored",
        "no_concurrent_live_data_used": True,
        "architecture_derivation": {
            "eff_page_size": cal["eff_page_size"],
            "kv_bytes_per_token": cal["kv_bpt"],
            "linear_state_bytes_per_seq": cal["lin_bps"],
            "total_weight_mib": round(cal["summary"]["total_weight_bytes"] / MIB, 2),
            "calibrated_embed_mib": cal["embed_mib"],
            "calibrated_fixed_rt_mib": cal["fixed_rt_mib"],
            "calibrated_draft_kv_mib": cal["draft_kv_mib"],
            "calibrated_draft_ws_mib": cal["draft_ws_mib"],
            "draft_weight_only_warnings": cal["draft_weight_only_warnings"],
            "recurrent_state_table": cal["recurrent_state_table"],
        },
        "single_stream_anchor_validation": anchor_val,
        "invariant_audit_showcase": audit_showcase,
        "shared_vs_disjoint_pcie_ablation": pcie_ablation,
        "mt131k_infeasibility": mt131k_infeasibility,
        "spec_accept_by_prefix": PREFIX_SPEC_WEIGHTS,
        "recommendations": {
            "best_zero_spill_cold": best_zero_spill_id,
            "best_overall_cold_nominal": best_overall_cold_id,
            "pareto_frontier_cold": pareto_ids,
        },
        "retention_2500_sensitivity": retention_2500_checks,
        "heap_simpy_parity": parity_checks,
        "frozen_predictions": frozen_predictions,
        "all_trial_details": trial_details,
        "whatif_ledger": ledger_dict,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    payload["payload_sha256"] = sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def render_markdown_report(data: dict[str, Any]) -> str:
    """Render concise engineering report from frozen blind What-If JSON."""
    ad = data["architecture_derivation"]
    av = data["single_stream_anchor_validation"]
    ar_s0 = av["ar_S0_cold_128k"]
    rec = data["recommendations"]
    fp = data["frozen_predictions"]
    lines: list[str] = [
        "# Qwen4 Long-Context Blind What-If Optimization Report",
        "",
        f"- **Study ID:** `{data['study_id']}`",
        f"- **Evidence Tier:** `{data['evidence_tier']}` (pure CPU DES; zero concurrent live measurements, zero SSH/GPU)",
        f"- **Payload SHA-256:** `{data['payload_sha256']}`",
        f"- **Heap == SimPy Parity:** ALL {len(data['heap_simpy_parity'])} checked models exact match",
        "",
        "## 1. First-Principles Derivation & Single-Stream Anchor Check",
        "",
        "Derived strictly via `ModelArch.from_hf_config` + `derive_layer_params`:",
        f"- Effective KV page size: `page_size_eff(16) = {ad['eff_page_size']}` tokens/page (`indexer_compress_ratio = 4`)",
        f"- KV bytes/token: `{ad['kv_bytes_per_token']:,}` B/tok (`5,760` NVFP4 main + `320` FP8 indexer)",
        f"- Linear SSM state: `{ad['linear_state_bytes_per_seq'] / MIB:.1f} MiB/slot` (BF16)",
        f"- Target weights: `{ad['total_weight_mib']:,.1f} MiB`",
        f"- Runtime calibration (AR `cap=1` idle `26,027.0 MiB`): embed `{ad['calibrated_embed_mib']:.1f} MiB` + fixed runtime/graph `{ad['calibrated_fixed_rt_mib']:.1f} MiB`",
        f"- Draft calibration (DFlash2 `cap=1` idle `27,813.0 MiB`): weights `753.7 MiB` + draft KV(2048) `{ad['calibrated_draft_kv_mib']:.1f} MiB` + workspace/graph `{ad['calibrated_draft_ws_mib']:.1f} MiB`",
        f"- Logged `intermediate_ssm_state_cache` (`cap=1, mamba=11`): `{ad['recurrent_state_table']['df_m11_cap1']['intermediate_pool_mib']:.1f} MiB` (`{ad['recurrent_state_table']['df_m11_cap1']['intermediate_pool_gib']:.3f} GiB`, matches logged `0.47 GB`)",
        f"- Weight-only `DraftMemorySpec` warning triggered: `{ad['draft_weight_only_warnings']}`",
        "",
        "| Anchor | Metric | Predicted | Measured (`cap=1`) | Error |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| AR `mt=262K, c=2048, cap=1` | `S0_cold_128k` TTFT client | {ar_s0['pred_ttft_client_ms']:.2f} ms | {ar_s0['meas_ttft_client_ms']:.2f} ms | {ar_s0['ttft_rel_err_pct']:+.2f}% |",
        f"| AR `mt=262K, c=2048, cap=1` | `S0_cold_128k` TPOT | {ar_s0['pred_tpot_ms']:.4f} ms | {ar_s0['meas_tpot_ms']:.4f} ms | {ar_s0['tpot_rel_err_pct']:+.2f}% |",
    ]
    for rid, row in av["dflash2_cap1_tpot"].items():
        lines.append(
            f"| DFlash2 `cap=1` | `{rid}` TPOT (`acc={row['spec_accept_length']}`) | {row['pred_tpot_ms']:.4f} ms | {row['meas_tpot_ms']:.4f} ms | {row['rel_err_pct']:+.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Traps Caught *Before* Running Live Benchmarks",
        "",
        "### A. Static Model Invariant Audits (`audit_model_invariants`)",
        "| Case | Warnings | Codes |",
        "| --- | ---: | --- |",
    ])
    for name, row in data["invariant_audit_showcase"].items():
        lines.append(f"| `{name}` | {row['warning_count']} | `{row['codes']}` |")

    lines.extend([
        "",
        "1. **Silent concurrency cap (`state_pool_caps_concurrency`)**: Under default `--max-mamba-cache-size 11` with `slots_per_req = 5`, requesting `max_running_requests = 4` silently caps `eff_cap = floor(11 / 5) = 2`. `dflash_c8192_cap4_mamba11` behaves identically to `dflash_c8192_cap2_mamba11`.",
        "2. **Raising `mamba: 11 -> 21` carries a hidden `+1,020 MiB` VRAM tax**: `RecurrentStateMemorySpec` shows base pool `+300 MiB` (`330 -> 630 MiB`) plus `intermediate_ssm_state_cache` `+720 MiB` vs `cap=1` (`480 -> 1,200 MiB`; `+780 MiB` total vs `cap=2`). At `chunk=8192`, `dflash_c8192_cap4_mamba21` climbs to **`30,562.3 MiB` peak** (`f_cold = 0.703`, **`TRANSIENT_SPILL`**). Shrinking chunk to `2048` (`W_chunk = 444.0 MiB`) drops peak VRAM to **`29,277.0 MiB`** (`f_cold = 0.000`, **`TIGHT_JITTER`**).",
        "3. **`mt=524K` oversubscription cliff (`trap_dflash_mt524k_c8192_cap2`)**: Idle VRAM alone is **`29,573.0 MiB`** (`+226.7 MiB` above `V_soft = 29,346.3 MiB` *before* any prefill arrives!), and active peak hits **`31,302.3 MiB`** (`f_cold = 1.000`, **`+1,303.9 MiB` over `mem_fraction_static = 0.92`**).",
        f"4. **`mt=131K` KV-pool infeasibility**: {data['mt131k_infeasibility']['verdict']}",
        "5. **Shared `pcie_bus` write-through contention**: Unifying `ple_h2d`, `wddm_spill`, and `radix_prefix_cache@1` `evict_link`/`restore_link` onto one `50 B/ns` flow eliminates `disjoint_pcie_links` and exposes real D2H/H2D/spill interference:",
        "",
        "| Config | Shared PCIe Round (ms) | Disjoint PCIe Round (ms) | Contention Delta (ms) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name, row in data["shared_vs_disjoint_pcie_ablation"].items():
        lines.append(
            f"| `{name}` | {row['shared_pcie_round_wall_ms']:.2f} | {row['disjoint_pcie_round_wall_ms']:.2f} | {row['contention_delta_ms']:+.2f} |"
        )

    lines.extend([
        "",
        "## 3. Multi-Round `WhatIfSandbox` Exploration & Frozen Predictions",
        "",
        f"- **Recommended Zero-Spill Cold Winner:** `{rec['best_zero_spill_cold']}`",
        f"- **Fastest Overall Cold (with transient spill risk):** `{rec['best_overall_cold_nominal']}`",
        f"- **Cold Pareto Frontier:** `{rec['pareto_frontier_cold']}`",
        "",
        "| Trial | `eff_cap` | Idle (MiB) | Peak (MiB) | `f_spill` | Risk (`ret=0 / 25%`) | Round (ms) | P2 (ms) | Mean TPOT (ms) | P95 TTFT (ms) | Peak Active |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tid, det in data["all_trial_details"].items():
        m = det["memory"]
        lines.append(
            f"| `{tid}` | {m['effective_max_running_requests']} | {m['idle_vram_mib']:.1f} | "
            f"{m['peak_reserved_mib']:.1f} | {m['active_f_spill']:.3f} | "
            f"`{m['risk_tier_ret0']}` / `{m['risk_tier_ret25']}` | "
            f"{det['round_wall_ms']:.1f} | {det['phase2_makespan_ms']:.1f} | "
            f"{det['mean_tpot_ms']:.3f} | {det['p95_ttft_ms']:.1f} | {det['peak_active_reqs']} |"
        )

    lines.extend([
        "",
        "## 4. Sensitivity Envelopes (`anchor_prefix`, `H_mid=2.50`, `H_high=5.44`)",
        "",
        "| Frozen Config | `anchor_prefix` Round (ms) | `H_mid` Round (ms) | `H_high` Round (ms) | Spread (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for tid, prow in fp.items():
        env = prow["sensitivity_envelope"]
        if not env["applicable"]:
            lines.append(
                f"| `{tid}` | {env['nominal_round_wall_ms']:.1f} (AR) | n/a | n/a | 0.0 |"
            )
            continue
        rg = env["regimes"]
        lines.append(
            f"| `{tid}` | {rg['anchor_prefix']['round_wall_ms']:.1f} | "
            f"{rg['H_mid']['round_wall_ms']:.1f} | {rg['H_high']['round_wall_ms']:.1f} | "
            f"{env['round_wall_spread_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## 5. Steady-State Retention Sensitivity (`steady_retention_bps = 2500`)",
        "",
        "| Steady Trial | `f_spill` (`ret=0.25`) | Round (ms) | P2 (ms) | Mean TPOT (ms) | P95 TTFT (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tid, rrow in data["retention_2500_sensitivity"].items():
        lines.append(
            f"| `{tid}` | {rrow['active_f_spill']:.4f} | {rrow['round_wall_ms']:.1f} | "
            f"{rrow['phase2_makespan_ms']:.1f} | {rrow['mean_tpot_ms']:.3f} | {rrow['p95_ttft_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## 6. Heap == SimPy Bit-Exact Verification",
        "",
        "| Config | `model_sha256` | `sim_end_ns` | Parity |",
        "| --- | --- | --- | --- |",
    ])
    for p in data["heap_simpy_parity"]:
        lines.append(
            f"| `{p['label']}` | `{p['model_sha256'][:12]}...` | `{p['sim_end_ns']}` | `{p['exact_parity']}` |"
        )
    lines.append("")
    lines.append(
        "> **Scope & Boundaries:** All concurrent numbers above are pure-CPU blind predictions "
        "anchored solely to single-stream `cap=1` facts. Zero MFU/MBU fitting, zero live "
        "concurrent runs, and zero holdout files were accessed."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    payload = run_study()
    DATA_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    REPORT_OUT_PATH.write_text(render_markdown_report(payload), encoding="utf-8")

    rec = payload["recommendations"]
    print(f"Wrote: {DATA_OUT_PATH}")
    print(f"Wrote: {REPORT_OUT_PATH}")
    print(f"SHA-256: {payload['payload_sha256']}")
    print(f"Best zero-spill cold: {rec['best_zero_spill_cold']}")
    print(f"Best overall cold:    {rec['best_overall_cold_nominal']}")
    print(f"Pareto cold:          {rec['pareto_frontier_cold']}")
    print(f"Heap==SimPy verified: {len(payload['heap_simpy_parity'])} models")


if __name__ == "__main__":
    main()
