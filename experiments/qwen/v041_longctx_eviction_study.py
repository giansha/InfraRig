"""Freeze, verify, and score the prospective multi-session eviction study (v041-longctx-eviction).

Mathematical Model:
    Evaluates InfraRig's ``v0.4.1`` long-context hierarchical caching stack against
    unmodified ``/opt/qwen4/run_qwen4.sh`` (``Qwen4-35B-A3B-NVFP4`` + ``DFlash2 block-8``)
    across three unseen multi-session KV/SSM/Radix eviction scenarios using pure-CPU DES:

    1. **First-Principles Derived Architecture & Cache Geometry (``ModelArch`` + ``derive_layer_params``):**
       - Compressed-QSA page alignment:
         ``page_size = arch.effective_kv_page_size(16) = 16 * 4 = 64`` tokens/page.
       - Per-token KV payload (10 full QSA layers):
         ``kv_bpt = 10 * 2 * 2 * 256 * (9/16) = 5,760`` B/tok (``fp4_e4m3_block16`` main KV)
         ``+ idx_bpt = 10 * 1 * 128 * 1 / 4 = 320`` B/tok (compressed ``fp8_e4m3`` QSA indexer KV)
         ``= 6,080`` B/tok total.
       - Per-session recurrent state payload (30 Gated DeltaNet layers, BF16):
         ``aux_state_bytes_per_entry = 30 * 32 * 128 * 128 * 2 = 31,457,280`` B (``30 MiB``).
       - Tiered pools: GPU L1 ``l1_pool = 8,192`` pages (``524,288`` tokens), Host L2
         ``l2_pool = 18,455`` pages (``1,181,120`` tokens), GPU SSM ``mamba_pool = 11`` slots.
       - PCIe links (``pcie_h2d``, ``pcie_d2h``) swept over the no-prior physical range
         ``BW in {10, 12, 24}`` B/ns (central ``12`` B/ns), with ``restore_overhead_ns = 5,000`` ns
         and ``evict_overhead_ns = 0`` ns.
       - Compute/host topology: canonical ``v0.3B`` ``command_ring_buffer@1`` (``D = 4``,
         ``sync_blocking = True``, Vidur host constants verbatim; legacy ``15 ms`` launch removed),
         ``spec_serving_batcher@1`` (``chunk = 2,048``, ``max_num_seqs = 1``, ``allow_mixed_batch = False``,
         ``H_mid_accept`` with ``E[accept] = 2.50``), and ``gqa_attention_op@1`` on
         ``forward/attn_indexer`` with ``topk_select_budget = 2,048``.

    2. **Three Unseen Multi-Session Eviction Scenarios (All prompts exact multiples of 64 tok):**
       - **Scenario A (``evict_a_l1_kv_overflow`` — L1 KV Pool Overflow & L2 HiCache Restore):**
         * ``a1_onehit_evict``: ``A0..A4`` (5 x ``131,072`` tok, ``out=32``; total ``655,360 > 524,288``)
           followed by ``A0_revisit`` (``133,120`` tok, ``out=32``).
         * ``a2_twohit_l2_restore``: ``A0`` (``131,072``, ``out=32``) -> ``A0_touch`` (``131,136``,
           ``out=16``) -> ``A1..A4`` (4 x ``131,072``, ``out=32``) -> ``A0_revisit`` (``133,120``,
           ``out=32``) -> ``A4_control`` (``133,120``, ``out=32``).
         * Competing HiCache admission hypotheses on ``radix_prefix_cache@1``:
           ``H_wt_min1`` (``write_policy="write_through", write_through_min_hits=1,
           write_through_async=True``) vs ``H_wb_all`` (``write_policy="write_back"``).
       - **Scenario B (``evict_b_mamba_state_slots`` — SSM Slot Eviction Before KV Fills):**
         * ``B0..B12`` (13 x ``32,768`` tok, ``out=32``; total KV ``425,984 < 524,288``, 0 KV eviction,
           ``13 > 11`` SSM slots) -> ``B0_revisit`` (``34,816``, ``out=32``) -> ``B12_control``
           (``34,816``, ``out=32``).
         * Competing SSM hypotheses on ``radix_prefix_cache@1`` (under ``H_wt_min1``):
           ``H_ssm_hard_evict`` (``aux_state_capacity = 11``) vs ``H_ssm_host_backup``
           (``aux_state_capacity = 0``; also reports analytical ``+aux_state_bytes_per_entry / BW
           + restore_overhead_ns`` Host-Mamba-only H2D restore latency addendum).
       - **Scenario C (``evict_c_forking_prefix_tree`` — Shared Root + 4 Forked Branches):**
         * Shared ``128K`` root ``"repo#2048"`` (``131,072`` tok = ``2,048`` pages) with 4 forked
           ``+112K`` leaves ``"repo#2048/f{0..3}#1792"`` (each ``245,760`` tok, ``out=32``;
           total tree ``589,824 > 524,288`` tok), followed by ``f0_revisit`` (``247,808``, ``out=32``)
           and ``f3_control`` (``247,808``, ``out=32``).
         * Compares ``radix_prefix_cache@1`` (``H_wt_min1`` partial L1 root hit ``131,072`` vs
           ``H_wb_all`` L1 root + L2 leaf restore ``245,760``) against legacy flat-key
           ``prefix_cache@1`` (``0`` cached tokens on ``f0_revisit``).

    3. **Falsification Scoring & Dual-Backend Verification:**
       - ``--verify`` validates canonical LF-normalized SHA-256 hashes of both the frozen JSON and
         the protocol markdown, plus bit-identical ``HeapScheduler`` vs ``SimPyScheduler`` parity
         on Scenarios A (``a1_onehit_evict`` + ``a2_twohit_l2_restore``), B, and C.
       - ``--score`` evaluates live observed JSONL medians against frozen predictions and outputs
         pre-registered hypothesis verdicts for (1) ``H_wt_min1`` vs ``H_wb_all``,
         (2) ``H_ssm_hard_evict`` vs ``H_ssm_host_backup``, and (3) ``radix_prefix_cache@1`` vs
         flat ``prefix_cache@1``.

Reference(s):
    - ``infrarig/components/device/radix_cache.py`` (``radix_prefix_cache@1``).
    - ``infrarig/components/device/tiered_cache.py`` (``prefix_cache@1``, ``tiered_cache@1``).
    - ``infrarig/components/operators/attention.py`` (``gqa_attention_op@1`` with
      ``topk_select_budget``).
    - ``infrarig/library/arch.py`` (``ModelArch.effective_kv_page_size``,
      ``derive_layer_params``, ``indexer_kv_bytes_per_token``, ``linear_state_bytes_per_seq``).
    - ``experiments/qwen/v04_longctx_agent_study.py`` (canonical ``v0.3B`` host backpressure and
      ``H_mid_accept`` baseline; unmodified read-only import).
    - ``experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md`` (prior RTX 5090 D live observations of
      compressed-QSA ``page_size = 64``, ``6,080 B/tok`` + ``30 MiB`` HiCache traffic).

Applicability:
    Pure-CPU prospective freeze, dual-backend ``SimPyScheduler`` parity check, and post-reveal
    falsification scoring for multi-session long-context eviction on RTX 5090 D WSL2 SGLang.

Simplifications & Omissions:
    - Requests are dispatched sequentially with a deterministic inter-session gap (``30 s``) so
      every session completes before the next arrives (strictly asserted); concurrent multi-session
      batching contention is out of scope for this eviction study.
    - ``ttft_ms`` and ``total_ms`` measure server-side latency from ``sched.arrive`` (matching
      ``v04_longctx_agent_study.py``); client-side HTTP JSON ``input_ids`` parsing overhead is
      excluded from the frozen DES model.
    - Under ``H_wt_min1`` on ``a2_twohit_l2_restore``, ``A0_touch`` upgrades shared ``node_meta``
      from ``2,048`` to ``2,049`` pages after the initial ``write_through`` launches, so
      ``radix_prefix_cache@1`` bills ``2,049`` pages + ``30 MiB`` on restore while returning
      ``2,048`` L2-resident pages (``+1`` page = ``+0.032 ms`` at ``12 B/ns``).
    - Under ``H_ssm_host_backup`` on Scenario B, ``radix_prefix_cache@1`` skips H2D transfer when
      KV remains resident in L1; the study therefore reports both the raw DES TTFT and an explicit
      analytical ``+30 MiB / BW + 5 us`` Host-Mamba-restore addendum.
    - PCIe bandwidth sweeps are deterministic physical-domain sensitivity envelopes, NOT
      calibrated probability intervals or Bayesian posteriors.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from infrarig import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import components
from infrarig.library.arch import ModelArch, derive_layer_params
from infrarig.library.hardware import GPU
from infrarig.library.quant import BF16, FP8, NVFP4, QuantPolicy, QuantRule

from . import prefill_8192_diagnosis as m2a
from . import v04_longctx_agent_study as v04

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "V041_LONGCTX_EVICTION_PROTOCOL.md"
FROZEN_PATH = ROOT / "v041_longctx_eviction_frozen.json"
DEFAULT_OBS_PATH = ROOT / "data" / "v041_longctx_eviction_observed.jsonl"

STUDY_ID = "v041-longctx-eviction"
RUN_QWEN4_SH_SHA256 = v04.RUN_QWEN4_SH_SHA256

BASE_PAGE_SIZE = 16
CONTEXT_LENGTH = 524_288
MAX_TOTAL_TOKENS = 524_288
L2_TOTAL_TOKENS = 1_181_120
CHUNKED_PREFILL_SIZE = 2048
MAMBA_CACHE_SLOTS = 11
TOPK_SELECT_BUDGET = 2048
RESTORE_OVERHEAD_NS = 5_000
EVICT_OVERHEAD_NS = 0
INTER_SESSION_GAP_NS = 30_000_000_000  # 30 s strict sequential isolation

PCIE_BW_SWEEP: tuple[int, ...] = (10, 12, 24)
PCIE_BW_CENTRAL = 12

# Pre-registered acceptance hypothesis (H_mid_accept, E[accept] = 2.5000).
SPEC_ACCEPT_WEIGHTS: list[int] = list(v04.ACCEPT_HYPOTHESES["H_mid_accept"]["weights"])


def derive_qwen4_stack_params() -> dict[str, Any]:
    """Derive exact Qwen4-35B-A3B-NVFP4 page size, KV+indexer B/tok, and SSM bytes via v0.4.1."""
    gpu = GPU(
        compute=209_500,
        memory=1_792,
        compute_rates={"fp8": 419_000, "fp4": 1_187_500},
        memory_bytes=int(m2a.VRAM_TOTAL_MIB) * 1_048_576,
        copy_bw=50,
    )
    arch = ModelArch(
        hidden_size=2048,
        num_layers=40,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248_320,
        full_attn_layers=10,
        linear_attn_layers=30,
        linear_num_k_heads=16,
        linear_num_v_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel=4,
        linear_chunk_size=64,
        num_experts=256,
        top_k=8,
        moe_intermediate_size=512,
        shared_intermediate_size=512,
        mlp_matrices=3,
        attn_q_gate=True,
        attn_kv_budget=2048,
        indexer_num_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    quant = QuantPolicy(
        weight=BF16,
        activation=BF16,
        kv_cache=NVFP4,
        recurrent_state=BF16,
        overrides={
            "moe_ffn": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
            "attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8"),
        },
    )
    summary = derive_layer_params(arch, gpu, quant)["summary"]
    page_size = arch.effective_kv_page_size(BASE_PAGE_SIZE)
    kv_bpt = int(summary["kv_bytes_per_token"])
    idx_bpt = int(summary["indexer_kv_bytes_per_token"])
    total_bpt = kv_bpt + idx_bpt
    ssm_bytes = int(summary["linear_state_bytes_per_seq"])
    if page_size != 64:
        raise RuntimeError(f"expected effective_kv_page_size(16) == 64, got {page_size}")
    if kv_bpt != 5760 or idx_bpt != 320 or total_bpt != 6080:
        raise RuntimeError(
            f"unexpected KV bytes/tok: main={kv_bpt}, indexer={idx_bpt}, total={total_bpt}"
        )
    if ssm_bytes != 31_457_280:
        raise RuntimeError(f"unexpected linear_state_bytes_per_seq: {ssm_bytes}")
    return {
        "base_page_size": BASE_PAGE_SIZE,
        "effective_page_size": page_size,
        "indexer_compress_ratio": arch.indexer_compress_ratio,
        "full_attn_layers": arch.full_attn_layers,
        "linear_attn_layers": arch.linear_attn_layers,
        "kv_bytes_per_token_main_fp4": kv_bpt,
        "indexer_kv_bytes_per_token_fp8": idx_bpt,
        "total_kv_bytes_per_token": total_bpt,
        "aux_state_bytes_per_entry_bf16": ssm_bytes,
        "aux_state_mib": round(ssm_bytes / 1_048_576, 4),
        "l1_pool_tokens": MAX_TOTAL_TOKENS,
        "l1_pool_pages": MAX_TOTAL_TOKENS // page_size,
        "l2_pool_tokens": L2_TOTAL_TOKENS,
        "l2_pool_pages": L2_TOTAL_TOKENS // page_size,
        "mamba_cache_slots": MAMBA_CACHE_SLOTS,
        "chunked_prefill_size": CHUNKED_PREFILL_SIZE,
        "topk_select_budget": TOPK_SELECT_BUDGET,
        "pcie_bw_sweep_b_per_ns": list(PCIE_BW_SWEEP),
        "pcie_bw_central_b_per_ns": PCIE_BW_CENTRAL,
        "restore_overhead_ns": RESTORE_OVERHEAD_NS,
        "evict_overhead_ns": EVICT_OVERHEAD_NS,
        "spec_accept_hypothesis": "H_mid_accept",
        "spec_accept_mean_theoretical": round(v04._mean_accept_length(SPEC_ACCEPT_WEIGHTS), 4),
    }


DERIVED = derive_qwen4_stack_params()
PAGE_SIZE: int = DERIVED["effective_page_size"]
L1_POOL_PAGES: int = DERIVED["l1_pool_pages"]
L2_POOL_PAGES: int = DERIVED["l2_pool_pages"]
TOTAL_KV_BPT: int = DERIVED["total_kv_bytes_per_token"]
AUX_STATE_BYTES: int = DERIVED["aux_state_bytes_per_entry_bf16"]


def _build_scenarios() -> dict[str, dict[str, Any]]:
    """Define the three unseen multi-session eviction scenarios (all prompts % 64 == 0)."""
    a1_reqs = [
        {"request_id": f"A{i}", "prompt_tokens": 131_072, "output_tokens": 32, "prefix_key": f"A{i}", "role": "filler"}
        for i in range(5)
    ] + [
        {"request_id": "A0_revisit", "prompt_tokens": 133_120, "output_tokens": 32, "prefix_key": "A0", "role": "probe"}
    ]
    a2_reqs = [
        {"request_id": "A0", "prompt_tokens": 131_072, "output_tokens": 32, "prefix_key": "A0", "role": "seed"},
        {"request_id": "A0_touch", "prompt_tokens": 131_136, "output_tokens": 16, "prefix_key": "A0", "role": "touch"},
    ] + [
        {"request_id": f"A{i}", "prompt_tokens": 131_072, "output_tokens": 32, "prefix_key": f"A{i}", "role": "filler"}
        for i in range(1, 5)
    ] + [
        {"request_id": "A0_revisit", "prompt_tokens": 133_120, "output_tokens": 32, "prefix_key": "A0", "role": "probe"},
        {"request_id": "A4_control", "prompt_tokens": 133_120, "output_tokens": 32, "prefix_key": "A4", "role": "control"},
    ]
    b_reqs = [
        {"request_id": f"B{i}", "prompt_tokens": 32_768, "output_tokens": 32, "prefix_key": f"B{i}", "role": "filler"}
        for i in range(13)
    ] + [
        {"request_id": "B0_revisit", "prompt_tokens": 34_816, "output_tokens": 32, "prefix_key": "B0", "role": "probe"},
        {"request_id": "B12_control", "prompt_tokens": 34_816, "output_tokens": 32, "prefix_key": "B12", "role": "control"},
    ]
    c_reqs = [
        {
            "request_id": f"f{i}",
            "prompt_tokens": 245_760,
            "output_tokens": 32,
            "prefix_key": f"repo#2048/f{i}#1792",
            "role": "branch",
        }
        for i in range(4)
    ] + [
        {
            "request_id": "f0_revisit",
            "prompt_tokens": 247_808,
            "output_tokens": 32,
            "prefix_key": "repo#2048/f0#1792",
            "role": "probe",
        },
        {
            "request_id": "f3_control",
            "prompt_tokens": 247_808,
            "output_tokens": 32,
            "prefix_key": "repo#2048/f3#1792",
            "role": "control",
        },
    ]

    scenarios = {
        "a1_onehit_evict": {
            "group": "evict_a_l1_kv_overflow",
            "description": "5 distinct 128K sessions (655,360 > 524,288 tok) evict A0, then revisit A0+2K.",
            "probe_ids": ["A0_revisit"],
            "control_ids": [],
            "requests": a1_reqs,
            "hypotheses": ["H_wt_min1", "H_wb_all"],
        },
        "a2_twohit_l2_restore": {
            "group": "evict_a_l1_kv_overflow",
            "description": "A0 seeded and touched (+64 tok), evicted by A1..A4, then revisit A0+2K and control A4+2K.",
            "probe_ids": ["A0_revisit"],
            "control_ids": ["A4_control"],
            "requests": a2_reqs,
            "hypotheses": ["H_wt_min1", "H_wb_all"],
        },
        "evict_b_mamba_state_slots": {
            "group": "evict_b_mamba_state_slots",
            "description": "13 distinct 32K sessions (425,984 < 524,288 KV, 13 > 11 SSM slots), revisit B0+2K and control B12+2K.",
            "probe_ids": ["B0_revisit"],
            "control_ids": ["B12_control"],
            "requests": b_reqs,
            "hypotheses": ["H_ssm_hard_evict", "H_ssm_host_backup"],
        },
        "evict_c_forking_prefix_tree": {
            "group": "evict_c_forking_prefix_tree",
            "description": "Shared 128K root + 4 forked +112K branches (589,824 > 524,288 tok), revisit f0+2K and control f3+2K.",
            "probe_ids": ["f0_revisit"],
            "control_ids": ["f3_control"],
            "requests": c_reqs,
            "hypotheses": ["radix_H_wt_min1", "radix_H_wb_all", "flat_prefix_cache"],
        },
    }
    for sid, spec in scenarios.items():
        for req in spec["requests"]:
            if req["prompt_tokens"] % PAGE_SIZE != 0:
                raise RuntimeError(
                    f"{sid}/{req['request_id']}: prompt_tokens={req['prompt_tokens']} not multiple of {PAGE_SIZE}"
                )
    return scenarios


SCENARIOS = _build_scenarios()


def _hypothesis_configs() -> dict[str, dict[str, Any]]:
    wt_min1 = {
        "write_policy": "write_through",
        "restore_overhead_ns": RESTORE_OVERHEAD_NS,
        "evict_overhead_ns": EVICT_OVERHEAD_NS,
        "write_through_min_hits": 1,
        "write_through_async": True,
        "aux_state_bytes_per_entry": AUX_STATE_BYTES,
    }
    wb_all = {
        "write_policy": "write_back",
        "restore_overhead_ns": RESTORE_OVERHEAD_NS,
        "evict_overhead_ns": EVICT_OVERHEAD_NS,
        "aux_state_bytes_per_entry": AUX_STATE_BYTES,
    }
    return {
        "H_wt_min1": {"cache_type": "radix_prefix_cache@1", "params": dict(wt_min1)},
        "H_wb_all": {"cache_type": "radix_prefix_cache@1", "params": dict(wb_all)},
        "H_ssm_hard_evict": {
            "cache_type": "radix_prefix_cache@1",
            "params": {**wt_min1, "aux_state_capacity": MAMBA_CACHE_SLOTS},
        },
        "H_ssm_host_backup": {
            "cache_type": "radix_prefix_cache@1",
            "params": {**wt_min1, "aux_state_capacity": 0},
        },
        "radix_H_wt_min1": {"cache_type": "radix_prefix_cache@1", "params": dict(wt_min1)},
        "radix_H_wb_all": {"cache_type": "radix_prefix_cache@1", "params": dict(wb_all)},
        "flat_prefix_cache": {"cache_type": "prefix_cache@1", "params": {}},
    }


HYPOTHESES = _hypothesis_configs()

SIMPY_PARITY_TARGETS: tuple[tuple[str, str], ...] = (
    ("a1_onehit_evict", "H_wt_min1"),
    ("a2_twohit_l2_restore", "H_wt_min1"),
    ("evict_b_mamba_state_slots", "H_ssm_hard_evict"),
    ("evict_c_forking_prefix_tree", "radix_H_wt_min1"),
    ("evict_c_forking_prefix_tree", "radix_H_wb_all"),
    ("evict_c_forking_prefix_tree", "flat_prefix_cache"),
)


def _sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _digest_payload(payload: Any) -> str:
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _ns_to_ms(val: int | Fraction) -> float:
    return float(Fraction(val) / Fraction(1_000_000))


def _build_eviction_doc(
    *,
    scenario_id: str,
    hypothesis_id: str,
    pcie_bw_b_per_ns: int = PCIE_BW_CENTRAL,
    topk_select_budget: int = TOPK_SELECT_BUDGET,
    requests_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build pure-catalog Schema v1 Model document for one eviction scenario and hypothesis."""
    spec = SCENARIOS[scenario_id]
    hcfg = HYPOTHESES[hypothesis_id]
    reqs = spec["requests"] if requests_override is None else requests_override
    inputs = [
        {
            "at_ns": i * INTER_SESSION_GAP_NS,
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
        for i, r in enumerate(reqs)
    ]

    doc, _ = v04._build_base_doc(
        inputs=inputs,
        spec_accept_weights=SPEC_ACCEPT_WEIGHTS,
        tile_union_factor=1,
        wddm_spill_enabled=False,
        scenario_tag=f"{STUDY_ID}:{scenario_id}:{hypothesis_id}:bw{pcie_bw_b_per_ns}",
    )

    # Derived v0.4.1 page size (64), pool capacities, and PCIe bandwidth.
    doc["resources"]["kv_pool"]["capacity"] = L1_POOL_PAGES
    doc["resources"]["mamba_pool"]["capacity"] = MAMBA_CACHE_SLOTS
    doc["resources"]["host_kv"] = {"kind": "pool", "capacity": L2_POOL_PAGES, "unit": "page"}
    doc["resources"]["pcie_h2d"] = {"kind": "flow", "capacity": int(pcie_bw_b_per_ns), "unit": "B/ns"}
    doc["resources"]["pcie_d2h"] = {"kind": "flow", "capacity": int(pcie_bw_b_per_ns), "unit": "B/ns"}

    doc["components"]["sched"]["params"]["page_size"] = PAGE_SIZE
    doc["components"]["sched"]["params"]["max_num_batched_tokens"] = CHUNKED_PREFILL_SIZE
    doc["components"]["sched"]["params"]["max_num_seqs"] = 1
    doc["components"]["sched"]["params"]["allow_mixed_batch"] = False
    doc["components"]["sched"]["params"]["cache_prefix_write"] = "on_complete"

    # First-principles QSA indexer Top-K selection budget (v0.4.1 gqa_attention_op@1).
    if topk_select_budget > 0:
        doc["components"]["forward/attn_indexer"]["params"]["topk_select_budget"] = int(topk_select_budget)
    else:
        doc["components"]["forward/attn_indexer"]["params"].pop("topk_select_budget", None)

    # Swap prefix_cache placeholder for target cache actor ("hicache").
    doc["components"].pop("prefix_cache", None)
    doc["costs"].pop("prefix_cache", None)
    doc["metadata"]["analysis"]["scopes"].pop("prefix_cache", None)
    doc["links"] = [
        lnk
        for lnk in doc["links"]
        if not lnk[0].startswith("prefix_cache.")
        and not lnk[1].startswith("prefix_cache.")
        and lnk[0] != "sched.cache_req"
        and lnk[1] != "sched.cache_res"
    ]

    ctype = hcfg["cache_type"]
    if ctype == "prefix_cache@1":
        doc["components"]["hicache"] = {
            "type": "prefix_cache@1",
            "scope": "hicache",
            "bind": {"l1_pool": "kv_pool"},
            "params": {},
        }
    else:
        doc["components"]["hicache"] = {
            "type": ctype,
            "scope": "hicache",
            "bind": {
                "l1_pool": "kv_pool",
                "l2_pool": "host_kv",
                "restore_link": "pcie_h2d",
                "evict_link": "pcie_d2h",
            },
            "params": dict(hcfg["params"]),
        }
    doc["costs"]["hicache"] = ["cache"]
    doc["metadata"]["analysis"]["scopes"]["hicache"] = "gpu0"
    doc["links"].extend(
        [
            ["sched.cache_req", "hicache.request"],
            ["hicache.result", "sched.cache_res"],
        ]
    )
    return doc


def _ssm_host_restore_ms(pcie_bw_b_per_ns: int) -> float:
    return _ns_to_ms(Fraction(AUX_STATE_BYTES, pcie_bw_b_per_ns) + Fraction(RESTORE_OVERHEAD_NS))


def run_scenario(
    scenario_id: str,
    hypothesis_id: str,
    *,
    pcie_bw_b_per_ns: int = PCIE_BW_CENTRAL,
    backend: str = "heap",
    topk_select_budget: int = TOPK_SELECT_BUDGET,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one complete multi-session eviction scenario and collect exact request & cache metrics."""
    if backend not in ("heap", "simpy"):
        raise ValueError(f"unsupported backend: {backend!r}")
    sched_cls = HeapScheduler if backend == "heap" else SimPyScheduler
    reg = components() if registry is None else registry
    spec = SCENARIOS[scenario_id]
    hcfg = HYPOTHESES[hypothesis_id]
    ctype = hcfg["cache_type"]

    doc = _build_eviction_doc(
        scenario_id=scenario_id,
        hypothesis_id=hypothesis_id,
        pcie_bw_b_per_ns=pcie_bw_b_per_ns,
        topk_select_budget=topk_select_budget,
    )
    model = Model(doc)
    result = model.build(reg, scheduler=sched_cls).run()
    if result.reason != "Completed":
        raise RuntimeError(
            f"simulation failed for {scenario_id}/{hypothesis_id} bw={pcie_bw_b_per_ns}: {result.reason}"
        )

    sched_rep = reg["spec_serving_batcher@1"].finish(
        result.states["sched"], doc["components"]["sched"]["params"]
    )
    cache_rep = reg[ctype].finish(
        result.states["hicache"], doc["components"]["hicache"]["params"]
    )
    fwd_rep = reg["command_ring_buffer@1"].finish(
        result.states["forward"], doc["components"]["forward"]["params"]
    )

    prev_done = Fraction(-1)
    requests_out: dict[str, dict[str, Any]] = {}
    for req_spec in spec["requests"]:
        rid = req_spec["request_id"]
        r = sched_rep["requests"][rid]
        arr_ns = Fraction(r["arrival_ns"])
        first_ns = Fraction(r["first_token_ns"])
        comp_ns = Fraction(r["completed_ns"])
        if arr_ns <= prev_done:
            raise RuntimeError(
                f"{scenario_id}/{hypothesis_id}: request {rid} overlapped previous completion "
                f"(arr={arr_ns} <= prev_done={prev_done}); increase INTER_SESSION_GAP_NS"
            )
        prev_done = comp_ns
        gen_tok = int(r["generated_tokens"])
        cached_tok = int(r["cached_prefix_tokens"])
        prompt_tok = int(r["prompt_tokens"])
        new_prefill = prompt_tok - cached_tok
        ttft_ms = _ns_to_ms(first_ns - arr_ns)
        decode_ms = _ns_to_ms(comp_ns - first_ns)
        total_ms = _ns_to_ms(comp_ns - arr_ns)
        tpot_ms = _ns_to_ms((comp_ns - first_ns) / Fraction(max(1, gen_tok - 1)))
        entry: dict[str, Any] = {
            "request_id": rid,
            "role": req_spec["role"],
            "prefix_key": req_spec["prefix_key"],
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "hit_ratio": round(cached_tok / prompt_tok, 6),
            "new_prefill_tokens": new_prefill,
            "output_tokens": gen_tok,
            "ttft_ms": round(ttft_ms, 4),
            "decode_ms": round(decode_ms, 4),
            "tpot_ms": round(tpot_ms, 4),
            "total_ms": round(total_ms, 4),
            "prefill_tok_s": round(new_prefill / (ttft_ms / 1000.0), 2) if ttft_ms > 0 else 0.0,
            "decode_tok_s": round(max(1, gen_tok - 1) / (decode_ms / 1000.0), 2) if decode_ms > 0 else 0.0,
        }
        if hypothesis_id == "H_ssm_host_backup" and rid == "B0_revisit":
            h2d_ms = _ssm_host_restore_ms(pcie_bw_b_per_ns)
            entry["analytical_host_mamba_restore_ms"] = round(h2d_ms, 4)
            entry["ttft_ms_with_host_mamba_restore"] = round(ttft_ms + h2d_ms, 4)
            entry["total_ms_with_host_mamba_restore"] = round(total_ms + h2d_ms, 4)
        requests_out[rid] = entry

    hicache_spans = [
        {
            "activity_id": sp.activity_id,
            "start_ms": round(_ns_to_ms(sp.start), 4),
            "end_ms": round(_ns_to_ms(sp.end), 4),
            "duration_ms": round(_ns_to_ms(sp.end - sp.start), 4),
        }
        for sp in result.spans
        if sp.activity_id.startswith("hicache:")
    ]

    cache_summary = {
        "cache_type": ctype,
        "l1_hits": int(cache_rep.get("l1_hits", 0)),
        "partial_l1_hits": int(cache_rep.get("partial_l1_hits", 0)),
        "l2_restores": int(cache_rep.get("l2_restores", 0)),
        "partial_l2_restores": int(cache_rep.get("partial_l2_restores", 0)),
        "misses": int(cache_rep.get("misses", 0)),
        "puts": int(cache_rep.get("puts", 0)),
        "l1_evictions": int(cache_rep.get("l1_evictions", 0)),
        "l2_evictions": int(cache_rep.get("l2_evictions", 0)),
        "writebacks": int(cache_rep.get("writebacks", 0)),
        "write_throughs": int(cache_rep.get("write_throughs", 0)),
        "restored_bytes": int(cache_rep.get("restored_bytes", 0)),
        "written_back_bytes": int(cache_rep.get("written_back_bytes", 0)),
        "matched_pages_total": int(cache_rep.get("matched_pages_total", 0)),
        "requested_pages_total": int(cache_rep.get("requested_pages_total", 0)),
        "aux_state_evictions": int(cache_rep.get("aux_state_evictions", 0)),
        "peak_l1_pages": int(cache_rep.get("peak_l1_pages", 0)),
        "peak_l2_pages": int(cache_rep.get("peak_l2_pages", 0)),
        "peak_aux_state_slots": int(cache_rep.get("peak_aux_state_slots", 0)),
        "l1_keys": list(cache_rep.get("l1_keys", [])),
        "l2_keys": list(cache_rep.get("l2_keys", [])),
    }

    return {
        "scenario_id": scenario_id,
        "hypothesis_id": hypothesis_id,
        "pcie_bw_b_per_ns": int(pcie_bw_b_per_ns),
        "topk_select_budget": int(topk_select_budget),
        "model_sha256": model.sha256,
        "simulation_end_ns": str(result.now),
        "spec_accept_mean_actual": round(float(sched_rep["avg_accept_length"]), 4),
        "cache": cache_summary,
        "requests": requests_out,
        "hicache_transfers": hicache_spans,
        "host_backpressure": {
            "prefill_steps_total": int(fwd_rep["prefill_steps"]),
            "decode_steps_total": int(fwd_rep["decode_steps"]),
            "exposed_host_ms_total": round(_ns_to_ms(fwd_rep["exposed_host_ns"]), 4),
            "sync_wait_ms_total": round(_ns_to_ms(fwd_rep["sync_wait_ns"]), 4),
            "ring_backpressure_ms_total": round(_ns_to_ms(fwd_rep["ring_backpressure_ns"]), 4),
        },
    }


def _compute_topk_ablation(registry: dict[str, Any]) -> dict[str, Any]:
    """Quantify first-principles Top-K selection cost (topk=2048 vs topk=0) on 128K and 245K cold."""
    out: dict[str, Any] = {}
    for label, prompt_tok in (("cold_128k", 131_072), ("cold_245k", 245_760)):
        row: dict[str, Any] = {}
        for tk in (0, TOPK_SELECT_BUDGET):
            doc = _build_eviction_doc(
                scenario_id="a1_onehit_evict",
                hypothesis_id="H_wt_min1",
                pcie_bw_b_per_ns=PCIE_BW_CENTRAL,
                topk_select_budget=tk,
                requests_override=[
                    {
                        "request_id": "probe",
                        "prompt_tokens": prompt_tok,
                        "output_tokens": 32,
                        "prefix_key": f"ablate_{label}_{tk}",
                    }
                ],
            )
            res = Model(doc).build(registry, scheduler=HeapScheduler).run()
            if res.reason != "Completed":
                raise RuntimeError(f"topk ablation failed for {label} tk={tk}")
            sr = registry["spec_serving_batcher@1"].finish(
                res.states["sched"], doc["components"]["sched"]["params"]
            )
            r = sr["requests"]["probe"]
            first_ns = Fraction(r["first_token_ns"])
            arr_ns = Fraction(r["arrival_ns"])
            idx_ns = sum(
                (sp.end - sp.start for sp in res.spans if sp.activity_id.startswith("forward/attn_indexer:") and sp.end <= first_ns),
                Fraction(0),
            )
            row[f"topk_{tk}"] = {
                "ttft_ms": round(_ns_to_ms(first_ns - arr_ns), 4),
                "attn_indexer_prefill_ms": round(_ns_to_ms(idx_ns), 4),
            }
        delta_ms = row[f"topk_{TOPK_SELECT_BUDGET}"]["attn_indexer_prefill_ms"] - row["topk_0"]["attn_indexer_prefill_ms"]
        row["attn_indexer_topk_delta_ms"] = round(delta_ms, 4)
        row["attn_indexer_topk_delta_pct"] = round(
            100.0 * delta_ms / row["topk_0"]["attn_indexer_prefill_ms"], 3
        )
        out[label] = row
    return out


def _run_simpy_parity(
    central_runs: dict[str, dict[str, dict[str, Any]]],
    registry: dict[str, Any],
) -> dict[str, Any]:
    """Verify bit-identical HeapScheduler vs SimPyScheduler parity on Scenarios A, B, and C."""
    checks: list[dict[str, Any]] = []
    for sid, hid in SIMPY_PARITY_TARGETS:
        heap_r = central_runs[sid][hid]
        simpy_r = run_scenario(sid, hid, pcie_bw_b_per_ns=PCIE_BW_CENTRAL, backend="simpy", registry=registry)
        ok = (
            heap_r["simulation_end_ns"] == simpy_r["simulation_end_ns"]
            and heap_r["model_sha256"] == simpy_r["model_sha256"]
            and heap_r["cache"] == simpy_r["cache"]
            and heap_r["requests"] == simpy_r["requests"]
        )
        checks.append(
            {
                "scenario_id": sid,
                "hypothesis_id": hid,
                "model_sha256": heap_r["model_sha256"],
                "simulation_end_ns": heap_r["simulation_end_ns"],
                "bit_identical": bool(ok),
            }
        )
        if not ok:
            raise RuntimeError(f"SimPy parity mismatch on {sid}/{hid}")
    return {
        "status": "passed",
        "checked": len(checks),
        "pcie_bw_b_per_ns": PCIE_BW_CENTRAL,
        "checks": checks,
    }


def _build_pcie_envelopes(
    sweeps: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, dict[str, dict[str, dict[str, list[float]]]]]:
    """Summarize deterministic min/max TTFT & Total envelopes across PCIe BW in [10, 12, 24] B/ns."""
    envelopes: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
    for sid, hyp_map in sweeps.items():
        envelopes[sid] = {}
        probe_ctrl = list(SCENARIOS[sid]["probe_ids"]) + list(SCENARIOS[sid]["control_ids"])
        for hid, bw_map in hyp_map.items():
            envelopes[sid][hid] = {}
            for rid in probe_ctrl:
                ttfts = [bw_map[str(bw)]["requests"][rid]["ttft_ms"] for bw in PCIE_BW_SWEEP]
                totals = [bw_map[str(bw)]["requests"][rid]["total_ms"] for bw in PCIE_BW_SWEEP]
                entry: dict[str, list[float]] = {
                    "ttft_ms": [round(min(ttfts), 4), round(max(ttfts), 4)],
                    "total_ms": [round(min(totals), 4), round(max(totals), 4)],
                }
                if hid == "H_ssm_host_backup" and rid == "B0_revisit":
                    adj = [
                        bw_map[str(bw)]["requests"][rid]["ttft_ms_with_host_mamba_restore"]
                        for bw in PCIE_BW_SWEEP
                    ]
                    entry["ttft_ms_with_host_mamba_restore"] = [round(min(adj), 4), round(max(adj), 4)]
                envelopes[sid][hid][rid] = entry
    return envelopes


def build_freeze_payload() -> dict[str, Any]:
    """Execute full pure-CPU prospective freeze across Scenarios A, B, and C."""
    reg = components()
    sweeps: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    central: dict[str, dict[str, dict[str, Any]]] = {}

    for sid, spec in SCENARIOS.items():
        sweeps[sid] = {}
        central[sid] = {}
        for hid in spec["hypotheses"]:
            sweeps[sid][hid] = {}
            if HYPOTHESES[hid]["cache_type"] == "prefix_cache@1":
                # Flat L1-only baseline has zero PCIe traffic; run once and mirror BW sweep.
                r0 = run_scenario(sid, hid, pcie_bw_b_per_ns=PCIE_BW_CENTRAL, registry=reg)
                central[sid][hid] = r0
                for bw in PCIE_BW_SWEEP:
                    sweeps[sid][hid][str(bw)] = r0
            else:
                for bw in PCIE_BW_SWEEP:
                    r = run_scenario(sid, hid, pcie_bw_b_per_ns=bw, registry=reg)
                    sweeps[sid][hid][str(bw)] = r
                    if bw == PCIE_BW_CENTRAL:
                        central[sid][hid] = r

    pcie_envelopes = _build_pcie_envelopes(sweeps)
    topk_ablation = _compute_topk_ablation(reg)
    simpy_parity = _run_simpy_parity(central, reg)

    # Pre-computed headline discriminating contrasts (central PCIe = 12 B/ns).
    a1_wt = central["a1_onehit_evict"]["H_wt_min1"]["requests"]["A0_revisit"]
    a1_wb = central["a1_onehit_evict"]["H_wb_all"]["requests"]["A0_revisit"]
    a2_wt = central["a2_twohit_l2_restore"]["H_wt_min1"]["requests"]["A0_revisit"]
    a2_wb = central["a2_twohit_l2_restore"]["H_wb_all"]["requests"]["A0_revisit"]
    a2_ctrl = central["a2_twohit_l2_restore"]["H_wt_min1"]["requests"]["A4_control"]
    b_hard_p = central["evict_b_mamba_state_slots"]["H_ssm_hard_evict"]["requests"]["B0_revisit"]
    b_hard_c = central["evict_b_mamba_state_slots"]["H_ssm_hard_evict"]["requests"]["B12_control"]
    b_host_p = central["evict_b_mamba_state_slots"]["H_ssm_host_backup"]["requests"]["B0_revisit"]
    c_wt = central["evict_c_forking_prefix_tree"]["radix_H_wt_min1"]["requests"]["f0_revisit"]
    c_wb = central["evict_c_forking_prefix_tree"]["radix_H_wb_all"]["requests"]["f0_revisit"]
    c_flat = central["evict_c_forking_prefix_tree"]["flat_prefix_cache"]["requests"]["f0_revisit"]
    c_ctrl = central["evict_c_forking_prefix_tree"]["radix_H_wt_min1"]["requests"]["f3_control"]

    discriminators = {
        "scenario_a1_H_wt_vs_H_wb": {
            "A0_revisit_cached_tokens": {"H_wt_min1": a1_wt["cached_tokens"], "H_wb_all": a1_wb["cached_tokens"]},
            "A0_revisit_ttft_ms": {"H_wt_min1": a1_wt["ttft_ms"], "H_wb_all": a1_wb["ttft_ms"]},
            "ttft_ratio_wt_over_wb": round(a1_wt["ttft_ms"] / a1_wb["ttft_ms"], 3),
        },
        "scenario_a2_l2_restore_vs_l1_control": {
            "A0_revisit_cached_tokens": {"H_wt_min1": a2_wt["cached_tokens"], "H_wb_all": a2_wb["cached_tokens"]},
            "A0_revisit_ttft_ms": {"H_wt_min1": a2_wt["ttft_ms"], "H_wb_all": a2_wb["ttft_ms"]},
            "A4_control_ttft_ms": a2_ctrl["ttft_ms"],
            "l2_restore_overhead_vs_l1_ms_wt": round(a2_wt["ttft_ms"] - a2_ctrl["ttft_ms"], 4),
            "l2_restore_overhead_vs_l1_ms_wb": round(a2_wb["ttft_ms"] - a2_ctrl["ttft_ms"], 4),
        },
        "scenario_b_ssm_hard_vs_host_backup": {
            "B0_revisit_cached_tokens": {
                "H_ssm_hard_evict": b_hard_p["cached_tokens"],
                "H_ssm_host_backup": b_host_p["cached_tokens"],
            },
            "B0_revisit_ttft_ms": {
                "H_ssm_hard_evict": b_hard_p["ttft_ms"],
                "H_ssm_host_backup_raw_des": b_host_p["ttft_ms"],
                "H_ssm_host_backup_with_30mib_h2d": b_host_p["ttft_ms_with_host_mamba_restore"],
            },
            "B12_control_ttft_ms": b_hard_c["ttft_ms"],
            "ttft_ratio_hard_over_control": round(b_hard_p["ttft_ms"] / b_hard_c["ttft_ms"], 3),
        },
        "scenario_c_radix_vs_flat": {
            "f0_revisit_cached_tokens": {
                "radix_H_wt_min1": c_wt["cached_tokens"],
                "radix_H_wb_all": c_wb["cached_tokens"],
                "flat_prefix_cache": c_flat["cached_tokens"],
            },
            "f0_revisit_hit_ratio": {
                "radix_H_wt_min1": c_wt["hit_ratio"],
                "radix_H_wb_all": c_wb["hit_ratio"],
                "flat_prefix_cache": c_flat["hit_ratio"],
            },
            "f0_revisit_ttft_ms": {
                "radix_H_wt_min1": c_wt["ttft_ms"],
                "radix_H_wb_all": c_wb["ttft_ms"],
                "flat_prefix_cache": c_flat["ttft_ms"],
            },
            "f3_control_ttft_ms": c_ctrl["ttft_ms"],
        },
    }

    protocol_sha = _sha256_lf(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None
    return {
        "study_id": STUDY_ID,
        "schema": 1,
        "status": "frozen_pre_reveal",
        "infrarig_base_commit": "109a68c",
        "run_qwen4_sh_sha256": RUN_QWEN4_SH_SHA256,
        "protocol_sha256": protocol_sha,
        "derived_stack": DERIVED,
        "inter_session_gap_ns": INTER_SESSION_GAP_NS,
        "hypotheses": HYPOTHESES,
        "scenarios": SCENARIOS,
        "central_predictions_bw12": central,
        "pcie_bw_sweeps": sweeps,
        "pcie_no_prior_envelopes": pcie_envelopes,
        "discriminators": discriminators,
        "topk_select_budget_ablation": topk_ablation,
        "simpy_parity": simpy_parity,
        "falsification_rules": {
            "hicache_policy": (
                "On a1_onehit_evict/A0_revisit: cached_tokens >= 65,536 and TTFT < 1,000 ms supports H_wb_all; "
                "cached_tokens < 16,384 and TTFT > 2,000 ms supports H_wt_min1; cross-check a2_twohit_l2_restore/A0_revisit."
            ),
            "ssm_eviction": (
                "On evict_b_mamba_state_slots/B0_revisit: cached_tokens >= 16,384 and TTFT < 500 ms supports H_ssm_host_backup; "
                "cached_tokens < 4,096 and TTFT > 800 ms supports H_ssm_hard_evict."
            ),
            "radix_vs_flat": (
                "On evict_c_forking_prefix_tree/f0_revisit: cached_tokens >= 196,608 and TTFT < 1,000 ms supports "
                "radix_H_wb_all (L1 root + L2 leaf restore); 98,304 <= cached_tokens < 196,608 supports "
                "radix_H_wt_min1 (L1 shared root partial hit); cached_tokens < 16,384 supports legacy flat_prefix_cache."
            ),
        },
    }


def write_freeze(out_path: Path = FROZEN_PATH) -> dict[str, Any]:
    """Compute, hash, and write the immutable prospective freeze JSON."""
    data = build_freeze_payload()
    envelope = {
        "schema": 1,
        "study_id": STUDY_ID,
        "sha256": _digest_payload(data),
        "data": data,
    }
    text = json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return envelope


def verify_freeze(frozen_path: Path = FROZEN_PATH) -> dict[str, Any]:
    """Verify frozen SHA-256, protocol SHA-256, and SimPyScheduler parity across Scenarios A, B, C."""
    envelope = json.loads(frozen_path.read_text(encoding="utf-8"))
    data = envelope["data"]
    recomputed = _digest_payload(data)
    sha_ok = recomputed == envelope["sha256"]
    proto_ok = (
        PROTOCOL_PATH.exists()
        and data.get("protocol_sha256") == _sha256_lf(PROTOCOL_PATH)
    )
    reg = components()
    simpy_info = _run_simpy_parity(data["central_predictions_bw12"], reg)
    verified = bool(sha_ok and proto_ok and simpy_info["status"] == "passed")
    return {
        "verified": verified,
        "study_id": envelope["study_id"],
        "sha256": envelope["sha256"],
        "recomputed_sha256": recomputed,
        "sha_match": sha_ok,
        "protocol_sha_match": proto_ok,
        "simpy_parity": simpy_info,
    }


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _ape_pct(pred: float, obs: float) -> float | None:
    if obs == 0:
        return None
    return 100.0 * abs(pred - obs) / abs(obs)


def _load_observed_jsonl(obs_path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for line in obs_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = (str(row["scenario_id"]), str(row["request_id"]))
        grouped.setdefault(key, []).append(row)
    return grouped


def _obs_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    med_cached = _median([float(r["cached_tokens"]) for r in rows])
    med_prompt = _median([float(r["prompt_tokens"]) for r in rows])
    med_ttft = _median([float(r["ttft_ms"]) for r in rows])
    med_tpot = _median([float(r["tpot_ms"]) for r in rows])
    med_total = _median([float(r["total_ms"]) for r in rows])
    out: dict[str, Any] = {
        "n_reps": len(rows),
        "prompt_tokens": med_prompt,
        "cached_tokens": med_cached,
        "hit_ratio": round(med_cached / med_prompt, 6) if med_prompt > 0 else 0.0,
        "ttft_ms": round(med_ttft, 4),
        "tpot_ms": round(med_tpot, 4),
        "total_ms": round(med_total, 4),
    }
    if any("l2_restore_tokens" in r for r in rows):
        med_l2 = _median([float(r.get("l2_restore_tokens", 0)) for r in rows])
        out["l2_restore_ratio"] = round(med_l2 / med_prompt, 6) if med_prompt > 0 else 0.0
    if any("evicted_tokens" in r for r in rows):
        med_ev = _median([float(r.get("evicted_tokens", 0)) for r in rows])
        out["eviction_ratio"] = round(med_ev / med_prompt, 6) if med_prompt > 0 else 0.0
    return out


def score_observed(
    obs_path: Path = DEFAULT_OBS_PATH,
    frozen_path: Path = FROZEN_PATH,
) -> dict[str, Any]:
    """Score live observed JSONL against frozen predictions and falsify competing hypotheses."""
    verify_info = verify_freeze(frozen_path)
    envelope = json.loads(frozen_path.read_text(encoding="utf-8"))
    data = envelope["data"]
    central = data["central_predictions_bw12"]
    pcie_envs = data["pcie_no_prior_envelopes"]
    grouped = _load_observed_jsonl(obs_path)
    obs = {k: _obs_summary(v) for k, v in grouped.items()}

    per_target: dict[str, Any] = {}
    for sid, spec in SCENARIOS.items():
        targets = list(spec["probe_ids"]) + list(spec["control_ids"])
        per_target[sid] = {}
        for rid in targets:
            if (sid, rid) not in obs:
                continue
            o = obs[(sid, rid)]
            hyps_score: dict[str, Any] = {}
            for hid in spec["hypotheses"]:
                p = central[sid][hid]["requests"][rid]
                pred_ttft = p.get("ttft_ms_with_host_mamba_restore", p["ttft_ms"])
                pred_total = p.get("total_ms_with_host_mamba_restore", p["total_ms"])
                ev = pcie_envs[sid][hid][rid]
                ev_ttft = ev.get("ttft_ms_with_host_mamba_restore", ev["ttft_ms"])
                hyps_score[hid] = {
                    "pred_cached_tokens": p["cached_tokens"],
                    "cached_token_delta": round(o["cached_tokens"] - p["cached_tokens"], 2),
                    "pred_hit_ratio": p["hit_ratio"],
                    "hit_ratio_abs_err": round(abs(o["hit_ratio"] - p["hit_ratio"]), 6),
                    "pred_ttft_ms": pred_ttft,
                    "ttft_ape_pct": round(v, 2) if (v := _ape_pct(pred_ttft, o["ttft_ms"])) is not None else None,
                    "ttft_in_pcie_env": bool(ev_ttft[0] <= o["ttft_ms"] <= ev_ttft[1]),
                    "pred_tpot_ms": p["tpot_ms"],
                    "tpot_ape_pct": round(v, 2) if (v := _ape_pct(p["tpot_ms"], o["tpot_ms"])) is not None else None,
                    "pred_total_ms": pred_total,
                    "total_ape_pct": round(v, 2) if (v := _ape_pct(pred_total, o["total_ms"])) is not None else None,
                    "pred_l2_restore_ratio": round(
                        central[sid][hid]["cache"]["restored_bytes"]
                        / max(1, sum(r["prompt_tokens"] * TOTAL_KV_BPT for r in spec["requests"])),
                        6,
                    ),
                    "pred_l1_eviction_count": central[sid][hid]["cache"]["l1_evictions"],
                }
            per_target[sid][rid] = {"observed": o, "hypotheses": hyps_score}

    verdicts: dict[str, Any] = {}
    a1_key = ("a1_onehit_evict", "A0_revisit")
    if a1_key in obs:
        o = obs[a1_key]
        if o["cached_tokens"] >= 65_536 and o["ttft_ms"] < 1_000.0:
            v = "H_wb_all"
        elif o["cached_tokens"] < 16_384 and o["ttft_ms"] > 2_000.0:
            v = "H_wt_min1"
        else:
            v = "inconclusive"
        verdicts["hicache_admission_policy"] = {
            "winner": v,
            "evidence": {"a1_A0_revisit": o, "a2_A0_revisit": obs.get(("a2_twohit_l2_restore", "A0_revisit"))},
        }

    b_key = ("evict_b_mamba_state_slots", "B0_revisit")
    if b_key in obs:
        o = obs[b_key]
        if o["cached_tokens"] >= 16_384 and o["ttft_ms"] < 500.0:
            v = "H_ssm_host_backup"
        elif o["cached_tokens"] < 4_096 and o["ttft_ms"] > 800.0:
            v = "H_ssm_hard_evict"
        else:
            v = "inconclusive"
        verdicts["ssm_slot_eviction_policy"] = {
            "winner": v,
            "evidence": {"B0_revisit": o, "B12_control": obs.get(("evict_b_mamba_state_slots", "B12_control"))},
        }

    c_key = ("evict_c_forking_prefix_tree", "f0_revisit")
    if c_key in obs:
        o = obs[c_key]
        if o["cached_tokens"] >= 196_608 and o["ttft_ms"] < 1_000.0:
            v = "radix_H_wb_all"
        elif 98_304 <= o["cached_tokens"] < 196_608:
            v = "radix_H_wt_min1"
        elif o["cached_tokens"] < 16_384:
            v = "flat_prefix_cache"
        else:
            v = "inconclusive"
        verdicts["prefix_tree_vs_flat"] = {
            "winner": v,
            "evidence": {"f0_revisit": o, "f3_control": obs.get(("evict_c_forking_prefix_tree", "f3_control"))},
        }

    report = {
        "study_id": STUDY_ID,
        "freeze_verified": verify_info["verified"],
        "frozen_sha256": verify_info["sha256"],
        "observed_path": str(obs_path),
        "per_target": per_target,
        "verdicts": verdicts,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_summary(env: dict[str, Any]) -> None:
    data = env["data"]
    d = data["derived_stack"]
    c = data["central_predictions_bw12"]
    en = data["pcie_no_prior_envelopes"]
    print(f"FROZEN: {FROZEN_PATH}")
    print(f"SHA-256: {env['sha256']}")
    print(
        f"Derived: page_size={d['effective_page_size']}, "
        f"kv_bpt={d['kv_bytes_per_token_main_fp4']}+{d['indexer_kv_bytes_per_token_fp8']}="
        f"{d['total_kv_bytes_per_token']} B/tok, "
        f"aux_state={d['aux_state_bytes_per_entry_bf16']} B ({d['aux_state_mib']} MiB), "
        f"L1={d['l1_pool_pages']}p, L2={d['l2_pool_pages']}p, mamba={d['mamba_cache_slots']}"
    )
    print(f"SimPy parity: {data['simpy_parity']['status']} (checked={data['simpy_parity']['checked']})")
    print(f"Top-K ablation: {data['topk_select_budget_ablation']}")
    for sid, spec in SCENARIOS.items():
        print(f"\n=== {sid} (central PCIe={PCIE_BW_CENTRAL} B/ns, env=[10,12,24]) ===")
        targets = list(spec["probe_ids"]) + list(spec["control_ids"])
        for hid in spec["hypotheses"]:
            cs = c[sid][hid]["cache"]
            parts = []
            for rid in targets:
                r = c[sid][hid]["requests"][rid]
                ev = en[sid][hid][rid]["ttft_ms"]
                extra = ""
                if "ttft_ms_with_host_mamba_restore" in r:
                    ev_a = en[sid][hid][rid]["ttft_ms_with_host_mamba_restore"]
                    extra = f" (w/+30MiB_H2D={r['ttft_ms_with_host_mamba_restore']:.2f}ms env={ev_a})"
                parts.append(
                    f"{rid}: cached={r['cached_tokens']}({r['hit_ratio']*100:.1f}%) "
                    f"ttft={r['ttft_ms']:.2f}ms env={ev}{extra} tpot={r['tpot_ms']:.3f}ms"
                )
            print(
                f"  {hid:20s} | " + " | ".join(parts) +
                f" | cache(l1h={cs['l1_hits']},pl1={cs['partial_l1_hits']},l2r={cs['l2_restores']},"
                f"pl2={cs['partial_l2_restores']},ev1={cs['l1_evictions']},wt={cs['write_throughs']},"
                f"wb={cs['writebacks']},aux_ev={cs['aux_state_evictions']})"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prospective multi-session KV/SSM/Radix eviction study CLI (v041-longctx-eviction)"
    )
    parser.add_argument("--freeze", action="store_true", help="Compute and write frozen JSON")
    parser.add_argument("--verify", action="store_true", help="Verify frozen SHA-256 and SimPy parity")
    parser.add_argument(
        "--score",
        nargs="?",
        const=str(DEFAULT_OBS_PATH),
        default=None,
        help="Score live observed JSONL against frozen predictions",
    )
    args = parser.parse_args(argv)
    if not args.freeze and not args.verify and args.score is None:
        parser.print_help()
        return 1
    if args.freeze:
        env = write_freeze(FROZEN_PATH)
        _print_summary(env)
    if args.verify:
        info = verify_freeze(FROZEN_PATH)
        print(json.dumps(info, indent=2))
        if not info["verified"]:
            return 2
    if args.score is not None:
        report = score_observed(Path(args.score), FROZEN_PATH)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
