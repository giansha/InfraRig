"""Freeze, verify, and score the prospective 8K-512K long-context Coding Agent study (v04-longctx-agent).

Mathematical Model:
    Audits InfraRig's current Qwen4-35B-A3B-NVFP4 serving model on RTX 5090 D WSL2 SGLang
    (matching ``/opt/qwen4/run_qwen4.sh`` untouched: ``context_length = 524288``,
    ``max_total_tokens = 524288``, ``chunked_prefill_size = 2048``, ``mem_fraction_static = 0.92``,
    ``enable_hierarchical_cache``, ``DFlash2 block_size = 8``, ``QSA FP8 indexer / FP4 KV``)
    across 8 single-sequence Coding Agent cases (5 cold prefills ``8K..500K`` and 3 Turn-2
    prefix-cache hits ``128K/256K/500K + 2048`` new tokens, all ``output_tokens = 128``):

    1. **Canonical v0.3B Serving Topology (Pure-Catalog Schema v1, Zero Post-Hoc Tuning):**
       Reuses the untouched 10-operator ``forward/*`` chain and ``draft/*`` DFlash2 subsystem
       from ``experiments/qwen/data/v3_burst.json``, wrapped with ``command_ring_buffer@1``
       (``D = 4``, ``sync_blocking = True``, ``segments_per_prefill = 1``, ``segments_per_decode = 1``,
       Vidur host constants verbatim from ``host_backpressure.py``, removing ``forward/launch``
       so ``prefill_fixed_host_ns = 15 ms`` is NOT double-counted), ``spec_serving_batcher@1``
       (``max_num_batched_tokens = 2048``, ``max_num_seqs = 1``, ``page_size = 16``,
       ``allow_mixed_batch = False``, ``policy = "prefill_first"``, ``spec_draft_tokens = 7``,
       ``spec_draft_steps = 1``), and ``prefix_cache@1`` backed by ``kv_pool``
       (``capacity = 32768`` pages = ``524,288`` tokens).
       Turn-2 cases run a genuine 2-turn DES sequence inside the same ``Model``: Turn-1 request
       ``r0`` populates ``prefix_cache@1`` with ``max_new_tokens = 1`` so
       ``(P + 1) // 16 == P // 16`` caches exactly ``P`` tokens, and Turn-2 request ``r1``
       arrives immediately after ``r0`` completes (``at_ns = ceil(t_r0_done) + 1``) sharing
       the same ``prefix_key`` with ``prompt_tokens = P + 2048`` and ``max_new_tokens = 128``.

    2. **Point Hypotheses & No-Prior Physical Sensitivity Envelopes:**
       - Three pre-registered acceptance hypotheses from ``v03b_multi_opt_study.py``:
         ``H_mid_accept`` (``H_central``, ``E[accept] = 2.5000``),
         ``H_high_accept`` (``E[accept] = 5.4424``), and
         ``H_low_accept`` (``E[accept] = 1.2000``).
       - No-prior deterministic sensitivity grid (NOT probability intervals):
         * ``dflash_accept_mean`` in ``[1.0, 8.0]`` via
           ``spec_accept_distribution(draft_tokens=7, family="truncated_geometric", ...)``.
         * ``qsa_tile_union_factor`` in ``{1, 2, 4}`` on ``forward/gqa`` (``kv_budget = 2048``).
           Note: ``forward/attn_indexer`` has ``kv_budget = 0`` (unbounded compressed ``O(L^2)``
           scoring with ``kv_stride = 4``), so ``gqa_attention_op@1`` applies
           ``tile_union_factor`` only to ``forward/gqa``, leaving ``attn_indexer`` invariant.
         * ``wddm_spill_enabled`` in ``{False, True}`` using M2a's exact rational formula at
           ``alpha = 90/100`` (``V_cap = 29,346.30 MiB``), ``chunk = 2048``, ``mt = 524288``.
           Read-only sensitivity context also reports ``alpha = 88/100`` and a live-idle-VRAM
           anchored check using ``v03b_multi_opt_telemetry.json`` (``29,645 MiB``).

    3. **Full-Stack VRAM Budget:**
       Evaluates ``estimate_memory_budget()`` + ``DraftMemorySpec`` at
       ``8K, 32K, 128K, 256K, 500K, 524K`` tokens using ``fp4_e4m3_block16`` (``9/2`` bits)
       main KV cache (``5,760 B/tok``), 30 Gated DeltaNet states (``11`` slots x ``30 MiB``),
       DFlash2 weights (``790,326,352 B``) + BF16 KV ring (``6,592`` tokens), and separately
       accounts for the QSA ``fp8_e4m3`` indexer K-cache (``320 B/tok`` compressed at
       ``kv_stride = 4``, plus ``1,280 B/tok`` uncompressed upper bound).

    4. **Per-Operator Stage Breakdown & Scaling Metrics:**
       Extracts exact DES span durations (ms and % share of ``total_ms`` and ``ttft_ms``) for
       every operator in ``forward/*``, ``draft/*``, and ``launch/host`` on all 8 cases,
       isolating the ``forward/attn_indexer`` ``O(L^2)`` growth from ``8K`` to ``500K``.

Reference(s):
    - ``experiments/qwen/data/v3_burst.json`` (untouched 10-op ``forward/*`` + ``draft/*``).
    - ``experiments/qwen/host_backpressure.py`` (gem5 ``AQLRingBuffer`` / ``BLOCKED_BBIT`` +
      Vidur host decomposition constants).
    - ``experiments/qwen/v03b_multi_opt_study.py`` (canonical ``v0.3B`` topology, acceptance
      hypotheses, and M2a rational WDDM spill helper).
    - ``experiments/qwen/data/v03b_multi_opt_telemetry.json`` (``/opt/qwen4/run_qwen4.sh`` flags,
      allocated KV sizes, and measured ``mt = 524288`` idle VRAM).
    - ``infrarig/library/arch.py`` (``ModelArch``, ``DraftMemorySpec``,
      ``derive_layer_params``, ``estimate_memory_budget``).
    - ``infrarig/analysis/uncertainty.py`` (``spec_accept_distribution``).

Applicability:
    Pure-CPU prospective freeze, dual-backend ``SimPyScheduler`` verification, and post-reveal
    scoring (``experiments/qwen/data/v04_longctx_agent_observed.jsonl``) for single-sequence
    8K-512K interactive Coding Agent turns on RTX 5090 D WSL2 SGLang.

Simplifications & Omissions:
    - Uses ``prefix_cache@1`` (GPU L1 pool, ``page_size = 16``, ``capacity = 32,768`` pages)
      rather than ``tiered_cache@1`` L2 host offload; for single-sequence turns up to
      ``502,176 <= 524,288`` tokens, L1 never evicts, so L1 and L1+L2 produce identical hits.
    - Turn-2 DES population request ``r0`` runs with ``max_new_tokens = 1`` strictly to match
      exact ``cached_tokens = P`` and ``new_prefill = 2048`` under ``cache_prefix_write="on_complete"``;
      cold cases run ``max_new_tokens = 128`` directly.
    - ``forward/attn_indexer`` has ``kv_budget = 0`` in ``v3_burst.json``, so ``tile_union_factor``
      does not scale indexer work (only ``forward/gqa`` with ``kv_budget = 2048``).
    - ``estimate_memory_budget()`` omits token embeddings, CUDA graphs, and framework allocator
      fragmentation (documented alongside the measured ``v0.3B`` idle VRAM anchor).
    - Sensitivity envelopes are deterministic physical-domain sweeps, NOT calibrated
      statistical confidence intervals or Bayesian posteriors.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from infrarig import Model
from infrarig.analysis.uncertainty import spec_accept_distribution
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import components
from infrarig.library.arch import (
    DraftMemorySpec,
    ModelArch,
    derive_layer_params,
    estimate_memory_budget,
)
from infrarig.library.hardware import GPU
from infrarig.library.quant import BF16, FP8, NVFP4, QuantPolicy, QuantRule

from . import host_backpressure as hb
from . import prefill_8192_diagnosis as m2a
from . import v03b_multi_opt_study as v03b

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "V04_LONGCTX_AGENT_PROTOCOL.md"
FROZEN_PATH = ROOT / "v04_longctx_agent_frozen.json"
DEFAULT_OBS_PATH = ROOT / "data" / "v04_longctx_agent_observed.jsonl"

STUDY_ID = "v04-longctx-agent"
CONTEXT_LENGTH = 524_288
MAX_TOTAL_TOKENS = 524_288
CHUNKED_PREFILL_SIZE = 2048
PAGE_SIZE = 16
KV_POOL_PAGES = MAX_TOTAL_TOKENS // PAGE_SIZE  # 32,768 pages
ADMISSION_CAP = 1
MEM_FRACTION_STATIC_BPS = 9200
MAMBA_CACHE_SLOTS = 11
SPEC_DRAFT_TOKENS = 7
SPEC_DRAFT_STEPS = 1
OUTPUT_TOKENS = 128
KV_BYTES_PER_TOKEN = 5760

# Read-only reference constants from /opt/qwen4/run_qwen4.sh and v03b_multi_opt_telemetry.json.
RUN_QWEN4_SH_SHA256 = v03b.RUN_QWEN4_SH_SHA256
DFLASH2_SAFETENSORS_BYTES = v03b.DFLASH2_SAFETENSORS_BYTES
DFLASH2_KV_RING_TOKENS_CAP2 = 6592
MEASURED_MT524K_IDLE_MIB = Fraction(29_645)
MEASURED_MT524K_DRAFT_IDLE_DELTA_MIB = Fraction(2_136)
PRIMARY_V_CAP_ALPHA = Fraction(90, 100)

_HOST_CFG = hb.HostBackpressureConfig(
    segments_per_prefill=1,
    queue_depth=4,
    sync_blocking=True,
)

# Exact 8 single-sequence Coding Agent cases.
CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "agent_8k_cold",
        "kind": "cold",
        "prompt_tokens": 8192,
        "cached_tokens": 0,
        "new_prefill": 8192,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_8k_cold",
        "turn1_prompt_tokens": None,
    },
    {
        "case_id": "agent_32k_cold",
        "kind": "cold",
        "prompt_tokens": 32768,
        "cached_tokens": 0,
        "new_prefill": 32768,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_32k_cold",
        "turn1_prompt_tokens": None,
    },
    {
        "case_id": "agent_128k_cold",
        "kind": "cold",
        "prompt_tokens": 131072,
        "cached_tokens": 0,
        "new_prefill": 131072,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_128k_cold",
        "turn1_prompt_tokens": None,
    },
    {
        "case_id": "agent_256k_cold",
        "kind": "cold",
        "prompt_tokens": 262144,
        "cached_tokens": 0,
        "new_prefill": 262144,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_256k_cold",
        "turn1_prompt_tokens": None,
    },
    {
        "case_id": "agent_500k_cold",
        "kind": "cold",
        "prompt_tokens": 500000,
        "cached_tokens": 0,
        "new_prefill": 500000,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_500k_cold",
        "turn1_prompt_tokens": None,
    },
    {
        "case_id": "agent_128k_turn2_hit",
        "kind": "turn2_hit",
        "prompt_tokens": 133120,
        "cached_tokens": 131072,
        "new_prefill": 2048,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_128k_session",
        "turn1_prompt_tokens": 131072,
    },
    {
        "case_id": "agent_256k_turn2_hit",
        "kind": "turn2_hit",
        "prompt_tokens": 264192,
        "cached_tokens": 262144,
        "new_prefill": 2048,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_256k_session",
        "turn1_prompt_tokens": 262144,
    },
    {
        "case_id": "agent_500k_turn2_hit",
        "kind": "turn2_hit",
        "prompt_tokens": 502048,
        "cached_tokens": 500000,
        "new_prefill": 2048,
        "output_tokens": OUTPUT_TOKENS,
        "prefix_key": "agent_500k_session",
        "turn1_prompt_tokens": 500000,
    },
)
_CASE_BY_ID: dict[str, dict[str, Any]] = {c["case_id"]: c for c in CASES}

ACCEPT_HYPOTHESES: dict[str, dict[str, Any]] = {
    "H_mid_accept": {
        "weights": list(v03b.MID_SPEC_WEIGHTS),
        "role": "H_central",
        "source": "v03b_multi_opt_study.MID_SPEC_WEIGHTS",
    },
    "H_high_accept": {
        "weights": list(v03b.HIGH_SPEC_WEIGHTS),
        "role": "reference_hypothesis",
        "source": "v03b_multi_opt_study.HIGH_SPEC_WEIGHTS (Gate 3.3a)",
    },
    "H_low_accept": {
        "weights": list(v03b.LOW_SPEC_WEIGHTS),
        "role": "reference_hypothesis",
        "source": "v03b_multi_opt_study.LOW_SPEC_WEIGHTS (p0_serving)",
    },
}

ACCEPT_ENVELOPE_MEANS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
TILE_UNION_FACTORS: tuple[int, ...] = (1, 2, 4)
WDDM_SPILL_MODES: tuple[bool, ...] = (False, True)
SIMPY_PARITY_CASES: tuple[str, ...] = (
    "agent_8k_cold",
    "agent_128k_cold",
    "agent_128k_turn2_hit",
    "agent_500k_cold",
)

STAGE_ORDER: tuple[str, ...] = (
    "grouped_moe",
    "shared_ffn",
    "linear_attn",
    "linear_attn_proj",
    "full_attn_proj",
    "attn_indexer",
    "gqa_attention",
    "elementwise",
    "ple_h2d",
    "lm_head",
    "wddm_spill",
    "launch/host",
    "draft_gemm",
    "draft_attn",
)

_ACTOR_TO_STAGE: dict[str, str] = {
    "forward/moe": "grouped_moe",
    "forward/shared_ffn": "shared_ffn",
    "forward/linear": "linear_attn",
    "forward/linear_proj": "linear_attn_proj",
    "forward/full_proj": "full_attn_proj",
    "forward/attn_indexer": "attn_indexer",
    "forward/gqa": "gqa_attention",
    "forward/elementwise": "elementwise",
    "forward/ple_h2d": "ple_h2d",
    "forward/lm_head": "lm_head",
    "forward/wddm_spill": "wddm_spill",
    "forward": "launch/host",
    "draft/launch": "launch/host",
    "draft/draft_proj": "draft_gemm",
    "draft/draft_attn": "draft_attn",
}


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


def _mean_accept_length(weights: list[int] | tuple[int, ...]) -> float:
    total = sum(weights)
    return 1.0 + sum(i * w for i, w in enumerate(weights)) / total


def _ns_to_ms(val: int | Fraction) -> float:
    return float(Fraction(val) / Fraction(1_000_000))


def _frac_str(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _build_base_doc(
    *,
    inputs: list[dict[str, Any]],
    spec_accept_weights: list[int],
    tile_union_factor: int = 1,
    wddm_spill_enabled: bool = False,
    spill_alpha: Fraction = PRIMARY_V_CAP_ALPHA,
    scenario_tag: str = "central",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build pure-catalog Schema v1 Model document matching canonical v0.3B + /opt/qwen4/run_qwen4.sh."""
    if tile_union_factor not in TILE_UNION_FACTORS:
        raise ValueError(f"unsupported tile_union_factor: {tile_union_factor}")

    spill = v03b.compute_spill_params(
        CHUNKED_PREFILL_SIZE, MAX_TOTAL_TOKENS, "dflash2", spill_alpha
    )
    bpt = int(spill["bytes_per_token"]) if wddm_spill_enabled else 0
    f_spill = spill["f_spill"] if wddm_spill_enabled else Fraction(0)

    doc = copy.deepcopy(hb.BASE.document)
    doc["inputs"] = copy.deepcopy(inputs)

    # Full 524,288-token KV pool at page_size=16 (32,768 pages).
    doc["resources"]["kv_pool"]["capacity"] = KV_POOL_PAGES
    doc["resources"]["mamba_pool"]["capacity"] = MAMBA_CACHE_SLOTS
    doc["resources"]["cmd_ring"] = {
        "kind": "pool",
        "capacity": _HOST_CFG.queue_depth,
        "unit": "slot",
    }
    doc["resources"]["wddm_spill_pcie"] = {
        "kind": "flow",
        "capacity": int(m2a.PCIE_BW_B_PER_NS),
        "unit": "B/ns",
    }

    # Replace tiered_cache@1 with prefix_cache@1 (page_size=16, max_tokens=524288).
    # Single-sequence turns up to 502,176 tokens never evict L1.
    doc["resources"].pop("host_kv", None)
    doc["resources"].pop("pcie_d2h", None)
    doc["components"].pop("hicache", None)
    doc["costs"].pop("hicache", None)
    doc["metadata"]["analysis"]["scopes"].pop("hicache", None)
    doc["links"] = [
        lnk
        for lnk in doc["links"]
        if not lnk[0].startswith("hicache.")
        and not lnk[1].startswith("hicache.")
        and lnk[0] != "sched.cache_req"
        and lnk[1] != "sched.cache_res"
    ]
    doc["components"]["prefix_cache"] = {
        "type": "prefix_cache@1",
        "scope": "prefix_cache",
        "bind": {"l1_pool": "kv_pool"},
        "params": {},
    }
    doc["costs"]["prefix_cache"] = ["cache"]
    doc["metadata"]["analysis"]["scopes"]["prefix_cache"] = "gpu0"
    doc["links"].extend(
        [
            ["sched.cache_req", "prefix_cache.request"],
            ["prefix_cache.result", "sched.cache_res"],
        ]
    )

    # Configure spec_serving_batcher@1 for single-sequence /opt/qwen4/run_qwen4.sh settings.
    doc["components"]["sched"]["params"].update(
        max_num_batched_tokens=CHUNKED_PREFILL_SIZE,
        max_num_seqs=ADMISSION_CAP,
        page_size=PAGE_SIZE,
        chunked_prefill=True,
        allow_mixed_batch=False,
        policy="prefill_first",
        spec_draft_tokens=SPEC_DRAFT_TOKENS,
        spec_draft_steps=SPEC_DRAFT_STEPS,
        spec_accept_weights=list(spec_accept_weights),
        cache_prefix_write="on_complete",
    )

    # Apply tile_union_factor to QSA full attention layers (forward/gqa, kv_budget=2048).
    # forward/attn_indexer has kv_budget=0, so tile_union_factor leaves it unchanged.
    doc["components"]["forward/gqa"]["params"]["tile_union_factor"] = int(tile_union_factor)

    # Replace monolithic legacy forward/launch (15 ms) with canonical v0.3B command_ring_buffer@1.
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

    # Ensure single-sequence graph matching in draft/launch uses run_qwen4.sh config.
    doc["components"]["draft/launch"]["params"]["graph_max_seqs"] = 2
    doc["metadata"]["scenario"] = f"{STUDY_ID}:{scenario_tag}"
    spill_info = {
        "wddm_spill_enabled": bool(wddm_spill_enabled),
        "alpha": _frac_str(spill_alpha),
        "v_cap_mib": round(float(spill["v_cap_mib"]), 2),
        "peak_reserved_mib": round(float(spill["peak_reserved_mib"]), 2),
        "working_set_delta_mib": round(float(spill["working_set_delta_mib"]), 3),
        "f_spill": round(float(f_spill), 6),
        "f_spill_exact": _frac_str(f_spill),
        "bytes_per_token": bpt,
    }
    doc["metadata"]["spill_model"] = spill_info
    return doc, spill_info


def _make_request_input(
    req_id: str,
    prompt_tokens: int,
    max_new_tokens: int,
    prefix_key: str,
    at_ns: int = 0,
) -> dict[str, Any]:
    return {
        "at_ns": int(at_ns),
        "to": "client.arrive",
        "payload": [req_id, int(prompt_tokens), int(max_new_tokens), prefix_key, KV_BYTES_PER_TOKEN, 0],
    }


def _extract_stage_breakdown(
    spans: list[Any],
    *,
    start_after_ns: Fraction,
    total_ms: float,
    ttft_ms: float,
    first_token_abs_ns: Fraction,
    host_extra_ns: Fraction = Fraction(0),
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Aggregate exact DES span durations into per-stage ms and % shares (total & prefill)."""
    by_stage_ns: dict[str, Fraction] = {s: Fraction(0) for s in STAGE_ORDER}
    prefill_stage_ns: dict[str, Fraction] = {s: Fraction(0) for s in STAGE_ORDER}
    for sp in spans:
        if sp.start < start_after_ns:
            continue
        actor = sp.activity_id.split(":", 1)[0]
        stage = _ACTOR_TO_STAGE.get(actor)
        if stage is None:
            continue
        dt = Fraction(sp.end - sp.start)
        by_stage_ns[stage] += dt
        if sp.end <= first_token_abs_ns:
            prefill_stage_ns[stage] += dt

    if host_extra_ns > 0:
        by_stage_ns["launch/host"] += host_extra_ns

    stages_out: dict[str, dict[str, float]] = {}
    for s in STAGE_ORDER:
        ms = _ns_to_ms(by_stage_ns[s])
        p_ms = _ns_to_ms(prefill_stage_ns[s])
        stages_out[s] = {
            "ms": round(ms, 4),
            "pct_of_total": round(100.0 * ms / total_ms, 3) if total_ms > 0 else 0.0,
            "prefill_ms": round(p_ms, 4),
            "pct_of_ttft": round(100.0 * p_ms / ttft_ms, 3) if ttft_ms > 0 else 0.0,
        }

    sum_all_ms = sum(_ns_to_ms(v) for v in by_stage_ns.values())
    draft_total_ms = sum(_ns_to_ms(by_stage_ns[s]) for s in ("draft_gemm", "draft_attn"))
    fwd_gpu_ms = sum(
        _ns_to_ms(by_stage_ns[s])
        for s in (
            "grouped_moe",
            "shared_ffn",
            "linear_attn",
            "linear_attn_proj",
            "full_attn_proj",
            "attn_indexer",
            "gqa_attention",
            "elementwise",
            "ple_h2d",
            "lm_head",
            "wddm_spill",
        )
    )
    summary = {
        "forward_gpu_ms": round(fwd_gpu_ms, 4),
        "launch_host_ms": round(_ns_to_ms(by_stage_ns["launch/host"]), 4),
        "draft_compute_ms": round(draft_total_ms, 4),
        "sum_stages_ms": round(sum_all_ms, 4),
        "unaccounted_ms": round(total_ms - sum_all_ms, 4),
    }
    return stages_out, summary


def _get_t1_done_ns(
    p1: int,
    pkey: str,
    *,
    tile_union_factor: int,
    wddm_spill_enabled: bool,
    spill_alpha: Fraction,
    backend: str,
    registry: dict[str, Any],
    t1_cache: dict[tuple[int, int, bool, Fraction, str], int],
    scenario_tag: str,
) -> int:
    key = (p1, tile_union_factor, wddm_spill_enabled, spill_alpha, backend)
    if key in t1_cache:
        return t1_cache[key]
    sched_cls = HeapScheduler if backend == "heap" else SimPyScheduler
    t1_doc, _ = _build_base_doc(
        inputs=[_make_request_input("r0", p1, 1, pkey, 0)],
        spec_accept_weights=ACCEPT_HYPOTHESES["H_mid_accept"]["weights"],
        tile_union_factor=tile_union_factor,
        wddm_spill_enabled=wddm_spill_enabled,
        spill_alpha=spill_alpha,
        scenario_tag=f"{scenario_tag}:t1_{p1}",
    )
    t1_res = Model(t1_doc).build(registry, scheduler=sched_cls).run()
    if t1_res.reason != "Completed":
        raise RuntimeError(f"turn-1 population failed for p1={p1}: {t1_res.reason}")
    r0_rep = registry["spec_serving_batcher@1"].finish(
        t1_res.states["sched"], t1_doc["components"]["sched"]["params"]
    )
    r0_end = Fraction(r0_rep["requests"]["r0"]["completed_ns"])
    # +1 ns guarantees r0's 0-ns cache put microstep commits before r1's lookup on both schedulers.
    done_ns = int(math.ceil(r0_end)) + 1
    t1_cache[key] = done_ns
    return done_ns


def run_case(
    case: dict[str, Any],
    *,
    spec_accept_weights: list[int],
    tile_union_factor: int = 1,
    wddm_spill_enabled: bool = False,
    spill_alpha: Fraction = PRIMARY_V_CAP_ALPHA,
    backend: str = "heap",
    include_breakdown: bool = False,
    scenario_tag: str = "central",
    registry: dict[str, Any] | None = None,
    t1_cache: dict[tuple[int, int, bool, Fraction, str], int] | None = None,
) -> dict[str, Any]:
    """Execute one Coding Agent case (cold or genuine 2-turn prefix-cache hit) via Schema v1 DES."""
    if backend not in ("heap", "simpy"):
        raise ValueError(f"unsupported backend: {backend!r}")
    sched_cls = HeapScheduler if backend == "heap" else SimPyScheduler
    reg = components() if registry is None else registry
    cache = {} if t1_cache is None else t1_cache

    if case["kind"] == "cold":
        inputs = [
            _make_request_input("r0", case["prompt_tokens"], case["output_tokens"], case["prefix_key"], 0)
        ]
        target_id = "r0"
        turn1_done_ns: int | None = None
        doc, spill_info = _build_base_doc(
            inputs=inputs,
            spec_accept_weights=spec_accept_weights,
            tile_union_factor=tile_union_factor,
            wddm_spill_enabled=wddm_spill_enabled,
            spill_alpha=spill_alpha,
            scenario_tag=f"{scenario_tag}:{case['case_id']}",
        )
    else:
        p1 = int(case["turn1_prompt_tokens"])
        pkey = str(case["prefix_key"])
        # Turn-1 request r0 populates prefix_cache@1 with exact P tokens:
        # max_new_tokens=1 -> (P + 1) // 16 == P // 16 pages under cache_prefix_write="on_complete".
        turn1_done_ns = _get_t1_done_ns(
            p1,
            pkey,
            tile_union_factor=tile_union_factor,
            wddm_spill_enabled=wddm_spill_enabled,
            spill_alpha=spill_alpha,
            backend=backend,
            registry=reg,
            t1_cache=cache,
            scenario_tag=scenario_tag,
        )
        inputs = [
            _make_request_input("r0", p1, 1, pkey, 0),
            _make_request_input("r1", case["prompt_tokens"], case["output_tokens"], pkey, turn1_done_ns),
        ]
        target_id = "r1"
        doc, spill_info = _build_base_doc(
            inputs=inputs,
            spec_accept_weights=spec_accept_weights,
            tile_union_factor=tile_union_factor,
            wddm_spill_enabled=wddm_spill_enabled,
            spill_alpha=spill_alpha,
            scenario_tag=f"{scenario_tag}:{case['case_id']}",
        )

    model = Model(doc)
    result = model.build(reg, scheduler=sched_cls).run()
    if result.reason != "Completed":
        raise RuntimeError(f"simulation failed for {case['case_id']}: {result.reason}")

    sched_rep = reg["spec_serving_batcher@1"].finish(
        result.states["sched"], doc["components"]["sched"]["params"]
    )
    pc_rep = reg["prefix_cache@1"].finish(
        result.states["prefix_cache"], doc["components"]["prefix_cache"]["params"]
    )
    fwd_rep = reg["command_ring_buffer@1"].finish(
        result.states["forward"], doc["components"]["forward"]["params"]
    )
    req = sched_rep["requests"][target_id]

    # Strict invariants on prefix caching and token counts.
    if req["cached_prefix_tokens"] != case["cached_tokens"]:
        raise RuntimeError(
            f"{case['case_id']}: expected cached_prefix_tokens={case['cached_tokens']}, "
            f"got {req['cached_prefix_tokens']}"
        )
    if req["prompt_tokens"] - req["cached_prefix_tokens"] != case["new_prefill"]:
        raise RuntimeError(f"{case['case_id']}: new_prefill mismatch")
    if case["kind"] == "turn2_hit" and (pc_rep["l1_hits"] != 1 or sched_rep["cache_l1_hits"] != 1):
        raise RuntimeError(
            f"{case['case_id']}: expected genuine prefix_cache@1 hit, got pc={pc_rep}, sched={sched_rep['cache_l1_hits']}"
        )
    if case["kind"] == "cold" and pc_rep["l1_hits"] != 0:
        raise RuntimeError(f"{case['case_id']}: unexpected cache hit on cold case")

    arrival_ns = Fraction(req["arrival_ns"])
    first_ns = Fraction(req["first_token_ns"])
    comp_ns = Fraction(req["completed_ns"])
    gen_tokens = int(req["generated_tokens"])
    ttft_ns = first_ns - arrival_ns
    decode_ns = comp_ns - first_ns
    total_ns = comp_ns - arrival_ns
    tpot_ns = decode_ns / Fraction(max(1, gen_tokens - 1))

    ttft_ms = _ns_to_ms(ttft_ns)
    decode_ms = _ns_to_ms(decode_ns)
    total_ms = _ns_to_ms(total_ns)
    tpot_ms = _ns_to_ms(tpot_ns)
    prefill_tok_s = float(case["new_prefill"]) / (ttft_ms / 1000.0) if ttft_ms > 0 else 0.0
    decode_tok_s = float(max(1, gen_tokens - 1)) / (decode_ms / 1000.0) if decode_ms > 0 else 0.0

    out: dict[str, Any] = {
        "case_id": case["case_id"],
        "kind": case["kind"],
        "model_sha256": model.sha256,
        "simulation_end_ns": str(result.now),
        "prompt_tokens": case["prompt_tokens"],
        "cached_tokens": req["cached_prefix_tokens"],
        "new_prefill": case["new_prefill"],
        "output_tokens": gen_tokens,
        "turn1_done_ns": turn1_done_ns,
        "ttft_ms": round(ttft_ms, 4),
        "decode_ms": round(decode_ms, 4),
        "tpot_ms": round(tpot_ms, 4),
        "total_ms": round(total_ms, 4),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "spec_accept_mean_actual": round(float(sched_rep["avg_accept_length"]), 4),
        "spec_decode_steps": (
            int(round(Fraction(sched_rep["spec_accepted_tokens"]) / sched_rep["avg_accept_length"]))
            if sched_rep["spec_accepted_tokens"] > 0
            else 0
        ),
        "spec_draft_passes": int(sched_rep["spec_draft_passes"]),
        "cache_l1_hits": int(pc_rep["l1_hits"]),
        "cache_misses": int(pc_rep["misses"]),
        "peak_kv_pool_pages": int(sched_rep["peak_kv_pool_pages_used"]),
        "kv_pool_capacity_pages": KV_POOL_PAGES,
        "prefill_steps_total": int(fwd_rep["prefill_steps"]),
        "decode_steps_total": int(fwd_rep["decode_steps"]),
        "exposed_host_ms_total": round(_ns_to_ms(fwd_rep["exposed_host_ns"]), 4),
        "sync_wait_ms_total": round(_ns_to_ms(fwd_rep["sync_wait_ns"]), 4),
        "ring_backpressure_ms_total": round(_ns_to_ms(fwd_rep["ring_backpressure_ns"]), 4),
        "spill": spill_info,
    }
    if include_breakdown:
        stages, st_summary = _extract_stage_breakdown(
            result.spans,
            start_after_ns=arrival_ns,
            total_ms=total_ms,
            ttft_ms=ttft_ms,
            first_token_abs_ns=first_ns,
        )
        out["stage_breakdown"] = stages
        out["stage_summary"] = st_summary
    return out


def compute_vram_budget_table() -> dict[str, Any]:
    """Compute full-stack VRAM budgets at 8K..524K using estimate_memory_budget() + DraftMemorySpec."""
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
        weight_bytes=DFLASH2_SAFETENSORS_BYTES,
        kv_total_tokens=DFLASH2_KV_RING_TOKENS_CAP2,
        workspace_and_graph_bytes=0,
    )
    rows: list[dict[str, Any]] = []
    for tok in (8192, 32768, 131072, 262144, 500000, 524288):
        mb = estimate_memory_budget(
            summary,
            gpu,
            kv_total_tokens=tok,
            recurrent_state_slots=MAMBA_CACHE_SLOTS,
            usable_memory_fraction_bps=MEM_FRACTION_STATIC_BPS,
            draft_memory=draft_spec,
        )
        idx_s4_bytes = tok * 10 * 1 * 128 * 1 // 4  # 320 B/tok compressed fp8_e4m3
        idx_s1_bytes = tok * 10 * 1 * 128 * 1       # 1,280 B/tok uncompressed upper bound
        tot_with_idx_s4 = mb.total_required_bytes + idx_s4_bytes
        rows.append(
            {
                "kv_tokens": tok,
                "model_weight_mib": round(mb.model_weight_bytes / 1_048_576, 2),
                "kv_fp4_pool_mib": round(mb.kv_pool_bytes / 1_048_576, 2),
                "gdn_state_pool_11slots_mib": round(mb.recurrent_pool_bytes / 1_048_576, 2),
                "draft_weight_mib": round(mb.draft_breakdown["weight_bytes"] / 1_048_576, 2),
                "draft_kv_ring_mib": round(mb.draft_breakdown["kv_pool_bytes"] / 1_048_576, 2),
                "draft_total_lower_bound_mib": round(mb.draft_memory_bytes / 1_048_576, 2),
                "qsa_indexer_kv_fp8_stride4_mib": round(idx_s4_bytes / 1_048_576, 2),
                "qsa_indexer_kv_fp8_stride1_mib": round(idx_s1_bytes / 1_048_576, 2),
                "estimate_memory_budget_total_mib": round(mb.total_required_bytes / 1_048_576, 2),
                "total_with_indexer_stride4_mib": round(tot_with_idx_s4 / 1_048_576, 2),
                "usable_capacity_92pct_mib": round(mb.usable_capacity_bytes / 1_048_576, 2),
                "headroom_mib": round(mb.headroom_bytes / 1_048_576, 2),
                "headroom_with_indexer_stride4_mib": round(
                    (mb.usable_capacity_bytes - tot_with_idx_s4) / 1_048_576, 2
                ),
                "exceeds_capacity": bool(mb.exceeds_capacity),
                "warnings": list(mb.warnings),
            }
        )
    return {
        "device_total_mib": float(m2a.VRAM_TOTAL_MIB),
        "mem_fraction_static": MEM_FRACTION_STATIC_BPS / 10_000,
        "kv_bytes_per_token_fp4": int(summary["kv_bytes_per_token"]),
        "linear_state_bytes_per_seq_bf16": int(summary["linear_state_bytes_per_seq"]),
        "qsa_indexer_kv_bytes_per_token_fp8_stride4": 320,
        "qsa_indexer_kv_bytes_per_token_fp8_stride1": 1280,
        "draft_weight_bytes_exact": DFLASH2_SAFETENSORS_BYTES,
        "draft_kv_ring_tokens_cap2": DFLASH2_KV_RING_TOKENS_CAP2,
        "measured_v03b_mt524k_idle_mib": float(MEASURED_MT524K_IDLE_MIB),
        "measured_v03b_draft_idle_delta_mib": float(MEASURED_MT524K_DRAFT_IDLE_DELTA_MIB),
        "note": (
            "estimate_memory_budget() excludes embeddings, CUDA graphs, and allocator fragmentation; "
            "qsa_indexer_kv_fp8 is computed separately because derive_layer_params() sums main FP4 KV only."
        ),
        "rows": rows,
    }


def _compute_wddm_spill_audit() -> dict[str, Any]:
    """Audit M2a WDDM spill formula at chunk=2048, mt=524288 plus read-only idle-anchored check."""
    primary = v03b.compute_spill_params(
        CHUNKED_PREFILL_SIZE, MAX_TOTAL_TOKENS, "dflash2", PRIMARY_V_CAP_ALPHA
    )
    alpha88 = v03b.compute_spill_params(
        CHUNKED_PREFILL_SIZE, MAX_TOTAL_TOKENS, "dflash2", Fraction(88, 100)
    )
    v_cap_90 = PRIMARY_V_CAP_ALPHA * Fraction(int(m2a.VRAM_TOTAL_MIB))
    ws_2048 = primary["working_set_delta_mib"]
    f_idle = min(Fraction(1), max(Fraction(0), (MEASURED_MT524K_IDLE_MIB - v_cap_90) / ws_2048))
    bpt_idle = int(round(f_idle * Fraction(m2a.B_MOE_W2_OUT_PER_TOK)))
    return {
        "primary_m2a_alpha_0p90": {
            "peak_reserved_mib": round(float(primary["peak_reserved_mib"]), 2),
            "working_set_delta_mib": round(float(ws_2048), 3),
            "v_cap_mib": round(float(v_cap_90), 2),
            "f_spill": round(float(primary["f_spill"]), 6),
            "bytes_per_token": int(primary["bytes_per_token"]),
            "source": primary["source_mode"],
        },
        "read_only_context_alpha_0p88": {
            "v_cap_mib": round(float(alpha88["v_cap_mib"]), 2),
            "f_spill": round(float(alpha88["f_spill"]), 6),
            "bytes_per_token": int(alpha88["bytes_per_token"]),
        },
        "read_only_context_measured_idle_vram_at_alpha_0p90": {
            "measured_idle_mib_v03b": float(MEASURED_MT524K_IDLE_MIB),
            "v_cap_mib": round(float(v_cap_90), 2),
            "f_spill": round(float(f_idle), 6),
            "bytes_per_token": bpt_idle,
            "note": (
                "Read-only context only: M2a linear extrapolation to chunk=2048 gives "
                "R_peak=28,776 MiB (0 spill at alpha=0.90), below v0.3B measured mt=524288 idle 29,645 MiB."
            ),
        },
    }


def _compute_speedups_and_scaling(rows_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    t8 = rows_by_id["agent_8k_cold"]["ttft_ms"]
    t32 = rows_by_id["agent_32k_cold"]["ttft_ms"]
    t128 = rows_by_id["agent_128k_cold"]["ttft_ms"]
    t256 = rows_by_id["agent_256k_cold"]["ttft_ms"]
    t500 = rows_by_id["agent_500k_cold"]["ttft_ms"]
    return {
        "ttft_ratio_500k_to_8k": round(t500 / t8, 4),
        "ttft_ratio_500k_to_8k_per_token_mult": round((t500 / 500000.0) / (t8 / 8192.0), 4),
        "ttft_ratio_128k_to_8k": round(t128 / t8, 4),
        "ttft_ratio_256k_to_8k": round(t256 / t8, 4),
        "ttft_ratio_32k_to_8k": round(t32 / t8, 4),
        "prefix_cache_ttft_speedup": {
            "128k": round(t128 / rows_by_id["agent_128k_turn2_hit"]["ttft_ms"], 4),
            "256k": round(t256 / rows_by_id["agent_256k_turn2_hit"]["ttft_ms"], 4),
            "500k": round(t500 / rows_by_id["agent_500k_turn2_hit"]["ttft_ms"], 4),
        },
        "prefix_cache_total_speedup": {
            "128k": round(
                rows_by_id["agent_128k_cold"]["total_ms"]
                / rows_by_id["agent_128k_turn2_hit"]["total_ms"],
                4,
            ),
            "256k": round(
                rows_by_id["agent_256k_cold"]["total_ms"]
                / rows_by_id["agent_256k_turn2_hit"]["total_ms"],
                4,
            ),
            "500k": round(
                rows_by_id["agent_500k_cold"]["total_ms"]
                / rows_by_id["agent_500k_turn2_hit"]["total_ms"],
                4,
            ),
        },
    }


def _check_simpy_parity(
    registry: dict[str, Any] | None = None,
    t1_cache: dict[tuple[int, int, bool, Fraction, str], int] | None = None,
) -> dict[str, Any]:
    import simpy as _simpy  # noqa: F401

    reg = components() if registry is None else registry
    cache = {} if t1_cache is None else t1_cache
    weights = ACCEPT_HYPOTHESES["H_mid_accept"]["weights"]
    checked: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for cid in SIMPY_PARITY_CASES:
        case = _CASE_BY_ID[cid]
        h_res = run_case(
            case,
            spec_accept_weights=weights,
            backend="heap",
            scenario_tag="parity",
            registry=reg,
            t1_cache=cache,
        )
        s_res = run_case(
            case,
            spec_accept_weights=weights,
            backend="simpy",
            scenario_tag="parity",
            registry=reg,
            t1_cache=cache,
        )
        ok = (
            h_res["simulation_end_ns"] == s_res["simulation_end_ns"]
            and h_res["ttft_ms"] == s_res["ttft_ms"]
            and h_res["tpot_ms"] == s_res["tpot_ms"]
            and h_res["total_ms"] == s_res["total_ms"]
            and h_res["cached_tokens"] == s_res["cached_tokens"]
            and h_res["cache_l1_hits"] == s_res["cache_l1_hits"]
        )
        checked.append(
            {
                "case_id": cid,
                "model_sha256": h_res["model_sha256"],
                "simulation_end_ns": h_res["simulation_end_ns"],
                "match": ok,
            }
        )
        if not ok:
            mismatches.append(
                {
                    "case_id": cid,
                    "heap_end": h_res["simulation_end_ns"],
                    "simpy_end": s_res["simulation_end_ns"],
                }
            )
    return {
        "status": "passed" if not mismatches else "failed",
        "hypothesis": "H_mid_accept",
        "checked": len(checked),
        "cases": checked,
        "mismatches": mismatches,
    }


def build_freeze() -> dict[str, Any]:
    """Build the complete immutable pre-reveal freeze envelope for v04-longctx-agent."""
    reg = components()
    t1_cache: dict[tuple[int, int, bool, Fraction, str], int] = {}

    # 1. Three pre-registered acceptance hypotheses (with full stage breakdown on H_mid_accept).
    hypotheses_out: dict[str, Any] = {}
    for hid, hspec in ACCEPT_HYPOTHESES.items():
        rows: dict[str, dict[str, Any]] = {}
        for case in CASES:
            rows[case["case_id"]] = run_case(
                case,
                spec_accept_weights=hspec["weights"],
                tile_union_factor=1,
                wddm_spill_enabled=False,
                include_breakdown=(hid == "H_mid_accept"),
                scenario_tag=hid,
                registry=reg,
                t1_cache=t1_cache,
            )
        hypotheses_out[hid] = {
            "role": hspec["role"],
            "source": hspec["source"],
            "spec_accept_weights": hspec["weights"],
            "spec_accept_mean_nominal": round(_mean_accept_length(hspec["weights"]), 4),
            "cases": rows,
            "scaling_and_speedup": _compute_speedups_and_scaling(rows),
        }

    # 2. No-prior deterministic sensitivity sweeps (NOT probability intervals).
    accept_sweep: list[dict[str, Any]] = []
    accept_grid_rows: dict[str, list[dict[str, Any]]] = {c["case_id"]: [] for c in CASES}
    for m in ACCEPT_ENVELOPE_MEANS:
        dist = spec_accept_distribution(
            SPEC_DRAFT_TOKENS,
            family="truncated_geometric",
            target_mean=m,
            name=f"trunc_geom_m{m:.1f}",
        )
        w_list = [int(x) for x in dist.weights]
        accept_sweep.append(
            {
                "target_mean": m,
                "quantized_mean": round(float(dist.mean), 4),
                "weights": w_list,
            }
        )
        for case in CASES:
            res = run_case(
                case,
                spec_accept_weights=w_list,
                tile_union_factor=1,
                wddm_spill_enabled=False,
                scenario_tag=f"env_acc_{m:.1f}",
                registry=reg,
                t1_cache=t1_cache,
            )
            accept_grid_rows[case["case_id"]].append(res)

    tile_union_rows: dict[str, dict[str, Any]] = {c["case_id"]: {} for c in CASES}
    w_central = ACCEPT_HYPOTHESES["H_mid_accept"]["weights"]
    central_rows = hypotheses_out["H_mid_accept"]["cases"]
    for u in TILE_UNION_FACTORS:
        for case in CASES:
            cid = case["case_id"]
            if u == 1:
                res = central_rows[cid]
            else:
                res = run_case(
                    case,
                    spec_accept_weights=w_central,
                    tile_union_factor=u,
                    wddm_spill_enabled=False,
                    include_breakdown=True,
                    scenario_tag=f"env_tu_{u}",
                    registry=reg,
                    t1_cache=t1_cache,
                )
            tile_union_rows[cid][str(u)] = {
                "ttft_ms": res["ttft_ms"],
                "tpot_ms": res["tpot_ms"],
                "total_ms": res["total_ms"],
                "prefill_tok_s": res["prefill_tok_s"],
                "gqa_attention_ms": res["stage_breakdown"]["gqa_attention"]["ms"],
                "attn_indexer_ms": res["stage_breakdown"]["attn_indexer"]["ms"],
            }

    wddm_audit = _compute_wddm_spill_audit()
    primary_spill_bpt = wddm_audit["primary_m2a_alpha_0p90"]["bytes_per_token"]
    wddm_rows: dict[str, dict[str, Any]] = {c["case_id"]: {} for c in CASES}
    for sp_flag in WDDM_SPILL_MODES:
        for case in CASES:
            cid = case["case_id"]
            if not sp_flag or primary_spill_bpt == 0:
                # Mathematically identical when bytes_per_token == 0 at alpha=0.90.
                res = central_rows[cid]
            else:
                res = run_case(
                    case,
                    spec_accept_weights=w_central,
                    tile_union_factor=1,
                    wddm_spill_enabled=True,
                    scenario_tag="env_spill_1",
                    registry=reg,
                    t1_cache=t1_cache,
                )
            wddm_rows[cid][str(sp_flag)] = {
                "ttft_ms": res["ttft_ms"],
                "tpot_ms": res["tpot_ms"],
                "total_ms": res["total_ms"],
                "f_spill": res["spill"]["f_spill"],
                "bytes_per_token": res["spill"]["bytes_per_token"],
            }

    # Combine min/max no-prior envelope per case across accept [1..8] x tile_union [1,2,4] x spill [F,T].
    # Note: wddm_spill at alpha=0.90 is 0; TTFT shifts only with tile_union_factor, TPOT only with accept.
    combined_envelopes: dict[str, dict[str, Any]] = {}
    for case in CASES:
        cid = case["case_id"]
        ttfts = [r["ttft_ms"] for r in accept_grid_rows[cid]] + [
            tile_union_rows[cid][str(u)]["ttft_ms"] for u in TILE_UNION_FACTORS
        ]
        tpots = [r["tpot_ms"] for r in accept_grid_rows[cid]] + [
            tile_union_rows[cid][str(u)]["tpot_ms"] for u in TILE_UNION_FACTORS
        ]
        # Extreme total bounds: min(accept=8, tu=1) .. max(accept=1, tu=4)
        base_tu1_t8 = min(r["total_ms"] for r in accept_grid_rows[cid])
        base_tu1_t1 = max(r["total_ms"] for r in accept_grid_rows[cid])
        tu4_delta = (
            tile_union_rows[cid]["4"]["total_ms"] - tile_union_rows[cid]["1"]["total_ms"]
        )
        prefill_tok_s_vals = [
            tile_union_rows[cid][str(u)]["prefill_tok_s"] for u in TILE_UNION_FACTORS
        ]
        decode_tok_s_vals = [r["decode_tok_s"] for r in accept_grid_rows[cid]]
        combined_envelopes[cid] = {
            "ttft_ms": [round(min(ttfts), 4), round(max(ttfts), 4)],
            "tpot_ms": [round(min(tpots), 4), round(max(tpots), 4)],
            "total_ms": [round(base_tu1_t8, 4), round(base_tu1_t1 + tu4_delta, 4)],
            "prefill_tok_s": [round(min(prefill_tok_s_vals), 2), round(max(prefill_tok_s_vals), 2)],
            "decode_tok_s": [round(min(decode_tok_s_vals), 2), round(max(decode_tok_s_vals), 2)],
            "is_probability_interval": False,
        }

    # Read-only measured-idle-VRAM spill sensitivity context (NOT part of primary alpha=0.90 envelope).
    idle_bpt = wddm_audit["read_only_context_measured_idle_vram_at_alpha_0p90"]["bytes_per_token"]
    idle_spill_context: dict[str, dict[str, float]] = {}
    if idle_bpt > 0:
        for case in CASES:
            t_spill_ms = case["new_prefill"] * idle_bpt / float(m2a.PCIE_BW_B_PER_NS) / 1e6
            base_ttft = hypotheses_out["H_mid_accept"]["cases"][case["case_id"]]["ttft_ms"]
            idle_spill_context[case["case_id"]] = {
                "extra_spill_ms": round(t_spill_ms, 4),
                "ttft_with_idle_spill_ms": round(base_ttft + t_spill_ms, 4),
            }

    source_files = {
        "experiments/qwen/v04_longctx_agent_study.py": _sha256_lf(Path(__file__)),
        "experiments/qwen/data/v3_burst.json": _sha256_lf(ROOT / "data" / "v3_burst.json"),
        "experiments/qwen/host_backpressure.py": _sha256_lf(ROOT / "host_backpressure.py"),
        "experiments/qwen/v03b_multi_opt_study.py": _sha256_lf(ROOT / "v03b_multi_opt_study.py"),
        "experiments/qwen/prefill_8192_diagnosis.py": _sha256_lf(
            ROOT / "prefill_8192_diagnosis.py"
        ),
    }
    if PROTOCOL_PATH.exists():
        source_files["experiments/qwen/V04_LONGCTX_AGENT_PROTOCOL.md"] = _sha256_lf(PROTOCOL_PATH)

    data = {
        "study_id": STUDY_ID,
        "evidence": "pure_cpu_pre_reveal_freeze_zero_post_hoc_tuning",
        "server_config_match": {
            "script": "/opt/qwen4/run_qwen4.sh",
            "script_sha256": RUN_QWEN4_SH_SHA256,
            "context_length": CONTEXT_LENGTH,
            "max_total_tokens": MAX_TOTAL_TOKENS,
            "chunked_prefill_size": CHUNKED_PREFILL_SIZE,
            "page_size": PAGE_SIZE,
            "kv_pool_pages": KV_POOL_PAGES,
            "mem_fraction_static": MEM_FRACTION_STATIC_BPS / 10_000,
            "admission_cap": ADMISSION_CAP,
            "mamba_cache_slots": MAMBA_CACHE_SLOTS,
            "spec_algorithm": "DFLASH",
            "spec_dflash_block_size": 8,
            "spec_draft_tokens": SPEC_DRAFT_TOKENS,
            "spec_draft_steps": SPEC_DRAFT_STEPS,
            "kv_cache_dtype": "fp4_e4m3_block16",
            "qsa_indexer_dtype": "fp8_e4m3",
            "enable_hierarchical_cache": True,
            "des_cache_component": "prefix_cache@1",
            "host_backpressure": {
                "component": "command_ring_buffer@1",
                "queue_depth": _HOST_CFG.queue_depth,
                "sync_blocking": _HOST_CFG.sync_blocking,
                "segments_per_prefill": _HOST_CFG.segments_per_prefill,
                "segments_per_decode": 1,
                "sched_fixed_ns": _HOST_CFG.sched_fixed_ns,
                "sched_per_seq_ns": _HOST_CFG.sched_per_seq_ns,
                "prep_fixed_ns": _HOST_CFG.prep_fixed_ns,
                "prep_per_seq_ns": _HOST_CFG.prep_per_seq_ns,
                "post_fixed_ns": _HOST_CFG.post_fixed_ns,
                "post_per_seq_ns": _HOST_CFG.post_per_seq_ns,
                "eager_per_kernel_ns": _HOST_CFG.eager_per_kernel_ns,
                "kernels_per_step": _HOST_CFG.kernels_per_step,
                "graph_replay_ns": _HOST_CFG.graph_replay_ns,
                "graph_max_seqs": _HOST_CFG.graph_max_seqs,
                "graph_prefill": _HOST_CFG.graph_prefill,
                "legacy_15ms_prefill_host_removed": True,
            },
        },
        "model_audit_findings": {
            "tile_union_factor_target": (
                "In v3_burst.json, forward/attn_indexer has kv_budget=0 (unbounded O(L^2) compressed "
                "scoring, kv_stride=4), so tile_union_factor in gqa_attention_op@1 affects only "
                "forward/gqa (kv_budget=2048, 10 QSA layers) and leaves attn_indexer unchanged."
            ),
            "legacy_15ms_removed": (
                "Replaced forward/launch (prefill_fixed_host_ns=15000000) with canonical v0.3B "
                "command_ring_buffer@1 (D=4, sync_blocking=True, Vidur host terms) — zero double count."
            ),
            "turn2_prefix_cache_population": (
                "Turn-2 cases execute a genuine 2-turn DES sequence in the same Model: r0 runs with "
                "max_new_tokens=1 so (P+1)//16 == P//16 caches exactly P tokens, and r1 hits prefix_cache@1 "
                "with exact cached_tokens=P and new_prefill=2048."
            ),
            "wddm_spill_chunk2048": (
                "M2a linear extrapolation at chunk=2048, mt=524288 yields R_peak=28,776 MiB < V_cap="
                "29,346.30 MiB (alpha=0.90), so f_spill=0 under primary model; measured v0.3B idle VRAM "
                "at mt=524288 is 29,645 MiB (reported as read-only context)."
            ),
        },
        "cases": list(CASES),
        "central_hypothesis_id": "H_mid_accept",
        "hypotheses": hypotheses_out,
        "sensitivity": {
            "accept_sweep_truncated_geometric": accept_sweep,
            "tile_union_factor_sweep": tile_union_rows,
            "wddm_spill_sweep_alpha_0p90": wddm_rows,
            "combined_no_prior_envelopes": combined_envelopes,
            "wddm_spill_audit": wddm_audit,
            "read_only_idle_spill_context": idle_spill_context,
        },
        "vram_budget": compute_vram_budget_table(),
        "simpy_parity": _check_simpy_parity(registry=reg, t1_cache=t1_cache),
        "source_sha256": source_files,
    }

    digest = _digest_payload(data)
    return {
        "schema": 1,
        "study_id": STUDY_ID,
        "data": data,
        "sha256": digest,
    }


def write_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    env = build_freeze()
    path.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return env


def verify_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    env = json.loads(path.read_text(encoding="utf-8"))
    recomputed_sha = _digest_payload(env["data"])
    if recomputed_sha != env["sha256"]:
        raise RuntimeError(
            f"frozen SHA-256 mismatch: expected {env['sha256']}, got {recomputed_sha}"
        )

    data = env["data"]
    source_mismatches: dict[str, dict[str, str]] = {}
    for rel, exp in data["source_sha256"].items():
        fpath = ROOT.parents[1] / rel
        if not fpath.exists():
            source_mismatches[rel] = {"expected": exp, "actual": "MISSING"}
            continue
        act = _sha256_lf(fpath)
        if act != exp:
            source_mismatches[rel] = {"expected": exp, "actual": act}

    # Verify fresh dual-backend SimPy parity on the 4 representative cases.
    simpy_info = _check_simpy_parity()

    # Check exact stage-breakdown additivity & Turn-2 cache hit flags.
    central_cases = data["hypotheses"]["H_mid_accept"]["cases"]
    additivity_max_err_ms = 0.0
    turn2_hits_ok = True
    for case in CASES:
        row = central_cases[case["case_id"]]
        err = abs(row["stage_summary"]["unaccounted_ms"])
        additivity_max_err_ms = max(additivity_max_err_ms, err)
        if case["kind"] == "turn2_hit" and row["cache_l1_hits"] != 1:
            turn2_hits_ok = False

    verified = (
        (not source_mismatches)
        and (simpy_info["status"] == "passed")
        and turn2_hits_ok
        and (additivity_max_err_ms < 0.05)
    )
    return {
        "verified": verified,
        "study_id": env["study_id"],
        "frozen_path": str(path),
        "sha256": env["sha256"],
        "sources_checked": len(data["source_sha256"]),
        "source_mismatches": source_mismatches,
        "simpy_parity_status": simpy_info["status"],
        "simpy_parity_checked": simpy_info["checked"],
        "simpy_parity_mismatches": simpy_info["mismatches"],
        "turn2_genuine_prefix_cache_hits": turn2_hits_ok,
        "stage_breakdown_max_unaccounted_ms": round(additivity_max_err_ms, 5),
    }


def _ape_pct(pred: float, obs: float) -> float:
    return abs(pred - obs) / obs * 100.0 if obs > 0 else 0.0


def score_observed(
    obs_path: Path = DEFAULT_OBS_PATH,
    frozen_path: Path = FROZEN_PATH,
) -> dict[str, Any]:
    """Score live observations JSONL against the immutable frozen forecast and envelopes."""
    verify_info = verify_freeze(frozen_path)
    env = json.loads(frozen_path.read_text(encoding="utf-8"))
    data = env["data"]
    central = data["hypotheses"]["H_mid_accept"]["cases"]
    high = data["hypotheses"]["H_high_accept"]["cases"]
    low = data["hypotheses"]["H_low_accept"]["cases"]
    envelopes = data["sensitivity"]["combined_no_prior_envelopes"]

    rows = [json.loads(line) for line in obs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    obs_by_case: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        obs_by_case.setdefault(str(r["case_id"]), []).append(r)

    def _med(vals: list[float]) -> float:
        s = sorted(vals)
        n = len(s)
        return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    per_case: dict[str, Any] = {}
    obs_meds: dict[str, dict[str, float]] = {}
    for case in CASES:
        cid = case["case_id"]
        sub = obs_by_case.get(cid, [])
        if not sub:
            continue
        obs_ttft = _med([float(x["ttft_ms"]) for x in sub])
        obs_tpot = _med([float(x["tpot_ms"]) for x in sub])
        obs_total = _med([float(x["total_ms"]) for x in sub])
        obs_ptps = _med(
            [
                float(x.get("prefill_tok_s", case["new_prefill"] / (float(x["ttft_ms"]) / 1000.0)))
                for x in sub
            ]
        )
        obs_dtps = _med(
            [
                float(
                    x.get(
                        "decode_tok_s",
                        max(1, case["output_tokens"] - 1)
                        / ((float(x["total_ms"]) - float(x["ttft_ms"])) / 1000.0),
                    )
                )
                for x in sub
            ]
        )
        obs_acc = (
            _med([float(x["spec_accept_length"]) for x in sub if "spec_accept_length" in x])
            if any("spec_accept_length" in x for x in sub)
            else None
        )
        obs_meds[cid] = {
            "ttft_ms": obs_ttft,
            "tpot_ms": obs_tpot,
            "total_ms": obs_total,
            "prefill_tok_s": obs_ptps,
            "decode_tok_s": obs_dtps,
        }
        p_c = central[cid]
        p_h = high[cid]
        p_l = low[cid]
        ev = envelopes[cid]
        per_case[cid] = {
            "n_obs": len(sub),
            "obs": {k: round(v, 4) for k, v in obs_meds[cid].items()},
            "obs_spec_accept_length_med": round(obs_acc, 4) if obs_acc is not None else None,
            "pred_H_mid_accept": {
                "ttft_ms": p_c["ttft_ms"],
                "tpot_ms": p_c["tpot_ms"],
                "total_ms": p_c["total_ms"],
                "prefill_tok_s": p_c["prefill_tok_s"],
                "decode_tok_s": p_c["decode_tok_s"],
                "ttft_ape_pct": round(_ape_pct(p_c["ttft_ms"], obs_ttft), 2),
                "tpot_ape_pct": round(_ape_pct(p_c["tpot_ms"], obs_tpot), 2),
                "total_ape_pct": round(_ape_pct(p_c["total_ms"], obs_total), 2),
            },
            "pred_H_high_accept": {
                "ttft_ms": p_h["ttft_ms"],
                "tpot_ms": p_h["tpot_ms"],
                "total_ms": p_h["total_ms"],
                "ttft_ape_pct": round(_ape_pct(p_h["ttft_ms"], obs_ttft), 2),
                "tpot_ape_pct": round(_ape_pct(p_h["tpot_ms"], obs_tpot), 2),
                "total_ape_pct": round(_ape_pct(p_h["total_ms"], obs_total), 2),
            },
            "pred_H_low_accept": {
                "ttft_ms": p_l["ttft_ms"],
                "tpot_ms": p_l["tpot_ms"],
                "total_ms": p_l["total_ms"],
                "ttft_ape_pct": round(_ape_pct(p_l["ttft_ms"], obs_ttft), 2),
                "tpot_ape_pct": round(_ape_pct(p_l["tpot_ms"], obs_tpot), 2),
                "total_ape_pct": round(_ape_pct(p_l["total_ms"], obs_total), 2),
            },
            "envelope_coverage": {
                "ttft_in_env": ev["ttft_ms"][0] <= obs_ttft <= ev["ttft_ms"][1],
                "tpot_in_env": ev["tpot_ms"][0] <= obs_tpot <= ev["tpot_ms"][1],
                "total_in_env": ev["total_ms"][0] <= obs_total <= ev["total_ms"][1],
                "envelope": ev,
            },
            "gap_attribution_H_mid": {
                "ttft_delta_ms_obs_minus_sim": round(obs_ttft - p_c["ttft_ms"], 4),
                "tpot_delta_ms_obs_minus_sim": round(obs_tpot - p_c["tpot_ms"], 4),
                "dominant_sim_prefill_stage": max(
                    p_c["stage_breakdown"].items(),
                    key=lambda kv: kv[1]["pct_of_ttft"],
                )[0],
                "attn_indexer_share_of_ttft_pct": p_c["stage_breakdown"]["attn_indexer"][
                    "pct_of_ttft"
                ],
                "gqa_attention_share_of_ttft_pct": p_c["stage_breakdown"]["gqa_attention"][
                    "pct_of_ttft"
                ],
                "linear_attn_proj_share_of_ttft_pct": p_c["stage_breakdown"]["linear_attn_proj"][
                    "pct_of_ttft"
                ],
            },
        }

    # Prefix-cache speedup & QSA scaling slope (Sim vs Real).
    prefix_speedups: dict[str, Any] = {}
    for tag in ("128k", "256k", "500k"):
        kc = f"agent_{tag}_cold"
        kh = f"agent_{tag}_turn2_hit"
        if kc in obs_meds and kh in obs_meds:
            real_su = obs_meds[kc]["ttft_ms"] / obs_meds[kh]["ttft_ms"]
            sim_su = central[kc]["ttft_ms"] / central[kh]["ttft_ms"]
            prefix_speedups[tag] = {
                "real_ttft_speedup": round(real_su, 3),
                "sim_ttft_speedup": round(sim_su, 3),
                "ape_pct": round(_ape_pct(sim_su, real_su), 2),
            }

    scaling_slope: dict[str, Any] | None = None
    if "agent_8k_cold" in obs_meds and "agent_500k_cold" in obs_meds:
        real_ratio = obs_meds["agent_500k_cold"]["ttft_ms"] / obs_meds["agent_8k_cold"]["ttft_ms"]
        sim_ratio = central["agent_500k_cold"]["ttft_ms"] / central["agent_8k_cold"]["ttft_ms"]
        scaling_slope = {
            "real_ttft_500k_over_8k": round(real_ratio, 4),
            "sim_ttft_500k_over_8k": round(sim_ratio, 4),
            "ape_pct": round(_ape_pct(sim_ratio, real_ratio), 2),
        }

    report = {
        "freeze_verified": verify_info["verified"],
        "frozen_sha256": verify_info["sha256"],
        "observed_path": str(obs_path),
        "n_cases_scored": len(per_case),
        "per_case": per_case,
        "prefix_cache_speedup_ttft": prefix_speedups,
        "qsa_scaling_slope_500k_over_8k": scaling_slope,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_summary(env: dict[str, Any]) -> None:
    data = env["data"]
    c = data["hypotheses"]["H_mid_accept"]["cases"]
    h = data["hypotheses"]["H_high_accept"]["cases"]
    lo = data["hypotheses"]["H_low_accept"]["cases"]
    envs = data["sensitivity"]["combined_no_prior_envelopes"]
    sc = data["hypotheses"]["H_mid_accept"]["scaling_and_speedup"]
    print(f"FROZEN: {FROZEN_PATH}")
    print(f"SHA-256: {env['sha256']}")
    print(f"SimPy parity: {data['simpy_parity']['status']} (checked={data['simpy_parity']['checked']})")
    print(f"QSA scaling TTFT(500K)/TTFT(8K): {sc['ttft_ratio_500k_to_8k']}x "
          f"(per-token mult: {sc['ttft_ratio_500k_to_8k_per_token_mult']}x)")
    print(f"Prefix-cache TTFT speedup: {sc['prefix_cache_ttft_speedup']}")
    print("\n=== Central H_mid_accept (E[acc]=2.50, tu=1, spill=off) + Envelopes ===")
    print(
        f"  {'Case':22s} {'TTFT(ms)':>10s} {'TPOT(ms)':>9s} {'Total(ms)':>10s} "
        f"{'PrefTok/s':>9s} {'Idx%TTFT':>8s} {'GQA%TTFT':>8s} {'LinP%TTFT':>9s} {'MoE%TTFT':>8s} {'Hit':>4s}"
    )
    for case in CASES:
        cid = case["case_id"]
        r = c[cid]
        sb = r["stage_breakdown"]
        print(
            f"  {cid:22s} {r['ttft_ms']:10.2f} {r['tpot_ms']:9.3f} {r['total_ms']:10.2f} "
            f"{r['prefill_tok_s']:9.1f} {sb['attn_indexer']['pct_of_ttft']:7.2f}% "
            f"{sb['gqa_attention']['pct_of_ttft']:7.2f}% {sb['linear_attn_proj']['pct_of_ttft']:8.2f}% "
            f"{sb['grouped_moe']['pct_of_ttft']:7.2f}% {r['cache_l1_hits']:4d}"
        )
    print("\n=== Acceptance Hypothesis Comparison (TPOT / Total ms) ===")
    for case in CASES:
        cid = case["case_id"]
        ev = envs[cid]
        print(
            f"  {cid:22s} | low={lo[cid]['tpot_ms']:6.3f}/{lo[cid]['total_ms']:9.2f} "
            f"mid={c[cid]['tpot_ms']:6.3f}/{c[cid]['total_ms']:9.2f} "
            f"high={h[cid]['tpot_ms']:6.3f}/{h[cid]['total_ms']:9.2f} "
            f"| env_TTFT={ev['ttft_ms']} env_TPOT={ev['tpot_ms']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prospective 8K-512K long-context Coding Agent study CLI (v04-longctx-agent)"
    )
    parser.add_argument("--freeze", action="store_true", help="Build and write frozen JSON")
    parser.add_argument("--verify", action="store_true", help="Verify frozen JSON and SimPy parity")
    parser.add_argument(
        "--score",
        nargs="?",
        const=str(DEFAULT_OBS_PATH),
        default=None,
        help="Score live observed JSONL against frozen JSON",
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
