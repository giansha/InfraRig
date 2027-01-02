"""Standalone InfraRig v0.3B Workflow 1 example: LLM A -> LLM B migration pre-assessment.

Mathematical Model:
    Evaluates a pre-measurement migration from a source hybrid MoE serving stack
    (``LLM A``: 40-layer Gated DeltaNet + GQA, 256-expert Top-8 MoE, NVFP4 weights/KV)
    to a structurally distinct target model (``LLM B``: wider 36-layer hybrid MoE with
    compressed sparse ``attn_indexer`` and FP8 weights/KV; explicitly tagged as a
    ``config_source="public_spec_fixture"`` pre-measurement scenario) on a 32 GiB GPU
    reference device (``GPU_32GIB_REF``).

    1. Migration Coverage & Memory Delta (``audit_model_migration``):
       Computes exact per-rank weight, KV-pool, recurrent-state, and runtime memory
       budgets under ``usable_memory_fraction_bps = 10_000`` and
       ``high_watermark_bps = 9_500``, exposing the ``safe -> overflow`` transition at
       ``TP=1`` (21.36 GiB -> 50.23 GiB) and classifying every target operator into one
       of four structural migration tiers (``exact_calibrated``,
       ``same_family_extrapolated``, ``quant_or_backend_changed``,
       ``unseen_operator_family``). Missing target roles rank by descending
       ``max_roofline_share = max(share_prefill, share_decode)`` with ``lm_head``
       evaluated at ``tokens=1`` during prefill.

    2. Heterogeneous Serving Comparison (``run_research_study``):
       Compares four serving ``Workspace`` topologies under an identical cold-prefix
       arrival sequence ``[2048, 4096, 6144]`` (``output_tokens=8``,
       ``admission_cap=2``):
       - ``source_baseline``: LLM A (NVFP4, ``TP=1``, ``chunk=2048``)
       - ``target_tp1_fp8``: LLM B (FP8 + ``attn_indexer``, ``TP=1``, ``chunk=2048``)
       - ``target_tp1_chunk1024``: LLM B (FP8 + ``attn_indexer``, ``TP=1``, ``chunk=1024``)
       - ``target_tp2_fp8``: LLM B (FP8 + ``attn_indexer``, ``TP=2`` + collective link,
         ``chunk=2048``)

       Memory-pressure sensitivity models headroom-gated bandwidth degradation:
           spill_ratio(c) = max(0, (c - kv_headroom_tokens) / c)
           eff_mem_cap(c) = max(min_mem_cap, base_mem_cap / (1 + spill_penalty * spill_ratio(c)))

       A 1D bisection (``scan_reversal_boundaries``) sweeps ``kv_headroom_tokens`` to
       locate the continuous threshold where TP=1 high-chunk and reduced-chunk target
       configurations swap rank.

Reference(s):
    - docs/zh/MIGRATION_AND_REVIEW.md (Sections 1, 3, 4, 6)
    - docs/en/MIGRATION_AND_REVIEW.md
    - infrarig/library/research.py (ModelProfile, audit_model_migration, run_research_study)
    - infrarig/analysis/research.py (export_research_markdown, export_research_svg)
    - examples/hybrid_moe_serving.py (HYBRID_MOE_HF_CONFIG, QUANT_NVFP4)

Applicability:
    Pure-CPU standalone example runnable via:
        python -m examples.llm_migration_study [--out-dir DIR]
    When ``--out-dir`` is omitted, prints a concise stdout summary without creating
    files. Optional ``simpy==4.1.2`` enables ``HeapScheduler == SimPyScheduler`` parity
    checking on sampled models.

Simplifications & Omissions:
    - Both ``TARGET_HF_CONFIG`` and the illustrative in-memory ``CalibrationStore``
      anchors are synthetic pre-measurement fixtures, not live checkpoint weights or
      calibrated hardware measurements.
    - ``target_tp2_fp8`` approximates tensor-parallel collective cost via an inline
      ``batch_transfer_op@1`` step transfer on a synthetic inter-GPU link rather than
      per-layer overlapping NVLink transfers.
    - Headroom-gated spill degradation is a stylized monotone proxy rather than a
      driver-level WDDM/UVM paging simulator.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from examples.hybrid_moe_serving import HYBRID_MOE_HF_CONFIG, QUANT_NVFP4
from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    scan_reversal_boundaries,
)
from infrarig.analysis.research import export_research_markdown, export_research_svg
from infrarig.library import (
    BF16,
    FP8,
    GPU,
    DispatchSpec,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    Workspace,
    derive_layer_params,
    derive_operator_specs,
    device,
    subsystem,
)
from infrarig.library.blocks import (
    batch_transfer_op,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    launch_overhead_op,
    linear_attn_op,
    request_source,
    serving_batcher,
    step_finish,
)
from infrarig.library.calibration import CalibrationRecord, CalibrationStore, _single_layer_roofline_ns
from infrarig.library.dse import extract_bottleneck
from infrarig.library.research import (
    ModelProfile,
    VariantSpec,
    audit_model_migration,
    run_research_study,
)
from infrarig.library.runner import replay_with_artifacts

# Vendor-neutral 32 GiB GPU reference spec (public peak FLOP/s & HBM bandwidth proxy).
GPU_32GIB_REF = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=32 * 1024**3,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)

# Public-spec / synthetic target LLM B geometry: wider hybrid MoE + compressed attn_indexer.
TARGET_HF_CONFIG: dict[str, Any] = {
    "config_source": "public_spec_fixture",
    "text_config": {
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 151_936,
        "full_attention_interval": 3,
        "linear_num_key_heads": 20,
        "linear_num_value_heads": 40,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "attn_output_gate": True,
        "indexer_n_heads": 8,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 64,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
    },
}

QUANT_FP8_TARGET = QuantPolicy(
    weight=FP8,
    activation=FP8,
    kv_cache=FP8,
    overrides={
        "lm_head": QuantRule(weight=BF16, activation=BF16),
        "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
        "attn_indexer": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
    },
)

_HARDWARE_ID = "gpu_32gib_ref"
_BACKEND = "default"
_REQUEST_ARRIVALS: tuple[tuple[str, int, int, str, int, int], ...] = (
    ("r0", 2048, 8, "cold_0", 64, 0),
    ("r1", 4096, 8, "cold_1", 64, 0),
    ("r2", 6144, 8, "cold_2", 64, 0),
)
_KV_POOL_PAGES = 2048
_PAGE_SIZE = 16
_ADMISSION_CAP = 2
_KV_TOTAL_TOKENS = 131_072
_RECURRENT_SLOTS = 8
_GRAPH_RUNTIME_BYTES = 2 * 1024**3
_MIN_MEMORY_CAP = 120
_INTER_GPU_BW = 400  # B/ns illustrative TP=2 link bandwidth
_REF_PREFILL_TOKENS = 2048
_REF_DECODE_TOKENS = 8
_REF_KV_LEN = 4096
_TP1_OVERFLOW_UTIL_LIMIT_BPS = 10_000


def _build_illustrative_calibration(
    source_profile: ModelProfile,
    target_profile: ModelProfile,
) -> CalibrationStore:
    """Seed an illustrative in-memory CalibrationStore covering LLM A and one pilot LLM B op."""
    store = CalibrationStore()
    mem_bw = source_profile.device.memory_tier().bandwidth
    src_specs = derive_operator_specs(
        source_profile.arch,
        source_profile.device,
        source_profile.quant,
        source_profile.parallel,
        source_profile.efficiency,
    )
    # Record synthetic measured anchors for LLM A (NVFP4) at 75% roofline efficiency.
    for role in ("full_proj", "linear_proj", "moe_ffn", "lm_head"):
        op_kind, params, sig, unit = src_specs[role]
        ref_c = source_profile.device.compute_specs[unit].base_rate
        for toks in (1, 8, 2048):
            roof_ns = _single_layer_roofline_ns(op_kind, params, (toks,), ref_c, mem_bw)
            measured_ns = max(1, int(roof_ns * Fraction(4, 3)))
            store.add(
                CalibrationRecord(
                    hardware_id=_HARDWARE_ID,
                    backend=_BACKEND,
                    op_kind=op_kind,
                    signature=sig,
                    point={"tokens": toks},
                    latency_ns=measured_ns,
                    source="illustrative_synthetic_calibration",
                    notes=f"LLM A source baseline ({role})",
                )
            )

    # Seed one pilot BF16 lm_head anchor for LLM B spanning prefill(1) and decode(8).
    tgt_specs = derive_operator_specs(
        target_profile.arch,
        target_profile.device,
        target_profile.quant,
        target_profile.parallel,
        target_profile.efficiency,
    )
    lm_kind, lm_params, lm_sig, lm_unit = tgt_specs["lm_head"]
    lm_ref_c = target_profile.device.compute_specs[lm_unit].base_rate
    for toks in (1, 8, 32):
        roof_ns = _single_layer_roofline_ns(lm_kind, lm_params, (toks,), lm_ref_c, mem_bw)
        measured_ns = max(1, int(roof_ns * Fraction(5, 4)))
        store.add(
            CalibrationRecord(
                hardware_id=_HARDWARE_ID,
                backend=_BACKEND,
                op_kind=lm_kind,
                signature=lm_sig,
                point={"tokens": toks},
                latency_ns=measured_ns,
                source="illustrative_synthetic_pilot",
                notes="Pre-measurement synthetic pilot anchor for LLM B lm_head",
            )
        )
    return store


def _effective_memory_cap(chunk_size: int, scenario: dict[str, Any], *, tp: int = 1) -> int:
    headroom = float(scenario["kv_headroom_tokens"]) * float(tp)
    penalty = float(scenario["spill_penalty"])
    base_mem = float(GPU_32GIB_REF.memory)
    if penalty <= 0.0 or float(chunk_size) <= headroom:
        return int(base_mem)
    spill_ratio = max(0.0, (float(chunk_size) - headroom) / float(chunk_size))
    degraded = base_mem / (1.0 + penalty * spill_ratio)
    return max(_MIN_MEMORY_CAP, int(round(degraded)))


def _scaled_device(chunk_size: int, scenario: dict[str, Any], *, tp: int = 1) -> GPU:
    eff_mem = _effective_memory_cap(chunk_size, scenario, tp=tp)
    return GPU(
        compute=GPU_32GIB_REF.compute,
        memory=eff_mem,
        compute_rates=dict(GPU_32GIB_REF.compute_rates),
        memory_bytes=GPU_32GIB_REF.memory_bytes,
        dispatch_spec=GPU_32GIB_REF.dispatch_spec,
    )


@subsystem
def _hybrid_forward_subsystem(w, dev, params, *, comm_link=None, tp: int = 1, hidden_bytes: int = 0):
    """Compose a per-operator hybrid MoE forward pipeline (with optional indexer & TP all_reduce)."""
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
        "lm_head",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["lm_head"]),
        scope=scope,
    )
    fin = w.add("finish", step_finish(), scope=scope)

    pipeline = [launch, elem, f_proj]
    if "attn_indexer" in params:
        idx_op = w.add(
            "attn_indexer",
            gqa_attention_op(dev.compute("attention"), dev.memory(), **params["attn_indexer"]),
            scope=scope,
        )
        pipeline.append(idx_op)
    pipeline.extend([gqa, l_proj, lin, moe])
    if comm_link is not None and tp > 1:
        # Ring AllReduce byte volume per token across layers: 2 * (tp - 1) / tp * H * 2 B.
        layers = int(params["full_proj"]["layers"]) + int(params["linear_proj"]["layers"])
        bytes_per_tok = int(2 * (tp - 1) * hidden_bytes // tp) * layers
        ar = w.add(
            "tp_all_reduce",
            batch_transfer_op(
                comm_link,
                bytes_per_token=bytes_per_tok,
                alpha_ns=5_000 * layers,
                stage="tp_all_reduce",
            ),
            scope="comm",
        )
        pipeline.append(ar)
    pipeline.append(head)

    for upstream, downstream in zip(pipeline, pipeline[1:]):
        w.connect(upstream["next"], downstream["work"])
    w.connect(head["next"], fin["work"])
    return {"work": launch["work"], "done": fin["done"]}


def _build_migration_workspace(
    *,
    label: str,
    hf_config: dict[str, Any],
    quant: QuantPolicy,
    tp: int,
    chunk_size: int,
    scenario: dict[str, Any],
) -> Workspace:
    arch = ModelArch.from_hf_config(hf_config)
    hw = _scaled_device(chunk_size, scenario, tp=tp)
    params = derive_layer_params(
        arch,
        hw,
        quant,
        ParallelSpec(tp=tp, ep=1),
        EfficiencySpec(),
        graph_max_tokens=32,
    )
    w = Workspace(
        metadata={
            "study": "llm_migration_study",
            "variant": label,
            "scenario": scenario["name"],
            "config_source": hf_config.get("config_source", "public_spec_fixture"),
            "tp": tp,
            "chunk_size": chunk_size,
            "effective_memory_cap": hw.memory,
        }
    )
    dev = w.add("gpu0", device(hw))
    kv = w.pool("kv_pool", "page", _KV_POOL_PAGES)
    comm_link = w.flow("tp_link", "B/ns", _INTER_GPU_BW) if tp > 1 else None
    sched = w.add(
        "sched",
        serving_batcher(
            kv,
            max_num_batched_tokens=chunk_size,
            max_num_seqs=_ADMISSION_CAP,
            page_size=_PAGE_SIZE,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=False,
        ),
        scope="host",
    )
    fwd = w.add(
        "forward",
        _hybrid_forward_subsystem(
            dev,
            params,
            comm_link=comm_link,
            tp=tp,
            hidden_bytes=arch.hidden_size * 2,
        ),
    )
    src = w.add("client", request_source(), scope="client")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    for payload in _REQUEST_ARRIVALS:
        w.send(0, src["arrive"], payload)
    return w


def _build_model_profiles() -> tuple[ModelProfile, ModelProfile]:
    source = ModelProfile.from_hf_config(
        "qwen4_35b_a3b_nvfp4",
        HYBRID_MOE_HF_CONFIG,
        GPU_32GIB_REF,
        quant=QUANT_NVFP4,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=_KV_TOTAL_TOKENS,
        recurrent_state_slots=_RECURRENT_SLOTS,
        graph_and_runtime_bytes=_GRAPH_RUNTIME_BYTES,
    )
    target = ModelProfile.from_hf_config(
        "hybrid_idx_moe_fp8_target",
        TARGET_HF_CONFIG,
        GPU_32GIB_REF,
        quant=QUANT_FP8_TARGET,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=_KV_TOTAL_TOKENS,
        recurrent_state_slots=_RECURRENT_SLOTS,
        graph_and_runtime_bytes=_GRAPH_RUNTIME_BYTES,
    )
    return source, target


def _extract_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del scenario
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    reqs = sched_rep["requests"]
    end_ns = Fraction(report["simulation_end_ns"])
    makespan_ms = end_ns / Fraction(1_000_000)

    ttfts = [Fraction(r["ttft_ns"]) / Fraction(1_000_000) for r in reqs.values()]
    mean_ttft_ms = sum(ttfts, Fraction(0)) / Fraction(len(ttfts))

    tpots = []
    for _rid, prompt_toks, out_toks, _pk, _bpt, _arr in _REQUEST_ARRIVALS:
        r = reqs[_rid]
        _ = prompt_toks
        dec = max(1, out_toks - 1)
        tpots.append(Fraction(r["completed_ns"] - r["ttft_ns"], dec) / Fraction(1_000_000))
    tpots_sorted = sorted(tpots)
    p95_tpot_ms = tpots_sorted[-1]

    mem_util_bps = Fraction(int(params["mem_util_bps"]))
    return (
        {
            "makespan_ms": makespan_ms,
            "mean_ttft_ms": mean_ttft_ms,
            "p95_tpot_ms": p95_tpot_ms,
        },
        {
            "mem_util_bps": mem_util_bps,
            "peak_kv_pages": int(sched_rep["peak_kv_pages_used"]),
        },
    )


def run_study(*, verify_simpy_sample: int = 2) -> dict[str, Any]:
    """Execute Workflow 1 migration pre-assessment and return its ``schema: 1`` report."""
    source_profile, target_profile = _build_model_profiles()
    store = _build_illustrative_calibration(source_profile, target_profile)

    # Compile representative TP=1 models to attach structural diff to the migration audit.
    diff_scen = {"name": "normal_load", "kv_headroom_tokens": 4096.0, "spill_penalty": 0.0}
    source_model = _build_migration_workspace(
        label="source_baseline",
        hf_config=HYBRID_MOE_HF_CONFIG,
        quant=QUANT_NVFP4,
        tp=1,
        chunk_size=2048,
        scenario=diff_scen,
    ).compile()
    target_model = _build_migration_workspace(
        label="target_tp1_fp8",
        hf_config=TARGET_HF_CONFIG,
        quant=QUANT_FP8_TARGET,
        tp=1,
        chunk_size=2048,
        scenario=diff_scen,
    ).compile()

    migration_audit = audit_model_migration(
        source_profile,
        target_profile,
        calibration=store,
        hardware_id=_HARDWARE_ID,
        backend=_BACKEND,
        ref_prefill_tokens=_REF_PREFILL_TOKENS,
        ref_decode_tokens=_REF_DECODE_TOKENS,
        ref_kv_len=_REF_KV_LEN,
        source_model=source_model,
        target_model=target_model,
    )

    # Compute exact per-rank memory utilization bps for each serving variant.
    src_util_bps = int(migration_audit["memory_comparison"]["source"]["utilization_bps"] or 0)
    tgt_tp1_util_bps = int(migration_audit["memory_comparison"]["target"]["utilization_bps"] or 0)
    tgt_tp2_profile = ModelProfile.from_hf_config(
        "hybrid_idx_moe_fp8_tp2",
        TARGET_HF_CONFIG,
        GPU_32GIB_REF,
        quant=QUANT_FP8_TARGET,
        parallel=ParallelSpec(tp=2, ep=1),
        kv_total_tokens=_KV_TOTAL_TOKENS,
        recurrent_state_slots=_RECURRENT_SLOTS,
        graph_and_runtime_bytes=_GRAPH_RUNTIME_BYTES,
    )
    tp2_audit = audit_model_migration(source_profile, tgt_tp2_profile)
    tgt_tp2_util_bps = int(tp2_audit["memory_comparison"]["target"]["utilization_bps"] or 0)

    variants = [
        VariantSpec(
            variant_id="source_baseline",
            label="LLM A (NVFP4, TP=1, chunk=2048)",
            build_model=lambda s: _build_migration_workspace(
                label="source_baseline",
                hf_config=HYBRID_MOE_HF_CONFIG,
                quant=QUANT_NVFP4,
                tp=1,
                chunk_size=2048,
                scenario=s,
            ),
            evidence="first_principles_prediction",
            assumptions=("NVFP4 checkpoint on 32 GiB GPU reference", "illustrative pre-measurement calibration"),
            metric_focus=("mem_util_bps", "mean_ttft_ms"),
            params={"mem_util_bps": src_util_bps, "tp": 1, "chunk_size": 2048},
        ),
        VariantSpec(
            variant_id="target_tp1_fp8",
            label="LLM B (FP8 + indexer, TP=1, chunk=2048)",
            build_model=lambda s: _build_migration_workspace(
                label="target_tp1_fp8",
                hf_config=TARGET_HF_CONFIG,
                quant=QUANT_FP8_TARGET,
                tp=1,
                chunk_size=2048,
                scenario=s,
            ),
            evidence="public_spec_fixture",
            assumptions=("config_source=public_spec_fixture", "uncalibrated FP8 kernels & attn_indexer"),
            metric_focus=("makespan_ms", "p95_tpot_ms"),
            params={"mem_util_bps": tgt_tp1_util_bps, "tp": 1, "chunk_size": 2048},
        ),
        VariantSpec(
            variant_id="target_tp1_chunk1024",
            label="LLM B (FP8 + indexer, TP=1, chunk=1024)",
            build_model=lambda s: _build_migration_workspace(
                label="target_tp1_chunk1024",
                hf_config=TARGET_HF_CONFIG,
                quant=QUANT_FP8_TARGET,
                tp=1,
                chunk_size=1024,
                scenario=s,
            ),
            evidence="public_spec_fixture",
            assumptions=("config_source=public_spec_fixture", "smaller chunk reduces burst activation pressure"),
            metric_focus=("mean_ttft_ms", "makespan_ms"),
            params={"mem_util_bps": tgt_tp1_util_bps, "tp": 1, "chunk_size": 1024},
        ),
        VariantSpec(
            variant_id="target_tp2_fp8",
            label="LLM B (FP8 + indexer, TP=2, chunk=2048)",
            build_model=lambda s: _build_migration_workspace(
                label="target_tp2_fp8",
                hf_config=TARGET_HF_CONFIG,
                quant=QUANT_FP8_TARGET,
                tp=2,
                chunk_size=2048,
                scenario=s,
            ),
            evidence="public_spec_fixture",
            assumptions=("config_source=public_spec_fixture", "synthetic TP=2 inter-GPU ring all_reduce"),
            metric_focus=("makespan_ms", "p95_tpot_ms", "mem_util_bps"),
            params={"mem_util_bps": tgt_tp2_util_bps, "tp": 2, "chunk_size": 2048},
        ),
    ]

    scenarios = {
        "normal_load": {"name": "normal_load", "kv_headroom_tokens": 4096.0, "spill_penalty": 0.0},
        "vram_tight": {"name": "vram_tight", "kv_headroom_tokens": 1536.0, "spill_penalty": 18.0},
    }
    objectives = [
        ObjectiveSpec("makespan_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("mean_ttft_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("p95_tpot_ms", "lower", "ms/tok", "end_to_end", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec(
            "mem_util_bps",
            "<=",
            _TP1_OVERFLOW_UTIL_LIMIT_BPS,
            "bps",
            hard=True,
        ),
    ]

    # Continuous 1D SLO/headroom reversal scan comparing source_baseline vs target_tp2_fp8.
    def _eval_headroom(headroom_tokens: float) -> list[EvaluationRecord]:
        scen = {
            "name": f"scan_{headroom_tokens:.1f}",
            "kv_headroom_tokens": float(headroom_tokens),
            "spill_penalty": 18.0,
        }
        out: list[EvaluationRecord] = []
        for vid, cfg, quant, tp, chunk, util_bps in (
            ("source_baseline", HYBRID_MOE_HF_CONFIG, QUANT_NVFP4, 1, 2048, src_util_bps),
            ("target_tp2_fp8", TARGET_HF_CONFIG, QUANT_FP8_TARGET, 2, 2048, tgt_tp2_util_bps),
        ):
            model = _build_migration_workspace(
                label=vid,
                hf_config=cfg,
                quant=quant,
                tp=tp,
                chunk_size=chunk,
                scenario=scen,
            ).compile()
            artifacts = replay_with_artifacts(model)
            obj_map, met_map = _extract_metrics(
                artifacts, {"variant_id": vid, "mem_util_bps": util_bps}, scen
            )
            c_map, status = evaluate_constraints(met_map, constraints)
            out.append(
                EvaluationRecord(
                    candidate_id=vid,
                    scenario_id="headroom_scan",
                    params={"variant_id": vid, "mem_util_bps": util_bps},
                    objectives=obj_map,
                    constraints=c_map,
                    status=status,
                    model_sha256=model.sha256,
                    bottleneck=extract_bottleneck(artifacts),
                    evidence="public_spec_fixture",
                )
            )
        return out

    reversal = scan_reversal_boundaries(
        _eval_headroom,
        "kv_headroom_tokens",
        1024.0,
        3072.0,
        objectives=objectives,
        constraints=constraints,
        nominal=1536.0,
        grid_points=9,
        tol=32.0,
        max_iters=10,
        tie_fraction=0.0,
        primary_objective="makespan_ms",
    )

    acknowledged_risks = {
        "memory_overflow:target": (
            "Acknowledged pre-measurement sizing overflow at TP=1 (50.23 GiB > 32 GiB); "
            "TP=1 target variants are constrained infeasible and TP=2 is evaluated as the feasible path."
        ),
    }

    report = run_research_study(
        variants,
        _extract_metrics,
        baseline_id="source_baseline",
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=2,
        tie_fraction=0.03,
        study_kind="migration",
        diff_scenario_id="normal_load",
        migration_audit=migration_audit,
        acknowledged_risks=acknowledged_risks,
        reversal_boundaries=[reversal],
        verify_simpy_sample=verify_simpy_sample,
    )
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_summary(report: dict[str, Any]) -> None:
    mig = report["migration_audit"]
    mem = mig["memory_comparison"]
    sl = report["shortlist"]
    top_bench = mig["prioritized_bench_plan"][:3]
    print(f"InfraRig v0.3B LLM Migration Study (study_kind={report['study_kind']})")
    print(f"  scenario_source: public_spec_fixture (pre-measurement synthetic target & calibration)")
    print(f"  memory_transition: {mem['regime_transition']} "
          f"({mem['source']['total_required_bytes'] / 1024**3:.2f} GiB -> "
          f"{mem['target']['total_required_bytes'] / 1024**3:.2f} GiB on 32 GiB GPU)")
    print(f"  operator_coverage: {mig['coverage_summary']}")
    print(f"  top_bench_roles: {[(b['role'], round(b['max_roofline_share'], 3)) for b in top_bench]}")
    print(f"  shortlist (K={sl['budget_k']}): {sl['shortlist_ids']} (worst_case_regret={sl['worst_case_regret']:.4f})")
    print(f"  checklist_passed: {report['checklist_passed']} (simpy_parity={report['simpy_parity']['status']})")
    print(f"  study_digest: {report['study_digest']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InfraRig v0.3B LLM A -> LLM B migration pre-assessment example."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write JSON, Markdown, and SVG report artifacts.",
    )
    parser.add_argument(
        "--verify-simpy-sample",
        type=int,
        default=2,
        help="Number of models to cross-check on SimPyScheduler (default: 2).",
    )
    args = parser.parse_args(argv)

    report = run_study(verify_simpy_sample=args.verify_simpy_sample)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "llm_migration_study.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (args.out_dir / "llm_migration_study.md").write_text(
            export_research_markdown(report),
            encoding="utf-8",
        )
        (args.out_dir / "llm_migration_study_pareto.svg").write_text(
            export_research_svg(
                report,
                x_objective="makespan_ms",
                y_objective="mean_ttft_ms",
                mode="pareto",
            ),
            encoding="utf-8",
        )
        (args.out_dir / "llm_migration_study_tradeoff.svg").write_text(
            export_research_svg(report, mode="tradeoff"),
            encoding="utf-8",
        )
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
