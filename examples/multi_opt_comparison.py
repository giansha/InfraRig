"""Standalone InfraRig v0.3B Workflow 2 example: multi-optimization structural comparison.

Mathematical Model:
    Compares four structurally distinct serving ``Workspace`` topologies on the same
    hybrid MoE LLM (``HYBRID_MOE_HF_CONFIG``, ``QUANT_NVFP4``, 32 GiB GPU reference)
    under the **exact same request arrival sequence** (zero ``input_workload_changed``
    flags and zero ``duplicated_shared_resource`` flags):

    1. ``baseline`` (Autoregressive Baseline):
       ``serving_batcher@1`` (``allow_mixed_batch=False``, ``max_num_batched_tokens=2048``,
       ``max_num_seqs=2``) directly feeding the shared hybrid MoE forward subsystem.
    2. ``spec_dflash`` (Speculative Draft+Verify):
       ``spec_serving_batcher@1`` (``spec_draft_tokens=3``, ``spec_draft_steps=1``,
       ``spec_accept_weights=(10, 25, 35, 30)``) + ``prefix_cache@1`` + an extra
       ``draft`` subsystem bound to the **same shared** GPU compute and memory flows,
       trading draft compute overhead for faster decode TPOT.
    3. ``prefix_chunk`` (Chunked-Prefill + Prefix Caching):
       ``cached_serving_batcher@1`` (``chunked_prefill=True``,
       ``max_num_batched_tokens=1024``, ``policy="fcfs"``, ``allow_mixed_batch=True``)
       + ``prefix_cache@1``, skipping redundant warm-prefix prefill tokens to reduce
       TTFT.
    4. ``qos_guarded`` (Headroom-Guarded Admission + Ring Backpressure):
       ``cached_serving_batcher@1`` (``max_num_batched_tokens=1024``, ``max_num_seqs=1``,
       ``policy="decode_first"``) + ``prefix_cache@1`` + ``state_pool_gate@1`` FIFO
       recurrent-state headroom gate + ``command_ring_buffer@1`` host-submission
       backpressure ring, protecting tail latency and VRAM safety margins while keeping
       the external ``inputs`` event sequence strictly identical to ``baseline``.

    Competing Hypotheses & VoI Probe Planning:
        Constructs three competing hypotheses about speculative acceptance and cache
        dominance (``H_spec_wins``, ``H_prefix_wins``, ``H_qos_wins``) alongside three
        candidate measurement probes. A pre-probe VoI plan (recorded in
        ``metadata["pre_probe_voi_plan"]``) demonstrates decision-flipping bonus
        ranking; the main study attaches observation anchors from the Top-1 probe so
        surviving hypotheses converge on one decision (``decision_already_invariant=True``)
        while leaving a non-empty ranked probe table and all six ``review_checklist``
        gates green.

Reference(s):
    - docs/zh/MIGRATION_AND_REVIEW.md (Sections 1, 3, 4, 6)
    - docs/en/MIGRATION_AND_REVIEW.md
    - infrarig/library/research.py (VariantSpec, run_research_study)
    - infrarig/analysis/research.py (plan_discriminating_probes, export_research_markdown,
      export_research_svg)
    - examples/hybrid_moe_serving.py (HYBRID_MOE_HF_CONFIG, QUANT_NVFP4)

Applicability:
    Pure-CPU standalone example runnable via:
        python -m examples.multi_opt_comparison [--out-dir DIR]
    When ``--out-dir`` is omitted, prints a concise stdout summary without creating
    files. Optional ``simpy==4.1.2`` enables ``HeapScheduler == SimPyScheduler`` parity
    checking on sampled models.

Simplifications & Omissions:
    - Uses public geometry specs and synthetic speculative draft acceptance weights
      for pre-measurement structural comparison; live RTX 5090 D validation lives in
      ``experiments/qwen/``.
    - The speculative ``draft`` subsystem models a compact single-pass GEMM draft
      sharing the target GPU flows rather than a full multi-layer DFlash2 graph.
    - ``qos_guarded`` uses inline ``state_pool_gate@1`` + ``command_ring_buffer@1``
      backpressure rather than an externally armed ``qos_controller@1`` so that the
      canonical ``inputs`` arrival sequence stays byte-identical across all four
      variants (zero ``input_workload_changed`` flags).
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from examples.hybrid_moe_serving import HYBRID_MOE_HF_CONFIG, QUANT_NVFP4
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    ProbeCandidate,
    export_research_markdown,
    export_research_svg,
    plan_discriminating_probes,
)
from infrarig.library import (
    BF16,
    GPU,
    DispatchSpec,
    DraftMemorySpec,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    Workspace,
    derive_layer_params,
    device,
    estimate_draft_memory_bytes,
    estimate_memory_budget,
    subsystem,
)
from infrarig.library.blocks import (
    cached_serving_batcher,
    command_ring_buffer,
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
    state_pool_gate,
    step_finish,
)
from infrarig.library.research import VariantSpec, run_research_study

GPU_32GIB_REF = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=32 * 1024**3,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)

_KV_POOL_PAGES = 1024
_PAGE_SIZE = 16
_MAX_KV_PAGES_LIMIT = 960
# Colocated speculative draft footprint (weights + KV ring + CUDA graph / activation workspace).
_SPEC_DRAFT_ARCH = ModelArch(
    hidden_size=2048,
    num_layers=2,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=128,
    vocab_size=151_936,
    intermediate_size=2048,
)
_SPEC_DRAFT_QUANT = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16)
_SPEC_DRAFT_WORKSPACE_BYTES = 512 * 1024**2
_SPEC_DRAFT_MEMORY = DraftMemorySpec(
    arch=_SPEC_DRAFT_ARCH,
    quant=_SPEC_DRAFT_QUANT,
    kv_total_tokens=_KV_POOL_PAGES * _PAGE_SIZE,
    workspace_and_graph_bytes=_SPEC_DRAFT_WORKSPACE_BYTES,
)
# Shared-prefix + cold-prefix arrival sequence kept strictly identical across all 4 variants.
# Later shared_sys requests arrive after the first wave populates prefix_cache.
_REQUEST_ARRIVALS: tuple[tuple[int, str, int, int, str, int, int], ...] = (
    (0, "r0_warm_seed", 1024, 24, "shared_sys", 64, 0),
    (5_000_000, "r1_cold_burst", 2048, 24, "cold_a", 64, 0),
    (450_000_000, "r2_warm_hit_a", 1024, 24, "shared_sys", 64, 0),
    (460_000_000, "r3_warm_hit_b", 1024, 24, "shared_sys", 64, 0),
)


@subsystem
def _target_forward(w, dev, params):
    """Per-operator hybrid MoE target forward pipeline."""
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

    pipeline = [launch, elem, f_proj, gqa, l_proj, lin, moe, head]
    for upstream, downstream in zip(pipeline, pipeline[1:]):
        w.connect(upstream["next"], downstream["work"])
    w.connect(head["next"], fin["work"])
    return {"work": launch["work"], "done": fin["done"]}


@subsystem
def _draft_forward(w, dev):
    """Compact single-pass speculative draft subsystem sharing the target GPU flows."""
    scope = f"{dev.arch_family}0"
    draft_gemm = w.add(
        "draft_proj",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            layers=2,
            in_features=2048,
            out_features=2048,
            matrices=2,
        ),
        scope=scope,
    )
    draft_fin = w.add("draft_finish", step_finish(), scope=scope)
    w.connect(draft_gemm["next"], draft_fin["work"])
    return {"work": draft_gemm["work"], "done": draft_fin["done"]}


def _build_variant_workspace(variant_id: str, scenario: dict[str, Any]) -> Workspace:
    arch = ModelArch.from_hf_config(HYBRID_MOE_HF_CONFIG)
    eff = EfficiencySpec()
    params = derive_layer_params(
        arch,
        GPU_32GIB_REF,
        QUANT_NVFP4,
        ParallelSpec(tp=1, ep=1),
        eff,
        graph_max_tokens=32,
        routing_skew_bps=int(scenario.get("routing_skew_bps", 0)),
    )
    kv_bpt = params["summary"]["kv_bytes_per_token"]

    w = Workspace(
        metadata={
            "study": "multi_opt_comparison",
            "variant_id": variant_id,
            "scenario": scenario["name"],
            "evidence_tier": "first_principles_prediction",
        }
    )
    dev = w.add("gpu0", device(GPU_32GIB_REF))
    kv = w.pool("kv_pool", "page", _KV_POOL_PAGES)
    fwd = w.add("forward", _target_forward(dev, params))
    src = w.add("client", request_source(), scope="client")

    if variant_id == "baseline":
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=2048,
                max_num_seqs=2,
                page_size=_PAGE_SIZE,
                chunked_prefill=False,
                policy="prefill_first",
                allow_mixed_batch=False,
            ),
            scope="host",
        )
    elif variant_id == "spec_dflash":
        cache = w.add("radix", prefix_cache(kv), scope="gpu0")
        draft = w.add("draft", _draft_forward(dev))
        sched = w.add(
            "sched",
            spec_serving_batcher(
                kv,
                max_num_batched_tokens=2048,
                max_num_seqs=2,
                page_size=_PAGE_SIZE,
                chunked_prefill=True,
                policy="fcfs",
                allow_mixed_batch=True,
                spec_draft_tokens=3,
                spec_draft_steps=1,
                spec_accept_weights=list(scenario["spec_accept_weights"]),
                seed=42,
            ),
            scope="host",
        )
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        w.connect(sched["draft_dispatch"], draft["work"])
        w.connect(draft["done"], sched["draft_done"])
    elif variant_id == "prefix_chunk":
        cache = w.add("radix", prefix_cache(kv), scope="gpu0")
        sched = w.add(
            "sched",
            cached_serving_batcher(
                kv,
                max_num_batched_tokens=1024,
                max_num_seqs=2,
                page_size=_PAGE_SIZE,
                chunked_prefill=True,
                policy="fcfs",
                allow_mixed_batch=True,
            ),
            scope="host",
        )
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
    elif variant_id == "qos_guarded":
        cache = w.add("radix", prefix_cache(kv), scope="gpu0")
        state_pool = w.pool("state_pool", "slot", 2)
        cmd_ring = w.pool("cmd_ring", "slot", 2)
        gate = w.add(
            "headroom_gate",
            state_pool_gate(state_pool, slots_per_req=1, allow_prefix_cache=True),
            scope="host",
        )
        ring = w.add(
            "submit_ring",
            command_ring_buffer(
                cmd_ring,
                segments_per_prefill=1,
                segments_per_decode=1,
                sync_blocking=False,
                sched_fixed_ns=200_000,
                prep_fixed_ns=100_000,
                post_fixed_ns=100_000,
                kernels_per_step=8,
                eager_per_kernel_ns=20_000,
                graph_max_seqs=1,
                graph_replay_ns=10_000,
                graph_prefill=False,
            ),
            scope="host",
        )
        sched = w.add(
            "sched",
            cached_serving_batcher(
                kv,
                max_num_batched_tokens=1024,
                max_num_seqs=1,
                page_size=_PAGE_SIZE,
                chunked_prefill=True,
                policy="decode_first",
                allow_mixed_batch=True,
            ),
            scope="host",
        )
        w.connect(src["send"], gate["arrive"])
        w.connect(gate["admitted"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["completed"], gate["release"])
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        w.connect(sched["dispatch"], ring["work"])
        w.connect(ring["issue"], fwd["work"])
        w.connect(fwd["done"], ring["segment_done"])
        w.connect(ring["done"], sched["step_done"])
    else:
        raise ValueError(f"unknown variant_id: {variant_id!r}")

    if variant_id != "qos_guarded":
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], fwd["work"])
        w.connect(fwd["done"], sched["step_done"])

    for at_ns, rid, prompt_toks, out_toks, prefix_key, _bpt, prio in _REQUEST_ARRIVALS:
        w.send(at_ns, src["arrive"], (rid, prompt_toks, out_toks, prefix_key, kv_bpt, prio))
    return w


def _extract_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del params, scenario
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    reqs = sched_rep["requests"]

    end_ns = Fraction(report["simulation_end_ns"])
    makespan_ms = end_ns / Fraction(1_000_000)

    ttfts = [Fraction(r["ttft_ns"]) / Fraction(1_000_000) for r in reqs.values()]
    mean_ttft_ms = sum(ttfts, Fraction(0)) / Fraction(len(ttfts))

    tpots = []
    for _at, rid, _p, out_toks, _pk, _bpt, _prio in _REQUEST_ARRIVALS:
        r = reqs[rid]
        dec = max(1, out_toks - 1)
        tpots.append(Fraction(r["completed_ns"] - r["ttft_ns"], dec) / Fraction(1_000_000))
    tpots_sorted = sorted(tpots)
    p95_tpot_ms = tpots_sorted[-1]

    peak_kv_pages = Fraction(int(sched_rep["peak_kv_pages_used"]))
    return (
        {
            "makespan_ms": makespan_ms,
            "mean_ttft_ms": mean_ttft_ms,
            "p95_tpot_ms": p95_tpot_ms,
            "peak_kv_pages": peak_kv_pages,
        },
        {
            "peak_kv_pages": peak_kv_pages,
            "cache_l1_hits": int(sched_rep.get("cache_l1_hits", 0)),
        },
    )


def _hypothesis_and_probe_fixtures() -> tuple[
    list[HypothesisSpec],
    dict[str, dict[str, float]],
    list[ObservationAnchor],
    list[ProbeCandidate],
    dict[str, dict[str, dict[str, float]]],
]:
    """Define competing hypotheses, post-probe anchor observations, and candidate probes."""
    hypotheses = [
        HypothesisSpec(
            hypothesis_id="H_spec_high_accept",
            description="High speculative acceptance rate (>2.5 tok/step) makes spec_dflash optimal.",
            prior_weight=1.0,
            assumptions=("draft_accept_mean >= 2.5", "shared_gpu_draft_overhead <= 15%"),
            predicted_decision="spec_dflash",
        ),
        HypothesisSpec(
            hypothesis_id="H_spec_mid_accept",
            description="Moderate acceptance (~1.9 tok/step) still favors spec_dflash on decode.",
            prior_weight=1.0,
            assumptions=("draft_accept_mean ~ 1.9", "prefix_hit_rate >= 0.5"),
            predicted_decision="spec_dflash",
        ),
        HypothesisSpec(
            hypothesis_id="H_prefix_only_wins",
            description="Low draft acceptance (<1.0 tok/step) leaves prefix_chunk faster overall.",
            prior_weight=1.0,
            assumptions=("draft_accept_mean < 1.0", "warm_prefix_dominates_ttft"),
            predicted_decision="prefix_chunk",
        ),
    ]
    anchor_predictions = {
        "H_spec_high_accept": {"p1_draft_tpot_ratio": 0.58},
        "H_spec_mid_accept": {"p1_draft_tpot_ratio": 0.64},
        "H_prefix_only_wins": {"p1_draft_tpot_ratio": 1.08},
    }
    # Observed synthetic pilot anchor falsifies H_prefix_only_wins; two surviving hypotheses
    # agree on spec_dflash so hypothesis_convergence passes while ranked_probes remains populated.
    observations = [
        ObservationAnchor(
            anchor_id="p1_draft_tpot_ratio",
            metric="decode_tpot_ratio_vs_baseline",
            observed_value=0.61,
            rel_tol=0.12,
            unit="ratio",
        ),
    ]
    probes = [
        ProbeCandidate(
            probe_id="probe_long_decode_accept",
            description="Run 64-token decode micro-probe measuring draft acceptance and TPOT ratio.",
            cost=1.0,
            metrics=("decode_tpot_ratio_vs_baseline",),
            params={"output_tokens": 64, "prompt_tokens": 1024},
        ),
        ProbeCandidate(
            probe_id="probe_warm_prefix_ttft",
            description="Run warm-prefix repeat prompt measuring TTFT skip ratio.",
            cost=0.8,
            metrics=("warm_ttft_ratio_vs_baseline",),
            params={"output_tokens": 4, "prompt_tokens": 2048},
        ),
        ProbeCandidate(
            probe_id="probe_burst_concurrency",
            description="Run burst arrival probe exposing admission cap and tail latency.",
            cost=2.0,
            metrics=("p95_tail_ratio_vs_baseline",),
            params={"concurrency": 4, "output_tokens": 32},
        ),
    ]
    probe_predictions = {
        "H_spec_high_accept": {
            "probe_long_decode_accept": {"decode_tpot_ratio_vs_baseline": 0.54},
            "probe_warm_prefix_ttft": {"warm_ttft_ratio_vs_baseline": 0.38},
            "probe_burst_concurrency": {"p95_tail_ratio_vs_baseline": 0.72},
        },
        "H_spec_mid_accept": {
            "probe_long_decode_accept": {"decode_tpot_ratio_vs_baseline": 0.68},
            "probe_warm_prefix_ttft": {"warm_ttft_ratio_vs_baseline": 0.39},
            "probe_burst_concurrency": {"p95_tail_ratio_vs_baseline": 0.75},
        },
        "H_prefix_only_wins": {
            "probe_long_decode_accept": {"decode_tpot_ratio_vs_baseline": 1.12},
            "probe_warm_prefix_ttft": {"warm_ttft_ratio_vs_baseline": 0.37},
            "probe_burst_concurrency": {"p95_tail_ratio_vs_baseline": 0.96},
        },
    }
    return hypotheses, anchor_predictions, observations, probes, probe_predictions


def _spec_draft_memory_summary() -> dict[str, Any]:
    """Compute honest full draft VRAM (weights + draft KV ring + runtime workspace) vs weight-only."""
    target_arch = ModelArch.from_hf_config(HYBRID_MOE_HF_CONFIG)
    target_summary = derive_layer_params(
        target_arch, GPU_32GIB_REF, QUANT_NVFP4, ParallelSpec(tp=1, ep=1), EfficiencySpec()
    )["summary"]
    draft_full = estimate_draft_memory_bytes(_SPEC_DRAFT_MEMORY, GPU_32GIB_REF)
    weight_only_spec = DraftMemorySpec(
        arch=_SPEC_DRAFT_ARCH,
        quant=_SPEC_DRAFT_QUANT,
        kv_total_tokens=0,
        workspace_and_graph_bytes=0,
    )
    draft_weight_only = estimate_draft_memory_bytes(weight_only_spec, GPU_32GIB_REF)
    target_with_draft = estimate_memory_budget(
        target_summary,
        GPU_32GIB_REF,
        kv_total_tokens=_KV_POOL_PAGES * _PAGE_SIZE,
        draft_memory=_SPEC_DRAFT_MEMORY,
    )
    full_b = int(draft_full["total_bytes"])
    weight_b = int(draft_weight_only["total_bytes"])
    non_weight_b = full_b - weight_b
    return {
        "full_draft_bytes": full_b,
        "weight_only_bytes": weight_b,
        "kv_pool_bytes": int(draft_full["kv_pool_bytes"]),
        "recurrent_pool_bytes": int(draft_full["recurrent_pool_bytes"]),
        "workspace_and_graph_bytes": int(draft_full["workspace_and_graph_bytes"]),
        "non_weight_draft_bytes": non_weight_b,
        "weight_only_underestimation_pct": round(100.0 * non_weight_b / max(1, full_b), 2),
        "weight_only_warnings": list(draft_weight_only["warnings"]),
        "target_plus_draft_budget": target_with_draft.to_dict(),
    }


def run_study(*, verify_simpy_sample: int = 2) -> dict[str, Any]:
    """Execute Workflow 2 multi-optimization structural comparison and return ``schema: 1`` report."""
    draft_mem = _spec_draft_memory_summary()
    variants = [
        VariantSpec(
            variant_id="baseline",
            label="Autoregressive Baseline (no cache, non-mixed)",
            build_model=lambda s: _build_variant_workspace("baseline", s),
            evidence="workspace_des",
            assumptions=("NVFP4 weights, no prefix cache, no speculative draft"),
            metric_focus=("baseline_reference",),
            params={"opt_family": "autoregressive"},
        ),
        VariantSpec(
            variant_id="spec_dflash",
            label="Speculative Draft+Verify (DFlash-style + prefix cache)",
            build_model=lambda s: _build_variant_workspace("spec_dflash", s),
            evidence="workspace_des",
            assumptions=(
                "shared GPU flows for draft & verify",
                "synthetic acceptance weights",
                "full DraftMemorySpec VRAM accounting (weights + draft KV ring + runtime workspace)",
            ),
            metric_focus=("p95_tpot_ms", "makespan_ms"),
            params={
                "opt_family": "speculative",
                "spec_draft_tokens": 3,
                "draft_memory_bytes": draft_mem["full_draft_bytes"],
                "draft_weight_bytes": draft_mem["weight_only_bytes"],
                "draft_kv_pool_bytes": draft_mem["kv_pool_bytes"],
                "draft_workspace_and_graph_bytes": draft_mem["workspace_and_graph_bytes"],
            },
        ),
        VariantSpec(
            variant_id="prefix_chunk",
            label="Chunked-Prefill + Prefix Caching (FCFS)",
            build_model=lambda s: _build_variant_workspace("prefix_chunk", s),
            evidence="workspace_des",
            assumptions=("page-aligned prefix reuse", "mixed prefill+decode budget=1024"),
            metric_focus=("mean_ttft_ms", "makespan_ms"),
            params={"opt_family": "prefix_chunk", "chunk_size": 1024},
        ),
        VariantSpec(
            variant_id="qos_guarded",
            label="Headroom-Guarded Admission + Ring Backpressure",
            build_model=lambda s: _build_variant_workspace("qos_guarded", s),
            evidence="workspace_des",
            assumptions=(
                "state_pool_gate FIFO headroom guard",
                "command_ring_buffer backpressure (admission_cap=1)",
                "identical inputs sequence preserved vs baseline",
            ),
            metric_focus=("peak_kv_pages", "p95_tpot_ms"),
            params={"opt_family": "qos_guarded", "admission_cap": 1},
        ),
    ]
    scenarios = {
        "balanced_accept": {
            "name": "balanced_accept",
            "spec_accept_weights": (10, 25, 35, 30),
            "routing_skew_bps": 0,
        },
        "skewed_low_accept": {
            "name": "skewed_low_accept",
            "spec_accept_weights": (40, 35, 20, 5),
            "routing_skew_bps": 3500,
        },
    }
    objectives = [
        ObjectiveSpec("makespan_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("mean_ttft_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("p95_tpot_ms", "lower", "ms/tok", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("peak_kv_pages", "lower", "page", "memory_pool", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec("peak_kv_pages", "<=", _MAX_KV_PAGES_LIMIT, "page", hard=True),
    ]

    hypotheses, anchor_preds, observations, probes, probe_preds = _hypothesis_and_probe_fixtures()
    # Pre-probe VoI plan (before p1 observation) showcases decision-flipping bonus scoring.
    pre_probe_plan = plan_discriminating_probes(
        hypotheses,
        probe_preds,
        probes,
        decision_regret_span=0.35,
    )

    report = run_research_study(
        variants,
        _extract_metrics,
        baseline_id="baseline",
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=2,
        tie_fraction=0.03,
        study_kind="optimization_comparison",
        diff_scenario_id="balanced_accept",
        hypotheses=hypotheses,
        anchor_predictions=anchor_preds,
        observations=observations,
        probes=probes,
        probe_predictions=probe_preds,
        verify_simpy_sample=verify_simpy_sample,
    )
    report["metadata"]["pre_probe_voi_plan"] = pre_probe_plan
    report["metadata"]["spec_draft_memory"] = draft_mem
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_summary(report: dict[str, Any]) -> None:
    sl = report["shortlist"]
    pre_top = report["metadata"]["pre_probe_voi_plan"]["top_probe_id"]
    dm = report["metadata"]["spec_draft_memory"]
    diffs = report["model_diffs"]
    mib = 1024**2
    print(f"InfraRig v0.3B Multi-Optimization Study (study_kind={report['study_kind']})")
    print(f"  variants: {[v['variant_id'] for v in report['variants']]}")
    print(f"  model_diffs_high_flags: { {k: v['summary_counts']['risk_flags_high'] for k, v in diffs.items()} }")
    print(
        f"  spec_dflash draft VRAM: {dm['full_draft_bytes'] / mib:.1f} MiB "
        f"(weights={dm['weight_only_bytes'] / mib:.1f} MiB, "
        f"kv_ring={dm['kv_pool_bytes'] / mib:.1f} MiB, "
        f"workspace={dm['workspace_and_graph_bytes'] / mib:.1f} MiB)"
    )
    print(f"  shortlist (K={sl['budget_k']}): {sl['shortlist_ids']} (worst_case_regret={sl['worst_case_regret']:.4f})")
    print(f"  pre_probe_top_voi: {pre_top} | post_probe_live: {report['hypothesis_evaluation']['live_hypothesis_ids']}")
    print(f"  checklist_passed: {report['checklist_passed']} (simpy_parity={report['simpy_parity']['status']})")
    print(f"  study_digest: {report['study_digest']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InfraRig v0.3B multi-optimization structural comparison example."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write JSON, Markdown, and tradeoff SVG artifacts.",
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
        (args.out_dir / "multi_opt_comparison.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (args.out_dir / "multi_opt_comparison.md").write_text(
            export_research_markdown(report),
            encoding="utf-8",
        )
        (args.out_dir / "multi_opt_comparison_tradeoff.svg").write_text(
            export_research_svg(report, mode="tradeoff"),
            encoding="utf-8",
        )
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
