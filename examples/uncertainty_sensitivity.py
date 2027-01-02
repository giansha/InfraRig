"""Standalone InfraRig v0.3B no-prior uncertainty sensitivity example.

Mathematical Model:
    Demonstrates two pure-CPU, deterministic physical-domain sensitivity sweeps
    powered by ``run_uncertainty_sensitivity()`` with zero assumed prior density:

    1. **Case A — Speculative Decoding Acceptance Distribution (No Prior)**:
       Compares Autoregressive Baseline (``ar_baseline``) against DFlash2-style
       Speculative Decoding (``spec_dflash2``, ``spec_draft_tokens=7``, colocated
       draft subsystem sharing the same GPU compute/memory flows and full
       ``DraftMemorySpec`` VRAM accounting) across
       ``spec_accept_factor(draft_tokens=7, mean_points=5, include_bimodal=True)``.
       Spans the full physical support ``[1.0, 8.0]`` tokens/verify step (confirming
       reference anchor ``7.53`` lies inside the envelope without treating it as a
       prior) plus a matched-mean ``concentrated`` (``kappa=16.0``) vs
       ``bimodal_ceiling`` (``kappa=0.35``) shape pair at ``mean=6.25``. Detects the
       AR <-> DFlash2 ranking reversal bracket and bridges auto-synthesized
       ``regime_hypotheses`` via ``regime_hypotheses_as_specs()`` into
       ``plan_discriminating_probes()``.

    2. **Case B — Sparse Attention Indexing (No Prior)**:
       Compares Dense Full Causal Attention (``dense_full_attn``, ``kv_budget=0``)
       against Sparse Indexed Attention (``sparse_indexed_attn``,
       ``gqa_attention_op@1`` with ``kv_budget = max(1, round(L_prompt * r))``,
       ``tile_union_factor = u``, plus a score-only ``attn_indexer`` with
       ``include_pv=False, kv_stride=4``) on a 12-layer full-attention long-context
       prefill (``L_prompt=32768``). Sweeps both ``sparse_attention_factor``
       (``r in [0.05, 1.0]`` with matched-retention ``clustered`` vs ``scattered``
       tile-union shape check) and ``tile_union_factor_spec`` (``u in [1.0, 4.0]``
       at nominal ``r=0.25``), exposing where sparse wins versus reverses back to
       dense as retention or scattered tile-union grows.

Reference(s):
    - docs/zh/CONSTRAINED_DSE.md and docs/zh/MIGRATION_AND_REVIEW.md
    - infrarig/analysis/uncertainty.py (Layer 1 uncertainty kernel)
    - infrarig/library/research.py (``run_uncertainty_sensitivity``)
    - infrarig/library/arch.py (``DraftMemorySpec``, ``estimate_draft_memory_bytes``)
    - examples/hybrid_moe_serving.py (``HYBRID_MOE_HF_CONFIG``, ``QUANT_NVFP4``)

Applicability:
    Pure-CPU standalone example runnable via:
        python -m examples.uncertainty_sensitivity [--out-dir DIR]
    When ``--out-dir`` is provided, writes strictly JSON-safe
    (``allow_nan=False``) results plus Markdown reports and pure-SVG sensitivity
    curves for both cases. Optional ``simpy==4.1.2`` enables
    ``HeapScheduler == SimPyScheduler`` parity checks.

Simplifications & Omissions:
    - All outputs are deterministic physical-domain envelopes, NOT statistical
      confidence intervals or Bayesian posteriors.
    - Uses synthetic public hardware specs and uncalibrated roofline efficiency
      defaults (``EfficiencySpec()``) rather than live GPU measurements.
    - Case A models the draft head as a compact 5-layer shared-flow GEMM draft
      and keeps the request arrival sequence byte-identical across variants.
    - Case B uses scalar retention ratio ``r`` and uniform page-union factor
      ``u`` rather than per-layer or per-head token sparsity patterns.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from examples.hybrid_moe_serving import HYBRID_MOE_HF_CONFIG, QUANT_NVFP4
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.research import ProbeCandidate, plan_discriminating_probes
from infrarig.analysis.uncertainty import (
    export_uncertainty_markdown,
    export_uncertainty_svg,
    regime_hypotheses_as_specs,
    sparse_attention_factor,
    spec_accept_factor,
    tile_union_factor_spec,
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
    VariantSpec,
    Workspace,
    derive_layer_params,
    device,
    estimate_draft_memory_bytes,
    run_uncertainty_sensitivity,
    subsystem,
)
from infrarig.library.blocks import (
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

GPU_32GIB_REF = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={"fp8": 419_000, "fp4": 1_187_500},
    memory_bytes=32 * 1024**3,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
)

# Case A geometry: Hybrid MoE target + compact 5-layer DFlash2-style colocated draft.
_CASE_A_KV_PAGES = 1024
_CASE_A_PAGE_SIZE = 16
_CASE_A_DRAFT_TOKENS = 7
_CASE_A_REF_ANCHOR = 7.53
_CASE_A_REQUESTS: tuple[tuple[int, str, int, int, str, int], ...] = (
    (0, "r0_decode_a", 512, 96, "cold_a", 0),
    (2_000_000, "r1_decode_b", 512, 96, "cold_b", 0),
)
_CASE_A_DRAFT_ARCH = ModelArch(
    hidden_size=2048,
    num_layers=5,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=128,
    vocab_size=151_936,
    intermediate_size=6144,
)
_CASE_A_DRAFT_MEMORY = DraftMemorySpec(
    arch=_CASE_A_DRAFT_ARCH,
    quant=QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16),
    kv_total_tokens=_CASE_A_KV_PAGES * _CASE_A_PAGE_SIZE,
    workspace_and_graph_bytes=512 * 1024**2,
)

# Case B geometry: 12-layer full-attention long-context prefill where attention dominates runtime.
_CASE_B_PROMPT_TOKENS = 32_768
_CASE_B_OUT_TOKENS = 4
_CASE_B_KV_PAGES = 4096
_CASE_B_PAGE_SIZE = 16
_CASE_B_NOMINAL_RETENTION = 0.25
_CASE_B_REQUESTS: tuple[tuple[int, str, int, int, str, int], ...] = (
    (0, "r0_long_ctx", _CASE_B_PROMPT_TOKENS, _CASE_B_OUT_TOKENS, "long_doc", 0),
)
_CASE_B_DENSE_ARCH = ModelArch(
    hidden_size=2048,
    num_layers=12,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=128,
    vocab_size=32_000,
    intermediate_size=5632,
)
_CASE_B_QUANT = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16)


@subsystem
def _case_a_target_forward(w, dev, params):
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
def _case_a_draft_forward(w, dev):
    """Compact 5-layer DFlash2-style draft subsystem sharing target GPU flows."""
    scope = f"{dev.arch_family}0"
    draft_gemm = w.add(
        "draft_ffn",
        gemm_op(
            dev.compute("matmul"),
            dev.memory(),
            layers=5,
            in_features=2048,
            out_features=6144,
            matrices=3,
            weight_bits=16,
            act_bits=16,
        ),
        scope=scope,
    )
    draft_fin = w.add("draft_finish", step_finish(), scope=scope)
    w.connect(draft_gemm["next"], draft_fin["work"])
    return {"work": draft_gemm["work"], "done": draft_fin["done"]}


def _build_case_a_workspace(variant_id: str, scenario: dict[str, Any]) -> Workspace:
    arch = ModelArch.from_hf_config(HYBRID_MOE_HF_CONFIG)
    params = derive_layer_params(
        arch,
        GPU_32GIB_REF,
        QUANT_NVFP4,
        ParallelSpec(tp=1, ep=1),
        EfficiencySpec(),
        graph_max_tokens=32,
    )
    kv_bpt = params["summary"]["kv_bytes_per_token"]

    w = Workspace(
        metadata={
            "study": "uncertainty_sensitivity_case_a",
            "variant_id": variant_id,
            "evidence_tier": "first_principles_prediction",
        }
    )
    dev = w.add("gpu0", device(GPU_32GIB_REF))
    kv = w.pool("kv_pool", "page", _CASE_A_KV_PAGES)
    fwd = w.add("forward", _case_a_target_forward(dev, params))
    src = w.add("client", request_source(), scope="client")

    if variant_id == "ar_baseline":
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=2048,
                max_num_seqs=2,
                page_size=_CASE_A_PAGE_SIZE,
                chunked_prefill=False,
                policy="prefill_first",
                allow_mixed_batch=False,
            ),
            scope="host",
        )
    elif variant_id == "spec_dflash2":
        cache = w.add("radix", prefix_cache(kv), scope="gpu0")
        draft = w.add("draft", _case_a_draft_forward(dev))
        sched = w.add(
            "sched",
            spec_serving_batcher(
                kv,
                max_num_batched_tokens=2048,
                max_num_seqs=2,
                page_size=_CASE_A_PAGE_SIZE,
                chunked_prefill=False,
                policy="prefill_first",
                allow_mixed_batch=False,
                spec_draft_tokens=int(scenario["spec_draft_tokens"]),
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
    else:
        raise ValueError(f"unknown Case A variant_id: {variant_id!r}")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    for at_ns, rid, prompt_toks, out_toks, prefix_key, prio in _CASE_A_REQUESTS:
        w.send(at_ns, src["arrive"], (rid, prompt_toks, out_toks, prefix_key, kv_bpt, prio))
    return w


def _extract_case_a_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del params, scenario
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    reqs = sched_rep["requests"]

    makespan_ms = Fraction(report["simulation_end_ns"]) / Fraction(1_000_000)
    tpots = [
        Fraction(reqs[rid]["completed_ns"] - reqs[rid]["ttft_ns"], max(1, out_toks - 1))
        / Fraction(1_000_000)
        for _at, rid, _p, out_toks, _pk, _prio in _CASE_A_REQUESTS
    ]
    mean_tpot_ms = sum(tpots, Fraction(0)) / Fraction(len(tpots))
    peak_kv_pages = Fraction(int(sched_rep["peak_kv_pages_used"]))
    return (
        {
            "makespan_ms": makespan_ms,
            "mean_tpot_ms": mean_tpot_ms,
            "peak_kv_pages": peak_kv_pages,
        },
        {"peak_kv_pages": peak_kv_pages},
    )


def run_case_a(*, verify_simpy_sample: int = 2) -> dict[str, Any]:
    """Run Case A: no-prior speculative acceptance sweep across full physical [1, 8]."""
    draft_info = estimate_draft_memory_bytes(_CASE_A_DRAFT_MEMORY, GPU_32GIB_REF)
    factor = spec_accept_factor(
        name="spec_accept",
        draft_tokens=_CASE_A_DRAFT_TOKENS,
        mean_points=5,
        include_bimodal=True,
    )
    variants = [
        VariantSpec(
            variant_id="ar_baseline",
            label="Autoregressive Baseline (no draft)",
            build_model=lambda s: _build_case_a_workspace("ar_baseline", s),
            evidence="workspace_des",
            assumptions=("NVFP4 target, zero speculative draft overhead",),
            metric_focus=("makespan_ms", "mean_tpot_ms"),
            params={"opt_family": "autoregressive"},
        ),
        VariantSpec(
            variant_id="spec_dflash2",
            label="DFlash2-style Speculative Decoding (K=7)",
            build_model=lambda s: _build_case_a_workspace("spec_dflash2", s),
            evidence="workspace_des",
            assumptions=(
                "shared GPU flows for draft & verify",
                "full DraftMemorySpec VRAM accounting (weights + KV ring + workspace)",
            ),
            metric_focus=("makespan_ms", "mean_tpot_ms"),
            params={
                "opt_family": "speculative",
                "spec_draft_tokens": _CASE_A_DRAFT_TOKENS,
                "draft_memory_bytes": int(draft_info["total_bytes"]),
            },
        ),
    ]
    objectives = [
        ObjectiveSpec("makespan_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("mean_tpot_ms", "lower", "ms/tok", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("peak_kv_pages", "lower", "page", "memory_pool", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec("peak_kv_pages", "<=", _CASE_A_KV_PAGES, "page", hard=True),
    ]

    result = run_uncertainty_sensitivity(
        variants,
        _extract_case_a_metrics,
        factors=[factor],
        baseline_id="ar_baseline",
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="makespan_ms",
        verify_simpy_sample=verify_simpy_sample,
    )

    # Bridge auto-synthesized regime_hypotheses into Layer 1 VoI probe planning.
    hyp_specs = regime_hypotheses_as_specs(result["sensitivity_report"])
    probes = [
        ProbeCandidate(
            probe_id="probe_accept_length",
            description="Single 96-token decode probe measuring empirical acceptance tokens/step.",
            cost=1.0,
            metrics=("mean_accept_tokens",),
            params={"output_tokens": 96},
        ),
        ProbeCandidate(
            probe_id="probe_prefill_only",
            description="Short 4-token prefill latency probe (insensitive to decode acceptance).",
            cost=0.8,
            metrics=("prefill_ttft_ms",),
            params={"output_tokens": 4},
        ),
    ]
    probe_predictions: dict[str, dict[str, dict[str, float]]] = {}
    for h in hyp_specs:
        if h.predicted_decision == "ar_baseline":
            probe_predictions[h.hypothesis_id] = {
                "probe_accept_length": {"mean_accept_tokens": 1.15},
                "probe_prefill_only": {"prefill_ttft_ms": 18.0},
            }
        else:
            probe_predictions[h.hypothesis_id] = {
                "probe_accept_length": {"mean_accept_tokens": 5.50},
                "probe_prefill_only": {"prefill_ttft_ms": 18.2},
            }
    voi_plan = (
        plan_discriminating_probes(
            hyp_specs,
            probe_predictions,
            probes,
            decision_regret_span=0.50,
        )
        if len(hyp_specs) >= 2
        else None
    )

    bounds = factor.bounds
    result["draft_memory_breakdown"] = draft_info
    result["reference_anchor_check"] = {
        "anchor_value": _CASE_A_REF_ANCHOR,
        "factor_bounds": [bounds[0], bounds[1]],
        "in_envelope": bool(bounds[0] <= _CASE_A_REF_ANCHOR <= bounds[1]),
        "note": "Checked post-hoc for domain coverage only; NOT used as a prior.",
    }
    result["voi_probe_plan"] = voi_plan
    return result


@subsystem
def _case_b_attention_forward(w, dev, params, *, use_indexer: bool):
    """Long-context full-attention forward pipeline with optional sparse KV indexer."""
    scope = f"{dev.arch_family}0"
    launch = w.add("launch", launch_overhead_op(**params["launch"]), scope=scope)
    elem = w.add("elementwise", elementwise_op(dev.memory(), **params["elementwise"]), scope=scope)
    f_proj = w.add(
        "full_proj",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["full_proj"]),
        scope=scope,
    )
    ffn = w.add(
        "dense_ffn",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["dense_ffn"]),
        scope=scope,
    )
    head = w.add(
        "lm_head",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["lm_head"]),
        scope=scope,
    )
    fin = w.add("finish", step_finish(), scope=scope)

    pipeline: list[Any] = [launch, elem, f_proj]
    if use_indexer:
        indexer = w.add(
            "attn_indexer",
            gqa_attention_op(dev.compute("attention"), dev.memory(), **params["attn_indexer"]),
            scope=scope,
        )
        pipeline.append(indexer)
    gqa = w.add(
        "gqa",
        gqa_attention_op(dev.compute("attention"), dev.memory(), **params["gqa_attention"]),
        scope=scope,
    )
    pipeline.extend([gqa, ffn, head])
    for upstream, downstream in zip(pipeline, pipeline[1:]):
        w.connect(upstream["next"], downstream["work"])
    w.connect(head["next"], fin["work"])
    return {"work": launch["work"], "done": fin["done"]}


def _build_case_b_workspace(variant_id: str, scenario: dict[str, Any]) -> Workspace:
    if variant_id == "dense_full_attn":
        arch = _CASE_B_DENSE_ARCH
        tile_union: float | str = 1
        use_indexer = False
    elif variant_id == "sparse_indexed_attn":
        ret = float(scenario["sparse_kv_retention"])
        tu_raw = float(scenario["attn_tile_union_factor"])
        kv_budget = max(1, int(round(_CASE_B_PROMPT_TOKENS * ret)))
        tu_frac = Fraction(tu_raw).limit_denominator(1000)
        tile_union = tu_frac.numerator if tu_frac.denominator == 1 else f"{tu_frac.numerator}/{tu_frac.denominator}"
        arch = ModelArch(
            hidden_size=_CASE_B_DENSE_ARCH.hidden_size,
            num_layers=_CASE_B_DENSE_ARCH.num_layers,
            num_q_heads=_CASE_B_DENSE_ARCH.num_q_heads,
            num_kv_heads=_CASE_B_DENSE_ARCH.num_kv_heads,
            head_dim=_CASE_B_DENSE_ARCH.head_dim,
            vocab_size=_CASE_B_DENSE_ARCH.vocab_size,
            intermediate_size=_CASE_B_DENSE_ARCH.intermediate_size,
            attn_kv_budget=kv_budget,
            indexer_num_heads=16,
            indexer_kv_heads=2,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
        )
        use_indexer = True
    else:
        raise ValueError(f"unknown Case B variant_id: {variant_id!r}")

    params = derive_layer_params(
        arch,
        GPU_32GIB_REF,
        _CASE_B_QUANT,
        ParallelSpec(tp=1, ep=1),
        EfficiencySpec(),
        attn_tile_union_factor=tile_union,
    )
    kv_bpt = params["summary"]["kv_bytes_per_token"]

    w = Workspace(
        metadata={
            "study": "uncertainty_sensitivity_case_b",
            "variant_id": variant_id,
            "evidence_tier": "first_principles_prediction",
        }
    )
    dev = w.add("gpu0", device(GPU_32GIB_REF))
    kv = w.pool("kv_pool", "page", _CASE_B_KV_PAGES)
    fwd = w.add("forward", _case_b_attention_forward(dev, params, use_indexer=use_indexer))
    src = w.add("client", request_source(), scope="client")
    sched = w.add(
        "sched",
        serving_batcher(
            kv,
            max_num_batched_tokens=_CASE_B_PROMPT_TOKENS,
            max_num_seqs=1,
            page_size=_CASE_B_PAGE_SIZE,
            chunked_prefill=False,
            policy="prefill_first",
            allow_mixed_batch=False,
        ),
        scope="host",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    for at_ns, rid, prompt_toks, out_toks, prefix_key, prio in _CASE_B_REQUESTS:
        w.send(at_ns, src["arrive"], (rid, prompt_toks, out_toks, prefix_key, kv_bpt, prio))
    return w


def _extract_case_b_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del params, scenario
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    reqs = sched_rep["requests"]
    makespan_ms = Fraction(report["simulation_end_ns"]) / Fraction(1_000_000)
    ttft_ms = Fraction(reqs["r0_long_ctx"]["ttft_ns"]) / Fraction(1_000_000)
    peak_kv_pages = Fraction(int(sched_rep["peak_kv_pages_used"]))
    return (
        {
            "makespan_ms": makespan_ms,
            "ttft_ms": ttft_ms,
            "peak_kv_pages": peak_kv_pages,
        },
        {"peak_kv_pages": peak_kv_pages},
    )


def run_case_b(*, verify_simpy_sample: int = 2) -> dict[str, Any]:
    """Run Case B: no-prior sparse attention retention & tile-union sweeps."""
    retention_factor = sparse_attention_factor(
        name="sparse_kv_retention",
        min_retention=0.05,
        max_retention=1.0,
        n_points=5,
        include_tile_union=True,
    )
    tile_union_factor = tile_union_factor_spec(
        name="attn_tile_union_factor",
        lo=1.0,
        hi=4.0,
        n_points=5,
    )
    variants = [
        VariantSpec(
            variant_id="dense_full_attn",
            label="Dense Full Causal Attention (kv_budget=0)",
            build_model=lambda s: _build_case_b_workspace("dense_full_attn", s),
            evidence="workspace_des",
            assumptions=("exact dense causal attention", "zero indexer overhead"),
            metric_focus=("makespan_ms", "ttft_ms"),
            params={"opt_family": "dense_attention"},
        ),
        VariantSpec(
            variant_id="sparse_indexed_attn",
            label="Sparse Indexed Attention (kv_budget + score-only indexer)",
            build_model=lambda s: _build_case_b_workspace("sparse_indexed_attn", s),
            evidence="workspace_des",
            assumptions=(
                "score-only indexer (include_pv=False, kv_stride=4)",
                "uniform retention ratio and page-union multiplier",
            ),
            metric_focus=("makespan_ms", "ttft_ms"),
            params={"opt_family": "sparse_attention"},
        ),
    ]
    objectives = [
        ObjectiveSpec("makespan_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("ttft_ms", "lower", "ms", "prefill", tie_fraction=0.03),
        ObjectiveSpec("peak_kv_pages", "lower", "page", "memory_pool", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec("peak_kv_pages", "<=", _CASE_B_KV_PAGES, "page", hard=True),
    ]
    return run_uncertainty_sensitivity(
        variants,
        _extract_case_b_metrics,
        factors=[retention_factor, tile_union_factor],
        baseline_id="dense_full_attn",
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        nominal={
            "sparse_kv_retention": _CASE_B_NOMINAL_RETENTION,
            "attn_tile_union_factor": 1.0,
        },
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="makespan_ms",
        verify_simpy_sample=verify_simpy_sample,
    )


def run_study(*, verify_simpy_sample: int = 2) -> dict[str, Any]:
    """Execute both Case A (speculative decoding) and Case B (sparse attention) sweeps."""
    case_a = run_case_a(verify_simpy_sample=verify_simpy_sample)
    case_b = run_case_b(verify_simpy_sample=verify_simpy_sample)
    bundle: dict[str, Any] = {
        "schema": 1,
        "study": "uncertainty_sensitivity",
        "prior_mode": "no_prior_physical_envelope",
        "case_a_spec_decode": case_a,
        "case_b_sparse_attention": case_b,
    }
    json.dumps(bundle, sort_keys=True, allow_nan=False)
    return bundle


def _print_summary(bundle: dict[str, Any]) -> None:
    ca = bundle["case_a_spec_decode"]
    ca_sens = ca["sensitivity_report"]
    ca_revs = ca_sens["factor_sweeps"]["spec_accept"]["ranking_reversals"]
    ca_shapes = ca_sens["shape_sensitivity"]
    ca_anchor = ca["reference_anchor_check"]
    ca_dm = ca["draft_memory_breakdown"]
    ca_voi = ca["voi_probe_plan"]

    cb = bundle["case_b_sparse_attention"]
    cb_sens = cb["sensitivity_report"]
    cb_ret_revs = cb_sens["factor_sweeps"]["sparse_kv_retention"]["ranking_reversals"]
    cb_tu_revs = cb_sens["factor_sweeps"]["attn_tile_union_factor"]["ranking_reversals"]
    cb_shapes = cb_sens["shape_sensitivity"]

    mib = 1024**2
    print("InfraRig v0.3B No-Prior Uncertainty Sensitivity Study")
    print("  Case A (Speculative Acceptance [1.0, 8.0], no prior):")
    print(f"    reversals: {[(r['left_winner'], r['right_winner'], r['lo_val'], r['hi_val']) for r in ca_revs]}")
    print(f"    shape_pairs: {len(ca_shapes)} (flipped={[s['winner_flipped'] for s in ca_shapes]})")
    print(
        f"    anchor {ca_anchor['anchor_value']} in {ca_anchor['factor_bounds']}: "
        f"{ca_anchor['in_envelope']} | draft VRAM={ca_dm['total_bytes'] / mib:.1f} MiB"
    )
    print(
        f"    regime_hypotheses: {[h['hypothesis_id'] for h in ca['regime_hypotheses']]} | "
        f"top_voi_probe: {ca_voi['top_probe_id'] if ca_voi else None}"
    )
    print(
        f"    simpy_parity: {ca['simpy_parity']['status']} | "
        f"cache_hits: {ca['study_report']['cost_accounting']['cache_hits']} | "
        f"study_digest: {ca['study_digest'][:16]}..."
    )
    print("  Case B (Sparse Attention Retention [0.05, 1.0] & Tile Union [1.0, 4.0], no prior):")
    print(
        f"    retention_reversals: "
        f"{[(r['left_winner'], r['right_winner'], r['lo_val'], r['hi_val']) for r in cb_ret_revs]}"
    )
    print(
        f"    tile_union_reversals: "
        f"{[(r['left_winner'], r['right_winner'], r['lo_val'], r['hi_val']) for r in cb_tu_revs]}"
    )
    print(f"    shape_pairs: {len(cb_shapes)} (flipped={[s['winner_flipped'] for s in cb_shapes]})")
    print(
        f"    simpy_parity: {cb['simpy_parity']['status']} | "
        f"cache_hits: {cb['study_report']['cost_accounting']['cache_hits']} | "
        f"study_digest: {cb['study_digest'][:16]}..."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InfraRig v0.3B no-prior uncertainty sensitivity example."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write JSON, Markdown, and SVG sensitivity artifacts.",
    )
    parser.add_argument(
        "--verify-simpy-sample",
        type=int,
        default=2,
        help="Number of models per case to cross-check on SimPyScheduler (default: 2).",
    )
    args = parser.parse_args(argv)

    bundle = run_study(verify_simpy_sample=args.verify_simpy_sample)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "uncertainty_sensitivity.json").write_text(
            json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        ca_sens = bundle["case_a_spec_decode"]["sensitivity_report"]
        cb_sens = bundle["case_b_sparse_attention"]["sensitivity_report"]
        (args.out_dir / "uncertainty_sensitivity_case_a.md").write_text(
            export_uncertainty_markdown(ca_sens),
            encoding="utf-8",
        )
        (args.out_dir / "uncertainty_sensitivity_case_a_spec_accept.svg").write_text(
            export_uncertainty_svg(
                ca_sens,
                factor_name="spec_accept",
                objective_name="makespan_ms",
            ),
            encoding="utf-8",
        )
        (args.out_dir / "uncertainty_sensitivity_case_b.md").write_text(
            export_uncertainty_markdown(cb_sens),
            encoding="utf-8",
        )
        (args.out_dir / "uncertainty_sensitivity_case_b_retention.svg").write_text(
            export_uncertainty_svg(
                cb_sens,
                factor_name="sparse_kv_retention",
                objective_name="makespan_ms",
            ),
            encoding="utf-8",
        )
        (args.out_dir / "uncertainty_sensitivity_case_b_tile_union.svg").write_text(
            export_uncertainty_svg(
                cb_sens,
                factor_name="attn_tile_union_factor",
                objective_name="makespan_ms",
            ),
            encoding="utf-8",
        )
    _print_summary(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
