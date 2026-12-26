"""Offline controlled benchmarks for InfraRig v0.3B deterministic research toolkit.

Mathematical Model:
    Evaluates three controlled, strictly read-only benchmarks across archived
    Qwen4 and Colocation datasets plus real Schema v1 workspace graphs:

    1. **Probe Efficiency vs Exact Random & Fixed Baselines (``probe_benchmark``):**
       For each competing-hypothesis scenario ``(H, P, y_hat)`` with tolerance
       scale ``S_m(p) = (1 / |H_live|) * sum_{h in H_live} |y_hat_m(h, p)|`` and
       elimination threshold ``tol(p, m) = noise_floor * max(S_m(p), 1e-12)``,
       sequentially execute probes under three policies for every true hypothesis
       ``h* in H``:
         - Adaptive VoI: select ``argmax_p Score(p)`` from
           ``plan_discriminating_probes()`` on the live set ``H_live``;
         - Exact random baseline: uniform average over all ``|P|!`` permutations;
         - Fixed naive ordering: ascending nominal parameter order.
       Stops once ``|H_live| <= 1`` or no remaining probe resolves any live pair.
       Reports mean probes-to-resolve and 1-probe expected decision regret:
           regret(h*, d) = (z*(h*) - z(h*, d)) / max(|z*(h*)|, 1e-12)
       (truncated to ``1.0`` when decision ``d`` is infeasible under ``h*``).
       Separately evaluates ``evaluate_hypotheses()`` against real archived
       observation anchors from ``service_mixed_cold_observed.jsonl`` and
       ``coloc_qos_holdout_observed.json``.

    2. **Cross-Model & Cross-Quant Negative-Transfer Detection (``migration_benchmark``):**
       Runs ``audit_model_migration()`` across three pairs anchored to the
       recorded ``Qwen4-35B-A3B`` hybrid MoE geometry (``HYBRID_MOE_HF_CONFIG``):
         - ``Qwen4-35B-A3B-NVFP4 -> Dense-32B-BF16`` (``config_source="public_spec_fixture"``),
           checking quantization shift, extrapolated/changed families, and VRAM overflow;
         - ``Qwen4-35B-A3B-NVFP4 -> Full-Attn-MoE-120B-A12B``
           (``config_source="public_spec_fixture"``), checking unseen ``attn_indexer``
           (``gqa_attention:indexer``), VRAM overflow, and roofline-prioritized bench plan;
         - ``Exact-V -> FP4-PV`` grounded in ``experiments/qwen/data/pv.json``,
           verifying ``quant_or_backend_changed`` high-risk detection alongside
           archived microkernel and long-context service TTFT regressions.
       High-risk recall is ``|expected & detected| / |expected|``.

    3. **Structural Defect Catch Matrix (``model_diff_benchmark``):**
       Applies ``model_diff()`` to real ``experiments/qwen/data/v3_burst.json``
       plus a ``@subsystem`` ``Workspace`` pair:
         - Injects each of the 6 defect classes (``duplicated_shared_resource``,
           ``input_workload_changed``, ``dropped_control_edge``,
           ``changed_resource_policy``, ``boundary_port_mismatch``,
           ``unlinked_component``) and computes ``recall = detected / 6``;
         - Evaluates 2 legitimate internal ``@subsystem`` refinements preserving
           ``exposed`` keys and external peer connections, computing
           ``false_positive_rate = flagged / 2``.

Reference(s):
    - ``docs/zh/ARCHITECTURE_V03B.md`` (Section 6).
    - ``infrarig/analysis/research.py`` and ``infrarig/library/research.py``.
    - ``examples/hybrid_moe_serving.py`` (``HYBRID_MOE_HF_CONFIG``, ``QUANT_NVFP4``, ``RTX_5090D``).
    - ``experiments/qwen/service_mixed_cold_frozen.json`` and
      ``experiments/qwen/data/service_mixed_cold_observed.jsonl``.
    - ``experiments/qwen/d3_multi_dim_dse_frozen.json``.
    - ``experiments/qwen/data/pv.json`` and ``experiments/qwen/data/v3_burst.json``.
    - ``experiments/colocation/coloc_qos_frozen.json`` and
      ``experiments/colocation/data/coloc_qos_holdout_observed.json``.

Applicability:
    Pure offline CPU validation (Python standard library only, runtime ``< 5 s``)
    verifying probe prioritization efficiency, negative-transfer risk detection,
    and structural diff recall/precision without mutating archived artifacts or
    running live GPU workloads.

Simplifications & Omissions:
    - Closed-world probe resolution assumes the true underlying regime lies in
      the archived hypothesis set ``H`` and uses noiseless predictions from
      ``h*``; separate observation-anchor checks report real-world shifts (e.g.
      higher live DFLASH acceptance length in ``service_mixed_cold_observed.jsonl``).
    - Cross-architecture migration targets (``Dense-32B-BF16`` and
      ``Full-Attn-MoE-120B-A12B``) are explicitly tagged
      ``config_source="public_spec_fixture"`` and are not extracted live checkpoints.
    - All outputs serialize strictly under ``json.dumps(..., sort_keys=True, allow_nan=False)``.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from examples.hybrid_moe_serving import HYBRID_MOE_HF_CONFIG, QUANT_NVFP4, RTX_5090D
from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    ProbeCandidate,
    evaluate_hypotheses,
    model_diff,
    plan_discriminating_probes,
)
from infrarig.library import Workspace, subsystem
from infrarig.library.blocks import (
    cached_serving_batcher,
    launch_overhead_op,
    prefix_cache,
    request_source,
    step_finish,
)
from infrarig.library.quant import BF16, NVFP4, QuantPolicy, QuantRule
from infrarig.library.research import ModelProfile, audit_model_migration

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN_SERVICE_FROZEN_PATH = REPO_ROOT / "experiments" / "qwen" / "service_mixed_cold_frozen.json"
QWEN_SERVICE_OBSERVED_PATH = (
    REPO_ROOT / "experiments" / "qwen" / "data" / "service_mixed_cold_observed.jsonl"
)
QWEN_D3_FROZEN_PATH = REPO_ROOT / "experiments" / "qwen" / "d3_multi_dim_dse_frozen.json"
QWEN_PV_PATH = REPO_ROOT / "experiments" / "qwen" / "data" / "pv.json"
QWEN_V3_BURST_PATH = REPO_ROOT / "experiments" / "qwen" / "data" / "v3_burst.json"
COLOC_FROZEN_PATH = REPO_ROOT / "experiments" / "colocation" / "coloc_qos_frozen.json"
COLOC_OBSERVED_PATH = (
    REPO_ROOT / "experiments" / "colocation" / "data" / "coloc_qos_holdout_observed.json"
)

_EPS = 1e-12
_DEFAULT_NOISE_FLOOR = 0.03

_DENSE_32B_PUBLIC_SPEC_FIXTURE: dict[str, Any] = {
    "hidden_size": 5120,
    "num_hidden_layers": 64,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 27_648,
    "vocab_size": 152_064,
}

_FULL_ATTN_MOE_120B_PUBLIC_SPEC_FIXTURE: dict[str, Any] = {
    "hidden_size": 4096,
    "num_hidden_layers": 60,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151_936,
    "num_experts": 128,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 2048,
    "shared_expert_intermediate_size": 2048,
    "indexer_budget": 2048,
    "indexer_n_heads": 32,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
}


def _load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_qwen_service_observed_medians() -> dict[str, dict[str, float]]:
    by_budget: dict[str, dict[str, list[float]]] = {}
    for line in QWEN_SERVICE_OBSERVED_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("excluded") or row.get("error"):
            continue
        key = str(int(row.get("chunked_prefill_size", row.get("budget"))))
        bucket = by_budget.setdefault(key, {"makespan_ms": [], "goodput_rps": []})
        bucket["makespan_ms"].append(float(row["makespan_ms"]))
        bucket["goodput_rps"].append(float(row["goodput_rps"]))
    return {
        b: {
            "makespan_ms": float(median(vals["makespan_ms"])),
            "goodput_rps": float(median(vals["goodput_rps"])),
        }
        for b, vals in sorted(by_budget.items())
    }


def _eliminate_by_probe(
    live_ids: Sequence[str],
    probe: ProbeCandidate,
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    true_hid: str,
    noise_floor: float,
) -> list[str]:
    if len(live_ids) <= 1:
        return list(live_ids)
    # Match plan_discriminating_probes() normalized scale on the current live set.
    scales: dict[str, float] = {}
    for m in probe.metrics:
        mean_abs = sum(abs(float(probe_predictions[hid][probe.probe_id][m])) for hid in live_ids) / len(live_ids)
        scales[m] = mean_abs
    survivors: list[str] = []
    for hid in live_ids:
        consistent = True
        for m in probe.metrics:
            scale = scales[m]
            if scale == 0.0:
                continue
            y_true = float(probe_predictions[true_hid][probe.probe_id][m])
            y_hat = float(probe_predictions[hid][probe.probe_id][m])
            if abs(y_hat - y_true) / max(scale, _EPS) > noise_floor:
                consistent = False
                break
        if consistent:
            survivors.append(hid)
    return survivors


def _has_separating_probe(
    live_ids: Sequence[str],
    remaining_probes: Sequence[ProbeCandidate],
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    noise_floor: float,
) -> bool:
    if len(live_ids) <= 1 or not remaining_probes:
        return False
    for probe in remaining_probes:
        for m in probe.metrics:
            vals = [float(probe_predictions[hid][probe.probe_id][m]) for hid in live_ids]
            mean_abs = sum(abs(v) for v in vals) / len(vals)
            if mean_abs == 0.0:
                continue
            scale = max(mean_abs, _EPS)
            for v1, v2 in itertools.combinations(vals, 2):
                if abs(v1 - v2) / scale > noise_floor:
                    return True
    return False


def _decision_regret_after_probe(
    survivors: Sequence[str],
    hyp_by_id: Mapping[str, HypothesisSpec],
    true_hid: str,
    regret_table: Mapping[str, Mapping[str, float]],
) -> float:
    if not survivors:
        return 1.0
    # Vote uniformly across surviving hypotheses' predicted decisions (tie-break sorted).
    counts: dict[str, int] = {}
    for hid in survivors:
        dec = hyp_by_id[hid].predicted_decision
        if dec is not None:
            counts[dec] = counts.get(dec, 0) + 1
    if not counts:
        return 0.0
    max_votes = max(counts.values())
    tied = sorted(d for d, c in counts.items() if c == max_votes)
    # Expected regret over uniformly broken ties among surviving votes.
    return float(mean(regret_table[true_hid][d] for d in tied))


def _simulate_policy_order(
    ordered_probes: Sequence[ProbeCandidate],
    hypotheses: Sequence[HypothesisSpec],
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    true_hid: str,
    regret_table: Mapping[str, Mapping[str, float]],
    noise_floor: float,
) -> tuple[int, float]:
    hyp_by_id = {h.hypothesis_id: h for h in hypotheses}
    live_ids = [h.hypothesis_id for h in hypotheses]
    probes_used = 0
    regret_at_1 = _decision_regret_after_probe(live_ids, hyp_by_id, true_hid, regret_table)
    for idx, probe in enumerate(ordered_probes):
        if not _has_separating_probe(live_ids, ordered_probes[idx:], probe_predictions, noise_floor):
            break
        probes_used += 1
        live_ids = _eliminate_by_probe(live_ids, probe, probe_predictions, true_hid, noise_floor)
        if probes_used == 1:
            regret_at_1 = _decision_regret_after_probe(live_ids, hyp_by_id, true_hid, regret_table)
        if len(live_ids) <= 1:
            break
    return probes_used, regret_at_1


def _simulate_adaptive_voi(
    hypotheses: Sequence[HypothesisSpec],
    probes: Sequence[ProbeCandidate],
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    true_hid: str,
    regret_table: Mapping[str, Mapping[str, float]],
    decision_regret_span: float,
    noise_floor: float,
) -> tuple[int, float, list[str]]:
    hyp_by_id = {h.hypothesis_id: h for h in hypotheses}
    live_ids = [h.hypothesis_id for h in hypotheses]
    remaining = list(probes)
    chosen_order: list[str] = []
    probes_used = 0
    regret_at_1 = _decision_regret_after_probe(live_ids, hyp_by_id, true_hid, regret_table)

    while len(live_ids) > 1 and _has_separating_probe(live_ids, remaining, probe_predictions, noise_floor):
        eval_stub = {
            "all_falsified": False,
            "live_hypothesis_ids": list(live_ids),
        }
        plan = plan_discriminating_probes(
            hypotheses,
            probe_predictions,
            remaining,
            evaluation=eval_stub,
            decision_regret_span=decision_regret_span,
            noise_floor=noise_floor,
        )
        top_id = plan["top_probe_id"]
        if top_id is None:
            break
        chosen_probe = next(p for p in remaining if p.probe_id == top_id)
        remaining = [p for p in remaining if p.probe_id != top_id]
        chosen_order.append(top_id)
        probes_used += 1
        live_ids = _eliminate_by_probe(live_ids, chosen_probe, probe_predictions, true_hid, noise_floor)
        if probes_used == 1:
            regret_at_1 = _decision_regret_after_probe(live_ids, hyp_by_id, true_hid, regret_table)

    return probes_used, regret_at_1, chosen_order


def _build_regret_table(
    hyp_values: Mapping[str, Mapping[str, float | None]],
    decisions: Sequence[str],
    *,
    direction: str,
) -> tuple[dict[str, dict[str, float]], float]:
    table: dict[str, dict[str, float]] = {}
    max_span = 0.0
    for hid, vals in hyp_values.items():
        feas = {d: float(vals[d]) for d in decisions if vals.get(d) is not None}
        if not feas:
            table[hid] = {d: 1.0 for d in decisions}
            continue
        best = min(feas.values()) if direction == "lower" else max(feas.values())
        denom = max(abs(best), _EPS)
        row: dict[str, float] = {}
        for d in decisions:
            if d not in feas:
                row[d] = 1.0
            else:
                diff = (feas[d] - best) if direction == "lower" else (best - feas[d])
                row[d] = min(1.0, max(0.0, diff / denom))
            if row[d] > max_span:
                max_span = row[d]
        table[hid] = row
    return table, max_span


def _evaluate_probe_scenario(
    name: str,
    hypotheses: Sequence[HypothesisSpec],
    probes: Sequence[ProbeCandidate],
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    regret_table: Mapping[str, Mapping[str, float]],
    decision_regret_span: float,
    *,
    noise_floor: float = _DEFAULT_NOISE_FLOOR,
    source_artifact: str,
) -> dict[str, Any]:
    initial_plan = plan_discriminating_probes(
        hypotheses,
        probe_predictions,
        probes,
        decision_regret_span=decision_regret_span,
        noise_floor=noise_floor,
    )
    voi_probes: list[int] = []
    voi_regrets: list[float] = []
    fixed_probes: list[int] = []
    fixed_regrets: list[float] = []
    rand_probes: list[int] = []
    rand_regrets: list[float] = []
    first_choices: dict[str, list[str]] = {}

    all_perms = list(itertools.permutations(probes))
    for h in hypotheses:
        hid = h.hypothesis_id
        vp, vr, seq = _simulate_adaptive_voi(
            hypotheses,
            probes,
            probe_predictions,
            hid,
            regret_table,
            decision_regret_span,
            noise_floor,
        )
        voi_probes.append(vp)
        voi_regrets.append(vr)
        first_choices[hid] = seq

        fp, fr = _simulate_policy_order(
            probes, hypotheses, probe_predictions, hid, regret_table, noise_floor
        )
        fixed_probes.append(fp)
        fixed_regrets.append(fr)

        for perm in all_perms:
            rp, rr = _simulate_policy_order(
                perm, hypotheses, probe_predictions, hid, regret_table, noise_floor
            )
            rand_probes.append(rp)
            rand_regrets.append(rr)

    return {
        "scenario": name,
        "source_artifact": source_artifact,
        "hypothesis_count": len(hypotheses),
        "probe_count": len(probes),
        "permutation_count": len(all_perms),
        "top_probe_id": initial_plan["top_probe_id"],
        "ranked_probe_ids": [p["probe_id"] for p in initial_plan["ranked_probes"]],
        "indistinguishable_pairs": initial_plan["indistinguishable_pairs"],
        "voi_sequences_by_true_hypothesis": first_choices,
        "voi_mean_probes_to_resolve": round(mean(voi_probes), 6),
        "random_mean_probes_to_resolve": round(mean(rand_probes), 6),
        "fixed_mean_probes_to_resolve": round(mean(fixed_probes), 6),
        "voi_mean_decision_regret": round(mean(voi_regrets), 6),
        "random_mean_decision_regret": round(mean(rand_regrets), 6),
        "fixed_mean_decision_regret": round(mean(fixed_regrets), 6),
    }


def _run_probe_benchmark() -> dict[str, Any]:
    # 1. Qwen4 service_mixed_cold WDDM spill regimes.
    qwen_svc = _load_json_strict(QWEN_SERVICE_FROZEN_PATH)["data"]
    svc_obs = _load_qwen_service_observed_medians()
    svc_sc = qwen_svc["scenarios"]
    svc_hyps = (
        HypothesisSpec(
            "strict_early_spill",
            "Early WDDM spill starts before chunk=4096 (archived strict_early_spill).",
            predicted_decision="2048",
        ),
        HypothesisSpec(
            "central",
            "Spill starts between chunk=4096 and chunk=8192 (archived central).",
            predicted_decision="4096",
        ),
        HypothesisSpec(
            "mild_spill",
            "Mild spill at chunk=8192 only (archived mild_spill).",
            predicted_decision="4096",
        ),
        HypothesisSpec(
            "optimistic_no_spill",
            "Zero WDDM spill across all chunk budgets (archived optimistic_no_spill).",
            predicted_decision="8192",
        ),
    )
    svc_probes = (
        ProbeCandidate("chunk_2048", "Cold batch at chunked_prefill_size=2048", metrics=("makespan_ms",)),
        ProbeCandidate("chunk_4096", "Cold batch at chunked_prefill_size=4096", metrics=("makespan_ms",)),
        ProbeCandidate("chunk_8192", "Cold batch at chunked_prefill_size=8192", metrics=("makespan_ms",)),
    )
    svc_preds = {
        h.hypothesis_id: {
            "chunk_2048": {"makespan_ms": float(svc_sc[h.hypothesis_id]["points"]["2048"]["makespan_ms"])},
            "chunk_4096": {"makespan_ms": float(svc_sc[h.hypothesis_id]["points"]["4096"]["makespan_ms"])},
            "chunk_8192": {"makespan_ms": float(svc_sc[h.hypothesis_id]["points"]["8192"]["makespan_ms"])},
        }
        for h in svc_hyps
    }
    svc_regret_table, svc_span = _build_regret_table(
        {
            h.hypothesis_id: {
                b: float(svc_sc[h.hypothesis_id]["points"][b]["makespan_ms"])
                for b in ("2048", "4096", "8192")
            }
            for h in svc_hyps
        },
        ("2048", "4096", "8192"),
        direction="lower",
    )
    svc_result = _evaluate_probe_scenario(
        "qwen_service_mixed_cold_spill",
        svc_hyps,
        svc_probes,
        svc_preds,
        svc_regret_table,
        svc_span,
        source_artifact="experiments/qwen/service_mixed_cold_frozen.json",
    )

    # 2. Qwen4 d3_multi_dim_dse DFLASH acceptance & WDDM spill regimes.
    d3_data = _load_json_strict(QWEN_D3_FROZEN_PATH)["data"]
    d3_by_key = {(r["scenario_id"], r["candidate_id"]): r for r in d3_data["detailed_evaluations"]}
    d3_c_high = "chunked_prefill_size=8192_admission_cap=2_max_total_tokens=131072"
    d3_c_low = "chunked_prefill_size=8192_admission_cap=1_max_total_tokens=131072"
    d3_hyps = (
        HypothesisSpec(
            "s_high_spec_central",
            "High DFLASH acceptance (~5.44) + central spill threshold.",
            predicted_decision=d3_c_high,
        ),
        HypothesisSpec(
            "s_high_spec_strict",
            "High DFLASH acceptance (~5.44) + strict spill threshold.",
            predicted_decision=d3_c_high,
        ),
        HypothesisSpec(
            "s_low_spec_central",
            "Low DFLASH acceptance (1.20) + central spill threshold.",
            predicted_decision=d3_c_low,
        ),
        HypothesisSpec(
            "s_low_spec_strict",
            "Low DFLASH acceptance (1.20) + strict spill threshold.",
            predicted_decision=d3_c_low,
        ),
    )
    d3_probe_specs = (
        ("mt131k_c2048_cap1", "chunked_prefill_size=2048_admission_cap=1_max_total_tokens=131072"),
        ("mt131k_c4096_cap1", "chunked_prefill_size=4096_admission_cap=1_max_total_tokens=131072"),
        ("mt524k_c4096_cap2", "chunked_prefill_size=4096_admission_cap=2_max_total_tokens=524288"),
        ("mt524k_c8192_cap2", "chunked_prefill_size=8192_admission_cap=2_max_total_tokens=524288"),
    )
    d3_probes = tuple(
        ProbeCandidate(pid, f"D3 config {cid}", metrics=("makespan_ms", "goodput_rps"))
        for pid, cid in d3_probe_specs
    )
    d3_preds = {
        h.hypothesis_id: {
            pid: {
                "makespan_ms": float(d3_by_key[(h.hypothesis_id, cid)]["makespan_ms"]),
                "goodput_rps": float(d3_by_key[(h.hypothesis_id, cid)]["goodput_rps"]),
            }
            for pid, cid in d3_probe_specs
        }
        for h in d3_hyps
    }
    d3_regret_table, d3_span = _build_regret_table(
        {
            h.hypothesis_id: {
                cid: (
                    float(d3_by_key[(h.hypothesis_id, cid)]["goodput_rps"])
                    if d3_by_key[(h.hypothesis_id, cid)]["status"] == "feasible"
                    else None
                )
                for cid in (d3_c_high, d3_c_low)
            }
            for h in d3_hyps
        },
        (d3_c_high, d3_c_low),
        direction="higher",
    )
    d3_result = _evaluate_probe_scenario(
        "qwen_d3_spec_and_spill",
        d3_hyps,
        d3_probes,
        d3_preds,
        d3_regret_table,
        d3_span,
        source_artifact="experiments/qwen/d3_multi_dim_dse_frozen.json",
    )

    # 3. Colocation QoS cliff regimes.
    coloc_data = _load_json_strict(COLOC_FROZEN_PATH)["data"]
    coloc_obs = _load_json_strict(COLOC_OBSERVED_PATH)["summary_by_arm"]
    coloc_hyps = (
        HypothesisSpec(
            "optimistic",
            "Optimistic contention scale (h11.0_s3500 predicted feasible).",
            predicted_decision="h11.0_s3500",
        ),
        HypothesisSpec(
            "central",
            "Central contention scale (only h9.5 arms predicted feasible).",
            predicted_decision="h9.5_s6500",
        ),
        HypothesisSpec(
            "pessimistic",
            "Pessimistic contention scale (only h9.5 arms predicted feasible).",
            predicted_decision="h9.5_s6500",
        ),
    )
    coloc_arm_ids = ("h9.5_s3500", "h9.5_s6500", "h11.0_s3500", "h12.5_s3500")
    coloc_probes = tuple(
        ProbeCandidate(arm, f"Colocation QoS arm {arm}", metrics=("be_total_units", "ls_step_itl_p95_ms"))
        for arm in coloc_arm_ids
    )
    coloc_preds = {
        h.hypothesis_id: {
            arm: {
                "be_total_units": float(
                    coloc_data["forecasts"][h.hypothesis_id]["candidates"][arm]["be_total_units"]
                ),
                "ls_step_itl_p95_ms": float(
                    coloc_data["forecasts"][h.hypothesis_id]["candidates"][arm]["ls_step_itl_p95_ms"]
                ),
            }
            for arm in coloc_arm_ids
        }
        for h in coloc_hyps
    }
    coloc_decisions = ("h11.0_s3500", "h9.5_s6500")
    coloc_regret_table, coloc_span = _build_regret_table(
        {
            h.hypothesis_id: {
                arm: (
                    float(coloc_data["forecasts"][h.hypothesis_id]["candidates"][arm]["be_total_units"])
                    if coloc_data["forecasts"][h.hypothesis_id]["candidates"][arm]["feasible_joint_slo"]
                    else None
                )
                for arm in coloc_decisions
            }
            for h in coloc_hyps
        },
        coloc_decisions,
        direction="higher",
    )
    coloc_result = _evaluate_probe_scenario(
        "coloc_qos_cliff",
        coloc_hyps,
        coloc_probes,
        coloc_preds,
        coloc_regret_table,
        coloc_span,
        source_artifact="experiments/colocation/coloc_qos_frozen.json",
    )

    # Real archived observation anchor checks (honest falsification reporting).
    coloc_anchors = (
        ObservationAnchor(
            "h9.5_s3500_p95",
            "ls_step_itl_p95_ms",
            float(coloc_obs["h9.5_s3500"]["ls_step_itl_p95_ms_median"]),
            rel_tol=0.10,
            unit="ms",
        ),
        ObservationAnchor(
            "h9.5_s6500_be",
            "be_total_units",
            float(coloc_obs["h9.5_s6500"]["be_total_units_median"]),
            rel_tol=0.25,
            unit="units",
        ),
        ObservationAnchor(
            "h11.0_s3500_p95",
            "ls_step_itl_p95_ms",
            float(coloc_obs["h11.0_s3500"]["ls_step_itl_p95_ms_median"]),
            rel_tol=0.10,
            unit="ms",
        ),
    )
    coloc_anchor_preds = {
        h.hypothesis_id: {
            "h9.5_s3500_p95": coloc_preds[h.hypothesis_id]["h9.5_s3500"]["ls_step_itl_p95_ms"],
            "h9.5_s6500_be": coloc_preds[h.hypothesis_id]["h9.5_s6500"]["be_total_units"],
            "h11.0_s3500_p95": coloc_preds[h.hypothesis_id]["h11.0_s3500"]["ls_step_itl_p95_ms"],
        }
        for h in coloc_hyps
    }
    coloc_obs_eval = evaluate_hypotheses(coloc_hyps, coloc_anchor_preds, coloc_anchors)

    svc_anchors = (
        ObservationAnchor(
            "chunk_4096_ms",
            "makespan_ms",
            float(svc_obs["4096"]["makespan_ms"]),
            rel_tol=0.10,
            unit="ms",
        ),
        ObservationAnchor(
            "chunk_8192_ms",
            "makespan_ms",
            float(svc_obs["8192"]["makespan_ms"]),
            rel_tol=0.10,
            unit="ms",
        ),
    )
    svc_anchor_preds = {
        h.hypothesis_id: {
            "chunk_4096_ms": svc_preds[h.hypothesis_id]["chunk_4096"]["makespan_ms"],
            "chunk_8192_ms": svc_preds[h.hypothesis_id]["chunk_8192"]["makespan_ms"],
        }
        for h in svc_hyps
    }
    svc_obs_eval = evaluate_hypotheses(svc_hyps, svc_anchor_preds, svc_anchors)

    scenarios = {
        svc_result["scenario"]: svc_result,
        d3_result["scenario"]: d3_result,
        coloc_result["scenario"]: coloc_result,
    }
    voi_mean_p = mean(s["voi_mean_probes_to_resolve"] for s in scenarios.values())
    rand_mean_p = mean(s["random_mean_probes_to_resolve"] for s in scenarios.values())
    fixed_mean_p = mean(s["fixed_mean_probes_to_resolve"] for s in scenarios.values())
    voi_mean_r = mean(s["voi_mean_decision_regret"] for s in scenarios.values())
    rand_mean_r = mean(s["random_mean_decision_regret"] for s in scenarios.values())
    fixed_mean_r = mean(s["fixed_mean_decision_regret"] for s in scenarios.values())

    return {
        "noise_floor": _DEFAULT_NOISE_FLOOR,
        "voi_mean_probes_to_resolve": round(voi_mean_p, 6),
        "random_mean_probes_to_resolve": round(rand_mean_p, 6),
        "fixed_mean_probes_to_resolve": round(fixed_mean_p, 6),
        "voi_mean_decision_regret": round(voi_mean_r, 6),
        "random_mean_decision_regret": round(rand_mean_r, 6),
        "fixed_mean_decision_regret": round(fixed_mean_r, 6),
        "voi_vs_random_probe_reduction_pct": round(100.0 * (rand_mean_p - voi_mean_p) / max(rand_mean_p, _EPS), 4),
        "voi_vs_fixed_probe_reduction_pct": round(100.0 * (fixed_mean_p - voi_mean_p) / max(fixed_mean_p, _EPS), 4),
        "scenarios": scenarios,
        "archived_observation_checks": {
            "coloc_qos_holdout_observed": {
                "live_hypothesis_ids": coloc_obs_eval["live_hypothesis_ids"],
                "falsified_hypothesis_ids": coloc_obs_eval["falsified_hypothesis_ids"],
                "all_falsified": coloc_obs_eval["all_falsified"],
            },
            "qwen_service_mixed_cold_observed": {
                "live_hypothesis_ids": svc_obs_eval["live_hypothesis_ids"],
                "falsified_hypothesis_ids": svc_obs_eval["falsified_hypothesis_ids"],
                "all_falsified": svc_obs_eval["all_falsified"],
            },
        },
    }


def _run_migration_benchmark() -> dict[str, Any]:
    src_qwen = ModelProfile.from_hf_config(
        "Qwen4-35B-A3B-NVFP4",
        HYBRID_MOE_HF_CONFIG,
        RTX_5090D,
        quant=QUANT_NVFP4,
        kv_total_tokens=131_072,
        recurrent_state_slots=4,
    )

    # Case 1: Qwen4-35B-A3B (NVFP4) -> Dense-32B-BF16 (public spec fixture).
    tgt_dense = ModelProfile.from_hf_config(
        "Dense-32B-BF16",
        _DENSE_32B_PUBLIC_SPEC_FIXTURE,
        RTX_5090D,
        quant=QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16),
        kv_total_tokens=131_072,
    )
    audit_dense = audit_model_migration(src_qwen, tgt_dense)
    dense_high_ids = {
        r["risk_id"] for r in audit_dense["negative_transfer_risks"] if r["severity"] == "high"
    }
    dense_expected = {"memory_overflow:target", "quant_changed:full_proj", "quant_changed:gqa_attention"}

    # Case 2: Qwen4-35B-A3B (NVFP4) -> Full-Attn-MoE-120B-A12B with sparse attn_indexer.
    tgt_moe120 = ModelProfile.from_hf_config(
        "Full-Attn-MoE-120B-A12B",
        _FULL_ATTN_MOE_120B_PUBLIC_SPEC_FIXTURE,
        RTX_5090D,
        quant=QUANT_NVFP4,
        kv_total_tokens=131_072,
    )
    audit_moe120 = audit_model_migration(src_qwen, tgt_moe120)
    moe120_high_ids = {
        r["risk_id"] for r in audit_moe120["negative_transfer_risks"] if r["severity"] == "high"
    }
    moe120_expected = {"memory_overflow:target", "unseen_family:attn_indexer"}
    moe120_tiers = {c["role"]: c["tier"] for c in audit_moe120["operator_coverage"]}

    # Case 3: Exact-V -> FP4-PV grounded in archived experiments/qwen/data/pv.json.
    pv_data = _load_json_strict(QWEN_PV_PATH)
    q_exact_v = QuantPolicy(
        weight=NVFP4,
        activation=BF16,
        kv_cache=BF16,
        overrides={
            "lm_head": QuantRule(weight=BF16),
            "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
        },
    )
    q_fp4_pv = QuantPolicy(
        weight=NVFP4,
        activation=BF16,
        kv_cache=NVFP4,
        overrides={
            "lm_head": QuantRule(weight=BF16),
            "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp4"),
        },
    )
    src_exact_v = ModelProfile.from_hf_config(
        "Qwen4-Exact-V",
        HYBRID_MOE_HF_CONFIG,
        RTX_5090D,
        quant=q_exact_v,
        kv_total_tokens=131_072,
        recurrent_state_slots=4,
    )
    tgt_fp4_pv = ModelProfile.from_hf_config(
        "Qwen4-FP4-PV",
        HYBRID_MOE_HF_CONFIG,
        RTX_5090D,
        quant=q_fp4_pv,
        kv_total_tokens=131_072,
        recurrent_state_slots=4,
    )
    audit_pv = audit_model_migration(src_exact_v, tgt_fp4_pv)
    pv_high_ids = {
        r["risk_id"] for r in audit_pv["negative_transfer_risks"] if r["severity"] == "high"
    }
    pv_expected = {"quant_changed:gqa_attention"}
    pv_tiers = {c["role"]: c["tier"] for c in audit_pv["operator_coverage"]}

    micro_by_ctx: dict[int, dict[str, dict[str, float]]] = {}
    for row in pv_data["micro"]:
        micro_by_ctx.setdefault(int(row["context"]), {})[row["pv"]] = {
            "ms": float(row["ms"]),
            "relative_l2": float(row["relative_l2"]),
        }
    pv_micro_ratios = {
        str(ctx): round(vals["fp4"]["ms"] / vals["fp16"]["ms"], 4)
        for ctx, vals in sorted(micro_by_ctx.items())
    }
    svc_ttft = {row["test"]: float(row["ttft_s"]) for row in pv_data["service"]}
    pv_service_ratios = {
        "216K": round(svc_ttft["fp4_pv-216K"] / svc_ttft["exact_v-216K"], 4),
        "near512K": round(svc_ttft["fp4_pv-near512K"] / svc_ttft["exact_v-near512K"], 4),
    }

    total_expected = len(dense_expected) + len(moe120_expected) + len(pv_expected)
    total_detected = (
        len(dense_expected & dense_high_ids)
        + len(moe120_expected & moe120_high_ids)
        + len(pv_expected & pv_high_ids)
    )

    return {
        "case_count": 3,
        "high_risk_cases_expected": total_expected,
        "high_risk_cases_detected": total_detected,
        "high_risk_recall": round(total_detected / float(total_expected), 6),
        "cases": {
            "qwen4_to_dense_32b_bf16": {
                "source_config_source": "example_hybrid_moe_config",
                "config_source": "public_spec_fixture",
                "regime_transition": audit_dense["memory_comparison"]["regime_transition"],
                "headroom_delta_bytes": audit_dense["memory_comparison"]["delta"]["headroom_bytes"],
                "coverage_summary": audit_dense["coverage_summary"],
                "expected_high_risks": sorted(dense_expected),
                "detected_high_risks": sorted(dense_high_ids),
                "recall": round(len(dense_expected & dense_high_ids) / len(dense_expected), 6),
                "top_bench_roles": [
                    {"role": t["role"], "max_roofline_share": round(t["max_roofline_share"], 4)}
                    for t in audit_dense["prioritized_bench_plan"][:3]
                ],
            },
            "qwen4_to_full_attn_moe_120b_a12b": {
                "source_config_source": "example_hybrid_moe_config",
                "config_source": "public_spec_fixture",
                "regime_transition": audit_moe120["memory_comparison"]["regime_transition"],
                "headroom_delta_bytes": audit_moe120["memory_comparison"]["delta"]["headroom_bytes"],
                "coverage_summary": audit_moe120["coverage_summary"],
                "attn_indexer_tier": moe120_tiers.get("attn_indexer"),
                "expected_high_risks": sorted(moe120_expected),
                "detected_high_risks": sorted(moe120_high_ids),
                "recall": round(len(moe120_expected & moe120_high_ids) / len(moe120_expected), 6),
                "top_bench_roles": [
                    {"role": t["role"], "max_roofline_share": round(t["max_roofline_share"], 4)}
                    for t in audit_moe120["prioritized_bench_plan"][:3]
                ],
            },
            "exact_v_to_fp4_pv": {
                "source_config_source": "example_hybrid_moe_config",
                "config_source": "archived_pv_experiment",
                "source_artifact": "experiments/qwen/data/pv.json",
                "regime_transition": audit_pv["memory_comparison"]["regime_transition"],
                "coverage_summary": audit_pv["coverage_summary"],
                "gqa_attention_tier": pv_tiers.get("gqa_attention"),
                "expected_high_risks": sorted(pv_expected),
                "detected_high_risks": sorted(pv_high_ids),
                "recall": round(len(pv_expected & pv_high_ids) / len(pv_expected), 6),
                "archived_micro_fp4_vs_fp16_ratio": pv_micro_ratios,
                "archived_service_ttft_fp4_vs_exact_v_ratio": pv_service_ratios,
            },
        },
    }


@subsystem
def _coarse_decode_stage(w, name_prefix: str = "decode"):
    prep = w.add("core", launch_overhead_op(kernels_per_step=2), scope=name_prefix)
    fin = w.add("finish", step_finish(), scope=name_prefix)
    w.connect(prep["next"], fin["work"])
    return {"work": prep["work"], "done": fin["done"]}


@subsystem
def _refined_decode_stage(w, name_prefix: str = "decode"):
    prep = w.add("prefill_prep", launch_overhead_op(kernels_per_step=1), scope=name_prefix)
    exec_ = w.add("decode_exec", launch_overhead_op(kernels_per_step=1), scope=name_prefix)
    fin = w.add("finish", step_finish(), scope=name_prefix)
    w.connect(prep["next"], exec_["work"])
    w.connect(exec_["next"], fin["work"])
    return {"work": prep["work"], "done": fin["done"]}


def _build_subsystem_workspace(*, refined: bool) -> Any:
    w = Workspace(metadata={"benchmark": "v03b_subsystem_refine"})
    kv = w.pool("kv", "page", 256)
    cache = w.add("radix", prefix_cache(kv), scope="gpu0")
    sched = w.add(
        "sched",
        cached_serving_batcher(kv, max_num_batched_tokens=512, max_num_seqs=2, page_size=16),
        scope="host",
    )
    src = w.add("client", request_source(), scope="client")
    stage = w.add(
        "decode",
        _refined_decode_stage() if refined else _coarse_decode_stage(),
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], stage["work"])
    w.connect(stage["done"], sched["step_done"])
    w.send(0, src["arrive"], ("r0", 64, 8, "cold", 1024, 0))
    return w.compile()


def _run_model_diff_benchmark() -> dict[str, Any]:
    v3_base = _load_json_strict(QWEN_V3_BURST_PATH)
    cases: list[dict[str, Any]] = []

    # 1. duplicated_shared_resource
    t_dup = copy.deepcopy(v3_base)
    t_dup["resources"]["gpu0/compute_dup"] = copy.deepcopy(t_dup["resources"]["gpu0/compute"])
    t_dup["components"]["forward/gqa"]["bind"]["compute"] = "gpu0/compute_dup"
    cases.append(
        ("duplicated_shared_resource", model_diff(v3_base, t_dup), "defect")
    )

    # 2. input_workload_changed
    t_inp = copy.deepcopy(v3_base)
    t_inp["inputs"].append(copy.deepcopy(t_inp["inputs"][0]))
    cases.append(
        ("input_workload_changed", model_diff(v3_base, t_inp), "defect")
    )

    # 3. dropped_control_edge (attach control edge on base copy, drop on target)
    b_ctrl = copy.deepcopy(v3_base)
    t_ctrl = copy.deepcopy(v3_base)
    b_ctrl["components"]["sched"]["controls"] = ["mamba_gate"]
    t_ctrl["components"]["sched"]["controls"] = []
    cases.append(
        ("dropped_control_edge", model_diff(b_ctrl, t_ctrl), "defect")
    )

    # 4. changed_resource_policy
    t_pol = copy.deepcopy(v3_base)
    t_pol["resources"]["gpu0/compute"]["capacity"] = int(t_pol["resources"]["gpu0/compute"]["capacity"]) * 2
    cases.append(
        ("changed_resource_policy", model_diff(v3_base, t_pol), "defect")
    )

    # 5. boundary_port_mismatch
    t_bnd = copy.deepcopy(v3_base)
    del t_bnd["metadata"]["hierarchy"]["forward"]["exposed"]["done"]
    cases.append(
        ("boundary_port_mismatch", model_diff(v3_base, t_bnd), "defect")
    )

    # 6. unlinked_component
    t_unk = copy.deepcopy(v3_base)
    t_unk["components"]["forward/orphan_probe"] = {
        "type": "step_finish@1",
        "scope": "forward/orphan_probe",
        "params": {},
        "bind": {},
    }
    cases.append(
        ("unlinked_component", model_diff(v3_base, t_unk), "defect")
    )

    # Benign 1: legitimate @subsystem Workspace refine() preserving exposed keys & external peers.
    ws_base = _build_subsystem_workspace(refined=False)
    ws_refined = _build_subsystem_workspace(refined=True)
    cases.append(
        ("benign_workspace_subsystem_refine", model_diff(ws_base, ws_refined), "benign")
    )

    # Benign 2: legitimate internal actor split inside v3_burst.json 'forward' subsystem.
    t_ref = copy.deepcopy(v3_base)
    old_gqa = t_ref["components"].pop("forward/gqa")
    t_ref["components"]["forward/gqa_a"] = copy.deepcopy(old_gqa)
    t_ref["components"]["forward/gqa_b"] = copy.deepcopy(old_gqa)
    t_ref["metadata"]["hierarchy"]["forward"]["components"] = [
        c for c in t_ref["metadata"]["hierarchy"]["forward"]["components"] if c != "forward/gqa"
    ] + ["forward/gqa_a", "forward/gqa_b"]
    new_links = []
    for lk in t_ref["links"]:
        src, dst = str(lk[0]), str(lk[1])
        rest = list(lk[2:])
        if dst.startswith("forward/gqa."):
            new_links.append([src, dst.replace("forward/gqa.", "forward/gqa_a.", 1), *rest])
        elif src.startswith("forward/gqa."):
            new_links.append([src.replace("forward/gqa.", "forward/gqa_b.", 1), dst, *rest])
        else:
            new_links.append(lk)
    new_links.append(["forward/gqa_a.next", "forward/gqa_b.work", 0])
    t_ref["links"] = new_links
    cases.append(
        ("benign_v3_burst_internal_refine", model_diff(v3_base, t_ref), "benign")
    )

    defects_injected = 0
    defects_detected = 0
    benign_count = 0
    benign_fps = 0
    summaries: list[dict[str, Any]] = []

    for label, diff, kind in cases:
        codes = [f["code"] for f in diff["risk_flags"]]
        if kind == "defect":
            defects_injected += 1
            hit = label in codes
            if hit:
                defects_detected += 1
            summaries.append(
                {
                    "case": label,
                    "kind": kind,
                    "detected_expected_code": hit,
                    "risk_codes": codes,
                    "risk_count": len(codes),
                }
            )
        else:
            benign_count += 1
            fp = len(codes) > 0
            if fp:
                benign_fps += 1
            summaries.append(
                {
                    "case": label,
                    "kind": kind,
                    "false_positive": fp,
                    "risk_codes": codes,
                    "risk_count": len(codes),
                }
            )

    return {
        "source_artifact": "experiments/qwen/data/v3_burst.json",
        "defects_injected": defects_injected,
        "defects_detected": defects_detected,
        "recall": round(defects_detected / float(defects_injected), 6),
        "benign_refinements": benign_count,
        "benign_false_positives": benign_fps,
        "false_positive_rate": round(benign_fps / float(benign_count), 6),
        "cases": summaries,
    }


def run_all_benchmarks() -> dict[str, Any]:
    """Run all three offline v0.3B controlled benchmarks and return a ``schema: 1`` report.

    Mathematical Model:
        Executes ``probe_benchmark`` (adaptive VoI vs exact ``|P|!`` random
        permutation expectation and fixed naive ordering across three archived
        competing-hypothesis regimes), ``migration_benchmark`` (four-tier
        operator migration coverage and high-risk negative-transfer recall
        across two public-spec cross-architecture fixtures and the archived
        ``Exact-V -> FP4-PV`` experiment), and ``model_diff_benchmark``
        (6-class structural defect recall and benign ``@subsystem`` refinement
        false-positive rate on real ``v3_burst.json`` and ``Workspace`` graphs).

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 6).

    Applicability:
        Pure CPU offline verification; strictly read-only on archived datasets
        and validated under ``json.dumps(..., sort_keys=True, allow_nan=False)``.

    Simplifications & Omissions:
        Closed-world probe resolution omits measurement noise variance beyond
        the configured ``noise_floor`` band; non-checkpoint target model
        architectures are explicitly tagged ``config_source="public_spec_fixture"``.
    """
    t0 = time.perf_counter()
    probe_bench = _run_probe_benchmark()
    migration_bench = _run_migration_benchmark()
    diff_bench = _run_model_diff_benchmark()
    wall_s = time.perf_counter() - t0

    report: dict[str, Any] = {
        "schema": 1,
        "evidence_labels": {
            "archived_frozen": (
                "service_mixed_cold_frozen.json, d3_multi_dim_dse_frozen.json, "
                "coloc_qos_frozen.json, pv.json, v3_burst.json"
            ),
            "archived_observed": (
                "service_mixed_cold_observed.jsonl, coloc_qos_holdout_observed.json"
            ),
            "synthetic_fixtures": (
                "Dense-32B-BF16 and Full-Attn-MoE-120B-A12B tagged config_source='public_spec_fixture'"
            ),
        },
        "cpu_wall_s": round(wall_s, 6),
        "probe_benchmark": probe_bench,
        "migration_benchmark": migration_bench,
        "model_diff_benchmark": diff_bench,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_summary(report: Mapping[str, Any]) -> None:
    pb = report["probe_benchmark"]
    mb = report["migration_benchmark"]
    db = report["model_diff_benchmark"]
    print(f"InfraRig v0.3B Offline Controlled Benchmarks (cpu_wall_s={report['cpu_wall_s']:.3f}s)")
    print("-" * 76)
    print(
        f"{'probe_benchmark':<24} "
        f"voi={pb['voi_mean_probes_to_resolve']:.3f}  "
        f"rand={pb['random_mean_probes_to_resolve']:.3f}  "
        f"fixed={pb['fixed_mean_probes_to_resolve']:.3f}  "
        f"red_vs_rand={pb['voi_vs_random_probe_reduction_pct']:.1f}%"
    )
    print(
        f"{'  decision_regret@1':<24} "
        f"voi={pb['voi_mean_decision_regret']:.4f}  "
        f"rand={pb['random_mean_decision_regret']:.4f}  "
        f"fixed={pb['fixed_mean_decision_regret']:.4f}"
    )
    for name, sc in pb["scenarios"].items():
        print(
            f"  - {name:<28} top={sc['top_probe_id']:<18} "
            f"voi={sc['voi_mean_probes_to_resolve']:.2f} "
            f"rand={sc['random_mean_probes_to_resolve']:.2f} "
            f"fixed={sc['fixed_mean_probes_to_resolve']:.2f}"
        )
    print(
        f"{'migration_benchmark':<24} "
        f"cases={mb['case_count']}  "
        f"high_risk={mb['high_risk_cases_detected']}/{mb['high_risk_cases_expected']}  "
        f"recall={mb['high_risk_recall']:.3f}"
    )
    for cname, cdata in mb["cases"].items():
        print(
            f"  - {cname:<32} src={cdata['config_source']:<22} "
            f"recall={cdata['recall']:.2f}  mem={cdata['regime_transition']}"
        )
    print(
        f"{'model_diff_benchmark':<24} "
        f"defects={db['defects_detected']}/{db['defects_injected']}  "
        f"recall={db['recall']:.3f}  "
        f"benign_fp={db['benign_false_positives']}/{db['benign_refinements']}  "
        f"fpr={db['false_positive_rate']:.3f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run InfraRig v0.3B offline controlled benchmarks on archived datasets."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (serialized with sort_keys=True, allow_nan=False).",
    )
    args = parser.parse_args(argv)
    report = run_all_benchmarks()
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    _print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
