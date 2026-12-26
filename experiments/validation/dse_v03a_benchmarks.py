"""Offline cross-structure Phase 3 DSE validation benchmarks for InfraRig v0.3A.

Mathematical Model:
    Evaluates Layer 1 constrained DSE primitives (``pareto_frontier``,
    ``select_shortlist``, and ``scan_reversal_boundaries``) read-only across
    all three archived Phase 3 blind/retrospective structures without
    re-running hardware or modifying frozen artifacts:

    1. **Exact Uniform Random-K Baseline (Observed Ground Truth):**
       For candidate set ``C`` with empirically feasible subset ``F <= C`` and
       signed optimal measured objective ``z* = min_{c in F} z_obs(c)``, define
       percentage observed regret:
           r_obs(c) = 100 * (z_obs(c) - z*) / max(|z*|, 1e-12)  if c in F.
       Enumerating all ``binom(|C|, K)`` subsets ``T`` uniformly without
       replacement reports ``feasible_subset_probability = |{T : T & F != 0}|
       / binom(|C|, K)`` and conditional ``expected_best_regret_pct =
       mean_{T : T & F != 0} min_{c in T & F} r_obs(c)``.

    2. **Qwen4 WDDM Spill Analytical Reversal & Spec-Accept Evaluator:**
       Anchored on the frozen ``optimistic_no_spill`` Schema v1 DES schedule
       (``max_total_tokens = 524288``, ``prompt_tokens = [6144, 9216, 14336]``,
       ``sum(prompt_tokens) = 29,696``, ``B_moe_w2_out = 1,310,720 B/tok``,
       ``B_pcie = 50 B/ns``, ``T_spill_max = 778.4628 ms``), because all prefill
       steps lie on ``r2``'s critical path under ``sync_blocking = True`` and
       ``ring_backpressure = 0``:
           f_spill(B, alpha) = clip((R_peak(B) - alpha * V_total) / W_chunk(B), 0, 1)
           makespan(B, alpha) = makespan_base(B) + f_spill(B, alpha) * T_spill_max.
       Under frozen ``L_0 = 1.2`` (``spec_accept_weights = [80, 20]``), varying
       mean acceptance length ``L in [1.0, 6.5]`` scales decode waves as
       ``L_0 / L`` and maps ``r0``'s TPOT against the ``20.0 ms`` SLO cliff:
           tpot_r0(B, L) = (wait_r0(B) + decode_r01_base * L_0 / L) / 31.

    3. **Colocation QoS Exact Nonlinear-Sharing Plant Evaluator:**
       Reproduces ``coloc_qos_holdout._plant_step_flow_network`` in closed form
       for ``k = 2`` (``be_share(eff_cap) <= 0.4409 < eta_k / 2``):
           ls_share = eta_k - be_share(eff_cap),
           ls_itl_ms = (base_itl_ms * itl_scale) / max(1/20, ls_share),
       driving the exact 250 ms ``qos_controller@1`` discrete-tick recurrence
       (``low = high - 1.0 ms``, ``restore_bps = 2500``, ``poll_lag = 50 ms``)
       over the 24 s tidal schedule to bisect ``p95 = 13.0 ms`` feasibility
       cliffs and ranking reversals along ``itl_scale in [0.92, 1.08]``.

Reference(s):
    - ``infrarig/analysis/dse.py`` (v0.3A Layer 1 pure decision kernel).
    - ``experiments/grouped/subcore_model.py``, ``evaluation.py``,
      ``v2_shapes_frozen.json``, ``v2_shapes_observed.json``.
    - ``experiments/qwen/service_mixed_cold_study.py``,
      ``service_mixed_cold_frozen.json``, ``data/service_mixed_cold_observed.jsonl``.
    - ``experiments/colocation/coloc_qos_holdout.py``,
      ``coloc_qos_frozen.json``, ``data/coloc_qos_holdout_observed.json``.

Applicability:
    Pure offline CPU validation of InfraRig v0.3A DSE ranking, abstention,
    unanimous exclusion, Minimax-Regret Top-K shortlisting, and 1D boundary
    discovery across three structurally distinct systems workloads.

Simplifications & Omissions:
    - Reuses archived frozen predictions and measurements read-only; no live
      GPU experiments or prospective D3 blind tests are executed.
    - Analytical ``spec_accept_length`` scan holds DFLASH acceptance identical
      across concurrent requests and ignores stochastic draft variance observed
      on live synthetic cold prompts (``spec_accept_length = 5.49-6.40``).
    - ``V_cap`` analytical linearity holds for the archived ``mt524288``
      ``sync_blocking = True`` schedule with zero ring backpressure; parity is
      spot-checked directly against ``simulate_candidate``.
    - All sensitivity scenarios are deterministic structural brackets, not
      calibrated probability intervals.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from statistics import mean, median
from typing import Any

from infrarig.analysis.dse import (
    EvaluationRecord,
    ObjectiveSpec,
    pareto_frontier,
    scan_reversal_boundaries,
    select_shortlist,
)

from experiments.colocation import coloc_qos_holdout as coloc
from experiments.grouped.diagnosis import interleaved
from experiments.grouped.forecast import LOADS as T6_LOADS
from experiments.grouped.forecast import MAPPINGS as GROUPED_MAPPINGS
from experiments.grouped.forecast import ROOT as GROUPED_ROOT
from experiments.grouped.subcore_model import DEVICES as T6_DEVICES
from experiments.grouped.subcore_model import subcore_estimate
from experiments.grouped.sufficiency import VARIANTS as T6_VARIANTS
from experiments.qwen import prefill_8192_diagnosis as m2a
from experiments.qwen import service_mixed_cold_study as qwen

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_FROZEN_PATH = GROUPED_ROOT / "v2_shapes_frozen.json"
V2_OBSERVED_PATH = GROUPED_ROOT / "v2_shapes_observed.json"
QWEN_FROZEN_PATH = REPO_ROOT / "experiments" / "qwen" / "service_mixed_cold_frozen.json"
QWEN_OBSERVED_PATH = (
    REPO_ROOT / "experiments" / "qwen" / "data" / "service_mixed_cold_observed.jsonl"
)
COLOC_FROZEN_PATH = REPO_ROOT / "experiments" / "colocation" / "coloc_qos_frozen.json"
COLOC_OBSERVED_PATH = (
    REPO_ROOT / "experiments" / "colocation" / "data" / "coloc_qos_holdout_observed.json"
)


def _signed_obs(val: float, direction: str) -> float:
    return val if direction == "lower" else -val


def _observed_regret_pct(val: float, best_obs: float, direction: str) -> float:
    diff = _signed_obs(val, direction) - _signed_obs(best_obs, direction)
    denom = max(abs(best_obs), 1e-12)
    return 100.0 * diff / denom


def _random_k_summary(
    observed: Mapping[str, float],
    k: int,
    *,
    direction: str,
    feasible_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Exact uniform K-subset expectations over observed ground-truth outcomes."""
    all_ids = sorted(observed)
    feas = set(all_ids) if feasible_ids is None else (set(all_ids) & feasible_ids)
    eff_k = min(k, len(all_ids))
    subsets = list(itertools.combinations(all_ids, eff_k))
    best_obs = (
        min(observed[c] for c in feas)
        if (feas and direction == "lower")
        else max(observed[c] for c in feas)
        if feas
        else None
    )

    best_regrets: list[float] = []
    worst_regrets: list[float] = []
    hit_count = 0
    feasible_subsets = 0
    for sub in subsets:
        sub_feas = [c for c in sub if c in feas]
        if not sub_feas or best_obs is None:
            continue
        feasible_subsets += 1
        regs = [_observed_regret_pct(observed[c], best_obs, direction) for c in sub_feas]
        min_r = min(regs)
        best_regrets.append(min_r)
        worst_regrets.append(max(regs))
        if min_r == 0.0:
            hit_count += 1

    total = len(subsets)
    return {
        "k": eff_k,
        "subsets": total,
        "feasible_subsets": feasible_subsets,
        "feasible_subset_probability": feasible_subsets / total if total else 0.0,
        "hit_probability": hit_count / total if total else 0.0,
        "expected_best_regret_pct": mean(best_regrets) if best_regrets else None,
        "expected_worst_regret_pct": mean(worst_regrets) if worst_regrets else None,
    }


def _shortlist_observed_metrics(
    shortlist_ids: Sequence[str],
    observed: Mapping[str, float],
    *,
    direction: str,
    feasible_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate observed best/worst regret for a selected shortlist."""
    feas = set(observed) if feasible_ids is None else (set(observed) & feasible_ids)
    if not feas:
        return {
            "observed_feasible_hit": False,
            "observed_regret_pct": None,
            "observed_worst_regret_pct": None,
        }
    best_obs = (
        min(observed[c] for c in feas)
        if direction == "lower"
        else max(observed[c] for c in feas)
    )
    picked_feas = [c for c in shortlist_ids if c in feas]
    if not picked_feas:
        return {
            "observed_feasible_hit": False,
            "observed_regret_pct": None,
            "observed_worst_regret_pct": None,
        }
    regs = [_observed_regret_pct(observed[c], best_obs, direction) for c in picked_feas]
    return {
        "observed_feasible_hit": True,
        "observed_regret_pct": round(min(regs), 4),
        "observed_worst_regret_pct": round(max(regs), 4),
    }


def run_grouped_dse_benchmark() -> dict[str, Any]:
    """Run offline v0.3A DSE validation across archived T6 (36-pt) and V2 (6-pt) datasets."""
    t0 = time.perf_counter()
    obj_ns = (ObjectiveSpec("latency_ns", "lower", "ns", "kernel", tie_fraction=0.03),)

    # --- Part A: T6 36-point retrospective benchmark (4 device x load groups, 9 candidates each) ---
    t6_groups: dict[str, Any] = {}
    t6_mem_lat_bracket = (128, 256, 512)
    t6_regrets_k2: list[float] = []
    t6_rand_regrets_k2: list[float] = []
    t6_heur_orig4: list[float] = []
    t6_heur_pref8: list[float] = []

    for dev in T6_DEVICES:
        graphs = interleaved(GROUPED_ROOT / "data" / f"interleaved_{dev}.csv")
        for i, (load_name, rows) in enumerate(T6_LOADS.items()):
            gname = f"{dev}/{load_name}"
            actual: dict[str, float] = {}
            by_scenario: dict[str, list[EvaluationRecord]] = {
                f"lat_{lat}": [] for lat in t6_mem_lat_bracket
            }
            for v_idx, variant in enumerate(T6_VARIANTS):
                for j_idx, m in enumerate(GROUPED_MAPPINGS):
                    cid = f"{variant}:{m}"
                    actual[cid] = mean(w["ns"] for w in graphs[str(6 * v_idx + 3 * i + j_idx)][1:])
                    for lat in t6_mem_lat_bracket:
                        pred_ns = subcore_estimate(rows, m, variant, dev, mem_lat=lat)
                        by_scenario[f"lat_{lat}"].append(
                            EvaluationRecord(
                                candidate_id=cid,
                                scenario_id=f"lat_{lat}",
                                params={"variant": variant, "m": m},
                                objectives={"latency_ns": pred_ns},
                                constraints={},
                                status="feasible",
                                evidence="subcore_des_retrospective",
                            )
                        )

            best_cid = min(actual, key=actual.get)
            best_obs = actual[best_cid]
            pareto_central = pareto_frontier(by_scenario["lat_256"], obj_ns, tie_fraction=0.03)
            by_k: dict[str, Any] = {}
            for k in (1, 2, 3):
                sl = select_shortlist(by_scenario, obj_ns, budget_k=k, tie_fraction=0.03)
                obs_m = _shortlist_observed_metrics(sl["shortlist_ids"], actual, direction="lower")
                rand_k = _random_k_summary(actual, k, direction="lower")
                by_k[str(k)] = {
                    "shortlist_ids": sl["shortlist_ids"],
                    "consensus_choice": sl["consensus_choice"],
                    "abstention_reason": sl["abstention_reason"],
                    "solver": sl["solver"],
                    "reduction_ratio": sl["reduction_ratio"],
                    "unanimous_exclusions": sl["unanimous_exclusions"],
                    "worst_case_predicted_regret_pct": (
                        None
                        if sl["worst_case_regret"] is None
                        else round(sl["worst_case_regret"] * 100.0, 4)
                    ),
                    **obs_m,
                    "random_k": rand_k,
                }
            heuristics = {
                cid: {
                    "observed_ns": round(actual[cid], 3),
                    "observed_regret_pct": round(
                        _observed_regret_pct(actual[cid], best_obs, "lower"), 4
                    ),
                }
                for cid in ("original:4", "prefetch:8")
            }
            t6_regrets_k2.append(float(by_k["2"]["observed_regret_pct"]))
            t6_rand_regrets_k2.append(float(by_k["2"]["random_k"]["expected_best_regret_pct"]))
            t6_heur_orig4.append(heuristics["original:4"]["observed_regret_pct"])
            t6_heur_pref8.append(heuristics["prefetch:8"]["observed_regret_pct"])
            t6_groups[gname] = {
                "candidate_count": len(actual),
                "observed_best_id": best_cid,
                "observed_best_ns": round(best_obs, 3),
                "pareto_central": {
                    "front_ids": pareto_central["front_ids"],
                    "epsilon_band_ids": pareto_central["epsilon_band_ids"],
                    "dominated_ids": pareto_central["dominated_ids"],
                },
                "by_k": by_k,
                "heuristics": heuristics,
            }

    # --- Part B: V2 6-point blind holdout benchmark (2 unseen loads x 3 tiles, 3 frozen scenarios) ---
    v2_frozen = json.loads(V2_FROZEN_PATH.read_text(encoding="utf-8"))
    v2_obs_raw = json.loads(V2_OBSERVED_PATH.read_text(encoding="utf-8"))["samples_ns"]
    v2_data = v2_frozen["data"]
    v2_groups: dict[str, Any] = {}
    v2_regrets_k2: list[float] = []
    v2_rand_regrets_k2: list[float] = []

    for load_name in ("v2_graded", "v2_extreme"):
        actual = {m: float(median(v2_obs_raw[load_name][m])) for m in ("4", "8", "16")}
        best_cid = min(actual, key=actual.get)
        best_obs = actual[best_cid]
        by_scenario = {}
        for sc in ("central", "fast", "slow"):
            by_scenario[sc] = [
                EvaluationRecord(
                    candidate_id=m,
                    scenario_id=sc,
                    params={"m": int(m)},
                    objectives={
                        "latency_ns": float(v2_data["forecasts"][load_name][sc][m]["subcore_des_ns"])
                    },
                    constraints={},
                    status="feasible",
                    model_sha256=v2_data["forecasts"][load_name][sc][m]["model_sha256"],
                    evidence="frozen_v2_forecast",
                )
                for m in ("4", "8", "16")
            ]
        pareto_central = pareto_frontier(by_scenario["central"], obj_ns, tie_fraction=0.03)
        by_k = {}
        for k in (1, 2, 3):
            sl = select_shortlist(by_scenario, obj_ns, budget_k=k, tie_fraction=0.03)
            obs_m = _shortlist_observed_metrics(sl["shortlist_ids"], actual, direction="lower")
            rand_k = _random_k_summary(actual, k, direction="lower")
            by_k[str(k)] = {
                "shortlist_ids": sl["shortlist_ids"],
                "consensus_choice": sl["consensus_choice"],
                "abstention_reason": sl["abstention_reason"],
                "solver": sl["solver"],
                "reduction_ratio": sl["reduction_ratio"],
                "unanimous_exclusions": sl["unanimous_exclusions"],
                "worst_case_predicted_regret_pct": (
                    None
                    if sl["worst_case_regret"] is None
                    else round(sl["worst_case_regret"] * 100.0, 4)
                ),
                **obs_m,
                "random_k": rand_k,
            }
        heuristics = {
            m: {
                "observed_ns": round(actual[m], 3),
                "observed_regret_pct": round(_observed_regret_pct(actual[m], best_obs, "lower"), 4),
            }
            for m in ("4", "8", "16")
        }
        v2_regrets_k2.append(float(by_k["2"]["observed_regret_pct"]))
        v2_rand_regrets_k2.append(float(by_k["2"]["random_k"]["expected_best_regret_pct"]))
        v2_groups[load_name] = {
            "candidate_count": len(actual),
            "observed_best_id": best_cid,
            "observed_best_ns": round(best_obs, 3),
            "pareto_central": {
                "front_ids": pareto_central["front_ids"],
                "epsilon_band_ids": pareto_central["epsilon_band_ids"],
                "dominated_ids": pareto_central["dominated_ids"],
            },
            "by_k": by_k,
            "heuristics": heuristics,
        }

    cpu_wall_s = time.perf_counter() - t0
    return {
        "schema": 1,
        "benchmark": "grouped_gemm_t6_and_v2",
        "evidence_labels": {
            "measured": "Archived CUDA Graph timings: interleaved_{4070,5090d}.csv (T6) & v2_shapes_observed.json (V2)",
            "predicted": "subcore_estimate over mem_lat in {128, 256, 512} (T6 retrospective) & v2_shapes_frozen.json (V2 blind)",
            "post_hoc": "Offline Layer 1 DSE scoring & exact random-K regret comparison",
        },
        "cpu_wall_s": round(cpu_wall_s, 6),
        "t6": {
            "total_points": 36,
            "scenarios": [f"lat_{l}" for l in t6_mem_lat_bracket],
            "groups": t6_groups,
            "summary": {
                "mean_observed_regret_pct_k2": round(mean(t6_regrets_k2), 4),
                "max_observed_regret_pct_k2": round(max(t6_regrets_k2), 4),
                "mean_random_k2_expected_regret_pct": round(mean(t6_rand_regrets_k2), 4),
                "mean_heuristic_original4_regret_pct": round(mean(t6_heur_orig4), 4),
                "mean_heuristic_prefetch8_regret_pct": round(mean(t6_heur_pref8), 4),
            },
        },
        "v2": {
            "total_points": 6,
            "frozen_sha256": v2_frozen["sha256"],
            "scenarios": ["central", "fast", "slow"],
            "groups": v2_groups,
            "summary": {
                "mean_observed_regret_pct_k2": round(mean(v2_regrets_k2), 4),
                "max_observed_regret_pct_k2": round(max(v2_regrets_k2), 4),
                "mean_random_k2_expected_regret_pct": round(mean(v2_rand_regrets_k2), 4),
            },
        },
    }


def _load_qwen_observed_medians(path: Path) -> dict[str, dict[str, float]]:
    """Aggregate Gate 3.3a observed JSONL rows into per-budget medians."""
    by_budget: dict[str, dict[str, list[float]]] = {
        str(b): {"makespan_ms": [], "goodput_rps": []} for b in qwen.BUDGETS
    }
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("excluded") or row.get("error"):
            continue
        key = str(int(row.get("chunked_prefill_size", row.get("budget"))))
        by_budget[key]["makespan_ms"].append(float(row["makespan_ms"]))
        by_budget[key]["goodput_rps"].append(float(row["goodput_rps"]))
    return {
        b: {
            "makespan_ms": float(median(vals["makespan_ms"])),
            "goodput_rps": float(median(vals["goodput_rps"])),
        }
        for b, vals in by_budget.items()
    }


def run_qwen_dse_benchmark() -> dict[str, Any]:
    """Run offline v0.3A DSE validation on Gate 3.3a Qwen4 service-mixed-cold."""
    t0 = time.perf_counter()
    frozen = json.loads(QWEN_FROZEN_PATH.read_text(encoding="utf-8"))
    data = frozen["data"]
    obs_by_budget = _load_qwen_observed_medians(QWEN_OBSERVED_PATH)
    obs_ms = {b: vals["makespan_ms"] for b, vals in obs_by_budget.items()}
    obs_gp = {b: vals["goodput_rps"] for b, vals in obs_by_budget.items()}

    bracket = ("strict_early_spill", "central", "mild_spill")
    obj_ms = (ObjectiveSpec("makespan_ms", "lower", "ms", "request_batch", tie_fraction=0.03),)
    obj_gp = (ObjectiveSpec("goodput_rps", "higher", "rps", "request_batch", tie_fraction=0.03),)

    by_sc_ms: dict[str, list[EvaluationRecord]] = {}
    by_sc_gp: dict[str, list[EvaluationRecord]] = {}
    for sc in bracket:
        pts = data["scenarios"][sc]["points"]
        by_sc_ms[sc] = [
            EvaluationRecord(
                candidate_id=b,
                scenario_id=sc,
                params={"chunked_prefill_size": int(b)},
                objectives={"makespan_ms": float(pts[b]["makespan_ms"])},
                constraints={},
                status="feasible",
                model_sha256=pts[b]["model_sha256"],
                evidence="frozen_service_mixed_cold",
            )
            for b in ("2048", "4096", "8192")
        ]
        by_sc_gp[sc] = [
            EvaluationRecord(
                candidate_id=b,
                scenario_id=sc,
                params={"chunked_prefill_size": int(b)},
                objectives={"goodput_rps": float(pts[b]["goodput_rps"])},
                constraints={},
                status="feasible",
                model_sha256=pts[b]["model_sha256"],
                evidence="frozen_service_mixed_cold",
            )
            for b in ("2048", "4096", "8192")
        ]

    def _summarize_metric(
        records_by_sc: Mapping[str, Sequence[EvaluationRecord]],
        objs: Sequence[ObjectiveSpec],
        observed: Mapping[str, float],
        direction: str,
    ) -> dict[str, Any]:
        best_obs = min(observed.values()) if direction == "lower" else max(observed.values())
        by_k: dict[str, Any] = {}
        for k in (1, 2, 3):
            sl = select_shortlist(records_by_sc, objs, budget_k=k, tie_fraction=0.03)
            obs_m = _shortlist_observed_metrics(sl["shortlist_ids"], observed, direction=direction)
            rand_k = _random_k_summary(observed, k, direction=direction)
            by_k[str(k)] = {
                "shortlist_ids": sl["shortlist_ids"],
                "consensus_choice": sl["consensus_choice"],
                "abstention_reason": sl["abstention_reason"],
                "solver": sl["solver"],
                "reduction_ratio": sl["reduction_ratio"],
                "unanimous_exclusions": sl["unanimous_exclusions"],
                "worst_case_predicted_regret_pct": (
                    None
                    if sl["worst_case_regret"] is None
                    else round(sl["worst_case_regret"] * 100.0, 4)
                ),
                **obs_m,
                "random_k": rand_k,
            }
        baselines = {
            "always_max_8192": {
                "candidate_id": "8192",
                "observed_value": round(observed["8192"], 4),
                "observed_regret_pct": round(
                    _observed_regret_pct(observed["8192"], best_obs, direction), 4
                ),
            },
            "always_min_2048": {
                "candidate_id": "2048",
                "observed_value": round(observed["2048"], 4),
                "observed_regret_pct": round(
                    _observed_regret_pct(observed["2048"], best_obs, direction), 4
                ),
            },
        }
        avoided = round(
            baselines["always_max_8192"]["observed_regret_pct"]
            - float(by_k["2"]["observed_regret_pct"]),
            4,
        )
        return {
            "observed_best_id": (
                min(observed, key=observed.get)
                if direction == "lower"
                else max(observed, key=observed.get)
            ),
            "by_k": by_k,
            "baselines": baselines,
            "regret_avoided_vs_always_max_8192_pp": avoided,
        }

    ms_summary = _summarize_metric(by_sc_ms, obj_ms, obs_ms, "lower")
    gp_summary = _summarize_metric(by_sc_gp, obj_gp, obs_gp, "higher")

    # Analytical 1D reversal scans anchored on frozen optimistic_no_spill schedule.
    base_pts = data["scenarios"]["optimistic_no_spill"]["points"]
    total_prompt = int(data["workload"]["total_prompt_tokens"])
    t_spill_max_ms = (
        total_prompt * int(m2a.B_MOE_W2_OUT_PER_TOK) / float(m2a.PCIE_BW_B_PER_NS) / 1e6
    )
    v_total_mib = float(m2a.VRAM_TOTAL_MIB)
    alloc_params = {
        b: tuple(float(x) for x in qwen.allocator_estimate_mt524288(int(b)))
        for b in ("2048", "4096", "8192")
    }
    base_makespan_ms = {b: float(base_pts[b]["makespan_ms"]) for b in ("2048", "4096", "8192")}

    def _eval_vcap_analytical(alpha: float) -> list[EvaluationRecord]:
        v_cap_mib = alpha * v_total_mib
        recs: list[EvaluationRecord] = []
        for b in ("2048", "4096", "8192"):
            ws_mib, res_mib = alloc_params[b]
            f_spill = 0.0 if res_mib <= v_cap_mib else min(1.0, (res_mib - v_cap_mib) / ws_mib)
            ms_pred = base_makespan_ms[b] + f_spill * t_spill_max_ms
            recs.append(
                EvaluationRecord(
                    candidate_id=b,
                    scenario_id="vcap_scan",
                    params={"chunked_prefill_size": int(b), "v_cap_frac": alpha},
                    objectives={"makespan_ms": ms_pred},
                    constraints={},
                    status="feasible",
                    bottleneck={
                        "kind": "wddm_spill" if f_spill > 0.0 else "prefill_compute",
                        "f_spill": round(f_spill, 4),
                    },
                    evidence="post_hoc_analytical_spill_scan",
                )
            )
        return recs

    vcap_scan = scan_reversal_boundaries(
        _eval_vcap_analytical,
        "v_cap_frac",
        0.87,
        0.96,
        objectives=obj_ms,
        nominal=0.90,
        grid_points=19,
        tol=1e-4,
        max_iters=20,
        tie_fraction=0.0,
    )

    # Spot-check analytical V_cap linear identity directly against real Schema v1 DES simulator.
    pair_des_checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    for rev in vcap_scan["ranking_reversals"]:
        pair = (rev["left_winner"], rev["right_winner"])
        if pair not in (("2048", "4096"), ("4096", "8192")):
            continue
        alpha_f = Fraction(round(rev["threshold"] * 100_000), 100_000)
        des_l = qwen.simulate_candidate(int(pair[0]), "parity", alpha_f, scheduler="heap")
        des_r = qwen.simulate_candidate(int(pair[1]), "parity", alpha_f, scheduler="heap")
        # Exact linear gap in makespan converted to alpha delta via active spill slope.
        ws_l, res_l = alloc_params[pair[0]]
        ws_r, res_r = alloc_params[pair[1]]
        slope_l = (v_total_mib / ws_l) * t_spill_max_ms if res_l > float(alpha_f) * v_total_mib else 0.0
        slope_r = (v_total_mib / ws_r) * t_spill_max_ms if res_r > float(alpha_f) * v_total_mib else 0.0
        denom = abs(slope_r - slope_l)
        alpha_err = abs(des_l["makespan_ms"] - des_r["makespan_ms"]) / denom if denom > 0 else 0.0
        max_abs_diff = max(max_abs_diff, alpha_err)
        pair_des_checks.append(
            {
                "pair": f"{pair[0]}->{pair[1]}",
                "analytical_alpha": round(rev["threshold"], 6),
                "des_makespan_left_ms": des_l["makespan_ms"],
                "des_makespan_right_ms": des_r["makespan_ms"],
                "des_gap_ms": round(des_l["makespan_ms"] - des_r["makespan_ms"], 4),
                "implied_alpha_error": round(alpha_err, 6),
            }
        )

    # Analytical spec_accept_length scan in [1.0, 6.5] (tracks r0 TPOT <= 20.0 ms SLO cliff & goodput).
    l_frozen = 1.2  # E[accept] for spec_accept_weights = [80, 20, 0, 0, 0, 0, 0, 0]
    r0_wait_ms = {
        b: float(base_pts[b]["requests"][1]["ttft_ms"]) - float(base_pts[b]["requests"][0]["ttft_ms"])
        for b in ("2048", "4096", "8192")
    }
    decode_r01_base_ms = float(base_pts["4096"]["requests"][1]["completed_ms"]) - float(
        base_pts["4096"]["requests"][1]["ttft_ms"]
    )
    decode_r2_base_ms = float(base_pts["4096"]["requests"][2]["completed_ms"]) - float(
        base_pts["4096"]["requests"][2]["ttft_ms"]
    )
    r2_ttft_base_ms = {
        b: float(base_pts[b]["requests"][2]["ttft_ms"]) for b in ("2048", "4096", "8192")
    }

    def _eval_spec_analytical(spec_len: float) -> list[EvaluationRecord]:
        scale = l_frozen / spec_len
        recs: list[EvaluationRecord] = []
        for b in ("2048", "4096", "8192"):
            r0_tpot = (r0_wait_ms[b] + decode_r01_base_ms * scale) / 31.0
            r0_ok = r0_tpot <= 20.0
            passed = 3 if r0_ok else 2
            ms_pred = r2_ttft_base_ms[b] + decode_r2_base_ms * scale
            gp_pred = passed * 1000.0 / ms_pred
            recs.append(
                EvaluationRecord(
                    candidate_id=b,
                    scenario_id="spec_scan",
                    params={"chunked_prefill_size": int(b), "spec_accept_length": spec_len},
                    objectives={"goodput_rps": gp_pred, "makespan_ms": ms_pred},
                    constraints={"r0_tpot_le_20": r0_ok},
                    status="feasible" if r0_ok else "infeasible",
                    bottleneck={
                        "kind": "all_slo_pass" if r0_ok else "r0_tpot_slo_violation",
                        "r0_tpot_ms": round(r0_tpot, 3),
                    },
                    evidence="post_hoc_analytical_spec_scan",
                )
            )
        return recs

    spec_scan = scan_reversal_boundaries(
        _eval_spec_analytical,
        "spec_accept_length",
        1.0,
        6.5,
        objectives=(
            ObjectiveSpec("goodput_rps", "higher", "rps", "request_batch", tie_fraction=0.03),
        ),
        nominal=l_frozen,
        grid_points=23,
        tol=1e-3,
        max_iters=20,
        tie_fraction=0.0,
    )

    cpu_wall_s = time.perf_counter() - t0
    return {
        "schema": 1,
        "benchmark": "qwen_service_mixed_cold",
        "frozen_sha256": frozen["sha256"],
        "evidence_labels": {
            "measured": "Archived RTX 5090 D Gate 3.3a live observations (service_mixed_cold_observed.jsonl, n=6 blocks)",
            "predicted": "Immutable pre-measurement Schema v1 DES freeze (service_mixed_cold_frozen.json, mt524288_spill_bracket)",
            "post_hoc": "Analytical 1D V_cap & spec_accept boundary scans with DES endpoint parity check",
        },
        "cpu_wall_s": round(cpu_wall_s, 6),
        "observed_medians": {b: {k: round(v, 4) for k, v in vals.items()} for b, vals in obs_by_budget.items()},
        "mt524288_spill_bracket": {
            "scenarios": list(bracket),
            "makespan": ms_summary,
            "goodput": gp_summary,
        },
        "reversal_scans": {
            "v_cap_frac": vcap_scan,
            "spec_accept_length": spec_scan,
        },
        "v_cap_des_parity": {
            "checks": pair_des_checks,
            "max_abs_threshold_diff": round(max_abs_diff, 6),
        },
    }


def _coloc_plant_step_fast(
    eff_cap: int,
    ls_active: bool,
    anchors: Mapping[str, Any],
    itl_scale: Fraction,
    be_rate_scale: Fraction,
) -> tuple[Fraction, Fraction]:
    """Exact closed-form equivalent of ``coloc_qos_holdout._plant_step_flow_network`` for k=2."""
    base_itl_ms: Fraction = anchors["base_itl_ms"]
    be_solo_100: Fraction = anchors["be_solo_100_ups"]
    if not ls_active:
        be_frac = coloc._interp_exact(anchors["caps"], anchors["be_solo_share"], eff_cap)
        return base_itl_ms, be_frac * be_solo_100 * be_rate_scale
    if eff_cap == 0:
        return base_itl_ms * itl_scale, Fraction(0)
    be_frac = coloc._interp_exact(anchors["caps"], anchors["be_coloc_share"], eff_cap)
    be_max_scaled = max(1, int(round(be_frac * coloc.FLOW_SCALE)))
    eta_k = coloc.ETA_PARTIAL if eff_cap <= 50 else Fraction(1, 1)
    be_share = Fraction(be_max_scaled, coloc.FLOW_SCALE)
    if be_max_scaled <= (eta_k * coloc.FLOW_SCALE) / 2:
        ls_share = eta_k - be_share
    else:
        ls_share = eta_k / 2
    ls_itl_ms = (base_itl_ms * itl_scale) / max(Fraction(1, 20), ls_share)
    return ls_itl_ms, be_share * be_solo_100 * be_rate_scale


def run_coloc_dse_benchmark() -> dict[str, Any]:
    """Run offline v0.3A DSE validation on Gate 3.3b colocation QoS holdout."""
    t0 = time.perf_counter()
    frozen = json.loads(COLOC_FROZEN_PATH.read_text(encoding="utf-8"))
    data = frozen["data"]
    obs_summary = json.loads(COLOC_OBSERVED_PATH.read_text(encoding="utf-8"))["summary_by_arm"]

    grid_ids = list(data["forecasts"]["central"]["candidates"].keys())
    obs_be = {cid: float(obs_summary[cid]["be_total_units_median"]) for cid in grid_ids}
    obs_feas_ids = {cid for cid in grid_ids if bool(obs_summary[cid]["obs_feasible_joint_slo" if "obs_feasible_joint_slo" in obs_summary[cid] else "feasible_joint_slo"])}
    best_obs_be = max(obs_be[cid] for cid in obs_feas_ids)

    objs = (
        ObjectiveSpec("be_units", "higher", "units", "24s_schedule", tie_fraction=0.03),
        ObjectiveSpec("p95_itl_ms", "lower", "ms", "ls_step", tie_fraction=0.03),
    )
    scenarios = ("optimistic", "central", "pessimistic")
    by_scenario: dict[str, list[EvaluationRecord]] = {}
    for sc in scenarios:
        cands = data["forecasts"][sc]["candidates"]
        recs: list[EvaluationRecord] = []
        for cid, d in cands.items():
            sev_ok = float(d["ls_severe_gt13ms_pct"]) <= 25.0
            p95_ok = float(d["ls_step_itl_p95_ms"]) <= 13.0
            recs.append(
                EvaluationRecord(
                    candidate_id=cid,
                    scenario_id=sc,
                    params={
                        "high_watermark_ms": float(d["high_watermark_ms"]),
                        "suppress_bps": int(d["suppress_bps"]),
                    },
                    objectives={
                        "be_units": float(d["be_total_units"]),
                        "p95_itl_ms": float(d["ls_step_itl_p95_ms"]),
                    },
                    constraints={"severe_le_25": sev_ok, "p95_le_13": p95_ok},
                    status="feasible" if (sev_ok and p95_ok) else "infeasible",
                    model_sha256=d["model_sha256"],
                    evidence="frozen_coloc_qos_forecast",
                )
            )
        by_scenario[sc] = recs

    pareto_by_sc = {
        sc: {
            k: pf[k]
            for k in (
                "front_ids",
                "epsilon_band_ids",
                "dominated_ids",
                "unresolved_ids",
                "infeasible_ids",
            )
        }
        for sc, pf in (
            (sc, pareto_frontier(by_scenario[sc], objs, tie_fraction=0.03)) for sc in scenarios
        )
    }

    by_k: dict[str, Any] = {}
    for k in (1, 2, 3):
        sl = select_shortlist(
            by_scenario, objs, budget_k=k, tie_fraction=0.03, primary_objective="be_units"
        )
        obs_m = _shortlist_observed_metrics(
            sl["shortlist_ids"], obs_be, direction="higher", feasible_ids=obs_feas_ids
        )
        rand_k = _random_k_summary(obs_be, k, direction="higher", feasible_ids=obs_feas_ids)
        by_k[str(k)] = {
            "shortlist_ids": sl["shortlist_ids"],
            "consensus_choice": sl["consensus_choice"],
            "abstention_reason": sl["abstention_reason"],
            "solver": sl["solver"],
            "reduction_ratio": sl["reduction_ratio"],
            "unanimous_exclusions": sl["unanimous_exclusions"],
            "worst_case_predicted_regret_pct": (
                None
                if sl["worst_case_regret"] is None
                else round(sl["worst_case_regret"] * 100.0, 4)
            ),
            **obs_m,
            "random_k": rand_k,
        }

    def _baseline_row(arm_id: str) -> dict[str, Any]:
        s = obs_summary[arm_id]
        feas = bool(s["feasible_joint_slo"])
        be_val = float(s["be_total_units_median"])
        return {
            "arm_id": arm_id,
            "observed_be_units": be_val,
            "observed_p95_itl_ms": float(s["ls_step_itl_p95_ms_median"]),
            "observed_severe_pct": float(s["ls_severe_gt13ms_pct_median"]),
            "observed_feasible_joint_slo": feas,
            "observed_regret_pct": (
                round(_observed_regret_pct(be_val, best_obs_be, "higher"), 4) if feas else None
            ),
        }

    baselines = {
        arm: _baseline_row(arm)
        for arm in ("coloc_uncontrolled", "h12.5_s3500", "h9.5_s3500", "h9.5_s6500")
    }

    # Verify closed-form plant parity against FlowNetwork at nominal itl_scale=1.0.
    anchors = coloc._load_c1b_anchors()
    plant_max_diff = 0.0
    for eff_cap in (0, 25, 50, 75, 100):
        ref_itl, ref_be = coloc._plant_step_flow_network(
            eff_cap, True, anchors, Fraction(1), Fraction(1)
        )
        fast_itl, fast_be = _coloc_plant_step_fast(
            eff_cap, True, anchors, Fraction(1), Fraction(1)
        )
        plant_max_diff = max(
            plant_max_diff,
            abs(float(ref_itl - fast_itl)),
            abs(float(ref_be - fast_be)),
        )

    restore_step = max(1, (coloc.NOMINAL_CAP * coloc.RESTORE_BPS) // 10_000)
    n_ticks = coloc.HORIZON_NS // coloc.INTERVAL_NS
    interval_s = Fraction(coloc.INTERVAL_NS, 1_000_000_000)

    def _eval_itl_scale(itl_scale_f: float) -> list[EvaluationRecord]:
        sc_itl = Fraction(round(itl_scale_f * 10_000), 10_000)
        sc_be = Fraction(1, 1)
        cache: dict[tuple[int, bool], tuple[Fraction, Fraction]] = {}
        recs: list[EvaluationRecord] = []
        for hwm in coloc.HIGH_WATERMARKS_X100:
            low_wm = hwm - coloc.HYSTERESIS_X100
            for sup_bps in coloc.SUPPRESS_BPS_GRID:
                cid = coloc._cand_id(hwm, sup_bps)
                cap = coloc.NOMINAL_CAP
                snaps: list[tuple[int, int]] = []
                itls: list[float] = []
                be_tot = Fraction(0)
                for tk in range(n_ticks + 1):
                    t_ns = tk * coloc.INTERVAL_NS
                    if tk > 0:
                        ls_active, be_demand = coloc._phase_at(t_ns - coloc.INTERVAL_NS // 2)
                        eff_cap = min(cap, be_demand)
                        key = (eff_cap, ls_active)
                        if key not in cache:
                            cache[key] = _coloc_plant_step_fast(
                                eff_cap, ls_active, anchors, sc_itl, sc_be
                            )
                        ls_itl_ms, be_ups = cache[key]
                        be_tot += be_ups * interval_s
                        if ls_active:
                            steps = max(1, int(round((coloc.INTERVAL_NS / 1_000_000) / float(ls_itl_ms))))
                            itls.extend([float(ls_itl_ms)] * steps)
                        val_x100 = int(round(ls_itl_ms * 100))
                    else:
                        val_x100 = int(round(anchors["base_itl_ms"] * 100))
                    snaps.append((t_ns + coloc.POLL_LAG_NS, val_x100))
                    delivered = [v for d_ns, v in snaps if d_ns <= t_ns]
                    obs = delivered[-1] if delivered else None
                    nxt = cap
                    if obs is not None and obs > hwm:
                        nxt = max(coloc.MIN_CAP, (cap * sup_bps) // 10_000)
                    elif obs is not None and obs < low_wm and cap < coloc.NOMINAL_CAP:
                        nxt = min(coloc.NOMINAL_CAP, cap + restore_step)
                    cap = nxt
                itls.sort()
                p95_ms = itls[int(0.95 * (len(itls) - 1))]
                sev_pct = 100.0 * sum(1 for x in itls if x > 13.0) / len(itls)
                sev_ok = sev_pct <= 25.0
                p95_ok = p95_ms <= 13.0
                recs.append(
                    EvaluationRecord(
                        candidate_id=cid,
                        scenario_id="itl_scale_scan",
                        params={"high_watermark_ms": hwm / 100.0, "suppress_bps": sup_bps},
                        objectives={"be_units": float(be_tot), "p95_itl_ms": p95_ms},
                        constraints={"severe_le_25": sev_ok, "p95_le_13": p95_ok},
                        status="feasible" if (sev_ok and p95_ok) else "infeasible",
                        bottleneck={
                            "kind": "latch_down" if cap <= 5 else "oscillating_qos",
                            "p95_itl_ms": round(p95_ms, 3),
                        },
                        evidence="post_hoc_closed_loop_itl_scan",
                    )
                )
        return recs

    itl_scan = scan_reversal_boundaries(
        _eval_itl_scale,
        "itl_scale",
        0.92,
        1.08,
        objectives=objs,
        nominal=1.0,
        grid_points=17,
        tol=1e-4,
        max_iters=20,
        tie_fraction=0.0,
        primary_objective="be_units",
    )

    cpu_wall_s = time.perf_counter() - t0
    return {
        "schema": 1,
        "benchmark": "coloc_qos_unseen",
        "frozen_sha256": frozen["sha256"],
        "evidence_labels": {
            "measured": "Archived RTX 5090 D Gate 3.3b live observations (coloc_qos_holdout_observed.json, n=3 blocks)",
            "predicted": "Immutable pre-measurement FlowNetwork + qos_controller@1 freeze (coloc_qos_frozen.json)",
            "post_hoc": "Analytical closed-loop itl_scale cliff scan (verified against FlowNetwork)",
        },
        "cpu_wall_s": round(cpu_wall_s, 6),
        "observed_best_feasible_id": max(obs_feas_ids, key=lambda c: obs_be[c]),
        "observed_best_feasible_be_units": best_obs_be,
        "pareto_by_scenario": pareto_by_sc,
        "by_k": by_k,
        "baselines": baselines,
        "plant_flow_network_parity_max_diff": plant_max_diff,
        "reversal_scans": {"itl_scale": itl_scan},
    }


def run_all_benchmarks() -> dict[str, Any]:
    """Run all three offline cross-structure Phase 3 v0.3A DSE validation benchmarks."""
    t0 = time.perf_counter()
    grouped = run_grouped_dse_benchmark()
    qwen_rep = run_qwen_dse_benchmark()
    coloc_rep = run_coloc_dse_benchmark()
    total_wall_s = time.perf_counter() - t0
    return {
        "schema": 1,
        "suite": "infrarig_v03a_phase3_offline_benchmarks",
        "total_cpu_wall_s": round(total_wall_s, 6),
        "benchmarks": {
            "grouped_gemm_t6_and_v2": grouped,
            "qwen_service_mixed_cold": qwen_rep,
            "coloc_qos_unseen": coloc_rep,
        },
    }


def _print_summary(report: Mapping[str, Any]) -> None:
    b = report["benchmarks"]
    g = b["grouped_gemm_t6_and_v2"]
    q = b["qwen_service_mixed_cold"]
    c = b["coloc_qos_unseen"]

    print(
        f"=== InfraRig v0.3A Phase 3 Offline DSE Benchmarks "
        f"(total CPU wall: {report['total_cpu_wall_s']:.3f}s) ==="
    )

    print(f"\n[1] Grouped GEMM T6 (36-pt, retro) & V2 (6-pt, blind) [{g['cpu_wall_s']:.3f}s]")
    ts = g["t6"]["summary"]
    print(
        f"  T6 K=2 obs regret: mean={ts['mean_observed_regret_pct_k2']:.2f}%, "
        f"max={ts['max_observed_regret_pct_k2']:.2f}% | "
        f"random-K2={ts['mean_random_k2_expected_regret_pct']:.2f}% | "
        f"original:4={ts['mean_heuristic_original4_regret_pct']:.2f}% | "
        f"prefetch:8={ts['mean_heuristic_prefetch8_regret_pct']:.2f}%"
    )
    for gname, gr in g["t6"]["groups"].items():
        k2 = gr["by_k"]["2"]
        print(
            f"    {gname:12s}: K=2 {k2['shortlist_ids']} -> obs={k2['observed_regret_pct']:.2f}% "
            f"(rand={k2['random_k']['expected_best_regret_pct']:.2f}%, "
            f"excl={len(k2['unanimous_exclusions'])}/9)"
        )
    for lname, lr in g["v2"]["groups"].items():
        k2 = lr["by_k"]["2"]
        print(
            f"    {lname:12s}: K=1 abstain={lr['by_k']['1']['abstention_reason']} | "
            f"K=2 {k2['shortlist_ids']} -> obs={k2['observed_regret_pct']:.2f}% "
            f"(rand={k2['random_k']['expected_best_regret_pct']:.2f}%)"
        )

    print(f"\n[2] Qwen4 service-mixed-cold (Gate 3.3a, blind) [{q['cpu_wall_s']:.3f}s]")
    qms = q["mt524288_spill_bracket"]["makespan"]
    qgp = q["mt524288_spill_bracket"]["goodput"]
    print(
        f"  Makespan: excl={[e['candidate_id'] for e in qms['by_k']['2']['unanimous_exclusions']]} | "
        f"K=1 abstain={qms['by_k']['1']['abstention_reason']} | "
        f"K=2 {qms['by_k']['2']['shortlist_ids']} -> obs={qms['by_k']['2']['observed_regret_pct']:.2f}% "
        f"(avoided {qms['regret_avoided_vs_always_max_8192_pp']:.2f}pp vs always_max_8192)"
    )
    print(
        f"  Goodput : excl={[e['candidate_id'] for e in qgp['by_k']['2']['unanimous_exclusions']]} | "
        f"K=2 {qgp['by_k']['2']['shortlist_ids']} -> obs={qgp['by_k']['2']['observed_regret_pct']:.2f}% "
        f"(always_max_8192={qgp['baselines']['always_max_8192']['observed_regret_pct']:.2f}%)"
    )
    for rev in q["reversal_scans"]["v_cap_frac"]["ranking_reversals"]:
        print(
            f"  [Post-hoc] V_cap reversal: {rev['left_winner']} -> {rev['right_winner']} "
            f"@ alpha={rev['threshold']:.5f} (margin_rel={rev['margin_rel']:+.2%})"
        )
    print(
        f"  [Post-hoc] V_cap DES parity max_abs_threshold_diff="
        f"{q['v_cap_des_parity']['max_abs_threshold_diff']:.6f}"
    )
    for cl in q["reversal_scans"]["spec_accept_length"]["feasibility_cliffs"]:
        print(
            f"  [Post-hoc] spec_accept TPOT cliff ({cl['candidate_id']}): "
            f"{cl['left_status']} -> {cl['right_status']} @ L={cl['threshold']:.3f}"
        )

    print(f"\n[3] Colocation coloc-qos-unseen (Gate 3.3b, blind) [{c['cpu_wall_s']:.3f}s]")
    print(
        f"  Pareto front (central): {c['pareto_by_scenario']['central']['front_ids']} | "
        f"(optimistic): {c['pareto_by_scenario']['optimistic']['front_ids']}"
    )
    print(
        f"  Unanimous exclusions: {[e['candidate_id'] for e in c['by_k']['2']['unanimous_exclusions']]}"
    )
    print(
        f"  K=1 abstain={c['by_k']['1']['abstention_reason']} | "
        f"K=2 {c['by_k']['2']['shortlist_ids']} -> obs={c['by_k']['2']['observed_regret_pct']:.2f}% "
        f"(rand-K1 feas_prob={c['by_k']['1']['random_k']['feasible_subset_probability']:.1%}, "
        f"rand-K2 feas_prob={c['by_k']['2']['random_k']['feasible_subset_probability']:.1%})"
    )
    for arm, row in c["baselines"].items():
        print(
            f"    baseline {arm:18s}: BE={row['observed_be_units']:7.0f} "
            f"p95={row['observed_p95_itl_ms']:6.3f}ms sev={row['observed_severe_pct']:5.2f}% "
            f"feas={row['observed_feasible_joint_slo']} regret={row['observed_regret_pct']}"
        )
    for cl in c["reversal_scans"]["itl_scale"]["feasibility_cliffs"]:
        print(
            f"  [Post-hoc] itl_scale cliff ({cl['candidate_id']}): "
            f"{cl['left_status']} -> {cl['right_status']} @ {cl['threshold']:.5f} "
            f"({cl['changed_constraints']})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline v0.3A cross-structure Phase 3 DSE validation benchmarks."
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    args = parser.parse_args(argv)
    report = run_all_benchmarks()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
