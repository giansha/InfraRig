"""Unit and counterexample tests for the pure Layer 1 v0.3B research kernel."""

from __future__ import annotations

import copy
import json
import math
import xml.etree.ElementTree as ET
from fractions import Fraction

import pytest

from infrarig.analysis import (
    ConstraintSpec,
    EvaluationRecord,
    HypothesisSpec,
    ObjectiveSpec,
    ObservationAnchor,
    ProbeCandidate,
    build_research_report,
    evaluate_hypotheses,
    export_research_markdown,
    export_research_svg,
    model_diff,
    plan_discriminating_probes,
)
from infrarig.assembly import Model


def _base_doc() -> dict:
    return {
        "version": 1,
        "metadata": {
            "analysis": {"scopes": {"src": "host", "decode/core": "gpu", "sink": "host"}},
            "hierarchy": {
                "decode": {
                    "template": "decode_stage",
                    "parent": None,
                    "components": ["decode/core"],
                    "resources": [],
                    "subsystems": [],
                    "exposed": {"in": "decode/core.in", "out": "decode/core.out"},
                }
            },
        },
        "resources": {
            "gpu/compute": {"kind": "flow", "unit": "flops", "capacity": 1000, "sharing": "shared"},
            "gpu/mem": {"kind": "pool", "unit": "bytes", "capacity": 100},
        },
        "costs": {
            "src": ["submit"],
            "decode/core": ["run"],
            "sink": ["recv"],
        },
        "components": {
            "src": {
                "type": "source",
                "scope": "src",
                "params": {},
                "bind": {"mem": "gpu/mem"},
            },
            "decode/core": {
                "type": "worker",
                "scope": "decode/core",
                "params": {"depth": 1},
                "bind": {"mem": "gpu/mem", "bw": "gpu/compute"},
                "controls": ["gpu/compute"],
            },
            "sink": {
                "type": "sink",
                "scope": "sink",
                "params": {},
                "bind": {"mem": "gpu/mem"},
            },
        },
        "links": [
            ["src.out", "decode/core.in"],
            ["decode/core.out", "sink.in", 5],
        ],
        "inputs": [
            {"at_ns": 0, "to": "src.in", "payload": 1},
            {"at_ns": 10, "to": "src.in", "payload": 2},
        ],
    }


def _strict_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def _rec(
    candidate_id: str,
    scenario_id: str,
    *,
    ttft_ms: float | Fraction,
    goodput_rps: float | Fraction,
    status: str = "feasible",
    constraints: dict[str, bool | None] | None = None,
) -> EvaluationRecord:
    return EvaluationRecord(
        candidate_id=candidate_id,
        scenario_id=scenario_id,
        params={"variant": candidate_id},
        objectives={"ttft_ms": ttft_ms, "goodput_rps": goodput_rps},
        constraints={} if constraints is None else constraints,
        status=status,
    )


def test_model_diff_identical_and_costs_snapshots():
    doc = _base_doc()
    m1 = Model(doc)
    m2 = Model(copy.deepcopy(doc))

    same = model_diff(m1, m2)
    assert same["schema"] == 1
    assert same["identical"] is True
    assert same["base_sha256"] == same["target_sha256"]
    assert same["risk_flags"] == []
    assert same["summary_counts"]["risk_flags_total"] == 0
    _strict_json(same)

    # Also matches plain dict vs Model hash.
    same_dict = model_diff(m1, copy.deepcopy(doc))
    assert same_dict["identical"] is True

    # Order-independent link equality.
    reordered = copy.deepcopy(doc)
    reordered["links"] = list(reversed(reordered["links"]))
    diff_order = model_diff(doc, reordered)
    assert diff_order["links"]["added"] == []
    assert diff_order["links"]["removed"] == []

    # Costs-only change flips identical to False.
    costs_doc = copy.deepcopy(doc)
    costs_doc["costs"]["sink"].append("extra_cost")
    diff_costs = model_diff(doc, costs_doc)
    assert diff_costs["identical"] is False
    assert diff_costs["base_sha256"] != diff_costs["target_sha256"]
    assert diff_costs["costs"]["changed"] is True
    assert "sink" in diff_costs["costs"]["modified"]

    # Snapshots-only change flips identical to False.
    snap_doc = copy.deepcopy(doc)
    snap_doc["snapshots"] = [
        {
            "source_id": "s0",
            "source_epoch": 1,
            "key": "mem_used",
            "version": 1,
            "sampled_at": 0,
            "delivered_at": 5,
            "value": 42,
        }
    ]
    diff_snap = model_diff(doc, snap_doc)
    assert diff_snap["identical"] is False
    assert diff_snap["snapshots"]["changed"] is True
    assert diff_snap["snapshots"]["base_count"] == 0
    assert diff_snap["snapshots"]["target_count"] == 1
    _strict_json(diff_snap)


def test_model_diff_all_six_risk_flags():
    base = _base_doc()
    target = copy.deepcopy(base)

    # 1. duplicated_shared_resource (high): split shared gpu/mem to gpu/mem_dup with same sig.
    target["resources"]["gpu/mem_dup"] = {"kind": "pool", "unit": "bytes", "capacity": 100}
    target["components"]["decode/core"]["bind"]["mem"] = "gpu/mem_dup"

    # 2. input_workload_changed (high)
    target["inputs"].append({"at_ns": 20, "to": "src.in", "payload": 3})

    # 3. dropped_control_edge (medium)
    target["components"]["decode/core"]["controls"] = []

    # 4. changed_resource_policy (medium)
    target["resources"]["gpu/compute"]["sharing"] = "exclusive"
    target["resources"]["gpu/compute"]["concurrency_curve"] = [[1, 1], [2, "0.7"]]

    # 5. boundary_port_mismatch (medium): change exposed keys and drop external link.
    target["metadata"]["hierarchy"]["decode"]["exposed"] = {"in": "decode/core.in"}
    target["links"] = [["src.out", "decode/core.in"]]

    # 6. unlinked_component (low)
    target["components"]["dangling"] = {
        "type": "worker",
        "scope": "dangling",
        "params": {},
        "bind": {"mem": "gpu/mem"},
    }
    target["costs"]["dangling"] = ["idle"]

    diff = model_diff(base, target)
    flags_by_code = {f["code"]: f for f in diff["risk_flags"]}
    assert set(flags_by_code) == {
        "duplicated_shared_resource",
        "input_workload_changed",
        "dropped_control_edge",
        "changed_resource_policy",
        "boundary_port_mismatch",
        "unlinked_component",
    }
    assert flags_by_code["duplicated_shared_resource"]["severity"] == "high"
    assert flags_by_code["input_workload_changed"]["severity"] == "high"
    assert flags_by_code["dropped_control_edge"]["severity"] == "medium"
    assert flags_by_code["changed_resource_policy"]["severity"] == "medium"
    assert flags_by_code["boundary_port_mismatch"]["severity"] == "medium"
    assert flags_by_code["unlinked_component"]["severity"] == "low"
    assert diff["summary_counts"]["risk_flags_high"] == 2
    assert diff["summary_counts"]["risk_flags_medium"] == 3
    assert diff["summary_counts"]["risk_flags_low"] == 1
    assert diff["inputs_changed"] is True
    _strict_json(diff)


def test_model_diff_valid_subsystem_refine_no_false_positive():
    base = _base_doc()
    target = copy.deepcopy(base)

    # Replace internal actor decode/core with decode/stage1 -> decode/stage2,
    # keeping exposed keys {"in", "out"} and external peers (src.out, in) & (sink.in, out).
    del target["components"]["decode/core"]
    del target["costs"]["decode/core"]
    target["components"]["decode/stage1"] = {
        "type": "worker",
        "scope": "decode/stage1",
        "params": {},
        "bind": {"mem": "gpu/mem", "bw": "gpu/compute"},
        "controls": ["gpu/compute"],
    }
    target["components"]["decode/stage2"] = {
        "type": "worker",
        "scope": "decode/stage2",
        "params": {},
        "bind": {"mem": "gpu/mem", "bw": "gpu/compute"},
        "controls": ["gpu/compute"],
    }
    target["costs"]["decode/stage1"] = ["run1"]
    target["costs"]["decode/stage2"] = ["run2"]
    target["metadata"]["hierarchy"]["decode"]["components"] = ["decode/stage1", "decode/stage2"]
    target["metadata"]["hierarchy"]["decode"]["exposed"] = {
        "in": "decode/stage1.in",
        "out": "decode/stage2.out",
    }
    target["links"] = [
        ["src.out", "decode/stage1.in"],
        ["decode/stage1.out", "decode/stage2.in"],
        ["decode/stage2.out", "sink.in", 5],
    ]

    diff = model_diff(base, target)
    codes = {f["code"] for f in diff["risk_flags"]}
    assert "boundary_port_mismatch" not in codes
    sub = diff["subsystem_summary"]["decode"]
    assert sub["status"] == "modified"
    assert sub["exposed_changed"] is False
    assert sub["external_boundary_changed"] is False
    assert sub["removed_components"] == ["decode/core"]
    assert sub["added_components"] == ["decode/stage1", "decode/stage2"]
    _strict_json(diff)


def test_evaluate_hypotheses_consistent_falsified_all_falsified_and_v02b():
    hyps = [
        HypothesisSpec("H_fast", "Low overhead", prior_weight=1.0, predicted_decision="opt_a"),
        HypothesisSpec("H_mid", "Moderate overhead", prior_weight=3.0, predicted_decision="opt_b"),
        HypothesisSpec("H_slow", "High overhead", prior_weight=1.0, predicted_decision="opt_c"),
    ]
    anchors = [
        ObservationAnchor("a1", "ttft_ms", observed_value=100.0, rel_tol=0.10, abs_tol=0.0, unit="ms"),
        ObservationAnchor("a2", "tpot_ms", observed_value=10.0, rel_tol=0.05, abs_tol=1.0, unit="ms"),
    ]
    preds = {
        "H_fast": {"a1": 75.0, "a2": 9.8},   # fails a1 (25 > 10)
        "H_mid": {"a1": 105.0, "a2": 10.9},  # passes both (abs_tol=1.0 > 0.5 on a2!)
        "H_slow": {"a1": 109.0, "a2": 10.2}, # passes both
    }
    divs = {
        "H_fast": {
            "structural_delta_ns": 120,
            "step_service_delta_ns": 40,
            "exposed_wait_delta_ns": 80,
            "earliest_step": 2,
        }
    }

    ev = evaluate_hypotheses(hyps, preds, anchors, divergence_reports=divs)
    assert ev["all_falsified"] is False
    assert ev["falsified_hypothesis_ids"] == ["H_fast"]
    assert set(ev["consistent_hypothesis_ids"]) == {"H_mid", "H_slow"}
    assert ev["normalized_weights"]["H_fast"] == 0.0
    assert math.isclose(ev["normalized_weights"]["H_mid"], 0.75)
    assert math.isclose(ev["normalized_weights"]["H_slow"], 0.25)
    assert ev["hypotheses"]["H_fast"]["divergence_summary"] == {
        "structural_delta_ns": 120,
        "step_service_delta_ns": 40,
        "exposed_wait_delta_ns": 80,
    }
    assert ev["divergence_reports"]["H_fast"]["earliest_step"] == 2
    _strict_json(ev)

    # Empty observations -> all untested.
    untested = evaluate_hypotheses(hyps, {}, ())
    assert untested["all_falsified"] is False
    assert set(untested["untested_hypothesis_ids"]) == {"H_fast", "H_mid", "H_slow"}
    assert math.isclose(sum(untested["normalized_weights"].values()), 1.0)

    # All falsified -> explicit flag, zero weights, no fake winner.
    bad_anchors = [ObservationAnchor("a_far", "ttft_ms", observed_value=500.0, rel_tol=0.05)]
    bad_preds = {h.hypothesis_id: {"a_far": 100.0} for h in hyps}
    all_bad = evaluate_hypotheses(hyps, bad_preds, bad_anchors)
    assert all_bad["all_falsified"] is True
    assert all_bad["live_hypothesis_ids"] == []
    assert all_bad["best_consistent_id"] is None
    assert all(w == 0.0 for w in all_bad["normalized_weights"].values())
    _strict_json(all_bad)


def test_plan_discriminating_probes_voi_ranking_and_edge_cases():
    hyps = [
        HypothesisSpec("H1", "Opt A wins", predicted_decision="opt_a"),
        HypothesisSpec("H2", "Opt A wins too", predicted_decision="opt_a"),
        HypothesisSpec("H3", "Opt B wins", predicted_decision="opt_b"),
    ]
    probes = [
        ProbeCandidate("p_diag", "Separates H1 vs H2 only (same decision)", cost=1.0, metrics=("m",)),
        ProbeCandidate("p_flip", "Separates H3 vs H1/H2 (flips decision)", cost=1.0, metrics=("m",)),
    ]
    # p_diag has larger raw separation between H1 & H2 (same decision opt_a),
    # while keeping H3 within noise_floor=0.03 of both H1 and H2 (diagnostic-only).
    # p_flip has smaller raw separation but cleanly separates H3 (opt_b) from H1/H2.
    preds = {
        "H1": {"p_diag": {"m": 1.00}, "p_flip": {"m": 1.00}},
        "H2": {"p_diag": {"m": 1.05}, "p_flip": {"m": 1.00}},
        "H3": {"p_diag": {"m": 1.02}, "p_flip": {"m": 1.04}},
    }

    plan = plan_discriminating_probes(
        hyps,
        preds,
        probes,
        decision_regret_span=0.5,
        decision_weight=1.0,
        noise_floor=0.03,
    )
    assert plan["already_resolved"] is False
    assert plan["decision_already_invariant"] is False
    assert plan["top_probe_id"] == "p_flip"
    assert plan["ranked_probes"][0]["separation"] < plan["ranked_probes"][1]["separation"]
    assert plan["ranked_probes"][0]["resolves_decision_flip"] is True
    assert plan["ranked_probes"][1]["resolves_decision_flip"] is False
    assert plan["indistinguishable_pairs"] == []
    _strict_json(plan)

    # Zero-scale predictions -> finite separation == 0.0 and indistinguishable pairs reported.
    zero_preds = {h.hypothesis_id: {"p_zero": {"m": 0.0}} for h in hyps}
    zero_plan = plan_discriminating_probes(
        hyps, zero_preds, [ProbeCandidate("p_zero", "zero scale", cost=1.0, metrics=("m",))]
    )
    assert zero_plan["ranked_probes"][0]["separation"] == 0.0
    assert zero_plan["ranked_probes"][0]["score"] == 0.0
    assert len(zero_plan["indistinguishable_pairs"]) == 3
    _strict_json(zero_plan)

    # Same predicted_decision across all live hypotheses -> decision_already_invariant.
    inv_hyps = [
        HypothesisSpec("Ha", "same", predicted_decision="opt_a"),
        HypothesisSpec("Hb", "same", predicted_decision="opt_a"),
    ]
    inv_preds = {"Ha": {"p_diag": {"m": 1.0}}, "Hb": {"p_diag": {"m": 2.0}}}
    inv_plan = plan_discriminating_probes(inv_hyps, inv_preds, [probes[0]])
    assert inv_plan["decision_already_invariant"] is True
    assert inv_plan["ranked_probes"][0]["decision_flip_pairs"] == 0

    # Excluding falsified hypotheses leaves single live -> already_resolved.
    ev = evaluate_hypotheses(
        inv_hyps,
        {"Ha": {"a": 1.0}, "Hb": {"a": 100.0}},
        [ObservationAnchor("a", "m", observed_value=1.0, rel_tol=0.1)],
    )
    resolved = plan_discriminating_probes(inv_hyps, {}, [probes[0]], evaluation=ev)
    assert resolved["already_resolved"] is True
    assert resolved["ranked_probes"] == []

    # Invalid cost <= 0 raises ValueError.
    with pytest.raises(ValueError):
        ProbeCandidate("p_bad", "bad cost", cost=0.0)
    with pytest.raises(ValueError):
        ProbeCandidate("p_neg", "neg cost", cost=-2.0)

    # Missing surviving hypothesis prediction raises ValueError.
    with pytest.raises(ValueError):
        plan_discriminating_probes(
            inv_hyps,
            {"Ha": {"p_diag": {"m": 1.0}}},
            [probes[0]],
        )


def test_build_research_report_checklist_and_l1_exports():
    objs = [
        ObjectiveSpec("ttft_ms", "lower", "ms", "client_e2e", tie_fraction=0.03),
        ObjectiveSpec("goodput_rps", "higher", "rps", "client_e2e", tie_fraction=0.03),
    ]
    cons = [ConstraintSpec("vram_ok", "==", True, "", hard=True)]
    records = {
        "s_mixed": [
            _rec("base", "s_mixed", ttft_ms=100.0, goodput_rps=10.0, constraints={"vram_ok": True}),
            _rec("opt_spec", "s_mixed", ttft_ms=110.0, goodput_rps=15.0, constraints={"vram_ok": True}),
            _rec(
                "opt_chunk",
                "s_mixed",
                ttft_ms=80.0,
                goodput_rps=12.0,
                constraints={"vram_ok": None},
                status="unknown",
            ),
        ]
    }
    base_doc = _base_doc()
    changed_input_doc = copy.deepcopy(base_doc)
    changed_input_doc["inputs"].append({"at_ns": 30, "to": "src.in", "payload": 3})
    diffs = {"opt_spec": model_diff(base_doc, changed_input_doc)}

    mig_audit = {
        "memory_comparison": {"regime_transition": "safe -> overflow"},
        "operator_coverage": [{"role": "moe_ffn", "tier": "unseen_operator_family"}],
        "negative_transfer_risks": [
            {
                "risk_id": "memory_overflow:target",
                "severity": "high",
                "message": "Target exceeds device VRAM.",
            }
        ],
        "prioritized_bench_plan": [],
    }
    hyps = [
        HypothesisSpec("H1", "a", predicted_decision="base"),
        HypothesisSpec("H2", "b", predicted_decision="opt_spec"),
    ]
    probe_plan = plan_discriminating_probes(
        hyps,
        {"H1": {"p1": {"m": 1.0}}, "H2": {"p1": {"m": 2.0}}},
        [ProbeCandidate("p1", "discriminating", cost=1.0, metrics=("m",))],
    )

    # Unacknowledged high risk + workload mismatch in optimization_comparison + unknown candidate.
    report = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=objs,
        constraints=cons,
        records_by_scenario=records,
        model_diffs=diffs,
        migration_audit=mig_audit,
        probe_plan=probe_plan,
        simpy_parity={"status": "skipped_missing_simpy", "checked": 0},
        cost_accounting={"exact_runs": 3, "cache_hits": 0},
        artifacts_sha256={"base": "abc123"},
    )
    assert report["schema"] == 1
    assert len(report["study_digest"]) == 64
    cl = report["review_checklist"]
    assert cl["workload_parity"]["status"] == "failed"
    assert cl["resource_integrity"]["status"] == "passed"
    assert cl["feasibility_resolved"]["status"] == "failed"
    assert cl["migration_negative_transfer"]["status"] == "failed"
    assert cl["hypothesis_convergence"]["status"] == "failed"
    assert cl["hypothesis_convergence"]["next_probe_id"] == "p1"
    assert cl["simpy_parity"]["status"] == "skipped_missing_simpy"
    assert report["checklist_passed"] is False
    _strict_json(report)

    # Migration study_kind waives workload_parity; non-empty acknowledged_risks waives risk_id.
    waived = build_research_report(
        study_kind="migration",
        baseline_id="base",
        objectives=objs,
        constraints=cons,
        records_by_scenario=records,
        model_diffs=diffs,
        migration_audit=mig_audit,
        acknowledged_risks={"memory_overflow:target": "Offline sizing only; TP=2 planned."},
        simpy_parity={"status": "passed", "checked": 2},
    )
    assert waived["review_checklist"]["workload_parity"]["status"] == "waived_by_study_kind"
    assert waived["review_checklist"]["migration_negative_transfer"]["status"] == "passed"
    assert len(waived["review_checklist"]["migration_negative_transfer"]["acknowledged"]) == 1
    assert waived["review_checklist"]["simpy_parity"]["status"] == "passed"
    _strict_json(waived)

    # L1 Markdown export has all 7 required sections.
    md = export_research_markdown(waived)
    for idx in range(1, 8):
        assert f"## {idx}." in md

    # L1 SVG exports are valid XML in both pareto and tradeoff modes.
    svg_pareto = export_research_svg(waived, mode="pareto")
    root_p = ET.fromstring(svg_pareto)
    assert root_p.tag.endswith("svg")

    svg_trade = export_research_svg(waived, mode="tradeoff")
    root_t = ET.fromstring(svg_trade)
    assert root_t.tag.endswith("svg")
    assert "opt_spec" in svg_trade
    assert "+50.0%" in svg_trade

    # Unknown mode raises ValueError.
    with pytest.raises(ValueError):
        export_research_svg(waived, mode="invalid")  # type: ignore[arg-type]


def test_build_research_report_study_digest_ignores_wall_clock():
    objs = [
        ObjectiveSpec("ttft_ms", "lower", "ms", "client_e2e", tie_fraction=0.03),
        ObjectiveSpec("goodput_rps", "higher", "rps", "client_e2e", tie_fraction=0.03),
    ]
    base_doc = _base_doc()
    alt_doc = copy.deepcopy(base_doc)
    alt_doc["components"]["decode/core"]["params"]["depth"] = 2

    def _make_records(wall_a: float, wall_b: float) -> dict[str, list[EvaluationRecord]]:
        return {
            "s0": [
                EvaluationRecord(
                    candidate_id="base",
                    scenario_id="s0",
                    params={"variant": "base"},
                    objectives={"ttft_ms": 100.0, "goodput_rps": 10.0},
                    constraints={"vram_ok": True},
                    status="feasible",
                    eval_wall_s=wall_a,
                ),
                EvaluationRecord(
                    candidate_id="opt",
                    scenario_id="s0",
                    params={"variant": "opt"},
                    objectives={"ttft_ms": 80.0, "goodput_rps": 12.0},
                    constraints={"vram_ok": True},
                    status="feasible",
                    eval_wall_s=wall_b,
                ),
            ]
        }

    r1 = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=objs,
        records_by_scenario=_make_records(0.12, 0.34),
        model_diffs={"opt": model_diff(base_doc, alt_doc)},
        cost_accounting={
            "exact_runs": 2,
            "cache_hits": 0,
            "eval_wall_s": 0.46,
            "exact_wall_s": 0.40,
            "coarse_wall_s": 0.06,
            "total_wall_s": 0.51,
            "simpy_wall_s": 0.11,
        },
    )
    r2 = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=objs,
        records_by_scenario=_make_records(9.87, 6.54),
        model_diffs={"opt": model_diff(base_doc, alt_doc)},
        cost_accounting={
            "exact_runs": 2,
            "cache_hits": 0,
            "eval_wall_s": 16.41,
            "exact_wall_s": 12.00,
            "coarse_wall_s": 4.41,
            "total_wall_s": 21.05,
            "simpy_wall_s": 3.22,
        },
    )

    assert r1["study_digest"] == r2["study_digest"]
    # Returned cost_accounting and record timings remain intact.
    assert r1["cost_accounting"]["total_wall_s"] == 0.51
    assert r2["cost_accounting"]["total_wall_s"] == 21.05
    assert r1["pareto_by_scenario"]["s0"]["front"][0]["eval_wall_s"] == 0.34
    assert r2["pareto_by_scenario"]["s0"]["front"][0]["eval_wall_s"] == 6.54
    _strict_json(r1)
    _strict_json(r2)

    # Changing objective, variant, model_diff, or checklist status changes study_digest.
    r_diff_obj = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=[
            ObjectiveSpec("ttft_ms", "lower", "ms", "client_e2e", tie_fraction=0.05),
            objs[1],
        ],
        records_by_scenario=_make_records(0.12, 0.34),
        model_diffs={"opt": model_diff(base_doc, alt_doc)},
        cost_accounting=r1["cost_accounting"],
    )
    assert r_diff_obj["study_digest"] != r1["study_digest"]

    r_diff_var = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=objs,
        variants=[{"candidate_id": "base"}, {"candidate_id": "opt"}],
        records_by_scenario=_make_records(0.12, 0.34),
        model_diffs={"opt": model_diff(base_doc, alt_doc)},
        cost_accounting=r1["cost_accounting"],
    )
    assert r_diff_var["study_digest"] != r1["study_digest"]

    changed_input_doc = copy.deepcopy(alt_doc)
    changed_input_doc["inputs"].append({"at_ns": 99, "to": "src.in", "payload": 9})
    r_diff_md = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=objs,
        records_by_scenario=_make_records(0.12, 0.34),
        model_diffs={"opt": model_diff(base_doc, changed_input_doc)},
        cost_accounting=r1["cost_accounting"],
    )
    assert r_diff_md["study_digest"] != r1["study_digest"]
    assert r_diff_md["review_checklist"]["workload_parity"]["status"] == "failed"

    r_diff_chk = build_research_report(
        study_kind="optimization_comparison",
        baseline_id="base",
        objectives=objs,
        records_by_scenario=_make_records(0.12, 0.34),
        model_diffs={"opt": model_diff(base_doc, alt_doc)},
        simpy_parity={"status": "passed", "checked": 2},
        cost_accounting=r1["cost_accounting"],
    )
    assert r_diff_chk["study_digest"] != r1["study_digest"]
