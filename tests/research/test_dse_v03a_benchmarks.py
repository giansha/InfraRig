"""Tests for offline cross-structure Phase 3 DSE validation benchmarks (v0.3A Task 3)."""

from __future__ import annotations

import json
import time

import pytest

from experiments.validation.dse_v03a_benchmarks import (
    run_all_benchmarks,
    run_coloc_dse_benchmark,
    run_grouped_dse_benchmark,
    run_qwen_dse_benchmark,
)


def test_grouped_dse_benchmark_t6_and_v2() -> None:
    report = run_grouped_dse_benchmark()
    assert report["schema"] == 1
    assert report["benchmark"] == "grouped_gemm_t6_and_v2"
    assert "evidence_labels" in report
    assert {"measured", "predicted", "post_hoc"} <= set(report["evidence_labels"])
    assert report["cpu_wall_s"] >= 0.0

    # T6: 4 device x load groups, 9 candidates each (36 points total).
    t6 = report["t6"]
    assert t6["total_points"] == 36
    assert set(t6["groups"]) == {"4070/even", "4070/skew", "5090d/even", "5090d/skew"}
    for gname, g in t6["groups"].items():
        assert g["candidate_count"] == 9
        assert "pareto_central" in g
        assert set(g["by_k"]) == {"1", "2", "3"}
        # At K=2, observed regret must be <= 5.0% for every T6 group.
        assert g["by_k"]["2"]["observed_regret_pct"] <= 5.0, gname
        # Random-K and fixed heuristics must be reported for comparison.
        assert g["by_k"]["2"]["random_k"]["subsets"] == 36
        assert "original:4" in g["heuristics"]
        assert "prefetch:8" in g["heuristics"]
        assert g["by_k"]["2"]["observed_regret_pct"] <= g["by_k"]["2"]["random_k"][
            "expected_best_regret_pct"
        ]
    assert t6["summary"]["max_observed_regret_pct_k2"] <= 5.0

    # V2: 2 unseen loads, 3 candidates each (6 points total), 3 scenarios.
    v2 = report["v2"]
    assert v2["total_points"] == 6
    assert set(v2["groups"]) == {"v2_graded", "v2_extreme"}
    for load_name, g in v2["groups"].items():
        assert g["candidate_count"] == 3
        assert g["by_k"]["1"]["consensus_choice"] is None
        assert g["by_k"]["1"]["abstention_reason"] == "tie_in_scenario"
        assert g["by_k"]["2"]["observed_regret_pct"] == 0.0, load_name
        assert g["by_k"]["3"]["observed_regret_pct"] == 0.0, load_name
        assert g["by_k"]["2"]["random_k"]["subsets"] == 3
        assert "4" in g["heuristics"]
        assert "8" in g["heuristics"]
    assert v2["summary"]["max_observed_regret_pct_k2"] == 0.0


def test_qwen_dse_benchmark_unanimous_exclusion_and_reversals() -> None:
    report = run_qwen_dse_benchmark()
    assert report["schema"] == 1
    assert report["benchmark"] == "qwen_service_mixed_cold"
    assert {"measured", "predicted", "post_hoc"} <= set(report["evidence_labels"])
    assert report["cpu_wall_s"] >= 0.0

    # Unanimous exclusion of 8192 across mt524288_spill_bracket.
    ms = report["mt524288_spill_bracket"]["makespan"]
    gp = report["mt524288_spill_bracket"]["goodput"]
    assert [e["candidate_id"] for e in ms["by_k"]["2"]["unanimous_exclusions"]] == ["8192"]
    assert [e["candidate_id"] for e in gp["by_k"]["2"]["unanimous_exclusions"]] == ["8192"]

    # Strict K=1 honest abstention due to scenario disagreement (2048 vs 4096).
    assert ms["by_k"]["1"]["consensus_choice"] is None
    assert ms["by_k"]["1"]["abstention_reason"] == "scenario_disagreement"

    # K=2 shortlist ['2048', '4096'] achieves 0.0% observed makespan and goodput regret.
    assert ms["by_k"]["2"]["shortlist_ids"] == ["2048", "4096"]
    assert ms["by_k"]["2"]["observed_regret_pct"] == 0.0
    assert gp["by_k"]["2"]["shortlist_ids"] == ["2048", "4096"]
    assert gp["by_k"]["2"]["observed_regret_pct"] == 0.0

    # Naive always_max_8192 suffers ~33.31% makespan regret avoided by exclusion.
    assert ms["baselines"]["always_max_8192"]["observed_regret_pct"] == pytest.approx(
        33.314, abs=0.05
    )
    assert ms["baselines"]["always_min_2048"]["observed_regret_pct"] == 0.0
    assert ms["regret_avoided_vs_always_max_8192_pp"] == pytest.approx(33.314, abs=0.05)

    # 1D analytical V_cap scan in [0.87, 0.96] locates 2048 -> 4096 -> 8192 flip thresholds.
    vcap_scan = report["reversal_scans"]["v_cap_frac"]
    assert vcap_scan["lo"] == pytest.approx(0.87)
    assert vcap_scan["hi"] == pytest.approx(0.96)
    revs = vcap_scan["ranking_reversals"]
    pairs = {(r["left_winner"], r["right_winner"]): r["threshold"] for r in revs}
    assert ("2048", "4096") in pairs
    assert ("4096", "8192") in pairs
    assert 0.89 < pairs[("2048", "4096")] < 0.90
    assert 0.92 < pairs[("4096", "8192")] < 0.94

    # 1D analytical spec_accept scan in [1.0, 6.5] reports TPOT/goodput cliff thresholds.
    spec_scan = report["reversal_scans"]["spec_accept_length"]
    assert spec_scan["lo"] == pytest.approx(1.0)
    assert spec_scan["hi"] == pytest.approx(6.5)
    assert len(spec_scan["feasibility_cliffs"]) >= 1
    for cliff in spec_scan["feasibility_cliffs"]:
        assert 1.0 <= cliff["threshold"] <= 6.5

    # Cross-check against real DES simulator is recorded and tight.
    assert report["v_cap_des_parity"]["max_abs_threshold_diff"] < 1e-3


def test_coloc_dse_benchmark_pareto_shortlist_and_cliff() -> None:
    report = run_coloc_dse_benchmark()
    assert report["schema"] == 1
    assert report["benchmark"] == "coloc_qos_unseen"
    assert {"measured", "predicted", "post_hoc"} <= set(report["evidence_labels"])
    assert report["cpu_wall_s"] >= 0.0

    # 6-point QoS grid Pareto fronts on (be_units higher, p95_itl_ms lower).
    pareto = report["pareto_by_scenario"]
    assert set(pareto) == {"optimistic", "central", "pessimistic"}
    assert pareto["central"]["front_ids"] == ["h9.5_s6500", "h9.5_s3500"]
    assert set(pareto["optimistic"]["front_ids"]) == {"h11.0_s3500", "h9.5_s6500", "h9.5_s3500"}

    # Unanimous exclusions remove all 3 always-infeasible arms.
    assert sorted(e["candidate_id"] for e in report["by_k"]["2"]["unanimous_exclusions"]) == [
        "h11.0_s6500",
        "h12.5_s3500",
        "h12.5_s6500",
    ]

    # Strict K=1 honest abstention; K=2 shortlist hits 0.0% observed regret.
    assert report["by_k"]["1"]["consensus_choice"] is None
    assert report["by_k"]["1"]["abstention_reason"] == "scenario_disagreement"
    assert report["by_k"]["2"]["shortlist_ids"] == ["h11.0_s3500", "h9.5_s6500"]
    assert report["by_k"]["2"]["observed_regret_pct"] == 0.0

    # Baselines include coloc_uncontrolled, h12.5_s3500, h9.5_s3500, and random-K.
    baselines = report["baselines"]
    assert baselines["coloc_uncontrolled"]["observed_feasible_joint_slo"] is False
    assert baselines["h12.5_s3500"]["observed_feasible_joint_slo"] is False
    assert baselines["h9.5_s3500"]["observed_feasible_joint_slo"] is True
    assert baselines["h9.5_s3500"]["observed_regret_pct"] == pytest.approx(58.06, abs=0.05)
    assert report["by_k"]["1"]["random_k"]["feasible_subset_probability"] == pytest.approx(
        2 / 6, abs=1e-6
    )
    assert report["by_k"]["2"]["random_k"]["feasible_subset_probability"] == pytest.approx(
        9 / 15, abs=1e-6
    )

    # 1D itl_scale scan pinpoints exact p95 = 13.0 ms feasibility cliff for h11.0_s3500.
    scan = report["reversal_scans"]["itl_scale"]
    assert scan["lo"] == pytest.approx(0.92)
    assert scan["hi"] == pytest.approx(1.08)
    cliffs = [c for c in scan["feasibility_cliffs"] if c["candidate_id"] == "h11.0_s3500"]
    assert len(cliffs) == 1
    assert cliffs[0]["left_status"] == "feasible"
    assert cliffs[0]["right_status"] == "infeasible"
    assert "p95_le_13" in cliffs[0]["changed_constraints"]
    assert 0.96 < cliffs[0]["threshold"] < 0.97


def test_run_all_benchmarks_json_safe_and_fast() -> None:
    t0 = time.perf_counter()
    report = run_all_benchmarks()
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"benchmark suite too slow: {elapsed:.2f}s"

    assert report["schema"] == 1
    assert set(report["benchmarks"]) == {
        "grouped_gemm_t6_and_v2",
        "qwen_service_mixed_cold",
        "coloc_qos_unseen",
    }
    assert report["total_cpu_wall_s"] >= 0.0
    serialized = json.dumps(report, sort_keys=True, allow_nan=False)
    assert len(serialized) > 1000
