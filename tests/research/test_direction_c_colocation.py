"""Regression tests for Direction C RTX 5090 D + live SGLang hardware validation."""

from __future__ import annotations

from experiments.colocation.direction_c_live import (
    DATA_DIR,
    run_all,
    validate_c1_pcie_and_nonlinear,
    validate_c2_two_tier_pipeline,
    validate_c3a_qos_controller,
    validate_c3b_fault_profile,
)


def test_archived_hardware_datasets_present():
    for name in (
        "c1a_c2_hardware.json",
        "c1b_sglang_colocation.json",
        "c1c_multi_be.json",
        "c3a_qos_colocation.json",
    ):
        path = DATA_DIR / name
        assert path.exists() and path.stat().st_size > 1000


def test_c1_pcie_single_ce_and_nonlinear_improvement():
    res = validate_c1_pcie_and_nonlinear()
    pcie = res["c1a_pcie_duplex_single_ce"]
    # Consumer RTX 5090 D single-CE PCIe serializes H2D+D2H: shared <3%, fatpipe >50% over-pred
    assert pcie["shared_bw_error_pct"] < 3.0
    assert pcie["fatpipe_bw_error_pct"] > 50.0

    # Partial-duty colocation (C1b) & multi-context collapse (C1c): NONLINEAR beats linear SHARED
    assert (
        res["c1b_single_be_sweep"]["nonlinear_mape_pct"]
        < res["c1b_single_be_sweep"]["linear_shared_mape_pct"]
    )
    assert res["c1c_multi_context_collapse"]["shared_mape_k2_to_k4_pct"] > 60.0
    assert res["c1c_multi_context_collapse"]["nonlinear_mape_k2_to_k4_pct"] < 1.0


def test_c2_two_tier_pipeline_proxy_matches_hier_collective():
    res = validate_c2_two_tier_pipeline()
    assert res["hardware_scope"] == "single_gpu_two_tier_hbm_pcie_proxy"
    # Zero-fit prediction from solo HBM+PCIe calibration stays within 5% MAPE across chunks=1,2,4,8
    assert res["mape_pct"] < 5.0
    by_chunks = {r["chunks"]: r for r in res["rows"]}
    assert by_chunks[4]["measured_ms"] < by_chunks[1]["measured_ms"]
    assert by_chunks[4]["predicted_ms"] < by_chunks[1]["predicted_ms"]


def test_c3a_qos_controller_exact_replay_and_lag_overshoot():
    res = validate_c3a_qos_controller()
    # Unanimous 3/3 blocks show lag-induced p95 and severe-breach overshoot on real SGLang
    assert res["lag_overshoot_blocks"]["p95_worse_in_lagged"] == "3/3"
    assert res["lag_overshoot_blocks"]["severe_gt13ms_worse_in_lagged"] == "3/3"
    # Fast QoS cuts severe >13ms breaches dramatically vs uncontrolled while preserving >60% BE work
    arms = res["hardware_arm_summary"]
    assert arms["coloc_qos_fast"]["ls_severe_gt13ms_pct"] < 30.0
    assert arms["coloc_uncontrolled"]["ls_severe_gt13ms_pct"] > 95.0
    assert (
        arms["coloc_qos_fast"]["be_total_units_median"]
        > 0.60 * arms["coloc_uncontrolled"]["be_total_units_median"]
    )
    # Schema v1 qos_controller@1 DES replay matches hardware capacity trajectory closely:
    # 100.0% exact tick-by-tick match on all 3 fast-lag episodes and 4/6 overall; mean BE capacity
    # within 3 pp on all 6 episodes (minor 1-tick shift on lag=1500ms = 6*interval OS boundary).
    assert res["des_replay_exact_match_pct_median"] == 100.0
    for ep in res["episodes"]:
        if ep["arm"] == "coloc_qos_fast":
            assert ep["tick_capacity_exact_match_pct"] == 100.0
        assert abs(ep["hw_mean_cap_pct"] - ep["des_mean_cap_pct"]) < 3.0


def test_c3b_fault_profile_sub_percent_accuracy():
    res = validate_c3b_fault_profile()
    assert res["healthy_error_pct"] < 1.0
    assert res["faulted_error_pct"] < 1.0
    assert abs(res["penalty_measured_ms"] - res["penalty_predicted_ms"]) < 1.0


def test_run_all_smoke():
    out = run_all()
    assert set(out.keys()) == {
        "c1_pcie_and_nonlinear",
        "c2_two_tier_pipeline_proxy",
        "c3a_qos_controller_live_sglang",
        "c3b_fault_profile_pcie",
    }
