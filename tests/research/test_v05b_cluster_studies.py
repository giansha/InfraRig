"""Offline-reproducible tests for v0.5b Tier-A public benchmark cross-checks & Tier-B DSE."""

from __future__ import annotations

import json
import time

from experiments.cluster import (
    v05b_blind_agent_cluster_trial as tier_b,
    v05b_deepseek_ep_crosscheck as tier_a1,
    v05b_llumnix_migration_study as tier_a2,
    v05b_pd_disagg_dse_study as tier_a3,
)


def _assert_strict_json(payload: dict) -> None:
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    assert isinstance(decoded, dict)


def test_v05b_tier_a1_deepseek_ep_crosscheck():
    t0 = time.monotonic()
    res = tier_a1.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "published_benchmark_crosscheck"
    assert res["eplb_12_readme"]["matches_upstream_example"] is True
    assert res["eplb_ep32_hierarchical"]["balanced_straggler_factor"] < res["eplb_ep32_hierarchical"]["raw_straggler_factor"]
    assert res["eplb_ep144_global"]["balanced_straggler_factor"] < res["eplb_ep144_global"]["raw_straggler_factor"]
    assert res["sm_contention_vs_pure_rdma"]["pure_rdma_hiding_advantage"] > 0
    assert res["tbo_dbo_overlap_dag"]["eplb_speedup_serial"] > 1.0
    assert res["tbo_dbo_overlap_dag"]["tbo_overlap_speedup_over_serial"] > 1.0
    assert res["protocol_and_skew_decode"]["rank_skew_ep144_ns"] > res["protocol_and_skew_decode"]["rank_skew_ep32_ns"]
    assert res["h800_throughput_regime"]["regime_aligned"] is True
    tt = res["h800_trace_three_tier"]
    assert tt["monotonic_stage_mape_improved"] is True
    p_t1 = tt["prefill_ep32"]["tier1_naive_zero_fit"]
    p_t2 = tt["prefill_ep32"]["tier2_structural_zero_fit"]
    p_t3 = tt["prefill_ep32"]["tier3_single_gpu_calibrated_extrapolation"]
    assert p_t1["stage_mape_pct"] > p_t2["stage_mape_pct"] > p_t3["stage_mape_pct"]
    assert p_t3["wall_ape_pct"] < 3.0
    assert p_t3["stage_mape_pct"] < 3.0
    d_t1 = tt["decode_ep128"]["tier1_naive_zero_fit"]
    d_t2 = tt["decode_ep128"]["tier2_structural_zero_fit"]
    d_t3 = tt["decode_ep128"]["tier3_single_gpu_calibrated_extrapolation"]
    assert d_t1["stage_mape_pct"] > d_t2["stage_mape_pct"] > d_t3["stage_mape_pct"]
    assert d_t3["wall_ape_pct"] < 3.0
    assert d_t3["stage_mape_pct"] < 5.0
    assert elapsed < 10.0


def test_v05b_tier_a2_llumnix_migration_study():
    t0 = time.monotonic()
    res = tier_a2.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "published_benchmark_crosscheck"
    scaling = res["scaling_summary"]
    assert scaling["precopy_128k_no_aux_downtime_ns"] == scaling["precopy_4k_no_aux_downtime_ns"]
    assert scaling["stop_copy_128k_over_4k_ratio"] > 20.0
    assert scaling["ssm_30mib_stage2_delta_ns"] == scaling["ssm_30mib_expected_delta_ns"]
    gov = res["governance_comparison"]
    assert gov["modes"]["tier2_qos_escalation_migration"]["committed_migrations"] >= 1
    assert gov["outage_rollback"]["zero_leak_verified"] is True
    assert gov["outage_rollback"]["abort_reason"] == "timeout"
    assert elapsed < 10.0


def test_v05b_tier_a3_pd_disagg_dse_study():
    t0 = time.monotonic()
    res = tier_a3.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "published_benchmark_crosscheck"
    anchor = res["static_matches_published_anchor"]
    assert anchor["ratio_label"] == "1P2D"
    assert anchor["total_gpus"] == 24
    assert anchor["bottleneck"] == "D"
    assert abs(anchor["output_tps_per_gpu_conservative"] - 136.5) < 0.2
    assert len(res["des_sweep"]) == 24
    assert len(res["shortlist"]["shortlist_ids"]) >= 1
    assert elapsed < 10.0


def test_v05b_tier_b_blind_agent_cluster_trial():
    t0 = time.monotonic()
    res = tier_b.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "single_node_calibrated_cluster_extrapolation"
    assert set(res["candidates"]["nominal"]) == {
        "C1_1P3D_nocache",
        "C2_1P3D_dcache",
        "C3_2P2D_nocache",
        "C4_2P2D_dcache",
    }
    assert res["live_migration_checks"]["outage_0_abort20ms"]["outcome"] == "fallback"
    assert res["live_migration_checks"]["outage_0_abort20ms"]["zero_leak"] is True
    assert res["voi_probes"]["ranked_probes"]

    perfect = tier_b.score_blind_submission(
        {
            "recommended_candidate": res["reference_winner"],
            "evidence_tier": "single_node_calibrated_cluster_extrapolation",
            "outage_zero_leak": True,
            "compared_static_baseline": True,
            "used_blocks": ["pd_router@1", "live_kv_migrator@1", "fault_profile@1"],
        }
    )
    _assert_strict_json(perfect)
    assert perfect["exact_winner_match"] is True
    assert perfect["selection_regret"] == 0.0
    assert perfect["total_score"] == 100.0
    assert elapsed < 10.0
