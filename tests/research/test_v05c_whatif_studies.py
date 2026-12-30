"""Offline-reproducible end-to-end tests for v0.5c What-If sandbox studies S1-S4."""

from __future__ import annotations

import json
import time

from experiments.whatif import (
    v05c_5090d_counterfactual_backtest as s3,
    v05c_blind_agent_whatif_trial as s4,
    v05c_h800_decode_whatif as s2,
    v05c_h800_prefill_whatif as s1,
)


def _assert_strict_json(payload: dict) -> None:
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    assert isinstance(json.loads(encoded), dict)


def test_v05c_s1_h800_prefill_whatif():
    t0 = time.monotonic()
    res = s1.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "single_node_calibrated_cluster_extrapolation"
    assert res["baseline_headroom_top3"][0]["stage"] == "moe_gemm_combined"
    assert "ep_combine" in res["overlap_traps"]
    assert res["summary"]["best_improvement_pct"] >= 35.0
    assert any(s["synergy_pp"] > 5.0 for s in res["summary"]["compound_synergies"])
    assert elapsed < 10.0


def test_v05c_s2_h800_decode_whatif():
    t0 = time.monotonic()
    res = s2.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "single_node_calibrated_cluster_extrapolation"
    assert res["kv4k_hbm_only_speedup"] < 1.55
    assert res["summary_4k"]["best_improvement_pct"] >= 40.0
    assert res["strategy_reversal_verified"] is True
    assert res["kv32k_fp8_kv_only_imp_pct"] > res["kv32k_4k_sw_combo_imp_pct"]
    assert res["kv64k_attn_wall_share"] > 0.80
    assert elapsed < 10.0


def test_v05c_s3_rtx5090d_counterfactual_backtest():
    t0 = time.monotonic()
    res = s3.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["evidence_tier"] == "calibrated_live_holdout_backtest"
    assert res["zero_refit_verified"] is True
    assert res["decidable_makespan_pairs_correct"] == 13
    assert res["decidable_makespan_pairs_total"] == 13
    assert res["winners"]["makespan_ms"]["regret_pct"] == 0.0
    assert res["winners"]["goodput_rps"]["regret_pct"] == 0.0
    assert res["winners"]["mean_tpot_ms"]["regret_pct"] == 0.0
    assert elapsed < 10.0


def test_v05c_s4_blind_agent_whatif_scorer():
    t0 = time.monotonic()
    res = s4.run_study(verify_simpy=True)
    elapsed = time.monotonic() - t0
    _assert_strict_json(res)
    assert res["reference_score"]["total_score"] == 100.0
    assert res["reference_score"]["checks"]["all_levers_physically_legal"] is True
    assert elapsed < 10.0


def test_v05c_s4_scorer_rejects_vacuous_flip_and_trivial_hbm():
    """TDD regression for Important #6: require real non-kv8 comparison at 32K and substantial HBM upgrade."""
    import copy

    p_led = s1.run_study()["ledger"]
    d_res = s2.run_study()
    d4_led = copy.deepcopy(d_res["ledger_4k"])
    d32_led = copy.deepcopy(d_res["ledger_32k"])

    # Drop all non-kv8 trials from 32K ledger -> must NOT pass regime flip vacuously!
    d32_vacuous = copy.deepcopy(d32_led)
    d32_vacuous["trials"] = {
        tid: rec
        for tid, rec in d32_vacuous["trials"].items()
        if tid == d32_vacuous["baseline_id"] or rec.get("cumulative_levers", {}).get("kv_bits") == 8
    }
    sc_vac = s4.score_blind_whatif_ledgers(p_led, d4_led, d32_vacuous, declared_probes=["p"])
    assert sc_vac["checks"]["decode_32k_regime_flip_verified"] is False

    # Replace 8000 GB/s HBM trial with trivial 3351 GB/s -> must NOT get HBM floor credit!
    d4_triv = copy.deepcopy(d4_led)
    for tid, rec in d4_triv["trials"].items():
        if rec.get("cumulative_levers") == {"hbm_bw_gb_s": 8000}:
            rec["cumulative_levers"] = {"hbm_bw_gb_s": 3351}
    sc_triv = s4.score_blind_whatif_ledgers(p_led, d4_triv, d32_led, declared_probes=["p"])
    assert sc_triv["checks"]["decode_4k_hbm_floor_tested"] is False
