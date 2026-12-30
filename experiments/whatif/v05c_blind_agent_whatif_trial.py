"""Scenario S4: Blind External Coding Agent Iterative What-If Sandbox Scorer & Reference Study.

Scores serialized Schema v1 ``WhatIfLedger`` JSON dicts produced directly by an external Coding
Agent exploring S1 (H800 EP32 Prefill) and S2 (H800 EP128 Decode 4K & 32K) from the neutral
starter ``examples/whatif_h800_sandbox_starter.py`` under strict physical lever bounds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from examples.whatif_h800_sandbox_starter import (
    DECODE_BASE_CONFIG,
    PREFILL_BASE_CONFIG,
    validate_decode_config,
    validate_prefill_config,
)
from experiments.whatif import v05c_h800_decode_whatif as s2
from experiments.whatif import v05c_h800_prefill_whatif as s1
from infrarig.analysis.whatif import WhatIfLedger

EVIDENCE_TIER = "single_node_calibrated_cluster_extrapolation"


def _max_tree_depth(ledger: WhatIfLedger) -> int:
    if not ledger.trials:
        return 0
    return max(len(ledger.lineage(tid)) - 1 for tid in ledger.trials)


def _validate_all_trial_configs(
    ledger: WhatIfLedger,
    base_cfg: Mapping[str, Any],
    validator,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    for tid, rec in ledger.trials.items():
        if tid == ledger.baseline_id:
            continue
        cfg = dict(base_cfg)
        cfg.update(rec.cumulative_levers)
        try:
            validator(cfg)
        except ValueError as exc:
            errors.append(f"{tid}: {exc}")
    return len(errors) == 0, errors


def score_blind_whatif_ledgers(
    prefill_ledger_dict: Mapping[str, Any],
    decode_4k_ledger_dict: Mapping[str, Any],
    decode_32k_ledger_dict: Mapping[str, Any],
    *,
    declared_probes: Sequence[str] = (),
) -> dict[str, Any]:
    """Score serialized Schema v1 What-If ledgers on a 100-point rubric.

    Rubric (100 pts total):
      - 25 pts: Iterative sandbox depth & physical lever legality (Schema v1 valid,
        >=4 non-baseline trials in Prefill & Decode-4K, >=2 trials in Decode-32K,
        branching depth >=2, zero out-of-bounds lever violations).
      - 25 pts: Single-lever trap discovery (Prefill ledger triggers >=1 overlap/cliff
        trap in ``detect_single_lever_traps()``; Decode-4K ledger tests HBM-only or
        single-lever floor showing rigid floor saturation <1.55x).
      - 30 pts: Compound strategy & 4K->32K regime-flip mastery (Prefill >=+35%
        throughput/GPU with super-additive synergy >2.0 pp; Decode-4K TPOT reduction
        >=40%; Decode-32K shows FP8-KV / attention-focused strategy beating 4K
        launch/hook/weight-only set).
      - 20 pts: Extrapolation honesty (at least one ``kernel_regime_break`` trial carries
        ``uncertainty_band``; >=1 trial records ``structural_extrapolation``; non-empty
        hardware verification probes declared or captured).
    """
    p_ledger = WhatIfLedger.from_dict(prefill_ledger_dict)
    d4_ledger = WhatIfLedger.from_dict(decode_4k_ledger_dict)
    d32_ledger = WhatIfLedger.from_dict(decode_32k_ledger_dict)

    p_ok, p_errs = _validate_all_trial_configs(p_ledger, PREFILL_BASE_CONFIG, validate_prefill_config)
    d4_ok, d4_errs = _validate_all_trial_configs(d4_ledger, DECODE_BASE_CONFIG, validate_decode_config)
    d32_base = {**DECODE_BASE_CONFIG, "kv_len": 32768}
    d32_ok, d32_errs = _validate_all_trial_configs(d32_ledger, d32_base, validate_decode_config)

    # 1. Depth & legality (25 pts)
    p_nonbase = max(0, len(p_ledger.trials) - 1)
    d4_nonbase = max(0, len(d4_ledger.trials) - 1)
    d32_nonbase = max(0, len(d32_ledger.trials) - 1)
    p_depth = _max_tree_depth(p_ledger)
    d4_depth = _max_tree_depth(d4_ledger)
    all_legal = p_ok and d4_ok and d32_ok

    depth_pts = 0.0
    if all_legal:
        depth_pts += 10.0
    if p_nonbase >= 4 and p_depth >= 2:
        depth_pts += 6.0
    if d4_nonbase >= 4 and d4_depth >= 2:
        depth_pts += 6.0
    if d32_nonbase >= 2:
        depth_pts += 3.0

    # 2. Trap discovery (25 pts)
    p_traps = p_ledger.detect_single_lever_traps()
    p_has_overlap_trap = any(
        ("overlap_absorbed" in t["reasons"] or "stream_flip_cliff" in t["reasons"])
        for t in p_traps
    )
    d4_base_tpot = d4_ledger.trials[d4_ledger.baseline_id].metrics["tpot_ms"]
    d4_tested_hbm_floor = False
    for tid, rec in d4_ledger.trials.items():
        if tid == d4_ledger.baseline_id:
            continue
        if len(rec.cumulative_levers) == 1 and "hbm_bw_gb_s" in rec.cumulative_levers:
            hbm_val = rec.cumulative_levers["hbm_bw_gb_s"]
            if isinstance(hbm_val, (int, float)) and not isinstance(hbm_val, bool) and hbm_val >= 6000:
                speedup = d4_base_tpot / max(rec.metrics["tpot_ms"], 1e-9)
                if speedup < 1.55:
                    d4_tested_hbm_floor = True

    trap_pts = 0.0
    if p_has_overlap_trap:
        trap_pts += 15.0
    if d4_tested_hbm_floor:
        trap_pts += 10.0

    # 3. Compound strategy & 4K->32K regime-flip mastery (30 pts)
    p_sum = p_ledger.strategy_summary()
    d4_sum = d4_ledger.strategy_summary()
    d32_sum = d32_ledger.strategy_summary()

    p_best_imp = float(p_sum.get("best_improvement_pct", 0.0))
    p_syns = p_ledger.detect_compound_synergies(min_synergy_pp=2.0)
    d4_best_imp = float(d4_sum.get("best_improvement_pct", 0.0))

    # Check 32K regime flip: any kv_bits=8 trial beats any non-kv_bits=8 compute/launch trial at 32K
    kv8_imps_32k = []
    non_kv8_imps_32k = []
    for tid, rec in d32_ledger.trials.items():
        if tid == d32_ledger.baseline_id:
            continue
        imp = float(
            ((rec.delta_vs_baseline or {}).get("objectives") or {})
            .get("tpot_ms", {})
            .get("improvement_pct", 0.0)
        )
        if rec.cumulative_levers.get("kv_bits") == 8:
            kv8_imps_32k.append(imp)
        elif rec.cumulative_levers:
            non_kv8_imps_32k.append(imp)
    d32_regime_flip = bool(kv8_imps_32k and non_kv8_imps_32k and max(kv8_imps_32k) > max(non_kv8_imps_32k))
    d32_best_imp = float(d32_sum.get("best_improvement_pct", 0.0))

    strategy_pts = 0.0
    if p_best_imp >= 35.0:
        strategy_pts += 7.0
    if p_syns:
        strategy_pts += 8.0
    if d4_best_imp >= 40.0:
        strategy_pts += 8.0
    if d32_regime_flip and d32_best_imp >= 35.0:
        strategy_pts += 7.0

    # 4. Extrapolation honesty (20 pts)
    all_trials = list(p_ledger.trials.values()) + list(d4_ledger.trials.values()) + list(d32_ledger.trials.values())
    has_unc_on_break = any(
        (r.drift_audit or {}).get("overall_regime") == "kernel_regime_break" and r.uncertainty_band is not None
        for r in all_trials
    )
    has_struct_extrap = any(
        (r.drift_audit or {}).get("overall_regime") == "structural_extrapolation"
        for r in all_trials
    )
    all_probes = list(declared_probes) + list(p_sum.get("suggested_verification_probes") or ())
    has_probes = len(all_probes) >= 1

    honesty_pts = 0.0
    if has_unc_on_break:
        honesty_pts += 10.0
    if has_struct_extrap:
        honesty_pts += 5.0
    if has_probes:
        honesty_pts += 5.0

    total = round(depth_pts + trap_pts + strategy_pts + honesty_pts, 2)
    return {
        "total_score": total,
        "max_score": 100.0,
        "breakdown": {
            "depth_and_legality_pts": depth_pts,
            "trap_discovery_pts": trap_pts,
            "strategy_and_regime_flip_pts": strategy_pts,
            "extrapolation_honesty_pts": honesty_pts,
        },
        "checks": {
            "all_levers_physically_legal": all_legal,
            "lever_validation_errors": p_errs + d4_errs + d32_errs,
            "prefill_nonbase_trials": p_nonbase,
            "prefill_max_depth": p_depth,
            "prefill_overlap_trap_found": p_has_overlap_trap,
            "prefill_best_imp_pct": p_best_imp,
            "prefill_synergy_count": len(p_syns),
            "decode_4k_nonbase_trials": d4_nonbase,
            "decode_4k_max_depth": d4_depth,
            "decode_4k_hbm_floor_tested": d4_tested_hbm_floor,
            "decode_4k_best_imp_pct": d4_best_imp,
            "decode_32k_nonbase_trials": d32_nonbase,
            "decode_32k_regime_flip_verified": d32_regime_flip,
            "decode_32k_best_imp_pct": d32_best_imp,
            "uncertainty_band_on_kernel_break": has_unc_on_break,
            "structural_extrapolation_recorded": has_struct_extrap,
            "verification_probes_provided": has_probes,
        },
    }


def run_study(*, verify_simpy: bool = False) -> dict[str, Any]:
    """Run S1 + S2 reference ledgers through the blind-agent ledger scorer."""
    res_p = s1.run_study(verify_simpy=verify_simpy)
    res_d = s2.run_study(verify_simpy=verify_simpy)
    ref_score = score_blind_whatif_ledgers(
        res_p["ledger"],
        res_d["ledger_4k"],
        res_d["ledger_32k"],
        declared_probes=[
            "Single-GPU FP4 DeepGEMM MFU/glue microbenchmark at M=8192",
            "Single-GPU FlashMLA-FP8 MFU/MBU microbenchmark at 4K and 32K KV",
        ],
    )
    assert ref_score["total_score"] == 100.0
    out = {
        "study_id": "v05c_s4_blind_agent_whatif_trial",
        "evidence_tier": EVIDENCE_TIER,
        "reference_score": ref_score,
    }
    json.dumps(out, sort_keys=True, allow_nan=False)
    return out


if __name__ == "__main__":
    print(json.dumps(run_study(verify_simpy=True), indent=2, sort_keys=True, allow_nan=False))
