"""Scenario S1: DeepSeek-V3 H800 EP32 Prefill What-If Sandbox Study.

Demonstrates iterative counterfactual discovery over the calibrated EP32 Prefill baseline
(Compute stream || Comm stream, ~91% overlapped):
- Baseline headroom identifies ``moe_gemm_combined`` (#1, cliff-capped at ~317 ms) and flags
  ``ep_combine`` as a ``hidden_subordinate`` overlap trap.
- Single-lever IB 800G and single-lever FP4 both hit overlap absorption traps.
- Paired multi-lever combinations unlock super-additive synergy (``synergy_pp > 5 pp``,
  ``>= +35%`` throughput/GPU) while surfacing FP4 ``kernel_regime_break`` uncertainty bands.
"""

from __future__ import annotations

import json
from typing import Any

from examples.whatif_h800_sandbox_starter import make_h800_prefill_sandbox

EVIDENCE_TIER = "single_node_calibrated_cluster_extrapolation"


def run_study(*, verify_simpy: bool = False) -> dict[str, Any]:
    """Run S1 EP32 Prefill iterative What-If exploration and return JSON-safe summary."""
    sb = make_h800_prefill_sandbox(verify_simpy=verify_simpy)
    base = sb.run_baseline(label="H800 EP32 Calibrated FP8 Baseline")
    hr = sb.diagnose_headroom("baseline")
    assert hr["top_bottleneck_stage"] == "moe_gemm_combined"
    assert "ep_combine" in hr["overlap_traps"]

    # Round 1: Single-lever explorations (exposing hidden-stream and overlap-cliff traps)
    sb.try_changes(
        "t1_ib800_only",
        changes={"ib_bw_gb_s": 76},
        hypothesis="Upgrade IB 400G -> 800G alone (test hidden subordinate comm stream)",
    )
    sb.try_with_uncertainty(
        "t2_fp4_only",
        changes={"precision": "fp4", "fp4_mfu_bps": 4400},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mfu_bps": 3800}),
            ("fp4_nominal", {"fp4_mfu_bps": 4400}),
            ("fp4_optimistic", {"fp4_mfu_bps": 5000}),
        ],
        hypothesis="Switch GEMM/MoE FP8 -> FP4 alone (check Compute->Comm overlap cliff)",
    )
    sb.try_changes(
        "t3_notify60_only",
        changes={"notify_reduction_pct": 60},
        hypothesis="Pipeline EP notify/layout sync by 60% alone",
    )
    sb.try_changes(
        "t4_elem_fuse45_only",
        changes={"elem_fusion_pct": 45},
        hypothesis="Fuse FP8 cast + EP glue kernels by 45% alone",
    )

    # Round 2: Balanced dual-stream combinations unlocking super-additive synergy
    sb.try_with_uncertainty(
        "t5_fp4_ib800",
        parent="t2_fp4_only",
        changes={"ib_bw_gb_s": 76},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mfu_bps": 3800}),
            ("fp4_nominal", {"fp4_mfu_bps": 4400}),
            ("fp4_optimistic", {"fp4_mfu_bps": 5000}),
        ],
        hypothesis="Pair FP4 compute reduction with IB 800G to lift the exposed comm wall",
    )
    sb.try_with_uncertainty(
        "t6_fp4_ib800_notify60",
        parent="t5_fp4_ib800",
        changes={"notify_reduction_pct": 60},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mfu_bps": 3800}),
            ("fp4_nominal", {"fp4_mfu_bps": 4400}),
            ("fp4_optimistic", {"fp4_mfu_bps": 5000}),
        ],
        hypothesis="Add 60% EP notify sync pipelining atop FP4 + IB 800G",
    )
    sb.try_with_uncertainty(
        "t7_full_compound",
        parent="t6_fp4_ib800_notify60",
        changes={"elem_fusion_pct": 45, "exposed_layers": 2},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mfu_bps": 3800}),
            ("fp4_nominal", {"fp4_mfu_bps": 4400}),
            ("fp4_optimistic", {"fp4_mfu_bps": 5000}),
        ],
        hypothesis="Add 45% EP glue fusion + deeper 2-layer boundary pipelining",
    )

    ledger = sb.ledger_dict()
    summary = ledger["summary"]
    trap_ids = {t["trial_id"] for t in summary["single_lever_traps"]}
    assert "t1_ib800_only" in trap_ids
    assert "t2_fp4_only" in trap_ids
    assert "t5_fp4_ib800" not in trap_ids
    assert "t7_full_compound" not in trap_ids

    syns = summary["compound_synergies"]
    assert any(s["combo_trial_id"] == "t5_fp4_ib800" and s["synergy_pp"] > 5.0 for s in syns)
    assert any(s["combo_trial_id"] == "t6_fp4_ib800_notify60" and s["synergy_pp"] > 5.0 for s in syns)
    assert summary["best_improvement_pct"] >= 35.0
    assert ledger["trials"]["t7_full_compound"]["drift_audit"]["overall_regime"] == "kernel_regime_break"
    assert ledger["trials"]["t7_full_compound"]["uncertainty_band"] is not None

    out = {
        "study_id": "v05c_s1_h800_ep32_prefill_whatif",
        "evidence_tier": EVIDENCE_TIER,
        "baseline_metrics": base["metrics"],
        "baseline_headroom_top3": hr["ranked_levers"][:3],
        "slack_to_flip_ns": hr["slack_to_flip_ns"],
        "overlap_traps": hr["overlap_traps"],
        "summary": summary,
        "ledger": ledger,
    }
    json.dumps(out, sort_keys=True, allow_nan=False)
    return out


if __name__ == "__main__":
    res = run_study(verify_simpy=True)
    print(json.dumps({k: v for k, v in res.items() if k != "ledger"}, indent=2, sort_keys=True, allow_nan=False))
