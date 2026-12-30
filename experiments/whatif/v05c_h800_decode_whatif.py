"""Scenario S2: DeepSeek-V3 H800 EP128 Decode (4K -> 32K/64K) What-If Sandbox Study.

Demonstrates multi-floor Amdahl saturation at 4K KV and strategy ranking reversal under
long-context extrapolation (32K / 64K KV):
- At 4K KV, HBM-only upgrade (3.35 -> 8.0 TB/s, 2.39x) stalls below 1.55x TPOT speedup due
  to the rigid ~31 ms Stream-7 IBGDA RDMA hook + micro-kernel/launch floor.
- Combining CUDA Graph + RDMA hook reduction + FP4 weights + HBM / MTP cuts 4K TPOT >= 40%.
- Extrapolating to 32K/64K KV shifts FlashMLA attention to >75% of wall time, reversing the
  winning lever priority from launch/hook/weight optimization to FP8 KV compression + HBM +
  batch-size trade-off.
"""

from __future__ import annotations

import json
from typing import Any

from examples.whatif_h800_sandbox_starter import make_h800_decode_sandbox

EVIDENCE_TIER = "single_node_calibrated_cluster_extrapolation"


def run_study(*, verify_simpy: bool = False) -> dict[str, Any]:
    """Run S2 EP128 Decode 4K and 32K/64K regime-flip What-If studies."""
    # --- Track A: 4K KV Regime ---
    sb_4k = make_h800_decode_sandbox(kv_len=4096, verify_simpy=verify_simpy)
    base_4k = sb_4k.run_baseline(label="H800 EP128 4K Calibrated Baseline")

    # Single levers at 4K
    t_hbm = sb_4k.try_changes(
        "t1_hbm8tb_only",
        changes={"hbm_bw_gb_s": 8000},
        hypothesis="Upgrade HBM3 3.35 -> 8.0 TB/s alone (expose ~31 ms rigid hook+launch floor)",
    )
    sb_4k.try_changes(
        "t2_graph_only",
        changes={"cuda_graph": True},
        hypothesis="Enable CUDA Graph capture (cut eager launch gap 80% + micro-kernel floor 35%)",
    )
    sb_4k.try_changes(
        "t3_hook55_only",
        changes={"rdma_hook_reduction_pct": 55},
        hypothesis="Fuse/batch Stream-7 IBGDA RDMA dispatch_ll/combine_ll hooks by 55%",
    )
    sb_4k.try_with_uncertainty(
        "t4_fp4_weights_only",
        changes={"weight_precision": "fp4", "fp4_mbu_bps": 3550},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mbu_bps": 2800}),
            ("fp4_nominal", {"fp4_mbu_bps": 3550}),
            ("fp4_optimistic", {"fp4_mbu_bps": 4200}),
        ],
        hypothesis="Quantize weights FP8 -> FP4 alone with MBU sensitivity band",
    )
    sb_4k.try_with_uncertainty(
        "t5_fp8_kv_only",
        changes={"kv_bits": 8, "fp8_kv_mfu_bps": 2830, "fp8_kv_mbu_bps": 3200},
        uncertain_overrides=[
            ("kv_pessimistic", {"fp8_kv_mfu_bps": 2400, "fp8_kv_mbu_bps": 2800}),
            ("kv_nominal", {"fp8_kv_mfu_bps": 2830, "fp8_kv_mbu_bps": 3200}),
            ("kv_optimistic", {"fp8_kv_mfu_bps": 3200, "fp8_kv_mbu_bps": 3600}),
        ],
        hypothesis="Enable FlashMLA-FP8 (FP8 latent KV + FP8 TensorCore attention) alone at 4K",
    )
    sb_4k.try_with_uncertainty(
        "t6_mtp1_only",
        changes={"mtp_draft_k": 1, "mtp_expected_accept": 1.55},
        uncertain_overrides=[
            ("accept_low", {"mtp_expected_accept": 1.25}),
            ("accept_nominal", {"mtp_expected_accept": 1.55}),
            ("accept_high", {"mtp_expected_accept": 1.80}),
        ],
        hypothesis="Enable 1-step MTP speculative decoding with acceptance uncertainty band",
    )

    # Compound 4K strategies: Software-only (no HBM swap) vs Full (HBM + Software + MTP)
    t_sw_4k = sb_4k.try_with_uncertainty(
        "t7_4k_sw_combo",
        parent="t2_graph_only",
        changes={"rdma_hook_reduction_pct": 55, "weight_precision": "fp4", "fp4_mbu_bps": 3550},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mbu_bps": 2800}),
            ("fp4_nominal", {"fp4_mbu_bps": 3550}),
            ("fp4_optimistic", {"fp4_mbu_bps": 4200}),
        ],
        hypothesis="4K software combo: CUDA Graph + 55% RDMA hook reduction + FP4 weights",
    )
    t_full_4k = sb_4k.try_with_uncertainty(
        "t8_4k_full_mtp",
        parent="t7_4k_sw_combo",
        changes={"kv_bits": 8, "fp8_kv_mbu_bps": 3200, "mtp_draft_k": 1, "mtp_expected_accept": 1.55},
        uncertain_overrides=[
            ("accept_low", {"mtp_expected_accept": 1.25}),
            ("accept_nominal", {"mtp_expected_accept": 1.55}),
            ("accept_high", {"mtp_expected_accept": 1.80}),
        ],
        hypothesis="4K full software stack adding FP8 KV + MTP-1 (no GPU swap)",
    )
    sb_4k.try_with_uncertainty(
        "t9_4k_hbm8tb_full",
        parent="t8_4k_full_mtp",
        changes={"hbm_bw_gb_s": 8000},
        uncertain_overrides=[
            ("accept_low", {"mtp_expected_accept": 1.25}),
            ("accept_nominal", {"mtp_expected_accept": 1.55}),
            ("accept_high", {"mtp_expected_accept": 1.80}),
        ],
        hypothesis="4K full stack + 8 TB/s HBM3e upgrade",
    )

    hbm_speedup_4k = base_4k["metrics"]["tpot_ms"] / t_hbm["metrics"]["tpot_ms"]
    assert hbm_speedup_4k < 1.55, f"Expected rigid floor to cap HBM-only speedup <1.55x, got {hbm_speedup_4k:.3f}x"
    assert sb_4k.ledger_dict()["summary"]["best_improvement_pct"] >= 40.0

    # --- Track B: 32K KV Long-Context Regime Flip ---
    sb_32k = make_h800_decode_sandbox(kv_len=32768, verify_simpy=verify_simpy)
    base_32k = sb_32k.run_baseline(label="H800 EP128 32K Extrapolated Baseline")
    attn_share_32k = base_32k["headroom"]["stages"]["mla_attn_core"]["wall_share"]
    assert attn_share_32k > 0.70

    # Compare the 4K-focused compute/launch/hook set vs KV-compression/HBM/batch set at 32K
    t_32k_sw4k = sb_32k.try_with_uncertainty(
        "t1_32k_4k_sw_combo",
        changes={"cuda_graph": True, "rdma_hook_reduction_pct": 55, "weight_precision": "fp4", "fp4_mbu_bps": 3550},
        uncertain_overrides=[
            ("fp4_pessimistic", {"fp4_mbu_bps": 2800}),
            ("fp4_nominal", {"fp4_mbu_bps": 3550}),
            ("fp4_optimistic", {"fp4_mbu_bps": 4200}),
        ],
        hypothesis="Apply 4K software combo (Graph+Hook+FP4 weights) at 32K KV",
    )
    t_32k_kv8 = sb_32k.try_with_uncertainty(
        "t2_32k_fp8_kv_only",
        changes={"kv_bits": 8, "fp8_kv_mfu_bps": 2830, "fp8_kv_mbu_bps": 3200},
        uncertain_overrides=[
            ("kv_pessimistic", {"fp8_kv_mfu_bps": 2400, "fp8_kv_mbu_bps": 2800}),
            ("kv_nominal", {"fp8_kv_mfu_bps": 2830, "fp8_kv_mbu_bps": 3200}),
            ("kv_optimistic", {"fp8_kv_mfu_bps": 3200, "fp8_kv_mbu_bps": 3600}),
        ],
        hypothesis="Enable FlashMLA-FP8 (FP8 KV + FP8 TensorCore attention) alone at 32K KV",
    )
    t_32k_kv_hbm_bs32 = sb_32k.try_with_uncertainty(
        "t3_32k_kv8_hbm8tb_bs32",
        parent="t2_32k_fp8_kv_only",
        changes={"hbm_bw_gb_s": 8000, "seqs_per_mb": 32},
        uncertain_overrides=[
            ("kv_pessimistic", {"fp8_kv_mfu_bps": 2400, "fp8_kv_mbu_bps": 2800}),
            ("kv_nominal", {"fp8_kv_mfu_bps": 2830, "fp8_kv_mbu_bps": 3200}),
            ("kv_optimistic", {"fp8_kv_mfu_bps": 3200, "fp8_kv_mbu_bps": 3600}),
        ],
        hypothesis="Long-context strategy: FlashMLA-FP8 + 8 TB/s HBM + halve batch 64->32 for low TPOT",
    )
    # Also run an explicit 4K->64K single-sandbox drift check
    t_4k_to_64k = sb_4k.try_changes(
        "t10_extrap_64k_kv",
        changes={"kv_len": 65536},
        hypothesis="Extrapolate 4K calibrated baseline to 64K KV (check drift guardrail & attn dominance)",
    )
    assert t_4k_to_64k["drift_audit"]["overall_regime"] == "structural_extrapolation"
    assert t_4k_to_64k["headroom"]["stages"]["mla_attn_core"]["wall_share"] > 0.80

    # Strategy ranking reversal: at 4K, sw_combo beats fp8_kv_only; at 32K, fp8_kv_only beats sw_combo!
    imp_sw_4k = t_sw_4k["delta_vs_baseline"]["objectives"]["tpot_ms"]["improvement_pct"]
    imp_kv_4k = sb_4k.ledger_dict()["trials"]["t5_fp8_kv_only"]["delta_vs_baseline"]["objectives"]["tpot_ms"]["improvement_pct"]
    imp_sw_32k = t_32k_sw4k["delta_vs_baseline"]["objectives"]["tpot_ms"]["improvement_pct"]
    imp_kv_32k = t_32k_kv8["delta_vs_baseline"]["objectives"]["tpot_ms"]["improvement_pct"]
    assert imp_sw_4k > imp_kv_4k
    assert imp_kv_32k > imp_sw_32k

    out = {
        "study_id": "v05c_s2_h800_ep128_decode_whatif",
        "evidence_tier": EVIDENCE_TIER,
        "kv4k_baseline_metrics": base_4k["metrics"],
        "kv4k_hbm_only_speedup": round(hbm_speedup_4k, 3),
        "kv4k_sw_combo_imp_pct": imp_sw_4k,
        "kv4k_fp8_kv_only_imp_pct": imp_kv_4k,
        "kv32k_baseline_metrics": base_32k["metrics"],
        "kv32k_attn_wall_share": round(attn_share_32k, 4),
        "kv32k_4k_sw_combo_imp_pct": imp_sw_32k,
        "kv32k_fp8_kv_only_imp_pct": imp_kv_32k,
        "kv32k_longctx_combo_tpot_ms": t_32k_kv_hbm_bs32["metrics"]["tpot_ms"],
        "kv64k_attn_wall_share": round(t_4k_to_64k["headroom"]["stages"]["mla_attn_core"]["wall_share"], 4),
        "strategy_reversal_verified": True,
        "summary_4k": sb_4k.ledger_dict()["summary"],
        "summary_32k": sb_32k.ledger_dict()["summary"],
        "ledger_4k": sb_4k.ledger_dict(),
        "ledger_32k": sb_32k.ledger_dict(),
    }
    json.dumps(out, sort_keys=True, allow_nan=False)
    return out


if __name__ == "__main__":
    res = run_study(verify_simpy=True)
    brief = {k: v for k, v in res.items() if not k.startswith("ledger_")}
    print(json.dumps(brief, indent=2, sort_keys=True, allow_nan=False))
