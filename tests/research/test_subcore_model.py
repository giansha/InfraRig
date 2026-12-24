"""Tests for Direction B: GPGPU-Sim sub-core CTA barrier hiding & static SASS scoreboard model."""

from __future__ import annotations

import pytest

from experiments.grouped import subcore_model as sm
from experiments.grouped.forecast import LOADS, MAPPINGS


def _compute_body_sass() -> str:
    """4x LDS.128 (A) + 16x LDS (B) + 16x FFMA + BAR.SYNC = 24 LDS wavefronts, 16 FMAs."""
    lines = [f"/*{i:04x}*/ LDS.128 R{20 + 4 * i}, [R2 + {16 * i}] ;" for i in range(4)]
    lines += [f"/*{10 + i:04x}*/ LDS R{40 + i}, [R3 + {4 * i}] ;" for i in range(16)]
    lines += [f"/*{30 + i:04x}*/ FFMA R60, R{20 + i}, R{40 + i}, R60 ;" for i in range(16)]
    lines.append("/*0090*/ BAR.SYNC 0x0 ;")
    return "\n".join(lines)


def test_parse_sass_loop_distinguishes_original_staged_prefetch_and_vector():
    compute = _compute_body_sass()

    # Original (M=4): 5 serialized LDG -> STS pairs before BAR.SYNC.
    orig_sass = "\n".join(
        [
            "/*0000*/ LDG.E R4, [R0.64] ;",
            "/*0004*/ STS [R2], R4 ;",
            "/*0008*/ LDG.E R5, [R0.64 + 0x40] ;",
            "/*000c*/ STS [R3], R5 ;",
            "/*0010*/ LDG.E R6, [R0.64 + 0x80] ;",
            "/*0014*/ STS [R3 + 0x10], R6 ;",
            "/*0018*/ LDG.E R7, [R0.64 + 0xc0] ;",
            "/*001c*/ STS [R3 + 0x20], R7 ;",
            "/*0020*/ LDG.E R8, [R0.64 + 0x100] ;",
            "/*0024*/ STS [R3 + 0x30], R8 ;",
            "/*0028*/ BAR.SYNC 0x0 ;",
            compute,
        ]
    )
    p_orig = sm.parse_sass_loop(orig_sass, warps_per_cta=2)
    assert p_orig.ldg_ops_per_warp == 5
    assert p_orig.ldg_batches == 5
    assert p_orig.lds_wf_per_warp == 24
    assert p_orig.ffma_ops_per_warp == 16
    assert p_orig.bar_ops == 2
    assert p_orig.overlap_tiles == 0

    # Staged (M=4): 5 independent LDGs into disjoint registers before first STS.
    staged_sass = "\n".join(
        [
            "/*0000*/ LDG.E R4, [R0.64] ;",
            "/*0004*/ LDG.E R5, [R0.64 + 0x40] ;",
            "/*0008*/ LDG.E R6, [R0.64 + 0x80] ;",
            "/*000c*/ LDG.E R7, [R0.64 + 0xc0] ;",
            "/*0010*/ LDG.E R8, [R0.64 + 0x100] ;",
            "/*0014*/ STS [R2], R4 ;",
            "/*0018*/ STS [R3], R5 ;",
            "/*001c*/ STS [R3 + 0x10], R6 ;",
            "/*0020*/ STS [R3 + 0x20], R7 ;",
            "/*0024*/ STS [R3 + 0x30], R8 ;",
            "/*0028*/ BAR.SYNC 0x0 ;",
            compute,
        ]
    )
    p_staged = sm.parse_sass_loop(staged_sass, warps_per_cta=2)
    assert p_staged.ldg_ops_per_warp == 5
    assert p_staged.ldg_batches == 1
    assert p_staged.lds_wf_per_warp == 24
    assert p_staged.overlap_tiles == 0

    # Prefetch (M=4): next-tile LDGs issue before the 16 FMAs and remain in flight until BAR.
    prefetch_sass = "\n".join(
        [
            "/*0000*/ STS [R2], R14 ;",
            "/*0004*/ BAR.SYNC 0x0 ;",
            "/*0008*/ LDG.E R4, [R0.64] ;",
            "/*000c*/ LDG.E R5, [R0.64 + 0x40] ;",
            "/*0010*/ LDG.E R6, [R0.64 + 0x80] ;",
            "/*0014*/ LDG.E R7, [R0.64 + 0xc0] ;",
            "/*0018*/ LDG.E R8, [R0.64 + 0x100] ;",
            compute,
        ]
    )
    p_pref = sm.parse_sass_loop(prefetch_sass, warps_per_cta=2)
    assert p_pref.ldg_ops_per_warp == 5
    assert p_pref.ldg_batches == 1
    assert p_pref.overlap_tiles == 15

    # Vector (v3_vector.cu): LDG.E.128 R4 (writes R4..R7) -> 4 STS, then LDG.E.128 R8 -> 4 STS.
    vec_sass = "\n".join(
        [
            "/*0000*/ LDG.E.128 R4, [R0.64] ;",
            "/*0004*/ STS [R2], R4 ;",
            "/*0008*/ STS [R2 + 0x4], R5 ;",
            "/*000c*/ STS [R2 + 0x8], R6 ;",
            "/*0010*/ STS [R2 + 0xc], R7 ;",
            "/*0014*/ LDG.E.128 R8, [R1.64] ;",
            "/*0018*/ STS [R3], R8 ;",
            "/*001c*/ STS [R3 + 0x4], R9 ;",
            "/*0020*/ STS [R3 + 0x8], R10 ;",
            "/*0024*/ STS [R3 + 0xc], R11 ;",
            "/*0028*/ BAR.SYNC 0x0 ;",
            compute,
        ]
    )
    p_vec = sm.parse_sass_loop(vec_sass, warps_per_cta=2)
    assert p_vec.ldg_ops_per_warp == 2
    assert p_vec.ldg_batches == 2
    assert p_vec.lds_wf_per_warp == 24
    assert p_vec.overlap_tiles == 0


def test_subcore_captures_5090d_m4_over_m16_flip_and_v3_vector_gain():
    even = LOADS["even"]
    # 5090 D original: M=16 < M=8 < M=4.
    o4, o8, o16 = (sm.subcore_estimate(even, m, "original", "5090d") for m in MAPPINGS)
    assert o16 < o8 < o4

    # 5090 D prefetch: M=4 flips ahead of M=16 due to multi-CTA sub-core barrier hiding.
    p4, p8, p16 = (sm.subcore_estimate(even, m, "prefetch", "5090d") for m in MAPPINGS)
    assert p4 < p16 and p8 < p16

    # 4070 original: M=16 < M=8 < M=4 (all M have >= 5 independent CTAs/SM).
    a4, a8, a16 = (sm.subcore_estimate(even, m, "original", "4070") for m in MAPPINGS)
    assert a16 < a8 < a4

    # V3 4070: vector strictly beats scalar for all M and both loads.
    for rows in LOADS.values():
        for m in MAPPINGS:
            assert sm.subcore_estimate(rows, m, "vector", "4070") < sm.subcore_estimate(
                rows, m, "original", "4070"
            )


def test_study_regression_metrics_strictly_improve_on_pipeline_and_v3_physical():
    out = sm.study()
    t6 = out["t6"]
    v3 = out["v3"]

    assert t6["overall_36pt_mape_pct"]["subcore"] < 22.0
    assert t6["overall_36pt_mape_pct"]["subcore"] < t6["overall_36pt_mape_pct"]["pipeline"] - 15.0
    assert t6["per_device_mape_pct"]["5090d"]["subcore"] < 12.0
    assert t6["per_device_mape_pct"]["4070"]["subcore"] < 32.0

    dir_sub = t6["joint_direction"]["subcore"]
    dir_pipe = t6["joint_direction"]["pipeline"]
    assert dir_sub["incorrect"] <= 2
    assert dir_sub["decided_accuracy_pct"] > 95.0
    assert dir_sub["decided_accuracy_pct"] > dir_pipe["decided_accuracy_pct"]

    # Both 5090 D groups catch the real optimum within top-2 (including M=4 on even).
    assert t6["cases"]["5090d/even"]["joint_subcore_top2"]["best_loss_pct"] == pytest.approx(0.0)
    assert t6["cases"]["5090d/skew"]["joint_subcore_top2"]["best_loss_pct"] == pytest.approx(0.0)

    # V3: MAPE cut more than in half vs physical (65.43%), 6/6 vector-faster directions match.
    assert v3["vector_6pt_mape_pct"] < 30.0
    assert v3["vector_vs_scalar_direction_matches"] == "6/6"
