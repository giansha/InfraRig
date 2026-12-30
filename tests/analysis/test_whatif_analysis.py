"""Layer 1 unit tests for infrarig.analysis.whatif (headroom, delta, drift, ledger, exports)."""

from __future__ import annotations

import ast
import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.whatif import (
    CalibrationAnchorSpec,
    CalibrationEnvelope,
    WhatIfLedger,
    analyze_critical_path_headroom,
    audit_extrapolation_drift,
    compare_trial_delta,
    export_whatif_markdown,
    export_whatif_svg,
)
from infrarig.core.events import Span


def _span(aid: str, start: int | Fraction, end: int | Fraction, outcome: str = "COMPLETED") -> Span:
    return Span(aid, Fraction(start), Fraction(end), outcome)


def test_layer1_no_library_import():
    """infrarig.analysis.whatif must stay pure Layer 1 with zero library/component imports."""
    path = Path(__file__).resolve().parents[2] / "infrarig" / "analysis" / "whatif.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = ("infrarig.library", "infrarig.components")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden), node.module


def test_headroom_6part_hier_collective_alpha_and_suffix_normalization():
    """6-part hier_collective IDs, :alpha startup spans, and sub-phase suffixes normalize cleanly."""
    spans = [
        _span("hc_d:mb0:c0:p1:ib:alpha", 0, 20),
        _span("hc_d:mb0:c0:p1:ib:ep_dispatch", 20, 120),
        _span("ew:mb0:glue_fixed", 120, 170),
        _span("ew:mb0:glue", 170, 200),
        _span("crb:mb0:host_sched", 200, 215),
        _span("crb:mb0:host_h0", 215, 240),
        _span("crb:mb0:host_post", 240, 250),
        _span("btr:mb0:spill_alpha", 250, 260),
        _span("btr:mb0:spill", 260, 300),
    ]
    res = analyze_critical_path_headroom(
        spans,
        sim_end_ns=300,
        actor_stages={"hc_d": "ep_dispatch"},
    )
    assert res["stages"]["ep_dispatch"]["busy_ns"] == 120.0
    assert res["stages"]["glue"]["busy_ns"] == 80.0
    assert res["stages"]["host"]["busy_ns"] == 50.0
    assert res["stages"]["spill"]["busy_ns"] == 50.0
    assert res["idle_gap_ns"] == 0.0

    # Sibling-span inference when actor_stages is omitted still attributes hc_d:...:alpha to ep_dispatch
    res_inferred = analyze_critical_path_headroom(spans, sim_end_ns=300)
    assert res_inferred["stages"]["ep_dispatch"]["busy_ns"] == 120.0


def test_headroom_order_invariant_overlap_cliff_and_hidden_subordinate():
    """Dominant stream uses order-invariant slack_to_flip_ns; subordinate stream exposes only tail."""
    spans = [
        _span("moe:mb0:moe_gemm", 0, 780),
        _span("elem:mb0:elementwise", 780, 1130),
        _span("hc_c:mb0:c0:p1:ib:ep_combine", 0, 950),
        _span("hc_cx:mb0:c0:p1:ib:ep_combine", 1130, 1210),
    ]
    groups = {
        "compute": ["moe_gemm", "elementwise"],
        "comm": ["ep_combine"],
    }
    res = analyze_critical_path_headroom(spans, sim_end_ns=1210, groups=groups)
    assert res["dominant_group"] == "compute"
    assert res["secondary_group"] == "comm"
    assert res["slack_to_flip_ns"] == 180.0
    assert res["groups"]["compute"]["group_busy_ns"] == 1130.0
    assert res["groups"]["compute"]["group_exclusive_ns"] == 180.0
    assert res["groups"]["comm"]["group_busy_ns"] == 1030.0
    assert res["groups"]["comm"]["group_exclusive_ns"] == 80.0

    # Order-invariant: both moe_gemm and elementwise cap at slack_to_flip=180; tie-break by busy_ns puts moe #1!
    assert res["stages"]["moe_gemm"]["effective_headroom_ns"] == 180.0
    assert res["stages"]["elementwise"]["effective_headroom_ns"] == 180.0
    assert res["ranked_levers"][0]["stage"] == "moe_gemm"
    assert res["top_bottleneck_stage"] == "moe_gemm"
    assert res["stages"]["moe_gemm"]["role"] == "critical_cliff_capped"

    # Subordinate stream ep_combine has 950/1030 (92.2%) hidden and only 80 ns tail exposed!
    assert res["stages"]["ep_combine"]["effective_headroom_ns"] == 80.0
    assert res["stages"]["ep_combine"]["role"] == "hidden_subordinate"
    assert "ep_combine" in res["overlap_traps"]


def test_headroom_empty_zero_noncompleted_and_overlapping_groups_error():
    """Review Focus #1 & #2: empty/zero spans, non-COMPLETED skipping, ungrouped isolation, group collision."""
    empty = analyze_critical_path_headroom([], sim_end_ns=0)
    assert empty["sim_end_ns"] == 0.0
    assert empty["active_union_ns"] == 0.0
    assert empty["idle_gap_ns"] == 0.0
    assert empty["ranked_levers"] == []

    spans = [
        _span("a:j0:comp", 0, 0),  # zero-length
        _span("a:j1:comp", 0, 100, outcome="COMPLETED"),
        _span("b:j2:mig", 100, 160, outcome="STOPPED"),
        _span("c:j3:misc", 100, 120, outcome="COMPLETED"),
    ]
    res_logical = analyze_critical_path_headroom(
        spans, sim_end_ns=200, groups={"g1": ["comp"], "g2": ["mig"]}, physical=False
    )
    assert res_logical["skipped_non_completed_spans"] == 1
    assert "mig" not in res_logical["stages"]
    assert res_logical["stages"]["misc"]["group"] == "_ungrouped"
    assert res_logical["dominant_group"] != "_ungrouped"

    res_phys = analyze_critical_path_headroom(
        spans, sim_end_ns=200, groups={"g1": ["comp"], "g2": ["mig"]}, physical=True
    )
    assert res_phys["skipped_non_completed_spans"] == 0
    assert res_phys["stages"]["mig"]["busy_ns"] == 60.0

    with pytest.raises(ValueError, match="disjoint"):
        analyze_critical_path_headroom(spans, sim_end_ns=200, groups={"g1": ["comp"], "g2": ["comp"]})


def test_compare_trial_delta_dual_stream_win_vs_overlap_trap():
    """Concurrency-safe overlap absorption avoids penalizing balanced dual-stream wins."""
    objs = [ObjectiveSpec("wall_ms", "lower", "ms", "end_to_end")]
    groups = {"compute": ["moe"], "comm": ["ep"]}

    base_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 2000), _span("c:0:ep", 0, 1800), _span("c:1:ep", 2000, 2100)],
        sim_end_ns=2100,
        groups=groups,
    )
    base_rec = {"trial_id": "base", "metrics": {"wall_ms": 2100.0}, "constraint_eval": {"status": "feasible", "checks": {}}, "headroom": base_hr}

    # Case A: Balanced dual-stream win (compute -680, comm -889, wall -756 => ratio = 756/889 = 0.850)
    win_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 1320), _span("c:0:ep", 0, 987), _span("c:1:ep", 1320, 1344)],
        sim_end_ns=1344,
        groups=groups,
    )
    win_rec = {"trial_id": "win", "metrics": {"wall_ms": 1344.0}, "constraint_eval": {"status": "feasible", "checks": {}}, "headroom": win_hr}
    d_win = compare_trial_delta(base_rec, win_rec, objectives=objs)
    assert d_win["overlap_absorbed"] is False
    assert d_win["wall_realization_ratio"] > 0.80

    # Case B: Single-lever subordinate IB trap (compute 0, comm -750, wall -65 => ratio = 0.087)
    ib_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 2000), _span("c:0:ep", 0, 1115), _span("c:1:ep", 2000, 2035)],
        sim_end_ns=2035,
        groups=groups,
    )
    ib_rec = {"trial_id": "ib_only", "metrics": {"wall_ms": 2035.0}, "constraint_eval": {"status": "feasible", "checks": {}}, "headroom": ib_hr}
    d_ib = compare_trial_delta(base_rec, ib_rec, objectives=objs)
    assert d_ib["overlap_absorbed"] is True
    assert d_ib["wall_realization_ratio"] < 0.15

    # Case C: Single-lever compute cliff trap (compute -700, comm 0 -> flips dominant group to comm!)
    fp4_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 1300), _span("c:0:ep", 0, 1800), _span("c:1:ep", 1800, 1900)],
        sim_end_ns=1900,
        groups=groups,
    )
    fp4_rec = {"trial_id": "fp4_only", "metrics": {"wall_ms": 1900.0}, "constraint_eval": {"status": "feasible", "checks": {}}, "headroom": fp4_hr}
    d_fp4 = compare_trial_delta(base_rec, fp4_rec, objectives=objs)
    assert d_fp4["overlap_absorbed"] is True
    assert d_fp4["bottleneck_shifted"] is True
    assert d_fp4["group_before"] == "compute"
    assert d_fp4["group_after"] == "comm"


def _minimal_model_doc(*, weight_bits=8, prec=2, ib_cap=38, kv_bits=16, calib=(), comp_type="cached_serving_batcher@1", drop_cost=False, inputs_tok=4096):
    comps = {
        "moe": {
            "type": "grouped_moe_op@1",
            "params": {"weight_bits": weight_bits, "precision_mult": prec, "mfu_bps": 4880, "stage": "moe", **({"calib_points": list(calib)} if calib else {})},
            "bind": {"compute": "comp", "memory": "mem"},
            "scope": "gpu0",
        },
        "attn": {
            "type": "gqa_attention_op@1",
            "params": {"kv_bits": kv_bits, "stage": "attn"},
            "bind": {"compute": "comp", "memory": "mem"},
            "scope": "gpu0",
        },
        "sched": {
            "type": comp_type,
            "params": {"max_num_batched_tokens": 4096},
            "bind": {},
            "scope": "gpu0",
        },
    }
    costs = {"gpu0": ["compute"]}
    if not drop_cost:
        comps["extra_cost"] = {
            "type": "elementwise_op@1",
            "params": {"bytes_per_token": 1024, "stage": "ew"},
            "bind": {"memory": "mem"},
            "scope": "extra_scope",
        }
        costs["extra_scope"] = ["memory_bandwidth"]
    return {
        "version": 1,
        "resources": {
            "comp": {"kind": "flow", "unit": "FLOP/ns", "capacity": 989000},
            "mem": {"kind": "flow", "unit": "B/ns", "capacity": 3350},
            "ib": {"kind": "flow", "unit": "B/ns", "capacity": ib_cap},
        },
        "components": comps,
        "links": [],
        "inputs": [{"at_ns": 0, "actor": "sched", "port": "arrive", "payload": ["r0", inputs_tok]}],
        "costs": costs,
        "metadata": {},
    }


def test_audit_extrapolation_drift_three_tiers_whitelist_and_consistency():
    """Verify 3 drift tiers, CalibrationEnvelope whitelist precedence, and 4 consistency warnings."""
    base = _minimal_model_doc(calib=[[8192, 10000]])

    # 1. Precision mutation with stale calib_points & unchanged precision_mult -> kernel_regime_break + 2 consistency warnings
    t_fp4 = _minimal_model_doc(weight_bits=4, prec=2, calib=[[8192, 10000]])
    r_fp4 = audit_extrapolation_drift(base, t_fp4)
    assert r_fp4["overall_regime"] == "kernel_regime_break"
    assert r_fp4["recommend_uncertainty_sweep"] is True
    codes = {w["code"] for w in r_fp4["consistency_warnings"]}
    assert "stale_calib_points_after_mutation" in codes
    assert "precision_bits_mismatch" in codes

    # 2. Resource scaling & dropped cost obligation
    t_ib = _minimal_model_doc(ib_cap=76, drop_cost=True, calib=[[8192, 10000]])
    r_ib = audit_extrapolation_drift(base, t_ib)
    assert r_ib["overall_regime"] == "structural_extrapolation"
    assert any(w["code"] == "dropped_cost_obligation" for w in r_ib["consistency_warnings"])

    # 3. CalibrationEnvelope whitelist overrides component type swap to in_calibrated_domain
    t_spec = _minimal_model_doc(comp_type="spec_serving_batcher@1", calib=[[8192, 10000]])
    env = CalibrationEnvelope(
        baseline_id="base",
        evidence_tier="calibrated_live_holdout_backtest",
        anchors=(
            CalibrationAnchorSpec(
                target_id="sched",
                param="__type__",
                allowed_values=("cached_serving_batcher@1", "spec_serving_batcher@1"),
                sensitivity_class="in_domain",
            ),
        ),
        calibrated_workload_ranges={"kv_len": (4096, 4096)},
    )
    r_spec = audit_extrapolation_drift(base, t_spec, calibration_envelope=env)
    assert r_spec["overall_regime"] == "in_calibrated_domain"

    # 4. Workload scaling 4K -> 32K logs structural_extrapolation drift, NOT consistency error
    t_32k = _minimal_model_doc(inputs_tok=32768, calib=[[8192, 10000]])
    r_32k = audit_extrapolation_drift(base, t_32k, calibration_envelope=env, workload_meta={"kv_len": 32768})
    assert r_32k["overall_regime"] == "structural_extrapolation"
    assert not any(w["code"] == "input_workload_changed" for w in r_32k["consistency_warnings"])


def test_final_review_guardrails_clamping_bounds_and_svg_fit():
    """TDD regressions for whole-branch review Critical #1-2 and Important #1-4."""
    import re

    # Critical #2: in-bounds anchor value with non-in_domain escalation class stays in_calibrated_domain
    base = _minimal_model_doc(kv_bits=16)
    t_kv8 = _minimal_model_doc(kv_bits=8)
    t_kv4 = _minimal_model_doc(kv_bits=4)
    env = CalibrationEnvelope(
        baseline_id="base",
        evidence_tier="calibrated",
        anchors=(
            CalibrationAnchorSpec(
                target_id="attn",
                param="kv_bits",
                allowed_values=(8, 16),
                sensitivity_class="kernel_regime_break",
            ),
        ),
        calibrated_workload_ranges={"kv_len": (4096, 4096)},
    )
    assert audit_extrapolation_drift(base, t_kv8, calibration_envelope=env)["overall_regime"] == "in_calibrated_domain"
    assert audit_extrapolation_drift(base, t_kv4, calibration_envelope=env)["overall_regime"] == "kernel_regime_break"

    # Important #1: sim_end_ns=0 clamps non-empty spans strictly to [0, 0]
    hr0 = analyze_critical_path_headroom([_span("a:0:s", 0, 100)], sim_end_ns=0)
    assert hr0["active_union_ns"] == 0.0
    assert hr0["stages"] == {}

    # Important #2: inputs_changed=True with in-range workload_meta still flags unmonitored input drift
    t_unmon = _minimal_model_doc(inputs_tok=8192)
    r_unmon = audit_extrapolation_drift(base, t_unmon, calibration_envelope=env, workload_meta={"kv_len": 4096})
    assert r_unmon["overall_regime"] == "structural_extrapolation"
    assert any(d["param"] == "inputs" for d in r_unmon["drift_items"])

    # Important #3: NaN and bool-as-int rejected in anchor & workload bounds
    num_anchor = CalibrationAnchorSpec("x", "p", valid_min=0, valid_max=10, sensitivity_class="structural_extrapolation")
    assert num_anchor.value_in_bounds(float("nan")) is False
    assert num_anchor.value_in_bounds(float("inf")) is False
    allow_anchor = CalibrationAnchorSpec("x", "p", allowed_values=(1, 2), sensitivity_class="structural_extrapolation")
    assert allow_anchor.value_in_bounds(True) is False
    cal_anchor = CalibrationAnchorSpec("x", "p", calibrated_value=1, sensitivity_class="structural_extrapolation")
    assert cal_anchor.value_in_bounds(True) is False
    r_nan_wm = audit_extrapolation_drift(base, base, calibration_envelope=env, workload_meta={"kv_len": float("nan")})
    assert r_nan_wm["overall_regime"] == "structural_extrapolation"

    # Important #4: SVG labels stay strictly inside viewBox width for realistic large ns values + None slack
    hr_big = analyze_critical_path_headroom(
        [_span("m:0:moe_gemm_combined", 0, 780_411_270), _span("c:0:ep_combine", 0, 463_049_924)],
        sim_end_ns=780_411_270,
        groups={"compute": ["moe_gemm_combined"], "comm": ["ep_combine"]},
    )
    ledger = WhatIfLedger("svg_fit", objectives=[ObjectiveSpec("tps", "higher", "tok/s", "gpu")])
    ledger.record_baseline(trial_id="baseline", metrics={"tps": 7817.64}, headroom=hr_big, model_sha256="b")
    ledger.record_trial(
        "t1_very_long_trial_name",
        parent_id="baseline",
        levers={"fp4": True},
        cumulative_levers={"fp4": True},
        metrics={"tps": 12796.2},
        headroom=hr_big,
        model_sha256="t1",
        drift_audit={"overall_regime": "kernel_regime_break", "drift_items": [], "consistency_warnings": [], "recommend_uncertainty_sweep": True, "suggested_verification_probes": []},
    )
    ld = ledger.to_dict()
    for mode in ("headroom", "waterfall", "trajectory"):
        svg = export_whatif_svg(ld, mode=mode, trial_id="t1_very_long_trial_name")
        m_vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
        assert m_vb is not None
        vb_w = int(m_vb.group(1))
        for m_txt in re.finditer(r'<text x="(\d+)"[^>]*font-size="(\d+)"[^>]*>([^<]*)</text>', svg):
            tx, fsz, content = int(m_txt.group(1)), int(m_txt.group(2)), m_txt.group(3)
            # Conservative monospace char width estimate (~0.62 * font_size)
            est_right = tx + len(content) * fsz * 0.62
            assert est_right <= vb_w - 8, f"SVG mode={mode} clipped text {content!r}: right={est_right:.1f} > {vb_w}"
    # Also ensure slack_to_flip_ns=None never crashes headroom SVG
    ld_none = json.loads(json.dumps(ld))
    ld_none["trials"]["baseline"]["headroom"]["slack_to_flip_ns"] = None
    assert "<svg" in export_whatif_svg(ld_none, mode="headroom", trial_id="baseline")


def test_ledger_kway_synergy_exact_value_matching_traps_and_exports():
    """Review Focus #2 & #4: duplicate/unknown guards, exact value k-way synergy, traps, JSON & SVG/MD."""
    objs = [ObjectiveSpec("tps", "higher", "tok/s", "cluster")]
    cons = [ConstraintSpec("vram_gb", "<=", 80.0, "GB")]
    ledger = WhatIfLedger("s1_test", objectives=objs, constraints=cons, evidence_tier="extrapolation")

    def mk_hr(wall, comm_exp=80):
        return analyze_critical_path_headroom(
            [_span("m:0:moe", 0, wall - comm_exp), _span("c:0:ep", 0, wall - 250), _span("c:1:ep", wall - comm_exp, wall)],
            sim_end_ns=wall,
            groups={"compute": ["moe"], "comm": ["ep"]},
        )

    base_hr = mk_hr(2000)
    ledger.record_baseline(
        trial_id="baseline",
        metrics={"tps": 100.0, "vram_gb": 60.0},
        headroom=base_hr,
        model_sha256="sha_base",
    )

    with pytest.raises(ValueError, match="duplicate"):
        ledger.record_trial("baseline", parent_id="baseline", levers={}, cumulative_levers={}, metrics={"tps": 100.0, "vram_gb": 60.0}, headroom=base_hr, model_sha256="x")
    with pytest.raises(ValueError, match="unknown parent"):
        ledger.record_trial("bad", parent_id="missing", levers={}, cumulative_levers={}, metrics={"tps": 100.0, "vram_gb": 60.0}, headroom=base_hr, model_sha256="x")

    # Single levers (t_a ib=76 is overlap absorbed; t_a2 has conflicting value ib=100)
    ib_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 1920), _span("c:0:ep", 0, 1000), _span("c:1:ep", 1920, 1940)],
        sim_end_ns=1940,
        groups={"compute": ["moe"], "comm": ["ep"]},
    )
    ledger.record_trial("t_a", parent_id="baseline", levers={"ib": 76}, cumulative_levers={"ib": 76}, metrics={"tps": 103.0, "vram_gb": 60.0}, headroom=ib_hr, model_sha256="sa")
    ledger.record_trial("t_a2", parent_id="baseline", levers={"ib": 100}, cumulative_levers={"ib": 100}, metrics={"tps": 104.0, "vram_gb": 60.0}, headroom=ib_hr, model_sha256="sa2")
    # t_b flips dominant group compute -> comm while losing >25% of compute saving to overlap cliff
    cliff_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 1400), _span("c:0:ep", 0, 1650), _span("c:1:ep", 1650, 1730)],
        sim_end_ns=1730,
        groups={"compute": ["moe"], "comm": ["ep"]},
    )
    ledger.record_trial("t_b", parent_id="baseline", levers={"fp4": True}, cumulative_levers={"fp4": True}, metrics={"tps": 112.0, "vram_gb": 48.0}, headroom=cliff_hr, model_sha256="sb")
    ledger.record_trial("t_c", parent_id="baseline", levers={"notify": 50}, cumulative_levers={"notify": 50}, metrics={"tps": 101.0, "vram_gb": 60.0}, headroom=mk_hr(1980), model_sha256="sc")

    # 2-way & 3-way balanced dual-stream wins
    win2_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 1480), _span("c:0:ep", 0, 1200), _span("c:1:ep", 1480, 1515)],
        sim_end_ns=1515,
        groups={"compute": ["moe"], "comm": ["ep"]},
    )
    ledger.record_trial("t_ab", parent_id="t_b", levers={"ib": 76}, cumulative_levers={"ib": 76, "fp4": True}, metrics={"tps": 132.0, "vram_gb": 48.0}, headroom=win2_hr, model_sha256="sab")
    win3_hr = analyze_critical_path_headroom(
        [_span("m:0:moe", 0, 1360), _span("c:0:ep", 0, 1050), _span("c:1:ep", 1360, 1388)],
        sim_end_ns=1388,
        groups={"compute": ["moe"], "comm": ["ep"]},
    )
    ledger.record_trial("t_abc", parent_id="t_ab", levers={"notify": 50}, cumulative_levers={"ib": 76, "fp4": True, "notify": 50}, metrics={"tps": 144.0, "vram_gb": 48.0}, headroom=win3_hr, model_sha256="sabc")

    traps = ledger.detect_single_lever_traps()
    trap_map = {t["trial_id"]: t["reasons"] for t in traps}
    assert "t_a" in trap_map and "overlap_absorbed" in trap_map["t_a"]
    assert "t_b" in trap_map and "stream_flip_cliff" in trap_map["t_b"]
    assert "t_ab" not in trap_map
    assert "t_abc" not in trap_map

    synergies = ledger.detect_compound_synergies()
    by_combo = {s["combo_trial_id"]: s for s in synergies}
    assert "t_ab" in by_combo
    assert by_combo["t_ab"]["component_trial_ids"] == ["t_a", "t_b"]  # exact value match, NOT t_a2!
    assert abs(by_combo["t_ab"]["synergy_pp"] - 17.0) < 1e-6
    assert "t_abc" in by_combo
    assert len(by_combo["t_abc"]["component_trial_ids"]) >= 2
    assert by_combo["t_abc"]["synergy_pp"] > 10.0

    # No duplicate permutations
    keys = [(s["combo_trial_id"], tuple(s["component_trial_ids"])) for s in synergies]
    assert len(keys) == len(set(keys))

    # Strict JSON round-trip & Markdown / SVG exports
    doc = ledger.to_dict()
    encoded = json.dumps(doc, sort_keys=True, allow_nan=False)
    reloaded = WhatIfLedger.from_dict(json.loads(encoded))
    assert reloaded.to_dict()["trials"].keys() == doc["trials"].keys()
    assert len(reloaded.lineage("t_abc")) == 4  # baseline -> t_b -> t_ab -> t_abc

    md = export_whatif_markdown(doc)
    assert "s1_test" in md and "t_abc" in md
    for mode in ("headroom", "waterfall", "trajectory"):
        svg = export_whatif_svg(doc, mode=mode, objective="tps", trial_id="t_abc")
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
