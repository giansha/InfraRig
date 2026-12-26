"""Unit tests for the pure Layer 1 uncertainty distribution and sensitivity kernel."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET

import pytest

from infrarig.analysis import (
    DiscreteDistribution,
    EvaluationRecord,
    HypothesisSpec,
    ObjectiveSpec,
    ProbeCandidate,
    UncertainFactor,
    build_no_prior_scenarios,
    cache_hit_rate_factor,
    continuous_factor,
    export_uncertainty_markdown,
    export_uncertainty_svg,
    plan_discriminating_probes,
    regime_hypotheses_as_specs,
    routing_skew_factor,
    sparse_attention_factor,
    spec_accept_distribution,
    spec_accept_factor,
    spec_accept_no_prior_suite,
    summarize_uncertainty_sensitivity,
    tile_union_factor_spec,
)


def _strict_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def test_truncated_geometric_analytical_mean_and_bisection():
    k = 7
    p = 0.72
    expected_mean = (1.0 - p ** (k + 1)) / (1.0 - p)
    dist = spec_accept_distribution(k, family="truncated_geometric", accept_prob=p, scale=10_000)

    assert isinstance(dist, DiscreteDistribution)
    assert dist.support == tuple(range(1, k + 2))
    assert len(dist.weights) == k + 1
    assert sum(dist.weights) == 10_000
    assert all(type(w) is int and w >= 0 for w in dist.weights)
    assert math.isclose(dist.mean, expected_mean, abs_tol=1e-2)
    _strict_json(dist.to_dict())

    # Bisection inversion from target_mean back to accept_prob.
    inv = spec_accept_distribution(
        k, family="truncated_geometric", target_mean=expected_mean, scale=10_000
    )
    assert math.isclose(inv.params["accept_prob"], p, abs_tol=1e-6)
    assert math.isclose(inv.mean, expected_mean, abs_tol=1e-2)

    # Exact endpoints.
    d0 = spec_accept_distribution(k, family="truncated_geometric", accept_prob=0.0)
    assert d0.weights == (1000,) + (0,) * k
    assert d0.mean == 1.0 and d0.p_min == 1.0 and d0.p_max == 0.0

    d1 = spec_accept_distribution(k, family="truncated_geometric", target_mean=float(k + 1))
    assert d1.weights == (0,) * k + (1000,)
    assert d1.mean == float(k + 1) and d1.p_min == 0.0 and d1.p_max == 1.0


def test_beta_binomial_concentrated_vs_bimodal_and_other_families():
    k = 7
    tm = 5.5
    conc = spec_accept_distribution(
        k, family="beta_binomial", target_mean=tm, concentration=20.0, scale=10_000
    )
    bimo = spec_accept_distribution(
        k, family="beta_binomial", target_mean=tm, concentration=0.35, scale=10_000
    )

    assert math.isclose(conc.mean, tm, abs_tol=1e-2)
    assert math.isclose(bimo.mean, tm, abs_tol=1e-2)
    assert bimo.std > conc.std
    assert bimo.p_min + bimo.p_max > 0.5
    assert conc.p_min + conc.p_max < 0.5

    # Exact degenerate endpoints for beta_binomial.
    bb_lo = spec_accept_distribution(k, family="beta_binomial", target_mean=1.0, concentration=0.35)
    bb_hi = spec_accept_distribution(
        k, family="beta_binomial", target_mean=float(k + 1), concentration=0.35
    )
    assert bb_lo.weights == (1000,) + (0,) * k
    assert bb_hi.weights == (0,) * k + (1000,)

    # Uniform, degenerate, histogram.
    uni = spec_accept_distribution(k, family="uniform", scale=800)
    assert uni.weights == (100,) * (k + 1)
    assert math.isclose(uni.mean, 4.5, abs_tol=1e-9)

    deg = spec_accept_distribution(k, family="degenerate", target_mean=6.4, scale=500)
    assert deg.weights == (0, 0, 0, 0, 0, 500, 0, 0)
    assert deg.mean == 6.0

    hist = spec_accept_distribution(k, family="histogram", weights=[1, 0, 2, 0, 0, 0, 0, 7])
    assert hist.weights == (1, 0, 2, 0, 0, 0, 0, 7)
    assert math.isclose(hist.mean, (1 * 1 + 2 * 3 + 7 * 8) / 10.0)

    # Validation checks.
    with pytest.raises(ValueError):
        spec_accept_distribution(0, family="uniform")
    with pytest.raises(ValueError):
        spec_accept_distribution(k, family="truncated_geometric")
    with pytest.raises(ValueError):
        spec_accept_distribution(k, family="beta_binomial", target_mean=4.0)
    with pytest.raises(ValueError):
        spec_accept_distribution(k, family="histogram", weights=[1, 2, 3])
    with pytest.raises(ValueError):
        spec_accept_distribution(k, family="histogram", weights=[0] * (k + 1))


def test_spec_accept_no_prior_suite_covers_full_domain_and_shape_pairs():
    suite = spec_accept_no_prior_suite(7, mean_points=5, include_bimodal=True, scale=1000)
    means = [d.mean for d in suite]
    assert min(means) == 1.0
    assert max(means) == 8.0
    assert min(means) <= 7.53 <= max(means)
    assert len(suite) == 7  # 5 mean anchors + concentrated/bimodal pair

    conc = [d for d in suite if d.name.startswith("concentrated_")][0]
    bimo = [d for d in suite if d.name.startswith("bimodal_ceiling_")][0]
    assert math.isclose(conc.mean, bimo.mean, abs_tol=0.05)
    assert bimo.p_min + bimo.p_max > 0.5
    assert bimo.std > conc.std

    suite_no_bimo = spec_accept_no_prior_suite(7, mean_points=5, include_bimodal=False)
    assert len(suite_no_bimo) == 5


def test_all_six_factor_constructors_and_scenario_builders():
    f_spec = spec_accept_factor(draft_tokens=7, mean_points=4, include_bimodal=True)
    f_sparse = sparse_attention_factor(
        min_retention=0.05, max_retention=1.0, n_points=5, include_tile_union=True
    )
    f_tu = tile_union_factor_spec(lo=1.0, hi=4.0, n_points=4)
    f_skew = routing_skew_factor(lo=0, hi=10_000, n_points=5)
    f_cache = cache_hit_rate_factor(lo=0.0, hi=1.0, n_points=5)
    f_cont = continuous_factor("bw_scale", 0.5, 4.0, n_points=4, unit="x", log_scale=True)

    for fac in (f_spec, f_sparse, f_tu, f_skew, f_cache, f_cont):
        assert isinstance(fac, UncertainFactor)
        assert fac.bounds[0] <= fac.bounds[1]
        assert len(fac.scenarios) >= 4
        _strict_json(fac.to_dict())

    assert f_spec.bounds == (1.0, 8.0)
    # Matched-mean shape pairs share the exact target_mean coordinate even after int quantization.
    f_spec5 = spec_accept_factor(draft_tokens=7, mean_points=5, include_bimodal=True, scale=1000)
    vals_by_label = {sc["label"]: sc["value"] for sc in f_spec5.scenarios}
    assert vals_by_label["geom_6.25"] == vals_by_label["concentrated_6.25"] == vals_by_label["bimodal_ceiling_6.25"] == 6.25
    assert f_sparse.bounds == (0.05, 1.0)
    assert any(sc["shape"] == "scattered" for sc in f_sparse.scenarios)
    assert any(sc["shape"] == "clustered" for sc in f_sparse.scenarios)
    assert f_tu.bounds == (1.0, 4.0)
    assert f_skew.bounds == (0.0, 10_000.0)
    assert all(type(sc["payload"]["routing_skew_bps"]) is int for sc in f_skew.scenarios)
    assert f_cache.bounds == (0.0, 1.0)
    # Log-scale geometric progression: ratio between consecutive values is constant (2.0).
    c_vals = [sc["value"] for sc in f_cont.scenarios]
    assert math.isclose(c_vals[1] / c_vals[0], 2.0, rel_tol=1e-9)
    assert math.isclose(c_vals[2] / c_vals[1], 2.0, rel_tol=1e-9)
    assert math.isclose(c_vals[3] / c_vals[2], 2.0, rel_tol=1e-9)

    nominal = {"routing_skew_bps": 0, "prefix_hit_rate": 0.5}
    axis_sc, axis_meta = build_no_prior_scenarios(
        [f_skew, f_cache], mode="axis_sweep", nominal=nominal
    )
    assert len(axis_sc) == len(f_skew.scenarios) + len(f_cache.scenarios)
    assert set(axis_sc) == set(axis_meta)
    assert any(m["is_baseline_anchor"] for m in axis_meta.values())
    _strict_json(axis_sc)
    _strict_json(axis_meta)

    cart_sc, cart_meta = build_no_prior_scenarios(
        [f_tu, f_cont], mode="cartesian", nominal=nominal
    )
    assert len(cart_sc) == len(f_tu.scenarios) * len(f_cont.scenarios)
    assert all(m["factor"] == "cartesian" for m in cart_meta.values())
    _strict_json(cart_sc)
    _strict_json(cart_meta)

    with pytest.raises(ValueError):
        continuous_factor("bad_log", 0.0, 4.0, log_scale=True)


def test_summarize_uncertainty_sensitivity_reversals_cliffs_shape_and_exports():
    objs = [
        ObjectiveSpec("tpot_ms", "lower", "ms", "client_e2e", tie_fraction=0.02),
        ObjectiveSpec("goodput_rps", "higher", "rps", "client_e2e", tie_fraction=0.02),
    ]
    f_spec = spec_accept_factor(name="spec_accept", draft_tokens=7, mean_points=3, include_bimodal=True)
    # mean_points=3 on K=7 gives floor=1.0, geom=4.5, ceiling=8.0, plus concentrated_4.50 and bimodal_ceiling_4.50.
    scenarios, meta = build_no_prior_scenarios([f_spec], mode="axis_sweep")

    records: dict[str, list[EvaluationRecord]] = {}
    for sid, m in meta.items():
        val = m["value"]
        shape = m["shape"]
        # Variant "dense" wins at low acceptance; "spec_opt" wins at high acceptance,
        # and flips between concentrated (dense wins) vs bimodal (spec_opt wins) at mean=4.5.
        # Variant "aggressive" hits an infeasibility cliff at ceiling (8.0).
        if shape == "bimodal":
            t_dense, t_spec, t_agg = 12.0, 9.0, 15.0
        elif shape == "concentrated":
            t_dense, t_spec, t_agg = 9.0, 12.0, 15.0
        elif val < 4.5:
            t_dense, t_spec, t_agg = 10.0, 14.0, 16.0
        elif val == 4.5:
            t_dense, t_spec, t_agg = 10.0, 11.5, 16.0
        else:
            t_dense, t_spec, t_agg = 10.0, 6.0, 16.0

        agg_status = "infeasible" if val >= 8.0 else "feasible"
        records[sid] = [
            EvaluationRecord(
                "dense",
                sid,
                {"variant": "dense"},
                {"tpot_ms": t_dense, "goodput_rps": 100.0 / t_dense},
                {"vram_ok": True},
                "feasible",
            ),
            EvaluationRecord(
                "spec_opt",
                sid,
                {"variant": "spec_opt"},
                {"tpot_ms": t_spec, "goodput_rps": 100.0 / t_spec},
                {"vram_ok": True},
                "feasible",
            ),
            EvaluationRecord(
                "aggressive",
                sid,
                {"variant": "aggressive"},
                {"tpot_ms": t_agg, "goodput_rps": 100.0 / t_agg},
                {"vram_ok": agg_status == "feasible"},
                agg_status,
            ),
        ]

    report = summarize_uncertainty_sensitivity(
        records,
        meta,
        objs,
        baseline_id="dense",
        primary_objective="tpot_ms",
        tie_fraction=0.02,
        budget_k=2,
    )
    assert report["schema"] == 1
    assert report["prior_mode"] == "no_prior_physical_envelope"
    assert "NOT a statistical confidence interval" in report["prior_note"]
    _strict_json(report)

    # Variant envelopes.
    assert report["variant_envelopes"]["aggressive"]["feasible_count"] == 4
    assert report["variant_envelopes"]["aggressive"]["total_scenarios"] == 5
    assert report["variant_envelopes"]["spec_opt"]["objectives"]["tpot_ms"]["min"] == 6.0
    assert report["variant_envelopes"]["spec_opt"]["objectives"]["tpot_ms"]["max"] == 14.0

    # Ranking reversal and feasibility cliff on spec_accept axis.
    sw = report["factor_sweeps"]["spec_accept"]
    assert len(sw["ranking_reversals"]) == 1
    rev = sw["ranking_reversals"][0]
    assert rev["left_winner"] == "dense"
    assert rev["right_winner"] == "spec_opt"
    assert rev["lo_val"] < rev["hi_val"]

    assert len(sw["feasibility_cliffs"]) == 1
    cliff = sw["feasibility_cliffs"][0]
    assert cliff["candidate_id"] == "aggressive"
    assert cliff["left_status"] == "feasible"
    assert cliff["right_status"] == "infeasible"

    # Shape sensitivity compares bimodal vs concentrated (and geometric vs bimodal/concentrated) at mean ~4.5.
    bimo_conc = [
        sh
        for sh in report["shape_sensitivity"]
        if {sh["shape_a"], sh["shape_b"]} == {"bimodal", "concentrated"}
    ]
    assert len(bimo_conc) == 1
    assert bimo_conc[0]["winner_flipped"] is True
    assert bimo_conc[0]["max_objective_shift"]["rel_pct"] > 0.0

    # Regime hypotheses round-trip directly into HypothesisSpec and plan_discriminating_probes.
    hyps = regime_hypotheses_as_specs(report)
    assert all(isinstance(h, HypothesisSpec) for h in hyps)
    assert {h.predicted_decision for h in hyps} == {"dense", "spec_opt"}
    probe_plan = plan_discriminating_probes(
        hyps,
        {
            "regime_dense": {"p1": {"tpot_ms": 10.0}},
            "regime_spec_opt": {"p1": {"tpot_ms": 6.0}},
        },
        [ProbeCandidate("p1", "measure accept rate", cost=1.0, metrics=("tpot_ms",))],
    )
    assert probe_plan["top_probe_id"] == "p1"

    # Unanimous exclusion includes aggressive? No, aggressive is feasible in 4/5 scenarios (dominated).
    assert any(
        e["candidate_id"] == "aggressive" for e in report["dse_summary"]["unanimous_exclusions"]
    )
    assert report["dse_summary"]["consensus_choice"] is None

    # Markdown and SVG exports.
    md = export_uncertainty_markdown(report)
    assert "no_prior_physical_envelope" in md
    assert "Ranking reversal" in md
    assert "Feasibility cliff" in md
    assert "Matched-Mean Shape Sensitivity" in md

    svg = export_uncertainty_svg(report, factor_name="spec_accept", objective_name="tpot_ms")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "spec_accept" in svg
    assert "tpot_ms" in svg
    assert "dense -&gt; spec_opt" in svg

    with pytest.raises(ValueError):
        export_uncertainty_svg(report, factor_name="missing", objective_name="tpot_ms")
    with pytest.raises(ValueError):
        export_uncertainty_svg(report, factor_name="spec_accept", objective_name="missing")


def test_summarize_uncertainty_sensitivity_rejects_non_mapping_scenario_meta():
    objs = [ObjectiveSpec("tpot_ms", "lower", "ms/tok", "decode")]
    recs = {
        "s0": [
            EvaluationRecord(
                candidate_id="v0",
                scenario_id="s0",
                params={},
                objectives={"tpot_ms": 10.0},
                constraints={},
                status="feasible",
            )
        ]
    }
    with pytest.raises(ValueError, match="scenario_meta.*mapping.*scenario_id"):
        summarize_uncertainty_sensitivity(recs, [{"scenario_id": "s0"}], objs)  # type: ignore[arg-type]
