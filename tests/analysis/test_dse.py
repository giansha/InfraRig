"""Unit and counterexample tests for the pure Layer 1 DSE kernel."""

from __future__ import annotations

import itertools
import json
import math
import re
from fractions import Fraction

import pytest

from infrarig.analysis import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    export_dse_markdown,
    export_dse_svg,
    pareto_frontier,
    scan_2d_phase_diagram,
    scan_reversal_boundaries,
    select_shortlist,
)


def _rec(
    candidate_id: str,
    scenario_id: str = "s0",
    *,
    objectives: dict[str, float | Fraction],
    constraints: dict[str, bool | None] | None = None,
    status: str = "feasible",
    params: dict | None = None,
    bottleneck: dict | None = None,
) -> EvaluationRecord:
    return EvaluationRecord(
        candidate_id=candidate_id,
        scenario_id=scenario_id,
        params=params or {"id": candidate_id},
        objectives=objectives,
        constraints=constraints if constraints is not None else {},
        status=status,
        bottleneck=bottleneck,
    )


def test_evaluate_constraints_three_valued_logic():
    specs = [
        ConstraintSpec("p95_ms", "<=", 13.0, "ms", hard=True),
        ConstraintSpec("severe_frac", "<=", Fraction(1, 4), "ratio", hard=True),
        ConstraintSpec("exact_mode", "==", True, "", hard=True),
        ConstraintSpec("soft_vram_gb", "<", 28.0, "GB", hard=False),
    ]

    # All satisfied (including exact Fraction boundary).
    res, status = evaluate_constraints(
        {"p95_ms": 13.0, "severe_frac": Fraction(1, 4), "exact_mode": True, "soft_vram_gb": 27.5},
        specs,
    )
    assert status == "feasible"
    assert res == {"p95_ms": True, "severe_frac": True, "exact_mode": True, "soft_vram_gb": True}

    # Soft constraint failure does NOT mark infeasible.
    res, status = evaluate_constraints(
        {"p95_ms": 12.0, "severe_frac": Fraction(1, 5), "exact_mode": True, "soft_vram_gb": 30.0},
        specs,
    )
    assert status == "feasible"
    assert res["soft_vram_gb"] is False

    # Missing/None hard constraint yields unknown (when no hard failure).
    res, status = evaluate_constraints(
        {"p95_ms": 12.0, "severe_frac": None, "exact_mode": True},
        specs,
    )
    assert status == "unknown"
    assert res["severe_frac"] is None
    assert res["soft_vram_gb"] is None

    # Hard failure dominates unknown.
    res, status = evaluate_constraints(
        {"p95_ms": 12.0, "severe_frac": Fraction(1, 3), "exact_mode": None},
        specs,
    )
    assert status == "infeasible"
    assert res["severe_frac"] is False
    assert res["exact_mode"] is None

    # Exact Fraction comparison distinguishes tiny violation that float might round.
    exact_spec = [ConstraintSpec("ratio", "<=", Fraction(1, 3), "", hard=True)]
    res, status = evaluate_constraints({"ratio": Fraction(1, 3) + Fraction(1, 10**18)}, exact_spec)
    assert status == "infeasible"
    assert res["ratio"] is False

    # Duplicate constraint names rejected.
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_constraints({"a": 1.0}, [ConstraintSpec("a", "<=", 2.0), ConstraintSpec("a", ">=", 0.0)])


def test_pareto_frontier_strict_epsilon_dominated_and_infeasible():
    objs = [
        ObjectiveSpec("latency_ms", "lower", "ms", "p95"),
        ObjectiveSpec("throughput_rps", "higher", "req/s", "steady"),
    ]
    records = [
        _rec("fast", objectives={"latency_ms": 10.0, "throughput_rps": 100.0}),
        _rec("high_tp", objectives={"latency_ms": 20.0, "throughput_rps": 200.0}),
        # Within 3% epsilon band of "fast": latency 10.2 <= 10.3, throughput 98 >= 97.
        _rec("near_fast", objectives={"latency_ms": 10.2, "throughput_rps": 98.0}),
        # Strictly dominated beyond 3% by "fast".
        _rec("slow", objectives={"latency_ms": 15.0, "throughput_rps": 80.0}),
        # Infeasible despite best numbers.
        _rec(
            "bad_slo",
            objectives={"latency_ms": 5.0, "throughput_rps": 500.0},
            constraints={"slo": False},
            status="infeasible",
        ),
    ]
    res = pareto_frontier(records, objs, tie_fraction=0.03)
    assert res["front_ids"] == ["fast", "high_tp"]
    assert res["epsilon_band_ids"] == ["near_fast"]
    assert res["dominated_ids"] == ["slow"]
    assert res["unresolved_ids"] == []
    assert res["infeasible_ids"] == ["bad_slo"]
    assert res["dominated"][0]["dominated_by"] == ["fast"]
    assert res["epsilon_band"][0]["dominated_by"] == ["fast"]
    assert res["infeasible"][0]["violated_constraints"] == ["slo"]
    json.dumps(res, sort_keys=True, allow_nan=False)


def test_unknown_constraint_blocks_consensus_and_appears_unresolved():
    objs = [ObjectiveSpec("latency_ms", "lower", "ms", "end_to_end")]
    recs = [
        _rec("a", objectives={"latency_ms": 10.0}, constraints={"slo": True}, status="feasible"),
        _rec("b", objectives={"latency_ms": 12.0}, constraints={"slo": True}, status="feasible"),
        _rec("mystery", objectives={"latency_ms": 8.0}, constraints={"slo": None}, status="unknown"),
    ]
    pf = pareto_frontier(recs, objs, tie_fraction=0.03)
    assert pf["front_ids"] == ["a"]
    assert pf["unresolved_ids"] == ["mystery"]
    assert "mystery" not in pf["front_ids"]
    assert "mystery" not in pf["infeasible_ids"]

    sl = select_shortlist({"s0": recs}, objs, budget_k=1, tie_fraction=0.03)
    assert sl["consensus_choice"] is None
    assert sl["abstention_reason"] == "unknown_feasibility"
    assert "mystery" in sl["unresolved_candidates"]
    excluded_ids = {row["candidate_id"] for row in sl["unanimous_exclusions"]}
    assert "mystery" not in excluded_ids
    json.dumps(sl, sort_keys=True, allow_nan=False)


def test_numeric_guards_and_zero_optimum_regret():
    objs = [ObjectiveSpec("err", "lower", "ratio", "e2e")]

    # Non-finite and bool-as-int rejected in EvaluationRecord.
    for bad in (math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValueError):
            _rec("bad", objectives={"err": bad})  # type: ignore[arg-type]

    # Non-finite and bool-as-int rejected in evaluate_constraints numeric comparisons.
    cs = [ConstraintSpec("x", "<=", 5.0)]
    for bad in (math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValueError):
            evaluate_constraints({"x": bad}, cs)

    # Zero optimum z*(s) = 0 uses max(|z*(s)|, 1e-12) without ZeroDivisionError.
    recs = [
        _rec("zero", objectives={"err": 0.0}),
        _rec("nonzero", objectives={"err": 2.0e-12}),
    ]
    sl = select_shortlist({"s0": recs}, objs, budget_k=1, tie_fraction=0.03)
    assert sl["consensus_choice"] == "zero"
    assert sl["shortlist_ids"] == ["zero"]
    assert sl["worst_case_regret"] == 0.0
    assert sl["per_scenario_regret"]["s0"] == 0.0
    json.dumps(sl, sort_keys=True, allow_nan=False)


def test_select_shortlist_unanimous_exclusion_exact_and_greedy():
    objs = [ObjectiveSpec("cost", "lower", "ms", "makespan")]
    # 6 candidates x 3 scenarios:
    # - c_inf: infeasible everywhere (unanimous exclusion: infeasible)
    # - c_dom: strictly dominated everywhere (unanimous exclusion: dominated)
    # - c1..c4: trade off across s1, s2, s3
    data = {
        "s1": [
            ("c1", 10.0, "feasible"),
            ("c2", 14.0, "feasible"),
            ("c3", 18.0, "feasible"),
            ("c4", 12.0, "feasible"),
            ("c_dom", 30.0, "feasible"),
            ("c_inf", 5.0, "infeasible"),
        ],
        "s2": [
            ("c1", 19.0, "feasible"),
            ("c2", 10.0, "feasible"),
            ("c3", 16.0, "feasible"),
            ("c4", 13.0, "feasible"),
            ("c_dom", 25.0, "feasible"),
            ("c_inf", 5.0, "infeasible"),
        ],
        "s3": [
            ("c1", 15.0, "feasible"),
            ("c2", 17.0, "feasible"),
            ("c3", 10.0, "feasible"),
            ("c4", 11.5, "feasible"),
            ("c_dom", 22.0, "feasible"),
            ("c_inf", 5.0, "infeasible"),
        ],
    }
    records_by_scenario = {
        s: [
            _rec(
                cid,
                s,
                objectives={"cost": val},
                constraints={"ok": status == "feasible"},
                status=status,
                params={"tier": cid},
            )
            for cid, val, status in rows
        ]
        for s, rows in data.items()
    }

    # Brute-force reference for K=1,2,3.
    feasible_pool = ["c1", "c2", "c3", "c4", "c_dom"]
    regret = {}
    for s, rows in data.items():
        best = min(val for _, val, st in rows if st == "feasible")
        regret[s] = {
            cid: (val - best) / max(abs(best), 1e-12) if st == "feasible" else math.inf
            for cid, val, st in rows
        }

    for k in (1, 2, 3):
        sl = select_shortlist(records_by_scenario, objs, budget_k=k, tie_fraction=0.03)
        assert sl["solver"] == "exact_enum"
        assert sl["consensus_choice"] is None
        assert sl["abstention_reason"] == "scenario_disagreement"

        exclusions = {row["candidate_id"]: row["reason"] for row in sl["unanimous_exclusions"]}
        # c4 is dominated beyond 3% in every individual scenario yet remains the
        # unique K=1 minimax-regret compromise across s1, s2, s3 (regret 0.30).
        assert exclusions == {"c_inf": "infeasible", "c_dom": "dominated", "c4": "dominated"}
        if k == 1:
            assert sl["shortlist_ids"] == ["c4"]

        expected_worst = min(
            max(min(regret[s][c] for c in combo) for s in data)
            for combo in itertools.combinations(feasible_pool, k)
        )
        assert math.isclose(sl["worst_case_regret"], expected_worst, rel_tol=1e-12, abs_tol=1e-12)
        assert len(sl["shortlist_ids"]) == k
        json.dumps(sl, sort_keys=True, allow_nan=False)

    # Unique consensus across scenarios -> returns candidate with no abstention.
    consensus_data = {
        "s1": [_rec("a", "s1", objectives={"cost": 10.0}), _rec("b", "s1", objectives={"cost": 15.0})],
        "s2": [_rec("a", "s2", objectives={"cost": 20.0}), _rec("b", "s2", objectives={"cost": 25.0})],
    }
    sl_cons = select_shortlist(consensus_data, objs, budget_k=1, tie_fraction=0.03)
    assert sl_cons["consensus_choice"] == "a"
    assert sl_cons["abstention_reason"] is None

    # Deterministic greedy_exchange fallback when max_exact_combinations is forced small.
    sl_greedy = select_shortlist(
        records_by_scenario,
        objs,
        budget_k=2,
        tie_fraction=0.03,
        max_exact_combinations=2,
    )
    assert sl_greedy["solver"] == "greedy_exchange"
    assert len(sl_greedy["shortlist_ids"]) == 2
    assert sl_greedy["worst_case_regret"] is not None
    json.dumps(sl_greedy, sort_keys=True, allow_nan=False)


def test_scan_reversal_boundaries_multi_root_and_cliff():
    objs = [ObjectiveSpec("cost", "lower", "ms", "p95")]
    constraints = [ConstraintSpec("p95", "<=", 13.0, "ms", hard=True)]

    # Non-monotonic A -> B -> A: A is better outside (2.0, 6.0), B is better inside (2.0, 6.0).
    # Discontinuous cliff: B's p95 jumps from 12.0 to 14.5 at x >= 7.35.
    def evaluate_at(x: float):
        cost_a = 10.0
        cost_b = 8.0 + (x - 4.0) ** 2 / 2.0  # equals 10.0 at x = 2.0 and x = 6.0
        p95_b = 12.0 if x < 7.35 else 14.5
        st_b = "feasible" if p95_b <= 13.0 else "infeasible"
        return [
            _rec("A", objectives={"cost": cost_a}, constraints={"p95": True}, status="feasible"),
            _rec("B", objectives={"cost": cost_b}, constraints={"p95": p95_b <= 13.0}, status=st_b),
        ]

    scan = scan_reversal_boundaries(
        evaluate_at,
        "theta",
        0.0,
        10.0,
        objectives=objs,
        constraints=constraints,
        nominal=5.0,
        grid_points=11,
        tol=1e-3,
        max_iters=24,
    )
    revs = scan["ranking_reversals"]
    cliffs = scan["feasibility_cliffs"]
    assert len(revs) == 2
    assert abs(revs[0]["threshold"] - 2.0) <= 1e-3
    assert revs[0]["left_winner"] == "A" and revs[0]["right_winner"] == "B"
    assert abs(revs[1]["threshold"] - 6.0) <= 1e-3
    assert revs[1]["left_winner"] == "B" and revs[1]["right_winner"] == "A"
    assert abs(revs[0]["margin_abs"] - (revs[0]["threshold"] - 5.0)) <= 1e-12
    assert math.isclose(revs[0]["margin_rel"], (revs[0]["threshold"] - 5.0) / 5.0, rel_tol=1e-12)

    assert len(cliffs) == 1
    assert cliffs[0]["candidate_id"] == "B"
    assert abs(cliffs[0]["threshold"] - 7.35) <= 1e-3
    assert cliffs[0]["left_status"] == "feasible" and cliffs[0]["right_status"] == "infeasible"
    assert cliffs[0]["changed_constraints"] == ["p95"]
    json.dumps(scan, sort_keys=True, allow_nan=False)


def test_scan_2d_phase_diagram_and_l1_exports():
    objs = [
        ObjectiveSpec("latency_ms", "lower", "ms", "p95"),
        ObjectiveSpec("throughput", "higher", "tok/s", "decode"),
    ]

    def eval_2d(x: float, y: float):
        return [
            _rec(
                "A<1>",
                objectives={"latency_ms": 10.0 + x, "throughput": 100.0},
                params={"x": x, "y": y},
                bottleneck={"scope": "compute"},
            ),
            _rec(
                "B&2",
                objectives={"latency_ms": 12.0 + y, "throughput": 120.0},
                constraints={"slo": (12.0 + y) <= 15.0},
                status="feasible" if (12.0 + y) <= 15.0 else "infeasible",
                params={"x": x, "y": y},
                bottleneck={"scope": "spill"},
            ),
        ]

    phase = scan_2d_phase_diagram(
        eval_2d,
        "x_param",
        [0.0, 2.0, 4.0],
        "y_param",
        [0.0, 2.0, 4.0],
        objectives=objs,
        primary_objective="latency_ms",
    )
    assert len(phase["cells"]) == 9
    assert any(c["winner"] == "A<1>" for c in phase["cells"])
    assert any(c["winner"] == "B&2" for c in phase["cells"])

    svg_phase = export_dse_svg(phase, mode="phase2d")
    assert svg_phase.startswith("<svg") and svg_phase.rstrip().endswith("</svg>")
    assert "A&lt;1&gt;" in svg_phase and "B&amp;2" in svg_phase

    # Pareto SVG + Markdown.
    pf = pareto_frontier(eval_2d(1.0, 1.0), objs)
    svg_pareto = export_dse_svg(pf, x_objective="latency_ms", y_objective="throughput", mode="pareto")
    assert svg_pareto.startswith("<svg") and svg_pareto.rstrip().endswith("</svg>")
    assert "A&lt;1&gt;" in svg_pareto

    # 1D boundary SVG + combined schema v1 report Markdown.
    scan = scan_reversal_boundaries(
        lambda x: eval_2d(x, 1.0),
        "x_param",
        0.0,
        5.0,
        objectives=objs,
        grid_points=6,
        tol=1e-2,
    )
    svg_b1d = export_dse_svg(scan, mode="boundary1d")
    assert svg_b1d.startswith("<svg") and svg_b1d.rstrip().endswith("</svg>")

    sl = select_shortlist({"s0": eval_2d(1.0, 1.0)}, objs, budget_k=1)
    report = {
        "schema": 1,
        "space_digest": "deadbeef",
        "evidence_mode": "workspace_des",
        "objectives": pf["objectives"],
        "constraints": [],
        "pareto_by_scenario": {"s0": pf},
        "unanimous_exclusions": sl["unanimous_exclusions"],
        "consensus_choice": sl["consensus_choice"],
        "abstention_reason": sl["abstention_reason"],
        "shortlist": sl,
        "reversal_boundaries": [scan, phase],
        "bottleneck_shifts": [{"from": "compute", "to": "spill", "param": "x_param"}],
        "cost_accounting": {"exact_evals": 2, "cache_hits": 0, "total_wall_s": 0.01},
    }
    md = export_dse_markdown(report)
    assert "Pareto" in md
    assert "Shortlist" in md
    assert "Unanimous" in md
    assert "Reversal" in md
    assert "Cost" in md


def test_degenerate_all_infeasible_budget_and_svg():
    objs = [
        ObjectiveSpec("lat", "lower", "ms", "p95"),
        ObjectiveSpec("tp", "higher", "rps", "steady"),
    ]
    all_bad = [
        _rec("x", objectives={"lat": 5.0, "tp": 100.0}, constraints={"slo": False}, status="infeasible"),
        _rec("y", objectives={"lat": 5.0, "tp": 100.0}, constraints={"slo": False}, status="infeasible"),
    ]
    pf = pareto_frontier(all_bad, objs)
    assert pf["front_ids"] == []
    assert pf["infeasible_ids"] == ["x", "y"]

    # budget_k >= |C| with all-infeasible candidates.
    sl = select_shortlist({"s0": all_bad}, objs, budget_k=10)
    assert sl["consensus_choice"] is None
    assert sl["abstention_reason"] == "no_feasible_candidate"
    assert sl["shortlist_ids"] == []
    assert sl["worst_case_regret"] is None
    json.dumps(sl, sort_keys=True, allow_nan=False)

    # budget_k >= |C| with feasible candidates.
    one_ok = [_rec("only", objectives={"lat": 5.0, "tp": 100.0})]
    sl_ok = select_shortlist({"s0": one_ok}, objs, budget_k=5)
    assert sl_ok["shortlist_ids"] == ["only"]
    assert sl_ok["consensus_choice"] == "only"
    assert sl_ok["worst_case_regret"] == 0.0

    # Degenerate SVG coordinates (identical x and y, zero-width ranges).
    svg_p = export_dse_svg(pf, x_objective="lat", y_objective="tp", mode="pareto")
    assert svg_p.startswith("<svg") and svg_p.rstrip().endswith("</svg>")
    assert not re.search(r"\b(?:nan|infinity|inf)\b", svg_p, re.IGNORECASE)

    # Empty Pareto SVG.
    empty_pf = pareto_frontier([], objs)
    svg_empty = export_dse_svg(empty_pf, mode="pareto")
    assert svg_empty.startswith("<svg") and svg_empty.rstrip().endswith("</svg>")

    # Degenerate 1x1 phase2d SVG.
    single_phase = scan_2d_phase_diagram(
        lambda x, y: all_bad,
        "x",
        [1.0],
        "y",
        [2.0],
        objectives=objs,
    )
    svg_ph = export_dse_svg(single_phase, mode="phase2d")
    assert svg_ph.startswith("<svg") and svg_ph.rstrip().endswith("</svg>")
    assert "NaN" not in svg_ph


def test_select_shortlist_tie_breaker_avoids_dominated_and_prefers_strong_runner_up():
    objs = [
        ObjectiveSpec("total_ms", "lower", "ms", "end-to-end"),
        ObjectiveSpec("tpot_ms", "lower", "ms/tok", "decode"),
    ]
    # m_winner wins primary objective (total_ms) in every scenario (regret == 0.0),
    # so every K=2 subset containing m_winner ties on (uncovered=0, worst=0.0, mean=0.0).
    # a_dom is alphabetically first yet unanimously dominated on BOTH objectives.
    # z_pareto is Pareto-optimal on tpot_ms and has much lower primary regret.
    records = {
        "s0": [
            _rec("a_dom", "s0", objectives={"total_ms": 25.0, "tpot_ms": 50.0}),
            _rec("m_winner", "s0", objectives={"total_ms": 10.0, "tpot_ms": 20.0}),
            _rec("z_pareto", "s0", objectives={"total_ms": 12.0, "tpot_ms": 15.0}),
        ],
        "s1": [
            _rec("a_dom", "s1", objectives={"total_ms": 50.0, "tpot_ms": 80.0}),
            _rec("m_winner", "s1", objectives={"total_ms": 20.0, "tpot_ms": 30.0}),
            _rec("z_pareto", "s1", objectives={"total_ms": 22.0, "tpot_ms": 24.0}),
        ],
    }

    sl_exact = select_shortlist(records, objs, budget_k=2, tie_fraction=0.03)
    assert sl_exact["solver"] == "exact_enum"
    assert sl_exact["worst_case_regret"] == 0.0
    assert sl_exact["shortlist_ids"] == ["m_winner", "z_pareto"]

    sl_greedy = select_shortlist(
        records, objs, budget_k=2, tie_fraction=0.03, max_exact_combinations=1
    )
    assert sl_greedy["solver"] == "greedy_exchange"
    assert sl_greedy["worst_case_regret"] == 0.0
    assert sl_greedy["shortlist_ids"] == ["m_winner", "z_pareto"]

    # Single-objective tie where both runners-up are dominated: pick lower member mean regret.
    objs_1d = [ObjectiveSpec("total_ms", "lower", "ms", "end-to-end")]
    records_1d = {
        "s0": [
            _rec("a_far", "s0", objectives={"total_ms": 40.0}),
            _rec("m_winner", "s0", objectives={"total_ms": 10.0}),
            _rec("z_close", "s0", objectives={"total_ms": 11.0}),
        ],
        "s1": [
            _rec("a_far", "s1", objectives={"total_ms": 80.0}),
            _rec("m_winner", "s1", objectives={"total_ms": 20.0}),
            _rec("z_close", "s1", objectives={"total_ms": 22.0}),
        ],
    }
    sl_1d = select_shortlist(records_1d, objs_1d, budget_k=2, tie_fraction=0.03)
    assert sl_1d["shortlist_ids"] == ["m_winner", "z_close"]
