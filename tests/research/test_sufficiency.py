"""Checks against frozen costs, independent DES replays and measured counterexamples."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path

import pytest

from experiments.grouped import sufficiency
from experiments.qwen import sensitivity as serving
from experiments.strata import sensitivity as strata
from experiments.strata.model import simulate
from experiments.strata.study import _fit
from infrarig.library import replay


def test_reduced_model_and_shared_input_limitation():
    cases = sufficiency.study()
    for key in ("4070/even", "4070/skew"):
        models = cases[key]["models"]
        assert models["physical"]["original"]["predicted_ns"] == pytest.approx(
            models["frozen"]["original"]["predicted_ns"]
        )
    case = cases["5090d/even"]
    assert case["identical_input_error_floor"][4] > 0.47
    measured = case["models"]["pipeline"]
    assert measured["original"]["observed_choice"] == 16
    assert measured["prefetch"]["observed_choice"] == 4
    # A diagnostic failure stays visible even though the original ranking is correct.
    assert all(r["choice"]["prefetch"] != 4 for r in case["pipeline_scenarios"])


def test_client_boundary_and_perturbation():
    actual = replay(serving.BASE)
    baseline = serving.run("burst", 2048, 2)
    assert baseline["drain_ms"] == pytest.approx(float(actual["simulation_end_ns"]) / 1e6)
    assert baseline["wall_ms"] < baseline["drain_ms"]
    for key, request in actual["actor_reports"]["client"]["requests"].items():
        assert baseline["requests"][key]["ttft_ms"] == pytest.approx(
            float(request["ttft_ns"]) / 1e6
        )
    # With serial GPU compute, a common perturbation equals the integrated operator time.
    stages = actual["global"]["sum_ns"]
    ns = sum(
        t
        for stage, t in stages.items()
        if stage
        not in ("ingress", "launch", "draft_launch", "ple_h2d", "ple_h2d_alpha", "write_through")
    )
    extra = serving.run("burst", 2048, 2, delta=20)["wall_ms"] - baseline["wall_ms"]
    assert extra == pytest.approx(float(ns) * 0.2 / 1e6)


def test_structural_assumption_changes_reversal():
    for structure, expected in (("base", False), ("host0", True)):
        ref = serving.run("long", 4096, 2, structure=structure)
        trial = serving.run("long", 8192, 2, delta=1, structure=structure)
        assert (trial["wall_ms"] > ref["wall_ms"]) == expected


def test_strata_simplification_against_independent_queue_replay():
    data = json.loads((Path(strata.__file__).parent / "data/observations.json").read_text("utf8"))
    train = data["runs"]["v1"]
    costs = _fit(data["config"], train, True)
    faster = replace(costs, compute_per_layer=costs.compute_per_layer * Fraction(4, 5))
    rows = train["tokens"]
    delta = sum(simulate(t, faster).now - simulate(t, costs).now for t in rows) / len(rows)
    observed = next(p for p in strata.study()["cases"]["compute"] if p["delta_pct"] == -20)
    assert observed["change_ms"] == pytest.approx(float(delta) / 1e6)
