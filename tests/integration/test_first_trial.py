import json

from infrarig.analysis.first_trial import TrialEstimate, first_trial


def _report(scenarios):
    return first_trial(
        {
            "baseline": lambda _: TrialEstimate(10, {"capacity": True}),
            "fast": lambda s: TrialEstimate(10 - s["saved"], {"capacity": s["fits"]}),
        },
        scenarios,
        reference="baseline",
        metric="decode",
        unit="ms",
        direction="lower",
        boundary="fixed token window",
        tie_fraction=0.03,
        evidence="synthetic",
        measurement_budget=1,
    )


def test_reversal_is_attributed_to_the_changed_setting():
    report = _report(
        {
            "high": {"saved": 2, "fits": True},
            "low": {"saved": -1, "fits": True},
        }
    )
    assert report["first_trial"] is None
    assert report["comparison"]["high"]["winner"] == "fast"
    assert report["comparison"]["low"]["winner"] == "baseline"
    assert report["discriminating_settings"] == ["saved"]
    assert json.loads(json.dumps(report)) == report


def test_unknown_constraint_prevents_confident_recommendation_when_it_matters():
    report = _report({"one": {"saved": 2, "fits": None}})
    assert report["first_trial"] is None
    assert report["comparison"]["one"]["unresolved"] == ["fast"]
    assert _report({"one": {"saved": -1, "fits": None}})["first_trial"] == "baseline"
