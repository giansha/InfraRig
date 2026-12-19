"""Replay the immutable first T6 results without querying a GPU or compiling CUDA."""

from pathlib import Path
import json
import pytest
from experiments.grouped.reveal import frozen, score, assess
from experiments.grouped.forecast import point


def test_first_reveal_and_predictor_identity():
    doc = frozen()
    raw = json.loads(Path("experiments/grouped/observed.json").read_text())
    result = score(doc, raw)
    assert result["skew"]["ns"]["pairs"] == dict(correct=0, called=1, distinct=2)
    assert result["even"]["ns"]["pairs"] == dict(correct=1, called=1, distinct=2)
    assert result["skew"]["baseline_ns"]["accuracy"] is None
    for case, loads in doc["data"]["loads"].items():
        assert result[case]["ns"]["regret"] is None
        for m, old in doc["data"]["forecasts"][case]["central"].items():
            new = point(loads, int(m), "central")
            assert all(new[k] == v for k, v in old.items() if k != "solve_s")
    with pytest.raises(ValueError, match="unmatched"):
        score(doc, raw | {"forecast": "other"})


def test_no_free_regret_or_confident_choice_under_instability():
    samples = {"a": [11] * 21, "4": [10] * 21}
    central = {"a": {"ns": 9}, "4": {"ns": 12}}
    selected = assess({"central": central}, samples, "ns")
    assert selected["tau_b"] == -1 and selected["regret"] == pytest.approx(0.1)
    for status, forecasts, values in [
        ("abstain", {"central": central, "slow": {"a": {"ns": 15}, "4": {"ns": 12}}}, samples),
        ("unstable", {"central": central}, samples | {"4": [1, 10, 20] * 7}),
    ]:
        result = assess(forecasts, values, "ns")
        assert result["status"] == status and result["regret"] is None
    with pytest.raises(ValueError, match="invalid measurement"):
        assess({"central": central}, samples | {"a": [1]}, "ns")
