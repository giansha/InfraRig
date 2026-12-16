"""Coarse and detailed components agree in isolation, but rank policies differently."""

import pytest

from infrarig.assembly import Model


def test_separate_model_only_throws_away_interference():
    from examples.compare_granularity import EXAMPLE, compare

    doc = Model.load(EXAMPLE).document
    doc["components"]["queue"]["params"]["window"] = 1
    results = compare(Model(doc))
    for row in results.values():
        assert row["isolated"] == row["shared"]
        # Isolated durations in ms: A=1+4+8, B=0+2+2, C=2+2+1, D=0+1+4.
        assert max(row["shared"].values()) == 27_000_000


def test_makespan_ranking_reverses_under_contention():
    from examples.compare_granularity import EXAMPLE, compare

    results = compare(Model.load(EXAMPLE))
    assert results["fifo"]["isolated"] == {"A": 13000000, "B": 4000000, "C": 9000000, "D": 14000000}
    assert results["shortest_compute"]["isolated"] == {
        "A": 18000000,
        "B": 4000000,
        "C": 5000000,
        "D": 9000000,
    }
    assert max(results["fifo"]["shared"].values()) == 19_000_000
    assert max(results["shortest_compute"]["shared"].values()) == 18_000_000


def test_keep_both_detail_and_aggregate_fails_cost_coverage():
    from examples.compare_granularity import EXAMPLE, expand_registry, isolated_model

    model = Model.load(EXAMPLE)
    doc = isolated_model(model).document
    doc["components"]["stage"] = model.document["components"]["stage"]
    doc["resources"] = model.document["resources"]
    with pytest.raises(ValueError, match="duplicate cost"):
        Model(doc).build(expand_registry())
