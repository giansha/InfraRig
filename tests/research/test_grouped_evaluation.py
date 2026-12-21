"""Check retrospective selection and exact random subset accounting."""

from experiments.grouped.evaluation import evaluate, metrics, random_k


def test_joint_reproduces_disclosed_selection():
    cases = evaluate(measure_cost=False)["cases"].values()
    scores = [case["tasks"]["joint"]["pipeline"] for case in cases]
    assert sum(x["count"] for x in scores) == 12
    assert sum(x["hit"] for x in scores) == 3
    for case in cases:
        for series in case["top_k"].values():
            assert [x["count"] for x in series] == [1, 2, 3, 4]
            assert all(
                left["best_loss_pct"] >= right["best_loss_pct"]
                for left, right in zip(series, series[1:])
            )


def test_direction_abstention_and_random_without_replacement():
    actual = {"a": 1, "b": 2, "c": 3}
    score = metrics({"a": 1, "b": 1, "c": 4}, actual)
    assert score["direction"] == {"correct": 2, "incorrect": 0, "abstained": 1, "observed_ties": 0}
    assert random_k(actual, 2)["hit_probability"] == 2 / 3


def test_any_equally_fast_observation_counts_as_a_hit():
    actual = {"a": 1, "b": 1, "c": 2}
    assert metrics({"a": 2, "b": 1, "c": 2}, actual)["hit"]
    assert random_k(actual, 1)["hit_probability"] == 2 / 3
