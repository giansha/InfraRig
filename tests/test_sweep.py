"""A two-job hand check for the synthetic decision workload."""

from fractions import Fraction

from review.m1_sweep import evaluate


def test_admission_changes_latency_without_changing_the_bottleneck():
    # A is capped at 4 MB/ms. B arrives at 2 and uses either 20 alone or 16 alongside A.
    assert evaluate(1, jobs=2) == (Fraction(53, 2), 30)
    assert evaluate(2, jobs=2) == (Fraction(125, 8), 25)
