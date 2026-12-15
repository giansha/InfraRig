"""A hand-sized layer distinguishes enqueue, DMA, in-flight compute and leftovers."""

from copy import deepcopy
from fractions import Fraction

import pytest

from infragym import SimPyScheduler


def fixture():
    # Two copies per expert. Host includes API. GPU H2D event sum is separate.
    return {
        "config": {"copy_bytes": 4, "copies_per_expert": 2},
        "runs": {
            "v1": {
                "off_cpu_fault_ns": {"demand": 1, "prefetch": 1},
                "tokens": [
                    {
                        "position": 0,
                        "forward_ns": 21,
                        "kernel_ns": 5,
                        "overlap_ns": 2,
                        "expert_overlap_ns": 2,
                        "demand": {"host_ns": 6, "api_ns": 1, "gpu_ns": 4, "count": 2, "bytes": 8},
                        "prefetch": {
                            "host_ns": 3,
                            "api_ns": 1,
                            "gpu_ns": 4,
                            "count": 2,
                            "bytes": 8,
                        },
                        "layers": [[2, 2]],
                    }
                ],
            },
            "v2": {"tokens": [{"forward_ns": 18, "overlap_ns": 3, "expert_overlap_ns": 3}]},
        },
    }


def test_strata_stream_dependency_and_calibration_residual():
    from experiments.strata.study import study

    out = study(fixture())
    # Demand 0..6 + 6..10. Compute 10..15, prepare 10..13 and copy 13..17.
    assert out["unchanged"]["modeled_ns"] == 17
    assert out["unchanged"]["overlap_ns"] == 2
    assert out["residual_ns"] == 4
    assert out["unchanged"]["forward_ns"] == 21
    # Remove both host waits. The two stages can still overlap.
    assert out["no_fault_wait"]["forward_ns"] == 19
    assert out["no_fault_wait"]["overlap_ns"] == 3
    assert out["no_fault_wait"]["error_ns"] == 1
    assert out["no_fault_wait"]["relative_error"] == Fraction(1, 18)


def test_holdout_outcomes_cannot_change_strata_predictions():
    from experiments.strata.study import study

    evidence = fixture()
    before = study(evidence)
    changed = deepcopy(evidence)
    changed["runs"]["v2"]["tokens"][0].update(forward_ns=101, overlap_ns=50, expert_overlap_ns=50)
    after = study(changed)
    for case in ("unchanged", "no_fault_wait"):
        assert before[case]["forward_ns"] == after[case]["forward_ns"]
        assert before[case]["overlap_ns"] == after[case]["overlap_ns"]
        assert before[case]["error_ns"] != after[case]["error_ns"]


def test_partial_experts_are_invalid():
    from experiments.strata.study import study

    data = fixture()
    data["runs"]["v1"]["tokens"][0]["layers"] = [[1, 2], [1, 0]]
    with pytest.raises(ValueError):
        study(data)


def test_transfer_cannot_be_credited_for_more_wait_than_was_measured():
    from experiments.strata.study import study

    data = fixture()
    data["runs"]["v1"]["off_cpu_fault_ns"]["prefetch"] = 4
    with pytest.raises(ValueError):
        study(data)


def test_backend_agreement_for_strata():
    pytest.importorskip("simpy")
    from experiments.strata.study import study

    assert study(fixture()) == study(fixture(), scheduler=SimPyScheduler)


def test_score_only_expert_overlap_even_when_unrelated_copies_overlap():
    from experiments.strata.study import study

    sample = fixture()
    sample["runs"]["v1"]["tokens"][0].update(expert_overlap_ns=1)
    sample["runs"]["v2"]["tokens"][0].update(expert_overlap_ns=2)
    report = study(sample)
    assert report["calibration_overlap_ns"] == 1
    assert report["observed_overlap_ns"] == 2
    assert report["no_fault_wait"]["overlap_error_ns"] == 1
