"""End-to-end study reports must identify the scored population and its limits."""

import pytest

from infragym import SimPyScheduler


def test_holdout_and_failed_mechanism_cannot_be_confused_with_calibration():
    from experiments.report import run

    report = run()
    strata = report["strata"]
    assert strata["tokens"] == {"v1": 39, "v2": 39}
    assert strata["no_fault_wait"]["abs_error_pct"] < 2
    assert strata["no_fault_wait"]["predicted_overlap_ms"] == 0
    assert strata["v2_expert_overlap_ms"] > 1
    qwen = report["qwen"]
    assert len(qwen["requests"]) == qwen["matched_workloads"] == 22
    assert [k for k, v in qwen["requests"].items() if v["split"] == "holdout"] == [
        "exact_v/near512K",
        "fp4_pv/near512K",
    ]
    assert qwen["cold_ranking"] == {"predicted": "exact_v", "observed": "exact_v"}
    assert qwen["restore_ranking"] == {"predicted": "tie", "observed": "fp4_pv"}
    assert qwen["requests"]["exact_v/90K-restored"]["role"] == "anchor"
    assert qwen["requests"]["optimized/509K-1"]["role"] == "transfer_holdout"


def test_simpy_reproduces_study_including_reference_hashes():
    pytest.importorskip("simpy")
    from experiments.report import run

    assert run() == run(scheduler=SimPyScheduler)
