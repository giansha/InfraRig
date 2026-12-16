"""Calibration chooses what to unfold. Changing v2 cannot rewrite a model."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from infrarig import Model, SimPyScheduler
from infrarig.library import components
from infrarig.analysis import summarize


def sample():
    # v1 preparation 8 + 10 ns, 4 ns per pair on the device, compute 6.
    step = dict(
        position=0,
        forward_ns=30,
        kernel_ns=6,
        layers=[[2, 2]],
        demand=dict(host_ns=8, api_ns=0, count=2, bytes=8, gpu_ns=4),
        prefetch=dict(host_ns=10, api_ns=0, count=2, bytes=8, gpu_ns=4),
        expert_overlap_ns=2,
        overlap_by_scope_ns={"demand": 0, "prefetch": 2},
    )
    train = dict(role="fit", tokens=[step], off_cpu_fault_ns={"prefetch": 1, "demand": 1})
    test = dict(role="holdout", tokens=[dict(step, forward_ns=28)])
    data = dict(config=dict(copy_bytes=4, copies_per_expert=2), runs=dict(v1=train, v2=test))
    record = dict(
        windows=1,
        sum_segments_ns=[[1, 1], [1, 1], [1, 1]],
        overlap_ns=dict(before=0, same_layer_tail=2, later=0),
    )
    detail = dict(runs=dict(v1=dict(record, role="fit"), v2=dict(record, role="holdout")))
    return data, detail


def test_library_baseline_reproduces_original_and_tail_expansion_freezes_residual(tmp_path):
    from experiments.strata.refine import evaluate
    from experiments.strata.study import study

    data, detail = sample()
    report, model = evaluate(data, detail)
    old = study(data)
    assert report["residual_ns"] == old["residual_ns"] == 4
    coarse, tail, burst = report["variants"]
    # No-fault case. Demand 7+4. Prefetch 9+4, parallel to 6 compute.
    assert coarse["forward_ns"] == old["no_fault_wait"]["forward_ns"] == 28
    assert coarse["overlap_ns"] == 0
    assert tail["forward_ns"] == 28 and tail["overlap_ns"] == 3
    # Three (1 ns gap, 1 ns kernel) pairs exceed the 4 ns DMA by 2 ns.
    assert burst["forward_ns"] == 30 and burst["overlap_ns"] == 2
    assert burst["demand_ns"] == 0 and burst["same_layer_tail_ns"] == 2
    assert model.document["components"]["demand"]["type"] == "fork_join@1"
    path = tmp_path / "picked.json"
    model.save(path)
    result = Model.load(path).build(components()).run()
    assert result.now == 26
    assert summarize(result.spans)["sum_ns"] == {"prepare": 16, "compute": 6, "transfer": 8}


def test_holdout_is_for_scoring_only_including_kernel_breakdown_and_workload():
    from experiments.strata.refine import evaluate

    data, detail = sample()
    a, old = evaluate(data, detail)
    row = deepcopy(data["runs"]["v2"]["tokens"][0])
    row.update(
        forward_ns=101,
        layers=[],
        expert_overlap_ns=4,
        overlap_by_scope_ns={"demand": 0, "prefetch": 4},
    )
    data["runs"]["v2"]["tokens"] = [row]
    detail["runs"]["v2"].update(
        sum_segments_ns=[[29, 30]], overlap_ns={"before": 0, "same_layer_tail": 1, "later": 3}
    )
    b, new = evaluate(data, detail)
    assert old.sha256 == new.sha256 and a["variants"] == b["variants"]
    assert a["observed"] != b["observed"]


def test_no_post_issue_witness_prevents_automatic_expansion():
    from experiments.strata.refine import evaluate

    data, detail = sample()
    detail["runs"]["v1"]["overlap_ns"].update(same_layer_tail=0, before=2)
    report, model = evaluate(data, detail)
    assert len(report["variants"]) == 1
    assert model.document["components"]["prefetch"]["type"] == "fork_join@1"


def test_nonzero_gaps_inside_dma_slack_do_not_require_finer_granularity():
    from experiments.strata.refine import evaluate

    data, detail = sample()
    # The tail and its gaps fit inside a 10 ns transfer. A gap-aware replay
    # cannot change either total overlap or completion under this workload.
    for role in ("demand", "prefetch"):
        data["runs"]["v1"]["tokens"][0][role]["gpu_ns"] = 10
    report, model = evaluate(data, detail)
    assert report["required"] == ["post_submit_compute"]
    assert model.document["components"]["prefetch"]["type"] == "submit_tail@1"


@pytest.mark.parametrize("bad", ["role", "windows", "partition"])
def test_reject_wrong_role_or_inconsistent_observation_sidecar(bad):
    from experiments.strata.refine import evaluate

    data, detail = sample()
    row = detail["runs"]["v1"]
    if bad == "role":
        row["role"] = "holdout"
    elif bad == "windows":
        row["windows"] += 1
    else:
        row["overlap_ns"]["before"] = 3
    with pytest.raises(ValueError):
        evaluate(data, detail)


def test_backend_equivalence_for_the_refinement_path():
    pytest.importorskip("simpy")
    from experiments.strata.refine import evaluate

    assert evaluate(*sample())[0] == evaluate(*sample(), scheduler=SimPyScheduler)[0]


def test_original_sessions_disagree_on_the_decomposition_even_after_refinement():
    from experiments.strata.refine import evaluate

    root = Path(__file__).resolve().parents[2] / "experiments/strata/data"
    data, detail = (
        json.loads((root / f"{k}.json").read_bytes()) for k in ("observations", "issuance")
    )
    report, _ = evaluate(data, detail)
    base, tail, burst = report["variants"]
    assert base["overlap_ns"] == 0 and round(float(base["forward_ns"]) / 1e6, 3) == 55.728
    assert all(r["demand_ns"] == 0 for r in report["variants"])
    assert tail["same_layer_tail_ns"] == tail["overlap_ns"] > burst["overlap_ns"] > 0
    assert burst["same_layer_tail_ns"] > report["observed"]["same_layer_tail_ns"]
    assert report["observed"]["later_ns"] > 0 and burst["later_ns"] == 0
