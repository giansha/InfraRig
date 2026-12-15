import json
from fractions import Fraction
from pathlib import Path

import pytest

from infragym import SimPyScheduler


def sample():
    return json.loads(
        (Path(__file__).parents[2] / "experiments/qwen/data/observations.json").read_text(
            encoding="utf8"
        )
    )


def test_cache_rounds_down_to_pages_and_does_not_bill_host_as_new_tokens():
    from experiments.qwen.model import Curve, simulate

    curve = Curve(100, 200, 1000, 2200)
    result = simulate(curve, 90519, 2048, 64, restored_ns=166_000_000)
    assert result["host_tokens"] == 90496
    assert result["pages"] == 1414
    assert result["chunks"] == [23]
    assert result["ttft_ns"] == 166_000_000
    assert result["host_read_ns"] is None


def test_cold_chunks_cross_piecewise_boundary_without_losing_tail():
    from experiments.qwen.model import Curve, simulate

    result = simulate(Curve(4, 7, 10, 22), 9, 3, 2)
    assert result["host_tokens"] == 0 and result["chunks"] == [3, 3, 3]
    assert result["ttft_ns"] == 30 and result["single_slope_ns"] == Fraction(45, 2)


def test_holdout_uses_no_outcome_or_measured_chunk_lengths():
    from experiments.qwen.study import study

    data = sample()
    actual = study(data)
    target = next(r for r in data["requests"] if r["split"] == "holdout")
    key = target["mode"] + "/" + target["case"]
    before = actual[key]
    assert before["tokens_match"] and before["chunks_match"]
    target.update(ttft_ms=1, chunk_tokens=[509359])
    after = study(data)[key]
    assert before["ttft_ns"] == after["ttft_ns"]
    assert before["error_ns"] != after["error_ns"]
    assert not after["chunks_match"]


def test_replay_and_cached_diagnostics_keep_client_boundary():
    from experiments.qwen.study import study

    rows = study(sample())
    assert len(rows) == 22
    assert all(r["tokens_match"] and r["chunks_match"] for r in rows.values())
    assert rows["exact_v/90K"]["ttft_ns"] == 4488_000_000
    assert rows["fp4_pv/216K"]["ttft_ns"] == 13024_000_000
    assert rows["exact_v/90K-restored"]["ttft_ns"] == 166_000_000
    assert rows["fp4_pv/90K-restored"]["error_ns"] == 21_000_000
    assert rows["baseline/509K-1"]["ttft_ns"] == rows["optimized/509K-1"]["ttft_ns"]


def test_cross_backend_qwen():
    pytest.importorskip("simpy")
    from experiments.qwen.study import study

    assert study(sample()) == study(sample(), scheduler=SimPyScheduler)


@pytest.mark.parametrize("defect", ["duplicate", "anchor", "leak"])
def test_invalid_data_partition_is_never_scored(defect):
    from experiments.qwen.study import study

    evidence = sample()
    rows = evidence["requests"]
    if defect == "duplicate":
        rows.append(rows[-1])
    elif defect == "anchor":
        next(r for r in rows if r["split"] == "diagnostic")["split"] = "holdout"
    else:
        a = next(r for r in rows if r["split"] == "calibration")
        b = next(r for r in rows if r["split"] == "holdout")
        a["split"], b["split"] = b["split"], a["split"]
    with pytest.raises(ValueError):
        study(evidence)
