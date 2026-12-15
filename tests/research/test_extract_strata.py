"""One synthetic trace for the join and independently checked totals for the two runs."""

import json
import sqlite3
from pathlib import Path

import pytest


def trace():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE NVTX_EVENTS(start, end, globalTid, text);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, globalTid, correlationId, nameId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, globalPid, correlationId, bytes, copyKind);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, globalPid);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(32,33,0),(1000,2000,0),(3120,3121,0),(33,34,9);
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES(1,'cudaMemcpyAsync_v3020');
        INSERT INTO NVTX_EVENTS VALUES(0,4000,3,'decode pos=40 id=1234567');
    """)
    for i in range(40):
        t = i * 100
        db.execute(
            "INSERT INTO NVTX_EVENTS VALUES(?,?,3,?)", (t, t + 100, f"layer={i} kind=moe moe={i}")
        )
        if i < 39:
            db.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,3,'prefetch_submit')", (t + 10, t + 30))
    db.execute("INSERT INTO NVTX_EVENTS VALUES(170,190,3,'demand_copy_submit')")
    # The runtime call, not the GPU start, selects the submitting scope.
    for cid, start in enumerate((12, 14, 172, 174, 3100), 1):
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,3,?,1)", (start, start + 1, cid)
        )
        size = 1_548_288 if cid < 5 else 512
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?,?,0,?,?,1)",
            (start + 20, start + 22, cid, size),
        )
    db.commit()
    blob = db.serialize()
    db.close()
    row = dict(
        position="40",
        input_id="1234567",
        nsys_start_ns="0",
        nsys_end_ns="4000",
        forward_ms=".004",
        gpu_kernel_only_ms=".001",
        gpu_h2d_only_ms=".000008",
        gpu_kernel_h2d_ms=".000002",
        gpu_other_only_ms="0",
        gpu_no_cuda_activity_ms=".00299",
    )
    for scope, host in [("prefetch_submit", ".000780"), ("demand_copy_submit", ".000020")]:
        row[f"host_{scope}_ms"] = row[f"no_cuda_activity_during_{scope}_ms"] = host
        row[f"host_memcpy_api_{scope}_ms"] = ".000002"
        row[f"h2d_{scope}_count"] = "2"
        row[f"h2d_{scope}_mib"] = "2.953125"
        row[f"h2d_{scope}_gpu_sum_ms"] = ".000004"
    return row, blob


def test_submit_scope_assigns_layer_and_excludes_unrelated_traffic():
    from experiments.strata.extract import tokens

    row, blob = trace()
    (step,) = tokens([row], blob)
    assert step["layers"] == [[0, 2], [2, 0]] + [[0, 0]] * 38
    assert step["prefetch"] == {
        "host_ns": 780,
        "api_ns": 2,
        "count": 2,
        "bytes": 3_096_576,
        "gpu_ns": 4,
        "no_cuda_ns": 780,
    }
    assert (step["kernel_ns"], step["h2d_ns"], step["overlap_ns"]) == (1002, 10, 2)
    assert step["expert_overlap_ns"] == 1
    assert step["overlap_by_scope_ns"] == {"prefetch": 1, "demand": 0}
    assert "1234567" not in json.dumps(step) and "input_id" not in step


@pytest.mark.parametrize(
    "field",
    [
        "h2d_prefetch_submit_count",
        "host_demand_copy_submit_ms",
        "h2d_demand_copy_submit_mib",
        "gpu_kernel_h2d_ms",
    ],
)
def test_inconsistent_measurements_cannot_be_exported(field):
    from experiments.strata.extract import tokens

    row, blob = trace()
    row[field] = "0"
    with pytest.raises(ValueError):
        tokens([row], blob)


def test_published_runs_keep_measurements_and_layer_workload_separate():
    path = Path(__file__).resolve().parents[2] / "experiments/strata/data/observations.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for run_id, role, forward, overlap, demand, prefetch in [
        ("v1", "fit", 2_592_509_387, 48_355_471, 1_448, 2_996),
        ("v2", "holdout", 2_140_088_321, 45_675_282, 1_436, 2_992),
    ]:
        run = data["runs"][run_id]
        assert run["role"] == role
        steps = run["tokens"]
        assert [step["position"] for step in steps] == list(range(40, 79))
        assert sum(step["forward_ns"] for step in steps) == forward
        assert sum(step["overlap_ns"] for step in steps) == overlap
        for i, (scope, copies) in enumerate([("demand", demand), ("prefetch", prefetch)]):
            assert sum(step[scope]["count"] for step in steps) == copies
            for step in steps:
                assert len(step["layers"]) == 40
                count = sum(layer[i] for layer in step["layers"])
                assert count == step[scope]["count"]
                assert step[scope]["bytes"] == count * 1_548_288
                assert step[scope]["api_ns"] <= step[scope]["host_ns"]
                assert "input_id" not in step and "nsys_start_ns" not in step
    assert data["runs"]["v1"]["off_cpu_fault_ns"] == {"prefetch": 229133284, "demand": 189995009}
    assert data["runs"]["v2"]["off_cpu_fault_ns"] is None
