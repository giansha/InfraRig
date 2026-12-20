"""Verify interval clipping and causal matching on a small artificial trace."""

import gzip
import json
import sqlite3

from review.nsys_prefill_summary import merge, overlap, summary
from review.torch_qsa_trace import extract


def test_interval_coverage_uses_union():
    intervals = merge([(0, 4), (2, 7), (10, 12)])
    assert intervals == [(0, 7), (10, 12)]
    assert overlap(intervals, 3, 11) == 5


def test_correlations_respect_process_and_allow_api_exit_after_gpu_start(tmp_path):
    path = tmp_path / "trace.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE StringIds (id integer, value text);
            CREATE TABLE NVTX_EVENTS (start integer, end integer, globalTid integer, text text, textId integer);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start integer, end integer, correlationId integer, globalPid integer);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start integer, end integer, correlationId integer, globalTid integer, nameId integer);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start integer, end integer);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start integer, end integer);
            INSERT INTO StringIds VALUES (1, 'cudaLaunchKernel'), (2, 'cudaStreamSynchronize');
            INSERT INTO NVTX_EVENTS VALUES (0, 10, 16777217, 'scheduler.get_next_batch_to_run', NULL);
            INSERT INTO NVTX_EVENTS VALUES (11, 40, 16777217, 'scheduler.run_batch', NULL);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (12, 20, 7, 16777217, 1);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (21, 35, 8, 16777217, 2);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (15, 25, 7, 16777216);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1, 4, 7, 33554432);
        """)
    out = summary(path)
    assert out["correlation"] == {
        "matched": 1,
        "gpu_before_api_entry": 0,
        "gpu_before_api_exit": 1,
    }
    row = out["runs"][0]
    assert row["get_without_recorded_gpu_ms"] == 7 / 1e6
    assert row["run_without_recorded_gpu_ms"] == 19 / 1e6
    assert row["sync_without_recorded_gpu_ms"] == 10 / 1e6


def test_qsa_sync_nesting_uses_only_same_thread_cpu_ranges(tmp_path):
    path = tmp_path / "trace.json.gz"
    events = [
        {
            "cat": "python_function",
            "name": "qwen_sparse_attn_backend.py: _forward_extend",
            "tid": 1,
            "ts": 0,
            "dur": 100,
        },
        {
            "cat": "python_function",
            "name": "<built-in method tensor of type object at X>",
            "tid": 1,
            "ts": 20,
            "dur": 50,
        },
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "tid": 1, "ts": 25, "dur": 30},
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "tid": 2, "ts": 25, "dur": 30},
    ]
    with gzip.open(path, "wt", encoding="utf8") as stream:
        json.dump({"traceEvents": events}, stream)
    assert extract(path) == [{"tensor_ms": 0.05, "sync_ms": [0.03]}]


def test_archived_qsa_prefill_counts_keep_capture_boundaries():
    from pathlib import Path

    base = Path("experiments/qwen/data")
    original = json.loads((base / "nsys_prefill_sampling.json").read_text())
    candidate = json.loads((base / "nsys_prefill_candidate.json").read_text())
    for group in (0, 1):
        before = [r for r in original["runs"] if r["request_group"] == group][:5]
        after = [r for r in candidate["runs"] if r["request_group"] == group][:5]
        assert [x["stream_sync_count"] for x in before] == [15, 13, 13, 13, 13]
        assert [x["stream_sync_count"] for x in after] == [5, 3, 3, 3, 3]
    assert candidate["runs"][0]["run_on_cpu_ms"] is None
