"""Check same-thread scopes and process-scoped GPU correlations."""

import sqlite3

from review.qsa_toggle_trace import summarize


def test_toggle_trace_separates_baseline_copy_from_candidate_kernel(tmp_path):
    path = tmp_path / "trace.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE StringIds (id integer, value text);
            CREATE TABLE NVTX_EVENTS (start integer, end integer, globalTid integer, text text);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start integer, end integer, globalTid integer, correlationId integer, nameId integer);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid integer, correlationId integer, start integer, end integer, shortName integer);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (globalPid integer, correlationId integer, bytes integer);
            INSERT INTO StringIds VALUES (1, 'cudaMemcpyAsync'), (2, 'cudaStreamSynchronize'), (3, 'cudaLaunchKernel'), (4, 'cast_kernel');
            INSERT INTO NVTX_EVENTS VALUES (0, 20, 16777217, 'infrarig.qsa.baseline');
            INSERT INTO NVTX_EVENTS VALUES (30, 50, 16777217, 'infrarig.qsa.candidate');
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1, 3, 16777217, 4, 1);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (4, 12, 16777217, 5, 2);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (31, 34, 16777217, 6, 3);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (16777216, 6, 35, 39, 4);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (33554432, 6, 35, 39, 4);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (16777216, 4, 4);
        """)
    modes = summarize(path)["modes"]
    assert modes["baseline"]["cuda_calls"]["cudaStreamSynchronize"]["count"] == 1
    assert modes["baseline"]["memcpy_size_histogram"] == {"4": 1}
    assert modes["candidate"]["device_kernel_names"] == {"cast_kernel": 1}
    assert modes["candidate"]["device_kernel_total_ms"] == 4 / 1e6
