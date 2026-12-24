"""Unit and zero-code JSON replay tests for standard block ``command_ring_buffer@1``."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from infrarig import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import Workspace, blocks, components, replay


def _build_pure_json_workspace(
    *,
    queue_depth: int = 2,
    segments_per_prefill: int = 4,
    sync_blocking: bool = False,
    sched_fixed_ns: int = 1_000,
    prep_fixed_ns: int = 400,
    launch_kernels: int = 4,
    eager_per_kernel_ns: int = 100,
    post_fixed_ns: int = 200,
) -> Model:
    """Build a 100% standard-library zero-code Model JSON with command_ring_buffer -> gemm_op."""
    w = Workspace(metadata={"scenario": "cmd_ring_pure_json"})
    compute = w.flow("compute", capacity=209_500, unit="FLOP/ns")
    memory = w.flow("memory", capacity=1_792, unit="B/ns")
    kv_pool = w.pool("kv_pool", capacity=64, unit="page")
    cmd_ring = w.pool("cmd_ring", capacity=queue_depth, unit="slot")

    sched = w.add(
        "sched",
        blocks.serving_batcher(
            kv_pool,
            max_num_batched_tokens=256,
            max_num_seqs=2,
            page_size=16,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=False,
        ),
    )
    ring = w.add(
        "ring",
        blocks.command_ring_buffer(
            cmd_ring,
            segments_per_prefill=segments_per_prefill,
            segments_per_decode=1,
            sync_blocking=sync_blocking,
            sched_fixed_ns=sched_fixed_ns,
            prep_fixed_ns=prep_fixed_ns,
            post_fixed_ns=post_fixed_ns,
            kernels_per_step=launch_kernels,
            eager_per_kernel_ns=eager_per_kernel_ns,
            graph_max_seqs=2,
            graph_replay_ns=50,
            graph_prefill=False,
        ),
    )
    gemm = w.add(
        "seg_gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=1,
            in_features=2048,
            out_features=4096,
            matrices=2,
        ),
    )
    fin = w.add("seg_finish", blocks.step_finish(branches=1))
    client = w.add("client", blocks.request_source())

    w.connect(client["send"], sched["arrive"])
    w.connect(sched["completed"], client["done"])
    w.connect(sched["dispatch"], ring["work"])
    w.connect(ring["issue"], gemm["work"])
    w.connect(gemm["next"], fin["work"])
    w.connect(fin["done"], ring["segment_done"])
    w.connect(ring["done"], sched["step_done"])

    w.send(0, client["arrive"], ["r0", 256, 2, "", 64, 0])
    return w.compile()


def test_command_ring_buffer_pure_json_replay_and_wait_shifting():
    m_sync = _build_pure_json_workspace(queue_depth=2, segments_per_prefill=4, sync_blocking=True)
    m_async = _build_pure_json_workspace(queue_depth=2, segments_per_prefill=4, sync_blocking=False)

    # Round-trip through pure JSON string to guarantee zero-code replayability.
    rep_sync = replay(Model(json.loads(json.dumps(m_sync.document))))
    rep_async = replay(Model(json.loads(json.dumps(m_async.document))))

    r_sync = rep_sync["actor_reports"]["ring"]
    r_async = rep_async["actor_reports"]["ring"]

    # GPU work is strictly conserved across sync_blocking toggle.
    assert r_sync["total_gpu_ns"] == r_async["total_gpu_ns"]
    assert r_sync["prefill_steps"] == 1
    assert r_sync["decode_steps"] == 1
    assert r_sync["mixed_steps"] == 0

    # Sync-on blocks Host at inter-segment barriers (sync_wait_ns > 0, ring_backpressure_ns == 0).
    assert r_sync["sync_wait_ns"] > 0
    assert r_sync["ring_backpressure_ns"] == 0
    assert r_sync["peak_ring_occupancy"] == 1

    # Sync-off eliminates sync_wait_ns, shifts wait to ring_backpressure_ns (depth=2 < K=4),
    # and eliminates (K - 1) = 3 inter-segment host bubbles of (400 + 400)/4 = 200 ns each.
    assert r_async["sync_wait_ns"] == 0
    assert r_async["ring_backpressure_ns"] > 0
    assert r_async["peak_ring_occupancy"] == 2
    assert r_sync["exposed_host_ns"] - r_async["exposed_host_ns"] == Fraction(600)


def test_command_ring_buffer_heap_and_simpy_equivalence():
    pytest.importorskip("simpy")
    model = _build_pure_json_workspace(queue_depth=2, segments_per_prefill=4, sync_blocking=False)
    reg = components()
    res_heap = model.build(reg, scheduler=HeapScheduler).run()
    res_simpy = model.build(reg, scheduler=SimPyScheduler).run()
    assert res_heap.reason == "Completed"
    assert res_simpy.reason == "Completed"
    assert res_heap.now == res_simpy.now
    assert res_heap.states["ring"] == res_simpy.states["ring"]


def test_command_ring_buffer_cli_and_validation():
    raw = subprocess.check_output(
        [sys.executable, "-m", "infrarig.library", "command_ring_buffer@1"], text=True
    )
    doc = json.loads(raw)
    assert list(doc) == ["command_ring_buffer@1"]
    assert doc["command_ring_buffer@1"]["layer"] == "execution"
    assert "sync_blocking" in doc["command_ring_buffer@1"]["param_specs"]

    bad_model = _build_pure_json_workspace()
    bad_doc = bad_model.document
    bad_doc["components"]["ring"]["params"]["segments_per_prefill"] = 0
    with pytest.raises(ValueError, match="invalid command_ring_buffer parameters"):
        Model(bad_doc).build(components())
