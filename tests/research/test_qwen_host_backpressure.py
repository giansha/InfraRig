"""Tests for Qwen4 non-hybrid batching alignment, host decomposition, and CommandRingBuffer."""

import pytest

from experiments.qwen import host_backpressure as hb
from experiments.qwen import sensitivity


def test_step_gpu_work_conservation_matches_v3_host0_exactly():
    zero_cfg = hb.HostBackpressureConfig(
        segments_per_prefill=1,
        queue_depth=1,
        sync_blocking=False,
        sched_fixed_ns=0,
        sched_per_seq_ns=0,
        prep_fixed_ns=0,
        prep_per_seq_ns=0,
        post_fixed_ns=0,
        post_per_seq_ns=0,
        eager_per_kernel_ns=5_000,
        kernels_per_step=242,
        graph_replay_ns=2_000,
        graph_max_seqs=2,
        graph_prefill=False,
    )
    for budget in (4096, 8192):
        ref = sensitivity.run("burst", budget, 2, structure="host0")
        got = hb.run_scenario(
            "burst",
            budget,
            2,
            allow_mixed_batch=True,
            policy="fcfs",
            host_mode="ring",
            config=zero_cfg,
        )
        assert got["wall_ms"] == pytest.approx(ref["wall_ms"], abs=1e-6)
        assert got["sync_wait_ns"] == 0
        assert got["ring_backpressure_ns"] == 0


def test_non_hybrid_matches_p0_serving_batch_contract():
    for budget, expected_steps in ((4096, (10, 11)), (8192, (6, 7))):
        got = hb.run_scenario(
            "burst",
            budget,
            2,
            allow_mixed_batch=False,
            policy="prefill_first",
            host_mode="ring",
        )
        assert got["mixed_steps"] == 0
        assert got["new_prefill_tokens"] == 40960
        assert got["prefill_steps"] in expected_steps

    for budget, expected_steps in ((4096, 32), (8192, 16)):
        got = hb.run_scenario(
            "long",
            budget,
            2,
            allow_mixed_batch=False,
            policy="prefill_first",
            host_mode="ring",
        )
        assert got["mixed_steps"] == 0
        assert got["prefill_steps"] == expected_steps
        assert got["new_prefill_tokens"] == 131072


def test_qsa_wait_shifting_conservation_and_queue_depth_bounds():
    sync_on = hb.run_scenario(
        "burst",
        4096,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        host_mode="ring",
        config=hb.HostBackpressureConfig(
            segments_per_prefill=10, queue_depth=2, sync_blocking=True
        ),
    )
    sync_off = hb.run_scenario(
        "burst",
        4096,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        host_mode="ring",
        config=hb.HostBackpressureConfig(
            segments_per_prefill=10, queue_depth=2, sync_blocking=False
        ),
    )
    assert sync_on["sync_wait_ns"] > 0
    assert sync_on["ring_backpressure_ns"] == 0
    assert sync_on["exposed_host_ns"] > 0

    assert sync_off["sync_wait_ns"] == 0
    assert sync_off["ring_backpressure_ns"] > 0
    assert sync_off["exposed_host_ns"] < sync_on["exposed_host_ns"]
    wall_drop_ns = (sync_on["wall_ms"] - sync_off["wall_ms"]) * 1e6
    exposed_drop_ns = sync_on["exposed_host_ns"] - sync_off["exposed_host_ns"]
    assert wall_drop_ns == pytest.approx(exposed_drop_ns, abs=1.0)
    assert wall_drop_ns < sync_on["sync_wait_ns"]

    d1 = hb.run_scenario(
        "burst",
        4096,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        host_mode="ring",
        config=hb.HostBackpressureConfig(
            segments_per_prefill=10, queue_depth=1, sync_blocking=False
        ),
    )
    d10 = hb.run_scenario(
        "burst",
        4096,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        host_mode="ring",
        config=hb.HostBackpressureConfig(
            segments_per_prefill=10, queue_depth=10, sync_blocking=False
        ),
    )
    assert d1["ring_backpressure_ns"] > d10["ring_backpressure_ns"] == 0


def test_heap_and_simpy_backend_equivalence():
    pytest.importorskip("simpy")
    cfg = hb.HostBackpressureConfig(segments_per_prefill=10, queue_depth=2, sync_blocking=False)
    heap = hb.run_scenario(
        "burst",
        4096,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        config=cfg,
        backend="heap",
    )
    simpy = hb.run_scenario(
        "burst",
        4096,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        config=cfg,
        backend="simpy",
    )
    assert heap == simpy


def test_study_eliminates_false_8192_host_bias_and_reports_honest_residual():
    out = hb.study()
    burst = out["loads"]["burst"]["variants"]
    legacy = burst["legacy_hybrid_15ms"]
    assert legacy["ratio_8192_to_4096"] < 0.96
    assert legacy["wall_4096_ms"] - legacy["wall_8192_ms"] > 90.0

    for key in ("nonhybrid_ring_sync_on_d4", "nonhybrid_ring_sync_off_d4"):
        ratio = burst[key]["ratio_8192_to_4096"]
        assert 0.97 <= ratio <= 1.03
        assert burst[key]["4096"]["mixed_steps"] == 0
        assert burst[key]["8192"]["mixed_steps"] == 0
