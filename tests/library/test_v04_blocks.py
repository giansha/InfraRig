"""TDD tests for v0.4 standard catalog blocks: expert_cache_op@1, batch_fork@1, spec_batcher@1."""

from __future__ import annotations

from fractions import Fraction
import pytest

from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, Workspace, describe, device, replay
from infrarig.library.blocks import (
    batch_fork,
    batch_join,
    curve_op,
    elementwise_op,
    expert_cache_op,
    gemm_op,
    request_source,
    serving_batcher,
    spec_batcher,
    spec_serving_batcher,
    step_finish,
)


def test_catalog_registers_v04_blocks_with_param_specs():
    catalog = describe()
    assert {"expert_cache_op@1", "batch_fork@1", "spec_batcher@1", "radix_prefix_cache@1"} <= set(
        catalog
    )
    assert len(catalog) == 62

    bf = catalog["batch_fork@1"]
    assert bf["layer"] == "operator"
    assert set(bf["inputs"]) == {"work"}
    assert set(bf["outputs"]) == {"next"}
    assert bf["outputs"]["next"]["fanout"] is True

    sb = catalog["spec_batcher@1"]
    assert sb["layer"] == "device"
    assert set(sb["inputs"]) == {"arrive", "draft_done", "step_done"}
    assert set(sb["outputs"]) == {"draft_dispatch", "dispatch", "completed"}
    assert "cache_req" not in sb["outputs"]
    assert "cache_res" not in sb["inputs"]

    ec = catalog["expert_cache_op@1"]
    assert ec["layer"] == "operator"
    assert set(ec["requires"]) == {"link"}
    assert "cache_slots" in ec["param_specs"]
    assert "prefill_hit_bps" in ec["param_specs"]


def test_batch_fork_fans_out_parallel_branches_with_simpy_parity():
    w = Workspace(stages=["compute", "transfer"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    h2d = w.flow("h2d", "B/ns", 10)
    kv = w.pool("kv", "page", 32)
    src = w.add("src", request_source())
    sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=2), scope="gpu0")
    fork = w.add("fork", batch_fork(), scope="gpu0")
    branch_a = w.add(
        "branch_a",
        elementwise_op(dev.memory(), bytes_per_token=1000, layers=1, stage="compute"),
        scope="gpu0",
    )
    branch_b = w.add(
        "branch_b",
        expert_cache_op(
            h2d,
            num_experts=8,
            top_k=2,
            cache_slots=4,
            expert_weight_bytes=500,
            layers=1,
            stage="transfer",
        ),
        scope="gpu0",
    )
    join = w.add("join", batch_join(branches=2), scope="gpu0")
    fin = w.add("fin", step_finish(branches=1), scope="gpu0")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["dispatch"], fork["work"])
    w.connect(fork["next"], branch_a["work"])
    w.connect(fork["next"], branch_b["work"])
    w.connect(branch_a["next"], join["work"])
    w.connect(branch_b["next"], join["work"])
    w.connect(join["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.connect(sched["completed"], src["done"])
    w.send(0, src["arrive"], ["r1", 4, 2, "", 16, 0])

    model = w.compile()
    rep_heap = replay(model, scheduler=HeapScheduler)
    rep_simpy = replay(model, scheduler=SimPyScheduler)
    assert rep_heap["simulation_end_ns"] == rep_simpy["simulation_end_ns"]
    assert rep_heap["actor_reports"]["branch_b"] == rep_simpy["actor_reports"]["branch_b"]


def test_spec_batcher_runs_without_prefix_cache_wiring():
    def build_model(via_flag: bool):
        w = Workspace(stages=["draft", "verify"])
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 64)
        src = w.add("src", request_source())
        if via_flag:
            sched = w.add(
                "sched",
                spec_serving_batcher(
                    kv,
                    max_num_batched_tokens=64,
                    max_num_seqs=2,
                    page_size=16,
                    spec_draft_tokens=3,
                    spec_draft_steps=1,
                    spec_accept_weights=[0, 0, 1, 0],  # always accept 3 tokens/step
                    use_cache=False,
                ),
                scope="gpu0",
            )
        else:
            sched = w.add(
                "sched",
                spec_batcher(
                    kv,
                    max_num_batched_tokens=64,
                    max_num_seqs=2,
                    page_size=16,
                    spec_draft_tokens=3,
                    spec_draft_steps=1,
                    spec_accept_weights=[0, 0, 1, 0],
                ),
                scope="gpu0",
            )
        draft_op = w.add("draft", curve_op(dev.compute(), ref_compute_rate=100, base_ns=15, stage="draft"), scope="gpu0")
        verify_op = w.add("verify", curve_op(dev.compute(), ref_compute_rate=100, base_ns=40, stage="verify"), scope="gpu0")

        w.connect(src["send"], sched["arrive"])
        w.connect(sched["draft_dispatch"], draft_op["work"])
        w.connect(draft_op["done"], sched["draft_done"])
        w.connect(sched["dispatch"], verify_op["work"])
        w.connect(verify_op["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        w.send(0, src["arrive"], ["r1", 16, 10, "", 32, 0])
        return w.compile()

    m1 = build_model(via_flag=True)
    m2 = build_model(via_flag=False)
    assert m1.sha256 == m2.sha256

    rep_heap = replay(m1, scheduler=HeapScheduler)
    rep_simpy = replay(m1, scheduler=SimPyScheduler)
    assert rep_heap["simulation_end_ns"] == rep_simpy["simulation_end_ns"]
    srep = rep_heap["actor_reports"]["sched"]
    assert srep["spec_draft_passes"] == 3
    assert srep["avg_accept_length"] == Fraction(3)
    assert srep["requests"]["r1"]["generated_tokens"] == 10


def test_expert_cache_op_resident_offload_skew_override_and_bandwidth_cliff():
    def run_case(
        *,
        cache_slots: int,
        link_rate: str | int = 10,
        routing_skew_bps: int = 0,
        prefill_hit_bps: int | None = None,
        decode_hit_bps: int | None = None,
        miss_overhead_ns: int = 0,
        spec_draft_tokens: int = 0,
    ):
        w = Workspace(stages=["transfer"])
        h2d = w.flow("h2d", "B/ns", link_rate)
        kv = w.pool("kv", "page", 64)
        src = w.add("src", request_source())
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=64,
                max_num_seqs=1,
                page_size=16,
                spec_draft_tokens=spec_draft_tokens,
                spec_accept_weights=([0] * spec_draft_tokens + [1]) if spec_draft_tokens else (),
            ),
            scope="gpu0",
        )
        ec = w.add(
            "ec",
            expert_cache_op(
                h2d,
                num_experts=512,
                top_k=22,
                cache_slots=cache_slots,
                expert_weight_bytes=3_096_576,
                layers=40,
                routing_skew_bps=routing_skew_bps,
                prefill_hit_bps=prefill_hit_bps,
                decode_hit_bps=decode_hit_bps,
                miss_overhead_ns=miss_overhead_ns,
                stage="transfer",
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(branches=1), scope="gpu0")
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], ec["work"])
        w.connect(ec["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        w.send(0, src["arrive"], ["r1", 16, 4, "", 32, 0])
        m = w.compile()
        return replay(m, scheduler=HeapScheduler), replay(m, scheduler=SimPyScheduler)

    # 1. Fully resident (cache_slots == num_experts): 0 misses, 0 ns!
    res_h, res_s = run_case(cache_slots=512)
    assert res_h["simulation_end_ns"] == 0
    assert res_s["simulation_end_ns"] == 0
    assert res_h["actor_reports"]["ec"]["total_expert_misses"] == Fraction(0)
    assert res_h["actor_reports"]["ec"]["effective_hit_rate"] == Fraction(1)

    # 2. Pure offload (cache_slots == 0): 0% hit rate
    off_h, _ = run_case(cache_slots=0, link_rate=26)
    assert off_h["actor_reports"]["ec"]["effective_hit_rate"] == Fraction(0)
    assert off_h["actor_reports"]["ec"]["total_h2d_bytes"] > 0

    # 3. Host-RAM pinning bandwidth cliff (26 B/ns -> 13/10 B/ns = exact 20x slowdown!)
    fast_h, _ = run_case(cache_slots=176, link_rate=26, routing_skew_bps=6000)
    slow_h, slow_s = run_case(cache_slots=176, link_rate="13/10", routing_skew_bps=6000)
    assert slow_h["simulation_end_ns"] == slow_s["simulation_end_ns"]
    assert slow_h["simulation_end_ns"] == 20 * fast_h["simulation_end_ns"]

    # 4. Explicit prefill/decode hit-rate overrides + per-miss staging overhead
    ov_h, ov_s = run_case(
        cache_slots=176,
        link_rate=10,
        prefill_hit_bps=5000,
        decode_hit_bps=8500,
        miss_overhead_ns=100,
    )
    assert ov_h["simulation_end_ns"] == ov_s["simulation_end_ns"]
    assert Fraction(5, 10) < ov_h["actor_reports"]["ec"]["effective_hit_rate"] < Fraction(85, 100)
    assert ov_h["simulation_end_ns"] > ov_h["actor_reports"]["ec"]["total_h2d_bytes"] / 10

    # 5. Coupon-collector speculative miss amplification (spec_draft_tokens=3 lowers hit rate)
    no_spec, _ = run_case(cache_slots=176, link_rate=26, routing_skew_bps=7000, spec_draft_tokens=0)
    with_spec, _ = run_case(cache_slots=176, link_rate=26, routing_skew_bps=7000, spec_draft_tokens=3)
    assert with_spec["actor_reports"]["ec"]["effective_hit_rate"] <= no_spec["actor_reports"]["ec"]["effective_hit_rate"]
