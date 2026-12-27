"""Tests for v0.4.2 M4.2-1: 6/7-tuple batch@1, exact mixed-batch attention, watermarks, and swap."""

from __future__ import annotations

from fractions import Fraction

import pytest

from infrarig.assembly import ComponentType, Port
from infrarig.components.device.batching import validate_batch
from infrarig.core.events import Emit, Message
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, Workspace, device, replay
from infrarig.library.workspace import Block
from infrarig.library.blocks import (
    attention_op,
    cached_serving_batcher,
    command_ring_buffer,
    continuous_batcher,
    curve_op,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    launch_overhead_op,
    linear_attn_op,
    radix_prefix_cache,
    request_source,
    serving_batcher,
    spec_batcher,
    spec_serving_batcher,
    step_finish,
    tiered_cache,
)


def _gqa_block(compute, memory, **kwargs):
    blk = gqa_attention_op(compute, memory, **{k: v for k, v in kwargs.items() if k not in ("multi_req_prefill_mode", "sector_bytes")})
    params = dict(blk.params)
    if "multi_req_prefill_mode" in kwargs and kwargs["multi_req_prefill_mode"] != "aggregate":
        params["multi_req_prefill_mode"] = kwargs["multi_req_prefill_mode"]
    if "sector_bytes" in kwargs and kwargs["sector_bytes"] != 0:
        params["sector_bytes"] = kwargs["sector_bytes"]
    return Block(blk.kind, params, blk.bind)


def _attn_block(compute, memory, **kwargs):
    blk = attention_op(compute, memory, **{k: v for k, v in kwargs.items() if k != "multi_req_prefill_mode"})
    params = dict(blk.params)
    if "multi_req_prefill_mode" in kwargs and kwargs["multi_req_prefill_mode"] != "aggregate":
        params["multi_req_prefill_mode"] = kwargs["multi_req_prefill_mode"]
    return Block(blk.kind, params, blk.bind)


def _batch_feeder():
    def build(ctx):
        def react(state, event, view):
            done = dict(state or {})
            if isinstance(event, Message) and event.port == "arrive":
                return done, (Emit("dispatch", event.payload),)
            if isinstance(event, Message) and event.port == "step_done":
                bid, status = event.payload
                done[bid] = status
                return done, ()
            raise RuntimeError(f"unexpected batch_feeder event {event!r}")

        return react

    unit = "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens"
    return ComponentType(
        build,
        {
            "arrive": Port("batch@1", unit, external=True, validate=validate_batch),
            "step_done": Port("step_done@1", "batch_id,status"),
        },
        {"dispatch": Port("batch@1", unit, validate=validate_batch)},
        {},
        (),
        finish=lambda state, params: {"done": dict(state or {})},
    )


def _gpu(compute: int = 1_000, memory: int = 1_000):
    return GPU(compute=compute, memory=memory)


def test_validate_batch_accepts_6_and_7_tuples_and_rejects_invalid_slices():
    validate_batch(("b0", 4, 0, 0, 1, 4))
    validate_batch(("b1", 0, 2, 0, 2, 64, ()))
    validate_batch(("b2", 0, 2, 0, 2, 64, []))
    validate_batch(("b3", 8192, 0, 131072, 2, 139264, ((2048, 131072), (6144, 0))))
    validate_batch(("b4", 8192, 0, 131072, 2, 139264, [[2048, 131072], [6144, 0]]))

    for bad in (
        ("b5", 4, 0, 0, 1, 4, "bad"),
        ("b6", 4, 0, 0, 1, 4, ((0, 0), (4, 0))),  # p_i must be >= 1
        ("b7", 4, 0, 0, 1, 4, ((4, -1),)),  # c_i must be >= 0
        ("b8", 4, 0, 0, 1, 4, ((True, 0), (3, 0))),  # bool rejected
        ("b9", 4, 0, 0, 1, 4, ((2, 0), (1, 0))),  # p sum mismatch
        ("b10", 4, 0, 2, 1, 6, ((4, 1),)),  # c sum mismatch
        ("b11", 4, 0, 0, 1, 4, ((4, 0, 0),)),  # wrong tuple length
        ("b12", 0, 2, 0, 2, 64, ((1, 0),)),  # non-empty slices when prefill == 0
    ):
        with pytest.raises(ValueError):
            validate_batch(bad)


def test_default_block_params_omit_v042_optional_keys_for_hash_invariance():
    for blk in (
        continuous_batcher("kv", max_num_batched_tokens=64, max_num_seqs=4),
        serving_batcher("kv", max_num_batched_tokens=64, max_num_seqs=4),
        cached_serving_batcher("kv", max_num_batched_tokens=64, max_num_seqs=4),
        spec_batcher("kv", max_num_batched_tokens=64, max_num_seqs=4),
        spec_serving_batcher("kv", max_num_batched_tokens=64, max_num_seqs=4),
    ):
        assert "watermark_pages" not in blk.params
        assert "emit_prefill_slices" not in blk.params
        assert "preemption_mode" not in blk.params
        assert blk.params["preemption"] == "recompute"

    # Non-default values are emitted explicitly.
    non_def = cached_serving_batcher(
        "kv",
        max_num_batched_tokens=64,
        max_num_seqs=4,
        watermark_pages=3,
        emit_prefill_slices=True,
        preemption_mode="swap",
    )
    assert non_def.params["watermark_pages"] == 3
    assert non_def.params["emit_prefill_slices"] is True
    assert non_def.params["preemption"] == "swap"
    assert "preemption_mode" not in non_def.params


def test_two_4k_concurrent_prefill_exact_quadratic_pairs_and_balanced_mode():
    # Single concurrent batch carrying two 4096-token cold prefills:
    # - Aggregate formula wrongly computes 8192*8193/2 = 33,558,528 pairs (~2x overcount).
    # - Balanced mode or 7-tuple ((4096, 0), (4096, 0)) computes 2 * 4096*4097/2 = 16,781,312 pairs.
    batch_6 = ("b_2x4k", 8192, 0, 0, 2, 8192)
    batch_7 = ("b_2x4k", 8192, 0, 0, 2, 8192, ((4096, 0), (4096, 0)))

    def run_gqa(batch, *, mode: str):
        w = Workspace(extra={"batch_feeder@1": _batch_feeder()})
        dev = w.add("gpu0", device(_gpu(compute=1_000_000, memory=10**12)))
        src = w.add("src", Block("batch_feeder@1", {}, {}), scope="client")
        gqa = w.add(
            "gqa",
            _gqa_block(
                dev.compute("attention"),
                dev.memory(),
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=64,
                layers=1,
                mfu_bps=10_000,
                mbu_bps=10_000,
                multi_req_prefill_mode=mode,
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(src["dispatch"], gqa["work"])
        w.connect(gqa["next"], fin["work"])
        w.connect(fin["done"], src["step_done"])
        w.send(0, src["arrive"], batch)
        return w.run()["by_scope"]["gpu0"]["busy_ns"]["gqa_attention"]

    agg_ns = run_gqa(batch_6, mode="aggregate")
    bal_ns = run_gqa(batch_6, mode="balanced")
    exact_ns = run_gqa(batch_7, mode="aggregate")

    # Exact ratio: (8192 * 8193) / (2 * 4096 * 4097) = 8193 / 4097
    assert bal_ns == exact_ns
    assert agg_ns / exact_ns == Fraction(8193, 4097)

    # Same 2x fix on coarse attention_op.
    def run_coarse(batch, *, mode: str):
        w = Workspace(extra={"batch_feeder@1": _batch_feeder()})
        dev = w.add("gpu0", device(_gpu(compute=1, memory=10**12)))
        src = w.add("src", Block("batch_feeder@1", {}, {}), scope="client")
        op = w.add(
            "op",
            _attn_block(
                dev.compute("attention"),
                dev.memory(),
                flops_per_token=0,
                attention_flops_per_kv_token=1,
                weight_bytes=0,
                kv_bytes_per_token=0,
                multi_req_prefill_mode=mode,
            ),
            scope="gpu0",
        )
        w.connect(src["dispatch"], op["work"])
        w.connect(op["done"], src["step_done"])
        w.send(0, src["arrive"], batch)
        return w.run()["by_scope"]["gpu0"]["busy_ns"]["attention"]

    assert run_coarse(batch_6, mode="aggregate") == 33_558_528
    assert run_coarse(batch_6, mode="balanced") == 16_781_312
    assert run_coarse(batch_7, mode="aggregate") == 16_781_312


def test_heterogeneous_7tuple_slices_survive_command_ring_launch_and_all_ops():
    # Heterogeneous prefill batch: (128K cached + 2K new) and (0 cached + 6K new).
    # Exact causal pairs = (2048*131072 + 2048*2049/2) + (6144*6145/2) = 289,411,072.
    # Aggregate pairs    = 8192*131072 + 8192*8193/2 = 1,107,300,352.
    slices = ((2048, 131072), (6144, 0))
    batch_7 = ("het1", 8192, 0, 131072, 2, 139264, slices)

    w = Workspace(extra={"batch_feeder@1": _batch_feeder()})
    dev = w.add("gpu0", device(_gpu(compute=1, memory=10**12)))
    ring_pool = w.pool("cmd_ring", "slot", 4)
    src = w.add("src", Block("batch_feeder@1", {}, {}), scope="client")
    ring = w.add(
        "ring",
        command_ring_buffer(
            ring_pool,
            segments_per_prefill=2,
            segments_per_decode=1,
            sync_blocking=False,
        ),
        scope="gpu0",
    )
    launch = w.add(
        "launch",
        launch_overhead_op(
            kernels_per_step=1,
            eager_per_kernel_ns=0,
            graph_replay_ns=0,
            graph_max_tokens=0,
            graph_prefill=False,
            fixed_host_ns=0,
        ),
        scope="gpu0",
    )
    gemm = w.add(
        "gemm",
        gemm_op(
            dev.compute("compute"),
            dev.memory(),
            in_features=4,
            out_features=4,
            layers=1,
            matrices=1,
            weight_bits=16,
            act_bits=16,
            precision_mult=1,
            mfu_bps=10_000,
            mbu_bps=10_000,
        ),
        scope="gpu0",
    )
    ew = w.add(
        "ew",
        elementwise_op(dev.memory(), bytes_per_token=16, layers=1, mbu_bps=10_000),
        scope="gpu0",
    )
    lin = w.add(
        "lin",
        linear_attn_op(
            dev.compute("compute"),
            dev.memory(),
            num_k_heads=1,
            num_v_heads=1,
            key_head_dim=4,
            value_head_dim=4,
            layers=1,
            chunk_size=16,
            state_bits=16,
            act_bits=16,
            conv_kernel=2,
            precision_mult=1,
            mfu_bps=10_000,
            mbu_bps=10_000,
        ),
        scope="gpu0",
    )
    gqa = w.add(
        "gqa",
        gqa_attention_op(
            dev.compute("attention"),
            dev.memory(),
            num_q_heads=1,
            num_kv_heads=1,
            head_dim=1,
            layers=1,
            qk_precision_mult=2,
            pv_precision_mult=2,
            mfu_bps=10_000,
            mbu_bps=10_000,
        ),
        scope="gpu0",
    )
    crv = w.add(
        "crv",
        curve_op(dev.compute("compute"), ref_compute_rate=1, base_ns=1),
        scope="gpu0",
    )
    w.connect(src["dispatch"], ring["work"])
    w.connect(ring["issue"], launch["work"])
    w.connect(launch["next"], gemm["work"])
    w.connect(gemm["next"], ew["work"])
    w.connect(ew["next"], lin["work"])
    w.connect(lin["next"], gqa["work"])
    w.connect(gqa["next"], crv["work"])
    w.connect(crv["done"], ring["segment_done"])
    w.connect(ring["done"], src["step_done"])
    w.send(0, src["arrive"], batch_7)

    out = w.run()
    # 2 segments * (2 * 1 * 1 * (1/2 + 1/2) * 289,411,072) / 1 = 4 * 289,411,072
    expected_pairs = (2048 * 131072 + 2048 * 2049 // 2) + (6144 * 6145 // 2)
    assert expected_pairs == 289_411_072
    assert out["by_scope"]["gpu0"]["busy_ns"]["gqa_attention"] == 2 * (2 * expected_pairs)


def test_gqa_sector_bytes_amplifies_sparse_kv_reads_only():
    # tok_kv_b = 2 * 1 * 32 * 1 = 64 B (FP8 K+V, hkv=1, dh=32).
    # With sector_bytes=128 and kv_budget>0: sector_factor = ceil(64/128)*128/64 = 2.
    def run_sparse(*, kv_budget: int, sector_bytes: int):
        w = Workspace()
        dev = w.add("gpu0", device(_gpu(compute=10**12, memory=1)))
        kv = w.pool("kv", "page", 256)
        sched = w.add(
            "sched",
            continuous_batcher(kv, max_num_batched_tokens=64, max_num_seqs=2, page_size=16),
            scope="gpu0",
        )
        gqa = w.add(
            "gqa",
            _gqa_block(
                dev.compute("attention"),
                dev.memory(),
                num_q_heads=2,
                num_kv_heads=1,
                head_dim=32,
                layers=1,
                kv_bits=8,
                act_bits=8,
                kv_budget=kv_budget,
                sector_bytes=sector_bytes,
                mfu_bps=10_000,
                mbu_bps=10_000,
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(sched["dispatch"], gqa["work"])
        w.connect(gqa["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, sched["arrive"], ["r0", 64, 1, "", 64, 0])
        return w.run()["by_scope"]["gpu0"]["busy_ns"]["gqa_attention"]

    # Dense (kv_budget=0): sector_bytes has no effect.
    assert run_sparse(kv_budget=0, sector_bytes=0) == run_sparse(kv_budget=0, sector_bytes=128)
    # Sparse (kv_budget=16): kv_read_bytes doubles from 16*64=1024 to 2048 (+1024 ns at memory=1).
    base = run_sparse(kv_budget=16, sector_bytes=0)
    amp = run_sparse(kv_budget=16, sector_bytes=128)
    assert amp - base == 1024


def test_watermark_pages_blocks_waiting_admissions_but_allows_running_reserve():
    # kv_pool=10 pages, page_size=16, watermark_pages=3.
    # r1: prompt=64 (4 pages), max_new=34 -> grows up to 97 tokens = 7 pages (leaves free=3),
    #     then 98 tokens -> 7 pages; let's make r1 grow to 8 pages (free=2 < watermark=3).
    # r2 arrives at t=1 with prompt=64 (needs 4 pages). While r1 holds 4 pages (free=6),
    # admitting r2 would leave free=6-4=2 < watermark_pages=3!
    # So r2 MUST wait until r1 finishes, while r1 allocates freely into the reserve with 0 preemptions!
    w = Workspace()
    dev = w.add("gpu0", device(_gpu(compute=100, memory=100)))
    kv = w.pool("kv", "page", 10)
    sched = w.add(
        "sched",
        continuous_batcher(
            kv,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            page_size=16,
            watermark_pages=3,
        ),
        scope="gpu0",
    )
    op = w.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=10), scope="gpu0")
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.send(0, sched["arrive"], ["r1", 64, 50, "", 16, 0])  # max kv = 113 -> 8 pages
    w.send(1, sched["arrive"], ["r2", 64, 2, "", 16, 0])  # needs 4 pages

    rep = w.run()["actor_reports"]["sched"]
    assert rep["preemptions"] == 0
    assert rep["requests"]["r2"]["first_token_ns"] > rep["requests"]["r1"]["completed_ns"]

    # watermark_pages >= kv_pool capacity must raise RuntimeError on arrival dispatch.
    w_bad = Workspace()
    dev_bad = w_bad.add("gpu0", device(_gpu()))
    kv_bad = w_bad.pool("kv", "page", 4)
    sched_bad = w_bad.add(
        "sched",
        continuous_batcher(
            kv_bad,
            max_num_batched_tokens=64,
            max_num_seqs=2,
            page_size=16,
            watermark_pages=4,
        ),
        scope="gpu0",
    )
    op_bad = w_bad.add("op", curve_op(dev_bad.compute(), ref_compute_rate=1000, base_ns=10), scope="gpu0")
    w_bad.connect(sched_bad["dispatch"], op_bad["work"])
    w_bad.connect(op_bad["done"], sched_bad["step_done"])
    w_bad.send(0, sched_bad["arrive"], ["r0", 16, 1, "", 16, 0])
    with pytest.raises(RuntimeError, match="watermark_pages"):
        w_bad.run()


def test_swap_rejected_on_uncached_batchers():
    for builder in (continuous_batcher, serving_batcher, spec_batcher):
        w = Workspace()
        dev = w.add("gpu0", device(_gpu()))
        kv = w.pool("kv", "page", 8)
        sched = w.add(
            "sched",
            builder(kv, max_num_batched_tokens=32, max_num_seqs=2, preemption="swap"),
            scope="gpu0",
        )
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=1000, base_ns=10), scope="gpu0")
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        if builder is serving_batcher or builder is spec_batcher:
            src = w.add("src", request_source())
            w.connect(src["send"], sched["arrive"])
            w.connect(sched["completed"], src["done"])
        if builder is spec_batcher:
            dop = w.add("dop", curve_op(dev.compute(), ref_compute_rate=1000, base_ns=5), scope="gpu0")
            w.connect(sched["draft_dispatch"], dop["work"])
            w.connect(dop["done"], sched["draft_done"])
        with pytest.raises(ValueError, match="swap"):
            w.compile()

    # Alias preemption_mode="swap" also rejected on uncached batchers.
    w = Workspace()
    dev = w.add("gpu0", device(_gpu()))
    kv = w.pool("kv", "page", 8)
    sched = w.add(
        "sched",
        continuous_batcher(kv, max_num_batched_tokens=32, max_num_seqs=2, preemption_mode="swap"),
        scope="gpu0",
    )
    op = w.add("op", curve_op(dev.compute(), ref_compute_rate=1000, base_ns=10), scope="gpu0")
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    with pytest.raises(ValueError, match="swap"):
        w.compile()


def _swap_vs_recompute_ws(
    *,
    cache_kind: str,
    preemption: str,
    write_policy: str = "write_back",
    l1_pages: int = 8,
    l2_pages: int = 64,
    page_size: int = 16,
    shared_prefix: str = "",
    prefill_ns_per_tok: int = 1_000,
    link_bw: int = 1_000,
    r1_prompt: int = 60,
    r1_gen: int = 25,
    r2_prompt: int = 60,
    r2_gen: int = 10,
):
    w = Workspace(
        stages=["compute", "restore_setup", "restore", "evict_setup", "writeback", "write_through"],
        overlap=["restore", "write_through"],
    )
    dev = w.add("gpu0", device(_gpu(compute=100, memory=100)))
    l1 = w.pool("kv_pool", "page", l1_pages)
    l2 = w.pool("l2_pool", "page", l2_pages)
    h2d = w.flow("h2d", "B/ns", link_bw)
    d2h = w.flow("d2h", "B/ns", link_bw)
    src = w.add("src", request_source())
    cache_builder = tiered_cache if cache_kind == "tiered" else radix_prefix_cache
    cache = w.add(
        "cache",
        cache_builder(l1, l2, h2d, evict_link=d2h, write_policy=write_policy),
        scope="gpu0",
    )
    sched = w.add(
        "sched",
        cached_serving_batcher(
            l1,
            max_num_batched_tokens=256,
            max_num_seqs=4,
            page_size=page_size,
            preemption=preemption,
        ),
        scope="gpu0",
    )
    op = w.add(
        "op",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            prefill_points=[[1, prefill_ns_per_tok]],
            decode_points=[[1, 10]],
            stage="compute",
        ),
        scope="gpu0",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.send(0, src["arrive"], ["r1", r1_prompt, r1_gen, shared_prefix, 16, 0])
    w.send(0, src["arrive"], ["r2", r2_prompt, r2_gen, shared_prefix, 16, 0])
    return w


@pytest.mark.parametrize("cache_kind", ["tiered", "radix"])
def test_swap_preemption_beats_recompute_and_matches_heap_simpy(cache_kind: str):
    model_recomp = _swap_vs_recompute_ws(cache_kind=cache_kind, preemption="recompute").compile()
    model_swap = _swap_vs_recompute_ws(cache_kind=cache_kind, preemption="swap").compile()

    out_recomp = replay(model_recomp, scheduler=HeapScheduler)
    out_swap_h = replay(model_swap, scheduler=HeapScheduler)
    out_swap_s = replay(model_swap, scheduler=SimPyScheduler)

    assert out_swap_h["simulation_end_ns"] == out_swap_s["simulation_end_ns"]
    assert out_swap_h["actor_reports"]["sched"] == out_swap_s["actor_reports"]["sched"]

    rep_recomp = out_recomp["actor_reports"]["sched"]
    rep_swap = out_swap_h["actor_reports"]["sched"]

    assert rep_recomp["preemptions"] == 1
    assert rep_recomp["recomputed_tokens"] == 63
    assert rep_recomp["swapped_out_reqs"] == 0
    assert rep_recomp["swapped_tokens"] == 0

    assert rep_swap["preemptions"] == 1
    assert rep_swap["swapped_out_reqs"] == 1
    # 63 computed tokens: 3 full pages (48 tokens) swapped + 15 sub-page tail tokens recomputed.
    assert rep_swap["swapped_tokens"] == 48
    assert rep_swap["recomputed_tokens"] == 15
    assert out_swap_h["actor_reports"]["cache"]["writebacks"] >= 1
    assert out_swap_h["actor_reports"]["cache"]["l2_restores"] >= 1
    # Fast swap over link avoids recomputing the 48 swapped tokens.
    assert out_swap_h["simulation_end_ns"] < out_recomp["simulation_end_ns"] * Fraction(3, 4)


def test_swap_with_shared_pinned_prefix_and_l2_eviction_fallback():
    # Step A: pre-populate shared prefix "sys/p" (2 pages = 32 tokens).
    # Then two requests sharing "sys/p" run concurrently on unified l1_pool=kv_pool=6 pages:
    # r1 (prompt=64, gen=34 -> 4 pages total: 2 shared + 2 private initially, grows to 4 private -> 6 total)
    # r2 (prompt=64, gen=3  -> 4 pages total: 2 shared + 2 private)
    # Swap-out of r2 must swap ONLY its 2 private full pages (32 tokens), NOT the 2 shared pages!
    w = Workspace(
        stages=["compute", "restore_setup", "restore", "evict_setup", "writeback", "write_through"],
        overlap=["restore", "write_through"],
    )
    dev = w.add("gpu0", device(_gpu(compute=100, memory=100)))
    l1 = w.pool("kv_pool", "page", 6)
    l2 = w.pool("l2_pool", "page", 64)
    h2d = w.flow("h2d", "B/ns", 1_000)
    d2h = w.flow("d2h", "B/ns", 1_000)
    src = w.add("src", request_source())
    cache = w.add(
        "cache",
        radix_prefix_cache(l1, l2, h2d, evict_link=d2h, write_policy="write_back"),
        scope="gpu0",
    )
    sched = w.add(
        "sched",
        cached_serving_batcher(
            l1,
            max_num_batched_tokens=256,
            max_num_seqs=4,
            page_size=16,
            preemption="swap",
        ),
        scope="gpu0",
    )
    op = w.add(
        "op",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            prefill_points=[[1, 100]],
            decode_points=[[1, 10]],
            stage="compute",
        ),
        scope="gpu0",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    # Warm shared prefix of 32 tokens (2 pages) and let it complete before r1/r2 arrive.
    # Branching keys "sys/p/r1" and "sys/p/r2" keep shared parent "sys/p" at 2 pages.
    w.send(0, src["arrive"], ["warm", 32, 1, "sys/p", 16, 0])
    w.send(10_000, src["arrive"], ["r1", 60, 10, "sys/p/r1", 16, 0])
    w.send(10_000, src["arrive"], ["r2", 60, 10, "sys/p/r2", 16, 0])
    out = w.run()
    rep = out["actor_reports"]["sched"]
    assert rep["preemptions"] == 1
    assert rep["swapped_out_reqs"] == 1
    # Only private full pages (16 tokens) are swapped, never the 2 shared prefix pages (32 tokens).
    # The 15-token sub-page private tail recomputes cleanly on resume (32 + 16 + 15 = 63).
    assert rep["swapped_tokens"] == 16
    assert rep["recomputed_tokens"] == 15

    # Step B: L2 eviction fallback (write_policy="none" drops swapped pages on L1 eviction).
    out_evict = _swap_vs_recompute_ws(
        cache_kind="tiered",
        preemption="swap",
        write_policy="none",
    ).run()
    rep_evict = out_evict["actor_reports"]["sched"]
    assert rep_evict["preemptions"] == 1
    assert rep_evict["swapped_out_reqs"] == 1
    assert rep_evict["swapped_tokens"] == 48
    # Unrecovered 48 swapped tokens + 15 sub-page tail fall back cleanly to recomputed_tokens.
    assert rep_evict["recomputed_tokens"] == 63
