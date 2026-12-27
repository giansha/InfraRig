"""Tests for tiered_cache@1 async/threshold extensions and radix_prefix_cache@1."""

from __future__ import annotations

import pytest

from infrarig.assembly import ComponentType, Port
from infrarig.components.device import (
    radix_prefix_cache as radix_prefix_cache_fn,
    radix_prefix_cache_report,
    validate_cache_op,
    validate_cache_slice,
)
from infrarig.core.events import Finished, Message, Start
from infrarig.core.rates import Flow
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, NPU, TPU, Workspace, device
from infrarig.library.blocks import (
    cache_driver,
    cached_serving_batcher,
    closed_loop_source,
    curve_op,
    tiered_cache,
)
from infrarig.library.blocks.device import radix_prefix_cache

_BANDWIDTH = ("flow", "B/ns")


def _extra_radix():
    return {
        "radix_prefix_cache@1": ComponentType(
            radix_prefix_cache_fn,
            {
                "request": Port(
                    "cache_op@1", "op_id,action,key,units,bytes", validate=validate_cache_op
                )
            },
            {
                "result": Port(
                    "cache_slice@1",
                    "op_id,key,outcome,units,transferred_bytes,ref,version",
                    validate=validate_cache_slice,
                )
            },
            {
                "l1_pool": ("pool", "page"),
                "l2_pool": ("pool", "page"),
                "restore_link": _BANDWIDTH,
                "evict_link": _BANDWIDTH,
            },
            ("cache",),
            finish=radix_prefix_cache_report,
        )
    }


def _make_dma_hog():
    def build(ctx):
        link = ctx.resources["link"]

        def react(state, event, view):
            done = dict(state or {})
            if isinstance(event, Message) and event.port == "arrive":
                job_id, size_bytes = event.payload
                return done, (Start(f"{ctx.actor}:{job_id}", Flow(size_bytes, ((link, 1),))),)
            if isinstance(event, Finished) and event.outcome == "COMPLETED":
                job_id = event.activity_id.split(":", 1)[1]
                done[job_id] = view.now
                return done, ()
            raise RuntimeError(f"unexpected dma_hog event {event!r}")

        return react

    return ComponentType(
        build,
        {"arrive": Port("dma_job@1", "B", external=True)},
        {},
        {"link": _BANDWIDTH},
        (),
        finish=lambda state, params: {"completed_ns": dict(state or {})},
    )


def _tiered_ws(
    ops,
    *,
    l1_pages=4,
    l2_pages=8,
    restore_bw=10,
    evict_bw=10,
    write_policy="write_through",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
    write_through_min_hits=0,
    write_through_async=False,
    aux_state_bytes_per_entry=0,
    dma_jobs=(),
):
    extra = {"dma_hog@1": _make_dma_hog()} if dma_jobs else None
    w = Workspace(
        stages=["restore_setup", "restore", "evict_setup", "writeback", "write_through"],
        overlap=["restore", "write_through"],
        extra=extra,
    )
    l1 = w.pool("l1", "page", l1_pages)
    l2 = w.pool("l2", "page", l2_pages)
    h2d = w.flow("h2d", "B/ns", restore_bw)
    d2h = w.flow("d2h", "B/ns", evict_bw)
    drv = w.add("driver", cache_driver())
    cache = w.add(
        "cache",
        tiered_cache(
            l1,
            l2,
            h2d,
            evict_link=d2h,
            write_policy=write_policy,
            restore_overhead_ns=restore_overhead_ns,
            evict_overhead_ns=evict_overhead_ns,
            write_through_min_hits=write_through_min_hits,
            write_through_async=write_through_async,
            aux_state_bytes_per_entry=aux_state_bytes_per_entry,
        ),
        scope="node0",
    )
    w.connect(drv["request"], cache["request"])
    w.connect(cache["result"], drv["result"])
    for at_ns, payload in ops:
        w.send(at_ns, drv["arrive"], payload)
    if dma_jobs:
        from infrarig.library.workspace import Block

        hog = w.add("hog", Block("dma_hog@1", {}, {"link": d2h}), scope="node0")
        for at_ns, payload in dma_jobs:
            w.send(at_ns, hog["arrive"], payload)
    return w


def _radix_ws(
    ops,
    *,
    l1_pages=6,
    l2_pages=12,
    restore_bw=10,
    evict_bw=10,
    write_policy="write_back",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
    write_through_min_hits=0,
    write_through_async=False,
    aux_state_bytes_per_entry=0,
    aux_state_capacity=0,
):
    w = Workspace(
        stages=["restore_setup", "restore", "evict_setup", "writeback", "write_through"],
        overlap=["restore", "write_through"],
    )
    l1 = w.pool("l1", "page", l1_pages)
    l2 = w.pool("l2", "page", l2_pages)
    h2d = w.flow("h2d", "B/ns", restore_bw)
    d2h = w.flow("d2h", "B/ns", evict_bw)
    drv = w.add("driver", cache_driver())
    cache = w.add(
        "cache",
        radix_prefix_cache(
            l1,
            l2,
            h2d,
            evict_link=d2h,
            write_policy=write_policy,
            restore_overhead_ns=restore_overhead_ns,
            evict_overhead_ns=evict_overhead_ns,
            write_through_min_hits=write_through_min_hits,
            write_through_async=write_through_async,
            aux_state_bytes_per_entry=aux_state_bytes_per_entry,
            aux_state_capacity=aux_state_capacity,
        ),
        scope="node0",
    )
    w.connect(drv["request"], cache["request"])
    w.connect(cache["result"], drv["result"])
    for at_ns, payload in ops:
        w.send(at_ns, drv["arrive"], payload)
    return w


def test_tiered_cache_default_builder_omits_optional_params():
    w = Workspace()
    l1 = w.pool("l1", "page", 4)
    l2 = w.pool("l2", "page", 8)
    h2d = w.flow("h2d", "B/ns", 10)
    blk = tiered_cache(l1, l2, h2d)
    assert set(blk.params.keys()) == {"write_policy", "restore_overhead_ns", "evict_overhead_ns"}


def test_tiered_cache_deferred_async_write_through_aux_bytes_and_link_contention():
    # write_through_min_hits=1: put(k1) does NOT trigger L1->L2 copy until the first L1 hit.
    # At t=100, get(k1) hits L1 immediately (0 ns) and launches async L1->L2 Flow of
    # 1000 + 200 = 1200 B on d2h (10 B/ns).
    # At t=100, a competing DMA job transfers 1200 B on the SAME d2h link -> both split 5 B/ns
    # and complete at t=100 + 240 = 340 ns.
    # At t=150 (while async WT is in flight!), put(k2, 4 pages) MUST wait for k1's Borrow(READ)
    # lease to release at t=340 before evicting k1.
    # At t=400, get(k1) restores k1 from L2 paying 1200 B (KV + aux_state_bytes_per_entry).
    ops = [
        (0, ["p1", "put", "k1", 4, 1000]),
        (10, ["pr_cold", "probe", "k1", 0, 0]),
        (20, ["p_tmp", "put", "k_tmp", 2, 500]),  # evicts nothing if l1=6
        (100, ["g1_hit", "get", "k1", 4, 1000]),
        (150, ["p2", "put", "k2", 4, 1000]),
        (400, ["g2_restore", "get", "k1", 4, 1000]),
    ]
    ws = _tiered_ws(
        ops,
        l1_pages=6,
        l2_pages=8,
        restore_bw=10,
        evict_bw=10,
        write_policy="write_through",
        write_through_min_hits=1,
        write_through_async=True,
        aux_state_bytes_per_entry=200,
        dma_jobs=[(100, ("hog1", 1200))],
    )
    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]
    crep = heap_out["actor_reports"]["cache"]
    hog = heap_out["actor_reports"]["hog"]["completed_ns"]

    assert done["pr_cold"]["outcome"] == "l1_hit"
    assert crep["write_throughs"] == 1
    assert crep["written_back_bytes"] == 1200
    assert done["g1_hit"]["outcome"] == "l1_hit"
    assert done["g1_hit"]["completed_ns"] == 100
    assert hog["hog1"] == 340
    # p2 arrived at t=150 needing 4 pages (only 0 free because k1=4, k_tmp=2).
    # k1's WT holds READ lease until t=340, so k_tmp (2 pages) is evicted first, still needing 2;
    # p2 completes only after k1's READ lease drops at t=340.
    assert done["p2"]["completed_ns"] == 340
    assert done["g2_restore"]["outcome"] == "l2_restore"
    assert done["g2_restore"]["transferred_bytes"] == 1200
    assert done["g2_restore"]["completed_ns"] == 520
    assert crep["restored_bytes"] == 1200

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_tiered_cache_deferred_write_through_skips_one_hit_wonders():
    # Key k1 is put and evicted without ever getting an L1 hit -> zero write_throughs!
    ops = [
        (0, ["p1", "put", "k1", 2, 400]),
        (10, ["p2", "put", "k2", 2, 400]),
        (20, ["g1", "get", "k1", 2, 400]),
    ]
    out = _tiered_ws(
        ops,
        l1_pages=2,
        l2_pages=4,
        write_policy="write_through",
        write_through_min_hits=1,
        write_through_async=True,
    ).run()
    assert out["actor_reports"]["cache"]["write_throughs"] == 0
    assert out["actor_reports"]["driver"]["completed"]["g1"]["outcome"] == "miss"


def test_radix_forking_tree_leaf_eviction_preserves_shared_ancestor():
    # L1 holds 6 pages:
    # - put("repo/b0/b1", 5, 500) -> repo(2u,200B), repo/b0(2u,200B), repo/b0/b1(1u,100B) = 5u
    # - put("repo/b0/b2", 5, 500) -> repo(2u) & repo/b0(2u) reused; repo/b0/b2(1u,100B) = 6u
    # - put("repo/b0/b3", 5, 500) -> needs 1u; leaf-first LRU evicts repo/b0/b1 (oldest leaf),
    #   preserving shared repo and repo/b0 even though they are older!
    # - get("repo/b0/b1", 5, 500) -> partial L1 hit on "repo/b0" (4u out of 5u)!
    ops = [
        (0, ["p1", "put", "repo/b0/b1", 5, 500]),
        (10, ["p2", "put", "repo/b0/b2", 5, 500]),
        (20, ["p3", "put", "repo/b0/b3", 5, 500]),
        (30, ["g1", "get", "repo/b0/b1", 5, 500]),
    ]
    ws = _radix_ws(ops, l1_pages=6, l2_pages=12, write_policy="none")
    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]
    crep = heap_out["actor_reports"]["cache"]

    assert done["g1"]["outcome"] == "l1_hit"
    assert done["g1"]["key"] == "repo/b0"
    assert done["g1"]["units"] == 4
    assert crep["partial_l1_hits"] == 1
    assert crep["l1_evictions"] == 1
    assert "repo" in crep["l1_keys"]
    assert "repo/b0" in crep["l1_keys"]
    assert "repo/b0/b1" not in crep["l1_keys"]
    assert crep["matched_pages_total"] == 4
    assert crep["requested_pages_total"] == 5

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_write_back_and_deferred_write_through_restore_leaf_only():
    # Case 1: write_back evicts dirty leaf repo/b0/b1 (1u, 100B) to L2; revisit restores leaf only!
    ops_wb = [
        (0, ["p1", "put", "repo/b0/b1", 5, 500]),
        (10, ["p2", "put", "repo/b0/b2", 5, 500]),
        (20, ["p3", "put", "repo/b0/b3", 5, 500]),
        (100, ["g1", "get", "repo/b0/b1", 5, 500]),
    ]
    wb_ws = _radix_ws(
        ops_wb,
        l1_pages=6,
        l2_pages=12,
        restore_bw=10,
        evict_bw=10,
        write_policy="write_back",
        restore_overhead_ns=15,
        evict_overhead_ns=5,
        aux_state_bytes_per_entry=50,
    )
    wb_out = wb_ws.run(scheduler=HeapScheduler)
    wb_done = wb_out["actor_reports"]["driver"]["completed"]
    wb_rep = wb_out["actor_reports"]["cache"]

    assert wb_done["g1"]["outcome"] == "l2_restore"
    assert wb_done["g1"]["key"] == "repo/b0/b1"
    assert wb_done["g1"]["units"] == 5
    # Only the 1u (100B) leaf + 50B aux_state_bytes_per_entry is transferred!
    assert wb_done["g1"]["transferred_bytes"] == 150
    assert wb_rep["restored_bytes"] == 150
    assert wb_rep["writebacks"] >= 1
    assert wb_rep["written_back_bytes"] >= 150

    # Case 2: deferred async write_through_min_hits=1: hit repo/b0/b1 once -> backs up chain to L2;
    # later evict repo/b0/b1 cleanly and revisit -> l2_restore pays Flow(leaf_bytes + aux_bytes)!
    ops_wt = [
        (0, ["p1", "put", "repo/b0/b1", 5, 500]),
        (5, ["g_warm", "get", "repo/b0/b1", 5, 500]),
        (100, ["p2", "put", "repo/b0/b2", 5, 500]),
        (110, ["p3", "put", "repo/b0/b3", 5, 500]),
        (200, ["g_restore", "get", "repo/b0/b1", 5, 500]),
    ]
    wt_ws = _radix_ws(
        ops_wt,
        l1_pages=6,
        l2_pages=12,
        restore_bw=10,
        evict_bw=10,
        write_policy="write_through",
        write_through_min_hits=1,
        write_through_async=True,
        aux_state_bytes_per_entry=40,
    )
    wt_out = wt_ws.run(scheduler=HeapScheduler)
    wt_done = wt_out["actor_reports"]["driver"]["completed"]
    wt_rep = wt_out["actor_reports"]["cache"]

    assert wt_done["g_warm"]["outcome"] == "l1_hit"
    assert wt_done["g_restore"]["outcome"] == "l2_restore"
    assert wt_done["g_restore"]["transferred_bytes"] == 140
    assert wt_rep["write_throughs"] == 3
    assert wt_rep["restored_bytes"] == 140

    pytest.importorskip("simpy")
    assert wb_out == wb_ws.run(scheduler=SimPyScheduler)
    assert wt_out == wt_ws.run(scheduler=SimPyScheduler)


def test_radix_hybrid_aux_state_capacity_evicts_before_kv_fills():
    # L1 has plenty of KV pages (20 pages; 3 sessions only use 6 pages).
    # aux_state_capacity=2 holds at most 2 live recurrent-state slots.
    # Put s1, s2, s3 -> s1's aux slot is evicted even though s1's KV pages stay in L1!
    ops = [
        (0, ["p1", "put", "s1", 2, 200]),
        (10, ["p2", "put", "s2", 2, 200]),
        (20, ["p3", "put", "s3", 2, 200]),
        (30, ["g1", "get", "s1", 2, 200]),
        (40, ["g2", "get", "s2", 2, 200]),
        (50, ["g3", "get", "s3", 2, 200]),
    ]
    ws = _radix_ws(
        ops, l1_pages=20, l2_pages=20, write_policy="none", aux_state_capacity=2
    )
    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]
    crep = heap_out["actor_reports"]["cache"]

    assert crep["l1_evictions"] == 0
    assert crep["aux_state_evictions"] == 1
    assert crep["peak_aux_state_slots"] == 2
    assert crep["peak_l1_pages"] == 6
    assert done["g1"]["outcome"] == "miss"
    assert done["g2"]["outcome"] == "l1_hit"
    assert done["g3"]["outcome"] == "l1_hit"

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_coupled_aux_state_truncates_to_live_ancestor():
    # Parent "p" has live aux slot, child "p/c1" loses its slot when "p/c2" and "p/c3" arrive
    # if "p" was touched right before eviction -> get("p/c1") truncates back to "p"!
    ops = [
        (0, ["p0", "put", "p", 2, 200]),
        (10, ["p1", "put", "p/c1", 4, 400]),
        (20, ["touch_p", "get", "p", 2, 200]),  # touches "p" in aux_lru -> order: [p/c1, p]
        (30, ["p2", "put", "p/c2", 4, 400]),  # evicts "p/c1" aux slot -> [p, p/c2]
        (40, ["g_c1", "get", "p/c1", 4, 400]),  # KV for p/c1 still in L1, but truncates to "p"!
    ]
    out = _radix_ws(
        ops, l1_pages=20, l2_pages=20, write_policy="none", aux_state_capacity=2
    ).run()
    done = out["actor_reports"]["driver"]["completed"]
    crep = out["actor_reports"]["cache"]

    assert done["g_c1"]["outcome"] == "l1_hit"
    assert done["g_c1"]["key"] == "p"
    assert done["g_c1"]["units"] == 2
    assert crep["partial_l1_hits"] == 1
    assert crep["aux_state_evictions"] == 1


@pytest.mark.parametrize(
    "spec_factory",
    [
        lambda: GPU(compute=100, memory=100),
        lambda: NPU(cube=100, vector=50, memory=100),
        lambda: TPU(mxu=100, vpu=50, memory=100),
    ],
)
def test_radix_wired_to_cached_serving_batcher_across_device_specs_and_schedulers(spec_factory):
    # Plug-compatibility: cached_serving_batcher@1 wired directly to radix_prefix_cache@1
    # across GPU, NPU, and TPU DeviceSpecs with HeapScheduler == SimPyScheduler parity.
    w = Workspace(
        stages=["think", "compute", "restore_setup", "restore", "evict_setup", "writeback"],
        overlap=["restore", "compute"],
    )
    dev = w.add("dev0", device(spec_factory()))
    kv = w.pool("kv", "page", 24)
    l2 = w.pool("l2", "page", 32)
    h2d = w.flow("h2d", "B/ns", 64)
    d2h = w.flow("d2h", "B/ns", 64)
    clients = w.add("clients", closed_loop_source(stage="think"), scope="clients")
    cache = w.add(
        "radix",
        radix_prefix_cache(kv, l2, h2d, evict_link=d2h, write_policy="write_back"),
        scope="dev0",
    )
    sched = w.add(
        "sched",
        cached_serving_batcher(
            kv,
            max_num_batched_tokens=256,
            max_num_seqs=2,
            page_size=16,
            policy="fcfs",
        ),
        scope="dev0",
    )
    op = w.add(
        "op",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            prefill_points=[[1, 10]],
            decode_points=[[1, 1]],
            stage="compute",
        ),
        scope="dev0",
    )
    w.connect(clients["send"], sched["arrive"])
    w.connect(sched["completed"], clients["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])

    # Two branching requests sharing "repo/shared" (128 prompt tokens = 8 pages).
    w.send(0, clients["arrive"], ["s1", 1, 128, 0, 16, 0, "repo/shared/branch_a", 16, 0])
    w.send(5000, clients["arrive"], ["s2", 1, 128, 0, 16, 0, "repo/shared/branch_b", 16, 0])
    heap_out = w.run(scheduler=HeapScheduler)
    crep = heap_out["actor_reports"]["radix"]
    srep = heap_out["actor_reports"]["sched"]

    # s1 caches repo(3u) -> repo/shared(3u) -> repo/shared/branch_a(3u) = 9u (144 tokens).
    # s2 hits partial prefix repo/shared (6u = 96 tokens) and skips prefilling 96 tokens!
    assert crep["partial_l1_hits"] == 1
    assert crep["matched_pages_total"] == 6
    assert srep["cache_l1_hits"] == 1
    assert srep["cache_matched_tokens"] == 96

    pytest.importorskip("simpy")
    assert heap_out == w.run(scheduler=SimPyScheduler)
