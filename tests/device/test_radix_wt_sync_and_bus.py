"""Tests for radix_prefix_cache@1 write-through sync, setup overhead, and shared PCIe contention."""

from __future__ import annotations

import pytest

from infrarig.assembly import ComponentType, Port
from infrarig.core.capacity import Acquire, Allocate, Denied, Granted, Release, Retire
from infrarig.core.events import Emit, Message
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import Workspace
from infrarig.library.blocks import cache_driver
from infrarig.library.workspace import Block


def _radix_block(
    l1,
    l2,
    restore_link,
    evict_link,
    *,
    write_policy="write_through",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
    write_through_min_hits=0,
    write_through_async=None,
    write_through_overhead_ns=None,
    aux_state_bytes_per_entry=0,
):
    params = {
        "write_policy": write_policy,
        "restore_overhead_ns": restore_overhead_ns,
        "evict_overhead_ns": evict_overhead_ns,
    }
    if write_through_min_hits:
        params["write_through_min_hits"] = write_through_min_hits
    if write_through_async is not None:
        params["write_through_async"] = write_through_async
    if write_through_overhead_ns is not None:
        params["write_through_overhead_ns"] = write_through_overhead_ns
    if aux_state_bytes_per_entry:
        params["aux_state_bytes_per_entry"] = aux_state_bytes_per_entry
    return Block(
        "radix_prefix_cache@1",
        params,
        {
            "l1_pool": l1,
            "l2_pool": l2,
            "restore_link": restore_link,
            "evict_link": evict_link,
        },
    )


def _radix_ws(
    ops,
    *,
    l1_pages=12,
    l2_pages=16,
    restore_bw=10,
    evict_bw=10,
    write_policy="write_through",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
    write_through_min_hits=0,
    write_through_async=None,
    write_through_overhead_ns=None,
    aux_state_bytes_per_entry=0,
    extra=None,
):
    w = Workspace(
        stages=[
            "restore_setup",
            "restore",
            "evict_setup",
            "writeback",
            "wt_setup",
            "write_through",
        ],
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
        _radix_block(
            l1,
            l2,
            h2d,
            d2h,
            write_policy=write_policy,
            restore_overhead_ns=restore_overhead_ns,
            evict_overhead_ns=evict_overhead_ns,
            write_through_min_hits=write_through_min_hits,
            write_through_async=write_through_async,
            write_through_overhead_ns=write_through_overhead_ns,
            aux_state_bytes_per_entry=aux_state_bytes_per_entry,
        ),
        scope="node0",
    )
    w.connect(drv["request"], cache["request"])
    w.connect(cache["result"], drv["result"])
    for at_ns, payload in ops:
        w.send(at_ns, drv["arrive"], payload)
    return w, l2


def _make_l2_holder_type():
    """Test helper actor that holds and releases L2 pool pages on command."""

    def build(ctx):
        pool = ctx.resources["l2_pool"]
        actor = ctx.actor

        def react(state, event, view):
            leases = dict(state or {})
            if isinstance(event, Message) and event.port == "cmd":
                cmd, tag, units = event.payload
                if cmd == "hold":
                    return leases, (
                        Acquire((f"{actor}:{tag}", 1), (Allocate(pool, units),), mode="ATOMIC"),
                    )
                if cmd == "release":
                    lease, ref = leases.pop(tag)
                    return leases, (Release(lease), Retire(ref))
                raise ValueError(f"unknown cmd {cmd!r}")
            if isinstance(event, Granted):
                tag = event.attempt[0].split(":", 1)[1]
                (lease,) = event.leases
                (ref,) = event.allocations
                leases[tag] = (lease, ref)
                return leases, ()
            assert not isinstance(event, Denied), f"unexpected Denied {event!r}"
            raise TypeError(f"unexpected event {event!r}")

        return react

    return ComponentType(
        build,
        {"cmd": Port("holder_cmd@1", "cmd,tag,units", external=True)},
        {},
        {"l2_pool": ("pool", "page")},
        (),
        finish=lambda state, params: {"held": sorted((state or {}).keys())},
    )


def _make_batch_driver_type():
    """Minimal batch@1 driver that records exact completion time of batch_transfer_op@1."""

    def build(ctx):
        def react(state, event, view):
            done = dict(state or {})
            if isinstance(event, Message) and event.port == "arrive":
                return done, (Emit("out", event.payload),)
            if isinstance(event, Message) and event.port == "back":
                done[event.payload[0]] = view.now
                return done, ()
            raise RuntimeError(f"unexpected event {event!r}")

        return react

    return ComponentType(
        build,
        {
            "arrive": Port(
                "batch@1",
                "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
                external=True,
            ),
            "back": Port(
                "batch@1",
                "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
            ),
        },
        {
            "out": Port(
                "batch@1",
                "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
            )
        },
        {},
        (),
        finish=lambda state, params: {"completed_ns": dict(state or {})},
    )


def test_radix_wt_default_omitted_stays_async():
    ops = [(0, ["p1", "put", "a#2/b#2", 4, 400])]
    ws, _ = _radix_ws(
        ops,
        evict_bw=10,
        write_policy="write_through",
        write_through_async=None,  # omitted -> defaults to True
    )
    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]
    crep = heap_out["actor_reports"]["cache"]

    assert done["p1"]["outcome"] == "populated"
    assert done["p1"]["completed_ns"] == 0
    assert crep["write_throughs"] == 2
    assert crep["written_back_bytes"] == 400

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_wt_blocking_put_single_and_multi_node():
    ops = [
        (0, ["p_single", "put", "solo#2", 2, 200]),
        (100, ["p_multi", "put", "root#2/leaf#4", 6, 600]),
    ]
    sync_ws, _ = _radix_ws(
        ops,
        evict_bw=10,
        write_policy="write_through",
        write_through_async=False,
    )
    async_ws, _ = _radix_ws(
        ops,
        evict_bw=10,
        write_policy="write_through",
        write_through_async=True,
    )
    sync_out = sync_ws.run(scheduler=HeapScheduler)
    async_out = async_ws.run(scheduler=HeapScheduler)

    s_done = sync_out["actor_reports"]["driver"]["completed"]
    a_done = async_out["actor_reports"]["driver"]["completed"]

    # solo#2: 200 B / 10 B/ns = 20 ns.
    assert s_done["p_single"]["completed_ns"] == 20
    assert a_done["p_single"]["completed_ns"] == 0
    # root#2 (200 B) + leaf#4 (400 B) sharing 10 B/ns from t=100 -> root ends t=140, leaf ends t=160.
    assert s_done["p_multi"]["completed_ns"] == 160
    assert a_done["p_multi"]["completed_ns"] == 100
    assert sync_out["actor_reports"]["cache"]["write_throughs"] == 3
    assert sync_out["actor_reports"]["cache"]["written_back_bytes"] == 800

    pytest.importorskip("simpy")
    assert sync_out == sync_ws.run(scheduler=SimPyScheduler)
    assert async_out == async_ws.run(scheduler=SimPyScheduler)


def test_radix_wt_blocking_threshold_get():
    ops = [
        (0, ["p1", "put", "a#2/b#3", 5, 500]),
        (10, ["g1", "get", "a#2/b#3", 5, 500]),
    ]
    sync_ws, _ = _radix_ws(
        ops,
        evict_bw=10,
        write_policy="write_through",
        write_through_min_hits=1,
        write_through_async=False,
    )
    async_ws, _ = _radix_ws(
        ops,
        evict_bw=10,
        write_policy="write_through",
        write_through_min_hits=1,
        write_through_async=True,
    )
    sync_out = sync_ws.run(scheduler=HeapScheduler)
    async_out = async_ws.run(scheduler=HeapScheduler)

    s_done = sync_out["actor_reports"]["driver"]["completed"]
    a_done = async_out["actor_reports"]["driver"]["completed"]

    assert s_done["p1"]["completed_ns"] == 0
    assert s_done["g1"]["outcome"] == "l1_hit"
    # a#2 (200 B) + b#3 (300 B) sharing 10 B/ns from t=10 -> done at t=60.
    assert s_done["g1"]["completed_ns"] == 60
    assert a_done["g1"]["completed_ns"] == 10
    assert sync_out["actor_reports"]["cache"]["write_throughs"] == 2

    pytest.importorskip("simpy")
    assert sync_out == sync_ws.run(scheduler=SimPyScheduler)
    assert async_out == async_ws.run(scheduler=SimPyScheduler)


def test_radix_wt_blocking_partial_l2_hit_inflight_and_l2_retry():
    # Review Focus #1:
    # 3-node chain a#2/b#2/c#2 where:
    # - a#2 is already backed in L2 at t=20;
    # - b#2 is already wt_in_flight (started at t=25, 600B -> would finish solo at t=85);
    # - holder temporarily holds the remaining 2 L2 pages during [0, 50], so when p_abc arrives
    #   at t=30, c#2 (200B) hits Denied on L2 allocation and retries via on_busy="WAIT" until t=50!
    # Trace (evict_bw = 10 B/ns, l2_pages = 6):
    #   [0, 20]:  a#2 writes 200B -> L2 has holder(2) + a(2) = 4/6
    #   [25, 35]: b#2 writes 100B (200B? Wait: explicit units assign b=200B if total=400B).
    #             To make b strictly outlast c after c retries at t=50, give b 5 units (500B)!
    #             So l2_pages = 10: holder(2) + a(2) + b(5) + c(1) = 10/10, no wait ->
    #             holder holds 1u for c#1! Or simpler: l2_pages = 9: holder(1) + a(2) + b(5) = 8/9?
    #             Better: l2_pages = 9, holder holds 2u -> [0,20] a#2 (200B), [25,75] b#5 (500B):
    #             L2 = holder(2) + a(2) + b(5) = 9/9 FULL.
    #             At t=30, put("p_abc", "a#2/b#5/c#2", 9, 900):
    #               a#2 already in L2 (skip), b#5 already wt_in_flight (await!),
    #               c#2 needs 2u -> Denied (0 free, holder pinned) -> retries WAIT until t=50!
    #             [25, 50]: b#5 transfers 250B (250B left).
    #             At t=50: holder releases 2u -> c#2 retries, Granted! Both b(250B) and c(200B) share 10 B/ns:
    #               [50, 90]: each transfers 200B -> c finishes at t=90, b has 50B left.
    #               [90, 95]: b finishes at t=95!
    #             p_abc MUST hold its single reply until t=95 (waiting for BOTH b and retried c).
    ops = [
        (0, ["p_a", "put", "a#2", 2, 200]),
        (25, ["p_ab", "put", "a#2/b#5", 7, 700]),
        (30, ["p_abc", "put", "a#2/b#5/c#2", 9, 900]),
    ]
    ws, l2 = _radix_ws(
        ops,
        l1_pages=12,
        l2_pages=9,
        evict_bw=10,
        write_policy="write_through",
        write_through_async=False,
        extra={"l2_holder@1": _make_l2_holder_type()},
    )
    holder = ws.add("holder", Block("l2_holder@1", {}, {"l2_pool": l2}), scope="node0")
    ws.send(0, holder["cmd"], ("hold", "h1", 2))
    ws.send(50, holder["cmd"], ("release", "h1", 2))

    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]
    crep = heap_out["actor_reports"]["cache"]

    assert done["p_a"]["completed_ns"] == 20
    assert done["p_ab"]["completed_ns"] == 95
    assert done["p_abc"]["completed_ns"] == 95
    assert done["p_abc"]["outcome"] == "populated"
    assert crep["write_throughs"] == 3
    assert crep["written_back_bytes"] == 900
    assert heap_out["actor_reports"]["holder"]["held"] == []

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_wt_blocking_waits_for_retried_leaf_when_leaf_finishes_last():
    # Companion to Review Focus #1: here retried c#4 (400B) finishes AFTER already-inflight b#2 (200B)!
    # l2_pages = 8, holder holds 4u during [0, 40]:
    #   [0, 20]:  a#2 (200B) -> L2: holder(4) + a(2) = 6/8.
    #   [25, 45]: b#2 (200B) -> L2: holder(4) + a(2) + b(2) = 8/8 FULL.
    #   t=30: p_abc ("a#2/b#2/c#4", 8, 800) arrives -> a in L2, b wt_in_flight, c Denied -> waits until t=40.
    #   [25, 40]: b transfers 150B (50B left).
    #   At t=40: holder releases 4u -> c#4 Granted (400B); b(50B) and c(400B) share 10 B/ns:
    #     [40, 50]: each gets 5 B/ns -> b finishes at t=50 (p_ab emits at t=50!), c has 350B left.
    #     [50, 85]: c gets 10 B/ns -> c finishes at t=85 (p_abc emits at t=85!).
    ops = [
        (0, ["p_a", "put", "a#2", 2, 200]),
        (25, ["p_ab", "put", "a#2/b#2", 4, 400]),
        (30, ["p_abc", "put", "a#2/b#2/c#4", 8, 800]),
    ]
    ws, l2 = _radix_ws(
        ops,
        l1_pages=12,
        l2_pages=8,
        evict_bw=10,
        write_policy="write_through",
        write_through_async=False,
        extra={"l2_holder@1": _make_l2_holder_type()},
    )
    holder = ws.add("holder", Block("l2_holder@1", {}, {"l2_pool": l2}), scope="node0")
    ws.send(0, holder["cmd"], ("hold", "h1", 4))
    ws.send(40, holder["cmd"], ("release", "h1", 4))

    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]

    assert done["p_a"]["completed_ns"] == 20
    assert done["p_ab"]["completed_ns"] == 50
    assert done["p_abc"]["completed_ns"] == 85
    assert heap_out["actor_reports"]["cache"]["write_throughs"] == 3
    assert heap_out["actor_reports"]["holder"]["held"] == []

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_wt_blocking_threshold_get_partial_l2_hit_inflight_and_retry():
    # Threshold-get counterpart to Review Focus #1 (write_through_min_hits=1):
    # - Populate a#2/b#5/c#2 into L1 at t=0 (0 WT yet).
    # - Hit a#2 at t=1 -> WT for a#2 runs [1, 21] (L2: holder(2)+a(2) = 4/9).
    # - Hit a#2/b#5 at t=25 -> a already L2-backed, b starts WT [25, 75] (L2: holder(2)+a(2)+b(5) = 9/9).
    # - Hit a#2/b#5/c#2 at t=30 -> a already in L2 (skip), b already wt_in_flight (await!),
    #   c crosses threshold -> Denied on full L2 -> retries WAIT until holder releases at t=50.
    #   At t=50, b (250B left) & c (200B) share 10 B/ns -> c finishes t=90, b finishes t=95.
    #   g_abc must emit exactly once at t=95!
    ops = [
        (0, ["p_abc", "put", "a#2/b#5/c#2", 9, 900]),
        (1, ["g_a", "get", "a#2", 2, 200]),
        (25, ["g_ab", "get", "a#2/b#5", 7, 700]),
        (30, ["g_abc", "get", "a#2/b#5/c#2", 9, 900]),
    ]
    ws, l2 = _radix_ws(
        ops,
        l1_pages=12,
        l2_pages=9,
        evict_bw=10,
        write_policy="write_through",
        write_through_min_hits=1,
        write_through_async=False,
        extra={"l2_holder@1": _make_l2_holder_type()},
    )
    holder = ws.add("holder", Block("l2_holder@1", {}, {"l2_pool": l2}), scope="node0")
    ws.send(0, holder["cmd"], ("hold", "h1", 2))
    ws.send(50, holder["cmd"], ("release", "h1", 2))

    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]
    crep = heap_out["actor_reports"]["cache"]

    assert done["p_abc"]["completed_ns"] == 0
    assert done["g_a"]["completed_ns"] == 21
    assert done["g_ab"]["completed_ns"] == 95
    assert done["g_abc"]["completed_ns"] == 95
    assert done["g_abc"]["outcome"] == "l1_hit"
    assert crep["write_throughs"] == 3
    assert crep["written_back_bytes"] == 900

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_wt_overhead_ns_per_node_setup_span():
    ops = [
        (0, ["p1", "put", "r#2/l#2", 4, 400]),
        (100, ["p2", "put", "solo#2", 2, 200]),
    ]
    ws, _ = _radix_ws(
        ops,
        evict_bw=10,
        write_policy="write_through",
        write_through_async=False,
        write_through_overhead_ns=15,
        aux_state_bytes_per_entry=50,
    )
    heap_out = ws.run(scheduler=HeapScheduler)
    done = heap_out["actor_reports"]["driver"]["completed"]

    # p1: 2 nodes in parallel pay 15 ns wt_setup -> [15, 65] sharing 10 B/ns over (250+250=500B).
    assert done["p1"]["completed_ns"] == 65
    # p2: 1 node pays 15 ns wt_setup -> [115, 140] over 250B.
    assert done["p2"]["completed_ns"] == 140
    # Unioned busy time on wt_setup: [0, 15] (2 parallel nodes) + [100, 115] (1 node) = 30 ns.
    assert heap_out["by_scope"]["node0"]["busy_ns"]["wt_setup"] == 30
    assert heap_out["by_scope"]["node0"]["sum_ns"]["wt_setup"] == 45
    assert heap_out["actor_reports"]["cache"]["written_back_bytes"] == 750

    from infrarig.library.runner import _run_detailed

    detailed = _run_detailed(ws.compile(), ws._types, scheduler=HeapScheduler, trace=True)
    wt_setup_spans = [sp for sp in detailed["result"].spans if sp.activity_id.endswith(":wt_setup")]
    assert len(wt_setup_spans) == 3
    assert all((sp.end - sp.start) == 15 for sp in wt_setup_spans)

    pytest.importorskip("simpy")
    assert heap_out == ws.run(scheduler=SimPyScheduler)


def test_radix_wt_overhead_rejects_negative():
    ws, _ = _radix_ws(
        [(0, ["p1", "put", "a#1", 1, 100])],
        write_policy="write_through",
        write_through_overhead_ns=-1,
    )
    with pytest.raises(ValueError, match="invalid radix_prefix_cache parameters"):
        ws.run()


def _contention_ws(*, share_bus: bool, wt_overhead_ns: int = 0):
    w = Workspace(
        stages=[
            "restore_setup",
            "restore",
            "evict_setup",
            "writeback",
            "wt_setup",
            "write_through",
            "fg_dma",
        ],
        overlap=["fg_dma", "write_through"],
        extra={"batch_driver@1": _make_batch_driver_type()},
    )
    l1 = w.pool("l1", "page", 8)
    l2 = w.pool("l2", "page", 8)
    if share_bus:
        bus = w.flow("pcie_bus", "B/ns", 10)
        restore_link = bus
        evict_link = bus
        fg_link = bus
    else:
        restore_link = w.flow("pcie_h2d", "B/ns", 10)
        evict_link = w.flow("pcie_d2h", "B/ns", 10)
        fg_link = w.flow("pcie_fg", "B/ns", 10)

    drv = w.add("driver", cache_driver())
    cache = w.add(
        "cache",
        _radix_block(
            l1,
            l2,
            restore_link,
            evict_link,
            write_policy="write_through",
            write_through_async=True,
            write_through_overhead_ns=wt_overhead_ns,
        ),
        scope="node0",
    )
    bdrv = w.add("bdrv", Block("batch_driver@1", {}, {}))
    xfer = w.add(
        "xfer",
        Block(
            "batch_transfer_op@1",
            {
                "fixed_bytes": 400,
                "bytes_per_token": 0,
                "bytes_per_seq": 0,
                "token_mode": "all",
                "alpha_ns": 0,
                "streams": 1,
                "stage": "fg_dma",
            },
            {"link": fg_link},
        ),
        scope="node0",
    )
    w.connect(drv["request"], cache["request"])
    w.connect(cache["result"], drv["result"])
    w.connect(bdrv["out"], xfer["work"])
    w.connect(xfer["next"], bdrv["back"])

    w.send(0, drv["arrive"], ["p1", "put", "a#4", 4, 400])
    w.send(0, bdrv["arrive"], ["b1", 16, 0, 0, 1, 16])
    return w


def test_radix_wt_shared_pcie_bus_contention_with_batch_transfer_op():
    iso_ws = _contention_ws(share_bus=False, wt_overhead_ns=0)
    shared_ws = _contention_ws(share_bus=True, wt_overhead_ns=0)
    oh_ws = _contention_ws(share_bus=True, wt_overhead_ns=10)

    iso_out = iso_ws.run(scheduler=HeapScheduler)
    shared_out = shared_ws.run(scheduler=HeapScheduler)
    oh_out = oh_ws.run(scheduler=HeapScheduler)

    # Disjoint links: foreground batch_transfer_op finishes in 400 / 10 = 40 ns.
    assert iso_out["actor_reports"]["bdrv"]["completed_ns"]["b1"] == 40
    # Shared pcie_bus (10 B/ns): concurrent WT (400B) and fg_dma (400B) split 5 B/ns -> 80 ns.
    assert shared_out["actor_reports"]["bdrv"]["completed_ns"]["b1"] == 80
    assert shared_out["actor_reports"]["driver"]["completed"]["p1"]["completed_ns"] == 0
    # With wt_overhead_ns=10: fg_dma transfers 100B solo during [0,10], then splits 5 B/ns for 60ns
    # over [10,70] -> fg_dma finishes at t=70; WT finishes remaining 100B solo over [70,80].
    assert oh_out["actor_reports"]["bdrv"]["completed_ns"]["b1"] == 70
    assert oh_out["by_scope"]["node0"]["busy_ns"]["wt_setup"] == 10

    pytest.importorskip("simpy")
    assert iso_out == iso_ws.run(scheduler=SimPyScheduler)
    assert shared_out == shared_ws.run(scheduler=SimPyScheduler)
    assert oh_out == oh_ws.run(scheduler=SimPyScheduler)
