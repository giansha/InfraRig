"""Tests for Batch 2 tiered_cache@1 and cache_driver@1 (SlotCache, leases, policies)."""

import json
import subprocess
import sys

import pytest

from infrarig import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import Workspace, describe, replay
from infrarig.library.blocks import cache_driver, tiered_cache


def _cache_workspace(
    ops,
    *,
    l1_pages=4,
    l2_pages=8,
    restore_bw=10,
    evict_bw=None,
    write_policy="write_back",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
):
    w = Workspace(
        stages=["restore_setup", "restore", "evict_setup", "writeback", "write_through"],
        overlap=["restore", "write_through"],
    )
    l1 = w.pool("l1_vram", "page", l1_pages)
    l2 = w.pool("l2_host", "page", l2_pages)
    h2d = w.flow("pcie_h2d", "B/ns", restore_bw)
    d2h = w.flow("pcie_d2h", "B/ns", evict_bw) if evict_bw is not None else h2d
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
        ),
        scope="node0",
    )
    w.connect(drv["request"], cache["request"])
    w.connect(cache["result"], drv["result"])
    for at_ns, payload in ops:
        w.send(at_ns, drv["arrive"], payload)
    return w


def test_catalog_exposes_tiered_cache_and_driver_contracts():
    catalog = describe()
    assert {"tiered_cache@1", "cache_driver@1"} <= catalog.keys()
    assert catalog["tiered_cache@1"]["inputs"]["request"]["schema"] == "cache_op@1"
    assert catalog["tiered_cache@1"]["outputs"]["result"]["schema"] == "cache_slice@1"
    assert set(catalog["tiered_cache@1"]["requires"]) == {
        "l1_pool",
        "l2_pool",
        "restore_link",
        "evict_link",
    }


def test_no_premature_l1_hit_during_restore_and_coalesced_waiters():
    # write_through puts k1 into L1 and asynchronously writes k1 to L2 (1000 B / 10 B/ns = 100 ns).
    # At t=120 and t=121, k2 and k3 fill L1 (4 pages) and share d2h=10 B/ns for async write_through:
    # k2 writes 10 B during [120, 121], then k2 & k3 split 5 B/ns -> k2 releases L1 read lease at t=319.
    # Therefore get("g1", "k1") at t=150 cannot evict k2 while k2's D2H is in-flight (deferred release),
    # starts restoring at t=319 (20 ns setup + 1000/10 = 100 ns DMA), and finishes at t=439.
    # At t=360 (mid-restore!), probe("p_mid", "k1") must NOT see L1 hit (prevents vLLM #69100),
    # and concurrent get("g2", "k1") coalesces onto g1 without duplicating H2D bytes.
    ops = [
        (0, ["p1", "put", "k1", 2, 1000]),
        (120, ["p2", "put", "k2", 2, 1000]),
        (121, ["p3", "put", "k3", 2, 1000]),
        (140, ["probe_l2", "probe", "k1", 0, 0]),
        (150, ["g1", "get", "k1", 2, 1000]),
        (360, ["p_mid", "probe", "k1", 0, 0]),
        (360, ["g2", "get", "k1", 2, 1000]),
    ]
    out = _cache_workspace(
        ops,
        l1_pages=4,
        l2_pages=8,
        restore_bw=10,
        evict_bw=10,
        write_policy="write_through",
        restore_overhead_ns=20,
    ).run()
    done = out["actor_reports"]["driver"]["completed"]
    creport = out["actor_reports"]["cache"]

    assert done["probe_l2"]["outcome"] == "l2_hit"
    assert done["p_mid"]["outcome"] == "l2_hit"
    assert done["p_mid"]["completed_ns"] == 360
    assert done["g1"]["outcome"] == "l2_restore"
    assert done["g1"]["completed_ns"] == 439
    assert done["g1"]["transferred_bytes"] == 1000
    assert done["g2"]["outcome"] == "l1_hit"
    assert done["g2"]["completed_ns"] == 439
    assert done["g2"]["transferred_bytes"] == 0
    assert creport["l2_restores"] == 1
    assert creport["restored_bytes"] == 1000


def test_concurrent_l2_restores_share_restore_link_bandwidth():
    # Populate k1 and k2 (write_through, 1000 B each), evict both via k3+k4, then restore both at t=300.
    # restore_bw = 20 B/ns: solo each would take 50 ns; concurrently each gets 10 B/ns -> both end at 400 ns.
    ops = [
        (0, ["p1", "put", "k1", 2, 1000]),
        (0, ["p2", "put", "k2", 2, 1000]),
        (200, ["p3", "put", "k3", 2, 1000]),
        (201, ["p4", "put", "k4", 2, 1000]),
        (300, ["g1", "get", "k1", 2, 1000]),
        (300, ["g2", "get", "k2", 2, 1000]),
    ]
    out = _cache_workspace(
        ops,
        l1_pages=4,
        l2_pages=8,
        restore_bw=20,
        evict_bw=20,
        write_policy="write_through",
    ).run()
    done = out["actor_reports"]["driver"]["completed"]
    assert done["g1"]["outcome"] == "l2_restore"
    assert done["g2"]["outcome"] == "l2_restore"
    assert done["g1"]["completed_ns"] == 400
    assert done["g2"]["completed_ns"] == 400


def test_pinned_l1_block_resists_eviction_until_unpinned():
    # l1_pages=2: k1 occupies all of L1 and is pinned at t=10.
    # At t=20 put("p2", "k2") must block until unpin("u1", "k1") arrives at t=50.
    ops = [
        (0, ["p1", "put", "k1", 2, 400]),
        (10, ["pin1", "pin", "k1", 0, 0]),
        (20, ["p2", "put", "k2", 2, 400]),
        (50, ["u1", "unpin", "k1", 0, 0]),
    ]
    out = _cache_workspace(ops, l1_pages=2, l2_pages=4, write_policy="none").run()
    done = out["actor_reports"]["driver"]["completed"]
    assert done["pin1"]["outcome"] == "pinned"
    assert done["pin1"]["completed_ns"] == 10
    assert done["u1"]["outcome"] == "unpinned"
    assert done["p2"]["outcome"] == "populated"
    assert done["p2"]["completed_ns"] == 50
    assert out["actor_reports"]["cache"]["l1_keys"] == ["k2"]
    assert out["actor_reports"]["cache"]["peak_l1_pages"] == 2
    assert out["actor_reports"]["cache"]["peak_l1_bytes"] == 400
    assert out["actor_reports"]["cache"]["peak_l2_pages"] == 0
    assert out["actor_reports"]["cache"]["peak_l2_bytes"] == 0


def test_write_back_eviction_stall_vs_write_none():
    # Compare write_policy="none" vs "write_back" with evict_overhead_ns=30 (SGLang #46952 stall).
    # l1_pages=2: put k1 (2 pages, 500 B), then put k2 (2 pages, 500 B) at t=10, then get k1 at t=200.
    ops = [
        (0, ["p1", "put", "k1", 2, 500]),
        (10, ["p2", "put", "k2", 2, 500]),
        (200, ["g1", "get", "k1", 2, 500]),
    ]
    wb = _cache_workspace(
        ops,
        l1_pages=2,
        l2_pages=4,
        restore_bw=10,
        evict_bw=10,
        write_policy="write_back",
        evict_overhead_ns=30,
    ).run()
    none_pol = _cache_workspace(
        ops,
        l1_pages=2,
        l2_pages=4,
        restore_bw=10,
        evict_bw=10,
        write_policy="none",
    ).run()

    # write_back stalls p2 by evict_overhead(30) + 500/10(50) = 80 ns -> p2 finishes at t=90,
    # then g1 at t=200 evicts dirty k2 (another 80 ns -> t=280) and restores k1 (50 ns -> t=330).
    assert wb["actor_reports"]["driver"]["completed"]["p2"]["completed_ns"] == 90
    assert wb["actor_reports"]["driver"]["completed"]["g1"]["outcome"] == "l2_restore"
    assert wb["actor_reports"]["driver"]["completed"]["g1"]["completed_ns"] == 330
    assert wb["actor_reports"]["cache"]["writebacks"] == 2
    assert wb["by_scope"]["node0"]["busy_ns"]["evict_setup"] == 60

    # write_policy="none" discards k1 immediately -> p2 finishes at t=10, g1 is a cold miss.
    assert none_pol["actor_reports"]["driver"]["completed"]["p2"]["completed_ns"] == 10
    assert none_pol["actor_reports"]["driver"]["completed"]["g1"]["outcome"] == "miss"
    assert none_pol["actor_reports"]["cache"]["writebacks"] == 0


def test_cli_replay_and_unreleased_pin_error(tmp_path):
    ops = [
        (0, ["p1", "put", "k1", 2, 400]),
        (10, ["p2", "put", "k2", 2, 400]),
        (100, ["g1", "get", "k1", 2, 400]),
    ]
    model = _cache_workspace(ops, l1_pages=2, l2_pages=4, write_policy="write_back").compile()
    path = tmp_path / "cache.json"
    model.save(path)

    loaded = Model.load(path)
    heap_out = replay(loaded, scheduler=HeapScheduler)
    assert heap_out["actor_reports"]["cache"]["l2_restores"] == 1

    cli_out = json.loads(
        subprocess.check_output([sys.executable, "-m", "infrarig", str(path)], text=True)
    )
    assert cli_out["actor_reports"]["cache"]["l2_restores"] == 1

    # Unreleased pin must fail the drain check in cache_report.
    leaked = _cache_workspace(
        [(0, ["p1", "put", "k1", 2, 400]), (5, ["pin1", "pin", "k1", 0, 0])],
        l1_pages=2,
        l2_pages=4,
        write_policy="none",
    )
    with pytest.raises(RuntimeError, match="unreleased cache pins"):
        leaked.run()


def test_tiered_cache_heap_simpy_equivalence():
    pytest.importorskip("simpy")
    ops = [
        (0, ["p1", "put", "k1", 2, 400]),
        (10, ["p2", "put", "k2", 2, 400]),
        (100, ["g1", "get", "k1", 2, 400]),
    ]
    model = _cache_workspace(ops, l1_pages=2, l2_pages=4, write_policy="write_back").compile()
    assert replay(model, scheduler=HeapScheduler) == replay(model, scheduler=SimPyScheduler)
