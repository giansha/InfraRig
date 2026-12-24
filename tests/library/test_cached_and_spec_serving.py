"""Tests for fcfs scheduling, prefix_cache@1, cached_serving_batcher@1, and speculative decoding."""

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from infrarig import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, Workspace, describe, device, replay
from infrarig.library.blocks import (
    attention_op,
    cached_serving_batcher,
    closed_loop_source,
    curve_op,
    prefix_cache,
    request_source,
    serving_batcher,
    tiered_cache,
)


def test_catalog_exposes_cached_batcher_prefix_cache_and_spec_params():
    catalog = describe()
    assert {"cached_serving_batcher@1", "prefix_cache@1"} <= catalog.keys()
    cb = catalog["cached_serving_batcher@1"]
    assert set(cb["inputs"]) == {"arrive", "step_done", "cache_res"}
    assert set(cb["outputs"]) == {"dispatch", "completed", "cache_req"}
    assert "fcfs" in cb["provides"]
    assert "speculative_decoding" in cb["provides"]
    assert "spec_draft_tokens" in cb["param_specs"]
    pc = catalog["prefix_cache@1"]
    assert set(pc["requires"]) == {"l1_pool"}
    assert pc["inputs"]["request"]["schema"] == "cache_op@1"
    assert pc["outputs"]["result"]["schema"] == "cache_slice@1"


def test_fcfs_policy_preserves_arrival_order_between_running_prefill_and_decode():
    # r_early (t=0, prompt=4, max_new=3) enters decode in step 1 while r_late (t=0, prompt=20, max_new=2)
    # is admitted in the same step (budget=8 -> r_early takes 4, r_late takes 4 with 16 remaining).
    # In step 2 (budget=8):
    # - prefill_first starves r_early's decode to give all 8 tokens to r_late's prefill.
    # - fcfs respects arrival order: gives r_early 1 decode token first, then 7 tokens to r_late.
    def run_policy(policy: str):
        w = Workspace(stages=["compute"])
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 32)
        src = w.add("src", request_source())
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=8,
                max_num_seqs=2,
                page_size=4,
                chunked_prefill=True,
                policy=policy,
            ),
            scope="gpu0",
        )
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=10), scope="gpu0")
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        w.send(0, src["arrive"], ["r_early", 4, 3, "", 16, 0])
        w.send(0, src["arrive"], ["r_late", 20, 2, "", 16, 0])
        return w.run()["actor_reports"]["sched"]["requests"]

    pf = run_policy("prefill_first")
    fcfs = run_policy("fcfs")
    assert fcfs["r_early"]["completed_ns"] < pf["r_early"]["completed_ns"]
    assert fcfs["r_early"]["max_itl_ns"] < pf["r_early"]["max_itl_ns"]


def test_cached_serving_batcher_with_prefix_cache_skips_prefill_and_grows_multiturn():
    # Single-GPU RadixCache (prefix_cache@1) sharing kv_pool with cached_serving_batcher@1.
    # A 3-turn closed-loop session with accumulate_context=True:
    # - Turn 1: prompt=128, gen=8 -> cold miss, caches (128+8)//16 = 8 pages (128 tokens).
    # - Turn 2: prompt=128+8+32=168 -> hits 8 pages (128 cached), prefills only 40 new tokens!
    #   After Turn 2 completes (168+8=176 -> 11 pages), cache upgrades key to 11 pages (176 tokens).
    # - Turn 3: prompt=176+32=208 -> hits 11 pages (176 cached), prefills only 32 new tokens!
    w = Workspace(stages=["think", "compute"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w.pool("kv", "page", 24)
    clients = w.add(
        "clients",
        closed_loop_source(accumulate_context=True, stage="think"),
        scope="clients",
    )
    cache = w.add("radix", prefix_cache(kv), scope="gpu0")
    sched = w.add(
        "sched",
        cached_serving_batcher(
            kv,
            max_num_batched_tokens=256,
            max_num_seqs=2,
            page_size=16,
            policy="fcfs",
        ),
        scope="gpu0",
    )
    # 10 ns per prefill token, 1 ns per decode token -> huge TTFT drop when cached tokens are skipped.
    op = w.add(
        "op",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            prefill_points=[[1, 10]],
            decode_points=[[1, 1]],
            stage="compute",
        ),
        scope="gpu0",
    )
    w.connect(clients["send"], sched["arrive"])
    w.connect(sched["completed"], clients["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])

    w.send(0, clients["arrive"], ["chat0", 3, 128, 32, 8, 50, "sess_chat0", 64, 0])
    out = w.run()
    srep = out["actor_reports"]["sched"]
    crep = out["actor_reports"]["radix"]

    assert srep["cache_misses"] == 1
    assert srep["cache_l1_hits"] == 2
    assert crep["puts"] == 3
    reqs = srep["requests"]
    assert reqs["clients_chat0_t1"]["cached_prefix_tokens"] == 0
    assert reqs["clients_chat0_t1"]["ttft_ns"] == 128 * 10
    assert reqs["clients_chat0_t2"]["cached_prefix_tokens"] == 128
    assert reqs["clients_chat0_t2"]["ttft_ns"] == 40 * 10
    assert reqs["clients_chat0_t3"]["cached_prefix_tokens"] == 176
    assert reqs["clients_chat0_t3"]["ttft_ns"] == 32 * 10


def test_cached_batcher_evicts_idle_prefix_blocks_on_shared_kv_pool_pressure():
    # Unified kv_pool has 8 pages (page_size=16 -> 128 tokens total).
    # r1 (prompt=96, gen=2 -> caches 6 pages in prefix_cache).
    # r2 (different prefix, prompt=96, gen=2 -> needs 6 pages, only 2 free -> must trigger evict!).
    w = Workspace(stages=["compute"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w.pool("kv", "page", 8)
    src = w.add("src", request_source())
    cache = w.add("radix", prefix_cache(kv), scope="gpu0")
    sched = w.add(
        "sched",
        cached_serving_batcher(kv, max_num_batched_tokens=128, max_num_seqs=2, page_size=16),
        scope="gpu0",
    )
    op = w.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=10), scope="gpu0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])

    w.send(0, src["arrive"], ["r1", 96, 2, "p_a", 64, 0])
    w.send(100, src["arrive"], ["r2", 96, 2, "p_b", 64, 0])
    out = w.run()

    assert out["actor_reports"]["sched"]["cache_evict_requests"] >= 1
    assert out["actor_reports"]["radix"]["l1_evictions"] >= 1
    assert out["actor_reports"]["sched"]["preemptions"] == 0
    assert set(out["actor_reports"]["sched"]["requests"]) == {"r1", "r2"}


def test_cached_serving_batcher_with_tiered_cache_hicache_l2_restore_and_cli(tmp_path):
    # SGLang HiCache end-to-end: L1 has 4 pages (64 tokens), L2 Host has 16 pages.
    # r1 (p_sys, 64 tok -> 4 pages) populates L1 and write_through to L2.
    # r2 (p_other, 64 tok -> 4 pages) evicts p_sys from L1 (still in L2).
    # r3 (p_sys, 80 tok) triggers blocking L2->L1 restore (64 cached + 16 new) over PCIe!
    w = Workspace(
        stages=["compute", "restore_setup", "restore", "write_through"],
        overlap=["compute", "restore"],
    )
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    l1_kv = w.pool("kv_l1", "page", 6)  # holds 4 cached pages + 2 incremental pages
    l2_host = w.pool("kv_l2", "page", 16)
    pcie = w.flow("pcie", "B/ns", 10)
    src = w.add("src", request_source())
    cache = w.add(
        "hicache",
        tiered_cache(
            l1_kv,
            l2_host,
            pcie,
            write_policy="write_through",
            restore_overhead_ns=20,
        ),
        scope="gpu0",
    )
    sched = w.add(
        "sched",
        cached_serving_batcher(
            l1_kv,
            max_num_batched_tokens=128,
            max_num_seqs=2,
            page_size=16,
            policy="fcfs",
        ),
        scope="gpu0",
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
        scope="gpu0",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])

    # r1 caches 4 pages (64 tok * 10 B = 640 B -> 64 ns PCIe transfer).
    w.send(0, src["arrive"], ["r1", 64, 1, "p_sys", 10, 0])
    # Wait for r1 + async write_through to complete, then r2 (64 tok) evicts p_sys from L1.
    w.send(1000, src["arrive"], ["r2", 64, 1, "p_other", 10, 0])
    # At t=2500, r3 arrives with p_sys and 80 tokens -> restores 4 pages (64 tok) from L2:
    # restore = 20 ns setup + 640/10 = 84 ns, plus 16 new tokens * 10 ns = 160 ns -> TTFT = 244 ns!
    w.send(2500, src["arrive"], ["r3", 80, 1, "p_sys", 10, 0])

    model = w.compile()
    path = tmp_path / "hicache_serving.json"
    model.save(path)
    out = replay(Model.load(path), scheduler=HeapScheduler)

    srep = out["actor_reports"]["sched"]
    crep = out["actor_reports"]["hicache"]
    assert srep["cache_l2_restores"] == 1
    assert crep["l2_restores"] == 1
    assert srep["requests"]["r3"]["cached_prefix_tokens"] == 64
    assert srep["requests"]["r3"]["ttft_ns"] == 244

    cli_out = json.loads(
        subprocess.check_output([sys.executable, "-m", "infrarig", str(path)], text=True)
    )
    assert cli_out["actor_reports"]["sched"]["cache_l2_restores"] == 1


def test_speculative_decoding_speedup_and_high_concurrency_crossover():
    # Low concurrency (memory-bound): verifying 4 tokens per step costs barely more than 1 token,
    # so spec_draft_tokens=3 (accepting ~3 tokens/step) drastically reduces decode steps and TPOT.
    # High concurrency (compute-bound): verifying 4*N tokens saturates SM FLOPs and flips slower.
    def run_serving(concurrency: int, spec_draft: int, weights: list[int]):
        w = Workspace(stages=["attention"])
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 256)
        src = w.add("src", request_source())
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=256,
                max_num_seqs=concurrency,
                page_size=16,
                policy="fcfs",
                spec_draft_tokens=spec_draft,
                spec_accept_weights=weights,
                seed=42,
            ),
            scope="gpu0",
        )
        # Weight read = 10_000 B (100 ns HBM floor); each token = 1_000 FLOP (10 ns SM).
        # At bs=1: 1 token -> max(10, 100)=100 ns; 4 verify tokens -> max(40, 100)=100 ns (FREE!).
        # At bs=12: 12 tokens -> max(120, 100)=120 ns; 48 verify tokens -> max(480, 100)=480 ns (4x!).
        op = w.add(
            "op",
            attention_op(
                dev.compute("attention"),
                dev.memory(),
                flops_per_token=1_000,
                attention_flops_per_kv_token=0,
                weight_bytes=10_000,
                kv_bytes_per_token=1,
            ),
            scope="gpu0",
        )
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        for i in range(concurrency):
            w.send(0, src["arrive"], [f"r{i}", 16, 25, "", 1, 0])
        return w.run()

    # Weights [0, 1, 1, 0] -> accept 2 or 3 tokens per step (mean ~2.5) while verifying 4 tokens.
    low_base = run_serving(1, 0, [])
    low_spec = run_serving(1, 3, [0, 1, 1, 0])
    assert low_spec["simulation_end_ns"] < low_base["simulation_end_ns"]
    srep = low_spec["actor_reports"]["sched"]
    assert Fraction(2) <= srep["avg_accept_length"] <= Fraction(3)
    assert srep["spec_verify_tokens"] > srep["spec_accepted_tokens"]
    assert len(srep["requests"]["r0"]["itl_ns"]) == 24

    # High concurrency bs=12 with low acceptance [1, 0, 0, 0] (always accepts 1 of 4 verified):
    # verifying 48 tokens saturates SM compute and flips speculative decoding slower!
    high_base = run_serving(12, 0, [])
    high_spec = run_serving(12, 3, [1, 0, 0, 0])
    assert high_spec["simulation_end_ns"] > high_base["simulation_end_ns"]


def test_cached_and_spec_serving_heap_simpy_equivalence():
    pytest.importorskip("simpy")
    w = Workspace(stages=["think", "compute"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w.pool("kv", "page", 32)
    clients = w.add("clients", closed_loop_source(accumulate_context=True, stage="think"))
    cache = w.add("radix", prefix_cache(kv), scope="gpu0")
    sched = w.add(
        "sched",
        cached_serving_batcher(
            kv,
            max_num_batched_tokens=128,
            max_num_seqs=2,
            page_size=16,
            policy="fcfs",
            spec_draft_tokens=3,
            spec_accept_weights=[10, 29, 31, 30],
            seed=7,
        ),
        scope="gpu0",
    )
    op = w.add(
        "op",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            base_ns=5,
            prefill_points=[[1, 10]],
            decode_points=[[1, 2], [8, 12]],
            stage="compute",
        ),
        scope="gpu0",
    )
    w.connect(clients["send"], sched["arrive"])
    w.connect(sched["completed"], clients["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.send(0, clients["arrive"], ["agent0", 2, 64, 16, 12, 30, "s0", 32, 0])
    model = w.compile()
    assert replay(model, scheduler=HeapScheduler) == replay(model, scheduler=SimPyScheduler)


def test_spec_serving_batcher_non_hybrid_zero_mixed_steps():
    from dataclasses import replace

    from infrarig import Emit
    from infrarig.library import components
    from infrarig.library.blocks import spec_serving_batcher

    w = Workspace(stages=["compute"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w.pool("kv", "page", 64)
    src = w.add("src", request_source())
    cache = w.add("cache", prefix_cache(kv), scope="gpu0")
    sched = w.add(
        "sched",
        spec_serving_batcher(
            kv,
            max_num_batched_tokens=8,
            max_num_seqs=2,
            page_size=4,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=False,
            spec_draft_tokens=3,
            spec_draft_steps=1,
            spec_accept_weights=[50, 30, 20, 0],
            seed=42,
        ),
        scope="gpu0",
    )
    target = w.add(
        "target",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            prefill_points=[[1, 10]],
            decode_points=[[1, 2], [8, 8]],
            stage="compute",
        ),
        scope="gpu0",
    )
    draft = w.add(
        "draft",
        curve_op(
            dev.compute(),
            ref_compute_rate=100,
            decode_points=[[1, 1], [8, 4]],
            stage="compute",
        ),
        scope="gpu0",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], target["work"])
    w.connect(target["done"], sched["step_done"])
    w.connect(sched["draft_dispatch"], draft["work"])
    w.connect(draft["done"], sched["draft_done"])
    w.send(0, src["arrive"], ["r0", 20, 4, "k0", 10, 0])
    w.send(0, src["arrive"], ["r1", 20, 4, "k1", 10, 0])
    model = w.compile()

    kinds = components()
    orig = kinds["spec_serving_batcher@1"]
    dispatches = []

    def attach(binding):
        react = orig.factory(binding)

        def step(state, event, view):
            updated, effects = react(state, event, view)
            dispatches.extend(
                e.payload for e in effects if isinstance(e, Emit) and e.port == "dispatch"
            )
            return updated, effects

        return step

    kinds["spec_serving_batcher@1"] = replace(orig, factory=attach)
    result = model.build(kinds).run()
    assert result.reason == "Completed"
    assert dispatches
    assert all(not (p > 0 and d > 0) for _, p, d, _, _, _ in dispatches)
