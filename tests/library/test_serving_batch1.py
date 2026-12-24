"""Tests for Batch 1 serving blocks: continuous_batcher@1, attention_op@1, curve_op@1."""

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from infrarig import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, Workspace, describe, device, replay
from infrarig.library.blocks import attention_op, continuous_batcher, curve_op


def _serving_workspace(
    *,
    requests,
    kv_pages=64,
    page_size=16,
    max_num_batched_tokens=64,
    max_num_seqs=8,
    chunked_prefill=True,
    policy="decode_first",
    allow_mixed_batch=True,
    use_curve=False,
    launch_overhead_ns=0,
    compute_rate=100,
    memory_rate=100,
):
    w = Workspace(stages=["launch", "attention", "compute"])
    dev = w.add("gpu0", device(GPU(compute=compute_rate, memory=memory_rate)))
    kv_pool = w.pool("kv_pool", "page", kv_pages)
    sched = w.add(
        "scheduler",
        continuous_batcher(
            kv_pool,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            allow_mixed_batch=allow_mixed_batch,
        ),
        scope="gpu0",
    )
    if use_curve:
        op = w.add(
            "op",
            curve_op(
                dev.compute(),
                ref_compute_rate=compute_rate,
                base_ns=10,
                prefill_points=[[16, 160], [64, 640]],
                decode_points=[[1, 20], [4, 80]],
                kv_points=[[64, 32], [256, 128]],
            ),
            scope="gpu0",
        )
    else:
        op = w.add(
            "op",
            attention_op(
                dev.compute("attention"),
                dev.memory(),
                flops_per_token=100,
                attention_flops_per_kv_token=10,
                weight_bytes=500,
                kv_bytes_per_token=10,
                launch_overhead_ns=launch_overhead_ns,
            ),
            scope="gpu0",
        )
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    for at_ns, payload in requests:
        w.send(at_ns, sched["arrive"], payload)
    return w


def test_catalog_exposes_batch1_contracts_and_schemas():
    catalog = describe()
    assert {"continuous_batcher@1", "attention_op@1", "curve_op@1"} <= catalog.keys()
    assert catalog["continuous_batcher@1"]["inputs"]["arrive"]["schema"] == "request@1"
    assert catalog["continuous_batcher@1"]["outputs"]["dispatch"]["schema"] == "batch@1"
    assert catalog["continuous_batcher@1"]["inputs"]["step_done"]["schema"] == "step_done@1"
    assert catalog["attention_op@1"]["inputs"]["work"]["schema"] == "batch@1"
    assert catalog["curve_op@1"]["inputs"]["work"]["schema"] == "batch@1"


def test_exact_hand_calculated_chunked_prefill_and_decode_with_launch_overhead():
    # Single request: prompt=10, max_new_tokens=2, max_num_batched_tokens=6, page_size=4.
    # Step 1 (prefill chunk 1): p=6, d=0, c=0, kv=6.
    #   prefill_pairs = 6*7/2 = 21. flops = 6*100 + 10*21 = 810.
    #   traffic = 500 + (6 + 6)*10 = 620. sm=100, hbm=100 -> compute = 810/100 = 81/10 ns.
    #   + launch_overhead_ns = 5 -> step 1 ends at 5 + 81/10 = 131/10 ns.
    # Step 2 (prefill chunk 2, produces token #1): p=4, d=0, c=6, kv=10.
    #   prefill_pairs = 4*6 + 4*5/2 = 34. flops = 4*100 + 10*34 = 740.
    #   traffic = 500 + (10 + 4)*10 = 640. compute = 740/100 = 37/5 ns.
    #   + launch = 5 -> step 2 takes 62/5 ns -> ttft = 131/10 + 124/10 = 255/10 = 51/2 ns.
    # Step 3 (decode, produces token #2): p=0, d=1, c=0, kv=11.
    #   decode_kv = 11. flops = 100 + 10*11 = 210.
    #   traffic = 500 + (11 + 1)*10 = 620. HBM-bound! compute = 620/100 = 31/5 ns.
    #   + launch = 5 -> step 3 takes 56/5 ns -> itl = 56/5 ns, end = 255/10 + 112/10 = 367/10 ns.
    w = _serving_workspace(
        requests=[(0, ["r1", 10, 2, "", 10, 100])],
        kv_pages=8,
        page_size=4,
        max_num_batched_tokens=6,
        launch_overhead_ns=5,
    )
    out = w.run()
    rep = out["actor_reports"]["scheduler"]
    assert rep["steps"] == 3
    assert rep["preemptions"] == 0
    r1 = rep["requests"]["r1"]
    assert r1["ttft_ns"] == Fraction(51, 2)
    assert r1["itl_ns"] == [Fraction(56, 5)]
    assert r1["max_itl_ns"] == Fraction(56, 5)
    assert r1["tpot_ns"] == Fraction(56, 5)
    assert r1["completed_ns"] == Fraction(367, 10)
    assert r1["slo_met"] is True
    assert out["by_scope"]["gpu0"]["busy_ns"]["launch"] == 15
    assert out["by_scope"]["gpu0"]["busy_ns"]["attention"] == Fraction(217, 10)


def test_evidence_e01_chunked_prefill_reduces_decode_itl_under_long_prompt():
    # Short request r_short starts at t=0 (prompt=4, max_new=6) and enters decode.
    # Long request r_long arrives during decode with prompt=256, max_new=1.
    # Compare vLLM V0-style (prefill_first, unchunked) vs V1-style (decode_first, chunked).
    reqs = [
        (0, ["r_short", 4, 6, "", 10, 0]),
        (10, ["r_long", 256, 1, "", 10, 0]),
    ]
    unchunked = _serving_workspace(
        requests=reqs,
        kv_pages=64,
        page_size=16,
        max_num_batched_tokens=32,
        chunked_prefill=False,
        policy="prefill_first",
    ).run()
    chunked = _serving_workspace(
        requests=reqs,
        kv_pages=64,
        page_size=16,
        max_num_batched_tokens=32,
        chunked_prefill=True,
        policy="decode_first",
    ).run()
    short_unchunked = unchunked["actor_reports"]["scheduler"]["requests"]["r_short"]
    short_chunked = chunked["actor_reports"]["scheduler"]["requests"]["r_short"]
    long_unchunked = unchunked["actor_reports"]["scheduler"]["requests"]["r_long"]
    long_chunked = chunked["actor_reports"]["scheduler"]["requests"]["r_long"]

    # Chunked prefill protects decode ITL sharply at the expense of slightly longer prompt TTFT.
    assert short_chunked["max_itl_ns"] < short_unchunked["max_itl_ns"] / 4
    assert long_chunked["ttft_ns"] > long_unchunked["ttft_ns"]


def test_kv_pool_exhaustion_triggers_lifo_preemption_and_exact_recompute():
    # page_size=4, kv_pool=3 pages (12 tokens total).
    # r1 (prompt=4, max_new=5 -> needs 8 tokens = 2 pages).
    # r2 (prompt=4, max_new=3 -> needs 6 tokens = 2 pages).
    # At step 1 both prefill (each holds 1 page -> 2/3 used).
    # At step 2 both decode (token #2, end_kv=5 -> each needs +1 page -> 2 needed, only 1 free!).
    # LIFO victim r2 is preempted (1 page freed, recomputed_tokens += 4), r1 continues and finishes,
    # then r2 re-enters from waiting front, recomputes 5 tokens (prompt 4 + 1 generated), emits
    # remaining 2 tokens without duplicating token #1, and completes cleanly.
    w = _serving_workspace(
        requests=[
            (0, ["r1", 4, 5, "", 10, 0]),
            (0, ["r2", 4, 3, "", 10, 0]),
        ],
        kv_pages=3,
        page_size=4,
        max_num_batched_tokens=16,
        max_num_seqs=4,
    )
    out = w.run()
    rep = out["actor_reports"]["scheduler"]
    assert rep["preemptions"] == 1
    assert rep["recomputed_tokens"] == 4
    assert len(rep["requests"]["r1"]["itl_ns"]) == 4
    assert len(rep["requests"]["r2"]["itl_ns"]) == 2
    assert rep["requests"]["r2"]["completed_ns"] > rep["requests"]["r1"]["completed_ns"]
    # Preemption stall is visible in r2's first ITL (between token #1 and recomputed token #2).
    assert rep["requests"]["r2"]["itl_ns"][0] > rep["requests"]["r2"]["itl_ns"][1]


def test_two_batchers_sharing_one_kv_pool_arbitrate_without_deadlock():
    # Two independent schedulers share a single 2-page kv_pool; each request needs 2 pages.
    w = Workspace()
    kv_pool = w.pool("shared_kv", "page", 2)
    for name in ("a", "b"):
        dev = w.add(f"gpu_{name}", device(GPU(compute=100, memory=100)))
        sched = w.add(
            f"sched_{name}",
            continuous_batcher(kv_pool, max_num_batched_tokens=16, max_num_seqs=2, page_size=4),
            scope=f"gpu_{name}",
        )
        op = w.add(
            f"op_{name}",
            curve_op(dev.compute(), ref_compute_rate=100, base_ns=10, prefill_points=[[8, 40]]),
            scope=f"gpu_{name}",
        )
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.send(0, sched["arrive"], [f"req_{name}", 8, 1, "", 10, 0])

    out = w.run()
    done_a = out["actor_reports"]["sched_a"]["requests"]["req_a"]["completed_ns"]
    done_b = out["actor_reports"]["sched_b"]["requests"]["req_b"]["completed_ns"]
    # Serialized on the shared 2-page KV pool: one finishes at 50 ns, the other at 100 ns.
    assert sorted([done_a, done_b]) == [50, 100]


def test_curve_op_exact_interpolation_extrapolation_and_sm_contention():
    # Solo calibration check: base_ns=10, prefill_points=[[16, 160], [64, 640]], kv_points=[[64, 32], [256, 128]].
    # Prompt=40 (midpoint between 16 and 64 -> 400 ns), kv=40 (<64 -> 40/64*32 = 20 ns).
    # Total solo_ns = 10 + 400 + 20 = 430 ns.
    solo = _serving_workspace(
        requests=[(0, ["r_mid", 40, 1, "", 10, 0])],
        use_curve=True,
        max_num_batched_tokens=64,
    ).run()
    assert solo["simulation_end_ns"] == 430

    # Extrapolation check: prompt=96 (>64, slope = (640-160)/(64-16) = 10 ns/tok -> 960 ns),
    # kv=96 (between 64 and 256, slope = 96/192 = 1/2 -> 32 + 16 = 48 ns). Total = 10 + 960 + 48 = 1018 ns.
    extrap = _serving_workspace(
        requests=[(0, ["r_big", 96, 1, "", 10, 0])],
        use_curve=True,
        max_num_batched_tokens=128,
    ).run()
    assert extrap["simulation_end_ns"] == 1018

    # Dynamic SM contention: two curve_op instances sharing one GPU SM run concurrently at t=0.
    # Each has solo_ns=430, so sharing 100% SM 50/50 makes both finish at 860 ns!
    w = Workspace()
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    for i in (0, 1):
        kv = w.pool(f"kv{i}", "page", 16)
        sched = w.add(
            f"s{i}",
            continuous_batcher(kv, max_num_batched_tokens=64, max_num_seqs=2, page_size=16),
            scope="gpu0",
        )
        op = w.add(
            f"op{i}",
            curve_op(
                dev.compute(),
                ref_compute_rate=100,
                base_ns=10,
                prefill_points=[[16, 160], [64, 640]],
                kv_points=[[64, 32], [256, 128]],
            ),
            scope="gpu0",
        )
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.send(0, sched["arrive"], [f"r{i}", 40, 1, "", 10, 0])
    contended = w.run()
    assert contended["simulation_end_ns"] == 860


def test_standalone_cli_replay(tmp_path):
    w = _serving_workspace(
        requests=[
            (0, ["r1", 20, 3, "", 10, 1000]),
            (5, ["r2", 40, 2, "", 10, 2000]),
        ],
        kv_pages=6,
        page_size=8,
        max_num_batched_tokens=16,
        launch_overhead_ns=4,
    )
    model = w.compile()
    path = tmp_path / "serving.json"
    model.save(path)

    loaded = Model.load(path)
    heap_out = replay(loaded, scheduler=HeapScheduler)

    cli_raw = subprocess.check_output([sys.executable, "-m", "infrarig", str(path)], text=True)
    cli_out = json.loads(cli_raw)
    assert (
        cli_out["actor_reports"]["scheduler"]["steps"]
        == heap_out["actor_reports"]["scheduler"]["steps"]
    )
    assert set(cli_out["actor_reports"]["scheduler"]["requests"]) == {"r1", "r2"}


def test_heap_simpy_equivalence():
    pytest.importorskip("simpy")
    model = _serving_workspace(
        requests=[
            (0, ["r1", 20, 3, "", 10, 1000]),
            (5, ["r2", 40, 2, "", 10, 2000]),
        ],
        kv_pages=6,
        page_size=8,
        max_num_batched_tokens=16,
        launch_overhead_ns=4,
    ).compile()
    assert replay(model, scheduler=HeapScheduler) == replay(model, scheduler=SimPyScheduler)


def test_validation_rejects_impossible_kv_and_bad_curve_tables():
    # Single request requires 4 pages, kv_pool has only 2 pages -> RuntimeError.
    with pytest.raises(RuntimeError, match="kv_pool"):
        _serving_workspace(
            requests=[(0, ["too_big", 16, 1, "", 10, 0])],
            kv_pages=2,
            page_size=4,
            max_num_batched_tokens=16,
        ).run()

    # Non-monotonic curve points rejected at compile time.
    w = Workspace()
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w.pool("kv", "page", 8)
    s = w.add("s", continuous_batcher(kv, max_num_batched_tokens=16, max_num_seqs=2))
    op = w.add(
        "op", curve_op(dev.compute(), ref_compute_rate=100, prefill_points=[[16, 100], [16, 200]])
    )
    w.connect(s["dispatch"], op["work"])
    w.connect(op["done"], s["step_done"])
    with pytest.raises(ValueError, match="strictly increasing"):
        w.compile()

    # Invalid request payload rejected at compile time.
    with pytest.raises(ValueError):
        _serving_workspace(requests=[(0, ["bad:id", 4, 1, "", 10, 0])]).compile()


def _capture_dispatches(model, scheduler_name="scheduler"):
    from dataclasses import replace

    from infrarig import Emit
    from infrarig.library import components

    kinds = components()
    kind = model.document["components"][scheduler_name]["type"]
    original = kinds[kind]
    dispatches = []

    def attach(binding):
        react = original.factory(binding)

        def step(state, event, view):
            updated, effects = react(state, event, view)
            dispatches.extend(
                e.payload for e in effects if isinstance(e, Emit) and e.port == "dispatch"
            )
            return updated, effects

        return step

    kinds[kind] = replace(original, factory=attach)
    result = model.build(kinds).run()
    assert result.reason == "Completed"
    return dispatches


def test_non_hybrid_batching_prefill_first_decode_first_and_fcfs():
    has_simpy = True
    try:
        import simpy  # noqa: F401
    except ImportError:
        has_simpy = False
    for policy in ("prefill_first", "decode_first", "fcfs"):
        model = _serving_workspace(
            requests=[
                (0, ["r0", 8, 2, "", 10, 0]),
                (0, ["r1", 8, 2, "", 10, 0]),
            ],
            kv_pages=64,
            page_size=4,
            max_num_batched_tokens=6,
            max_num_seqs=2,
            chunked_prefill=True,
            policy=policy,
            allow_mixed_batch=False,
        ).compile()
        dispatches = _capture_dispatches(model)
        assert dispatches, f"expected dispatches for {policy}"
        for _, p, d, _, _, _ in dispatches:
            assert not (p > 0 and d > 0), f"mixed batch leaked under {policy}: p={p}, d={d}"
        if has_simpy:
            assert replay(model, scheduler=HeapScheduler) == replay(model, scheduler=SimPyScheduler)


def test_non_hybrid_fcfs_skips_incompatible_running_and_completes():
    # r0 finishes prefill (6 tok) in step 1 while r1 still needs prefill (2 tok left).
    # Under non-hybrid fcfs with r0 ahead in running, step 2 picks r0 decode and must
    # exclude r1 prefill, then step 3 picks r1 prefill and completes cleanly.
    model = _serving_workspace(
        requests=[
            (0, ["r0", 6, 3, "", 10, 0]),
            (0, ["r1", 8, 2, "", 10, 0]),
        ],
        kv_pages=64,
        page_size=4,
        max_num_batched_tokens=6,
        max_num_seqs=2,
        chunked_prefill=True,
        policy="fcfs",
        allow_mixed_batch=False,
    ).compile()
    dispatches = _capture_dispatches(model)
    assert all(not (p > 0 and d > 0) for _, p, d, _, _, _ in dispatches)
    out = replay(model, scheduler=HeapScheduler)
    assert set(out["actor_reports"]["scheduler"]["requests"]) == {"r0", "r1"}


def test_non_hybrid_rejects_non_bool_allow_mixed_batch():
    with pytest.raises(ValueError):
        _serving_workspace(
            requests=[(0, ["r0", 8, 2, "", 10, 0])],
            allow_mixed_batch=0,
        ).run()
    with pytest.raises(ValueError):
        _serving_workspace(
            requests=[(0, ["r0", 8, 2, "", 10, 0])],
            allow_mixed_batch="false",
        ).run()


def test_non_hybrid_kv_preemption_drains_cleanly():
    model = _serving_workspace(
        requests=[
            (0, ["r0", 8, 3, "", 10, 0]),
            (0, ["r1", 8, 3, "", 10, 0]),
            (0, ["r2", 8, 3, "", 10, 0]),
        ],
        kv_pages=4,
        page_size=4,
        max_num_batched_tokens=16,
        max_num_seqs=3,
        chunked_prefill=True,
        policy="prefill_first",
        allow_mixed_batch=False,
    ).compile()
    dispatches = _capture_dispatches(model)
    assert all(not (p > 0 and d > 0) for _, p, d, _, _, _ in dispatches)
    rep = replay(model, scheduler=HeapScheduler)["actor_reports"]["scheduler"]
    assert rep["preemptions"] >= 1
    assert set(rep["requests"]) == {"r0", "r1", "r2"}


def test_batcher_json_without_allow_mixed_batch_stays_backward_compatible():
    model = _serving_workspace(
        requests=[
            (0, ["r0", 10, 3, "", 10, 0]),
            (0, ["r1", 10, 3, "", 10, 0]),
        ],
        kv_pages=64,
        page_size=4,
        max_num_batched_tokens=8,
        max_num_seqs=2,
        chunked_prefill=True,
        policy="fcfs",
        allow_mixed_batch=True,
    ).compile()
    doc = model.document
    doc["components"]["scheduler"]["params"].pop("allow_mixed_batch", None)
    legacy = Model(doc)
    legacy_out = replay(legacy, scheduler=HeapScheduler)
    current_out = replay(model, scheduler=HeapScheduler)
    legacy_out.pop("sha256", None)
    current_out.pop("sha256", None)
    assert legacy_out == current_out
