"""Tests for configurable open-loop, closed-loop multi-turn and mixed serving workloads."""

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from infragym import Model
from infragym.core.schedulers import HeapScheduler, SimPyScheduler
from infragym.library import GPU, Workspace, describe, device, replay
from infragym.library.blocks import (
    attention_op,
    closed_loop_source,
    curve_op,
    open_workload,
    request_source,
    serving_batcher,
)


def test_catalog_exposes_composable_batcher_and_workload_sources():
    catalog = describe()
    assert {
        "serving_batcher@1",
        "request_source@1",
        "open_workload@1",
        "closed_loop_source@1",
    } <= catalog.keys()
    sb = catalog["serving_batcher@1"]
    assert sb["inputs"]["arrive"]["external"] is False
    assert sb["inputs"]["arrive"]["fanin"] is True
    assert sb["outputs"]["completed"]["fanout"] is True
    assert sb["outputs"]["completed"]["schema"] == "request_done@1"
    assert catalog["closed_loop_source@1"]["inputs"]["arrive"]["schema"] == "session@1"


def test_closed_loop_context_accumulation_clamping_and_think_spans():
    def run_case(*, accumulate: bool, max_ctx: int):
        w = Workspace(stages=["think", "compute"])
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 64)
        clients = w.add(
            "clients",
            closed_loop_source(
                accumulate_context=accumulate,
                max_context_tokens=max_ctx,
                think_jitter_ns=0,
                seed=0,
            ),
            scope="clients",
        )
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=128, max_num_seqs=4, page_size=16),
            scope="gpu0",
        )
        op = w.add(
            "op",
            curve_op(dev.compute(), ref_compute_rate=100, base_ns=10, prefill_points=[[64, 64]]),
            scope="gpu0",
        )
        w.connect(clients["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.connect(sched["completed"], clients["done"])
        # turns=4, base=32, new_per_turn=16, max_new=8, think=50.
        w.send(0, clients["arrive"], ["s1", 4, 32, 16, 8, 50, "chat_s1", 128, 0])
        return w.run()

    grown = run_case(accumulate=True, max_ctx=70)
    s1 = grown["actor_reports"]["clients"]["sessions"]["s1"]
    assert [t["prompt_tokens"] for t in s1["turns"]] == [32, 56, 70, 70]
    assert s1["clamped_turns"] == 2
    assert s1["total_think_ns"] == 150
    assert grown["by_scope"]["clients"]["busy_ns"]["think"] == 150

    fixed = run_case(accumulate=False, max_ctx=70)
    s1_fixed = fixed["actor_reports"]["clients"]["sessions"]["s1"]
    assert [t["prompt_tokens"] for t in s1_fixed["turns"]] == [32, 32, 32, 32]
    assert s1_fixed["clamped_turns"] == 0


def test_closed_loop_think_jitter_is_bounded_and_deterministic():
    def run_with_seed(seed: int):
        w = Workspace(stages=["think", "compute"])
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 32)
        clients = w.add(
            "clients",
            closed_loop_source(
                accumulate_context=False,
                max_context_tokens=0,
                think_jitter_ns=40,
                seed=seed,
            ),
            scope="clients",
        )
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=4, page_size=16),
            scope="gpu0",
        )
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=10), scope="gpu0")
        w.connect(clients["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.connect(sched["completed"], clients["done"])
        w.send(0, clients["arrive"], ["agent0", 5, 16, 0, 2, 100, "", 64, 0])
        return w.compile()

    m7 = run_with_seed(7)
    heap7 = replay(m7, scheduler=HeapScheduler)

    think7 = heap7["actor_reports"]["clients"]["sessions"]["agent0"]["total_think_ns"]
    # 4 think intervals each in [60, 140] -> total in [240, 560].
    assert 240 <= think7 <= 560

    m8 = run_with_seed(8)
    think8 = replay(m8)["actor_reports"]["clients"]["sessions"]["agent0"]["total_think_ns"]
    assert think7 != think8


def test_mixed_open_tidal_closed_loop_and_trace_sources_with_session_timeout_rate(tmp_path):
    w = Workspace(stages=["think", "launch", "attention"])
    dev = w.add("gpu0", device(GPU(compute=1000, memory=2000)))
    kv = w.pool("kv", "page", 128)

    bg = w.add(
        "bg_open",
        open_workload(
            mode="phases",
            phases=[[0, 100, 3], [250, 20, 4]],
            profiles=[[3, 32, 4, 128, 5000], [1, 128, 4, 128, 5000]],
            prefix_pool=["sys_a", "sys_b"],
            seed=42,
        ),
        scope="open_clients",
    )
    agents = w.add(
        "agents",
        closed_loop_source(
            accumulate_context=True,
            max_context_tokens=256,
            think_jitter_ns=10,
            seed=11,
        ),
        scope="agent_clients",
    )
    trace_src = w.add("vip_trace", request_source(), scope="vip")

    sched = w.add(
        "sched",
        serving_batcher(
            kv,
            max_num_batched_tokens=64,
            max_num_seqs=16,
            page_size=16,
            chunked_prefill=True,
            policy="decode_first",
        ),
        scope="gpu0",
    )
    op = w.add(
        "op",
        attention_op(
            dev.compute("attention"),
            dev.memory(),
            flops_per_token=2000,
            attention_flops_per_kv_token=64,
            weight_bytes=10000,
            kv_bytes_per_token=128,
            launch_overhead_ns=5,
        ),
        scope="gpu0",
    )

    for src in (bg, agents, trace_src):
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])

    w.send(0, bg["begin"], 1)
    # strict_agent has tight 50 ns SLO -> will violate; relaxed_agent has generous SLO -> meets SLO.
    w.send(10, agents["arrive"], ["strict_agent", 3, 32, 16, 4, 40, "s_strict", 128, 50])
    w.send(10, agents["arrive"], ["relaxed_agent", 3, 32, 16, 4, 40, "s_relax", 128, 500_000])
    w.send(50, trace_src["arrive"], ["vip_0", 48, 3, "vip", 128, 500_000])

    model = w.compile()
    path = tmp_path / "mixed.json"
    trace_path = tmp_path / "mixed.perfetto.json"
    model.save(path)

    loaded = Model.load(path)
    heap_out = replay(loaded, scheduler=HeapScheduler)

    bg_rep = heap_out["actor_reports"]["bg_open"]
    ag_rep = heap_out["actor_reports"]["agents"]
    vip_rep = heap_out["actor_reports"]["vip_trace"]

    assert bg_rep["generated"] == 7
    assert vip_rep["total_requests"] == 1
    assert ag_rep["sessions_total"] == 2
    assert ag_rep["sessions_with_timeout"] == 1
    assert ag_rep["session_timeout_rate"] == Fraction(1, 2)
    assert ag_rep["sessions"]["strict_agent"]["session_timed_out"] is True
    assert ag_rep["sessions"]["relaxed_agent"]["session_timed_out"] is False
    assert ag_rep["turns_total"] == 6
    assert ag_rep["turn_timeouts"] == 3
    assert ag_rep["turn_timeout_rate"] == Fraction(1, 2)

    # Verify standalone CLI replay + Perfetto export includes agent think spans.
    cli_raw = subprocess.check_output(
        [sys.executable, "-m", "infragym", str(path), "--export-trace", str(trace_path)],
        text=True,
    )
    cli_rep = json.loads(cli_raw)
    assert cli_rep["actor_reports"]["agents"]["session_timeout_rate"] == "1/2"
    trace_doc = json.loads(trace_path.read_text(encoding="utf-8"))
    cats = {e.get("cat") for e in trace_doc["traceEvents"] if e.get("ph") == "X"}
    assert {"think", "attention", "launch"} <= cats


def test_workloads_heap_simpy_equivalence():
    pytest.importorskip("simpy")
    w = Workspace(stages=["think", "compute"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=200)))
    kv = w.pool("kv", "page", 64)
    bg = w.add(
        "bg",
        open_workload(
            mode="phases",
            phases=[[0, 20, 2], [80, 10, 2]],
            profiles=[[1, 16, 2, 64, 1000]],
            seed=7,
        ),
        scope="clients",
    )
    agents = w.add(
        "agents",
        closed_loop_source(
            accumulate_context=True,
            max_context_tokens=64,
            think_jitter_ns=20,
            seed=11,
        ),
        scope="clients",
    )
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=4, page_size=16),
        scope="gpu0",
    )
    op = w.add(
        "op",
        curve_op(dev.compute(), ref_compute_rate=100, base_ns=10, stage="compute"),
        scope="gpu0",
    )
    for src in (bg, agents):
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.send(0, bg["begin"], 1)
    w.send(0, agents["arrive"], ["a0", 3, 16, 8, 2, 60, "s0", 64, 500])
    model = w.compile()
    assert replay(model, scheduler=HeapScheduler) == replay(model, scheduler=SimPyScheduler)


def test_open_workload_poisson_and_constant_modes_and_validation():
    for mode in ("constant", "poisson"):
        w = Workspace()
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 32)
        src = w.add(
            "src",
            open_workload(
                mode=mode,
                count=5,
                interval_ns=50,
                profiles=[[1, 16, 2, 64, 0]],
                seed=123,
            ),
        )
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=8))
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=5))
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.send(0, src["begin"], 1)
        out = w.run()
        assert out["actor_reports"]["src"]["generated"] == 5

    # Invalid phases/profiles rejected at compile time.
    w_bad = Workspace()
    dev = w_bad.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w_bad.pool("kv", "page", 8)
    src = w_bad.add("src", open_workload(mode="phases", phases=[], profiles=[[1, 16, 2, 64, 0]]))
    sched = w_bad.add("sched", serving_batcher(kv, max_num_batched_tokens=32, max_num_seqs=4))
    op = w_bad.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=5))
    w_bad.connect(src["send"], sched["arrive"])
    w_bad.connect(sched["completed"], src["done"])
    w_bad.connect(sched["dispatch"], op["work"])
    w_bad.connect(op["done"], sched["step_done"])
    with pytest.raises(ValueError, match="at least one phase"):
        w_bad.compile()
