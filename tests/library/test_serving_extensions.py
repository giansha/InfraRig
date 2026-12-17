"""Tests for serving extensions: auto-stages, topology resources, ingress, sparse attn, transfer,
two-stage speculative decoding (Option B), and hybrid state-pool admission gating."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from infrarig import Model, SimPyScheduler
from infrarig.analysis import RooflineGap, export_dot, export_mermaid, roofline_gap
from infrarig.library import (
    BF16,
    FP8,
    FP16,
    FP32,
    GPU,
    NVFP4,
    W4A16_G128,
    CalibrationStore,
    DispatchSpec,
    EfficiencySpec,
    MemoryBudget,
    ModelArch,
    QuantPolicy,
    QuantRule,
    Workspace,
    derive_layer_params,
    device,
    estimate_memory_budget,
    replay,
    subsystem,
)
from infrarig.library.blocks import (
    attention_op,
    batch_transfer_op,
    cached_serving_batcher,
    closed_loop_source,
    curve_op,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    launch_overhead_op,
    linear_attn_op,
    prefix_cache,
    request_ingress,
    request_source,
    serving_batcher,
    spec_serving_batcher,
    state_pool_gate,
    step_finish,
    tiered_cache,
)


def _trivial_gpu():
    return GPU(
        compute=1_000,
        memory=1_000,
        compute_rates={"fp8": 2_000, "fp4": 4_000},
        memory_bytes=32 * 1024**3,
        dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=10, graph_launch_ns=2),
    )


def test_replay_auto_discovers_fine_grained_stages_without_metadata(tmp_path):
    w = Workspace()  # No stages=... specified
    dev = w.add("gpu0", device(_trivial_gpu()))
    kv = w.pool("kv", "page", 256)
    src = w.add("src", request_source(), scope="client")
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=512, max_num_seqs=2, page_size=16),
        scope="gpu0",
    )
    launch = w.add(
        "launch",
        launch_overhead_op(
            kernels_per_step=10,
            eager_per_kernel_ns=5,
            graph_replay_ns=2,
            graph_max_tokens=4,
            prefill_fixed_host_ns=100,
            decode_fixed_host_ns=20,
        ),
        scope="gpu0",
    )
    gqa = w.add(
        "gqa",
        gqa_attention_op(
            dev.compute("attention"),
            dev.memory(),
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=64,
            layers=2,
        ),
        scope="gpu0",
    )
    fin = w.add("fin", step_finish(), scope="gpu0")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], launch["work"])
    w.connect(launch["next"], gqa["work"])
    w.connect(gqa["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.send(0, src["arrive"], ["r0", 32, 3, "", 128, 0])

    model = w.compile()
    report = replay(model)
    gpu_busy = report["by_scope"]["gpu0"]["busy_ns"]
    assert gpu_busy["launch"] > 0
    assert gpu_busy["gqa_attention"] > 0
    assert report["global"]["busy_ns"]["launch"] == gpu_busy["launch"]
    assert report["global"]["busy_ns"]["gqa_attention"] == gpu_busy["gqa_attention"]

    # Verify batcher_report includes prompt_tokens & generated_tokens matching request_source.
    s_req = report["actor_reports"]["sched"]["requests"]["r0"]
    c_req = report["actor_reports"]["src"]["requests"]["r0"]
    assert s_req["prompt_tokens"] == c_req["prompt_tokens"] == 32
    assert s_req["generated_tokens"] == c_req["generated_tokens"] == 3

    # Verify CLI replay matches and produces non-zero by_scope stats.
    path = tmp_path / "auto_stages.json"
    model.save(path)
    out = subprocess.check_output([sys.executable, "-m", "infrarig", str(path)], text=True)
    cli_rep = json.loads(out)
    assert Fraction(cli_rep["by_scope"]["gpu0"]["busy_ns"]["gqa_attention"]) > 0
    assert Fraction(cli_rep["by_scope"]["gpu0"]["busy_ns"]["launch"]) > 0


def test_topology_export_show_resources_modes_and_cli(tmp_path):
    w = Workspace()
    dev = w.add("gpu0", device(_trivial_gpu()))
    l1 = w.pool("kv_pool", "page", 64)
    l2 = w.pool("host_kv", "page", 128)
    _orphan = w.pool("unused_pool", "page", 16)
    h2d = w.flow("pcie_h2d", "B/ns", 32)
    d2h = w.flow("pcie_d2h", "B/ns", 32)

    src = w.add("src", request_source(), scope="client")
    sched = w.add(
        "sched",
        cached_serving_batcher(l1, max_num_batched_tokens=64, max_num_seqs=2, page_size=16),
        scope="gpu0",
    )
    hc = w.add("hicache", tiered_cache(l1, l2, h2d, evict_link=d2h), scope="host")
    op = w.add(
        "op",
        curve_op(dev.compute(), ref_compute_rate=1_000, base_ns=100),
        scope="gpu0",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], hc["request"])
    w.connect(hc["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.send(0, src["arrive"], ["r0", 16, 1, "p0", 64, 0])

    model = w.compile()
    doc = model.document

    # Default ("bound") includes single-user host_kv, pcie_h2d, pcie_d2h, excludes unused_pool.
    mmd_bound = export_mermaid(doc)
    for res in ("kv_pool", "host_kv", "pcie_h2d", "pcie_d2h"):
        assert res in mmd_bound
    assert "unused_pool" not in mmd_bound

    # "shared" only includes resources bound by >= 2 actors (kv_pool).
    mmd_shared = export_mermaid(doc, show_resources="shared")
    assert "kv_pool" in mmd_shared
    assert "host_kv" not in mmd_shared
    assert "pcie_h2d" not in mmd_shared

    # "all" includes even unbound resources; "none" hides all resources.
    assert "unused_pool" in export_mermaid(doc, show_resources="all")
    assert "kv_pool" not in export_mermaid(doc, show_resources="none")
    assert "host_kv" in export_dot(doc)
    assert "host_kv" not in export_dot(doc, show_resources="shared")

    # Verify CLI --show-resources flag.
    model_path = tmp_path / "m.json"
    mmd_default = tmp_path / "default.mmd"
    mmd_sh = tmp_path / "shared.mmd"
    model.save(model_path)
    subprocess.check_call(
        [sys.executable, "-m", "infrarig", str(model_path), "--export-mermaid", str(mmd_default)],
        stdout=subprocess.DEVNULL,
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "infrarig",
            str(model_path),
            "--export-mermaid",
            str(mmd_sh),
            "--show-resources",
            "shared",
        ],
        stdout=subprocess.DEVNULL,
    )
    assert "host_kv" in mmd_default.read_text(encoding="utf-8")
    assert "host_kv" not in mmd_sh.read_text(encoding="utf-8")


def test_hf_config_parses_output_gate_type_and_sparse_indexer_geometry():
    cfg = {
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "output_gate_type": "sigmoid",
            "indexer_budget": 2048,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
        }
    }
    arch = ModelArch.from_hf_config(cfg)
    assert arch.attn_q_gate is True
    assert arch.attn_kv_budget == 2048
    assert arch.indexer_num_heads == 4
    assert arch.indexer_kv_heads == 1
    assert arch.indexer_head_dim == 128
    assert arch.indexer_compress_ratio == 4

    quant = QuantPolicy(
        weight=NVFP4,
        activation=BF16,
        kv_cache=NVFP4,
        overrides={"attn_indexer": QuantRule(weight=FP8, activation=FP8)},
    )
    params = derive_layer_params(
        arch,
        _trivial_gpu(),
        quant,
        prefill_fixed_host_ns=5_000,
        decode_fixed_host_ns=500,
    )
    # With attn_q_gate=True, Q projection doubles: 2*q_dim + 2*kv_dim + q_dim = 3*4096 + 2*512 = 13312.
    assert params["full_proj"]["out_features"] == 13_312
    assert params["gqa_attention"]["kv_budget"] == 2048
    assert params["gqa_attention"]["kv_stride"] == 1
    assert params["gqa_attention"]["include_pv"] is True
    assert params["gqa_attention"]["tile_union_factor"] == 1
    assert params["attn_indexer"]["num_q_heads"] == 4
    assert params["attn_indexer"]["kv_stride"] == 4
    assert params["attn_indexer"]["kv_bits"] == 8
    assert params["attn_indexer"]["include_pv"] is False
    assert params["attn_indexer"]["tile_union_factor"] == 1
    assert params["launch"]["prefill_fixed_host_ns"] == 5_000
    assert params["launch"]["decode_fixed_host_ns"] == 500

    # Rational attn_tile_union_factor propagates cleanly to gqa_attention only (not indexer).
    union_params = derive_layer_params(
        arch, _trivial_gpu(), quant, attn_tile_union_factor=Fraction(3, 2)
    )
    assert union_params["gqa_attention"]["tile_union_factor"] == "3/2"
    assert union_params["attn_indexer"]["tile_union_factor"] == 1

    # output_gate_type="none" keeps attn_q_gate=False; sliding window works when enabled.
    sw_cfg = {
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "intermediate_size": 2048,
        "output_gate_type": "none",
        "use_sliding_window": True,
        "sliding_window": 4096,
    }
    sw = ModelArch.from_hf_config(sw_cfg)
    assert sw.attn_q_gate is False
    assert sw.attn_kv_budget == 4096


def test_gqa_attention_kv_budget_and_kv_stride_exact_scaling():
    def run_gqa(prompt: int, *, kv_budget: int = 0, kv_stride: int = 1) -> Fraction:
        w = Workspace()
        dev = w.add("gpu0", device(GPU(compute=1_000, memory=1_000)))
        kv = w.pool("kv", "page", 2048)
        src = w.add("src", request_source(), scope="client")
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=2048, max_num_seqs=1, page_size=16),
            scope="gpu0",
        )
        gqa = w.add(
            "gqa",
            gqa_attention_op(
                dev.compute("attention"),
                dev.memory(),
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=256,
                layers=10,
                kv_budget=kv_budget,
                kv_stride=kv_stride,
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], gqa["work"])
        w.connect(gqa["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, src["arrive"], ["r0", prompt, 1, "", 64, 0])
        return replay(w.compile())["actor_reports"]["sched"]["requests"]["r0"]["ttft_ns"]

    # Within budget (prompt <= kv_budget): sparse matches dense identically.
    assert run_gqa(1024, kv_budget=2048) == run_gqa(1024, kv_budget=0)

    # At 10240 tokens with chunk=2048 and kv_budget=2048: sparse is >2.5x faster than dense.
    dense_10k = run_gqa(10_240, kv_budget=0)
    sparse_10k = run_gqa(10_240, kv_budget=2048)
    assert sparse_10k * 2 < dense_10k

    # kv_stride=4 reduces compute-bound 10K prefill by exact factor 4.
    strided_10k = run_gqa(10_240, kv_budget=0, kv_stride=4)
    assert strided_10k * 4 == dense_10k


def test_request_ingress_adds_exact_fixed_and_per_token_host_latency():
    def run_with_ingress(fixed_cycles: int, cycles_per_token: int) -> Fraction:
        w = Workspace()
        host = w.flow("host", "cycle/ns", 2)  # 2 cycles/ns
        dev = w.add("gpu0", device(_trivial_gpu()))
        kv = w.pool("kv", "page", 64)
        src = w.add("src", request_source(), scope="client")
        ing = w.add(
            "ingress",
            request_ingress(
                host, fixed_cycles=fixed_cycles, cycles_per_token=cycles_per_token, workers=1
            ),
            scope="host",
        )
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=128, max_num_seqs=2, page_size=16),
            scope="gpu0",
        )
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=1_000, base_ns=50), scope="gpu0")
        w.connect(src["send"], ing["arrive"])
        w.connect(ing["forward"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        w.send(0, src["arrive"], ["r0", 100, 1, "", 64, 0])
        rep = replay(w.compile())
        return rep["actor_reports"]["src"]["requests"]["r0"]["ttft_ns"]

    base_ttft = run_with_ingress(0, 0)
    assert base_ttft == 50
    # (200 + 4 * 100) cycles / (2 cycles/ns) = 300 ns added before sched!
    with_ing = run_with_ingress(200, 4)
    assert with_ing - base_ttft == 300


def test_launch_overhead_splits_prefill_and_decode_host_fixed_ns():
    w = Workspace()
    kv = w.pool("kv", "page", 64)
    src = w.add("src", request_source(), scope="client")
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=128, max_num_seqs=1, page_size=16),
        scope="gpu0",
    )
    launch = w.add(
        "launch",
        launch_overhead_op(
            kernels_per_step=10,
            eager_per_kernel_ns=5,
            graph_replay_ns=2,
            graph_max_tokens=4,
            graph_prefill=False,
            fixed_host_ns=10,
            prefill_fixed_host_ns=100,
            decode_fixed_host_ns=20,
        ),
        scope="gpu0",
    )
    fin = w.add("fin", step_finish(), scope="gpu0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], launch["work"])
    w.connect(launch["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.send(0, src["arrive"], ["r0", 16, 3, "", 64, 0])

    rep = replay(w.compile())
    r0 = rep["actor_reports"]["sched"]["requests"]["r0"]
    # Prefill (eager): fixed(10) + prefill_fixed(100) + 10*5 = 160 ns.
    assert r0["ttft_ns"] == 160
    # Each decode (graph, tokens=1 <= 4): fixed(10) + decode_fixed(20) + graph(2) = 32 ns.
    assert r0["itl_ns"] == [32, 32]


def test_batch_transfer_op_exact_latency_and_alpha():
    w = Workspace()
    pcie = w.flow("pcie_h2d", "B/ns", 32)
    kv = w.pool("kv", "page", 64)
    src = w.add("src", request_source(), scope="client")
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=1, page_size=16),
        scope="gpu0",
    )
    xfer = w.add(
        "ple_h2d",
        batch_transfer_op(
            pcie,
            fixed_bytes=320,
            bytes_per_token=64,
            bytes_per_seq=32,
            alpha_ns=15,
            stage="ple_h2d",
        ),
        scope="gpu0",
    )
    fin = w.add("fin", step_finish(), scope="gpu0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], xfer["work"])
    w.connect(xfer["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.send(0, src["arrive"], ["r0", 16, 2, "", 64, 0])

    rep = replay(w.compile())
    r0 = rep["actor_reports"]["sched"]["requests"]["r0"]
    # Prefill (16 tok, 1 seq): 15 + (320 + 64*16 + 32)/32 = 15 + 1376/32 = 15 + 43 = 58 ns.
    assert r0["ttft_ns"] == 58
    # Decode (1 tok, 1 seq): 15 + (320 + 64 + 32)/32 = 15 + 13 = 28 ns.
    assert r0["itl_ns"] == [28]
    assert rep["by_scope"]["gpu0"]["busy_ns"]["ple_h2d"] == 43 + 13
    assert rep["by_scope"]["gpu0"]["busy_ns"]["ple_h2d_alpha"] == 30


def test_spec_serving_batcher_block_draft_and_autoregressive_draft():
    def build_spec(draft_tokens: int, draft_steps: int, draft_base_ns: int):
        w = Workspace()
        dev = w.add("gpu0", device(_trivial_gpu()))
        kv = w.pool("kv", "page", 256)
        src = w.add("src", request_source(), scope="client")
        cache = w.add("pc", prefix_cache(kv), scope="gpu0")
        sched = w.add(
            "sched",
            spec_serving_batcher(
                kv,
                max_num_batched_tokens=128,
                max_num_seqs=2,
                page_size=16,
                spec_draft_tokens=draft_tokens,
                spec_draft_steps=draft_steps,
                # Deterministic accept of 3 tokens per decode step when draft_tokens >= 2.
                spec_accept_weights=[0, 0, 1] + [0] * max(0, draft_tokens - 2)
                if draft_tokens >= 2
                else [],
                seed=7,
            ),
            scope="gpu0",
        )
        draft_op = w.add(
            "draft",
            curve_op(dev.compute(), ref_compute_rate=1_000, base_ns=draft_base_ns, stage="draft"),
            scope="gpu0",
        )
        target_op = w.add(
            "target",
            curve_op(dev.compute(), ref_compute_rate=1_000, base_ns=100, stage="target"),
            scope="gpu0",
        )
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        w.connect(sched["draft_dispatch"], draft_op["work"])
        w.connect(draft_op["done"], sched["draft_done"])
        w.connect(sched["dispatch"], target_op["work"])
        w.connect(target_op["done"], sched["step_done"])
        # prompt=16 (1 prefill step -> 1st token), max_new=7 -> 2 decode steps accepting 3+3=6 tokens.
        w.send(0, src["arrive"], ["r0", 16, 7, "", 64, 0])
        return w.compile()

    # 1. Block draft (DFLASH style): draft_steps=1 -> 1 draft pass (25 ns) + target (100 ns) per decode step.
    m_block = build_spec(draft_tokens=7, draft_steps=1, draft_base_ns=25)
    r_block = replay(m_block)
    sched_b = r_block["actor_reports"]["sched"]
    assert sched_b["spec_draft_passes"] == 2
    assert sched_b["requests"]["r0"]["ttft_ns"] == 100  # Prefill runs zero draft passes.
    assert r_block["by_scope"]["gpu0"]["busy_ns"]["draft"] == 50
    assert r_block["by_scope"]["gpu0"]["busy_ns"]["target"] == 300
    assert sched_b["requests"]["r0"]["completed_ns"] == 350

    # 2. Autoregressive draft (EAGLE style): draft_steps=4 -> 4 passes * 25 ns = 100 ns draft per decode step.
    m_ar = build_spec(draft_tokens=4, draft_steps=4, draft_base_ns=25)
    r_ar = replay(m_ar)
    sched_ar = r_ar["actor_reports"]["sched"]
    assert sched_ar["spec_draft_passes"] == 8  # 4 passes * 2 decode steps
    assert r_ar["by_scope"]["gpu0"]["busy_ns"]["draft"] == 200
    assert sched_ar["requests"]["r0"]["completed_ns"] == 500

    # 3. A/B toggle spec_draft_tokens=0 -> zero draft passes without rewiring!
    m_off = build_spec(draft_tokens=0, draft_steps=1, draft_base_ns=25)
    r_off = replay(m_off)
    assert r_off["actor_reports"]["sched"]["spec_draft_passes"] == 0
    assert "draft" not in r_off["by_scope"]["gpu0"]["busy_ns"]


def test_state_pool_gate_caps_concurrency_and_controls_prefix_cache():
    def run_gated(*, capacity: int, slots_per_req: int, allow_prefix_cache: bool):
        w = Workspace()
        dev = w.add("gpu0", device(_trivial_gpu()))
        kv = w.pool("kv", "page", 256)
        state_pool = w.pool("mamba_state", "slot", capacity)
        src = w.add("src", request_source(), scope="client")
        gate = w.add(
            "mamba_gate",
            state_pool_gate(
                state_pool,
                slots_per_req=slots_per_req,
                allow_prefix_cache=allow_prefix_cache,
            ),
            scope="gpu0",
        )
        cache = w.add("pc", prefix_cache(kv), scope="gpu0")
        sched = w.add(
            "sched",
            cached_serving_batcher(kv, max_num_batched_tokens=512, max_num_seqs=8, page_size=16),
            scope="gpu0",
        )
        op = w.add(
            "op",
            attention_op(
                dev.compute(),
                dev.memory(),
                flops_per_token=100,
                attention_flops_per_kv_token=0,
                weight_bytes=1_000,
                kv_bytes_per_token=10,
            ),
            scope="gpu0",
        )
        w.connect(src["send"], gate["arrive"])
        w.connect(gate["admitted"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["completed"], gate["release"])
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])

        # 3 simultaneous requests; capacity=11, slots_per_req=5 -> at most 2 concurrent (11 // 5 = 2).
        w.send(0, src["arrive"], ["r0", 32, 2, "sys", 64, 0])
        w.send(0, src["arrive"], ["r1", 32, 2, "sys", 64, 0])
        w.send(0, src["arrive"], ["r2", 32, 2, "sys", 64, 0])
        # 4th sequential request after all finish to test prefix cache hit vs strip.
        w.send(10_000, src["arrive"], ["r3", 32, 1, "sys", 64, 0])
        return replay(w.compile())

    rep_no_cache = run_gated(capacity=11, slots_per_req=5, allow_prefix_cache=False)
    g_rep = rep_no_cache["actor_reports"]["mamba_gate"]
    assert g_rep["admitted_requests"] == 4
    assert g_rep["peak_active_reqs"] == 2
    assert g_rep["peak_slots_used"] == 10
    assert g_rep["max_queue_depth"] >= 1
    assert g_rep["total_wait_ns"] > 0
    # Uncheckpointed recurrent state strips prefix_key -> 0 cache hits!
    assert rep_no_cache["actor_reports"]["sched"]["cache_l1_hits"] == 0

    rep_cached = run_gated(capacity=11, slots_per_req=5, allow_prefix_cache=True)
    assert rep_cached["actor_reports"]["sched"]["cache_l1_hits"] >= 1

    # Insufficient capacity raises clean RuntimeError.
    with pytest.raises(RuntimeError, match="state_pool capacity insufficient"):
        run_gated(capacity=4, slots_per_req=5, allow_prefix_cache=True)


def test_full_composed_hybrid_spec_serving_heap_simpy_and_json_replay(tmp_path):
    """End-to-end integration of all new blocks together + JSON replay + Heap/SimPy parity."""

    @subsystem
    def draft_block(w, dev, hidden=512, inter=1024):
        op = w.add(
            "draft_gemm",
            gemm_op(
                dev.compute("matmul"),
                dev.memory(),
                in_features=hidden,
                out_features=inter,
                layers=2,
                matrices=2,
                weight_bits=8,
                stage="draft_forward",
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(op["next"], fin["work"])
        return {"work": op["work"], "done": fin["done"]}

    @subsystem
    def target_block(w, dev, pcie):
        launch = w.add(
            "launch",
            launch_overhead_op(
                kernels_per_step=12,
                eager_per_kernel_ns=5,
                graph_replay_ns=2,
                graph_max_tokens=16,
                prefill_fixed_host_ns=40,
                decode_fixed_host_ns=5,
            ),
            scope="gpu0",
        )
        ple = w.add(
            "ple",
            batch_transfer_op(pcie, bytes_per_token=64, stage="ple_h2d"),
            scope="gpu0",
        )
        lin = w.add(
            "lin",
            linear_attn_op(
                dev.compute("linear_attn"),
                dev.memory(),
                num_k_heads=4,
                num_v_heads=8,
                key_head_dim=64,
                value_head_dim=64,
                layers=3,
            ),
            scope="gpu0",
        )
        gqa = w.add(
            "gqa",
            gqa_attention_op(
                dev.compute("attention"),
                dev.memory(),
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=64,
                layers=1,
                kv_budget=64,
            ),
            scope="gpu0",
        )
        moe = w.add(
            "moe",
            grouped_moe_op(
                dev.compute("moe"),
                dev.memory(),
                hidden_size=512,
                moe_intermediate_size=256,
                num_experts=16,
                top_k=2,
                layers=4,
            ),
            scope="gpu0",
        )
        elem = w.add(
            "elem", elementwise_op(dev.memory(), bytes_per_token=512, layers=4), scope="gpu0"
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(launch["next"], ple["work"])
        w.connect(ple["next"], lin["work"])
        w.connect(lin["next"], gqa["work"])
        w.connect(gqa["next"], moe["work"])
        w.connect(moe["next"], elem["work"])
        w.connect(elem["next"], fin["work"])
        return {"work": launch["work"], "done": fin["done"]}

    w = Workspace()
    host = w.flow("host", "cycle/ns", 4)
    pcie_h2d = w.flow("pcie_h2d", "B/ns", 32)
    pcie_d2h = w.flow("pcie_d2h", "B/ns", 32)
    dev = w.add("gpu0", device(_trivial_gpu()))
    l1 = w.pool("kv_pool", "page", 512)
    l2 = w.pool("host_kv", "page", 1024)
    state_pool = w.pool("mamba_state", "slot", 11)

    src = w.add("client", request_source(), scope="client")
    ing = w.add("ingress", request_ingress(host, fixed_cycles=80, cycles_per_token=2), scope="host")
    gate = w.add("state_gate", state_pool_gate(state_pool, slots_per_req=5), scope="gpu0")
    hc = w.add("hicache", tiered_cache(l1, l2, pcie_h2d, evict_link=pcie_d2h), scope="host")
    sched = w.add(
        "sched",
        spec_serving_batcher(
            l1,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            page_size=16,
            policy="fcfs",
            spec_draft_tokens=3,
            spec_draft_steps=1,
            spec_accept_weights=[1, 2, 3, 2],
            seed=42,
        ),
        scope="gpu0",
    )
    draft = w.add("draft_fwd", draft_block(dev))
    target = w.add("target_fwd", target_block(dev, pcie_h2d))

    w.connect(src["send"], ing["arrive"])
    w.connect(ing["forward"], gate["arrive"])
    w.connect(gate["admitted"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["completed"], gate["release"])
    w.connect(sched["cache_req"], hc["request"])
    w.connect(hc["result"], sched["cache_res"])
    w.connect(sched["draft_dispatch"], draft["work"])
    w.connect(draft["done"], sched["draft_done"])
    w.connect(sched["dispatch"], target["work"])
    w.connect(target["done"], sched["step_done"])

    w.send(0, src["arrive"], ["r0", 96, 6, "sysA", 128, 0])
    w.send(10, src["arrive"], ["r1", 96, 6, "sysA", 128, 0])
    w.send(20, src["arrive"], ["r2", 96, 6, "sysA", 128, 0])

    model = w.compile()
    heap_rep = replay(model)

    # Auto-discovered stages present and non-zero.
    assert heap_rep["by_scope"]["host"]["busy_ns"]["ingress"] > 0
    assert heap_rep["by_scope"]["gpu0"]["busy_ns"]["draft_forward"] > 0
    assert heap_rep["by_scope"]["gpu0"]["busy_ns"]["ple_h2d"] > 0
    assert heap_rep["by_scope"]["gpu0"]["busy_ns"]["gqa_attention"] > 0
    assert heap_rep["by_scope"]["gpu0"]["busy_ns"]["grouped_moe"] > 0
    assert heap_rep["actor_reports"]["state_gate"]["peak_active_reqs"] == 2
    assert heap_rep["actor_reports"]["sched"]["spec_draft_passes"] > 0

    # Standalone JSON reload matches identically.
    path = tmp_path / "full_hybrid.json"
    model.save(path)
    reloaded = replay(Model.load(path))
    assert reloaded == heap_rep

    # Heap vs SimPy exact equivalence.
    pytest.importorskip("simpy")
    simpy_rep = replay(Model.load(path), scheduler=SimPyScheduler)
    assert simpy_rep == heap_rep


def test_request_ingress_max_worker_rate_models_multicore_without_single_req_speedup():
    def run_ingress(num_reqs: int, *, host_cap: int, workers: int, max_worker_rate: int | str):
        w = Workspace()
        host = w.flow("host_cpu", "cycle/ns", host_cap)
        dev = w.add("gpu0", device(_trivial_gpu()))
        kv = w.pool("kv", "page", 256)
        src = w.add("client", request_source(), scope="client")
        ing = w.add(
            "ingress",
            request_ingress(
                host,
                fixed_cycles=400,
                cycles_per_token=0,
                workers=workers,
                max_worker_rate=max_worker_rate,
            ),
            scope="host",
        )
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=512, max_num_seqs=16, page_size=16),
            scope="gpu0",
        )
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=1_000, base_ns=10), scope="gpu0")
        w.connect(src["send"], ing["arrive"])
        w.connect(ing["forward"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        for i in range(num_reqs):
            w.send(0, src["arrive"], [f"r{i}", 16, 1, "", 64, 0])
        model = w.compile()
        return model, replay(model)

    # 4-core CPU (16 cycle/ns aggregate), single-core worker cap = 4 cycle/ns -> 400 / 4 = 100 ns ingress.
    _, rep_1 = run_ingress(1, host_cap=16, workers=4, max_worker_rate=4)
    assert rep_1["actor_reports"]["sched"]["requests"]["r0"]["arrival_ns"] == 100
    assert rep_1["actor_reports"]["client"]["requests"]["r0"]["ttft_ns"] == 110
    assert rep_1["actor_reports"]["sched"]["requests"]["r0"]["ttft_ns"] == 10

    # 2 simultaneous requests: both run on separate cores at 4 cycle/ns -> both finish ingress at exact 100 ns!
    m_2, rep_2 = run_ingress(2, host_cap=16, workers=4, max_worker_rate=4)
    assert rep_2["actor_reports"]["sched"]["requests"]["r0"]["arrival_ns"] == 100
    assert rep_2["actor_reports"]["sched"]["requests"]["r1"]["arrival_ns"] == 100
    assert rep_2["actor_reports"]["client"]["requests"]["r0"]["ttft_ns"] == 110
    assert rep_2["actor_reports"]["client"]["requests"]["r1"]["ttft_ns"] == 120

    # Oversubscribed (8 workers on 4-core 16 cycle/ns CPU): each gets 16 / 8 = 2 cycle/ns -> all finish ingress at 200 ns!
    _, rep_8 = run_ingress(8, host_cap=16, workers=8, max_worker_rate=4)
    assert all(
        rep_8["actor_reports"]["sched"]["requests"][f"r{i}"]["arrival_ns"] == 200 for i in range(8)
    )
    assert rep_8["actor_reports"]["client"]["requests"]["r0"]["ttft_ns"] == 210

    # Exact rational string cap ('8/3' cycle/ns -> 400 / (8/3) = 150 ns ingress).
    _, rep_rat = run_ingress(1, host_cap=16, workers=4, max_worker_rate="8/3")
    assert rep_rat["actor_reports"]["sched"]["requests"]["r0"]["arrival_ns"] == 150
    assert rep_rat["actor_reports"]["client"]["requests"]["r0"]["ttft_ns"] == 160

    # Heap vs SimPy exact parity.
    pytest.importorskip("simpy")
    assert replay(m_2, scheduler=SimPyScheduler) == rep_2


def test_efficiency_spec_roofline_preset_sets_all_ops_to_10000_bps():
    roof = EfficiencySpec.roofline()
    for field_name in (
        "gemm_mfu_bps",
        "gemm_mbu_bps",
        "attn_mfu_bps",
        "attn_mbu_bps",
        "linear_mfu_bps",
        "linear_mbu_bps",
        "moe_mfu_bps",
        "moe_mbu_bps",
        "elem_mbu_bps",
        "lm_head_mfu_bps",
        "lm_head_mbu_bps",
    ):
        assert getattr(roof, field_name) == 10_000

    # Works identically for both full hybrid target and compact dense draft ModelArch.
    draft_arch = ModelArch(
        hidden_size=2048,
        num_layers=2,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=4096,
    )
    params = derive_layer_params(draft_arch, _trivial_gpu(), efficiency=roof)
    assert params["full_proj"]["mfu_bps"] == 10_000
    assert params["full_proj"]["mbu_bps"] == 10_000
    assert params["gqa_attention"]["mfu_bps"] == 10_000
    assert params["dense_ffn"]["mfu_bps"] == 10_000
    assert params["elementwise"]["mbu_bps"] == 10_000
    assert params["lm_head"]["mfu_bps"] == 10_000


def test_launch_overhead_graph_max_seqs_captures_spec_verify_batches():
    def run_seqs(num_reqs: int, *, graph_max_seqs: int, graph_max_tokens: int = 0):
        w = Workspace()
        kv = w.pool("kv", "page", 512)
        src = w.add("src", request_source(), scope="client")
        sched = w.add(
            "sched",
            serving_batcher(
                kv,
                max_num_batched_tokens=512,
                max_num_seqs=4,
                page_size=16,
                spec_draft_tokens=7,
                spec_accept_weights=[1, 0, 0, 0, 0, 0, 0, 0],  # accept 1 -> clean 1 decode step
            ),
            scope="gpu0",
        )
        launch = w.add(
            "launch",
            launch_overhead_op(
                kernels_per_step=100,
                eager_per_kernel_ns=10,  # 1000 ns eager
                graph_replay_ns=5,  # 5 ns graph
                graph_max_tokens=graph_max_tokens,
                graph_max_seqs=graph_max_seqs,
                graph_prefill=False,
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], launch["work"])
        w.connect(launch["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        for i in range(num_reqs):
            w.send(0, src["arrive"], [f"r{i}", 16, num_reqs + 2, "", 64, 0])
        return replay(w.compile())

    # bs=1, spec verify has decode=8 tokens, active_seqs=1 <= graph_max_seqs=2 -> Graph (5 ns), not Eager (1000 ns)!
    r1 = run_seqs(1, graph_max_seqs=2)["actor_reports"]["sched"]["requests"]["r0"]
    assert r1["ttft_ns"] == 1000  # Prefill is eager (graph_prefill=False).
    assert r1["itl_ns"] == [5, 5]

    # bs=2 simultaneous: once both enter pure decode (prefill=0, decode=16, active_seqs=2 <= 2), Graph (5 ns).
    r2 = run_seqs(2, graph_max_seqs=2)["actor_reports"]["sched"]["requests"]
    assert r2["r0"]["itl_ns"][-1] == 5 and r2["r1"]["itl_ns"][-1] == 5

    # bs=3 simultaneous: pure decode with active_seqs=3 > graph_max_seqs=2 falls back to Eager (1000 ns),
    # while raising graph_max_seqs=3 captures it in Graph (5 ns).
    r3_cap2 = run_seqs(3, graph_max_seqs=2)["actor_reports"]["sched"]["requests"]
    r3_cap3 = run_seqs(3, graph_max_seqs=3)["actor_reports"]["sched"]["requests"]
    assert r3_cap2["r0"]["itl_ns"][-1] == 1000
    assert r3_cap3["r0"]["itl_ns"][-1] == 5


def test_quant_policy_from_hf_config_and_mixed_precision_shared_expert_split():
    # 1. compressed-tensors W4A4 routed experts + BF16 ignore (attention, linear_attn, shared_expert, lm_head).
    ct_cfg = {
        "text_config": {
            "dtype": "bfloat16",
            "mamba_ssm_dtype": "float32",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 64,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "output_gate_type": "sigmoid",
        },
        "quantization_config": {
            "config_groups": {
                "group_0": {
                    "weights": {"num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": {"num_bits": 4, "type": "float", "group_size": 16},
                    "targets": ["model.language_model.layers.0.mlp.experts"],
                },
                "group_1": {
                    "weights": {"num_bits": 8, "type": "float", "group_size": 128},
                    "input_activations": {"num_bits": 8, "type": "float", "group_size": 128},
                    "targets": ["mtp.layers.0.mlp.experts"],
                },
            },
            "ignore": [
                "lm_head",
                "model.language_model.layers.0.linear_attn*",
                "model.language_model.layers.3.self_attn*",
                "model.language_model.layers.0.mlp.shared_expert*",
            ],
        },
    }
    qp = QuantPolicy.from_hf_config(ct_cfg, kv_cache=NVFP4)
    assert qp.weight == BF16
    assert qp.kv_cache == NVFP4
    assert qp.recurrent_state == FP32
    assert qp.weight_for("moe_ffn") == NVFP4
    assert qp.activation_for("moe_ffn") == NVFP4  # Exact W4A4!
    assert qp.compute_key_for("moe_ffn") == "fp4"
    assert qp.weight_for("shared_expert") == BF16
    assert qp.weight_for("full_proj") == BF16
    assert qp.weight_for("linear_proj") == BF16
    assert qp.weight_for("lm_head") == BF16

    arch = ModelArch.from_hf_config(ct_cfg)
    params = derive_layer_params(arch, _trivial_gpu(), qp, graph_max_seqs=2)
    assert params["launch"]["graph_max_seqs"] == 2
    assert params["moe_ffn"]["weight_bits"] == "9/2"
    assert params["moe_ffn"]["act_bits"] == "9/2"
    assert params["moe_ffn"]["shared_intermediate_size"] == 0
    assert "shared_ffn" in params
    assert params["shared_ffn"]["out_features"] == 512
    assert params["shared_ffn"]["weight_bits"] == 16
    assert params["shared_ffn"]["precision_mult"] == 1

    # Homogeneous QuantPolicy keeps shared_expert fused in grouped_moe_op (no shared_ffn split).
    homo = derive_layer_params(arch, _trivial_gpu(), QuantPolicy(weight=NVFP4, activation=BF16))
    assert "shared_ffn" not in homo
    assert homo["moe_ffn"]["shared_intermediate_size"] == 512

    # 2. Flat FP8 quant_method + modules_to_not_convert.
    fp8_qp = QuantPolicy.from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "modules_to_not_convert": ["lm_head", "model.layers.0.mlp.shared_experts"],
            },
        }
    )
    assert fp8_qp.weight == FP8 and fp8_qp.activation == FP8
    assert fp8_qp.weight_for("lm_head") == BF16
    assert fp8_qp.weight_for("shared_expert") == BF16

    # 3. AWQ W4A16 group_size=128.
    awq_qp = QuantPolicy.from_hf_config(
        {
            "torch_dtype": "float16",
            "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
        }
    )
    assert awq_qp.weight == W4A16_G128 and awq_qp.activation == FP16
    assert awq_qp.weight_for("lm_head") == FP16


def test_gqa_attention_include_pv_and_tile_union_factor(tmp_path):
    def run_gqa(
        prompt: int,
        max_new: int = 1,
        *,
        kv_budget: int = 0,
        kv_stride: int = 1,
        include_pv: bool = True,
        tile_union_factor: int | str = 1,
        qk_mult: int = 1,
        pv_mult: int = 1,
        compute_rate: int = 1_000,
        memory_rate: int = 1_000,
    ) -> tuple[Fraction, Fraction]:
        w = Workspace()
        dev = w.add("gpu0", device(GPU(compute=compute_rate, memory=memory_rate)))
        kv = w.pool("kv", "page", 2048)
        src = w.add("src", request_source(), scope="client")
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=2048, max_num_seqs=1, page_size=16),
            scope="gpu0",
        )
        gqa = w.add(
            "gqa",
            gqa_attention_op(
                dev.compute("attention"),
                dev.memory(),
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=256,
                layers=4,
                qk_precision_mult=qk_mult,
                pv_precision_mult=pv_mult,
                kv_budget=kv_budget,
                kv_stride=kv_stride,
                include_pv=include_pv,
                tile_union_factor=tile_union_factor,
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], gqa["work"])
        w.connect(gqa["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, src["arrive"], ["r0", prompt, max_new, "", 64, 0])
        r0 = replay(w.compile())["actor_reports"]["sched"]["requests"]["r0"]
        return r0["ttft_ns"], r0["tpot_ns"]

    # 1. Score-only (include_pv=False) cuts both compute-bound and memory-bound work exactly in half
    # when qk_precision_mult == pv_precision_mult, and ignores pv_precision_mult completely.
    full_c, _ = run_gqa(1024, compute_rate=100, memory_rate=10_000_000, include_pv=True)
    score_c, _ = run_gqa(1024, compute_rate=100, memory_rate=10_000_000, include_pv=False)
    score_c_diff_pv, _ = run_gqa(
        1024, compute_rate=100, memory_rate=10_000_000, include_pv=False, pv_mult=8
    )
    assert full_c == 2 * score_c
    assert score_c == score_c_diff_pv

    full_m, _ = run_gqa(64, max_new=4, compute_rate=10_000_000, memory_rate=100, include_pv=True)
    score_m, _ = run_gqa(64, max_new=4, compute_rate=10_000_000, memory_rate=100, include_pv=False)
    assert full_m == 2 * score_m

    # 2. tile_union_factor amplifies prefill kv_budget while staying capped by causal length
    # and leaving single-token decode bounded by kv_budget.
    within_u1, _ = run_gqa(1024, kv_budget=2048, tile_union_factor=1)
    within_u2, _ = run_gqa(1024, kv_budget=2048, tile_union_factor=2)
    assert within_u1 == within_u2

    ttft_b2048_u2, tpot_b2048_u2 = run_gqa(
        10_240,
        max_new=4,
        kv_budget=2048,
        tile_union_factor=2,
        compute_rate=1_000,
        memory_rate=1_000,
    )
    ttft_b4096_u1, _ = run_gqa(
        10_240,
        max_new=4,
        kv_budget=4096,
        tile_union_factor=1,
        compute_rate=1_000,
        memory_rate=1_000,
    )
    ttft_b2048_u1, tpot_b2048_u1 = run_gqa(
        10_240,
        max_new=4,
        kv_budget=2048,
        tile_union_factor=1,
        compute_rate=1_000,
        memory_rate=1_000,
    )
    assert ttft_b2048_u2 == ttft_b4096_u1
    assert ttft_b2048_u2 > ttft_b2048_u1
    assert tpot_b2048_u2 == tpot_b2048_u1  # single-token decode unaffected by prefill tile union

    # Rational tile_union_factor="3/2" sits strictly between u=1 and u=2.
    ttft_u15, _ = run_gqa(10_240, kv_budget=2048, tile_union_factor="3/2")
    assert ttft_b2048_u1 < ttft_u15 < ttft_b2048_u2

    # 3. Validation rejects invalid include_pv / tile_union_factor.
    with pytest.raises(ValueError):
        run_gqa(64, tile_union_factor="1/2")
    with pytest.raises(ValueError):
        run_gqa(64, include_pv=1)  # type: ignore[arg-type]

    # 4. CalibrationStore isolates include_pv=True vs False and stays backward compatible with legacy CSVs.
    arch = ModelArch(
        hidden_size=1024,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        attn_kv_budget=2048,
        indexer_num_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    gpu = GPU(compute=1_000, memory=1_000, compute_rates={"fp8": 2_000})
    qp = QuantPolicy(
        weight=BF16,
        activation=BF16,
        kv_cache=BF16,
        overrides={"attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8")},
    )
    legacy_csv = tmp_path / "gqa_attention.csv"
    legacy_csv.write_text(
        "hardware_id,backend,num_q_heads,num_kv_heads,head_dim,kv_bits,act_bits,"
        "qk_compute_key,pv_compute_key,kv_budget,kv_stride,phase,tokens,kv_len,latency_ns\n"
        "test_gpu,sglang,8,2,128,16,16,bf16,bf16,2048,1,prefill,512,512,999999\n",
        encoding="utf-8",
    )
    store = CalibrationStore.open(legacy_csv)
    p_cal = derive_layer_params(
        arch, gpu, qp, calibration=store, hardware_id="test_gpu", backend="sglang"
    )
    assert "gqa_attention" in p_cal["calibration_report"]["calibrated"]
    assert "attn_indexer" in p_cal["calibration_report"]["fallback_to_roofline"]

    # Adding an explicit include_pv=0 record matches attn_indexer without touching gqa_attention.
    store.add_record(
        hardware_id="test_gpu",
        backend="sglang",
        op_kind="gqa_attention",
        signature={
            "num_q_heads": 4,
            "num_kv_heads": 1,
            "head_dim": 128,
            "kv_bits": 8,
            "act_bits": 8,
            "qk_compute_key": "fp8",
            "pv_compute_key": "fp8",
            "kv_budget": 0,
            "kv_stride": 4,
            "include_pv": False,
        },
        point={"phase": "prefill", "tokens": 512, "kv_len": 512},
        latency_ns=50_000,
    )
    p_cal2 = derive_layer_params(
        arch, gpu, qp, calibration=store, hardware_id="test_gpu", backend="sglang"
    )
    assert "attn_indexer" in p_cal2["calibration_report"]["calibrated"]
    assert p_cal2["attn_indexer"]["calib_points"] == [["prefill", 512, 512, 50_000]]


def test_memory_budget_full_stack_and_overflow_warnings():
    arch = ModelArch(
        hidden_size=2048,
        num_layers=8,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=32_000,
        full_attn_layers=2,
        linear_attn_layers=6,
        linear_num_k_heads=16,
        linear_num_v_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=64,
        top_k=8,
        moe_intermediate_size=512,
        shared_intermediate_size=512,
        indexer_num_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    gpu_32g = GPU(
        compute=200_000,
        memory=1_792,
        compute_rates={"fp8": 400_000, "fp4": 1_000_000},
        memory_bytes=32 * 1024**3,
    )
    qp = QuantPolicy(
        weight=BF16,
        activation=BF16,
        kv_cache=NVFP4,
        recurrent_state=BF16,
        overrides={
            "moe_ffn": QuantRule(weight=NVFP4, activation=NVFP4, compute_key="fp4"),
            "attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8"),
        },
    )
    params = derive_layer_params(arch, gpu_32g, qp)
    summary = params["summary"]

    # 1. Healthy headroom regime (no warnings).
    ok = estimate_memory_budget(
        summary,
        gpu_32g,
        kv_total_tokens=131_072,
        recurrent_state_slots=11,
        recurrent_state_multiplier=3,
        extra_weight_bytes=1 * 1024**3,
        graph_and_runtime_bytes=512 * 1024**2,
        activation_scratch_bytes=256 * 1024**2,
        usable_memory_fraction_bps=9200,
    )
    assert isinstance(ok, MemoryBudget)
    assert ok.exceeds_capacity is False
    assert ok.overflow_bytes == 0
    assert ok.warnings == ()
    assert ok.kv_pool_bytes == 131_072 * summary["kv_bytes_per_token"]
    assert ok.recurrent_pool_bytes == 11 * summary["linear_state_bytes_per_seq"] * 3
    assert ok.usable_capacity_bytes == (32 * 1024**3 * 9200) // 10_000
    assert ok.headroom_bytes == ok.usable_capacity_bytes - ok.total_required_bytes
    assert json.loads(json.dumps(ok.to_dict()))["exceeds_capacity"] is False

    # 2. High-watermark warning regime (95%..100% usable capacity).
    usable = ok.usable_capacity_bytes
    assert usable is not None
    near_full = estimate_memory_budget(
        summary,
        gpu_32g,
        extra_weight_bytes=int(usable * 0.97) - summary["total_weight_bytes"],
        usable_memory_fraction_bps=9200,
        high_watermark_bps=9500,
    )
    assert near_full.exceeds_capacity is False
    assert near_full.overflow_bytes == 0
    assert len(near_full.warnings) == 1
    assert "high watermark" in near_full.warnings[0]

    # 3. Overflow regime (> usable capacity -> explicit OOM / paging warning).
    overflow = estimate_memory_budget(
        summary,
        gpu_32g,
        kv_total_tokens=524_288,
        extra_weight_bytes=28 * 1024**3,
        activation_scratch_bytes=4 * 1024**3,
        usable_memory_fraction_bps=9380,
    )
    assert overflow.exceeds_capacity is True
    assert overflow.overflow_bytes > 0
    assert overflow.headroom_bytes is not None and overflow.headroom_bytes < 0
    assert len(overflow.warnings) == 1
    assert "exceeds usable capacity" in overflow.warnings[0]

    # 4. Device without memory_bytes returns None capacity/headroom cleanly.
    gpu_unbounded = GPU(compute=200_000, memory=1_792)
    unb = estimate_memory_budget(summary, gpu_unbounded, kv_total_tokens=4096)
    assert unb.device_capacity_bytes is None
    assert unb.headroom_bytes is None
    assert unb.exceeds_capacity is False
    assert unb.warnings == ()


def test_native_peak_kv_and_cache_occupancy_reports():
    # Two concurrent requests sharing a warm prefix + third request evicting/overflowing L1 -> L2.
    w = Workspace()
    dev = w.add("gpu0", device(_trivial_gpu()))
    kv_pool = w.pool("kv_pool", "page", 20)
    host_kv = w.pool("host_kv", "page", 40)
    h2d = w.flow("h2d", "B/ns", 100)
    d2h = w.flow("d2h", "B/ns", 100)
    src = w.add("client", request_source(), scope="client")
    cache = w.add(
        "hicache",
        tiered_cache(kv_pool, host_kv, h2d, evict_link=d2h, write_policy="write_through"),
        scope="node0",
    )
    sched = w.add(
        "sched",
        cached_serving_batcher(
            kv_pool,
            max_num_batched_tokens=64,
            max_num_seqs=2,
            page_size=16,
            chunked_prefill=True,
            policy="fcfs",
        ),
        scope="host",
    )
    op = w.add(
        "op",
        gemm_op(dev.compute("matmul"), dev.memory(), in_features=64, out_features=64, layers=1),
        scope="gpu0",
    )
    fin = w.add("fin", step_finish(), scope="gpu0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])

    # r0 populates prefix "shared" (64 prompt + 2 gen -> 4 pages = 64 tok -> 4*16*10 = 640 B).
    # r1 & r2 arrive together at t=100_000 with max_new=3, both hit and pin "shared" (3 matched
    # pages = 48 tok) concurrently; shared pinned pages must be counted once, plus 2 private pages
    # each once both enter decode (end_kv=66 and end_kv=65 -> 3 + 2 + 2 = 7 pages, 131 active tok).
    w.send(0, src["arrive"], ["r0", 64, 2, "shared", 10, 0])
    w.send(100_000, src["arrive"], ["r1", 64, 3, "shared", 10, 0])
    w.send(100_000, src["arrive"], ["r2", 64, 3, "shared", 10, 0])

    model = w.compile()
    rep = replay(model)
    srep = rep["actor_reports"]["sched"]
    crep = rep["actor_reports"]["hicache"]

    assert srep["peak_running_seqs"] == 2
    assert srep["cache_l1_hits"] == 2
    assert srep["peak_kv_pages_used"] == 7
    assert srep["peak_kv_pool_pages_used"] >= 7
    assert srep["peak_active_kv_tokens"] == 131
    assert crep["peak_l1_pages"] == 4
    assert crep["peak_l1_bytes"] == 640
    assert crep["peak_l2_pages"] == 4
    assert crep["peak_l2_bytes"] == 640

    # Also verify single-tier prefix_cache peak L1 reporting.
    w2 = Workspace()
    dev2 = w2.add("gpu0", device(_trivial_gpu()))
    kv2 = w2.pool("kv", "page", 20)
    src2 = w2.add("client", request_source(), scope="client")
    pc = w2.add("pc", prefix_cache(kv2), scope="gpu0")
    sc2 = w2.add(
        "sched",
        cached_serving_batcher(kv2, max_num_batched_tokens=64, max_num_seqs=1, page_size=16),
        scope="host",
    )
    op2 = w2.add(
        "op",
        gemm_op(dev2.compute("matmul"), dev2.memory(), in_features=64, out_features=64, layers=1),
        scope="gpu0",
    )
    fin2 = w2.add("fin", step_finish(), scope="gpu0")
    w2.connect(src2["send"], sc2["arrive"])
    w2.connect(sc2["completed"], src2["done"])
    w2.connect(sc2["cache_req"], pc["request"])
    w2.connect(pc["result"], sc2["cache_res"])
    w2.connect(sc2["dispatch"], op2["work"])
    w2.connect(op2["next"], fin2["work"])
    w2.connect(fin2["done"], sc2["step_done"])
    w2.send(0, src2["arrive"], ["r0", 48, 2, "p1", 8, 0])
    rep2 = replay(w2.compile())
    assert rep2["actor_reports"]["pc"]["peak_l1_pages"] == 3
    assert rep2["actor_reports"]["pc"]["peak_l1_bytes"] == 3 * 16 * 8
    assert rep2["actor_reports"]["sched"]["peak_kv_pages_used"] == 4  # ceil(49/16)
    assert rep2["actor_reports"]["sched"]["peak_active_kv_tokens"] == 49
    pytest.importorskip("simpy")
    assert replay(model, scheduler=SimPyScheduler)["actor_reports"]["sched"] == srep
    assert replay(model, scheduler=SimPyScheduler)["actor_reports"]["hicache"] == crep


def test_roofline_gap_decouples_ingress_launch_and_think():
    arch = ModelArch(
        hidden_size=256,
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
    )
    gpu = GPU(
        compute=1_000,
        memory=1_000,
        dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
    )
    p_ideal = derive_layer_params(
        arch,
        gpu,
        efficiency=EfficiencySpec.roofline(),
        prefill_fixed_host_ns=10_000,
        decode_fixed_host_ns=1_000,
        ideal_launch=True,
    )
    assert p_ideal["launch"]["eager_per_kernel_ns"] == 0
    assert p_ideal["launch"]["graph_replay_ns"] == 0
    assert p_ideal["launch"]["prefill_fixed_host_ns"] == 0
    assert p_ideal["launch"]["decode_fixed_host_ns"] == 0

    def build_closed_loop(*, eff: EfficiencySpec, ideal_launch: bool, ingress_fixed: int):
        w = Workspace()
        dev = w.add("gpu0", device(gpu))
        host = w.flow("host", "cycle/ns", 1)
        kv = w.pool("kv", "page", 256)
        sess = w.add(
            "sessions",
            closed_loop_source(accumulate_context=True, think_jitter_ns=0, stage="think"),
            scope="client",
        )
        ing = w.add(
            "ingress",
            request_ingress(
                host, fixed_cycles=ingress_fixed, cycles_per_token=0, workers=1, stage="ingress"
            ),
            scope="host",
        )
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=128, max_num_seqs=1, page_size=16),
            scope="host",
        )
        launch = w.add(
            "launch",
            launch_overhead_op(
                kernels_per_step=10,
                eager_per_kernel_ns=0 if ideal_launch else 5_000,
                graph_replay_ns=0,
                prefill_fixed_host_ns=0 if ideal_launch else 20_000,
                stage="launch",
            ),
            scope="gpu0",
        )
        op = w.add(
            "proj",
            gemm_op(
                dev.compute("matmul"),
                dev.memory(),
                in_features=256,
                out_features=256,
                layers=2,
                mfu_bps=eff.gemm_mfu_bps,
                mbu_bps=eff.gemm_mbu_bps,
                stage="proj_gemm",
            ),
            scope="gpu0",
        )
        fin = w.add("fin", step_finish(), scope="gpu0")
        w.connect(sess["send"], ing["arrive"])
        w.connect(ing["forward"], sched["arrive"])
        w.connect(sched["completed"], sess["done"])
        w.connect(sched["dispatch"], launch["work"])
        w.connect(launch["next"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, sess["arrive"], ["s0", 2, 32, 32, 2, 100_000, "s0_pfx", 64, 0])
        return replay(w.compile())

    # Baseline: 50% MFU/MBU, 50_000 ns ingress/turn, eager launch + 20_000 ns prefill host, 100_000 ns think.
    base_eff = EfficiencySpec(gemm_mfu_bps=5000, gemm_mbu_bps=5000)
    base_rep = build_closed_loop(eff=base_eff, ideal_launch=False, ingress_fixed=50_000)
    # Even if roof_rep still carries ingress & think in simulation_end_ns, roofline_gap decouples them cleanly.
    roof_rep = build_closed_loop(
        eff=EfficiencySpec.roofline(), ideal_launch=True, ingress_fixed=50_000
    )

    gap = roofline_gap(base_rep, roof_rep, device_scopes=("gpu0",))
    assert isinstance(gap, RooflineGap)
    assert gap.baseline_device_ops_ns == 2 * gap.roofline_device_ops_ns
    assert gap.operator_efficiency_pct == 50.0
    assert gap.baseline_client_wait_ns == 100_000
    assert gap.baseline_active_wall_ns == gap.baseline_wall_ns - 100_000
    assert gap.overhead_breakdown_ns["ingress"] == 100_000  # 2 turns * 50_000
    assert gap.overhead_breakdown_ns["launch"] > 0
    assert gap.active_system_efficiency_pct < gap.operator_efficiency_pct
    assert gap.stage_headroom_ns["proj_gemm"]["headroom_ns"] == gap.roofline_device_ops_ns
    assert json.loads(json.dumps(gap.to_dict()))["operator_efficiency_pct"] == 50.0
