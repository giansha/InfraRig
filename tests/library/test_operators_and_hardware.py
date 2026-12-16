"""Tests for layered operator blocks, heterogeneous DeviceSpec (GPU/NPU/TPU), and QuantPolicy."""

from __future__ import annotations

from fractions import Fraction

import pytest

from infragym import SimPyScheduler
from infragym.analysis import summarize
from infragym.assembly import Model
from infragym.library import (
    BF16,
    FP8,
    FP16,
    GPU,
    INT8,
    MXFP4,
    NPU,
    NVFP4,
    TPU,
    W4A16_G128,
    DeviceSpec,
    DispatchSpec,
    DType,
    EfficiencySpec,
    ModelArch,
    NodeSpec,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    Workspace,
    components,
    derive_layer_params,
    device,
    node,
    replay,
    subsystem,
)
from infragym.library.blocks import (
    batch_join,
    cached_serving_batcher,
    closed_loop_source,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    launch_overhead_op,
    linear_attn_op,
    prefix_cache,
    request_source,
    serving_batcher,
    step_finish,
)
from infragym.library.blocks import comm as comm_blocks
from infragym.library.blocks import device as device_blocks
from infragym.library.blocks import execution as exec_blocks
from infragym.library.blocks import operators as op_blocks
from infragym.library.blocks import workloads as workload_blocks


def _run_single_batch(op_factory, *, hw: DeviceSpec, batch_payload: tuple):
    w = Workspace()
    dev = w.add("dev0", device(hw))
    kv = w.pool("kv", "page", 2048)
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=65536, max_num_seqs=8, page_size=16),
    )
    src = w.add("src", request_source())
    op = w.add("op", op_factory(dev))
    fin = w.add("fin", step_finish())

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.send(0, src["arrive"], batch_payload)
    return w.compile().build(components()).run()


def test_layered_block_namespaces_match_structural_hierarchy():
    assert op_blocks.gemm_op is gemm_op
    assert exec_blocks.launch_overhead_op is launch_overhead_op
    assert device_blocks.cached_serving_batcher is cached_serving_batcher
    assert hasattr(comm_blocks, "all_reduce_compute")
    assert hasattr(workload_blocks, "closed_loop_source")


def test_gemm_op_exact_roofline_and_nvfp4_speedup():
    hw = GPU(compute=200_000, memory=2_000, compute_rates={"fp8": 400_000, "fp4": 1_600_000})
    assert hw.precision_mult("fp16") == 1
    assert hw.precision_mult("fp8") == 2
    assert hw.precision_mult("fp4") == 8

    # At T=1, memory bound:
    # BF16 weights = 4096*4096*2 = 33_554_432 B, act = 16_384 B -> 33_570_816 / 2000 ns
    # NVFP4 ("9/2" bits = 9/16 B): weights = 9_437_184 B, act = 16_384 B -> 9_453_568 / 2000 ns
    bf16_run = _run_single_batch(
        lambda d: gemm_op(
            d.compute("matmul"), d.memory(), in_features=4096, out_features=4096, weight_bits=16
        ),
        hw=hw,
        batch_payload=("r1", 1, 1, "", 64, 0),
    )
    nvfp4_run = _run_single_batch(
        lambda d: gemm_op(
            d.compute("matmul"),
            d.memory(),
            in_features=4096,
            out_features=4096,
            weight_bits=NVFP4.bits,
            precision_mult=hw.precision_mult(NVFP4.compute_key, op_kind="matmul"),
        ),
        hw=hw,
        batch_payload=("r1", 1, 1, "", 64, 0),
    )
    assert bf16_run.now == Fraction(33_570_816, 2_000)
    assert nvfp4_run.now == Fraction(9_453_568, 2_000)
    assert nvfp4_run.now < bf16_run.now / 3

    # Compute-bound large prefill (T=1024): exact 8x compute speedup
    bf16_pref = _run_single_batch(
        lambda d: gemm_op(
            d.compute("matmul"), d.memory(), in_features=4096, out_features=4096, weight_bits=16
        ),
        hw=hw,
        batch_payload=("r1", 1024, 1, "", 64, 0),
    )
    nvfp4_pref = _run_single_batch(
        lambda d: gemm_op(
            d.compute("matmul"),
            d.memory(),
            in_features=4096,
            out_features=4096,
            weight_bits=NVFP4.bits,
            precision_mult=hw.precision_mult("fp4", op_kind="matmul"),
        ),
        hw=hw,
        batch_payload=("r1", 1024, 1, "", 64, 0),
    )
    assert bf16_pref.now == Fraction(34_359_738_368, 200_000)
    assert nvfp4_pref.now == Fraction(34_359_738_368, 1_600_000)


def test_gpu_unified_compute_contends_while_npu_cube_and_vector_overlap():
    """GPU routes matmul+vector to one shared compute engine; NPU decouples Cube and Vector."""

    def run_parallel_matmul_and_vector(hw: DeviceSpec) -> Fraction:
        w = Workspace()
        dev = w.add("dev0", device(hw))
        kv = w.pool("kv", "page", 256)
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=4096, max_num_seqs=4))
        src = w.add("src", request_source())
        fork = w.add("fork", launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=0))
        # Each branch needs 1e9 FLOP on its engine (10_000 ns solo at 100_000 FLOP/ns)
        op_mat = w.add(
            "op_mat",
            gemm_op(
                dev.compute("matmul"),
                dev.memory(),
                in_features=1000,
                out_features=1000,
                precision_mult=1,
            ),
        )
        op_vec = w.add(
            "op_vec",
            gemm_op(
                dev.compute("vector"),
                dev.memory(),
                in_features=1000,
                out_features=1000,
                precision_mult=1,
            ),
        )
        join = w.add("join", batch_join(branches=2))
        fin = w.add("fin", step_finish())

        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], fork["work"])
        w.connect(fork["next"], op_mat["work"])
        w.connect(fork["next"], op_vec["work"])
        w.connect(op_mat["next"], join["work"])
        w.connect(op_vec["next"], join["work"])
        w.connect(join["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, src["arrive"], ("r1", 500, 1, "", 64, 0))
        return w.compile().build(components()).run().now

    # GPU: both matmul and vector contend on the single unified compute flow -> 20_000 ns!
    gpu_time = run_parallel_matmul_and_vector(GPU(compute=100_000, memory=100_000))
    assert gpu_time == Fraction(20_000)

    # NPU: matmul runs on Cube (100_000) and vector runs on Vector (100_000) in parallel -> 10_000 ns!
    npu_time = run_parallel_matmul_and_vector(NPU(cube=100_000, vector=100_000, memory=100_000))
    assert npu_time == Fraction(10_000)

    # TPU: matmul runs on MXU (100_000) and vector runs on VPU (100_000) in parallel -> 10_000 ns!
    tpu_time = run_parallel_matmul_and_vector(TPU(mxu=100_000, vpu=100_000, memory=100_000))
    assert tpu_time == Fraction(10_000)


def test_heterogeneous_node_mounts_mixed_gpu_npu_tpu_and_custom_dtypes():
    custom_q4 = DType("q4_k_m", "97/20", "fp16")
    assert custom_q4.bytes_per_element == Fraction(97, 160)
    assert MXFP4.bytes_per_element == Fraction(17, 32)
    assert W4A16_G128.bytes_per_element == Fraction(33, 64)

    hetero = NodeSpec(
        devices=(
            GPU(compute=200_000, memory=2_000, compute_rates={"fp4": 1_600_000}, copy_bw=64),
            NPU(
                cube=320_000, vector=40_000, memory=1_600, cube_rates={"int8": 640_000}, sdma_bw=50
            ),
            TPU(mxu=900_000, vpu=60_000, memory=1_600, vmem_bw=8_000, vmem_bytes=128 * 1024**2),
        ),
        local=400,
        tx=100,
        rx=100,
        host=8,
    )
    w = Workspace()
    n0 = w.add("n0", node(hetero))
    assert [d.arch_family for d in n0.devices] == ["gpu", "npu", "tpu"]
    assert n0.devices[0].copy().name == "n0/gpu0/copy"
    assert n0.devices[1].compute("matmul").name == "n0/npu1/cube"
    assert n0.devices[1].compute("vector").name == "n0/npu1/vector"
    assert n0.devices[1].copy("sdma").name == "n0/npu1/sdma"
    assert n0.devices[2].compute("matmul").name == "n0/tpu2/mxu"
    assert n0.devices[2].memory("vmem").name == "n0/tpu2/vmem"


def test_gqa_vs_linear_attn_context_scaling_and_pv_precision():
    hw = GPU(compute=200_000, memory=2_000, compute_rates={"fp4": 1_600_000})

    def decode_step_ns(op_builder, prompt_len: int) -> Fraction:
        w = Workspace()
        dev = w.add("gpu0", device(hw))
        kv = w.pool("kv", "page", 10_000)
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=65_536, max_num_seqs=4, page_size=16),
        )
        src = w.add("src", request_source())
        op = w.add("op", op_builder(dev))
        fin = w.add("fin", step_finish())
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, src["arrive"], ("r1", prompt_len, 2, "", 64, 0))
        run = w.compile().build(components()).run()
        spans = [s for s in run.spans if s.activity_id.startswith("op:")]
        assert len(spans) == 2
        return spans[1].end - spans[1].start

    lin_short = decode_step_ns(
        lambda d: linear_attn_op(
            d.compute("linear_attn"),
            d.memory(),
            num_k_heads=16,
            num_v_heads=32,
            key_head_dim=128,
            value_head_dim=128,
        ),
        256,
    )
    lin_long = decode_step_ns(
        lambda d: linear_attn_op(
            d.compute("linear_attn"),
            d.memory(),
            num_k_heads=16,
            num_v_heads=32,
            key_head_dim=128,
            value_head_dim=128,
        ),
        8192,
    )
    assert lin_short == lin_long and lin_short > 0

    gqa_short = decode_step_ns(
        lambda d: gqa_attention_op(
            d.compute("attention"), d.memory(), num_q_heads=16, num_kv_heads=2, head_dim=256
        ),
        256,
    )
    gqa_long = decode_step_ns(
        lambda d: gqa_attention_op(
            d.compute("attention"), d.memory(), num_q_heads=16, num_kv_heads=2, head_dim=256
        ),
        8192,
    )
    assert gqa_long > gqa_short * 20

    exact_v = _run_single_batch(
        lambda d: gqa_attention_op(
            d.compute("attention"),
            d.memory(),
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=256,
            kv_bits=NVFP4.bits,
            qk_precision_mult=1,
            pv_precision_mult=1,
        ),
        hw=hw,
        batch_payload=("r1", 4096, 1, "", 64, 0),
    )
    fp4_pv = _run_single_batch(
        lambda d: gqa_attention_op(
            d.compute("attention"),
            d.memory(),
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=256,
            kv_bits=NVFP4.bits,
            qk_precision_mult=1,
            pv_precision_mult=8,
        ),
        hw=hw,
        batch_payload=("r1", 4096, 1, "", 64, 0),
    )
    assert fp4_pv.now < exact_v.now


def test_grouped_moe_coupon_collector_and_routing_skew():
    hw = GPU(compute=200_000, memory=1_800, compute_rates={"fp4": 1_600_000})

    def run_moe(tokens: int, skew_bps: int) -> Fraction:
        return _run_single_batch(
            lambda d: grouped_moe_op(
                d.compute("moe"),
                d.memory(),
                hidden_size=2048,
                moe_intermediate_size=512,
                num_experts=256,
                top_k=8,
                shared_intermediate_size=512,
                layers=40,
                weight_bits=NVFP4.bits,
                routing_skew_bps=skew_bps,
                precision_mult=8,
            ),
            hw=hw,
            batch_payload=("r1", tokens, 1, "", 64, 0),
        ).now

    t1 = run_moe(1, 0)
    t4_unif = run_moe(4, 0)
    t4_skewed = run_moe(4, 10_000)
    assert t4_unif > t1 * 3
    assert t4_skewed < t4_unif / 2
    assert t4_skewed >= t1


def test_launch_overhead_graph_vs_eager():
    hw = GPU(compute=200_000, memory=2_000)

    def run_mode(graph_max_tokens: int):
        w = Workspace()
        dev = w.add("gpu0", device(hw))
        kv = w.pool("kv", "page", 256)
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=512, max_num_seqs=4))
        src = w.add("src", request_source())
        launch = w.add(
            "launch",
            launch_overhead_op(
                kernels_per_step=200,
                eager_per_kernel_ns=5_000,
                graph_replay_ns=2_000,
                graph_max_tokens=graph_max_tokens,
            ),
        )
        elem = w.add("elem", elementwise_op(dev.memory(), bytes_per_token=2000, layers=1))
        fin = w.add("fin", step_finish())
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], launch["work"])
        w.connect(launch["next"], elem["work"])
        w.connect(elem["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.send(0, src["arrive"], ("r1", 64, 4, "", 64, 0))
        return w.compile().build(components()).run()

    eager = run_mode(0)
    graph = run_mode(32)
    assert eager.now - graph.now == 3 * (200 * 5_000 - 2_000)


def _build_hybrid_moe_workspace(hw: DeviceSpec, quant: QuantPolicy, *, graph_max_tokens: int = 32):
    hf_cfg = {
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 151_936,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "attn_output_gate": True,
        }
    }
    arch = ModelArch.from_hf_config(hf_cfg)
    assert arch.full_attn_layers == 10 and arch.linear_attn_layers == 30

    params = derive_layer_params(
        arch,
        hw,
        quant,
        ParallelSpec(tp=1, ep=1),
        EfficiencySpec(),
        graph_max_tokens=graph_max_tokens,
    )

    @subsystem
    def hybrid_forward(w, dev, p):
        launch = w.add("launch", launch_overhead_op(**p["launch"]))
        elem = w.add("elem", elementwise_op(dev.memory(), **p["elementwise"]))
        f_proj = w.add("full_proj", gemm_op(dev.compute("matmul"), dev.memory(), **p["full_proj"]))
        gqa = w.add(
            "gqa", gqa_attention_op(dev.compute("attention"), dev.memory(), **p["gqa_attention"])
        )
        l_proj = w.add(
            "linear_proj", gemm_op(dev.compute("matmul"), dev.memory(), **p["linear_proj"])
        )
        lin = w.add(
            "linear", linear_attn_op(dev.compute("linear_attn"), dev.memory(), **p["linear_attn"])
        )
        moe = w.add("moe", grouped_moe_op(dev.compute("moe"), dev.memory(), **p["moe_ffn"]))
        head = w.add("lm_head", gemm_op(dev.compute("matmul"), dev.memory(), **p["lm_head"]))
        fin = w.add("finish", step_finish())

        chain = [launch, elem, f_proj, gqa, l_proj, lin, moe, head]
        for a, b in zip(chain, chain[1:]):
            w.connect(a["next"], b["work"])
        w.connect(head["next"], fin["work"])
        return {"work": launch["work"], "done": fin["done"]}

    w = Workspace()
    dev = w.add(f"{hw.arch_family}0", device(hw))
    kv = w.pool("kv", "page", 2048)
    cache = w.add("radix", prefix_cache(kv))
    sched = w.add(
        "sched",
        cached_serving_batcher(
            kv,
            max_num_batched_tokens=2048,
            max_num_seqs=4,
            page_size=64,
            policy="fcfs",
            spec_draft_tokens=3,
            spec_accept_weights=[1, 2, 4, 3],
            seed=7,
        ),
    )
    fwd = w.add("forward", hybrid_forward(dev, params))
    clients = w.add("clients", closed_loop_source(think_jitter_ns=100_000, seed=7))

    w.connect(clients["send"], sched["arrive"])
    w.connect(sched["completed"], clients["done"])
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    kv_bpt = params["summary"]["kv_bytes_per_token"]
    w.send(0, clients["arrive"], ("chat0", 2, 256, 64, 12, 1_000_000, "sys_prompt", kv_bpt, 0))
    return w.compile(), params


def test_end_to_end_hybrid_moe_across_gpu_and_npu_and_json_replay(tmp_path):
    gpu_hw = GPU(
        compute=209_500,
        memory=1_792,
        compute_rates={"fp8": 419_000, "fp4": 1_676_000},
        memory_bytes=32 * 1024**3,
        dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
    )
    nvfp4_policy = QuantPolicy(
        weight=NVFP4,
        activation=BF16,
        kv_cache=NVFP4,
        overrides={
            "lm_head": QuantRule(weight=BF16),
            "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
        },
    )
    model, params = _build_hybrid_moe_workspace(gpu_hw, nvfp4_policy)
    assert 15 * 1024**3 < params["summary"]["total_weight_bytes"] < 26 * 1024**3
    assert params["summary"]["memory_headroom_bytes"] > 5 * 1024**3
    assert params["summary"]["linear_state_bytes_per_seq"] == 30 * 32 * 128 * 128 * 4
    assert params["routing"]["moe_ffn"] == "compute"

    path = tmp_path / "hybrid_moe.json"
    model.save(path)
    report = replay(Model.load(path))
    assert report["actor_reports"]["radix"]["l1_hits"] == 1
    assert len(report["actor_reports"]["sched"]["requests"]) == 2
    assert report["actor_reports"]["sched"]["avg_accept_length"] > 1.0

    run = Model.load(path).build(components()).run()
    assert run.reason == "Completed"
    stages = {s.activity_id.split(":")[2] for s in run.spans}
    assert {
        "launch",
        "elementwise",
        "full_attn_proj",
        "gqa_attention",
        "linear_attn_proj",
        "linear_attn",
        "grouped_moe",
        "lm_head",
    } <= stages

    # Same model architecture & workspace runs cleanly on Ascend-style NPU with W8A8 policy!
    npu_hw = NPU(
        cube=380_000,
        vector=48_000,
        memory=1_600,
        cube_rates={"int8": 760_000},
        memory_bytes=64 * 1024**3,
    )
    w8a8 = QuantPolicy(
        weight=INT8,
        activation=INT8,
        kv_cache=FP16,
        overrides={"lm_head": QuantRule(weight=FP16, activation=FP16)},
    )
    npu_model, npu_params = _build_hybrid_moe_workspace(npu_hw, w8a8)
    assert npu_params["routing"]["moe_ffn"] == "cube"
    assert npu_params["routing"]["elementwise"] == "vector"
    assert npu_params["moe_ffn"]["precision_mult"] == 2
    assert replay(npu_model)["actor_reports"]["radix"]["l1_hits"] == 1


def test_dense_model_arch_and_tp_sharding_on_tpu_and_gpu():
    llama_cfg = {
        "hidden_size": 8192,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 28_672,
        "vocab_size": 128_256,
    }
    arch = ModelArch.from_hf_config(llama_cfg)
    assert arch.full_attn_layers == 80 and arch.linear_attn_layers == 0 and arch.num_experts == 0

    h100 = GPU(
        compute=989_000, memory=3_350, compute_rates={"fp8": 1_979_000}, memory_bytes=80 * 1024**3
    )
    fp8_pol = QuantPolicy(
        weight=FP8, activation=FP8, kv_cache=FP8, overrides={"lm_head": QuantRule(weight=BF16)}
    )
    p_tp1 = derive_layer_params(arch, h100, fp8_pol, ParallelSpec(tp=1))
    p_tp8 = derive_layer_params(arch, h100, fp8_pol, ParallelSpec(tp=8))
    assert "dense_ffn" in p_tp8 and "moe_ffn" not in p_tp8 and "linear_attn" not in p_tp8
    assert p_tp8["gqa_attention"]["num_q_heads"] == 8
    assert p_tp8["gqa_attention"]["num_kv_heads"] == 1
    assert p_tp8["dense_ffn"]["out_features"] == 28_672 // 8
    assert p_tp8["summary"]["total_weight_bytes"] * 8 == p_tp1["summary"]["total_weight_bytes"]

    # TPU XLA compiled dispatch derives zero eager launch overhead
    tpu = TPU(mxu=918_000, vpu=64_000, memory=1_600, mxu_rates={"fp8": 1_836_000})
    p_tpu = derive_layer_params(arch, tpu, fp8_pol, ParallelSpec(tp=8))
    assert p_tpu["launch"]["eager_per_kernel_ns"] == 0
    assert p_tpu["routing"]["dense_ffn"] == "mxu"


def test_hybrid_moe_heap_simpy_equivalence():
    pytest.importorskip("simpy")
    gpu_hw = GPU(compute=209_500, memory=1_792, compute_rates={"fp4": 1_676_000})
    model, _ = _build_hybrid_moe_workspace(gpu_hw, QuantPolicy(weight=NVFP4, kv_cache=NVFP4))
    heap_run = model.build(components()).run()
    simpy_run = model.build(components(), scheduler=SimPyScheduler).run()
    assert heap_run.now == simpy_run.now
    assert len(heap_run.spans) == len(simpy_run.spans)
    assert summarize(heap_run.spans) == summarize(simpy_run.spans)
