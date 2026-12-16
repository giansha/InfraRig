"""Tests for operator-level microbenchmark calibration, calibrated Flows, and CSV store."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction

import pytest

from infragym import SimPyScheduler
from infragym.assembly import Model
from infragym.library import (
    BF16,
    FP8,
    GPU,
    NPU,
    NVFP4,
    BenchPlan,
    CalibrationStore,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    Workspace,
    build_bench_plan,
    components,
    derive_layer_params,
    device,
    replay,
    run_microbench,
    subsystem,
)
from infragym.library.blocks import (
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    linear_attn_op,
    request_source,
    serving_batcher,
    step_finish,
)
from infragym.library.calibration import main as calib_cli_main


def _run_op(op_factory, *, hw, requests):
    w = Workspace()
    dev = w.add("dev0", device(hw))
    kv = w.pool("kv", "page", 4096)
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
    for at_ns, payload in requests:
        w.send(at_ns, src["arrive"], payload)
    return w.compile().build(components()).run()


def test_calibrated_gemm_exact_anchors_interp_extrap_and_contention():
    hw = GPU(compute=100_000, memory=1_000)
    # 10 layers; measured 1-layer anchors: tokens=4 -> 1000 ns, tokens=16 -> 2200 ns
    pts = [[4, 1000], [16, 2200]]

    def make_gemm(layers=10, streams=1):
        return lambda d: gemm_op(
            d.compute("matmul"),
            d.memory(),
            in_features=1024,
            out_features=1024,
            layers=layers,
            weight_bits=16,
            act_bits=16,
            calib_points=pts,
            calib_ref_compute_rate=100_000,
            calib_ref_memory_rate=1_000,
            streams=streams,
        )

    # Exact anchor hit at tokens=4 -> 10 * 1000 = 10_000 ns
    r_anchor = _run_op(make_gemm(), hw=hw, requests=[(0, ("r1", 4, 1, "", 64, 0))])
    assert r_anchor.now == Fraction(10_000)

    # Exact piecewise-linear interpolation at midpoint tokens=10 -> 10 * 1600 = 16_000 ns
    r_mid = _run_op(make_gemm(), hw=hw, requests=[(0, ("r1", 10, 1, "", 64, 0))])
    assert r_mid.now == Fraction(16_000)

    # Extrapolation beyond max anchor tokens=64 (> 16) uses efficiency-ratio scaling along T_roof
    # Raw weights (1L) = 1024*1024*2 = 2_097_152 B; act(T) = T*2048*2 = 4096*T B
    # Compute(T) = 2*T*1024*1024 = 2_097_152 * T FLOP
    # At T=16: T_c = 335.54432 ns, T_m = (2_097_152 + 65_536)/1000 = 2162.688 ns -> mem bound
    # At T=64: T_c = 1342.17728 ns, T_m = (2_097_152 + 262_144)/1000 = 2359.296 ns -> mem bound
    # Expected 10L duration = 22_000 * (2359.296 / 2162.688) = 22_000 * (2359296 / 2162688)
    r_extrap = _run_op(make_gemm(), hw=hw, requests=[(0, ("r1", 64, 1, "", 64, 0))])
    expected_extrap = Fraction(22_000) * Fraction(2_097_152 + 64 * 4096, 2_097_152 + 16 * 4096)
    assert r_extrap.now == expected_extrap

    # Shared-resource contention: two identical calibrated ops running concurrently on same GPU
    # must contend on compute+memory and each finish in 2 * 10_000 = 20_000 ns (not 10_000 ns!).
    w = Workspace()
    dev = w.add("dev0", device(hw))
    kv1, kv2 = w.pool("kv1", "page", 256), w.pool("kv2", "page", 256)
    s1 = w.add("s1", serving_batcher(kv1, max_num_batched_tokens=1024, max_num_seqs=4))
    s2 = w.add("s2", serving_batcher(kv2, max_num_batched_tokens=1024, max_num_seqs=4))
    src1, src2 = w.add("src1", request_source()), w.add("src2", request_source())
    op1 = w.add("op1", make_gemm()(dev))
    op2 = w.add("op2", make_gemm()(dev))
    f1, f2 = w.add("f1", step_finish()), w.add("f2", step_finish())
    for src, sched, op, fin in ((src1, s1, op1, f1), (src2, s2, op2, f2)):
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
    w.send(0, src1["arrive"], ("a", 4, 1, "", 64, 0))
    w.send(0, src2["arrive"], ("b", 4, 1, "", 64, 0))
    contended = w.compile().build(components()).run()
    assert contended.now == Fraction(20_000)


def test_calibrated_moe_and_elementwise_exact_and_layers_scaling():
    hw = GPU(compute=200_000, memory=2_000)
    moe_run = _run_op(
        lambda d: grouped_moe_op(
            d.compute("moe"),
            d.memory(),
            hidden_size=512,
            moe_intermediate_size=256,
            num_experts=16,
            top_k=2,
            layers=4,
            calib_points=[[8, 500], [32, 1200]],
            calib_ref_compute_rate=200_000,
            calib_ref_memory_rate=2_000,
        ),
        hw=hw,
        requests=[(0, ("r1", 8, 1, "", 64, 0))],
    )
    assert moe_run.now == Fraction(4 * 500)

    elem_run = _run_op(
        lambda d: elementwise_op(
            d.memory(),
            bytes_per_token=4096,
            layers=5,
            calib_points=[[8, 300], [32, 900]],
            calib_ref_memory_rate=2_000,
        ),
        hw=hw,
        requests=[(0, ("r1", 20, 1, "", 64, 0))],
    )
    # Linear midpoint between (8, 300) and (32, 900) at x=20 is 600 ns/layer * 5 layers = 3000 ns
    assert elem_run.now == Fraction(3_000)


def test_calibrated_gqa_attention_2d_phases_and_partial_fallback():
    hw = GPU(compute=100_000, memory=1_000)
    # 2D grid for prefill only; decode should seamlessly fall back to roofline!
    pref_pts = [
        ["prefill", 16, 16, 400],
        ["prefill", 16, 64, 700],
        ["prefill", 64, 64, 1600],
        ["prefill", 64, 128, 2400],
    ]
    # Single request with prompt=16, max_new_tokens=2 -> step 1 is prefill(16, kv=16), step 2 is decode(1, kv=16)
    run_pref_only = _run_op(
        lambda d: gqa_attention_op(
            d.compute("attention"),
            d.memory(),
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=64,
            layers=3,
            calib_points=pref_pts,
            calib_ref_compute_rate=100_000,
            calib_ref_memory_rate=1_000,
        ),
        hw=hw,
        requests=[(0, ("r1", 16, 2, "", 64, 0))],
    )
    spans = [s for s in run_pref_only.spans if s.activity_id.endswith(":gqa_attention")]
    assert len(spans) == 2
    # Step 1 (prefill at exact anchor (16, 16)): 3 * 400 = 1200 ns
    assert spans[0].end - spans[0].start == Fraction(1_200)
    # Step 2 (decode): falls back to roofline (positive, not crashed)
    assert spans[1].end - spans[1].start > 0

    # Now provide both prefill and decode anchors -> both phases hit exact calibrated values
    both_pts = pref_pts + [
        ["decode", 1, 16, 250],
        ["decode", 1, 64, 550],
    ]
    run_both = _run_op(
        lambda d: gqa_attention_op(
            d.compute("attention"),
            d.memory(),
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=64,
            layers=3,
            calib_points=both_pts,
            calib_ref_compute_rate=100_000,
            calib_ref_memory_rate=1_000,
        ),
        hw=hw,
        requests=[(0, ("r1", 16, 2, "", 64, 0))],
    )
    spans_b = [s for s in run_both.spans if s.activity_id.endswith(":gqa_attention")]
    assert spans_b[0].end - spans_b[0].start == Fraction(1_200)
    # Decode step sees total_kv = 17 (prompt 16 + 1 generated token):
    # Linear interp between (1, 16)->250 and (1, 64)->550 at kv=17 -> 250 + 300*(1/48) = 256.25 ns/L
    expected_dec = Fraction(3) * (Fraction(250) + Fraction(300, 48))
    assert spans_b[1].end - spans_b[1].start == expected_dec


def test_calibrated_linear_attn_phase_separation():
    hw = GPU(compute=100_000, memory=1_000)
    pts = [
        ["prefill", 16, 800],
        ["prefill", 64, 2400],
        ["decode", 1, 350],
        ["decode", 4, 600],
    ]
    run = _run_op(
        lambda d: linear_attn_op(
            d.compute("linear_attn"),
            d.memory(),
            num_k_heads=4,
            num_v_heads=8,
            key_head_dim=64,
            value_head_dim=64,
            layers=2,
            calib_points=pts,
            calib_ref_compute_rate=100_000,
            calib_ref_memory_rate=1_000,
        ),
        hw=hw,
        requests=[(0, ("r1", 16, 2, "", 64, 0))],
    )
    spans = [s for s in run.spans if s.activity_id.endswith(":linear_attn")]
    assert len(spans) == 2
    assert spans[0].end - spans[0].start == Fraction(1_600)  # 2 * 800
    assert spans[1].end - spans[1].start == Fraction(700)  # 2 * 350


def test_calibration_store_lazy_on_demand_loading_strict_matching_and_merge(tmp_path):
    store = CalibrationStore()
    sig_gemm = {
        "in_features": 2048,
        "out_features": 4096,
        "matrices": 1,
        "weight_bits": NVFP4.bits,  # "9/2"
        "act_bits": 16,
        "compute_key": "fp4",
    }
    store.add_record(
        hardware_id="rtx5090d",
        backend="sglang_cutlass",
        op_kind="gemm",
        signature=sig_gemm,
        point={"tokens": 1},
        latency_ns=4_500,
        source="bench",
    )
    store.add_record(
        hardware_id="rtx5090d",
        backend="sglang_cutlass",
        op_kind="gemm",
        signature=sig_gemm,
        point={"tokens": 64},
        latency_ns=12_000,
        source="bench",
    )
    store.add_record(
        hardware_id="rtx5090d",
        backend="sglang_cutlass",
        op_kind="elementwise",
        signature={"bytes_per_token": 40960},
        point={"tokens": 64},
        latency_ns=2_500,
    )
    store.add_record(
        hardware_id="ascend_910b",
        backend="cann",
        op_kind="gemm",
        signature={**sig_gemm, "weight_bits": 8, "act_bits": 8, "compute_key": "int8"},
        point={"tokens": 64},
        latency_ns=9_000,
    )
    saved = store.save(tmp_path)
    assert len(saved) == 3

    # Re-open directory: ZERO files should be read until queried!
    lazy = CalibrationStore.open(tmp_path)
    assert lazy.loaded_files == ()

    # Query only rtx5090d + gemm (also test decimal "4.5" matching "9/2"!)
    pts = lazy.lookup(
        hardware_id="RTX5090D",
        backend="sglang_cutlass",
        op_kind="gemm",
        signature={**sig_gemm, "weight_bits": "4.5"},
    )
    assert pts == [[1, 4_500], [64, 12_000]]
    assert lazy.loaded_files == (tmp_path / "rtx5090d" / "gemm.csv",)

    # Strict matching: wrong backend, wrong hardware, or wrong bitwidth returns []
    assert (
        lazy.lookup(hardware_id="rtx5090d", backend="triton", op_kind="gemm", signature=sig_gemm)
        == []
    )
    assert (
        lazy.lookup(
            hardware_id="rtx5090d",
            backend="sglang_cutlass",
            op_kind="gemm",
            signature={**sig_gemm, "weight_bits": 16},
        )
        == []
    )

    # Save a new backend into the same directory -> preserves existing sglang_cutlass rows!
    add_store = CalibrationStore()
    add_store.add_record(
        hardware_id="rtx5090d",
        backend="triton",
        op_kind="gemm",
        signature=sig_gemm,
        point={"tokens": 64},
        latency_ns=15_000,
    )
    add_store.save(tmp_path)
    reloaded = CalibrationStore.open(tmp_path)
    assert reloaded.lookup(
        hardware_id="rtx5090d", backend="sglang_cutlass", op_kind="gemm", signature=sig_gemm
    ) == [[1, 4_500], [64, 12_000]]
    assert reloaded.lookup(
        hardware_id="rtx5090d", backend="triton", op_kind="gemm", signature=sig_gemm
    ) == [[64, 15_000]]

    # Single-file CSV loading also works cleanly
    single = CalibrationStore.open(tmp_path / "rtx5090d" / "gemm.csv")
    assert single.lookup(
        hardware_id="rtx5090d", backend="triton", op_kind="gemm", signature=sig_gemm
    ) == [[64, 15_000]]

    # CLI inspect smoke test
    assert calib_cli_main(["inspect", str(tmp_path)]) == 0


def test_bench_plan_microbench_derive_layer_params_and_self_contained_json_replay(tmp_path):
    arch = ModelArch(
        hidden_size=1024,
        num_layers=6,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=8192,
        full_attn_layers=2,
        linear_attn_layers=4,
        linear_num_k_heads=4,
        linear_num_v_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        num_experts=16,
        top_k=2,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
    )
    hw = GPU(compute=200_000, memory=2_000, compute_rates={"fp8": 400_000, "fp4": 1_000_000})
    quant = QuantPolicy(
        weight=NVFP4,
        activation=BF16,
        kv_cache=FP8,
        overrides={"shared_expert": QuantRule(weight=BF16, activation=BF16)},
    )

    plan = build_bench_plan(
        arch,
        hw,
        quant,
        ParallelSpec(tp=1, ep=1),
        hardware_id="rtx5090d",
        backend="sglang_cutlass",
        token_grid=(1, 16, 64),
        decode_token_grid=(1, 4),
        kv_len_grid=(64, 256),
    )
    assert (
        plan.unique_operators == 8
    )  # full_proj, gqa, linear_proj, linear_attn, moe, shared_ffn, elem, lm_head
    assert plan.skipped_cached == 0

    # Round-trip BenchPlan JSON (simulating shipping plan to a remote GPU server)
    plan_file = tmp_path / "plan.json"
    plan.save(plan_file)
    loaded_plan = BenchPlan.load(plan_file)
    assert len(loaded_plan.tasks) == len(plan.tasks)

    # Run microbench, intentionally skipping linear_attn to test partial calibration + fallback!
    def mock_runner(task):
        if task.op_kind == "linear_attn":
            return None
        tok = int(task.point["tokens"])
        # Make full_proj artificially faster than nominal roofline to verify diagnostic warning!
        if "full_proj" in task.op_roles:
            return 10
        return 500 + tok * 20

    calib_dir = tmp_path / "calib_db"
    res = run_microbench(loaded_plan, mock_runner, save_dir=calib_dir, source="synthetic_test")
    assert res.measured_count > 0
    assert res.skipped_count > 0
    assert all(p.is_file() for p in res.saved_files)

    # Incremental re-plan against saved store: all measured tasks are skipped; only linear_attn remains!
    plan2 = build_bench_plan(
        arch,
        hw,
        quant,
        ParallelSpec(tp=1, ep=1),
        hardware_id="rtx5090d",
        backend="sglang_cutlass",
        existing=calib_dir,
        token_grid=(1, 16, 64),
        decode_token_grid=(1, 4),
        kv_len_grid=(64, 256),
    )
    assert plan2.skipped_cached == res.measured_count
    assert all(t.op_kind == "linear_attn" for t in plan2.tasks)

    # Derive layer params using external calibration directory
    params = derive_layer_params(
        arch,
        hw,
        quant,
        ParallelSpec(tp=1, ep=1),
        EfficiencySpec(),
        calibration=calib_dir,
        hardware_id="rtx5090d",
        backend="sglang_cutlass",
    )
    report = params["calibration_report"]
    assert "linear_attn" in report["fallback_to_roofline"]
    assert "full_proj" in report["calibrated"]
    assert "moe_ffn" in report["calibrated"]
    assert "shared_ffn" in report["calibrated"]
    assert report["calibrated"]["full_proj"]["faster_than_roofline"] is True
    assert "warning" in report["calibrated"]["full_proj"]
    assert "calib_points" not in params["linear_attn"]  # cleanly falls back to roofline

    # Missing hardware_id must fail loudly
    with pytest.raises(ValueError, match="hardware_id"):
        derive_layer_params(arch, hw, quant, calibration=calib_dir)

    # Build a workspace using calibrated params, compile to Model JSON, DELETE the CSV dir,
    # and verify 100% self-contained deterministic offline replay!
    @subsystem
    def forward(w, dev):
        fp = w.add("full_proj", gemm_op(dev.compute("matmul"), dev.memory(), **params["full_proj"]))
        gqa = w.add(
            "gqa",
            gqa_attention_op(dev.compute("attention"), dev.memory(), **params["gqa_attention"]),
        )
        la = w.add(
            "la", linear_attn_op(dev.compute("linear_attn"), dev.memory(), **params["linear_attn"])
        )
        moe = w.add("moe", grouped_moe_op(dev.compute("moe"), dev.memory(), **params["moe_ffn"]))
        sh = w.add("sh", gemm_op(dev.compute("matmul"), dev.memory(), **params["shared_ffn"]))
        el = w.add("el", elementwise_op(dev.memory(), **params["elementwise"]))
        lm = w.add("lm", gemm_op(dev.compute("matmul"), dev.memory(), **params["lm_head"]))
        fin = w.add("fin", step_finish())
        w.connect(fp["next"], gqa["work"])
        w.connect(gqa["next"], la["work"])
        w.connect(la["next"], moe["work"])
        w.connect(moe["next"], sh["work"])
        w.connect(sh["next"], el["work"])
        w.connect(el["next"], lm["work"])
        w.connect(lm["next"], fin["work"])
        return {"work": fp["work"], "done": fin["done"]}

    w = Workspace()
    dev = w.add("gpu0", device(hw))
    kv = w.pool("kv", "page", 2048)
    sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=4096, max_num_seqs=4))
    src = w.add("src", request_source())
    fwd = w.add("fwd", forward(dev))
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])
    w.send(0, src["arrive"], ("req0", 16, 2, "", params["summary"]["kv_bytes_per_token"], 0))

    model_file = tmp_path / "calibrated_model.json"
    w.compile().save(model_file)
    shutil.rmtree(calib_dir)  # Delete external CSVs completely!
    assert not calib_dir.exists()

    reloaded_model = Model.load(model_file)
    rep = replay(reloaded_model)
    assert rep["simulation_end_ns"] > 0
    # Verify calibrated full_proj (2 layers * 10 ns) hit exact calibrated value on prefill!
    fp_spans = [
        s
        for s in reloaded_model.build(components()).run().spans
        if s.activity_id.endswith(":full_attn_proj")
    ]
    assert fp_spans[0].end - fp_spans[0].start == Fraction(20)

    # Also verify exact Heap vs SimPy equivalence if simpy is installed
    try:
        import simpy  # noqa: F401
    except ImportError:
        return
    simpy_rep = replay(reloaded_model, scheduler=SimPyScheduler)
    assert simpy_rep["simulation_end_ns"] == rep["simulation_end_ns"]


def test_heterogeneous_npu_calibration_uses_decoupled_compute_unit_rate():
    npu = NPU(cube=380_000, vector=48_000, memory=1_600, cube_rates={"int8": 760_000})
    arch = ModelArch(
        hidden_size=512,
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=1024,
    )
    store = CalibrationStore()
    plan = build_bench_plan(
        arch,
        npu,
        QuantPolicy(),
        hardware_id="ascend_910b",
        backend="cann",
        token_grid=(8,),
        decode_token_grid=(1,),
        kv_len_grid=(64,),
    )
    run_microbench(plan, lambda t: 1000, store=store)
    params = derive_layer_params(
        arch, npu, QuantPolicy(), calibration=store, hardware_id="ascend_910b", backend="cann"
    )
    assert params["full_proj"]["calib_ref_compute_rate"] == 380_000
    assert params["full_proj"]["calib_ref_memory_rate"] == 1_600
    assert params["elementwise"]["calib_ref_memory_rate"] == 1_600
    assert "calib_ref_compute_rate" not in params["elementwise"]
    assert json.dumps(params["calibration_report"])
