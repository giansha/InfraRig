"""Tests for v0.4.1 long-context attention, ingress delay, Q8_0, Mamba-2 parsing, and VRAM budgeting."""

from __future__ import annotations

import ast
import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import (
    BF16,
    FP8,
    GPU,
    NPU,
    TPU,
    ModelArch,
    QuantPolicy,
    QuantRule,
    Workspace,
    derive_layer_params,
    device,
    estimate_memory_budget,
    replay,
)
from infrarig.library.blocks import (
    gemm_op,
    gqa_attention_op,
    request_source,
    serving_batcher,
    step_finish,
)
from infrarig.library.quant import Q8_0, parse_bits

GIB = 1024**3


def test_q8_0_exact_rational_and_serialization():
    assert Q8_0.name == "q8_0"
    assert parse_bits(Q8_0.bits) == Fraction(17, 2)
    assert Q8_0.bytes_per_element == Fraction(17, 16)
    assert Q8_0.compute_key == "int8"
    assert json.loads(json.dumps({"bits": Q8_0.bits}))["bits"] == "17/2"

    # Works cleanly inside gemm_op and Workspace compilation.
    w = Workspace(stages=["gemm"])
    dev = w.add("d0", device(GPU(compute=1000, memory=1000)))
    op = w.add(
        "mm",
        gemm_op(
            dev.compute(),
            dev.memory(),
            in_features=64,
            out_features=64,
            weight_bits=Q8_0.bits,
            act_bits=16,
        ),
        scope="d0",
    )
    kv = w.pool("kv", "page", 8)
    src = w.add("src", request_source())
    sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=16, max_num_seqs=1), scope="d0")
    fin = w.add("fin", step_finish(), scope="d0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.connect(sched["completed"], src["done"])
    w.send(0, src["arrive"], ["r1", 8, 1, "", 16, 0])
    rep = replay(w.compile(), scheduler=HeapScheduler)
    assert rep["simulation_end_ns"] > 0


def test_from_hf_config_maps_mamba2_ssm_keys_without_breaking_explicit_linear():
    mamba2_cfg = {
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 6144,
        "full_attention_interval": 4,
        "ssm_heads": 64,
        "ssm_head_dim": 64,
        "ssm_d_state": 128,
    }
    arch = ModelArch.from_hf_config(mamba2_cfg)
    assert arch.full_attn_layers == 4
    assert arch.linear_attn_layers == 12
    assert arch.linear_num_v_heads == 64
    assert arch.linear_num_k_heads == 64
    assert arch.linear_value_head_dim == 64
    assert arch.linear_key_head_dim == 128

    # Explicit linear_* keys take precedence over ssm_* fallbacks.
    hybrid_cfg = {
        **mamba2_cfg,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 96,
        "linear_value_head_dim": 48,
    }
    arch_explicit = ModelArch.from_hf_config(hybrid_cfg)
    assert arch_explicit.linear_num_k_heads == 8
    assert arch_explicit.linear_num_v_heads == 32
    assert arch_explicit.linear_key_head_dim == 96
    assert arch_explicit.linear_value_head_dim == 48


def test_effective_kv_page_size_alignment_and_validation():
    compressed = ModelArch(
        hidden_size=1024,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        indexer_num_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    assert compressed.effective_kv_page_size(16) == 64
    assert compressed.effective_kv_page_size(32) == 128

    standard = ModelArch(
        hidden_size=1024,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
    )
    assert standard.effective_kv_page_size(16) == 16

    for bad in (0, -16, True, "16"):
        with pytest.raises(ValueError, match="base_page_size"):
            compressed.effective_kv_page_size(bad)  # type: ignore[arg-type]


def test_indexer_kv_bytes_recurrent_factor_and_host_pin_warning():
    gpu = GPU(
        compute=100_000,
        memory=1000,
        compute_rates={"bf16": 100_000, "fp8": 200_000},
        memory_bytes=32 * GIB,
    )
    hybrid = ModelArch(
        hidden_size=1024,
        num_layers=8,
        full_attn_layers=2,
        linear_attn_layers=6,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        linear_num_k_heads=4,
        linear_num_v_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        intermediate_size=2048,
        vocab_size=32_000,
        indexer_num_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    quant = QuantPolicy(
        weight=BF16,
        activation=BF16,
        kv_cache=BF16,
        recurrent_state=BF16,
        overrides={"attn_indexer": QuantRule(weight=FP8, activation=FP8, compute_key="fp8")},
    )
    summary = derive_layer_params(hybrid, gpu, quant)["summary"]
    expected_kv_bpt = 2 * 2 * 2 * 128 * 2
    # 2 full layers * 1 idx_hkv * 128 head_dim * 1 B (FP8) / 4 compress_ratio = 64 B/tok.
    expected_idx_bpt = 2 * 1 * 128 * 1 // 4
    assert summary["kv_bytes_per_token"] == expected_kv_bpt
    assert summary["indexer_kv_bytes_per_token"] == expected_idx_bpt

    base = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=4096,
        recurrent_state_slots=4,
    )
    doubled = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=4096,
        recurrent_state_slots=4,
        recurrent_state_factor=2,
        host_memory_bytes=16 * GIB,
        offload_weight_bytes=20 * GIB,
    )
    assert base.indexer_kv_bytes == 4096 * expected_idx_bpt
    assert base.total_required_bytes == (
        base.model_weight_bytes
        + base.extra_weight_bytes
        + base.kv_pool_bytes
        + base.indexer_kv_bytes
        + base.recurrent_pool_bytes
        + base.graph_and_runtime_bytes
        + base.activation_scratch_bytes
        + base.draft_memory_bytes
    )
    assert doubled.recurrent_pool_bytes == 2 * base.recurrent_pool_bytes
    assert doubled.total_required_bytes - base.total_required_bytes == base.recurrent_pool_bytes
    assert any("~0.5 GB/s" in w for w in doubled.warnings)
    assert doubled.to_dict()["indexer_kv_bytes"] == 4096 * expected_idx_bpt
    json.dumps(doubled.to_dict(), sort_keys=True, allow_nan=False)

    # Fallback to activation dtype when attn_indexer weight override is omitted.
    summary_act = derive_layer_params(
        hybrid, gpu, QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16)
    )["summary"]
    assert summary_act["indexer_kv_bytes_per_token"] == 2 * 1 * 128 * 2 // 4

    # Non-indexer architecture yields zero indexer_kv_bytes_per_token.
    dense = ModelArch(
        hidden_size=512,
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        vocab_size=1024,
    )
    assert derive_layer_params(dense, gpu)["summary"]["indexer_kv_bytes_per_token"] == 0

    with pytest.raises(ValueError, match="recurrent_state_factor"):
        estimate_memory_budget(summary, gpu, recurrent_state_factor=0)
    with pytest.raises(ValueError, match="specify only one"):
        estimate_memory_budget(
            summary, gpu, recurrent_state_multiplier=2, recurrent_state_factor=2
        )


def _run_gqa_case(
    spec,
    *,
    prompt: int,
    max_new: int = 1,
    include_pv: bool = True,
    kv_budget: int = 0,
    kv_stride: int = 1,
    topk_select_budget: int = 0,
    sparse_gather_mbu_bps: int = 0,
    mbu_bps: int = 10_000,
    mfu_bps: int = 10_000,
    num_q_heads: int = 4,
    num_kv_heads: int = 1,
    head_dim: int = 64,
    layers: int = 2,
    act_bits: int = 16,
    kv_bits: int = 16,
    calib_points=(),
    calib_ref_compute_rate: int = 0,
    calib_ref_memory_rate: int = 0,
):
    w = Workspace(stages=["gqa_attention"])
    dev = w.add("d0", device(spec))
    kv = w.pool("kv", "page", max(64, (prompt + max_new) // 16 + 16))
    src = w.add("src", request_source())
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=max(64, prompt + max_new), max_num_seqs=1),
        scope="d0",
    )
    op_block = gqa_attention_op(
        dev.compute(),
        dev.memory(),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layers=layers,
        kv_bits=kv_bits,
        act_bits=act_bits,
        kv_budget=kv_budget,
        kv_stride=kv_stride,
        include_pv=include_pv,
        topk_select_budget=topk_select_budget,
        sparse_gather_mbu_bps=sparse_gather_mbu_bps,
        mfu_bps=mfu_bps,
        mbu_bps=mbu_bps,
        calib_points=calib_points,
        calib_ref_compute_rate=calib_ref_compute_rate,
        calib_ref_memory_rate=calib_ref_memory_rate,
    )
    op = w.add("attn", op_block, scope="d0")
    fin = w.add("fin", step_finish(), scope="d0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.connect(sched["completed"], src["done"])
    w.send(0, src["arrive"], ["r1", prompt, max_new, "", 16, 0])
    model = w.compile()
    rep_h = replay(model, scheduler=HeapScheduler)
    rep_s = replay(model, scheduler=SimPyScheduler)
    assert rep_h["simulation_end_ns"] == rep_s["simulation_end_ns"]
    return model, op_block, rep_h["simulation_end_ns"]


@pytest.mark.parametrize(
    "dev_spec",
    [
        GPU(compute=1000, memory=1000),
        NPU(cube=1000, vector=1000, memory=1000),
        TPU(mxu=1000, vpu=1000, memory=1000),
    ],
)
def test_gqa_topk_and_sparse_gather_mbu_parity_and_degeneration(dev_spec):
    # Defaults omit new keys from Block.params for bit-identical Model JSON hashes.
    m0, b0, t0 = _run_gqa_case(
        dev_spec, prompt=1024, max_new=4, include_pv=False, kv_stride=4
    )
    assert "topk_select_budget" not in b0.params
    assert "sparse_gather_mbu_bps" not in b0.params

    # topk_select_budget has no effect when include_pv=True.
    _, _, tf_base = _run_gqa_case(dev_spec, prompt=512, max_new=2, include_pv=True)
    _, _, tf_topk = _run_gqa_case(
        dev_spec, prompt=512, max_new=2, include_pv=True, topk_select_budget=2048
    )
    assert tf_base == tf_topk

    # Score-only with topk_select_budget > 0 adds exact overhead and passes Heap == SimPy.
    _, b_tk, t_tk = _run_gqa_case(
        dev_spec, prompt=1024, max_new=4, include_pv=False, kv_stride=4, topk_select_budget=2048
    )
    assert b_tk.params["topk_select_budget"] == 2048
    assert t_tk > t0

    # sparse_gather_mbu_bps slows sparse KV reads when kv_budget > 0, no-op when kv_budget == 0.
    _, _, t_dense_base = _run_gqa_case(dev_spec, prompt=512, max_new=4, kv_budget=0)
    _, _, t_dense_smbu = _run_gqa_case(
        dev_spec, prompt=512, max_new=4, kv_budget=0, sparse_gather_mbu_bps=2500
    )
    assert t_dense_base == t_dense_smbu

    _, _, t_sp_base = _run_gqa_case(dev_spec, prompt=512, max_new=4, kv_budget=64, mbu_bps=10_000)
    _, _, t_sp_slow = _run_gqa_case(
        dev_spec,
        prompt=512,
        max_new=4,
        kv_budget=64,
        mbu_bps=10_000,
        sparse_gather_mbu_bps=2500,
    )
    assert t_sp_slow > t_sp_base
    # Verify exact SHA stays unchanged for zero-default models.
    m0_again, _, _ = _run_gqa_case(
        dev_spec, prompt=1024, max_new=4, include_pv=False, kv_stride=4
    )
    assert m0.sha256 == m0_again.sha256


def test_gqa_topk_superlinear_scaling_and_exact_formula():
    # Use tiny head_dim=1, hq=1, hkv=1, fast memory so Top-K comparisons dominate compute cleanly.
    fast_mem_gpu = GPU(compute=1, memory=10**9)
    p = 2048
    stride = 4
    k = 2048
    layers = 2
    _, _, t_base = _run_gqa_case(
        fast_mem_gpu,
        prompt=p,
        max_new=1,
        include_pv=False,
        kv_stride=stride,
        num_q_heads=1,
        num_kv_heads=1,
        head_dim=1,
        layers=layers,
    )
    _, _, t_topk = _run_gqa_case(
        fast_mem_gpu,
        prompt=p,
        max_new=1,
        include_pv=False,
        kv_stride=stride,
        topk_select_budget=k,
        num_q_heads=1,
        num_kv_heads=1,
        head_dim=1,
        layers=layers,
    )
    pairs = Fraction(p * (p + 1), 2) / stride
    expected_delta = Fraction(layers) * pairs * math.ceil(math.log2(k))
    assert t_topk - t_base == expected_delta

    # Monotonic super-linear growth with context length L.
    deltas = []
    for ctx_len in (512, 1024, 2048):
        _, _, tb = _run_gqa_case(
            fast_mem_gpu,
            prompt=ctx_len,
            max_new=1,
            include_pv=False,
            kv_stride=stride,
            num_q_heads=1,
            num_kv_heads=1,
            head_dim=1,
            layers=layers,
        )
        _, _, tk = _run_gqa_case(
            fast_mem_gpu,
            prompt=ctx_len,
            max_new=1,
            include_pv=False,
            kv_stride=stride,
            topk_select_budget=k,
            num_q_heads=1,
            num_kv_heads=1,
            head_dim=1,
            layers=layers,
        )
        deltas.append(tk - tb)
    assert deltas[0] < deltas[1] < deltas[2]
    assert deltas[2] / deltas[1] > 3  # ~4x for doubling L (quadratic!)


def test_gqa_new_param_validation_rejects_invalid_values():
    gpu = GPU(compute=100, memory=100)
    with pytest.raises(ValueError, match="invalid gqa_attention_op"):
        _run_gqa_case(gpu, prompt=32, include_pv=False, topk_select_budget=-1)
    with pytest.raises(ValueError, match="invalid gqa_attention_op"):
        _run_gqa_case(gpu, prompt=32, kv_budget=16, sparse_gather_mbu_bps=10_001)
    with pytest.raises(ValueError, match="invalid gqa_attention_op"):
        _run_gqa_case(gpu, prompt=32, kv_budget=16, sparse_gather_mbu_bps=True)  # type: ignore[arg-type]


def test_request_source_ingress_ns_per_token_and_simpy_parity():
    def run_src(ingress_ns_per_token: int, arrivals):
        w = Workspace(stages=["compute"])
        dev = w.add("d0", device(GPU(compute=1000, memory=1000)))
        kv = w.pool("kv", "page", 32)
        src_block = request_source(ingress_ns_per_token=ingress_ns_per_token)
        src = w.add("src", src_block)
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=2), scope="d0")
        op = w.add(
            "op",
            gemm_op(dev.compute(), dev.memory(), in_features=16, out_features=16),
            scope="d0",
        )
        fin = w.add("fin", step_finish(), scope="d0")
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        for t, payload in arrivals:
            w.send(t, src["arrive"], payload)
        m = w.compile()
        rep_h = replay(m, scheduler=HeapScheduler)
        rep_s = replay(m, scheduler=SimPyScheduler)
        assert rep_h["simulation_end_ns"] == rep_s["simulation_end_ns"]
        assert rep_h["actor_reports"]["src"] == rep_s["actor_reports"]["src"]
        return m, src_block, rep_h["actor_reports"]["src"]["requests"]

    two = [(0, ["r1", 10, 1, "", 16, 0]), (0, ["r2", 30, 1, "", 16, 0])]
    m0, b0, req0 = run_src(0, two)
    assert b0.params == {}
    assert req0["r1"]["arrival_ns"] == 0
    assert req0["r2"]["arrival_ns"] == 0

    _, b1, req1 = run_src(100, two)
    assert b1.params == {"ingress_ns_per_token": 100}
    # r1 delayed by 10 * 100 = 1000 ns; r2 delayed by 30 * 100 = 3000 ns (runs solo after r1 finishes).
    assert req1["r1"]["ttft_ns"] > 1000
    assert req1["r2"]["ttft_ns"] > 3000
    # Solo exact delta check: TTFT and latency shift by exactly prompt_tokens * ingress_ns_per_token.
    solo = [(0, ["r2", 30, 1, "", 16, 0])]
    _, _, solo0 = run_src(0, solo)
    _, _, solo1 = run_src(100, solo)
    assert solo1["r2"]["ttft_ns"] - solo0["r2"]["ttft_ns"] == 3000
    assert solo1["r2"]["latency_ns"] - solo0["r2"]["latency_ns"] == 3000

    # Default call has empty params and identical SHA.
    assert request_source().params == {}
    m0_again, _, _ = run_src(0, two)
    assert m0.sha256 == m0_again.sha256
    with pytest.raises(ValueError, match="ingress_ns_per_token"):
        run_src(-1, solo)
    with pytest.raises(ValueError, match="ingress_ns_per_token"):
        run_src(True, solo)  # type: ignore[arg-type]


def test_no_magic_hardware_literals_in_wave1_track2_code():
    root = Path(__file__).resolve().parents[2]
    checked_files = [
        root / "infrarig/components/operators/attention.py",
        root / "infrarig/library/blocks/operators.py",
        root / "infrarig/components/workloads/sources.py",
        root / "infrarig/library/blocks/workloads.py",
        root / "infrarig/library/quant.py",
        root / "infrarig/library/arch.py",
    ]
    forbidden_substrings = ("0.04767", "6.81", "3.77", "5090", "sglang", "qwen4", "strata")

    def _docstring_node_ids(tree: ast.AST) -> set[int]:
        ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    ids.add(id(node.body[0].value))
        return ids

    for path in checked_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and id(node) not in doc_ids:
                if isinstance(node.value, (str, int, float)):
                    text = str(node.value).lower()
                    for tok in forbidden_substrings:
                        assert tok not in text, (
                            f"forbidden literal {tok!r} found in {path}:{getattr(node, 'lineno', '?')}"
                        )
