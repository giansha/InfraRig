"""Unit tests for first-principles draft/auxiliary model memory estimation."""

import json
from fractions import Fraction

import pytest

from infrarig.library import (
    BF16,
    GPU,
    DraftMemorySpec,
    MemoryBudget,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    derive_layer_params,
    estimate_draft_memory_bytes,
    estimate_memory_budget,
)


def _gpu_32g() -> GPU:
    return GPU(compute=200_000, memory=1_792, memory_bytes=32 * 1024**3)


def _target_arch() -> ModelArch:
    return ModelArch(
        hidden_size=4096,
        num_layers=16,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=12288,
        vocab_size=151_936,
    )


def _dflash2_arch() -> ModelArch:
    return ModelArch(
        hidden_size=2048,
        num_layers=5,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=6144,
        vocab_size=151_936,
    )


def test_dflash2_geometry_exact_breakdown_and_budget_delta():
    gpu = _gpu_32g()
    bf16 = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16, recurrent_state=BF16)
    draft_arch = _dflash2_arch()
    kv_tokens = 2048 * 8
    workspace_bytes = 1_305 * 1024**2

    spec = DraftMemorySpec(
        arch=draft_arch,
        quant=bf16,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=kv_tokens,
        workspace_and_graph_bytes=workspace_bytes,
    )
    breakdown = estimate_draft_memory_bytes(spec, gpu)

    # Exact first-principles BF16 geometry for 5 layers, H=2048, I=6144, 16Q/2KV, d=128, V=151936:
    expected_full_proj = 5 * 2048 * ((16 + 2 + 2 + 16) * 128) * 2
    expected_dense_ffn = 5 * 3 * 2048 * 6144 * 2
    expected_lm_head = 2048 * 151_936 * 2
    expected_weights = expected_full_proj + expected_dense_ffn + expected_lm_head
    expected_kv_per_token = 5 * 2 * 2 * 128 * 2
    expected_kv_pool = kv_tokens * expected_kv_per_token
    expected_total = expected_weights + expected_kv_pool + workspace_bytes

    assert breakdown["weight_bytes"] == expected_weights
    assert breakdown["kv_pool_bytes"] == expected_kv_pool
    assert breakdown["recurrent_pool_bytes"] == 0
    assert breakdown["workspace_and_graph_bytes"] == workspace_bytes
    assert breakdown["total_bytes"] == expected_total
    assert breakdown["warnings"] == []

    # Compose into estimate_memory_budget and verify exact delta.
    target_summary = derive_layer_params(_target_arch(), gpu, bf16)["summary"]
    base = estimate_memory_budget(
        target_summary,
        gpu,
        kv_total_tokens=16_384,
        graph_and_runtime_bytes=512 * 1024**2,
    )
    with_draft = estimate_memory_budget(
        target_summary,
        gpu,
        kv_total_tokens=16_384,
        graph_and_runtime_bytes=512 * 1024**2,
        draft_memory=spec,
    )

    assert isinstance(with_draft, MemoryBudget)
    assert with_draft.draft_memory_bytes == expected_total
    assert with_draft.total_required_bytes - base.total_required_bytes == expected_total
    assert base.headroom_bytes is not None and with_draft.headroom_bytes is not None
    assert base.headroom_bytes - with_draft.headroom_bytes == expected_total
    assert with_draft.draft_breakdown is not None
    assert with_draft.draft_breakdown["total_bytes"] == expected_total

    # JSON round-trip preserves draft fields cleanly.
    serialized = json.loads(json.dumps(with_draft.to_dict()))
    assert serialized["draft_memory_bytes"] == expected_total
    assert serialized["draft_breakdown"]["kv_pool_bytes"] == expected_kv_pool
    assert serialized["draft_breakdown"]["warnings"] == []


def test_weight_bytes_override_uses_override_with_arch_kv():
    gpu = _gpu_32g()
    bf16 = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16, recurrent_state=BF16)
    override_w = 753 * 1024**2 + 727_040  # ~753.71 MiB measured DFlash2 weight-only bound
    kv_tokens = 2048 * 8
    workspace_bytes = 1_305 * 1024**2

    spec = DraftMemorySpec(
        arch=_dflash2_arch(),
        quant=bf16,
        weight_bytes=override_w,
        kv_total_tokens=kv_tokens,
        workspace_and_graph_bytes=workspace_bytes,
    )
    breakdown = estimate_draft_memory_bytes(spec, gpu)
    expected_kv_pool = kv_tokens * (5 * 2 * 2 * 128 * 2)

    assert breakdown["weight_bytes"] == override_w
    assert breakdown["kv_pool_bytes"] == expected_kv_pool
    assert breakdown["total_bytes"] == override_w + expected_kv_pool + workspace_bytes
    assert breakdown["warnings"] == []


def test_draft_recurrent_pool_and_multiplier():
    gpu = _gpu_32g()
    hybrid_draft = ModelArch(
        hidden_size=1024,
        num_layers=4,
        full_attn_layers=1,
        linear_attn_layers=3,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        linear_num_k_heads=4,
        linear_num_v_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        intermediate_size=2048,
        vocab_size=32_000,
    )
    quant = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16, recurrent_state=BF16)
    spec = DraftMemorySpec(
        arch=hybrid_draft,
        quant=quant,
        kv_total_tokens=1024,
        recurrent_state_slots=5,
        recurrent_state_multiplier=Fraction(3, 2),
        workspace_and_graph_bytes=64 * 1024**2,
    )
    breakdown = estimate_draft_memory_bytes(spec, gpu)
    expected_lin_bps = 3 * 8 * 64 * 64 * 2
    expected_rec_pool = (5 * expected_lin_bps * 3 + 1) // 2
    assert breakdown["recurrent_pool_bytes"] == expected_rec_pool
    assert breakdown["warnings"] == []


def test_weight_only_warning_fires_and_propagates():
    gpu = _gpu_32g()
    expected_msg = (
        "draft model accounts for weights only; omitting draft KV ring and CUDA/runtime "
        "workspace can severely underestimate VRAM footprint"
    )

    spec_weight_only = DraftMemorySpec(weight_bytes=753 * 1024**2)
    breakdown = estimate_draft_memory_bytes(spec_weight_only, gpu)
    assert breakdown["weight_bytes"] == 753 * 1024**2
    assert breakdown["kv_pool_bytes"] == 0
    assert breakdown["workspace_and_graph_bytes"] == 0
    assert breakdown["total_bytes"] == 753 * 1024**2
    assert expected_msg in breakdown["warnings"]

    # Arch-based spec with zero KV tokens and zero workspace also emits the warning.
    spec_arch_weight_only = DraftMemorySpec(arch=_dflash2_arch())
    breakdown_arch = estimate_draft_memory_bytes(spec_arch_weight_only, gpu)
    assert breakdown_arch["weight_bytes"] > 0
    assert expected_msg in breakdown_arch["warnings"]

    # Warning propagates into MemoryBudget.warnings and to_dict() even on unbounded device.
    gpu_unbounded = GPU(compute=200_000, memory=1_792)
    target_summary = derive_layer_params(_target_arch(), gpu_unbounded)["summary"]
    budget = estimate_memory_budget(target_summary, gpu_unbounded, draft_memory=spec_weight_only)
    assert expected_msg in budget.warnings
    assert expected_msg in budget.to_dict()["warnings"]
    assert budget.draft_memory_bytes == 753 * 1024**2


def test_arch_none_with_nonzero_kv_warns_and_defaults_pool_to_zero():
    gpu = _gpu_32g()
    spec = DraftMemorySpec(
        weight_bytes=512 * 1024**2,
        kv_total_tokens=4096,
        workspace_and_graph_bytes=128 * 1024**2,
    )
    breakdown = estimate_draft_memory_bytes(spec, gpu)
    assert breakdown["kv_pool_bytes"] == 0
    assert breakdown["total_bytes"] == (512 + 128) * 1024**2
    assert any("require arch geometry" in w for w in breakdown["warnings"])


def test_estimate_memory_budget_backward_compatibility():
    gpu = _gpu_32g()
    summary = derive_layer_params(_target_arch(), gpu)["summary"]
    budget = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=8192,
        graph_and_runtime_bytes=256 * 1024**2,
        activation_scratch_bytes=128 * 1024**2,
    )
    assert budget.draft_memory_bytes == 0
    assert budget.draft_breakdown is None
    assert budget.total_required_bytes == (
        budget.model_weight_bytes
        + budget.extra_weight_bytes
        + budget.kv_pool_bytes
        + budget.recurrent_pool_bytes
        + budget.graph_and_runtime_bytes
        + budget.activation_scratch_bytes
    )
    as_dict = budget.to_dict()
    assert as_dict["draft_memory_bytes"] == 0
    assert as_dict["draft_breakdown"] is None
    assert budget.warnings == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"weight_bytes": -1},
        {"weight_bytes": True},
        {"weight_bytes": 1.5},
        {"weight_bytes": 100, "kv_total_tokens": -1},
        {"weight_bytes": 100, "recurrent_state_slots": -2},
        {"weight_bytes": 100, "recurrent_state_multiplier": 0},
        {"weight_bytes": 100, "recurrent_state_multiplier": "1/2"},
        {"weight_bytes": 100, "recurrent_state_multiplier": True},
        {"weight_bytes": 100, "workspace_and_graph_bytes": -16},
    ],
)
def test_draft_memory_spec_validation_errors(kwargs):
    with pytest.raises(ValueError):
        DraftMemorySpec(**kwargs)
