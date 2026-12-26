"""TDD tests for v0.4 host-RAM pinning audit, exact usable_capacity_bytes, and ModelArch extensions."""

from __future__ import annotations

import json
import pytest

from infrarig.library import (
    GPU,
    BF16,
    NVFP4,
    ModelArch,
    ModelProfile,
    QuantPolicy,
    audit_model_migration,
    derive_layer_params,
    estimate_memory_budget,
)

MIB = 1024**2
GIB = 1024**3


def _rtx_5090d_gpu() -> GPU:
    return GPU(
        compute=209_500,
        memory=1792,
        compute_rates={"fp16": 209_500, "bf16": 209_500, "fp8": 419_000, "fp4": 838_000},
        memory_bytes=32_579 * MIB,
    )


def _simple_dense_arch() -> ModelArch:
    return ModelArch(
        hidden_size=4096,
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=14336,
        vocab_size=128256,
    )


def test_estimate_memory_budget_exact_usable_capacity_bytes():
    gpu = _rtx_5090d_gpu()
    summary = derive_layer_params(_simple_dense_arch(), gpu, QuantPolicy(weight=NVFP4, activation=BF16))["summary"]
    exact_usable = 30_991 * MIB
    budget = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=4096,
        usable_capacity_bytes=exact_usable,
    )
    assert budget.usable_capacity_bytes == exact_usable
    assert budget.headroom_bytes == exact_usable - budget.total_required_bytes
    assert budget.to_dict()["usable_capacity_bytes"] == exact_usable
    json.dumps(budget.to_dict(), sort_keys=True, allow_nan=False)


def test_estimate_memory_budget_usable_capacity_bytes_rejects_negative():
    gpu = _rtx_5090d_gpu()
    summary = {"total_weight_bytes": 1000, "kv_bytes_per_token": 0, "linear_state_bytes_per_seq": 0}
    with pytest.raises(ValueError, match="usable_capacity_bytes"):
        estimate_memory_budget(summary, gpu, usable_capacity_bytes=-1)


def test_estimate_memory_budget_host_pin_safe_and_overflow():
    gpu = _rtx_5090d_gpu()
    summary = {"total_weight_bytes": 7 * GIB, "kv_bytes_per_token": 8192, "linear_state_bytes_per_seq": 0}

    # Safe host pinning (40 GiB <= 64 GiB * 85% = 54.4 GiB)
    safe = estimate_memory_budget(
        summary,
        gpu,
        host_memory_bytes=64 * GIB,
        host_pin_fraction_bps=8500,
        offload_weight_bytes=40 * GIB,
    )
    assert safe.host_memory_bytes == 64 * GIB
    assert safe.usable_host_pin_bytes == (64 * GIB * 8500) // 10_000
    assert safe.offload_weight_bytes == 40 * GIB
    assert safe.host_pin_overflow_bytes == 0
    assert safe.host_pin_exceeds is False
    assert not any("page-locked" in w.lower() or "host" in w.lower() for w in safe.warnings)

    # Overflow host pinning (59.1 GiB > 57 GiB usable host RAM)
    offload = int(59.1 * GIB)
    usable_host = 57 * GIB
    overflow = estimate_memory_budget(
        summary,
        gpu,
        host_memory_bytes=usable_host,
        host_pin_fraction_bps=10_000,
        offload_weight_bytes=offload,
    )
    assert overflow.usable_host_pin_bytes == usable_host
    assert overflow.host_pin_exceeds is True
    assert overflow.host_pin_overflow_bytes == offload - usable_host
    assert any("page-locked" in w.lower() or "unpinned" in w.lower() for w in overflow.warnings)
    d = overflow.to_dict()
    assert d["host_pin_exceeds"] is True
    assert d["host_pin_overflow_bytes"] == offload - usable_host
    json.dumps(d, sort_keys=True, allow_nan=False)


def test_audit_model_migration_emits_host_pin_overflow_risk():
    gpu = _rtx_5090d_gpu()
    arch = _simple_dense_arch()
    source = ModelProfile(
        name="model_a",
        arch=arch,
        device=gpu,
        quant=QuantPolicy(weight=NVFP4, activation=BF16),
        usable_capacity_bytes=30_991 * MIB,
    )
    target_overflow = ModelProfile(
        name="model_b_offload",
        arch=arch,
        device=gpu,
        quant=QuantPolicy(weight=NVFP4, activation=BF16),
        usable_capacity_bytes=30_991 * MIB,
        host_memory_bytes=64 * GIB,
        host_pin_fraction_bps=8900,
        offload_weight_bytes=int(59.1 * GIB),
    )
    audit = audit_model_migration(source, target_overflow)
    risks = {r["risk_id"]: r for r in audit["negative_transfer_risks"]}
    assert "host_pin_overflow:target" in risks
    risk = risks["host_pin_overflow:target"]
    assert risk["code"] == "host_pin_overflow"
    assert risk["severity"] == "high"
    assert risk["details"]["host_pin_overflow_bytes"] > 0
    assert "1 GB/s" in risk["message"] or "unpinned" in risk["message"].lower()

    # Safe host pin emits no host_pin_overflow risk
    target_safe = ModelProfile(
        name="model_b_safe",
        arch=arch,
        device=gpu,
        quant=QuantPolicy(weight=NVFP4, activation=BF16),
        usable_capacity_bytes=30_991 * MIB,
        host_memory_bytes=128 * GIB,
        host_pin_fraction_bps=8500,
        offload_weight_bytes=int(59.1 * GIB),
    )
    audit_safe = audit_model_migration(source, target_safe)
    assert "host_pin_overflow:target" not in {
        r["risk_id"] for r in audit_safe["negative_transfer_risks"]
    }


def test_model_arch_interleaved_nemotron_latent_moe_derives_exact_weights():
    gpu = _rtx_5090d_gpu()
    arch = ModelArch(
        hidden_size=4096,
        num_layers=88,
        num_q_heads=32,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=131_072,
        full_attn_layers=8,
        linear_attn_layers=40,
        linear_num_k_heads=8,
        linear_num_v_heads=128,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        moe_layers=40,
        dense_ffn_layers=0,
        num_experts=512,
        top_k=22,
        moe_latent_size=1024,
        moe_intermediate_size=2688,
        shared_intermediate_size=5376,
        mlp_matrices=2,
    )
    quant = QuantPolicy(weight=NVFP4, activation=BF16, kv_cache=BF16)
    derived = derive_layer_params(arch, gpu, quant)

    assert derived["full_proj"]["layers"] == 8
    assert derived["linear_proj"]["layers"] == 40
    assert derived["moe_ffn"]["layers"] == 40
    assert derived["moe_ffn"]["hidden_size"] == 1024
    assert derived["moe_ffn"]["shared_intermediate_size"] == 0
    assert derived["moe_latent_proj"]["in_features"] == 4096
    assert derived["moe_latent_proj"]["out_features"] == 2048
    assert derived["moe_latent_proj"]["layers"] == 40
    assert derived["shared_ffn"]["in_features"] == 4096
    assert derived["shared_ffn"]["out_features"] == 5376
    assert derived["shared_ffn"]["layers"] == 40
    assert "dense_ffn" not in derived

    # Routed experts = 40 * 2 * 1024 * 2688 * 512 * (9/16) = 59.0625 GiB
    # Total weights should be ~61-68 GiB (NOT 287.7 GiB!)
    total_gib = derived["summary"]["total_weight_bytes"] / GIB
    assert 60.0 < total_gib < 68.0


def test_model_arch_paired_deepseek_dense_plus_moe_layers():
    gpu = _rtx_5090d_gpu()
    arch = ModelArch(
        hidden_size=7168,
        num_layers=61,
        num_q_heads=128,
        num_kv_heads=128,
        head_dim=128,
        vocab_size=129_280,
        intermediate_size=18432,
        full_attn_layers=61,
        linear_attn_layers=0,
        dense_ffn_layers=3,
        moe_layers=58,
        num_experts=256,
        top_k=8,
        moe_intermediate_size=2048,
        shared_intermediate_size=2048,
        mlp_matrices=3,
    )
    derived = derive_layer_params(arch, gpu, QuantPolicy(weight=NVFP4, activation=BF16))
    assert derived["dense_ffn"]["layers"] == 3
    assert derived["dense_ffn"]["out_features"] == 18432
    assert derived["moe_ffn"]["layers"] == 58
    assert derived["moe_ffn"]["num_experts"] == 256


def test_model_arch_from_hf_config_parses_hybrid_pattern_and_first_k_dense():
    # Nemotron-H hybrid_override_pattern + moe_latent_size
    nemo_cfg = {
        "hidden_size": 4096,
        "num_hidden_layers": 10,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "hybrid_override_pattern": "MEME*MEME*",
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 64,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 64,
        "n_routed_experts": 64,
        "num_experts_per_tok": 6,
        "moe_latent_size": 1024,
        "moe_intermediate_size": 2688,
        "shared_expert_intermediate_size": 5376,
    }
    nemo = ModelArch.from_hf_config(nemo_cfg)
    assert nemo.full_attn_layers == 2
    assert nemo.linear_attn_layers == 4
    assert nemo.moe_layers == 4
    assert nemo.dense_ffn_layers == 0
    assert nemo.moe_latent_size == 1024

    # DeepSeek-V3 first_k_dense_replace
    ds_cfg = {
        "hidden_size": 2048,
        "num_hidden_layers": 12,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 8192,
        "first_k_dense_replace": 3,
        "n_routed_experts": 32,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1024,
    }
    ds = ModelArch.from_hf_config(ds_cfg)
    assert ds.full_attn_layers == 12
    assert ds.dense_ffn_layers == 3
    assert ds.moe_layers == 9


def test_model_arch_invalid_decoupled_counts_rejected():
    with pytest.raises(ValueError, match="moe_latent_size"):
        ModelArch(
            hidden_size=1024,
            num_layers=4,
            num_q_heads=8,
            num_kv_heads=8,
            head_dim=128,
            intermediate_size=2048,
            moe_latent_size=-1,
        )
    with pytest.raises(ValueError, match="moe_layers"):
        ModelArch(
            hidden_size=1024,
            num_layers=4,
            num_q_heads=8,
            num_kv_heads=8,
            head_dim=128,
            intermediate_size=2048,
            moe_layers=2,
            num_experts=0,
        )
