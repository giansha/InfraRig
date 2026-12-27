"""Tests for v0.4.1 cross-K spec_accept_level_factor and hybrid offload migration audit."""

from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest

from infrarig.analysis import (
    ObjectiveSpec,
    UncertainFactor,
    build_no_prior_scenarios,
    resolve_spec_accept_weights,
    spec_accept_distribution,
    spec_accept_level_factor,
    summarize_uncertainty_sensitivity,
)
from infrarig.library import (
    BF16,
    GPU,
    NVFP4,
    ModelArch,
    ModelProfile,
    QuantPolicy,
    VariantSpec,
    Workspace,
    audit_model_migration,
    blocks,
    derive_layer_params,
    run_uncertainty_sensitivity,
)

MIB = 1024**2
GIB = 1024**3


def _strict_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def _vendor_neutral_gpu(*, memory_bytes: int = 32 * GIB) -> GPU:
    return GPU(
        compute=200_000,
        memory=1_600,
        compute_rates={"fp16": 200_000, "bf16": 200_000, "fp8": 400_000, "fp4": 800_000},
        memory_bytes=memory_bytes,
    )


def _hybrid_moe_arch() -> ModelArch:
    return ModelArch(
        hidden_size=4096,
        num_layers=48,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=128_000,
        full_attn_layers=8,
        linear_attn_layers=40,
        linear_num_k_heads=8,
        linear_num_v_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        moe_layers=40,
        dense_ffn_layers=0,
        num_experts=256,
        top_k=16,
        moe_latent_size=1024,
        moe_intermediate_size=2048,
        shared_intermediate_size=4096,
        mlp_matrices=2,
    )


def _small_dense_arch() -> ModelArch:
    return ModelArch(
        hidden_size=1024,
        num_layers=8,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=4096,
        vocab_size=32_000,
    )


def _spec_workspace(draft_tokens: int, weights: list[int], *, scale_ns: int = 1000) -> Workspace:
    w = Workspace(metadata={"draft_tokens": draft_tokens, "weights": list(weights)})
    compute = w.flow("compute", capacity=1000, unit="FLOP/ns")
    memory = w.flow("memory", capacity=10, unit="B/ns")
    kv_pool = w.pool("kv_pool", capacity=256, unit="page")
    cache = w.add("cache", blocks.prefix_cache(kv_pool))
    sched = w.add(
        "sched",
        blocks.spec_serving_batcher(
            kv_pool,
            max_num_batched_tokens=64,
            max_num_seqs=2,
            page_size=16,
            spec_draft_tokens=draft_tokens,
            spec_accept_weights=weights,
        ),
    )
    w.connect(sched["cache_req"], cache["request"])
    w.connect(cache["result"], sched["cache_res"])
    draft_op = w.add(
        "draft_op",
        blocks.elementwise_op(
            memory,
            layers=1,
            bytes_per_token=draft_tokens * scale_ns,
        ),
    )
    draft_fin = w.add("draft_fin", blocks.step_finish(branches=1))
    gemm = w.add(
        "gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=1,
            in_features=128,
            out_features=128,
            matrices=1,
        ),
    )
    fin = w.add("fin", blocks.step_finish(branches=1))
    client = w.add("client", blocks.request_source())

    w.connect(client["send"], sched["arrive"])
    w.connect(sched["completed"], client["done"])
    w.connect(sched["draft_dispatch"], draft_op["work"])
    w.connect(draft_op["next"], draft_fin["work"])
    w.connect(draft_fin["done"], sched["draft_done"])
    w.connect(sched["dispatch"], gemm["work"])
    w.connect(gemm["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])

    w.send(0, client["arrive"], ["r0", 8, 24, "", 64, 0])
    return w


def test_resolve_spec_accept_weights_exact_mapping_across_k():
    for k in (2, 3, 7):
        # Floor level 0.0
        w_floor_g = resolve_spec_accept_weights(k, 0.0, shape="geometric")
        w_floor_d = resolve_spec_accept_weights(k, 0.0, shape="floor")
        expected_floor = [1000] + [0] * k
        assert w_floor_g == expected_floor
        assert w_floor_d == expected_floor

        # Ceiling level 1.0
        w_ceil_g = resolve_spec_accept_weights(k, 1.0, shape="geometric")
        w_ceil_d = resolve_spec_accept_weights(k, 1.0, shape="ceiling")
        expected_ceil = [0] * k + [1000]
        assert w_ceil_g == expected_ceil
        assert w_ceil_d == expected_ceil

        # Midpoint geometric matches spec_accept_distribution exactly
        for lvl in (0.25, 0.5, 0.75):
            tm = 1.0 + lvl * float(k)
            expected = list(
                spec_accept_distribution(
                    k, family="truncated_geometric", target_mean=tm, scale=1000
                ).weights
            )
            got = resolve_spec_accept_weights(k, lvl, shape="geometric")
            assert got == expected
            assert len(got) == k + 1
            assert sum(got) == 1000

        # Matched-mean concentrated vs bimodal at 0.75
        tm_hi = 1.0 + 0.75 * float(k)
        w_conc = resolve_spec_accept_weights(k, 0.75, shape="concentrated")
        w_bimo = resolve_spec_accept_weights(k, 0.75, shape="bimodal")
        expected_conc = list(
            spec_accept_distribution(
                k, family="beta_binomial", target_mean=tm_hi, concentration=16.0, scale=1000
            ).weights
        )
        expected_bimo = list(
            spec_accept_distribution(
                k, family="beta_binomial", target_mean=tm_hi, concentration=0.35, scale=1000
            ).weights
        )
        assert w_conc == expected_conc
        assert w_bimo == expected_bimo
        if k >= 3:
            # Bimodal puts strictly more mass on extremes (floor + ceiling) than concentrated
            assert (w_bimo[0] + w_bimo[-1]) > (w_conc[0] + w_conc[-1])

        # Uniform & degenerate
        w_uni = resolve_spec_accept_weights(k, 0.5, shape="uniform")
        assert len(w_uni) == k + 1 and sum(w_uni) == 1000
        w_deg = resolve_spec_accept_weights(k, 0.5, shape="degenerate")
        assert w_deg.count(1000) == 1 and sum(w_deg) == 1000

        # Custom scale
        w_scaled = resolve_spec_accept_weights(k, 0.5, shape="geometric", scale=500)
        assert sum(w_scaled) == 500


def test_resolve_spec_accept_weights_validation():
    with pytest.raises(ValueError, match="draft_tokens"):
        resolve_spec_accept_weights(0, 0.5)
    with pytest.raises(ValueError, match="level"):
        resolve_spec_accept_weights(3, -0.01)
    with pytest.raises(ValueError, match="level"):
        resolve_spec_accept_weights(3, 1.01)
    with pytest.raises(ValueError, match="floor"):
        resolve_spec_accept_weights(3, 0.5, shape="floor")
    with pytest.raises(ValueError, match="ceiling"):
        resolve_spec_accept_weights(3, 0.5, shape="ceiling")
    with pytest.raises(ValueError, match="shape"):
        resolve_spec_accept_weights(3, 0.5, shape="unknown_family")


def test_spec_accept_level_factor_contract_and_bimodal_pairs():
    factor = spec_accept_level_factor(include_bimodal=True)
    assert isinstance(factor, UncertainFactor)
    assert factor.name == "spec_accept_level"
    assert factor.kind == "spec_accept"
    assert factor.bounds == (0.0, 1.0)
    assert factor.unit == "norm"
    _strict_json(factor.to_dict())

    assert len(factor.scenarios) == 7  # 5 levels + concentrated + bimodal at 0.75
    for sc in factor.scenarios:
        assert set(sc["payload"].keys()) == {"spec_accept_level", "spec_accept_shape"}
        assert "spec_accept_weights" not in sc["payload"]
        assert isinstance(sc["payload"]["spec_accept_level"], float)
        assert 0.0 <= sc["payload"]["spec_accept_level"] <= 1.0

    shapes = [sc["shape"] for sc in factor.scenarios]
    assert shapes.count("floor") == 1
    assert shapes.count("ceiling") == 1
    assert shapes.count("geometric") == 3
    assert shapes.count("concentrated") == 1
    assert shapes.count("bimodal") == 1

    # Endpoint-only levels pick midpoint 0.5 for bimodal pair
    ep_factor = spec_accept_level_factor("ep", levels=(0.0, 1.0), include_bimodal=True)
    bimo_sc = [sc for sc in ep_factor.scenarios if sc["shape"] in ("concentrated", "bimodal")]
    assert len(bimo_sc) == 2
    assert all(math.isclose(sc["value"], 0.5) for sc in bimo_sc)

    # Validation
    with pytest.raises(ValueError, match="non-empty"):
        spec_accept_level_factor(levels=())
    with pytest.raises(ValueError, match="duplicate"):
        spec_accept_level_factor(levels=(0.5, 0.5))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        spec_accept_level_factor(levels=(-0.1, 0.5))


def test_cross_k_spec_accept_level_sweep_end_to_end():
    factor = spec_accept_level_factor(
        name="spec_accept_level",
        levels=(0.0, 0.25, 0.5, 0.75, 1.0),
        include_bimodal=True,
    )
    scenarios, meta = build_no_prior_scenarios([factor])
    assert len(scenarios) == 7

    def _make_variant(k: int) -> VariantSpec:
        return VariantSpec(
            variant_id=f"spec_k{k}",
            label=f"Draft K={k}",
            build_model=lambda s, kk=k: _spec_workspace(
                kk,
                resolve_spec_accept_weights(
                    kk,
                    s["spec_accept_level"],
                    shape=s["spec_accept_shape"],
                ),
                scale_ns=200,
            ),
            params={"draft_tokens": k},
        )

    variants = [_make_variant(2), _make_variant(3), _make_variant(7)]

    def extract_metrics(artifacts: dict, params: dict, scenario: dict):
        end_ns = Fraction(int(artifacts["report"]["simulation_end_ns"]))
        return {"makespan_ns": end_ns}, {"makespan_ns": end_ns}

    out = run_uncertainty_sensitivity(
        variants,
        extract_metrics,
        factors=[factor],
        baseline_id="spec_k2",
        objectives=[ObjectiveSpec("makespan_ns", "lower", "ns", "total makespan")],
        budget_k=2,
    )
    _strict_json(out)

    sens = out["sensitivity_report"]
    assert set(sens["variant_ids"]) == {"spec_k2", "spec_k3", "spec_k7"}
    assert "spec_accept_level" in sens["factor_sweeps"]
    sweep = sens["factor_sweeps"]["spec_accept_level"]
    assert sweep["bounds"] == [0.0, 1.0]
    assert sweep["n_points"] == 7

    # Matched-level shape pairs detected at 0.75 (geometric vs concentrated vs bimodal)
    shape_pairs = sens["shape_sensitivity"]
    assert len(shape_pairs) >= 1
    assert all(math.isclose(p["value"], 0.75) for p in shape_pairs)
    assert all(p["factor"] == "spec_accept_level" for p in shape_pairs)

    # Also verify standalone summarize_uncertainty_sensitivity accepts the same meta shape
    assert set(meta.keys()) == set(scenarios.keys())
    assert sens["regime_hypotheses"]


def test_audit_model_migration_hybrid_offload_and_h2d_floor():
    gpu = _vendor_neutral_gpu(memory_bytes=22 * GIB)
    usable_vram = 20 * GIB
    src = ModelProfile(
        name="dense_src",
        arch=_small_dense_arch(),
        device=gpu,
        quant=QuantPolicy(weight=NVFP4, activation=BF16),
        usable_capacity_bytes=usable_vram,
    )
    hybrid_arch = _hybrid_moe_arch()
    hybrid_quant = QuantPolicy(weight=NVFP4, activation=BF16)
    total_w = derive_layer_params(hybrid_arch, gpu, hybrid_quant)["summary"]["total_weight_bytes"]
    # Choose offload size so un-offloaded model overflows 20 GiB VRAM, while hybrid resident fits.
    assert total_w > usable_vram
    offload = max(0, total_w - 6 * GIB)
    assert offload > 0

    # 1. resident_cache_bytes > 0 fitting usable VRAM + overflowing host pin:
    #    - Suppresses false GPU memory_overflow:target
    #    - Emits host_pin_overflow:target with recommended_h2d_floor_gbps == 0.5
    #    - Reports explicit hybrid_gpu_resident_bytes == max(0, total_w - offload) + resident_cache_bytes
    cache_fit = 8 * GIB
    target_fit = ModelProfile(
        name="hybrid_fit_host_overflow",
        arch=hybrid_arch,
        device=gpu,
        quant=hybrid_quant,
        usable_capacity_bytes=usable_vram,
        host_memory_bytes=16 * GIB,
        host_pin_fraction_bps=8000,
        offload_weight_bytes=offload,
        resident_cache_bytes=cache_fit,
        kv_total_tokens=2048,
    )
    audit_fit = audit_model_migration(src, target_fit)
    _strict_json(audit_fit)
    expected_res_fit = max(0, total_w - offload) + cache_fit
    tgt_mem_fit = audit_fit["memory_comparison"]["target"]
    assert tgt_mem_fit["hybrid_gpu_resident_bytes"] == expected_res_fit
    assert tgt_mem_fit["resident_cache_bytes"] == cache_fit
    assert tgt_mem_fit["hybrid_gpu_fits"] is True
    assert tgt_mem_fit["hybrid_gpu_overflow_bytes"] == 0
    assert tgt_mem_fit["memory_overflow_suppressed_by_hybrid_offload"] is True

    risks_fit = {r["risk_id"]: r for r in audit_fit["negative_transfer_risks"]}
    assert "memory_overflow:target" not in risks_fit
    assert "host_pin_overflow:target" in risks_fit
    hp_risk = risks_fit["host_pin_overflow:target"]
    assert hp_risk["details"]["recommended_h2d_floor_gbps"] == 0.5
    assert hp_risk["details"]["hybrid_gpu_resident_bytes"] == expected_res_fit
    assert "0.5 GB/s" in hp_risk["message"]
    assert "unpinned" in hp_risk["message"].lower()

    # 2. resident_cache_bytes > 0 exceeding usable VRAM:
    #    - Emits memory_overflow:target with explicit hybrid_gpu_resident_bytes & overflow
    cache_too_big = 16 * GIB
    target_ov = ModelProfile(
        name="hybrid_gpu_overflow",
        arch=hybrid_arch,
        device=gpu,
        quant=hybrid_quant,
        usable_capacity_bytes=usable_vram,
        host_memory_bytes=128 * GIB,
        host_pin_fraction_bps=9000,
        offload_weight_bytes=offload,
        resident_cache_bytes=cache_too_big,
    )
    audit_ov = audit_model_migration(src, target_ov)
    _strict_json(audit_ov)
    expected_res_ov = max(0, total_w - offload) + cache_too_big
    tgt_mem_ov = audit_ov["memory_comparison"]["target"]
    assert tgt_mem_ov["hybrid_gpu_resident_bytes"] == expected_res_ov
    assert tgt_mem_ov["hybrid_gpu_fits"] is False
    assert tgt_mem_ov["hybrid_gpu_overflow_bytes"] == expected_res_ov - usable_vram

    risks_ov = {r["risk_id"]: r for r in audit_ov["negative_transfer_risks"]}
    assert "memory_overflow:target" in risks_ov
    assert risks_ov["memory_overflow:target"]["details"]["hybrid_gpu_resident_bytes"] == expected_res_ov
    assert risks_ov["memory_overflow:target"]["details"]["overflow_bytes"] == expected_res_ov - usable_vram
    assert "host_pin_overflow:target" not in risks_ov

    # 3. Backward compatibility: resident_cache_bytes == 0 with offload_weight_bytes > 0
    #    still computes hybrid_gpu_resident_bytes and preserves memory_overflow:target.
    target_compat = ModelProfile(
        name="hybrid_compat_zero_cache",
        arch=hybrid_arch,
        device=gpu,
        quant=hybrid_quant,
        usable_capacity_bytes=usable_vram,
        host_memory_bytes=16 * GIB,
        host_pin_fraction_bps=8000,
        offload_weight_bytes=offload,
    )
    assert target_compat.resident_cache_bytes == 0
    audit_compat = audit_model_migration(src, target_compat)
    expected_res_compat = max(0, total_w - offload)
    assert audit_compat["memory_comparison"]["target"]["hybrid_gpu_resident_bytes"] == expected_res_compat
    risks_compat = {r["risk_id"]: r for r in audit_compat["negative_transfer_risks"]}
    assert "memory_overflow:target" in risks_compat
    assert "host_pin_overflow:target" in risks_compat
    assert risks_compat["host_pin_overflow:target"]["details"]["recommended_h2d_floor_gbps"] == 0.5


def test_model_profile_resident_cache_bytes_validation():
    gpu = _vendor_neutral_gpu()
    arch = _small_dense_arch()
    with pytest.raises(ValueError, match="resident_cache_bytes"):
        ModelProfile(name="bad_neg", arch=arch, device=gpu, resident_cache_bytes=-1)
    with pytest.raises(ValueError, match="resident_cache_bytes"):
        ModelProfile(name="bad_bool", arch=arch, device=gpu, resident_cache_bytes=True)
