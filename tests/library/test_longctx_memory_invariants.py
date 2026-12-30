"""TDD tests for long-context memory and concurrency invariants in infrarig.library.arch."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from infrarig.library import (
    BF16,
    GPU,
    GraphCaptureMemorySpec,
    MemoryBudget,
    MemorySpillRegime,
    ModelArch,
    QuantPolicy,
    RecurrentStateMemorySpec,
    RuntimeMemorySpec,
    derive_layer_params,
    estimate_memory_budget,
    estimate_recurrent_state_bytes,
    estimate_runtime_memory_bytes,
    evaluate_memory_spill_regime,
)

GIB = 1024**3
MIB = 1024**2


def _hybrid_arch() -> ModelArch:
    return ModelArch(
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
    )


def _gpu_32g() -> GPU:
    return GPU(compute=200_000, memory=1_792, memory_bytes=32 * GIB)


def test_recurrent_state_spec_caps_concurrency_and_computes_intermediate_bytes():
    gpu = _gpu_32g()
    quant = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16, recurrent_state=BF16)
    summary = derive_layer_params(_hybrid_arch(), gpu, quant)["summary"]
    lin_bps = summary["linear_state_bytes_per_seq"]
    assert lin_bps == 6 * 8 * 64 * 64 * 2

    # Capped case: 11 slots // 5 slots_per_request = 2 < requested 4.
    spec_capped = RecurrentStateMemorySpec(
        total_slots=11,
        slots_per_request=5,
        max_running_requests=4,
        spec_draft_tokens=7,
    )
    info = estimate_recurrent_state_bytes(spec_capped, summary)
    assert info["slot_limited_concurrency"] == 2
    assert info["effective_max_running_requests"] == 2
    assert info["capped_by_recurrent_state"] is True
    assert info["resolved_spec_slots"] == 3  # effective_max_running_requests + 1
    assert info["base_pool_bytes"] == 11 * lin_bps
    assert info["intermediate_pool_bytes"] == 3 * 7 * lin_bps
    assert info["total_recurrent_bytes"] == (11 + 21) * lin_bps
    expected_warn = (
        "effective concurrency capped to 2 by recurrent state pool "
        "(11 slots / 5 per request < requested max_running_requests=4)"
    )
    assert expected_warn in info["warnings"]

    budget = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=4096,
        recurrent_state_spec=spec_capped,
    )
    assert isinstance(budget, MemoryBudget)
    assert budget.recurrent_pool_bytes == (11 + 21) * lin_bps
    assert budget.intermediate_recurrent_bytes == 21 * lin_bps
    assert budget.effective_max_running_requests == 2
    assert budget.capped_by_recurrent_state is True
    assert expected_warn in budget.warnings
    assert budget.total_required_bytes == (
        budget.model_weight_bytes
        + budget.extra_weight_bytes
        + budget.kv_pool_bytes
        + budget.indexer_kv_bytes
        + budget.recurrent_pool_bytes
        + budget.graph_and_runtime_bytes
        + budget.activation_scratch_bytes
        + budget.draft_memory_bytes
        + budget.runtime_overhead_bytes
    )

    as_dict = json.loads(json.dumps(budget.to_dict(), allow_nan=False))
    assert as_dict["intermediate_recurrent_bytes"] == 21 * lin_bps
    assert as_dict["effective_max_running_requests"] == 2
    assert as_dict["capped_by_recurrent_state"] is True
    assert expected_warn in as_dict["warnings"]


def test_recurrent_state_spec_uncapped_overrides_and_replay_mode():
    gpu = _gpu_32g()
    summary = derive_layer_params(_hybrid_arch(), gpu)["summary"]
    lin_bps = summary["linear_state_bytes_per_seq"]

    # Uncapped: 21 // 5 = 4 == requested 4.
    spec_uncapped = RecurrentStateMemorySpec(
        total_slots=21,
        slots_per_request=5,
        max_running_requests=4,
        spec_draft_tokens=7,
    )
    uncapped = estimate_recurrent_state_bytes(spec_uncapped, summary)
    assert uncapped["effective_max_running_requests"] == 4
    assert uncapped["capped_by_recurrent_state"] is False
    assert uncapped["resolved_spec_slots"] == 5
    assert uncapped["intermediate_pool_bytes"] == 5 * 7 * lin_bps
    assert uncapped["warnings"] == []

    # Explicit spec_state_slots override with exact rational intermediate_state_factor & extra multiplier.
    spec_override = RecurrentStateMemorySpec(
        total_slots=10,
        slots_per_request=2,
        spec_draft_tokens=4,
        spec_state_slots=3,
        intermediate_state_factor=Fraction(3, 2),
        extra_pool_multiplier="5/4",
    )
    ov = estimate_recurrent_state_bytes(spec_override, summary)
    assert ov["max_running_requests"] is None
    assert ov["effective_max_running_requests"] == 5
    assert ov["capped_by_recurrent_state"] is False
    assert ov["resolved_spec_slots"] == 3
    expected_base = (10 * lin_bps * 5 + 3) // 4
    expected_inter = (3 * 4 * lin_bps * 3 + 1) // 2
    assert ov["base_pool_bytes"] == expected_base
    assert ov["intermediate_pool_bytes"] == expected_inter
    assert ov["total_recurrent_bytes"] == expected_base + expected_inter

    # Replay-based commit (store_intermediate_states=False) yields 0 intermediate bytes.
    spec_replay = RecurrentStateMemorySpec(
        total_slots=11,
        slots_per_request=5,
        max_running_requests=4,
        spec_draft_tokens=7,
        store_intermediate_states=False,
    )
    rep = estimate_recurrent_state_bytes(spec_replay, summary)
    assert rep["intermediate_pool_bytes"] == 0
    assert rep["total_recurrent_bytes"] == 11 * lin_bps

    # Zero effective concurrency yields resolved_spec_slots == 0 and 0 intermediate bytes.
    spec_zero = RecurrentStateMemorySpec(
        total_slots=2,
        slots_per_request=5,
        max_running_requests=4,
        spec_draft_tokens=7,
    )
    z = estimate_recurrent_state_bytes(spec_zero, summary)
    assert z["effective_max_running_requests"] == 0
    assert z["capped_by_recurrent_state"] is True
    assert z["resolved_spec_slots"] == 0
    assert z["intermediate_pool_bytes"] == 0


def test_recurrent_state_spec_mutual_exclusion_and_validation():
    gpu = _gpu_32g()
    summary = derive_layer_params(_hybrid_arch(), gpu)["summary"]
    spec = RecurrentStateMemorySpec(total_slots=8, slots_per_request=2)

    with pytest.raises(ValueError, match="mutually exclusive"):
        estimate_memory_budget(summary, gpu, recurrent_state_slots=4, recurrent_state_spec=spec)
    with pytest.raises(ValueError, match="mutually exclusive"):
        estimate_memory_budget(
            summary, gpu, recurrent_state_multiplier=2, recurrent_state_spec=spec
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        estimate_memory_budget(summary, gpu, recurrent_state_factor=2, recurrent_state_spec=spec)

    for kwargs in (
        {"total_slots": -1},
        {"total_slots": 4, "slots_per_request": 0},
        {"total_slots": 4, "slots_per_request": True},
        {"total_slots": 4, "max_running_requests": 0},
        {"total_slots": 4, "spec_draft_tokens": -1},
        {"total_slots": 4, "spec_state_slots": -1},
        {"total_slots": 4, "intermediate_state_factor": -1},
        {"total_slots": 4, "extra_pool_multiplier": "1/2"},
        {"total_slots": 4, "store_intermediate_states": 1},
    ):
        with pytest.raises(ValueError):
            RecurrentStateMemorySpec(**kwargs)


def test_runtime_memory_spec_exact_ceiling_and_omission_advisory():
    gpu = _gpu_32g()
    summary = derive_layer_params(_hybrid_arch(), gpu)["summary"]

    # Standalone ceiling check over non-divisible core_bytes.
    rt_spec = RuntimeMemorySpec(
        fixed_runtime_bytes=512 * MIB,
        allocator_overhead_bps=333,
        staging_and_workspace_bytes=128 * MIB,
        extra_embedding_or_head_bytes=64 * MIB,
    )
    core = 10_001
    rt_info = estimate_runtime_memory_bytes(rt_spec, core)
    expected_alloc = (core * 333 + 9_999) // 10_000
    assert rt_info["allocator_overhead_bytes"] == expected_alloc
    assert rt_info["runtime_overhead_bytes"] == (512 * MIB + expected_alloc + 128 * MIB + 64 * MIB)

    # Integrated into estimate_memory_budget.
    with_rt = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=2048,
        recurrent_state_slots=4,
        runtime_memory=rt_spec,
    )
    expected_core = (
        with_rt.model_weight_bytes
        + with_rt.extra_weight_bytes
        + with_rt.kv_pool_bytes
        + with_rt.indexer_kv_bytes
        + with_rt.recurrent_pool_bytes
        + with_rt.draft_memory_bytes
    )
    expected_budget_alloc = (expected_core * 333 + 9_999) // 10_000
    expected_rt_total = 512 * MIB + expected_budget_alloc + 128 * MIB + 64 * MIB
    assert with_rt.includes_runtime_overhead is True
    assert with_rt.advisories == ()
    assert with_rt.runtime_overhead_bytes == expected_rt_total
    assert with_rt.runtime_memory_breakdown is not None
    assert with_rt.runtime_memory_breakdown["allocator_overhead_bytes"] == expected_budget_alloc
    assert with_rt.total_required_bytes == expected_core + expected_rt_total

    as_dict = json.loads(json.dumps(with_rt.to_dict(), allow_nan=False))
    assert as_dict["includes_runtime_overhead"] is True
    assert as_dict["advisories"] == []
    assert as_dict["runtime_overhead_bytes"] == expected_rt_total

    # Omission guard: advisory set, warnings remains empty for backward compatibility.
    bare = estimate_memory_budget(summary, gpu, kv_total_tokens=2048)
    assert bare.includes_runtime_overhead is False
    assert bare.warnings == ()
    assert len(bare.advisories) == 1
    assert "lower bound" in bare.advisories[0].lower()
    bare_dict = json.loads(json.dumps(bare.to_dict(), allow_nan=False))
    assert bare_dict["includes_runtime_overhead"] is False
    assert bare_dict["advisories"] == list(bare.advisories)
    assert bare_dict["warnings"] == []

    # graph_capture alone also marks includes_runtime_overhead=True.
    with_gc = estimate_memory_budget(
        summary,
        gpu,
        kv_total_tokens=2048,
        graph_capture=GraphCaptureMemorySpec(num_buckets=2, max_capture_tokens=16),
    )
    assert with_gc.includes_runtime_overhead is True
    assert with_gc.advisories == ()

    # Validation errors.
    for bad in (
        {"fixed_runtime_bytes": -1},
        {"allocator_overhead_bps": -1},
        {"allocator_overhead_bps": 10_001},
        {"allocator_overhead_bps": True},
        {"staging_and_workspace_bytes": -1},
        {"extra_embedding_or_head_bytes": -1},
    ):
        with pytest.raises(ValueError):
            RuntimeMemorySpec(**bad)


def test_evaluate_memory_spill_regime_all_tiers_and_oversubscription_guard():
    # SAFE (<= 95% of soft_cap=1000)
    safe = evaluate_memory_spill_regime(950, 500, 1000, 1200)
    assert isinstance(safe, MemorySpillRegime)
    assert safe.risk_tier == "SAFE"
    assert safe.cold_spill_fraction == Fraction(0)
    assert safe.steady_spill_fraction == Fraction(0)
    assert safe.warnings == ()

    # TIGHT_JITTER (> 95% and <= 100% of soft_cap=1000)
    tight = evaluate_memory_spill_regime(951, 500, 1000, 1200)
    assert tight.risk_tier == "TIGHT_JITTER"
    assert tight.cold_spill_fraction == Fraction(0)
    assert tight.steady_spill_fraction == Fraction(0)

    # TRANSIENT_SPILL (soft_cap < peak <= hard_cap, steady_retention_bps=0)
    transient = evaluate_memory_spill_regime(
        1100, 400, 1000, 1200, allow_host_paging=False, steady_retention_bps=0
    )
    assert transient.risk_tier == "TRANSIENT_SPILL"
    assert transient.cold_spill_fraction == Fraction(1, 4)
    assert transient.steady_spill_fraction == Fraction(0)
    assert transient.warnings == ()

    # SUSTAINED_SPILL (steady_retention_bps > 0)
    sustained = evaluate_memory_spill_regime(
        1100, 400, 1000, 1200, allow_host_paging=False, steady_retention_bps=2500
    )
    assert sustained.risk_tier == "SUSTAINED_SPILL"
    assert sustained.cold_spill_fraction == Fraction(1, 4)
    assert sustained.steady_spill_fraction == Fraction(1, 16)

    # Fraction clamped to 1 when overflow exceeds working_set_bytes.
    clamped = evaluate_memory_spill_regime(
        2000, 400, 1000, 2000, allow_host_paging=False, steady_retention_bps=10_000
    )
    assert clamped.cold_spill_fraction == Fraction(1)
    assert clamped.steady_spill_fraction == Fraction(1)

    # OOM when allow_host_paging=False and peak > hard_cap.
    oom = evaluate_memory_spill_regime(1300, 400, 1000, 1200, allow_host_paging=False)
    assert oom.risk_tier == "OOM"
    assert len(oom.warnings) == 1

    # Review Focus #4: allow_host_paging=True, peak > hard_cap, steady_retention_bps=0
    # -> TRANSIENT_SPILL WITH explicit physical-oversubscription warning.
    paged_over = evaluate_memory_spill_regime(
        1300, 400, 1000, 1200, allow_host_paging=True, steady_retention_bps=0
    )
    assert paged_over.risk_tier == "TRANSIENT_SPILL"
    assert paged_over.cold_spill_fraction == Fraction(3, 4)
    assert paged_over.steady_spill_fraction == Fraction(0)
    assert any("hard_cap_bytes" in w and "host paging" in w for w in paged_over.warnings)

    # Serialization round-trip preserves exact fractions as strings.
    as_dict = json.loads(json.dumps(paged_over.to_dict(), allow_nan=False))
    assert as_dict["cold_spill_fraction"] == "3/4"
    assert as_dict["steady_spill_fraction"] == "0/1"
    assert as_dict["risk_tier"] == "TRANSIENT_SPILL"
    assert as_dict["warnings"] == list(paged_over.warnings)

    # soft_cap_bytes > hard_cap_bytes raises ValueError.
    with pytest.raises(ValueError, match="soft_cap_bytes"):
        evaluate_memory_spill_regime(100, 100, 1201, 1200)

    # Invalid parameter types/ranges raise ValueError.
    with pytest.raises(ValueError):
        evaluate_memory_spill_regime(-1, 100, 100, 100)
    with pytest.raises(ValueError):
        evaluate_memory_spill_regime(100, 100, 100, 100, steady_retention_bps=10_001)
    with pytest.raises(ValueError):
        evaluate_memory_spill_regime(100, 100, 100, 100, tight_margin_bps=-1)
    with pytest.raises(ValueError):
        evaluate_memory_spill_regime(100, 100, 100, 100, allow_host_paging=1)  # type: ignore[arg-type]
