"""Integration tests for Layer 2 v0.3B migration auditor and heterogeneous study runner."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    ProbeCandidate,
)
from infrarig.library import (
    BF16,
    FP8,
    GPU,
    NPU,
    NVFP4,
    TPU,
    W4A16_G128,
    CalibrationStore,
    ModelArch,
    ModelProfile,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    VariantSpec,
    Workspace,
    audit_model_migration,
    blocks,
    derive_operator_specs,
    device_from_dict,
    quant_policy_from_spec,
    run_research_study,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_gpu(*, memory_bytes: int = 80 * 1024**3) -> GPU:
    return GPU(
        compute=1000,
        memory=3,
        compute_rates={"bf16": 1000, "fp16": 1000, "fp8": 2000, "fp4": 4000},
        memory_bytes=memory_bytes,
    )


def _dense_bf16_arch() -> ModelArch:
    return ModelArch(
        hidden_size=512,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim=64,
        vocab_size=4096,
        intermediate_size=1536,
    )


def _hybrid_moe_indexer_arch() -> ModelArch:
    return ModelArch(
        hidden_size=512,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim=64,
        vocab_size=4096,
        full_attn_layers=2,
        linear_attn_layers=2,
        linear_num_k_heads=4,
        linear_num_v_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        num_experts=8,
        top_k=2,
        moe_intermediate_size=512,
        indexer_num_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_compress_ratio=4,
    )


def _build_base_workspace(scenario: dict, *, extra_stage: bool = False, queue_depth: int = 4) -> Workspace:
    w = Workspace(metadata={"scenario": scenario["name"], "extra_stage": extra_stage})
    compute = w.flow("compute", capacity=scenario["compute_cap"], unit="FLOP/ns")
    memory = w.flow("memory", capacity=scenario["memory_cap"], unit="B/ns")
    kv_pool = w.pool("kv_pool", capacity=64, unit="page")
    cmd_ring = w.pool("cmd_ring", capacity=queue_depth, unit="slot")

    sched = w.add(
        "sched",
        blocks.serving_batcher(
            kv_pool,
            max_num_batched_tokens=scenario["chunk_tokens"],
            max_num_seqs=2,
            page_size=16,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=False,
        ),
    )
    ring = w.add(
        "ring",
        blocks.command_ring_buffer(
            cmd_ring,
            segments_per_prefill=2 if extra_stage else 1,
            segments_per_decode=1,
            sync_blocking=False,
            sched_fixed_ns=500,
            prep_fixed_ns=200,
            post_fixed_ns=100,
            kernels_per_step=4,
            eager_per_kernel_ns=50,
            graph_max_seqs=2,
            graph_replay_ns=20,
            graph_prefill=False,
        ),
    )
    gemm = w.add(
        "gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=1,
            in_features=512,
            out_features=1024,
            matrices=2,
        ),
    )
    fin = w.add("fin", blocks.step_finish(branches=1))
    client = w.add("client", blocks.request_source())

    w.connect(client["send"], sched["arrive"])
    w.connect(sched["completed"], client["done"])
    w.connect(sched["dispatch"], ring["work"])
    w.connect(ring["issue"], gemm["work"])
    if extra_stage:
        elem = w.add(
            "elem",
            blocks.elementwise_op(memory, layers=1, bytes_per_token=4096),
        )
        w.connect(gemm["next"], elem["work"])
        w.connect(elem["next"], fin["work"])
    else:
        w.connect(gemm["next"], fin["work"])
    w.connect(fin["done"], ring["segment_done"])
    w.connect(ring["done"], sched["step_done"])

    w.send(0, client["arrive"], ["r0", scenario["prompt_tokens"], 2, "", 64, 0])
    return w


def _build_sync_blocking_workspace(scenario: dict) -> Workspace:
    w = Workspace(metadata={"scenario": scenario["name"], "sync_blocking": True})
    compute = w.flow("compute", capacity=scenario["compute_cap"], unit="FLOP/ns")
    memory = w.flow("memory", capacity=scenario["memory_cap"], unit="B/ns")
    kv_pool = w.pool("kv_pool", capacity=64, unit="page")
    cmd_ring = w.pool("cmd_ring", capacity=2, unit="slot")

    sched = w.add(
        "sched",
        blocks.serving_batcher(
            kv_pool,
            max_num_batched_tokens=scenario["chunk_tokens"],
            max_num_seqs=2,
            page_size=16,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=False,
        ),
    )
    ring = w.add(
        "ring",
        blocks.command_ring_buffer(
            cmd_ring,
            segments_per_prefill=1,
            segments_per_decode=1,
            sync_blocking=True,
            sched_fixed_ns=800,
            prep_fixed_ns=300,
            post_fixed_ns=150,
            kernels_per_step=4,
            eager_per_kernel_ns=50,
            graph_max_seqs=2,
            graph_replay_ns=20,
            graph_prefill=False,
        ),
    )
    gemm = w.add(
        "gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=1,
            in_features=512,
            out_features=1024,
            matrices=2,
        ),
    )
    fin = w.add("fin", blocks.step_finish(branches=1))
    client = w.add("client", blocks.request_source())

    w.connect(client["send"], sched["arrive"])
    w.connect(sched["completed"], client["done"])
    w.connect(sched["dispatch"], ring["work"])
    w.connect(ring["issue"], gemm["work"])
    w.connect(gemm["next"], fin["work"])
    w.connect(fin["done"], ring["segment_done"])
    w.connect(ring["done"], sched["step_done"])

    w.send(0, client["arrive"], ["r0", scenario["prompt_tokens"], 2, "", 64, 0])
    return w


def test_model_profile_from_hf_config_auto_quant():
    hf_cfg = {
        "hidden_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "vocab_size": 4096,
        "intermediate_size": 1024,
        "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "fp8"},
    }
    dev = _make_gpu()
    prof = ModelProfile.from_hf_config("demo-fp8", hf_cfg, dev)
    assert prof.name == "demo-fp8"
    assert prof.quant.weight == FP8
    assert prof.quant.activation == FP8
    assert prof.quant.weight_for("lm_head") == BF16
    assert prof.quant.compute_key_for("full_proj") == "fp8"

    override_prof = ModelProfile.from_hf_config("demo-bf16", hf_cfg, dev, quant=QuantPolicy())
    assert override_prof.quant.weight == BF16


def test_device_from_dict_gpu_npu_tpu_and_validation():
    gpu_dev = device_from_dict(
        {
            "arch_family": "gpu",
            "compute": 1000,
            "memory": 4,
            "compute_rates": {"fp8": 2000, "fp4": 4000},
            "memory_bytes": 64 * 1024**3,
            "copy_bw": 1,
        }
    )
    assert isinstance(gpu_dev, GPU)
    assert gpu_dev.arch_family == "gpu"
    assert gpu_dev.precision_mult("fp4", op_kind="matmul") == 4
    assert gpu_dev.memory_capacity_bytes() == 64 * 1024**3

    npu_dev = device_from_dict(
        {
            "arch_family": "npu",
            "cube": 800,
            "vector": 200,
            "memory": 3,
            "cube_rates": {"int8": 1600},
            "sdma_bw": 1,
        }
    )
    assert isinstance(npu_dev, NPU)
    assert npu_dev.arch_family == "npu"
    assert npu_dev.compute_unit_name("elementwise") == "vector"

    tpu_dev = device_from_dict(
        {
            "arch_family": "tpu",
            "mxu": 900,
            "vpu": 180,
            "memory": 2,
            "vmem_bw": 10,
            "vmem_bytes": 128 * 1024**2,
            "dispatch_spec": {"mode": "xla_custom", "eager_launch_ns": 10, "graph_launch_ns": 5},
        }
    )
    assert isinstance(tpu_dev, TPU)
    assert tpu_dev.dispatch.eager_launch_ns == 10
    assert "vmem" in tpu_dev.memory_specs

    with pytest.raises(ValueError):
        device_from_dict({"arch_family": "asic", "compute": 1, "memory": 1})
    with pytest.raises(ValueError):
        device_from_dict({"arch_family": "gpu", "compute": -1, "memory": 1})
    with pytest.raises(ValueError):
        device_from_dict({"arch_family": "gpu", "compute": True, "memory": 1})


def test_quant_policy_from_spec_presets_custom_and_invalid():
    hf_cfg = {
        "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "fp8"},
    }
    assert quant_policy_from_spec(None, hf_config=hf_cfg).weight == FP8
    assert quant_policy_from_spec("auto", hf_config=hf_cfg).weight == FP8
    assert quant_policy_from_spec("auto").weight == BF16
    assert quant_policy_from_spec("nvfp4").weight == NVFP4
    w4 = quant_policy_from_spec("w4a16_g128")
    assert w4.weight == W4A16_G128
    assert w4.activation == BF16

    custom = quant_policy_from_spec(
        {
            "default": "nvfp4",
            "kv": "fp8",
            "recurrent_state": "bf16",
            "rules": {
                "lm_head": {"weight": "bf16", "activation": "bf16", "compute_key": "bf16"},
                "gqa_attention": {"qk_compute_key": "bf16", "pv_compute_key": "fp4"},
            },
        }
    )
    assert custom.weight == NVFP4
    assert custom.kv_cache == FP8
    assert custom.recurrent_state == BF16
    assert custom.weight_for("lm_head") == BF16
    assert custom.rule_for("gqa_attention").pv_compute_key == "fp4"

    with pytest.raises(ValueError):
        quant_policy_from_spec("foo_bar")
    with pytest.raises(ValueError):
        quant_policy_from_spec({"unknown_field": "bf16"})


def test_audit_model_migration_four_tiers_attn_indexer_and_lm_head_scaling():
    dev = _make_gpu(memory_bytes=1 * 1024**3)
    src = ModelProfile(
        name="dense-bf16-src",
        arch=_dense_bf16_arch(),
        device=dev,
        quant=QuantPolicy(),
    )
    tgt_quant = QuantPolicy(
        weight=NVFP4,
        activation=NVFP4,
        kv_cache=BF16,
        overrides={
            "lm_head": QuantRule(weight=BF16, activation=BF16, compute_key="bf16"),
            "gqa_attention": QuantRule(
                weight=BF16, activation=BF16, qk_compute_key="bf16", pv_compute_key="bf16"
            ),
            "elementwise": QuantRule(weight=BF16, activation=BF16, compute_key="bf16"),
        },
    )
    tgt = ModelProfile(
        name="hybrid-moe-nvfp4-tgt",
        arch=_hybrid_moe_indexer_arch(),
        device=dev,
        quant=tgt_quant,
        kv_total_tokens=4096,
    )

    tgt_specs = derive_operator_specs(tgt.arch, tgt.device, tgt.quant, tgt.parallel)
    store = CalibrationStore()
    # Exact calibrated + full reference envelope on elementwise
    _, _, elem_sig, _ = tgt_specs["elementwise"]
    for tok in (4, 8, 2048, 4096):
        store.add_record(
            hardware_id="hw_test",
            backend="default",
            op_kind="elementwise",
            signature=elem_sig,
            point={"tokens": tok},
            latency_ns=max(10_000, tok * 5_000),
        )
    # Exact calibrated but missing prefill_tokens=2048 envelope on gqa_attention
    _, _, attn_sig, _ = tgt_specs["gqa_attention"]
    store.add_record(
        hardware_id="hw_test",
        backend="default",
        op_kind="gqa_attention",
        signature=attn_sig,
        point={"phase": "decode", "tokens": 8, "kv_len": 4096},
        latency_ns=200_000,
    )

    audit = audit_model_migration(
        src,
        tgt,
        calibration=store,
        hardware_id="hw_test",
        ref_prefill_tokens=2048,
        ref_decode_tokens=8,
        ref_kv_len=4096,
    )
    json.dumps(audit, sort_keys=True, allow_nan=False)

    cov_by_role = {row["role"]: row for row in audit["operator_coverage"]}
    assert cov_by_role["elementwise"]["tier"] == "exact_calibrated"
    assert cov_by_role["elementwise"]["ref_points_in_envelope"] is True
    assert cov_by_role["gqa_attention"]["tier"] == "exact_calibrated"
    assert cov_by_role["gqa_attention"]["ref_points_in_envelope"] is False

    # Mixed-precision gemm: BF16 lm_head matches source BF16 lm_head cleanly;
    # NVFP4 full_proj and linear_proj flag quant_or_backend_changed.
    assert cov_by_role["lm_head"]["tier"] == "same_family_extrapolated"
    assert cov_by_role["lm_head"]["matched_source_role"] == "lm_head"
    assert cov_by_role["full_proj"]["tier"] == "quant_or_backend_changed"
    assert cov_by_role["linear_proj"]["tier"] == "quant_or_backend_changed"

    # Structural family_key keeps attn_indexer separate from full gqa_attention.
    assert cov_by_role["attn_indexer"]["family_key"] == "gqa_attention:indexer"
    assert cov_by_role["attn_indexer"]["tier"] == "unseen_operator_family"
    assert cov_by_role["moe_ffn"]["tier"] == "unseen_operator_family"
    assert cov_by_role["linear_attn"]["tier"] == "unseen_operator_family"

    # Review Focus #3: lm_head prefill roofline evaluated at tokens=1 (not 2048)
    assert cov_by_role["lm_head"]["prefill_roofline_share"] < 0.05

    risks = {r["risk_id"]: r for r in audit["negative_transfer_risks"]}
    assert risks["unseen_family:attn_indexer"]["severity"] == "high"
    assert risks["unseen_family:moe_ffn"]["severity"] == "high"
    assert risks["unseen_family:linear_attn"]["severity"] == "high"
    assert risks["quant_changed:full_proj"]["severity"] == "high"
    assert risks["out_of_envelope:gqa_attention"]["severity"] == "medium"

    # Prioritized bench plan orders descending by max_roofline_share and excludes exact_calibrated.
    plan = audit["prioritized_bench_plan"]
    assert plan
    assert "elementwise" not in {row["role"] for row in plan}
    assert "gqa_attention" not in {row["role"] for row in plan}
    shares = [row["max_roofline_share"] for row in plan]
    assert shares == sorted(shares, reverse=True)

    # Error & default hardware_id behavior.
    with pytest.raises(ValueError, match="hardware_id"):
        audit_model_migration(src, tgt, calibration=store)

    no_cal = audit_model_migration(src, tgt)
    assert no_cal["hardware_id"] == "gpu_target"
    assert no_cal["backend"] == "default"

    # High-watermark and overflow regimes.
    overflow_tgt = ModelProfile(
        name="overflow-tgt",
        arch=_hybrid_moe_indexer_arch(),
        device=_make_gpu(memory_bytes=16 * 1024**2),
        quant=tgt_quant,
    )
    ov_audit = audit_model_migration(src, overflow_tgt)
    assert ov_audit["memory_comparison"]["regime_transition"] == "safe -> overflow"
    ov_risks = {r["risk_id"]: r for r in ov_audit["negative_transfer_risks"]}
    assert ov_risks["memory_overflow:target"]["severity"] == "high"


def test_audit_model_migration_with_models_and_faster_than_roofline():
    dev = _make_gpu()
    src = ModelProfile(name="src", arch=_dense_bf16_arch(), device=dev)
    tgt = ModelProfile(name="tgt", arch=_dense_bf16_arch(), device=dev)
    tgt_specs = derive_operator_specs(tgt.arch, tgt.device, tgt.quant, tgt.parallel)
    _, _, fp_sig, _ = tgt_specs["full_proj"]

    store = CalibrationStore()
    store.add_record(
        hardware_id="hw1",
        backend="default",
        op_kind="gemm",
        signature=fp_sig,
        point={"tokens": 2048},
        latency_ns=1,  # Impossible 1 ns -> faster_than_roofline
    )
    scenario = {"name": "s", "compute_cap": 1000, "memory_cap": 3, "chunk_tokens": 256, "prompt_tokens": 64}
    m_src = _build_base_workspace(scenario, extra_stage=False).compile()
    m_tgt = _build_base_workspace(scenario, extra_stage=True).compile()

    audit = audit_model_migration(
        src,
        tgt,
        calibration=store,
        hardware_id="hw1",
        source_model=m_src,
        target_model=m_tgt,
    )
    risks = {r["risk_id"]: r for r in audit["negative_transfer_risks"]}
    assert risks["faster_than_roofline:full_proj"]["severity"] == "medium"
    assert audit["model_diff"] is not None
    assert audit["model_diff"]["identical"] is False
    assert "elem" in audit["model_diff"]["components"]["added"]


def test_run_research_study_heterogeneous_variants_cache_simpy_and_v02b():
    seen_params: list[dict] = []

    def extract_metrics(artifacts: dict, params: dict, scenario: dict):
        seen_params.append(dict(params))
        rep = artifacts["report"]
        end_ns = Fraction(int(rep["simulation_end_ns"]))
        ring_rep = (rep.get("actor_reports") or {}).get("ring") or {}
        exposed = Fraction(int(ring_rep.get("exposed_host_ns", 0)))
        return (
            {"makespan_ns": end_ns, "exposed_host_ns": exposed},
            {"makespan_ns": end_ns},
        )

    variants = [
        VariantSpec(
            variant_id="baseline",
            label="Baseline Pipeline",
            build_model=lambda s: _build_base_workspace(s, extra_stage=False, queue_depth=4),
            params={"tag": "base"},
            metric_focus=("makespan_ns",),
        ),
        VariantSpec(
            variant_id="extra_elem",
            label="Extra Elementwise Stage",
            build_model=lambda s: _build_base_workspace(s, extra_stage=True, queue_depth=4),
            params={"tag": "elem"},
            metric_focus=("makespan_ns",),
        ),
        VariantSpec(
            variant_id="sync_blk",
            label="Sync Blocking Host",
            build_model=_build_sync_blocking_workspace,
            params={"tag": "sync"},
            metric_focus=("exposed_host_ns",),
        ),
        VariantSpec(
            variant_id="baseline_dup",
            label="Duplicate Baseline Graph",
            build_model=lambda s: _build_base_workspace(s, extra_stage=False, queue_depth=4),
            params={"tag": "dup"},
        ),
    ]
    scenarios = {
        "fast": {"name": "fast", "compute_cap": 1000, "memory_cap": 4, "chunk_tokens": 256, "prompt_tokens": 64},
        "slow": {"name": "slow", "compute_cap": 200, "memory_cap": 2, "chunk_tokens": 256, "prompt_tokens": 64},
    }
    objectives = [
        ObjectiveSpec("makespan_ns", "lower", "ns", "end-to-end"),
        ObjectiveSpec("exposed_host_ns", "lower", "ns", "host"),
    ]
    hyps = [
        HypothesisSpec("h1", "baseline wins", predicted_decision="baseline"),
        HypothesisSpec("h2", "sync_blk wins", predicted_decision="sync_blk"),
    ]
    probes = [
        ProbeCandidate("p_host", "host sync probe", cost=1.0, metrics=("exposed_ns",)),
    ]
    probe_preds = {
        "h1": {"p_host": {"exposed_ns": 100.0}},
        "h2": {"p_host": {"exposed_ns": 500.0}},
    }

    report = run_research_study(
        variants,
        extract_metrics,
        baseline_id="baseline",
        scenarios=scenarios,
        objectives=objectives,
        budget_k=2,
        hypotheses=hyps,
        observations=(ObservationAnchor("a1", "exposed_ns", 100.0, rel_tol=5.0),),
        anchor_predictions={"h1": {"a1": 100.0}, "h2": {"a1": 120.0}},
        probes=probes,
        probe_predictions=probe_preds,
        verify_simpy_sample=2,
    )
    json.dumps(report, sort_keys=True, allow_nan=False)

    assert report["schema"] == 1
    assert report["cost_accounting"]["cache_hits"] >= 2
    assert report["cost_accounting"]["exact_runs"] == 6
    assert any(p["variant_id"] == "baseline" and p["tag"] == "base" for p in seen_params)
    assert set(report["model_diffs"].keys()) == {"extra_elem", "sync_blk", "baseline_dup"}
    assert report["model_diffs"]["baseline_dup"]["identical"] is True
    assert report["model_diffs"]["extra_elem"]["identical"] is False
    assert report["probe_plan"] is not None
    assert report["probe_plan"]["decision_regret_span"] > 0.0
    assert report["simpy_parity"]["status"] == "passed"
    assert report["simpy_parity"]["checked"] == 2
    assert report["review_checklist"]["simpy_parity"]["status"] == "passed"

    # Custom v0.2B replay_fn hook
    def fake_replay_fn(model):
        return {
            "report": {
                "simulation_end_ns": 1234 if "sync" in model.sha256 else 1000,
                "by_scope": {"gpu": {"busy_ns": {"gemm": 600}, "sum_ns": {"gemm": 600}, "overlap_ns": 0}},
                "global": {"busy_ns": {"gemm": 600}, "sum_ns": {"gemm": 600}, "overlap_ns": 0},
                "actor_reports": {},
            },
            "model": {"metadata": {"mode": "hybrid_replay"}},
        }

    v02b_report = run_research_study(
        variants[:2],
        extract_metrics,
        baseline_id="baseline",
        scenarios={"fast": scenarios["fast"]},
        objectives=[objectives[0]],
        verify_simpy_sample=1,
        replay_fn=fake_replay_fn,
    )
    assert v02b_report["simpy_parity"]["status"] == "skipped_custom_replay_fn"


def test_run_research_study_fraction_unknown_and_acknowledged_risks():
    scenarios = {
        "s0": {"name": "s0", "compute_cap": 1000, "memory_cap": 4, "chunk_tokens": 256, "prompt_tokens": 64},
    }
    variants = [
        VariantSpec(
            variant_id="exact_edge",
            label="Exact Rational Boundary",
            build_model=lambda s: _build_base_workspace(s, extra_stage=False),
        ),
        VariantSpec(
            variant_id="unknown_v",
            label="Unknown Hard Constraint",
            build_model=lambda s: _build_base_workspace(s, extra_stage=True),
        ),
    ]

    def extract_metrics(artifacts: dict, params: dict, scenario: dict):
        vid = params["variant_id"]
        if vid == "exact_edge":
            ratio = Fraction(1, 3)
            score = Fraction(10, 1)
        else:
            ratio = None
            score = Fraction(5, 1)  # Better objective, unknown feasibility -> threatens frontier
        return {"score": score}, {"ratio": ratio}

    objectives = [ObjectiveSpec("score", "lower", "u", "test")]
    constraints = [ConstraintSpec("ratio", "<=", Fraction(1, 3), unit="frac", hard=True)]

    migration_audit = {
        "memory_comparison": {"regime_transition": "safe -> overflow"},
        "operator_coverage": [],
        "negative_transfer_risks": [
            {
                "risk_id": "memory_overflow:target",
                "code": "memory_overflow",
                "severity": "high",
                "role": None,
                "message": "Target exceeds device memory.",
            }
        ],
        "prioritized_bench_plan": [],
    }

    rep_unack = run_research_study(
        variants,
        extract_metrics,
        baseline_id="exact_edge",
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        study_kind="migration",
        migration_audit=migration_audit,
    )
    pf = rep_unack["pareto_by_scenario"]["s0"]
    assert "exact_edge" in pf["front_ids"]
    assert "unknown_v" in pf["unresolved_ids"]
    assert rep_unack["review_checklist"]["feasibility_resolved"]["status"] == "failed"
    assert rep_unack["review_checklist"]["migration_negative_transfer"]["status"] == "failed"
    assert rep_unack["checklist_passed"] is False

    rep_ack = run_research_study(
        variants,
        extract_metrics,
        baseline_id="exact_edge",
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        study_kind="migration",
        migration_audit=migration_audit,
        acknowledged_risks={
            "memory_overflow:target": "accepted for offline batch sizing",
        },
    )
    assert rep_ack["review_checklist"]["migration_negative_transfer"]["status"] == "passed"
    assert (
        rep_ack["review_checklist"]["migration_negative_transfer"]["acknowledged"][0]["risk_id"]
        == "memory_overflow:target"
    )
    # feasibility_resolved remains failed because unknown_v still threatens the frontier
    assert rep_ack["review_checklist"]["feasibility_resolved"]["status"] == "failed"


def test_frozen_hashes_unchanged():
    first_trial = REPO_ROOT / "infrarig" / "analysis" / "first_trial.py"
    host_bp = REPO_ROOT / "experiments" / "qwen" / "host_backpressure.py"
    ft_sha = hashlib.sha256(first_trial.read_bytes()).hexdigest()
    hb_sha = hashlib.sha256(host_bp.read_bytes()).hexdigest()
    assert ft_sha.startswith("9c2a4f4e")
    assert hb_sha.startswith("bd93b891")
