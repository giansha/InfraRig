"""Tests for DraftMemorySpec migration wiring, run_uncertainty_sensitivity, and example CLI."""

from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from examples import uncertainty_sensitivity
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.research import ProbeCandidate, plan_discriminating_probes
from infrarig.analysis.uncertainty import (
    regime_hypotheses_as_specs,
    spec_accept_factor,
    sparse_attention_factor,
)
from infrarig.library import (
    BF16,
    GPU,
    DraftMemorySpec,
    ModelArch,
    ModelProfile,
    QuantPolicy,
    VariantSpec,
    Workspace,
    audit_model_migration,
    blocks,
    estimate_draft_memory_bytes,
    run_uncertainty_sensitivity,
)

_HAS_SIMPY = importlib.util.find_spec("simpy") is not None


def _strict_json_load(path: Path) -> dict[str, Any]:
    def _reject_const(token: str) -> None:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def _make_gpu(*, memory_bytes: int = 8 * 1024**3) -> GPU:
    return GPU(
        compute=1000,
        memory=10,
        compute_rates={"bf16": 1000, "fp16": 1000},
        memory_bytes=memory_bytes,
    )


def _dense_arch(*, num_layers: int = 4) -> ModelArch:
    return ModelArch(
        hidden_size=512,
        num_layers=num_layers,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=4096,
        intermediate_size=1536,
    )


def test_model_profile_draft_memory_propagation_and_warnings() -> None:
    dev = _make_gpu(memory_bytes=1 * 1024**3)
    arch = _dense_arch(num_layers=4)
    quant = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16)

    # Backward compatibility: draft_memory defaults to None.
    base_profile = ModelProfile(name="ar_src", arch=arch, device=dev, quant=quant, kv_total_tokens=4096)
    assert base_profile.draft_memory is None

    # Full draft VRAM (weights + KV ring + workspace) triggers overflow when target+draft > 1 GiB.
    full_draft = DraftMemorySpec(
        arch=_dense_arch(num_layers=2),
        quant=quant,
        kv_total_tokens=16_384,
        workspace_and_graph_bytes=960 * 1024**2,
    )
    expected_draft = estimate_draft_memory_bytes(full_draft, dev)
    spec_profile = ModelProfile(
        name="spec_tgt",
        arch=arch,
        device=dev,
        quant=quant,
        kv_total_tokens=4096,
        draft_memory=full_draft,
    )

    audit = audit_model_migration(base_profile, spec_profile)
    mem = audit["memory_comparison"]
    assert mem["source"]["draft_memory_bytes"] == 0
    assert mem["target"]["draft_memory_bytes"] == expected_draft["total_bytes"]
    assert mem["delta"]["draft_memory_bytes"] == expected_draft["total_bytes"]
    assert mem["target"]["total_required_bytes"] == (
        mem["source"]["total_required_bytes"] + expected_draft["total_bytes"]
    )
    assert mem["target"]["draft_breakdown"]["kv_pool_bytes"] == expected_draft["kv_pool_bytes"]
    assert (
        mem["target"]["draft_breakdown"]["workspace_and_graph_bytes"]
        == expected_draft["workspace_and_graph_bytes"]
    )
    assert mem["regime_transition"] == "safe -> overflow"
    assert "memory_overflow:target" in {r["risk_id"] for r in audit["negative_transfer_risks"]}

    # Weight-only DraftMemorySpec surfaces explicit underestimation warning.
    weight_only_draft = DraftMemorySpec(
        arch=_dense_arch(num_layers=2),
        quant=quant,
        kv_total_tokens=0,
        workspace_and_graph_bytes=0,
    )
    wo_profile = ModelProfile(
        name="spec_weight_only",
        arch=arch,
        device=dev,
        quant=quant,
        kv_total_tokens=4096,
        draft_memory=weight_only_draft,
    )
    wo_audit = audit_model_migration(base_profile, wo_profile)
    tgt_warnings = wo_audit["memory_comparison"]["target"]["warnings"]
    assert any("weights only" in w for w in tgt_warnings)
    risks = {r["risk_id"]: r for r in wo_audit["negative_transfer_risks"]}
    assert "draft_memory_warning:target" in risks
    assert risks["draft_memory_warning:target"]["severity"] == "medium"
    assert any("weights only" in w for w in risks["draft_memory_warning:target"]["details"]["warnings"])


def _build_mini_spec_workspace(variant_id: str, scenario: dict[str, Any]) -> Workspace:
    w = Workspace(metadata={"variant": variant_id})
    compute = w.flow("compute", capacity=100, unit="FLOP/ns")
    memory = w.flow("memory", capacity=10, unit="B/ns")
    kv_pool = w.pool("kv_pool", "page", 256)
    src = w.add("client", blocks.request_source(), scope="client")
    fwd = w.add(
        "gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=2,
            in_features=128,
            out_features=256,
            matrices=2,
            weight_bits=16,
            act_bits=16,
        ),
        scope="gpu0",
    )
    fin = w.add("finish", blocks.step_finish(), scope="gpu0")
    w.connect(fwd["next"], fin["work"])

    if variant_id == "ar_base":
        sched = w.add(
            "sched",
            blocks.serving_batcher(
                kv_pool,
                max_num_batched_tokens=512,
                max_num_seqs=1,
                page_size=16,
                chunked_prefill=False,
                policy="prefill_first",
                allow_mixed_batch=False,
            ),
            scope="host",
        )
    else:
        cache = w.add("radix", blocks.prefix_cache(kv_pool), scope="gpu0")
        draft_gemm = w.add(
            "draft_gemm",
            blocks.gemm_op(
                compute,
                memory,
                layers=1,
                in_features=128,
                out_features=256,
                matrices=2,
                weight_bits=16,
                act_bits=16,
            ),
            scope="gpu0",
        )
        draft_fin = w.add("draft_finish", blocks.step_finish(), scope="gpu0")
        w.connect(draft_gemm["next"], draft_fin["work"])
        sched = w.add(
            "sched",
            blocks.spec_serving_batcher(
                kv_pool,
                max_num_batched_tokens=512,
                max_num_seqs=1,
                page_size=16,
                chunked_prefill=False,
                policy="prefill_first",
                allow_mixed_batch=False,
                spec_draft_tokens=int(scenario["spec_draft_tokens"]),
                spec_draft_steps=1,
                spec_accept_weights=list(scenario["spec_accept_weights"]),
                seed=7,
            ),
            scope="host",
        )
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        w.connect(sched["draft_dispatch"], draft_gemm["work"])
        w.connect(draft_fin["done"], sched["draft_done"])

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fin["done"], sched["step_done"])

    w.send(0, src["arrive"], ("r0", 64, 64, "k0", 32, 0))
    return w


def _extract_mini_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del params, scenario
    report = artifacts["report"]
    sched_rep = report["actor_reports"]["sched"]
    makespan_us = Fraction(report["simulation_end_ns"]) / Fraction(1_000)
    peak_pages = Fraction(int(sched_rep["peak_kv_pages_used"]))
    return {"makespan_us": makespan_us, "peak_kv_pages": peak_pages}, {"peak_kv_pages": peak_pages}


def test_run_uncertainty_sensitivity_dedupe_parity_digest_and_voi_bridge() -> None:
    variants = [
        VariantSpec("ar_base", "AR Baseline", lambda s: _build_mini_spec_workspace("ar_base", s)),
        VariantSpec("spec_k7", "Speculative K=7", lambda s: _build_mini_spec_workspace("spec_k7", s)),
    ]
    objectives = [
        ObjectiveSpec("makespan_us", "lower", "us", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("peak_kv_pages", "lower", "page", "memory_pool", tie_fraction=0.03),
    ]
    constraints = [ConstraintSpec("peak_kv_pages", "<=", 256, "page", hard=True)]
    factor = spec_accept_factor(name="spec_accept", draft_tokens=7, mean_points=5, include_bimodal=True)

    run1 = run_uncertainty_sensitivity(
        variants,
        _extract_mini_metrics,
        factors=[factor],
        baseline_id="ar_base",
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="makespan_us",
        verify_simpy_sample=2,
    )
    run2 = run_uncertainty_sensitivity(
        variants,
        _extract_mini_metrics,
        factors=[factor],
        baseline_id="ar_base",
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="makespan_us",
        verify_simpy_sample=2,
    )

    assert run1["schema"] == 1
    assert run1["study_digest"] == run2["study_digest"]
    assert len(run1["study_digest"]) == 64
    # ar_base is identical across all 7 scenarios -> at least 6 cache hits.
    assert run1["study_report"]["cost_accounting"]["cache_hits"] >= 6
    if _HAS_SIMPY:
        assert run1["simpy_parity"]["status"] == "passed"
    json.dumps(run1, sort_keys=True, allow_nan=False)

    sens = run1["sensitivity_report"]
    revs = sens["factor_sweeps"]["spec_accept"]["ranking_reversals"]
    assert len(revs) >= 1
    assert sens["shape_sensitivity"]
    assert sens["shape_sensitivity"][0]["value"] == 6.25

    hyps = regime_hypotheses_as_specs(run1)
    assert len(hyps) == 2
    probes = [
        ProbeCandidate("p_accept", "Measure acceptance", 1.0, ("accept",)),
        ProbeCandidate("p_noop", "Insensitive probe", 1.0, ("noop",)),
    ]
    preds = {
        h.hypothesis_id: {
            "p_accept": {"accept": 1.1 if h.predicted_decision == "ar_base" else 5.5},
            "p_noop": {"noop": 1.0},
        }
        for h in hyps
    }
    plan = plan_discriminating_probes(hyps, preds, probes, decision_regret_span=0.4)
    assert plan["top_probe_id"] == "p_accept"


def test_run_uncertainty_sensitivity_cartesian_mode() -> None:
    f1 = sparse_attention_factor(name="ret", min_retention=0.2, max_retention=0.8, n_points=2)
    f2 = spec_accept_factor(name="acc", draft_tokens=3, mean_points=2, include_bimodal=False)
    variants = [
        VariantSpec("ar_base", "AR Baseline", lambda s: _build_mini_spec_workspace("ar_base", s)),
    ]
    res = run_uncertainty_sensitivity(
        variants,
        _extract_mini_metrics,
        factors=[f1, f2],
        baseline_id="ar_base",
        objectives=[ObjectiveSpec("makespan_us", "lower", "us", "end_to_end")],
        mode="cartesian",
        budget_k=1,
    )
    assert len(res["scenarios"]) == 4
    assert res["study_report"]["cost_accounting"]["cache_hits"] == 3
    json.dumps(res, sort_keys=True, allow_nan=False)


def test_uncertainty_sensitivity_example_exports(tmp_path: Path, capsys) -> None:
    rc = uncertainty_sensitivity.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "InfraRig v0.3B No-Prior Uncertainty Sensitivity Study" in stdout

    json_path = tmp_path / "uncertainty_sensitivity.json"
    expected_files = (
        json_path,
        tmp_path / "uncertainty_sensitivity_case_a.md",
        tmp_path / "uncertainty_sensitivity_case_a_spec_accept.svg",
        tmp_path / "uncertainty_sensitivity_case_b.md",
        tmp_path / "uncertainty_sensitivity_case_b_retention.svg",
        tmp_path / "uncertainty_sensitivity_case_b_tile_union.svg",
    )
    for path in expected_files:
        assert path.is_file() and path.stat().st_size > 0

    loaded = _strict_json_load(json_path)
    assert loaded["schema"] == 1
    ca = loaded["case_a_spec_decode"]
    cb = loaded["case_b_sparse_attention"]
    assert ca["reference_anchor_check"]["in_envelope"] is True
    assert ca["sensitivity_report"]["factor_sweeps"]["spec_accept"]["ranking_reversals"]
    assert ca["sensitivity_report"]["shape_sensitivity"]
    assert ca["voi_probe_plan"] is not None
    assert ca["voi_probe_plan"]["top_probe_id"] == "probe_accept_length"
    assert cb["sensitivity_report"]["factor_sweeps"]["sparse_kv_retention"]["ranking_reversals"]
    assert cb["sensitivity_report"]["factor_sweeps"]["attn_tile_union_factor"]["ranking_reversals"]
    if _HAS_SIMPY:
        assert ca["simpy_parity"]["status"] == "passed"
        assert cb["simpy_parity"]["status"] == "passed"

    assert "# InfraRig No-Prior Uncertainty Sensitivity Report" in (
        tmp_path / "uncertainty_sensitivity_case_a.md"
    ).read_text(encoding="utf-8")
    assert "# InfraRig No-Prior Uncertainty Sensitivity Report" in (
        tmp_path / "uncertainty_sensitivity_case_b.md"
    ).read_text(encoding="utf-8")
    for svg_name in (
        "uncertainty_sensitivity_case_a_spec_accept.svg",
        "uncertainty_sensitivity_case_b_retention.svg",
        "uncertainty_sensitivity_case_b_tile_union.svg",
    ):
        assert "<svg" in (tmp_path / svg_name).read_text(encoding="utf-8")
