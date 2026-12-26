"""Integration tests for Layer 2 Workspace/Model-native constrained DSE orchestrator."""

from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest

from infrarig import Model
from infrarig.analysis.dse import (
    ConstraintSpec,
    ObjectiveSpec,
    export_dse_markdown,
    export_dse_svg,
)
from infrarig.analysis.hybrid_replay import ObservedSlice, TraceWindow, run_hybrid_replay
from infrarig.core.schedulers import HeapScheduler
from infrarig.library import Workspace, blocks
from infrarig.library.dse import (
    DesignAxis,
    DesignSpace,
    detect_bottleneck_shifts,
    extract_bottleneck,
    run_workspace_dse,
)


def _build_cmd_ring_workspace(
    params: dict,
    scenario: dict,
) -> Workspace:
    """Build a real standard-block Workspace with command_ring_buffer@1 -> gemm_op@1."""
    w = Workspace(
        metadata={
            "scenario": scenario.get("name", "default"),
            "chunk_tokens": params["chunk_tokens"],
            "queue_depth": params["queue_depth"],
            "sync_blocking": params.get("sync_blocking", False),
        }
    )
    compute = w.flow("compute", capacity=scenario["compute_cap"], unit="FLOP/ns")
    memory = w.flow("memory", capacity=scenario["memory_cap"], unit="B/ns")
    kv_pool = w.pool("kv_pool", capacity=64, unit="page")
    cmd_ring = w.pool("cmd_ring", capacity=params["queue_depth"], unit="slot")

    sched = w.add(
        "sched",
        blocks.serving_batcher(
            kv_pool,
            max_num_batched_tokens=params["chunk_tokens"],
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
            segments_per_prefill=params.get("segments_per_prefill", 4),
            segments_per_decode=1,
            sync_blocking=params.get("sync_blocking", False),
            sched_fixed_ns=scenario.get("sched_fixed_ns", 1_000),
            prep_fixed_ns=scenario.get("prep_fixed_ns", 400),
            post_fixed_ns=scenario.get("post_fixed_ns", 200),
            kernels_per_step=4,
            eager_per_kernel_ns=scenario.get("eager_per_kernel_ns", 100),
            graph_max_seqs=2,
            graph_replay_ns=50,
            graph_prefill=False,
        ),
    )
    gemm = w.add(
        "seg_gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=1,
            in_features=2048,
            out_features=4096,
            matrices=2,
        ),
    )
    fin = w.add("seg_finish", blocks.step_finish(branches=1))
    client = w.add("client", blocks.request_source())

    w.connect(client["send"], sched["arrive"])
    w.connect(sched["completed"], client["done"])
    w.connect(sched["dispatch"], ring["work"])
    w.connect(ring["issue"], gemm["work"])
    w.connect(gemm["next"], fin["work"])
    w.connect(fin["done"], ring["segment_done"])
    w.connect(ring["done"], sched["step_done"])

    w.send(0, client["arrive"], ["r0", scenario.get("prompt_tokens", 256), 2, "", 64, 0])
    return w


def _extract_cmd_ring_metrics(
    artifacts: dict,
    params: dict,
    scenario: dict,
) -> tuple[dict[str, float | Fraction], dict[str, object]]:
    report = artifacts["report"]
    ring_rep = report["actor_reports"]["ring"]
    end_ns = Fraction(report["simulation_end_ns"])
    exposed_host_ns = Fraction(ring_rep["exposed_host_ns"])
    peak_ring = int(ring_rep["peak_ring_occupancy"])
    sync_wait = Fraction(ring_rep["sync_wait_ns"])
    ring_bp = Fraction(ring_rep["ring_backpressure_ns"])
    return (
        {
            "makespan_ns": end_ns,
            "exposed_host_ns": exposed_host_ns,
        },
        {
            "peak_ring_occupancy": peak_ring,
            "sync_wait_ns": sync_wait,
            "ring_backpressure_ns": ring_bp,
        },
    )


def test_design_space_grid_where_prune_and_deterministic_samplers():
    axes = [
        DesignAxis("chunk_tokens", (128, 256, 512), unit="tok"),
        DesignAxis("queue_depth", (1, 2, 4), unit="slot"),
    ]
    space_grid = DesignSpace(
        axes,
        where=lambda p: not (p["chunk_tokens"] == 512 and p["queue_depth"] == 4),
        sampler="grid",
    )
    cands, pruned = space_grid.materialize()
    assert pruned == 1
    assert len(cands) == 8
    assert cands[0][1] == {"chunk_tokens": 128, "queue_depth": 1}
    assert cands[-1][1] == {"chunk_tokens": 512, "queue_depth": 2}
    # All IDs are unique strings.
    assert len({cid for cid, _ in cands}) == len(cands)

    # Deterministic LHS sampler.
    lhs_a = DesignSpace(axes, sampler="lhs", max_samples=5, seed=42).materialize()
    lhs_b = DesignSpace(axes, sampler="lhs", max_samples=5, seed=42).materialize()
    assert lhs_a == lhs_b
    assert len(lhs_a[0]) >= 1 and len(lhs_a[0]) <= 5

    # Continuous axis with LHS bounds.
    cont_axes = [
        DesignAxis("alpha", continuous_bounds=(0.1, 0.9), unit="ratio"),
        DesignAxis("depth", (1, 2, 4), unit="slot"),
    ]
    cont_a = DesignSpace(cont_axes, sampler="lhs", max_samples=4, seed=7).materialize()
    cont_b = DesignSpace(cont_axes, sampler="lhs", max_samples=4, seed=7).materialize()
    assert cont_a == cont_b
    assert len(cont_a[0]) == 4
    for _, params in cont_a[0]:
        assert 0.1 <= params["alpha"] <= 0.9
        assert params["depth"] in (1, 2, 4)

    # Deterministic seeded sampler with static pruning.
    seed_a = DesignSpace(
        axes,
        where=lambda p: p["queue_depth"] >= 2,
        sampler="seeded",
        max_samples=4,
        seed=123,
    ).materialize()
    seed_b = DesignSpace(
        axes,
        where=lambda p: p["queue_depth"] >= 2,
        sampler="seeded",
        max_samples=4,
        seed=123,
    ).materialize()
    assert seed_a == seed_b
    assert len(seed_a[0]) == 4
    assert all(p["queue_depth"] >= 2 for _, p in seed_a[0])


def test_run_workspace_dse_native_compilation_and_schema_v1_report():
    space = DesignSpace(
        [
            DesignAxis("chunk_tokens", (256,), unit="tok"),
            DesignAxis("queue_depth", (1, 2), unit="slot"),
            DesignAxis("sync_blocking", (True, False), unit="bool"),
        ]
    )
    scenarios = {
        "fast_compute": {
            "name": "fast_compute",
            "compute_cap": 209_500,
            "memory_cap": 1_792,
            "prompt_tokens": 256,
        },
        "mem_bound": {
            "name": "mem_bound",
            "compute_cap": 400_000,
            "memory_cap": 640,
            "prompt_tokens": 256,
        },
    }
    objectives = [
        ObjectiveSpec("makespan_ns", "lower", "ns", "end_to_end", tie_fraction=0.01),
        ObjectiveSpec("exposed_host_ns", "lower", "ns", "host_ring", tie_fraction=0.01),
    ]
    constraints = [
        ConstraintSpec("peak_ring_occupancy", "<=", 2, "slot", hard=True),
    ]

    rep1 = run_workspace_dse(
        space,
        _build_cmd_ring_workspace,
        _extract_cmd_ring_metrics,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=2,
        tie_fraction=0.01,
    )
    rep2 = run_workspace_dse(
        space,
        _build_cmd_ring_workspace,
        _extract_cmd_ring_metrics,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=2,
        tie_fraction=0.01,
    )

    expected_keys = {
        "schema",
        "space_digest",
        "evidence_mode",
        "objectives",
        "constraints",
        "candidates",
        "scenarios",
        "evaluations",
        "pareto_by_scenario",
        "unanimous_exclusions",
        "consensus_choice",
        "abstention_reason",
        "shortlist",
        "reversal_boundaries",
        "bottleneck_shifts",
        "cost_accounting",
        "simpy_parity",
    }
    assert expected_keys <= rep1.keys()
    assert rep1["schema"] == 1
    assert rep1["space_digest"] == rep2["space_digest"]
    assert rep1["evidence_mode"] == "workspace_des"
    assert len(rep1["candidates"]) == 4
    assert len(rep1["evaluations"]) == 8

    # Strict JSON serializability without NaN/Inf.
    encoded = json.dumps(rep1, sort_keys=True, allow_nan=False)
    assert json.loads(encoded)["schema"] == 1

    # Bottleneck extraction and wait-mode shift between sync_blocking=True vs False.
    for ev in rep1["evaluations"]:
        bn = ev["bottleneck"]
        assert isinstance(bn, dict)
        assert bn["primary_scope"] is not None
        assert "wait_mode" in bn
        assert "wait_share" in bn
        assert math.isfinite(bn["wait_share"])

    assert rep1["bottleneck_shifts"], "expected host_sync_wait -> ring_backpressure shift"
    wait_modes_seen = {(s.get("from_wait_mode"), s.get("to_wait_mode")) for s in rep1["bottleneck_shifts"]}
    assert ("host_sync_wait", "ring_backpressure") in wait_modes_seen or (
        "ring_backpressure",
        "host_sync_wait",
    ) in wait_modes_seen

    # Direct unit test on detect_bottleneck_shifts & extract_bottleneck.
    sample_bn = extract_bottleneck(
        {
            "report": {
                "simulation_end_ns": 1000,
                "global": {"busy_ns": 900, "sum_ns": 900, "overlap_ns": 0},
                "by_scope": {
                    "compute": {"busy_ns": 600, "sum_ns": 600, "overlap_ns": 0},
                    "spill": {"busy_ns": 300, "sum_ns": 300, "overlap_ns": 0},
                },
                "actor_reports": {"ring": {"sync_wait_ns": 0, "ring_backpressure_ns": 250, "peak_residents": 3}},
            }
        }
    )
    assert sample_bn["primary_scope"] == "compute"
    assert sample_bn["ring_backpressure_ns"] == 250.0
    assert sample_bn["peak_residents"] == 3
    shifts = detect_bottleneck_shifts(
        [
            {"candidate_id": "a", "scenario_id": "s0", "bottleneck": {"id": "compute", "primary_scope": "compute"}},
            {"candidate_id": "b", "scenario_id": "s0", "bottleneck": {"id": "spill", "primary_scope": "spill"}},
        ],
        reference_id="a",
    )
    assert len(shifts) == 1
    assert shifts[0]["from"] == "compute" and shifts[0]["to"] == "spill"


def test_cache_isolation_and_conservative_coarse_pruning():
    # Two distinct parameter axes (`label`) compile to identical Model JSON.
    space_dup = DesignSpace(
        [
            DesignAxis("label", ("alias_a", "alias_b")),
            DesignAxis("queue_depth", (2,)),
        ]
    )

    def build_identical(params: dict, scenario: dict) -> Workspace:
        # Deliberately ignore `label` so both compile to the exact same sha256.
        return _build_cmd_ring_workspace(
            {"chunk_tokens": 256, "queue_depth": params["queue_depth"], "sync_blocking": False},
            scenario,
        )

    rep_dup = run_workspace_dse(
        space_dup,
        build_identical,
        _extract_cmd_ring_metrics,
        scenarios={"s0": {"name": "s0", "compute_cap": 209_500, "memory_cap": 1_792}},
        objectives=[ObjectiveSpec("makespan_ns", "lower", "ns", "e2e")],
    )
    assert rep_dup["cost_accounting"]["cache_hits"] == 1
    assert rep_dup["cost_accounting"]["exact_runs"] == 1
    assert len(rep_dup["evaluations"]) == 2
    ev0, ev1 = rep_dup["evaluations"]
    assert ev0["model_sha256"] == ev1["model_sha256"]
    assert ev0["candidate_id"] != ev1["candidate_id"]
    assert ev0["params"]["label"] != ev1["params"]["label"]

    # Conservative Stage-1 coarse pruning test:
    #   best:  coarse_cost=100, feasible
    #   near:  coarse_cost=108, feasible  (within 10% coarse_margin -> MUST KEEP)
    #   unk:   coarse_cost=500, unknown   (unknown feasibility -> MUST KEEP)
    #   dom:   coarse_cost=200, feasible  (strictly dominated beyond 10% -> MUST PRUNE)
    space_coarse = DesignSpace([DesignAxis("tag", ("best", "near", "unk", "dom"))])
    exact_called: list[str] = []

    def build_tagged(params: dict, scenario: dict) -> Workspace:
        exact_called.append(params["tag"])
        return _build_cmd_ring_workspace(
            {"chunk_tokens": 256, "queue_depth": 2, "sync_blocking": params["tag"] == "dom"},
            scenario,
        )

    coarse_table = {
        "best": ({"makespan_ns": 100.0}, {"cap_ok": True}),
        "near": ({"makespan_ns": 108.0}, {"cap_ok": True}),
        "unk": ({"makespan_ns": 500.0}, {"cap_ok": None}),
        "dom": ({"makespan_ns": 200.0}, {"cap_ok": True}),
    }

    rep_coarse = run_workspace_dse(
        space_coarse,
        build_tagged,
        lambda art, p, s: ({"makespan_ns": coarse_table[p["tag"]][0]["makespan_ns"]}, {"cap_ok": True}),
        scenarios={"s0": {"name": "s0", "compute_cap": 209_500, "memory_cap": 1_792}},
        objectives=[ObjectiveSpec("makespan_ns", "lower", "ns", "e2e")],
        constraints=[ConstraintSpec("cap_ok", "==", True, hard=True)],
        coarse_builder=lambda p, s: coarse_table[p["tag"]],
        coarse_margin=0.10,
    )
    assert "dom" not in exact_called
    assert {"best", "near", "unk"} == set(exact_called)
    assert rep_coarse["cost_accounting"]["coarse_pruned"] == 1
    assert rep_coarse["cost_accounting"]["coarse_wall_s"] >= 0.0
    assert rep_coarse["cost_accounting"]["exact_wall_s"] >= 0.0
    surviving_tags = {c["params"]["tag"] for c in rep_coarse["candidates"]}
    assert surviving_tags == {"best", "near", "unk"}


def test_simpy_dual_backend_parity_and_v02b_hybrid_replay_hook():
    pytest.importorskip("simpy")
    space = DesignSpace(
        [
            DesignAxis("chunk_tokens", (256,), unit="tok"),
            DesignAxis("queue_depth", (1, 2), unit="slot"),
            DesignAxis("sync_blocking", (False,), unit="bool"),
        ]
    )
    rep_parity = run_workspace_dse(
        space,
        _build_cmd_ring_workspace,
        _extract_cmd_ring_metrics,
        scenarios={"s0": {"name": "s0", "compute_cap": 209_500, "memory_cap": 1_792}},
        objectives=[ObjectiveSpec("makespan_ns", "lower", "ns", "e2e")],
        verify_simpy_sample=2,
        scheduler=HeapScheduler,
    )
    parity = rep_parity["simpy_parity"]
    assert parity["status"] == "passed"
    assert parity["checked"] == 2
    assert parity["mismatches"] == []
    assert rep_parity["cost_accounting"]["simpy_parity_status"] == "passed"

    # Custom replay_fn backed by infrarig.analysis.hybrid_replay.run_hybrid_replay.
    window = TraceWindow(
        name="demo_window",
        slices=(
            ObservedSlice(step_id=0, scope="prefill", start_ns=0, end_ns=1_000_000, kind="gpu_kernel"),
            ObservedSlice(step_id=0, scope="decode", start_ns=1_000_000, end_ns=1_400_000, kind="gpu_kernel"),
        ),
    )

    def build_hybrid_stub(params: dict, scenario: dict) -> Model:
        return Model(
            {
                "version": 1,
                "metadata": {"prefill_ns": params["prefill_ns"], "scale": scenario["scale"]},
                "resources": {},
                "costs": {},
                "components": {},
                "links": [],
                "inputs": [],
            }
        )

    def hybrid_replay_hook(model: Model) -> dict:
        meta = model.document["metadata"]
        rep_ns = int(meta["prefill_ns"] * meta["scale"])
        return run_hybrid_replay(window, replacements={"prefill": rep_ns})

    rep_hybrid = run_workspace_dse(
        DesignSpace([DesignAxis("prefill_ns", (800_000, 1_200_000), unit="ns")]),
        build_hybrid_stub,
        lambda art, p, s: ({"total_ns": Fraction(art["total_ns"])}, {}),
        scenarios={"nominal": {"scale": 1}, "slow": {"scale": 2}},
        objectives=[ObjectiveSpec("total_ns", "lower", "ns", "hybrid_window")],
        evidence="hybrid_replay",
        replay_fn=hybrid_replay_hook,
    )
    assert rep_hybrid["evidence_mode"] == "hybrid_replay"
    assert all(ev["fidelity"] == "hybrid" for ev in rep_hybrid["evaluations"])
    assert rep_hybrid["shortlist"]["shortlist_ids"] == ["prefill_ns=800000"]
    assert rep_hybrid["evaluations"][0]["bottleneck"]["primary_scope"] in {"prefill", "decode"}


def test_workspace_dse_reversal_scans_and_l1_exports():
    # Two candidates crossing on continuous scenario parameter `load`:
    #   small_chunk: makespan = 100 + 20 * load
    #   large_chunk: makespan = 140 + 4 * load
    # Exact crossover: 100 + 20 * load = 140 + 4 * load -> load = 2.5
    space = DesignSpace([DesignAxis("mode", ("small", "large"))])

    def build_crossover(params: dict, scenario: dict) -> Model:
        load = float(scenario["load"])
        if params["mode"] == "small":
            dur = 100.0 + 20.0 * load
        else:
            dur = 140.0 + 4.0 * load
        return Model(
            {
                "version": 1,
                "metadata": {"mode": params["mode"], "dur_ns": dur, "load": load},
                "resources": {},
                "costs": {},
                "components": {},
                "links": [],
                "inputs": [],
            }
        )

    def fake_replay(model: Model) -> dict:
        meta = model.document["metadata"]
        dur = meta["dur_ns"]
        scope = "small_scope" if meta["mode"] == "small" else "large_scope"
        return {
            "report": {
                "simulation_end_ns": dur,
                "global": {"busy_ns": dur, "sum_ns": dur, "overlap_ns": 0.0},
                "by_scope": {scope: {"busy_ns": dur, "sum_ns": dur, "overlap_ns": 0.0}},
                "actor_reports": {},
            }
        }

    def extract_crossover(art: dict, params: dict, scenario: dict):
        dur = float(art["report"]["simulation_end_ns"])
        return (
            {"makespan_ns": dur, "overhead_ns": 5.0 if params["mode"] == "small" else 15.0},
            {"within_budget": dur <= 220.0},
        )

    rep = run_workspace_dse(
        space,
        build_crossover,
        extract_crossover,
        scenarios={"low": {"load": 1.0}, "high": {"load": 5.0}},
        objectives=[
            ObjectiveSpec("makespan_ns", "lower", "ns", "e2e"),
            ObjectiveSpec("overhead_ns", "lower", "ns", "host"),
        ],
        constraints=[ConstraintSpec("within_budget", "==", True, hard=True)],
        budget_k=2,
        replay_fn=fake_replay,
        reversal_scans=[
            {
                "param": "load",
                "lo": 0.0,
                "hi": 5.0,
                "nominal": 2.0,
                "grid_points": 6,
                "tol": 1e-2,
                "max_iters": 16,
                "scenario_id": "low",
            }
        ],
    )

    assert len(rep["reversal_boundaries"]) == 1
    scan = rep["reversal_boundaries"][0]
    assert len(scan["ranking_reversals"]) == 1
    rev = scan["ranking_reversals"][0]
    assert rev["left_winner"] == "mode=small"
    assert rev["right_winner"] == "mode=large"
    assert abs(rev["threshold"] - 2.5) <= 0.02
    assert any(s.get("kind") == "reversal_shift" for s in rep["bottleneck_shifts"])

    md = export_dse_markdown(rep)
    assert "# InfraRig Constrained DSE Report" in md
    assert "## Pareto Frontier" in md
    assert "## Consensus & Shortlist" in md
    assert "## Reversal Boundaries & Phase Diagrams" in md
    assert "## Bottleneck Shifts" in md
    assert "## Cost Accounting" in md

    svg_pareto = export_dse_svg(rep, mode="pareto")
    svg_b1d = export_dse_svg(rep, mode="boundary1d")
    assert svg_pareto.lstrip().startswith("<svg") and svg_pareto.rstrip().endswith("</svg>")
    assert svg_b1d.lstrip().startswith("<svg") and svg_b1d.rstrip().endswith("</svg>")


def test_extract_bottleneck_multistage_dict_and_overlap():
    artifacts = {
        "report": {
            "simulation_end_ns": 1000,
            "global": {
                "busy_ns": {"compute": 600, "transfer": 400},
                "sum_ns": {"compute": 700, "transfer": 450},
                "overlap_ns": 250,
            },
            "by_scope": {
                "gpu0": {
                    "busy_ns": {"compute": 600, "transfer": 400},
                    "sum_ns": {"compute": 700, "transfer": 450},
                    "overlap_ns": 250,
                },
                "cpu0": {
                    "busy_ns": {"prepare": 100},
                    "sum_ns": {"prepare": 100},
                    "overlap_ns": 0,
                },
            },
            "actor_reports": {},
        }
    }
    bn = extract_bottleneck(artifacts)
    assert bn["primary_scope"] == "gpu0"
    assert bn["primary_scope_busy_ns"] == 750.0
    assert bn["primary_scope_sum_ns"] == 1150.0
    assert bn["dominant_stage"] == "compute"
    assert bn["stage_busy_ns"] == {"compute": 600.0, "transfer": 400.0}
    assert bn["global_busy_ns"] == 750.0
    assert bn["global_sum_ns"] == 1150.0
    assert bn["global_overlap_ns"] == 250.0

    # Deterministic tie-breaking: lexicographically smallest stage name wins.
    tie_bn = extract_bottleneck(
        {
            "report": {
                "simulation_end_ns": 500,
                "global": {"busy_ns": {"zeta": 200, "alpha": 200}, "sum_ns": {"zeta": 200, "alpha": 200}, "overlap_ns": 500},
                "by_scope": {
                    "s0": {
                        "busy_ns": {"zeta": 200, "alpha": 200},
                        "sum_ns": {"zeta": 200, "alpha": 200},
                        "overlap_ns": 500,
                    }
                },
                "actor_reports": {},
            }
        }
    )
    assert tie_bn["dominant_stage"] == "alpha"
    # Overlap cannot reduce busy below max single-stage duration (M = 200).
    assert tie_bn["primary_scope_busy_ns"] == 200.0
    assert tie_bn["global_busy_ns"] == 200.0


def test_extract_bottleneck_v3_burst_replay():
    from pathlib import Path
    from infrarig.library.runner import replay_with_artifacts

    model_path = Path(__file__).resolve().parents[2] / "experiments" / "qwen" / "data" / "v3_burst.json"
    if not model_path.exists():
        pytest.skip("experiments/qwen/data/v3_burst.json not present")

    doc = json.loads(model_path.read_text(encoding="utf-8"))
    model = Model(doc)
    artifacts = replay_with_artifacts(model)
    bn = extract_bottleneck(artifacts)

    assert bn["primary_scope"] is not None
    assert bn["primary_scope_busy_ns"] > 0.0
    assert bn["primary_scope_sum_ns"] > 0.0
    assert bn["dominant_stage"] is not None
    assert isinstance(bn["stage_busy_ns"], dict)
    assert bn["stage_busy_ns"][bn["dominant_stage"]] > 0.0
    assert bn["global_busy_ns"] > 0.0
    assert bn["global_sum_ns"] > 0.0


def test_extract_bottleneck_legacy_scalar_compat():
    artifacts = {
        "report": {
            "simulation_end_ns": 1000,
            "global": {"busy_ns": 900, "sum_ns": 950, "overlap_ns": 50},
            "by_scope": {
                "compute": {"busy_ns": 600, "sum_ns": 650, "overlap_ns": 20},
                "spill": {"busy_ns": 300, "sum_ns": 300, "overlap_ns": 0},
            },
            "actor_reports": {"ring": {"sync_wait_ns": 0, "ring_backpressure_ns": 250, "peak_residents": 3}},
        }
    }
    bn = extract_bottleneck(artifacts)
    assert bn["id"] == "compute:ring_backpressure"
    assert bn["scope"] == "compute"
    assert bn["primary_scope"] == "compute"
    assert bn["primary_scope_busy_ns"] == 600.0
    assert bn["primary_scope_sum_ns"] == 650.0
    assert bn["global_busy_ns"] == 900.0
    assert bn["global_sum_ns"] == 950.0
    assert bn["global_overlap_ns"] == 50.0
    assert bn["dominant_stage"] is None
    assert bn["stage_busy_ns"] == {}
    assert bn["ring_backpressure_ns"] == 250.0
    assert bn["peak_residents"] == 3
