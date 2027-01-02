"""Standalone copyable InfraRig v0.3A constrained DSE example.

Mathematical Model:
    Evaluates a 2D serving configuration space over ``chunk_size`` in
    ``{1024, 2048, 4096, 8192}`` tokens and ``cmd_ring_depth`` in
    ``{1, 2, 4, 8}`` ring slots with static feasibility pruning
    ``chunk_size * cmd_ring_depth <= 32768``. Each surviving candidate is
    compiled into a Schema v1 ``Workspace`` composed from standard catalog
    blocks (``request_source@1``, ``serving_batcher@1`` with
    ``allow_mixed_batch=False``, ``command_ring_buffer@1``, ``gemm_op@1``, and
    ``step_finish@1``) serving three cold-prefix requests
    ``[4096, 6144, 8192]`` with ``admission_cap=2`` and ``output_tokens=2``.

    Host submission mode switches naturally with ring depth: ``depth == 1``
    runs synchronous blocking barriers (``sync_blocking=True``, exposing
    ``host_sync_wait``), whereas ``depth >= 2`` pipelines segments
    asynchronously across ``effective_ring = min(depth, max(2, segments))``
    slots (exposing ``ring_backpressure`` or full overlap). Redundant slots
    beyond ``max(2, segments)`` compile to identical canonical ``Model`` JSON
    and automatically hit the ``model_sha256`` memoization cache.

    Scenario sensitivity sweeps VRAM spill pressure via a headroom-gated
    memory-bandwidth degradation factor inspired by SimGrid overflow models:

        spill_ratio = max(0, (chunk_size - vram_headroom_tokens) / chunk_size)
        eff_mem_cap = max(min_mem_cap, base_mem_cap / (1 + spill_penalty * spill_ratio))

    The ``memory`` flow also declares ``ResourcePolicy(sharing="nonlinear")``.
    Stage-1 ``coarse_builder`` estimates step compute plus fixed host launch
    overhead to conservatively prune strictly dominated points beyond
    ``coarse_margin=0.10`` before Stage-2 exact DES replay. Stage-4 performs a
    continuous 1D ``reversal_scans`` bisection over ``vram_headroom_tokens`` to
    pinpoint ranking reversals and feasibility cliffs.

Reference(s):
    - docs/zh/CONSTRAINED_DSE.md (Sections 3–5)
    - docs/en/CONSTRAINED_DSE.md (Sections 3–5)
    - infrarig/library/dse.py (Layer 2 Workspace-native DSE orchestrator)
    - infrarig/analysis/dse.py (Layer 1 Pareto, shortlist & boundary kernel)
    - SimGrid NONLINEAR resource policy & overflow degradation intuition

Applicability:
    Standalone stdlib-only copyable example runnable via
    ``python -m examples.constrained_dse [--save-json PATH] [--save-svg PATH]``.
    Optional ``simpy==4.1.2`` enables ``HeapScheduler == SimPyScheduler``
    dual-backend parity verification on shortlisted models.

Simplifications & Omissions:
    - Uses synthetic compute/memory rates and a stylized headroom-gated spill
      divisor solely to demonstrate causal trade-offs, ranking reversals, and
      bottleneck shifts; parameters are not calibrated to a specific SKU.
    - ``gemm_op@1`` substitutes for a full Transformer layer stack inside the
      command-ring step pipeline; real serving studies replace this stage with
      full operator graphs or ``v0.2B`` hybrid replay traces.
    - Scenario spread (``no_spill``, ``moderate_spill``, ``heavy_spill``) is a
      deterministic sensitivity envelope, not a statistical confidence interval.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig.analysis.dse import (
    ConstraintSpec,
    ObjectiveSpec,
    export_dse_markdown,
    export_dse_svg,
)
from infrarig.library import Workspace, blocks
from infrarig.library.dse import DesignAxis, DesignSpace, run_workspace_dse

_REQUEST_PROMPTS = (4096, 6144, 8192)
_OUTPUT_TOKENS = 2
_ADMISSION_CAP = 2
_BASE_COMPUTE_CAP = 1_000_000  # FLOP/ns (1 PFLOP/s class FP8/FP4 proxy)
_BASE_MEMORY_CAP = 1_800  # B/ns (HBM3e class proxy)
_MIN_MEMORY_CAP = 45  # B/ns (PCIe Gen5 spill floor proxy)
_TOTAL_LAYERS = 16
_IN_FEATURES = 2048
_OUT_FEATURES = 4096
_MATRICES = 2
_SCHED_FIXED_NS = 1_500_000
_PREP_FIXED_NS = 600_000
_POST_FIXED_NS = 400_000
_KERNELS_PER_STEP = 16
_EAGER_PER_KERNEL_NS = 60_000
_GRAPH_REPLAY_NS = 20_000
_HOST_STEP_NS = (
    _SCHED_FIXED_NS + _PREP_FIXED_NS + _POST_FIXED_NS + _KERNELS_PER_STEP * _EAGER_PER_KERNEL_NS
)
_EXPOSED_WAIT_LIMIT_MS = 35.0


def _effective_memory_cap(chunk_size: int, scenario: dict[str, Any]) -> int:
    headroom = float(scenario["vram_headroom_tokens"])
    penalty = float(scenario["spill_penalty"])
    if penalty <= 0.0 or chunk_size <= headroom:
        return _BASE_MEMORY_CAP
    spill_ratio = max(0.0, (float(chunk_size) - headroom) / float(chunk_size))
    degraded = float(_BASE_MEMORY_CAP) / (1.0 + penalty * spill_ratio)
    return max(_MIN_MEMORY_CAP, int(round(degraded)))


def _segments_for_chunk(chunk_size: int) -> int:
    return max(1, chunk_size // 1024)


def _effective_ring_depth(chunk_size: int, cmd_ring_depth: int) -> int:
    # Slots above max(2, segments_per_prefill) never become occupied simultaneously;
    # clamping here exposes canonical model_sha256 reuse across redundant depths.
    return min(cmd_ring_depth, max(2, _segments_for_chunk(chunk_size)))


def _build_serving_workspace(params: dict[str, Any], scenario: dict[str, Any]) -> Workspace:
    """Build a Workspace serving graph for one ``(chunk_size, cmd_ring_depth)`` point."""
    chunk_size = int(params["chunk_size"])
    raw_depth = int(params["cmd_ring_depth"])
    eff_depth = _effective_ring_depth(chunk_size, raw_depth)
    segments = _segments_for_chunk(chunk_size)
    sync_blocking = raw_depth == 1
    eff_mem_cap = _effective_memory_cap(chunk_size, scenario)

    w = Workspace(
        metadata={
            "scenario": scenario["name"],
            "chunk_size": chunk_size,
            "effective_ring_depth": eff_depth,
            "sync_blocking": sync_blocking,
            "effective_memory_cap": eff_mem_cap,
        }
    )
    compute = w.flow("compute", capacity=_BASE_COMPUTE_CAP, unit="FLOP/ns")
    memory = w.flow(
        "memory",
        capacity=eff_mem_cap,
        unit="B/ns",
        sharing="nonlinear",
        concurrency_curve=((1, 1), (2, "9/10"), (4, "4/5")),
    )
    kv_pool = w.pool("kv_pool", capacity=2048, unit="page")
    cmd_ring = w.pool("cmd_ring", capacity=eff_depth, unit="slot")

    sched = w.add(
        "sched",
        blocks.serving_batcher(
            kv_pool,
            max_num_batched_tokens=chunk_size,
            max_num_seqs=_ADMISSION_CAP,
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
            segments_per_prefill=segments,
            segments_per_decode=1,
            sync_blocking=sync_blocking,
            sched_fixed_ns=_SCHED_FIXED_NS,
            prep_fixed_ns=_PREP_FIXED_NS,
            post_fixed_ns=_POST_FIXED_NS,
            kernels_per_step=_KERNELS_PER_STEP,
            eager_per_kernel_ns=_EAGER_PER_KERNEL_NS,
            graph_max_seqs=_ADMISSION_CAP,
            graph_replay_ns=_GRAPH_REPLAY_NS,
            graph_prefill=False,
        ),
    )
    layers_per_segment = _TOTAL_LAYERS // segments
    gemm = w.add(
        "seg_gemm",
        blocks.gemm_op(
            compute,
            memory,
            layers=layers_per_segment,
            in_features=_IN_FEATURES,
            out_features=_OUT_FEATURES,
            matrices=_MATRICES,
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

    for idx, prompt_toks in enumerate(_REQUEST_PROMPTS):
        w.send(0, client["arrive"], [f"r{idx}", prompt_toks, _OUTPUT_TOKENS, "", 64, 0])
    return w


def _coarse_serving_estimate(
    params: dict[str, Any], scenario: dict[str, Any]
) -> tuple[dict[str, float], dict[str, float]]:
    """Fast analytical Stage-1 bound mirroring step counts, host term, and spill divisor."""
    chunk_size = int(params["chunk_size"])
    raw_depth = int(params["cmd_ring_depth"])
    eff_mem_cap = float(_effective_memory_cap(chunk_size, scenario))
    prefill_steps = sum(math.ceil(p / chunk_size) for p in _REQUEST_PROMPTS)
    # Two-sequence decode runs across at least output_tokens steps.
    decode_steps = _OUTPUT_TOKENS * 2
    total_tokens = float(sum(_REQUEST_PROMPTS))
    weight_bytes = float(_TOTAL_LAYERS * _MATRICES * _IN_FEATURES * _OUT_FEATURES * 2)
    step_compute_ns = max(
        (2.0 * total_tokens * _TOTAL_LAYERS * _MATRICES * _IN_FEATURES * _OUT_FEATURES)
        / float(_BASE_COMPUTE_CAP),
        prefill_steps * weight_bytes / eff_mem_cap,
    )
    step_compute_ns += decode_steps * max(
        (2.0 * _TOTAL_LAYERS * _MATRICES * _IN_FEATURES * _OUT_FEATURES) / float(_BASE_COMPUTE_CAP),
        weight_bytes / eff_mem_cap,
    )
    host_total_ns = prefill_steps * float(_HOST_STEP_NS) + decode_steps * float(
        _SCHED_FIXED_NS + _PREP_FIXED_NS + _POST_FIXED_NS + _GRAPH_REPLAY_NS
    )
    sync_penalty_ns = 0.0
    if raw_depth == 1:
        sync_penalty_ns = prefill_steps * 0.5 * float(_HOST_STEP_NS)
    makespan_ms = (step_compute_ns + host_total_ns + sync_penalty_ns) / 1e6
    throughput_rps = (len(_REQUEST_PROMPTS) * 1000.0) / makespan_ms
    exposed_wait_ms = (host_total_ns * 0.25 + sync_penalty_ns) / 1e6
    return (
        {
            "makespan_ms": makespan_ms,
            "throughput_rps": throughput_rps,
        },
        {
            "exposed_wait_ms": exposed_wait_ms,
        },
    )


def _extract_serving_metrics(
    artifacts: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, Any]]:
    del params, scenario
    report = artifacts["report"]
    ring_rep = report["actor_reports"]["ring"]
    end_ns = Fraction(report["simulation_end_ns"])
    makespan_ms = end_ns / Fraction(1_000_000)
    throughput_rps = Fraction(len(_REQUEST_PROMPTS) * 1_000_000_000) / end_ns
    exposed_host_ms = Fraction(ring_rep["exposed_host_ns"]) / Fraction(1_000_000)
    sync_wait_ms = Fraction(ring_rep["sync_wait_ns"]) / Fraction(1_000_000)
    ring_bp_ms = Fraction(ring_rep["ring_backpressure_ns"]) / Fraction(1_000_000)
    exposed_wait_ms = exposed_host_ms
    return (
        {
            "makespan_ms": makespan_ms,
            "throughput_rps": throughput_rps,
        },
        {
            "exposed_wait_ms": exposed_wait_ms,
            "sync_wait_ms": sync_wait_ms,
            "ring_backpressure_ms": ring_bp_ms,
            "peak_ring_occupancy": int(ring_rep["peak_ring_occupancy"]),
        },
    )


def build_serving_dse_demo(*, verify_simpy_sample: int = 2) -> dict[str, Any]:
    """Run the standalone 2D serving DSE demo and return its ``schema: 1`` report."""
    space = DesignSpace(
        axes=[
            DesignAxis("chunk_size", (1024, 2048, 4096, 8192), unit="tok"),
            DesignAxis("cmd_ring_depth", (1, 2, 4, 8), unit="slot"),
        ],
        where=lambda p: p["chunk_size"] * p["cmd_ring_depth"] <= 32_768,
        sampler="grid",
        reference_id="chunk_size=1024_cmd_ring_depth=1",
    )
    scenarios = {
        "no_spill": {
            "name": "no_spill",
            "vram_headroom_tokens": 12_288.0,
            "spill_penalty": 0.0,
        },
        "moderate_spill": {
            "name": "moderate_spill",
            "vram_headroom_tokens": 4_096.0,
            "spill_penalty": 60.0,
        },
        "heavy_spill": {
            "name": "heavy_spill",
            "vram_headroom_tokens": 2_048.0,
            "spill_penalty": 80.0,
        },
    }
    objectives = [
        ObjectiveSpec("makespan_ms", "lower", "ms", "end_to_end", tie_fraction=0.03),
        ObjectiveSpec("throughput_rps", "higher", "req/s", "end_to_end", tie_fraction=0.03),
    ]
    constraints = [
        ConstraintSpec("exposed_wait_ms", "<=", _EXPOSED_WAIT_LIMIT_MS, "ms", hard=True),
    ]
    reversal_scans = [
        {
            "param": "vram_headroom_tokens",
            "lo": 1_536.0,
            "hi": 9_216.0,
            "nominal": 4_096.0,
            "scenario_id": "heavy_spill",
            "candidate_ids": [
                "chunk_size=2048_cmd_ring_depth=4",
                "chunk_size=4096_cmd_ring_depth=4",
                "chunk_size=8192_cmd_ring_depth=4",
            ],
            "grid_points": 13,
            "tol": 16.0,
            "max_iters": 14,
            "tie_fraction": 0.0,
            "primary_objective": "makespan_ms",
        }
    ]
    report = run_workspace_dse(
        space,
        _build_serving_workspace,
        _extract_serving_metrics,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=2,
        tie_fraction=0.03,
        primary_objective="makespan_ms",
        coarse_builder=_coarse_serving_estimate,
        coarse_margin=0.10,
        verify_simpy_sample=verify_simpy_sample,
        evidence="workspace_des",
        reversal_scans=reversal_scans,
    )
    # Validate strict JSON compliance before returning.
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the standalone InfraRig v0.3A constrained DSE example."
    )
    parser.add_argument(
        "--verify-simpy-sample",
        type=int,
        default=2,
        help="Number of shortlisted models to cross-check on SimPyScheduler (default: 2).",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional output path for the replayable schema: 1 JSON report.",
    )
    parser.add_argument(
        "--save-svg",
        type=Path,
        default=None,
        help="Optional output path for the standalone L1 Pareto SVG chart.",
    )
    args = parser.parse_args(argv)

    report = build_serving_dse_demo(verify_simpy_sample=args.verify_simpy_sample)
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.save_svg is not None:
        args.save_svg.parent.mkdir(parents=True, exist_ok=True)
        svg_text = export_dse_svg(
            report,
            x_objective="makespan_ms",
            y_objective="throughput_rps",
            mode="pareto",
        )
        args.save_svg.write_text(svg_text, encoding="utf-8")

    print(export_dse_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
