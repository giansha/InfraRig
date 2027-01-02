<div align="center">

[中文](../zh/DEVELOPMENT.md) | English

</div>

# Code Organization & Extension Conventions

InfraRig uses a flat Python package layout where root `infrarig/` is the sole installable runtime package (runnable from source via `python -m infrarig`). Wheel builds include only `infrarig` and its subpackages; offline experiments, data slices, examples, and tests stay in the source repository.

## Code Ownership by Directory

| Path | Responsibility | Constraints |
|---|---|---|
| [infrarig/core](../../infrarig/core) | Virtual clock, event loop, capacity leases, visibility, exact rational flow solver (`Flow.max_rate` capping, `ResourcePolicy` `shared`/`fatpipe`/`nonlinear` policies), schedulers | Depends only on Python stdlib, sibling core modules, and optional SimPy; kernel knows nothing of experiments, serving frameworks, or data files |
| [infrarig/components](../../infrarig/components) | 6 dynamic actor subpackages layered by structural scale (1:1 aligned with `library/blocks/`): `operators/`, `execution/`, `device/`, `comm/`, `cluster/` (cluster control, live KV migration & `xPyD` PD routing; `comm/cluster_control.py` retained as a backward-compatible re-export shim), and `workloads/` (configurable traffic sources and `drivers.py`, re-exporting all 7 sources/drivers) | Mutates shared state solely via Effects; vendor-neutral resource roles (`compute` / `memory`); never imports `infrarig.library`; implementations must include four-section English mathematical docstrings |
| [infrarig/assembly](../../infrarig/assembly) | Type/binding contracts, static validation, Model JSON instantiation, and local subgraph `expand` | `contracts.py` defines schemas, `validation.py` builds the validated plan, `model.py` instantiates snapshots; validation precedes component factory execution |
| [infrarig/analysis](../../infrarig/analysis) | Read-only interval merging, scope statistics, `v0.2B` hybrid trace replay & earliest divergence (`hybrid_replay.py`), historical external-callback helper (`first_trial.py`, frozen for Strata/EvoEngine hash integrity), `v0.3A` pure decision/boundary kernel (`dse.py`; see [CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)), `v0.3B` pure structural diff / hypothesis falsification / VoI probe & review report kernel (`research.py`; see [MIGRATION_AND_REVIEW.md](MIGRATION_AND_REVIEW.md)), `v0.5c` What-If critical-path headroom / causal delta / extrapolation drift & ledger kernel (`whatif.py`; see [WHATIF_SANDBOX.md](WHATIF_SANDBOX.md)), and standard observation exports (Perfetto Trace JSON, hierarchical Mermaid/DOT topology, standalone SVG lanes) | Never reads external framework artifacts, never alters scheduling, never imports `infrarig.library` |
| [infrarig/pipeline](../../infrarig/pipeline) | Built-in bounded staging pipeline registry, policy swapping, and replay | `registry.py` registers blocks, `runner.py` executes & reports; generic assembly and CLI remain decoupled from this single pipeline |
| [infrarig/library](../../infrarig/library) | [Workspace & Catalog](WORKSPACE.md): 6 layered block modules (`blocks/`, 1:1 aligned with `components/`), 3-scale static resource & hardware templates (`hardware/`: `base.py` sub-device primitives, `DeviceSpec` / `NodeSpec`, `devices.py` `GPU`/`NPU`/`TPU`), quant & arch derivation (`quant.py` / `arch.py`), operator microbenchmark store (`calibration.py`), `Workspace` / `@subsystem` compiler & `refine`, `v0.3A` native DSE orchestrator (`dse.py`; see [CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)), `v0.3B`/`v0.5b` research helpers (`research.py`; see [MIGRATION_AND_REVIEW.md](MIGRATION_AND_REVIEW.md) and [CLUSTER_AND_MIGRATION.md](CLUSTER_AND_MIGRATION.md)), and `v0.5c` What-If workspace sandbox runner (`whatif.py`; see [WHATIF_SANDBOX.md](WHATIF_SANDBOX.md)) | Exposes stable composition APIs, extensible `DeviceSpec` / `NodeSpec`, and layered catalog; serving topologies, routing choices, policies, and measured values stay in user code; `blocks/` carries concise English user docstrings cross-referencing underlying component models |
| [infrarig/research](../../infrarig/research) | Machine-readable research CLI for external Coding Agents and engineers (`python -m infrarig.research`: `diff`, `migrate-audit`, `probe-plan`, `render-report`, `headroom`, `whatif-report`) | Pure stdlib `argparse`; coordinates `analysis.{research,whatif}` and `library.{research,whatif}` while keeping hardware JSON vendor-neutral |
| [experiments](../../experiments) | System-specific offline studies, sampling definitions, cost hypotheses, measurement slices, and holdout checks | Uses simulation strictly via public APIs; bulky raw traces stay at the source; offline runs never require GPUs or live servers |
| [examples](../../examples) and [review](../../review) | Standalone copyable user workspace examples, micro-probes, and audit scripts | Never imported implicitly by the runtime package |
| [tests](../../tests) | Layer unit tests, cross-layer acceptance, measurement slice parity | `integration/` tests public contracts, `research/` uses tiny slices or synthetic fixtures only; dependency rules live in [test_boundaries.py](../../tests/test_boundaries.py) |
| [docs](../../docs) | Audience-separated documentation: `zh/` & `en/` (1:1 bilingual user guides, architecture contracts, and dev docs), `research/` (simulator surveys, sufficiency studies & diagnostics), and `archive/` (historical notes) | Keep `README.md` / `README.md` strictly user-facing; keep roadmap milestones and empirical studies in `ROADMAP.md` and `docs/research/` |

## Adding a System

Personal simulation workspaces can live in a standalone Python file outside this repository (see [Workspace Guide](WORKSPACE.md)). To add a reproducible study with observations and scoring to this repo:

1. Create an isolated package under `experiments/<system>/`. Keep `extract.py` strictly read-only for schema checks, unit normalization, and sanitization—preserving source paths, summaries, configs, and timing boundaries into `data/observations.json`.
2. Query `python -m infrarig.library` and `--templates` first, and check [Contributing · Reference Established Simulators](CONTRIBUTING.md#reference-established-simulators) and the [Simulator Source Survey](../research/zh/SIMULATOR_SURVEY.md) for proven structural invariants before inventing ad-hoc heuristics. Assemble topology via `Workspace` and `@subsystem` in `graph.py`; keep experimental runtime behaviors in `model.py` passed via `Workspace(extra=...)` so system-specific parameters, policies, and cache quirks stay out of the core library.
3. Explicitly split calibration, diagnostic, and holdout sets in `study.py`, evaluating predictions and errors separately. Predictions must remain invariant to holdout labels, checking both total latency and timeline breakdowns.
4. Promote shared primitives into `infrarig` only after proving generality across two systems or independent counterexamples. Any core semantic extension requires both an invariant violation and a minimal counterexample.

## Public Entrypoints

Supported public imports are `import infrarig as g`, `infrarig.assembly`, `infrarig.pipeline`, `infrarig.analysis`, `infrarig.library`, plus `python -m infrarig` and installed `infrarig` / `infrarig.library` CLI commands:

| Purpose | Recommended Entrypoint |
|---|---|
| Core kernel & simulation types | `from infrarig import Simulation, HeapScheduler, SimPyScheduler, Flow` |
| Coupled flow-rate solver API | `from infrarig.core.rates import FlowNetwork` |
| Base component machines & caches | `from infrarig.components import SlotCache, StreamQueue, admission, staging, compute` |
| Workspace & layered blocks | `from infrarig.library import Workspace, subsystem, GPU, NPU, TPU, NodeSpec, DType, QuantPolicy, ModelArch, derive_layer_params` and `infrarig.library.blocks` |
| Operator calibration planner & store | `from infrarig.library import CalibrationStore, BenchPlan, build_bench_plan, run_microbench` |
| Hybrid trace replay & divergence (`v0.2B`) | `from infrarig.analysis.hybrid_replay import TraceSpan, HybridSpanOverride, check_trace_clock_domain, run_hybrid_replay, localize_earliest_divergence` |
| Native constrained DSE (Layer 1 kernel & Layer 2 runner) | `from infrarig.analysis.dse import ObjectiveSpec, ConstraintSpec, EvaluationRecord, pareto_frontier, select_shortlist, scan_reversal_boundaries, scan_2d_phase_diagram, export_dse_markdown, export_dse_svg` and `from infrarig.library.dse import DesignAxis, DesignSpace, extract_bottleneck, detect_bottleneck_shifts, run_workspace_dse` |
| Deterministic research toolkit & review CLI (`v0.3B`) | `from infrarig.analysis.research import model_diff, HypothesisSpec, ObservationAnchor, ProbeCandidate, evaluate_hypotheses, plan_discriminating_probes, build_research_report, export_research_markdown, export_research_svg`, `from infrarig.analysis.uncertainty import DiscreteDistribution, UncertainFactor, spec_accept_distribution, spec_accept_factor, sparse_attention_factor, tile_union_factor_spec, build_no_prior_scenarios, summarize_uncertainty_sensitivity, export_uncertainty_markdown, export_uncertainty_svg`, `from infrarig.library import DraftMemorySpec, estimate_draft_memory_bytes, ModelProfile, audit_model_migration, VariantSpec, run_research_study, run_uncertainty_sensitivity`, and `python -m infrarig.research` |
| Cluster control, live migration & `xPyD` routing (`v0.5b`) | `from infrarig.components.cluster import qos_controller, qos_escalation_controller, fault_profile, live_kv_migrator, pd_router, pd_prefill_endpoint, pd_decode_endpoint`, `from infrarig.library.blocks import live_kv_migrator, qos_escalation_controller, pd_router, pd_prefill_endpoint, pd_decode_endpoint, migration_driver` |
| Cluster EP balancing & static PD baseline helpers (`v0.5b`) | `from infrarig.library import EPStragglerProfile, derive_ep_straggler_profile, derive_rank_skew_ns, StaticPDRatioCandidate, StaticPDSizingResult, estimate_static_pd_sizing` |
| What-If counterfactual sandbox & critical-path headroom (`v0.5c`) | `from infrarig.analysis.whatif import analyze_critical_path_headroom, compare_trial_delta, CalibrationAnchorSpec, CalibrationEnvelope, audit_extrapolation_drift, TrialRecord, WhatIfLedger, export_whatif_markdown, export_whatif_svg`, `from infrarig.library import WhatIfSandbox`, `python -m infrarig.research headroom` / `whatif-report` |
| Offline real-system studies | `experiments.strata`, `experiments.qwen`, `experiments.grouped`, `experiments.colocation`, `experiments.cluster`, `experiments.whatif` (`python -m experiments`) |

## Verification

Run from the repository root. The default heap scheduler requires only the Python stdlib; full verification includes optional SimPy parity, linting, formatting, and wheel inspection:

```powershell
uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --offline --no-project --with pytest python -m pytest -q
uv run --offline --no-project --with ruff ruff check infrarig experiments examples review tests
uv run --offline --no-project --with ruff ruff format --check infrarig experiments examples tests
uv build --wheel
```

For release builds, inspect the wheel file manifest and verify out-of-tree installation, import, and CLI replay outside the repository directory. Keep offline experiment slices and study updates in clean traceable commits.
