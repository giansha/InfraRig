<div align="center">

[中文](../zh/ROADMAP.md) | English

</div>

# InfraRig Research & Development Roadmap

InfraRig enables engineers and AI agents facing unfamiliar inference systems to start from hardware specs, model architectures, engine source code, and limited observations to build standalone discrete-event simulations, isolate critical-path and contention bottlenecks, and evaluate scheduling or topology trade-offs. Simulation scope spans steady-state throughput and time-to-first-token (TTFT) as well as transient phenomena such as traffic bursts, multi-turn closed loops, mixed long/short concurrency, link degradation, and failover recovery.

> **Status Note**: Phases and milestone versions specify research questions and user-facing capability boundaries; timelines adapt continuously as real-system studies validate assumptions.

## 1. Current Baseline (v0.1 Foundation Ready)

InfraRig already ships the deterministic reference kernel, 7-layer composable standard catalog, and user workspace compilation pipeline:

- **Deterministic Kernel & Dual-Backend Parity**: Implements the [v0.1 Core Contract](ARCHITECTURE_V01.md) across `HeapScheduler` and `SimPyScheduler`, exact rational flow rate solving (including `Flow.max_rate` per-flow caps), capacity lease arbitration, and delayed snapshot views, verified against [C1–C9 minimal counterexamples](../../tests/integration/test_minimal_counterexamples.py).
- **7-Layer Standardized Block Catalog**: [infrarig/library](../../infrarig/library) provides **46** versioned blocks and **5** hardware/composition templates spanning `operator`, `execution`, `device`, `comm`, `cluster`, and `workload` plus `node` templates, all queryable in machine-readable JSON via `python -m infrarig.library` and `--layer`.
- **First-Principles Operators, Heterogeneous Hardware & Microbenchmark Calibration**: Provides vendor-neutral hardware abstractions (`DeviceSpec`: `GPU` / `NPU` / `TPU` and heterogeneous `NodeSpec`), extensible quantization rules (`DType` / `QuantPolicy.from_hf_config()`), model derivation (`ModelArch` / `derive_layer_params()` / `EfficiencySpec.roofline()`), and reusable per-layer CSV microbenchmark tooling (`CalibrationStore` / `build_bench_plan` / `run_microbench`).
- **Standalone Workspaces & Zero-Code Exports**: Engineers and agents assemble mixed-fidelity graphs via `Workspace`, `@subsystem`, `refine`, and `expand` while preserving `metadata.hierarchy`; compiled models replay standalone via `python -m infrarig <model.json>` and export Perfetto Trace JSON, collapsible hierarchical Mermaid/DOT topologies, and standalone SVG swimlanes (L1 visualization baseline).

See [Simulation Principles](INFERENCE_SIMULATION_PRINCIPLES.md), [Workspace Guide](WORKSPACE.md), and [Model Library Spec](MODEL_LIBRARY.md).

## 2. Research Phases & Evolution

| Phase | Core Research Question | Key Deliverables & Criteria | Status |
|---|---|---|---|
| **0 · Scope & Positioning** | Which inference system decisions justify simulation? | Evidence boundaries, decision regret framework, and core design principles | Completed |
| **1 · Execution Semantics & Contract** | Can frameworks and hardware share unified time, lease, flow, and visibility semantics? | v0.1 core semantic contract and C1–C9 counterexample suite | Completed |
| **2 · Reference DES Kernel** | Can contention, cancellation, in-place overwrites, and in-flight rate updates stay strictly consistent? | Reference kernel, Heap/SimPy parity tests, and deterministic replay | Completed |
| **3 · Multi-Scale Catalog & Single/Multi-GPU Modeling** | Can one composable block library assemble both single-GPU operator pipelines and multi-node serving? | 7-layer catalog, heterogeneous device specs, standalone example workspaces & single/multi-node structural alignment | **In Progress** |
| **4 · Autonomous Agent Modeling** | Can agents pick granularity by decision sensitivity, surface missing mechanisms, and design discriminating runs? | Source/Profile → selective expansion → competing hypothesis pruning → held-out validation loop | Planned |
| **5 · Cross-Architecture Knowledge Transfer** | Do historical mechanisms, counterexamples, and signatures cut adaptation cost on unseen systems? | "From-scratch vs knowledge-reuse" benchmark on held-out systems (including negative-transfer cost) | Planned |
| **6 · Cluster Extrapolation & Resilience** | What are the limits when extrapolating single-node measurements to cluster failover and bursts? | Burst/tidal transients, link failover, decision-inversion boundaries, and minimal calibration recipes | Planned |
| **7 · Bootstrap Self-Optimization** | Can an agent use simulation loops to safely optimize the serving stack running the agent itself? | Independent gating, safe rollback, and full accounting of inference & switching overhead | Long-Term |

## 3. Release Capability Milestones

| Version | User-Facing Capabilities | Target Phases |
|---|---|---|
| **v0.1** | Assemble single- and multi-node topologies (operator pipelines, MoE EP, PD disaggregation, continuous batching, tiered caching, speculative decoding, open/closed workloads) in standalone Python workspaces using the 7-layer library and `@subsystem`, with optional CSV microbenchmark calibration, zero-code JSON replay, and L1 exports (Perfetto / Mermaid / DOT / SVG) | Phases 2–3 |
| **v0.2** | Import real hardware profiles and traces for automatic object-to-event correlation and earliest-divergence attribution across scopes, paired with a lightweight read-only interactive inspector | Phases 3–4 |
| **v0.3** | Autonomous competing-hypothesis generation, minimal measurement scheduling, and candidate ranking by agents; upgrades UI into a human-in-the-loop review workbench (model structural diffs, decision-inversion bounds & live what-if sweeps) | Phase 4 |
| **v0.4** | Cross-experiment retrieval of component structures, evidence bounds, and failure regimes, plus a graphical topology editor synchronized bidirectionally with Python workspaces atop stabilized port contracts | Phase 5 |
| **v0.5** | Extrapolate single-node or partial measurements to multi-node heterogeneous clusters under traffic spikes, PD ratio tuning, EP load balancing, link degradation, instance failure, and timeout rerouting, outputting robust choices and minimal cluster probe recommendations | Phase 6 |
| **Future** | Self-hosted inference infrastructure bootstrap optimization, cross-generation state handoff, and safe rollback | Phase 7 |

## 4. Visualization & Human-Interactive Progression (L1 / L2 / L3)

To deliver immediate debugging value for infrastructure engineers while keeping kernel contracts agile, visual and interactive tooling rolls out in three tiers:

| Tier | Capabilities | Target Milestone | Design Principle |
|---|---|---|---|
| **L1 · Standard Trace & Static Diagrams** | Export Perfetto / Chrome Trace JSON (with causal flow arrows, `Visibility` instant markers, and `scope`-grouped lanes), layered Mermaid/DOT graphs (`@subsystem` collapse + physical resource bindings), and zero-dependency SVG swimlanes | **v0.1 (Built-in)** | Zero frontend overhead; integrates directly with Perfetto & Graphviz workflows |
| **L2 · Read-Only Inspector & Review Workbench** | Lightweight local web viewer: click-through `@subsystem` drill-down, shared-resource highlighting, synchronized topology + trace timeline, real-vs-sim trace divergence locator (v0.2), plus structural diff, competing hypothesis & measurement approval panels (v0.3) | v0.2–v0.3 | Clarifies exact structural edits and supporting evidence during calibration & decision review |
| **L3 · What-If Tuning & Visual Wiring** | Direct hardware/workload parameter sliders and per-subsystem granularity switches with instant re-simulation (v0.3–v0.4); standalone frontend topology editor synced with Python workspaces once contracts stabilize (v0.4+) | v0.3–v0.4+ | Preserves "code/agent generates parameterized structure; canvas accelerates inspection and tuning" |

## 5. Cross-Cutting Research & Engineering Principles

- **End-to-End Traceability**: Models and reports trace back to block versions, hardware/software configs, traffic and fault regimes, timing definitions, calibration provenance, and correlation IDs.
- **Separation of Evidence, Hypotheses, Calibration, and Scoring**: Raw trace slices, structural hypotheses, parameter fits, and held-out evaluations remain strictly isolated, keeping competing explanations and canceling sub-errors explicit.
- **Contract-Driven Evolution**: Follow `Contract Definition → Reference Implementation → Independent Evidence → Contract Revision`, gating every semantic or structural update on cross-component and counterexample regression suites.
