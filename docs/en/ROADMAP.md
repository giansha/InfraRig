<div align="center">

[中文](../zh/ROADMAP.md) | English

</div>

# InfraRig Research & Development Roadmap

InfraRig lets engineers explore designs before buying hardware, implementing an optimization or deploying a service. They can build white-box models from hardware specifications, algorithms, implementation assumptions and expected traffic. Once a system exists, they can align traces, diagnose discrepancies and test optimizations. Both tracks cover steady service, bursts, closed-loop conversations, mixed request lengths, link degradation and recovery.

> **Version numbers are proposals.** v0.1 describes the current foundation. Later milestones identify independently testable capabilities. A and B can proceed in parallel and have separate acceptance criteria. Prediction can proceed without target hardware, calibration data or an agent.

## 1. Current capabilities (0.2.0.dev6)

InfraRig already ships the deterministic reference kernel, 7-layer composable standard catalog, and user workspace compilation pipeline:

- **Deterministic Kernel & Dual-Backend Parity**: Implements the [v0.1 Core Contract](ARCHITECTURE_V01.md) across `HeapScheduler` and `SimPyScheduler`, exact rational flow rate solving (including `Flow.max_rate` per-flow caps), capacity lease arbitration, and delayed snapshot views, verified against [C1–C9 minimal counterexamples](../../tests/integration/test_minimal_counterexamples.py).
- **7-Layer Standardized Block Catalog**: [infrarig/library](../../infrarig/library) provides **48** versioned blocks and **7** hardware/composition templates spanning `operator`, `execution`, `device`, `comm`, `cluster`, and `workload` plus `node` templates, all queryable in machine-readable JSON via `python -m infrarig.library` and `--layer`.
- **First-Principles Operators, Heterogeneous Hardware & Microbenchmark Calibration**: Provides vendor-neutral hardware abstractions (`DeviceSpec`: `GPU` / `NPU` / `TPU` and heterogeneous `NodeSpec`), extensible quantization rules (`DType` / `QuantPolicy.from_hf_config()`), model derivation (`ModelArch` / `derive_layer_params()` / `EfficiencySpec.roofline()`), and reusable per-layer CSV microbenchmark tooling (`CalibrationStore` / `build_bench_plan` / `run_microbench`).
- **Standalone Workspaces & Zero-Code Exports**: Engineers and agents assemble mixed-fidelity graphs via `Workspace`, `@subsystem`, `refine`, and `expand` while preserving `metadata.hierarchy`; compiled models replay standalone via `python -m infrarig <model.json>` and export Perfetto Trace JSON, collapsible hierarchical Mermaid/DOT topologies, and standalone SVG swimlanes (L1 visualization baseline).

**Phase 3 remains open.** The v0.1 execution and replay contracts pass controlled counterexamples. v0.2A supports interchangeable matrix plans and v0.2B has case-specific offline diagnostics. The first T6 reveal on a 4070 Laptop had 73.53% mean absolute percentage error across six forecasts. Neither load got a unique recommendation. The subsequent 5090 D comparison used standalone microbenchmarks. Cross-device accuracy, blind serving predictions and recommendations under cluster failures remain unverified.

See [Simulation Principles](INFERENCE_SIMULATION_PRINCIPLES.md), [Workspace Guide](WORKSPACE.md), and [Model Library Spec](MODEL_LIBRARY.md).

## 2. Research Phases & Evolution

| Phase | Core Research Question | Key Deliverables & Criteria | Status |
|---|---|---|---|
| **0 · Scope & Positioning** | Which inference system decisions justify simulation? | Evidence boundaries, decision regret framework, and core design principles | Completed |
| **1 · Execution Semantics & Contract** | Can frameworks and hardware share unified time, lease, flow, and visibility semantics? | v0.1 core semantic contract and C1–C9 counterexample suite | Completed |
| **2 · Reference DES Kernel** | Can contention, cancellation, in-place overwrites, and in-flight rate updates stay strictly consistent? | Reference kernel, Heap/SimPy parity tests, and deterministic replay | Completed |
| **3 · Multi-scale modeling and validation** | What is the simplest adequate model for a given decision, and where does it fail? | [Operator comparisons, system sensitivity and independent holdouts](#sufficiency) scored for gains, regret and cost | **In progress** |
| **4 · Design space exploration and agent modeling** | When is an optimization worth developing? Where does fidelity matter? | Independent constrained search, ranking and reversal boundaries. Agents propose alternatives, compare hypotheses and design tests | Planned |
| **5 · Cross-Architecture Knowledge Transfer** | Do historical mechanisms, counterexamples, and signatures cut adaptation cost on unseen systems? | "From-scratch vs knowledge-reuse" benchmark on held-out systems (including negative-transfer cost) | Planned |
| **6 · Cluster extrapolation and resilience** | Which deployment and recovery decisions can analytical models, transferred priors and partial calibration each support? | Bursts, periodic loads, degradation, rerouting and recovery, with tests of reversal conditions and minimal probes | Planned |
| **7 · Bootstrap Self-Optimization** | Can an agent use simulation loops to safely optimize the serving stack running the agent itself? | Independent gating, safe rollback, and full accounting of inference & switching overhead | Long-Term |

## 3. Release Capability Milestones

| Version | User-Facing Capabilities | Target Phases |
|---|---|---|
| **v0.1** | Assemble single- and multi-node topologies (operator pipelines, MoE EP, PD disaggregation, continuous batching, tiered caching, speculative decoding, open/closed workloads) in standalone Python workspaces using the 7-layer library and `@subsystem`, with optional CSV microbenchmark calibration, zero-code JSON replay, and L1 exports (Perfetto / Mermaid / DOT / SVG) | Phases 2–3 |
| **v0.2A · Analytical prediction** | Predict cost changes across unseen shapes and optimizations from algorithmic work, implementation paths and hardware resources. Select fidelity by decision sensitivity. Report assumptions, validity and simulation cost. See the [architecture draft](ARCHITECTURE_V02A.md) and [acceptance matrix](ARCHITECTURE_V02A.md#acceptance) | Phase 3 · [First results](T4_T6_RESULTS.md) |
| **v0.2B · Measured comparison** | Import profiles and traces, correlate objects and events, and locate the earliest divergence by scope. Separate structural, parameter, measurement and runtime state effects. Provide a read-only inspector | Phases 3–4 |
| **v0.3A · Design space exploration** | Declare variables, constraints and objectives in a workspace. Compare parameters, implementations, algorithms, topologies, devices and workloads. Screen infeasible designs and report Pareto frontiers, sensitivities and reversal conditions | Phase 4 |
| **v0.3B · Agent research** | Agents assemble models, propose candidates and competing explanations, select local refinements and plan minimal probes. Review structural changes alongside evidence | Phase 4 |
| **v0.4** | Transfer structures, priors, counterexamples and failure conditions across architectures. Evaluate benefits and negative transfer. Synchronize graphical topology editing with user workspaces | Phase 5 |
| **v0.5** | Evaluate PD ratios, EP balancing, degraded links, restarts, timeout rerouting and state recovery in heterogeneous clusters. Compare zero-shot and partially calibrated recommendations and probe plans | Phase 6 |
| **Future** | Self-hosted inference infrastructure bootstrap optimization, cross-generation state handoff, and safe rollback | Phase 7 |

<a id="sufficiency"></a>

### Next phase · How much detail does the decision require?

**Study achievable operator accuracy and required system accuracy in parallel. Then check their fit on independent holdouts.** This work remains within v0.2A/B. The [retrospective review](T4_T6_RESULTS.md#review) led to [initial ablations and service sensitivity results](SUFFICIENCY.md). Subsequent [device diagnostics](../zh/PREFILL_CTA_DIAGNOSIS.md) include correlated CPU/GPU traces, a QSA synchronization control and repeated CTA measurements. The measured benefit and cross-device transfer still need independent evaluation. Study three awaits a separate freeze.

| Task | Experiment | Deliverable and decision |
|---|---|---|
| 1 · Operator complexity | Diagnose the two known loads, three M values and three load implementations on the 4070 Laptop and 5090 D. Compare ideal Roofline, physical work and waves, dependencies and bounded outstanding work, then explicit pipeline stages and synchronization. Keep the frozen and fixed-efficiency baselines. Compare TileSight separately where work and precision match | Change one mechanism group at a time and identify implementations still indistinguishable. Report latency, gain magnitude, ranking, coverage, regret and modeling and solve costs by device and load. Keep the simplest adequate model and its failure cases |
| 2 · System sensitivity | Start with Qwen4 chunks and concurrency. Hold external arrivals, quality and service objectives fixed. Perturb latency in both directions by 5%, 10%, 20% and 50% for one operator family at a time and for all together. Separately vary mixed batching, speculative acceptance lengths, cache restoration or host submission. Let queues and batches evolve | Report per-request TTFT, TPOT, goodput and ranking reversals. Separate common errors, differential errors and structural omissions. Use Strata prefetch as a contrasting system. Limits apply only to the scenarios scanned |
| 3 · Independent evaluation | Prioritize unseen implementations, then hold out shapes and entire devices separately. Audit previous exposure and freeze candidates, evidence mode, baselines, thresholds, budget and predictions before reveal. Interleave loads and implementations, recording clocks, repeats and timing boundaries | Score [V2/V3/V4](MODEL_LIBRARY.md#prediction-evidence) separately. Known results support diagnosis only. Measure serving separately with invocation distributions and critical paths. Kernel accuracy alone cannot establish serving accuracy |

**Exit criteria.** Declare tolerable regret, minimum recommendation coverage and simulation budget first. Keep the simpler model when it meets the constraints on independent comparisons. When an error crosses a system reversal boundary, check physical work, dependencies and scheduling before designing the smallest discriminating experiment. If evidence cannot distinguish candidates, report conditions and missing observations. Regret on abstention remains undefined.

Keep the DES contract, two public IRs, optional providers and workspace boundaries stable. Defer new general microarchitecture primitives, specialized operator families, deeper backend integration and automated search. Revisit architecture when a reproducible decision-relevant counterexample exceeds the current contract. Cluster, resilience and bootstrap goals remain in scope.

<a id="predictive-track"></a>

### Near-term evaluation and research cases

| Track | Evidence of progress |
|---|---|
| v0.2A | Freeze inputs, models, forecasts and compute budget. Compare latency error, direction of gains, bottlenecks and simulation time per design with a fixed-efficiency baseline on independently held-out shapes and implementations. Mark unmeasured forecasts as awaiting validation |
| v0.2B | Reconstruct timing boundaries and review the earliest divergence and competing explanations. Preserve raw anomalies and evaluate corrections on fresh holdouts |
| v0.3A | Reproduce screening, rankings or ties under matched quality constraints, service objectives and offered traffic. Report reversal conditions, decision regret and search cost |
| v0.3B | Compare against a human-authored workspace given the same evidence and budget. Check whether the agent cuts modeling or measurement cost while preserving decision quality |

<a id="t4-t6"></a>

### v0.2A first round and original acceptance targets

[T0–T3](ARCHITECTURE_V02A.md#reference) were followed by grouped plans, the T5 retrospective and the first T6 V2 reveal. The [results and reproduction steps](T4_T6_RESULTS.md) and [post-reveal diagnosis](T6_DIAGNOSIS.md) distinguish execution, measurement and model errors. The table preserves the original sequence. See the [sufficiency study](#sufficiency) for current priorities.

| Stage | Work | Acceptance |
|---|---|---|
| Start of T4 | Audit prior measurements and reserve unseen T6 candidates | Record known cases, holdout boundaries and outcomes excluded from development. Freeze forecasts separately before reveal |
| T4A · dev2 | [G1–G5 expressibility probes](ARCHITECTURE_V02A.md#t4-t5) | Document native support, adaptation or gaps for each probe. Verify weight identity and traversal before adding a cache model |
| T4B/C · dev3 | Substitute Matmul and GroupedMatmul providers in the EP workspace and add a synthetic NPU control | Replay finite materialized shapes first. Check topology, precision, useful work, group release and unique accounting. Validate replay of on-demand shapes separately. Synthetic targets test portability only |
| T5A/B · dev4 | Reconstruct Exact-V and FP4 PV fusion, quantization and pipelines from source with private backend programs | Separate saved work from added repacking, scales, quantization, multi-component MMA and residency costs |
| T5C · dev5 | Revisit a known slowdown | Report kernel and serving errors separately across B0–B3, direction, reversals and unresolved causes. Use known results only for regression |
| T6 · dev6 | [Freeze, measure independently and score](ARCHITECTURE_V02A.md#blind-test) | Prioritize unseen Grouped GEMM mappings and routes, then Qwen4 chunks × concurrency, with Strata ordering as a transfer check. Compare error, rankings, regret, coverage and simulation cost against fixed efficiency. Keep unmeasured claims pending |

Report analytical, zero-shot target and calibrated paths separately under the [library evidence rules](MODEL_LIBRARY.md#prediction-evidence). Classify validation by what was actually held out. Audit prior coverage before using any of the following system questions in a blind test.

- **Exact-V versus FP4 PV (known regression).** Check the effects of repacking, quantization and extra compute here. Reserve unseen implementations for new blind tests.
- **Prefill chunks of 1024–8192 tokens.** How do operator shape, launch amortization, scratch memory and queues affect the choice?
- **DFlash block size and concurrency.** When does speculative decoding improve SLO-compliant Goodput across acceptance lengths and state budgets?

Keep Strata expert prefetch and multi-node MoE as structurally different transfer checks. Fitting a known single-GPU case cannot establish predictive accuracy on other hardware.

## 4. Visualization & Human-Interactive Progression (L1 / L2 / L3)

L1–L3 here describe visualization only. Simulation and search should also work independently through the CLI and Python workspaces.

| Tier | Capabilities | Target Milestone | Design Principle |
|---|---|---|---|
| **L1 · Standard Trace & Static Diagrams** | Export Perfetto / Chrome Trace JSON (with causal flow arrows, `Visibility` instant markers, and `scope`-grouped lanes), layered Mermaid/DOT graphs (`@subsystem` collapse + physical resource bindings), and zero-dependency SVG swimlanes | **v0.1 (Built-in)** | Zero frontend overhead; integrates directly with Perfetto & Graphviz workflows |
| **L2 · Read-Only Inspector & Review Workbench** | Lightweight local web viewer: click-through `@subsystem` drill-down, shared-resource highlighting, synchronized topology + trace timeline, real-vs-sim trace divergence locator (v0.2), plus structural diff, competing hypothesis & measurement approval panels (v0.3) | v0.2–v0.3 | Clarifies exact structural edits and supporting evidence during calibration & decision review |
| **L3 · What-If Tuning & Visual Wiring** | Direct hardware/workload parameter sliders and per-subsystem granularity switches with instant re-simulation (v0.3–v0.4); standalone frontend topology editor synced with Python workspaces once contracts stabilize (v0.4+) | v0.3–v0.4+ | Preserves "code/agent generates parameterized structure; canvas accelerates inspection and tuning" |

## 5. Cross-Cutting Research & Engineering Principles

- **End-to-End Traceability**: Models and reports trace back to block versions, hardware/software configs, traffic and fault regimes, timing definitions, calibration provenance, and correlation IDs.
- **Separation of Evidence, Hypotheses, Calibration, and Scoring**: Raw trace slices, structural hypotheses, parameter fits, and held-out evaluations remain strictly isolated, keeping competing explanations and canceling sub-errors explicit.
- **Contract-Driven Evolution**: Follow `Contract Definition → Reference Implementation → Independent Evidence → Contract Revision`, gating every semantic or structural update on cross-component and counterexample regression suites.
