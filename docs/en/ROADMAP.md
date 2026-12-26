<div align="center">

[中文](../zh/ROADMAP.md) | English

</div>

# InfraRig Research & Development Roadmap

InfraRig lets engineers explore designs before buying hardware, implementing an optimization or deploying a service. They can build white-box models from hardware specifications, algorithms, implementation assumptions and expected traffic. Once a system exists, they can align traces, diagnose discrepancies and test optimizations. Both tracks cover steady service, bursts, closed-loop conversations, mixed request lengths, link degradation and recovery.

> **Version numbers are proposals.** v0.1 describes the current foundation. Later milestones identify independently testable capabilities. A and B can proceed in parallel and have separate acceptance criteria. Prediction can proceed without target hardware, calibration data or an agent.

## 1. Current capabilities (0.2.0.dev6)

InfraRig already ships the deterministic reference kernel, 7-layer composable standard catalog, and user workspace compilation pipeline:

- **Deterministic Kernel & Dual-Backend Parity**: Implements the [v0.1 Core Contract](ARCHITECTURE_V01.md) across `HeapScheduler` and `SimPyScheduler`, exact rational flow rate solving (including `Flow.max_rate` per-flow caps and SimGrid-style `ResourcePolicy`: `shared` / `fatpipe` / `nonlinear` concurrency curves), capacity lease arbitration, and delayed snapshot views, verified against [C1–C9 minimal counterexamples](../../tests/integration/test_minimal_counterexamples.py) and [C10–C11 sharing policy counterexamples](../../tests/core/test_rate_policies.py).
- **7-Layer Standardized Block Catalog**: [infrarig/library](../../infrarig/library) provides **52** versioned blocks (including `command_ring_buffer@1`, `hier_collective@1`, `qos_controller@1`, and `fault_profile@1`) and **7** hardware/composition templates spanning `operator`, `execution`, `device`, `comm`, `cluster`, and `workload` plus `node` templates, alongside the `v0.2A` sub-core CTA barrier provider ([subcore.py](../../infrarig/library/subcore.py)), all queryable in machine-readable JSON via `python -m infrarig.library` and `--layer`.
- **First-Principles Operators, Heterogeneous Hardware & Microbenchmark Calibration**: Provides vendor-neutral hardware abstractions (`DeviceSpec`: `GPU` / `NPU` / `TPU` and heterogeneous `NodeSpec`), extensible quantization rules (`DType` / `QuantPolicy.from_hf_config()`), model derivation (`ModelArch` / `derive_layer_params()` / `EfficiencySpec.roofline()`), and reusable per-layer CSV microbenchmark tooling (`CalibrationStore` / `build_bench_plan` / `run_microbench`).
- **Standalone Workspaces & Zero-Code Exports**: Engineers and agents assemble mixed-fidelity graphs via `Workspace`, `@subsystem`, `refine`, and `expand` while preserving `metadata.hierarchy`; compiled models replay standalone via `python -m infrarig <model.json>` and export Perfetto Trace JSON, collapsible hierarchical Mermaid/DOT topologies, and standalone SVG swimlanes (L1 visualization baseline).

**Phase 3 is entering its exit gates.** The v0.1 execution and replay contracts pass C1–C11 counterexamples; Direction A (`allow_mixed_batch=False` + `command_ring_buffer@1`), Direction B (`v0.2A` `subcore_analytical` + static SASS summary), and Direction C single-node foundations (`ResourcePolicy`, `qos_controller@1`, `fault_profile@1`, and the single-GPU `hier_collective@1` proxy) all pass offline regression and RTX 5090 D hardware validation. The initial T6 4070 blind reveal (73.53% MAPE) and the [prospectively frozen EvoEngine two-bucket case](#evoengine-case) remain archived; `V2-new-shapes` is frozen awaiting reveal. The bottleneck is no longer adding more blocks—it is closing prospective blind-test gates across unseen shapes, serving, and colocation decisions, while real multi-GPU NVLink / multi-node InfiniBand and cluster failover remain unverified.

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
| **v0.2B · Measured comparison & hybrid trace replay** | Import profiles and traces, provide Chakra-style hybrid trace replay (locking unmodeled spans to measured durations while swapping candidate spans to analytical models) and scope-level earliest-divergence attribution, bridging operator plans and serving graphs | Phase 3 (minimal core)–4 |
| **v0.3A · Simulator-native constrained DSE** | Agent-free two-layer native DSE specified in [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md): `infrarig/analysis/dse.py` (pure constrained Pareto, unanimous exclusion, minimax-regret shortlist, and 1D/2D reversal-boundary bisection) + `infrarig/library/dse.py` (`Workspace`/`Model`-native replay, `model_sha256` memoization, bottleneck-shift attribution, and coarse-to-fine screening). The historical [first_trial.py](../zh/FIRST_TRIAL.md) remains frozen as an external-callback helper, not the `v0.3A` foundation | **D0–D3 completed & verified (`5/5` RTX 5090 D 12-candidate 3D blind gates passed: `0.000%` regret, `83.33%` reduction, `2.563%` MAPE); unlocks `v0.3B`** |
| **v0.3B · Agent research** | Built atop `v0.3A` and `v0.2B`: agents assemble models, propose candidates and competing explanations, select local refinements and plan minimal probes, reviewed via structural diffs and evidence | Phase 4 (following `v0.3A`) |
| **v0.4** | Transfer structures, priors, counterexamples and failure conditions across architectures. Evaluate benefits and negative transfer. Synchronize graphical topology editing with user workspaces | Phase 5 |
| **v0.5a · Single-node colocation & fault injection** | `ResourcePolicy` (`shared` / `fatpipe` / `nonlinear`), `qos_controller@1` delayed-telemetry suppression loop, and `fault_profile@1` timed degradation/outage/recovery—validated live on RTX 5090 D SGLang and ready for Phase 3–4 single-node colocation DSE | **Single-GPU foundations completed** (supports Phases 3–4) |
| **v0.5b · Multi-node cluster extrapolation & live migration** | Evaluate multi-GPU NVLink + multi-node InfiniBand `hier_collective@1`, PD ratios, EP balancing, restarts, and Llumnix two-stage live KV migration (Pre-copy + Stop-and-copy), comparing zero-shot vs partially calibrated recommendations | Phase 6 (awaiting multi-node hardware validation) |
| **Future** | Self-hosted inference infrastructure bootstrap optimization, cross-generation state handoff, and safe rollback | Phase 7 |

<a id="first-trial"></a>

### Near-term priority · Help users choose which candidate to test first

**Start with the question a user faces when the budget covers only one trial. Which candidate should they try?** Users specify alternatives, workload, service metrics, capacity constraints, and measurement budget in a Python workspace. InfraRig replays the alternatives under matched conditions and explains its first choice and when the ranking would reverse. When the evidence cannot separate candidates, it reports a tie or abstains and identifies the unknown most likely to change the choice. Users can replay the recommendation without an agent or pass it to EvoEngine or another planner as optional input. The receiving tool retains independent acceptance.

First-trial recommendations and **v0.2A analytical accuracy** proceed in parallel and have separate acceptance criteria. Compare first choices against a simple rule or an existing planning method under the same objective, workload, evidence, and measurement budget. Report decision regret, recommendation coverage, and actual verification cost. The analytical track measures latency error, gain estimates, and simulation cost on unseen shapes, implementations, and hardware. Prioritize local refinements that can change a ranking or feasibility decision, and continue to score absolute accuracy independently.

The first Strata comparison is complete. Both models abstained and both measured states had ties. The Grouped GEMM vector-load V3 reveal exceeded the frozen variability limit for both loads, with unchanged latency error versus the simple baseline. [Strata results (Chinese)](../../experiments/strata/FIRST_TRIAL_RESULTS.md) · [V3 results (Chinese)](../../experiments/grouped/V3_RESULTS.md) **Note:** `infrarig/analysis/first_trial.py` is an early 2–4 candidate external-callback selector kept unchanged for Strata/EvoEngine freeze integrity (it does not invoke the simulator); simulator-native `v0.3A` DSE is specified in [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md).

<a id="evoengine-case"></a>

**Archived · EvoEngine/Qwen4 two-bucket comparison.** In the prospectively frozen trial, InfraRig's first choice of pre-capturing the 1536-token bucket beat the net-busy-time baseline choice of on-demand capture for 1024 tokens in all three blocks. The median paired reduction in mean TTFT was **20.88%**, below the frozen **30.67%–35.74%** range. This supports first-trial selection for one fixed workload. Broader recommendations need independent cases with different system structures. This case remains available for replay and for regression checks on ranking and gain error. Its measurement work is closed. [Frozen protocol (Chinese)](../../experiments/evoengine/QWEN_CAMPAIGN_PROTOCOL.md) · [Device results (Chinese)](../../experiments/evoengine/QWEN_CAMPAIGN_RESULTS.md)

<a id="sufficiency"></a>

### Phase 3 priorities · How much detail does the decision require?

**Study two identifies errors that matter to serving. Study one works in parallel to find the simplest model that separates the alternatives. Feed its predictions back into the same serving graph for independent evaluation in study three.** This remains v0.2A/B work. Score timing, unique recommendations and screening separately.

In the [retrospective joint comparison](SUFFICIENCY.md#joint), Pipeline slightly increased MAPE but retained 12 of 36 options including three of four measured winners. A simple fixed policy also did well. Screening benefits remain unverified. The fixed host term accounted for about 88%–89% of the simulated makespan gap in [two workloads](SUFFICIENCY.md#host). [Device diagnostics](../zh/PREFILL_CTA_DIAGNOSIS.md) confirmed a QSA dependency change. Gains and real chunk thresholds remain unknown. Study three's vector-load V3 candidate has been revealed, **V2 unseen row distributions (`V2-new-shapes`) are now frozen via `v0.2A` `subcore_analytical` DES replay** ([V2_SHAPES_PROTOCOL.md](../../experiments/grouped/V2_SHAPES_PROTOCOL.md) & `v2_shapes_frozen.json`, awaiting independent reveal), and the mixed SGLang workload remains to be frozen.

| Priority | Work | Deliverable and decision |
|---|---|---|
| P0 · Study one | Joint scoring is runnable, alongside M within implementation and implementation within M | Report retrospective counts, hits, regret, and costs at matched retest budgets. Test screening value after preregistration. [Joint scores](SUFFICIENCY.md#p0-screening) |
| P0 · Study two | Measured ten paired bursts and four paired long requests with SGLang 4096/8192; promoted `allow_mixed_batch=False` and standard execution block `command_ring_buffer@1` into the library, reused by `host_backpressure.py` | Burst batches align to `10–11/6–7` (0 mixed steps), QSA wait-shifting is reproduced, and removing static `15 ms` pulls `8192/4096` into the tie band (`0.992–0.996`); the remaining `+532.8 ms` residual is isolated to per-step `8192` nonlinear cost. [Device comparison](SUFFICIENCY.md#p0-serving) · [Backpressure ablation](SUFFICIENCY.md#host-backpressure) |
| P0 · Study three | Prior exposure audited and V3, V2, and serving candidates registered | The manifest records exclusions and admissible evidence. Verify candidate provenance and freeze the protocol and predictions before reveal. [Holdout manifest](../../experiments/validation/holdout_manifest.json) |
| P1 · Study one | Implemented zero-fit GPGPU-Sim sub-core CTA barrier hiding, unified LSU wavefront, and static SASS scoreboard model (`subcore_model.py`) | T6 36-pt MAPE drops from `40.04%` to `20.87%` (`11.24%` on 5090 D), joint directional accuracy rises to `98.31%` (`12→2` errors), 5090 D prefetch flips `M=4 < M=16` with `0%` top-2 loss, and V3 vector MAPE drops from `65.43%` to `29.00%` (`6/6` direction matches). [Sub-core model](SUFFICIENCY.md#subcore-model) |
| P1 · Connect studies | Extract sensitive serving plans and call distributions. Substitute local operator costs and QSA metadata dependencies, then replay the whole graph | Separate shared errors, differential errors and displaced waits. Extend mixed batching, speculative acceptance and cache restoration. Use Strata prefetch as a contrasting system |
| P2 · Comparison and reveal | Compare TileSight where work, precision and timing boundaries match. Prioritize V3 unseen implementations, then V2 unseen shapes. Score serving separately | Preregister using the [proposed goals](SUFFICIENCY.md#targets) before reveal. Both studied cards are ineligible as V4 unseen hardware |
| Later | V4 transfer to a new device or framework, then Agent-directed refinement and measurement | Compare decisions and total cost with human workspaces under matched budgets and evidence |

**First execution of all three Phase 3 blind-test gates is complete (M1–M4; full scorecard in [SUFFICIENCY.md#phase3-gates](SUFFICIENCY.md#phase3-gates)):**

1. **Gate 3.1 · Operator unseen-shape blind reveal (`V2-new-shapes`):** Stability (rel MAD `0.357%`), direction (`4/4 = 100%`), 3% screening regret (`0.00%`), and solve time passed; **central 6-pt MAPE was `27.79%` (above `20%` gate)** and consensus abstained ([Results](../../experiments/grouped/V2_SHAPES_RESULTS.md)), requiring a separate clock-locked RTX 4070 follow-up protocol.
2. **Gate 3.2 · `8192` root cause & minimal `v0.2B` hybrid replay (PASS):** All 4 `nsys 2026.1.3` traces hit **`0` cross-domain violations**; the `2×2` intervention proved the `+532.8 ms` residual is **silent Windows WDDM/WSL2 VRAM spill / residency eviction** (`mt524288 → mt131072` sped up `8192` by `-920.4 ms`; zero-fit overflow term explains **`111.1%`** residual). Minimal `v0.2B` [hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py) passed `Heap/SimPy` parity and exact-conservation divergence checks. [Diagnosis (zh)](../zh/PREFILL_8192_DIAGNOSIS.md)
3. **Gate 3.3 · Serving & colocation blind holdouts (both revealed):** Both `service-mixed-cold` (`strict_0.89` `3/3` ordering & `0.0%` regret, `central_0.90` MAPE `16.65%`, consensus abstained while unanimously excluding `8192`; [Results](../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md)) and `coloc-qos-unseen` (`central`/`pessimistic` **`100% (6/6)`** joint SLO accuracy & `0.0%` regret picking `h9.5_s6500`, `h9.5` vs `h11.0` cliff reproduced `3/3`; [Results](../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)) completed cleanly with remote GPU reset to `0 MiB`.

**Exit decision (Go / Conditional Go).** Gates 3.2 and 3.3a/b plus `v0.2B` establish readiness to enter Phase 4 **`v0.3A` (agent-free constrained DSE, Pareto frontiers, and reversal-boundary sweeps)**, while keeping two open items explicit: (1) `V2-new-shapes` absolute MAPE remains above `20%` (pending a clock-locked rerun), and (2) narrowing scenario-based abstention requires separating DFLASH cold acceptance length and soft WDDM eviction thresholds. Keep the DES contract and 52-block catalog stable until `v0.3A` stabilizes, continuing to defer L2/L3 frontends and Phase 7 bootstrap.

<a id="predictive-track"></a>

### Near-term evaluation and research cases

| Track | Evidence of progress |
|---|---|
| v0.2A | Freeze inputs, models, forecasts and compute budget. Compare latency error, direction of gains, bottlenecks and simulation time per design with a fixed-efficiency baseline on independently held-out shapes and implementations. Mark unmeasured forecasts as awaiting validation |
| v0.2B | Reconstruct timing boundaries and review the earliest divergence and competing explanations. Preserve raw anomalies and evaluate corrections on fresh holdouts |
| v0.3A · First-trial recommendation | Compare with a declared simple rule or existing planning method under matched quality constraints, service targets, traffic, and measurement budgets. Report what to try first, when to abstain, recommendation coverage, decision regret, and verification cost. Then expand to larger candidate sets and joint search |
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

L1–L3 here describe visualization only. Simulation and search should also work independently through the CLI and Python workspaces. **Defer L2/L3 web frontend work and Phase 7 bootstrap until all three Phase 3 blind-test gates close and agent-free `v0.3A` constrained search is stable, continuing to rely on L1 exports.**

| Tier | Capabilities | Target Milestone | Design Principle |
|---|---|---|---|
| **L1 · Standard Trace & Static Diagrams** | Export Perfetto / Chrome Trace JSON (with causal flow arrows, `Visibility` instant markers, and `scope`-grouped lanes), layered Mermaid/DOT graphs (`@subsystem` collapse + physical resource bindings), and zero-dependency SVG swimlanes | **v0.1 (Built-in)** | Zero frontend overhead; integrates directly with Perfetto & Graphviz workflows |
| **L2 · Read-Only Inspector & Review Workbench** | Lightweight local web viewer: click-through `@subsystem` drill-down, shared-resource highlighting, synchronized topology + trace timeline, real-vs-sim trace divergence locator (v0.2), plus structural diff, competing hypothesis & measurement approval panels (v0.3) | v0.2–v0.3 | Clarifies exact structural edits and supporting evidence during calibration & decision review |
| **L3 · What-If Tuning & Visual Wiring** | Direct hardware/workload parameter sliders and per-subsystem granularity switches with instant re-simulation (v0.3–v0.4); standalone frontend topology editor synced with Python workspaces once contracts stabilize (v0.4+) | v0.3–v0.4+ | Preserves "code/agent generates parameterized structure; canvas accelerates inspection and tuning" |

## 5. Cross-Cutting Research & Engineering Principles

- **End-to-End Traceability**: Models and reports trace back to block versions, hardware/software configs, traffic and fault regimes, timing definitions, calibration provenance, and correlation IDs.
- **Separation of Evidence, Hypotheses, Calibration, and Scoring**: Raw trace slices, structural hypotheses, parameter fits, and held-out evaluations remain strictly isolated, keeping competing explanations and canceling sub-errors explicit.
- **Contract-Driven Evolution**: Follow `Contract Definition → Reference Implementation → Independent Evidence → Contract Revision`, gating every semantic or structural update on cross-component and counterexample regression suites.
