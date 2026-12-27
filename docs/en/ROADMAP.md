<div align="center">

[中文](../zh/ROADMAP.md) | English

</div>

# InfraRig Research & Development Roadmap

InfraRig lets engineers explore designs before buying hardware, implementing an optimization or deploying a service. They can build white-box models from hardware specifications, algorithms, implementation assumptions and expected traffic. Once a system exists, they can align traces, diagnose discrepancies and test optimizations. Both tracks cover steady service, bursts, closed-loop conversations, mixed request lengths, link degradation and recovery.

> **Version numbers are proposals.** v0.1 describes the current foundation. Later milestones identify independently testable capabilities. A and B can proceed in parallel and have separate acceptance criteria. Prediction can proceed without target hardware, calibration data or an agent.

## 1. Current capabilities (0.2.0.dev6)

InfraRig already ships the deterministic reference kernel, 7-layer composable standard catalog, and user workspace compilation pipeline:

- **Deterministic Kernel & Dual-Backend Parity**: Implements the [v0.1 Core Contract](ARCHITECTURE_V01.md) across `HeapScheduler` and `SimPyScheduler`, exact rational flow rate solving (including `Flow.max_rate` per-flow caps and SimGrid-style `ResourcePolicy`: `shared` / `fatpipe` / `nonlinear` concurrency curves), capacity lease arbitration, and delayed snapshot views, verified against [C1–C9 minimal counterexamples](../../tests/integration/test_minimal_counterexamples.py) and [C10–C11 sharing policy counterexamples](../../tests/core/test_rate_policies.py).
- **7-Layer Standardized Block Catalog**: [infrarig/library](../../infrarig/library) provides **56** versioned blocks (including `command_ring_buffer@1`, `hier_collective@1`, `qos_controller@1`, `fault_profile@1`, `expert_cache_op@1`, `batch_fork@1`, `spec_batcher@1`, and `radix_prefix_cache@1`) and **7** hardware/composition templates spanning `operator`, `execution`, `device`, `comm`, `cluster`, and `workload` plus `node` templates, alongside the `v0.2A` sub-core CTA barrier provider ([subcore.py](../../infrarig/library/subcore.py)), all queryable in machine-readable JSON via `python -m infrarig.library` and `--layer`.
- **First-Principles Operators, Heterogeneous Hardware & Microbenchmark Calibration**: Provides vendor-neutral hardware abstractions (`DeviceSpec`: `GPU` / `NPU` / `TPU` and heterogeneous `NodeSpec`), extensible quantization rules (`DType` / `QuantPolicy.from_hf_config()`), model derivation (`ModelArch` with decoupled `moe_layers` / `dense_ffn_layers` & `moe_latent_size` Latent-MoE, `derive_layer_params()`, `EfficiencySpec.roofline()`, and full-stack device + host-RAM pinning budgeting via `estimate_memory_budget()`), and reusable per-layer CSV microbenchmark tooling (`CalibrationStore` / `build_bench_plan` / `run_microbench`).
- **Standalone Workspaces & Zero-Code Exports**: Engineers and agents assemble mixed-fidelity graphs via `Workspace`, `@subsystem`, `refine`, and `expand` while preserving `metadata.hierarchy`; compiled models replay standalone via `python -m infrarig <model.json>` and export Perfetto Trace JSON, collapsible hierarchical Mermaid/DOT topologies, and standalone SVG swimlanes (L1 visualization baseline).

- **Analytical Prediction, Hybrid Trace Replay, Native Constrained DSE & Deterministic Research Toolkit**: `v0.2A` provides the sub-core CTA barrier provider ([subcore.py](../../infrarig/library/subcore.py)) and static SASS scoreboard summaries; `v0.2B` provides Chakra-style hybrid trace replay and earliest-divergence attribution ([hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)); `v0.3A` provides agent-free two-layer native constrained DSE ([ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)) with constrained Pareto fronts, unanimous exclusions, minimax-regret shortlists, 1D/2D reversal-boundary bisection, and multi-stage bottleneck-shift attribution; `v0.3B` adds a two-layer deterministic research toolkit, parametric no-prior uncertainty sensitivity reporting ([uncertainty.py](../../infrarig/analysis/uncertainty.py)), first-principles `DraftMemorySpec` VRAM accounting, and the `python -m infrarig.research` CLI ([ARCHITECTURE_V03B.md](ARCHITECTURE_V03B.md)).

**Validated scope and explicit open bounds.** Phase 3 prospective blind holdouts for unseen operator shapes, WDDM VRAM spill root-cause isolation, mixed cold-prefix serving, and live colocation QoS have been revealed ([SUFFICIENCY.md#phase3-gates](../research/en/SUFFICIENCY.md#phase3-gates)). Phase 4 `v0.3A` (`5/5` gates) and `v0.3B` (6-variant multi-opt `5/6` gates; same-engine `llama.cpp` cross-model migration `Qwen3.8-27B → DeepSeek-R1-32B` **`4/4` exit gates PASS**, VRAM MAPE `1.47%`, post-1-probe makespan/TPOT MAPE `4.61% / 3.47%`, `K=2` regret `0.263% / 0.000%`) are complete. Phase 5 `v0.4` / `v0.4.1` completed four live validation arcs and two core upgrade cycles: (1) two dual-track RTX 5090 D Windows Strata cross-engine hybrid-MoE + zero-hint Blind External Coding Agent reveals ([Round-1](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [Round-2](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)), where `host_pin_overflow` predicted unpinned staging on `15/15` runs, lifting held-out envelope coverage `0/6 → 6/6` while the Round-2 Blind Agent adopted all new blocks natively (`0.008%` makespan regret); (2) an **8K–502K real Coding Agent long-context audit** ([V04_LONGCTX_AGENT_RESULTS.md](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md): 16 runs, 0 OOM, cold prefill `6.5%–14.0%` APE & `2.57%` 500K/8K scaling APE, exposing Turn-2 HiCache `write_through` `6,080 B/tok`, compressed QSA `page_size=64`, and QSA slope gaps); (3) vendor-neutral `v0.4.1` long-context & eviction upgrades (`radix_prefix_cache@1` with page-level tail eviction `evict_granularity="page"` & hybrid-SSM `lazy_branch_checkpoint`, async/threshold `tiered_cache@1`, sparse `topk_select_budget`, `effective_kv_page_size`, `Q8_0`, and cross-`K` `spec_accept_level_factor`) followed by a **prospective A/B/C multi-session KV/SSM/Radix eviction reveal** ([V041_LONGCTX_EVICTION_RESULTS.md](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md): 35 live requests falsifying `H_wt_min1`, `H_ssm_hard_evict`, and legacy flat cache `7,152%` APE while exposing hybrid-SSM lazy branching checkpoints on `f1` and PCIe Gen5 error cancellation). Remaining unverified boundaries include a clock-locked RTX 4070 Laptop follow-up (`V2-new-shapes` central MAPE `27.79%`), stateful cross-chunk / two-phase calibration in `expert_cache_op`, L1-hit base/slope calibration with NVTX PCIe traces, and real multi-GPU NVLink / multi-node InfiniBand & cluster failover. Next milestones advance **Phase 6 (`v0.5b` Multi-Node Cluster Extrapolation & Live Migration)**.

See [Simulation Principles](INFERENCE_SIMULATION_PRINCIPLES.md), [Workspace Guide](WORKSPACE.md), and [Model Library Spec](MODEL_LIBRARY.md).

## 2. Research Phases & Evolution

| Phase | Core Research Question | Key Deliverables & Criteria | Status |
|---|---|---|---|
| **0 · Scope & Positioning** | Which inference system decisions justify simulation? | Evidence boundaries, decision regret framework, and core design principles | Completed |
| **1 · Execution Semantics & Contract** | Can frameworks and hardware share unified time, lease, flow, and visibility semantics? | v0.1 core semantic contract and C1–C9 counterexample suite | Completed |
| **2 · Reference DES Kernel** | Can contention, cancellation, in-place overwrites, and in-flight rate updates stay strictly consistent? | Reference kernel, Heap/SimPy parity tests, and deterministic replay | Completed |
| **3 · Multi-scale modeling and validation** | What is the simplest adequate model for a given decision, and where does it fail? | [Operator comparisons, system sensitivity and independent holdouts](#sufficiency) scored for gains, regret and cost | **Completed (with explicit open bounds)** |
| **4 · Design space exploration and agent modeling** | When is an optimization worth developing? Where does fidelity matter? | Independent constrained search, ranking and reversal boundaries (`v0.3A` complete); deterministic research toolkit, migration audit, and VoI probe planning for external Coding Agents and engineers (`v0.3B` complete with explicit open bounds) | **Completed (`v0.3A` + `v0.3B`)** |
| **5 · Cross-Architecture Knowledge Transfer** | Do historical mechanisms, counterexamples, and signatures cut adaptation cost on unseen systems? | Same-engine `llama.cpp` cross-model migration (`4/4` PASS), two Strata + Blind Agent dual-track reveals (`0/6 → 6/6` held-out coverage), 8K–502K long-context Agent audit, `v0.4.1` universal Radix eviction base, and A/B/C multi-session eviction blind reveal complete | **Core Validation Complete (with Explicit Open Bounds)** |
| **6 · Cluster extrapolation and resilience** | Which deployment and recovery decisions can analytical models, transferred priors and partial calibration each support? | Bursts, periodic loads, degradation, rerouting and recovery, with tests of reversal conditions and minimal probes | Planned |
| **7 · Bootstrap Self-Optimization** | Can an agent use simulation loops to safely optimize the serving stack running the agent itself? | Independent gating, safe rollback, and full accounting of inference & switching overhead | Long-Term |

## 3. Release Capability Milestones

| Version | User-Facing Capabilities | Target Phases |
|---|---|---|
| **v0.1** | Assemble single- and multi-node topologies (operator pipelines, MoE EP, PD disaggregation, continuous batching, tiered caching, speculative decoding, open/closed workloads) in standalone Python workspaces using the 7-layer library and `@subsystem`, with optional CSV microbenchmark calibration, zero-code JSON replay, and L1 exports (Perfetto / Mermaid / DOT / SVG) | Phases 2–3 |
| **v0.2A · Analytical prediction** | Predict cost changes across unseen shapes and optimizations from algorithmic work, implementation paths and hardware resources. Select fidelity by decision sensitivity. Report assumptions, validity and simulation cost. See the [architecture draft](ARCHITECTURE_V02A.md) and [acceptance matrix](ARCHITECTURE_V02A.md#acceptance) | Phase 3 · [First results](../research/en/T4_T6_RESULTS.md) |
| **v0.2B · Measured comparison & hybrid trace replay** | Import profiles and traces, provide Chakra-style hybrid trace replay (locking unmodeled spans to measured durations while swapping candidate spans to analytical models) and scope-level earliest-divergence attribution, bridging operator plans and serving graphs | **Minimal core completed** ([hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)); supports Phase 4 attribution |
| **v0.3A · Simulator-native constrained DSE** | Agent-free two-layer native DSE specified in [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md): `infrarig/analysis/dse.py` (pure constrained Pareto, unanimous exclusion, minimax-regret shortlist, and 1D/2D reversal-boundary bisection) + `infrarig/library/dse.py` (`Workspace`/`Model`-native replay, `model_sha256` memoization, bottleneck-shift attribution, and coarse-to-fine screening). Historical [first_trial.py](../archive/FIRST_TRIAL.md) remains frozen for compatibility | **Completed & validated prospectively** (RTX 5090 D 12-candidate 3D blind holdout: `5/5` gates passed, `0.000%` regret, `83.33%` reduction, `2.563%` MAPE) |
| **v0.3B · Deterministic agent research toolkit** | Built atop `v0.3A` and `v0.2B` ([ARCHITECTURE_V03B.md](ARCHITECTURE_V03B.md)): `infrarig/analysis/research.py` (`model_diff` 6-class defect audit, hypothesis falsification, VoI probe ranking, 6-gate review report & L1 Markdown/SVG) + `infrarig/library/research.py` (`ModelProfile`, 4-tier operator migration & negative-transfer audit, heterogeneous `run_research_study`) + `python -m infrarig.research` CLI | **Completed & validated offline + live RTX 5090 D** (offline `-33.3%` VoI probes, `100%` recall; live 6-variant reveal `5/6` gates, `0.000%` makespan/TPOT `K=2` regret, honest Gate 2 `all_falsified`) |
| **v0.4** | Transfer structures, priors, counterexamples and failure conditions across architectures. Evaluate benefits and negative transfer. Synchronize graphical topology editing with user workspaces | Phase 5 |
| **v0.5a · Single-node colocation & fault injection** | `ResourcePolicy` (`shared` / `fatpipe` / `nonlinear`), `qos_controller@1` delayed-telemetry suppression loop, and `fault_profile@1` timed degradation/outage/recovery—validated live on RTX 5090 D SGLang and ready for Phase 3–4 single-node colocation DSE | **Single-GPU foundations completed** (supports Phases 3–4) |
| **v0.5b · Multi-node cluster extrapolation & live migration** | Evaluate multi-GPU NVLink + multi-node InfiniBand `hier_collective@1`, PD ratios, EP balancing, restarts, and Llumnix two-stage live KV migration (Pre-copy + Stop-and-copy), comparing zero-shot vs partially calibrated recommendations | Phase 6 (awaiting multi-node hardware validation) |
| **Future** | Self-hosted inference infrastructure bootstrap optimization, cross-generation state handoff, and safe rollback | Phase 7 |

<a id="first-trial"></a>

### Historical comparison cases & archives

Early single-trial comparisons used the external-callback helper [first_trial.py](../archive/FIRST_TRIAL.md) (decoupled from the simulator and kept immutable for frozen-hash compatibility). Full workspace-native constrained DSE is delivered under [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md).

- **Strata expert prefetch & Grouped GEMM V3:** In the first Strata reveal, both models abstained and neither measured state had a unique winner. Grouped GEMM vector-load V3 exceeded the frozen variability limit on both loads. [Strata protocol (zh)](../../experiments/strata/FIRST_TRIAL_PROTOCOL.md) · [Strata results (zh)](../../experiments/strata/FIRST_TRIAL_RESULTS.md) · [V3 protocol (zh)](../../experiments/grouped/V3_PROTOCOL.md) · [V3 results (zh)](../../experiments/grouped/V3_RESULTS.md)

<a id="evoengine-case"></a>

- **EvoEngine/Qwen4 two-bucket comparison (archived):** In the prospectively frozen trial, InfraRig's first choice of pre-capturing the 1536-token bucket beat the net-busy-time baseline choice of on-demand capture for 1024 tokens in all three blocks (median paired mean-TTFT reduction **20.88%**, below the frozen **30.67%–35.74%** range). Retained as a replayable ranking and gain-error regression. [Frozen protocol (zh)](../../experiments/evoengine/QWEN_CAMPAIGN_PROTOCOL.md) · [Device results (zh)](../../experiments/evoengine/QWEN_CAMPAIGN_RESULTS.md)

<a id="sufficiency"></a>

### Phase 3 validation summary · Model sufficiency for decisions

Study two isolated serving-sensitive errors and host backpressure, study one validated minimal operator physics (sub-core CTA barrier hiding and static SASS scoreboards), and study three evaluated unseen-shape, serving, and colocation generalization through prospective blind holdouts. Full ablations and offline rerun commands live in [SUFFICIENCY.md](../research/en/SUFFICIENCY.md) and the [holdout manifest](../../experiments/validation/holdout_manifest.json):

1. **Unseen operator shapes (`V2-new-shapes`, RTX 4070 Laptop):** Stability (rel MAD `0.357%`), direction (`4/4 = 100%`), 3% screening regret (`0.00%`), and solve time passed; central 6-pt MAPE was **`27.79%`** (above the `20%` bar, with post-hoc diagnostics catching a mid-run SM `1980→2475 MHz` boost) and consensus abstained, left open for a clock-locked rerun. [Protocol](../../experiments/grouped/V2_SHAPES_PROTOCOL.md) · [Results](../../experiments/grouped/V2_SHAPES_RESULTS.md)
2. **`8192` root cause & `v0.2B` hybrid replay (RTX 5090 D, PASS):** All 4 `nsys 2026.1.3` traces hit `0` cross-domain violations; a `2×2` causal intervention proved the `+532.8 ms` residual is **silent Windows WDDM/WSL2 VRAM spill / residency eviction** (freeing `2.28 GiB` sped up `8192` by `-920.4 ms`; zero-fit overflow term explains **`111.1%`** residual). Minimal `v0.2B` [hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py) passed `Heap/SimPy` parity and exact-conservation divergence checks. [Diagnosis (zh)](../research/zh/PREFILL_8192_DIAGNOSIS.md)
3. **Serving & colocation blind holdouts (RTX 5090 D, both revealed):** `service-mixed-cold` (`strict_0.89` `3/3` ordering & `0.0%` regret, `central_0.90` MAPE `16.65%`, unanimous exclusion of `8192`; [Results](../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md)) and `coloc-qos-unseen` (`central`/`pessimistic` **`100% (6/6)`** joint SLO accuracy & `0.0%` regret picking `h9.5_s6500`, `h9.5` vs `h11.0` cliff reproduced `3/3`; [Results](../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)).

Building on these holdouts, Phase 4 `v0.3A` ([Protocol](../../experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md) · [Results](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)), `v0.3B` ([Architecture](ARCHITECTURE_V03B.md) · [Multi-Opt Results](../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md) · [Cross-Model Migration Results](../../experiments/qwen/V03B_MIGRATION_RESULTS.md)), and Phase 5 `v0.4` / `v0.4.1` cross-engine Strata dual-track reveals ([Round-1](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [Round-2](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)), 8K–502K long-context Agent audit ([Results](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md)), and multi-session eviction blind reveal ([Results](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)) are complete, and the catalog now stands at **56** versioned blocks. Development continues toward **`v0.5b` (Multi-Node Cluster Extrapolation & Live Migration)** while keeping the DES contract stable and unverified bounds explicit.

<a id="predictive-track"></a>

### Near-term evaluation and research cases

| Track | Evidence of progress |
|---|---|
| v0.2A | Freeze inputs, models, forecasts and compute budget. Compare latency error, direction of gains, bottlenecks and simulation time per design with a fixed-efficiency baseline on independently held-out shapes and implementations. Mark unmeasured forecasts as awaiting validation |
| v0.2B | Reconstruct timing boundaries and review the earliest divergence and competing explanations. Preserve raw anomalies and evaluate corrections on fresh holdouts |
| v0.3A · Constrained DSE | Compare with declared simple rules and random baselines under matched quality, service, workload, and measurement budgets; report unanimous exclusions, minimax-regret shortlists, candidate reduction, reversal boundaries, and verification cost |
| v0.3B | Compare against a human-authored workspace given the same evidence and budget. Check whether the agent cuts modeling or measurement cost while preserving decision quality |

<a id="t4-t6"></a>

### v0.2A first round and original acceptance targets

[T0–T3](ARCHITECTURE_V02A.md#reference) were followed by grouped plans, the T5 retrospective and the first T6 V2 reveal. The [results and reproduction steps](../research/en/T4_T6_RESULTS.md) and [post-reveal diagnosis](../research/en/T6_DIAGNOSIS.md) distinguish execution, measurement and model errors. The table preserves the original sequence. See the [sufficiency study](#sufficiency) for current priorities.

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

L1–L3 here describe visualization only. Simulation and search always run independently through the CLI and Python workspaces. Until `v0.3B` autonomous workflows stabilize, keep L2/L3 web frontends and Phase 7 bootstrap deferred and continue relying on L1 exports.

| Tier | Capabilities | Target Milestone | Design Principle |
|---|---|---|---|
| **L1 · Standard Trace & Static Diagrams** | Export Perfetto / Chrome Trace JSON (with causal flow arrows, `Visibility` instant markers, and `scope`-grouped lanes), layered Mermaid/DOT graphs (`@subsystem` collapse + physical resource bindings), and zero-dependency SVG swimlanes | **v0.1 (Built-in)** | Zero frontend overhead; integrates directly with Perfetto & Graphviz workflows |
| **L2 · Read-Only Inspector & Review Workbench** | Lightweight local web viewer: click-through `@subsystem` drill-down, shared-resource highlighting, synchronized topology + trace timeline, real-vs-sim trace divergence locator (v0.2), plus structural diff, competing hypothesis & measurement approval panels (v0.3) | v0.2–v0.3 | Clarifies exact structural edits and supporting evidence during calibration & decision review |
| **L3 · What-If Tuning & Visual Wiring** | Direct hardware/workload parameter sliders and per-subsystem granularity switches with instant re-simulation (v0.3–v0.4); standalone frontend topology editor synced with Python workspaces once contracts stabilize (v0.4+) | v0.3–v0.4+ | Preserves "code/agent generates parameterized structure; canvas accelerates inspection and tuning" |

## 5. Cross-Cutting Research & Engineering Principles

- **End-to-End Traceability**: Models and reports trace back to block versions, hardware/software configs, traffic and fault regimes, timing definitions, calibration provenance, and correlation IDs.
- **Separation of Evidence, Hypotheses, Calibration, and Scoring**: Raw trace slices, structural hypotheses, parameter fits, and held-out evaluations remain strictly isolated, keeping competing explanations and canceling sub-errors explicit.
- **Contract-Driven Evolution**: Follow `Contract Definition → Reference Implementation → Independent Evidence → Contract Revision`, gating every semantic or structural update on cross-component and counterexample regression suites.
