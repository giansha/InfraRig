<div align="center">

[中文](../zh/ROADMAP.md) | English

</div>

# InfraRig Research & Development Roadmap

InfraRig lets engineers and AI agents explore designs before buying hardware, implementing an optimization, or deploying a service. They can build white-box and grey-box models from hardware specifications, algorithms, implementation assumptions, and expected traffic. Once a system exists, they can align traces, diagnose discrepancies, and test optimizations. Both tracks cover steady service, bursts, closed-loop conversations, mixed request lengths, link degradation, and recovery.

> **Milestones track independently verifiable capabilities.** v0.1 defines the deterministic kernel and baseline catalog. Subsequent milestones follow a disciplined loop: `upstream reference source inspection → vendor-neutral structural invariant extraction → prospectively frozen blind holdout reveal` (see the [Simulator & Engine Source Survey](../research/en/SIMULATOR_SURVEY.md)). Prediction can proceed without target hardware, calibration data, or an agent.

## 1. Current capabilities (0.2.0.dev6)

InfraRig already ships the deterministic reference kernel, 7-layer composable standard catalog, and user workspace compilation pipeline:

- **Deterministic Kernel & Dual-Backend Parity**: Implements the [v0.1 Core Contract](ARCHITECTURE_V01.md) across `HeapScheduler` and `SimPyScheduler`, exact rational flow rate solving (including `Flow.max_rate` per-flow caps and SimGrid-style `ResourcePolicy`: `shared` / `fatpipe` / `nonlinear` concurrency curves), capacity lease arbitration, and delayed snapshot views, verified against [C1–C9 minimal counterexamples](../../tests/integration/test_minimal_counterexamples.py) and [C10–C11 sharing policy counterexamples](../../tests/core/test_rate_policies.py).
- **7-Layer Standardized Block Catalog**: [infrarig/library](../../infrarig/library) provides **62** versioned blocks (including `command_ring_buffer@1`, `hier_collective@1`, `qos_controller@1`, `qos_escalation_controller@1`, `fault_profile@1`, `live_kv_migrator@1`, `pd_router@1`, `pd_prefill_endpoint@1`, `pd_decode_endpoint@1`, `migration_driver@1`, `expert_cache_op@1`, `batch_fork@1`, `spec_batcher@1`, and `radix_prefix_cache@1`) and **7** hardware/composition templates spanning the 6 dynamic layers (`operator`, `execution`, `device`, `comm`, `cluster`, `workload`) plus 3-scale static resource/hardware templates, alongside the `v0.2A` zero-dependency rational sub-core CTA barrier provider ([subcore.py](../../infrarig/library/subcore.py)), all queryable in machine-readable JSON via `python -m infrarig.library` and `--layer`.
- **First-Principles Operators, Heterogeneous Hardware & Microbenchmark Calibration**: Provides vendor-neutral hardware abstractions (`DeviceSpec`: `GPU` / `NPU` / `TPU` and heterogeneous `NodeSpec`), extensible quantization rules (`DType` / `QuantPolicy.from_hf_config()`), model derivation (`ModelArch` with decoupled `moe_layers` / `dense_ffn_layers`, `moe_latent_size` Latent-MoE & `effective_kv_page_size()`, `derive_layer_params()`, `EfficiencySpec.roofline()`, and full-stack device + host-RAM pinning budgeting via `estimate_memory_budget()`), and reusable per-layer CSV microbenchmark tooling (`CalibrationStore` / `build_bench_plan` / `run_microbench`).
- **Standalone Workspaces & Zero-Code Exports**: Engineers and agents assemble mixed-fidelity graphs via `Workspace`, `@subsystem`, `refine`, and `expand` while preserving `metadata.hierarchy`; compiled models replay standalone via `python -m infrarig <model.json>` and export Perfetto Trace JSON, collapsible hierarchical Mermaid/DOT topologies, and standalone SVG swimlanes (L1 visualization baseline).
- **Analytical Prediction, Hybrid Trace Replay, Native Constrained DSE & Deterministic Research Toolkit**: `v0.2A` provides the sub-core CTA barrier provider ([subcore.py](../../infrarig/library/subcore.py)) and static SASS scoreboard summaries; `v0.2B` provides Chakra-style hybrid trace replay and earliest-divergence attribution ([hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)); `v0.3A` provides agent-free two-layer native constrained DSE ([ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)) with constrained Pareto fronts, unanimous exclusions, minimax-regret shortlists, 1D/2D reversal-boundary bisection, and multi-stage bottleneck-shift attribution; `v0.3B` adds a two-layer deterministic research toolkit, parametric no-prior uncertainty sensitivity reporting ([uncertainty.py](../../infrarig/analysis/uncertainty.py)), first-principles `DraftMemorySpec` VRAM accounting, and the `python -m infrarig.research` CLI ([ARCHITECTURE_V03B.md](ARCHITECTURE_V03B.md)).

**Validated scope and explicit open bounds.** Phase 3 prospective blind holdouts for unseen operator shapes, WDDM VRAM spill root-cause isolation, mixed cold-prefix serving, and live colocation QoS have been revealed ([SUFFICIENCY.md#phase3-gates](../research/en/SUFFICIENCY.md#phase3-gates)). Phase 4 `v0.3A` (`5/5` gates) and `v0.3B` (6-variant multi-opt `5/6` gates; same-engine `llama.cpp` cross-model migration `Qwen3.8-27B → DeepSeek-R1-32B` **`4/4` exit gates PASS**, VRAM MAPE `1.47%`, post-1-probe makespan/TPOT MAPE `4.61% / 3.47%`, `K=2` regret `0.263% / 0.000%`) are complete. Phase 5 `v0.4` / `v0.4.1` completed four live validation arcs and two core upgrade cycles: (1) two dual-track RTX 5090 D Windows Strata cross-engine hybrid-MoE + zero-hint Blind External Coding Agent reveals ([Round-1](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [Round-2](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)), lifting held-out envelope coverage `0/6 → 6/6` (`0.008%` Blind Agent makespan regret); (2) an **8K–502K real Coding Agent long-context audit** ([V04_LONGCTX_AGENT_RESULTS.md](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md): 16 runs, 0 OOM, cold prefill `6.5%–14.0%` APE & `2.57%` 500K/8K scaling APE); and (3) vendor-neutral `v0.4.1` long-context & eviction upgrades (`radix_prefix_cache@1` with page-level tail eviction `evict_granularity="page"` & hybrid-SSM `lazy_branch_checkpoint`, async/threshold `tiered_cache@1`, sparse `topk_select_budget`, `effective_kv_page_size`, `Q8_0`, and cross-`K` `spec_accept_level_factor`) validated in the **A/B/C multi-session KV/SSM/Radix eviction reveal** ([V041_LONGCTX_EVICTION_RESULTS.md](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)). Following the [External Reference Gap Audit](../research/en/SIMULATOR_SURVEY.md#gap-audit), `v0.4.2` closed the 4 partially absorbed single-node mechanisms, and Phase 6 `v0.5b` (Multi-Node Cluster Extrapolation, Live Migration & Resilience) completed its 62-block catalog, Tier-A public benchmark & real H800 Chrome trace 3-tier accuracy cross-checks (Prefill/Decode calibrated wall error `-1.16% / +2.15%`, 8-stage MAPE `0.71% / 2.80%`), and Tier-B zero-hint Blind External Coding Agent evaluation (`100.0 / 100.0`, `0.000%` regret), while keeping physical multi-node hardware reveal, the clock-locked RTX 4070 Laptop rerun, and long-context L1 NVTX trace calibration explicitly tracked.

See [Simulation Principles](INFERENCE_SIMULATION_PRINCIPLES.md), [Workspace Guide](WORKSPACE.md), [Model Library Spec](MODEL_LIBRARY.md), and [Simulator & Engine Source Survey](../research/en/SIMULATOR_SURVEY.md).

## 2. Research Phases & Evolution

| Phase | Core Research Question | Key Deliverables & Criteria | Status |
|---|---|---|---|
| **0 · Scope & Positioning** | Which inference system decisions justify simulation? | Evidence boundaries, decision regret framework, and core design principles | Completed |
| **1 · Execution Semantics & Contract** | Can frameworks and hardware share unified time, lease, flow, and visibility semantics? | v0.1 core semantic contract and C1–C9 counterexample suite | Completed |
| **2 · Reference DES Kernel** | Can contention, cancellation, in-place overwrites, and in-flight rate updates stay strictly consistent? | Reference kernel, Heap/SimPy parity tests, and deterministic replay | Completed |
| **3 · Multi-scale modeling and validation** | What is the simplest adequate model for a given decision, and where does it fail? | [Operator comparisons, system sensitivity and independent holdouts](#sufficiency) scored for gains, regret and cost | **Completed (with explicit open bounds)** |
| **4 · Design space exploration and agent modeling** | When is an optimization worth developing? Where does fidelity matter? | Native constrained search, ranking and reversal boundaries (`v0.3A`); deterministic research toolkit, migration audit, and VoI probe planning for external Coding Agents and engineers (`v0.3B`) | **Completed (`v0.3A` + `v0.3B`)** |
| **5 · Cross-Architecture Transfer & Long-Context/Offload Base** | Do structural invariants, counterexamples, and signatures cut adaptation cost across models, engines, and 500K context scales? | Same-engine cross-model migration (`4/4` PASS), two Strata + Blind Agent reveals, `v0.4.1` hierarchical Radix eviction base, 500K audit, and `v0.4.2` single-node 4-mechanism residual closure complete | **Completed (`v0.4`–`v0.4.2`, with Explicit Hardware Follow-Up Bounds)** |
| **6 · Cluster Extrapolation, Live Migration & Resilience** | Which multi-GPU/multi-node deployment, autoscaling, and failover decisions can single-node priors plus distributed invariants support? | Absorbed Llumnix two-stage live KV migration, small-message protocol/launch skew & EP straggler amplification, Koordinator throttle→migrate loops, and `xPyD` PD routing; completed Tier-A public benchmark cross-checks & Tier-B zero-hint Blind Agent trial ([ARCHITECTURE_V05B.md](ARCHITECTURE_V05B.md) · [Report](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)) | **Base & Tier-A/B validation completed (pending physical multi-node hardware)** |
| **7 · Interactive Workbench & Bootstrap Self-Optimization** | How to streamline human-agent trace/DSE review once block contracts stabilize, and safely self-optimize live serving stacks? | L2/L3 interactive review workbench (`v0.6`); gated online bootstrap optimization with safe rollback | Medium- to Long-Term |

## 3. Release Capability Milestones

| Version | User-Facing Capabilities | Target Phases & Status |
|---|---|---|
| **v0.1** | Assemble single- and multi-node topologies in standalone Python workspaces using the 7-layer library and `@subsystem`, with optional CSV microbenchmark calibration, zero-code JSON replay, and L1 exports (Perfetto / Mermaid / DOT / SVG) | Phases 2–3 · **Completed** |
| **v0.2A · Analytical prediction** | Predict cost changes across unseen shapes and optimizations from algorithmic work, implementation paths, and hardware resources (native rational [subcore.py](../../infrarig/library/subcore.py) and static SASS scoreboards). See [architecture draft](ARCHITECTURE_V02A.md) | Phase 3 · **Completed** (4070 clock-locked rerun open) |
| **v0.2B · Measured comparison & hybrid trace replay** | Chakra-style hybrid trace replay (locking unmodeled spans to measured durations while swapping candidate spans to analytical models) and scope-level earliest-divergence attribution ([hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)) | Phases 3–4 · **Completed** |
| **v0.3A · Simulator-native constrained DSE** | Agent-free two-layer native DSE ([ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)): constrained Pareto, unanimous exclusion, minimax-regret shortlists, 1D/2D reversal-boundary bisection, and bottleneck-shift attribution | Phase 4 · **Completed** (5090 D 3D holdout `5/5` PASS, `0.000%` regret) |
| **v0.3B · Deterministic agent research toolkit** | Two-layer deterministic research toolkit, parametric uncertainty envelopes ([uncertainty.py](../../infrarig/analysis/uncertainty.py)), and `python -m infrarig.research` CLI ([ARCHITECTURE_V03B.md](ARCHITECTURE_V03B.md)) | Phase 4 · **Completed** (multi-opt `5/6`, cross-model migration `4/4` PASS) |
| **v0.4 / v0.4.1 · Cross-engine offload & hierarchical Radix eviction** | CPU/GPU hybrid MoE expert caching (`expert_cache_op@1`), host pinned-RAM audit, hierarchical Radix prefix tree (`radix_prefix_cache@1` with page-level tail trimming & hybrid-SSM lazy fork checkpoints), async/threshold write-through, and sparse indexer Top-K costs | Phase 5 · **Completed** (two Strata + Blind Agent reveals, 500K audit & A/B/C eviction reveal complete) |
| **v0.4.2 · Single-node & long-context residual closure** | Closed 4 partially absorbed single-node mechanisms: multi-request mixed-batch exact quadratic attention (7-tuple `prefill_slices` / `balanced`), admission `watermark_pages` & `swap/recompute` preemption, stateful cross-step `expert_cache_op` warming & demand/prefetch isolation, and sector alignment / in-flight caps + `GraphCaptureMemorySpec` | Phase 5 Capstone · **Completed** |
| **v0.5a · Single-node colocation & fault injection** | `ResourcePolicy` (`shared` / `fatpipe` / `nonlinear`), `qos_controller@1` delayed-telemetry suppression loop, and `fault_profile@1` timed degradation/outage/recovery | Phases 3–4 · **Single-Node Base Completed** (live SGLang verified) |
| **v0.5b · Multi-node cluster extrapolation, live migration & resilience** | [ARCHITECTURE_V05B.md](ARCHITECTURE_V05B.md): Llumnix two-stage live KV migration (`live_kv_migrator@1` + `migration_driver@1`), small-message protocol steps / multi-rank launch skew / reverse ACK overhead & EP straggler amplification, two-tier throttle→migrate governance (`qos_escalation_controller@1`), and `xPyD` PD routing (`pd_router@1` / `pd_prefill_endpoint@1` / `pd_decode_endpoint@1`) | Phase 6 · **Base & Tier-A/B validation completed** ([Report](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md); explicitly separating extrapolation vs. live multi-node validation) |
| **v0.6+ · Interactive workbench & bootstrap optimization** | L2 trace-alignment review workbench and L3 visual parameter/workspace sync; Phase 7 self-hosted serving bootstrap optimization with safe rollback | Phase 7 · Medium/Long-Term |

<a id="next-milestones"></a>

## 4. Upcoming Execution Plan: From Single-Node Residual Closure (`v0.4.2`) to Cluster Resilience (`v0.5b`)

Guided by the [External Simulator & Engine Gap Audit](../research/en/SIMULATOR_SURVEY.md#gap-audit), upcoming execution upholds three non-negotiable invariants—**zero `core/` or `assembly/` intrusion, stdlib-only exact rational execution, and zero vendor/engine magic constants**—across two ordered stages and six sub-milestones:

### Step 1: Phase 5 Capstone · `v0.4.2` Single-Node, Long-Context & Offload Residual Closure (Completed)

Before instantiating single-node subsystems across 8–64 device cluster graphs, close the four single-node structural approximations surfaced during Phases 3–5:

| Sub-Milestone | Absorbed Upstream Mechanism | Target Modules & Block Contracts | Falsifiable Acceptance Criteria |
|---|---|---|---|
| **M4.2-1 · Exact Mixed-Batch Attention & Preemption Completeness** | **Vidur** quadratic chunked-prefill aggregation ($\sum p_i^2$ causal-pair conservation) & `watermark` reserve; **vLLM / SGLang** Swap vs. Recompute preemption | `batching.py` (optional `watermark_pages`, `preemption_mode="recompute"\|"swap"`, and exact per-request causal-pair / RMS chunk propagation) + `attention.py` | Bit-exact 1-request backward parity; eliminates `2×` quadratic overcounting on multi-request mixed prefills; separates PCIe L2 swap vs. full prefill recompute by order of magnitude at 128K+ pool exhaustion with strict lease conservation (`Heap == SimPy`) |
| **M4.2-2 · Stateful Cross-Step Expert Warming & Demand/Prefetch Isolation** | **gem5** `mshr_queue.cc` (`demandReserve` foreground protection) + **FlexGen / Strata** cross-step working-set convergence | `moe.py` (`expert_cache_op@1` optional cross-step residency state evolution, cold/warm two-phase link rates, and foreground demand reservation weights) + `library/research.py` two-phase calibration helper | Reproduces cold unpinned chunk-to-warm decode hit-rate/throughput convergence without magic constants; closes phase-asymmetry error on frozen Strata R2 slices and identifies negative-optimization prefetch thresholds |
| **M4.2-3 · Sector Alignment Amplification, In-Flight Caps & Graph-Capture Memory** | **GPGPU-Sim** 32B sector alignment amplification & `mshr_table` Little's Law bandwidth cap; **vLLM / SGLang** device-graph pool planner | `arch.py` (`estimate_memory_budget()` optional `GraphCaptureMemorySpec`) + optional minimum-transaction alignment & in-flight bandwidth-delay product ceiling helpers | Covers multi-bucket device-graph VRAM reserves from model geometry without ad-hoc constants; derives ultra-sparse MoE tile and shallow-queue DMA bandwidth limits from physical parameters; includes long-context L1 base/slope & clock-locked microbench follow-ups |

### Step 2: Phase 6 Primary Track · `v0.5b` Multi-Node Cluster Extrapolation, Live Migration & Resilience

Atop the hardened `v0.4.2` single-node blocks and `v0.5a` colocation primitives, add the communication skew, live stateful migration, and two-tier governance blocks governing distributed serving:

| Sub-Milestone | Absorbed Upstream Mechanism | New / Extended Blocks & Modules | Falsifiable Acceptance Criteria |
|---|---|---|---|
| **M5b-1 · Protocol Latency Steps, Multi-Rank Skew & EP Straggler Amplification** | **SimGrid** SMPI/LV08 (Eager→Rendezvous latency steps & reverse ACK cross-traffic) + **Vidur** multi-GPU launch skew + **ASTRA-sim** straggler amplification | `collective.py` / `comm_ops.py` / `hier_collective.py` (piecewise protocol latency steps, reverse control cross-traffic ratio, multi-rank barrier skew terms, and `routing_skew`-driven straggler rank traffic/compute amplification) | Full backward parity at 1 rank / zero skew; reproduces bottleneck transitions between latency/skew-dominated small-batch Decode MoE All-to-All and bandwidth/straggler-dominated large-batch Prefill |
| **M5b-2 · Llumnix Two-Stage Live KV Migration (`live_kv_migrator@1`)** | **Llumnix** live load balancing & pre-failover draining (Stage 1 iterative concurrent Pre-copy + Stage 2 Stop-and-copy freeze) | New standard block `live_kv_migrator@1` (built on `Borrow(READ)` + shared NIC `Flow` + target `Allocate` / source `Retire`, supporting coupled recurrent-state slot handoff and safe abort rollback) | Verifies uninterrupted source decode during Stage 1, dynamic NIC bandwidth sharing, exact Stage 2 Stop-and-copy accounting as a single TPOT spike, and zero-leak source fallback upon target exhaustion or link outage (backed by minimal counterexample suite) |
| **M5b-3 · Throttle→Migrate Two-Tier Governance & Cluster Constrained DSE** | **Alibaba Koordinator** sustained-breach eviction escalation + InfraRig `v0.3A/B` constrained DSE & VoI probe planner | `cluster_control.py` (`qos_controller@1` optional sustained-breach escalation port) + reference cluster DSE studies (**PD instance ratio × TP/EP degree × burst/tidal live migration × link degradation / instance restart**) | Produces replayable cluster Pareto fronts, reversal boundaries, and minimal VoI hardware probe plans; evaluates a **zero-hint Blind External Coding Agent** on cluster architecture selection; explicitly tags outputs as `single-node calibrated + analytical cluster extrapolation` until multi-node hardware reveal |

---

## 5. Historical Cases & Completed Validation Summary

<a id="first-trial"></a>

### Historical comparison cases & archives

Early single-trial comparisons used the external-callback helper [first_trial.py](../archive/FIRST_TRIAL.md) (decoupled from the simulator and kept immutable for frozen-hash compatibility). Full workspace-native constrained DSE is delivered under [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md).

- **Strata expert prefetch & Grouped GEMM V3:** In the first Strata reveal, both models abstained and neither measured state had a unique winner. Grouped GEMM vector-load V3 exceeded the frozen variability limit on both loads. [Strata protocol (zh)](../../experiments/strata/FIRST_TRIAL_PROTOCOL.md) · [Strata results (zh)](../../experiments/strata/FIRST_TRIAL_RESULTS.md) · [V3 protocol (zh)](../../experiments/grouped/V3_PROTOCOL.md) · [V3 results (zh)](../../experiments/grouped/V3_RESULTS.md)

<a id="evoengine-case"></a>

- **EvoEngine/Qwen4 two-bucket comparison (archived):** In the prospectively frozen trial, InfraRig's first choice of pre-capturing the 1536-token bucket beat the net-busy-time baseline choice of on-demand capture for 1024 tokens in all three blocks (median paired mean-TTFT reduction **20.88%**, below the frozen **30.67%–35.74%** range). Retained as a replayable ranking and gain-error regression. [Frozen protocol (zh)](../../experiments/evoengine/QWEN_CAMPAIGN_PROTOCOL.md) · [Device results (zh)](../../experiments/evoengine/QWEN_CAMPAIGN_RESULTS.md)

<a id="sufficiency"></a>

### Phases 3–5 validation summary · Model sufficiency, DSE, and cross-architecture transfer

Study two isolated serving-sensitive errors and host backpressure, study one validated minimal operator physics (sub-core CTA barrier hiding and static SASS scoreboards), and study three evaluated unseen-shape, serving, and colocation generalization through prospective blind holdouts. Full ablations and offline rerun commands live in [SUFFICIENCY.md](../research/en/SUFFICIENCY.md) and the [holdout manifest](../../experiments/validation/holdout_manifest.json):

1. **Unseen operator shapes (`V2-new-shapes`, RTX 4070 Laptop):** Stability (rel MAD `0.357%`), direction (`4/4 = 100%`), 3% screening regret (`0.00%`), and solve time passed; central 6-pt MAPE was **`27.79%`** (above the `20%` bar, with post-hoc diagnostics catching a mid-run SM `1980→2475 MHz` boost) and consensus abstained, tracked under `M4.2-3` for a clock-locked rerun. [Protocol](../../experiments/grouped/V2_SHAPES_PROTOCOL.md) · [Results](../../experiments/grouped/V2_SHAPES_RESULTS.md)
2. **`8192` root cause & `v0.2B` hybrid replay (RTX 5090 D, PASS):** All 4 `nsys 2026.1.3` traces hit `0` cross-domain violations; a `2×2` causal intervention proved the `+532.8 ms` residual is **silent Windows WDDM/WSL2 VRAM spill / residency eviction** (freeing `2.28 GiB` sped up `8192` by `-920.4 ms`; zero-fit overflow term explains **`111.1%`** residual). Minimal `v0.2B` [hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py) passed `Heap/SimPy` parity and exact-conservation divergence checks. [Diagnosis (zh)](../research/zh/PREFILL_8192_DIAGNOSIS.md)
3. **Serving & colocation blind holdouts (RTX 5090 D, both revealed):** `service-mixed-cold` (`strict_0.89` `3/3` ordering & `0.0%` regret, `central_0.90` MAPE `16.65%`, unanimous exclusion of `8192`; [Results](../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md)) and `coloc-qos-unseen` (`central`/`pessimistic` **`100% (6/6)`** joint SLO accuracy & `0.0%` regret picking `h9.5_s6500`, `h9.5` vs `h11.0` cliff reproduced `3/3`; [Results](../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)).
4. **Native DSE, cross-model/cross-engine transfer, 500K long-context eviction & multi-node cluster extrapolation:** Phase 4 `v0.3A` ([Protocol](../../experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md) · [Results](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)) and `v0.3B` ([Architecture](ARCHITECTURE_V03B.md) · [Multi-Opt Results](../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md) · [Cross-Model Migration Results](../../experiments/qwen/V03B_MIGRATION_RESULTS.md)), Phase 5 two-round Strata + Blind Agent reveals ([Round-1](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [Round-2](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)), 8K–502K long-context Agent audit ([Results](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md)), and multi-session eviction blind reveal ([Results](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)), together with Phase 6 `v0.5b` multi-node cluster/migration/PD base ([ARCHITECTURE_V05B.md](ARCHITECTURE_V05B.md) · [Report](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md), including real DeepSeek H800 3-tier trace validation & `100.0/100.0` zero-hint Blind Agent trial), are all complete across **62** versioned blocks.

<a id="predictive-track"></a>

### Ongoing evaluation criteria

| Track | Evidence of progress |
|---|---|
| v0.2A / v0.4.2 | Freeze inputs, models, forecasts, and compute budget. Compare latency error, direction of gains, bottlenecks, and simulation time per design against coarse baselines across held-out shapes, implementations, mixed batches, or offload regimes. Mark unmeasured forecasts as awaiting validation |
| v0.2B | Reconstruct timing boundaries and review the earliest divergence and competing explanations. Preserve raw anomalies and evaluate corrections on fresh holdouts |
| v0.3A · Constrained DSE | Compare with declared simple rules and random baselines under matched quality, service, workload, and measurement budgets; report unanimous exclusions, minimax-regret shortlists, candidate reduction, reversal boundaries, and verification cost |
| v0.3B / v0.5b | Compare against reference workspaces and zero-hint external Coding Agents under identical evidence and budgets; verify whether the toolkit and blocks cut modeling/measurement cost while keeping empirical scope vs. cluster extrapolation explicit |

<a id="t4-t6"></a>

### v0.2A first round and original acceptance targets

[T0–T3](ARCHITECTURE_V02A.md#reference) were followed by grouped plans, the T5 retrospective, and the first T6 V2 reveal. The [results and reproduction steps](../research/en/T4_T6_RESULTS.md) and [post-reveal diagnosis](../research/en/T6_DIAGNOSIS.md) distinguish execution, measurement, and model errors (including the reuse boundaries of the historical optional TileSight adapter). The table preserves the original sequence. See the [Upcoming Execution Plan](#next-milestones) for active priorities.

| Stage | Work | Acceptance |
|---|---|---|
| Start of T4 | Audit prior measurements and reserve unseen T6 candidates | Record known cases, holdout boundaries and outcomes excluded from development. Freeze forecasts separately before reveal |
| T4A · dev2 | [G1–G5 expressibility probes](ARCHITECTURE_V02A.md#t4-t5) | Document native or optional backend support, adaptation or gaps for each probe. Verify weight identity and traversal before adding a cache model |
| T4B/C · dev3 | Substitute Matmul and GroupedMatmul providers in the EP workspace and add a synthetic NPU control | Replay finite materialized shapes first. Check topology, precision, useful work, group release and unique accounting. Validate replay of on-demand shapes separately. Synthetic targets test portability only |
| T5A/B · dev4 | Reconstruct Exact-V and FP4 PV fusion, quantization and pipelines from source | Separate saved work from added repacking, scales, quantization, multi-component MMA and residency costs |
| T5C · dev5 | Revisit a known slowdown | Report kernel and serving errors separately across B0–B3, direction, reversals and unresolved causes. Use known results only for regression |
| T6 · dev6 | [Freeze, measure independently and score](ARCHITECTURE_V02A.md#blind-test) | Prioritize unseen Grouped GEMM mappings and routes, then Qwen4 chunks × concurrency, with Strata ordering as a transfer check. Compare error, rankings, regret, coverage and simulation cost against fixed efficiency. Keep unmeasured claims pending |

Report analytical, zero-shot target, and calibrated paths separately under the [library evidence rules](MODEL_LIBRARY.md#prediction-evidence). Classify validation by what was actually held out:

- **Exact-V versus FP4 PV (known regression).** Check the effects of repacking, quantization, and extra compute here. Reserve unseen implementations for new blind tests.
- **Prefill chunks of 1024–8192 and 8K–512K long contexts.** How do operator shape, launch amortization, hierarchical Radix eviction, scratch memory, and queues jointly shape recommendations?
- **DFlash block size and concurrency.** When does speculative decoding improve SLO-compliant Goodput across acceptance distributions and state budgets?

Keep Strata expert prefetch and multi-node MoE as structurally distinct transfer and cluster extrapolation checks. Fitting a known single-GPU case cannot establish predictive accuracy across hardware or multi-node clusters.

## 6. Visualization & Human-Interactive Progression (L1 / L2 / L3)

L1–L3 here describe visualization only. Simulation and search always run independently through the CLI and Python workspaces. Until `v0.4.2` and `v0.5b` block contracts stabilize, keep L2/L3 web frontends and Phase 7 online bootstrap deferred and rely on zero-dependency L1 exports to avoid dual-surface maintenance churn during block evolution.

| Tier | Capabilities | Target Milestone | Design Principle |
|---|---|---|---|
| **L1 · Standard Trace & Static Diagrams** | Export Perfetto / Chrome Trace JSON (with causal flow arrows, `Visibility` instant markers, and `scope`-grouped lanes), layered Mermaid/DOT graphs (`@subsystem` collapse + physical resource bindings), and zero-dependency SVG swimlanes | **v0.1 (Built-in)** | Zero frontend overhead; integrates directly with Perfetto & Graphviz workflows |
| **L2 · Read-Only Inspector & Review Workbench** | Lightweight local web viewer: click-through `@subsystem` drill-down, shared-resource highlighting, synchronized topology + trace timeline, real-vs-sim trace divergence locator, plus structural diff, competing hypothesis & measurement approval panels | v0.6 | Clarifies exact structural edits and supporting evidence during calibration & decision review |
| **L3 · What-If Tuning & Visual Wiring** | Direct hardware/workload parameter sliders and per-subsystem granularity switches with instant re-simulation; standalone frontend topology inspector synced with Python workspaces once contracts stabilize | v0.6+ | Preserves "code/agent generates parameterized structure; canvas accelerates inspection and tuning" |

## 7. Cross-Cutting Research & Engineering Principles

- **Extract Proven Structural Invariants First**: When encountering new discrepancies, inspect upstream reference implementations per the [Simulator & Engine Source Survey](../research/en/SIMULATOR_SURVEY.md) and extract vendor-neutral, falsifiable exact-rational invariants rather than inventing empirical fudge constants or coupling external black-box libraries.
- **End-to-End Traceability**: Models and reports trace back to block versions, hardware/software configs, traffic and fault regimes, timing definitions, calibration provenance, and correlation IDs.
- **Separation of Evidence, Hypotheses, Calibration, and Scoring**: Raw trace slices, structural hypotheses, parameter fits, and held-out evaluations remain strictly isolated, keeping competing explanations and canceling sub-errors explicit.
- **Contract-Driven Evolution**: Follow `Contract Definition → Reference Implementation → Independent Evidence → Contract Revision`, gating every semantic or structural update on cross-component, dual-backend (`Heap == SimPy`), and counterexample regression suites.
