<div align="center">

[中文](../zh/INFERENCE_SIMULATION_PRINCIPLES.md) | English

</div>

# InfraRig Inference System Simulation and Design Space Exploration

## Research Goals & Core Stance

The performance of an inference system emerges jointly from model structure, actual execution paths, hardware resources, and dynamic traffic. A single profiling run tells us what happened under one condition. Engineering decisions demand asking: **if we alter one condition, how will the rest of the system react, and does that reaction change which design we choose?**

Consider reallocating fixed homogeneous instances between Decode and Prefill roles: expanding Prefill capacity can reduce queuing for long prompts while shrinking decode service capacity, and co-locating KV Cache hits onto fewer instances may bottleneck local egress bandwidth. Average arrival rate, isolated peak FLOPS, or single-run throughput alone rarely settles that trade-off.

InfraRig supports multi-scale performance simulation and design space exploration (DSE) for inference infrastructure. **How can a simulation predict the gains, bottleneck shifts and operating conditions of an optimization before anyone measures the target or even implements the change? Which unknowns could reverse the decision, and how much simulation time is worth spending to resolve them?**

Two research tracks share execution semantics, a model library and user workspaces. Each delivers useful results independently. [1, 2, 11–15]

| Track | Starting point | Deliverable and evaluation |
|---|---|---|
| Predictive simulation and DSE | Hardware specifications, algorithm and implementation descriptions, configuration and expected traffic | Screen designs against quality, capacity and service constraints. Predict gains and reversal conditions, then test on unseen designs when available |
| Diagnosis and model correction | Deployed source, configuration, traces and measurements | Locate the earliest divergence and distinguish competing explanations. Test revisions under independent conditions |

**Engineers can use the simulation engine, exploration tools and agent workflows in layers.** The engine must support building and running models without an agent, target profiles or a calibration store. Exploration compares alternatives under matched workloads. An agent can propose designs, select local refinements and plan experiments. Users own the system design and experimental policy in their workspace. Other researchers should be able to inspect derivations, replace assumptions and replay results.

### Scope From Single GPU to Heterogeneous Clusters

Two complementary RTX 5090 D tuning records provide concrete single-node tests: **which work must execute, and why must it wait until a given moment?**

| Single-Device Stack | Prior Recorded Observations | Hypotheses Simulation Must Test |
|---|---|---|
| Strata + Nemotron 3.5 Super, Hybrid CPU/GPU MoE [22] | In one Ready-first run prioritizing resident experts, GPU compute overlap with H2D transfers shifted from ~63 ms to 46 ms (OS page-cache states differed across runs) | Separate expert residency, host prep, submission dependency & DMA copy; can the model predict critical path & request time when reordering or tuning prefetch budgets? |
| SGLang + Qwen4-35B-A3B, Long-Context Serving [23] | On a 90,519-token prompt using FP4 KV and Exact-V, cold TTFT was 4.488 s vs 0.166 s when HiCache reloaded 90,496 tokens from host RAM | Separate logical tokens, reusable prefix, actual H2D bytes & incremental compute; can the model predict workload & latency under shifting residency, paging, kernels & concurrency? |

These historical numbers reflect specific configs: the first pair cannot isolate scheduling benefit from page cache noise, and the second mixes avoided prefill work into total end-to-end speedup (and therefore cannot measure PCIe bandwidth directly). Cross-stack work also spans Strata routing/prefetch, SGLang hybrid state pools, DFlash2 speculative decoding, and concurrent serving; raw speed differences across distinct engines never isolate framework overhead alone.

A natural cross-system transfer test takes questions like *"when is data prepared, when does transfer start, and when does the consumer block on it?"* from Strata expert prefetch into SGLang KV reload, and inversely tests how cache residency reshapes active compute across both stacks. Diagnostic questions and measurement recipes transfer across systems, whereas platform-specific timing parameters and precedence edges require fresh local confirmation.

Longer-term scope spans heterogeneous accelerators, multi-node collectives, short/long request routing, load balancing, PD disaggregation, and Expert Parallelism. Single-node runs exercise shared contention and causality semantics, whereas target cluster topology, collective sync, background traffic, and queueing demand external cluster evidence—without which InfraRig focuses on pinpointing candidate ranking inversion bounds and high-value measurements.

## Two Views of the Same System

**Objects, Relations & Behaviors** describe *what* is studied: objects hold unique identities, relations capture wiring, ownership, sharing, and dependencies, and domain ontologies assign shared meaning so agents recognize identical mechanisms behind divergent framework names. [2–4]

**Modules, Ports & Events** describe *how* simulation executes: blocks encapsulate private state transitions, ports specify typed contracts, and events govern time-ordered interactions, closing hierarchically into reusable subsystems. [1, 2, 5, 6]

Both views bind via unique object identity and behavioral contracts. If two link components mistakenly clone a shared egress NIC capacity instead of referencing one shared resource object, each link validates individually while their composition overestimates aggregate cluster bandwidth.

~~~mermaid
flowchart TB
    subgraph Objects["System View · Objects & Shared Physical Resources"]
        P["Prefill Instance"] -->|"holds"| K["Pending KV Data"]
        P -->|"uses"| N["Shared Network Egress"]
        N -->|"Path A"| D1["Decode Instance A"]
        N -->|"Path B"| D2["Decode Instance B"]
    end
    subgraph Execution["Execution View · Timing & Visibility"]
        R["Data Ready"] --> A["Transfer Activity A"]
        R --> B["Transfer Activity B"]
        A --> S["Shared Egress Bandwidth Solver"]
        B --> S
        S --> E1["Readable at A"]
        S --> E2["Readable at B"]
    end
    K -.-> R
    N -.-> S
~~~

*Conceptual sketch: two transfers with independent completion conditions share one physical egress budget (dashed lines couple objects to runtime behaviors).*

Object-Role Modeling expresses domain facts and constraints cleanly alongside Object-Relational Mapping for persistent trace/experiment stores—yet dynamic timing and contention still require formal DES execution semantics. [3, 4, 7]

## Kernel Generality, Domain Blocks & Agent Division of Labor

| Layer | Stable Core Responsibility | System-Dependent Variation |
|---|---|---|
| Generic DES Kernel | Advance virtual time, arbitrate same-instant causality & dependencies, enforce capacity leases & trace hooks | Plug-in fairness solvers, arbitration rules, or timing backends adhering to shared causality |
| Inference Domain Blocks | Express requests, tokens, batches, KV Cache, model execution, scheduling, collectives & cache lifecycles | Model architecture, device efficiencies, engine scheduling, kernel fusion & state transitions |
| Target System Model | Bind real objects to executable blocks alongside workload, config & optimization goals | Hardware topology, deployment ratios, software versions, parameter provenance & local fidelity |
| AI Agent | Analyze source & traces, retrieve blocks, pose competing hypotheses, design measurements & explain divergence | Tune params, rewire topologies, adjust local granularity, or add `Workspace(extra=...)` mechanisms |

Domain entities such as tokens, batches, and KV blocks stay out of the kernel, letting new serving mechanisms extend domain behaviors while inheriting exact time, flow, and lease guarantees. Agents choose or refine models across experiments while selected modules run deterministically within a simulation; when modeling agentic systems themselves, LLM/tool wait delays enter workload dynamics explicitly, backed by source citations, observations, and failure bounds. [10–14, 16]

**Shared Semantics vs Local Extensions.** Core time, identity, causality, and lease invariants remain fixed, while shared domain concepts evolve versioned contracts. Agents may introduce experiment-local abstractions first, verifying contract compatibility before promoting them to shared catalogs.

**Expressiveness vs State Mutation Boundaries.** Tuning parameters, rewiring standard blocks, writing state machines, and writing general code are all permitted inside component transitions `(private, event, view) -> (next_private, Effects)`, yet all mutations to shared worlds pass through kernel-checked `Effects` (verifying permissions, object states, preconditions, and in-flight references—e.g., cancelled async KV copies blocking premature slab reuse). [6, 17, 20]

## From Hardware Ceilings to Dynamic Workloads

Inference simulation spans three tightly coupled scales: per-operator resource cost, critical-path execution dependencies, and closed-loop scheduling feedback.

### Operators & Hardware Bounds

For fixed kernel paths and data movement assumptions, Roofline supplies a physical time lower bound from compute work $F$ (FLOP), precision-specific rate $P$ (FLOP/s), mandatory memory bytes $D$ (B), and tier bandwidth $B$ (B/s) under full compute–memory overlap: [8, 9]

$$
T_{\min}=\max\left(\frac{F}{P},\frac{D}{B}\right).
$$

Estimating $D$ from file size or allocated KV bytes adds residency assumptions; prefix hits, active MoE experts, layouts, and operator fusion shift $D$ directly, while shape efficiency, launch overhead, and synchronization separate analytical ceilings from measured realities. Analytical bounds, microbenchmarks, interpolations, and extrapolations carry explicit distinct provenance.

**Two public contracts support hardware portability.** The logical layer preserves required computation, data identity, dependencies and quality. The physical layer describes eligible placement, space held during execution, services consumed, completion and visibility. Tiling, instructions, pipelines and cache analysis between them can vary by hardware and implementation. Keep the problem and accounting boundary fixed across backend substitutions and record differences and unknowns. See the [analytical architecture](ANALYTICAL_MODEL.md#ir-boundary) and [model review criteria](MODEL_LIBRARY.md#provider-contract).

### Dependencies & Resource Contention

DES jumps directly to state-changing events (arrivals, completions, releases). Execution starts when inputs become visible, predecessors complete, and resources allocate; concurrent activities either overlap or contend on shared flows, recomputing rates dynamically on every join/exit. **Overlap must be derived from dependency and contention structure**, never frozen from an unverified single-run observation. [5–7]

For instance, consider Prefill emitting two KV chunks at `4 ms` and `8 ms` over one shared link (`6 ms` each -> ready `10 ms` and `16 ms`, `4 ms` overlap between produce & copy), consumed once both reach Decode. Doubling link bandwidth shrinks copy time to `3 ms` each (`7 ms` and `11 ms`), idling the link `1 ms` awaiting the second chunk—so subtracting a naive constant `4 ms` overlap wrongly predicts Decode starting at `10 ms` rather than `11 ms`.

### Dynamic Workloads & Scheduling Feedback

Each iteration connects forward and backward loops: schedulers pick sequences and chunk tokens; runtime computes step time and KV occupancy; resulting queue lengths and cache states reshape the next iteration. [9–12]

- **Open Workloads**: External arrival processes drive queuing; identical average rates with steady vs bursty arrivals invert tail latency and optimal Prefill/Decode ratios.
- **Closed-Loop Workloads**: Next-turn arrivals depend on prior completions plus user/tool think time, so accelerating serving pulls subsequent turns forward and alters concurrency. [14]

Schedulers must act solely on decision-time observable views—withholding oracle future decode lengths or unpropagated cluster load metrics to avoid overestimating policy gains.

## Modular Composition & Multi-Fidelity Substitution

**Choose fidelity by what you vary and what you need to observe.** Keep bulk computation as step durations while expanding regions under study into threads, copy streams, and cache leases.

| Contract Axis | Boundary Specification Required | Classic Modeling Pitfall |
|---|---|---|
| Data & Entities | Semantics, units, shapes, identities, ownership & lifecycles | Confusing prompt sequence length with single-chunk compute tokens |
| Events & Time | Admission, launch, start, finish, visibility, cancellation & microstep precedence | Collapsing `Submitted`, `SourceReleasable`, and `DestReadable` into one timestamp |
| Resources & Cost | Which shared flows/pools bind, lock windows & covered work | Double counting communication inside both black-box step time and an outer link block |
| State & Control | Write permissions, observation lag & backpressure signaling | Feeding zero-latency router load instead of delayed telemetry snapshots |
| Assumptions & Guarantees | Supported input/link regimes and guaranteed output invariants [5, 6, 17] | Reusing single-stream exclusive link timing inside shared egress contention |
| Validity & Evidence | Covered hardware, engine branch, load window & extrapolation warnings | Extrapolating short-context curve fits cleanly to 512K prompts without proof |

Observability determines safe coarsening: consumers needing whole-tensor completion accept coarse aggregates, while layer-pipelined consumers need chunk-ready notices. Adapters translate units and IDs, never synthesizing discarded timing causality. Assume–Guarantee contracts ensure structural compatibility, yet two compliant models may still predict divergent latency distributions: **composability, substitutability, and predictive accuracy are three independent verification goals.** [5, 6, 17]

Unknown parameters may remain open during graph exploration yet must resolve to explicit assumptions or ranges prior to execution; lattice/graph provenance checks expose which predictions depend on uncalibrated extrapolations. [2, 3, 15]

## Predictive Simulation and Retrospective Diagnosis

An optimization can remove work and introduce new costs. Switching the probability–value product (PV) in sparse attention from FP16 to FP4 may save arithmetic time while adding layout conversions, dynamic quantization and synchronization. Changing only peak throughput leaves the break-even point unexplored. Replay the same requests and trace which local changes reach the system critical path. [8, 9]

~~~mermaid
flowchart TD
    S["Hardware, algorithms, implementation assumptions and traffic"] --> M["Build baseline and candidate models"]
    M --> P["Compare feasibility, bottlenecks and gains"]
    P --> Q{"Could the unknowns change the choice?"}
    Q -->|"Yes, refinement is worthwhile"| F["Expand sensitive regions or compare alternative structures"]
    F --> M
    Q -->|"Stable or budget exhausted"| B["Freeze forecasts and report choices, ties or reversal conditions"]
    B -->|"Independent measurements available"| V["Check gains, quality and rankings"]
    R["Existing traces and configuration"] --> D["Locate divergence and design discriminating tests"]
    V -->|"Disagreement"| D
    D --> C["Revise parameters, dependencies or policies and reserve a new holdout"]
    C --> M
~~~

### How much detail does a decision need?

Define candidates, traffic, quality constraints, tolerable regret and compute budget. Among the models compared, seek the least expensive one that supports the choice within its validated scope. Subtracting host wait may suffice to estimate the benefit of removing it. Choosing a prefetch time also requires knowing which computation can overlap a transfer.

**Can the model distinguish the alternatives?** If an implementation changes dependencies but exposes identical FLOP and byte counts to the model, greater solver precision still yields the same prediction. **Can the difference affect the decision?** Invocation counts, critical paths, concurrency and queues can hide or amplify a local change. Select operator detail and scheduling detail independently. Compare direction, feasibility, regret and cost before and after simplification and record a condition that breaks it. See [model review](MODEL_LIBRARY.md#sufficiency) and [research tasks](ROADMAP.md#sufficiency).

**Sufficiency depends on what the user will do with the result.** Check absolute error for a deployment latency estimate, coverage and regret for a direct recommendation, and the cost of missed opportunities and actual search savings for a shortlist. Each task needs its own evaluation.

Work backward from the serving objective. Find perturbations that change feasibility or ranking, then select relevant execution plans from the actual call distribution. Replay different local cost models in the same graph, letting queues, batches and overlap respond. When a coarse model meets the objective on independent workloads, retain its scope and spend refinement effort where decisions could still change.

### Choosing Fidelity Before Measuring the Target

Start where designs differ in execution and uncertainty can change feasibility or ranking. Use the same scenarios for shared hardware parameters and external arrivals. Let batching, queues and contention evolve separately in each design. Keep a region coarse when its error largely cancels across designs and leaves constraints intact. Report the conditions that reverse a choice and the quantities still unknown.

Let $X$ contain the candidate designs and $\Theta$ the stated parameter and structural scenarios. Let $X_\theta$ contain the designs satisfying all constraints in scenario $\theta$. For a design $x$ feasible across all scenarios, the worst excess latency is

$$
R(x)=\sup_{\theta\in\Theta}\left[T(x,\theta)-\min_{y\in X_\theta} T(y,\theta)\right].
$$

Use the same latency definition throughout. If no common feasible design exists, report feasibility by scenario. A finite sweep supports claims only over the scanned scenarios. A confidence interval requires a probability model. Use this risk for screening and the measured decision regret below for subsequent independent evaluation.

### From Operation Intents to Execution Traces

One scheduling choice can trigger multiple GPU intervals or vanish on cache hits. Aligning traces distinguishes **`Intent` → `Submission` → `Span` → `Visibility`**, linking calls via request, batch, block, and correlation IDs while permitting 1:N, N:1, and partially unobservable intervals. [20–23]

Earlier GPU slowdowns delay downstream host submissions without changing host prep time; conversely, async copy API calls can stall synchronously if CPU memory stays unpinned. **Earliest temporal divergence shrinks search scope**, while causality traces back along dependency edges to pick discriminating ablations. [21, 22]

### Diagnosing Divergence Types

Align source-permitted paths, runtime flags, and trace-confirmed paths to classify error causes:

- **Parameter Error**: Correct topology, inaccurate effective bandwidth, launch fixed cost, or MFU/MBU priors.
- **Structural Error**: Missing dependencies, host serialization, or hidden shared bottlenecks (fitting total duration by throttling link rate mispredicts host parallelization benefits).
- **Policy / Workload Error**: Batching rules, preemption, cache eviction, burstiness, or multi-turn state growth hidden under single-request tests.
- **Measurement Error**: Timing boundary mismatches, profiling sync overhead, warm/cold OS caches, or cross-device clock skew.
- **Runtime state changes** include first-use compilation, resource degradation and isolated stalls. Preserve the observations and separate steady costs from transitions. Replacing outliers yields a diagnostic counterfactual.

### Value-of-Information Measurement Selection & Stopping Criteria

Prefer experiments where surviving hypotheses predict opposite directions, such as concurrent transfers over shared versus independent egress. Stop when a design remains feasible with tolerable regret across plausible structures. Report shared unverified assumptions. A reversal boundary is a useful result even without a target machine. Evaluate realized gains separately when independent evidence arrives. [15]

Consider a colocated baseline taking `50 ms` to reach two KV-dependent decode tokens vs PD disaggregation at `42 ms` plus critical-path KV transfer time: transfer latency `< 8 ms` cleanly locates the decision boundary without waiting for full end-to-end exhaustive grid sweeps.

## Evaluating Trustworthiness

Declare the permitted evidence before prediction and score pure analytical, zero-shot target and calibrated results separately under the [library validation rules](MODEL_LIBRARY.md#prediction-evidence). Freeze designs, assumptions, model versions and forecasts before opening the holdout. Cases used to revise a model remain useful regressions. Generalization requires fresh blind tests.

| Verification Question | Required Evidence |
|---|---|
| Does the model represent the intended graph? | Ports/units type-check, shared resource IDs stay unique, and hand-computed bounds (C1–C9) verify microstep causality |
| Does it capture runtime mechanisms? | Queue depths, batch compositions, cache events, transfers & execution spans align earliest-divergence first |
| Does it generalize to altered conditions? | Strict holdout separation across concurrency, prompt/decode ratios, routing & throttling checks tails and bucket breakdowns |
| Are tuning recommendations worthwhile? | Compare candidate rankings and realized SLO Goodput under matched quality, tracking agent, profiling, and sim costs |
| Does cross-system knowledge transfer? | Measure sample efficiency & negative-transfer overhead when adapting priors across unseen hardware/framework pairings |

Metrics match service goals: interactive UX evaluates TTFT, first-token spacing, and TPOT tails; capacity evaluates SLO-compliant **Goodput** $G(x)$ where realized decision regret relative to true pool optimum $x^*$ is: [15]

$$
\mathrm{Regret}=\frac{G(x^*)-G(\hat{x})}{G(x^*)}.
$$

Report ties honestly when differences sit inside measurement variance, and report infeasibility if zero candidates satisfy hard SLO or quality limits.

## Per-Task Decisions vs Persistent Knowledge

**Stopping one tuning run requires far less evidence than generalizing a rule across platforms.** Archive raw slices, versions, configs, timing boundaries, and derivations immediately, while promoting individual claims only with explicit scopes and counterexamples: [16, 24]

| Artifact Type | Reuse Protocol |
|---|---|
| Bounded Approximation | Document calibration envelope & omitted contention; re-expand whenever workload/topology leaves bounds |
| Evidenced Mechanism | Pair mechanism with competing hypotheses, discriminating test & failure regimes; re-calibrate params upon migration |
| Counterexample / Anomaly | Pinpoint which exact claim contradicts observation without discarding unrelated verified behaviors |
| Open Ambiguity | Archive competing predictions & discriminating probe specs for future follow-up investigations |

In the Qwen4 FP4 KV logs, switching PV attention backends (`Exact-V` vs `FP4 PV`) on one 90,519-token prompt flipped cold TTFT winner (`4.488 s` vs `4.968 s`) relative to host-cached reload (`0.166 s` vs `0.145 s`, single sample each)—sufficient to establish host-reload workload savings, yet insufficient to auto-switch PV kernels dynamically without interleaved repeats and output quality validation. [23]

Evaluate long-term memory strictly on unseen stacks by measuring total adaptation cost including retrieval, extra probes, and recovered negative transfers.

## Long-Term Research Questions

- **Predicting gains on unseen designs.** Under a fixed simulation budget, which execution details improve direction accuracy and reduce regret across unseen shapes, implementations and hardware? Do they save enough wasted development and testing to justify their cost? See the [roadmap](ROADMAP.md#predictive-track).
- **Cross-System Transfer**: Preserving diagnostic invariants (e.g., *"check if host prep stalls async copy submit"*) alongside failure triggers rather than brittle hardware constants. [16]
- **Adaptive Multi-Fidelity Modeling**: Choosing automatically where to expand or coarsen subgraphs based on decision sensitivity while preserving boundary consistency. [5, 6, 11, 15]
- **Bootstrap Self-Optimization**: Using InfraRig to tune the very inference stack hosting the agent—accounting for cross-version continuity, in-flight request draining, fallback safety on bad builds, and net token/time balance. [14, 18, 19]

## References, Projects & Source Links

Numbers match inline citations above: papers define formal methods and scope bounds; documentation and code provide concrete reference implementations. Precedents motivate specific mechanisms while their unified composition defines InfraRig's research thesis.

### Modeling & Composition

| # | Reference | Focus Areas |
|---|---|---|
| 1 | MathWorks · [System Composer Interfaces](https://www.mathworks.com/help/systemcomposer/ug/define-port-interfaces-between-components.html) · [Simulink Variant Subsystems](https://www.mathworks.com/help/simulink/slref/variantsubsystem.html) · [SimEvents Entities](https://www.mathworks.com/help/simevents/gs/role-of-paths-in-simevents-models.html) | Subsystem encapsulation, interface reuse, and backpressure/blocking semantics |
| 2 | UC Berkeley · [Ptolemy II](https://ptolemy.berkeley.edu/ptolemyII/ptII10.0/ptII10.0.1/doc/main.htm) · [DEDirector](https://github.com/icyphy/ptII/blob/master/ptolemy/domains/de/kernel/DEDirector.java) · [LatticeOntologySolver](https://github.com/icyphy/ptII/blob/master/ptolemy/data/ontologies/lattice/LatticeOntologySolver.java) | Actor composition, superdense same-instant ordering, and lattice ontology inference |
| 3 | [Object-Role Modeling](https://www.orm.net/overview) · [SQLAlchemy ORM](https://docs.sqlalchemy.org/en/20/orm/mapping_styles.html) · W3C [OWL 2](https://www.w3.org/TR/owl2-primer/) & [SHACL](https://www.w3.org/TR/shacl/) | Separating conceptual facts, persistence mapping, semantic inference, and graph constraint validation |
| 4 | [Bridging conceptual models and numerical domains](https://link.springer.com/article/10.1007/s10270-026-01396-4) | Semantic mapping between architectural elements and co-simulation domains |
| 5 | [DEVS Closure Under Coupling](https://www.mdpi.com/2073-431X/14/12/514) · [Adevs Hierarchical Networks](https://web.ornl.gov/~nutarojj/adevs/docs/manual/node6.html) | Closure of coupled models as atomic components and abstraction bounds |
| 6 | [SystemC TLM](https://systemc.org/overview/systemc-tlm/) · [TLM Sockets](https://github.com/accellera-official/systemc/blob/main/src/tlm_utils/simple_target_socket.h) · [FMI](https://fmi-standard.org/docs/3.0.2/) · [SSP](https://ssp-standard.org/docs/2.0.1/) | Multi-precision transactions, binary/model exchange, co-simulation stepping & system structure specs |
| 7 | [SimGrid Resource Models](https://simgrid.org/doc/latest/Models.html) · [SimPy Events & Resources](https://simpy.readthedocs.io/en/stable/api_reference/simpy.html) | Event synchronization, remaining work, and coupled shared-resource bandwidth sharing |

### Inference Simulation & Agentic Modeling

| # | Reference | Focus Areas |
|---|---|---|
| 8 | Williams, Waterman, Patterson · [Roofline](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) · [RoofLang](https://arxiv.org/abs/2609.12551v2) | Compute/bandwidth ceilings, tensor graphs & analytical architectural comparisons |
| 9 | [KernelSight-LM](https://arxiv.org/abs/2606.28565v2) · [TokenSim Operator Latency](https://github.com/pku-lemonade/TokenSim/blob/37b9110389aaf3cf3223f2a1911610d05827bd45/docs/reference/operator-latency.md) | Bridging theoretical peaks and kernel runtimes via efficiency factors, profiling & interpolation |
| 10 | [BLIS Paper](https://arxiv.org/abs/2610.14255) · [BLIS PD Links](https://github.com/inference-sim/inference-sim/blob/v0.24.3/sim/cluster/pd_links.go) · [TokenSim Fabric](https://github.com/pku-lemonade/TokenSim/blob/37b9110389aaf3cf3223f2a1911610d05827bd45/TokenSim/kv_transfer/transport/fabric.py) | Coupled impact of routing, batching, and link contention across serving requests |
| 11 | [Simthesizer Paper](https://arxiv.org/abs/2608.24650v2) · [Module Interface](https://github.com/casys-kaist/Simthesizer/blob/ebd06db53cfb6847dad3c7bf4b4fd51f6f75bfa1/crates/simthesizer-core/src/module.rs) · [Agent Workflow](https://github.com/casys-kaist/Simthesizer/blob/ebd06db53cfb6847dad3c7bf4b4fd51f6f75bfa1/architectures/agent-workflow.md) | Synthesizing executable DES modules from specs and validating extensions against traces |
| 12 | [ServingStudio](https://github.com/SyFI-ServingStudio/ServingStudio) · [A2Optimizer Paper](https://arxiv.org/abs/2611.36831v1) | Simulation-guided search, engine tuning, calibration, and co-evolution |
| 13 | [Rosetta](https://arxiv.org/abs/2609.19376) | Deriving equations and runnable models from architectural specs while surfacing hidden assumptions |
| 14 | [AgentServeSim](https://arxiv.org/abs/2606.09613) | Multi-turn requests, tool waits, cross-turn prefix reuse, and closed-loop latency |
| 15 | [SIRIS](https://arxiv.org/abs/2611.10329v1) | When simulation errors invert engineering choices and budget-constrained probing |
| 16 | [MetaInfer](https://arxiv.org/abs/2607.12875v3) | Cross-hardware, framework-branch execution modeling and knowledge transfer |

### Contracts & Self-Hosting Bootstrap

| # | Reference | Focus Areas |
|---|---|---|
| 17 | [Pacti Contracts](https://www.pacti.org/docs/getting_started/) · [IOContract Source](https://github.com/pacti-org/pacti/blob/main/src/pacti/iocontract/iocontract.py) · [Timed I/O Automata](https://arxiv.org/abs/2302.04529) | Environmental assumptions, output guarantees, interface refinement & timed safety checks |
| 18 | [Armil](https://arxiv.org/abs/2612.11567v1) | Self-hosted tuning, independent gating, generation handoff & replay timing scopes |
| 19 | [RSInfer](https://arxiv.org/abs/2612.05815v2) · [Source Repo](https://github.com/open-agent-infra/RSInfer) | Resident state vs hot-swappable logic, cross-device rollbacks & in-flight request draining |

### Execution Traces & Experimental Evidence

[22] and [23] summarize prior single-GPU tuning logs rooted in the external `ai-systems-cookbook` repo; full raw logs remain in their source environment. Both motivate research questions and have not yet been claimed as accuracy benchmarks for InfraRig.

| # | Reference | Focus Areas |
|---|---|---|
| 20 | vLLM · [KVConnector Source](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py) | Distinguishing request finish (`request_finished`) from async transfer buffer reclaim (`get_finished`) |
| 21 | NVIDIA · [CUPTI Activity Correlation](https://docs.nvidia.com/cupti/main/main.html) · [Kernel Structs](https://docs.nvidia.com/cupti/api/structCUpti__ActivityKernel9.html) · [CUDA API Sync](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html) | CPU–GPU correlation, queue/submit timestamp availability & pageable staging sync |
| 22 | Strata + Nemotron · `docs/NEMOTRON_WINDOWS.md` · `docs/NEMOTRON_HOST_PREFETCH_PROFILE.md` · `docs/NEMOTRON_PREFILL_HOST_PIPELINE.md` | Ready-first comparison, host-prep vs DMA timing boundaries & pinned staging slot reuse |
| 23 | SGLang + Qwen4-35B-A3B · `docs/QWEN4_WSL2_SGLANG.md` §3, 4, 6, 7 · `notebooks/CS01_qwen4_5090_serving_and_tuning.ipynb` · `work/qwen4/fp4-pv-prefill/serving-compare.py` & `.log` | Paired `exact_v-90K` / `fp4_pv-90K` and `-restored` TTFT logs timed to first non-empty token with host reload counts |
| 24 | W3C · [PROV-O](https://www.w3.org/TR/prov-o/) | Recording provenance across raw observations, runs, model versions, and derived claims |
