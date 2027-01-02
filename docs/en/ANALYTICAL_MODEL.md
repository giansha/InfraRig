<div align="center">

[中文](../zh/ANALYTICAL_MODEL.md) | English

</div>

# InfraRig v0.2A analytical performance and device execution contract

**0.2.0.dev6** implements a matrix subset of the [two public IRs](#ir-boundary) with [optional TileSight](#tilesight). [First T4–T6 results](../research/en/T4_T6_RESULTS.md) include a V2 holdout with poor predictive accuracy.

**Research question.** Can we predict when a proposed optimization will pay off before the target machine or implementation exists? Which costs can reverse that decision, and when is refinement worth its simulation cost? Freeze predictions against a fixed-efficiency Roofline baseline before evaluating independent cases.

[Principles](INFERENCE_SIMULATION_PRINCIPLES.md) · [Roadmap](ROADMAP.md#predictive-track) · [Evidence rules](MODEL_LIBRARY.md#prediction-evidence) · [v0.1 contract](CORE_CONTRACT.md) · [Archived discussion (zh)](../archive/TRANSCRIPT_V02A.md)

<a id="reference"></a>

## T0–T3 reference implementation · 0.2.0.dev1

Run from the repository root. Replaying materialized costs uses the standard library by default. The SimPy backend requires its optional dependency.

~~~powershell
python -m infrarig.library execution_device
python -m examples.analytical_device --save-model domains.json
python -m infrarig domains.json
python -m infrarig domains.json --backend simpy
~~~

The [workspace](../../examples/analytical_device.py) places two A groups in separate domains. B enters domain 0 at 5 μs. A releases domain 1 at 10 μs so D can start. A and D end at 15 μs, B at 20 μs. Inspect `completed_ns`, `groups`, `peak_residents`, `cancelled` and `latency_unknown` in `actor_reports["gpu/scheduler"]`. Groups appear in completion order. Physical occupancy includes drained and interrupted spans. Cancelled plans never enter the successful completion table.

### Workspace interface

- Import `HardwareSpec`, `ComputeSignature`, `KernelCost`, `ExecutionPlan` and `execution_device` from [infrarig.library.analytical](../../infrarig/library/analytical.py). `from_device` divides device-wide compute rates across homogeneous domains using explicit signature-to-rate keys. Memory and copy rates stay shared. Verify hardware provenance and capabilities. `HardwareSpec.gemm` rounds up full-tail work and models only arithmetic unless given traffic per group.
- `HardwareSpec.space` lists per-domain capacities including `block`. `local` and `shared` default to FLOP/ns and B/ns respectively. Specify other rate `units` explicitly. `KernelCost` carries the duration in ns and total service of one group phase as integers or exact rationals. Backend seconds round to 1 ps at the boundary. A plan declares ordered phases, group count, eligible domains, space, launch cost and `after` dependencies.
- `execution_device` declares static domains and pools. Pass `shared` handles to contend with other components. Send each unique launch key once to `submit`, the key to `cancel`, or `[role, capacity]` to `limit`. The local `lsu` on domain 0 uses `d0_lsu`. Launch dependencies wait for completion. Choose `backfill` or `grid_order_leftover`. Select the eligible domain with the fewest occupied blocks, breaking ties by lowest ID. These are explicit hypotheses.
- The [scheduler](../../infrarig/components/device/residency.py) acquires atomic leases per group and runs declared sequential phases independently by domain. Use `latency_multiplier` for fixed-outstanding sensitivity scenarios. This reference consumes finite schedules. Online serving-to-plan generation, arbitrary in-flight rebinding, automatic carveout selection and learned residuals remain open. Confirm configuration compatibility. Evidence is aggregated from declarations, with no automatic verification of external data sources.

### Optional TileSight comparisons (historical baseline)

> [!NOTE]
> `tile_backend.py` and `tile_grouped.py` are retained strictly as historical optional regression controls from early `v0.2A` (`T0–T5`) and are **not recommended for new modeling** (due to upstream single-residency `schedule` restrictions, zero default sync latency, cross-expert weight aliasing, and external `NumPy/SciPy` dependencies; see the [Simulator Source Survey](../research/en/SIMULATOR_SURVEY.md#tilesight-evaluation)). New microarchitectural kernel differentiation uses the zero-dependency rational provider [subcore.py](../../infrarig/library/subcore.py) and standard operator blocks.

Use the [pinned checkout](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf) and Python with NumPy and SciPy. The example loads the upstream H200 microbenchmark preset and defaults to `calibrated`. Set `TILESIGHT_ROOT` to the checkout and run

~~~powershell
$env:PYTHONPATH = "$env:TILESIGHT_ROOT;$env:PYTHONPATH"
python -m examples.tilesight_flashmla --splits 4 --save-model split4.json
python -m examples.tilesight_flashmla --splits 8 --warm --save-model warm8.json
python -m pytest -q tests/library/test_analytical.py tests/library/test_tile_backend.py tests/integration/test_residency.py
~~~

The [adapter](../../infrarig/library/tile_backend.py) provides `materialize` for sequential closed launches with dispatch and gaps charged separately. Pass a caller-owned dictionary as `memo`. `tiled_gemm` covers homogeneous full dense tiles at residency one. It derives traffic from the full grid, injects average per-execution traffic into an isolated domain solve and exposes local matrix service and shared L2 and device memory to DES. Choose another plan for heterogeneous tails. `mma_proxy` only checks pricing and serialization. It cannot execute a low-precision kernel.

Copy JSON from the [FlashMLA example](../../examples/tilesight_flashmla.py) to a clean environment and run `python -m infrarig split4.json` without TileSight. Rematerialize when shape, device or mapping changes. Compare with upstream references below after ps quantization. T3 uses synthetic workloads and T2 reproduces an upstream model. Neither establishes target hardware accuracy.

## 1. Scope and decisions

**The main path advances resident cohorts of equivalent workgroups at legal phase boundaries.** Tile analysis derives work and internal pipeline behavior. A device scheduler places and retains workgroups. The discrete-event simulation (DES) kernel arbitrates service. Each phase specifies what it holds, what it consumes and how long progress takes.

| Mode | Scheduling unit | Scope and limits |
|---|---|---|
| A Screening | One aggregate Flow per launch | Use when co-residency is feasible and average demand suffices. Report conditional results when spatial interference is unknown. Use `Fixed` for isolated comparisons |
| **B Main path** | Placed cohort × phase | Check multidimensional local capacity, arbitrate local engines and shared bandwidth, release or reprice future work at declared boundaries |
| C Research extension | Arbitrary in-flight splitting, rebinding or joint tile scheduling | Outside this release. If B can reverse a decision, record a counterexample and leave the decision unresolved |

A/B/C here describe device execution granularity. Aggregate and phased flows from the earlier discussion correspond to A and B. Prediction evidence is an independent axis.

- **Scope.** Users select plans, enumerate local candidates and compare alternatives in a [workspace](WORKSPACE.md). Preserve an analytical path, optional transferred residuals and separate calibrated comparisons. Global automated search belongs to v0.3A, trace alignment to v0.2B and agent research to v0.3B.
- **Compatibility.** Inherit v0.1 time, microsteps, grants, visibility, cancellation and rates. Existing [events](../../infrarig/core/events.py) and [View](../../infrarig/core/visibility.py) provide no public contract to read and atomically rebind arbitrary in-flight flows. Add no kernel primitives and never access private simulation state from components.
- **Dependencies.** Follow [engineering boundaries](DEVELOPMENT.md). Adapt hardware and plans during construction or in optional backends. Domain components consume data or explicitly injected cost providers without importing `library`. Keep TileSight, NumPy and SciPy optional. Users own topology, hardware selection, workloads and experimental assumptions.

~~~mermaid
flowchart TD
    A["Operator and implementation intent"] --> P["Candidate plans"]
    H["Hardware and resource identity"] --> P
    P --> V["Check legality and backend support"]
    V --> S["Select placement"]
    H --> S
    S --> G["Atomic request and grant"]
    G --> X["Bind context and remaining state"]
    X --> K["Evaluate and check phase cost"]
    K --> F["Submit Fixed or capped Flow"]
    F --> D["Settle and arbitrate in DES"]
    D --> B{"Legal boundary"}
    B -->|"Retain placement"| X
    B -->|"Release and dispatch"| S
    B -->|"All branches terminal"| Z["Complete or drain and apply visibility rules"]
~~~

<a id="ir-boundary"></a>

### 1.1 Two public intermediate representations and backend-specific representations

**Architecture decision**. InfraRig defines logical operator semantics and the physical execution contract consumed by the DES. Each backend chooses its detailed kernel representation. These boundaries are independent of execution modes A/B/C above. The [reference implementation](#reference) runs finite materialized plans. Plan v2 allows heterogeneous group costs under one footprint. The workspace captures and materializes new shapes on replay. In-flight repricing remains open.

| Boundary | Information retained | Ownership |
|---|---|---|
| Public logical layer · LogicalOperator | Inputs and outputs, shapes and their origins, logical layout and numerical constraints, quality goals, useful work, tensor or state identity, dependencies and request/batch lineage | The workspace defines the problem and holds these conditions fixed across implementations |
| Implementation selection and private backend representation | Version, tiling, instructions, physical layout, buffers, pipeline, synchronization and access trace. GPUs can use a TileSight Program, other targets can use their own representation and a Python cost function can evaluate directly | The workspace chooses the implementation and mapping. The backend checks expressibility and evaluates on the target capabilities |
| Public physical layer · ExecutionPlan and KernelCost | Logical coverage, launch and completion dependencies, independently progressing groups, eligible placements and cuts, per-phase space, service and solo caps, context, evidence and omissions | The adapter materializes costs, the device scheduler owns placement and execution state, and the DES arbitrates rates and time |

For example, a tiled GPU program and an explicit-copy matrix/vector pipeline can process the same expert loads. Both preserve useful work, weight identity and result semantics. Instruction counts, external traffic, launch counts and bottlenecks may differ. Operators may span launches and fusion may cover several operators. Keep coverage and implementation digests without duplicating backend instruction trees. Accounting boundaries, precision signatures and physical resource IDs must remain independently auditable.

**New hardware** supplies a device description, legal mappings and a cost provider separately. Describe placement domains, local capacity and rates, shared resources and which domains can reach them. The current [HardwareSpec](../../infrarig/components/device/geometry.py) assumes homogeneous domains and [from_device](../../infrarig/library/analytical.py) divides device compute evenly. Use this projection only where justified. Model heterogeneous domains, partial sharing and explicit copies according to the actual topology. Report gaps and test a workspace counterexample before extending the public contract. New targets need no SM, warp or TileSight interface.

## 2. Seven objects and state ownership

| Object | Required information | Responsibility and invariant |
|---|---|---|
| HardwareSpec | Devices, placement domains, resource IDs, hierarchy, limits, rates, granularity, capabilities and sources | Extend [DeviceSpec](../../infrarig/library/hardware/base.py). Derive both backend and DES capacities from one physical definition |
| LogicalOperator | Algorithm, shapes, useful work, inputs, outputs and quality | Separate useful work from implementation costs and identify dynamic shape sources |
| ExecutionPlan | Operator coverage, implementation version, groups, mapping, buffers, layouts, precision, dependencies and legal cuts | Support fusion and multiple launches per operator. Keep launched implementation identity fixed and declare future branches |
| ExecutionContext | Initial tuple of placement class, residency, L2 scenario and clock scenario | Freeze at legal cuts. Placement class includes partition and configuration identity. This tuple alone cannot key the cache. Exclude future arrivals and unsolved rates |
| KernelCost | Scope, physical demands, solo time, spatial constraints, evidence and diagnostics | Evaluate from plan, remaining state and context. Charge either the whole or its phases |
| ResidentCohort | Launch, membership, count, placement, leases, phase and ExecutionState | Merge only future-equivalent members. Retain request ancestry |
| DeviceExecutionScheduler | Ready queues, dispatch policy, placement, pending attempts, active and terminal sets | One logical authority per placement domain. Submission alone grants no rights |

`ExecutionState` records completed tiles or iterations, remaining work, filled buffers, generations and successor dependencies. Context changes preserve this history. Splits partition remaining work without gaps or duplication. Merges cannot satisfy external dependencies early.

**Identity.** Correlate request, batch, logical operator, plan, launch, cohort, phase and activity attempt. Allow many-to-many batching and fusion. Retries receive new attempt IDs with stable lineage. IDs must be independent of memoization, diagnostics, dictionary order and timer reinsertion.

## 3. Plans, legality and precision

### 3.1 Two candidate sources and two reporting labels

Explicit and Framework-Prior describe origin. The workspace assigns Kernel-Optimal and System-Optimal after comparing evaluated designs. One plan can earn both labels.

| Mode | Meaning |
|---|---|
| Explicit | Exact implementation from a user, source or compiler artifact with any unverified dispatch assumptions |
| Framework-Prior | Choices supported by versioned dispatch conditions and heuristics. Preserve alternatives when uncertain |
| Kernel-Optimal | Fastest solo plan among evaluated legal mappings. Label incomplete search as best found |
| System-Optimal | Best system objective among evaluated combinations under matched traffic, quality and service constraints. Users supply finite combinations in v0.2A |

Distinguish illegal hardware mappings, unsupported backends, unknown inputs and temporarily unavailable placement. Only temporary scarcity queues. Unsupported predictions can stop or explicitly fall back with diagnostics. Keep best-found results separate from expected framework behavior.

**Pruning counterexample.** Sequential A1 takes 100 μs and evicts data, so B takes 80 μs. A2 takes 110 μs and leaves B at 20 μs. Solo pruning selects 180 μs over 130 μs. Prune by solo cost only with equivalent quality, output layout, caches, releases and successor-visible state, and a monotone objective under earlier completion including arrivals and batching. Disclose any bounded Pareto shortlist as heuristic.

### 3.2 Hardware and compute signatures

The common contract names engines, storage tiers, workgroups and placement domains. GPU-specific SM, CTA, warp and TMA semantics belong to a backend dialect. NPU and TPU paths can declare their own constraints. Engines sharing issue or data paths must also share constraints.

**ComputeSignature** identifies engine, operation, operand formats, accumulator, output, scale grouping and layout, sparsity and instruction family. Do not infer throughput solely from storage width. Report missing support or explicit approximation. Distinguish SKUs, dense and sparse operation, specified and effective clocks. Avoid silently copying all 5090 rates to a 5090 D.

Before placement, check instructions, alignment, per-group and per-unit limits, shared memory configuration and cluster constraints. Apply allocation granularity separately to each dimension. Record compiler version and static versus dynamic allocations. Sweep assumptions for unknown registers, usable cache or sustained frequency. Never grant one resident group to an illegal mapping.

## 4. Cost providers and accounting

Evaluate `KernelCost` from plan, dynamic shape, device, current context and remaining state. Estimates for trial placements must be checked against actual grants. A whole-kernel estimate can support A. Dividing it equally among CTAs does not establish B.

| Quantity | Units and scope | Use |
|---|---|---|
| Logical and executed work | Useful FLOPs, executed FLOPs and issue units separately | Attribute padding, repacking, quantization, extra MMA components and rejected work |
| Spatial footprint | Registers, local storage and contexts per group plus lifetime | Placement, leases and residency |
| Service demand $D_{ri}$ | Physical units consumed by one phase $i$ on resource $r$, such as B, FLOPs or instruction equivalents | Bind to matching local or shared capacity units |
| Isolated shard time $T_i$ | Phase duration in ns using resources reachable by this shard alone under the same plan and placement, including internal pipeline limits | Exclude siblings and external competition arbitrated by DES. Keep solo wave and kernel durations separately as replay references |
| Phases and edges | Initially accept a body or fill, steady and drain segments with independent demands. Declare counts, predecessors and completion | Placement determines the tail. Keep the body if traffic cannot be separated or segments overlap internally. Do not add region summaries blindly |
| Load sensitivity | Flag phases potentially limited by outstanding traffic and access latency. Record service caps, assumptions and unknowns | Capacity slack cannot establish zero slowdown. Give conditional scenarios or explicitly state that bounds are unknown |
| Evidence | Version and input digests, sources, fallback, search completeness and unknowns | Support review and replay |

**Accounting rules**

1. Assign each cost once. When the DES owns dispatch, launch and gaps, zero backend overheads or take only `kernel_body_s`. Child phases replace their parent. Reproduce solo time within declared tolerance without adding service times to the body.
2. Separate payload, transactions, cache requests and device traffic. Avoid adding included read-for-ownership and dirty writebacks twice. Unknown traffic cannot silently become zero. Count main writes and combine reads as distinct accesses.
3. Siblings in one launch also contend. Arbitrate each contested resource at one level. Retain physical demands for DES-managed resources without fixing assigned shares of bandwidth or local engines in shard caps. If these effects cannot be separated, evaluate a closed scope as a whole or reject B explicitly.
4. Attribute identifiable residuals to traffic, throughput, waiting or plan choice. Keep unidentified effects as time scenarios with concurrency warnings. The existing [calibrate_work](../../infrarig/components/operators/_common.py) scaling is a legacy comparison.

**Latency-sensitive scenarios.** A fixed outstanding byte limit $Q$ and assumed mean round-trip latency $L$ bound throughput by $Q/L$. Utilization alone does not determine $L$. Sweep latency multipliers at phase entry. Without a curve or defensible bounds, label the linear baseline with unknown loaded slowdown. Scenario ranges carry no statistical confidence claim.

## 5. Dispatch, residency and completion

### 5.1 Dispatch and placement

Check dependencies and visibility, queue eligibility, placement, grants and then rates. Feasibility alone cannot guarantee dispatch. Compare grid-first, priority backfill, concurrent admission or explicit partitions, logging policy and stable tie keys. A priority hint cannot force preemption. Separate architectural constraints from hypotheses and pair unknown policies across designs. See [CUDA stream priorities](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) and [partitioning limits](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html).

Let $n_{iu}$ count groups of cohort $i$ on unit $u$, $s_{ir}$ the rounded per-group footprint for dimension $r$, and $C_{ur}$ that unit's available capacity.

$$
n_{iu}\in\mathbb Z_{\ge0},\qquad \sum_i n_{iu}s_{ir}\le C_{ur}.
$$

All dimensions must fit the same placement. Fragments on different SMs cannot combine. Solo residency alone cannot decide heterogeneous co-residency. Nonpreemptible residents retain capacity even at zero progress.

Co-residency requires compatible discrete configuration and a sufficient group count limit. T3e fixes the same effective shared memory configuration. [CUDA carveout preference](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__HIGHLEVEL.html) is a hint. Different preferences alone cannot establish exclusion. Use scenarios for unknown reconfiguration or drain policies.

Declare domain capacities and local rate resources at assembly. Arbitrate local engines per domain and bind L2 and device memory to actual sharing domains. Pure DMA uses link, engine and memory traffic without SM slots. Model SM-assisted copies separately. The reference uses kernel capacity pools. A scheduler may index placements privately. A fully private spatial ledger requires sole ownership, equivalent cleanup and observability, and differential validation against pools. Shared capacity always requires kernel leases.

**Sharding.** Submit independently progressing or releasable members by local placement domain. When partial backfill is possible during a phase, pre-shard at launch by domains that may diverge. A currently empty queue or pending earlier grid cannot prove lasting equivalence. Lossless compression requires equivalent rates, interference, releases and visible dependencies throughout.

One Flow binding multiple local domains enforces continuous proportional progress and requires a physical reason for that coupling. A final barrier, cluster label or collective name alone is insufficient. Independent members complete and release locally before joining. A shard can still use both local compute and shared memory bandwidth.

### 5.2 Residency lifecycle

| State or event | Required action |
|---|---|
| Waiting to eligible | Check predecessors, data and policy. Choose a deterministic placement for a batch or independently runnable subset |
| Requested to resident | Use `Acquire(ATOMIC)` for all required capacities in one placement. Record leases only on `Granted`. No progress before grant |
| Busy, denied or cancelled | Reconsider on relevant changes. Close the old attempt before changing placement. No partial allocations or unconditional retries at the same time |
| Resident to executing | Issue `Start` with bound context. Confirm via `Started` or valid terminal event. `StartRejected` implies no progress. Clean up or retry explicitly. No shared in-flight use of an exclusive write lease |
| Phase completion | Only normal completion satisfies success edges. Retain live reservations across phases. `Release` and `Retire` owned allocations at expiry. Use new activity IDs |
| Cancellation or failure | Cancel outstanding requests, clean up unstarted grants and apply `Stop` according to interruptibility. Retain space through physical drain. `Stopped` and `DRAINED` only allow cleanup |
| Launch end | Report success after all required branches succeed. Suppress dispatch and publication on cancellation, drain in-flight work before reclaiming. Separate completion, visibility and source reuse |

The scheduler holds shared reservations throughout residency. Use distinct access leases or track a completion barrier at the owner. Respect v0.1 settlement before control, delivery and commit, with rate solving on departure from physical time. Preserve work performed up to cancellation.

### 5.3 Legal cuts

- Bind placement and future context at launch admission and cohort completion, including tails. Switch precompiled phase demands only at planned boundaries. Do not reselect kernels mid-flight. Release only at lifetime end. Persistent groups may retain placement across tasks.
- `SetCapacity` settles old progress and re-solves existing flows. Keep in-flight demands, caps, membership, leases and mapping fixed. Reprice clock changes requiring a higher solo cap at legal cuts.
- New contenders can backfill eligible domains while existing shards run. If required shards are absent, replay with finer static domains or report exact backfill as unsupported. Deferred dispatch is an explicit approximation and fails T3i.
- If the first 40% of progress prefetched all further inputs on chip, a later L2 eviction adds zero DRAM reads for them. Scale full demand by remaining progress only under uniform residual accesses without such prefetch.

## 6. Connecting phase costs to the DES

### 6.1 Work, weights and rates

Use solo ns as the work unit for a positive duration with resource demand. $C_r$ is in physical units/ns, $w_i>0$ is the policy weight and $v_i$ the fraction of solo speed.

$$
W_i=T_i,\quad a_{ri}=D_{ri}/T_i,\quad v_{i,\max}=1,\quad
0\le v_i\le1,\qquad \sum_i a_{ri}v_i\le C_r.
$$

Check $D_{ri}/T_i\le C_r$ at reference capacity. Investigate units, caps or cost coverage on violation. Do not silently stretch solo time. Runtime throttling can move the bottleneck. Use `Fixed` for pure waits. Follow v0.1 microsteps for zero duration and reject positive demand at zero time.

**Cap reference.** When a backend preassigns $C_r/N$ bandwidth to each of $N$ wave members, do not use wave time as $T_i$. Hold traffic and local hardware limits fixed, derive the isolated domain time without sibling competition and let DES allocate shared service. Expect equal-share replay only for homogeneous members, compatible fairness, matching shared bottlenecks and separable internal pipelines. Compare heterogeneous cases against a per-domain reference and report differences.

With work normalized to 1, the [Flow scaling contract](../../infrarig/core/rates.py) gives

$$
W'_i=1,\quad a'_{ri}=D_{ri},\quad w'_i=w_i/T_i,\quad v'_{i,\max}=1/T_i.
$$

Transform weights too. The reference uses weighted max-min fairness on $v_i/w_i$. Split a synchronized aggregate $(T,a,w,1)$ on identical shared bottlenecks into $k$ equal parts. Each becomes $(T,a/k,w,1)$ in solo-time units, equivalent to $(T/k,a,w/k,1/k)$. In the first form each weight stays $w$. Total demand slopes and saturation points remain unchanged. This requires simultaneous lifetimes, identical resources and proportional demands. T3h, T3i and T3k allow independent stalls or releases and require distinct bindings.

**Worked check.** A and B read 10 and 20 MB in 10 and 20 μs alone on a shared 1000 GB/s device. Equal relative progress initially gives each 500 GB/s. A ends at 20 μs and B at 30 μs. Incorrect equal weights after normalization finish both at 30 μs. The makespan hides the error.

### 6.2 Numerics and determinism

Convert backend seconds, Hz and bytes once at the boundary. A candidate policy rounds to the nearest ps with a 1 ps minimum for positive times. Record original and rounded values, tie rules and errors. Test sensitivity for short phases and simultaneous events. Use one normalized duration for both cap and demand. Keep exact `Fraction` ns inside the kernel without repeated settlement rounding. Monitor denominator size and solver cost without assuming a fixed bound.

<a id="tilesight"></a>

## 7. TileSight adapter and replay

[TileSight 75428c41](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf) is the first optional GPU backend. The [existing adapter](../../infrarig/library/tile_backend.py) covers closed launches, homogeneous full GEMM tiles and a mixed-precision pricing probe. Extend it along these boundaries.

| Owner | Integration policy |
|---|---|
| Upstream | Author GPU workspaces with [KernelBuilder](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/builder.py#L384-L498) or native Programs for compute, transfers, buffers and dependencies. Reuse loops, periodic interval solving, regular tile access analysis and program snapshots. Pin the revision and solver options |
| Adapter | Bind dynamic shapes and expert groups to [WorkUnits / WorkRun](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/contract.py#L932-L1039). Check tails, indirect access, mixed precision and per-group service. Bind backend names to physical resource IDs and record assumptions, unsupported features, units and accounting scope |
| InfraRig | Own request, expert, weight and KV generation identity, candidate selection, scheduling across launches, devices and external contenders, cache scenarios, evidence and backend-independent materialized replay |

**Group labels do not determine cache identity.** The upstream [explicit trace](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/explicit_trace.py#L249-L263) uses tensor name and [projected coordinates](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/contract.py#L111-L131). References to one expert weight tile across M tiles must share a key. Independent weights of different experts must never alias. Try the native representation first. Preserve a minimal failing case before supplying external traffic or an explicit approximation, and disclose any loss. Consider a fork only if adaptation still fails acceptance. Avoid duplicating the kernel DSL, cache stack or periodic solver.

The following checks apply to the pinned revision.

| Source | Adapter checks |
|---|---|
| [Analysis](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L242-L318) | Auto residency falls back to 1. The unified path rejects schedule sharing for multiple residents. Supply validated residency and record tail policy |
| [Architecture](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/arch/rtx5090.py#L13-L25) and [Context](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/options.py#L338-L369) | Default L2 bandwidth has a frequency scaling error. Audit clocks, derived values, utilization, aliases and measurement provenance. Preset names cannot certify pure analysis |
| [Semantic work](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/ops/schema.py#L403-L419) and [throughput](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/ops/throughput.py#L255-L274) | Standard GEMM emits `mma` and lookup omits accumulation type. Explore explicit capacities with distinct operation classes. Verify mixed precision and snapshot round trips. For FMA priced in FLOP/s specify 2 FLOPs each for semantics and issue |
| [Access](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/contract.py#L133-L225) | Separate packed data and scales, payload, transactions and allocation. Fractional bytes alone do not implement NVFP4. Account for conversion, quantization, reduction and extra components |
| [Group results](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L567-L575) and [program aggregation](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L693-L793) | Program times add launches serially. A representative group cannot stand for an entire launch. Record search completeness, sampling, fallback and omissions. Shared low/high evaluations do not provide a predictive interval |

**Start with one memo keyed by the complete input digest.** Include operator, shape and routing, layout, traversal and sampling, plan, device, context, remaining state, solver options, residual and backend versions. Never feed an unsolved rate into this key. Separate plan, geometry, traffic and phase caches only as needed. Reuse histograms across capacities only when [reduction-axis eligibility](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/cache_binding.py#L650-L667) and [reuse_digest](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/cache/ir.py#L758-L790) match. Recompute explicit traces such as multiple work groups or persistent scheduling for each scenario.

**Pricing probe.** Standard `GemmOpSpec` fixes the operation class. Try [ReduceOpSpec with custom work items](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/ops/schema.py#L313-L362) as a carrier, retaining actual signatures and capability requirements. On the H200 preset a single work unit at residency 1 used one Compute with two 1024-FMA items, the same `uint8` carrier and distinct operation classes at explicit device peaks of 400 and 200 TFLOP/s. With 132 SMs the probe yielded 4096 FLOPs and 2.02752 ns body time. The Program JSON round trip with the same Options preserved cost and digest. Omitting the explicit rates raised an unsupported error. This tests routing only. Actual GEMM layout and FP4 correctness remain open.

**Candidate shard pricing.** Estimate locality at launch scope, then evaluate one work unit with device specifications and traffic held fixed. Inject per-execution traffic for the matching group. Never copy wave totals or cross-group averages to each shard. Audit [bandwidth shares](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/generic_oracle.py#L423-L444) and [traffic overrides](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/cache_binding.py#L284-L311) by resource. Two evaluations do not guarantee identifiable domain caps. Flag missing limits. Use `slot_completion_s` only to compare final slot times without external contention. DES determines actual releases.

**Replay.** Preserve Schema v1 static resources and data-only boundaries. Materialized models carry coverage, values and version digests and replay without TileSight on the same version with registered standard components. For uncovered shapes, fail, explicitly fall back or invoke a trusted provider as declared, disclosing runtime dependencies. JSON executes no code. Avoid interpolation across tile, wave, residency or dispatch discontinuities. Record actual analysis time and memoization separately from virtual time.

A [Program snapshot](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/snapshot.py#L259-L266) omits Options and Context. [Context](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/options.py#L374-L388) records only a digest of the latency table. Replay materialized costs through InfraRig-owned versioned records. Reanalysis also requires explicit throughputs, traffic overrides, clocks and latency table content or resolvable content-addressed references. Do not silently substitute defaults.

**Evidence.** Report pure analytical, zero-shot target and calibrated paths separately. Any plan or parameter chosen on target performance makes the graph calibrated. Train transferred residuals only on source systems and keep raw analytical results. Pair external traffic, seeds and shared hardware assumptions. Allow queues to evolve independently. Report reversals or ties when unknowns affect feasibility or ranking.

<a id="acceptance"></a>
## 8. T0–T6 acceptance matrix

These are synthetic expectations or identified regression references. They do not establish integrated accuracy. T denotes test groups and [V0–V4](MODEL_LIBRARY.md#prediction-evidence) describes evidence coverage. Assume no unlisted costs or preemption. Use decimal MB and GB/s, and KiB on chip.

| ID | Conditions | Observable result |
|---|---|---|
| T0a Precision | Synthetic dense peaks of 400 and 200 TFLOP/s for different accumulators, 2 GFLOP | Compute bounds of 5 and 10 μs. A common 20 μs memory bound gives 20 μs Roofline for both. Mixed-precision snapshots preserve signatures and issue counts |
| T0b Legality | Bad clock units, missing rates, oversized group, legal but busy | Distinguish unit error, missing evidence, illegal placement and waiting. No invented slot or silent alias |
| T0c Accounting and replay | Body 20 μs, launch 2 μs, plus the two-flow check in section 6.1 | Total 22 μs. Preserve each completion under rescaling. Same semantic digest across Heap/SimPy, tracing and cold/warm solver memoization |
| T1 Geometry | 100 single-resident slots, 100 or 101 groups at 1 μs each. Separately M=129, full tiles of 128 | Finish at 1 or 2 μs. Useful ratio 129/256 on M, separating logical from executed work |
| T2 Split | [Upstream FlashMLA](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/examples/flashmla_decode.py), H200 microbenchmark preset, splits 1/2/4/8/16 | Displayed totals 36.706/27.734/23.017/25.902/38.930 μs including 2 μs per launch. Match ordering and main/combine components. This is upstream regression only |
| T2w Warm L2 | T2 splits 4 and 8. Override only combine `load_partial` and `load_lse` with zero external reads and L2 hit rate 1. Preserve L2 requests, writes and other channels | Combine external reads fall from 4,202,496 and 8,404,992 B to zero. Times remain 23.017 and 25.902 μs under this preset. The modeled `l1_5` service dominates both loads. Check traffic and ranking without assuming capacity guarantees hits or forcing a reversal |
| T4 MoE | Four experts with 64 assignments each versus 253/1/1/1. M tile 64 with full tails. Each M tile references the same S bytes of weights for its expert. Start cold and isolate weights | Same useful work, 4 and 7 tiles. Weight reads from device memory are 4S and 7S with all misses, both 4S with perfect reuse after first access. No implied 75% latency increase |
| T5 Known optimization | Revisit Exact-V and FP4 PV from the [archived discussion](../archive/TRANSCRIPT_V02A.md), separating repacking, quantization and extra MMA | Report whether the slowdown is explained, reversal conditions and unresolved terms. No V3 claim from known timings |
| T6 Blind test | Commit forecasts before uncovering a configuration or implementation | Score under section 8.2. Keep unmeasured claims pending |

### 8.1 Required T3 contention counterexamples

| ID | Setup | Criterion |
|---|---|---|
| T3a Independent copy | GEMM gets all compute slots first for 20 μs and reads 4 MB. Independent DMA writes 1 MB at 100 GB/s at the same time. Shared 1000 GB/s memory, no other dependencies | No compute slot for DMA. Finish at 20 and 10 μs. Incorrectly requiring a slot delays DMA completion to 30 μs. Separate devices introduce no cross-device competition |
| T3b Saturation and capacity | Compute and DMA each need 10 MB in 10 μs alone. Equal weights, only shared memory bandwidth limits progress. 1000 GB/s drops to zero at 5 μs and recovers at 10 μs | Each has consumed 2.5 MB at 5 μs. No progress during the stall. Both finish at 25 μs exactly once |
| T3c Exclusive residency | One 100 KiB unit, A and B each require 96 KiB and 20 μs. A wins. Its completion starts a 5 μs independent successor | A and B finish at 20 and 40 μs. Successor ends at 25 μs. Finishing both at 40 μs fails |
| T3d Stalled residents | T3c with A stalled for bandwidth from 5 to 15 μs. B arrives at 6 μs and needs no such bandwidth | A retains space until 30 μs, B ends at 50 μs. A cancelled noninterruptible activity drains without publishing |
| T3e Complementary placement | Same effective carveout and at least 2 group slots. One unit with (100 KiB, 256 KiB, 48 warps). Rounded A (70,40,16), B (20,180,16) | Each can fit only one of its kind. Allow A+B when backfill is enabled with no other constraints. B waits under a blocking grid-first rule with pending A blocks |
| T3f Fragmentation and tail | Two 100 KiB units each hold 60 KiB until 10 and 20 μs respectively. Request 70 KiB at zero | Initial 80 KiB aggregate free cannot satisfy the request. With backfill, admit at 10 μs |
| T3g Phase shift | A needs 10 μs of full memory throughput then 20 μs compute only. B needs memory for 10 μs alone. B arrives at 0 versus 10 μs | Equal weights and eligible dispatch. Makespans 40 versus 30 μs. Flag missed differences under A and refine to B |
| T3h Asymmetric residency | Two equal domains. A1 and B1 share the first, A2 alone on the second. Compute-bound, equal weights, each 10 μs alone | A2 ends at 10 μs, A1 and B1 at 20 μs. Wait for A until 20 μs. The second domain cannot accelerate the first |
| T3i Mid-flight backfill | T3h with A1 and A2 starting at zero and B1 entering the first domain at 5 μs | A1, A2, B1 end at 15, 10, 20 μs. A ends at 15 μs. Deferral also gives 20 μs wall time but incorrectly ends A at 10 μs |
| T3j Latency sensitivity | L reads 3 MB in 10 μs alone. Sustained background 600 GB/s, capacity 1000 GB/s. Fixed outstanding bytes, latency multipliers 1 and 2, reference cap 300 GB/s | Linear baseline 10 μs, doubled latency 20 μs. Both fit capacity. Disclose unknown loaded latency without a curve. These scenarios are not measured bounds |
| T3k Local release | T3h with D waiting only for A2 to release space in the second domain. D takes 5 μs alone | D enters at 10 μs and ends at 15 μs. Locking A1 and A2 together gives 25 μs even though A still ends at 20 μs |
| T3l Resident tail | 170 single-resident domains, 20 occupied by a persistent communication kernel throughout. 170 compute groups take 10 μs each with ample other resources | 150 finish at 10 μs and 20 at 20 μs. Aggregate lower bound 11.33 μs cannot serve as completion time |
| T3m Sibling bandwidth | Two domains each read 5 MB, local cap 800 GB/s each, shared 1000 GB/s, equal weights, isolated domain time 6.25 μs. In a second run add a 250 GB/s constraint only on the first domain | Both finish at 10 μs without the extra constraint. With it initial shares are 250 and 750 GB/s, A2 finishes at 20/3 μs and A1 at 20 μs. Freezing the 500 GB/s wave share delays A2 to 10 μs |

For equal shards on identical resources use section 6.1 to verify aggregate service, member completion and other contenders' progress and completion order. Deliberately break symmetry in T3h/i/k to distinguish correct local results from incorrect compression. The T3j multipliers and T3m local constraint are synthetic inputs.

<a id="blind-test"></a>

### 8.2 T6 freeze and reveal

1. Audit the history at the start of T4 and reserve unseen Grouped GEMM mapping and routing combinations first. Then consider Qwen4 chunks and concurrency or Strata prefetch order. Exclude development probes G1–G5 and known [Qwen](../../experiments/qwen) and [Strata](../../experiments/strata) outcomes. Label the actual holdout V2 for shapes, V3 for optimizations or V4 for hardware or systems.
2. Freeze workspace, hardware and software versions, candidate list and count, evidence, traffic, seeds, timing boundaries, warmup, repeats, anomaly policy, minimum detectable effect and noise rule, compute budget, predicted components and reversals. Save digests and the fixed-efficiency baseline. Score error for one point, direction for pairs and rankings over at least three candidates.
3. Report direction and magnitude, latency error, bottlenecks, regret, ties, abstentions, actual solver time per point, events and peak cohorts. Preserve failed forecasts and use fresh holdouts after revision.

For feasible candidates $X$ at equal quality and resource constraints, recommendation $\hat x$ and measured latency $T$, regret is $T(\hat x)/\min_{x\in X}T(x)-1$. Also report the distribution of relative latency errors, direction accuracy for detectable effects, rank correlation for at least three candidates (Kendall $\tau_b$), interval coverage and recommendation coverage. Separate ties within noise from abstentions due to missing evidence. Never count abstention as zero regret. Keep unmeasured predictions pending.

<a id="t4-t5"></a>

### 8.3 T4–T5 acceptance

**T4A tests native expressibility first.** Record inputs, expectations, backend results and minimal differences. Classify each case as supported directly, requiring adaptation or unsupported. Synthetic probes test mechanisms only.

| Probe | Required distinction |
|---|---|
| G1 Grouping | Express both workloads in the matrix with WorkUnits. Check 4 versus 7 tiles, order and one launch |
| G2 Tails | Vary valid rows while executing full tiles. Check useful and executed FLOPs, payload and transaction bytes separately and inspect the actual effect of effective_fractions |
| G3 Identity | Reuse one expert's tile across references and separate different experts. Check weight traffic at both all-miss and perfect-reuse-after-first-read limits |
| G4 Order | Compare AAAABCD with ABACADA. A serial, initially cold, fully associative LRU reference holding one equal-sized block misses 4 and 7 times respectively. If the backend uses a different hit model, compare projected keys and reuse distances before interpreting traffic differences |
| G5 Contention | Extract per-execution traffic and isolated domain caps by group. Use T3m to check sibling bandwidth redistribution, completion order and space release. Avoid charging for sharing twice |

**T4B/C test substitution.** Compare native analytical, TileSight and workspace Python providers on Matmul and GroupedMatmul. Materialize finite shapes first, then separately evaluate dynamic generation and replay. Keep routing and exchanges in the [multi-GPU MoE workspace](../../examples/moe_ep.py) and replace only expert compute. Check useful work, completion semantics, independent group release, Heap/SimPy parity, standalone JSON replay, solve time per point, events and peak memory. Run the same quantization and matrix task on a synthetic NPU with matrix, vector, DMA, explicit scratchpad and external memory. If the logical problem, router or DES must change, document the missing physical constraint. This tests portability only.

**T5 retrospective ablation.** Pin the implementation and inspect source for actual fusion boundaries across shared QK, softmax and both PV paths. Compare B0 fixed efficiency, B1 precision and tiles/waves, B2 adding repacking, scales, dynamic quantization and multi-component MMA, then B3 adding pipeline dependencies and residency. These labels are local to this comparison. Score microbenchmarks and serving TTFT separately for direction, magnitude, bottleneck, quality constraints and solver cost. Sweep reuse, precision and space assumptions to report reversals or unresolved terms. Neither count internal operations as launches nor multiply microbenchmark deltas by layer count to infer TTFT.

## 9. Review after the reference implementation

1. T0–T4 check contracts, composition and backend behavior. T5 revisits known results. The first V2 T6 reveal followed the [frozen protocol](../../experiments/grouped/PROTOCOL.md). The [next phase](ROADMAP.md#sufficiency) compares closed forms and event expansion within existing contracts and separately tests system sensitivity to operator errors.
2. Validate per-domain sharding on T3 and measure runtime, events, memory and cohort count. Consider a kernel Split only when costs exceed a predeclared budget and safe compression is insufficient. Any proposal must address settlement, domain rebinding, leases, dependencies, cancellation and unique terminals. Proportional replication alone cannot resolve T3i.
3. Grouped plan v2 serializes distinct group costs under common placement and space requirements. Heterogeneous footprints, indirect access, lossless low-precision snapshots and dynamic cache budgets retain limitations. Apply the [model review](MODEL_LIBRARY.md#sufficiency) to identify decision-relevant gaps. Freeze any new holdout separately and preserve the first result.
