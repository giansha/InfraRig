<div align="center">

[中文](../zh/MODEL_LIBRARY.md) | English

</div>

# Multi-Scale Standard Model Library & Local Refinement

InfraRig follows a **Python Workspace + Composable Blocks + `@subsystem` Decorator + Compiled Assembly** architecture: the runtime package owns stable block semantics, heterogeneous hardware resource templates (`device` / `node` / `gpu` / `gpu_node`), namespace isolation, and static contract checking, while engineers and AI agents own system topologies, expert placement, communication routing, workload drivers, and selective refinement inside standalone Python workspaces. Framework versions, calibration bundles, and validity bounds live alongside experiments or user workspaces rather than being hardcoded into the catalog.

The library supports prediction before deployment and trace diagnosis afterwards. Engineers should be able to compare designs using only hardware specifications, algorithm and implementation descriptions, workloads and explicit assumptions. Agents, target measurements and calibration data are optional. See the [workspace guide](WORKSPACE.md), [research principles](INFERENCE_SIMULATION_PRINCIPLES.md) and [roadmap](ROADMAP.md#predictive-track).

## Start from a User Workspace

Responsibilities split cleanly between the standard library and user workspaces (see the [Workspace Guide diagram](WORKSPACE.md#design-pattern-and-responsibility-boundaries)):

- **Standard Model Library Owns**: Versioned blocks in `infrarig.library` and `infrarig.library.blocks` (operators, execution streams, device scheduling & caches, communication & cluster control, traffic sources), heterogeneous hardware specs (`DeviceSpec`, `GPU`, `NPU`, `TPU`, `NodeSpec`, `device`, `node`), pure-data quantization & architecture derivation (`DType`, `QuantPolicy`, `ModelArch`, `derive_layer_params`, `MemoryBudget`, `estimate_memory_budget`), microbenchmark store & planners (`CalibrationStore`, `BenchPlan`, `build_bench_plan`, `run_microbench`), `Workspace` / `@subsystem` compilation, static validation, `refine` / `expand` refinement, and the unified CLI replay runner.
- **User Workspace Owns**: End-to-end topology, device counts and hardware parameters, expert placement and routing logic, `@subsystem` internal wiring, mixed-fidelity expansion choices, workload/fault schedules, and isolated custom behaviors via `Workspace(extra=...)`.

Run `python -m infrarig.library` to inspect all **62** registered blocks, layer assignments (`layer`), and parameter schemas (`param_specs`); filter by layer with `python -m infrarig.library --layer operator`; inspect single blocks with `python -m infrarig.library <block>` (e.g. `python -m infrarig.library grouped_moe_op@1` or `live_kv_migrator@1`); or list templates with `python -m infrarig.library --templates` (`device@1`, `node@1`, `gpu@1`, `gpu_node@1`, `paired_windows@1`, `execution_device@1`, `routed_device@1`). Copy [operator_stream.py](../../examples/operator_stream.py), [moe_ep.py](../../examples/moe_ep.py), [hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py), [continuous_batching.py](../../examples/continuous_batching.py), [closed_loop_serving.py](../../examples/closed_loop_serving.py), [tiered_kv_cache.py](../../examples/tiered_kv_cache.py), [moe_tbo.py](../../examples/moe_tbo.py), or [pd_disagg.py](../../examples/pd_disagg.py) into an empty external directory to customize and run immediately.

The catalog is structured across 7 architectural layers supporting **zero-measurement prior derivation + optional microbenchmark calibration + Roofline ceiling analysis**:
- **Heterogeneous Hardware (Sub-Device / Device / Node)**: [infrarig/library/hardware](../../infrarig/library/hardware) defines sub-device primitives (`ComputeUnitSpec` / `MemoryTierSpec` / `DispatchSpec`), abstract base `DeviceSpec` and `NodeSpec`, and built-in `GPU` (unified `compute` contention), `NPU` (decoupled Cube + Vector), and `TPU` (MXU + VPU + compiled low-launch overhead), supporting heterogeneous multi-accelerator nodes.
- **Vendor-Neutral DTypes & Architecture Derivation**: [infrarig/library/quant.py](../../infrarig/library/quant.py) provides extensible `DType` (`FP32` / `FP16` / `BF16` / `FP8` / `INT8` / `Q8_0("17/2")` / `NVFP4("9/2")` / `MXFP4("17/4")` / `W4A16_G128("33/8")`) and `QuantPolicy` / `QuantRule` (`QuantPolicy.from_hf_config()` parses `compressed-tensors` / `modelopt` / `fp8` / `awq` / `gptq` `quantization_config` and `ignore` rules); [infrarig/library/arch.py](../../infrarig/library/arch.py) adds `ModelArch.from_hf_config` (`attn_output_gate` / `output_gate_type`, sliding-window/sparse indexer geometry, decoupled `moe_layers` / `dense_ffn_layers`, `moe_latent_size` Latent-MoE, `ssm_heads`/`ssm_head_dim`/`ssm_d_state` Mamba-2 keys, and `hybrid_override_pattern` / `first_k_dense_replace`), `ModelArch.effective_kv_page_size()` (compressed-indexer page alignment), `EfficiencySpec.roofline()`, `derive_layer_params()` (automatically splitting `moe_latent_proj` and `shared_ffn` on Latent-MoE or mixed-precision layers, setting `include_pv=False` on sparse indexers, and emitting `indexer_kv_bytes_per_token`), and full-stack device + host-RAM pinning memory budgeting via `estimate_memory_budget()` / `MemoryBudget` (including `indexer_kv_bytes`, optional `recurrent_state_factor`, exact `usable_capacity_bytes` override, `DraftMemorySpec`, `GraphCaptureMemorySpec` device-graph pool budgeting, and `host_memory_bytes` / `offload_weight_bytes` page-lock overflow warnings) for any `DeviceSpec`.
- **Reusable Operator Microbenchmark Store**: [infrarig/library/calibration.py](../../infrarig/library/calibration.py) exposes `CalibrationStore`, `BenchPlan`, `build_bench_plan()`, `run_microbench()`, `make_pytorch_runner()`, and CLI (`python -m infrarig.library.calibration inspect|run`), embedding matched CSV anchors as calibrated `Flow` schedules while seamlessly falling back to analytical Roofline formulas on misses.
- **Layered Operator & System Blocks**: Operator blocks `gemm_op@1`, `gqa_attention_op@1` (`kv_budget` sparse window, `tile_union_factor` block-sparse prefill union amplification, `kv_stride` compressed indexer, `include_pv=False` score-only mode, `topk_select_budget`, `sparse_gather_mbu_bps`, `sector_bytes` alignment, and multi-request exact slices / balanced mode), `linear_attn_op@1` (GDN/Mamba $O(1)$ state), `grouped_moe_op@1` (Coupon Collector + shared experts + routing skew + optional `sector_bytes` activation rounding and synchronous EP `straggler_factor`), `expert_cache_op@1` (CPU/GPU hybrid MoE LRU expert cache with optional `stateful_warmup`, `cold_max_rate` / Little's Law in-flight caps, and `flow_weight` shared-`link` isolation), `elementwise_op@1`, `attention_op@1`, `curve_op@1`, `roofline_op@1`, `expert_stage@1`, `expert_work@1`, `batch_fork@1`, `batch_join@1`, `step_finish@1` (binding vendor-neutral `compute` / `memory` roles); execution blocks `host_thread@1`, `request_ingress@1` (HTTP/tokenizer/IPC frontend stream), `launch_overhead_op@1` (`prefill_fixed_host_ns` / `decode_fixed_host_ns` + Eager/Graph launch), `command_ring_buffer@1` (bounded Host–GPU submission ring buffer, decomposed host CPU overheads, and toggleable sync barriers), and window pipeline blocks; device blocks `continuous_batcher@1` / `serving_batcher@1` / `cached_serving_batcher@1` / `spec_batcher@1` (uncached two-phase Draft + Verify) / `spec_serving_batcher@1` (cached two-phase Draft + Verify; `use_cache=False` routes to `spec_batcher@1`, all four serving batchers support `assume_prefilled=True` direct-decode handoff mode, natively reporting `peak_kv_pages_used`, `peak_kv_pool_pages_used`, `peak_active_kv_tokens`, and `peak_running_seqs`), `state_pool_gate@1` (recurrent state-slot pool admission & prefix checkpoint flag), `prefix_cache@1` / `tiered_cache@1` (hit-threshold & async L1→L2 write-through plus auxiliary state bytes) / `radix_prefix_cache@1` (`/`-delimited Radix tree partial prefix hits, leaf-first LRU eviction, optional `evict_granularity="page"` partial tail eviction with tail-only L2 restore, optional `lazy_branch_checkpoint=True` lazy fork checkpointing, L1/L2 restore, and optional coupled `aux_state_capacity` recurrent-state eviction), `admission@1` / `staging@1` / `compute@1`; communication blocks `topk_router@1`, `barrier@1`, `p2p_link@1`, `rdma_path@1`, `rdma_compute_path@1`, `all_reduce@1`, `all_reduce_compute@1` (supporting optional `protocol_steps` / `ack_overhead_bps`, plus `rank_skew_ns` on `all_reduce*`), `hier_collective@1` (2D NVLink+IB hierarchical collectives with chunk pipelining, `protocol_steps_intra` / `protocol_steps_inter` / `ack_overhead_bps` / `rank_skew_ns` / `straggler_factor` / `inter_traffic_scale`), `kv_transfer@1` (reporting `prealloc_queue` vs. `transfer_queue` via `kv_transfer_report`), `batch_transfer_op@1` (step-level offload/embedding transfers sharing physical link contention with `tiered_cache`); cluster control & routing `rate_control@1`, `qos_controller@1` (delayed-telemetry closed-loop BE suppression), `qos_escalation_controller@1` (sustained-breach escalation to migration), `fault_profile@1` (time-series link degradation/outage/recovery profile), `live_kv_migrator@1` (two-stage live KV migration with zero-leak rollback), `pd_router@1` / `pd_prefill_endpoint@1` / `pd_decode_endpoint@1` (`xPyD` PD disaggregation, D-side prefix sharing & joint TTFT/TPOT Goodput); configurable workloads `open_workload@1`, `closed_loop_source@1`, `request_source@1` (optional `ingress_ns_per_token`), `operator_source@1`, `cache_driver@1`, `comm_driver@1`, `migration_driver@1` (standalone live migration driver).

## Local Refinement & Fixed-Duration Pipeline Example

Run `python -m infrarig.library` inside a project checkout or installed wheel environment to emit the versioned JSON catalog listing ports, units, resource roles, cost ownership, expressible behaviors, parameters, and assumptions. Both `describe()` and `components()` read the single registry in [catalog.py](../../infrarig/library/catalog.py).

The synthetic example below shares one physical egress bus where segment one loads data and segment two overlaps computing with initiating the next transfer. Moving `3 ns` of `next` compute after host submission preserves total compute work; a third variant expands launch gaps between compute bursts:

```python
from infrarig.analysis import summarize
from infrarig.library import components, paired_windows, refine

coarse = paired_windows(
    [[["load", 7, 8, 0], ["next", 9, 8, 6]]],
    workers=("load", "next"), link="bus", capacity=2,
)
tail = refine(coarse, "next", {"post_submit_compute"}, {"tail_ns": 3})
burst = refine(tail, "next", {"launch_gaps"}, {"segments_ns": [[1, 1]] * 3})
for model in (coarse, tail, burst):
    run = model.build(components()).run()
    assert run.reason == "Completed" and run.states["driver"] == 2
    print(run.now, summarize(run.spans)["overlap_ns"])
```

The outputs are `24 0`, `24 3`, and `26 2` (`ns`). Calling `model.save(path)` emits a compliant [Schema v1 Model document](CORE_CONTRACT.md#11-model-json-manifest-format) that replays standalone via `Model.load(path).build(components()).run()` without custom engines.

> **Granularity Distinction**: `job@1` / `overlap` fixed-duration pipeline templates (one in-flight job per worker instance) suit prefetch/launch window alignment studies; dynamic serving and operator-attribution blocks accept token counts, expert routing scores, batch shapes, and FLOP/byte demands directly.

## Three Orthogonal Dimensions of the Multi-Scale Library

The standard library separates *what topology is built*, *how finely a region is modeled*, and *where parameters come from* into three independent axes.

### 1. Structural Scale

Inference systems span operators through multi-node cluster fabrics. Library blocks compose hierarchically while permitting threads, streams, and transfers to bind across levels to unique shared hardware resources; any contended physical accelerator or memory pool must map to a single unique physical identity after compilation.

| Structural Layer | Standard Modeling Objects | Key Physical Identity & Shared Contention |
|---|---|---|
| Operator | GEMM / GroupGEMM, Attention (Prefill / Decode), MoE experts, Quant/Dequant, empirical cost curves | FLOPs, mandatory memory bytes (`B`), kernel path & shape efficiency |
| Thread & Execution Stream | Host prep threads, async submit queues, device streams, cross-stream dependencies | In-stream FIFO order, concurrent in-flight windows, host submission vs device start partial order |
| Sub-Device | Compute engines / shares, HBM capacity pools & bandwidth, Copy Engines | Intra-device compute, memory bandwidth, and DMA engine contention across streams |
| Device | Accelerator instances, paged KV cache, expert weight cache, recurrent state slots, batch scheduler | Capacity budgets, cache hit/reload/eviction, in-flight read/write lease lifecycles |
| Node | CPU / NUMA, pinned & pageable Host DRAM pools, PCIe root complex, NVLink/PCIe interconnects, RDMA NIC | Host staging bandwidth, shared PCIe uplinks or shared NIC egress across devices |
| Comm & Collectives | P2P transfers, async KV moves, AllToAll (EP Dispatch / Combine), AllReduce (TP) | Coupled multi-hop rate caps, fanout sharding & multi-source synchronization barriers |
| Network & Cluster | Switch ports / spine-leaf bandwidth, cross-instance routers, delayed load snapshots, fault/throttle controllers | Hotspot port congestion, stale load views, link throttling, instance failure & timeout rerouting |

### 2. Behavioral Fidelity

One structural object may offer multiple coarse-to-fine block variants, allowing one system graph to mix fidelity per subsystem. For example, an accelerator can be modeled via:

- **Whole-device throughput or piecewise serving curves**: ideal for fast cluster ratio sweeps or coarse routing checks.
- **Stage-level compute & transfer blocks**: distinguishes Prefill, Decode, and data movement while omitting sub-device launch mechanics.
- **Coupled Roofline compute & memory-bandwidth models**: derives dynamic FLOP and byte demands from runtime batch geometry via coupled `Flow` constraints.
- **Multi-stream, Copy Engine & cache-lease models**: expands host preparation, async submission, copy streams, kernel tails/launch gaps, and `SlotCache` leases to isolate missing overlap, staging stalls, or cache reload contention.

### 3. Evidence & Validity Bounds

Identical wiring topologies bind parameter sets from distinct provenance tiers: analytical hardware peaks, per-op microbenchmarks, end-to-end calibration curves, or explicit exploratory assumptions. When migrating across hardware, engine releases, or concurrency regimes, component structures and port contracts transfer cleanly while bandwidths, fixed launch latencies, efficiency factors, and overlap conditions must be re-verified and labeled with provenance.

The [v0.2A reference](ANALYTICAL_MODEL.md#reference) includes `execution_device@1`, per-domain placement, finite plans, native rational sub-core barrier providers ([subcore.py](../../infrarig/library/subcore.py)), and historical optional TileSight control adapters.

## Requirements for Predictive Models

Use [Matmul and GroupedMatmul](../../infrarig/library/matmul.py) with an explicit provider. [routed_device](../../infrarig/library/analytical.py) accepts materialized projections by batch and keeps existing routing and collective ports. The workspace handles unpriced shapes. Automated exploration and cross-device accuracy remain open. See [scope](../research/en/T4_T6_RESULTS.md).

### Comparing Implementations of the Same Algorithm

| Modeling question | What the block should document |
|---|---|
| What work does the algorithm require? | Input shapes, mathematical semantics, useful work and quality constraints. Identify dependencies on input content and runtime state |
| How does the implementation change that work? | Account for tiling, fusion, layout conversions, quantization, padding, scratch space and synchronization. Distinguish storage, compute and accumulation precision |
| How does the hardware execute it? | Identify shared resources, overlap conditions, capacity limits and cost ownership. Distinguish peak specifications, derived quantities, assumed efficiencies and fitted values |

For each optimization, account for savings and additional costs and check which changes can reach the critical path. If the model only permits speedups, document the assumptions and omitted penalties. Changing just the peak PV rate estimates ideal arithmetic savings. Recommending an FP4 implementation also requires considering dynamic quantization and layout changes.

<a id="provider-contract"></a>

### Reviewing new operators and providers

Use the [two public IRs](ANALYTICAL_MODEL.md#ir-boundary) to review future models. F0–F4 describe available information. They imply neither mandatory registry fields today nor empirical accuracy.

| Information available | Supported questions | When to refine |
|---|---|---|
| F0 Fixed duration | Solo time and queues | Bandwidth contention needs service demand |
| F1 Whole-launch service and solo caps | Screening under average bandwidth constraints | Co-residency needs space and domain bindings |
| F2 Independent groups | Residency, tails and local contention | Phase-sensitive overlap needs phase demands |
| F3 Phased groups | Dependencies, resource changes and local overlap | Fusion or reuse may require implementation details |
| F4 Private backend detail | Local tile, access trace and pipeline analysis | Identify what survives materialization into F0–F3 and what remains diagnostic only |

- **Workspaces** choose topology, hardware, implementation and mapping. Prefer native rational providers (such as [subcore.py](../../infrarig/library/subcore.py)) or custom Python cost functions (historical optional TileSight adapters are retained strictly for regression controls). Describe applicability, inputs, outputs, evidence and missing capabilities at registration. Keep backend objects out of the kernel and public messages.
- **Logical operators** declare dynamic shape origins, data identity and quality constraints. Matmul and GroupedMatmul are the first test cases. Reductions, elementwise work, gather/scatter, layout, quantization and transfers describe semantics. Implementations choose instructions and pipelines.
- **Adapters** assign each cost to one owner. Reconcile whole launches with shards, launches with internal operations, and useful with padded work. Retain resource mappings and cost provenance. Compare implementations under the same workspace, traffic and quality constraints. Recheck mapping legality on hardware changes.
- **Missing information** stays unknown. A fixed duration cannot establish co-residency. Identify missing attributes and refine, compare explicit serial and overlapping scenarios, or leave the decision open. Replay can use only exported detail even when a detailed backend produced the whole-launch summary.

### Mixed Fidelity and Local Substitution

Start screening with an ideal Roofline bound. Possible refinements include architecture-aware estimates, tile and resource residency analysis, and detailed execution pipelines. Calibration and trace replay bring additional evidence with their own limits on extrapolation. Structural scale, behavioral fidelity and evidence source are independent. A detailed analytical subsystem can coexist with coarse models elsewhere.

Refine where unknowns could change feasibility, ranking or decision regret. Preserve comparable port semantics, offered traffic and shared resource identities. Explain changes in physical work and avoid billing a cost at both parent and child. Keep the coarse model to compare forecast improvements against simulation time per design.

<a id="sufficiency"></a>

### Reviewing simplification and refinement

Keep the simplest comparable baseline in the user's workspace. These checks guide the [next comparisons](ROADMAP.md#sufficiency) using existing ports and plans.

| Question | Comparison and action |
|---|---|
| Can the model distinguish implementations? | Fix logical input. Compare issued work, conversion, memory transactions, dependencies and outstanding work. Identify distinctions lost at the cost model input. A common efficiency multiplier cannot recover a missing ranking |
| Can the subsystem be solved in isolation? | For a subgraph without external feedback, compare a closed form with expanded events. Check downstream completion, occupancy, release and visibility. Preserve relevant events when backfill, changing contention or independent releases affect successors. Use [T3i/k/m](ANALYTICAL_MODEL.md#acceptance) as counterexamples |
| Does a local change reach the service? | Check invocation shapes and counts, common background cost, overlap and critical paths. Fix external requests while allowing queue feedback to change batches. Evaluate per-request metrics and feasibility. Multiplying a microbenchmark gap by layer count alone cannot establish service gains |
| Does the added detail pay off? | Compare direction, gain magnitude, reversals, recommendation coverage and regret. Record extra parameter sources, build and solve time. Keep a simpler model when adequate. Where evidence falls short, document scope, failure cases and a discriminating measurement |

**From local costs to serving.** Record plan shapes, invocation counts, input placement, synchronization scope and waiting actors in the workspace. When replacing a metadata path, check when host submission resumes, what device work overlaps and where waits move. Replay matched arrivals and report both local time changes and service gains. See the [host overhead comparison](../research/en/SUFFICIENCY.md#host).

### Score screening separately from a unique recommendation

For a feasible set $X$ under matched quality and resource constraints, predicted time $\hat T$ and a declared tolerance $\epsilon$ define the shortlist $S=\{x\in X:\hat T(x)\le(1+\epsilon)\min_X\hat T\}$. A fixed K with a declared tie rule is another option. Define $X$ separately for tile choice, implementation choice and joint search.

- For unique recommendations, count ties as abstentions and report coverage. Regret on abstention is undefined.
- For a full shortlist retest, report candidate reduction $1-|S|/|X|$, inclusion of a measured winner and best retained regret $\min_S T/\min_X T-1$ for comparable positive measured times $T$. If any retained choice may be used, also report worst regret $\max_S T/\min_X T-1$. State the reference set and unknowns when measurements are incomplete.
- Compare with a predetermined simple policy and screening under an equal retest budget. Separate construction, solving and retesting costs. Measure device time savings independently of candidate counts. See the [joint comparison](../research/en/SUFFICIENCY.md#joint).

<a id="prediction-evidence"></a>

### Prediction Evidence and Validation Scope

Define the target hardware, software, workload and holdout boundary before each study. Report the following modes separately.

| Mode | Evidence allowed during prediction |
|---|---|
| Pure Analytical | Hardware specifications, algorithms, source code, analytical derivations and explicit unfitted assumptions. No model or parameter selection based on measured performance |
| Zero-shot Target | Empirical priors from other systems with documented provenance and transfer assumptions. Reveal target performance observations only for scoring after forecasts are frozen |
| Calibrated | Target microbenchmarks or historical traces may inform fitting. Record matches, interpolation, fallback and extrapolation. Score on independent conditions |

Skipping CSV import does not establish zero-shot status. Disclose any branch, efficiency or fixed cost chosen from target performance measurements and classify the result as calibrated. If only some blocks use target calibration, label the full graph calibrated and report provenance per block. `EfficiencySpec.roofline()` assumes ideal rates and the default `EfficiencySpec()` supplies fixed utilization priors. A ratio of simulated times cannot establish measured hardware utilization.

| Validation scope | Required check |
|---|---|
| V0 Mathematics and implementation | Check work, units, capacity and resource conservation by hand |
| V1 Physical trends | Change bandwidth, concurrency or dependencies and verify predicted bottleneck shifts under declared assumptions |
| V2 Unseen shapes | Hold out target shapes and check costs and trends |
| V3 Unseen optimizations | Freeze forecasts before revealing paired implementation results. Check direction, magnitude and ranking |
| V4 Unseen hardware or system | Hold out a device or framework and compare analytical forecasts with transferred priors |

Report V0–V4 coverage together with the prediction mode. For matched workloads and service objectives, report absolute error, error in predicted gains over baseline, direction accuracy, top-k hit rate, decision regret and search cost. Include sample counts and rates of ties and abstentions. Without independent measurements, report conditional predictions and outstanding checks.

## Domain Ports & Message Contracts

To let downstream operators, caches, and interconnects derive resource demands dynamically from runtime batching, sequence length, and expert routing, the library layers domain-specific port contracts atop base `job@1` tokens. External JSON payloads carry serializable scalars and tuples without executable code; `ObjectRef` identities and leases are always minted by the simulation kernel.

| Port Contract | Status | Core Payload Fields | Purpose & Boundaries |
|---|---|---|---|
| `token_batch@1` | Implemented | `(id, tokens_by_rank, B, scores?)` | Submits batch ID, per-source-rank token counts, bytes per activation, and optional per-token expert scores to router |
| `routed_plan@1` | Implemented | `(id, B, placement, counts, traffic, load, assignments, phase)` | Carries expert placement, source-to-expert and source-to-rank count matrices, and phase name (`fanout=True`) |
| `collective_ack@1` | Implemented | `(plan, phase, src, dst)` | Coordinate-checked completion notice returned to barriers (`fanin=True`) by links or expert stages |
| `operator_work@1` | Implemented | `(id, FLOP, B)` | Passes scalar FLOP and memory-byte work between host submission threads and `roofline_op` |
| `capacity@1` | Implemented | `B/ns` | Dynamically adjusts effective rate of a controlled `flow` resource at runtime via `rate_control@1` |
| `request@1` | Implemented | `(req_id, prompt_tokens, max_new_tokens, prefix_key, kv_bytes_per_token, slo_ns)` | Submits inference requests from static schedules or open/closed sources to batchers |
| `request_done@1` | Implemented | `(req_id, prompt_tokens, generated_tokens, prefix_key, first_token_ns, completed_ns)` | Fanned-out completion receipt driving next closed-loop turns, `state_pool_gate@1` release, end-to-end TTFT, and SLO accounting |
| `session@1` | Implemented | `(session_id, turns, base_prompt, new_prompt_per_turn, max_new_tokens, think_time_ns, prefix_key, kv_bytes_per_token, slo_ns)` | Injects multi-turn conversational or agent sessions into `closed_loop_source@1` |
| `batch@1` | Implemented | `(batch_id, prefill_tokens, decode_tokens, cached_tokens, active_seqs, total_kv_tokens, prefill_slices?)` | Unified hybrid batch token combining chunked prefill + decode work (optional 7th element `((p_i, c_i), ...)` for exact multi-request quadratic attention) |
| `step_done@1` | Implemented | `(batch_id, status)` | Step completion status (`ok` / `preempted` / `failed`), advancing request progress and releasing finished KV leases |
| `cache_op@1` | Implemented | `(op_id, action, key, units, bytes)` | Dispatches `get` / `put` / `probe` / `pin` / `unpin` / `evict` commands to `prefix_cache@1` or `tiered_cache@1` |
| `cache_slice@1` | Implemented | `(op_id, key, outcome, units, transferred_bytes, ref, version)` | Cache hit/reload/lease return carrying kernel-issued `ref` to prevent reading unready blocks |
| `comm_op@1` | Implemented | `(op_id, bytes)` | Submits byte-level collective or P2P KV transfer work to `all_reduce*` and `kv_transfer@1` |
| `migration_req@1` | Implemented | `(mig_id, kv_tokens, remaining_tokens, prefix_key, kv_bytes_per_token, slo_ns, aux_state_bytes)` | Submits live KV migration jobs from `migration_driver@1` or `qos_escalation_controller@1` to `live_kv_migrator@1` |
| `routed_pd_req@1` / `routed_pd_done@1` | Implemented | `(instance_id, req, xfer_bytes)` / `(instance_id, req_done)` | Carries instance ID, request payload, and incremental KV transfer bytes between `pd_router@1` and `pd_prefill_endpoint@1` / `pd_decode_endpoint@1` |
| `job@1` / `credit@1` / `handoff@1` / `consumed@1` | Implemented | `(id, prepare_ns, bytes, compute_ns)`, etc. | Drives bounded staging pipelines and paired two-phase asynchronous window templates |

## Component Families & Multi-GPU MoE Composition Baseline

`infrarig/library` separates layered components and hardware templates cleanly without hardcoding application topologies inside the runtime package:

| Layer (`layer`) | Code Subpackage (`components/` & `library/blocks/`) | Delivered Blocks & Abstractions (**62** Registered Blocks) | Port & Resource Binding Notes |
|---|---|---|---|
| **1. Operator** (`operator`) | `operators/` | `gemm_op@1`, `gqa_attention_op@1` (`v_head_dim`/`shared_kv_latent`/`kv_budget`/`kv_stride`/`include_pv`/`tile_union_factor`), `linear_attn_op@1`, `grouped_moe_op@1`, `expert_cache_op@1`, `elementwise_op@1` (optional `fixed_ns` launch/hook floor), `batch_fork@1`, `batch_join@1`, `step_finish@1`, `roofline_op@1`, `attention_op@1`, `curve_op@1`, `expert_stage@1`, `expert_work@1` | Uniformly bind vendor-neutral `compute` (`FLOP/ns`), `memory` (`B/ns`), and offload `link` (`B/ns`); chainable/parallel operators forward `work (batch@1) -> next (batch@1, fanout=True)`, scaling `compute` via `precision_mult` |
| **2. Thread & Stream** (`execution`) | `execution/` | `request_ingress@1` (HTTP/tokenizer/IPC host stream), `launch_overhead_op@1` (Eager vs Device Graph + phase host fixed cost), `command_ring_buffer@1` (bounded Host–GPU submission ring buffer & explicit sync barriers), `host_thread@1`, `fork_join@1`, `submit_tail@1`, `submit_burst@1`, `pair_sequence@1` | Built on [StreamQueue](../../infrarig/components/execution/stream.py) and `CapacityResource` slot pools for FIFO ordering, ring backpressure, sync bubbles, and shared host cycles |
| **3. Sub-Device & 4. Device** (`device`) | `library/hardware/` + `device/` | Sub-device `ComputeUnitSpec` / `MemoryTierSpec` / `DispatchSpec`; `DeviceSpec` ABC, `GPU`, `NPU`, `TPU`; `continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_batcher@1` (uncached Draft + Verify), `spec_serving_batcher@1` (cached Draft + Verify), `state_pool_gate@1`, `prefix_cache@1`, `tiered_cache@1`, `radix_prefix_cache@1`, `admission@1`, `staging@1`, `compute@1` | Encapsulates [SlotCache](../../infrarig/components/device/cache.py) and fixed state-pool leases; `DevicePorts.compute(op_kind)` routes operators to shared `compute` (GPU), `cube`/`vector` (NPU), or `mxu`/`vpu` (TPU) |
| **5. Node** | `library/hardware/` | `NodeSpec` / `node@1` (homogeneous & heterogeneous multi-device), `gpu_node@1` | Mounts node device collections, intra-node `local`, `tx`/`rx` NIC directions, and `host` CPU flow |
| **6. Comm & Collectives** (`comm`) | `comm/` | `topk_router@1`, `barrier@1`, `loopback@1`, `p2p_link@1`, `rdma_path@1`, `rdma_compute_path@1`, `all_reduce@1`, `all_reduce_compute@1`, `hier_collective@1` (ASTRA-sim 2D hierarchical collectives + chunk pipelining + protocol steps/skew/straggler & inter-node scaling), `kv_transfer@1` (two-queue `kv_transfer_report`), `batch_transfer_op@1` | Supports $\alpha$-$\beta$ piecewise bus curves, protocol latency steps, wire-only reverse ACK overhead, once-per-op multi-rank launch skew, intra/inter-node link overlap, optional reduction `compute` contention, `kv_pool` prealloc/transfer two-queue reporting, and per-step `batch@1` H2D/D2H transfers; topologies stay in user workspaces ([moe_ep.py](../../examples/moe_ep.py), [moe_tbo.py](../../examples/moe_tbo.py), [pd_disagg.py](../../examples/pd_disagg.py), [colocation_and_cluster.py](../../examples/colocation_and_cluster.py)) |
| **7. Network & Cluster** (`cluster`) | `cluster/` | `rate_control@1` (external rate change), `qos_controller@1` (delayed-telemetry BE suppression & hysteresis recovery), `qos_escalation_controller@1` (sustained-breach escalation to migration), `fault_profile@1` (time-series degradation/outage/recovery injector), `live_kv_migrator@1` (two-stage live KV migration with zero-leak rollback), `pd_router@1`, `pd_prefill_endpoint@1`, `pd_decode_endpoint@1` (`xPyD` PD disaggregation & D-side prefix sharing) | Pairs with `ResourcePolicy` (`shared` / `fatpipe` / `nonlinear` concurrency curves), `Workspace.observe()` delayed snapshots, and `assume_prefilled=True` target batchers for colocation, live migration, and `xPyD` cluster resilience studies (`comm/cluster_control.py` retained as a backward-compatible re-export shim) |
| **Cross-Cutting: Workloads** (`workload`) | `workloads/` | `open_workload@1`, `closed_loop_source@1`, `request_source@1` (optional `ingress_ns_per_token`), `operator_source@1`, `cache_driver@1`, `comm_driver@1`, `migration_driver@1` | Multiple workload sources fan into `serving_batcher@1` / `cached_serving_batcher@1` (`fanin`) and claim completions via `fanout`; `migration_driver@1` drives standalone live migration benchmarks |
| **Pure-Data Derivation, Calibration & Cluster Helpers** | `library/quant.py` + `library/arch.py` + `library/calibration.py` + `library/research.py` | `DType`, `QuantRule`, `QuantPolicy` (`from_hf_config`), `EfficiencySpec` (`roofline()`), `ParallelSpec`, `ModelArch` (`from_hf_config`), `derive_layer_params()`, `MemoryBudget`, `estimate_memory_budget()`, `CalibrationStore`, `BenchPlan`, `build_bench_plan()`, `run_microbench()`, `make_pytorch_runner()`, `derive_ep_straggler_profile()` (`EPStragglerProfile`), `derive_rank_skew_ns()`, `estimate_static_pd_sizing()` (`StaticPDRatioCandidate` / `StaticPDSizingResult`) | Never constructs a `Workspace` or topology; computes full-stack memory budgets with overflow warnings, lazily loads CSV benchmarks with Roofline fallback, and derives redundant-expert straggler/inter-node factors, multi-rank launch skew, and static `xPyD` sizing baselines |

### Complex Parameter Schema Reference (Full Specs via `python -m infrarig.library <block>`)

| Block | Parameter | Schema & Boundary Semantics |
|---|---|---|
| Operator blocks (`gemm_op@1` / `gqa_attention_op@1` / `linear_attn_op@1` / `grouped_moe_op@1` / `elementwise_op@1`) | `weight_bits` / `kv_bits` / `precision_mult` / `mfu_bps` / `mbu_bps` / `calib_points` | Bit-widths & precision multipliers accept positive ints or rational strings `'p/q'` (e.g. `NVFP4='9/2'`, `MXFP4='17/4'`, `W4A16_G128='33/8'`); `mfu_bps` / `mbu_bps` in `1..10000` bps; `routing_skew_bps` in `0..10000` bps; optional `calib_points` + `calib_ref_compute_rate` / `calib_ref_memory_rate` store single-layer anchors (1D `[[tokens, ns]]`, phased 1D `[[phase, tokens, ns]]`, or 2D `[[phase, tokens, kv_len, ns]]`) scaling calibrated `Flow` demands while preserving multi-stream contention and Roofline extrapolation |
| `launch_overhead_op@1` | `graph_max_tokens` / `graph_max_seqs` / `graph_prefill` / `prefill_fixed_host_ns` / `decode_fixed_host_ns` | Uses `graph_replay_ns` when `graph_max_tokens > 0` and/or `graph_max_seqs > 0` (supporting speculative `bs*(k+1)` graphs) is satisfied alongside `(prefill == 0 or graph_prefill)`, else `kernels_per_step * eager_per_kernel_ns`; adds shared `fixed_host_ns` plus phase-specific `prefill_fixed_host_ns` / `decode_fixed_host_ns` |
| `command_ring_buffer@1` | `segments_per_prefill` / `segments_per_decode` / `sync_blocking` / `sched_*` / `prep_*` / `post_*` | Binds a finite slot pool `cmd_ring` (`pool/slot`) ahead of any downstream `batch@1 -> step_done@1` device chain, decomposing schedule/prep/launch/postprocess host costs across `K` FIFO segments while tracking `ring_backpressure_ns`, `sync_wait_ns` (`sync_blocking=True`), and `exposed_host_ns` |
| `hier_collective@1` / `all_reduce*` / `rdma_compute_path@1` | `collective` / `protocol_steps*` / `ack_overhead_bps` / `rank_skew_ns` / `straggler_factor` / `inter_traffic_scale` | 2D hierarchical collectives (`all_reduce` RS->AR->AG, `reduce_scatter`, `all_gather`, `all_to_all`) use 3 deadlock-free phase lanes for chunk pipelining; `protocol_steps` switches startup latency along strictly increasing `[[min_bytes>=1, step_alpha_ns>=0]]`; `ack_overhead_bps` (`0..10000`) scales physical link demand only without inflating GPU reduction FLOPs; `rank_skew_ns` applies once per multi-rank op (never multiplied by `chunks`); `hier_collective@1` adds `straggler_factor >= 1` and `inter_traffic_scale in [0, 2]` (`0` bypasses inter-node transfer) |
| `grouped_moe_op@1` | `straggler_factor` | Default `1` (omitted at default); accepts `int >= 1` or `'p/q'` rational, scaling only the routed-expert branch $T_{\text{routed}} = T \cdot \sigma_{\text{strag}}$ (and anchoring 1D `calib_points` at $T_{\text{routed}}$) while keeping shared experts `I_shared` at `1x` local tokens |
| `kv_transfer@1` | `kv_transfer_report` | Preserves all parameters and event timing while reporting `completed_ops`, `total_bytes`, `total_prealloc_wait_ns`, `max_prealloc_wait_ns`, `total_transfer_ns`, `max_transfer_ns`, `peak_prealloc_queue` (genuinely blocked pool waiters), `peak_transfer_queue` (in-flight transfers), and per-op `ops` breakdown |
| `live_kv_migrator@1` / `qos_escalation_controller@1` | `src_step_ns` / `max_precopy_rounds` / `stop_copy_threshold_pages` / `abort_timeout_ns` / `escalate_after_ticks` / `escalate_cooldown_ticks` / `migration_plan` | `live_kv_migrator@1` enforces `src_pool != dst_pool` over single or 3-hop links, pins source pages via `Borrow(READ)` with upfront target upper-bound preallocation, runs token-exact Stage 1 concurrent pre-copy (`max_precopy_rounds=0` degrades to Stop-and-copy), charges `aux_state_bytes` and `peak_tpot_ns` in Stage 2 freeze, favors `handoff` on exact timeout ties, and executes zero-leak `fallback` on strict timeout or busy denial; `qos_escalation_controller@1` increments `breach_streak` on strict `val > high_watermark` and suppresses ticks `k+1..k+K` (`K = escalate_cooldown_ticks`) after firing at tick `k` |
| `pd_router@1` / `pd_*_endpoint@1` | `num_p` / `num_d` / `p_policy` / `d_policy` / `affinity_max_load_skew` / `d_shared_prefix_caching` / `d_cache_capacity_pages` / `ttft_slo_ns` / `tpot_slo_ns` | Supports `round_robin` / `least_inflight` / deterministic `zlib.crc32` `prefix_affinity` with load-skew overflow; bypasses Decode and `kv_transfer@1` for single-token requests (`max_new_tokens==1`); `d_shared_prefix_caching=True` handles `'/'` `#pages` and flat-key partial suffix transfers with bounded LRU eviction (`d_cache_capacity_pages`), reporting `prefill_only_ttft_ns`, `kv_handoff_ns`, `e2e_ttft_ns`, `decode_tpot_ns`, and joint `goodput_requests` / `goodput_pct` / `goodput_qps` |
| `qos_controller@1` / `fault_profile@1` | `source_id` / `metric_key` / `high_watermark` / `low_watermark` / `schedule` | `qos_controller@1` polls delayed `Snapshot` views and applies multiplicative BE throttling (`suppress_bps`) and additive hysteresis recovery (`restore_bps`) via `SetCapacity`; `fault_profile@1` applies strictly increasing `[[at_ns, capacity], ...]` link degradation, outage (`0`), and recovery schedules |
| `request_ingress@1` / `batch_transfer_op@1` | `fixed_cycles` / `cycles_per_token` / `max_worker_rate` / `bytes_per_token` / `max_inflight_bytes` | `request_ingress@1` charges `fixed_cycles + cycles_per_token * prompt_tokens` to host `compute` upstream of scheduling with per-thread `max_worker_rate` cap; `batch_transfer_op@1` charges `fixed_bytes + bytes_per_token * n_tokens + bytes_per_seq * active_seqs` (with optional `alpha_ns`, `max_rate`, Little's Law `max_inflight_bytes / link_latency_ns` ceiling, and `flow_weight`) over a shared link per `batch@1` step |
| `expert_cache_op@1` / `batch_fork@1` | `cache_slots` / `routing_skew_bps` / `stateful_warmup` / `cold_max_rate` / `flow_weight` | `expert_cache_op@1` bills H2D expert-miss bytes and optional per-miss host staging overhead over a shared `link` (`B/ns`) using coupon-collector active expert occupancy and skewed LRU hit rates (or explicit overrides), supporting optional `stateful_warmup` cross-step slot warming, `cold_max_rate`, Little's Law in-flight caps, and `flow_weight` demand/prefetch isolation while reporting `total_expert_fetches`, `total_expert_misses`, `effective_hit_rate`, and `total_h2d_bytes`; `batch_fork@1` duplicates a single `batch@1` to parallel downstream branches in zero time, pairing with `batch_join@1` to model compute–offload overlap |
| `spec_batcher@1` / `spec_serving_batcher@1` / `state_pool_gate@1` | `spec_draft_steps` / `use_cache` / `slots_per_req` / `allow_prefix_cache` | `spec_serving_batcher(..., use_cache=True)` returns `spec_serving_batcher@1` (requires wiring `cache_req`/`cache_res` to `prefix_cache`/`tiered_cache`); `use_cache=False` or `spec_batcher(...)` returns uncached `spec_batcher@1` without cache ports; both run `spec_draft_steps` draft rounds via `draft_dispatch` / `draft_done` before target `dispatch` verification; `state_pool_gate@1` acquires `slots_per_req` from `state_pool` and strips `prefix_key` when `allow_prefix_cache=False` |
| `open_workload@1` | `profiles` | Non-empty `[[weight>=1, prompt_tokens>=1, max_new_tokens>=1, kv_bytes_per_token>=1, slo_ns>=0], ...]` deterministically sampled by weight |
| `open_workload@1` | `phases` | Non-decreasing phase windows `[[start_ns>=0, interval_ns>=1, count>=1], ...]` for `mode="phases"` |
| `closed_loop_source@1` | External `session@1` | `[session_id, turns>=1, base_prompt>=1, new_prompt_per_turn>=0, max_new_tokens>=1, think_time_ns>=0, prefix_key, kv_bytes_per_token>=1, slo_ns>=0]` |
| `curve_op@1` | `ref_compute_rate` / `*_points` | Empirical table proxy: `[[x>=0, ns>=0], ...]` (strictly increasing `x`, non-decreasing `ns`); `solo_ns = base_ns + interp(prefill) + interp(decode) + interp(total_kv)` where empty tables or `x=0` contribute `0`, `0 < x <= x0` scales from origin (or `y0` if `x0==0`), and `x > x_last` extrapolates via terminal slope |
| `continuous_batcher@1` / `serving_batcher@1` / `cached_serving_batcher@1` / `spec_serving_batcher@1` | `policy` / `allow_mixed_batch` / `assume_prefilled` / `watermark_pages` / `preemption` / `emit_prefill_slices` / `spec_*` | `policy` supports `'decode_first' \| 'prefill_first' \| 'fcfs'`; optional `allow_mixed_batch=False` enforces phase-pure prefill or decode batches; all four serving batchers (including `spec_batcher@1`) support `assume_prefilled=True` to skip duplicate prefill FLOPs and enter decode directly (for PD targets and migration handoffs); optional `watermark_pages` reserves free pages for active decodes against new waiting admissions; cached batchers support `preemption='recompute' \| 'swap'` (swapping private full pages to downstream tiered/radix L1/L2 caches and restoring over `restore_link` on resume, reporting `swapped_out_reqs` / `swapped_tokens`); optional `emit_prefill_slices=True` emits 7-tuple per-request slices; `spec_draft_tokens=k>=1` samples accepted tokens in `1..k+1` via `spec_accept_weights` and `seed` |

### Multi-GPU MoE & Mixed-Granularity Wiring Diagram

[examples/moe_ep.py](../../examples/moe_ep.py) wires multi-node EP purely inside a user workspace while expanding host submission threads selectively on `GPU 2`:

```mermaid
flowchart LR
    R["topk_router@1<br/>fanout routing plan"] --> D["@subsystem exchange(dispatch)<br/>loopback / intra-node p2p / cross-node rdma + barrier"]

    D --> G0["GPU 0 · expert_stage@1<br/>Coarse Roofline"]
    D --> G1["GPU 1 · expert_stage@1<br/>Coarse Roofline"]

    subgraph GPU2["GPU 2 · @subsystem submitted_expert"]
        P["expert_work@1"] --> H["host_thread@1"]
        H --> OP["roofline_op@1"]
    end

    D --> P
    D --> G3["GPU 3 · expert_stage@1<br/>Coarse Roofline"]

    G0 --> C["@subsystem exchange(combine)<br/>reverse paths + barrier fanin"]
    G1 --> C
    OP --> C
    G3 --> C
```

Identical blocks compose single-device hybrid MoE, tiered caches, and long-context serving pipelines:

- **Hybrid MoE & Operator Attribution**: Bind per-operator stages (`launch_overhead_op` → `elementwise_op` → `gemm_op` → `gqa_attention_op` / `linear_attn_op` → `grouped_moe_op` → `step_finish`) on a single `device`, adding `tiered_cache` and `batch_transfer_op` for host–device residency and H2D overlap ([hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py)).
- **Long-Context Serving & Hybrid State Pools**: Chain `request_ingress` and `state_pool_gate` ahead of `cached_serving_batcher` / `spec_serving_batcher`, wiring `prefix_cache` / `tiered_cache` and independent draft `@subsystem` graphs ([experiments](../../experiments)).

## Hierarchical Subsystems, Local Expansion & Runtime Tooling

### 1. Construction-Time `@subsystem` (`Workspace` + `@subsystem`)

Wrap reusable, nestable subgraphs with isolated namespaces in `@subsystem`, expand them with `w.add(name, ...)`, and bind external shared resource handles explicitly. `Workspace.compile()` validates contracts and lowers nested nodes into stable paths (`gpu2/device`) inside standard `Model` JSON—requiring zero special engine extensions.

### 2. Post-Export Refinement (`refine` & `infrarig.assembly.expand`)

Programmatically refine exported `Model` JSON (e.g., expanding `expert_stage@1` into `expert_work@1 -> host_thread@1 -> roofline_op@1`) via `refine` or low-level `infrarig.assembly.expand` while checking three invariants statically:

1. **Boundary Port Compatibility**: Mappings cover every original port, preserving `schema`, `unit`, pool identity, and `fanout`/`fanin` attributes while forwarding external link delays (`event.source` becomes the leaf child name).
2. **Physical Resource Identity Conservation**: External shared resources keep pointing to identical physical IDs; newly introduced internal resources (`host`, `hbm`, staging pools) bind explicitly to their parent device/node without duplicating shared egress ports.
3. **Cost Ownership Exactness**: Expanded child components take over parent `costs` cleanly—zero double counting, zero dropped obligations.

### 3. Replay Boundaries, CLI, Scope Metrics & Diagnostic Exports

- **Standard-Only vs Workspace Extensions**: Standard-block graphs compile to code-free JSON replayable anywhere via `python -m infrarig <model.json>` (or `infrarig`). Workspace-local `Workspace(extra=...)` behaviors never touch the global catalog and require bundling the trusted Python implementation alongside JSON.
- **Scoped Busy & Overlap Analytics**: [intervals.py](../../infrarig/analysis/intervals.py) summarizes both graph-wide `global` concurrency and per-`scope` busy/overlap metrics across arbitrary domain stages in `Workspace(stages=..., overlap=...)`, preventing cross-device concurrency from registering as false single-GPU overlap.
- **Hierarchy Metadata & L1 Exports**: `Workspace.compile()` saves `@subsystem` hierarchy trees and exposed ports in `metadata.hierarchy`; [trace_export.py](../../infrarig/analysis/trace_export.py) and [topology_export.py](../../infrarig/analysis/topology_export.py) expose `--export-trace`, `--export-mermaid`, `--export-dot`, `--export-svg`, and `--collapse`.

## Workflow for Engineers and Agents

1. **State the Question & Counterexamples**: Fix candidate configs, non-negotiable quality/resource constraints, target metrics (throughput, TTFT, TPOT, tail latency, or ranking), and acceptable decision regret. Partition calibration, diagnostic, and holdout sets before fitting and archive a coarse baseline.
2. **Map Source & Topology inside a Standalone Workspace**: Map devices, threads, streams, barriers, cache pools, and routing in your workspace, separating source-permitted edges, configured edges, trace-observed edges, and untested hypotheses using correlation IDs rather than timestamp proximity.
3. **Compose Standard Blocks & `@subsystem` First**: Query `python -m infrarig.library` and `--templates`, assemble an end-to-end running graph at coarse granularity first, validate physical identity uniqueness via `Workspace.compile()`, and then fill calibrated or exploratory parameters.
4. **Choose the path supported by the evidence.** Before deployment, pair external arrivals and shared assumptions across designs, recompute work and check feasibility, bottlenecks and reversals. For diagnosis, align admission, cache events, routing, host submissions, device spans and visibility by scope using `by_scope` to locate the earliest divergence.
5. **Refine by decision sensitivity.** Use a local `@subsystem` or apply `refine` / `expand` to existing JSON. Check semantic equivalence conditions, cost changes and the source of each new parameter.
6. **Isolate Extensions, Retain Competing Hypotheses & Score Holdouts**: Prototype missing mechanisms inside `Workspace(extra=...)` first and promote only after cross-system or counterexample validation. Freeze structure and params before evaluating holdout sets; report unseparated mechanisms if total error hides canceling sub-errors, and explicitly mark extrapolated assumptions plus decision-inversion bounds and minimal follow-up measurements when cluster traces are absent.
