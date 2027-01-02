<div align="center">

[中文](../zh/SIMULATOR_SURVEY.md) | English

</div>

# External Simulator & Open-Source Engine Source Survey, Mechanism Mapping, and Gap Audit

This document records upstream source-level findings across architectural simulators (**gem5 / GPGPU-Sim / Accel-Sim**), distributed, serving, and colocation simulators (**SimGrid / ASTRA-sim v2.0 / Vidur / Koordinator / ColocationSim / Llumnix**), tile-level solvers (**TileSight**), public cluster benchmarks (**`mantuoluozk/pd-bench` / `deepseek-ai/profile-data` / `EPLB`**), and open-source inference/offloading engines (**SGLang / vLLM / Strata / Fiddler / FlexGen / llama.cpp**). It specifies which structural invariants have been promoted into InfraRig, which public anchors support Tier-A cross-checks without local multi-node hardware, and which boundaries are intentionally excluded.

## 1. Positioning & Methodological Boundary: Structural Invariants vs. Black-Box Coupling

InfraRig never embeds cycle-accurate simulators, external floating-point solvers, or non-extrapolatable black-box regressors inside its discrete-event simulation (DES) kernel, nor compromises its core guarantees—stdlib-only runtime, spec-only prospective prediction, zero-code JSON replay, exact rational rate solving, and vendor-neutral parameter contracts. External codebases serve strictly as **sources of falsifiable physical and state-machine invariants** and **isolated micro-validation references**.

<a id="tilesight-evaluation"></a>
### Methodological Case Study: TileSight Optional Backend Evaluation & Archival Scope

During early `v0.2A` (`T0–T5`), InfraRig evaluated an optional lazy-loaded adapter for `tile-ai/TileSight @ 75428c41` ([tile_backend.py](../../../infrarig/library/tile_backend.py), [tile_grouped.py](../../../infrarig/library/tile_grouped.py), and [tile_probe.py](../../../experiments/grouped/tile_probe.py)). Controlled probes and [T4–T6 post-reveal diagnostics](T6_DIAGNOSIS.md) exposed five structural limitations of wrapping a third-party tile solver as a black-box dependency:

1. **Blindness to Equal-FLOP Microarchitectural Implementations**: Upstream `GenericOracle` assigns `0` default service and stall latency to `Sync` barriers and propagates load latency only when manually injected; lacking static SASS register-collision (MLP) tracking and sub-core warp rotation, it cannot explain the measured `2.82×` spread across equal-FLOP T6 kernels.
2. **Restricted Multi-CTA Residency Scheduling**: Upstream `program/analysis.py` falls back to residency `1` automatically and rejects `schedule` pipeline solving when `residency > 1`, eliminating the multi-CTA barrier-hiding variable that drives the cross-GPU ranking reversal between RTX 4070 (`M=16` fastest) and RTX 5090 D (`M=4` fastest).
3. **Cross-Expert Weight Aliasing in Grouped GEMM**: Flattening multiple MoE experts onto the M axis causes upstream `B[k, n]` coordinate projection to alias distinct expert weights as a single reused strip (T4 `G3–G5`), requiring InfraRig's `matmul.strips` to compute cold/warm misses externally and overwrite traffic assumptions.
4. **Low-Precision Lag and Preset Unit Defects**: Standard `GemmOpSpec` omits accumulator-type distinction and native Blackwell `sm_120` NVFP4 dynamic-quantization / multi-component MMA pipelines (underpredicting the T5 FP4 kernel by ~`80%`); upstream `RTX5090` presets carried an order-of-magnitude Hz scaling error on L2 bandwidth, while presets such as `H200_SXM` rely on calibrated `H100` microbenchmarks rather than pure first principles.
5. **Contract Mismatch with Exact Rational DES**: Requires an external checkout plus `NumPy / SciPy` floating-point solvers, averages bandwidth across whole waves rather than participating in dynamic multi-stream DES contention, and omits full `Options` and latency tables from program snapshots.

**Current Status**: `tile_backend.py` and `tile_grouped.py` are retained strictly as historical optional regression references and are **not recommended for new modeling**. Microarchitectural kernel differentiation uses the zero-dependency rational provider [subcore.py](../../../infrarig/library/subcore.py) and standard operator blocks. The sole concept worth retaining—steady-state initiation-interval bounds for producer-consumer pipelines constrained by finite `BufferSlots`—is expressed directly via native `CapacityResource` leases or closed rational bounds.

---

## 2. Absorbed External Mechanisms (Phases 3 through 5)

| Upstream Project & Source Files | Extracted Vendor-Neutral Grey-Box Mechanism | Target InfraRig Bottleneck | Implementation & Empirical Validation Status |
| :--- | :--- | :--- | :--- |
| **GPGPU-Sim** (`src/gpgpu-sim/shader.cc` `create_schedulers`, `barrier_set_t`, `scheduler_unit::cycle`) | Round-robin sub-core warp mapping (`i % P`) + CTA-scoped barrier isolation separating single-CTA stalls from cross-CTA hiding | RTX 4070 (`M=16` fastest) vs. RTX 5090 D (`M=4` fastest) cross-device ranking reversal | **Promoted** ([subcore.py](../../../infrarig/library/subcore.py) `subcore_analytical`, `<1e-6 ns` parity through `execution_device`; `V2-new-shapes` `4/4` direction, `0.00%` 3% screening regret; see [V2_SHAPES_RESULTS.md](../../../experiments/grouped/V2_SHAPES_RESULTS.md)) |
| **GPGPU-Sim** (`scoreboard.cc`, `abstract_hardware_model.cc` `generate_mem_accesses`) + **Accel-Sim** (`trace_driven.cc` opcodes) | Static SASS scoreboard scan for true K-loop `LDG` concurrency (MLP); per-instruction `LDS/STS` wavefront floor (`≥1`) replacing unique-bytes ÷ 128 B | T6 `2.82×` spread at equal FLOPs; `24 vs 9` shared-memory wavefront gap; V3 vectorized loads | **Promoted** ([subcore.py](../../../infrarig/library/subcore.py) `parse_sass_loop` / `StaticLoopSummary`; T6 36-pt MAPE `40.04% → 20.87%`, 5090 D `11.24%`, joint direction `98.31%`, V3 `6/6` direction) |
| **gem5** (`src/dev/hsa/hsa_packet_processor.cc` `AQLRingBuffer`, `BLOCKED_BBIT`) + **Vidur** (`sklearn_execution_time_predictor.py`) | Bounded Host–GPU submission ring (`CapacityResource`) + decomposed host CPU costs (`sched / prep / launch / post`) + toggleable sync barriers | Static `15 ms` black-box host term and post-desync QSA "wait transfer" | **Promoted (`command_ring_buffer@1`)** ([command_queue.py](../../../infrarig/components/execution/command_queue.py), validated on Qwen4 in [host_backpressure.py](../../../experiments/qwen/host_backpressure.py)) |
| **Vidur** (`vllm_replica_scheduler.py` vs. `sarathi_replica_scheduler.py`, lookup residual pattern) | Explicit Non-Hybrid (pure Prefill/Decode) vs. Hybrid batching contract (`allow_mixed_batch`), LIFO recompute preemption, and "analytical Roofline prior × local residual" calibration | Qwen4 `p0_serving` `4096 vs 8192` `10/10` ranking inversion; zero unseen extrapolation of black-box RF | **Promoted** ([batching.py](../../../infrarig/components/device/batching.py), [calibration.py](../../../infrarig/library/calibration.py); same-engine `27B → 32B` migration passed `4/4` gates with `3.47%–4.61%` post-1-probe MAPE) |
| **SimGrid** (`src/kernel/lmm/maxmin.cpp`, `Profile`) + **ColocationSim** (contention inflation) | Kernel `ResourcePolicy` (`shared` / `fatpipe` non-contending cap / `nonlinear` concurrency degradation curve) and time-series fault/degradation profiles | Linear-sharing optimism under high concurrency, non-blocking fabrics, noisy-neighbor contention, and link degradation | **Promoted & live-verified on RTX 5090 D** ([rates.py](../../../infrarig/core/rates.py) + [cluster_control.py](../../../infrarig/components/comm/cluster_control.py) `fault_profile@1`; multi-context SGLang MAPE `70.71% → 0.07%`, fault profile error `0.12%–0.20%`) |
| **ASTRA-sim v2.0** (`Sys.cc`, `Workload.cc`) | 2D hierarchical collective decomposition (`RS→AR→AG` / `RS` / `AG` / `AllToAll`) + chunk pipelining + deadlock-free split phase queues; Chakra ET hybrid trace replay | Multi-node NVLink + IB collective overlap and `v0.2B` counterfactual trace attribution | **Promoted** ([hier_collective.py](../../../infrarig/components/comm/hier_collective.py) `hier_collective@1` single-node proxy zero-fit MAPE `1.63%`; [hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py) isolated `8192` WDDM VRAM spill explaining `111.1%` residual) |
| **Cloud-Native Colocation** (Alibaba Koordinator / C-Koordinator) | Delayed-telemetry `Snapshot` + `SetCapacity` closed-loop BE suppression and hysteresis recovery controller | PD colocation vs. disaggregation, background throttling, and telemetry-lag lock-low cliffs | **Promoted & prospectively revealed** ([cluster_control.py](../../../infrarig/components/comm/cluster_control.py) `qos_controller@1`; `100.0%` tick-by-tick live match, `coloc-qos-unseen` `6/6` joint SLO & `0.0%` regret; see [COLOC_QOS_HOLDOUT_RESULTS.md](../../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)) |
| **Hybrid MoE Offloading Engines** (Strata / Fiddler / Mixtral-Offloading / llama.cpp) | Coupon-collector active-expert expectation + routing-skew blend + GPU slot LRU hit law over shared H2D links; host pinned-RAM overflow audit & unpinned floor advisory | Unpinned staging throughput cliff when offloading `59 GiB` experts on `64 GiB` host RAM | **Promoted & validated across two blind reveals** ([moe.py](../../../infrarig/components/operators/moe.py) `expert_cache_op@1`, [arch.py](../../../infrarig/library/arch.py) `host_pin_overflow`; Round-2 Strata `15/15` unpinned detection, held-out coverage `0/6 → 6/6`, Blind Agent `0.008%` regret; see [V04_R2_STRATA_UNSEEN_RESULTS.md](../../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)) |
| **Hierarchical Radix & Hybrid-State Engines** (SGLang `RadixCache` / `HiCache` / hybrid-SSM `UnifiedRadixCache`, vLLM PagedAttention) | `/`-delimited Radix LPM partial hits, leaf-first lease-protected LRU, **page-level tail trimming & tail-only L2 restore (`evict_granularity="page"`)**, **coupled recurrent-state slot LRU & lazy fork checkpoints (`lazy_branch_checkpoint`)**, async/threshold `write_through`, compressed-indexer `effective_kv_page_size`, and `topk_select_budget` | 8K–502K Agent Turn-2 write-through cliff, flat-cache whole-key eviction error (`7,152%` APE), and hybrid Mamba state-slot eviction | **Promoted & validated on 500K audit + A/B/C eviction reveal** ([radix_cache.py](../../../infrarig/components/device/radix_cache.py) `radix_prefix_cache@1`, [tiered_cache.py](../../../infrarig/components/device/tiered_cache.py), [attention.py](../../../infrarig/components/operators/attention.py); `2.57%` 500K/8K scaling APE, exact fork-checkpoint & `+9.35 ms` vs. `+9.38 ms` tail-restore delta; see [V041_LONGCTX_EVICTION_RESULTS.md](../../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)) |

---

<a id="gap-audit"></a>
## 3. Gap Audit: High-Value Unabsorbed or Partially Absorbed Mechanisms

Cross-checking the surveyed upstream designs against the explicit open bounds from Phases 3–5 identifies **7 vendor-neutral mechanisms** queued for `v0.4.2` (single-node residual closure) and `v0.5b` (multi-node cluster extrapolation):

### 3.1 Single-Node, Long-Context & Hybrid-Offload Residual Closure (Promoted in `v0.4.2`)

| Mechanism | Upstream Reference | Addressed Blind Spot & Measured Pain Point | Promoted Vendor-Neutral Implementation |
| :--- | :--- | :--- | :--- |
| **1. Exact Multi-Request Mixed-Batch Quadratic Attention Conservation** | **Vidur** `sklearn_execution_time_predictor.py` (quadratic chunk conservation) | Eliminates `2×+` quadratic causal-pair overcounting when summing `p_i` and `c_i` across concurrent or mixed-prefix prefill requests | **Promoted (`v0.4.2`)**: optional 7th `prefill_slices` tuple element on `batch@1` (`emit_prefill_slices=True`) plus `multi_req_prefill_mode="balanced"` on `gqa_attention_op@1` & `attention_op@1`, with transparent `batch[:6]` passthrough across all pipeline blocks |
| **2. Admission Watermark & Swap-vs-Recompute Preemption** | **Vidur** `VLLMReplicaScheduler` (`watermark_blocks_fraction`), **vLLM / SGLang** swap preemption | Prevents admission thrashing and separates millisecond L2 PCIe swap from multi-second full prefill recomputation at 128K–500K contexts | **Promoted (`v0.4.2`)**: optional `watermark_pages` on all batchers and `preemption="swap"` on cached batchers (swapping private full pages to downstream tiered/radix L1/L2 caches and reporting `swapped_out_reqs` / `swapped_tokens`) |
| **3. Stateful Cross-Step Expert Cache Warming & Demand-vs-Prefetch Isolation** | **gem5** `src/mem/cache/mshr_queue.cc` (`demandReserve`) + **FlexGen / Strata** working-set warming | Captures cold unpinned chunk-to-warm-decode slot convergence and foreground protection against aggressive prefetch starvation | **Promoted (`v0.4.2`)**: `stateful_warmup`, `initial_resident_slots`, `cold_max_rate`, and `flow_weight` on `expert_cache_op@1`, paired with `derive_two_phase_offload_params()` in [research.py](../../../infrarig/library/research.py) |
| **4. Sector Alignment Amplification, In-Flight Bandwidth Caps & Graph-Capture Memory Budgeting** | **GPGPU-Sim** `abstract_hardware_model.cc` (32 B sector coalescing) & `gpu-cache.cc` (`mshr_table` Little's Law cap); **vLLM / SGLang** graph pool planner | Derives ultra-sparse MoE tile, scattered KV gather, and shallow-queue DMA caps from physical parameters and budgets multi-bucket device-graph pools | **Promoted (`v0.4.2`)**: `sector_amplified_bytes()` / `inflight_bandwidth_cap()` in [_common.py](../../../infrarig/components/operators/_common.py), `sector_bytes` on `gqa_attention_op@1` & `grouped_moe_op@1`, `max_inflight_bytes` / `link_latency_ns` on `batch_transfer_op@1` & `expert_cache_op@1`, and `GraphCaptureMemorySpec` in [arch.py](../../../infrarig/library/arch.py) |

### 3.2 Multi-Node Cluster Extrapolation, Live Migration & Resilience (`v0.5b` Base & Tier-A/B Verification Completed)

| Mechanism | Upstream Reference | Addressed Blind Spot & Cluster Extrapolation Gap | Vendor-Neutral Grey-Box Implementation & Status |
| :--- | :--- | :--- | :--- |
| **5. Two-Stage Live KV Migration (`Pre-copy` + `Stop-and-copy`)** | **Llumnix** (OSDI '24) live load balancing & pre-failover draining | `kv_transfer@1` models only one-shot static copies, missing concurrent background pre-copy during active decode, final incremental KV + recurrent-state freeze (single TPOT spike), and abort rollback | **Base promoted (`v0.5b`)**: `live_kv_migrator@1` + `migration_driver@1` ([live_migration.py](../../../infrarig/components/cluster/live_migration.py)), built on `Borrow(READ)` + upfront target preallocation + `Flow` + `Allocate/Retire`, deterministic timeout tie-break & zero-leak rollback (`C12–C14` passing) |
| **6. Small-Message Protocol Steps, Multi-Rank Launch Skew & EP Straggler Amplification** | **SimGrid** SMPI/LV08 (Eager→Rendezvous latency step & reverse ACK cross-traffic) + **Vidur** (multi-GPU NCCL skew) + **ASTRA-sim v2.0** + **`deepseek-ai/EPLB`** | Captures Eager→Rendezvous handshake latency jumps between small-message Decode and large-message Prefill, wire-only reverse ACK share, once-per-op multi-rank launch skew, and routing-skew-driven EP straggler tails | **Base promoted (`v0.5b`)**: `all_reduce*` / `rdma_compute_path@1` / `hier_collective@1` add `protocol_steps*`, `ack_overhead_bps`, `rank_skew_ns`, `straggler_factor`, `inter_traffic_scale`; `grouped_moe_op@1` adds routed-only `straggler_factor`; [research.py](../../../infrarig/library/research.py) adds `derive_ep_straggler_profile()` & `derive_rank_skew_ns()` |
| **7. Two-Tier Colocation Throttling → Eviction / Migration Loop** | **Alibaba Koordinator** (throttle BE first, escalate to eviction upon sustained SLO breach) | `qos_controller@1` throttles rates via `SetCapacity` alone without escalating sustained high-watermark breaches to live migration | **Base promoted (`v0.5b`)**: added `qos_escalation_controller@1` ([control.py](../../../infrarig/components/cluster/control.py)) with strict `val > high_watermark` breach streaks and `escalate_cooldown_ticks` anti-oscillation guard (`C15` passing) |
| **8. `xPyD` PD Two-Queue Backpressure, D-Side Prefix Sharing & Static Sizing Baseline** | **`mantuoluozk/pd-bench`** (8-GPU SGLang `0.5.18` benchmark table, `calculator.py` & queue metrics) + Mooncake / DistServe | Separates target KV preallocation vs. NIC transfer queues, long-context D-side prefix sharing savings, single-token `p_only` D-bypass, and static `0.90` discount breakdown boundaries | **Base promoted (`v0.5b`)**: `pd_router@1` / `pd_prefill_endpoint@1` / `pd_decode_endpoint@1` ([pd_disagg.py](../../../infrarig/components/cluster/pd_disagg.py)), batcher `assume_prefilled`, `kv_transfer_report` two-queue breakdown, and `estimate_static_pd_sizing()` baseline helper |

### 3.3 Newly Added Public Cluster Benchmark Boundaries & Tier-A Cross-Check Anchors

1. **`mantuoluozk/pd-bench` Boundary & 4 Absorbed Insights**:
   - *Boundary*: Serves strictly as a **Tier-A published measurement anchor and static heuristic sizing baseline**; no benchmark driver scripts, hardcoded runtime `0.90` discounts, or engine-specific constants enter `infrarig/`.
   - *4 Absorbed Insights*: (1) split Decode-side waiting cleanly into **`DECODE_PREALLOC_QUEUE` (target pool capacity stall)** and **`DECODE_TRANSFER_QUEUE` (inter-node NIC transfer)** via `kv_transfer_report`; (2) bypass Decode and `kv_transfer@1` directly inside the router for single-token `p_only` requests; (3) model **D-side shared prefix caching** (`d_shared_prefix_caching` + bounded LRU directory) to raise slot concurrency and cut P→D bytes on long-context workloads; (4) extract `calculator.py` coprime `(rp, rd)` enumeration and `min(rp * p_qps, rd * d_qps) * discount` as the explicit static baseline `estimate_static_pd_sizing()` to map burst, RDMA brownout, and prefix-sharing breakdown boundaries above the published `100K/1K` (`90%` cache, `1P=3.632 QPS`, `1D=1.778 QPS` → `1P2D`) anchor.
2. **`deepseek-ai/profile-data` & `EPLB` Cross-Check Anchors**:
   - *Profiler traces & node throughput anchors*: Official public H800 Chrome traces (`prefill.json`: 4-node `EP32, TP1` dual-microbatch overlap; `decode.json`: 16-node `EP128, TP1` pure RDMA zero-SM dual-microbatch overlap) and `DeepSeek-V3/R1 Inference System Overview` node throughput anchors (Prefill `~73.7k input tok/s/node` @ `56.3%` cache hit; Decode `~14.8k output tok/s/node` @ mean `4989` KV length) serve as `Tier-A1` stage-ratio and magnitude cross-checks.
   - *`EPLB` algorithmic ground-truth anchor*: The official `EPLB` 2-layer 12-expert README example (`num_redundant_experts=4, num_groups=4, num_nodes=2, num_ranks=8, policy="hierarchical"`) and `EP144` (`256+32=288`) divisibility validate `derive_ep_straggler_profile()` replica allocation, LPT packing, and monotonic inter-node traffic scaling with zero hardcoded vendor constants.

> The `v0.5b` base implementation, `C12–C15` minimal counterexamples, `Tier-A` public benchmark/H800 trace cross-checks, and `Tier-B` zero-hint Blind Agent trial are complete; see [CLUSTER_AND_MIGRATION.md](../../en/CLUSTER_AND_MIGRATION.md) and [V05B_CLUSTER_VALIDATION_RESULTS.md](../../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md) (physical multi-node cluster reveal awaits hardware access).

---

## 4. Explicit Non-Goals & Red Lines

1. **No Cycle-Accurate Instruction Execution or Mandatory Dynamic Traces**: gem5 / GPGPU-Sim / Accel-Sim require compiled binaries or target-executed `.tracez` captures (and lag new low-bit Tensor Cores), forfeiting sub-second pre-hardware/pre-implementation DSE.
2. **No Pure Black-Box Regressors Replacing Physical Priors**: Random Forest / MLP predictors cannot extrapolate across unseen quantizations, sparse attention schemes, or hardware topologies; calibration strictly follows `analytical structural prior × local residual multiplier`.
3. **No Vendor, Engine, or Model Magic Constants in Runtime Code**: Every mechanism extracted from open-source engines (SGLang / vLLM / Strata) must be parameterized with neutral backward-compatible defaults and verified across `GPU` / `NPU` / `TPU` and `Heap == SimPy` parity.
4. **No Ad-Hoc Analytical Fitting of Closed-Source Host Driver Stalls**: Sporadic OS/driver pauses (such as WSL2 `libcuda.so` on-CPU stalls) remain isolated via `v0.2B` hybrid trace replay ([hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py)).

---

## 5. Verification & Rerun Entrypoints

Full validation matrices and blind holdout scores are documented in [SUFFICIENCY.md](SUFFICIENCY.md) and [ROADMAP.md](../../en/ROADMAP.md). Core verification commands:

```powershell
python -m infrarig.library command_ring_buffer@1
python -m infrarig.library hier_collective@1
python -m infrarig.library qos_controller@1
python -m infrarig.library fault_profile@1
python -m infrarig.library expert_cache_op@1
python -m infrarig.library radix_prefix_cache@1
python -m experiments.qwen.host_backpressure
python -m experiments.grouped.subcore_model
python -m experiments.grouped.v2_shapes_study --verify
python -m experiments.grouped.v2_shapes_reveal --score
python -m experiments.colocation.direction_c_live
python -m experiments.colocation.coloc_qos_holdout --verify
python -m examples.colocation_and_cluster
```
