<div align="center">

[中文](../zh/CLUSTER_AND_MIGRATION.md) | English

</div>

# InfraRig v0.5b Multi-Node Cluster Extrapolation, Two-Stage Live KV Migration & Resilience Architecture

**Status: Implemented and validated via Tier-A public benchmark cross-checks and Tier-B zero-hint Blind External Coding Agent evaluation ([Validation Report](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md); live multi-node hardware validation remains pending physical cluster access).** Built on the [v0.1 Core Contract](CORE_CONTRACT.md), [v0.3A Native Constrained DSE](CONSTRAINED_DSE.md), [v0.3B Deterministic Research Toolkit](MIGRATION_AND_REVIEW.md), the `v0.4.1/v0.4.2` single-node long-context and mixed-batch base, and `v0.5a` single-node colocation and fault injection, this specification completes Phase 6 multi-node distributed serving (**A: `xPyD` Prefill–Decode disaggregated clusters with live migration**, **B: multi-node TP/EP aggregated clusters with fault resilience**) along with a dual-track public-benchmark cross-check protocol for environments without local multi-node hardware.

[Research Principles](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 Core Contract](CORE_CONTRACT.md) · [v0.3A DSE Contract](CONSTRAINED_DSE.md) · [v0.3B Research Toolkit](MIGRATION_AND_REVIEW.md) · [External Simulator Survey](../research/en/SIMULATOR_SURVEY.md) · [Roadmap](ROADMAP.md)

---

## 1. Intent, Core Scenarios & Evidence Boundaries

### 1.1 Why `v0.5b`

Through `v0.4`–`v0.4.2`, InfraRig eliminated single-node residuals in mixed-batch quadratic attention, L2 swap preemption, cross-step expert warming, sector-alignment amplification, and graph-capture memory budgeting. However, when engineers or external Coding Agents extrapolate single-node models to 8–144 GPU clusters to resolve the following two classes of architecture decisions, the standard catalog still lacks three distributed physical mechanisms:

1. **Multi-node TP/EP protocol latency steps, launch skew, and hot-expert straggler effects (Cluster Form B)**:
   - Existing `all_reduce@1` and `hier_collective@1` assume a single fixed `alpha_ns` and uniform rank load. Real inter-node RDMA (e.g., DeepEP small-packet Eager / low-latency pure RDMA vs. large-packet Rendezvous / Normal forwarding) exhibits a pronounced **protocol handshake latency step** between small-message Decode and large-message Prefill, **reverse control/ACK cross-traffic overhead**, and **multi-rank launch/barrier synchronization skew**.
   - Under large-scale Expert Parallelism (`EP32`–`EP144`), dynamic routing skew makes the slowest rank hosting hot experts the bottleneck (straggler) of the global Combine barrier; redundant expert replication and node-grouped routing (e.g., DeepSeek `EPLB`) specifically target lowering both this amplification ratio and the cross-node traffic share.
2. **Llumnix-style append-only two-stage live KV migration & fault rollback (shared by Cluster Forms A & B)**:
   - Existing `kv_transfer@1` captures only one-shot blocking P→D handoff after Prefill finishes; it cannot represent **live hot migration** of an actively decoding long-context request triggered by load balancing, tidal autoscaling, or link/colocation alerts.
   - Real live inference migration (e.g., Llumnix, OSDI '24) exploits the **immutable-history, append-only** invariant of KV Cache: Stage 1 copies historical KV pages concurrently in the background without pausing source Decode; Stage 2 briefly freezes only the final tiny incremental KV delta (plus non-precopyable in-place recurrent/SSM slots), keeping stall downtime to a **context-length-independent $O(1)$ single-step TPOT spike** while rolling back cleanly without leaks on target pool exhaustion or link outage timeout.
3. **`xPyD` PD-disaggregation two-queue backpressure, two-tier throttle→migrate governance & static sizing baseline (Cluster Form A)**:
   - In production PD-disaggregated deployments (e.g., Mooncake, DistServe, SGLang PD, and `pd-bench`), Decode-side requests wait sequentially in a **target KV preallocation queue (`prealloc_queue`)** and an **inter-node NIC transfer queue (`transfer_queue`)**. Under long-context high-hit workloads, enabling **D-side shared prefix caching** simultaneously relieves per-node concurrency ceilings and reduces P→D cross-node transfer bytes.
   - Engineering rules of thumb often estimate `xPyD` ratios with a static linear discount `min(x·P_qps, y·D_qps) × 0.90`, but a fixed discount cannot predict where bursty arrivals, silent RDMA brownouts, D-side KV capacity cliffs, or live-migration spikes break **per-request joint Goodput (TTFT and TPOT both within SLO)**.

### 1.2 Dual-Track Evidence Classification Without Local Multi-Node Hardware

Because the current development and verification environment has single-node GPUs (RTX 5090 D / RTX 4070 Laptop) rather than a local multi-node RDMA cluster, `v0.5b` enforces a strict **dual-track evidence classification policy**:

- **Tier-A · Published First-Party Traces & Benchmark Cross-Checks (`published_benchmark_crosscheck`)**:
  Validates structural models directly against upstream open-source profiler traces, algorithmic ground truths, and published measurement tables with zero fitting and zero hardcoding:
  1. **`deepseek-ai/profile-data` + `DeepSeek-V3/R1 Inference System Overview` + `DeepEP` + `EPLB`**: Uses official public H800 PyTorch Profiler Chrome traces (`prefill.json`: 4-node `EP32, TP1`, 16K tok/GPU dual-microbatch overlap; `decode.json`: 16-node `EP128, TP1`, 4K KV, 128 concurrency pure RDMA zero-SM dual-microbatch overlap), `EPLB` redundant-expert hierarchical/global packing ground truth, and online H800 node throughput anchors (Prefill `~73.7k input tok/s/node` @ `56.3%` cache hit; Decode `~14.8k output tok/s/node` @ mean `4989` KV length).
  2. **`Llumnix` (OSDI '24) published migration laws**: Checks the $O(1)$ length independence of Stage 2 freeze downtime (single-step TPOT spike) as context scales from 4K→128K (contrasted against `max_precopy_rounds=0` traditional Stop-and-copy $O(L)$ linear degradation), as well as tail-latency and per-request Goodput recovery under burst imbalance and colocation throttling.
  3. **`mantuoluozk/pd-bench` public 8-GPU SGLang `0.5.18` measurement table + Mooncake/DistServe laws**: Anchors on the published `100K input / 1K output` (`90%` prefix cache, `1P = 3.632 QPS`, `1D = 1.778 QPS` → `1P2D`) point and maps divergence/reversal boundaries between the static linear `0.90` discount baseline and InfraRig DES cluster simulation across Poisson/burst arrivals, RDMA brownouts, and D-side prefix-sharing toggles.
- **Tier-B · Local Calibrated Single-GPU Priors → Multi-Node Analytical Extrapolation (`single_node_calibrated_cluster_extrapolation`)**:
  Reuses frozen local RTX 5090 D operator/cache calibration priors to assemble multi-node cluster constrained DSE and VoI minimal probe plans, then runs a fresh **zero-hint Blind External Coding Agent** cluster selection trial. All reports and docs explicitly label this evidence tier and never present analytical extrapolation as local multi-node measurements.

### 1.3 Goals, Non-Goals & Anti-Goals

**Goals**:
- **Zero intrusion into `core/` and `assembly/`**: Modify zero lines in `infrarig/core/` or `infrarig/assembly/`; preserve pure Python 3.11+ stdlib exact-rational execution (`SimPy` remains optional with strict `Heap == SimPy` dual-backend parity).
- **Backward compatibility & frozen-hash preservation**: Every new parameter on existing blocks (`all_reduce@1`, `all_reduce_compute@1`, `rdma_compute_path@1`, `hier_collective@1`, `grouped_moe_op@1`, `kv_transfer@1`, and the four standard batchers) has a neutral default and is omitted from `Block.params` when equal to default, keeping all historical frozen Model JSON SHA-256 hashes bit-identical.
- **Orthogonal composable new standard blocks (catalog `56 → 62`)**: Add `live_kv_migrator@1`, `migration_driver@1`, `qos_escalation_controller@1`, `pd_router@1`, `pd_prefill_endpoint@1`, and `pd_decode_endpoint@1` so arbitrary `xPyD` disaggregated clusters, D-side shared prefix caches, two-stage live migrations, and throttle→migrate loops assemble purely from standard blocks and replay standalone via `python -m infrarig <model.json>`.
- **Vendor-neutral research helpers**: Provide redundant-expert straggler/packing derivation (`derive_ep_straggler_profile`), multi-rank launch-skew estimation (`derive_rank_skew_ns`), and the static linear `xPyD` sizing baseline (`estimate_static_pd_sizing`) in `infrarig/library/research.py`.

**Non-Goals**:
- No packet-level RoCE PFC pause frames, switch-queue microbursts, or congestion-control protocols (DCQCN/TIMELY); nonlinear network contention and brownouts remain modeled via `FlowNetwork`, `ResourcePolicy(sharing="nonlinear")`, and `fault_profile@1`.
- No instantiation of `144×144` fully connected per-pair path graphs for `EP144` (retain small-scale `N×N` `rdma_compute_path@1` for exact cross-checks; model large-scale EP via `hier_collective@1` plus analytical straggler factors).
- No runtime dependencies on external collective libraries, PyTorch, or load generators; no L2/L3 web frontend work.

**Anti-Goals**:
- **Zero hardcoded vendor/model/report magic constants**: `infrarig/` source code must never contain `deepseek`, `h800`, `5090`, `sglang`, `llumnix`, hardcoded runtime `0.90` cluster fudge factors, `73700`, or `14800` (academic citations strictly inside docstring `Reference(s)` sections excluded).
- **Zero capacity leaks or silent request drops**: On live-migration target-pool exhaustion, link outage, or timeout rollback, both `src_pool` and `dst_pool` must uphold strict integer conservation (`free + reserved_pending + allocated == capacity`), and rolled-back requests must continue serving through the `fallback` port.
- **Zero evidence-tier conflation**: Never describe Tier-A published cross-checks or Tier-B single-GPU extrapolations as "locally measured multi-node cluster validation".

---

## 2. Architecture Alternatives & Design Selection

| Track | Approach | Core Trade-Off | Decision |
|---|---|---|---|
| **Option 1 · Layered multi-scale standard blocks + public trace/benchmark dual-track cross-check** | Extend aggregate collectives with protocol steps/skew/straggler factors + `EPLB` derivation helpers; build `live_kv_migrator@1`, `qos_escalation_controller@1`, and `pd_router@1` family on native kernel leases; cross-check against 3 public benchmarks + 1 single-GPU-extrapolated Blind Agent trial | Completes `EP32`–`EP144` and `xPyD` constrained DSE in seconds while preserving dynamic RDMA rate recomputation, per-step TPOT migration spikes, and zero-leak fault rollback semantics | **Adopted** |
| Option 2 · Full explicit per-rank topology expansion | Instantiate every rank and $N^2$ inter-node path actor for 32–144 GPUs | Intuitive at `<= 8` GPUs, but balloons to $10^3$–$2\times 10^4$ path actors per layer at `EP32`/`EP144`, inflating JSON size and DSE runtime by >100× | Rejected (kept only for `<= 8`-rank cross-checks) |
| Option 3 · Pure queueing / static analytical extrapolation layer | Use DES for single nodes, collapse multi-node sizing and migration into closed-form equations | Millisecond evaluation, but loses in-flight RDMA rate recomputation, Stage 2 Goodput-breaking spikes, and closed-loop fault control | Retained strictly as `M5b-3` **static baseline**, not primary model |

---

## 3. Detailed Sub-Milestone Technical Contracts

### 3.1 `M5b-1` · Small-Message Protocol Steps, Multi-Rank Launch Skew & EP Straggler Effects

#### 3.1.1 Piecewise Protocol Latency Steps, Reverse ACK Overhead & Launch Skew (`comm_ops.py` & `hier_collective.py`)

Add unified exact-rational helpers for single-domain and hierarchical collectives in `infrarig/components/comm/comm_ops.py`:

1. **Piecewise protocol latency steps `protocol_steps`**:
   - Type: `list[[min_bytes: int >= 1, step_alpha_ns: int >= 0]]` (strictly increasing `min_bytes`, default `[]`, omitted from `Block.params` at default).
   - Mathematical model (following SimGrid SMPI `smpi_config` / LV08 Eager → Rendezvous protocol switches): given the stage message size $S_{\text{msg}} \ge 0$ and base startup latency $\alpha_0 = \text{alpha\_ns}$:
     $$\alpha_{\text{proto}}(S_{\text{msg}}) = \begin{cases} \alpha_0, & S_{\text{msg}} < b_0 \text{ or } \text{protocol\_steps is empty} \\ \alpha_k, & k = \max \{ j \mid b_j \le S_{\text{msg}} \} \end{cases}$$
   - `hier_collective@1` supports separate `protocol_steps_intra` (looked up by per-chunk bytes $\lceil S / K \rceil$) and `protocol_steps_inter` (looked up by per-chunk inter-node phase bytes: $\lceil S / (K \cdot N_{\text{intra}}) \rceil$ for AllReduce/RS/AG, $\lceil S / K \rceil$ for All-to-All).
2. **Multi-rank launch/barrier synchronization skew `rank_skew_ns`**:
   - Type: `int >= 0` (default `0`, omitted at default).
   - Mathematical model (following Vidur multi-rank sync jitter): when effective participating ranks $> 1$ and the op is not zero-bypassed, total fixed startup wait is:
     $$T_{\text{fixed}}(S_{\text{msg}}) = \alpha_{\text{proto}}(S_{\text{msg}}) + \text{rank\_skew\_ns}$$
     (In `hier_collective@1`, `rank_skew_ns` is applied **once** before chunk 0 phase 0 via `Fixed(rank_skew_ns)` or folded into the first chunk/phase lead latency, never multiplied by `chunks = K`.)
3. **Reverse control/ACK cross-traffic overhead `ack_overhead_bps`**:
   - Type: `int` in `0..10000` (default `0`, omitted at default).
   - Mathematical model (following SimGrid LV08 reverse ACK bandwidth share and RDMA CQE/ACK framing): after bus factor $\gamma$ and piecewise bandwidth efficiency $\eta(S)$ produce effective payload $B_{\text{eff}}$, reverse ACK/control frames consume **physical link bandwidth only** and never inflate GPU reduction SM compute. Thus `_make_comm_flow` keeps `Flow.remaining = B_eff`, sets link resource demand to $a_{\text{link}} = (10000 + \text{ack\_overhead\_bps}) / 10000$ (equivalent to $B_{\text{wire}} = B_{\text{eff}} \cdot a_{\text{link}}$ bytes with no SM contention), and leaves GPU compute demand at `compute_flops_per_byte` (never charging NIC ACKs to SM FLOPs).
   - Applicable blocks: `all_reduce@1`, `all_reduce_compute@1`, `rdma_compute_path@1` (`protocol_steps`, `ack_overhead_bps`) and `hier_collective@1` (`protocol_steps_intra`, `protocol_steps_inter`, `ack_overhead_bps`, `rank_skew_ns`).

#### 3.1.2 EP Straggler Amplification & Grouped-Routing Inter-Node Scaling (`hier_collective.py` & `moe.py`)

1. **`hier_collective@1` straggler and inter-node routing factors** (keeps `requires = {"intra_link", "inter_link"}` unchanged for 100% backward compatibility):
   - `straggler_factor`: `int >= 1` or rational string `'p/q'` `>= 1` (default `1`, omitted at default). Hot-rank send/receive amplification ratio $\sigma_{\text{strag}} \ge 1$ relative to ideal uniform load, multiplying effective bytes in each phase by $\sigma_{\text{strag}}$.
   - `inter_traffic_scale`: `int` or rational string `'p/q'` $\in [0, 2]$ (default `1`, omitted at default). Models node-grouped limited routing (e.g., capping each token to at most $M$ target nodes) or redundant-expert localization: when `inter_traffic_scale == 0`, inter-node phase bytes become `0` (automatically bypassing the phase when `alpha_inter == 0`).
2. **`grouped_moe_op@1` synchronous EP straggler compute/memory factor** (`infrarig/components/operators/moe.py`):
   - Adds optional `straggler_factor`: `int >= 1` or rational string `'p/q'` `>= 1` (default `1`, omitted at default).
   - Mathematical model: under synchronous EP barriers, global step latency is governed by the slowest rank receiving the most routed tokens, whereas DP-replicated shared experts (`shared_intermediate_size = I_shared`) always process local `T` tokens on every rank. Therefore $\sigma_{\text{strag}}$ scales **only the routed-expert branch**:
     $$T_{\text{routed}} = T \cdot \sigma_{\text{strag}}, \qquad E_{\text{active}} = \min\!\left(N_{\text{local}},\ T_{\text{routed}} \cdot K,\ f_{\text{occ}}(N_{\text{local}}, K, T_{\text{routed}}, \text{routing\_skew\_bps})\right)$$
     $$\text{FLOPs} = L \cdot M \cdot 2 \cdot H \cdot \left(T_{\text{routed}} \cdot K \cdot I_{\text{moe}} + T \cdot I_{\text{shared}}\right)$$
     (`_expected_active_experts` extends its single-token guard to `tokens <= 1` returning `top_k` while evaluating fractional `T_routed > 1` bounded by $T_{\text{routed}} \cdot K$; when 1D `calib_points` are supplied, `interp_1d_clamped` anchors on the straggler rank's effective routed load $T_{\text{routed}}$.) Routed activation bytes `A_routed` likewise scale with $T_{\text{routed}}$ (including optional `sector_bytes` rounding), while shared-expert weights and activations stay at `1x`. When `straggler_factor == 1`, behavior is bit-identical to `v0.4.2`.
3. **Vendor-neutral EPLB straggler & inter-node traffic derivation helpers (`infrarig/library/research.py`)**:
   - Export `derive_ep_straggler_profile(expert_loads, *, num_ranks, num_nodes=1, num_redundant_experts=0, policy="none", num_groups=1) -> EPStragglerProfile`:
     - **Divisibility & precondition checks** (matching upstream `deepseek-ai/EPLB` and production `EP144` `256+32=288`): require $E = \text{len(expert\_loads)} \ge 1$, $\text{num\_ranks} \ge 1$, $\text{num\_nodes} \ge 1$, $\text{num\_redundant\_experts} \ge 0$, $\sum w_e > 0$, `num_ranks % num_nodes == 0`, `(E + num_redundant_experts) % num_ranks == 0`; when `policy == "none"`, require `num_redundant_experts == 0` (implying `E % num_ranks == 0`); when `policy == "hierarchical"`, additionally require `E % num_groups == 0`, `num_groups % num_nodes == 0`, and `num_redundant_experts % num_nodes == 0`. Raise `ValueError` loudly on any violation (never silently fall back).
     - **Static baseline & replication packing rules**:
       - `raw_straggler_factor`: uses **order-preserving contiguous balanced chunks** (`q, rem = divmod(E, R)`, first `rem` ranks carry `q + 1` consecutive experts, rest carry `q`; equals `E // R` when divisible) to compute exact `Fraction` $\max_r L_r / \bar{L}$ (`1` when `num_ranks == 1`).
       - `policy == "none"`: no rebalancing; `balanced_straggler_factor == raw_straggler_factor`.
       - `policy == "global"`: greedily iterate `num_redundant_experts` times, adding 1 replica to the expert with maximum per-replica load `Fraction(w_e, c_e)` (tie-break smallest expert ID), then LPT-pack all replicas descending by `Fraction(w_e, c_e)` onto the least-loaded rank with remaining slot capacity.
       - `policy == "hierarchical"`: LPT-pack `num_groups` evenly onto `num_nodes` by group load sum, then independently run `num_redundant_experts // num_nodes` greedy replications and intra-node GPU LPT packing inside each node.
     - **Exact `inter_node_traffic_scale` formula**:
       - Returns `Fraction(0)` when `num_nodes == 1`.
       - When `num_nodes > 1`, let $f_{\text{local}}(e) = |\{\text{nodes hosting} \ge 1 \text{ replica of expert } e\}| / N_{\text{nodes}}$. Under uniform DP source-node arrivals and local-replica-first routing, cross-node routing probability is $p_{\text{inter}} = \left(\sum_e w_e (1 - f_{\text{local}}(e))\right) / \sum_e w_e$; normalized by the uniform un-replicated baseline $p_{\text{unif}} = (N_{\text{nodes}} - 1) / N_{\text{nodes}}$:
         $$\text{inter\_node\_traffic\_scale} = \frac{p_{\text{inter}}}{(N_{\text{nodes}} - 1) / N_{\text{nodes}}} \in [0, 1]$$
         (Equals `Fraction(1)` with no cross-node replicas and decreases monotonically as hot experts replicate across nodes.)
   - Export `derive_rank_skew_ns(single_rank_jitter_ns, ranks) -> int`: extreme-value order-statistic approximation $\lfloor \sigma \cdot \sqrt{2 \ln R} \rfloor$ (`0` when $R=1$) for deriving `rank_skew_ns` explicitly in workspaces.

---

### 3.2 `M5b-2` · Llumnix-Style Two-Stage Live KV Migration (`live_kv_migrator@1`) & Two-Queue Backpressure Breakdown

#### 3.2.1 Disaggregated / Migration-Target Direct Decode Mode (`batching.py`)

Add an optional boolean parameter to all four serving batchers (`serving_batcher@1`, `cached_serving_batcher@1`, `spec_batcher@1`, `spec_serving_batcher@1`):
- `assume_prefilled: bool = False` (default `False`, omitted from `Block.params` when `False`).
- Exact semantics:
  - When `assume_prefilled=True`, an incoming `(req_id, prompt_tokens, max_new_tokens, prefix_key, kv_bytes_per_token, slo_ns)` at `arrive` signifies that historical KV for `prompt_tokens` was already computed upstream by a Prefill instance or source migration instance and transferred to the target node.
  - If `use_cache=True`, `prefix_key != ""`, and `prompt_tokens >= page_size`, reuse existing `batching.py` lookup rules to query and pin up to `(prompt_tokens - 1) // page_size` shared prefix pages in the local cache (e.g., D-side `radix_prefix_cache@1`, retaining at least 1 unshared suffix token; `matched_tokens = matched_pages * page_size`), then initialize `computed = prompt_tokens` and `cached_prefix_tokens = matched_tokens`.
  - On the first scheduling step, since `computed == target_prompt`, the batcher incurs **zero duplicate Prefill FLOPs**, allocates pages on target `kv_pool` only for private suffix `private_tokens = (prompt_tokens + take) - cached_prefix_tokens`, and enters `decode` directly (`first_token_ns` records completion of the first target Decode step). Note: the 1-microstep handoff gap where upstream `kv_transfer@1` releases its staging lease right before emitting `done` and downstream `D Batcher` allocates steady-state pages on the next microstep is an explicit non-invasive simplification of `v0.5b` (capacity backpressure remains guarded at both `kv_transfer` preallocation and `D Batcher` `watermark_pages`).

#### 3.2.2 `kv_transfer@1` Two-Queue Observability Upgrade (`comm_ops.py`)

Without altering any `kv_transfer@1` parameter, port, or execution timestamp (preserving 100% of frozen hashes), attach `finish=comm.kv_transfer_report` to split queueing into the two physical queues matching `pd-bench` (`DECODE_PREALLOC_QUEUE` vs. `DECODE_TRANSFER_QUEUE`):
- `completed_ops: int`
- `total_bytes: int`
- `total_prealloc_wait_ns: Fraction`, `max_prealloc_wait_ns: Fraction` (capacity-block wait from `Acquire` to `Granted` on target `kv_pool`)
- `total_transfer_ns: Fraction`, `max_transfer_ns: Fraction` (post-grant `alpha_ns` + 3-hop RDMA `Flow` in-flight duration)
- `peak_prealloc_queue: int` (peak concurrent requests genuinely blocked awaiting `kv_pool` preallocation) and `peak_transfer_queue: int` (peak concurrent transfers active on the NIC)
- `ops: dict[op_id, {"bytes", "pages", "prealloc_wait_ns", "transfer_ns"}]`

#### 3.2.3 New Standard Blocks `live_kv_migrator@1` & `migration_driver@1`

```mermaid
stateDiagram-v2
    [*] --> SrcPinned: Receive migration_req@1\nAllocate(src_pool) -> downgrade Borrow(READ)
    SrcPinned --> PreallocTarget: Acquire(Allocate(dst_pool), on_busy)
    PreallocTarget --> FallbackSource: Denied(BUSY) or abort_timeout_ns Cancel
    PreallocTarget --> Stage1Precopy: Granted (record prealloc_wait_ns)\nmax_precopy_rounds >= 1 and dirty_pages > threshold
    PreallocTarget --> Stage2Freeze: Granted and (max_precopy_rounds == 0\nor dirty_pages <= threshold)
    Stage1Precopy --> Stage1Precopy: Round Flow completes; source advances g_r Decode steps\nappending KV pages; continue if more rounds needed
    Stage1Precopy --> Stage2Freeze: dirty_pages <= threshold\nor max_precopy_rounds hit or remaining == 1
    Stage1Precopy --> FallbackSource: abort_timeout_ns triggers Stop(Flow)
    Stage2Freeze --> CommitHandoff: Source pauses Decode\nfinal incremental KV + aux_state_bytes finishes
    Stage2Freeze --> FallbackSource: abort_timeout_ns triggers Stop(Flow)
    CommitHandoff --> [*]: Release+Retire(src_pool & dst_staging)\nEmit("handoff", request@1) -> target D Batcher
    FallbackSource --> [*]: Release+Retire(dst_pool & src_staging)\nEmit("fallback", request@1) -> source D Batcher (0 leaks)
```

1. **Port & resource binding contract**:
   - Block name: `live_kv_migrator@1` (`layer="cluster"`, implemented in `infrarig/components/cluster/live_migration.py`, builder in `infrarig/library/blocks/cluster.py`; `infrarig/components/cluster/` aligns 1:1 with `library/blocks/cluster.py` and `--layer cluster`, while `components/comm/cluster_control.py` remains a backward-compatible re-export shim).
   - Input port: `arrive` — `Port("migration_req@1", "mig_id,kv_tokens,remaining_tokens,prefix_key,kv_bytes_per_token,slo_ns,aux_state_bytes", external=False, fanin=True, validate=validate_migration_req)`.
   - Output ports:
     - `handoff` — `replace(_INTERNAL_REQUEST, fanout=True)` (successful commit; emits updated `request@1` to target `serving_batcher@1(assume_prefilled=True).arrive`).
     - `fallback` — `replace(_INTERNAL_REQUEST, fanout=True)` (target busy denial or timeout/outage rollback; emits progress-preserving `request@1` back to source instance `arrive`).
   - Resource bindings: `{"src_pool": ("pool", "page"), "dst_pool": ("pool", "page"), "tx": ("flow", "B/ns"), "fabric": ("flow", "B/ns"), "rx": ("flow", "B/ns")}`, cost tag `("transfer",)`.
     - Enforces `src_pool != dst_pool`; deduplicates physical flow path via `unique_links = tuple(dict.fromkeys((tx, fabric, rx)))`, so builder `live_kv_migrator(...)` accepts either a single shared NIC `link=...` (bound to `tx=fabric=rx=link`) or explicit 3-hop `(tx=..., fabric=..., rx=...)`.
2. **Parameters & four-part mathematical model**:
   - `page_size: int >= 1` (default `16`)
   - `src_step_ns: int >= 1` (source per-token Decode step duration in ns during concurrent Stage 1 pre-copy)
   - `max_precopy_rounds: int >= 0` (default `3`; `0` degenerates to pure Stop-and-copy baseline)
   - `stop_copy_threshold_pages: int >= 1` (default `2`: enter Stage 2 once uncopied dirty pages $\le$ threshold)
   - `alpha_ns: int >= 0` (default `0`: per-round Stage 1 RDMA startup latency)
   - `stage2_alpha_ns: int >= 0` (default `0`: Stage 2 freeze handshake/startup latency)
   - `src_on_busy: "WAIT" | "REJECT"` (default `"WAIT"`: initial source pool allocation policy; `"REJECT"` denial exits immediately via `fallback` with `abort_reason="src_busy"` and zero leaks)
   - `dst_on_busy: "WAIT" | "REJECT"` (default `"WAIT"`)
   - `abort_timeout_ns: int >= 0` (default `0` disables timeout; `> 0` arms a `Fixed(abort_timeout_ns)` watchdog from migration start; bidirectional swaps using `dst_on_busy="WAIT"` should set `abort_timeout_ns > 0` or `dst_on_busy="REJECT"` to break symmetric full-pool waits)
   - `flow_weight: int >= 1 | 'p/q'` (default `1`: fair-share link weight)
   - `stage: str` (default `"kv_migrate"`)
   - **Key invariants & ownership boundaries**:
     - **Self-contained migration-window ownership (zero double billing)**: `live_kv_migrator@1` owns the migrating request exclusively across the migration window—neither `src_batcher` nor `dst_batcher` holds it until `handoff` (to `dst_batcher(assume_prefilled=True)`) or `fallback` (to `src_batcher(assume_prefilled=True)`), simultaneously honoring `Capacity.retire()` (`owner == actor`) and avoiding duplicate `src_pool` occupancy or duplicate request IDs.
     - **Source `Borrow(READ)` pin & upfront target upper-bound preallocation (eliminates Stage 1 AB-BA deadlock)**:
       - Initial source pages $P_{\text{src},0} = \lceil \text{initial\_kv\_tokens} / \text{page\_size} \rceil$ release their initial `WRITE` lease immediately and acquire `Borrow(ref, mode="READ")` held until completion.
       - Target pool preallocates the migration-window upper bound $P_{\text{dst,max}} = \lceil (\text{initial\_kv\_tokens} + \text{remaining\_tokens} - 1) / \text{page\_size} \rceil$ **once upfront** in `PreallocTarget` (governed by `dst_on_busy`, recorded as `prealloc_wait_ns`), avoiding any blocking `dst_pool` expansion during Stage 1.
     - **Stage 1 concurrent source decode & exact byte conservation**:
       - Round $r$ elapsed time $\Delta t_r = t_{\text{round\_end}} - t_{\text{round\_start}}$ **includes both round `alpha_ns` handshake and `Flow` transfer** (background RDMA setup does not pause source GPU Decode). Transfer size uses exact uncopied token bytes $B_r = (\text{current\_kv\_tokens} - \text{copied\_tokens}) \cdot \text{kv\_bytes\_per\_token}$, while `dirty_pages = ceil((current_kv_tokens - copied_tokens) / page_size) <= stop_copy_threshold_pages` governs only Stage 2 entry—guaranteeing Stage 1 + Stage 2 KV bytes equal exactly $\text{final\_kv\_tokens} \cdot \text{kv\_bytes\_per\_token}$.
       - After each round, accumulated substep time $t_{\text{acc}} = t_{\text{rem}} + \Delta t_r$ advances $g_r = \min(\text{remaining\_left} - 1, \lfloor t_{\text{acc}} / \text{src\_step\_ns} \rfloor)$ tokens on the source (retaining at least `1` token so emitted `request@1` always satisfies `max_new_tokens >= 1`). Incremental `src_pool` page appends use non-blocking `on_busy="REJECT"`: if `src_pool` fills up, migration jumps immediately to **Stage 2 Freeze** onto the already-preallocated `dst_pool`.
     - **Stage 2 freeze & single-step TPOT spike accounting**: Once frozen, Stage 2 transfers $B_{\text{stage2}} = (\text{current\_kv\_tokens} - \text{copied\_tokens}) \cdot \text{kv\_bytes\_per\_token} + \text{aux\_state\_bytes}$. Freeze duration is $\text{downtime\_ns} = t_{\text{commit}} - t_{\text{stage2\_start}}$, and peak per-token latency on the migration step is $\text{peak\_tpot\_ns} = \text{src\_step\_ns} + \text{downtime\_ns}$.
     - **Deterministic timeout tie-break & zero-leak rollback**: Activity naming (`1_...` < `9_watchdog`) orders Stage 2 completion ahead of the watchdog timer so an exact tie (`elapsed == abort_timeout_ns`) deterministically commits `handoff`; only strict timeouts or `Denied("BUSY")` trigger rollback. Both `handoff` and `fallback` release and `Retire` all held `src_pool` and `dst_pool` objects in the same microstep, guaranteeing zero dangling leases and zero capacity leaks.
3. **Companion external driver `migration_driver@1` (`layer="workload"`)**:
   - Because `assembly/validation.py` forbids `external=True` + `fanin=True` on the same input and requires all outputs wired, `migration_driver@1` (`infrarig/components/workloads/drivers.py`, builder in `infrarig/library/blocks/workloads.py`, re-exported alongside all 7 workload sources/drivers in `components/workloads/__init__.py`) provides external `arrive` (`migration_req@1`), internal `fanin` `handoff` / `fallback` (`_INTERNAL_REQUEST`), and internal `send` (`migration_req@1`) for standalone migration tests and `C12`–`C15` counterexamples.

---

### 3.3 `M5b-3` · Two-Tier Throttle→Migrate Governance, `xPyD` Cluster Routing & Dual-Track Validation

#### 3.3.1 Two-Tier Throttle→Migrate Controller `qos_escalation_controller@1` (`components/cluster/control.py`)

To keep existing `qos_controller@1` (zero output ports) 100% compatible with historical models, add `qos_escalation_controller@1` (`layer="cluster"`):
- Input port: `control` (`qos_signal@1`, external `'start' | 'stop'`).
- Output port: `escalate` (`Port("migration_req@1", ..., fanout=True)`, wired directly to `live_kv_migrator@1.arrive`).
- Inherits all Tier-1 hysteresis throttle/restore parameters from `qos_controller@1`, plus:
  - `escalate_after_ticks: int >= 1` (default `3`): consistent with `qos_controller@1`, uses strict **`val > high_watermark`** for breach detection; maintains consecutive `breach_streak` (`+1` when `val > high_watermark`, reset to `0` when `<= high_watermark`). Emits one Tier-2 migration when `breach_streak >= escalate_after_ticks` and cooldown is zero (does **not** reset `breach_streak` on fire; throttled solely by cooldown or natural recovery `<= high_watermark`).
  - `escalate_cooldown_ticks: int >= 0` (default `2`): firing at 0-based tick $k$ suppresses ticks $k+1 \dots k+K$ ($K = \text{escalate\_cooldown\_ticks}$), so the earliest next eligible tick is **$k + K + 1$** (`K = 0` allows consecutive firing at $k + 1$ to reproduce over-migration oscillation counterexample `C15`).
  - `migration_plan: list[[mig_id, kv_tokens, remaining_tokens, prefix_key, kv_bytes_per_token, slo_ns, aux_state_bytes]]`: pre-declared candidate migration queue popped sequentially on escalation; once exhausted, continues Tier-1 bandwidth suppression and increments `exhausted_escalations`.

#### 3.3.2 Vendor-Neutral `xPyD` Disaggregated Routing Family: `pd_router@1`, `pd_prefill_endpoint@1`, `pd_decode_endpoint@1`

```mermaid
flowchart LR
    WL["open_workload@1 / request_source@1"] -->|request@1| R["pd_router@1 (xPyD routing + joint Goodput)"]
    R -->|routed_pd_req@1| PE0["pd_prefill_endpoint@1 (#0..x-1)"]
    PE0 -->|max_new=1| PB0["P Batcher + P Operators (+ P RadixCache)"]
    PB0 -->|request_done@1| PE0
    PE0 -->|routed_pd_done@1| R
    R -->|routed_pd_req@1| DE0["pd_decode_endpoint@1 (#0..y-1)"]
    DE0 -->|comm_op@1| KVX["kv_transfer@1 (D prealloc + RDMA Flow)"]
    KVX -->|comm_op@1| DE0
    DE0 -->|request@1| DB0["D Batcher (assume_prefilled=True) + D Operators (+ optional D RadixCache)"]
    MIG["live_kv_migrator@1"] -.->|handoff / fallback| DB0
    DB0 -->|request_done@1| DE0
    DE0 -->|routed_pd_done@1| R
    R -->|merged e2e request_done@1| WL
```

To avoid `validation.py` unwired-port errors and support arbitrary `num_p >= 1`, `num_d >= 1` topologies (implemented in `infrarig/components/cluster/pd_disagg.py`):

1. **`pd_router@1` (`layer="cluster"`)**:
   - Inputs: `arrive` (`_INTERNAL_REQUEST`, `fanin=True`), `p_done` (`_ROUTED_PD_DONE`, `fanin=True`), `d_done` (`_ROUTED_PD_DONE`, `fanin=True`).
   - Outputs: `p_dispatch` (`_ROUTED_PD_REQ`, `fanout=True`), `d_dispatch` (`_ROUTED_PD_REQ`, `fanout=True`), `completed` (`_REQUEST_DONE`, `fanout=True`).
   - Parameters:
     - `num_p: int >= 1`, `num_d: int >= 1`
     - `p_policy: "round_robin" | "least_inflight" | "prefix_affinity"` (default `"least_inflight"`)
     - `d_policy: "round_robin" | "least_inflight" | "prefix_affinity"` (default `"least_inflight"`)
     - `affinity_max_load_skew: int >= 0` (default `2`, omitted at default): under `"prefix_affinity"`, empty `prefix_key` falls back to `"least_inflight"`; non-empty keys hash root segment `root = prefix_key.split("/")[0]` deterministically across processes via `h = zlib.crc32(root.encode("utf-8")) % N` (never Python's salted `hash()`). Route to `h` when `inflight[h] <= min(inflight) + affinity_max_load_skew`, else overflow to `argmin(inflight)` (tie-break smallest instance ID).
     - `d_shared_prefix_caching: bool = False`, `page_size: int = 16`, `d_prefix_max_tokens: int = 0`, `d_cache_capacity_pages: int = 0` (last three omitted at default):
       - When `d_shared_prefix_caching=True`, `pd_router@1` maintains a per-`D_j` page-bounded LRU prefix directory (sized to match `D_j`'s `l1_pool` when `d_cache_capacity_pages > 0` so evicted prefixes never falsely skip transfer; `0` means unbounded).
       - Prefix matching supports both: (a) `'/'`-delimited `#pages` keys matching `radix_prefix_cache@1` (e.g., `"doc90k#360/q1#40"`, matching longest cached ancestor `360 * page_size` tokens and transferring only suffix `40 * page_size`); (b) flat keys (e.g., `"docA"`, matching `min(d_prefix_max_tokens if d_prefix_max_tokens > 0 else prompt_tokens - 1, prompt_tokens - 1) // page_size * page_size`, keeping at least 1 unshared suffix token consistent with `batching.py`).
       - P→D `kv_transfer` bytes equal $\max(0, \text{prompt\_tokens} - \text{matched\_shared\_tokens}) \cdot \text{kv\_bytes\_per\_token}$.
     - `ttft_slo_ns: int = 0`, `tpot_slo_ns: int = 0` (optional per-request dual SLA thresholds; when `> 0`, `pd_router_report` tracks joint `goodput_requests`, `goodput_pct`, and `goodput_qps`).
   - End-to-end timing merge semantics:
     - Request arrives `t_arrive` → dispatches to `P_i` (with `max_new_tokens=1`, finishes at `t_p_done`).
     - If `orig_max_new_tokens == 1` (`p_only`), **bypass Decode directly inside `pd_router@1`** (never emits `d_dispatch`, never touches `kv_transfer@1` or `D.kv_pool`; `first_token_ns = completed_ns = t_p_done`).
     - If `orig_max_new_tokens > 1`, dispatch to `D_j`: execute `kv_transfer` (full or shared-prefix delta bytes, finishing at `t_xfer_done`), then enter `D_j` (`remaining = orig_max_new_tokens - 1`, `assume_prefilled=True`, finishing at `t_d_done`).
     - Merged `request_done@1` reports `first_token_ns = t_xfer_done`, while `pd_router_report` separates `prefill_only_ttft_ns = t_p_done - t_arrive`, `kv_handoff_ns = t_xfer_done - t_p_done`, `e2e_ttft_ns = t_xfer_done - t_arrive`, and `decode_tpot_ns = (t_d_done - t_xfer_done) / (orig_max_new_tokens - 1)`.
2. **`pd_prefill_endpoint@1` (`layer="cluster"`)**:
   - Parameter: `instance_id: int >= 0`. Filters `target_id == instance_id`, rewrites `max_new_tokens = 1` into local P Batcher, wraps completion `(instance_id, req_done)` back to `pd_router.p_done`.
3. **`pd_decode_endpoint@1` (`layer="cluster"`)**:
   - Parameter: `instance_id: int >= 0`. Filters `target_id == instance_id`; sends `(req_id, xfer_bytes)` to paired `kv_transfer@1` (`kv_pool` prealloc queue + 3-hop RDMA transfer); on `xfer_done`, forwards `remaining_tokens >= 1` to local `D Batcher(assume_prefilled=True)` (or returns completion immediately if `remaining_tokens == 0`).

#### 3.3.3 Static Linear `xPyD` Sizing Baseline (`infrarig/library/research.py`)

Add pure-stdlib `estimate_static_pd_sizing(p_qps, d_qps, *, input_len, output_len, p_gpus_per_node=8, d_gpus_per_node=8, discount=0.90, max_nodes_per_side=16) -> StaticPDSizingResult`:
- Distilled from `mantuoluozk/pd-bench` `calculator.py` coprime `(rp, rd)` enumeration and `min(rp * p_qps, rd * d_qps) * discount`, serving strictly as an **explicit static heuristic baseline** for `M5b-3` cluster DSE to quantify steady-state agreement and decision regret under bursty arrivals, RDMA brownouts, D-side prefix sharing, and live migration.

---

## 4. Minimal Counterexamples & Four-Part Validation Plan

### 4.1 Kernel/Component Minimal Counterexamples (`C12`–`C15`)

Add deterministic dual-backend (`Heap == SimPy`) minimal counterexamples under `tests/`:
- **`C12` · Append-only two-stage Pre-copy $O(1)$ downtime vs. Stop-and-copy $O(L)$ linear stall**: Scaling migrated context from `4K` to `64K` under fixed inter-node bandwidth verifies `max_precopy_rounds=3` bounds `downtime_ns` via `stop_copy_threshold_pages`, whereas `max_precopy_rounds=0` scales `downtime_ns` by `16×`.
- **`C13` · Weighted NIC sharing between background migration and foreground P→D `kv_transfer`**: Verifies low-weight Stage 1 migration (`flow_weight="1/4"`) yields bandwidth to `flow_weight=1` foreground transfers with exact `FlowNetwork` in-flight rate recomputation.
- **`C14` · Target exhaustion / link outage (`fault_profile@1` `0 B/ns`) zero-leak timeout rollback**: Injects mid-transfer outage triggering `abort_timeout_ns`, verifying `Stop(Flow)`, final `allocated == 0, reserved_pending == 0` on both pools, and 100% completion via `fallback` on source.
- **`C15` · Two-tier escalation cooldown preventing over-migration under telemetry lag**: Contrasts `escalate_cooldown_ticks=0` (consecutive over-migration oscillation) against `escalate_cooldown_ticks >= ceil(telemetry_delay / interval)` (migrating only the minimal requests needed to clear breach).

### 4.2 Cluster-Level Dual-Track Cross-Checks & Blind Agent Trial (`experiments/cluster/`)

To keep offline CI (`uv run --offline`) 100% reproducible without committing multi-megabyte raw external profiler dumps, all Tier-A anchors are extracted into compact, self-contained frozen JSON files under `experiments/cluster/anchors/` carrying full provenance (upstream URL, version/date, hardware spec, and `evidence_tier`):

1. **`Tier-A1` DeepSeek H800 public traces & EPLB cross-check (`v05b_deepseek_ep_crosscheck.py` + `anchors/deepseek_profile_anchors.json`)**:
   - Captures stage-ratio anchors from `deepseek-ai/profile-data` (`prefill.json` `EP32` dual-microbatch overlap; `decode.json` `EP128` pure RDMA zero-SM overlap) and `DeepSeek-V3/R1 Inference System Overview` node throughput anchors; verifies `derive_ep_straggler_profile` against skewed weights (including the official `EPLB` README 2-layer 12-expert example) and checks H800 throughput magnitude and overlap direction.
2. **`Tier-A2` Llumnix live migration & two-tier governance study (`v05b_llumnix_migration_study.py` + `anchors/llumnix_osdi24_anchors.json`)**:
   - Reproduces 4K–128K migration downtime curves, hybrid-model `aux_state_bytes` (SSM slot) Stage 2 increments, and P99 TPOT / joint Goodput comparisons across `no migration` vs. `Tier-1 throttle only` vs. `Tier-2 throttle + migrate` under burst skew.
3. **`Tier-A3` PD disaggregation sizing, `pd-bench` anchor & static `0.90` breakdown (`v05b_pd_disagg_dse_study.py` + `anchors/pd_bench_sglang_anchors.json`)**:
   - Aligns on the published 8-GPU SGLang `0.5.18` `100K/1K` (`90%` cache) `1P2D` steady-state anchor, then sweeps `(burstiness × RDMA brownout × D-side prefix sharing × xPyD ratio)` using the `v0.3A` reversal-boundary locator to map where the static `0.90` discount breaks down relative to DES.
4. **`Tier-B` Local 5090 D calibrated cluster DSE + zero-hint Blind External Coding Agent trial (`v05b_blind_agent_cluster_trial.py`)**:
   - Reuses frozen local RTX 5090 D hybrid-model single-GPU priors read-only (from [v041_longctx_eviction_study.py](../../experiments/qwen/v041_longctx_eviction_study.py), modifying zero frozen files) to build a multi-node candidate set spanning `xPyD` ratios, EP degrees, D-side prefix sharing, and live-migration failover switches, generating a reference constrained Pareto frontier and VoI probe plan; launches an **isolated zero-hint external Coding Agent** (seeing only repo source and docs, never `experiments/cluster/`) to test autonomous `v0.5b` block discovery, low selection regret, and honest evidence-tier labeling.

---

## 5. Engineering Discretion Left to Builders

Builders may decide the following implementation details while satisfying all contracts and invariants above:
- Internal private helper splits under `infrarig/components/cluster/` and `infrarig/components/workloads/` (`cluster/control.py` hosts `qos_controller` / `qos_escalation_controller` / `fault_profile` / `rate_control` with `comm/cluster_control.py` kept as a re-export shim; `cluster/live_migration.py` hosts `live_kv_migrator`; `cluster/pd_disagg.py` hosts `pd_router` and both `pd_*_endpoint` blocks; `workloads/drivers.py` or `workloads/sources.py` hosts `migration_driver`).
- Exact `Port.unit` field label strings for `_ROUTED_PD_REQ` and `_ROUTED_PD_DONE` (must pair strictly between `pd_router@1` and `pd_*_endpoint@1` and pass `validation.py`).
- Field layout inside `experiments/cluster/` public anchor JSONs (must record upstream repository URL, public configuration parameters, and `evidence_tier`).
