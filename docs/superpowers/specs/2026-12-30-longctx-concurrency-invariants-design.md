# Design Spec: Ultra-Long Context & Concurrency Simulation Invariants (Scheme A)

**Date:** 2026-12-30  
**Status:** Ready for User Approval (Builder Check Completed)  
**Scope:** Backward-compatible structural extensions to `infrarig/` (P0 + P1: 5 architectural invariants) + strictly decoupled runtime calibration & live-data verification in `experiments/qwen/`.

---

## 1. Intent & Motivation

The first live ultra-long context + complex concurrency advisor run on RTX 5090 D (`614,400` prompt tokens/round across 6 staggered cold/warm requests, 5 isolated SGLang configurations, 25 rounds) exposed two distinct classes of prediction residuals:

1. **Runtime Calibration / Configuration Mismatches (Not Architectural Defects):**
   - `request_ingress@1` inherited an uncalibrated `12,000 ns/tok` raw-text tokenization slope for pre-tokenized `input_ids` HTTP requests (100× over real `~120 ns/tok`), causing a `+2,079.5 ms` phantom gap and out-of-order request overtaking in the 4-worker ingress pool.
   - All 14 `forward/*` and `draft/*` operators in `hb.BASE` used uncalibrated analytical `mfu_bps/mbu_bps` defaults (`calib_points=None`, `routing_skew_bps=0`), leaving `-4%` to `-10%` single-stream bias and `+14.5%` `bs=4` MoE occupancy overestimation.
2. **Five True Structural Invariants Missing from `infrarig/`:**
   - **Invariant 1 (Hybrid State-Pool Concurrency Cap & Speculative Intermediate State):** SGLang caps `max_running_requests` silently to `state_pool_slots // slots_per_req` (e.g., `11 // 5 = 2` under DFlash2), and allocates speculative intermediate SSM state proportional to `(eff_max_seqs + 1) * spec_draft_tokens`. InfraRig lacked coupling between recurrent state slots, effective concurrency, speculative intermediate memory, and `WhatIfSandbox` static audits.
   - **Invariant 2 (Structured Runtime Memory Overhead & Two-Regime Host-Paging / Spill Model):** `estimate_memory_budget()` omitted a first-class structured runtime/allocator-fragmentation spec (and emitted no warning when runtime/graph reserves were omitted), and host-paging/WDDM spill was represented only as a single static scalar that conflated cold transient paging cliffs with warmed steady-state jitter/latency.
   - **Invariant 3 (Chunked Prefill Cross-Request Admission & Decode Stall Guard):** `batching.py` enforced a rigid single-budget `prefill_first` loop that starved already-decoding sequences behind multi-chunk prefills and could not separate per-step chunk size from prefill admission budget or enforce page-aligned chunk cuts required by hybrid SSM checkpoints.
   - **Invariant 4 (Heterogeneous Speculative Acceptance Distributions):** `spec_serving_batcher@1` supported only a single global `spec_accept_weights` table, unable to represent per-request or prefix-regime heterogeneity (where real concurrent coding requests spanned `2.67` to `5.57` accepted tokens/step in the same wave).
   - **Invariant 5 (Write-Through D2H Synchronization & Bus Contention):** `radix_prefix_cache@1` ignored `write_through_async` (`_ = write_through_async`), lacked `write_through_overhead_ns`, and had no audit warning when models split a single physical PCIe bus into isolated non-contending `pcie_h2d` / `pcie_d2h` flows.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Add all **5 structural invariants** as clean, general, physics/algorithm-grounded optional primitives in `infrarig/` (`arch.py`, `batching.py`, `radix_cache.py`, `inference.py`, `analysis/whatif.py`, `library/whatif.py`).
- Maintain **100% backward compatibility**: every new parameter/spec is optional with defaults that preserve bit-for-bit parity across all existing tests, models, and `Heap == SimPy` invariants.
- Keep **strict separation of architecture vs. runtime calibration**: `infrarig/` encodes only domain-general structural equations and accepts runtime-calibrated inputs; all hardware/workload-specific numbers (`ingress` slope, `calib_points`, `routing_skew_bps`, allocator fragmentation ratios, spill regimes, per-request acceptance weights) live exclusively in runtime callers / `experiments/`.
- Re-validate against the frozen 5-config RTX 5090 D live dataset (`experiments/qwen/data/longctx_advisor_live_results.json`), cleanly reporting **structural-only gain** vs. **runtime-calibrated gain**.

### Non-Goals
- No modifications to `infrarig/core/` or `infrarig/assembly/` (zero kernel/contract intrusion).
- No breaking changes to Schema v1 port tuples (e.g., `request@1` remains 6-tuple).
- No new live GPU re-runs required for validating these framework invariants unless explicitly requested later.
- No updates to `README.md`, `README_en.md`, or `examples/local_env_advisor.py` in this phase (deferred until the framework fixes and clean validation are verified).

### Anti-Goals (Failure Modes to Prevent)
- **Hardcoding engine/GPU/model magic constants inside `infrarig/`** (e.g., hardcoding `slots_per_req=5`, `4.2 GiB` overhead, `120 ns/tok`, or `"sglang"`/`"5090d"`/`"qwen4"` heuristics).
- **Overfitting to the 5 RTX 5090 D live runs** by baking measured constants into default parameter values.
- **Breaking `HeapScheduler == SimPyScheduler` bit-exact parity** or introducing floating-point drift in DES time accounting (all DES timing/capacity arithmetic must remain `int` / `fractions.Fraction`).

---

## 3. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **Scheme A (Selected)** | Implement all 5 structural invariants (P0: #1, #2, #4 + P1: #3, #5) as backward-compatible optional primitives across `arch.py`, `batching.py`, `radix_cache.py`, `inference.py`, and `whatif.py`, then verify structural vs. runtime-calibrated error decomposition in `experiments/qwen/`. | Touches 4 library/component modules and requires careful TDD + SimPy parity verification, but clears all 5 exposed structural blind spots cleanly in one coherent design. | **Selected by user** |
| **Scheme B** | Implement only P0 (#1, #2, #4) and defer P1 (#3 chunked-prefill interleaving, #5 write-through sync/contention). | Smaller initial surface area, but leaves the `+318 ms` `cap=4` decode stall and `~115 ms`/round HiCache D2H modeling gap unresolved. | Rejected |

---

## 4. Detailed Technical Design

### 4.1 Invariant 1 — Hybrid Recurrent State-Pool Concurrency Cap & Speculative Intermediate State

#### Upstream Invariant
From SGLang `kv_cache_configurator.py` (`_calculate_mamba_ratio`, `mamba_cap = max_mamba_cache_size // ratio`) and `memory_pool.py` (`intermediate_ssm_state_cache` shaped `(num_mamba_layers, spec_state_size + 1, spec_draft_tokens, ...)`):
- Effective concurrency is bounded by:
  $$N_{\text{eff}} = \min\!\left(N_{\text{req}}, \left\lfloor \frac{S_{\text{pool}}}{s_{\text{req}}} \right\rfloor\right)$$
  where $N_{\text{req}}$ is configured `max_running_requests`, $S_{\text{pool}}$ is total recurrent state slots, and $s_{\text{req}} \ge 1$ is slots required per concurrent request (passed by caller/runtime, e.g., `1` for plain AR, `1 + tracking_slots` for checkpointed/speculative hybrid SSM).
- When speculative decoding stores intermediate recurrent states for rollback across $k = \text{spec\_draft\_tokens} \ge 1$ draft tokens for $N_{\text{spec}} = N_{\text{eff}} + 1$ active buffers (or caller-specified `spec_state_slots`):
  $$B_{\text{inter}} = \left\lceil N_{\text{spec}} \cdot k \cdot b_{\text{rec}} \cdot f_{\text{inter}} \right\rceil$$
  where $b_{\text{rec}} = \text{summary}[\text{"linear\_state\_bytes\_per\_seq"}]$ and $f_{\text{inter}} \ge 0$ is an exact rational scale factor (default `1`; `0` when using replay-based commit instead of materialized intermediate buffers).

#### API Design (`infrarig/library/arch.py`)
Add a frozen dataclass `RecurrentStateMemorySpec`:
```python
@dataclass(frozen=True)
class RecurrentStateMemorySpec:
    total_slots: int
    slots_per_request: int = 1
    max_running_requests: int | None = None
    spec_draft_tokens: int = 0
    spec_state_slots: int | None = None
    intermediate_state_factor: int | str | Fraction = 1
    store_intermediate_states: bool = True
    extra_pool_multiplier: int | str | Fraction = 1
```
- **Validation**: `total_slots >= 0`, `slots_per_request >= 1`, `max_running_requests >= 1` (if provided), `spec_draft_tokens >= 0`, `spec_state_slots >= 0` (if provided), `intermediate_state_factor >= 0`, `extra_pool_multiplier >= 1`.
- **Derivation**:
  - `slot_limited_concurrency = total_slots // slots_per_request`
  - `effective_max_running_requests = min(max_running_requests, slot_limited_concurrency)` if `max_running_requests is not None` else `slot_limited_concurrency`
  - `capped_by_recurrent_state = (max_running_requests is not None) and (slot_limited_concurrency < max_running_requests)`
  - `base_pool_bytes = ceil(total_slots * linear_state_bytes_per_seq * extra_pool_multiplier)`
  - `resolved_spec_slots = spec_state_slots if spec_state_slots is not None else (effective_max_running_requests + 1 if effective_max_running_requests > 0 else 0)`
  - If `spec_draft_tokens > 0 and store_intermediate_states and resolved_spec_slots > 0`:
    `intermediate_pool_bytes = ceil(resolved_spec_slots * spec_draft_tokens * linear_state_bytes_per_seq * intermediate_state_factor)`
    else `0`.
  - `total_recurrent_bytes = base_pool_bytes + intermediate_pool_bytes`.
- **Integration with `estimate_memory_budget()`**:
  - Add optional keyword parameter `recurrent_state_spec: RecurrentStateMemorySpec | None = None` (mutually exclusive with non-default `recurrent_state_slots > 0` or `recurrent_state_multiplier != 1` / `recurrent_state_factor != 1`; raises `ValueError` on conflict).
  - Add fields to `MemoryBudget` (with backward-compatible defaults):
    - `intermediate_recurrent_bytes: int = 0`
    - `effective_max_running_requests: int | None = None`
    - `capped_by_recurrent_state: bool = False`
  - Emit a structured warning in `MemoryBudget.warnings` whenever `capped_by_recurrent_state` is `True`:
    `"effective concurrency capped to <N_eff> by recurrent state pool (<total_slots> slots / <slots_per_request> per request < requested max_running_requests=<N_req>)"`.

#### Static Audit in `WhatIfSandbox` / `audit_extrapolation_drift()` (`infrarig/analysis/whatif.py`)
Add a standalone helper `audit_model_invariants(model_doc)` and wire it into **both** `WhatIfSandbox.run_baseline()` (populating `consistency_warnings` on the baseline record rather than hardcoding `[]`) and `audit_extrapolation_drift()` (unconditionally auditing `trial_model` so unchanged baseline traps remain visible):
- **Link-Reachable Pairing (No Cartesian False Positives):** Traverse directed component links in `model_doc["links"]` starting from each `state_pool_gate@1` component's `admitted` port (`gate.admitted -> ... -> batcher.arrive`) to pair each gate strictly with the downstream `*batcher@1` component(s) it actually feeds (safe for multi-instance and PD-disaggregated topologies).
- For each reachable `(gate, batcher)` pair:
  - Look up `pool_cap = model_doc["resources"][pool_name]["capacity"]` and compute `eff_cap = pool_cap // slots_per_req`.
  - If `eff_cap < max_num_seqs`, emit `{"code": "state_pool_caps_concurrency", "severity": "high", "message": ...}`.
  - If `batcher.params.get("spec_draft_tokens", 0) > 0` and `gate.params["slots_per_req"] == 1` and `gate.params["allow_prefix_cache"] is True`, emit `{"code": "spec_hybrid_state_slots_unverified", "severity": "medium", "message": ...}` reminding the caller to verify whether speculative rollback/prefix checkpoints require `slots_per_req > 1` (zero hardcoded numbers).

---

### 4.2 Invariant 2 — Structured Runtime Memory Overhead & Two-Regime Host-Paging / Spill Model

#### A. `RuntimeMemorySpec` (`infrarig/library/arch.py`)
Add a frozen dataclass for explicit, caller/runtime-supplied non-weight/non-KV device reserves (zero hardcoded vendor constants):
```python
@dataclass(frozen=True)
class RuntimeMemorySpec:
    fixed_runtime_bytes: int = 0
    allocator_overhead_bps: int = 0
    staging_and_workspace_bytes: int = 0
    extra_embedding_or_head_bytes: int = 0
```
- **Mathematical Model**:
  Let $B_{\text{core}} = B_{\text{weight}} + B_{\text{extra\_weight}} + B_{\text{kv}} + B_{\text{idx\_kv}} + B_{\text{rec}} + B_{\text{draft}}$.
  - `allocator_overhead_bytes = ceil(B_core * allocator_overhead_bps / 10_000)`
  - `runtime_overhead_bytes = fixed_runtime_bytes + allocator_overhead_bytes + staging_and_workspace_bytes + extra_embedding_or_head_bytes`
- **Integration with `estimate_memory_budget()`**:
  - Add optional keyword `runtime_memory: RuntimeMemorySpec | None = None`.
  - Add `runtime_overhead_bytes: int = 0`, `runtime_memory_breakdown: Mapping[str, Any] | None = None`, `includes_runtime_overhead: bool = False`, and `advisories: tuple[str, ...] = ()` to `MemoryBudget` (`runtime_overhead_bytes` is folded into `total_required_bytes` and serialized in `to_dict()`).
  - **Backward-Compatible Omission Guard**: `includes_runtime_overhead` is `True` iff any of `runtime_memory is not None`, `graph_capture is not None`, `graph_and_runtime_bytes > 0`, or `activation_scratch_bytes > 0`. When `includes_runtime_overhead` is `False`, record the lower-bound note in `MemoryBudget.advisories` (NOT in `MemoryBudget.warnings`) so existing backward-compatibility assertions (`assert budget.warnings == ()`) remain 100% untouched.

#### B. `MemorySpillRegime` (`infrarig/library/arch.py`)
Add a general, hardware-agnostic two-regime memory-pressure / host-paging evaluator (zero hardcoded GPU sizes or OS names):
```python
@dataclass(frozen=True)
class MemorySpillRegime:
    peak_reserved_bytes: int
    working_set_bytes: int
    soft_cap_bytes: int
    hard_cap_bytes: int
    allow_host_paging: bool
    cold_spill_fraction: Fraction          # [0, 1]
    steady_spill_fraction: Fraction        # [0, cold_spill_fraction]
    steady_retention_bps: int              # caller-supplied steady-state retention (0..10000)
    risk_tier: str                         # "SAFE" | "TIGHT_JITTER" | "TRANSIENT_SPILL" | "SUSTAINED_SPILL" | "OOM"
    warnings: tuple[str, ...] = ()
```
With pure constructor function `evaluate_memory_spill_regime(...)`:
- Inputs: `peak_reserved_bytes >= 0`, `working_set_bytes >= 0`, `soft_cap_bytes >= 0`, `hard_cap_bytes >= soft_cap_bytes` (raises `ValueError` if `soft_cap_bytes > hard_cap_bytes`), `allow_host_paging: bool = False` (conservative default: physical oversubscription is hard `"OOM"` unless the target runtime explicitly permits host paging such as WDDM/UVM), `steady_retention_bps: int = 0` (`0..10000`; `10_000` recovers legacy single-regime static spill), and `tight_margin_bps: int = 500` (`0..10000`, default 5% headroom band below `soft_cap_bytes`).
- Equations (exact `Fraction`):
  - If `working_set_bytes <= 0` or `peak_reserved_bytes <= soft_cap_bytes`: `f_cold = 0`, `f_steady = 0`.
  - Else: `f_cold = min(1, (peak_reserved_bytes - soft_cap_bytes) / working_set_bytes)` and `f_steady = f_cold * Fraction(steady_retention_bps, 10_000)`.
- Risk tier classification (strict priority order):
  1. `not allow_host_paging and peak_reserved_bytes > hard_cap_bytes` -> `"OOM"`
  2. `f_steady > 0` -> `"SUSTAINED_SPILL"`
  3. `f_cold > 0` (including `allow_host_paging=True` with `peak_reserved_bytes > hard_cap_bytes` and `steady_retention_bps == 0`, which also emits an explicit physical-oversubscription warning `"peak_reserved_bytes exceeds physical hard_cap_bytes under host paging; high OOM/thrashing risk"`) -> `"TRANSIENT_SPILL"`
  4. `peak_reserved_bytes > (soft_cap_bytes * (10_000 - tight_margin_bps)) // 10_000` -> `"TIGHT_JITTER"`
  5. Else -> `"SAFE"`.
- **Why this cleanly solves the RTX 5090 D `+36.4%` vs `W0` paradox without overfitting**:
  - A model/What-If advisor can now evaluate **both** `cold` (`f_cold`) and `steady` (`f_steady`) operating points using the exact same `batch_transfer_op@1` spill block, surfacing the cold cliff (`W0`), steady-state median (`R0..R2`), and `TRANSIENT_SPILL` / `TIGHT_JITTER` risk tier independently.

---

### 4.3 Invariant 3 — Chunked Prefill Cross-Request Admission & Decode Stall Guard

#### Upstream Invariant
From SGLang `scheduler.py` / `schedule_policy.py` (`PrefillAdder`) and Sarathi-Serve:
1. **Decode Stall Guard (`max_consecutive_prefill_steps`)**: Optional `int >= 0` (`0` = disabled, exact legacy behavior). Applies across any `policy` and `allow_mixed_batch`:
   - Whenever a dispatched batch is pure prefill (`prefill > 0 and decode == 0`), increment `_State.consecutive_prefill_steps`; any batch containing decode (`decode > 0`) resets it to `0`.
   - When `max_consecutive_prefill_steps >= 1`, `consecutive_prefill_steps >= max_consecutive_prefill_steps`, and at least one running sequence is ready to decode, temporarily override the step ordering to `decode_first` for this step: under `allow_mixed_batch=False` it emits a pure decode step; under `allow_mixed_batch=True` it schedules all ready decodes first and lets prefills fill any remaining budget (preventing decode starvation).
2. **Separated Prefill Admission Budget (`max_prefill_tokens`)**: Optional `int >= 0` (`0` = disabled, exact legacy behavior where both step budget and chunk cap equal `max_num_batched_tokens`). When `max_prefill_tokens > 0`:
   - Validation requires `max_prefill_tokens >= max_num_batched_tokens` (else `ValueError`).
   - Total token budget for any step that may include prefill is `step_budget = max_prefill_tokens`; decode tokens remain capped at `max_num_batched_tokens` (and share `step_budget` under `allow_mixed_batch=True`, so total step tokens never exceed `max_prefill_tokens`).
   - Under `chunked_prefill=True`, each individual prefill entry takes at most `min(rem, max_num_batched_tokens, remaining_budget)`. Thus a single 64K prompt still chunks at `8192` when alone, while arriving `warm_128k_a` (2K) + `warm_128k_b` (2K) + `cold_16k` can be co-admitted into the remaining `max_prefill_tokens - 8192` room of the same prefill step.
   - Under `chunked_prefill=False`, an unchunked prefill entry is allowed up to `max_prefill_tokens` (`rem <= remaining_budget or not entries`) and stops admitting once `take >= max_prefill_tokens`.
3. **Page-Aligned Chunk Cuts (`chunk_align_pages: bool = False`)**: Matches SGLang `PrefillAdder.exact_chunk_fill=False` for hybrid SSM checkpoints: when `chunk_align_pages=True` and a prefill request is split (`take < rem`) and `take >= page_size`, round `take` down to `(take // page_size) * page_size` (never shrinking below `1` if `take < page_size`).

#### State & Validation (`infrarig/components/device/batching.py` & `infrarig/library/inference.py`)
- Add `consecutive_prefill_steps: int = 0` to `_State`.
- Update `_State.consecutive_prefill_steps` when a batch completes (`step_done`) or is dispatched: increment by 1 if dispatched batch has `prefill > 0 and decode == 0`, else reset to `0`.
- All 3 new optional params (`max_consecutive_prefill_steps=0`, `max_prefill_tokens=0`, `chunk_align_pages=False`) are added to `optional` in `_build_batcher` and documented in `batcher_specs` in `infrarig/library/inference.py` (with full math docstrings matching `param_specs` verbatim).
- Default values (`0`, `0`, `False`) guarantee 100% bit-identical execution for all existing models.

---

### 4.4 Invariant 4 — Heterogeneous Speculative Acceptance Distributions

#### Design (`infrarig/components/device/batching.py` & `infrarig/library/inference.py`)
Add two optional parameters to `_build_batcher` (valid only when `spec_draft_tokens >= 1`, empty dict `{}` by default):
- `spec_accept_by_req: dict[str, list[int]]` — exact `req_id -> weight_table` override.
- `spec_accept_by_prefix: dict[str, list[int]]` — prefix-key regime override (`prefix_key` longest-prefix match over `'/'`-delimited segments or plain string prefix, with exact `'/'` segment boundary semantics consistent with `radix_prefix_cache@1`, plus `""` fallback key if present).
  - Specifically, resolution order for a decoding request `req`:
    1. `spec_accept_by_req[req.req_id]` if `req.req_id` in `spec_accept_by_req`;
    2. Longest matching key `k` in `spec_accept_by_prefix` where `req.prefix_key == k` or `req.prefix_key.startswith(k + "/")` (or if `k == ""`, matches empty `prefix_key == ""` — cold/untagged requests);
    3. Global `spec_accept_weights`.
- **Validation**: Every weight table in both dicts must pass the exact same validator as `spec_accept_weights`: `len(w) == spec_draft_tokens + 1`, all `int >= 0`, `sum(w) > 0`. Both dicts must be empty when `spec_draft_tokens == 0`.
- **Determinism**: `_sample_spec_accept(seed, req_id, step_idx, entry.take, resolved_weights)` uses the exact same seeded RNG formula, preserving `Heap == SimPy` bit-exact determinism.
- **Port Stability & `state_pool_gate@1` Interaction**: `request@1` remains unchanged (6-tuple). If an upstream `state_pool_gate@1` sets `allow_prefix_cache=False`, it intentionally strips `prefix_key` to `""`, so `spec_accept_by_prefix` sees `""` (matching `""` if configured or falling back to global `spec_accept_weights`); callers needing per-request overrides without prefix keys use `spec_accept_by_req`.
- **Reporting**: Keep existing per-request dict keys intact so strict key-set assertions never break; expose per-request speculative acceptance counts in top-level `batcher_report["spec_by_request"][req_id] = {"steps": ..., "accepted_tokens": ...}` when `spec_draft_tokens > 0` (empty `{}` when AR).

---

### 4.5 Invariant 5 — Write-Through Synchronization Semantics & PCIe Bus Contention

#### Design (`infrarig/components/device/radix_cache.py` & `infrarig/analysis/whatif.py`)
1. **Fix `write_through_async` and add `write_through_overhead_ns` in `radix_prefix_cache@1` (Scope: `radix_prefix_cache@1` only; `tiered_cache@1` remains untouched to preserve existing async tests):**
   - Currently line 405 has `_ = write_through_async` (no-op) and `write_through` always runs asynchronously with `0` setup overhead.
   - **Default & Backward Compatibility (Our Call):** Set `radix_prefix_cache@1` default to `write_through_async=True` (matching its actual historical runtime behavior and preserving 100% zero regression for all existing models/tests that omit `write_through_async`; update `inference.py` `param_specs` accordingly), and make explicit `write_through_async=False` genuinely blocking.
   - Add optional parameter `write_through_overhead_ns: int = 0` (`>= 0`, default `0`, matching `restore_overhead_ns` and `evict_overhead_ns`).
   - **Overhead Granularity (Per Node):** When `write_through_overhead_ns > 0`, each node write-through transfer starts with a `"wt_setup"` `Fixed(write_through_overhead_ns)` span before transitioning to the `"wt"` `Flow(xfer_bytes, ((evict_link, 1),))` span (exact same per-node two-phase pattern already used by `"wb_setup" -> "wb"` in `radix_cache.py`).
   - **Blocking vs Async Semantics:**
     - When `write_through_async=True`: triggering `put`/`get` emits its `cache_slice@1` result immediately while every node's `wt_setup -> wt` runs concurrently under `Borrow(READ)` on `evict_link` — contending naturally via Kernel `Flow` when `evict_link` is bound to a shared physical `pcie_bus` resource.
     - When `write_through_async=False`: triggering `put` (when `write_through_min_hits == 0`) or threshold-crossing `get` holds its single `cache_slice@1` reply in a pending-reply table keyed by the set of **all chain nodes requiring L2 backing** (both newly initiated `wt_l2` transfers — including across L2-eviction retries — and any node already in `wt_in_flight` from an earlier op). Once every awaited node finishes its write-through (or is skipped because it is already L2-backed), the held `cache_slice@1` reply is emitted.
2. **Shared Physical PCIe Contention Topology + Static Audit**:
   - No new required resource bindings on `radix_prefix_cache@1` (zero breaking change to `ComponentType`).
   - Models representing a single shared PCIe root complex simply bind `hicache.evict_link`, `hicache.restore_link`, `forward/ple_h2d.link`, and `forward/wddm_spill.link` to the same physical flow resource (e.g., `pcie_bus` with capacity `B/ns`), and Kernel max-min fair-share `Flow` automatically models bandwidth contention between background HiCache D2H and foreground PLE H2D / spill!
   - Add an advisory check in `audit_model_invariants()` (`infrarig/analysis/whatif.py`): when a model has `radix_prefix_cache@1` (`write_policy="write_through"`) **AND** at least one active non-zero `batch_transfer_op@1` (`fixed_bytes > 0 or bytes_per_token > 0 or bytes_per_seq > 0`), and none of those active `batch_transfer_op@1` components share the `evict_link` resource, emit a low-severity advisory `code="disjoint_pcie_links"` reminding the modeler that background write-through D2H will not contend with foreground transfers unless bound to a shared bus resource. (Skipped on cache-only models or when all `batch_transfer_op@1` ops are zero-byte disabled stages.)

---

### 4.6 Runtime Calibration & Live Validation Separation (`experiments/qwen/`)

To validate all 5 invariants **without putting any calibration constants into `infrarig/`**:
- Create a clean validation script/report in `experiments/qwen/` (reusing the already-captured 5-config RTX 5090 D live dataset `data/longctx_advisor_live_results.json`, zero new GPU runs required initially):
  1. **Stage 0 (Original Frozen Baseline):** Reproduces the original reported residuals (`+7%` to `+36%`).
  2. **Stage 1 (Architecture-Only Fixes, Zero Operator Recalibration):**
     - Enables `RecurrentStateMemorySpec` (`slots_per_req=5` for DFlash2, `1` for AR) -> statically catches `eff_cap=2` on `mamba=11` and predicts exact `intermediate_ssm_state_cache` bytes (`0.70 GB` @ `mamba=11`, `1.17 GB` @ `mamba=21`);
     - Enables `RuntimeMemorySpec` + `GraphCaptureMemorySpec` + `MemorySpillRegime` -> accurately predicts idle VRAM headroom and separates cold `W0` cliff (`15.9 s`) from warmed steady-state (`TRANSIENT_SPILL`);
     - Enables `max_prefill_tokens=16384`, `chunk_align_pages=True`, and shared `pcie_bus` contention with `write_through_overhead_ns`.
  3. **Stage 2 (Runtime Calibration Applied in `experiments/qwen/` Only):**
     - Calibrates `ingress` to pre-tokenized HTTP slope (`fixed=0.5 ms, 120 ns/tok`);
     - Supplies runtime operator `calib_points` / `routing_skew_bps` and runtime per-request / prefix-regime `spec_accept_by_prefix` (plus sensitivity bracket without per-request oracle);
     - Reports exact side-by-side residual reduction (Full Makespan, Wave Makespan, Cold/Warm TTFT, Mean & Per-Request TPOT, Kendall τ, and `Heap == SimPy` parity).

---

## 5. Verification Plan & Constraints

1. **Unit & Parity Tests (`tests/`):**
   - `tests/test_arch_memory.py` (or existing arch test file): exact integer/Fraction tests for `RecurrentStateMemorySpec`, `RuntimeMemorySpec`, omission warnings, `MemorySpillRegime` all 5 risk tiers.
   - `tests/test_batching_invariants.py`: `max_consecutive_prefill_steps`, `max_prefill_tokens`, `chunk_align_pages`, `spec_accept_by_req` / `spec_accept_by_prefix` (including longest-prefix `/` boundary matching and validation errors), plus `HeapScheduler == SimPyScheduler` parity.
   - `tests/test_radix_cache.py`: `write_through_async=False` blocking vs `True` non-blocking, `write_through_overhead_ns > 0`, shared `pcie_bus` contention with `batch_transfer_op@1`, plus `Heap == SimPy` parity.
   - `tests/test_whatif.py`: `audit_model_invariants` / `audit_extrapolation_drift` catching `state_pool_caps_concurrency`, `spec_hybrid_state_slots_unverified`, and `disjoint_pcie_links`.
2. **Repository Gates:**
   - Full `pytest -q`, `ruff check`, `ruff format --check`, `tests/test_boundaries.py`.
   - Zero vendor/hardware/model magic constants anywhere in `infrarig/`.
   - English docstrings with complete Mathematical Model, Reference(s), Applicability, and Simplifications & Omissions matching `param_specs` verbatim.

---

## 6. Left to the Builder

- Exact helper factoring and internal dataclass field ordering.
- Checking existing `tests/` assertions on `MemoryBudget.warnings`, `radix_prefix_cache@1` default `write_through_async`, and `batcher_report` keys so zero existing tests regress unnecessarily.
- Exact organization of the `experiments/qwen/` ablation validation script and report formatting.
