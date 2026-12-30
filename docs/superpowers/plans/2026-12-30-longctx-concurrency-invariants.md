# Ultra-Long Context & Concurrency Invariants Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement all five backward-compatible architectural invariants (P0 #1, #2, #4 + P1 #3, #5) in `infrarig/` with zero hardcoded engine/hardware/model constants, then validate structural-only vs. runtime-calibrated error reduction against the captured 5-config RTX 5090 D live dataset in `experiments/qwen/`.

**Architecture:** Four orthogonal Wave-1 module extensions (`arch.py`, `batching.py`, `radix_cache.py`, `analysis/whatif.py` + `library/whatif.py`) followed by a Wave-2 catalog/wrapper wiring + strictly decoupled runtime calibration & live-data ablation script in `experiments/qwen/`. Every new knob defaults to preserving bit-exact legacy behavior and `HeapScheduler == SimPyScheduler` parity.

**Tech Stack:** Python 3.11+ pure stdlib (`dataclasses`, `fractions.Fraction`, `collections`), `pytest`, `simpy` (optional parity verification), `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-30-longctx-concurrency-invariants-design.md`

## Global Constraints

- Zero modifications to `infrarig/core/` or `infrarig/assembly/`.
- Zero hardcoded GPU/model/engine magic constants inside `infrarig/` (no `"sglang"`, `"5090"`, `"qwen4"`, `slots_per_req=5`, `4.2 GiB`, `120 ns/tok`, etc.).
- All DES time/capacity arithmetic uses exact `int` or `fractions.Fraction`; every DES test verifies `HeapScheduler == SimPyScheduler` bit-exact parity.
- 100% backward compatibility: existing tests (including `tests/library/test_draft_memory.py::test_estimate_memory_budget_backward_compatibility` asserting `budget.warnings == ()`) and existing Schema v1 JSONs must pass without regression.
- Every new/modified class, function, or parameter carries an English docstring with `Mathematical Model`, `Reference(s)`, `Applicability`, and `Simplifications & Omissions` matching `param_specs` verbatim.
- `request@1` remains a 6-tuple; `tiered_cache@1` remains untouched.

## Review Focus

1. **Multi-node blocking write-through with partial L2 hit + already-in-flight node (`radix_prefix_cache@1`):** When `write_through_async=False` on a 3-node chain `a/b/c` where `a` is already in L2, `b` is currently `wt_in_flight` from an earlier op, and `c` starts a fresh `wt_l2` (including an L2 eviction retry), the single `cache_slice@1` reply must wait until BOTH `b` and `c` complete without hanging or double-emitting. *(Pinned in Task 3)*
2. **Stall guard under `allow_mixed_batch=True` vs `False` (`batching.py`):** Reaching `max_consecutive_prefill_steps` when a running sequence is in decode must emit a pure decode step under `allow_mixed_batch=False` and a decode-prioritized mixed step under `allow_mixed_batch=True`, and must NOT deadlock when zero running sequences are in decode. *(Pinned in Task 2)*
3. **Multi-instance / PD-disaggregated `audit_model_invariants()` pairing (`whatif.py`):** Two independent `state_pool_gate@1` -> `batcher@1` chains with different `slots_per_req` and `max_num_seqs` must only pair along directed `links` reachability (`gate.admitted -> ... -> batcher.arrive`), emitting zero false positives across unrelated instances. *(Pinned in Task 4)*
4. **Host-paging physical oversubscription edge case (`evaluate_memory_spill_regime`):** `allow_host_paging=True` with `peak_reserved_bytes > hard_cap_bytes` and `steady_retention_bps=0` must classify as `"TRANSIENT_SPILL"` AND attach an explicit physical-oversubscription warning, whereas `allow_host_paging=False` must classify as `"OOM"`, and `soft_cap_bytes > hard_cap_bytes` must raise `ValueError`. *(Pinned in Task 1)*
5. **`spec_accept_by_prefix` segment boundary matching (`batching.py`):** Key `"repo"` must match `"repo"` and `"repo/a"`, must NOT match `"repo2/a"`, and must gracefully fall back to `""` / global `spec_accept_weights` when an upstream `state_pool_gate@1(allow_prefix_cache=False)` strips `prefix_key` to `""`. *(Pinned in Task 2)*

---

## Wave 1 — Parallel Orthogonal Tasks (4 Helium Workers, Zero File Overlap)

### Task 1 (`lci-w1-arch-mem`): Memory & Concurrency Invariants in `arch.py` (Invariants 1 & 2)

**Files:**
- Modify: `infrarig/library/arch.py`, `infrarig/library/__init__.py`
- Create Test: `tests/library/test_longctx_memory_invariants.py`

**Interfaces:**
- Produces in `infrarig.library.arch` and re-exports in `infrarig.library`:
  - `RecurrentStateMemorySpec(total_slots, slots_per_request=1, max_running_requests=None, spec_draft_tokens=0, spec_state_slots=None, intermediate_state_factor=1, store_intermediate_states=True, extra_pool_multiplier=1)`
  - `estimate_recurrent_state_bytes(spec: RecurrentStateMemorySpec, summary: Mapping[str, Any]) -> dict[str, Any]`
  - `RuntimeMemorySpec(fixed_runtime_bytes=0, allocator_overhead_bps=0, staging_and_workspace_bytes=0, extra_embedding_or_head_bytes=0)`
  - `estimate_runtime_memory_bytes(spec: RuntimeMemorySpec, core_bytes: int) -> dict[str, Any]`
  - `MemorySpillRegime(peak_reserved_bytes, working_set_bytes, soft_cap_bytes, hard_cap_bytes, allow_host_paging, cold_spill_fraction, steady_spill_fraction, steady_retention_bps, risk_tier, warnings=())` with `.to_dict()`
  - `evaluate_memory_spill_regime(peak_reserved_bytes, working_set_bytes, soft_cap_bytes, hard_cap_bytes, *, allow_host_paging=False, steady_retention_bps=0, tight_margin_bps=500) -> MemorySpillRegime`
  - Extended `MemoryBudget` fields (defaults preserve backward compat) and `estimate_memory_budget(..., recurrent_state_spec=None, runtime_memory=None)`:
    - `intermediate_recurrent_bytes: int = 0`
    - `effective_max_running_requests: int | None = None`
    - `capped_by_recurrent_state: bool = False`
    - `runtime_overhead_bytes: int = 0`
    - `runtime_memory_breakdown: Mapping[str, Any] | None = None`
    - `includes_runtime_overhead: bool = False`
    - `advisories: tuple[str, ...] = ()`

- [ ] **Step 1: Write failing tests in `tests/library/test_longctx_memory_invariants.py`**
  - Test `RecurrentStateMemorySpec`: silent cap detection (`total_slots=11, slots_per_request=5, max_running_requests=4 -> eff=2, capped=True`, warning in `MemoryBudget.warnings`); uncapped case (`total_slots=21 -> eff=4, capped=False`); exact `intermediate_recurrent_bytes` with default `eff+1` and explicit `spec_state_slots` override; `store_intermediate_states=False -> 0`; mutual-exclusion `ValueError` when combined with `recurrent_state_slots > 0` or `recurrent_state_multiplier != 1`.
  - Test `RuntimeMemorySpec`: exact integer/ceiling `allocator_overhead_bps` applied over `B_core`; `includes_runtime_overhead=True` and `advisories == ()` when supplied; when omitted alongside zero graph/runtime/scratch, `includes_runtime_overhead=False`, `advisories` contains lower-bound note, AND `warnings == ()` (preserving backward compat).
  - Test `evaluate_memory_spill_regime`: all 5 risk tiers (`SAFE`, `TIGHT_JITTER`, `TRANSIENT_SPILL`, `SUSTAINED_SPILL`, `OOM`), Review Focus #4 (`allow_host_paging=True` + `peak > hard_cap` + `steady_retention_bps=0 -> TRANSIENT_SPILL` + explicit warning; `allow_host_paging=False -> OOM`; `soft_cap > hard_cap -> ValueError`), exact `Fraction` equality and `.to_dict()`.
- [ ] **Step 2: Run failing tests**
  - Run: `pytest -q tests/library/test_longctx_memory_invariants.py` (expect ImportError/FAIL).
- [ ] **Step 3: Implement dataclasses, helpers, `MemoryBudget` extensions, and `infrarig/library/__init__.py` exports with full math docstrings**.
- [ ] **Step 4: Run targeted + regression tests**
  - Run: `pytest -q tests/library/test_longctx_memory_invariants.py tests/library/test_draft_memory.py tests/library/test_v04_host_pin_and_arch.py tests/library/test_v041_longctx_arch_and_ops.py` (expect 100% PASS).

---

### Task 2 (`lci-w2-batcher`): Chunked Prefill & Heterogeneous Speculative Acceptance in `batching.py` (Invariants 3 & 4)

**Files:**
- Modify: `infrarig/components/device/batching.py`
- Create Test: `tests/device/test_batching_longctx_invariants.py`

**Interfaces:**
- Produces optional parameters on `_build_batcher` (applies to `continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_batcher@1`, `spec_serving_batcher@1`):
  - `max_consecutive_prefill_steps: int = 0` (`>= 0`)
  - `max_prefill_tokens: int = 0` (`0` or `>= max_num_batched_tokens`)
  - `chunk_align_pages: bool = False`
  - `spec_accept_by_req: dict[str, list[int]] = {}` (valid only when `spec_draft_tokens >= 1`)
  - `spec_accept_by_prefix: dict[str, list[int]] = {}` (valid only when `spec_draft_tokens >= 1`)
- Produces top-level report key `spec_by_request: dict[str, dict[str, int]]` (`{"steps": ..., "accepted_tokens": ...}`) in `batcher_report` (preserving existing per-request dict keys untouched).

- [ ] **Step 1: Write failing tests in `tests/device/test_batching_longctx_invariants.py`**
  - Test `max_consecutive_prefill_steps`: under `policy="prefill_first"` + `allow_mixed_batch=False`, forces a pure decode step after `M` consecutive pure-prefill steps and resets counter; Review Focus #2 (under `allow_mixed_batch=True`, forces decode-first mixed step; when zero decode requests exist, continues prefill without deadlock); verify `HeapScheduler == SimPyScheduler`.
  - Test `max_prefill_tokens`: rejects `0 < max_prefill_tokens < max_num_batched_tokens`; with `chunked_prefill=True, max_num_batched_tokens=64, max_prefill_tokens=128`, a single 256-token prompt chunks at 64, while a 256-token running prompt + 32-token waiting prompt co-pack (`64 + 32 = 96 <= 128`) in one step; under `chunked_prefill=False`, allows unchunked prefill up to `max_prefill_tokens`; under `allow_mixed_batch=True`, decode + prefill stay within `max_prefill_tokens` and decode `<= max_num_batched_tokens`.
  - Test `chunk_align_pages=True`: partial chunk cut rounds down to multiple of `page_size` when `take >= page_size`, leaves final tail `take == rem` untouched, never shrinks below 1 when `take < page_size`.
  - Test `spec_accept_by_req` & `spec_accept_by_prefix`: precedence (`req_id` > longest `'/'`-boundary prefix > global `spec_accept_weights`); Review Focus #5 (`"repo"` matches `"repo"` and `"repo/a"`, NOT `"repo2/a"`; `state_pool_gate@1(allow_prefix_cache=False)` strips `prefix_key` to `""`, resolving `""` key or global fallback); rejects invalid weight lengths or non-empty maps when `spec_draft_tokens == 0`; checks `spec_by_request` report totals; verifies `HeapScheduler == SimPyScheduler`.
- [ ] **Step 2: Run failing tests**
  - Run: `pytest -q tests/device/test_batching_longctx_invariants.py` (expect FAIL).
- [ ] **Step 3: Implement `_resolve_spec_weights`, `_plan_entries` extensions, `_State.consecutive_prefill_steps`, and `batcher_report["spec_by_request"]` in `infrarig/components/device/batching.py` with full math docstring**.
- [ ] **Step 4: Run targeted + regression tests**
  - Run: `pytest -q tests/device/test_batching_longctx_invariants.py tests/library/test_cached_and_spec_serving.py tests/device/test_v042_batch_attn_and_moe.py` (expect 100% PASS).

---

### Task 3 (`lci-w3-radix`): Write-Through Blocking Semantics, Setup Overhead & Shared Bus Contention in `radix_cache.py` (Invariant 5)

**Files:**
- Modify: `infrarig/components/device/radix_cache.py`
- Modify (only if `_radix_ws` helper explicitly sets `write_through_async=False` where async was assumed): `tests/device/test_v041_radix_and_async_cache.py` (inspect first; keep all assertions intact)
- Create Test: `tests/device/test_radix_wt_sync_and_bus.py`

**Interfaces:**
- Modifies `radix_prefix_cache@1` in `infrarig/components/device/radix_cache.py`:
  - `write_through_async: bool` default changes to `True` (matching historical runtime behavior); explicit `write_through_async=False` blocks the triggering `put`/`get` `cache_slice@1` reply until all chain nodes requiring L2 backing (including already-`wt_in_flight` nodes and L2-eviction retries) complete.
  - Adds optional `write_through_overhead_ns: int = 0` (`>= 0`): emits per-node `"wt_setup"` `Fixed(write_through_overhead_ns)` span before `"wt"` `Flow(xfer_bytes, ((evict_link, 1),))`.

- [ ] **Step 1: Write failing tests in `tests/device/test_radix_wt_sync_and_bus.py`**
  - Test `write_through_async=False` single-node and multi-node blocking `put` (`write_through_min_hits=0`) and threshold-crossing `get` (`write_through_min_hits=1`): reply timestamp equals exact completion of all write-through transfers; contrast against `write_through_async=True` where reply is immediate.
  - Test Review Focus #1: 3-node chain `a#2/b#2/c#2` where `a` is already L2-backed, `b` is currently `wt_in_flight` from an earlier op, and `c` starts a new `wt_l2` (including L2 eviction retry) -> triggering `cache_slice@1` waits for BOTH `b` and `c` and emits exactly once.
  - Test `write_through_overhead_ns > 0`: verifies `"wt_setup"` span count and exact per-node setup + Flow timing.
  - Test shared physical `pcie_bus` contention: bind `radix_prefix_cache.evict_link` and a foreground `batch_transfer_op@1` to the same `flow` resource (`pcie_bus`), verify concurrent D2H write-through slows foreground transfer via exact Kernel max-min fair-share `Flow`.
  - Verify `HeapScheduler == SimPyScheduler` on every test.
- [ ] **Step 2: Run failing tests**
  - Run: `pytest -q tests/device/test_radix_wt_sync_and_bus.py` (expect FAIL).
- [ ] **Step 3: Implement blocking pending-reply tracking, `wt_setup -> wt` two-phase transfer, and `write_through_async=True` default in `infrarig/components/device/radix_cache.py`**.
- [ ] **Step 4: Run targeted + regression tests**
  - Run: `pytest -q tests/device/test_radix_wt_sync_and_bus.py tests/device/test_v041_radix_and_async_cache.py tests/library/test_tiered_cache.py` (expect 100% PASS).

---

### Task 4 (`lci-w4-whatif`): Static Model Invariant Audits in `whatif.py` (Invariants 1 & 5)

**Files:**
- Modify: `infrarig/analysis/whatif.py`, `infrarig/library/whatif.py`
- Create Test: `tests/analysis/test_whatif_invariants.py`

**Interfaces:**
- Produces in `infrarig.analysis.whatif`:
  - `audit_model_invariants(model_doc: Mapping[str, Any]) -> list[dict[str, str]]`
  - Wired into `audit_extrapolation_drift()` (appended/deduplicated into `consistency_warnings`) and `WhatIfLedger.record_baseline(..., consistency_warnings=())` / `WhatIfSandbox.run_baseline()`.

- [ ] **Step 1: Write failing tests in `tests/analysis/test_whatif_invariants.py`**
  - Test `state_pool_caps_concurrency` (severity `"high"`): gate with `slots_per_req=5` on pool `capacity=11` linked to batcher with `max_num_seqs=4` emits warning with `eff_cap=2`; raising pool capacity to `21` clears warning.
  - Test Review Focus #3 (link reachability, no Cartesian false positives): two independent `gate -> batcher` chains (`g1(cap=11, slots=5) -> b1(max_seqs=2)` and `g2(cap=21, slots=5) -> b2(max_seqs=4)`) emit ZERO `state_pool_caps_concurrency` warnings.
  - Test `spec_hybrid_state_slots_unverified` (severity `"medium"`): gate (`slots_per_req=1, allow_prefix_cache=True`) linked to speculative batcher (`spec_draft_tokens=7`) emits advisory; setting `slots_per_req=2` or `allow_prefix_cache=False` clears it.
  - Test `disjoint_pcie_links` (severity `"low"`): emitted when `radix_prefix_cache@1(write_policy="write_through")` has `evict_link` disjoint from active non-zero `batch_transfer_op@1`; NOT emitted when they share a link, NOT emitted when no `batch_transfer_op@1` exists, and NOT emitted when all `batch_transfer_op@1` ops have zero bytes (`fixed_bytes == 0 and bytes_per_token == 0 and bytes_per_seq == 0`).
  - Test `WhatIfSandbox.run_baseline()` surfaces `audit_model_invariants` findings directly in the baseline ledger entry's `consistency_warnings`, and `audit_extrapolation_drift()` preserves them on trials even when the gate wasn't mutated.
- [ ] **Step 2: Run failing tests**
  - Run: `pytest -q tests/analysis/test_whatif_invariants.py` (expect FAIL).
- [ ] **Step 3: Implement `audit_model_invariants()`, wire into `audit_extrapolation_drift()`, `WhatIfLedger.record_baseline()`, and `WhatIfSandbox.run_baseline()`**.
- [ ] **Step 4: Run targeted + regression tests**
  - Run: `pytest -q tests/analysis/test_whatif_invariants.py tests/analysis/test_v05c_whatif_layer1.py tests/library/test_v05c_whatif_sandbox.py` (expect 100% PASS).

---

## Wave 2 — Integration, Catalog Specs & Runtime-Decoupled Live Validation

### Task 5 (`lci-w5-wire-validate`): Catalog/Wrapper Wiring + Stage 0/1/2 Live Ablation Validation

**Files:**
- Modify: `infrarig/library/inference.py` (update `batcher_specs` & `radix_prefix_cache@1` `param_specs`/`needs` to match Task 2 & Task 3 docstrings verbatim)
- Modify: `infrarig/library/blocks/device.py` (forward new optional params in `_resolve_batcher_params`, batcher wrappers, and `radix_prefix_cache`, emitting only non-default values to keep default JSON unchanged)
- Modify: `infrarig/library/__init__.py` (re-export `audit_model_invariants` if appropriate)
- Create: `experiments/qwen/longctx_invariants_ablation.py` (pure-CPU Stage 0 vs Stage 1 arch-only vs Stage 2 runtime-calibrated validation against `experiments/qwen/data/longctx_advisor_live_results.json`, zero changes to `infrarig/` defaults)
- Create: `experiments/qwen/LONGCTX_INVARIANTS_ABLATION.md` & `experiments/qwen/data/longctx_invariants_ablation.json`

**Interfaces:**
- Consumes all APIs produced in Tasks 1–4.
- Produces updated catalog cards/wrappers and verified Stage 0/1/2 ablation report + JSON.

- [ ] **Step 1: Wire `infrarig/library/inference.py` and `infrarig/library/blocks/device.py`**
  - Add new optional keys to `batcher_specs`, `radix_prefix_cache@1` `param_specs` (`write_through_async` default `'True'`, `write_through_overhead_ns`), and block builders in `blocks/device.py` (only emit non-default optional keys).
  - Run `pytest -q tests/test_boundaries.py tests/library/ tests/device/ tests/analysis/` (expect 100% PASS).
- [ ] **Step 2: Implement and run `experiments/qwen/longctx_invariants_ablation.py`**
  - Stage 0: Reproduces original frozen baseline against `experiments/qwen/data/longctx_advisor_live_results.json`.
  - Stage 1 (Architecture-Only, zero operator recalibration): Uses `RecurrentStateMemorySpec`, `RuntimeMemorySpec` + `GraphCaptureMemorySpec`, `MemorySpillRegime`, `audit_model_invariants`, `max_prefill_tokens=16384`, `chunk_align_pages=True`, shared `pcie_bus` contention with `write_through_overhead_ns`, and fixed `t_wave_start` reporting口径.
  - Stage 2 (Runtime Calibration in `experiments/qwen/` ONLY): Adds runtime pre-tokenized HTTP `ingress` (`fixed=0.5 ms, 120 ns/tok`), runtime `routing_skew_bps` & operator `calib_points` (fit cleanly from isolated AR/DFlash single-stream anchors, clearly documented as runtime calibration), and both global-envelope (`H_mid`/`H_high`) and heterogeneous `spec_accept_by_prefix` evaluations. Verifies `HeapScheduler == SimPyScheduler` parity.
  - Writes `experiments/qwen/data/longctx_invariants_ablation.json` and `experiments/qwen/LONGCTX_INVARIANTS_ABLATION.md`.
- [ ] **Step 3: Full repository verification**
  - Run `ruff format --check infrarig tests experiments/qwen/longctx_invariants_ablation.py`, `ruff check infrarig tests experiments/qwen/longctx_invariants_ablation.py`, and `pytest -q`.
