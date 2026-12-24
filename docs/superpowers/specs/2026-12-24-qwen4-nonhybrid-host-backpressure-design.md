# Design Spec: Non-Hybrid Batching Contract & Host Command-Queue Backpressure Prototype (Approach 1)

**Date:** 2026-12-24  
**Worktree / Branch:** `gem5_gpgpusim_comparison`  
**Scope Size:** Small focused change (one backward-compatible scheduler parameter + one offline Qwen4 experiment module + tests & doc sync)

---

## 1. Intent & Why

Live P0 serving measurements on RTX 5090 D (`experiments/qwen/data/p0_serving.jsonl`, `p0_serving_batches.json`, `p0_serving_trace.json`) and QSA sync-removal traces (`qsa_toggle_trace.json`) exposed two structural gaps in InfraRig's Qwen4 serving model (`experiments/qwen/data/v3_burst.json`):

1. **Batching contract mismatch:** Current `spec_serving_batcher@1` always allows mixed prefill+decode steps (`12 / 6` prefill steps with `8 / 2` mixed steps, including degenerate `prefill=16, decode=8` tail steps), whereas the live SGLang server ran with mixed batching disabled (`10–11 / 7` pure prefill steps, `0` mixed steps).
2. **Monolithic serial host assumption (`prefill_fixed_host_ns = 15 ms`):** Charging a fixed 15 ms serial block ahead of every prefill step accounts for ~88%–89% of the simulated `4096` vs `8192` wall-time gap (falsely favoring `8192` by ~101 ms) and cannot model **wait-shifting** observed in `PREFILL_CTA_DIAGNOSIS.md` (removing QSA `cudaStreamSynchronize` eliminates sync API time but shifts waiting to downstream `cudaLaunchKernelExC` / `cudaMemcpyAsync`).

Drawing from Vidur (`vllm_replica_scheduler.py` vs `sarathi_replica_scheduler.py`, decomposed CPU overheads) and gem5 (`HSAPacketProcessor` `AQLRingBuffer` + `BLOCKED_BBIT` backpressure), this work validates whether fixing both contracts improves structural alignment, removes the false `8192` preference, and reproduces QSA wait-shifting—without curve-fitting or bloating `infrarig/core/`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **G1 (Library Batcher Contract):** Add optional `allow_mixed_batch: bool = True` across all four batchers in `infrarig/components/device/batching.py` (`continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_serving_batcher@1`), with matching `infrarig/library/blocks/device.py` builder kwargs, `infrarig/library/inference.py` `param_specs`, and docstrings (exact four-part English math docstring).
- **G2 (Batch Shape Alignment):** Under `allow_mixed_batch=False` and `policy="prefill_first"`, reproduce pure-prefill / pure-decode scheduling (`0` mixed steps) and align prefill step counts & shapes with `experiments/qwen/data/p0_serving_batches.json` (`10` vs `7` steps on `4 × 10K` burst; `32` vs `16` on `128K` long).
- **G3 (Host Decomposition & Command-Queue Backpressure Prototype):** Implement a self-contained experiment module `experiments/qwen/host_backpressure.py` modeling Vidur-style decomposed host CPU steps (`schedule`, `prepare`, `launch`, `postprocess`) coupled to a gem5-style finite-depth `CommandRingBuffer` (`CapacityResource(depth=N)`) and toggleable explicit sync barrier (`BLOCKED_BBIT`), demonstrating:
  - Removal of the artificial `-90 ms` `8192` bias from the monolithic `15 ms` assumption;
  - Causal wait-shifting when explicit sync is disabled (sync wait drops to `0`, ring backpressure absorbs host lead when GPU is slower, while true GPU bubble elimination shortens wall time).
- **G4 (Documentation Sync & Cleanup):** Synchronize `docs/zh/MODEL_LIBRARY.md`, `docs/en/MODEL_LIBRARY.md`, `docs/zh/SUFFICIENCY.md`, `docs/en/SUFFICIENCY.md`, `docs/zh/ROADMAP.md`, and `docs/en/ROADMAP.md`, removing stale claims such as *"当前未模拟禁止混合组批"* and clarifying the updated status of the `15 ms` assumption and remaining `8192` per-step gap.

### Non-Goals
- **No kernel changes:** Do not modify `infrarig/core/` primitives, `RateSolver`, or Model JSON Schema v1.
- **No premature library promotion of host backpressure:** Keep `CommandRingBuffer` / decomposed host launch inside `experiments/qwen/` per `DEVELOPMENT.md` ("在两个系统或独立反例中核实共性后再提取为运行库组件").
- **No live GPU execution or new trace collection:** All checks run offline from repository slices.

### Anti-Goals (Failure Modes to Explicitly Avoid)
- **No post-hoc curve-fitting to force `4096 < 8192`:** Real `8192` is `+515 ms` (`+21.4%`) slower than `4096` because live `8192` prefill chunks take `466–600 ms` vs `4096`'s `165 ms` (~2.8× per step). We must **not** fudge operator MFU/MBU or invent fake `8192` host penalties to manufacture that `+515 ms`; honestly reporting a near-tie/abstention after removing the false `-90 ms` bias and isolating the residual to per-step `8192` GPU/runtime cost is the scientifically correct outcome.
- **No breaking change to existing JSON snapshots or tests:** Existing Model JSONs omitting `allow_mixed_batch` must continue to load and replay identically (`default=True`).

---

## 3. Constraints

- **Repo boundaries:** `infrarig/components/` must not import `infrarig.library`; `tests/test_boundaries.py` and `tests/library/test_catalog_specs.py` must stay green.
- **Docstring & `param_specs` parity:** `batching.py` docstring (Mathematical Model, Reference(s), Applicability, Simplifications & Omissions) must match `infrarig/library/inference.py` `batcher_specs` verbatim.
- **Deterministic exact rational arithmetic:** All new DES timings and capacities use `int` / `Fraction` (`ns`), preserving Heap/SimPy backend equivalence and trace-observer invariance.
- **Validation suite:** Must pass `pytest` (with and without SimPy), `ruff check`, and `ruff format --check`.

---

## 4. Approaches Considered

1. **Approach 1 (Selected — Minimal-Surface Library Contract + Experiment-Local Host Backpressure):**
   - Promote only `allow_mixed_batch: bool = True` into `infrarig/components/device/batching.py` + `library/` (already proven necessary across vLLM/SGLang and verified by `p0_serving_batches.json`).
   - Prototype decomposed host CPU overhead + gem5-style `CommandRingBuffer` inside `experiments/qwen/host_backpressure.py` using existing v0.1 `CapacityResource` / `Fixed` / `Await` primitives.
   - *Why chosen:* Strictly honors `DEVELOPMENT.md`'s two-system rule, keeps public API surface minimal, and delivers fast falsifiable evidence on Qwen4 `p0_serving` and QSA wait-shifting.
2. **Approach 2 (Rejected — Direct Standard Library Promotion of `command_ring_buffer@1`):**
   - Would immediately add new execution-layer blocks, catalog cards, and JSON schema contracts before verifying the host backpressure interface on a second system (e.g., Strata). Rejected due to premature API freeze risk.

---

## 5. Technical Design

### 5.1 Non-Hybrid Batching Contract (`infrarig/components/device/batching.py`)

Add optional parameter `allow_mixed_batch: bool = True` (validated as `type(val) is bool`) to `_build_batcher` and `_plan_entries`:

- When `allow_mixed_batch=True` (default): behavior is bit-for-bit identical to current code.
- When `allow_mixed_batch=False`, every scheduled step is **phase-pure** (either all `"prefill"` or all `"decode"`):
  - `policy == "prefill_first"`: run `schedule_running_prefills()` then `schedule_waiting()`; if `entries` is non-empty, return immediately without calling `schedule_decodes()`; otherwise call `schedule_decodes()`.
  - `policy == "decode_first"`: run `schedule_decodes()`; if `entries` is non-empty, return immediately; otherwise run `schedule_running_prefills()` then `schedule_waiting()`.
  - `policy == "fcfs"`: determine the step's allowed phase from the first schedulable sequence in FCFS order (`running`, falling back to `waiting` if `running` has no schedulable entry), then admit only subsequent entries of that same phase.

Update `infrarig/library/blocks/device.py` (all four batcher builders accept `allow_mixed_batch=True`), `infrarig/library/inference.py` (`batcher_specs` & `batcher_needs` — wait: keep `allow_mixed_batch` optional in `_build_batcher` validation while documenting it in `batcher_specs` and checking `test_catalog_specs.py` expectations!).

### 5.2 Unified Decomposed Host Overhead & `CommandRingBuffer` Forward Pipeline (`experiments/qwen/host_backpressure.py`)

Implement a single unified offline diagnostic module in `experiments/qwen/host_backpressure.py` that replaces `v3_burst.json`'s monolithic `forward/launch` + serial `forward/*` step with a **work-conserving, $K$-segment pipelined Host–GPU forward actor pair** (registered via a local component registry override—zero changes to `infrarig/core/` or checked-in `v3_burst.json`):

1. **Work Conservation (Zero Double-Counting):**
   - For each dispatched `batch@1 = (batch_id, p, d, c, B_seq, S_kv)`, compute the exact step GPU service time $T_{\text{gpu}}(\text{batch})$ from the same `v3_burst.json` GPU operators (`ple_h2d`, `elementwise`, `full_proj`, `attn_indexer`, `gqa`, `linear_proj`, `linear`, `moe`, `shared_ffn`, `lm_head`)—either by reusing the operator math directly or executing each segment's exact $1/K$ fractional work on the same `gpu0/compute`, `gpu0/memory`, and `pcie_h2d` resources.
2. **Decomposed Host Overhead (Vidur-style):**
   - Replaces monolithic `prefill_fixed_host_ns = 15 ms` with explicit per-step host components:
     - `schedule_ns = sched_fixed_ns + sched_per_seq_ns * active_seqs` (runs once before segment 1);
     - `prepare_ns = prep_fixed_ns + prep_per_seq_ns * active_seqs` + `launch_ns` (captured `graph_replay_ns` vs eager `kernels_per_step * eager_per_kernel_ns`), split across the $K$ prefill segments (`K = segments_per_prefill`, default `10` aligned to Qwen4's 10 QSA layers; decode steps run as `K = 1` captured graph replay);
     - `postprocess_ns = post_fixed_ns + post_per_seq_ns * active_seqs` (runs once after segment $K$ completes on GPU).
3. **Bounded Submission Ring Buffer & Sync Barrier (gem5 `AQLRingBuffer` + `BLOCKED_BBIT`):**
   - Connects the Host Submit actor and GPU Stream actor via a kernel `CapacityResource("cmd_ring", capacity=queue_depth)`:
     - Before segment $i \in \{1..K\}$, Host submits `Acquire(cmd_ring, 1, on_busy="WAIT")`; any wait between request and grant is accumulated into **`ring_backpressure_ns`**.
     - Host runs `Fixed(host_seg_ns)` and emits segment $i$ to the GPU Stream actor, which executes the segment's GPU work (`Fixed`/`Flow`) and frees the `cmd_ring` lease (`Release` + `Retire`) upon GPU completion.
     - When `sync_blocking=True` on prefill steps (QSA baseline: `cudaStreamSynchronize` after each QSA layer), Host waits for segment $i$'s GPU completion ack (`BLOCKED_BBIT`) before starting segment $i+1$'s host work; the blocked interval is accumulated into **`sync_wait_ns`**, and the drained GPU stream exposes segment $i+1$'s host prep as a genuine GPU idle bubble (`exposed_host_ns`).
     - When `sync_blocking=False` (QSA candidate: async `unrolled_elementwise_kernel`), `sync_wait_ns == 0`; Host runs ahead asynchronously up to `queue_depth`, eliminating intra-step GPU bubbles while shifting excess host waiting into **`ring_backpressure_ns`**.
4. **Unified Observable Diagnostic Output (One Model, Both Questions):**
   - Runs a reproducible ablation matrix on `burst` (`4 × 10K`, `cap=2`) and `long` (`128K`, `cap=2`) at `4096` vs `8192`:
     - `legacy_hybrid_15ms` vs `legacy_hybrid_host0` (existing `v3_burst.json` baselines);
     - `nonhybrid_15ms` vs `nonhybrid_host0` (`allow_mixed_batch=False`, `policy="prefill_first"`, verifying exact `10 / 7` pure prefill steps and `0` mixed steps against `p0_serving_batches.json`);
     - `nonhybrid_ring_sync_on` vs `nonhybrid_ring_sync_off` across `queue_depth ∈ {1, 2, 4, 8}` (same unified model reports `wall_ms`, `ttft_med_ms`, `tpot_med_ms`, `8192 / 4096` ratio, `exposed_host_ns`, `sync_wait_ns`, and `ring_backpressure_ns`);
     - `nonhybrid_ring_spec12` sensitivity control using observed `spec_accept_length ≈ 1.2` (`spec_accept_weights=[80, 20, 0, 0, 0, 0, 0, 0]`) from `p0_serving.jsonl`.

### 5.3 Documentation Sync & Stale Info Cleanup
- `docs/zh/MODEL_LIBRARY.md` & `docs/en/MODEL_LIBRARY.md`: document `allow_mixed_batch` for the four batcher blocks.
- `docs/zh/SUFFICIENCY.md` & `docs/en/SUFFICIENCY.md`: replace stale *"当前未模拟禁止混合组批"* / *"批次约束...仍待辨识"* with the verified Non-Hybrid batch-shape alignment results, decomposed host/backpressure ablation, and explicit residual attribution to `8192` per-step execution time.
- `docs/zh/ROADMAP.md` & `docs/en/ROADMAP.md`: update P0/P1 Research Track 2 progress notes to reflect Non-Hybrid contract alignment and QSA wait-shifting prototype status.

---

## 6. Left to Implementation Plan / Verification

- Exact unit test cases for `allow_mixed_batch=False` across all three policies (`decode_first`, `prefill_first`, `fcfs`), KV preemption under Non-Hybrid mode, and JSON backward compatibility (`allow_mixed_batch` omitted).
- Exact verification of `test_catalog_specs.py` when adding an optional parameter to `batcher_specs` (ensuring existing JSON manifests remain valid without requiring the new key).
- Exact research regression tests under `tests/research/` pinning batch-shape alignment (`0` mixed steps, `10` vs `7` prefill steps) and QSA wait-shifting conservation (`sync_wait_ns -> 0`, `ring_backpressure_ns > 0` under GPU saturation).
