# Qwen4 Non-Hybrid Batching & Host Command-Queue Backpressure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a backward-compatible Non-Hybrid batching contract (`allow_mixed_batch=False`) to InfraRig's device batchers and build a unified, work-conserving Qwen4 host-decomposition + `CommandRingBuffer` backpressure prototype in `experiments/qwen/host_backpressure.py`, syncing bilingual documentation and cleaning stale assumptions.

**Architecture:** Extend `infrarig/components/device/batching.py` (plus `blocks/device.py` and `inference.py` catalog metadata) with optional `allow_mixed_batch: bool = True` so existing Model JSONs remain unchanged while `False` enforces phase-pure prefill/decode steps across all three scheduling policies. In `experiments/qwen/host_backpressure.py`, replace `v3_burst.json`'s serial `15 ms` host assumption with a single actor owning both a `CapacityResource("cmd_ring", depth)` lease pool and coupled Host/GPU `StreamQueue` pipelines split into $K=10$ QSA-aligned segments, capturing Vidur-style decomposed host costs and gem5-style `BLOCKED_BBIT` sync vs ring-buffer wait-shifting without modifying `infrarig/core/`.

**Tech Stack:** Python 3.11+ standard library (`fractions.Fraction`, `dataclasses`), InfraRig v0.1 DES kernel (`CapacityResource`, `Acquire`/`Release`/`Retire`, `StreamQueue`, `HeapScheduler`/`SimPyScheduler`), `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-24-qwen4-nonhybrid-host-backpressure-design.md`

## Global Constraints

- **No core kernel edits:** `infrarig/core/` and Model JSON Schema v1 must not be modified.
- **Layer boundaries:** `infrarig/components/` must never import `infrarig.library`; `tests/test_boundaries.py` and `tests/library/test_catalog_specs.py` must pass.
- **Backward compatibility:** Existing Model JSON documents omitting `allow_mixed_batch` must load and replay identically (`default=True`).
- **Four-part English math docstrings & `param_specs` parity:** All modeling functions in `batching.py` and `experiments/qwen/host_backpressure.py` must include complete English `Mathematical Model`, `Reference(s)`, `Applicability`, and `Simplifications & Omissions` docstrings matching `infrarig/library/inference.py` `param_specs` verbatim.
- **Exact rational arithmetic & backend equivalence:** All DES timings and capacities use exact `int`/`Fraction` (`ns`); `HeapScheduler` and `SimPyScheduler` must yield identical results.
- **Evidence hygiene:** No post-hoc curve-fitting of operator MFU/MBU to manufacture `4096 < 8192`; honestly report the remaining `8192` per-step gap.
- **Bilingual doc sync:** Update both `docs/zh/` and `docs/en/` mirrors (`MODEL_LIBRARY.md`, `SUFFICIENCY.md`, `ROADMAP.md`).

## Review Focus

- **Non-bool `allow_mixed_batch` values (e.g., `0`, `1`, `"false"`):** `_build_batcher` must reject them with `ValueError` via strict `type(...) is bool` check rather than truthy coercion.
- **Non-Hybrid `fcfs` when all running sequences are decode but a waiting prefill is blocked by `max_seqs`, or vice versa:** `_plan_entries` must infer the phase from the first *actually schedulable* entry (not a skipped/full queue head) and never deadlock or stall when `running` is non-empty.
- **KV pool preemption under `allow_mixed_batch=False`:** When a pure-decode or pure-prefill batch triggers `Denied` on `kv_pool`, retry/eviction/LIFO recompute preemption must still drain all requests cleanly without infinite retry loops.
- **Work conservation in `pipelined_forward`:** When `segments_per_prefill=1`, `host=0`, and `sync_blocking=False`, total simulated step GPU time and burst `wall_ms` must match `v3_burst.json` (`host0`) exactly—proving zero double-counting or rounding drift across all 10 GPU operators.
- **Queue depth `D = 1` vs `D >= K` boundary in `CommandRingBuffer`:** At `D = 1` with `sync_blocking=False`, host cannot run ahead of GPU (`ring_backpressure_ns > 0`, `sync_wait_ns == 0`); at `D >= K` with `sync_blocking=False`, host submits all $K$ segments without ring stall (`ring_backpressure_ns == 0`), cleanly isolating queue-depth backpressure from explicit sync barriers.

---

### Task 1: Add Optional Non-Hybrid Batching Contract (`allow_mixed_batch`) to Device Batchers & Library Catalog

**Files:**
- Modify: `infrarig/components/device/batching.py:249-345,455-555,585-625`
- Modify: `infrarig/library/blocks/device.py:7-155`
- Modify: `infrarig/library/inference.py:375-410,965-1035`
- Test: `tests/library/test_serving_batch1.py`
- Test: `tests/library/test_cached_and_spec_serving.py`
- Test: `tests/library/test_catalog_specs.py`

**Interfaces:**
- Consumes: existing `_plan_entries`, `_build_batcher`, `continuous_batcher`, `serving_batcher`, `cached_serving_batcher`, `spec_serving_batcher`, and `batcher_specs` in `infrarig/library/inference.py`.
- Produces: optional boolean parameter `allow_mixed_batch: bool = True` accepted by all four batcher components (`continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_serving_batcher@1`) and their `infrarig.library.blocks.device` builders, plus `"allow_mixed_batch"` entry in `batcher_specs` (and `"non_hybrid_batching"` capability tag).

- [ ] **Step 1: Write failing tests for Non-Hybrid batching across all 3 policies, validation, preemption, and JSON backward compatibility**

Add tests to `tests/library/test_serving_batch1.py`:
```python
def test_non_hybrid_batching_prefill_first_decode_first_and_fcfs():
    # r0 (prompt=8, gen=2) arrives at 0; r1 (prompt=8, gen=2) arrives at 0.
    # max_num_batched_tokens=6, max_num_seqs=2, chunked_prefill=True, allow_mixed_batch=False.
    # Inspect every emitted batch@1 payload: assert no batch has both p > 0 and d > 0.
    for policy in ("prefill_first", "decode_first", "fcfs"):
        w = _serving_workspace(
            requests=[(0, ["r0", 8, 2, "", 10, 0]), (0, ["r1", 8, 2, "", 10, 0])],
            kv_pages=64,
            page_size=4,
            max_num_batched_tokens=6,
            max_num_seqs=2,
            chunked_prefill=True,
            policy=policy,
            allow_mixed_batch=False,
        )
        # Verify via Simulation + trace/dispatch inspection that every step is phase-pure,
        # all requests complete, and HeapScheduler == SimPyScheduler.
```
Also add tests in `tests/library/test_serving_batch1.py` verifying:
- `test_non_hybrid_rejects_non_bool_allow_mixed_batch`: passing `allow_mixed_batch=0` raises `ValueError`.
- `test_non_hybrid_kv_preemption_drains_cleanly`: tight `kv_pages` with `allow_mixed_batch=False` triggers `preemptions >= 1` and drains all requests without stalling.
- `test_batcher_json_without_allow_mixed_batch_stays_backward_compatible`: stripping `"allow_mixed_batch"` from compiled Model JSON replays identically to `allow_mixed_batch=True`.
- In `tests/library/test_cached_and_spec_serving.py`: `test_spec_serving_batcher_non_hybrid_zero_mixed_steps` verifying `spec_serving_batcher` with `allow_mixed_batch=False, policy="prefill_first", spec_draft_tokens=3` emits zero mixed batches and drains cleanly.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `uv run --no-project --with pytest pytest tests/library/test_serving_batch1.py tests/library/test_cached_and_spec_serving.py -k "non_hybrid or backward_compatible" -v`
Expected: FAIL with `TypeError: unexpected keyword argument 'allow_mixed_batch'`.

- [ ] **Step 3: Implement `allow_mixed_batch: bool = True` in `infrarig/components/device/batching.py`**

Update `_plan_entries(..., allow_mixed_batch: bool = True)`:
- When `allow_mixed_batch` is `True`, preserve exact existing control flow.
- When `allow_mixed_batch` is `False`:
  - `policy == "prefill_first"`: run `schedule_running_prefills()` then `schedule_waiting()`; only run `schedule_decodes()` if `not entries`.
  - `policy == "decode_first"`: run `schedule_decodes()`; only run `schedule_running_prefills()` and `schedule_waiting()` if `not entries`.
  - `policy == "fcfs"`: scan `running` in order; the first request appended fixes `phase = entries[0].kind` (`"prefill"` or `"decode"`), and subsequent `running` requests are only added if their kind matches `phase`; call `schedule_waiting()` only if `not entries or entries[0].kind == "prefill"`.
- In `_build_batcher`: add `"allow_mixed_batch"` to `optional`, validate `type(p.get("allow_mixed_batch", True)) is bool`, pass `allow_mixed_batch=p.get("allow_mixed_batch", True)` into `_plan_entries`, and update `_build_batcher`'s four-part English docstring with the exact Non-Hybrid mathematical rules and references (vLLM / SGLang disabled mixed-chunking).

- [ ] **Step 4: Wire `allow_mixed_batch=True` into `infrarig/library/blocks/device.py` and `infrarig/library/inference.py`**

- Add `allow_mixed_batch=True` keyword parameter to `continuous_batcher`, `serving_batcher`, `cached_serving_batcher`, and `spec_serving_batcher` in `infrarig/library/blocks/device.py` (passing it into `Block` params and updating concise docstrings).
- Add `"allow_mixed_batch"` to `batcher_specs` in `infrarig/library/inference.py` with exact description matching `batching.py` docstring:
  `"bool (default True): allow mixing prefill and decode tokens in the same step; False enforces phase-pure prefill or decode batches (vLLM/SGLang non-hybrid mode)."`
- Keep `"allow_mixed_batch"` out of `batcher_needs` if `batcher_needs` enforces required JSON keys at validation time—check `infrarig/assembly/validation.py` or `test_catalog_specs.py` first (`batcher_specs` covers all `needs` plus optional keys; if `batcher_needs` is informational/required-param list, verify `Model.load` on `v3_burst.json` still passes without `"allow_mixed_batch"`!).

- [ ] **Step 5: Run tests to verify Task 1 passes**

Run: `uv run --no-project --with pytest --with simpy==4.1.2 pytest tests/library/test_serving_batch1.py tests/library/test_cached_and_spec_serving.py tests/library/test_catalog_specs.py tests/test_boundaries.py tests/research/test_sufficiency.py -v`
Expected: PASS (0 failures, including `v3_burst.json` backward compatibility and `test_catalog_specs.py`).

- [ ] **Step 6: Commit Task 1**

```bash
git add infrarig/components/device/batching.py infrarig/library/blocks/device.py infrarig/library/inference.py tests/library/test_serving_batch1.py tests/library/test_cached_and_spec_serving.py
git commit -m "feat(batching): add optional allow_mixed_batch non-hybrid scheduling contract"
```

---

### Task 2: Build Unified Decomposed Host & `CommandRingBuffer` Forward Prototype (`experiments/qwen/host_backpressure.py`)

**Files:**
- Create: `experiments/qwen/host_backpressure.py`
- Create: `tests/research/test_qwen_host_backpressure.py`

**Interfaces:**
- Consumes: `experiments.qwen.sensitivity.BASE`, `LOADS`, `candidate`; `infrarig.core.capacity` (`Acquire`, `Allocate`, `Granted`, `Release`, `Retire`); `infrarig.core.events` (`Emit`, `Finished`, `Fixed`, `Message`, `Start`); `infrarig.components.execution.stream.StreamQueue`; `infrarig.components.device.batching` (`allow_mixed_batch=False`); `experiments/qwen/data/p0_serving_batches.json`, `p0_serving.jsonl`, `qsa_toggle_trace.json`.
- Produces:
  - `HostBackpressureConfig` frozen dataclass (`segments_per_prefill: int = 10`, `queue_depth: int = 4`, `sync_blocking: bool = True`, `sched_fixed_ns: int = 1_400_000`, `sched_per_seq_ns: int = 100_000`, `prep_fixed_ns: int = 300_000`, `prep_per_seq_ns: int = 100_000`, `post_fixed_ns: int = 200_000`, `post_per_seq_ns: int = 50_000`, `eager_per_kernel_ns: int = 5_000`, `kernels_per_step: int = 242`, `graph_replay_ns: int = 2_000`, `graph_max_seqs: int = 2`, `graph_prefill: bool = False`).
  - `step_gpu_duration_ns(doc: dict, batch: tuple) -> Fraction`: exact rational GPU service time matching `v3_burst.json`'s 10 forward operators (`ple_h2d` + `elementwise` + `full_proj` + `attn_indexer` + `gqa` + `linear_proj` + `linear` + `moe` + `shared_ffn` + `lm_head`) without double-counting.
  - `pipelined_forward(ctx)` component factory + `pipelined_forward_report(state, params)` returning `prefill_steps`, `decode_steps`, `mixed_steps`, `total_gpu_ns`, `total_step_wall_ns`, `exposed_host_ns`, `sync_wait_ns`, `ring_backpressure_ns`, and run-length-encoded `prefill_shapes`.
  - `run_scenario(load: str, budget: int, cap: int = 2, *, allow_mixed_batch: bool = False, policy: str = "prefill_first", host_mode: str = "ring", config: HostBackpressureConfig | None = None, spec_accept_weights: list[int] | None = None, backend: str = "heap") -> dict`.
  - `study() -> dict` and CLI entry `python -m experiments.qwen.host_backpressure` outputting structured JSON ablation comparing legacy vs Non-Hybrid vs decomposed `CommandRingBuffer` (sync on/off across `queue_depth in (1, 2, 4, 8)`, plus observed `spec_accept ≈ 1.2` control and live `p0_serving` reference metrics).

- [ ] **Step 1: Write failing tests in `tests/research/test_qwen_host_backpressure.py`**

Write five focused tests pinning every contract and Review Focus item:
1. `test_step_gpu_work_conservation_matches_v3_host0_exactly`: run `run_scenario("burst", 4096, 2, allow_mixed_batch=True, policy="fcfs", host_mode="ring", config=zero_host_k1_cfg)` and assert `wall_ms == pytest.approx(sensitivity.run("burst", 4096, 2, structure="host0")["wall_ms"], abs=1e-6)` (and same for `8192`).
2. `test_non_hybrid_matches_p0_serving_batch_contract`: run `burst` at `4096` and `8192` with `allow_mixed_batch=False, policy="prefill_first"`, assert `mixed_steps == 0` for both, `prefill_steps == 10` at `4096`, `prefill_steps in (6, 7)` at `8192`, `new_prefill_tokens == 40960`, and `long` (`128K`) gives `32 / 16` pure prefill steps.
3. `test_qsa_wait_shifting_conservation_and_queue_depth_bounds`:
   - On `burst` at `4096` with `HostBackpressureConfig(segments_per_prefill=10, queue_depth=2, sync_blocking=True)`: assert `sync_wait_ns > 0`, `ring_backpressure_ns == 0`, and `exposed_host_ns > 0`.
   - Switching to `sync_blocking=False` (`queue_depth=2`): assert `sync_wait_ns == 0`, `ring_backpressure_ns > 0` (wait shifted to ring backpressure!), `exposed_host_ns < sync_on["exposed_host_ns"]`, and wall-time reduction equals `(sync_on["exposed_host_ns"] - sync_off["exposed_host_ns"])` (strictly less than `sync_wait_ns`!).
   - Switching to `queue_depth=1` vs `queue_depth=10` (`sync_blocking=False`): assert `ring_backpressure_ns(D=1) > ring_backpressure_ns(D=10) == 0`.
4. `test_heap_and_simpy_backend_equivalence`: assert `run_scenario(..., backend="heap")` and `run_scenario(..., backend="simpy")` produce identical `wall_ms`, `exposed_host_ns`, `sync_wait_ns`, and `ring_backpressure_ns`.
5. `test_study_eliminates_false_8192_host_bias_and_reports_honest_residual`: run `study()` and verify:
   - `legacy_hybrid_15ms` predicts `8192 < 4096` by > 90 ms (`ratio_8192_to_4096 < 0.96`);
   - `nonhybrid_ring_sync_on` and `nonhybrid_ring_sync_off` bring `8192 / 4096` within the 3% tie band (`0.97 <= ratio <= 1.03`), eliminating the false `15 ms` bias without curve-fitting the observed `1.214` live ratio.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --no-project --with pytest pytest tests/research/test_qwen_host_backpressure.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'experiments.qwen.host_backpressure'`.

- [ ] **Step 3: Implement `experiments/qwen/host_backpressure.py`**

Implement cleanly with full four-part English mathematical docstrings:
- `step_gpu_duration_ns(doc, batch)` computes exact `Fraction` step GPU time by instantiating/evaluating the exact 10 `forward/*` operators from `doc` (or running a tiny isolated sub-simulation / direct exact operator helper reusing `infrarig.components.operators` formulas) and memoizing by `(p, d, c, B_seq, S_kv)` so repeated batches cost $O(1)$ while remaining bit-exact with `v3_burst.json`.
  - *Best zero-drift approach*: run a single-step helper that executes the exact `forward/ple_h2d -> ... -> forward/lm_head` chain once per unique `(p, d, c, B_seq, S_kv)` tuple on an isolated `Simulation` (only ~10–15 unique shapes per run, takes < 5 ms total!) and caches the exact `Fraction` duration—guaranteeing 100% mathematical fidelity to `v3_burst.json`'s operators with zero duplicated formulas!
- `pipelined_forward(ctx)` replaces `forward/launch..forward/finish` with one actor bound to `cmd_ring` (`CapacityResource("cmd_ring", capacity=queue_depth)`):
  - Maintains exact `host_stream` and `gpu_stream` (`StreamQueue`), plus per-segment lease map `segment_leases[seg_idx] = (ref, lease)`.
  - Prefill steps (`p > 0`): run `Fixed(schedule_ns)` → $K$ segments (`Acquire(cmd_ring, 1)` tracking `ring_backpressure_ns` → `Fixed(host_seg_ns)` → enqueue `Fixed(gpu_seg_ns)` on `gpu_stream`, freeing `Release(lease) + Retire(ref)` on GPU `Finished`; if `sync_blocking`, hold segment $i+1$ until GPU segment $i$ completes, tracking `sync_wait_ns`) → `Fixed(postprocess_ns)` → `Emit("done", (batch_id, "ok"))`.
  - Decode steps (`p == 0`): run `K = 1` with captured `graph_replay_ns` (when within `graph_max_seqs`) + `schedule_ns` / `postprocess_ns` over `cmd_ring`, then `Emit("done", (batch_id, "ok"))`.
  - Accumulate `exposed_host_ns += (view.now - step_start) - step_gpu_ns`.
- `study()` runs the full ablation matrix (`burst` and `long`, `4096` vs `8192`), loads live reference medians from `p0_serving.jsonl` & `p0_serving_batches.json`, and prints JSON when invoked via `python -m experiments.qwen.host_backpressure`.

- [ ] **Step 4: Run tests and CLI to inspect real ablation results**

Run:
```powershell
uv run --no-project --with pytest --with simpy==4.1.2 pytest tests/research/test_qwen_host_backpressure.py -v
python -m experiments.qwen.host_backpressure
```
Expected: All 5 tests PASS; CLI outputs exact ablation numbers (confirming `0` mixed steps, `10/7` prefill steps, wait-shifting from `sync_wait_ns` to `ring_backpressure_ns`, and elimination of the false `8192` preference).

- [ ] **Step 5: Commit Task 2**

```bash
git add experiments/qwen/host_backpressure.py tests/research/test_qwen_host_backpressure.py
git commit -m "feat(qwen): add non-hybrid host decomposition and CommandRingBuffer ablation prototype"
```

---

### Task 3: Synchronize Bilingual Documentation & Clean Stale Statements

**Files:**
- Modify: `docs/zh/MODEL_LIBRARY.md` and `docs/en/MODEL_LIBRARY.md`
- Modify: `docs/zh/SUFFICIENCY.md` and `docs/en/SUFFICIENCY.md`
- Modify: `docs/zh/ROADMAP.md` and `docs/en/ROADMAP.md`

**Interfaces:**
- Consumes: verified CLI output from `python -m experiments.qwen.host_backpressure` (Task 2) and exact `allow_mixed_batch` contract from Task 1.
- Produces: synchronized Chinese and English docs with zero broken links and zero stale claims.

- [ ] **Step 1: Update `docs/zh/MODEL_LIBRARY.md` and `docs/en/MODEL_LIBRARY.md`**

Document `allow_mixed_batch` (default `True`; `False` enforces phase-pure prefill or decode steps for vLLM/SGLang non-hybrid scheduling) alongside the four batcher components (`continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_serving_batcher@1`).

- [ ] **Step 2: Update `docs/zh/SUFFICIENCY.md` and `docs/en/SUFFICIENCY.md`**

- Clean stale statement *"当前未模拟禁止混合组批"* / *"mixed batching disable is not yet modeled"*.
- Add a concise, evidence-labeled diagnostic subsection summarizing the `python -m experiments.qwen.host_backpressure` ablation:
  - Non-Hybrid (`allow_mixed_batch=False, policy="prefill_first"`) aligns `4096 / 8192` burst prefill steps to `10 / 7` (`0` mixed steps) matching `p0_serving_batches.json`;
  - Decomposed host + `CommandRingBuffer` reproduces QSA wait-shifting (`sync_wait_ns -> 0`, `ring_backpressure_ns > 0`, modest true bubble-elimination speedup) and removes the artificial `-90 ms` `8192` advantage of the static `15 ms` assumption (bringing `4096/8192` into the tie/abstention band);
  - Explicitly isolate the remaining `+515 ms` (`1.214×`) live `8192` slowdown to per-step `8192` execution (`466–600 ms` vs `165 ms` in `p0_serving_trace.json`) rather than host constants or batching contracts.
- Add `python -m experiments.qwen.host_backpressure` to the offline rerun commands block.

- [ ] **Step 3: Update `docs/zh/ROADMAP.md` and `docs/en/ROADMAP.md`**

Update the P0/P1 Research Track 2 table rows in `ROADMAP.md` (both `zh` and `en`) to reflect that Non-Hybrid batching is now implemented in the library, QSA wait-shifting & host decomposition are validated in `experiments/qwen/host_backpressure.py`, and the remaining P0/P1 serving gap is narrowed to the `8192` per-step nonlinear execution slowdown.

- [ ] **Step 4: Verify all doc links and rerun offline commands**

Run:
```powershell
python -m experiments.qwen.p0_reference
python -m experiments.qwen.host_backpressure
python -m infrarig.library spec_serving_batcher@1
```
Expected: All commands exit `0` with valid JSON; `spec_serving_batcher@1` CLI output includes `"allow_mixed_batch"` in `param_specs`.

- [ ] **Step 5: Commit Task 3**

```bash
git add docs/zh/MODEL_LIBRARY.md docs/en/MODEL_LIBRARY.md docs/zh/SUFFICIENCY.md docs/en/SUFFICIENCY.md docs/zh/ROADMAP.md docs/en/ROADMAP.md
git commit -m "docs: sync allow_mixed_batch contract and Qwen4 host backpressure ablation findings"
```

---

### Task 4: Full Verification Gate & Cleanliness Check

**Files:**
- Verify entire repository (`infrarig`, `experiments`, `examples`, `review`, `tests`, `docs`)

- [ ] **Step 1: Run full test suite (with and without SimPy)**

Run:
```powershell
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --no-project --with pytest python -m pytest -q
```
Expected: 100% PASS, 0 failures, 0 errors.

- [ ] **Step 2: Run lint, formatting, and wheel build check**

Run:
```powershell
uv run --no-project --with ruff ruff check infrarig experiments examples review tests
uv run --no-project --with ruff ruff format --check infrarig experiments examples tests
git status --short --branch
```
Expected: 0 ruff lint/format errors; clean worktree with only the planned commits on `gem5_gpgpusim_comparison`.
