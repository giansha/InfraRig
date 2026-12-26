# Gate 3.3a · Mixed-Length Cold-Prefix Serving Protocol (`service-mixed-cold`)

**FROZEN — awaiting independent Gate 3.3a reveal measurement (`service-mixed-cold`).**

This protocol pins the pre-registered design, M2a VRAM-spill model integration, M2b × M2a hybrid-replay cross-check, and immutable forecast pointer for candidate `service-mixed-cold` in [holdout_manifest.json](../validation/holdout_manifest.json). It tests **mixed-length workload transfer** on the known SGLang / Qwen4-35B-A3B / RTX 5090 D serving stack (not new hardware or a new serving engine). The frozen predictions in [service_mixed_cold_frozen.json](service_mixed_cold_frozen.json) are immutable; **do not** modify the model, scenarios, SLOs, or frozen JSON after inspecting any candidate timing result.

## 1. Zero-Leakage Audit (Read-Only, Pre-Freeze)

Audit scope: local repository working tree and Git history (`--all`) prior to freeze (pure read-only; zero live serving or timing performed on `[6144, 9216, 14336]`).

- **`experiments/qwen/data/` literal scan** (all `18` files including M2a `p0_8192_clean_trace.json`) for `6144`, `9216`, `14336`, and `service-mixed-cold`:
  - `6144`: **1 hit** in `v3_burst.json` (`"out_features": 6144`, a linear-layer output dimension, not a request prompt length); plus `6144` only as an intermediate KV-cache step count inside `4×10K` `p0_8192_clean_trace.json` (not a request prompt length).
  - `9216`: **0 hits**.
  - `14336`: **0 hits**.
  - `service-mixed-cold`: **0 hits**.
- **`experiments/` literal scan** for `service-mixed-cold`:
  - **1 hit** — [holdout_manifest.json](../validation/holdout_manifest.json) line `209` (isolation manifest entry only; no timings).
- **`git log --all` pickaxe audit**:
  - `-S "14336"`: only `ae50ca8` (creating `holdout_manifest.json`).
  - `-S "9216"`: `ae50ca8` (`holdout_manifest.json`), `abf3669` (grouped GEMM T6 traces / TileSight probes, unrelated to Qwen), and `f9771d8` (Direction C colocation JSON where `8.509216999982527` appears as a floating-point ITL millisecond substring).
- **Finding:** **Zero** historical performance records exist in the repository for the simultaneous 3-request cold-prefix composition `[6144, 9216, 14336]` (`output_tokens=32`, `admission_cap=2`).
- **Governance Caveat:** Consistent with `holdout_manifest.json`, a local repository audit does not prove absence of unarchived external or private runs; the independent measurement operator (`m3a-service-reveal`) must verify local server logs before executing timed blocks.

## 2. Unseen Workload & Prefix Isolation

- **Composition:** `3` simultaneous requests arriving at `t = 0`:
  - Request `r0`: `6144` input tokens, `output_tokens = 32`
  - Request `r1`: `9216` input tokens, `output_tokens = 32`
  - Request `r2`: `14336` input tokens, `output_tokens = 32`
  - Total cold prompt tokens per round: `29696`
- **Concurrency:** `admission_cap = 2` (`--max-running-requests 2`; two requests admitted concurrently, third queues until one finishes/releases admission).
- **Deterministic Cold Unique Prefix Spec (Frozen):**
  - Seed template: `seed = f"service-mixed-cold:b{block}:c{budget}:r{req_idx}"` for `block in {0..B-1}` (`B >= 6`), `budget in {2048, 4096, 8192}`, `req_idx in {0, 1, 2}`.
  - Hash function: `SHA-256(seed.encode("utf-8"))` (helper: `generate_cold_prefix_seed` / `derive_cold_prefix_sha256` in [service_mixed_cold_study.py](service_mixed_cold_study.py)).
  - Mapping rule: Seed a deterministic PRNG with `int.from_bytes(SHA-256(seed), "big")` and draw `prompt_tokens[req_idx]` token IDs exclusively from valid, non-special vocabulary tokens (excluding BOS/EOS/PAD/IM_START/IM_END and all added special tokens), prepending a unique 64-token header derived from `SHA-256(f"{seed}:p{j}")` so zero prefix overlap occurs across blocks, candidates, or requests in HiCache / RadixAttention.
  - Sample block-0, `budget=4096` seed digests (recorded in `service_mixed_cold_frozen.json`):
    - `r0` (`service-mixed-cold:b0:c4096:r0`): `c6ee194bfcb62357616e0c86bd5af2fad57662b2f32f87bd40edea1c91dcb09b`
    - `r1` (`service-mixed-cold:b0:c4096:r1`): `2739f838e810c3ffe7cac5ebfcbfc334334216649a52f3ae215d3e82c052c817`
    - `r2` (`service-mixed-cold:b0:c4096:r2`): `332bce4ff3af87d98f89b2ca0edfe3c3d5c1c2eb35aa4b722671baf733511e77`
  - **Hard Assertion:** `cached_tokens == 0` and `completion_tokens == 32` for every request in every round.
- **Correctness Preflight:** Zero-timing preflight may assert exact `prompt_tokens`, `cached_tokens == 0`, `completion_tokens == 32`, and deterministic output consistency without collecting or inspecting latency/throughput.

## 3. Candidate Space & Pinned Serving Stack

- **Swept Parameter:** `chunked_prefill_size in {2048, 4096, 8192}` (extending `p0_serving`'s `{4096, 8192}` pair with `2048`).
- **Pinned Serving Stack (matching unmodified `/opt/qwen4/run_qwen4.sh` and `review/p0_serving_start.sh` on RTX 5090 D WSL2 `Ubuntu-Qwen4`):**
  - Model path: `/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated`
  - SGLang tree: `/opt/qwen4/work/fp4-pv-prefill-sglang/python`
  - **`--max-total-tokens 524288`** *(explicitly pinned to match `run_qwen4.sh` and `p0_serving_start.sh`, which do not override `--max-total-tokens`; this directly tests the real Windows WDDM/WSL2 VRAM-spill regime diagnosed by M2a on RTX 5090 D)*
  - `--max-running-requests 2` (`admission_cap = 2`)
  - Non-hybrid batching (`allow_mixed_batch = false`, `policy = prefill_first`)
  - Prefill CUDA graph disabled
  - FP4 KV cache, Exact-V FP16 PV attention
  - DFLASH speculative decoding enabled (`block_size = 8`)
  - HiCache enabled (prefix cache cold-isolated per §2)
- **Reveal Operator Preflight Capture:** During zero-timing preflight on `campus-target`, `m3a-service-reveal` must record verbatim `git rev-parse HEAD` (SGLang tree), driver/CUDA/PyTorch versions, and model weights checksum/metadata in the reveal results report.

## 4. Model Integration & M2b × M2a Cross-Check

The frozen Gate 3.3a model combines unmodified [host_backpressure.py](host_backpressure.py) (`command_ring_buffer@1`, `K = 10` prefill segments, `D = 4`, `sync_blocking = True`, `allow_mixed_batch = False`, `policy = "prefill_first"`, `spec_accept_weights = [80, 20, 0, 0, 0, 0, 0, 0]`) with M2a's zero-fit SimGrid-style WDDM VRAM-spill transfer term ([prefill_8192_diagnosis.py](prefill_8192_diagnosis.py), [PREFILL_8192_DIAGNOSIS.md](../../docs/research/zh/PREFILL_8192_DIAGNOSIS.md)):

- Linear allocator anchors from M2a `mt524288` (`p0_8192_clean_trace.json`, exact rational `Fraction`):
  - `B = 4096`: `W_chunk = 872.41 MiB`, `R_peak = 29,284.0 MiB` (M2a measured)
  - `B = 8192`: `W_chunk = 1,729.30 MiB`, `R_peak = 30,300.0 MiB` (M2a measured)
  - `B = 2048`: `W_chunk = 443.965 MiB`, `R_peak = 28,776.0 MiB` (linear extrapolation from `{4096, 8192}`; zero spill across all scenarios)
- Spill term (zero fitted constants, read directly from `v3_burst.json`):
  - `f_spill(B, alpha) = clip((R_peak(B) - alpha * 32,607) / W_chunk(B), 0, 1)`
  - `T_spill(p) = f_spill * (40 * 8 * 2048 * 2 * p) / 50 B/ns` for prefill steps (`p > 0`)
- All rational spill parameters are embedded directly inside `forward_gpu.params` in the exported Schema v1 Model JSON so every `(scenario, budget)` has a unique, self-describing `model_sha256`.

### M2b × M2a Hybrid-Replay Cross-Check (Verified Pre-Freeze)

Using M2b's `validate_observed_trace`, `run_hybrid_replay`, and `locate_earliest_divergence` ([hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)) over M2a's clean `nsys 2026.1.3` step summaries (`rel_threshold = 0.05`, `abs_threshold_ns = 1 ms`):

- **Clock validation:** `all_clocks_passed = True` (`0` violations across all 4 clean runs).
- **Exact delta conservation:** `all_conservation_exact = True` (`structural + step_service + exposed_wait == total_delta`).
- **`HeapScheduler` / `SimPyScheduler` parity:** `all_heap_simpy_parity = True` (verified with `simpy==4.1.2`).
- **`8192_mt524288` spill resolution (`central_0p90`):** resolves **`+592.163 ms` (`74.4%`)** of the per-step `step_service_delta` (`-795.73 -> -203.57 ms`).

| Run | Model | `f_spill` | Obs (ms) | Sim (ms) | Delta / Svc (ms) | Divergent Steps | Earliest Divergence |
|---|---|---:|---:|---:|---:|---:|---|
| `4096_mt131072` | `no_spill_base` | 0.0000 | 1,617.87 | 1,560.67 | -57.20 | 2 | `s7` (`92.0 -> 84.5 ms`, `8.2%`) |
| `8192_mt131072` | `no_spill_base` | 0.0000 | 1,541.09 | 1,543.98 | +2.89 | 1 | `s5` (`163.1 -> 154.6 ms`, `5.2%`) |
| `4096_mt524288` | `no_spill_base` | 0.0000 | 1,734.56 | 1,546.56 | -188.01 | 10 | `s0` (`170.3 -> 154.6 ms`, `9.2%`) |
| `8192_mt524288` | `no_spill_base` | 0.0000 | 2,353.82 | 1,558.09 | -795.73 | 7 | `s0` (`467.6 -> 308.6 ms`, `34.0%`) |
| `4096_mt524288` | `central_0p90` | 0.0000 | 1,734.56 | 1,546.56 | -188.01 | 10 | `s0` (`170.3 -> 154.6 ms`, `9.2%`) |
| `8192_mt524288` | `central_0p90` | 0.5515 | 2,353.82 | 2,150.25 | -203.57 | 7 | `s0` (`467.6 -> 427.0 ms`, `8.7%`) |
| `4096_mt524288` | `strict_0p89` | 0.3023 | 1,734.56 | 1,871.20 | +136.63 | 10 | `s0` (`170.3 -> 187.1 ms`, `9.8%`) |
| `8192_mt524288` | `strict_0p89` | 0.7401 | 2,353.82 | 2,352.71 | -1.11 | 0 | `none` |

## 5. Frozen SLOs, Sensitivity Scenarios & Predictions

### Pre-Registered SLOs & Decision Rules (Immutable)

- **Objective 1 — Makespan:** Minimize round `makespan_ms` across the 3 simultaneous requests.
- **Objective 2 — SLO-Constrained Goodput:** Maximize requests/s satisfying both:
  - `ttft_ms <= 0.25 * prompt_tokens` (`1536 ms` for `6144`, `2304 ms` for `9216`, `3584 ms` for `14336`)
  - `tpot_ms <= 20.0 ms` per request
- **Tie Band:** `3.0%` on makespan and goodput.
- **MAD Instability Cap:** Cross-block relative MAD `> 10.0%` marks the experiment unstable (retain data; withhold pass claims).
- **Consensus / Abstention Rule:** Issue a unique recommended `chunked_prefill_size` only when all declared scenarios agree on the same unique winner outside the `3.0%` tie band; otherwise abstain (`consensus_choice = null`).
- **Naive Baselines:** Always-max (`8192`) and always-min (`2048`).
- **Acceptance Targets:** Regret on true best `<= 5.0%`; report MAPE, pairwise directional accuracy on decidable pairs (`gap > max(3%, 2 * max(MAD))`), and abstention coverage.

### Deterministic Sensitivity Scenarios (NOT Probability Intervals)

`HeapScheduler` / `SimPyScheduler` parity: **12/12 exact matches** (`simpy==4.1.2`).

| Scenario | `V_cap` (MiB) | Budget | `f_spill` | Steps (P/D) | Makespan (ms) | TTFT `r0/r1/r2` (ms) | TPOT `r0/r1/r2` (ms) | Goodput (pass, rps) | `model_sha256[:12]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `strict_early_spill` (`0.89`) | 29,020.23 | **2048** | 0.0000 | 15/52 | **1,950.30** | 413.9 / 815.2 / 1,736.3 | 22.91 / 9.97 / 6.90 | 2/3 = **1.025** | `7e59569cdf7c` |
| `strict_early_spill` (`0.89`) | 29,020.23 | 4096 | 0.3023 | 8/52 | 2,064.67 | 531.6 / 869.0 / 1,850.7 | 20.85 / 9.97 / 6.90 | 2/3 = 0.969 | `d0130b0a521a` |
| `strict_early_spill` (`0.89`) | 29,020.23 | 8192 | 0.7401 | 5/52 | 2,390.24 | 504.5 / 1,045.1 / 2,176.2 | 27.41 / 9.97 / 6.90 | 2/3 = 0.837 | `0ce71c9f8a34` |
| `central` (`0.90`, primary) | 29,346.30 | 2048 | 0.0000 | 15/52 | 1,950.30 | 413.9 / 815.2 / 1,736.3 | 22.91 / 9.97 / 6.90 | 2/3 = 1.025 | `db9b1a6af451` |
| `central` (`0.90`, primary) | 29,346.30 | **4096** | 0.0000 | 8/52 | **1,829.31** | 466.7 / 747.2 / 1,615.3 | **19.02** / 9.97 / 6.90 | **3/3 = 1.640** | `fb0c1dfd02ee` |
| `central` (`0.90`, primary) | 29,346.30 | 8192 | 0.5515 | 5/52 | 2,243.46 | 474.1 / 969.2 / 2,029.5 | 25.94 / 9.97 / 6.90 | 2/3 = 0.891 | `4bf40f1110ed` |
| `mild_spill` (`0.92`) | 29,998.44 | 2048 | 0.0000 | 15/52 | 1,950.30 | 413.9 / 815.2 / 1,736.3 | 22.91 / 9.97 / 6.90 | 2/3 = 1.025 | `a468e63efccd` |
| `mild_spill` (`0.92`) | 29,998.44 | **4096** | 0.0000 | 8/52 | **1,829.31** | 466.7 / 747.2 / 1,615.3 | **19.02** / 9.97 / 6.90 | **3/3 = 1.640** | `4faa82914411` |
| `mild_spill` (`0.92`) | 29,998.44 | 8192 | 0.1744 | 5/52 | 1,949.89 | 413.4 / 817.3 / 1,735.9 | 23.00 / 9.97 / 6.90 | 2/3 = 1.026 | `29359d67ce13` |
| `optimistic_no_spill` (`0.95`) | 30,976.65 | 2048 | 0.0000 | 15/52 | 1,950.30 | 413.9 / 815.2 / 1,736.3 | 22.91 / 9.97 / 6.90 | 2/3 = 1.025 | `901e10a3a85f` |
| `optimistic_no_spill` (`0.95`) | 30,976.65 | **4096** | 0.0000 | 8/52 | 1,829.31 | 466.7 / 747.2 / 1,615.3 | **19.02** / 9.97 / 6.90 | **3/3 = 1.640** | `1268ef11dd76` |
| `optimistic_no_spill` (`0.95`) | 30,976.65 | 8192 | 0.0000 | 5/52 | **1,814.14** | 385.3 / 747.1 / 1,600.1 | 21.64 / 9.97 / 6.90 | 2/3 = 1.102 | `2c8abb837f46` |

### Cross-Scenario Consensus / Honest Abstention

- **`mt524288_spill_bracket` (`{strict_early_spill, central, mild_spill}`):**
  - Makespan: **`consensus_choice = null` (`abstained = True`)**, `per_scenario = {strict: 2048, central: 4096, mild: 4096}`, **commonly excluded: `[8192]`**.
  - Goodput: **`consensus_choice = null` (`abstained = True`)**, `per_scenario = {strict: 2048, central: 4096, mild: 4096}`, **commonly excluded: `[8192]`**.
- **`all_four_scenarios` (`+ optimistic_no_spill` counterfactual):**
  - Makespan: **`consensus_choice = null` (`abstained = True`)**, `optimistic_no_spill` ties `[4096, 8192]` within `3.0%` (`1,829.31` vs `1,814.14 ms`, `+0.84%`).
  - Goodput: **`consensus_choice = null` (`abstained = True`)**, **commonly excluded: `[8192]`** (`central`, `mild_spill`, `optimistic_no_spill` all pick `4096` uniquely because packing `r0` tail `2048` + `r1` head `2048` into one `4096` batch lowers `r0` TPOT to `19.02 ms <= 20.0 ms`).

**Key Prediction vs Naive Baseline:** The naive `always_max` baseline (`8192`) is predicted to suffer severe WDDM spill on `max_total_tokens=524288` (`+22.6%` slower than `4096` under `central`, `+22.6%` slower than `2048` under `strict_early_spill`) and loses Goodput across all four scenarios (failing `r0` `TPOT <= 20.0 ms`).

## 6. Measurement Design & Required Telemetry

- **Blocking:** Minimum `6` randomized paired interleaved blocks (`B >= 6`) across `{2048, 4096, 8192}` (fresh random permutation per block).
- **Per-Round Recorded Fields:**
  - Per-request: `prompt_tokens`, `cached_tokens` (assert `0`), `completion_tokens` (assert `32`), `ttft_ms`, `tpot_ms`, `e2e_latency_ms`, `queue_time_ms`, `prefill_latency_ms`, `spec_accept_length`, `spec_verify_ct`, `output_ids_sha256`
  - Per-round: `block`, `chunked_prefill_size` (or `budget`), `makespan_ms`, `goodput_rps`, batch scheduler logs, GPU telemetry (SM clock, power, temp, VRAM, util), allocator peaks if instrumented (separately labeled from unprofiled timed blocks)
  - Invalidation log: any round with `cached_tokens > 0`, HTTP error, timeout, or non-32 completion is excluded and logged without cherry-picking.

## 7. M3a Immutable Freeze Pointer

- **Status:** **`FROZEN`** (`frozen_awaiting_reveal`)
- **Frozen Forecast Artifact:** [service_mixed_cold_frozen.json](service_mixed_cold_frozen.json)
- **Frozen Payload SHA-256:** `439662f5453c84b216c0d404cd62b4325f2b60a0fc8b3527b998cacf83f42f6a`
- **Pinned `max_total_tokens`:** `524288`
- **Pinned Source Files (LF SHA-256 recorded inside `service_mixed_cold_frozen.json`):** `host_backpressure.py`, `prefill_8192_diagnosis.py`, `p0_8192_clean_trace.json`, `v3_burst.json`, `service_mixed_cold_study.py`, `infrarig/analysis/hybrid_replay.py`
- **Verification & Scoring Commands:**

```powershell
# M2b x M2a cross-check
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.service_mixed_cold_study --cross-check

# Verify frozen SHA-256, source hashes, and exact Heap/SimPy DES replay parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.service_mixed_cold_study --verify

# Post-freeze scoring once observed JSONL is collected
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.service_mixed_cold_study --score <observed.jsonl>
```
