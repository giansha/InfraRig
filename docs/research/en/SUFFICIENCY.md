[中文](../zh/SUFFICIENCY.md)

# Model sufficiency · Ablations, mechanism checks & blind holdouts

This document summarizes the three sufficiency [studies](../../en/ROADMAP.md#sufficiency), strictly separating retrospective diagnostics, simulated sensitivity boundaries, and prospectively frozen blind hardware evaluations (see [Prospective Blind Holdout Summary](#phase3-gates)). The original [T6 reveal](T4_T6_RESULTS.md) retains its archived six-point MAPE of 73.53%.

## 1. Distinguishing implementations

The [ablation](../../../experiments/grouped/sufficiency.py) averages the two warm window medians from [T6 diagnostics](T6_DIAGNOSIS.md). Two devices, two loads and three implementations yield 12 choices among M=4/8/16. Predictions within 3% of the fastest tie. Only a unique selection has regret, computed as measured time divided by the measured minimum minus one.

| Model | MAPE over 36 points | Selected | Worst regret among selections |
|---|---:|---:|---:|
| Useful work and ideal L2 traffic | 82.33% | 0/12 | Undefined |
| Physical tiles, padding, shared service and busiest SM | 67.79% | 6/12 | 13.42% |
| Add load dependencies, outstanding limits and synchronization | 39.53% | 4/12 | 0% |
| Allow prefetch overlap at 15 transitions | 40.04% | 4/12 | 0% |

Both zeroes cover the original implementation only. The two detailed models abstain on all eight other cases. Frozen and fixed-efficiency controls are rescored separately against warm 4070 observations. The [TileSight grouped adapter](../../../infrarig/library/tile_grouped.py) currently requires H200 FP16 and one N strip. These FP32 SIMT multi-strip cases lack a matched comparison.

Diagnostic assumptions include 1 μs dispatch, 36 SMs at 1.98 GHz or 170 at 2.4 GHz, with otherwise common rates. Original loads serialize by assumption. Staging and prefetch allow four outstanding loads at 256 cycles per round. Sweep latency over 64/128/256/512 cycles and width over 1/2/4/8. The reported CPU timing covers formula evaluation only.

On the even 5090 D prefetch case, M=4 wins in measurements and never wins in the sweep. Local service floors for increasing M are 1792/1536/1408 cycles. L2 cycles also decline. Per-thread loads fall from five to three to two. At common width and latency the maximum of these floors and the dependency chain cannot uniquely favor M=4.

[Repeated diagnostics](../zh/PREFILL_CTA_DIAGNOSIS.md) show 616/312/160 CTAs at 2/4/8 warps each, or 1232/1248/1280 warps overall. Unprofiled timings were 4.064/4.224/4.320 μs. Both M=4 and M=8 covered all 170 SMs in replay. Counts of dispatched CTAs cannot establish simultaneous residency. Two NCU metric sets even gave different timing orders.

Test SM coverage, independent work ready across CTAs, then instruction and data service limits separately. Match source, binaries and timing boundaries. Check barrier scope, interleaving opportunities and compiled load groups. Keep observed issue rates, eligible warps and clocks for diagnosis. Use permitted static inputs or explicit scenarios for advance predictions.

<a id="joint"></a>

### Choosing the implementation and tile together

For each device and load, retain all of the nine implementation × M combinations whose forecasts are within 3% of the predicted minimum. Regret compares measured latency with the measured minimum across all nine. The lower end measures what retesting the entire shortlist can recover. The upper end describes the risk of picking any retained option.

| Device and load | Measured winner | Pipeline retained | Pipeline regret range | Worst Dependency shortlist regret |
|---|---|---:|---:|---:|
| 4070 Laptop even | Prefetch M16 | 4/9 | 0–4.52% | 4.52% |
| 4070 Laptop skew | Prefetch M16 | 4/9 | 0–4.52% | 4.52% |
| 5090 D even | Prefetch M4 | 2/9 | 3.94–6.31% | 32.29% |
| 5090 D skew | Prefetch M8 | 2/9 | 0–3.20% | 27.31% |

Pipeline slightly increased MAPE but cut both 5090 D shortlists from four to two, dropping costly Staged variants. It kept 12 of 36 options (66.7% reduction) and three of four measured winners. It missed M4 on the even 5090 D case. Actual device time saved remains unknown.

A fixed Prefetch M8 choice identified after reveal also had just 3.94% worst regret. Compare against a preregistered fixed policy and a screening baseline with the same retest budget. To reproduce, pool `predicted_ns` and `observed_ns` across implementations under `study()[case]["models"][level][variant]` before taking minima. The script's `choice` compares M within each implementation.

<a id="p0-screening"></a>

### P0 joint scoring

The evaluator scores tile selection within one implementation, implementation selection at a fixed tile size, and joint selection. Pipeline retained multiple candidates in all four joint decisions under the 3% prediction band, so unique recommendation coverage was 0/4. Of 144 candidate pairs, 17 had measured gaps within 3%. Pipeline gave 106 correct directions, 12 incorrect directions, and 9 abstentions across the other 127 pairs. The 3% band is a diagnostic convention pending an independent noise estimate. [Evaluator](../../../experiments/grouped/evaluation.py)

| Device and load | Matched K | Pipeline regret after retest | Work-and-wave baseline regret after retest | Expected uniform random K regret after retest |
|---|---:|---:|---:|---:|
| 4070 Laptop even | 4 | 0% | 0.75% | 1.39% |
| 4070 Laptop skew | 4 | 0% | 0.86% | 1.31% |
| 5090 D even | 2 | 3.94% | 6.31% | 13.19% |
| 5090 D skew | 2 | 0% | 3.20% | 10.82% |

Retest regret uses the measured fastest option within the shortlist. The work-and-wave baseline breaks predicted ties by candidate ID, which can affect its scores. The evaluator reports K=1–4 for each model and enumerates all random K subsets without replacement. The post hoc Prefetch M8 baseline still needs independent validation alongside the models. The fixed-efficiency baseline covers only the original implementation on the 4070 Laptop. Offline estimate times and sums of observed device graph times are reported separately. A full search also incurs compilation, warmup, and repeated timing.

<a id="subcore-model"></a>

### Direction B · Sub-core CTA barrier hiding & static SASS scoreboard model

Extracting structural invariants from GPGPU-Sim (`shader.cc` sub-core `i % 4` warp distribution and `barrier_set_t` CTA-scoped barriers, `scoreboard.cc` `checkCollision`, and `abstract_hardware_model.cc` unified `ldst_unit` wavefront counting) and Accel-Sim ([SIMULATOR_SURVEY.md](../zh/SIMULATOR_SURVEY.md)), [subcore_model.py](../../../experiments/grouped/subcore_model.py) evaluates all 36 T6 points and 12 V3 points with **zero runtime fitting** (keeping frozen `36 SM / 1.98 GHz`, `170 SM / 2.40 GHz`, `32 B/SM/cycle` L2, `256`-cycle load latency, and static occupancy `24/12/6` from `v3_frozen.json`, at `~4.2 μs/point`):

| Metric | Prior baseline (`pipeline` / V3 `physical`) | `subcore` (zero-fit) | Delta |
|---|---:|---:|---|
| T6 36-pt overall MAPE | 40.04% | **20.87%** | −19.17 pp |
| T6 RTX 4070 18-pt MAPE | 61.89% | **30.50%** | −31.39 pp |
| T6 RTX 5090 D 18-pt MAPE | 18.20% | **11.24%** | −6.96 pp (<20% target) |
| T6 joint direction (127 non-tie pairs) | 106 ok / 12 wrong / 9 abstain (89.83%) | **116 ok / 2 wrong / 9 abstain (98.31%)** | 6× fewer wrong pairs |
| T6 joint 3% screening (retained / worst loss) | 12/36 (66.7%) / 6.31% | **6/36 (83.3%) / 3.94%** | 5090 D top-2 catches `prefetch:4` (0% loss) |
| V3 4070 vector 6-pt MAPE | 65.43% | **29.00%** | −36.43 pp |
| V3 `vector < scalar` direction | 0/6 (central tied) | **6/6 (100%)** | All pairs matched |

- **Cross-GPU and cross-variant inversions explained.** Without fitting, `subcore` simultaneously produces `5090 D original` `M=16 < M=8 < M=4`, `5090 D prefetch` **`M=4 < M=16`** (multi-CTA sub-core hiding of `__syncthreads()` vs 0–1 CTA/SM at M=16), and `4070` `M=16 < M=8 < M=4`; `parse_sass_loop()` directly extracts `ldg_batches`, `lds_wf`, and overlap from static SASS loops.
- **Remaining residuals retained honestly.** This remains retrospective diagnosis on disclosed observations (not a substitute for Study 3 independent holdouts): nominal 4070 clock/L2 specs still underpredict absolute latency by ~30.5%, and on 5090 D even prefetch `M=8 (3.65 μs)` remains slightly ahead of `M=4 (3.84 μs)` (measured `4.06 vs 4.22 μs`, 3.94% gap; top-2 retains `M=4` with 0% loss).

## 2. Service decisions under error

The [Qwen4 study](../../../experiments/qwen/sensitivity.py) replays the [v3 export](../../../experiments/qwen/data/v3_burst.json) with source and config matching the [T5 hashes](../../../experiments/qwen/data/pv.json). Four simultaneous 10240-token requests or one 131072-token request each generate 32 tokens. Sweep total token budgets 2048/4096/8192 including decode and admission caps 1/2 for bursts, 2 for long. Keep graph coverage at two sequences and seed 42.

Perturb effective GPU Flow work by ±5/10/20/50% with fixed external arrivals. Applying the same perturbation across designs retains 8192/2 as fastest. Applied to 8192 alone, the estimated slowdown crossing against 4096 at cap two depends on extra host time per prefill step. The program retains measured simulation gaps and interpolation brackets.

| Load | Host | All GPU operators | GEMM | Grouped MoE | Attention |
|---|---:|---:|---:|---:|---:|
| Burst | 15 ms | 5.83% | 8.61% | 31.48% | No crossing through 50% |
| Burst | 0 ms | 0.63% | 0.93% | 3.39% | 6.05% |
| Long | 15 ms | 5.33% | 7.62% | 40.30% | 40.31% |
| Long | 0 ms | 0.62% | 0.89% | 4.68% | 4.68% |

Without the extra host term, both budgets already tie within 3%. Crossings measure strict order only. Verify exposed host time and device overlap first. A separate control targets five accepted tokens subject to available verification positions and remaining output. `sensitivity.py` keeps the legacy mixed-batch snapshot; non-hybrid batching (`allow_mixed_batch=False`) and host backpressure ablations are reported in [Non-hybrid batching and host backpressure](#host-backpressure). One Mamba slot per request remains an assumption.

At 2048/2 burst clients finish at 2412.19 ms and the simulation drains at 2413.36 ms. Illustrative goodput counts requests meeting TTFT of 2 s for bursts or 8 s for long and TPOT of 20 ms, divided by seconds until the last client finishes. With all operators 20% slower, 8192/2 finishes the burst fastest but passes only two requests versus three for 4096/2.

The [Strata control](../../../experiments/strata/sensitivity.py) uses the calibrated v1 no-fault-wait scenario. Compute finishes last in 62 of 1560 layer windows. Reducing compute or the entire prefetch branch by 20% saves 0.082 or 6.245 ms per token respectively under a serial-layer fork/join assumption.

<a id="host"></a>

### When do the two budgets leave the tie band?

With admission capped at two, let $h$ be extra serial milliseconds before each forward step containing prefill. The last client completion times in `base` and `host0` give the following local relationships while requests, step counts and the critical path stay fixed. Times are in ms.

| Load | 4096 completion | 8192 completion | Fixed term's share of the gap at $h=15$ | 3% tie boundary |
|---|---:|---:|---:|---:|
| 4 × 10K | 1954.372 + 12h | 1943.498 + 6h | 90 / 100.874 ≈ 89.2% | 8.15 ms/step |
| 128K | 6811.803 + 32h | 6780.248 + 16h | 240 / 271.555 ≈ 88.4% | 11.07 ms/step |

Solve $T_{4096}=1.03T_{8192}$, checked at 8/9 and 11/12 ms. Below these thresholds the budgets tie. The earlier operator slowdown experiment instead measures a strict order reversal. Replay each budget separately if exposed host time or overlap differs. Measure the incremental critical path cost of one more prefill step.

The [QSA control](../zh/PREFILL_CTA_DIAGNOSIS.md) used 2048-token chunks. Each of 100 baseline ranges included a 4 B copy and a stream synchronization. The alternative launched a device conversion kernel and removed synchronization in those ranges. Other APIs still showed long waits. Grouping [untraced pairs](../../../experiments/qwen/data/qsa_toggle_interleaved.json) by `first` gives these medians of `ttft_delta_s` (candidate minus baseline).

| Order | Candidate faster | Median paired TTFT difference |
|---|---:|---:|
| Baseline first | 4/5 | −931.48 ms |
| Candidate first | 2/5 | +19.26 ms |
| Overall | 6/10 | −192.95 ms |

Only five pairs per order, different inputs, incomplete clock records and within-path output variation limit inference. The call dependency changed. Order effects, numerical equivalence and stable gains remain unresolved. Neither cumulative synchronization time nor paired medians estimate $h$. Interleave 4096/8192 on matched traffic, checking actual chunks, mixed batches, cache state and speculative acceptance. Separate blocked submission, device progress and downstream waits.

<a id="p0-serving"></a>

### P0 device comparison for 4096 and 8192

An isolated SGLang service on RTX 5090 D changed `chunked_prefill_size` across matched synthetic inputs. Admission was capped at two. Both settings used FP4 KV, Exact-V FP16 PV, DFLASH, and HiCache with mixed batching and prefill CUDA Graphs disabled. All 88 accepted requests had cold prefixes and generated 32 tokens. Bursts had ten pairs, five in each configuration order. The second group ran 8192 after long requests in the same process, so the process histories differed. Long requests had four pairs in 4096-first order. Earlier runs that overlapped an undrained request were excluded. [Observation slice](../../../experiments/qwen/data/p0_serving.jsonl)

| Workload | Valid runs per setting | Median 4096 wall | Median 8192 wall | Paired wall ratio 8192 / 4096 |
|---|---:|---:|---:|---|
| 4 × 10K | 10 | 2.388 s | 2.904 s | Median 1.214, range 1.070–1.310 |
| 128K | 4 | 32.265 s | 42.099 s | Median 1.113, range 0.217–3.720 |

- **Burst.** 4096 won all ten pairs. 8192 was 28.7% and 11.5% slower by the median paired ratio in the two configuration orders. For 4096 / 8192, median per-request TTFT was 1.285 / 1.642 s, median client TPOT proxy was 14.19 / 9.68 ms, and median goodput proxy under the earlier SLO was 1.042 / 0.344 requests/s. Generated token sequences matched in 36 of 40 corresponding requests. The TPOT proxy includes response tail and client overhead.
- **128K.** Each setting won two pairs and all four generated sequences matched. Server-reported prefill took 54.41 / 63.41 s on the first pair. The other three 8192 prefills took 6.70–6.74 s. Two responses took another 31.65 s and 39.02 s after the first client SSE event. Variability occurs in separate windows. Dependency and device-level causes remain unidentified.
- **Observed batches.** Scheduler PID, serial client run order, and new-token totals yield 10–11 / 6–7 prefill batches at 4096 / 8192 for the burst, and 32 / 16 for 128K. The slice preserves new sequence and token counts per batch. Measuring submission and device overlap requires request identity and CUDA correlations beyond the batch logs. [Batch slice](../../../experiments/qwen/data/p0_serving_batches.json)
- **Traces and clocks.** One separate instrumented burst per setting recorded 11 / 7 prefill scopes. Matching CUDA runtime and driver events showed zero of 103,229 kernels ending before the associated host call began at 4096. At 8192, 15,181 of 96,019 kernels violated that order, invalidating its cross-domain timing. The nominally one-second GPU polling also had gaps of 50.09 / 58.54 seconds, so clock-normalized comparison remains unavailable. [Trace summary](../../../experiments/qwen/data/p0_serving_trace.json) · [Telemetry coverage](../../../experiments/qwen/data/p0_serving_telemetry.json)
- **Simulation comparison.** The simulator uses a total token budget. The 4096/8192 burst runs have 12/6 prefill-containing steps, including 8/2 mixed steps. The real service uses a chunk limit, `max_prefill_tokens=16384`, and no mixed batches. The simulator predicted faster burst completion at 8192, opposite to both measured configuration orders. The observed gap may include scheduling, speculative acceptance, and runtime state. The exposed critical-path host increment per additional step remains unidentified. The 8.15 and 11.07 ms thresholds remain conditional simulation results. [Simulation batch probe](../../../experiments/qwen/p0_reference.py)

Run `python -m review.p0_serving_score experiments/qwen/data/p0_serving.jsonl` to replay the paired and per-request scores. The acquisition record documents launch conditions, provenance limits, and target restoration. `review/p0_serving_live_preflight.md` (archived on the `dev` branch).

<a id="host-backpressure"></a>

### Non-hybrid batching alignment and command-queue backpressure ablation

To fix the mixed-batch contract mismatch and replace the monolithic `15 ms` serial host term, all four batchers now expose optional `allow_mixed_batch` (default `True` for backward compatibility; `False` enforces phase-pure prefill or decode steps), and the bounded Host–GPU submission ring buffer is promoted into the standard execution catalog as `command_ring_buffer@1` ([command_queue.py](../../../infrarig/components/execution/command_queue.py)). [host_backpressure.py](../../../experiments/qwen/host_backpressure.py) directly instantiates `command_ring_buffer@1` with a work-conserving GPU segment adapter to replay `v3_burst.json` (zero MFU/MBU fitting):

| Variant (4 × 10K burst, `cap=2`) | 4096 wall ms (steps) | 8192 wall ms (steps) | 8192 / 4096 | Exposed host ms | Sync wait ms | Ring backpressure ms |
|---|---:|---:|---:|---:|---:|---:|
| Legacy hybrid + 15 ms | 2134.37 (12p/8m) | 2033.50 (6p/2m) | 0.9527 | — | — | — |
| Non-hybrid + 15 ms | 2135.46 (11p/0m) | 2068.08 (7p/0m) | 0.9684 | — | — | — |
| Non-hybrid + `cmd_ring` (`D=4`, sync on) | 2049.06 (11p/0m) | 2033.08 (7p/0m) | 0.9922 | 91.96 / 78.52 | 1396.3 / 1394.0 | 0.0 / 0.0 |
| Non-hybrid + `cmd_ring` (`D=4`, sync off) | 2033.03 (11p/0m) | 2022.85 (7p/0m) | 0.9950 | 75.93 / 68.28 | 0.0 / 0.0 | 916.6 / 920.3 |
| Non-hybrid + `cmd_ring` (`spec≈1.2`, sync on) | 2381.46 (10p/0m) | 2366.00 (6p/0m) | 0.9935 | 161.16 / 147.72 | 1386.6 / 1384.8 | 0.0 / 0.0 |
| Live median (`p0_serving.jsonl`, `max(req.wall_s)`) | 2383.9 (10–11p/0m) | 2898.8 (6–7p/0m) | 1.216 | — | — | — |

- **Batch contract alignment.** `allow_mixed_batch=False, policy="prefill_first"` aligns the burst to `10–11 / 6–7` pure prefill steps (`0` mixed steps), matching [p0_serving_batches.json](../../../experiments/qwen/data/p0_serving_batches.json) and `p0_serving_trace.json`; `128K` stays at `32 / 16` pure prefill steps (`cmd_ring` `D=4` sync on/off gives `6906.40/6840.45 ms` and `6860.03/6817.26 ms`, ratios `0.9905 / 0.9938`, shifting `sync_wait` `4538.7/4527.7 ms` into `ring_backpressure` `2984.6/2997.9 ms`).
- **QSA wait-shifting.** Disabling per-segment explicit sync at `4096` drops `sync_wait` from `1396.3 ms` to `0`, shifts waiting into `ring_backpressure` (`1396.3 / 1226.9 / 916.6 / 296.0 ms` across `D=1/2/4/8`), and reduces wall time by only `16.03 ms` (matching the eliminated exposed host bubble)—reproducing the live trace pattern where stream sync disappears while waits move to downstream Launch/Memcpy APIs.
- **False bias removed; residual isolated.** The static `15 ms` assumption artificially favored `8192` by `67–101 ms`. Replacing it brings `8192 / 4096` into the 3% tie band (`0.992–0.996`). With observed acceptance length `≈1.2`, `4096` lands at `2381.46 ms` (live `2383.9 ms`), leaving a **`+532.8 ms`** residual on `8192` (live per-step prefill `466–600 ms` is ~2.8× of `4096`'s `165 ms`, rather than 2.0×). That gap is cleanly isolated to per-step `8192` GPU/runtime nonlinear cost without post-hoc fitting. See [SIMULATOR_SURVEY.md](../zh/SIMULATOR_SURVEY.md) for the external simulator source-code survey and remaining reusable mechanisms.

## 3. Independent holdout candidates & preregistration rules

The P0 audit registers T6, the 36 diagnostic cases, CTA counters, prior service experiments, and this round's 4096/8192 comparisons as exposed. V3 reserves a vectorized-load implementation on the same task. V2 reserves two new expert row distributions at fixed N and K. Serving reserves a mixed-length, three-request workload with cold prefixes. The manifest records candidate identities, permitted evidence, search scope, and prerequisites for preregistration. Confirm novelty against the candidate sources and prior run records before freezing. [Holdout manifest](../../../experiments/validation/holdout_manifest.json)

**Reserve holdouts before developing local models.** Study two identifies sensitive calls, shapes, dependencies and error budgets. Study one compares costs for these plans and feeds predictions back into serving replay. Study three evaluates two levels independently. Keep FP32 T6 error ratios out of Qwen4 NVFP4.

- **Operators.** Prioritize V3 with an unseen implementation such as vectorized loads, double buffering or a new thread mapping. Audit prior exposure and exclude all 36 known points. Match math, correctness and timing boundaries. Score M within implementation, implementation within M and joint screening separately. V2 reserves shapes. V4 reserves entire unseen devices or frameworks. Both studied GPUs are ineligible as unseen hardware.
- **Serving.** Reserve new Qwen4 chunk and traffic mixtures or Strata prefetch windows and residency combinations. Record arrivals, batches, call distributions, submission, critical paths and per-request outcomes. Score makespan and agreed service objectives separately.

Before reveal, commit candidate and source digests, permitted evidence, controls, forecasts, measurement order, ties, abstentions, quality constraints, thresholds and budgets. Interleave repeated windows and retain clock data, dispersion and anomalies. Score separately by load and device.

<a id="targets"></a>

### Reference acceptance thresholds for blind protocols

| Task | Reference bar |
|---|---|
| Operator timing and gain direction | MAPE ≤20%, direction accuracy ≥80% outside predefined noise and tie bands, with counts of comparable pairs |
| Unique recommendation | Coverage ≥60%, worst regret among selections ≤10% |
| Screening | Candidate reduction ≥60%, best retained regret ≤5% |
| Serving | Regret ≤5% under quality and service constraints |
| Research cost | Separate modeling, solving and retesting costs. Compare with exhaustive measurement and simple policies |

Evaluate tasks separately; exact thresholds, aggregation rules, and compute budgets are locked in each independent blind protocol prior to freezing.

<a id="direction-c-live"></a>

### Direction C · Live SGLang colocation, nonlinear contention, QoS control loop, and fault profile validation (RTX 5090 D)

On `campus-target` (RTX 5090 D 32 GB, WSL2 `Ubuntu-Qwen4`), reusing the unmodified `/opt/qwen4/run_qwen4.sh` service (SGLang `Qwen4-35B-A3B-NVFP4` + DFLASH + HiCache, port `10061`, resident VRAM `29645 / 32607 MiB`), four randomized interleaved hardware experiments were archived under `experiments/colocation/data/` and replayed offline as Schema v1 DES models via [direction_c_live.py](../../../experiments/colocation/direction_c_live.py):

- **C1 · `ResourcePolicy` (`shared` / `fatpipe` / `nonlinear`)**:
  - *Consumer single Copy Engine PCIe duplex check (C1a)*: 64 MiB concurrent `H2D + D2H` measured `45.28 GB/s` (`2.964 ms`); `sharing='shared'` predicts `44.75 GB/s` (**`1.16%`** error), whereas datacenter-style `sharing='fatpipe'` overpredicts by **`+68.54%`** (`76.31 GB/s`), confirming that single- vs dual-CE hardware policies must be modeled explicitly.
  - *Live SGLang LS × separate BE process colocation (C1b / C1c)*: Across `0/25/50/75/100%` BE duty cycles, LS DFLASH inter-token latency rose from `8.55 ms` to `11.99 / 13.66 / 15.18 / 15.13 ms` (partial-duty nonlinear cross-context degradation of `3.3%–3.6%`, cutting MAPE from `2.79%` under linear `SHARED` to `0.49%` under `NONLINEAR`); with 3 resident BE processes pushing against the 32 GB VRAM ceiling under WDDM/WSL2 thrashing (`k=1..4`), LS ITL degraded to `8.51 / 56.56 / 76.17 / 140.61 ms`, where linear `SHARED` suffers **`70.71%`** MAPE while `ResourcePolicy(sharing='nonlinear')` represents the curve cleanly inside the exact rational solver (`0.07%` post-hoc fit MAPE, characterization rather than blind holdout).
- **C3a · `qos_controller@1` four-arm randomized interleaved closed loop (3 blocks × 16 s burst-idle cycles)**: With thresholds fixed prospectively from solo baseline `8.55 ms` (`high_watermark = 10.50 ms`, `low_watermark = 9.50 ms`, `suppress_bps = 5000`, `restore_bps = 2500`):
  - `solo_ls`: TTFT `92.4 ms`, ITL `8.59 ms` (p95 `9.16 ms`), severe violations (`>13 ms`) `0.0%`;
  - `coloc_uncontrolled`: TTFT `143.6 ms`, ITL `15.43 ms` (p95 `16.58 ms`), severe violations `100.0%`, BE work `13423 u`;
  - `coloc_qos_fast` (`50 ms` lag): TTFT restored to **`95.1 ms`** (`-48.5 ms`), severe violations cut to **`23.7%`** (`-76.3 pp`) while preserving **`69.6%`** BE throughput (`9341 u`); replaying live telemetry snapshots through `qos_controller@1` matched tick-by-tick capacity trajectories **`100.0%`** across all 3/3 blocks;
  - `coloc_qos_lagged` (`1500 ms` lag): delayed-feedback overshoot reproduced in 3/3 blocks, degrading p95 to **`16.17 ms`** (`+1.27 ms`) and pushing severe violations back up to **`36.7%`** (`+13.0 pp`), with DES replay mean capacity error `≤ 2.7 pp` (`100%` exact on 4/6 runs).
- **C3b · `fault_profile@1` timed degradation/outage/recovery (1024 MiB PCIe H2D, `10 → 5 → 0 → 10 GB/s`)**: Healthy measured `107.16 ms` (predicted `107.37 ms`, `0.20%` error); faulted measured `182.16 ms` (predicted `182.37 ms`, `0.12%` error); both measured and predicted net penalty equal **`+75.00 ms`**.
- **C2 · `hier_collective@1` single-GPU two-tier pipeline proxy (64 MiB HBM+PCIe, zero-fit)**: Using only isolated single-phase calibrations (HBM `236.72 GB/s`, PCIe `23.16 GB/s`), `chunks=1/2/4/8` predicted `3.522 / 3.246 / 3.119 / 3.079 ms` vs measured `3.597 / 3.164 / 3.107 / 3.125 ms`, achieving **`1.63%`** MAPE (`0.41%` at `chunks=4`). **Unverified boundary**: single-GPU RTX 5090 D proxy only; real multi-GPU NVLink + multi-node InfiniBand 2D collectives remain unverified.

<a id="phase3-gates"></a>

## Prospective Blind Holdout Summary

All operator, diagnostic, hybrid-replay, and serving/colocation blind holdouts below were prospectively frozen, revealed on live hardware, and verified offline with intact SHA-256 digests and dual-backend parity:

| Study | Candidate / Deliverable | Key Measured & Predicted Metrics | Verdict |
|---|---|---|---|
| **Unseen operator shapes** | `V2-new-shapes` (RTX 4070 Laptop, `v2_graded=[113,89,59,39]`, `v2_extreme=[281,9,7,3]`) | Max rel MAD `0.357%`; direction **`4/4 (100%)`**; 3% screening set `["16"]` max regret **`0.00%`**; envelope `6/6`; solve `0.043–0.164 s`; **central 6-pt MAPE `27.79%`** (`-45.67 pp` vs `physical` `73.46%`, `-28.13 pp` vs `pipeline` `55.92%`); consensus abstained (`fast` M=8/16 tie) | **Partial / Honest Record** (MAPE `+7.79 pp` above `20%` gate; post-hoc note: SM boost `1980→2475 MHz` at `v2_extreme` `r=3`). [Results](../../../experiments/grouped/V2_SHAPES_RESULTS.md) |
| **`8192` root cause** | RTX 5090 D 4 clean `nsys 2026.1.3` traces + `2×2` causal intervention | **`0` cross-domain violations** across all 4 traces; lowering only `--max-total-tokens 524288→131072` (`+2.28 GiB` free VRAM) dropped `8192` burst **`3140.5→2220.1 ms` (`-920.4 ms`, faster than `4096`)**, proving silent **Windows WDDM/WSL2 VRAM spill / residency eviction** (`MOE_GG` odd/even + `qsa_q_prep` explain `100.1%` delta; peak power dropped `-83.4 W`). Zero-fit SimGrid-style overflow (`V_cap=0.90×32607 MiB`) preserves `4096=2381.5 ms` and explains **`111.1%`** residual (`8192=2958.2 ms`) | **PASS**. [Diagnosis (zh)](../zh/PREFILL_8192_DIAGNOSIS.md) |
| **`v0.2B` hybrid replay** | [hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py) | Accepts `p0-trace4096.gz` (`0` violations) and rejects `p0-trace8192.gz` (`15,181` violations); Schema v1 `Heap/SimPy` parity, DAG `depends_on`, exact-conservation earliest divergence, and L1 Perfetto comparison; cross-checking clean traces resolves `+592.16 ms` (`74.4%`) of `8192_mt524288` `step_service_delta` (`strict_0.89`: `-1.11 ms / 0` divergent steps) | **PASS**. [Tests](../../../tests/integration/test_hybrid_trace_replay.py) |
| **Mixed-length cold serving** | `service-mixed-cold` (`[6144, 9216, 14336]`, `cap=2`, `max_total_tokens=524288`, `chunk ∈ {2048,4096,8192}`, `6` blocks `18/18` valid, `54/54` cold) | Measured `2048=1473.7 ms` (Goodput `1.357 rps`) < `4096=1894.0 ms` (`+28.52%`) < `8192=1964.7 ms` (`+33.31%`); Triton `<1 GiB` warnings `0/6→3/6→6/6` and peak power `485.9→397.9→391.5 W` re-confirm WDDM spill. Frozen: `strict_0.89` hits **`3/3 (100%)` ordering & `0.0%` regret** (`2048`); `central_0.90` MAPE `16.65%` (`2/3` ordering); `optimistic_0.95` (no spill) hits **`0/3`**; consensus abstained while unanimously excluding `8192` (saving `+33.31%` makespan / `+6.83%` goodput regret) | **PASS (spill verified / consensus abstain)**. [Results](../../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md) |
| **Colocation QoS holdout** | `coloc-qos-unseen` (24 s bimodal tidal × 6-pt QoS grid, `3` blocks `24/24` valid, max rel MAD `6.05%`) | Primary joint SLO (`severe<=25%` & `p95<=13 ms`): both `central` and `pessimistic` hit **`100.0% (6/6)`** classification accuracy and pick true winner **`h9.5_s6500` (`0.0%` regret)**; `pessimistic` achieves `p95 MAE=0.184 ms`, `BE MAPE=8.96%`, `severe MAE=6.03 pp`; `h9.5` vs `h11.0` latch-down cliff reproduced `3/3` blocks (`11.40×` obs vs `9.74×` pred); consensus abstained due to `optimistic` disagreement | **PASS (SLO 100% / cliff confirmed / consensus abstain)**. [Results](../../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md) |
| **3D native DSE holdout** | `d3-serving-3d-dse` (RTX 5090 D 12-candidate `chunk × cap × max_total_tokens`, `[4096,8192,12288,16384]`, `out=32`, `72/72` valid, `288/288` cold) | `K=2` makespan regret **`0.000%`** (`83.33%` reduction), `s_high_spec_central` MAPE **`2.563%`**, pairwise **`48/49 (97.96%)`**; both reversals confirmed (`mt131k` `8192<4096` `-2.511%`, `mt524k` `2048<8192` `-24.533%`); max rel MAD `6.364%` | **PASS (`5/5` exit gates)**. [Results](../../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md) |
| **Multi-opt & VoI probe holdout** | `v03b-multi-opt` (RTX 5090 D 6 autoregressive vs DFlash2 structural variants, `[2048,4096,8192,12288]`, `out=128`, `3/3` probe + `36/36` reveal valid, `0/147` cache leaks) | `K=2` shortlists achieve **`0.000%`** regret on makespan, mean TPOT, and goodput (`66.67%` reduction); `H_high` MAPE **`7.599%`**, pairwise **`13/13 (100%)`**; `0` high `model_diff` flags, `6/6` `SimPy` parity, rel MAD `0.669%–4.493%`; Top-1 probe accept length `7.53` exceeded frozen ceiling `5.44`, honestly triggering **`all_falsified = true`** | **Partial (`5/6` PASS / Gate 2 honest FAIL)**. [Results](../../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md) |
| **Same-engine cross-model migration** | `v03b-migration-llama` (RTX 5090 D Windows `llama.cpp`: `Qwen3.8-27B-NVFP4-MTP` → unmeasured `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M`, 8 deployment configs, `[1024,2048,4096,8192]`, `out=128`, `3/3` probe + `24/24` reveal valid, `0/99` cache leaks) | VRAM feasibility **`8/8 (100%)`** (flags `131K+q8_0` & `65K+f16` WDDM spill), feasible VRAM MAPE **`1.47%`**; no-prior physical envelope covers probe & held-out `6/6` makespan/TPOT (`H_mid_high/H_mid_mid` survive, `all_falsified=false`); `K=2` makespan regret **`0.263%`**, TPOT regret **`0.000%`**, makespan pairwise **`8/8 (100%)`**; post-1-probe 6-config makespan MAPE **`4.61%`**, TPOT MAPE **`3.47%`**, max rel MAD `1.242%`, `6/6` `SimPy` parity | **PASS (`4/4` exit gates)**. [Results](../../../experiments/qwen/V03B_MIGRATION_RESULTS.md) |
| **Cross-engine hybrid-offload migration & blind Agent** | `v04-strata-migration` (RTX 5090 D: SGLang `Qwen4-35B-A3B` → Windows Strata `Nemotron-3.5-Super-120B-A12B-NVFP4` `66.7 GiB`, 7 configs `slots × chunk × spec`, unseen `2048p+64g`, 2 counterbalanced blocks `12/12` valid, rel MAD `<= 2.39%`) | **Gate 1 VRAM PASS**: both Reference and Blind External Agent (docs+source only) hit **`7/7 (100%)`** feasibility (catching `s256` overflow/timeout), feasible VRAM MAPE **`3.89% / 3.68%`**; both picked true #1 `st_s176_c2048_nospec` (`total_ms` regret **`0.000%`**), Blind Agent pairwise **`9/13 (69.23%)`** (`9/9` excl. `c256`), and both predicted `--spec 3` hit crash (`84.9%→60.7%`); **Gates 2–4 honest FAIL**: revealed unmodeled 64 GiB Host-RAM unpinned `mmap` (`~1.3 GB/s`) cliff and `c256` `2.07×` decode speedup | **Partial (`1/4` PASS / Host-RAM pinning cliff discovered)**. [Results](../../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) |

**Remaining unverified boundaries**:
1. **RTX 4070 Laptop clock-locked rerun & flat `M=4/8/16` scaling**: `V2-new-shapes` remains untouched; central MAPE `27.79%` exceeds `20%` (`v2_graded` at nominal `1980 MHz` measured `22.16/22.21/21.31 μs`, flatter than predicted) and needs a separate clock-locked protocol.
2. **DFLASH acceptance shift on synthetic cold prompts**: `service-mixed-cold` observed `spec_accept_length = 5.49–6.40` (vs frozen `[80, 20] ≈ 1.2`), offsetting unspilled `2048` by ~`477 ms`, while spill deltas (`+440 ms` pred vs `+491 ms` obs) aligned closely.
3. **Soft eviction cliff & multi-context drift**: WDDM eviction is soft (`4096_mt524288` shows partial spill below `V_cap=0.90`), and `coloc-qos-unseen` `h11.0_s6500` formed a continuous sawtooth cycle (`33.73%` vs `9.28%`) under `+3.96%` baseline drift. Real multi-GPU NVLink / multi-node IB and V4 unseen hardware remain pending later phases.

## Offline replay

```powershell
python -m experiments.grouped.sufficiency
python -m experiments.grouped.evaluation
python -m experiments.grouped.subcore_model
python -m experiments.grouped.v2_shapes_study --verify
python -m experiments.grouped.v2_shapes_reveal --score
python -m experiments.qwen.sensitivity
python -m experiments.qwen.p0_reference
python -m experiments.qwen.host_backpressure
python -m experiments.qwen.prefill_8192_diagnosis
python -m experiments.qwen.service_mixed_cold_study --verify
python -m experiments.qwen.service_mixed_cold_study --score experiments/qwen/data/service_mixed_cold_observed.jsonl
python -m experiments.colocation.direction_c_live
python -m experiments.colocation.coloc_qos_holdout --verify
python -m experiments.colocation.coloc_qos_holdout --score experiments/colocation/data/coloc_qos_holdout_observed.json
python -m experiments.qwen.d3_multi_dim_dse_study --verify
python -m experiments.qwen.d3_multi_dim_dse_study --score
python -m experiments.validation.research_v03b_benchmarks
python -m experiments.qwen.v03b_multi_opt_study --verify
python -m experiments.qwen.v03b_multi_opt_study --score
python -m experiments.qwen.v03b_migration_study --verify
python -m experiments.qwen.v03b_migration_score
python -m experiments.strata.v04_strata_migration_study --verify
python -m experiments.strata.v04_strata_migration_study --score
python -m experiments.strata.sensitivity
```
