[中文](../zh/SUFFICIENCY.md)

# Model sufficiency · First comparisons

The first two [studies](ROADMAP.md#sufficiency) use known timings and simulated perturbations. Study three has no frozen candidates yet. The original T6 score stands.

## 1. Distinguishing implementations

The [ablation](../../experiments/grouped/sufficiency.py) averages the two warm window medians from [T6 diagnostics](T6_DIAGNOSIS.md). Two devices, two loads and three implementations yield 12 choices among M=4/8/16. Predictions within 3% of the fastest tie. Only a unique selection has regret, computed as measured time divided by the measured minimum minus one.

| Model | MAPE over 36 points | Selected | Worst regret among selections |
|---|---:|---:|---:|
| Useful work and ideal L2 traffic | 82.33% | 0/12 | Undefined |
| Physical tiles, padding, shared service and busiest SM | 67.79% | 6/12 | 13.42% |
| Add load dependencies, outstanding limits and synchronization | 39.53% | 4/12 | 0% |
| Allow prefetch overlap at 15 transitions | 40.04% | 4/12 | 0% |

Both zeroes cover the original implementation only. The two detailed models abstain on all eight other cases. Frozen and fixed-efficiency controls are rescored separately against warm 4070 observations. The [TileSight grouped adapter](../../infrarig/library/tile_grouped.py) currently requires H200 FP16 and one N strip. These FP32 SIMT multi-strip cases lack a matched comparison.

Diagnostic assumptions include 1 μs dispatch, 36 SMs at 1.98 GHz or 170 at 2.4 GHz, with otherwise common rates. Original loads serialize by assumption. Staging and prefetch allow four outstanding loads at 256 cycles per round. Sweep latency over 64/128/256/512 cycles and width over 1/2/4/8. The reported CPU timing covers formula evaluation only.

On the even 5090 D prefetch case, M=4 wins in the measurements and never wins in the sweep. Local service floors for increasing M are 1792/1536/1408 cycles. L2 cycles also decline. Per-thread loads decrease from five to three to two, so the dependency chain cannot increase with M at common width and latency. Their maximum can never uniquely favor M=4. Inspect compiled load groups, eligible warps and local throughput across M before adding detail.

## 2. Service decisions under error

The [Qwen4 study](../../experiments/qwen/sensitivity.py) replays the [v3 export](../../experiments/qwen/data/v3_burst.json) with source and config matching the [T5 hashes](../../experiments/qwen/data/pv.json). Four simultaneous 10240-token requests or one 131072-token request each generate 32 tokens. Sweep total token budgets 2048/4096/8192 including decode and admission caps 1/2 for bursts, 2 for long. Keep graph coverage at two sequences and seed 42.

Perturb effective GPU Flow work by ±5/10/20/50% with fixed external arrivals. Applying the same perturbation across designs retains 8192/2 as fastest. Applied to 8192 alone, the estimated slowdown crossing against 4096 at cap two depends on extra host time per prefill step. The program retains measured simulation gaps and interpolation brackets.

| Load | Host | All GPU operators | GEMM | Grouped MoE | Attention |
|---|---:|---:|---:|---:|---:|
| Burst | 15 ms | 5.83% | 8.61% | 31.48% | No crossing through 50% |
| Burst | 0 ms | 0.63% | 0.93% | 3.39% | 6.05% |
| Long | 15 ms | 5.33% | 7.62% | 40.30% | 40.31% |
| Long | 0 ms | 0.62% | 0.89% | 4.68% | 4.68% |

Without the extra host term, both budgets already tie within 3%. Crossings measure strict order only. Verify exposed host time and device overlap first. A separate control targets five accepted tokens subject to available verification positions and remaining output. Mixed batching and one Mamba slot per request remain assumptions.

At 2048/2 burst clients finish at 2412.19 ms and the simulation drains at 2413.36 ms. Illustrative goodput counts requests meeting TTFT of 2 s for bursts or 8 s for long and TPOT of 20 ms, divided by seconds until the last client finishes. With all operators 20% slower, 8192/2 finishes the burst fastest but passes only two requests versus three for 4096/2.

The [Strata control](../../experiments/strata/sensitivity.py) uses the calibrated v1 no-fault-wait scenario. Compute finishes last in 62 of 1560 layer windows. Reducing compute or the entire prefetch branch by 20% saves 0.082 or 6.245 ms per token respectively under a serial-layer fork/join assumption.

## 3. Independent evaluation plan

Prioritize V3 with a new implementation, matching mathematical work, correctness and timing boundaries. Rank tiles within implementation and implementations within tile separately. Exclude all 36 known points. Reserve shapes separately for V2 and whole unseen devices or frameworks for V4. Serving requires independent arrivals, batch traces and host submission times. Do not transfer the T6 FP32 error ratio to NVFP4.

Before reveal, commit candidate and source digests, permitted evidence, controls, measurement order, ties, regret tolerance, minimum coverage and budget. Interleave repeated windows and retain clock data, dispersion and anomalies. Score separately by load and device.

```powershell
python -m experiments.grouped.sufficiency
python -m experiments.qwen.sensitivity
python -m experiments.strata.sensitivity
```
