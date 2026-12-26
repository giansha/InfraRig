[中文](../zh/T4_T6_RESULTS.md)

# T4–T6 reference results

**0.2.0.dev6 schedules heterogeneous groups in one launch. The first holdout did not establish reliable selection accuracy.** Run the following from the source root. The default commands need no GPU, agent or remote service.

```powershell
python -m experiments.grouped.study
python -m experiments.qwen.pv_study
python -m experiments.grouped.reveal
```

## T4 · Expressiveness

The [study](../../../experiments/grouped/study.py) supplies a projection to the [EP workspace](../../../examples/moe_ep.py). Top-2 routes 256 tokens to experts 2 and 6 on rank 2. The 64×64 projection uses 128 B per assignment. This workload differs from the 4096 B example. A singleton [GroupedMatmul](../../../infrarig/library/matmul.py) represents a regular GEMM. Providers preserve logical products, precision and device digest. Plan v1 repeats one phase list. Plan v2 uses phases for group zero and other_groups for the remaining G−1. All groups share placement requirements but progress and release independently. The outer Model schema remains v1. Keep one compute authority per device.

With the [pinned checkout](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf) on PYTHONPATH run `python -m experiments.grouped.study --tilesight`. The H200_SXM microbenchmark preset is calibrated and its core label reads H100.

- G1/G2 use native WorkUnits and effective fractions. Four 64-row products and 253/1/1/1 produce 4 and 7 groups respectively. The latter has 4,194,304 useful and 7,340,032 issued MMA FLOPs for N=64 and K=128. A one-row A tail carries 128 B per K step with 8192 B transactions.
- G3/G4 need [adaptation](../../../infrarig/library/tile_grouped.py). The flattened B[k,n] projection reads one 16 KiB strip for either load. Expert-qualified keys yield 4 and 7 strips under all misses, 4 and 4 with full reuse after the first miss. A controlled one-strip serial LRU misses 4 times for AAAABCD and 7 for ABACADA.
- G5 rebinds per-group traffic before a single-domain solve. An independent T3m test with a 10 ns launch and a 1 ns second-group epilogue finishes at 11+20000/3 and 20010 ns.

Only FP16 input/output, FP32 accumulation, aligned K and one N strip with one resident per domain are covered by this adapter. A trusted workspace prices missing routed shapes and restarts deterministic replay. JSON runs no code. Synthetic gpu_w4 and npu_w4 use 4096 nibbles plus 256 scale bytes per weight matrix. Overlap versus serial DMA, unpack and compute checks portability only.

## T5 · Retrospective

The [slice](../../../experiments/qwen/data/pv.json) and [extractor](../../../experiments/qwen/pv_extract.py) preserve source hashes for SGLang 8f304aa5, Qwen4 NVFP4, DFLASH and HiCache on a 5090 D. The kernel probe uses seven event samples and 32768 physical slots at 524288 logical length. Cold service observations are single samples.

The [closed analytical model](../../../experiments/qwen/pv.py) charges scatter and compact bandwidth floors and keeps QK, softmax, V conversion and PV inside one union kernel. QK uses two Q components. FP4 PV issues four products. Exact and FP4 tiles have BN 32/64, dynamic shared memory 45920/39488 B and 3/2 barriers. TileSight independently checks MMA pricing only. Replace serial v3 GQA costs per chunk and prefix over ten layers. Preserve existing ingress and launch assumptions. Split-K tails remain proxies.

| Variant | Kernel ms, Exact / FP4 | Cold TTFT s at 509359, Exact / FP4 |
|---|---:|---:|
| B0 fixed efficiency | 0.306 / 0.221 | 31.836 / 31.625 |
| B1 precision and waves | 0.270 / 0.216 | 31.746 / 31.611 |
| B2 reordering, quantization and extra MMA | 0.270 / 0.406 | 31.746 / 32.086 |
| B3 pipeline and residency | 0.341 / 0.660 | 31.922 / 32.717 |
| Observed | 0.579 / 3.338 | 29.165 / 32.608 |

B2 recovers the slowdown direction. All 108 B3 scenarios predict a slowdown. B3 still underestimates FP4 kernel latency by 80% and accounts for only 0.795 of the 3.443 s service gap. Register pressure, barriers, conversion throughput and the union distribution remain unresolved. Relative L2 error was 1.1105%. Both service prompts scored 3/3 recall, insufficient to establish equivalent quality.

## T6 · V2 independent reveal

[Holdout](../../../experiments/grouped/HOLDOUT.md) at 63a6356, [forecast](../../../experiments/grouped/frozen.json), [kernel](../../../experiments/grouped/benchmark.cu) and [protocol](../../../experiments/grouped/PROTOCOL.md) at 7269664, [first measurements](../../../experiments/grouped/observed.json) at f8d8789. Local RTX 4070 Laptop FP32 SIMT, N=128, K=256. Exact CPU checks. Each of 21 rounds per candidate times 64 graph launches of the kernel in one graph replay.

| Rows | M=4 predicted / actual μs | M=8 | M=16 |
|---|---:|---:|---:|
| 79/77/73/71 | 6.569 / 22.272 | 4.491 / 22.160 | 4.556 / 21.296 |
| 263/19/11/7 | 6.512 / 17.728 | 4.491 / 18.272 | 4.556 / 17.274 |

MAPE was 73.53% versus 83.91% for fixed efficiency. The sensitivity envelope covered 1/6 versus 0/6. Median rank tau-b was +1/3 and −1/3, undefined for the tied baseline. Of four distinguishable pairs, two were called and one correct. Both central forecasts tied M=8 and 16 within 3%. Neither method made a unique selection, so regret is undefined. Relative MAD stayed below 0.23%.

Central build and solve cost was 49–174 ms per point with 322–1234 deliveries and 160–616 peak groups. The largest predicted resource floors were L2 for M=4/8 and shared memory for M=16. No counters confirmed the bottleneck. Processes ran separately per load. A new holdout should interleave loads, monitor clocks and distinguish graph gaps, shared memory broadcasts and issue costs. No blind service or cross-machine result is available.

The [post-reveal T6 diagnosis](T6_DIAGNOSIS.md) adds matched traces, interleaved controls and 5090 D counters. The original holdout score remains frozen.

<a id="review"></a>

## Retrospective · Which details changed the decision?

These checks use known data and leave the original scores intact. They provide controls for the [next phase](../../en/ROADMAP.md#sufficiency).

- **Strata latency and overlap need different detail.** Removing all fault-associated waits from the [39-token v1 window](../../../experiments/strata/data/observations.json) gives 66.4746 − (189.995 + 229.133) / 39 ≈ 55.7277 ms, matching the [fixed-residual scenario](../../../experiments/strata/study.py). Run `python -m experiments.strata.refine`. From fork_join to submit_burst, v2 overlap error falls from 100% to 1.67% while forward error goes from 1.56% to 1.85%.
- **T5 direction and magnitude differ.** Across the [108 B3 scenarios](../../../experiments/qwen/pv_study.py) at context 524288, B1/B2/B3 predict slower FP4 in 0/96/108 cases respectively. Remaining B2 cases show at most a 0.72% speedup. Scenarios carry no probability weights. At 509359 the [simulated background](../../../experiments/qwen/data/pv.json) without GQA already takes 31.170 s against 29.165 s measured for all of Exact-V. Repricing GQA alone cannot close that gap under serial addition.
- **Separate T6 inputs from solver detail.** One launch, one wave, no external contention. Under the [frozen assumptions](../../../experiments/grouped/forecast.py), take the maximum of aggregate L2 cycles, compute and shared memory cycles on the busiest SM, and dependency cycles. Convert to time and add dispatch. All 18 times across two loads, three tile sizes and three scenarios match the DES forecasts within 0.000001 ns. This checks these outputs only. Dynamic backfill, per-domain release and accuracy against hardware require separate evidence.
- **Identical cost inputs can hide an implementation change.** On the [5090 D warm even load](T6_DIAGNOSIS.md), M=16 was fastest originally and M=4 after prefetch. Forcing the same positive prediction on the two M=4 observations, 4.064 and 11.448 μs, implies a minimum worst relative error of $(11.448-4.064)/(11.448+4.064)≈47.6\%$ for this pair.

<a id="recheck"></a>

### Recheck from the repository root

The first line gives the number of T6 forecasts and maximum absolute difference in ns. Subsequent lines give the T5 level, scenario count, count of FP4 slowdowns and minimum relative latency change.

```python
from itertools import product
from math import ceil
import json
from experiments.grouped.forecast import ROOT
from experiments.qwen.pv import Scenario, predict

data = json.loads((ROOT / "frozen.json").read_text())["data"]
errors = []
for load, rows in data["loads"].items():
    for name, (ghz, l2, launch) in data["scenarios"].items():
        for m in (4, 8, 16):
            groups = 8 * sum(ceil(r / m) for r in rows)
            memory = 4 * (sum(rows) * 8 * (256 + 16) + groups * 256 * 16)
            scratch = 4 * 256 * (m + 16 + (m // 2) * 18)
            local = ceil(groups / 36) * max(2 * m * 16 * 256 / 256, scratch / 128)
            ns = launch + max(memory / (36 * l2), local, 1536) / float(ghz)
            errors.append(abs(ns - data["forecasts"][load][name][str(m)]["ns"]))
print(len(errors), max(errors))

for level in (1, 2, 3):
    ratios = []
    grid = product((0, 0.5, 1), (1, 2), (600000, 1187500, 1700000), (1, 2),
                   (13000, 26000, 52000))
    for miss, union, peak, cap, vec in grid:
        a = Scenario(miss=miss, union=union, fp4=peak, resident=cap, vector=vec)
        x, y = [predict(2048, 524288, mode, level, a)["ns"] for mode in ("fp16", "fp4")]
        ratios.append(y / x - 1)
    print(level, len(ratios), sum(r > 0 for r in ratios), min(ratios))
```
