[中文](../zh/T6_DIAGNOSIS.md)

# Diagnosing the first T6 holdout

This is a post-reveal investigation of the FP32 SIMT projection in [T6 V2](T4_T6_RESULTS.md). It has four experts, 300 rows, N=128 and K=256. The original forecast, measurement and score remain frozen.

The largest demonstrated gap is in the InfraRig experiment's cost model. The [forecast](../../../experiments/grouped/forecast.py) calls the native [analytical matrix model](../../../infrarig/library/matmul.py) and never calls TileSight. It collapses each CTA's loads, shared-memory accesses, barriers and dependent FMA chain into one fluid activity with a solo rate cap. The actual loop cannot consume each K tile before its data becomes available.

The original two loads were measured in separate processes without per-round clock telemetry. Interleaved controls strongly support a clock-state difference as one explanation for the apparent load difference. The old record alone cannot prove the clock or establish that skew routing made the kernel faster. The mismatch remains substantial under a comparable clock.

## Matched timeline and clock controls

On the original 4070 Laptop, the executable's SHA-256 matched [observed.json](../../../experiments/grouped/observed.json). Nsight Systems 2026.6.1 recorded 84 graph correlation IDs with 64 kernels each. After excluding correctness and warm-up launches, 63 CUDA Event windows per load were matched by graph order and block dimensions. Units below are microseconds per node.

| Load | M | Frozen prediction | Original event | Traced event | Typical traced kernel | Inter-kernel gap | Event boundary remainder |
|---|---:|---:|---:|---:|---:|---:|---:|
| Even | 4 | 6.569 | 22.272 | 23.972 | 22.273 | 0.055 | 1.519 |
| Even | 8 | 4.491 | 22.160 | 24.139 | 22.144 | 0.049 | 1.571 |
| Even | 16 | 4.556 | 21.296 | 22.887 | 21.280 | 0.047 | 1.413 |
| Skew | 4 | 6.512 | 17.728 | 22.938 | 21.697 | 0.055 | 1.127 |
| Skew | 8 | 4.491 | 18.272 | 23.669 | 22.368 | 0.049 | 1.226 |
| Skew | 16 | 4.556 | 17.274 | 22.340 | 21.152 | 0.046 | 1.138 |

The remainder is the event window minus the first-to-last traced kernel envelope, divided by 64. It includes instrumentation and boundary effects. It is not an estimate of the untraced launch cost. Columns are independently aggregated. They should not be added. An empty-kernel graph measured 0.54–0.64 μs per node in the hot local control and is only a scale reference.

The [interleaved control](../../../experiments/grouped/diagnostic.cu) runs both loads and all three M values in one process. It samples per-SM clock cycles against global time immediately before and after each graph. Two independently warmed windows give the following medians. The final column divides new measured node cycles by the original elapsed time and assumes the work took the same cycles.

| Load | M=4 / 8 / 16 hot times μs | Estimated node cycles | Implied original GHz under that assumption |
|---|---|---|---|
| Even | 18.240 / 18.160 / 17.432 | 44277 / 44252 / 42516 | 1.988 / 1.997 / 1.996 |
| Skew | 17.808 / 18.360 / 17.328 | 43394 / 44760 / 42262 | 2.448 / 2.450 / 2.447 |

The hot control measured approximately 2.42–2.44 GHz. Corresponding loads differ by at most about 2.4% and the M=8 ordering reverses. The implied historical values are estimates that include graph overhead, not recorded historical clocks.

The original sets each contain 21 samples. Three to seven samples per set exceed their median by more than 10%, despite relative MAD values of 0.07–0.23%. The later matched traces show some long windows with increased kernel busy time, some with larger gaps and some with larger event boundary remainders. They do not identify the cause of each original outlier. [Per-round CSV slices](../../../experiments/grouped/data) allow the summaries to be recomputed.

## Inside a CTA

For M=8, the frozen forecast allowed 6912 cycles for the body after its 1 μs launch assumption. An instrumented twin of the same kernel records one lane per warp around 16 load-and-first-barrier windows and 16 compute-and-second-barrier windows. On the SM with the largest span, its last-finishing warp took a median of 23840 cycles in the load windows and 14269 cycles in the compute windows. The first-to-last span on that SM was 42294 cycles, and the last warp began only 282 cycles after the earliest sampled warp.

Those elapsed windows include stalls, other warps and barriers. They do not give intrinsic instruction latencies. In the same control run, instrumentation increased the even-load median by approximately 0.7–1.4% across the three tile heights. It may also change scheduling. All 36 SMs had work in the samples. [CUDA documents the distinction between elapsed thread cycles and active instruction execution.](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#time-function)

## 5090 D cross-check

The SGLang host was idle. Ubuntu-Qwen4 remained stopped. The same T6 microbenchmark was compiled natively for sm_120 with CUDA 13.3 and checked against the CPU. No service request or serving trace was collected. Local 4070 hardware counters were unavailable due to ERR_NVGPUCTRPERM.

The control variants preserve the grid, K step, FMA order, two barriers, data and shared layout. The first changes the B load loop to fixed trip counts and uses register staging. The second also schedules the next tile's load ahead of the current compute. Both pass elementwise validation. Compiler instruction counts and register allocation can change.

| GPU / M | Original μs | Fixed-loop staging μs | With prefetch μs |
|---|---:|---:|---:|
| 4070 / 4 | 18.240 | 16.936 | 16.832 |
| 4070 / 8 | 18.160 | 15.160 | 14.992 |
| 4070 / 16 | 17.432 | 15.552 | 14.880 |
| 5090 D / 4 | 11.448 | 4.960 | 4.064 |
| 5090 D / 8 | 7.040 | 4.768 | 4.224 |
| 5090 D / 16 | 5.376 | 5.376 | 4.320 |

On the 5090 D, Nsight Compute reports original to prefetch long-scoreboard ratios of 81.18% to 29.63% for M=4, 65.38% to 37.65% for M=8 and 47.09% to 30.10% for M=16. Issue-active increases from 7.06%, 10.24% and 12.16% to 18.43%, 16.61% and 16.29%. The profiler collected one sample per configuration. Cache and clock control were disabled. The percentage is not a fraction of wall time that can be subtracted. [NVIDIA describes long scoreboard as a dependency on an L1TEX operation and documents replay-related measurement error.](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

The 5090 D recorded 24 shared-load wavefronts per warp per K tile for these configurations and zero reported shared-load bank conflicts. The original service estimate charged 18 unique values per k and warp, equivalent to nine cycles at its assumed 128 B/cycle. Assuming the 4070 has the same transaction count and one wavefront per SM per cycle gives 7.85–8.44 μs shared-service floors for the three even-load configurations, including stores. This is a cross-device sensitivity calculation, not a 4070 counter measurement or a complete kernel prediction.

## TileSight boundary

The pinned [GenericOracle](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/generic_oracle.py#L258-L351) assigns zero sync service and defaults extra latency to zero unless a field or table supplies it. The [synthetic probe](../../../experiments/grouped/tile_probe.py) prices a load, two syncs and 2048 CUDA FMA instructions at 11.067 ns on its RTX4090 preset. Adding 10 ns explicitly to the load and each sync yields 41.067 ns.

A second synthetic probe gives two independent actors explicit load and compute latencies of 40 ns and 60 ns over 16 iterations. It constrains buffer lifetime to one or two slots. TileSight reports 1600 ns and 810 ns respectively, with the same 16 load and 16 compute operations. This confirms that its private IR can express an explicitly described overlap and capacity constraint. The two-actor timing model is a hypothetical example, not a reconstruction of the measured single-CTA implementation.

K-tile dependencies, outstanding depth, barrier overlap and shared transactions are candidate explanations. The [next phase](../../en/ROADMAP.md#sufficiency) compares simple analytical baselines, bounded outstanding work and explicit stages for their ability to distinguish implementations and improve system choices. Preserve the native baseline and score on fresh holdouts. Current repeats support diagnosis only.

## Reproduction

~~~powershell
python -m experiments.grouped.diagnosis
python -m experiments.grouped.reveal
python -m pytest -q tests/research/test_grouped_diagnosis.py tests/research/test_blind.py
# With the pinned TileSight checkout on PYTHONPATH
python -m experiments.grouped.tile_probe
~~~

The CSV slices use LF line endings. [diagnosis.json](../../../experiments/grouped/diagnosis.json) retains hashes of the original capture files. Tests recompute summaries from the per-round slices. This workspace also retains the original capture under the Git-ignored dist/t6-diagnosis-20261219 directory. Full collection and compilation commands are in the [Chinese report](../zh/T6_DIAGNOSIS.md).
