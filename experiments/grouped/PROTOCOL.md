# T6 · first local reveal

Use HOLDOUT.md, benchmark.cu and forecast.py at the freeze commit.
Inputs are signed small integers from the seed 741 LCG, checked elementwise
against a CPU reference before timing. Compiler and static occupancy are
recorded before measurement. The independent variable is the CTA height.
No serving overhead, memory allocation, router or host preparation is timed.

CUDA graph with 64 consecutive launches on one stream and unchanged inputs.
After correctness checks, six warm-up rounds and 21 measured rounds rotating
the first mapping. CUDA event pair around each graph divided by 64, in ns.
Use every sample, report median and relative median absolute deviation (MAD).
If any relative MAD exceeds 10%, mark the load unstable and suppress
recommendation scoring. Errors and spread remain visible. Failed numerical
checks, missing or invalid samples invalidate the run. No timing-based retries.

Compare central DES and fixed efficiency baseline separately. All three
scenarios share each load. Sensitivity envelope is min/max across scenarios.
Within 3% of the smallest value counts as a tie. For pair scoring, measured
ties additionally include gaps within twice the larger relative MAD. Report
strict pair accuracy over decidable calls and coverage of distinguishable
pairs. Kendall tau-b uses exact median ranks (null if all predictions tie).
A central tie makes no selection. If a unique central winner loses or ties
within 3% in another scenario, abstain. Record scenario winner changes as
sampled reversal conditions. Regret is null for ties, unstable measurements
and abstention. Report pointwise relative errors, envelope coverage, speedup
relative to M=4, predicted largest resource floor (no measured counters),
DES deliveries/spans, peak groups and real build+solve time. Budget 30 s per
forecast point. Static occupancy queries are not timing calibration.

This tests two V2 workloads and one kernel implementation on one laptop GPU.
Repeated graph launches include graph dispatch and any interference. Do not
treat this sample as precision evidence for other GPUs or for MoE serving.
