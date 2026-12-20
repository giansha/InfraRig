#!/usr/bin/env bash
set -euo pipefail
ncu='/opt/qwen4/work/infrarig-ncu-linux/ncu'
out=/opt/qwen4/work/infrarig-cta-ncu
mkdir -p "$out"
metrics='gpu__time_duration.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__inst_executed.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum'
for sample in 1 2 3; do
    "$ncu" --clock-control none --cache-control none --target-processes all --filter-mode per-launch-config --kernel-name-base demangled --kernel-name 'regex:staged' --launch-count 1 --metrics "$metrics" --csv --page raw --print-units base /opt/qwen4/work/infrarig-diagnostic >"$out/ncu-$sample.csv" 2>"$out/ncu-$sample.err"
done
