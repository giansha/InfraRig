$ErrorActionPreference = 'Stop'
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat'
$exe = 'C:\Users\sshadmin\ai-systems-cookbook\work\qwen4\t6-infrarig-7269664\diagnostic2.exe'
$out = 'C:\Users\sshadmin\AppData\Local\Temp\infrarig-cta-profile'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$metrics = 'gpu__time_duration.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__inst_executed.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum'
for ($sample = 1; $sample -le 3; $sample++) {
    & $ncu --clock-control none --cache-control none --filter-mode per-launch-config --kernel-name-base demangled --kernel-name 'regex:staged' --launch-count 1 --metrics $metrics --csv --page raw --print-units base $exe *> "$out\ncu-$sample.csv"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
