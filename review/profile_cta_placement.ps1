$ErrorActionPreference = 'Stop'
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat'
$exe = 'C:\Users\sshadmin\ai-systems-cookbook\work\qwen4\t6-infrarig-7269664\diagnostic2.exe'
$out = 'C:\Users\sshadmin\AppData\Local\Temp\infrarig-cta-placement'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$metrics = 'gpu__time_duration.sum,sm__ctas_launched.sum,sm__ctas_launched.min,sm__ctas_launched.max,sm__cycles_active.sum,sm__cycles_active.min,sm__cycles_active.max,sm__cycles_active.avg,sm__cycles_elapsed.avg,sm__throughput.avg.pct_of_peak_sustained_elapsed'
for ($sample = 1; $sample -le 3; $sample++) {
    & $ncu --clock-control none --cache-control none --filter-mode per-launch-config --kernel-name-base demangled --kernel-name 'regex:staged' --launch-count 1 --metrics $metrics --csv --page raw --print-units base $exe *> "$out\placement-$sample.csv"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
