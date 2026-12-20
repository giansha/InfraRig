$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat'
& $ncu --query-metrics --query-metrics-mode base | Select-String -Pattern 'sm__cycles_active|sm__cycles_elapsed|sm__ctas_launched|sm__throughput|smsp__cycles_active'
exit $LASTEXITCODE
