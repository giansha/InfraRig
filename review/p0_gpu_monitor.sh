#!/bin/bash
set -eu
budget="${1:-8192}"
case "$budget" in 4096|8192) ;; *) exit 1 ;; esac
exec nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv -l 1 > "/opt/qwen4/work/infrarig-p0-2a/gpu-$budget.csv"
