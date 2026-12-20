"""Record synchronized CUDA steps to test CPU/GPU trace clock alignment.

Each marked CPU interval starts before a CUDA elementwise operation and ends
after cudaDeviceSynchronize. The interval should contain its GPU work when both
trace clocks are aligned. The synthetic allocation has no model or user data.
"""

import time
import sys
import torch

data = torch.ones((1024, 1024), device="cuda")
torch.cuda.synchronize()
for _ in range(10):
    data.add_(1)
torch.cuda.synchronize()


def run_steps(make_range):
    for i in range(15):
        time.sleep(0.1)
        with make_range(f"clock_check_{i:02d}"):
            data.add_(1)
            torch.cuda.synchronize()


if "--nsys" in sys.argv:
    run_steps(torch.cuda.nvtx.range)
else:
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        run_steps(torch.profiler.record_function)
    profile.export_chrome_trace("/opt/qwen4/work/infrarig-clock-probe.json")
