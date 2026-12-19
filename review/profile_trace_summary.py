"""Summarize SGLang profiler annotations and flag inconsistent CUDA correlations."""
import gzip
import json
import statistics
import sys
from collections import defaultdict

with gzip.open(sys.argv[1], "rt", encoding="utf8") as stream:
    events = json.load(stream)["traceEvents"]

names = {
    "scheduler.get_next_batch_to_run",
    "scheduler.run_batch",
    "scheduler.process_batch_result",
    "sglang.vlm.language_model_prefill",
}
scopes = defaultdict(list)
calls = defaultdict(list)
gpu = []
for event in events:
    category = event.get("cat")
    if category == "user_annotation" and event.get("name") in names:
        scopes[event["name"]].append(round(event["dur"] / 1000, 3))
    elif category == "cuda_runtime":
        calls[event.get("args", {}).get("correlation")].append(event)
    elif category == "kernel":
        gpu.append(event)
matched = impossible = 0
for event in gpu:
    host = calls.get(event.get("args", {}).get("correlation"), ())
    if host:
        matched += 1
        if all(x["ts"] > event["ts"] + event["dur"] for x in host):
            impossible += 1
print(json.dumps({
    "scope_ms": dict(scopes),
    "gpu_kernel_count": len(gpu),
    "matched_correlation": matched,
    "host_after_gpu_end": impossible,
    "median_prefill_ms": statistics.median(scopes["sglang.vlm.language_model_prefill"]),
}, indent=2))
