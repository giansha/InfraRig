"""Compare scheduler and recorded GPU intervals in isolated PyTorch traces.

Mathematical Model:
    For each prefill annotation P, intersect P with the union of captured
    kernel/copy/set intervals G. Report |P intersect G| and |P minus G|;
    report the same decomposition for the preceding scheduler get window.
    Synchronization API durations are measured within P and decomposed by G.
Reference(s): review/nsys_prefill_summary.py for interval union and overlap;
    review/profile_trace_summary.py for CUDA correlation checks.
Applicability: Single serving scheduler process and single GPU. Units are
    milliseconds after converting Torch trace timestamps in microseconds.
Simplifications & Omissions:
    An uncovered interval does not imply GPU idleness, host execution, or an
    exposed critical-path delay. Instrumentation affects these traces. The
    script checks CUDA runtime/driver pairing within one host process only.
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from .nsys_prefill_summary import merge, overlap


def bounds(event):
    return event["ts"], event["ts"] + event["dur"]


def coverage(event, union=None):
    start, end = bounds(event)
    if union is None:
        return {"wall_ms": round((end - start) / 1000, 6)}
    recorded = overlap(union, start, end)
    return {
        "wall_ms": round((end - start) / 1000, 6),
        "recorded_gpu_union_ms": round(recorded / 1000, 6),
        "without_recorded_gpu_ms": round((end - start - recorded) / 1000, 6),
    }


def summarize(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    prefill = sorted(
        (
            e
            for e in events
            if e.get("cat") == "user_annotation"
            and e["name"] == "sglang.vlm.language_model_prefill"
            and "dur" in e
        ),
        key=lambda e: e["ts"],
    )
    hosts = {(e["pid"], e["tid"]) for e in prefill}
    if len(hosts) != 1:
        raise ValueError("expected prefill scopes from one scheduler thread")
    host, thread = hosts.pop()
    annotations = [
        e
        for e in events
        if e.get("cat") == "user_annotation"
        and e.get("pid") == host
        and e.get("tid") == thread
        and "dur" in e
    ]
    gets = sorted(
        (e for e in annotations if e["name"] == "scheduler.get_next_batch_to_run"),
        key=lambda e: e["ts"] + e["dur"],
    )
    get_end = [bounds(e)[1] for e in gets]
    gpu = [
        e for e in events if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"} and "dur" in e
    ]
    if len({e["pid"] for e in gpu}) != 1:
        raise ValueError("expected captured activities from one GPU")
    calls = defaultdict(list)
    syncs = []
    for e in events:
        if e.get("cat") not in {"cuda_runtime", "cuda_driver"} or "dur" not in e:
            continue
        if e.get("pid") != host:
            raise ValueError("multiple CUDA host processes in trace")
        if (correlation := e.get("args", {}).get("correlation")) is not None:
            calls[correlation].append(e)
        if e["tid"] == thread and "Synchronize" in e["name"]:
            syncs.append(e)
    comparison = {"kernel_events": 0, "matched_by_correlation": 0, "host_after_kernel_end": 0}
    for e in gpu:
        if e["cat"] != "kernel":
            continue
        comparison["kernel_events"] += 1
        if related := calls.get(e.get("args", {}).get("correlation")):
            comparison["matched_by_correlation"] += 1
            comparison["host_after_kernel_end"] += all(
                c["ts"] > e["ts"] + e["dur"] for c in related
            )
    passed = bool(comparison["matched_by_correlation"]) and not comparison["host_after_kernel_end"]
    union = merge(bounds(e) for e in gpu) if passed else None
    windows = []
    for e in prefill:
        lo, hi = bounds(e)
        index = bisect_right(get_end, lo) - 1
        local_sync = [s for s in syncs if lo <= s["ts"] and s["ts"] + s["dur"] <= hi]
        sync_union = merge(bounds(s) for s in local_sync)
        sync_time = sum(end - start for start, end in sync_union)
        sync_uncovered = (
            sync_time - sum(overlap(union, start, end) for start, end in sync_union)
            if union is not None
            else None
        )
        windows.append(
            {
                "prefill": coverage(e, union),
                "preceding_scheduler_get": coverage(gets[index], union) if index >= 0 else None,
                "sync_calls_in_prefill": len(local_sync),
                "sync_api_union_ms": round(sync_time / 1000, 6),
                "sync_api_without_recorded_gpu_ms": (
                    round(sync_uncovered / 1000, 6) if sync_uncovered is not None else None
                ),
            }
        )
    return {
        "capture": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "clock_check": comparison,
        "cross_domain_order_check_passed": passed,
        "prefill_scopes": len(prefill),
        "median_prefill_ms": median(w["prefill"]["wall_ms"] for w in windows),
        "windows": windows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.traces], indent=2))
