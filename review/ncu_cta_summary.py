"""Extract staged-kernel counters from raw Windows NCU CSV captures.

The raw files contain process and host information and remain outside Git.
Each output record identifies the kernel template and grid, reports all samples
and records the raw SHA-256. NCU replays kernels and the reported durations
are not standalone serving timings.
"""

import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "issue_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "eligible_warp": "smsp__warps_eligible.avg.per_cycle_active",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "instructions": "smsp__inst_executed.sum",
    "shared_load_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
}
PLACEMENT_METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "cta_min": "sm__ctas_launched.min",
    "cta_max": "sm__ctas_launched.max",
    "cta_total": "sm__ctas_launched.sum",
    "active_cycles_sum": "sm__cycles_active.sum",
    "active_cycles_min": "sm__cycles_active.min",
    "active_cycles_max": "sm__cycles_active.max",
    "active_cycles_avg": "sm__cycles_active.avg",
    "elapsed_cycles_avg": "sm__cycles_elapsed.avg",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
}


def summarize(paths, metrics=METRICS):
    samples = {}
    hashes = {}
    for path in map(Path, paths):
        data = path.read_bytes()
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        lines = data.decode(encoding).splitlines()
        if any("==ERROR==" in line for line in lines):
            raise ValueError(f"profiler error in {path}")
        header = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
        rows = list(csv.DictReader(lines[header:]))[1:]
        seen = set()
        for row in rows:
            match = re.search(r"staged<(\d+),\s*(\d+)>", row["Kernel Name"])
            if not match:
                raise ValueError("unexpected kernel")
            tile, ahead = map(int, match.groups())
            grid = int(row["Grid Size"].strip("()").split(",")[0])
            key = f"m{tile}_ahead{ahead}_grid{grid}"
            if key in seen:
                raise ValueError(f"duplicate kernel configuration in {path}")
            seen.add(key)
            record = {label: float(row[name].replace(",", "")) for label, name in metrics.items()}
            samples.setdefault(key, []).append(record)
    out = {}
    for key, records in sorted(samples.items()):
        if len(records) != len(paths):
            raise ValueError(f"missing samples for {key}")
        out[key] = {
            label: {
                "median": statistics.median(record[label] for record in records),
                "samples": [record[label] for record in records],
            }
            for label in metrics
        }
    return {"source_sha256": hashes, "evidence": "NCU replay", "configurations": out}


if __name__ == "__main__":
    is_placement = "--placement" in sys.argv[1:]
    inputs = [arg for arg in sys.argv[1:] if arg != "--placement"]
    print(
        json.dumps(
            summarize(inputs, PLACEMENT_METRICS if is_placement else METRICS),
            indent=2,
            sort_keys=True,
        )
    )
