"""Aggregate repeated 19-round warm CTA graph timings and clock brackets."""

import hashlib
import json
import statistics
import sys
from pathlib import Path

from experiments.grouped.diagnosis import interleaved


def summarize(paths):
    sources, groups = {}, {}
    for path in map(Path, paths):
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for graph, windows in interleaved(path).items():
            warmed = windows[1:]
            groups.setdefault(graph, []).append(
                {
                    "ns": statistics.mean(w["ns"] for w in warmed),
                    "ghz": statistics.mean(w["ghz"] for w in warmed),
                }
            )
    return {
        "source_sha256": sources,
        "binary_sha256": "abe4e848ff855d0b0c31f163748d46e443dfa6099b08f5f8ebaa31dd3e97e98c",
        "method": "mean of two warm-window medians per run, 64 launches per graph",
        "graphs": groups,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1:]), indent=2, sort_keys=True))
