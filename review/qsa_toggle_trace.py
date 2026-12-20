"""Summarize the two QSA length-tensor NVTX scopes in a same-process trace.

CUDA calls must be nested on the same thread. Kernel and memcpy events are
associated by process identity and CUPTI correlation ID. The output preserves
counts and durations; it does not interpret asynchronous calls as serialized
costs or establish numerical correctness.
"""

import bisect
import hashlib
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as c:
        ranges = c.execute(
            "SELECT start,end,globalTid,text FROM NVTX_EVENTS "
            "WHERE text IN ('infrarig.qsa.baseline','infrarig.qsa.candidate') "
            "AND end IS NOT NULL ORDER BY start"
        ).fetchall()
        if not ranges:
            raise ValueError("trace lacks QSA NVTX ranges")
        runtimes = defaultdict(list)
        for a, b, tid, corr, name in c.execute(
            "SELECT r.start,r.end,r.globalTid,r.correlationId,s.value "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId"
        ):
            runtimes[tid].append((a, b, corr, name))
        for items in runtimes.values():
            items.sort()
        starts = {tid: [r[0] for r in rows] for tid, rows in runtimes.items()}
        kernels = defaultdict(list)
        for pid, corr, a, b, name in c.execute(
            "SELECT k.globalPid,k.correlationId,k.start,k.end,s.value "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName"
        ):
            kernels[(pid, corr)].append((a, b, name))
        copies = defaultdict(list)
        for pid, corr, size in c.execute(
            "SELECT globalPid,correlationId,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ):
            copies[(pid, corr)].append(size)
        output = {}
        for mode in ("baseline", "candidate"):
            selected = [r for r in ranges if r[3] == "infrarig.qsa." + mode]
            durations = []
            calls = defaultdict(list)
            device_kernels = Counter()
            kernel_ns = 0
            copy_sizes = []
            for a, b, tid, _ in selected:
                durations.append(b - a)
                seq = runtimes[tid]
                index = bisect.bisect_left(starts[tid], a)
                while index < len(seq) and seq[index][0] < b:
                    start, end, corr, name = seq[index]
                    index += 1
                    if end > b:
                        continue
                    calls[name].append(end - start)
                    key = (tid & -16777216, corr)
                    for kstart, kend, kname in kernels.get(key, ()):
                        device_kernels[kname] += 1
                        kernel_ns += kend - kstart
                    copy_sizes.extend(copies.get(key, ()))
            if not durations:
                raise ValueError(f"missing {mode} scopes")
            output[mode] = {
                "ranges": len(durations),
                "range_median_ms": statistics.median(durations) / 1e6,
                "range_total_ms": sum(durations) / 1e6,
                "cuda_calls": {
                    name: {
                        "count": len(samples),
                        "total_ms": sum(samples) / 1e6,
                        "max_ms": max(samples) / 1e6,
                        "over_1ms": sum(x > 1_000_000 for x in samples),
                    }
                    for name, samples in sorted(calls.items())
                },
                "device_kernel_names": dict(device_kernels),
                "device_kernel_total_ms": kernel_ns / 1e6,
                "memcpy_size_histogram": {
                    str(size): count for size, count in sorted(Counter(copy_sizes).items())
                },
            }
    return {"sqlite_sha256": digest.hexdigest(), "modes": output}


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2, sort_keys=True))
