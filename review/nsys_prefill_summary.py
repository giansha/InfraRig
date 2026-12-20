"""Summarize scheduler NVTX ranges and correlated CUPTI activities.

The output is evidence from one trace. CUDA kernel/memcpy/memset coverage
does not measure every possible form of device activity. A lack of recorded
activity does not establish that the GPU was physically idle. SCHED_EVENTS
only covers threads visible to the profiler. The analysis never uses a
missing activity as proof of a causal bottleneck.
"""

import argparse
import hashlib
import json
import sqlite3
from bisect import bisect_left
from pathlib import Path


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def overlap(intervals, start, end):
    return sum(max(0, min(end, y) - max(start, x)) for x, y in intervals if x < end and y > start)


def summary(path, separation_ms=500):
    path = Path(path)
    source_sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            source_sha.update(block)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as c:
        sql = """SELECT n.start,n.end,n.globalTid
                 FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
                 WHERE COALESCE(n.text,s.value)=? AND n.end IS NOT NULL ORDER BY n.start"""
        gets = c.execute(sql, ("scheduler.get_next_batch_to_run",)).fetchall()
        runs = c.execute(sql, ("scheduler.run_batch",)).fetchall()
        if not gets or not runs or len({x[2] for x in runs}) != 1:
            raise ValueError("missing or ambiguous scheduler ranges")
        tid = runs[0][2]
        gstarts = [g[0] for g in gets]
        gpu = merge(
            c.execute(
                "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL "
                "UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET"
            ).fetchall()
        )
        correlation = c.execute(
            "SELECT count(*),sum(k.start<r.start),sum(k.start<r.end) "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
            "ON k.correlationId=r.correlationId AND (r.globalTid & -16777216)=k.globalPid"
        ).fetchone()
        tables = {x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        on_cpu = None
        if "SCHED_EVENTS" in tables:
            events = c.execute(
                "SELECT start,isSchedIn FROM SCHED_EVENTS WHERE globalTid=? ORDER BY start", (tid,)
            ).fetchall()
            intervals, begin = [], None
            for stamp, is_in in events:
                if is_in:
                    begin = stamp
                elif begin is not None:
                    intervals.append((begin, stamp))
                    begin = None
            on_cpu = merge(intervals)
        values, group, previous_end = [], 0, None
        for a, b, _ in runs:
            if previous_end is not None and a - previous_end > separation_ms * 1_000_000:
                group += 1
            previous_end = b
            idx = bisect_left(gstarts, a) - 1
            if idx < 0:
                raise ValueError("run has no earlier get_next_batch range")
            ga, gb, gt = gets[idx]
            if gt != tid or gb > a:
                raise ValueError("scheduler range order mismatch")
            syncs = c.execute(
                "SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id "
                "WHERE r.globalTid=? AND r.start>=? AND r.end<=? "
                "AND s.value LIKE '%StreamSynchronize%' ORDER BY r.end-r.start DESC",
                (tid, a, b),
            ).fetchall()
            item = {
                "request_group": group,
                "get_ms": (gb - ga) / 1e6,
                "get_without_recorded_gpu_ms": (gb - ga - overlap(gpu, ga, gb)) / 1e6,
                "run_ms": (b - a) / 1e6,
                "run_without_recorded_gpu_ms": (b - a - overlap(gpu, a, b)) / 1e6,
                "run_on_cpu_ms": overlap(on_cpu, a, b) / 1e6 if on_cpu is not None else None,
                "stream_sync_count": len(syncs),
                "stream_sync_total_ms": sum(sb - sa for sa, sb in syncs) / 1e6,
            }
            if syncs:
                sa, sb = syncs[0]
                item["longest_sync_ms"] = (sb - sa) / 1e6
                item["sync_without_recorded_gpu_ms"] = (sb - sa - overlap(gpu, sa, sb)) / 1e6
                item["sync_on_cpu_ms"] = overlap(on_cpu, sa, sb) / 1e6 if on_cpu else None
                if "COMPOSITE_EVENTS" in tables:
                    modules = c.execute(
                        "SELECT mod.value,count(*) FROM COMPOSITE_EVENTS e "
                        "JOIN SAMPLING_CALLCHAINS ch ON ch.id=e.id AND ch.stackDepth=0 "
                        "JOIN StringIds mod ON mod.id=ch.module "
                        "WHERE e.globalTid=? AND e.start BETWEEN ? AND ? "
                        "GROUP BY mod.value ORDER BY count(*) DESC LIMIT 4",
                        (tid, sa, sb),
                    ).fetchall()
                    item["sync_sample_modules"] = [list(row) for row in modules]
            values.append(item)
        return {
            "sqlite_sha256": source_sha.hexdigest(),
            "correlation": {
                "matched": correlation[0],
                "gpu_before_api_entry": correlation[1],
                "gpu_before_api_exit": correlation[2],
            },
            "request_separation_ms": separation_ms,
            "runs": values,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--separation-ms", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(summary(args.sqlite, args.separation_ms), indent=2))
