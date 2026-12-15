"""Simulation trace analysis for prepare, transfer and compute pipelines."""

from collections.abc import Iterable

from infragym.core.events import Span, time

_STAGES = ("prepare", "transfer", "compute")


def summarize(spans: Iterable[Span]) -> dict:
    """Summarize completed `actor:job_id:stage[:segment]` spans in exact ns.

    External traces may reuse activity IDs with different bounds. The kernel
    needs distinct IDs, so give each layer or chunk a unique segment suffix.
    Unknown stages are ignored. Intervals are half-open.

    `segments[job][stage]` always contains a sorted tuple of intervals.
    `jobs[job][stage]` retains a single pair for one interval and uses a list
    of pairs for repeated stages. Neither representation fills idle gaps.
    """
    grouped = {}
    seen = set()
    totals = dict.fromkeys(_STAGES, 0)
    boundaries = []
    for span in spans:
        parts = span.activity_id.split(":")
        if len(parts) not in (3, 4) or not all(parts) or parts[2] not in _STAGES:
            continue
        job, stage = parts[1:3]
        if span.outcome != "COMPLETED":
            raise ValueError(f"{span.activity_id} ended with {span.outcome}")
        start, end = time(span.start), time(span.end)
        if end < start:
            raise ValueError(f"{span.activity_id} ends before it starts")
        key = (span.activity_id, start, end)
        if key in seen:
            raise ValueError(f"duplicate span {span.activity_id} [{start}, {end})")
        seen.add(key)
        grouped.setdefault(job, {}).setdefault(stage, []).append((start, end))
        totals[stage] += end - start
        if start != end:
            boundaries.append((start, stage, 1))
            boundaries.append((end, stage, -1))

    # Between consecutive boundaries, each stage is either busy or idle,
    # regardless of how many jobs are running on that stage.
    active = dict.fromkeys(_STAGES, 0)
    busy = dict.fromkeys(_STAGES, 0)
    previous = overlap = 0
    for at, stage, delta in sorted(boundaries):
        duration = at - previous
        for name in _STAGES:
            if active[name]:
                busy[name] += duration
        if active["transfer"] and active["compute"]:
            overlap += duration
        active[stage] += delta
        previous = at

    segments = {}
    jobs = {}
    for job, stages in grouped.items():
        segments[job] = {}
        jobs[job] = {}
        for stage, intervals in stages.items():
            intervals.sort()
            segments[job][stage] = tuple(intervals)
            jobs[job][stage] = intervals[0] if len(intervals) == 1 else intervals

    return {
        "busy_ns": busy,
        "sum_ns": totals,
        "overlap_ns": overlap,
        "jobs": jobs,
        "segments": segments,
    }
