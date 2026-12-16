"""Half-open interval unions for declared stages, globally or per scope."""

from collections.abc import Iterable, Mapping, Sequence

from infrarig.core.events import Span, time

_STAGES = ("prepare", "transfer", "compute")


def _names(values):
    if (
        isinstance(values, str)
        or not isinstance(values, Sequence)
        or not values
        or any(not isinstance(s, str) or not s.strip() or ":" in s for s in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("expected distinct nonempty stage names without ':'")
    return tuple(values)


def _selection(stages, overlap):
    if overlap is None:
        return _STAGES if stages is None else _names(stages), {"transfer": 0, "compute": 1}
    if isinstance(overlap, str) or not isinstance(overlap, Sequence) or len(overlap) != 2:
        raise ValueError("overlap requires two groups of stages")
    left, right = (_names([s] if isinstance(s, str) else s) for s in overlap)
    if not set(left).isdisjoint(right):
        raise ValueError("overlap stage groups must be disjoint")
    sides = {**dict.fromkeys(left, 0), **dict.fromkeys(right, 1)}
    if stages is None:
        stages = tuple(dict.fromkeys((*_STAGES, *sides)))
    else:
        stages = _names(stages)
        if not sides.keys() <= set(stages):
            raise ValueError("overlap groups must refer to selected stages")
    return stages, sides


def _selected(spans, stages):
    selected = set(stages)
    for span in spans:
        parts = span.activity_id.split(":")
        if len(parts) in (3, 4) and all(parts) and parts[2] in selected:
            yield parts[0], parts[1], parts[2], span


def summarize(spans: Iterable[Span], *, stages=None, overlap=None) -> dict:
    """Summarize all selected `actor:job_id:stage[:segment]` spans in exact ns.

    This measures concurrency across the entire input, including different
    devices. Use summarize_by_scope for local overlap. The default stages
    are prepare, transfer and compute. The default overlap is transfer
    intersected with compute (zero when either stage is not selected).
    Pass two names or groups, e.g. overlap=(("dispatch", "combine"), "gemm"),
    to intersect the two unions. With no explicit stages, custom overlap
    names are also selected. Unselected stages are ignored.

    External traces may reuse activity IDs with different bounds. The kernel
    needs distinct IDs, so give each layer or chunk a unique segment suffix.
    Intervals are half-open.

    `segments[job][stage]` always contains a sorted tuple of intervals.
    `jobs[job][stage]` retains a single pair for one interval and uses a list
    of pairs for repeated stages. Neither representation fills idle gaps.
    """
    stages, sides = _selection(stages, overlap)
    return _summary(_selected(spans, stages), stages, sides)


def summarize_by_scope(
    spans: Iterable[Span], scopes: Mapping[str, str], *, stages=None, overlap=None
) -> dict[str, dict]:
    """Return a separate summary for every scope in an actor-to-scope mapping.

    Actors sharing a device can share a scope. Every selected span must have
    a declared scope. Idle scopes retain zeros. Stage selection and overlap
    have the same meaning as in summarize().
    """
    stages, sides = _selection(stages, overlap)
    if not isinstance(scopes, Mapping) or any(
        not isinstance(name, str) or not name.strip() for name in scopes.values()
    ):
        raise ValueError("expected an actor-to-scope mapping with nonempty scope names")
    groups = {name: [] for name in scopes.values()}
    for row in _selected(spans, stages):
        actor = row[0]
        if actor not in scopes:
            raise ValueError(f"missing scope for actor {actor!r}")
        groups[scopes[actor]].append(row)
    return {name: _summary(rows, stages, sides) for name, rows in groups.items()}


def _summary(rows, stages, sides):
    grouped = {}
    seen = set()
    totals = dict.fromkeys(stages, 0)
    boundaries = []
    for _, job, stage, span in rows:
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

    # Count each active interval once, regardless of concurrency. Only the
    # stage being updated needs a busy-time update at a boundary.
    active = dict.fromkeys(stages, 0)
    busy = dict.fromkeys(stages, 0)
    last = {}
    active_per_side = [0, 0]
    previous = overlap = 0
    for at, stage, delta in sorted(boundaries):
        if all(active_per_side):
            overlap += at - previous
        if stage in sides:
            active_per_side[sides[stage]] += delta
        if active[stage]:
            busy[stage] += at - last[stage]
        active[stage] += delta
        last[stage] = at
        previous = at

    segments = {}
    jobs = {}
    for job, per_stage in grouped.items():
        segments[job] = {}
        jobs[job] = {}
        for stage, intervals in per_stage.items():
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
