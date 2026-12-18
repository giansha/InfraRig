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


def summarize(spans: Iterable[Span], *, stages=None, overlap=None, physical=False) -> dict:
    """Measure global active unions and cross-stage overlap over half-open execution spans.

    Mathematical Model:
        Given completed spans ``I_k = [s_k, e_k)`` matching ``actor:job_id:stage[:segment]``
        and stage selection ``S``, let ``I_c`` denote intervals tagged with stage ``c in S``.
        The sweep-line computes exact rational/integer nanosecond measures:

            sum_ns[c]  = sum_{[s, e) in I_c} (e - s)
            busy_ns[c] = measure( union_{[s, e) in I_c} [s, e) )
            overlap_ns = measure( (union_{c in L} union I_c) ∩ (union_{c in R} union I_c) )

        where ``L, R`` default to ``{"transfer"}`` and ``{"compute"}`` (or caller-supplied
        disjoint ``overlap`` stage groups). ``segments`` and ``jobs`` preserve unmerged raw
        half-open intervals per job and stage.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §6 (half-open spans) and ``MODEL_LIBRARY.md``;
        standard sweep-line interval union measure (Klee's measure problem in 1D).

    Applicability:
        Set physical=True to include elapsed STOPPED and DRAINED spans in occupancy.
        Use ``summarize_by_scope()`` when multiple
        devices run in parallel so cross-device concurrency is not conflated with single-device
        compute/transfer overlap.

    Simplifications & Omissions:
        - Zero-length spans (``s_k == e_k``) are retained in ``segments``/``jobs`` but contribute
          ``0`` to ``busy_ns``, ``sum_ns``, and ``overlap_ns``.
        - Temporal union treats partial bandwidth/compute utilization identically to full hardware
          saturation whenever an activity interval is open.
    """
    stages, sides = _selection(stages, overlap)
    return _summary(_selected(spans, stages), stages, sides, physical)


def summarize_by_scope(
    spans: Iterable[Span], scopes: Mapping[str, str], *, stages=None, overlap=None, physical=False
) -> dict[str, dict]:
    """Partition spans by actor-to-scope mapping and apply ``summarize()`` per physical scope.

    Mathematical Model:
        For each declared scope ``g``, filters spans to ``{span : actor(span) in scopes^-1(g)}``
        and evaluates the identical 1D interval union and intersection measures (``sum_ns``,
        ``busy_ns``, ``overlap_ns``) locally within ``g``.

    Reference(s):
        InfraRig ``INFERENCE_SIMULATION_PRINCIPLES.md`` and ``MODEL_LIBRARY.md`` (scoped
        device attribution).

    Applicability:
        Multi-GPU, multi-node, or multi-engine traces where actors co-located on one device share
        a scope name while distinct devices remain separated.

    Simplifications & Omissions:
        - Assumes each actor belongs statically to a single scope; dynamic actor migration across
          devices cannot be split inside one actor name.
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
    return {name: _summary(rows, stages, sides, physical) for name, rows in groups.items()}


def _summary(rows, stages, sides, physical):
    grouped = {}
    seen = set()
    totals = dict.fromkeys(stages, 0)
    boundaries = []
    for _, job, stage, span in rows:
        if span.outcome != "COMPLETED" and not (
            physical and span.outcome in ("STOPPED", "DRAINED")
        ):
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
