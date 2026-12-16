"""Export simulation spans, causal traces and concurrency counters to Perfetto / Chrome Trace JSON."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction
from pathlib import Path

from infragym.core.events import Record, Span, time


def _parse_activity(activity_id: str) -> tuple[str, str, str]:
    parts = activity_id.split(":")
    if len(parts) >= 3 and all(parts[:3]):
        return parts[0], parts[1], parts[2]
    return activity_id, activity_id, "activity"


def _to_us(ns: int | Fraction) -> float:
    return float(time(ns)) / 1000.0


def _ns_str(ns: int | Fraction) -> str:
    value = time(ns)
    return str(value.numerator) if value.denominator == 1 else str(value)


def export_perfetto_trace(
    spans: Iterable[Span],
    scopes: Mapping[str, str] | None = None,
    *,
    trace_records: Iterable[Record] = (),
    progress: Mapping[Fraction, Mapping[str, tuple[Fraction, Fraction]]] | None = None,
) -> dict:
    """Convert completed spans and optional kernel trace records into Chrome / Perfetto JSON.

    Timestamps (`ts`, `dur`) follow Chrome Trace Event Format in microseconds (float us
    preserves nanosecond precision in Perfetto UI), with exact nanosecond strings in `args`.
    """
    span_list = list(spans)
    scope_map = dict(scopes or {})

    pid_by_scope: dict[str, int] = {}
    tid_by_lane: dict[tuple[int, str, str], int] = {}
    events: list[dict] = []

    def get_pid(scope_name: str) -> int:
        if scope_name not in pid_by_scope:
            pid = len(pid_by_scope) + 1
            pid_by_scope[scope_name] = pid
            events.append(
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": pid,
                    "args": {"name": scope_name},
                }
            )
            events.append(
                {
                    "name": "process_sort_index",
                    "ph": "M",
                    "pid": pid,
                    "args": {"sort_index": pid},
                }
            )
        return pid_by_scope[scope_name]

    def get_tid(pid: int, actor: str, stage: str) -> int:
        key = (pid, actor, stage)
        if key not in tid_by_lane:
            tid = sum(1 for k in tid_by_lane if k[0] == pid) + 1
            tid_by_lane[key] = tid
            events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "args": {"name": f"{actor} · {stage}"},
                }
            )
        return tid_by_lane[key]

    span_loc: dict[str, tuple[int, int, Span]] = {}
    boundaries_by_scope: dict[str, list[tuple[Fraction, int]]] = defaultdict(list)

    for span in sorted(span_list, key=lambda s: (time(s.start), time(s.end), s.activity_id)):
        actor, job, stage = _parse_activity(span.activity_id)
        scope_name = scope_map.get(actor, actor)
        pid = get_pid(scope_name)
        tid = get_tid(pid, actor, stage)
        start, end = time(span.start), time(span.end)
        dur = end - start
        span_loc[span.activity_id] = (pid, tid, span)
        events.append(
            {
                "name": f"{job} [{stage}]" if job != actor else span.activity_id,
                "cat": stage,
                "ph": "X",
                "ts": _to_us(start),
                "dur": _to_us(dur),
                "pid": pid,
                "tid": tid,
                "args": {
                    "activity_id": span.activity_id,
                    "actor": actor,
                    "job": job,
                    "stage": stage,
                    "scope": scope_name,
                    "start_ns": _ns_str(start),
                    "end_ns": _ns_str(end),
                    "duration_ns": _ns_str(dur),
                    "outcome": span.outcome,
                },
            }
        )
        if end > start:
            boundaries_by_scope[scope_name].append((start, 1))
            boundaries_by_scope[scope_name].append((end, -1))

    # Per-scope active concurrency counter tracks (ph="C").
    for scope_name, deltas in sorted(boundaries_by_scope.items()):
        pid = get_pid(scope_name)
        by_time: dict[Fraction, int] = defaultdict(int)
        for at, delta in deltas:
            by_time[at] += delta
        active = 0
        for at in sorted(by_time):
            active += by_time[at]
            events.append(
                {
                    "name": "active_spans",
                    "cat": "concurrency",
                    "ph": "C",
                    "ts": _to_us(at),
                    "pid": pid,
                    "args": {"count": active},
                }
            )

    # Optional kernel progress counter (active flow count over time).
    if progress:
        events.append(
            {
                "name": "process_name",
                "ph": "M",
                "pid": 0,
                "args": {"name": "Kernel Flows"},
            }
        )
        for at in sorted(progress):
            active_flows = progress[at]
            events.append(
                {
                    "name": "active_flows",
                    "cat": "flow",
                    "ph": "C",
                    "ts": _to_us(at),
                    "pid": 0,
                    "args": {
                        "count": len(active_flows),
                    },
                }
            )

    # Causal flow arrows from kernel trace records (Span -> Intent -> Span / Visibility).
    records = list(trace_records)
    if records:
        by_id = {rec.event_id: rec for rec in records}
        flow_id = 0
        for rec in records:
            if rec.label == "Visibility":
                actor_name, ref, ver = rec.subject
                scope_name = scope_map.get(actor_name, actor_name)
                pid = get_pid(scope_name)
                tid = get_tid(pid, actor_name, "visibility")
                events.append(
                    {
                        "name": f"visible:{ref.pool}[{ref.slot}]v{ver}",
                        "cat": "visibility",
                        "ph": "i",
                        "s": "t",
                        "ts": _to_us(rec.time_bounds[1]),
                        "pid": pid,
                        "tid": tid,
                        "args": {"pool": ref.pool, "slot": ref.slot, "version": ver},
                    }
                )
            elif rec.label == "Span" and rec.subject in span_loc:
                dst_pid, dst_tid, dst_span = span_loc[rec.subject]
                for intent_id in rec.cause_ids:
                    intent = by_id.get(intent_id)
                    if intent is None:
                        continue
                    for cause_id in intent.cause_ids:
                        src_rec = by_id.get(cause_id)
                        if src_rec is None:
                            continue
                        if src_rec.label == "Span" and src_rec.subject in span_loc:
                            src_pid, src_tid, src_span = span_loc[src_rec.subject]
                            flow_id += 1
                            events.append(
                                {
                                    "name": "causal_dep",
                                    "cat": "causal",
                                    "ph": "s",
                                    "id": flow_id,
                                    "ts": _to_us(src_span.end),
                                    "pid": src_pid,
                                    "tid": src_tid,
                                }
                            )
                            events.append(
                                {
                                    "name": "causal_dep",
                                    "cat": "causal",
                                    "ph": "f",
                                    "bp": "e",
                                    "id": flow_id,
                                    "ts": _to_us(dst_span.start),
                                    "pid": dst_pid,
                                    "tid": dst_tid,
                                }
                            )

    return {"displayTimeUnit": "ns", "traceEvents": events}


def write_perfetto_trace(
    path: str | Path,
    spans: Iterable[Span],
    scopes: Mapping[str, str] | None = None,
    *,
    trace_records: Iterable[Record] = (),
    progress: Mapping[Fraction, Mapping[str, tuple[Fraction, Fraction]]] | None = None,
) -> Path:
    """Serialize Perfetto / Chrome Trace JSON to disk."""
    target = Path(path)
    payload = export_perfetto_trace(spans, scopes, trace_records=trace_records, progress=progress)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
