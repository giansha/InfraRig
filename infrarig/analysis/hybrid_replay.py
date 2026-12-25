"""Chakra-style hybrid trace replay, clock validation, and earliest divergence locator.

Mathematical Model:
    1. **Clock and Causality Validation**:
       For each observed slice ``s_i = (step_i, scope_i, [a_i, b_i), kind_i, h_i)`` with
       integer timestamps in nanoseconds (``h_i`` optional host launch start in ns):

           neg(s_i)       = [ b_i < a_i ]
           non_mono(s_i)  = [ a_i < prev_start(scope_i, kind_i) ]
           cross_dom(s_i) = [ h_i is not None and b_i < h_i ]

       For aggregated summary captures carrying ``clock_check.host_after_kernel_end = c_host``,
       ``c_host`` is added to ``cross_domain_violations``. Validation passes iff
       ``negative_durations + non_monotonic_count + cross_domain_violations == 0``.

    2. **Hybrid Trace Replay (DAG Execution)**:
       Given a validated trace window ``W`` and replacement map ``R``, each slice ``s_i`` maps
       to a Schema v1 ``Model`` DAG node ``v_i`` with exact duration ``d_i in Z>=0 U Q>=0`` (ns):

           d_i = R(s_i)            if key(s_i) in R
               = b_i - a_i         otherwise

       With dependency set ``P_i`` (explicit ``depends_on`` edges or sequential chain by default):

           t_start(v_i) = max_{u in P_i} t_end(u)          if P_i != empty
                        = a_i - min_j a_j                  if P_i == empty and explicit DAG
                        = 0                                if first node in default chain
           t_end(v_i)   = t_start(v_i) + d_i
           total_ns     = max_i t_end(v_i) - min_i t_start(v_i)

       All nodes execute via InfraRig's exact ``Fixed(d_i)`` primitive through either
       ``HeapScheduler`` or ``SimPyScheduler`` with identical observable results.

    3. **Earliest Divergence & Exact Delta Conservation**:
       Observed and simulated slices are aggregated by ``(step_id, scope)`` in ascending
       ``(step_id, min(obs_start, sim_start), scope)`` order. Let ``obs_dur(k)`` and
       ``sim_dur(k)`` be exact nanosecond durations for key ``k``, and define wall totals
       ``W_obs = max(end_obs) - min(start_obs)`` and ``W_sim = max(end_sim) - min(start_sim)``.
       A key ``k`` is flagged as divergent if it is unmatched (missing/extra) or satisfies:

           |sim_dur(k) - obs_dur(k)| > abs_threshold_ns
           AND |sim_dur(k) - obs_dur(k)| / max(|obs_dur(k)|, 1) > rel_threshold

       Partitioning matched keys into service kinds (``gpu_kernel``, ``comm``, ``step``) and
       wait kinds (``host_api``, ``sync``, ``wait``, ``backpressure``), and assigning unmatched
       duration deltas plus overlap/gap residual
       ``(W_sim - sum sim_dur) - (W_obs - sum obs_dur)`` to ``structural_delta_ns`` gives the
       exact conservation identity:

           structural_delta_ns + step_service_delta_ns + exposed_wait_delta_ns == W_sim - W_obs

Reference(s):
    - ASTRA-sim v2.0 ``Workload.cc`` / Chakra Execution Trace (ET) hybrid replay concept
      (mixing locked observed spans with analytical/candidate node replacements).
    - InfraRig ``docs/zh/SIMULATOR_SURVEY.md``, ``docs/zh/ARCHITECTURE_V01.md`` §6 (half-open
      spans and exact rational time), and ``review/p0_trace_windows.py`` (CUDA host/kernel
      cross-domain ordering check).

Applicability:
    Single-process or single-GPU nanosecond trace windows (raw slices or aggregated summary
    JSONs such as ``p0_serving_trace.json``) used for counterfactual duration replacement and
    diagnostic attribution before full analytical modeling.

Simplifications & Omissions:
    - Does not embed cycle-level GPU/CPU simulators or replay dynamic ``.tracez`` instruction
      streams; replaced nodes supply exact ``int``/``Fraction`` nanosecond durations.
    - Non-target slices are locked to their observed durations and do not re-contend on
      hardware flow/pool resources unless modeled via explicit DAG dependency edges.
    - Uncovered gaps between slices are accounted for in ``structural_delta_ns`` rather than
      inferred as idle hardware or specific host overhead.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig.assembly import Binding, ComponentType, Model, Port
from infrarig.core.events import Emit, Finished, Fixed, Message, Span, Start, time
from infrarig.core.schedulers import HeapScheduler, Scheduler, SimPyScheduler

VALID_SLICE_KINDS = frozenset({"gpu_kernel", "host_api", "sync", "comm", "step"})
_SERVICE_KINDS = frozenset({"gpu_kernel", "comm", "step"})
_WAIT_KINDS = frozenset({"host_api", "sync", "wait", "backpressure"})

_TOKEN = Port("token@1", "id", fanin=True)
_EXT_TOKEN = Port("token@1", "id", external=True)
_OUT_TOKEN = Port("token@1", "id", fanout=True)

Number = int | Fraction
ReplacementSpec = Number | Callable[["ObservedSlice"], Number]


def _exact_nonneg_ns(value: Any, label: str) -> Fraction:
    """Validate and coerce an exact nonnegative integer or Fraction duration in ns."""
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{label}: expected exact int or Fraction ns, got {type(value).__name__}")
    frac = Fraction(value)
    if frac < 0:
        raise ValueError(f"{label}: duration must be nonnegative, got {value!r}")
    return frac


def _encode_time_ns(value: Number) -> int | str:
    """Encode an exact nonnegative integer or Fraction time for Schema v1 JSON."""
    frac = _exact_nonneg_ns(value, "time_ns")
    if frac.denominator == 1:
        return int(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _decode_time_ns(value: int | str) -> Fraction:
    """Decode an exact Schema v1 time field back into Fraction."""
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError(f"invalid encoded time_ns: {value!r}")


def _to_us(ns: Number) -> float:
    return float(time(ns)) / 1000.0


def _ns_str(ns: int | Fraction) -> str:
    frac = Fraction(ns)
    return str(frac.numerator) if frac.denominator == 1 else str(frac)


def _ms_to_ns_int(ms: int | float) -> int:
    return round(float(ms) * 1_000_000)


def _sanitize_actor(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw)


def _resolve_scheduler(scheduler: str) -> type[Scheduler]:
    key = scheduler.lower()
    if key == "heap":
        return HeapScheduler
    if key == "simpy":
        return SimPyScheduler
    raise ValueError(f"unsupported scheduler backend {scheduler!r}; expected 'heap' or 'simpy'")


@dataclass(frozen=True)
class ObservedSlice:
    """Single observed execution interval in exact integer nanoseconds."""

    step_id: int
    scope: str
    start_ns: int
    end_ns: int
    kind: str
    host_launch_start_ns: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass(frozen=True)
class TraceWindow:
    """Collection of observed slices with clock-domain and workload metadata."""

    name: str
    slices: tuple[ObservedSlice, ...]
    clock_domain: str = "unified"
    batch_count: int | None = None
    token_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ClockValidationError(ValueError):
    """Raised when an observed trace fails clock monotonicity or causality checks."""

    def __init__(
        self,
        summary: str,
        *,
        violations: int,
        negative_durations: int,
        non_monotonic_count: int,
        cross_domain_violations: int,
        report: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(summary)
        self.summary = summary
        self.violations = violations
        self.negative_durations = negative_durations
        self.non_monotonic_count = non_monotonic_count
        self.cross_domain_violations = cross_domain_violations
        self.report = dict(report or {})


def validate_observed_trace(
    window: TraceWindow,
    *,
    strict: bool = True,
    check_monotonic_per_scope: bool = True,
) -> dict[str, Any]:
    """Validate duration nonnegativity, per-stream monotonicity, and CPU/GPU ordering.

    Mathematical Model:
        Checks every slice for ``end_ns < start_ns`` (negative duration),
        ``start_ns < prev_start_ns`` within the same ``(scope, kind)`` stream when
        ``check_monotonic_per_scope`` is enabled, and
        ``host_launch_start_ns is not None and end_ns < host_launch_start_ns``
        (cross-domain ordering violation). Summary-level
        ``window.metadata["clock_check"]["host_after_kernel_end"]`` counts are folded
        into ``cross_domain_violations``.

    Reference(s):
        ``review/p0_trace_windows.py`` cross-domain CUDA correlation check.

    Applicability:
        Single-host or single-GPU trace windows prior to hybrid replay or divergence analysis.

    Simplifications & Omissions:
        Does not detect clock drift smaller than host-to-kernel-end inversion or validate
        multi-node PTP skew.
    """
    neg_items: list[dict[str, Any]] = []
    non_mono_items: list[dict[str, Any]] = []
    cross_items: list[dict[str, Any]] = []
    last_start: dict[tuple[str, str], int] = {}

    for idx, sl in enumerate(window.slices):
        if sl.end_ns < sl.start_ns:
            neg_items.append(
                {
                    "index": idx,
                    "step_id": sl.step_id,
                    "scope": sl.scope,
                    "kind": sl.kind,
                    "start_ns": sl.start_ns,
                    "end_ns": sl.end_ns,
                    "duration_ns": sl.duration_ns,
                }
            )
        if check_monotonic_per_scope:
            stream_key = (sl.scope, sl.kind)
            prev = last_start.get(stream_key)
            if prev is not None and sl.start_ns < prev:
                non_mono_items.append(
                    {
                        "index": idx,
                        "step_id": sl.step_id,
                        "scope": sl.scope,
                        "kind": sl.kind,
                        "prev_start_ns": prev,
                        "start_ns": sl.start_ns,
                    }
                )
            last_start[stream_key] = sl.start_ns
        if sl.host_launch_start_ns is not None and sl.end_ns < sl.host_launch_start_ns:
            cross_items.append(
                {
                    "index": idx,
                    "step_id": sl.step_id,
                    "scope": sl.scope,
                    "kind": sl.kind,
                    "host_launch_start_ns": sl.host_launch_start_ns,
                    "end_ns": sl.end_ns,
                }
            )

    clock_check = window.metadata.get("clock_check")
    summary_cross = 0
    kernel_events = sum(1 for s in window.slices if s.kind == "gpu_kernel")
    if isinstance(clock_check, Mapping):
        raw_cross = clock_check.get("host_after_kernel_end", 0)
        if type(raw_cross) is int and raw_cross > 0:
            summary_cross = raw_cross
        raw_kernels = clock_check.get("kernel_events")
        if type(raw_kernels) is int and raw_kernels >= 0:
            kernel_events = raw_kernels
    if window.metadata.get("cross_domain_order_check_passed") is False and summary_cross == 0 and not cross_items:
        summary_cross = 1

    neg_count = len(neg_items)
    non_mono_count = len(non_mono_items)
    cross_count = len(cross_items) + summary_cross
    total_violations = neg_count + non_mono_count + cross_count
    passed = total_violations == 0

    summary = (
        f"Trace {window.name!r}: "
        f"{'PASSED' if passed else 'FAILED'} "
        f"(violations={total_violations}, negative_durations={neg_count}, "
        f"non_monotonic_count={non_mono_count}, cross_domain_violations={cross_count}, "
        f"kernel_events={kernel_events})"
    )
    report: dict[str, Any] = {
        "name": window.name,
        "clock_domain": window.clock_domain,
        "passed": passed,
        "slice_count": len(window.slices),
        "kernel_events": kernel_events,
        "violations": total_violations,
        "negative_durations": neg_count,
        "non_monotonic_count": non_mono_count,
        "cross_domain_violations": cross_count,
        "negative_duration_items": neg_items,
        "non_monotonic_items": non_mono_items,
        "cross_domain_items": cross_items,
        "summary": summary,
    }
    if strict and not passed:
        raise ClockValidationError(
            summary,
            violations=total_violations,
            negative_durations=neg_count,
            non_monotonic_count=non_mono_count,
            cross_domain_violations=cross_count,
            report=report,
        )
    return report


def trace_window_from_p0_summary(entry: Mapping[str, Any], name: str | None = None) -> TraceWindow:
    """Convert one capture entry from ``p0_serving_trace.json`` into a ``TraceWindow``."""
    capture_name = name if name is not None else str(entry.get("capture", "p0_summary"))
    clock_check = dict(entry.get("clock_check", {}))
    passed = entry.get("cross_domain_order_check_passed")
    slices: list[ObservedSlice] = []
    cursor_ns = 0
    for step_id, win in enumerate(entry.get("windows", ())):
        prefill = win.get("prefill", {})
        dur_ns = _ms_to_ns_int(prefill["wall_ms"])
        slice_meta: dict[str, Any] = {
            "sync_calls_in_prefill": win.get("sync_calls_in_prefill"),
            "sync_api_union_ms": win.get("sync_api_union_ms"),
            "sync_api_without_recorded_gpu_ms": win.get("sync_api_without_recorded_gpu_ms"),
        }
        if "recorded_gpu_union_ms" in prefill:
            slice_meta["recorded_gpu_union_ms"] = prefill["recorded_gpu_union_ms"]
        if "without_recorded_gpu_ms" in prefill:
            slice_meta["without_recorded_gpu_ms"] = prefill["without_recorded_gpu_ms"]
        slices.append(
            ObservedSlice(
                step_id=step_id,
                scope="prefill",
                start_ns=cursor_ns,
                end_ns=cursor_ns + dur_ns,
                kind="step",
                metadata=slice_meta,
            )
        )
        cursor_ns += dur_ns

    window_meta: dict[str, Any] = {
        "capture": entry.get("capture"),
        "sha256": entry.get("sha256"),
        "clock_check": clock_check,
        "cross_domain_order_check_passed": passed,
        "prefill_scopes": entry.get("prefill_scopes"),
        "median_prefill_ms": entry.get("median_prefill_ms"),
    }
    return TraceWindow(
        name=capture_name,
        slices=tuple(slices),
        clock_domain="unified" if passed is True else "skewed",
        batch_count=entry.get("prefill_scopes"),
        metadata=window_meta,
    )


def validate_p0_trace_json(path: str | Path, *, strict: bool = False) -> dict[str, dict[str, Any]]:
    """Load and validate every capture entry inside a ``p0_serving_trace.json`` file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("expected a JSON array of p0 trace capture summaries")
    results: dict[str, dict[str, Any]] = {}
    for entry in data:
        capture = str(entry.get("capture", "unknown"))
        window = trace_window_from_p0_summary(entry, name=capture)
        report = validate_observed_trace(window, strict=strict)
        results[capture] = {
            **report,
            "window": window,
        }
    return results


def _make_replay_node(is_root: bool):
    def factory(ctx: Binding):
        p = ctx.params
        expected_deps = p.get("expected_deps", 1)
        if type(expected_deps) is not int or expected_deps < (0 if is_root else 1):
            raise ValueError(f"{ctx.actor}: invalid expected_deps {expected_deps!r}")
        duration = _decode_time_ns(p["duration_ns"])
        step_id = p["step_id"]
        kind = p["kind"]
        activity_id = f"{ctx.actor}:{step_id}:{kind}"

        def react(state, event, view):
            arrived, started, finished = state or (0, False, False)
            if isinstance(event, Message):
                if started or finished:
                    return state, ()
                arrived += 1
                ready = arrived >= (1 if is_root else expected_deps)
                if ready:
                    return (arrived, True, False), (Start(activity_id, Fixed(duration)),)
                return (arrived, False, False), ()
            if isinstance(event, Finished):
                if event.activity_id != activity_id or finished:
                    raise ValueError(f"{ctx.actor}: unexpected Finished {event.activity_id!r}")
                return (arrived, True, True), (Emit("done", activity_id),)
            return state, ()

        return react

    return factory


def _make_replay_sink(ctx: Binding):
    expected = ctx.params.get("expected_leaves", 1)
    if type(expected) is not int or expected < 0:
        raise ValueError(f"{ctx.actor}: invalid expected_leaves {expected!r}")

    def react(state, event, view):
        done = dict(state or {})
        if isinstance(event, Message):
            done[event.payload] = view.now
        return done, ()

    return react


def hybrid_replay_registry() -> dict[str, ComponentType]:
    """Explicit Schema v1 component registry for Chakra-style hybrid trace replay."""
    return {
        "replay_root@1": ComponentType(
            factory=_make_replay_node(is_root=True),
            inputs={"trigger": _EXT_TOKEN},
            outputs={"done": _OUT_TOKEN},
            costs=("replay",),
        ),
        "replay_node@1": ComponentType(
            factory=_make_replay_node(is_root=False),
            inputs={"dep": _TOKEN},
            outputs={"done": _OUT_TOKEN},
            costs=("replay",),
        ),
        "replay_sink@1": ComponentType(
            factory=_make_replay_sink,
            inputs={"done": _TOKEN},
            outputs={},
        ),
    }


def _resolve_replacement(
    sl: ObservedSlice,
    replacements: Mapping[str, ReplacementSpec],
) -> tuple[Fraction, str, str | None]:
    """Return ``(duration_ns, source_tag, matched_key)`` for a slice."""
    step_key = f"{sl.step_id}:{sl.scope}"
    if step_key in replacements:
        spec = replacements[step_key]
        raw = spec(sl) if callable(spec) else spec
        return _exact_nonneg_ns(raw, f"replacement[{step_key!r}]"), "replaced", step_key
    if sl.scope in replacements:
        spec = replacements[sl.scope]
        raw = spec(sl) if callable(spec) else spec
        return _exact_nonneg_ns(raw, f"replacement[{sl.scope!r}]"), "replaced", sl.scope
    return _exact_nonneg_ns(sl.duration_ns, f"observed[{step_key!r}]"), "observed", None


def _resolve_dep_index(
    ref: str,
    current_idx: int,
    step_scope_to_idx: Mapping[str, list[int]],
    scope_to_indices: Mapping[str, list[int]],
    actor_to_idx: Mapping[str, int],
) -> int:
    if ref in actor_to_idx:
        return actor_to_idx[ref]
    if ref in step_scope_to_idx:
        matches = step_scope_to_idx[ref]
        prior = [i for i in matches if i < current_idx]
        return prior[-1] if prior else matches[0]
    if ref in scope_to_indices:
        prior = [i for i in scope_to_indices[ref] if i < current_idx]
        if prior:
            return prior[-1]
        return scope_to_indices[ref][0]
    raise ValueError(f"unknown dependency reference {ref!r}")


def run_hybrid_replay(
    window: TraceWindow,
    *,
    replacements: Mapping[str, ReplacementSpec] | None = None,
    scheduler: str = "heap",
    depends_on: Mapping[str, Sequence[str]] | None = None,
    validate: bool = True,
    check_monotonic_per_scope: bool = True,
) -> dict[str, Any]:
    """Compile a trace window and scope replacements to Schema v1 JSON and replay on DES.

    Non-target scopes are locked to their exact observed ``end_ns - start_ns`` durations,
    while scopes matched in ``replacements`` (keyed by ``"{step_id}:{scope}"`` or ``scope``)
    use exact ``int``/``Fraction`` candidate durations or callables.
    """
    sched_cls = _resolve_scheduler(scheduler)
    validation_report = None
    if validate:
        validation_report = validate_observed_trace(
            window, strict=True, check_monotonic_per_scope=check_monotonic_per_scope
        )
    if not window.slices:
        raise ValueError("cannot replay an empty TraceWindow")

    rep_map = dict(replacements or {})
    explicit_deps_map = dict(depends_on or {})
    slices = window.slices
    n = len(slices)

    actors = [f"n{i:04d}_{_sanitize_actor(s.scope)}" for i, s in enumerate(slices)]
    actor_to_idx = {a: i for i, a in enumerate(actors)}
    step_scope_to_idx: dict[str, list[int]] = defaultdict(list)
    scope_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, sl in enumerate(slices):
        step_scope_to_idx[f"{sl.step_id}:{sl.scope}"].append(i)
        scope_to_indices[sl.scope].append(i)

    has_explicit_dag = bool(explicit_deps_map) or any(bool(sl.depends_on) for sl in slices)
    predecessors: list[list[int]] = [[] for _ in range(n)]
    if has_explicit_dag:
        for i, sl in enumerate(slices):
            step_key = f"{sl.step_id}:{sl.scope}"
            refs: list[str] = []
            if sl.depends_on:
                refs.extend(sl.depends_on)
            if step_key in explicit_deps_map:
                refs.extend(explicit_deps_map[step_key])
            elif sl.scope in explicit_deps_map:
                refs.extend(explicit_deps_map[sl.scope])
            seen: set[int] = set()
            for ref in refs:
                dep_idx = _resolve_dep_index(
                    ref, i, step_scope_to_idx, scope_to_indices, actor_to_idx
                )
                if dep_idx == i:
                    raise ValueError(f"self-dependency on node {step_key!r}")
                if dep_idx not in seen:
                    seen.add(dep_idx)
                    predecessors[i].append(dep_idx)
    else:
        for i in range(1, n):
            predecessors[i].append(i - 1)

    successors: list[list[int]] = [[] for _ in range(n)]
    for dst, preds in enumerate(predecessors):
        for src in preds:
            successors[src].append(dst)

    resolved: list[tuple[Fraction, str, str | None]] = [
        _resolve_replacement(sl, rep_map) for sl in slices
    ]
    replaced_keys = sorted({key for _, _, key in resolved if key is not None})

    origin_ns = min(sl.start_ns for sl in slices)
    components: dict[str, dict[str, Any]] = {}
    costs: dict[str, list[str]] = {}
    links: list[list[Any]] = []
    inputs: list[dict[str, Any]] = []
    leaves: list[int] = []

    for i, sl in enumerate(slices):
        actor = actors[i]
        dur, source_tag, _ = resolved[i]
        preds = predecessors[i]
        is_root = len(preds) == 0
        costs[actor] = ["replay"]
        components[actor] = {
            "type": "replay_root@1" if is_root else "replay_node@1",
            "scope": actor,
            "params": {
                "step_id": sl.step_id,
                "logical_scope": sl.scope,
                "kind": sl.kind,
                "duration_ns": _encode_time_ns(dur),
                "source": source_tag,
                "expected_deps": len(preds),
            },
        }
        if is_root:
            at_ns = sl.start_ns - origin_ns if has_explicit_dag else 0
            inputs.append(
                {
                    "at_ns": _encode_time_ns(at_ns),
                    "to": f"{actor}.trigger",
                    "payload": f"{sl.step_id}:{sl.scope}",
                }
            )
        else:
            for src in preds:
                links.append([f"{actors[src]}.done", f"{actor}.dep"])
        if not successors[i]:
            leaves.append(i)

    if not leaves:
        raise ValueError("dependency graph has no terminal node (cycle detected)")

    sink_actor = "sink"
    components[sink_actor] = {
        "type": "replay_sink@1",
        "scope": "sink_scope",
        "params": {"expected_leaves": len(leaves)},
    }
    costs["sink_scope"] = []
    for leaf in leaves:
        links.append([f"{actors[leaf]}.done", f"{sink_actor}.done"])

    document: dict[str, Any] = {
        "version": 1,
        "metadata": {
            "mode": "hybrid_replay",
            "window_name": window.name,
            "clock_domain": window.clock_domain,
            "scheduler_backend": scheduler.lower(),
            "replaced_scopes": replaced_keys,
            "batch_count": window.batch_count,
            "token_count": window.token_count,
        },
        "resources": {},
        "costs": costs,
        "components": components,
        "links": links,
        "inputs": inputs,
    }

    model = Model(document)
    sim = model.build(hybrid_replay_registry(), scheduler=sched_cls)
    result = sim.run()
    if result.reason != "Completed":
        raise RuntimeError(f"hybrid replay did not complete cleanly: {result.reason}")

    span_by_actor: dict[str, Span] = {}
    for sp in result.spans:
        actor_name = sp.activity_id.split(":", 1)[0]
        span_by_actor[actor_name] = sp

    timelines: list[dict[str, Any]] = []
    sim_slices: list[ObservedSlice] = []
    for i, sl in enumerate(slices):
        actor = actors[i]
        sp = span_by_actor[actor]
        dur, source_tag, matched_key = resolved[i]
        timelines.append(
            {
                "actor": actor,
                "step_id": sl.step_id,
                "scope": sl.scope,
                "kind": sl.kind,
                "start_ns": sp.start,
                "end_ns": sp.end,
                "duration_ns": sp.end - sp.start,
                "observed_duration_ns": sl.duration_ns,
                "delta_ns": (sp.end - sp.start) - sl.duration_ns,
                "source": source_tag,
                "matched_replacement": matched_key,
            }
        )
        # Preserve exact integer ns when denominator is 1; otherwise round only inside
        # ObservedSlice metadata while keeping exact Fraction in `exact_*` metadata.
        start_int = int(sp.start) if sp.start.denominator == 1 else int(round(sp.start))
        end_int = int(sp.end) if sp.end.denominator == 1 else int(round(sp.end))
        sim_slices.append(
            ObservedSlice(
                step_id=sl.step_id,
                scope=sl.scope,
                start_ns=start_int,
                end_ns=end_int,
                kind=sl.kind,
                metadata={
                    **sl.metadata,
                    "source": source_tag,
                    "exact_start_ns": _ns_str(sp.start),
                    "exact_end_ns": _ns_str(sp.end),
                    "exact_duration_ns": _ns_str(dur),
                },
                depends_on=sl.depends_on,
            )
        )

    min_start = min(sp.start for sp in result.spans)
    max_end = max(sp.end for sp in result.spans)
    total_ns = max_end - min_start
    sim_window = TraceWindow(
        name=f"{window.name}:sim",
        slices=tuple(sim_slices),
        clock_domain="simulated",
        batch_count=window.batch_count,
        token_count=window.token_count,
        metadata={"model_sha256": model.sha256, "scheduler_backend": scheduler.lower()},
    )
    return {
        "model": document,
        "model_sha256": model.sha256,
        "total_ns": total_ns,
        "timelines": timelines,
        "simulated_window": sim_window,
        "scheduler_backend": scheduler.lower(),
        "replaced_scopes": replaced_keys,
        "clock_validation": validation_report,
        "result": result,
    }


def _classify_scope_kind(scope: str, kind: str) -> str:
    if kind in _WAIT_KINDS:
        return "exposed_wait"
    if kind in _SERVICE_KINDS:
        return "step_service"
    lowered = scope.lower()
    if any(tok in lowered for tok in ("wait", "sync", "backpressure", "host", "stall")):
        return "exposed_wait"
    return "step_service"


def _unpack_slices(
    data: TraceWindow | Sequence[ObservedSlice],
    meta_override: Mapping[str, Any] | None,
) -> tuple[tuple[ObservedSlice, ...], dict[str, Any]]:
    if isinstance(data, TraceWindow):
        meta = dict(data.metadata)
        if data.batch_count is not None:
            meta.setdefault("batch_count", data.batch_count)
        if data.token_count is not None:
            meta.setdefault("token_count", data.token_count)
        if meta_override:
            meta.update(meta_override)
        return data.slices, meta
    return tuple(data), dict(meta_override or {})


def _aggregate_by_step_scope(
    slices: Sequence[ObservedSlice],
) -> dict[tuple[int, str], dict[str, Any]]:
    grouped: dict[tuple[int, str], list[ObservedSlice]] = defaultdict(list)
    for sl in slices:
        grouped[(sl.step_id, sl.scope)].append(sl)
    agg: dict[tuple[int, str], dict[str, Any]] = {}
    for key, items in grouped.items():
        dur_ns = sum((s.duration_ns for s in items), 0)
        start_ns = min(s.start_ns for s in items)
        end_ns = max(s.end_ns for s in items)
        kind = items[0].kind
        agg[key] = {
            "step_id": key[0],
            "scope": key[1],
            "kind": kind,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": dur_ns,
            "count": len(items),
        }
    return agg


def locate_earliest_divergence(
    observed: TraceWindow | Sequence[ObservedSlice],
    simulated: TraceWindow | Sequence[ObservedSlice],
    *,
    rel_threshold: float = 0.05,
    abs_threshold_ns: int = 1_000_000,
    observed_meta: Mapping[str, Any] | None = None,
    simulated_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Align observed vs simulated traces and locate the earliest divergent scope.

    Mathematical Model:
        Aggregates durations by ``(step_id, scope)`` and evaluates all keys in ascending
        ``(step_id, min(obs_start, sim_start), scope)`` order. Flags unmatched keys as
        ``"structural"`` and matched keys satisfying both
        ``|sim - obs| > abs_threshold_ns`` and ``|sim - obs| / max(|obs|, 1) > rel_threshold``.
        Decomposes ``total_delta_ns = W_sim - W_obs`` with exact conservation:

            structural_delta_ns + step_service_delta_ns + exposed_wait_delta_ns == total_delta_ns

        where ``structural_delta_ns`` captures unmatched scopes plus the wall-span vs
        duration-sum residual ``(W_sim - sum sim_dur) - (W_obs - sum obs_dur)``.

    Reference(s):
        InfraRig ``docs/zh/CONTRIBUTING.md`` (decomposed attribution alongside end-to-end
        error) and ``experiments/qwen`` wait-shift diagnostics.

    Applicability:
        Comparing observed traces against simulated or counterfactual traces sharing a
        logical ``(step_id, scope)`` naming scheme.

    Simplifications & Omissions:
        When multiple slices share identical ``(step_id, scope)``, their durations are summed
        before threshold comparison.
    """
    if rel_threshold < 0 or abs_threshold_ns < 0:
        raise ValueError("thresholds must be nonnegative")

    obs_slices, obs_meta = _unpack_slices(observed, observed_meta)
    sim_slices, sim_meta = _unpack_slices(simulated, simulated_meta)

    obs_wall_ns = (
        max(s.end_ns for s in obs_slices) - min(s.start_ns for s in obs_slices)
        if obs_slices
        else 0
    )
    sim_wall_ns = (
        max(s.end_ns for s in sim_slices) - min(s.start_ns for s in sim_slices)
        if sim_slices
        else 0
    )
    obs_sum_ns = sum((s.duration_ns for s in obs_slices), 0)
    sim_sum_ns = sum((s.duration_ns for s in sim_slices), 0)
    total_delta_ns = sim_wall_ns - obs_wall_ns

    obs_agg = _aggregate_by_step_scope(obs_slices)
    sim_agg = _aggregate_by_step_scope(sim_slices)
    obs_steps = {s.step_id for s in obs_slices}
    sim_steps = {s.step_id for s in sim_slices}
    missing_steps = sorted(obs_steps - sim_steps)
    extra_steps = sorted(sim_steps - obs_steps)

    all_keys = sorted(
        set(obs_agg) | set(sim_agg),
        key=lambda k: (
            k[0],
            min(
                obs_agg[k]["start_ns"] if k in obs_agg else sim_agg[k]["start_ns"],
                sim_agg[k]["start_ns"] if k in sim_agg else obs_agg[k]["start_ns"],
            ),
            k[1],
        ),
    )

    structural_raw_ns = 0
    step_service_delta_ns = 0
    exposed_wait_delta_ns = 0
    divergences: list[dict[str, Any]] = []
    missing_scopes: list[tuple[int, str]] = []
    extra_scopes: list[tuple[int, str]] = []

    for key in all_keys:
        o = obs_agg.get(key)
        s = sim_agg.get(key)
        if o is None and s is not None:
            delta_ns = s["duration_ns"]
            structural_raw_ns += delta_ns
            extra_scopes.append(key)
            divergences.append(
                {
                    "step_id": key[0],
                    "scope": key[1],
                    "kind": s["kind"],
                    "divergence_type": "structural",
                    "reason": "extra_in_simulated",
                    "at_ns": s["start_ns"],
                    "observed_ns": 0,
                    "simulated_ns": s["duration_ns"],
                    "delta_ns": delta_ns,
                    "rel_delta": None,
                }
            )
            continue
        if s is None and o is not None:
            delta_ns = -o["duration_ns"]
            structural_raw_ns += delta_ns
            missing_scopes.append(key)
            divergences.append(
                {
                    "step_id": key[0],
                    "scope": key[1],
                    "kind": o["kind"],
                    "divergence_type": "structural",
                    "reason": "missing_in_simulated",
                    "at_ns": o["start_ns"],
                    "observed_ns": o["duration_ns"],
                    "simulated_ns": 0,
                    "delta_ns": delta_ns,
                    "rel_delta": 1.0 if o["duration_ns"] != 0 else 0.0,
                }
            )
            continue
        assert o is not None and s is not None
        delta_ns = s["duration_ns"] - o["duration_ns"]
        category = _classify_scope_kind(key[1], o["kind"])
        if category == "exposed_wait":
            exposed_wait_delta_ns += delta_ns
        else:
            step_service_delta_ns += delta_ns
        abs_delta = abs(delta_ns)
        rel_delta = abs_delta / max(abs(o["duration_ns"]), 1)
        if abs_delta > abs_threshold_ns and rel_delta > rel_threshold:
            divergences.append(
                {
                    "step_id": key[0],
                    "scope": key[1],
                    "kind": o["kind"],
                    "divergence_type": category,
                    "reason": "threshold_exceeded",
                    "at_ns": min(o["start_ns"], s["start_ns"]),
                    "observed_ns": o["duration_ns"],
                    "simulated_ns": s["duration_ns"],
                    "delta_ns": delta_ns,
                    "rel_delta": rel_delta,
                }
            )

    overlap_or_gap_delta_ns = (sim_wall_ns - sim_sum_ns) - (obs_wall_ns - obs_sum_ns)
    structural_delta_ns = structural_raw_ns + overlap_or_gap_delta_ns
    assert structural_delta_ns + step_service_delta_ns + exposed_wait_delta_ns == total_delta_ns

    obs_batch = obs_meta.get("batch_count")
    sim_batch = sim_meta.get("batch_count")
    batch_count_mismatch = (
        obs_batch is not None and sim_batch is not None and obs_batch != sim_batch
    )
    earliest = divergences[0] if divergences else None

    return {
        "observed_total_ns": obs_wall_ns,
        "simulated_total_ns": sim_wall_ns,
        "total_delta_ns": total_delta_ns,
        "structural_delta_ns": structural_delta_ns,
        "step_service_delta_ns": step_service_delta_ns,
        "exposed_wait_delta_ns": exposed_wait_delta_ns,
        "overlap_or_gap_delta_ns": overlap_or_gap_delta_ns,
        "step_count_mismatch": len(obs_steps) != len(sim_steps) or bool(missing_steps or extra_steps),
        "batch_count_mismatch": batch_count_mismatch,
        "observed_step_count": len(obs_steps),
        "simulated_step_count": len(sim_steps),
        "observed_batch_count": obs_batch,
        "simulated_batch_count": sim_batch,
        "missing_steps": missing_steps,
        "extra_steps": extra_steps,
        "missing_scopes": missing_scopes,
        "extra_scopes": extra_scopes,
        "earliest_divergence": earliest,
        "divergences": divergences,
        "rel_threshold": rel_threshold,
        "abs_threshold_ns": abs_threshold_ns,
    }


def to_perfetto_comparison(
    observed: TraceWindow | Sequence[ObservedSlice],
    simulated: TraceWindow | Sequence[ObservedSlice],
    divergence_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit an L1 Perfetto / Chrome Trace JSON comparing observed vs simulated tracks.

    Timestamps (``ts``, ``dur``) are in microseconds with exact nanosecond strings in ``args``.
    Adds a global instant marker event at ``divergence_report["earliest_divergence"]["at_ns"]``
    when present.
    """
    obs_slices, _ = _unpack_slices(observed, None)
    sim_slices, _ = _unpack_slices(simulated, None)
    events: list[dict[str, Any]] = [
        {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "Observed"}},
        {"name": "process_sort_index", "ph": "M", "pid": 1, "args": {"sort_index": 1}},
        {"name": "process_name", "ph": "M", "pid": 2, "args": {"name": "Simulated"}},
        {"name": "process_sort_index", "ph": "M", "pid": 2, "args": {"sort_index": 2}},
    ]

    def emit_track(pid: int, track_label: str, slices: Sequence[ObservedSlice]) -> None:
        tids: dict[tuple[str, str], int] = {}
        for sl in sorted(slices, key=lambda x: (x.start_ns, x.end_ns, x.step_id, x.scope)):
            lane = (sl.scope, sl.kind)
            if lane not in tids:
                tid = len(tids) + 1
                tids[lane] = tid
                events.append(
                    {
                        "name": "thread_name",
                        "ph": "M",
                        "pid": pid,
                        "tid": tid,
                        "args": {"name": f"{sl.scope} · {sl.kind}"},
                    }
                )
            tid = tids[lane]
            dur_ns = sl.end_ns - sl.start_ns
            if dur_ns < 0:
                continue
            events.append(
                {
                    "name": f"s{sl.step_id}:{sl.scope} [{sl.kind}]",
                    "cat": f"{track_label}:{sl.kind}",
                    "ph": "X",
                    "ts": _to_us(sl.start_ns),
                    "dur": _to_us(dur_ns),
                    "pid": pid,
                    "tid": tid,
                    "args": {
                        "track": track_label,
                        "step_id": sl.step_id,
                        "scope": sl.scope,
                        "kind": sl.kind,
                        "start_ns": str(sl.start_ns),
                        "end_ns": str(sl.end_ns),
                        "duration_ns": str(dur_ns),
                    },
                }
            )

    emit_track(1, "observed", obs_slices)
    emit_track(2, "simulated", sim_slices)

    if divergence_report and divergence_report.get("earliest_divergence") is not None:
        div = divergence_report["earliest_divergence"]
        at_ns = div["at_ns"]
        events.append(
            {
                "name": f"earliest_divergence: s{div['step_id']}:{div['scope']} ({div['divergence_type']})",
                "cat": "divergence",
                "ph": "i",
                "s": "g",
                "ts": _to_us(at_ns),
                "pid": 1,
                "tid": 1,
                "args": {
                    "step_id": div["step_id"],
                    "scope": div["scope"],
                    "kind": div["kind"],
                    "divergence_type": div["divergence_type"],
                    "reason": div["reason"],
                    "at_ns": str(at_ns),
                    "observed_ns": str(div["observed_ns"]),
                    "simulated_ns": str(div["simulated_ns"]),
                    "delta_ns": str(div["delta_ns"]),
                },
            }
        )

    return {"displayTimeUnit": "ns", "traceEvents": events}


__all__ = [
    "ClockValidationError",
    "ObservedSlice",
    "TraceWindow",
    "VALID_SLICE_KINDS",
    "hybrid_replay_registry",
    "locate_earliest_divergence",
    "run_hybrid_replay",
    "to_perfetto_comparison",
    "trace_window_from_p0_summary",
    "validate_observed_trace",
    "validate_p0_trace_json",
]
