"""Reference scheduler for materialized execution plans.

Mathematical Model:
    domains are indexed 0..N-1. For each placement u, reserve s_r rounded
    units atomically only if used[u,r]+s_r <= C[u,r] for every dimension.
    Select a least-populated eligible domain, then lowest id. Pending grants
    count against placement. Each independently releasable group issues
    one Flow per sequential phase (see KernelCost), with stable local and
    shared resource bindings. Completion is the latest required group exit.
Reference(s):
    ARCHITECTURE_V02A.md sections 5-6 and T3a-T3m, v0.1 two-phase leases.
Applicability:
    One authority per device, finite plans with explicit submissions and
    dependencies. Shared bandwidth can be throttled during an activity.
Simplifications & Omissions:
    Homogeneous domains, deterministic dispatch, no in-flight splitting,
    cache repricing or hardware priority inference. DMA bypasses local pools.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from graphlib import TopologicalSorter, CycleError
from itertools import chain

from infrarig.core.capacity import (
    Acquire,
    Allocate,
    Cancel,
    Cancelled,
    Denied,
    Granted,
    Release,
    Retire,
)
from infrarig.core.events import (
    Finished,
    Fixed,
    Message,
    SetCapacity,
    Start,
    StartRejected,
    Stop,
    Stopped,
)

from .geometry import HardwareSpec
from .plans import ExecutionPlan, quantity


PARAMS = {
    "hardware": "HardwareSpec record with domains, placement pools, per-domain and shared rates.",
    "plans": "Array of version 1 or 2 ExecutionPlan records, one submission per unique key.",
    "policy": "backfill or grid_order_leftover, with stable submission order.",
    "latency_multiplier": "null for unknown loaded latency or rational multiplier >= 1 for sensitive phases.",
}


def resource_layout(params):
    """Derive the static pool and flow contract without executing any plan."""
    if set(params) != set(PARAMS):
        raise ValueError("invalid execution parameters")
    try:
        hw = HardwareSpec.load(params["hardware"])
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("invalid hardware record") from exc
    rows = {}
    for d in range(hw.domains):
        for k, n in hw.space.items():
            rows[f"p{d}_{k}"] = ("pool", k, n)
        for k, n in hw.local.items():
            rows[f"d{d}_{k}"] = ("flow", hw.units.get(k, "FLOP/ns"), n)
    for k, n in hw.shared.items():
        if k in rows:
            raise ValueError("shared name conflicts with domain role")
        rows[k] = ("flow", hw.units.get(k, "B/ns"), n)
    return rows


def validate_schedule(spec, events):
    """Reject impossible finite schedules before the first microstep."""
    params = spec["params"]
    try:
        plans = {p["key"]: p for p in params["plans"]}
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid plan keys") from exc
    layout = resource_layout(params)
    submitted = set()
    for _, port, payload in events:
        if port == "limit":
            if not isinstance(payload, tuple) or len(payload) != 2:
                raise ValueError("expected rate role and capacity")
            role, cap = payload
            if (
                not isinstance(role, str)
                or role not in layout
                or layout[role][0] != "flow"
                or spec["bind"][role] not in spec.get("controls", ())
            ):
                raise ValueError("unknown or unauthorized rate")
            quantity(cap)
        elif not isinstance(payload, str) or payload not in plans:
            raise ValueError("unknown plan in submission schedule")
        elif port == "submit":
            if payload in submitted:
                raise ValueError("duplicate plan submission")
            submitted.add(payload)
    for key in submitted:
        if any(dep not in submitted for dep in plans[key].get("after", ())):
            raise ValueError("missing dependency submission")


def _validate(hw, plans):
    graph = {}
    rates = hw.local | hw.shared
    digest = hw.digest
    for p in plans:
        if p.details.get("hardware_digest", digest) != digest:
            raise ValueError("materialized cost belongs to different hardware")
        if p.key in graph or any(d >= hw.domains for d in p.domains):
            raise ValueError("duplicate plan or invalid domain")
        graph[p.key] = p.after
        if not p.dma:
            hw.footprint(p.space)
        for c in chain(p.phases, *p.other_groups):
            if c.signature and c.signature not in hw.peaks:
                raise ValueError("unsupported compute signature")
            for role, amount in c.service.items():
                if role not in rates or (p.dma and role in hw.local):
                    raise ValueError(f"unknown or unavailable service {role}")
                if amount > rates[role] * c.solo_ns:
                    raise ValueError(f"{role}: isolated demand exceeds reference capacity")
    if not graph or any(dep not in graph for deps in graph.values() for dep in deps):
        raise ValueError("empty plan or missing dependency")
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        raise ValueError("cyclic launch dependencies") from exc


@dataclass
class _Resident:
    key: str
    index: int
    domain: int | None
    phase: int = 0
    grant: Granted | None = None
    start: object = None


@dataclass
class _State:
    used: list[Counter]
    submitted: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    active: dict = field(default_factory=dict)
    launching: dict = field(default_factory=dict)
    ready: set = field(default_factory=set)
    completed: dict = field(default_factory=dict)
    cancelled: set = field(default_factory=set)
    groups: dict = field(default_factory=dict)
    residents: int = 0
    peak: int = 0


class DeviceExecutionScheduler:
    """Own placements for one device. Each simulation receives fresh actor state."""

    def __init__(self, ctx):
        self.actor = ctx.actor
        self.bound = ctx.resources
        self.hw = HardwareSpec.load(ctx.params["hardware"])
        try:
            plans = [ExecutionPlan.load(p) for p in ctx.params["plans"]]
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError("invalid materialized plan") from exc
        _validate(self.hw, plans)
        self.plans = {p.key: p for p in plans}
        self.policy = ctx.params["policy"]
        if self.policy not in ("backfill", "grid_order_leftover"):
            raise ValueError("unknown admission policy")
        value = ctx.params["latency_multiplier"]
        self.multiplier = quantity(1 if value is None else value)
        if self.multiplier < 1:
            raise ValueError("latency multiplier must be >= 1")
        self.space = {p.key: self.hw.footprint(p.space) for p in plans if not p.dma}
        self.domains = range(self.hw.domains)

    def _place(self, state, p):
        need = self.space[p.key]
        valid = (
            d
            for d in p.domains or self.domains
            if all(state.used[d][r] + n <= self.hw.space[r] for r, n in need.items())
        )
        return min(valid, key=lambda d: (state.used[d]["block"], d), default=None)

    def _start(self, state, res, now):
        p = self.plans[res.key]
        phase = p.costs(res.index)[res.phase]
        bindings = {
            r: self.bound[r if r in self.hw.shared else f"d{res.domain}_{r}"] for r in phase.service
        }
        work = phase.flow(
            bindings, latency_multiplier=self.multiplier if phase.latency_sensitive else 1
        )
        if res.start is None:
            res.start = now
            if res.grant:
                state.residents += 1
                state.peak = max(state.peak, state.residents)
        aid = f"{self.actor}:{res.key}:{phase.stage}:{res.index}_{res.phase}"
        state.active[aid] = res
        return Start(
            aid,
            work,
            res.grant.leases if res.grant else (),
            interruptible=p.interruptible,
            correlation_ids=(res.key,),
        )

    def _dispatch(self, state, now, effects):
        blocked = False
        for k, index in state.submitted.items():
            p = self.plans[k]
            if (
                k in state.cancelled
                or index == p.groups
                or not all(x in state.completed for x in p.after)
            ):
                continue
            if k not in state.ready:
                aid = f"{self.actor}:{k}:launch"
                if p.launch_ns:
                    if aid not in state.launching:
                        state.launching[aid] = k
                        effects.append(
                            Start(aid, Fixed(p.launch_ns), interruptible=True, correlation_ids=(k,))
                        )
                    continue
                state.ready.add(k)
            if blocked and not p.dma:
                continue
            while index < p.groups:
                d = None if p.dma else self._place(state, p)
                if d is None and not p.dma:
                    blocked = self.policy == "grid_order_leftover"
                    break
                res = _Resident(k, index, d)
                if p.dma:
                    effects.append(self._start(state, res, now))
                else:
                    # Shadow index includes pending reservations within this microstep.
                    state.used[d].update(self.space[k])
                    attempt = (f"{self.actor}:{k}", index)
                    state.pending[attempt] = res
                    claims = tuple(
                        Allocate(self.bound[f"p{d}_{r}"], n)
                        for r, n in sorted(self.space[k].items())
                    )
                    effects.append(Acquire(attempt, claims, mode="ATOMIC"))
                index += 1
                state.submitted[k] = index

    def _cancel(self, state, k, effects):
        pending = [k]
        while pending:
            key = pending.pop()
            if key in state.completed or key in state.cancelled:
                continue
            state.cancelled.add(key)
            pending.extend(p.key for p in self.plans.values() if key in p.after)
            effects.extend(Cancel(i) for i, r in state.pending.items() if r.key == key)
            effects.extend(Stop(i) for i, r in state.active.items() if r.key == key)
            effects.extend(Stop(i) for i, v in state.launching.items() if v == key)

    def _release(self, state, res, effects):
        if res.domain is not None:
            state.used[res.domain].subtract(self.space[res.key])
        if res.grant:
            if res.start is not None:
                state.residents -= 1
            effects.extend(Release(i) for i in res.grant.leases)
            effects.extend(Retire(ref) for ref in res.grant.allocations)

    def _terminal(self, state, event, now, effects):
        aid = event.activity_id
        ok = isinstance(event, Finished) and event.outcome == "COMPLETED"
        if aid in state.launching:
            k = state.launching.pop(aid)
            if ok:
                state.ready.add(k)
            else:
                self._cancel(state, k, effects)
            return
        res = state.active.pop(aid)
        k = res.key
        if not ok:
            self._cancel(state, k, effects)
        if k not in state.cancelled and res.phase + 1 < len(self.plans[k].costs(res.index)):
            res.phase += 1
            effects.append(self._start(state, res, now))
            return
        self._release(state, res, effects)
        outcome = event.outcome if isinstance(event, Finished) else "STOPPED"
        state.groups[k].append(
            dict(
                index=res.index, domain=res.domain, start_ns=res.start, end_ns=now, outcome=outcome
            )
        )
        if k not in state.cancelled and len(state.groups[k]) == self.plans[k].groups:
            state.completed[k] = now

    def __call__(self, state, event, view):
        if state is None:
            state = _State([Counter() for _ in self.domains])
        effects = []
        if isinstance(event, Message):
            if event.port == "limit":
                role, cap = event.payload
                if role not in self.bound:
                    raise ValueError("unknown rate control")
                effects.append(SetCapacity(self.bound[role], quantity(cap)))
            else:
                k = event.payload
                if not isinstance(k, str) or k not in self.plans:
                    raise ValueError(f"unknown execution plan {k!r}")
                if event.port == "cancel":
                    self._cancel(state, k, effects)
                else:
                    if k in state.submitted:
                        raise ValueError(f"duplicate submission {k}")
                    state.submitted[k] = 0
                    state.groups[k] = []
        elif isinstance(event, (Granted, Denied, Cancelled)):
            res = state.pending.pop(event.attempt)
            if isinstance(event, Granted):
                res.grant = event
            if res.key in state.cancelled or not isinstance(event, Granted):
                self._release(state, res, effects)
                self._cancel(state, res.key, effects)
            else:
                effects.append(self._start(state, res, view.now))
        elif isinstance(event, (Finished, Stopped, StartRejected)):
            self._terminal(state, event, view.now, effects)
        else:
            raise ValueError(f"unexpected device event {event!r}")
        self._dispatch(state, view.now, effects)
        return state, tuple(effects)


def report(state, params):
    """Expose successful completions separately from drained physical groups."""
    if state is None:
        return {}
    if (
        state.active
        or state.pending
        or state.launching
        or state.residents
        or any(any(u.values()) for u in state.used)
        or state.submitted.keys() - state.completed.keys() - state.cancelled
    ):
        raise RuntimeError("device did not drain: check dependency submissions")
    unknown = [
        p["key"]
        for p in params["plans"]
        if p["key"] in state.submitted
        and params["latency_multiplier"] is None
        and any(c["latency_sensitive"] for c in chain(p["phases"], *p.get("other_groups", ())))
    ]
    modes = ("analytical", "transfer", "calibrated")
    evidence = max(
        (p["evidence"] for p in params["plans"] if p["key"] in state.submitted),
        default="analytical",
        key=modes.index,
    )
    return dict(
        evidence=evidence,
        completed_ns=state.completed,
        groups=state.groups,
        peak_residents=state.peak,
        cancelled=sorted(state.cancelled),
        latency_unknown=unknown,
        latency_multiplier=params["latency_multiplier"],
    )
