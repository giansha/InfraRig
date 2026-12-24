"""Deterministic, single-threaded reference implementation of ARCHITECTURE_V01."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from itertools import count
from types import MappingProxyType

from .capacity import Acquire, Allocate, Cancel, Capacity, ObjectRef, Receipt, Release, Retire
from .events import (
    Await,
    DataReady,
    Emit,
    Finished,
    Fixed,
    Invalidated,
    Message,
    Publish,
    Record,
    Result,
    SetCapacity,
    Snapshot,
    Span,
    Start,
    Started,
    StartRejected,
    Stop,
    Stopped,
    time,
)
from .rates import Flow, FlowNetwork
from .schedulers import HeapScheduler
from .visibility import Access, Key, View, Visibility


@dataclass(frozen=True, slots=True)
class _Timer:
    name: str
    epoch: int | None = None


@dataclass(frozen=True, slots=True)
class _Due:
    key: Key


def _order(delivery):
    """Timer insertion time is not part of a delivery's semantic origin."""
    actor, event = delivery
    match event:
        case Started():
            return actor, 0, event.activity_id
        case Finished() | Stopped() | StartRejected():
            return actor, 1, event.activity_id
        case DataReady() | Invalidated():
            return actor, 3, event.ref, event.version
        case Message():
            # Stable sort preserves input or emission order for a single port.
            return actor, 4, event.port, event.source or ""
        case _:
            return actor, 2, event.attempt


def _payload(value):
    if isinstance(value, tuple):
        for item in value:
            _payload(item)
    elif value is not None and not isinstance(value, (str, bytes, int, Fraction, float, ObjectRef)):
        raise ValueError("use scalars, ObjectRef or immutable tuples as payloads")


class Simulation:
    """Build an isolated model, supply external inputs, then run once.

    Times are ns. A component is a callable (state, event, view) -> (state, effects).
    Component callbacks and custom solvers are trusted, deterministic Python.
    """

    def __init__(
        self,
        *,
        pools=None,
        flows=None,
        flow_policies=None,
        scheduler=HeapScheduler,
        solver=None,
        local=True,
        defer_solve=True,
        trace=False,
        first_slot=0,
        first_generation=1,
        max_microsteps=10000,
    ):
        if type(max_microsteps) is not int or max_microsteps < 1:
            raise ValueError("max_microsteps must be a positive integer")
        self._limit = max_microsteps
        self._pool_ids = frozenset(pools or {})
        self._flow_ids = frozenset(flows or {})
        self._capacity = Capacity(
            pools or {}, first_slot=first_slot, first_generation=first_generation
        )
        self._network = FlowNetwork(flows or {}, local=local, solver=solver, policies=flow_policies)
        self._data = Visibility(self._capacity)
        self._scheduler = scheduler()
        self._seq = count()
        self._defer = defer_solve
        self._tracing = trace
        self._running = False
        self._react = {}
        self._access = {}
        self._states = {}
        self._ports = {}
        self._active = {}
        self._owner = {}
        self._outcome = {}
        self._suppressed = set()
        self._deliveries = []
        self._spans = []
        self._span_ids = {}
        self._intent_ids = {}
        self._visible_ids = {}
        self.trace: list[Record] = []
        self.progress = {}
        self.now = Fraction(0)
        self.mu = 0

    def _building(self):
        if self._running:
            raise RuntimeError("a Simulation is single-use and sealed during execution")

    def component(self, actor, react, *, initial=None, pools=(), flows=(), sources=(), controls=()):
        self._building()
        access = Access(frozenset(pools), frozenset(flows), frozenset(sources), frozenset(controls))
        if not isinstance(actor, str) or not actor or actor in self._react or not callable(react):
            raise ValueError("invalid or duplicate component")
        if (
            not access.pools <= self._pool_ids
            or not (access.flows | access.controls) <= self._flow_ids
        ):
            raise ValueError("unknown resource binding")
        self._react[actor] = react
        self._states[actor] = initial
        self._access[actor] = access

    def connect(self, source, port, *targets, delays=None):
        """Optional per-target propagation delays are added to the emitter's delay."""
        self._building()
        if (
            source not in self._react
            or not targets
            or any(t not in self._react for t in targets)
            or (source, port) in self._ports
            or len(set(targets)) != len(targets)
        ):
            raise ValueError("invalid port connection")
        offsets = {} if delays is None else delays
        if not isinstance(offsets, Mapping) or set(offsets).difference(targets):
            raise ValueError("link delays must be keyed by declared recipients")
        self._ports[source, port] = tuple((t, time(offsets.get(t, 0))) for t in targets)

    def send(self, at, actor, payload, port="input"):
        self._building()
        _payload(payload)
        self._push(time(at), 0, 2, actor, Message(port, payload))

    def control(self, at, actor, effect):
        self._building()
        if not isinstance(effect, (Stop, Cancel, Release, Retire, SetCapacity)):
            raise ValueError("expected a control effect")
        self._push(time(at), 0, 1, actor, effect)

    def observe(self, snapshot: Snapshot):
        self._building()
        if time(snapshot.sampled_at) > time(snapshot.delivered_at):
            raise ValueError("snapshot arrives before sampling")
        _payload(snapshot.value)
        self._push(time(snapshot.delivered_at), 0, 1, None, snapshot)

    def _push(self, t, mu, phase, actor, event):
        if actor is not None and actor not in self._react:
            raise ValueError(f"unknown recipient {actor!r}")
        self._scheduler.push((t, 5 * mu + phase, next(self._seq)), (actor, event))

    def _later(self, actor, event, delay=0, phase=2):
        dt = time(delay)
        self._push(self.now + dt, 0 if dt else self.mu + 1, phase, actor, event)

    def _valid(self, event):
        if isinstance(event, _Timer):
            if event.epoch is None:
                return event.name in self._active
            return self._network.valid(event.name, event.epoch)
        if isinstance(event, _Due):
            return event.key in self._data.due
        return True

    def _batch(self, t, mu):
        phases = [[], [], []]
        while (key := self._scheduler.peek_key()) and key[0] == t and key[1] // 5 == mu:
            _, (actor, event) = self._scheduler.pop()
            if self._valid(event):
                phases[key[1] % 5].append((actor, event))
        return phases

    def run(self) -> Result:
        self._building()
        self._running = True
        while key := self._scheduler.peek_key():
            t, mu = key[0], key[1] // 5
            phases = self._batch(t, mu)
            # Never advance logical time to a stale wake-up. Do not pop any
            # future SimPy event before all work at the current time is solved.
            if any(phases):
                if mu >= self._limit:
                    return self._result("ZeroTimeLoop", tuple(self._deliveries[-12:]))
                self.now, self.mu = t, mu
                self._step(*phases)
            next_key = self._scheduler.peek_key()
            leaving = not next_key or next_key[0] > self.now
            if not self._defer or leaving:
                for end, name, epoch in self._network.solve():
                    self._push(end, 0, 0, None, _Timer(name, epoch))
                if self._tracing and leaving and any(phases) and self._network.rates:
                    self.progress[self.now] = {
                        i: (self._network.remaining[i], v) for i, v in self._network.rates.items()
                    }
        waiting = (
            self._capacity.waiting()
            + tuple(sorted(self._data.waiters))
            + tuple(sorted(self._active))
            + tuple(sorted(self._data.pending))
        )
        return self._result("Stalled" if waiting else "Completed", waiting)

    def _result(self, reason, waiting):
        cycle = ()
        if reason == "Stalled":
            graph = TopologicalSorter()
            for actor, _, blockers in self._capacity.waiting():
                graph.add(actor, *blockers)
            try:
                graph.prepare()
            except CycleError as exc:
                # Edges in TopologicalSorter run from prerequisite to dependent.
                cycle = tuple(reversed(exc.args[1]))
        return Result(
            self.now,
            reason,
            MappingProxyType(dict(self._states)),
            tuple(self._deliveries),
            tuple(self._spans),
            self._capacity.digest(),
            self._data.digest(),
            tuple(sorted(self._data.snapshots.items())),
            tuple(sorted(self._network.remaining.items())),
            waiting,
            cycle,
        )

    def _step(self, timers, controls, deliveries):
        # 0. Settle once at the old rates, before any physical resource change.
        done = set(self._network.advance(self.now))
        done.update(ev.name for _, ev in timers if ev.epoch is None)
        for name in sorted(done):
            self._capacity.end(name)

        # 1. A stop may suppress even a result that physically finished today.
        arrivals = set()
        for actor, event in controls:
            if isinstance(event, _Due):
                arrivals.add(event.key)
            elif isinstance(event, Snapshot):
                self._data.update(event)
            elif isinstance(event, Cancel):
                cancelled = self._capacity.cancel(actor, event)
                if cancelled:
                    deliveries.append((actor, cancelled))
            elif isinstance(event, Stop):
                name = event.activity_id
                if self._owner.get(name) != actor:
                    raise ValueError("only the submitting actor may stop an activity")
                self._suppressed.add(name)
                if name in self._active and name not in done:
                    start, _ = self._active[name]
                    if start.interruptible:
                        if isinstance(start.work, Flow):
                            self._network.remove(name)
                        self._capacity.end(name)
                        self._finish(name, "STOPPED", deliveries)
            elif isinstance(event, SetCapacity):
                if event.resource not in self._access[actor].controls:
                    raise ValueError("undeclared rate control")
                self._network.set_capacity(event.resource, event.capacity)
            else:
                self._release(actor, event)
        for name in sorted(done):
            self._finish(name, "DRAINED" if name in self._suppressed else "COMPLETED", deliveries)
        self._refresh(arrivals, deliveries)

        # 2. Validate every receipt before exposing the same view to all actors.
        valid = []
        for actor, event in sorted(deliveries, key=_order):
            if isinstance(event, Receipt):
                event = self._capacity.deliver(actor, event)
                if event is None:
                    continue
            if (
                isinstance(event, DataReady)
                and self._data.query((actor, event.ref, event.version)) != "Ready"
            ):
                event = Invalidated(event.ref, event.version)
            valid.append((actor, event))
        intents = []
        for actor, event in valid:
            view = View(actor, self.now, self.mu, self._access[actor], self._data)
            self._deliveries.append((self.now, self.mu, actor, event))
            if self._tracing:
                self._record(2, "Delivery", (actor, event), self.now)
            try:
                state, effects = self._react[actor](self._states[actor], event, view)
                if not isinstance(effects, tuple):
                    raise ValueError("effects must be an ordered tuple")
                self._states[actor] = state
                intents.extend((actor, effect) for effect in effects)
            finally:
                view._close()

        # 3. All callbacks are over. Solve (phase 4) is driven by run().
        self._commit(intents)

    def _release(self, actor, event):
        if isinstance(event, Release):
            self._capacity.release(actor, event)
        elif isinstance(event, Retire):
            self._capacity.retire(actor, event)
        else:
            raise ValueError("invalid release")

    def _commit(self, intents):
        # Publishing the completed write and releasing its lease can be one
        # transition. Capture authorization now, promote only after controls.
        publications = [(a, e) for a, e in intents if isinstance(e, Publish)]
        for actor, item in publications:
            if any(
                a not in self._access or item.ref.pool not in self._access[a].pools
                for a in item.audience
            ):
                raise ValueError("unknown or unauthorized consumer")
            self._data.authorize(actor, item)
        for actor, effect in intents:
            if isinstance(effect, (Release, Retire)):
                self._release(actor, effect)
        starts = []
        for actor, effect in intents:
            access = self._access[actor]
            if isinstance(effect, Acquire):
                for claim in effect.claims:
                    pool = claim.pool if isinstance(claim, Allocate) else claim.ref.pool
                    if pool not in access.pools:
                        raise ValueError("undeclared pool access")
                self._capacity.acquire(actor, effect, (self.now, self.mu))
            elif isinstance(effect, (Cancel, Stop, SetCapacity)):
                self._later(actor, effect, phase=1)
            elif isinstance(effect, Start):
                starts.append((actor, effect))
            elif isinstance(effect, Emit):
                _payload(effect.payload)
                if (actor, effect.port) not in self._ports:
                    raise ValueError("unbound port")
                delay = time(effect.delay)
                for target, offset in self._ports[actor, effect.port]:
                    self._later(target, Message(effect.port, effect.payload, actor), delay + offset)
            elif isinstance(effect, Await):
                if effect.ref.pool not in access.pools:
                    raise ValueError("undeclared waiting scope")
                self._data.waiters.add((actor, effect.ref, effect.version))
            elif not isinstance(effect, (Release, Retire, Publish)):
                raise ValueError(f"unknown effect {effect!r}")

        for actor, receipt in self._capacity.arbitrate():
            self._later(actor, receipt)
        for actor, start in starts:
            self._start(actor, start)
        for actor, item in publications:
            if any(self._owner.get(n) != actor for n in item.ready_after):
                raise ValueError("publication needs local predecessors")
            if self._capacity.writers(item.ref).difference(item.ready_after):
                raise ValueError("publication omitted an in-flight writer")
            self._data.register(item)
        self._refresh(set(), None)

    def _start(self, actor, item):
        name, work = item.activity_id, item.work
        if name in self._owner or not isinstance(name, str) or not isinstance(work, (Fixed, Flow)):
            raise ValueError("invalid or duplicate activity")
        access = self._access[actor]
        if isinstance(work, Flow) and any(r not in access.flows for r, _ in work.demands):
            raise ValueError("undeclared rate resource")
        self._owner[name] = actor
        for dep in item.dependencies:
            if isinstance(dep, str):
                ready = self._owner.get(dep) == actor and self._outcome.get(dep) == "COMPLETED"
            else:
                ref, version = dep
                ready = (
                    ref.pool in access.pools and self._data.query((actor, ref, version)) == "Ready"
                )
            if not ready:
                self._reject(actor, name, "DEPENDENCY")
                return
        reason = self._capacity.begin(actor, item.leases, name)
        if reason:
            self._reject(actor, name, reason)
            return

        for ref in self._capacity.write_refs(name):
            self._data.begin_write(ref)
        self._active[name] = item, self.now
        if self._tracing:
            causes = tuple(
                self._span_ids[d] if isinstance(d, str) else self._visible_ids[(actor, *d)]
                for d in item.dependencies
            )
            self._intent_ids[name] = self._record(
                3, "Intent", name, self.now, causes, item.correlation_ids
            )
        if item.notify_started:
            self._later(actor, Started(name))
        if isinstance(work, Flow) and work.remaining:
            self._network.add(name, work)
        else:
            delay = work.duration if isinstance(work, Fixed) else 0
            self._later(None, _Timer(name), delay, phase=0)

    def _reject(self, actor, name, reason):
        self._outcome[name] = "REJECTED"
        self._later(actor, StartRejected(name, reason))

    def _finish(self, name, outcome, deliveries):
        start, at = self._active.pop(name)
        self._outcome[name] = outcome
        self._spans.append(Span(name, at, self.now, outcome))
        if self._tracing:
            self._span_ids[name] = self._record(
                1, "Span", name, at, (self._intent_ids[name],), start.correlation_ids
            )
        terminal = Stopped(name) if outcome == "STOPPED" else Finished(name, outcome)
        deliveries.append((self._owner[name], terminal))

    def _record(self, phase, label, subject, start, causes=(), correlations=()):
        uid = len(self.trace)
        self.trace.append(
            Record(
                uid,
                (self.now, self.mu, phase),
                label,
                subject,
                (start, self.now),
                causes,
                correlations,
            )
        )
        return uid

    def _refresh(self, arrivals, deliveries):
        def schedule(key, delay):
            if deliveries is not None and not delay:
                arrivals.add(key)
            else:
                self._later(None, _Due(key), delay, phase=1)

        def record(key, publication):
            if self._tracing:
                causes = tuple(self._span_ids[i] for i in publication.ready_after)
                self._visible_ids[key] = self._record(1, "Visibility", key, self.now, causes)

        for actor, event in self._data.refresh(
            self._outcome, self._suppressed, arrivals, schedule, record
        ):
            if deliveries is None:
                self._later(actor, event)
            else:
                deliveries.append((actor, event))
