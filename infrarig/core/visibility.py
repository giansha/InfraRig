"""Single-version object visibility and delayed telemetry, separate from access rights."""

from dataclasses import dataclass, replace
from fractions import Fraction

from .capacity import Capacity, ObjectRef, ObjectState, PoolState
from .events import DataReady, Invalidated, Publish, Snapshot, time

Key = tuple[str, ObjectRef, int]


class Visibility:
    """Single-version physical slot visibility and delayed telemetry snapshot state machine.

    Mathematical Model:
        Separates physical readiness from lease access rights (`Capacity`):
        - Data publication tracks monotonic content versions per ``ObjectRef`` and records
          ``_invalid_through[ref]`` whenever a ``WRITE`` activity starts, invalidating all pending
          or stale publications ``v <= _invalid_through[ref]`` (Conservative Destructive Overwrite).
        - Delayed telemetry snapshots enforce epoch monotonicity (``source_epoch`` resets prior
          keys from the same ``source_id``) and ``sampled_at <= delivered_at`` causality.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §6 (Visibility, Overwrites, Delayed Snapshots C7/C8).

    Applicability:
        Producer-consumer asynchronous copy visibility delays and stale load-balancer snapshots.

    Simplifications & Omissions:
        - Single physical slot content version at a time (multi-version MVCC / copy-on-write must use
          distinct ``ObjectRef`` allocations).
    """

    def __init__(self, capacity: Capacity):
        self.capacity = capacity
        self.snapshots: dict[tuple[str, str], Snapshot] = {}
        self._epochs: dict[str, int] = {}
        # A slot holds one physical version. Audiences can learn of it at
        # different times, but cannot retain a readable copy after overwrite.
        self.content: dict[ObjectRef, int] = {}
        self._announced: dict[ObjectRef, int] = {}
        self._invalid_through: dict[ObjectRef, int] = {}
        self.latest: dict[tuple[str, ObjectRef], int] = {}
        self.waiters: set[Key] = set()
        self.failed: set[Key] = set()
        self.pending: dict[Key, Publish] = {}
        self.due: set[Key] = set()

    def update(self, item: Snapshot):
        source = item.source_id
        k = source, item.key
        epoch = self._epochs.get(source)
        if epoch is None or item.source_epoch > epoch:
            self._epochs[source] = item.source_epoch
            self.snapshots = {k: v for k, v in self.snapshots.items() if k[0] != source}
        elif item.source_epoch < epoch:
            return
        if k not in self.snapshots or item.version > self.snapshots[k].version:
            self.snapshots[k] = item

    def alive(self, ref):
        obj = self.capacity.object(ref)
        return obj is not None and not obj.retiring

    def begin_write(self, ref: ObjectRef):
        # A previous publication may still be waiting for an unrelated
        # predecessor or in transit. Neither may make the old bytes readable.
        if ref in self._announced:
            self._invalid_through[ref] = self._announced[ref]

    def query(self, key: Key) -> str:
        actor, ref, version = key
        latest = self.latest.get((actor, ref))
        if (
            not self.alive(ref)
            or key in self.failed
            or self.content.get(ref, -1) > version
            or version <= self._invalid_through.get(ref, -1)
        ):
            return "Unknown"
        return "Ready" if latest == version else "NotReady"

    def authorize(self, actor: str, effect: Publish):
        time(effect.delay)
        if not self.capacity.can_publish(actor, effect.ref):
            raise ValueError("Publish requires a delivered write lease")
        if not effect.audience or type(effect.version) is not int or effect.version < 0:
            raise ValueError("invalid publication")

    def register(self, effect: Publish):
        if effect.version <= self._invalid_through.get(effect.ref, -1):
            raise ValueError("cannot republish an overwritten content version")
        self._announced[effect.ref] = max(self._announced.get(effect.ref, -1), effect.version)
        for target in effect.audience:
            key = target, effect.ref, effect.version
            if key in self.pending or (self.alive(effect.ref) and self.query(key) != "NotReady"):
                raise ValueError("duplicate or obsolete publication")
            self.pending[key] = effect

    def refresh(self, outcomes, suppressed, arrivals, schedule, record):
        """Process invalidations before promotions, then drain one-shot subscriptions.

        Called after controls and after commit. The latter can schedule a zero
        delay but cannot make anything visible in the already delivered view.
        """
        # Resolve all completed writes before examining any due message.
        # Otherwise iteration order can let v1 slip through alongside v2.
        for key, item in self.pending.items():
            if (
                key not in self.due
                and item.version > self._invalid_through.get(item.ref, -1)
                and self.alive(item.ref)
                and all(
                    outcomes.get(i) == "COMPLETED" and i not in suppressed for i in item.ready_after
                )
            ):
                self.content[item.ref] = max(item.version, self.content.get(item.ref, -1))
        for key, item in tuple(self.pending.items()):
            if self.query(key) == "Unknown" or any(
                i in suppressed or outcomes.get(i) in ("REJECTED", "STOPPED", "DRAINED")
                for i in item.ready_after
            ):
                self.failed.add(key)
                self.due.discard(key)
                del self.pending[key]
            elif key not in self.due and all(
                outcomes.get(i) == "COMPLETED" for i in item.ready_after
            ):
                self.due.add(key)
                schedule(key, time(item.delay))
        for key in sorted(arrivals & self.due):
            actor, ref, version = key
            publication = self.pending.pop(key)
            self.due.remove(key)
            if self.query(key) != "Unknown":
                self.latest[actor, ref] = version
                record(key, publication)
        for key in sorted(self.waiters):
            status = self.query(key)
            if status != "NotReady":
                self.waiters.remove(key)
                actor, ref, version = key
                yield actor, (DataReady if status == "Ready" else Invalidated)(ref, version)

    def digest(self):
        return tuple(
            sorted(
                (a, r, v) for (a, r), v in self.latest.items() if self.query((a, r, v)) == "Ready"
            )
        )


@dataclass(frozen=True, slots=True)
class Access:
    pools: frozenset[str]
    flows: frozenset[str]
    sources: frozenset[str]
    controls: frozenset[str]


@dataclass(frozen=True, slots=True)
class View:
    """A capability scoped to one callback. Returned values may be retained."""

    actor: str
    now: Fraction
    mu: int
    _access: Access
    _data: Visibility | None

    def _current(self) -> Visibility:
        if self._data is None:
            raise RuntimeError("view expired")
        return self._data

    def _close(self):
        object.__setattr__(self, "_data", None)

    def pool(self, name: str) -> PoolState:
        if name not in self._access.pools:
            raise ValueError("undeclared capacity resource")
        return self._current().capacity.pool(name)

    def object(self, ref: ObjectRef) -> ObjectState | None:
        if ref.pool not in self._access.pools:
            return None
        data = self._current()
        obj = data.capacity.object(ref)
        latest = data.latest.get((self.actor, ref))
        if obj and latest is not None and self.query(ref, latest) == "Ready":
            return replace(obj, latest_version=latest)
        return obj

    def read(self, channel: str, key: str) -> Snapshot | None:
        if channel not in self._access.sources:
            raise ValueError(f"undeclared snapshot source {channel!r} for {self.actor!r}")
        return self._current().snapshots.get((channel, key))

    def query(self, ref: ObjectRef, version: int) -> str:
        if ref.pool not in self._access.pools:
            return "Unknown"
        return self._current().query((self.actor, ref, version))
