"""Capacity accounting and transfer of responsibility at grant delivery."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count

Attempt = tuple[str, int]
Tag = tuple[Fraction, int]


def _check_attempt(key: Attempt) -> None:
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not isinstance(key[0], str)
        or type(key[1]) is not int
    ):
        raise ValueError("expected a request name and an integer attempt id")


@dataclass(frozen=True, order=True, slots=True)
class ObjectRef:
    pool: str
    slot: int
    generation: int

    def __post_init__(self):
        if (
            not isinstance(self.pool, str)
            or type(self.slot) is not int
            or self.slot < 0
            or type(self.generation) is not int
            or self.generation < 0
        ):
            raise ValueError("invalid object identity")


@dataclass(frozen=True, slots=True)
class Allocate:
    pool: str
    quantity: int = 1


@dataclass(frozen=True, slots=True)
class Borrow:
    ref: ObjectRef
    mode: str = "READ"


Claim = Allocate | Borrow


@dataclass(frozen=True, slots=True)
class Acquire:
    attempt: Attempt
    claims: tuple[Claim, ...]
    mode: str = "ATOMIC"
    on_busy: str = "WAIT"
    priority: int = 0
    notify_queued: bool = False


@dataclass(frozen=True, slots=True)
class Cancel:
    attempt: Attempt


@dataclass(frozen=True, slots=True)
class Release:
    lease_id: int


@dataclass(frozen=True, slots=True)
class Retire:
    ref: ObjectRef


@dataclass(frozen=True, slots=True)
class Queued:
    attempt: Attempt
    reserved: tuple[Claim, ...]
    missing: tuple[Claim, ...]


@dataclass(frozen=True, slots=True)
class Granted:
    attempt: Attempt
    allocations: tuple[ObjectRef, ...]
    leases: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Denied:
    attempt: Attempt
    reason: str


@dataclass(frozen=True, slots=True)
class Cancelled:
    attempt: Attempt


Receipt = Queued | Granted | Denied | Cancelled


@dataclass(frozen=True, slots=True)
class PoolState:
    capacity: int
    allocated: int
    reserved_pending: int
    free: int


@dataclass(frozen=True, slots=True)
class ObjectState:
    owner: str
    retiring: bool
    reader_count: int
    has_writer: bool
    latest_version: int | None = None


@dataclass
class _Pool:
    capacity: int
    allocated: int = 0
    pending: int = 0
    generations: dict[int, int] = field(default_factory=dict)
    reusable: list[int] = field(default_factory=list)

    @property
    def free(self):
        return self.capacity - self.allocated - self.pending


@dataclass
class _Object:
    owner: str
    quantity: int
    pending: bool = True
    retiring: bool = False
    leases: set[int] = field(default_factory=set)


@dataclass
class _Lease:
    ref: ObjectRef
    holder: str
    mode: str
    pending: bool = True
    released: bool = False
    uses: set[str] = field(default_factory=set)


@dataclass
class _Request:
    actor: str
    effect: Acquire
    tag: Tag
    leases: list[int] = field(default_factory=list)
    allocations: list[ObjectRef] = field(default_factory=list)
    receipt: Receipt | None = None
    blocked: str | ObjectRef | None = None
    reported: int = -1

    def order(self):
        return self.effect.priority, self.tag, self.actor, self.effect.attempt

    def queue_state(self):
        n = len(self.leases)
        return Queued(self.effect.attempt, self.effect.claims[:n], self.effect.claims[n:])

    def watch_keys(self):
        # A retired borrow invalidates even a stepwise request waiting on an earlier claim.
        yield self.blocked
        for claim in self.effect.claims:
            if isinstance(claim, Borrow):
                yield claim.ref


class Capacity:
    """Exact discrete capacity pool, versioned object, and read/write lease state machine.

    Mathematical Model:
        Each named capacity pool ``p`` enforces the exact integer conservation law:

            free(p) + reserved_pending(p) + allocated(p) = capacity(p)

        with all terms nonnegative. Newly allocated objects receive a unique monotonically
        versioned identity ``ObjectRef(pool, slot, generation)`` where freed slots are
        recycled in min-heap slot order with strictly incremented ``generation``.
        Concurrent access obeys multiple-reader / exclusive-writer locking:
        ``Borrow(WRITE)`` conflicts with any active reader or writer lease; ``Borrow(READ)``
        conflicts only with active writer leases. Multi-claim requests arbitrate deterministically
        in lexicographical order ``(priority, tag, actor, attempt)`` under either ``ATOMIC``
        (all-or-nothing) or ``STEPWISE`` reservation, and objects reclaim physically only once
        ``retiring == True`` AND ``leases == empty`` (deferred reclamation).

    Reference(s):
        - InfraRig ``ARCHITECTURE_V01.md`` §4 (Two-Phase Acquisition, Access, Reclamation).
        - Deferred release semantics aligned with vLLM V1 ``KVConnectorBase_V1.get_finished()``
          in-flight transfer block pinning.

    Applicability:
        Bounded memory pools (GPU HBM KV pages, Host DRAM tiers, fixed recurrent state slots,
        staging slots, and RDMA staging buffers) requiring generation-safe reclamation and
        in-flight async access protection.

    Simplifications & Omissions:
        - Tracks scalar integer unit counts (e.g., pages or slots) per pool rather than byte-
          addressed contiguous spans; external memory fragmentation and allocator slab waste
          are not modeled unless accounted in page/slot sizing.
        - Pool arbitration and state updates take zero simulated time unless preceded or followed
          by explicit execution delays.
    """

    def __init__(self, pools: dict[str, int], *, first_slot=0, first_generation=1):
        if any(type(n) is not int or n < 0 for n in (first_slot, first_generation)):
            raise ValueError("initial slot and generation must be nonnegative integers")
        if any(
            not isinstance(name, str) or type(size) is not int or size < 0
            for name, size in pools.items()
        ):
            raise ValueError("capacity must be a nonnegative integer")
        self._pools = {key: _Pool(size) for key, size in pools.items()}
        self._first_slot = first_slot
        self._first_generation = first_generation
        self._objects: dict[ObjectRef, _Object] = {}
        self._leases: dict[int, _Lease] = {}
        self._ids = count(1)
        self._seen: dict[Attempt, tuple[str, Acquire]] = {}
        self._pending: dict[Attempt, _Request] = {}
        self._ready: set[Attempt] = set()
        self._watch: dict[str | ObjectRef, set[Attempt]] = defaultdict(set)
        self._active: dict[str, tuple[int, ...]] = {}

    def pool(self, name: str) -> PoolState:
        p = self._pools[name]
        return PoolState(p.capacity, p.allocated, p.pending, p.free)

    def object(self, ref: ObjectRef) -> ObjectState | None:
        obj = self._objects.get(ref)
        if obj is None or obj.pending:
            return None
        reads = sum(self._leases[i].mode == "READ" for i in obj.leases)
        return ObjectState(obj.owner, obj.retiring, reads, reads < len(obj.leases))

    def acquire(self, actor: str, effect: Acquire, tag: Tag) -> None:
        _check_attempt(effect.attempt)
        if (
            not isinstance(effect.claims, tuple)
            or not effect.claims
            or effect.mode not in ("ATOMIC", "STEPWISE")
            or effect.on_busy not in ("WAIT", "REJECT")
            or type(effect.priority) is not int
        ):
            raise ValueError("invalid acquire")
        for claim in effect.claims:
            if isinstance(claim, Allocate):
                if (
                    type(claim.quantity) is not int
                    or claim.quantity < 1
                    or claim.pool not in self._pools
                ):
                    raise ValueError(f"invalid allocation: {claim}")
            elif isinstance(claim, Borrow):
                if (
                    not isinstance(claim.ref, ObjectRef)
                    or claim.mode not in ("READ", "WRITE")
                    or claim.ref.pool not in self._pools
                ):
                    raise ValueError(f"invalid borrow: {claim}")
            else:
                raise ValueError(f"unknown claim: {claim}")
        if effect.attempt in self._seen:
            if self._seen[effect.attempt] != (actor, effect):
                raise ValueError(f"conflicting attempt: {effect.attempt}")
            return
        self._seen[effect.attempt] = actor, effect
        self._pending[effect.attempt] = _Request(actor, effect, tag)
        self._ready.add(effect.attempt)

    def _invalid(self, req: _Request) -> str | None:
        totals = Counter()
        modes = {}
        for claim in req.effect.claims:
            if isinstance(claim, Allocate):
                totals[claim.pool] += claim.quantity
            else:
                obj = self._objects.get(claim.ref)
                if obj is None or obj.retiring or obj.pending:
                    return "STALE"
                if claim.ref in modes and "WRITE" in (modes[claim.ref], claim.mode):
                    return "IMPOSSIBLE"
                if claim.ref not in modes:
                    # The borrowed object must coexist with all new allocations.
                    totals[claim.ref.pool] += obj.quantity
                modes[claim.ref] = claim.mode
        if any(total > self._pools[k].capacity for k, total in totals.items()):
            return "IMPOSSIBLE"
        return None

    def _available_prefix(self, req: _Request):
        """Dry-run before taking any slots, so a failed atomic request leaves no trace."""
        totals = Counter()
        start = len(req.leases)
        for index, claim in enumerate(req.effect.claims[start:], start):
            if isinstance(claim, Allocate):
                totals[claim.pool] += claim.quantity
                if totals[claim.pool] > self._pools[claim.pool].free:
                    return index, claim.pool
            else:
                ids = self._objects[claim.ref].leases
                if ids and (
                    claim.mode == "WRITE" or any(self._leases[i].mode == "WRITE" for i in ids)
                ):
                    return index, claim.ref
        return len(req.effect.claims), None

    def _reserve(self, req: _Request, claim: Claim) -> None:
        if isinstance(claim, Allocate):
            p = self._pools[claim.pool]
            slot = heappop(p.reusable) if p.reusable else self._first_slot + len(p.generations)
            gen = p.generations.get(slot, self._first_generation - 1) + 1
            p.generations[slot] = gen
            p.pending += claim.quantity
            ref = ObjectRef(claim.pool, slot, gen)
            self._objects[ref] = _Object(req.actor, claim.quantity)
            req.allocations.append(ref)
            mode = "WRITE"
        else:
            ref, mode = claim.ref, claim.mode
        lease = next(self._ids)
        self._leases[lease] = _Lease(ref, req.actor, mode)
        self._objects[ref].leases.add(lease)
        req.leases.append(lease)

    def _unwatch(self, req: _Request) -> None:
        if req.blocked is not None:
            for key in set(req.watch_keys()):
                self._watch[key].remove(req.effect.attempt)
                if not self._watch[key]:
                    del self._watch[key]
            req.blocked = None

    def _withdraw(self, req: _Request) -> None:
        self._unwatch(req)
        for ref in req.allocations:
            self._objects[ref].retiring = True
        for i in req.leases:
            self._drop(i)
        req.leases.clear()
        req.allocations.clear()

    def _decide(self, req: _Request) -> Receipt | None:
        effect = req.effect
        self._unwatch(req)
        end, blocked = self._available_prefix(req)
        if blocked is not None and effect.on_busy == "REJECT":
            return Denied(effect.attempt, "BUSY")
        if blocked is None or effect.mode == "STEPWISE":
            for claim in effect.claims[len(req.leases) : end]:
                self._reserve(req, claim)
        if blocked is None:
            return Granted(effect.attempt, tuple(req.allocations), tuple(req.leases))
        req.blocked = blocked
        for key in req.watch_keys():
            self._watch[key].add(effect.attempt)
        if effect.notify_queued and req.reported != len(req.leases):
            req.reported = len(req.leases)
            return req.queue_state()
        return None

    def arbitrate(self) -> list[tuple[str, Receipt]]:
        # First revoke stale preconditions. A rollback can unblock an earlier waiter.
        for key in tuple(self._ready):
            req = self._pending[key]
            reason = self._invalid(req)
            if reason:
                self._withdraw(req)
                req.receipt = Denied(key, reason)
        results = []
        for req in sorted((self._pending[k] for k in self._ready), key=_Request.order):
            if not isinstance(req.receipt, Denied):
                req.receipt = self._decide(req)
            if req.receipt is not None:
                results.append((req.actor, req.receipt))
        self._ready.clear()
        return results

    def cancel(self, actor: str, effect: Cancel) -> Cancelled | None:
        _check_attempt(effect.attempt)
        req = self._pending.get(effect.attempt)
        if req is None or isinstance(req.receipt, (Denied, Cancelled)):
            return None
        if actor != req.actor:
            raise ValueError("only the applicant may cancel")
        self._ready.discard(effect.attempt)
        self._withdraw(req)
        req.receipt = Cancelled(effect.attempt)
        return req.receipt

    def deliver(self, actor: str, receipt: Receipt) -> Receipt | None:
        req = self._pending.get(receipt.attempt)
        if req is None or req.actor != actor or req.receipt != receipt:
            return None
        if isinstance(receipt, Queued):
            req.receipt = None
            return receipt
        del self._pending[receipt.attempt]
        if not isinstance(receipt, Granted):
            return receipt
        if self._invalid(req):
            self._withdraw(req)
            return Denied(receipt.attempt, "STALE")
        for ref in req.allocations:
            obj = self._objects[ref]
            obj.pending = False
            p = self._pools[ref.pool]
            p.pending -= obj.quantity
            p.allocated += obj.quantity
        for lease in req.leases:
            self._leases[lease].pending = False
        return receipt

    def can_publish(self, actor: str, ref: ObjectRef) -> bool:
        obj = self._objects.get(ref)
        if not obj or obj.retiring:
            return False
        return any(
            lease.holder == actor
            and lease.mode == "WRITE"
            and not lease.pending
            and not lease.released
            for lease in (self._leases[i] for i in obj.leases)
        )

    def writers(self, ref: ObjectRef) -> set[str]:
        obj = self._objects.get(ref)
        if obj is None:
            return set()
        return {
            name
            for i in obj.leases
            if self._leases[i].mode == "WRITE"
            for name in self._leases[i].uses
        }

    def begin(self, actor: str, leases: tuple[int, ...], activity_id: str) -> str | None:
        if not isinstance(leases, tuple) or any(type(i) is not int for i in leases):
            raise ValueError("expected integer lease ids")
        if activity_id in self._active or len(set(leases)) != len(leases):
            raise ValueError("duplicate activity or lease")
        for i in leases:
            lease = self._leases.get(i)
            if (
                lease is None
                or lease.pending
                or lease.holder != actor
                or lease.released
                or self._objects[lease.ref].retiring
            ):
                return "STALE"
            if lease.mode == "WRITE" and lease.uses:
                return "BUSY"
        self._active[activity_id] = leases
        for i in leases:
            self._leases[i].uses.add(activity_id)
        return None

    def write_refs(self, activity_id: str) -> tuple[ObjectRef, ...]:
        """Only an activity that passed begin() has a physical write footprint."""
        return tuple(
            self._leases[i].ref
            for i in self._active[activity_id]
            if self._leases[i].mode == "WRITE"
        )

    def end(self, activity_id: str) -> None:
        for i in self._active.pop(activity_id, ()):
            lease = self._leases[i]
            lease.uses.remove(activity_id)
            if lease.released and not lease.uses:
                self._drop(i)

    def release(self, actor: str, effect: Release) -> None:
        if type(effect.lease_id) is not int:
            raise ValueError("expected an integer lease id")
        lease = self._leases.get(effect.lease_id)
        if lease is None or lease.released:
            return
        if actor != lease.holder or lease.pending:
            raise ValueError("release requires a delivered lease held by the actor")
        lease.released = True
        if not lease.uses:
            self._drop(effect.lease_id)

    def _drop(self, i: int) -> None:
        ref = self._leases.pop(i).ref
        self._objects[ref].leases.remove(i)
        self._ready.update(self._watch.get(ref, ()))
        self._collect(ref)

    def retire(self, actor: str, effect: Retire) -> None:
        obj = self._objects.get(effect.ref)
        if obj is None:
            return
        if obj.owner != actor or obj.pending:
            raise ValueError("retirement requires ownership")
        obj.retiring = True
        self._ready.update(self._watch.get(effect.ref, ()))
        self._collect(effect.ref)

    def _collect(self, ref: ObjectRef) -> None:
        obj = self._objects[ref]
        if obj.retiring and not obj.leases:
            del self._objects[ref]
            p = self._pools[ref.pool]
            if obj.pending:
                p.pending -= obj.quantity
            else:
                p.allocated -= obj.quantity
            heappush(p.reusable, ref.slot)
            self._ready.update(self._watch.get(ref.pool, ()))

    def waiting(self) -> tuple:
        result = []
        for req in sorted(self._pending.values(), key=_Request.order):
            key = req.blocked
            if isinstance(key, str):
                blockers = {obj.owner for ref, obj in self._objects.items() if ref.pool == key}
            elif key in self._objects:
                blockers = {self._leases[i].holder for i in self._objects[key].leases}
            else:
                continue
            result.append((req.actor, req.queue_state(), tuple(sorted(blockers))))
        return tuple(result)

    def digest(self) -> tuple:
        pools = tuple(
            (k, self.pool(k), tuple(sorted(p.generations.items())))
            for k, p in sorted(self._pools.items())
        )
        objects = tuple(
            (ref, obj.owner, obj.quantity, obj.pending, obj.retiring)
            for ref, obj in sorted(self._objects.items())
        )
        leases = tuple(
            (
                i,
                lease.ref,
                lease.holder,
                lease.mode,
                lease.pending,
                lease.released,
                tuple(sorted(lease.uses)),
            )
            for i, lease in sorted(self._leases.items())
        )
        return pools, objects, leases, self.waiting()
