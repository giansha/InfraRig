"""Two-tier (L1/L2) cache backed by kernel capacity pools, SlotCache and leases."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from infrarig.assembly import Binding
from .cache import SlotCache
from infrarig.core.capacity import (
    Acquire,
    Allocate,
    Borrow,
    Denied,
    Granted,
    ObjectRef,
    Release,
    Retire,
)
from infrarig.core.events import Emit, Finished, Fixed, Message, Publish, Start
from infrarig.core.rates import Flow

_ACTIONS = frozenset({"get", "put", "probe", "pin", "unpin", "evict"})
_OUTCOMES = frozenset(
    {"l1_hit", "l2_hit", "l2_restore", "populated", "miss", "pinned", "unpinned", "evicted"}
)


def _id_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def validate_cache_op(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 5
        or not _id_str(payload[0])
        or payload[1] not in _ACTIONS
        or not isinstance(payload[2], str)
        or not payload[2].strip()
        or not _nonneg_int(payload[3])
        or not _nonneg_int(payload[4])
    ):
        raise ValueError("expected (op_id, action, key, units>=0, bytes>=0)")
    if payload[1] in ("get", "put") and not _pos_int(payload[3]):
        raise ValueError(f"action {payload[1]!r} requires positive integer units")


def validate_cache_slice(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 7
        or not _id_str(payload[0])
        or not isinstance(payload[1], str)
        or not payload[1].strip()
        or payload[2] not in _OUTCOMES
        or not _nonneg_int(payload[3])
        or not _nonneg_int(payload[4])
        or (payload[5] is not None and not isinstance(payload[5], ObjectRef))
        or not _nonneg_int(payload[6])
    ):
        raise ValueError(
            "expected (op_id, key, outcome, units>=0, transferred_bytes>=0, ref|None, version>=0)"
        )


def cache_driver(ctx: Binding):
    """External workload driver and completion collector for tiered_cache@1."""
    if ctx.params:
        raise ValueError("cache_driver has no parameters")

    def react(state, event, view):
        pending, done = state or ({}, {})
        if isinstance(event, Message) and event.port == "arrive":
            op_id = event.payload[0]
            if op_id in pending or op_id in done:
                raise ValueError(f"duplicate cache op_id {op_id!r}")
            return ({**pending, op_id: event.payload}, done), (Emit("request", event.payload),)
        if isinstance(event, Message) and event.port == "result":
            op_id, key, outcome, units, transferred, _, _ = event.payload
            if op_id not in pending:
                raise ValueError(f"unmatched cache result {op_id!r}")
            nxt = dict(pending)
            nxt.pop(op_id)
            record = {
                "key": key,
                "outcome": outcome,
                "units": units,
                "transferred_bytes": transferred,
                "completed_ns": view.now,
            }
            return (nxt, {**done, op_id: record}), ()
        raise RuntimeError(f"unexpected cache_driver event {event!r}")

    return react


def driver_report(state, params: dict) -> dict:
    pending, done = state or ({}, {})
    if pending:
        raise RuntimeError(f"unfinished cache operations: {sorted(pending)}")
    return {"completed": done}


@dataclass(frozen=True, slots=True)
class _Meta:
    units: int
    size_bytes: int
    version: int


@dataclass(frozen=True, slots=True)
class _PendingOp:
    kind: str  # "put_l1" | "restore_l1" | "pin_l1" | "wt_l2" | "wb_l2"
    op_id: str
    key: str
    units: int
    size_bytes: int
    l1_ref: ObjectRef | None = None
    l2_ref: ObjectRef | None = None


@dataclass(frozen=True, slots=True)
class _ActiveTransfer:
    kind: str  # "restore_setup" | "restore" | "wt" | "wb_setup" | "wb"
    op_id: str
    key: str
    units: int
    size_bytes: int
    l1_ref: ObjectRef
    l1_lease: int
    l2_ref: ObjectRef
    l2_lease: int


@dataclass(frozen=True, slots=True)
class _CacheState:
    l1: SlotCache = field(default_factory=SlotCache)
    l2: SlotCache = field(default_factory=SlotCache)
    l1_lru: tuple[str, ...] = ()
    l2_lru: tuple[str, ...] = ()
    meta: dict[str, _Meta] = field(default_factory=dict)
    l1_dirty: frozenset[str] = frozenset()
    writing_back: frozenset[str] = frozenset()
    restoring: frozenset[str] = frozenset()
    putting: frozenset[str] = frozenset()
    wt_in_flight: frozenset[str] = frozenset()
    l1_hits_by_key: dict[str, int] = field(default_factory=dict)
    pins: dict[str, tuple[str, int]] = field(default_factory=dict)  # op_id -> (key, read_lease)
    pin_by_key: dict[str, tuple[str, ...]] = field(default_factory=dict)  # key -> (pin_op_id, ...)
    pending_acquires: dict[tuple[str, int], _PendingOp] = field(default_factory=dict)
    active_transfers: dict[str, _ActiveTransfer] = field(default_factory=dict)
    blocked: tuple[tuple, ...] = ()  # queued raw cache_op payloads waiting on capacity/restore
    attempts: int = 0
    next_version: int = 1
    l1_hits: int = 0
    l2_hits: int = 0
    l2_restores: int = 0
    misses: int = 0
    puts: int = 0
    put_skipped: int = 0
    l1_evictions: int = 0
    l2_evictions: int = 0
    writebacks: int = 0
    write_throughs: int = 0
    restored_bytes: int = 0
    written_back_bytes: int = 0
    peak_l1_pages: int = 0
    peak_l1_bytes: int = 0
    peak_l2_pages: int = 0
    peak_l2_bytes: int = 0


def _touch(lru: tuple[str, ...], key: str) -> tuple[str, ...]:
    return (*(k for k in lru if k != key), key)


def _drop_lru(lru: tuple[str, ...], key: str) -> tuple[str, ...]:
    return tuple(k for k in lru if k != key)


def _with_cache_peaks(state: _CacheState) -> _CacheState:
    l1_pages = sum(entry.units for _, entry in state.l1.entries)
    l1_bytes = sum(state.meta[k].size_bytes for k, _ in state.l1.entries if k in state.meta)
    l2_pages = sum(entry.units for _, entry in state.l2.entries)
    l2_bytes = sum(state.meta[k].size_bytes for k, _ in state.l2.entries if k in state.meta)
    return replace(
        state,
        peak_l1_pages=max(state.peak_l1_pages, l1_pages),
        peak_l1_bytes=max(state.peak_l1_bytes, l1_bytes),
        peak_l2_pages=max(state.peak_l2_pages, l2_pages),
        peak_l2_bytes=max(state.peak_l2_bytes, l2_bytes),
    )


def tiered_cache(ctx: Binding):
    """Two-tier LRU cache (L1 GPU / L2 Host) with lease-protected eviction, pinning, and async I/O.

    Mathematical Model:
        Maintains L1 and L2 ``SlotCache`` indices over kernel ``l1_pool`` and ``l2_pool`` page pools
        with independent LRU orderings:
        - ``probe`` / L1 ``get``: non-blocking ``0`` ns metadata lookup (increments hit/miss stats).
        - ``get`` on L1 miss + L2 hit: evicts unpinned clean/write-back L1 LRU victims to reclaim
          ``hit2.units`` free pages, acquires ``Borrow(L2, READ) + Allocate(L1, units)``, runs
          optional ``Fixed(restore_overhead_ns)`` then ``Flow(size_bytes, ((restore_link, 1),))``,
          publishes L1 version, releases leases, and wakes coalesced blocked waiters as L1 hits.
        - ``put``: writes L1; ``write_through`` initiates L1->L2 copy on ``evict_link`` under a
          ``Borrow(READ)`` lease (either immediately on ``put`` when ``write_through_min_hits=0``,
          or deferred until a key reaches ``>= write_through_min_hits`` L1 hits when ``>= 1``).
          Setting ``write_through_async=True`` explicitly marks non-blocking background backup
          under the ``Borrow(READ)`` lease so L1 cannot evict the block until backup completes
          while ``evict_link`` shares bandwidth with concurrent DMA transfers.
          ``write_back`` marks L1 dirty and defers L1->L2 write-back
          (``Fixed(evict_overhead_ns) + Flow(size_bytes + aux_state_bytes_per_entry,
          ((evict_link, 1),))``) until L1 eviction pressure targets that victim.
        - ``aux_state_bytes_per_entry`` adds fixed auxiliary checkpoint bytes to every L1->L2 and
          L2->L1 transfer ``Flow`` (``0`` = KV pages only).
        - Pinned blocks (active ``Borrow(READ)`` leases) cannot be evicted until ``unpin``.

    Reference(s):
        - Prefix-sharing multi-tier GPU/Host KV cache hierarchy with lease-protected eviction
          and deferred/threshold write-through admission (two-queue / hit-threshold admission).

    Applicability:
        L1 GPU + L2 Host (or remote staging) hierarchical KV prefix caching sharing PCIe/NIC links
        with other DMA users (e.g., ``batch_transfer_op@1``).

    Simplifications & Omissions:
        - Keys map to flat page-aligned cache entries rather than character/token radix trie nodes
          capable of partial suffix reuse within a single key (use ``radix_prefix_cache@1`` for
          hierarchical prefix reuse).
        - L1/L2 eviction and LRU metadata scan take zero host CPU cycles (attach explicit host thread
          overheads separately if modeling host eviction stalls like synchronous heap rebuilds).
        - Models strict L1<->L2 transfers (no native L3 storage tier or async speculative prefetch
          cancellation inside one actor).
    """
    required = {"write_policy", "restore_overhead_ns", "evict_overhead_ns"}
    optional = {"write_through_min_hits", "write_through_async", "aux_state_bytes_per_entry"}
    p = ctx.params
    if (
        not (required <= p.keys() <= (required | optional))
        or p["write_policy"] not in ("none", "write_through", "write_back")
        or not _nonneg_int(p["restore_overhead_ns"])
        or not _nonneg_int(p["evict_overhead_ns"])
        or not _nonneg_int(p.get("write_through_min_hits", 0))
        or not isinstance(p.get("write_through_async", False), bool)
        or not _nonneg_int(p.get("aux_state_bytes_per_entry", 0))
    ):
        raise ValueError("invalid tiered_cache parameters")

    write_policy = p["write_policy"]
    restore_overhead = p["restore_overhead_ns"]
    evict_overhead = p["evict_overhead_ns"]
    write_through_min_hits = p.get("write_through_min_hits", 0)
    write_through_async = p.get("write_through_async", False)
    aux_state_bytes = p.get("aux_state_bytes_per_entry", 0)
    _ = write_through_async
    l1_pool = ctx.resources["l1_pool"]
    l2_pool = ctx.resources["l2_pool"]
    restore_link = ctx.resources["restore_link"]
    evict_link = ctx.resources["evict_link"]
    actor = ctx.actor

    def _next_attempt(state: _CacheState, tag: str) -> tuple[_CacheState, tuple[str, int]]:
        num = state.attempts + 1
        return replace(state, attempts=num), (f"{actor}:{tag}", num)

    def _evict_l2_for(state: _CacheState, units: int, exclude: str, view):
        """Evict unpinned LRU entries from L2 until enough free pages exist or none remain."""
        effects = []
        free = view.pool(l2_pool).free
        l2 = state.l2
        l2_lru = state.l2_lru
        evicted = state.l2_evictions
        for victim in tuple(l2_lru):
            if free >= units:
                break
            if victim == exclude:
                continue
            entry = l2._find(victim)
            if entry is None:
                l2_lru = _drop_lru(l2_lru, victim)
                continue
            nxt_l2, retire = l2.evict(victim, view)
            if retire is not None:
                l2 = nxt_l2
                l2_lru = _drop_lru(l2_lru, victim)
                effects.append(retire)
                free += entry.units
                evicted += 1
        return replace(state, l2=l2, l2_lru=l2_lru, l2_evictions=evicted), effects, free

    def _start_writeback(state: _CacheState, victim: str, view):
        """Kick off async L1->L2 write-back for a dirty L1 victim."""
        entry = state.l1._find(victim)
        meta = state.meta[victim]
        assert entry is not None
        state, l2_effects, _ = _evict_l2_for(state, entry.units, victim, view)
        state, attempt = _next_attempt(state, "wb")
        op_id = f"wb_{attempt[1]}"
        pending = dict(state.pending_acquires)
        pending[attempt] = _PendingOp(
            kind="wb_l2",
            op_id=op_id,
            key=victim,
            units=entry.units,
            size_bytes=meta.size_bytes,
            l1_ref=entry.ref,
        )
        state = replace(
            state,
            writing_back=state.writing_back | {victim},
            pending_acquires=pending,
        )
        claims = (Borrow(entry.ref, "READ"), Allocate(l2_pool, entry.units))
        return state, [
            *l2_effects,
            Acquire(attempt, claims, mode="ATOMIC", on_busy="REJECT"),
        ]

    def _free_l1_for(
        state: _CacheState,
        units: int,
        exclude: str,
        view,
        *,
        extra_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        """Try to free enough L1 pages; starts dirty write-backs if needed."""
        effects = []
        free = view.pool(l1_pool).free + extra_free
        rel = released_reads or {}
        l1 = state.l1
        l1_lru = state.l1_lru
        l1_dirty = state.l1_dirty
        l1_hits_by_key = state.l1_hits_by_key
        evicted = state.l1_evictions
        wb_started = False

        for victim in tuple(l1_lru):
            if free >= units:
                break
            if victim == exclude or victim in state.writing_back:
                continue
            entry = l1._find(victim)
            if entry is None:
                l1_lru = _drop_lru(l1_lru, victim)
                continue
            obj = view.object(entry.ref)
            if obj is None or obj.retiring or obj.has_writer:
                continue
            effective_readers = obj.reader_count - rel.get(entry.ref, 0)
            if effective_readers > 0:
                continue
            needs_wb = (
                write_policy == "write_back"
                and victim in l1_dirty
                and state.l2._find(victim) is None
            )
            if needs_wb:
                state = replace(
                    state,
                    l1=l1,
                    l1_lru=l1_lru,
                    l1_dirty=l1_dirty,
                    l1_hits_by_key=l1_hits_by_key,
                    l1_evictions=evicted,
                )
                state, wb_eff = _start_writeback(state, victim, view)
                effects.extend(wb_eff)
                wb_started = True
                l1, l1_lru, l1_dirty, l1_hits_by_key, evicted = (
                    state.l1,
                    state.l1_lru,
                    state.l1_dirty,
                    state.l1_hits_by_key,
                    state.l1_evictions,
                )
                continue
            if rel.get(entry.ref, 0) == 0:
                nxt_l1, retire = l1.evict(victim, view)
            else:
                remaining = tuple(pair for pair in l1.entries if pair[0] != victim)
                nxt_l1, retire = SlotCache(remaining), Retire(entry.ref)
            if retire is not None:
                l1 = nxt_l1
                l1_lru = _drop_lru(l1_lru, victim)
                l1_dirty = l1_dirty - {victim}
                if victim in l1_hits_by_key:
                    l1_hits_by_key = {k: v for k, v in l1_hits_by_key.items() if k != victim}
                effects.append(retire)
                free += entry.units
                evicted += 1

        state = replace(
            state,
            l1=l1,
            l1_lru=l1_lru,
            l1_dirty=l1_dirty,
            l1_hits_by_key=l1_hits_by_key,
            l1_evictions=evicted,
        )
        return state, effects, free, wb_started

    def _schedule_write_through(
        state: _CacheState,
        op_id: str,
        key: str,
        units: int,
        size_bytes: int,
        l1_ref: ObjectRef,
        view,
    ):
        """Launch L1->L2 write-through copy under a shared READ lease if not already resident/in-flight."""
        if (
            write_policy != "write_through"
            or key in state.wt_in_flight
            or key in state.writing_back
        ):
            return state, []
        old_l2 = state.l2._find(key)
        if old_l2 is not None and old_l2.units >= units:
            return state, []
        effects: list = []
        if old_l2 is not None:
            nxt_l2, retire_l2 = state.l2.evict(key, view)
            if retire_l2 is not None:
                state = replace(state, l2=nxt_l2, l2_lru=_drop_lru(state.l2_lru, key))
                effects.append(retire_l2)
            else:
                return state, []
        state, l2_eff, _ = _evict_l2_for(state, units, key, view)
        effects.extend(l2_eff)
        state, wt_attempt = _next_attempt(state, "wt")
        wt_pending = {
            **state.pending_acquires,
            wt_attempt: _PendingOp("wt_l2", op_id, key, units, size_bytes, l1_ref=l1_ref),
        }
        state = replace(
            state,
            wt_in_flight=state.wt_in_flight | {key},
            pending_acquires=wt_pending,
        )
        claims = (Borrow(l1_ref, "READ"), Allocate(l2_pool, units))
        effects.append(Acquire(wt_attempt, claims, mode="ATOMIC", on_busy="REJECT"))
        return state, effects

    def _handle_op(
        state: _CacheState,
        payload: tuple,
        view,
        *,
        extra_l1_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        op_id, action, key, units, size_bytes = payload

        if action == "probe":
            hit1 = state.l1.lookup(key, view)
            if hit1 is not None:
                return replace(state, l1_hits=state.l1_hits + 1), [
                    Emit("result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version))
                ]
            hit2 = state.l2.lookup(key, view)
            if hit2 is not None:
                return replace(state, l2_hits=state.l2_hits + 1), [
                    Emit("result", (op_id, key, "l2_hit", hit2.units, 0, hit2.ref, hit2.version))
                ]
            return replace(state, misses=state.misses + 1), [
                Emit("result", (op_id, key, "miss", units, 0, None, 0))
            ]

        if action == "pin":
            hit1 = state.l1.lookup(key, view)
            if hit1 is None:
                return replace(state, misses=state.misses + 1), [
                    Emit("result", (op_id, key, "miss", units, 0, None, 0))
                ]
            state, attempt = _next_attempt(state, "pin")
            pending = dict(state.pending_acquires)
            pending[attempt] = _PendingOp("pin_l1", op_id, key, hit1.units, 0, l1_ref=hit1.ref)
            state = replace(state, l1_lru=_touch(state.l1_lru, key), pending_acquires=pending)
            return state, [Acquire(attempt, (Borrow(hit1.ref, "READ"),), mode="ATOMIC")]

        if action == "unpin":
            key_pins = state.pin_by_key.get(key, ())
            if not key_pins:
                raise ValueError(f"no active pin on key {key!r} for {actor}")
            pin_op = key_pins[0]
            pins = dict(state.pins)
            _, lease = pins.pop(pin_op)
            pin_by_key = dict(state.pin_by_key)
            if len(key_pins) == 1:
                del pin_by_key[key]
            else:
                pin_by_key[key] = key_pins[1:]
            state = replace(state, pins=pins, pin_by_key=pin_by_key)
            effects = [
                Release(lease),
                Emit("result", (op_id, key, "unpinned", 0, 0, None, 0)),
            ]
            return state, effects

        if action == "evict":
            base_free = view.pool(l1_pool).free
            target = base_free + units
            state, evict_eff, after_free, wb_started = _free_l1_for(
                state,
                target,
                "",
                view,
                extra_free=extra_l1_free,
                released_reads=released_reads,
            )
            freed = max(0, after_free - base_free)
            if freed == 0 and wb_started:
                return replace(state, blocked=(*state.blocked, payload)), evict_eff
            return state, [
                *evict_eff,
                Emit("result", (op_id, key, "evicted", freed, 0, None, 0)),
            ]

        if action == "get":
            if key in state.putting:
                return replace(state, blocked=(*state.blocked, payload)), []
            hit1 = state.l1.lookup(key, view)
            if hit1 is not None:
                hits = state.l1_hits_by_key.get(key, 0) + 1
                state = replace(
                    state,
                    l1_lru=_touch(state.l1_lru, key),
                    l1_hits=state.l1_hits + 1,
                    l1_hits_by_key={**state.l1_hits_by_key, key: hits},
                )
                effects: list = [
                    Emit("result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version))
                ]
                if (
                    write_policy == "write_through"
                    and write_through_min_hits >= 1
                    and hits >= write_through_min_hits
                ):
                    meta_bytes = state.meta[key].size_bytes if key in state.meta else size_bytes
                    state, wt_eff = _schedule_write_through(
                        state, op_id, key, hit1.units, meta_bytes, hit1.ref, view
                    )
                    effects.extend(wt_eff)
                return state, effects
            if key in state.restoring:
                return replace(state, blocked=(*state.blocked, payload)), []
            hit2 = state.l2.lookup(key, view)
            if hit2 is None:
                return replace(state, misses=state.misses + 1), [
                    Emit("result", (op_id, key, "miss", units, 0, None, 0))
                ]
            if hit2.units > view.pool(l1_pool).capacity:
                raise RuntimeError(f"{actor}: restore units exceed l1_pool capacity")
            meta_bytes = state.meta[key].size_bytes if key in state.meta else size_bytes
            state, evict_eff, free, wb_started = _free_l1_for(
                state,
                hit2.units,
                key,
                view,
                extra_free=extra_l1_free,
                released_reads=released_reads,
            )
            if free < hit2.units:
                if (
                    not wb_started
                    and not state.writing_back
                    and not state.pins
                    and not state.active_transfers
                ):
                    l1_owned = sum(e.units for _, e in state.l1.entries)
                    if view.pool(l1_pool).capacity - free > l1_owned:
                        return replace(state, misses=state.misses + 1), [
                            *evict_eff,
                            Emit("result", (op_id, key, "miss", units, 0, None, 0)),
                        ]
                    raise RuntimeError(f"{actor}: cannot free L1 space for {key!r}")
                return replace(state, blocked=(*state.blocked, payload)), evict_eff
            state, attempt = _next_attempt(state, "restore")
            pending = dict(state.pending_acquires)
            pending[attempt] = _PendingOp(
                "restore_l1", op_id, key, hit2.units, meta_bytes, l2_ref=hit2.ref
            )
            state = replace(
                state,
                l2_lru=_touch(state.l2_lru, key),
                restoring=state.restoring | {key},
                pending_acquires=pending,
            )
            claims = (Borrow(hit2.ref, "READ"), Allocate(l1_pool, hit2.units))
            return state, [
                *evict_eff,
                Acquire(attempt, claims, mode="ATOMIC", on_busy="REJECT"),
            ]

        if action == "put":
            if key in state.restoring or key in state.writing_back or key in state.putting:
                return replace(state, blocked=(*state.blocked, payload)), []
            replace_eff: list = []
            reclaimed = 0
            hit1 = state.l1.lookup(key, view)
            if hit1 is not None:
                if units <= hit1.units:
                    state = replace(state, l1_lru=_touch(state.l1_lru, key))
                    return state, [
                        Emit(
                            "result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version)
                        )
                    ]
                obj = view.object(hit1.ref)
                rel = released_reads or {}
                eff_readers = (obj.reader_count - rel.get(hit1.ref, 0)) if obj else 0
                if obj is None or obj.retiring or obj.has_writer or eff_readers > 0:
                    state = replace(state, l1_lru=_touch(state.l1_lru, key))
                    return state, [
                        Emit(
                            "result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version)
                        )
                    ]
                if units > view.pool(l1_pool).capacity:
                    return replace(state, put_skipped=state.put_skipped + 1), [
                        Emit(
                            "result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version)
                        )
                    ]
                remaining = tuple(pair for pair in state.l1.entries if pair[0] != key)
                state = replace(
                    state,
                    l1=SlotCache(remaining),
                    l1_lru=_drop_lru(state.l1_lru, key),
                    l1_dirty=state.l1_dirty - {key},
                    l1_hits_by_key={k: v for k, v in state.l1_hits_by_key.items() if k != key},
                )
                replace_eff.append(Retire(hit1.ref))
                reclaimed = hit1.units
            if units > view.pool(l1_pool).capacity:
                raise RuntimeError(f"{actor}: put units exceed l1_pool capacity")
            state, evict_eff, free, wb_started = _free_l1_for(
                state,
                units,
                key,
                view,
                extra_free=extra_l1_free + reclaimed,
                released_reads=released_reads,
            )
            if free < units:
                if (
                    not wb_started
                    and not state.writing_back
                    and not state.pins
                    and not state.active_transfers
                ):
                    l1_owned = sum(e.units for _, e in state.l1.entries)
                    if view.pool(l1_pool).capacity - free > l1_owned:
                        return replace(state, put_skipped=state.put_skipped + 1), [
                            *replace_eff,
                            *evict_eff,
                            Emit("result", (op_id, key, "miss", 0, 0, None, 0)),
                        ]
                    raise RuntimeError(f"{actor}: cannot free L1 space for {key!r}")
                return replace(state, blocked=(*state.blocked, payload)), [*replace_eff, *evict_eff]
            state, attempt = _next_attempt(state, "put")
            pending = dict(state.pending_acquires)
            pending[attempt] = _PendingOp("put_l1", op_id, key, units, size_bytes)
            state = replace(state, putting=state.putting | {key}, pending_acquires=pending)
            return state, [
                *replace_eff,
                *evict_eff,
                Acquire(attempt, (Allocate(l1_pool, units),), mode="ATOMIC", on_busy="REJECT"),
            ]

        raise ValueError(f"unsupported cache action {action!r}")

    def _retry_blocked(
        state: _CacheState,
        view,
        *,
        extra_l1_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        if not state.blocked:
            return state, []
        queued = state.blocked
        state = replace(state, blocked=())
        effects = []
        rem_extra = extra_l1_free
        for payload in queued:
            before_pending = len(state.pending_acquires)
            state, more = _handle_op(
                state,
                payload,
                view,
                extra_l1_free=rem_extra,
                released_reads=released_reads,
            )
            effects.extend(more)
            if len(state.pending_acquires) > before_pending:
                rem_extra = max(0, rem_extra - payload[3])
        return state, effects

    def _start_transfer(
        kind: str,
        op_id: str,
        key: str,
        units: int,
        size_bytes: int,
        l1_ref,
        l1_lease,
        l2_ref,
        l2_lease,
    ):
        xfer_bytes = size_bytes + aux_state_bytes
        if kind == "restore":
            if restore_overhead > 0:
                name = f"{actor}:{op_id}:restore_setup"
                return (
                    name,
                    _ActiveTransfer(
                        "restore_setup",
                        op_id,
                        key,
                        units,
                        xfer_bytes,
                        l1_ref,
                        l1_lease,
                        l2_ref,
                        l2_lease,
                    ),
                    Start(
                        name,
                        Fixed(restore_overhead),
                        (l1_lease, l2_lease),
                        correlation_ids=(op_id,),
                    ),
                )
            name = f"{actor}:{op_id}:restore"
            work = Flow(xfer_bytes, ((restore_link, 1),)) if xfer_bytes > 0 else Fixed(0)
            return (
                name,
                _ActiveTransfer(
                    "restore", op_id, key, units, xfer_bytes, l1_ref, l1_lease, l2_ref, l2_lease
                ),
                Start(name, work, (l1_lease, l2_lease), correlation_ids=(op_id,)),
            )
        if kind == "wb":
            if evict_overhead > 0:
                name = f"{actor}:{op_id}:evict_setup"
                return (
                    name,
                    _ActiveTransfer(
                        "wb_setup",
                        op_id,
                        key,
                        units,
                        xfer_bytes,
                        l1_ref,
                        l1_lease,
                        l2_ref,
                        l2_lease,
                    ),
                    Start(
                        name, Fixed(evict_overhead), (l1_lease, l2_lease), correlation_ids=(op_id,)
                    ),
                )
            name = f"{actor}:{op_id}:writeback"
            work = Flow(xfer_bytes, ((evict_link, 1),)) if xfer_bytes > 0 else Fixed(0)
            return (
                name,
                _ActiveTransfer(
                    "wb", op_id, key, units, xfer_bytes, l1_ref, l1_lease, l2_ref, l2_lease
                ),
                Start(name, work, (l1_lease, l2_lease), correlation_ids=(op_id,)),
            )
        name = f"{actor}:{op_id}:write_through"
        work = Flow(xfer_bytes, ((evict_link, 1),)) if xfer_bytes > 0 else Fixed(0)
        return (
            name,
            _ActiveTransfer(
                "wt", op_id, key, units, xfer_bytes, l1_ref, l1_lease, l2_ref, l2_lease
            ),
            Start(name, work, (l1_lease, l2_lease), correlation_ids=(op_id,)),
        )

    def react(state: _CacheState | None, event, view):
        cur = state or _CacheState()

        if isinstance(event, Message) and event.port == "request":
            released = None
            if event.payload[1] == "unpin":
                entry = cur.l1._find(event.payload[2])
                if entry is not None:
                    released = {entry.ref: 1}
            cur, effects = _handle_op(cur, event.payload, view)
            if event.payload[1] == "unpin":
                cur, more = _retry_blocked(cur, view, released_reads=released)
                effects.extend(more)
            return cur, tuple(effects)

        if isinstance(event, Granted):
            pending = dict(cur.pending_acquires)
            req = pending.pop(event.attempt, None)
            if req is None:
                raise RuntimeError(f"unexpected Granted {event!r} for {actor}")
            cur = replace(cur, pending_acquires=pending)

            if req.kind == "pin_l1":
                (read_lease,) = event.leases
                pins = {**cur.pins, req.op_id: (req.key, read_lease)}
                pin_by_key = dict(cur.pin_by_key)
                pin_by_key[req.key] = (*pin_by_key.get(req.key, ()), req.op_id)
                entry = cur.l1._find(req.key)
                assert entry is not None
                cur = replace(cur, pins=pins, pin_by_key=pin_by_key)
                return cur, (
                    Emit(
                        "result",
                        (req.op_id, req.key, "pinned", entry.units, 0, entry.ref, entry.version),
                    ),
                )

            if req.kind == "put_l1":
                (l1_ref,) = event.allocations
                (l1_write,) = event.leases
                ver = cur.next_version
                meta = {**cur.meta, req.key: _Meta(req.units, req.size_bytes, ver)}
                l1 = cur.l1.install(req.key, l1_ref, ver, req.units)
                l1_dirty = (
                    cur.l1_dirty | {req.key} if write_policy == "write_back" else cur.l1_dirty
                )
                cur = _with_cache_peaks(
                    replace(
                        cur,
                        l1=l1,
                        l1_lru=_touch(cur.l1_lru, req.key),
                        meta=meta,
                        l1_dirty=l1_dirty,
                        putting=cur.putting - {req.key},
                        next_version=ver + 1,
                        puts=cur.puts + 1,
                    )
                )
                effects = [
                    Publish(l1_ref, ver, (actor,)),
                    Release(l1_write),
                    Emit("result", (req.op_id, req.key, "populated", req.units, 0, l1_ref, ver)),
                ]
                other_blocked = []
                for payload in cur.blocked:
                    if payload[2] == req.key and payload[1] == "get":
                        cur = replace(cur, l1_hits=cur.l1_hits + 1)
                        effects.append(
                            Emit(
                                "result",
                                (payload[0], req.key, "l1_hit", req.units, 0, l1_ref, ver),
                            )
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                if write_policy == "write_through" and write_through_min_hits == 0:
                    cur, wt_eff = _schedule_write_through(
                        cur, req.op_id, req.key, req.units, req.size_bytes, l1_ref, view
                    )
                    effects.extend(wt_eff)
                return cur, tuple(effects)

            if req.kind == "restore_l1":
                (l1_ref,) = event.allocations
                l2_read, l1_write = event.leases
                assert req.l2_ref is not None
                name, xfer, start = _start_transfer(
                    "restore",
                    req.op_id,
                    req.key,
                    req.units,
                    req.size_bytes,
                    l1_ref,
                    l1_write,
                    req.l2_ref,
                    l2_read,
                )
                active = {**cur.active_transfers, name: xfer}
                return replace(cur, active_transfers=active), (start,)

            if req.kind in ("wt_l2", "wb_l2"):
                (l2_ref,) = event.allocations
                l1_read, l2_write = event.leases
                assert req.l1_ref is not None
                mode = "wt" if req.kind == "wt_l2" else "wb"
                name, xfer, start = _start_transfer(
                    mode,
                    req.op_id,
                    req.key,
                    req.units,
                    req.size_bytes,
                    req.l1_ref,
                    l1_read,
                    l2_ref,
                    l2_write,
                )
                active = {**cur.active_transfers, name: xfer}
                return replace(cur, active_transfers=active), (start,)

            raise RuntimeError(f"unknown pending op {req.kind!r}")

        if isinstance(event, Denied):
            pending = dict(cur.pending_acquires)
            req = pending.pop(event.attempt, None)
            if req is None:
                raise RuntimeError(f"unexpected Denied {event!r} for {actor}")
            cur = replace(cur, pending_acquires=pending)
            if event.reason == "IMPOSSIBLE":
                raise RuntimeError(f"{actor}: pool capacity insufficient for {req.key!r}")

            if req.kind == "restore_l1":
                cur = replace(cur, restoring=cur.restoring - {req.key})
                raw = (req.op_id, "get", req.key, req.units, req.size_bytes)
                cur, eff = _handle_op(cur, raw, view)
                return cur, tuple(eff)

            if req.kind == "put_l1":
                cur = replace(cur, putting=cur.putting - {req.key})
                raw = (req.op_id, "put", req.key, req.units, req.size_bytes)
                cur, eff = _handle_op(cur, raw, view)
                if req.key not in cur.putting:
                    cur, more = _retry_blocked(cur, view)
                    eff.extend(more)
                return cur, tuple(eff)

            if req.kind in ("wt_l2", "wb_l2"):
                cur, l2_eff, free = _evict_l2_for(cur, req.units, req.key, view)
                if req.units > view.pool(l2_pool).capacity:
                    raise RuntimeError(f"{actor}: l2_pool capacity insufficient for {req.key!r}")
                cur, retry_attempt = _next_attempt(cur, "l2retry")
                pending = {**cur.pending_acquires, retry_attempt: req}
                assert req.l1_ref is not None
                claims = (Borrow(req.l1_ref, "READ"), Allocate(l2_pool, req.units))
                on_busy = "WAIT" if free < req.units else "REJECT"
                return replace(cur, pending_acquires=pending), (
                    *l2_eff,
                    Acquire(retry_attempt, claims, mode="ATOMIC", on_busy=on_busy),
                )

            raise RuntimeError(f"{actor}: denied {req.kind!r} ({event.reason})")

        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            active = dict(cur.active_transfers)
            xfer = active.pop(event.activity_id, None)
            if xfer is None:
                raise RuntimeError(f"unexpected Finished {event!r} for {actor}")
            cur = replace(cur, active_transfers=active)

            if xfer.kind == "restore_setup":
                name = f"{actor}:{xfer.op_id}:restore"
                work = (
                    Flow(xfer.size_bytes, ((restore_link, 1),)) if xfer.size_bytes > 0 else Fixed(0)
                )
                nxt = replace(xfer, kind="restore")
                cur = replace(cur, active_transfers={**cur.active_transfers, name: nxt})
                return cur, (
                    Start(
                        name, work, (xfer.l1_lease, xfer.l2_lease), correlation_ids=(xfer.op_id,)
                    ),
                )

            if xfer.kind == "wb_setup":
                name = f"{actor}:{xfer.op_id}:writeback"
                work = (
                    Flow(xfer.size_bytes, ((evict_link, 1),)) if xfer.size_bytes > 0 else Fixed(0)
                )
                nxt = replace(xfer, kind="wb")
                cur = replace(cur, active_transfers={**cur.active_transfers, name: nxt})
                return cur, (
                    Start(
                        name, work, (xfer.l1_lease, xfer.l2_lease), correlation_ids=(xfer.op_id,)
                    ),
                )

            if xfer.kind == "restore":
                ver = cur.next_version
                l1 = cur.l1.install(xfer.key, xfer.l1_ref, ver, xfer.units)
                cur = _with_cache_peaks(
                    replace(
                        cur,
                        l1=l1,
                        l1_lru=_touch(cur.l1_lru, xfer.key),
                        restoring=cur.restoring - {xfer.key},
                        next_version=ver + 1,
                        l2_restores=cur.l2_restores + 1,
                        restored_bytes=cur.restored_bytes + xfer.size_bytes,
                    )
                )
                effects = [
                    Publish(xfer.l1_ref, ver, (actor,)),
                    Release(xfer.l1_lease),
                    Release(xfer.l2_lease),
                    Emit(
                        "result",
                        (
                            xfer.op_id,
                            xfer.key,
                            "l2_restore",
                            xfer.units,
                            xfer.size_bytes,
                            xfer.l1_ref,
                            ver,
                        ),
                    ),
                ]
                # Coalesced waiters for the same key wait for the published slot to become Ready;
                # re-check blocked ops only if they target other keys, or re-emit on next turn.
                other_blocked = []
                for payload in cur.blocked:
                    if payload[2] == xfer.key and payload[1] == "get":
                        cur = replace(cur, l1_hits=cur.l1_hits + 1)
                        effects.append(
                            Emit(
                                "result",
                                (
                                    payload[0],
                                    xfer.key,
                                    "l1_hit",
                                    xfer.units,
                                    0,
                                    xfer.l1_ref,
                                    ver,
                                ),
                            )
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                cur, more = _retry_blocked(cur, view)
                effects.extend(more)
                return cur, tuple(effects)

            if xfer.kind == "wt":
                ver = cur.next_version
                l2 = cur.l2.install(xfer.key, xfer.l2_ref, ver, xfer.units)
                cur = _with_cache_peaks(
                    replace(
                        cur,
                        l2=l2,
                        l2_lru=_touch(cur.l2_lru, xfer.key),
                        wt_in_flight=cur.wt_in_flight - {xfer.key},
                        next_version=ver + 1,
                        write_throughs=cur.write_throughs + 1,
                        written_back_bytes=cur.written_back_bytes + xfer.size_bytes,
                    )
                )
                effects = [
                    Publish(xfer.l2_ref, ver, (actor,)),
                    Release(xfer.l2_lease),
                    Release(xfer.l1_lease),
                ]
                cur, more = _retry_blocked(cur, view, released_reads={xfer.l1_ref: 1})
                effects.extend(more)
                return cur, tuple(effects)

            if xfer.kind == "wb":
                ver = cur.next_version
                l2 = cur.l2.install(xfer.key, xfer.l2_ref, ver, xfer.units)
                remaining_l1 = tuple(pair for pair in cur.l1.entries if pair[0] != xfer.key)
                cur = _with_cache_peaks(
                    replace(
                        cur,
                        l1=SlotCache(remaining_l1),
                        l2=l2,
                        l1_lru=_drop_lru(cur.l1_lru, xfer.key),
                        l2_lru=_touch(cur.l2_lru, xfer.key),
                        l1_dirty=cur.l1_dirty - {xfer.key},
                        l1_hits_by_key={
                            k: v for k, v in cur.l1_hits_by_key.items() if k != xfer.key
                        },
                        writing_back=cur.writing_back - {xfer.key},
                        next_version=ver + 1,
                        l1_evictions=cur.l1_evictions + 1,
                        writebacks=cur.writebacks + 1,
                        written_back_bytes=cur.written_back_bytes + xfer.size_bytes,
                    )
                )
                effects = [
                    Publish(xfer.l2_ref, ver, (actor,)),
                    Release(xfer.l2_lease),
                    Release(xfer.l1_lease),
                    Retire(xfer.l1_ref),
                ]
                cur, more = _retry_blocked(cur, view, extra_l1_free=xfer.units)
                effects.extend(more)
                return cur, tuple(effects)

        raise RuntimeError(f"unexpected event {event!r} for {actor}")

    return react


def cache_report(state: _CacheState | None, params: dict) -> dict:
    if state is None:
        return {
            "l1_hits": 0,
            "l2_hits": 0,
            "l2_restores": 0,
            "misses": 0,
            "puts": 0,
            "put_skipped": 0,
            "l1_evictions": 0,
            "l2_evictions": 0,
            "writebacks": 0,
            "write_throughs": 0,
            "restored_bytes": 0,
            "written_back_bytes": 0,
            "peak_l1_pages": 0,
            "peak_l1_bytes": 0,
            "peak_l2_pages": 0,
            "peak_l2_bytes": 0,
            "l1_keys": [],
            "l2_keys": [],
        }
    if (
        state.pending_acquires
        or state.active_transfers
        or state.blocked
        or state.writing_back
        or state.restoring
        or state.putting
        or state.wt_in_flight
    ):
        raise RuntimeError("tiered cache did not drain")
    if state.pins:
        raise RuntimeError(f"unreleased cache pins: {sorted(state.pins)}")
    return {
        "l1_hits": state.l1_hits,
        "l2_hits": state.l2_hits,
        "l2_restores": state.l2_restores,
        "misses": state.misses,
        "puts": state.puts,
        "put_skipped": state.put_skipped,
        "l1_evictions": state.l1_evictions,
        "l2_evictions": state.l2_evictions,
        "writebacks": state.writebacks,
        "write_throughs": state.write_throughs,
        "restored_bytes": state.restored_bytes,
        "written_back_bytes": state.written_back_bytes,
        "peak_l1_pages": state.peak_l1_pages,
        "peak_l1_bytes": state.peak_l1_bytes,
        "peak_l2_pages": state.peak_l2_pages,
        "peak_l2_bytes": state.peak_l2_bytes,
        "l1_keys": list(state.l1_lru),
        "l2_keys": list(state.l2_lru),
    }


@dataclass(frozen=True, slots=True)
class _PrefixState:
    l1: SlotCache = field(default_factory=SlotCache)
    l1_lru: tuple[str, ...] = ()
    putting: frozenset[str] = frozenset()
    pins: dict[str, tuple[str, int]] = field(default_factory=dict)
    pin_by_key: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pending_acquires: dict[tuple[str, int], _PendingOp] = field(default_factory=dict)
    blocked: tuple[tuple, ...] = ()
    attempts: int = 0
    next_version: int = 1
    l1_hits: int = 0
    misses: int = 0
    puts: int = 0
    put_skipped: int = 0
    l1_evictions: int = 0
    meta_bytes: dict[str, int] = field(default_factory=dict)
    peak_l1_pages: int = 0
    peak_l1_bytes: int = 0


def prefix_cache(ctx: Binding):
    """Single-tier GPU L1 LRU prefix cache implementing ``cache_op@1`` / ``cache_slice@1``.

    Mathematical Model:
        Equivalent L1-only reduction of ``tiered_cache`` bound solely to ``l1_pool``: ``get`` checks
        L1 readiness via ``SlotCache.lookup`` (returning ``'l1_hit'`` or immediate ``'miss'``);
        ``put`` allocates L1 pages, evicting unpinned L1 LRU victims if needed, and skips (``miss`` /
        ``put_skipped``) if insufficient evictable free pages exist.

    Reference(s):
        SGLang RadixAttention (GPU-resident LRU prefix caching); vLLM Automatic Prefix Caching (APC).

    Applicability:
        Single-tier GPU KV prefix reuse setups without host DRAM offload pools or PCIe restore paths.

    Simplifications & Omissions:
        Flat string key granularity and zero-time host radix lookup overhead; see ``tiered_cache()``.
    """
    if ctx.params:
        raise ValueError("prefix_cache has no parameters")

    l1_pool = ctx.resources["l1_pool"]
    actor = ctx.actor

    def _next_attempt(state: _PrefixState, tag: str) -> tuple[_PrefixState, tuple[str, int]]:
        num = state.attempts + 1
        return replace(state, attempts=num), (f"{actor}:{tag}", num)

    def _free_l1_for(
        state: _PrefixState,
        units: int,
        exclude: str,
        view,
        *,
        extra_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        effects = []
        free = view.pool(l1_pool).free + extra_free
        rel = released_reads or {}
        l1 = state.l1
        l1_lru = state.l1_lru
        evicted = state.l1_evictions
        for victim in tuple(l1_lru):
            if free >= units:
                break
            if victim == exclude:
                continue
            entry = l1._find(victim)
            if entry is None:
                l1_lru = _drop_lru(l1_lru, victim)
                continue
            obj = view.object(entry.ref)
            if obj is None or obj.retiring or obj.has_writer:
                continue
            if obj.reader_count - rel.get(entry.ref, 0) > 0:
                continue
            if rel.get(entry.ref, 0) == 0:
                nxt_l1, retire = l1.evict(victim, view)
            else:
                remaining = tuple(pair for pair in l1.entries if pair[0] != victim)
                nxt_l1, retire = SlotCache(remaining), Retire(entry.ref)
            if retire is not None:
                l1 = nxt_l1
                l1_lru = _drop_lru(l1_lru, victim)
                effects.append(retire)
                free += entry.units
                evicted += 1
        return replace(state, l1=l1, l1_lru=l1_lru, l1_evictions=evicted), effects, free

    def _handle_op(
        state: _PrefixState,
        payload: tuple,
        view,
        *,
        extra_l1_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        op_id, action, key, units, size_bytes = payload

        if action == "probe":
            hit1 = state.l1.lookup(key, view)
            if hit1 is not None:
                return replace(state, l1_hits=state.l1_hits + 1), [
                    Emit("result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version))
                ]
            return replace(state, misses=state.misses + 1), [
                Emit("result", (op_id, key, "miss", units, 0, None, 0))
            ]

        if action == "pin":
            hit1 = state.l1.lookup(key, view)
            if hit1 is None:
                return replace(state, misses=state.misses + 1), [
                    Emit("result", (op_id, key, "miss", units, 0, None, 0))
                ]
            state, attempt = _next_attempt(state, "pin")
            pending = {
                **state.pending_acquires,
                attempt: _PendingOp("pin_l1", op_id, key, hit1.units, 0, l1_ref=hit1.ref),
            }
            state = replace(state, l1_lru=_touch(state.l1_lru, key), pending_acquires=pending)
            return state, [Acquire(attempt, (Borrow(hit1.ref, "READ"),), mode="ATOMIC")]

        if action == "unpin":
            key_pins = state.pin_by_key.get(key, ())
            if not key_pins:
                raise ValueError(f"no active pin on key {key!r} for {actor}")
            pin_op = key_pins[0]
            pins = dict(state.pins)
            _, lease = pins.pop(pin_op)
            pin_by_key = dict(state.pin_by_key)
            if len(key_pins) == 1:
                del pin_by_key[key]
            else:
                pin_by_key[key] = key_pins[1:]
            state = replace(state, pins=pins, pin_by_key=pin_by_key)
            return state, [
                Release(lease),
                Emit("result", (op_id, key, "unpinned", 0, 0, None, 0)),
            ]

        if action == "evict":
            before_free = view.pool(l1_pool).free + extra_l1_free
            state, evict_eff, after_free = _free_l1_for(
                state,
                before_free + units,
                "",
                view,
                extra_free=extra_l1_free,
                released_reads=released_reads,
            )
            freed = max(0, after_free - before_free)
            return state, [
                *evict_eff,
                Emit("result", (op_id, key, "evicted", freed, 0, None, 0)),
            ]

        if action == "get":
            if key in state.putting:
                return replace(state, blocked=(*state.blocked, payload)), []
            hit1 = state.l1.lookup(key, view)
            if hit1 is not None:
                state = replace(state, l1_lru=_touch(state.l1_lru, key), l1_hits=state.l1_hits + 1)
                return state, [
                    Emit("result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version))
                ]
            return replace(state, misses=state.misses + 1), [
                Emit("result", (op_id, key, "miss", units, 0, None, 0))
            ]

        if action == "put":
            if key in state.putting:
                return replace(state, blocked=(*state.blocked, payload)), []
            replace_eff: list = []
            reclaimed = 0
            hit1 = state.l1.lookup(key, view)
            if hit1 is not None:
                if units <= hit1.units:
                    state = replace(state, l1_lru=_touch(state.l1_lru, key))
                    return state, [
                        Emit(
                            "result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version)
                        )
                    ]
                obj = view.object(hit1.ref)
                rel = released_reads or {}
                eff_readers = (obj.reader_count - rel.get(hit1.ref, 0)) if obj else 0
                if (
                    obj is None
                    or obj.retiring
                    or obj.has_writer
                    or eff_readers > 0
                    or units > view.pool(l1_pool).capacity
                ):
                    state = replace(state, l1_lru=_touch(state.l1_lru, key))
                    return state, [
                        Emit(
                            "result", (op_id, key, "l1_hit", hit1.units, 0, hit1.ref, hit1.version)
                        )
                    ]
                remaining = tuple(pair for pair in state.l1.entries if pair[0] != key)
                state = replace(
                    state,
                    l1=SlotCache(remaining),
                    l1_lru=_drop_lru(state.l1_lru, key),
                )
                replace_eff.append(Retire(hit1.ref))
                reclaimed = hit1.units
            if units > view.pool(l1_pool).capacity:
                return replace(state, put_skipped=state.put_skipped + 1), [
                    *replace_eff,
                    Emit("result", (op_id, key, "miss", 0, 0, None, 0)),
                ]
            state, evict_eff, free = _free_l1_for(
                state,
                units,
                key,
                view,
                extra_free=extra_l1_free + reclaimed,
                released_reads=released_reads,
            )
            if free < units:
                return replace(state, put_skipped=state.put_skipped + 1), [
                    *replace_eff,
                    *evict_eff,
                    Emit("result", (op_id, key, "miss", 0, 0, None, 0)),
                ]
            state, attempt = _next_attempt(state, "put")
            pending = {
                **state.pending_acquires,
                attempt: _PendingOp("put_l1", op_id, key, units, size_bytes),
            }
            state = replace(state, putting=state.putting | {key}, pending_acquires=pending)
            return state, [
                *replace_eff,
                *evict_eff,
                Acquire(attempt, (Allocate(l1_pool, units),), mode="ATOMIC", on_busy="REJECT"),
            ]

        raise ValueError(f"unsupported cache action {action!r}")

    def react(state: _PrefixState | None, event, view):
        cur = state or _PrefixState()

        if isinstance(event, Message) and event.port == "request":
            cur, effects = _handle_op(cur, event.payload, view)
            return cur, tuple(effects)

        if isinstance(event, Granted):
            pending = dict(cur.pending_acquires)
            req = pending.pop(event.attempt, None)
            if req is None:
                raise RuntimeError(f"unexpected Granted {event!r} for {actor}")
            cur = replace(cur, pending_acquires=pending)

            if req.kind == "pin_l1":
                (read_lease,) = event.leases
                pins = {**cur.pins, req.op_id: (req.key, read_lease)}
                pin_by_key = dict(cur.pin_by_key)
                pin_by_key[req.key] = (*pin_by_key.get(req.key, ()), req.op_id)
                entry = cur.l1._find(req.key)
                assert entry is not None
                cur = replace(cur, pins=pins, pin_by_key=pin_by_key)
                return cur, (
                    Emit(
                        "result",
                        (req.op_id, req.key, "pinned", entry.units, 0, entry.ref, entry.version),
                    ),
                )

            if req.kind == "put_l1":
                (l1_ref,) = event.allocations
                (l1_write,) = event.leases
                ver = cur.next_version
                l1 = cur.l1.install(req.key, l1_ref, ver, req.units)
                meta_bytes = {**cur.meta_bytes, req.key: req.size_bytes}
                l1_pages = sum(entry.units for _, entry in l1.entries)
                l1_bytes = sum(meta_bytes.get(k, 0) for k, _ in l1.entries)
                cur = replace(
                    cur,
                    l1=l1,
                    l1_lru=_touch(cur.l1_lru, req.key),
                    putting=cur.putting - {req.key},
                    next_version=ver + 1,
                    puts=cur.puts + 1,
                    meta_bytes=meta_bytes,
                    peak_l1_pages=max(cur.peak_l1_pages, l1_pages),
                    peak_l1_bytes=max(cur.peak_l1_bytes, l1_bytes),
                )
                effects = [
                    Publish(l1_ref, ver, (actor,)),
                    Release(l1_write),
                    Emit("result", (req.op_id, req.key, "populated", req.units, 0, l1_ref, ver)),
                ]
                other_blocked = []
                for payload in cur.blocked:
                    if payload[2] == req.key and payload[1] == "get":
                        cur = replace(cur, l1_hits=cur.l1_hits + 1)
                        effects.append(
                            Emit(
                                "result",
                                (payload[0], req.key, "l1_hit", req.units, 0, l1_ref, ver),
                            )
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                return cur, tuple(effects)

            raise RuntimeError(f"unknown pending op {req.kind!r}")

        if isinstance(event, Denied):
            pending = dict(cur.pending_acquires)
            req = pending.pop(event.attempt, None)
            if req is None:
                raise RuntimeError(f"unexpected Denied {event!r} for {actor}")
            cur = replace(cur, pending_acquires=pending)
            if req.kind == "put_l1":
                cur = replace(
                    cur,
                    putting=cur.putting - {req.key},
                    put_skipped=cur.put_skipped + 1,
                )
                effects = [Emit("result", (req.op_id, req.key, "miss", 0, 0, None, 0))]
                other_blocked = []
                for payload in cur.blocked:
                    if payload[2] == req.key and payload[1] == "get":
                        cur = replace(cur, misses=cur.misses + 1)
                        effects.append(
                            Emit("result", (payload[0], req.key, "miss", payload[3], 0, None, 0))
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                return cur, tuple(effects)
            if req.kind == "pin_l1":
                cur = replace(cur, misses=cur.misses + 1)
                return cur, (Emit("result", (req.op_id, req.key, "miss", 0, 0, None, 0)),)
            raise RuntimeError(f"{actor}: denied {req.kind!r} ({event.reason})")

        raise RuntimeError(f"unexpected event {event!r} for {actor}")

    return react


def prefix_cache_report(state: _PrefixState | None, params: dict) -> dict:
    if state is None:
        return {
            "l1_hits": 0,
            "misses": 0,
            "puts": 0,
            "put_skipped": 0,
            "l1_evictions": 0,
            "peak_l1_pages": 0,
            "peak_l1_bytes": 0,
            "l1_keys": [],
        }
    if state.pending_acquires or state.blocked or state.putting:
        raise RuntimeError("prefix cache did not drain")
    if state.pins:
        raise RuntimeError(f"unreleased cache pins: {sorted(state.pins)}")
    return {
        "l1_hits": state.l1_hits,
        "misses": state.misses,
        "puts": state.puts,
        "put_skipped": state.put_skipped,
        "l1_evictions": state.l1_evictions,
        "peak_l1_pages": state.peak_l1_pages,
        "peak_l1_bytes": state.peak_l1_bytes,
        "l1_keys": list(state.l1_lru),
    }
